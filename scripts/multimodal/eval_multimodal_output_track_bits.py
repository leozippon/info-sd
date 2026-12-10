#!/usr/bin/env python3
"""Evaluate multimodal conditional structure output-track bits Delta h(X | S) = H_0(X) - H_theta(X | S).

Supports all 3 multimodal model families:
  1. ``esm3``: Open ESM-3 (``esm3-sm-open-v1``, 4,096 VQ codebook) on paired 3D holdouts & de novo
     backbones (16-pt MDM NELBO + MLM-15% + LOO + Eq. (3b) temperature scaling).
     Run with ``runtimes/esm3/bin/python``.
  2. ``dplm2``: Open DPLM-2 scaling ladder (``dplm2-150m``, ``dplm2-650m``, ``dplm2-bit-650m``,
     ``dplm2-3b`` + ``dplm2-struct-tokenizer``, 8,192 codebook) on paired 3D holdouts & de novo
     backbones (16-pt MDM NELBO + MLM-15% + Eq. (3b) temperature scaling).
  3. ``joint_to_seq``: Controlled ``MultiTrackProteinTransformer`` checkpoints (``0.5m..150m`` across
     ``AR / MLM-15% / MDM``) evaluating Foldseek 3Di 20-token ``struct_3di_head`` on
     ``internal_foldseek_unseen_fold``, ``unseen_homolog``, and ``train`` for 2-tier/3-tier
     Delta h_univ(X | S), Delta h_res(X | S), Delta_cal(X | S), and joint Delta h(S, X).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.distributed_eval import (  # noqa: E402
    EvalDistContext,
    cleanup_standalone_eval_dist,
    init_standalone_eval_dist,
    maybe_autospawn_torchrun,
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.infosd.multimodal.data import Multimodal3DBundle  # noqa: E402
from src.infosd.multimodal.model import MultiTrackProteinTransformer, count_multimodal_parameters  # noqa: E402
from src.infosd.multimodal.spec import MultimodalRunSpec  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.multimodal.track_bits import (  # noqa: E402
    DPLM2_STRUCT_CODEBOOK_SIZE,
    ESM3_STRUCT_CODEBOOK_SIZE,
    MULTIMODAL_TRACK_BITS_SCHEMA,
    compute_empirical_codebook_entropy,
    compute_joint_track_bits,
    evaluate_dplm2_structure_track,
    evaluate_esm3_structure_track,
    evaluate_joint_to_seq_structure_track,
    load_codebook_histogram,
    sample_cath_s40_reference_backbones,
    save_codebook_histogram,
)
from src.infosd.open_model_audit.cohort import (  # noqa: E402
    OpenAuditBundle,
    Paired3DRecord,
    atomic_write_json_with_sha256,
)
from src.infosd.open_model_audit.metrics import (  # noqa: E402
    DEFAULT_LOO_PROBES,
    DEFAULT_MDM_STRATA,
    DEFAULT_MLM15_DRAWS,
    H0_BITS,
)
from src.infosd.core.notation import load_infosd_json  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--family",
        type=str,
        required=True,
        choices=["esm3", "dplm2", "joint_to_seq"],
        help="Multimodal model family to evaluate.",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON reports + .sha256.")
    p.add_argument(
        "--open-audit-bundle",
        type=Path,
        default=Path("/Data/lzp/plm-capability-boundaries/output/open_audit_bundle"),
        help="Open-model audit bundle containing paired_3d_panel.jsonl & panel_3d_coords.npz.",
    )
    p.add_argument(
        "--multimodal-bundle",
        type=Path,
        default=Path("/Data/lzp/plm-capability-boundaries/output/multimodal_3d_bundle"),
        help="Controlled multimodal_3d_bundle directory (for family=joint_to_seq).",
    )
    p.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated model IDs (default: esm3-sm-open-v1 for esm3; full 4-model ladder for dplm2).",
    )
    p.add_argument(
        "--model-root",
        type=Path,
        default=Path("/home/lzp/models/general_plm_20261120"),
        help="Root directory holding local open model checkpoints.",
    )
    p.add_argument(
        "--struct-tokenizer-path",
        type=Path,
        default=None,
        help="Optional explicit path to dplm2-struct-tokenizer directory (auto-resolved from model-root when omitted).",
    )
    p.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="Directory containing controlled joint_to_seq *.pt checkpoints.",
    )
    p.add_argument(
        "--checkpoints",
        type=str,
        default="",
        help="Optional comma-separated explicit .pt checkpoint paths (for family=joint_to_seq).",
    )
    p.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Optional controlled multimodal runs/ directory to pair sequence-side Delta h(S) for joint Delta h(S, X).",
    )
    p.add_argument(
        "--open-audit-dir",
        type=Path,
        default=None,
        help="Optional open_model_audit results dir to pair sequence-side Delta h(S) for joint Delta h(S, X).",
    )
    p.add_argument(
        "--ref-cath-tgz",
        type=Path,
        default=None,
        help="Optional CATH-S40 PDB tarball to compute empirical H_0(X) over natural reference structures.",
    )
    p.add_argument("--ref-max-domains", type=int, default=1000, help="Max natural CATH-S40 domains for H_0(X).")
    p.add_argument(
        "--ref-histogram-json",
        type=Path,
        default=None,
        help="Optional precomputed codebook histogram JSON for empirical H_0(X).",
    )
    p.add_argument(
        "--save-ref-histogram-json",
        type=Path,
        default=None,
        help="Optional path to save computed empirical H_0(X) codebook histogram JSON.",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--dtype", type=str, default="bfloat16", help="float32 or bfloat16 (for open models).")
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp32_strict"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-mdm-strata", type=int, default=DEFAULT_MDM_STRATA)
    p.add_argument("--n-mlm15-draws", type=int, default=DEFAULT_MLM15_DRAWS)
    p.add_argument("--n-loo-probes", type=int, default=DEFAULT_LOO_PROBES)
    p.add_argument("--loo-batch-size", type=int, default=8)
    p.add_argument(
        "--max-panel-per-group",
        type=int,
        default=0,
        help="Cap paired 3D records per domain_group (0 = all 64 natural + 64 de novo).",
    )
    p.add_argument(
        "--max-train-domains",
        type=int,
        default=2048,
        help="Deterministic sample size from controlled train split (0 = all 18,068 domains).",
    )
    p.add_argument("--include-latest", action="store_true", help="Include *_latest.pt when scanning checkpoints-dir.")
    p.add_argument("--no-temp-cal", action="store_true", help="Skip Eq. (3b) temperature scaling (keeps Delta_cal=None).")
    p.add_argument("--max-cal-positions", type=int, default=16384)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Optional comma-separated GPU IDs for multi-GPU parallel execution (default: all visible GPUs).",
    )
    p.add_argument(
        "--no-multi-gpu",
        action="store_true",
        help="Disable automatic multi-GPU job queue / torchrun parallel dispatch.",
    )
    p.add_argument("--worker-no-summary", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--precompute-dplm2-ref-histogram-only", type=Path, default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _extract_cli_flag(argv: Sequence[str], flag: str) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _strip_cli_flags(
    argv: Sequence[str],
    *,
    value_flags: set[str],
    bool_flags: set[str],
) -> list[str]:
    out: list[str] = []
    i = 0
    n = len(argv)
    all_flags = value_flags | bool_flags
    while i < n:
        tok = argv[i]
        if tok in bool_flags:
            i += 1
            continue
        if tok in value_flags:
            i += 2
            continue
        if any(tok.startswith(f + "=") for f in all_flags):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _resolve_multi_gpu_slots(args: argparse.Namespace, raw_argv: Sequence[str]) -> list[str]:
    if args.no_multi_gpu:
        return []
    if os.environ.get("WORLD_SIZE") is not None or os.environ.get("PLM_AUTOSPAWNED_TORCHRUN") == "1":
        return []
    if os.environ.get("PLM_DISABLE_AUTOSPAWN", "0") == "1":
        return []
    explicit_dev = _extract_cli_flag(raw_argv, "--device")
    force_mgpu = os.environ.get("PLM_FORCE_MULTI_GPU", "0") == "1"
    if explicit_dev is not None and args.gpus is None and not force_mgpu:
        dev_low = explicit_dev.strip().lower()
        if dev_low.startswith("cpu"):
            return []
        if dev_low.startswith("cuda:") and dev_low != "cuda:auto":
            return []
    vis = resolve_visible_gpu_ids(args.gpus)
    return vis if len(vis) >= 2 else []


def _worker_device_for_slot(args_device: str, gpu_tok: str) -> str:
    if str(args_device).strip().lower().startswith("cpu") or gpu_tok in ("", "-1"):
        return "cpu"
    return "cuda:0"


def _select_panel_records(
    records: list[Paired3DRecord],
    max_per_group: int,
) -> list[Paired3DRecord]:
    if max_per_group <= 0:
        return records
    counts: dict[str, int] = {}
    out: list[Paired3DRecord] = []
    for rec in records:
        g = rec.domain_group
        c = counts.get(g, 0)
        if c < max_per_group:
            out.append(rec)
            counts[g] = c + 1
    return out


def _extract_open_audit_seq_delta_h(
    open_audit_dir: Path | None,
    model_id: str,
) -> dict[str, dict[str, dict[str, float | None]]] | None:
    """Optional extraction of sequence-side Delta h(S) from paired_3d_panel in an existing open audit JSON."""
    if open_audit_dir is None or not open_audit_dir.is_dir():
        return None
    slug = model_id.replace("/", "_").replace(":", "_")
    cand = open_audit_dir / f"audit_{slug}.json"
    if not cand.is_file():
        return None
    try:
        doc = json.loads(cand.read_text(encoding="utf-8"))
    except Exception:
        return None
    p3d = doc.get("paired_3d_panel")
    if not isinstance(p3d, Mapping):
        return None

    def _pull_block(block: Mapping[str, Any]) -> dict[str, dict[str, float | None]]:
        uncond = block.get("unconditioned_null_Z")
        if not isinstance(uncond, Mapping):
            return {}
        res: dict[str, dict[str, float | None]] = {}
        for mode in ("mdm_16", "mlm_15", "loo"):
            sub = uncond.get(mode)
            if not isinstance(sub, Mapping):
                continue
            h_s = sub.get("bits_per_res")
            h_s_cal = sub.get("calibrated_bits_per_res")
            res[mode] = {
                "delta_h_S_bits": None if h_s is None else float(H0_BITS - float(h_s)),
                "delta_h_S_cal_bits": None if h_s_cal is None else float(H0_BITS - float(h_s_cal)),
            }
        return res

    out: dict[str, dict[str, dict[str, float | None]]] = {}
    if isinstance(p3d.get("overall"), Mapping):
        out["overall"] = _pull_block(p3d["overall"])
    by_g = p3d.get("by_domain_group")
    if isinstance(by_g, Mapping):
        for g, g_blk in by_g.items():
            if isinstance(g_blk, Mapping):
                out[f"group:{g}"] = _pull_block(g_blk)
    return out or None


def _attach_open_joint_bits(
    report: dict[str, Any],
    seq_dh_map: Mapping[str, Mapping[str, Mapping[str, float | None]]] | None,
) -> None:
    if not seq_dh_map:
        report["joint_bits"] = None
        return
    joint: dict[str, Any] = {}
    ov_seq = seq_dh_map.get("overall")
    if ov_seq and isinstance(report.get("overall"), Mapping):
        joint["overall"] = {}
        for mode, m_res in report["overall"].items():
            if mode in ov_seq and isinstance(m_res, Mapping):
                joint["overall"][mode] = compute_joint_track_bits(
                    ov_seq[mode].get("delta_h_S_bits"),
                    m_res.get("delta_h_X_given_S_bits"),
                    delta_h_S_cal=ov_seq[mode].get("delta_h_S_cal_bits"),
                    delta_h_X_given_S_cal=m_res.get("delta_h_X_given_S_cal_bits"),
                )
    by_g_joint: dict[str, Any] = {}
    for g, g_res in (report.get("by_domain_group") or {}).items():
        g_seq = seq_dh_map.get(f"group:{g}")
        if g_seq and isinstance(g_res, Mapping):
            by_g_joint[g] = {}
            for mode, m_res in g_res.items():
                if mode in g_seq and isinstance(m_res, Mapping):
                    by_g_joint[g][mode] = compute_joint_track_bits(
                        g_seq[mode].get("delta_h_S_bits"),
                        m_res.get("delta_h_X_given_S_bits"),
                        delta_h_S_cal=g_seq[mode].get("delta_h_S_cal_bits"),
                        delta_h_X_given_S_cal=m_res.get("delta_h_X_given_S_cal_bits"),
                    )
    if by_g_joint:
        joint["by_domain_group"] = by_g_joint
    report["joint_bits"] = joint if joint else None


def _extract_receipt_seq_delta_h(
    runs_dir: Path | None,
    run_id: str,
) -> dict[str, dict[str, float | None]] | None:
    """Extract sequence-side Delta h(S) for unseen_fold, unseen_homolog, train from a multimodal receipt."""
    if runs_dir is None or not runs_dir.is_dir():
        return None
    rp = runs_dir / f"{run_id}.json"
    if not rp.is_file():
        return None
    try:
        doc = load_infosd_json(rp)
    except Exception:
        return None
    final_ev = doc.get("final_eval") or {}
    tt = (final_ev.get("three_tier_bits") or {}).get("native") or {}
    if not isinstance(tt, Mapping):
        return None
    out: dict[str, dict[str, float | None]] = {}
    h_uf = tt.get("H_unseen_fold")
    h_uf_cal = tt.get("H_unseen_fold_cal")
    if h_uf is not None:
        out["unseen_fold"] = {
            "delta_h_S_bits": float(H0_BITS - float(h_uf)),
            "delta_h_S_cal_bits": None if h_uf_cal is None else float(H0_BITS - float(h_uf_cal)),
        }
    h_uh = tt.get("H_unseen_homolog")
    if h_uh is not None:
        out["unseen_homolog"] = {
            "delta_h_S_bits": float(H0_BITS - float(h_uh)),
            "delta_h_S_cal_bits": None,
        }
    h_tr = tt.get("H_train")
    if h_tr is not None:
        out["train"] = {
            "delta_h_S_bits": float(H0_BITS - float(h_tr)),
            "delta_h_S_cal_bits": None,
        }
    return out or None


def _discover_joint_checkpoints(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    if args.checkpoints.strip():
        for raw in args.checkpoints.split(","):
            if raw.strip():
                p = Path(raw.strip())
                if not p.is_file():
                    raise FileNotFoundError(f"Checkpoint not found: {p}")
                paths.append(p)
        return paths
    if args.checkpoints_dir is None:
        raise ValueError("family=joint_to_seq requires --checkpoints-dir or --checkpoints")
    cdir = args.checkpoints_dir
    if not cdir.is_dir():
        raise FileNotFoundError(f"Checkpoints directory not found: {cdir}")
    finals = sorted(cdir.glob("*joint_to_seq*_final.pt"))
    seen_runs = {p.name.removesuffix("_final.pt") for p in finals}
    paths.extend(finals)
    if args.include_latest:
        for lp in sorted(cdir.glob("*joint_to_seq*_latest.pt")):
            rid = lp.name.removesuffix("_latest.pt")
            if rid not in seen_runs:
                paths.append(lp)
    return paths


def _headline_from_esm3_report(model_id: str, res: Mapping[str, Any]) -> dict[str, Any]:
    mdm = res["overall"]["mdm_16"]
    mlm = res["overall"]["mlm_15"]
    loo = res["overall"]["loo"]
    return {
        "model_id": model_id,
        "family": "open_esm3",
        "codebook_size": res["codebook_size"],
        "H0_empirical_bits": round(res["h0_codebook"]["H0_empirical_bits"], 4),
        "H_uniform_codebook_bits": round(res["h0_codebook"]["H_uniform_codebook_bits"], 4),
        "mdm16_H_X_given_S": round(mdm["H_theta_X_given_S_bits"], 4),
        "mdm16_delta_h_X_given_S": round(mdm["delta_h_X_given_S_bits"], 4),
        "mdm16_Delta_cal_X_given_S": (
            None if mdm["Delta_cal_X_given_S_bits"] is None else round(mdm["Delta_cal_X_given_S_bits"], 4)
        ),
        "mlm15_delta_h_X_given_S": round(mlm["delta_h_X_given_S_bits"], 4),
        "loo_delta_h_X_given_S": round(loo["delta_h_X_given_S_bits"], 4),
    }


def _headline_from_dplm2_report(model_id: str, res: Mapping[str, Any]) -> dict[str, Any]:
    mdm = res["overall"]["mdm_16"]
    mlm = res["overall"]["mlm_15"]
    loo = res["overall"].get("loo")
    model_meta = res.get("model") or {}
    return {
        "model_id": model_id,
        "family": "open_dplm2",
        "is_bit": bool(model_meta.get("is_bit", False)),
        "codebook_size": res["codebook_size"],
        "H0_empirical_bits": round(res["h0_codebook"]["H0_empirical_bits"], 4),
        "H_uniform_codebook_bits": round(res["h0_codebook"]["H_uniform_codebook_bits"], 4),
        "mdm16_H_X_given_S": round(mdm["H_theta_X_given_S_bits"], 4),
        "mdm16_delta_h_X_given_S": round(mdm["delta_h_X_given_S_bits"], 4),
        "mdm16_Delta_cal_X_given_S": (
            None if mdm["Delta_cal_X_given_S_bits"] is None else round(mdm["Delta_cal_X_given_S_bits"], 4)
        ),
        "mlm15_delta_h_X_given_S": round(mlm["delta_h_X_given_S_bits"], 4),
        "loo_delta_h_X_given_S": (
            None if not isinstance(loo, Mapping) else round(float(loo["delta_h_X_given_S_bits"]), 4)
        ),
    }


def _headline_from_joint_report(res: Mapping[str, Any]) -> dict[str, Any]:
    dec = res["decomposition"]
    return {
        "run_id": res["run_id"],
        "scale_id": res["scale_id"],
        "objective": res["objective"],
        "epoch": int(res.get("epoch", 0)),
        "H0_empirical_bits": round(res["h0_codebook"]["H0_empirical_bits"], 4),
        "H_uniform_codebook_bits": round(res["h0_codebook"]["H_uniform_codebook_bits"], 4),
        "delta_h_univ_X_given_S": round(dec["delta_h_univ_X_given_S"], 4),
        "delta_h_spec_X_given_S": (
            None if dec["delta_h_spec_X_given_S"] is None else round(dec["delta_h_spec_X_given_S"], 4)
        ),
        "delta_h_res_X_given_S": round(dec["delta_h_res_X_given_S"], 4),
        "Delta_cal_unseen_fold_X_given_S": (
            None
            if dec["Delta_cal_unseen_fold_X_given_S"] is None
            else round(dec["Delta_cal_unseen_fold_X_given_S"], 4)
        ),
    }


def _precompute_dplm2_shared_histogram(
    args: argparse.Namespace,
    *,
    hist_out_path: Path,
    device_str: str,
) -> Path:
    from src.infosd.open_model_audit.evaluators import _resolve_dplm2_struct_tokenizer
    from src.infosd.open_model_audit.adapters.dplm2_adapter import (
        STRUCT_CODEBOOK_SIZE,
        STRUCT_VOCAB_OFFSET,
        StructTokenizerEncoder,
    )

    shared_st = _resolve_dplm2_struct_tokenizer(
        args.struct_tokenizer_path, model_root=args.model_root, ckpt_dir=None, device=device_str
    )
    if shared_st is None:
        shared_st = StructTokenizerEncoder.from_pretrained(args.model_root, device=device_str)

    if args.ref_cath_tgz is not None:
        ref_coords = [
            c
            for _dom, _seq, c in sample_cath_s40_reference_backbones(
                args.ref_cath_tgz, max_domains=int(args.ref_max_domains), seed=int(args.seed)
            )
        ]
        ref_toks = [
            np.asarray(shared_st.encode_backbone(c)["struct_token_ids"], dtype=np.int64) - STRUCT_VOCAB_OFFSET
            for c in ref_coords
        ]
        h0_stats, ref_counts = compute_empirical_codebook_entropy(
            np.concatenate(ref_toks, axis=0),
            STRUCT_CODEBOOK_SIZE,
            reference_source="cath_s40_natural_reference",
            n_ref_domains=len(ref_toks),
        )
    else:
        bundle = OpenAuditBundle(args.open_audit_bundle)
        panel_recs = _select_panel_records(list(bundle.paired_3d_panel), int(args.max_panel_per_group))
        nat_recs = [r for r in panel_recs if r.domain_group == "natural_cath_s40"]
        src_recs = nat_recs if nat_recs else panel_recs
        src_label = "paired_3d_panel_natural_cath_s40" if nat_recs else "paired_3d_panel_all"
        ref_toks = [
            np.asarray(
                shared_st.encode_backbone(bundle.load_coords(r.coords_key))["struct_token_ids"],
                dtype=np.int64,
            )
            - STRUCT_VOCAB_OFFSET
            for r in src_recs
        ]
        h0_stats, ref_counts = compute_empirical_codebook_entropy(
            np.concatenate(ref_toks, axis=0),
            STRUCT_CODEBOOK_SIZE,
            reference_source=src_label,
            n_ref_domains=len(src_recs),
        )

    save_codebook_histogram(
        hist_out_path,
        h0_stats,
        ref_counts,
        tokenizer_id="dplm2_struct_tokenizer_lfq_8192",
    )
    del shared_st
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hist_out_path


def _run_esm3(
    args: argparse.Namespace,
    out_dir: Path,
    *,
    ctx: EvalDistContext,
    device_str: str,
) -> list[dict[str, Any]]:
    from src.infosd.open_model_audit.evaluators import _load_esm3_evaluator

    bundle = OpenAuditBundle(args.open_audit_bundle)
    panel_recs = _select_panel_records(list(bundle.paired_3d_panel), int(args.max_panel_per_group))
    coords_by_key = {r.coords_key: bundle.load_coords(r.coords_key) for r in panel_recs}

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()] or ["esm3-sm-open-v1"]
    h0_pre = (
        load_codebook_histogram(args.ref_histogram_json, expected_codebook_size=ESM3_STRUCT_CODEBOOK_SIZE)
        if args.ref_histogram_json is not None
        else None
    )
    ref_backbones = (
        sample_cath_s40_reference_backbones(
            args.ref_cath_tgz, max_domains=int(args.ref_max_domains), seed=int(args.seed)
        )
        if (h0_pre is None and args.ref_cath_tgz is not None)
        else None
    )

    headlines: list[dict[str, Any]] = []
    for model_id in model_ids:
        if ctx.is_rank0:
            print(f"[track-bits] Loading ESM-3 {model_id} on {device_str} ({args.dtype}) ...", flush=True)
        ev = _load_esm3_evaluator(
            model_id,
            device=device_str,
            dtype=args.dtype,
            model_root=args.model_root,
        )
        res = evaluate_esm3_structure_track(
            ev.model,
            panel_recs,
            coords_by_key,
            model_id=model_id,
            device=device_str,
            h0_stats=h0_pre,
            ref_backbones=ref_backbones,
            n_mdm_strata=int(args.n_mdm_strata),
            n_mlm15_draws=int(args.n_mlm15_draws),
            n_loo_probes=int(args.n_loo_probes),
            loo_batch_size=int(args.loo_batch_size),
            eval_temperature_calibration=not args.no_temp_cal,
            max_calibration_positions=int(args.max_cal_positions),
            eval_seed=int(args.seed),
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        ref_counts = res.pop("_ref_counts", None)
        if args.save_ref_histogram_json is not None and ref_counts is not None:
            if ctx.is_rank0:
                save_codebook_histogram(
                    args.save_ref_histogram_json,
                    res["h0_codebook"],
                    ref_counts,
                    tokenizer_id="esm3_vqvae_4096",
                )
            h0_pre = res["h0_codebook"]

        res["model"] = {
            "model_id": model_id,
            "n_params_total": ev.n_params_total,
            "n_params_emb": ev.n_params_emb,
            "n_params_non_emb": ev.n_params_non_emb,
            "dtype": ev.dtype,
        }
        res["created_utc"] = datetime.now(timezone.utc).isoformat()
        _attach_open_joint_bits(res, _extract_open_audit_seq_delta_h(args.open_audit_dir, model_id))
        assert_no_forbidden_infra_strings(res, label=f"track_bits_{model_id}")

        slug = model_id.replace("/", "_").replace(":", "_")
        if ctx.is_rank0:
            atomic_write_json_with_sha256(out_dir / f"track_bits_{slug}.json", res)

        hl = _headline_from_esm3_report(model_id, res)
        headlines.append(hl)
        if ctx.is_rank0:
            print(f"[track-bits] Finished {model_id}: {json.dumps(hl)}", flush=True)
        del ev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return headlines


def _run_dplm2(
    args: argparse.Namespace,
    out_dir: Path,
    *,
    ctx: EvalDistContext,
    device_str: str,
) -> list[dict[str, Any]]:
    from src.infosd.open_model_audit.evaluators import _resolve_dplm2_struct_tokenizer
    from src.infosd.open_model_audit.metrics import count_model_parameters
    from src.infosd.open_model_audit.adapters.dplm2_adapter import (
        DPLM2_SPECS,
        StructTokenizerEncoder,
        load_dplm2_adapter,
    )

    bundle = OpenAuditBundle(args.open_audit_bundle)
    panel_recs = _select_panel_records(list(bundle.paired_3d_panel), int(args.max_panel_per_group))
    coords_by_key = {r.coords_key: bundle.load_coords(r.coords_key) for r in panel_recs}

    model_ids = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        or ["dplm2-150m", "dplm2-650m", "dplm2-bit-650m", "dplm2-3b"]
    )
    for m_id in model_ids:
        if m_id not in DPLM2_SPECS:
            raise ValueError(f"Unknown DPLM-2 model {m_id!r}; expected one of {sorted(DPLM2_SPECS)}")

    shared_st = _resolve_dplm2_struct_tokenizer(
        args.struct_tokenizer_path, model_root=args.model_root, ckpt_dir=None, device=device_str
    )
    if shared_st is None:
        shared_st = StructTokenizerEncoder.from_pretrained(args.model_root, device=device_str)
    h0_shared = (
        load_codebook_histogram(args.ref_histogram_json, expected_codebook_size=DPLM2_STRUCT_CODEBOOK_SIZE)
        if args.ref_histogram_json is not None
        else None
    )
    ref_coords = (
        [
            c
            for _dom, _seq, c in sample_cath_s40_reference_backbones(
                args.ref_cath_tgz, max_domains=int(args.ref_max_domains), seed=int(args.seed)
            )
        ]
        if (h0_shared is None and args.ref_cath_tgz is not None)
        else None
    )

    headlines: list[dict[str, Any]] = []
    for model_id in model_ids:
        eff_dt = "bfloat16" if (model_id == "dplm2-3b" and args.dtype == "auto") else args.dtype
        if ctx.is_rank0:
            print(f"[track-bits] Loading DPLM-2 {model_id} on {device_str} ({eff_dt}) ...", flush=True)
        adapter = load_dplm2_adapter(
            model_id,
            mode="struct_conditioned",
            model_root=args.model_root,
            device=device_str,
            dtype=eff_dt,
            struct_tokenizer=shared_st,
        )
        pcounts = count_model_parameters(adapter.model)
        res = evaluate_dplm2_structure_track(
            adapter,
            panel_recs,
            coords_by_key,
            h0_stats=h0_shared,
            ref_coords_list=ref_coords,
            n_mdm_strata=int(args.n_mdm_strata),
            n_mlm15_draws=int(args.n_mlm15_draws),
            n_loo_probes=int(args.n_loo_probes),
            loo_batch_size=int(args.loo_batch_size),
            eval_temperature_calibration=not args.no_temp_cal,
            max_calibration_positions=int(args.max_cal_positions),
            eval_seed=int(args.seed),
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        ref_counts = res.pop("_ref_counts", None)
        if h0_shared is None:
            h0_shared = res["h0_codebook"]
            if args.save_ref_histogram_json is not None and ref_counts is not None and ctx.is_rank0:
                save_codebook_histogram(
                    args.save_ref_histogram_json,
                    h0_shared,
                    ref_counts,
                    tokenizer_id="dplm2_struct_tokenizer_lfq_8192",
                )

        res["model"] = {
            "model_id": model_id,
            "is_bit": bool(adapter.spec.is_bit),
            "n_params_total": pcounts["n_params_total"],
            "n_params_emb": pcounts["n_params_emb"],
            "n_params_non_emb": pcounts["n_params_non_emb"],
            "n_non_embedding_params_total": pcounts["n_non_embedding_params_total"],
            "n_non_embedding_params_active": pcounts["n_non_embedding_params_active"],
            "dtype": adapter.dtype,
        }
        res["created_utc"] = datetime.now(timezone.utc).isoformat()
        _attach_open_joint_bits(res, _extract_open_audit_seq_delta_h(args.open_audit_dir, model_id))
        assert_no_forbidden_infra_strings(res, label=f"track_bits_{model_id}")

        slug = model_id.replace("/", "_").replace(":", "_")
        if ctx.is_rank0:
            atomic_write_json_with_sha256(out_dir / f"track_bits_{slug}.json", res)

        hl = _headline_from_dplm2_report(model_id, res)
        headlines.append(hl)
        if ctx.is_rank0:
            print(f"[track-bits] Finished {model_id}: {json.dumps(hl)}", flush=True)
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return headlines


def _run_joint_to_seq(
    args: argparse.Namespace,
    out_dir: Path,
    *,
    ctx: EvalDistContext,
    device_str: str,
) -> list[dict[str, Any]]:
    bundle = Multimodal3DBundle(args.multimodal_bundle)
    splits = bundle.load_splits()
    train_store = splits["train"]
    unseen_homolog_store = splits["eval_unseen_homolog"]
    unseen_fold_store = splits["eval_unseen_fold"]

    ckpt_paths = _discover_joint_checkpoints(args)
    if not ckpt_paths:
        raise FileNotFoundError("No joint_to_seq checkpoints found to evaluate")

    dev = torch.device(device_str)
    max_tr = None if int(args.max_train_domains) <= 0 else int(args.max_train_domains)
    headlines: list[dict[str, Any]] = []

    for ckpt_path in ckpt_paths:
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        spec = MultimodalRunSpec.from_dict(ckpt["run_spec"])
        if spec.mode != "joint_to_seq":
            if ctx.is_rank0:
                print(
                    f"[track-bits] Skipping non-joint_to_seq checkpoint {ckpt_path.name} (mode={spec.mode})",
                    flush=True,
                )
            continue

        model = MultiTrackProteinTransformer(
            spec.scale_id,
            mode=spec.mode,
            objective=spec.objective,
            max_seq_len=spec.max_seq_len,
            use_pair_geom=spec.use_pair_geom,
        ).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        pcounts = count_multimodal_parameters(model)

        seq_dh = _extract_receipt_seq_delta_h(args.runs_dir, spec.run_id)
        res = evaluate_joint_to_seq_structure_track(
            model,
            unseen_fold_store=unseen_fold_store,
            unseen_homolog_store=unseen_homolog_store,
            train_store=train_store,
            max_train_domains=max_tr,
            batch_size=int(args.batch_size),
            precision=args.precision,
            eval_temperature_calibration=not args.no_temp_cal,
            max_calibration_positions=int(args.max_cal_positions),
            eval_seed=int(args.seed),
            sequence_delta_h_by_split=seq_dh,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        res["run_id"] = spec.run_id
        res["scale_id"] = spec.scale_id
        res["objective"] = spec.objective
        res["paradigm_display"] = spec.paradigm_display
        res["epoch"] = int(ckpt.get("epoch", 0))
        res["checkpoint_name"] = ckpt_path.name
        res["parameter_counts"] = pcounts
        res["created_utc"] = datetime.now(timezone.utc).isoformat()
        assert_no_forbidden_infra_strings(res, label=f"track_bits_{spec.run_id}")

        if ctx.is_rank0:
            atomic_write_json_with_sha256(out_dir / f"track_bits_{spec.run_id}.json", res)

        hl = _headline_from_joint_report(res)
        headlines.append(hl)
        if ctx.is_rank0:
            print(f"[track-bits] Finished {spec.run_id}: {json.dumps(hl)}", flush=True)
        del model, ckpt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return headlines


def _dispatch_multi_gpu_track_bits(
    args: argparse.Namespace,
    raw_argv: Sequence[str],
    out_dir: Path,
    vis_gpus: list[str],
) -> list[dict[str, Any]] | None:
    """Dispatch >=2 model/checkpoint jobs across ``vis_gpus`` via ``run_multi_gpu_job_queue``."""
    script_path = str(Path(__file__).resolve())
    base_args = _strip_cli_flags(
        raw_argv,
        value_flags={
            "--models",
            "--checkpoints",
            "--checkpoints-dir",
            "--device",
            "--gpus",
            "--ref-histogram-json",
            "--save-ref-histogram-json",
            "--precompute-dplm2-ref-histogram-only",
        },
        bool_flags={"--no-multi-gpu", "--worker-no-summary"},
    )

    if args.family == "esm3":
        model_ids = [m.strip() for m in args.models.split(",") if m.strip()] or ["esm3-sm-open-v1"]
        if len(model_ids) < 2:
            return None
        hist_flags: list[str] = (
            ["--ref-histogram-json", str(args.ref_histogram_json)] if args.ref_histogram_json is not None else []
        )
        run_multi_gpu_job_queue(
            model_ids,
            lambda _idx, m_id, gpu_tok: [
                sys.executable,
                script_path,
                *base_args,
                *hist_flags,
                "--models",
                str(m_id),
                "--device",
                _worker_device_for_slot(args.device, gpu_tok),
                "--no-multi-gpu",
                "--worker-no-summary",
            ],
            gpus=vis_gpus,
            label="track-bits-esm3",
        )
        headlines: list[dict[str, Any]] = []
        for m_id in model_ids:
            slug = m_id.replace("/", "_").replace(":", "_")
            doc = json.loads((out_dir / f"track_bits_{slug}.json").read_text(encoding="utf-8"))
            headlines.append(_headline_from_esm3_report(m_id, doc))
        return headlines

    if args.family == "dplm2":
        from src.infosd.open_model_audit.adapters.dplm2_adapter import DPLM2_SPECS

        model_ids = (
            [m.strip() for m in args.models.split(",") if m.strip()]
            or ["dplm2-150m", "dplm2-650m", "dplm2-bit-650m", "dplm2-3b"]
        )
        for m_id in model_ids:
            if m_id not in DPLM2_SPECS:
                raise ValueError(f"Unknown DPLM-2 model {m_id!r}; expected one of {sorted(DPLM2_SPECS)}")
        if len(model_ids) < 2:
            return None

        temp_hist_path: Path | None = None
        if args.ref_histogram_json is not None:
            shared_hist_path = args.ref_histogram_json.resolve()
        else:
            if args.save_ref_histogram_json is not None:
                shared_hist_path = args.save_ref_histogram_json.resolve()
            else:
                temp_hist_path = out_dir / "_shared_dplm2_ref_histogram.tmp.json"
                shared_hist_path = temp_hist_path
            print(f"[track-bits] Precomputing shared DPLM-2 H_0(X) histogram -> {shared_hist_path} ...", flush=True)
            run_multi_gpu_job_queue(
                [shared_hist_path],
                lambda _idx, hp, gpu_tok: [
                    sys.executable,
                    script_path,
                    *base_args,
                    "--precompute-dplm2-ref-histogram-only",
                    str(hp),
                    "--device",
                    _worker_device_for_slot(args.device, gpu_tok),
                    "--no-multi-gpu",
                    "--worker-no-summary",
                ],
                gpus=vis_gpus[:1],
                label="track-bits-dplm2-h0",
            )

        try:
            run_multi_gpu_job_queue(
                model_ids,
                lambda _idx, m_id, gpu_tok: [
                    sys.executable,
                    script_path,
                    *base_args,
                    "--ref-histogram-json",
                    str(shared_hist_path),
                    "--models",
                    str(m_id),
                    "--device",
                    _worker_device_for_slot(args.device, gpu_tok),
                    "--no-multi-gpu",
                    "--worker-no-summary",
                ],
                gpus=vis_gpus,
                label="track-bits-dplm2",
            )
            headlines = []
            for m_id in model_ids:
                slug = m_id.replace("/", "_").replace(":", "_")
                doc = json.loads((out_dir / f"track_bits_{slug}.json").read_text(encoding="utf-8"))
                headlines.append(_headline_from_dplm2_report(m_id, doc))
            return headlines
        finally:
            if temp_hist_path is not None:
                for p_tmp in (temp_hist_path, temp_hist_path.with_name(temp_hist_path.name + ".sha256")):
                    if p_tmp.exists():
                        p_tmp.unlink()

    if args.family == "joint_to_seq":
        ckpt_paths = _discover_joint_checkpoints(args)
        if not ckpt_paths:
            raise FileNotFoundError("No joint_to_seq checkpoints found to evaluate")
        valid_jobs: list[tuple[Path, str]] = []
        for cp in ckpt_paths:
            meta = torch.load(cp, map_location="cpu", weights_only=False)
            spec = MultimodalRunSpec.from_dict(meta["run_spec"])
            del meta
            if spec.mode != "joint_to_seq":
                print(f"[track-bits] Skipping non-joint_to_seq checkpoint {cp.name} (mode={spec.mode})", flush=True)
                continue
            valid_jobs.append((cp.resolve(), spec.run_id))
        if len(valid_jobs) < 2:
            return None

        run_multi_gpu_job_queue(
            valid_jobs,
            lambda _idx, item, gpu_tok: [
                sys.executable,
                script_path,
                *base_args,
                "--checkpoints",
                str(item[0]),
                "--device",
                _worker_device_for_slot(args.device, gpu_tok),
                "--no-multi-gpu",
                "--worker-no-summary",
            ],
            gpus=vis_gpus,
            label="track-bits-joint-to-seq",
        )
        headlines = []
        for _cp, run_id in valid_jobs:
            doc = json.loads((out_dir / f"track_bits_{run_id}.json").read_text(encoding="utf-8"))
            headlines.append(_headline_from_joint_report(doc))
        return headlines

    return None


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.precompute_dplm2_ref_histogram_only is not None:
        _precompute_dplm2_shared_histogram(
            args,
            hist_out_path=args.precompute_dplm2_ref_histogram_only.resolve(),
            device_str=args.device,
        )
        return 0

    vis_gpus = _resolve_multi_gpu_slots(args, raw_argv)
    if len(vis_gpus) >= 2:
        queued_headlines = _dispatch_multi_gpu_track_bits(args, raw_argv, out_dir, vis_gpus)
        if queued_headlines is not None:
            if not args.worker_no_summary:
                summary = {
                    "schema": MULTIMODAL_TRACK_BITS_SCHEMA,
                    "family": args.family,
                    "n_evaluated": len(queued_headlines),
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "models": queued_headlines,
                }
                assert_no_forbidden_infra_strings(summary, label="track_bits_summary")
                atomic_write_json_with_sha256(out_dir / f"track_bits_summary_{args.family}.json", summary)
            return 0
        # Single-model job with >=2 real GPUs: autospawn DDP torchrun across all visible GPUs.
        if not str(args.device).strip().lower().startswith("cpu") and all(g not in ("", "-1") for g in vis_gpus):
            rc = maybe_autospawn_torchrun(raw_argv, script_path=__file__)
            if rc is not None:
                return rc

    explicit_dev = _extract_cli_flag(raw_argv, "--device")
    ctx, dist_dev, owns_pg = init_standalone_eval_dist(
        preferred_device=args.device if explicit_dev is not None else None
    )
    eff_device_str = str(dist_dev) if ctx.world_size > 1 else args.device

    try:
        if args.family == "esm3":
            headlines = _run_esm3(args, out_dir, ctx=ctx, device_str=eff_device_str)
        elif args.family == "dplm2":
            headlines = _run_dplm2(args, out_dir, ctx=ctx, device_str=eff_device_str)
        elif args.family == "joint_to_seq":
            headlines = _run_joint_to_seq(args, out_dir, ctx=ctx, device_str=eff_device_str)
        else:
            raise ValueError(f"Unsupported family {args.family!r}")

        if ctx.is_rank0 and not args.worker_no_summary:
            summary = {
                "schema": MULTIMODAL_TRACK_BITS_SCHEMA,
                "family": args.family,
                "n_evaluated": len(headlines),
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "models": headlines,
            }
            assert_no_forbidden_infra_strings(summary, label="track_bits_summary")
            atomic_write_json_with_sha256(out_dir / f"track_bits_summary_{args.family}.json", summary)
    finally:
        cleanup_standalone_eval_dist(owns_pg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
