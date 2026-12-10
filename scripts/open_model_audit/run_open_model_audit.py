#!/usr/bin/env python3
"""Run the Open-Source Foundation PLM Quantitative Physical Exam on one or more models."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.distributed_eval import (  # noqa: E402
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.infosd.open_model_audit.cohort import OpenAuditBundle  # noqa: E402
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.open_model_audit.evaluators import (  # noqa: E402
    _detect_family_from_dir,
    _resolve_local_dir,
    load_open_audit_evaluator,
    run_audit_for_model,
)
from src.infosd.open_model_audit.metrics import (  # noqa: E402
    DEFAULT_LOO_PROBES,
    DEFAULT_MDM_STRATA,
    DEFAULT_MLM15_DRAWS,
)
from src.infosd.open_model_audit.adapters.proteinmpnn_adapter import PROTEINMPNN_SPECS  # noqa: E402
from src.infosd.open_model_audit.adapters.roster import (  # noqa: E402
    OPEN_AUDIT_79_MODELS,
    OPEN_AUDIT_COMPANION_MODELS,
    resolve_open_audit_arm_id,
)
from src.infosd.core.notation import load_infosd_json  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=REPO_ROOT / "output/open_audit_bundle",
        help="Path to the built open_audit_bundle directory.",
    )
    p.add_argument(
        "--models",
        type=str,
        required=True,
        help="Comma-separated model IDs, local paths, 'all' (79 models), or 'all_with_companions'.",
    )
    p.add_argument(
        "--family",
        type=str,
        default="auto",
        choices=[
            "auto",
            "ar",
            "causal_ar",
            "bpe_causal",
            "mlm",
            "esm_mlm",
            "esmc",
            "amplify",
            "proteinglm_mlm",
            "proteinglm_clm",
            "mdm",
            "dplm",
            "saprot",
            "proteinmpnn",
            "dplm2",
            "prodit",
            "esm3",
            "msa_transformer",
            "causal_msa",
            "prot_t5",
        ],
        help="Optional explicit model family override (default: auto-detect).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "output/open_audit_results",
        help="Directory to write per-model JSON reports and combined summary.",
    )
    p.add_argument("--device", type=str, default="auto")
    p.add_argument(
        "--gpus",
        type=str,
        default="",
        help="Comma-separated GPU IDs for dynamic multi-GPU model queue (default: all visible GPUs).",
    )
    p.add_argument(
        "--no-multi-gpu",
        action="store_true",
        help="Disable automatic multi-GPU queue dispatch when >=2 GPUs and >=2 models are requested.",
    )
    p.add_argument(
        "--skip-summary",
        action="store_true",
        help="Internal flag for spawned single-model workers to skip writing audit_summary.json.",
    )
    p.add_argument("--dtype", type=str, default="float32")
    p.add_argument("--model-root", type=Path, default=None)
    p.add_argument(
        "--struct-tokenizer-path",
        type=Path,
        default=None,
        help="Optional path to dplm2-struct-tokenizer directory (auto-resolved from sibling/model-root when omitted).",
    )
    p.add_argument(
        "--msa-panel-jsonl",
        type=Path,
        default=None,
        help="Optional path to MSA panel JSONL for D in {0,1,4,16,64} depth sweep on MSA models.",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-mlm15-draws", type=int, default=DEFAULT_MLM15_DRAWS)
    p.add_argument("--n-loo-probes", type=int, default=DEFAULT_LOO_PROBES)
    p.add_argument("--n-mdm-strata", type=int, default=DEFAULT_MDM_STRATA)
    p.add_argument("--max-seqs-per-bucket", type=int, default=0)
    p.add_argument("--max-seqs-per-split", type=int, default=0)
    p.add_argument("--max-panel-per-group", type=int, default=0)
    p.add_argument("--progen2-bidirectional", action="store_true")
    p.add_argument("--seq-reference-bits", type=float, default=None)
    p.add_argument("--seed", type=int, default=20261129)
    return p.parse_args(argv)


def _expand_model_list(raw_models: str) -> list[str]:
    tokens = [m.strip() for m in raw_models.split(",") if m.strip()]
    expanded: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low == "all":
            expanded.extend(OPEN_AUDIT_79_MODELS)
        elif low == "all_with_companions":
            expanded.extend(OPEN_AUDIT_79_MODELS)
            expanded.extend(OPEN_AUDIT_COMPANION_MODELS)
        else:
            expanded.append(tok)
    return list(dict.fromkeys(expanded))


def _compact_headline(report: dict[str, Any]) -> dict[str, Any]:
    m = report["model"]
    prim = m["primary_readout"]
    p_tot_ne = int(m.get("n_non_embedding_params_total", m["n_params_non_emb"]))
    p_act_ne = int(m.get("n_non_embedding_params_active", p_tot_ne))
    row: dict[str, Any] = {
        "model_id": m["model_id"],
        "family_kind": m["family_kind"],
        "primary_readout": prim,
        "readout_protocol": m.get("readout_protocol"),
        "P_non_emb_M": round(p_tot_ne / 1e6, 3),
        "P_non_emb_total_M": round(p_tot_ne / 1e6, 3),
        "P_non_emb_active_M": round(p_act_ne / 1e6, 3),
        "wall_seconds": report.get("wall_seconds"),
    }
    ht_all = (report.get("horvitz_thompson_all_uniref50") or {}).get(prim)
    if ht_all and ht_all.get("B_total_gbits") is not None:
        row["B_total_Gbits"] = round(float(ht_all["B_total_gbits"]), 3)
        c_tot = ht_all.get("c_app_total_bits_per_param", ht_all.get("c_app_bits_per_non_emb_param"))
        c_act = ht_all.get("c_app_active_bits_per_param", c_tot)
        if c_tot is not None:
            row["c_app_bits_per_param"] = round(float(c_tot), 3)
            row["c_app_total_bits_per_param"] = round(float(c_tot), 3)
        if c_act is not None:
            row["c_app_active_bits_per_param"] = round(float(c_act), 3)

    t3_prim = (report.get("three_tier_eq3a_primary") or report.get("three_tier_eq3a_denovo_unseen_fold") or {}).get(prim)
    if t3_prim:
        if t3_prim.get("delta_h_univ") is not None:
            row["dh_univ_primary"] = round(float(t3_prim["delta_h_univ"]), 4)
            row["dh_univ_denovo"] = row["dh_univ_primary"]
        if t3_prim.get("delta_h_spec") is not None:
            row["dh_spec_primary"] = round(float(t3_prim["delta_h_spec"]), 4)
            row["dh_spec_denovo"] = row["dh_spec_primary"]
        if t3_prim.get("delta_h_res") is not None:
            row["dh_res_primary"] = round(float(t3_prim["delta_h_res"]), 4)
            row["dh_res_denovo"] = row["dh_res_primary"]
        cal_blk = t3_prim.get("calibrated")
        if isinstance(cal_blk, dict) and cal_blk.get("delta_cal_unseen_fold") is not None:
            row["delta_cal_primary"] = round(float(cal_blk["delta_cal_unseen_fold"]), 4)
            row["delta_cal_denovo"] = row["delta_cal_primary"]

    seq_splits = report.get("sequence_splits") or {}
    uf_prim_split = seq_splits.get("unseen_fold_af3_length_matched") or seq_splits.get("unseen_fold_denovo_zero_hit") or {}
    mdm_dn = uf_prim_split.get("mdm_16")
    if isinstance(mdm_dn, dict) and mdm_dn.get("bits_per_res") is not None:
        row["mdm16_bits_denovo"] = round(float(mdm_dn["bits_per_res"]), 4)
        if mdm_dn.get("high_mask_ood_jump_bits") is not None:
            row["mdm16_high_mask_ood_jump"] = round(float(mdm_dn["high_mask_ood_jump_bits"]), 4)

    p3d = report.get("paired_3d_panel")
    if isinstance(p3d, dict):
        ov = p3d.get("overall") or {}
        if "ar_3d_perm_avg" in ov:
            row["H_3d_overall"] = round(float(ov["ar_3d_perm_avg"]["bits_per_res"]), 4)
            if ov["ar_3d_perm_avg"].get("delta_cal_bits") is not None:
                row["delta_cal_3d"] = round(float(ov["ar_3d_perm_avg"]["delta_cal_bits"]), 4)
            shuf_b = (ov.get("b_ext_vs_shuffled") or {}).get("ar_3d_perm_avg")
            if isinstance(shuf_b, dict) and shuf_b.get("b_ext_raw_bits_per_res") is not None:
                row["b_ext_vs_shuffled_3d"] = round(float(shuf_b["b_ext_raw_bits_per_res"]), 4)
            by_g = p3d.get("by_domain_group") or {}
            if "natural_cath_s40" in by_g:
                row["H_3d_natural"] = round(float(by_g["natural_cath_s40"]["ar_3d_perm_avg"]["bits_per_res"]), 4)
            if "de_novo_zero_hit" in by_g:
                row["H_3d_denovo"] = round(float(by_g["de_novo_zero_hit"]["ar_3d_perm_avg"]["bits_per_res"]), 4)
        elif "b_ext_full_3di" in ov:
            row["b_ext_mlm15_full3di"] = round(float(ov["b_ext_full_3di"]["mlm_15"]["b_ext_bits_per_res"]), 4)
            row["b_ext_mlm15_ctx3di"] = round(float(ov["b_ext_context_only_3di"]["mlm_15"]["b_ext_bits_per_res"]), 4)
            shuf_s = ((ov.get("b_ext_vs_shuffled") or {}).get("full_3di") or {}).get("mlm_15")
            if isinstance(shuf_s, dict) and shuf_s.get("b_ext_raw_bits_per_res") is not None:
                row["b_ext_vs_shuffled_mlm15_full3di"] = round(float(shuf_s["b_ext_raw_bits_per_res"]), 4)
        elif "b_ext" in ov:
            row["b_ext_mdm16"] = round(float(ov["b_ext"]["mdm_16"]["b_ext_bits_per_res"]), 4)
            shuf_m = (ov.get("b_ext_vs_shuffled") or {}).get("mdm_16")
            if isinstance(shuf_m, dict) and shuf_m.get("b_ext_raw_bits_per_res") is not None:
                row["b_ext_vs_shuffled_mdm16"] = round(float(shuf_m["b_ext_raw_bits_per_res"]), 4)

    msa_p = report.get("msa_panel")
    if isinstance(msa_p, dict):
        d64 = ((msa_p.get("by_depth") or {}).get("D_64") or {}).get("aligned_col_align_on")
        if isinstance(d64, dict):
            if d64.get("b_ext_vs_empty_raw_bits_per_res") is not None:
                row["msa_D64_b_ext_vs_empty"] = round(float(d64["b_ext_vs_empty_raw_bits_per_res"]), 4)
            if d64.get("b_ext_vs_shuffled_raw_bits_per_res") is not None:
                row["msa_D64_b_ext_vs_shuffled"] = round(float(d64["b_ext_vs_shuffled_raw_bits_per_res"]), 4)
    return row


def _model_slug(model_spec: str) -> str:
    return model_spec.replace("/", "_").replace(":", "_")


def _is_structure_only_model(
    model_spec: str,
    *,
    family: str,
    model_root: Path | None,
) -> bool:
    """Return True if ``model_spec`` evaluates only the 3D panel (i.e. ProteinMPNN)."""
    fam = (family or "auto").strip().lower()
    if fam == "proteinmpnn":
        return True
    if fam != "auto":
        return False
    canon_id = resolve_open_audit_arm_id(model_spec)
    if canon_id in PROTEINMPNN_SPECS or "proteinmpnn" in model_spec.lower():
        return True
    try:
        ckpt_dir = _resolve_local_dir(model_spec, model_root=model_root)
    except Exception:
        return False
    return _detect_family_from_dir(ckpt_dir, model_spec) == "proteinmpnn"


def _infer_seq_ref_from_report(report: dict[str, Any]) -> float | None:
    prim = (report.get("model") or {}).get("primary_readout")
    if not prim:
        return None
    seq_sp = report.get("sequence_splits") or {}
    uf_sp = (
        seq_sp.get("unseen_fold_af3_length_matched")
        or seq_sp.get("unseen_fold_denovo_zero_hit")
        or {}
    )
    dn = uf_sp.get(prim)
    if isinstance(dn, dict) and isinstance(dn.get("bits_per_res"), (int, float)):
        return float(dn["bits_per_res"])
    return None


def _build_single_model_worker_cmd(
    args: argparse.Namespace,
    model_spec: str,
    *,
    out_dir: Path,
    seq_reference_bits: float | None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--bundle-dir",
        str(args.bundle_dir),
        "--models",
        str(model_spec),
        "--family",
        str(args.family),
        "--out-dir",
        str(out_dir),
        "--device",
        "auto",
        "--dtype",
        str(args.dtype),
        "--batch-size",
        str(args.batch_size),
        "--n-mlm15-draws",
        str(args.n_mlm15_draws),
        "--n-loo-probes",
        str(args.n_loo_probes),
        "--n-mdm-strata",
        str(args.n_mdm_strata),
        "--max-seqs-per-bucket",
        str(args.max_seqs_per_bucket),
        "--max-seqs-per-split",
        str(args.max_seqs_per_split),
        "--max-panel-per-group",
        str(args.max_panel_per_group),
        "--seed",
        str(args.seed),
        "--no-multi-gpu",
        "--skip-summary",
    ]
    if args.model_root is not None:
        cmd.extend(["--model-root", str(args.model_root)])
    if args.struct_tokenizer_path is not None:
        cmd.extend(["--struct-tokenizer-path", str(args.struct_tokenizer_path)])
    if args.msa_panel_jsonl is not None:
        cmd.extend(["--msa-panel-jsonl", str(args.msa_panel_jsonl)])
    if args.progen2_bidirectional:
        cmd.append("--progen2-bidirectional")
    if seq_reference_bits is not None:
        cmd.extend(["--seq-reference-bits", repr(float(seq_reference_bits))])
    return cmd


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    bundle = OpenAuditBundle(args.bundle_dir)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_list = _expand_model_list(args.models)
    headlines: list[dict[str, Any]] = []
    inferred_seq_ref = args.seq_reference_bits

    gpu_ids = resolve_visible_gpu_ids(args.gpus or None)
    use_multi_gpu_queue = (
        not args.no_multi_gpu
        and os.environ.get("PLM_DISABLE_AUTOSPAWN", "0") != "1"
        and len(model_list) >= 2
        and len(gpu_ids) >= 2
        and args.device.strip().lower() in ("", "auto")
    )

    if use_multi_gpu_queue:
        sequence_models = [
            m
            for m in model_list
            if not _is_structure_only_model(m, family=args.family, model_root=args.model_root)
        ]
        structure_only_models = [
            m
            for m in model_list
            if _is_structure_only_model(m, family=args.family, model_root=args.model_root)
        ]

        if sequence_models:
            run_multi_gpu_job_queue(
                sequence_models,
                lambda _idx, m_spec, _gpu_tok: _build_single_model_worker_cmd(
                    args,
                    m_spec,
                    out_dir=out_dir,
                    seq_reference_bits=inferred_seq_ref,
                ),
                gpus=gpu_ids,
                label="open-model-audit-sequence-models",
            )
            if inferred_seq_ref is None:
                for m_spec in sequence_models:
                    rep_path = out_dir / f"audit_{_model_slug(m_spec)}.json"
                    if rep_path.is_file():
                        rep_doc = load_infosd_json(rep_path)
                        cand_ref = _infer_seq_ref_from_report(rep_doc)
                        if cand_ref is not None:
                            inferred_seq_ref = cand_ref
                            break

        if structure_only_models:
            run_multi_gpu_job_queue(
                structure_only_models,
                lambda _idx, m_spec, _gpu_tok: _build_single_model_worker_cmd(
                    args,
                    m_spec,
                    out_dir=out_dir,
                    seq_reference_bits=inferred_seq_ref,
                ),
                gpus=gpu_ids,
                label="open-model-audit-structure-only-models",
            )

        for m_spec in model_list:
            rep_path = out_dir / f"audit_{_model_slug(m_spec)}.json"
            rep_doc = load_infosd_json(rep_path)
            headlines.append(_compact_headline(rep_doc))

        if not args.skip_summary:
            summary_payload = {
                "bundle_dir": str(bundle.bundle_dir),
                "n_models": len(headlines),
                "headlines": headlines,
            }
            write_json_with_sha256(out_dir / "audit_summary.json", summary_payload)
            print(json.dumps(summary_payload, indent=2), flush=True)
        return

    for model_spec in model_list:
        print(f"[open-audit] Loading {model_spec} on {args.device} ({args.dtype}) ...", flush=True)
        ev = load_open_audit_evaluator(
            model_spec,
            family=args.family,
            device=args.device,
            dtype=args.dtype,
            model_root=args.model_root,
            struct_tokenizer_path=args.struct_tokenizer_path,
            progen2_bidirectional=args.progen2_bidirectional,
        )
        report = run_audit_for_model(
            ev,
            bundle,
            batch_size=args.batch_size,
            n_mlm15_draws=args.n_mlm15_draws,
            n_loo_probes=args.n_loo_probes,
            n_mdm_strata=args.n_mdm_strata,
            max_seqs_per_bucket=args.max_seqs_per_bucket,
            max_seqs_per_split=args.max_seqs_per_split,
            max_panel_per_group=args.max_panel_per_group,
            eval_seed=args.seed,
            seq_reference_bits=inferred_seq_ref,
            msa_panel_path=args.msa_panel_jsonl,
        )
        if inferred_seq_ref is None and ev.supports_sequence_splits:
            cand_ref = _infer_seq_ref_from_report(report)
            if cand_ref is not None:
                inferred_seq_ref = cand_ref

        slug = _model_slug(model_spec)
        write_json_with_sha256(out_dir / f"audit_{slug}.json", report)
        hl = _compact_headline(report)
        headlines.append(hl)
        print(f"[open-audit] Finished {model_spec}: {json.dumps(hl)}", flush=True)

        del ev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not args.skip_summary:
        summary_payload = {
            "bundle_dir": str(bundle.bundle_dir),
            "n_models": len(headlines),
            "headlines": headlines,
        }
        write_json_with_sha256(out_dir / "audit_summary.json", summary_payload)
        print(json.dumps(summary_payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
