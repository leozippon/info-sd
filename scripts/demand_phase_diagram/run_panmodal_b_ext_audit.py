#!/usr/bin/env python3
"""Run the Pan-Modal External Supply B_ext(Z) Audit across MSA, Env/Tag, and 3D Structure modalities.

Produces strictly 20-AA renormalized (H0 = log2(20) = 4.321928 bits/res), Eq. (3b)
temperature-calibrated, resumable per-model JSON reports and a unified Pan-Modal
B_ext(Z) comparison table (JSON + SHA-256 + Markdown).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.distributed_eval import (  # noqa: E402
    cleanup_standalone_eval_dist,
    init_standalone_eval_dist,
    maybe_autospawn_torchrun,
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.infosd.open_model_audit.cohort import OpenAuditBundle  # noqa: E402
from src.infosd.open_model_audit.metrics import (  # noqa: E402
    DEFAULT_LOO_PROBES,
    DEFAULT_MDM_STRATA,
    DEFAULT_MLM15_DRAWS,
    H0_BITS,
)
from src.infosd.supply_demand.panmodal_b_ext import (  # noqa: E402
    PANMODAL_REPORT_SCHEMA,
    PRIME_690M_ARCHITECTURAL_NOTE,
    build_msa_panel_with_diamond,
    build_unified_panmodal_summary,
    evaluate_3d_shuffled_backfill,
    evaluate_esm3_non3d_tracks,
    evaluate_msa_b_ext_panel,
    evaluate_tag_b_ext_panel,
    extract_ec_tag_panel,
    extract_swissprot_go_function_panel,
    extract_swissprot_topt_panel,
    load_msa_panel,
    load_msa_b_ext_evaluator,
    load_tag_b_ext_evaluator,
    load_tag_panel_jsonl,
    render_panmodal_markdown_table,
    save_tag_panel_jsonl,
    write_panmodal_report,
)
from src.infosd.supply_demand.spec import slugify_token  # noqa: E402


def _default_data_root() -> Path:
    for cand in (
        REPO_ROOT,
        Path("/Data/lzp/plm-capability-boundaries"),
    ):
        if (cand / "data").is_dir():
            return cand
    return REPO_ROOT


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    data_root = _default_data_root()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "output/panmodal_b_ext",
        help="Output directory for resumable per-model reports and unified Pan-Modal summary.",
    )
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=data_root / "output/open_audit_bundle",
        help="Path to the built open_audit_bundle directory.",
    )
    p.add_argument(
        "--open-audit-dir",
        type=Path,
        default=REPO_ROOT / "output/open_model_audit",
        help="Existing open_model_audit JSON directory to join 3D structure measurements.",
    )
    p.add_argument(
        "--multimodal-summary",
        type=Path,
        default=data_root / "results/demand_and_phase_transitions/phase_diagram_63/campaign_summaries/multimodal_supply_demand_summary.json",
        help="Path to multimodal_supply_demand_summary.json for controlled struct_cond reference rows.",
    )
    p.add_argument("--device", type=str, default="auto", help="Torch device (auto, cuda:0, cpu).")
    p.add_argument("--dtype", type=str, default="float32", help="Inference dtype (float32, bfloat16, float16).")
    p.add_argument("--model-root", type=Path, default=None, help="Optional base directory for model weights.")
    p.add_argument("--seed", type=int, default=20261129, help="Deterministic evaluation seed.")
    p.add_argument("--overwrite", action="store_true", help="Recompute reports even if output JSON already exists.")

    # Modality A: Homologous MSA
    p.add_argument(
        "--build-msa-panel",
        action="store_true",
        help="Build MSA JSONL panel via DIAMOND blastp before running MSA models.",
    )
    p.add_argument(
        "--msa-split",
        type=str,
        default="unseen_homolog",
        choices=["unseen_homolog", "paired_3d_panel", "unseen_fold", "seen_cath_matched"],
        help="Which open_audit_bundle split to query when building the MSA panel.",
    )
    p.add_argument(
        "--msa-panel",
        type=Path,
        default=None,
        help="Path to MSA panel JSONL or directory of .a3m/.fasta alignments.",
    )
    p.add_argument(
        "--diamond-bin",
        type=Path,
        default=data_root / "external/tools/diamond/diamond",
        help="Path to DIAMOND binary for MSA retrieval.",
    )
    p.add_argument(
        "--diamond-db",
        type=Path,
        default=data_root / "data/pairwise_assets/uniref90_2026_03/uniref90_full.dmnd",
        help="Path to DIAMOND database (UniRef90 or UniRef50 .dmnd) for MSA retrieval.",
    )
    p.add_argument("--diamond-threads", type=int, default=8, help="CPU threads for DIAMOND blastp.")
    p.add_argument(
        "--msa-models",
        type=str,
        default="",
        help="Comma-separated MSA models to evaluate (msa-transformer-100m,dayhoff-3b-msa,protgpt3-msa).",
    )
    p.add_argument("--max-msa-depth", type=int, default=64, help="Max MSA rows fed to MSA-Transformer.")
    p.add_argument("--budget-tokens", type=int, default=4096, help="Prompt+query token budget for causal MSA models.")
    p.add_argument("--skip-natural-strata", action="store_true", help="Skip natural N_eff strata evaluation.")
    p.add_argument("--skip-controlled-ladder", action="store_true", help="Skip controlled subsampled N_eff ladder.")

    # Modality B: Environment & Functional Tags
    p.add_argument(
        "--sprot-xml",
        type=Path,
        default=data_root / "data/swissprot/uniprot_sprot.xml.gz",
        help="Swiss-Prot XML (.xml.gz) source for quantitative T_opt and GO/function annotations.",
    )
    p.add_argument(
        "--ec-fasta",
        type=Path,
        default=data_root / "data/zymctrl/ec_labeled_swissprot.fasta",
        help="EC-annotated Swiss-Prot FASTA source for ZymCTRL EC tag panel.",
    )
    p.add_argument("--build-topt-panel", action="store_true", help="Extract decontaminated T_opt panel JSONL.")
    p.add_argument("--build-ec-panel", action="store_true", help="Extract EC-tag panel JSONL.")
    p.add_argument("--build-go-panel", action="store_true", help="Extract GO/function panel JSONL.")
    p.add_argument("--topt-panel", type=Path, default=None, help="Path to T_opt tag panel JSONL.")
    p.add_argument("--ec-panel", type=Path, default=None, help="Path to EC tag panel JSONL.")
    p.add_argument("--go-panel", type=Path, default=None, help="Path to GO/function tag panel JSONL.")
    p.add_argument(
        "--tag-models",
        type=str,
        default="",
        help="Comma-separated model:panel pairs (e.g. 'instructprotein:topt,instructprotein:go,zymctrl:ec').",
    )

    # Modality C: 3D Structure Shuffled Backfill & ESM-3 Non-3D Tracks
    p.add_argument(
        "--struct3d-models",
        type=str,
        default="",
        help="Comma-separated 3D models to backfill vs_shuffled on paired_3d_panel (e.g. 'saprot-35m,saprot-650m,proteinmpnn-v-020,dplm2-150m,esm3-sm-open-v1').",
    )
    p.add_argument(
        "--esm3-non3d-tracks",
        type=str,
        default="",
        help="Comma-separated ESM-3 non-3D input tracks to evaluate (ss8,sasa,function).",
    )

    # Shared evaluation knobs (escape %% in help strings!)
    p.add_argument("--batch-size", type=int, default=8, help="Batch size for masked/3D forward passes.")
    p.add_argument("--n-mlm15-draws", type=int, default=DEFAULT_MLM15_DRAWS, help="Deterministic 15%% mask draws per sequence.")
    p.add_argument("--n-loo-probes", type=int, default=DEFAULT_LOO_PROBES, help="Deterministic single-site LOO probes per sequence.")
    p.add_argument("--n-mdm-strata", type=int, default=DEFAULT_MDM_STRATA, help="Deterministic MDM/OA strata for 3D/ESM-3 eval.")
    p.add_argument("--max-queries", type=int, default=0, help="Optional cap on queries per panel (0 = full panel).")
    p.add_argument(
        "--max-panel-per-group",
        type=int,
        default=0,
        help="Optional cap per domain_group on paired_3d_panel (0 = full 64+64).",
    )
    p.add_argument(
        "--summarize-only",
        action="store_true",
        help="Skip all model runs and only rebuild the unified Pan-Modal summary JSON + Markdown.",
    )
    p.add_argument(
        "--mirror-summary",
        type=Path,
        action="append",
        default=[],
        help="Optional additional JSON path(s) to mirror panmodal_b_ext_summary.json (+ .sha256).",
    )
    p.add_argument("--git-commit", type=str, default=None, help="Optional git commit hash override.")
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


def _load_bundle_if_present(bundle_dir: Path) -> OpenAuditBundle | None:
    if (bundle_dir / "bundle_manifest.json").is_file():
        return OpenAuditBundle(bundle_dir)
    return None


def _bundle_excluded_hashes(bundle: OpenAuditBundle | None) -> set[str]:
    if bundle is None:
        return set()
    hashes: set[str] = set()
    for split_recs in (bundle.seen_pretrain_buckets, bundle.seen_cath_matched):
        for r in split_recs:
            hashes.add(r.seq_sha256)
    return hashes


def _is_valid_cached_report(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("schema_version") == PANMODAL_REPORT_SCHEMA
    except Exception:
        return False


def _write_unified_summary(args: argparse.Namespace, out_dir: Path) -> None:
    summary = build_unified_panmodal_summary(
        out_dir,
        open_audit_dir=args.open_audit_dir if args.open_audit_dir.is_dir() else None,
        multimodal_summary_path=args.multimodal_summary if args.multimodal_summary.is_file() else None,
        bundle_dir=args.bundle_dir,
        git_commit=args.git_commit,
    )
    summary_path = out_dir / "panmodal_b_ext_summary.json"
    write_panmodal_report(summary_path, summary)
    for mirror_p in args.mirror_summary:
        write_panmodal_report(mirror_p.expanduser().resolve(), summary)
    md_path = out_dir / "panmodal_b_ext_table.md"
    md_path.write_text(render_panmodal_markdown_table(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary_json": str(summary_path),
                "summary_md": str(md_path),
                "row_origin_counts": summary["row_origin_counts"],
                "counts": summary["counts"],
            },
            indent=2,
        ),
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_bundle_if_present(args.bundle_dir)
    excl_hashes = _bundle_excluded_hashes(bundle)

    if args.summarize_only:
        _write_unified_summary(args, out_dir)
        return

    is_ddp_child = int(os.environ.get("WORLD_SIZE", "1")) > 1
    is_builder_rank = not is_ddp_child or int(os.environ.get("RANK", "0")) == 0

    msa_panel_path = args.msa_panel or (panels_dir / f"msa_{args.msa_split}.jsonl")
    topt_panel_path = args.topt_panel or (panels_dir / "topt_swissprot_panel.jsonl")
    ec_panel_path = args.ec_panel or (panels_dir / "ec_tag_panel.jsonl")
    go_panel_path = args.go_panel or (panels_dir / "go_function_panel.jsonl")

    # ------------------------------------------------------------------ #
    # Panel Construction (CPU-only, executed once on coordinator/rank 0)
    # ------------------------------------------------------------------ #
    if is_builder_rank:
        if args.build_msa_panel:
            if bundle is None:
                raise FileNotFoundError(f"open_audit_bundle required to build MSA panel: {args.bundle_dir}")
            split_map = {
                "unseen_homolog": bundle.unseen_homolog,
                "paired_3d_panel": bundle.paired_3d_panel,
                "unseen_fold": bundle.unseen_fold,
                "seen_cath_matched": bundle.seen_cath_matched,
            }
            queries = list(split_map[args.msa_split])
            if args.max_queries > 0:
                queries = queries[: args.max_queries]
            print(
                f"[panmodal] Building MSA panel ({len(queries)} queries from {args.msa_split}) -> {msa_panel_path}",
                flush=True,
            )
            recs = build_msa_panel_with_diamond(
                queries,
                diamond_bin=args.diamond_bin,
                diamond_db=args.diamond_db,
                out_jsonl=msa_panel_path,
                threads=args.diamond_threads,
            )
            print(f"[panmodal] Built MSA panel: {len(recs)} records", flush=True)

        if args.build_topt_panel:
            print(f"[panmodal] Extracting Swiss-Prot T_opt panel -> {topt_panel_path}", flush=True)
            t_recs = extract_swissprot_topt_panel(
                args.sprot_xml,
                excluded_seq_hashes=excl_hashes,
                max_per_regime=max(1, args.max_queries // 4) if args.max_queries > 0 else 128,
                seed=args.seed,
            )
            save_tag_panel_jsonl(topt_panel_path, t_recs)
            print(f"[panmodal] Saved T_opt panel: {len(t_recs)} records", flush=True)

        if args.build_ec_panel:
            print(f"[panmodal] Extracting EC tag panel -> {ec_panel_path}", flush=True)
            ec_recs = extract_ec_tag_panel(
                args.ec_fasta,
                bundle_records=bundle.unseen_homolog if bundle is not None else None,
                excluded_seq_hashes=excl_hashes,
                max_records=args.max_queries if args.max_queries > 0 else 512,
                seed=args.seed,
            )
            save_tag_panel_jsonl(ec_panel_path, ec_recs)
            print(f"[panmodal] Saved EC panel: {len(ec_recs)} records", flush=True)

        if args.build_go_panel:
            print(f"[panmodal] Extracting Swiss-Prot GO/function panel -> {go_panel_path}", flush=True)
            go_recs = extract_swissprot_go_function_panel(
                args.sprot_xml,
                bundle_records=bundle.unseen_homolog if bundle is not None else None,
                excluded_seq_hashes=excl_hashes,
                max_records=args.max_queries if args.max_queries > 0 else 256,
                seed=args.seed,
            )
            save_tag_panel_jsonl(go_panel_path, go_recs)
            print(f"[panmodal] Saved GO/function panel: {len(go_recs)} records", flush=True)

    # Validate arguments and enumerate uncached pending jobs up front
    msa_models = [m.strip() for m in args.msa_models.split(",") if m.strip()]
    tag_specs = [m.strip() for m in args.tag_models.split(",") if m.strip()]
    s3d_models = [m.strip() for m in args.struct3d_models.split(",") if m.strip()]
    esm3_tracks = [t.strip() for t in args.esm3_non3d_tracks.split(",") if t.strip()]

    panel_lookup = {
        "topt": (topt_panel_path, "env_topt_tag"),
        "ec": (ec_panel_path, "func_ec_tag"),
        "go": (go_panel_path, "func_go_text_tag"),
    }
    parsed_tag_specs: list[tuple[str, str, str, Path, str]] = []
    for spec_str in tag_specs:
        if ":" in spec_str:
            m_spec, p_key = [x.strip() for x in spec_str.split(":", 1)]
        else:
            m_spec = spec_str
            p_key = "ec" if "zymctrl" in m_spec.lower() else "topt"
        if "prime" in m_spec.lower():
            raise ValueError(PRIME_690M_ARCHITECTURAL_NOTE)
        if p_key not in panel_lookup:
            raise ValueError(f"Unknown tag panel key {p_key!r}; expected one of {sorted(panel_lookup)}")
        p_path, subtype = panel_lookup[p_key]
        parsed_tag_specs.append((spec_str, m_spec, p_key, p_path, subtype))

    if s3d_models and bundle is None:
        raise FileNotFoundError(f"open_audit_bundle required for 3D backfill: {args.bundle_dir}")
    if esm3_tracks and bundle is None:
        raise FileNotFoundError(f"open_audit_bundle required for ESM-3 tracks: {args.bundle_dir}")

    pending_jobs: list[tuple[str, str]] = []
    for model_spec in msa_models:
        rep_path = out_dir / f"panmodal_msa_{slugify_token(model_spec)}.json"
        if args.overwrite or not _is_valid_cached_report(rep_path):
            pending_jobs.append(("--msa-models", model_spec))
    for spec_str, m_spec, p_key, _p_path, _subtype in parsed_tag_specs:
        rep_path = out_dir / f"panmodal_tag_{slugify_token(f'{m_spec}_{p_key}')}.json"
        if args.overwrite or not _is_valid_cached_report(rep_path):
            pending_jobs.append(("--tag-models", spec_str))
    for model_spec in s3d_models:
        rep_path = out_dir / f"panmodal_3d_{slugify_token(model_spec)}.json"
        if args.overwrite or not _is_valid_cached_report(rep_path):
            pending_jobs.append(("--struct3d-models", model_spec))
    if esm3_tracks:
        rep_path = out_dir / "panmodal_esm3_non3d_tracks.json"
        if args.overwrite or not _is_valid_cached_report(rep_path):
            pending_jobs.append(("--esm3-non3d-tracks", ",".join(esm3_tracks)))

    vis_gpus = _resolve_multi_gpu_slots(args, raw_argv)
    if len(vis_gpus) >= 2 and len(pending_jobs) >= 2:
        script_path = str(Path(__file__).resolve())
        base_args = _strip_cli_flags(
            raw_argv,
            value_flags={
                "--msa-models",
                "--tag-models",
                "--struct3d-models",
                "--esm3-non3d-tracks",
                "--msa-panel",
                "--topt-panel",
                "--ec-panel",
                "--go-panel",
                "--device",
                "--gpus",
                "--mirror-summary",
            },
            bool_flags={
                "--build-msa-panel",
                "--build-topt-panel",
                "--build-ec-panel",
                "--build-go-panel",
                "--no-multi-gpu",
                "--worker-no-summary",
                "--summarize-only",
            },
        )
        panel_args = [
            "--msa-panel",
            str(msa_panel_path),
            "--topt-panel",
            str(topt_panel_path),
            "--ec-panel",
            str(ec_panel_path),
            "--go-panel",
            str(go_panel_path),
        ]
        run_multi_gpu_job_queue(
            pending_jobs,
            lambda _idx, item, gpu_tok: [
                sys.executable,
                script_path,
                *base_args,
                *panel_args,
                item[0],
                item[1],
                "--device",
                _worker_device_for_slot(args.device, gpu_tok),
                "--no-multi-gpu",
                "--worker-no-summary",
            ],
            gpus=vis_gpus,
            label="panmodal-b-ext",
        )
        if not args.worker_no_summary:
            _write_unified_summary(args, out_dir)
        return

    if (
        len(vis_gpus) >= 2
        and len(pending_jobs) == 1
        and not str(args.device).strip().lower().startswith("cpu")
        and all(g not in ("", "-1") for g in vis_gpus)
    ):
        child_argv = _strip_cli_flags(
            raw_argv,
            value_flags={"--msa-panel", "--topt-panel", "--ec-panel", "--go-panel"},
            bool_flags={"--build-msa-panel", "--build-topt-panel", "--build-ec-panel", "--build-go-panel"},
        ) + [
            "--msa-panel",
            str(msa_panel_path),
            "--topt-panel",
            str(topt_panel_path),
            "--ec-panel",
            str(ec_panel_path),
            "--go-panel",
            str(go_panel_path),
        ]
        rc = maybe_autospawn_torchrun(child_argv, script_path=__file__)
        if rc is not None:
            if rc != 0:
                raise SystemExit(rc)
            return

    explicit_dev = _extract_cli_flag(raw_argv, "--device")
    ctx, dist_dev, owns_pg = init_standalone_eval_dist(
        preferred_device=args.device if (explicit_dev is not None and args.device != "auto") else None
    )
    if ctx.is_distributed and dist.is_initialized():
        dist.barrier()
    eff_device = str(dist_dev) if ctx.world_size > 1 else args.device

    try:
        # ------------------------------------------------------------------ #
        # Modality A: Homologous MSA Models
        # ------------------------------------------------------------------ #
        if msa_models:
            msa_records = load_msa_panel(msa_panel_path, max_records=args.max_queries)
            for model_spec in msa_models:
                slug = slugify_token(model_spec)
                rep_path = out_dir / f"panmodal_msa_{slug}.json"
                if not args.overwrite and _is_valid_cached_report(rep_path):
                    if ctx.is_rank0:
                        print(f"[panmodal] Skipping cached {rep_path.name}", flush=True)
                    continue
                t0 = time.monotonic()
                if ctx.is_rank0:
                    print(f"[panmodal] Running MSA B_ext for {model_spec} on {len(msa_records)} queries ...", flush=True)
                ev = load_msa_b_ext_evaluator(
                    model_spec,
                    device=eff_device,
                    dtype=args.dtype,
                    model_root=args.model_root,
                    n_mlm15_draws=args.n_mlm15_draws,
                    max_msa_depth=args.max_msa_depth,
                    budget_tokens=args.budget_tokens,
                    batch_size=args.batch_size,
                )
                results = evaluate_msa_b_ext_panel(
                    ev,
                    msa_records,
                    eval_natural_strata=not args.skip_natural_strata,
                    eval_controlled_ladder=not args.skip_controlled_ladder,
                    max_msa_rows=max(256, args.max_msa_depth),
                    eval_seed=args.seed,
                    rank=ctx.rank,
                    world_size=ctx.world_size,
                )
                report: dict[str, Any] = {
                    "schema_version": PANMODAL_REPORT_SCHEMA,
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                    "modality": "msa",
                    "modality_subtype": "homologous_msa",
                    "model": ev.metadata(),
                    "panel_name": msa_panel_path.stem,
                    "eval_config": {
                        "H0_bits_aa20": H0_BITS,
                        "n_mlm15_draws": int(args.n_mlm15_draws),
                        "max_msa_depth": int(args.max_msa_depth),
                        "budget_tokens": int(args.budget_tokens),
                        "eval_seed": int(args.seed),
                    },
                    "results": results,
                    "wall_seconds": round(time.monotonic() - t0, 3),
                }
                if ctx.is_rank0:
                    write_panmodal_report(rep_path, report)
                    print(f"[panmodal] Wrote {rep_path.name} ({report['wall_seconds']}s)", flush=True)
                del ev
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # ------------------------------------------------------------------ #
        # Modality B: Environmental & Functional Tag Models
        # ------------------------------------------------------------------ #
        for _spec_str, m_spec, p_key, p_path, subtype in parsed_tag_specs:
            slug = slugify_token(f"{m_spec}_{p_key}")
            rep_path = out_dir / f"panmodal_tag_{slug}.json"
            if not args.overwrite and _is_valid_cached_report(rep_path):
                if ctx.is_rank0:
                    print(f"[panmodal] Skipping cached {rep_path.name}", flush=True)
                continue
            tag_records = load_tag_panel_jsonl(p_path, max_records=args.max_queries)
            t0 = time.monotonic()
            if ctx.is_rank0:
                print(
                    f"[panmodal] Running Tag B_ext for {m_spec} ({subtype}) on {len(tag_records)} queries ...",
                    flush=True,
                )
            ev = load_tag_b_ext_evaluator(
                m_spec,
                tag_modality=subtype,
                device=eff_device,
                dtype=args.dtype,
                model_root=args.model_root,
            )
            results = evaluate_tag_b_ext_panel(
                ev,
                tag_records,
                eval_seed=args.seed,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            report = {
                "schema_version": PANMODAL_REPORT_SCHEMA,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                "modality": "env_or_tag",
                "modality_subtype": subtype,
                "model": ev.metadata(),
                "panel_name": p_path.stem,
                "eval_config": {"H0_bits_aa20": H0_BITS, "eval_seed": int(args.seed)},
                "results": results,
                "wall_seconds": round(time.monotonic() - t0, 3),
            }
            if ctx.is_rank0:
                write_panmodal_report(rep_path, report)
                print(f"[panmodal] Wrote {rep_path.name} ({report['wall_seconds']}s)", flush=True)
            del ev
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ------------------------------------------------------------------ #
        # Modality C: 3D Structure Shuffled Control Backfill
        # ------------------------------------------------------------------ #
        if s3d_models:
            assert bundle is not None
            for model_spec in s3d_models:
                slug = slugify_token(model_spec)
                rep_path = out_dir / f"panmodal_3d_{slug}.json"
                if not args.overwrite and _is_valid_cached_report(rep_path):
                    if ctx.is_rank0:
                        print(f"[panmodal] Skipping cached {rep_path.name}", flush=True)
                    continue
                if ctx.is_rank0:
                    print(f"[panmodal] Running 3D shuffled backfill for {model_spec} ...", flush=True)
                report = evaluate_3d_shuffled_backfill(
                    model_spec,
                    bundle,
                    device=eff_device,
                    dtype=args.dtype,
                    model_root=args.model_root,
                    batch_size=args.batch_size,
                    n_mlm15_draws=args.n_mlm15_draws,
                    n_loo_probes=args.n_loo_probes,
                    n_mdm_strata=args.n_mdm_strata,
                    max_panel_per_group=args.max_panel_per_group,
                    eval_seed=args.seed,
                    rank=ctx.rank,
                    world_size=ctx.world_size,
                )
                if ctx.is_rank0:
                    write_panmodal_report(rep_path, report)
                    print(f"[panmodal] Wrote {rep_path.name} ({report['wall_seconds']}s)", flush=True)

        # ------------------------------------------------------------------ #
        # ESM-3 Non-3D Auxiliary Input Tracks (ss8, sasa, function)
        # ------------------------------------------------------------------ #
        if esm3_tracks:
            assert bundle is not None
            rep_path = out_dir / "panmodal_esm3_non3d_tracks.json"
            if args.overwrite or not _is_valid_cached_report(rep_path):
                func_recs = (
                    load_tag_panel_jsonl(go_panel_path, max_records=args.max_queries)
                    if ("function" in esm3_tracks and go_panel_path.is_file())
                    else None
                )
                if ctx.is_rank0:
                    print(f"[panmodal] Running ESM-3 non-3D tracks {esm3_tracks} ...", flush=True)
                report = evaluate_esm3_non3d_tracks(
                    bundle,
                    tracks=esm3_tracks,
                    function_records=func_recs,
                    device=eff_device,
                    dtype="bfloat16" if args.dtype == "float32" else args.dtype,
                    model_root=args.model_root,
                    n_mlm15_draws=args.n_mlm15_draws,
                    n_mdm_strata=args.n_mdm_strata,
                    max_panel_per_group=args.max_panel_per_group,
                    eval_seed=args.seed,
                    rank=ctx.rank,
                    world_size=ctx.world_size,
                )
                if ctx.is_rank0:
                    write_panmodal_report(rep_path, report)
                    print(f"[panmodal] Wrote {rep_path.name} ({report['wall_seconds']}s)", flush=True)
            elif ctx.is_rank0:
                print(f"[panmodal] Skipping cached {rep_path.name}", flush=True)

        # ------------------------------------------------------------------ #
        # Unified Pan-Modal B_ext(Z) Table Assembly
        # ------------------------------------------------------------------ #
        if ctx.is_rank0 and not args.worker_no_summary:
            _write_unified_summary(args, out_dir)
    finally:
        cleanup_standalone_eval_dist(owns_pg)


if __name__ == "__main__":
    main()
