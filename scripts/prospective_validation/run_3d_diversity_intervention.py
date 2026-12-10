#!/usr/bin/env python3
"""CLI for Medium-Scale (150M Model, 100M Natural True Tokens) 3D Structure Diversity & Shuffled-Pairing Intervention.

Subcommands (legacy `*-exp3*` aliases remain accepted):
  - `prepare-structure-arms`: Build fixed 100M-true-residue natural pool + 6 controlled 3D structural intervention arms.
  - `run-structure-arm`: Train one arm (one seed) strictly by realized non-padding tokens with pure-sequence milestones.
  - `evaluate-structure-arm`: Evaluate a checkpoint strictly in pure-sequence mode (`B_ext = 0`).
  - `summarize-structure-intervention`: Aggregate multi-endpoint trajectories, falsification contrasts, and crossovers.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import sys
from typing import Any

import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.distributed_eval import maybe_autospawn_torchrun  # noqa: E402
from src.infosd.panmodal_arena.megacorpus import enforce_cpu_only_worker_limits  # noqa: E402
from src.infosd.panmodal_arena.spec import ArenaModelSpec  # noqa: E402
from src.infosd.prospective_validation.geom_intervention import (  # noqa: E402
    ACCEPTED_STRUCTURE_DIVERSITY_RECEIPT_SCHEMAS,
    ARM_PAIRED_FULL_POOL_ID,
    ARM_PAIRED_HIGH_DIV_ID,
    ARM_PAIRED_LOW_DIV_ID,
    ARM_PAIRED_MID_DIV_ID,
    ARM_SHUFFLED_HIGH_DIV_ID,
    DEFAULT_CROSSOVER_FRACTIONS,
    DEFAULT_MATCHED_3D_CHAINS,
    DEFAULT_STRUCTURE_DIVERSITY_SUMMARY_FILENAME,
    STRUCTURE_DIVERSITY_ARM_IDS,
    StructureDiversityArmTrainConfig,
    canonicalize_structure_arm_id,
    evaluate_structure_diversity_arm_checkpoint,
    load_infosd_json_obj,
    load_structure_diversity_arms_manifest,
    lookup_structure_arm_manifest_entry,
    prepare_structure_diversity_arms,
    run_structure_diversity_arm,
    structure_arm_run_key,
    summarize_structure_diversity_intervention,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.corpus import sha256_file  # noqa: E402
from src.infosd.supply_demand.training import setup_distributed  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="150M / 100M-True-Token 3D Structural Diversity & Shuffled-Pairing Intervention"
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. prepare-structure-arms (legacy alias: prepare-exp3-arms)
    p_prep = sub.add_parser(
        "prepare-structure-arms",
        aliases=["prepare-exp3-arms"],
        help="Build fixed 100M true-residue natural sequence pool + 6 controlled structural intervention arms",
    )
    p_prep.add_argument("--megacorpus-root", type=Path, required=True, help="Zero-leakage megacorpus root")
    p_prep.add_argument("--output-dir", type=Path, required=True, help="Destination directory for 6-arm indices")
    p_prep.add_argument("--eval-bundle-dir", type=Path, default=None, help="Optional zero-leakage Stage2Bundle dir")
    p_prep.add_argument("--eval-arm-id", type=str, default="M2000")
    p_prep.add_argument("--target-seq-real-tokens", type=int, default=100_000_000)
    p_prep.add_argument(
        "--matched-3d-chains",
        type=int,
        default=DEFAULT_MATCHED_3D_CHAINS,
        help="Chain count N shared by the low/mid/high fold-diversity (and shuffled) arms",
    )
    p_prep.add_argument("--arch-family", type=str, default="isd_champion_moe_attnres_se3")
    p_prep.add_argument("--scale-tier", type=str, default="150m")
    p_prep.add_argument("--max-seq-len", type=int, default=1024)
    p_prep.add_argument("--struct-batch-ratio", type=float, default=0.25)
    p_prep.add_argument("--struct-dropout-prob", type=float, default=0.50)
    p_prep.add_argument("--lambda-contact", type=float, default=0.05)
    p_prep.add_argument("--lambda-burial", type=float, default=0.03)
    p_prep.add_argument("--total-realized-tokens", type=int, default=1_400_000_000)
    p_prep.add_argument("--milestone-every-realized-tokens", type=int, default=100_000_000)
    p_prep.add_argument("--derangement-window-size", type=int, default=64)
    p_prep.add_argument("--strict-shield-validation", action="store_true")
    p_prep.add_argument("--min-free-gib", type=float, default=0.1)
    p_prep.add_argument("--forbid-root-overlay", action="store_true")
    p_prep.add_argument("--threads", type=int, default=8)
    p_prep.add_argument("--seed", type=int, default=20261209)

    # 2. run-structure-arm (legacy alias: run-exp3-arm)
    p_run = sub.add_parser(
        "run-structure-arm",
        aliases=["run-exp3-arm"],
        help="Train one structural diversity intervention arm",
    )
    p_run.add_argument("--arms-dir", type=Path, required=True, help="Prepared 6-arm corpus directory")
    p_run.add_argument("--output-dir", type=Path, required=True, help="Output directory for receipts & checkpoints")
    p_run.add_argument(
        "--arm-id",
        type=canonicalize_structure_arm_id,
        required=True,
        choices=STRUCTURE_DIVERSITY_ARM_IDS,
    )
    p_run.add_argument("--eval-bundle-dir", type=Path, default=None)
    p_run.add_argument("--eval-arm-id", type=str, default=None)
    p_run.add_argument("--total-realized-tokens", type=int, default=None)
    p_run.add_argument("--milestone-every-realized-tokens", type=int, default=None)
    p_run.add_argument("--target-global-real-tokens", type=int, default=131_072)
    p_run.add_argument("--micro-batch-size", type=int, default=8)
    p_run.add_argument(
        "--use-sequence-packing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p_run.add_argument("--pack-max-tokens", type=int, default=2048)
    p_run.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p_run.add_argument("--muon-lr", type=float, default=0.02)
    p_run.add_argument("--weight-decay", type=float, default=0.01)
    p_run.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p_run.add_argument("--eval-batch-size", type=int, default=32)
    p_run.add_argument("--jacobian-batch-size", type=int, default=64)
    p_run.add_argument("--jacobian-mode", choices=("masked", "mutated_20aa"), default="masked")
    p_run.add_argument("--max-jacobian-domains", type=int, default=None)
    p_run.add_argument("--checkpoint-every-steps", type=int, default=500)
    p_run.add_argument("--stop-after-steps", type=int, default=None)
    p_run.add_argument("--device", type=str, default=None)
    p_run.add_argument("--single-gpu", action="store_true")
    p_run.add_argument("--seed", type=int, default=20261209, help="Training seed; receipts/checkpoints are keyed by it")

    # 3. evaluate-structure-arm (legacy alias: evaluate-exp3-arm)
    p_eval = sub.add_parser(
        "evaluate-structure-arm",
        aliases=["evaluate-exp3-arm"],
        help="Evaluate a structure-diversity intervention checkpoint strictly in pure-sequence mode (B_ext = 0)",
    )
    p_eval.add_argument("--checkpoint", type=Path, required=True)
    p_eval.add_argument("--eval-bundle-dir", type=Path, required=True)
    p_eval.add_argument("--output-json", type=Path, required=True)
    p_eval.add_argument("--eval-arm-id", type=str, default="M2000")
    p_eval.add_argument("--arch-family", type=str, default="isd_champion_moe_attnres_se3")
    p_eval.add_argument("--scale-tier", type=str, default="150m")
    p_eval.add_argument("--max-seq-len", type=int, default=1024)
    p_eval.add_argument("--eval-batch-size", type=int, default=32)
    p_eval.add_argument("--jacobian-batch-size", type=int, default=64)
    p_eval.add_argument("--jacobian-mode", choices=("masked", "mutated_20aa"), default="masked")
    p_eval.add_argument("--max-jacobian-domains", type=int, default=None)
    p_eval.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p_eval.add_argument("--device", type=str, default="cpu")
    p_eval.add_argument("--seed", type=int, default=20261209)

    # 4. summarize-structure-intervention (legacy alias: summarize-exp3)
    p_sum = sub.add_parser(
        "summarize-structure-intervention",
        aliases=["summarize-exp3"],
        help="Summarize completed structure-diversity arm receipts & interpolate token-efficiency crossovers",
    )
    p_sum.add_argument("--runs-dir", type=Path, required=True, help="Directory containing <arm_id>_seed<seed>.json receipts")
    p_sum.add_argument("--seed", type=int, default=20261209, help="Training seed whose arm receipts are summarized")
    p_sum.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help=f"Destination summary JSON path (defaults to <runs-dir>/../{DEFAULT_STRUCTURE_DIVERSITY_SUMMARY_FILENAME})",
    )
    p_sum.add_argument(
        "--threshold-fractions",
        type=str,
        default=",".join(f"{x:.2f}" for x in DEFAULT_CROSSOVER_FRACTIONS),
        help="Comma-separated fractions of pure_seq_0struct final delta_h_shared_cal",
    )

    return parser


def _cmd_prepare(args: argparse.Namespace) -> int:
    enforce_cpu_only_worker_limits(max_threads=min(24, max(1, int(args.threads))), nice_level=15)
    manifest = prepare_structure_diversity_arms(
        megacorpus_root=args.megacorpus_root,
        output_dir=args.output_dir,
        eval_bundle_dir=args.eval_bundle_dir,
        eval_arm_id=args.eval_arm_id,
        target_seq_real_tokens=int(args.target_seq_real_tokens),
        matched_3d_chains=int(args.matched_3d_chains),
        arch_family=args.arch_family,
        scale_tier=args.scale_tier,
        max_seq_len=int(args.max_seq_len),
        struct_batch_ratio=float(args.struct_batch_ratio),
        struct_dropout_prob=float(args.struct_dropout_prob),
        lambda_contact=float(args.lambda_contact),
        lambda_burial=float(args.lambda_burial),
        total_realized_tokens=int(args.total_realized_tokens),
        milestone_every_realized_tokens=int(args.milestone_every_realized_tokens),
        derangement_window_size=int(args.derangement_window_size),
        strict_shield_validation=bool(args.strict_shield_validation),
        min_free_gib=float(args.min_free_gib),
        forbid_root_overlay=bool(args.forbid_root_overlay),
        seed=int(args.seed),
    )
    arms = manifest["arms"]
    sel = manifest["arm_selection"]
    print(
        f"[structure-diversity-prepare] seq_tokens={manifest['realized_seq_real_tokens']:,} | "
        f"matched_chains={sel['matched_3d_chains']:,} | "
        f"families low/mid/high={arms[ARM_PAIRED_LOW_DIV_ID]['n_distinct_3d_families']:,}/"
        f"{arms[ARM_PAIRED_MID_DIV_ID]['n_distinct_3d_families']:,}/"
        f"{arms[ARM_PAIRED_HIGH_DIV_ID]['n_distinct_3d_families']:,} | "
        f"low_high_overlap={sel['low_high_chain_overlap_fraction']:.4f} | "
        f"shuffled_cross_family={arms[ARM_SHUFFLED_HIGH_DIV_ID]['derangement_audit']['cross_family_mismatch_rate']:.4f} | "
        f"full_pool_chains={arms[ARM_PAIRED_FULL_POOL_ID]['n_3d_chains']:,} -> {args.output_dir}",
        flush=True,
    )
    return 0


def _cmd_run(args: argparse.Namespace, raw_argv: Sequence[str]) -> int:
    if not bool(args.single_gpu) and (args.device is None or not str(args.device).startswith("cpu")):
        rc_spawn = maybe_autospawn_torchrun(list(raw_argv), script_path=Path(__file__).resolve())
        if rc_spawn is not None:
            return int(rc_spawn)

    _, arms_manifest = load_structure_diversity_arms_manifest(args.arms_dir)
    shared_bb = arms_manifest["shared_backbone"]
    arm_meta = lookup_structure_arm_manifest_entry(arms_manifest, args.arm_id)
    mspec = ArenaModelSpec.from_dict(shared_bb["model_spec"])

    tot_toks = int(
        args.total_realized_tokens
        if args.total_realized_tokens is not None
        else shared_bb["total_realized_tokens"]
    )
    ms_toks = int(
        args.milestone_every_realized_tokens
        if args.milestone_every_realized_tokens is not None
        else shared_bb["milestone_every_realized_tokens"]
    )
    cfg = StructureDiversityArmTrainConfig(
        arm_id=args.arm_id,
        model_spec=mspec,
        total_realized_tokens=tot_toks,
        milestone_every_realized_tokens=ms_toks,
        target_global_real_tokens=int(args.target_global_real_tokens),
        micro_batch_size=int(args.micro_batch_size),
        use_sequence_packing=bool(args.use_sequence_packing),
        pack_max_tokens=int(args.pack_max_tokens),
        struct_batch_ratio=float(arm_meta["struct_batch_ratio"]),
        struct_dropout_prob=float(arm_meta["struct_dropout_prob"]),
        aux_geom_enabled=bool(arm_meta["aux_geom_enabled"]),
        optimizer=str(args.optimizer),
        muon_lr=float(args.muon_lr),
        weight_decay=float(args.weight_decay),
        precision=str(args.precision),
        eval_batch_size=int(args.eval_batch_size),
        jacobian_batch_size=int(args.jacobian_batch_size),
        jacobian_mode=str(args.jacobian_mode),
        max_jacobian_domains=args.max_jacobian_domains,
        checkpoint_every_steps=int(args.checkpoint_every_steps),
        seed=int(args.seed),
    )

    ctx = setup_distributed(device=args.device)
    owns_pg = dist.is_available() and dist.is_initialized() and int(os.environ.get("WORLD_SIZE", "1")) > 1
    try:
        rec = run_structure_diversity_arm(
            cfg,
            arms_dir=args.arms_dir,
            output_dir=args.output_dir,
            eval_bundle_dir=args.eval_bundle_dir,
            eval_arm_id=args.eval_arm_id,
            ctx=ctx,
            stop_after_steps=args.stop_after_steps,
        )
        if ctx.rank == 0:
            fin = rec.get("final_milestone") or {}
            print(
                f"[structure-diversity-run] {structure_arm_run_key(cfg.arm_id, cfg.seed)} status={rec['status']} "
                f"realized_tokens={rec['realized_tokens_seen']:,} "
                f"delta_h_shared_cal={fin.get('delta_h_shared_cal')} "
                f"jacobian_p_at_l5={fin.get('jacobian_contact_p_at_l5')}",
                flush=True,
            )
        return 0
    finally:
        if owns_pg and dist.is_initialized():
            dist.destroy_process_group()


def _cmd_eval(args: argparse.Namespace) -> int:
    res = evaluate_structure_diversity_arm_checkpoint(
        args.checkpoint,
        eval_bundle_dir=args.eval_bundle_dir,
        output_json=args.output_json,
        eval_arm_id=args.eval_arm_id,
        arch_family=args.arch_family,
        scale_tier=args.scale_tier,
        max_seq_len=int(args.max_seq_len),
        eval_batch_size=int(args.eval_batch_size),
        jacobian_batch_size=int(args.jacobian_batch_size),
        jacobian_mode=str(args.jacobian_mode),
        max_jacobian_domains=args.max_jacobian_domains,
        precision=str(args.precision),
        device=args.device,
        eval_seed=int(args.seed),
    )
    print(
        f"[structure-diversity-eval] B_ext={res['B_ext']} delta_h_shared_cal={res['delta_h_shared_cal']:.4f} "
        f"delta_h_family={res['delta_h_family']:.4f} jacobian_p_at_l5={res['jacobian_contact_p_at_l5']:.4f} "
        f"-> {args.output_json}",
        flush=True,
    )
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    enforce_cpu_only_worker_limits(max_threads=4, nice_level=15)
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory does not exist: {runs_dir}")

    out_json = (
        Path(args.output_json)
        if args.output_json is not None
        else (runs_dir.resolve().parent / DEFAULT_STRUCTURE_DIVERSITY_SUMMARY_FILENAME)
    )

    receipts: list[dict[str, Any]] = []
    for jp in sorted(runs_dir.glob(f"*_seed{int(args.seed)}.json")):
        sidecar = Path(f"{jp}.sha256")
        if sidecar.is_file():
            parts = sidecar.read_text(encoding="utf-8").strip().split()
            if not parts or parts[0] != sha256_file(jp):
                raise RuntimeError(f"SHA-256 mismatch for receipt {jp}")
        doc = load_infosd_json_obj(jp)
        if doc.get("schema") in ACCEPTED_STRUCTURE_DIVERSITY_RECEIPT_SCHEMAS or "arm_id" in doc:
            receipts.append(doc)

    if not receipts:
        raise RuntimeError(f"No structure diversity arm receipts found in {runs_dir}")

    fracs = [float(x.strip()) for x in str(args.threshold_fractions).split(",") if x.strip()]
    summary = summarize_structure_diversity_intervention(receipts, threshold_fractions=fracs)
    write_json_with_sha256(out_json, summary)
    print(
        f"[structure-diversity-summarize] Summarized {summary['n_arms_summarized']} arms -> {out_json}",
        flush=True,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)
    if args.subcommand in ("prepare-structure-arms", "prepare-exp3-arms"):
        return _cmd_prepare(args)
    if args.subcommand in ("run-structure-arm", "run-exp3-arm"):
        return _cmd_run(args, raw_argv)
    if args.subcommand in ("evaluate-structure-arm", "evaluate-exp3-arm"):
        return _cmd_eval(args)
    if args.subcommand in ("summarize-structure-intervention", "summarize-exp3"):
        return _cmd_summarize(args)
    raise ValueError(f"Unknown subcommand {args.subcommand!r}")


if __name__ == "__main__":
    raise SystemExit(main())
