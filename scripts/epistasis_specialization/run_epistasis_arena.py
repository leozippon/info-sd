#!/usr/bin/env python3
"""CLI Entry Point for Multi-Mutant Epistasis Specialization Arena (Step 1–Step 3).

Supports:
  - `--pool-type {pure_random,hetero_synthetic,natural}`
  - `--train-mode {from_scratch,midtrain_from_wsd_fork}` (`--fork-checkpoint /path/to/*.wsd_fork.pt`)
  - Canonical converged flagship-fork WSD bifurcation recipe `L0_50MLM15_PureGeom` (`50%` standard
    `MLM-15%` + `50%` `L0_PureGeom` `(0, 15%]` with full-strength `aux_geom` supervision),
    plus `L0` / `L1` backward-compatible modes (`L2` / `L3a` / `L3b` marked deprecated & disabled
    in default schedules after natural-subset `M=2000` empirical ablations).
  - High-frequency atomic checkpointing (`--checkpoint-interval-sec 60.0`), POSIX `SIGTERM`
    Spot preemption handling, and online `Delta_cal <= 0.25 bits/res` guardrail monitoring.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import sys
import warnings

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch.distributed as dist  # noqa: E402

from scripts.epistasis_specialization.eval_epistasis_head_to_head import (  # noqa: E402
    is_head_to_head_eval_verified,
    main as run_head_to_head_eval_main,
)
from src.infosd.epistasis_specialization import (  # noqa: E402
    CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL,
    EPISTASIS_LEVELS,
    EPISTASIS_POOL_TYPES,
    EPISTASIS_TRACKS,
    EPISTASIS_TRAIN_MODES,
    EpistasisObjectiveConfig,
    EpistasisRunSpec,
    run_epistasis_training,
)
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ALL_ACTIVE_ARENA_FAMILIES,
    build_toy_arena_spec,
    slugify_token,
    solve_arena_scale,
)
from src.infosd.supply_demand.training import PREEMPT_EXIT_CODE  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-Mutant Epistasis Specialization Trainer & Eq. 3/5 Evaluator (Step 1-3)."
    )
    p.add_argument("--run-id", type=str, default=None, help="Stable semantic run identifier.")
    p.add_argument(
        "--pool-type",
        type=str,
        choices=EPISTASIS_POOL_TYPES,
        required=True,
        help="Training & evaluation corpus pool type.",
    )
    p.add_argument(
        "--train-mode",
        type=str,
        choices=EPISTASIS_TRAIN_MODES,
        default="from_scratch",
        help="Train from scratch or mid-train from a WSD steady-state fork checkpoint.",
    )
    p.add_argument(
        "--fork-checkpoint",
        type=Path,
        default=None,
        help="Path to `*.wsd_fork.pt` checkpoint (required when --train-mode=midtrain_from_wsd_fork).",
    )
    p.add_argument(
        "--arch-family",
        type=str,
        default="isd_champion_moe_attnres_se3",
        help=f"PanModalArena architecture family (e.g. one of {ALL_ACTIVE_ARENA_FAMILIES[:7]}).",
    )
    p.add_argument(
        "--scale-tier",
        type=str,
        default="2m",
        help="Model parameter scale tier ('toy', '2m', '8m', '35m', '150m', '350m', '650m', '1000m').",
    )
    p.add_argument(
        "--max-seq-len",
        type=int,
        default=512,
        help="Maximum sequence length supported by RoPE & padding.",
    )

    # Objective level & explicit OFF-by-default single-factor ablation switches
    p.add_argument(
        "--level",
        type=str,
        choices=EPISTASIS_LEVELS,
        default=CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL,
        help=(
            f"Canonical flagship-fork specialization recipe ({CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL!r}, default) "
            "or legacy L0/L1 baseline (L2/L3 deprecated)."
        ),
    )
    p.add_argument("--max-mask-fraction", type=float, default=0.15)
    p.add_argument(
        "--pocket-cluster-prob",
        type=float,
        default=None,
        help="Pocket clustering probability on low-mask draws (defaults to 1.0 for L0_50MLM15_PureGeom, 0.50 for L0).",
    )
    p.add_argument(
        "--mlm15-anchor-prob",
        type=float,
        default=None,
        help="Probability of standard MLM-15% anchor draw (defaults to 0.50 for L0_50MLM15_PureGeom, 0.0 for L0).",
    )
    p.add_argument("--mlm15-mask-prob", type=float, default=0.15)
    p.add_argument("--enable-l1-multipocket", action="store_true", default=False)
    p.add_argument("--enable-l1-uncertainty-weight", action="store_true", default=False)
    p.add_argument(
        "--enable-l2-path-sym",
        action="store_true",
        default=False,
        help="[DEPRECATED] Degraded natural-subset M=2000 overall ranking & NDCG@10%%; disabled in canonical schedules.",
    )
    p.add_argument("--l2-sym-weight", type=float, default=0.10)
    p.add_argument(
        "--enable-l3-pocket-geom-soften",
        action="store_true",
        default=False,
        help="[DEPRECATED] Degraded natural-subset M=2000 overall ranking & NDCG@10%%; disabled in canonical schedules.",
    )
    p.add_argument(
        "--enable-l3-continuous-moe",
        action="store_true",
        default=False,
        help="[DEPRECATED] Degraded natural-subset M=2000 overall ranking & NDCG@10%%; disabled in canonical schedules.",
    )

    # Optimization & Spot checkpointing
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument(
        "--milestone-epochs",
        type=str,
        default="2,4,8,12",
        help="Comma-separated 1-based milestone evaluation epochs.",
    )
    p.add_argument("--global-batch-size", type=int, default=64)
    p.add_argument("--micro-batch-size", type=int, default=32)
    p.add_argument("--optimizer", type=str, choices=("muon", "adamw"), default="muon")
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lr-schedule", type=str, choices=("wsd", "cosine"), default="wsd")
    p.add_argument("--cooldown-fraction", type=float, default=0.20)
    p.add_argument("--midtrain-lr-scale", type=float, default=0.50)
    p.add_argument("--precision", type=str, choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--checkpoint-interval-sec", type=float, default=60.0)
    p.add_argument("--eval-track", type=str, choices=EPISTASIS_TRACKS, default="pure_seq")
    p.add_argument("--max-eval-sequences", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261208)

    # Pool data paths & options
    p.add_argument("--pure-random-dir", type=Path, default=None)
    p.add_argument("--pure-random-n-sequences", type=int, default=None)
    p.add_argument("--capacity-ratio", type=float, default=1.0)
    p.add_argument("--hetero-bundle-dir", type=Path, default=None)
    p.add_argument("--natural-bundle-dir", type=Path, default=None)
    p.add_argument("--natural-arm-id", type=str, default="M500")

    # Execution & output
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where `runs/`, `checkpoints/`, and `live_status/` are written.",
    )
    p.add_argument("--device", type=str, default=None, help="Explicit torch device ('cpu', 'cuda:0', etc.).")
    p.add_argument("--force-rerun", action="store_true", default=False)

    # Optional StageC head-to-head evaluation hook (executes even if training receipt already completed!)
    p.add_argument(
        "--final-eval-json",
        type=Path,
        default=None,
        help="Optional StageC head-to-head evaluation receipt path; runs whenever missing or SHA-256 unverified.",
    )
    p.add_argument("--final-eval-id", type=str, default=None)
    p.add_argument("--final-eval-mlm15-checkpoint", type=Path, default=None)
    p.add_argument("--final-eval-l0-label", type=str, default="l0_epistasis")
    p.add_argument("--final-eval-mlm15-label", type=str, default="main_mlm_15")
    p.add_argument("--final-eval-cache-dir", type=Path, default=None)
    p.add_argument("--max-multimutants-per-assay", type=int, default=1024)
    return p


def _resolve_model_spec(arch_family: str, scale_tier: str, max_seq_len: int):
    tier_low = str(scale_tier).strip().lower()
    if tier_low in ("toy", "toy_64d"):
        return build_toy_arena_spec(arch_family, max_seq_len=max_seq_len)
    return solve_arena_scale(arch_family, tier_low, max_seq_len=max_seq_len)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.train_mode == "midtrain_from_wsd_fork" and args.fork_checkpoint is None:
        raise ValueError("--fork-checkpoint is required when --train-mode=midtrain_from_wsd_fork")
    if args.final_eval_json is not None and args.pool_type not in ("hetero_synthetic", "natural"):
        raise ValueError(
            f"--final-eval-json StageC evaluation requires --pool-type in ('hetero_synthetic', 'natural'), got {args.pool_type!r}"
        )

    model_spec = _resolve_model_spec(args.arch_family, args.scale_tier, int(args.max_seq_len))
    obj_cfg = EpistasisObjectiveConfig(
        level=args.level,
        max_mask_fraction=float(args.max_mask_fraction),
        pocket_cluster_prob=(float(args.pocket_cluster_prob) if args.pocket_cluster_prob is not None else None),
        mlm15_anchor_prob=(float(args.mlm15_anchor_prob) if args.mlm15_anchor_prob is not None else None),
        mlm15_mask_prob=float(args.mlm15_mask_prob),
        enable_l1_multipocket=bool(args.enable_l1_multipocket),
        enable_l1_uncertainty_weight=bool(args.enable_l1_uncertainty_weight),
        enable_l2_path_sym=bool(args.enable_l2_path_sym),
        l2_sym_weight=float(args.l2_sym_weight),
        enable_l3_pocket_geom_soften=bool(args.enable_l3_pocket_geom_soften),
        enable_l3_continuous_moe=bool(args.enable_l3_continuous_moe),
    )
    if obj_cfg.uses_deprecated_ablation:
        warnings.warn(
            f"Epistasis level/flag ({obj_cfg.level}) uses L2/L3a/L3b ablations that degraded natural-subset M=2000 "
            f"ranking & NDCG@10%. Canonical flagship-fork schedule is {CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL!r}.",
            DeprecationWarning,
            stacklevel=2,
        )

    milestones = tuple(
        int(tok.strip())
        for tok in str(args.milestone_epochs).split(",")
        if tok.strip()
    )
    run_id = args.run_id or slugify_token(
        f"epi_{args.pool_type}_{args.scale_tier}_{model_spec.arch_family}_{args.train_mode}_{obj_cfg.level}"
    )

    run_spec = EpistasisRunSpec(
        run_id=run_id,
        pool_type=args.pool_type,
        model_spec=model_spec,
        train_mode=args.train_mode,
        fork_checkpoint_name=(args.fork_checkpoint.name if args.fork_checkpoint is not None else None),
        objective_cfg=obj_cfg,
        epochs=int(args.epochs),
        milestone_epochs=milestones if milestones else (int(args.epochs),),
        global_batch_size=int(args.global_batch_size),
        micro_batch_size=int(args.micro_batch_size),
        optimizer=args.optimizer,
        muon_lr=float(args.muon_lr),
        weight_decay=float(args.weight_decay),
        lr_schedule=args.lr_schedule,
        cooldown_fraction=float(args.cooldown_fraction),
        midtrain_lr_scale=float(args.midtrain_lr_scale),
        precision=args.precision,
        checkpoint_interval_sec=float(args.checkpoint_interval_sec),
        eval_track=args.eval_track,
        max_eval_sequences=int(args.max_eval_sequences),
        seed=int(args.seed),
        capacity_ratio=float(args.capacity_ratio),
        pure_random_n_sequences=args.pure_random_n_sequences,
        natural_arm_id=args.natural_arm_id,
    )

    was_dist_initialized = dist.is_available() and dist.is_initialized()
    clean_completion = False
    try:
        receipt = run_epistasis_training(
            run_spec,
            output_dir=args.output_dir,
            fork_checkpoint=args.fork_checkpoint,
            pure_random_dir=args.pure_random_dir,
            hetero_bundle_dir=args.hetero_bundle_dir,
            natural_bundle_dir=args.natural_bundle_dir,
            device=args.device,
            force_rerun=bool(args.force_rerun),
        )

        summary_out = {
            "run_id": receipt["run_id"],
            "status": receipt["status"],
            "completed_epoch": receipt["completed_epoch"],
            "global_step": receipt["global_step"],
            "max_delta_cal_observed": receipt["max_delta_cal_observed"],
            "guardrail_violated": receipt["guardrail_violated"],
            "summary_metrics": receipt.get("summary_metrics"),
        }

        if receipt.get("status") == "preempted":
            is_rank0 = (not (dist.is_available() and dist.is_initialized())) or dist.get_rank() == 0
            if is_rank0:
                print(json.dumps(summary_out, indent=2, sort_keys=True), flush=True)
            clean_completion = True
            return int(PREEMPT_EXIT_CODE)

        if args.final_eval_json is not None:
            need_final_eval = bool(args.force_rerun) or (not is_head_to_head_eval_verified(args.final_eval_json))
            if need_final_eval:
                l0_ckpt_path = Path(args.output_dir) / "checkpoints" / f"{run_id}.pt"
                if not l0_ckpt_path.is_file():
                    raise FileNotFoundError(
                        f"Cannot execute StageC evaluation: trained checkpoint not found at {l0_ckpt_path}"
                    )
                eval_id = (
                    args.final_eval_id
                    or slugify_token(args.final_eval_json.stem)
                    or f"{run_id}_eval"
                )
                h2h_argv: list[str] = [
                    "--eval-id",
                    str(eval_id),
                    "--pool-type",
                    str(args.pool_type),
                    "--arch-family",
                    str(args.arch_family),
                    "--scale-tier",
                    str(args.scale_tier),
                    "--max-seq-len",
                    str(int(args.max_seq_len)),
                    "--l0-checkpoint",
                    str(l0_ckpt_path),
                    "--l0-label",
                    str(args.final_eval_l0_label),
                    "--natural-arm-id",
                    str(args.natural_arm_id),
                    "--max-eval-sequences",
                    str(int(args.max_eval_sequences)),
                    "--max-multimutants-per-assay",
                    str(int(args.max_multimutants_per_assay)),
                    "--precision",
                    str(args.precision),
                    "--seed",
                    str(int(args.seed)),
                    "--out-json",
                    str(args.final_eval_json),
                ]
                if args.final_eval_mlm15_checkpoint is not None:
                    h2h_argv.extend(
                        [
                            "--mlm15-checkpoint",
                            str(args.final_eval_mlm15_checkpoint),
                            "--mlm15-label",
                            str(args.final_eval_mlm15_label),
                        ]
                    )
                if args.hetero_bundle_dir is not None:
                    h2h_argv.extend(["--hetero-bundle-dir", str(args.hetero_bundle_dir)])
                if args.natural_bundle_dir is not None:
                    h2h_argv.extend(["--natural-bundle-dir", str(args.natural_bundle_dir)])
                if args.device is not None:
                    h2h_argv.extend(["--device", str(args.device)])
                if args.final_eval_cache_dir is not None:
                    h2h_argv.extend(["--cache-dir", str(args.final_eval_cache_dir)])

                eval_rc = run_head_to_head_eval_main(h2h_argv)
                if eval_rc != 0:
                    return int(eval_rc)
                if not is_head_to_head_eval_verified(args.final_eval_json):
                    raise RuntimeError(
                        f"StageC head-to-head evaluation returned rc=0 but receipt at {args.final_eval_json} "
                        f"failed SHA-256 / status verification."
                    )
            summary_out["final_eval_json"] = str(args.final_eval_json)
            summary_out["final_eval_executed"] = bool(need_final_eval)
            summary_out["final_eval_verified"] = True

        is_rank0 = (not (dist.is_available() and dist.is_initialized())) or dist.get_rank() == 0
        if is_rank0:
            print(json.dumps(summary_out, indent=2, sort_keys=True), flush=True)
        clean_completion = True
        return 0
    finally:
        owns_pg = (
            (not was_dist_initialized)
            and dist.is_available()
            and dist.is_initialized()
            and int(os.environ.get("WORLD_SIZE", "1")) > 1
        )
        if clean_completion and owns_pg:
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
