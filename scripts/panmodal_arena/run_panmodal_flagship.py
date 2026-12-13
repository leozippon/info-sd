#!/usr/bin/env python3
"""Multi-node / multi-GPU dual-track pan-modal flagship trainer CLI (`Track A` & `Track B`).

Production Track-A runs are launched on Xirang from `scripts/panmodal_arena/xirang/flagship_track_a_launch_spec.json`,
the single place where the run's size, budget, milestone interval and stopping settings are set. Every CLI run must
pass `--arch-family`, `--scale-tier` (a tier name or a total parameter count), `--total-tokens` and
`--milestone-checkpoint-every-tokens`; an open-ended Track A plateau must also pass `--warmup-tokens` and
`--online-slope-threshold` (its cooldown is derived at the trigger). Generic shape:

  torchrun --nnodes=<N> --nproc_per_node=8 scripts/panmodal_arena/run_panmodal_flagship.py \
    --track track_a_zero_leakage --arch-family <family> --scale-tier <tier> --megacorpus-root <root> \
    --index-dir <index_dir> --natural-bundle-dir <eval_bundle> --output-dir <out> --open-ended-wsd-plateau \
    --total-tokens <ceiling> --warmup-tokens <W> --online-slope-threshold <bits_per_res_per_epoch> \
    --milestone-checkpoint-every-tokens <M>

Track B (`--track track_b_open_comparable --track-b-mode fork_from_track_a_wsd_plateau`) forks from Track A's sealed
`ckpt_wsd_bifurcation_fork.pt` in the same output directory.
"""
from __future__ import annotations

import argparse
from collections.abc import MutableMapping, Sequence
import json
import os
from pathlib import Path
import sys


def keep_only_this_ranks_gpu(environ: MutableMapping[str, str]) -> None:
    """Under torchrun, leave this rank's process one visible GPU: its own.

    With all of a node's GPUs visible, every rank's process also holds 416 MiB on the node's first card (2.9 GiB from
    the seven other ranks of an 8-GPU node), which the largest model cannot spare there. CUDA reads the variable
    once, so this runs before torch is imported. An empty `CUDA_VISIBLE_DEVICES` (no GPU at all) is left as it is.
    """
    if "LOCAL_RANK" not in environ:
        return
    local_rank = int(environ["LOCAL_RANK"])
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)
    elif visible.strip():
        gpus = [g.strip() for g in visible.split(",")]
        if local_rank >= len(gpus):
            raise SystemExit(f"LOCAL_RANK={local_rank} has no GPU in CUDA_VISIBLE_DEVICES={visible!r}")
        environ["CUDA_VISIBLE_DEVICES"] = gpus[local_rank]


keep_only_this_ranks_gpu(os.environ)

import torch.distributed as dist  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.architectures.spec import slugify_token  # noqa: E402
from src.infosd.distributed_eval import maybe_autospawn_torchrun  # noqa: E402
from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_BRANCH_MODES,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    TRACK_B_ID,
    WSD_FORK_CHECKPOINT_FILENAME,
    Stage3BifurcationSpec,
)
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ArenaModelSpec,
    build_toy_arena_spec,
    default_arena_objective_for_family,
    solve_arena_scale,
)
from src.infosd.panmodal_arena.flagship import (  # noqa: E402
    FlagshipConfig,
    execute_flagship_run,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.training import setup_distributed  # noqa: E402


def _normalize_track_arg(raw_track: str) -> str:
    key = str(raw_track).strip().lower()
    if key in ("track_a", TRACK_A_ID, "zero_leakage"):
        return TRACK_A_ID
    if key in ("track_b", TRACK_B_ID, "open_comparable"):
        return TRACK_B_ID
    raise ValueError(f"Unsupported --track {raw_track!r}; expected {TRACK_A_ID!r} or {TRACK_B_ID!r}")


def _resolve_model_spec_from_args(args: argparse.Namespace) -> ArenaModelSpec:
    tier = str(args.scale_tier).strip()
    if tier.lower() in ("toy", "toy_64d"):
        return build_toy_arena_spec(args.arch_family, max_seq_len=int(args.max_seq_len))
    return solve_arena_scale(args.arch_family, int(tier) if tier.isdigit() else tier, max_seq_len=int(args.max_seq_len))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Dual-Track Pan-Modal Flagship Multi-Node DDP Trainer")
    p.add_argument("--config-json", type=Path, default=None, help="Load complete FlagshipConfig JSON")
    p.add_argument("--write-config-json", type=Path, default=None, help="Write resolved FlagshipConfig JSON")
    p.add_argument("--dry-run", action="store_true", help="Validate/emit config without starting training")

    p.add_argument(
        "--track",
        type=str,
        default=TRACK_A_ID,
        help=f"Corpus track: {TRACK_A_ID} (or track_a) | {TRACK_B_ID} (or track_b)",
    )
    p.add_argument(
        "--track-b-mode",
        choices=TRACK_B_BRANCH_MODES,
        default="fork_from_track_a_wsd_plateau",
        help="Track B execution mode (default: fork_from_track_a_wsd_plateau)",
    )
    p.add_argument("--track-b-branch-tokens-override", type=int, default=None)
    p.add_argument("--run-id", type=str, default=None, help="Semantic flagship run identifier")

    # Architecture & scale: both required, no default size
    p.add_argument("--arch-family", type=str, default=None, help="Required: Champion or Arena architecture family")
    p.add_argument(
        "--scale-tier",
        type=str,
        default=None,
        help="Required: scale tier (e.g. 1000m_iso_active, toy_64d) or an integer total parameter count",
    )
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--objective", type=str, default=None, choices=("mlm_15", "mdm", "two_stage"))
    p.add_argument("--two-stage-mlm-fraction", type=float, default=0.80)

    # Corpus, index, checkpoint, & evaluation bundle directories
    p.add_argument("--megacorpus-root", type=Path, default=None, help="Root containing seq_shards/ & struct3d_shards/")
    p.add_argument("--index-dir", type=Path, default=None, help="Directory holding track_a/track_b index JSONs")
    p.add_argument("--track-a-index-relpath", type=str, default=TRACK_A_DEFAULT_INDEX_FILENAME)
    p.add_argument("--track-b-index-relpath", type=str, default=TRACK_B_DEFAULT_INDEX_FILENAME)
    p.add_argument("--fork-checkpoint-filename", type=str, default=WSD_FORK_CHECKPOINT_FILENAME)
    p.add_argument("--fork-checkpoint", type=Path, default=None, help="Explicit path to ckpt_wsd_bifurcation_fork.pt")
    p.add_argument("--natural-bundle-dir", type=Path, default=None, help="Zero-leakage NaturalBundle root for eval")
    p.add_argument("--output-dir", type=Path, default=None, help="Flagship output root")

    # Token budget, batching, sequence packing, optimizer, & realized-token WSD schedule
    p.add_argument(
        "--total-tokens",
        type=int,
        default=None,
        help="Required realized-token budget; with --open-ended-wsd-plateau the safety ceiling that forces the cooldown",
    )
    p.add_argument("--global-batch-tokens", type=int, default=1_048_576)
    p.add_argument("--global-batch-samples", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument(
        "--use-sequence-packing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable document-isolated variable-length sequence packing (default: enabled)",
    )
    p.add_argument(
        "--pack-max-tokens",
        type=int,
        default=4096,
        help="Maximum packed sequence bin length in tokens (default: 4096)",
    )
    p.add_argument(
        "--target-global-real-tokens",
        type=int,
        default=None,
        help="Target cross-rank real non-padding tokens per optimizer step (e.g. 1200000)",
    )
    p.add_argument(
        "--global-batch-items",
        type=int,
        default=None,
        help=(
            "Exact documents per optimizer step across all ranks (packed training; must divide by the world size). "
            "Fixes the data order at every world size; without it the count is rounded from the token target per rank"
        ),
    )
    p.add_argument("--struct-batch-ratio", type=float, default=0.20)
    p.add_argument("--warmup-fraction", type=float, default=0.02)
    p.add_argument(
        "--warmup-tokens",
        type=int,
        default=None,
        help="WSD warmup in realized tokens (required for an open-ended Track A plateau, whose ceiling is not a run length)",
    )
    p.add_argument("--bifurcation-fraction", type=float, default=0.75)
    p.add_argument(
        "--cooldown-fraction",
        type=float,
        default=0.20,
        help="Cooldown share of the final run; an open-ended plateau stopping at T tokens cools down for T*f/(1-f)",
    )
    p.add_argument(
        "--cooldown-tokens",
        type=int,
        default=None,
        help="Fixed WSD cooldown in realized tokens (bounded schedules and Track B only)",
    )
    p.add_argument(
        "--open-ended-wsd-plateau",
        action="store_true",
        help="Hold peak-LR WSD plateau open-endedly until online marginal slope plateau, trigger_wsd_bifurcation.json, or safety ceiling",
    )
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--cooldown-schedule", choices=("cosine", "linear"), default="cosine")
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--peak-lr", type=float, default=None)
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")

    # Online milestone evaluation, homologs, & high-frequency Spot checkpointing
    p.add_argument("--eval-every-steps", type=int, default=1000)
    p.add_argument("--eval-arm-id", type=str, default="M2000")
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--homolog-mode", choices=("auto", "within_batch", "bundle", "none"), default="auto")
    p.add_argument("--max-per-family-per-epoch", type=int, default=64)
    p.add_argument("--dark-keep-fraction", type=float, default=0.35)
    p.add_argument("--length-bucket-window", type=int, default=64)
    p.add_argument("--checkpoint-every-steps", type=int, default=1000,
                   help="Save ckpt_latest.pt every this many steps; 0 leaves --checkpoint-interval-sec as the only cadence")
    p.add_argument("--checkpoint-interval-sec", type=float, default=2100.0)
    p.add_argument("--heartbeat-interval-sec", type=float, default=30.0)
    p.add_argument(
        "--milestone-checkpoint-every-tokens",
        type=int,
        default=None,
        help=(
            "Required without --epoch-plan-json: permanent ckpt_tok_*.pt + milestone JSON every N realized tokens "
            "(0 disables them explicitly)"
        ),
    )
    p.add_argument(
        "--epoch-plan-json",
        type=Path,
        default=None,
        help=(
            "The launch spec's epoch_plan object as a file (see src/infosd/panmodal_arena/epoch_shard_plan.py): train "
            "on the shards staged for the current epoch, drawn within its budgets; each epoch ends with the permanent "
            "milestone checkpoint, epoch_boundary.json and a clean exit. Needs --global-batch-items"
        ),
    )
    p.add_argument(
        "--max-retained-milestone-checkpoints",
        type=int,
        default=8,
        help="Maximum retained ckpt_tok_*.pt weight archives on disk while keeping all milestone JSONs (0=unlimited)",
    )
    p.add_argument(
        "--milestone-async-eval-cmd",
        type=str,
        default="",
        help="Optional shell command template launched asynchronously on Rank 0 when each sparse ckpt_tok_*.pt seals",
    )
    p.add_argument(
        "--online-slope-min-tokens",
        type=int,
        default=0,
        help="Minimum realized_tokens_seen before online marginal slope plateau stopping can trigger",
    )
    p.add_argument(
        "--online-slope-threshold",
        type=float,
        default=None,
        help=(
            "Required for an open-ended Track A plateau: least-squares d(delta_h_global_cal)/dE and d(delta_h_cluster)/dE "
            "(bits/res per realized epoch) at or below which an evaluation counts toward the cooldown trigger"
        ),
    )
    p.add_argument(
        "--online-slope-patience",
        type=int,
        default=2,
        help="Consecutive milestone evaluations meeting --online-slope-threshold required to trigger WSD fork+cooldown",
    )
    p.add_argument(
        "--online-slope-window",
        type=int,
        default=6,
        help="Trailing in-loop evaluations in each least-squares marginal-slope fit (>= 3)",
    )
    p.add_argument(
        "--max-sampler-steps-per-epoch",
        type=int,
        default=None,
        help="Optional sub-epoch step cap for fast low-RAM stratified sequence sweeps across multi-epoch runs",
    )
    p.add_argument(
        "--init-from-steady-checkpoint",
        type=Path,
        default=None,
        help="Optional WSD steady-state checkpoint to continue or fork short-cooldown inspection from",
    )
    p.add_argument(
        "--allow-steady-init-into-cooldown",
        action="store_true",
        help="Allow --init-from-steady-checkpoint to enter an immediate short-cooldown inspection schedule",
    )
    p.add_argument("--stop-after-steps", type=int, default=None)
    p.add_argument("--drop-latest-checkpoint-on-complete", action="store_true")
    p.add_argument("--seed", type=int, default=20261207)

    # Distributed / GPU controls
    p.add_argument("--gpus", type=str, default=None, help="Comma-separated local GPU IDs")
    p.add_argument("--device", type=str, default=None, help="Explicit torch device (e.g. cpu, cuda:0)")
    p.add_argument("--single-gpu", action="store_true", help="Disable automatic single-node torchrun autospawn")
    p.add_argument("--no-multi-gpu", action="store_true", help="Alias for --single-gpu")
    return p


def build_flagship_config_from_args(args: argparse.Namespace) -> FlagshipConfig:
    if args.config_json is not None:
        doc = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
        return FlagshipConfig.from_dict(doc)

    track = _normalize_track_arg(args.track)
    missing = [
        flag
        for flag, value in (
            ("--arch-family", args.arch_family),
            ("--scale-tier", args.scale_tier),
            ("--total-tokens", args.total_tokens),
            # With an epoch plan the epoch is the milestone, so there is no interval to choose
            ("--milestone-checkpoint-every-tokens", 0 if args.epoch_plan_json else args.milestone_checkpoint_every_tokens),
        )
        if value is None
    ]
    if track == TRACK_A_ID and bool(args.open_ended_wsd_plateau):
        missing += [
            flag
            for flag, value in (("--online-slope-threshold", args.online_slope_threshold), ("--warmup-tokens", args.warmup_tokens))
            if value is None
        ]
    if missing:
        raise SystemExit(f"Missing required launch settings: {', '.join(missing)}")
    mspec = _resolve_model_spec_from_args(args)
    obj = args.objective or default_arena_objective_for_family(mspec.arch_family, pool_type="natural")
    eff_gbt = int(
        args.target_global_real_tokens
        if args.target_global_real_tokens is not None
        else args.global_batch_tokens
    )
    bspec = Stage3BifurcationSpec(
        total_tokens=int(args.total_tokens),
        global_batch_tokens=eff_gbt,
        warmup_fraction=float(args.warmup_fraction),
        bifurcation_fraction=float(args.bifurcation_fraction),
        cooldown_fraction=float(args.cooldown_fraction),
        min_lr_ratio=float(args.min_lr_ratio),
        track_b_mode=str(args.track_b_mode),
        track_b_branch_tokens_override=args.track_b_branch_tokens_override,
        global_batch_samples=int(args.global_batch_samples),
        seed=int(args.seed),
        track_a_index_relpath=str(args.track_a_index_relpath),
        track_b_index_relpath=str(args.track_b_index_relpath),
        fork_checkpoint_filename=str(args.fork_checkpoint_filename),
        open_ended_wsd_plateau=bool(args.open_ended_wsd_plateau),
        warmup_tokens_override=args.warmup_tokens,
        cooldown_tokens_override=args.cooldown_tokens,
    )
    default_rid = f"flagship_{track}_{mspec.scale_tier}_{mspec.arch_family}_{obj}"
    rid = slugify_token(args.run_id or default_rid)
    return FlagshipConfig(
        run_id=rid,
        track=track,
        model_spec=mspec,
        bifurcation_spec=bspec,
        objective=obj,
        two_stage_mlm_fraction=float(args.two_stage_mlm_fraction),
        struct_batch_ratio=float(args.struct_batch_ratio),
        micro_batch_size=int(args.micro_batch_size),
        use_sequence_packing=bool(args.use_sequence_packing),
        pack_max_tokens=int(args.pack_max_tokens),
        target_global_real_tokens=args.target_global_real_tokens,
        global_batch_items=args.global_batch_items,
        open_ended_wsd_plateau=bool(args.open_ended_wsd_plateau),
        optimizer=str(args.optimizer),
        peak_lr_override=args.peak_lr,
        muon_lr=float(args.muon_lr),
        weight_decay=float(args.weight_decay),
        cooldown_schedule=str(args.cooldown_schedule),
        precision=str(args.precision),
        eval_every_steps=int(args.eval_every_steps),
        eval_arm_id=str(args.eval_arm_id),
        eval_batch_size=int(args.eval_batch_size),
        homolog_mode=str(args.homolog_mode),
        max_per_family_per_epoch=int(args.max_per_family_per_epoch),
        dark_keep_fraction=float(args.dark_keep_fraction),
        length_bucket_window=int(args.length_bucket_window),
        checkpoint_every_steps=int(args.checkpoint_every_steps),
        checkpoint_interval_sec=float(args.checkpoint_interval_sec),
        heartbeat_interval_sec=float(args.heartbeat_interval_sec),
        milestone_checkpoint_every_tokens=int(args.milestone_checkpoint_every_tokens or 0),
        max_retained_milestone_checkpoints=int(args.max_retained_milestone_checkpoints),
        milestone_async_eval_cmd=str(args.milestone_async_eval_cmd),
        online_slope_min_tokens=int(args.online_slope_min_tokens),
        online_slope_threshold=args.online_slope_threshold,
        online_slope_patience=int(args.online_slope_patience),
        online_slope_window=int(args.online_slope_window),
        max_sampler_steps_per_epoch=args.max_sampler_steps_per_epoch,
        epoch_plan=(
            None if args.epoch_plan_json is None else json.loads(Path(args.epoch_plan_json).read_text(encoding="utf-8"))
        ),
        seed=int(args.seed),
    )


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)
    cfg = build_flagship_config_from_args(args)

    if args.write_config_json is not None and int(os.environ.get("RANK", "0")) == 0:
        write_json_with_sha256(Path(args.write_config_json), cfg.to_dict())

    if args.dry_run:
        if int(os.environ.get("RANK", "0")) == 0:
            print(json.dumps(cfg.to_dict(), indent=2, sort_keys=True), flush=True)
        return 0

    if args.output_dir is None or args.megacorpus_root is None:
        raise ValueError("Both --output-dir and --megacorpus-root are required unless --dry-run is set")

    rc_spawn = maybe_autospawn_torchrun(raw_argv, script_path=Path(__file__).resolve())
    if rc_spawn is not None:
        return int(rc_spawn)

    ctx = setup_distributed(device=args.device)
    owns_pg = dist.is_available() and dist.is_initialized() and int(os.environ.get("WORLD_SIZE", "1")) > 1
    try:
        res = execute_flagship_run(
            cfg,
            output_dir=args.output_dir,
            megacorpus_root=args.megacorpus_root,
            index_dir=args.index_dir,
            natural_bundle_dir=args.natural_bundle_dir,
            fork_checkpoint_path=args.fork_checkpoint,
            init_from_steady_checkpoint=args.init_from_steady_checkpoint,
            allow_steady_init_into_cooldown=bool(args.allow_steady_init_into_cooldown),
            ctx=ctx,
            keep_latest_checkpoint=not bool(args.drop_latest_checkpoint_on_complete),
            stop_after_steps=args.stop_after_steps,
        )
        if ctx.rank == 0:
            t_geom = res.get("training_geometry") or {}
            print(
                f"[flagship] {cfg.run_id} ({cfg.track}) -> status={res.get('status')} "
                f"step={t_geom.get('final_global_step', res.get('global_step'))} "
                f"realized_tokens={res.get('realized_tokens_seen', t_geom.get('realized_tokens_seen'))}",
                flush=True,
            )
        return 0
    finally:
        if owns_pg and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
