#!/usr/bin/env python3
"""Dual-pool and natural-subset Pan-Modal Architecture Arena queue builder, single-run launcher, and DDP queue drainer.

Modes:
  1. Generate canonical dual-pool arena queue JSON (`2M`/`8M` pure_random + `35M` synthetic_gt_100m):
       python scripts/panmodal_arena/run_panmodal_arena.py --build-queue-json output/arena/dual_pool_queue.json
  2. Generate natural pan-modal subsets (`M in {500, 1000, 2000}`) queue JSON:
       python scripts/panmodal_arena/run_panmodal_arena.py --build-natural-subset-queue-json output/arena/natural_subset_queue.json
  3. Execute a single run (by `--run-id` from `--queue-json` or ad-hoc `--arch-family` / `--scale-tier`):
       torchrun --standalone --nproc_per_node=8 scripts/panmodal_arena/run_panmodal_arena.py \
         --queue-json output/arena/dual_pool_queue.json --run-id <RUN_ID> --output-dir output/arena
  4. Drain a shared queue across multiple independent single-GPU or multi-GPU DDP workers via atomic leases:
       python scripts/panmodal_arena/run_panmodal_arena.py \
         --queue-json output/arena/dual_pool_queue.json --output-dir output/arena --gpus 0,1,2,3,4,5,6,7
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.architectures.spec import slugify_token  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.distributed_eval import (  # noqa: E402
    broadcast_object_from_rank0,
    maybe_autospawn_torchrun,
    resolve_visible_gpu_ids,
)
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ARENA_QUEUE_SCHEMA,
    ArenaRunSpec,
    build_dual_pool_arena_queue_specs,
    build_natural_subset_queue_specs,
    default_arena_objective_for_family,
    exact_arena_param_breakdown,
    solve_arena_scale,
)
from src.infosd.panmodal_arena.training import (  # noqa: E402
    execute_arena_run,
    is_arena_run_done,
)
from src.infosd.provenance import (  # noqa: E402
    canonical_config_snapshot_and_sha256,
    verify_run_id_config_integrity,
)
from src.infosd.supply_demand.training import (  # noqa: E402
    ActiveLease,
    SharedLeaseManager,
    setup_distributed,
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_arena_queue_json(path: Path, specs: list[ArenaRunSpec], *, description: str) -> dict[str, Any]:
    """Serialize `ArenaRunSpec` list to JSON + `.sha256` sidecar after guardrail checks."""
    entries = []
    for sp in specs:
        brk = exact_arena_param_breakdown(sp.model_spec)
        item = sp.to_dict()
        item["expected_parameter_counts"] = brk
        entries.append(item)
    payload = {
        "schema": ARENA_QUEUE_SCHEMA,
        "description": description,
        "created_utc": _now_utc(),
        "n_runs": len(entries),
        "runs": entries,
    }
    assert_no_forbidden_infra_strings(payload, label="arena_queue_json")
    write_json_with_sha256(path, payload)
    return payload


def load_arena_queue_json(path: Path) -> list[ArenaRunSpec]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != ARENA_QUEUE_SCHEMA:
        raise ValueError(f"Invalid arena queue schema in {path}: {doc.get('schema') if isinstance(doc, dict) else type(doc)}")
    return [ArenaRunSpec.from_dict(item) for item in doc.get("runs", [])]


def _spawn_subdivided_gpu_workers(
    argv: list[str],
    gpu_tokens: list[str],
    gpus_per_worker: int,
) -> int:
    """Partition `gpu_tokens` into disjoint worker teams of size `gpus_per_worker` draining `--queue-json`."""
    n_teams = max(1, len(gpu_tokens) // max(1, gpus_per_worker))
    clean_argv: list[str] = []
    skip_next = False
    for i, tok in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if tok in ("--gpus", "--gpus-per-worker"):
            if i + 1 < len(argv):
                skip_next = True
            continue
        if tok.startswith("--gpus=") or tok.startswith("--gpus-per-worker="):
            continue
        clean_argv.append(tok)

    procs: list[subprocess.Popen[str]] = []
    script_abs = str(Path(__file__).resolve())
    for team_i in range(n_teams):
        team_gpus = gpu_tokens[team_i * gpus_per_worker : (team_i + 1) * gpus_per_worker]
        w_env = os.environ.copy()
        w_env["CUDA_VISIBLE_DEVICES"] = ",".join(team_gpus)
        cmd = [sys.executable, script_abs, *clean_argv, "--gpus", ",".join(team_gpus)]
        if len(team_gpus) == 1:
            cmd.append("--single-gpu")
        procs.append(subprocess.Popen(cmd, env=w_env))

    exit_code = 0
    for proc in procs:
        rc = proc.wait()
        if rc != 0 and exit_code == 0:
            exit_code = int(rc)
    return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pan-Modal Architecture Arena dual-pool and natural-subset runner")
    p.add_argument("--build-queue-json", type=Path, default=None, help="Write canonical dual-pool queue JSON and exit")
    p.add_argument("--build-natural-subset-queue-json", type=Path, default=None, help="Write natural-subset queue JSON and exit")
    p.add_argument("--queue-json", type=Path, default=None, help="Path to queue JSON to drain or select --run-id from")
    p.add_argument("--run-id", type=str, default=None, help="Run single specific run_id")
    p.add_argument("--output-dir", type=Path, default=None, help="Arena output root (runs/, checkpoints/, leases/, live/)")
    p.add_argument("--pool-dir", type=Path, default=None, help="Optional override for frozen pools directory")
    p.add_argument("--natural-bundle-dir", type=Path, default=None, help="NaturalBundle root for natural pan-modal subsets")

    # Ad-hoc single-run construction flags (when --queue-json is not used)
    p.add_argument("--arch-family", type=str, default=None, help="Architecture family name")
    p.add_argument(
        "--scale-tier",
        type=str,
        default="35m",
        help="Scale tier (2m, 8m, 35m, 150m, 35m_iso_active, 350m_iso_active, 650m_iso_active, 1000m_iso_active)",
    )
    p.add_argument("--pool-type", type=str, default="synthetic", choices=("pure_random", "synthetic", "natural"))
    p.add_argument("--objective", type=str, default=None, choices=("mlm_15", "mdm", "two_stage"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--milestones", type=str, default=None, help="Comma-separated milestone epochs")
    p.add_argument("--global-batch-size", type=int, default=128)
    p.add_argument("--micro-batch-size", type=int, default=64)
    p.add_argument("--optimizer", type=str, default="muon", choices=("muon", "adamw"))
    p.add_argument("--precision", type=str, default="bf16", choices=("bf16", "fp32"))
    p.add_argument("--d-tokens", type=int, default=100_000_000)
    p.add_argument("--m-families", type=int, default=4096)
    p.add_argument("--max-eval-sequences", type=int, default=512)
    p.add_argument("--capacity-ratio", type=float, default=1.5)
    p.add_argument("--pure-random-n-sequences", type=int, default=None)
    p.add_argument("--natural-arm-id", type=str, default="M500")
    p.add_argument("--seed", type=int, default=20261207)

    # Multi-GPU & worker lease controls
    p.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU IDs (e.g. 0,1,2,3,4,5,6,7)")
    p.add_argument("--gpus-per-worker", type=int, default=0, help="Subdivide --gpus into parallel queue workers of K GPUs")
    p.add_argument("--device", type=str, default=None, help="Explicit torch device (e.g. cpu, cuda:0)")
    p.add_argument("--single-gpu", action="store_true", help="Disable automatic multi-GPU torchrun spawn")
    p.add_argument("--no-multi-gpu", action="store_true", help="Alias for --single-gpu")
    p.add_argument("--max-runs", type=int, default=0, help="Optional cap on number of queue runs to claim before exiting")
    p.add_argument("--lease-stale-sec", type=float, default=900.0, help="Stale lease reclamation timeout in seconds")
    p.add_argument("--keep-checkpoint", action="store_true")
    p.add_argument(
        "--save-wsd-plateau-checkpoint",
        action="store_true",
        help="Atomically retain immutable <run_id>.wsd_fork.pt (+ .sha256) at WSD plateau fork fraction",
    )
    p.add_argument(
        "--wsd-plateau-fraction",
        type=float,
        default=0.75,
        help="WSD constant-LR plateau fork fraction in [0.70, 0.80] (default: 0.75)",
    )
    p.add_argument(
        "--init-from-checkpoint",
        type=Path,
        default=None,
        help="Optional initial weights checkpoint when starting a fresh run",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)

    # 1. Queue generation modes (pure CPU metadata operation, no GPU needed)
    if args.build_queue_json is not None:
        specs = build_dual_pool_arena_queue_specs(
            objective_override=args.objective,
            d_tokens=args.d_tokens,
            m_families=args.m_families,
            seed=args.seed,
        )
        doc = write_arena_queue_json(
            args.build_queue_json,
            specs,
            description="Pan-Modal Architecture Arena Dual-Pool Queue (2M/8M pure_random + 35M synthetic_gt_100m)",
        )
        print(f"[panmodal-arena] Wrote {doc['n_runs']} dual-pool queue runs to {args.build_queue_json}", flush=True)
        if args.queue_json is None and args.run_id is None and args.arch_family is None:
            return 0

    if args.build_natural_subset_queue_json is not None:
        specs_s2 = build_natural_subset_queue_specs(
            scale_tier=args.scale_tier,
            objective_override=args.objective,
            seed=args.seed,
        )
        doc_natural = write_arena_queue_json(
            args.build_natural_subset_queue_json,
            specs_s2,
            description="Natural Pan-Modal Subsets Queue (M in {500, 1000, 2000})",
        )
        print(f"[panmodal-arena] Wrote {doc_natural['n_runs']} natural-subset queue runs to {args.build_natural_subset_queue_json}", flush=True)
        if args.queue_json is None and args.run_id is None and args.arch_family is None:
            return 0

    if args.output_dir is None:
        raise ValueError("--output-dir is required when executing arena runs")

    # 2. Optional multi-worker GPU subdivision on a single host before DDP initialization
    if (
        args.queue_json is not None
        and args.run_id is None
        and args.gpus_per_worker > 0
        and os.environ.get("WORLD_SIZE") is None
    ):
        vis = resolve_visible_gpu_ids(args.gpus)
        if len(vis) > args.gpus_per_worker:
            return _spawn_subdivided_gpu_workers(raw_argv, vis, args.gpus_per_worker)

    # 3. Auto-spawn multi-GPU torchrun when >= 2 GPUs are visible and not already inside WORLD_SIZE
    rc_spawn = maybe_autospawn_torchrun(raw_argv, script_path=Path(__file__).resolve())
    if rc_spawn is not None:
        return int(rc_spawn)

    ctx = setup_distributed(device=args.device)
    owns_pg = dist.is_available() and dist.is_initialized() and int(os.environ.get("WORLD_SIZE", "1")) > 1

    try:
        out_dir = Path(args.output_dir)
        runs_dir = out_dir / "runs"
        ckpt_dir = out_dir / "checkpoints"
        lease_mgr = SharedLeaseManager(
            out_dir / "leases",
            stale_after_sec=float(args.lease_stale_sec),
            worker_label="arena_worker",
        )

        # Case A: Ad-hoc single run without queue JSON
        if args.queue_json is None:
            if args.arch_family is None:
                raise ValueError("Provide either --queue-json or --arch-family")
            mspec = solve_arena_scale(args.arch_family, args.scale_tier)
            obj = args.objective or default_arena_objective_for_family(mspec.arch_family, pool_type=args.pool_type)
            eps = int(args.epochs) if args.epochs is not None else (3600 if args.pool_type == "pure_random" else 24)
            if args.milestones:
                ms_tup = tuple(int(x.strip()) for x in args.milestones.split(",") if x.strip())
            elif args.pool_type == "pure_random" and eps >= 1800:
                ms_tup = (20, 50, 100, 200, 400, 800, 1200, 1800, 2400, 3000, 3600)
            else:
                ms_tup = (2, 4, 8, 12, 16, 20, 24) if eps >= 24 else (eps,)
            rid = slugify_token(
                args.run_id or f"arena_{args.pool_type}_{mspec.scale_tier}_{args.arch_family}_{obj}"
            )
            rspec = ArenaRunSpec(
                run_id=rid,
                pool_type=args.pool_type,
                model_spec=mspec,
                objective=obj,
                epochs=eps,
                milestone_epochs=ms_tup,
                global_batch_size=args.global_batch_size,
                micro_batch_size=args.micro_batch_size,
                optimizer=args.optimizer,
                precision=args.precision,
                capacity_ratio=args.capacity_ratio,
                pure_random_n_sequences=args.pure_random_n_sequences,
                d_tokens=args.d_tokens,
                m_families=args.m_families,
                max_eval_sequences=args.max_eval_sequences,
                natural_arm_id=args.natural_arm_id,
                seed=args.seed,
                extra_tags={"arch_label": args.arch_family},
            )
            execute_arena_run(
                rspec,
                output_dir=out_dir,
                pool_dir=args.pool_dir,
                natural_bundle_dir=args.natural_bundle_dir,
                ctx=ctx,
                keep_checkpoint=args.keep_checkpoint,
                save_wsd_plateau_checkpoint=bool(args.save_wsd_plateau_checkpoint),
                wsd_plateau_fraction=float(args.wsd_plateau_fraction),
                init_from_checkpoint=args.init_from_checkpoint,
            )
            return 0

        # Case B: Single `--run-id` selected from `--queue-json`
        queue_specs = load_arena_queue_json(args.queue_json)
        spec_by_id = {sp.run_id: sp for sp in queue_specs}

        if args.run_id is not None:
            if args.run_id not in spec_by_id:
                raise KeyError(f"--run-id {args.run_id!r} not found in {args.queue_json}")
            target_spec = spec_by_id[args.run_id]
            _, target_cfg_sha = canonical_config_snapshot_and_sha256(target_spec)
            lease: ActiveLease | None = None
            if ctx.rank == 0:
                target_ckpt_p = ckpt_dir / f"{target_spec.run_id}.ckpt.pt"
                target_fork_p = ckpt_dir / f"{target_spec.run_id}.wsd_fork.pt"
                verify_run_id_config_integrity(
                    run_id=target_spec.run_id,
                    expected_config_sha256=target_cfg_sha,
                    receipt_paths=[runs_dir / f"{target_spec.run_id}.json"],
                    checkpoint_paths=[target_ckpt_p, target_fork_p],
                )
                already_done = is_arena_run_done(
                    runs_dir,
                    ckpt_dir,
                    target_spec.run_id,
                    expected_config_sha256=target_cfg_sha,
                    keep_checkpoint=bool(args.keep_checkpoint),
                    save_wsd_plateau_checkpoint=bool(args.save_wsd_plateau_checkpoint),
                )
                if not already_done:
                    lease = lease_mgr.try_claim(target_spec.run_id)
                    claimed_ok = lease is not None
                else:
                    claimed_ok = False
            else:
                claimed_ok = False
            go_flag = bool(broadcast_object_from_rank0(claimed_ok, is_distributed=ctx.is_distributed))
            if not go_flag:
                if ctx.rank == 0:
                    print(f"[panmodal-arena] Run {target_spec.run_id} already completed or leased.", flush=True)
                return 0
            try:
                execute_arena_run(
                    target_spec,
                    output_dir=out_dir,
                    pool_dir=args.pool_dir,
                    natural_bundle_dir=args.natural_bundle_dir,
                    ctx=ctx,
                    lease_manager=lease_mgr,
                    active_lease=lease,
                    keep_checkpoint=args.keep_checkpoint,
                    save_wsd_plateau_checkpoint=bool(args.save_wsd_plateau_checkpoint),
                    wsd_plateau_fraction=float(args.wsd_plateau_fraction),
                    init_from_checkpoint=args.init_from_checkpoint,
                )
            finally:
                if ctx.rank == 0 and lease is not None:
                    lease_mgr.release(lease)
            return 0

        # Case C: Atomic lock-file / lease queue draining across multi-GPU DDP workers
        runs_claimed = 0
        while True:
            if args.max_runs > 0 and runs_claimed >= int(args.max_runs):
                break
            claimed_id: str | None = None
            cur_lease: ActiveLease | None = None
            if ctx.rank == 0:
                for cand in queue_specs:
                    _, cand_cfg_sha = canonical_config_snapshot_and_sha256(cand)
                    cand_ckpt_p = ckpt_dir / f"{cand.run_id}.ckpt.pt"
                    cand_fork_p = ckpt_dir / f"{cand.run_id}.wsd_fork.pt"
                    verify_run_id_config_integrity(
                        run_id=cand.run_id,
                        expected_config_sha256=cand_cfg_sha,
                        receipt_paths=[runs_dir / f"{cand.run_id}.json"],
                        checkpoint_paths=[cand_ckpt_p, cand_fork_p],
                    )
                    cand_done = is_arena_run_done(
                        runs_dir,
                        ckpt_dir,
                        cand.run_id,
                        expected_config_sha256=cand_cfg_sha,
                        keep_checkpoint=bool(args.keep_checkpoint),
                        save_wsd_plateau_checkpoint=bool(args.save_wsd_plateau_checkpoint),
                    )
                    if cand_done:
                        continue
                    ls = lease_mgr.try_claim(cand.run_id)
                    if ls is not None:
                        claimed_id = cand.run_id
                        cur_lease = ls
                        break

            claimed_id = broadcast_object_from_rank0(claimed_id, is_distributed=ctx.is_distributed)
            if claimed_id is None:
                if ctx.rank == 0:
                    print("[panmodal-arena] Queue drained (no unclaimed pending runs remaining).", flush=True)
                break

            cur_spec = spec_by_id[claimed_id]
            if ctx.rank == 0:
                print(
                    f"[panmodal-arena] Claimed {claimed_id} ({cur_spec.model_spec.arch_family} @ "
                    f"{cur_spec.model_spec.scale_tier}, pool={cur_spec.pool_type})...",
                    flush=True,
                )
            try:
                execute_arena_run(
                    cur_spec,
                    output_dir=out_dir,
                    pool_dir=args.pool_dir,
                    natural_bundle_dir=args.natural_bundle_dir,
                    ctx=ctx,
                    lease_manager=lease_mgr,
                    active_lease=cur_lease,
                    keep_checkpoint=args.keep_checkpoint,
                    save_wsd_plateau_checkpoint=bool(args.save_wsd_plateau_checkpoint),
                    wsd_plateau_fraction=float(args.wsd_plateau_fraction),
                    init_from_checkpoint=args.init_from_checkpoint,
                )
                runs_claimed += 1
            finally:
                if ctx.rank == 0 and cur_lease is not None:
                    lease_mgr.release(cur_lease)
        return 0
    finally:
        if owns_pg and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
