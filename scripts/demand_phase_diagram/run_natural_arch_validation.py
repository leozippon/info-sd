#!/usr/bin/env python3
"""2.1 Natural Protein Validation Runner for 1.5 Engram, 1.6 Looped, & 1.7 Residual/Routing.

Writes completed receipts atomically to:
    output/canonical/s2_1_natural_seq/arch_validation_runs/runs/
Supports queue-driven Spot-safe / DDP execution (`--queue-json` / `--spec-json`) and
canonical queue manifest generation (`--write-canonical-queue`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.architectures import (
    PREEMPT_EXIT_CODE,
    ArchitectureRunSpec,
    SharedLeaseManager,
    build_architecture_spec,
    choose_milestone_epochs,
    execute_architecture_run,
    is_arch_run_completed,
    setup_distributed,
    slugify_token,
)
from src.infosd.supply_demand.corpus import Stage2Bundle
from src.infosd.core.io import write_json_with_sha256

DEFAULT_NATURAL_BUNDLE = Path("/Data/lzp/plm-capability-boundaries/output/stage2_large_25m")
DEFAULT_NATURAL_OUT_DIR = Path(
    "/Data/lzp/plm-capability-boundaries/output/canonical/s2_1_natural_seq/arch_validation_runs"
)


def build_canonical_s2_natural_arch_queue(
    bundle: Stage2Bundle,
    *,
    arm_id: str | None = None,
    scales: tuple[str, ...] = ("35m", "150m"),
    objectives: tuple[str, ...] = ("ar", "mlm_15", "oa_uniform"),
    seed: int = 20261129,
) -> list[ArchitectureRunSpec]:
    """Build matched natural CATH/UniRef50 validation runs across 1.5, 1.6, and 1.7."""
    eff_arm = arm_id if arm_id else str(bundle.arm_ids[0])
    presets_35m = (
        "dense",
        "engram_4x",
        "looped_k2",
        "looped_k4",
        "mhc",
        "value_residual",
        "gated_attn_headwise",
        "gated_attn_elementwise",
        "moe_iso_total_150m",
        "moe_4x",
        "moe_2x_engram_2x",
    )
    presets_150m = (
        "dense",
        "engram_4x",
        "looped_k2",
        "mhc",
        "value_residual",
        "gated_attn_elementwise",
    )

    specs: list[ArchitectureRunSpec] = []
    for scale_id in scales:
        preset_list = presets_35m if scale_id == "35m" else presets_150m
        max_ep = 40 if scale_id == "35m" else 20
        bs, ga = (64, 2) if scale_id == "35m" else (32, 4)
        for preset in preset_list:
            arch = build_architecture_spec(preset, scale_id=scale_id)
            for obj in objectives:
                run_id = (
                    f"s2_1_arch_{slugify_token(preset)}_{slugify_token(eff_arm)}"
                    f"_{slugify_token(obj)}_{slugify_token(scale_id)}_muon_e{max_ep}"
                )
                specs.append(
                    ArchitectureRunSpec(
                        run_id=run_id,
                        pool_type="natural",
                        architecture=arch,
                        objective=obj,
                        arm_id=eff_arm,
                        max_epochs=max_ep,
                        eval_epochs=choose_milestone_epochs(max_ep),
                        optimizer="muon",
                        batch_size=bs,
                        grad_accum_steps=ga,
                        seed=seed,
                        eval_temperature_calibration=True,
                        eval_downstream_at_milestones=True,
                        eval_layerwise_probes_at_final=True,
                    )
                )
    return specs


def build_s2_natural_attnres_queue(
    bundle: Stage2Bundle,
    *,
    arm_id: str | None = None,
    scales: tuple[str, ...] = ("35m", "150m"),
    objectives: tuple[str, ...] = ("ar", "mlm_15", "oa_uniform"),
    seed: int = 20261129,
) -> list[ArchitectureRunSpec]:
    """Build 42 natural CATH/UniRef50 validation runs for Kimi AttnRes & synergy combinations."""
    eff_arm = arm_id if arm_id else str(bundle.arm_ids[0])
    attnres_presets = (
        "attnres_full",
        "attnres_block",
        "attnres_block_looped_k2_shared",
        "attnres_block_looped_k2_indep",
        "attnres_block_engram_4x",
        "attnres_block_mhc",
        "attnres_block_engram_4x_looped_k2",
    )

    specs: list[ArchitectureRunSpec] = []
    for scale_id in scales:
        max_ep = 40 if scale_id == "35m" else 20
        for preset in attnres_presets:
            arch = build_architecture_spec(preset, scale_id=scale_id)
            heavy_act = arch.looped.enabled or arch.routing.mhc.enabled
            if scale_id == "35m":
                bs, ga = (32, 4) if heavy_act else (64, 2)
            else:
                bs, ga = (16, 8) if heavy_act else (32, 4)

            for obj in objectives:
                probe_ms = (
                    ((5, 10, 20, 40) if scale_id == "35m" else (5, 10, 20))
                    if obj == "ar"
                    else ()
                )
                run_id = (
                    f"s2_1_arch_{slugify_token(preset)}_{slugify_token(eff_arm)}"
                    f"_{slugify_token(obj)}_{slugify_token(scale_id)}_muon_e{max_ep}"
                )
                specs.append(
                    ArchitectureRunSpec(
                        run_id=run_id,
                        pool_type="natural",
                        architecture=arch,
                        objective=obj,
                        arm_id=eff_arm,
                        max_epochs=max_ep,
                        eval_epochs=choose_milestone_epochs(max_ep),
                        probe_milestone_epochs=probe_ms,
                        optimizer="muon",
                        batch_size=bs,
                        grad_accum_steps=ga,
                        seed=seed,
                        eval_temperature_calibration=True,
                        eval_downstream_at_milestones=True,
                        eval_layerwise_probes_at_final=True,
                    )
                )
    return specs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2.1 Natural CATH/UniRef50 Architecture Validation Worker.")
    p.add_argument("--bundle-dir", type=Path, default=DEFAULT_NATURAL_BUNDLE)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_NATURAL_OUT_DIR)
    p.add_argument("--arm-id", type=str, default="")
    p.add_argument("--spec-json", type=Path, default=None)
    p.add_argument("--queue-json", type=Path, default=None)
    p.add_argument(
        "--write-canonical-queue",
        type=Path,
        default=None,
        help="Write canonical 2.1 natural architecture validation queue JSON (+ .sha256) and exit.",
    )
    p.add_argument(
        "--write-attnres-queue",
        type=Path,
        default=None,
        help="Write 2.1 natural AttnRes validation queue JSON (+ .sha256) and exit.",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--use-compile", action="store_true")
    p.add_argument("--stale-lease-sec", type=float, default=900.0)
    p.add_argument("--max-runs", type=int, default=0)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    bundle = Stage2Bundle(args.bundle_dir)

    if args.write_canonical_queue is not None:
        q_specs = build_canonical_s2_natural_arch_queue(
            bundle,
            arm_id=args.arm_id.strip() or None,
        )
        rows: list[dict[str, Any]] = [sp.to_dict() for sp in q_specs]
        out_q = args.write_canonical_queue.resolve()
        write_json_with_sha256(
            out_q,
            {
                "schema": "s2_1_natural_arch_queue",
                "bundle_dir": str(args.bundle_dir.resolve()),
                "n_runs": len(rows),
                "runs": rows,
            },
        )
        print(f"[s2-arch] Wrote {out_q} ({len(rows)} natural validation runs)", flush=True)
        return

    if args.write_attnres_queue is not None:
        q_specs = build_s2_natural_attnres_queue(
            bundle,
            arm_id=args.arm_id.strip() or None,
        )
        rows = [sp.to_dict() for sp in q_specs]
        out_q = args.write_attnres_queue.resolve()
        if out_q.is_dir():
            out_q = out_q / "s2_1_attnres_arch_queue.json"
        write_json_with_sha256(
            out_q,
            {
                "schema": "s2_1_natural_arch_queue",
                "campaign_id": "s2_1_attnres_validation",
                "bundle_dir": str(args.bundle_dir.resolve()),
                "n_runs": len(rows),
                "runs": rows,
            },
        )
        print(f"[s2-arch] Wrote {out_q} ({len(rows)} natural AttnRes validation runs)", flush=True)
        return

    is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    ctx = setup_distributed(device=None if is_ddp else args.device)
    out_dir = args.out_dir.resolve()
    runs_dir = out_dir / "runs"
    leases_dir = out_dir / "leases"
    if ctx.rank == 0:
        runs_dir.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    if args.spec_json is not None:
        specs = [ArchitectureRunSpec.from_dict(json.loads(args.spec_json.read_text(encoding="utf-8")))]
    elif args.queue_json is not None:
        raw = json.loads(args.queue_json.read_text(encoding="utf-8"))
        items = raw["runs"] if isinstance(raw, dict) and "runs" in raw else raw
        specs = [ArchitectureRunSpec.from_dict(it) for it in items]
        if int(args.num_shards) > 1:
            specs = [
                sp for idx, sp in enumerate(specs) if idx % int(args.num_shards) == int(args.shard_index)
            ]
    else:
        specs = build_canonical_s2_natural_arch_queue(bundle, arm_id=args.arm_id.strip() or None)

    lease_mgr = (
        SharedLeaseManager(leases_dir, stale_after_sec=float(args.stale_lease_sec))
        if ctx.rank == 0
        else None
    )
    completed = 0
    try:
        for spec in specs:
            if args.max_runs > 0 and completed >= int(args.max_runs):
                break
            lease = None
            should_run = False
            if ctx.rank == 0:
                if not is_arch_run_completed(runs_dir, spec.run_id):
                    assert lease_mgr is not None
                    lease = lease_mgr.try_claim(spec.run_id)
                    should_run = lease is not None
            if ctx.is_distributed:
                flag = torch.tensor([1 if should_run else 0], dtype=torch.int64, device=ctx.device)
                dist.broadcast(flag, src=0)
                should_run = bool(flag.item() > 0)
            if not should_run:
                continue

            if ctx.rank == 0:
                print(
                    f"[s2-arch] Claimed {spec.run_id} "
                    f"(arch={spec.architecture.arch_id}, arm={spec.arm_id}, obj={spec.objective})",
                    flush=True,
                )
            try:
                res = execute_architecture_run(
                    spec,
                    out_dir,
                    natural_bundle=bundle,
                    device=ctx.device,
                    use_compile=bool(args.use_compile),
                    resume=True,
                    lease_manager=lease_mgr,
                    active_lease=lease,
                    install_signal_handlers=True,
                )
            finally:
                if ctx.rank == 0 and lease_mgr is not None and lease is not None:
                    lease_mgr.release(lease)

            if res.get("status") == "preempted":
                sys.exit(PREEMPT_EXIT_CODE)

            completed += 1
            if ctx.rank == 0:
                fe = res.get("final_eval") or {}
                print(
                    f"[s2-arch] Completed {spec.run_id}: "
                    f"dh_univ_cal={fe.get('delta_h_univ_cal')}, Delta_cal={fe.get('Delta_cal')}",
                    flush=True,
                )
    finally:
        if ctx.is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
