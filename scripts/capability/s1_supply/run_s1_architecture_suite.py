#!/usr/bin/env python3
"""Queue-driven Spot-safe / DDP runner and manifest builder for 1.5 Engram, 1.6 Looped, & 1.7 Routing.

Supports:
  1. Single-run execution via ``--spec-json``
  2. Multi-worker sharded/DDP Spot-safe queue execution via ``--queue-json``
  3. Canonical H100 campaign queue generation via ``--write-canonical-queues``
  4. Automatic routing to ``<canonical-root>/{s1_5_engram, s1_6_looped, s1_7_residual_routing}/runs/``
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

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.architectures import (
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
from src.capability.supply_demand.corpus import atomic_write_json_with_sha256

DEFAULT_CANONICAL_ROOT = Path("/Data/lzp/plm-capability-boundaries/output/canonical")
DEFAULT_SYNTH_POOL_DIR = (
    DEFAULT_CANONICAL_ROOT / "s1_0_frozen_pools" / "synthetic_gt_100m"
)


def build_canonical_s1_architecture_queues(
    *,
    scales: tuple[str, ...] = ("35m", "150m"),
    objectives: tuple[str, ...] = ("ar", "oa_uniform"),
    synth_d_tokens: int = 25_000_000,
    synth_m_families: int = 4096,
    seed: int = 20261129,
    include_attnres: bool = False,
) -> dict[str, list[ArchitectureRunSpec]]:
    """Construct clean, balanced dual-pool production queues for 1.5, 1.6, and 1.7."""
    queues: dict[str, list[ArchitectureRunSpec]] = {
        "s1_5_engram": [],
        "s1_6_looped": [],
        "s1_7_residual_routing": [],
    }

    def _epochs_for(pool_type: str, obj: str, scale_id: str) -> int:
        if pool_type == "pure_random":
            if obj == "ar":
                return 200 if scale_id == "35m" else 150
            return 1200 if scale_id == "35m" else 800
        # Synthetic ground-truth 25M-token slice: captures E_gen (1-3) through E_mem & erasure
        if obj == "ar":
            return 40 if scale_id == "35m" else 20
        return 80 if scale_id == "35m" else 40

    def _batch_for(scale_id: str, preset: str) -> tuple[int, int]:
        if scale_id == "150m" or "engram_8x" in preset:
            return 32, 4
        return 64, 2

    # 1.5 Engram: dense reference + 1x / 4x / 8x (+ 4x_6mer on synthetic large)
    for scale_id in scales:
        engram_presets = ("dense", "engram_1x", "engram_4x", "engram_8x", "engram_4x_6mer")
        for preset in engram_presets:
            arch = build_architecture_spec(preset, scale_id=scale_id)
            bs, ga = _batch_for(scale_id, preset)
            for obj in objectives:
                for pool_type in ("synthetic_gt", "pure_random"):
                    if preset == "engram_4x_6mer" and pool_type == "pure_random":
                        continue
                    max_ep = _epochs_for(pool_type, obj, scale_id)
                    pool_tag = "synth25m" if pool_type == "synthetic_gt" else "rand1p0x"
                    run_id = (
                        f"s1_5_{slugify_token(preset)}_{slugify_token(pool_tag)}"
                        f"_{slugify_token(obj)}_{slugify_token(scale_id)}_muon_e{max_ep}"
                    )
                    queues["s1_5_engram"].append(
                        ArchitectureRunSpec(
                            run_id=run_id,
                            pool_type=pool_type,
                            architecture=arch,
                            objective=obj,
                            max_epochs=max_ep,
                            eval_epochs=choose_milestone_epochs(max_ep),
                            capacity_ratio=1.0,
                            d_tokens=synth_d_tokens,
                            m_families=synth_m_families,
                            optimizer="muon",
                            batch_size=bs,
                            grad_accum_steps=ga,
                            seed=seed,
                            eval_layerwise_probes_at_final=(pool_type == "synthetic_gt"),
                            eval_layerwise_probes_at_milestones=False,
                        )
                    )

    # 1.6 Looped: looped_k1 / looped_k2 / looped_k4 at strictly identical P_core
    for scale_id in scales:
        for preset in ("looped_k1", "looped_k2", "looped_k4"):
            arch = build_architecture_spec(preset, scale_id=scale_id)
            bs, ga = _batch_for(scale_id, preset)
            if preset == "looped_k4" and scale_id == "150m":
                bs, ga = 16, 8
            for obj in objectives:
                for pool_type in ("synthetic_gt", "pure_random"):
                    max_ep = _epochs_for(pool_type, obj, scale_id)
                    pool_tag = "synth25m" if pool_type == "synthetic_gt" else "rand1p0x"
                    run_id = (
                        f"s1_6_{slugify_token(preset)}_{slugify_token(pool_tag)}"
                        f"_{slugify_token(obj)}_{slugify_token(scale_id)}_muon_e{max_ep}"
                    )
                    queues["s1_6_looped"].append(
                        ArchitectureRunSpec(
                            run_id=run_id,
                            pool_type=pool_type,
                            architecture=arch,
                            objective=obj,
                            max_epochs=max_ep,
                            eval_epochs=choose_milestone_epochs(max_ep),
                            capacity_ratio=1.0,
                            d_tokens=synth_d_tokens,
                            m_families=synth_m_families,
                            optimizer="muon",
                            batch_size=bs,
                            grad_accum_steps=ga,
                            seed=seed,
                            eval_layerwise_probes_at_final=(pool_type == "synthetic_gt"),
                        )
                    )

    # 1.7 Residual Anti-Erasure & Sparse Routing:
    # mHC, Value Residual, Gated Attention (headwise & elementwise) across 35m & 150m,
    # plus MoE iso-P_total (35m active / ~150M total) and iso-active-FLOPs triad on 35m!
    for scale_id in scales:
        anti_erasure_presets = (
            "mhc",
            "value_residual",
            "gated_attn_headwise",
            "gated_attn_elementwise",
        )
        routing_presets = (
            ("moe_iso_total_150m", "moe_4x", "moe_2x", "moe_2x_engram_2x")
            if scale_id == "35m"
            else ("moe_2x",)
        )
        for preset in anti_erasure_presets + routing_presets:
            arch = build_architecture_spec(preset, scale_id=scale_id)
            bs, ga = _batch_for(scale_id, preset)
            for obj in objectives:
                for pool_type in ("synthetic_gt", "pure_random"):
                    max_ep = _epochs_for(pool_type, obj, scale_id)
                    pool_tag = "synth25m" if pool_type == "synthetic_gt" else "rand1p0x"
                    run_id = (
                        f"s1_7_{slugify_token(preset)}_{slugify_token(pool_tag)}"
                        f"_{slugify_token(obj)}_{slugify_token(scale_id)}_muon_e{max_ep}"
                    )
                    queues["s1_7_residual_routing"].append(
                        ArchitectureRunSpec(
                            run_id=run_id,
                            pool_type=pool_type,
                            architecture=arch,
                            objective=obj,
                            max_epochs=max_ep,
                            eval_epochs=choose_milestone_epochs(max_ep),
                            capacity_ratio=1.0,
                            d_tokens=synth_d_tokens,
                            m_families=synth_m_families,
                            optimizer="muon",
                            batch_size=bs,
                            grad_accum_steps=ga,
                            seed=seed,
                            eval_layerwise_probes_at_final=(pool_type == "synthetic_gt"),
                        )
                    )

    if include_attnres:
        queues["s1_7_residual_routing"].extend(
            build_s1_7_attnres_expansion_queue(
                synth_d_tokens=synth_d_tokens,
                synth_m_families=synth_m_families,
                seed=seed,
            )
        )

    return queues


def build_s1_7_attnres_expansion_queue(
    *,
    synth_d_tokens: int = 25_000_000,
    synth_m_families: int = 4096,
    seed: int = 20261129,
) -> list[ArchitectureRunSpec]:
    """Build complete 154-run 1.7 Kimi AttnRes & synergy expansion queue (Muon + AdamW + Combos)."""

    def _epochs_for(pool_type: str, obj: str, scale_id: str) -> int:
        if pool_type == "pure_random":
            if obj == "ar":
                return 200 if scale_id in ("8m", "35m") else 150
            return 1200 if scale_id in ("8m", "35m") else 800
        if obj == "ar":
            return 40 if scale_id in ("8m", "35m") else 20
        return 80 if scale_id in ("8m", "35m") else 40

    def _batch_for(scale_id: str, preset: str) -> tuple[int, int]:
        if scale_id == "150m":
            if "looped" in preset or "engram" in preset:
                return 16, 8
            return 32, 4
        return 64, 2

    def _probe_milestones_for(pool_type: str, obj: str, scale_id: str) -> tuple[int, ...]:
        if pool_type == "synthetic_gt" and obj == "ar":
            if scale_id == "35m":
                return (5, 10, 20, 40)
            if scale_id == "150m":
                return (5, 10, 20)
        return ()

    def _make_spec(
        preset: str,
        scale_id: str,
        obj: str,
        pool_type: str,
        optimizer: str,
    ) -> ArchitectureRunSpec:
        arch = build_architecture_spec(preset, scale_id=scale_id)
        max_ep = _epochs_for(pool_type, obj, scale_id)
        bs, ga = _batch_for(scale_id, preset)
        pool_tag = "synth25m" if pool_type == "synthetic_gt" else "rand1p0x"
        run_id = (
            f"s1_7_{slugify_token(preset)}_{slugify_token(pool_tag)}"
            f"_{slugify_token(obj)}_{slugify_token(scale_id)}_{slugify_token(optimizer)}_e{max_ep}"
        )
        return ArchitectureRunSpec(
            run_id=run_id,
            pool_type=pool_type,
            architecture=arch,
            objective=obj,
            max_epochs=max_ep,
            eval_epochs=choose_milestone_epochs(max_ep),
            probe_milestone_epochs=_probe_milestones_for(pool_type, obj, scale_id),
            capacity_ratio=1.0,
            d_tokens=synth_d_tokens,
            m_families=synth_m_families,
            optimizer=optimizer,
            batch_size=bs,
            grad_accum_steps=ga,
            seed=seed,
            eval_layerwise_probes_at_final=(pool_type == "synthetic_gt"),
            eval_layerwise_probes_at_milestones=False,
        )

    runs: list[ArchitectureRunSpec] = []

    # 1. Single-Module Muon Full Grid (36 AttnRes + 20 matched Muon baselines = 56 runs)
    for scale_id in ("8m", "35m", "150m"):
        for preset in ("attnres_full", "attnres_block"):
            for obj in ("ar", "mlm_15", "oa_uniform"):
                for pool_type in ("synthetic_gt", "pure_random"):
                    runs.append(_make_spec(preset, scale_id, obj, pool_type, "muon"))

    for preset in ("dense", "mhc"):
        for obj in ("ar", "mlm_15", "oa_uniform"):
            for pool_type in ("synthetic_gt", "pure_random"):
                runs.append(_make_spec(preset, "8m", obj, pool_type, "muon"))
        for scale_id in ("35m", "150m"):
            for pool_type in ("synthetic_gt", "pure_random"):
                runs.append(_make_spec(preset, scale_id, "mlm_15", pool_type, "muon"))

    # 2. Single-Module AdamW Full Control Grid across 8m / 35m / 150m x {AR, MLM-15%, MDM} x Dual-Pool (54 runs)
    for scale_id in ("8m", "35m", "150m"):
        for preset in ("dense", "attnres_full", "attnres_block"):
            for obj in ("ar", "mlm_15", "oa_uniform"):
                for pool_type in ("synthetic_gt", "pure_random"):
                    runs.append(_make_spec(preset, scale_id, obj, pool_type, "adamw"))

    # 3. Architectural Synergy Combos (40 + 4 = 44 runs)
    synergy_presets = (
        "attnres_block_looped_k2_shared",
        "attnres_block_looped_k2_indep",
        "attnres_block_engram_4x",
        "attnres_block_mhc",
        "attnres_block_engram_4x_looped_k2",
    )
    for scale_id in ("35m", "150m"):
        for preset in synergy_presets:
            for obj in ("ar", "oa_uniform"):
                for pool_type in ("synthetic_gt", "pure_random"):
                    runs.append(_make_spec(preset, scale_id, obj, pool_type, "muon"))

    for obj in ("ar", "oa_uniform"):
        for pool_type in ("synthetic_gt", "pure_random"):
            runs.append(
                _make_spec("attnres_full_engram_4x_looped_k2", "35m", obj, pool_type, "muon")
            )

    return runs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run or emit Supply-Side Architecture Suite (1.5 Engram, 1.6 Looped, 1.7 Routing)."
    )
    p.add_argument("--spec-json", type=Path, default=None, help="Single ArchitectureRunSpec JSON file.")
    p.add_argument("--queue-json", type=Path, default=None, help="Queue JSON containing ArchitectureRunSpec list.")
    p.add_argument(
        "--write-canonical-queues",
        type=Path,
        default=None,
        help="Write canonical s1_5 / s1_6 / s1_7 queue JSONs (+ .sha256) into this directory and exit.",
    )
    p.add_argument(
        "--write-attnres-queue",
        type=Path,
        default=None,
        help="Write 1.7 AttnRes & synergy expansion queue JSON (+ .sha256) to this path and exit.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Explicit output directory (containing runs/, checkpoints/, leases/). "
        "If omitted, routes automatically under --canonical-root/<s1_5|s1_6|s1_7>/.",
    )
    p.add_argument("--canonical-root", type=Path, default=DEFAULT_CANONICAL_ROOT)
    p.add_argument(
        "--synthetic-pool-dir",
        type=Path,
        default=None,
        help="Optional override for synthetic_gt_100m directory (auto-resolves PLM_FROZEN_POOLS_ROOT / /Data / Cuihu).",
    )
    p.add_argument("--data-cache-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--use-compile", action="store_true")
    p.add_argument("--stale-lease-sec", type=float, default=900.0)
    p.add_argument("--max-runs", type=int, default=0, help="Stop after N runs (0 = drain queue).")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    return p.parse_args()


def _resolve_out_dir(spec: ArchitectureRunSpec, args: argparse.Namespace) -> Path:
    if args.out_dir is not None:
        return args.out_dir.resolve()
    return (args.canonical_root.resolve() / spec.canonical_campaign_subdir)


def _load_specs(args: argparse.Namespace) -> list[ArchitectureRunSpec]:
    if args.spec_json is not None:
        doc = json.loads(args.spec_json.read_text(encoding="utf-8"))
        return [ArchitectureRunSpec.from_dict(doc)]
    if args.queue_json is not None:
        doc = json.loads(args.queue_json.read_text(encoding="utf-8"))
        items = doc["runs"] if isinstance(doc, dict) and "runs" in doc else doc
        specs = [ArchitectureRunSpec.from_dict(item) for item in items]
        if int(args.num_shards) > 1:
            s_idx = int(args.shard_index)
            n_sh = int(args.num_shards)
            specs = [sp for idx, sp in enumerate(specs) if idx % n_sh == s_idx]
        return specs
    raise ValueError(
        "Provide --spec-json, --queue-json, --write-canonical-queues, or --write-attnres-queue"
    )


def main() -> None:
    args = parse_args()

    if args.write_attnres_queue is not None:
        spec_list = build_s1_7_attnres_expansion_queue()
        rows = [sp.to_dict() for sp in spec_list]
        out_q = args.write_attnres_queue.resolve()
        if out_q.is_dir():
            out_q = out_q / "s1_7_attnres_expansion_queue.json"
        atomic_write_json_with_sha256(
            out_q,
            {
                "schema": "s1_architecture_queue",
                "campaign_id": "s1_7_attnres_expansion",
                "n_runs": len(rows),
                "runs": rows,
            },
        )
        print(f"[s1-arch] Wrote {out_q} ({len(rows)} AttnRes expansion runs)", flush=True)
        return

    if args.write_canonical_queues is not None:
        target_root = args.write_canonical_queues.resolve()
        target_root.mkdir(parents=True, exist_ok=True)
        queues = build_canonical_s1_architecture_queues()
        combined: list[dict[str, Any]] = []
        for campaign_id, spec_list in queues.items():
            sub_dir = target_root / campaign_id
            sub_dir.mkdir(parents=True, exist_ok=True)
            rows = [sp.to_dict() for sp in spec_list]
            combined.extend(rows)
            payload = {
                "schema": "s1_architecture_queue",
                "campaign_id": campaign_id,
                "n_runs": len(rows),
                "runs": rows,
            }
            q_path = sub_dir / f"{campaign_id}_queue.json"
            atomic_write_json_with_sha256(q_path, payload)
            print(f"[s1-arch] Wrote {q_path} ({len(rows)} runs)", flush=True)

        all_path = target_root / "s1_architecture_full_queue.json"
        atomic_write_json_with_sha256(
            all_path,
            {
                "schema": "s1_architecture_queue",
                "campaign_id": "s1_5_to_s1_7_combined",
                "n_runs": len(combined),
                "runs": combined,
            },
        )
        print(f"[s1-arch] Wrote combined {all_path} ({len(combined)} total runs)", flush=True)
        return

    is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    ctx = setup_distributed(device=None if is_ddp else args.device)
    specs = _load_specs(args)

    completed_count = 0
    try:
        for spec in specs:
            if args.max_runs > 0 and completed_count >= int(args.max_runs):
                break

            out_dir = _resolve_out_dir(spec, args)
            runs_dir = out_dir / "runs"
            leases_dir = out_dir / "leases"
            if ctx.rank == 0:
                runs_dir.mkdir(parents=True, exist_ok=True)
            if ctx.is_distributed:
                dist.barrier()

            lease_mgr = (
                SharedLeaseManager(leases_dir, stale_after_sec=float(args.stale_lease_sec))
                if ctx.rank == 0
                else None
            )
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
                    f"[s1-arch] Claimed {spec.run_id} "
                    f"(arch={spec.architecture.arch_id}, pool={spec.pool_type}, "
                    f"obj={spec.objective}, scale={spec.architecture.scale_id})",
                    flush=True,
                )

            try:
                res = execute_architecture_run(
                    spec,
                    out_dir,
                    synthetic_pool_dir=args.synthetic_pool_dir,
                    data_cache_dir=args.data_cache_dir,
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
                if ctx.rank == 0:
                    print(f"[s1-arch] Preempted cleanly on {spec.run_id}; exiting {PREEMPT_EXIT_CODE}", flush=True)
                sys.exit(PREEMPT_EXIT_CODE)

            completed_count += 1
            if ctx.rank == 0:
                fe = res.get("final_eval") or {}
                print(
                    f"[s1-arch] Completed {spec.run_id}: "
                    f"c_eff_core={fe.get('c_eff_core')}, c_eff_total={fe.get('c_eff_total')}, "
                    f"Delta_cal={fe.get('Delta_cal')}",
                    flush=True,
                )
    finally:
        if ctx.is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
