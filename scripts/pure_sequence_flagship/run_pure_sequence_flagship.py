#!/usr/bin/env python3
"""Section 3.4 Pure Single-Sequence PLM (`MLM-15%` + `Block AttnRes [FP32]` + `Looped-k2` + `Engram`) Runner.

Supports:
  1. Single-run execution (`--spec-json`) across 1..64 GPUs (`torchrun`)
  2. Queue-driven multi-run execution (`--queue-json`) with atomic `.json + .sha256` receipts
  3. Multi-host / single-host VRAM & throughput canary (`--canary-scale 1b --canary-steps 20`)
  4. Dual-pool (pure-random and synthetic-GT) queue generation (`--write-dual-pool-queues <dir>`) across 8 x (8xA100) boxes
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

from src.infosd.pure_sequence_flagship import (  # noqa: E402
    AuxGeomConfig,
    NEXTGEN_DEFAULT_OBJECTIVE,
    NextGenRunSpec,
    PREEMPT_EXIT_CODE,
    SharedLeaseManager,
    build_nextgen_architecture_spec,
    choose_milestone_epochs,
    execute_nextgen_run,
    is_nextgen_run_completed,
    setup_distributed,
    slugify_token,
)
from src.infosd.supply_demand.corpus import NaturalBundle  # noqa: E402
from src.infosd.core.io import write_json_with_sha256  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage1_dual_pool"
DEFAULT_SYNTH_POOL_DIR = REPO_ROOT / "output/canonical/s1_0_frozen_pools/synthetic_gt_100m"


def build_dual_pool_box_queues(
    *,
    seed: int = 20261203,
) -> dict[str, list[NextGenRunSpec]]:
    """Construct load-balanced pure-random & synthetic-GT `MLM-15%` queues across 8 boxes.

    Every box (`box_a..box_h`, `8 x A100-80GB` each) completes its assigned queue in ~30-45 minutes:
      - Pure-random pool (`pure_random`, `mlm_15 + Muon`):
          * `0.5m e6000` & `2m e3000` (`Candidate` 2x, `Candidate` core-only, and `Dense`) -> crosses `E_mem ~ 436`
            all the way to asymptotic saturation (`c_inf ~ 0.79 bits/param`) in minutes!
          * `8m rand1p0x e800` (`Candidate 2x` & `Candidate 1x`, paired against completed `Dense 8m e1200`)
          * `35m` & `150m` (`mlm15`-capacity-matched `capacity_ratio=0.25`, `e500` / `e200` covering safe window & onset)
      - Synthetic-GT pool (`synthetic_gt`, `synth25m` & `synth100m`, `mlm_15 + Muon`):
          * `Engram` ratio & anti-shortcut calibration on `synth25m` `35m e80`:
            `1x / 2x / 4x` with `(engram_dropout=0.1, engram_context_mask_prob=0.25)` vs `core_only` & `+aux_geom_head`
          * Scale scan `8m e80`, `35m e80`, `150m e40` on `synth25m` (`Candidate ± aux_geom` vs `Dense`)
          * Large `synth100m` (`D = 100M` tok, `M = 4096`): `35m e30` & `150m e20` (`Candidate ± aux_geom` vs `Dense`)
    """
    boxes: dict[str, list[NextGenRunSpec]] = {f"box_{ch}": [] for ch in "abcdefgh"}

    def _mk_rand(
        preset: str,
        scale_id: str,
        max_ep: int,
        *,
        cap_ratio: float = 1.0,
        bs: int = 128,
        ga: int = 1,
        eng_mult: float | None = None,
        ctx_mask: float = 0.0,
        eng_drop: float = 0.0,
    ) -> NextGenRunSpec:
        arch = build_nextgen_architecture_spec(
            preset,
            scale_id,
            engram_multiplier=eng_mult,
            engram_dropout=eng_drop,
            engram_context_mask_prob=ctx_mask,
        )
        cap_tag = f"rand{slugify_token(f'{cap_ratio:g}x')}"
        reg_tag = "_ctxreg" if ctx_mask > 0.0 else ""
        rid = f"s3_4_s1a_{slugify_token(arch.arch_id)}{reg_tag}_{cap_tag}_mlm_15_{slugify_token(scale_id)}_muon_e{max_ep}"
        return NextGenRunSpec(
            run_id=rid,
            stage="stage1a_pure_random",
            pool_type="pure_random",
            architecture=arch,
            objective=NEXTGEN_DEFAULT_OBJECTIVE,
            max_epochs=max_ep,
            eval_epochs=choose_milestone_epochs(max_ep),
            capacity_ratio=cap_ratio,
            optimizer="muon",
            batch_size=bs,
            grad_accum_steps=ga,
            seed=seed,
            save_final_checkpoint=False,
        )

    def _mk_synth(
        preset: str,
        scale_id: str,
        d_tokens: int,
        max_ep: int,
        *,
        aux_geom: bool = False,
        bs: int = 64,
        ga: int = 1,
        eng_mult: float | None = None,
        eng_drop: float = 0.1,
        ctx_mask: float = 0.25,
    ) -> NextGenRunSpec:
        arch = build_nextgen_architecture_spec(
            preset,
            scale_id,
            engram_multiplier=eng_mult,
            engram_dropout=eng_drop if "dense" not in preset and "core_only" not in preset else 0.0,
            engram_context_mask_prob=ctx_mask if "dense" not in preset and "core_only" not in preset else 0.0,
        )
        d_tag = "synth100m" if d_tokens >= 90_000_000 else "synth25m"
        aux_tag = "_auxgeom" if aux_geom else ""
        reg_tag = f"_cm{int(round(ctx_mask * 100))}" if ("engram" in arch.arch_id or arch.arch_id == "pure_seq_nextgen") else ""
        rid = (
            f"s3_4_s1b_{slugify_token(arch.arch_id)}{reg_tag}{aux_tag}_{d_tag}"
            f"_mlm_15_{slugify_token(scale_id)}_muon_e{max_ep}"
        )
        return NextGenRunSpec(
            run_id=rid,
            stage="stage1b_synthetic_gt",
            pool_type="synthetic_gt",
            architecture=arch,
            objective=NEXTGEN_DEFAULT_OBJECTIVE,
            aux_geom=AuxGeomConfig(enabled=aux_geom),
            max_epochs=max_ep,
            eval_epochs=choose_milestone_epochs(max_ep),
            d_tokens=d_tokens,
            m_families=4096,
            optimizer="muon",
            batch_size=bs,
            grad_accum_steps=ga,
            seed=seed,
            save_final_checkpoint=False,
            eval_downstream_at_milestones=False,
            eval_layerwise_probes_at_final=True,
        )

    # Box A: pure-random asymptotic saturation anchors (0.5m e6000, 2m e3000) + 8m rand1p0x e800 (~32 min)
    boxes["box_a"].extend([
        _mk_rand("dense", "0.5m", 6000, cap_ratio=1.0, bs=128),
        _mk_rand("pure_seq_nextgen_core_only", "0.5m", 6000, cap_ratio=1.0, bs=128),
        _mk_rand("pure_seq_nextgen_engram_2x", "0.5m", 6000, cap_ratio=1.0, bs=128, eng_drop=0.1, ctx_mask=0.25),
        _mk_rand("dense", "2m", 3000, cap_ratio=0.5, bs=128),
        _mk_rand("pure_seq_nextgen_engram_2x", "2m", 3000, cap_ratio=0.5, bs=128, eng_drop=0.1, ctx_mask=0.25),
        _mk_rand("pure_seq_nextgen_engram_2x", "8m", 800, cap_ratio=1.0, bs=128, eng_drop=0.1, ctx_mask=0.25),
    ])

    # Box B: pure-random 35M & 150M MLM-15% pure-random write curve & E_mem onset (~38 min)
    boxes["box_b"].extend([
        _mk_rand("dense", "35m", 600, cap_ratio=0.25, bs=128),
        _mk_rand("pure_seq_nextgen_engram_2x", "35m", 600, cap_ratio=0.25, bs=128, eng_drop=0.1, ctx_mask=0.25),
        _mk_rand("dense", "150m", 120, cap_ratio=0.25, bs=64),
        _mk_rand("pure_seq_nextgen_engram_2x", "150m", 120, cap_ratio=0.25, bs=64, eng_drop=0.1, ctx_mask=0.25),
    ])

    # Box C: synthetic-GT Engram 1x vs 2x vs 4x & regularization calibration on synth25m 35M + 8M (~34 min)
    boxes["box_c"].extend([
        _mk_synth("pure_seq_nextgen_core_only", "35m", 25_000_000, 80, bs=64),
        _mk_synth("pure_seq_nextgen_engram_1x", "35m", 25_000_000, 80, bs=64, eng_drop=0.1, ctx_mask=0.25),
        _mk_synth("pure_seq_nextgen_engram_2x", "35m", 25_000_000, 80, bs=64, eng_drop=0.1, ctx_mask=0.25),
        _mk_synth("pure_seq_nextgen_engram_4x", "35m", 25_000_000, 80, bs=64, eng_drop=0.1, ctx_mask=0.25),
    ])

    # Box D: synthetic-GT AuxGeom ablation at 8M & 35M on synth25m (~32 min)
    boxes["box_d"].extend([
        _mk_synth("pure_seq_nextgen_engram_2x", "8m", 25_000_000, 80, aux_geom=False, bs=128),
        _mk_synth("pure_seq_nextgen_engram_2x", "8m", 25_000_000, 80, aux_geom=True, bs=128),
        _mk_synth("pure_seq_nextgen_engram_2x", "35m", 25_000_000, 80, aux_geom=True, bs=64),
    ])

    # Box E: synthetic-GT 150M Candidate (with & without AuxGeom) on synth25m (~40 min)
    boxes["box_e"].extend([
        _mk_synth("pure_seq_nextgen_engram_2x", "150m", 25_000_000, 40, aux_geom=False, bs=48),
        _mk_synth("pure_seq_nextgen_engram_2x", "150m", 25_000_000, 40, aux_geom=True, bs=48),
    ])

    # Box F: synthetic-GT synth100m 35M Candidate (± AuxGeom) vs Dense (~42 min)
    boxes["box_f"].extend([
        _mk_synth("dense", "35m", 100_000_000, 30, aux_geom=False, bs=96),
        _mk_synth("pure_seq_nextgen_engram_2x", "35m", 100_000_000, 30, aux_geom=False, bs=64),
        _mk_synth("pure_seq_nextgen_engram_2x", "35m", 100_000_000, 30, aux_geom=True, bs=64),
    ])

    # Box G: synthetic-GT synth100m 150M Candidate (pure) + synth100m 8M Dense/Candidate (~42 min)
    boxes["box_g"].extend([
        _mk_synth("dense", "8m", 100_000_000, 30, aux_geom=False, bs=128),
        _mk_synth("pure_seq_nextgen_engram_2x", "8m", 100_000_000, 30, aux_geom=True, bs=128),
        _mk_synth("pure_seq_nextgen_engram_2x", "150m", 100_000_000, 20, aux_geom=False, bs=48),
    ])

    # Box H: synthetic-GT synth100m 150M Candidate (+AuxGeom) + Dense 150M (~44 min)
    boxes["box_h"].extend([
        _mk_synth("dense", "150m", 100_000_000, 20, aux_geom=False, bs=64),
        _mk_synth("pure_seq_nextgen_engram_2x", "150m", 100_000_000, 20, aux_geom=True, bs=48),
    ])

    return boxes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec-json", type=Path, default=None)
    p.add_argument("--queue-json", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--synthetic-pool-dir", type=Path, default=DEFAULT_SYNTH_POOL_DIR)
    p.add_argument("--natural-bundle-dir", type=Path, default=None)
    p.add_argument("--data-cache-dir", type=Path, default=None)
    p.add_argument("--write-dual-pool-queues", type=Path, default=None)
    p.add_argument("--canary-scale", type=str, default=None, help="Run 20-step throughput/VRAM canary for scale (e.g., 1b, 1.3b).")
    p.add_argument("--canary-steps", type=int, default=20)
    p.add_argument("--canary-batch-size", type=int, default=48)
    p.add_argument("--canary-seq-len", type=int, default=512)
    p.add_argument("--canary-out-json", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--stale-lease-sec", type=float, default=900.0)
    p.add_argument("--max-runs", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.write_dual_pool_queues is not None:
        q_dir = args.write_dual_pool_queues.resolve()
        q_dir.mkdir(parents=True, exist_ok=True)
        box_queues = build_dual_pool_box_queues()
        all_rows: list[dict[str, Any]] = []
        for box_name, spec_list in box_queues.items():
            rows = [sp.to_dict() for sp in spec_list]
            all_rows.extend(rows)
            q_path = q_dir / f"dual_pool_{box_name}_queue.json"
            write_json_with_sha256(
                q_path,
                {
                    "schema": "s3_4_nextgen_queue",
                    "stage": "stage1_dual_pool",
                    "shard_name": box_name,
                    "n_runs": len(rows),
                    "runs": rows,
                },
            )
            print(f"[s3.4] Wrote {q_path} ({len(rows)} runs)", flush=True)
        full_path = q_dir / "dual_pool_full_queue.json"
        write_json_with_sha256(
            full_path,
            {
                "schema": "s3_4_nextgen_queue",
                "stage": "stage1_dual_pool",
                "n_runs": len(all_rows),
                "runs": all_rows,
            },
        )
        print(f"[s3.4] Wrote {full_path} ({len(all_rows)} total runs)", flush=True)
        return

    is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_ddp and os.environ.get("PLM_ALLOW_CPU_DDP", "0") != "1" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA is unavailable on distributed rank={os.environ.get('RANK')} "
            f"local_rank={os.environ.get('LOCAL_RANK')}; refusing to fall back to CPU/Gloo."
        )
    ctx = setup_distributed(device=None if is_ddp else args.device)

    try:
        if args.canary_scale is not None:
            arch = build_nextgen_architecture_spec(
                "pure_seq_nextgen_engram_2x",
                args.canary_scale,
                engram_dropout=0.1,
                engram_context_mask_prob=0.25,
            )
            ws = ctx.world_size
            n_seq_canary = max(ws * args.canary_batch_size * (args.canary_steps + 4), 4096)
            spec = NextGenRunSpec(
                run_id=f"s3_4_canary_{slugify_token(args.canary_scale)}_ws{ws}",
                stage="canary",
                pool_type="pure_random",
                architecture=arch,
                objective=NEXTGEN_DEFAULT_OBJECTIVE,
                max_epochs=2,
                n_sequences_override=n_seq_canary,
                optimizer="muon",
                zero1_shard_optimizer=True,
                batch_size=int(args.canary_batch_size),
                max_seq_len=int(args.canary_seq_len),
                save_final_checkpoint=False,
            )
            res = execute_nextgen_run(
                spec,
                args.out_dir,
                data_cache_dir=args.data_cache_dir,
                device=ctx.device,
                resume=False,
                max_steps_override=int(args.canary_steps),
            )
            if ctx.rank == 0:
                print(json.dumps(res, indent=2), flush=True)
                if args.canary_out_json is not None:
                    write_json_with_sha256(args.canary_out_json.resolve(), res)
            return

        if args.spec_json is not None:
            specs = [NextGenRunSpec.from_dict(json.loads(args.spec_json.read_text(encoding="utf-8")))]
        elif args.queue_json is not None:
            doc = json.loads(args.queue_json.read_text(encoding="utf-8"))
            items = doc["runs"] if isinstance(doc, dict) and "runs" in doc else doc
            specs = [NextGenRunSpec.from_dict(it) for it in items]
        else:
            raise ValueError("Provide --spec-json, --queue-json, --canary-scale, or --write-dual-pool-queues")

        out_dir = args.out_dir.resolve()
        runs_dir = out_dir / "runs"
        leases_dir = out_dir / "leases"
        if ctx.rank == 0:
            runs_dir.mkdir(parents=True, exist_ok=True)
            leases_dir.mkdir(parents=True, exist_ok=True)
        if ctx.is_distributed:
            dist.barrier()

        nat_bundle = (
            NaturalBundle(args.natural_bundle_dir.resolve())
            if args.natural_bundle_dir is not None
            else None
        )
        lease_mgr = (
            SharedLeaseManager(leases_dir, stale_after_sec=float(args.stale_lease_sec))
            if ctx.rank == 0
            else None
        )

        completed = 0
        for sp in specs:
            if args.max_runs > 0 and completed >= int(args.max_runs):
                break
            lease = None
            should_run = False
            if ctx.rank == 0:
                from src.infosd.provenance import (
                    canonical_config_snapshot_and_sha256,
                    verify_run_id_config_integrity,
                )

                _, sp_cfg_sha = canonical_config_snapshot_and_sha256(sp)
                verify_run_id_config_integrity(
                    run_id=sp.run_id,
                    expected_config_sha256=sp_cfg_sha,
                    receipt_paths=[runs_dir / f"{sp.run_id}.json"],
                    checkpoint_paths=[
                        out_dir / "checkpoints" / f"{sp.run_id}_latest.pt",
                        out_dir / "checkpoints" / f"{sp.run_id}_final.pt",
                    ],
                )
                if not is_nextgen_run_completed(runs_dir, sp.run_id, expected_config_sha256=sp_cfg_sha):
                    assert lease_mgr is not None
                    lease = lease_mgr.try_claim(sp.run_id)
                    should_run = lease is not None
            if ctx.is_distributed:
                fl = torch.tensor([1 if should_run else 0], dtype=torch.int64, device=ctx.device)
                dist.broadcast(fl, src=0)
                should_run = bool(fl.item() > 0)
            if not should_run:
                continue

            if ctx.rank == 0:
                print(
                    f"[s3.4] Starting {sp.run_id} (stage={sp.stage}, pool={sp.pool_type}, "
                    f"arch={sp.architecture.arch_id}, scale={sp.architecture.scale_id}, ep={sp.max_epochs})",
                    flush=True,
                )
            try:
                res = execute_nextgen_run(
                    sp,
                    out_dir,
                    synthetic_pool_dir=args.synthetic_pool_dir,
                    natural_bundle=nat_bundle,
                    data_cache_dir=args.data_cache_dir,
                    device=ctx.device,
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
                    f"[s3.4] Completed {sp.run_id} in {res.get('wall_sec', 0.0):.1f}s | "
                    f"c_eff_core={fe.get('c_eff_core')} | dh_univ_cal={fe.get('delta_h_univ_cal')} | "
                    f"dh_spec={fe.get('delta_h_spec')} | Delta_cal={fe.get('Delta_cal')}",
                    flush=True,
                )
    finally:
        if ctx.is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
