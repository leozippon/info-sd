#!/usr/bin/env python3
"""CLI for Module 1: Controlled Checkpoint Unconditional Sampling, Training Similarity & AF3 Confidence.

Supports resumable multi-GPU sharding across controlled ``.pt`` checkpoints (``0.5M..650M``) and
three decoupled or combined execution stages:
  - ``sample_and_similarity``: sample ``N`` sequences per checkpoint (``AR``, ``MLM-15%``, ``MDM``),
    score native log-likelihood + ``H_seq`` + ``distinct_5mer``, compute ``max_train_seq_id``
    against ``train_*.npz`` via ``diamond blastp --ultra-sensitive`` + substring / Smith-Waterman
    fallback, and stage XLA-bucket-sorted ``AlphaFold 3`` input JSONs.
  - ``af3_run``: run sharded ``run_alphafold.py --norun_data_pipeline`` over uncached AF3 input
    JSONs (resuming cleanly across Spot preemptions) and update ``af3_scores*.jsonl``.
  - ``aggregate``: harvest AF3 ``*_summary_confidences.json`` & ``*_confidences.json`` outputs and
    write per-checkpoint ``*.gen_eval.json`` + ``generation_eval_summary.json`` aligned against
    ``Delta_cal(theta)`` (``<= 0.25`` vs ``> 0.25``) and Eq. (4b) ``E_max``.
  - ``all`` (default): execute sampling, similarity, AF3 (when ``--execute-af3`` is passed), and
    campaign aggregation in one pass.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.capability.distributed_eval import (
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.capability.supply_demand.generation_eval import (
    DEFAULT_AF3_BUCKETS,
    DEFAULT_AF3_MODEL_DIR,
    DEFAULT_AF3_PYTHON,
    DEFAULT_AF3_SCRIPT,
    DEFAULT_GIBBS_POLISH_STEPS,
    DEFAULT_GIBBS_REMASK_RATE,
    DEFAULT_MAX_SAMPLE_LEN,
    DEFAULT_MIN_SAMPLE_LEN,
    DEFAULT_SAMPLE_COUNT,
    DEFAULT_SAMPLING_TEMPERATURE,
    DEFAULT_UNMASK_STEPS,
    AF3RunnerConfig,
    evaluate_checkpoint_generation_pipeline,
    refresh_generation_eval_with_af3,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run controlled checkpoint unconditional generation, train similarity, and AF3 evaluation."
    )
    p.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="Directory containing controlled Stage-2 .pt checkpoints to scan.",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="Explicit checkpoint .pt path(s) to evaluate (repeatable).",
    )
    p.add_argument("--glob", type=str, default="*.pt", help="Glob pattern inside --checkpoints-dir.")
    p.add_argument("--bundle-dir", type=Path, default=None, help="Stage-2 bundle directory for splits.")
    p.add_argument("--train-npz", type=Path, default=None, help="Explicit train_*.npz split override.")
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Campaign output root containing bundle & run receipt directories.",
    )
    p.add_argument("--campaign-id", type=str, default=None, help="Optional campaign label.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for samples, AF3, and summaries.")

    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "sample_and_similarity", "af3_run", "aggregate"],
        help="Execution stage.",
    )
    p.add_argument(
        "--execute-af3",
        action="store_true",
        help="Invoke run_alphafold.py --norun_data_pipeline during 'all' or 'af3_run'.",
    )

    # Sampling & likelihood options
    p.add_argument("--n-samples", type=int, default=DEFAULT_SAMPLE_COUNT)
    p.add_argument("--min-len", type=int, default=DEFAULT_MIN_SAMPLE_LEN)
    p.add_argument("--max-len", type=int, default=DEFAULT_MAX_SAMPLE_LEN)
    p.add_argument("--temperature", type=float, default=DEFAULT_SAMPLING_TEMPERATURE)
    p.add_argument("--unmask-steps", type=int, default=DEFAULT_UNMASK_STEPS)
    p.add_argument(
        "--include-mlm-gibbs-diagnostic",
        action="store_true",
        help="For MLM-15%% checkpoints, also evaluate 20-step 15%%-remask Gibbs refinement.",
    )
    p.add_argument("--gibbs-steps", type=int, default=DEFAULT_GIBBS_POLISH_STEPS)
    p.add_argument("--gibbs-remask-rate", type=float, default=DEFAULT_GIBBS_REMASK_RATE)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp32_strict"])
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument(
        "--compute-live-delta-cal",
        action="store_true",
        help="Compute Delta_cal live on eval_unseen_fold if not cached in run receipt.",
    )

    # Sharding & devices
    p.add_argument("--gpus", type=str, default="", help="Comma-separated GPU IDs for multi-GPU sharding.")
    p.add_argument(
        "--no-multi-gpu",
        action="store_true",
        help="Disable automatic multi-GPU sharding when multiple GPUs are visible.",
    )
    p.add_argument("--device", type=str, default="", help="Single-worker PyTorch device ('cuda:0' or 'cpu').")
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--no-resume", action="store_true", help="Re-sample even if cached JSONL exists.")
    p.add_argument("--skip-aggregate", action="store_true", help="Used internally by shard workers.")

    # DIAMOND options
    p.add_argument("--diamond-bin", type=Path, default=None)
    p.add_argument("--diamond-threads", type=int, default=8)

    # AlphaFold 3 options
    p.add_argument("--af3-python", type=str, default=DEFAULT_AF3_PYTHON)
    p.add_argument("--af3-script", type=str, default=DEFAULT_AF3_SCRIPT)
    p.add_argument("--af3-model-dir", type=str, default=DEFAULT_AF3_MODEL_DIR)
    p.add_argument("--af3-jax-cache-dir", type=str, default=None)
    p.add_argument("--af3-num-diffusion-samples", type=int, default=1)
    p.add_argument("--af3-num-recycles", type=int, default=None)
    p.add_argument(
        "--af3-buckets",
        type=str,
        default=",".join(str(b) for b in DEFAULT_AF3_BUCKETS),
    )
    p.add_argument("--af3-gpu-device", type=int, default=None)
    return p.parse_args(argv)


def _discover_checkpoints(args: argparse.Namespace) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for p in args.checkpoint:
        rp = p.resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        if rp not in seen:
            seen.add(rp)
            found.append(rp)
    if args.checkpoints_dir is not None:
        if not args.checkpoints_dir.is_dir():
            raise FileNotFoundError(f"Checkpoints directory not found: {args.checkpoints_dir}")
        for p in sorted(args.checkpoints_dir.glob(args.glob)):
            if not p.is_file() or p.name.startswith("."):
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
    return found


def _build_af3_config(args: argparse.Namespace, gpu_id: int | None = None) -> AF3RunnerConfig:
    buckets = tuple(int(x.strip()) for x in args.af3_buckets.split(",") if x.strip())
    eff_gpu = args.af3_gpu_device if args.af3_gpu_device is not None else gpu_id
    return AF3RunnerConfig(
        python_bin=args.af3_python,
        run_alphafold_py=args.af3_script,
        model_dir=args.af3_model_dir,
        jax_compilation_cache_dir=args.af3_jax_cache_dir,
        num_diffusion_samples=args.af3_num_diffusion_samples,
        num_recycles=args.af3_num_recycles,
        buckets=buckets,
        gpu_device=eff_gpu,
    )


def _launch_multi_gpu_workers(
    gpu_ids: list[str],
    raw_argv: list[str],
    *,
    stage_override: str | None = None,
) -> int:
    n_workers = len(gpu_ids)
    script_path = Path(__file__).resolve()
    filtered_argv: list[str] = []
    skip_next = False
    for tok in raw_argv:
        if skip_next:
            skip_next = False
            continue
        if tok in ("--gpus", "--worker-rank", "--num-workers", "--af3-gpu-device") or (
            stage_override is not None and tok == "--stage"
        ):
            skip_next = True
            continue
        if (
            tok.startswith("--gpus=")
            or tok.startswith("--worker-rank=")
            or tok.startswith("--num-workers=")
            or tok.startswith("--af3-gpu-device=")
            or (stage_override is not None and tok.startswith("--stage="))
        ):
            continue
        if tok in ("--no-multi-gpu", "--skip-aggregate"):
            continue
        filtered_argv.append(tok)
    if stage_override is not None:
        filtered_argv.extend(["--stage", stage_override])

    run_multi_gpu_job_queue(
        list(range(n_workers)),
        lambda _idx, rank, _gpu_tok: [
            sys.executable,
            str(script_path),
            *filtered_argv,
            "--worker-rank",
            str(rank),
            "--num-workers",
            str(n_workers),
            "--af3-gpu-device",
            "0",
            "--no-multi-gpu",
            "--skip-aggregate",
        ],
        gpus=gpu_ids,
        label="run_controlled_generation_eval",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    discovered_ckpts: list[Path] | None = None
    if args.stage in ("all", "sample_and_similarity"):
        discovered_ckpts = _discover_checkpoints(args)

    if (
        not args.gpus
        and not args.device
        and int(args.num_workers) == 1
        and not args.no_multi_gpu
        and os.environ.get("PLM_DISABLE_AUTOSPAWN", "0") != "1"
        and args.stage in ("all", "sample_and_similarity", "af3_run")
        and (args.stage == "af3_run" or len(discovered_ckpts or ()) >= 2)
    ):
        vis_gpus = resolve_visible_gpu_ids()
        if len(vis_gpus) >= 2:
            args.gpus = ",".join(vis_gpus)

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if len(gpu_ids) > 1 and args.stage in ("all", "sample_and_similarity", "af3_run"):
        eff_gpus = (
            gpu_ids[: min(len(gpu_ids), max(1, len(discovered_ckpts)))]
            if discovered_ckpts is not None
            else gpu_ids
        )
        if len(eff_gpus) > 1:
            rc = _launch_multi_gpu_workers(
                eff_gpus,
                raw_argv,
                stage_override="sample_and_similarity" if args.stage == "all" else None,
            )
            if rc != 0:
                return rc
            if args.stage == "all" and args.execute_af3:
                rc_af3 = _launch_multi_gpu_workers(
                    gpu_ids,
                    raw_argv,
                    stage_override="af3_run",
                )
                if rc_af3 != 0:
                    return rc_af3
            if not args.skip_aggregate:
                summary = refresh_generation_eval_with_af3(
                    out_dir,
                    af3_config=_build_af3_config(args),
                    execute_af3=False,
                )
                print(
                    f"[run_controlled_generation_eval] aggregated {summary['n_primary_checkpoints']} "
                    f"checkpoints -> {out_dir / 'generation_eval_summary.json'}",
                    flush=True,
                )
            return 0
        gpu_ids = eff_gpus

    single_gpu_id = int(gpu_ids[0]) if len(gpu_ids) == 1 and gpu_ids[0].isdigit() else None
    if args.device:
        device = torch.device(args.device)
    elif single_gpu_id is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{single_gpu_id}")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    af3_cfg = _build_af3_config(args, gpu_id=single_gpu_id)

    if args.stage in ("all", "sample_and_similarity"):
        ckpts = discovered_ckpts if discovered_ckpts is not None else _discover_checkpoints(args)
        if not ckpts:
            raise SystemExit("Must pass --checkpoint or --checkpoints-dir containing .pt files")
        shard_ckpts = [
            cp for idx, cp in enumerate(ckpts) if idx % int(args.num_workers) == int(args.worker_rank)
        ]
        t0 = time.perf_counter()
        for cp in shard_ckpts:
            evaluate_checkpoint_generation_pipeline(
                cp,
                out_dir=out_dir,
                n_samples=args.n_samples,
                min_len=args.min_len,
                max_len=args.max_len,
                temperature=args.temperature,
                n_unmask_steps=args.unmask_steps,
                include_mlm_gibbs_diagnostic=bool(args.include_mlm_gibbs_diagnostic),
                gibbs_steps=args.gibbs_steps,
                gibbs_remask_rate=args.gibbs_remask_rate,
                batch_size=args.batch_size,
                precision=args.precision,
                seed=args.seed,
                device=device,
                train_npz=args.train_npz,
                bundle_dir=args.bundle_dir,
                output_root=args.output_root,
                campaign_id=args.campaign_id,
                compute_live_delta_cal_if_missing=bool(args.compute_live_delta_cal),
                diamond_bin=args.diamond_bin,
                diamond_threads=args.diamond_threads,
                af3_config=af3_cfg,
                execute_af3=bool(args.stage == "all" and args.execute_af3 and int(args.num_workers) == 1),
                resume=not bool(args.no_resume),
            )
        print(
            f"[run_controlled_generation_eval] rank {args.worker_rank}/{args.num_workers} "
            f"evaluated {len(shard_ckpts)} checkpoints in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    if args.stage == "af3_run":
        refresh_generation_eval_with_af3(
            out_dir,
            af3_config=af3_cfg,
            execute_af3=True,
            worker_rank=args.worker_rank,
            num_workers=args.num_workers,
        )
        return 0

    if not args.skip_aggregate and args.stage in ("all", "sample_and_similarity", "aggregate"):
        run_af3_now = bool(args.stage == "all" and args.execute_af3 and int(args.num_workers) > 1)
        summary = refresh_generation_eval_with_af3(
            out_dir,
            af3_config=af3_cfg,
            execute_af3=run_af3_now,
            worker_rank=args.worker_rank,
            num_workers=args.num_workers,
        )
        print(
            f"[run_controlled_generation_eval] wrote {out_dir / 'generation_eval_summary.json'} "
            f"({summary['n_primary_checkpoints']} primary checkpoints)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
