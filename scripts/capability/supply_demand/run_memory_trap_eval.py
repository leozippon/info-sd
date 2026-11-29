#!/usr/bin/env python3
"""CLI for Module 2: Three-Way Statistical (Potts/Profile/GEMME) vs PLM Likelihood vs AF3/ESMFold2 Benchmark.

Executes sharded, resumable evaluation across sequence-identity strata (``>=70%``, ``30–70%``,
``20–30%``, and ``<20%``):
  - Loads family-assigned Experiment 4.2 pools (``e20_confirmatory_20261013``,
    ``progen3_robustness_20261015``, ``exp4_2_phase_space/folded``) and/or generates controlled
    prefix-continuation & infilling candidates from controlled ``35M / 150M / 650M``
    ``{AR, MLM-15%, MDM}`` checkpoints across the 8 Potts/GEMME-equipped families.
  - Scores explicit ``Potts`` Hamiltonian + ``Profile`` + official 3-repeat ``GEMME`` alongside
    ``PLM`` native log-likelihood (``bits/res``), ``H_seq``, and ``distinct_5mer``.
  - Stages/runs sharded ``AlphaFold 3`` (``run_alphafold.py --norun_data_pipeline``) sorted by
    XLA length bucket, joining ``AF3`` (``pTM``, ``pLDDT``, WT ``TM-score``) side-by-side with
    stored ``ESMFold2`` (``pTM``, ``pLDDT``, ``TM-score``).
  - Writes ``memory_trap_summary.json`` (+ ``.sha256``) with within-stratum Spearman, FWL partial
    Spearman ``rho(PLM, AF3 | Potts, GEMME, H_seq)``, top-``1/k`` selection curves, and
    ``AF3`` vs ``ESMFold2`` concordance.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.capability.supply_demand.generation_eval import (
    DEFAULT_AF3_BUCKETS,
    DEFAULT_AF3_MODEL_DIR,
    DEFAULT_AF3_PYTHON,
    DEFAULT_AF3_SCRIPT,
    AF3RunnerConfig,
)
from src.capability.supply_demand.memory_trap_eval import (
    SEALED_8_DOMAINS,
    run_memory_trap_pipeline,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Three-Way Statistical vs PLM Likelihood vs AF3/ESMFold2 Memory-Trap Benchmark."
    )
    p.add_argument(
        "--assets-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository/data root containing pairwise_assets, GEMME runs, and Exp 4.2 pools.",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for candidates, AF3, and summary.")
    p.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="Controlled 35M/150M/650M Stage-2 .pt checkpoint(s) for family continuation/infilling & scoring.",
    )
    p.add_argument("--checkpoints-dir", type=Path, default=None, help="Directory of controlled .pt checkpoints.")
    p.add_argument("--glob", type=str, default="*.pt")

    p.add_argument(
        "--skip-exp42-pools",
        action="store_true",
        help="Evaluate only controlled checkpoint family pools without Exp 4.2 pools.",
    )
    p.add_argument(
        "--exp42-models",
        type=str,
        default="progen2-medium,protgpt2,progen3-112m-bfloat16,progen3-3b-bfloat16",
        help="Comma-separated Experiment 4.2 models to include ('all' for all available).",
    )
    p.add_argument("--exp42-arms", type=str, default="N,Pr,Pr_strong,C")
    p.add_argument("--exp42-max-per-cell", type=int, default=50, help="Max candidates per (model, domain, arm); 0=all.")
    p.add_argument("--domains", type=str, default=",".join(SEALED_8_DOMAINS))
    p.add_argument("--n-per-stratum-target", type=int, default=12)
    p.add_argument("--keep-fractions", type=str, default="0.80,0.50,0.25,0.05")
    p.add_argument("--identity-reference", type=str, default="msa_max", choices=["msa_max", "wt"])

    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp32_strict"])
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--no-resume", action="store_true")

    # AlphaFold 3 options
    p.add_argument("--execute-af3", action="store_true", help="Invoke run_alphafold.py --norun_data_pipeline.")
    p.add_argument("--af3-python", type=str, default=DEFAULT_AF3_PYTHON)
    p.add_argument("--af3-script", type=str, default=DEFAULT_AF3_SCRIPT)
    p.add_argument("--af3-model-dir", type=str, default=DEFAULT_AF3_MODEL_DIR)
    p.add_argument("--af3-jax-cache-dir", type=str, default=None)
    p.add_argument("--af3-num-diffusion-samples", type=int, default=1)
    p.add_argument("--af3-num-recycles", type=int, default=None)
    p.add_argument("--af3-buckets", type=str, default=",".join(str(b) for b in DEFAULT_AF3_BUCKETS))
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    ckpts = _discover_checkpoints(args)
    domains = tuple(d.strip() for d in args.domains.split(",") if d.strip())
    keep_fracs = tuple(float(x.strip()) for x in args.keep_fractions.split(",") if x.strip())
    exp42_arms = tuple(a.strip() for a in args.exp42_arms.split(",") if a.strip())
    exp42_models = (
        None
        if args.exp42_models.strip().lower() == "all"
        else tuple(m.strip() for m in args.exp42_models.split(",") if m.strip())
    )
    max_cell = None if int(args.exp42_max_per_cell) <= 0 else int(args.exp42_max_per_cell)

    buckets = tuple(int(x.strip()) for x in args.af3_buckets.split(",") if x.strip())
    af3_cfg = AF3RunnerConfig(
        python_bin=args.af3_python,
        run_alphafold_py=args.af3_script,
        model_dir=args.af3_model_dir,
        jax_compilation_cache_dir=args.af3_jax_cache_dir,
        num_diffusion_samples=args.af3_num_diffusion_samples,
        num_recycles=args.af3_num_recycles,
        buckets=buckets,
        gpu_device=args.af3_gpu_device,
    )

    t0 = time.perf_counter()
    summary = run_memory_trap_pipeline(
        repo_root=Path(args.assets_root),
        out_dir=Path(args.out_dir),
        controlled_checkpoints=ckpts,
        include_exp42_pools=not bool(args.skip_exp42_pools),
        exp42_models=exp42_models,
        exp42_arms=exp42_arms,
        exp42_max_per_cell=max_cell,
        domains=domains,
        n_per_stratum_target=args.n_per_stratum_target,
        keep_fractions=keep_fracs,
        identity_reference=args.identity_reference,
        batch_size=args.batch_size,
        precision=args.precision,
        seed=args.seed,
        device=device,
        af3_config=af3_cfg,
        execute_af3=bool(args.execute_af3),
        worker_rank=args.worker_rank,
        num_workers=args.num_workers,
        resume=not bool(args.no_resume),
    )
    print(
        f"[run_memory_trap_eval] evaluated {summary['n_candidates_aligned']} aligned candidates "
        f"({summary['stratum_counts']}) in {time.perf_counter() - t0:.1f}s -> "
        f"{Path(args.out_dir) / 'memory_trap_summary.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
