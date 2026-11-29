#!/usr/bin/env python3
"""CLI for Section 2.4 Explicit Evolutionary Information Benchmark (Profile, Potts PLL, GEMME)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.evolutionary_benchmark.runner import run_s2_4_explicit_evolutionary_benchmark


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run Section 2.4 Explicit Evolutionary Information Benchmark "
            "(Profile, Regularized Full & Contact-Sparse Potts PLL, GEMME) on Section 2.1 held-out families."
        )
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=Path("/Data/lzp/plm-capability-boundaries"),
        help="Repository root containing output/, data/, external/, and results/.",
    )
    p.add_argument(
        "--canonical-out-json",
        type=Path,
        default=Path(
            "/Data/lzp/plm-capability-boundaries/output/canonical/s2_4_evolutionary_explicit/explicit_evolutionary_benchmark_summary.json"
        ),
        help="Canonical summary JSON output path.",
    )
    p.add_argument(
        "--results-out-json",
        type=Path,
        default=Path(
            "/Data/lzp/plm-capability-boundaries/results/extensions/supply_demand_phase2_20261128/explicit_evolutionary_benchmark_summary.json"
        ),
        help="Results mirror summary JSON output path.",
    )
    p.add_argument("--device", type=str, default="cuda:0", help="PyTorch device (use CUDA_VISIBLE_DEVICES=3).")
    p.add_argument("--threads", type=int, default=16, help="CPU threads for DIAMOND alignments.")
    p.add_argument("--max-potts-per-m-tier", type=int, default=64, help="Potts families per M-tier in p2_m4096.")
    p.add_argument("--max-potts-large", type=int, default=128, help="Potts families per arm in stage2_large_25m.")
    p.add_argument("--max-potts-u50", type=int, default=160, help="Potts families in p2_uniref50_240m.")
    p.add_argument("--max-contact-sparse", type=int, default=96, help="3D-structure families for Contact-Sparse vs Full Potts.")
    p.add_argument("--potts-max-iter", type=int, default=70, help="Max L-BFGS iterations per Potts PLL fit.")
    p.add_argument("--seed", type=int, default=20261129, help="Deterministic RNG seed.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_s2_4_explicit_evolutionary_benchmark(
        repo_root=args.repo_root,
        canonical_out_json=args.canonical_out_json,
        results_out_json=args.results_out_json,
        device_str=args.device,
        threads=args.threads,
        max_potts_per_m_tier=args.max_potts_per_m_tier,
        max_potts_large=args.max_potts_large,
        max_potts_u50=args.max_potts_u50,
        max_contact_sparse=args.max_contact_sparse,
        potts_max_iter=args.potts_max_iter,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
