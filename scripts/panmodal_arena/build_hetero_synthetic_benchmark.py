#!/usr/bin/env python3
"""Build Heterogeneous Multi-Hamiltonian Protein Benchmark (``synthetic_gt_hetero``).

Constructs a self-contained, SHA-256-manifested internal screening benchmark directory
(default ``results/flagship_sizing_and_pretraining/panmodal_flagship/hetero_synthetic_benchmark``) replacing homogeneous fixed-length
synthetic screening with realistic structural and functional heterogeneity across ``M``
superfamilies:

  1. Variable-length multi-segment chains (``L in [96, 512]``) combining ``1-3`` structural
     segments with ``6-18`` residue flexible inter-domain linkers and loop/linker indels.
  2. Five distinct biophysical microenvironment Hamiltonians mixed across multi-domain
     chains: ``alpha_bundle``, ``beta_barrel``, ``alpha_beta_rossmann``,
     ``transmembrane_helix``, and ``disordered_idr``.
  3. Exact closed-form partition functions ``log Z(F)``, exact sequence log-probabilities
     ``log P_GT(S | F)``, exact Bayes-optimal ``H_GT(F)`` (``bits/res``), paired 4-atom
     ``(N, CA, C, O)`` + ``C_beta`` 3D coordinates, residue burial, ``|i-j| >= 24`` long-range
     contact maps, and exact single/double-mutant epistatic ``ddG`` + functional-hotspot
     mutational assay panels across zero-leakage ``train``, ``eval_train_sub``,
     ``eval_unseen_homolog``, and ``eval_unseen_fold`` splits.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.supply_demand.corpus import atomic_write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.spec import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.synthetic_pool.hetero_benchmark import (  # noqa: E402
    HETERO_BENCHMARK_SCHEMA,
    HeteroBenchmarkConfig,
    MAX_CHAIN_LEN,
    MIN_CHAIN_LEN,
    build_hetero_synthetic_bundle,
)

DEFAULT_OUTPUT_DIR = Path("results/flagship_sizing_and_pretraining/panmodal_flagship/hetero_synthetic_benchmark")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the heterogeneous multi-Hamiltonian internal protein screening benchmark "
            "(synthetic_gt_hetero) replacing homogeneous fixed-length synthetic screening."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output benchmark bundle directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--n-families",
        type=int,
        default=120,
        help="Total number of superfamilies across seen and held-out unseen folds (default: 120, >= 10)",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=2_500_000,
        help="Target training amino-acid token budget across seen superfamilies (default: 2,500,000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261208,
        help="Deterministic master PRNG seed (default: 20261208)",
    )
    parser.add_argument(
        "--n-eval-train-sub",
        type=int,
        default=256,
        help="Target sequence count for eval_train_sub split (default: 256)",
    )
    parser.add_argument(
        "--n-eval-unseen-homolog",
        type=int,
        default=256,
        help="Target sequence count for eval_unseen_homolog split (default: 256)",
    )
    parser.add_argument(
        "--n-eval-unseen-fold",
        type=int,
        default=256,
        help="Target sequence count for held-out eval_unseen_fold split (default: 256)",
    )
    parser.add_argument(
        "--n-morphs-per-family",
        type=int,
        default=4,
        help="Number of distinct loop/linker indel length morphs per superfamily (default: 4)",
    )
    parser.add_argument(
        "--min-chain-len",
        type=int,
        default=MIN_CHAIN_LEN,
        help=f"Minimum chain residue length (default: {MIN_CHAIN_LEN})",
    )
    parser.add_argument(
        "--max-chain-len",
        type=int,
        default=MAX_CHAIN_LEN,
        help=f"Maximum chain residue length (default: {MAX_CHAIN_LEN})",
    )
    parser.add_argument(
        "--unseen-fold-fraction",
        type=float,
        default=0.20,
        help="Fraction of fold topologies held out for eval_unseen_fold across all 5 classes (default: 0.20)",
    )
    parser.add_argument(
        "--receipt-json",
        type=Path,
        default=None,
        help="Optional standalone build receipt JSON path (+ .sha256 sidecar)",
    )
    return parser.parse_args(argv)


def run_build(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = HeteroBenchmarkConfig(
        seed=int(args.seed),
        min_chain_len=int(args.min_chain_len),
        max_chain_len=int(args.max_chain_len),
        n_morphs_per_family=int(args.n_morphs_per_family),
        unseen_fold_fraction=float(args.unseen_fold_fraction),
    )
    manifest = build_hetero_synthetic_bundle(
        args.output_dir,
        n_families=int(args.n_families),
        target_tokens=int(args.target_tokens),
        n_eval_train_sub=int(args.n_eval_train_sub),
        n_eval_unseen_homolog=int(args.n_eval_unseen_homolog),
        n_eval_unseen_fold=int(args.n_eval_unseen_fold),
        seed=int(args.seed),
        config=cfg,
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)

    if args.receipt_json is not None:
        receipt = {
            "schema": f"{HETERO_BENCHMARK_SCHEMA}_build_receipt",
            "output_dir": str(Path(args.output_dir)),
            "elapsed_sec": elapsed_sec,
            "n_families_total": manifest["n_families_total"],
            "n_seen_families": manifest["n_seen_families"],
            "n_unseen_fold_families": manifest["n_unseen_fold_families"],
            "realized_train_tokens": manifest["realized_train_tokens"],
            "mean_seen_family_h_gt_bits_per_res": manifest["mean_seen_family_h_gt_bits_per_res"],
            "mean_unseen_fold_h_gt_bits_per_res": manifest["mean_unseen_fold_h_gt_bits_per_res"],
            "mean_folded_contact_coupling_auroc": manifest["mean_folded_contact_coupling_auroc"],
            "zero_leakage_audit": manifest["zero_leakage_audit"],
        }
        assert_no_forbidden_infra_strings(receipt, label="build_receipt_json")
        atomic_write_json_with_sha256(Path(args.receipt_json), receipt)

    tr = manifest["splits"]["train"]
    uf = manifest["splits"]["eval_unseen_fold"]
    print(
        f"[synthetic_gt_hetero] Built {manifest['n_families_total']} superfamilies "
        f"({manifest['n_seen_families']} seen, {manifest['n_unseen_fold_families']} unseen_fold) "
        f"in {elapsed_sec:.2f}s -> {args.output_dir}\n"
        f"  train: N={tr['n_sequences']:,} tokens={tr['total_tokens']:,} "
        f"L=[{tr['min_length']}, {tr['max_length']}] (mean={tr['mean_length']:.1f})\n"
        f"  eval_unseen_fold: N={uf['n_sequences']:,} regimes={uf['regime_sequence_counts']}\n"
        f"  H_GT(seen)={manifest['mean_seen_family_h_gt_bits_per_res']:.3f} bits/res | "
        f"contact-coupling AUROC={manifest['mean_folded_contact_coupling_auroc']:.4f}",
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
