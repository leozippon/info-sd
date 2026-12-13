"""CLI builder for Chapter 6 coupled synthetic pools across motif-sharing exponents alpha."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.synthetic_pool import (
    HamiltonianConfig,
    M_SEEN_FAMILIES,
    M_UNSEEN_FAMILIES,
    SEQS_PER_SEEN_FAMILY,
    SEQS_PER_UNSEEN_FAMILY,
    build_and_freeze_synthetic_gt_100m,
)


def _alpha_tag(alpha: float) -> str:
    return f"alpha_{alpha:.2f}".replace(".", "p").rstrip("0").rstrip("p")


def generate_pools(
    output_root: Path,
    *,
    alphas: list[float],
    n_seen_families: int = M_SEEN_FAMILIES,
    n_unseen_families: int = M_UNSEEN_FAMILIES,
    seqs_per_seen_family: int = SEQS_PER_SEEN_FAMILY,
    seqs_per_unseen_family: int = SEQS_PER_UNSEEN_FAMILY,
    device: str = "cuda:0",
    master_seed: int = 20261129,
) -> dict[str, Any]:
    """Build and freeze synthetic pools for each motif-sharing exponent ``alpha``."""
    output_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"output_root": str(output_root), "pools": {}}

    for alpha in alphas:
        tag = _alpha_tag(float(alpha))
        pool_dir = output_root / f"synthetic_gt_{tag}"
        cfg = HamiltonianConfig(
            master_seed=int(master_seed),
            motif_sharing_alpha=float(alpha),
        )
        manifest = build_and_freeze_synthetic_gt_100m(
            pool_dir,
            ham_config=cfg,
            n_seen_families=int(n_seen_families),
            n_unseen_families=int(n_unseen_families),
            seqs_per_seen_family=int(seqs_per_seen_family),
            seqs_per_unseen_family=int(seqs_per_unseen_family),
            device=device,
        )
        summary["pools"][tag] = {
            "alpha": float(alpha),
            "pool_dir": str(pool_dir),
            "ground_truth_entropies": manifest["ground_truth_entropies"],
            "distinct_motif_table_counts": manifest["distinct_motif_table_counts"],
            "holdout_counts": manifest["holdout_counts"],
        }

    (output_root / "synthetic_pools_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/home/dataset-assist-0/liuzipeng/infosd_datasets/synthetic_pools"),
    )
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.7, 1.0])
    parser.add_argument("--n-seen-families", type=int, default=M_SEEN_FAMILIES)
    parser.add_argument("--n-unseen-families", type=int, default=M_UNSEEN_FAMILIES)
    parser.add_argument("--seqs-per-seen-family", type=int, default=SEQS_PER_SEEN_FAMILY)
    parser.add_argument("--seqs-per-unseen-family", type=int, default=SEQS_PER_UNSEEN_FAMILY)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--master-seed", type=int, default=20261129)
    args = parser.parse_args(argv)

    summary = generate_pools(
        args.output_root,
        alphas=args.alphas,
        n_seen_families=args.n_seen_families,
        n_unseen_families=args.n_unseen_families,
        seqs_per_seen_family=args.seqs_per_seen_family,
        seqs_per_unseen_family=args.seqs_per_unseen_family,
        device=args.device,
        master_seed=args.master_seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
