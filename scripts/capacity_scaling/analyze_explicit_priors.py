"""Compare sealed explicit-prior AR ladders on matched sequence and structure panels."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.analyze_capacity_scaling import iter_run_receipts
from src.infosd.capacity_scaling.explicit_priors import (
    analyze_explicit_prior_conditioning,
    canonical_prior_arm,
)
from src.infosd.capacity_scaling.study import EXPLICIT_PRIORS, EXPLICIT_PRIORS_CONFIG, load_config
from src.infosd.core.io import write_json_with_sha256


def analyze(config, receipts=None, *, mmseqs_receipts=None, bootstrap_draws=0):
    root = Path(receipts or config["output_root"])
    arms = {canonical_prior_arm(arm): [] for arm in config["arms"]}
    for path, _, row in iter_run_receipts([root]):
        arm = canonical_prior_arm(row["dataset"])
        if arm not in arms or row["arch"] != config["arch"]:
            raise ValueError(f"Unexpected explicit prior receipt at {path}")
        arms[arm].append(row)
    if not any(arms.values()):
        raise ValueError("No explicit prior receipts found")

    natural = Path(mmseqs_receipts or root.parent / "mmseqs_natural")
    dataset = f"mmseqs_natural_M{config['source_M']}_n1"
    arms["sequence_baseline"] = []
    for path, _, row in iter_run_receipts(sorted(natural.glob(f"seed_*/{dataset}/{config['arch']}/ar"))):
        if row["dataset"] != dataset or row["arch"] != config["arch"]:
            raise ValueError(f"Unexpected baseline receipt at {path}")
        arms["sequence_baseline"].append(row)
    counts = {arm: len(rows) for arm, rows in arms.items()}
    report = analyze_explicit_prior_conditioning(arms, bootstrap_draws=bootstrap_draws)
    return dict(benchmark=EXPLICIT_PRIORS, n_receipts=sum(counts.values()), arm_counts=counts, **report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=EXPLICIT_PRIORS_CONFIG)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--mmseqs-receipts", type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config = load_config(args.study)
    report = analyze(config, args.receipts, mmseqs_receipts=args.mmseqs_receipts, bootstrap_draws=args.bootstrap_draws)
    write_json_with_sha256(args.output or Path(args.receipts or config["output_root"]) / "summary.json", report)


if __name__ == "__main__":
    main()
