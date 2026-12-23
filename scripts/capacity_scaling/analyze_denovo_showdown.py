"""Summarize global and clustered likelihood ladders, paired gauges and external baselines."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.denovo_showdown import (
    analyze_structural_singletons_receipts, summarize_denovo_showdown_study,
)
from src.infosd.capacity_scaling.study import DENOVO_SHOWDOWN_CONFIG, load_config
from src.infosd.core.io import write_json_with_sha256


def analyze(config, receipts=None, bootstrap_draws=400, *, mmseqs_receipts=None, audit=None,
            allow_unlisted_singleton_audit=True):
    if receipts is not None and not isinstance(receipts, (str, Path)):
        return analyze_structural_singletons_receipts(receipts, config, bootstrap_draws=bootstrap_draws)
    return summarize_denovo_showdown_study(
        config, receipts, mmseqs_receipts=mmseqs_receipts, audit=audit, bootstrap_draws=bootstrap_draws,
        allow_unlisted_singleton_audit=allow_unlisted_singleton_audit,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DENOVO_SHOWDOWN_CONFIG)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--mmseqs-receipts", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--require-listed-singleton", action="store_true")
    parser.add_argument("--bootstrap-draws", type=int, default=400)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config = load_config(args.study)
    result = analyze(config, args.receipts, args.bootstrap_draws, mmseqs_receipts=args.mmseqs_receipts,
                     audit=args.audit, allow_unlisted_singleton_audit=not args.require_listed_singleton)
    write_json_with_sha256(args.output or Path(args.receipts or config["output_root"]) / "summary.json", result)


if __name__ == "__main__":
    main()
