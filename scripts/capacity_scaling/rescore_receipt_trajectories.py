"""Recompute cross-fitted metrics from saved capacity-scaling trajectories."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.analyze_capacity_scaling import iter_run_receipts
from src.infosd.capacity_scaling.evaluator import LOG_TAU_BOUNDS, _receipt_vocab_size, select_cross_fitted_trajectory_optimum
from src.infosd.core.io import write_json_with_sha256

# These fields are absent from a refused selection and must not survive a status change.
SUCCESS_ONLY = {
    "L_T_se", "L_H", "L_H_se", "L_F", "L_F_se", "L_H_cal_se", "L_F_cal_se",
    "delta_cal_H", "delta_cal_H_se", "delta_cal_F", "delta_cal_F_se",
    "delta_h_global", "delta_h_cluster", "delta_h_reuse", "delta_h_instance",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", nargs="+", type=Path, default=[Path("results/capacity_scaling")])
    parser.add_argument("--output-dir", type=Path, help="write copies here instead of updating in place")
    parser.add_argument("--f-collapse-margin", type=float, default=0.12)
    parser.add_argument("--max-loss-margin", type=float, default=0.05)
    parser.add_argument("--dry-run", action="store_true", help="report changes without writing files")
    args = parser.parse_args(argv)

    scanned = changed = 0
    statuses = Counter()
    destinations = set()
    for path, relative, doc in iter_run_receipts(args.receipts):
        scanned += 1
        if doc["config"].get("is_random_pool", False):
            continue
        metrics = select_cross_fitted_trajectory_optimum(
            doc["trajectory"],
            selection_tier=doc.get("selection_tier", doc["config"].get("selection_tier", "H")),
            vocab_size=_receipt_vocab_size(doc),
            log_tau_bounds=doc["config"].get("log_tau_bounds", LOG_TAU_BOUNDS),
            f_collapse_margin=args.f_collapse_margin,
            max_loss_margin=args.max_loss_margin,
        )
        status = metrics["calibration_status"]
        statuses[status] += 1
        updated = doc.copy()
        if status != "ok":
            for key in SUCCESS_ONLY:
                updated.pop(key, None)
        updated.update(metrics)
        changed += updated != doc
        target = path if args.output_dir is None else args.output_dir / relative
        if target in destinations:
            raise ValueError(f"Multiple receipts map to {target}")
        destinations.add(target)
        if not args.dry_run:
            write_json_with_sha256(target, updated)
    print(json.dumps(dict(scanned=scanned, rescored=sum(statuses.values()), changed=changed, status_counts=statuses)))


if __name__ == "__main__":
    main()
