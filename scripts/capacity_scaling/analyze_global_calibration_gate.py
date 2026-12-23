"""Check exact-bit calibration on every required sealed objective ladder."""

import argparse
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.build_scaling_manifest import receipt_path, rung_counts
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS
from src.infosd.capacity_scaling.global_calibration import (
    PROTEIN, SYNTHETIC, calibration_gate_config_sha256, evaluate_calibration_track, neighbor_permutation_bits,
    required_calibration_tracks,
)
from src.infosd.capacity_scaling.study import GLOBAL_CALIBRATION_CONFIG, load_config, read_sealed_json, study_cells
from src.infosd.core.io import sha256_file, write_json_with_sha256
from src.infosd.synthetic_pool import compute_global_rulebook_true_demand


def _truth_matches(measured, expected):
    """Allow floating point roundoff between staging and analysis hosts."""
    for key, value in expected.items():
        found = measured.get(key)
        if isinstance(value, float):
            if not isinstance(found, (int, float)) or not math.isclose(found, value, rel_tol=1e-12, abs_tol=1e-12):
                return False
        elif found != value:
            return False
    return True


def _ladder(config, root, cell, expected, digests):
    rungs = LADDER_RUNGS[:LADDER_RUNGS.index(config["max_rung"]) + 1]
    rows, by_seed = [], {}
    name = cell["name"]
    synthetic = cell["domain"] == SYNTHETIC
    truth = compute_global_rulebook_true_demand(cell["B_bits"], cell["M"]) if synthetic else dict(
        G=cell["G"], K_global_true_bits=neighbor_permutation_bits(cell["G"]))
    for i in config["seed_indices"]:
        for rung in rungs:
            path = receipt_path(root, config, name, i, rung)
            if not path.is_file():
                continue
            row = read_sealed_json(path)
            task = row["config"]
            if (row["dataset"] != name or row["rung"] != rung or row["seed_idx"] != i
                    or row["seed"] != config["seed"] + i or row["arch"] != config["arch"]
                    or row["objective"] != config["objective"] or row["P_total"] != expected[rung]
                    or row["cluster_counts"] != {"1": cell["M"]} or task["benchmark"] != config["benchmark"]
                    or row.get("selection_tier", task.get("selection_tier")) != "F"
                    or (synthetic and row["D"] != cell["M"] * cell["seq_len"])):
                raise ValueError(f"Receipt does not match calibration cell {name}/{rung}")
            measured = task.get("calibration_truth", {})
            if not _truth_matches(measured, truth):
                raise ValueError(f"Missing or inconsistent global rule budget for {name}/{rung}")
            if not _truth_matches(measured, by_seed.setdefault(i, measured)):
                raise ValueError(f"Inconsistent truth across rungs of {name}")
            if (row.get("calibration_status") == "ok" and row.get("L_F_cal") is not None
                    and math.isfinite(row["L_F_cal"]) and row.get("L_F_cal_se") is not None
                    and 0 <= row["L_F_cal_se"] < math.inf):
                rows.append(row)
                digests.append(sha256_file(path))
    if synthetic:
        acquired = truth["K_global_acquired_bits"]
    else:
        values = [r["K_global_acquired_given_source_bits"] for r in by_seed.values()]
        if any(not 0 <= value <= truth["K_global_true_bits"] * (1 + 1e-12) for value in values):
            raise ValueError("Invalid conditional acquisition")
        acquired = float(np.mean(values)) if values else None
        truth["K_global_acquired_given_source_bits"] = acquired
    complete = len(rows) == len(config["seed_indices"]) * len(rungs)
    return dict(cell, dataset=name, rungs=rows, complete=complete, acquired_bits=acquired, truth=truth)


def analyze(config, receipts=None, *, bootstrap_draws=0):
    root = Path(receipts or config["output_root"])
    results = {}
    digests = []
    for objective in config["objectives"]:
        study = dict(config, objective=objective)
        expected = rung_counts(study)
        items = [_ladder(study, root, cell, expected, digests) for cell in study_cells(study)]
        results[objective] = {
            domain: evaluate_calibration_track(domain, [i for i in items if i["domain"] == domain],
                                               config["gate"], bootstrap_draws=bootstrap_draws)
            for domain in (SYNTHETIC, PROTEIN)
        }
    comparison_complete = bool(results.get("mlm_15")) and all(
        track["checks"]["complete"] for track in results["mlm_15"].values())
    required = required_calibration_tracks(config)
    tracks = [dict(domain=domain, objective=objective, passed=results[objective][domain]["passed"],
                   checks=results[objective][domain]["checks"]) for domain, objective in required]
    passed = bool(digests) and all(track["passed"] for track in tracks)
    return dict(benchmark=config["benchmark"], gate_passed=passed, objectives=results,
                config_sha256=calibration_gate_config_sha256(config), n_receipts=len(digests),
                receipts_sha256=hashlib.sha256("".join(sorted(digests)).encode()).hexdigest(),
                required_tracks=required, tracks=tracks,
                primary="ar", comparison_complete=comparison_complete, policy=config["gate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=GLOBAL_CALIBRATION_CONFIG)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.study)
    report = analyze(config, args.receipts, bootstrap_draws=args.bootstrap_draws)
    write_json_with_sha256(args.output or Path(args.receipts or config["output_root"]) / "summary.json", report)


if __name__ == "__main__":
    main()
