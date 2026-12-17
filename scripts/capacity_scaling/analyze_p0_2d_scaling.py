"""Analyze dense MLM ladders, keeping each planted exponent and blind target separate."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.analyze_capacity_scaling import load_receipts
from scripts.capacity_scaling.build_p0_manifest import (
    ANCHORED_RUNS,
    CONTROLS,
    DEFAULT_CONFIG,
    TRUTH_NAME,
    SYNTHETIC_SOURCE,
    synthetic_training,
    load_config,
    study_cells,
)
from src.infosd.capacity_scaling.scaling_law import (
    _eligible,
    compare_capacity_surfaces,
    estimate_saturation_scale,
    evaluate_regret_bracket,
    evaluate_synthetic_mdl_tracking,
    fit_clustered_scaling_law,
    fit_inter_cluster_slice_power_law,
    fit_intra_cluster_slice_hill,
    predict_blind_p_sat,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import write_json_with_sha256


def load_truth(path, *, master_seed=None):
    if not valid_receipt(path):
        raise ValueError(f"Missing or invalid demand receipt: {path}")
    doc = json.loads(path.read_text())
    if master_seed is not None and doc["master_seed"] != master_seed:
        raise ValueError("Synthetic demand seed mismatch. Restage the analytical table.")
    rows = doc["cells"]
    if any(row["source"] != SYNTHETIC_SOURCE for row in rows):
        raise ValueError("Expected coherent domain demand")
    truth = {(r["alpha"], r["M"], r["n"]): r for r in rows}
    if len(truth) != len(rows):
        raise ValueError("Duplicate analytical cells")
    return truth


def _blind(name, fit, records, measured):
    result = dict(dataset=name, P_hat=None, grid_min_L_H_cal=None, L_H_cal=None, regret_bits_per_res=None)
    result.update(P_sat=measured, log_error=None)
    if not records:
        return dict(result, status="missing_ladder")
    p = predict_blind_p_sat(fit, records[0]["cluster_counts"])
    if p is None:
        return dict(result, status=fit["status"])
    result["P_hat"] = p
    if measured is not None:
        result["log_error"] = math.log(p / measured)
    rows = _eligible(records)
    if not rows:
        return dict(result, status="no_calibrated_rungs")
    best = min(r["L_H_cal"] for r in rows)
    score = evaluate_regret_bracket(rows, p, L_inf=best)[2]
    return dict(
        result,
        status="ok" if score["regret"] is not None else "outside_grid",
        grid_min_L_H_cal=best,
        L_H_cal=score["L_H_cal"],
        regret_bits_per_res=score["regret"],
    )


def _joint(rows):
    fit = fit_clustered_scaling_law(rows)
    return dict(fit, datasets=[r["dataset"] for r in rows])


def analyze(receipts, truth, config, *, bootstrap_draws=400, min_rungs=8):
    specs = {c["name"]: c for c in study_cells(config)}
    ladders = defaultdict(list)
    for row in receipts:
        if (row["arch"], row["objective"]) != (config["arch"], config["objective"]):
            continue
        name = row["dataset"]
        if name in specs:
            ladders[name].append(row)
    saturation, accepted = [], []
    calibration, targets = [], []
    for name, rows in sorted(ladders.items()):
        cell = specs[name]
        first = rows[0]
        counts = first["cluster_counts"]
        d = first["D"]
        options = synthetic_training(config) if "alpha" in cell else {}
        if any(
            r["cluster_counts"] != counts
            or r["D"] != d
            or any(r["config"].get(k) != value for k, value in options.items())
            or (not options and r["config"].get("model"))
            or r["config"].get("is_random_pool")
            for r in rows
        ):
            raise ValueError(f"Inconsistent ladder for {name}")
        if "M" in cell and (len(counts) != cell["M"] or set(counts) != {cell["n"]}):
            raise ValueError(f"Unexpected cluster counts for {name}")
        if ("alpha" in cell or "mmseqs" in config) and d != cell["D"]:
            raise ValueError(f"Unexpected token count for {name}")
        est = estimate_saturation_scale(rows, bootstrap_draws=bootstrap_draws, min_rungs=min_rungs)
        coords = {k: cell[k] for k in ("M", "n", "alpha", "cohort") if k in cell}
        item = dict(dataset=name, D=d, **coords, **est)
        saturation.append(item)
        if "alpha" not in cell and _eligible(rows):
            group = targets if cell["role"] in ("blind", "passive") else calibration
            group.append(dict(dataset=name, D=d, cluster_counts=counts, rungs=rows, P_sat=est["P_sat"]))
        if est["status"] == "ok" and est["se_ln_p_sat"] is not None and "M" in cell:
            accepted.append(dict(item, cluster_counts=counts))

    surfaces = compare_capacity_surfaces(calibration, targets)
    natural = [r for r in accepted if "alpha" not in r]
    # Legacy ladders provide reference slices only. Calibration uses the paired
    # natural grid and never sees losses on a blind target.
    joint = _joint([r for r in natural if r.get("cohort", 0) >= 64])
    inter = {}
    reference_depths = [] if "mmseqs" in config else [32]
    for n in [*reference_depths, *map(int, config["natural"]["breadth"])]:
        inter[n] = fit_inter_cluster_slice_power_law(
            [r for r in natural if r.get("cohort") == n and r["n"] == n]
        )
    intra = {}
    reference_widths = [] if "mmseqs" in config else [18, 64]
    for m in [*reference_widths, *map(int, config["natural"]["depth"])]:
        intra[m] = fit_intra_cluster_slice_hill(
            [r for r in natural if r["M"] == m and (m not in reference_widths or "cohort" not in r)]
        )
    measured = {r["dataset"]: r["P_sat"] for r in saturation}
    blind = [
        _blind(name, joint, ladders.get(name), measured.get(name))
        for name, cell in specs.items()
        if "M" not in cell
    ]
    synthetic = [r for r in accepted if "alpha" in r]
    fits, recovery = {}, []
    for alpha in config.get("alphas", []):
        rows = [r for r in synthetic if r["alpha"] == alpha]
        by_n = {
            int(n): fit_inter_cluster_slice_power_law([r for r in rows if r["n"] == int(n)])
            for n in config["synthetic"]["breadth"]
        }
        by_m = {
            int(m): fit_intra_cluster_slice_hill([r for r in rows if r["M"] == int(m)])
            for m in config["synthetic"]["depth"]
        }
        model = _joint(rows)
        fits[str(alpha)] = dict(inter_cluster=by_n, intra_cluster=by_m, joint=model)
        for depth, fit in [*by_n.items(), ("joint", model)]:
            recovery.append(
                dict(
                    alpha_true=alpha,
                    n=depth,
                    status=fit["status"],
                    alpha_hat=fit.get("alpha_hat"),
                    alpha_se=fit.get("alpha_se"),
                    alpha_ci95=fit.get("alpha_ci95"),
                    r2_log=fit.get("r2_log"),
                )
            )
    expected = {(c["alpha"], c["M"], c["n"]) for c in specs.values() if "alpha" in c}
    return dict(
        analytical_cells=len(expected.intersection(truth)),
        missing_analytical_cells=sorted(expected.difference(truth)),
        arch=config["arch"],
        objective=config["objective"],
        bootstrap_draws=bootstrap_draws,
        n_receipts=sum(map(len, ladders.values())),
        n_expected_datasets=len(specs),
        missing_ladders=sorted(specs.keys() - ladders.keys()),
        saturation=saturation,
        fits=dict(
            natural=dict(inter_cluster=inter, intra_cluster=intra, joint=joint, blind=blind, continuous=surfaces), synthetic=fits
        ),
        alpha_recovery=recovery,
        mdl_tracking=evaluate_synthetic_mdl_tracking(synthetic, truth),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--study", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--true-demand", type=Path, default=CONTROLS / TRUTH_NAME)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=400)
    parser.add_argument("--min-rungs", type=int, default=8)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_root:
        config["data_root"] = str(args.data_root)
    root = args.receipts or Path(config["output_root"])
    paths = [
        path
        for cell in study_cells(config)
        for path in sorted(
            ((root / ANCHORED_RUNS if "alpha" in cell else root) / cell["name"] / config["arch"] / config["objective"]).glob("r[0-9][0-9].json")
        )
    ]
    receipts = load_receipts(paths)
    for path, row in zip(paths, receipts):
        if (row["dataset"], row["arch"], row["objective"], row["rung"]) != (*path.parts[-4:-1], path.stem):
            raise ValueError(f"Receipt identity mismatch: {path}")
    truth = {}
    if any(r["dataset"].startswith("synthetic_") for r in receipts):
        truth = load_truth(args.true_demand, master_seed=config["synthetic"]["master_seed"])
    result = analyze(
        receipts, truth, config, bootstrap_draws=args.bootstrap_draws, min_rungs=args.min_rungs
    )
    for form, fit in result["fits"]["natural"]["continuous"].items():
        print(form, json.dumps(fit.get("metrics", fit["status"])))
    name = "mmseqs_natural_summary.json" if "mmseqs" in config else "p0_dense_2d_summary.json"
    write_json_with_sha256(args.output or root / name, result)


if __name__ == "__main__":
    main()
