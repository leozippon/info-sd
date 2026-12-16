"""Estimate dataset saturation scales and test clustered predictions on blind ladders."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.scaling_law import (
    estimate_saturation_scale,
    evaluate_regret_bracket,
    fit_clustered_scaling_law,
    fit_passive_scaling_law,
    predict_blind_p_sat,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import sha256_file, write_json_with_sha256


def analyze(receipts, *, bootstrap_draws=400, min_rungs=8):
    ladders = defaultdict(list)
    random_pools = []
    for row in receipts:
        if row["config"].get("is_random_pool"):
            random_pools.append(
                {
                    k: row[k]
                    for k in (
                        "dataset",
                        "arch",
                        "objective",
                        "rung",
                        "P_total",
                        "headroom",
                        "headroom_verified",
                        "plateau",
                        "c_used",
                        "c_inf",
                    )
                }
            )
        else:
            ladders[row["dataset"], row["arch"], row["objective"]].append(row)
    groups = defaultdict(list)
    scales = []
    for (dataset, arch, objective), rows in sorted(ladders.items()):
        row = rows[0]
        role = row["config"]["role"]
        if any(
            r["cluster_counts"] != row["cluster_counts"]
            or r["D"] != row["D"]
            or r["config"]["role"] != role
            or r["config"].get("model") != row["config"].get("model")
            for r in rows
        ):
            raise ValueError(f"Inconsistent ladder for {dataset}")
        estimate = estimate_saturation_scale(rows, bootstrap_draws=bootstrap_draws, min_rungs=min_rungs)
        item = dict(dataset=dataset, arch=arch, objective=objective, role=role, D=row["D"], **estimate)
        scales.append(item)
        groups[arch, objective].append(dict(item, cluster_counts=row["cluster_counts"]))
    fits, blind = [], []
    for (arch, objective), items in groups.items():
        calibration = [r for r in items if r["role"] == "calibration" and r["se_ln_p_sat"] is not None]
        passive = [r for r in items if r["role"] == "passive" and r["se_ln_p_sat"] is not None]
        for form in ("hill", "logarithmic", "passive"):
            fit = (
                fit_passive_scaling_law(passive)
                if form == "passive"
                else fit_clustered_scaling_law(calibration, form)
            )
            fits.append(
                dict(
                    arch=arch,
                    objective=objective,
                    **fit,
                    datasets=[r["dataset"] for r in (passive if form == "passive" else calibration)],
                )
            )
            if form == "passive":
                continue
            for item in items:
                if item["role"] not in ("blind", "passive"):
                    continue
                dataset = item["dataset"]
                p = predict_blind_p_sat(fit, item["cluster_counts"])
                measured = item["P_sat"]
                rows = ladders[dataset, arch, objective]
                bracket = (
                    evaluate_regret_bracket(rows, p, L_inf=item["L_inf"])
                    if p and item["status"] == "ok"
                    else None
                )
                blind.append(
                    dict(
                        dataset=dataset,
                        arch=arch,
                        objective=objective,
                        saturation_form=form,
                        status=fit["status"],
                        P_hat=p,
                        P_sat=measured,
                        bracket=bracket,
                        log_error=math.log(p / measured) if p and measured else None,
                    )
                )
    return dict(saturation=scales, fits=fits, blind=blind, random_pools=random_pools)


def write_summaries(summary, output_dir):
    root = Path(output_dir)
    write_json_with_sha256(root / "summary.json", summary)
    for name, rows in summary.items():
        if not rows:
            continue
        path = root / f"{name}.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                        for k, v in row.items()
                    }
                )
        Path(str(path) + ".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")


def _is_companion(doc):
    """Recognize task manifests and analyzer summaries stored beside run receipts."""
    return (
        isinstance(doc, dict)
        and "config" not in doc
        and ({"wave", "tasks"} <= doc.keys() or {"saturation", "fits"} <= doc.keys())
    )


def load_receipts(sources):
    """Read explicit receipt files and every run receipt below directory sources."""
    receipts = []
    for source in sources:
        scanned = source.is_dir()
        paths = [source]
        if scanned:
            paths = sorted(
                p
                for p in source.rglob("*.json")
                if not any(part.startswith(".") for part in p.relative_to(source).parts)
            )
        for path in paths:
            valid = valid_receipt(path)
            if not valid and scanned:
                # A concurrent sync may deliver the sidecar just after the receipt.
                time.sleep(0.05)
                valid = valid_receipt(path)
            if not valid:
                raise ValueError(f"Receipt checksum mismatch: {path}")
            doc = json.loads(path.read_text())
            if not (scanned and _is_companion(doc)):
                receipts.append(doc)
    if not receipts:
        raise ValueError("No run receipts found")
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", nargs="+", type=Path, default=[Path("results/capacity_scaling")])
    parser.add_argument("--output-dir", type=Path, help="directory for summary.json and per-table CSV files")
    parser.add_argument("--output-json", "--output", dest="output_json", type=Path, help="summary JSON file")
    parser.add_argument("--bootstrap-draws", type=int, default=400)
    parser.add_argument("--min-rungs", type=int, default=8)
    args = parser.parse_args()
    output_dir, output_json = args.output_dir, args.output_json
    if output_dir and output_dir.suffix == ".json":
        if output_json:
            parser.error("--output-dir names a JSON file but --output-json is also set")
        output_dir, output_json = None, output_dir
    if not (output_dir or output_json):
        parser.error("one of --output-dir or --output-json/--output is required")

    summary = analyze(
        load_receipts(args.receipts), bootstrap_draws=args.bootstrap_draws, min_rungs=args.min_rungs
    )
    if output_dir:
        write_summaries(summary, output_dir)
    if output_json:
        write_json_with_sha256(output_json, summary)


if __name__ == "__main__":
    main()
