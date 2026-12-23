"""Analyze sealed singleton AR receipts. Keep unresolved knees and missing rulers explicit."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.build_scaling_manifest import receipt_path
from src.infosd.capacity_scaling.backbones import backbone_parameter_count, ladder_config
from src.infosd.capacity_scaling.cross_domain_global import (
    analyze_cross_domain_singleton_ladder, compute_prior_conditioning_subtraction,
    fit_differential_bit_ruler, log2_factorial,
)
from src.infosd.capacity_scaling.scaling_law import estimate_saturation_scale
from src.infosd.capacity_scaling.study import CROSS_DOMAIN_CONFIG, load_config, read_sealed_json, study_cells
from src.infosd.core.io import write_json_with_sha256


def _receipts(config, root, cell):
    for rung in config["rungs"]:
        expected = backbone_parameter_count(ladder_config(
            config["arch"], rung, "ar", vocab_size=cell["vocab_size"], prior_vocab_size=cell["prior_vocab_size"]))
        for i in config["seed_indices"]:
            path = receipt_path(root, config, cell["name"], i, rung)
            if not path.is_file():
                continue
            row = read_sealed_json(path)
            task = row["config"]
            if (row["dataset"] != cell["name"] or row["rung"] != rung or row["seed_idx"] != i
                    or row["seed"] != config["seed"] + i or row["P_total"] != expected
                    or row["objective"] != "ar" or row["arch"] != config["arch"]
                    or task["benchmark"] != config["benchmark"] or task["selection_tier"] != "F"
                    or task["vocab_size"] != cell["vocab_size"] or task["prior_vocab_size"] != cell["prior_vocab_size"]
                    or row["cluster_counts"] != {"1": cell["M"]} or row["D"] != cell["M"] * cell["seq_len"]):
                raise ValueError(f"Receipt does not match study cell {cell['name']}/{rung}")
            yield row


def _comparisons(tracks, vocab_size):
    by_m = {key: {c["M"]: c for c in value["cells"]} for key, value in tracks.items()}
    results = []
    for m, base in by_m.get("baseline", {}).items():
        matched = {k: cells[m] for k, cells in by_m.items() if m in cells}
        row = dict(M=m)
        if all(k in matched and "K_global_bits" in matched[k] for k in ("baseline", "prior", "shuffled")):
            row["prior"] = compute_prior_conditioning_subtraction(
                *(matched[k]["K_global_bits"] for k in ("baseline", "prior", "shuffled")))
        for name in ("global_permutation", "cluster_permutation", "codon_permutation"):
            if name not in matched:
                continue
            other = matched[name]
            comparison = {}
            if name != "codon_permutation":
                comparison["relocated_bits_per_cluster"] = 0.0 if name == "global_permutation" else log2_factorial(vocab_size)
            if base["P_star_global"] is not None and other["P_star_global"] is not None:
                comparison["delta_P_star"] = other["P_star_global"] - base["P_star_global"]
            if "K_global_bits" in base and "K_global_bits" in other:
                comparison["delta_K_global"] = other["K_global_bits"] - base["K_global_bits"]
            row[name] = comparison
        if "F_open" in matched and "F_core" in matched:
            opened, core = matched["F_open"], matched["F_core"]
            row["entity"] = dict(P_star_open=opened["P_star_global"], P_star_core=core["P_star_global"])
            if "K_global_bits" in opened and "K_global_bits" in core:
                row["entity"]["K_open_minus_core_bits"] = opened["K_global_bits"] - core["K_global_bits"]
        results.append(row)
    return results


def analyze(config, receipts=None, *, bootstrap_draws=0):
    root = Path(receipts or config["output_root"])
    groups = defaultdict(lambda: defaultdict(list))
    dials = defaultdict(list)
    n_receipts = 0
    for cell in study_cells(config):
        rows = list(_receipts(config, root, cell))
        if not rows:
            continue
        n_receipts += len(rows)
        v = cell["vocab_size"]
        domain = cell["domain"]
        if domain == "bit_dial":
            fit = estimate_saturation_scale(rows, loss_key="L_F_cal", vocab_size=v, bootstrap_draws=bootstrap_draws)
            dials[v].append(dict(B_bits=cell["B_bits"], P_star=fit["P_sat"], se_ln_p_sat=fit["se_ln_p_sat"],
                                 status=fit["status"], P_lower_bound=fit["P_sat_lower_bound"]))
            continue
        groups[domain][cell["control"]].append(dict(cell, D=rows[0]["D"], rungs=rows))
        for key in cell["extra_holdout_F"]:
            track = []
            for row in rows:
                if row["calibration_status"] != "ok":
                    continue
                metrics = row["extra_holdout_F"][key]
                track.append(dict(P_total=row["P_total"], D=row["D"], seed=row["seed"], **metrics))
            groups[domain][key].append(dict(cell, D=rows[0]["D"], rungs=track))
    if not groups and not dials:
        raise ValueError("No cross-domain receipts found")
    rulers, results = {}, {}
    for v in (config.get("bit_dial") or {}).get("vocab_sizes", []):
        resolved = [r for r in dials[v] if r["status"] == "ok"]
        if len(resolved) < 2:
            rulers[v] = dict(status="refused_insufficient_data")
        else:
            try:
                rulers[v] = dict(status="ok", **fit_differential_bit_ruler(resolved))
            except ValueError as exc:
                rulers[v] = dict(status="refused_invalid_ruler", reason=str(exc))
    for domain, cohorts in groups.items():
        v = config["domains"][domain]["vocab_size"]
        ruler = rulers[v] if rulers.get(v, {}).get("status") == "ok" else None
        tracks = {name: analyze_cross_domain_singleton_ladder(items, ruler=ruler, bootstrap_draws=bootstrap_draws)
                  for name, items in cohorts.items()}
        results[domain] = dict(tracks=tracks, comparisons=_comparisons(tracks, v))
    return dict(benchmark=config["benchmark"], n_receipts=n_receipts, rulers=rulers, dials=dict(dials), domains=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=CROSS_DOMAIN_CONFIG)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(load_config(args.study), args.receipts, bootstrap_draws=args.bootstrap_draws)
    write_json_with_sha256(args.output, report)


if __name__ == "__main__":
    main()
