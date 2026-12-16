"""Audit parameter sizing on five retained natural-corpus MLM15 grids."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.infosd.closed_loop.cpreq_analysis import (
    extract_alignment_scale_point,
    extract_demand_k_preq,
    fit_broken_stick_knee,
)

CORPORA = (
    ("2M", "nat_uniform_d2p0m", 2_000_080),
    ("16M", "nat_uniform_d16p0m", 16_000_115),
    ("56M", "nat_uniform_d56p0m", 56_000_022),
    ("M1024", "nat_m1024_h1024", 15_016_281),
    ("Pruned", "nat_pruned_ncap32", 14_502_014),
)
EPSILONS = (0.005, 0.01, 0.02)
DEMAND = "K_preq"
NEXT_CHUNK = "Signed next-chunk trapezoid"
BASELINES = ("D", "K_reuse_stream_chunks", "D*(H_0 - L_D_cal)", NEXT_CHUNK)


def read_receipt(path, expected):
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"{path.name}: {exc.strerror}") from exc
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    if not isinstance(receipt, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    for field, value in expected.items():
        if receipt.get(field) != value:
            raise ValueError(f"{path.name}: expected {field}={value!r}, got {receipt.get(field)!r}")
    return receipt


def load_demand(path, residues):
    receipt = read_receipt(path, {
        "D_tokens": residues,
        "n_layers": 16,
        "objective": "mlm_15",
        "estimator": "disjoint_mask_7pass",
        "target_mode": "seq",
        "struct_mode": "none",
        "corpus_kind": "natural",
        "n_holdout_sets": 3,
    })
    try:
        chunks = receipt["chunks"]
        spans = [chunk["chunk_tokens"] for chunk in chunks]
        if any(type(span) is not int or span <= 0 for span in spans) or sum(spans) != residues:
            raise ValueError("chunk spans must be positive integers summing to D_tokens")
        # Require calibrated per-set nodes so extraction cannot fall back to stored K.
        nodes = [chunk["L_H_cal_bits_per_res_per_set"] for chunk in chunks]
        nodes.append(receipt["L_D_cal_per_set"])
        if any(len(node) != 3 or not all(map(math.isfinite, node)) for node in nodes):
            raise ValueError("each calibrated loss node must contain three finite values")
        # Keep the grid and endpoint fixed, using the prior and pre-update scores
        # at interior nodes. This is a quadrature check, not a realized code length.
        end = receipt["L_D_cal"]
        losses = [receipt["H_0"]] + [chunk["L_chunk_bits_per_res"] for chunk in chunks[1:]] + [end]
        signed = math.fsum(
            span * ((left + right) / 2 - end)
            for span, left, right in zip(spans, losses[:-1], losses[1:], strict=True)
        )
        return {
            DEMAND: positive_proxy(extract_demand_k_preq(receipt)["K_preq"], DEMAND),
            BASELINES[0]: residues,
            BASELINES[1]: positive_proxy(receipt["K_reuse_stream_chunks"], BASELINES[1]),
            BASELINES[2]: positive_proxy(residues * (receipt["H_0"] - receipt["L_D_cal"]), BASELINES[2]),
            NEXT_CHUNK: positive_proxy(signed, NEXT_CHUNK),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def load_scale(path, grid_name, residues, layers):
    receipt = read_receipt(path, {
        "experiment": "supply_demand_alignment_dynamics",
        "group_name": grid_name,
        "objective": "mlm_15",
        "struct_mode": "none",
        "weight_decay": 0.0,
        "n_holdout_sets_H": 3,
        "D": residues,
        "n_layers": layers,
    })
    try:
        for field in ("P", "total_epochs"):
            if type(receipt[field]) is not int or receipt[field] <= 0:
                raise ValueError(f"{field} must be a positive integer")
        checkpoints = receipt["checkpoints"]
        if not checkpoints:
            raise ValueError("missing checkpoints")
        previous_epoch = -1.0
        for checkpoint in checkpoints:
            for field in ("epoch", "H_0", "L_H", "L_H_cal", "delta_h_reuse_cal", "delta_cal_H", "delta_cal"):
                if not math.isfinite(checkpoint[field]):
                    raise ValueError(f"checkpoint {field} must be finite")
            epoch = checkpoint["epoch"]
            if not (previous_epoch < epoch <= receipt["total_epochs"] and epoch >= 0):
                raise ValueError("checkpoint epochs must increase within the training budget")
            previous_epoch = epoch
            lh_cal = checkpoint["L_H_cal"]
            if not math.isclose(checkpoint["delta_h_reuse_cal"], checkpoint["H_0"] - lh_cal, abs_tol=1e-9):
                raise ValueError("checkpoint delta_h_reuse_cal disagrees with H_0 - L_H_cal")
            if not math.isclose(checkpoint["delta_cal_H"], checkpoint["L_H"] - lh_cal, abs_tol=1e-9):
                raise ValueError("checkpoint delta_cal_H disagrees with L_H - L_H_cal")
        point = extract_alignment_scale_point(receipt)
        if point["best_L_H_cal"] != receipt["best_L_H_cal"]:
            raise ValueError("receipt best_L_H_cal disagrees with checkpoint minimum")
        point["last_epoch"] = checkpoints[-1]["epoch"]
        point["best_at_last"] = checkpoints[-1]["L_H_cal"] == point["best_L_H_cal"]
        return point
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def positive_proxy(value, metric):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{metric} must be finite and positive")
    return value


def load_comparison(results_dir, stem, residues):
    proxies = load_demand(results_dir / "demand" / f"{stem}_L16.json", residues)
    grid_name = f"{stem}_mlm15"
    points = []
    for path in sorted((results_dir / "grids").glob(f"{grid_name}_L*.json")):
        matched = re.fullmatch(rf"{grid_name}_L([1-9][0-9]*)", path.stem)
        if matched:
            points.append(load_scale(path, grid_name, residues, int(matched[1])))
    points.sort(key=lambda point: point["P"])
    parameters = [point["P"] for point in points]
    if len(parameters) < 6 or len(parameters) != len(set(parameters)):
        raise ValueError(f"{grid_name}: knee and sensitivity fits require at least six distinct P values")
    fit = fit_broken_stick_knee(parameters, [point["peak_delta_h_reuse_cal"] for point in points], n_bootstrap=0)
    return proxies, points, fit


def loss_tolerance_bracket(points, epsilon):
    best = min(point["best_L_H_cal"] for point in points)
    first = next(i for i, point in enumerate(points) if point["best_L_H_cal"] - best <= epsilon)
    return points[first - 1]["P"] if first else 0, points[first]["P"]


def reciprocal_bracket(amount, p_lo, p_hi):
    return amount / p_hi, amount / p_lo if p_lo else math.inf


def intersection(intervals):
    return max(lo for lo, _ in intervals), min(hi for _, hi in intervals)


def format_interval(lo, hi):
    if lo >= hi:
        return "empty"
    upper = f"{hi:.6f}" if math.isfinite(hi) else "+inf"
    return f"[{lo:.6f}, {upper})"


def round_up(points, projected):
    return next((point for point in points if point["P"] >= projected), None)


def print_audit(comparisons):
    anchor, _, anchor_fit = comparisons[0]
    print("Exploratory analysis of natural-corpus MLM15 grids and a common L16 seven-pass demand probe.")
    print("The fitted knees and the 2M-anchored extrapolation reuse observed receipts.")
    print("K_preq is the recomputed nodal-trapezoid estimate recorded as K_reuse in the demand receipts.")
    print("K_preq/P measures demand per parameter here. Parameter capacity remains unmeasured.")
    print("P values are in millions of parameters. The 95% knee interval uses profile SSE.")
    print("\n| Corpus | D (residues) | K_preq (bits) | Signed next-chunk trapezoid (bits) | P_knee | 95% profile | P_knee without smallest P | 2M-anchored P_knee |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for (label, _, residues), (proxies, _, fit) in zip(CORPORA, comparisons):
        k_bits = proxies[DEMAND]
        lo, hi = fit["P_star_profile_ci95"]
        reduced = fit["sensitivity_exclude_smallest_scale"]["P_star_excl_L1"]
        predicted = anchor_fit["P_star"] * k_bits / anchor[DEMAND]
        print(f"| {label} | {residues:,} | {k_bits:,.2f} | {proxies[NEXT_CHUNK]:,.2f} | {fit['P_star']/1e6:.6f} | "
              f"[{lo/1e6:.6f}, {hi/1e6:.6f}] | {reduced/1e6:.6f} | {predicted/1e6:.6f} |")

    print("\n| Corpus | Best L_H_cal (bits/res) | P at best | Planned epochs | Best at last checkpoint | Reached epoch budget |")
    print("|---|---:|---:|---:|---:|---:|")
    for (label, _, _), (_, points, _) in zip(CORPORA, comparisons):
        best = min(points, key=lambda point: point["best_L_H_cal"])
        budgets = ", ".join(map(str, sorted({point["total_epochs"] for point in points})))
        best_at_last = sum(point["best_at_last"] for point in points)
        completed = sum(point["last_epoch"] == point["total_epochs"] for point in points)
        print(f"| {label} | {best['best_L_H_cal']:.6f} | {best['P']/1e6:.6f} | {budgets} | "
              f"{best_at_last}/{len(points)} | {completed}/{len(points)} |")

    print("\nFor each tolerance, P_hi is the first sampled size within epsilon of its grid's best L_H_cal.")
    print("| Epsilon (bits/res) | Corpus | (P_lo, P_hi] | K_preq/P interval (bits/param) |")
    print("|---:|---|---:|---:|")
    for epsilon in EPSILONS:
        intervals = []
        for (label, _, _), (proxies, points, _) in zip(CORPORA, comparisons):
            p_lo, p_hi = loss_tolerance_bracket(points, epsilon)
            interval = reciprocal_bracket(proxies[DEMAND], p_lo, p_hi)
            intervals.append(interval)
            censoring = " (left-censored)" if p_lo == 0 else ""
            print(f"| {epsilon:g} | {label} | ({p_lo/1e6:.6f}, {p_hi/1e6:.6f}]{censoring} | "
                  f"{format_interval(*interval)} |")
        print(f"| {epsilon:g} | Three uniform corpora | | {format_interval(*intersection(intervals[:3]))} |")
        print(f"| {epsilon:g} | All five corpora | | {format_interval(*intersection(intervals))} |")


def print_backtest(comparisons):
    print("\nExploratory backtest using the measured target proxies. The 2M and 16M grids set c to the geometric")
    print("midpoint of their common proxy/P interval. Each target uses P = proxy/c rounded up to a tested size.")
    print("| Epsilon (bits/res) | Proxy | Anchor interval (proxy/param) | c (proxy/param) |")
    print("|---:|---|---:|---:|")
    predictions = []
    demand_c = None
    conditions = [(epsilon, DEMAND) for epsilon in EPSILONS] + [(0.01, metric) for metric in BASELINES]
    for epsilon, metric in conditions:
        lo, hi = intersection([
            reciprocal_bracket(proxies[metric], *loss_tolerance_bracket(points, epsilon))
            for proxies, points, _ in comparisons[:2]
        ])
        interval = format_interval(lo, hi)
        if lo >= hi or not math.isfinite(hi):
            print(f"| {epsilon:g} | {metric} | {interval} | unavailable |")
            continue
        c = math.sqrt(lo * hi)
        if metric == DEMAND and epsilon == 0.01:
            demand_c = c
        print(f"| {epsilon:g} | {metric} | {interval} | {c:.6f} |")
        for (label, _, _), (proxies, points, _) in zip(CORPORA[2:], comparisons[2:]):
            projected = proxies[metric] / c
            rounded = round_up(points, projected)
            _, observed = loss_tolerance_bracket(points, epsilon)
            if rounded is None:
                rounded_label, gap_label, result = "above grid", "", "out of range"
            else:
                rounded_label = f"{rounded['P']/1e6:.6f}"
                gap = rounded["best_L_H_cal"] - min(point["best_L_H_cal"] for point in points)
                gap_label = f"{gap:.6f}"
                result = "first pass" if rounded["P"] == observed else ("larger pass" if gap <= epsilon else "misses")
            predictions.append(
                f"| {epsilon:g} | {metric} | {label} | {projected/1e6:.6f} | {rounded_label} | "
                f"{observed/1e6:.6f} | {gap_label} | {result} |"
            )
    print("\n| Epsilon (bits/res) | Proxy | Target corpus | Projected P | Rounded P | First passing P | Rounded loss gap (bits/res) | Result |")
    print("|---:|---|---|---:|---:|---:|---:|---|")
    print("\n".join(predictions))
    if demand_c is not None:
        print_uniform_forecast(comparisons, demand_c)


def print_uniform_forecast(comparisons, c):
    """Check how the two-anchor demand forecast changes the 56M choice."""
    d_small, d_large, d_target = (residues for _, _, residues in CORPORA[:3])
    k_small, k_large, k_target = (proxies[DEMAND] for proxies, _, _ in comparisons[:3])
    beta = math.log(k_large / k_small) / math.log(d_large / d_small)
    forecast = k_small * (d_target / d_small) ** beta
    points = comparisons[2][1]
    p_lo, p_hi = loss_tolerance_bracket(points, 0.01)
    projected = forecast / c
    rounded = round_up(points, projected)
    print(f"\n56M forecast from the 2M and 16M K_preq versus actual D fit (beta={beta:.6f}).")
    print(f"Forecast K_preq is {forecast:,.2f} bits. The measured K_preq is {k_target:,.2f} bits.")
    print(f"The 0.01 bits/res first passing tier requires K_preq in ({c*p_lo:,.2f}, {c*p_hi:,.2f}] bits.")
    if rounded is None:
        print(f"Forecast P is {projected/1e6:.6f}M, above the tested grid.")
    else:
        gap = rounded["best_L_H_cal"] - min(point["best_L_H_cal"] for point in points)
        print(f"Forecast P is {projected/1e6:.6f}M and rounds up to {rounded['P']/1e6:.6f}M."
              f" The loss gap is {gap:.6f} bits/res.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results" / "cpreq_invariance",
                        help="Directory containing the demand and grids receipt directories")
    args = parser.parse_args()
    try:
        comparisons = [load_comparison(args.results_dir, stem, residues) for _, stem, residues in CORPORA]
    except ValueError as exc:
        parser.error(str(exc))
    print_audit(comparisons)
    print_backtest(comparisons)


if __name__ == "__main__":
    main()
