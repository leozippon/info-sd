#!/usr/bin/env python3
"""Render InfoSD capacity-scaling grids from canonical study and demand receipts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.capacity_scaling import analyze_capacity_scaling as analyzer
from src.infosd.capacity_scaling import study
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS
from src.infosd.capacity_scaling.data import H_0
from src.infosd.capacity_scaling.scaling_law import (
    EFFECTIVE_DEPTH_MODEL,
    _hill_share,
    _seed_histogram,
    _surface_rows,
    _valid_hill_params,
    build_empirical_global_curve,
    effective_clusters,
    effective_depth,
    evaluate_empirical_global_curve,
    is_calibration_cell,
    pruned_top_rungs,
    saturation_curve,
    singleton_acquisition,
)
from src.infosd.synthetic_pool.true_demand import domain_information_bits

RESULTS = ROOT / "results/capacity_scaling"
TRUTH_PATH = ROOT / "results/demand_measurement/synthetic_controls" / study.TRUTH
SYNTHETIC = "synthetic_benchmark"
STUDIES = (
    (SYNTHETIC, "figure-7-synthetic-scaling-grid", "Synthetic protein benchmark"),
    ("cath_pfam_benchmark", "figure-8-cath-scaling-grid", "CATH / Pfam protein benchmark"),
    ("mmseqs_natural", "figure-9-mmseqs-scaling-grid", "MMseqs2 natural protein benchmark"),
)

INK = "#172b39"
MUTED = "#526775"
RULE = "#c5d1d9"
PALE = "#f3f6f8"
TEAL = "#126b62"
GAIN = "#b1ded2"
UNCERTAINTY = "#b5c3cb"
KNEE = "#a45715"
HILL = "#8f3973"
TOKEN = "#627b9b"
CONSTANT = "#595f2e"
PARENT = "#909ba7"
SURFACE_STYLES = {
    "clustered_hill": ("Clustered Hill", HILL, "-", "D"),
    "token_1d": (r"Tokens ($\beta \leq 1$)", TOKEN, "--", "s"),
    "constant_p_star": (r"Constant $P^*$", CONSTANT, ":", "^"),
}
ALPHA_COLORS = (TOKEN, HILL, TEAL)

ANCHOR_WIDTHS = (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
ANCHOR_DEPTHS = (1, 4, 8, 16, 32, 64, 128, 256, 512)
GRID_X = (3.5e4, 6.5e8)
BLIND_X = (3.5e4, 2.8e9)
BLIND_Y = (3.22, 4.38)
DECADES = (1e5, 1e6, 1e7, 1e8)
P_LABEL = r"Parameters $P$"
LOSS_LABEL = r"Calibrated loss $L_H^{\mathrm{cal}}$ (bits/res)"
STAR_LABEL = r"$P^*$ (parameters)"
RIGHT_CENSORED = {"refused_unsaturated", "refused_bootstrap_censored", "refused_insufficient_headroom"}
NOTE_CHARACTERS = 22
NOTE_LEADING = 7.4
SCORE_DROP = 31
STATUS_LABELS = {
    "refused_bound_pinned": "Bound pinned",
    "refused_unidentified": "Unidentified",
    "refused_insufficient_data": "Insufficient estimates",
    "refused_insufficient_rungs": "Too few rungs",
    "refused_insufficient_bootstrap": "Insufficient bootstrap",
    "refused_no_signal": "No resolved gain",
    "refused_fit_failed": "Fit failed",
}
STYLE = {
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "dejavusans",
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 300,
}


def load_study(name, *, synthetic_root=None, truth=None):
    config = study.load_config(study.CONFIGS / f"{name}_study.json")
    canonical = RESULTS / name
    root = Path(synthetic_root) if name == SYNTHETIC and synthetic_root is not None else canonical
    inventory_root = root if (root / study.INDEX).is_file() else canonical
    if not (inventory_root / study.INDEX).is_file():
        raise FileNotFoundError(inventory_root / study.INDEX)
    config["data_root"] = str(inventory_root)
    inventory = study.staged_cells(config)
    path = root / "summary.json"
    since = path.stat().st_mtime_ns if path.is_file() else -1
    refresh = analyzer.has_new_receipts(root, since)
    if not refresh and path.is_file():
        summary = study.read_sealed_json(path)
        groups = ([summary["fits"].get(str(a), {}) for a in config["alphas"]]
                  if "alphas" in config else [summary["fits"]])
        track = summary.get("singleton_global_track", {})
        plateau = track.get("plateau_fit", {})
        # A summary-only export still renders without the new diagnostics.
        stale_selection = "w_shared" not in track and any(root.glob("seed_*/*_n1/*/*/*.json"))
        stale_curve = (not config.get("alphas") and track.get("cells")
                       and "empirical_global_curve" not in groups[0].get("continuous", {}).get("clustered_hill", {})
                       and build_empirical_global_curve(track) is not None
                       and any(root.glob("seed_*/*_n1/*/*/*.json")))
        refresh = (summary.get("effective_depth_model") != EFFECTIVE_DEPTH_MODEL or stale_curve
                   or study.SINGLETON_CONTROL in config and ("model" not in plateau or stale_selection)
                   or any("w_shared" not in g or "constant_p_star" not in g["continuous"]
                          or any("x_axis" not in f for f in g.get("inter_cluster", {}).values())
                          for g in groups))
    elif not refresh:
        if name == SYNTHETIC and root.is_dir():
            summary = dict(benchmark=name, saturation=[], fits={}, n_receipts=0)
        elif study.SINGLETON_CONTROL in config:
            summary = dict(benchmark=name, saturation=[], fits={"continuous": {}}, n_receipts=0,
                           blind_predictions=[], singleton_global_track={"cells": [], "plateau_fit": {}})
        else:
            raise FileNotFoundError(f"No summary or run receipts in {root}")
    if refresh:
        receipts = analyzer.load_receipts([root])
        # Reference-only exports cannot reconstruct the primary ladders in a cached summary.
        datasets = {cell["name"] for cell in study.study_cells(config)} - set(inventory.get(study.UNSTAGEABLE, {}))
        if path.is_file() and not any(
            row["objective"] == config["objective"] and row["arch"] == config["arch"] and row["dataset"] in datasets
            for row in receipts
        ):
            summary = study.read_sealed_json(path)
        else:
            summary = analyzer.analyze(receipts, config=config, truth=truth)
    if summary["benchmark"] != name:
        raise ValueError(f"Summary benchmark does not match {name}")
    return config, inventory, summary


def completion_badge(cell, item, staged_sizes):
    """Count calibrated base rungs and show partial seed progress when below target."""
    sizes = staged_sizes or item.get("D_by_seed") or {0: item["D"]}
    required = study.seed_count(cell, min(sizes.values()))
    by_rung = {row["rung"]: row["n_seeds"] for row in item["rungs"] if row["n_seeds"] > 0}
    expected = study.base_rungs(cell)
    base_counts = [by_rung[rung] for rung in expected if rung in by_rung]
    present_base = len(base_counts)
    full_target_base = sum(n >= required for n in base_counts)
    total_base = len(expected)
    if not required:
        return f"{present_base}/{total_base}", False
    saturated = full_target_base < total_base and pruned_top_rungs(dict(item, **cell), item["rungs"])
    if full_target_base == total_base or saturated:
        adapt = sum(n >= required for rung, n in by_rung.items() if rung not in LADDER_RUNGS)
        label = f"{full_target_base}/{total_base}" + ("*" if saturated else "") + (f" +{adapt}" if adapt else "")
        return label, True
    if present_base > 0 and full_target_base < present_base:
        lo = min(base_counts)
        hi = min(max(base_counts), required)
        progress = f"{lo}/{required}s" if lo == hi else f"{lo}–{hi}/{required}s"
        return f"{present_base}/{total_base} ({progress})", False
    return f"{full_target_base}/{total_base}", False


def compact(value):
    for unit, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if value >= scale:
            return f"{value / scale:.3g}{unit}"
    return f"{value:g}"


def tick_labels(ax, axis, ticks, formatter):
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(FuncFormatter(lambda value, _: formatter(value)))


def style_axes(ax, *, fontsize=6):
    for name, spine in ax.spines.items():
        spine.set_color(RULE)
        spine.set_linewidth(0.55)
        spine.set_visible(name in ("left", "bottom"))
    ax.tick_params(length=2, width=0.5, pad=2, labelsize=fontsize)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=PALE, linewidth=0.65)


def loss_axes(ax, xlim, ylim, x_ticks, y_ticks):
    ax.set(xscale="log", xlim=xlim, ylim=ylim)
    tick_labels(ax, "x", x_ticks, compact)
    tick_labels(ax, "y", y_ticks, lambda y: f"{y:g}")
    style_axes(ax)


def plot_status(ax, item, p, envelope, *, blind=False):
    """Place the accepted estimate or a censoring arrow on the measured envelope."""
    status = item["status"]

    def loss_at(scale):
        return np.interp(np.log(scale), np.log(p), envelope)

    if status == "ok":
        scale = item["P_sat"]
        loss = loss_at(scale)
        ax.axvline(scale, ls=":", color=KNEE, lw=0.8, zorder=3, label="accepted-scale")
        if item["ci_lo"] is not None:
            lo, hi = item["ci_lo"], item["ci_hi"]
            ax.hlines(loss, lo, hi, colors=KNEE, lw=1.25, zorder=5, label="scale-ci95")
            ax.plot([lo, hi], [loss, loss], "|", color=KNEE, ms=3, mew=0.75, zorder=5)
        ax.plot(scale, loss, "o", color=KNEE, ms=4 if blind else 3, zorder=6, label="observed-knee")
        return ""
    if status == "saturated_below_grid":
        bound = item["P_sat_upper_bound"]
        start, end = bound, np.sqrt(ax.get_xlim()[0] * bound)
        label, kind = f"≤{compact(round(bound, -3))}", "left-censored"
    elif status in RIGHT_CENSORED:
        bound = item["P_sat_lower_bound"]
        start, end = bound, min(bound * 1.55, np.sqrt(ax.get_xlim()[1] * bound))
        label, kind = f">{compact(bound)}", "right-censored"
    else:
        return STATUS_LABELS[status]
    annotation = ax.annotate("", xy=(end, loss_at(bound)), xytext=(start, loss_at(bound)),
                             arrowprops=dict(arrowstyle="-|>", color=KNEE, lw=0.9, mutation_scale=7,
                                             shrinkA=0, shrinkB=0), zorder=7)
    annotation.arrow_patch.set_label(kind)
    return label


def parity_tick(ax, d):
    if ax.get_xlim()[0] < d < ax.get_xlim()[1]:
        ax.plot([d, d], [0, 0.06], color=MUTED, lw=0.75, alpha=0.7,
                transform=ax.get_xaxis_transform(), label="parameter-token-parity")


def plot_loss(ax, item, *, blind=False):
    ax.axhline(H_0, ls=":", color=MUTED, lw=0.8, label="uniform-prior")
    rows = item["rungs"]
    if not rows:
        return STATUS_LABELS[item["status"]]
    _, _, envelope, sigma = _surface_rows(rows)
    # The fitted surface adds a 0.001 noise floor in quadrature. Display only SE_3.
    se = np.sqrt(np.maximum(0, sigma**2 - 0.001**2))
    p = np.array([row["P_total"] for row in rows])
    raw = np.array([row["L_H_cal"] for row in rows])
    lf = np.array([row.get("L_F_cal", np.nan) for row in rows], dtype=float)
    rebound = raw > envelope
    ax.fill_between(p, envelope, lf, where=lf > envelope, interpolate=True, color=GAIN,
                    alpha=0.8, linewidth=0, label="cluster-gain", zorder=1)
    ax.fill_between(p, envelope - se, envelope + se, color=UNCERTAINTY, alpha=0.7,
                    linewidth=0, label="se3-band", zorder=2)
    ax.plot(p, lf, color=MUTED, ls="--", lw=0.8, label="unseen-cluster-loss", zorder=3)
    ls = "--" if item["status"] in STATUS_LABELS else "-"
    ax.plot(p, envelope, color=INK, ls=ls, lw=1.15, marker=".", ms=2.6,
            label="loss-envelope", zorder=4)
    if rebound.any():
        # Join only adjacent suppressed rungs to make a dotted tail where present.
        ax.plot(p, np.where(rebound, raw, np.nan), "o:", color=MUTED, alpha=0.55, mfc="none",
                lw=0.65, ms=3, mew=0.65, label="raw-rebound", zorder=5)
    if not blind:
        parity_tick(ax, item["D"])
    return plot_status(ax, item, p, envelope, blind=blind)


def panel_note(ax, label, x=0.0, *, align="left", color=MUTED, bold=False, row=0):
    ax.annotate(label, (x, 1), xycoords="axes fraction", xytext=(0, 1.6 + NOTE_LEADING * row),
                textcoords="offset points", va="bottom", ha=align, color=color, fontsize=5.8,
                fontweight="bold" if bold else "normal")


def cell_notes(ax, status, badge, complete):
    """Write the scale status at the left and the ladder badge at the right, stacking them when both are long."""
    stacked = len(status) + len(badge) > NOTE_CHARACTERS
    panel_note(ax, status, row=int(stacked))
    panel_note(ax, badge, 1, align="right", bold=complete, color=TEAL if complete else MUTED)


def dim_cell(ax):
    """Keep inactive cells legible while de-emphasizing their curves and badges."""
    ax.set_facecolor(PALE)
    for artist in [*ax.lines, *ax.collections]:
        artist.set_alpha(0.30)
    for label in ax.texts:
        label.set_alpha(0.55)
        if arrow := getattr(label, "arrow_patch", None):
            arrow.set_alpha(0.30)


def marginal_axes(ax, xlim, x_ticks, label):
    ax.set(xscale="log", yscale="log", xlim=xlim, ylim=GRID_X, xlabel=label)
    tick_labels(ax, "x", x_ticks, compact)
    tick_labels(ax, "y", DECADES, compact)
    ax.xaxis.label.set_size(6.5)
    style_axes(ax)


def plot_scales(ax, items, coordinates, color=KNEE, *, scale_key="P_sat", by_ignition=False):
    for item, x in zip(items, coordinates, strict=True):
        if by_ignition:
            post = item["ignition_regime"] == "post_ignition"
            style = dict(color=color, mfc=color if post else "none", mew=0.85 if post else 0.5,
                         alpha=1 if post else 0.35, zorder=4 if post else 1)
            bars = dict(color=color, alpha=style["alpha"], lw=0.7 if post else 0.4, zorder=2 if post else 1)
        else:
            active = scale_key == "P_star_global" or item.get("role") == "blind" or is_calibration_cell(item)
            style = dict(color=color, zorder=4) if active else dict(color=MUTED, alpha=0.28, zorder=1)
            if item["status"] != "ok":
                style["mfc"] = "none"
            bars = dict(color=style["color"], alpha=0.65 if active else 0.28, lw=0.7)
        if item["status"] == "ok":
            p, lo, hi = (item.get(k) for k in (scale_key, "ci_lo", "ci_hi"))
            if lo is not None:
                ax.vlines(x, lo, hi, **bars)
            ax.plot(x, p, "o", ms=3, **style)
        elif item["status"] == "saturated_below_grid":
            ax.plot(x, item["P_sat_upper_bound"], "v", ms=3, **style)
        elif item["status"] in RIGHT_CENSORED:
            ax.plot(x, item["P_sat_lower_bound"], "^", ms=3, **style)


def scale_limits(items, baseline=None):
    keys = ("ci_lo", "ci_hi", "P_sat", "P_star_global", "P_sat_lower_bound", "P_sat_upper_bound")
    values = [v for item in items for key in keys
              if (v := item.get(key)) is not None and v > 0]
    if baseline:
        values.append(baseline)
    return min([GRID_X[0], *(v / 1.5 for v in values)]), max([GRID_X[1], *(v * 1.3 for v in values)])


def _collapse_hill_params(surfaces):
    surface = (surfaces or {}).get("clustered_hill", {})
    fit = surface.get("collapse", {})
    status = fit.get("status", surface.get("status", "refused_insufficient_data"))
    params = fit.get("params") if status in ("ok", "refused_bound_pinned") else None
    return params, status


def plot_slice(ax, items, coordinates, field, fit, *, width=None, hill_params=None):
    inter = field == "M"
    hill = _valid_hill_params(hill_params if hill_params is not None else fit.get("hill_params"))
    below_count = 0
    if inter and hill is not None:
        plotted_items, points = [], []
        for item in items:
            count = effective_clusters(item, **hill)
            if count >= 1.0:
                plotted_items.append(item)
                points.append(count)
            else:
                below_count += 1
        max_x = max([max(coordinates, default=1.0), *points])
        xlim = (0.85, max(2600.0, max_x * 1.27) if max_x >= 1000 else max(10.0, max_x * 1.38))
        if len(points) >= 2 and min(points) < max(points):
            x_curve = np.geomspace(min(points), max(points), 200)
        else:
            x_curve = np.geomspace(1.0, xlim[1] / 1.27, 200)
        xlabel = r"Effective clusters $M_{\mathrm{eff}}$"
    else:
        plotted_items = items
        points = [item[field] for item in items]
        if not inter and (hill or fit.get("alpha", 1.0) != 1):
            if width is None:
                width = items[0]["M"]
            pooling = hill or {"alpha": fit["alpha"]}
            coordinates = effective_depth(coordinates, width, **pooling)
            points = effective_depth(points, width, **pooling)
        x_curve = np.geomspace(coordinates[0], coordinates[-1], 200)
        xlim = (x_curve[0] / 1.38, x_curve[-1] * 1.38)
        xlabel = r"Clusters $M$" if inter else r"Effective depth $n_{\mathrm{eff}}$"
    marginal_axes(ax, xlim, [v for v in (1, 10, 100, 1000, 10000, 100000, 1000000) if xlim[0] < v < xlim[1]],
                  xlabel)
    ax.set_ylim(scale_limits(plotted_items or items))
    plot_scales(ax, plotted_items, points)
    keys = ("P_0", "B", "alpha_hat") if inter else ("P_base", "C", "n_half", "gamma")
    compatible_fit = not (inter and hill is not None and fit.get("x_axis") == "M")
    if compatible_fit and all(fit.get(key) is not None for key in keys):
        if inter:
            alpha = fit["alpha_hat"]
            if fit.get("global_baseline_mode") == "empirical_curve":
                # Each measured width has its own capped global contribution.
                axis = np.asarray(fit[fit["x_axis"]])
                order = np.argsort(axis)
                x_curve, y = axis[order], np.asarray(fit["predictions"])[order]
            else:
                y = fit["P_0"] + fit["B"] * x_curve**alpha
            label = rf"$\hat{{\alpha}}={alpha:.2f}$"
            if fit.get("alpha_at_upper_bound"):
                label += " (linear)"
        else:
            half, gamma = fit["n_half"], fit["gamma"]
            y = fit["P_base"] + fit["C"] * _hill_share(x_curve, half, gamma)
            half_label = f"={half:.1f}" if half <= x_curve[-1] else r">n_{\mathrm{eff,max}}"
            label = rf"$n_{{50}}{half_label},\ k={gamma:.2f}$"
        if fit["status"] == "refused_bound_pinned":
            label += " (bound)"
        ax.plot(x_curve, y, color=TEAL, lw=1.15)
    elif inter and hill is not None and not plotted_items and below_count:
        label = r"$M_{\mathrm{eff}}<1$"
    else:
        label = STATUS_LABELS[fit["status"]]
    panel_note(ax, label)
    if inter and hill is not None and below_count and plotted_items:
        panel_note(ax, rf"{below_count} at $M_{{\mathrm{{eff}}}}<1$", 1, align="right")


COLLAPSE_X = (1.0, 2500.0)
SCALE_LAW = (r"$P^*=(K_{\mathrm{global}}+A\,M_{\mathrm{eff}}^{\alpha})/c"
             r"\approx(A/c)\,M_{\mathrm{eff}}^{\alpha}$")


def r2_label(value):
    return f"{value:.3f}" if value is not None else r"\mathrm{n/a}"


def score_table(ax, surfaces, *, blind=False):
    ax.set_axis_off()
    columns = (
        (0.25, r"$|\ln r|$", "mean_abs_P_star_log_error", ".3f"),
        (0.42, "Censor agreement", "censored_consistent_fraction", ".0%"),
        (0.60, r"$R^2_{\mathrm{shape}}$", "mean_shape_r2", ".3f"),
        (0.75, r"Pooled $R^2_{\mathrm{norm}}$", "blind_r2_norm", ".3f"),
        (0.92, "Regret (bits/res)", "mean_regret_bits_per_res", ".4f"),
    ) if blind else (
        (0.59, r"$R^2_{\log}$", "r2_log_p_star", ".3f"),
        (0.88, r"$R^2_{\mathrm{norm}}$", "r2_norm", ".3f"),
    )
    positions = [0, *(x for x, _, _, _ in columns)]
    headers = ["Blind means" if blind else "Calibration", *(title for _, title, _, _ in columns)]
    rows = [(headers, INK)]
    for form, (name, color, _, _) in SURFACE_STYLES.items():
        scores = surfaces.get(form, {}).get("metrics" if blind else "collapse", {})
        values = [format(scores[key], fmt) if scores.get(key) is not None else "n/a" for _, _, key, fmt in columns]
        rows.append(([name, *values], color))
    for i, (row, color) in enumerate(rows):
        for x, text in zip(positions, row, strict=True):
            ax.text(x, 0.89 - 0.25 * i, text, transform=ax.transAxes, ha="center" if x else "left",
                    va="center", color=color, fontsize=7.6 if blind else 6.7, weight="bold" if i == 0 else "normal")


def plot_collapse(ax, items, surfaces, note=None):
    """Place every resolved or censored cell on the calibrated effective-cluster axis.

    The transform and the line come from the canonical whole-curve collapse. Cells keep their own
    measured scales whatever the slice or surface fits report. The fitted law is written on ``note``
    when the caller has a free axis beside the panel, and inside the panel otherwise.
    """
    ax.set_title(r"Effective-cluster collapse", loc="left", fontsize=8, fontweight="bold", pad=9)
    ax.set_ylabel(STAR_LABEL, fontsize=7)
    surface = surfaces.get("clustered_hill", {})
    fit = surface.get("collapse", {})
    params, status = _collapse_hill_params(surfaces)
    if note is not None:
        note.set_axis_off()
        score_table(note.inset_axes([0, 0, 1, 0.48]), surfaces)
    # Without a calibrated Hill transform, show the measurements against
    # actual cluster count and label the alternative coordinate explicitly.
    points, baseline_items = [], []
    for item in items:
        if item["status"] not in RIGHT_CENSORED | {"ok", "saturated_below_grid"}:
            continue
        if params:
            count = effective_clusters(item, params["alpha"], params["n_50"], params["k"])
        else:
            _, freq = _seed_histogram(item)
            count = float(freq.sum())
        if count >= 1:
            points.append((item, count))
        else:
            baseline_items.append(item)
    rows, counts = zip(*points) if points else ([], [])
    label = r"$M_{\mathrm{eff}}=\sum_m s_0(n_{\mathrm{eff},m})$" if params or not points else r"Clusters $M$ (unscaled)"
    marginal_axes(ax, COLLAPSE_X, (1, 10, 100, 1000), label)
    curve = surface.get("empirical_global_curve") if params else None
    base = params.get("K_global_over_c") if params else None
    if curve is not None:
        # At fixed M_eff several raw widths can coexist. Show each prediction at its own M.
        widths = [_seed_histogram(item)[1].sum() if item.get("cluster_counts") is not None or item.get("cluster_counts_by_seed")
                  else item["M"] for item in (*rows, *baseline_items)]
        levels = evaluate_empirical_global_curve(curve, widths)
        base = min(levels, default=None)
    ax.set_ylim(scale_limits(items, base))
    plot_scales(ax, rows, counts)
    if not params:
        if points:
            panel_note(ax, STATUS_LABELS[status], 1, align="right")
        else:
            ax.text(0.5, 0.5, "No measured scales", transform=ax.transAxes, ha="center", color=MUTED)
        return
    if baseline_items:
        strip_fraction, gap_fraction = 0.10, 0.01
        shift = strip_fraction + gap_fraction
        main_fraction = 1 - shift
        box = ax.get_position()
        ax.set_position([box.x0 + shift * box.width, box.y0, main_fraction * box.width, box.height])
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_ylabel("")
        strip = ax.inset_axes([-shift / main_fraction, 0, strip_fraction / main_fraction, 1], sharey=ax)
        strip.set(xlim=(0, 1), xticks=[], facecolor=PALE)
        strip.set_ylabel(STAR_LABEL, fontsize=7)
        style_axes(strip)
        # The wider singleton label needs clearance from the main axis's first tick.
        singleton = all(item["n"] == 1 for item in baseline_items)
        strip.set_xlabel(r"$n{=}1$" if singleton else r"${<}1$", x=0.8 if singleton else 0.5,
                         ha="right" if singleton else "center", fontsize=5.5, color=MUTED, labelpad=4)
        positions = (np.arange(len(baseline_items)) + 0.5) / len(baseline_items)
        plot_scales(strip, baseline_items, positions)
        if curve is None:
            strip.axhline(base, color=MUTED, ls="--", lw=0.8, label="global-baseline")
        else:
            strip.plot(positions, levels[len(rows):], "_", color=MUTED, label="global-baseline")
    at_bound = set(fit.get("at_bound", ()))
    if curve is None:
        x = np.geomspace(*COLLAPSE_X, 200)
        law = base + params["A_over_c"] * x ** params["alpha"]
        ax.plot(x, law, color=TEAL, lw=1.2, label="scale-law")
        ax.axhline(base, color=MUTED, ls="--", lw=0.8, label="global-baseline")
        mark = r"^{\dagger}" if "K_global_over_c" in at_bound else ""
        ax.annotate(rf"$K_{{\mathrm{{global}}}}/c={compact(base)}{mark}$", (0.98, base),
                    xycoords=ax.get_yaxis_transform(), xytext=(0, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=6, color=MUTED)
        equation = SCALE_LAW
    else:
        x = np.asarray(counts)
        law = levels[:len(rows)] + params["A_over_c"] * x ** params["alpha"]
        ax.plot(x, law, "+", color=TEAL, ms=4, label="scale-law")
        ax.plot(x, levels[:len(rows)], "_", color=MUTED, ms=4, label="global-baseline")
        equation = r"$P^*=P^*_{\mathrm{global}}(M)+(A/c)\,M_{\mathrm{eff}}^{\alpha}$"
        equation += "\nEmpirical baseline (−), prediction (+)"

    def value(key, digits):
        return rf"{params[key]:.{digits}f}" + (r"^{\dagger}" if key in at_bound else "")

    lines = [equation + ("" if status == "ok" else f" ({STATUS_LABELS[status].lower()})"),
             rf"$A/c={compact(params['A_over_c'])},\ \alpha={value('alpha', 2)},\ w={value('w', 2)}$",
             rf"$n_{{50}}={value('n_50', 1)},\ k={value('k', 2)}$"]
    if at_bound:
        lines.append(r"$^{\dagger}$ at bound")
    if note is None:
        ax.text(0.035, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=6.2, linespacing=1.3)
    else:
        note.text(0, 1, "\n".join(lines), transform=note.transAxes, va="top", fontsize=6.8, color=MUTED,
                  linespacing=1.25)


def heading(ax, title, detail=""):
    ax.set_axis_off()
    ax.text(0, 0.52, title, transform=ax.transAxes, fontsize=11, weight="bold", va="center")
    ax.text(1, 0.52, detail, transform=ax.transAxes, fontsize=8, ha="right", color=MUTED, va="center")


def matrix_coordinates(cells, full_matrix):
    """Keep retained depth-only measurements out of the rectangular matrix."""
    cells = [c for c in cells if not c.get("shallow_wide") and "dial_role" not in c]
    widths = sorted({c["M"] for c in cells if c["breadth"]})
    depths = sorted({c["n"] for c in cells if c["breadth"]})
    if not full_matrix:
        widths = [m for m in widths if m in ANCHOR_WIDTHS] or widths
        depths = [n for n in depths if n in ANCHOR_DEPTHS] or depths
    return widths, depths


def plot_grid(fig, slot, cells, inventory, items, fits, config, title, *, full_matrix=False):
    """Restrict only the mini-curves to anchors. All measurements still inform the slices and collapse."""
    all_widths = sorted({c["M"] for c in cells})
    all_depths = sorted({c["n"] for c in cells})
    widths, depths = matrix_coordinates(cells, full_matrix)
    n_rows, n_cols = len(depths), len(widths)
    facet = slot.subgridspec(n_rows + 4, n_cols + 1, hspace=0.77, wspace=0.37,
                            height_ratios=[0.43, 0.27, *([1] * n_rows), 0.07, 2.70],
                            width_ratios=[1] * n_cols + [2.25])
    heading(fig.add_subplot(facet[0, :]), title)
    by_coord = {(c["M"], c["n"]): c for c in cells}
    plotted_rungs = [rung for item in items.values() for rung in item["rungs"]]
    low = min([2.95] + [r["L_H_cal"] - r["SE_3"] - 0.05 for r in plotted_rungs])
    high = max([4.48] + [r["L_H_cal"] + r["SE_3"] + 0.04 for r in plotted_rungs]
               + [r["L_F_cal"] + 0.04 for r in plotted_rungs if r.get("L_F_cal") is not None])

    for j, m in enumerate(widths):
        ax = fig.add_subplot(facet[1, j])
        ax.set_axis_off()
        ax.text(0.5, 0.5, f"{m:,}", transform=ax.transAxes, ha="center", va="center", weight="bold")

    ax = fig.add_subplot(facet[1, -1])
    ax.set_axis_off()
    ax.text(0, 0.5, r"Inter-cluster $P^*(M_{\mathrm{eff}})$" + "\n" + r"$(K_{\mathrm{global}}+A\,M_{\mathrm{eff}}^{\alpha})/c$",
            transform=ax.transAxes, weight="bold", va="center", linespacing=1.25)

    collapse_params, _ = _collapse_hill_params(fits.get("continuous"))
    for i, n in enumerate(depths, start=2):
        box = facet[i, 0].get_position(fig)
        fig.text(box.x0 - 0.013, (box.y0 + box.y1) / 2, f"{n:,}", ha="right", va="center", fontsize=7, weight="bold")
        for j, m in enumerate(widths):
            if (m, n) not in by_coord:
                continue
            cell = by_coord[m, n]
            name = cell["name"]
            ax = fig.add_subplot(facet[i, j])
            loss_axes(ax, GRID_X, (low, high), DECADES, (2.5, 3, 3.5, 4))
            ax.tick_params(labelleft=m == widths[0], labelbottom=n == depths[-1])
            item = items.get(name)
            if item is not None:
                below_floor = not is_calibration_cell(item)
                status = plot_loss(ax, item)
                badge, complete = completion_badge(cell, item, inventory.get(name))
                if below_floor and not status:
                    status = "D < 1M"
                cell_notes(ax, status, badge, complete)
            else:
                below_floor = study.seed_token_bound(cell, inventory) < study.MIN_CALIBRATION_TOKENS
                ax.set_facecolor(PALE)
                label = ("Insufficient clusters" if name in inventory.get(study.UNSTAGEABLE, {})
                         else "D < 1M" if below_floor
                         else "Staged" if name in inventory else "Unstaged")
                ax.text(0.5, 0.50, label, transform=ax.transAxes, ha="center", va="center", size=6, color=MUTED)

            if below_floor or name in inventory.get(study.UNSTAGEABLE, {}) or (
                item and item["status"] in ("saturated_below_grid", "refused_no_signal")
            ):
                dim_cell(ax)

        if n in config["grid"]["breadth_depths"]:
            slab = [item for item in items.values() if item["n"] == n and item["breadth"]]
            fit = fits.get("inter_cluster", {})
            ax = fig.add_subplot(facet[i, -1])
            plot_slice(
                ax,
                slab,
                all_widths,
                "M",
                fit.get(str(n), fit.get(n, {"status": "refused_insufficient_data"})),
                hill_params=collapse_params,
            )
            if n != depths[-1]:
                ax.set_xlabel("")

    # Small custom grids still need room for the equation and calibration table.
    bottom_row = facet if n_cols >= 9 else facet[-1, :-1].subgridspec(1, 9)
    for j, m in enumerate(widths):
        if m in config["grid"]["depth_widths"]:
            slab = [item for item in items.values() if item["M"] == m and item["depth"]]
            fit = fits.get("intra_cluster", {})
            # Center the lower plot under its column while adding room for log ticks.
            column = j if n_cols >= 9 else 6 + config["grid"]["depth_widths"].index(m)
            ax = fig.add_subplot(bottom_row[-1, column])
            depth_range = [n for n in all_depths if (m, n) in by_coord and by_coord[m, n]["depth"]]
            plot_slice(ax, slab, depth_range, "n", fit.get(str(m), fit.get(m, {"status": "refused_insufficient_data"})),
                       width=m, hill_params=collapse_params)

    left = facet[2, 0].get_position(fig)
    bottom = facet[-3, 0].get_position(fig)
    right = facet[2, n_cols - 1].get_position(fig)
    header = facet[1, 0].get_position(fig)
    fig.text((left.x0 + right.x1) / 2, header.y1 + 0.002, r"Clusters $M$", ha="center", color=MUTED)
    fig.text(left.x0 - 0.035, (left.y1 + bottom.y0) / 2, LOSS_LABEL, rotation=90, ha="center", va="center")
    fig.text(left.x0 - 0.012, left.y1 + 0.006, r"$n$", ha="right", color=MUTED)
    space = facet[-2, 0].get_position(fig)
    fig.text((left.x0 + right.x1) / 2, (space.y0 + space.y1) / 2, P_LABEL, ha="center", va="center")

    ax = fig.add_subplot(bottom_row[-1, 0:2])
    ax.set_axis_off()
    ax.text(0, 0.91, r"Intra-cluster Hill   $M>1,\ n_m>1$", transform=ax.transAxes, weight="bold")
    ax.text(0, 0.67, r"$s_0(n)=\frac{(n-1)^k}{(n-1)^k+(n_{50}-1)^k}$",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.text(0, 0.46, r"$\tilde r(n)=(n_{50}-1)\,s_0(n)^{1/k}$",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.text(0, 0.23, r"$n_{\mathrm{eff},m}=n_m+\frac{M^{1-\alpha}-1}{M-1}\sum_{j\neq m}\tilde r(n_j)$",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.text(0, 0.01, STAR_LABEL, transform=ax.transAxes, fontsize=7, color=MUTED)
    summary = bottom_row[-1, 3:8] if n_cols == 15 else bottom_row[-1, 2:5]
    plot_collapse(fig.add_subplot(facet[-1, -1]), list(items.values()),
                  fits.get("continuous", {}), fig.add_subplot(summary))


def legend(ax, handles, *, ncol, location="lower left"):
    ax.legend(handles=handles, ncols=ncol, fontsize=7.5, frameon=False, loc=location,
              borderaxespad=0, handlelength=2.5, columnspacing=1.55, labelspacing=0.65)


def loss_legend(ax):
    handles = [
        Line2D([], [], color=MUTED, ls=":", label=r"$H_0=\log_2(20)=4.322$"),
        Line2D([], [], color=MUTED, ls="--", label=r"$L_F^{\mathrm{cal}}$"),
        Line2D([], [], color=INK, label=r"Envelope $\hat L_H^{\mathrm{cal}}$"),
        Patch(facecolor=UNCERTAINTY, label=r"$\mathrm{SE}_3$ band"),
        Patch(facecolor=GAIN, label=r"$\Delta h_{\mathrm{cluster}}=L_F^{\mathrm{cal}}-L_H^{\mathrm{cal}}$"),
        Line2D([], [], color=MUTED, marker="o", mfc="none", ls=":", label="Raw rebound"),
        Line2D([], [], color=KNEE, marker="o", label=r"$P^*$ and 95% CI"),
        Line2D([], [], color=KNEE, marker="<", ls="none", label=r"Left-censored $P^*$"),
        Line2D([], [], color=KNEE, marker=">", ls="none", label=r"Right-censored $P^*$"),
        Line2D([], [], color=INK, ls="--", label="Unresolved fit"),
        Line2D([], [], color=MUTED, marker="|", ls="none", label=r"$P=D$ tick"),
        Line2D([], [], ls="none", label=r"$\Delta h_{\mathrm{reuse}}=H_0-L_H^{\mathrm{cal}}$"),
        Line2D([], [], ls="none", label="Base rungs (* saturated, s seeds)"),
        Line2D([], [], color=MUTED, marker="o", ls="none", alpha=0.28, label="D < 1M"),
    ]
    legend(ax, handles, ncol=7)


def blind_scores(target):
    """Show both scales, giving a bound or an unresolved status when no log-error is defined."""
    predicted = target["P_star_pred"]
    if target["P_star_emp"] is not None:
        empirical = rf"$P^*_{{\mathrm{{emp}}}}={compact(target['P_star_emp'])}$"
        error = (rf"$\ln r={target['P_star_log_error']:+.2f},\ "
                 rf"\log_{{10}} r={target['P_star_log10_error']:+.2f}$")
    elif target["P_star_emp_lower_bound"] is not None:
        empirical = rf"$P^*_{{\mathrm{{emp}}}}>{compact(target['P_star_emp_lower_bound'])}$"
        error = "Right-censored"
    elif target["P_star_emp_upper_bound"] is not None:
        empirical = rf"$P^*_{{\mathrm{{emp}}}}\leq {compact(target['P_star_emp_upper_bound'])}$"
        error = "Left-censored"
    else:
        empirical = r"$P^*_{\mathrm{emp}}$ unresolved"
        error = "Log-error unavailable"
    lines = [rf"$\hat P^*={compact(predicted)}$, {empirical}", error,
             rf"$R^2_{{\mathrm{{shape}}}}={r2_label(target['shape_r2'])}$, RMSE ${r2_label(target['shape_rmse'])}$"]
    regret = target["regret_bits_per_res"]
    if regret is None:
        edge = r">P_{\max}" if predicted > target["P_total"][-1] else r"<P_{\min}"
        lines.append(rf"Regret n/a, $\hat P^*{edge}$")
    else:
        bound = r"\geq " if target["regret_status"] == "unresolved_plateau" else "="
        lines.append(rf"Regret ${bound}{regret:.4f}$")
    return "\n".join(lines)


def plot_blind(fig, slot, cells, inventory, items, summary):
    passive, controls, sequences = [], [], []
    for cell in cells:
        if cell.get("mode") == "sequence_random":
            sequences.append(cell)
        elif "cap" in cell or "prune_cap" in cell:
            controls.append(cell)
        else:
            passive.append(cell)
    passive.sort(key=lambda c: c["multiplier"])
    controls.sort(key=lambda c: (c["multiplier"], c.get("cap", c.get("prune_cap"))))
    sequences.sort(key=lambda c: c["budget"])
    rows = [row for row in (passive, controls + sequences) if row]
    cards = slot.subgridspec(1 + len(rows), 1, height_ratios=[1.1] + [3] * len(rows), hspace=0.07)
    header = cards[0].subgridspec(1, 2, width_ratios=[0.96, 1.04], wspace=0.05)
    ax = fig.add_subplot(header[0])
    ax.set_axis_off()
    ax.text(0, 1, "b   Blind extrapolation, pruning and sequence sampling",
            transform=ax.transAxes, fontsize=11, weight="bold", va="top")
    ax.text(0, 0.65, r"Calibration fixes $\hat P^*$ and $w$. Each ladder supplies $L_0$ and $L_\infty$."
            r"   $r=\hat P^*/P^*_{\mathrm{emp}}$", transform=ax.transAxes, fontsize=7.5, color=MUTED)
    legend(ax, [
        *(Line2D([], [], color=color, ls=ls, marker=marker, ms=4, label=name)
          for name, color, ls, marker in SURFACE_STYLES.values()),
        Line2D([], [], color=KNEE, marker="o", ms=4, label=r"Empirical $P^*_{\mathrm{emp}}$"),
        Line2D([], [], color=PARENT, ls="-.", label="Unpruned parent"),
        Line2D([], [], ls="none", label="Hill scores · normalized RMSE"),
    ], ncol=3)
    score_table(fig.add_subplot(header[1]), summary["fits"]["continuous"], blind=True)
    predictions = {(r["dataset"], r["form"]): r for r in summary["blind_predictions"]}
    for i, row in enumerate(rows, 1):
        strip = cards[i].subgridspec(3, len(row), height_ratios=[0.43, 1.41, 1.16], hspace=0, wspace=0.29)
        plot_blind_row(fig, strip, row, inventory, items, predictions)


def plot_blind_row(fig, strip, cells, inventory, items, predictions):
    for j, cell in enumerate(cells):
        name = cell["name"]
        item = items.get(name)
        ax = fig.add_subplot(strip[1, j])
        loss_axes(ax, BLIND_X, BLIND_Y, (1e5, 1e7, 1e9), (3.4, 3.8, 4.2))
        ax.tick_params(labelleft=j == 0)
        if cell.get("mode") == "sequence_random":
            title = f"seq {compact(cell['budget'])}"
        else:
            title = f"{cell['multiplier']}×"
            if "cap" in cell:
                title += f" cap {cell['cap']}"
            if "prune_cap" in cell:
                title += f" pruned {cell['prune_cap']}"
            size = item["D"] if item else cell.get("budget")
            if size:
                title += f" · {compact(size)} res"
        ax.set_title(title, loc="left", fontsize=8.2, pad=19, fontweight="bold")
        if j == 0:
            ax.set_ylabel(LOSS_LABEL, fontsize=7.5)
        ax.set_xlabel(P_LABEL, fontsize=7.5)
        if item is None:
            ax.text(0.5, 0.5, "No receipts", transform=ax.transAxes, ha="center", color=MUTED)
            continue
        status = plot_loss(ax, item, blind=True)
        badge, complete = completion_badge(cell, item, inventory.get(name))
        cell_notes(ax, status, badge, complete)
        if "cap" in cell or "pruned_from" in cell:
            source = cell.get("pruned_from", f"blind_natural_{cell['multiplier']}x")
            if (parent := items.get(source)) and parent["rungs"]:
                _, x, y, _ = _surface_rows(parent["rungs"])
                ax.plot(np.exp(x), y, color=PARENT, ls="-.", lw=1.15, zorder=3, label="unpruned-parent")
        for form, (_, color, ls, marker) in SURFACE_STYLES.items():
            if (target := predictions.get((name, form))) is None:
                continue
            # The calibrated (P*, w) fix the shape. Only the two loss levels come from this ladder.
            curve = {key: target[key] for key in ("w", "P_min", "L_0", "L_inf")}
            scale = target["P_star_pred"]
            p = np.geomspace(target["P_min"], BLIND_X[1] / 1.04, 200)
            ax.plot(p, saturation_curve(p, P_star=scale, **curve), ls=ls, color=color, lw=1.25, zorder=5, label=form)
            if scale <= p[-1]:
                ax.plot(scale, saturation_curve(scale, P_star=scale, **curve), marker=marker, ls="none", color=color,
                        mfc=color if form == "clustered_hill" else "white", ms=3.7, mew=0.9, zorder=8,
                        label=f"{form}-predicted-scale")
            if form == "clustered_hill":
                ax.annotate(blind_scores(target), (0, 0), xycoords="axes fraction", xytext=(0, -SCORE_DROP),
                            textcoords="offset points", va="top", fontsize=6.2, color=HILL, linespacing=1.35,
                            label="blind-scores")


def singleton_width(m):
    return f"{int(m) // 1000}k" if m >= 4096 else f"{m:,.0f}"


def plot_singleton_scales(fig, slot, track):
    """Compare all singleton scales, including calibration widths below the 2D token floor."""
    strip = slot.subgridspec(2, 1, height_ratios=[1, 0.30], hspace=0.40)
    ax = fig.add_subplot(strip[0], label="singleton-scales")
    marginal_axes(ax, (6, 750000), [8 * 4**i for i in range(9)], r"Clusters $M$")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: singleton_width(value)))
    ax.set_ylabel(r"$P^*_{\mathrm{global}}$ (parameters)", fontsize=8)
    ax.axvline(2048, color=PARENT, lw=0.9, ls=":", label="grid-limit")
    rows = track["cells"]
    fit = track["plateau_fit"]
    plateau = fit.get("P_star_global_inf")
    ax.set_ylim(scale_limits([*rows, fit], plateau))
    acquisition = all(fit.get(key) is not None for key in ("P_0", "M_sat", "gamma", "P_star_global_inf"))
    contours = track.get("iso_loss_contours", [])
    for level in contours:
        points = level["points"]
        if sum(not r["censored"] for r in points) >= 2:
            ax.plot([r["M"] for r in points], [np.nan if r["censored"] else r["P"] for r in points],
                    color=TOKEN, alpha=0.35, lw=0.75, zorder=1, label="iso-loss")
    if acquisition:
        widths = [r["M"] for r in rows if fit["scope"] == "all" or r["role"] == study.SINGLETON_CONTROL]
        m = np.geomspace(min(widths), max(widths), 200)
        curve = singleton_acquisition(m, fit["P_0"], plateau, fit["M_sat"], fit["gamma"])
        ax.plot(m, curve, color=HILL, lw=1.3, label="singleton-acquisition")
    if plateau is not None:
        if fit.get("ci_lo") is not None:
            ax.axhspan(fit["ci_lo"], fit["ci_hi"], color=GAIN, alpha=0.45, label="plateau-ci95")
        ax.axhline(plateau, ls="--", color=TEAL, lw=1.1, label="global-plateau")
    for role, color in (("calibration", TOKEN), (study.SINGLETON_CONTROL, KNEE)):
        group = [r for r in rows if r["role"] == role]
        plot_scales(ax, group, [r["M"] for r in group], color, scale_key="P_star_global")
    if not rows:
        ax.text(0.75, 0.5, "No singleton measurements", transform=ax.transAxes, ha="center", color=MUTED)
    handles = [
        Line2D([], [], color=TOKEN, marker="o", ls="", ms=4, label=r"Grid $n=1$"),
        Line2D([], [], color=KNEE, marker="o", ls="", ms=4, label=r"Large $M$"),
        Line2D([], [], color=MUTED, marker="v", mfc="none", ls="", ms=4, label="Upper bound"),
        Line2D([], [], color=MUTED, marker="^", mfc="none", ls="", ms=4, label="Lower bound"),
    ]
    if acquisition:
        handles.append(Line2D([], [], color=HILL, label="Acquisition"))
    if plateau is not None:
        handles.append(Line2D([], [], color=TEAL, ls="--", label="Plateau"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncols=len(handles),
              fontsize=7, borderaxespad=0, handlelength=1.5, columnspacing=1.0)

    note = fig.add_subplot(strip[1])
    note.set_axis_off()
    if plateau is None:
        line = r"$O(1)$ plateau unresolved"
    else:
        scope = r"large $M$" if fit["scope"] == "large_M" else r"all $n=1$"
        line = rf"$P^*_{{\mathrm{{global}},\infty}}={compact(plateau)}$"
        if fit.get("ci_lo") is not None:
            line += f"   (95% CI {compact(fit['ci_lo'])}–{compact(fit['ci_hi'])})"
        line += f"   ·   {fit['n_cells']} cells, {scope}"
        model = (rf"Hill acquisition   $M_{{\mathrm{{sat}}}}={compact(fit['M_sat'])},\ \gamma={fit['gamma']:.2f}$"
                 if acquisition else "Flat plateau")
        goodness = "n/a" if fit.get("chi2_dof") is None else f"{fit['chi2_dof']:.2f}"
        model += r"   ·   $\chi^2/\mathrm{dof}$ " + goodness
        note.text(0, 0.42, model, transform=note.transAxes, fontsize=7.8, color=MUTED)
    note.text(0, 0.79, line, transform=note.transAxes, fontsize=8.5, color=TEAL)
    tail_fit = track.get("plateau_fits", {}).get("tail_131k", {})
    trend = tail_fit if tail_fit.get("alpha_global") is not None else fit
    slope = trend.get("alpha_global")
    line = r"$\alpha_{\mathrm{global}}$ unresolved" if slope is None else rf"$\alpha_{{\mathrm{{global}}}}={slope:+.3f}$"
    if trend.get("alpha_global_se") is not None:
        line += f" (SE {trend['alpha_global_se']:.3f})"
    if trend is tail_fit:
        line += rf" at $M\geq {singleton_width(trend['M_min'])}$"
    tails = [r["delta_tail_L_F_cal"] for r in rows
             if r["role"] == study.SINGLETON_CONTROL and r.get("delta_tail_L_F_cal") is not None]
    tail = f"{np.median(tails):.4f} bits/res" if tails else "n/a"
    line += r"   ·   Large-$M$ median $\Delta_{\mathrm{tail}} L_F^{\mathrm{cal}}$ " + tail
    note.text(0, 0.05, line, transform=note.transAxes, fontsize=7.8, color=MUTED)


def plot_singletons(fig, slot, cells, inventory, items, track):
    """Show measured F loss, its rebound and the global capacity scales."""
    cells = sorted(cells, key=lambda c: c["M"])
    panel = slot.subgridspec(2, 1, height_ratios=[0.4, 3.5], hspace=0.34)
    widths = f"{singleton_width(cells[0]['M'])}–{singleton_width(cells[-1]['M'])}"
    header = fig.add_subplot(panel[0])
    detail = r"$P^*_{\mathrm{global}}(M)$    ·    256× beyond $M=2{,}048$"
    if track.get("w_shared") is not None:
        detail = rf"$L_F^{{\mathrm{{cal}}}}$ selection   ·   shared $w={track['w_shared']:.3f}$"
        if track.get("iso_loss_contours"):
            detail += "   ·   pale lines show equal loss"
    heading(header, r"c   Pure-singleton global control    $n=1$   ·   $K_{\mathrm{cluster}}=0$"
            rf"   ·   $M=$ {widths}", detail)
    header.legend(handles=[
        Line2D([], [], color=TEAL, marker=".", label=r"Measured $L_F^{\mathrm{cal}}$"),
        Patch(facecolor=UNCERTAINTY, label=r"$\mathrm{SE}_{3,F}$ band"),
        Line2D([], [], color=KNEE, marker="o", ms=4, label=r"$P^*_{\mathrm{global}}$ and 95% CI"),
        Line2D([], [], color=MUTED, marker="|", ls="", label=r"$P=D$ tick"),
    ], loc="upper left", bbox_to_anchor=(0, 0), frameon=False, ncols=4, fontsize=7.5, borderaxespad=0)
    split = panel[1].subgridspec(1, 2, width_ratios=[0.62, 0.38], wspace=0.14)
    cards = split[0].subgridspec(2, 4, hspace=0.77, wspace=0.23)
    curves = {}
    low, high = 3.8, 4.37
    for cell in cells:
        name = cell["name"]
        rows = [r for r in items.get(name, {}).get("rungs", []) if r.get("L_F_cal") is not None]
        if rows:
            p = np.array([r["P_total"] for r in rows])
            y = np.array([r["L_F_cal"] for r in rows])
            se = np.array([r.get("SE_3_F", r.get("L_F_cal_se")) for r in rows], float)
            curves[name] = p, y, se
            low = min(low, np.min(y - np.nan_to_num(se)) - 0.03)
            high = max(high, np.max(y + np.nan_to_num(se)) + 0.03)
    for i, cell in enumerate(cells):
        name = cell["name"]
        ax = fig.add_subplot(cards[i], label="singleton-ladder")
        loss_axes(ax, GRID_X, (low, high), DECADES, np.arange(np.ceil(5 * low), 5 * high, 1) / 5)
        ax.tick_params(labelleft=i % 4 == 0)
        if i % 4 == 0:
            ax.set_ylabel(r"$L_F^{\mathrm{cal}}$ (bits/res)", fontsize=7.5)
        if i >= 4:
            ax.set_xlabel(P_LABEL, fontsize=7.5)
        title = f"M = {singleton_width(cell['M'])}"
        ax.set_title(title, loc="left", fontsize=8.2, pad=19, fontweight="bold")
        ax.axhline(H_0, ls=":", color=MUTED, lw=0.8, label="uniform-prior")
        item = items.get(name)
        if item is None:
            ax.set_facecolor(PALE)
            label = ("Insufficient clusters" if name in inventory.get(study.UNSTAGEABLE, {})
                     else "Staged" if name in inventory else "Unstaged")
            ax.text(0.5, 0.5, label, transform=ax.transAxes, ha="center", va="center", color=MUTED)
            if sizes := inventory.get(name):
                parity_tick(ax, np.mean(list(sizes.values())))
            continue
        parity_tick(ax, item["D"])
        if name in curves:
            p, y, se = curves[name]
            ax.fill_between(p, y - se, y + se, color=UNCERTAINTY, alpha=0.7, linewidth=0, label="se3-f-band")
            ax.plot(p, y, color=TEAL, lw=1.15, marker=".", ms=2.6, label="unseen-cluster-loss")
            status = plot_status(ax, item, p, y)
        else:
            status = STATUS_LABELS[item["status"]]
        cell_notes(ax, status, *completion_badge(cell, item, inventory.get(name)))
    plot_singleton_scales(fig, split[1], track)


def truth_axis(ax, xlabel, ylabel, *, log_y=True):
    ax.set(xscale="log", yscale="log" if log_y else "linear", xlabel=xlabel, ylabel=ylabel)
    style_axes(ax, fontsize=7)
    ax.margins(x=0.05, y=0.11)


def plot_demand(fig, slot, config, summary, truth_doc, truth):
    measurements = summary["saturation"]
    empirical = analyzer.average_truth(truth, measurements)
    columns = 4 if empirical else 3
    strip = slot.subgridspec(2, columns, height_ratios=[0.3, 1], hspace=0.24, wspace=0.41)
    header = fig.add_subplot(strip[0, :])
    heading(header, "d   Synthetic MDL demand")
    gate = truth_doc["gate_one"]
    half = gate["n_50"]
    exact = fig.add_subplot(strip[1, 0])
    depth = np.unique(np.r_[np.geomspace(1, 2048, 110).round().astype(int), half])
    pool = study.synthetic_pool_config(config, 1.0)
    saturation = domain_information_bits(pool, depth) / gate["domain_prior_bits"]
    truth_axis(exact, r"Samples per cluster $n$", r"Exact saturation $s(n)$", log_y=False)
    exact.plot(depth, saturation, color=TEAL, lw=1.65)
    exact.axhline(0.5, color=RULE, ls=":", lw=0.9)
    exact.axvline(half, color=RULE, ls=":", lw=0.9)
    exact.plot(half, saturation[depth == half][0], "o", color=KNEE, ms=4)
    exact.set_title(rf"Single table ($\alpha=1$), $n_{{50}}={half}$", loc="left", fontsize=8)
    exact.text(0.98, 0.07, r"For $\alpha<1$, each shared table pools" + "\n" + r"$M^{1-\alpha}n$ samples.",
               transform=exact.transAxes, ha="right", color=MUTED, fontsize=7)
    exact.set_ylim(-0.04, 1.05)

    width_plot, depth_plot = (fig.add_subplot(strip[1, j]) for j in (1, 2))
    demand_label = r"$K_{\mathrm{cluster}}^{\mathrm{true}}$ (bits)"
    width = max(config["grid"]["depth_widths"])
    n_values = [n for n in config["grid"]["breadth_depths"] if n in (32, 128, 512)]
    dash_styles = ("-", "--", ":")
    for alpha, color in zip(config["alphas"], ALPHA_COLORS, strict=True):
        table = gate["K_cluster_bits"][str(alpha)]
        m_keys = sorted(table, key=lambda m: int(m[1:]))
        for n, ls in zip(n_values, dash_styles, strict=True):
            width_plot.plot([int(m[1:]) for m in m_keys], [table[m][f"n{n}"] for m in m_keys],
                            color=color, ls=ls, lw=1.3)
        depths = table[f"M{width}"]
        n_keys = sorted(depths, key=lambda n: int(n[1:]))
        depth_plot.plot([int(n[1:]) for n in n_keys], [depths[n] for n in n_keys], color=color,
                        lw=1.5, label=rf"$\alpha={alpha:g}$")
    truth_axis(width_plot, r"Clusters $M$", demand_label)
    truth_axis(depth_plot, r"Samples per cluster $n$", demand_label)
    depth_plot.set_title(rf"Fixed width $M={width}$", loc="left", fontsize=8)
    # Keep the keys above the plots so neither the data nor the fitted curves can cross them.
    key_style = dict(frameon=False, loc="center", fontsize=7.5, ncols=3, bbox_transform=header.transAxes)
    width_key = [Line2D([], [], ls=ls, color=MUTED, label=rf"$n={n}$")
                 for n, ls in zip(n_values, dash_styles, strict=True)]
    width_plot.legend(handles=width_key, bbox_to_anchor=(0.34 if empirical else 0.5, 0.52), **key_style)
    depth_plot.legend(bbox_to_anchor=(0.57 if empirical else 0.85, 0.52), **key_style)
    if empirical:
        plot_demand_surface(fig.add_subplot(strip[1, 3]), header, config, summary, empirical, demand_label)


def plot_demand_surface(ax, header, config, summary, empirical, demand_label):
    rows = [r for r in summary["saturation"] if (r["alpha"], r["M"], r["n"]) in empirical]
    demand = summary.get("demand_surface") or {}
    if any("ignition_regime" not in r for r in rows):
        # Older summaries pooled both regimes. Reclassify copies and discard the pooled curves.
        rows = [r.copy() for r in rows]
        analyzer.annotate_synthetic_cells(rows, empirical, summary.get("fits", {}))
        demand = {}
    if demand.get("free", {}).get("ignition_regime") != "post_ignition":
        demand = analyzer.demand_surfaces(rows, empirical, config["alphas"]) or {}

    def cluster_bits(row):
        return empirical[row["alpha"], row["M"], row["n"]]["K_cluster_true_bits"]

    for alpha, color in zip(config["alphas"], ALPHA_COLORS, strict=True):
        cohort = [r for r in rows if r["alpha"] == alpha]
        plot_scales(ax, cohort, map(cluster_bits, cohort), color, by_ignition=True)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=4, color=INK, label="Post-ignition"),
        Line2D([], [], ls="none", marker="o", ms=4, color=INK, mfc="none", alpha=0.35, label="Sub-ignition"),
    ]
    measured = [cluster_bits(r) for r in rows if r["ignition_regime"] == "post_ignition"]
    for key, ls in (("free", "-"), ("linear", "--")):
        fit = demand.get(key, {}).get("collapse", {})
        if fit.get("status") != "ok":
            continue
        k = np.geomspace(min(measured), max(measured), 200)
        p = fit["params"]
        label = rf"Free $\eta={p['eta']:.2f}$" if key == "free" else r"Linear $\eta=1$"
        if "C_ref_bits" in p:
            predicted = p["P_0"] + p["P_ref"] * (k / p["C_ref_bits"]) ** (1 / p["eta"])
        else:
            predicted = p["K_global_over_c"] + (k / p["c"]) ** (1 / p["eta"])
        curve, = ax.plot(k, predicted, color=INK, ls=ls, label=label)
        handles.append(curve)
    truth_axis(ax, demand_label, STAR_LABEL)
    if not ax.has_data():
        values = list(map(cluster_bits, rows))
        ax.set(xlim=(min(values) / 1.25, max(values) * 1.25), ylim=GRID_X)
        ax.text(0.5, 0.5, "No resolved scales", transform=ax.transAxes, ha="center", color=MUTED)
    else:
        ax.legend(handles=handles, ncols=len(handles), loc="center right", bbox_to_anchor=(1, 0.52),
                  bbox_transform=header.transAxes, borderaxespad=0, frameon=False, fontsize=7.5)
    ax.set_title("Measured scales and demand surface", loc="left", fontsize=8)


def build_figure(config, inventory, summary, title, *, truth_doc=None, truth=None, full_matrix=False):
    cells = list(study.study_cells(config))
    grid = [cell for cell in cells if cell["role"] == "calibration"]
    blind = [cell for cell in cells if cell["role"] == "blind"]
    singletons = [cell for cell in cells if cell["role"] == study.SINGLETON_CONTROL and "dial_role" not in cell]
    items = {item["dataset"]: item for item in summary["saturation"]}
    alphas = config.get("alphas", [])
    widths, depths = matrix_coordinates(grid, full_matrix)
    width = 17 + 1.5 * max(0, len(widths) - len(ANCHOR_WIDTHS))
    grid_height = 3.0 + len(depths)
    row_heights = [0.86, *([grid_height] * (len(alphas) or 1))]
    if alphas:
        row_heights.append(2.9)
    if blind:
        row_heights.append(7.4)
    if singletons:
        row_heights.append(4.8)
    footer = 0.46
    height = sum(row_heights) + 0.29 + footer
    fig = Figure(figsize=(width, height), facecolor="white")
    layout = fig.add_gridspec(len(row_heights), 1, height_ratios=row_heights, hspace=0.08,
                             left=0.062, right=0.986, bottom=footer / height, top=1 - 0.24 / height)
    ax = fig.add_subplot(layout[0])
    ax.set_axis_off()
    ax.text(0, 0.9, title, transform=ax.transAxes, fontsize=19, weight="bold", va="center")
    ax.text(1, 0.80, f"{summary['n_receipts']:,} run receipts", transform=ax.transAxes,
            fontsize=9, ha="right", color=MUTED)
    loss_legend(ax)
    if alphas:
        for i, alpha in enumerate(alphas, start=1):
            group = [c for c in grid if c["alpha"] == alpha]
            ladders = {name: item for name, item in items.items() if item["alpha"] == alpha}
            plot_grid(fig, layout[i], group, inventory, ladders, summary["fits"].get(str(alpha), {}), config,
                      rf"{'abc'[i - 1]}   Planted sharing exponent $\alpha={alpha:g}$", full_matrix=full_matrix)
        plot_demand(fig, layout[-1], config, summary, truth_doc, truth)
    else:
        plot_grid(fig, layout[1], grid, inventory, {n: r for n, r in items.items() if r["role"] == "calibration"},
                  summary["fits"], config, "a   Calibration grid" if blind else "Calibration grid",
                  full_matrix=full_matrix)
        if blind:
            plot_blind(fig, layout[2], blind, inventory, items, summary)
        if singletons:
            plot_singletons(fig, layout[-1], singletons, inventory, items, summary["singleton_global_track"])
    return fig


def export_figure(fig, stem, out_dir, *, full_matrix=False):
    """Publish by atomic rename after all requested formats render successfully."""
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = ("pdf", "png") if full_matrix else ("pdf", "png", "svg")
    outputs = [out_dir / f"{stem}.{format}" for format in formats]
    with rc_context(STYLE), TemporaryDirectory(prefix=f".{stem}-", dir=out_dir) as staging:
        for output in outputs:
            pending = Path(staging) / output.name
            fig.savefig(pending, dpi=300)
            if not pending.is_file() or not pending.stat().st_size:
                raise OSError(f"Missing or empty figure export {output.name}")
        for output in outputs:
            (Path(staging) / output.name).replace(output)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "figures")
    parser.add_argument("--synthetic-root", type=Path, help="override the synthetic receipt directory")
    parser.add_argument("--full-matrix", action="store_true", help="render the 15×15 diagnostic grids as PDF and PNG")
    args = parser.parse_args()
    truth_doc = study.read_sealed_json(TRUTH_PATH)
    config = study.load_config(study.CONFIGS / f"{SYNTHETIC}_study.json")
    truth = analyzer.load_truth(TRUTH_PATH, master_seed=config["seed"])
    with rc_context(STYLE):
        for name, stem, title in STUDIES:
            if args.full_matrix:
                if name in study.FROZEN_STUDIES:
                    continue
                stem = stem.replace("figure-", "diagnostic-").replace("-scaling-grid", "-15x15-scaling-grid")
            config, inventory, summary = load_study(name, synthetic_root=args.synthetic_root, truth=truth)
            fig = build_figure(config, inventory, summary, title, truth_doc=truth_doc, truth=truth,
                               full_matrix=args.full_matrix)
            outputs = export_figure(fig, stem, args.out_dir, full_matrix=args.full_matrix)
            del fig
            print(f"{stem} · {summary['n_receipts']:,} run receipts · {', '.join(p.suffix for p in outputs)}", flush=True)


if __name__ == "__main__":
    main()
