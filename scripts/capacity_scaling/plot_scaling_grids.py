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
    _hill_share,
    _surface_rows,
    cluster_histogram,
    predict_capacity_surface,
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
PARENT = "#909ba7"
ALPHA_COLORS = (TOKEN, HILL, TEAL)

GRID_X = (3.5e4, 6.5e8)
BLIND_X = (3.5e4, 2.8e9)
BLIND_Y = (3.22, 4.38)
DECADES = (1e5, 1e6, 1e7, 1e8)
P_LABEL = r"Parameters $P$"
LOSS_LABEL = r"Calibrated loss $L_H^{\mathrm{cal}}$ (bits/res)"
STAR_LABEL = r"$P^*$ (parameters)"
RIGHT_CENSORED = {"refused_unsaturated", "refused_bootstrap_censored"}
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
    if analyzer.has_new_receipts(root, since):
        summary = analyzer.analyze(analyzer.load_receipts([root]), config=config, truth=truth)
    elif since >= 0:
        summary = study.read_sealed_json(path)
    elif name == SYNTHETIC and root.is_dir():
        summary = dict(benchmark=name, saturation=[], fits={}, n_receipts=0)
    else:
        raise FileNotFoundError(f"No summary or run receipts in {root}")
    if summary["benchmark"] != name:
        raise ValueError(f"Summary benchmark does not match {name}")
    return config, inventory, summary


def completion_badge(cell, item, staged_sizes):
    """Count calibrated base rungs and show partial seed progress when below target."""
    sizes = staged_sizes or item.get("D_by_seed") or {0: item["D"]}
    required = study.seed_count(cell, max(sizes.values()))
    by_rung = {row["rung"]: row["n_seeds"] for row in item["rungs"] if row["n_seeds"] > 0}
    base_counts = [by_rung[rung] for rung in LADDER_RUNGS if rung in by_rung]
    present_base = len(base_counts)
    full_target_base = sum(n >= required for n in base_counts)
    total_base = len(LADDER_RUNGS)
    if full_target_base == total_base:
        adapt = sum(n >= required for rung, n in by_rung.items() if rung not in LADDER_RUNGS)
        label = f"{total_base}/{total_base}" + (f" +{adapt}" if adapt else "")
        return label, True
    if present_base > 0 and full_target_base < present_base:
        lo = min(base_counts)
        hi = min(max(base_counts), required)
        progress = f"{lo}/{required}s" if lo == hi else f"{lo}–{hi}/{required}s"
        return f"{present_base}/{total_base} ({progress})", False
    return f"{full_target_base}/{total_base}", False


def compact(value):
    for unit, scale in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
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
    d = item["D"]
    if not blind and ax.get_xlim()[0] < d < ax.get_xlim()[1]:
        ax.plot([d, d], [0, 0.06], color=MUTED, lw=0.75, alpha=0.7,
                transform=ax.get_xaxis_transform(), label="parameter-token-parity")
    return plot_status(ax, item, p, envelope, blind=blind)


def panel_note(ax, label, x=0.0, *, align="left", color=MUTED, bold=False):
    ax.text(x, 1.025, label, transform=ax.transAxes, va="bottom", ha=align,
            color=color, fontsize=5.8, fontweight="bold" if bold else "normal")


def marginal_axes(ax, xlim, x_ticks, label):
    ax.set(xscale="log", yscale="log", xlim=xlim, ylim=GRID_X, xlabel=label)
    tick_labels(ax, "x", x_ticks, compact)
    tick_labels(ax, "y", DECADES, compact)
    ax.xaxis.label.set_size(6.5)
    style_axes(ax)


def plot_scales(ax, items, coordinates, color=KNEE):
    for item, x in zip(items, coordinates, strict=True):
        if item["status"] == "ok":
            p, lo, hi = (item.get(k) for k in ("P_sat", "ci_lo", "ci_hi"))
            if lo is not None:
                ax.vlines(x, lo, hi, color=color, alpha=0.65, lw=0.7)
            ax.plot(x, p, "o", color=color, ms=3, zorder=4)
        elif item["status"] == "saturated_below_grid":
            ax.plot(x, item["P_sat_upper_bound"], "v", color=color, mfc="none", ms=3)
        elif item["status"] in RIGHT_CENSORED:
            ax.plot(x, item["P_sat_lower_bound"], "^", color=color, mfc="none", ms=3)


def scale_limits(items, baseline=None):
    values = [v for item in items for key in ("ci_lo", "ci_hi", "P_sat", "P_sat_lower_bound", "P_sat_upper_bound")
              if (v := item.get(key)) is not None and v > 0]
    if baseline:
        values.append(baseline)
    return min([GRID_X[0], *(v / 1.5 for v in values)]), max([GRID_X[1], *(v * 1.3 for v in values)])


def plot_slice(ax, items, coordinates, field, fit):
    inter = field == "M"
    x = np.geomspace(coordinates[0], coordinates[-1], 200)
    xlim = (x[0] / 1.38, x[-1] * 1.38)
    marginal_axes(ax, xlim, [v for v in (1, 10, 100, 1000, 10000) if xlim[0] < v < xlim[1]],
                  r"Clusters $M$" if inter else r"Depth $n$")
    ax.set_ylim(scale_limits(items))
    plot_scales(ax, items, [item[field] for item in items])
    keys = ("P_0", "B", "alpha_hat") if inter else ("P_base", "C", "n_half", "gamma")
    if all(fit.get(key) is not None for key in keys):
        if inter:
            alpha = fit["alpha_hat"]
            y = fit["P_0"] + fit["B"] * x**alpha
            label = rf"$\hat{{\alpha}}={alpha:.2f}$"
            if fit.get("alpha_at_upper_bound"):
                label += " (linear)"
        else:
            half, gamma = fit["n_half"], fit["gamma"]
            y = fit["P_base"] + fit["C"] * _hill_share(x, half, gamma)
            half_label = f"={half:.1f}" if half <= x[-1] else r">n_{\max}"
            label = rf"$n_{{50}}{half_label},\ k={gamma:.2f}$"
        if fit["status"] == "refused_bound_pinned":
            label += " (bound)"
        ax.plot(x, y, color=TEAL, lw=1.15)
    else:
        label = STATUS_LABELS[fit["status"]]
    panel_note(ax, label)


def plot_collapse(ax, items, fit):
    ax.set_title(r"Effective-cluster collapse", loc="left", fontsize=8, fontweight="bold", pad=9)
    ax.set_ylabel(STAR_LABEL, fontsize=7)
    params = fit.get("parameters")
    # Without an identified Hill transform, show the measurements against
    # actual cluster count and label the alternative coordinate explicitly.
    points, baseline_items = [], []
    for item in items:
        if item["status"] not in RIGHT_CENSORED | {"ok", "saturated_below_grid"}:
            continue
        depths, freq = cluster_histogram(item["cluster_counts"])
        count = freq @ _hill_share(depths, params["n_half"], params["gamma"]) if params else freq.sum()
        if count >= 1:
            points.append((item, count))
        else:
            baseline_items.append(item)
    rows, counts = zip(*points) if points else ([], [])
    label = r"$M_{\mathrm{eff}}=\sum_m s(n_m)$" if params or not points else r"Clusters $M$ (unscaled)"
    xlim = (1.0, max(2500.0, max(counts) * 1.25)) if counts else (1.0, 2500.0)
    marginal_axes(ax, xlim, [v for v in (1, 10, 100, 1000, 10000) if xlim[0] <= v <= xlim[1]], label)
    ax.set_ylim(scale_limits(items, params["P_global"] if params else None))
    plot_scales(ax, rows, counts)
    if not params:
        if points:
            panel_note(ax, STATUS_LABELS[fit["status"]], 1, align="right")
        else:
            ax.text(0.5, 0.5, "No measured scales", transform=ax.transAxes, ha="center", color=MUTED)
        return
    base = params["P_global"]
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
        strip_label = r"$n{=}1$" if all(item["n"] == 1 for item in baseline_items) else r"${<}1$"
        strip.set_title(strip_label, x=1, ha="right", fontsize=5.5, color=MUTED, pad=2)
        plot_scales(strip, baseline_items, (np.arange(len(baseline_items)) + 0.5) / len(baseline_items))
        strip.axhline(base, color=MUTED, ls="--", lw=0.8, label="global-baseline")
    alpha, half, gamma = (params[key] for key in ("alpha", "n_half", "gamma"))
    x = np.geomspace(*xlim, 200)
    ax.plot(x, base + params["A_coeff"] * x**alpha, color=TEAL, lw=1.2)
    ax.axhline(base, color=MUTED, ls="--", lw=0.8, label="global-baseline")
    ax.annotate(rf"$P_0={compact(base)}$", (0.98, base), xycoords=ax.get_yaxis_transform(),
                xytext=(0, 2), textcoords="offset points", ha="right", fontsize=6, color=MUTED)
    r2 = fit.get("r2_log")
    log_fit = f"{r2:.3f}" if r2 is not None else r"\mathrm{n/a}"
    note = " (bound)" if fit["status"] == "refused_bound_pinned" else ""
    ax.text(0.035, 0.96,
            r"$P^*=P_0+\tilde{A}\,M_{\mathrm{eff}}^{\alpha}$" + note + "\n"
            + rf"$\alpha={alpha:.2f},\ n_{{50}}={half:.1f},\ k={gamma:.2f}$" + "\n"
            + rf"$R^2_{{\log}}={log_fit}$", transform=ax.transAxes, va="top", fontsize=6.4)


def heading(ax, title, detail=""):
    ax.set_axis_off()
    ax.text(0, 0.52, title, transform=ax.transAxes, fontsize=11, weight="bold", va="center")
    ax.text(1, 0.52, detail, transform=ax.transAxes, fontsize=8, ha="right", color=MUTED, va="center")


def plot_grid(fig, slot, cells, inventory, items, fits, config, title):
    """Arrange the planned cells and the canonical fixed-depth and fixed-width slices."""
    widths = sorted({c["M"] for c in cells})
    depths = sorted({c["n"] for c in cells})
    n_rows, n_cols = len(depths), len(widths)
    facet = slot.subgridspec(n_rows + 4, n_cols + 1, hspace=0.64, wspace=0.37,
                            height_ratios=[0.43, 0.27, *([1] * n_rows), 0.07, 2.25],
                            width_ratios=[1] * n_cols + [2.25])
    heading(fig.add_subplot(facet[0, :]), title)
    by_coord = {(c["M"], c["n"]): c for c in cells}
    row_first = {n: min(c["M"] for c in cells if c["n"] == n) for n in depths}
    column_last = {m: max(c["n"] for c in cells if c["M"] == m) for m in widths}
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
    ax.text(0, 0.85, r"Inter-cluster $P^*(M)$" + "\n" + r"$P_0+\tilde{A}\,[M\,s(n)]^{\alpha}$",
            transform=ax.transAxes, weight="bold", va="top", linespacing=1.25)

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
            ax.tick_params(labelleft=m == row_first[n], labelbottom=n == column_last[m])
            item = items.get(name)
            if item is not None:
                status = plot_loss(ax, item)
                badge, complete = completion_badge(cell, item, inventory.get(name))
                panel_note(ax, status)
                panel_note(ax, badge, 1, align="right", bold=complete, color=TEAL if complete else MUTED)
            else:
                ax.set_facecolor(PALE)
                label = ("Insufficient clusters" if name in inventory.get(study.UNSTAGEABLE, {})
                         else "Staged" if name in inventory else "Unstaged")
                ax.text(0.5, 0.50, label, transform=ax.transAxes, ha="center", va="center", size=6, color=MUTED)

        if n in config["grid"]["breadth_depths"]:
            slab = [item for item in items.values() if item["n"] == n and item["breadth"]]
            fit = fits.get("inter_cluster", {})
            plot_slice(fig.add_subplot(facet[i, -1]), slab, widths, "M",
                       fit.get(str(n), fit.get(n, {"status": "refused_insufficient_data"})))

    for j, m in enumerate(widths):
        if m in config["grid"]["depth_widths"]:
            slab = [item for item in items.values() if item["M"] == m and item["depth"]]
            fit = fits.get("intra_cluster", {})
            # Center the lower plot under its column while adding room for log ticks.
            ax = fig.add_subplot(facet[-1, j])
            plot_slice(ax, slab, depths, "n", fit.get(str(m), fit.get(m, {"status": "refused_insufficient_data"})))

    left = facet[2, 0].get_position(fig)
    bottom = facet[-3, 0].get_position(fig)
    right = facet[2, n_cols - 1].get_position(fig)
    header = facet[1, 0].get_position(fig)
    fig.text((left.x0 + right.x1) / 2, header.y1 + 0.002, r"Clusters $M$", ha="center", color=MUTED)
    fig.text(left.x0 - 0.035, (left.y1 + bottom.y0) / 2, LOSS_LABEL, rotation=90, ha="center", va="center")
    fig.text(left.x0 - 0.012, left.y1 + 0.006, r"$n$", ha="right", color=MUTED)
    space = facet[-2, 0].get_position(fig)
    fig.text((left.x0 + right.x1) / 2, (space.y0 + space.y1) / 2, P_LABEL, ha="center", va="center")

    ax = fig.add_subplot(facet[-1, 0])
    ax.set_axis_off()
    ax.text(0, 0.87, "Intra-cluster Hill", transform=ax.transAxes, weight="bold")
    ax.text(0, 0.68, r"$P^*(n)=P_0+\tilde{A}_M\,s(n)$", transform=ax.transAxes, fontsize=7, color=MUTED)
    ax.text(0, 0.49, r"$s(n)=\frac{(n-1)^k}{(n-1)^k+(n_{50}-1)^k}$", transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.text(0, 0.29, STAR_LABEL, transform=ax.transAxes, fontsize=7, color=MUTED)
    plot_collapse(fig.add_subplot(facet[-1, -1]), list(items.values()),
                  fits.get("joint", {"status": "refused_insufficient_data"}))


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
        Line2D([], [], color=KNEE, marker=">", ls="none", label=r"Right-censored $P^*>P_{\max}$"),
        Line2D([], [], color=INK, ls="--", label="Unresolved fit"),
        Line2D([], [], color=MUTED, marker="|", ls="none", label=r"$P=D$ tick"),
        Line2D([], [], ls="none", label=r"$\Delta h_{\mathrm{reuse}}=H_0-L_H^{\mathrm{cal}}$"),
        Line2D([], [], ls="none", label="Base rungs (seeds/target if partial)"),
    ]
    legend(ax, handles, ncol=7)


def plot_blind(fig, slot, cells, inventory, items, summary):
    cards = slot.subgridspec(2, len(cells), height_ratios=[0.35, 1], hspace=0.6, wspace=0.32)
    ax = fig.add_subplot(cards[0, :])
    heading(ax, "b   Blind extrapolation and pruning")
    legend(ax, [
        Line2D([], [], color=HILL, marker="D", ms=4, label=r"Clustered Hill $\hat P^*$"),
        Line2D([], [], color=TOKEN, ls="--", marker="s", mfc="white", ms=4, label=r"Token-only $\hat P^*$"),
        Line2D([], [], color=KNEE, marker="o", ms=4, label=r"Observed $P^*_{\mathrm{obs}}$"),
        Line2D([], [], color=PARENT, ls="-.", label="Unpruned parent"),
        Line2D([], [], color=MUTED, marker=r"$\downarrow$", ls="none", label="Predicted loss below range"),
    ], ncol=5, location="lower right")
    predictions = {(r["dataset"], r["form"]): r for r in summary["blind_predictions"]}
    surfaces = summary["fits"]["continuous"]
    for j, cell in enumerate(sorted(cells, key=lambda c: (c["multiplier"], -c.get("cap", float("inf")),
                                                          "prune_cap" in c))):
        name = cell["name"]
        item = items.get(name)
        ax = fig.add_subplot(cards[1, j])
        loss_axes(ax, BLIND_X, BLIND_Y, (1e5, 1e7, 1e9), (3.4, 3.8, 4.2))
        ax.tick_params(labelleft=j == 0)
        control = f" cap{cell['cap']}" if "cap" in cell else ""
        if "prune_cap" in cell:
            control = f" prn{cell['prune_cap']}"
        size = item["D"] if item else cell.get("budget")
        subtitle = f" · {compact(size)} res" if size else ""
        ax.set_title(f"{cell['multiplier']}x{control}{subtitle}", loc="left", fontsize=8.2, pad=15, fontweight="bold")
        if j == 0:
            ax.set_ylabel(LOSS_LABEL, fontsize=7.5)
        if item is None:
            ax.text(0.5, 0.5, "No receipts", transform=ax.transAxes, ha="center", color=MUTED)
            continue
        status = plot_loss(ax, item, blind=True)
        panel_note(ax, status)
        badge, complete = completion_badge(cell, item, inventory.get(name))
        panel_note(ax, badge, 1, align="right", bold=complete, color=TEAL if complete else MUTED)
        if "cap" in cell or "pruned_from" in cell:
            source = cell.get("pruned_from", f"blind_natural_{cell['multiplier']}x")
            if (parent := items.get(source)) and parent["rungs"]:
                _, x, y, _ = _surface_rows(parent["rungs"])
                ax.plot(np.exp(x), y, color=PARENT, ls="-.", lw=1.15, zorder=3, label="unpruned-parent")
        for form, color, ls, marker, fill in (
            ("clustered_hill", HILL, "-", "D", HILL), ("token_1d", TOKEN, "--", "s", "white"),
        ):
            if (target := predictions.get((name, form))) is None:
                continue
            scale = target["P_star_pred"]
            p = np.geomspace(min(target["P_total"][0], scale), BLIND_X[1] / 1.04, 200)
            features = dict(cluster_counts=item["cluster_counts"],
                            cluster_counts_by_seed=item["cluster_counts_by_seed"], D=item["D"])
            pred = predict_capacity_surface(surfaces[form], P_total=np.r_[p, scale], **features)
            ax.plot(p, pred["L_H_cal_hat"][:-1], ls=ls, color=color, lw=1.25, zorder=5, label=form)
            y = pred["L_H_cal_hat"][-1]
            if not BLIND_Y[0] <= y <= BLIND_Y[1]:
                below = y < BLIND_Y[0]
                edge = BLIND_Y[0] + 0.035 if below else BLIND_Y[1] - 0.035
                direction = r"$\downarrow$" if below else r"$\uparrow$"
                ax.plot(scale, edge, marker=direction, ls="none", color=color, ms=6.5, zorder=8,
                        label=f"{form}-scale-outside-loss-range")
                y = edge + 0.055 if below else edge - 0.055
            ax.plot(scale, y, marker=marker, ls="none", color=color,
                    mfc=fill, ms=3.7, mew=0.9, clip_on=False, zorder=8, label=f"{form}-predicted-scale")
    box = cards[1, :].get_position(fig)
    fig.text((box.x0 + box.x1) / 2, box.y0 - 0.019, P_LABEL, ha="center")


def truth_axis(ax, xlabel, ylabel, *, log_y=True):
    ax.set(xscale="log", yscale="log" if log_y else "linear", xlabel=xlabel, ylabel=ylabel)
    style_axes(ax, fontsize=7)
    ax.margins(x=0.05, y=0.11)


def plot_demand(fig, slot, config, summary, truth_doc, truth):
    measurements = summary["saturation"]
    empirical = analyzer.average_truth(truth, measurements)
    columns = 4 if empirical else 3
    strip = slot.subgridspec(2, columns, height_ratios=[0.3, 1], hspace=0.24, wspace=0.41)
    heading(fig.add_subplot(strip[0, :]), "d   Synthetic MDL demand")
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
    exact.text(0.05, 0.88, rf"$n_{{50}}={half}$", transform=exact.transAxes, color=KNEE, fontsize=9)
    exact.set_ylim(-0.04, 1.05)

    width_plot, depth_plot = (fig.add_subplot(strip[1, j]) for j in (1, 2))
    demand_label = r"$K_{\mathrm{cluster}}^{\mathrm{true}}$ (bits)"
    width = max(config["grid"]["depth_widths"])
    n_values = config["grid"]["breadth_depths"]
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
    legend(width_plot, [Line2D([], [], ls=ls, color=MUTED, label=rf"$n={n}$")
                        for n, ls in zip(n_values, dash_styles, strict=True)], ncol=1, location="upper left")
    depth_plot.legend(frameon=False, loc="lower right", fontsize=7.5)
    if empirical:
        ax = fig.add_subplot(strip[1, 3])
        for alpha, color in zip(config["alphas"], ALPHA_COLORS, strict=True):
            rows = [r for r in measurements if r["alpha"] == alpha and (alpha, r["M"], r["n"]) in empirical]
            plot_scales(ax, rows, [empirical[alpha, r["M"], r["n"]]["K_cluster_true_bits"] for r in rows], color)
        demand = summary.get("demand_surface") or analyzer.demand_surfaces(measurements, empirical, config["alphas"])
        measured = [r["K_cluster_true_bits"] for r in empirical.values()]
        k = np.geomspace(min(measured), max(measured), 200)
        for key, ls, label in (("free", "-", "Free capacity exponent"), ("linear", "--", "Linear capacity")):
            model = demand.get(key, {})
            fit = model.get("joint", {})
            if fit.get("status") != "ok":
                fit = model.get("collapse", {})
                label += " (profiled floors)"
            if fit.get("status") == "ok":
                p = fit["params"]
                ax.plot(k, p["P_0"] + (k / p["c"])**(1 / p["eta"]), color=INK, ls=ls, label=label)
        truth_axis(ax, demand_label, STAR_LABEL)
        if not ax.has_data():
            ax.set(xlim=(k[0] / 1.25, k[-1] * 1.25), ylim=GRID_X)
            ax.text(0.5, 0.5, "No resolved scales", transform=ax.transAxes, ha="center", color=MUTED)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=7)
        ax.set_title("Measured scales and demand surface", loc="left", fontsize=8)


def build_figure(config, inventory, summary, title, *, truth_doc=None, truth=None):
    cells = list(study.study_cells(config))
    grid = [cell for cell in cells if cell["role"] == "calibration"]
    blind = [cell for cell in cells if cell["role"] == "blind"]
    items = {item["dataset"]: item for item in summary["saturation"]}
    alphas = config.get("alphas", [])
    strip_height = 2.9 if alphas or blind else 0
    row_heights = [0.73, *([10.5] * (len(alphas) or 1))]
    if strip_height:
        row_heights.append(strip_height)
    height = sum(row_heights) + 0.75
    fig = Figure(figsize=(17, height), facecolor="white")
    layout = fig.add_gridspec(len(row_heights), 1, height_ratios=row_heights, hspace=0.10,
                             left=0.062, right=0.986, bottom=0.46 / height, top=1 - 0.24 / height)
    ax = fig.add_subplot(layout[0])
    ax.set_axis_off()
    ax.text(0, 0.83, title, transform=ax.transAxes, fontsize=19, weight="bold", va="center")
    ax.text(1, 0.80, f"{summary['n_receipts']:,} run receipts", transform=ax.transAxes,
            fontsize=9, ha="right", color=MUTED)
    loss_legend(ax)
    if alphas:
        for i, alpha in enumerate(alphas, start=1):
            group = [c for c in grid if c["alpha"] == alpha]
            ladders = {name: item for name, item in items.items() if item["alpha"] == alpha}
            plot_grid(fig, layout[i], group, inventory, ladders, summary["fits"].get(str(alpha), {}), config,
                      rf"{'abc'[i - 1]}   Planted sharing exponent $\alpha={alpha:g}$")
        plot_demand(fig, layout[-1], config, summary, truth_doc, truth)
    else:
        plot_grid(fig, layout[1], grid, inventory, {n: r for n, r in items.items() if r["role"] == "calibration"},
                  summary["fits"], config, "a   Calibration grid" if blind else "Calibration grid")
        if blind:
            plot_blind(fig, layout[-1], blind, inventory, items, summary)
    return fig


def export_figure(fig, stem, out_dir):
    """Publish each format by atomic rename after all three render successfully."""
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = [out_dir / f"{stem}.{format}" for format in ("pdf", "png", "svg")]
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
    args = parser.parse_args()
    truth_doc = study.read_sealed_json(TRUTH_PATH)
    config = study.load_config(study.CONFIGS / f"{SYNTHETIC}_study.json")
    truth = analyzer.load_truth(TRUTH_PATH, master_seed=config["seed"])
    with rc_context(STYLE):
        for name, stem, title in STUDIES:
            config, inventory, summary = load_study(name, synthetic_root=args.synthetic_root, truth=truth)
            fig = build_figure(config, inventory, summary, title, truth_doc=truth_doc, truth=truth)
            outputs = export_figure(fig, stem, args.out_dir)
            fig.clear()
            print(f"{stem} · {summary['n_receipts']:,} run receipts · {', '.join(p.suffix for p in outputs)}", flush=True)


if __name__ == "__main__":
    main()
