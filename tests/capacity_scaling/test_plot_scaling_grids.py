"""CPU smoke checks for receipt-driven figure rendering."""

import os

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
import numpy as np
import pytest

from scripts.capacity_scaling import plot_scaling_grids as plot
from src.infosd.capacity_scaling import study
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS
from src.infosd.core.io import write_json_with_sha256


def test_canonical_loading_and_receipt_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr(plot, "RESULTS", tmp_path)
    config = study.load_config()
    cell = next(study.study_cells(config))
    name = cell["name"]
    pool = study.synthetic_pool_config(config, cell["alpha"])
    d = cell["M"] * cell["n"] * pool.seq_len
    inventory = {name: {"0": d}}
    canonical = tmp_path / plot.SYNTHETIC
    write_json_with_sha256(canonical / study.INDEX, inventory)
    assert plot.load_study(plot.SYNTHETIC)[2]["n_receipts"] == 0

    root = tmp_path / "pilot"
    receipt = root / "seed_0" / name / f"{LADDER_RUNGS[0]}.json"
    write_json_with_sha256(receipt, dict(
        dataset=name, arch=config["arch"], objective=config["objective"],
        seed_idx=0, D=d, cluster_counts={str(cell["n"]): cell["M"]}, rung=LADDER_RUNGS[0],
        config={"role": "calibration"}, P_total=56256, L_H_cal=4.08, L_F_cal=4.17, SE_3=0.003,
    ))
    _, staged, refreshed = plot.load_study(plot.SYNTHETIC, synthetic_root=root)
    assert staged == inventory
    assert refreshed["n_receipts"] == 1
    assert refreshed["saturation"][0]["status"] == "refused_insufficient_rungs"
    assert not (root / "summary.json").exists()

    path = root / "summary.json"
    write_json_with_sha256(path, dict(refreshed, n_receipts=0))
    write_json_with_sha256(root / "manifests" / "pilot.json", dict(wave="gate2_pilot", tasks=[]))
    stamp = path.stat().st_mtime_ns
    os.utime(receipt, ns=(stamp - 1, stamp - 1))
    assert plot.load_study(plot.SYNTHETIC, synthetic_root=root)[2]["n_receipts"] == 0
    os.utime(receipt, ns=(stamp + 1, stamp + 1))
    assert plot.load_study(plot.SYNTHETIC, synthetic_root=root)[2]["n_receipts"] == 1
    assert study.read_sealed_json(path)["n_receipts"] == 0
    old = {key: {k: v for k, v in group.items() if k != "w_shared"} for key, group in refreshed["fits"].items()}
    write_json_with_sha256(path, dict(refreshed, n_receipts=0, fits=old))
    os.utime(receipt, ns=(stamp - 1, stamp - 1))
    updated = plot.load_study(plot.SYNTHETIC, synthetic_root=root)[2]
    assert updated["n_receipts"] == 1 and all("w_shared" in g for g in updated["fits"].values())
    # A summary written before the constant baseline cannot supply normalized scores.
    for group in refreshed["fits"].values():
        del group["continuous"]["constant_p_star"]
    write_json_with_sha256(path, dict(refreshed, n_receipts=0))
    os.utime(receipt, ns=(stamp - 1, stamp - 1))
    updated = plot.load_study(plot.SYNTHETIC, synthetic_root=root)[2]
    assert all("constant_p_star" in g["continuous"] for g in updated["fits"].values())
    assert study.read_sealed_json(path)["n_receipts"] == 0


def test_completion_uses_the_base_spine_and_study_seed_policy():
    wide = dict(name="mmseqs_natural_M256_n512", M=256, role="calibration")
    blind = dict(name="blind_natural_16x", multiplier=16, role="blind")
    sizes = {"0": 64000000}
    for cell in (wide, blind):
        rungs = [dict(rung=rung, n_seeds=3) for rung in LADDER_RUNGS]
        rungs += [dict(rung="d192_l6_ff576", n_seeds=3), dict(rung="d192_l7_ff576", n_seeds=3)]
        assert plot.completion_badge(cell, dict(rungs=rungs), sizes) == ("16/16 +2", True)
        assert plot.completion_badge(cell, dict(rungs=rungs[1:]), sizes) == ("15/16", False)
    right_edge = dict(wide, name="mmseqs_natural_M512_n512", M=512)
    assert plot.completion_badge(right_edge, dict(rungs=rungs), {"0": 500000}) == ("16/16", False)
    partial_one = [dict(rung=rung, n_seeds=1) for rung in LADDER_RUNGS[:14]]
    assert plot.completion_badge(right_edge, dict(rungs=partial_one), sizes) == ("14/16 (1/3s)", False)
    mixed = [dict(rung=rung, n_seeds=1 if i < 6 else 2) for i, rung in enumerate(LADDER_RUNGS)]
    assert plot.completion_badge(right_edge, dict(rungs=mixed), sizes) == ("16/16 (1–2/3s)", False)
    assert plot.completion_badge(right_edge, dict(rungs=[]), sizes) == ("0/16", False)


def test_canonical_status_and_gain_artists():
    fig = Figure()
    base = dict(
        D=310000,
        rungs=[dict(P_total=p, L_H_cal=y, L_F_cal=4.1, SE_3=0.003)
               for p, y in ((56256, 4.2), (1e6, 3.9), (4e8, 4.0))],
        P_sat=1e6, ci_lo=0.9e6, ci_hi=1.1e6, P_sat_lower_bound=4e8, P_sat_upper_bound=56256,
    )
    statuses = {
        "ok": "",
        "saturated_below_grid": "≤56k",
        "refused_unsaturated": ">400M",
        "refused_bootstrap_censored": ">400M",
        "refused_bound_pinned": "Bound pinned",
        "refused_unidentified": "Unidentified",
    }
    for status, label in statuses.items():
        ax = fig.add_subplot()
        plot.loss_axes(ax, plot.GRID_X, (3.0, 4.48), plot.DECADES, (3.0, 4.0))
        assert plot.plot_loss(ax, dict(base, status=status)) == label
        lines = {line.get_label(): line for line in ax.lines}
        assert ("observed-knee" in lines) == (status == "ok")
        assert lines["loss-envelope"].get_linestyle() == ("--" if "pinned" in status or "unidentified" in status else "-")
        assert lines["loss-envelope"].get_ydata()[-1] == 3.9
        assert lines["raw-rebound"].get_ydata()[-1] == 4.0
        collections = {collection.get_label(): collection for collection in ax.collections}
        assert ("scale-ci95" in collections) == (status == "ok")
        assert np.min(collections["cluster-gain"].get_paths()[0].vertices[:, 1]) == 3.9
        arrows = {annotation.arrow_patch.get_label() for annotation in ax.texts}
        assert ("left-censored" in arrows) == (status == "saturated_below_grid")
        assert ("right-censored" in arrows) == (status in plot.RIGHT_CENSORED)
        fig.clear()


def test_boundary_fits_preserve_measurements_and_positive_log_axis():
    items = [
        dict(status="ok", M=16, n=1, cluster_counts={"1": 16}, P_sat=1e5, ci_lo=8e4, ci_hi=2e5),
        dict(status="ok", M=8, n=2, cluster_counts={"2": 8}, P_sat=2e5, ci_lo=1e5, ci_hi=3e5),
        dict(status="ok", M=32, n=8, cluster_counts={"8": 32}, P_sat=1e6, ci_lo=9e5, ci_hi=2e6),
        dict(status="saturated_below_grid", M=8, n=8, cluster_counts={"8": 8}, P_sat_upper_bound=56256),
        dict(status="refused_unsaturated", M=2048, n=512, cluster_counts={"512": 2048}, P_sat_lower_bound=4e8),
    ]
    params = dict(K_global_over_c=1e5, A_over_c=4e4, alpha=1, n_50=8, k=2, w=0.4)
    pinned = "refused_bound_pinned"
    surface = dict(status=pinned, collapse=dict(params=params, r2=0.9))
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    original = ax.get_position()
    plot.plot_collapse(ax, items, dict(clustered_hill=surface))
    canvas.draw()
    assert ax.get_xscale() == "log" and ax.get_xlim() == (1.0, 2500.0)
    assert tuple(ax.get_xticks()) == (1, 10, 100, 1000)
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["1", "10", "100", "1k"]
    assert {line.get_marker() for line in ax.lines} >= {"o", "^", "v"}
    strip, = ax.child_axes
    strip_box, main_box = strip.get_position(), ax.get_position()
    assert strip_box.x0 == pytest.approx(original.x0)
    assert strip_box.width == pytest.approx(original.width * 0.10)
    assert main_box.x0 - strip_box.x1 == pytest.approx(original.width * 0.01)
    assert main_box.x1 == pytest.approx(original.x1)
    assert len(ax.collections) == 1 and len(strip.collections) == 2
    assert {line.get_ydata()[0] for line in strip.lines if line.get_marker() == "o"} == {1e5, 2e5}
    assert strip.get_yscale() == "log" and strip.get_ylim() == ax.get_ylim()
    assert tuple(strip.get_yticks()) == plot.DECADES
    assert strip.get_ylabel() == plot.STAR_LABEL and ax.get_ylabel() == ""
    assert not ax.get_yticklabels()
    assert strip.get_xlabel() == r"${<}1$"
    assert strip.xaxis.label.get_position()[0] == 0.5 and strip.xaxis.label.get_ha() == "center"
    for axis in (ax, strip):
        baseline, = [line for line in axis.lines if line.get_label() == "global-baseline"]
        assert baseline.get_linestyle() == "--" and np.all(np.asarray(baseline.get_ydata()) == 1e5)
    law, = [line for line in ax.lines if line.get_label() == "scale-law"]
    np.testing.assert_allclose(law.get_ydata(), 1e5 + 4e4 * law.get_xdata())
    resolved, = [line for line in ax.lines if line.get_marker() == "o"]
    assert resolved.get_xdata()[0] == 16 and resolved.get_ydata()[0] == 1e6
    label = " ".join(text.get_text() for text in ax.texts)
    assert all(token in label for token in (r"K_{\mathrm{global}}/c=100k", r"\approx(A/c)", "n_{50}", "k=", "w="))
    assert all(token not in label for token in (r"\tilde{A}", r"\gamma", "P_0", "n_{1/2}"))
    fig = Figure(figsize=(1.8, 2))
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    plot.plot_collapse(ax, items[:1], dict(clustered_hill=surface))
    assert ax.get_xlim() == (1.0, 2500.0)
    strip_label = ax.child_axes[0].xaxis.label
    assert strip_label.get_text() == r"$n{=}1$"
    canvas.draw()
    renderer = canvas.get_renderer()
    assert not ax.get_xticklabels()[0].get_window_extent(renderer).overlaps(strip_label.get_window_extent(renderer))
    for field, fit in [
        ("M", dict(status="ok", alpha_hat=1.0, P_0=1e5, B=4e4, alpha_at_upper_bound=True)),
        ("n", dict(status=pinned, P_base=1e5, C=5e6, n_half=64, gamma=16)),
    ]:
        ax = Figure().subplots()
        plot.plot_slice(ax, items, [1, 2048], field, fit)
        assert {line.get_marker() for line in ax.lines} >= {"o", "^", "v"}
        assert len(ax.collections) == 3 and any(len(line.get_xdata()) > 2 for line in ax.lines)
    ax = Figure().subplots()
    plot.plot_collapse(ax, items, dict(clustered_hill=dict(status=pinned)))
    assert "unscaled" in ax.get_xlabel() and len(ax.collections) == 3


def test_unidentified_collapse_shows_raw_counts_without_extrapolating():
    items = [dict(status="ok", n=8, cluster_counts={"8": 32}, P_sat=1e6, ci_lo=None, ci_hi=None)]
    surface = dict(status="refused_unidentified", collapse=dict(params=dict(K_global_over_c=1e10, A_over_c=1e10)))
    ax, note = Figure().subplots(1, 2)
    plot.plot_collapse(ax, items, dict(clustered_hill=surface), note)
    assert "unscaled" in ax.get_xlabel() and ax.get_ylim() == plot.scale_limits(items)
    assert any(t.get_text() == "Unidentified" for t in ax.texts)
    assert not note.axison and not ax.child_axes
    point, = ax.lines
    assert point.get_xdata()[0] == 32


def test_pooled_depth_and_background_markers():
    threshold = study.MIN_CALIBRATION_TOKENS
    items = [
        dict(status="ok", M=16, n=1, cluster_counts={"1": 16}, P_sat=1e5, D=threshold - 1),
        dict(status="refused_unsaturated", M=16, n=4, cluster_counts={"4": 16}, P_sat_lower_bound=4e8,
             D=threshold - 1),
        dict(status="ok", M=16, n=8, cluster_counts={"8": 16}, P_sat=1e6, D=threshold),
    ]
    inter, intra, collapse = Figure().subplots(1, 3)
    fit = dict(status="refused_insufficient_data", alpha=0.5)
    plot.plot_slice(inter, items, [8, 16, 32], "M", fit)
    plot.plot_slice(intra, items, [1, 4, 8], "n", fit)
    assert [line.get_xdata()[0] for line in intra.lines] == [1, 13, 29]
    assert intra.get_xlabel() == r"Effective depth $n_{\mathrm{eff}}$"
    params = dict(K_global_over_c=1e5, A_over_c=4e4, alpha=0.5, n_50=13, k=2, w=0.4)
    plot.plot_collapse(collapse, items, dict(clustered_hill=dict(status="ok", collapse=dict(params=params))))
    assert r"s(n_{\mathrm{eff},m})" in collapse.get_xlabel()
    assert collapse.lines[0].get_xdata()[0] == pytest.approx(8)
    for ax in (inter, intra, collapse, collapse.child_axes[0]):
        for line in ax.lines:
            if line.get_marker() in ("o", "^"):
                if line.get_ydata()[0] == 1e6:
                    assert line.get_color() == plot.KNEE
                else:
                    assert line.get_color() == plot.MUTED and line.get_alpha() == 0.28


def test_synthetic_demand_uses_representative_depths():
    config = study.load_config()
    table = {f"M{m}": {f"n{n}": m * n for n in config["grid"]["breadth_depths"]} for m in (8, 2048)}
    gate = dict(n_50=50, domain_prior_bits=study.synthetic_pool_config(config, 1.0).domain_prior_bits,
                K_cluster_bits={str(alpha): table for alpha in config["alphas"]})
    fig = Figure()
    plot.plot_demand(fig, fig.add_gridspec(1, 1)[0], config, dict(saturation=[]), dict(gate_one=gate), {})
    assert [line.get_ydata()[0] / 8 for line in fig.axes[2].lines] == [32, 128, 512] * 3


def test_blind_panel_uses_calibrated_scale_and_width_and_marks_bounds():
    cell = dict(name="blind_natural_8x", multiplier=8, role="blind")
    rungs = [dict(rung=LADDER_RUNGS[i], n_seeds=3, P_total=p, L_H_cal=y, SE_3=0.003, L_F_cal=4.15)
             for i, (p, y) in enumerate([(1e5, 4.1), (5e6, 3.8), (1e8, 3.7)])]
    item = dict(D=32000000, rungs=rungs, status="ok", P_sat=5e6, ci_lo=None)
    target = dict(dataset=cell["name"], form="clustered_hill", P_min=1e5, w=0.5, L_0=4.1, L_inf=3.7,
                  P_star_pred=1e7, P_star_emp=5e6, P_star_log_error=np.log(2), P_star_log10_error=np.log10(2),
                  shape_r2=0.937, shape_rmse=0.026, regret_bits_per_res=0.015, regret_status="ok")
    fig = Figure()
    summary = dict(fits={"continuous": {}}, blind_predictions=[target])
    plot.plot_blind(fig, fig.add_gridspec(1, 1)[0], [cell], {}, {cell["name"]: item}, summary)
    ax = fig.axes[-1]
    curve, = [line for line in ax.lines if line.get_label() == "clustered_hill"]
    p, y = curve.get_data()
    np.testing.assert_allclose(y, 3.7 + 0.4 * np.log1p((1e7 / p)**2) / np.log1p(100**2))
    scores, = [t.get_text() for t in ax.texts if t.get_label() == "blind-scores"]
    assert all(v in scores for v in ("0.937", "0.026", "+0.69", "+0.30", "0.015"))
    censored = dict(target, P_star_emp=None, P_star_emp_lower_bound=1e8, P_star_log_error=None,
                    P_star_log10_error=None, regret_status="unresolved_plateau")
    scores = plot.blind_scores(censored)
    assert "Right-censored" in scores and r"\geq 0.015" in scores and r"\ln r" not in scores


def test_natural_matrix_and_two_blind_rows_have_separate_labels():
    config = study.load_config(study.MMSEQS_CONFIG)
    cells = list(study.study_cells(config))
    rungs = [dict(rung=rung, n_seeds=2, P_total=p, L_H_cal=y, SE_3=0.003, L_F_cal=4.15)
             for rung, p, y in zip(LADDER_RUNGS, np.geomspace(56256, 4.36e8, 16), np.linspace(4.1, 3.7, 16), strict=True)]
    items = [dict(cell, dataset=cell["name"], D=32000000, rungs=rungs, status="ok", P_sat=5e6, ci_lo=None,
                  cluster_counts={str(cell.get("n", 16)): cell.get("M", 32)}) for cell in cells]
    items[0].update(status="saturated_below_grid", P_sat_upper_bound=56256, D=1000)
    items[1].update(status="refused_no_signal", D=3000)
    items[3].update(D=study.MIN_CALIBRATION_TOKENS - 1)
    items.pop(4)
    inventory = {study.UNSTAGEABLE: {items.pop(2)["dataset"]: "Insufficient clusters"}}
    metrics = dict(mean_abs_P_star_log_error=0.231, mean_shape_r2=0.872, blind_r2_norm=0.912,
                   mean_regret_bits_per_res=0.015, censored_consistent_fraction=0.75)
    params = dict(K_global_over_c=1e4, A_over_c=4e4, alpha=1, n_50=8, k=2, w=0.4)
    surfaces = {
        form: dict(metrics=metrics, collapse=dict(status="ok", params=params, r2_log_p_star=score, r2_norm=0.812))
        for form, score in zip(plot.SURFACE_STYLES, (0.592, 0.133, -0.401), strict=True)
    }
    predictions = [
        dict(dataset=c["name"], form=form, P_min=56256, w=0.5, L_0=4.1, L_inf=3.7, P_star_pred=1e7,
             P_star_emp=5e6, P_star_log_error=np.log(2), P_star_log10_error=np.log10(2), shape_r2=0.9,
             shape_rmse=0.1, regret_bits_per_res=0.015, regret_status="ok")
        for c in cells if c["role"] == "blind" for form in surfaces
    ]
    summary = dict(saturation=items, n_receipts=1, fits={"continuous": surfaces}, blind_predictions=predictions)
    with plot.rc_context(plot.STYLE):
        fig = plot.build_figure(config, inventory, summary, plot.STUDIES[-1][2])
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
    matrix = [a for a in fig.axes if a.get_xlim() == plot.GRID_X]
    assert len(matrix) == 81
    assert sum(a.get_xscale() == a.get_yscale() == "log" for a in fig.axes) == 9 + 3 + 1
    intra = [a for a in fig.axes if a.get_xlabel().startswith("Effective depth")]
    assert [a.get_subplotspec().colspan.start for a in intra] == [6, 7, 8]
    assert matrix[0].get_facecolor() == matrix[9].get_facecolor() == matrix[18].get_facecolor()
    assert matrix[0].get_facecolor() != matrix[1].get_facecolor()
    for ax in (matrix[0], matrix[9], matrix[27]):
        assert all(line.get_alpha() < 0.5 for line in ax.lines)
    for index, label in ((0, "≤56k"), (9, "No resolved gain"), (27, "D < 1M"), (36, "D < 1M")):
        assert label in [t.get_text() for t in matrix[index].texts]
    cards = [a for a in fig.axes if a.get_xlim() == plot.BLIND_X]
    assert len(cards) == 11 and all(set(surfaces) <= {line.get_label() for line in a.lines} for a in cards)
    assert [a.get_title(loc="left") for a in cards[-3:]] == ["seq 16M", "seq 32M", "seq 64M"]
    assert cards[0].get_position().y0 == cards[4].get_position().y0 > cards[5].get_position().y0

    # Include panel titles, score tables, per-card annotations and shared figure labels.
    labels = list(fig.texts)
    for ax in [*fig.axes, *(child for axis in fig.axes for child in axis.child_axes)]:
        labels.extend(t for t in ax.get_children() if isinstance(t, Text))
        if ax.axison:
            labels.extend([ax.xaxis.label, ax.yaxis.label])
    boxes = [(t.get_text(), t.get_window_extent(canvas.get_renderer())) for t in labels if t.get_text()]
    assert {"0.592", "0.133", "-0.401", "0.812", "0.231", "75%", "0.872", "0.912", "0.0150"} <= {
        text for text, _ in boxes
    }
    for i, (name, box) in enumerate(boxes):
        assert not [other for other, extent in boxes[:i] if box.overlaps(extent)], name


def test_atomic_figure_export(tmp_path, monkeypatch):
    fig = Figure(figsize=(2, 1))
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1])
    ax.set_title("Capacity")
    outputs = plot.export_figure(fig, "capacity", tmp_path)
    originals = {path: path.read_bytes() for path in outputs}
    assert outputs[0].read_bytes().startswith(b"%PDF")
    assert outputs[1].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "<text " in outputs[2].read_text()
    assert set(tmp_path.iterdir()) == set(outputs)

    save = fig.savefig

    def fail_svg(path, *args, **kwargs):
        if path.suffix == ".svg":
            raise OSError("export failed")
        save(path, *args, **kwargs)

    monkeypatch.setattr(fig, "savefig", fail_svg)
    with pytest.raises(OSError, match="export failed"):
        plot.export_figure(fig, "capacity", tmp_path)
    assert set(tmp_path.iterdir()) == set(outputs)
    assert all(path.read_bytes() == content for path, content in originals.items())
