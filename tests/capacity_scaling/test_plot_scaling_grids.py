"""CPU smoke checks for receipt-driven figure rendering."""

import os

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
import numpy as np
import pytest

from scripts.capacity_scaling import plot_scaling_grids as plot
from src.infosd.capacity_scaling import scaling_law as law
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
    stale = dict(refreshed, n_receipts=0)
    del stale["effective_depth_model"]
    write_json_with_sha256(path, stale)
    os.utime(receipt, ns=(stamp - 1, stamp - 1))
    updated = plot.load_study(plot.SYNTHETIC, synthetic_root=root)[2]
    assert updated["effective_depth_model"] == law.EFFECTIVE_DEPTH_MODEL and updated["n_receipts"] == 1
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


def test_singleton_staging_and_refresh_of_sealed_natural_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(plot, "RESULTS", tmp_path)
    config = study.load_config(study.MMSEQS_CONFIG)
    cell = next(c for c in study.study_cells(config) if c["role"] == study.SINGLETON_CONTROL)
    name, benchmark = cell["name"], config["benchmark"]
    root = tmp_path / benchmark
    write_json_with_sha256(root / study.INDEX, {name: {"0": 850000}})
    _, staged, empty = plot.load_study(benchmark)
    assert staged[name]["0"] == 850000 and empty["singleton_global_track"]["cells"] == []
    receipt = root / "seed_0" / name / f"{LADDER_RUNGS[0]}.json"
    write_json_with_sha256(receipt, dict(
        dataset=name, arch=config["arch"], objective=config["objective"], seed_idx=0,
        D=850000, cluster_counts={"1": cell["M"]}, rung=LADDER_RUNGS[0], config={"role": cell["role"]},
        P_total=56256, L_H_cal=4.08, L_F_cal=4.17, SE_3=0.003, L_F_cal_se=0.007,
    ))
    path = root / "summary.json"
    old = dict(benchmark=benchmark, n_receipts=0, saturation=[],
               fits=dict(w_shared=None, continuous={"constant_p_star": {}}))
    write_json_with_sha256(path, old)
    os.utime(receipt, ns=(path.stat().st_mtime_ns - 1,) * 2)
    refreshed = plot.load_study(benchmark)[2]
    assert refreshed["singleton_global_track"]["cells"][0]["dataset"] == name
    assert study.read_sealed_json(path) == old
    stale = dict(refreshed, n_receipts=0)
    del stale["singleton_global_track"]["plateau_fit"]["model"]
    write_json_with_sha256(path, stale)
    assert plot.load_study(benchmark)[2]["n_receipts"] == 1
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
    pooled = Figure().subplots()
    fitted = dict(status="ok", P_base=1e5, C=1e6, n_half=10, gamma=3)
    plot.plot_slice(pooled, items, [1, 4, 8], "n", fitted, hill_params=params)
    expected = law.effective_depth([1, 4, 8], 16, 0.5, n_50=13, k=2)
    assert [line.get_xdata()[0] for line in pooled.lines[:-1]] == pytest.approx(expected)
    x, y = pooled.lines[-1].get_data()
    assert x[[0, -1]] == pytest.approx(expected[[0, -1]])
    np.testing.assert_allclose(y, 1e5 + 1e6 * law._hill_share(x, 10, 3))
    plot.plot_collapse(collapse, items, dict(clustered_hill=dict(status="ok", collapse=dict(params=params))))
    assert r"s_0(n_{\mathrm{eff},m})" in collapse.get_xlabel()
    assert collapse.lines[0].get_xdata()[0] == pytest.approx(16 * law._hill_share(expected[1], 13, 2))
    for ax in (inter, intra, collapse, collapse.child_axes[0]):
        for line in ax.lines:
            if line.get_marker() in ("o", "^"):
                if line.get_ydata()[0] == 1e6:
                    assert line.get_color() == plot.KNEE
                else:
                    assert line.get_color() == plot.MUTED and line.get_alpha() == 0.28


def synthetic_gate(config):
    table = {f"M{m}": {f"n{n}": m * n for n in config["grid"]["breadth_depths"]} for m in (8, 2048)}
    return dict(n_50=50, domain_prior_bits=study.synthetic_pool_config(config, 1.0).domain_prior_bits,
                K_cluster_bits={str(alpha): table for alpha in config["alphas"]})


def test_synthetic_demand_uses_representative_depths():
    config = study.load_config()
    fig = Figure()
    plot.plot_demand(fig, fig.add_gridspec(1, 1)[0], config, dict(saturation=[]), dict(gate_one=synthetic_gate(config)), {})
    assert [line.get_ydata()[0] / 8 for line in fig.axes[2].lines] == [32, 128, 512] * 3


@pytest.mark.parametrize("legacy", [False, True])
def test_demand_panel_separates_ignition_regimes(legacy):
    config = study.load_config()
    items, truth = [], {}
    # All three clear analytical half-saturation, but the first misses the empirical threshold.
    for m, n, bits, scale in [(512, 128, 8e6, 6e5), (64, 256, 1e6, 2e6), (256, 256, 4e6, 9e6)]:
        item = dict(dataset=f"M{m}_n{n}", M=m, n=n, alpha=1.0, seed_indices=[0], D=m * n * 384,
                    status="ok", P_sat=scale, ci_lo=scale * 0.8, ci_hi=scale * 1.2, rungs=[])
        if not legacy:
            item["ignition_regime"] = "sub_ignition" if n == 128 else "post_ignition"
        items.append(item)
        truth[1.0, m, n] = {0: dict(D_tokens=item["D"], K_cluster_true_bits=bits, K_reuse_true_bits=bits + 80,
                                     delta_h_reuse_star=1.0, distinct_motif_tables=m, archetype_prior_bits=2e4)}

    def surface(eta):
        # Exercise the dimensional curve and a pre-reference-scale summary on the same axes.
        params = (dict(eta=eta, P_0=1e5, P_ref=1e7, C_ref_bits=1.5e8) if eta != 1
                  else dict(eta=eta, K_global_over_c=1e5, c=15))
        return dict(ignition_regime="all" if legacy else "post_ignition", collapse=dict(status="ok", params=params))

    hill = dict(collapse=dict(status="ok", params=dict(n_50=200, k=2, alpha=1.0)))
    summary = dict(saturation=items, demand_surface=dict(free=surface(0.77), linear=surface(1)),
                   fits={"1.0": dict(continuous=dict(clustered_hill=hill))})
    fig = Figure(figsize=(17, 3))
    canvas = FigureCanvasAgg(fig)
    plot.plot_demand(fig, fig.add_gridspec(1, 1)[0], config, summary, dict(gate_one=synthetic_gate(config)), truth)
    canvas.draw()
    ax = fig.axes[-1]
    shallow, deep, _ = [line for line in ax.lines if line.get_marker() == "o"]
    assert shallow.get_markerfacecolor() == "none" and shallow.get_alpha() == 0.35
    assert deep.get_markerfacecolor() == plot.ALPHA_COLORS[-1] and deep.get_alpha() == 1
    assert shallow.get_markeredgewidth() < deep.get_markeredgewidth()
    faint, solid, _ = ax.collections
    assert faint.get_alpha() == 0.35 and solid.get_alpha() == 1
    assert faint.get_linewidths()[0] < solid.get_linewidths()[0]
    legend = ax.get_legend()
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels[:2] == ["Post-ignition", "Sub-ignition"]
    header_boxes = [fig.axes[0].texts[0].get_window_extent()]
    for panel in fig.axes[2:]:
        box = panel.get_legend().get_window_extent()
        assert not box.overlaps(panel.get_tightbbox(canvas.get_renderer(), bbox_extra_artists=[]))
        assert not any(box.overlaps(other) for other in header_boxes)
        header_boxes.append(box)
    curves = [line for line in ax.lines if len(line.get_xdata()) > 1]
    if legacy:
        # With no rungs to refit, the old pooled curves must disappear.
        assert not curves and "ignition_regime" not in items[0]
    else:
        assert [line.get_linestyle() for line in curves] == ["-", "--"]
        assert "0.77" in labels[2] and "1" in labels[3]
        for line in curves:
            assert line.get_xdata()[[0, -1]].tolist() == [1e6, 4e6]
        np.testing.assert_allclose(curves[0].get_ydata(), 1e5 + 1e7 * (curves[0].get_xdata() / 1.5e8) ** (1 / 0.77))
        np.testing.assert_allclose(curves[1].get_ydata(), 1e5 + curves[1].get_xdata() / 15)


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


@pytest.mark.parametrize("full_matrix, side, populated", [(False, 9, True), (True, 15, False)])
def test_natural_grid_blind_and_singleton_panels_have_separate_labels(full_matrix, side, populated):
    config = study.load_config(study.MMSEQS_CONFIG)
    cells = list(study.study_cells(config))
    rungs = [dict(rung=rung, n_seeds=2, P_total=p, L_H_cal=y, SE_3=0.003, L_F_cal=4.15)
             for rung, p, y in zip(LADDER_RUNGS, np.geomspace(56256, 4.36e8, 16), np.linspace(4.1, 3.7, 16), strict=True)]
    items = [dict(cell, dataset=cell["name"], D=32000000, rungs=rungs, status="ok", P_sat=5e6, ci_lo=None,
                  cluster_counts={str(cell.get("n", 16)): cell.get("M", 32)}) for cell in cells]
    by_coord = {(r["M"], r["n"]): r for r in items if r["role"] == "calibration"}
    by_coord[8, 1].update(status="saturated_below_grid", P_sat_upper_bound=56256, D=1000)
    by_coord[8, 4].update(status="refused_no_signal", D=3000)
    for coord in ((8, 16), (768, 128), (512, 48)):
        by_coord[coord].update(D=study.MIN_CALIBRATION_TOKENS - 1)
    inventory = {
        study.UNSTAGEABLE: {by_coord[8, 8]["dataset"]: "Insufficient clusters"},
        study.BELOW_FLOOR: {by_coord[8, 512]["dataset"]: study.MIN_CALIBRATION_TOKENS - 1},
    }
    controls = [item for item in items if item["role"] == study.SINGLETON_CONTROL]
    for i, item in enumerate(controls):
        item["D"] = d = item["M"] * 210
        inventory[item["dataset"]] = {"0": d}
        item["rungs"] = [dict(r, L_F_cal=y, SE_3_F=0.008) for r, y in
                         zip(rungs, np.r_[np.linspace(4.3, 3.93, 15), 3.97], strict=True)]
        if not populated:
            items.remove(item)
    controls[0].update(status="refused_unsaturated", P_sat_lower_bound=4.36e8)
    controls[1].update(status="refused_insufficient_bootstrap")
    controls[2].update(status="saturated_below_grid", P_sat_upper_bound=56256)
    controls[-1].update(ci_lo=4e6, ci_hi=7e6, rungs=[dict(r, n_seeds=3) for r in controls[-1]["rungs"]])
    for depth in (8, 32, 512):
        items.remove(by_coord[8, depth])
    metrics = dict(mean_abs_P_star_log_error=0.231, mean_shape_r2=0.872, blind_r2_norm=0.912,
                   mean_regret_bits_per_res=0.015, censored_consistent_fraction=0.75)
    params = dict(K_global_over_c=1e4, A_over_c=4e4, alpha=1, n_50=8, k=2, w=0.4)
    surfaces = {
        form: dict(metrics=metrics, collapse=dict(status="ok", params=params, r2_log_p_star=score, r2_norm=0.812))
        for form, score in zip(plot.SURFACE_STYLES, (0.592, 0.133, -0.401), strict=True)
    }
    surfaces["clustered_hill"]["collapse"].update(status="refused_bound_pinned", at_bound=["alpha"])
    predictions = [
        dict(dataset=c["name"], form=form, P_min=56256, w=0.5, L_0=4.1, L_inf=3.7, P_star_pred=1e7,
             P_star_emp=5e6, P_star_log_error=np.log(2), P_star_log10_error=np.log10(2), shape_r2=0.9,
             shape_rmse=0.1, regret_bits_per_res=0.015, regret_status="ok")
        for c in cells if c["role"] == "blind" for form in surfaces
    ]
    inter_fit = dict(status="refused_bound_pinned", P_0=1e5, B=4e4, alpha_hat=1.0, alpha_at_upper_bound=True)
    intra_fit = dict(status="refused_bound_pinned", P_base=1e5, C=5e6, n_half=5120, gamma=16)
    fits = dict(continuous=surfaces, inter_cluster={"1": inter_fit},
                intra_cluster={str(m): intra_fit for m in config["grid"]["depth_widths"]})
    track = dict(cells=[], plateau_fit={})
    if populated:
        track["cells"] = [dict(dataset=r["dataset"], M=r["M"], role=r["role"], status=r["status"],
                               P_star_global=5e6, ci_lo=4e6, ci_hi=7e6, P_sat_upper_bound=56256,
                               P_sat_lower_bound=4.36e8, delta_tail_L_F_cal=0.04)
                          for r in items if r.get("n") == 1]
        track["plateau_fit"] = dict(status="ok", scope="large_M", n_cells=5, P_star_global_inf=5e6,
                                    ci_lo=4e6, ci_hi=7e6, alpha_global=0.9, alpha_global_se=0.2,
                                    model="saturating_hill", P_0=1e5, M_sat=6e4, gamma=3.5, chi2_dof=1.23)
        track["plateau_fits"] = dict(tail_131k=dict(M_min=131072, alpha_global=0.002, alpha_global_se=0.025))
    summary = dict(saturation=items, n_receipts=1, fits=fits, blind_predictions=predictions,
                   singleton_global_track=track)
    with plot.rc_context(plot.STYLE):
        fig = plot.build_figure(config, inventory, summary, plot.STUDIES[-1][2], full_matrix=full_matrix)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
    matrix = [a for a in fig.axes if a.get_xlim() == plot.GRID_X and a.get_label() != "singleton-ladder"]
    assert len(matrix) == side**2
    marginals = [a for a in fig.axes if a.get_xscale() == a.get_yscale() == "log" and a.get_label() != "singleton-scales"]
    assert len(marginals) == side + 3 + 1
    inter, intra, collapse = marginals[:side], marginals[side:-1], marginals[-1]
    assert [a.get_subplotspec().colspan.start for a in intra] == ([10, 12, 14] if full_matrix else [6, 7, 8])
    depths = config["grid"]["breadth_depths"] if full_matrix else list(plot.ANCHOR_DEPTHS)
    first_col = dict(zip(depths, matrix[::side], strict=True))
    assert first_col[1].get_facecolor() == first_col[4].get_facecolor() == first_col[8].get_facecolor()
    assert first_col[1].get_facecolor() != matrix[1].get_facecolor()
    for depth in (1, 4, 16):
        assert all(line.get_alpha() < 0.5 for line in first_col[depth].lines)
    for depth, label in ((1, "≤56k"), (4, "No resolved gain"), (16, "D < 1M"), (32, "D < 1M"), (512, "D < 1M")):
        assert label in [t.get_text() for t in first_col[depth].texts]

    # Midpoint measurements are present even when only the anchors have mini-curves.
    widths = sorted({m for m, _ in by_coord})
    breadth = inter[depths.index(128)]
    expected_meff = [law.effective_clusters(dict(M=m, n=128), alpha=1, n_50=8, k=2) for m in widths]
    assert [line.get_xdata()[0] for line in breadth.lines] == pytest.approx(expected_meff)
    assert breadth.lines[widths.index(768)].get_alpha() == 0.28
    assert inter[-1].get_xlabel() == r"Effective clusters $M_{\mathrm{eff}}$"
    for ax in intra:
        assert [line.get_xdata()[0] for line in ax.lines if line.get_marker() == "o"] == config["grid"]["breadth_depths"]
    assert intra[0].lines[config["grid"]["breadth_depths"].index(48)].get_alpha() == 0.28
    assert sum(line.get_marker() in ("o", "v") for ax in [collapse, *collapse.child_axes]
               for line in ax.lines) == 225 - 3 - 1
    cards = [a for a in fig.axes if a.get_xlim() == plot.BLIND_X]
    assert len(cards) == 11 and all(set(surfaces) <= {line.get_label() for line in a.lines} for a in cards)
    assert [a.get_title(loc="left") for a in cards[-3:]] == ["seq 16M", "seq 32M", "seq 64M"]
    assert cards[0].get_position().y0 == cards[4].get_position().y0 > cards[5].get_position().y0

    ladders = [a for a in fig.axes if a.get_label() == "singleton-ladder"]
    scales, = [a for a in fig.axes if a.get_label() == "singleton-scales"]
    assert len(ladders) == 8 and ladders[0].get_position().y1 < cards[-1].get_position().y0
    assert [a.get_title(loc="left") for a in ladders if "full" in a.get_title(loc="left")] == [
        "M = 131k · full 436M", "M = 524k · full 436M",
    ]
    assert scales.get_xscale() == scales.get_yscale() == "log"
    assert any(line.get_label() == "grid-limit" and line.get_xdata()[0] == 2048 for line in scales.lines)
    for ax in ladders:
        assert {"uniform-prior", "parameter-token-parity"} <= {line.get_label() for line in ax.lines}
    if populated:
        lines = {line.get_label(): line for line in ladders[-1].lines}
        assert lines["unseen-cluster-loss"].get_ydata()[-1] == pytest.approx(3.97)
        assert "observed-knee" in lines and "loss-envelope" not in lines
        assert {"scale-ci95", "se3-f-band"} <= {c.get_label() for c in ladders[-1].collections}
        assert "16/16" in [t.get_text() for t in ladders[-1].texts]
        assert "16/16 (2/3s)" in [t.get_text() for t in ladders[0].texts]
        assert {line.get_marker() for line in scales.lines} >= {"o", "^", "v"}
        assert {line.get_xdata()[0] for line in scales.lines if line.get_marker() == "o"} >= {2048, 524288}
        plateau, = [line for line in scales.lines if line.get_label() == "global-plateau"]
        assert list(plateau.get_ydata()) == [5e6, 5e6]
        assert "plateau-ci95" in [patch.get_label() for patch in scales.patches]
        acquisition, = [line for line in scales.lines if line.get_label() == "singleton-acquisition"]
        x, y = acquisition.get_data()
        assert x[[0, -1]].tolist() == [4096, 524288]
        np.testing.assert_allclose(y, 1e5 + 4.9e6 / (1 + (6e4 / x)**3.5))
    else:
        assert all("Staged" in [t.get_text() for t in a.texts] for a in ladders)
        assert not any(line.get_label() == "global-plateau" for line in scales.lines)

    # Include panel titles, score tables, per-card annotations and shared figure labels.
    labels = list(fig.texts)
    for ax in [*fig.axes, *(child for axis in fig.axes for child in axis.child_axes)]:
        labels.extend(t for t in ax.get_children() if isinstance(t, Text))
        if ax.axison:
            labels.extend([ax.xaxis.label, ax.yaxis.label])
            for axis in (ax.xaxis, ax.yaxis):
                lo, hi = axis.get_view_interval()
                labels.extend(t.label1 for t in axis.get_major_ticks() if lo <= t.get_loc() <= hi and t.label1.get_visible())
        if ax.get_legend():
            labels.extend(ax.get_legend().get_texts())
    boxes = [(t.get_text(), t.get_window_extent(canvas.get_renderer())) for t in labels if t.get_text()]
    assert any("Pure-singleton global control" in label for label, _ in boxes)
    assert any(r"\sum_{j\neq m}\tilde r(n_j)" in label for label, _ in boxes)
    assert any(r"\tilde r(n)=(n_{50}-1)\,s_0(n)^{1/k}" in label for label, _ in boxes)
    assert any(r"Inter-cluster $P^*(M_{\mathrm{eff}})$" in label and r"M_{\mathrm{eff}}^{\alpha}" in label
               for label, _ in boxes)
    if populated:
        assert any("95% CI 4M–7M" in label for label, _ in boxes)
        assert any("60k" in label and r"\gamma=3.50" in label and "1.23" in label for label, _ in boxes)
        assert any("0.0400 bits/res" in label and "0.002" in label and "131k" in label for label, _ in boxes)
    assert {"0.592", "0.133", "-0.401", "0.812", "0.231", "75%", "0.872", "0.912", "0.0150"} <= {
        text for text, _ in boxes
    }
    for i, (name, box) in enumerate(boxes):
        assert not [other for other, extent in boxes[:i] if box.overlaps(extent)], name


def test_flat_singleton_plateau_shows_no_acquisition_curve():
    rows = [dict(M=m, role=study.SINGLETON_CONTROL, status="ok", P_star_global=2e6, se_ln_p_sat=0.1)
            for m in (4096, 8192, 16384, 32768)]
    fit = law._singleton_plateau(rows, "large_M")
    fig = Figure()
    plot.plot_singleton_scales(fig, fig.add_gridspec(1, 1)[0], dict(cells=rows, plateau_fit=fit))
    panel, note = fig.axes
    labels = [line.get_label() for line in panel.lines]
    assert "global-plateau" in labels and "singleton-acquisition" not in labels
    assert any("Flat plateau" in t.get_text() and "0.00" in t.get_text() for t in note.texts)


def test_synthetic_matrix_omits_retained_depth_only_rows_and_supports_custom_grids():
    cells = list(study.study_cells(study.load_config()))
    assert plot.matrix_coordinates(cells, False) == (list(plot.ANCHOR_WIDTHS), list(plot.ANCHOR_DEPTHS))
    widths, depths = plot.matrix_coordinates(cells, True)
    assert len(widths) == len(depths) == 15 and max(depths) == 512
    assert plot.matrix_coordinates([dict(M=3, n=5, breadth=True)], False) == ([3], [5])


def test_full_matrix_cli_exports_only_active_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["plot_scaling_grids", "--full-matrix", "--out-dir", str(tmp_path)])
    monkeypatch.setattr(study, "read_sealed_json", lambda path: {})
    monkeypatch.setattr(plot.analyzer, "load_truth", lambda *args, **kwargs: {})

    def load(name, **kwargs):
        assert name in study.P0_STUDIES
        return {}, {}, {"n_receipts": 0}

    def build(*args, **kwargs):
        assert kwargs["full_matrix"]
        return Figure(figsize=(1, 1))

    monkeypatch.setattr(plot, "load_study", load)
    monkeypatch.setattr(plot, "build_figure", build)
    plot.main()
    assert {p.name for p in tmp_path.iterdir()} == {
        f"diagnostic-{study_id}-15x15-scaling-grid.{extension}"
        for study_id in ("7-synthetic", "9-mmseqs") for extension in ("pdf", "png")
    }


def test_inter_cluster_slice_plot_uses_meff_and_falls_back_to_raw_m():
    hill = dict(alpha=0.5, n_50=200.0, k=3.0)
    widths = (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
    threshold = study.MIN_CALIBRATION_TOKENS
    items = []
    for m in widths:
        meff = law.effective_clusters(dict(M=m, n=16), **hill)
        items.append(
            dict(
                M=m,
                n=16,
                D=threshold - 1 if m == 32 else threshold,
                cluster_counts={"16": m},
                status="ok",
                P_sat=5e4 + 1e5 * max(meff, 1e-3) ** 0.5,
                ci_lo=None,
                ci_hi=None,
                se_ln_p_sat=0.01,
            )
        )
    fit = law.fit_inter_cluster_slice_power_law(items, hill_params=hill)
    ax_meff, ax_sub, ax_raw = Figure(figsize=(9, 2.5)).subplots(1, 3)

    plot.plot_slice(ax_meff, items, list(widths), "M", fit, hill_params=hill)
    assert ax_meff.get_xlabel() == r"Effective clusters $M_{\mathrm{eff}}$"
    assert ax_meff.get_xlim()[0] == pytest.approx(0.85)
    marker_lines = [line for line in ax_meff.lines if line.get_marker() == "o"]
    expected_ge1 = [law.effective_clusters(it, **hill) for it in items if law.effective_clusters(it, **hill) >= 1.0]
    assert [line.get_xdata()[0] for line in marker_lines] == pytest.approx(expected_ge1)
    assert marker_lines[0].get_alpha() == 0.28  # M=32 has D < 1M and M_eff >= 1.0
    curve, = [line for line in ax_meff.lines if len(line.get_xdata()) > 2]
    np.testing.assert_allclose(curve.get_ydata(), fit["P_0"] + fit["B"] * curve.get_xdata() ** fit["alpha_hat"])
    notes = [t.get_text() for t in ax_meff.texts]
    assert any(r"\hat{\alpha}=0.50" in note for note in notes)
    assert any(r"2 at $M_{\mathrm{eff}}<1$" in note for note in notes)

    singletons = [dict(M=m, n=1, D=threshold, cluster_counts={"1": m}, status="ok", P_sat=1e5) for m in (8, 16, 32)]
    plot.plot_slice(ax_sub, singletons, list(widths), "M", dict(status="refused_insufficient_data"), hill_params=hill)
    assert ax_sub.get_xlabel() == r"Effective clusters $M_{\mathrm{eff}}$"
    assert ax_sub.get_xlim()[0] == pytest.approx(0.85)
    assert not ax_sub.lines
    assert any(r"$M_{\mathrm{eff}}<1$" in t.get_text() for t in ax_sub.texts)

    raw_fit = law.fit_inter_cluster_slice_power_law(items)
    plot.plot_slice(ax_raw, items, list(widths), "M", raw_fit)
    assert ax_raw.get_xlabel() == r"Clusters $M$"
    assert [line.get_xdata()[0] for line in ax_raw.lines if line.get_marker() == "o"] == list(widths)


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


def test_singleton_contours_show_bounds_and_break_at_censored_widths():
    rows = [dict(M=m, role=study.SINGLETON_CONTROL, status="refused_insufficient_headroom", P_sat_lower_bound=1e7)
            for m in (4096, 8192, 16384)]
    points = [dict(M=r["M"], P=2e6, censored=i == 1) for i, r in enumerate(rows)]
    track = dict(cells=rows, plateau_fit={}, iso_loss_contours=[dict(ell=4.1, points=points)], w_shared=0.5)
    fig = Figure()
    plot.plot_singleton_scales(fig, fig.add_gridspec(1, 1)[0], track)
    lines = fig.axes[0].lines
    assert sum(line.get_marker() == "^" for line in lines) == 3
    contour, = [line for line in lines if line.get_label() == "iso-loss"]
    np.testing.assert_equal(contour.get_ydata(), [2e6, np.nan, 2e6])
