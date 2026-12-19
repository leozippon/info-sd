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


def test_completion_uses_the_base_spine_and_study_seed_policy():
    wide = dict(name="mmseqs_natural_M256_n512", M=256, role="calibration")
    blind = dict(name="blind_natural_16x", multiplier=16, role="blind")
    sizes = {"0": 64000000}
    for cell, count in ((wide, 1), (blind, 2)):
        rungs = [dict(rung=rung, n_seeds=count) for rung in LADDER_RUNGS]
        rungs += [dict(rung="d192_l6_ff576", n_seeds=3), dict(rung="d192_l7_ff576", n_seeds=3)]
        assert plot.completion_badge(cell, dict(rungs=rungs), sizes) == ("16/16 +2", True)
        assert plot.completion_badge(cell, dict(rungs=rungs[1:]), sizes) == ("15/16", False)
    right_edge = dict(wide, name="mmseqs_natural_M512_n512", M=512)
    assert plot.completion_badge(right_edge, dict(rungs=rungs), sizes) == ("16/16 (2/3s)", False)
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
        dict(status="refused_unsaturated", M=128, n=64, cluster_counts={"64": 128}, P_sat_lower_bound=4e8),
    ]
    params = dict(P_global=1e5, A_coeff=4e4, alpha=1, n_half=8, gamma=2)
    pinned = "refused_bound_pinned"
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    original = ax.get_position()
    plot.plot_collapse(ax, items, dict(status=pinned, parameters=params, r2_log=0.9))
    canvas.draw()
    assert ax.get_xscale() == "log" and ax.get_xlim() == (1.0, 2500.0)
    assert tuple(ax.get_xticks()) == (1, 10, 100, 1000)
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
    assert strip.get_title() == r"${<}1$"
    for axis in (ax, strip):
        baseline, = [line for line in axis.lines if line.get_label() == "global-baseline"]
        assert baseline.get_linestyle() == "--" and np.all(np.asarray(baseline.get_ydata()) == 1e5)
    assert any(len(line.get_xdata()) > 2 for line in ax.lines)
    label = " ".join(text.get_text() for text in ax.texts)
    assert r"\tilde{A}" in label and "n_{50}" in label and "k=" in label
    assert "Bound pinned" not in label
    fig = Figure(figsize=(1.8, 2))
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    plot.plot_collapse(ax, items[:1], dict(status=pinned, parameters=params, r2_log=0.9))
    assert ax.get_xlim() == (1.0, 2500.0)
    strip_title = ax.child_axes[0].title
    assert strip_title.get_text() == r"$n{=}1$"
    canvas.draw()
    renderer = canvas.get_renderer()
    main_title = next(child for child in ax.get_children()
                      if isinstance(child, Text) and child.get_text() == ax.get_title(loc="left"))
    assert not main_title.get_window_extent(renderer).overlaps(strip_title.get_window_extent(renderer))
    for field, fit in [
        ("M", dict(status="ok", alpha_hat=1.0, P_0=1e5, B=4e4, alpha_at_upper_bound=True)),
        ("n", dict(status=pinned, P_base=1e5, C=5e6, n_half=64, gamma=16)),
    ]:
        ax = Figure().subplots()
        plot.plot_slice(ax, items, [1, 128], field, fit)
        assert {line.get_marker() for line in ax.lines} >= {"o", "^", "v"}
        assert len(ax.collections) == 3 and any(len(line.get_xdata()) > 2 for line in ax.lines)
    ax = Figure().subplots()
    plot.plot_collapse(ax, items, dict(status=pinned, parameters=None))
    assert "unscaled" in ax.get_xlabel() and len(ax.collections) == 3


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
