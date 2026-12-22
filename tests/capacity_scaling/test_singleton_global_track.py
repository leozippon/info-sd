"""Independent unseen-fold knees, their large-M plateau and the sealed study table."""

import csv
import json
import math

import numpy as np
import pytest

from scripts.capacity_scaling.analyze_capacity_scaling import analyze, write_summaries
from src.infosd.capacity_scaling import scaling_law as law
from src.infosd.capacity_scaling.study import MMSEQS_CONFIG, SINGLETON_CONTROL, load_config
from src.infosd.capacity_scaling.trainer import valid_receipt


def singleton(m, scale=2e6):
    sizes = np.geomspace(56_256, 436_321_280, 16)
    losses = law.saturation_curve(sizes, P_star=scale, w=0.45, L_0=4.18, L_inf=3.7, P_min=sizes[0])
    return dict(dataset=f"mmseqs_natural_M{m}_n1", M=m, n=1, D=m * 240, full_spine=m in (131072, 524288),
                role=SINGLETON_CONTROL if m >= 4096 else "calibration",
                rungs=[dict(rung=f"p{i}", P_total=p, L_H_cal=4.1, SE_3=0.001, L_F_cal=y, L_F_cal_se=0.002)
                       for i, (p, y) in enumerate(zip(sizes, losses, strict=True))])


def test_plateau_scopes_rebound_and_censoring():
    full = singleton(524288)
    full["rungs"][-1]["L_F_cal"] += 0.033
    full["rungs"].reverse()
    small = singleton(2048, 4e6)
    left = singleton(8)
    for row in left["rungs"]:
        row["L_F_cal"] = 4.1
    right = singleton(131072, 1e10)
    items = [full, singleton(4096), right, dict(n=4), small, left, singleton(8192)]
    track = law.analyze_singleton_global_track(items, bootstrap_draws=30)
    cells = track["cells"]
    assert [r["M"] for r in cells] == [8, 2048, 4096, 8192, 131072, 524288]
    assert cells[0]["P_sat_upper_bound"] == 56_256 and cells[0]["P_star_global"] is None
    assert cells[-2]["P_sat_lower_bound"] == 436_321_280 and cells[-2]["P_star_global"] is None
    assert cells[1]["P_star_global"] == pytest.approx(4e6)
    last = cells[-1]
    assert last["full_spine"] and last["P_max"] == 436_321_280 and last["n_rungs"] == 16
    assert last["L_F_cal_0"] == pytest.approx(4.18, abs=1e-5)
    assert last["L_F_cal_inf"] == pytest.approx(3.7, abs=1e-5)
    assert last["delta_tail_L_F_cal"] == pytest.approx(0.033, abs=1e-5)
    assert last["delta_tail_L_F_cal"] == last["L_F_cal_at_P_max"] - last["L_F_cal_min"]
    assert last["delta_h_global_max"] == pytest.approx(law.H_0 - last["L_F_cal_min"])
    assert last["turning_bracket"] == pytest.approx([0.45 * last["P_star_global"], 2.2 * last["P_star_global"]])

    fit = track["plateau_fit"]
    assert fit == track["plateau_fits"]["large_M"]
    assert fit["model"] == "constant"
    assert fit["status"] == "ok" and fit["n_cells"] == 3 and fit["dof"] == 2
    assert fit["ci_lo"] < 2e6 < fit["ci_hi"]
    assert fit["P_star_global_inf"] == pytest.approx(2e6, rel=1e-5)
    assert fit["alpha_global"] == pytest.approx(0, abs=1e-5)
    assert fit["alpha_global_se"] > 0 and fit["alpha_global_ci_lo"] < 0 < fit["alpha_global_ci_hi"]
    all_fit = track["plateau_fits"]["all"]
    accepted = [r for r in cells if r["status"] == "ok"]
    weights = np.array([r["se_ln_p_sat"]**-2 for r in accepted])
    log_p = np.log([r["P_star_global"] for r in accepted])
    center = np.average(log_p, weights=weights)
    assert all_fit["n_cells"] == 4 and all_fit["alpha_global"] < 0
    assert all_fit["P_star_global_inf"] == pytest.approx(math.exp(center))
    assert all_fit["chi2_dof"] == pytest.approx(sum(weights * (log_p - center)**2) / 3)

    fallback = law.analyze_singleton_global_track([small, singleton(4096), right], bootstrap_draws=25)
    assert fallback["plateau_fit"] == fallback["plateau_fits"]["all"]
    assert fallback["plateau_fit"]["n_cells"] == 2 and fallback["plateau_fit"]["r2_log"] == pytest.approx(1)
    assert fallback["plateau_fits"]["large_M"]["status"] == "refused_insufficient_data"
    points = law.analyze_singleton_global_track([small, full], bootstrap_draws=0)
    assert points["plateau_fit"]["status"] == "refused_missing_uncertainty"


def test_small_grid_singleton_uses_f_separately_and_exports_sealed_table(tmp_path):
    config = dict(load_config(MMSEQS_CONFIG), data_root=str(tmp_path))
    item = singleton(2048)
    receipts = [dict(row, dataset=item["dataset"], D=item["D"], arch=config["arch"], objective=config["objective"],
                     cluster_counts={"1": 2048}, config={}) for row in item["rungs"]]
    report = analyze(receipts, config=config, bootstrap_draws=25)
    point, = report["singleton_global_track"]["cells"]
    observed, = report["saturation"]
    assert observed["role"] == "calibration" and observed["status"] == "saturated_below_grid"
    assert point["D"] < 1_000_000 and point["P_star_global"] == pytest.approx(2e6)
    assert point["role"] == observed["role"] and point["status"] == "ok"
    write_summaries(report, tmp_path)
    path = tmp_path / "singleton_global_track.csv"
    assert valid_receipt(path)
    with path.open() as stream:
        row, = csv.DictReader(stream)
    assert set(row) == point.keys()
    assert float(row["P_star_global"]) == point["P_star_global"]
    assert json.loads(row["turning_bracket"]) == point["turning_bracket"]

    # A new study can have grid receipts before any singleton has been measured.
    grid = dict(receipts[0], dataset="mmseqs_natural_M2048_n4", cluster_counts={"4": 2048}, D=2_000_000)
    report = analyze([grid], config=config, bootstrap_draws=0)
    assert report["singleton_global_track"]["cells"] == []
    write_summaries(report, tmp_path)
    assert valid_receipt(path)
    with path.open() as stream:
        header, = csv.reader(stream)
    assert header == list(point)

def test_singleton_acquisition_distinguishes_lower_shelf_and_tail():
    widths = np.array([4096 * 2**i for i in range(8)])
    scales = 1e5 + 3.4e6 / (1 + (48_000 / widths)**4)
    items = [singleton(int(m), p) for m, p in zip(widths, scales)]
    track = law.analyze_singleton_global_track(items, bootstrap_draws=25)
    fit = track["plateau_fit"]
    assert fit["status"] == "ok" and fit["model"] == "saturating_hill"
    assert fit["P_0"] == pytest.approx(1e5, rel=1e-4)
    assert fit["P_star_global_inf"] == pytest.approx(3.5e6, rel=1e-4)
    assert fit["M_sat"] == pytest.approx(48_000, rel=1e-4)
    assert fit["gamma"] == pytest.approx(4, rel=1e-4)
    assert fit["ci_lo"] < fit["P_star_global_inf"] < fit["ci_hi"]
    assert fit["chi2_dof"] < 1 and fit["r2_log"] == pytest.approx(1)
    assert fit["predictions"] == pytest.approx(scales, rel=1e-4)
    tail = track["plateau_fits"]["tail_131k"]
    assert tail["model"] == "constant" and tail["n_cells"] == 3 and tail["M_min"] == 131072
    assert tail["P_star_global_inf"] == pytest.approx(3.5e6, rel=0.02)
    assert abs(tail["alpha_global"]) < 0.02
    flat = [dict(M=m, P_star_global=2e6, se_ln_p_sat=0.1) for m in widths]
    assert law._singleton_plateau(flat, "all")["model"] == "constant"
