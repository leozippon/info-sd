"""Independent unseen-fold knees, their large-M plateau and the sealed study table."""

import csv
import json
import math

import numpy as np
import pytest

from scripts.capacity_scaling.analyze_capacity_scaling import analyze, length_diagnostics, write_summaries
from src.infosd.capacity_scaling import scaling_law as law
from src.infosd.capacity_scaling.evaluator import rescore_singleton_receipt_on_F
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
    assert "penalized log-scale information criterion" in fit["criterion_note"]
    assert fit["aic"] == pytest.approx(fit["chi2"] + 2)
    assert fit["status"] == "ok" and fit["n_cells"] == 4 and fit["dof"] == 3
    assert fit["n_censored_right"] == 1 and fit["n_censored_left"] == 0 and not fit["censored_consistent"]
    assert fit["ci_lo"] < 2e6 < fit["ci_hi"]
    assert fit["P_star_global_inf"] == pytest.approx(2e6, rel=1e-5)
    assert fit["alpha_global"] == pytest.approx(0, abs=1e-5)
    assert fit["alpha_global_se"] > 0 and fit["alpha_global_ci_lo"] < 0 < fit["alpha_global_ci_hi"]
    all_fit = track["plateau_fits"]["all"]
    accepted = [r for r in cells if r["status"] == "ok"]
    weights = np.array([r["se_ln_p_sat"]**-2 for r in accepted])
    log_p = np.log([r["P_star_global"] for r in accepted])
    center = np.average(log_p, weights=weights)
    assert all_fit["n_cells"] == 6 and all_fit["alpha_global"] < 0
    assert all_fit["n_censored_right"] == all_fit["n_censored_left"] == 1
    assert set(all_fit["models"]) == {"constant", "power_law", "saturating_hill"}
    flat = all_fit["models"]["constant"]
    assert flat["P_star_global_inf"] == pytest.approx(math.exp(center))
    pred = math.log(flat["P_star_global_inf"])
    penalties = [(math.log(cells[-2]["P_sat_lower_bound"]) - pred) / 0.15,
                 (pred - math.log(cells[0]["P_sat_upper_bound"])) / 0.15]
    assert flat["chi2"] - sum(weights * (log_p - pred)**2) == pytest.approx(sum(p**2 for p in penalties))

    fallback = law.analyze_singleton_global_track([small, singleton(4096), right], bootstrap_draws=25)
    assert fallback["plateau_fit"] == fallback["plateau_fits"]["all"]
    assert fallback["plateau_fit"]["n_cells"] == 3 and fallback["plateau_fit"]["r2_log"] == pytest.approx(1)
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
    assert tail["model"] == "power_law" and tail["n_cells"] == 3 and tail["M_min"] == 131072
    assert tail["models"]["constant"]["P_star_global_inf"] == pytest.approx(3.5e6, rel=0.02)
    assert abs(tail["alpha_global"]) < 0.02
    flat = [dict(M=m, P_star_global=2e6, se_ln_p_sat=0.1) for m in widths]
    assert law._singleton_plateau(flat, "all")["model"] == "constant"


def test_shared_width_headroom_regret_and_contours():
    items = [singleton(4096), singleton(16384, 6e6), singleton(65536, 1e8)]
    track = law.analyze_singleton_global_track(items, bootstrap_draws=25)
    assert track["w_shared"] == pytest.approx(0.45)
    assert len(track["free_width_cells"]) == len(items)
    first, middle, last = track["cells"]
    assert first["free_width_w"] == pytest.approx(0.45)
    assert middle["free_width_P_star_global"] == pytest.approx(6e6)
    assert last["status"] == "refused_insufficient_headroom" and last["P_star_global"] is None
    assert last["P_sat_uncensored_estimate"] == pytest.approx(1e8)
    assert last["free_width_P_star_global"] == pytest.approx(1e8)
    assert last["free_width_w"] == pytest.approx(0.45)
    assert last["P_sat_lower_bound"] == min(last["ci_lo"], last["P_sat_uncensored_estimate"])
    assert last["headroom_ratio"] == pytest.approx(last["P_max"] / 1e8)
    assert last["P_eps"]["0.01"]["fitted"] is None
    assert set(first["P_eps"]) == {"0.02", "0.01", "0.005"}
    for eps, crossing in first["P_eps"].items():
        p = crossing["fitted"]["P"]
        assert law.saturation_curve(p, P_star=first["P_star_global"], w=track["w_shared"], P_min=56_256,
                                    L_0=4.18, L_inf=3.7) == pytest.approx(3.7 + float(eps))
        assert not crossing["observed"]["censored"]
    contours = track["iso_loss_contours"]
    assert 5 <= len(contours) <= 7
    for contour in contours:
        assert contour["slope"] > 0
        for item, point in zip(items, contour["points"], strict=True):
            p, loss = zip(*[(r["P_total"], r["L_F_cal"]) for r in item["rungs"]])
            assert np.interp(math.log(point["P"]), np.log(p), loss) == pytest.approx(contour["ell"])
    assert law.estimate_saturation_scale(items[-1]["rungs"], loss_key="L_F_cal", bootstrap_draws=0)["status"] == "ok"
    with pytest.raises(ValueError, match="headroom"):
        law.estimate_saturation_scale([], min_headroom_ratio=math.nan)


def test_unresolved_regret_and_out_of_range_iso_loss():
    low, high = singleton(4096), singleton(8192)
    for row in low["rungs"]:
        row["L_F_cal"] -= 0.5
    track = law.analyze_singleton_global_track([low, high, singleton(16384, 1e10)], bootstrap_draws=0)
    assert any(c["points"][0]["side"] == "left" for c in track["iso_loss_contours"])
    assert any(c["points"][1]["side"] == "right" for c in track["iso_loss_contours"])
    right = track["cells"][-1]
    obs = right["P_eps"]["0.01"]["observed"]
    assert obs["status"] == "unconfirmed_final_interval" and obs["P_lower_bound"] is None
    assert obs["P"] is None and obs["P_unconfirmed"] < right["P_max"]


def test_last_interval_crossing_and_missing_crossing_have_distinct_bounds():
    p, loss = [1, 100], [4.0, 3.9]
    unconfirmed = law._singleton_crossing(p, loss, 3.92, require_tail=True)
    assert unconfirmed["status"] == "unconfirmed_final_interval"
    assert unconfirmed["P"] is unconfirmed["P_lower_bound"] is None
    assert unconfirmed["P_unconfirmed"] == pytest.approx(100**0.8)
    assert law._singleton_crossing(p, loss, 3.92)["P"] == pytest.approx(100**0.8)
    missed = law._singleton_crossing(p, loss, 3.89, require_tail=True)
    assert missed["status"] == "right_censored" and missed["side"] == "right"
    assert missed["P"] is None and missed["P_lower_bound"] == 100


def test_singleton_tracks_use_f_before_aggregation_and_keep_h_diagnostics():
    old, native = singleton(2048), singleton(8192)
    for row in old["rungs"]:
        loss = row["L_F_cal"] - 0.02
        row["screening_trajectory"] = [dict(step=1, folds=[dict(tau_F_at_bound=False, L_F_pool_cal=loss,
                                                                L_F_test_cal=loss)] * 3)]
    for row in native["rungs"]:
        row["selection_tier"] = "F"
    track = law.analyze_singleton_global_track([old, native], bootstrap_draws=0)
    historical, new = track["cells"]
    assert track["n_native_F_receipts"] == track["n_retroactive_F_receipts"] == 16
    assert historical["P_star_global_h_selected"] == pytest.approx(2e6)
    assert historical["delta_L_F_cal_f_minus_h"] == pytest.approx(-0.02)
    assert new["P_star_global_h_selected"] is None
    assert new["delta_L_F_cal_f_minus_h"] is None
    assert track["h_selected"]["cells"][0]["L_F_cal_min"] == historical["L_F_cal_min_h_selected"]


def test_selection_delta_pairs_seeds_before_rung_averaging_and_keeps_native_ladder():
    item = singleton(4096)
    rows = item["rungs"]
    for i, row in enumerate(rows):
        row.update(seed_idx=0, f_selection_source="native_F")
        if i < 8:
            row.update(f_selection_source="trajectory_F", L_F_cal_h_selected=row["L_F_cal"] + 0.02,
                       L_F_cal_se_h_selected=0.002)
    rows.append(dict(rows[7], seed_idx=1, L_F_cal_h_selected=rows[7]["L_F_cal"] + 0.04))
    cell, = law.analyze_singleton_global_track([item], bootstrap_draws=0)["cells"]
    assert cell["n_rungs"] == 16 and cell["P_star_global"] == pytest.approx(2e6)
    assert cell["L_F_cal_min"] < rows[7]["L_F_cal"]
    assert cell["delta_L_F_cal_f_minus_h"] == pytest.approx(-0.03)


@pytest.mark.parametrize("key", ["trajectory", "screening_trajectory"])
def test_refused_h_receipt_with_pool_measurements_is_rescored(key):
    fold = dict(L_H_pool_cal=3.9, tau_F_at_bound=False, L_F_pool_cal=4.0, L_F_test_cal=4.01)
    row = dict(config={"holdout_H_paths": []}, L_H_cal=None, L_F_cal=None,
               calibration_status="refused_miscalibrated")
    row[key] = [dict(step=1, folds=[fold] * 3)]
    result = rescore_singleton_receipt_on_F(row)
    assert result["f_selection_source"] == ("trajectory_F" if key == "trajectory" else "retroactive_screening_F")
    assert result["calibration_status"] == "ok" and result["L_F_cal"] == pytest.approx(4.01)
    assert result["L_F_cal_h_selected"] is None
    assert rescore_singleton_receipt_on_F(dict(L_H_cal=None))["f_selection_source"] == "receipt_fallback"


def test_isolated_length_and_loss_use_evaluated_counts_and_calibrated_pairs():
    audit = dict(holdout_F_pairwise_isolated_set0=dict(evaluated=dict(tokens=404, sequences=2)))
    panel = {"F_pairwise_isolated": dict(L_F_cal=3.95)}
    row = dict(seed_idx=0, audit=audit, L_F_cal=3.9, extra_holdout_F=panel)
    other = dict(row, seed_idx=1, audit=dict(holdout_F_pairwise_isolated_set0=dict(tokens=196, sequences=1)),
                 L_F_cal=3.6, calibration_status="refused_miscalibrated")
    diag = length_diagnostics([row, dict(row, L_F_cal=3.8), other])
    assert diag["mean_len_F_isolated"] == 200
    assert diag["delta_L_F_isolated_minus_F"] == pytest.approx(0.1)


def test_f_only_seed_offsets_and_unmeasured_cell():
    rows = [dict(seed=i, P_total=p, L_F_cal=4.0 + 0.1 * i, L_F_cal_se=0.01, delta_h_cluster=None)
            for i, p in [(0, 100), (1, 100), (0, 200)]]
    _, aligned = law.aggregate_multiseed_rungs(rows, loss_key="L_F_cal")
    assert aligned["L_F_cal"] == pytest.approx(4.05) and aligned["delta_h_cluster"] is None
    track = law.analyze_singleton_global_track([dict(dataset="empty", M=8, n=1, rungs=[])])
    cell, = track["cells"]
    assert cell["status"] == "refused_insufficient_rungs"
    assert cell["P_eps"]["0.005"] == dict(observed=None, fitted=None)
