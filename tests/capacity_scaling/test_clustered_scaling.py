"""CPU checks for the focused clustered dense MLM study."""

import math

import numpy as np
import pytest

from src.infosd.capacity_scaling import scaling_law as law
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS, backbone_parameter_count, ladder_config
from src.infosd.capacity_scaling.data import H_0
from src.infosd.capacity_scaling.study import load_config, study_cells


def ladder(scale=1e6):
    rows = []
    for i in range(11):
        p = scale * 2 ** (i - 6)
        loss = 3 + 0.06 * np.logaddexp(0, math.log(scale / p) / 0.5)
        rows.append(
            dict(
                P_total=p,
                n_layers=4,
                calibration_status="ok",
                L_H_cal=float(loss),
                L_F_cal=4,
                SE_3=0.0001,
                rung=LADDER_RUNGS[i],
            )
        )
    return rows


def test_isotonic_crossings_and_bootstrap_gates(monkeypatch):
    rows = ladder()
    flat = law.estimate_saturation_scale([dict(r, L_H_cal=H_0 - 0.04) for r in rows])
    assert flat["status"] == "saturated_below_grid"
    assert flat["P_sat"] is None
    assert flat["P_sat_upper_bound"] == flat["P_iso_0.01"] == rows[0]["P_total"]
    assert flat["P_iso_0.02"] == pytest.approx(rows[0]["P_total"])
    weak = law.estimate_saturation_scale([dict(r, L_H_cal=H_0 - 0.02) for r in rows])
    assert weak["status"] == "refused_no_signal" and weak["P_iso_0.01"] is None
    for low, right, status in [
        (10, 10, "ok"),
        (10, 11, "refused_bootstrap_censored"),
        (21, 0, "refused_insufficient_bootstrap"),
    ]:
        gates = iter(
            [None]
            + ["refused_no_signal"] * low
            + ["refused_unsaturated"] * right
            + [None] * (40 - right - low)
        )
        monkeypatch.setattr(law, "_tail_gate", lambda *args: next(gates))
        fit = law.estimate_saturation_scale(rows, bootstrap_draws=40)
        assert fit["status"] == status
        assert fit["censored_fraction"] == right / 40
        if status == "refused_bootstrap_censored":
            assert fit["P_sat_lower_bound"] == fit["ci_lo"] == pytest.approx(1e6)
            assert fit["ci_lo"] < rows[-1]["P_total"] and fit["ci_hi"] is None
        assert fit["P_iso_0.02"] < fit["P_iso_0.01"]
        assert fit["delta_h_reuse_max"] == pytest.approx(H_0 - rows[-1]["L_H_cal"])
        assert fit["delta_h_cluster_at_max"] == pytest.approx(4 - rows[-1]["L_H_cal"])


def test_sharp_ignition_gate_knees_recover_planted_scales():
    config = load_config()
    rungs = LADDER_RUNGS[:LADDER_RUNGS.index(config["ignition_gate"]["max_rung"]) + 1]
    counts = [backbone_parameter_count(ladder_config(config["arch"], rung)) for rung in rungs]
    cells = [cell for cell in study_cells(config) if "ignition_gate" in cell["waves"]]
    assert len(cells) == 12
    for cell in cells:
        knee = 2e5 * (cell["M"] / 16) ** cell["alpha"] * (cell["n"] / 64) ** 0.2
        rows = [
            dict(P_total=p, rung=rung, calibration_status="ok", SE_3=0.002,
                 L_H_cal=2.7 + 0.20 * max(0, math.log(knee / p)))
            for rung, p in zip(rungs, counts, strict=True)
        ]
        rows[-1]["L_H_cal"] += 0.006
        fit = law.estimate_saturation_scale(rows, bootstrap_draws=40)
        assert fit["status"] == "ok", (cell["name"], fit)
        assert abs(math.log(fit["P_sat"] / knee)) < law._transition_floor(np.log(counts))


def test_width_regularization_for_gradual_and_right_skewed_ladders():
    p = np.geomspace(5e4, 6e8, 19)
    gradual = law.saturation_curve(p, P_min=p[0], P_star=2e5, w=2, L_0=4.1, L_inf=3.8)
    steep = 4.04 - 0.42 * np.minimum(1, np.log(p / p[0]) / math.log(1.3e8 / p[0])) ** 1.3
    for losses, low, high in ((gradual, p[0], p[-1]), (steep, 1e8, 2e8)):
        rows = [dict(P_total=t, L_H_cal=y, SE_3=0.004 if t < 1e7 else 0.009) for t, y in zip(p, losses)]
        fit = law.estimate_saturation_scale(rows, bootstrap_draws=0)
        assert fit["status"] == "ok"
        assert 0 <= fit["L_inf"] <= fit["L_0"] <= H_0
        assert law._transition_floor(np.log(p)) <= fit["tau_s"] < 2
        assert low < fit["P_sat"] < high
        expected = law.saturation_curve(p, P_min=p[0], P_star=fit["P_sat"], w=fit["tau_s"],
                                        L_0=fit["L_0"], L_inf=fit["L_inf"])
        assert fit["rmse"] == pytest.approx(np.mean((expected - losses) ** 2) ** 0.5)


def test_width_penalty_cannot_identify_a_five_parameter_drift_on_four_rungs():
    x = np.arange(11.0, 15.0)
    excess = np.maximum(0, x - 13)
    y = law._curve(x, [3.5, 4.1, 12.5, 0.8, 0.01], excess)
    status, params = law._fit_curve(x, y, np.full_like(x, 0.001), excess=excess)
    assert status == "refused_unidentified" and params is None


def test_fixed_width_fits_only_three_parameters_including_bootstrap(monkeypatch):
    sizes = np.geomspace(5e4, 4e8, 16)
    losses = law.saturation_curve(sizes, P_star=3e6, w=0.09, P_min=sizes[0], L_0=4.1, L_inf=3.3)
    rows = [dict(P_total=p, L_H_cal=y, SE_3=0.001) for p, y in zip(sizes, losses)]
    solve = law.least_squares
    calls = []

    def check_fit(*args, **kwargs):
        result = solve(*args, **kwargs)
        calls.append(result.jac.shape)
        return result

    monkeypatch.setattr(law, "least_squares", check_fit)
    fit = law.estimate_saturation_scale(rows, fixed_width=0.09, bootstrap_draws=25)
    assert len(calls) >= 26 and set(calls) == {(len(rows), 3)}
    assert fit["tau_s"] == 0.09 and fit["ci_lo"] == pytest.approx(3e6)
    assert fit["turning_bracket"] == pytest.approx([0.45 * 3e6, 2.2 * 3e6])
    for width in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="width"):
            law.estimate_saturation_scale(rows, fixed_width=width)


@pytest.mark.parametrize("knee", [2e4, 5e4])
@pytest.mark.parametrize("drop", [0.08, 0.16])
def test_subgrid_saturation_requires_a_small_drop(knee, drop):
    p = np.geomspace(5e4, 2e8, 16)
    losses = law.saturation_curve(p, P_min=p[0], P_star=knee, w=0.4, L_0=3.9 + drop, L_inf=3.9)
    rows = [dict(P_total=t, L_H_cal=y, SE_3=0.01) for t, y in zip(p, losses)]
    fit = law.estimate_saturation_scale(rows)
    assert fit["P_sat"] is None
    if drop < 0.10:
        assert fit["status"] == "saturated_below_grid" and fit["P_sat_upper_bound"] == p[0]
    else:
        assert fit["status"] == "refused_unidentified" and fit["P_sat_upper_bound"] is None


def test_shallow_interior_knee_after_a_sharp_first_step_and_before_rebound():
    p = np.geomspace(5e4, 2e8, 16)
    losses = law.saturation_curve(p, P_min=p[0], P_star=1.1e6, w=0.35, L_0=4.013, L_inf=4)
    losses[0] += 0.028
    losses[-4:] += 0.007
    rows = [dict(P_total=t, L_H_cal=y, SE_3=0.001) for t, y in zip(p, losses)]
    fit = law.estimate_saturation_scale(rows, bootstrap_draws=40)
    assert fit["status"] == "ok"
    assert fit["P_sat"] == pytest.approx(1.1e6, rel=0.05)
    assert fit["first_rung_excess"] == pytest.approx(0.028, abs=1e-4)
    assert fit["predictions"][0] == pytest.approx(fit["L_0"] + fit["first_rung_excess"])
    assert fit["ci_lo"] > p[0] and fit["ci_hi"] < p[-1]


def test_precise_subgrid_tail_can_still_drop_significantly_after_the_second_rung():
    p = np.geomspace(5e4, 2e8, 16)
    losses = law.saturation_curve(p, P_min=p[0], P_star=2e4, w=0.4, L_0=3.98, L_inf=3.9)
    rows = [dict(P_total=t, L_H_cal=y, SE_3=0.001) for t, y in zip(p, losses)]
    assert losses[1] - losses[-1] > 2.5 * math.hypot(0.001, 0.001)
    fit = law.estimate_saturation_scale(rows, bootstrap_draws=0)
    assert fit["status"] == "saturated_below_grid" and fit["P_sat_upper_bound"] == p[0]


def test_drift_cannot_absorb_the_whole_drop_at_the_lower_bound():
    x = np.log(np.geomspace(5e4, 4e8, 16))
    excess = np.maximum(x - math.log(8e4), 0)
    y = law._curve(x, [3.9, 3.92, x[0], 0.5, 0.20], excess)
    status, params = law._fit_curve(x, y, np.full_like(x, 0.01), excess=excess)
    assert status == "refused_unsaturated" and params is None


def test_knee_with_interpolation_drift_and_genuine_unsaturation():
    # The first drop ends before parity. A second, weaker trend starts above it.
    def undrifted(p):
        return law.saturation_curve(p, P_star=3e5, w=0.25, P_min=5e4, L_0=4.06, L_inf=3.9)

    rows = [dict(P_total=p, D=6e5, seed=seed, SE_3=0.018, L_F_cal=4.25,
                 L_H_cal=undrifted(p) - 0.02 * max(0, math.log(p / 6e5)))
            for p in np.geomspace(5e4, 2e8, 16) for seed in (0, 1)]
    rungs = law.aggregate_multiseed_rungs(rows)
    fit = law.estimate_saturation_scale(rungs, bootstrap_draws=40)
    assert fit["status"] == "ok"
    assert fit["P_sat"] == pytest.approx(3e5, rel=0.01)
    assert fit["L_inf"] == pytest.approx(3.9, abs=1e-3)
    assert undrifted(fit["P_star_low"]) == pytest.approx(3.92)
    assert undrifted(fit["P_star_high"]) == pytest.approx(3.905)
    assert fit["P_star_low"] < fit["P_sat"] < fit["P_star_high"]
    assert fit["overcapacity_drift"] == pytest.approx(0.02)
    assert fit["r2"] == pytest.approx(1)
    for ladder_rows in ([dict(r, D=2e8) for r in rungs],
                        [dict(r, L_H_cal=4 - 0.08 * math.log(r["P_total"] / 5e4)) for r in rungs],
                        [dict(r, SE_3=0.001) for r in rungs]):
        censored = law.estimate_saturation_scale(ladder_rows, bootstrap_draws=0)
        assert censored["status"] == "refused_unsaturated"
        assert censored["P_sat_lower_bound"] == rows[-1]["P_total"]


def test_hill_slice_allows_zero_intercept():
    rows = [dict(M=64, n=n, se_ln_p_sat=0.01, P_sat=2e6 / (1 + (15 / (n - 1)) ** 1.3))
            for n in (4, 8, 16, 32, 64, 128, 256, 512)]
    fit = law.fit_intra_cluster_slice_hill(rows)
    assert fit["status"] == "ok" and fit["P_base"] < 1
    assert fit["n_half"] == pytest.approx(16)


def test_slice_upper_bounds_refuse_fits_but_keep_predictions():
    sizes = (4, 8, 16, 32, 64, 128, 256, 512)
    inter = [dict(M=m, n=32, P_sat=8e5 + 1e5*m**0.75, se_ln_p_sat=0.01) for m in sizes]
    intra = [dict(M=64, n=n, P_sat=8e5 + 8e6 / (1 + (32 / (n - 1))**1.2), se_ln_p_sat=0.01) for n in sizes]
    excluded = dict(M=1, n=1, D=999_999, P_sat=1, se_ln_p_sat=0.001)
    horizontal = law.fit_inter_cluster_slice_power_law([excluded, *inter])
    vertical = law.fit_intra_cluster_slice_hill([excluded, *intra], alpha=0.5)
    assert vertical["alpha"] == 0.5 and vertical["n_eff"] == [1 + 8*(n - 1) for n in sizes]
    for fit, key in ((horizontal, "P_0"), (vertical, "P_base")):
        assert fit["status"] == "refused_bound_pinned" and fit[key] == pytest.approx(150_000)
        assert len(fit["predictions"]) == len(sizes) and np.isfinite(fit["predictions"]).all()
        assert fit["uncertainty"][key]["ci95"][1] == pytest.approx(150_000)
    fixed = law.fit_inter_cluster_slice_power_law(inter, p_global_fixed=8e5)
    assert fixed["status"] == "ok" and fixed["P_0"] == 8e5 and fixed["alpha_hat"] == pytest.approx(0.75)
    for cap in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError, match="baseline"):
            law.fit_inter_cluster_slice_power_law(inter, max_baseline=cap)
        with pytest.raises(ValueError, match="baseline"):
            law.fit_intra_cluster_slice_hill(intra, max_baseline=cap)


@pytest.mark.parametrize("status,scale,expected", [
    ("refused_unidentified", 7e5, 1.5e5),
    ("ok", 4e5, 5e5),
    ("ok", 7e5, 8e5),
])
def test_study_slices_use_global_scale_only_from_an_accepted_collapse(monkeypatch, status, scale, expected):
    from scripts.capacity_scaling import analyze_capacity_scaling as analyzer

    sizes = (4, 8, 16, 32, 64, 128, 256, 512)
    grid = dict(breadth_depths=[32], depth_widths=[64])
    items = [
        dict(dataset=f"M{m}_n{n}", M=m, n=n, breadth=n == 32, depth=m == 64, role="calibration", status="ok",
             cluster_counts={str(n): m}, rungs=ladder(), se_ln_p_sat=0.01,
             P_sat=8e5 + 1e5 * m**0.75 / (1 + (32 / (n - 1))**1.2))
        for m in sizes for n in sizes if m == 64 or n == 32
    ]
    collapse = dict(status=status, params=dict(K_global_over_c=scale, alpha=0.7, w=0.2))
    surfaces = dict(clustered_hill=dict(collapse=collapse))
    monkeypatch.setattr(analyzer, "compare_capacity_surfaces", lambda *args, **kwargs: surfaces)
    fits = analyzer.study_fits(items, dict(grid=grid))
    assert fits["intra_cluster"][64]["alpha"] == (0.7 if status == "ok" else 1.0)
    assert fits["w_shared"] == (0.2 if status == "ok" else None)
    for fit, key in ((fits["inter_cluster"][32], "P_0"), (fits["intra_cluster"][64], "P_base")):
        assert fit[key] == pytest.approx(expected)
        assert fit["status"] == ("ok" if expected == 8e5 else "refused_bound_pinned")


def test_short_effective_slice_anchors_the_offset_without_swallowing_the_smallest_knee():
    hill = dict(alpha=0.7, n_50=10, k=2)
    rows = [dict(M=m, n=128, P_sat=80_000 + 2000 * m, se_ln_p_sat=0.03) for m in (8, 16, 32, 64)]
    rows[-1]["P_sat"] *= 1.02  # A small upward fluctuation at the last measurement.
    free = law.fit_inter_cluster_slice_power_law(rows, hill_params=hill)
    assert free["alpha_at_upper_bound"] and free["P_0"] > 75_000
    for scale in (24_000, 100_000):
        fit = law.fit_inter_cluster_slice_power_law(rows, hill_params=dict(hill, K_global_over_c=scale))
        assert fit["status"] == "ok" and fit["P_0"] == min(scale, 48_000)
        assert 0.3 < fit["alpha_hat"] < 0.7
        assert "P_0" not in fit["uncertainty"]
    intra = law.fit_intra_cluster_slice_hill(rows[:1], hill_params=hill)
    assert intra["n_eff"] == pytest.approx([law.effective_depth(128, 8, **hill)])


@pytest.mark.parametrize("form", ["hill", "logarithmic"])
def test_clustered_law_uses_singleton_curve_for_fit_and_blind_prediction(form):
    curve = law.build_empirical_global_curve([dict(status="ok", M=m, P_star_global=3e4 * math.sqrt(m))
                                             for m in (8, 256)])

    def point(m, n):
        if form == "hill":
            share = law._hill_share(law.effective_depth(n, m, 0.75, n_50=20, k=1.6), 20, 1.6)
        else:
            share = math.log(n) / (math.log(n) + 3)
        p = 3e4 * math.sqrt(m) + 5e4 * (m * share)**0.75
        return dict(P_sat=p, se_ln_p_sat=0.02, cluster_counts={str(n): m})

    rows = [point(m, n) for m in (16, 64, 256) for n in (1, 4, 16, 256)]
    fit = law.fit_clustered_scaling_law(rows, form, empirical_global_curve=curve)
    assert fit["status"] == "ok" and fit["empirical_global_curve"] == curve
    assert fit["alpha_hat"] == pytest.approx(0.75) and fit["r2_log"] == pytest.approx(1)
    assert "P_global" not in fit["parameters"] and "P_global" not in fit["uncertainty"]
    assert law.predict_blind_p_sat(fit, {"1": 512}) == pytest.approx(3e4 * math.sqrt(512))
    expected = point(32, 8)["P_sat"] + 3e4 * (8 - math.sqrt(32))
    assert law.predict_blind_p_sat(fit, {"1": 32, "8": 32}, empirical_global_curve=curve) == pytest.approx(expected)


def test_empirical_slice_caps_each_raw_width_before_fitting_effective_cluster_gain():
    from matplotlib.figure import Figure

    from scripts.capacity_scaling.plot_scaling_grids import plot_slice

    curve = law.build_empirical_global_curve([dict(status="ok", M=m, P_star_global=1e4 * m)
                                             for m in (8, 128)])
    hill = dict(alpha=0.7, n_50=16, k=2)
    widths = [8, 16, 32, 64, 128]
    rows = []
    for m in widths:
        row = dict(M=m, n=8, se_ln_p_sat=0.01, status="ok")
        gain = 8e4 * law.effective_clusters(row, **hill)**0.5
        rows.append(dict(row, P_sat=gain + min(1e4 * m, gain)))
    fit = law.fit_inter_cluster_slice_power_law(rows, hill_params=hill, empirical_global_curve=curve)
    assert fit["P_0"] == pytest.approx([min(1e4 * r["M"], r["P_sat"] / 2) for r in rows])
    assert "P_0" not in fit["uncertainty"]
    assert fit["alpha_hat"] == pytest.approx(0.5) and fit["ols_slope_shifted"] == pytest.approx(0.5)
    assert fit["predictions"] == pytest.approx([r["P_sat"] for r in rows])
    ax = Figure().subplots()
    plot_slice(ax, rows, widths, "M", fit, hill_params=hill)
    assert ax.lines[-1].get_ydata() == pytest.approx(fit["predictions"])
    raw = law.fit_inter_cluster_slice_power_law(rows, empirical_global_curve=curve)
    assert raw["P_0"] == fit["P_0"]
    fixed = law.fit_inter_cluster_slice_power_law(rows, empirical_global_curve=curve, p_global_fixed=1e4)
    assert fixed["P_0"] == 1e4


def test_inter_cluster_slice_aligns_unsaturated_rows_onto_effective_clusters():
    hill = dict(alpha=0.5, n_50=200.0, k=3.0)
    widths = (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
    n = 16
    rows = []
    for m in widths:
        meff = law.effective_clusters(dict(M=m, n=n), **hill)
        rows.append(
            dict(
                M=m,
                n=n,
                D=max(m * n * 384, 1_000_000),
                cluster_counts={str(n): m},
                P_sat=5e4 + 1e5 * max(meff, 1e-3) ** 0.5,
                se_ln_p_sat=0.01,
            )
        )
    # Single-source helper consistency across histogram and (M, n) fallback, and singleton zero.
    assert law.effective_clusters(rows[-1], **hill) == pytest.approx(
        law.effective_clusters(dict(M=2048, n=n), **hill)
    )
    assert law.effective_clusters(dict(M=64, n=1, cluster_counts={"1": 64}), **hill) == 0.0
    assert law.effective_clusters(dict(M=64, n=1), **hill) == 0.0
    seeded = dict(cluster_counts_by_seed=[{"1": 4, "16": 60}, {"1": 8, "16": 56}])
    assert law.effective_clusters(seeded, **hill) == pytest.approx(
        law.effective_clusters(dict(M=58, n=16), **hill)
    )

    raw_fit = law.fit_inter_cluster_slice_power_law(rows)
    assert raw_fit["x_axis"] == "M" and raw_fit["n_points"] == len(rows)
    assert raw_fit["alpha_hat"] > 0.75

    meff_fit = law.fit_inter_cluster_slice_power_law(rows, hill_params=hill)
    assert meff_fit["status"] == "ok"
    assert meff_fit["x_axis"] == "M_eff"
    assert meff_fit["hill_params"] == hill
    assert all(v >= 1.0 for v in meff_fit["M_eff"])
    assert meff_fit["n_points"] == len(meff_fit["M"]) == len(meff_fit["M_eff"]) == len(meff_fit["predictions"])
    assert meff_fit["n_points"] < len(rows)
    assert meff_fit["alpha_hat"] == pytest.approx(0.5, abs=1e-3)
    assert meff_fit["P_0"] == pytest.approx(5e4, rel=1e-2)
    assert meff_fit["r2_log"] == pytest.approx(1.0, abs=1e-5)

    # Fewer than 4 points clearing M_eff >= 1.0 refuses cleanly with metadata intact.
    sparse = law.fit_inter_cluster_slice_power_law(rows[:4], hill_params=hill)
    assert sparse["status"] == "refused_insufficient_data"
    assert sparse["predictions"] is None
    assert sparse["x_axis"] == "M_eff" and sparse["hill_params"] == hill
    assert sparse["n_points"] == len(sparse["M"]) == len(sparse["M_eff"]) == 2


@pytest.mark.parametrize("collapse_status", ["ok", "refused_bound_pinned", "refused_unidentified"])
def test_study_fits_forwards_hill_params_for_ok_and_bound_pinned_collapse(monkeypatch, collapse_status):
    from scripts.capacity_scaling import analyze_capacity_scaling as analyzer

    hill = dict(alpha=0.5, n_50=200.0, k=3.0)
    widths = (32, 64, 128, 256, 512, 1024, 2048)
    grid = dict(breadth_depths=[16], depth_widths=[128])
    items = []
    for m in widths:
        meff = law.effective_clusters(dict(M=m, n=16), **hill)
        items.append(
            dict(
                dataset=f"M{m}_n16",
                M=m,
                n=16,
                D=2_000_000,
                breadth=True,
                depth=m == 128,
                role="calibration",
                status="ok",
                cluster_counts={"16": m},
                rungs=ladder(),
                se_ln_p_sat=0.01,
                P_sat=5e4 + 1e5 * meff**0.5,
            )
        )
    collapse = dict(status=collapse_status, params=dict(K_global_over_c=5e4, w=0.2, **hill))
    monkeypatch.setattr(
        analyzer, "compare_capacity_surfaces", lambda *args, **kwargs: dict(clustered_hill=dict(collapse=collapse))
    )
    fits = analyzer.study_fits(items, dict(grid=grid))
    inter = fits["inter_cluster"][16]
    if collapse_status in ("ok", "refused_bound_pinned"):
        assert inter["x_axis"] == "M_eff"
        assert inter["hill_params"] == hill
        assert inter["status"] == "ok"
        assert inter["alpha_hat"] == pytest.approx(0.5, abs=1e-3)
        assert fits["intra_cluster"][128]["alpha"] == 0.5
    else:
        assert inter["x_axis"] == "M"
        assert "M_eff" not in inter
        assert fits["intra_cluster"][128]["alpha"] == 1.0


def test_weighted_slices_and_joint_uncertainty():
    def point(m, n):
        s = (n - 1) ** 1.3 / ((n - 1) ** 1.3 + 15**1.3)
        return dict(M=m, n=n, P_sat=1e5 + 4e4 * (m * s) ** 0.8, se_ln_p_sat=0.01, cluster_counts=[n] * m)

    breadth = [point(m, 96) for m in (16, 32, 64, 128, 256, 512)]
    for fixed in (None, 1e5):
        fit = law.fit_inter_cluster_slice_power_law(breadth, p_global_fixed=fixed)
        assert fit["status"] == "ok" and fit["r2_log"] == pytest.approx(1)
        assert fit["alpha_hat"] == pytest.approx(0.8)
        assert fit["ols_slope_raw"] < fit["ols_slope_shifted"] == pytest.approx(0.8)
        assert fit["alpha_ci95"][0] < 0.8 < fit["alpha_ci95"][1] <= 1
        assert fit["predictions"] == pytest.approx([r["P_sat"] for r in breadth])
        steep = [dict(r, P_sat=1e5 + 4e4 * r["M"]**1.11) for r in breadth]
        ceiling = law.fit_inter_cluster_slice_power_law(steep, p_global_fixed=fixed)
        assert ceiling["status"] == "ok" and ceiling["alpha_at_upper_bound"]
        if fixed is None:
            assert ceiling["P_0"] < 1
        assert ceiling["alpha_hat"] == pytest.approx(1) and ceiling["alpha_ci95"][1] == 1
        assert ceiling["predictions"] == pytest.approx(
            [ceiling["P_0"] + ceiling["B"] * r["M"] for r in breadth])
    depth = [point(64, n) for n in (1, 8, 16, 32, 64, 128, 256, 512)]
    pooled = []
    for row in breadth + depth:
        t = (law.effective_depth(row["n"], row["M"], 0.8, n_50=16, k=1.3) - 1)**1.3
        pooled.append(dict(row, P_sat=1e5 + 4e4 * (row["M"] * t / (t + 15**1.3))**0.8))
    excluded = dict(pooled[0], D=999_999, P_sat=1, arch="other")
    joint = law.fit_clustered_scaling_law([excluded, *pooled])
    assert len(joint["predictions"]) == len(pooled)
    assert joint["alpha_hat"] == pytest.approx(0.8) and joint["alpha_se"] > 0
    assert set(joint["uncertainty"]) == set(joint["parameters"])
    for row in depth:
        t = (row["n"] - 1) ** 1.3
        row["P_sat"] = 1e5 + 4e6 * t / (t + 15**1.3)
    for rows in (depth, depth[1:]):
        fit = law.fit_intra_cluster_slice_hill(rows)
        assert fit["n_half"] == pytest.approx(16)
        assert fit["gamma"] == pytest.approx(1.3)
        lo, hi = fit["uncertainty"]["n_half"]["ci95"]
        assert lo < 16 < hi
        assert fit["r2_log"] == pytest.approx(1)
    assert law.fit_inter_cluster_slice_power_law(breadth[:3])["status"] == "refused_insufficient_data"
    with pytest.raises(ValueError, match="fixed"):
        law.fit_intra_cluster_slice_hill(breadth)


def test_mdl_tracking_triplets():
    rows, truth = [], {}
    for m in (16, 32, 64, 128):
        for a in (0.5, 0.7, 1.0):
            k = 1e4 * m**a
            truth[a, m, 96] = dict(
                K_reuse_true_bits=k, K_cluster_true_bits=k - 100, delta_h_reuse_star=1.73
            )
            rows.append(
                dict(
                    alpha=a,
                    M=m,
                    n=96,
                    D=m * 96 * 256,
                    P_sat=k / 0.25,
                    se_ln_p_sat=0.02,
                    delta_h_reuse_max=1,
                )
            )
    result = law.evaluate_synthetic_mdl_tracking(rows, truth)
    stats = result["global_fit"]
    assert stats["beta_K"] == pytest.approx(1)
    assert stats["rho"] == pytest.approx(1)
    assert stats["c_eff_bits_per_param"]["cv"] == 0
    assert result["by_alpha"]["0.7"]["c_eff_bits_per_param"]["mean"] == 0.25
    assert result["monotonic_fraction"] == 1 and result["n_triplets"] == 4
    assert all(t["P_ratio"] == t["K_ratio"] for t in result["triplets"])
    rows[0]["P_sat"] = rows[1]["P_sat"]
    assert law.evaluate_synthetic_mdl_tracking(rows, truth)["monotonic_fraction"] == 0.75
    for row in rows:
        row["saturation_true"] = 0.5
    law.annotate_ignition_regimes(rows, {0.5: dict(alpha=0.7, n_50=240, k=1.5)})
    result = law.evaluate_synthetic_mdl_tracking(rows, truth)
    assert [t["all_post_ignition"] for t in result["triplets"]] == [False, True, True, True]
    assert result["n_post_ignition_triplets"] == 3
    assert result["post_ignition_monotonic_fraction"] == 1 and result["monotonic_fraction"] == 0.75
    first, second = result["cells"][:2]
    assert first["n_eff_analytical"] == pytest.approx(1 + 95 * 16**0.5)
    assert first["n_eff_empirical"] == pytest.approx(96 + (16**0.3 - 1) * 95 / (1 + (95/239)**1.5)**(1/1.5))
    assert second["saturation_empirical"] is second["sub_ignition_reason"] is None
    rows[0]["D"] += 1
    with pytest.raises(ValueError, match="unequal"):
        law.evaluate_synthetic_mdl_tracking(rows, truth)


def test_ignition_matches_prior_to_measured_seeds_and_ignores_refused_hill():
    from scripts.capacity_scaling import analyze_capacity_scaling as analyzer

    key = (0.5, 64, 32)
    row = dict(alpha=0.5, M=64, n=32, D=1_000_000, seed_indices=[0, 1])
    truth = {key: {i: dict(D_tokens=row["D"], distinct_motif_tables=count, archetype_prior_bits=100,
                           K_cluster_true_bits=count * 90, K_reuse_true_bits=count * 90 + 300, delta_h_reuse_star=1)
                   for i, count in enumerate((8, 12, 16))}}
    collapse = dict(status="refused_unidentified", params=dict(alpha=1, n_50=100, k=1))
    fits = {"0.5": dict(continuous=dict(clustered_hill=dict(collapse=collapse)))}
    analyzer.annotate_synthetic_cells([row], analyzer.average_truth(truth, [row]), fits)
    assert row["K_cluster_true_bits"] == 900 and row["saturation_true"] == pytest.approx(0.9)
    assert row["ignition_regime"] == "post_ignition" and row["sub_ignition_reason"] is None
    assert row["n_eff_empirical"] is row["saturation_empirical"] is None


def test_synthetic_staging_records_paired_draws_and_reuses_completed_cells(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.capacity_scaling import stage_clustered_benchmarks as staging
    from src.infosd.capacity_scaling.data import load_archive
    from src.infosd.capacity_scaling.study import load_config

    config = load_config()
    for section in ("ignition_gate", "gate2_pilot", "moe_sweep", "global_rulebook_dial"):
        config.pop(section)
    config.update(data_root=str(tmp_path), alphas=[0.5])
    config["grid"] = dict(breadth_depths=[4], depth_widths=[8],
                          breadth=dict(coarse_anchor=[8], fine_fill=[]),
                          depth=dict(coarse_anchor=[4], fine_fill=[]))
    used_seeds = []

    class Solver:
        def __init__(self, ham, device):
            self.seed, self.seq_len = ham.config.master_seed, ham.config.seq_len

        def sample_equilibrium_sequences(self, ids, *, seed, batch_size):
            used_seeds.append((self.seed, seed))
            return np.random.default_rng([self.seed, seed]).integers(0, 20, (len(ids), self.seq_len), dtype=np.uint8)

    def hamiltonian(cfg, *, n_families, n_seen_families, device):
        return SimpleNamespace(config=cfg, motif_table_ids=np.arange(n_seen_families),
                               site_fields=np.arange(n_families))

    monkeypatch.setattr(staging, "ExactBlockTreeSolver", Solver)
    monkeypatch.setattr(staging, "build_synthetic_hamiltonian", hamiltonian)
    assert staging.stage_synthetic(config) == {}
    assert not used_seeds and not list(tmp_path.rglob("*.npz"))
    inventory = staging.stage_synthetic(config, min_tokens=0)
    name = next(iter(inventory))
    seqs = [load_archive(tmp_path / f"seed_{i}" / name / "train.npz").sequences() for i in range(3)]
    assert len(set.intersection(*seqs)) == 0
    assert all(len(sequences) == 32 for sequences in seqs)
    assert set(inventory[name].values()) == {8 * 4 * 384}
    assert {seed for seed, _ in used_seeds} == {config["seed"] + i for i in range(3)}
    count = len(used_seeds)
    assert staging.stage_synthetic(config) == inventory
    assert len(used_seeds) == count
    # New cells never rewrite a published training set or its holdouts.
    existing = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.npz")}
    expanded = dict(config, grid=dict(config["grid"], breadth_depths=[4, 12, 384, 512], depth_widths=[4]))
    staged = staging.stage_synthetic(expanded)
    assert set(staged) == {name, "synthetic_benchmark_alpha_0p5_M8_n384", "synthetic_benchmark_alpha_0p5_M8_n512"}
    assert used_seeds[count:] == [
        (config["seed"] + i, int(np.random.SeedSequence([config["seed"], i, 8, n]).generate_state(1)[0]))
        for i in range(3) for n in (384, 512)
    ]
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in existing.items())
    count = len(used_seeds)
    assert staging.stage_synthetic(expanded) == staged
    assert len(used_seeds) == count
    # Moving the fitted width leaves every archive byte unchanged on regeneration.
    replay = tmp_path / "replay"
    staging.stage_synthetic(dict(expanded, data_root=str(replay)), cells=["M8_n4"], min_tokens=0)
    assert all(p.read_bytes() == (replay / p.relative_to(tmp_path)).read_bytes() for p in existing)
    # A wave that names its seeds stages only them, and --cells narrows the cells.
    pilot = dict(config, data_root=str(tmp_path / "pilot"), alphas=[1.0],
                 gate2_pilot=dict(alpha=1.0, seed_indices=[0], cells=["M8_n4"]))
    assert staging.stage_synthetic(pilot, wave="gate2_pilot", min_tokens=0) == {
        "synthetic_benchmark_alpha_1_M8_n4": {"0": 8 * 4 * 384},
    }
    assert not (tmp_path / "pilot" / "seed_1").exists()
    with pytest.raises(ValueError, match="No cell matches"):
        staging.stage_synthetic(pilot, cells=["M16_n4"])
    with pytest.raises(ValueError, match="Pilot cells outside the grid"):
        staging.stage_synthetic(dict(pilot, gate2_pilot=dict(alpha=1.0, cells=["M64_n128"])))


def test_domain_staging_rejects_obsolete_inputs_and_truth(tmp_path):
    from scripts.capacity_scaling.analyze_capacity_scaling import load_truth
    from scripts.capacity_scaling.stage_clustered_benchmarks import stage_synthetic
    from src.infosd.capacity_scaling.staging import staging_lock
    from src.infosd.core.io import write_json_with_sha256
    from src.infosd.synthetic_pool.hamiltonian import HamiltonianConfig

    pool = HamiltonianConfig.coherent_domains(1.0)
    config = dict(load_config(), data_root=str(tmp_path))
    with staging_lock(tmp_path, config):
        pass
    with pytest.raises(ValueError, match="Staging inputs"):
        stage_synthetic(config, wave="ignition_gate")

    path = tmp_path / "truth.json"
    row = dict(alpha=1, M=16, n=64, source="synthetic_domain")
    write_json_with_sha256(path, dict(cells=[row]))
    with pytest.raises(ValueError, match="archetype"):
        load_truth(path)
    row.update(archetype_prior_bits=pool.domain_prior_bits)
    write_json_with_sha256(path, dict(cells=[row]))
    with pytest.raises(ValueError, match="archetype"):
        load_truth(path)
    row.update(contact_mode=pool.contact_mode)
    write_json_with_sha256(path, dict(cells=[row]))
    assert load_truth(path)[1, 16, 64][0] == row
