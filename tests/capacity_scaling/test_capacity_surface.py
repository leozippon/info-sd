import math

import numpy as np
import pytest

from src.infosd.capacity_scaling import scaling_law as law


def test_surface_blind_scale_and_curve():
    planted = dict(P_global=42000, A=82000, alpha=0.74, n_half=21, gamma=1.55, L_0=4.22, tau=0.48)

    def dataset(name, counts):
        d = sum(counts) * 180
        t = (np.array(counts) - 1) ** 1.55
        share = t / (t + 20**1.55)
        k = 42000 + 82000 * sum(share)**0.74
        level = 3.65 + 0.37 / (1 + len(counts) / 45) - 0.78 * np.average(share, weights=counts)
        denom = math.log1p((k / 1e4)**(1 / 0.48))
        rungs = [
            dict(
                P_total=p,
                L_F_cal=4,
                SE=0.002,
                L_H_cal=level + (4.22 - level) * math.log1p((k / p)**(1 / 0.48)) / denom,
            )
            for p in np.geomspace(10000, 1e9, 15)
        ]
        return dict(
            dataset=name,
            D=d,
            cluster_counts=counts,
            rungs=rungs,
            status="ok",
            P_sat=k,
            L_inf=level,
        )

    train = [dataset(f"M{m}_n{n}", [n] * m) for m in (8, 32, 128, 512) for n in (1, 4, 16, 64, 128, 512)]
    targets = [
        dataset("few", [512] * 16),
        dataset("many", [8] * 1024),
        dataset("mixed", [1, 2, 16, 256] * 40),
    ]
    fits = law.compare_capacity_surfaces(train, targets)
    fit = fits["clustered_hill"]
    no_tokens = [{k: v for k, v in item.items() if k != "D"} for item in train]
    assert law.fit_continuous_capacity_surface(no_tokens) == {k: v for k, v in fit.items() if k not in ("metrics", "blind")}
    missing = dict(dataset="missing", arch="unmeasured", rungs=[
        dict(P_total=1e5, L_H_cal=None, calibration_status="refused"),
        dict(P_total=1e6, L_H_cal=3.4, status="refused"),
    ])
    assert law.fit_continuous_capacity_surface(no_tokens + [missing]) == law.fit_continuous_capacity_surface(no_tokens)
    assert not fit["joint"]["pinned"] and not fit["collapse"]["pinned"]
    assert fit["joint"]["params"] == pytest.approx(
        dict(planted, L_global_inf=3.65, g_M=0.37, M_0=45, g_cluster=0.78), rel=1e-5
    )
    assert fit["collapse"]["params"] == pytest.approx(planted, rel=1e-5)
    assert fit["metrics"]["r2"] == pytest.approx(1)
    assert fit["metrics"]["rmse"] < 1e-7 < fits["token_1d"]["metrics"]["rmse"]
    assert fit["metrics"]["mean_abs_log_error"] < 1e-6
    assert fit["metrics"]["mae"] < 1e-7
    for t in fit["blind"]:
        assert t["r2"] == pytest.approx(1)
        assert t["mae"] <= t["rmse"] < 1e-7
        assert t["P_opt_low"] < t["P_opt_high"]
        assert t["P_star_low"] < t["P_star_high"]
        info = next(item for item in targets if item["dataset"] == t["dataset"])
        pred = law.predict_capacity_surface(fit, P_total=[t["P_star_low"], t["P_star_high"]],
                                            cluster_counts=info["cluster_counts"])
        assert np.subtract(pred["L_H_cal_hat"], t["L_inf_pred"]) == pytest.approx([0.02, 0.005])
        assert t["P_star_pred"] == pytest.approx(info["P_sat"]) and t["L_inf_pred"] == pytest.approx(info["L_inf"])
        assert t["regret_status"] == "ok" and 0 <= t["regret_bits_per_res"] < 0.3
        assert t["censored_consistent"] is None
        assert t["dataset"] not in fit["collapse"]["L_inf"]
    with pytest.raises(ValueError, match="calibration"):
        law.fit_continuous_capacity_surface(train + [dict(targets[0], role="blind")])
    with pytest.raises(ValueError, match="multiplicities"):
        law.fit_continuous_capacity_surface([dict(train[0], cluster_counts=[0]), *train[1:]])
    with pytest.raises(ValueError, match="surface"):
        law.fit_continuous_capacity_surface(train, form="invalid")

def test_right_censored_blind_ladder_is_scored_by_its_whole_curve():
    def dataset(name, m, n, top=1e9):
        share = (n - 1) ** 1.5 / ((n - 1) ** 1.5 + 20**1.5)
        k = 4e4 + 8e4 * (m * share) ** 0.75
        level = 3.6 + 0.4 / (1 + m / 45) - 0.8 * share
        rungs = [dict(P_total=p, SE=0.002, L_H_cal=level + (4.2 - level) * law._phi(np.log(p), k, 0.5))
                 for p in np.geomspace(1e4, 1e9, 15) if p <= top]
        return dict(dataset=name, D=m * n * 180, cluster_counts=[n] * m, rungs=rungs, scale=k, level=level)

    train = [dataset(f"M{m}_n{n}", m, n) for m in (8, 32, 128, 512) for n in (1, 4, 16, 64, 256)]
    # The deepest blind ladder stops below its knee: its last rung is still falling.
    deep = dataset("deep", 4096, 512, top=1e6)
    top = deep["rungs"][-1]["P_total"]
    blind = [dict(deep, status="refused_unsaturated", P_sat=None, L_inf=None, P_sat_lower_bound=top),
             dict(dataset("flat", 16, 64), status="refused_bound_pinned", P_sat=None, L_inf=None)]
    fit = law.compare_capacity_surfaces(train, blind)["clustered_hill"]
    censored, unavailable = fit["blind"]
    assert deep["scale"] > 10 * top and censored["r2"] == pytest.approx(1) and censored["rmse"] < 1e-6
    assert censored["P_star_pred"] == pytest.approx(deep["scale"], rel=1e-4)
    assert censored["censored_consistent"] is True
    assert censored["censored_log_margin"] == pytest.approx(math.log(deep["scale"] / top), rel=1e-4)
    # The lowest observed loss of a falling ladder is not a loss floor, so no regret is scored.
    assert censored["min_L_H_obs"] - deep["level"] > 0.05
    assert censored["regret_status"] == "censored" and unavailable["regret_status"] == "unavailable"
    for target in fit["blind"]:
        assert "P_sat_pred" not in target
        assert all(target[key] is None for key in ("regret_bits_per_res", "L_H_obs", "optimum_bracket", "abs_log_error"))
    assert fit["metrics"]["n_regret_bits_per_res"] == 0 and fit["metrics"]["censored_consistent_fraction"] == 1
    assert fit["metrics"]["blind_rungs"] == len(deep["rungs"]) + 15 and fit["metrics"]["rmse"] < 1e-6
    # Blind predictions read the joint fit only, never the collapse scale.
    tampered = dict(fit, collapse=dict(fit["collapse"], params=dict(fit["collapse"]["params"], A=1.0)))
    features = dict(P_total=[1e5, 1e7], cluster_counts=deep["cluster_counts"])
    assert law.predict_capacity_surface(tampered, **features) == law.predict_capacity_surface(fit, **features)
    early = dict(blind[0], P_sat_lower_bound=1e3 * deep["scale"])
    late = law.compare_capacity_surfaces(train, [early])["clustered_hill"]["blind"][0]
    assert late["censored_consistent"] is False and late["censored_log_margin"] < 0


def _demand_cells(eta, noise=0.0):
    rng = np.random.default_rng(3)
    cells = []
    for alpha in (0.5, 1.0):
        for m in (8, 64, 512):
            for n, s in ((1, 0.0), (8, 0.25), (64, 0.8), (512, 1.0)):
                k = 3600 * m**alpha * s
                scale = 6e4 + (k / 0.35) ** (1 / eta)
                level = 3.9 - 1.1 * s
                # Ladders of the most demanding cells end below their matched scale.
                top = 1e6 if scale > 3e6 else 4.4e8
                rungs = [dict(P_total=p, SE=0.002, L_H_cal=level + (4.2 - level) * law._phi(np.log(p), scale, 0.45)
                              + noise * rng.normal()) for p in np.geomspace(5.6e4, 4.36e8, 12) if p <= top]
                cells.append(dict(dataset=f"alpha{alpha}_M{m}_n{n}", K_cluster_true_bits=k, saturation_true=s,
                                  rungs=rungs, scale=scale))
    return cells


def test_demand_surface_recovers_capacity_exponent_with_unsaturated_cells():
    planted = dict(P_0=6e4, c=0.35, eta=0.8, tau=0.45, L_0=4.2)
    cells = _demand_cells(0.8)
    unsaturated = [c for c in cells if c["scale"] > c["rungs"][-1]["P_total"]]
    assert len(unsaturated) >= 3
    result = law.compare_demand_capacity_surfaces(cells)
    free, linear = result["free"], result["linear"]
    assert free["status"] == "ok" and free["datasets"] == [c["dataset"] for c in cells]
    assert free["collapse"]["params"] == pytest.approx(planted, rel=1e-4)
    assert free["joint"]["params"] == pytest.approx(dict(planted, L_unsaturated=3.9, g_cluster=1.1), rel=1e-4)
    for kind in ("collapse", "joint"):
        report = free[kind]
        assert not report["pinned"] and report["r2"] == pytest.approx(1) and report["mae"] <= report["rmse"] < 1e-7
        assert report["P_star"] == pytest.approx({c["dataset"]: c["scale"] for c in cells}, rel=1e-4)
        assert set(report["uncertainty"]) == set(law.DEMAND_SURFACE_SCALES)
        for name, stats in report["uncertainty"].items():
            assert stats["se"] > 0 and stats["ci95"][0] < planted[name] < stats["ci95"][1]
        test = result["eta_test"][kind]
        assert not test["linear_within_ci95"] and test["p_linear"] < 1e-6 and test["z_linear"] < 0
        assert test["rmse_linear"] > 1e-3 > test["rmse_free"]
        assert linear[kind]["params"]["eta"] == 1 and "eta" not in linear[kind]["uncertainty"]
    assert law.fit_demand_capacity_surface(cells[:2])["status"] == "refused_insufficient_data"
    with pytest.raises(ValueError, match="saturation"):
        law.fit_demand_capacity_surface([dict(cells[0], saturation_true=1.5), *cells[1:]])


def test_linear_demand_surface_is_accepted_when_capacity_scales_linearly():
    result = law.compare_demand_capacity_surfaces(_demand_cells(1.0, noise=0.002))
    for kind in ("collapse", "joint"):
        test = result["eta_test"][kind]
        assert test["linear_within_ci95"] and abs(test["eta"] - 1) < 0.05
        report = result["linear"][kind]
        assert report["params"]["c"] == pytest.approx(0.35, rel=0.1)
        low, high = report["uncertainty"]["c"]["ci95"]
        assert low < 0.35 < high and report["rmse"] < 0.004


def test_analysis_fits_demand_surface_over_unsaturated_cells_and_writes_tables(tmp_path):
    import json

    from scripts.capacity_scaling.analyze_capacity_scaling import _is_companion, analyze, write_summaries
    from src.infosd.capacity_scaling.study import load_config, study_cells
    from src.infosd.capacity_scaling.trainer import valid_receipt
    from src.infosd.synthetic_pool.hamiltonian import DOMAIN_PRIOR_BITS

    config = dict(load_config(), data_root=str(tmp_path), alphas=[1.0])
    config.pop("ignition_gate")
    config["grid"] = dict(breadth_depths=[32], depth_widths=[16],
                          breadth=dict(coarse_anchor=[8, 32, 128], fine_fill=[]),
                          depth=dict(coarse_anchor=[1, 8], fine_fill=[]))
    receipts, truth = [], {}
    for cell in study_cells(config):
        m, n = cell["M"], cell["n"]
        s = {1: 0.0, 8: 0.3, 32: 0.8}[n]
        k = 4 * m * DOMAIN_PRIOR_BITS * s
        scale, level = 5e4 + k / 0.03, 3.9 - 1.1 * s
        truth[1.0, m, n] = {0: dict(D_tokens=m * n * 256, K_cluster_true_bits=k, K_reuse_true_bits=k + 80,
                                    delta_h_reuse_star=1.4, distinct_motif_tables=4 * m,
                                    archetype_prior_bits=DOMAIN_PRIOR_BITS)}
        receipts.extend(
            dict(dataset=cell["name"], arch=config["arch"], objective=config["objective"], rung=f"rung{i}",
                 P_total=p, D=m * n * 256, seed=config["seed"], cluster_counts=[n] * m, SE_3=0.002, L_F_cal=4.1,
                 L_T=2.0, L_H_cal=level + (4.2 - level) * law._phi(np.log(p), scale, 0.45),
                 config=dict(role="calibration"))
            for i, p in enumerate(np.geomspace(5.6e4, 4e6, 10))
        )
    summary = analyze(receipts, config=config, truth=truth, bootstrap_draws=25)
    statuses = {row["dataset"]: row["status"] for row in summary["saturation"]}
    assert "refused_unsaturated" in statuses.values() and len(statuses) == 5
    assert {"saturation", "fits", "missing_ladders", "n_receipts", "unstageable_cells", "blind_contrasts",
            "mdl_tracking"} <= summary.keys()
    assert {"L_F_cal", "L_T"} <= summary["saturation"][0]["rungs"][0].keys()
    demand = summary["demand_surface"]
    # Every cell enters the whole-curve fit, while two-step tracking keeps accepted knees only.
    assert set(demand["linear"]["datasets"]) == set(statuses)
    assert len(summary["mdl_tracking"]["cells"]) == sum(status == "ok" for status in statuses.values()) < 5
    assert demand["linear"]["collapse"]["params"]["c"] == pytest.approx(0.03, rel=1e-3)
    assert demand["eta_test"]["collapse"]["eta"] == pytest.approx(1, rel=1e-3)
    assert set(demand["by_alpha"]) == {"1.0"}
    forms = {(row["scope"], row["form"], row["fit"]) for row in summary["surface_fits"]}
    assert {("all", "true_demand_free", "collapse"), ("1.0", "true_demand_linear", "joint")} <= forms
    assert any(form == "clustered_hill" for _, form, _ in forms) and summary["blind_predictions"] == []
    write_summaries(summary, tmp_path / "out")
    for name in ("summary.json", "surface_fits.json", "surface_fits.csv", "blind_predictions.json"):
        assert valid_receipt(tmp_path / "out" / name)
    table = json.loads((tmp_path / "out" / "surface_fits.json").read_text())
    assert _is_companion(table) and table["rows"] == json.loads(json.dumps(summary["surface_fits"]))


def test_anchored_limits_and_log_slope():
    scale, tau = 1e8, 0.4
    x = np.log([law.P_MIN, 1e5, 1e6, scale, 1e18])
    anchor, left, right, knee, tail = law._phi(x, scale, tau)
    assert anchor == pytest.approx(1)
    assert (left - right) == pytest.approx(math.log(10) / math.log(scale / law.P_MIN), rel=1e-5)
    assert knee == pytest.approx(math.log(2) / math.log1p((scale / law.P_MIN)**(1 / tau)))
    assert 0 < tail < 1e-20


def test_multi_seed_measurements():
    rows = [
        dict(arch="dense_transformer", objective="mlm_15", rung="p0056k", P_total=56256,
             config=dict(seed=i), L_H_cal=3 + i * 0.01, L_T=2, L_F_cal=4, delta_h_cluster=1 - i * 0.01,
             SE_3=0.02)
        for i in range(3)
    ]
    result, = law.aggregate_multiseed_rungs(rows[::-1])
    assert result["n_seeds"] == 3 and result["seeds"] == [0, 1, 2]
    assert result["L_H_cal"] == pytest.approx(3.01)
    assert result["delta_h_cluster"] == pytest.approx(0.99)
    assert result["SE_3"] == pytest.approx(math.sqrt((0.01**2 + 0.02**2) / 3))
    with pytest.raises(ValueError, match="Duplicate seed"):
        law.aggregate_multiseed_rungs(rows + rows[:1])

def test_token_null_needs_no_clusters():
    data = []
    for d in np.geomspace(1e4, 5e8, 10):
        scale = 5e4 + 50 * d**0.65
        level = 4.3 - 0.1 * np.log(d) / (1 + np.log(d) / 16)
        rungs = [dict(P_total=p, SE_3=0.001, L_H_cal=level + (4.25 - level) * law._phi(np.log(p), scale, 0.5))
                 for p in np.geomspace(1e4, 1e8, 12)]
        data.append(dict(dataset=str(d), D=d, rungs=rungs))
    fit = law.fit_continuous_capacity_surface(data, form="token_1d")
    pred = law.predict_capacity_surface(fit, D=1e7, P_total=1e4)
    assert pred["P_star"] == pytest.approx(5e4 + 50 * 1e7**0.65)
    assert pred["L_H_cal_hat"] == pytest.approx(4.25)
    repeated = [dict(row, cluster_counts=[1] * 8) for row in data]
    assert law.fit_continuous_capacity_surface(repeated)["status"] == "refused_unidentified"


def test_shallow_gain_knee():
    rows = [dict(P_total=p, L_H_cal=law.H_0 - 0.031 + 0.031 * law._phi(np.log(p), 1e6, 0.4), SE_3=0.001)
            for p in np.geomspace(1e4, 1e8, 15)]
    fit = law.estimate_saturation_scale(rows, bootstrap_draws=25)
    assert fit["P_knee"] == pytest.approx(1e6, rel=1e-4)
    assert fit["P_sat"] == fit["P_knee"]
    assert fit["se_ln_p_sat"] < 1e-4
    assert fit["r2"] == pytest.approx(1)
    assert fit["mae"] <= fit["rmse"] < 1e-7
    assert fit["L_H_cal_hat"] == pytest.approx([r["L_H_cal"] for r in rows])
    assert fit["P_star_low"] < fit["P_sat_0.01"] < fit["P_star_high"]
    assert [fit["P_opt_low"], fit["P_opt_high"]] == fit["optimal_intervals"][0]


def test_mixed_seed_baselines_and_fold_uncertainty():
    p = np.geomspace(1e4, 1e8, 15)
    expected = 3.0 + 0.5 * law._phi(np.log(p), 1e6, 0.4)
    offsets = [-0.03, 0.01, 0.02]
    folds = [dict(L_H_test_cal=v) for v in (2.8, 3.1, 2.9)]
    rows = []
    for i, (size, loss) in enumerate(zip(p, expected)):
        shared = 6 <= i <= 8
        for s in range(3 if shared else 1):
            deviation = (7 - i) * (1 - s) * 0.006 if shared else 0
            rows.append(dict(P_total=size, L_H_cal=loss + offsets[s] + deviation, seed=s,
                             SE_3=0.002, selected_folds=folds))
    merged = law.aggregate_multiseed_rungs(rows)
    assert [r["L_H_cal"] for r in merged] == pytest.approx(expected)
    assert law.aggregate_multiseed_rungs(merged) == merged
    assert merged[7]["SE_3"] == pytest.approx(math.sqrt((np.var(offsets, ddof=1) + 0.002**2) / 3))
    with_folds = law.estimate_saturation_scale(merged, bootstrap_draws=0)
    for row in merged:
        row.pop("selected_folds", None)
    assert with_folds == law.estimate_saturation_scale(merged, bootstrap_draws=0)
    assert with_folds["P_sat"] == pytest.approx(1e6)


def test_capacity_surface_profiles_bounded_loss_floors():
    data = [
        dict(dataset=str(i), D=1e5 * i, rungs=[
            dict(P_total=p, L_H_cal=loss, SE_3=0.01) for p in np.geomspace(1e4, 1e8, 12)
        ]) for i, loss in enumerate((4.6, -0.1, 3.0), 1)
    ]
    collapse = law.fit_continuous_capacity_surface(data, form="token_1d")["collapse"]
    assert collapse["L_inf"]["1"] == pytest.approx(collapse["params"]["L_0"] - 1e-4)
    assert collapse["L_inf"]["2"] == pytest.approx(0.01)
