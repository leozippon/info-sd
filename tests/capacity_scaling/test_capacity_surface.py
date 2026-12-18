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
            P_sat=k,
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
        assert np.subtract(pred["L_H_cal_hat"], t["L_inf"]) == pytest.approx([0.02, 0.005])
        assert 0 <= t["regret_bits_per_res"] < 0.3
        assert t["dataset"] not in fit["collapse"]["L_inf"]
    with pytest.raises(ValueError, match="calibration"):
        law.fit_continuous_capacity_surface(train + [dict(targets[0], role="blind")])
    with pytest.raises(ValueError, match="multiplicities"):
        law.fit_continuous_capacity_surface([dict(train[0], cluster_counts=[0]), *train[1:]])
    with pytest.raises(ValueError, match="surface"):
        law.fit_continuous_capacity_surface(train, form="invalid")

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
