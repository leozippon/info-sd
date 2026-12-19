import math

import numpy as np
import pytest

from src.infosd.capacity_scaling import scaling_law as law


@pytest.mark.parametrize("unseen_decay", [False, True])
def test_surface_blind_scale_and_curve(unseen_decay):
    # The unseen-family loss is either flat in P or falls from L_F0 to its width-dependent floor.
    planted = dict(P_global=42000, A=82000, alpha=0.74, n_half=21, gamma=1.55, L_0=4.22, tau=0.48, kappa=2.1)

    def dataset(name, counts):
        d = sum(counts) * 180
        t = (np.array(counts) - 1) ** 1.55
        share = t / (t + 20**1.55)
        k = 42000 + 82000 * sum(share)**0.74
        breadth = sum(counts)**2 / sum(n**2 for n in counts)
        blind_floor = 3.65 + 0.37 / (1 + breadth / 45)
        evaluated = share[np.array(counts) > 1]
        remote = 0.25 * sum(share)**2 / (45**2 + sum(share)**2)
        level = blind_floor - 0.78 * (evaluated.mean() if len(evaluated) else 0) - remote
        denom = math.log1p((k / 1e4)**(1 / 0.48))
        rungs = [
            dict(
                P_total=p,
                L_F_cal=blind_floor + (4.26 - blind_floor) * law._phi(math.log(p), 3e5, 0.6) * unseen_decay,
                SE=0.002,
                L_H_cal=4.22 - (4.22 - level) * (1 - math.log1p((k / p)**(1 / 0.48)) / denom)**2.1,
            )
            for p in np.geomspace(10000, 1e9, 11)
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

    train = [dataset(f"M{m}_n{n}", [n] * m) for m in (8, 32, 128, 512, 2048) for n in (1, 4, 16, 64, 128, 512)]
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
        dict(planted, L_global_inf=3.65, g_M=0.37, M_0=45, g_cluster=0.78, g_remote=0.25), rel=1e-5
    )
    assert fit["collapse"]["params"] == pytest.approx(planted, rel=1e-5)
    # The bracket holds the planted asymptote strictly inside: below the lowest measured floor and above
    # the asymptote extrapolated at the slowest admitted width decay.
    anchor = fit["global_loss_anchor"]
    # The fitted transition is resolved even below half the log spacing of this grid.
    assert 0.35 < fit["joint"]["params"]["tau"] < 0.5 * math.log(1e5) / 10
    for key, value in fit["joint"]["params"].items():
        lo, hi = fit["joint"]["uncertainty"][key]["ci95"]
        assert lo <= value <= hi
    assert anchor["lower"] < 3.65 < anchor["upper"] == pytest.approx(3.65 + 0.37 / (1 + 2048 / 45))
    assert anchor["nu_F"] == law.NU_F_MIN and anchor["n_widths"] == 5
    assert "P_F" not in anchor and "tau_F" not in anchor
    # A rebounding tail after the lowest unseen-family loss is homolog overfitting and leaves the bracket unchanged.
    rebound = [dict(item, rungs=item["rungs"] + [dict(item["rungs"][-1], P_total=2e9, L_F_cal=4.3)]) for item in train]
    widths = [len(item["cluster_counts"]) for item in train]
    assert law._global_loss_bracket([item["rungs"] for item in rebound], widths) == pytest.approx(anchor)
    few_widths = [item for item in no_tokens if len(item["cluster_counts"]) > 32]
    assert "global_loss_anchor" not in law.fit_continuous_capacity_surface(few_widths)
    assert fit["joint"]["params"]["P_global"] > law.P_MIN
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


def test_surface_pools_seed_variance_once_and_preserves_observed_envelope():
    fold, seed = 0.0018, 0.03
    rows = [dict(P_total=1e5, L_H_cal=4.0, n_seeds=1, SE_3=fold)]
    rows.extend(dict(P_total=p, L_H_cal=3.9, n_seeds=3, SEM=sd / math.sqrt(3),
                     SE_3=math.hypot(fold, sd) / math.sqrt(3))
                for p, sd in zip((2e5, 4e5, 8e5), (0.0, seed, 0.2)))
    variance = law._seed_variance([rows])
    assert variance == pytest.approx(seed**2)
    _, _, env, sigma = law._surface_rows(rows, variance)
    assert env == pytest.approx(law._surface_rows(rows)[2])
    assert sigma**2 - 0.001**2 == pytest.approx([
        fold**2 + seed**2, (fold**2 + seed**2) / 3, (fold**2 + seed**2) / 3, (fold**2 + 0.2**2) / 3,
    ])
    assert law._seed_variance([rows[:1]]) == 0


def test_surface_separates_total_demand_from_evaluated_cluster_gain():
    params = dict(P_global=1e5, A=1e4, alpha=0.8, n_half=21, gamma=1, L_0=4.2,
                  L_global_inf=3.85, M_0=100, g_M=0.2, g_cluster=0.7, g_remote=0.3)
    counts = [{"1": 50}, {"1": 50, "21": 2, "201": 1}, {"21": 100}, {"21": 10000}]
    inputs = law._surface_inputs([dict(cluster_counts=c) for c in counts], "clustered_hill")
    scale, floor = law._surface_scales(params, inputs)
    effective = np.array([0, 1 + 10 / 11, 50, 5000])
    assert scale == pytest.approx(1e5 + 1e4 * effective**0.8)
    mean = np.array([0, effective[1] / 3, 0.5, 0.5])
    width = np.array([50, (50 + 42 + 201)**2 / (50 + 2 * 21**2 + 201**2), 100, 10000])
    assert law._training_breadth(*inputs) == pytest.approx(width)
    remote = 0.3 * effective**2 / (100**2 + effective**2)
    assert floor == pytest.approx(3.85 + 0.2 / (1 + width / 100) - 0.7 * mean - remote)
    assert 3.85 - 0.35 - 0.3 < floor[-1] < floor[-2]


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
    from src.infosd.synthetic_pool.hamiltonian import HamiltonianConfig

    prior, length = (getattr(HamiltonianConfig.coherent_domains(1.0), key) for key in ("domain_prior_bits", "seq_len"))
    config = dict(load_config(), data_root=str(tmp_path), alphas=[1.0])
    for section in ("ignition_gate", "gate2_pilot"):
        config.pop(section)
    config["moe_sweep"] = dict(config["moe_sweep"], anchors={"M8_n32": "rung1"})
    config["grid"] = dict(breadth_depths=[32], depth_widths=[16],
                          breadth=dict(coarse_anchor=[8, 32, 128], fine_fill=[]),
                          depth=dict(coarse_anchor=[1, 8], fine_fill=[]))
    receipts, truth = [], {}
    for cell in study_cells(config):
        m, n = cell["M"], cell["n"]
        s = {1: 0.0, 8: 0.3, 32: 0.8}[n]
        k = 4 * m * prior * s
        scale, level = 5e4 + k / 0.03, 3.9 - 1.1 * s
        truth[1.0, m, n] = {0: dict(D_tokens=m * n * length, K_cluster_true_bits=k, K_reuse_true_bits=k + 80,
                                    delta_h_reuse_star=1.4, distinct_motif_tables=4 * m,
                                    archetype_prior_bits=prior)}
        receipts.extend(
            dict(dataset=cell["name"], arch=config["arch"], objective=config["objective"], rung=f"rung{i}",
                 P_total=p, D=m * n * length, seed=config["seed"], cluster_counts=[n] * m, SE_3=0.002, L_F_cal=4.1,
                 L_T=2.0, L_H_cal=level + (4.2 - level) * law._phi(np.log(p), scale, 0.45),
                 config=dict(role="calibration"))
            for i, p in enumerate(np.geomspace(5.6e4, 4e6, 10))
        )
    # Fixed-active expert receipts on the anchor stay out of the dense ladder and feed the sweep table.
    anchor = next(r for r in receipts if r["dataset"].endswith("M8_n32") and r["rung"] == "rung1")
    for experts in config["moe_sweep"]["n_experts"]:
        receipts.append(dict(
            anchor, arch="sparse_moe", P_total=anchor["P_total"] + (experts - 2) * 3e5, P_active=anchor["P_total"],
            L_H_cal=anchor["L_H_cal"] - 0.01 * experts, config=dict(role="calibration", model=dict(n_experts=experts)),
        ))
    summary = analyze(receipts, config=config, truth=truth, bootstrap_draws=25)
    statuses = {row["dataset"]: row["status"] for row in summary["saturation"]}
    assert "refused_unsaturated" in statuses.values() and len(statuses) == 5
    sweep, = summary["moe_sweep"]
    assert sweep["dataset"] == anchor["dataset"] and sweep["n_experts"] == [2, 4, 8, 16, 32, 64]
    # The anchor's dense ladder stops below its knee here, so there is no matched scale to exchange against.
    assert statuses[anchor["dataset"]] == "refused_unsaturated" and sweep["status"] == "refused_no_dense_matched_scale"
    assert any(row.get("dataset") == anchor["dataset"] for row in summary["moe_sweep"])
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


def test_routed_capacity_ratio_is_the_iso_loss_exchange_rate():
    scale, level, ratio = 3e6, 3.2, 0.35

    def loss(p):
        return level + (4.2 - level) * law._phi(np.log(p), scale, 0.4)

    dense = [dict(P_total=p, L_H_cal=loss(p)) for p in np.geomspace(5e4, 4e8, 40)]
    active = 4e5

    def sweep(top):
        return [dict(P_total=active + routed, P_active=active, L_H_cal=loss(active + ratio * routed))
                for routed in np.r_[0, np.geomspace(1e5, top, 40)]]

    fit = law.estimate_routed_capacity_ratio(dense, sweep(1e8), scale)
    assert fit["status"] == "ok" and fit["L_iso"] == pytest.approx(loss(scale), abs=1e-3)
    assert fit["c2_over_c1"] == pytest.approx(ratio, rel=0.02)
    assert fit["P_2_star"] == pytest.approx((scale - active) / ratio, rel=0.02)
    # A sweep that stops short of the dense loss bounds the ratio from above.
    short = law.estimate_routed_capacity_ratio(dense, sweep(2e6), scale)
    assert short["status"] == "censored" and "c2_over_c1" not in short
    assert short["c2_over_c1_upper_bound"] == pytest.approx((scale - active) / 2e6) and (scale - active) / 2e6 > ratio
    assert law.estimate_routed_capacity_ratio(dense, sweep(1e8), active / 2)["status"] == "refused_base_not_undercapacity"
    assert law.estimate_routed_capacity_ratio(dense, sweep(1e8), None)["status"] == "refused_no_dense_matched_scale"
    assert law.estimate_routed_capacity_ratio(dense, sweep(1e8), 1e9)["status"] == "refused_matched_scale_outside_ladder"


def test_hill_share_is_overflow_safe_and_zero_for_singletons():
    n = np.array([1.0, 2.0, 21.0, 512.0, 1e12])
    for gamma in (0.05, 1.5, 16.0):
        t = (n - 1) ** gamma
        np.testing.assert_allclose(law._hill_share(n, 21.0, gamma), t / (t + 20.0**gamma), rtol=1e-12, atol=1e-300)
    with np.errstate(all="raise"):
        share = law._hill_share(np.array([1.0, 1e300]), 1.01, 16.0)
    assert share[0] == 0 and share[1] == 1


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
