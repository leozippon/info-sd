import json
import math
import os

import numpy as np
import pytest

from src.infosd.capacity_scaling import scaling_law as law
from src.infosd.core.io import write_json_with_sha256


P_MIN = 1e4


def canonical_loss(p, scale, w, top, floor, p_min=P_MIN):
    return float(law.saturation_curve(p, P_star=scale, w=w, P_min=p_min, L_0=top, L_inf=floor))


def test_empirical_global_curve_uses_only_distinct_resolved_knots_and_last_subgrid_bound():
    cells = [
        dict(status="saturated_below_grid", M=m, P_sat_upper_bound=56256)
        for m in (1024, 8192, 65536)
    ]
    cells += [dict(status="ok", M=m, P_star_global=p)
              for m, p in ((0, 100), (4, math.inf), (131072, 2e6), (131072, 2e6))]
    assert law.build_empirical_global_curve(cells) is None
    cells.append(dict(status="ok", M=32768, P_star_global=5e5))
    curve = law.build_empirical_global_curve({"cells": cells})
    assert json.loads(json.dumps(curve, allow_nan=False)) == curve == law.build_empirical_global_curve(cells)
    assert curve["knots_M"] == [8192, 32768, 131072]
    assert curve["knots_P"] == [56256, 5e5, 2e6]
    assert curve["subgrid_M_max"] == 8192 and curve["subgrid_upper_bound"] == 56256
    assert curve["slope_low"] == curve["slope_high"] == pytest.approx(1)
    values = law.evaluate_empirical_global_curve(curve, np.array([1, 4096, 8192, 16384, 65536, 262144]))
    assert values == pytest.approx([1000, 28128, 56256, math.sqrt(56256 * 5e5), 1e6, 4e6])
    assert values[2] <= 56256
    assert isinstance(law.evaluate_empirical_global_curve(curve, 65536), float)
    for invalid in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError, match="positive"):
            law.evaluate_empirical_global_curve(curve, [32, invalid])
    for p, slope in [(1e4, 0), (1e8, 1.5)]:
        noisy = law.build_empirical_global_curve([dict(status="ok", M=2, P_star_global=2e4),
                                                  dict(status="ok", M=4, P_star_global=p)])
        assert noisy["slope_high"] == slope
        assert np.all(np.diff(law.evaluate_empirical_global_curve(noisy, [1, 2, 3, 4, 5])) >= 0)


def test_empirical_collapse_and_joint_count_singletons_and_reuse_curve_in_blind_scoring():
    from matplotlib.figure import Figure

    from scripts.capacity_scaling.plot_scaling_grids import plot_collapse

    curve = law.build_empirical_global_curve([dict(status="ok", M=m, P_star_global=1e4 * math.sqrt(m))
                                             for m in [4, 256]])
    with pytest.raises(ValueError, match="mutually exclusive"):
        law.fit_continuous_capacity_surface([], global_scale_prior=1e5, empirical_global_curve=curve)
    planted = dict(A_over_c=6e4, alpha=0.8, n_50=16, k=2, w=0.42)

    def cell(m, n):
        share = law._hill_share(law.effective_depth(n, m, 0.8, n_50=16, k=2), 16, 2)
        scale = 1e4 * math.sqrt(m) + 6e4 * (m * share)**0.8
        floor = 3.7 + 0.3 / (1 + m / 64) - 0.6 * share - 0.2 * (m * share)**2 / (64**2 + (m * share)**2)
        rungs = [dict(P_total=p, SE=0.002, L_H_cal=canonical_loss(p, scale, 0.42, 4.1, floor))
                 for p in np.geomspace(P_MIN, 1e9, 16)]
        return dict(dataset=f"M{m}_n{n}", M=m, n=n, D=2e6, cluster_counts={str(n): m}, rungs=rungs,
                    status="ok", P_sat=scale)

    cells = [cell(m, n) for m in (8, 64, 512) for n in (1, 4, 16, 64, 256)]
    fit = law.fit_continuous_capacity_surface(cells, empirical_global_curve=curve)
    assert fit["global_baseline_mode"] == "empirical_curve"
    assert fit["empirical_global_curve"] == curve
    for kind in ("collapse", "joint"):
        report = fit[kind]
        assert report["status"] == "ok"
        assert "K_global_over_c" not in report["params"] and "K_global_over_c" not in report["uncertainty"]
        assert {k: report["params"][k] for k in planted} == pytest.approx(planted, rel=1e-5)
    mixed = law.predict_saturation_scale(fit, cluster_counts_by_seed=[{"1": 4, "16": 8}, {"1": 12, "16": 8}])
    assert mixed == pytest.approx(cell(8, 16)["P_sat"] + 1e4 * (4 - math.sqrt(8)))
    blind = cell(1024, 8)
    surfaces = law.compare_capacity_surfaces(cells, [blind], clustered_hill=fit)
    assert surfaces["clustered_hill"]["collapse"]["r2_log_p_star"] == pytest.approx(1)
    assert surfaces["clustered_hill"]["blind"][0]["P_star_pred"] == pytest.approx(blind["P_sat"])
    assert "empirical_global_curve" not in surfaces["token_1d"]
    ax = Figure().subplots()
    plot_collapse(ax, cells, surfaces)
    line, = [line for line in ax.lines if line.get_label() == "global-baseline"]
    assert len(set(line.get_ydata())) == 3
    assert any("Empirical" in text.get_text() for text in ax.texts)


def test_plot_refreshes_scalar_summary_only_when_raw_ladders_are_available(tmp_path, monkeypatch):
    from scripts.capacity_scaling import plot_scaling_grids as plot

    monkeypatch.setattr(plot, "RESULTS", tmp_path)
    benchmark = "mmseqs_natural"
    root = tmp_path / benchmark
    write_json_with_sha256(root / plot.study.INDEX, {})
    cells = [dict(status="ok", M=m, P_star_global=m * 10) for m in (4096, 8192)]
    name = "mmseqs_natural_M4096_n1"
    summary = dict(benchmark=benchmark, n_receipts=2, saturation=[dict(dataset=name, objective="mlm_15")],
                   effective_depth_model=law.EFFECTIVE_DEPTH_MODEL,
                   fits=dict(w_shared=0.2, continuous=dict(clustered_hill={}, constant_p_star={})),
                   singleton_global_track=dict(cells=cells, w_shared=0.2, plateau_fit=dict(model="constant")))
    path = root / "summary.json"
    write_json_with_sha256(path, summary)
    assert plot.load_study(benchmark)[2] == summary
    receipt = dict(dataset=name, arch="dense_transformer", seed_idx=0, D=850000, cluster_counts={"1": 4096},
                   rung="p0056k", P_total=56256, L_F_cal=4.17, L_F_cal_se=0.007, selection_tier="F")
    directory = root / "seed_0" / name / "dense_transformer"
    ar = directory / "ar/p0056k.json"
    write_json_with_sha256(ar, dict(receipt, objective="ar"))
    stamp = path.stat().st_mtime_ns
    for timestamp in (stamp + 1, stamp - 1):
        os.utime(ar, ns=(timestamp, timestamp))
        assert plot.load_study(benchmark)[2] == summary
    primary = directory / "mlm_15/p0056k.json"
    write_json_with_sha256(primary, dict(receipt, objective="mlm_15"))
    os.utime(primary, ns=(stamp - 1, stamp - 1))
    refreshed = plot.load_study(benchmark)[2]
    assert refreshed["n_receipts"] == refreshed["singleton_ar_reference"]["n_receipts"] == 1
    assert plot.study.read_sealed_json(path) == summary


def test_sublinear_depth_pins_discrete_and_slice_hill_fits():
    rows = [
        dict(M=m, n=n, cluster_counts={str(n): m}, se_ln_p_sat=0.01,
             P_sat=5e4 + 2e4 * m * law._hill_share(n, 32, 0.6))
        for m in (16, 64, 256) for n in (1, 2, 4, 16, 64, 256)
    ]
    discrete = law.fit_clustered_scaling_law(rows)
    intra = law.fit_intra_cluster_slice_hill([row for row in rows if row["M"] == 64])
    for fit in (discrete, intra):
        assert fit["status"] == "refused_bound_pinned"
        assert fit["gamma"] == pytest.approx(1.0)


def test_cooperative_hill_bound_rejects_sublinear_shape_in_both_fits():
    cells = []
    p = np.geomspace(P_MIN, 1e9, 12)
    for m in (16, 64, 256):
        for n in (2, 4, 16, 64, 256):
            share = law._hill_share(law.effective_depth(n, m, 0.8, n_50=32, k=0.6), 32, 0.6)
            scale = 5e4 + 8e4 * (m * share)**0.8
            floor = 3.5 + 0.25 / (1 + m / 64) - 0.6 * share - 0.2 * (m * share)**2 / (64**2 + (m * share)**2)
            rungs = [dict(P_total=x, L_H_cal=canonical_loss(x, scale, 0.4, 4.1, floor), SE=0.002) for x in p]
            cells.append(dict(dataset=f"M{m}_n{n}", cluster_counts={str(n): m}, rungs=rungs))
    fit = law.fit_continuous_capacity_surface(cells, global_scale_prior=5e4)
    for kind in ("collapse", "joint"):
        assert fit[kind]["params"]["K_global_over_c"] == 5e4
        assert fit[kind]["params"]["k"] == pytest.approx(1)
        assert "k" in fit[kind]["at_bound"]


@pytest.mark.parametrize("unseen_decay", [False, True])
def test_canonical_collapse_recovers_scale_law_and_scores_blind_ladders(unseen_decay):
    # The unseen-family loss is either flat in P or falls from L_F0 to its width-dependent floor.
    planted = dict(K_global_over_c=42000, A_over_c=82000, alpha=0.74, n_50=21, k=1.55, w=0.48)

    def dataset(name, counts):
        d = 1e6 + sum(counts) * 180
        m_plus = sum(n > 1 for n in counts)
        r = np.array(counts) - 1
        donor = r / (1 + (r / 20)**1.55)**(1 / 1.55)
        borrowed = (m_plus**0.26 - 1) * (donor.sum() - donor) / max(m_plus - 1, 1)
        t = np.where(r > 0, r + borrowed, 0) ** 1.55
        share = t / (t + 20**1.55)
        scale = 42000 + 82000 * sum(share)**0.74
        breadth = sum(counts)**2 / sum(n**2 for n in counts)
        blind_floor = 3.65 + 0.37 / (1 + breadth / 45)
        evaluated = share[np.array(counts) > 1]
        remote = 0.25 * sum(share)**2 / (45**2 + sum(share)**2)
        level = blind_floor - 0.78 * (evaluated.mean() if len(evaluated) else 0) - remote
        # Every ladder starts from its own loss at the smallest rung.
        top = 4.22 - 0.1 * share.mean()
        rungs = [
            dict(
                P_total=p,
                L_F_cal=blind_floor + (4.26 - blind_floor) * law._phi(math.log(p), 3e5, 0.6, math.log(P_MIN)) * unseen_decay,
                SE=0.002,
                L_H_cal=canonical_loss(p, scale, 0.48, top, level),
            )
            for p in np.geomspace(P_MIN, 1e11, 15)
        ]
        return dict(dataset=name, D=d, cluster_counts=counts, rungs=rungs, status="ok", P_sat=scale, L_inf=level,
                    top=top)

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
    # The primary collapse has the canonical parameters only: no curvature exponent and no shared loss level.
    collapse = fit["collapse"]
    assert fit["status"] == collapse["status"] == "ok" and fit["P_min"] == pytest.approx(P_MIN)
    assert set(collapse["params"]) == set(planted) and collapse["params"] == pytest.approx(planted, rel=1e-5)
    assert not collapse["pinned"] and collapse["at_bound"] == [] and collapse["r2"] == pytest.approx(1)
    assert law.ALPHA_BOUNDS[0] > 0 and law.ALPHA_BOUNDS[1] == 1.0
    assert 0 < collapse["params"]["alpha"] <= 1.0
    for item in train:
        assert collapse["L_0"][item["dataset"]] == pytest.approx(item["top"], abs=1e-6)
        assert collapse["L_inf"][item["dataset"]] == pytest.approx(item["L_inf"], abs=1e-6)
    # The auxiliary joint fit recovers the same scale law next to its structural floor model.
    assert not fit["joint"]["pinned"]
    assert fit["joint"]["params"] == pytest.approx(
        dict(planted, L_global_inf=3.65, g_M=0.37, M_0=45, g_cluster=0.78, g_remote=0.25), rel=1e-5
    )
    # The bracket holds the planted asymptote strictly inside: below the lowest measured floor and above
    # the asymptote extrapolated at the slowest admitted width decay.
    anchor = fit["global_loss_anchor"]
    # The fitted transition is resolved even below half the log spacing of this grid.
    assert 0.35 < collapse["params"]["w"] < 0.5 * math.log(1e7) / 14
    for report in (collapse, fit["joint"]):
        for key, value in report["params"].items():
            lo, hi = report["uncertainty"][key]["ci95"]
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
    metrics = fit["metrics"]
    assert set(fits) == {"clustered_hill", "token_1d", "constant_p_star"}
    assert collapse["n_resolved_p_star"] == collapse["n_norm_cells"] == len(train)
    assert collapse["n_norm_rungs"] == fit["n_rungs"]
    for key in ("log_p_star", "norm"):
        assert collapse[f"r2_{key}"] == pytest.approx(1)
        assert collapse[f"mae_{key}"] <= collapse[f"rmse_{key}"] < 1e-6
    assert metrics["blind_r2_norm"] == pytest.approx(1) and metrics["mean_shape_r2"] == pytest.approx(1)
    assert metrics["blind_rmse_norm"] < 1e-7 < fits["token_1d"]["metrics"]["blind_rmse_norm"]
    constant = fits["constant_p_star"]
    assert set(constant["collapse"]["params"]) == {"P_star", "w"}
    fixed = law.predict_saturation_scale(constant)
    assert all(t["P_star_pred"] == fixed for t in constant["blind"])
    log_p = np.log([item["P_sat"] for item in train])
    assert constant["collapse"]["r2_log_p_star"] == pytest.approx(1 - np.mean((math.log(fixed) - log_p)**2) / log_p.var())
    from scripts.capacity_scaling.analyze_capacity_scaling import surface_tables
    surfaces, predictions = surface_tables({"continuous": fits}, None)
    for table in (predictions, [s for s in surfaces if s["fit"] == "collapse"]):
        assert {s["form"] for s in table} == set(fits)
        for row in table:
            model = fits[row["form"]]
            for metric in ("r2_norm", "r2_log_p_star", "n_norm_rungs"):
                assert row[metric] == model["collapse"][metric]
            for metric in ("blind_r2_norm", "mean_shape_r2", "mean_abs_P_star_log_error", "mean_regret_bits_per_res"):
                assert row[metric] == model["metrics"][metric]
    assert metrics["n_P_star_log_error"] == 3 and metrics["mean_abs_P_star_log_error"] < 1e-6
    assert metrics["n_regret_bits_per_res"] == 3
    for t in fit["blind"]:
        info = next(item for item in targets if item["dataset"] == t["dataset"])
        losses = [r["L_H_cal"] for r in info["rungs"]]
        # Zero free scale or width on the blind ladder: both come from calibration.
        assert t["P_star_pred"] == pytest.approx(info["P_sat"]) and t["w"] == collapse["params"]["w"]
        assert t["P_star_pred"] == law.predict_saturation_scale(fit, cluster_counts=info["cluster_counts"])
        assert t["P_min"] == P_MIN and t["L_0"] == pytest.approx(info["top"]) and t["L_inf"] == pytest.approx(info["L_inf"])
        assert t["shape_r2"] == pytest.approx(1) and t["shape_mae"] <= t["shape_rmse"] < 1e-7
        assert t["L_H_cal_hat"] == pytest.approx(losses)
        assert t["P_star_emp"] == info["P_sat"] and t["P_star_emp_lower_bound"] is None
        assert t["P_star_log_error"] == pytest.approx(0, abs=1e-6)
        assert t["P_star_log10_error"] == pytest.approx(t["P_star_log_error"] / math.log(10))
        # Regret is the measured loss at the predicted scale above the lowest measured loss.
        measured = np.interp(math.log(t["P_star_pred"]), np.log([r["P_total"] for r in info["rungs"]]), losses)
        assert t["plateau_obs"] == min(losses) and t["regret_status"] == "ok"
        assert t["regret_bits_per_res"] == pytest.approx(measured - min(losses)) and 0 < t["regret_bits_per_res"] < 0.3
        assert t["P_opt_low"] < t["P_opt_high"]
        assert t["censored_consistent"] is None
        assert t["dataset"] not in collapse["L_inf"] and t["dataset"] not in fit["datasets"]
    with pytest.raises(ValueError, match="Blind dataset in calibration"):
        law.compare_capacity_surfaces(train, train[:1])
    with pytest.raises(ValueError, match="calibration"):
        law.fit_continuous_capacity_surface(train + [dict(targets[0], role="blind")])
    with pytest.raises(ValueError, match="multiplicities"):
        law.fit_continuous_capacity_surface([dict(train[0], cluster_counts=[0]), *train[1:]])
    with pytest.raises(ValueError, match="surface"):
        law.fit_continuous_capacity_surface(train, form="invalid")


def test_blind_scores_use_only_endpoint_anchors_and_export_signed_errors(tmp_path):
    import csv
    import json

    from scripts.capacity_scaling.analyze_capacity_scaling import surface_tables, write_summaries

    params = dict(K_global_over_c=1e4, A_over_c=4e4, alpha=1, n_50=8, k=2, w=0.5)
    fit = dict(status="ok", form="clustered_hill", collapse=dict(status="ok", params=params))
    rows = [dict(P_total=p, SE=0.002, L_H_cal=y) for p, y in zip(
        (1e4, 5e4, 2e5, 1e6), (4.1, 3.9, 3.6, 3.65), strict=True
    )]
    item = dict(dataset="blind", cluster_counts=[8, 8], status="ok", P_sat=1e5, rungs=rows)
    target, _ = law._score_blind_ladder(item, fit["form"], fit)
    changed = dict(item, rungs=[rows[0], dict(rows[1], L_H_cal=4.05), *rows[2:]])
    other, _ = law._score_blind_ladder(changed, fit["form"], fit)
    assert target["L_H_cal_hat"] == other["L_H_cal_hat"] and target["shape_r2"] != other["shape_r2"]
    assert target["L_0"] == 4.1 and target["L_inf"] == 3.6
    assert target["regret_bits_per_res"] == pytest.approx(0.3)
    assert target["P_star_log_error"] == pytest.approx(math.log(0.5))
    assert target["P_star_log10_error"] == pytest.approx(math.log10(0.5))
    surfaces, predictions = surface_tables({"continuous": {fit["form"]: dict(fit, blind=[target])}}, None)
    write_summaries(dict(surface_fits=surfaces, blind_predictions=predictions), tmp_path)
    score, = json.loads((tmp_path / "surface_fits.json").read_text())["rows"][0]["blind_scores"]
    with (tmp_path / "blind_predictions.csv").open() as stream:
        row, = csv.DictReader(stream)
    for key in ("P_star_log_error", "P_star_log10_error", "regret_bits_per_res", "shape_r2", "shape_rmse"):
        assert float(row[key]) == score[key] == target[key]


@pytest.mark.parametrize("baseline", [2000, law.MIN_GLOBAL_SCALE])
def test_surface_forms_share_normalized_cells_and_score_knees_on_grid(baseline):
    def dataset(m, n):
        t = (law.effective_depth(n, m, 0.8, n_50=16, k=2) - 1) ** 2
        share = t / (t + 15**2)
        scale = baseline + 6e4 * (m * share) ** 0.8
        # The n=4 ladders drop by just 0.025, below the observed signal threshold.
        floor = 4.075 if n == 4 else 3.9 - 0.6 * share
        rungs = [dict(P_total=p, SE=0.002, L_H_cal=canonical_loss(p, scale, 0.4, 4.1, floor, 5.6e4))
                 for p in np.geomspace(5.6e4, 4.4e8, 14)]
        return dict(dataset=f"M{m}_n{n}", D=1e6 + 180 * m * n, cluster_counts=[n] * m, rungs=rungs,
                    status="refused_no_signal" if n == 4 else "ok", P_sat=None if n == 4 else max(5.6e4, scale))

    cells = [dataset(m, n) for m in (8, 64, 512) for n in (1, 4, 16, 64, 256)]
    fits = law.compare_capacity_surfaces(cells, [])
    for form in ("clustered_hill", "token_1d", "constant_p_star"):
        report = fits[form]["collapse"]
        assert report["r2_norm"] is not None
        assert (report["n_norm_cells"], report["n_norm_rungs"]) == (12, 12 * 14)
    fit = fits["clustered_hill"]
    collapse = fit["collapse"]
    # P_min anchors the loss and does not set the lower bound of the global scale.
    assert collapse["status"] == "ok" and not collapse["pinned"]
    assert collapse["params"]["K_global_over_c"] == pytest.approx(baseline, rel=1e-4)
    assert fit["P_min"] == pytest.approx(5.6e4)
    assert collapse["rmse"] < 1e-7
    assert collapse["r2_log_p_star"] == pytest.approx(1)
    assert collapse["mae_log_p_star"] <= collapse["rmse_log_p_star"] < 1e-6


def test_balanced_profile_and_normalized_scores_ignore_unresolved_amplitudes():
    cells = []
    for i, drop in enumerate((0.0, 0.01, 0.15, 1.5)):
        rows = [dict(P_total=p, SE=0.001 * (1 + j),
                     L_H_cal=canonical_loss(p, 1e6, 0.5, 4.2, 4.2 - drop) + drop * 0.01 * (j % 3))
                for j, p in enumerate(np.geomspace(P_MIN, 1e9, 15))]
        rows[-1]["L_H_cal"] += 0.1
        cells.append(dict(dataset=str(i), rungs=rows, status="ok" if i >= 2 else "refused_no_signal", P_sat=1e6))
    fit = law.fit_continuous_capacity_surface(cells, form="constant_p_star")["collapse"]
    assert fit["status"] == "ok" and fit["n_norm_cells"] == fit["n_resolved_p_star"] == 2
    assert fit["n_norm_rungs"] == 30 and fit["r2_log_p_star"] is None
    actual, expected = [], []
    for item in cells[2:]:
        rows, name = item["rungs"], item["dataset"]
        losses = np.array([r["L_H_cal"] for r in rows])
        losses[-1] = losses.min()  # Suppress the final rebound before fitting and scoring.
        sigma = np.hypot([r["SE"] for r in rows], 0.001)
        weights = 1 / (sigma**2 + (0.05 * max(0.40, losses[0] - losses.min()))**2)
        phi = law.saturation_curve([r["P_total"] for r in rows], P_min=P_MIN, L_0=1, L_inf=0, **fit["params"])
        floor, top = fit["L_inf"][name], fit["L_0"][name]
        residual = losses - floor - (top - floor) * phi
        assert weights @ residual == pytest.approx(0, abs=1e-8)
        assert (weights * phi) @ residual == pytest.approx(0, abs=1e-8)
        actual.extend((losses - losses.min()) / (losses[0] - losses.min()))
        expected.extend(phi)
    error = np.subtract(actual, expected)
    assert fit["r2_norm"] == pytest.approx(1 - np.mean(error**2) / np.var(actual))
    assert fit["rmse_norm"] == pytest.approx(np.sqrt(np.mean(error**2)))
    assert fit["mae_norm"] == pytest.approx(np.mean(np.abs(error)))


def test_surface_guard_keeps_resolved_short_ladders_and_full_unsaturated_spines():
    rows = [dict(P_total=p, SE=0.002, L_H_cal=canonical_loss(p, 1e6, 0.5, 4.2, 3.4))
            for p in np.geomspace(P_MIN, 4.36e8, 16)]
    cells = [dict(dataset=name, status=status, rungs=rows[:size], K_cluster_true_bits=i * 100, saturation_true=0.2)
             for i, (name, status, size) in enumerate((
                 ("full", "refused_unsaturated", 16), ("gate", "ok", 10), ("flat", "saturated_below_grid", 10),
                 ("short", "refused_unsaturated", 8), ("pending", "refused_insufficient_rungs", 3),
             ))]
    cells[0]["D"] = 1_000_000
    cells.extend([
        dict(cells[0], dataset="small", D=999_999),
        dict(cells[0], dataset="small_seed", D_by_seed={0: 999_999, 1: 1_000_001}),
        dict(dataset="small_rungs", rungs=[dict(r, D=999_999) for r in rows]),
    ])
    for fit in (law.fit_continuous_capacity_surface(cells, form="constant_p_star"),
                law.fit_demand_capacity_surface(cells, linear=True)):
        assert fit["datasets"] == ["full", "gate", "flat"]


def test_unfinished_checks_token_parity_without_a_ladder_status():
    rows = [dict(P_total=p, D=1.2e6, SE_3=0.018,
                 L_H_cal=canonical_loss(p, 6e5, 0.25, 4.06, 3.9, 1e5) - 0.02 * max(0, math.log(p / 1.2e6)))
            for p in np.geomspace(1e5, 4e8, 16)]
    assert not law._unfinished({}, rows, 1e9)
    assert law._unfinished({}, [dict(r, D=1e9) for r in rows], 1e9)


def test_comparison_refits_hill_when_a_partial_ladder_becomes_unsaturated():
    rows = [dict(P_total=p, SE=0.002, L_H_cal=canonical_loss(p, 1e6, 0.5, 4.2, 3.4))
            for p in np.geomspace(P_MIN, 4e8, 16)]
    cells = [dict(dataset=str(m), D=m * 1e6, cluster_counts=[8] * m, status="ok", rungs=rows[:10] if m == 1 else rows)
             for m in (1, 2, 3)]
    initial = law.fit_continuous_capacity_surface(cells)
    assert initial["datasets"] == ["1", "2", "3"]
    cells[0]["status"] = "refused_unsaturated"
    fits = law.compare_capacity_surfaces(cells, [], clustered_hill=initial)
    assert all(fit["datasets"] == ["2", "3"] and fit["status"] == "refused_insufficient_data"
               for fit in fits.values())


def test_token_exponent_and_global_scale_bounds():
    cells = []
    for d in np.geomspace(1e6, 1e9, 10):
        scale = 2000 + 0.2 * (d / 1000)**1.1
        rows = [dict(P_total=p, SE=0.001, L_H_cal=canonical_loss(p, scale, 0.5, 4.2, 3.4))
                for p in np.geomspace(P_MIN, 1e8, 16)]
        cells.append(dict(dataset=str(d), D=d, rungs=rows, K_cluster_true_bits=scale - 2000, saturation_true=0.5))
    token = law.fit_continuous_capacity_surface(cells, form="token_1d")["collapse"]
    assert token["status"] == "ok" and token["beta_at_upper_bound"]
    assert token["params"]["beta"] <= 1 and "beta" not in token["at_bound"]
    demand = law.fit_demand_capacity_surface(cells, linear=True)["collapse"]
    assert demand["params"]["K_global_over_c"] == pytest.approx(2000, rel=1e-5)
    assert law.MIN_GLOBAL_SCALE == 1000


def test_underresolved_transitions_do_not_force_step_functions():
    cells = []
    p = np.geomspace(1e4, 4e8, 16)
    for m in (8, 64, 512):
        for n in (1, 4, 8, 16, 32, 64, 128):
            scale = 2e4 + 8e4 * (m * law._hill_share(law.effective_depth(n, m, 0.9, n_50=12, k=16), 12, 16))**0.9
            loss = law.saturation_curve(p, P_star=scale, w=0.03, P_min=p[0], L_0=4.1, L_inf=3.6)
            rungs = [dict(P_total=size, L_H_cal=y, SE_3=0.02) for size, y in zip(p, loss)]
            cells.append(dict(dataset=f"M{m}_n{n}", cluster_counts={str(n): m}, rungs=rungs))
    fit = law.fit_continuous_capacity_surface(cells)["collapse"]
    assert fit["status"] == "ok" and fit["r2"] > 0.999
    assert fit["params"]["k"] < law.HILL_EXPONENT_MAX and fit["params"]["w"] > 0.1
    # Replicating the depth grid must not dilute its resolution penalty.
    repeats = [dict(cell, dataset=f"{cell['dataset']}_{i}") for i in range(4) for cell in cells]
    repeated = law.fit_continuous_capacity_surface(repeats)["collapse"]
    assert repeated["params"]["k"] == pytest.approx(fit["params"]["k"], rel=0.05)


def test_partial_grid_cannot_identify_hill_shape_from_replicates():
    cells = []
    for m, n in ((16, 4), (16, 16), (64, 16), (64, 64)):
        scale = 3e4 + 5e4 * (m * (n - 1) / (n + 7))**0.8
        rungs = [dict(P_total=p, L_H_cal=canonical_loss(p, scale, 0.4, 4.1, 3.4), SE=0.01)
                 for p in np.geomspace(P_MIN, 1e8, 12)]
        cells.append(dict(dataset=f"M{m}_n{n}", cluster_counts=[n] * m, rungs=rungs))
    cells.append(dict(cells[0], dataset="replicate"))
    fit = law.fit_continuous_capacity_surface(cells)
    assert fit["status"] == "refused_unidentified"
    assert "uncertainty" not in fit["collapse"]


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


def test_effective_depth_uses_only_other_clusters_as_donors():
    n = np.array([1, 4, 13, 1e6])
    freq = np.array([[9, 2, 1, 1], [0, 0, 1, 0], [4, 0, 0, 0]])
    hill = dict(n_50=10, k=16)
    # Independent bare Hill calculation on each individual cluster, including duplicate depths.
    donor = 9 * law._hill_share(n, **hill)**(1 / 16)
    expected = n + (2 * donor[1] + donor[2] + donor[3] - donor) / 3
    expected[0] = 1
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        pooled = law.effective_depth(n, [4, 1, 0], 0.5, freq=freq, **hill)
        assert pooled[0] == pytest.approx(expected)
        assert pooled[1] == pytest.approx(n)
        assert pooled[2] == pytest.approx(np.ones_like(n))
        assert law.effective_depth(n, 4, 0.5, freq=freq[0], **hill) == pytest.approx(expected)
        assert law.effective_depth(n, 4, 1.0, freq=freq[0], **hill) == pytest.approx(n)
        assert law.effective_depth(n, 16, 0.5, **hill) == pytest.approx(n + 3 * donor)
        assert law.effective_depth([13], 16, 0.5, freq=[16], **hill) == pytest.approx([13 + 3 * donor[2]])
        assert law.effective_depth([0, 1, 3], 0, 1, **hill) == pytest.approx([1, 1, 1])
        assert law.effective_depth(3, 1, 0.5, **hill) == 3
    with pytest.raises(ValueError, match="both"):
        law.effective_depth(n, 4, 0.5, n_50=10)


def test_surface_separates_total_demand_from_evaluated_cluster_gain():
    assert law.effective_depth([0, 1, 3], 16, 0.5) == pytest.approx([1, 1, 9])
    assert law.effective_depth(3, 0, 1.0) == 1
    assert law.effective_depth(3, 16, 1.0) == 3
    params = dict(K_global_over_c=1e5, A_over_c=1e4, alpha=0.8, n_50=21, k=1,
                  L_global_inf=3.85, M_0=100, g_M=0.2, g_cluster=0.7, g_remote=0.3)
    counts = [{"1": 50}, {"1": 50, "21": 2, "201": 1}, {"21": 100}, {"21": 10000}]
    inputs = law._surface_inputs([dict(cluster_counts=c) for c in counts], "clustered_hill")
    scale, floor = law._surface_scales(params, inputs)
    a = (3**0.2 - 1) / 2
    shallow, deep = 20 + a * (10 + 200 / 11), 200 + a * 20
    b, c = (1 + 100**0.2) / 2, (1 + 10000**0.2) / 2
    effective = np.array([0, 2*shallow/(shallow+20) + deep/(deep+20), 100*b/(b+1), 10000*c/(c+1)])
    assert scale == pytest.approx(1e5 + 1e4 * effective**0.8)
    mean = effective / [1, 3, 100, 10000]
    width = np.array([50, (50 + 42 + 201)**2 / (50 + 2 * 21**2 + 201**2), 100, 10000])
    assert law._training_breadth(*inputs) == pytest.approx(width)
    remote = 0.3 * effective**2 / (100**2 + effective**2)
    assert floor == pytest.approx(3.85 + 0.2 / (1 + width / 100) - 0.7 * mean - remote)
    assert 3.85 - 0.7 - 0.3 < floor[-1] < floor[-2]


def test_right_censored_blind_ladder_keeps_shape_score_and_bounds_regret():
    def dataset(name, m, n, top=1e9):
        t = (law.effective_depth(n, m, 0.75, n_50=21, k=1.5) - 1) ** 1.5
        share = t / (t + 20**1.5)
        k = 4e4 + 8e4 * (m * share) ** 0.75
        level = 3.6 + 0.4 / (1 + m / 45) - 0.8 * share
        rungs = [dict(P_total=p, SE=0.002, L_H_cal=canonical_loss(p, k, 0.5, 4.2, level))
                 for p in np.geomspace(P_MIN, 1e9, 15) if p <= top]
        return dict(dataset=name, D=1e6 + m * n * 180, cluster_counts=[n] * m, rungs=rungs, scale=k, level=level)

    train = [dataset(f"M{m}_n{n}", m, n) for m in (8, 32, 128, 512) for n in (1, 4, 16, 64, 256)]
    # The deepest blind ladder stops below its knee: its last rung is still falling.
    deep = dataset("deep", 4096, 512, top=1e6)
    top = deep["rungs"][-1]["P_total"]
    flat = dataset("flat", 16, 64)
    blind = [dict(deep, status="refused_unsaturated", P_sat=None, L_inf=None, P_sat_lower_bound=top),
             dict(flat, status="refused_bound_pinned", P_sat=None, L_inf=None)]
    fit = law.compare_capacity_surfaces(train, blind)["clustered_hill"]
    censored, unresolved = fit["blind"]
    assert deep["scale"] > 10 * top
    measured = np.array([r["L_H_cal"] for r in deep["rungs"]])
    phi = np.log1p((deep["scale"] / np.array(censored["P_total"])) ** 2) / math.log1p((deep["scale"] / P_MIN) ** 2)
    expected = measured.min() + (measured[0] - measured.min()) * phi
    mse = np.mean((expected - measured)**2)
    assert censored["L_H_cal_hat"] == pytest.approx(expected)
    assert censored["shape_r2"] == pytest.approx(1 - mse / measured.var())
    assert censored["shape_rmse"] == pytest.approx(math.sqrt(mse) / np.ptp(measured))
    assert censored["P_star_pred"] == pytest.approx(deep["scale"], rel=1e-4)
    assert censored["P_star_emp"] is None and censored["P_star_emp_lower_bound"] == top
    assert censored["censored_consistent"] is True
    assert censored["censored_log_margin"] == pytest.approx(math.log(deep["scale"] / top), rel=1e-4)
    # The predicted scale lies beyond the ladder, so no loss was measured there.
    assert censored["regret_status"] == "outside_grid" and censored["regret_bits_per_res"] is None
    # The observed anchor can exceed the true floor if the ladder is still falling.
    assert censored["plateau_obs"] - deep["level"] > 0.05
    assert censored["L_0"] == measured[0] and censored["L_inf"] == censored["plateau_obs"] == measured.min()
    # Without an empirical scale the regret is a lower bound against the lowest measured loss.
    assert unresolved["regret_status"] == "unresolved_plateau" and unresolved["regret_bits_per_res"] > 0
    assert unresolved["censored_consistent"] is None and unresolved["P_star_emp"] is None
    for target in fit["blind"]:
        assert target["P_star_log_error"] is None and target["P_star_log10_error"] is None
    metrics = fit["metrics"]
    assert metrics["n_P_star_log_error"] == 0 and metrics["mean_abs_P_star_log_error"] is None
    assert metrics["n_regret_bits_per_res"] == 1 and metrics["censored_consistent_fraction"] == 1
    assert metrics["blind_rungs"] == len(deep["rungs"]) + 15
    assert metrics["blind_rmse_norm"] == pytest.approx(censored["shape_rmse"] * math.sqrt(len(measured) / metrics["blind_rungs"]))
    assert metrics["mean_shape_r2"] == pytest.approx(np.mean([censored["shape_r2"], unresolved["shape_r2"]]))
    actual, predicted = [], []
    for item, target in zip(blind, fit["blind"]):
        for row, pred in zip(item["rungs"], target["L_H_cal_hat"]):
            gain = target["L_0"] - target["L_inf"]
            actual.append((row["L_H_cal"] - target["L_inf"]) / gain)
            predicted.append((pred - target["L_inf"]) / gain)
    assert metrics["blind_r2_norm"] == pytest.approx(1 - np.mean(np.subtract(predicted, actual)**2) / np.var(actual))
    # Blind scales read the canonical collapse only, never the auxiliary floor model.
    tampered = dict(fit, joint=dict(status="refused_unidentified"))
    features = dict(cluster_counts=deep["cluster_counts"])
    assert law.predict_saturation_scale(tampered, **features) == law.predict_saturation_scale(fit, **features)
    with pytest.raises(ValueError, match="unidentified"):
        law.predict_saturation_scale(dict(fit, status="refused_unidentified"), **features)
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
                scale = 6e4 + 1e7 * (k / (0.35 * 1e7 ** eta)) ** (1 / eta)
                level = 3.9 - 1.1 * s
                # Ladders of the most demanding cells end below their matched scale.
                top = 1e6 if scale > 3e6 else 4.4e8
                rungs = [dict(P_total=p, SE=0.002, L_H_cal=canonical_loss(p, scale, 0.45, 4.2, level, 5.6e4)
                              + noise * rng.normal()) for p in np.geomspace(5.6e4, 4.36e8, 12) if p <= top]
                cells.append(dict(dataset=f"alpha{alpha}_M{m}_n{n}", K_cluster_true_bits=k, saturation_true=s,
                                  rungs=rungs, scale=scale))
    return cells


def test_demand_surface_recovers_capacity_exponent_excluding_unfinished_cells():
    reference = 0.35 * 1e7**0.8
    planted = dict(P_0=6e4, K_global_over_c=6e4, P_ref=1e7, C_ref_bits=reference,
                   c_at_P_ref=reference / 1e7, eta=0.8, w=0.45)
    cells = _demand_cells(0.8)
    unsaturated = [c for c in cells if c["scale"] > c["rungs"][-1]["P_total"]]
    assert len(unsaturated) >= 3
    result = law.compare_demand_capacity_surfaces(cells)
    free, linear = result["free"], result["linear"]
    complete = [c for c in cells if c not in unsaturated]
    assert free["status"] == "ok" and free["datasets"] == [c["dataset"] for c in complete]
    assert free["collapse"]["params"] == pytest.approx(planted, rel=1e-4)
    assert free["joint"]["params"] == pytest.approx(dict(planted, L_unsaturated=3.9, g_cluster=1.1), rel=1e-4)
    for kind in ("collapse", "joint"):
        report = free[kind]
        assert not report["pinned"] and report["r2"] == pytest.approx(1) and report["mae"] <= report["rmse"] < 1e-7
        assert report["P_star"] == pytest.approx({c["dataset"]: c["scale"] for c in complete}, rel=1e-4)
        assert set(report["uncertainty"]) == set(law.DEMAND_SURFACE_SCALES)
        for name, stats in report["uncertainty"].items():
            assert stats["se"] > 0 and stats["ci95"][0] < planted[name] < stats["ci95"][1]
        test = result["eta_test"][kind]
        assert not test["linear_within_ci95"] and test["p_linear"] < 0.05 and test["z_linear"] < 0
        assert test["rmse_linear"] > 1e-3 > test["rmse_free"]
        assert linear[kind]["params"]["eta"] == 1 and "eta" not in linear[kind]["uncertainty"]
    assert law.fit_demand_capacity_surface(cells[:2])["status"] == "refused_insufficient_data"
    with pytest.raises(ValueError, match="calibration"):
        law.fit_demand_capacity_surface([dict(cells[0], role="blind"), *cells[1:]])
    with pytest.raises(ValueError, match="saturation"):
        law.fit_demand_capacity_surface([dict(cells[0], saturation_true=1.5), *cells[1:]])


def test_demand_guard_distinguishes_pre_ignition_from_low_demand_and_censoring():
    cells = _demand_cells(1.0)
    shallow = [dict(P_total=p, SE=0.002, L_H_cal=canonical_loss(p, 1e5, 0.4, 4.2, 3.9, 5.6e4))
               for p in np.geomspace(5.6e4, 4.36e8, 12)]
    stalled = dict(dataset="stalled", K_cluster_true_bits=2e5, saturation_true=0.9, rungs=shallow)
    controls = [
        dict(stalled, dataset="singleton", n=1),
        dict(stalled, dataset="baseline", K_cluster_true_bits=0),
        dict(stalled, dataset="low_demand", saturation_true=0.1),
        dict(stalled, dataset="censored", status="refused_unsaturated",
             rungs=[dict(row, L_H_cal=4.2 - 0.02 * j) for j, row in enumerate(shallow)]),
    ]
    controls.append(dict(controls[-1], dataset="falling", status=None))
    result = law.compare_demand_capacity_surfaces([*cells, stalled, *controls])
    for fit in (result["free"], result["linear"]):
        assert fit["excluded_pre_ignition"] == ["stalled"]
        assert "stalled" not in fit["datasets"]
        assert all(item["dataset"] in fit["datasets"] for item in controls)
    shallow[0]["SE"] = -1
    with pytest.raises(ValueError, match="Invalid surface measurements"):
        law.fit_demand_capacity_surface([*cells, stalled])


def test_wide_shallow_floor_does_not_bias_capacity_or_mdl():
    cells, truth = [], {}
    for m, n, saturation in [(m, 256, 0.9) for m in (8, 32, 64, 128, 256)] + [
        (384, 96, 0.6), (1024, 12, 0.25), (2048, 8, 0.2)
    ]:
        k = 2e4 * m * saturation
        scale = 1e5 + k / 0.25 if n == 256 else 6e5
        rows = [dict(P_total=p, SE=0.002, L_H_cal=canonical_loss(p, scale, 0.45, 4.2, 3.0 if n == 256 else 3.7))
                for p in np.geomspace(P_MIN, 4.36e8, 16)]
        cells.append(dict(dataset=f"M{m}", alpha=1.0, M=m, n=n, D=m * n * 1024, K_cluster_true_bits=k,
                          saturation_true=saturation, status="ok", P_sat=scale, se_ln_p_sat=0.02, rungs=rows))
        truth[1.0, m, n] = dict(K_reuse_true_bits=k + 2.5e4, K_cluster_true_bits=k)
    analytical = law.fit_demand_capacity_surface(cells, post_ignition=True)
    assert analytical["sub_ignition_by_reason"] == {"below_analytical_n50": 2}
    assert "ignition_regime" not in cells[0]
    law.annotate_ignition_regimes(cells, {1.0: dict(alpha=1.0, n_50=256, k=2)})
    assert cells[0]["saturation_empirical"] == 0.5
    assert cells[-1]["n_eff_analytical"] == cells[-1]["n_eff_empirical"] == 8
    assert cells[-1]["saturation_empirical"] < 0.5
    reasons = dict(below_analytical_n50=2, below_empirical_n50=1)
    demand = law.compare_demand_capacity_surfaces(cells)
    assert demand["eta_test"]["collapse"]["eta"] == pytest.approx(1, rel=1e-4)
    for fit in (demand["free"], demand["linear"]):
        assert fit["sub_ignition_by_reason"] == reasons
        assert fit["sub_ignition_datasets"] == ["M1024", "M2048", "M384"]
        assert fit["collapse"]["r2_log_p_star"] == pytest.approx(1)
        assert fit["all_cells"]["collapse"]["r2_log_p_star"] < 0.8
    mdl = law.evaluate_synthetic_mdl_tracking(cells, truth)
    assert mdl["global_fit"]["beta_K"] == pytest.approx(1)
    assert mdl["by_alpha"]["1.0"]["n_cells"] == 5
    assert mdl["regime_summary"]["sub_ignition_by_reason"] == reasons
    assert mdl["regime_summary"]["sub_ignition_by_alpha"]["1.0"] == 3
    assert mdl["sub_ignition_fit"]["by_alpha"]["1.0"]["n_cells"] == 3
    assert mdl["all_cells_fit"]["global_fit"]["beta_K"] < 0.5


def test_linear_demand_surface_is_accepted_when_capacity_scales_linearly():
    result = law.compare_demand_capacity_surfaces(_demand_cells(1.0, noise=0.002))
    for kind in ("collapse", "joint"):
        test = result["eta_test"][kind]
        assert test["linear_within_ci95"] and abs(test["eta"] - 1) < 0.05
        assert test["z_linear"] == pytest.approx(math.log(test["eta"]) * test["eta"] / test["eta_se"])
        report = result["linear"][kind]
        assert report["params"]["c"] == report["params"]["c_at_P_ref"] == pytest.approx(0.35, rel=0.1)
        assert report["uncertainty"]["c"] == report["uncertainty"]["c_at_P_ref"]
        low, high = report["uncertainty"]["c"]["ci95"]
        assert low < 0.35 < high and report["rmse"] < 0.004


def test_demand_surface_weights_single_seed_rungs_and_bounds_wald_intervals(tmp_path):
    cells = _demand_cells(1.0, noise=0.002)
    seed_sd = 0.03
    manual = []
    for cell in cells:
        weighted = []
        for i, rung in enumerate(cell["rungs"]):
            if i % 2:
                rung.update(n_seeds=3, SEM=seed_sd / math.sqrt(3), SE_3=math.hypot(seed_sd, rung["SE"]) / math.sqrt(3))
            weighted.append(dict(P_total=rung["P_total"], L_H_cal=rung["L_H_cal"],
                                 SE=rung.get("SE_3", math.hypot(seed_sd, rung["SE"]))))
        manual.append(dict(cell, rungs=weighted))
    pooled = law.fit_demand_capacity_surface(cells)
    assert pooled["sigma_seed"] == pytest.approx(seed_sd)
    explicit = law.fit_demand_capacity_surface(manual)
    assert pooled["collapse"]["params"] == pytest.approx(explicit["collapse"]["params"], rel=1e-4)

    # A full-rank Jacobian can still give log-scale errors too large to exponentiate.
    weak = _demand_cells(1.0)
    for cell in weak:
        for rung in cell["rungs"]:
            rung["SE"] = 1000
    broad = law.fit_demand_capacity_surface(weak)
    assert broad["collapse"]["uncertainty"]["eta"]["ci95"] == pytest.approx([0.2, 5])
    absent = law.compare_demand_capacity_surfaces([cell for cell in cells if cell["K_cluster_true_bits"] == 0])
    assert absent["eta_test"] == {}
    for fit in (absent["linear"], absent["free"]):
        for report in (fit["collapse"], fit["joint"]):
            assert report["status"] == "refused_unidentified" and "uncertainty" not in report
    write_json_with_sha256(tmp_path / "demand.json", [pooled, broad, absent])


def test_eta_test_skips_missing_or_invalid_standard_errors(monkeypatch):
    for uncertainty in (None, {"eta": {"se": 0}}, {"eta": {"se": math.inf}}):
        def fit(records, *, linear=False, post_ignition=False):
            return dict(collapse=dict(status="ok", params=dict(eta=1), uncertainty=uncertainty))

        monkeypatch.setattr(law, "fit_demand_capacity_surface", fit)
        assert law.compare_demand_capacity_surfaces([])["eta_test"] == {}


def test_sparse_brackets_and_slice_intervals(tmp_path, monkeypatch):
    widths = [4, 8, 16, 32]
    ladders = [[dict(L_F_cal=loss)] for loss in (4.1, 4, 3.9, 0.01)]
    assert law._global_loss_bracket(ladders, widths) is None
    rows = [dict(M=m, n=32, P_sat=1e5 + 3e4 * m**0.75, se_ln_p_sat=1000) for m in widths]
    fit = law.fit_inter_cluster_slice_power_law(rows)
    assert fit["uncertainty"]["P_0"]["ci95"][1] <= max(row["P_sat"] for row in rows)
    write_json_with_sha256(tmp_path / "slice.json", fit)

    def failed_fit(*args, **kwargs):
        raise ValueError("No finite residuals")

    ladders[-1][0]["L_F_cal"] = 3.8
    monkeypatch.setattr(law, "least_squares", failed_fit)
    assert law._global_loss_bracket(ladders, widths) is None


def test_shared_width_requires_an_accepted_collapse_and_positive_finite_width():
    assert law.shared_width({}) is None
    assert law.shared_width({"collapse": {"params": {"w": 0.2}}}) is None
    assert law.shared_width({"collapse": {"status": "refused_unidentified", "params": {"w": 0.2}}}) is None
    for params in ({}, {"w": 0}, {"w": -1}, {"w": math.inf}, {"w": math.nan}):
        assert law.shared_width({"collapse": {"status": "ok", "params": params}}) is None
    assert law.shared_width({"collapse": {"status": "ok", "params": {"w": 0.2}}}) == 0.2


def test_analysis_shares_calibrated_width_with_context_and_blind_ladders(tmp_path):
    from scripts.capacity_scaling.analyze_capacity_scaling import analyze
    from src.infosd.capacity_scaling.study import SINGLETON_CONTROL, study_cells

    grid = dict(breadth_depths=[4, 8, 12, 32], depth_widths=[1024],
                breadth=dict(coarse_anchor=[512], fine_fill=[1024, 1536]),
                depth=dict(coarse_anchor=[8, 32], fine_fill=[4, 12]))
    config = dict(benchmark="mmseqs_natural", grid=grid, blind=dict(D_cal=1_000, multipliers=[8]),
                  arch="dense_transformer", objective="mlm_15", data_root=str(tmp_path), seed=1)
    receipts = []
    for cell in study_cells(config):
        m, n = cell.get("M", 8), cell.get("n", 4)
        d = m * n * 300 if cell["role"] == "calibration" else cell["budget"]
        t = (law.effective_depth(n, m, 0.7, n_50=101, k=1.4) - 1)**1.4
        scale = 8e4 + 4e4 * (m * t / (t + 100**1.4))**0.7 if d >= 1e6 else 9e6
        receipts.extend(dict(dataset=cell["name"], arch=config["arch"], objective=config["objective"],
                             config={}, D=d, cluster_counts={str(n): m}, rung=str(i), P_total=p, SE_3=0.002,
                             L_H_cal=canonical_loss(p, scale, 0.45, 4.2, 3.6))
                        for i, p in enumerate(np.geomspace(P_MIN, 1e9, 16)))
    summary = analyze(receipts, config=config, bootstrap_draws=25)
    fits = summary["fits"]
    surface = fits["continuous"]["clustered_hill"]
    assert surface["collapse"]["params"]["w"] == pytest.approx(0.45)
    assert fits["w_shared"] == 0.25
    assert fits["intra_cluster"][1024]["alpha"] == pytest.approx(0.7)
    assert "mmseqs_natural_M1536_n12" in surface["datasets"]
    assert surface["collapse"]["n_resolved_p_star"] == len(surface["datasets"]) == 11
    assert len(fits["joint"]["predictions"]) == 11
    assert len(summary["saturation"]) == 13 and len(surface["blind"]) == 1
    assert surface["blind"][0]["w"] == pytest.approx(0.45)
    for item in summary["saturation"]:
        assert (item["dataset"] in surface["datasets"]) == (item["D"] >= 1e6)
        assert item["tau_s"] == 0.25 and item["ci_lo"] <= item["ci_hi"]
        assert item["turning_bracket"] == [0.45 * item["P_sat"], 2.2 * item["P_sat"]]

    # A large control qualifies by D, but neither its H ladder nor its independent F knee belongs to this surface.
    config[SINGLETON_CONTROL] = dict(widths=[8192])
    name = "mmseqs_natural_M8192_n1"
    receipts.extend(
        dict(dataset=name, arch=config["arch"], objective=config["objective"], config={},
             seed_idx=seed, seed=config["seed"] + seed, D=2_000_000, cluster_counts={"1": 8192},
             rung=str(i), P_total=p, SE_3=0.001, L_H_cal=4.1, L_F_cal_se=0.002,
             L_F_cal=canonical_loss(p, 2e6, 0.45, 4.2, 3.6) + (seed - 1) * 0.003)
        for seed in range(3) for i, p in enumerate(np.geomspace(P_MIN, 1e9, 16))
    )
    extended = analyze(receipts, config=config, bootstrap_draws=25)
    for key in ("fits", "surface_fits", "blind_predictions", "blind_contrasts"):
        assert extended[key] == summary[key]
    control, = [r for r in extended["saturation"] if r["role"] == SINGLETON_CONTROL]
    assert not law.is_calibration_cell(control)
    assert control["tau_s"] == pytest.approx(0.45)
    assert control["L_F_cal_hat"] == pytest.approx([r["L_F_cal"] for r in control["rungs"]])
    row = control["rungs"][0]
    assert row["L_F_cal_se"] == pytest.approx(0.002)
    assert row["SEM_F"] == pytest.approx(0.003 / math.sqrt(3))
    assert row["SE_3_F"] == pytest.approx(math.hypot(0.002, 0.003) / math.sqrt(3))
    point, = extended["singleton_global_track"]["cells"]
    assert point["P_star_global"] == control["P_sat"] == pytest.approx(2e6)

    # Two resolved F widths supply the global term without adding any control H ladders.
    config[SINGLETON_CONTROL]["widths"].append(16384)
    controls = [dict(r, L_F_cal=canonical_loss(r["P_total"], 2e6, 0.45, 4.2, 3.6))
                for r in receipts if r["dataset"] == name]
    controls.extend([dict(r, dataset="mmseqs_natural_M16384_n1", cluster_counts={"1": 16384}) for r in controls])
    anchored = analyze([r for r in receipts if r["dataset"] != name] + controls, config=config, bootstrap_draws=25)
    surface = anchored["fits"]["continuous"]["clustered_hill"]
    assert surface["collapse"]["status"] == "ok" and surface["collapse"]["at_bound"] == []
    assert "K_global_over_c" not in surface["collapse"]["params"]
    assert surface["empirical_global_curve"]["knots_P"] == pytest.approx([2e6, 2e6])
    assert anchored["fits"]["joint"]["empirical_global_curve"] == surface["empirical_global_curve"]
    assert "global_scale_prior" not in surface
    assert anchored["singleton_global_track"]["plateau_fit"]["P_star_global_inf"] == pytest.approx(2e6)
    assert name not in surface["datasets"]


def test_triangle_ladders_extend_empirical_inter_cluster_slices(tmp_path):
    from scripts.capacity_scaling.analyze_capacity_scaling import analyze
    from src.infosd.capacity_scaling.study import MMSEQS_CONFIG, load_config, study_cells

    config = dict(load_config(MMSEQS_CONFIG), data_root=str(tmp_path))
    receipts = []
    for cell in study_cells(config):
        if not (cell.get("shallow_wide") or cell.get("n") == 1 and cell["M"] in (8192, 32768)):
            continue
        m, n = cell["M"], cell["n"]
        scale = 1e4 * math.sqrt(m) + 3e4 * law.effective_clusters(cell, 0.8, 16, 2)**0.8
        for i, p in enumerate(np.geomspace(P_MIN, 1e9, 16)):
            loss = canonical_loss(p, scale, 0.4, 4.2, 3.4)
            receipts.append(dict(dataset=cell["name"], arch=config["arch"], objective=config["objective"],
                                 D=m * n * 256, cluster_counts={str(n): m}, rung=str(i), P_total=p, SE_3=0.001,
                                 L_H_cal=loss if n > 1 else None, L_F_cal=loss, L_F_cal_se=0.001))
    fits = analyze(receipts, config=config, bootstrap_draws=25)["fits"]
    surface = fits["continuous"]["clustered_hill"]
    assert len(surface["datasets"]) == 19
    assert surface["empirical_global_curve"]["knots_M"] == [8192, 32768]
    for n, widths in config["shallow_wide_triangle"].items():
        assert sorted(fits["inter_cluster"][int(n)]["M"]) == widths
    assert fits["inter_cluster"][2]["global_baseline_mode"] == "empirical_curve"


def test_analysis_fits_demand_surface_over_unsaturated_cells_and_writes_tables(tmp_path):
    import json

    from scripts.capacity_scaling.analyze_capacity_scaling import _is_run_receipt, analyze, write_summaries
    from src.infosd.capacity_scaling.study import load_config, study_cells
    from src.infosd.capacity_scaling.trainer import valid_receipt
    from src.infosd.synthetic_pool.hamiltonian import HamiltonianConfig

    prior, length = (getattr(HamiltonianConfig.coherent_domains(1.0), key) for key in ("domain_prior_bits", "seq_len"))
    config = dict(load_config(), data_root=str(tmp_path), alphas=[1.0])
    for section in ("ignition_gate", "gate2_pilot", "global_rulebook_dial"):
        config.pop(section)
    config["moe_sweep"] = dict(config["moe_sweep"], anchors={"M2048_n32": "rung1"})
    config["grid"] = dict(breadth_depths=[32], depth_widths=[4096],
                          breadth=dict(coarse_anchor=[8, 128, 512, 2048], fine_fill=[256, 1024]),
                          depth=dict(coarse_anchor=[1, 8], fine_fill=[]))
    receipts, truth = [], {}
    for cell in study_cells(config):
        m, n = cell["M"], cell["n"]
        s = {1: 0.0, 8: 0.3, 32: 0.8}[n]
        k = 4 * m * prior * s
        scale, level = 7e4 + k / 0.03, 3.9 - 1.1 * s
        sizes = np.geomspace(5.6e4, 4e8, 14)
        if m == 256:  # A flat tail alone would admit this unfinished ladder.
            sizes, scale = sizes[:7], 1e5
        if m == 1024:  # Shallow plateau despite high analytical saturation.
            scale, level = 1e5, 3.95
        truth[1.0, m, n] = {0: dict(D_tokens=m * n * length, K_cluster_true_bits=k, K_reuse_true_bits=k + 80,
                                    delta_h_reuse_star=1.4, distinct_motif_tables=4 * m,
                                    archetype_prior_bits=prior)}
        receipts.extend(
            dict(dataset=cell["name"], arch=config["arch"], objective=config["objective"], rung=f"rung{i}",
                 P_total=p, D=m * n * length, seed=config["seed"], cluster_counts=[n] * m, SE_3=0.002, L_F_cal=4.1,
                 L_T=2.0, L_H_cal=canonical_loss(p, scale, 0.45, 4.2, level, 5.6e4),
                 config=dict(role="calibration"))
            for i, p in enumerate(sizes)
        )
    # Fixed-active expert receipts on the anchor stay out of the dense ladder and feed the sweep table.
    anchor = next(r for r in receipts if r["dataset"].endswith("M2048_n32") and r["rung"] == "rung1")
    for experts in config["moe_sweep"]["n_experts"]:
        receipts.append(dict(
            anchor, arch="sparse_moe", P_total=anchor["P_total"] + (experts - 2) * 3e5, P_active=anchor["P_total"],
            L_H_cal=anchor["L_H_cal"] - 0.01 * experts, config=dict(role="calibration", model=dict(n_experts=experts)),
        ))
    summary = analyze(receipts, config=config, truth=truth, bootstrap_draws=25)
    statuses = {row["dataset"]: row["status"] for row in summary["saturation"]}
    assert "refused_unsaturated" in statuses.values() and len(statuses) == 8
    sweep, = summary["moe_sweep"]
    assert sweep["dataset"] == anchor["dataset"] and sweep["n_experts"] == [2, 4, 8, 16, 32, 64]
    # The anchor's dense ladder stops below its knee here, so there is no matched scale to exchange against.
    assert statuses[anchor["dataset"]] == "refused_unsaturated" and sweep["status"] == "refused_no_dense_matched_scale"
    assert any(row.get("dataset") == anchor["dataset"] for row in summary["moe_sweep"])
    assert {"saturation", "fits", "missing_ladders", "n_receipts", "unstageable_cells", "blind_contrasts",
            "mdl_tracking"} <= summary.keys()
    assert {"L_F_cal", "L_T"} <= summary["saturation"][0]["rungs"][0].keys()
    demand = summary["demand_surface"]
    # The small, partial and pre-ignition ladders remain visible outside the comparison.
    partial, = [name for name in statuses if name.endswith("M256_n32")]
    stalled, = [name for name in statuses if name.endswith("M1024_n32")]
    assert statuses[partial] == "refused_insufficient_rungs"
    measurable = [name for name in statuses if not name.endswith("M8_n32")]
    complete = [name for name in measurable if name != partial]
    sub = sorted(name for name in complete if name == stalled or "M4096_" in name)
    active = [name for name in complete if name not in sub]
    reasons = dict(singleton=1, below_analytical_n50=1, stalled_plateau=1)
    for fit in summary["fits"]["1.0"]["continuous"].values():
        # Hill and both baselines must still see the entire eligible depth sweep.
        assert fit["datasets"] == complete and fit["n_rungs"] == 14 * len(complete)
        assert set(fit["collapse"]["L_inf"]) == set(complete)
    for group in (demand, demand["by_alpha"]["1.0"]):
        for fit in (group["free"], group["linear"]):
            assert fit["datasets"] == active and fit["n_rungs"] == 14 * len(active)
            assert set(fit["collapse"]["L_inf"]) == set(active)
            assert fit["ignition_regime"] == "post_ignition"
            assert fit["sub_ignition_datasets"] == sub and fit["sub_ignition_by_reason"] == reasons
            assert fit["all_cells"]["n_datasets"] == len(complete)
    assert len(summary["mdl_tracking"]["cells"]) == sum(statuses[name] == "ok" for name in measurable)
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
    assert not _is_run_receipt(table) and table["rows"] == json.loads(json.dumps(summary["surface_fits"]))
    saved = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert all(set(law.IGNITION_FIELDS) <= row.keys() for row in saved["saturation"] + saved["mdl_tracking"]["cells"])
    assert saved["demand_surface"]["free"]["sub_ignition_by_reason"] == reasons
    for row in table["rows"]:
        if row["form"].startswith("true_demand_"):
            assert row["ignition_regime"] == "post_ignition"
            assert (row["n_post_ignition"], row["n_sub_ignition"]) == (len(active), len(sub))
            assert row["sub_ignition_by_reason"] == reasons
            assert row["all_cells"]["collapse"]["eta"] is not None


def test_routed_capacity_ratio_is_the_iso_loss_exchange_rate():
    scale, level, ratio = 3e6, 3.2, 0.35

    def loss(p):
        return level + (4.2 - level) * law._phi(np.log(p), scale, 0.4, math.log(P_MIN))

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


def test_nonpositive_routed_capacity_cannot_bound_the_ratio(tmp_path):
    dense = [dict(P_total=10, L_H_cal=4), dict(P_total=40, L_H_cal=3)]
    sweep = [dict(P_total=9, P_active=10, L_H_cal=4), dict(P_total=10, P_active=10, L_H_cal=4)]
    for loss in (3, 4):
        sweep[-1]["L_H_cal"] = loss
        result = law.estimate_routed_capacity_ratio(dense, sweep, 20)
        assert result["status"] == "refused_no_routed_capacity" and result["P_2"] == [0, 0]
        write_json_with_sha256(tmp_path / "ratio.json", result)


def test_hill_share_is_overflow_safe_and_zero_for_singletons():
    n = np.array([1.0, 2.0, 21.0, 512.0, 1e12])
    for k in (0.05, 1.5, law.HILL_EXPONENT_MAX):
        t = (n - 1) ** k
        np.testing.assert_allclose(law._hill_share(n, 21.0, k), t / (t + 20.0**k), rtol=1e-12, atol=1e-300)
    with np.errstate(all="raise"):
        share = law._hill_share(np.array([1.0, 1e300]), 1.01, 16.0)
    assert share[0] == 0 and share[1] == 1


def test_canonical_fraction_is_anchored_at_the_smallest_rung_without_curvature():
    import inspect

    scale, w, p_min = 1e8, 0.4, 5.6e4
    x = np.log([p_min, 1e5, 1e6, scale, 1e18])
    anchor, left, right, knee, tail = law._phi(x, scale, w, math.log(p_min))
    assert anchor == pytest.approx(1)
    assert (left - right) == pytest.approx(math.log(10) / math.log(scale / p_min), rel=1e-5)
    assert knee == pytest.approx(math.log(2) / math.log1p((scale / p_min)**(1 / w)))
    assert 0 < tail < 1e-20
    curve = law.saturation_curve([p_min, scale, 1e18], P_star=scale, w=w, P_min=p_min, L_0=4.1, L_inf=3.3)
    assert curve == pytest.approx([4.1, 3.3 + 0.8 * knee, 3.3])
    assert np.all(np.diff(law._phi(np.linspace(x[0], x[-1], 200), scale, w, x[0])) < 0)
    assert list(inspect.signature(law._phi).parameters) == ["log_p", "scale", "w", "log_p_min"]
    with pytest.raises(ValueError, match="width"):
        law.saturation_curve(x, P_star=scale, w=0, P_min=p_min, L_0=4.1, L_inf=3.3)


def test_extreme_knees_keep_the_fraction_finite(tmp_path):
    with np.errstate(all="raise"):
        tail = law._phi(np.array([0, 0.1, 1000]), 1e-200, 0.1, 0)
        sharp = law._phi(np.array([0, 100, 400]), math.exp(200), 1e-310, 0)
    assert tail == pytest.approx([1, math.exp(-1), 0])
    assert sharp == pytest.approx([1, 0.5, 0])
    write_json_with_sha256(tmp_path / "fractions.json", [tail.tolist(), sharp.tolist()])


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
        rungs = [dict(P_total=p, SE_3=0.001, L_H_cal=canonical_loss(p, scale, 0.5, 4.25, level))
                 for p in np.geomspace(P_MIN, 1e8, 12)]
        data.append(dict(dataset=str(d), D=d, rungs=rungs))
    fit = law.fit_continuous_capacity_surface(data, form="token_1d")
    assert law.predict_saturation_scale(fit, D=1e7) == pytest.approx(5e4 + 50 * 1e7**0.65)
    repeated = [dict(row, cluster_counts=[1] * 8) for row in data]
    assert law.fit_continuous_capacity_surface(repeated)["status"] == "refused_unidentified"


def test_shallow_gain_knee():
    rows = [dict(P_total=p, L_H_cal=law.H_0 - 0.031 + 0.031 * law._phi(np.log(p), 1e6, 0.4, math.log(P_MIN)), SE_3=0.001)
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
    expected = 3.0 + 0.5 * law._phi(np.log(p), 1e6, 0.4, math.log(P_MIN))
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


def test_flat_ladders_keep_zero_amplitude_and_nonnegative_floors():
    data = [
        dict(dataset=str(i), D=1e6 * i, rungs=[
            dict(P_total=p, L_H_cal=loss, SE_3=0.01) for p in np.geomspace(1e4, 1e8, 12)
        ]) for i, loss in enumerate((4.6, -0.1, 3.0), 1)
    ]
    collapse = law.fit_continuous_capacity_surface(data, form="token_1d")["collapse"]
    assert collapse["L_inf"] == pytest.approx({"1": law.H_0, "2": 0.0, "3": 3.0})
    assert collapse["L_0"] == pytest.approx(collapse["L_inf"])
    # A rising ladder cannot take a negative amplitude.
    phi = np.linspace(1, 0.1, 8)
    top, floor = law._profile_endpoints(phi, 3 + 0.2 * (1 - phi), np.full(8, 0.01), np.zeros(8, int))
    assert top == pytest.approx(floor) and floor == pytest.approx(3 + 0.2 * (1 - phi).mean())

    # A negative unconstrained floor requires re-solving the slope with zero intercept.
    phi = np.array([1, 0.8])
    top, floor = law._profile_endpoints(phi, np.array([4, 2]), np.ones(2), np.zeros(2, int))
    assert floor[0] == 0 and top[0] == pytest.approx(5.6 / 1.64)

    # When the upper constraint binds, refit the floor using all non-anchor rungs.
    phi = np.array([1.0, 0.5, 0.0])
    top, floor = law._profile_endpoints(phi, np.array([5, 4, 3]), np.ones(3), np.zeros(3, int))
    assert top[0] == pytest.approx(law.H_0)
    assert floor[0] == pytest.approx((0.5 * (4 - 0.5 * law.H_0) + 3) / 1.25)


def test_supply_summary_filters_budget_and_ceiling_and_checks_seals(tmp_path):
    import json

    base = dict(objective="ar", converged_plateau=True, D_H0_over_P=6, c_inf=4)
    for i, changes in enumerate(({}, dict(c_inf=2), dict(c_inf=3), dict(plateau=False, c_inf=None),
                                 dict(converged_plateau=False),
                                 dict(headroom_verified=False), dict(D_H0_over_P=5.99))):
        path = tmp_path / f"supply_c_inf_ar_L{i}.json"
        write_json_with_sha256(path, dict(base, **changes))
    (tmp_path / "supply_c_inf_mlm_15_L2.json").write_text(json.dumps(dict(base, objective="mlm_15", plateau=False)))
    groups = law.summarize_supply_measurement(tmp_path)["by_objective"]
    assert groups["mlm_15"]["canonical_c_inf"] == dict(mean=None, median=None)
    assert groups["ar"]["canonical_c_inf"] == dict(mean=3, median=3)
    assert len(groups["ar"]["converged_rungs"]) == 3
    reasons = [r["exclusion_reasons"] for r in groups["ar"]["filtered_rungs"]]
    assert reasons == [["budget_unconverged"]] * 2 + [["data_starved"]] * 2
    path.write_text("{}")
    with pytest.raises(ValueError, match="sealed"):
        law.summarize_supply_measurement(tmp_path)
