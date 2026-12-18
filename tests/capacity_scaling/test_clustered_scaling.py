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
        assert fit["P_sat"] == pytest.approx(knee, rel=0.08)


def test_sharp_hinge_accepts_rank_three_and_noisy_plateau():
    x = np.arange(11.0, 35.0, 3.0)
    center = 21.5
    y = 2.7 + 0.2 * np.maximum(0, center - x)
    y[-1] += 0.08
    sigma = np.full_like(x, 0.002)
    sigma[-1] = 0.1
    status, params = law._fit_curve(x, y, sigma)
    assert status == "ok"
    assert params[0] == pytest.approx(2.7, abs=0.001)
    assert params[2] == pytest.approx(center, abs=0.001)
    initial = [2.7, 0.2, center, 0.02]
    status, params = law._fit_curve(x, y, sigma, initial=initial)
    assert status == "ok"
    assert params[2] == pytest.approx(center, abs=0.001)


def test_weighted_slices_and_joint_uncertainty():
    def point(m, n):
        s = (n - 1) ** 1.3 / ((n - 1) ** 1.3 + 15**1.3)
        return dict(M=m, n=n, P_sat=2e5 + 4e4 * (m * s) ** 1.11, se_ln_p_sat=0.01, cluster_counts=[n] * m)

    breadth = [point(m, 96) for m in (16, 32, 64, 128, 256, 512)]
    for fixed in (None, 2e5):
        fit = law.fit_inter_cluster_slice_power_law(breadth, p_global_fixed=fixed)
        assert fit["status"] == "ok" and fit["r2_log"] == pytest.approx(1)
        assert fit["alpha_hat"] == pytest.approx(1.11)
        assert fit["alpha_loglog_raw"] < fit["alpha_loglog"] == pytest.approx(1.11)
        assert fit["alpha_ci95"][0] < 1.11 < fit["alpha_ci95"][1]
        assert fit["predictions"] == pytest.approx([r["P_sat"] for r in breadth])
    depth = [point(64, n) for n in (1, 8, 16, 32, 64, 128, 256, 512)]
    joint = law.fit_clustered_scaling_law(breadth + depth)
    assert joint["alpha_hat"] == pytest.approx(1.11) and joint["alpha_se"] > 0
    for row in depth:
        t = (row["n"] - 1) ** 1.3
        row["P_sat"] = 2e5 + 4e6 * t / (t + 15**1.3)
    for rows in (depth, depth[1:]):
        fit = law.fit_intra_cluster_slice_hill(rows)
        assert fit["n_half"] == pytest.approx(16)
        assert fit["gamma"] == pytest.approx(1.3)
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
    rows[0]["D"] += 1
    with pytest.raises(ValueError, match="unequal"):
        law.evaluate_synthetic_mdl_tracking(rows, truth)



def test_synthetic_staging_records_paired_draws_and_reuses_completed_cells(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.capacity_scaling import stage_clustered_benchmarks as staging
    from src.infosd.capacity_scaling.data import load_archive
    from src.infosd.capacity_scaling.study import load_config

    config = load_config()
    config.pop("ignition_gate")
    config.update(data_root=str(tmp_path), alphas=[0.5])
    config["grid"] = dict(breadth_depths=[4], depth_widths=[8],
                          breadth=dict(coarse_anchor=[8], fine_fill=[]),
                          depth=dict(coarse_anchor=[4], fine_fill=[]))
    used_seeds = []

    class Solver:
        def __init__(self, ham, device):
            self.seed = ham.config.master_seed

        def sample_equilibrium_sequences(self, ids, *, seed, batch_size):
            used_seeds.append((self.seed, seed))
            return np.random.default_rng([self.seed, seed]).integers(0, 20, (len(ids), 256), dtype=np.uint8)

    def hamiltonian(cfg, *, n_families, n_seen_families, device):
        return SimpleNamespace(config=cfg, motif_table_ids=np.arange(n_seen_families),
                               site_fields=np.arange(n_families))

    monkeypatch.setattr(staging, "ExactBlockTreeSolver", Solver)
    monkeypatch.setattr(staging, "build_synthetic_hamiltonian", hamiltonian)
    inventory = staging.stage_synthetic(config)
    name = next(iter(inventory))
    seqs = [load_archive(tmp_path / f"seed_{i}" / name / "train.npz").sequences() for i in range(3)]
    assert len(set.intersection(*seqs)) == 0
    assert all(len(sequences) == 32 for sequences in seqs)
    assert {seed for seed, _ in used_seeds} == {config["seed"] + i for i in range(3)}
    count = len(used_seeds)
    assert staging.stage_synthetic(config) == inventory
    assert len(used_seeds) == count


def test_domain_staging_rejects_obsolete_inputs_and_truth(tmp_path):
    from scripts.capacity_scaling.analyze_capacity_scaling import load_truth
    from scripts.capacity_scaling.stage_clustered_benchmarks import stage_synthetic
    from src.infosd.capacity_scaling.staging import staging_lock
    from src.infosd.core.io import write_json_with_sha256
    from src.infosd.synthetic_pool.hamiltonian import DOMAIN_PRIOR_BITS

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
    row.update(archetype_prior_bits=DOMAIN_PRIOR_BITS)
    write_json_with_sha256(path, dict(cells=[row]))
    assert load_truth(path)[1, 16, 64][0] == row
