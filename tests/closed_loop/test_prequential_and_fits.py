"""Unit tests for 7-pass disjoint masking, Eq. (10) calibration, derangement, and demand scaling fits."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.closed_loop.backbone import H_0, VOCAB_AA
from src.infosd.closed_loop.data import (
    ClosedLoopCorpus,
    build_deranged_3d_indices,
    compute_disjoint_mask_groups,
    golden_section_temperature_calibration,
)
from src.infosd.closed_loop.demand_fit import (
    compute_conditional_demand_reduction,
    evaluate_distribution_pruning,
    fit_cluster_free_power_law,
    fit_inter_cluster_power_law,
    solve_intra_cluster_saturation,
)


def test_7pass_disjoint_mask_exhaustive_and_disjoint() -> None:
    """Verify 7-pass mask groups cover 100% of real residues with zero overlap and zero PAD leakage."""
    lengths = np.array([21, 35, 50], dtype=np.int32)
    groups = compute_disjoint_mask_groups(np.arange(3), lengths, max_len=56, n_groups=7, seed=123)
    for row_i, l_val in enumerate(lengths):
        valid_g = groups[row_i, :l_val]
        pad_g = groups[row_i, l_val:]
        assert np.all(pad_g == -1)
        assert np.all((valid_g >= 0) & (valid_g < 7))
        # Every residue appears in exactly one pass
        total_covered = sum(int(np.sum(valid_g == g)) for g in range(7))
        assert total_covered == l_val


def test_golden_section_calibration_orthogonality_and_scale_invariance() -> None:
    """Verify Eq. (10) L_raw = L_cal + delta_cal and scaling logits leaves L_cal invariant."""
    torch.manual_seed(99)
    logits = torch.randn(4000, VOCAB_AA) * 0.8
    targets = torch.randint(0, VOCAB_AA, (4000,))

    c1 = golden_section_temperature_calibration(logits, targets)
    c3 = golden_section_temperature_calibration(logits * 3.0, targets)

    assert c1["L_raw"] == pytest.approx(c1["L_cal"] + c1["delta_cal"], abs=1e-6)
    assert c3["L_raw"] == pytest.approx(c3["L_cal"] + c3["delta_cal"], abs=1e-6)
    assert c3["L_cal"] == pytest.approx(c1["L_cal"], abs=1e-4)
    assert c3["L_raw"] > c1["L_raw"]
    assert c3["delta_cal"] > c1["delta_cal"]
    assert c1["L_cal"] <= H_0 + 1e-6


def test_deranged_3d_zero_fixed_points() -> None:
    """Cross-cluster length-matched derangement has zero fixed points and zero same-cluster hits."""
    lengths = np.array([20, 20, 25, 25, 30, 30, 20, 25], dtype=np.int32)
    clusters = np.array(["c0", "c1", "c0", "c1", "c0", "c1", "c2", "c2"])
    donor = build_deranged_3d_indices(lengths, clusters, seed=7)
    assert not np.any(donor == np.arange(8))
    assert not np.any(clusters[donor] == clusters)
    assert np.all(lengths[donor] == lengths)


@pytest.mark.parametrize("target", [0, 1])
def test_temperature_solvers_report_bounds(target: int) -> None:
    from src.infosd.closed_loop.data import sharded_gpu_temperature_calibration
    from src.infosd.distributed_eval import compute_distributed_temperature_calibrated_bits

    logits = torch.zeros((16, VOCAB_AA))
    logits[:, 0] = 1.0
    targets = torch.full((16,), target)
    bounds = (-1.0, 1.0)
    expected_tau = math.exp(bounds[target])
    for solver, key in (
        (golden_section_temperature_calibration, "tau_star"),
        (sharded_gpu_temperature_calibration, "tau_star"),
        (compute_distributed_temperature_calibrated_bits, "optimal_temperature"),
    ):
        calibrated = solver(logits, targets, log_tau_bounds=bounds)
        assert calibrated["tau_at_bound"] is True
        assert calibrated["log_tau_bounds"] == bounds
        assert calibrated[key] == pytest.approx(expected_tau, rel=1e-4)


def test_demand_fits_extrapolation_and_saturation() -> None:
    """Verify exact Eq. (5) blind M=512 extrapolation, s(n) Clarke-Barron solver with s(1)=0, and Eq. (7) delta_K_cond."""
    k_g_true, a_n0_true, alpha_true = 1.2e6, 0.35e6, 0.68
    m_vals = [16, 32, 64, 128, 256, 512]
    k_vals = [k_g_true + a_n0_true * (m ** alpha_true) for m in m_vals]
    fit = fit_inter_cluster_power_law(
        m_vals, k_vals, probe_n_layers=[13] * len(m_vals), fit_max_m=64, extrapolate_m=(128, 256, 512)
    )
    assert fit["at_bound"] is False and fit["at_bound_parameters"] == []
    assert fit["alpha"] == pytest.approx(alpha_true, abs=1e-4)
    assert fit["K_global"] == pytest.approx(k_g_true, rel=1e-4)
    assert abs(fit["blind_extrapolation"]["512"]["relative_error"]) < 1e-4

    # Intra-cluster saturation s(n) = ln(n) / (ln(n) + kappa) -> s(1) = 0
    a_true, kappa_true, m_fix = 0.9e6, 2.4, 64
    n_vals = [1, 2, 4, 8, 16, 32, 64, 128]
    k_sat = [
        k_g_true + a_true * (m_fix ** alpha_true) * ((math.log(n) / (math.log(n) + kappa_true)) ** alpha_true if n > 1 else 0.0)
        for n in n_vals
    ]
    sat = solve_intra_cluster_saturation(
        n_vals, k_sat, probe_n_layers=[13] * len(n_vals), fixed_m=m_fix, k_global=k_g_true, alpha=alpha_true
    )
    assert sat["at_bound"] is False
    assert sat["s_at_n1"] == pytest.approx(0.0, abs=1e-8)
    assert sat["A_asymptotic_bits_per_cluster"] == pytest.approx(a_true, rel=1e-3)
    assert sat["kappa_log_saturation"] == pytest.approx(kappa_true, rel=1e-3)

    cond = compute_conditional_demand_reduction(10.0e6, 6.2e6, 10.1e6)
    assert cond["delta_K_cond"] == pytest.approx(3.8e6, abs=1e-6)
    assert cond["relative_reduction"] == pytest.approx(0.38, abs=1e-6)

    # Eq. (6) cluster-free passive-sampling power law + distribution pruning comparison
    b_true, beta_true = 420.0, 0.62
    d_vals = [500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000, 25_000_000]
    k_cf = [k_g_true + b_true * (d ** beta_true) for d in d_vals]
    cf_fit = fit_cluster_free_power_law(
        d_vals, k_cf, probe_n_layers=[13] * len(d_vals), fit_max_d=8_000_000, extrapolate_d=(25_000_000,)
    )
    assert cf_fit["at_bound"] is False and cf_fit["at_bound_parameters"] == []
    assert cf_fit["beta"] == pytest.approx(beta_true, abs=1e-3)
    assert abs(cf_fit["blind_extrapolation"]["25000000"]["relative_error"]) < 1e-3

    # Distribution pruning: Eq. (5) tracks capped cluster counts accurately while naive Eq. (6) D^beta underpredicts
    pruned_counts = [16] * 500
    eq5_true_k = k_g_true + a_true * ((500.0 * math.log(16.0) / (math.log(16.0) + kappa_true)) ** alpha_true)
    ev_p = evaluate_distribution_pruning(
        pruned_counts,
        d_pruned_tokens=1_500_000.0,
        k_reuse_obs_bits=eq5_true_k,
        cluster_fit_params={
            "K_global": k_g_true,
            "alpha": alpha_true,
            "A_asymptotic_bits_per_cluster": a_true,
            "kappa_log_saturation": kappa_true,
        },
        cluster_free_fit_params=cf_fit,
        unpruned_d_tokens=8_000_000.0,
        unpruned_k_reuse_bits=eq5_true_k * 1.05,
    )
    assert abs(ev_p["eq5_relative_error"]) < 1e-6
    assert ev_p["eq5_beats_eq6"] is True
    assert ev_p["token_retention_ratio"] == pytest.approx(1.5 / 8.0)


def test_dataset_bundle_npz_schema_load(tmp_path: Path) -> None:
    """Verify ClosedLoopCorpus.from_npz loads the closed-loop dataset bundle .npz schema."""
    npz_path = tmp_path / "holdout_F_1024.npz"
    np.savez(
        npz_path,
        tokens_flat=np.arange(15, dtype=np.uint8) % VOCAB_AA,
        offsets=np.array([0, 7, 15], dtype=np.int64),
        lengths=np.array([7, 8], dtype=np.int32),
        cluster_ids=np.array([0, 1], dtype=np.int32),
        cluster_names=np.array(["1.10.8", "2.40.50"], dtype=str),
        seq_ids=np.array(["domA", "domB"], dtype=str),
        ca_coords_flat=np.ones((15, 3), dtype=np.float32),
        coord_mask_flat=np.ones((15,), dtype=np.uint8),
        cath_topologies=np.array(["1.10.8", "2.40.50"], dtype=str),
    )
    corpus = ClosedLoopCorpus.from_npz(npz_path)
    assert corpus.n_sequences == 2
    assert corpus.total_tokens == 15
    assert list(corpus.cluster_ids) == ["1.10.8", "2.40.50"]
    assert list(corpus.fold_ids) == ["1.10.8", "2.40.50"]
    assert list(corpus.seq_ids) == ["domA", "domB"]
    assert corpus.has_3d and corpus.ca_coords_flat.shape == (15, 3)


def test_three_disjoint_holdout_sets_and_struct_3di_requirement(tmp_path: Path) -> None:
    from src.infosd.closed_loop.backbone import ProportionalConfig, ProportionalTransformer
    from src.infosd.closed_loop.data import evaluate_holdout_sets_nll, load_holdout_sets

    hdir = tmp_path / "holdouts"
    hdir.mkdir()
    for idx in range(3):
        p = hdir / f"holdout_H_set{idx}.npz"
        rng = np.random.Generator(np.random.PCG64(500 + idx))
        seqs = rng.integers(0, VOCAB_AA, size=(6, 16), dtype=np.uint8)
        offsets = np.arange(0, 7 * 16, 16, dtype=np.int64)
        np.savez(
            p,
            tokens_flat=seqs.reshape(-1),
            offsets=offsets,
            lengths=np.full(6, 16, dtype=np.int32),
            cluster_ids=np.array([f"h_{idx}_{i}" for i in range(6)]),
        )
    sets = load_holdout_sets(hdir / "holdout_H_set0.npz")
    assert len(sets) == 3
    comma_sets = load_holdout_sets(f"{hdir / 'holdout_H_set0.npz'},{hdir / 'holdout_H_set2.npz'}")
    assert len(comma_sets) == 2
    m = ProportionalTransformer(ProportionalConfig(n_layers=1, objective="mlm_15")).eval()
    ev3 = evaluate_holdout_sets_nll(
        m, sets, objective="mlm_15", eval_mode="7pass", precision="fp32", eval_temperature_calibration=True
    )
    assert ev3["n_holdout_sets"] == 3
    assert len(ev3["loss_bits_per_res_per_set"]) == 3
    assert ev3["loss_bits_per_res"] == pytest.approx(sum(ev3["loss_bits_per_res_per_set"]) / 3.0)
    assert ev3["loss_bits_per_res_se_3set"] >= 0.0

    rng = np.random.Generator(np.random.PCG64(900))
    n_seq, seq_len = 24, 16
    toks = rng.integers(0, VOCAB_AA, size=(n_seq, seq_len), dtype=np.uint8)
    cas = rng.standard_normal((n_seq, seq_len, 3)).astype(np.float32) * 3.0

    # Natural corpus lacking struct_3di_flat MUST fail fast rather than silently quantizing CA!
    no_3di_c = ClosedLoopCorpus.from_sequences(list(toks), ca_coords_list=list(cas))
    with pytest.raises(ValueError, match="struct_3di_flat"):
        no_3di_c.ensure_struct_3di()


def test_preregistered_p_star_from_receipts(tmp_path: Path) -> None:
    """Verify Eq. (5) + Eq. (3) P* pre-registration and fail-fast on missing supply calibration."""
    import json
    from scripts.closed_loop.run_alignment_dynamics import compute_all_preregistered_p_star, main as align_main

    dem_dir = tmp_path / "dem"
    sup_dir = tmp_path / "sup"
    bun_dir = tmp_path / "bundle" / "supply_demand_alignment"
    dem_dir.mkdir()
    sup_dir.mkdir()
    bun_dir.mkdir(parents=True)

    # Write toy 64-cluster and 1024-cluster corpora to provide cluster count histograms
    for m_cl, fn in ((64, "train_m64_16m.npz"), (1024, "train_m1024_16m.npz")):
        n_per = 10
        tot = m_cl * n_per
        np.savez(
            bun_dir / fn,
            tokens_flat=np.zeros(tot * 8, dtype=np.uint8),
            offsets=np.arange(0, (tot + 1) * 8, 8, dtype=np.int64),
            lengths=np.full(tot, 8, dtype=np.int32),
            cluster_ids=np.repeat(np.arange(m_cl, dtype=np.int32), n_per),
            cluster_names=np.array([f"CATH:1.10.{k}" for k in range(m_cl)], dtype=str),
        )

    (dem_dir / "inter.json").write_text(
        json.dumps({"experiment": "demand_inter_cluster_power_law", "power_law_fit": {"K_global": 200_000.0, "alpha": 0.7}}),
        encoding="utf-8",
    )
    (dem_dir / "intra.json").write_text(
        json.dumps({
            "experiment": "demand_intra_cluster_saturation",
            "runs": [{"M_clusters": 64, "n_per_cluster": 1, "K_reuse": 200_000.0}],
            "saturation_fit": {"A_asymptotic_bits_per_cluster": 50_000.0, "kappa_log_saturation": 2.0},
        }),
        encoding="utf-8",
    )
    # Missing supply c_inf must fail fast!
    with pytest.raises(ValueError, match="missing calibrated measurements"):
        compute_all_preregistered_p_star(dem_dir, sup_dir, bundle_dir=tmp_path / "bundle")

    for obj, c_val, trajectory in (
        ("ar", 3.2, [(0, 0.0), (150, 1.4), (400, 3.2), (800, 3.2)]),
        ("mlm_15", 0.72, [(0, 0.0), (150, 0.01), (1500, 0.45), (2500, 0.72), (5000, 0.72)]),
        ("oa_uniform", 0.27, [(0, 0.0), (150, 0.0), (1500, 0.0), (10000, 0.27), (20000, 0.27)]),
    ):
        (sup_dir / f"c_{obj}.json").write_text(
            json.dumps(
                {
                    "experiment": "supply_capacity_calibration",
                    "objective": obj,
                    "n_layers": 1,
                    "P": 1000,
                    "P_core": 1000,
                    "D_H0_over_P": 10.0 * c_val,
                    "lr_scaling_mode": "smooth_width",
                    "lr_mult_vs_width_law": 1.0,
                    "c_inf": c_val,
                    "steps_per_epoch": 25,
                    "converged_plateau": True,
                    "trajectory": [{"epoch": epoch, "c": c} for epoch, c in trajectory],
                }
            ),
            encoding="utf-8",
        )
    (dem_dir / "deranged_se3.json").write_text(
        json.dumps({
            "M_clusters": 64, "D_tokens": 16_000_000, "target_mode": "seq",
            "struct_mode": "se3_jitter", "condition_mode": "deranged_se3", "K_reuse": 1.0,
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"K_reuse\(M=64, 16M \| se3_jitter\)"):
        compute_all_preregistered_p_star(dem_dir, sup_dir, bundle_dir=tmp_path / "bundle")

    (dem_dir / "cond_m64.json").write_text(
        json.dumps({
            "experiment": "demand_conditional_reduction",
            "conditional_demand_summary": {
                "delta_K_cond": 150_000.0,
                "by_mode": {"se3_jitter": {"delta_K_cond": 150_000.0}},
            },
        }),
        encoding="utf-8",
    )
    p_doc = compute_all_preregistered_p_star(dem_dir, sup_dir, bundle_dir=tmp_path / "bundle")
    assert p_doc["K_reuse_m64"] > 200_000.0  # did NOT grab the n=1 200k run!
    assert p_doc["K_reuse_m1024"] > p_doc["K_reuse_m64"]
    assert p_doc["groups"]["m64_se3_mlm15"]["P_star"] < p_doc["groups"]["m64_mlm15"]["P_star"]

    # Dual eta / P* basis verification (asymptotic c_inf AND 150-epoch matched 37,500-step c_eff_150ep)
    assert p_doc["c_eff_150ep_by_objective"]["ar"] == pytest.approx(3.2)  # converged at ep 800 (20k < 37.5k steps)
    assert p_doc["c_eff_150ep_by_objective"]["mlm_15"] == pytest.approx(0.45)  # ep 1500 * 25 = 37,500 steps
    assert p_doc["c_eff_150ep_by_objective"]["oa_uniform"] == pytest.approx(0.0)
    g_mlm = p_doc["groups"]["m64_mlm15"]
    assert g_mlm["P_star_c_inf"] == pytest.approx(g_mlm["P_star"])
    assert g_mlm["c_150_status"] == "measured"
    assert g_mlm["P_star_c_150"] == pytest.approx(g_mlm["K_reuse"] / 0.45)
    assert g_mlm["eta_c_150_by_L"]["8"] < g_mlm["eta_c_inf_by_L"]["8"]
    g_mdm = p_doc["groups"]["m64_mdm"]
    assert g_mdm["c_150_status"] == "pre_takeoff"
    assert g_mdm["P_star_c_150"] is None
    assert g_mdm["eta_c_150_by_L"]["8"] == pytest.approx(0.0)

    frozen = tmp_path / "preregistered_p_star.json"
    frozen.write_text(json.dumps({"frozen": True}), encoding="utf-8")
    args = [
        "--compute-p-star-only", "--demand-dir", str(dem_dir), "--supply-dir", str(sup_dir),
        "--bundle-dir", str(tmp_path / "bundle"), "--output-json", str(frozen),
    ]
    with pytest.raises(FileExistsError, match="--overwrite-p-star"):
        align_main(args)
    assert align_main([*args, "--overwrite-p-star"]) == 0
    assert json.loads(frozen.read_text(encoding="utf-8"))["groups"] == p_doc["groups"]


def test_alignment_defaults_and_inter_cluster_packed_round_trip(tmp_path: Path) -> None:
    import json
    from scripts.closed_loop.build_curated_datasets import INTER_M_LADDER, _unpack_existing_npz, emit_packed_npz
    from src.infosd.closed_loop.alignment import AlignmentRunConfig
    repo_root = Path(__file__).resolve().parents[2]
    al_cfg_json = json.loads((repo_root / "configs/closed_loop/alignment_dynamics.json").read_text(encoding="utf-8"))
    assert al_cfg_json["weight_decay"] == 0.0
    assert AlignmentRunConfig(group_name="m64_mlm15", n_layers=1).weight_decay == 0.0
    assert list(INTER_M_LADDER) == [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

    # Verify _unpack_existing_npz round-trips packed .npz cleanly for emit-inter-m1024 prefix nesting
    rng = np.random.Generator(np.random.PCG64(77))
    p_npz = tmp_path / "m_prefix.npz"
    toks_l = [rng.integers(0, VOCAB_AA, size=60, dtype=np.uint8) for _ in range(4)]
    z1_l = [rng.integers(0, VOCAB_AA, size=60, dtype=np.uint8) for _ in range(4)]
    ca_l = [rng.standard_normal((60, 3)).astype(np.float32) for _ in range(4)]
    msk_l = [np.ones(60, dtype=np.uint8) for _ in range(4)]
    emit_packed_npz(
        p_npz,
        tokens_list=toks_l,
        z1_list=z1_l,
        ca_list=ca_l,
        mask_list=msk_l,
        plddt_list=[85.0] * 4,
        cluster_ids=[0, 0, 1, 1],
        cluster_names=["CATH:1.10.8.10", "PF:PF00069"],
        seq_ids=["s0", "s1", "s2", "s3"],
    )
    unp = _unpack_existing_npz(p_npz)
    assert unp["cluster_names"] == ["CATH:1.10.8.10", "PF:PF00069"]
    assert all(np.array_equal(a, b) for a, b in zip(unp["tokens_list"], toks_l))
    assert all(np.array_equal(a, b) for a, b in zip(unp["z1_list"], z1_l))


def test_calibrated_temperature_matches_7pass_eval() -> None:
    from src.infosd.closed_loop.backbone import ProportionalConfig, ProportionalTransformer
    from src.infosd.closed_loop.data import evaluate_corpus_nll

    rng = np.random.Generator(np.random.PCG64(909))
    seqs = [rng.integers(0, VOCAB_AA, size=20, dtype=np.uint8) for _ in range(24)]
    corp = ClosedLoopCorpus.from_sequences(seqs, cluster_ids=[f"c_{i % 4}" for i in range(24)])

    # 1) Verify evaluate_corpus_nll(..., temperature=tau_star) equals L_cal to < 1e-4
    torch.manual_seed(0)
    model = ProportionalTransformer(ProportionalConfig(n_layers=1, objective="mlm_15"))
    with torch.no_grad():
        model.lm_head.weight.mul_(25.0)  # intentionally overconfident logits so tau_star >> 1.0
    ev_raw = evaluate_corpus_nll(
        model, corp, objective="mlm_15", eval_mode="7pass", precision="fp32", eval_temperature_calibration=True
    )
    assert ev_raw["delta_cal"] > 0.01 and abs(ev_raw["tau_star"] - 1.0) > 0.1
    ev_at_tau = evaluate_corpus_nll(
        model,
        corp,
        objective="mlm_15",
        eval_mode="7pass",
        precision="fp32",
        eval_temperature_calibration=False,
        temperature=float(ev_raw["tau_star"]),
    )
    assert ev_at_tau["loss_bits_per_res"] == pytest.approx(ev_raw["L_cal"], abs=1e-4)


def test_separated_cluster_power_law_exact_recovery() -> None:

    # Verify fit_separated_cluster_power_law exact recovery of A * M^alpha
    from src.infosd.closed_loop.demand_fit import fit_separated_cluster_power_law

    m_s = [16, 32, 64, 128, 256, 512]
    k_cl_s = [4.2e4 * (m ** 0.7) for m in m_s]
    sfit = fit_separated_cluster_power_law(
        m_s, k_cl_s, probe_n_layers=[13] * len(m_s), fit_max_m=128, extrapolate_m=(256, 512)
    )
    assert sfit["alpha"] == pytest.approx(0.7, abs=1e-4)
    assert sfit["alpha_loglog"] == pytest.approx(0.7, abs=1e-4)
    assert abs(sfit["blind_extrapolation"]["512"]["relative_error"]) < 1e-4


def test_fit_min_m_64_to_512_blind_extrapolation_to_4096_and_slice_helper() -> None:
    """Verify fit_min_m=64, fit_max_m=512 ignores noisy M<64 startup points and extrapolates to 1024..4096."""
    from scripts.closed_loop.build_curated_datasets import _slice_unpacked_per_cluster, build_parser
    from src.infosd.closed_loop.demand_fit import fit_inter_cluster_power_law, fit_separated_cluster_power_law

    # Noisy low-M startup points (M=16, 32) intentionally corrupted; true curve holds on M in [64..4096]
    k_g_true, a_true, alpha_true = 1.5e6, 0.25e6, 0.65
    m_all = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    k_reuse = [
        (0.05e6 if m == 16 else (0.12e6 if m == 32 else k_g_true + a_true * (m ** alpha_true)))
        for m in m_all
    ]
    k_clust = [
        (0.02e6 if m == 16 else (0.05e6 if m == 32 else a_true * (m ** alpha_true)))
        for m in m_all
    ]

    fit_r = fit_inter_cluster_power_law(
        m_all, k_reuse, probe_n_layers=[13] * len(m_all), fit_min_m=64, fit_max_m=512, extrapolate_m=(1024, 2048, 4096)
    )
    assert fit_r["fit_m_values"] == [64, 128, 256, 512]
    assert fit_r["alpha"] == pytest.approx(alpha_true, abs=1e-4)
    assert fit_r["K_global"] == pytest.approx(k_g_true, rel=1e-4)
    for m_ex in ("1024", "2048", "4096"):
        assert abs(fit_r["blind_extrapolation"][m_ex]["relative_error"]) < 1e-4

    fit_c = fit_separated_cluster_power_law(
        m_all, k_clust, probe_n_layers=[13] * len(m_all), fit_min_m=64, fit_max_m=512, extrapolate_m=(1024, 2048, 4096)
    )
    assert fit_c["fit_m_values"] == [64, 128, 256, 512]
    assert fit_c["alpha"] == pytest.approx(alpha_true, abs=1e-4)
    for m_ex in ("1024", "2048", "4096"):
        assert abs(fit_c["blind_extrapolation"][m_ex]["relative_error"]) < 1e-4

    # Verify emit-inter-extended CLI registration & balanced per-cluster slicing helper
    parser = build_parser()
    ns = parser.parse_args(
        [
            "emit-inter-extended",
            "--cache-dir", "/tmp/c",
            "--acc-fam-tsv-gz", "/tmp/a.tsv.gz",
            "--benchmarks-dir", "/tmp/b",
            "--diamond-bin", "/tmp/dmnd",
            "--foldseek-bin", "/tmp/fs",
            "--output-dir", "/tmp/o",
            "--work-dir", "/tmp/w",
        ]
    )
    assert ns.cmd == "emit-inter-extended"
    unp = {
        "tokens_list": [np.zeros(4, dtype=np.uint8) for _ in range(8)],
        "z1_list": [np.zeros(4, dtype=np.uint8) for _ in range(8)],
        "ca_list": [np.zeros((4, 3), dtype=np.float32) for _ in range(8)],
        "mask_list": [np.ones(4, dtype=np.uint8) for _ in range(8)],
        "plddt_list": [90.0] * 8,
        "cluster_ids": [0, 0, 0, 0, 1, 1, 1, 1],
        "cluster_names": ["CATH:1.10.8.10", "PF:PF00069"],
        "seq_ids": [f"s{i}" for i in range(8)],
    }
    sl = _slice_unpacked_per_cluster(unp, 2)
    assert sl["cluster_ids"] == [0, 0, 1, 1] and sl["seq_ids"] == ["s0", "s1", "s4", "s5"]


def test_intra_cluster_saturation_and_synthetic_comparison(tmp_path: Path) -> None:
    import json
    from scripts.closed_loop.analyze_closed_loop import build_synthetic_positive_control_comparison
    from scripts.closed_loop.build_curated_datasets import _order_nested_length_matched, build_parser
    # 3) emit-intra-extended CLI registration & nested length-matched prefix ordering
    parser = build_parser()
    ns = parser.parse_args(
        [
            "emit-intra-extended",
            "--cache-dir", "/tmp/c",
            "--acc-fam-tsv-gz", "/tmp/a.tsv.gz",
            "--benchmarks-dir", "/tmp/b",
            "--diamond-bin", "/tmp/dmnd",
            "--foldseek-bin", "/tmp/fs",
            "--output-dir", "/tmp/o",
            "--work-dir", "/tmp/w",
        ]
    )
    assert ns.cmd == "emit-intra-extended"
    lens_arr = np.array([100, 200, 300, 400, 250, 150, 350, 260], dtype=np.int32)
    ordered = _order_nested_length_matched(list(range(8)), lens_arr, target_mean_len=250.0)
    assert sorted(ordered) == list(range(8))
    assert int(lens_arr[ordered[0]]) == 250
    for n_pref in (1, 2, 4, 8):
        assert abs(float(lens_arr[ordered[:n_pref]].mean()) - 250.0) <= 15.0

    # 4) solve_intra_cluster_saturation dual fit (subtracted + direct F-separated K_cluster) up to n=256, M=512
    a_true, kappa_true, alpha_true, m_fix, k_g_true = 1.8e5, 2.2, 0.65, 512, 3.0e6
    n_vals = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    k_cl_direct = [
        a_true * (m_fix ** alpha_true) * ((math.log(n) / (math.log(n) + kappa_true)) ** alpha_true if n > 1 else 0.0)
        for n in n_vals
    ]
    # Simulate small-n K_global(D_n) < K_global so subtracted fit clips n=2, while direct K_cluster stays exact
    k_reuse_obs = [
        (0.4 * k_g_true if n <= 2 else k_g_true) + kc
        for n, kc in zip(n_vals, k_cl_direct)
    ]
    sat = solve_intra_cluster_saturation(
        n_vals,
        k_reuse_obs,
        probe_n_layers=[13] * len(n_vals),
        fixed_m=m_fix,
        k_global=k_g_true,
        alpha=alpha_true,
        k_cluster_direct_bits=k_cl_direct,
    )
    assert "direct_k_cluster_fit" in sat
    dfit = sat["direct_k_cluster_fit"]
    assert dfit["s_at_n1"] == pytest.approx(0.0, abs=1e-8)
    assert dfit["A_asymptotic_bits_per_cluster"] == pytest.approx(a_true, rel=1e-3)
    assert dfit["kappa_log_saturation"] == pytest.approx(kappa_true, rel=1e-3)
    assert dfit["fit_r2"] > 0.9999

    # 5) synthetic_positive_control_comparison.json generation
    dem_dir = tmp_path / "dem_syn"
    syn_dir = dem_dir / "synthetic_controls"
    syn_dir.mkdir(parents=True)
    gt_payload = {
        "experiment": "synthetic_pools_ground_truth_summary",
        "pools": {
            "alpha_0p7": {
                "alpha": 0.7,
                "ground_truth_entropies": {"L_F_star": 3.505, "L_H_mixture_seen": 2.648},
                "true_demand": {
                    "grid": {
                        "M64": {"n96": {"K_global_true_Mbit": 0.05, "K_cluster_true_Mbit": 0.12, "K_cluster_motif_only_Mbit": 0.08, "K_reuse_true_Mbit": 0.17, "L_F_ideal_D": 3.51, "L_H_ideal_D": 2.66}},
                        "M128": {"n96": {"K_global_true_Mbit": 0.06, "K_cluster_true_Mbit": 0.20, "K_cluster_motif_only_Mbit": 0.13, "K_reuse_true_Mbit": 0.26, "L_F_ideal_D": 3.51, "L_H_ideal_D": 2.66}},
                        "M256": {"n96": {"K_global_true_Mbit": 0.07, "K_cluster_true_Mbit": 0.33, "K_cluster_motif_only_Mbit": 0.21, "K_reuse_true_Mbit": 0.40, "L_F_ideal_D": 3.51, "L_H_ideal_D": 2.66}},
                    },
                    "power_law_fits": {
                        "n96": {"alpha_true_fit": 0.73, "alpha_true_fit_K_reuse": 0.70, "alpha_motif_only_fit": 0.70, "alpha_motif_only_k_fit": 0.69}
                    },
                },
            }
        },
    }
    (syn_dir / "synthetic_pools_ground_truth_summary.json").write_text(json.dumps(gt_payload), encoding="utf-8")
    for m_v, kc_m in ((64, 0.11e6), (128, 0.18e6), (256, 0.30e6)):
        (syn_dir / f"synthetic_alpha_0p7_m{m_v}_n96_L13_block_step_ladder.json").write_text(
            json.dumps(
                {
                    "corpus_kind": "synthetic",
                    "alpha": 0.7,
                    "M_clusters": m_v,
                    "n_per_cluster": 96,
                    "objective": "mlm_15",
                    "estimator": "block_step_ladder",
                    "n_layers": 13,
                    "L_D": 2.67,
                    "L_D_cal": 2.66,
                    "L_F": 3.55,
                    "L_F_cal": 3.52,
                    "delta_cal_final": 0.02,
                    "K_reuse": 0.05e6 + kc_m,
                    "K_global": 0.05e6,
                    "K_cluster": kc_m,
                    "K_cluster_res001": kc_m * 0.99,
                }
            ),
            encoding="utf-8",
        )
    cmp_doc = build_synthetic_positive_control_comparison(dem_dir)
    assert cmp_doc is not None
    assert cmp_doc["n_paired_runs"] == 3
    assert (syn_dir / "synthetic_positive_control_comparison.json").is_file()
    assert (syn_dir / "synthetic_positive_control_comparison.json.sha256").is_file()
    assert cmp_doc["K_reuse_quadrature_conventions"] == ["nodal_trapezoid"]
    assert cmp_doc["demand_receipts_refused"] == []
    series = cmp_doc["by_alpha_series"]["alpha_0.70_n96_mlm_15_block_step_ladder"]
    assert series["ground_truth_summary"]["alpha_true_fit"] == pytest.approx(0.73)
    assert series["ground_truth_summary"]["alpha_motif_only_k_fit"] == pytest.approx(0.69)
    assert series["K_reuse_quadrature_convention"] == "nodal_trapezoid"
    assert series["empirical_fits"]["cluster_power_law_fit"]["alpha"] == pytest.approx(0.72, abs=0.05)
    assert series["empirical_fits"]["cluster_power_law_fit"]["at_bound"] is False


def test_pure_python_natural_extrapolation_suite_e2e(tmp_path: Path) -> None:
    """Verify pure-Python build-natural-extrapolation-suite directly from struct3d_shards with zero external binaries."""
    import hashlib
    import json
    from scripts.closed_loop.build_curated_datasets import (
        build_parser,
        decode_tokens,
        emit_packed_npz,
        family_str_to_uint32,
    )

    rng = np.random.Generator(np.random.PCG64(31415))
    shards_dir = tmp_path / "struct3d_shards"
    holdouts_dir = tmp_path / "holdouts"
    out_dir = tmp_path / "out_suite"
    s0_dir = shards_dir / "foldseek_cath50_000"
    s0_dir.mkdir(parents=True)
    holdouts_dir.mkdir(parents=True)

    # Create 3 holdout_F & holdout_H sets (lengths 60 >= MIN_LEN=50)
    f_seq = rng.integers(0, 20, size=60, dtype=np.uint8)
    for s_id in range(3):
        t_f = [f_seq.copy() if s_id == 0 else rng.integers(0, 20, size=60, dtype=np.uint8)]
        z_f = [rng.integers(0, 20, size=60, dtype=np.uint8)]
        ca_f = [rng.standard_normal((60, 3)).astype(np.float32)]
        mk_f = [np.ones(60, dtype=np.uint8)]
        emit_packed_npz(
            holdouts_dir / f"holdout_F_set{s_id}.npz",
            tokens_list=t_f,
            z1_list=z_f,
            ca_list=ca_f,
            mask_list=mk_f,
            plddt_list=[95.0],
            cluster_ids=[0],
            cluster_names=["CATH:9.99.99.10"],
            seq_ids=[f"hf_{s_id}"],
        )
        emit_packed_npz(
            holdouts_dir / f"holdout_H_set{s_id}.npz",
            tokens_list=[rng.integers(0, 20, size=60, dtype=np.uint8)],
            z1_list=z_f,
            ca_list=ca_f,
            mask_list=mk_f,
            plddt_list=[95.0],
            cluster_ids=[0],
            cluster_names=["CATH:1.10.8.10"],
            seq_ids=[f"hh_{s_id}"],
        )

    # Build one synthetic struct3d shard with 4 curated families (30 chains each) + 1 leaked F chain (must be evicted!)
    toks_l, z1_l, ncaco_l, msk_l, fids_l, shas_l = [], [], [], [], [], []
    for fam_i in range(4):
        fam_str = f"CATH:1.10.{fam_i + 1}.10"
        fid_u32 = family_str_to_uint32(fam_str)
        for _ in range(30):
            t = rng.integers(0, 20, size=60, dtype=np.uint8)
            z = rng.integers(0, 20, size=60, dtype=np.uint8)
            ncaco = rng.standard_normal((60, 4, 3)).astype(np.float16)
            mk = np.ones(60, dtype=np.uint8)
            sha = np.frombuffer(hashlib.sha256(decode_tokens(t).encode("ascii")).digest(), dtype=np.uint8)
            toks_l.append(t)
            z1_l.append(z)
            ncaco_l.append(ncaco)
            msk_l.append(mk)
            fids_l.append(fid_u32)
            shas_l.append(sha)
    # Append leaked exact copy of f_seq under a non-heldout family -> MUST be evicted!
    toks_l.append(f_seq.copy())
    z1_l.append(rng.integers(0, 20, size=60, dtype=np.uint8))
    ncaco_l.append(rng.standard_normal((60, 4, 3)).astype(np.float16))
    msk_l.append(np.ones(60, dtype=np.uint8))
    fids_l.append(family_str_to_uint32("CATH:1.10.1.10"))
    shas_l.append(np.frombuffer(hashlib.sha256(decode_tokens(f_seq).encode("ascii")).digest(), dtype=np.uint8))

    n_c = len(toks_l)
    offs = np.arange(0, (n_c + 1) * 60, 60, dtype=np.int64)
    np.concatenate(toks_l).astype(np.uint8).tofile(s0_dir / "tokens.bin")
    np.concatenate(z1_l).astype(np.uint8).tofile(s0_dir / "z1_3di.bin")
    np.concatenate(ncaco_l, axis=0).astype(np.float16).tofile(s0_dir / "coords_ncaco.bin")
    np.concatenate(msk_l).astype(np.uint8).tofile(s0_dir / "coord_mask.bin")
    np.asarray(fids_l, dtype=np.uint32).tofile(s0_dir / "family_id.bin")
    np.stack(shas_l, axis=0).astype(np.uint8).tofile(s0_dir / "seq_sha256.bin")
    offs.tofile(s0_dir / "offsets.bin")
    (s0_dir / "shard_manifest.json").write_text(
        json.dumps({"source_tag": "foldseek_afdb_proteome_000", "structure_kind": "experimental", "n_chains": n_c}),
        encoding="utf-8",
    )
    # Add an extra curated .npz containing raw CATH (without prefix), Pfam (without prefix), AND forbidden OMG/ZLFAM rows
    extra_npz = tmp_path / "extra_curated.npz"
    ex_toks = [rng.integers(0, 20, size=60, dtype=np.uint8) for _ in range(14)]
    ex_fams = ["1.10.1.10"] * 2 + ["1.10.5.10"] * 4 + ["PF00069"] * 4 + ["OMG:bucket_1"] * 2 + ["ZLFAM_0001"] * 2
    np.savez(
        extra_npz,
        tokens_flat=np.concatenate(ex_toks).astype(np.uint8),
        offsets=np.arange(0, 15 * 60, 60, dtype=np.int64),
        lengths=np.full(14, 60, dtype=np.int32),
        cluster_ids=np.array(ex_fams, dtype=str),
    )

    parser = build_parser()
    args = parser.parse_args(
        [
            "build-natural-extrapolation-suite",
            "--shards-dir",
            str(shards_dir),
            "--holdouts-dir",
            str(holdouts_dir),
            "--extra-curated-npz",
            str(extra_npz),
            "--output-dir",
            str(out_dir),
            "--full-pool-target-tokens",
            "50000",
            "--seed",
            "99",
        ]
    )
    args.func(args)

    audit = json.loads((out_dir / "tier_uniformity_audit.json").read_text(encoding="utf-8"))
    assert audit["total_omg_count"] == 0
    assert audit["zero_leakage_summary"]["evicted_sha_dup_or_holdout"] >= 1
    assert audit["zero_leakage_summary"]["evicted_non_curated_or_zlfam_omg"] == 4
    assert audit["zero_leakage_summary"]["n_curated_pf_families"] == 1
    assert (out_dir / "demand_scaling" / "cath25m_full" / "train_25m.npz").is_file()
    cc_doc = json.loads((out_dir / "demand_scaling" / "cath25m_full" / "cluster_counts.json").read_text(encoding="utf-8"))
    assert all(k.startswith("CATH:") for k in cc_doc["cluster_counts"])
    assert (out_dir / "demand_scaling" / "distribution_pruned" / "train_pruned_ncap8.npz").is_file()
    assert (out_dir / "demand_scaling" / "distribution_pruned" / "train_pruned_ncap16.npz").is_file()
    assert (out_dir / "demand_scaling" / "distribution_pruned" / "train_unpruned_matched_ncap8.npz").is_file()
    assert (out_dir / "demand_scaling" / "distribution_pruned" / "train_unpruned_matched_ncap16.npz").is_file()
    assert (out_dir / "demand_scaling" / "distribution_pruned" / "reserved_pruned_ncap16_set0.npz").is_file()
    assert (out_dir / "demand_scaling" / "distribution_pruned" / "pruning_cluster_counts.json").is_file()
    assert (out_dir / "demand_scaling" / "cluster_free" / "cluster_free_manifest.json").is_file()


def _ddp_sharded_cal_worker(rank: int, world: int, port: int, ref_l_cal: float, ref_tau: float) -> None:
    import datetime
    import os
    import torch.distributed as dist
    from src.infosd.closed_loop.data import sharded_gpu_temperature_calibration

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=15))
    try:
        torch.manual_seed(2026)
        logits_all = torch.randn(3000, VOCAB_AA) * 1.9
        targets_all = torch.randint(0, VOCAB_AA, (3000,))
        logits_all[torch.arange(3000), targets_all] += 2.5
        my_logits = logits_all[rank::world]
        my_targets = targets_all[rank::world]
        res = sharded_gpu_temperature_calibration(my_logits, my_targets, device=torch.device("cpu"))
        assert abs(res["L_cal"] - ref_l_cal) < 1e-5
        assert abs(math.log(res["tau_star"]) - math.log(ref_tau)) < 5e-3
    finally:
        dist.destroy_process_group()


def test_sharded_temperature_calibration_parity_single_and_ddp() -> None:
    """Verify sharded GPU temperature calibration matches golden_section_temperature_calibration to < 1e-5 bits/res."""
    import socket
    import torch.multiprocessing as mp
    from src.infosd.closed_loop.data import sharded_gpu_temperature_calibration

    torch.manual_seed(2026)
    logits = torch.randn(3000, VOCAB_AA) * 1.9
    targets = torch.randint(0, VOCAB_AA, (3000,))
    logits[torch.arange(3000), targets] += 2.5
    ref = golden_section_temperature_calibration(logits, targets)
    sh = sharded_gpu_temperature_calibration(logits, targets, device=torch.device("cpu"))
    assert abs(sh["L_cal"] - ref["L_cal"]) < 1e-5
    assert abs(sh["L_raw"] - ref["L_raw"]) < 1e-6
    assert abs(sh["delta_cal"] - ref["delta_cal"]) < 1e-5
    assert abs(math.log(sh["tau_star"]) - math.log(ref["tau_star"])) < 5e-3

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    mp.spawn(_ddp_sharded_cal_worker, args=(2, port, ref["L_cal"], ref["tau_star"]), nprocs=2, join=True)


def test_parameter_counts_chain_rule_and_synchronous_masking() -> None:
    from src.infosd.closed_loop.backbone import (
        ProportionalConfig,
        ProportionalTransformer,
        count_proportional_parameters,
    )
    from src.infosd.closed_loop.data import prepare_closed_loop_batch
    # 1) ProportionalConfig.exact_total_params matches count_proportional_parameters across all modes
    for mode_kw in (
        {"n_layers": 2, "struct_mode": "none"},
        {"n_layers": 2, "struct_mode": "discrete_3di"},
        {"n_layers": 2, "struct_mode": "se3_jitter", "use_se3": True},
        {"n_layers": 2, "cond_seq": True},
        {"n_layers": 2, "dual_head_3di": True},
        {"n_layers": 2, "continuous_out_dim": 3},
        {"n_layers": 2, "output_vocab_size": 128},
    ):
        mc = ProportionalConfig(**mode_kw)
        m = ProportionalTransformer(mc)
        counted = count_proportional_parameters(m)["n_params_total"]
        assert mc.exact_total_params == counted, f"Mismatch for {mode_kw}: {mc.exact_total_params} vs {counted}"

    # 2) k_c > k_u violates the chain rule, so Eq. (7) refuses to report a signed reduction: a
    #    conditional description length cannot exceed the unconditional one, and the observed excess
    #    means the two integrals are not on a common code-length scale.
    neg_cond = compute_conditional_demand_reduction(10.0e6, 11.5e6, 10.2e6)
    assert neg_cond["delta_K_cond"] is None
    assert neg_cond["relative_reduction"] is None
    assert neg_cond["chain_rule_violation"]["K_reuse_cond_bits"] == pytest.approx(11.5e6)
    assert neg_cond["chain_rule_violation"]["excess_bits"] == pytest.approx(1.5e6, abs=1e-6)
    # 4) Synchronous dual-head masking: identical seed yields identical loss_mask on valid tokens
    toks = torch.randint(0, VOCAB_AA, (4, 24))
    s3di = torch.randint(0, VOCAB_AA, (4, 24))
    lens = torch.tensor([18, 24, 20, 15], dtype=torch.long)
    g = torch.Generator(device="cpu")
    for obj in ("mlm_15", "oa_uniform", "ar"):
        g.manual_seed(12345)
        b_s = prepare_closed_loop_batch(toks, lens, obj, generator=g)
        g.manual_seed(12345)
        b_x = prepare_closed_loop_batch(s3di, lens, obj, generator=g)
        assert torch.equal(b_s.loss_mask, b_x.loss_mask), f"Async mask for {obj}"


def test_matched_unpruned_control(tmp_path: Path) -> None:
    from scripts.closed_loop.build_curated_datasets import build_parser, emit_packed_npz

    rng = np.random.default_rng(5150)
    ds_root = tmp_path / "demand_scaling"
    c25_dir = ds_root / "cath25m_full"
    dp_dir = ds_root / "distribution_pruned"
    c25_dir.mkdir(parents=True)
    dp_dir.mkdir(parents=True)
    # Heavy-tailed cluster pool: cluster 0 has 12 seqs, clusters 1..5 have 2 seqs each (total 22 seqs)
    cids_pool = [0] * 12 + [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    cnames_pool = [f"CATH:1.10.{k}.10" for k in range(6)]
    toks_pool = [rng.integers(0, VOCAB_AA, size=60, dtype=np.uint8) for _ in range(len(cids_pool))]
    z1_pool = [rng.integers(0, VOCAB_AA, size=60, dtype=np.uint8) for _ in range(len(cids_pool))]
    ca_pool = [rng.standard_normal((60, 3)).astype(np.float32) for _ in range(len(cids_pool))]
    mk_pool = [np.ones(60, dtype=np.uint8) for _ in range(len(cids_pool))]
    emit_packed_npz(
        c25_dir / "train_25m.npz",
        tokens_list=toks_pool,
        z1_list=z1_pool,
        ca_list=ca_pool,
        mask_list=mk_pool,
        plddt_list=[90.0] * len(cids_pool),
        cluster_ids=cids_pool,
        cluster_names=cnames_pool,
        seq_ids=[f"p_{i}" for i in range(len(cids_pool))],
    )
    for s_i in range(3):
        emit_packed_npz(
            c25_dir / f"reserved_25m_set{s_i}.npz",
            tokens_list=toks_pool[:4],
            z1_list=z1_pool[:4],
            ca_list=ca_pool[:4],
            mask_list=mk_pool[:4],
            plddt_list=[90.0] * 4,
            cluster_ids=cids_pool[:4],
            cluster_names=cnames_pool,
            seq_ids=[f"r_{s_i}_{i}" for i in range(4)],
        )
    # Emit pruned n_cap=4 (4 + 10 = 14 seqs)
    keep_idx = list(range(4)) + list(range(12, 22))
    emit_packed_npz(
        dp_dir / "train_pruned_ncap4.npz",
        tokens_list=[toks_pool[i] for i in keep_idx],
        z1_list=[z1_pool[i] for i in keep_idx],
        ca_list=[ca_pool[i] for i in keep_idx],
        mask_list=[mk_pool[i] for i in keep_idx],
        plddt_list=[90.0] * len(keep_idx),
        cluster_ids=[cids_pool[i] for i in keep_idx],
        cluster_names=cnames_pool,
        seq_ids=[f"p_{i}" for i in keep_idx],
    )
    bp = build_parser()
    ns_em = bp.parse_args(
        [
            "emit-unpruned-matched-controls",
            "--full-train-npz", str(c25_dir / "train_25m.npz"),
            "--pruned-dir", str(dp_dir),
            "--seed", "42",
        ]
    )
    ns_em.func(ns_em)
    matched_c = ClosedLoopCorpus.from_npz(dp_dir / "train_unpruned_matched_ncap4.npz")
    pruned_c = ClosedLoopCorpus.from_npz(dp_dir / "train_pruned_ncap4.npz")
    assert abs(matched_c.n_sequences - pruned_c.n_sequences) <= 1
    assert matched_c.total_tokens == pruned_c.total_tokens



def test_heavy_tail_pruning_control(tmp_path: Path) -> None:
    import json
    from scripts.closed_loop.build_curated_datasets import build_parser, emit_packed_npz

    rng = np.random.default_rng(716)
    h_dir = tmp_path / "holdouts"
    out_dir = tmp_path / "heavy_out"
    h_dir.mkdir()
    L_seq = 60

    def _mk_seq() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            rng.integers(0, VOCAB_AA, size=L_seq, dtype=np.uint8),
            rng.integers(0, VOCAB_AA, size=L_seq, dtype=np.uint8),
            rng.standard_normal((L_seq, 3)).astype(np.float32),
            np.ones(L_seq, dtype=np.uint8),
        )

    f_leaked_tok = rng.integers(0, VOCAB_AA, size=L_seq, dtype=np.uint8)
    for s_id in range(3):
        t0, z0, c0, m0 = _mk_seq()
        emit_packed_npz(
            h_dir / f"holdout_F_set{s_id}.npz",
            tokens_list=[f_leaked_tok.copy() if s_id == 0 else t0],
            z1_list=[z0],
            ca_list=[c0],
            mask_list=[m0],
            plddt_list=[90.0],
            cluster_ids=[0],
            cluster_names=["CATH:9.99.99.10"],
            seq_ids=[f"hf_{s_id}"],
        )

    # Head deep pool: 4 families x 40 seqs (with 3x2 disjoint holdout_H seqs per family)
    head_fams = [f"CATH:1.10.{k + 1}.10" for k in range(4)]
    for s_id in range(3):
        ht, hz, hc, hm, hcid, hsid = [], [], [], [], [], []
        for fi in range(4):
            for j in range(2):
                t, z, c, m = _mk_seq()
                ht.append(t); hz.append(z); hc.append(c); hm.append(m)
                hcid.append(fi); hsid.append(f"hh_{s_id}_{fi}_{j}")
        emit_packed_npz(
            h_dir / f"holdout_H_set{s_id}.npz",
            tokens_list=ht, z1_list=hz, ca_list=hc, mask_list=hm,
            plddt_list=[90.0] * len(ht), cluster_ids=hcid, cluster_names=head_fams, seq_ids=hsid,
        )

    m64_t, m64_z, m64_c, m64_m, m64_cid, m64_sid = [], [], [], [], [], []
    for fi in range(4):
        for j in range(40):
            t, z, c, m = _mk_seq()
            m64_t.append(t); m64_z.append(z); m64_c.append(c); m64_m.append(m)
            m64_cid.append(fi); m64_sid.append(f"hd_{fi}_{j}")
    m64_npz = tmp_path / "train_m64_deep.npz"
    emit_packed_npz(
        m64_npz,
        tokens_list=m64_t, z1_list=m64_z, ca_list=m64_c, mask_list=m64_m,
        plddt_list=[90.0] * len(m64_t), cluster_ids=m64_cid, cluster_names=head_fams, seq_ids=m64_sid,
    )

    # Tail pool: 12 valid curated families x 20 seqs + 1 OMG family + 1 F-leaked family + 1 exact F-leaked seq
    tail_fams = [f"CATH:2.20.{k + 1}.10" for k in range(12)] + ["OMG:bad_bucket", "CATH:9.99.99.20"]
    tl_t, tl_z, tl_c, tl_m, tl_cid, tl_sid = [], [], [], [], [], []
    for fi in range(len(tail_fams)):
        for j in range(20):
            t, z, c, m = _mk_seq()
            if fi == 0 and j == 0:
                t = f_leaked_tok.copy()  # exact SHA duplicate of holdout_F -> must be evicted!
            tl_t.append(t); tl_z.append(z); tl_c.append(c); tl_m.append(m)
            tl_cid.append(fi); tl_sid.append(f"tl_{fi}_{j}")
    tail_npz = tmp_path / "train_tail_pool.npz"
    n_tl = len(tl_t)
    np.savez(
        tail_npz,
        tokens_flat=np.concatenate(tl_t).astype(np.uint8),
        struct_3di_flat=np.concatenate(tl_z).astype(np.uint8),
        ca_coords_flat=np.concatenate(tl_c, axis=0).astype(np.float32),
        coord_mask_flat=np.concatenate(tl_m).astype(np.uint8),
        offsets=np.arange(0, (n_tl + 1) * L_seq, L_seq, dtype=np.int64),
        lengths=np.full(n_tl, L_seq, dtype=np.int32),
        plddt=np.full(n_tl, 90.0, dtype=np.float32),
        cluster_ids=np.asarray(tl_cid, dtype=np.int32),
        cluster_names=np.asarray(tail_fams, dtype=str),
        seq_ids=np.asarray(tl_sid, dtype=str),
    )

    bp = build_parser()
    ns = bp.parse_args(
        [
            "emit-heavy-tail-pruning-control",
            "--m64-deep-npz", str(m64_npz),
            "--tail-pool-npz", str(tail_npz),
            "--holdouts-dir", str(h_dir),
            "--output-dir", str(out_dir),
            "--n-tail-families", "10",
            "--n-cap", "8",
            "--n-res-per-set", "2",
            "--seed", "42",
        ]
    )
    ns.func(ns)

    hdoc = json.loads((out_dir / "heavy_cluster_counts.json").read_text(encoding="utf-8"))
    assert hdoc["omg_count"] == 0
    assert hdoc["n_head_families"] == 4
    assert hdoc["n_tail_families"] == 10
    assert hdoc["n_total_families"] == 14
    assert hdoc["head_token_fraction_full"] == pytest.approx(160.0 / 240.0, abs=1e-6)
    assert hdoc["pruned"]["n_sequences"] == 14 * 8
    assert hdoc["pruned"]["n_clusters"] == 14
    assert abs(hdoc["unpruned_matched"]["token_delta_vs_pruned"]) <= L_seq
    for s_id in range(3):
        rc = ClosedLoopCorpus.from_npz(out_dir / f"reserved_heavy_set{s_id}.npz")
        assert rc.n_sequences == 14 * 2
        assert np.unique(rc.cluster_ids).size == 14
    assert all(not f.startswith("OMG:") and not f.startswith("CATH:9.99.99") for f in hdoc["cluster_counts_full"])


def test_growth_law_fits_flag_bound_pinned_parameters() -> None:
    """Verify Eq. (5)/(6) fits refuse to present a bound-pinned exponent as an estimate (R3).

    Superlinear cluster growth and superlinear corpus growth both lie outside the theory's bounded
    exponent set, so ``least_squares`` rests on the upper bound. Before this repair those fits
    reported ``alpha = 1.0000`` / ``beta = 1.0000`` with no indication they were pinned.
    """
    from src.infosd.closed_loop.demand_fit import fit_separated_cluster_power_law

    m_vals = [16, 32, 64, 128, 256, 512]
    depths = [13] * len(m_vals)

    # alpha pinned at its upper bound 1.0 and K_global at its lower bound 0 (data is pure M^1.6).
    fit = fit_inter_cluster_power_law(
        m_vals, [2.0e4 * (m ** 1.6) for m in m_vals], probe_n_layers=depths, fit_max_m=512, extrapolate_m=(1024,)
    )
    assert fit["at_bound"] is True
    assert set(fit["at_bound_parameters"]) == {"K_global", "alpha"}
    assert fit["alpha"] is None and fit["K_global"] is None
    assert fit["A_n0"] is None and fit["fit_r2"] is None
    assert fit["predictions_all_m"] == fit["blind_extrapolation"] == {}
    assert fit["bound_diagnostics"]["alpha"]["at_upper_bound"] is True
    assert fit["bound_diagnostics"]["alpha"]["value"] == pytest.approx(1.0, abs=1e-9)
    assert fit["bound_diagnostics"]["K_global"]["at_lower_bound"] is True

    # Separated-cluster alpha pinned at its 1.05 upper bound; the unbounded log-log readout stays.
    sfit = fit_separated_cluster_power_law(
        m_vals, [3.0e4 * (m ** 1.6) for m in m_vals], probe_n_layers=depths, extrapolate_m=(1024,)
    )
    assert sfit["at_bound"] is True and "alpha" in sfit["at_bound_parameters"]
    assert sfit["alpha"] is None
    assert sfit["A_n0"] is None and sfit["fit_r2"] is None
    assert sfit["predictions_all_m"] == sfit["blind_extrapolation"] == {}
    assert sfit["alpha_loglog"] == pytest.approx(1.6, abs=1e-6)

    # beta pinned at its upper bound 1.0 (data is superlinear in D).
    d_vals = [500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000]
    cf = fit_cluster_free_power_law(
        d_vals, [1.0e-3 * (d ** 1.4) for d in d_vals], probe_n_layers=depths[: len(d_vals)], extrapolate_d=(25_000_000,)
    )
    assert cf["at_bound"] is True and "beta" in cf["at_bound_parameters"]
    assert cf["beta"] is None
    assert cf["K_global"] is None and cf["B"] is None and cf["fit_r2"] is None
    assert cf["predictions_all_d"] == cf["blind_extrapolation"] == {}
    assert cf["bound_diagnostics"]["beta"]["rel_distance_to_upper"] == pytest.approx(0.0, abs=1e-9)

    n_vals = [1, 2, 4, 16, 64, 256]
    clusters = [10_000.0 * math.log(n) / (math.log(n) + 0.001) for n in n_vals]
    saturation = solve_intra_cluster_saturation(
        n_vals, [100.0 + k for k in clusters], probe_n_layers=None, fixed_m=16,
        k_global=100.0, alpha=1.0, k_cluster_direct_bits=clusters,
    )
    for branch in (saturation, saturation["direct_k_cluster_fit"]):
        assert branch["at_bound"] is True
        assert branch["A_asymptotic_bits_per_cluster"] is None
        assert branch["kappa_log_saturation"] is None
        assert branch["s_at_n1"] is None
        assert all(row["s_n_clarke_barron_fit"] is None and row["s_n_empirical"] is None for row in branch["by_n"])

    # A bound-pinned Eq. (5) fit cannot be consumed as an Eq. (5) prediction.
    from src.infosd.closed_loop.demand_fit import predict_corpus_k_reuse

    with pytest.raises(ValueError, match="bound_diagnostics"):
        predict_corpus_k_reuse(
            [16] * 100, k_global=fit["K_global"], a_asymp=0.9e6, alpha=fit["alpha"], kappa=2.4
        )


def test_growth_law_fits_refuse_mixed_probe_depth() -> None:
    """Verify a growth-law fit over rungs read at different probe depths is refused (R7).

    Varying only the frozen probe depth at fixed D moves the reading by 3-15%, so a ladder that
    deepens the probe as M grows confounds the exponent with probe capacity.
    """
    from src.infosd.closed_loop.demand_fit import ProbeDepthMismatchError, fit_separated_cluster_power_law

    m_vals = [16, 32, 64, 128, 256, 512]
    k_vals = [4.2e4 * (m ** 0.7) for m in m_vals]
    laddered = [8, 10, 10, 13, 13, 20]

    with pytest.raises(ProbeDepthMismatchError) as exc:
        fit_inter_cluster_power_law(m_vals, k_vals, probe_n_layers=laddered, fit_max_m=512, extrapolate_m=())
    assert exc.value.probe_depths == [8, 10, 13, 20]
    assert "L8" in str(exc.value)

    with pytest.raises(ProbeDepthMismatchError):
        fit_separated_cluster_power_law(m_vals, k_vals, probe_n_layers=laddered, extrapolate_m=())

    # Depths outside the fitted window do not contaminate the fit, so they must not trigger refusal.
    ok = fit_inter_cluster_power_law(
        m_vals, k_vals, probe_n_layers=[8, 8, 13, 13, 13, 13], fit_min_m=64, fit_max_m=512, extrapolate_m=()
    )
    assert ok["probe_n_layers_fitted"] == [13]

    # None means "no frozen probe" (analytic ground truth), and must not be treated as a depth.
    analytic = fit_inter_cluster_power_law(m_vals, k_vals, probe_n_layers=None, fit_max_m=512, extrapolate_m=())
    assert analytic["probe_n_layers_fitted"] is None


def test_closed_loop_analyzer_refuses_mixed_quadrature_and_names_each_reading() -> None:
    """Verify the publication analyzer tags every K_reuse reading and refuses to mix quadratures (R6)."""
    from scripts.closed_loop.analyze_closed_loop import (
        _demand_reading,
        _single_quadrature,
        _stored_quadrature,
    )

    d_tok = 1_000_000
    l_d = 2.5
    trapz_receipt = {"estimator": "block_step_ladder", "K_reuse": 5.0e5}
    reading, refusal = _demand_reading(trapz_receipt, "trapz")
    assert refusal is None and reading is not None
    assert reading["quadrature"] == "nodal_trapezoid"
    assert reading["K_reuse"] == pytest.approx(5.0e5)

    # Old stream-chunk receipts cannot be recomputed, so they are tagged as left-Riemann, not read as
    # though they were trapezoids.
    stream_receipt = {
        "estimator": "disjoint_mask_7pass",
        "D_tokens": d_tok,
        "K_reuse": 9326.0,
        "chunks": [{"chunk_tokens": d_tok, "L_chunk_bits_per_res": 4.3, "u_start_tokens": 0}],
    }
    assert _stored_quadrature(stream_receipt) == "stream_chunk_left_riemann"
    s_reading, s_refusal = _demand_reading(stream_receipt, "stream")
    assert s_refusal is None and s_reading is not None
    assert s_reading["quadrature"] == "stream_chunk_left_riemann"

    # A receipt whose convention cannot be named is refused outright.
    unnamed, unnamed_refusal = _demand_reading(
        {"estimator": "disjoint_mask_7pass", "D_tokens": d_tok, "K_reuse": 1.0}, "unnamed"
    )
    assert unnamed is None and unnamed_refusal is not None

    assert _single_quadrature(
        [{"quadrature": "nodal_trapezoid"}, {"quadrature": "nodal_trapezoid"}], "ok"
    ) == "nodal_trapezoid"
    with pytest.raises(ValueError, match="mixes K_reuse quadrature"):
        _single_quadrature([reading, s_reading], "mixed series")
