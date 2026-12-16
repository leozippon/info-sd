"""Unit tests for exact finite-sample Shannon MI and Bayes prequential ground-truth demand."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.infosd.synthetic_pool.hamiltonian import (
    ExactBlockTreeSolver,
    HamiltonianConfig,
    LN2,
    build_synthetic_hamiltonian,
)
from src.infosd.synthetic_pool.true_demand import (
    _build_3mer_woodbury_factors,
    _build_chord_function_loglik_table,
    _eval_3mer_woodbury_mi_and_k,
    _eval_3mer_woodbury_mi_bits,
    _orthonormal_1body_nullspace,
    compute_exact_block_tree_marginals,
    compute_synthetic_true_demand,
)


def test_woodbury_3mer_exact_and_forbidden_states_contribute_zero() -> None:
    """Verify 171x171 Woodbury identity is exact and forbidden states (p ~ 0) contribute ~0 bits."""
    factors = _build_3mer_woodbury_factors(beta_3mer=2.36)

    # 1) Support concentrated on only 12 states out of 8000 (7,988 forbidden states with p = 0)
    p_sparse = np.zeros(8000, dtype=np.float64)
    p_sparse[:12] = 1.0 / 12.0
    mi_sparse, k_sparse = _eval_3mer_woodbury_mi_and_k(p_sparse, n_obs=10_000.0, factors=factors)
    # Naive parameter count would give 7942/2 * log2(10000) ~ 52,700 bits; exact must reflect <= 11 active dof!
    assert 0.0 < k_sparse <= mi_sparse < 200.0

    # 2) Uniform over all 8000 states activates all 7,942 zero-sum degrees of freedom -> orders of magnitude larger
    p_unif = np.full(8000, 1.0 / 8000.0, dtype=np.float64)
    mi_unif = _eval_3mer_woodbury_mi_bits(p_unif, n_obs=10_000.0, factors=factors)
    assert mi_unif > 20.0 * mi_sparse

    # 3) Exact algebraic check of Woodbury vs direct dense slogdet on a 12-state subspace (using exact Sigma_0 on support)
    idx_s = np.arange(12)
    u_null = _orthonormal_1body_nullspace((20, 20, 20))
    g_sub = factors["G"][idx_s]
    s_diag = factors["S_diag"]
    sig_sub = factors["sigma_f2"] * np.eye(12) + (g_sub * s_diag[None, :]) @ g_sub.T
    p_sub = p_sparse[idx_s]
    f_sub = np.diag(p_sub) - np.outer(p_sub, p_sub)
    _, ld_dense = np.linalg.slogdet(np.eye(12) + 10_000.0 * sig_sub @ f_sub)
    mi_dense = 0.5 * float(ld_dense) / LN2
    assert mi_sparse == pytest.approx(mi_dense, rel=1e-10, abs=1e-10)
    assert u_null.shape == (8000, 58)


def test_exact_block_tree_marginals_cavity_bp_consistency() -> None:
    """Verify exact cavity BP marginals sum to 1 and match coupled contact endpoint marginals to 1e-12."""
    ham = build_synthetic_hamiltonian(
        HamiltonianConfig(master_seed=12345, motif_sharing_alpha=0.7),
        n_families=16,
        n_seen_families=16,
        device="cpu",
    )
    marg = compute_exact_block_tree_marginals(ham, m_tiers=[16], device="cpu", batch_size=8)
    p_site = marg["p_site"]
    p_edge = marg["p_edge"]

    assert p_site.shape == (16, 256, 20)
    assert np.allclose(p_site.sum(axis=-1), 1.0, atol=1e-12)
    assert np.all(p_site >= -1e-15)
    assert np.allclose(marg["p_3mer_by_m"][16].sum(axis=-1), 1.0, atol=1e-12)
    assert np.allclose(marg["p_4mer_by_m"][16].sum(axis=-1), 1.0, atol=1e-12)
    assert np.allclose(marg["p_5mer_by_m"][16].sum(axis=-1), 1.0, atol=1e-12)

    # Every active contact edge marginal must match both single-site marginals to machine precision
    n_checked = 0
    for m in range(16):
        for slot in range(ham.contact_edges.shape[1]):
            pi, pj = int(ham.contact_edges[m, slot, 0]), int(ham.contact_edges[m, slot, 1])
            if pi < 0:
                continue
            assert p_edge[m, slot].sum() == pytest.approx(1.0, abs=1e-12)
            assert np.allclose(p_edge[m, slot].sum(axis=1), p_site[m, pi], atol=1e-11)
            assert np.allclose(p_edge[m, slot].sum(axis=0), p_site[m, pj], atol=1e-11)
            n_checked += 1
    assert n_checked > 0

    # Cross-check exact marginals against Monte Carlo samples from family 0
    solver = ExactBlockTreeSolver(ham, device="cpu")
    seqs = solver.sample_equilibrium_sequences(np.zeros(2000, dtype=np.int64), seed=777, batch_size=500)
    emp_site0 = np.bincount(seqs[:, 0], minlength=20).astype(np.float64) / 2000.0
    assert np.max(np.abs(emp_site0 - p_site[0, 0])) < 0.05


def test_true_demand_scales_monotonically_with_alpha_and_cli(tmp_path: Path) -> None:
    """Verify K_cluster_true orders alpha 0.5 < 0.7 < 1.0, 0 <= K <= I, and CLI updates summary JSON."""
    from scripts.closed_loop.compute_synthetic_true_demand import main as cli_main

    # Quick sanity on chord functional equivalence classes
    lp_tab, k_eq = _build_chord_function_loglik_table(4.24)
    assert lp_tab.shape == (k_eq, 320) and 24 <= k_eq <= 13_824

    pools_root = tmp_path / "synthetic_pools"
    for alpha, tag in ((0.5, "alpha_0p5"), (0.7, "alpha_0p7"), (1.0, "alpha_1")):
        ham = build_synthetic_hamiltonian(
            HamiltonianConfig(master_seed=9991, motif_sharing_alpha=alpha),
            n_families=32,
            n_seen_families=32,
            device="cpu",
        )
        pdir = pools_root / f"synthetic_gt_{tag}"
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez(pdir / "hamiltonian_params.npz", **ham.to_npz_dict())

    # Run CLI once across all 3 pools (exercises compute_synthetic_true_demand + JSON/SHA256 export)
    out_json = tmp_path / "synthetic_pools_ground_truth_summary.json"
    rc = cli_main(
        [
            "--pools-root",
            str(pools_root),
            "--output-json",
            str(out_json),
            "--m-grid",
            "16",
            "32",
            "--n-grid",
            "1",
            "32",
            "--device",
            "cpu",
            "--batch-size",
            "16",
        ]
    )
    assert rc == 0
    assert out_json.is_file() and Path(str(out_json) + ".sha256").is_file()
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(doc["pools"].keys()) == {"alpha_0p5", "alpha_0p7", "alpha_1"}

    k_clusters_by_tag: dict[str, float] = {}
    for tag in ("alpha_0p5", "alpha_0p7", "alpha_1"):
        td = doc["pools"][tag]["true_demand"]
        c16_1 = td["grid"]["M16"]["n1"]
        c32_32 = td["grid"]["M32"]["n32"]
        assert c32_32["eps_res_cutoff"] == pytest.approx(0.001)
        assert 2.0 < c32_32["L_H_star_exact"] < c32_32["L_F_star_exact"] < 4.33
        assert 0.0 <= c32_32["K_global_true_bits"] <= c32_32["K_global_untruncated_bits"] <= c32_32["I_global_true_bits"] + 1e-6
        assert 0.0 < c32_32["K_cluster_true_bits"] <= c32_32["K_cluster_untruncated_bits"] <= c32_32["I_cluster_true_bits"] + 1e-6
        assert 0.0 < c32_32["I_cluster_motif_only_Mbit"] <= c32_32["I_cluster_true_Mbit"] + 1e-9
        assert c32_32["K_reuse_true_bits"] > c16_1["K_reuse_true_bits"]
        assert c32_32["K_reuse_true_Mbit"] == pytest.approx(c32_32["K_reuse_true_bits"] / 1e6)
        k_clusters_by_tag[tag] = c32_32["K_cluster_true_bits"]

    assert k_clusters_by_tag["alpha_0p5"] < k_clusters_by_tag["alpha_0p7"] < k_clusters_by_tag["alpha_1"]


def test_mlm15_bayes_entropy_leakage_audit_stat_baselines_and_paired_sx(tmp_path: Path) -> None:
    """Verify exact MLM-15% Bayes entropy (< AR), zero-leakage auditor, stat baselines, and paired (S,X) Eq. (7)."""
    from src.infosd.synthetic_pool import SyntheticPoolStore, build_and_freeze_synthetic_gt_100m
    from src.infosd.synthetic_pool.true_demand import (
        audit_synthetic_pool_zero_leakage,
        compute_paired_sx_true_demand,
        run_synthetic_statistical_prequential_baselines,
    )

    pool_dir = tmp_path / "syn_diag"
    build_and_freeze_synthetic_gt_100m(
        pool_dir,
        ham_config=HamiltonianConfig(master_seed=4242, motif_sharing_alpha=0.7),
        n_seen_families=64,
        n_unseen_families=64,
        seqs_per_seen_family=4,
        seqs_per_unseen_family=2,
        device="cpu",
    )
    store = SyntheticPoolStore(pool_dir)
    ham, mm_params = store.load_hamiltonian_and_track_params()

    # 1) Exact MLM-15% 7-pass conditional Bayes entropy strictly below AR Bayes entropy
    solver = ExactBlockTreeSolver(ham, device="cpu")
    eval_fids = np.arange(8, dtype=np.int64)
    eval_seqs = solver.sample_equilibrium_sequences(eval_fids, seed=77, batch_size=8)
    mlm_res = solver.compute_exact_mlm15_7pass_bayes_entropy(eval_seqs, eval_fids, eval_seed=7, batch_size=8)
    assert mlm_res["L_H_mlm15_star"] < mlm_res["L_H_ar_star"]
    assert mlm_res["L_F_mlm15_star"] < mlm_res["L_F_ar_star"]
    assert mlm_res["mlm15_vs_ar_gap_H_bits_per_res"] > 0.0

    # 2) Zero-leakage SHA-256 + Hamming distance auditor
    leak = audit_synthetic_pool_zero_leakage(pool_dir, max_hamming_eval=64)
    assert leak["zero_leakage_passed"] is True
    assert leak["train_vs_unseen_homolog_exact_collisions"] == 0
    assert leak["train_vs_unseen_fold_exact_collisions"] == 0

    # 3) Statistical prequential baselines (known_graph_plugin vs unknown_graph_pairwise_plugin)
    uh_views = store.get_holdout_sets("unseen_homolog", M_families=16)
    uf_views = store.get_holdout_sets("unseen_fold", M_families=16)
    stat = run_synthetic_statistical_prequential_baselines(
        ham,
        np.asarray(store.train_sequences, dtype=np.int64),
        np.asarray(store.train_family_ids, dtype=np.int64),
        np.asarray(uh_views[0].sequences, dtype=np.int64),
        np.asarray(uf_views[0].sequences, dtype=np.int64),
        m_clusters=16,
        n_rungs=4,
    )
    assert stat["known_graph_plugin"]["K_reuse_bits"] > 0.0
    assert stat["unknown_graph_pairwise_plugin"]["K_reuse_bits"] > 0.0
    assert stat["unknown_graph_pairwise_plugin"]["L_H_D"] < 4.33

    # 4) Paired (S, X) exact analytical Eq. (7) chain rule
    sx = compute_paired_sx_true_demand(ham, mm_params, m_grid=(16,), n_grid=(4,), device="cpu", batch_size=8)
    c16_4 = sx["paired_sx_grid"]["M16"]["n4"]
    assert c16_4["K_reuse_S_true_bits"] > 0.0
    assert c16_4["K_reuse_X_true_bits"] > 0.0
    assert c16_4["K_reuse_S_given_X_true_bits"] <= c16_4["K_reuse_S_true_bits"] + 1e-6
    assert c16_4["K_reuse_X_given_S_true_bits"] <= c16_4["K_reuse_X_true_bits"] + 1e-6
    assert c16_4["chain_rule_abs_error_bits"] < 1e-6



def test_cumulative_true_demand_ladder_matches_endpoint_scalars() -> None:
    """Verify K_*_true(u) is emitted on the ladder, starts at 0, never decreases, and ends on the scalars."""
    ham = build_synthetic_hamiltonian(
        HamiltonianConfig(master_seed=515, motif_sharing_alpha=0.7),
        n_families=16,
        n_seen_families=16,
        device="cpu",
    )
    td = compute_synthetic_true_demand(
        ham,
        m_grid=(16,),
        n_grid=(8,),
        n_ladder_points=16,
        device="cpu",
        batch_size=16,
    )
    cell = td["grid"]["M16"]["n8"]

    u = np.asarray(cell["u_ladder_tokens"], dtype=np.float64)
    k_g = np.asarray(cell["K_global_true_cumulative_bits"], dtype=np.float64)
    k_c = np.asarray(cell["K_cluster_true_cumulative_bits"], dtype=np.float64)
    k_r = np.asarray(cell["K_reuse_true_cumulative_bits"], dtype=np.float64)

    assert u.size == k_g.size == k_c.size == k_r.size >= 9
    assert u[0] == 0.0 and u[-1] == pytest.approx(float(cell["D_tokens"]))
    assert np.all(np.diff(u) > 0.0)

    # The integrand is a clipped excess, so every cumulative starts at 0 and never decreases
    for arr in (k_g, k_c, k_r):
        assert arr[0] == 0.0
        assert np.all(np.diff(arr) >= -1e-9)

    # K_reuse(u) = K_global(u) + K_cluster(u) at every node, and each endpoint is the reported scalar
    assert np.allclose(k_r, k_g + k_c, rtol=0.0, atol=1e-9)
    assert float(k_g[-1]) == pytest.approx(cell["K_global_true_bits"], rel=1e-12, abs=1e-9)
    assert float(k_c[-1]) == pytest.approx(cell["K_cluster_true_bits"], rel=1e-12, abs=1e-9)
    assert float(k_r[-1]) == pytest.approx(cell["K_reuse_true_bits"], rel=1e-12, abs=1e-9)

    # Each cumulative stays inside the untruncated endpoint budget it floors
    assert float(k_g[-1]) <= cell["K_global_untruncated_bits"] + 1e-6
    assert float(k_c[-1]) <= cell["K_cluster_untruncated_bits"] + 1e-6
