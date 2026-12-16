"""Unit tests for 7-pass disjoint masking, Eq. (10) calibration, derangement, prequential, and demand fits."""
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
from src.infosd.closed_loop.prequential import (
    PrequentialConfig,
    run_block_step_ladder,
    run_disjoint_mask_7pass,
    run_single_pass_online,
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


def test_prequential_estimators_mini_e2e() -> None:
    """Run block_step_ladder, disjoint_mask_7pass, and single_pass_online on a tiny structured corpus."""
    rng = np.random.Generator(np.random.PCG64(2026))
    n_clusters, n_per = 6, 8
    seqs, cids, fids, cas = [], [], [], []
    for c in range(n_clusters):
        motif = rng.integers(0, VOCAB_AA, size=24, dtype=np.uint8)
        ca_base = rng.standard_normal((24, 3)).astype(np.float32) * 3.0
        for _ in range(n_per):
            s = motif.copy()
            flip = rng.random(24) < 0.15
            s[flip] = rng.integers(0, VOCAB_AA, size=int(flip.sum()), dtype=np.uint8)
            seqs.append(s)
            cids.append(f"c_{c}")
            fids.append(f"f_{c}")
            cas.append(ca_base)
    corpus = ClosedLoopCorpus.from_sequences(seqs, cluster_ids=cids, fold_ids=fids, ca_coords_list=cas)

    cfg = PrequentialConfig(
        n_layers=1,
        objective="mlm_15",
        mode_3d="real_3d",
        precision="fp32",
        batch_tokens=128,
        micro_batch_seqs=8,
        eval_batch_size=16,
        n_rungs=3,
        min_rung_tokens=128,
        rung_epochs=2,
        rung_min_steps=4,
        rung_max_steps=8,
        rung_eval_every=4,
        n_chunks=4,
        chunk_min_steps=2,
        chunk_max_steps=4,
        final_replay_epochs=2,
        final_replay_max_steps=4,
        chunk_eval_every=2,
        n_bootstrap=10,
        seed=42,
    )
    res_block = run_block_step_ladder(corpus, cfg, device="cpu")
    res_7p = run_disjoint_mask_7pass(corpus, cfg, device="cpu")
    res_1p = run_single_pass_online(corpus, cfg, device="cpu")

    assert res_block["K_reuse"] >= 0.0 and res_block["K_reuse_se"] >= 0.0
    assert res_7p["K_reuse"] >= 0.0 and len(res_7p["chunks"]) == 4
    assert res_1p["K_reuse"] >= 0.0


def test_demand_fits_extrapolation_and_saturation() -> None:
    """Verify exact Eq. (5) blind M=512 extrapolation, s(n) Clarke-Barron solver with s(1)=0, and Eq. (7) delta_K_cond."""
    k_g_true, a_n0_true, alpha_true = 1.2e6, 0.35e6, 0.68
    m_vals = [16, 32, 64, 128, 256, 512]
    k_vals = [k_g_true + a_n0_true * (m ** alpha_true) for m in m_vals]
    fit = fit_inter_cluster_power_law(m_vals, k_vals, fit_max_m=64, extrapolate_m=(128, 256, 512))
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
    sat = solve_intra_cluster_saturation(n_vals, k_sat, fixed_m=m_fix, k_global=k_g_true, alpha=alpha_true)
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
    cf_fit = fit_cluster_free_power_law(d_vals, k_cf, fit_max_d=8_000_000, extrapolate_d=(25_000_000,))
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


def test_external_reserved_and_small_corpus_rungs() -> None:
    """Explicit reserved_corpus uses 100% of train D, and tiny ~13k corpora get multi-rung resolution."""
    rng = np.random.Generator(np.random.PCG64(314))
    seqs = [rng.integers(0, VOCAB_AA, size=64, dtype=np.uint8) for _ in range(64)]  # 4,096 tokens
    res_seqs = [rng.integers(0, VOCAB_AA, size=64, dtype=np.uint8) for _ in range(16)]
    train_c = ClosedLoopCorpus.from_sequences(seqs, cluster_ids=[f"c_{i}" for i in range(64)])
    res_c = ClosedLoopCorpus.from_sequences(res_seqs, cluster_ids=[f"r_{i}" for i in range(16)])

    cfg = PrequentialConfig(
        n_layers=1,
        objective="mlm_15",
        precision="fp32",
        micro_batch_seqs=16,
        eval_batch_size=16,
        n_rungs=5,
        min_rung_tokens=16_384,  # intentionally larger than total 4,096 -> must clamp!
        rung_epochs=2,
        rung_min_steps=2,
        rung_max_steps=4,
        rung_eval_every=2,
        n_chunks=4,
        chunk_min_steps=2,
        chunk_max_steps=2,
        final_replay_max_steps=2,
        chunk_eval_every=2,
        n_bootstrap=5,
        seed=7,
    )
    res_b = run_block_step_ladder(train_c, cfg, reserved_corpus=res_c, device="cpu")
    assert res_b["D_tokens"] == 4096
    assert res_b["external_reserved"] is True
    assert len(res_b["rungs"]) >= 4

    res_7 = run_disjoint_mask_7pass(train_c, cfg, reserved_corpus=res_c, device="cpu")
    assert res_7["D_tokens"] == 4096
    assert res_7["external_reserved"] is True


def test_synthetic_sweep_m_cli_e2e(tmp_path: Path) -> None:
    """Verify run_demand_prequential CLI with --corpus-kind synthetic --sweep-m."""
    import json
    from scripts.closed_loop.run_demand_prequential import main as demand_main
    from src.infosd.synthetic_pool import HamiltonianConfig, build_and_freeze_synthetic_gt_100m

    syn_dir = tmp_path / "syn_pool"
    build_and_freeze_synthetic_gt_100m(
        syn_dir,
        ham_config=HamiltonianConfig(master_seed=111, motif_sharing_alpha=0.7),
        n_seen_families=64,
        n_unseen_families=64,
        seqs_per_seen_family=4,
        seqs_per_unseen_family=2,
        device="cpu",
    )
    out_json = tmp_path / "syn_sweep.json"
    rc = demand_main(
        [
            "--corpus-path",
            str(syn_dir),
            "--corpus-kind",
            "synthetic",
            "--estimator",
            "disjoint_mask_7pass",
            "--n-layers",
            "1",
            "--precision",
            "fp32",
            "--n-chunks",
            "2",
            "--chunk-min-steps",
            "2",
            "--chunk-max-steps",
            "2",
            "--final-replay-max-steps",
            "2",
            "--sweep-m",
            "16",
            "32",
            "64",
            "--fixed-n-per-cluster",
            "2",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["corpus_kind"] == "synthetic"
    assert doc["alpha"] == pytest.approx(0.7)
    assert "delta_h_global_star" in doc and "delta_h_reuse_star" in doc
    assert len(doc["runs"]) == 3
    assert doc["power_law_fit"] is not None
    assert doc["runs"][0]["external_reserved"] is True
    assert doc["runs"][0]["n_holdout_sets"] == 3
    assert len(doc["runs"][0]["L_D_per_set"]) == 3
    assert len(doc["runs"][0]["K_reuse_per_set"]) == 3
    assert "L_F" in doc["runs"][0] and "delta_h_global" in doc["runs"][0]
    assert len(doc["runs"][0]["L_F_per_set"]) == 3

    # Verify synthetic 3D conditioning (se3_jitter) loads scaffold coordinates cleanly without crash
    out_3d = tmp_path / "syn_3d_out.json"
    assert (
        demand_main(
            [
                "--corpus-path", str(syn_dir),
                "--corpus-kind", "synthetic",
                "--mode-3d", "se3_jitter",
                "--n-layers", "1",
                "--precision", "fp32",
                "--n-chunks", "2",
                "--chunk-min-steps", "2",
                "--chunk-max-steps", "2",
                "--final-replay-max-steps", "2",
                "--synthetic-m", "16",
                "--fixed-n-per-cluster", "2",
                "--output-json", str(out_3d),
            ]
        )
        == 0
    )

    # Verify --sweep-n fails fast without --inter-fit-json or explicit (--k-global-fixed, --alpha-fixed)
    with pytest.raises(ValueError, match="--inter-fit-json"):
        demand_main(
            [
                "--corpus-path", str(syn_dir),
                "--corpus-kind", "synthetic",
                "--n-layers", "1",
                "--precision", "fp32",
                "--n-chunks", "2",
                "--chunk-min-steps", "2",
                "--chunk-max-steps", "2",
                "--final-replay-max-steps", "2",
                "--sweep-n", "1", "2", "4",
                "--fixed-m", "16",
                "--output-json", str(tmp_path / "bad_n.json"),
            ]
        )


def test_three_disjoint_holdout_sets_and_5mode_conditional_contrast(tmp_path: Path) -> None:
    """Verify auto-discovery + comma-separated multi-holdout loading and 5-mode conditional demand contrast."""
    import json
    from scripts.closed_loop.run_demand_prequential import main as demand_main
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

    # 5-mode conditional demand contrast via run_demand_prequential.py with real struct_3di_flat in .npz
    cdir = tmp_path / "cond_contrast"
    cdir.mkdir()
    rng = np.random.Generator(np.random.PCG64(900))
    n_seq, seq_len = 24, 16
    toks = rng.integers(0, VOCAB_AA, size=(n_seq, seq_len), dtype=np.uint8)
    s3di_true = rng.integers(0, VOCAB_AA, size=(n_seq, seq_len), dtype=np.uint8)
    cas = rng.standard_normal((n_seq, seq_len, 3)).astype(np.float32) * 3.0

    # Natural corpus lacking struct_3di_flat MUST fail fast rather than silently quantizing CA!
    no_3di_c = ClosedLoopCorpus.from_sequences(list(toks), ca_coords_list=list(cas))
    with pytest.raises(ValueError, match="struct_3di_flat"):
        no_3di_c.ensure_struct_3di()

    train_npz = cdir / "train_3d.npz"
    np.savez(
        train_npz,
        tokens_flat=toks.reshape(-1),
        struct_3di_flat=s3di_true.reshape(-1),
        offsets=np.arange(0, (n_seq + 1) * seq_len, seq_len, dtype=np.int64),
        lengths=np.full(n_seq, seq_len, dtype=np.int32),
        cluster_ids=np.array([f"c_{i % 6}" for i in range(n_seq)]),
        ca_coords_flat=cas.reshape(-1, 3),
        coord_mask_flat=np.ones(n_seq * seq_len, dtype=np.bool_),
    )
    loaded_3d = ClosedLoopCorpus.from_npz(train_npz)
    assert loaded_3d.has_3di
    assert np.array_equal(loaded_3d.ensure_struct_3di().struct_3di_flat, s3di_true.reshape(-1))
    out_c = tmp_path / "conditional_5mode.json"
    rc = demand_main(
        [
            "--corpus-path",
            str(train_npz),
            "--corpus-kind",
            "natural",
            "--estimator",
            "disjoint_mask_7pass",
            "--n-layers",
            "1",
            "--precision",
            "fp32",
            "--n-chunks",
            "2",
            "--chunk-min-steps",
            "2",
            "--chunk-max-steps",
            "2",
            "--final-replay-max-steps",
            "2",
            "--conditional-contrast",
            "--output-json",
            str(out_c),
        ]
    )
    assert rc == 0
    doc = json.loads(out_c.read_text(encoding="utf-8"))
    assert doc["experiment"] == "demand_conditional_reduction"
    for k in ("seq_only", "discrete_3di", "deranged_3di", "se3_jitter", "deranged_se3"):
        assert k in doc
    assert doc["conditional_demand_summary"]["recommended_struct_mode"] in ("discrete_3di", "se3_jitter")
    assert "discrete_3di" in doc["conditional_demand_summary"]["by_mode"]
    assert "se3_jitter" in doc["conditional_demand_summary"]["by_mode"]


def test_preregistered_p_star_from_receipts(tmp_path: Path) -> None:
    """Verify Eq. (5) + Eq. (3) P* pre-registration and fail-fast on missing supply calibration."""
    import json
    from scripts.closed_loop.run_alignment_dynamics import compute_all_preregistered_p_star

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

    for obj, c_val, traj in (
        ("ar", 3.2, [{"epoch": 0, "c": 0.0}, {"epoch": 150, "c": 1.4}, {"epoch": 800, "c": 3.2}]),
        ("mlm_15", 0.72, [{"epoch": 0, "c": 0.0}, {"epoch": 150, "c": 0.01}, {"epoch": 1500, "c": 0.45}, {"epoch": 5000, "c": 0.72}]),
        ("oa_uniform", 0.27, [{"epoch": 0, "c": 0.0}, {"epoch": 150, "c": 0.0}, {"epoch": 1500, "c": 0.0}, {"epoch": 20000, "c": 0.27}]),
    ):
        (sup_dir / f"c_{obj}.json").write_text(
            json.dumps(
                {
                    "experiment": "supply_capacity_calibration",
                    "objective": obj,
                    "c_inf": c_val,
                    "steps_per_epoch": 25,
                    "converged_plateau": True,
                    "trajectory": traj,
                }
            ),
            encoding="utf-8",
        )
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


def test_chunk_span_integration_per_chunk_cal_and_m1024_config(tmp_path: Path) -> None:
    """Verify exact chunk-span integration, per-chunk Delta_cal fallback, weight_decay=0.0, and M=1024 tiers."""
    import json
    from scripts.closed_loop.build_curated_datasets import INTER_M_LADDER, _unpack_existing_npz, emit_packed_npz
    from scripts.closed_loop.run_demand_prequential import DEFAULT_M_VALUES
    from src.infosd.closed_loop.alignment import AlignmentRunConfig
    from src.infosd.closed_loop.prequential import PrequentialConfig, run_disjoint_mask_7pass

    repo_root = Path(__file__).resolve().parents[2]
    al_cfg_json = json.loads((repo_root / "configs/closed_loop/alignment_dynamics.json").read_text(encoding="utf-8"))
    dem_cfg_json = json.loads((repo_root / "configs/closed_loop/demand_measurement.json").read_text(encoding="utf-8"))
    assert al_cfg_json["weight_decay"] == 0.0
    assert AlignmentRunConfig(group_name="m64_mlm15", n_layers=1).weight_decay == 0.0
    assert dem_cfg_json["inter_cluster_power_law"]["m_tiers"] == [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    assert dem_cfg_json["inter_cluster_power_law"]["fit_min_m"] == 64
    assert dem_cfg_json["inter_cluster_power_law"]["fit_max_m"] == 512
    assert dem_cfg_json["inter_cluster_power_law"]["blind_extrapolate_m"] == [1024, 2048, 4096]
    assert list(DEFAULT_M_VALUES) == [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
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

    # Verify run_disjoint_mask_7pass primary K_reuse matches nodal-trapezoid reserved-set quadrature,
    # K_reuse_left_riemann matches left-endpoint sum, and K_reuse_stream_chunks matches raw chunk-span sum.
    from src.infosd.closed_loop.prequential import recompute_7pass_nodal_trapezoid_from_receipt

    seqs = [rng.integers(0, VOCAB_AA, size=16, dtype=np.uint8) for _ in range(24)]
    corp = ClosedLoopCorpus.from_sequences(seqs, cluster_ids=[f"c_{i % 4}" for i in range(24)])
    res = run_disjoint_mask_7pass(
        corp,
        PrequentialConfig(
            n_layers=1,
            precision="fp32",
            n_chunks=3,
            min_first_chunk_tokens=64,
            chunk_min_steps=2,
            chunk_max_steps=2,
            final_replay_max_steps=2,
            n_bootstrap=16,
        ),
        device="cpu",
    )
    spans = np.array([c["chunk_tokens"] for c in res["chunks"]], dtype=np.float64)
    l_cks = np.array([c["L_chunk_bits_per_res"] for c in res["chunks"]], dtype=np.float64)
    expected_stream_per_set = [
        float(np.sum(spans * np.maximum(0.0, l_cks - float(l_ds))))
        for l_ds in res["L_D_per_set"]
    ]
    lh_mat = np.array([c["L_H_cal_bits_per_res_per_set"] for c in res["chunks"]], dtype=np.float64)
    expected_left_per_set = [
        float(np.sum(spans * np.maximum(0.0, lh_mat[:, s_i] - float(l_ds))))
        for s_i, l_ds in enumerate(res["L_D_cal_per_set"])
    ]
    recomp = recompute_7pass_nodal_trapezoid_from_receipt(res)
    assert int(spans.sum()) == res["D_tokens"]
    assert res["K_reuse_per_set"] == pytest.approx(recomp["K_reuse_trapz_per_set"], abs=1e-12)
    assert res["K_reuse"] == pytest.approx(recomp["K_reuse_trapz"], abs=1e-12)
    assert res["K_reuse_left_riemann_per_set"] == pytest.approx(expected_left_per_set, abs=1e-9)
    assert res["K_reuse_left_riemann"] == pytest.approx(sum(expected_left_per_set) / len(expected_left_per_set), abs=1e-9)
    assert res["K_reuse_stream_chunks_per_set"] == pytest.approx(expected_stream_per_set, abs=1e-9)
    assert res["K_reuse_stream_chunks"] == pytest.approx(sum(expected_stream_per_set) / len(expected_stream_per_set), abs=1e-9)
    assert "K_reuse_midpoint_trapezoid" in res
    assert all(
        c["replay_best_delta_cal"] is None or c["replay_best_delta_cal"] <= 0.05
        for c in res["chunks"]
    )


def test_calibrated_temperature_eval_and_prequential_large_probe_overrides(tmp_path: Path) -> None:
    """Verify temperature-scaled eval matches L_cal, prefix-calibrated 7pass/bsl mode, and CLI overrides."""
    import json
    from scripts.closed_loop.run_demand_prequential import main as demand_cli_main
    from src.infosd.closed_loop.backbone import ProportionalConfig, ProportionalTransformer
    from src.infosd.closed_loop.data import evaluate_corpus_nll
    from src.infosd.closed_loop.prequential import PrequentialConfig, run_block_step_ladder, run_disjoint_mask_7pass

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

    # 2) Verify calibrated prequential scoring (delta_cal_limit=0.25) & cooldown in 7pass + bsl
    cfg = PrequentialConfig(
        n_layers=1,
        precision="fp32",
        delta_cal_limit=0.25,
        n_rungs=2,
        rung_epochs=2,
        rung_min_steps=2,
        rung_max_steps=4,
        rung_eval_every=2,
        n_chunks=3,
        min_first_chunk_tokens=64,
        chunk_new_epochs=2,
        chunk_prefix_epochs=2,
        chunk_min_steps=2,
        chunk_max_steps=4,
        final_replay_epochs=2,
        final_replay_max_steps=4,
        chunk_eval_every=2,
        chunk_plateau_tol=0.0005,
        n_bootstrap=8,
    )
    r7 = run_disjoint_mask_7pass(corp, cfg, f_holdout_corpus=[corp, corp, corp], device="cpu")
    rb = run_block_step_ladder(corp, cfg, f_holdout_corpus=[corp, corp, corp], device="cpu")
    assert "L_D_raw" in r7 and "tau_star_final" in r7
    assert all(
        "chunk_eval_tau" in c and "replay_best_L_cal" in c and "L_F_cal_bits_per_res" in c and "delta_h_cluster_cal" in c
        for c in r7["chunks"]
    )
    assert all(
        "L_F_cal_bits_per_res" in rg and "delta_h_cluster_cal" in rg
        for rg in rb["rungs"]
    )
    for res_obj in (r7, rb):
        assert res_obj["eps_res_cutoff"] == pytest.approx(0.001)
        assert res_obj["K_reuse"] >= 0.0
        assert res_obj["K_reuse_decomposed"] == pytest.approx(res_obj["K_global"] + res_obj["K_cluster"], abs=1e-9)
        assert abs(res_obj["K_global"] + res_obj["K_cluster"] - res_obj["K_reuse"]) < 1e-9
        assert res_obj["K_reuse_decomposed_res001"] == pytest.approx(res_obj["K_global_res001"] + res_obj["K_cluster_res001"], abs=1e-9)
    assert rb["L_D"] == pytest.approx(rb["L_D_cal"])
    assert rb["K_reuse"] == pytest.approx(rb["K_reuse_cal"])
    assert "K_reuse_cal" in rb and "L_D_cal" in rb

    # Verify fit_separated_cluster_power_law exact recovery of A * M^alpha
    from src.infosd.closed_loop.demand_fit import fit_separated_cluster_power_law

    m_s = [16, 32, 64, 128, 256, 512]
    k_cl_s = [4.2e4 * (m ** 0.7) for m in m_s]
    sfit = fit_separated_cluster_power_law(m_s, k_cl_s, fit_max_m=128, extrapolate_m=(256, 512))
    assert sfit["alpha"] == pytest.approx(0.7, abs=1e-4)
    assert sfit["alpha_loglog"] == pytest.approx(0.7, abs=1e-4)
    assert abs(sfit["blind_extrapolation"]["512"]["relative_error"]) < 1e-4

    # 3) Verify CLI accepts all new large-probe override flags cleanly
    out_json = tmp_path / "cli_overrides.json"
    rc = demand_cli_main(
        [
            "--corpus-kind",
            "random",
            "--random-tokens",
            "16384",
            "--estimator",
            "disjoint_mask_7pass",
            "--n-layers",
            "1",
            "--precision",
            "fp32",
            "--n-chunks",
            "2",
            "--n-rungs",
            "2",
            "--rung-epochs",
            "2",
            "--rung-min-steps",
            "2",
            "--rung-max-steps",
            "4",
            "--chunk-new-epochs",
            "2",
            "--chunk-prefix-epochs",
            "2",
            "--chunk-min-steps",
            "2",
            "--chunk-max-steps",
            "2",
            "--final-replay-epochs",
            "2",
            "--final-replay-max-steps",
            "2",
            "--chunk-plateau-tol",
            "0.0005",
            "--delta-cal-limit",
            "0.25",
            "--lr-mult",
            "1.0",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0 and out_json.is_file()
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert "tau_star_final" in doc and "K_reuse" in doc


def test_small_subset_step0_cal_anchor_and_recommend_probe_layers() -> None:
    """Verify step=0 calibrated anchor prevents best_state=None / delta_cal > limit on tiny subsets."""
    from src.infosd.closed_loop.prequential import (
        PrequentialConfig,
        _make_probe_model,
        _train_steps_on_subset,
        build_closed_loop_optimizer,
        recommend_probe_layers,
    )

    assert recommend_probe_layers(400_000) == 8
    assert recommend_probe_layers(1_570_000) == 10
    assert recommend_probe_layers(3_150_000) == 13
    assert recommend_probe_layers(6_290_000) == 16
    assert PrequentialConfig().weight_decay == pytest.approx(0.0)
    assert PrequentialConfig().rung_epochs == 300
    assert PrequentialConfig().rung_min_steps == 800
    assert PrequentialConfig().rung_max_steps == 30_000
    assert PrequentialConfig().chunk_new_epochs == 80
    assert PrequentialConfig().chunk_prefix_epochs == 40
    assert PrequentialConfig().chunk_min_steps == 400
    assert PrequentialConfig().chunk_max_steps == 10_000
    assert PrequentialConfig().final_replay_epochs is None
    assert PrequentialConfig().final_replay_max_steps is None
    assert PrequentialConfig().chunk_plateau_tol == pytest.approx(0.0004)
    assert PrequentialConfig().cooldown_fraction == pytest.approx(0.50)
    assert PrequentialConfig().plateau_consecutive == 3
    assert PrequentialConfig().rung_eval_every == 200
    assert PrequentialConfig().chunk_eval_every == 200
    assert PrequentialConfig().delta_cal_limit == pytest.approx(0.05)
    assert PrequentialConfig().delta_cal_hard_cap == pytest.approx(0.05)
    assert PrequentialConfig().cal_overfit_tol == pytest.approx(0.015)

    rng = np.random.Generator(np.random.PCG64(123))
    seqs = [rng.integers(0, VOCAB_AA, size=32, dtype=np.uint8) for _ in range(16)]
    corp = ClosedLoopCorpus.from_sequences(seqs, cluster_ids=[f"c_{i % 2}" for i in range(16)])
    res_corp = ClosedLoopCorpus.from_sequences(
        [rng.integers(0, VOCAB_AA, size=32, dtype=np.uint8) for _ in range(8)],
        cluster_ids=[f"c_{i % 2}" for i in range(8)],
    )
    # Deliberately huge LR so step >= 1 overfits & explodes delta_cal > hard cap immediately
    cfg = PrequentialConfig(
        n_layers=1,
        objective="mlm_15",
        precision="fp32",
        peak_lr=5.0,
        muon_lr=5.0,
        delta_cal_limit=0.05,
        delta_cal_hard_cap=0.05,
        seed=7,
    )
    dev = torch.device("cpu")
    raw_model, wrapped = _make_probe_model(cfg, dev)
    opt = build_closed_loop_optimizer(wrapped, optimizer_name="muon", peak_lr=5.0, muon_lr=5.0, weight_decay=0.0, device=dev)
    tr = _train_steps_on_subset(
        wrapped,
        opt,
        corp,
        np.arange(corp.n_sequences, dtype=np.int64),
        n_steps=6,
        batch_tokens=65536,
        cfg=cfg,
        device=dev,
        donor_3d=None,
        warmup_steps=1,
        res_corpora=[res_corp],
        eval_every=2,
        min_steps=2,
        track_best_cal=True,
    )
    assert tr["best_state"] is not None
    assert tr["best_delta_cal"] <= cfg.delta_cal_limit
    assert tr["best_per_seq"] is not None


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
        m_all, k_reuse, fit_min_m=64, fit_max_m=512, extrapolate_m=(1024, 2048, 4096)
    )
    assert fit_r["fit_m_values"] == [64, 128, 256, 512]
    assert fit_r["alpha"] == pytest.approx(alpha_true, abs=1e-4)
    assert fit_r["K_global"] == pytest.approx(k_g_true, rel=1e-4)
    for m_ex in ("1024", "2048", "4096"):
        assert abs(fit_r["blind_extrapolation"][m_ex]["relative_error"]) < 1e-4

    fit_c = fit_separated_cluster_power_law(
        m_all, k_clust, fit_min_m=64, fit_max_m=512, extrapolate_m=(1024, 2048, 4096)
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


def test_precision_upgrade_plateau_guard_intra_extended_direct_sat_and_syn_comparison(tmp_path: Path) -> None:
    """Verify 4-epoch plateau guard, new CLI flags, emit-intra-extended, direct K_cluster s(n), and 6.1a comparison."""
    import json
    from scripts.closed_loop.analyze_closed_loop import build_synthetic_positive_control_comparison
    from scripts.closed_loop.build_curated_datasets import _order_nested_length_matched, build_parser
    from scripts.closed_loop.run_demand_prequential import main as demand_cli_main
    from src.infosd.closed_loop.prequential import (
        PrequentialConfig,
        _make_probe_model,
        _train_steps_on_subset,
        build_closed_loop_optimizer,
    )

    # 1) 4-epoch plateau guard: steps_per_epoch=4, eval_every=2 -> plateau_step_span = 16 steps
    #    min_steps=4 initializes at step 4; 3 consecutive plateaus fire at steps 20, 36, 52 (not step 10!).
    rng = np.random.Generator(np.random.PCG64(42))
    seqs = [rng.integers(0, VOCAB_AA, size=16, dtype=np.uint8) for _ in range(16)]  # 256 tokens
    corp = ClosedLoopCorpus.from_sequences(seqs, cluster_ids=[f"c_{i % 2}" for i in range(16)])
    res_corp = ClosedLoopCorpus.from_sequences(seqs[:4], cluster_ids=["c_0", "c_1", "c_0", "c_1"])
    cfg_pg = PrequentialConfig(
        n_layers=1,
        objective="mlm_15",
        precision="fp32",
        peak_lr=1e-6,
        muon_lr=1e-6,
        weight_decay=0.0,
        delta_cal_limit=10.0,
        seed=11,
    )
    dev = torch.device("cpu")
    _, wrapped = _make_probe_model(cfg_pg, dev)
    opt = build_closed_loop_optimizer(wrapped, optimizer_name="muon", peak_lr=1e-6, muon_lr=1e-6, weight_decay=0.0, device=dev)
    tr = _train_steps_on_subset(
        wrapped,
        opt,
        corp,
        np.arange(corp.n_sequences, dtype=np.int64),
        n_steps=64,
        batch_tokens=64,  # 256 / 64 = 4 steps/epoch
        cfg=cfg_pg,
        device=dev,
        donor_3d=None,
        warmup_steps=1,
        res_corpora=[res_corp],
        eval_every=2,
        plateau_tol=1e6,
        min_steps=4,
        track_best_cal=True,
        cooldown_fraction=0.0,
        plateau_consecutive=3,
    )
    assert tr["steps_run"] == 52

    # 2) CLI flags --weight-decay, --cooldown-fraction, --plateau-tol accepted cleanly
    out_cli = tmp_path / "cli_prec.json"
    rc = demand_cli_main(
        [
            "--corpus-kind", "random",
            "--random-tokens", "16384",
            "--estimator", "disjoint_mask_7pass",
            "--n-layers", "1",
            "--precision", "fp32",
            "--weight-decay", "0.0",
            "--cooldown-fraction", "0.50",
            "--plateau-tol", "0.0004",
            "--delta-cal-hard-cap", "0.35",
            "--cal-overfit-tol", "0.015",
            "--rung-eval-every", "200",
            "--lr-mult", "0.85",
            "--n-chunks", "2",
            "--chunk-new-epochs", "2",
            "--chunk-prefix-epochs", "2",
            "--chunk-min-steps", "2",
            "--chunk-max-steps", "2",
            "--final-replay-epochs", "2",
            "--final-replay-max-steps", "2",
            "--rung-epochs", "2",
            "--rung-min-steps", "2",
            "--rung-max-steps", "2",
            "--output-json", str(out_cli),
        ]
    )
    assert rc == 0 and out_cli.is_file()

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
    series = cmp_doc["by_alpha_series"]["alpha_0.70_n96_mlm_15_block_step_ladder"]
    assert series["ground_truth_summary"]["alpha_true_fit"] == pytest.approx(0.73)
    assert series["ground_truth_summary"]["alpha_motif_only_k_fit"] == pytest.approx(0.69)
    assert series["empirical_fits"]["cluster_power_law_fit"]["alpha"] == pytest.approx(0.72, abs=0.05)


def test_uniform_rung_chunk_step_budgets_and_strict_delta_cal_guardrail() -> None:
    """Verify medium/large rungs & chunks receive uniform high step ceilings and strict best_delta_cal <= 0.05."""
    from src.infosd.closed_loop.prequential import (
        PrequentialConfig,
        _compute_chunk_step_budget,
        _compute_rung_step_budget,
        _make_probe_model,
        _train_steps_on_subset,
        build_closed_loop_optimizer,
    )

    cfg = PrequentialConfig()
    # Medium/large rungs (u >= 250k) all get uniform rung_max_steps = 30_000 and min_steps = 4_000
    for u_tok in (250_000, 710_000, 2_560_000, 9_260_000, 33_550_000):
        s_est, m_st = _compute_rung_step_budget(u_tok, 65_536, cfg)
        assert s_est == cfg.rung_max_steps == 30_000
        assert m_st == 4_000
    # Small rungs (< 250k) get >= 4_000 steps (clamped by rung_max_steps) and min_steps <= 600
    s_small, m_small = _compute_rung_step_budget(50_000, 16_384, cfg)
    assert s_small >= 4_000 and m_small == 600

    # Symmetric prefix & endpoint replay budget: is_final_chunk=False and is_final_chunk=True produce identical step budgets by default
    t_nf_med, ev_nf_med, min_nf_med = _compute_chunk_step_budget(500_000, 200_000, 32_768, is_final_chunk=False, cfg=cfg)
    t_fin_med, ev_fin_med, min_fin_med = _compute_chunk_step_budget(500_000, 200_000, 32_768, is_final_chunk=True, cfg=cfg)
    assert (t_nf_med, ev_nf_med, min_nf_med) == (t_fin_med, ev_fin_med, min_fin_med)
    t_nf_lg, ev_nf_lg, min_nf_lg = _compute_chunk_step_budget(8_000_000, 2_000_000, 65_536, is_final_chunk=False, cfg=cfg)
    t_fin_lg, ev_fin_lg, min_fin_lg = _compute_chunk_step_budget(8_000_000, 2_000_000, 65_536, is_final_chunk=True, cfg=cfg)
    assert (t_nf_lg, ev_nf_lg, min_nf_lg) == (t_fin_lg, ev_fin_lg, min_fin_lg)
    assert t_nf_lg <= cfg.chunk_max_steps == 10_000

    # Strict delta_cal <= 0.05 guardrail with smooth cooldown entry (never accepts best_state with d_cal > 0.05)
    rng = np.random.Generator(np.random.PCG64(707))
    seqs = [rng.integers(0, VOCAB_AA, size=32, dtype=np.uint8) for _ in range(16)]
    corp = ClosedLoopCorpus.from_sequences(seqs, cluster_ids=[f"c_{i % 2}" for i in range(16)])
    res_corp = ClosedLoopCorpus.from_sequences(
        [rng.integers(0, VOCAB_AA, size=32, dtype=np.uint8) for _ in range(8)],
        cluster_ids=[f"c_{i % 2}" for i in range(8)],
    )
    cfg_hot = PrequentialConfig(
        n_layers=1,
        objective="mlm_15",
        precision="fp32",
        peak_lr=5.0,
        muon_lr=5.0,
        seed=19,
    )
    dev = torch.device("cpu")
    _, wrapped = _make_probe_model(cfg_hot, dev)
    opt = build_closed_loop_optimizer(wrapped, optimizer_name="muon", peak_lr=5.0, muon_lr=5.0, weight_decay=0.0, device=dev)
    tr = _train_steps_on_subset(
        wrapped,
        opt,
        corp,
        np.arange(corp.n_sequences, dtype=np.int64),
        n_steps=12,
        batch_tokens=65536,
        cfg=cfg_hot,
        device=dev,
        donor_3d=None,
        warmup_steps=1,
        res_corpora=[res_corp],
        eval_every=2,
        min_steps=2,
        track_best_cal=True,
        cooldown_fraction=0.50,
    )
    assert tr["best_state"] is not None
    assert tr["best_delta_cal"] <= 0.05
    # Verify cooldown entry actually ran >= 4 steps (step 2 triggers cooldown, step 4 breaks on d_cal > 0.10)
    assert tr["steps_run"] >= 4


def test_multitarget_conditional_dynamic_derange_and_subordinate_modes() -> None:
    """Verify dynamic_step derangement, struct_3di (none/seq), joint_seq_3di, and subordinate burial/ca_dist_profile Method A+B."""
    rng = np.random.Generator(np.random.PCG64(2027))
    n_seq, seq_len = 24, 16
    toks = [rng.integers(0, VOCAB_AA, size=seq_len, dtype=np.uint8) for _ in range(n_seq)]
    s3dis = [rng.integers(0, VOCAB_AA, size=seq_len, dtype=np.uint8) for _ in range(n_seq)]
    cas = [rng.standard_normal((seq_len, 3)).astype(np.float32) * 4.0 for _ in range(n_seq)]
    corpus = ClosedLoopCorpus.from_sequences(
        toks,
        cluster_ids=[f"c_{i % 6}" for i in range(n_seq)],
        fold_ids=[f"f_{i % 6}" for i in range(n_seq)],
        ca_coords_list=cas,
        struct_3di_list=s3dis,
    )
    common = dict(
        n_layers=1,
        objective="mlm_15",
        precision="fp32",
        batch_tokens=128,
        micro_batch_seqs=8,
        eval_batch_size=8,
        n_chunks=2,
        chunk_min_steps=2,
        chunk_max_steps=2,
        final_replay_max_steps=2,
        chunk_eval_every=2,
        n_bootstrap=4,
        seed=13,
    )

    # 1) dynamic_step deranged_3di
    r_dyn = run_disjoint_mask_7pass(
        corpus,
        PrequentialConfig(**common, mode_3d="deranged_3di", deranged_mode="dynamic_step"),
        device="cpu",
    )
    assert r_dyn["deranged_mode"] == "dynamic_step"
    assert r_dyn["K_reuse"] >= 0.0

    # 2) struct_3di conditioned on seq (and unconditional)
    r_3di_seq = run_disjoint_mask_7pass(
        corpus,
        PrequentialConfig(**common, target_mode="struct_3di", condition_mode="seq"),
        device="cpu",
    )
    assert r_3di_seq["target_mode"] == "struct_3di"
    assert r_3di_seq["condition_mode"] == "seq"
    assert 0.0 < r_3di_seq["H_0_empirical"] <= H_0 + 1e-6

    # 3) joint_seq_3di dual parallel heads
    r_joint = run_disjoint_mask_7pass(
        corpus,
        PrequentialConfig(**common, target_mode="joint_seq_3di", condition_mode="none"),
        device="cpu",
    )
    assert r_joint["target_mode"] == "joint_seq_3di"
    assert r_joint["K_reuse"] == pytest.approx(r_joint["K_reuse_seq"] + r_joint["K_reuse_struct_3di"], abs=1e-6)
    assert r_joint["L_D"] == pytest.approx(r_joint["L_D_seq"] + r_joint["L_D_struct_3di"], abs=1e-6)

    # 4) subordinate burial & ca_dist_profile reporting Method A (discrete 2*eps) + Method B (Gaussian NLL)
    for t_sub in ("burial", "ca_dist_profile"):
        r_sub = run_disjoint_mask_7pass(
            corpus,
            PrequentialConfig(
                **common,
                target_mode=t_sub,
                condition_mode="seq",
                tolerance_eps=(0.1, 0.25),
            ),
            device="cpu",
        )
        assert r_sub["target_mode"] == t_sub
        assert set(r_sub["method_a_discrete_by_eps"].keys()) == {"0.1", "0.25"}
        assert set(r_sub["method_b_gaussian_by_eps"].keys()) == {"0.1", "0.25"}
        # Tighter tolerance eps=0.1 yields strictly higher prior entropy H_{0,eps} than eps=0.25
        assert r_sub["method_b_gaussian_by_eps"]["0.1"]["H_0_eps"] > r_sub["method_b_gaussian_by_eps"]["0.25"]["H_0_eps"]
        assert r_sub["method_a_discrete_by_eps"]["0.1"]["n_bins"] > r_sub["method_a_discrete_by_eps"]["0.25"]["n_bins"]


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


def test_audit_invariants_pruned_control_opt_restore_sync_mask_params_and_guards(tmp_path: Path) -> None:
    """Verify matched-unpruned control, optimizer momentum restore, sync joint masking, exact_total_params, signed delta_K_cond, deranged exclusion & P* overwrite guard."""
    import json
    from scripts.closed_loop.build_curated_datasets import build_parser, emit_packed_npz
    from scripts.closed_loop.run_alignment_dynamics import compute_all_preregistered_p_star, main as align_main
    from scripts.closed_loop.run_demand_prequential import main as demand_main
    from src.infosd.closed_loop.backbone import (
        ProportionalConfig,
        ProportionalTransformer,
        count_proportional_parameters,
    )
    from src.infosd.closed_loop.data import prepare_closed_loop_batch
    from src.infosd.closed_loop.prequential import (
        PrequentialConfig,
        _clone_opt_state_cpu,
        _load_opt_state_to_device,
        _make_probe_model,
        _train_steps_on_subset,
        build_closed_loop_optimizer,
    )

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

    # 2) Signed delta_K_cond preserves negative values when k_c > k_u (no max(0, .) clamping)
    neg_cond = compute_conditional_demand_reduction(10.0e6, 11.5e6, 10.2e6)
    assert neg_cond["delta_K_cond"] == pytest.approx(-1.5e6, abs=1e-6)
    assert neg_cond["relative_reduction"] == pytest.approx(-0.15, abs=1e-6)

    # 3) Optimizer state snapshot/restore matches best checkpoint, not post-overfit momentum
    rng = np.random.Generator(np.random.PCG64(5150))
    seqs = [rng.integers(0, VOCAB_AA, size=24, dtype=np.uint8) for _ in range(16)]
    corp = ClosedLoopCorpus.from_sequences(seqs, cluster_ids=[f"c_{i % 2}" for i in range(16)])
    res_c = ClosedLoopCorpus.from_sequences(seqs[:6], cluster_ids=[f"c_{i % 2}" for i in range(6)])
    cfg_opt = PrequentialConfig(n_layers=1, precision="fp32", peak_lr=0.5, muon_lr=0.5, seed=9)
    dev = torch.device("cpu")
    raw_m, wrapped_m = _make_probe_model(cfg_opt, dev)
    opt = build_closed_loop_optimizer(wrapped_m, optimizer_name="muon", peak_lr=0.5, muon_lr=0.5, weight_decay=0.0, device=dev)
    tr = _train_steps_on_subset(
        wrapped_m,
        opt,
        corp,
        np.arange(corp.n_sequences, dtype=np.int64),
        n_steps=6,
        batch_tokens=65536,
        cfg=cfg_opt,
        device=dev,
        donor_3d=None,
        warmup_steps=1,
        res_corpora=[res_c],
        eval_every=2,
        min_steps=2,
        track_best_cal=True,
    )
    assert tr["best_opt_state"] is not None
    # Mutate optimizer state to simulate post-overfit contamination, then restore best_opt_state
    for st in opt.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                v.fill_(999.0)
    _load_opt_state_to_device(opt, tr["best_opt_state"], dev)
    reloaded = _clone_opt_state_cpu(opt)
    for pid, st in tr["best_opt_state"]["state"].items():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                assert torch.allclose(reloaded["state"][pid][k], v)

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

    # 5) Deranged receipts excluded from P* resolution + frozen P* overwrite guard
    dem_d = tmp_path / "dem_guard"
    sup_d = tmp_path / "sup_guard"
    bun_d = tmp_path / "bun_guard" / "supply_demand_alignment"
    dem_d.mkdir()
    sup_d.mkdir()
    bun_d.mkdir(parents=True)
    for m_cl, fn in ((64, "train_m64_16m.npz"), (1024, "train_m1024_16m.npz")):
        tot = m_cl * 4
        np.savez(
            bun_d / fn,
            tokens_flat=np.zeros(tot * 8, dtype=np.uint8),
            offsets=np.arange(0, (tot + 1) * 8, 8, dtype=np.int64),
            lengths=np.full(tot, 8, dtype=np.int32),
            cluster_ids=np.repeat(np.arange(m_cl, dtype=np.int32), 4),
            cluster_names=np.array([f"CATH:1.10.{k}" for k in range(m_cl)], dtype=str),
        )
    (dem_d / "inter.json").write_text(
        json.dumps({"experiment": "demand_inter_cluster_power_law", "power_law_fit": {"K_global": 200_000.0, "alpha": 0.7}}),
        encoding="utf-8",
    )
    (dem_d / "intra.json").write_text(
        json.dumps({"experiment": "demand_intra_cluster_saturation", "saturation_fit": {"A_asymptotic_bits_per_cluster": 50_000.0, "kappa_log_saturation": 2.0}}),
        encoding="utf-8",
    )
    for obj, c_v in (("ar", 3.0), ("mlm_15", 0.75), ("oa_uniform", 0.2)):
        (sup_d / f"sup_{obj}.json").write_text(
            json.dumps({"experiment": "supply_capacity_calibration", "objective": obj, "c_inf": c_v, "converged_plateau": True, "trajectory": [{"epoch": 0, "c": 0.0}, {"epoch": 1500, "c": c_v}]}),
            encoding="utf-8",
        )
    # Plant a deranged receipt claiming se3_jitter struct_mode with huge fake K_reuse -> MUST be ignored!
    (dem_d / "deranged_se3_fake.json").write_text(
        json.dumps({"target_mode": "seq", "condition_mode": "deranged_se3", "mode_3d": "deranged_se3", "struct_mode": "se3_jitter", "K_reuse": 1.0, "D_tokens": 1_000_000}),
        encoding="utf-8",
    )
    (dem_d / "seq_only.json").write_text(
        json.dumps({"target_mode": "seq", "condition_mode": "none", "mode_3d": "seq_only", "struct_mode": "none", "K_reuse": 500_000.0, "D_tokens": 1_000_000}),
        encoding="utf-8",
    )
    p_doc = compute_all_preregistered_p_star(dem_d, sup_d, bundle_dir=tmp_path / "bun_guard", struct_mode="se3_jitter")
    # Without a genuine real se3_jitter receipt, delta_K_cond must remain 0.0 (deranged receipt ignored!)
    assert p_doc["delta_K_cond"] == pytest.approx(0.0)

    frozen_p = tmp_path / "preregistered_p_star.json"
    frozen_p.write_text(json.dumps({"frozen": True}), encoding="utf-8")
    with pytest.raises(FileExistsError, match="--overwrite-p-star"):
        align_main(
            [
                "--compute-p-star-only",
                "--demand-dir", str(dem_d),
                "--supply-dir", str(sup_d),
                "--bundle-dir", str(tmp_path / "bun_guard"),
                "--p-star-json", str(frozen_p),
                "--output-json", str(frozen_p),
            ]
        )
    # Explicit --overwrite-p-star succeeds
    assert (
        align_main(
            [
                "--compute-p-star-only",
                "--overwrite-p-star",
                "--demand-dir", str(dem_d),
                "--supply-dir", str(sup_d),
                "--bundle-dir", str(tmp_path / "bun_guard"),
                "--p-star-json", str(frozen_p),
                "--output-json", str(frozen_p),
            ]
        )
        == 0
    )

    # 6) emit-unpruned-matched-controls + --sweep-pruned-caps external holdout evaluation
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

    out_dp = tmp_path / "dp_eval.json"
    rc_dp = demand_main(
        [
            "--corpus-path", str(dp_dir),
            "--corpus-kind", "natural",
            "--estimator", "disjoint_mask_7pass",
            "--n-layers", "1",
            "--precision", "fp32",
            "--n-chunks", "2",
            "--chunk-min-steps", "2",
            "--chunk-max-steps", "2",
            "--sweep-pruned-caps", "4",
            "--output-json", str(out_dp),
        ]
    )
    assert rc_dp == 0
    dp_doc = json.loads(out_dp.read_text(encoding="utf-8"))
    assert dp_doc["external_full_distribution_holdout"] is True
    assert len(dp_doc["runs"]) == 1 and len(dp_doc["runs_unpruned_matched"]) == 1
    assert "unpruned_matched_control" in dp_doc["runs"][0]
    assert dp_doc["runs"][0]["unpruned_matched_control"]["D_tokens"] == dp_doc["runs"][0]["D_tokens"]


def test_prequential_chunk_checkpoint_resume_and_cli_cleanup(tmp_path: Path) -> None:
    """Verify chunk/rung checkpoint interrupt & resume reproduces 7-pass and BSL cleanly and CLI deletes .pt."""
    from scripts.closed_loop.run_demand_prequential import main as demand_main

    rng = np.random.Generator(np.random.PCG64(7777))
    seqs = [rng.integers(0, VOCAB_AA, size=20, dtype=np.uint8) for _ in range(24)]
    corp = ClosedLoopCorpus.from_sequences(seqs, cluster_ids=[f"c_{i % 4}" for i in range(24)])
    res_c = ClosedLoopCorpus.from_sequences(seqs[:6], cluster_ids=[f"c_{i % 4}" for i in range(6)])

    base_kw = dict(
        n_layers=1,
        precision="fp32",
        n_chunks=3,
        min_first_chunk_tokens=64,
        chunk_min_steps=2,
        chunk_max_steps=2,
        chunk_eval_every=2,
        n_rungs=3,
        rung_epochs=2,
        rung_min_steps=2,
        rung_max_steps=2,
        rung_eval_every=2,
        n_bootstrap=8,
        seed=42,
    )
    # 7-pass: uninterrupted reference vs resume from chunk 1 checkpoint
    ref_7p = run_disjoint_mask_7pass(corp, PrequentialConfig(**base_kw), reserved_corpus=res_c, device="cpu")
    ckpt_7p = tmp_path / "ckpt_7p.pt"
    _ = run_disjoint_mask_7pass(
        corp, PrequentialConfig(**base_kw, checkpoint_path=ckpt_7p), reserved_corpus=res_c, device="cpu"
    )
    assert ckpt_7p.is_file()
    # Roll checkpoint back to next_chunk_idx = 1 (simulating preemption after chunk 0!) and resume
    saved = torch.load(ckpt_7p, map_location="cpu", weights_only=False)
    saved["next_chunk_idx"] = 1
    saved["chunk_records"] = saved["chunk_records"][:1]
    saved["chunk_per_seq"] = saved["chunk_per_seq"][:1]
    saved["chunk_token_spans"] = saved["chunk_token_spans"][:1]
    saved["u_mid_points"] = saved["u_mid_points"][:1]
    saved["l_chunk_points"] = saved["l_chunk_points"][:1]
    saved["lh_chunk_cal_per_set"] = saved["lh_chunk_cal_per_set"][:1]
    saved["cum_tokens"] = int(saved["chunk_records"][0]["cumulative_tokens"])
    saved["step_cursor"] = int(saved["chunk_records"][0]["replay_steps"])
    torch.save(saved, ckpt_7p)
    resumed_7p = run_disjoint_mask_7pass(
        corp, PrequentialConfig(**base_kw, checkpoint_path=ckpt_7p), reserved_corpus=res_c, device="cpu"
    )
    assert len(resumed_7p["chunks"]) == 3
    assert resumed_7p["D_tokens"] == ref_7p["D_tokens"]
    assert resumed_7p["K_reuse"] >= 0.0

    # BSL: uninterrupted reference vs resume from rung 1 checkpoint
    ref_bsl = run_block_step_ladder(corp, PrequentialConfig(**base_kw), reserved_corpus=res_c, device="cpu")
    ckpt_bsl = tmp_path / "ckpt_bsl.pt"
    _ = run_block_step_ladder(
        corp, PrequentialConfig(**base_kw, checkpoint_path=ckpt_bsl), reserved_corpus=res_c, device="cpu"
    )
    assert ckpt_bsl.is_file()
    saved_b = torch.load(ckpt_bsl, map_location="cpu", weights_only=False)
    saved_b["next_rung_idx"] = 1
    saved_b["rung_records"] = saved_b["rung_records"][:1]
    saved_b["per_seq_matrix_set0"] = saved_b["per_seq_matrix_set0"][:1]
    saved_b["u_points"] = saved_b["u_points"][:2]
    saved_b["l_points"] = saved_b["l_points"][:2]
    saved_b["l_cal_points"] = saved_b["l_cal_points"][:2]
    saved_b["l_points_per_set"] = [x[:2] for x in saved_b["l_points_per_set"]]
    saved_b["l_cal_points_per_set"] = [x[:2] for x in saved_b["l_cal_points_per_set"]]
    torch.save(saved_b, ckpt_bsl)
    resumed_bsl = run_block_step_ladder(
        corp, PrequentialConfig(**base_kw, checkpoint_path=ckpt_bsl), reserved_corpus=res_c, device="cpu"
    )
    assert resumed_bsl["K_reuse"] == pytest.approx(ref_bsl["K_reuse"], abs=1e-5)

    # CLI deletes --checkpoint-path once final JSON seals
    cli_ckpt = tmp_path / "cli_demand.pt"
    cli_out = tmp_path / "cli_demand.json"
    rc = demand_main(
        [
            "--corpus-kind", "random",
            "--random-tokens", "8192",
            "--estimator", "disjoint_mask_7pass",
            "--n-layers", "1",
            "--precision", "fp32",
            "--n-chunks", "2",
            "--chunk-min-steps", "2",
            "--chunk-max-steps", "2",
            "--checkpoint-path", str(cli_ckpt),
            "--output-json", str(cli_out),
        ]
    )
    assert rc == 0 and cli_out.is_file()
    assert not cli_ckpt.exists()


def test_nodal_trapezoid_helper_joint_res_and_heavy_tail_pruning_control(tmp_path: Path) -> None:
    """Verify nodal-trapezoid receipt helper (2x tail-bias fix + 1e-12 closure), joint res trajectory, and emit-heavy-tail-pruning-control."""
    import json
    from scripts.closed_loop.analyze_closed_loop import recompute_7pass_nodal_trapezoid_from_receipt
    from scripts.closed_loop.build_curated_datasets import build_parser, emit_packed_npz

    # 1) Analytic single-triangle & geometric-grid test: left Riemann overcounts final triangle by exactly 2x vs nodal trapezoid
    mock_receipt = {
        "D_tokens": 1000,
        "L_D_cal": 2.0,
        "L_D_cal_per_set": [2.0, 2.0, 2.0],
        "L_F_cal": 3.0,
        "L_F_cal_per_set": [3.0, 3.0, 3.0],
        "chunks": [
            {
                "chunk_tokens": 200,
                "L_H_cal_bits_per_res": 4.0,
                "L_H_cal_bits_per_res_per_set": [4.0, 4.0, 4.0],
                "L_F_cal_bits_per_res": 4.0,
                "L_F_cal_bits_per_res_per_set": [4.0, 4.0, 4.0],
            },
            {
                "chunk_tokens": 800,
                "L_H_cal_bits_per_res": 3.0,
                "L_H_cal_bits_per_res_per_set": [3.0, 3.0, 3.0],
                "L_F_cal_bits_per_res": 3.2,
                "L_F_cal_bits_per_res_per_set": [3.2, 3.2, 3.2],
            },
        ],
    }
    # Left Riemann: 200*(4-2) + 800*(3-2) = 400 + 800 = 1200
    # Nodal trapezoid on u=(0, 200, 1000), diff=(2, 1, 0): 0.5*200*(2+1) + 0.5*800*(1+0) = 300 + 400 = 700
    # Global diff=(1.0, 0.2, 0.0): 0.5*200*(1.0+0.2) + 0.5*800*(0.2+0.0) = 120 + 80 = 200
    # Cluster diff=(1.0, 0.8, 0.0): 0.5*200*(1.0+0.8) + 0.5*800*(0.8+0.0) = 180 + 320 = 500
    rec = recompute_7pass_nodal_trapezoid_from_receipt(mock_receipt)
    assert rec["K_reuse_left_riemann"] == pytest.approx(1200.0, abs=1e-12)
    assert rec["K_reuse_trapz"] == pytest.approx(700.0, abs=1e-12)
    assert rec["K_global_trapz"] == pytest.approx(200.0, abs=1e-12)
    assert rec["K_cluster_trapz"] == pytest.approx(500.0, abs=1e-12)
    assert rec["closure_error_bits"] < 1e-12

    # 2) Joint dual-head records reserved-set nodal trajectory & stream-chunk diagnostic with exact closure
    rng = np.random.Generator(np.random.PCG64(4242))
    n_seq, seq_len = 24, 16
    toks = [rng.integers(0, VOCAB_AA, size=seq_len, dtype=np.uint8) for _ in range(n_seq)]
    s3dis = [rng.integers(0, VOCAB_AA, size=seq_len, dtype=np.uint8) for _ in range(n_seq)]
    corp_j = ClosedLoopCorpus.from_sequences(
        toks, cluster_ids=[f"c_{i % 6}" for i in range(n_seq)], struct_3di_list=s3dis
    )
    r_j = run_disjoint_mask_7pass(
        corp_j,
        PrequentialConfig(
            n_layers=1,
            precision="fp32",
            target_mode="joint_seq_3di",
            condition_mode="none",
            n_chunks=3,
            min_first_chunk_tokens=64,
            chunk_min_steps=2,
            chunk_max_steps=2,
            chunk_eval_every=2,
            seed=19,
        ),
        device="cpu",
    )
    assert all("L_seq_res" in c and "L_struct_3di_res" in c and "L_total_res" in c for c in r_j["chunks"])
    assert abs(r_j["K_reuse_seq"] + r_j["K_reuse_struct_3di"] - r_j["K_reuse"]) < 1e-12
    assert "K_reuse_stream_chunks" in r_j and "K_reuse_seq_stream_chunks" in r_j

    # 3) emit-heavy-tail-pruning-control end-to-end: zero leakage, OMG==0, stratified reserved sets, matched-D control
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






