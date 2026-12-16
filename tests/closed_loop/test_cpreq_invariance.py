"""Unit tests for c_preq cross-scale invariance: broken-stick knee regression, scaled alignment grids, and dataset suite."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.closed_loop.analyze_cpreq_invariance import analyze_cpreq_invariance
from scripts.closed_loop.analyze_parallel_block_ladder import analyze_parallel_block_ladder
from scripts.closed_loop.build_curated_datasets import (
    _cluster_dist_jsd_tv,
    build_kmer_inverted_index,
    build_parser,
    emit_packed_npz,
    max_shared_kmers_against_index,
)
from scripts.closed_loop.run_alignment_dynamics import main as align_cli_main
from src.infosd.closed_loop.alignment import (
    ALIGNMENT_CHECKPOINT_EPOCHS,
    PREFIX_LADDER_CHECKPOINT_EPOCHS,
    AlignmentRunConfig,
    default_cooldown_start_epoch,
    resolve_prefix_node_budget,
    run_alignment_experiment,
    scale_alignment_checkpoint_epochs,
    scale_prefix_ladder_checkpoint_epochs,
)
from src.infosd.closed_loop.backbone import (
    H_0,
    PROPORTIONAL_LAYERS_ALL,
    VOCAB_AA,
    default_micro_batch_seqs,
    resolve_calibrated_lrs,
)
from src.infosd.closed_loop.cpreq_analysis import (
    compute_block_ladder_integral,
    compute_cpreq_and_blind_extrapolation,
    compute_lower_envelope_nodes,
    fit_broken_stick_knee,
)
from src.infosd.closed_loop.data import ClosedLoopCorpus, slice_geometric_prefix_corpus


def test_fit_broken_stick_knee_exact_recovery_ci_and_bifurcation() -> None:
    """Verify continuous broken-stick knee regression exact recovery, CI, L=1 sensitivity, and delta_cal bifurcation."""
    p_true = 4.2e6
    dh_max_true = 1.65
    b_true = 0.22
    ps = np.array([15e3, 110e3, 360e3, 860e3, 1.67e6, 2.89e6, 6.83e6, 13.3e6, 29.3e6, 54.6e6], dtype=np.float64)
    ys = dh_max_true - b_true * np.maximum(0.0, math.log(p_true) - np.log(ps))
    # Delta_cal stays near noise floor 0.008 below 3M, then ramps past 0.038 around 4.5M
    dcal = np.array([0.008, 0.009, 0.007, 0.008, 0.010, 0.015, 0.085, 0.40, 1.5, 4.0], dtype=np.float64)
    tg = np.array([0.001, 0.002, 0.003, 0.004, 0.005, 0.006, -0.01, -0.02, -0.03, -0.05], dtype=np.float64)

    fit = fit_broken_stick_knee(
        ps,
        ys,
        dcal,
        min_under_points=3,
        min_over_points=2,
        trailing_gains=tg,
        n_bootstrap=100,
    )
    assert fit["P_star"] == pytest.approx(p_true, rel=1e-4)
    assert fit["delta_h_max"] == pytest.approx(dh_max_true, abs=1e-4)
    assert fit["b_slope"] == pytest.approx(b_true, abs=1e-4)
    assert fit["a_intercept"] == pytest.approx(dh_max_true - b_true * math.log(p_true), abs=1e-4)
    assert fit["R2"] == pytest.approx(1.0, abs=1e-8)
    assert fit["R2_under"] == pytest.approx(1.0, abs=1e-8)
    assert fit["n_under"] == 6 and fit["n_over"] == 4
    assert fit["P_bifurcation_cal"] is not None
    assert 2.89e6 < fit["P_bifurcation_cal"] < 6.83e6
    assert fit["undercapacity_trailing_gain_max"] == pytest.approx(0.006)
    assert fit["sensitivity_exclude_smallest_scale"] is not None
    assert abs(fit["sensitivity_exclude_smallest_scale"]["rel_shift_excl_L1"]) < 1e-3

    # Noisy test -> finite 95% CI bracketing true P*
    rng = np.random.Generator(np.random.PCG64(99))
    ys_noisy = ys + rng.normal(0.0, 0.015, size=ys.size)
    fit_n = fit_broken_stick_knee(ps, ys_noisy, n_bootstrap=150, seed=99)
    assert fit_n["P_star_ci95_low"] < p_true < fit_n["P_star_ci95_high"]

    # Too few points fails fast
    with pytest.raises(ValueError, match="min_under_points"):
        fit_broken_stick_knee(ps[:4], ys[:4], min_under_points=3, min_over_points=2)


def test_cpreq_blind_extrapolation_and_cli_plotter_e2e(tmp_path: Path) -> None:
    """Verify analyze_cpreq_invariance computes c_preq, Eq. (16) blind extrapolation, probe check, CSVs, and 3 figures."""
    dem_dir = tmp_path / "demand"
    al_dir = tmp_path / "alignment"
    out_dir = tmp_path / "out"
    dem_dir.mkdir()
    al_dir.mkdir()

    c_true = 0.85
    datasets = [
        ("syn_a1p0_m16_n96", 393_216, 0.85e6, 10),
        ("syn_a1p0_m64_n96", 1_572_864, 3.40e6, 13),
        ("natural_uniform_D2p0M", 2_000_000, 1.70e6, 10),
        ("natural_uniform_D16p0M", 16_000_000, 6.80e6, 16),
        ("natural_m64_16m", 16_384_000, 5.10e6, 13),
        ("natural_pruned_ncap32", 14_500_000, 7.65e6, 16),
    ]
    ps_grid = [15e3, 110e3, 360e3, 860e3, 1.67e6, 2.89e6, 6.83e6, 13.3e6, 29.3e6, 54.6e6]
    ls_grid = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16]

    for ds_id, d_tok, k_true, l_probe in datasets:
        p_star_true = k_true / c_true
        # Demand receipt (with nodal L_H_cal trajectory so recompute_7pass_nodal_trapezoid_from_receipt runs!)
        l_d_cal = 2.5
        # Single chunk of length d_tok: nodal trapz = 0.5 * d_tok * (lh_0 - l_d_cal) = k_true
        lh_0 = l_d_cal + (2.0 * k_true / float(d_tok))
        dem_doc = {
            "estimator": "disjoint_mask_7pass",
            "n_layers": l_probe,
            "D_tokens": d_tok,
            "L_D": l_d_cal,
            "L_D_cal": l_d_cal,
            "L_D_cal_per_set": [l_d_cal, l_d_cal, l_d_cal],
            "L_F_cal": 3.5,
            "L_F_cal_per_set": [3.5, 3.5, 3.5],
            "delta_cal_final": 0.015,
            "K_reuse": k_true,
            "K_reuse_se_3set": 0.0,
            "K_reuse_stream_chunks": k_true * 0.98,
            "chunks": [
                {
                    "chunk_tokens": d_tok,
                    "L_H_cal_bits_per_res": lh_0,
                    "L_H_cal_bits_per_res_per_set": [lh_0, lh_0, lh_0],
                    "L_F_cal_bits_per_res": 4.0,
                    "L_F_cal_bits_per_res_per_set": [4.0, 4.0, 4.0],
                }
            ],
        }
        (dem_dir / f"{ds_id}_L{l_probe}.json").write_text(json.dumps(dem_doc), encoding="utf-8")
        # Add larger-L probe check for natural_m64_16m
        if ds_id == "natural_m64_16m":
            dem_lg = dict(dem_doc, n_layers=16)
            (dem_dir / f"{ds_id}_L16.json").write_text(json.dumps(dem_lg), encoding="utf-8")

        for l_v, p_v in zip(ls_grid, ps_grid):
            dh = 1.60 - 0.20 * max(0.0, math.log(p_star_true) - math.log(p_v))
            lh_cal = H_0 - dh
            dcal_h = 0.01 if p_v < p_star_true else 0.20 * (p_v / p_star_true)
            al_doc = {
                "experiment": "supply_demand_alignment_dynamics",
                "group_name": ds_id,
                "objective": "mlm_15",
                "n_layers": l_v,
                "P": int(p_v),
                "D": d_tok,
                "total_epochs": 150,
                "early_stopped_post_emem": bool(p_v > 2.0 * p_star_true),
                "checkpoints": [
                    {"epoch": 0.0, "L_H": H_0, "L_H_cal": H_0, "delta_h_reuse_cal": 0.0, "delta_cal_H": 0.0, "delta_cal": 0.0},
                    {"epoch": 80.0, "L_H": lh_cal + 0.005, "L_H_cal": lh_cal + 0.005, "delta_h_reuse_cal": dh - 0.005, "delta_cal_H": dcal_h * 0.5, "delta_cal": dcal_h * 0.5},
                    {"epoch": 150.0, "L_H": lh_cal + dcal_h, "L_H_cal": lh_cal, "delta_h_reuse_cal": dh, "delta_cal_H": dcal_h, "delta_cal": dcal_h},
                ],
            }
            (al_dir / f"{ds_id}_L{l_v}.json").write_text(json.dumps(al_doc), encoding="utf-8")

    res = analyze_cpreq_invariance(
        demand_dir=dem_dir,
        alignment_dir=al_dir,
        output_dir=out_dir,
        anchor_id="natural_uniform_D2p0M",
    )
    by_ds = res["c_preq_analysis"]["by_dataset"]
    for ds_id, _, _, _ in datasets:
        assert by_ds[ds_id]["c_preq"] == pytest.approx(c_true, rel=1e-3)
        assert abs(by_ds[ds_id]["eq16_pct_error"]) < 0.2
    assert by_ds["natural_m64_16m"]["probe_scale_invariance_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert res["c_preq_analysis"]["c_preq_summary"]["c_preq_cv"] < 1e-3
    assert (out_dir / "cpreq_invariance_summary.json").is_file()
    assert (out_dir / "cpreq_invariance_summary.json.sha256").is_file()
    assert (out_dir / "cpreq_invariance_summary.csv").is_file()
    assert (out_dir / "cpreq_scale_points.csv").is_file()
    fig_names = {Path(p).name for p in res["figures_written"]}
    assert {
        "broken-stick-knee-grid.png",
        "cpreq-cross-scale-invariance.png",
        "cpreq-sampling-geometry-comparison.png",
    }.issubset(fig_names)


def test_alignment_scaled_epochs_l18_l20_synthetic_cli_and_early_stop(tmp_path: Path) -> None:
    """Verify L=18/20 smooth LR/batch scaling, scaled WSD checkpoints, custom dataset-tag synthetic CLI, and post-E_mem early stop."""
    from src.infosd.synthetic_pool import HamiltonianConfig, build_and_freeze_synthetic_gt_100m

    # 1) L=18 & L=20 smooth LR scaling (strictly non-increasing in L, zero jumps) and micro-batch ceilings
    assert 18 in PROPORTIONAL_LAYERS_ALL and 20 in PROPORTIONAL_LAYERS_ALL
    lrs = [resolve_calibrated_lrs(lv, "mlm_15") for lv in (10, 13, 16, 18, 20)]
    for i in range(len(lrs) - 1):
        assert lrs[i][0] >= lrs[i + 1][0] and lrs[i][1] >= lrs[i + 1][1]
    assert default_micro_batch_seqs(16) == 32
    assert default_micro_batch_seqs(18) == 24
    assert default_micro_batch_seqs(20) == 16

    # 2) Scaled WSD cooldown & checkpoint epochs for arbitrary total_epochs
    assert default_cooldown_start_epoch(150) == pytest.approx(125.0)
    assert default_cooldown_start_epoch(600) == pytest.approx(500.0)
    assert default_cooldown_start_epoch(120) == pytest.approx(100.0)
    assert scale_alignment_checkpoint_epochs(150) == ALIGNMENT_CHECKPOINT_EPOCHS
    ck600 = scale_alignment_checkpoint_epochs(600)
    assert ck600[0] == 0.0 and ck600[-1] == 600.0 and len(ck600) == len(ALIGNMENT_CHECKPOINT_EPOCHS)

    # 3) Custom --dataset-tag + --synthetic-dir CLI e2e
    syn_dir = tmp_path / "syn_pool"
    build_and_freeze_synthetic_gt_100m(
        syn_dir,
        ham_config=HamiltonianConfig(master_seed=303, motif_sharing_alpha=1.0),
        n_seen_families=64,
        n_unseen_families=64,
        seqs_per_seen_family=4,
        seqs_per_unseen_family=2,
        device="cpu",
    )
    out_syn = tmp_path / "syn_align_L1.json"
    rc = align_cli_main(
        [
            "--dataset-tag", "syn_a1p0_m16_n2",
            "--objective", "mlm_15",
            "--synthetic-dir", str(syn_dir),
            "--synthetic-m", "16",
            "--fixed-n-per-cluster", "2",
            "--n-layers", "1",
            "--precision", "fp32",
            "--target-tokens-per-step", "2048",
            "--micro-batch-seqs", "8",
            "--eval-batch-size", "8",
            "--total-epochs", "3",
            "--skip-probes",
            "--output-json", str(out_syn),
        ]
    )
    assert rc == 0 and out_syn.is_file()
    doc = json.loads(out_syn.read_text(encoding="utf-8"))
    assert doc["group_name"] == "syn_a1p0_m16_n2"
    assert doc["objective"] == "mlm_15"
    assert doc["total_epochs"] == 3
    assert doc["cooldown_start_epoch"] == pytest.approx(2.5)
    assert doc["m_clusters"] == 16
    assert "early_stopped_post_emem" in doc and "best_L_H_cal" in doc

    # 4) Verify post-E_mem early stopping fires when model generalizes first (lowering L_H_cal) then overfits (L_H_cal rises >= +0.025 & delta_cal_H >= 0.12)
    rng = np.random.Generator(np.random.PCG64(777))
    motif = rng.integers(0, VOCAB_AA, size=24, dtype=np.uint8)

    def _noisy_motif_seqs(n_s: int, flip_p: float = 0.35) -> list[np.ndarray]:
        out_s = []
        for _ in range(n_s):
            s = motif.copy()
            fl = rng.random(24) < flip_p
            s[fl] = rng.integers(0, VOCAB_AA, size=int(fl.sum()), dtype=np.uint8)
            out_s.append(s)
        return out_s

    tr_c = ClosedLoopCorpus.from_sequences(_noisy_motif_seqs(8, 0.35))
    h_c = ClosedLoopCorpus.from_sequences(_noisy_motif_seqs(12, 0.35))
    f_c = ClosedLoopCorpus.from_sequences([rng.integers(0, VOCAB_AA, size=24, dtype=np.uint8) for _ in range(6)])
    es_res = run_alignment_experiment(
        AlignmentRunConfig(
            group_name="custom_early_stop_test",
            n_layers=2,
            objective_override="ar",
            precision="fp32",
            peak_lr=0.02,
            muon_lr=0.04,
            target_tokens_per_step=128,
            micro_batch_seqs=8,
            eval_batch_size=12,
            total_epochs=60,
            checkpoint_epochs=(0.0, 2.0, 4.0, 8.0, 12.0, 18.0, 25.0, 35.0, 45.0, 60.0),
            skip_probes=True,
            early_stop_post_emem=True,
            early_stop_min_steps=2,
            seed=11,
        ),
        train_corpus=tr_c,
        h_corpus=[h_c],
        f_corpus=[f_c],
        device="cpu",
    )
    assert es_res["early_stopped_post_emem"] is True
    assert es_res["checkpoints"][-1]["epoch"] < 60.0


def test_build_cpreq_invariance_suite_zero_leakage_jsd_and_nested_tiers(tmp_path: Path) -> None:
    """Verify build-cpreq-invariance-suite emits OMG==0, 5-mer zero-leakage uniform/m1024/ncap32 sets with JSD/TV audit."""
    rng = np.random.Generator(np.random.PCG64(202605))
    h_dir = tmp_path / "holdouts"
    pool_dir = tmp_path / "pools"
    out_dir = tmp_path / "out_suite"
    h_dir.mkdir()
    pool_dir.mkdir()
    L = 60

    def _mk() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            rng.integers(0, VOCAB_AA, size=L, dtype=np.uint8),
            rng.integers(0, VOCAB_AA, size=L, dtype=np.uint8),
            rng.standard_normal((L, 3)).astype(np.float32),
            np.ones(L, dtype=np.uint8),
        )

    # 3 holdout_F sets with topology 9.99.99
    f_tok_leaked = rng.integers(0, VOCAB_AA, size=L, dtype=np.uint8)
    for s_id in range(3):
        t0, z0, c0, m0 = _mk()
        emit_packed_npz(
            h_dir / f"holdout_F_set{s_id}.npz",
            tokens_list=[f_tok_leaked.copy() if s_id == 0 else t0],
            z1_list=[z0], ca_list=[c0], mask_list=[m0],
            plddt_list=[95.0], cluster_ids=[0], cluster_names=["CATH:9.99.99.10"], seq_ids=[f"hf_{s_id}"],
        )

    # Mother pool across 10 curated CATH:/PF: families (24 seqs each = 240 seqs, 14,400 tokens) + 1 OMG + 1 F-leaked topo + 1 exact F copy
    fams = [f"CATH:1.10.{k + 1}.10" for k in range(6)] + [f"PF:PF000{k + 1:02d}" for k in range(4)] + ["OMG:bucket_bad", "CATH:9.99.99.20"]
    toks_p, z1_p, ca_p, mk_p, cid_p, sid_p = [], [], [], [], [], []
    for fi in range(len(fams)):
        for j in range(24):
            t, z, c, m = _mk()
            if fi == 0 and j == 0:
                t = f_tok_leaked.copy()
            toks_p.append(t); z1_p.append(z); ca_p.append(c); mk_p.append(m)
            cid_p.append(fi); sid_p.append(f"mp_{fi}_{j}")
    n_p = len(toks_p)
    np.savez(
        pool_dir / "mother_curated_part0.npz",
        tokens_flat=np.concatenate(toks_p).astype(np.uint8),
        struct_3di_flat=np.concatenate(z1_p).astype(np.uint8),
        ca_coords_flat=np.concatenate(ca_p, axis=0).astype(np.float32),
        coord_mask_flat=np.concatenate(mk_p).astype(np.uint8),
        offsets=np.arange(0, (n_p + 1) * L, L, dtype=np.int64),
        lengths=np.full(n_p, L, dtype=np.int32),
        plddt=np.full(n_p, 90.0, dtype=np.float32),
        cluster_ids=np.asarray(cid_p, dtype=np.int32),
        cluster_names=np.asarray(fams, dtype=str),
        seq_ids=np.asarray(sid_p, dtype=str),
    )

    # Toy train_m1024_16m.npz covering 6 mother-pool families + 2 Pfam families with ZERO external candidates (must be carved cleanly!)
    m1024_fams = fams[:6] + ["PF:PF09901", "PF:PF09902"]
    mt, mz, mc, mm, mcid, msid = [], [], [], [], [], []
    for fi in range(len(m1024_fams)):
        n_f = 18 if fi == 0 else 8
        for j in range(n_f):
            t, z, c, m = _mk()
            mt.append(t); mz.append(z); mc.append(c); mm.append(m)
            mcid.append(fi); msid.append(f"m1024_{fi}_{j}")
    emit_packed_npz(
        h_dir / "train_m1024_16m.npz",
        tokens_list=mt, z1_list=mz, ca_list=mc, mask_list=mm,
        plddt_list=[92.0] * len(mt), cluster_ids=mcid, cluster_names=m1024_fams, seq_ids=msid,
    )

    # Also test glob expansion in --extra-curated-npz
    bp = build_parser()
    ns = bp.parse_args(
        [
            "build-cpreq-invariance-suite",
            "--holdouts-dir", str(h_dir),
            "--extra-curated-npz", str(pool_dir / "mother_*.npz"),
            "--output-dir", str(out_dir),
            "--uniform-tiers", "1200", "3600", "7200",
            "--uniform-holdout-seqs", "12",
            "--m1024-holdout-seqs", "16",
            "--pruned-ncap", "8",
            "--pruned-target-tokens", "3600",
            "--pruned-holdout-seqs", "12",
            "--seed", "42",
        ]
    )
    ns.func(ns)

    suite = out_dir / "cpreq_invariance"
    man = json.loads((suite / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert man["omg_count"] == 0
    assert man["mother_pool"]["n_clusters"] == 10  # OMG & holdout_F topology excluded!
    assert man["ingestion_stats"]["evicted_sha_dup_or_holdout"] >= 1

    # Verify natural_uniform strict prefix nesting & < 5 shared 5-mers against uniform holdouts
    u_small = ClosedLoopCorpus.from_npz(suite / "natural_uniform" / "train_uniform_D1200.npz")
    u_big = ClosedLoopCorpus.from_npz(suite / "natural_uniform" / "train_uniform_D3600.npz")
    assert list(u_big.seq_ids[: u_small.n_sequences]) == list(u_small.seq_ids)
    uh_toks = []
    for s_id in range(3):
        uh = ClosedLoopCorpus.from_npz(suite / "natural_uniform" / f"holdout_H_uniform_set{s_id}.npz")
        uh_toks.extend(uh.get_tokens(i) for i in range(uh.n_sequences))
    uh_idx = build_kmer_inverted_index(uh_toks, k=5)
    for i in range(u_big.n_sequences):
        assert max_shared_kmers_against_index(u_big.get_tokens(i), uh_idx, k=5) < 5

    # Verify natural_m1024 covers 8/8 (100%) clusters including the 2 carved clusters, emits train_m1024_16m_clean.npz, and keeps TV/JSD tiny!
    assert (suite / "natural_m1024" / "train_m1024_16m_clean.npz").is_file()
    assert man["natural_m1024"]["holdout_covered_clusters"] == 8
    assert man["natural_m1024"]["holdout_cluster_coverage_ratio"] == pytest.approx(1.0)
    assert man["natural_m1024"]["n_carved_clusters"] == 2
    assert man["natural_m1024"]["train_vs_holdout_tv"] < 0.10
    assert man["natural_m1024"]["train_vs_holdout_jsd_bits"] < 0.05
    for s_id in range(3):
        mh = ClosedLoopCorpus.from_npz(suite / "natural_m1024" / f"holdout_H_m1024_set{s_id}.npz")
        assert np.unique(mh.cluster_ids).size == 8

    # Verify --only-m1024 fast rebuild updates natural_m1024 in place without touching natural_uniform
    u_mtime_before = (suite / "natural_uniform" / "train_uniform_D1200.npz").stat().st_mtime_ns
    ns_only = bp.parse_args(
        [
            "build-cpreq-invariance-suite",
            "--only-m1024",
            "--holdouts-dir", str(h_dir),
            "--extra-curated-npz", str(pool_dir / "mother_*.npz"),
            "--output-dir", str(out_dir),
            "--m1024-holdout-seqs", "16",
            "--seed", "42",
        ]
    )
    ns_only.func(ns_only)
    assert (suite / "natural_uniform" / "train_uniform_D1200.npz").stat().st_mtime_ns == u_mtime_before
    man2 = json.loads((suite / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert man2["natural_m1024"]["holdout_covered_clusters"] == 8
    assert "natural_uniform" in man2

    # Verify natural_pruned_ncap8 enforces max_cluster_size <= 8 and emits 3 holdout sets
    assert man["natural_pruned_ncap8"]["max_cluster_size"] <= 8
    for s_id in range(3):
        assert (suite / "natural_pruned_ncap8" / f"holdout_H_ncap8_set{s_id}.npz").is_file()

    # Sanity check _cluster_dist_jsd_tv exact zero on identical distributions
    jsd0, tv0 = _cluster_dist_jsd_tv({"a": 10, "b": 20}, {"a": 5, "b": 10})
    assert jsd0 == pytest.approx(0.0, abs=1e-12) and tv0 == pytest.approx(0.0, abs=1e-12)


def test_geometric_prefix_slicing_budget_and_cli_e2e(tmp_path: Path) -> None:
    """Verify deterministic geometric prefix slicing, auto-scaled budget parity at D, and --prefix-index CLI."""
    rng = np.random.Generator(np.random.PCG64(4242))
    seqs = [rng.integers(0, VOCAB_AA, size=int(rng.integers(60, 140)), dtype=np.uint8) for _ in range(40)]
    corpus = ClosedLoopCorpus.from_sequences(seqs)

    # 1) Determinism, strict monotonicity, exact prefix nesting, and exact u_K == D
    subs: list[ClosedLoopCorpus] = []
    metas: list[dict[str, object]] = []
    for k in range(1, 11):
        sub_k, meta_k = slice_geometric_prefix_corpus(
            corpus, k, num_prefixes=10, min_tokens=200, shuffle_seed=20261213
        )
        sub_k2, meta_k2 = slice_geometric_prefix_corpus(
            corpus, k, num_prefixes=10, min_tokens=200, shuffle_seed=20261213
        )
        assert list(sub_k.seq_ids) == list(sub_k2.seq_ids)
        assert meta_k == meta_k2
        subs.append(sub_k)
        metas.append(meta_k)

    for i in range(9):
        assert subs[i].n_sequences < subs[i + 1].n_sequences
        assert subs[i].total_tokens < subs[i + 1].total_tokens
        assert list(subs[i + 1].seq_ids[: subs[i].n_sequences]) == list(subs[i].seq_ids)
    assert subs[-1].n_sequences == corpus.n_sequences
    assert subs[-1].total_tokens == corpus.total_tokens
    assert metas[-1]["actual_tokens"] == corpus.total_tokens
    assert metas[-1]["full_D_tokens"] == corpus.total_tokens

    with pytest.raises(ValueError, match="prefix_index"):
        slice_geometric_prefix_corpus(corpus, 0, num_prefixes=10)
    with pytest.raises(ValueError, match="prefix_index"):
        slice_geometric_prefix_corpus(corpus, 11, num_prefixes=10)

    # 2) Budget auto-scaling: exact parity at u_K = 16M & 2M; step floor & mild LR scaling at small u_k
    b_16m = resolve_prefix_node_budget(16_384_000, base_tokens_per_step=65_536, base_epochs=150, min_total_steps=2400)
    assert b_16m["target_tokens_per_step"] == 65_536
    assert b_16m["lr_scale_factor"] == pytest.approx(1.0)
    assert b_16m["lr_mult"] == pytest.approx(1.0)
    assert b_16m["total_epochs"] == 150

    b_2m = resolve_prefix_node_budget(2_000_000, base_tokens_per_step=65_536, base_epochs=150, min_total_steps=2400)
    assert b_2m["target_tokens_per_step"] == 65_536
    assert b_2m["lr_scale_factor"] == pytest.approx(1.0)
    assert b_2m["total_epochs"] == 150

    b_mid = resolve_prefix_node_budget(524_288, base_tokens_per_step=65_536, base_epochs=150, min_total_steps=2400)
    assert b_mid["target_tokens_per_step"] == 32_768
    assert b_mid["lr_scale_factor"] == pytest.approx(math.sqrt(0.5), rel=1e-6)
    assert b_mid["total_epochs"] == 150

    b_tiny = resolve_prefix_node_budget(4096, base_tokens_per_step=65_536, base_epochs=150, min_total_steps=2400)
    assert b_tiny["target_tokens_per_step"] == 2048
    assert b_tiny["lr_scale_factor"] == pytest.approx(0.35)
    assert b_tiny["total_epochs"] == 1200
    assert b_tiny["est_total_steps"] >= 2400

    assert scale_prefix_ladder_checkpoint_epochs(150) == PREFIX_LADDER_CHECKPOINT_EPOCHS
    ck300 = scale_prefix_ladder_checkpoint_epochs(300)
    assert ck300[0] == 0.0 and ck300[-1] == 300.0 and len(ck300) == len(PREFIX_LADDER_CHECKPOINT_EPOCHS)

    # 3) End-to-end CLI invocation with --prefix-index + --auto-scale-prefix-budget
    def _save_corpus(c: ClosedLoopCorpus, path: Path) -> None:
        np.savez(
            path,
            tokens_flat=c.tokens_flat,
            offsets=c.offsets,
            lengths=c.lengths,
            cluster_ids=c.cluster_ids,
            fold_ids=c.fold_ids,
            seq_ids=c.seq_ids,
        )

    tr_npz = tmp_path / "train.npz"
    h_npz = tmp_path / "holdout_H.npz"
    f_npz = tmp_path / "holdout_F.npz"
    _save_corpus(corpus, tr_npz)
    _save_corpus(ClosedLoopCorpus.from_sequences([rng.integers(0, VOCAB_AA, size=60, dtype=np.uint8) for _ in range(6)]), h_npz)
    _save_corpus(ClosedLoopCorpus.from_sequences([rng.integers(0, VOCAB_AA, size=60, dtype=np.uint8) for _ in range(6)]), f_npz)

    out_json = tmp_path / "mlm15_L1_k2.json"
    rc = align_cli_main(
        [
            "--train-npz", str(tr_npz),
            "--homolog-npz", str(h_npz),
            "--unseen-fold-npz", str(f_npz),
            "--dataset-tag", "toy_prefix_ds",
            "--objective", "mlm_15",
            "--n-layers", "1",
            "--precision", "fp32",
            "--target-tokens-per-step", "4096",
            "--micro-batch-seqs", "8",
            "--eval-batch-size", "8",
            "--total-epochs", "2",
            "--prefix-index", "2",
            "--num-prefixes", "4",
            "--prefix-min-tokens", "250",
            "--min-total-steps", "4",
            "--auto-scale-prefix-budget",
            "--skip-probes",
            "--output-json", str(out_json),
        ]
    )
    assert rc == 0 and out_json.is_file()
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    pl = doc["prefix_ladder"]
    assert pl["prefix_index"] == 2
    assert pl["num_prefixes"] == 4
    assert pl["auto_scale_prefix_budget"] is True
    assert pl["actual_tokens"] == doc["D"]
    assert pl["full_D_tokens"] == corpus.total_tokens
    assert doc["D"] < corpus.total_tokens
    assert doc["target_tokens_per_step"] == 2048
    assert doc["total_epochs"] >= 2


def test_parallel_block_ladder_lower_envelope_and_analyzer_e2e(tmp_path: Path) -> None:
    """Verify lower-envelope L_opt(u_k) switching, algebraic closure, and analyze_parallel_block_ladder E2E."""
    # 1) Direct unit check of compute_lower_envelope_nodes & algebraic closure
    u_grid = [1000, 4000, 16000, 64000]
    # L=6 wins on first two prefixes; L=13 wins on last two prefixes
    l6_nodes = [
        {"prefix_index": i + 1, "u_tokens": u, "L_H_cal": lh, "L_H_cal_per_set": [lh - 0.02, lh, lh + 0.02], "L_F_cal_at_best": lf, "L_F_cal_per_set_at_best": [lf, lf, lf]}
        for i, (u, lh, lf) in enumerate(zip(u_grid, [3.8, 3.2, 2.9, 2.8], [4.0, 3.7, 3.6, 3.5]))
    ]
    l13_nodes = [
        {"prefix_index": i + 1, "u_tokens": u, "L_H_cal": lh, "L_H_cal_per_set": [lh - 0.01, lh, lh + 0.01], "L_F_cal_at_best": lf, "L_F_cal_per_set_at_best": [lf, lf, lf]}
        for i, (u, lh, lf) in enumerate(zip(u_grid, [4.1, 3.4, 2.6, 2.3], [4.1, 3.8, 3.5, 3.4]))
    ]
    env_nodes, env_int = compute_lower_envelope_nodes({6: l6_nodes, 13: l13_nodes})
    assert env_int["winning_n_layers_by_prefix"] == [6, 6, 13, 13]
    assert [n["L_H_cal"] for n in env_nodes] == pytest.approx([3.8, 3.2, 2.6, 2.3])
    assert env_int["closure_error_bits"] < 1e-10
    assert env_int["K_preq_se_3set"] >= 0.0

    # Manual exact check of trapezoidal integral on envelope curve [H_0, 3.8, 3.2, 2.6, 2.3] at u=[0, 1000, 4000, 16000, 64000]
    y_exc = [H_0 - 2.3, 3.8 - 2.3, 3.2 - 2.3, 2.6 - 2.3, 0.0]
    u_all = [0.0, 1000.0, 4000.0, 16000.0, 64000.0]
    k_manual = sum(0.5 * (u_all[i + 1] - u_all[i]) * (y_exc[i] + y_exc[i + 1]) for i in range(4))
    assert env_int["K_preq_scalar_mean_curve"] == pytest.approx(k_manual, rel=1e-9)

    # 2) End-to-end analyze_parallel_block_ladder on 2 datasets (nat_m64_16m via extra_grids_dir + nat_uniform_d16p0m via grids_dir)
    ladder_dir = tmp_path / "block_ladder"
    demand_dir = tmp_path / "demand"
    grids_dir = tmp_path / "grids"
    extra_grids_dir = tmp_path / "alignment_dynamics"
    out_dir = tmp_path / "out"
    for d in (ladder_dir, demand_dir, grids_dir, extra_grids_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    ps_grid = [15e3, 110e3, 360e3, 860e3, 1.67e6, 2.89e6, 6.83e6, 13.3e6, 29.3e6, 54.6e6]
    ls_grid = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16]
    u_10 = [int(round(4096 * (16_000_000 / 4096) ** (i / 9.0))) for i in range(10)]
    u_10[-1] = 16_000_000

    for ds_id, grid_dir_use, grid_gname, p_star_true, k7_val, curve_scale in (
        ("nat_m64_16m", extra_grids_dir, "m64_mlm15", 10.0e6, 5.2e6, 0.70),
        ("nat_uniform_d16p0m", grids_dir, "nat_uniform_d16p0m_mlm15", 12.0e6, 15.0e6, 1.00),
    ):
        # 150ep grid receipts (MLM)
        grid_best_by_l: dict[int, float] = {}
        for l_v, p_v in zip(ls_grid, ps_grid):
            dh = 1.65 - 0.22 * max(0.0, math.log(p_star_true) - math.log(p_v))
            lh_best = H_0 - dh
            grid_best_by_l[l_v] = lh_best
            g_doc = {
                "experiment": "supply_demand_alignment_dynamics",
                "group_name": grid_gname,
                "objective": "mlm_15",
                "n_layers": l_v,
                "P": int(p_v),
                "D": 16_000_000,
                "weight_decay": 0.0,
                "struct_mode": "none",
                "total_epochs": 150,
                "checkpoints": [
                    {"epoch": 0.0, "L_H": H_0, "L_H_cal": H_0, "delta_h_reuse_cal": 0.0, "delta_cal_H": 0.0, "delta_cal": 0.0},
                    {"epoch": 150.0, "L_H": lh_best + 0.02, "L_H_cal": lh_best, "delta_h_reuse_cal": dh, "delta_cal_H": 0.02, "delta_cal": 0.02},
                ],
            }
            (grid_dir_use / f"{grid_gname}_L{l_v}.json").write_text(json.dumps(g_doc), encoding="utf-8")

        # 7-pass demand receipt
        l_d7 = 2.65
        lh_0 = l_d7 + (2.0 * k7_val / 16_000_000.0)
        d_doc = {
            "estimator": "disjoint_mask_7pass",
            "objective": "mlm_15",
            "target_mode": "seq",
            "struct_mode": "none",
            "n_layers": 16,
            "D_tokens": 16_000_000,
            "L_D": l_d7,
            "L_D_cal": l_d7,
            "L_D_cal_per_set": [l_d7, l_d7, l_d7],
            "L_F_cal": 3.5,
            "L_F_cal_per_set": [3.5, 3.5, 3.5],
            "K_reuse": k7_val,
            "K_reuse_se_3set": 0.0,
            "K_reuse_stream_chunks": k7_val * 0.96,
            "chunks": [
                {
                    "chunk_tokens": 16_000_000,
                    "L_H_cal_bits_per_res": lh_0,
                    "L_H_cal_bits_per_res_per_set": [lh_0, lh_0, lh_0],
                    "L_F_cal_bits_per_res": 4.0,
                    "L_F_cal_bits_per_res_per_set": [4.0, 4.0, 4.0],
                }
            ],
        }
        dem_name = "nat_m64_16m_seq_L16.json" if ds_id == "nat_m64_16m" else f"{ds_id}_L16.json"
        (demand_dir / dem_name).write_text(json.dumps(d_doc), encoding="utf-8")

        # Parallel block_ladder receipts across MLM L6, L8, L10, L13 + wd=0.01 + AR L8/L13
        ds_l_dir = ladder_dir / ds_id
        ds_l_dir.mkdir(parents=True, exist_ok=True)
        series_specs = [
            ("mlm_15", 6, 0.0, "mlm15_L6", 0.06),
            ("mlm_15", 8, 0.0, "mlm15_L8", 0.02),
            ("mlm_15", 10, 0.0, "mlm15_L10", 0.01),
            ("mlm_15", 13, 0.0, "mlm15_L13", 0.00),
            ("mlm_15", 13, 0.01, "mlm15_L13_wd0p01", 0.015),
            ("ar", 8, 0.0, "ar_L8", 0.05),
            ("ar", 13, 0.0, "ar_L13", 0.03),
        ]
        for obj, lv, wd, stag, offset in series_specs:
            end_target = grid_best_by_l.get(lv, 2.70) + (0.005 if obj == "mlm_15" and wd == 0.0 else offset)
            for k_idx, u_k in enumerate(u_10, start=1):
                frac = float(k_idx - 1) / 9.0
                # Small L generalizes better on early k=1..3, largest L=13 wins at late k=8..10 (preserving exact +0.005 L13 endpoint gap)
                small_bonus = (
                    -0.50 * (1.0 - frac)
                    if lv == 6
                    else (0.10 * (1.0 - frac) if lv == 13 else (0.02 * frac if lv == 10 else 0.0))
                )
                lh_k = end_target + curve_scale * (1.2 * ((1.0 - frac) ** 1.6)) + small_bonus
                lf_k = min(H_0, lh_k + 0.45)
                node_doc = {
                    "experiment": "supply_demand_alignment_dynamics",
                    "group_name": ds_id,
                    "objective": obj,
                    "n_layers": lv,
                    "P": int(ps_grid[ls_grid.index(lv)]),
                    "D": u_k,
                    "weight_decay": wd,
                    "total_epochs": 150,
                    "prefix_ladder": {
                        "prefix_index": k_idx,
                        "num_prefixes": 10,
                        "target_tokens": u_k,
                        "actual_tokens": u_k,
                        "n_sequences": max(1, u_k // 200),
                        "full_D_tokens": 16_000_000,
                        "shuffle_seed": 20261213,
                    },
                    "checkpoints": [
                        {
                            "epoch": 0.0,
                            "L_H": H_0,
                            "L_H_cal": H_0,
                            "L_H_cal_per_set": [H_0, H_0, H_0],
                            "L_F_cal": H_0,
                            "L_F_cal_per_set": [H_0, H_0, H_0],
                            "delta_cal_H": 0.0,
                            "delta_cal": 0.0,
                        },
                        {
                            "epoch": 150.0,
                            "L_H": lh_k + 0.01,
                            "L_H_cal": lh_k,
                            "L_H_cal_per_set": [lh_k - 0.01, lh_k, lh_k + 0.01],
                            "L_F_cal": lf_k,
                            "L_F_cal_per_set": [lf_k, lf_k, lf_k],
                            "delta_cal_H": 0.01,
                            "delta_cal": 0.01,
                        },
                    ],
                }
                (ds_l_dir / f"{stag}_k{k_idx}.json").write_text(json.dumps(node_doc), encoding="utf-8")

    res = analyze_parallel_block_ladder(
        ladder_dir=ladder_dir,
        demand_dir=demand_dir,
        grids_dir=grids_dir,
        extra_grids_dir=extra_grids_dir,
        output_dir=out_dir,
    )
    assert res["datasets_order"] == ["nat_m64_16m", "nat_uniform_d16p0m"]
    for ds_id in ("nat_m64_16m", "nat_uniform_d16p0m"):
        ent = res["datasets"][ds_id]
        assert ent["P_star_hinge_mlm15"] is not None
        assert abs(ent["endpoint_parity_vs_150ep_grid"]["L13"]["endpoint_gap_bits_per_res"] - 0.005) < 1e-6
        defs = ent["definitions_mlm15"]
        assert defs["K_preq_block_L13"] > 0.0
        assert defs["K_preq_block_knee_matched"] > 0.0
        assert defs["K_preq_block_lower_envelope"] > 0.0
        assert defs["K_preq_block_L13_wd0p01"] > 0.0
        assert ent["definitions_ar"]["K_preq_ar_block_lower_envelope"] > 0.0
        # Verify lower envelope actually selects smaller L early and larger L late
        winners = ent["lower_envelope_mlm15"]["integral"]["winning_n_layers_by_prefix"]
        assert winners[0] == 6 and winners[-1] == 13

    assert res["gap_attribution"]["reference_7pass_trapz_max_over_min"] is not None
    assert (out_dir / "block_ladder_investigation_summary.json").is_file()
    assert (out_dir / "block_ladder_investigation_summary.json.sha256").is_file()
    assert (out_dir / "block_ladder_investigation_summary.csv").is_file()
    fig_names = {Path(p).name for p in res["figures_written"]}
    assert {
        "block-ladder-trajectories-5datasets.png",
        "block-ladder-cpreq-comparison.png",
    }.issubset(fig_names)
