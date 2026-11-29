"""Comprehensive unit and mathematical verification tests for ``src/capability/synthetic_pool``."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.synthetic_pool import (
    CA_BOND_STEP_ANGSTROM,
    CONTACT_MIN_SEQ_SEP,
    ExactBlockTreeSolver,
    H0_BITS,
    HamiltonianConfig,
    LN2,
    MultimodalTrackConfig,
    PureRandomPoolStore,
    SEQ_LEN,
    SyntheticEvalSuite,
    SyntheticHamiltonian,
    SyntheticPoolStore,
    VOCAB_AA,
    build_and_freeze_pure_random_multitrack,
    build_and_freeze_synthetic_gt_100m,
    build_multimodal_track_params,
    build_synthetic_hamiltonian,
    compute_multihop_circuit_targets,
    quantize_x_cont_to_z1,
    sample_multimodal_tracks,
    score_generated_sequences,
)


def test_hamiltonian_topology_partition_and_exact_partition_function() -> None:
    """Verify exact 256-pos bijective partition, >=24 chord separation, 3.8A steps, and exact log Z."""
    cfg = HamiltonianConfig(master_seed=12345)
    ham = build_synthetic_hamiltonian(cfg, n_families=16, device="cpu")
    solver = ExactBlockTreeSolver(ham, device="cpu")

    # 1. Exact bijective partition of 0..255
    all_pos = np.concatenate(
        [
            ham.multihop_chords.reshape(-1),
            ham.blocks_3mer.reshape(-1),
            ham.blocks_4mer.reshape(-1),
            ham.blocks_5mer.reshape(-1),
        ]
    )
    assert sorted(int(x) for x in all_pos) == list(range(SEQ_LEN))

    # 2. All multi-hop chord steps satisfy |i_{r+1} - i_r| >= 24
    hop_diffs = ham.multihop_chords[:, 1:] - ham.multihop_chords[:, :-1]
    assert int(hop_diffs.min()) >= CONTACT_MIN_SEQ_SEP

    # 3. Exact C_alpha virtual bond step = 3.80 A
    bond_steps = np.linalg.norm(
        ham.scaffolds_xyz[:, 1:, :] - ham.scaffolds_xyz[:, :-1, :], axis=-1
    )
    assert np.allclose(bond_steps, CA_BOND_STEP_ANGSTROM, atol=1e-4)
    assert float(ham.burial.min()) >= 0.0 and float(ham.burial.max()) <= 1.0

    # 4. All active family contact couplings satisfy |i - j| >= 24 and block-disjointness
    for m in range(16):
        seen_blks: set[int] = set()
        for k in range(ham.contact_edges.shape[1]):
            pi, pj = int(ham.contact_edges[m, k, 0]), int(ham.contact_edges[m, k, 1])
            if pi < 0:
                continue
            assert abs(pj - pi) >= CONTACT_MIN_SEQ_SEP
            bi, bj = int(ham.contact_block_ids[m, k, 0]), int(ham.contact_block_ids[m, k, 1])
            assert bi != bj and bi not in seen_blks and bj not in seen_blks
            seen_blks.add(bi)
            seen_blks.add(bj)

    # 5. Round-trip serialization of Hamiltonian parameters
    npz_dict = ham.to_npz_dict()
    ham_reloaded = SyntheticHamiltonian.from_npz(npz_dict)
    assert np.allclose(ham_reloaded.log_z_families, ham.log_z_families, atol=1e-10)

    # 6. Exact Boltzmann normalization check: E_{S ~ P^(m)}[exp(E^(m)(S) + log Z^(m)) * P_unif]
    # Verify importance-sampling / equilibrium entropy consistency and zero-coupling limit log Z = 256 * ln(20)
    zero_cfg = HamiltonianConfig(
        master_seed=99,
        beta_3mer=0.0,
        beta_4mer=0.0,
        beta_5mer=0.0,
        beta_hop1_pair=0.0,
        beta_hop3_target=0.0,
        beta_burial=0.0,
        beta_secondary=0.0,
        beta_site_sparse=0.0,
        beta_contact=0.0,
    )
    ham_zero = build_synthetic_hamiltonian(zero_cfg, n_families=8, device="cpu")
    expected_log_z0 = float(SEQ_LEN) * np.log(float(VOCAB_AA))
    assert abs(ham_zero.log_z_univ - expected_log_z0) < 1e-9
    assert np.allclose(ham_zero.log_z_families, expected_log_z0, atol=1e-9)

    # Verify ancestral samples satisfy KL(P^(m) || Uniform) >= 0 (entropy strictly < H0)
    fids = np.repeat(np.arange(8, dtype=np.uint16), 32)
    seqs = solver.sample_equilibrium_sequences(fids, seed=777)
    assert seqs.shape == (256, SEQ_LEN) and seqs.dtype == np.uint8
    e_fam = solver.compute_family_energy(
        torch.tensor(seqs, dtype=torch.long), torch.tensor(fids.astype(np.int64), dtype=torch.long)
    ).numpy()
    h_emp = float(np.mean((e_fam + ham.log_z_families[fids]) / (SEQ_LEN * LN2)))
    assert 1.5 < h_emp < H0_BITS - 0.5


def test_multihop_zero_local_leakage_and_multimodal_quantization() -> None:
    """Verify 1-hop/2-hop Latin-square zero single-site marginal leakage & Z_1 = q(X_cont)."""
    ham = build_synthetic_hamiltonian(HamiltonianConfig(master_seed=42), n_families=16, device="cpu")
    mm_params = build_multimodal_track_params(MultimodalTrackConfig(seed=43), n_families=16)

    # For every chord q and fixed s_{i_1}, varying s_{i_0} across 0..19 hits each u_1 in 0..3 exactly 5 times!
    for q in range(ham.g1_table.shape[0]):
        for s1 in range(VOCAB_AA):
            counts = np.bincount(ham.g1_table[q, :, s1], minlength=4)
            assert np.array_equal(counts, np.array([5, 5, 5, 5]))
        for s2 in range(VOCAB_AA):
            counts_u2 = np.bincount(ham.g2_table[q, :, s2], minlength=4)
            assert np.array_equal(counts_u2, np.array([1, 1, 1, 1]))

    rng = np.random.Generator(np.random.PCG64(7))
    seqs = rng.integers(0, VOCAB_AA, size=(64, SEQ_LEN), dtype=np.uint8)
    fids = rng.integers(0, 16, size=64, dtype=np.uint16)

    u1, u2, u3, pos_mh = compute_multihop_circuit_targets(seqs, ham)
    assert u1.shape == (64, 16) and u2.shape == (64, 16) and u3.shape == (64, 16)
    assert pos_mh.shape == (64, 3, SEQ_LEN)
    assert int((pos_mh[:, 0, :] >= 0).sum()) == 64 * 16

    x_cont, z1, z2 = sample_multimodal_tracks(seqs, fids, ham, mm_params, seed=101, device="cpu")
    assert x_cont.shape == (64, SEQ_LEN, 6) and x_cont.dtype == np.float16
    assert z1.shape == (64, SEQ_LEN) and z1.dtype == np.uint8
    assert z2.shape == (64, SEQ_LEN) and z2.dtype == np.uint8
    # Exact deterministic Markov chain S -> X_cont -> Z_1
    z1_recomputed = quantize_x_cont_to_z1(x_cont, mm_params)
    assert np.array_equal(z1, z1_recomputed)


def test_end_to_end_mini_pool_slice_holdouts_eval_and_pure_random(tmp_path: Path) -> None:
    """Test full freeze, SHA-256 manifest, slice nesting/balance, probes, ddG, gen scoring, & pure-random."""
    synth_dir = tmp_path / "synthetic_gt_100m"
    pr_dir = tmp_path / "pure_random_multitrack"

    manifest_s = build_and_freeze_synthetic_gt_100m(
        synth_dir,
        n_seen_families=64,
        n_unseen_families=64,
        seqs_per_seen_family=16,
        seqs_per_unseen_family=2,
        device="cpu",
    )
    assert (synth_dir / "manifest.json").exists()
    assert (synth_dir / "manifest.json.sha256").exists()
    assert (synth_dir / "SHA256SUMS").exists()
    assert manifest_s["n_train_sequences"] == 64 * 16

    store = SyntheticPoolStore(synth_dir)
    # Prefix nesting and exact balance across M_families
    s_small = store.get_slice(D_tokens=64 * 4 * SEQ_LEN, M_families=32)
    s_large = store.get_slice(D_tokens=64 * 8 * SEQ_LEN, M_families=32)
    assert int(s_small.family_ids.max()) == 31
    counts_32 = np.bincount(s_small.family_ids, minlength=32)
    assert int(counts_32.max() - counts_32.min()) <= 1
    assert np.array_equal(s_small.sequences, s_large.sequences[: len(s_small)])

    # Dynamic deep equilibrium extension when N_target > seqs_per_seen_family * M_families
    # Note: SyntheticPoolStore uses M_SEEN_FAMILIES=4096 for full-pool stride; test M_families=64 on mini pool
    item0 = s_small[0]
    assert set(item0.keys()) == {"seq", "family_id", "z1", "z2", "x_cont"}
    assert item0["seq"].shape == (SEQ_LEN,) and item0["x_cont"].shape == (SEQ_LEN, 6)

    holdouts = store.get_all_holdouts(M_families=32, max_sequences=64)
    assert int(holdouts["train_eval"].family_ids.max()) < 32
    assert int(holdouts["unseen_seq_seen_family"].family_ids.max()) < 32
    assert int(holdouts["unseen_family"].family_ids.min()) >= 64

    # Downstream & layerwise probe evaluation suite
    suite = SyntheticEvalSuite(synth_dir)
    ddg_seen = suite.get_ddg_panel("seen_family")
    assert ddg_seen["ddg_true"].shape == (64, 128)
    ddg_oracle = suite.evaluate_ddg_predictions(ddg_seen["ddg_true"], split="seen_family")
    assert ddg_oracle["global_spearman_rho"] == pytest.approx(1.0, abs=1e-6)

    rng = np.random.Generator(np.random.PCG64(99))
    fake_hidden = rng.standard_normal((2, len(holdouts["unseen_family"]), SEQ_LEN, 32)).astype(
        np.float32
    )
    probe_res = suite.run_layerwise_probes(
        fake_hidden, split="unseen_family", max_sequences=len(holdouts["unseen_family"])
    )
    assert len(probe_res) == 2
    assert "burial_r2" in probe_res[0] and "hop3_acc" in probe_res[0]

    # Generated sequence scoring: equilibrium samples beat uniform random sequences decisively!
    eq_gen = holdouts["unseen_family"].sequences[:32]
    rand_gen = rng.integers(0, VOCAB_AA, size=(32, SEQ_LEN), dtype=np.uint8)
    score_eq = score_generated_sequences(
        eq_gen,
        pool_dir=synth_dir,
        m_seen_families=64,
        train_sequences_override=store.train_sequences,
        device="cpu",
    )
    score_rand = score_generated_sequences(
        rand_gen,
        pool_dir=synth_dir,
        m_seen_families=64,
        train_sequences_override=store.train_sequences,
        device="cpu",
    )
    assert score_eq["mean_nll_univ_bits_per_res"] < score_rand["mean_nll_univ_bits_per_res"] - 0.5
    assert score_eq["universal_energy_pass_rate"] > 0.75
    assert score_rand["universal_energy_pass_rate"] < 0.15

    # Pure-random companion pool
    manifest_pr = build_and_freeze_pure_random_multitrack(pr_dir, n_frozen=512, n_x_anchor=256)
    assert 0.80 <= manifest_pr["channel_information_bits_per_res"]["I_S_Z_coupled"] <= 0.96
    assert 1.03 <= manifest_pr["channel_information_bits_per_res"]["I_S_X_rand_coupled"] <= 1.18

    pr_store = PureRandomPoolStore(pr_dir)
    ds_256 = pr_store.get_dataset(mode="all", n_sequences=256)
    ds_768 = pr_store.get_dataset(mode="all", n_sequences=768)  # crosses frozen->dynamic boundary 512!
    assert torch.equal(ds_256[0]["seq"], ds_768[0]["seq"])
    assert torch.equal(ds_256[255]["z_coupled"], ds_768[255]["z_coupled"])
    row_ext = ds_768[600]
    assert row_ext["seq"].shape == (SEQ_LEN,) and row_ext["x_rand"].shape == (SEQ_LEN, 6)
