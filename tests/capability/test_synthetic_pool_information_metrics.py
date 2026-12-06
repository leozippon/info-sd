"""Unit tests for exact multimodal mutual information and conditional entropy ground-truth."""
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
    ExactBlockTreeSolver,
    HamiltonianConfig,
    MultimodalTrackConfig,
    build_multimodal_track_params,
    build_synthetic_hamiltonian,
    compute_exact_multimodal_information_metrics,
    compute_ground_truth_entropy_decomposition,
    sample_multimodal_tracks,
)
from src.capability.synthetic_pool.multimodal_tracks import _FastBlockTreeLogZSolver


def test_fast_block_tree_log_z_matches_reference_float64() -> None:
    """Verify BLAS-contracted `_FastBlockTreeLogZSolver` matches `ExactBlockTreeSolver` to ~1e-12 nats."""
    ham = build_synthetic_hamiltonian(HamiltonianConfig(master_seed=31415), n_families=16, device="cpu")
    solver = ExactBlockTreeSolver(ham, device="cpu")
    fast_solver = _FastBlockTreeLogZSolver(solver, f_lo=0, f_hi=16)

    rng = np.random.default_rng(7)
    pert = torch.tensor(rng.normal(scale=0.6, size=(4, 16, 256, 20)), dtype=torch.float64)
    h_base = torch.tensor(ham.site_fields[:16], dtype=torch.float64)[None, :, :, :]
    h_grid = h_base + pert

    fast_grid = fast_solver.compute_grid_log_z(h_grid, 0, 16)
    c_blk = torch.tensor(ham.contact_block_ids[:16], dtype=torch.long)[None].expand(4, 16, 20, 2).reshape(64, 20, 2)
    c_rel = torch.tensor(ham.contact_rel_pos[:16], dtype=torch.long)[None].expand(4, 16, 20, 2).reshape(64, 20, 2)
    c_coup = torch.tensor(ham.contact_couplings[:16], dtype=torch.float64)[None].expand(4, 16, 20, 20, 20).reshape(64, 20, 20, 20)
    ref_grid = solver.compute_log_z_from_fields(h_grid.reshape(64, 256, 20), c_blk, c_rel, c_coup).reshape(4, 16)

    assert float((fast_grid - ref_grid).abs().max().item()) < 1.0e-11

    rel_idx = torch.arange(16, dtype=torch.long)
    fast_idx = fast_solver.compute_indexed_log_z(h_grid[0], rel_idx)
    assert float((fast_idx - ref_grid[0]).abs().max().item()) < 1.0e-11


@pytest.mark.parametrize(
    ("beta_sparse", "beta_contact", "seed_offset"),
    [
        (2.15, 1.38, 0),   # Canonical strong family separation
        (0.25, 0.20, 100), # Weak family separation (partial posterior ambiguity P(F | S))
    ],
)
def test_multimodal_information_inequalities_and_shannon_identities(
    beta_sparse: float,
    beta_contact: float,
    seed_offset: int,
) -> None:
    """Verify H_mix(S) >= H(S|F), H(Z1) >= H(Z1|S) >= H(Z1|S,F), and quantization-gap invariance."""
    h_cfg = HamiltonianConfig(
        master_seed=202600 + seed_offset,
        beta_site_sparse=beta_sparse,
        beta_contact=beta_contact,
    )
    mm_cfg = MultimodalTrackConfig(seed=202700 + seed_offset)
    ham = build_synthetic_hamiltonian(h_cfg, n_families=16, device="cpu")
    mm_params = build_multimodal_track_params(mm_cfg, n_families=16)
    solver = ExactBlockTreeSolver(ham, device="cpu")

    # 8 seen families (0..7) and 8 unseen families (8..15), 8 equilibrium draws per unseen family (N=64)
    uh_fids = np.repeat(np.arange(0, 8, dtype=np.uint16), 4)
    uh_seqs = solver.sample_equilibrium_sequences(uh_fids, seed=11 + seed_offset)

    uf_fids = np.tile(np.arange(8, 16, dtype=np.uint16), 8)
    uf_seqs = solver.sample_equilibrium_sequences(uf_fids, seed=22 + seed_offset)
    uf_x, uf_z1, uf_z2 = sample_multimodal_tracks(
        uf_seqs,
        uf_fids,
        ham,
        mm_params,
        seed=33 + seed_offset,
        device="cpu",
    )

    ent = compute_ground_truth_entropy_decomposition(
        ham,
        uh_seqs,
        uh_fids,
        uf_seqs,
        uf_fids,
        n_seen_families=8,
        device="cpu",
    )
    assert ent["H_unseen_family_mixture_bits_per_res"] >= ent["H_res_unseen_families_bits_per_res"] - 1e-12
    assert ent["I_S_family_unseen_bits_per_res"] >= -1e-12

    # Pass an intentionally mismatched `h_unseen_fold_bits` to ensure Bug A can never recur
    metrics = compute_exact_multimodal_information_metrics(
        uf_seqs,
        uf_fids,
        uf_x,
        uf_z1,
        uf_z2,
        ham,
        mm_params,
        h_unseen_fold_bits=ent["H_unseen_fold_star_bits_per_res"],
        family_pool_range=(8, 16),
        include_standard_errors=True,
        device="cpu",
    )

    h_s_mix = metrics["H_S_mixture_bits_per_res"]
    h_s_fam = metrics["H_S_given_family_bits_per_res"]
    mi_s_fam = metrics["I_S_family_bits_per_res"]
    assert h_s_mix >= h_s_fam - 1e-12
    assert mi_s_fam == pytest.approx(h_s_mix - h_s_fam, abs=1e-12)

    # Conditioning reduces entropy: H_mix(Z1) >= H_mix(Z1 | S) >= H(Z1 | S, F)
    h_z1 = metrics["H_Z1_marginal_bits_per_res"]
    h_z1_s = metrics["H_Z1_given_S_bits_per_res"]
    h_z1_sf = metrics["H_Z1_given_S_family_bits_per_res"]
    # Allow tiny MC SE slack only if weak-beta sample size is finite, check strict non-violation
    se_slack = 2.0 * metrics["H_Z1_given_S_bits_per_res_se"] if beta_sparse < 1.0 else 1e-12
    assert h_z1 >= h_z1_s - 1e-12
    assert h_z1_s >= h_z1_sf - se_slack

    # Exact Shannon mutual information symmetry: H_mix(S) - H_mix(S | Z1) == H_mix(Z1) - H_mix(Z1 | S)
    mi_s_z1 = metrics["I_S_Z1_bits_per_res"]
    assert mi_s_z1 == pytest.approx(h_s_mix - metrics["H_S_given_Z1_bits_per_res"], abs=1e-12)
    assert mi_s_z1 == pytest.approx(h_z1 - h_z1_s, abs=1e-12)

    # Exact Z2 chain-rule symmetry: I_mix(S; Z2 | Z1) == H_mix(Z2 | Z1) - H_mix(Z2 | S, Z1)
    mi_s_z2_g_z1 = metrics["I_S_Z2_given_Z1_bits_per_res"]
    assert mi_s_z2_g_z1 == pytest.approx(
        metrics["H_Z2_given_Z1_bits_per_res"] - metrics["H_Z2_given_S_Z1_bits_per_res"],
        abs=1e-12,
    )

    # Exact quantization-gap invariance: I_mix(S; X_cont) - I_mix(S; Z1) == H_mix(S | Z1) - H_mix(S | X_cont)
    mi_s_x = metrics["I_S_X_cont_bits_per_res"]
    qgap = metrics["quantization_gap_X_minus_Z1_bits_per_res"]
    h_diff = metrics["H_S_given_Z1_bits_per_res"] - metrics["H_S_given_X_cont_bits_per_res"]
    assert qgap == pytest.approx(mi_s_x - mi_s_z1, abs=1e-12)
    assert qgap == pytest.approx(h_diff, abs=1e-12)
    assert qgap > 0.05
