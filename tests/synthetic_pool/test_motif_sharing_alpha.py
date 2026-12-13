"""Unit tests for motif-sharing alpha in {0.5, 0.7, 1.0} and synthetic pool generation."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.closed_loop.generate_synthetic_pools import generate_pools
from src.infosd.synthetic_pool import (
    ExactBlockTreeSolver,
    HamiltonianConfig,
    SEQ_LEN,
    LN2,
    H0_BITS,
    build_synthetic_hamiltonian,
)
from src.infosd.synthetic_pool.hamiltonian import N_LOCAL_BLOCKS


def test_motif_sharing_alpha_scaling_and_invariance() -> None:
    """Verify U(M) = 48 * floor(M^alpha), exact BlockTree log_Z, and invariant ground-truth entropies."""
    m_train = 32
    m_unseen = 16
    results: dict[float, tuple[float, float, dict[int, int]]] = {}

    for alpha in (1.0, 0.7, 0.5):
        cfg = HamiltonianConfig(master_seed=20261129, motif_sharing_alpha=alpha)
        ham = build_synthetic_hamiltonian(
            cfg, n_families=m_train + m_unseen, n_seen_families=m_train, device="cpu"
        )
        u_counts = ham.compute_distinct_motif_counts(m_tiers=(16, 32))
        assert u_counts[16] == N_LOCAL_BLOCKS * int(16 ** alpha)
        assert u_counts[32] == N_LOCAL_BLOCKS * int(32 ** alpha)

        solver = ExactBlockTreeSolver(ham, device="cpu")
        uh_fids = np.repeat(np.arange(m_train, dtype=np.uint16), 4)
        uh_seqs = solver.sample_equilibrium_sequences(uh_fids, seed=1001)
        e_uh = solver.compute_family_energy(
            torch.tensor(uh_seqs, dtype=torch.long),
            torch.tensor(uh_fids.astype(np.int64), dtype=torch.long),
        ).numpy()
        l_h = float(np.mean((e_uh + ham.log_z_families[uh_fids]) / (SEQ_LEN * LN2)))

        uf_fids = np.repeat(np.arange(m_train, m_train + m_unseen, dtype=np.uint16), 4)
        uf_seqs = solver.sample_equilibrium_sequences(uf_fids, seed=2001)
        e_univ_uf = solver.compute_universal_energy(torch.tensor(uf_seqs, dtype=torch.long)).numpy()
        l_f = float(np.mean((e_univ_uf + ham.log_z_univ) / (SEQ_LEN * LN2)))

        results[alpha] = (H0_BITS - l_f, H0_BITS - l_h, u_counts)

    # Unseen-fold global gain is identical across alpha; reuse gain invariant within small-M MC SE
    dh_g_1, dh_r_1, _ = results[1.0]
    for alpha in (0.7, 0.5):
        dh_g_a, dh_r_a, _ = results[alpha]
        assert dh_g_a == pytest.approx(dh_g_1, abs=1e-6)
        assert abs(dh_r_a - dh_r_1) < 0.08


def test_generate_synthetic_pools_cli(tmp_path: Path) -> None:
    """Smoke-test generate_synthetic_pools CLI on mini pools across alpha in {0.5, 0.7, 1.0}."""
    summary = generate_pools(
        tmp_path,
        alphas=[0.5, 0.7, 1.0],
        n_seen_families=64,
        n_unseen_families=64,
        seqs_per_seen_family=4,
        seqs_per_unseen_family=2,
        device="cpu",
    )
    assert (tmp_path / "synthetic_pools_summary.json").is_file()
    from src.infosd.synthetic_pool import SyntheticPoolStore

    for tag in ("alpha_0p5", "alpha_0p7", "alpha_1"):
        assert tag in summary["pools"]
        pinfo = summary["pools"][tag]
        assert "delta_h_global_star" in pinfo["ground_truth_entropies"]
        assert "delta_h_reuse_star" in pinfo["ground_truth_entropies"]
        assert "64" in pinfo["distinct_motif_table_counts"]
        store = SyntheticPoolStore(pinfo["pool_dir"])
        uh_sets = store.get_holdout_sets("unseen_homolog", M_families=64)
        uf_sets = store.get_holdout_sets("unseen_fold", M_families=64)
        assert len(uh_sets) == 3 and len(uf_sets) == 3
        # Check mutual non-overlap across the 3 holdout sets
        uh_hashes = [{s.tobytes() for s in v.sequences} for v in uh_sets]
        assert len(uh_hashes[0] & uh_hashes[1]) == 0
        assert len(uh_hashes[1] & uh_hashes[2]) == 0
        assert len(uh_hashes[0] & uh_hashes[2]) == 0
