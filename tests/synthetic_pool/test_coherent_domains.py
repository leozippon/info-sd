"""Check domain ownership, exact likelihoods and identifiable finite-sample demand."""

import math

import numpy as np
import pytest
import torch

from src.infosd.synthetic_pool.hamiltonian import (
    ExactBlockTreeSolver,
    H0_BITS,
    HamiltonianConfig,
    SyntheticHamiltonian,
    build_synthetic_hamiltonian,
    domain_assignments,
    unpack_family_contact_maps,
)
from src.infosd.synthetic_pool.true_demand import (
    compute_exact_block_tree_marginals,
    compute_synthetic_true_demand,
)


@pytest.mark.parametrize("alpha", [0.5, 0.7, 1.0])
def test_domain_recovery(alpha):
    cfg = HamiltonianConfig.coherent_domains(alpha)
    ham = build_synthetic_hamiltonian(cfg, n_families=4096)
    ranks, ids = domain_assignments(4096, alpha, cfg.master_seed)
    assert np.array_equal(ham.motif_table_ids, ids)
    assert len(np.unique(ids, axis=0)) == 4096
    counts = np.floor(ranks**alpha)
    opening = counts > np.floor((ranks - 1)**alpha)
    assert (ids >= 0).all() and (ids < counts).all()
    assert np.array_equal(ids[opening], counts[opening] - 1)
    ms = [2**k for k in range(4, 13)]
    for m in [1, 4, 8, *ms]:
        assert (np.sort(ranks[:m], axis=0) == np.arange(1, m + 1)[:, None]).all()
        assert all(len(np.unique(t)) == math.floor(m**alpha) for t in ids[:m].T)
    result = compute_synthetic_true_demand(ham, m_grid=ms, n_grid=[96, 128])
    for test in result["domain_identification"].values():
        assert test["min_margin_bits"] > 20 and test["min_posterior"] > 0.9999
        assert test["routing_fraction_upper_bound"] < 0.02
    assert set(result["power_law_fits"]) == {"n96", "n128"}
    for fit in result["power_law_fits"].values():
        assert fit["m_values"] == ms[:-1]
        assert fit["alpha_true_fit_loglog"] == pytest.approx(alpha, abs=0.05)
    rows = [row for depths in result["grid"].values() for row in depths.values()]
    assert min(r["global_saturation_lower_bound"] for r in rows) >= 0.95
    assert min(r["archetype_saturation_lower_bound"] for r in rows) >= 0.90
    assert np.ptp([r["K_global_true_bits"] for r in rows]) < 1e-8
    assert min(r["K_global_true_bits"] for r in rows) >= 0.95 * len(ham.domain_pairs) * math.log2(5)
    domain_bits = 64 * 5 * math.log2(4) + 5 * math.log2(10)
    assert all(r["K_cluster_true_bits"] >= 0.9 * domain_bits * r["distinct_motif_tables"] for r in rows)
    assert np.ptp([r["L_F_mlm15_star"] for r in rows]) < 1e-12
    assert all(1.5 < H0_BITS - r["L_H_mlm15_star"] < 1.9 for r in rows)
    assert all(r["K_reuse_true_bits"] == r["K_global_true_bits"] + r["K_cluster_true_bits"] for r in rows)


def test_domain_ownership_and_exact_solver():
    cfg = HamiltonianConfig.coherent_domains(0.5)
    original = build_synthetic_hamiltonian(cfg, n_families=40, n_seen_families=32)
    ham = SyntheticHamiltonian.from_npz(original.to_npz_dict())
    assert ham.config == cfg and ham.site_fields.dtype == np.float64
    maps = unpack_family_contact_maps(ham.contacts_packed)
    i, j = ham.contact_edges.transpose(2, 0, 1)
    assert (i // 64 == j // 64).all() and (j - i >= 16).all()
    assert maps[np.arange(len(i))[:, None], i, j].all()
    for d, col in enumerate(ham.motif_table_ids.T):
        sites, slots = slice(64 * d, 64 * (d + 1)), slice(5 * d, 5 * (d + 1))
        for arr in (ham.site_fields[:, sites], ham.scaffolds_xyz[:, sites], ham.burial[:, sites],
                    maps[:, sites], ham.contact_edges[:, slots], ham.contact_couplings[:, slots]):
            _, first, inv = np.unique(col, return_index=True, return_inverse=True)
            assert np.array_equal(arr[:len(col)], arr[first[inv]])
        assert not any(np.array_equal(x, y) for x in ham.site_fields[:32, sites] for y in ham.site_fields[32:, sites])
    solver = ExactBlockTreeSolver(ham)
    ids = np.arange(40)
    seqs = solver.sample_equilibrium_sequences(ids, seed=13)
    observed = solver.compute_exact_mlm15_7pass_bayes_entropy(seqs, ids)
    result = compute_synthetic_true_demand(ham, m_grid=[32], n_grid=[96])
    for key, exact in result["exact_mlm15_vs_ar_bayes"].items():
        assert observed[key] == pytest.approx(exact, abs=0.08)

    # Pin all positions except one contact and compare its 400 states to direct enumeration.
    a, b = ham.contact_edges[0, 0]
    seq = torch.tensor(seqs[0], dtype=torch.long)
    variants = seq.repeat(400, 1)
    variants[:, [int(a), int(b)]] = torch.cartesian_prod(torch.arange(20), torch.arange(20))
    logits = -solver.compute_family_energy(variants, torch.zeros(400, dtype=torch.long))
    h = torch.tensor(ham.site_fields[:1])
    pin = torch.arange(20) != seq[:, None]
    pin[[int(a), int(b)]] = False
    p, log_z = solver.compute_exact_marginals_from_fields(
        h.masked_fill(pin, 1e25), torch.tensor(ham.contact_block_ids[:1]), None,
        torch.tensor(ham.contact_couplings[:1]),
    )
    assert log_z.item() == pytest.approx(logits.logsumexp(0).item(), abs=1e-10)
    torch.testing.assert_close(p[0, a], logits.softmax(0).view(20, 20).sum(1), atol=1e-12, rtol=0)
    marg = compute_exact_block_tree_marginals(ham, m_tiers=[32])
    np.testing.assert_allclose(marg["p_edge"].sum(-1), marg["p_site"][np.arange(32)[:, None], i[:32]], atol=1e-12)
