"""Check domain ownership, exact likelihoods and identifiable finite-sample demand."""

import math

import numpy as np
import pytest
import torch

from src.infosd.synthetic_pool.hamiltonian import (
    DOMAIN_HEADERS, DOMAIN_CONTACTS, DOMAIN_SIGNATURES,
    ExactBlockTreeSolver,
    H0_BITS,
    HamiltonianConfig,
    SyntheticHamiltonian,
    build_synthetic_hamiltonian,
    domain_assignments,
    unpack_family_contact_maps,
)
from src.infosd.synthetic_pool import true_demand
from src.infosd.synthetic_pool.true_demand import (
    compute_exact_block_tree_marginals,
    compute_synthetic_true_demand,
    ryser_permanent,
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
        assert test["min_family_margin_bits"] > 10 and test["min_family_posterior"] > 0.999
        assert test["family_routing_bits_upper_bound"] < 0.02
    assert set(result["power_law_fits"]) == {"n96", "n128"}
    for fit in result["power_law_fits"].values():
        assert fit["m_values"] == ms[:-1]
        assert fit["alpha_true_fit_loglog"] == pytest.approx(alpha, abs=0.05)
    rows = [row for depths in result["grid"].values() for row in depths.values()]
    assert min(r["global_saturation_lower_bound"] for r in rows) >= 0.95
    for row in rows:
        bound = 0.968 if row["n"] == 96 else 0.995
        assert row["archetype_saturation_lower_bound"] > bound
        assert row["contact_saturation_lower_bound"] > bound
    assert np.ptp([r["K_global_true_bits"] for r in rows]) < 1e-8
    assert min(r["K_global_true_bits"] for r in rows) >= 0.95 * len(ham.domain_pairs) * math.log2(5)
    domain_bits = 14 * math.log2(math.factorial(20)) + 8 + 8 * H0_BITS
    for row in rows:
        assert row["archetype_prior_bits"] == pytest.approx(domain_bits)
        assert 0.9 * domain_bits <= row["K_cluster_true_bits"] / row["distinct_motif_tables"] <= domain_bits
    assert np.ptp([r["L_F_mlm15_star"] for r in rows]) < 1e-12
    assert all(H0_BITS - r["L_H_mlm15_star"] == pytest.approx(1.44875, abs=1e-5) for r in rows)
    assert all(r["K_reuse_true_bits"] == r["K_global_true_bits"] + r["K_cluster_true_bits"] for r in rows)


def test_domain_ownership_and_exact_solver():
    cfg = HamiltonianConfig.coherent_domains(0.5)
    original = build_synthetic_hamiltonian(cfg, n_families=40, n_seen_families=32)
    ham = SyntheticHamiltonian.from_npz(original.to_npz_dict())
    assert ham.config == cfg and ham.site_fields.dtype == np.float64
    maps = unpack_family_contact_maps(ham.contacts_packed)
    i, j = ham.contact_edges.transpose(2, 0, 1)
    assert (i // 64 == j // 64).all() and (j - i == 32).all()
    left = (i % 64).reshape(-1, 14)
    assert ((left[:, :8] - 2) // 2 == np.arange(8)).all()
    assert (left[:, 8:] == np.arange(18, 24)).all()
    xyz = ham.scaffolds_xyz[np.arange(len(i))[:, None, None], ham.contact_edges]
    assert np.linalg.norm(xyz[:, :, 0] - xyz[:, :, 1], axis=-1).max() < 8
    assert maps[np.arange(len(i))[:, None], i, j].all()
    for d, col in enumerate(ham.motif_table_ids.T):
        sites, slots = slice(64 * d, 64 * (d + 1)), slice(DOMAIN_CONTACTS * d, DOMAIN_CONTACTS * (d + 1))
        for arr in (ham.site_fields[:, sites], ham.scaffolds_xyz[:, sites], ham.burial[:, sites],
                    maps[:, sites], ham.contact_edges[:, slots], ham.contact_couplings[:, slots]):
            _, first, inv = np.unique(col, return_index=True, return_inverse=True)
            assert np.array_equal(arr[:len(col)], arr[first[inv]])
        assert not any(np.array_equal(x, y) for x in ham.site_fields[:32, sites] for y in ham.site_fields[32:, sites])
    solver = ExactBlockTreeSolver(ham)
    assert not ham.site_fields[:, DOMAIN_HEADERS].any()
    assert not np.isin(ham.contact_edges, DOMAIN_HEADERS).any()
    assert not np.isin(ham.domain_pairs, DOMAIN_HEADERS).any()
    assert (np.any(ham.site_fields, axis=-1).sum(1) == 4 * 8).all()
    assert not np.isin(ham.contact_edges, ham.domain_pairs).any()
    j_tables = ham.contact_couplings.reshape(-1, 20, 20)
    matches = j_tables < 0
    assert (matches.sum(-1) == 1).all() and (matches.sum(-2) == 1).all()
    np.testing.assert_allclose(j_tables, -4 * (matches - 1 / 20))
    p, z = solver.compute_exact_marginals_from_fields(torch.zeros((1, 256, 20), dtype=torch.float64))
    assert z.item() == pytest.approx(ham.log_z_univ)
    assert (p[0, DOMAIN_HEADERS].argmax(-1) == torch.arange(8)).all()
    assert (p[0, DOMAIN_HEADERS].max(-1).values > 0.97).all()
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
    for axis in (-1, -2):
        np.testing.assert_allclose(marg["p_edge"].sum(axis), 1 / 20, atol=1e-12)
    obsolete = ham.to_npz_dict()
    obsolete["contact_edges"] = ham.contact_edges[:, :24]
    with pytest.raises(ValueError, match="Regenerate"):
        SyntheticHamiltonian.from_npz(obsolete)

def test_single_family_masked_cross_entropy_and_identity():
    ham = build_synthetic_hamiltonian(HamiltonianConfig.coherent_domains(1), n_families=1)
    solver = ExactBlockTreeSolver(ham)
    depths = [1, 4, 8, 16, 32, 64, 128, 256, 2048, 4096]
    truth = compute_synthetic_true_demand(ham, m_grid=[1], n_grid=depths)
    assert truth["grid"]["M1"]["n4096"]["K_cluster_true_bits"] == pytest.approx(
        truth["grid"]["M1"]["n2048"]["K_cluster_true_bits"]
    )
    grid = truth["grid"]["M1"]
    demand = np.array([grid[f"n{n}"]["K_cluster_true_bits"] for n in depths])
    assert demand[0] == 0 and (np.diff(demand) >= 0).all() and demand[-1] <= 4 * grid["n1"]["archetype_prior_bits"]
    # Demand rises smoothly with depth. The single-exponential curve multiplied it by 26 from depth 16 to 32.
    assert (demand[2:8] / demand[1:7]).max() < 3
    assert grid["n64"]["contact_saturation_lower_bound"] > 0.8
    assert len(ham.domain_pairs) == 20
    assert not np.isin(DOMAIN_SIGNATURES, np.r_[ham.domain_pairs.ravel(), ham.contact_edges.ravel()]).any()
    assert ((ham.site_fields[0, DOMAIN_SIGNATURES] < 0).sum(-1) == 1).all()
    seq = solver.sample_equilibrium_sequences(np.zeros(20_000, dtype=int), seed=846, batch_size=256)
    def identity(beta):
        q = 1 / (math.exp(beta) + 19)
        return (1 - 19 * q)**2 + 19 * q**2

    expected = (8 * identity(6.5) + 32 * identity(4.2) + 216 / 20) / 256
    assert np.mean(seq[::2] == seq[1::2]) == pytest.approx(expected, abs=0.001)
    # Score all seven disjoint masks at once. A visible partner changes the endpoint's
    # log likelihood by its pair log ratio, since endpoint marginals stay uniform.
    groups = np.random.default_rng(13).permuted(np.broadcast_to(np.arange(256) % 7, seq.shape), axis=1)

    def pair_gain(edges, energies):
        i, j = edges.T
        log_ratio = -energies - np.log(np.exp(-energies).mean(axis=(1, 2)))[:, None, None]
        observed = log_ratio[np.arange(len(i)), seq[:, i], seq[:, j]]
        return 2 * (observed * (groups[:, i] != groups[:, j])).sum()

    fields = np.zeros((256, 20))
    fields[DOMAIN_HEADERS, np.arange(8)] = -ham.config.beta_anchor
    gain = pair_gain(ham.domain_pairs, ham.e_hop1_pair)
    for tier in ("F", "H"):
        if tier == "H":
            fields += ham.site_fields[0]
            gain += pair_gain(ham.contact_edges[0], ham.contact_couplings[0])
        nll = fields[np.arange(256), seq] + np.log(np.exp(-fields).sum(-1))
        loss = (nll.sum() - gain) / seq.size / math.log(2)
        assert loss == pytest.approx(truth["exact_mlm15_vs_ar_bayes"][f"L_{tier}_mlm15_star"], abs=0.003)


def test_ryser_permanent_matches_enumeration_and_closed_forms():
    from itertools import permutations

    rng = np.random.default_rng(7)
    for n in (1, 2, 5, 6):
        small = rng.random((3, n, n))
        expected = [sum(np.prod(a[np.arange(n), list(p)]) for p in permutations(range(n))) for a in small]
        np.testing.assert_allclose(ryser_permanent(small), expected, rtol=1e-12)
    blocks = rng.random((4, 5, 5))
    block_diagonal = np.zeros((20, 20))
    for i, block in enumerate(blocks):
        block_diagonal[5 * i:5 * i + 5, 5 * i:5 * i + 5] = block
    scale = rng.random(20) + 0.5
    monomial = np.zeros((20, 20))
    monomial[np.arange(20), rng.permutation(20)] = scale
    # A one-draw contact count matrix: one entry exp(beta), all others one.
    one_draw = np.ones((20, 20))
    one_draw[3, 11] = math.exp(4)
    result = ryser_permanent(np.stack((np.ones((20, 20)), block_diagonal, monomial, one_draw)))
    expected = [math.factorial(20), np.prod(ryser_permanent(blocks)), scale.prod(),
                math.factorial(19) * (math.exp(4) + 19)]
    np.testing.assert_allclose(result, expected, rtol=1e-9)


def test_categorical_information_curve_is_the_exact_bayes_marginal():
    from itertools import product

    beta, states = 1.9, 3
    q = 1 / (math.exp(beta) + states - 1)
    curve = true_demand._categorical_information_curve(states, beta)
    for t in range(6):
        info = 0.0
        for draws in product(range(states), repeat=t):
            counts = np.bincount(draws, minlength=states)
            info -= (1 - 2 * q)**counts[0] * q**(t - counts[0]) * math.log2(np.exp(beta * (counts - counts[0])).mean())
        assert curve[t] == pytest.approx(info, abs=1e-11)
    for states, beta in ((5, 2.0), (20, 4.2), (20, 6.5)):
        curve = true_demand._categorical_information_curve(states, beta)
        steps = np.diff(curve)
        assert curve[0] == 0 and curve[1] == pytest.approx(true_demand._channel(beta, states)[0], abs=1e-12)
        assert (steps > -1e-12).all() and (np.diff(steps) < 1e-12).all()
        assert 0 <= math.log2(states) - curve[-1] < 1e-11


def _rival_affinity_sum(beta, draws):
    """Summed Bhattacharyya affinities of every rival bijection, grouped by number of changed rows."""
    affinity = true_demand._channel(beta, 20)[1]
    total = np.zeros(len(draws))
    previous, derangements = 1, 0
    for k in range(2, 21):
        previous, derangements = derangements, (k - 1) * (derangements + previous)
        total += math.comb(20, k) * derangements * (1 - k * (1 - affinity) / 20)**draws
    return total


def test_bijection_information_curves_are_bounded_smooth_and_reproducible():
    fixed, choice = true_demand._bijection_information_curves(4.0)
    gain = true_demand._channel(4.0, 20)[0]
    prior = math.log2(math.factorial(20))
    draws = np.arange(len(fixed))
    assert len(draws) > 512
    for curve, bits in ((fixed, prior), (choice, prior + 1)):
        steps = np.diff(curve)
        assert curve[0] == 0 and curve[1] == pytest.approx(gain, abs=1e-12)
        assert curve[-1] == pytest.approx(bits, abs=1e-9)
        assert (steps >= 0).all() and (np.diff(steps) <= 1e-12).all()
        # The single-exponential curve kept the full gain through 18 draws, then lost 96% of it by 32.
        assert 0.6 < steps[15] / steps[7] < 0.9 and 0.4 < steps[31] / steps[15] < 0.7
    assert ((choice >= fixed) & (choice <= fixed + 1)).all()
    # Coupon-collector bound: rows never drawn keep a uniform bijection onto the unseen symbols.
    seen = np.zeros((len(draws), 21))
    seen[0, 0] = 1
    for t in draws[1:]:
        seen[t, 1:] = seen[t - 1, 1:] * np.arange(1, 21) / 20 + seen[t - 1, :-1] * (20 - np.arange(20)) / 20
    hidden = np.array([math.log2(math.factorial(20 - rows)) for rows in range(21)])
    assert (fixed <= np.minimum(draws * gain, prior - seen @ hidden) + 1e-9).all()
    # Bhattacharyya bound: E log2(1 + sum of likelihood ratios) <= 2 log2(1 + sum of affinities).
    assert (fixed >= prior - 2 * np.log2(1 + _rival_affinity_sum(4.0, draws)) - 1e-9).all()
    # A small live Ryser Monte Carlo run agrees with the stored lookup within its sampling error.
    grid = (0, 1, 2, 4, 8, 16, 32)
    live = true_demand.estimate_bijection_information_curves(4.0, draws=grid, n_mc=32, seed=5, chunk_size=32, workers=1)
    for curve, stored in zip(live, (fixed, choice)):
        np.testing.assert_allclose(curve[:3], stored[:3], atol=0.2)
        np.testing.assert_allclose(curve, stored[list(grid)], atol=3)


def test_cluster_demand_rises_smoothly_and_sharing_orders_cross_once():
    # The canonical pool reads the stored lookup instead of running the live estimator.
    assert HamiltonianConfig.coherent_domains(1).beta_contact == true_demand.BIJECTION_CANONICAL_BETA
    depths = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    for m in (64, 256):
        demand = {}
        for alpha in (0.5, 0.7, 1.0):
            ham = build_synthetic_hamiltonian(HamiltonianConfig.coherent_domains(alpha), n_families=m)
            grid = compute_synthetic_true_demand(ham, m_grid=[m], n_grid=depths)["grid"][f"M{m}"]
            demand[alpha] = np.array([grid[f"n{n}"]["K_cluster_true_bits"] for n in depths])
            assert (np.diff(demand[alpha]) >= 0).all()
            assert (demand[alpha][2:] / demand[alpha][1:-1]).max() < 3
        # Unshared tables seen once carry no reusable demand, so shared pools lead at shallow depth.
        # Each pair of sharing exponents then crosses once and stays ordered from depth 32.
        assert demand[1.0][0] == 0 < demand[0.7][0]
        for low, high in ((0.5, 0.7), (0.5, 1.0), (0.7, 1.0)):
            ahead = demand[low] > demand[high]
            assert ahead[0] and not ahead[4:].any() and (np.diff(ahead.astype(int)) <= 0).all()
