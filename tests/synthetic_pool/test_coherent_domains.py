"""Check directed conditional star domains, exact likelihoods, exact categorical demand and Gate 1."""

from itertools import product
import math

import numpy as np
import pytest
import torch

from src.infosd.synthetic_pool.hamiltonian import (
    DIRECTED_PAIRS,
    ExactBlockTreeSolver,
    H0_BITS,
    HamiltonianConfig,
    SyntheticHamiltonian,
    build_synthetic_hamiltonian,
    directed_domain_tables,
    directed_group_masks,
    directed_leaf_log_probability,
    directed_root_log_probability,
    directed_star_lattice,
    directed_universal_leaf_log_probability,
    domain_assignments,
    unpack_family_contact_maps,
)
from src.infosd.synthetic_pool import true_demand
from src.infosd.synthetic_pool.true_demand import (
    cluster_demand_bits,
    compute_domain_true_demand,
    compute_exact_block_tree_marginals,
    compute_synthetic_true_demand,
    domain_bayes_losses,
    domain_information_bits,
    evaluate_gate_one,
)


def test_directed_geometry_ownership_and_exact_solver():
    cfg = HamiltonianConfig.coherent_domains(0.5)
    assert (cfg.seq_len, cfg.n_domains, cfg.domain_length, cfg.contact_mode) == (384, 8, 48, "directed_conditional")
    assert cfg.domain_prior_bits == pytest.approx((6 + 8 + 32 * 20) * H0_BITS)
    assert cfg.n_domains * cfg.domain_prior_bits == pytest.approx(22_612.33, abs=0.01)
    original = build_synthetic_hamiltonian(cfg, n_families=40, n_seen_families=32)
    ham = SyntheticHamiltonian.from_npz(original.to_npz_dict())
    assert ham.config == cfg and ham.seq_len == 384 and ham.site_fields.shape == (40, 384, 20)

    # Headers at offsets 0..1, roots at 2..9, the four leaves of root r at 10 + 4r .. 13 + 4r, signatures at 42..47.
    roots, leaves = ham.contact_edges.transpose(2, 0, 1)
    assert (roots // 48 == leaves // 48).all() and (roots == roots[0]).all() and (leaves == leaves[0]).all()
    assert (roots[0].reshape(8, 8, 4) % 48 == 2 + np.arange(8)[:, None]).all()
    assert (leaves[0].reshape(8, 32) % 48 == 10 + np.arange(32)).all()
    assert np.array_equal(ham.domain_pairs, ham.contact_edges[0])
    assert np.array_equal(cfg.header_sites.reshape(8, 2) % 48, np.tile(np.arange(2), (8, 1)))
    assert np.array_equal(cfg.signature_sites.reshape(8, 6) % 48, np.tile(np.arange(42, 48), (8, 1)))
    covered = np.concatenate((cfg.header_sites, np.unique(roots), np.unique(leaves), cfg.signature_sites))
    assert np.array_equal(np.sort(covered), np.arange(384))
    # A family field favors one residue at every signature and root site. Headers and leaves carry none.
    favored = np.concatenate((cfg.signature_sites, np.unique(roots)))
    assert ((ham.site_fields[:, favored] < 0).sum(-1) == 1).all()
    assert (np.any(ham.site_fields, axis=-1).sum(1) == len(favored)).all()
    assert np.unique(ham.site_fields[:, np.unique(roots)]).tolist() == [-cfg.beta_root, 0]
    # The scaffold is a unit-step self-avoiding path that keeps every leaf within two steps of its root.
    lattice = directed_star_lattice()
    assert len({tuple(site) for site in lattice}) == 48 and (np.abs(np.diff(lattice, axis=0)).sum(axis=1) == 1).all()
    xyz = ham.scaffolds_xyz[np.arange(40)[:, None, None], ham.contact_edges]
    assert np.linalg.norm(xyz[:, :, 0] - xyz[:, :, 1], axis=-1).max() < 8
    maps = unpack_family_contact_maps(ham.contacts_packed)
    assert maps[np.arange(40)[:, None], roots, leaves].all()

    # A shared table gives its families the same domain. Unseen families own fresh tables.
    for d, column in enumerate(ham.motif_table_ids.T):
        sites, slots = slice(48 * d, 48 * (d + 1)), slice(32 * d, 32 * (d + 1))
        _, first, inverse = np.unique(column, return_index=True, return_inverse=True)
        for array in (ham.site_fields[:, sites], ham.scaffolds_xyz[:, sites], ham.contact_couplings[:, slots]):
            assert np.array_equal(array[:32], array[first[inverse]])
        assert not any(np.array_equal(x, y) for x in ham.contact_couplings[:32, slots]
                       for y in ham.contact_couplings[32:, slots])

    # E_ij = -ln P(b | a, b*(a)) is normalized over the leaf, so the root marginal ignores the partners.
    law = np.exp(-ham.contact_couplings)
    np.testing.assert_allclose(law.sum(axis=-1), 1, atol=1e-12)
    anchors, partners = directed_domain_tables(cfg, 0, int(ham.motif_table_ids[:, 0].max()) + 1)
    table = ham.motif_table_ids[5, 0]
    assert np.array_equal(ham.site_fields[5, 2:10].argmin(-1), anchors[table])
    target = partners[table][..., None] == np.arange(20)
    expected = np.exp(cfg.beta_group * directed_group_masks() + cfg.beta_partner * target)
    np.testing.assert_allclose(law[5, :32], expected / expected.sum(-1, keepdims=True), atol=1e-12)
    # Averaging a leaf law over uniform partners leaves the universal class law, whose leaf marginal is uniform.
    universal = np.exp(directed_universal_leaf_log_probability(cfg))
    every = np.exp(directed_leaf_log_probability(cfg, np.full((20, DIRECTED_PAIRS, 20), np.arange(20)[:, None, None])))
    np.testing.assert_allclose(universal, every.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(universal.mean(axis=1), 1 / 20, atol=1e-12)
    assert np.exp(-ham.e_hop1_pair[:32]) == pytest.approx(universal)

    solver = ExactBlockTreeSolver(ham)
    # Only the headers break the uniform single-site marginal of the unseen-family law, at every position
    # of every sequence. Header u of domain d favors residue (2 d + u) mod 20.
    p_univ = solver.compute_exact_marginals_from_fields(torch.zeros((1, 384, 20), dtype=torch.float64))[0][0].numpy()
    peak = math.exp(cfg.beta_anchor) / (math.exp(cfg.beta_anchor) + 19)
    assert p_univ[cfg.header_sites, np.arange(16) % 20] == pytest.approx(peak) and peak > 0.9
    np.testing.assert_allclose(np.delete(p_univ, cfg.header_sites, axis=0), 1 / 20, atol=1e-12)

    ids = np.repeat(np.arange(40), 12)
    seqs = solver.sample_equilibrium_sequences(ids, seed=13)
    assert seqs.shape == (480, 384)
    assert (seqs[:, cfg.header_sites] == np.arange(16) % 20).mean() == pytest.approx(peak, abs=0.02)
    sampled = solver.compute_exact_mlm15_7pass_bayes_entropy(seqs, ids)
    exact = domain_bayes_losses(cfg, ham.motif_table_ids)
    for key, value in exact.items():
        assert sampled[key] == pytest.approx(float(np.mean(value)), abs=0.03)
    marginals = compute_exact_block_tree_marginals(ham, m_tiers=[32])
    root_law = np.exp(directed_root_log_probability(cfg, ham.site_fields[:32, roots[0]].argmin(-1)))
    np.testing.assert_allclose(marginals["p_site"][:, roots[0]], root_law, atol=1e-12)
    np.testing.assert_allclose(marginals["p_edge"], root_law[..., None] * law[:32], atol=1e-12)
    np.testing.assert_allclose(marginals["l_h_star_fam"], exact["L_H_ar_star"], atol=1e-12)

    # Pin every position except a root and two of its leaves and compare the star elimination, for the
    # family law and the unseen-family law, with direct enumeration of the 8,000 states.
    sites = [int(roots[0, 0]), int(leaves[0, 0]), int(leaves[0, 2])]
    variants = torch.tensor(seqs[0], dtype=torch.long).repeat(8000, 1)
    variants[:, sites] = torch.cartesian_prod(*[torch.arange(20)] * 3)
    family = torch.zeros(8000, dtype=torch.long)
    pinned = torch.full((1, 384, 20), 1e25, dtype=torch.float64)
    pinned[0, torch.arange(384), torch.as_tensor(seqs[0], dtype=torch.long)] = 0
    pinned[0, sites] = 0
    fields = torch.as_tensor(ham.site_fields[:1])
    cases = (
        (solver.compute_family_energy(variants, family),
         (fields + pinned, torch.as_tensor(ham.contact_block_ids[:1]), None, torch.as_tensor(ham.contact_couplings[:1]))),
        (solver.compute_universal_energy(variants), (pinned,)),
    )
    for energy, arguments in cases:
        joint = (-energy).softmax(0).view(20, 20, 20)
        p = solver.compute_exact_marginals_from_fields(*arguments)[0][0, sites]
        for axis, marginal in enumerate(p):
            torch.testing.assert_close(marginal, joint.sum([a for a in range(3) if a != axis]), atol=1e-12, rtol=0)

    obsolete = ham.to_npz_dict()
    obsolete["contact_edges"] = ham.contact_edges[:, :24]
    with pytest.raises(ValueError, match="Regenerate"):
        SyntheticHamiltonian.from_npz(obsolete)


def _enumerated_information(likelihood, draws):
    """Brute-force ``I(theta; D_1:k)`` in bits for a uniform prior over the rows of ``likelihood``."""
    states, symbols = likelihood.shape
    info = 0.0
    for data in product(range(symbols), repeat=draws):
        joint = likelihood[:, list(data)].prod(axis=1) / states
        info += (joint * np.log2(joint / (joint.sum() / states))).sum()
    return info


def test_information_curves_are_the_exact_categorical_posterior():
    beta, states = 1.9, 3
    q = 1 / (math.exp(beta) + states - 1)
    likelihood = np.full((states, states), q) + (1 - states * q) * np.eye(states)
    curve = true_demand.favored_symbol_information_curve(beta, states)
    for k in range(6):
        assert curve[k] == pytest.approx(_enumerated_information(likelihood, k), abs=1e-10)

    cfg = HamiltonianConfig.coherent_domains(1.0)
    weights = true_demand._leaf_weights(cfg.beta_group, cfg.beta_partner)
    rows = []
    for partner in range(20):
        # Symbols 0..3 form the target class. An out-of-group partner moves its boost to its own symbol.
        row = weights[0 if partner < 4 else 1].copy()
        if partner < 4:
            row[[0, partner]] = row[[partner, 0]]
        else:
            row[[4, partner]] = row[[partner, 4]]
        rows.append(row / row.sum())
    leaf = true_demand.directed_leaf_information_curve(cfg.beta_group, cfg.beta_partner)
    for k in (1, 2, 3):
        assert leaf[k] == pytest.approx(_enumerated_information(np.array(rows), k), abs=1e-9)

    for curve, states, beta in ((leaf, 20, None), (true_demand.favored_symbol_information_curve(cfg.beta_root), 20,
                                                   cfg.beta_root),
                                (true_demand.favored_symbol_information_curve(cfg.beta_cons), 20, cfg.beta_cons)):
        steps = np.diff(curve)
        assert curve[0] == 0 and (steps >= 0).all() and 0 <= math.log2(states) - curve[-1] < 1e-8
        if beta is not None:
            assert curve[1] == pytest.approx(true_demand._channel(beta, states)[0], abs=1e-9)
    with pytest.raises(ValueError, match="too weak"):
        true_demand.favored_symbol_information_curve(0.5)

    # One sequence visits one root state per star and shows its four leaves, so I_1(1) is the per-draw
    # information of eight roots, thirty-two leaves and six signature sites.
    single = 8 * (true_demand._channel(cfg.beta_root, 20)[0] + 4 * leaf[1]) + 6 * true_demand._channel(
        cfg.beta_cons, 20)[0]
    info = domain_information_bits(cfg, np.arange(4097))
    assert info[0] == 0 and info[1] == pytest.approx(single, abs=1e-7)
    assert (np.diff(info) >= -1e-9).all() and info[-1] == pytest.approx(cfg.domain_prior_bits, abs=1e-6)


def test_star_losses_match_enumeration_over_masks():
    rng = np.random.default_rng(5)
    root = rng.dirichlet(np.ones(20), size=2)
    leaf = rng.dirichlet(np.full(20, 0.3), size=(2, 2, 20))
    coincide = true_demand._coincidence_law(384, 2)
    sizes = np.bincount(np.arange(384) % 7)
    assert coincide[0] + 2 * coincide[1] + coincide[2] == pytest.approx(1)
    # Two named sites share the pass of a masked third with the chance of drawing three from one pass.
    assert coincide[2] == pytest.approx((sizes * (sizes - 1) * (sizes - 2)).sum() / (384 * 383 * 382))
    joint, masked = true_demand._star_losses(root, leaf, coincide)

    def entropy(p):
        return -(p * np.log2(p)).sum()

    for s in range(2):
        table = root[s][:, None, None] * leaf[s, 0][:, :, None] * leaf[s, 1][:, None, :]
        assert joint[s] == pytest.approx(entropy(table))
        expected = 0.0
        for target in range(3):
            others = [axis for axis in range(3) if axis != target]
            for hidden in ((), (others[0],), (others[1],), tuple(others)):
                seen = tuple(axis for axis in others if axis not in hidden)
                conditional = entropy(table.sum(axis=hidden)) - (entropy(table.sum(axis=(target, *hidden))) if seen else 0)
                expected += coincide[len(hidden)] * conditional
        assert masked[s] == pytest.approx(expected, abs=1e-10)


def test_gate_one():
    gate = evaluate_gate_one()
    assert gate["betas"] == dict(beta_anchor=5.75, beta_cons=3.85, beta_root=2.3, beta_group=2.0, beta_partner=3.25)
    assert (gate["seq_len"], gate["n_domains"]) == (384, 8)
    assert 22_000 < gate["family_prior_bits"] < 30_000 and gate["family_prior_bits"] == pytest.approx(22_612.33, abs=0.01)
    # All four bounds hold.
    assert gate["s_1"] < 0.02 and 40 <= gate["n_50"] <= 80 and gate["s_512"] > 0.98
    assert 1.1 <= 1.4 < gate["mlm15_gap_bits_per_res"] < 1.65
    assert gate["passed"] and not gate["unmet"] and set(gate["criteria"]) == {
        "s_1_below_0p02", "n_50_within_40_80", "s_512_above_0p98", "mlm15_gap_at_least_1p1",
    }
    assert gate["K_cluster_max_bits"] == pytest.approx(2048 * gate["family_prior_bits"], rel=1e-6)
    assert gate["K_cluster_bits"]["1.0"]["M2048"]["n2048"] == gate["K_cluster_max_bits"]
    # The joint held-out gap is I(S; Theta) / L = s(1) H_family / L, so s(1) < 0.02 caps it.
    identity = gate["s_1"] * gate["family_prior_bits"] / gate["seq_len"]
    assert gate["bayes_losses"]["1.0"]["ar"] == pytest.approx(identity, abs=0.005)
    assert gate["ar_gap_bits_per_res"] < gate["ar_gap_cap_when_s_1_below_0p02"] < 1.18
    # Headers put the unseen-family loss below the uniform prior before any pair is learned.
    for losses in gate["bayes_losses"].values():
        assert losses["L_H_mlm15_star"] < losses["L_F_mlm15_star"] < losses["L_F_ar_star"] < H0_BITS - 0.15


@pytest.mark.parametrize("alpha", [0.5, 0.7, 1.0])
def test_table_assignment_and_demand_scaling(alpha):
    cfg = HamiltonianConfig.coherent_domains(alpha)
    ranks, ids = domain_assignments(4096, alpha, cfg.master_seed, cfg.n_domains)
    assert ids.shape == (4096, 8) and len(np.unique(ids, axis=0)) == 4096
    counts = np.floor(ranks**alpha)
    opening = counts > np.floor((ranks - 1)**alpha)
    assert (ids >= 0).all() and (ids < counts).all()
    assert np.array_equal(ids[opening], counts[opening] - 1)
    ms = [2**k for k in range(4, 13)]
    for m in [4, 8, *ms]:
        assert (np.sort(ranks[:m], axis=0) == np.arange(1, m + 1)[:, None]).all()
        assert all(len(np.unique(t)) == math.floor(m**alpha) for t in ids[:m].T)
        assert np.array_equal(domain_assignments(m, alpha, cfg.master_seed, cfg.n_domains)[1], ids[:m])

    result = compute_domain_true_demand(cfg, ms[:4], [1, 128, 2048], ids)
    rows = [row for depths in result["grid"].values() for row in depths.values()]
    prior = cfg.domain_prior_bits
    for row in rows:
        tables = 8 * math.floor(row["M"]**alpha)
        assert row["distinct_motif_tables"] == tables and row["D_tokens"] == row["M"] * row["n"] * 384
        assert row["archetype_prior_bits"] == prior and row["demand_model"] == "exact_categorical_posterior"
        assert 0 < row["K_cluster_true_bits"] <= tables * prior
        assert row["cluster_posterior_entropy_bits"] == pytest.approx(tables * prior - row["K_cluster_true_bits"])
        assert row["K_reuse_true_bits"] == row["K_global_true_bits"] + row["K_cluster_true_bits"]
        assert 0 < row["global_saturation_lower_bound"] <= 1
        assert row["L_F_mlm15_star"] - row["L_H_mlm15_star"] > 1.35
        if row["n"] == 2048:
            assert row["cluster_saturation"] == pytest.approx(1, abs=1e-6)
    # Saturated tables count the distinct tables, which grow as M^alpha.
    for depth in (512, 2048):
        demand = [cluster_demand_bits(cfg, ids[:m], depth)[0] for m in ms[:8]]
        assert np.polyfit(np.log(ms[:8]), np.log(demand), 1)[0] == pytest.approx(alpha, abs=0.05)
    # Families that share a table pool their sequences, and information is concave in depth.
    shallow = result["grid"]["M128"]["n1"]
    assert shallow["K_cluster_true_bits"] <= 128 * 8 * domain_information_bits(cfg, 1)[0] + 1e-6
    assert (shallow["K_cluster_true_bits"] < 128 * 8 * domain_information_bits(cfg, 1)[0] - 1) == (alpha < 1)


def test_zero_marginal_bijective_control():
    cfg = HamiltonianConfig.coherent_domains(1.0, zero_marginal_bijective=True)
    assert (cfg.seq_len, cfg.n_domains, cfg.domain_length, cfg.contact_mode) == (256, 4, 64, "zero_marginal_bijective")
    ham = SyntheticHamiltonian.from_npz(build_synthetic_hamiltonian(cfg, n_families=12).to_npz_dict())
    assert ham.config == cfg and ham.site_fields.shape == (12, 256, 20)
    tables = ham.contact_couplings.reshape(-1, 20, 20)
    matches = tables < 0
    assert (matches.sum(-1) == 1).all() and (matches.sum(-2) == 1).all()
    np.testing.assert_allclose(tables, -cfg.beta_contact * (matches - 1 / 20))
    assert not ham.site_fields[:, cfg.header_sites].any() and len(cfg.header_sites) == 8
    solver = ExactBlockTreeSolver(ham)
    ids = np.repeat(np.arange(12), 20)
    seqs = solver.sample_equilibrium_sequences(ids, seed=7)
    sampled = solver.compute_exact_mlm15_7pass_bayes_entropy(seqs, ids)
    for key, value in domain_bayes_losses(cfg).items():
        assert sampled[key] == pytest.approx(value, abs=0.08)
    # Every endpoint marginal is uniform, so no first-order signal leads to a contact.
    marginals = compute_exact_block_tree_marginals(ham, m_tiers=[12])
    for axis in (-1, -2):
        np.testing.assert_allclose(marginals["p_edge"].sum(axis), 1 / 20, atol=1e-12)
    with pytest.raises(ValueError, match="directed conditional"):
        compute_synthetic_true_demand(ham, m_grid=[8], n_grid=[32])
