from collections import Counter
from copy import deepcopy
import gzip
import json
import math

import numpy as np
import pytest
import torch

from src.infosd.capacity_scaling.backbones import build_backbone
from src.infosd.capacity_scaling.explicit_priors import fit_unigram_prior
from src.infosd.mechanistic_physics import backbone_dissection as b


@pytest.fixture
def data():
    torch.manual_seed(7)
    return b._split(["ACDEFG", "ACDEAP", "PAYV", "CAY", "DEPA"])


def model(rung="p0056k", objective="ar"):
    return build_backbone("dense_transformer", rung, objective).eval()


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
@pytest.mark.parametrize("rung", ["p0056k", "p0646k"])
def test_trace_and_interventions(data, rung, objective):
    m = model(rung, objective)
    ids = torch.tensor([[21, 3, 1, 0, 3], [21, 3, 5, 20, 20]])
    c = b.instrumented_forward(m, ids)
    torch.testing.assert_close(c.logits, m(ids), rtol=0, atol=1e-6)
    assert c.layers[-1].x_out.equal(c.x_final)
    z = b.instrumented_forward(m, ids, rope_zero_planes={0: [1, 31]}, lag_band_mask=("drop", 0, 1))
    layer = z.layers[0]
    assert not layer.q_pre_rope[..., [1, 31, 33, 63]].any()
    assert not layer.k_pre_rope[..., [1, 31, 33, 63]].any()
    assert not layer.attn_weights.diagonal(dim1=-1, dim2=-2).any()
    assert z.logits.isfinite().all()
    with pytest.raises(ValueError):
        b.instrumented_forward(m, ids, rope_zero_planes=[32])
    kept = b.instrumented_forward(m, ids, lag_band_mask=("keep", 0, 0))
    assert torch.allclose(kept.layers[0].attn_weights[0, 0], torch.eye(5))


def test_rope_algebra_and_histogram(data):
    m = model()
    m.set_base_prior(fit_unigram_prior(data))
    ids = torch.tensor([[21, 2, 5, 4, 9], [21, 1, 0, 20, 20]])
    kernel = b.extract_layer0_rope_kernel(m)
    assert kernel.C.shape == kernel.D.shape == (1, 21, 21, 32)
    assert kernel.amp_by_freq.shape == (1, 32)
    assert kernel.O_bc.sum(-1).abs().max() < 1e-12
    table = kernel.score_table(range(5))
    assert (table.abs() <= kernel.gain_bound[:, None] + 1e-12).all()
    cache = b.instrumented_forward(m, ids, fp64_rms=True)
    for t in range(5):
        for s in range(t + 1):
            value = table[0, t - s, min(20, ids[0, t]), min(20, ids[0, s])]
            assert abs(value - cache.layers[0].attn_logits[0, 0, t, s]) < 1e-12
    for exact, tol in [(False, 1e-6), (True, 1e-9)]:
        z, pi = b.reduced_single_layer_forward(m, ids, fp64_rms=exact)
        torch.testing.assert_close(z, cache.logits if exact else m(ids), rtol=0, atol=tol)
        assert torch.allclose(pi.sum(-1), (ids != 20).to(pi.dtype))
    with pytest.raises(ValueError):
        b.reduced_single_layer_forward(model("p0163k"), ids)
    ladder = b.compute_p0056k_taylor_ladder(m, data, temperature=1.7)
    assert sum(ladder["shares"].values()) == pytest.approx(1.0)
    assert ladder["L_full"] == pytest.approx(b._evaluate(m, data, 1.7, None), abs=1e-6)


@pytest.mark.parametrize("scale", [0.01, 1.0, 20.0])
def test_root(scale):
    x = torch.randn(45, 20, dtype=torch.double) * scale
    y = torch.randint(20, (45,))
    base = torch.randn_like(x)
    root = b.gauss_legendre_bit_root(x, y, temperature=0.67, base_offset=base)
    gain = b._loss(base, y) - b._loss(base + x / 0.67, y)
    torch.testing.assert_close((root * x).sum(-1), gain, rtol=0, atol=1e-12)
    assert root.sum(-1).abs().max() < 1e-12


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_conservation_and_ablations(data, objective):
    m = model("p0163k", objective)
    if objective == "ar":
        m.set_base_prior(fit_unigram_prior(data))
    kw = dict(temperature=1.3, batch_tokens=64)
    r = b.bit_rooted_relp_attribution(m, data, **kw)
    assert r["max_conservation_error"] < 1e-5
    assert len(r["per_layer_cuts"]) == 3
    for kind in ("direct", "relp"):
        torch.testing.assert_close(r[f"neuron_quadrant_{kind}_bits"].sum(-1), r[f"neuron_{kind}_bits"])
    exact = b.bit_rooted_relp_attribution(m, data, fp64_rms=True, **kw)
    assert exact["max_conservation_error"] < 1e-12
    stats = b.dissect_swiglu_neurons(m, data, relp=r, **kw)
    assert stats["dark_dim"] == 45
    assert stats["j_share"].shape == (3, 192, 4)
    assert (stats["j_share"].diff(dim=-1) >= -1e-12).all()
    assert (stats["prevalence"].sum(-1) - 1).abs().max() < 1e-12
    for key in ("dL_total", "dL_direct", "dL_gain"):
        torch.testing.assert_close(stats["quadrant_" + key].sum(-1), stats[key])
    n = stats["dL_total"].abs().argmax().item()
    ablated = b._evaluate(m, data, 1.3, None, neuron_ablate={2: [n]})
    assert float(stats["dL_total"][n]) == pytest.approx(ablated - r["L_cal"], abs=1e-6)


def test_dark_write_changes_norm(data):
    m = model()
    with torch.no_grad():
        _, _, vh = torch.linalg.svd(b._readout(m))
        m.layers[0].ff.w_down.weight[:, 0] = vh[-1].float() * 10
    stats = b.dissect_swiglu_neurons(m, data)
    assert stats["dark_space_frac"][0, 0] > 0.99999
    assert abs(stats["dL_direct"][0]) < 1e-7
    assert abs(stats["dL_gain"][0]) > 1e-6
    assert abs(torch.nn.functional.silu(torch.tensor(-1.27846)).item() + 0.278465) < 1e-5


def test_functional_matching(data):
    m = model()
    other = deepcopy(m)
    with torch.no_grad():
        other.layers[0].ff.w_gate_up.weight[192:] *= -2
        other.layers[0].ff.w_down.weight /= -2
    paired = b.match_seeds_hungarian([m, other], data, null_draws=10)["seed_1"]
    for kind in ("head", "neuron"):
        result = paired[kind][0]
        assert result["matched_fraction"] == 1
        assert result["bit_mass_replication"] == pytest.approx(1)
        assert np.array_equal(result["indices"], np.arange(len(result["indices"])))


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_jacobian(data, objective):
    m = model(objective=objective)
    row = data.tokens_flat[:5].long()
    report = b.compute_categorical_jacobian(m, [row], max_sep=3, batch_size=13)
    parts = report["matrices"][0]
    jac = parts["J"]
    for dim in (-1, -2):
        assert jac.sum(dim).abs().max() < 1e-12
    assert jac[1, 0].norm() > 0
    if objective == "ar":
        assert not jac[torch.ones(5, 5, dtype=torch.bool).triu()].any()
        x = torch.tensor([21, *row[:-1]]).repeat(20, 1)
        x[:, 1] = torch.arange(20)
        raw = m(x)[:, 1].double().T
        torch.testing.assert_close(jac[1, 0], b._center(b._center(raw).T).T)
    else:
        assert 0 < report["asymmetry_ratio"] < 1
        torch.testing.assert_close(parts["J_plus"] + parts["J_minus"], jac)
        torch.testing.assert_close(parts["J_plus"], parts["J_plus"].permute(1, 0, 3, 2))


def test_probes(data):
    m = model()
    row = b.run_counterfactual_sequence_probes(m, data, n_group_draws=2)
    assert sum(row[k] for k in ("bits_copy", "bits_class", "bits_residue")) == pytest.approx(
        math.log2(20) - row["L_forward"]
    )
    for angle in (100, 180):
        seq = b._synthetic(angle, np.random.default_rng(0))

        def trigrams(x):
            return Counter(zip(x, x[1:], x[2:]))

        assert trigrams(seq["periodic"]) == trigrams(seq["phase_shift"])
        assert Counter(seq["periodic"]) == Counter(seq["composition_control"])
    report = b.analyze_rope_harmonics_and_ablations(m, data)
    assert len(report["ablations"]) == 12
    assert report["attention_profile"].sum() == pytest.approx(1.0, abs=1e-6)


def test_paired_panel(tmp_path, data):
    path = tmp_path / "panel.json.gz"
    domains = [
        dict(
            wt_name=name,
            stratum=name,
            wildtype="ACDEFG",
            variants=[[i, a, b, float(i + j)] for i, a in enumerate("ACD") for j, b in enumerate("HKM")],
        )
        for name in ("de_novo_design", "seen_pool_natural")
    ]
    with gzip.open(path, "wt") as f:
        json.dump(dict(domains=domains), f)
    results = b.evaluate_megascale_decomposition(model(), path, compositional_neurons={0: [1]})
    assert set(results) == {d["stratum"] for d in domains}
    for row in results.values():
        assert sum(row["variance_share_" + k] for k in ("site", "local", "remote")) == pytest.approx(1)
        assert row["rho_ci"] == [row["rho"]] * 2
        assert len(row["interventions"]) == 6
        assert row["interventions"]["clean"]["delta_rho_ci"] == [0, 0]


def test_incomplete_panels_and_ties():
    from src.infosd.mechanistic_physics._benchmark import _site_statistics

    sites = np.array([0, 0, 0, 1, 1, 2, 0, 1])
    targets = np.array([4, 3, 4, 1, 1, 3, 5, 1])
    scores = np.array([1, 2, 3, 3, 2, 4, 5, 6])
    pos, sub = _site_statistics(sites, targets, scores)
    assert pos is not None
    assert sub == pytest.approx(b._rho(targets[sites == 0], scores[sites == 0]))


def test_relp_quadrant_sign_gauge_invariance(data):
    m1 = model("p0056k", "ar")
    m2 = model("p0056k", "ar")
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        ff = m2.layers[0].ff
        width = ff.w_down.weight.size(1)
        ff.w_gate_up.weight[width:] *= -1.0
        ff.w_down.weight *= -1.0
    r1 = b.bit_rooted_relp_attribution(m1, data)
    r2 = b.bit_rooted_relp_attribution(m2, data)
    torch.testing.assert_close(
        r1["neuron_quadrant_relp_bits"], r2["neuron_quadrant_relp_bits"], atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        r1["neuron_quadrant_direct_bits"], r2["neuron_quadrant_direct_bits"], atol=1e-6, rtol=1e-5
    )


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_head_specific_lag_and_frozen_gain(data, objective):
    m = model("p0646k", objective)
    ids = torch.tensor([[21, 3, 4, 5, 6]])
    clean = b.instrumented_forward(m, ids, fp64_rms=True)

    def trace(spec):
        return b.instrumented_forward(m, ids, fp64_rms=True, residue_distance=True, lag_band_mask=spec)

    masked = trace({(0, 1): (1, 1)})
    assert masked.logits.equal(trace({0: {1: (1, 1)}}).logits)
    attn = masked.layers[0].attn_weights[0]
    assert attn[0].equal(clean.layers[0].attn_weights[0, 0])
    if objective == "ar":
        assert (attn[1, :, 0] > 0).all()
        assert not attn[1].diagonal()[1:].any()
        assert not trace({(0, 1): "drop_bos"}).layers[0].attn_weights[:, 1, :, 0].any()
    else:
        assert not attn[1].diagonal(1).any()
        assert (attn[1].diagonal() > 0).all()
    with pytest.raises(ValueError):
        trace({(0, 9): (1, 1)})
    gain = b.instrumented_earlier_layer_gain_ablation(m, data, 0, [0, 7])
    expected = b._evaluate(m, data, 1, None, fp64_rms=True, neuron_ablate={0: [7]}) - b._evaluate(
        m, data, 1, None, fp64_rms=True
    )
    assert gain["dL_total"][1].item() == pytest.approx(expected, abs=1e-12)
    assert gain["dL_downstream_rms_mediated"].abs().max() > 0
    torch.testing.assert_close(gain["dL_total"], gain["dL_downstream_rms_mediated"] + gain["dL_frozen_rms"])
    with pytest.raises(ValueError):
        b.instrumented_earlier_layer_gain_ablation(m, data, 2, [1])


def test_component_resampling_and_missing_labels():
    from src.infosd.mechanistic_physics._benchmark import component_summary, _components

    summary = component_summary([2.0, 2.0, 4.0, 6.0], ["a", "a", "b", "c"])
    assert summary["exact"] and summary["p_sign_flip"] == 1 / 8
    assert summary["component_balanced_mean"] == 4
    assert summary["leave_largest_out_mean"] == 5
    assert summary["largest_component"] == 2
    domains = [dict(wt_name="small", wildtype="AAA"), dict(wt_name="other", wildtype="CCC")]
    assert _components(domains, {}) is None
    assert _components(domains, {"AAA": "c", "CCC": "d"}) == ["c", "d"]
