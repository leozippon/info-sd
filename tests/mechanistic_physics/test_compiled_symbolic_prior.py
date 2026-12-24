"""CPU contract for native saturated and compiled frozen priors."""

import gzip
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.infosd.capacity_scaling.backbones import build_backbone
from src.infosd.capacity_scaling.data import DISJOINT_PASSES, make_batch, plan_batches
from src.infosd.capacity_scaling.staging import seal
from src.infosd.mechanistic_physics import backbone_dissection as bb, circuit_dsl as dsl
from src.infosd.mechanistic_physics import symbolic_distillation as sd


@pytest.fixture(scope="module")
def train():
    return bb._split(np.random.default_rng(2).integers(20, size=(20, 11)))


@pytest.fixture(scope="module", params=["ar", "mlm_15"])
def base(train, request):
    family = "saturated_distilled_biophysics_" + ("ar" if request.param == "ar" else "mlm")
    return sd.fit_symbolic_prior(train, family)


@pytest.fixture(scope="module")
def compiled(base, train):
    past = dsl.compile_predicate("hydro(-1)", base.meta["objective"])
    link = dsl.CalibratedLink(0.8, 0.6, -1.3, 2.0, link_type="hinge")
    return sd.fit_compiled_circuit_prior(
        base, [(past, link), (past, link), "prior_ent() + prior_p(4)"], train
    )


def test_compiled_basis_and_formula(compiled):
    prior = compiled
    assert not list(prior.parameters()) and not prior.state_dict()
    assert prior.meta["n_free_params"] == 40
    assert prior.meta["parent_prior_sha256"] == bb._prior_digest(prior.base_prior)
    assert prior.gamma.abs().max() <= 1 / 16
    q = prior.Q
    torch.testing.assert_close(q.T @ q, torch.eye(19, dtype=torch.double))
    torch.testing.assert_close(q.sum(0), q.new_zeros(19))
    ids = torch.tensor([[21, 3, 9, 1, 8, 21, 2]])
    b = prior.base_prior(ids)
    ctx = dsl.ObservableContext.from_input_ids(ids, prior.meta["objective"], prior_probs=b.exp())
    result = b.clone()
    for i, (predicate, link) in enumerate(prior.records):
        x = predicate.eval_torch(ctx)
        g = x if link is None else link.predict(x)
        g = ((g - prior.mean[i]) / prior.scale[i]).clip(-8, 8)
        delta = q @ prior.weights[i, :-1] + prior.gamma[i] * (b - b.mean(-1, keepdim=True))
        result += g[..., None] * delta
    torch.testing.assert_close(result.log_softmax(-1), prior(ids), rtol=1e-12, atol=1e-12)


def test_native_parameter_count_and_objective(base, train):
    if base.meta["objective"] == "ar":
        assert base.meta["n_free_params"] == 1834
        legacy = sd.fit_symbolic_prior(train, "saturated_distilled_biophysics")
        for name, tensor in legacy.named_buffers():
            assert torch.equal(tensor, getattr(base, name))
        assert not hasattr(legacy, "_meta_bytes")
        wrong = "mlm_15"
    else:
        assert 3500 < base.meta["n_free_params"] < 3800
        wrong = "ar"
    with pytest.raises(ValueError, match="objective"):
        build_backbone("dense_transformer", "p0056k", wrong).set_base_prior(base)
    with pytest.raises(ValueError, match="alphabet"):
        build_backbone("dense_transformer", "p0056k", base.meta["objective"], vocab_size=10).set_base_prior(
            base
        )
    with pytest.raises(ValueError, match="zero parameters"):
        build_backbone("dense_transformer", "p0056k").set_base_prior(torch.nn.Linear(1, 1))


def test_roundtrip_and_tampering(base, compiled, tmp_path):
    ids = torch.tensor([[21, 1, 2, 21, 4, 5]])
    for prior in (base, compiled):
        path = tmp_path / "prior.npz"
        digest = sd.save_symbolic_prior(path, prior)
        loaded = sd.load_symbolic_prior(path, digest)
        assert bb._prior_digest(loaded) == bb._prior_digest(prior)
        assert torch.equal(loaded(ids), prior(ids))
        payload = json.loads(bytes(loaded._meta_bytes.tolist()))
        assert payload["meta"] == prior.meta
        assert loaded._meta_bytes.dtype == torch.uint8
        with np.load(path, allow_pickle=False) as data:
            fields = dict(data)
        fields["meta"] = json.dumps(dict(prior.meta, train_sha256="tampered"))
        np.savez(path, **fields)
        seal(path)
        with pytest.raises(ValueError, match="metadata"):
            sd.load_symbolic_prior(path)


def test_causality_and_self_blindness(base, compiled):
    ids = torch.tensor([[21, 4, 0, 21, 6, 7, 21, 2, 13, 3, 21, 6]])
    for prior in (base, compiled):
        expected = prior(ids)
        if prior.meta["objective"] == "ar":
            changed = ids.clone()
            changed[:, 5:] = 3
            assert torch.equal(expected[:, :5], prior(changed)[:, :5])
        else:
            for site in (0, 3, -1):
                for value in (0, 1, 19, 20, 21):
                    changed = ids.clone()
                    changed[:, site] = value
                    assert torch.equal(expected[:, site], prior(changed)[:, site])
            changed = ids.clone()
            changed[:, 6] = 20
            torch.testing.assert_close(prior(changed)[:, 3], expected[:, 3], rtol=0, atol=0)
            assert not torch.equal(prior(ids.flip(1)).flip(1), expected)
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(expected.exp().sum(-1), torch.ones_like(expected[..., 0]))
        pad = torch.nn.functional.pad(ids, (0, 5), value=20)
        torch.testing.assert_close(prior(pad)[:, : ids.size(1)], expected, atol=1e-12, rtol=1e-12)


def test_packing_and_site_coverage(base, compiled):
    split = bb._split(["ACDEFGHIK", "MAGDE", "VV", "W", "CAT"])
    obj = base.meta["objective"]
    for prior in (base, compiled):
        expected = torch.full((split.total_tokens,), torch.nan, dtype=torch.double)
        for plan in plan_batches(split, 32):
            for mask in range(DISJOINT_PASSES) if obj == "mlm_15" else [None]:
                padded = make_batch(split, plan, obj, mask_pass=mask)
                packed = make_batch(split, plan, obj, mask_pass=mask, packed=True)
                z = prior(padded.input_ids)
                v = prior(packed.input_ids, packed=packed.packed)
                torch.testing.assert_close(z[padded.valid_mask], v, atol=1e-12, rtol=1e-12)
                idx = packed.loss_indices
                selected = prior(packed.input_ids, packed=packed.packed, loss_indices=idx)
                torch.testing.assert_close(v[idx], selected, atol=1e-12, rtol=1e-12)
                width = padded.input_ids.size(1)
                indices = padded.loss_indices
                flat = split.offsets[plan.indices[indices // width]] + indices % width
                assert expected[flat].isnan().all()
                expected[flat] = -selected.gather(1, packed.targets[idx, None]).flatten() / math.log(2)
        assert expected.isfinite().all()
        np.testing.assert_allclose(sd.evaluate_symbolic_prior_sites(prior, split), expected, rtol=1e-12)
        if obj == "mlm_15":
            assert sd.evaluate_symbolic_prior_mlm(prior, split)["L_bits"] == pytest.approx(
                float(expected.mean())
            )
        else:
            with pytest.raises(ValueError, match="MLM"):
                sd.evaluate_symbolic_prior_mlm_masked(prior, split)


def test_compiler_negative_paths(base, train):
    with pytest.raises(ValueError, match="AST digest"):
        sd.fit_compiled_circuit_prior(base, [dict(predicate_src="pos", canonical_ast_sha256="changed")], train)
    with pytest.raises(sd.CircuitFitError, match="Degenerate"):
        sd.fit_compiled_circuit_prior(base, ["0"], train)
    with pytest.raises(sd.CircuitFitError, match="threshold"):
        sd.fit_compiled_circuit_prior(base, ["hydro(-1) / 0"], train)
    with pytest.raises(ValueError, match="disjoint"):
        sd.select_and_fit_compiled_circuit_portfolio(base, ["pos"], train, train, train)


def test_compiler_uses_finite_tolerance_and_reports_fit_failure(train, base, monkeypatch):
    def stalled_fit(*args, options, **kwargs):
        assert options["ftol"] == 1e-12 and options["gtol"] == 1e-6
        return SimpleNamespace(success=False, message="line search failed")

    monkeypatch.setattr(sd, "minimize", stalled_fit)
    with pytest.raises(sd.CircuitFitError, match="line search failed"):
        sd.fit_compiled_circuit_prior(base, ["pos"], train)


def test_megascale_contexts(base, tmp_path):
    path = tmp_path / "panel.json.gz"
    domain = dict(
        wt_name="toy",
        stratum="de_novo_design",
        component_id=0,
        wildtype="ACDE",
        variants=[[i, a, b, i + j / 3] for i, a in enumerate("ACDE") for j, b in enumerate("KLM")],
    )
    with gzip.open(path, "wt") as f:
        json.dump(dict(domains=[domain]), f)
    inputs = []
    hook = base.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    try:
        result = sd.score_symbolic_prior_megascale(base, path, return_per_domain=True, bootstrap_draws=20)
    finally:
        hook.remove()
    assert result["de_novo_design"]["per_domain"][0]["wt_name"] == "toy"
    masks = torch.cat(inputs) == 21
    if base.meta["objective"] == "mlm_15":
        assert torch.equal(masks, torch.eye(4, dtype=torch.bool))
    else:
        assert masks[:, 0].all() and not masks[:, 1:].any()


def test_greedy_bic_recovers_nonlocal_rule():
    rows = np.random.default_rng(0).integers(20, size=(50, 18))
    for i in range(8, 18):
        rows[rows[:, i - 8] < 5, i] = 19
    train = bb._split(rows)
    base = sd.fit_symbolic_prior(train, "saturated_distilled_biophysics_ar")
    source = " + ".join(f"aa(-8, {a})" for a in range(5))
    result = sd.select_and_fit_compiled_circuit_portfolio(
        base,
        [source, source, "charge(-1)"],
        train.subset(np.arange(25)),
        train.subset(np.arange(25, 50)),
        train,
    )
    assert result.meta["n_free_params"] == 20
    assert result.meta["circuits"][0]["predicate_src"] == source
    assert (
        sd.evaluate_symbolic_prior_ar(result, train)["L_bits"]
        < sd.evaluate_symbolic_prior_ar(base, train)["L_bits"]
    )
