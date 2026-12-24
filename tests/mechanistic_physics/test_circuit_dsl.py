"""Offline invariants for train-time and held-out predicate execution."""

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import math

import numpy as np
import pytest
import torch

from src.infosd.capacity_scaling.explicit_priors import AA_PHYSICOCHEMICAL_5D as PHI
from src.infosd.core.amino_acids import AA20
from src.infosd.mechanistic_physics import circuit_dsl as dsl


def context(inputs, objective="mlm_15", **kwargs):
    return dsl.ObservableContext.from_input_ids(np.asarray(inputs), objective, **kwargs)


def evaluate(source, ctx):
    return dsl.compile_predicate(source, ctx.objective).eval_numpy(ctx)


def test_schema_canonicalization_and_context():
    source = "prod2(2 * same(-3,-5), hydro(-1))"
    predicate = dsl.compile_predicate(source, "ar")
    assert predicate.interaction_order == 3
    assert predicate == dsl.compile_predicate("  (" + source + ")  ", "ar")
    assert predicate.ast_sha256 == hashlib.sha256(predicate.canonical_src.encode()).hexdigest()
    assert len(bytes.fromhex(dsl.dsl_schema_sha256())) == 32
    assert "contrast" not in dsl.dsl_prompt("ar")
    assert "contrast" in dsl.dsl_prompt("mlm_15")
    ctx = context([[21, 0, 1]])
    with pytest.raises(FrozenInstanceError):
        ctx.objective = "ar"
    for key in ("targets", "assay", "logits", "activations"):
        with pytest.raises(TypeError):
            replace(ctx, **{key: np.ones((1, 3))})
    with pytest.raises(ValueError):
        predicate.eval_numpy(ctx)
    with pytest.raises(TypeError):
        predicate.eval_torch(ctx)
    with pytest.raises(ValueError):
        replace(ctx, scored_mask=np.ones((1, 3)))
    with pytest.raises(ValueError):
        evaluate("prior_ent()", ctx)
    with pytest.raises(ValueError):
        evaluate("prior_p(0)", ctx)


def test_reject_unsafe_or_out_of_domain_syntax():
    for source in (
        "targets",
        "input_ids",
        "pos[0]",
        "pos.foo",
        "ph(-1, j=1)",
        "abs(*[pos])",
        "pos**2",
        "pos%2",
        "pos//1",
        "pos if pos else 0",
        "pos and 2",
        "(lambda:1)()",
        "[x for x in pos]",
        "False",
        "1j",
        "1e1000",
        "-1000001",
        "'hi'",
        "None",
        "pos==0",
        "pos!=0",
        "0<pos<1",
        "pos # é",
        "0" * 2049,
        "x(",
        "min(0)",
        "n_ramp(7)",
        "ewma(2,0,4)",
        "ridge(1,5)",
        "hcross(5,4)",
        "aa(-1,-1)",
        "grp(-1,5)",
        "aa(-1,20)",
        "aa(-1,True)",
        "aa(-1,0.0)",
        "aa(-2+1,0)",
        "ph(-1,pos)",
        "hydro(-0)",
        "same(-1,-1)",
        "pair(-1,1,-1,2)",
        "salt(-1,-2)",
        "dipole(-2,3)",
        "wmean(0,-1,2)",
        "nmask(0,2)",
        "nobs(4,1)",
        "contrast(1,33)",
        "ccap_ctx(3)",
        "ncap_ctx(-1)",
        "ncap_ctx(30)",
        "ph(-33,0)",
        "seen(33)",
        "prod3(same(-1,-2),pos,charge(1))",
        "pair(-1,1,1,2)*salt(-2,2)",
        "where_gt(0,1,prod2(qprod(-1,1),same(-1,2)),1)",
        "not " * 10 + "pos",
        "max(max(max(ncap_ctx(-32),ncap_ctx(-28)),max(ncap_ctx(-24),ncap_ctx(-20))), seen(-1))",
        "+".join(["aa(-1,0)"] * 18),
    ):
        with pytest.raises(ValueError):
            dsl.compile_predicate(source, "mlm_15")
    for source in (
        "len",
        "cdist",
        "relpos",
        "c_ramp(4)",
        "hcross(0,4)",
        "hcross_perp(0,4)",
        "contrast(0,4)",
        "nmask(-2,-1)",
        "ewma(0,+1,4)",
        "groove(1,2)",
        "nobs(1,2)",
        "aa(0,0)",
        "ph(-49,2)",
        "hydro(1)",
        "where_gt(0,1,seen(1),0)",
        "ccap_ctx(-46)",
    ):
        with pytest.raises(ValueError):
            dsl.compile_predicate(source, "ar")


def test_true_residue_offsets_boundaries_and_missing_neighbors():
    ids = np.array([[21, 0, 1, 4, 20, 20], [21, 0, 2, 0, 6, 0]])
    ar = context(ids, "ar")
    np.testing.assert_array_equal(evaluate("aa(-1,0)", ar)[1], [0, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(evaluate("seen(-2)", ar)[0], [0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(evaluate("n_ramp(4)", ar)[0], [1, 0.75, 0.5, 0.25, 0, 0])
    np.testing.assert_array_equal(evaluate("cnt(0,-48,-1)", ar)[1], [0, 1, 1, 2, 2, 3])
    mlm = context([[0, 21, 1, 21, 2, 20]])
    np.testing.assert_array_equal(evaluate("seen(-1)", mlm), [[0, 1, 0, 1, 0, 0]])
    np.testing.assert_array_equal(evaluate("nmask(-3,-1)", mlm), [[0, 0, 1, 1, 2, 0]])
    np.testing.assert_array_equal(evaluate("nobs(-3,-1)", mlm), [[0, 1, 1, 2, 1, 0]])
    np.testing.assert_array_equal(evaluate("same(-1,1)", mlm), np.zeros((1, 6)))
    np.testing.assert_array_equal(evaluate("len + pos - 1 + cdist", mlm), [[8, 8, 8, 8, 8, 0]])
    np.testing.assert_array_equal(evaluate("relpos", mlm), [[0, 0.25, 0.5, 0.75, 1, 0]])
    assert evaluate("contrast(0,2)", mlm)[0, 0] == 0
    assert evaluate("contrast(0,2)", mlm)[0, 2] == PHI[2, 0] - PHI[0, 0]
    assert evaluate("frac(0,-3,-1)", mlm)[0, 3] == 0.5
    assert evaluate("cov(-3,-1)", mlm)[0, 3] == 2 / 3
    assert evaluate("wvar(0,-3,-1)", mlm)[0, 3] == pytest.approx(PHI[:2, 0].var())
    assert evaluate("wmean(0,-3,-1)", mlm)[0, 3] == PHI[:2, 0].mean()
    assert evaluate("pair(-2,0,2,2)", mlm)[0, 2] == 1
    assert [o for o, _ in dsl.iter_observable_tokens(mlm)][:4] == [-1, 1, -2, 2]


def test_chemistry_and_periodic_kernels():
    residues = "PDAAKADAP"
    row = [AA20.index(aa) for aa in residues]
    ctx = context([row])

    def at(src):
        return evaluate(src, ctx)[0, 4]

    assert at("ncap_ctx(-4)") == at("ccap_ctx(4)") == 1
    assert at("brk(-4)") == at("grp(4,4)") == at("grp(-2,0)") == 1
    assert at("salt(2,-2)") == 0
    assert at("same(-3,2)") == 1
    probes = context([[AA20.index(a) for a in "PDAAAKAP"]])
    assert evaluate("salt(-2,2)", probes)[0, 3] == 1
    assert evaluate("dipole(2,-2)", probes)[0, 3] == -1
    assert evaluate("dipole(-2,2)", probes)[0, 3] == 1
    assert at("qprod(-3,2)") == -(PHI[row[1], 1] ** 2)
    for direction in (-1, 1):
        offsets = np.arange(1, 5) * direction
        values = PHI[np.array(row)[4 + offsets], 0]
        weights = np.exp(-(abs(offsets) - 1) / 4)
        angle = np.radians(100 * offsets)
        for name, phase in (
            ("ewma", 1),
            ("hcos", np.cos(angle)),
            ("hsin", np.sin(angle)),
            ("scos", (-1.0) ** offsets),
        ):
            assert at(f"{name}(0,{direction},4)") == pytest.approx(
                np.average(values * phase, weights=weights)
            )
        for name, sign in (("ridge", 1), ("groove", -1)):
            expected = np.average(values, weights=weights * np.maximum(0, sign * np.cos(angle)))
            assert at(f"{name}({direction},4)") == pytest.approx(expected)
    assert at("hmom(0,1,4)") == pytest.approx(abs(np.mean(values * np.exp(1j * angle))))
    assert at("hcross(0,4)") == pytest.approx(at("hcos(0,-1,4)*hcos(0,1,4)+hsin(0,-1,4)*hsin(0,1,4)"))
    assert at("hcross_perp(0,4)") == pytest.approx(at("hcos(0,1,4)*hsin(0,-1,4)-hsin(0,1,4)*hcos(0,-1,4)"))


def test_entropy_ignores_missing_tokens_and_prior_is_optional():
    ids = [[21, 0, 1, 0, 21]]
    prior = np.zeros((1, 5, 20))
    prior[..., :2] = [0.25, 0.75]
    ctx = context(ids, prior_probs=prior)
    probs = (np.bincount([0, 1, 0], minlength=20) + 0.05) / 4
    assert evaluate("ent(-4,-1)", ctx)[0, 4] == pytest.approx(-sum(probs * np.log2(probs)))
    assert evaluate("gini(-4,-1)", ctx)[0, 4] == pytest.approx(1 - sum(probs**2))
    assert evaluate("ent(1,4)", ctx)[0, 4] == pytest.approx(math.log2(20))
    assert evaluate("prior_ent()", ctx)[0, 4] == pytest.approx(0.5 - 0.75 * math.log2(0.75))
    assert evaluate("prior_p(1)", ctx)[0, 4] == 0.75
    assert evaluate("prior_ent()", replace(ctx, prior_ent=np.ones((1, 5))))[0, 4] == 1


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_fp64_backend_and_layout_invariance(objective):
    rng = np.random.default_rng(17)
    ids = rng.integers(20, size=(3, 64), dtype=np.uint8)
    if objective == "ar":
        ids[:, 0] = 21
    else:
        ids[:, 2::4] = 21
    ids[1, 7:] = 20
    ids[2, 45:] = 20
    expressions = [
        "aa(-1,1) + grp(-2,2) + ph(-2,2) + seen(-3)",
        "hydro(-1) + charge(-2) + volume(-3) + polarity(-4) + turn(-5)",
        "wsum(3,-7,-1) + wmean(1,-12,-2) + ewma(3,-1,32)",
        "cnt(1,-9,-1) + frac(2,-7,-2) + nobs(-8,-2) + cov(-4,-1)",
        "n_ramp(32) + pos + same(-3,-1) + pair(-1,1,-2,3)",
        "prod2(hinge(hydro(-1),0.5), relu(1-pos)) + prod3(pos,turn(-1),volume(-2))",
        "sigmoid(1-pos) + silu(-pos) + where_gt(pos,2,pos,0)",
        "abs(min(pos,3)) + max(pos,3) + clip(pos,1,4) + tanh(pos)",
        "sq(sqrt_pos(pos-12)) + exp(-pos) + log(pos) + safe_div(1,pos)",
        "hcos(0,-1,4)+hsin(0,-1,8)+scos(2,-1,2)+hmom(4,-14,-1)",
        "ridge(-1,4)+groove(-1,16)+ridge_groove(-1,12)",
        "salt(-1,-4)+dipole(-2,-6)+qprod(-5,-1)",
        "brk(-1)+ncap_ctx(-4)+ccap_ctx(-2)",
        "ent(-8,-1)+gini(-8,-1)+wvar(1,-8,-1)",
        "(not (pos >= 3)) + (+pos < 1) + (pos > 4) + (pos <= 9)",
    ]
    if objective == "mlm_15":
        expressions.extend(
            [
                "len+relpos+cdist+c_ramp(8)",
                "hcross(0,8)+hcross_perp(2,4)",
                "contrast(1,32)+ewma(3,1,16)+nmask(1,16)",
            ]
        )
    else:
        expressions.append("wmean(0,-48,-1)+hydro(-48)")
    ctx = context(ids, objective)
    torch_ctx = dsl.ObservableContext.from_input_ids(torch.tensor(ids), objective)
    padded = context(np.pad(ids[::-1], ((0, 0), (0, 17)), constant_values=20), objective)
    for source in expressions:
        predicate = dsl.compile_predicate(source, objective)
        expected = predicate.eval_numpy(ctx)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = predicate.eval_torch(torch_ctx)
        assert expected.dtype == np.float64 and actual.dtype == torch.float64
        assert not expected[ids == 20].any()
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(predicate.eval_numpy(padded)[::-1, :64], expected)


def test_ar_causality_and_mlm_self_blindness():
    ids = np.random.default_rng(11).integers(20, size=(22, 57))
    ids[:, 0] = 21
    ar = context(ids, "ar")
    src = "hsin(0,-1,8) + ent(-48,-1) + n_ramp(4) + ccap_ctx(-1)"
    mutated = ids.copy()
    mutated[:, 14:] = 20
    np.testing.assert_array_equal(evaluate(src, ar)[:, :14], evaluate(src, context(mutated, "ar"))[:, :14])
    masked = np.tile(ids[0], (22, 1))
    masked[:, ::7] = 21
    mlm = context(masked, scored_mask=masked == 21)
    src = "hcross(0,4) + nmask(-3,-1) + c_ramp(32) + same(-1,1) + wmean(2,1,32)"
    for t in (0, 21, 56):
        mutated = masked.copy()
        mutated[:, t] = np.arange(22)
        np.testing.assert_array_equal(
            evaluate(src, mlm)[:, t], evaluate(src, replace(mlm, input_ids=mutated))[:, t]
        )


def test_total_arithmetic_and_scored_diagnostics():
    ctx = context([[0, 21, 2, 20]])
    for src, expected in (
        ("2 / -0.", -1e9),
        ("safe_div(2,0)", 1e9),
        ("log(-1)", math.log(1e-12)),
        ("exp(-100)", math.exp(-40)),
        ("sqrt_pos(-2)", 0),
        ("exp(100)-1", 1e9 - 1),
        ("1000000 * 1000000 / 2", 5e8),
        ("silu(-100000)", 0),
    ):
        assert evaluate(src, ctx)[0, 0] == pytest.approx(expected, abs=1e-25)
    predicate = dsl.compile_predicate("2/pos", "mlm_15")
    rates = {}
    predicate.eval_numpy(ctx, diagnostics=rates)
    assert rates == dict(saturation_frac=1 / 3, small_denom_frac=1 / 3)
    with pytest.raises(ValueError, match="numeric"):
        predicate.eval_numpy(ctx, training=True)
    with pytest.raises(ValueError, match="degenerate"):
        dsl.compile_predicate("1", "mlm_15").eval_numpy(ctx, training=True)
    selected = replace(ctx, scored_mask=np.array([[False, True, True, False]]))
    predicate.eval_numpy(selected, diagnostics=rates, training=True)
    assert not any(rates.values())


def test_link_cluster_cv_exact_hex_and_validation_selection():
    x = np.linspace(-3, 3, 1600).reshape(16, 100)
    ids = np.arange(len(x))
    y = 3 - 2 * np.maximum(-x, 0)
    val = np.linspace(-5, 5, 250)
    affine, hinge = dsl.fit_link_candidates(x, y, ids)
    assert hinge.link_type == "hinge" and hinge.s == -1 and abs(hinge.c) < 1e-12
    assert affine.a == pytest.approx(np.mean((x - x.mean()) / x.std() * (y - y.mean())) / 1.0001)
    assert dsl.fit_calibrated_link(x, y, ids, val, 3 - 2 * np.maximum(-val, 0)) == hinge
    assert dsl.fit_calibrated_link(x, y, ids, val, affine.predict(val)) == affine
    assert dsl.fit_calibrated_link(x, y, ids) == affine
    assert dsl.fit_link_candidates(x, y, ids % 3)[1] is None
    assert dsl.fit_link_candidates(x[:4], y[:4], ids[:4])[1] is None
    assert affine.predict(np.array([1e9]))[0] == 8 * affine.a + affine.b
    for link in affine, hinge:
        data = json.loads(json.dumps(link.to_dict()))
        assert data["a"] == link.a.hex()
        assert dsl.CalibratedLink.from_dict(data) == link
        np.testing.assert_array_equal(link.predict(torch.tensor(val)).numpy(), link.predict(val))
    for data in (np.ones_like(x), 2 + 1e-10 * x, x * np.nan):
        with pytest.raises(ValueError):
            dsl.fit_calibrated_link(data, y, ids)
