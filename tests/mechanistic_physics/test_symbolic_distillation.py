import math

import numpy as np
import pytest
import torch
from src.infosd.capacity_scaling.backbones import build_backbone
from src.infosd.capacity_scaling.data import make_batch, plan_batches
from src.infosd.capacity_scaling.explicit_priors import fit_local_biophysics_prior
from src.infosd.mechanistic_physics import backbone_dissection as b, symbolic_distillation as s


@pytest.fixture(scope="module")
def train():
    return b._split(np.random.default_rng(8).integers(20, size=(18, 8)))


@pytest.fixture(scope="module")
def distilled(train):
    return s.fit_symbolic_prior(train)


def test_feature_gradient():
    ids = torch.tensor([[21, 2, 3, 3, 3, 3, 6, 8, 7, 1, 2, 8, 9]])
    pi = torch.ones(20, dtype=torch.double) / 20
    phi = pi.new_tensor(s.AA_PHYSICOCHEMICAL_5D)
    feats = tuple(f[0] for f in s._features(ids, "saturated_distilled_biophysics", pi))
    blocks = [(feats, pi.log(), torch.arange(ids.size(1)))]
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.01, sum(s._sizes(feats)))

    def obj(w):
        return s._objective(w, blocks, phi, ids.size(1))

    _, grad = obj(w)
    for direction in rng.normal(size=(5, len(w))):
        h = 1e-6
        numeric = (obj(w + h * direction)[0] - obj(w - h * direction)[0]) / (2 * h)
        assert numeric == pytest.approx(grad @ direction, abs=2e-7)


def test_frozen_contract_and_packing(train, distilled):
    assert not list(distilled.parameters())
    plan = plan_batches(train, 128)[0]
    padded = make_batch(train, plan, "ar")
    packed = make_batch(train, plan, "ar", packed=True)
    a = distilled(padded.input_ids)[padded.valid_mask]
    inputs = packed.input_ids.clone()
    z = distilled(inputs, packed=packed.packed)
    torch.testing.assert_close(a, z)
    inputs[:8] = 0
    torch.testing.assert_close(z[8:], distilled(inputs, packed=packed.packed)[8:])
    selected = torch.tensor([1, 4, 7, 9])
    torch.testing.assert_close(
        distilled(packed.input_ids, packed=packed.packed, loss_indices=selected), z[selected]
    )
    ids = torch.tensor([[21, 1, 2, 4, 8, 9, 6], [21, 1, 2, 4, 3, 20, 20]])
    scores = distilled(ids)
    torch.testing.assert_close(scores[0, :4], scores[1, :4])
    torch.testing.assert_close(distilled(ids[:1, :4]), scores[:1, :4])
    m = build_backbone("dense_transformer", "p0056k", "ar")
    m.set_base_prior(distilled)
    raw, base = m(ids, return_base_offset=True)
    torch.testing.assert_close(m(ids), raw + base)
    assert all("base_prior" not in name for name in m.state_dict())


def test_seal(distilled, tmp_path):
    path = tmp_path / "prior.npz"
    digest = s.save_symbolic_prior(path, distilled)
    loaded = s.load_symbolic_prior(path, digest)
    ids = torch.tensor([[21, 2, 8, 9]])
    torch.testing.assert_close(distilled(ids), loaded(ids))
    with pytest.raises(ValueError):
        s.load_symbolic_prior(path, "wrong")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        s.load_symbolic_prior(path)


def test_dirichlet_exchangeability(train):
    prior = s.fit_symbolic_prior(train, "dirichlet")
    x = torch.tensor([2, 3, 2, 7, 6, 3, 5])
    y = x.clone()
    y[0] = 7

    def ll(sequence):
        ids = torch.tensor([21, *sequence[:-1]])[None]
        return prior(ids)[0, torch.arange(len(sequence)), sequence].sum()

    delta = prior.mutation_delta(torch.bincount(x, minlength=20), 2, 7)
    torch.testing.assert_close(ll(y) - ll(x), delta, atol=1e-12, rtol=0)
    torch.testing.assert_close(ll(x), ll(x.flip(0)))


def test_ladder_and_train_only(train, tmp_path):
    test = b._split(["ACDE", "AAAA", "DDD"])
    path = tmp_path / "distilled.npz"
    rows = s.fit_symbolic_distillation_ladder(
        train, {"F": test}, neural_refs={"F": {"p0056k": 4.0}}, artifact_path=path
    )
    assert set(rows) == set(s._FAMILIES)
    assert rows["unigram"]["n_free_params"] == 19
    assert rows["local_biophysics"]["n_free_params"] == 415
    assert rows["unigram"]["eval"]["F"]["c_56"] == 0
    for row in rows.values():
        assert math.isfinite(row["eval"]["F"]["L_mlm_bits"])
        assert row["bic_bits"] == pytest.approx(
            row["n_free_params"] * math.log2(train.total_tokens) / (2 * train.total_tokens)
        )
    local = fit_local_biophysics_prior(train)
    assert rows["local_biophysics"]["eval"]["F"]["L_bits"] == pytest.approx(
        s.evaluate_symbolic_prior_ar(local, test)["L_bits"]
    )
    prior = s.load_symbolic_prior(path)
    torch.testing.assert_close(local.log_q_table, prior.log_q_table)


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_checkpoint_roundtrip(tmp_path, objective):
    rng = np.random.default_rng(0)

    def toy(n):
        return b._split(rng.integers(3, size=(n, 8)))

    train = toy(96)
    folds = [toy(4) for _ in range(3)]
    prior = fit_local_biophysics_prior(train) if objective == "ar" else None
    path = tmp_path / "small.final.pt"
    m, meta = s.train_residual_backbone(
        train,
        folds,
        rung="p0056k",
        objective=objective,
        device="cpu",
        max_steps=1,
        save_path=path,
        base_prior=prior,
    )
    assert set(torch.load(path, weights_only=True)) == b._FINAL
    loaded, metadata = b.load_final_checkpoint(path, base_prior=prior)
    assert metadata["temperature"] == meta["temperature"]
    ids = torch.tensor([[21, 3, 2, 1]])
    torch.testing.assert_close(m(ids), loaded(ids))
    if prior:
        with pytest.raises(ValueError):
            b.load_final_checkpoint(path)
    else:
        with pytest.raises(ValueError):
            b.load_final_checkpoint(path, base_prior=fit_local_biophysics_prior(train))
    torch.save({"model": {}}, path)
    with pytest.raises(ValueError):
        b.load_final_checkpoint(path)
