"""Offline tests for frozen artifacts, train-only workers and fold provenance."""

import json
import sys

import numpy as np
import pytest

from scripts.mechanistic_physics import prepare_circuit_dossiers as prepare

study = prepare.study


def test_fold_local_clusters_preserve_within_fold_membership():
    left, right = study.toy_split(0, 3), study.toy_split(1, 2)
    left.cluster_ids = np.array(["singleton", "singleton", "other"])
    right.cluster_ids = np.array(["singleton", "third"])
    assert study.join([left, right]).cluster_ids.tolist() == [
        "fold0:singleton", "fold0:singleton", "fold0:other", "fold1:singleton", "fold1:third",
    ]
    right.cluster_ids[0] = "unique"
    np.testing.assert_array_equal(
        study.join([left, right]).cluster_ids, np.r_[left.cluster_ids, right.cluster_ids]
    )


def test_cache_release_and_ar_replication_gate(monkeypatch, tmp_path):
    split = study.toy_split(0, 2)
    calls = []

    def prepare_prior(train, name, work, device, digest):
        calls.append(name)
        return None, digest

    monkeypatch.setattr(prepare, "prepare_prior", prepare_prior)
    monkeypatch.setattr(prepare.gc, "collect", lambda: calls.append("collect"))
    monkeypatch.setattr(prepare.torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    files = {f"F_struct_{i}": study.CONFIG for i in range(3)}
    monkeypatch.setattr(study, "evaluation_files", lambda _: files)
    monkeypatch.setattr(prepare, "load_archive", lambda _: split)
    score = dict(L_bits=3.97384678602386 - 4.9e-6)
    monkeypatch.setattr(prepare.sd, "evaluate_symbolic_prior_ar", lambda *a, **kw: score)
    prepare.prepare_bases(split, {}, tmp_path, "cuda", False)
    assert calls[-4:] == [study.BASES["ar"], "collect", "empty_cache", study.BASES["mlm_15"]]
    for score["L_bits"] in (3.97384678602386 + 5.1e-6, np.nan):
        with pytest.raises(ArithmeticError, match="replication"):
            prepare.prepare_bases(split, {}, tmp_path, "cpu", False)


def test_filtered_worker_and_frozen_prior_reuse(tmp_path, monkeypatch):
    train = study.toy_split(0, 16)
    monkeypatch.setattr(study, "train_panel", lambda *args: train)
    argv = ["prepare", "--work-dir", str(tmp_path), "--smoke-cpu", "--train-filter"]
    monkeypatch.setattr(sys, "argv", [*argv, "mlm_15:unknown"])
    with pytest.raises(SystemExit):
        prepare.main()
    monkeypatch.setattr(sys, "argv", [*argv, "mlm_15:p0056k"])
    prepare.main()
    assert not (tmp_path / "preparation.json").exists()
    checkpoint, = (tmp_path / "checkpoints").rglob("*.final.pt")
    assert checkpoint.parent.parent.name == study.BASES["mlm_15"]
    assert prepare.valid_receipt(checkpoint)
    config = json.loads(study.CONFIG.read_text())
    priors, hashes, _ = prepare.prepare_bases(train, config, tmp_path, "cpu", True)

    def no_refit(*args, **kwargs):
        pytest.fail("Reloading a frozen artifact must not fit a new prior")

    monkeypatch.setattr(prepare.sd, "fit_symbolic_prior", no_refit)
    restored = study.load_priors(tmp_path, train, hashes, "cpu")
    for arm in ("unigram", "local_biophysics"):
        assert prepare.bb._prior_digest(restored[arm]) == prepare.bb._prior_digest(priors[arm])
        with pytest.raises(ValueError, match="checksum"):
            study.load_priors(tmp_path, train, {**hashes, arm: "wrong"}, "cpu")
    specs, models = prepare.model_roster(config, tmp_path, train, restored, "cpu", True, False)
    assert not any(s["arm"] == "unigram" for s in specs.values())
    assert all(s["selection_tier"] == "T_pilot" for s in specs.values() if s["arm"] != "random")
    monkeypatch.setattr(prepare.sd, "train_residual_backbone", no_refit)
    prepare.main()

    specs = {key: spec for key, spec in specs.items() if spec["objective"] == "mlm_15"}
    selected = {key: models[key] for key in specs}
    _, metrics = prepare.rank_units(selected, specs, {"structural": [train]}, 1, True, priors["unigram"])
    (key, row), = metrics.items()
    raw = "structural_baseline_mlm_15_p0056k_0"

    def attribution(name):
        model, tau = selected[name]
        return prepare.bb.bit_rooted_relp_attribution(model, train, temperature=tau, max_seqs=None)

    baseline, full = attribution(raw), attribution(key)
    unigram_loss = prepare.evaluate_frozen_base_prior(priors["unigram"], train)
    assert row["kappa_mlm"] == pytest.approx(
        1 - full["total_bit_gain"] / (unigram_loss - baseline["L_cal"])
    )
    assert row["kappa_vs_unigram_mlm"] == pytest.approx(
        1 - (baseline["L_cal"] - full["L_cal"]) / (unigram_loss - full["L_base"])
    )
