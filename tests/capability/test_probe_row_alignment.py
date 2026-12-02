"""Exercise synthetic probe routing and row alignment using only integer row IDs."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.capability.architectures import evaluation


ROWS = np.arange(7)
SITES = np.arange(26)
SAMPLED = np.array([0, 3, 6])
FOLDS = np.array([2, 0, 1])


def _hidden(rows: np.ndarray) -> np.ndarray:
    row_ids, sites = np.broadcast_arrays(rows[:, None], SITES)
    return np.stack([np.stack((row_ids, sites + offset), axis=-1) for offset in (0, 100)]).astype(np.float32)


@pytest.fixture
def probe_inputs(monkeypatch: pytest.MonkeyPatch) -> tuple[torch.nn.Module, evaluation.SyntheticPoolSlice]:
    def extract(_model: torch.nn.Module, sequences: np.ndarray, **_kwargs: Any) -> tuple[list[str], list[list[np.ndarray]]]:
        layers = _hidden(sequences[:, 0])
        return ["first", "last"], [list(seq_layers) for seq_layers in layers.transpose(1, 0, 2, 3)]

    monkeypatch.setattr(evaluation, "_unwrap_arch_model", lambda model: model)
    monkeypatch.setattr(evaluation, "extract_architecture_layer_taps", extract)
    sequences = np.broadcast_to(ROWS[:, None], (ROWS.size, SITES.size)).astype(np.uint8)
    pool = evaluation.SyntheticPoolSlice(
        pool_dir=Path("."), d_tokens=0, m_families=0,
        train_sequences=sequences[:0], train_eval_sequences=sequences[:0],
        unseen_homolog_sequences=sequences[:0], unseen_family_sequences=sequences,
        unseen_family_ids=np.array([80, 45, 80, 10, 15, 20, 30]),
        eval_bundle={}, manifest={},
    )
    return torch.nn.Linear(1, 1, device="cpu"), pool


@pytest.mark.parametrize("legacy", [False, True], ids=["packed-hops", "split-hops-legacy-rejected"])
def test_local_probes_use_sampled_rows(probe_inputs, monkeypatch: pytest.MonkeyPatch, legacy: bool) -> None:
    model, pool = probe_inputs
    y_base = ROWS[:, None] * SITES.size + SITES
    y_hops = y_base[:, :, None] + 200 * np.arange(3)
    burial = y_base / 200.0
    if legacy:
        pool.eval_bundle.update({f"hop{k + 1}_targets": y_hops[:, :, k] for k in range(3)})

        def run_legacy(_hidden_states, *, split, max_sequences, **_kwargs):
            pytest.fail("a legacy adapter must not run on non-prefix rows, even if it accepts **kwargs")

        pool.eval_suite = SimpleNamespace(run_layerwise_probes=run_legacy)
    else:
        pool.eval_bundle["multihop_targets"] = y_hops

    # Three long-range pairs encode distinct IDs using binary labels. Include a prefix-only
    # contact array in the legacy case: overlap must still be with sampled rows, not prefix features.
    ii, jj = np.array([0, 0, 1]), np.array([24, 25, 25])
    maps = np.zeros((5 if legacy else ROWS.size, SITES.size, SITES.size), dtype=np.uint8)
    pair_labels = (ROWS[:, None] >> np.arange(3)) & 1
    maps[:, ii, jj] = pair_labels[: len(maps)]
    pool.eval_bundle.update(burial_targets=burial, long_range_contacts=maps)
    contact_rows = SAMPLED[:2] if legacy else SAMPLED

    layers = _hidden(SAMPLED)
    seen_hops: list[tuple[int, int]] = []
    seen_regressions: list[tuple[str, int]] = []

    def assert_token_rows(x, fold_ids):
        tap = int(x[0, 1] // 100)
        np.testing.assert_array_equal(x, layers[tap].reshape(-1, 2))
        np.testing.assert_array_equal(fold_ids, np.repeat(FOLDS, SITES.size))
        return tap

    def classify(x, labels, fold_ids, *, n_folds, device):
        assert device.type == "cpu" and n_folds == 3
        tap = assert_token_rows(x, fold_ids)
        hop = int(labels[0] // 200)
        np.testing.assert_array_equal(labels, y_hops[SAMPLED, :, hop].reshape(-1))
        seen_hops.append((hop, tap))
        return {"accuracy": 1.0}

    def regress(x, labels, fold_ids, *, n_folds, device):
        assert device.type == "cpu" and n_folds == 3
        if x.shape[1] == 2:
            tap = assert_token_rows(x, fold_ids)
            np.testing.assert_array_equal(labels, burial[SAMPLED].reshape(-1))
            seen_regressions.append(("burial", tap))
        else:
            tap = int(x[0, 1] > 0)
            hidden = layers[tap, : len(contact_rows)]
            hi, hj = hidden[:, ii], hidden[:, jj]
            np.testing.assert_array_equal(x, np.concatenate((hi * hj, np.abs(hi - hj)), axis=-1).reshape(-1, 4))
            np.testing.assert_array_equal(labels, pair_labels[contact_rows].reshape(-1))
            np.testing.assert_array_equal(fold_ids, np.repeat(FOLDS[: len(contact_rows)], 3))
            seen_regressions.append(("contact", tap))
        return labels

    monkeypatch.setattr(evaluation, "_fit_oof_multiclass_or_binary_ridge", classify)
    monkeypatch.setattr(evaluation, "_fit_oof_ridge_per_group", regress)
    warning = pytest.warns(RuntimeWarning, match="sequence_indices.*subsampled rows") if legacy else nullcontext()
    with warning:
        results = evaluation.evaluate_synthetic_layerwise_probes(model, pool, objective="ar", max_probe_seqs=3)

    assert "official_suite_probes" not in results
    assert seen_hops == [(hop, tap) for hop in range(3) for tap in range(2)]
    assert seen_regressions == [(task, tap) for task in ("burial", "contact") for tap in range(2)]
    assert results["burial"]["r2_by_layer"] == [1.0, 1.0]
    assert results["long_range_contacts"]["auroc_by_layer"] == [1.0, 1.0]


@pytest.mark.parametrize("partial", [False, True], ids=["complete", "local-burial"])
def test_indexed_suite_never_reconcatenates_token_features(probe_inputs, monkeypatch: pytest.MonkeyPatch, partial: bool) -> None:
    model, pool = probe_inputs
    burial = (ROWS[:, None] + SITES) / 10.0
    pool.eval_bundle["burial_targets"] = burial
    metrics = [{"hop1_acc": 0.75, "long_range_contact_auroc": 0.5} for _ in range(2)]
    if not partial:
        for row in metrics:
            row["burial_r2"] = 0.25

    def run_suite(hidden_states, *, split, max_sequences, sequence_indices):
        assert split == "unseen_family" and max_sequences == ROWS.size
        np.testing.assert_array_equal(sequence_indices, SAMPLED)
        np.testing.assert_array_equal(hidden_states, _hidden(SAMPLED))
        return metrics

    def regress(x, labels, _fold_ids, **_kwargs):
        assert partial, "official burial must not fit a local regression"
        np.testing.assert_array_equal(x, _hidden(SAMPLED)[int(x[0, 1] // 100)].reshape(-1, 2))
        np.testing.assert_array_equal(labels, burial[SAMPLED].reshape(-1))
        return labels

    def reject_concat(*_args, **_kwargs):
        pytest.fail("token features are already stacked for the official suite")

    pool.eval_suite = SimpleNamespace(run_layerwise_probes=run_suite)
    numpy_view = SimpleNamespace(**vars(np))
    numpy_view.concatenate = reject_concat
    monkeypatch.setattr(evaluation, "np", numpy_view)
    monkeypatch.setattr(evaluation, "_fit_oof_ridge_per_group", regress)
    results = evaluation.evaluate_synthetic_layerwise_probes(model, pool, objective="ar", max_probe_seqs=3)
    assert results["official_suite_probes"] == metrics
    assert results["multihop"]["1_hop"]["accuracy_by_layer"] == [0.75, 0.75]
    assert results["burial"]["r2_by_layer"] == [1.0 if partial else 0.25] * 2


def test_legacy_suite_runs_on_full_split(probe_inputs) -> None:
    model, pool = probe_inputs

    def run_legacy(hidden_states, *, split):
        assert split == "unseen_family"
        np.testing.assert_array_equal(hidden_states, _hidden(ROWS))
        return {"burial_r2": [0.75, 0.5]}

    pool.eval_suite = SimpleNamespace(run_layerwise_probes=run_legacy)
    results = evaluation.evaluate_synthetic_layerwise_probes(model, pool, objective="ar")
    assert results["burial"]["r2_by_layer"] == [0.75, 0.5]


def test_suite_type_error_is_not_retried_without_indices(probe_inputs) -> None:
    model, pool = probe_inputs
    calls = []

    def run_suite(_hidden_states, *, split, max_sequences=None, sequence_indices=None):
        calls.append(sequence_indices)
        if sequence_indices is not None:
            raise TypeError("internal suite failure")
        return {"burial_r2": [0.75]}

    pool.eval_suite = SimpleNamespace(run_layerwise_probes=run_suite)
    with pytest.raises(TypeError, match="internal suite failure"):
        evaluation.evaluate_synthetic_layerwise_probes(model, pool, objective="ar", max_probe_seqs=3)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], SAMPLED)
