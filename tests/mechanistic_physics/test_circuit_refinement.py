"""Offline regression tests for relay feedback and frozen event scoring."""

import json

import numpy as np
import pytest

from src.infosd.core.amino_acids import AA20
from src.infosd.mechanistic_physics import _circuit_refinement as refinement
from src.infosd.mechanistic_physics import circuit_statistics
from src.infosd.mechanistic_physics._circuit_controls import PLANTED_RULES, planted_values


def _spec(rule):
    ids = np.full((40, 25), AA20.index("C"))
    ids[:, 0] = 21
    ids[:, 1:3] = AA20.index("A")
    ids[:30, 3] = AA20.index("D")
    ids[:30, 6] = AA20.index("K")
    y = planted_values(rule, ids).ravel()
    grid = np.linspace(-1, 1, 5)
    bundle = dict(
        input_ids=ids,
        scored_mask=ids != 20,
        y=y,
        clean_loss=np.zeros_like(y),
        loss_grid=grid,
        loss_values=(y[:, None] - grid) ** 2,
    )
    parts = {
        key: dict(bundle, cluster_ids=np.arange(len(ids)) + i * len(ids))
        for i, key in enumerate(("fit", "val", "select"))
    }
    return dict(objective="ar", dossier=refinement.build_circuit_dossier(bundle), **parts)


def _response(*sources):
    return json.dumps(
        dict(
            candidates=[
                dict(predicate_src=src, edit_predictions=dict.fromkeys(refinement.EDIT_NAMES, 0))
                for src in sources
            ]
        )
    )


@pytest.mark.parametrize(("rule", "frequency"), [("bigram", 0.08), ("salt_bridge", 0.03)])
def test_sparse_indicator_eligibility_and_committed_skill(rule, frequency):
    spec = _spec(rule)
    y = spec["fit"]["y"]
    assert y.mean() == frequency

    class Oracle:
        last_model = "oracle"

        def chat_completion(self, messages):
            return _response(PLANTED_RULES[rule][1])

    (record,) = refinement.run_three_round_refinement([spec], Oracle())
    assert record["eligible"] and record["unit_regime"] == "sparse"
    assert record["trace"][0]["model"] == "oracle"
    threshold = float.fromhex(record["event_threshold_hex"])
    center = float.fromhex(record["event_center_hex"])
    assert (center, threshold) == (0.0, 0.5)
    for name in ("fit_metrics", "val_metrics", "select_metrics"):
        metrics = record[name]
        assert metrics["skill"] >= 0.99 and metrics["mcc"] == metrics["f1"] == 1.0

    for pred, expected in (
        (y, 1.0),
        (y * threshold, 1.0),
        (y * 0, 0.0),
        (np.full_like(y, frequency), 0.0),
        (np.ones_like(y), 0.0),
    ):
        scores = refinement._metrics({}, y, pred, frequency, threshold, center, True)
        assert scores["f1"] == scores["mcc"] == expected
        measured = dict(
            cluster_ids=np.repeat(spec["fit"]["cluster_ids"], 25),
            y=y,
            pred=pred,
            clean=np.zeros_like(y),
            abl_mean=(y - frequency) ** 2,
            repl=(y - pred) ** 2,
        )
        report = circuit_statistics.adjudicate_committed_circuit(
            measured, event_center=center, event_threshold=threshold, draws=99
        )
        assert report["skill"] == expected


def test_zero_quantile_falls_back_to_dense_through_selection():
    spec = _spec("salt_bridge")
    for part in ("fit", "val", "select"):
        # Three observed levels, with more than 95 percent at the median.
        spec[part]["y"] = spec[part]["y"].copy()
        spec[part]["y"][6] = 2

    class Oracle:
        def chat_completion(self, messages):
            return _response("salt(-1,-4)")

    (record,) = refinement.run_three_round_refinement([spec], Oracle())
    assert record["unit_regime"] == "dense"
    assert record["select_metrics"]["skill"] == record["select_metrics"]["r2"] > 0.95
    y = spec["select"]["y"]
    zeros = np.zeros_like(y)
    measured = dict(cluster_ids=np.arange(len(y)) % 10, y=y, pred=y, clean=zeros, abl_mean=y, repl=zeros)
    assert (
        circuit_statistics.adjudicate_committed_circuit(measured, event_threshold=0, draws=19)["skill"] == 1.0
    )


def test_event_rule_handles_rounding_and_inclusive_continuous_quantiles():
    y = np.array([2.0, 2.0 + 1e-10, 2.0, 4.0])
    assert refinement.event_rule(y, True) == (2.0, 1.0, True)
    y = np.repeat([0.0, 1.0, 2.0], [90, 8, 2])
    center, threshold, sparse = refinement.event_rule(y, True)
    assert (center, threshold, sparse) == (0.0, 1.0, True)
    scores = refinement._metrics({}, y, np.minimum(y, 1.0), y.mean(), threshold, center, sparse)
    assert scores["skill"] == 1.0


def test_retry_and_candidate_errors_remain_aligned():
    requests = []

    class Relay:
        def chat_completion(self, messages):
            requests.append(list(messages))
            self.last_model = "fallback" if len(requests) > 1 else "initial"
            if len(requests) == 1:
                return "missing JSON"
            if len(requests) == 2:
                return _response("aa(0,0)", "1")
            return _response("aa(-1,0)", "pos")

    (record,) = refinement.run_three_round_refinement([_spec("bigram")], Relay())
    assert "Expected a valid JSON object" in requests[1][-1]["content"]
    history = json.loads(requests[2][-2]["content"])["candidates"]
    feedback = json.loads(requests[2][-1]["content"])["feedback"]
    assert [c["predicate_src"] for c in history] == ["aa(0,0)", "1"]
    assert len(feedback) == len(history)
    assert "Offset" in feedback[0]["error"] and "degenerate" in feedback[1]["error"]
    assert record["eligible"]
    for turn in record["trace"]:
        assert turn["model"] == "fallback"
        assert len(turn["feedback"]) == len(turn["candidates"])


def test_objective_specific_system_prompt():
    edits = set(refinement.EDIT_NAMES)
    causal = refinement._system_prompt("ar", edits)
    assert "-48..-1" in causal and "mask_future" not in causal and "contrast(" not in causal
    edits.update(("mask_past", "mask_future"))
    masked = refinement._system_prompt("mlm_15", edits)
    assert "-32..-1, +1..+32" in masked and "future minus past" in masked
    assert all(name in masked for name in edits)
    for text in ("o = j - t", "lo <= hi", "pair_summaries", "hcos(j,-1,12)", "quadrants", "attention"):
        assert text in causal and text in masked
