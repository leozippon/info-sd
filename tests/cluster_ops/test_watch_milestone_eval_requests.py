"""Tests for the milestone-evaluation watcher's reading of a run's training provenance (no network)."""
from __future__ import annotations

from scripts.cluster_ops import watch_milestone_eval_requests as watcher

COMMIT = "455766fad90f353b68d7268925158de66c7e443f"


def summary(**checkpoint: object) -> dict:
    return {"schema": "milestone_summary", "status": "complete", "checkpoint": dict(checkpoint)}


def test_a_resolved_commit_is_read_from_the_milestone_summary() -> None:
    assert watcher.training_commit(summary(training_git_commit=COMMIT)) == COMMIT


def test_a_run_whose_bundle_resolved_no_commit_is_reported_rather_than_recorded() -> None:
    """A bundle without its staged `.git_provenance.json` stamps every record with this and nothing objects."""
    assert watcher.training_commit(summary(training_git_commit=watcher.UNRESOLVED_GIT_COMMIT)) is None


def test_a_summary_missing_the_field_entirely_is_not_mistaken_for_a_resolved_commit() -> None:
    assert watcher.training_commit(summary()) is None
    assert watcher.training_commit({"status": "complete"}) is None
    assert watcher.training_commit(summary(training_git_commit="")) is None
    assert watcher.training_commit(summary(training_git_commit=None)) is None
