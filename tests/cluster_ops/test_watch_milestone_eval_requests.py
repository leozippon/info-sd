"""Tests for the milestone-evaluation watcher's reading of provenance and of unevaluated milestones (no network)."""
from __future__ import annotations

import base64
import calendar
import json
import time

import pytest

from scripts.cluster_ops import watch_milestone_eval_requests as watcher

BASE_ARGS = ["--run-dir", "r", "--assets-dir", "a", "--bundle", "b.tar", "--log", "/tmp/w.log"]
COMMIT = "455766fad90f353b68d7268925158de66c7e443f"
DIGEST = "43951f527c3069ad81686853c50261d12a98f01c024cf660fe4c071b9cbb9b60"


def marker(stem: str, track: str = "track_a_zero_leakage") -> dict:
    return {
        "schema": "infosd_milestone_eval_request",
        "run_id": "flagship_track_a",
        "track": track,
        "milestone_stem": stem,
        "checkpoint_relpath": f"checkpoints/{track}/{stem}.pt",
        "realized_tokens_seen": 25_051_042,
        "global_step": 246,
        "requested_utc": "2026-12-11T08:00:00+00:00",
    }


def listing(sealed: list[str], requests: list[dict]) -> str:
    lines = [f"{watcher.UPLOADS_TAG} -"]
    lines += [f"{watcher.SEALED_TAG} {name}" for name in sealed]
    for doc in requests:
        b64 = base64.b64encode(json.dumps(doc).encode()).decode()
        name = f"{doc['track']}_{doc['milestone_stem']}.eval_request.json"
        lines.append(f"{watcher.LISTING_TAG} {name} {b64} {DIGEST} -")
    lines.append(f"{watcher.LISTING_TAG}_END")
    return "\n".join(lines)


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


def test_a_sealed_milestone_with_its_request_leaves_nothing_unevaluated() -> None:
    stem = "ckpt_tok_025051042"
    requests, sealed, errors = watcher.parse_listing(
        listing([f"track_a_zero_leakage_{stem}"], [marker(stem)])
    )
    assert errors == []
    assert sealed == {f"track_a_zero_leakage_{stem}"}
    assert sealed - {r.eval_dirname for r in requests} == set()


def test_a_sealed_milestone_without_a_request_is_visible_as_unevaluated() -> None:
    """The trainer cannot report this: it launches the request command without examining its exit status."""
    lonely, paired = "ckpt_tok_050000000", "ckpt_tok_025051042"
    requests, sealed, _ = watcher.parse_listing(
        listing(
            [f"track_a_zero_leakage_{paired}", f"track_a_zero_leakage_{lonely}"],
            [marker(paired)],
        )
    )
    assert sealed - {r.eval_dirname for r in requests} == {f"track_a_zero_leakage_{lonely}"}


def test_a_gap_is_reported_only_once_it_outlives_the_measured_upload_latency() -> None:
    """A checkpoint always reaches storage before its request, so a fresh gap is the ordering, not a fault."""
    name, other = "track_a_zero_leakage_ckpt_tok_025051042", "track_a_zero_leakage_ckpt_tok_050000000"
    grace = watcher.UNEVALUATED_MILESTONE_GRACE_SEC

    overdue, seen = watcher.overdue_gaps({name}, {}, 1000.0)
    assert overdue == [], "a gap on first sight is the upload ordering"
    assert seen == {name: 1000.0}, "first sighting is remembered so the wait is measured from it"

    overdue, _ = watcher.overdue_gaps({name}, seen, 1000.0 + grace - 1)
    assert overdue == [], "a wait inside the grace is still the uploader's"

    overdue, _ = watcher.overdue_gaps({name}, seen, 1000.0 + grace)
    assert [n for n, _ in overdue] == [name], "a wait past the grace is a fault"
    assert overdue[0][1] == pytest.approx(grace), "the elapsed wait is reported so a reader can size it"

    overdue, seen = watcher.overdue_gaps(set(), seen, 1000.0 + grace)
    assert (overdue, seen) == ([], {}), "a gap closed by its request arriving is forgotten, not reported"


def test_each_milestone_gap_is_timed_from_its_own_first_sighting() -> None:
    """Milestones are 26 hours apart, so a later one must not inherit an earlier one's elapsed wait."""
    old, new = "track_a_zero_leakage_ckpt_tok_025051042", "track_a_zero_leakage_ckpt_tok_050000000"
    grace = watcher.UNEVALUATED_MILESTONE_GRACE_SEC
    overdue, _ = watcher.overdue_gaps({old, new}, {old: 0.0}, grace)
    assert [n for n, _ in overdue] == [old]


def test_the_grace_is_set_from_the_boundary_upload_rather_than_the_polling_interval() -> None:
    """68 GB of checkpoints at the measured 37.7 MB/s is about half an hour; the grace must clear it with margin."""
    boundary_upload_sec = 67.6e9 / 37.7e6
    assert watcher.UNEVALUATED_MILESTONE_GRACE_SEC > 2 * boundary_upload_sec
    assert watcher.UNEVALUATED_MILESTONE_GRACE_SEC < 26 * 3600, "a failure must be caught within one epoch"


def test_a_truncated_listing_is_refused_rather_than_read_as_a_run_with_no_milestones() -> None:
    text = listing(["track_a_zero_leakage_ckpt_tok_025051042"], []).rsplit("\n", 1)[0]
    with pytest.raises(watcher.ClusterError, match="truncated"):
        watcher.parse_listing(text)


def test_log_timestamps_are_utc_so_a_line_reads_against_a_receipt() -> None:
    """The hub runs on local time while every receipt records UTC, so a bare local stamp sits hours from its event."""
    stamp = watcher.utc_stamp()
    assert stamp.endswith("Z")
    # timegm reads the struct as UTC, so this is off by the hub's offset if the stamp were ever local time.
    assert abs(calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")) - time.time()) < 5


def test_without_all_key_a_milestone_is_evaluated_without_the_structure_stage() -> None:
    """The default preset omits `cath42`, so nothing at a milestone scores held-out structures.

    This is the state the flagship would have launched in. `Delta_cal` is computed pure-sequence only, so with
    `cath42` absent there is no structure-side generalization signal at any milestone at all.
    """
    args = watcher.parse_args(BASE_ARGS)
    assert args.all_key is False
    assert args.key_stems == ""
    assert "cath42" not in milestone_stages("standard")
    assert "cath42" in milestone_stages("key")


def test_all_key_evaluates_every_milestone_with_the_structure_stage() -> None:
    args = watcher.parse_args(BASE_ARGS + ["--all-key"])
    assert args.all_key is True
    # The flag must not require the per-stem list it overrides.
    assert args.key_stems == ""


def milestone_stages(preset: str) -> tuple[str, ...]:
    from src.infosd.panmodal_arena import milestone_eval

    return milestone_eval.PRESETS[preset]
