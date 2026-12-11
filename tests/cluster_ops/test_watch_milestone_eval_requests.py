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


def headroom_listing(telemetry: list[dict] | None, staging: list[dict] | None) -> str:
    """A listing carrying only the two headroom readings, encoded as the remote shell encodes them."""

    def enc(records: list[dict] | None) -> str:
        if records is None:
            return "-"
        body = "".join(json.dumps(r) + "\n" for r in records)
        return base64.b64encode(body.encode("utf-8")).decode("ascii")

    return (
        f"{watcher.HEADROOM_TAG} telemetry {enc(telemetry)}\n"
        f"{watcher.HEADROOM_TAG} staging {enc(staging)}\n"
    )


def test_headroom_is_read_from_the_latest_telemetry_and_the_largest_plan() -> None:
    # Shared memory is the most recent reading; the plan to cover is the largest ever staged, not the last,
    # because an epoch boundary can stage a bigger plan than the one currently resident.
    text = headroom_listing(
        telemetry=[{"Shmem_gib": 120.5}, {"Shmem_gib": 300.5}],
        staging=[{"bytes_verified": 40 * 2**30}, {"bytes_verified": 100 * 2**30}, {"bytes_verified": 60 * 2**30}],
    )
    h = watcher.parse_headroom(text, 480.0)
    assert h.shmem_gib == pytest.approx(300.5)
    assert h.largest_plan_gib == pytest.approx(100.0)
    assert h.free_gib == pytest.approx(179.5)
    assert h.alert() is None
    assert "free 179.5 GiB" in h.describe() and "largest staged plan 100.0 GiB" in h.describe()


def test_headroom_alerts_when_the_free_space_is_below_the_largest_plan() -> None:
    text = headroom_listing(
        telemetry=[{"Shmem_gib": 400.0}],
        staging=[{"bytes_verified": 100 * 2**30}],
    )
    h = watcher.parse_headroom(text, 480.0)
    assert h.free_gib == pytest.approx(80.0)
    alert = h.alert()
    assert alert is not None and alert.startswith("ALERT headroom")
    assert "80.0 GiB free" in alert and "100.0 GiB" in alert


def test_headroom_reports_an_unknown_reading_as_unknown_and_never_as_sufficient() -> None:
    # Before the run writes telemetry there is nothing to judge, and that is not an alert.
    not_started = watcher.parse_headroom(headroom_listing(None, None), 480.0)
    assert not_started.shmem_gib is None and not_started.free_gib is None
    assert not_started.alert() is None
    assert "no telemetry yet" in not_started.describe()

    # But shared memory in use with no staging record is a gap that hides the threshold, so it is raised
    # rather than passed over: the whole point is that free space alone cannot say whether it is enough.
    no_plan = watcher.parse_headroom(headroom_listing([{"Shmem_gib": 470.0}], None), 480.0)
    assert no_plan.largest_plan_gib is None
    assert no_plan.alert() is not None and "cannot be judged" in no_plan.alert()
    assert "no staging record yet" in no_plan.describe()


def test_the_shared_memory_total_is_an_argument_and_is_printed_at_startup() -> None:
    # Reporting headroom against the wrong total reads as a measurement, so the total is stated, not assumed.
    assert watcher.parse_args(BASE_ARGS).shm_size_gib == pytest.approx(watcher.DEFAULT_SHM_SIZE_GIB)
    assert watcher.parse_args(BASE_ARGS + ["--shm-size-gib", "240"]).shm_size_gib == pytest.approx(240.0)
    # The same reading is below the plan on a smaller node and above it on a larger one.
    text = headroom_listing([{"Shmem_gib": 180.0}], [{"bytes_verified": 100 * 2**30}])
    assert watcher.parse_headroom(text, 480.0).alert() is None
    assert watcher.parse_headroom(text, 240.0).alert() is not None


def test_the_listing_script_asks_for_both_headroom_readings() -> None:
    script = watcher.listing_script("/storage/run")
    assert f"echo {watcher.HEADROOM_TAG} telemetry" in script
    assert f"echo {watcher.HEADROOM_TAG} staging" in script
    assert "/storage/run/logs/node0_telemetry.jsonl" in script
    assert "/storage/run/logs/node0_shard_staging.jsonl" in script
    # The telemetry file grows for the life of the run, so only its tail is transferred.
    assert "tail -n 1 /storage/run/logs/node0_telemetry.jsonl" in script
