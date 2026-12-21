"""Lease renewal and fault isolation with CPU-only workers."""

from contextlib import suppress
import multiprocessing as mp
import os
from pathlib import Path
import signal
import threading
import time

import pytest

from scripts.capacity_scaling import run_spot_queue as queue
from src.infosd.core.io import write_json_with_sha256


def test_heartbeat_recovers_from_transient_io_errors(tmp_path, monkeypatch):
    renewed = threading.Event()
    utime = os.utime
    attempts = 0

    def flaky_utime(fd):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise OSError("transient NFS error")
        utime(fd)
        renewed.set()

    monkeypatch.setattr(queue.os, "utime", flaky_utime)
    lease = queue.acquire_lease(tmp_path / "task.lease", 0.3)
    try:
        assert renewed.wait(5)
        assert attempts >= 3 and lease.error is None and lease.thread.is_alive()
    finally:
        lease.release()
    assert not lease.path.exists()


def test_heartbeat_does_not_retry_or_remove_replacement(tmp_path, monkeypatch):
    renew = queue.Lease._renew
    mismatches = []

    def observe(lease):
        owned = renew(lease)
        if not owned:
            mismatches.append(lease.path)
        return owned

    monkeypatch.setattr(queue.Lease, "_renew", observe)
    path = tmp_path / "task.lease"
    lease = queue.acquire_lease(path, 0.3)
    try:
        replacement = tmp_path / "replacement"
        replacement.write_text("new owner")
        replacement.replace(path)
        lease.thread.join(5)
        assert mismatches == [path] and "ownership changed" in str(lease.error)
    finally:
        lease.release()
    assert path.read_text() == "new owner"


def _lease_worker(task, devices, slot):
    os.setsid()
    path = Path(task["output_path"])
    if path.stem == "lost":
        assert task["sibling_ready"].wait(60)
        marker = path.with_suffix(".running")
        terminated = path.with_suffix(".terminated")

        def terminate(*_):
            marker.unlink()
            # The first worker cooperates. Its replacement ignores SIGTERM.
            if not terminated.exists():
                terminated.touch()
                raise SystemExit(0)

        signal.signal(signal.SIGTERM, terminate)
        marker.touch()
        time.sleep(60)
        raise AssertionError("Worker outlived its lease")
    if path.stem == "sibling":
        task["sibling_ready"].set()
        assert task["next_ready"].wait(60)
    else:
        task["next_ready"].set()
    write_json_with_sha256(path, {"complete": True})


def test_queue_terminates_only_worker_with_failed_lease(tmp_path, monkeypatch, capsys):
    renew = queue.Lease._renew
    attempts = []

    def fail_one(lease):
        if lease.path.name == "lost.json.lease" and (tmp_path / "lost.running").exists():
            attempts.append(lease.path)
            raise OSError("persistent NFS error")
        return renew(lease)

    monkeypatch.setattr(queue.Lease, "_renew", fail_one)
    monkeypatch.setattr(queue, "_worker", _lease_worker)
    monkeypatch.setattr(queue, "WORKER_GRACE_SEC", 1.0)
    monkeypatch.setattr(queue, "physical_devices", lambda devices: devices)
    ctx = mp.get_context("spawn")
    sibling_ready, next_ready = ctx.Event(), ctx.Event()
    tasks = [
        dict(output_path=str(tmp_path / f"{name}.json"), sibling_ready=sibling_ready, next_ready=next_ready)
        for name in ("lost", "sibling", "next")
    ]
    with pytest.raises(RuntimeError, match="1 failed tasks: .*lost.json"):
        queue.run_queue(tasks, ["left", "right"], stale_lease_sec=0.3)
    # The sibling can only finish once the lost worker's slots have been reused.
    assert all(queue.valid_receipt(task["output_path"]) for task in tasks[1:])
    assert len(attempts) == 2 * 4  # Two launches, each with three renewal retries.
    errors = capsys.readouterr().err
    assert errors.count("persistent NFS error") == 2 and f"exitcode={-signal.SIGKILL}" in errors
    assert not (tmp_path / "lost.running").exists() and not list(tmp_path.glob("*.lease"))


def _stubborn_descendant(writer):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    writer.send(True)
    time.sleep(60)


def _group_leader(writer):
    os.setsid()
    mp.get_context("spawn").Process(target=_stubborn_descendant, args=(writer,)).start()
    time.sleep(60)


def test_stop_clears_group_even_if_leader_exits_on_term(monkeypatch):
    monkeypatch.setattr(queue, "WORKER_GRACE_SEC", 0.5)
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    leader = ctx.Process(target=_group_leader, args=(writer,))
    leader.start()
    writer.close()
    try:
        assert reader.poll(60) and reader.recv()
        queue._stop_workers([leader])
        assert leader.exitcode == -signal.SIGTERM
        # EOF requires both the leader and the descendant to close their writers.
        assert reader.poll(5)
        with pytest.raises(EOFError):
            reader.recv()
    finally:
        if not reader.poll():
            with suppress(ProcessLookupError):
                os.killpg(leader.pid, signal.SIGKILL)
        if leader.is_alive():
            leader.kill()
        leader.join()
        reader.close()
