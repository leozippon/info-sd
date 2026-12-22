"""Lease renewal and fault isolation with CPU-only workers."""

from contextlib import suppress
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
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


@pytest.fixture
def workers(monkeypatch):
    # Spawn lightweight CPU targets so each retry exercises real process and lease cleanup.
    ctx = mp.get_context("spawn")
    spawn = ctx.Process
    processes = []

    def launch(*, target, args):
        task, _, _ = args
        if task["outcome"] == "running":
            process = spawn(target=time.sleep, args=(60,))
        elif task["outcome"] == "success":
            process = spawn(target=write_json_with_sha256, args=(task["output_path"], {"complete": True}))
        else:
            process = spawn(target=sys.exit, args=(7,))
        processes.append(process)
        return process

    monkeypatch.setattr(ctx, "Process", launch)
    monkeypatch.setattr(queue, "physical_devices", lambda devices: devices)
    return processes


def test_initial_failures_stop_sibling_and_exit_two(tmp_path, monkeypatch, workers, capsys):
    manifest = tmp_path / "manifest.json"
    tasks = [dict(output_path=str(tmp_path / "sibling.json"), outcome="running")]
    tasks += [dict(output_path=str(tmp_path / f"fail{i}.json"), outcome="failure") for i in range(6)]
    write_json_with_sha256(manifest, {"tasks": tasks})
    monkeypatch.setattr(queue.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", [
        "run_spot_queue.py", "--manifest", str(manifest), "--gpus", "left", "right", "--min-free-gpu-mib", "0",
    ])
    with pytest.raises(SystemExit) as exc:
        queue.main()
    assert exc.value.code == 2
    assert len(workers) == 11 and workers[0].exitcode == -signal.SIGTERM
    assert not list(tmp_path.glob("*.lease"))
    errors = capsys.readouterr().err
    assert errors.count("Task failed") == 10 and "CRITICAL" in errors
    assert "10 consecutive failures" in errors and "Failures=10, completions=0" in errors
    assert errors.rstrip().endswith(tasks[5]["output_path"])


@pytest.mark.parametrize("launches", [20, 21])
def test_rolling_failure_limit(tmp_path, workers, capsys, launches):
    # Four completions and eight failed tasks with one retry each reach exactly 80%.
    # The next failed launch displaces the first completion from the window.
    tasks = [dict(output_path=str(tmp_path / f"ok{i}.json"), outcome="success") for i in range(4)]
    tasks += [dict(output_path=str(tmp_path / f"fail{i}.json"), outcome="failure") for i in range(9)]
    with pytest.raises(RuntimeError) as exc:
        queue.run_queue(tasks, ["cpu"], max_tasks=launches)
    assert len(workers) == launches and not list(tmp_path.glob("*.lease"))
    errors = capsys.readouterr().err
    if launches == 20:
        assert "8 failed tasks" in str(exc.value) and "CRITICAL" not in errors
    else:
        assert isinstance(exc.value, queue.CircuitBreakerError)
        assert "CRITICAL" in errors and "17 failures in the last 20 finished launches" in errors
        assert "Failures=17, completions=4" in errors and errors.rstrip().endswith(tasks[-1]["output_path"])
