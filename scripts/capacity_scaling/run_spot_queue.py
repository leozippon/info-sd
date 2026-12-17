"""Lease manifest tasks and run independent GPU groups on one Spot host."""

from __future__ import annotations

import argparse
import fcntl
from itertools import islice
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import sys
import threading
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.run_capacity_scaling import read_manifest, run_task
from src.infosd.capacity_scaling.trainer import valid_receipt


def _unlink_owned(fd, path, stale=None):
    # Serialize competing stealers on the old inode. Never unlink a replacement.
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        info = os.fstat(fd)
        if stale is not None and time.time() - info.st_mtime <= stale:
            return False
        if os.path.samestat(info, path.stat()):
            path.unlink()
        return True
    except FileNotFoundError:
        return True
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)


class Lease:
    def __init__(self, path, fd, stale):
        self.path = path
        self.fd = fd
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, args=(min(30.0, stale / 3),), daemon=True)
        self.thread.start()

    def _heartbeat(self, interval):
        while not self.stop.wait(interval):
            fcntl.flock(self.fd, fcntl.LOCK_EX)
            try:
                os.utime(self.fd)
            finally:
                fcntl.flock(self.fd, fcntl.LOCK_UN)

    def release(self):
        self.stop.set()
        self.thread.join()
        try:
            _unlink_owned(self.fd, self.path)
        finally:
            os.close(self.fd)


def acquire_lease(path, stale_lease_sec):
    if stale_lease_sec <= 0:
        raise ValueError("Lease duration must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        except FileExistsError:
            try:
                old = os.open(path, os.O_RDWR)
            except FileNotFoundError:
                continue
            try:
                if not _unlink_owned(old, path, stale_lease_sec):
                    return None
            finally:
                os.close(old)
        else:
            return Lease(path, fd, stale_lease_sec)


def _worker(task, devices):
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    if len(devices) == 1:
        run_task(task)
    else:
        from torch.distributed.launcher.api import LaunchConfig, elastic_launch

        cfg = LaunchConfig(
            min_nodes=1,
            max_nodes=1,
            nproc_per_node=len(devices),
            rdzv_backend="c10d",
            rdzv_endpoint="localhost:0",
            run_id=uuid.uuid4().hex,
            max_restarts=0,
        )
        elastic_launch(cfg, run_task)(task)


def run_queue(tasks, gpus, *, stale_lease_sec=600.0, max_tasks=None, dry_run=False, wait_for_peers=False):
    free = list(map(str, gpus))
    if not free or len(set(free)) != len(free):
        raise ValueError("Expected distinct GPU indices")
    running = {}
    launched = []
    failures = set()
    ctx = mp.get_context("spawn")

    def finish():
        for key in wait(list(running)):
            process, devices, lease, path = running.pop(key)
            try:
                process.join()
                if process.exitcode != 0 or not valid_receipt(path):
                    failures.add(path)
                    print(f"Task failed (exitcode={process.exitcode}): {path}", file=sys.stderr, flush=True)
            finally:
                free.extend(devices)
                lease.release()

    def pending():
        active_paths = {path for _, _, _, path in running.values()}
        for task in tasks:
            path = task["output_path"]
            count = task.get("gpus_per_task", 1)
            if not 1 <= count <= len(free) or path in active_paths or path in failures:
                continue
            if not valid_receipt(path):
                yield task

    def launch_one():
        for task in pending():
            path = task["output_path"]
            count = task.get("gpus_per_task", 1)
            lease = acquire_lease(str(path) + ".lease", stale_lease_sec)
            if lease is None:
                continue
            try:
                if valid_receipt(path):
                    lease.release()
                    continue
                devices = free[:count]
                del free[:count]
                process = ctx.Process(target=_worker, args=(task, devices))
                process.start()
                running[process.sentinel] = process, devices, lease, path
                launched.append(path)
                return True
            except BaseException:
                lease.release()
                raise
        return False

    if dry_run:
        return [task["output_path"] for task in islice(pending(), max_tasks)]

    try:
        while True:
            if free and (max_tasks is None or len(launched) < max_tasks) and launch_one():
                continue
            if running:
                finish()
            elif wait_for_peers and max_tasks is None and not failures and any(pending()):
                time.sleep(min(5.0, stale_lease_sec / 10))
            else:
                break
    finally:
        for process, _, lease, _ in running.values():
            process.terminate()
            process.join()
            lease.release()
    if failures:
        paths = ", ".join(sorted(map(str, failures)))
        raise RuntimeError(f"{len(failures)} failed tasks: {paths}")
    return launched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--gpus", required=True, nargs="+")
    parser.add_argument("--stale-lease-sec", type=float, default=600.0)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait-for-peers", action="store_true")
    args = parser.parse_args()

    def terminate(*_):
        raise SystemExit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, terminate)
    try:
        tasks = run_queue(
            read_manifest(args.manifest),
            ",".join(args.gpus).split(","),
            stale_lease_sec=args.stale_lease_sec,
            max_tasks=args.max_tasks,
            dry_run=args.dry_run,
            wait_for_peers=args.wait_for_peers,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    if args.dry_run:
        print(*tasks, sep="\n")


if __name__ == "__main__":
    main()
