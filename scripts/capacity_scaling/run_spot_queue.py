"""Lease manifest tasks and run independent GPU groups on one Spot host."""

from __future__ import annotations

import argparse
from contextlib import suppress
import fcntl
from itertools import islice
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.run_capacity_scaling import read_manifest, run_task
from src.infosd.capacity_scaling.study import gpu_allocation
from src.infosd.capacity_scaling.trainer import valid_receipt

STALE_LEASE_SEC = 900.0
_LEASE_IO = threading.Lock()


def _unlink_owned(fd, path, stale=None):
    # NFS POSIX record locking serializes reclamation and renewal of this inode.
    # Atomic hard links below arbitrate publication of the next owner.
    fcntl.lockf(fd, fcntl.LOCK_EX)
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
        fcntl.lockf(fd, fcntl.LOCK_UN)


class Lease:
    def __init__(self, path, fd, stale):
        self.path = path
        self.fd = fd
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._heartbeat, args=(min(60.0, stale / 3),), daemon=True)
        self.thread.start()

    def _heartbeat(self, interval):
        while not self.stop.wait(interval):
            try:
                with _LEASE_IO:
                    fcntl.lockf(self.fd, fcntl.LOCK_EX)
                    try:
                        if not os.path.samestat(os.fstat(self.fd), self.path.stat()):
                            raise OSError("Lease ownership changed")
                        os.utime(self.fd)
                    finally:
                        fcntl.lockf(self.fd, fcntl.LOCK_UN)
            except OSError as exc:
                self.error = exc
                return

    def release(self):
        self.stop.set()
        self.thread.join()
        with _LEASE_IO:
            try:
                _unlink_owned(self.fd, self.path)
            finally:
                os.close(self.fd)


def acquire_lease(path, stale_lease_sec):
    if not math.isfinite(stale_lease_sec) or stale_lease_sec <= 0:
        raise ValueError("Lease duration must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LEASE_IO:
        while True:
            try:
                old = os.open(path, os.O_RDWR)
            except FileNotFoundError:
                old = None
            if old is not None:
                try:
                    if not _unlink_owned(old, path, stale_lease_sec):
                        return None
                finally:
                    os.close(old)

            fd, token = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
            try:
                os.write(fd, uuid.uuid4().hex.encode())
                os.link(token, path)
            except FileExistsError:
                # A retried NFS link can report EEXIST after the first request won.
                if os.fstat(fd).st_nlink == 2:
                    return Lease(path, fd, stale_lease_sec)
                os.close(fd)
            except BaseException:
                os.close(fd)
                raise
            else:
                return Lease(path, fd, stale_lease_sec)
            finally:
                os.unlink(token)


def _worker(task, devices, slot):
    os.setsid()
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_cache_gpu{devices[0]}_slot{slot}"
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


def task_resources(task, slots_per_gpu):
    if "P_total" in task and "D" in task:
        return gpu_allocation(task["P_total"], task["D"], slots_per_gpu)
    count = task.get("gpus_per_task", 1)
    slots = task.get("gpu_slots", slots_per_gpu) if count == 1 else slots_per_gpu
    if count < 1 or not 1 <= slots <= slots_per_gpu:
        raise ValueError("Invalid task resources")
    return count, slots


def find_slots(free, count, slots):
    # Pack shared tasks onto a partly filled GPU before opening another GPU.
    candidates = sorted(free, key=lambda device: (len(free[device]), device))
    eligible = [device for device in candidates if len(free[device]) >= slots]
    if len(eligible) >= count:
        return {device: tuple(sorted(free[device])[:slots]) for device in eligible[:count]}
    return None


def run_queue(tasks, gpus, *, slots_per_gpu=3, stale_lease_sec=STALE_LEASE_SEC, max_tasks=None, dry_run=False,
              wait_for_peers=False, stopped=None):
    devices = list(map(str, gpus))
    if not devices or len(set(devices)) != len(devices) or slots_per_gpu < 1:
        raise ValueError("Expected distinct GPU indices and positive slot count")
    free = {g: set(range(slots_per_gpu)) for g in devices}
    running = {}
    launched = []
    failures = {}
    complete = set()
    ctx = mp.get_context("spawn")
    stopped = stopped or threading.Event()
    resources = {task["output_path"]: task_resources(task, slots_per_gpu) for task in tasks}

    def finish():
        for key in wait(list(running), timeout=1):
            process, claims, lease, path = running.pop(key)
            try:
                process.join()
                if process.exitcode != 0 or not valid_receipt(path):
                    failures[path] = failures.get(path, 0) + 1
                    print(f"Task failed ({failures[path]}x, exitcode={process.exitcode}): {path}",
                          file=sys.stderr, flush=True)
                else:
                    complete.add(path)
            finally:
                for gpu, slots in claims.items():
                    free[gpu].update(slots)
                lease.release()

    def pending():
        active = {path for _, _, _, path in running.values()}
        for task in tasks:
            path = task["output_path"]
            if path in active or path in complete or failures.get(path, 0) >= 2:
                continue
            claims = find_slots(free, *resources[path])
            if claims is None:
                continue
            if valid_receipt(path):
                complete.add(path)
            else:
                yield task, claims

    def launch_one():
        for task, claims in pending():
            path = task["output_path"]
            lease = acquire_lease(str(path) + ".lease", stale_lease_sec)
            if lease is None:
                continue
            try:
                if valid_receipt(path) or stopped.is_set():
                    lease.release()
                    continue
                for gpu, slots in claims.items():
                    free[gpu].difference_update(slots)
                first_slot = next(iter(claims.values()))[0]
                process = ctx.Process(target=_worker, args=(task, list(claims), first_slot))
                process.start()
                running[process.sentinel] = process, claims, lease, path
                launched.append(path)
                return True
            except BaseException:
                lease.release()
                raise
        return False

    if dry_run:
        return [task["output_path"] for task, _ in islice(pending(), max_tasks)]

    try:
        while not stopped.is_set():
            for _, _, lease, path in running.values():
                if lease.error is not None:
                    raise RuntimeError(f"Could not renew lease for {path}") from lease.error
            if (max_tasks is None or len(launched) < max_tasks) and launch_one():
                continue
            if running:
                finish()
            elif wait_for_peers and max_tasks is None and any(pending()):
                stopped.wait(min(5.0, stale_lease_sec / 10))
            else:
                break
    finally:
        for process, _, _, _ in running.values():
            process.terminate()
        deadline = time.monotonic() + 10
        for process, _, lease, _ in running.values():
            try:
                process.join(max(0, deadline - time.monotonic()))
                if process.is_alive():
                    with suppress(ProcessLookupError):
                        if os.getpgid(process.pid) == process.pid:
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                    process.join()
            finally:
                lease.release()
    if failures:
        paths = ", ".join(sorted(map(str, failures)))
        raise RuntimeError(f"{len(failures)} failed tasks: {paths}")
    return launched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--gpus", required=True, nargs="+")
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument("--stale-lease-sec", type=float, default=STALE_LEASE_SEC)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait-for-peers", action="store_true")
    args = parser.parse_args()

    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    try:
        tasks = run_queue(
            read_manifest(args.manifest),
            ",".join(args.gpus).split(","),
            slots_per_gpu=args.slots_per_gpu,
            stale_lease_sec=args.stale_lease_sec,
            max_tasks=args.max_tasks,
            dry_run=args.dry_run,
            wait_for_peers=args.wait_for_peers,
            stopped=stopped,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    if stopped.is_set():
        raise SystemExit(128 + signal.SIGTERM)
    if args.dry_run:
        print(*tasks, sep="\n")


if __name__ == "__main__":
    main()
