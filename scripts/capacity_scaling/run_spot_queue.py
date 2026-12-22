"""Lease manifest tasks and run independent GPU groups on one Spot host."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import suppress
import fcntl
from itertools import islice
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.run_capacity_scaling import read_manifest, run_task
from src.infosd.capacity_scaling.study import JOINT_STUDIES, gpu_allocation, is_priority_task
from src.infosd.capacity_scaling.trainer import valid_receipt

STALE_LEASE_SEC = 900.0
WORKER_GRACE_SEC = 10.0
_LEASE_IO = threading.Lock()


class CircuitBreakerError(RuntimeError):
    """Local worker failures exceeded the queue's safety limits."""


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
            for retry in range(4):
                try:
                    if not self._renew():
                        self.error = OSError("Lease ownership changed")
                        return
                    break
                except OSError as exc:
                    if retry == 3:
                        self.error = exc
                        return
                    if self.stop.wait(min(0.25 * 2**retry, interval / 3)):
                        return

    def _renew(self):
        with _LEASE_IO:
            fcntl.lockf(self.fd, fcntl.LOCK_EX)
            try:
                if not os.path.samestat(os.fstat(self.fd), self.path.stat()):
                    return False
                os.utime(self.fd)
                return True
            finally:
                fcntl.lockf(self.fd, fcntl.LOCK_UN)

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


def _signal_worker(process, sig):
    # During spawn the child may still share the queue's process group.
    with suppress(ProcessLookupError):
        if os.getpgid(process.pid) == process.pid:
            os.killpg(process.pid, sig)
        else:
            os.kill(process.pid, sig)


def _stop_workers(processes):
    stopping = [process for process in processes if process.is_alive()]
    for process in stopping:
        _signal_worker(process, signal.SIGTERM)
    deadline = time.monotonic() + WORKER_GRACE_SEC
    for process in stopping:
        # A descendant can ignore SIGTERM even after the leader exits. Keep the
        # leader unreaped so its PID cannot be reused before the group is cleared.
        wait([process.sentinel], timeout=max(0, deadline - time.monotonic()))
        _signal_worker(process, signal.SIGKILL)
    for process in processes:
        process.join()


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


def physical_devices(devices):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return devices
    selectors = visible.split(",") if visible and visible != "-1" else []
    if any(not d.isdecimal() or int(d) >= len(selectors) for d in devices):
        raise ValueError("GPU indices must refer to devices in CUDA_VISIBLE_DEVICES")
    return [selectors[int(d)] for d in devices]


def healthy_devices(devices, *, min_free_mib=65536):
    """Resolve logical CUDA indices to physical selectors and quarantine occupied GPUs."""
    devices = physical_devices(devices)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=15,
        )
        free_by_idx = {}
        free_by_uuid = {}
        for line in out.strip().splitlines():
            idx, ident, mem = map(str.strip, line.split(","))
            free_by_idx[idx] = free_by_uuid[ident] = int(mem)
    except (OSError, subprocess.SubprocessError, ValueError):
        return devices
    memory = {}
    for device in devices:
        if device.isdecimal():
            memory[device] = free_by_idx.get(device)
        else:
            matches = [free for ident, free in free_by_uuid.items() if ident.startswith(device)]
            memory[device] = matches[0] if len(matches) == 1 else None
    healthy = [d for d in devices if memory[d] is not None and memory[d] >= min_free_mib]
    if len(healthy) < len(devices):
        bad = {d: memory[d] for d in devices if d not in healthy}
        print(f"Quarantined contaminated GPUs (free MiB): {bad}", file=sys.stderr, flush=True)
    return healthy


def manifest_stamp(path):
    return tuple(
        (s.st_ino, s.st_size, s.st_mtime_ns)
        for s in (path.stat(), path.with_suffix(path.suffix + ".sha256").stat())
    )


def live_lease(path, stale):
    try:
        return time.time() - Path(f"{path}.lease").stat().st_mtime <= stale
    except FileNotFoundError:
        return False


def run_queue(tasks, gpus, *, slots_per_gpu=3, stale_lease_sec=STALE_LEASE_SEC, max_tasks=None, dry_run=False,
              wait_for_peers=False, stopped=None, min_free_gpu_mib=0, manifest_path=None):
    devices = list(map(str, gpus))
    if not devices or len(set(devices)) != len(devices) or slots_per_gpu < 1:
        raise ValueError("Expected distinct GPU indices and positive slot count")
    if not dry_run:
        devices = (healthy_devices(devices, min_free_mib=min_free_gpu_mib)
                   if min_free_gpu_mib > 0 else physical_devices(devices))
        if not devices:
            raise RuntimeError("All assigned GPUs are occupied by foreign processes")
    free = {g: set(range(slots_per_gpu)) for g in devices}
    running = {}
    launched = []
    failures = {}
    # Count finished local launches, including retries. Peers can also populate complete.
    total_failures = total_completions = 0
    recent_outcomes = deque(maxlen=20)
    last_failed_path = None
    unreleased = set()
    complete = set()
    ctx = mp.get_context("spawn")
    stopped = stopped or threading.Event()
    resources = {}
    stamp = None
    priority_paths = set()
    refine_deadline = None

    def replace_tasks(updated):
        nonlocal tasks, resources, priority_paths, refine_deadline
        resources = {task["output_path"]: task_resources(task, slots_per_gpu) for task in updated}
        priority_paths = {t["output_path"] for t in updated if is_priority_task(t)}
        refine_deadline = None
        tasks = updated

    def reload_manifest():
        nonlocal stamp
        if manifest_path is None:
            return
        try:
            current = manifest_stamp(manifest_path)
            if current != stamp:
                updated = read_manifest(manifest_path)
                if current == manifest_stamp(manifest_path):
                    replace_tasks(updated)
                    stamp = current
        except (OSError, ValueError, KeyError):
            # The JSON and checksum are renamed separately. Keep the last sealed view.
            if tasks is None:
                raise

    if manifest_path is not None:
        manifest_path = Path(manifest_path)
        reload_manifest()
        if tasks is None:
            raise ValueError("Manifest changed while opening its initial sealed contents")
    else:
        replace_tasks(list(tasks))

    def finish(key):
        nonlocal total_failures, total_completions, last_failed_path
        process, claims, lease, path = running.pop(key)
        try:
            if lease.error is not None:
                print(f"Could not renew lease for {path}: {lease.error}", file=sys.stderr, flush=True)
                _stop_workers([process])
            else:
                process.join()
            failed = lease.error is not None or process.exitcode != 0 or not valid_receipt(path)
            recent_outcomes.append(failed)
            if failed:
                total_failures += 1
                last_failed_path = path
                failures[path] = failures.get(path, 0) + 1
                print(f"Task failed ({failures[path]}x, exitcode={process.exitcode}): {path}",
                      file=sys.stderr, flush=True)
            else:
                total_completions += 1
                complete.add(path)
                failures.pop(path, None)

            window_failures = sum(recent_outcomes)
            if total_completions == 0 and total_failures >= 10:
                reason = "10 consecutive failures before the first completion"
            elif len(recent_outcomes) == recent_outcomes.maxlen and window_failures / len(recent_outcomes) > 0.80:
                reason = f"{window_failures} failures in the last {len(recent_outcomes)} finished launches (>80%)"
            else:
                return
            message = (f"CRITICAL: Queue circuit breaker tripped: {reason}. "
                       f"Failures={total_failures}, completions={total_completions}, last failed task={last_failed_path}")
            print(message, file=sys.stderr, flush=True)
            raise CircuitBreakerError(message)
        finally:
            for gpu, slots in claims.items():
                free[gpu].update(slots)
            try:
                lease.release()
            except OSError as exc:
                # Persistent NFS errors can also prevent unlinking the failed lease.
                if lease.error is None:
                    raise
                unreleased.add(path)
                print(f"Leaving lease for {path} to expire: {exc}", file=sys.stderr, flush=True)

    def pending(now):
        nonlocal refine_deadline
        active = {path for _, _, _, path in running.values()}
        busy = {gpu for gpu in devices if len(free[gpu]) < slots_per_gpu}
        busy_limit = len(devices)
        priority_done = None
        for task in tasks:
            path = task["output_path"]
            if path in active or path in complete or path in unreleased or failures.get(path, 0) >= 2:
                continue
            if task.get("benchmark") == JOINT_STUDIES[-1] and priority_paths and path not in priority_paths:
                if priority_done is None:
                    for p in priority_paths - complete - active:
                        if valid_receipt(p):
                            complete.add(p)
                    priority_done = priority_paths <= complete
                if not priority_done:
                    continue
                if wait_for_peers and manifest_path is not None and not dry_run:
                    # Give the fleet one window per manifest to publish unlocked P0 refinements.
                    if refine_deadline is None:
                        refine_deadline = now + min(90.0, stale_lease_sec)
                    if now < refine_deadline:
                        continue
            count, slots = resources[path]
            claims = find_slots(free, count, slots)
            if claims is None:
                if 1 < count <= len(devices) and not live_lease(path, stale_lease_sec):
                    if valid_receipt(path):
                        complete.add(path)
                    else:
                        busy_limit = min(busy_limit, len(devices) - count)
                continue
            if len(busy | claims.keys()) > busy_limit:
                continue
            if valid_receipt(path):
                complete.add(path)
                failures.pop(path, None)
            else:
                yield task, claims

    def launch_one(now):
        for task, claims in pending(now):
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
        return [task["output_path"] for task, _ in islice(pending(time.monotonic()), max_tasks)]

    try:
        while not stopped.is_set():
            reload_manifest()
            for key, (_, _, lease, _) in list(running.items()):
                if lease.error is not None:
                    finish(key)
            now = time.monotonic()
            if (max_tasks is None or len(launched) < max_tasks) and launch_one(now):
                continue
            if running:
                for key in wait(list(running), timeout=1):
                    finish(key)
            else:
                if not wait_for_peers or max_tasks is not None:
                    break
                has_pending = any(pending(now))
                in_grace = refine_deadline is not None and now < refine_deadline
                if not (has_pending or in_grace or (
                    not failures and manifest_path is not None
                    and any(t.get("benchmark") == JOINT_STUDIES[-1] and not is_priority_task(t) for t in tasks)
                    and any(resources[path][0] <= len(devices) for path in priority_paths - complete)
                )):
                    break
                delay = min(5.0, stale_lease_sec / 10)
                if in_grace:
                    delay = min(delay, max(0.0, refine_deadline - time.monotonic()))
                stopped.wait(delay)
    finally:
        try:
            _stop_workers([process for process, _, _, _ in running.values()])
        finally:
            for _, _, lease, _ in running.values():
                lease.release()
    if failures:
        paths = ", ".join(sorted(map(str, failures)))
        raise RuntimeError(f"{len(failures)} failed tasks: {paths}")
    return launched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--gpus", required=True, nargs="+", help="GPU indices in the current CUDA visibility order")
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument("--stale-lease-sec", type=float, default=STALE_LEASE_SEC)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait-for-peers", action="store_true")
    parser.add_argument("--min-free-gpu-mib", type=int, default=65536)
    args = parser.parse_args()

    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    try:
        tasks = run_queue(
            None,
            ",".join(args.gpus).split(","),
            slots_per_gpu=args.slots_per_gpu,
            stale_lease_sec=args.stale_lease_sec,
            max_tasks=args.max_tasks,
            dry_run=args.dry_run,
            wait_for_peers=args.wait_for_peers,
            stopped=stopped,
            min_free_gpu_mib=args.min_free_gpu_mib,
            manifest_path=args.manifest,
        )
    except CircuitBreakerError:
        raise SystemExit(2) from None
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    if stopped.is_set():
        raise SystemExit(128 + signal.SIGTERM)
    if args.dry_run:
        print(*tasks, sep="\n")


if __name__ == "__main__":
    main()
