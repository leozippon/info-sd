"""Reconcile a single capacity manifest with a Cuihu H100 Spot fleet."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import logging
import re
from pathlib import Path, PurePosixPath
import shlex
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.run_capacity_scaling import read_manifest
from scripts.capacity_scaling.run_spot_queue import find_slots, task_resources
from src.infosd.capacity_scaling.trainer import valid_receipt

POOL = "po-dcj4oiargw57zy4s"
SPOT_SPECS = {8: "ls-dboyajaxpavswku6", 4: "ls-dboyajaywp7i5xo7",
              2: "ls-dboyajaz4vcridug", 1: "ls-dboyaja3diklzgfi"}
FORBIDDEN_NAMES = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "NVIDIA_VISIBLE_DEVICES"}
FORBIDDEN_PREFIXES = ("INFINI_", "MIZAR_", "AICODER_")
ACTIVE = {10000, 10001, 10002, 10003, 10012}
PENDING = {10000, 10001, 10002}
STOPPING = {10004, 10006, 10013}
QUEUED, UNSCHEDULABLE = 10001, 10008
QUEUE_TIMEOUT = 180
BACKOFF = 600
MAX_LAUNCHES_PER_TICK = 16
MAX_PENDING_JOBS = 16
LOG = logging.getLogger(__name__)


def checked_environment(environment):
    for key in environment:
        if (not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key)
                or key.upper() in FORBIDDEN_NAMES or key.upper().startswith(FORBIDDEN_PREFIXES)):
            raise ValueError(f"Forbidden Cuihu job environment key {key!r}")
    return [flag for key, value in environment.items() for flag in ("--env", f"{key}={value}")]


class Cuihu:
    def __init__(self, compute, *, clock=time.monotonic, sleep=time.sleep):
        self.command = [str(compute), "cuihu"]
        self.clock, self.sleep = clock, sleep
        self.next_request = 0.0

    def request(self, *args):
        delay = self.next_request - self.clock()
        if delay > 0:
            self.sleep(delay)
        try:
            return self.invoke(*args)
        finally:
            self.next_request = self.clock() + 0.5

    def invoke(self, *args):
        result = subprocess.run([*self.command, *args], check=True, capture_output=True, text=True, timeout=120)
        return result.stdout

    def api(self, endpoint, payload):
        return json.loads(self.request("api", endpoint, json.dumps(payload)))["data"]

    def jobs(self, prefix):
        seen = set()
        # Query live jobs separately from recent unschedulable entries so thousands
        # of historical unschedulable pool records never trigger endless pagination.
        for statuses, max_pages in ((sorted(ACTIVE | STOPPING), 20), ([UNSCHEDULABLE], 1)):
            offset = 0
            for _ in range(max_pages):
                data = self.api("job/list", dict(pool_id_list=[POOL], limit=100, offset=offset,
                                                order_by=["-job.created_at"], status_list=statuses))
                batch = data["job_info_list"] or []
                fresh = 0
                for job in batch:
                    ident = job["job_id"]
                    if ident not in seen:
                        seen.add(ident)
                        fresh += 1
                        if (job.get("pool_id") == POOL and job.get("resource_type") == 1
                                and job.get("job_name", "").startswith(prefix)):
                            yield job
                offset += len(batch)
                total = data.get("result_total")
                if len(batch) < 100 or (isinstance(total, int) and total >= 0 and offset >= total) or not fresh:
                    break

    def submit(self, name, count, command, *, environment=None):
        env = checked_environment(environment or {})
        self.request("submit", "--name", name, "--spot", "--gpus", str(count), "--pool-id", POOL,
                     "--load-spec-id", SPOT_SPECS[count], "--no-rdma", "--cmd", command, *env)

    def stop(self, job):
        if job.get("pool_id") != POOL or job.get("resource_type") != 1:
            raise ValueError("Refusing to stop a job outside the designated Spot pool")
        self.api("job/stop", {"job_id": job["job_id"]})

    def check_remote_manifest(self, remote, digest):
        fields = self.invoke("ssh", "sha256sum", "--", str(remote)).split()
        if not fields or fields[0] != digest:
            raise ValueError("Local and shared manifest checksums differ")

    def sync_receipts(self, remote, local):
        local.mkdir(parents=True, exist_ok=True)
        self.invoke("ssh", "mkdir", "-p", "--", str(remote))
        self.invoke("rsync", "--include=*/", "--include=*.json", "--include=*.sha256", "--exclude=*",
                    f"cuihu-aicoder:{remote}/", f"{local}/")


def status_age(job, now):
    value = job.get("current_status_ts")
    if isinstance(value, (int, float)) and value > 0:
        return max(0, now - (value / 1000 if value > 1e11 else value))
    if job.get("created_at"):
        created = datetime.fromisoformat(job["created_at"].replace("Z", "+00:00")).timestamp()
        return max(0, now - created)
    raise ValueError("Cuihu job has no usable status timestamp")


def worker_size(job):
    spec = job.get("spec_info") or {}
    load_spec = spec.get("load_spec_id") or job.get("load_spec_id")
    for count, ident in SPOT_SPECS.items():
        if load_spec == ident:
            return count
    gpu_num = spec.get("gpu_num")
    if gpu_num in SPOT_SPECS:
        return gpu_num
    raise ValueError("Unrecognized Cuihu worker specification")


def fleet_capacity(jobs, now):
    stalled, active = Counter(), []
    for job in jobs:
        status = job["status"]
        if status not in ACTIVE and status != UNSCHEDULABLE:
            continue
        count = worker_size(job)
        if status == UNSCHEDULABLE and status_age(job, now) <= BACKOFF:
            stalled[count] += 1
        if status == QUEUED and status_age(job, now) > QUEUE_TIMEOUT:
            stalled[count] += 1
        elif status in ACTIVE:
            active.append(count)
    return active, {count for count, number in stalled.items() if number >= 2}


def scale_plan(tasks, active, blocked, slots_per_gpu):
    """Pack remaining work against existing nodes, then choose usable Spot specs."""
    pending = Counter(task_resources(task, slots_per_gpu) for task in tasks)
    options = sorted(SPOT_SPECS.keys() - blocked)

    def pack(size):
        free = {i: set(range(slots_per_gpu)) for i in range(size)}
        for count, slots in sorted(pending, reverse=True):
            for _ in range(pending[count, slots]):
                claims = find_slots(free, count, slots)
                if claims is None:
                    break
                for gpu, claimed in claims.items():
                    free[gpu].difference_update(claimed)
                pending[count, slots] -= 1

    for size in sorted(active, reverse=True):
        pack(size)
    launches = []
    while options:
        feasible = [(count, slots, n) for (count, slots), n in pending.items() if n and count <= options[-1]]
        if not feasible:
            break
        capacity = sum(count * slots * n for count, slots, n in feasible)
        minimum = max(count for count, _, _ in feasible)
        ideal = next((g for g in sorted(SPOT_SPECS) if g >= minimum and g * slots_per_gpu >= capacity),
                     max(SPOT_SPECS))
        choices = [g for g in options if g >= minimum]
        size = max((g for g in choices if g <= ideal), default=choices[0])
        pack(size)
        launches.append(size)
    return launches


def worker_command(repo, python, manifest, count, slots_per_gpu, name="worker"):
    log_dir = "/mnt/c20250608/liuzipeng/infosd_results/capacity_scaling/logs/workers"
    args = [str(python), "scripts/capacity_scaling/run_spot_queue.py", "--manifest", str(manifest),
            "--slots-per-gpu", str(slots_per_gpu), "--wait-for-peers", "--gpus", *map(str, range(count))]
    return f"mkdir -p {log_dir} && cd {shlex.quote(str(repo))} && exec {shlex.join(args)} > {log_dir}/{shlex.quote(name)}.log 2>&1"


def reconcile(client, tasks, prefix, args, stopped, blocked_until=None):
    """Return true after the entire manifest is synced and active workers are drained."""
    if blocked_until is None:
        blocked_until = {}
    client.sync_receipts(args.remote_receipts, args.local_receipts)
    pending = []
    for relative, task in tasks:
        if not valid_receipt(args.local_receipts / relative):
            pending.append(task)
    jobs = list(client.jobs(prefix))
    if not pending:
        active = [job for job in jobs if job["status"] in ACTIVE]
        for job in active:
            client.stop(job)
        return not active and not any(job["status"] in STOPPING for job in jobs)
    now = time.time()
    active, newly_blocked = fleet_capacity(jobs, now)
    blocked_until.update({size: now + BACKOFF for size in newly_blocked})
    blocked = {size for size, until in blocked_until.items() if until > now}
    for job in jobs:
        if (job["status"] == QUEUED and worker_size(job) in blocked
                and status_age(job, now) > QUEUE_TIMEOUT):
            client.stop(job)
    launches = scale_plan(pending, active, blocked, args.slots_per_gpu)
    in_flight = sum(job["status"] in PENDING for job in jobs if not (
        job["status"] == QUEUED and worker_size(job) in blocked and status_age(job, now) > QUEUE_TIMEOUT
    ))
    budget = min(MAX_LAUNCHES_PER_TICK, max(0, MAX_PENDING_JOBS - in_flight))
    launches = launches[:budget]
    LOG.info("remaining=%d workers=%d in_flight=%d blocked_specs=%s launches=%s",
             len(pending), len(active), in_flight, sorted(blocked), Counter(launches))
    for i, count in enumerate(launches):
        if stopped.is_set():
            break
        # Names distinguish submits, including those whose response is lost.
        name = f"{prefix}{count}g-{time.time_ns()}-{i}"
        command = worker_command(args.repo, args.python, args.remote_manifest, count, args.slots_per_gpu, name=name)
        client.submit(name, count, command)
    return False


def receipt_mapping(tasks, repo, remote):
    for task in tasks:
        path = PurePosixPath(task["output_path"])
        if ".." in path.parts:
            raise ValueError("Receipt paths must stay under the shared receipt root")
        path = path if path.is_absolute() else repo / path
        yield path.relative_to(remote), task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Local copy of the sealed manifest")
    parser.add_argument("--remote-manifest", type=PurePosixPath, required=True)
    parser.add_argument("--repo", type=PurePosixPath, required=True, help="Synced repository on shared storage")
    parser.add_argument("--python", type=PurePosixPath, required=True, help="Python on shared storage")
    parser.add_argument("--remote-receipts", type=PurePosixPath, required=True)
    parser.add_argument("--local-receipts", type=Path, default=Path("results/capacity_scaling"))
    parser.add_argument("--compute", type=Path, default=Path.home() / "compute/bin/compute")
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--log", type=Path, default=Path("/tmp/infosd_cuihu_fleet.log"))
    args = parser.parse_args()
    if args.interval <= 0 or args.slots_per_gpu < 1:
        parser.error("Interval and GPU slots must be positive")
    if not all(p.is_absolute() and ".." not in p.parts for p in
               (args.remote_manifest, args.repo, args.python, args.remote_receipts)):
        parser.error("Specify absolute shared-storage paths")
    tasks = list(receipt_mapping(read_manifest(args.manifest), args.repo, args.remote_receipts))
    for _, task in tasks:
        count, _ = task_resources(task, args.slots_per_gpu)
        if count > max(SPOT_SPECS):
            parser.error("Manifest task cannot fit the largest Spot worker")
    logging.basicConfig(filename=args.log, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    prefix = f"infosd-scaling-{digest[:12]}-"
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    with Path(f"{args.log}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = Cuihu(args.compute)
        matched = False
        blocked_until = {}
        while not stopped.is_set():
            try:
                if not matched:
                    client.check_remote_manifest(args.remote_manifest, digest)
                    matched = True
                if reconcile(client, tasks, prefix, args, stopped, blocked_until):
                    LOG.info("Manifest completed and receipts synced")
                    return
            except (subprocess.SubprocessError, OSError) as exc:
                LOG.warning("Cuihu command failed (%s). Retrying after the polling interval.", type(exc).__name__)
            stopped.wait(args.interval)


if __name__ == "__main__":
    main()
