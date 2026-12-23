"""Keep the joint capacity manifest and Cuihu H100 Spot fleet in sync."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from contextlib import suppress
from datetime import datetime
import fcntl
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
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling import analyze_capacity_scaling
from scripts.capacity_scaling.build_scaling_manifest import build_joint_manifest, rung_stem
from scripts.capacity_scaling.run_capacity_scaling import read_manifest
from scripts.capacity_scaling.run_spot_queue import find_slots, task_resources
from src.infosd.capacity_scaling.study import (
    CONFIGS, CROSS_DOMAIN, DENOVO_SHOWDOWN, EXPLICIT_PRIORS, FROZEN_STUDIES, INDEX, JOINT_STUDIES, ROOT, TRUTH,
    F_ONLY_STUDIES, is_priority_task, load_config,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import write_json_with_sha256

POOL = "po-dcj4oiargw57zy4s"
SPOT_SPECS = {8: "ls-dboyajaxpavswku6", 4: "ls-dboyajaywp7i5xo7",
              2: "ls-dboyajaz4vcridug", 1: "ls-dboyaja3diklzgfi"}
FORBIDDEN_NAMES = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "NVIDIA_VISIBLE_DEVICES"}
FORBIDDEN_PREFIXES = ("INFINI_", "MIZAR_", "AICODER_")
ACTIVE = {10000, 10001, 10002, 10003, 10012}
PENDING = {10000, 10001, 10002}
STOPPING = {10004, 10006, 10013}
TERMINATED = (10005, 10010)
QUEUED, UNSCHEDULABLE = 10001, 10008
CLI_CALL_PACING_SECONDS = 1.8
QUEUE_TIMEOUT = 900
BACKOFF = 3600
PREEMPTION_WINDOW = 2 * BACKOFF
SHORT_SURVIVAL_SECONDS = 1200
MAX_LAUNCHES_PER_TICK = 2
MAX_PENDING_JOBS = 3
FLEET_PREFIX = "infosd-scaling-"
RETRYABLE = (subprocess.SubprocessError, OSError, json.JSONDecodeError, ValueError, KeyError)
LOG = logging.getLogger(__name__)


def checked_environment(environment):
    for key in environment:
        if (not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key)
                or key.upper() in FORBIDDEN_NAMES or key.upper().startswith(FORBIDDEN_PREFIXES)):
            raise ValueError(f"Forbidden Cuihu job environment key {key!r}")
    return [flag for key, value in environment.items() for flag in ("--env", f"{key}={value}")]


class Cuihu:
    def __init__(self, compute, *, clock=time.monotonic, sleep=time.sleep, pacing=CLI_CALL_PACING_SECONDS):
        self.command = [str(compute), "cuihu"]
        self.clock, self.sleep = clock, sleep
        self.pacing = pacing
        self.next_request = 0.0

    def request(self, *args):
        delay = self.next_request - self.clock()
        if delay > 0:
            self.sleep(delay)
        try:
            return self.invoke(*args)
        finally:
            self.next_request = self.clock() + self.pacing

    def invoke(self, *args):
        result = subprocess.run([*self.command, *args], check=True, capture_output=True, text=True, timeout=120)
        return result.stdout

    def api(self, endpoint, payload):
        result = json.loads(self.request("api", endpoint, json.dumps(payload)))
        if not isinstance(result, dict) or "data" not in result:
            raise ValueError(f"Invalid Cuihu response for {endpoint}")
        return result["data"]

    def jobs(self, prefix):
        seen = set()
        # Bound historical queries independently so they cannot crowd out live jobs.
        for statuses, max_pages in ((sorted(ACTIVE | STOPPING), 20), ([UNSCHEDULABLE], 1), (list(TERMINATED), 1)):
            offset = 0
            for _ in range(max_pages):
                data = self.api("job/list", dict(pool_id_list=[POOL], limit=100, offset=offset,
                                                order_by=["-job.created_at"], status_list=statuses))
                if not isinstance(data, dict):
                    raise ValueError("Invalid Cuihu job list response")
                batch = data["job_info_list"]
                if batch is None:
                    batch = []
                if not isinstance(batch, list) or any(not isinstance(job, dict) for job in batch):
                    raise ValueError("Invalid Cuihu job list")
                fresh = 0
                for job in batch:
                    ident = job["job_id"]
                    if ident not in seen:
                        seen.add(ident)
                        fresh += 1
                        if job.get("pool_id") == POOL and (job.get("job_name") or "").startswith(prefix):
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

    def upload_manifest(self, local, remote, digest):
        temporary = remote.with_name(f".{remote.name}.{uuid.uuid4().hex}.tmp")
        seal = f"{temporary}.sha256"
        target = shlex.quote(str(remote))
        staged = shlex.quote(str(temporary))
        staged_seal = shlex.quote(seal)
        checksum = shlex.quote(f"{digest}  {remote.name}")
        self.request("ssh", "mkdir", "-p", "--", str(remote.parent))
        try:
            self.request("rsync", "--protect-args", str(local), f"cuihu-aicoder:{temporary}")
            command = (
                f"test \"$(sha256sum -- {staged} | cut -d ' ' -f 1)\" = {digest}"
                f" && printf '%s\\n' {checksum} > {staged_seal}"
                f" && mv -f -- {staged_seal} {target}.sha256 && mv -f -- {staged} {target}"
            )
            self.request("ssh", "sh", "-c", command)
        except RETRYABLE:
            with suppress(subprocess.SubprocessError, OSError):
                self.request("ssh", "rm", "-f", "--", str(temporary), seal)
            raise

    def sync_receipts(self, remote, local):
        local.mkdir(parents=True, exist_ok=True)
        self.request("ssh", "mkdir", "-p", "--", str(remote))
        study_includes = [f"--include=/{benchmark}/" for benchmark in JOINT_STUDIES]
        self.request("rsync", "--exclude=.*", "--exclude=*.npz", "--exclude=*.npz.sha256",
                     "--exclude=manifests/", "--exclude=logs/", "--exclude=summary.json*",
                     "--exclude=staged_datasets.json*", "--include=/zero_homology_audit.json*",
                     *study_includes, "--exclude=/*",
                     "--include=*/", "--include=*.json", "--include=*.json.sha256", "--exclude=*", "--prune-empty-dirs",
                     f"cuihu-aicoder:{remote}/", f"{local}/")


def _timestamp(value):
    if isinstance(value, (int, float)) and value > 0:
        return value / 1000 if value > 1e11 else value
    if isinstance(value, str) and value:
        with suppress(ValueError):
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    return None


def status_age(job, now):
    since = _timestamp(job.get("current_status_ts")) or _timestamp(job.get("created_at"))
    if since is not None:
        return max(0, now - since)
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


def fleet_capacity(jobs, now, blocked_until=None):
    """Distinguish hard scheduling stalls from recent short-lived Spot runs."""
    if blocked_until is None:
        blocked_until = {}
    active = []
    short, long = Counter(), Counter()
    for job in jobs:
        status = job["status"]
        if status in TERMINATED:
            ended = _timestamp(job.get("current_status_ts")) or _timestamp(job.get("stopped_at"))
            if ended is None or not 0 <= now - ended < PREEMPTION_WINDOW:
                continue
            created = _timestamp(job.get("created_at"))
            lifetime = ended - created if created is not None else job.get("elapsed")
            if isinstance(lifetime, (float, int)) and lifetime >= 0:
                size = worker_size(job)
                if size > 1:
                    histogram = short if lifetime < SHORT_SURVIVAL_SECONDS else long
                    histogram[size] += 1
            continue
        if status not in ACTIVE and status != UNSCHEDULABLE:
            continue
        count = worker_size(job)
        if status == UNSCHEDULABLE:
            # Re-reading a terminal job must never renew the block.
            expiry = now - status_age(job, now) + BACKOFF
        elif status == QUEUED and status_age(job, now) > QUEUE_TIMEOUT:
            expiry = now + BACKOFF
        else:
            active.append(count)
            continue
        if expiry > now:
            blocked_until[count] = max(blocked_until.get(count, 0), expiry)
    blocked = {size for size, until in blocked_until.items() if until > now}
    deprioritized = {size for size, count in short.items() if count >= long[size]}
    return active, blocked, deprioritized


def scale_plan(tasks, active, blocked, slots_per_gpu, *, deprioritized=()):
    """Pack remaining work against existing nodes, then choose usable Spot specs."""
    # Keep manifest order without rescanning the whole queue for each worker.
    pending = defaultdict(deque)
    for index, task in enumerate(tasks):
        pending[task_resources(task, slots_per_gpu)].append(index)
    options = sorted(SPOT_SPECS.keys() - blocked)
    smaller = [g for g in options if g < 8]

    def heads(size):
        return sorted((queue[0], count, slots) for (count, slots), queue in pending.items() if queue and count <= size)

    def pack(size):
        free = {i: set(range(slots_per_gpu)) for i in range(size)}
        while True:
            for _, count, slots in heads(size):
                claims = find_slots(free, count, slots)
                if claims is None:
                    continue
                for gpu, claimed in claims.items():
                    free[gpu].difference_update(claimed)
                pending[count, slots].popleft()
                break
            else:
                return

    for size in sorted(active, reverse=True):
        pack(size)
    launches = []
    while options:
        # A later large rung must not force 8g launches ahead of single-GPU work.
        for _, minimum, _ in heads(options[-1]):
            avoid_eight = minimum == 1 or (minimum <= 4 and 8 in deprioritized)
            allowed = smaller if smaller and avoid_eight else options
            choices = [g for g in allowed if g >= minimum]
            if choices:
                break
        else:
            break
        choices = [g for g in choices if g not in deprioritized] or choices
        capacity = sum(count * slots * len(queue) for (count, slots), queue in pending.items() if count <= choices[-1])
        ideal = next((g for g in sorted(SPOT_SPECS) if g >= minimum and g * slots_per_gpu >= capacity),
                     max(SPOT_SPECS))
        size = max((g for g in choices if g <= ideal), default=choices[0])
        pack(size)
        launches.append(size)
    return launches


def worker_command(repo, python, manifest, count, slots_per_gpu, log_dir, name):
    args = [str(python), "scripts/capacity_scaling/run_spot_queue.py", "--manifest", str(manifest),
            "--slots-per-gpu", str(slots_per_gpu), "--wait-for-peers", "--gpus", *map(str, range(count))]
    log_file = shlex.quote(str(log_dir / f"{name}.log"))
    return (
        f"mkdir -p {shlex.quote(str(log_dir))} && cd {shlex.quote(str(repo))}"
        f" && exec {shlex.join(args)} > {log_file} 2>&1"
    )


def current_priority(tasks):
    eligible = [task for task in tasks if task.get("benchmark") not in FROZEN_STUDIES]
    return [task for task in eligible if is_priority_task(task)] or eligible


def reconcile(client, tasks, prefix, args, stopped, blocked_until=None):
    """Size the fleet against synced receipts and drain managed workers on completion."""
    pending = current_priority(
        task for relative, task in tasks if not valid_receipt(args.local_receipts / relative)
    )
    jobs = [job for job in client.jobs(FLEET_PREFIX) if job.get("resource_type") == 1]
    if not pending:
        owned = [job for job in jobs if (job.get("job_name") or "").startswith(prefix)]
        active = [job for job in owned if job["status"] in ACTIVE]
        for job in active:
            client.stop(job)
        return not active and not any(job["status"] in STOPPING for job in owned)
    now = time.time()
    active, blocked, deprioritized = fleet_capacity(jobs, now, blocked_until)
    # A queued job can start between listing and an unconditional stop.
    # Keep timed-out jobs in the pending budget until they leave the queue.
    in_flight = sum(job["status"] in PENDING for job in jobs)
    queued = sum(job["status"] == QUEUED for job in jobs)
    budget = 0 if queued else min(MAX_LAUNCHES_PER_TICK, max(0, MAX_PENDING_JOBS - in_flight))
    launches = (scale_plan(pending, active, blocked, args.slots_per_gpu,
                           deprioritized=deprioritized)[:budget] if budget else [])
    LOG.info("remaining=%d workers=%d in_flight=%d queued=%d blocked_specs=%s deprioritized_specs=%s launches=%s",
             len(pending), len(active), in_flight, queued, sorted(blocked), sorted(deprioritized), Counter(launches))
    for i, count in enumerate(launches):
        if stopped.is_set():
            break
        # Names distinguish submits, including those whose response is lost.
        name = f"{prefix}{count}g-{time.time_ns()}-{i}"
        command = worker_command(args.repo, args.python, args.remote_manifest, count, args.slots_per_gpu,
                                 args.remote_receipts / "logs/workers", name)
        client.submit(name, count, command)
    return False


def receipt_mapping(tasks, repo, remote):
    for task in tasks:
        path = PurePosixPath(task["output_path"])
        if ".." in path.parts:
            raise ValueError("Receipt paths must stay under the shared receipt root")
        path = path if path.is_absolute() else repo / path
        yield path.relative_to(remote), task


def configured_checkpoint_root(args):
    if args.checkpoint_root is not None:
        return args.checkpoint_root
    if args.manifest.is_file():
        roots = set()
        for task in read_manifest(args.manifest):
            if task.get("benchmark") in JOINT_STUDIES:
                path = PurePosixPath(task["checkpoint_path"])
                stem = rung_stem(task["rung"], task.get("model"))
                canonical = (task["benchmark"], f"seed_{task['seed_idx']}", task["dataset"],
                             task["arch"], task["objective"], f"{stem}.pt")
                if path.parts[-7:] == ("mmseqs_natural", DENOVO_SHOWDOWN, *canonical[1:]):
                    roots.add(args.repo / path.parents[6])
                    continue
                if path.parts[-6:] != canonical:
                    raise ValueError("Existing manifest has a noncanonical checkpoint path")
                roots.add(args.repo / path.parents[5])
        if roots:
            if len(roots) != 1:
                raise ValueError("Existing manifest uses multiple checkpoint roots")
            return roots.pop()
    return args.repo / "checkpoints/capacity_scaling"


def file_stamp(paths):
    stats = [(path, path.stat()) for path in paths]
    return tuple((path, info.st_size, info.st_mtime_ns, info.st_ino) for path, info in stats)


def synced_inputs(local, inventory_root):
    receipts = {}
    stamps = {}
    for benchmark in JOINT_STUDIES:
        root = local / benchmark
        inventory = inventory_root / benchmark / INDEX
        receipts[benchmark] = sorted(root.glob("seed_*/*/*/*/*.json"))
        seals = sorted(root.glob("seed_*/*/*/*/*.json.sha256"))
        paths = [*receipts[benchmark], *seals]
        if benchmark not in (*FROZEN_STUDIES, *F_ONLY_STUDIES) or inventory.is_file():
            paths.append(inventory)
        if benchmark == DENOVO_SHOWDOWN:
            paths.extend(sorted(inventory.parent.glob("F_denovo/splits.json*")))
            paths.extend(sorted(local.glob("zero_homology_audit.json*")))
            paths.extend(sorted(root.glob("**/*.benchmarks.npz*")))
            paths.extend(sorted((local / "mmseqs_natural").glob("**/blind_natural_*/*/*/*.benchmarks.npz*")))
            paths.extend(sorted(path for path in root.glob("external_sota/*.json*")
                                if not path.name.startswith("summary.json")))
        if benchmark == EXPLICIT_PRIORS:
            paths.extend(sorted((local / "mmseqs_natural").glob("seed_*/mmseqs_natural_M131072_n1/*/ar/*.json*")))
        if benchmark == "mmseqs_natural":
            paths.extend(inventory.parent.glob("standalone_F/splits.json*"))
            paths.extend(sorted(root.glob(f"{DENOVO_SHOWDOWN}/seed_*/*/*/*/*.benchmarks.npz*")))
            paths.extend(sorted(root.glob("seed_*/*/*/*/*.benchmarks.npz*")))
            paths.extend(sorted(root.glob(f"{DENOVO_SHOWDOWN}/seed_*/*/*/*/*.json")))
            paths.extend(sorted(root.glob(f"{DENOVO_SHOWDOWN}/seed_*/*/*/*/*.json.sha256")))
        stamps[benchmark] = file_stamp(paths)
    return receipts, stamps


def summary_truth_path(root, benchmark, inventory_dir):
    if benchmark != "synthetic_benchmark":
        return None
    return next((path for path in (
        root / TRUTH, inventory_dir / TRUTH, ROOT / "results/demand_measurement/synthetic_controls" / TRUTH,
    ) if path.is_file()), None)


def refresh_summary(root, benchmark, receipts, inventory_dir):
    config = load_config(CONFIGS / f"{benchmark}_study.json")
    if benchmark in F_ONLY_STUDIES:
        if benchmark == EXPLICIT_PRIORS:
            from scripts.capacity_scaling.analyze_explicit_priors import analyze
        elif benchmark == CROSS_DOMAIN:
            from scripts.capacity_scaling.analyze_cross_domain_global import analyze
        else:
            from scripts.capacity_scaling.analyze_denovo_showdown import analyze

        write_json_with_sha256(root / "summary.json", analyze(config, receipts=root))
        return
    config["data_root"] = str(inventory_dir)
    truth_path = summary_truth_path(root, benchmark, inventory_dir)
    truth = (
        analyze_capacity_scaling.load_truth(truth_path, master_seed=config["seed"]) if truth_path is not None else None
    )
    summary = analyze_capacity_scaling.analyze(
        analyze_capacity_scaling.load_receipts([root]), config=config, truth=truth,
    )
    analyze_capacity_scaling.write_summaries(summary, root)


def run_fleet(client, args, stopped):
    checkpoint_root = stamp = digest = None
    summaries = {}
    blocked_until = {}
    tasks = []
    while not stopped.is_set():
        try:
            if checkpoint_root is None:
                checkpoint_root = configured_checkpoint_root(args)
            client.sync_receipts(args.remote_receipts, args.local_receipts)
            receipts, current = synced_inputs(args.local_receipts, args.inventory_root)
            if current != stamp:
                options = dict(
                    output_root=args.remote_receipts, checkpoint_root=checkpoint_root,
                    receipts=args.local_receipts, inventory_root=args.inventory_root,
                    stage="refine", slots_per_gpu=args.slots_per_gpu,
                )
                options["include_denovo_showdown"] = getattr(args, "include_denovo_showdown", True)
                options["prune_low_value_spines"] = getattr(args, "prune_low_value_spines", True)
                manifest = build_joint_manifest(**options)
                ready = current_priority(manifest["tasks"])
                updated = list(receipt_mapping(ready, args.repo, args.remote_receipts))
                if any(task_resources(task, args.slots_per_gpu)[0] > max(SPOT_SPECS) for _, task in updated):
                    raise ValueError("Manifest task cannot fit the largest Spot worker")
                published = write_json_with_sha256(args.manifest, dict(manifest, tasks=ready))
                if published != digest:
                    client.upload_manifest(args.manifest, args.remote_manifest, published)
                    LOG.info("Published %d tasks out of %d remaining", len(ready), len(manifest["tasks"]))
                tasks, stamp, digest = updated, current, published
            done = reconcile(client, tasks, args.job_prefix, args, stopped, blocked_until)
        except RETRYABLE:
            LOG.exception("Cuihu fleet tick failed. Retrying after the polling interval.")
        else:
            for benchmark in JOINT_STUDIES:
                if stopped.is_set():
                    break
                if benchmark in FROZEN_STUDIES:
                    continue
                root = args.local_receipts / benchmark
                try:
                    inventory = args.inventory_root / benchmark
                    truth_path = summary_truth_path(root, benchmark, inventory)
                    truth = (
                        [path for path in (truth_path, Path(f"{truth_path}.sha256")) if path.is_file()]
                        if truth_path is not None else []
                    )
                    inputs = current[benchmark], file_stamp(truth)
                    available = receipts[benchmark] or (
                        benchmark == DENOVO_SHOWDOWN and any(
                            path.name.endswith(".benchmarks.npz") or (
                                path.parent.name == "external_sota" and path.suffix == ".json")
                            for path, *_ in current[benchmark]
                        )
                    )
                    if available and inputs != summaries.get(benchmark):
                        refresh_summary(root, benchmark, receipts[benchmark], inventory)
                        summaries[benchmark] = inputs
                except Exception:
                    # A summary is a derived view. No edge case in its analysis may stop the fleet.
                    LOG.exception("Could not refresh the %s summary. Retrying after the polling interval.", benchmark)
                    done = False
            if done:
                LOG.info("Joint manifest completed and receipts synced")
                return
        stopped.wait(args.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Local destination for the sealed joint manifest")
    parser.add_argument("--remote-manifest", type=PurePosixPath, required=True)
    parser.add_argument("--repo", type=PurePosixPath, required=True, help="Synced repository on shared storage")
    parser.add_argument("--python", type=PurePosixPath, required=True, help="Python on shared storage")
    parser.add_argument("--remote-receipts", type=PurePosixPath, required=True)
    parser.add_argument("--local-receipts", type=Path, default=Path("results/capacity_scaling"))
    parser.add_argument("--inventory-root", type=Path, help="Root of local study inventories, defaults to local receipts")
    parser.add_argument("--checkpoint-root", type=PurePosixPath, help="Shared parent of study checkpoint directories")
    parser.add_argument("--job-prefix", default=f"{FLEET_PREFIX}joint-", help="Stable prefix for jobs this daemon manages")
    parser.add_argument("--compute", type=Path, default=Path.home() / "compute/bin/compute")
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument("--interval", type=float, default=720)
    parser.add_argument("--cli-pacing", type=float, default=CLI_CALL_PACING_SECONDS,
                        help="Seconds to wait between Cuihu CLI calls")
    parser.add_argument("--include-denovo-showdown", action=argparse.BooleanOptionalAction, default=True,
                        help="Schedule clustered showdown anchors")
    parser.add_argument("--prune-low-value-spines", action=argparse.BooleanOptionalAction, default=True,
                        help="Pause intermediate natural and Potts base ladders")
    parser.add_argument("--log", type=Path, default=Path("/tmp/infosd_cuihu_fleet.log"))
    args = parser.parse_args()
    if args.interval <= 0 or args.slots_per_gpu < 1:
        parser.error("Interval and GPU slots must be positive")
    if not 0 <= args.cli_pacing < float("inf"):
        parser.error("--cli-pacing must be finite and non-negative")
    if not re.fullmatch(r"infosd-scaling-[a-z0-9-]*-", args.job_prefix):
        parser.error("--job-prefix must start with infosd-scaling- and end with a dash")
    args.inventory_root = args.inventory_root or args.local_receipts
    if not all(p.is_absolute() and ".." not in p.parts for p in
               (p for p in (args.remote_manifest, args.repo, args.python, args.remote_receipts,
                            args.checkpoint_root) if p is not None)):
        parser.error("Specify absolute shared-storage paths")
    logging.basicConfig(filename=args.log, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stopped = threading.Event()
    received = None

    def stop(sig, _frame):
        nonlocal received
        received = signal.Signals(sig).name
        stopped.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with Path(f"{args.log}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_fleet(Cuihu(args.compute, pacing=args.cli_pacing), args, stopped)
    if received is not None:
        LOG.info("Stopped after %s", received)


if __name__ == "__main__":
    main()
