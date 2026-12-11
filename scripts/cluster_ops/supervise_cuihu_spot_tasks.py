#!/usr/bin/env python3
"""Resubmit preempted Cuihu Spot tasks until each one completes.

Preempted Spot jobs on Cuihu end as ``Failed`` without a traceback and the platform never restarts them.
Workers resume from their own checkpoints and leases, so this supervisor only resubmits the same entry
command under the same job name. It is stdlib-only, drives the ``compute cuihu`` CLI, and is meant to be
launched once on the hub with ``nohup``.

Every cycle re-reads ``--manifest``, a JSON list of tasks::

    [{"job_name": "c08-infosd-<x>", "cmd": "<entry command>", "gpus": 8,
      "done_remote_path": "<optional absolute cluster path whose existence means the task is complete>",
      "exit_marker_remote_path": "<optional absolute cluster path of the launcher's exit marker>"}]

and decides each task from the most recent pool job named exactly ``job_name``:

* done path exists or latest job Succeeded: complete, never touched again;
* latest job Creating, Queued, Starting, Running, Stopping, Recovering or Cleaning: left alone;
* latest job Stopped, Deleting or Deleted: operator-stopped, never resubmitted;
* latest job Failed or Unschedulable, or no such job: resubmitted with ``--spot --unique-active``, unless
  the last two jobs both failed within ``--fast-fail-sec`` (a crash loop, not preemption) or
  ``--max-resubmits`` is used up, either of which halts the task with an ``ALERT`` line, or the task's
  previous submit is younger than ``--min-gap-sec``.

A task with an ``exit_marker_remote_path`` classifies a Failed latest job by the marker its launcher keeps:
``{"state": "running", "started_at_utc": ...}`` while it runs, rewritten by an EXIT trap as ``"exited"`` with
``rc``. The job ``crashed`` only if the marker records a nonzero exit (other than the launcher's preempted-cleanly
75/143) of a run started no earlier than the job's creation; a marker left ``running``, a missing one or an older
one means the container was ``killed`` from outside. Only crashes count toward the crash-loop halt, and a marker
that cannot be read leaves the task undecided. A ``killed`` job that ran under ``--fast-fail-sec`` was evicted on
arrival, so no task is submitted for ``--eviction-cooldown-sec``. Classifications and the cool-down live in
memory: after a restart the predecessor of a crash counts as killed and a still-latest eviction restarts the
cool-down.

With ``--max-active-gpus N``, tasks due for a submit are admitted in manifest (priority) order, each only if the
GPUs held by every non-terminal pool job, whoever submitted it (``spec_info.gpu_num * worker_num``), plus those
admitted earlier in the cycle plus its own stay within ``N``. Otherwise the task is ``deferred``, which spends
no resubmit and creates no job. A pool job without a usable GPU count blocks every submit for that cycle.

With ``--cap-file``, a controller sets the cap below that ceiling without a restart: the supervisor re-reads the
file's ``{"cap", "cycle_sec", "step_sec", "written_at"}`` every cycle and admits under ``min(cap, N)``. A
controller that has not rewritten the file for ``CAP_MISSED_CYCLES`` of its declared cycles counts as gone, and
the supervisor then raises the cap one step (``cap_step_up``: doubling, up to ``N``) every ``step_sec`` (the
controller's own shortest interval between raises), outside eviction cool-downs, so a dead controller costs a slow
climb rather than a cap frozen at its last, most cautious value.

Listing, SSH or parsing errors and unknown status codes skip the affected tasks for that cycle, so nothing
is resubmitted on uncertainty. A task whose latest job is older than the newest ``MAX_LIST_PAGES`` pages
of pool jobs counts as having no job (``--unique-active`` still refuses a duplicate of an active job).
Resubmit counts, last submit times and complete/halted reasons persist atomically in ``--state``; to clear
a halt, stop the supervisor and delete the task's entry there. ``--log`` receives one UTC line per decision
change, never entry commands or credentials. The process exits 0 once every task is complete, halted or
operator-stopped.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from typing import NamedTuple

POOL_ID = "po-dcj4oiargw57zy4s"
JOB_NAME_PREFIX = "c08-infosd-"
COMPUTE_BIN = str(Path.home() / "compute" / "bin" / "compute")
CLI_TIMEOUT_SEC = 300
PAGE_SIZE = 100
MAX_LIST_PAGES = 10
PAGE_PAUSE_SEC = 0.25
DONE_MARKER = "INFOSD_DONE_PATH"
EXIT_MARKER_TAG = "INFOSD_EXIT_MARKER"
PREEMPTED_RCS = {75, 143}  # the launcher's own "preempted cleanly" exits after a forwarded SIGTERM

STATUS_LABELS = {
    10000: "Creating", 10001: "Queued", 10002: "Starting", 10003: "Running", 10004: "Stopping",
    10005: "Stopped", 10006: "Deleting", 10007: "Deleted", 10008: "Unschedulable", 10009: "Succeeded",
    10010: "Failed", 10012: "Recovering", 10013: "Cleaning",
}
SUCCEEDED, FAILED = 10009, 10010
ACTIVE_STATUSES = {10000, 10001, 10002, 10003, 10004, 10012, 10013}
OPERATOR_STOPPED_STATUSES = {10005, 10006, 10007}
HOLDING_STATUSES = ACTIVE_STATUSES | {10006}  # a Deleting job may not have released its GPUs yet
SETTLED_ACTIONS = {"complete", "halted", "operator-stopped"}
CAP_MISSED_CYCLES = 3  # a cap file not rewritten for this many of its controller's cycles means the controller is gone
TASK_KEYS = {"job_name", "cmd", "gpus", "done_remote_path", "exit_marker_remote_path"}


class ClusterError(RuntimeError):
    """A cluster CLI call failed or returned output that cannot be trusted."""


@dataclass(frozen=True)
class Policy:
    max_resubmits: int = 12
    fast_fail_sec: int = 300
    min_gap_sec: int = 240
    max_active_gpus: int | None = None
    eviction_cooldown_sec: int = 900
    cap_file: Path | None = None


class Decision(NamedTuple):
    action: str  # complete | halted | operator-stopped | active | backoff | submit | deferred | skip
    detail: str


def cap_step_up(cap: int, ceiling: int) -> int:
    """The next, wider cap when probing for capacity (the controller's raise and the supervisor's stale-file probe)."""
    return min(ceiling, 2 * cap)


def utc_iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_task_state() -> dict:
    return {"resubmits": 0, "last_submit_ts": 0.0, "complete": "", "halted": ""}


def _failed_fast(job: dict, fast_fail_sec: int) -> bool | None:
    """Whether ``job`` Failed after running under ``fast_fail_sec``; None when its run time is missing."""
    if job.get("status") != FAILED:
        return False
    elapsed = job.get("elapsed")
    if type(elapsed) is not int:
        return None
    return elapsed < fast_fail_sec


def _parse_utc(value: object) -> float | None:
    """Epoch seconds of a ``YYYY-MM-DDTHH:MM:SSZ`` string, the format of job ``created_at`` and the launcher's marker."""
    try:
        return dt.datetime.strptime(str(value), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    except ValueError:
        return None


def classify_failure(job: dict, marker: object) -> str | None:
    """Classify a Failed job by its task's exit marker (None when missing): crashed, killed, or None if unusable.

    Only a launcher that recorded its own nonzero exit, other than the launcher's preempted-cleanly codes, during
    this job (started no earlier than the job was created) crashed; a marker left ``running``, a missing marker
    or one from an older job means the container was killed from outside.
    """
    if marker is None:
        return "killed"
    created = _parse_utc(job.get("created_at"))
    started = _parse_utc(marker.get("started_at_utc")) if isinstance(marker, dict) else None
    if created is None or started is None or marker.get("state") not in ("running", "exited"):
        return None
    if started < created or marker["state"] == "running":
        return "killed"
    rc = marker.get("rc")
    if type(rc) is not int:
        return None
    return "crashed" if rc != 0 and rc not in PREEMPTED_RCS else "killed"


def decide(
    task_state: dict, jobs: list[dict] | None, done: bool | None, now: float, policy: Policy,
    failure_kinds: dict | None = None,
) -> Decision:
    """Choose the action for one task.

    ``jobs`` are the pool jobs named exactly like the task, newest first, or None when the listing failed;
    ``done`` tells whether the task's done path exists and is None when it could not be checked.
    ``failure_kinds`` maps Failed job ids to ``crashed`` or ``killed`` for a task with an exit marker; then a
    Failed latest job without a kind is undecided and only crashes count toward the crash-loop halt, so a
    ``killed`` job needs no elapsed run time.
    """
    if task_state["complete"]:
        return Decision("complete", task_state["complete"])
    if task_state["halted"]:
        return Decision("halted", task_state["halted"])
    if done:
        return Decision("complete", "done path exists")
    if jobs is None:
        return Decision("skip", "job listing unavailable")
    seen = "no job with this name"
    if jobs:
        latest, status = jobs[0], jobs[0].get("status")
        if type(status) is not int or status not in STATUS_LABELS:
            return Decision("skip", f"latest job {latest.get('job_id')} has unknown status {status!r}")
        seen = f"latest job {latest.get('job_id')} {STATUS_LABELS[status]}"
        if status == SUCCEEDED:
            return Decision("complete", seen)
        if status in ACTIVE_STATUSES:
            return Decision("active", seen)
        if status in OPERATOR_STOPPED_STATUSES:
            return Decision("operator-stopped", f"{seen}; not resubmitting")
    # Only Failed, Unschedulable or no job at all remain: resubmit unless a guard intervenes.
    if done is None:
        return Decision("skip", f"{seen}; done-path check unavailable")
    if failure_kinds is not None and jobs and jobs[0].get("status") == FAILED:
        kind = failure_kinds.get(jobs[0].get("job_id"))
        if kind is None:
            return Decision("skip", f"{seen}; exit marker unavailable")
        seen = f"{seen} ({kind})"
    kinds = failure_kinds or {}
    fast = [False if kinds.get(job.get("job_id")) == "killed" else _failed_fast(job, policy.fast_fail_sec) for job in jobs[:2]]
    if None in fast:
        return Decision("skip", f"{seen}; a failed job lacks its elapsed run time")
    if failure_kinds is not None:
        fast = [quick and failure_kinds.get(job.get("job_id")) == "crashed" for quick, job in zip(fast, jobs)]
    if fast == [True, True]:
        ids = ", ".join(str(job.get("job_id")) for job in jobs[:2])
        return Decision("halted", f"last two jobs ({ids}) each failed within {policy.fast_fail_sec}s: crash loop, not preemption")
    if task_state["resubmits"] >= policy.max_resubmits:
        return Decision("halted", f"resubmit cap {policy.max_resubmits} reached; {seen}")
    if now < task_state["last_submit_ts"] + policy.min_gap_sec:
        last = utc_iso(task_state["last_submit_ts"])
        return Decision("backoff", f"{seen}; waiting {policy.min_gap_sec}s after the submit at {last}")
    return Decision("submit", seen)


def load_manifest(path: Path) -> list[dict]:
    tasks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tasks, list):
        raise ValueError("manifest must be a JSON list of tasks")
    names = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, dict) or not set(task) <= TASK_KEYS:
            raise ValueError(f"task {index} must be an object with keys among {sorted(TASK_KEYS)}")
        name, cmd, gpus = (task.get(key) for key in ("job_name", "cmd", "gpus"))
        if not isinstance(name, str) or not name.startswith(JOB_NAME_PREFIX) or name != name.strip() or name in names:
            raise ValueError(f"task {index}: job_name must be a unique {JOB_NAME_PREFIX}* name")
        if not isinstance(cmd, str) or not cmd.strip():
            raise ValueError(f"task {name}: cmd must be a non-empty string")
        if type(gpus) is not int or gpus not in (1, 2, 4, 8):
            raise ValueError(f"task {name}: gpus must be 1, 2, 4 or 8")
        for key in ("done_remote_path", "exit_marker_remote_path"):
            path = task.get(key)
            if path is not None and (not isinstance(path, str) or not path.startswith("/")):
                raise ValueError(f"task {name}: {key} must be an absolute path")
        names.add(name)
    return tasks


def load_state(path: Path) -> dict[str, dict]:
    """Load persisted per-task state; a missing file is empty and a malformed one is fatal."""
    if not path.exists():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or any(set(entry) != set(new_task_state()) for entry in state.values()):
        raise ValueError(f"malformed supervisor state {path}")
    return state


def save_state(path: Path, state: dict[str, dict]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _needs_more(jobs: list[dict]) -> bool:
    """Whether a name still lacks its latest job, or the predecessor a Failed latest job needs for the fast-fail check."""
    return not jobs or (len(jobs) == 1 and jobs[0].get("status") == FAILED)


def _job_gpus(job: dict) -> int:
    """GPUs a pool job holds: its spec's per-worker ``gpu_num`` times ``worker_num``."""
    spec = job.get("spec_info")
    per_worker = spec.get("gpu_num") if isinstance(spec, dict) else None
    workers = job.get("worker_num")
    if type(per_worker) is not int or per_worker < 1 or type(workers) is not int or workers < 1:
        raise ClusterError(
            f"pool job {job.get('job_name')!r} has no usable GPU count "
            f"(spec_info.gpu_num={per_worker!r}, worker_num={workers!r})"
        )
    return per_worker * workers


class CuihuClient:
    """The ``compute cuihu`` CLI calls the supervisor needs; every failure raises ClusterError."""

    def _run(self, *args: str) -> str:
        try:
            proc = subprocess.run(
                [COMPUTE_BIN, "cuihu", *args], capture_output=True, encoding="utf-8", errors="replace",
                timeout=CLI_TIMEOUT_SEC, check=False,
            )
        except subprocess.TimeoutExpired:
            raise ClusterError(f"cuihu {args[0]} timed out after {CLI_TIMEOUT_SEC}s") from None
        except OSError as err:
            raise ClusterError(f"cuihu {args[0]}: {err}") from None
        if proc.returncode != 0:
            raise ClusterError(f"cuihu {args[0]} exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
        return proc.stdout

    def _job_page(self, page: int, **filters) -> list:
        """Return one newest-first ``job/list`` page of this pool's jobs."""
        if page:
            time.sleep(PAGE_PAUSE_SEC)
        body = {"pool_id_list": [POOL_ID], **filters, "order_by": ["-job.created_at"], "offset": page * PAGE_SIZE, "limit": PAGE_SIZE}
        try:
            batch = json.loads(self._run("api", "job/list", json.dumps(body)))["data"]["job_info_list"] or []
        except (ValueError, KeyError, TypeError) as err:
            raise ClusterError(f"unparseable job/list response ({type(err).__name__})") from None
        if not isinstance(batch, list):
            raise ClusterError("job/list job_info_list is not a list")
        return batch

    def list_jobs(self, names: set[str]) -> dict[str, list[dict]]:
        """Return this pool's jobs for each name, newest first, paging only while some name needs more."""
        jobs: dict[str, list[dict]] = {name: [] for name in names}
        seen_ids: set[str] = set()
        for page in range(MAX_LIST_PAGES):
            batch = self._job_page(page)
            for item in batch:
                name = item.get("job_name") if isinstance(item, dict) else None
                if isinstance(name, str) and name in jobs and item.get("pool_id") == POOL_ID and item.get("job_id") not in seen_ids:
                    seen_ids.add(item.get("job_id"))
                    jobs[name].append(item)
            if len(batch) < PAGE_SIZE or not any(_needs_more(found) for found in jobs.values()):
                break
        for found in jobs.values():
            found.sort(key=lambda job: str(job.get("created_at") or ""), reverse=True)
        return jobs

    def active_gpus(self) -> int:
        """Return the GPUs held by every non-terminal job in this pool, whoever submitted it."""
        held, seen_ids = 0, set()
        for page in range(MAX_LIST_PAGES):
            batch = self._job_page(page, status_list=sorted(HOLDING_STATUSES))
            for item in batch:
                status = item.get("status") if isinstance(item, dict) else None
                if type(status) is not int or status not in STATUS_LABELS:
                    raise ClusterError(f"job/list returned a job with unknown status {status!r}")
                if item.get("pool_id") == POOL_ID and status in HOLDING_STATUSES and item.get("job_id") not in seen_ids:
                    seen_ids.add(item.get("job_id"))
                    held += _job_gpus(item)
            if len(batch) < PAGE_SIZE:
                return held
        raise ClusterError(f"more than {MAX_LIST_PAGES * PAGE_SIZE} non-terminal pool jobs")

    def existing_paths(self, paths: list[str]) -> set[str]:
        """Check every path in one SSH call and return those that exist on the cluster."""
        script = "\n".join(
            f"if [ -e {shlex.quote(path)} ]; then echo {DONE_MARKER} 1 {index}; else echo {DONE_MARKER} 0 {index}; fi"
            for index, path in enumerate(paths)
        )
        answers: dict[str, str] = {}
        for line in self._run("ssh", "bash", "-lc", script).splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[0] == DONE_MARKER:
                answers[parts[2]] = parts[1]
        if set(answers) != {str(index) for index in range(len(paths))}:
            raise ClusterError("done-path check returned incomplete output")
        return {path for index, path in enumerate(paths) if answers[str(index)] == "1"}

    def read_exit_markers(self, paths: list[str]) -> dict[str, object]:
        """Read every exit marker in one SSH call: parsed JSON, None for a missing file, the raw text if unparseable."""
        script = "\n".join(
            f'if [ -e {shlex.quote(path)} ]; then m=$(cat {shlex.quote(path)}) || exit 1; '
            f'printf "%s\\n" "{EXIT_MARKER_TAG} {index} $m"; else echo {EXIT_MARKER_TAG} {index} -; fi'
            for index, path in enumerate(paths)
        )
        answers: dict[str, str] = {}
        for line in self._run("ssh", "bash", "-lc", script).splitlines():
            parts = line.split(" ", 2)
            if len(parts) == 3 and parts[0] == EXIT_MARKER_TAG:
                answers[parts[1]] = parts[2]
        if set(answers) != {str(index) for index in range(len(paths))}:
            raise ClusterError("exit-marker check returned incomplete output")
        markers: dict[str, object] = {}
        for index, path in enumerate(paths):
            raw = answers[str(index)]
            try:
                markers[path] = None if raw == "-" else json.loads(raw)
            except ValueError:
                markers[path] = raw
        return markers

    def submit(self, task: dict) -> str:
        out = self._run(
            "submit", "--name", task["job_name"], "--cmd", task["cmd"], "--gpus", str(task["gpus"]),
            "--spot", "--unique-active",
        )
        return out.strip().splitlines()[-1] if out.strip() else "(no output)"


class Supervisor:
    def __init__(self, manifest: Path, state_path: Path, log_path: Path, client, policy: Policy, dry_run: bool):
        self.manifest, self.state_path, self.log_path = manifest, state_path, log_path
        self.client, self.policy, self.dry_run = client, policy, dry_run
        self.state = load_state(state_path)
        self.last_logged: dict[str, Decision] = {}
        self.failure_kinds: dict[str, str] = {}  # Failed job id -> crashed | killed, for tasks with an exit marker
        self.cooldown_until = 0.0
        self.cap: int | None = None  # with --cap-file: the cap in force, from the file or probed upward
        self.cap_step_sec = 0.0  # the controller's shortest interval between raises, from the last readable cap file
        self.cap_since = 0.0  # when the cap in force was last read fresh or raised by a probe

    def current_cap(self, now: float) -> int | None:
        """The GPU cap for this cycle: --max-active-gpus, or with --cap-file the controller's cap under it, probed
        one step upward per step_sec once the file has not been rewritten for CAP_MISSED_CYCLES of its cycles."""
        ceiling, path = self.policy.max_active_gpus, self.policy.cap_file
        if path is None:
            return ceiling
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            cap, cycle_sec, written = int(doc["cap"]), float(doc["cycle_sec"]), float(doc["written_at"])
            step_sec = float(doc["step_sec"])
        except (OSError, ValueError, KeyError, TypeError):
            cap = None
        if cap is not None:
            self.cap_step_sec = step_sec
            fresh = now - written <= CAP_MISSED_CYCLES * cycle_sec
            if fresh or self.cap is None:
                if min(cap, ceiling) != self.cap:
                    self.log(f"cap {min(cap, ceiling)} GPUs from {path.name}" + ("" if fresh else f", last written {utc_iso(written)}"))
                self.cap, self.cap_since = min(cap, ceiling), (now if fresh else written)
                if fresh:
                    return self.cap
        if self.cap is None:
            raise RuntimeError(f"cap file {path} is unreadable and no cap was ever read from it")
        if self.cooldown_until:
            self.cap_since = now  # no climbing while evictions on arrival pause admission
        elif self.cap < ceiling and now - self.cap_since >= self.cap_step_sec:
            self.cap, self.cap_since = cap_step_up(self.cap, ceiling), now
            self.log(f"cap file {path.name} not rewritten for {CAP_MISSED_CYCLES} controller cycles: probing at {self.cap} GPUs")
        return self.cap

    def log(self, message: str) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{utc_iso(time.time())} {message}\n")

    def save(self) -> None:
        if not self.dry_run:
            save_state(self.state_path, self.state)

    def run_cycle(self, now: float) -> tuple[bool, bool]:
        """Run one cycle; return whether it saw no errors and whether every task is settled."""
        try:
            tasks = load_manifest(self.manifest)
        except (OSError, ValueError) as err:
            self.log(f"ERROR manifest {self.manifest}: {err}")
            return False, False
        for task in tasks:
            self.state.setdefault(task["job_name"], new_task_state())
        pending = [task for task in tasks if not (self.state[task["job_name"]]["complete"] or self.state[task["job_name"]]["halted"])]
        ok = True
        jobs_by_name: dict[str, list[dict]] | None = {}
        if pending:
            try:
                jobs_by_name = self.client.list_jobs({task["job_name"] for task in pending})
            except ClusterError as err:
                self.log(f"ERROR job listing: {err}")
                ok, jobs_by_name = False, None
        done_paths = sorted({task["done_remote_path"] for task in pending if task.get("done_remote_path")})
        existing: set[str] | None = set()
        if done_paths:
            try:
                existing = self.client.existing_paths(done_paths)
            except ClusterError as err:
                self.log(f"ERROR done-path check: {err}")
                ok, existing = False, None
        if self.cooldown_until and now >= self.cooldown_until:
            self.cooldown_until = 0.0
            self.log("eviction cool-down over; admission resumed")
        if jobs_by_name is not None:
            ok = self.classify_failures(pending, jobs_by_name, now) and ok
        decisions = []
        for task in tasks:
            name, path = task["job_name"], task.get("done_remote_path")
            done = False if not path else (None if existing is None else path in existing)
            jobs = None if jobs_by_name is None else jobs_by_name.get(name, [])
            kinds = self.failure_kinds if task.get("exit_marker_remote_path") else None
            decisions.append(decide(self.state[name], jobs, done, now, self.policy, kinds))
        cap, held = self.current_cap(now), None
        if cap is not None and not self.cooldown_until and any(decision.action == "submit" for decision in decisions):
            try:
                held = self.client.active_gpus()
            except ClusterError as err:
                self.log(f"ERROR active GPU count: {err}; submitting nothing this cycle")
                ok = False
        settled = True
        for task, decision in zip(tasks, decisions):
            if decision.action == "submit" and self.cooldown_until:
                decision = Decision("deferred", f"{decision.detail}; eviction cool-down until {utc_iso(self.cooldown_until)}")
            elif cap is not None and decision.action == "submit":
                if held is None:
                    decision = Decision("skip", f"{decision.detail}; active GPU count unavailable")
                elif held + task["gpus"] > cap:
                    decision = Decision("deferred", f"{decision.detail}; waiting until {task['gpus']} more GPUs fit under the {cap}-GPU cap")
                else:
                    decision = Decision("submit", f"{decision.detail}; admitted with {held} of {cap} GPUs held")
                    held += task["gpus"]
            settled = settled and decision.action in SETTLED_ACTIONS
            ok = self.apply(task, decision, now) and ok
        return ok, settled

    def classify_failures(self, tasks: list[dict], jobs_by_name: dict[str, list[dict]], now: float) -> bool:
        """Classify each marker task's newly Failed latest job; an eviction on arrival starts the cool-down."""
        latest = {}
        for task in tasks:
            jobs = jobs_by_name.get(task["job_name"]) or []
            if task.get("exit_marker_remote_path") and jobs and jobs[0].get("status") == FAILED and jobs[0].get("job_id") not in self.failure_kinds:
                latest[task["job_name"]] = (task["exit_marker_remote_path"], jobs[0])
        if not latest:
            return True
        try:
            markers = self.client.read_exit_markers(sorted({path for path, _ in latest.values()}))
        except ClusterError as err:
            self.log(f"ERROR exit-marker check: {err}")
            return False
        evicted = []
        for name, (path, job) in latest.items():
            kind = classify_failure(job, markers[path])
            if kind:
                self.failure_kinds[job.get("job_id")] = kind
            if kind == "killed" and _failed_fast(job, self.policy.fast_fail_sec):
                evicted.append(name)
        if evicted:
            self.cooldown_until = now + self.policy.eviction_cooldown_sec
            self.log(
                f"eviction cool-down until {utc_iso(self.cooldown_until)}: {', '.join(evicted)} killed within "
                f"{self.policy.fast_fail_sec}s of start; no submits meanwhile"
            )
        return True

    def apply(self, task: dict, decision: Decision, now: float) -> bool:
        name, entry = task["job_name"], self.state[task["job_name"]]
        if decision.action == "submit" and not self.dry_run:
            entry["resubmits"] += 1
            entry["last_submit_ts"] = now
            self.save()
            self.last_logged[name] = decision
            try:
                receipt = self.client.submit(task)
            except ClusterError as err:
                self.log(f"ERROR {name} submit #{entry['resubmits']} failed ({decision.detail}): {err}")
                return False
            self.log(f"{name} submit #{entry['resubmits']} ({decision.detail}): {receipt}")
            return True
        if decision.action in ("complete", "halted") and not entry[decision.action]:
            entry[decision.action] = decision.detail
            self.save()
        if self.last_logged.get(name) != decision:
            self.last_logged[name] = decision
            prefix = "ALERT " if decision.action == "halted" else ("DRY-RUN " if decision.action == "submit" else "")
            self.log(f"{prefix}{name} {decision.action}: {decision.detail}")
        return True


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resubmit preempted Cuihu Spot tasks until each one completes.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON task list, re-read every cycle")
    parser.add_argument("--state", type=Path, required=True, help="persisted resubmit counts and complete/halted flags")
    parser.add_argument("--log", type=Path, required=True, help="append-only decision log")
    parser.add_argument("--interval", type=float, default=180.0, help="seconds between cycles")
    parser.add_argument("--max-resubmits", type=int, default=12, help="per-task submit cap before halting")
    parser.add_argument("--fast-fail-sec", type=int, default=300, help="two consecutive Failed jobs shorter than this halt the task")
    parser.add_argument("--min-gap-sec", type=int, default=240, help="minimum seconds between submits of one task")
    parser.add_argument("--max-active-gpus", type=int, help="defer submits that would push the pool's non-terminal jobs past this many GPUs")
    parser.add_argument("--eviction-cooldown-sec", type=int, default=900, help="pool-wide submit pause after an eviction on arrival")
    parser.add_argument("--cap-file", type=Path, help="controller-written JSON cap under --max-active-gpus, re-read every cycle")
    parser.add_argument("--dry-run", action="store_true", help="log decisions without submitting or writing state")
    parser.add_argument("--once", action="store_true", help="run a single cycle; exit 1 if it hit any error")
    args = parser.parse_args(argv)
    if args.max_active_gpus is not None and args.max_active_gpus < 1:
        parser.error("--max-active-gpus must be at least 1")
    if args.cap_file is not None and args.max_active_gpus is None:
        parser.error("--cap-file needs --max-active-gpus as its ceiling")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lock_path = args.state.with_name(f"{args.state.name}.lock")
    lock = lock_path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another supervisor holds {lock_path}") from None
    policy = Policy(args.max_resubmits, args.fast_fail_sec, args.min_gap_sec, args.max_active_gpus, args.eviction_cooldown_sec, args.cap_file)
    supervisor = Supervisor(args.manifest, args.state, args.log, CuihuClient(), policy, args.dry_run)
    supervisor.log(f"start pid={os.getpid()} manifest={args.manifest} dry_run={args.dry_run} once={args.once} {policy}")
    while True:
        ok, settled = supervisor.run_cycle(time.time())
        if args.once:
            return 0 if ok else 1
        if settled:
            supervisor.log("exit: every task is complete, halted or operator-stopped")
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
