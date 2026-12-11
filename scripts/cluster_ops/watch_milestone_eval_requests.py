#!/usr/bin/env python3
"""Turn flagship milestone evaluation requests into Xirang 4-GPU evaluation jobs and stage their receipts locally.

The trainer's ``--milestone-async-eval-cmd`` writes a request marker (``eval_flagship_milestone.py request``) into its
``milestones/`` directory after sealing each ``ckpt_tok_*.pt``; the Xirang boot uploads checkpoint and marker to the run
directory on shared storage and records in ``logs/milestone_uploads.jsonl`` that the stored checkpoint was read back
and matched its digest. This single hub-side process does the rest, once per ``--interval``:

1. list the run's markers with each checkpoint's sidecar digest, the boot's verification log and the state of each
   evaluation output directory ``<run-dir>/milestone_evals/<track>_<stem>/`` (one SSH call to the dev machine);
2. for a request whose checkpoint is verified and whose evaluation is neither complete nor running, create one
   Xirang 4-GPU job (``launch_flagship_job.submit_job``; ``--preset key`` for stems in ``--key-stems``, otherwise
   ``standard``). Job names end in ``-a<attempt>``: a job that ends without a complete summary leaves the request
   retryable, the next cycle starts the next attempt (completed stages are reused), and after ``--max-attempts`` the
   request is reported once with an ``ALERT`` line until the cap is raised;
3. whenever an evaluation has no job running and its summary changed, copy its JSON receipts (complete or not; the
   summary records each stage's status) into ``--results-root/<run_id>/<track>_<stem>/``, publishing the directory
   only when every receipt matches its ``.sha256`` sidecar.

Stdlib only; start once with ``nohup`` and keep ``--log`` outside the repository. The hub address and token for job
creation come from ``--hub-from-job`` or ``INFOSD_HUB_URL``/``INFOSD_HUB_TOKEN`` and are never written anywhere.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.eval_flagship_milestone import validate_request  # noqa: E402
from scripts.panmodal_arena.xirang import launch_flagship_job as xirang  # noqa: E402

LISTING_TAG = "INFOSD_REQ"
UPLOADS_TAG = "INFOSD_UPLOADS"
SEALED_TAG = "INFOSD_SEALED"
HEADROOM_TAG = "INFOSD_HEADROOM"
# The trainer's own name for a sealed milestone checkpoint (`boot_flagship.py` uses the same glob to retain them)
MILESTONE_CKPT_GLOB = "ckpt_tok_*.pt"
# How long a sealed milestone may sit without its evaluation request before that is treated as a fault. Set from
# the measured latency of the thing being waited on, not from the polling interval. The case that matters is the
# epoch boundary, which is both where every request is produced and where the hub is most contended: the uploader
# must clear `checkpoints/` first, which holds the rolling and the newly sealed checkpoint — about 68 GB, roughly
# 30 minutes at the 37.7 MB/s measured while three pilots shared the hub — before it reaches `milestones/`.
# Doubling for boundary contention and allowing margin gives three hours, against an epoch of about 26 hours, so a
# genuine failure is still caught long before the next milestone. The smoke test's 53-minute seal-to-storage figure
# is not the basis: its uploader was starved by a save interval shorter than its upload, a regime the flagship is
# not in. Correct this from the first real milestone's measured wait rather than from false alarms.
UNEVALUATED_MILESTONE_GRACE_SEC = 3 * 3600
EVAL_SUBDIR = "milestone_evals"
SUMMARY_FILENAME = "milestone_summary.json"
JOB_PREFIX = "infosd-mseval-"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results/flagship_sizing_and_pretraining/panmodal_flagship/milestone_evals"
SHA256_RE = re.compile(r"[0-9a-f]{64}")
# Readouts of the `tiers` stage reported for every milestone, calibration error first: on a capacity sweep
# `Delta_cal` stays at or below 0.001 bits/res up to the knee and reaches 0.0075, 0.143, 0.694 and 2.600 above it,
# so climbing off that floor while the reusable gains flatten is how a too-large model shows itself inside one run.
TIER_RECEIPT_FILENAME = "tiers.json"
REPORTED_TIER_KEYS = ("Delta_cal", "delta_h_shared_cal", "delta_h_family", "delta_h_individual",
                      "H_unseen_homolog", "optimal_temperature")
# In-loop values of the healthy pilots reach 8e-4 bits/res; the sweep's first over-capacity rung is 7.5e-3
DELTA_CAL_FLOOR_BITS_PER_RES = 0.002
# That floor describes a model that has settled and says nothing about one that has not: the pilots read at or below
# 1.2e-3 bits/res from a few hundred million realized tokens onward, while a 1 B model at 26 M reached 4.6e-2 —
# twenty-three times the floor — purely from being early in training. Milestones fall one per 25 G-token epoch, so
# every milestone this alert can see is far inside the settled regime; only a milestone taken deliberately early
# would reach it otherwise, and the alert text sends the reader to the reusable gains in any case.
# What `collect_git_provenance` records when it can resolve no commit, which is what a code bundle missing its
# staged `.git_provenance.json` produces: the trainer runs and every segment header and milestone record is
# stamped with this instead of a commit, silently and for the whole run.
UNRESOLVED_GIT_COMMIT = "unknown"


class ClusterError(RuntimeError):
    pass


@dataclass(frozen=True)
class Request:
    """A validated marker plus what shared storage says about its checkpoint and evaluation."""

    doc: dict
    marker_name: str
    ckpt_sha256: str | None  # digest in the stored checkpoint's sidecar
    verified: bool  # the boot read the stored checkpoint back and it matched that digest
    summary: dict | None  # the evaluation's milestone_summary.json, if one was uploaded

    @property
    def stem(self) -> str:
        return str(self.doc["milestone_stem"])

    @property
    def eval_dirname(self) -> str:
        return f"{self.doc['track']}_{self.stem}"

    @property
    def complete(self) -> bool:
        return bool(self.summary) and self.summary.get("status") == "complete"


def _b64_or_dash(path_expr: str) -> str:
    return f"if [ -f {path_expr} ]; then base64 -w0 {path_expr}; else printf -- -; fi"


def _b64_tail_or_dash(path_expr: str, lines: int) -> str:
    return f"if [ -f {path_expr} ]; then tail -n {lines} {path_expr} | base64 -w0; else printf -- -; fi"


# The shared-memory filesystem of a training pod, measured on the queue's 8-GPU node type. It is an argument
# rather than a constant because a different node shape has a different size, and reporting headroom against
# the wrong total is worse than reporting none: it reads as a measurement.
DEFAULT_SHM_SIZE_GIB = 480.0


@dataclass(frozen=True)
class Headroom:
    """Shared-memory headroom on the lead node, against the largest epoch plan it has staged."""

    shmem_gib: float | None
    largest_plan_gib: float | None
    shm_size_gib: float

    @property
    def free_gib(self) -> float | None:
        return None if self.shmem_gib is None else self.shm_size_gib - self.shmem_gib

    def describe(self) -> str:
        if self.shmem_gib is None:
            return f"headroom unknown: the lead node has written no telemetry yet (assuming {self.shm_size_gib:.0f} GiB /dev/shm)"
        free = self.free_gib
        assert free is not None
        plan = ("unknown: no staging record yet" if self.largest_plan_gib is None
                else f"{self.largest_plan_gib:.1f} GiB")
        return (f"headroom /dev/shm used {self.shmem_gib:.1f} of {self.shm_size_gib:.0f} GiB, "
                f"free {free:.1f} GiB, largest staged plan {plan}")

    def alert(self) -> str | None:
        """The message to raise, or None. Unknown inputs are reported as unknown, never as sufficient."""
        if self.shmem_gib is None:
            return None
        if self.largest_plan_gib is None:
            return ("ALERT headroom cannot be judged: the lead node reports shared memory but no staging record, "
                    "so the plan size the free space must cover is unknown")
        free = self.free_gib
        assert free is not None
        if free < self.largest_plan_gib:
            return (f"ALERT headroom {free:.1f} GiB free on the lead node is below the largest epoch plan it has "
                    f"staged ({self.largest_plan_gib:.1f} GiB): the next boundary may not fit, and a rolling "
                    f"checkpoint is written to the same filesystem")
        return None


def listing_script(run_root: str) -> str:
    """Remote shell printing the uploads log, every sealed milestone checkpoint, and one line per request marker.

    The sealed-checkpoint lines exist so the watcher can see a milestone that produced *no* request. The trainer
    launches the request-writing command without examining its exit status, so a failure there is silent, and an
    absent request is not an event anything else can notice.
    """
    root = shlex.quote(run_root.rstrip("/"))
    uploads_b64, summary_b64 = _b64_or_dash(f"{root}/logs/milestone_uploads.jsonl"), _b64_or_dash('"$s"')
    return (
        f"echo {UPLOADS_TAG} \"$({uploads_b64})\"; "
        f"for c in {root}/checkpoints/*/{MILESTONE_CKPT_GLOB}; do [ -f \"$c\" ] || continue; "
        "t=$(basename \"$(dirname \"$c\")\"); n=$(basename \"$c\" .pt); "
        f"echo {SEALED_TAG} \"${{t}}_${{n}}\"; done; "
        f"for m in {root}/milestones/*.eval_request.json; do [ -f \"$m\" ] || continue; "
        "rel=$(sed -n 's/.*\"checkpoint_relpath\": *\"\\([^\"]*\\)\".*/\\1/p' \"$m\" | head -n1); "
        "n=$(basename \"$m\" .eval_request.json); "
        f"h=-; [ -n \"$rel\" ] && [ -f {root}/\"$rel.sha256\" ] && h=$(cut -c1-64 {root}/\"$rel.sha256\"); "
        f"s={root}/{EVAL_SUBDIR}/\"$n\"/{SUMMARY_FILENAME}; "
        f"echo {LISTING_TAG} \"$(basename \"$m\")\" \"$(base64 -w0 \"$m\")\" \"$h\" \"$({summary_b64})\"; done; "
        f"echo {HEADROOM_TAG} telemetry \"$({_b64_tail_or_dash(f'{root}/logs/node0_telemetry.jsonl', 1)})\"; "
        f"echo {HEADROOM_TAG} staging \"$({_b64_or_dash(f'{root}/logs/node0_shard_staging.jsonl')})\"; "
        f"echo {LISTING_TAG}_END"
    )


def _decode_json(b64: str) -> object:
    return json.loads(base64.b64decode(b64).decode("utf-8"))


def parse_headroom(text: str, shm_size_gib: float) -> Headroom:
    """Shared-memory use and the largest staged plan, from the same listing `parse_listing` reads.

    Both readings come from files the lead node appends to, so a missing one means "not yet" rather than
    "none": it is reported as unknown rather than folded into a number that would read as measured.
    """
    shmem: float | None = None
    largest: int | None = None
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[0] != HEADROOM_TAG or parts[2] == "-":
            continue
        body = base64.b64decode(parts[2]).decode("utf-8")
        if parts[1] == "telemetry":
            for rec_line in reversed(body.splitlines()):
                if rec_line.strip():
                    value = json.loads(rec_line).get("Shmem_gib")
                    shmem = None if value is None else float(value)
                    break
        elif parts[1] == "staging":
            for rec_line in body.splitlines():
                if not rec_line.strip():
                    continue
                verified = json.loads(rec_line).get("bytes_verified")
                if verified is not None:
                    largest = int(verified) if largest is None else max(largest, int(verified))
    return Headroom(
        shmem_gib=shmem,
        largest_plan_gib=None if largest is None else largest / 2**30,
        shm_size_gib=float(shm_size_gib),
    )


def parse_listing(text: str) -> tuple[list[Request], set[str], list[str]]:
    """Parse `listing_script` output into requests, sealed milestone names and per-marker errors.

    Fails when the listing is truncated, so a short read cannot be mistaken for a run with no milestones.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    if f"{LISTING_TAG}_END" not in lines:
        raise ClusterError("request listing is truncated")
    sealed = {parts[1] for parts in (ln.split() for ln in lines) if len(parts) == 2 and parts[0] == SEALED_TAG}
    verified: set[tuple[str, str]] = set()
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[0] == UPLOADS_TAG and parts[1] != "-":
            for rec_line in base64.b64decode(parts[1]).decode("utf-8").splitlines():
                rec = json.loads(rec_line)
                if rec.get("verified") is True:
                    verified.add((str(rec["file"]), str(rec["sha256"])))
    requests: list[Request] = []
    errors: list[str] = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5 or parts[0] != LISTING_TAG:
            continue
        name, marker_b64, digest, summary_b64 = parts[1:]
        try:
            doc = validate_request(_decode_json(marker_b64))
            summary = None if summary_b64 == "-" else _decode_json(summary_b64)
        except ValueError as err:  # includes JSON and UTF-8 decoding errors
            errors.append(f"{name}: {err}")
            continue
        sha = digest if SHA256_RE.fullmatch(digest) else None
        ckpt_name = PurePosixPath(doc["checkpoint_relpath"]).name
        requests.append(Request(doc, name, sha, sha is not None and (ckpt_name, sha) in verified, summary))
    return requests, sealed, errors


def job_base_name(doc: dict) -> str:
    """`infosd-mseval-<digest of run, track and stem>`: 26 characters, so `-a<attempt>` fits Xirang's 32 for any stem.

    An epoch milestone's stem is its exact realized-token count, too long to spell out; the decision log names the
    marker each job was created for.
    """
    identity = "\n".join(str(doc[k]) for k in ("run_id", "track", "milestone_stem"))
    return JOB_PREFIX + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]


def eval_launch_spec(req: Request, *, run_dir: str, preset: str, assets_dir: str, shield: str | None) -> dict:
    return {
        "nnodes": 1,
        "gpus_per_node": 4,
        "run_dir": f"{run_dir}/{EVAL_SUBDIR}/{req.eval_dirname}",
        "milestone_eval": {
            "checkpoint": f"{run_dir}/{req.doc['checkpoint_relpath']}",
            "preset": preset,
            "assets_dir": assets_dir,
            "leakage_shield_manifest": shield,
            "request": req.doc,
        },
    }


class DevMachine:
    """`compute xirang ssh` calls to the dev machine that mounts shared storage; every failure raises ClusterError."""

    def argv(self, script: str) -> list[str]:
        return [xirang.COMPUTE, "xirang", "ssh", "bash", "-lc", script]

    def ssh(self, script: str, *, timeout: int = 300) -> str:
        try:
            proc = subprocess.run(
                self.argv(script), capture_output=True, encoding="utf-8", errors="replace", timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired:
            raise ClusterError(f"ssh timed out after {timeout}s") from None
        if proc.returncode != 0:
            raise ClusterError(f"ssh exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
        return proc.stdout


class XirangJobs:
    """Job listing and creation through the flagship launcher (spec upload, mode-600 job body, no secrets printed)."""

    def __init__(self, *, bundle: str, hub_from_job: str | None) -> None:
        self.bundle, self.hub_from_job = bundle, hub_from_job

    def list_jobs(self) -> list[dict]:
        return xirang.list_jobs()

    def submit(self, name: str, spec: dict) -> None:
        with tempfile.TemporaryDirectory(prefix="mseval_spec_") as tmp:
            path = Path(tmp) / "launch_spec.json"
            path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
            xirang.submit_job(name=name, spec_path=path, bundle=self.bundle, hub=xirang.hub_credentials(self.hub_from_job),
                              description="InfoSD flagship milestone evaluation")


def utc_stamp() -> str:
    """A log timestamp in UTC with its marker, so a line can be read against a receipt's `*_utc` fields.

    The hub runs on local time; every InfoSD receipt records UTC. A log that silently used the former would put
    its lines seven hours from the events they describe, which is exactly the correlation an incident needs.
    """
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def overdue_gaps(
    current: set[str], first_seen: dict[str, float], now: float
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    """Sealed milestones whose request is overdue, with each one's elapsed wait, and the carried-forward map.

    A milestone checkpoint always reaches shared storage before its own request: the uploader walks the output root
    in sorted order, so `checkpoints/` precedes `milestones/`. A gap is therefore the normal state for as long as
    the uploader needs, and only a gap outliving that is a fault. The wait is measured from when the checkpoint was
    first *seen* on storage, which is the point from which its request is genuinely next in line, rather than from
    the seal — whose time a missing request cannot tell us.
    """
    seen = {name: first_seen.get(name, now) for name in current}
    overdue = sorted((n, now - t) for n, t in seen.items() if now - t >= UNEVALUATED_MILESTONE_GRACE_SEC)
    return overdue, seen


def training_commit(summary: dict) -> str | None:
    """The commit a milestone's checkpoint was trained by, or None when its run resolved none."""
    commit = (summary.get("checkpoint") or {}).get("training_git_commit")
    if not isinstance(commit, str) or not commit or commit == UNRESOLVED_GIT_COMMIT:
        return None
    return commit


def stage_receipts(dev: DevMachine, eval_dir: str, dest: Path) -> int:
    """Copy `eval_dir`'s JSON receipts to `dest`, publishing only when each matches its sidecar; return the count."""
    script = (
        f"cd {shlex.quote(eval_dir)} && find . -maxdepth 1 -type f \\( -name '*.json' -o -name '*.json.sha256' \\) "
        "! -name launch_spec.json -print0 | tar -cf - --null -T - | base64 -w0"
    )
    payload = base64.b64decode(dev.ssh(script, timeout=600).strip())
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as tf:
            tf.extractall(tmp, filter="data")
        receipts = sorted(tmp.glob("*.json"))
        if not any(p.name == SUMMARY_FILENAME for p in receipts):
            raise ClusterError(f"{SUMMARY_FILENAME} missing from {eval_dir}")
        for p in receipts:
            side = Path(f"{p}.sha256")
            want = side.read_text(encoding="utf-8").split()[0] if side.is_file() else None
            if want != hashlib.sha256(p.read_bytes()).hexdigest():
                raise ClusterError(f"receipt {p.name} does not match its sidecar")
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(tmp, dest)
        return len(receipts)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Watcher:
    def __init__(self, args: argparse.Namespace, dev: DevMachine, jobs: XirangJobs) -> None:
        self.args, self.dev, self.jobs = args, dev, jobs
        self.key_stems = {s for s in (args.key_stems or "").split(",") if s}
        self.noted: set[str] = set()
        # When each sealed milestone without a request was first seen, so the wait can be measured against
        # `UNEVALUATED_MILESTONE_GRACE_SEC` rather than against the polling interval, which is a property of this
        # watcher and not of the latency being waited on.
        self.unevaluated_first_seen: dict[str, float] = {}

    def log(self, message: str) -> None:
        line = f"[{utc_stamp()}] {message}"
        print(line, flush=True)
        with Path(self.args.log).open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def note_once(self, message: str) -> None:
        if message not in self.noted:
            self.noted.add(message)
            self.log(message)

    def staged_summary_matches(self, req: Request) -> bool:
        local = Path(self.args.results_root) / str(req.doc["run_id"]) / req.eval_dirname / SUMMARY_FILENAME
        return local.is_file() and json.loads(local.read_text(encoding="utf-8")) == req.summary

    def report_tier_readouts(self, dest: Path) -> None:
        """Log the milestone's three-tier readouts, and alert when calibration error leaves its floor."""
        receipt = dest / TIER_RECEIPT_FILENAME
        if not receipt.is_file():
            self.log(f"readout {dest.name}: no {TIER_RECEIPT_FILENAME} staged")
            return
        try:
            tiers = (json.loads(receipt.read_text(encoding="utf-8")).get("metrics") or {}).get("three_tier") or {}
        except (OSError, ValueError) as err:
            self.log(f"ERROR reading {receipt}: {err}")
            return
        shown = " ".join(
            f"{k}={tiers[k]:.6g}" if isinstance(tiers.get(k), (int, float)) else f"{k}={tiers.get(k)}"
            for k in REPORTED_TIER_KEYS
        )
        self.log(f"readout {dest.name}: {shown}")
        d_cal = tiers.get("Delta_cal")
        if isinstance(d_cal, (int, float)) and float(d_cal) > DELTA_CAL_FLOOR_BITS_PER_RES:
            self.log(
                f"ALERT {dest.name}: Delta_cal {float(d_cal):.4g} bits/res is above the {DELTA_CAL_FLOOR_BITS_PER_RES} "
                "floor of a model inside its capacity; read it with the reusable gains, which flatten when the "
                "model is over capacity"
            )
        if tiers.get("guardrail_violated"):
            self.log(f"ALERT {dest.name}: the in-loop calibration guardrail is violated")

    def cycle(self) -> bool:
        """One discovery / job-creation / receipt-staging pass; returns False when any step hit an error."""
        run_root = f"{xirang.STORAGE_ROOT}/{self.args.run_dir}"
        try:
            listing = self.dev.ssh(listing_script(run_root))
            requests, sealed, errors = parse_listing(listing)
            headroom = parse_headroom(listing, self.args.shm_size_gib)
            jobs = self.jobs.list_jobs()
        except (ClusterError, RuntimeError) as err:
            self.log(f"ERROR listing: {err}")
            return False
        for err in errors:
            self.note_once(f"ALERT malformed marker {err}")
        # Every cycle, not only on change: the question after an incident is what the headroom was doing before
        # it ran out, and that is a trend rather than a state. The alert is deduplicated; the reading is not.
        self.log(headroom.describe())
        alert = headroom.alert()
        if alert is not None:
            self.note_once(alert)
        unevaluated = sealed - {r.eval_dirname for r in requests}
        # What this pass saw, once per distinct state. A log that records only alerts cannot answer the question
        # an incident actually asks -- what had the watcher seen by then -- which is the question that went
        # unanswered for an hour on launch night.
        self.note_once(
            f"census requests={len(requests)} sealed_milestones={len(sealed)} "
            f"without_request={len(unevaluated)}"
        )
        overdue, self.unevaluated_first_seen = overdue_gaps(unevaluated, self.unevaluated_first_seen, time.time())
        for name, waited in overdue:
            self.note_once(
                f"ALERT {name}: a sealed milestone checkpoint has had no evaluation request for "
                f"{waited / 3600:.1f} h, so nothing will evaluate it. The trainer launches the request command "
                "without examining its exit status, so a failure there is silent; the command writes a log beside "
                "the milestone"
            )
        active = [j for j in jobs if str(j["name"]).startswith(JOB_PREFIX) and j["state"] in xirang.ACTIVE_STATES]
        ok = True
        for req in sorted(requests, key=lambda r: r.doc["global_step"]):
            base = job_base_name(req.doc)
            attempts = [j for j in jobs if re.fullmatch(rf"{re.escape(base)}-a\d+", str(j["name"]))]
            if any(j["state"] in xirang.ACTIVE_STATES for j in attempts):
                continue
            if req.summary is not None and not self.staged_summary_matches(req):
                dest = Path(self.args.results_root) / str(req.doc["run_id"]) / req.eval_dirname
                try:
                    n = stage_receipts(self.dev, f"{run_root}/{EVAL_SUBDIR}/{req.eval_dirname}", dest)
                    self.log(f"staged {n} receipts of {req.eval_dirname} ({req.summary.get('status')}) into {dest}")
                    if training_commit(req.summary) is None:
                        self.log(
                            f"ALERT {req.eval_dirname}: the milestone names no training commit, so no segment of "
                            "this run can be audited by commit; its code bundle carries no staged "
                            ".git_provenance.json and must be rebuilt with publish_flagship_code_bundle.sh"
                        )
                    self.report_tier_readouts(dest)
                except (ClusterError, OSError, ValueError, tarfile.TarError) as err:
                    self.log(f"ERROR staging receipts of {req.eval_dirname}: {err}")
                    ok = False
            if req.complete:
                continue
            if not req.verified:
                self.note_once(f"waiting for the boot to verify the stored checkpoint of {req.marker_name}")
                continue
            if len(attempts) >= self.args.max_attempts:
                self.note_once(f"ALERT {req.eval_dirname}: {len(attempts)} attempts ended without a complete summary")
                continue
            if len(active) >= self.args.max_active:
                continue
            name = f"{base}-a{len(attempts) + 1}"
            preset = "key" if (self.args.all_key or req.stem in self.key_stems) else "standard"
            spec = eval_launch_spec(req, run_dir=self.args.run_dir, preset=preset, assets_dir=self.args.assets_dir,
                                    shield=self.args.leakage_shield_manifest)
            if self.args.dry_run:
                self.log(f"DRY-RUN would create {name} ({preset}) for {req.marker_name}")
                continue
            try:
                self.jobs.submit(name, spec)
            except (RuntimeError, SystemExit, subprocess.CalledProcessError) as err:
                self.log(f"ERROR creating {name}: {err}")
                ok = False
                continue
            active.append({"name": name, "state": "Queuing"})
            self.log(f"created {name} ({preset}) for {req.marker_name}")
        return ok


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create Xirang milestone evaluation jobs and stage their receipts.")
    p.add_argument("--run-dir", required=True, help="trainer run directory, relative to the shared storage root")
    p.add_argument("--bundle", required=True, help="code bundle the evaluation jobs boot from (storage-relative)")
    p.add_argument("--assets-dir", default="s3_5_panmodal_flagship/milestone_eval_assets",
                   help="evaluation assets directory (storage-relative)")
    p.add_argument("--leakage-shield-manifest", default=None, help="storage-relative shield manifest for cath42")
    p.add_argument("--key-stems", default="", help="comma-separated milestone stems evaluated with --preset key")
    p.add_argument(
        "--all-key",
        action="store_true",
        help="Evaluate every milestone with --preset key, which adds the cath42 stage. A run whose structure "
             "corpus is traversed several times per epoch needs this: cath42 on held-out chains is the only "
             "structure-side generalization signal in the preset, and Delta_cal is computed pure-sequence only, "
             "so without it structure memorization has no detector at any milestone.",
    )
    p.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    p.add_argument("--hub-from-job", default=None, help="existing job whose start command carries the hub address")
    p.add_argument("--log", type=Path, required=True, help="append-only decision log (outside the repository)")
    p.add_argument("--interval", type=float, default=600.0)
    p.add_argument(
        "--shm-size-gib",
        type=float,
        default=DEFAULT_SHM_SIZE_GIB,
        help="Size of the training pod's /dev/shm, against which headroom is reported. The default is the "
             "queue's 8-GPU node type; pass the right one for any other shape rather than letting the report "
             "read as a measurement against a total that does not apply.",
    )
    p.add_argument("--max-active", type=int, default=1, help="evaluation jobs allowed to run or queue at once")
    p.add_argument("--max-attempts", type=int, default=2, choices=range(1, 10), metavar="1..9",
                   help="jobs per request before it is only reported")
    p.add_argument("--dry-run", action="store_true", help="discover and log only: no jobs, no staging")
    p.add_argument("--once", action="store_true", help="run a single cycle; exit 1 if it hit any error")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lock = args.log.with_name(f"{args.log.name}.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another watcher holds {lock.name}") from None
    watcher = Watcher(args, DevMachine(), XirangJobs(bundle=args.bundle, hub_from_job=args.hub_from_job))
    watcher.log(f"start pid={os.getpid()} run_dir={args.run_dir} dry_run={args.dry_run} "
                f"shm_size_gib={args.shm_size_gib:.0f}")
    while True:
        ok = watcher.cycle()
        if args.once:
            return 0 if ok else 1
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
