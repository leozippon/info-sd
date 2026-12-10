#!/usr/bin/env python3
"""Turn flagship milestone evaluation request markers into supervised Cuihu Spot evaluation jobs.

The trainer's ``--milestone-async-eval-cmd`` only writes a marker (``eval_flagship_milestone.py request``) into its
``milestones/`` directory after sealing each ``ckpt_tok_*.pt``; on Xirang the boot's output sync carries marker and
checkpoint to the run directory on shared storage. This single hub-side process does the rest, once per ``--interval``:

1. list ``<source-root>/milestones/*.eval_request.json`` on the training cluster together with the size, age and
   ``.sha256`` sidecar presence of each named checkpoint (one SSH call);
2. stage at most one settled checkpoint per cycle (sidecar present, unchanged for ``--settle-sec``) onto Cuihu under
   ``<eval-root>/<run_id>/checkpoints/``: the bytes stream source -> hub -> Cuihu through SSH pipes and are hashed on
   the hub on the way (nothing is stored on the hub); the copy is published (``.part`` renamed, sidecar written) only
   when its SHA-256 equals the source sidecar. When the source cluster is Cuihu the checkpoint is evaluated in place;
3. rewrite ``--manifest`` with one task per staged marker (``--preset key`` for stems in ``--key-stems``, otherwise
   ``standard``) running ``scripts/panmodal_arena/run_cuihu_milestone_eval.sh``, and run one cycle of
   ``supervise_cuihu_spot_tasks.Supervisor``, which submits under ``--max-active-gpus``, resubmits after preemption,
   and halts crash loops or tasks that used up ``--max-resubmits`` with an ``ALERT`` line. The evaluation exits 0 only
   when every requested stage has a receipt, so a Succeeded job is a complete milestone evaluation; a stage that keeps
   failing is retried until the resubmit cap halts the task.

Staged checkpoints are never deleted by this process. Stdlib only; start once with ``nohup`` and keep ``--log``,
``--manifest`` and ``--state`` outside the repository.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cluster_ops.supervise_cuihu_spot_tasks import (  # noqa: E402
    COMPUTE_BIN,
    JOB_NAME_PREFIX,
    ClusterError,
    CuihuClient,
    Policy,
    Supervisor,
)
from scripts.panmodal_arena.eval_flagship_milestone import validate_request  # noqa: E402

LISTING_TAG = "INFOSD_REQ"
STAGED_TAG = "INFOSD_STAGED"
MAX_JOB_NAME_LEN = 63
RELAY_CHUNK = 8 << 20
RELAY_MIN_BYTES_PER_SEC = 2_000_000  # relay timeout floor; 8-9 MB/s measured per hop through the hub
SHA256_RE = re.compile(r"[0-9a-f]{64}")
SHELL_SAFE_RE = re.compile(r"[A-Za-z0-9_./-]+")


@dataclass(frozen=True)
class Request:
    """A validated marker plus the observed state of its checkpoint on the source cluster."""

    doc: dict
    marker_name: str
    source_ckpt: str
    size: int  # -1 when the checkpoint is absent
    age_sec: int
    has_sidecar: bool

    @property
    def stem(self) -> str:
        return str(self.doc["milestone_stem"])

    def settled(self, settle_sec: int) -> bool:
        return self.size >= 0 and self.has_sidecar and self.age_sec >= settle_sec


def listing_script(source_root: str) -> str:
    """Remote POSIX shell printing one line per marker: tag, name, base64 marker, checkpoint size, age, sidecar flag."""
    root = shlex.quote(source_root.rstrip("/"))
    return (
        f"now=$(date +%s); for m in {root}/milestones/*.eval_request.json; do [ -f \"$m\" ] || continue; "
        "rel=$(sed -n 's/.*\"checkpoint_relpath\": *\"\\([^\"]*\\)\".*/\\1/p' \"$m\" | head -n1); "
        f"c={root}/\"$rel\"; if [ -n \"$rel\" ] && [ -f \"$c\" ]; then s=$(stat -c %s \"$c\"); "
        "a=$((now - $(stat -c %Y \"$c\"))); else s=-1; a=0; fi; "
        "if [ -f \"$c.sha256\" ]; then h=1; else h=0; fi; "
        f"echo {LISTING_TAG} \"$(basename \"$m\")\" \"$(base64 -w0 \"$m\")\" \"$s\" \"$a\" \"$h\"; done; "
        f"echo {LISTING_TAG}_END"
    )


def parse_listing(text: str, source_root: str) -> tuple[list[Request], list[str]]:
    """Parse `listing_script` output into requests and per-marker errors; fail when the listing is truncated."""
    lines = text.splitlines()
    if f"{LISTING_TAG}_END" not in [ln.strip() for ln in lines]:
        raise ClusterError("request listing is truncated")
    requests: list[Request] = []
    errors: list[str] = []
    for line in lines:
        parts = line.split()
        if len(parts) != 6 or parts[0] != LISTING_TAG:
            continue
        name, b64, size, age, sidecar = parts[1:]
        try:
            doc = validate_request(json.loads(base64.b64decode(b64).decode("utf-8")))
            job_name(doc)
        except ValueError as err:  # includes JSON and UTF-8 decoding errors
            errors.append(f"{name}: {err}")
            continue
        src = str(PurePosixPath(source_root) / doc["checkpoint_relpath"])
        requests.append(Request(doc, name, src, int(size), int(age), sidecar == "1"))
    return requests, errors


def job_name(doc: dict) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", f"{doc['track']}-{doc['milestone_stem']}".lower()).strip("-")
    name = f"{JOB_NAME_PREFIX}mseval-{slug}"
    if len(name) > MAX_JOB_NAME_LEN:
        raise ValueError(f"job name {name!r} exceeds {MAX_JOB_NAME_LEN} characters")
    return name


def staged_paths(eval_root: str, doc: dict) -> tuple[str, str]:
    """Cuihu checkpoint path and evaluation output directory for one request."""
    run_root = PurePosixPath(eval_root) / doc["run_id"]
    ckpt = run_root / "checkpoints" / PurePosixPath(doc["checkpoint_relpath"]).name
    out = run_root / f"{doc['track']}_{doc['milestone_stem']}"
    return str(ckpt), str(out)


def build_task(req: Request, *, ckpt_path: str, out_dir: str, launcher: str, key_stems: set[str], code_root: str) -> dict:
    """Supervisor task; every word is shell-safe (validated markers and `--eval-root/--launcher/--code-root`)."""
    preset = "key" if req.stem in key_stems else "standard"
    words = (launcher, ckpt_path, out_dir, preset, code_root)
    if not all(SHELL_SAFE_RE.fullmatch(w) for w in words):
        raise ValueError(f"unsafe characters in evaluation command words {words}")
    return {"job_name": job_name(req.doc), "cmd": f"/bin/sh -lc 'exec bash {' '.join(words)}'", "gpus": 8}


class Cluster:
    """`compute <cluster> ssh` calls; every failure raises ClusterError."""

    def __init__(self, name: str) -> None:
        self.name = name

    def argv(self, script: str) -> list[str]:
        return [COMPUTE_BIN, self.name, "ssh", "bash", "-lc", script]

    def ssh(self, script: str, *, timeout: int = 300) -> str:
        try:
            proc = subprocess.run(
                self.argv(script), capture_output=True, encoding="utf-8", errors="replace", timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired:
            raise ClusterError(f"{self.name} ssh timed out after {timeout}s") from None
        if proc.returncode != 0:
            raise ClusterError(f"{self.name} ssh exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
        return proc.stdout


def staged_sizes(cluster: Cluster, paths: list[str]) -> dict[str, int]:
    """Sizes of published copies (payload and sidecar present) on the eval cluster, -1 if absent, in one SSH call."""
    if not paths:
        return {}
    script = "\n".join(
        f"if [ -f {shlex.quote(p)} ] && [ -f {shlex.quote(p + '.sha256')} ]; then "
        f"echo {STAGED_TAG} {i} $(stat -c %s {shlex.quote(p)}); else echo {STAGED_TAG} {i} -1; fi"
        for i, p in enumerate(paths)
    )
    found: dict[str, int] = {}
    for line in cluster.ssh(script).splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == STAGED_TAG:
            found[paths[int(parts[1])]] = int(parts[2])
    if len(found) != len(paths):
        raise ClusterError("staged-checkpoint check returned incomplete output")
    return found


def relay_file(source: Cluster, dest: Cluster, src: str, dst: str, size: int) -> str:
    """Copy `src` to `dst` through the hub, hashing in transit; publish only a copy matching the source sidecar."""
    sidecar = source.ssh(f"cat {shlex.quote(src + '.sha256')}").split()
    if not sidecar or not SHA256_RE.fullmatch(sidecar[0].lower()):
        raise ClusterError(f"unreadable source sidecar for {PurePosixPath(src).name}")
    expected = sidecar[0].lower()
    part = dst + ".part"
    parent = str(PurePosixPath(dst).parent)
    sender = subprocess.Popen(source.argv(f"cat {shlex.quote(src)}"), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    receiver = subprocess.Popen(
        dest.argv(f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(part)}"),
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert sender.stdout is not None and receiver.stdin is not None

    def _kill() -> None:
        for proc in (sender, receiver):
            proc.kill()

    timer = threading.Timer(600 + size / RELAY_MIN_BYTES_PER_SEC, _kill)
    timer.start()
    digest, n_bytes = hashlib.sha256(), 0
    try:
        while chunk := sender.stdout.read(RELAY_CHUNK):
            digest.update(chunk)
            n_bytes += len(chunk)
            receiver.stdin.write(chunk)
        receiver.stdin.close()
        rc_recv, rc_send = receiver.wait(), sender.wait()
    except OSError as err:  # broken pipe after a receiver failure or the timeout kill
        _kill()
        sender.wait()
        receiver.wait()
        dest.ssh(f"rm -f {shlex.quote(part)}")
        raise ClusterError(f"relay of {PurePosixPath(src).name} aborted: {err}") from None
    except BaseException:
        _kill()
        raise
    finally:
        timer.cancel()
    got = digest.hexdigest()
    if rc_send != 0 or rc_recv != 0 or n_bytes != size or got != expected:
        dest.ssh(f"rm -f {shlex.quote(part)}")
        raise ClusterError(
            f"relay of {PurePosixPath(src).name} failed: sender rc {rc_send}, receiver rc {rc_recv}, "
            f"{n_bytes}/{size} bytes, sha256 {'match' if got == expected else 'mismatch'}"
        )
    dest.ssh(
        f"[ \"$(stat -c %s {shlex.quote(part)})\" = {int(size)} ] && mv {shlex.quote(part)} {shlex.quote(dst)} && "
        f"printf '%s  %s\\n' {expected} {shlex.quote(PurePosixPath(dst).name)} > {shlex.quote(dst + '.sha256')}"
    )
    return expected


class Watcher:
    def __init__(self, args: argparse.Namespace, source: Cluster, dest: Cluster, supervisor: Supervisor):
        self.args, self.source, self.dest, self.supervisor = args, source, dest, supervisor
        self.key_stems = {s for s in (args.key_stems or "").split(",") if s}
        self.noted: set[str] = set()

    def log(self, message: str) -> None:
        self.supervisor.log(f"[watch] {message}")

    def note_once(self, message: str) -> None:
        if message not in self.noted:
            self.noted.add(message)
            self.log(message)

    def cycle(self, now: float) -> bool:
        """One discovery/staging/supervision pass; returns False when any step hit an error."""
        try:
            listing = self.source.ssh(listing_script(self.args.source_root))
            requests, errors = parse_listing(listing, self.args.source_root)
        except ClusterError as err:
            self.log(f"ERROR request listing: {err}")
            return False
        for err in errors:
            self.note_once(f"ALERT malformed marker {err}")
        in_place = self.source.name == self.dest.name
        targets = {r.marker_name: staged_paths(self.args.eval_root, r.doc) for r in requests}
        try:
            sizes = {} if in_place else staged_sizes(self.dest, [targets[r.marker_name][0] for r in requests])
        except ClusterError as err:
            self.log(f"ERROR staged-checkpoint check: {err}")
            return False

        ok, staged_this_cycle, tasks = True, False, []
        for req in sorted(requests, key=lambda r: r.doc["global_step"]):
            ckpt, out = targets[req.marker_name]
            if in_place:
                if not req.settled(self.args.settle_sec):
                    self.note_once(f"waiting for {req.marker_name} checkpoint to settle")
                    continue
                ckpt = req.source_ckpt
            elif sizes[ckpt] < 0:  # a published copy stays tracked even after the source prunes its checkpoint
                if not req.settled(self.args.settle_sec):
                    self.note_once(f"waiting for {req.marker_name} checkpoint to settle on {self.source.name}")
                    continue
                if staged_this_cycle:
                    continue
                staged_this_cycle = True
                if self.args.dry_run:
                    self.log(f"DRY-RUN would stage {req.marker_name} ({req.size} bytes) -> {ckpt}")
                    continue
                self.log(f"staging {req.marker_name} ({req.size} bytes) -> {ckpt}")
                t0 = time.monotonic()
                try:
                    relay_file(self.source, self.dest, req.source_ckpt, ckpt, req.size)
                except ClusterError as err:
                    self.log(f"ERROR staging {req.marker_name}: {err}")
                    ok = False
                    continue
                dt = max(time.monotonic() - t0, 1e-9)
                self.log(f"staged {req.marker_name} in {dt:.0f}s ({req.size / dt / 1e6:.1f} MB/s), sha256 verified")
            tasks.append(
                build_task(req, ckpt_path=ckpt, out_dir=out, launcher=self.args.launcher,
                           key_stems=self.key_stems, code_root=self.args.code_root)
            )
        write_manifest(Path(self.args.manifest), tasks)
        sup_ok, _ = self.supervisor.run_cycle(now)
        return ok and sup_ok


def write_manifest(path: Path, tasks: list[dict]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(tasks, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Watch milestone eval request markers and supervise Cuihu eval jobs.")
    p.add_argument("--source-cluster", choices=("xirang", "cuihu"), required=True, help="cluster the trainer syncs to")
    p.add_argument("--source-root", required=True, help="trainer output root as seen on the source shared volume")
    p.add_argument("--eval-root", required=True, help="Cuihu directory for staged checkpoints and eval receipts")
    p.add_argument("--launcher", required=True, help="Cuihu path of run_cuihu_milestone_eval.sh")
    p.add_argument("--code-root", required=True, help="Cuihu code tree the evaluation runs from")
    p.add_argument("--key-stems", default="", help="comma-separated milestone stems evaluated with --preset key")
    p.add_argument("--manifest", type=Path, required=True, help="generated supervisor task list")
    p.add_argument("--state", type=Path, required=True, help="supervisor state (resubmit counts, complete flags)")
    p.add_argument("--log", type=Path, required=True, help="append-only decision log")
    p.add_argument("--interval", type=float, default=600.0)
    p.add_argument("--settle-sec", type=int, default=600, help="checkpoint must be unchanged this long before staging")
    p.add_argument("--max-resubmits", type=int, default=6)
    p.add_argument("--fast-fail-sec", type=int, default=300)
    p.add_argument("--min-gap-sec", type=int, default=240)
    p.add_argument("--max-active-gpus", type=int, default=None, help="pool-wide GPU cap for admitting submits")
    p.add_argument("--dry-run", action="store_true", help="discover and log only: no staging, submits or state writes")
    p.add_argument("--once", action="store_true", help="run a single cycle; exit 1 if it hit any error")
    args = p.parse_args(argv)
    for flag in ("eval_root", "launcher", "code_root"):
        if not SHELL_SAFE_RE.fullmatch(getattr(args, flag)) or not getattr(args, flag).startswith("/"):
            p.error(f"--{flag.replace('_', '-')} must be an absolute path of [A-Za-z0-9_./-]")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lock = args.state.with_name(f"{args.state.name}.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another watcher or supervisor holds {lock.name}") from None
    policy = Policy(args.max_resubmits, args.fast_fail_sec, args.min_gap_sec, args.max_active_gpus)
    supervisor = Supervisor(args.manifest, args.state, args.log, CuihuClient(), policy, args.dry_run)
    watcher = Watcher(args, Cluster(args.source_cluster), Cluster("cuihu"), supervisor)
    watcher.log(f"start pid={os.getpid()} source={args.source_cluster} dry_run={args.dry_run} {policy}")
    while True:
        ok = watcher.cycle(time.time())
        if args.once:
            return 0 if ok else 1
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
