#!/usr/bin/env python3
"""Leased work-queue drainer for MegaCorpus ingestion on a 0-GPU Xirang CPU pod.

The pod has no shared-storage mount: every input (sequence chunks, Foldseek slices, quality maps, sealed shards)
is fetched from the MegaCorpus hub (`GET /file/<rel>` under the megacorpus root) into local scratch, and every
output goes back through the hub (`/upload/<kind>/<shard_id>` from the streaming workers, `PUT /stage_file/<rel>`
for receipts, indices and logs). The hub address and token come from `MEGACORPUS_HUB_URL` / `MEGACORPUS_HUB_TOKEN`.

Each popped task carries a lease token. A renewal thread extends the lease every `lease_sec / 3`; if the hub answers
`409 lease_lost` (the lease expired and the task was handed to another worker), the running subprocess is killed and
the task is abandoned without an ack, so a task never runs to completion twice concurrently.

Task kinds:
  named_seq_chunk          one FASTA chunk -> `stream-sequences` (Track A, or Track B complement-evicted-only)
  struct3d_foldseek_flat   one Foldseek flat-DB slice tar -> `stream-struct3d` with an explicit quality source
  shield_delta_screen      one sealed Track A shard -> `delta-screen` receipt under `shield_delta_screens/`
  sidecar_heavy_staging    one memory-heavy staging step of `megacorpus_ingest_orchestrator.py`, which streams its
                           inputs from the hub and stages its outputs back; the task declares `mem_gib` and
                           `scratch_gib`, and a worker whose address-space cap or `--max-scratch-gib` is smaller fails
                           it explicitly. Only GPU-pod sidecar workers list this kind (`megacorpus_ingest_sidecar.sh`);
                           an empty `--task-kinds` means every other kind.

Dual-track indices are not queue tasks: they read every selected shard (~40 GB for the provisional index), more
scratch than a 4C/8G pod has, so they are built where the megacorpus root is mounted (`run_megacorpus_ingest_plan.sh
index`).

Before popping a task the worker requires `--min-free-gib + --max-scratch-gib` free on its scratch filesystem, so a
worker sharing a disk (for example a sidecar in a GPU pod) never takes work that could eat into the reserve.

Workers outlive code updates (a sidecar runs as long as its GPU job). With `--code-pointer`, a hub file naming the
current code bundle, the worker checks it between tasks and exits with `EXIT_CODE_MOVED` when it names a bundle other
than `--code-rel`, its own; the boot script then restarts it on the new bundle.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
import contextlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
STREAMER = REPO_ROOT / "scripts/panmodal_arena/stream_xirang_panmodal_megacorpus.py"
ORCHESTRATOR = REPO_ROOT / "scripts/panmodal_arena/xirang/megacorpus_ingest_orchestrator.py"
HEAVY_STAGING = "sidecar_heavy_staging"
ORDINARY_TASK_KINDS = ("named_seq_chunk", "struct3d_foldseek_flat", "shield_delta_screen")
TRACK_A = "zero_leakage"
TRACK_B = "open_comparable_complement"
LOG_UPLOAD_SEC = 300.0
CODE_CHECK_SEC = 300.0
EXIT_CODE_MOVED = 75
# Worker ids (whitespace-separated) the operator retires: a listed worker exits between tasks, as at its idle limit,
# e.g. one whose scratch filesystem cannot hold the tasks it takes. Read with the code pointer.
RETIRED_WORKERS_REL = "_work_queue/retired_workers.txt"


def _peak_child_rss() -> str:
    """Largest resident set of any finished child process so far (pods have 8 GB; sizing evidence)."""
    return f"peak child RSS {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20:.2f} GiB"


class LeaseLost(RuntimeError):
    pass


class _CountingReader:
    """File-like wrapper that counts the bytes read through it, out of `size` announced (-1: unknown)."""

    def __init__(self, raw: Any, size: int) -> None:
        self.raw, self.size, self.n, self.at_end = raw, size, 0, False

    def read(self, size: int = -1) -> bytes:
        b = self.raw.read(size)
        self.n += len(b)
        self.at_end |= not b and size != 0
        return b


class Hub:
    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self.headers = {"X-Megacorpus-Token": token}

    def post_json(self, route: str, body: dict[str, Any], *, timeout: float = 60.0) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.url}{route}",
            data=json.dumps(body).encode("utf-8"),
            headers={**self.headers, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as exc:
            return int(exc.code), json.loads(exc.read().decode("utf-8") or "{}")

    def exists(self, rel: str) -> bool:
        req = urllib.request.Request(f"{self.url}/file/{urllib.parse.quote(rel)}", headers=self.headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read(1)
                return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise

    def fetch(self, rel: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.part")
        req = urllib.request.Request(f"{self.url}/file/{urllib.parse.quote(rel)}", headers=self.headers, method="GET")
        with urllib.request.urlopen(req, timeout=900) as resp, tmp.open("wb") as fh:
            want = int(resp.headers.get("Content-Length", "-1"))
            shutil.copyfileobj(resp, fh, length=8 << 20)
        got = tmp.stat().st_size
        if want >= 0 and got != want:
            raise RuntimeError(f"Truncated hub download {rel}: {got} of {want} bytes")
        os.replace(tmp, dest)
        return dest

    def read_text(self, rel: str) -> str:
        req = urllib.request.Request(f"{self.url}/file/{urllib.parse.quote(rel)}", headers=self.headers, method="GET")
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read().decode("utf-8")

    @contextlib.contextmanager
    def stream(self, rel: str) -> Iterator[_CountingReader]:
        """Read a hub file front to back without a local copy. A stream read to its end must hold exactly the
        announced length, so a short stream fails; a reader may also stop early (it then took what it needed)."""
        req = urllib.request.Request(f"{self.url}/file/{urllib.parse.quote(rel)}", headers=self.headers, method="GET")
        with urllib.request.urlopen(req, timeout=900) as resp:
            counted = _CountingReader(resp, int(resp.headers.get("Content-Length", "-1")))
            yield counted
        if counted.at_end and counted.size >= 0 and counted.n != counted.size:
            raise RuntimeError(f"Truncated hub stream {rel}: {counted.n} of {counted.size} bytes")

    def extract_tar(self, rel: str, dest_dir: Path) -> None:
        """Extract a tar from the hub while it streams in, so no copy of the tar itself takes scratch space; an
        unsafe member path or a short stream fails the task."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        with self.stream(rel) as counted:
            with tarfile.open(fileobj=counted, mode="r|") as tf:
                for m in tf:
                    if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                        raise RuntimeError(f"Unsafe member {m.name!r} in tar {rel}")
                    tf.extract(m, dest_dir)
            while counted.read(8 << 20):  # the tar's end-of-archive padding
                pass

    def stage(self, rel: str, src: Path) -> None:
        size = src.stat().st_size
        with src.open("rb") as fh:
            req = urllib.request.Request(
                f"{self.url}/stage_file/{urllib.parse.quote(rel)}",
                data=fh,
                headers={**self.headers, "Content-Length": str(size), "Content-Type": "application/octet-stream"},
                method="PUT",
            )
            with urllib.request.urlopen(req, timeout=1800) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
        if int(doc.get("size_bytes", -1)) != size:
            raise RuntimeError(f"Hub staged {doc.get('size_bytes')} of {size} bytes for {rel}")


class LeasedTask:
    """Renews the task lease in the background; kills the running subprocess if the lease is lost."""

    def __init__(self, hub: Hub, worker_id: str, task: dict[str, Any], lease_sec: float) -> None:
        self.hub = hub
        self.route = f"/{worker_id}/{task['task_id']}"
        self.token = str(task["lease_token"])
        self.lease_sec = lease_sec
        self.period = max(10.0, lease_sec / 3.0)
        self.lost = threading.Event()
        self.done = threading.Event()
        self.proc: subprocess.Popen[bytes] | None = None
        self.thread = threading.Thread(target=self._renew_loop, daemon=True)
        self.thread.start()

    def _renew_loop(self) -> None:
        while not self.done.wait(self.period):
            try:
                code, _ = self.hub.post_json(f"/work_renew{self.route}", {"lease_token": self.token})
            except Exception:
                continue  # transient; the lease still has 2/3 of its length left
            if code == 409:
                self.lost.set()
                if self.proc is not None and self.proc.poll() is None:
                    self.proc.kill()
                return

    def run(self, cmd: list[str], log_p: Path) -> None:
        if self.lost.is_set():
            raise LeaseLost("lease lost before subprocess start")
        with log_p.open("ab") as lf:
            self.proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, cwd=str(REPO_ROOT))
            rc = self.proc.wait()
        if self.lost.is_set():
            raise LeaseLost(f"lease lost; subprocess killed (rc={rc})")
        if rc != 0:
            raise RuntimeError(f"{Path(cmd[2]).name} {cmd[3]} exited with rc={rc}")

    def ack(self, ok: bool, error: str = "") -> int:
        """Report the outcome; an unreachable hub (restarting, or down) is retried every renewal period for one lease
        length, after which the hub reclaims the task anyway. Returns the HTTP status, 0 if the hub never answered;
        never raises, so a hub outage costs this task, not the worker."""
        self.done.set()
        give_up = time.monotonic() + self.lease_sec
        while True:
            try:
                code, _ = self.hub.post_json(
                    f"/work_ack{self.route}", {"lease_token": self.token, "ok": bool(ok), "error": error[-800:]}
                )
                return code
            except Exception:  # noqa: BLE001 - transport or garbled-response errors alike: wait for the hub
                if time.monotonic() + self.period > give_up:
                    return 0
                time.sleep(self.period)


def retired(hub: Hub, worker_id: str) -> bool:
    """Whether the operator's retire list names this worker; a missing list names none."""
    try:
        return worker_id in hub.read_text(RETIRED_WORKERS_REL).split()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def _shard_rels(hub: Hub, kind: str, shard_id: str, dest_root: Path) -> None:
    """Mirror one sealed shard (manifest, its `.sha256`, and every file in its `files` map)."""
    base = f"{kind}/{shard_id}"
    man = hub.fetch(f"{base}/shard_manifest.json", dest_root / base / "shard_manifest.json")
    hub.fetch(f"{base}/shard_manifest.json.sha256", dest_root / base / "shard_manifest.json.sha256")
    for meta in json.loads(man.read_text(encoding="utf-8"))["files"].values():
        hub.fetch(f"{base}/{meta['file']}", dest_root / base / str(meta["file"]))


def _common_stream_args(args: argparse.Namespace, hub: Hub, tid: str, work: Path, log_p: Path) -> list[str]:
    return [
        "--shield-dir", str(args.shield_dir),
        "--work-dir", str(work),
        "--hub-url", hub.url,
        "--hub-token", hub.headers["X-Megacorpus-Token"],
        "--worker-tag", tid,
        "--threads", str(args.threads),
        "--min-free-gib", str(args.min_free_gib),
        "--max-scratch-gib", str(args.max_scratch_gib),
        "--allow-root-overlay-scratch",
        "--log-path", str(log_p),
    ]


def run_task(args: argparse.Namespace, hub: Hub, lease: LeasedTask, task: dict[str, Any], log_p: Path) -> None:
    tid, kind = str(task["task_id"]), str(task["kind"])
    work = args.scratch / "work" / tid
    src = args.scratch / "src" / tid
    for d in (work, src):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    py = [sys.executable, "-u"]
    try:
        if kind == "named_seq_chunk":
            chunk = hub.fetch(str(task["chunk_rel"]), src / Path(str(task["chunk_rel"])).name)
            track = str(task["corpus_track"])
            cmd = [
                *py, str(STREAMER), "stream-sequences",
                "--corpus-track", track,
                "--partition-idx", "0", "--num-partitions", "1",
                "--named-seq-source", f"{task['source_tag']}={chunk}",
                "--first-shard-target-tokens", "35000000", "--shard-target-tokens", "40000000",
                *_common_stream_args(args, hub, tid, work, log_p),
            ]
            if track == TRACK_B:
                cmd.append("--complement-shield-evicted-only")
            if task.get("split_fasta_fragments"):
                cmd.append("--split-fasta-fragments")
            for key in ("source_records", "source_cluster_kind"):
                if task.get(key):
                    cmd += [f"--{key.replace('_', '-')}", str(task[key])]
            lease.run(cmd, log_p)

        elif kind == "struct3d_foldseek_flat":
            db_dir = src / "db"
            db_dir.mkdir()
            if "slice_dir_rel" in task:  # slice directory: fetch its files one by one
                for name in task["slice_files"]:
                    hub.fetch(f"{task['slice_dir_rel']}/{name}", db_dir / name)
            else:
                hub.extract_tar(str(task["slice_rel"]), db_dir)
            quality: list[str] = []
            if task["quality"] == "experimental_structure":
                quality = ["--experimental-structures"]
            elif task["quality"] == "afdb_cluster_rep_plddt":
                quality = ["--afdb50-reps-tsv", str(hub.fetch(str(task["quality_rel"]), src / "reps.tsv.gz"))]
            elif task["quality"] == "per_entry_quality_tsv":
                tsv = hub.fetch(str(task["quality_rel"]), src / "entry_quality.tsv")
                quality = ["--entry-quality-tsv", str(tsv), "--min-ptm", str(task["min_ptm"])]
            else:
                raise ValueError(f"Unknown quality source {task['quality']!r}")
            # both tracks come from one pass: Track A publishes its shield-evicted chains as the Track B complement
            same_pass = set(task["tracks"]) == {TRACK_A, TRACK_B}
            for track in [TRACK_A] if same_pass else task["tracks"]:
                cmd = [
                    *py, str(STREAMER), "stream-struct3d",
                    "--corpus-track", track,
                    "--partition-idx", str(task.get("partition_idx", 0)),
                    "--num-partitions", str(task.get("num_partitions", 1)),
                    "--foldseek-db-source", f"{task['source_tag']}={db_dir / task['db_prefix_name']}",
                    "--skip-default-ebi-tarballs",
                    "--min-plddt", str(task["min_plddt"]),
                    "--batch-size", "800", "--first-shard-batch-size", "600",
                    *quality,
                    *_common_stream_args(args, hub, f"{tid}_{track[:4]}", work / track, log_p),
                ]
                if same_pass:
                    cmd += ["--same-pass-complement-tag", f"{tid}_{TRACK_B[:4]}"]
                if track == TRACK_B:
                    cmd.append("--complement-shield-evicted-only")
                lease.run(cmd, log_p)

        elif kind == "shield_delta_screen":
            shard_kind, shard_id = str(task["shard_kind"]), str(task["shard_id"])
            _shard_rels(hub, shard_kind, shard_id, src)
            receipt_rel = str(task["receipt_rel"])
            receipt = work / Path(receipt_rel).name
            lease.run(
                [
                    *py, str(STREAMER), "delta-screen",
                    "--shard-dir", str(src / shard_kind / shard_id),
                    "--shard-kind", shard_kind,
                    "--shield-dir", str(args.shield_dir),
                    "--delta-id", str(task["delta_id"]),
                    "--work-dir", str(work / "tmp"),
                    "--receipt-path", str(receipt),
                    "--threads", str(args.threads),
                ],
                log_p,
            )
            hub.stage(f"{receipt_rel}.sha256", receipt.with_name(f"{receipt.name}.sha256"))
            hub.stage(receipt_rel, receipt)

        elif kind == HEAVY_STAGING:
            mem_gib, scratch_gib = float(task["mem_gib"]), float(task["scratch_gib"])
            as_cap = resource.getrlimit(resource.RLIMIT_AS)[0]
            if as_cap < 0 or mem_gib > as_cap / 2**30 or scratch_gib > args.max_scratch_gib:
                raise RuntimeError(
                    f"task needs {mem_gib:g} GiB memory and {scratch_gib:g} GiB scratch; this worker has an address-space "
                    f"cap of {'none' if as_cap < 0 else f'{as_cap / 2**30:g} GiB'} and {args.max_scratch_gib:g} GiB scratch"
                )
            step, *step_args = [str(a) for a in task["argv"]]
            lease.run(
                [*py, str(ORCHESTRATOR), step, "--scratch-dir", str(work), "--mem-gib", str(mem_gib),
                 "--scratch-gib", str(scratch_gib), *step_args],
                log_p,
            )

        else:
            raise ValueError(f"Unknown task kind {kind!r}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(src, ignore_errors=True)


def task_kinds_to_take(spec: str) -> list[str]:
    """The kinds a worker asks the hub for: those named, or every kind but sidecar-only heavy staging."""
    return [k.strip() for k in spec.split(",") if k.strip()] or list(ORDINARY_TASK_KINDS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--shield-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--min-free-gib", type=float, default=2.0, help="Free space every task must leave untouched.")
    ap.add_argument("--max-scratch-gib", type=float, default=36.0, help="Largest scratch one task may use.")
    ap.add_argument(
        "--task-kinds",
        default="",
        help="Comma-separated task kinds to take (e.g. named_seq_chunk where scratch is small); empty takes every kind "
        f"but {HEAVY_STAGING}, which must be named.",
    )
    ap.add_argument("--lease-sec", type=float, default=900.0)
    ap.add_argument("--max-idle-sec", type=float, default=4 * 3600.0)
    ap.add_argument("--code-pointer", default="", help="Hub file naming the current code bundle (empty: no checks).")
    ap.add_argument("--code-rel", default="", help="The code bundle this worker runs.")
    args = ap.parse_args()
    hub = Hub(os.environ["MEGACORPUS_HUB_URL"], os.environ["MEGACORPUS_HUB_TOKEN"])
    log_p = args.scratch / "logs" / f"{args.worker_id}.log"
    log_p.parent.mkdir(parents=True, exist_ok=True)

    def wlog(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [{args.worker_id}] {msg}\n"
        with log_p.open("a", encoding="utf-8") as fh:
            fh.write(line)
        print(line, end="", flush=True)

    def upload_log_loop() -> None:
        while True:
            time.sleep(LOG_UPLOAD_SEC)
            try:
                hub.stage(f"logs/ingest_workers/{args.worker_id}.log", log_p)
            except Exception:
                pass

    threading.Thread(target=upload_log_loop, daemon=True).start()
    as_cap = resource.getrlimit(resource.RLIMIT_AS)[0]
    wlog(
        f"worker started (threads={args.threads}, scratch={args.scratch}, nice={os.nice(0)}, "
        f"cpus={sorted(os.sched_getaffinity(0))}, as_cap_gib={'none' if as_cap < 0 else round(as_cap / 2**30, 1)})"
    )
    idle_since, disk_gated, code_checked = time.time(), False, 0.0
    need_gib = args.min_free_gib + args.max_scratch_gib
    task_kinds = task_kinds_to_take(args.task_kinds)
    while time.time() - idle_since < args.max_idle_sec:
        if args.code_pointer and time.time() - code_checked >= CODE_CHECK_SEC:
            code_checked = time.time()
            try:
                current = hub.read_text(args.code_pointer).strip()
            except Exception as exc:  # the hub may be restarting; keep the running code
                wlog(f"code pointer unreadable ({exc}); keeping {args.code_rel}")
                current = args.code_rel
            if current != args.code_rel:
                wlog(f"code bundle is now {current}; exiting to restart on it")
                hub.stage(f"logs/ingest_workers/{args.worker_id}.log", log_p)
                return EXIT_CODE_MOVED
            try:
                retire = retired(hub, args.worker_id)
            except Exception as exc:  # the hub may be restarting; keep working
                wlog(f"retire list unreadable ({exc}); keeping on")
                retire = False
            if retire:
                wlog(f"listed in {RETIRED_WORKERS_REL}; retiring")
                hub.stage(f"logs/ingest_workers/{args.worker_id}.log", log_p)
                return 0
        free_gib = shutil.disk_usage(args.scratch).free / 2**30
        if free_gib < need_gib:  # never pop work that could eat into the reserve; counts as idle time
            if not disk_gated:
                wlog(f"scratch free {free_gib:.1f} GiB < {need_gib:.1f} GiB needed; not taking tasks")
            disk_gated = True
            time.sleep(60.0)
            continue
        disk_gated = False
        try:
            code, doc = hub.post_json(f"/work_pop/{args.worker_id}", {"kinds": task_kinds})
        except Exception as exc:
            wlog(f"work_pop transient error: {exc}")
            time.sleep(30.0)
            continue
        task = doc.get("task") if code == 200 else None
        if not task:
            time.sleep(60.0)
            continue
        idle_since = time.time()
        tid = str(task["task_id"])
        wlog(f"task {tid} kind={task['kind']} source_tag={task.get('source_tag', '-')} started")
        lease = LeasedTask(hub, args.worker_id, task, args.lease_sec)
        t0 = time.time()
        try:
            run_task(args, hub, lease, task, log_p)
        except LeaseLost as exc:
            lease.done.set()
            wlog(f"task {tid} abandoned: {exc}")
            continue
        except Exception as exc:
            code = lease.ack(False, f"{type(exc).__name__}: {exc}")
            wlog(f"task {tid} FAILED after {time.time() - t0:.0f}s (ack http {code}, {_peak_child_rss()}): {exc}")
            continue
        code = lease.ack(True)
        wlog(f"task {tid} done in {time.time() - t0:.0f}s (ack http {code}, {_peak_child_rss()})")
        idle_since = time.time()
    wlog("idle limit reached; exiting")
    hub.stage(f"logs/ingest_workers/{args.worker_id}.log", log_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
