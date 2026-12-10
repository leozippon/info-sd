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
  build_dual_track_index   after its prerequisite tasks are done, mirror the shards selected by exact/prefix source
                           tags (plus required delta-screen receipts), build a fully hashed index, upload it
"""
from __future__ import annotations

import argparse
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
INDEX_BUILDER = REPO_ROOT / "scripts/panmodal_arena/build_dual_track_index.py"
TRACK_A = "zero_leakage"
TRACK_B = "open_comparable_complement"
LOG_UPLOAD_SEC = 300.0


def _peak_child_rss() -> str:
    """Largest resident set of any finished child process so far (pods have 8 GB; sizing evidence)."""
    return f"peak child RSS {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20:.2f} GiB"


class LeaseLost(RuntimeError):
    pass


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
        self.done.set()
        code, _ = self.hub.post_json(
            f"/work_ack{self.route}", {"lease_token": self.token, "ok": bool(ok), "error": error[-800:]}
        )
        return code


def _shard_rels(hub: Hub, kind: str, shard_id: str, dest_root: Path) -> None:
    """Mirror one sealed shard (manifest, its `.sha256`, and every file in its `files` map)."""
    base = f"{kind}/{shard_id}"
    man = hub.fetch(f"{base}/shard_manifest.json", dest_root / base / "shard_manifest.json")
    hub.fetch(f"{base}/shard_manifest.json.sha256", dest_root / base / "shard_manifest.json.sha256")
    for meta in json.loads(man.read_text(encoding="utf-8"))["files"].values():
        hub.fetch(f"{base}/{meta['file']}", dest_root / base / str(meta["file"]))


PROGRESS_POOLS = {
    "sequence_pool": "seq_shards",
    "struct3d_pool": "struct3d_shards",
    "open_complement_sequence_pool": "seq_open_complement_shards",
    "open_complement_struct3d_pool": "struct3d_open_complement_shards",
}


def _wait_for(lease: LeasedTask, what: str, missing_fn: Any, poll_sec: float = 300.0) -> None:
    while missing := missing_fn():
        if lease.lost.is_set():
            raise LeaseLost(f"lease lost while waiting for {what}")
        print(f"[index] waiting for {len(missing)} {what} (e.g. {missing[0]})", flush=True)
        time.sleep(poll_sec)


def _missing_done_tasks(hub: Hub, task_ids: list[str]) -> list[str]:
    missing = [t for t in task_ids if not hub.exists(f"_work_queue/done/{t}.json")]
    failed = [t for t in missing if hub.exists(f"_work_queue/failed/{t}.json")]
    if failed:
        raise RuntimeError(f"{len(failed)} prerequisite tasks failed (e.g. {failed[0]}); index not built")
    return missing


def _select_index_shards(hub: Hub, include_tags: list[str], mirror: Path) -> dict[str, list[str]]:
    from src.infosd.panmodal_arena.dual_track_index import _source_tag_allowed

    prog = json.loads(hub.fetch("build_progress.json", mirror / ".build_progress.json").read_text(encoding="utf-8"))
    selection = {
        kind: [m["shard_id"] for m in prog[pool]["shards"] if _source_tag_allowed(m["source_tag"], include_source_tags=include_tags)]
        for pool, kind in PROGRESS_POOLS.items()
    }
    for kind in ("seq_shards", "struct3d_shards"):
        for shard_id in selection[kind]:
            hub.fetch(f"{kind}/{shard_id}/shard_manifest.json", mirror / kind / shard_id / "shard_manifest.json")
    return selection


def _required_receipts(selection: dict[str, list[str]], mirror: Path, shield_dir: Path) -> list[str]:
    """Delta-screen receipts needed by Track A shards sealed against a predecessor of the sealed shield."""
    from src.infosd.panmodal_arena.dual_track_index import SHIELD_DELTA_RECEIPTS_DIRNAME, load_shield_lineage

    lineage = load_shield_lineage(shield_dir)
    rels = []
    for kind in ("seq_shards", "struct3d_shards"):
        for shard_id in selection[kind]:
            man = mirror / kind / shard_id / "shard_manifest.json"
            holdout = json.loads(man.read_text(encoding="utf-8"))["decontamination_shields"]["holdout_sha256.bin"]["sha256"]
            if holdout != lineage.current_holdout_sha256:
                rels += [f"{SHIELD_DELTA_RECEIPTS_DIRNAME}/{d}/{kind}/{shard_id}.json" for d in lineage.delta_ids_since[holdout]]
    return rels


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
            lease.run(cmd, log_p)

        elif kind == "struct3d_foldseek_flat":
            db_dir = src / "db"
            db_dir.mkdir()
            if "slice_dir_rel" in task:  # slice directory: fetch its files one by one
                for name in task["slice_files"]:
                    hub.fetch(f"{task['slice_dir_rel']}/{name}", db_dir / name)
            else:
                with tarfile.open(hub.fetch(str(task["slice_rel"]), src / "slice.tar")) as tf:
                    members = tf.getmembers()
                    for m in members:
                        if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                            raise RuntimeError(f"Unsafe member {m.name!r} in slice tar {task['slice_rel']}")
                    tf.extractall(db_dir, members=members)
                (src / "slice.tar").unlink()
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
            for track in task["tracks"]:
                cmd = [
                    *py, str(STREAMER), "stream-struct3d",
                    "--corpus-track", track,
                    "--partition-idx", "0", "--num-partitions", "1",
                    "--foldseek-db-source", f"{task['source_tag']}={db_dir / task['db_prefix_name']}",
                    "--skip-default-ebi-tarballs",
                    "--min-plddt", str(task["min_plddt"]),
                    "--batch-size", "800", "--first-shard-batch-size", "600",
                    *quality,
                    *_common_stream_args(args, hub, f"{tid}_{track[:4]}", work / track, log_p),
                ]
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

        elif kind == "build_dual_track_index":
            mirror = src / "megacorpus"
            _wait_for(lease, "prerequisite tasks", lambda: _missing_done_tasks(hub, task["wait_for_done_task_ids"]))
            selection = _select_index_shards(hub, task["include_source_tags"], mirror)
            receipts = [] if task["certify_delta_layer1_only"] else _required_receipts(selection, mirror, args.shield_dir)
            _wait_for(lease, "delta-screen receipts", lambda: [r for r in receipts if not hub.exists(r)])
            for rel in receipts:
                hub.fetch(rel, mirror / rel)
            for shard_kind, ids in selection.items():
                for shard_id in ids:
                    _shard_rels(hub, shard_kind, shard_id, mirror)
            out_dir = mirror / str(task["index_dir"])
            lease.run([*py, str(INDEX_BUILDER), *task["builder_args"], "--megacorpus-root", str(mirror),
                       "--output-dir", str(out_dir), "--shield-dir", str(args.shield_dir),
                       "--min-free-gib", str(args.min_free_gib), "--allow-root-overlay"], log_p)
            files = sorted(p for p in out_dir.rglob("*") if p.is_file())
            for p in sorted(files, key=lambda q: q.name.endswith(".json")):  # sidecars first, index JSONs last
                hub.stage(f"{task['index_dir']}/{p.relative_to(out_dir)}", p)
        else:
            raise ValueError(f"Unknown task kind {kind!r}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(src, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--shield-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--min-free-gib", type=float, default=2.0)
    ap.add_argument("--max-scratch-gib", type=float, default=36.0)
    ap.add_argument("--lease-sec", type=float, default=900.0)
    ap.add_argument("--max-idle-sec", type=float, default=4 * 3600.0)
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
    wlog(f"worker started (threads={args.threads}, scratch={args.scratch})")
    idle_since = time.time()
    while time.time() - idle_since < args.max_idle_sec:
        try:
            code, doc = hub.post_json(f"/work_pop/{args.worker_id}", {})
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
