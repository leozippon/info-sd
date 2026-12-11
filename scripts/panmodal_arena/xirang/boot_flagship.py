#!/usr/bin/env python3
"""Xirang GPU-node boot for the multi-node flagship trainer (`run_panmodal_flagship.py`).

Xirang GPU pods mount no shared storage: every input and output moves through the authenticated HTTP file hub that
serves `/home/dataset-assist-0/liuzipeng` from the lightweight dev machine (`/file/<rel>` GET/PUT, `/tar_exact/<dir>`).
The job's start command (rendered by `launch_flagship_job.py`) downloads the code bundle, puts `INFOSD_HUB_URL`,
`INFOSD_HUB_TOKEN` and `INFOSD_LAUNCH_SPEC` into the environment and executes this file; the secrets stay in that
environment, are stripped from the trainer's environment, and are never written to disk or logs.

Per node, the boot:
  1. reads the launch spec JSON (no secrets) from the hub;
  2. stages Python deps, InfiniBand user-space libraries, the corpus index directory and the evaluation bundle into
     `/dev/shm`: node 0 from the hub, together with the resume checkpoint when
     `<run_dir>/checkpoints/<track>/ckpt_latest.pt` is sealed on shared storage, the other nodes from node 0's relay;
  3. streams outputs back to `<run_dir>` (node 0: the whole output tree minus `sync_exclude_globs`; other nodes:
     their own logs), appends per-node GPU/host telemetry, and materializes operator control files placed under
     `<run_dir>/control/` (`trigger_wsd_bifurcation.json`, `stop_and_checkpoint.json`) into the trainer output root;
  4. trains epoch by epoch, each epoch on the corpus shards its plan names (`epoch_shard_plan.py` holds the contract
     with the trainer). Node 0 (`lead_epochs`) takes the epoch from its rolling checkpoint's data cursor (0 without
     one), computes the plan from the launch spec's `seed` and `epoch_plan`, frees, stages and verifies the shards from the hub
     (`stage_epoch_shards.py`) and publishes the epoch on its relay with the plan's and the checkpoint's digests. The
     other nodes (`follow_epochs`) copy node 0's checkpoint, compute the same plan, stage it from the relay and report
     back, and every node then runs `torchrun` with `--epoch-plan-json`. When the trainer exits 0 leaving an
     `epoch_boundary.json` whose `completed_epoch` is the epoch just trained, the next epoch is staged and trained;
     any other exit ends the job with the trainer's return code after a final sync. Every staging appends its shard
     and byte counts to `logs/node<r>_shard_staging.jsonl` in `<run_dir>`.

A launch spec with a `milestone_eval` block instead runs one milestone evaluation on a single node
(`run_milestone_eval`): it stages the evaluation assets and the checkpoint (digest-checked against its sidecar),
reuses stage receipts an earlier attempt left in `<run_dir>`, runs `eval_flagship_milestone.py run` on all GPUs,
uploads the receipts (`milestone_summary.json` last) with the log and GPU telemetry to `<run_dir>`, and exits with
the evaluation's return code: 0 only when every requested stage has a receipt.
"""
from __future__ import annotations

import fnmatch
import hashlib
import http.server
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

SHM_ROOT = Path("/dev/shm/infosd_flagship")
REPO_DIR = SHM_ROOT / "repo"
CONTROL_FILENAMES = ("trigger_wsd_bifurcation.json", "stop_and_checkpoint.json")
APPLIED_CONTROL_FILENAME = "applied.json"
DEFAULT_INDEX_FILENAME = "track_a_zero_leakage_index.json"
MILESTONE_CKPT_GLOB = "ckpt_tok_*.pt"
# Milestone-evaluation inputs, relative to the assets directory on shared storage
EVAL_ASSET_ARGS = {
    "--natural-bundle-dir": "natural_bundle",
    "--domainome-cohort-json": "domainome_cohort.json",
    "--proteingym-ref-csv": "proteingym/DMS_substitutions.csv",
    "--proteingym-dms-dir": "proteingym/DMS_ProteinGym_substitutions",
    "--cath42-dir": "cath42",
}
EVAL_SUMMARY_FILENAME = "milestone_summary.json"
EVAL_TELEMETRY_INTERVAL_SEC = 10.0
CHILD_ENV_DROP = ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                  "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE")
RELAY_PORT = 18779
# MegaCorpus ingestion sidecar launcher on shared storage and its arguments: worker count, CPU list (the cores the
# trainer's ranks leave idle on a 96-core training node); the job name is appended as the workers' label
INGEST_SIDECAR_REL = "scripts/xirang_jobs/megacorpus_ingest_sidecar_boot.sh"
INGEST_SIDECAR_ARGS_BY_GPUS = {8: ("20", "16-95"), 4: ("8", "16-47")}  # workers and CPU list for a 96/48-core pod
INGEST_SIDECAR_LEAD_WORKERS = "8"
INGEST_WORKER_SCRIPT = b"megacorpus_ingest_worker.py"
INGEST_SIDECAR_FETCH_LIMIT_SEC = 30.0
INGEST_SIDECAR_RETRY_SEC = 1800.0
LOOP_INTERVAL_SEC = 30.0
# Node 0 and its peers wait up to RELAY_WAIT_SEC for each other (an epoch's staging included), polling every
# RELAY_POLL_SEC; node 0 keeps its relay up for STOP_NOTICE_SEC after ending the job so that every peer learns of it
RELAY_POLL_SEC = 5.0
RELAY_WAIT_SEC = 4 * 3600.0
STOP_NOTICE_SEC = 600.0
CHUNK = 8 * 1024 * 1024


def log(msg: str) -> None:
    print(f"[flagship-boot {time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}", flush=True)


class Hub:
    """Minimal client for the shared-storage file hub; the token is only ever sent as a request header."""

    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self._hdr = {"X-Arena-Token": token}

    def _open(self, path: str, timeout: float = 600.0):
        return urllib.request.urlopen(urllib.request.Request(f"{self.url}{path}", headers=self._hdr), timeout=timeout)

    def open_file(self, rel: str):
        """A readable stream of one stored file; HTTP errors (404 included) raise."""
        return self._open(f"/file/{rel}")

    def read_bytes(self, rel: str, timeout: float = 60.0) -> bytes | None:
        try:
            with self._open(f"/file/{rel}", timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def download(self, rel: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.part")
        with self._open(f"/file/{rel}") as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh, CHUNK)
        os.replace(tmp, dest)

    def untar_file(self, rel: str, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        with self._open(f"/file/{rel}") as resp, tarfile.open(fileobj=resp, mode="r|*") as tf:
            tf.extractall(dest)

    def untar_dir(self, rel: str, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        with self._open(f"/tar_exact/{rel}") as resp, tarfile.open(fileobj=resp, mode="r|") as tf:
            tf.extractall(dest)

    def sha256(self, rel: str) -> str:
        """Stream a stored file back from shared storage and return its SHA-256."""
        digest = hashlib.sha256()
        with self._open(f"/file/{rel}", timeout=7200) as resp:
            for chunk in iter(lambda: resp.read(CHUNK), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def upload(self, rel: str, body, size: int) -> None:
        req = urllib.request.Request(
            f"{self.url}/file/{rel}", data=body, method="PUT", headers={**self._hdr, "Content-Length": str(size)}
        )
        with urllib.request.urlopen(req, timeout=7200) as resp:
            if resp.status != 200:
                raise RuntimeError(f"upload of {rel} returned HTTP {resp.status}")


def ingest_sidecar_args(spec: dict, node_rank: int) -> tuple[str, str] | None:
    """Worker count and CPU list to ask the ingestion sidecar launcher for on this pod, or None for no sidecar.

    Node 0 keeps the run's rolling and milestone checkpoints in the same `/dev/shm` the sidecar takes its scratch
    from (about 270 GiB of 480 at flagship size), so it asks for fewer workers than a peer node. The sidecar caps
    whatever is asked for by its own free-memory rule, which is what holds a peer node to about 18.

    **No sidecar runs unless a job asks for one with `"ingest_sidecar": true`, and a long run should not ask.**
    The default was the other way around until a sidecar fleet on a GPU pod overran that pod's training reserve in
    `/dev/shm` by up to 24 GiB and cost the ingestion owner 21 structure tasks. The free-space guard cannot prevent
    this: it is evaluated when a shard is published, so nothing bounds consumption between publishes. A flagship
    pod has no margin for that -- node 0 holds about 270 GiB of checkpoints plus its resident corpus shards in the
    same 480 GiB -- and the exposure runs for the whole fourteen days while the ingestion it would help is finished
    in the first few. Post-seal ingestion belongs on dedicated CPU pods, which have no training reserve to overrun.

    The throughput argument that once justified the default still holds and is still not the deciding one: sidecar
    bursts land on the trainer's tail rather than its median, every rank of a synchronous step waits for the
    slowest, and the chance some node is stalling grows with the node count. Measured at 1x on four nodes the
    effect was inside 2.3 per cent. That is a cost worth paying for ingestion throughput; an unbounded co-tenant in
    the checkpoint filesystem is not, which is why this is now opt-in and why opting in needs a reason in writing.
    """
    if not bool(spec.get("ingest_sidecar", False)):
        return None
    workers, cpus = INGEST_SIDECAR_ARGS_BY_GPUS[int(spec.get("gpus_per_node", 8))]
    return (INGEST_SIDECAR_LEAD_WORKERS if int(node_rank) == 0 else workers, cpus)


def start_ingest_sidecar(hub: Hub, job_name: str, args: tuple[str, str], record_path: Path) -> None:
    """Best-effort MegaCorpus ingestion sidecar on the cores training leaves idle; it never delays or fails the job.

    The sidecar launcher is fetched from the hub and started detached in its own directory with every stream on
    /dev/null. This call returns within `INGEST_SIDECAR_FETCH_LIMIT_SEC` whatever happens: a missing file, a failed
    or slow fetch and the launcher's exit status change nothing for training. A hub too busy to serve the launcher
    at boot is asked again in the background for `INGEST_SIDECAR_RETRY_SEC`. Each attempt's outcome is appended to
    `record_path`, which is synced with the node's logs: it is the only trace of whether this node started one."""

    def record(event: str, **detail: object) -> None:
        log(f"ingestion sidecar: {event} {detail or ''}")
        line = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **detail}
        with record_path.open("a") as fh:
            fh.write(json.dumps(line) + "\n")

    def fetch_and_start() -> None:
        give_up = time.monotonic() + INGEST_SIDECAR_RETRY_SEC
        while True:
            try:
                body = hub.read_bytes(INGEST_SIDECAR_REL, timeout=INGEST_SIDECAR_FETCH_LIMIT_SEC)
                if body is None:
                    record("launcher_not_on_hub")
                    return
                work = Path(tempfile.mkdtemp(prefix="infosd_sidecar.", dir="/tmp"))
                (work / "boot.sh").write_bytes(body)
                subprocess.Popen(
                    ["bash", "boot.sh", *args, job_name], cwd=work,
                    env={**os.environ, "TMPDIR": str(work)}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, start_new_session=True,
                )
                record("launcher_started", args=list(args))
                return
            except Exception as exc:  # noqa: BLE001 - nothing the sidecar does may reach training
                try:
                    record("launcher_start_failed", error=type(exc).__name__)
                except OSError:
                    return
                if time.monotonic() >= give_up:
                    return
                time.sleep(INGEST_SIDECAR_FETCH_LIMIT_SEC)

    starter = threading.Thread(target=fetch_and_start, name="ingest_sidecar", daemon=True)
    starter.start()
    starter.join(INGEST_SIDECAR_FETCH_LIMIT_SEC)


def stage_from_hub(hub: Hub, spec: dict) -> None:
    """Node 0: pull the index directory, the eval bundle and any resume checkpoint from the hub (shards: per epoch)."""
    t0 = time.monotonic()
    hub.untar_dir(spec["index_dir"], SHM_ROOT / "mc" / "indices")
    log(f"staged the corpus index in {time.monotonic() - t0:.0f}s")
    if spec.get("eval_bundle_tar"):
        hub.untar_file(spec["eval_bundle_tar"], SHM_ROOT / "eval_bundle")
    ckpt_rel = f"{spec['run_dir']}/checkpoints/{spec['track']}/ckpt_latest.pt"
    if hub.read_bytes(f"{ckpt_rel}.sha256") is not None:
        t1 = time.monotonic()
        local_ckpt = SHM_ROOT / "out" / "checkpoints" / spec["track"] / "ckpt_latest.pt"
        hub.download(ckpt_rel, local_ckpt)
        hub.download(f"{ckpt_rel}.sha256", Path(f"{local_ckpt}.sha256"))
        log(f"hydrated resume checkpoint ({local_ckpt.stat().st_size / 2**30:.1f} GiB) in {time.monotonic() - t1:.0f}s")
    log(f"node-0 staging complete in {time.monotonic() - t0:.0f}s")


class _RelayHandler(http.server.BaseHTTPRequestHandler):
    """Node-0 relay for the other nodes.

    `/tar` streams the staged index directory and evaluation bundle; `/file/<rel>` streams one file under `SHM_ROOT`
    (404 for anything else); `/round/<k>/<rank>` returns node 0's decision for training round `k` once it is
    published (404 before) and `/staged/<k>/<rank>` records that a node has staged round `k`."""

    rounds: list[dict] = []
    seen: set[tuple[int, int]] = set()
    staged: set[tuple[int, int]] = set()

    def log_message(self, fmt: str, *args) -> None:  # noqa: ARG002
        return

    def _empty(self, code: int) -> None:
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_file(self, rel: str) -> None:
        root = SHM_ROOT.resolve()
        target = (root / rel).resolve()
        if root not in target.parents or not target.is_file():
            self._empty(404)
            return
        with target.open("rb") as fh:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(os.fstat(fh.fileno()).st_size))
            self.end_headers()
            shutil.copyfileobj(fh, self.wfile, CHUNK)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path.startswith("/file/"):
            self._send_file(urllib.parse.unquote(path[len("/file/"):]))
            return
        if path.startswith(("/round/", "/staged/")):
            kind, rnd, rank = path.strip("/").split("/")
            mark = (int(rnd), int(rank))
            if kind == "staged":
                _RelayHandler.staged.add(mark)
                self._empty(200)
                return
            if mark[0] >= len(_RelayHandler.rounds):
                self._empty(404)
                return
            body = json.dumps(_RelayHandler.rounds[mark[0]]).encode()
            _RelayHandler.seen.add(mark)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path != "/tar":
            self._empty(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-tar")
        self.end_headers()
        members = [m for m in ("mc/indices", "eval_bundle") if (SHM_ROOT / m).exists()]
        proc = subprocess.Popen(["tar", "-cf", "-", "-C", str(SHM_ROOT), *members], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        shutil.copyfileobj(proc.stdout, self.wfile, CHUNK)
        proc.wait()


def relay_source(master_addr: str, subdir: str):
    """Files under node 0's `SHM_ROOT/<subdir>`, opened through its relay."""
    base = f"http://{master_addr}:{RELAY_PORT}/file/{subdir}"
    return lambda rel: urllib.request.urlopen(f"{base}/{rel}", timeout=600)


def shard_source(hub: Hub | None, spec: dict, node_rank: int, master_addr: str):
    """Where this node reads corpus shard files (`rel` under the corpus root) for `stage_epoch_shards`.

    Node 0 reads the shard root on shared storage through the hub; the other nodes read node 0's staged `mc/` tree
    through its relay. A shared-storage mount would be one more branch here, opening `<mount>/<shard_root>/<rel>`."""
    if node_rank == 0:
        return lambda rel: hub.open_file(f"{spec['shard_root']}/{rel}")
    return relay_source(master_addr, "mc")


def checkpoint_epoch(path: Path) -> int:
    """The epoch of a rolling checkpoint's data cursor, read without loading its tensors.

    Imported on call, like everything from the trainer's package: it needs the Python deps `NodeContext.stage` puts on
    the path."""
    from src.infosd.panmodal_arena.flagship import read_checkpoint_epoch

    return int(read_checkpoint_epoch(path))


def stage_from_peer(master_addr: str, node_rank: int) -> None:
    """Nodes 1..N-1: wait for node 0's relay, then copy its staged index directory and evaluation bundle."""
    t0 = time.monotonic()
    url = f"http://{master_addr}:{RELAY_PORT}"
    while True:
        try:
            with urllib.request.urlopen(f"{url}/tar", timeout=3600) as resp, tarfile.open(fileobj=resp, mode="r|") as tf:
                tf.extractall(SHM_ROOT)
            break
        except (urllib.error.URLError, OSError):
            if time.monotonic() - t0 > RELAY_WAIT_SEC:
                raise
            time.sleep(10)
    log(f"node-{node_rank} relay staging complete in {time.monotonic() - t0:.0f}s")


def _upload_file(hub: Hub, path: Path, rel: str) -> tuple[int, int] | None:
    """Upload `path` (and its `.sha256` sidecar as a consistent pair); return the uploaded (mtime_ns, size) or None."""
    st = path.stat()
    side = Path(f"{path}.sha256")
    side_bytes = None
    if side.is_file():
        if side.stat().st_mtime_ns < st.st_mtime_ns:
            return None  # payload replaced, sidecar not yet rewritten: retry next pass
        side_bytes = side.read_bytes()
    with path.open("rb") as fh:
        if os.fstat(fh.fileno()).st_ino != st.st_ino:
            return None
        t0 = time.monotonic()
        hub.upload(rel, fh, st.st_size)
        dt = time.monotonic() - t0
    if side_bytes is not None:
        hub.upload(f"{rel}.sha256", side_bytes, len(side_bytes))
    if st.st_size > 2**30:
        log(f"synced {path.name} ({st.st_size / 2**30:.2f} GiB) in {dt:.0f}s ({st.st_size / 2**20 / max(dt, 1e-9):.0f} MiB/s)")
    return (st.st_mtime_ns, st.st_size)


def verify_milestone_upload(hub: Hub, path: Path, rel: str, out_dir: Path) -> bool:
    """Read an uploaded permanent milestone checkpoint back from shared storage and compare it with its sidecar."""
    expected = Path(f"{path}.sha256").read_text("utf-8").split()[0]
    t0 = time.monotonic()
    ok = hub.sha256(rel) == expected
    rec = {"file": path.name, "sha256": expected, "verified": ok, "verify_sec": round(time.monotonic() - t0, 1),
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    with (out_dir / "logs" / "milestone_uploads.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    log(f"milestone {path.name} on shared storage {'matches' if ok else 'DOES NOT match'} its digest")
    return ok


def sync_pass(hub: Hub, out_dir: Path, remote_prefix: str, include: str, exclude: list[str],
              seen: dict[str, tuple[int, int]]) -> None:
    """Upload new or changed files matching `include` (minus `exclude`), each payload with its `.sha256` sidecar.

    A permanent milestone checkpoint is written once by the trainer, so it is uploaded once and then read back and
    checked against its digest; a mismatch is uploaded again on the next pass."""
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or ".tmp" in p.name:
            continue
        if p.name.endswith(".sha256") and p.with_suffix("").is_file():
            continue  # uploaded with its payload
        rel = p.relative_to(out_dir).as_posix()
        if not fnmatch.fnmatch(rel, include) or any(fnmatch.fnmatch(rel, pat) for pat in exclude):
            continue
        try:
            st = p.stat()
            if seen.get(rel) == (st.st_mtime_ns, st.st_size):
                continue
            sig = _upload_file(hub, p, f"{remote_prefix}/{rel}")
            if sig is not None and fnmatch.fnmatch(p.name, MILESTONE_CKPT_GLOB):
                if not verify_milestone_upload(hub, p, f"{remote_prefix}/{rel}", out_dir):
                    sig = None  # upload it again on the next pass
            if sig is not None:
                seen[rel] = sig
        except (OSError, urllib.error.URLError, RuntimeError) as exc:
            log(f"sync warning for {rel}: {exc}")


def control_pass(hub: Hub, remote_control_dir: str, out_dir: Path, applied: dict[str, str]) -> None:
    """Materialize each operator control file once per distinct content (the trainer consumes the stop file).

    The applied digests persist in `<control>/applied.json`, so a stop file left on shared storage (the hub cannot
    delete) is not applied again by the next launch of the same run directory."""
    for name in CONTROL_FILENAMES:
        try:
            body = hub.read_bytes(f"{remote_control_dir}/{name}")
        except (OSError, urllib.error.URLError) as exc:
            log(f"control poll warning for {name}: {exc}")
            continue
        if body is None:
            continue
        digest = hashlib.sha256(body).hexdigest()
        if applied.get(name) == digest:
            continue
        tmp = out_dir / f".{name}.part"
        tmp.write_bytes(body)
        os.replace(tmp, out_dir / name)
        applied[name] = digest
        record = json.dumps(applied, sort_keys=True).encode()
        hub.upload(f"{remote_control_dir}/{APPLIED_CONTROL_FILENAME}", record, len(record))
        log(f"materialized operator control file {name}")


def count_ingest_workers() -> int:
    """Ingestion worker processes running in this pod: Python processes whose command line names the worker script."""
    n = 0
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = entry.read_bytes().split(b"\0")
        except OSError:  # the process ended meanwhile
            continue
        n += b"python" in os.path.basename(argv[0]) and any(a.endswith(INGEST_WORKER_SCRIPT) for a in argv[1:])
    return n


def telemetry_line(node_rank: int) -> dict:
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    gpus = [[int(x) for x in line.split(",")] for line in q.stdout.strip().splitlines() if line.strip()]
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "Shmem"):
            mem[f"{k}_gib"] = round(int(v.split()[0]) / 2**20, 1)
    return {
        "t": round(time.time(), 1),
        "node": node_rank,
        "gpu_mem_used_mib": [g[0] for g in gpus],
        "gpu_util_pct": [g[1] for g in gpus],
        **mem,
        "loadavg_1m": os.getloadavg()[0],
        "ingest_worker_processes": count_ingest_workers(),
    }


def child_env(extra: dict[str, str]) -> dict[str, str]:
    """The platform's torch-elastic variables and the hub secrets removed, `extra` added."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PET_", "INFOSD_HUB_")) and k not in CHILD_ENV_DROP}
    env.update(extra)
    return env


def run_logged(cmd: list[str], env: dict[str, str], log_path: Path) -> int:
    """Run `cmd` from the repository, teeing timestamped output to `log_path`; SIGTERM is forwarded."""
    with log_path.open("ab") as fh:
        proc = subprocess.Popen(cmd, cwd=str(REPO_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        prev = signal.signal(signal.SIGTERM, lambda *_: proc.send_signal(signal.SIGTERM))
        assert proc.stdout is not None
        for line in proc.stdout:
            fh.write(time.strftime("[%Y-%m-%dT%H:%M:%S] ").encode() + line)
            fh.flush()
            sys.stdout.buffer.write(line)
            sys.stdout.flush()
        rc = proc.wait()
        signal.signal(signal.SIGTERM, prev)
    return rc


def run_milestone_eval(hub: Hub, spec: dict) -> int:
    """One milestone evaluation on this node; receipts go to `<run_dir>` on shared storage."""
    ev, remote = spec["milestone_eval"], spec["run_dir"]
    t0 = time.monotonic()
    hub.untar_file(spec.get("pydeps_tar", "_bundles/pydeps_cp311.tar"), SHM_ROOT / "deps")
    hub.untar_dir(ev["assets_dir"], SHM_ROOT / "assets")
    log(f"staged evaluation assets in {time.monotonic() - t0:.0f}s")
    t1 = time.monotonic()
    ckpt = SHM_ROOT / "ckpt" / Path(ev["checkpoint"]).name
    hub.download(ev["checkpoint"], ckpt)
    hub.download(f"{ev['checkpoint']}.sha256", Path(f"{ckpt}.sha256"))  # the evaluator verifies the digest
    log(f"fetched {ckpt.name} ({ckpt.stat().st_size / 2**30:.1f} GiB) in {time.monotonic() - t1:.0f}s")
    out = SHM_ROOT / "out"
    out.mkdir(parents=True, exist_ok=True)
    if hub.read_bytes(f"{remote}/{EVAL_SUMMARY_FILENAME}") is not None:
        hub.untar_dir(remote, out)  # completed stages of an earlier attempt are skipped on rerun
    args = ["run", "--checkpoint", str(ckpt), "--output-dir", str(out), "--preset", str(ev["preset"])]
    for flag, rel in EVAL_ASSET_ARGS.items():
        args += [flag, str(SHM_ROOT / "assets" / rel)]
    if ev.get("leakage_shield_manifest"):
        hub.download(ev["leakage_shield_manifest"], SHM_ROOT / "leakage_shield_manifest.json")
        args += ["--leakage-shield-manifest", str(SHM_ROOT / "leakage_shield_manifest.json")]
    env = child_env({
        "PYTHONPATH": f"{REPO_DIR}:{SHM_ROOT / 'deps'}",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": str(spec.get("omp_threads", 8)),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TMPDIR": str(SHM_ROOT / "tmp"),
    })
    (SHM_ROOT / "tmp").mkdir(exist_ok=True)
    stop = threading.Event()

    def sample_gpus() -> None:
        with (out / "eval_telemetry.jsonl").open("a") as fh:
            while not stop.is_set():
                fh.write(json.dumps(telemetry_line(0)) + "\n")
                fh.flush()
                stop.wait(EVAL_TELEMETRY_INTERVAL_SEC)

    sampler = threading.Thread(target=sample_gpus, daemon=True)
    sampler.start()
    script = REPO_DIR / "scripts/panmodal_arena/eval_flagship_milestone.py"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc_per_node=gpu",
           str(script), *args]
    log(f"evaluating {ckpt.name} with preset {ev['preset']}")
    rc = run_logged(cmd, env, out / "milestone_eval.log")
    stop.set()
    sampler.join()
    log(f"evaluation exited rc={rc}")
    files = sorted(p for p in out.rglob("*") if p.is_file() and not p.name.endswith(".sha256"))
    files.sort(key=lambda p: p.name == EVAL_SUMMARY_FILENAME)  # the summary marks completion: upload it last
    for p in files:
        if _upload_file(hub, p, f"{remote}/{p.relative_to(out).as_posix()}") is None:
            raise RuntimeError(f"upload of {p.name} did not happen")
    log(f"uploaded {len(files)} evaluation files to {remote}")
    return rc


def ib_environment(ib_root: Path, hca: str) -> dict[str, str]:
    lib = ib_root / "usr/lib/x86_64-linux-gnu"
    return {
        "LD_LIBRARY_PATH": ":".join(p for p in (str(lib), f"{lib}/libibverbs", os.environ.get("LD_LIBRARY_PATH")) if p),
        "LD_PRELOAD": f"{lib}/libibverbs.so.1:{lib}/libibverbs/libmlx5-rdmav25.so",
        "NCCL_IB_DISABLE": "0",
        "NCCL_IB_HCA": hca,
    }


class NodeContext:
    """One node's staged inputs, topology, trainer environment, and background telemetry/control/sync threads."""

    def __init__(self, hub: Hub, spec: dict) -> None:
        self.hub, self.spec = hub, spec
        self.node_rank = int(os.environ.get("RANK") or os.environ.get("PET_NODE_RANK") or 0)
        self.nnodes = int(self.spec["nnodes"])
        self.master_addr = os.environ.get("MASTER_ADDR") or os.environ.get("PET_MASTER_ADDR") or "127.0.0.1"
        self.master_port = int(self.spec.get("master_port", 29500))
        self.corpus_dir = SHM_ROOT / "mc"
        self.index_path = self.corpus_dir / "indices" / self.spec.get("index_file", DEFAULT_INDEX_FILENAME)
        self.epoch_plan_path = SHM_ROOT / "epoch_plan.json"
        self.out_dir = SHM_ROOT / "out"
        for sub in ("logs", "runs", "live", "milestones", "checkpoints"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)
        (SHM_ROOT / "tmp").mkdir(exist_ok=True)
        self.latest_ckpt = self.out_dir / "checkpoints" / self.spec["track"] / "ckpt_latest.pt"
        self.log_path = self.out_dir / "logs" / f"node{self.node_rank}_train.log"
        self.staging_log_path = self.out_dir / "logs" / f"node{self.node_rank}_shard_staging.jsonl"
        self.stop = threading.Event()
        self.threads: list[threading.Thread] = []
        self.env: dict[str, str] = {}

    def stage(self) -> None:
        spec, hub = self.spec, self.hub
        hub.untar_file(spec.get("pydeps_tar", "_bundles/pydeps_cp311.tar"), SHM_ROOT / "deps")
        # The trainer's import path: the epoch contract (plan, shard check, checkpoint epoch) is imported from there
        sys.path[:0] = [str(REPO_DIR), str(SHM_ROOT / "deps")]
        hub.untar_file(spec.get("ibverbs_tar", "_bundles/ibverbs_focal.tar"), SHM_ROOT / "ib")
        self.epoch_plan_path.write_text(json.dumps(spec["epoch_plan"]), "utf-8")
        if self.node_rank == 0:
            stage_from_hub(hub, spec)
            server = http.server.ThreadingHTTPServer(("0.0.0.0", RELAY_PORT), _RelayHandler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
        else:
            stage_from_peer(self.master_addr, self.node_rank)
        self.env = {
            "PYTHONPATH": f"{REPO_DIR}:{SHM_ROOT / 'deps'}",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": str(spec.get("omp_threads", 6)),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
            "TMPDIR": str(SHM_ROOT / "tmp"),
            "NCCL_DEBUG": "INFO",
            "NCCL_DEBUG_SUBSYS": "INIT,NET",
            "NCCL_DEBUG_FILE": str(self.out_dir / "logs" / f"node{self.node_rank}_nccl.%p.log"),
            **ib_environment(SHM_ROOT / "ib", spec.get("nccl_ib_hca", "mlx5_0,mlx5_1,mlx5_2,mlx5_7")),
        }
        self._start_background()

    def _start_background(self) -> None:
        remote = self.spec["run_dir"]
        # Node 0 owns every trainer output (rank 0 writes them all); each node also owns its `logs/node<r>_*` files
        include = "*" if self.node_rank == 0 else f"logs/node{self.node_rank}_*"
        exclude = [*CONTROL_FILENAMES, *(f"logs/node{r}_*" for r in range(1, 64))] if self.node_rank == 0 else []
        exclude += list(self.spec.get("sync_exclude_globs") or [])
        seen: dict[str, tuple[int, int]] = {}
        applied: dict[str, str] = json.loads(self.hub.read_bytes(f"{remote}/control/{APPLIED_CONTROL_FILENAME}") or b"{}")
        telem_path = self.out_dir / "logs" / f"node{self.node_rank}_telemetry.jsonl"

        def monitor_loop() -> None:
            while not self.stop.is_set():
                with telem_path.open("a") as fh:
                    fh.write(json.dumps(telemetry_line(self.node_rank)) + "\n")
                if self.node_rank == 0:
                    control_pass(self.hub, f"{remote}/control", self.out_dir, applied)
                self.stop.wait(LOOP_INTERVAL_SEC)

        def sync_loop() -> None:
            while not self.stop.is_set():
                sync_pass(self.hub, self.out_dir, remote, include, exclude, seen)
                self.stop.wait(LOOP_INTERVAL_SEC)
            sync_pass(self.hub, self.out_dir, remote, include, exclude, seen)

        log(f"syncing outputs matching {include!r} to {remote} (extra excludes: {self.spec.get('sync_exclude_globs')})")
        for fn in (monitor_loop, sync_loop):
            th = threading.Thread(target=fn, name=fn.__name__, daemon=True)
            th.start()
            self.threads.append(th)

    def stage_epoch(self, epoch: int, source, expected_plan_sha256: str | None = None) -> dict:
        """Free, stage and verify the shards of `epoch`'s plan from `source`; append the record and return the plan.

        A peer passes the plan digest node 0 published and fails before fetching anything if its own plan differs."""
        from scripts.panmodal_arena.xirang import stage_epoch_shards as stager

        plan, entries = stager.epoch_plan(self.index_path, self.spec["seed"], self.spec["epoch_plan"], epoch)
        if expected_plan_sha256 is not None and plan["plan_sha256"] != expected_plan_sha256:
            raise RuntimeError(f"node {self.node_rank} computes plan {plan['plan_sha256']} for epoch {epoch}, "
                               f"node 0 staged plan {expected_plan_sha256}")
        rec = stager.stage_planned_shards(source, entries, self.corpus_dir)
        record = {
            "epoch": int(epoch), "node": self.node_rank, "source": "hub" if self.node_rank == 0 else "relay",
            "plan_sha256": plan["plan_sha256"], "index_sha256": plan["index_sha256"],
            "plan_shards_by_component": {name: len(c["shards"]) for name, c in plan["components"].items()},
            **rec, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with self.staging_log_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        log(f"epoch {epoch}: {rec['n_shards_planned']} shards ({rec['bytes_verified'] / 2**30:.1f} GiB) staged and "
            f"verified: {rec['n_shards_fetched']} fetched ({rec['bytes_fetched'] / 2**30:.1f} GiB at "
            f"{rec['fetch_mib_per_sec']:.0f} MiB/s), {rec['n_shards_kept']} kept, {rec['n_shards_freed']} freed")
        return plan

    def checkpoint_sha256(self) -> str | None:
        """Node 0: the digest sealed beside the rolling checkpoint, or None while the run has none."""
        if not self.latest_ckpt.is_file():
            return None
        return Path(f"{self.latest_ckpt}.sha256").read_text("utf-8").split()[0]

    def fetch_checkpoint(self, sha256: str | None) -> None:
        """Peers: replace the rolling checkpoint with node 0's (every rank resumes from its own node's copy)."""
        if sha256 is None:
            return
        from scripts.panmodal_arena.xirang.stage_epoch_shards import fetch_hashed

        t0 = time.monotonic()
        rel = self.latest_ckpt.relative_to(self.out_dir).as_posix()
        source = relay_source(self.master_addr, "out")
        self.latest_ckpt.parent.mkdir(parents=True, exist_ok=True)
        n, _ = fetch_hashed(source, rel, self.latest_ckpt, sha256)
        fetch_hashed(source, f"{rel}.sha256", Path(f"{self.latest_ckpt}.sha256"))
        log(f"copied node 0's {self.latest_ckpt.name} ({n / 2**30:.1f} GiB) in {time.monotonic() - t0:.0f}s")

    def epoch_boundary(self, rc: int, epoch: int) -> dict | None:
        """The boundary the trainer wrote on finishing `epoch` and exiting 0, or None for any other exit."""
        from src.infosd.panmodal_arena.epoch_shard_plan import EPOCH_BOUNDARY_FILENAME, EPOCH_BOUNDARY_SCHEMA

        path = self.out_dir / EPOCH_BOUNDARY_FILENAME
        if rc != 0 or not path.is_file():
            return None
        doc = json.loads(path.read_text("utf-8"))
        if doc.get("schema") != EPOCH_BOUNDARY_SCHEMA:
            raise RuntimeError(f"{path.name} has schema {doc.get('schema')!r}, expected {EPOCH_BOUNDARY_SCHEMA!r}")
        return doc if int(doc["completed_epoch"]) == int(epoch) else None

    def publish(self, decision: dict) -> int:
        """Node 0: publish the decision for the next training round on the relay; return the round number."""
        _RelayHandler.rounds.append(decision)
        return len(_RelayHandler.rounds) - 1

    def await_peers(self, marks: set[tuple[int, int]], rnd: int, limit: float) -> bool:
        """Node 0: wait until every other node has left its mark for round `rnd`; False if `limit` seconds pass."""
        want = {(rnd, r) for r in range(1, self.nnodes)}
        t0 = time.monotonic()
        while not want <= marks:
            if time.monotonic() - t0 > limit:
                return False
            time.sleep(RELAY_POLL_SEC)
        return True

    def relay_get(self, path: str) -> bytes:
        with urllib.request.urlopen(f"http://{self.master_addr}:{RELAY_PORT}{path}", timeout=60) as resp:
            return resp.read()

    def await_round(self, rnd: int) -> dict:
        """Peers: node 0's decision for round `rnd`, polled from its relay for up to `RELAY_WAIT_SEC`."""
        t0 = time.monotonic()
        while True:
            try:
                return json.loads(self.relay_get(f"/round/{rnd}/{self.node_rank}"))
            except (urllib.error.URLError, OSError):  # 404 until node 0 decides; refused until its relay is up
                if time.monotonic() - t0 > RELAY_WAIT_SEC:
                    raise
                time.sleep(RELAY_POLL_SEC)

    def base_trainer_args(self) -> list[str]:
        args = [
            "--track", self.spec["track"],
            "--megacorpus-root", str(self.corpus_dir),
            "--index-dir", str(self.index_path.parent),
            "--seed", str(int(self.spec["seed"])),
            "--epoch-plan-json", str(self.epoch_plan_path),
            "--output-dir", str(self.out_dir),
        ]
        if self.spec.get("eval_bundle_tar"):
            args += ["--natural-bundle-dir", str(SHM_ROOT / "eval_bundle")]
        return args + list(self.spec.get("trainer_args") or [])

    def torchrun(self, script: Path, script_args: list[str], *, port_offset: int = 0) -> int:
        """Run one multi-node torchrun invocation, teeing output to this node's log; SIGTERM is forwarded."""
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nnodes={self.nnodes}", f"--node_rank={self.node_rank}", "--nproc_per_node=gpu",
            f"--master_addr={self.master_addr}", f"--master_port={self.master_port + port_offset}",
            str(script), *script_args,
        ]
        log(f"torchrun {script.name} nnodes={self.nnodes} node_rank={self.node_rank} args={' '.join(script_args)}")
        rc = run_logged(cmd, child_env(self.env), self.log_path)
        log(f"torchrun {script.name} exited rc={rc}")
        return rc

    def train(self, extra_args: list[str] | None = None, *, port_offset: int = 0) -> int:
        script = REPO_DIR / "scripts/panmodal_arena/run_panmodal_flagship.py"
        return self.torchrun(script, self.base_trainer_args() + list(extra_args or []), port_offset=port_offset)

    def finish(self) -> None:
        self.stop.set()
        for th in self.threads:
            th.join(timeout=4 * 3600)


def lead_epochs(node: NodeContext) -> int:
    """Node 0: per round, stage the epoch of the rolling checkpoint from the hub, publish it, wait for every other
    node to stage it, and train; continue only past an epoch boundary, and tell the other nodes how the job ends."""
    source = shard_source(node.hub, node.spec, 0, node.master_addr)
    code, boundary = 1, None  # the other nodes exit 1 if this node fails
    try:
        while True:
            epoch = checkpoint_epoch(node.latest_ckpt) if node.latest_ckpt.is_file() else 0
            if boundary is not None and epoch != int(boundary["next_epoch"]):
                raise RuntimeError(f"after the boundary of epoch {boundary['completed_epoch']} the checkpoint is at "
                                   f"epoch {epoch}, not {boundary['next_epoch']}")
            plan = node.stage_epoch(epoch, source)
            rnd = node.publish({"epoch": epoch, "plan_sha256": plan["plan_sha256"],
                                "checkpoint_sha256": node.checkpoint_sha256()})
            if not node.await_peers(_RelayHandler.staged, rnd, RELAY_WAIT_SEC):
                raise RuntimeError(f"not every peer staged epoch {epoch} within {RELAY_WAIT_SEC:.0f}s")
            rc = node.train(port_offset=rnd)
            boundary = node.epoch_boundary(rc, epoch)
            if boundary is None:
                log(f"trainer exited rc={rc} in epoch {epoch} without an epoch boundary: ending the job")
                code = rc
                return rc
            log(f"epoch {epoch} complete at step {boundary['global_step']} "
                f"({boundary['realized_tokens_seen']} realized tokens); staging epoch {boundary['next_epoch']}")
    finally:
        if not node.await_peers(_RelayHandler.seen, node.publish({"stop": code}), STOP_NOTICE_SEC):
            log(f"not every peer collected the end of the job within {STOP_NOTICE_SEC:.0f}s")


def follow_epochs(node: NodeContext) -> int:
    """Nodes 1..N-1: per round, take node 0's decision; copy its checkpoint, stage the same plan from the relay,
    report it staged and train, until node 0 ends the job or this node's trainer fails."""
    source = shard_source(None, node.spec, node.node_rank, node.master_addr)
    rnd = 0
    while True:
        decision = node.await_round(rnd)
        if "stop" in decision:
            return int(decision["stop"])
        node.fetch_checkpoint(decision["checkpoint_sha256"])
        node.stage_epoch(int(decision["epoch"]), source, decision["plan_sha256"])
        node.relay_get(f"/staged/{rnd}/{node.node_rank}")
        rc = node.train(port_offset=rnd)
        if rc != 0:
            return rc
        rnd += 1


def main() -> int:
    hub = Hub(os.environ["INFOSD_HUB_URL"], os.environ["INFOSD_HUB_TOKEN"])
    spec_bytes = hub.read_bytes(os.environ["INFOSD_LAUNCH_SPEC"])
    if spec_bytes is None:
        raise FileNotFoundError(f"launch spec {os.environ['INFOSD_LAUNCH_SPEC']} not found on the hub")
    spec = json.loads(spec_bytes)
    if "milestone_eval" in spec:
        log(f"milestone evaluation booting run_dir={spec['run_dir']}")
        return run_milestone_eval(hub, spec)
    node = NodeContext(hub, spec)
    log(f"node {node.node_rank}/{node.nnodes} ({socket.gethostname()}) booting run_dir={node.spec['run_dir']}")
    sidecar_args = ingest_sidecar_args(spec, node.node_rank)
    if sidecar_args is None:
        log("ingestion sidecar: off by launch spec, this job keeps its cores for training")
    else:
        start_ingest_sidecar(hub, os.environ["INFOSD_JOB_NAME"], sidecar_args,
                             node.out_dir / "logs" / f"node{node.node_rank}_ingest_sidecar.jsonl")
    try:
        node.stage()
        driver_rel = node.spec.get("driver")
        if driver_rel:
            # Engineering shakedowns run a multi-phase driver kept beside their run directory against this node context
            # (which stages no shards until the driver calls `stage_epoch`)
            node.hub.download(driver_rel, SHM_ROOT / "driver.py")
            rc = int(runpy.run_path(str(SHM_ROOT / "driver.py"))["run"](node))
        else:
            rc = lead_epochs(node) if node.node_rank == 0 else follow_epochs(node)
    finally:
        node.finish()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
