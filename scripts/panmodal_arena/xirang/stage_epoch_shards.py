"""Stage one epoch's corpus shards into a node's `/dev/shm`, file by file, each verified against the corpus index.

An epoch's plan names the shards it trains on, each an entry of the corpus index carrying its `rel_path`, its
`manifest_sha256` and the size and SHA-256 of every file training reads (`training_files`). `stage_planned_shards`
first frees every staged shard the plan does not contain, so `/dev/shm` never holds more than the outgoing epoch's
kept shards plus the incoming epoch's; it keeps the planned shards already staged and verified, and fetches the others
over a few parallel streams. Only the training files, the shard manifest and its `.sha256` sidecar are fetched. Every
file is hashed on the byte stream while it is written, and the shard is then checked against its index entry by
`verify_staged_shard` with those digests, so no file is read twice. A shard that fails is deleted and the failure
raised; only a shard that passed is entered in the staging root's ledger of verified shards (`.verified_shards.json`),
which is what later epochs keep or free.

Where the bytes come from is a single callable, `open_source(rel)`, returning a readable binary stream for a path
relative to the corpus root (`boot_flagship.shard_source`: the file hub on node 0, node 0's relay on the others).
The boot imports this module only once the repository and the trainer's Python deps are on the path.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import threading
import time
from typing import Any, BinaryIO

from src.infosd.panmodal_arena.dual_track_index import verify_staged_shard
from src.infosd.panmodal_arena.epoch_shard_plan import plan_epoch_shards
from src.infosd.panmodal_arena.megacorpus import SHARD_MANIFEST_FILENAME, SHARD_MANIFEST_SIDECAR_FILENAME

LEDGER_FILENAME = ".verified_shards.json"
STAGE_STREAMS = 4
CHUNK = 8 * 1024 * 1024

OpenSource = Callable[[str], BinaryIO]


def epoch_plan(index_path: Path, seed: int, settings: Mapping[str, Any],
               epoch: int) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    """`epoch`'s plan over the staged index file (the launch spec's `seed` and `epoch_plan` settings) and the index
    entries of the shards it stages."""
    raw = index_path.read_bytes()
    payload = json.loads(raw)
    plan = plan_epoch_shards(payload, hashlib.sha256(raw).hexdigest(), int(seed), int(epoch), settings)
    by_rel = {str(e["rel_path"]): e for e in (*payload["seq_shards"], *payload["struct3d_shards"])}
    return plan, [by_rel[rel] for rel in (*plan["seq_shards"], *plan["struct3d_shards"])]


def shard_rel_path(entry: Mapping[str, Any]) -> str:
    """The entry's shard directory relative to the corpus root; anything that could escape the staging root fails."""
    rel = str(entry["rel_path"])
    p = PurePosixPath(rel)
    if not p.parts or p.is_absolute() or ".." in p.parts:
        raise RuntimeError(f"index entry rel_path {rel!r} is not a relative shard directory")
    return p.as_posix()


def fetch_hashed(open_source: OpenSource, rel: str, dest: Path, expected_sha256: str | None = None) -> tuple[int, str]:
    """Copy `rel` to `dest`, hashing the stream as it is written; return (bytes, SHA-256).

    With `expected_sha256` a different digest raises and nothing is left at `dest`."""
    tmp = dest.with_name(f".{dest.name}.part")
    digest, n = hashlib.sha256(), 0
    with open_source(rel) as src, tmp.open("wb") as fh:
        while chunk := src.read(CHUNK):
            digest.update(chunk)
            fh.write(chunk)
            n += len(chunk)
    got = digest.hexdigest()
    if expected_sha256 is not None and got != expected_sha256:
        tmp.unlink()
        raise RuntimeError(f"copied {rel}: {n} bytes with SHA-256 {got}, expected SHA-256 {expected_sha256}")
    os.replace(tmp, dest)
    return n, got


def read_ledger(root: Path) -> dict[str, dict[str, Any]]:
    """Shards staged and verified under `root`: rel_path -> {manifest_sha256, bytes}."""
    p = root / LEDGER_FILENAME
    return json.loads(p.read_text("utf-8")) if p.is_file() else {}


def _write_ledger(root: Path, ledger: Mapping[str, Mapping[str, Any]]) -> None:
    tmp = root / f"{LEDGER_FILENAME}.part"
    tmp.write_text(json.dumps(ledger, sort_keys=True), "utf-8")
    os.replace(tmp, root / LEDGER_FILENAME)


def stage_planned_shards(open_source: OpenSource, entries: Sequence[Mapping[str, Any]], root: Path, *,
                         streams: int = STAGE_STREAMS) -> dict[str, Any]:
    """Make `root` hold exactly the verified shards of `entries`; return counts and bytes for the run's record.

    Staged shards outside the plan (or staged from a different manifest) are deleted first. Planned shards already in
    the ledger are kept as they are; the others are fetched `streams` shards at a time and verified with the digests
    taken while writing. The first failure cancels the shards not yet started and raises.
    """
    t0 = time.monotonic()
    root.mkdir(parents=True, exist_ok=True)
    planned = {shard_rel_path(e): e for e in entries}
    if len(planned) != len(entries):
        raise RuntimeError("the epoch plan names a shard more than once")
    ledger = read_ledger(root)
    outdated = [rel for rel, rec in ledger.items()
                if rel not in planned or rec["manifest_sha256"] != str(planned[rel]["manifest_sha256"])]
    bytes_freed = 0
    for rel in outdated:
        shutil.rmtree(root / rel)
        bytes_freed += int(ledger.pop(rel)["bytes"])
    _write_ledger(root, ledger)
    todo = [e for rel, e in planned.items() if rel not in ledger]
    lock = threading.Lock()

    def stage_shard(entry: Mapping[str, Any]) -> int:
        rel = shard_rel_path(entry)
        shard_dir = root / rel
        shutil.rmtree(shard_dir, ignore_errors=True)  # an unverified leftover is never reused
        shard_dir.mkdir(parents=True)
        names = [SHARD_MANIFEST_FILENAME, SHARD_MANIFEST_SIDECAR_FILENAME, *sorted(entry["training_files"])]
        try:
            fetched = {name: fetch_hashed(open_source, f"{rel}/{name}", shard_dir / name) for name in names}
            verify_staged_shard(entry, root, file_sha256={name: sha for name, (_, sha) in fetched.items()})
        except BaseException:
            shutil.rmtree(shard_dir, ignore_errors=True)  # nothing unverified stays staged
            raise
        n = sum(size for size, _ in fetched.values())
        with lock:
            ledger[rel] = {"manifest_sha256": str(entry["manifest_sha256"]), "bytes": n}
            _write_ledger(root, ledger)
        return n

    bytes_fetched = 0
    pool = ThreadPoolExecutor(max_workers=streams)
    try:
        for fut in as_completed([pool.submit(stage_shard, e) for e in todo]):
            bytes_fetched += fut.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    sec = time.monotonic() - t0
    return {
        "n_shards_planned": len(planned),
        "n_shards_fetched": len(todo),
        "n_shards_kept": len(planned) - len(todo),
        "n_shards_freed": len(outdated),
        "bytes_fetched": bytes_fetched,
        "bytes_verified": sum(int(ledger[rel]["bytes"]) for rel in planned),
        "bytes_freed": bytes_freed,
        "stage_sec": round(sec, 1),
        "fetch_mib_per_sec": round(bytes_fetched / 2**20 / max(sec, 1e-9), 1),
    }
