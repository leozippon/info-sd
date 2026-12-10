"""Stage one epoch's corpus shards into a node's `/dev/shm`, file by file, each verified against the corpus index.

An epoch's plan names the shards it trains on, each an entry of the corpus index carrying its `rel_path`, its
`manifest_sha256` and the size and SHA-256 of every file training reads. `stage_planned_shards` first frees every
staged shard the plan does not contain, so `/dev/shm` never holds more than the outgoing epoch's kept shards plus the
incoming epoch's; it keeps the planned shards already staged and verified, and fetches the others over a few parallel
streams. Only the training files, the shard manifest and its `.sha256` sidecar are fetched. Every file is hashed on
the byte stream while it is written and must match the index, and every shard is then checked as a whole against its
index entry. Any mismatch raises at once: a file that fails is deleted, and only a shard that passed is entered in
the staging root's ledger of verified shards (`.verified_shards.json`), which is what later epochs keep or free.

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

from src.infosd.panmodal_arena.epoch_shard_plan import plan_epoch_shards

MANIFEST_FILENAME = "shard_manifest.json"
MANIFEST_SIDECAR_FILENAME = f"{MANIFEST_FILENAME}.sha256"
LEDGER_FILENAME = ".verified_shards.json"
STAGE_STREAMS = 4
CHUNK = 8 * 1024 * 1024

OpenSource = Callable[[str], BinaryIO]
VerifyShard = Callable[[Mapping[str, Any], Path], Any]


def epoch_plan(index_path: Path, plan_spec: Mapping[str, Any], epoch: int) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    """`epoch`'s plan over the staged index file (the launch spec's `epoch_plan`: seed and budgets) and the index
    entries of the shards it stages."""
    raw = index_path.read_bytes()
    payload = json.loads(raw)
    plan = plan_epoch_shards(payload, hashlib.sha256(raw).hexdigest(), int(plan_spec["seed"]), int(epoch),
                             plan_spec["budgets"])
    by_rel = {str(e["rel_path"]): e for e in (*payload["seq_shards"], *payload["struct3d_shards"])}
    return plan, [by_rel[rel] for rel in (*plan["seq_shards"], *plan["struct3d_shards"])]


def shard_rel_path(entry: Mapping[str, Any]) -> str:
    """The entry's shard directory relative to the corpus root; anything that could escape the staging root fails."""
    rel = str(entry["rel_path"])
    p = PurePosixPath(rel)
    if not p.parts or p.is_absolute() or ".." in p.parts:
        raise RuntimeError(f"index entry rel_path {rel!r} is not a relative shard directory")
    return p.as_posix()


def shard_files(entry: Mapping[str, Any]) -> list[tuple[str, int | None, str | None]]:
    """(file name, size, SHA-256) of every file staged for one shard; None where the index records no value."""
    training = [(str(name), int(info["size_bytes"]), str(info["sha256"]))
                for name, info in sorted(entry["training_files"].items())]
    return [(MANIFEST_FILENAME, None, str(entry["manifest_sha256"])), (MANIFEST_SIDECAR_FILENAME, None, None), *training]


def fetch_verified(open_source: OpenSource, rel: str, dest: Path, size: int | None, sha256: str | None) -> int:
    """Copy `rel` to `dest`, hashing the stream as it is written; raise unless its size and SHA-256 match the index."""
    tmp = dest.with_name(f".{dest.name}.part")
    digest, n = hashlib.sha256(), 0
    with open_source(rel) as src, tmp.open("wb") as fh:
        while chunk := src.read(CHUNK):
            digest.update(chunk)
            fh.write(chunk)
            n += len(chunk)
    got = digest.hexdigest()
    if (size is not None and n != size) or (sha256 is not None and got != sha256):
        tmp.unlink()
        raise RuntimeError(
            f"staged {rel} does not match the corpus index: {n} bytes with SHA-256 {got}, "
            f"index has {size if size is not None else 'any'} bytes with SHA-256 {sha256}"
        )
    os.replace(tmp, dest)
    return n


def read_ledger(root: Path) -> dict[str, dict[str, Any]]:
    """Shards staged and verified under `root`: rel_path -> {manifest_sha256, bytes}."""
    p = root / LEDGER_FILENAME
    return json.loads(p.read_text("utf-8")) if p.is_file() else {}


def _write_ledger(root: Path, ledger: Mapping[str, Mapping[str, Any]]) -> None:
    tmp = root / f"{LEDGER_FILENAME}.part"
    tmp.write_text(json.dumps(ledger, sort_keys=True), "utf-8")
    os.replace(tmp, root / LEDGER_FILENAME)


def stage_planned_shards(open_source: OpenSource, entries: Sequence[Mapping[str, Any]], root: Path, *,
                         verify: VerifyShard, streams: int = STAGE_STREAMS) -> dict[str, Any]:
    """Make `root` hold exactly the verified shards of `entries`; return counts and bytes for the run's record.

    Staged shards outside the plan (or staged from a different manifest) are deleted first. Planned shards already in
    the ledger are kept as they are; the others are fetched `streams` shards at a time, each file stream-verified and
    each shard then passed to `verify(entry, root)`. The first failure cancels the shards not yet started and raises.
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
        n = sum(fetch_verified(open_source, f"{rel}/{name}", shard_dir / name, size, sha)
                for name, size, sha in shard_files(entry))
        verify(entry, root)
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
