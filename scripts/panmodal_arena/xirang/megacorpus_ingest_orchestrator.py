#!/usr/bin/env python3
"""Stage sources and manage the leased work queue of the Xirang MegaCorpus ingestion.

Queue and bookkeeping subcommands run on the dev box over `--megacorpus-root` (the shared-storage root the hub
serves). Each is an explicit one-shot step, so nothing long-lived holds file descriptors and every step is resumable.
No subcommand ever deletes a raw source, a shard or an index: superseded shards and task files are moved into
`_quarantine/<reason>/` with a JSONL ledger.

  quarantine            move shards whose source_tag matches a regex (and matching done-task markers) aside
  retire-legacy-queue   move pending/failed (and, with no live workers, running) legacy task files aside
  enqueue-seq-chunks    (re-)enqueue tasks for the chunks staged so far (idempotent; re-run while chunking runs)
  enqueue-foldseek-slices  enqueue struct3d tasks for slice tars or slice directories
  enqueue-delta-screens enqueue delta screens for Track A shards sealed against a predecessor shield
  enqueue-heavy-staging enqueue one memory-heavy staging step below as a `sidecar_heavy_staging` task
  progress-log          append one compact progress line every `--interval-sec` (run as one background process)
  final-shard-list      list the sealed shards of completed tasks (plus allowed legacy shards) for an index build

Memory-heavy staging steps run only inside GPU-pod sidecar workers (`megacorpus_ingest_worker.py`), which have the
memory the 8 GiB dev box lacks but no shared-storage mount: they read every input as a stream from the hub and stage
every output back through it under the same names, so downstream steps consume them unchanged. The worker passes
`--scratch-dir` and the task's declared `--mem-gib` / `--scratch-gib`; each step states its peak memory and fails
before allocating it when the declared budget is smaller. The hub address and token come from the environment.

  slice-esmatlas-db     ESM Atlas high-confidence selection + contiguous-range Foldseek slices + quality TSVs
  build-afdb50-confidence-table  sealed seq_sha256 -> (confidence kind, pLDDT) table for AFDB50 chains
  chunk-fasta           resumable FASTA / MMseqs2-DB / A3M-tar -> `<tag>_chunkNNNN.fa.gz` chunks; cluster members
                        carry their source cluster id as an `SC=<int>` header token (an MMseqs2 source's from the
                        membership map of its cluster or alignment DB)

Task ids keep the legacy `seq_<tag>_<trk4>_cNNNN` / `s3d_<prefix>_sNNN` forms so completed tasks are recognised.
Lower `priority` runs first (hub `pop_task` order).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
import contextlib
from datetime import datetime, timezone
import gzip
import itertools
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.stream_xirang_panmodal_megacorpus import (  # noqa: E402
    MMSEQS_DBTYPE_AMINO_ACIDS,
    NO_SOURCE_CLUSTER,
    SHIELD_DELTA_RECEIPTS_DIRNAME,
    SOURCE_CLUSTER_HEADER_PREFIX,
    _parse_a3m_entry,
    iter_a3m_ffdata_stream_entries,
    slugify_source_tag,
)
from scripts.panmodal_arena.xirang.megacorpus_ingest_worker import HEAVY_STAGING, Hub  # noqa: E402
from src.infosd.core.io import sha256_file, write_json_with_sha256  # noqa: E402
from src.infosd.panmodal_arena.megacorpus import extract_uniprot_accession, seq_sha256_bytes32  # noqa: E402
from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    SEQ_BASE_DIRNAME,
    SEQ_COMPLEMENT_DIRNAME,
    STRUCT3D_BASE_DIRNAME,
    STRUCT3D_COMPLEMENT_DIRNAME,
    _source_tag_allowed,
    load_shield_lineage,
)

TRACK_A = "zero_leakage"
TRACK_B = "open_comparable_complement"
SHARD_KINDS = (SEQ_BASE_DIRNAME, SEQ_COMPLEMENT_DIRNAME, STRUCT3D_BASE_DIRNAME, STRUCT3D_COMPLEMENT_DIRNAME)
QUEUE_SUBDIRS = ("pending", "running", "done", "failed")
FOLDSEEK_SUFFIXES = ("", "_ss", "_ca", "_h")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[{_now()}] {msg}", flush=True)


class Queue:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.q = root / "_work_queue"

    def known(self, task_id: str) -> str | None:
        for sub in ("done", "running", "pending"):
            if (self.q / sub / f"{task_id}.json").exists():
                return sub
        return None

    def enqueue(self, task_id: str, payload: dict[str, Any], *, priority: int) -> bool:
        if self.known(task_id) is not None:
            return False
        if (self.q / "failed" / f"{task_id}.json").exists():
            raise RuntimeError(f"Task {task_id} previously failed; inspect and retire it before re-enqueueing")
        doc = {**payload, "task_id": task_id, "priority": int(priority), "enqueued_utc": _now()}
        tmp = self.q / f".{task_id}.tmp"
        tmp.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.q / "pending" / f"{task_id}.json")
        return True


def _hub() -> Hub:
    return Hub(os.environ["MEGACORPUS_HUB_URL"], os.environ["MEGACORPUS_HUB_TOKEN"])


def _require_budget(what: str, need_bytes: float, budget_gib: float) -> None:
    if need_bytes > budget_gib * 2**30:
        raise RuntimeError(f"{what} needs {need_bytes / 2**30:.1f} GiB, more than the declared {budget_gib:g} GiB")


def _read_exact(fh: Any, n: int, name: str) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        b = fh.read(n - len(buf))
        if not b:
            raise RuntimeError(f"{name} ended {n - len(buf)} bytes short of an entry")
        buf += b
    return bytes(buf)


class _ForwardReader:
    """Entries of a streamed MMseqs2 data file, read in increasing offset order; the bytes between them are skipped."""

    def __init__(self, fh: Any, name: str) -> None:
        self.fh, self.name, self.pos = fh, name, 0

    def read_at(self, off: int, n: int) -> bytes:
        if off < self.pos:
            raise RuntimeError(f"{self.name}: an entry at byte {off} lies before byte {self.pos}; the data are not "
                               "stored in index order, which streaming needs")
        while self.pos < off:
            b = self.fh.read(min(off - self.pos, 8 << 20))
            if not b:
                raise RuntimeError(f"{self.name} ended at byte {self.pos}, before an entry at byte {off}")
            self.pos += len(b)
        self.pos += n
        return _read_exact(self.fh, n, self.name)


def _read_all(hub: Hub, rel: str) -> bytes:
    with hub.stream(rel) as fh:
        return b"".join(iter(lambda: fh.read(8 << 20), b""))


def _fetch_within(hub: Hub, rel: str, dest: Path, budget_gib: float) -> Path:
    """Copy a hub file into scratch once its announced size fits the task's scratch budget."""
    with hub.stream(rel) as fh, dest.open("wb") as out:
        _require_budget(rel, fh.size, budget_gib)
        shutil.copyfileobj(fh, out, 8 << 20)
    return dest


def _quarantine_move(root: Path, reason: str, rel: str, ledger_extra: dict[str, Any]) -> None:
    src = root / rel
    dest = root / "_quarantine" / reason / rel
    if dest.exists():
        raise FileExistsError(f"Quarantine destination already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dest)
    with (root / "_quarantine" / reason / "moves.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"from": rel, "to": str(dest.relative_to(root)), "moved_utc": _now(), **ledger_extra}) + "\n")


def cmd_quarantine(args: argparse.Namespace) -> None:
    root, pat = args.megacorpus_root, re.compile(args.tag_regex)
    moved: Counter[str] = Counter()
    for kind in args.kind:
        for man in sorted((root / kind).glob("*/shard_manifest.json")):
            doc = json.loads(man.read_text(encoding="utf-8"))
            tag = str(doc.get("source_tag", ""))
            if not pat.fullmatch(tag):
                continue
            n = int(doc.get("n_sequences", doc.get("n_chains", 0)))
            moved[f"{kind}:{tag}"] += n
            if not args.dry_run:
                _quarantine_move(root, args.reason, f"{kind}/{man.parent.name}", {"source_tag": tag, "n_items": n})
    if args.done_task_regex:
        tpat = re.compile(args.done_task_regex)
        for p in sorted((root / "_work_queue/done").glob("*.json")):
            if tpat.fullmatch(p.stem):
                moved["done_task_markers"] += 1
                if not args.dry_run:
                    _quarantine_move(root, args.reason, f"_work_queue/done/{p.name}", {})
    log(f"quarantine reason={args.reason} dry_run={args.dry_run}: {dict(sorted(moved.items()))}")


def cmd_retire_legacy_queue(args: argparse.Namespace) -> None:
    root = args.megacorpus_root
    subs = ["pending", "failed"] + (["running"] if args.include_running else [])
    for sub in subs:
        files = sorted((root / "_work_queue" / sub).glob("*.json"))
        for p in files:
            _quarantine_move(root, args.reason, f"_work_queue/{sub}/{p.name}", {})
        log(f"retired {len(files)} {sub} task files -> _quarantine/{args.reason}/_work_queue/{sub}/")


def cmd_requeue_failed(args: argparse.Namespace) -> None:
    """Return failed tasks to pending after their root cause is fixed; each failure is kept in a ledger."""
    q, pat = args.megacorpus_root / "_work_queue", re.compile(args.task_regex)
    runtime_fields = ("ack", "claimed_by", "claimed_utc", "claimed_unix", "completed_utc", "lease_token",
                      "lease_expires_unix", "n_claims")
    n = 0
    for p in sorted((q / "failed").glob("*.json")):
        if not pat.fullmatch(p.stem):
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        with (q / "requeued_failures.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"task_id": p.stem, "reason": args.reason, "requeued_utc": _now(),
                                 **{k: doc.get(k) for k in ("ack", "claimed_by", "completed_utc")}}) + "\n")
        tmp = q / f".{p.stem}.tmp"
        tmp.write_text(json.dumps({k: v for k, v in doc.items() if k not in runtime_fields}, indent=2, sort_keys=True),
                       encoding="utf-8")
        os.replace(tmp, q / "pending" / p.name)
        p.unlink()
        n += 1
    log(f"requeued {n} failed tasks matching {args.task_regex!r} (reason={args.reason})")


# --------------------------------------------------------------------------- #
# Sequence chunking
# --------------------------------------------------------------------------- #

SEQ_STAGE_REL = "_staging/seq_sources"


def _skip_fasta_records(fh: Any, n_skip: int, block: int = 64 << 20) -> Iterator[bytes]:
    """Yield the binary FASTA lines that follow the first `n_skip` records (counted by line-initial `>`)."""
    seen, prev_nl, rest = 0, True, b""
    while n_skip > 0:
        blk = fh.read(block)
        if not blk:
            raise RuntimeError(f"Source ended after {seen} records while skipping {n_skip}")
        starts = [m.start() + 1 for m in re.finditer(rb"\n>", blk)]
        if prev_nl and blk.startswith(b">"):
            starts.insert(0, 0)
        if seen + len(starts) > n_skip:
            rest = blk[starts[n_skip - seen] :]
            break
        seen += len(starts)
        prev_nl = blk.endswith(b"\n")
    carry = rest
    while True:
        lines = carry.split(b"\n")
        carry = lines.pop()
        yield from (ln + b"\n" for ln in lines)
        blk = fh.read(block)
        if not blk:
            if carry:
                yield carry + b"\n"
            return
        carry += blk


MEMBERSHIP_BYTES_PER_KEY, MEMBERSHIP_BYTES_PER_CLUSTER = 4, 56  # the map; the index, its sort order and sorted copy


def _load_mmseqs_cluster_of(
    hub: Hub, membership_db: str, n_member_keys: int, mem_gib: float, *, group_bytes: int = 256 << 20
) -> tuple[np.ndarray, dict[str, int]]:
    """Member key -> cluster key (`uint32`, `NO_SOURCE_CLUSTER` where unlisted) from an MMseqs2 cluster or alignment
    DB, whose entry for each cluster (keyed by its representative) starts every line with one member key, followed by
    a tab, a space (ColabFoldDB's `_db_aln` separates its fields with spaces) or the line's end.

    The map must be whole in memory: `MEMBERSHIP_BYTES_PER_KEY` per sequence key plus `MEMBERSHIP_BYTES_PER_CLUSTER`
    per cluster plus 2 GiB of group buffers, checked against `mem_gib` once the clusters are counted. The DB is
    streamed in data order, one group of whole entries at a time, with vectorized parsing; a member listed by several
    clusters keeps the first, and the count of such members is returned with the other statistics.
    """
    with hub.stream(f"{membership_db}.index") as fh:
        idx = _load_index_columns(fh)
    _require_budget(f"{membership_db} ({n_member_keys:,} sequence keys, {idx.shape[0]:,} clusters)",
                    MEMBERSHIP_BYTES_PER_KEY * n_member_keys + MEMBERSHIP_BYTES_PER_CLUSTER * idx.shape[0] + 2 * 2**30,
                    mem_gib)
    idx = idx[np.argsort(idx[:, 1], kind="stable")]
    if int(idx[:, 0].max()) >= NO_SOURCE_CLUSTER:
        raise RuntimeError(f"{membership_db}: cluster keys do not fit uint32")
    cluster_of = np.full(n_member_keys, NO_SOURCE_CLUSTER, dtype=np.uint32)
    n_lines = n_multi = 0
    with hub.stream(membership_db) as fh:
        data = _ForwardReader(fh, membership_db)
        g0 = 0
        while g0 < idx.shape[0]:
            start = int(idx[g0, 1])
            g1 = max(g0 + 1, int(np.searchsorted(idx[:, 1], start + group_bytes, side="left")))
            end = int(idx[g1 - 1, 1] + idx[g1 - 1, 2])
            a = np.frombuffer(data.read_at(start, end - start), dtype=np.uint8)
            ent = idx[g0:g1, 1] - start
            cand = np.concatenate([ent, np.flatnonzero(a == 10) + 1])
            cand = cand[cand < a.size]
            starts = np.unique(cand[(a[cand] >= 48) & (a[cand] <= 57)])  # line starts that begin with a digit
            val = np.zeros(starts.size, dtype=np.int64)
            pos = starts.copy()
            alive = np.ones(starts.size, dtype=bool)
            while alive.any():
                d = a[np.minimum(pos, a.size - 1)].astype(np.int64)
                alive &= (pos < a.size) & (d >= 48) & (d <= 57)
                val[alive] = val[alive] * 10 + d[alive] - 48
                pos[alive] += 1
            term = a[np.minimum(pos, a.size - 1)]
            if not bool(np.all((pos < a.size) & ((term == 9) | (term == 10) | (term == 32)))):
                raise RuntimeError(f"{membership_db}: a line near byte {start} does not start with a key and then a "
                                   "tab, space or newline")
            if val.size and int(val.max()) >= n_member_keys:
                raise RuntimeError(f"{membership_db}: member key {int(val.max())} >= {n_member_keys} sequence keys")
            reps = idx[g0 + np.searchsorted(ent, starts, side="right") - 1, 0]
            members, first = np.unique(val, return_index=True)
            free = cluster_of[members] == NO_SOURCE_CLUSTER
            n_multi += int(val.size - members.size) + int((~free).sum())
            cluster_of[members[free]] = reps[first[free]]
            n_lines += int(val.size)
            g0 = g1
    stats = {
        "n_clusters": int(idx.shape[0]),
        "n_member_lines": n_lines,
        "n_members_in_several_clusters": n_multi,
        "n_sequence_keys_without_cluster": int((cluster_of == NO_SOURCE_CLUSTER).sum()),
    }
    log(f"{membership_db}: {stats}")
    return cluster_of, stats


def _index_rows(fh: Any) -> Iterator[list[int]]:
    for b in _line_blocks(fh):
        yield from np.array(b.split(), dtype=np.int64).reshape(-1, 3).tolist()


def _mmseqs_n_keys_in_key_order(hub: Hub, db: str) -> int:
    """1 + the largest key of an MMseqs2 DB, after checking that its data are stored in key order (as streaming
    needs), so a DB that cannot be streamed fails before any work rather than hours into it."""
    last = np.array([-1, -1], dtype=np.int64)
    with hub.stream(f"{db}.index") as fh:
        for b in _line_blocks(fh):
            a = np.array(b.split(), dtype=np.int64).reshape(-1, 3)[:, :2]
            if not np.all(np.diff(np.vstack([last, a]), axis=0) > 0):
                raise RuntimeError(f"{db}: keys or data are not in key order, which streaming needs")
            last = a[-1]
    return int(last[0]) + 1


def _iter_mmseqs_stream_records(
    hub: Hub, db: str, *, source_tag: str, cluster_of: np.ndarray | None, min_len: int = 50, max_len: int = 1024
) -> Iterator[tuple[Any, ...]]:
    """The records `_iter_mmseqs_seq_flat_db` yields from local files (same ids, length filter and cluster check),
    read from hub streams of the amino-acid DB and its headers, each once front to back."""
    raw = _read_all(hub, f"{db}.dbtype")
    dbtype = int.from_bytes(raw, "little")
    if len(raw) != 4 or (dbtype & 0xFFFF) != MMSEQS_DBTYPE_AMINO_ACIDS or (dbtype >> 16) & 1:
        raise ValueError(f"{db} is not an uncompressed MMseqs2 amino-acid DB")
    tag_upper = slugify_source_tag(source_tag).upper()[:12] or "MMSEQS"
    with hub.stream(f"{db}.index") as s_idx, hub.stream(db) as s_data, hub.stream(f"{db}_h.index") as h_idx, \
            hub.stream(f"{db}_h") as h_data:
        seqs, hdrs = _ForwardReader(s_data, db), _ForwardReader(h_data, f"{db}_h")
        h_rows = _index_rows(h_idx)
        h_cur = next(h_rows, None)
        for key, s_off, s_len in _index_rows(s_idx):
            while h_cur is not None and h_cur[0] < key:
                h_cur = next(h_rows, None)
            if s_len < min_len:
                continue
            sq = seqs.read_at(s_off, s_len).rstrip(b"\x00\r\n ").decode("ascii", errors="replace").upper()
            if "\n" in sq or sq.startswith(">"):
                raise ValueError(f"Multi-line entry {key} in amino-acid DB {db}; not a flat sequence DB")
            if not (min_len <= len(sq) <= max_len):
                continue
            rid = f"{tag_upper}_{key}"
            if h_cur is not None and h_cur[0] == key:
                fields = hdrs.read_at(h_cur[1], h_cur[2]).rstrip(b"\x00\r\n ").decode("utf-8", errors="replace").split()
                if fields:
                    rid = fields[0].lstrip(">")
            if cluster_of is None:
                yield rid, "", sq
                continue
            cid = int(cluster_of[key]) if key < cluster_of.size else NO_SOURCE_CLUSTER
            if cid == NO_SOURCE_CLUSTER:
                raise ValueError(f"Member key {key} of {db} has no source cluster")
            yield rid, "", sq, cid


def _iter_source_fasta_lines(
    hub: Hub, args: argparse.Namespace, n_skip: int, cluster_of: np.ndarray | None = None
) -> Iterator[bytes]:
    if args.source_format == "fasta":
        with hub.stream(args.source) as fh:
            yield from _skip_fasta_records(gzip.GzipFile(fileobj=fh) if args.source.endswith(".gz") else fh, n_skip)
        return
    if args.source_format == "mmseqs_db":
        yield from _fasta_lines(_iter_mmseqs_stream_records(
            hub, args.source, source_tag=args.source_tag, cluster_of=cluster_of), n_skip)
        return
    with hub.stream(args.source) as fh:  # a3m_tar: the `_a3m.ffdata` member of a (gzipped) tar, never extracted
        tf = tarfile.open(fileobj=fh, mode="r|*")
        member_stream = None
        for m in tf:
            if m.name.endswith(args.a3m_member_suffix):
                member_stream = tf.extractfile(m)
                break
        if member_stream is None:
            raise RuntimeError(f"No member ending with {args.a3m_member_suffix!r} in {args.source}")
        entries = iter_a3m_ffdata_stream_entries(member_stream)
        if args.source_cluster_kind:  # one A3M entry is one source cluster: its ordinal in the ffdata is the id
            yield from _fasta_lines(((*rec, k) for k, entry in enumerate(entries) for rec in _parse_a3m_entry(entry)),
                                    n_skip)
        else:
            yield from _fasta_lines((rec for entry in entries for rec in _parse_a3m_entry(entry)), n_skip)


def _fasta_lines(records: Iterable[tuple[Any, ...]], n_skip: int) -> Iterator[bytes]:
    for i, (rid, _fam, sq, *sc) in enumerate(records):
        if i >= n_skip:
            tok = f" {SOURCE_CLUSTER_HEADER_PREFIX}{sc[0]}" if sc else ""
            yield f">{rid}{tok}\n{sq}\n".encode("utf-8")


def _seq_task(args: argparse.Namespace, chunk: Path, idx: int, track: str) -> tuple[str, dict[str, Any]]:
    tag = args.source_tag
    payload: dict[str, Any] = {
        "kind": "named_seq_chunk",
        "source_tag": tag if track == TRACK_A else f"{tag}_homolog_complement",
        "chunk_rel": str(chunk.relative_to(args.megacorpus_root)),
        "corpus_track": track,
        "split_fasta_fragments": bool(args.split_fasta_fragments),
    }
    if args.source_records:
        payload["source_records"] = args.source_records
    if args.source_cluster_kind:
        payload["source_cluster_kind"] = args.source_cluster_kind
    return f"seq_{tag}_{track[:4]}_c{idx:04d}", payload


def _enqueue_chunk(args: argparse.Namespace, queue: Queue, chunk: Path, idx: int) -> None:
    for track in args.tracks:
        tid, payload = _seq_task(args, chunk, idx, track)
        queue.enqueue(tid, payload, priority=args.priority)


def cmd_chunk_fasta(args: argparse.Namespace) -> None:
    """Cut a FASTA, MMseqs2-DB or A3M-tar source streamed from the hub into `<tag>_chunkNNNN.fa.gz` chunks, staged
    one at a time beside a progress record that a rerun resumes from; the dev box enqueues their tasks
    (`enqueue-seq-chunks`). Memory is small except for an MMseqs2 source's membership map
    (`_load_mmseqs_cluster_of`); scratch holds one chunk."""
    if args.source_cluster_kind and args.source_format == "fasta":
        raise ValueError("A plain FASTA source carries no cluster ids; --source-cluster-kind needs mmseqs_db or a3m_tar")
    if bool(args.membership_db) != (args.source_format == "mmseqs_db" and bool(args.source_cluster_kind)):
        raise ValueError("--membership-db is given exactly with an mmseqs_db source and --source-cluster-kind")
    hub, tag, rpc = _hub(), args.source_tag, int(args.records_per_chunk)
    done_rel, progress_rel = f"{SEQ_STAGE_REL}/.chunked_{tag}.done", f"{SEQ_STAGE_REL}/.chunking_{tag}.json"
    if hub.exists(done_rel):
        log(f"{tag}: already chunked ({hub.read_text(done_rel).strip()})")
        return
    chunk_p, progress_p = args.scratch_dir / "chunk.fa.gz", args.scratch_dir / "progress.json"
    progress = {"n_chunks": 0, "records_per_chunk": rpc, "source_cluster_kind": args.source_cluster_kind}

    def _stage_progress(**update: int) -> None:
        progress.update(update)
        progress_p.write_text(json.dumps(progress) + "\n", encoding="utf-8")
        hub.stage(progress_rel, progress_p)

    if hub.exists(progress_rel):  # resuming skips n_chunks * records_per_chunk records, so the chunking must match
        staged = json.loads(hub.read_text(progress_rel))
        if {k: staged[k] for k in ("records_per_chunk", "source_cluster_kind")} != {
                k: progress[k] for k in ("records_per_chunk", "source_cluster_kind")}:
            raise RuntimeError(f"{tag}: {progress_rel} records other chunking ({staged}); refusing to resume")
        progress = staged
    elif hub.exists(f"{SEQ_STAGE_REL}/{tag}_chunk0000.fa.gz"):
        raise RuntimeError(f"{tag}: chunks exist without {progress_rel}; another run made them, refusing to overwrite")
    else:  # staged before any chunk, so a chunk staged just before a kill is rewritten on resume, not refused
        _stage_progress()
    n_skip = progress["n_chunks"] * rpc
    log(f"{tag}: resuming after {progress['n_chunks']} staged chunks ({n_skip:,} records)")
    cluster_of, membership = None, None
    if args.source_format == "mmseqs_db":
        n_keys = _mmseqs_n_keys_in_key_order(hub, args.source)
        _mmseqs_n_keys_in_key_order(hub, f"{args.source}_h")
        if args.membership_db:
            cluster_of, membership = _load_mmseqs_cluster_of(hub, args.membership_db, n_keys, args.mem_gib)
            if membership["n_sequence_keys_without_cluster"]:
                raise RuntimeError(f"{tag}: {membership['n_sequence_keys_without_cluster']:,} sequence keys have no cluster")

    def _stage_chunk(idx: int, n_records: int) -> None:
        hub.stage(f"{SEQ_STAGE_REL}/{tag}_chunk{idx:04d}.fa.gz", chunk_p)
        _stage_progress(n_chunks=idx + 1, n_records=n_records)

    def _open_chunk() -> gzip.GzipFile:  # no timestamp in the header: a resumed run writes byte-identical chunks
        return gzip.GzipFile(chunk_p, "wb", compresslevel=1, mtime=0)

    idx, count, n_total = progress["n_chunks"], 0, n_skip
    out = _open_chunk()
    for line in _iter_source_fasta_lines(hub, args, n_skip, cluster_of):
        if line.startswith(b">"):
            if count >= rpc:
                out.close()
                _stage_chunk(idx, n_total)
                idx, count = idx + 1, 0
                out = _open_chunk()
            count += 1
            n_total += 1
        out.write(line)
    out.close()
    if n_total == 0:
        raise RuntimeError(f"{tag}: source {args.source} produced 0 records")
    if count > 0:
        _stage_chunk(idx, n_total)
        idx += 1
    receipt = {"n_records": n_total, "n_chunks": idx, "finished_utc": _now()}
    if args.source_cluster_kind:
        receipt["source_cluster_kind"] = args.source_cluster_kind
    if membership is not None:
        receipt["membership"] = membership
    done_p = args.scratch_dir / "chunked.done"
    done_p.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    hub.stage(done_rel, done_p)
    log(f"{tag}: chunked {n_total:,} records into {idx} chunks")


def cmd_enqueue_seq_chunks(args: argparse.Namespace) -> None:
    if (args.source_records == "cluster_members") != bool(args.source_cluster_kind):
        raise ValueError("--source-cluster-kind is given exactly with --source-records cluster_members")
    stage = args.megacorpus_root / SEQ_STAGE_REL
    queue = Queue(args.megacorpus_root)
    chunks = sorted(stage.glob(f"{args.source_tag}_chunk[0-9][0-9][0-9][0-9].fa.gz"))
    if not chunks:
        raise RuntimeError(f"No chunks for {args.source_tag} in {stage}")
    for p in chunks:
        _enqueue_chunk(args, queue, p, int(p.name[len(args.source_tag) + 6 : -6]))
    log(f"{args.source_tag}: {len(chunks)} chunks x {len(args.tracks)} tracks offered to the queue")


# --------------------------------------------------------------------------- #
# Foldseek slicing (contiguous key ranges, one slice open at a time)
# --------------------------------------------------------------------------- #


def _line_blocks(fh: Any, block: int = 64 << 20) -> Iterator[bytes]:
    """Blocks of whole lines (each ending in a newline) read from a binary stream."""
    carry = b""
    while blk := fh.read(block):
        blk = carry + blk
        cut = blk.rfind(b"\n") + 1
        carry = blk[cut:]
        if cut:
            yield blk[:cut]
    if carry:
        yield carry + b"\n"


def _load_index_columns(fh: Any) -> np.ndarray:
    """Parse an MMseqs2 `.index` (key, offset, length) read from a binary stream into an int64[N, 3] array."""
    return np.concatenate([np.array(b.split(), dtype=np.int64).reshape(-1, 3) for b in _line_blocks(fh)])


def _load_esmatlas_quality(parquet_p: Path, want: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-entry (pLDDT 0-100, pTM) for sorted unique numeric MGYP ids `want`, streamed from the ESM Atlas metadata.

    Entries without metadata get NaN (and are rejected downstream); duplicate ids keep their minimum (strictest).
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    plddt = np.full(want.size, np.inf)
    ptm = np.full(want.size, np.inf)
    n_rows = 0
    for batch in pq.ParquetFile(parquet_p).iter_batches(batch_size=4_000_000, columns=["id", "ptm", "plddt"]):
        n_rows += batch.num_rows
        num = pc.cast(pc.utf8_slice_codeunits(batch.column("id"), 4), pa.int64()).to_numpy()
        pos = np.minimum(np.searchsorted(want, num), want.size - 1)
        hit = want[pos] == num
        np.minimum.at(plddt, pos[hit], batch.column("plddt").to_numpy(zero_copy_only=False)[hit] * 100.0)
        np.minimum.at(ptm, pos[hit], batch.column("ptm").to_numpy(zero_copy_only=False)[hit])
    missing = ~np.isfinite(plddt)
    plddt[missing] = np.nan
    ptm[missing] = np.nan
    log(f"ESM Atlas metadata: scanned {n_rows:,} rows; {int((~missing).sum()):,} of {want.size:,} DB ids have metadata")
    return plddt, ptm


def _mgyp_ids(blk: bytes) -> np.ndarray:
    return np.array(re.findall(rb"MGYP(\d{12})", blk), dtype="S12").astype(np.int64)


ESMATLAS_BYTES_PER_ENTRY = 200  # four index arrays (96 B), MGYP ids, metadata join and selection arrays


def cmd_slice_esmatlas_db(args: argparse.Namespace) -> None:
    """Slice the ESM Atlas high-quality Foldseek DB into contiguous key ranges, keeping only entries whose own
    metadata row passes `pLDDT >= --min-plddt` and `pTM >= --min-ptm`, and write each slice's quality TSV.

    Each DB file is streamed once, front to back, so all four data files must be stored in key order (checked before
    anything is written). Peak memory is `ESMATLAS_BYTES_PER_ENTRY` per DB entry plus 1 GiB (about 8 GiB for 37M
    entries); scratch holds the metadata parquet, then one slice at a time. Both are checked against the declared
    budgets before they are used.

    A rerun resumes: the selection (rows, ids, pLDDT, pTM) is staged as `<tag>_<n>slices.selection.npz` once computed
    and reused when its filters match, which skips the header parse and the metadata join; each slice is staged with a
    `slice.done` marker last, and slices that have one are skipped.
    """
    hub, db, scratch = _hub(), args.db_prefix, args.scratch_dir
    out_rel = "_staging/pod_slices"
    done_rel = f"{out_rel}/{args.tag_prefix}_{args.n_slices}slices.done"
    sel_rel = f"{out_rel}/{args.tag_prefix}_{args.n_slices}slices.selection.npz"
    if hub.exists(done_rel):
        raise RuntimeError(f"{done_rel} exists; slices already written")
    idx: dict[str, np.ndarray] = {}
    for s in FOLDSEEK_SUFFIXES:
        with hub.stream(f"{db}{s}.index") as fh:
            idx[s] = _load_index_columns(fh)
        if s == "":
            n_db = idx[s].shape[0]
            _require_budget(f"{db} ({n_db:,} entries)", ESMATLAS_BYTES_PER_ENTRY * n_db + 2**30, args.mem_gib)
    keys = idx[""][:, 0]
    if not np.all(np.diff(keys) > 0):
        raise RuntimeError(f"{db}.index keys are not strictly increasing")
    for s, a in idx.items():
        if not np.array_equal(a[:, 0], keys):
            raise RuntimeError(f"{db}{s}.index keys differ from {db}.index")
        if not np.all(np.diff(a[:, 1]) > 0):
            raise RuntimeError(f"{db}{s} data are not stored in key order, which streaming needs")
    sel_meta = np.asarray([n_db, args.min_len, args.max_len, args.min_plddt, args.min_ptm, args.n_slices], dtype=np.float64)
    if hub.exists(sel_rel):
        sel_p = _fetch_within(hub, sel_rel, scratch / "selection.npz", args.scratch_gib)
        with np.load(sel_p) as z:
            if not np.array_equal(z["meta"], sel_meta):
                raise RuntimeError(f"{sel_rel} records other filters ({z['meta'].tolist()}); refusing to resume")
            sel, sel_ids, sel_plddt, sel_ptm = z["sel"], z["ids"], z["plddt"], z["ptm"]
        sel_p.unlink()
        n = int(sel.size)
        log(f"{args.tag_prefix}: resuming with the staged selection of {n:,} entries")
    else:
        with hub.stream(f"{db}_h") as fh:  # headers end in "\n\0": whole lines never split a header
            ids = np.concatenate([_mgyp_ids(b) for b in _line_blocks(fh)])
        if ids.size != n_db:
            raise RuntimeError(f"Parsed {ids.size:,} MGYP ids from {db}_h for {n_db:,} index entries")
        want = np.unique(ids)
        parquet = _fetch_within(hub, args.quality_parquet, scratch / "quality.parquet", args.scratch_gib)
        plddt_u, ptm_u = _load_esmatlas_quality(parquet, want)
        parquet.unlink()
        pos = np.searchsorted(want, ids)
        plddt, ptm = plddt_u[pos], ptm_u[pos]
        del want, plddt_u, ptm_u, pos
        seq_len = idx[""][:, 2] - 2  # stored residues + "\n\0"
        keep = (seq_len >= args.min_len) & (seq_len <= args.max_len) & (plddt >= args.min_plddt) & (ptm >= args.min_ptm)
        sel = np.flatnonzero(keep)
        n = int(sel.size)
        log(f"{args.tag_prefix}: {n_db:,} entries; {int(np.isnan(plddt).sum()):,} without metadata; "
            f"{n:,} pass length + pLDDT>={args.min_plddt} + pTM>={args.min_ptm} -> {args.n_slices} slices")
        if n == 0:
            raise RuntimeError(f"0 eligible entries in {db}")
        sel_ids, sel_plddt, sel_ptm = ids[sel], plddt[sel], ptm[sel]
        del ids, plddt, ptm, seq_len, keep
        sel_p = scratch / "selection.npz"
        np.savez(sel_p, meta=sel_meta, sel=sel, ids=sel_ids, plddt=sel_plddt, ptm=sel_ptm)
        hub.stage(sel_rel, sel_p)
        sel_p.unlink()
    bounds = [n * i // args.n_slices for i in range(args.n_slices + 1)]
    # a slice in scratch: its entries in four data files, plus four index lines and one quality line per entry
    entry_bytes = np.concatenate([[0], np.cumsum(sum(a[sel, 2] for a in idx.values()) + 200)])
    _require_budget("the largest slice", max(int(entry_bytes[b1] - entry_bytes[b0]) for b0, b1 in zip(bounds, bounds[1:])),
                    args.scratch_gib)
    dbtypes = {s: _read_all(hub, f"{db}{s}.dbtype") for s in FOLDSEEK_SUFFIXES}

    with contextlib.ExitStack() as streams:
        data = {s: _ForwardReader(streams.enter_context(hub.stream(f"{db}{s}")), f"{db}{s}") for s in FOLDSEEK_SUFFIXES}
        for s_i in range(args.n_slices):
            name = f"{args.tag_prefix}_s{s_i:03d}"
            if hub.exists(f"{out_rel}/{name}/slice.done"):
                log(f"{args.tag_prefix}: slice {s_i:03d} already staged; skipped")
                continue
            sdir = scratch / name
            sdir.mkdir()
            rows = sel[bounds[s_i] : bounds[s_i + 1]]
            for s in FOLDSEEK_SUFFIXES:
                (sdir / f"{name}{s}.dbtype").write_bytes(dbtypes[s])
                with (sdir / f"{name}{s}").open("wb") as d_fh, (sdir / f"{name}{s}.index").open("w") as i_fh:
                    o = 0
                    for k, off, ln in idx[s][rows].tolist():
                        d_fh.write(data[s].read_at(off, ln))
                        i_fh.write(f"{k}\t{o}\t{ln}\n")
                        o += ln
            with (sdir / "entry_quality.tsv").open("w", encoding="utf-8") as q_fh:
                for j in range(bounds[s_i], bounds[s_i + 1]):
                    q_fh.write(f"MGYP{int(sel_ids[j]):012d}\t{sel_plddt[j]:.3f}\t{sel_ptm[j]:.4f}\n")
            for f in sorted(sdir.iterdir()):
                hub.stage(f"{out_rel}/{name}/{f.name}", f)
            marker = scratch / "slice.done"
            marker.write_text(json.dumps({"n_entries": int(rows.size)}) + "\n")
            hub.stage(f"{out_rel}/{name}/slice.done", marker)  # last: a slice with it is complete
            shutil.rmtree(sdir)
            log(f"{args.tag_prefix}: slice {s_i:03d} staged ({rows.size:,} entries)")
    done = scratch / "slices.done"
    done.write_text(json.dumps({"n_entries": n, "n_slices": args.n_slices, "finished_utc": _now()}) + "\n")
    hub.stage(done_rel, done)


def _slice_db_prefix_name(tag_prefix: str, slice_name: str) -> str:
    """The Foldseek DB prefix inside a slice tar `<tag>_slice_NN[N].tar` or slice directory `<tag>_sNNN` (the slice
    number keeps its width: the AFDB Swiss-Prot and proteome slices have two digits)."""
    digits = re.search(r"(\d{2,3})(?:\.tar)?$", slice_name).group(1)
    return f"{tag_prefix}_s{digits}"


def cmd_enqueue_foldseek_slices(args: argparse.Namespace) -> None:
    root, queue = args.megacorpus_root, Queue(args.megacorpus_root)
    stage = root / "_staging/pod_slices"
    slices = sorted(
        [*stage.glob(f"{args.tag_prefix}_slice_[0-9][0-9].tar"), *stage.glob(f"{args.tag_prefix}_slice_[0-9][0-9][0-9].tar")]
    ) or sorted(p for p in stage.glob(f"{args.tag_prefix}_s[0-9][0-9][0-9]") if p.is_dir())
    if not slices:
        raise RuntimeError(f"No slices for {args.tag_prefix} in {stage}")
    rank = itertools.count()
    for p in slices:
        prefix_name = _slice_db_prefix_name(args.tag_prefix, p.name)
        payload: dict[str, Any] = {
            "kind": "struct3d_foldseek_flat",
            "source_tag": args.source_tag,
            "db_prefix_name": prefix_name,
            "quality": args.quality,
            "min_plddt": args.min_plddt,
            "min_ptm": args.min_ptm,
            "tracks": args.tracks,
        }
        if p.is_dir():
            payload["slice_dir_rel"] = str(p.relative_to(root))
            payload["slice_files"] = sorted(
                f.name for f in p.iterdir() if f.is_file() and f.name not in ("entry_quality.tsv", "slice.done"))
        else:
            payload["slice_rel"] = str(p.relative_to(root))
        if args.quality == "per_entry_quality_tsv":  # one TSV for the source, else each slice directory's own
            if args.quality_rel is None and not p.is_dir():
                raise RuntimeError(f"{p.name} is a slice tar: per_entry_quality_tsv needs --quality-rel")
            payload["quality_rel"] = args.quality_rel or str((p / "entry_quality.tsv").relative_to(root))
        elif args.quality == "afdb_cluster_rep_plddt":
            payload["quality_rel"] = args.quality_rel
        tid = f"s3d_{prefix_name}{args.task_id_suffix}"
        if args.parts == 1:
            queue.enqueue(tid, payload, priority=args.priority + next(rank) * args.rank_priority)
            continue
        for k in range(args.parts):  # entry stripes of one slice, so a slice spreads over several workers
            part = {**payload, "partition_idx": k, "num_partitions": args.parts}
            queue.enqueue(f"{tid}_p{k}of{args.parts}", part, priority=args.priority + next(rank) * args.rank_priority)
    log(f"{args.tag_prefix}: {len(slices)} slices x {args.parts} parts offered to the queue")


# --------------------------------------------------------------------------- #
# AFDB50 confidence table (joined to structure chains at index time through their sequence hash)
# --------------------------------------------------------------------------- #

CONFIDENCE_TABLE_DTYPE = np.dtype([("seq_sha256", "u1", (32,)), ("kind", "u1"), ("plddt", "<f4")])  # 37-byte rows
CONFIDENCE_KINDS = {1: "exact", 2: "cluster_average", 3: "cluster_average_unreconciled"}  # dual_track_index's order
AFDB50_CONFIDENCE_BYTES_PER_ENTRY = 200  # accessions, digests, the join's per-entry arrays and the final sort
MAX_ACCESSION_BYTES = 16  # UniProt accessions have 6 or 10 characters; isoform entries add -<n> (A0A131MBU3-2)
MAX_CLUSTER_FLAGS = 16


def _accessions(tokens: list[bytes], what: str) -> np.ndarray:
    a = np.array(tokens, dtype=bytes)
    if a.dtype.itemsize > MAX_ACCESSION_BYTES:
        raise RuntimeError(f"{what}: accession {max(tokens, key=len)!r} is longer than {MAX_ACCESSION_BYTES} bytes")
    return a.astype(f"S{MAX_ACCESSION_BYTES}")


def _afdb50_slice_entries(hub: Hub, rel: str, prefix_name: str, work: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """(accession, seq_sha256) of every entry of one Foldseek slice, read from its amino-acid and header DBs only,
    and the count of entries without a header (which the structure shard writer skips too)."""
    names = [prefix_name + s for s in ("", ".index", "_h", "_h.index")]
    work.mkdir()
    if rel.endswith(".tar"):
        with hub.stream(rel) as fh, tarfile.open(fileobj=fh, mode="r|") as tf:
            for m in tf:
                name = m.name.removeprefix("./")
                if m.isfile() and name in names:
                    with (work / name).open("wb") as out:
                        shutil.copyfileobj(tf.extractfile(m), out, 8 << 20)
    else:
        for name in names:
            hub.fetch(f"{rel}/{name}", work / name)
    missing = [name for name in names if not (work / name).is_file()]
    if missing:
        raise RuntimeError(f"{rel} lacks {missing}")
    p = work / prefix_name
    with Path(f"{p}.index").open("rb") as s_fh, Path(f"{p}_h.index").open("rb") as h_fh:
        s_idx, h_idx = _load_index_columns(s_fh), _load_index_columns(h_fh)
    if not np.array_equal(s_idx[:, 0], h_idx[:, 0]):
        raise RuntimeError(f"{rel}: sequence and header index keys differ")
    accs, shas, n_no_header = [], bytearray(), 0
    with p.open("rb") as s_fh, Path(f"{p}_h").open("rb") as h_fh, \
            mmap.mmap(s_fh.fileno(), 0, access=mmap.ACCESS_READ) as s_mm, \
            mmap.mmap(h_fh.fileno(), 0, access=mmap.ACCESS_READ) as h_mm:
        for (_, s_off, s_len), (_, h_off, h_len) in zip(s_idx.tolist(), h_idx.tolist()):
            hdr = h_mm[h_off : h_off + h_len].rstrip(b"\x00\r\n ").decode("utf-8", errors="replace")
            if not hdr:
                n_no_header += 1
                continue
            accs.append(extract_uniprot_accession(hdr).encode())
            # hashed exactly as `iter_foldseek_flat_db` hashes the chains it writes into structure shards
            shas += seq_sha256_bytes32(s_mm[s_off : s_off + s_len].rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").upper())
    shutil.rmtree(work)
    return _accessions(accs, rel), np.frombuffer(shas, dtype=np.uint8).reshape(-1, 32), n_no_header


@contextlib.contextmanager
def _hub_gzip(hub: Hub, rel: str) -> Iterator[Any]:
    with hub.stream(rel) as fh, gzip.GzipFile(fileobj=fh) as gz:
        yield gz


# At most this share of file 2's representatives may lack exactly one own row in file 5 (their clusters then get no
# confidence); more means the file coding is not what the join reads. AFDB-cluster v6 has 687 of 2,597,930.
MAX_ANOMALOUS_REPRESENTATIVE_FRACTION = 0.001


def _afdb50_cluster_confidence(
    uacc: np.ndarray, reps_fh: Any, members_fh: Any, *, reps_name: str, members_name: str
) -> dict[str, Any]:
    """Join sorted unique AFDB50 accessions `uacc` to AFDB-cluster v6 file 2 (`reps_fh`) and file 5 (`members_fh`),
    both decompressed binary streams, and run every check on the two files; return per accession of `uacc` its
    confidence `kind` (0 none, 1 exact, 2 cluster_average, 3 cluster_average_unreconciled: a member of a cluster whose
    listed members differ from `nMem`) and `plddt`, whether file 5 does not list it (`unlisted`), lists it several
    times (`ambiguous`), or puts it in a cluster without exactly one representative row (`in_anomalous_cluster`), and
    the manifest's `cluster_flags`. One function for the table builder and for
    `check-afdb50-confidence-join`, so the checks run on real files before a full build are the build's own."""
    reps, n_mem_l, rep_plddt_l, avg_plddt_l = [], [], [], []
    for line in reps_fh:
        pts = line.rstrip(b"\n").split(b"\t")
        if len(pts) != 8:
            raise RuntimeError(f"{reps_name}: {len(pts)} columns, not 8, in {line[:120]!r}")
        reps.append(pts[0])
        n_mem_l.append(int(pts[2]))
        rep_plddt_l.append(float(pts[5]))
        avg_plddt_l.append(float(pts[6]))
    if not reps:
        raise RuntimeError(f"{reps_name} lists no clusters")
    rep_acc = _accessions(reps, reps_name)
    by_acc = np.argsort(rep_acc, kind="stable")
    rep_acc = rep_acc[by_acc]
    if np.any(rep_acc[1:] == rep_acc[:-1]):
        raise RuntimeError(f"{reps_name} lists a representative twice")
    n_mem = np.asarray(n_mem_l, dtype=np.int64)[by_acc]
    rep_plddt = np.asarray(rep_plddt_l, dtype=np.float32)[by_acc]
    avg_plddt = np.asarray(avg_plddt_l, dtype=np.float32)[by_acc]
    del reps, n_mem_l, rep_plddt_l, avg_plddt_l
    n_reps, n_u, nf = rep_acc.size, uacc.size, MAX_CLUSTER_FLAGS

    per_rep_flag = np.zeros(n_reps * nf, dtype=np.int64)  # rows per (file-2 cluster, flag)
    own_per_rep_flag = np.zeros(n_reps * nf, dtype=np.int64)  # the representative's own rows per (cluster, flag)
    rows_per_flag, afdb50_rows_per_flag = np.zeros(nf, dtype=np.int64), np.zeros(nf, dtype=np.int64)
    u_rep = np.full(n_u, -1, dtype=np.int32)  # per AFDB50 accession: its file-2 cluster, flag, and own-row status
    u_flag = np.zeros(n_u, dtype=np.int8)
    u_own = np.zeros(n_u, dtype=bool)
    u_rows = np.zeros(n_u, dtype=np.int32)
    for body in _line_blocks(members_fh):
        t = body[:-1].replace(b"\n", b"\t").split(b"\t")
        if len(t) % 4:
            raise RuntimeError(f"{members_name}: a line has not 4 columns near {body[:120]!r}")
        rep, ent = _accessions(t[0::4], members_name), _accessions(t[1::4], members_name)
        flag = np.array(t[2::4], dtype=bytes).astype(np.int64)
        if flag.min() < 0 or flag.max() >= nf:
            raise RuntimeError(f"{members_name}: cluFlag outside [0, {nf})")
        rp = np.searchsorted(rep_acc, rep)
        r_hit = rep_acc[np.minimum(rp, n_reps - 1)] == rep
        ep = np.searchsorted(uacc, ent)
        e_hit = uacc[np.minimum(ep, n_u - 1)] == ent
        own = rep == ent
        per_rep_flag += np.bincount(rp[r_hit] * nf + flag[r_hit], minlength=n_reps * nf)
        own_per_rep_flag += np.bincount(rp[r_hit & own] * nf + flag[r_hit & own], minlength=n_reps * nf)
        rows_per_flag += np.bincount(flag, minlength=nf)
        afdb50_rows_per_flag += np.bincount(flag[e_hit], minlength=nf)
        u = ep[e_hit]
        np.add.at(u_rows, u, 1)
        u_rep[u] = np.where(r_hit[e_hit], rp[e_hit], -1)
        u_flag[u] = flag[e_hit]
        u_own[u] = own[e_hit]
    ambiguous = u_rows > 1
    n_extra_rows = int((u_rows[ambiguous] - 1).sum())
    own_rows = own_per_rep_flag.reshape(n_reps, nf)
    # a representative listed under its own cluster not exactly once (none, or several rows) leaves its cluster's
    # membership in doubt: the cluster gets no confidence, and is left out of the flag-coding checks below
    anomalous = own_rows.sum(axis=1) != 1
    n_anomalous = int(anomalous.sum())
    if n_anomalous > MAX_ANOMALOUS_REPRESENTATIVE_FRACTION * n_reps:
        raise RuntimeError(f"{n_anomalous:,} of {n_reps:,} representatives of {reps_name} lack exactly one own row in "
                           f"{members_name}, more than {MAX_ANOMALOUS_REPRESENTATIVE_FRACTION:.1%}")
    rep_flags = np.flatnonzero(own_rows[~anomalous].sum(axis=0)).tolist()
    del own_per_rep_flag, own_rows
    if len(rep_flags) != 1:
        raise RuntimeError(f"representatives' own rows carry cluFlag {rep_flags}, not one flag")
    counts = per_rep_flag.reshape(n_reps, nf)[~anomalous]
    census = {int(f): int(c) for f, c in enumerate(counts.sum(axis=0)) if c}
    if len(census) > 6:
        raise RuntimeError(f"too many cluFlag values in file-2 clusters to test: {census}")
    misses = {s: int(np.count_nonzero(counts[:, list(s)].sum(axis=1) != n_mem[~anomalous]))
              for r in range(1, len(census) + 1) for s in itertools.combinations(census, r)}
    fewest = min(misses.values())
    matches = [set(s) for s, m in misses.items() if m == fewest]
    # nMem counts the rows of one set of flags: the members (the representative's own row included or not). Where it
    # disagrees with file 5 (v6: 7.2% of clusters, the release's own inconsistency), members get the distinct kind
    # `cluster_average_unreconciled`, which an index can drop; a representative's own value stays exact
    if len(matches) != 1 or 2 * fewest >= counts.shape[0]:
        raise RuntimeError(f"{len(matches)} sets of cluFlag values reproduce nMem of all but {fewest:,} of "
                           f"{counts.shape[0]:,} clusters in {reps_name}, not one set for most (rows per flag in its "
                           f"clusters: {census}); the flag coding is not what this step reads")
    member_flags = sorted(matches[0])
    listed_minus_nmem = counts[:, member_flags].sum(axis=1) - n_mem[~anomalous]
    nmem_differs = np.zeros(n_reps, dtype=bool)
    nmem_differs[~anomalous] = listed_minus_nmem != 0
    del per_rep_flag, counts

    r_u = np.minimum(np.searchsorted(rep_acc, uacc), n_reps - 1)
    anomalous_rep_u = (rep_acc[r_u] == uacc) & anomalous[r_u]  # the accession is itself a doubtful representative
    in_anomalous = ((u_rep >= 0) & anomalous[np.maximum(u_rep, 0)]) | anomalous_rep_u
    in_cluster = (u_rep >= 0) & ~ambiguous & ~in_anomalous
    exact = u_own & in_cluster
    member = ~u_own & in_cluster & np.isin(u_flag, member_flags)
    unreconciled = member & nmem_differs[np.maximum(u_rep, 0)]
    return {
        "kind": np.where(exact, 1, np.where(unreconciled, 3, np.where(member, 2, 0))).astype(np.uint8),
        "plddt": np.where(exact, rep_plddt[u_rep], avg_plddt[u_rep]).astype(np.float32),
        "unlisted": u_rows == 0,
        "ambiguous": ambiguous,
        "in_anomalous_cluster": in_anomalous & ~ambiguous,
        "cluster_flags": {"representative": rep_flags[0], "member": member_flags,
                          "nmem_counts_representative": rep_flags[0] in matches[0],
                          "nmem_mismatched_clusters": fewest,
                          "nmem_mismatched_clusters_listing_more": int((listed_minus_nmem > 0).sum()),
                          "members_file_extra_rows": n_extra_rows,
                          "representatives_without_one_own_row": n_anomalous,
                          "rows_per_flag": {int(f): int(c) for f, c in enumerate(rows_per_flag) if c},
                          "afdb50_rows_per_flag": {int(f): int(c) for f, c in enumerate(afdb50_rows_per_flag) if c}},
    }


def _afdb50_entry_counts(join: dict[str, Any], inv: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Per AFDB50 entry (`inv` maps entries to the join's accessions): the confidence kinds and the manifest's counts."""
    kind = join["kind"][inv]
    n_by_kind = {name: int((kind == k).sum()) for k, name in CONFIDENCE_KINDS.items()}
    return kind, {
        "n": int(inv.size), **n_by_kind, "none": int(inv.size - sum(n_by_kind.values())),
        "not_in_members_file": int(join["unlisted"][inv].sum()),
        "accession_listed_several_times": int(join["ambiguous"][inv].sum()),
        "in_cluster_without_one_representative_row": int(join["in_anomalous_cluster"][inv].sum()),
    }


def cmd_build_afdb50_confidence_table(args: argparse.Namespace) -> None:
    """Map each AFDB50 chain's `seq_sha256` to a confidence `(kind, pLDDT)` from the AFDB structural-cluster resource.

    `exact`: the entry is a representative of a cluster in file 2 (which lists no singletons), with its own
    `repPlddt`; `cluster_average`: a member of such a cluster, with the cluster's `avgPlddt`; other entries are absent.
    Which `cluFlag` values mark members is read from the data, not assumed: representatives' own rows must share one
    flag, and exactly one set of flags must reproduce file 2's `nMem` best and for most clusters; members are the other
    rows carrying those flags (v6: flag 1 for both; flag 2 marks UniProt entries of the AFDB50 sequence clusters).
    Members of clusters whose listed members differ from `nMem` get the kind `cluster_average_unreconciled`. An
    AFDB50 accession file 5 lists several times (several AFDB entries, e.g. fragments, under one accession) cannot be
    joined to its sequences and gets no confidence, and so does every entry of a cluster whose representative file 5
    lists under it not exactly once (`_afdb50_cluster_confidence` holds every check). Entries sharing a sequence give
    one row: the first kind in `CONFIDENCE_KINDS` order, and within a kind the minimum.

    The slices' amino-acid and header DBs come in one at a time and file 5 is streamed; peak memory is
    `AFDB50_CONFIDENCE_BYTES_PER_ENTRY` per AFDB50 entry plus 1.5 GiB (about 14 GiB for 67M entries), checked once
    the entries are counted. Writes `<output-rel>/afdb50_confidence.bin` (rows sorted by digest) and its sealed
    manifest; refuses to overwrite a built table.
    """
    hub, scratch = _hub(), args.scratch_dir
    table_name, manifest_name = "afdb50_confidence.bin", "afdb50_confidence_manifest.json"
    if hub.exists(f"{args.output_rel}/{manifest_name}"):
        raise RuntimeError(f"{args.output_rel}/{manifest_name} exists; the table is already built")
    prefixes = [_slice_db_prefix_name(args.foldseek_tag_prefix, Path(rel).name) for rel in args.foldseek_slices]
    if len(set(prefixes)) != len(prefixes):
        raise RuntimeError("--foldseek-slices lists a slice twice")
    acc_parts, sha_parts, n_no_header = [], [], 0
    for i, (rel, prefix_name) in enumerate(zip(args.foldseek_slices, prefixes)):
        acc, sha, n_nh = _afdb50_slice_entries(hub, rel, prefix_name, scratch / f"slice{i:04d}")
        acc_parts.append(acc)
        sha_parts.append(sha)
        n_no_header += n_nh
        log(f"{rel}: {acc.size:,} entries")
    acc, sha = np.concatenate(acc_parts), np.concatenate(sha_parts)
    del acc_parts, sha_parts
    n = acc.size
    if n == 0:
        raise RuntimeError("0 AFDB50 entries in --foldseek-slices")
    _require_budget(f"AFDB50 ({n:,} entries)", AFDB50_CONFIDENCE_BYTES_PER_ENTRY * n + 1.5 * 2**30, args.mem_gib)
    uacc, inv = np.unique(acc, return_inverse=True)
    del acc

    with _hub_gzip(hub, args.reps_tsv) as reps_fh, _hub_gzip(hub, args.members_tsv) as members_fh:
        join = _afdb50_cluster_confidence(uacc, reps_fh, members_fh, reps_name=args.reps_tsv,
                                          members_name=args.members_tsv)
    kind, entries = _afdb50_entry_counts(join, inv)
    plddt = join["plddt"][inv]
    cluster_flags = join["cluster_flags"]
    del uacc, inv, join
    valued = np.flatnonzero(kind)
    cols = sha.view(">u8")  # four big-endian words per digest: their order is the digest's byte order
    order = valued[np.lexsort((plddt[valued], kind[valued], *(cols[valued, j] for j in (3, 2, 1, 0))))]
    sorted_cols = cols[order]
    first = np.ones(order.size, dtype=bool)
    first[1:] = np.any(sorted_cols[1:] != sorted_cols[:-1], axis=1)
    rows = order[first]
    del sorted_cols, first, order
    table = np.zeros(rows.size, dtype=CONFIDENCE_TABLE_DTYPE)
    table["seq_sha256"], table["kind"], table["plddt"] = sha[rows], kind[rows], plddt[rows]

    _require_budget("the table", table.nbytes, args.scratch_gib)
    table_p, manifest_p = scratch / table_name, scratch / manifest_name
    table.tofile(table_p)
    write_json_with_sha256(manifest_p, {
        "schema": "afdb50_confidence_table",
        "table": {"file": table_name, "sha256": sha256_file(table_p), "bytes": table_p.stat().st_size,
                  "record": "seq_sha256 uint8[32], kind uint8, plddt float32 little-endian; 37 bytes, sorted by seq_sha256"},
        "key": "seq_sha256: SHA-256 of the chain's upper-cased amino-acid sequence, as structure shards store it",
        "kinds": {str(k): name for k, name in CONFIDENCE_KINDS.items()},
        "kind_meaning": {"exact": "the entry represents a non-singleton structural cluster; its own repPlddt",
                         "cluster_average": "the entry is a member of a non-singleton structural cluster; its avgPlddt",
                         "cluster_average_unreconciled": "as cluster_average, in a cluster whose members listed in "
                                                         "file 5 do not add up to its nMem in file 2"},
        "tie_break": "entries sharing one sequence give one row: the first kind in kind order, within it the minimum",
        "n_rows": int(rows.size),
        "rows_per_kind": {name: int((table["kind"] == k).sum()) for k, name in CONFIDENCE_KINDS.items()},
        "afdb50_entries": {**entries, "without_header": n_no_header},
        "coverage": 1 - entries["none"] / n,
        "cluster_flags": cluster_flags,
        "inputs": {"reps_tsv": args.reps_tsv, "members_tsv": args.members_tsv,
                   "foldseek_slices": len(args.foldseek_slices)},
        "built_utc": _now(),
    })
    for name in (table_name, f"{manifest_name}.sha256", manifest_name):  # the manifest last: it completes the table
        hub.stage(f"{args.output_rel}/{name}", scratch / name)
    log(f"AFDB50 confidence: {rows.size:,} rows for {n:,} entries; coverage {1 - entries['none'] / n:.4f}")


def cmd_check_afdb50_confidence_join(args: argparse.Namespace) -> None:
    """Run every check of the confidence table's cluster join on the real files 2 and 5 against AFDB50 accessions
    staged as raw `S16` records (one per entry), without the slices' sequence pass, and stage the entry counts and
    coverage the table would give as `<output-rel>/afdb50_confidence_join_check.json`. Writes no table."""
    hub, scratch = _hub(), args.scratch_dir
    acc_p = scratch / "afdb50_accessions.s16"
    hub.fetch(args.accessions_rel, acc_p)
    acc = np.fromfile(acc_p, dtype="S16")
    acc_p.unlink()
    n = acc.size
    if n == 0:
        raise RuntimeError(f"0 accessions in {args.accessions_rel}")
    _require_budget(f"AFDB50 ({n:,} accessions)", AFDB50_CONFIDENCE_BYTES_PER_ENTRY * n + 1.5 * 2**30, args.mem_gib)
    uacc, inv = np.unique(acc, return_inverse=True)
    del acc
    with _hub_gzip(hub, args.reps_tsv) as reps_fh, _hub_gzip(hub, args.members_tsv) as members_fh:
        join = _afdb50_cluster_confidence(uacc, reps_fh, members_fh, reps_name=args.reps_tsv,
                                          members_name=args.members_tsv)
    _, entries = _afdb50_entry_counts(join, inv)
    name = "afdb50_confidence_join_check.json"
    write_json_with_sha256(scratch / name, {
        "schema": "afdb50_confidence_join_check",
        "afdb50_entries": entries,
        "coverage": 1 - entries["none"] / n,
        "cluster_flags": join["cluster_flags"],
        "inputs": {"accessions": args.accessions_rel, "reps_tsv": args.reps_tsv, "members_tsv": args.members_tsv},
        "checked_utc": _now(),
    })
    for f in (f"{name}.sha256", name):
        hub.stage(f"{args.output_rel}/{f}", scratch / f)
    log(f"AFDB50 confidence join check: every check passed; coverage {1 - entries['none'] / n:.4f} of {n:,} entries")


# --------------------------------------------------------------------------- #
# Shield delta screens
# --------------------------------------------------------------------------- #


def _shards_by_tag(root: Path, kind: str, tags: list[str]) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for man in sorted((root / kind).glob("*/shard_manifest.json")):
        doc = json.loads(man.read_text(encoding="utf-8"))
        if _source_tag_allowed(str(doc.get("source_tag", "")), include_source_tags=tags):
            out.append((man.parent.name, doc))
    return out


def _predecessor_receipt_rels(root: Path, shield_dir: Path, tags: list[str]) -> list[tuple[str, str, str]]:
    lineage = load_shield_lineage(shield_dir)
    rels = []
    for kind in (SEQ_BASE_DIRNAME, STRUCT3D_BASE_DIRNAME):
        for shard_id, doc in _shards_by_tag(root, kind, tags):
            holdout = doc["decontamination_shields"]["holdout_sha256.bin"]["sha256"]
            if holdout == lineage.current_holdout_sha256:
                continue
            if holdout not in lineage.delta_ids_since:
                raise RuntimeError(f"{kind}/{shard_id} sealed against an unknown shield {holdout[:16]}")
            for d_id in lineage.delta_ids_since[holdout]:
                rels.append((kind, shard_id, f"{SHIELD_DELTA_RECEIPTS_DIRNAME}/{d_id}/{kind}/{shard_id}.json"))
    return rels


def cmd_enqueue_delta_screens(args: argparse.Namespace) -> None:
    root = args.megacorpus_root
    queue = Queue(root)
    n = 0
    for kind, shard_id, rel in _predecessor_receipt_rels(root, args.shield_dir, args.include_source_tags):
        if (root / rel).is_file():
            continue
        delta_id = rel.split("/")[1]
        n += queue.enqueue(
            f"delta_{delta_id}_{kind}_{shard_id}",
            {"kind": "shield_delta_screen", "shard_kind": kind, "shard_id": shard_id, "delta_id": delta_id,
             "receipt_rel": rel, "source_tag": "shield_delta_screen"},
            priority=args.priority,
        )
    log(f"enqueued {n} delta-screen tasks")


HEAVY_STEPS = ("slice-esmatlas-db", "build-afdb50-confidence-table", "check-afdb50-confidence-join", "chunk-fasta")


def cmd_enqueue_heavy_staging(args: argparse.Namespace) -> None:
    """Enqueue one hub-side staging step with its declared memory and scratch; its arguments are checked here."""
    step, *step_args = args.step_argv or [""]
    if step not in HEAVY_STEPS:
        raise ValueError(f"{step!r} is not a heavy staging step ({', '.join(HEAVY_STEPS)})")
    build_parser().parse_args([step, "--scratch-dir", ".", "--mem-gib", str(args.mem_gib),
                               "--scratch-gib", str(args.scratch_gib), *step_args])
    payload = {"kind": HEAVY_STAGING, "source_tag": step, "argv": [step, *step_args],
               "mem_gib": args.mem_gib, "scratch_gib": args.scratch_gib}
    new = Queue(args.megacorpus_root).enqueue(args.task_id, payload, priority=args.priority)
    log(f"{args.task_id}: {'enqueued' if new else 'already queued or done'}")


# --------------------------------------------------------------------------- #
# Progress log
# --------------------------------------------------------------------------- #


def _progress_line(root: Path) -> str:
    q = {sub: sum(1 for _ in (root / "_work_queue" / sub).glob("*.json")) for sub in QUEUE_SUBDIRS}
    per: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for kind in SHARD_KINDS:
        trk = "A" if kind in (SEQ_BASE_DIRNAME, STRUCT3D_BASE_DIRNAME) else "B"
        for man in (root / kind).glob("*/shard_manifest.json"):
            doc = json.loads(man.read_text(encoding="utf-8"))
            tag = re.sub(r"(_m\d+of\d+|_\d{5})$", "", str(doc.get("source_tag", "?")))  # stripe/part suffixes
            rec = per[f"{trk}:{tag}"]
            rec[0] += 1
            rec[1] += int(doc.get("n_sequences", doc.get("n_chains", 0)))
            rec[2] += int(doc.get("total_tokens", doc.get("total_residues", 0)))
    run_kinds = Counter(
        json.loads(p.read_text(encoding="utf-8")).get("source_tag", "?") for p in (root / "_work_queue/running").glob("*.json")
    )
    receipts = sum(1 for _ in (root / SHIELD_DELTA_RECEIPTS_DIRNAME).rglob("*.json")) if (root / SHIELD_DELTA_RECEIPTS_DIRNAME).is_dir() else 0
    src = " ".join(f"{k}={v[0]}sh/{v[1]}it/{v[2] / 1e9:.3f}Gtok" for k, v in sorted(per.items()))
    return (f"{_now()} queue p={q['pending']} r={q['running']} d={q['done']} f={q['failed']} "
            f"running_by_source={dict(sorted(run_kinds.items()))} delta_receipts={receipts} | {src}")


def cmd_progress_log(args: argparse.Namespace) -> None:
    args.log.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            line = _progress_line(args.megacorpus_root)
        except Exception as exc:  # a shard installed mid-scan; report and retry next interval
            line = f"{_now()} progress scan error: {type(exc).__name__}: {exc}"
        with args.log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if args.once:
            return
        time.sleep(args.interval_sec)


# A queue task's shards are named `<kind prefix><task_id>[_zero|_open]_partNN_shardNNNN`; legacy shards are not.
SHARD_TASK_RE = re.compile(
    r"^(?:struct3d_open_comp_|struct3d_|seq_open_comp_|seq_)(?P<task>.+?)(?:_zero|_open)?_part\d+_shard\d+$"
)


def _task_family(task_id: str) -> str:
    """A queue task's source family: its id without the slice/part or chunk suffix."""
    return re.sub(r"_(s\d{3}_p\d+of\d+|c\d+|s\d+)$", "", task_id)


def cmd_final_shard_list(args: argparse.Namespace) -> None:
    """Write the shard `rel_path`s an index build may use: a queue task's shards only once the task is done, and only
    those its final run wrote (manifest written after the task's last claim, so a shard left by an interrupted earlier
    run is never mixed in); a shard named after no queue task only when its source tag matches `--legacy-source-tags`.
    Dot-prefixed directories (uploads in flight) are never listed. A JSON summary beside the list counts what was
    listed and what was left out, by shard kind, task family or legacy tag, and reason, and records each shard task
    family's coverage: its tasks by queue state and the done task ids (partitions are uniform, so done/total is the
    ingested fraction of the source)."""
    root, q = args.megacorpus_root, args.megacorpus_root / "_work_queue"
    state = {p.stem: sub for sub in QUEUE_SUBDIRS for p in (q / sub).glob("*.json")}
    listed: list[str] = []
    counts: Counter[str] = Counter()
    claim_unix: dict[str, float] = {}
    for kind in SHARD_KINDS:
        for d in sorted(p for p in (root / kind).iterdir() if p.is_dir() and not p.name.startswith(".")):
            m = SHARD_TASK_RE.match(d.name)
            task = m.group("task") if m and m.group("task") in state else None
            if task is None:
                tag = str(json.loads((d / "shard_manifest.json").read_text(encoding="utf-8")).get("source_tag", ""))
                ok = bool(args.legacy_source_tags) and _source_tag_allowed(tag, include_source_tags=args.legacy_source_tags)
                counts[f"{kind}|legacy:{tag}|{'listed' if ok else 'legacy_tag_not_allowed'}"] += 1
            else:
                family = _task_family(task)
                if state[task] != "done":
                    ok, why = False, f"task_{state[task]}"
                else:
                    if task not in claim_unix:
                        doc = json.loads((q / "done" / f"{task}.json").read_text(encoding="utf-8"))
                        claim_unix[task] = float(doc.get("claimed_unix") or datetime.fromisoformat(
                            str(doc["claimed_utc"]).replace("Z", "+00:00")).timestamp())
                    ok = (d / "shard_manifest.json").stat().st_mtime >= claim_unix[task]
                    why = "listed" if ok else "written_before_final_claim"
                counts[f"{kind}|{family}|{why}"] += 1
            if ok:
                listed.append(f"{kind}/{d.name}")
    if not listed:
        raise RuntimeError("No shard qualifies for the index")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(f"{r}\n" for r in listed), encoding="utf-8")
    coverage: dict[str, dict[str, Any]] = {}
    for task, st in sorted(state.items()):
        if task.startswith(("s3d_", "seq_")):
            fam = coverage.setdefault(_task_family(task), {"tasks_by_state": Counter(), "done_tasks": []})
            fam["tasks_by_state"][st] += 1
            if st == "done":
                fam["done_tasks"].append(task)
    summary = {"created_utc": _now(), "n_listed": len(listed), "legacy_source_tags": args.legacy_source_tags,
               "counts": {k: counts[k] for k in sorted(counts)},
               "task_coverage": {f: {**c, "tasks_by_state": dict(c["tasks_by_state"])} for f, c in coverage.items()}}
    write_json_with_sha256(args.output.with_suffix(".summary.json"), summary)
    log(f"{len(listed)} shards listed in {args.output.name}; {sum(v for k, v in counts.items() if not k.endswith('|listed'))} left out")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--megacorpus-root", type=Path, default=None, help="Required by every dev-box subcommand.")
    sub = p.add_subparsers(dest="cmd", required=True)
    heavy = argparse.ArgumentParser(add_help=False)  # given by the worker that runs a heavy step
    heavy.add_argument("--scratch-dir", type=Path, required=True)
    heavy.add_argument("--mem-gib", type=float, required=True)
    heavy.add_argument("--scratch-gib", type=float, required=True)

    def _csv(v: str) -> list[str]:
        return [t for t in v.split(",") if t]

    q = sub.add_parser("quarantine")
    q.add_argument("--reason", required=True)
    q.add_argument("--kind", action="append", choices=SHARD_KINDS, required=True)
    q.add_argument("--tag-regex", required=True)
    q.add_argument("--done-task-regex", default="")
    q.add_argument("--dry-run", action="store_true")
    q.set_defaults(func=cmd_quarantine)

    r = sub.add_parser("retire-legacy-queue")
    r.add_argument("--reason", default="legacy_work_queue")
    r.add_argument("--include-running", action="store_true", help="Only when no legacy worker is alive.")
    r.set_defaults(func=cmd_retire_legacy_queue)

    fl = sub.add_parser("final-shard-list", help="Shards of completed tasks (and allowed legacy shards) for an index.")
    fl.add_argument("--output", type=Path, required=True, help="Shard list to write (a .summary.json goes beside it).")
    fl.add_argument("--legacy-source-tags", type=_csv, default=[],
                    help="Source tags (exact, or `prefix*`) of shards named after no queue task to include.")
    fl.set_defaults(func=cmd_final_shard_list)

    rq = sub.add_parser("requeue-failed", help="Return failed tasks to pending once their root cause is fixed.")
    rq.add_argument("--task-regex", required=True)
    rq.add_argument("--reason", required=True, help="Root cause fixed (recorded in _work_queue/requeued_failures.jsonl).")
    rq.set_defaults(func=cmd_requeue_failed)

    c = sub.add_parser("chunk-fasta", parents=[heavy])
    c.add_argument("--source-tag", required=True)
    c.add_argument("--source", required=True, help="Hub path of the FASTA(.gz) file, MMseqs2 DB prefix or A3M tar.")
    c.add_argument("--source-format", choices=("fasta", "mmseqs_db", "a3m_tar"), default="fasta")
    c.add_argument("--source-cluster-kind", default=None, help="Name of the source's own cluster id (members only).")
    c.add_argument("--membership-db", default=None, help="mmseqs_db: hub path of the cluster/alignment DB prefix.")
    c.add_argument("--a3m-member-suffix", default="_a3m.ffdata")
    c.add_argument("--records-per-chunk", type=int, default=1_200_000)
    c.set_defaults(func=cmd_chunk_fasta)

    c = sub.add_parser("enqueue-seq-chunks")
    c.add_argument("--source-tag", required=True)
    c.add_argument("--tracks", type=_csv, default=[TRACK_A, TRACK_B])
    c.add_argument("--priority", type=int, required=True)
    c.add_argument("--split-fasta-fragments", action="store_true")
    c.add_argument("--source-records", choices=("cluster_representatives", "cluster_members"), default=None)
    c.add_argument("--source-cluster-kind", default=None, help="Name of the source's own cluster id (members only).")
    c.set_defaults(func=cmd_enqueue_seq_chunks)

    s = sub.add_parser("slice-esmatlas-db", parents=[heavy])
    s.add_argument("--db-prefix", required=True, help="Hub path of the Foldseek DB prefix.")
    s.add_argument("--tag-prefix", required=True)
    s.add_argument("--n-slices", type=int, required=True)
    s.add_argument("--min-len", type=int, default=50)
    s.add_argument("--max-len", type=int, default=1024)
    s.add_argument("--quality-parquet", required=True, help="Hub path of the ESM Atlas metadata parquet (id, ptm, plddt).")
    s.add_argument("--min-plddt", type=float, default=70.0)
    s.add_argument("--min-ptm", type=float, default=0.70)
    s.set_defaults(func=cmd_slice_esmatlas_db)

    t = sub.add_parser("build-afdb50-confidence-table", parents=[heavy])
    t.add_argument("--reps-tsv", required=True, help="Hub path of AFDB-cluster v6 file 2 (repId ... repPlddt avgPlddt).")
    t.add_argument("--members-tsv", required=True, help="Hub path of v6 file 5 (repId entryId cluFlag taxId).")
    t.add_argument("--foldseek-tag-prefix", required=True)
    t.add_argument("--foldseek-slices", type=_csv, required=True, help="Hub paths of the slice tars or directories.")
    t.add_argument("--output-rel", required=True, help="Hub directory for the table and its manifest.")
    t.set_defaults(func=cmd_build_afdb50_confidence_table)

    k = sub.add_parser("check-afdb50-confidence-join", parents=[heavy])
    k.add_argument("--accessions-rel", required=True, help="Hub path of the AFDB50 accessions, raw S16 records.")
    k.add_argument("--reps-tsv", required=True, help="Hub path of AFDB-cluster v6 file 2.")
    k.add_argument("--members-tsv", required=True, help="Hub path of v6 file 5.")
    k.add_argument("--output-rel", required=True, help="Hub directory for the check report.")
    k.set_defaults(func=cmd_check_afdb50_confidence_join)

    e = sub.add_parser("enqueue-foldseek-slices")
    e.add_argument("--tag-prefix", required=True)
    e.add_argument("--source-tag", required=True)
    e.add_argument("--quality", choices=("experimental_structure", "afdb_cluster_rep_plddt", "per_entry_quality_tsv"), required=True)
    e.add_argument("--quality-rel", default=None)
    e.add_argument("--min-plddt", type=float, default=75.0)
    e.add_argument("--min-ptm", type=float, default=0.0)
    e.add_argument("--tracks", type=_csv, default=[TRACK_A, TRACK_B])
    e.add_argument("--parts", type=int, default=1, help="Split each slice into this many entry-striped tasks.")
    e.add_argument("--priority", type=int, required=True)
    e.add_argument("--rank-priority", action="store_true",
                   help="Give the n-th task (slice-major) priority + n, so a family ranked the same way interleaves.")
    e.add_argument("--task-id-suffix", default="",
                   help="Appended to task ids, so a source re-ingested under a new quality source gets new tasks.")
    e.set_defaults(func=cmd_enqueue_foldseek_slices)

    d = sub.add_parser("enqueue-delta-screens")
    d.add_argument("--shield-dir", type=Path, required=True)
    d.add_argument("--include-source-tags", type=_csv, required=True)
    d.add_argument("--priority", type=int, required=True)
    d.set_defaults(func=cmd_enqueue_delta_screens)

    h = sub.add_parser("enqueue-heavy-staging", help="Enqueue a heavy staging step for GPU-pod sidecar workers.")
    h.add_argument("--task-id", required=True)
    h.add_argument("--priority", type=int, required=True)
    h.add_argument("--mem-gib", type=float, required=True, help="Address space the step needs.")
    h.add_argument("--scratch-gib", type=float, required=True, help="Scratch the step needs.")
    h.add_argument("step_argv", nargs=argparse.REMAINDER, help="The step and its arguments.")
    h.set_defaults(func=cmd_enqueue_heavy_staging)

    pl = sub.add_parser("progress-log")
    pl.add_argument("--log", type=Path, required=True)
    pl.add_argument("--interval-sec", type=float, default=600.0)
    pl.add_argument("--once", action="store_true")
    pl.set_defaults(func=cmd_progress_log)
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd not in HEAVY_STEPS:
        if args.megacorpus_root is None:
            raise SystemExit(f"{args.cmd} needs --megacorpus-root")
        args.megacorpus_root = args.megacorpus_root.resolve()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
