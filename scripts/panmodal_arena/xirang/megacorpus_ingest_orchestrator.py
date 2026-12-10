#!/usr/bin/env python3
"""Stage sources and manage the leased work queue of the Xirang MegaCorpus ingestion (runs on the dev box).

Every step is an explicit one-shot subcommand over `--megacorpus-root` (the shared-storage root the hub serves), so
nothing long-lived holds file descriptors and every step is resumable. No subcommand ever deletes a raw source, a
shard or an index: superseded shards and task files are moved into `_quarantine/<reason>/` with a JSONL ledger.

  quarantine            move shards whose source_tag matches a regex (and matching done-task markers) aside
  retire-legacy-queue   move pending/failed (and, with no live workers, running) legacy task files aside
  chunk-fasta           resumable FASTA / MMseqs2-DB / A3M-tar -> `<tag>_chunkNNNN.fa.gz` chunks + tasks; cluster
                        members carry their source cluster id as an `SC=<int>` header token
  enqueue-seq-chunks    (re-)enqueue tasks for existing chunks
  slice-esmatlas-db     contiguous-range ESM Atlas Foldseek slicer (8 open files) + per-slice quality TSVs
  enqueue-foldseek-slices  enqueue struct3d tasks for slice tars or slice directories
  enqueue-delta-screens enqueue delta screens for Track A shards sealed against a predecessor shield
  progress-log          append one compact progress line every `--interval-sec` (run as one background process)

Task ids keep the legacy `seq_<tag>_<trk4>_cNNNN` / `s3d_<prefix>_sNNN` forms so completed tasks are recognised.
Lower `priority` runs first (hub `pop_task` order).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
import gzip
import json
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
    NO_SOURCE_CLUSTER,
    SHIELD_DELTA_RECEIPTS_DIRNAME,
    SOURCE_CLUSTER_HEADER_PREFIX,
    _iter_mmseqs_seq_flat_db,
    _parse_a3m_entry,
    iter_a3m_ffdata_stream_entries,
)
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
    runtime_fields = ("ack", "claimed_by", "claimed_utc", "completed_utc", "lease_token", "lease_expires_unix", "n_claims")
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


def _load_mmseqs_cluster_of(
    membership_db: Path, n_member_keys: int, *, group_bytes: int = 256 << 20
) -> tuple[np.ndarray, dict[str, int]]:
    """Member key -> cluster key (`uint32`, `NO_SOURCE_CLUSTER` where unlisted) from an MMseqs2 cluster or alignment
    DB, whose entry for each cluster (keyed by its representative) starts every line with one member key.

    Read in data order, one group of whole entries at a time, with vectorized parsing; a member listed by several
    clusters keeps the first, and the count of such members is returned with the other statistics.
    """
    idx = _load_index_columns(Path(f"{membership_db}.index"))
    idx = idx[np.argsort(idx[:, 1], kind="stable")]
    if int(idx[:, 0].max()) >= NO_SOURCE_CLUSTER:
        raise RuntimeError(f"{membership_db}: cluster keys do not fit uint32")
    cluster_of = np.full(n_member_keys, NO_SOURCE_CLUSTER, dtype=np.uint32)
    n_lines = n_multi = 0
    with Path(membership_db).open("rb") as fh:
        g0 = 0
        while g0 < idx.shape[0]:
            start = int(idx[g0, 1])
            g1 = max(g0 + 1, int(np.searchsorted(idx[:, 1], start + group_bytes, side="left")))
            end = int(idx[g1 - 1, 1] + idx[g1 - 1, 2])
            fh.seek(start)
            a = np.frombuffer(fh.read(end - start), dtype=np.uint8)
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
            if not bool(np.all((pos < a.size) & ((term == 9) | (term == 10)))):
                raise RuntimeError(f"{membership_db}: a line near byte {start} does not start with '<key>\\t|\\n'")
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
    log(f"{membership_db.name}: {stats}")
    return cluster_of, stats


def _mmseqs_n_keys(db: Path) -> int:
    """1 + the largest key of a key-sorted MMseqs2 DB index (read from its last line)."""
    idx_p = Path(f"{db}.index")
    with idx_p.open("rb") as fh:
        fh.seek(max(0, idx_p.stat().st_size - 4096))
        last = fh.read().rstrip(b"\n").rsplit(b"\n", 1)[-1]
    return int(last.split(b"\t")[0]) + 1


def _check_source_clustering(args: argparse.Namespace) -> None:
    if (args.source_records == "cluster_members") != bool(args.source_cluster_kind):
        raise ValueError("--source-cluster-kind is given exactly with --source-records cluster_members")


def _iter_source_fasta_lines(
    args: argparse.Namespace, n_skip: int, cluster_of: np.ndarray | None = None
) -> Iterator[bytes]:
    src = Path(args.source)
    if args.source_format == "fasta":
        opener = gzip.open if src.name.endswith(".gz") else open
        with opener(src, "rb") as fh:
            yield from _skip_fasta_records(fh, n_skip)
        return
    records: Iterable[tuple[Any, ...]]
    if args.source_format == "mmseqs_db":
        records = _iter_mmseqs_seq_flat_db(src, source_tag=args.source_tag, cluster_of=cluster_of)
    else:  # a3m_tar: stream the `_a3m.ffdata` member of a (gzipped) tar without extracting it
        tf = tarfile.open(src, "r|*")
        member_stream = None
        for m in tf:
            if m.name.endswith(args.a3m_member_suffix):
                member_stream = tf.extractfile(m)
                break
        if member_stream is None:
            raise RuntimeError(f"No member ending with {args.a3m_member_suffix!r} in {src}")
        entries = iter_a3m_ffdata_stream_entries(member_stream)
        if args.source_cluster_kind:  # one A3M entry is one source cluster: its ordinal in the ffdata is the id
            records = ((*rec, k) for k, entry in enumerate(entries) for rec in _parse_a3m_entry(entry))
        else:
            records = (rec for entry in entries for rec in _parse_a3m_entry(entry))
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
    _check_source_clustering(args)
    if args.source_cluster_kind and args.source_format == "fasta":
        raise ValueError("A plain FASTA source carries no cluster ids; --source-cluster-kind needs mmseqs_db or a3m_tar")
    if (args.source_format == "mmseqs_db") and bool(args.membership_db) != bool(args.source_cluster_kind):
        raise ValueError("An mmseqs_db source takes --membership-db exactly with --source-cluster-kind")
    stage = args.megacorpus_root / "_staging/seq_sources"
    queue = Queue(args.megacorpus_root)
    tag = args.source_tag
    done = stage / f".chunked_{tag}.done"
    if done.is_file():
        log(f"{tag}: already chunked ({done.read_text(encoding='utf-8').strip()})")
        return
    existing = sorted(stage.glob(f"{tag}_chunk[0-9][0-9][0-9][0-9].fa.gz"))
    idxs = [int(p.name[len(tag) + 6 : -6]) for p in existing]
    if idxs != list(range(len(idxs))):
        raise RuntimeError(f"{tag}: existing chunk indices are not contiguous from 0 ({len(idxs)} files)")
    if existing:  # resuming skips len(existing) * records_per_chunk source records, so the chunk size must match
        with gzip.open(existing[-1], "rb") as fh:
            headers = [line for line in fh if line.startswith(b">")]
        n_last = len(headers)
        if (f" {SOURCE_CLUSTER_HEADER_PREFIX}".encode() in headers[0]) != bool(args.source_cluster_kind):
            raise RuntimeError(f"{tag}: {existing[-1].name} disagrees with --source-cluster-kind; refusing to resume")
        if n_last != args.records_per_chunk:
            raise RuntimeError(
                f"{tag}: {existing[-1].name} holds {n_last:,} records, not --records-per-chunk "
                f"{args.records_per_chunk:,}; refusing to resume"
            )
    for idx, p in enumerate(existing):
        _enqueue_chunk(args, queue, p, idx)
    n_skip = len(existing) * int(args.records_per_chunk)
    log(f"{tag}: resuming after {len(existing)} complete chunks ({n_skip:,} records)")
    cluster_of, membership = None, None
    if args.membership_db:
        cluster_of, membership = _load_mmseqs_cluster_of(args.membership_db, _mmseqs_n_keys(args.source))
        if membership["n_sequence_keys_without_cluster"]:
            raise RuntimeError(f"{tag}: {membership['n_sequence_keys_without_cluster']:,} sequence keys have no cluster")
    idx, count, n_total = len(existing), 0, n_skip
    tmp = stage / f".{tag}_chunk{idx:04d}.fa.gz.tmp"
    out = gzip.open(tmp, "wb", compresslevel=1)
    for line in _iter_source_fasta_lines(args, n_skip, cluster_of):
        if line.startswith(b">"):
            if count >= args.records_per_chunk:
                out.close()
                fin = stage / f"{tag}_chunk{idx:04d}.fa.gz"
                os.replace(tmp, fin)
                _enqueue_chunk(args, queue, fin, idx)
                idx, count = idx + 1, 0
                tmp = stage / f".{tag}_chunk{idx:04d}.fa.gz.tmp"
                out = gzip.open(tmp, "wb", compresslevel=1)
            count += 1
            n_total += 1
        out.write(line)
    out.close()
    if count == 0 and n_total == 0:
        raise RuntimeError(f"{tag}: source {args.source} produced 0 records")
    if count > 0:
        fin = stage / f"{tag}_chunk{idx:04d}.fa.gz"
        os.replace(tmp, fin)
        _enqueue_chunk(args, queue, fin, idx)
        idx += 1
    else:
        tmp.unlink()
    receipt = {"n_records": n_total, "n_chunks": idx, "finished_utc": _now()}
    if args.source_cluster_kind:
        receipt["source_cluster_kind"] = args.source_cluster_kind
    if membership is not None:
        receipt["membership"] = membership
    done.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    log(f"{tag}: chunked {n_total:,} records into {idx} chunks")


def cmd_enqueue_seq_chunks(args: argparse.Namespace) -> None:
    _check_source_clustering(args)
    stage = args.megacorpus_root / "_staging/seq_sources"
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


def _iter_index(path: Path) -> Iterator[tuple[int, int, int]]:
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            k, off, ln_b = ln.split("\t")
            yield int(k), int(off), int(ln_b)


def _load_index_columns(path: Path, block: int = 64 << 20) -> np.ndarray:
    """Parse an MMseqs2 `.index` (key, offset, length) into an int64[N, 3] array in bounded memory."""
    parts, carry = [], b""
    with path.open("rb") as fh:
        while blk := fh.read(block):
            blk = carry + blk
            cut = blk.rfind(b"\n") + 1
            carry = blk[cut:]
            parts.append(np.array(blk[:cut].split(), dtype=np.int64).reshape(-1, 3))
    if carry.strip():
        parts.append(np.array(carry.split(), dtype=np.int64).reshape(-1, 3))
    return np.concatenate(parts)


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


def cmd_slice_esmatlas_db(args: argparse.Namespace) -> None:
    """Slice the ESM Atlas high-quality Foldseek DB into contiguous key ranges, keeping only entries whose own
    metadata row passes `pLDDT >= --min-plddt` and `pTM >= --min-ptm`, and write each slice's quality TSV."""
    db = args.db_prefix
    out_root = args.megacorpus_root / "_staging/pod_slices"
    done = out_root / f"{args.tag_prefix}_{args.n_slices}slices.done"
    if done.is_file():
        raise RuntimeError(f"{done} exists; slices already written")
    seq_idx = _load_index_columns(Path(f"{db}.index"))
    h_idx = _load_index_columns(Path(f"{db}_h.index"))
    if not (np.array_equal(seq_idx[:, 0], h_idx[:, 0]) and np.all(np.diff(h_idx[:, 0]) > 0)):
        raise RuntimeError(f"{db}.index and {db}_h.index keys differ or are unsorted")
    if not np.all(np.diff(h_idx[:, 1]) > 0):
        raise RuntimeError(f"{db}_h data is not stored in key order")
    nums = []
    carry = b""
    with Path(f"{db}_h").open("rb") as fh:
        while blk := fh.read(64 << 20):
            blk = carry + blk
            cut = blk.rfind(b"\n") + 1  # headers end in "\n\0": never split one across two blocks
            carry = blk[cut:]
            nums.extend(int(m) for m in re.findall(rb"MGYP(\d{12})", blk[:cut]))
    nums.extend(int(m) for m in re.findall(rb"MGYP(\d{12})", carry))
    ids = np.asarray(nums, dtype=np.int64)
    del nums
    if ids.size != h_idx.shape[0]:
        raise RuntimeError(f"Parsed {ids.size:,} MGYP ids from {db}_h for {h_idx.shape[0]:,} index entries")
    want = np.unique(ids)
    plddt_u, ptm_u = _load_esmatlas_quality(args.quality_parquet, want)
    pos = np.searchsorted(want, ids)
    plddt, ptm = plddt_u[pos], ptm_u[pos]
    seq_len = seq_idx[:, 2] - 2  # stored residues + "\n\0"
    keep = (seq_len >= args.min_len) & (seq_len <= args.max_len) & (plddt >= args.min_plddt) & (ptm >= args.min_ptm)
    keys = h_idx[keep, 0]
    n = int(keys.size)
    log(f"{args.tag_prefix}: {h_idx.shape[0]:,} entries; {int(np.isnan(plddt).sum()):,} without metadata; "
        f"{n:,} pass length + pLDDT>={args.min_plddt} + pTM>={args.min_ptm} -> {args.n_slices} slices")
    if n == 0:
        raise RuntimeError(f"0 eligible entries in {db}")
    sel_ids, sel_plddt, sel_ptm = ids[keep], plddt[keep], ptm[keep]
    del seq_idx, h_idx, ids, plddt, ptm, pos
    bounds = [n * i // args.n_slices for i in range(args.n_slices + 1)]

    idx_iters = {s: _iter_index(Path(f"{db}{s}.index")) for s in FOLDSEEK_SUFFIXES}
    cur = {s: next(it, None) for s, it in idx_iters.items()}
    data = {s: Path(f"{db}{s}").open("rb") for s in FOLDSEEK_SUFFIXES}
    try:
        for s_i in range(args.n_slices):
            sdir = out_root / f"{args.tag_prefix}_s{s_i:03d}"
            shutil.rmtree(sdir, ignore_errors=True)
            sdir.mkdir(parents=True)
            pn = sdir / f"{args.tag_prefix}_s{s_i:03d}"
            outs = {s: (Path(f"{pn}{s}").open("wb"), Path(f"{pn}{s}.index").open("w"), [0]) for s in FOLDSEEK_SUFFIXES}
            for s in FOLDSEEK_SUFFIXES:
                shutil.copyfile(f"{db}{s}.dbtype", f"{pn}{s}.dbtype")
            with (sdir / "entry_quality.tsv").open("w", encoding="utf-8") as q_fh:
                for j in range(bounds[s_i], bounds[s_i + 1]):
                    k = int(keys[j])
                    for s in FOLDSEEK_SUFFIXES:
                        while cur[s] is not None and cur[s][0] < k:
                            cur[s] = next(idx_iters[s], None)
                        if cur[s] is None or cur[s][0] != k:
                            raise RuntimeError(f"Key {k} missing from {db}{s}.index")
                        _, off, ln = cur[s]
                        data[s].seek(off)
                        d_fh, i_fh, o = outs[s]
                        d_fh.write(data[s].read(ln))
                        i_fh.write(f"{k}\t{o[0]}\t{ln}\n")
                        o[0] += ln
                    q_fh.write(f"MGYP{int(sel_ids[j]):012d}\t{sel_plddt[j]:.3f}\t{sel_ptm[j]:.4f}\n")
            for d_fh, i_fh, _ in outs.values():
                d_fh.close()
                i_fh.close()
            log(f"{args.tag_prefix}: slice {s_i:03d} written ({bounds[s_i + 1] - bounds[s_i]:,} entries)")
    finally:
        for fh in data.values():
            fh.close()
    done.write_text(json.dumps({"n_entries": n, "n_slices": args.n_slices, "finished_utc": _now()}) + "\n")


def cmd_enqueue_foldseek_slices(args: argparse.Namespace) -> None:
    root, queue = args.megacorpus_root, Queue(args.megacorpus_root)
    stage = root / "_staging/pod_slices"
    slices = sorted(stage.glob(f"{args.tag_prefix}_slice_[0-9][0-9][0-9].tar")) or sorted(
        p for p in stage.glob(f"{args.tag_prefix}_s[0-9][0-9][0-9]") if p.is_dir()
    )
    if not slices:
        raise RuntimeError(f"No slices for {args.tag_prefix} in {stage}")
    for p in slices:
        i = int(re.search(r"(\d{3})(?:\.tar)?$", p.name).group(1))
        payload: dict[str, Any] = {
            "kind": "struct3d_foldseek_flat",
            "source_tag": args.source_tag,
            "db_prefix_name": f"{args.tag_prefix}_s{i:03d}",
            "quality": args.quality,
            "min_plddt": args.min_plddt,
            "min_ptm": args.min_ptm,
            "tracks": args.tracks,
        }
        if p.is_dir():
            payload["slice_dir_rel"] = str(p.relative_to(root))
            payload["slice_files"] = sorted(f.name for f in p.iterdir() if f.is_file() and f.name != "entry_quality.tsv")
        else:
            payload["slice_rel"] = str(p.relative_to(root))
        if args.quality == "per_entry_quality_tsv":
            payload["quality_rel"] = str((p / "entry_quality.tsv").relative_to(root))
        elif args.quality == "afdb_cluster_rep_plddt":
            payload["quality_rel"] = args.quality_rel
        if args.parts == 1:
            queue.enqueue(f"s3d_{args.tag_prefix}_s{i:03d}", payload, priority=args.priority)
            continue
        for k in range(args.parts):  # entry stripes of one slice, so a slice spreads over several workers
            part = {**payload, "partition_idx": k, "num_partitions": args.parts}
            queue.enqueue(f"s3d_{args.tag_prefix}_s{i:03d}_p{k}of{args.parts}", part, priority=args.priority)
    log(f"{args.tag_prefix}: {len(slices)} slices x {args.parts} parts offered to the queue")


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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--megacorpus-root", type=Path, required=True)
    sub = p.add_subparsers(dest="cmd", required=True)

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

    rq = sub.add_parser("requeue-failed", help="Return failed tasks to pending once their root cause is fixed.")
    rq.add_argument("--task-regex", required=True)
    rq.add_argument("--reason", required=True, help="Root cause fixed (recorded in _work_queue/requeued_failures.jsonl).")
    rq.set_defaults(func=cmd_requeue_failed)

    for name, func in (("chunk-fasta", cmd_chunk_fasta), ("enqueue-seq-chunks", cmd_enqueue_seq_chunks)):
        c = sub.add_parser(name)
        c.add_argument("--source-tag", required=True)
        c.add_argument("--tracks", type=_csv, default=[TRACK_A, TRACK_B])
        c.add_argument("--priority", type=int, required=True)
        c.add_argument("--split-fasta-fragments", action="store_true")
        c.add_argument("--source-records", choices=("cluster_representatives", "cluster_members"), default=None)
        c.add_argument("--source-cluster-kind", default=None, help="Name of the source's own cluster id (members only).")
        if name == "chunk-fasta":
            c.add_argument("--source", type=Path, required=True)
            c.add_argument("--source-format", choices=("fasta", "mmseqs_db", "a3m_tar"), default="fasta")
            c.add_argument("--membership-db", type=Path, default=None, help="mmseqs_db: cluster/alignment DB prefix.")
            c.add_argument("--a3m-member-suffix", default="_a3m.ffdata")
            c.add_argument("--records-per-chunk", type=int, default=1_200_000)
        c.set_defaults(func=func)

    s = sub.add_parser("slice-esmatlas-db")
    s.add_argument("--db-prefix", type=Path, required=True)
    s.add_argument("--tag-prefix", required=True)
    s.add_argument("--n-slices", type=int, required=True)
    s.add_argument("--min-len", type=int, default=50)
    s.add_argument("--max-len", type=int, default=1024)
    s.add_argument("--quality-parquet", type=Path, required=True, help="ESM Atlas metadata parquet (id, ptm, plddt).")
    s.add_argument("--min-plddt", type=float, default=70.0)
    s.add_argument("--min-ptm", type=float, default=0.70)
    s.set_defaults(func=cmd_slice_esmatlas_db)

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
    e.set_defaults(func=cmd_enqueue_foldseek_slices)

    d = sub.add_parser("enqueue-delta-screens")
    d.add_argument("--shield-dir", type=Path, required=True)
    d.add_argument("--include-source-tags", type=_csv, required=True)
    d.add_argument("--priority", type=int, required=True)
    d.set_defaults(func=cmd_enqueue_delta_screens)

    pl = sub.add_parser("progress-log")
    pl.add_argument("--log", type=Path, required=True)
    pl.add_argument("--interval-sec", type=float, default=600.0)
    pl.add_argument("--once", action="store_true")
    pl.set_defaults(func=cmd_progress_log)
    return p


def main() -> int:
    args = build_parser().parse_args()
    args.megacorpus_root = args.megacorpus_root.resolve()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
