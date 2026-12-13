"""Zero-copy Stage-3 dual-track corpus indexer (Track A zero-leakage vs Track B open-comparable) and WSD plateau bifurcation."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import string
import tempfile
from typing import Any, TypeVar

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # pragma: no cover - lightweight CPU index nodes without PyTorch
    torch = None  # type: ignore[assignment]

    class _TorchDataset:  # type: ignore[no-redef]
        def __class_getitem__(cls, _item: Any) -> Any:
            return cls

from ..core.io import write_json_with_sha256
from ..supply_demand.corpus import sha256_file
from ..supply_demand.spec import assert_no_forbidden_infra_strings
from .megacorpus import (
    ATOM_ORDER,
    MEGACORPUS_SEQ_SHARD_SCHEMA,
    MEGACORPUS_STRUCT3D_SHARD_SCHEMA,
    SHARD_MANIFEST_FILENAME,
    SHARD_MANIFEST_SIDECAR_FILENAME,
    SequenceMegacorpusShard,
    Struct3DMegacorpusShard,
    decode_tokens_u8,
    pack_panmodal_items_ffd,
    seq_sha256_bytes32,
    shard_training_files,
    struct3d_structure_kind,
)
from .spec import PAD_AA_ID

TRACK_A_ID: str = "track_a_zero_leakage"
TRACK_B_ID: str = "track_b_open_comparable"

CORPUS_TRACK_ZERO_LEAKAGE: str = "zero_leakage"
CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT: str = "open_comparable_complement"
VALID_CORPUS_TRACKS: tuple[str, str] = (
    CORPUS_TRACK_ZERO_LEAKAGE,
    CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
)

ORIGIN_TRACK_A_BASE: str = "track_a_base"
ORIGIN_TRACK_B_COMPLEMENT: str = "track_b_homolog_complement"

STAGE3_TRACK_A_INDEX_SCHEMA: str = "panmodal_stage3_track_a_zero_leakage_index"
STAGE3_TRACK_B_INDEX_SCHEMA: str = "panmodal_stage3_track_b_open_comparable_index"
STAGE3_WSD_BIFURCATION_SCHEMA: str = "panmodal_stage3_wsd_bifurcation_plan"
STAGE3_FORK_CHECKPOINT_MANIFEST_SCHEMA: str = "panmodal_stage3_wsd_bifurcation_fork_manifest"

TRACK_A_DEFAULT_INDEX_FILENAME: str = "track_a_zero_leakage_index.json"
TRACK_B_DEFAULT_INDEX_FILENAME: str = "track_b_open_comparable_index.json"
WSD_BIFURCATION_DEFAULT_FILENAME: str = "stage3_wsd_bifurcation_plan.json"
WSD_FORK_CHECKPOINT_FILENAME: str = "ckpt_wsd_bifurcation_fork.pt"
WSD_FORK_MANIFEST_FILENAME: str = "ckpt_wsd_bifurcation_fork_manifest.json"

SEQ_BASE_DIRNAME: str = "seq_shards"
STRUCT3D_BASE_DIRNAME: str = "struct3d_shards"
SEQ_COMPLEMENT_DIRNAME: str = "seq_open_complement_shards"
STRUCT3D_COMPLEMENT_DIRNAME: str = "struct3d_open_complement_shards"

TRACK_B_BRANCH_MODES: tuple[str, str] = (
    "fork_from_track_a_wsd_plateau",
    "from_scratch_full_budget",
)

_INLINE_DROPPED_CAP: int = 4096
# Sequence dedup sorts one radix bucket of (hash, shard, local index) rows at a time; buckets are made numerous enough
# that none holds more than this many rows (about 0.3 GiB to sort), and a pass writes no more buckets to scratch than
# take this share of its free space.
_DEDUP_BUCKET_MAX_ROWS: int = 8_000_000
_DEDUP_SCRATCH_SHARE: float = 0.5
_HEX64_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")

# Shard reads in flight while an index is built. Each shard costs a dozen opens and reads, and on a network file system
# every open waits a server round trip, so one reader at a time leaves a build of 10^5 shards bound by latency. Reads
# run on a thread pool; their results are used strictly in shard order, so the index is identical for any count.
_SHARD_READ_THREADS: int = 1
_T = TypeVar("_T")
_R = TypeVar("_R")


def set_shard_read_threads(n: int) -> None:
    """How many shard reads an index build keeps in flight (1: one at a time, in the calling thread)."""
    global _SHARD_READ_THREADS
    if int(n) < 1:
        raise ValueError(f"shard read threads must be at least 1, got {n}")
    _SHARD_READ_THREADS = int(n)


def _ordered_map(fn: Callable[[_T], _R], items: Iterable[_T]) -> Iterator[_R]:
    """`fn` over `items` with up to `_SHARD_READ_THREADS` calls running, results yielded in item order; the first
    failing item (in order) raises its own error. At most twice that many results are held at once, which bounds the
    memory reads ahead of the caller can take (a shard's sequence hashes run to tens of MB)."""
    if _SHARD_READ_THREADS <= 1:
        yield from map(fn, items)
        return
    it = iter(items)
    with ThreadPoolExecutor(max_workers=_SHARD_READ_THREADS) as pool:
        window = deque(pool.submit(fn, x) for x in itertools.islice(it, 2 * _SHARD_READ_THREADS))
        while window:
            fut = window.popleft()
            for x in itertools.islice(it, 1):
                window.append(pool.submit(fn, x))
            yield fut.result()


def _scratch_array(n: int, dtype: Any) -> np.ndarray:
    """A zero-filled array of `n` items paged from an unlinked file in local scratch (`TMPDIR`) rather than held in
    memory: a corpus-wide per-item array of an index build stays out of its resident set. The file's space is freed
    with the array."""
    return np.memmap(tempfile.TemporaryFile(prefix="infosd_index_"), dtype=dtype, mode="w+", shape=(max(1, int(n)),))


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _is_valid_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in _HEX64_CHARS for ch in val)


def _is_valid_shield_entry(entry: Any) -> bool:
    """Return True iff a `decontamination_shields` entry represents an active, non-empty shield artifact."""
    if entry is None or isinstance(entry, bool):
        return False
    if isinstance(entry, str):
        return bool(entry.strip()) and entry.strip().lower() not in ("none", "false", "disabled", "off", "skipped")
    if isinstance(entry, Mapping):
        if len(entry) == 0:
            return False
        for falsy_flag in ("enabled", "active", "verified"):
            if falsy_flag in entry and not bool(entry[falsy_flag]):
                return False
        for bad_flag in ("disabled", "bypassed", "skipped"):
            if bool(entry.get(bad_flag, False)):
                return False
        if "size_bytes" in entry and int(entry["size_bytes"]) <= 0:
            return False
        if "sha256" in entry and not _is_valid_hex64(entry["sha256"]):
            return False
        return True
    return False


def _has_l1_shield_provenance(shields: Mapping[str, Any]) -> bool:
    return any(
        _is_valid_shield_entry(shields.get(k))
        for k in ("holdout_sha256.bin", "layer1_forbidden_sigs.txt", "l1", "layer1")
    )


def _has_l2_diamond_shield_provenance(shields: Mapping[str, Any]) -> bool:
    has_prod_dmnd = _is_valid_shield_entry(shields.get("strict_30.dmnd")) and _is_valid_shield_entry(
        shields.get("homolog_50.dmnd")
    )
    has_named_l2 = any(_is_valid_shield_entry(shields.get(k)) for k in ("l2_diamond", "layer2_diamond"))
    return bool(has_prod_dmnd or has_named_l2)


def _has_l3_foldseek_shield_provenance(shields: Mapping[str, Any]) -> bool:
    has_prod_fs = _is_valid_shield_entry(shields.get("foldseek_target_unseen_map.json")) and (
        _is_valid_shield_entry(shields.get("foldseek_target_db/shield_db"))
        or _is_valid_shield_entry(shields.get("foldseek_target_db/shield_db.index"))
    )
    has_named_l3 = any(_is_valid_shield_entry(shields.get(k)) for k in ("l3_foldseek", "layer3_foldseek"))
    return bool(has_prod_fs or has_named_l3)


def _path_looks_like_open_complement(path: Path) -> bool:
    for candidate in (Path(path), Path(os.path.realpath(path))):
        for part in candidate.parts:
            low = part.lower()
            if low in (SEQ_COMPLEMENT_DIRNAME, STRUCT3D_COMPLEMENT_DIRNAME):
                return True
            if "open_complement" in low or "open_comparable_complement" in low:
                return True
    return False


def load_holdout_sha256_sets(shield_or_bin_path: Path | None) -> tuple[set[bytes], set[int]] | None:
    """Load `(holdout_sha256_b32, holdout_hash64)` from `holdout_sha256.bin` or a shield directory."""
    if shield_or_bin_path is None:
        return None
    p = Path(shield_or_bin_path)
    bin_p = (p / "holdout_sha256.bin") if p.is_dir() else p
    if not bin_p.is_file():
        raise RuntimeError(f"Missing mandatory Layer-1 holdout_sha256.bin at {bin_p}")
    raw = bin_p.read_bytes()
    if len(raw) < 32 or (len(raw) % 32) != 0:
        raise RuntimeError(f"Empty or corrupt holdout_sha256.bin at {bin_p}: size={len(raw)} bytes")
    b32_set: set[bytes] = set()
    h64_set: set[int] = set()
    for off in range(0, len(raw), 32):
        d = raw[off : off + 32]
        b32_set.add(d)
        h64_set.add(int.from_bytes(d[:8], "little", signed=False))
    return b32_set, h64_set


SHIELD_DELTA_RECEIPT_SCHEMA: str = "panmodal_megacorpus_shield_delta_screen_receipt"
SHIELD_DELTA_RECEIPTS_DIRNAME: str = "shield_delta_screens"


@dataclass(frozen=True)
class ShieldLineage:
    """Sealed shield (`holdout_sha256.bin` digest + digests) and its recorded predecessors.

    `delta_ids_since[p]` lists the delta extensions applied after predecessor holdout digest `p` (oldest first);
    `delta_b32[delta_id]` holds the exact-holdout digests each delta added.
    """

    shield_dir: Path
    current_holdout_sha256: str
    holdout_b32: frozenset[bytes]
    delta_ids_since: Mapping[str, tuple[str, ...]]
    delta_b32: Mapping[str, frozenset[bytes]]
    delta_files: Mapping[str, Mapping[str, Any]]


def load_shield_lineage(shield_dir: Path) -> ShieldLineage:
    """Load the sealed shield's current holdout digest and its `lineage` of delta extensions."""
    s_dir = Path(shield_dir)
    sets = load_holdout_sha256_sets(s_dir)
    assert sets is not None
    sm = json.loads((s_dir / "shield_manifest.json").read_text(encoding="utf-8")) if (s_dir / "shield_manifest.json").is_file() else {}
    lineage = list(sm.get("lineage", []))
    delta_b32: dict[str, frozenset[bytes]] = {}
    delta_files: dict[str, Mapping[str, Any]] = {}
    delta_ids_since: dict[str, tuple[str, ...]] = {}
    for k, entry in enumerate(lineage):
        d_id = str(entry["delta_id"])
        rel = f"delta/{d_id}/delta_holdout_sha256.bin"
        fp_info = entry["delta_files"][rel]
        raw = (s_dir / rel).read_bytes()
        if sha256_file(s_dir / rel) != fp_info["sha256"] or len(raw) % 32:
            raise RuntimeError(f"Shield delta file {rel} does not match its lineage fingerprint")
        delta_b32[d_id] = frozenset(raw[i : i + 32] for i in range(0, len(raw), 32))
        delta_files[d_id] = entry["delta_files"]
        delta_ids_since[str(entry["predecessor_holdout_sha256"])] = tuple(str(e["delta_id"]) for e in lineage[k:])
    return ShieldLineage(
        shield_dir=s_dir,
        current_holdout_sha256=sha256_file(s_dir / "holdout_sha256.bin"),
        holdout_b32=frozenset(sets[0]),
        delta_ids_since=delta_ids_since,
        delta_b32=delta_b32,
        delta_files=delta_files,
    )


def _apply_shield_lineage(
    shard_dir: Path,
    doc: Mapping[str, Any],
    manifest_sha: str,
    *,
    modality: str,
    lineage: ShieldLineage,
    require_delta_screen: bool,
    receipts_root: Path | None,
    certify_layer1_only: bool,
    cert: dict[str, Any],
) -> list[int]:
    """Gate a shard on its shield provenance; return local indices evicted by newer shield deltas.

    Current-shield shards must contain no exact holdout match. Shards sealed against a recorded predecessor must
    contain no match to the predecessor's holdout set; matches to the newer delta targets are evicted (Layer-1 exact).
    When `require_delta_screen` (Track A), each newer delta also needs a delta-screen receipt (Layer-2, and Layer-3
    for 3D) whose evictions are applied, unless `certify_layer1_only` records Layer-1-only certification instead.
    Any other provenance fails fast.
    """
    shields = doc.get("decontamination_shields") or {}
    shard_holdout = str((shields.get("holdout_sha256.bin") or {}).get("sha256", ""))
    if shard_holdout == lineage.current_holdout_sha256:
        _assert_no_exact_holdout_leak_in_shard(
            shard_dir, doc, modality=modality, holdout_sha256_b32=set(lineage.holdout_b32), holdout_hash64=None
        )
        cert["n_shards_current_shield"] += 1
        return []
    if shard_holdout not in lineage.delta_ids_since:
        raise RuntimeError(
            f"Shard {shard_dir} was sealed against shield holdout {shard_holdout[:16] or '<missing>'}, which is neither "
            f"the sealed shield ({lineage.current_holdout_sha256[:16]}) nor a recorded predecessor"
        )
    delta_ids = lineage.delta_ids_since[shard_holdout]
    delta_set: set[bytes] = set().union(*(lineage.delta_b32[d] for d in delta_ids))
    _assert_no_exact_holdout_leak_in_shard(
        shard_dir,
        doc,
        modality=modality,
        holdout_sha256_b32=set(lineage.holdout_b32 - delta_set),
        holdout_hash64=None,
    )
    evicted = set(_exact_holdout_hit_indices(shard_dir, doc, modality=modality, holdout_sha256_b32=delta_set))
    cert["n_items_evicted_delta_layer1_exact"] += len(evicted)
    shard_id = str(doc["shard_id"])
    kind = STRUCT3D_BASE_DIRNAME if modality == "struct3d" else SEQ_BASE_DIRNAME
    for d_id in delta_ids:
        per_delta = cert["by_delta_id"].setdefault(
            d_id, {"n_shards_delta_screened": 0, "n_shards_layer1_only": 0, "n_items_evicted_delta_screen": 0}
        )
        if not require_delta_screen:
            continue
        rec_p = (receipts_root / d_id / kind / f"{shard_id}.json") if receipts_root is not None else None
        if rec_p is None or not rec_p.is_file():
            if not certify_layer1_only:
                raise RuntimeError(
                    f"Track A shard {shard_id} predates shield delta {d_id!r} and has no delta-screen receipt; "
                    "run the delta screen or explicitly certify Layer-1 only"
                )
            per_delta["n_shards_layer1_only"] += 1
            continue
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        if (
            rec.get("schema") != SHIELD_DELTA_RECEIPT_SCHEMA
            or rec.get("manifest_sha256") != manifest_sha
            or rec.get("delta_files") != lineage.delta_files[d_id]
            or (modality == "struct3d" and "l3_foldseek" not in rec.get("layers_screened", []))
        ):
            raise RuntimeError(f"Delta-screen receipt {rec_p} does not match shard {shard_id} or delta {d_id!r}")
        rec_ev = {int(i) for i in rec["evicted_local_indices"]}
        per_delta["n_shards_delta_screened"] += 1
        per_delta["n_items_evicted_delta_screen"] += len(rec_ev - evicted)
        evicted |= rec_ev
    cert["n_shards_predecessor_shield"] += 1
    return sorted(evicted)


def _new_shield_certification(lineage: ShieldLineage | None) -> dict[str, Any]:
    return {
        "sealed_shield_holdout_sha256": lineage.current_holdout_sha256 if lineage is not None else None,
        "n_shards_current_shield": 0,
        "n_shards_predecessor_shield": 0,
        "n_items_evicted_delta_layer1_exact": 0,
        "by_delta_id": {},
    }


# --------------------------------------------------------------------------- #
# 1. Fail-Fast Shard Manifest & Decontamination Provenance Validators
# --------------------------------------------------------------------------- #


def verify_staged_shard(
    entry: Mapping[str, Any], root: Path | str, *, file_sha256: Mapping[str, str] | None = None
) -> None:
    """Raise unless `root / entry["rel_path"]` is exactly the shard its index entry names, ready for training.

    The directory must hold the manifest, its sidecar and the entry's `training_files`, nothing else; the manifest
    digest must equal the entry's `manifest_sha256` and its sidecar; the manifest must list the same training files
    with the same sizes and digests as the entry; and every file must have that size and digest. `file_sha256` gives
    digests the caller computed while writing the files (for example hashing the stream as it staged them); those
    files are not read again.
    """
    shard_dir = Path(root) / str(entry["rel_path"])
    want = {str(k): dict(v) for k, v in entry["training_files"].items()}
    present = {p.name for p in shard_dir.iterdir()} if shard_dir.is_dir() else set()
    expected = {SHARD_MANIFEST_FILENAME, SHARD_MANIFEST_SIDECAR_FILENAME, *want}
    if present != expected:
        raise RuntimeError(
            f"Staged shard {shard_dir} holds {sorted(present)}; expected exactly {sorted(expected)}"
        )
    m_path = shard_dir / SHARD_MANIFEST_FILENAME
    m_sha = sha256_file(m_path)
    sidecar = (shard_dir / SHARD_MANIFEST_SIDECAR_FILENAME).read_text(encoding="utf-8").split()
    if m_sha != str(entry["manifest_sha256"]) or sidecar[:1] != [m_sha]:
        raise RuntimeError(
            f"Staged manifest {m_path} has SHA-256 {m_sha}; index entry has {entry['manifest_sha256']}, "
            f"sidecar has {sidecar[:1]}"
        )
    listed = shard_training_files(json.loads(m_path.read_text(encoding="utf-8")))
    if listed != want:
        raise RuntimeError(f"Index entry training_files of {entry['rel_path']} disagree with its shard manifest")
    for name, info in want.items():
        f_path = shard_dir / name
        size = f_path.stat().st_size
        digest = file_sha256[name] if file_sha256 is not None and name in file_sha256 else sha256_file(f_path)
        if size != int(info["size_bytes"]) or digest != str(info["sha256"]):
            raise RuntimeError(
                f"Staged file {f_path}: {size} bytes with SHA-256 {digest}; "
                f"index has {info['size_bytes']} bytes with SHA-256 {info['sha256']}"
            )


def _locate_shard_manifest_path(shard_dir: Path) -> Path:
    candidates = (
        shard_dir / "shard_manifest.json",
        shard_dir / "shard.meta.json",
        shard_dir / "meta.json",
        shard_dir / ".meta.json",
        shard_dir / f"{shard_dir.name}.meta.json",
    )
    for cand in candidates:
        if cand.is_file():
            if int(cand.stat().st_size) <= 0:
                raise RuntimeError(f"Empty 0-byte shard metadata file: {cand}")
            return cand
    raise RuntimeError(f"Missing shard_manifest.json or .meta.json in shard directory: {shard_dir}")


# Shards whose binary files this process has already hashed against their manifest, keyed by directory and manifest
# digest: installed shards never change, so a build of both tracks hashes each base shard once, not once per track.
_BINARY_SHA256_VERIFIED: set[tuple[str, str]] = set()
BINARY_SHA256_RECORD_SCHEMA = "infosd.megacorpus.binary_sha256_record"


def _read_binary_sha256_record(path: Path) -> tuple[set[tuple[str, str]], dict[str, Any]]:
    """The (shard directory, manifest digest) keys of a binary-hash record and its provenance; every line must come
    from this module's own bytes (the verification code), else the record is refused."""
    raw = path.read_bytes()
    verifier = sha256_file(Path(__file__))
    keys: set[tuple[str, str]] = set()
    for i, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        rec = json.loads(line)
        if rec.get("schema") != BINARY_SHA256_RECORD_SCHEMA or rec.get("verifier_sha256") != verifier:
            raise RuntimeError(f"{path} line {i} was not written by this verification code")
        keys.add((str(rec["shard_dir"]), str(rec["manifest_sha256"])))
    prov = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "n_shards": len(keys), "verifier_sha256": verifier}
    return keys, prov


def load_binary_sha256_record(path: Path | str) -> dict[str, Any]:
    """Count the shards a record lists as hashed in this process (sizes and offsets are still checked on every
    load) and return the record's provenance, digest of the bytes read included, for the index to carry."""
    keys, prov = _read_binary_sha256_record(Path(path))
    _BINARY_SHA256_VERIFIED.update(keys)
    return prov


def record_binary_sha256(
    record_path: Path | str,
    megacorpus_root: Path | str,
    shard_rel_paths: Sequence[str],
    *,
    include_source_tags: Sequence[str] | None = None,
    exclude_source_tags: Sequence[str] | None = None,
) -> dict[str, int]:
    """Hash the listed shards' binaries against their manifests ahead of a build, appending one record line per
    shard. Shards the record already lists under the same manifest digest are not hashed again (an interrupted run
    resumes), and shards the tag toggles leave out are skipped as the build would skip them."""
    p, root = Path(record_path), Path(megacorpus_root).resolve()
    recorded = _read_binary_sha256_record(p)[0] if p.exists() else set()
    _BINARY_SHA256_VERIFIED.update(recorded)
    verifier = sha256_file(Path(__file__))
    counts = {"hashed": 0, "already_recorded": 0, "excluded_by_tag": 0}
    with p.open("a", encoding="utf-8") as fh:
        for rel in shard_rel_paths:
            d = root / rel
            tag = str(json.loads(_locate_shard_manifest_path(d).read_text(encoding="utf-8")).get("source_tag", ""))
            if not _source_tag_allowed(tag, include_source_tags=include_source_tags, exclude_source_tags=exclude_source_tags):
                counts["excluded_by_tag"] += 1
                continue
            struct = Path(rel).parts[0] in (STRUCT3D_BASE_DIRNAME, STRUCT3D_COMPLEMENT_DIRNAME)
            schema = MEGACORPUS_STRUCT3D_SHARD_SCHEMA if struct else MEGACORPUS_SEQ_SHARD_SCHEMA
            _m, _doc, m_sha = load_and_verify_shard_manifest(d, expected_schema=schema)
            key = (str(d.resolve()), m_sha)
            if key in recorded:
                counts["already_recorded"] += 1
                continue
            rec = {"schema": BINARY_SHA256_RECORD_SCHEMA, "shard_dir": key[0], "manifest_sha256": m_sha,
                   "verifier_sha256": verifier, "verified_utc": datetime.now(timezone.utc).isoformat()}
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()
            recorded.add(key)
            counts["hashed"] += 1
    return counts


def load_and_verify_shard_manifest(
    shard_dir: Path,
    *,
    expected_schema: str,
    verify_binary_sha256: bool = True,
) -> tuple[Path, dict[str, Any], str]:
    """Verify a shard directory's manifest / `.meta.json`, `.sha256` seal, binary files, and offset invariants.

    Binary files are hashed once per process per shard directory and manifest digest; sizes are checked every time.
    """
    s_dir = Path(shard_dir)
    if not s_dir.is_dir():
        raise RuntimeError(f"Shard directory does not exist: {s_dir}")

    m_path = _locate_shard_manifest_path(s_dir)
    manifest_sha = sha256_file(m_path)
    sidecar = Path(f"{m_path}.sha256")
    if m_path.name == "shard_manifest.json" and not sidecar.is_file():
        raise RuntimeError(f"Missing mandatory SHA-256 sidecar for shard manifest: {sidecar}")
    if sidecar.is_file():
        expected_tokens = sidecar.read_text(encoding="utf-8").strip().split()
        if not expected_tokens or expected_tokens[0] != manifest_sha:
            raise RuntimeError(
                f"Manifest SHA-256 mismatch for {m_path}: expected {expected_tokens[:1]}, got {manifest_sha}"
            )

    try:
        doc = json.loads(m_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Corrupt JSON in shard manifest {m_path}: {exc}") from exc
    if not isinstance(doc, dict) or not doc:
        raise RuntimeError(f"Shard manifest {m_path} must be a non-empty JSON object")
    if doc.get("schema") != expected_schema:
        raise RuntimeError(
            f"Unexpected schema in {m_path}: got {doc.get('schema')!r}, expected {expected_schema!r}"
        )

    files_map = doc.get("files")
    if not isinstance(files_map, Mapping) or not files_map:
        raise RuntimeError(f"Shard manifest {m_path} is missing non-empty 'files' mapping")

    if expected_schema == MEGACORPUS_SEQ_SHARD_SCHEMA:
        n_items = int(doc.get("n_sequences", -1))
        total_toks = int(doc.get("total_tokens", -1))
        required_sizes: dict[str, int] = {
            "tokens": total_toks,
            "offsets": (n_items + 1) * 8,
            "family_id": n_items * 4,
            "seq_hash64": n_items * 8,
        }
        if doc.get("source_cluster_kind") is not None:
            required_sizes["source_cluster_ids"] = n_items * 8
    elif expected_schema == MEGACORPUS_STRUCT3D_SHARD_SCHEMA:
        n_items = int(doc.get("n_chains", -1))
        total_toks = int(doc.get("total_residues", -1))
        if tuple(doc.get("atom_order", ())) != ATOM_ORDER:
            raise RuntimeError(
                f"3D shard {m_path} has invalid atom_order={doc.get('atom_order')!r}, expected {list(ATOM_ORDER)}"
            )
        required_sizes = {
            "tokens": total_toks,
            "offsets": (n_items + 1) * 8,
            "coords_ncaco": total_toks * 4 * 3 * 2,
            "coord_mask": total_toks,
            "z1_3di": total_toks,
            "mean_plddt": n_items * 2,
            "family_id": n_items * 4,
            "seq_sha256": n_items * 32,
        }
    else:
        raise RuntimeError(f"Unsupported shard schema: {expected_schema!r}")

    if n_items < 0 or total_toks < 0:
        raise RuntimeError(f"Invalid negative item/token counts in {m_path}: items={n_items}, tokens={total_toks}")
    verified_key = (str(s_dir.resolve()), manifest_sha)
    hash_binaries = verify_binary_sha256 and verified_key not in _BINARY_SHA256_VERIFIED
    if n_items == 0 and total_toks != 0:
        raise RuntimeError(f"Inconsistent empty shard {m_path}: n_items=0 but total_tokens={total_toks}")
    if n_items > 0 and total_toks <= 0:
        raise RuntimeError(f"Empty token payload in {m_path}: n_items={n_items} but total_tokens={total_toks}")

    for role_key, exp_bytes in required_sizes.items():
        finfo = files_map.get(role_key)
        if not isinstance(finfo, Mapping) or not finfo.get("file"):
            raise RuntimeError(f"Shard manifest {m_path} missing required binary descriptor {role_key!r}")
        bin_p = s_dir / str(finfo["file"])
        if not bin_p.is_file():
            raise RuntimeError(f"Missing binary file {bin_p} declared by {m_path}")
        actual_sz = int(bin_p.stat().st_size)
        declared_sz = int(finfo.get("size_bytes", -1))
        if actual_sz != declared_sz or actual_sz != exp_bytes:
            raise RuntimeError(
                f"Binary size mismatch for {bin_p}: actual={actual_sz}, declared={declared_sz}, expected={exp_bytes}"
            )
        if hash_binaries:
            exp_sha = finfo.get("sha256")
            if not _is_valid_hex64(exp_sha):
                raise RuntimeError(f"Missing or invalid 64-hex SHA-256 for {role_key!r} in {m_path}")
            got_sha = sha256_file(bin_p)
            if got_sha != exp_sha:
                raise RuntimeError(f"Binary SHA-256 mismatch for {bin_p}: expected {exp_sha}, got {got_sha}")

    off_p = s_dir / str(files_map["offsets"]["file"])
    offs = np.memmap(off_p, dtype=np.int64, mode="r", shape=(n_items + 1,))
    if int(offs[0]) != 0 or int(offs[-1]) != total_toks:
        raise RuntimeError(
            f"Corrupt offsets.bin in {s_dir}: offsets[0]={int(offs[0])}, offsets[-1]={int(offs[-1])} != {total_toks}"
        )
    if n_items > 0 and bool(np.any(offs[1:] < offs[:-1])):
        raise RuntimeError(f"Non-monotonic offsets.bin in {s_dir}")
    if hash_binaries:
        _BINARY_SHA256_VERIFIED.add(verified_key)
    return m_path, doc, manifest_sha


def _exact_holdout_hit_indices(
    shard_dir: Path,
    doc: Mapping[str, Any],
    *,
    modality: str,
    holdout_sha256_b32: set[bytes] | None,
    holdout_hash64: set[int] | None = None,
) -> list[int]:
    """Return local indices of shard items whose exact SHA-256 is in `holdout_sha256_b32`."""
    if not holdout_sha256_b32:
        return []
    files_map = doc["files"]
    if modality == "struct3d":
        n_c = int(doc["n_chains"])
        if n_c <= 0:
            return []
        sha_p = shard_dir / str(files_map["seq_sha256"]["file"])
        shas = np.memmap(sha_p, dtype=np.uint8, mode="r", shape=(n_c, 32))
        return [idx for idx in range(n_c) if bytes(shas[idx]) in holdout_sha256_b32]

    n_s = int(doc["n_sequences"])
    total_toks = int(doc["total_tokens"])
    if n_s <= 0:
        return []
    h64_set = holdout_hash64 if holdout_hash64 is not None else {
        int.from_bytes(d[:8], "little", signed=False) for d in holdout_sha256_b32
    }
    if not h64_set:
        return []
    holdout_u64 = np.asarray([int(x) & 0xFFFFFFFFFFFFFFFF for x in h64_set], dtype=np.uint64)
    holdout_u64.sort()
    h64_p = shard_dir / str(files_map["seq_hash64"]["file"])
    h64_mm = np.memmap(h64_p, dtype=np.uint64, mode="r", shape=(n_s,))
    pos = np.searchsorted(holdout_u64, h64_mm, side="left")
    cand_indices = np.flatnonzero((pos < holdout_u64.size) & (holdout_u64[np.minimum(pos, holdout_u64.size - 1)] == h64_mm))
    if cand_indices.size == 0:
        return []
    tok_mm = np.memmap(
        shard_dir / str(files_map["tokens"]["file"]),
        dtype=np.uint8,
        mode="r",
        shape=(total_toks,),
    )
    off_mm = np.memmap(
        shard_dir / str(files_map["offsets"]["file"]),
        dtype=np.int64,
        mode="r",
        shape=(n_s + 1,),
    )
    hits: list[int] = []
    for idx in cand_indices.tolist():
        s0 = int(off_mm[idx])
        s1 = int(off_mm[idx + 1])
        if seq_sha256_bytes32(decode_tokens_u8(tok_mm[s0:s1])) in holdout_sha256_b32:
            hits.append(int(idx))
    return hits


def _assert_no_exact_holdout_leak_in_shard(
    shard_dir: Path,
    doc: Mapping[str, Any],
    *,
    modality: str,
    holdout_sha256_b32: set[bytes] | None,
    holdout_hash64: set[int] | None,
) -> None:
    hits = _exact_holdout_hit_indices(
        shard_dir, doc, modality=modality, holdout_sha256_b32=holdout_sha256_b32, holdout_hash64=holdout_hash64
    )
    if hits:
        raise RuntimeError(
            f"CRITICAL LEAKAGE: {modality} shard {shard_dir} item #{hits[0]} matches L1 holdout_sha256.bin "
            f"({len(hits)} exact hits)!"
        )


def validate_track_a_zero_leakage_shard(
    shard_dir: Path,
    *,
    modality: str,
    verify_binary_sha256: bool = True,
    holdout_sha256_b32: set[bytes] | None = None,
    holdout_hash64: set[int] | None = None,
) -> tuple[dict[str, Any], str]:
    """Strictly validate a Track A (`zero_leakage`) sequence or 3D shard, failing fast with `RuntimeError`."""
    if modality not in ("sequence", "struct3d"):
        raise ValueError(f"Unsupported modality {modality!r}")
    s_dir = Path(shard_dir)
    if _path_looks_like_open_complement(s_dir):
        raise RuntimeError(
            f"Track A zero-leakage validator refuses open-complement shard path: {s_dir}"
        )

    expected_schema = MEGACORPUS_SEQ_SHARD_SCHEMA if modality == "sequence" else MEGACORPUS_STRUCT3D_SHARD_SCHEMA
    m_path, doc, manifest_sha = load_and_verify_shard_manifest(
        s_dir,
        expected_schema=expected_schema,
        verify_binary_sha256=verify_binary_sha256,
    )

    declared_track = str(doc.get("corpus_track", CORPUS_TRACK_ZERO_LEAKAGE)).strip()
    if declared_track != CORPUS_TRACK_ZERO_LEAKAGE:
        raise RuntimeError(
            f"Track A zero-leakage validator rejected shard {m_path} with corpus_track={declared_track!r}"
        )
    for tag_key in ("shard_id", "source_tag"):
        tag_val = str(doc.get(tag_key, "")).lower()
        if "open_complement" in tag_val or "open_comparable_complement" in tag_val or "open_comp_" in tag_val:
            raise RuntimeError(
                f"Track A zero-leakage validator rejected shard {m_path} with complement {tag_key}={doc.get(tag_key)!r}"
            )

    shields = doc.get("decontamination_shields")
    if not isinstance(shields, Mapping) or len(shields) == 0:
        raise RuntimeError(
            f"Track A shard {m_path} lacks mandatory non-empty decontamination_shields provenance"
        )
    if not _has_l1_shield_provenance(shields):
        raise RuntimeError(f"Track A shard {m_path} is missing Layer-1 (l1 / holdout_sha256.bin) shield provenance")
    if not _has_l2_diamond_shield_provenance(shields):
        raise RuntimeError(
            f"Track A shard {m_path} is missing Layer-2 DIAMOND (l2_diamond / strict_30.dmnd + homolog_50.dmnd) provenance"
        )
    if modality == "struct3d" and not _has_l3_foldseek_shield_provenance(shields):
        raise RuntimeError(
            f"Track A 3D shard {m_path} is missing Layer-3 Foldseek (l3_foldseek / foldseek_target_db) provenance"
        )

    _assert_no_exact_holdout_leak_in_shard(
        s_dir,
        doc,
        modality=modality,
        holdout_sha256_b32=holdout_sha256_b32,
        holdout_hash64=holdout_hash64,
    )
    return doc, manifest_sha


def validate_open_complement_shard(
    shard_dir: Path,
    *,
    modality: str,
    verify_binary_sha256: bool = True,
    holdout_sha256_b32: set[bytes] | None = None,
    holdout_hash64: set[int] | None = None,
) -> tuple[dict[str, Any], str]:
    """Validate a Track B homologous complement shard (`open_comparable_complement`), enforcing L1 exact shield."""
    if modality not in ("sequence", "struct3d"):
        raise ValueError(f"Unsupported modality {modality!r}")
    s_dir = Path(shard_dir)
    expected_schema = MEGACORPUS_SEQ_SHARD_SCHEMA if modality == "sequence" else MEGACORPUS_STRUCT3D_SHARD_SCHEMA
    m_path, doc, manifest_sha = load_and_verify_shard_manifest(
        s_dir,
        expected_schema=expected_schema,
        verify_binary_sha256=verify_binary_sha256,
    )

    declared_track = str(doc.get("corpus_track", "")).strip()
    if declared_track != CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT:
        raise RuntimeError(
            f"Open-complement shard {m_path} must declare corpus_track={CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT!r}, "
            f"got {declared_track!r}"
        )

    shields = doc.get("decontamination_shields")
    if not isinstance(shields, Mapping) or not _has_l1_shield_provenance(shields):
        raise RuntimeError(
            f"Open-complement shard {m_path} lacks mandatory Layer-1 exact benchmark holdout shield provenance"
        )

    _assert_no_exact_holdout_leak_in_shard(
        s_dir,
        doc,
        modality=modality,
        holdout_sha256_b32=holdout_sha256_b32,
        holdout_hash64=holdout_hash64,
    )
    return doc, manifest_sha


# --------------------------------------------------------------------------- #
# 2. Zero-Copy Track A & Track B Index Assembly with Cross-Shard Deduplication
# --------------------------------------------------------------------------- #


def _discover_shard_subdirs(parent_dir: Path) -> list[Path]:
    if not parent_dir.is_dir():
        return []
    return [d for d in sorted(parent_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]


def _struct3d_dedup_priority(shard_dir: Path, doc: Mapping[str, Any]) -> tuple[int, str]:
    st_tag = str(doc.get("source_tag", "")).lower()
    is_cath = "cath" in shard_dir.name.lower() or "cath" in st_tag
    is_ca_rec = int(doc.get("n_ca_reconstructed_chains", 0)) > 0 or bool(doc.get("is_ca_reconstructed", False))
    prio = 0 if is_cath else (2 if is_ca_rec else 1)
    return prio, shard_dir.name


def _portable_relpath(target: Path, root: Path) -> str:
    t_res = Path(target).resolve()
    r_res = Path(root).resolve()
    try:
        return t_res.relative_to(r_res).as_posix()
    except ValueError:
        return os.path.relpath(t_res, r_res).replace(os.sep, "/")


def _persist_dropped_indices(
    dropped: list[int],
    *,
    shard_id: str,
    sidecar_dir: Path | None,
    index_base_dir: Path | None,
) -> dict[str, Any]:
    if not dropped:
        return {"dropped_local_indices": [], "dropped_sidecar": None}
    if len(dropped) <= _INLINE_DROPPED_CAP or sidecar_dir is None or index_base_dir is None:
        return {"dropped_local_indices": [int(i) for i in dropped], "dropped_sidecar": None}
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(dropped, dtype=np.uint32)
    out_p = sidecar_dir / f"{shard_id}.dropped_u32.bin"
    with out_p.open("wb") as fh:
        fh.write(memoryview(np.ascontiguousarray(arr)))
    return {
        "dropped_local_indices": None,
        "dropped_sidecar": {
            "rel_path": _portable_relpath(out_p, index_base_dir),
            "count": len(dropped),
            "dtype": "uint32",
            "size_bytes": int(out_p.stat().st_size),
            "sha256": sha256_file(out_p),
        },
    }


def _index_sequence_shards_stream(
    shard_specs: Sequence[tuple[Path, str, str, dict[str, Any], str]],
    *,
    megacorpus_root: Path,
    deduplicate_sequences: bool,
    seen_shard_ids: dict[str, str],
    seen_seq_h64: set[int],
    allow_skip_duplicate_shard_id: bool,
    sidecar_dir: Path | None,
    index_base_dir: Path | None,
    dedup_log: dict[str, Any],
    shield_drops: Mapping[str, Sequence[int]] | None = None,
) -> tuple[list[dict[str, Any]], list[int], list[int], dict[str, Any]]:
    """Index sequence shards; `shield_drops[shard_id]` items are evicted first and never act as dedup survivors.

    Also returns the distinct source clusters among active sequences, per `source_cluster_kind` and source tag.
    """
    valid_specs: list[tuple[Path, str, str, dict[str, Any], str]] = []
    for s_dir, origin_track, corpus_track, doc, m_sha in shard_specs:
        shard_id = str(doc["shard_id"])
        if shard_id in seen_shard_ids:
            prev_sha = seen_shard_ids[shard_id]
            if not allow_skip_duplicate_shard_id and prev_sha != m_sha:
                raise RuntimeError(
                    f"Conflicting duplicate sequence shard_id={shard_id!r} with distinct manifest SHA-256"
                )
            dedup_log["skipped_duplicate_seq_shard_ids"].append(shard_id)
            continue
        seen_shard_ids[shard_id] = m_sha

        n_raw = int(doc["n_sequences"])
        if n_raw == 0:
            dedup_log["skipped_empty_seq_shard_ids"].append(shard_id)
            continue
        valid_specs.append((s_dir, origin_track, corpus_track, doc, m_sha))

    components = _sampling_components_by_tag([doc for _, _, _, doc, _ in valid_specs])
    starts = np.cumsum([0, *(int(doc["n_sequences"]) for _, _, _, doc, _ in valid_specs)], dtype=np.int64)
    # Per-sequence state, global in shard order, paged from scratch rather than resident (a byte per sequence):
    # 0 active, 1 evicted by a shield (never a dedup survivor), 2 dropped as a later copy of an earlier sequence
    state = _scratch_array(int(starts[-1]), np.uint8)
    for k_idx, (_, _, _, doc, _) in enumerate(valid_specs):
        shield_idx = np.asarray(list((shield_drops or {}).get(str(doc["shard_id"]), ())), dtype=np.int64)
        if shield_idx.size and not (0 <= int(shield_idx.min()) and int(shield_idx.max()) < int(doc["n_sequences"])):
            raise RuntimeError(f"Shield evictions of shard {doc['shard_id']!r} fall outside its sequences")
        state[starts[k_idx] + shield_idx] = 1
    if deduplicate_sequences and valid_specs:
        # First-occurrence deduplication in radix buckets of the hash, each small enough to sort in memory. Each
        # shard's hashes are partitioned, in shard order, into per-bucket files in local scratch, so a bucket holds
        # (hash, shard, local index) in exactly the order a scan of every shard per bucket would give, and the first
        # occurrence it keeps is the global first whatever the bucket count. Buckets are written a range at a time,
        # one read of every shard's hashes per range, so that a range's files fit the scratch space.
        part_dtype = np.dtype([("h", "<u8"), ("k", "<u4"), ("loc", "<u4")])
        n_candidates = int(starts[-1]) - int(np.count_nonzero(state[: int(starts[-1])]))
        n_buckets = 64
        while n_candidates > n_buckets * _DEDUP_BUCKET_MAX_ROWS:
            n_buckets *= 2
        b_mask = np.uint64(n_buckets - 1)
        seed_arr = (
            np.asarray([int(x) & 0xFFFFFFFFFFFFFFFF for x in seen_seq_h64], dtype=np.uint64)
            if seen_seq_h64
            else np.empty(0, dtype=np.uint64)
        )

        def read_h64(spec: tuple[Path, str, str, dict[str, Any], str]) -> np.ndarray:
            s_dir, _, _, doc, _ = spec
            n = int(doc["n_sequences"])
            h = np.fromfile(s_dir / str(doc["files"]["seq_hash64"]["file"]), dtype=np.uint64)
            if h.size != n:
                raise RuntimeError(f"seq_hash64 of {s_dir} holds {h.size} hashes, its manifest {n}")
            return h

        with tempfile.TemporaryDirectory(prefix="infosd_seq_dedup_") as scratch:
            room = _DEDUP_SCRATCH_SHARE * shutil.disk_usage(scratch).free
            per_pass = n_buckets
            while per_pass > 1 and n_candidates * part_dtype.itemsize * per_pass > room * n_buckets:
                per_pass //= 2
            if n_candidates * part_dtype.itemsize * per_pass > room * n_buckets:
                raise RuntimeError(
                    f"Sequence dedup needs {n_candidates * part_dtype.itemsize / n_buckets / 2**30:.1f} GiB of scratch "
                    f"for one bucket, more than {room / 2**30:.1f} GiB ({_DEDUP_SCRATCH_SHARE:.0%} of the free space "
                    f"of {scratch})"
                )
            for b0 in range(0, n_buckets, per_pass):
                bucket_paths = [Path(scratch) / f"bucket_{b:04d}.bin" for b in range(b0, b0 + per_pass)]
                handles = [bp.open("wb") for bp in bucket_paths]
                try:
                    for k_idx, h in enumerate(_ordered_map(read_h64, valid_specs)):
                        loc = np.flatnonzero(state[starts[k_idx] : starts[k_idx + 1]] != 1)
                        hb = h[loc]
                        bucket = (hb & b_mask).astype(np.int64) - b0
                        in_pass = (bucket >= 0) & (bucket < per_pass)
                        hb, loc, bucket = hb[in_pass], loc[in_pass], bucket[in_pass]
                        order = np.argsort(bucket, kind="stable")  # ascending local index within each bucket
                        rows = np.empty(loc.size, dtype=part_dtype)
                        rows["h"], rows["k"], rows["loc"] = hb[order], k_idx, loc[order]
                        ends = np.cumsum(np.bincount(bucket, minlength=per_pass))
                        for j in range(per_pass):
                            start = int(ends[j - 1]) if j else 0
                            if int(ends[j]) > start:
                                rows[start : int(ends[j])].tofile(handles[j])
                finally:
                    for fh in handles:
                        fh.close()
                for b_idx, bp in enumerate(bucket_paths, start=b0):
                    rows = np.fromfile(bp, dtype=part_dtype)
                    bp.unlink()
                    if rows.size == 0:
                        continue
                    s_sub = seed_arr[(seed_arr & b_mask) == np.uint64(b_idx)]
                    cat_h = np.concatenate([s_sub, rows["h"]]) if s_sub.size else rows["h"]
                    _, first_idx = np.unique(cat_h, return_index=True)
                    drop_b = np.ones(cat_h.size, dtype=bool)
                    drop_b[first_idx] = False
                    sub_drop = drop_b[s_sub.size :]
                    state[np.sort(starts[rows["k"][sub_drop].astype(np.int64)] + rows["loc"][sub_drop])] = 2

    entries: list[dict[str, Any]] = []
    sample_offsets: list[int] = [0]
    token_offsets: list[int] = [0]
    cluster_uniques: dict[str, dict[str, list[np.ndarray]]] = {}  # kind -> source tag -> per-shard distinct ids

    def read_active(k_idx: int) -> tuple[int, int, int, dict[str, Any] | None, np.ndarray | None]:
        # per shard: shield-evicted and all dropped counts, active tokens, the dropped-index record (its sidecar written
        # here when large) and the distinct source clusters of active sequences; counters and offsets are kept in
        # shard order by the caller
        s_dir, _, _, doc, _ = valid_specs[k_idx]
        st = np.array(state[starts[k_idx] : starts[k_idx + 1]])
        d_mask = st != 0
        n_raw = int(doc["n_sequences"])
        files_map = doc["files"]
        dropped = np.flatnonzero(d_mask)
        n_shield = int(np.count_nonzero(st == 1))
        if dropped.size >= n_raw:
            return n_shield, int(dropped.size), 0, None, None
        active_tokens = int(doc["total_tokens"])
        if dropped.size:
            offs = np.memmap(s_dir / str(files_map["offsets"]["file"]), dtype=np.int64, mode="r", shape=(n_raw + 1,))
            active_tokens = int(np.diff(offs)[~d_mask].sum())
        drop_meta = _persist_dropped_indices(
            [int(i) for i in dropped.tolist()],
            shard_id=str(doc["shard_id"]),
            sidecar_dir=sidecar_dir,
            index_base_dir=index_base_dir,
        )
        uniq = None
        if doc.get("source_cluster_kind") is not None:
            sc = np.memmap(s_dir / str(files_map["source_cluster_ids"]["file"]), dtype=np.uint64, mode="r", shape=(n_raw,))
            uniq = np.unique(sc[~d_mask])
        return n_shield, int(dropped.size), active_tokens, drop_meta, uniq

    for (s_dir, origin_track, corpus_track, doc, m_sha), (n_shield, n_dropped, active_tokens, drop_meta, uniq) in zip(
        valid_specs, _ordered_map(read_active, range(len(valid_specs)))
    ):
        shard_id = str(doc["shard_id"])
        n_raw = int(doc["n_sequences"])
        tok_raw = int(doc["total_tokens"])
        n_dedup = n_dropped - n_shield

        n_active = n_raw - n_dropped
        dedup_log["n_duplicate_sequences_dropped"] += n_dedup
        dedup_log["n_shield_delta_sequences_dropped"] = dedup_log.get("n_shield_delta_sequences_dropped", 0) + n_shield
        if n_active <= 0:
            dedup_log["fully_redundant_seq_shard_ids"].append(shard_id)
            continue

        s_start = sample_offsets[-1]
        s_end = s_start + n_active
        t_start = token_offsets[-1]
        t_end = t_start + active_tokens
        sample_offsets.append(s_end)
        token_offsets.append(t_end)

        assert drop_meta is not None
        cluster_meta: dict[str, Any] = {}
        if doc.get("source_cluster_kind") is not None:
            kind = str(doc["source_cluster_kind"])
            assert uniq is not None
            cluster_uniques.setdefault(kind, {}).setdefault(str(doc.get("source_tag", "")), []).append(uniq)
            cluster_meta = {"source_cluster_kind": kind, "n_source_clusters_active": int(uniq.size)}
        entries.append(
            {
                "shard_index": len(entries),
                "shard_id": shard_id,
                "rel_path": _portable_relpath(s_dir, megacorpus_root),
                "origin_track": origin_track,
                "corpus_track": corpus_track,
                "source_tag": str(doc.get("source_tag", "")),
                "manifest_sha256": m_sha,
                "sampling_component": components[str(doc.get("source_tag", ""))],
                "family_ids_layer1": family_ids_description(str(doc.get("source_tag", ""))) == LAYER1_FAMILY_IDS,
                "training_files": shard_training_files(doc),
                "n_sequences_raw": n_raw,
                "n_sequences_active": n_active,
                "n_sequences_dropped_dedup": n_dedup,
                "n_sequences_dropped_shield_delta": n_shield,
                "total_tokens_raw": tok_raw,
                "total_tokens_active": active_tokens,
                "sample_start": s_start,
                "sample_end": s_end,
                "token_start": t_start,
                "token_end": t_end,
                **cluster_meta,
                **drop_meta,
            }
        )

    source_clusters: dict[str, Any] = {}
    for kind, by_tag in sorted(cluster_uniques.items()):
        tag_uniques = {tag: np.unique(np.concatenate(parts)) for tag, parts in sorted(by_tag.items())}
        source_clusters[kind] = {
            "n_distinct_active": int(np.unique(np.concatenate(list(tag_uniques.values()))).size),
            "by_source_tag": {tag: int(u.size) for tag, u in tag_uniques.items()},
        }
    return entries, sample_offsets, token_offsets, source_clusters


# Sequence sources whose stored family ids are not Layer-1 protein families, and what they are instead (patterns as
# in `--include-source-tags`). The dataset reads their family ids as absent, so their sequences are family-less, and
# no family count or family-balanced draw ever takes them for protein families.
# Unlike the structure-side buckets below, these cannot be told apart from real families: a family id is a 32-bit hash
# of its label, and a record-id prefix of up to 24 characters spans a space far too large to enumerate.
NON_LAYER1_FAMILY_IDS: dict[str, str] = {
    "omg_prot50*": "the assembly or sample prefix of the OMG record id (OMG:<prefix>), not a protein family",
    "s3_4_expanded_seed": "Layer-1 families mixed with OMG assembly or sample groups (OMG:<prefix>); the groups' "
                          "record-id prefixes (up to 24 characters) cannot be enumerated, so the two cannot be told "
                          "apart by their hashed ids",
}
LAYER1_FAMILY_IDS = "Layer-1 protein families"
# A structure chain whose accession maps to no Layer-1 family carries `AF3D:<first four characters of the accession>`:
# an accession-prefix bucket (e.g. every `A0A0...` AFDB entry, every chain of one PDB entry, all ESM Atlas `MGYP...`
# entries), not a protein family. Four characters are few enough to enumerate, so these ids are recognised exactly,
# up to 32-bit hash collisions with real families, and read as absent.
STRUCT3D_PSEUDO_FAMILY_IDS = (
    "Layer-1 protein families where the chain's accession maps to one; the AF3D:<first four characters of the "
    "accession> buckets other chains carry are accession prefixes, not families, and read as absent; chains some older "
    "writers labelled STRUCT3D:<full id> keep a one-chain id that groups nothing but is not a family either, and "
    "cannot be enumerated"
)
_PSEUDO_FAMILY_ALPHABET = string.ascii_letters + string.digits + "_."
# Stated in an index with structure chains
STRUCT3D_FAMILY_COUNT_LIMITATION = (
    "No structure family count is computed: 91-100% of the AFDB50 and Foldseek PDB100/CATH50 chains carry "
    "accession-prefix buckets (AF3D:<four characters>) rather than families, and STRUCT3D:<id> singletons cannot be "
    "told apart from families by their hashed ids. Structure family counts reported before 2026-12-10 counted these "
    "buckets as families and are inflated."
)


@functools.lru_cache(maxsize=1)
def struct3d_pseudo_family_ids() -> np.ndarray:
    """Sorted family ids (`family_str_to_uint32`) of every `AF3D:<1 to 4 characters>` bucket; about a minute once."""
    b2, alphabet = hashlib.blake2b, _PSEUDO_FAMILY_ALPHABET.encode()
    labels = (b"AF3D:" + bytes(t) for k in range(1, 5) for t in itertools.product(alphabet, repeat=k))
    ids = np.fromiter((int.from_bytes(b2(b, digest_size=4).digest(), "little") or 1 for b in labels), dtype=np.uint32)
    return np.unique(ids)


def _in_sorted(values: np.ndarray, sorted_ids: np.ndarray) -> np.ndarray:
    pos = np.minimum(np.searchsorted(sorted_ids, values), sorted_ids.size - 1)
    return sorted_ids[pos] == values
# Stated in an index whose sequence sources include any of these (patterns as above)
METAGENOMIC_REDUNDANCY_SOURCES: tuple[str, ...] = ("omg_prot50*", "mgnify_proteins*", "jgi_gem*")
METAGENOMIC_REDUNDANCY_LIMITATION = (
    "Cross-source redundancy in the metagenomic space is known and unmeasured: OMG_prot50 (MMseqs2 linclust at 50% "
    "identity and 90% coverage over MGnify and JGI IMG assemblies), MGnify protein cluster representatives (about 90% "
    "identity) and JGI GEM proteins overlap, and index-time deduplication removes exact sequence copies only, so one "
    "protein family can appear as distinct sequences in several of these sources."
)


def family_ids_description(source_tag: str) -> str:
    """What a sequence source's stored family ids are: `LAYER1_FAMILY_IDS`, or why they are not."""
    for pattern, what in NON_LAYER1_FAMILY_IDS.items():
        if _source_tag_matches(source_tag, pattern):
            return what
    return LAYER1_FAMILY_IDS


def _sampling_components_by_tag(docs: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The sampling component of each sequence source, from its shard manifests.

    A source whose records carry its own cluster ids is `source_cluster`; otherwise it is `annotated_family` when at
    least half of its sequences have a Layer-1 family and `cluster_less` when fewer do; a source whose family ids are
    not Layer-1 families has none. The sampler still classifies each sequence by its own ids; this names where a
    shard's sequences mostly belong, for staging plans.
    """
    counts: dict[str, list[int]] = {}
    for doc in docs:
        c = counts.setdefault(str(doc.get("source_tag", "")), [0, 0, 0, 0])
        c[0] += 1
        c[1] += int(doc.get("source_cluster_kind") is not None)
        c[2] += int(doc["n_sequences"])
        if family_ids_description(str(doc.get("source_tag", ""))) == LAYER1_FAMILY_IDS:
            c[3] += int(doc["n_sequences"]) - int(doc["n_dark_sequences"])
    out: dict[str, str] = {}
    for tag, (n_shards, n_clustered, n_seqs, n_annotated) in counts.items():
        if 0 < n_clustered < n_shards:
            raise RuntimeError(f"Source {tag!r}: {n_clustered} of {n_shards} shards carry source cluster ids")
        if n_clustered:
            out[tag] = "source_cluster"
        else:
            out[tag] = "annotated_family" if 2 * n_annotated >= n_seqs else "cluster_less"
    return out


# Confidence kinds of a predicted chain, in precedence order; a chain's own stored pLDDT counts as `exact`. A sealed
# confidence table stores 37-byte rows sorted by `seq_sha256`, with kind code `1 + position` in this tuple:
# `cluster_average_unreconciled` is a cluster average over a membership that does not add up to the release's own
# member count. The kinds after `exact` can be dropped at index time (`drop_confidence_kinds`).
STRUCTURE_CONFIDENCE_KINDS: tuple[str, ...] = ("exact", "cluster_average", "cluster_average_unreconciled")
STRUCTURE_CONFIDENCE_COUNT_KINDS: tuple[str, ...] = (*STRUCTURE_CONFIDENCE_KINDS, "null")
CONFIDENCE_TABLE_SCHEMA = "afdb50_confidence_table"
CONFIDENCE_TABLE_DTYPE = np.dtype([("seq_sha256", "u1", (32,)), ("kind", "u1"), ("plddt", "<f4")])


@dataclass(frozen=True)
class StructureConfidenceTable:
    """A sealed sequence-keyed confidence table, looked up by 32-byte sequence hash (kind code 0-based, -1 absent)."""

    seq_sha256: np.ndarray
    key64: np.ndarray
    kind_code: np.ndarray
    plddt: np.ndarray
    source_tags: frozenset[str]
    provenance: dict[str, Any]

    @classmethod
    def load(cls, manifest_path: Path | str, source_tags: Sequence[str]) -> StructureConfidenceTable:
        """Load a sealed `afdb50_confidence_table` (the orchestrator's `build-afdb50-confidence-table` output) for
        the predicted chains of `source_tags`; its rows are `CONFIDENCE_TABLE_DTYPE`, sorted by `seq_sha256`."""
        mp = Path(manifest_path)
        side = mp.with_name(f"{mp.name}.sha256")
        m_digest = sha256_file(mp)
        if not side.is_file() or side.read_text(encoding="utf-8").split()[:1] != [m_digest]:
            raise RuntimeError(f"Confidence table manifest {mp.name} does not match its .sha256 sidecar")
        man = json.loads(mp.read_text(encoding="utf-8"))
        kinds = {int(k): str(v) for k, v in dict(man.get("kinds") or {}).items()}
        if man.get("schema") != CONFIDENCE_TABLE_SCHEMA or kinds != {
            i + 1: k for i, k in enumerate(STRUCTURE_CONFIDENCE_KINDS)
        }:
            raise RuntimeError(f"{mp.name} is not an {CONFIDENCE_TABLE_SCHEMA} with kinds {STRUCTURE_CONFIDENCE_KINDS}")
        tp = mp.parent / str(man["table"]["file"])
        if sha256_file(tp) != str(man["table"]["sha256"]):
            raise RuntimeError(f"Confidence table {tp.name} does not match the SHA-256 its manifest records")
        rows = np.memmap(tp, dtype=CONFIDENCE_TABLE_DTYPE, mode="r")  # pages from disk: only key64 and kinds in memory
        tags = sorted({str(t).strip().lower() for t in source_tags if str(t).strip()})
        if not tags:
            raise ValueError("a confidence table needs the source tags whose chains it covers")
        sha = rows["seq_sha256"]
        # the big-endian prefix as native uint64 (same values, same order): `np.searchsorted` copies a byte-swapped
        # array whole on every call, which in every reading thread at once cost a table-sized copy per lookup
        key64 = np.ascontiguousarray(sha[:, :8]).view(">u8").ravel().astype(np.uint64)
        if key64.size > 1 and not bool(np.all(key64[1:] >= key64[:-1])):
            raise RuntimeError(f"Confidence table {tp.name} is not sorted by sequence hash")
        provenance = {
            "manifest": mp.name,
            "manifest_sha256": m_digest,
            "table_sha256": str(man["table"]["sha256"]),
            "n_rows": int(key64.size),
            "source_tags": tags,
            # what the table's builder recorded about the release it joined (entry counts per kind, the cluster
            # flag coding and how the release's member counts disagree with its member lists), carried into the index
            "release_facts": {k: man[k] for k in ("afdb50_entries", "coverage", "cluster_flags", "kind_meaning") if k in man},
        }
        code = rows["kind"].astype(np.int8) - 1
        return cls(sha, key64, code, rows["plddt"], frozenset(tags), provenance)

    def lookup(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Kind code (-1: absent) and pLDDT (NaN: absent) for each (N, 32) sequence hash."""
        q = np.ascontiguousarray(queries, dtype=np.uint8)
        q64 = np.ascontiguousarray(q[:, :8]).view(">u8").ravel().astype(np.uint64)
        lo = np.searchsorted(self.key64, q64, side="left")
        hi = np.searchsorted(self.key64, q64, side="right")
        hit = np.full(q.shape[0], -1, dtype=np.int64)
        single = np.flatnonzero(hi - lo == 1)
        same = np.all(self.seq_sha256[lo[single]] == q[single], axis=1)
        hit[single[same]] = lo[single[same]]
        for j in np.flatnonzero(hi - lo > 1):  # rows sharing a 64-bit prefix are compared in full
            for t in range(int(lo[j]), int(hi[j])):
                if np.array_equal(self.seq_sha256[t], q[j]):
                    hit[j] = t
                    break
        found = hit >= 0
        code = np.full(q.shape[0], -1, dtype=np.int8)
        val = np.full(q.shape[0], np.nan, dtype=np.float32)
        code[found] = self.kind_code[hit[found]]
        val[found] = self.plddt[hit[found]]
        return code, val


def _structure_confidence_filter(
    min_plddt: float | None,
    null_confidence: str | None,
    table: StructureConfidenceTable | None = None,
    drop_kinds: Sequence[str] = (),
) -> dict[str, Any]:
    """Index-time pLDDT threshold for predicted chains, recorded in the index.

    Experimental chains carry no confidence and are never filtered. A threshold must state whether predicted chains
    with a null confidence are kept or dropped; without a threshold every chain is kept. A confidence table supplies
    the value of chains of its source tags that store none of their own; chains whose value is of a kind in
    `drop_kinds` (not `exact`) are dropped whatever the value.
    """
    drop = sorted(set(drop_kinds))
    if not set(drop) <= set(STRUCTURE_CONFIDENCE_KINDS[1:]):
        raise ValueError(f"drop_confidence_kinds {drop} not among {STRUCTURE_CONFIDENCE_KINDS[1:]}")
    if min_plddt is None:
        if null_confidence is not None or table is not None or drop:
            raise ValueError(
                "null_confidence, a confidence table and dropped confidence kinds are only meaningful together with "
                "min_plddt"
            )
        return {"min_plddt": None, "null_confidence": "keep", "applies_to": "predicted", "dropped_confidence_kinds": []}
    if null_confidence not in ("keep", "drop"):
        raise ValueError(f"min_plddt={min_plddt} needs null_confidence='keep' or 'drop', got {null_confidence!r}")
    out = {
        "min_plddt": float(min_plddt),
        "null_confidence": null_confidence,
        "applies_to": "predicted",
        "dropped_confidence_kinds": drop,
    }
    if table is not None:
        out["confidence_table"] = dict(table.provenance)
    return out


def _confidence_table_gate(
    table: StructureConfidenceTable,
    counts_by_tag: Mapping[str, Mapping[str, Mapping[str, int]]],
    s3d_entries: Sequence[Mapping[str, Any]],
    *,
    min_matched_fraction: float,
    min_active_chains: int,
) -> dict[str, Any]:
    """Print the table's coverage of the chains of its source tags; fail before the index is sealed if fewer than
    `min_matched_fraction` of them have a value or fewer than `min_active_chains` stay active after dedup."""
    tot = _new_confidence_counts()
    for tag in table.source_tags:
        _add_confidence_counts(tot, counts_by_tag.get(tag, {}))
    report = {
        "source_tags": sorted(table.source_tags),
        "n_chains": sum(n for rec in tot.values() for n in rec.values()),  # past the shields, before dedup
        "n_matched_exact": sum(tot["exact"].values()),  # a chain's own stored value counts as exact
        "n_matched_cluster_average": sum(tot["cluster_average"].values()),
        "n_matched_cluster_average_unreconciled": sum(tot["cluster_average_unreconciled"].values()),
        "n_unmatched": sum(tot["null"].values()),
        "n_kept_at_threshold": sum(rec["kept"] for rec in tot.values()),
        "n_active_after_dedup": sum(int(e["n_chains_active"]) for e in s3d_entries if e["source_tag"] in table.source_tags),
        "min_matched_fraction": float(min_matched_fraction),
        "min_active_chains": int(min_active_chains),
    }
    line = json.dumps(report, sort_keys=True)
    print(f"structure confidence table coverage: {line}", flush=True)
    matched = report["n_chains"] - report["n_unmatched"]
    if not report["n_chains"] or matched < min_matched_fraction * report["n_chains"] or (
        report["n_active_after_dedup"] < min_active_chains
    ):
        raise RuntimeError(f"Structure confidence gate failed, index not sealed: {line}")
    return report


def _new_confidence_counts() -> dict[str, dict[str, int]]:
    return {k: {"kept": 0, "dropped": 0} for k in STRUCTURE_CONFIDENCE_COUNT_KINDS}


def _add_confidence_counts(acc: dict[str, dict[str, int]], add: Mapping[str, Mapping[str, int]]) -> None:
    for k, rec in add.items():
        for verdict, n in rec.items():
            acc[k][verdict] += int(n)


def _struct3d_duplicate_mask(
    keys: np.ndarray,
    candidate: np.ndarray,
    shard_starts: np.ndarray,
    sha_paths: Sequence[Path],
) -> np.ndarray:
    """Mark every candidate chain whose sequence hash an earlier candidate (lower global index) already has.

    `keys` holds the first 8 bytes of each chain's 32-byte hash, global over shards in index order (it may be paged from
    scratch). First occurrences are found per 64-way radix bucket of the key (resident memory about 4 bytes per chain
    besides the buckets), and every key match is confirmed on
    the full 32 bytes, read back from the shards (`sha_paths`, chain `g` lives in shard `searchsorted(shard_starts, g)`);
    two distinct hashes sharing a key would make 8 bytes too few, which raises rather than dropping a distinct chain.
    """
    dup = np.zeros(keys.size, dtype=bool)
    first_of = np.empty(0, dtype=np.int64)
    dup_idx = np.empty(0, dtype=np.int64)
    low = np.empty(keys.size, dtype=np.uint8)
    for c0 in range(0, keys.size, 1 << 24):
        low[c0 : c0 + (1 << 24)] = keys[c0 : c0 + (1 << 24)] & np.uint64(63)
    for b in range(64):
        idx = np.flatnonzero(candidate & (low == np.uint64(b)))
        if idx.size < 2:
            continue
        _, first, inverse = np.unique(keys[idx], return_index=True, return_inverse=True)
        later = np.ones(idx.size, dtype=bool)
        later[first] = False
        if later.any():
            dup_idx = np.concatenate([dup_idx, idx[later]])
            first_of = np.concatenate([first_of, idx[first[inverse.ravel()[later]]]])
    if dup_idx.size:
        both = np.concatenate([dup_idx, first_of])
        digests = np.empty((both.size, 32), dtype=np.uint8)
        shard_of = np.searchsorted(shard_starts, both, side="right") - 1
        ks = np.unique(shard_of).tolist()
        read_sha = lambda k: np.fromfile(sha_paths[k], dtype=np.uint8).reshape(-1, 32)  # noqa: E731
        for k, mm in zip(ks, _ordered_map(read_sha, ks)):
            at = np.flatnonzero(shard_of == k)
            digests[at] = mm[both[at] - shard_starts[k]]
        if not np.array_equal(digests[: dup_idx.size], digests[dup_idx.size :]):
            raise RuntimeError("Distinct 3D sequence hashes share their first 8 bytes; structure dedup needs a wider key")
        dup[dup_idx] = True
    return dup


def _index_struct3d_shards_stream(
    shard_specs: Sequence[tuple[Path, str, str, dict[str, Any], str]],
    *,
    megacorpus_root: Path,
    deduplicate_struct3d: bool,
    seen_shard_ids: dict[str, str],
    allow_skip_duplicate_shard_id: bool,
    sidecar_dir: Path | None,
    index_base_dir: Path | None,
    dedup_log: dict[str, Any],
    shield_drops: Mapping[str, Sequence[int]] | None = None,
    confidence_filter: Mapping[str, Any] | None = None,
    confidence_table: StructureConfidenceTable | None = None,
    confidence_counts: dict[str, dict[str, dict[str, int]]] | None = None,
) -> tuple[list[dict[str, Any]], list[int], list[int]]:
    """Index sealed 3D shards; `confidence_counts` accumulates, per source tag, predicted chains past the shields (before dedup) by
    confidence kind and filter verdict, including shards the filter empties.

    Chains a shield or the confidence filter drops never act as dedup survivors; among the rest, the first chain in
    shard order with a given sequence hash is kept (`_struct3d_duplicate_mask`). Per-chain state is held in flat arrays
    of a few bytes per chain, the 8-byte dedup keys paged from local scratch, so 10^8 chains index within a few GiB."""
    conf_filter = confidence_filter or _structure_confidence_filter(None, None)
    pseudo_ids = struct3d_pseudo_family_ids()
    shards: list[tuple[Path, str, str, dict[str, Any], str, str, int]] = []  # spec, structure kind, first chain
    pre_parts: list[np.ndarray] = []  # per chain: 0 candidate, 1 shield drop, 2 confidence drop
    null_parts: list[np.ndarray] = []
    key_file = tempfile.TemporaryFile(prefix="infosd_index_")  # dedup keys in chain order, unlinked scratch
    sha_paths: list[Path] = []
    n_chains = 0

    def read_chains(
        spec: tuple[Path, str, str, dict[str, Any], str],
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None:
        # a shard's sequence hashes and, for predicted chains, pLDDT and confidence kind codes (own value: exact)
        s_dir, _, _, doc, _ = spec
        n_raw = int(doc["n_chains"])
        if n_raw == 0:
            return None
        files_map = doc["files"]
        sha_mat = np.fromfile(s_dir / str(files_map["seq_sha256"]["file"]), dtype=np.uint8)
        if sha_mat.size != n_raw * 32:
            raise RuntimeError(f"seq_sha256 of {s_dir} holds {sha_mat.size} bytes, its manifest {n_raw} chains")
        sha_mat = sha_mat.reshape(n_raw, 32)
        if struct3d_structure_kind(doc) != "predicted":
            return sha_mat, None, None
        plddt16 = np.fromfile(s_dir / str(files_map["mean_plddt"]["file"]), dtype=np.float16)
        if plddt16.size != n_raw:
            raise RuntimeError(f"mean_plddt of {s_dir} holds {plddt16.size} values, its manifest {n_raw} chains")
        plddt = plddt16.astype(np.float32)
        conf_code = np.where(np.isnan(plddt), -1, 0).astype(np.int8)  # a stored value of its own is exact
        if confidence_table is not None and str(doc.get("source_tag", "")) in confidence_table.source_tags:
            own_null = np.flatnonzero(np.isnan(plddt))
            if own_null.size:
                conf_code[own_null], plddt[own_null] = confidence_table.lookup(sha_mat[own_null])
        return sha_mat, plddt, conf_code

    for (s_dir, origin_track, corpus_track, doc, m_sha), chains in zip(
        shard_specs, _ordered_map(read_chains, shard_specs)
    ):
        shard_id = str(doc["shard_id"])
        if shard_id in seen_shard_ids:
            prev_sha = seen_shard_ids[shard_id]
            if not allow_skip_duplicate_shard_id and prev_sha != m_sha:
                raise RuntimeError(
                    f"Conflicting duplicate struct3d shard_id={shard_id!r} with distinct manifest SHA-256"
                )
            dedup_log["skipped_duplicate_struct3d_shard_ids"].append(shard_id)
            continue
        seen_shard_ids[shard_id] = m_sha

        n_raw = int(doc["n_chains"])
        if n_raw == 0:
            dedup_log["skipped_empty_struct3d_shard_ids"].append(shard_id)
            continue

        assert chains is not None
        sha_mat, plddt, conf_code = chains
        sha_p = s_dir / str(doc["files"]["seq_sha256"]["file"])
        pre = np.zeros(n_raw, dtype=np.int8)
        pre[np.asarray(sorted({int(i) for i in (shield_drops or {}).get(shard_id, ())}), dtype=np.int64)] = 1
        kind = struct3d_structure_kind(doc)
        conf_null = np.ones(n_raw, dtype=bool)
        if kind == "predicted":
            assert plddt is not None and conf_code is not None
            conf_null = np.isnan(plddt)
            conf_bad = np.zeros(n_raw, dtype=bool)
            if conf_filter["min_plddt"] is not None:
                below = ~conf_null & (plddt < float(conf_filter["min_plddt"]))
                conf_bad = below | conf_null if conf_filter["null_confidence"] == "drop" else below
                dropped_codes = [STRUCTURE_CONFIDENCE_KINDS.index(k) for k in conf_filter["dropped_confidence_kinds"]]
                conf_bad |= np.isin(conf_code, dropped_codes)
                pre[conf_bad & (pre == 0)] = 2
            screened = pre != 1
            conf_counts: dict[str, dict[str, int]] = {
                k: {
                    "kept": int(np.sum(screened & (conf_code == c) & ~conf_bad)),
                    "dropped": int(np.sum(screened & (conf_code == c) & conf_bad)),
                }
                for c, k in enumerate(STRUCTURE_CONFIDENCE_KINDS)
            }
            conf_counts["null"] = {
                "kept": int(np.sum(screened & (conf_code < 0) & ~conf_bad)),
                "dropped": int(np.sum(screened & (conf_code < 0) & conf_bad)),
            }
            if confidence_counts is not None:
                tag_counts = confidence_counts.setdefault(str(doc.get("source_tag", "")), _new_confidence_counts())
                _add_confidence_counts(tag_counts, conf_counts)
        if deduplicate_struct3d:
            key_file.write(np.ascontiguousarray(sha_mat[:, :8]).view(">u8").ravel().astype(np.uint64).tobytes())
        shards.append((s_dir, origin_track, corpus_track, doc, m_sha, kind, n_chains))
        pre_parts.append(pre)
        null_parts.append(conf_null)
        sha_paths.append(sha_p)
        n_chains += n_raw

    pre_all = np.concatenate(pre_parts) if pre_parts else np.empty(0, dtype=np.int8)
    del pre_parts
    null_all = np.concatenate(null_parts) if null_parts else np.empty(0, dtype=bool)
    del null_parts
    if deduplicate_struct3d and shards:
        key_file.flush()
        keys = np.memmap(key_file, dtype=np.uint64, mode="r", shape=(n_chains,))
        dup_all = _struct3d_duplicate_mask(
            keys, pre_all == 0, np.asarray([s[6] for s in shards], dtype=np.int64), sha_paths
        )
        del keys
    else:
        dup_all = np.zeros(n_chains, dtype=bool)
    key_file.close()

    def read_active(
        shard: tuple[Path, str, str, dict[str, Any], str, str, int],
    ) -> tuple[int, int, dict[str, Any]] | None:
        # active residues, active chains with an accession-prefix family and the dropped-index record of a shard
        # with active chains (its sidecar written here when large); counters and offsets are kept in order below
        s_dir, _, _, doc, _, _, c0 = shard
        n_raw = int(doc["n_chains"])
        active = (pre_all[c0 : c0 + n_raw] == 0) & ~dup_all[c0 : c0 + n_raw]
        if not active.any():
            return None
        offs = np.memmap(s_dir / str(doc["files"]["offsets"]["file"]), dtype=np.int64, mode="r", shape=(n_raw + 1,))
        active_residues = int(np.diff(offs)[active].sum())
        fam = np.memmap(s_dir / str(doc["files"]["family_id"]["file"]), dtype=np.uint32, mode="r", shape=(n_raw,))
        n_pseudo_family = int(np.sum(_in_sorted(np.asarray(fam), pseudo_ids) & active))
        drop_meta = _persist_dropped_indices(
            np.flatnonzero(~active).tolist(),
            shard_id=str(doc["shard_id"]),
            sidecar_dir=sidecar_dir,
            index_base_dir=index_base_dir,
        )
        return active_residues, n_pseudo_family, drop_meta

    entries: list[dict[str, Any]] = []
    sample_offsets: list[int] = [0]
    residue_offsets: list[int] = [0]
    for (s_dir, origin_track, corpus_track, doc, m_sha, kind, c0), tail in zip(shards, _ordered_map(read_active, shards)):
        shard_id = str(doc["shard_id"])
        n_raw = int(doc["n_chains"])
        pre, dup = pre_all[c0 : c0 + n_raw], dup_all[c0 : c0 + n_raw]
        active = (pre == 0) & ~dup
        n_shield, n_conf, n_dedup = int(np.sum(pre == 1)), int(np.sum(pre == 2)), int(dup.sum())
        n_active = int(active.sum())
        dedup_log["n_duplicate_struct3d_dropped"] += n_dedup
        dedup_log["n_shield_delta_struct3d_dropped"] = dedup_log.get("n_shield_delta_struct3d_dropped", 0) + n_shield
        dedup_log["n_confidence_struct3d_dropped"] = dedup_log.get("n_confidence_struct3d_dropped", 0) + n_conf
        if n_active <= 0:
            dedup_log["fully_redundant_struct3d_shard_ids"].append(shard_id)
            continue
        assert tail is not None
        active_residues, n_pseudo_family, drop_meta = tail

        s_start = sample_offsets[-1]
        s_end = s_start + n_active
        r_start = residue_offsets[-1]
        r_end = r_start + active_residues
        sample_offsets.append(s_end)
        residue_offsets.append(r_end)

        entries.append(
            {
                "shard_index": len(entries),
                "shard_id": shard_id,
                "rel_path": _portable_relpath(s_dir, megacorpus_root),
                "origin_track": origin_track,
                "corpus_track": corpus_track,
                "source_tag": str(doc.get("source_tag", "")),
                "is_ca_reconstructed": bool(doc.get("is_ca_reconstructed", False)),
                "structure_kind": kind,
                "mean_plddt_avg": doc.get("mean_plddt_avg") if kind == "predicted" else None,
                "n_chains_confidence_null_active": int(np.sum(null_all[c0 : c0 + n_raw] & active)),
                "n_chains_pseudo_family_active": n_pseudo_family,
                "n_chains_dropped_confidence": n_conf,
                "manifest_sha256": m_sha,
                "training_files": shard_training_files(doc),
                "n_chains_raw": n_raw,
                "n_chains_active": n_active,
                "n_chains_dropped_dedup": n_dedup,
                "n_chains_dropped_shield_delta": n_shield,
                "total_residues_raw": int(doc["total_residues"]),
                "total_residues_active": active_residues,
                "sample_start": s_start,
                "sample_end": s_end,
                "residue_start": r_start,
                "residue_end": r_end,
                **drop_meta,
            }
        )

    return entries, sample_offsets, residue_offsets


def _assemble_index_payload(
    *,
    schema: str,
    track_id: str,
    seq_entries: list[dict[str, Any]],
    seq_sample_offsets: list[int],
    seq_token_offsets: list[int],
    s3d_entries: list[dict[str, Any]],
    s3d_sample_offsets: list[int],
    s3d_residue_offsets: list[int],
    dedup_log: dict[str, Any],
    verify_binary_sha256: bool,
    shield_certification: Mapping[str, Any] | None = None,
    structure_confidence_filter: Mapping[str, Any] | None = None,
    source_clusters: Mapping[str, Any] | None = None,
    confidence_counts: Mapping[str, Mapping[str, Mapping[str, int]]] | None = None,
) -> dict[str, Any]:
    base_seq_toks = sum(int(e["total_tokens_active"]) for e in seq_entries if e["origin_track"] == ORIGIN_TRACK_A_BASE)
    comp_seq_toks = sum(
        int(e["total_tokens_active"]) for e in seq_entries if e["origin_track"] == ORIGIN_TRACK_B_COMPLEMENT
    )
    base_seqs = sum(int(e["n_sequences_active"]) for e in seq_entries if e["origin_track"] == ORIGIN_TRACK_A_BASE)
    comp_seqs = sum(int(e["n_sequences_active"]) for e in seq_entries if e["origin_track"] == ORIGIN_TRACK_B_COMPLEMENT)

    base_3d = sum(int(e["n_chains_active"]) for e in s3d_entries if e["origin_track"] == ORIGIN_TRACK_A_BASE)
    comp_3d = sum(int(e["n_chains_active"]) for e in s3d_entries if e["origin_track"] == ORIGIN_TRACK_B_COMPLEMENT)
    base_3d_res = sum(int(e["total_residues_active"]) for e in s3d_entries if e["origin_track"] == ORIGIN_TRACK_A_BASE)
    comp_3d_res = sum(
        int(e["total_residues_active"]) for e in s3d_entries if e["origin_track"] == ORIGIN_TRACK_B_COMPLEMENT
    )

    total_seq_tokens = base_seq_toks + comp_seq_toks
    total_sequences = base_seqs + comp_seqs
    total_3d_chains = base_3d + comp_3d
    total_3d_residues = base_3d_res + comp_3d_res

    seq_by_tag: dict[str, dict[str, Any]] = {}
    for e in seq_entries:
        stag = str(e.get("source_tag") or "unspecified")
        rec = seq_by_tag.setdefault(
            stag,
            {
                "n_shards": 0,
                "n_sequences_raw": 0,
                "n_sequences_dropped_shield_delta": 0,
                "n_sequences_dropped_dedup": 0,
                "n_sequences_active": 0,
                "total_tokens_active": 0,
                "origin_tracks": set(),
            },
        )
        rec["n_shards"] += 1
        rec["sampling_component"] = str(e["sampling_component"])
        rec["family_ids"] = family_ids_description(stag)
        rec["n_sequences_raw"] += int(e["n_sequences_raw"])
        rec["n_sequences_dropped_shield_delta"] += int(e.get("n_sequences_dropped_shield_delta", 0))
        rec["n_sequences_dropped_dedup"] += int(e["n_sequences_dropped_dedup"])
        rec["n_sequences_active"] += int(e["n_sequences_active"])
        rec["total_tokens_active"] += int(e["total_tokens_active"])
        rec["origin_tracks"].add(str(e["origin_track"]))
    for rec in seq_by_tag.values():
        rec["origin_tracks"] = sorted(rec["origin_tracks"])
    for kind, summ in (source_clusters or {}).items():
        for stag, n_clusters in summ["by_source_tag"].items():
            seq_by_tag[stag]["source_cluster_kind"] = kind
            seq_by_tag[stag]["n_source_clusters_active"] = int(n_clusters)

    s3d_by_tag: dict[str, dict[str, Any]] = {}
    for e in s3d_entries:
        stag = str(e.get("source_tag") or "unspecified")
        rec = s3d_by_tag.setdefault(
            stag,
            {
                "n_shards": 0,
                "n_chains_raw": 0,
                "n_chains_dropped_shield_delta": 0,
                "n_chains_dropped_confidence": 0,
                "n_chains_dropped_dedup": 0,
                "n_chains_active": 0,
                "n_chains_confidence_null_active": 0,
                "n_chains_pseudo_family_active": 0,
                "total_residues_active": 0,
                "origin_tracks": set(),
            },
        )
        rec["n_shards"] += 1
        rec["n_chains_raw"] += int(e["n_chains_raw"])
        rec["n_chains_dropped_shield_delta"] += int(e.get("n_chains_dropped_shield_delta", 0))
        rec["n_chains_dropped_confidence"] += int(e.get("n_chains_dropped_confidence", 0))
        rec["n_chains_dropped_dedup"] += int(e["n_chains_dropped_dedup"])
        rec["n_chains_active"] += int(e["n_chains_active"])
        rec["n_chains_confidence_null_active"] += int(e.get("n_chains_confidence_null_active", 0))
        rec["n_chains_pseudo_family_active"] += int(e["n_chains_pseudo_family_active"])
        rec["family_ids"] = STRUCT3D_PSEUDO_FAMILY_IDS
        rec["total_residues_active"] += int(e["total_residues_active"])
        rec["origin_tracks"].add(str(e["origin_track"]))
    for rec in s3d_by_tag.values():
        rec["origin_tracks"] = sorted(rec["origin_tracks"])
    conf_total = _new_confidence_counts()
    for tag_counts in (confidence_counts or {}).values():
        _add_confidence_counts(conf_total, tag_counts)

    by_source_tag = {
        "sequences": dict(sorted(seq_by_tag.items())),
        "structures_3d": dict(sorted(s3d_by_tag.items())),
    }

    composition = {
        "track_a_base_tokens": int(base_seq_toks),
        "track_b_homolog_complement_tokens": int(comp_seq_toks),
        "track_a_base_sequences": int(base_seqs),
        "track_b_homolog_complement_sequences": int(comp_seqs),
        "track_a_base_structures_3d": int(base_3d),
        "track_b_homolog_complement_structures_3d": int(comp_3d),
        "track_a_base_residues_3d": int(base_3d_res),
        "track_b_homolog_complement_residues_3d": int(comp_3d_res),
        "by_source_tag": by_source_tag,
        # distinct source-defined clusters (e.g. BFD MSA entries) among active sequences, after shields and dedup
        "source_clusters": dict(source_clusters or {}),
    }
    metagenomic = any(_source_tag_matches(t, pat) for t in seq_by_tag for pat in METAGENOMIC_REDUNDANCY_SOURCES)
    known_limitations = [METAGENOMIC_REDUNDANCY_LIMITATION] if metagenomic else []
    if s3d_by_tag:
        known_limitations.append(STRUCT3D_FAMILY_COUNT_LIMITATION)

    payload = {
        "schema": schema,
        "track_id": track_id,
        "created_utc": _now_utc(),
        "zero_copy": True,
        "binary_sha256_verified": bool(verify_binary_sha256),
        "total_sequence_tokens": int(total_seq_tokens),
        "total_sequences": int(total_sequences),
        "total_structures_3d": int(total_3d_chains),
        "total_residues_3d": int(total_3d_residues),
        "total_combined_tokens": int(total_seq_tokens + total_3d_residues),
        **composition,
        "composition": composition,
        "known_limitations": known_limitations,
        "shard_offsets": {
            "seq_sample_offsets": [int(x) for x in seq_sample_offsets],
            "seq_token_offsets": [int(x) for x in seq_token_offsets],
            "struct3d_sample_offsets": [int(x) for x in s3d_sample_offsets],
            "struct3d_residue_offsets": [int(x) for x in s3d_residue_offsets],
        },
        "deduplication_summary": dedup_log,
        "shield_certification": dict(shield_certification) if shield_certification is not None else None,
        "structure_confidence_filter": {
            **(structure_confidence_filter or _structure_confidence_filter(None, None)),
            # predicted chains past the shields, before cross-shard dedup: confidence kind x filter verdict
            "chains_by_kind": conf_total,
            "chains_by_kind_by_source_tag": dict(sorted((confidence_counts or {}).items())),
        },
        "seq_shards": seq_entries,
        "struct3d_shards": s3d_entries,
    }
    assert_no_forbidden_infra_strings(payload, label=f"{track_id}_index")
    return payload


def _source_tag_matches(tag: str, pattern: str) -> bool:
    """Exact source-tag match; a trailing `*` makes the pattern an explicit prefix (e.g. `uniref*`)."""
    pat = pattern.strip().lower()
    return tag.startswith(pat[:-1]) if pat.endswith("*") else tag == pat


def _source_tag_allowed(
    source_tag: str,
    *,
    include_source_tags: Sequence[str] | None = None,
    exclude_source_tags: Sequence[str] | None = None,
) -> bool:
    tag = str(source_tag or "").strip().lower()
    inc = [s for s in (include_source_tags or ()) if s and s.strip()]
    if inc and not any(_source_tag_matches(tag, pat) for pat in inc):
        return False
    exc = [s for s in (exclude_source_tags or ()) if s and s.strip()]
    return not any(_source_tag_matches(tag, pat) for pat in exc)


def _source_tag_selection(
    include_source_tags: Sequence[str] | None,
    exclude_source_tags: Sequence[str] | None,
    excluded: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> dict[str, Any]:
    """The tag toggles of a build and what they left out, by modality and tag (shards, items, tokens or residues)."""
    return {
        "include_source_tags": [str(t) for t in include_source_tags or ()],
        "exclude_source_tags": [str(t) for t in exclude_source_tags or ()],
        "excluded_by_modality_and_tag": {m: dict(sorted(t.items())) for m, t in sorted(excluded.items())},
    }


class _ShardListing:
    """Restricts discovered shard directories to an explicit list of `rel_path`s, all of which must exist; listed
    shards under `other_track_dirs` (top-level directories only the other track reads) are that track's to check."""

    def __init__(self, root: Path, rel_paths: Sequence[str] | None, other_track_dirs: Sequence[str] = ()) -> None:
        if rel_paths is not None and len(set(rel_paths)) != len(rel_paths):
            raise ValueError("shard_rel_paths names a shard more than once")
        self.root, self.found = root, set()
        self.wanted = None if rel_paths is None else {r for r in rel_paths if Path(r).parts[0] not in other_track_dirs}

    def __call__(self, dirs: Sequence[Path]) -> list[Path]:
        if self.wanted is None:
            return list(dirs)
        out = [d for d in dirs if _portable_relpath(d, self.root) in self.wanted]
        self.found.update(_portable_relpath(d, self.root) for d in out)
        return out

    def check_complete(self) -> None:
        missing = sorted((self.wanted or set()) - self.found)
        if missing:
            raise RuntimeError(f"{len(missing)} listed shards are not in the corpus, e.g. {missing[:3]}")


def _record_excluded_shard(excluded: dict[str, dict[str, dict[str, int]]], modality: str, doc: Mapping[str, Any]) -> None:
    """Count a shard the tag toggles leave out, so the index states by tag what it does not hold."""
    n_key, t_key = ("n_chains", "total_residues") if modality == "struct3d" else ("n_sequences", "total_tokens")
    rec = excluded.setdefault(modality, {}).setdefault(
        str(doc.get("source_tag", "")), {"n_shards": 0, "n_items": 0, "n_tokens": 0}
    )
    rec["n_shards"] += 1
    rec["n_items"] += int(doc.get(n_key, 0))
    rec["n_tokens"] += int(doc.get(t_key, 0))


# The manifest fields an index build reads once a shard is validated and its shields applied (and, of each file
# entry, its name, size and digest). The rest, the shield provenance above all, is released: it is about half of a
# parsed manifest, and a build holds every selected shard's manifest until its index is assembled.
_INDEXED_MANIFEST_FIELDS: tuple[str, ...] = (
    "schema",
    "shard_id",
    "source_tag",
    "n_sequences",
    "n_dark_sequences",
    "total_tokens",
    "source_cluster_kind",
    "n_chains",
    "total_residues",
    "structure_kind",
    "mean_plddt_avg",
    "is_ca_reconstructed",
    "n_ca_reconstructed_chains",
)
_INDEXED_FILE_FIELDS: tuple[str, ...] = ("file", "size_bytes", "sha256")


def _indexed_manifest_fields(doc: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a validated shard manifest an index build reads; a field the manifest lacks stays absent."""
    out = {k: doc[k] for k in _INDEXED_MANIFEST_FIELDS if k in doc}
    out["files"] = {
        str(name): {k: f[k] for k in _INDEXED_FILE_FIELDS if k in f} for name, f in dict(doc["files"]).items()
    }
    return out


def _collect_shard_specs(
    shard_dirs: Sequence[Path],
    *,
    modality: str,
    origin_track: str,
    verify_binary_sha256: bool,
    include_source_tags: Sequence[str] | None,
    exclude_source_tags: Sequence[str] | None,
    lineage: ShieldLineage | None,
    require_delta_screen: bool,
    receipts_root: Path | None,
    certify_layer1_only: bool,
    cert: dict[str, Any],
    shield_drops: dict[str, list[int]],
    excluded: dict[str, dict[str, dict[str, int]]],
) -> list[tuple[Path, dict[str, Any], str]]:
    """Validate selected shards (tag toggles first, the left-out ones counted in `excluded`), gate them on shield
    provenance, and collect shield drops."""
    is_base = origin_track == ORIGIN_TRACK_A_BASE
    validator = validate_track_a_zero_leakage_shard if is_base else validate_open_complement_shard

    def read_one(d: Path) -> tuple[dict[str, Any], tuple[dict[str, Any], str, list[int], dict[str, Any]] | None]:
        # reads and checks only; `cert`, `shield_drops` and `excluded` are updated in shard order below
        peek = json.loads(_locate_shard_manifest_path(d).read_text(encoding="utf-8"))
        if not _source_tag_allowed(
            str(peek.get("source_tag", "")), include_source_tags=include_source_tags, exclude_source_tags=exclude_source_tags
        ):
            return peek, None
        doc, m_sha = validator(d, modality=modality, verify_binary_sha256=verify_binary_sha256)
        shard_cert = _new_shield_certification(lineage)
        drops: list[int] = []
        if lineage is not None:
            drops = _apply_shield_lineage(
                d,
                doc,
                m_sha,
                modality=modality,
                lineage=lineage,
                require_delta_screen=require_delta_screen and is_base,
                receipts_root=receipts_root,
                certify_layer1_only=certify_layer1_only,
                cert=shard_cert,
            )
        return peek, (_indexed_manifest_fields(doc), m_sha, drops, shard_cert)

    out: list[tuple[Path, dict[str, Any], str]] = []
    for d, (peek, read) in zip(shard_dirs, _ordered_map(read_one, shard_dirs)):
        if read is None:
            _record_excluded_shard(excluded, modality, peek)
            continue
        doc, m_sha, drops, shard_cert = read
        for key in ("n_shards_current_shield", "n_shards_predecessor_shield", "n_items_evicted_delta_layer1_exact"):
            cert[key] += shard_cert[key]
        for d_id, counts in shard_cert["by_delta_id"].items():
            acc = cert["by_delta_id"].setdefault(d_id, {k: 0 for k in counts})
            for k, v in counts.items():
                acc[k] += v
        if drops:
            shield_drops[str(doc["shard_id"])] = drops
        out.append((d, doc, m_sha))
    return out


def _new_dedup_log() -> dict[str, Any]:
    return {
        "skipped_duplicate_seq_shard_ids": [],
        "skipped_duplicate_struct3d_shard_ids": [],
        "skipped_empty_seq_shard_ids": [],
        "skipped_empty_struct3d_shard_ids": [],
        "fully_redundant_seq_shard_ids": [],
        "fully_redundant_struct3d_shard_ids": [],
        "n_duplicate_sequences_dropped": 0,
        "n_duplicate_struct3d_dropped": 0,
    }


def build_track_a_zero_leakage_index(
    megacorpus_root: Path | str,
    *,
    output_path: Path | str | None = None,
    shield_dir: Path | str | None = None,
    verify_binary_sha256: bool = True,
    deduplicate_sequences: bool = True,
    deduplicate_struct3d: bool = True,
    require_nonempty: bool = False,
    include_source_tags: Sequence[str] | None = None,
    exclude_source_tags: Sequence[str] | None = None,
    delta_receipts_root: Path | str | None = None,
    certify_delta_layer1_only: bool = False,
    min_plddt: float | None = None,
    null_confidence: str | None = None,
    shard_rel_paths: Sequence[str] | None = None,
    confidence_table: Path | str | None = None,
    confidence_table_source_tags: Sequence[str] = (),
    drop_confidence_kinds: Sequence[str] = (),
    confidence_gate_min_matched_fraction: float = 0.5,
    confidence_gate_min_active_chains: int = 2_000_000,
) -> dict[str, Any]:
    """Build Track A (`track_a_zero_leakage`) zero-copy Stage-3 index over `seq_shards/` + `struct3d_shards/`.

    `shard_rel_paths`, when given, restricts the index to exactly those shards (on top of the tag toggles). A
    `confidence_table` must clear `_confidence_table_gate` before the index is written.
    With `shield_dir`, every shard is gated on its shield provenance (`_apply_shield_lineage`): shards sealed against
    an older recorded shield get Layer-1 exact eviction of the newer targets plus their delta-screen receipts
    (default `<root>/shield_delta_screens/`), or explicit Layer-1-only certification recorded in the payload.
    """
    root = Path(megacorpus_root).resolve()
    if _path_looks_like_open_complement(root):
        raise RuntimeError(f"Track A megacorpus_root cannot be an open-complement directory: {root}")
    listed = _ShardListing(root, shard_rel_paths, (SEQ_COMPLEMENT_DIRNAME, STRUCT3D_COMPLEMENT_DIRNAME))

    conf_table = (
        StructureConfidenceTable.load(confidence_table, confidence_table_source_tags)
        if confidence_table is not None
        else None
    )
    conf_filter = _structure_confidence_filter(min_plddt, null_confidence, conf_table, drop_confidence_kinds)
    conf_counts_by_tag: dict[str, dict[str, dict[str, int]]] = {}
    lineage = load_shield_lineage(Path(shield_dir)) if shield_dir is not None else None
    receipts_root = Path(delta_receipts_root) if delta_receipts_root is not None else root / SHIELD_DELTA_RECEIPTS_DIRNAME
    cert = _new_shield_certification(lineage)
    shield_drops: dict[str, list[int]] = {}
    excluded: dict[str, dict[str, dict[str, int]]] = {}
    common = {
        "verify_binary_sha256": verify_binary_sha256,
        "include_source_tags": include_source_tags,
        "exclude_source_tags": exclude_source_tags,
        "lineage": lineage,
        "require_delta_screen": True,
        "receipts_root": receipts_root,
        "certify_layer1_only": certify_delta_layer1_only,
        "cert": cert,
        "shield_drops": shield_drops,
        "excluded": excluded,
    }

    seq_specs = [
        (d, ORIGIN_TRACK_A_BASE, CORPUS_TRACK_ZERO_LEAKAGE, doc, m_sha)
        for d, doc, m_sha in _collect_shard_specs(
            listed(_discover_shard_subdirs(root / SEQ_BASE_DIRNAME)),
            modality="sequence",
            origin_track=ORIGIN_TRACK_A_BASE,
            **common,
        )
    ]
    raw_3d = sorted(
        (
            (_struct3d_dedup_priority(d, doc3), d, doc3, m_sha3)
            for d, doc3, m_sha3 in _collect_shard_specs(
                listed(_discover_shard_subdirs(root / STRUCT3D_BASE_DIRNAME)),
                modality="struct3d",
                origin_track=ORIGIN_TRACK_A_BASE,
                **common,
            )
        ),
        key=lambda item: item[0],
    )
    s3d_specs = [(d, ORIGIN_TRACK_A_BASE, CORPUS_TRACK_ZERO_LEAKAGE, doc3, m_sha3) for _p, d, doc3, m_sha3 in raw_3d]
    listed.check_complete()

    out_p = Path(output_path).resolve() if output_path is not None else None
    sidecar_dir = (out_p.parent / f".{out_p.stem}_dedup_masks") if out_p is not None else None
    index_base_dir = out_p.parent if out_p is not None else None
    dedup_log = _new_dedup_log()

    seq_entries, seq_s_off, seq_t_off, source_clusters = _index_sequence_shards_stream(
        seq_specs,
        megacorpus_root=root,
        deduplicate_sequences=deduplicate_sequences,
        seen_shard_ids={},
        seen_seq_h64=set(),
        allow_skip_duplicate_shard_id=False,
        sidecar_dir=sidecar_dir,
        index_base_dir=index_base_dir,
        dedup_log=dedup_log,
        shield_drops=shield_drops,
    )
    s3d_entries, s3d_s_off, s3d_r_off = _index_struct3d_shards_stream(
        s3d_specs,
        megacorpus_root=root,
        deduplicate_struct3d=deduplicate_struct3d,
        seen_shard_ids={},
        allow_skip_duplicate_shard_id=False,
        sidecar_dir=sidecar_dir,
        index_base_dir=index_base_dir,
        dedup_log=dedup_log,
        shield_drops=shield_drops,
        confidence_filter=conf_filter,
        confidence_table=conf_table,
        confidence_counts=conf_counts_by_tag,
    )
    del seq_specs, s3d_specs, raw_3d  # every selected shard's manifest, no longer read
    if conf_table is not None:
        conf_filter["confidence_table_gate"] = _confidence_table_gate(
            conf_table,
            conf_counts_by_tag,
            s3d_entries,
            min_matched_fraction=confidence_gate_min_matched_fraction,
            min_active_chains=confidence_gate_min_active_chains,
        )

    if require_nonempty and not seq_entries and not s3d_entries:
        raise RuntimeError(f"Track A index at {root} contains 0 sequence shards and 0 struct3d shards")

    payload = _assemble_index_payload(
        schema=STAGE3_TRACK_A_INDEX_SCHEMA,
        track_id=TRACK_A_ID,
        seq_entries=seq_entries,
        seq_sample_offsets=seq_s_off,
        seq_token_offsets=seq_t_off,
        s3d_entries=s3d_entries,
        s3d_sample_offsets=s3d_s_off,
        s3d_residue_offsets=s3d_r_off,
        dedup_log=dedup_log,
        verify_binary_sha256=verify_binary_sha256,
        shield_certification=cert,
        structure_confidence_filter=conf_filter,
        confidence_counts=conf_counts_by_tag,
        source_clusters=source_clusters,
    )
    payload["source_tag_selection"] = _source_tag_selection(include_source_tags, exclude_source_tags, excluded)
    if out_p is not None:
        write_json_with_sha256(out_p, payload)
    return payload


def build_track_b_open_comparable_index(
    megacorpus_root: Path | str,
    *,
    output_path: Path | str | None = None,
    complement_root: Path | str | None = None,
    shield_dir: Path | str | None = None,
    verify_binary_sha256: bool = True,
    deduplicate_sequences: bool = True,
    deduplicate_struct3d: bool = True,
    require_nonempty_complement: bool = False,
    require_nonempty: bool = False,
    include_source_tags: Sequence[str] | None = None,
    exclude_source_tags: Sequence[str] | None = None,
    min_plddt: float | None = None,
    null_confidence: str | None = None,
    shard_rel_paths: Sequence[str] | None = None,
    confidence_table: Path | str | None = None,
    confidence_table_source_tags: Sequence[str] = (),
    drop_confidence_kinds: Sequence[str] = (),
) -> dict[str, Any]:
    """Build Track B (`track_b_open_comparable`) zero-copy union index (`Track A base + open complement`).

    `shard_rel_paths`, when given, restricts the index to exactly those shards (on top of the tag toggles).

    Track B admits homologs, so shields are enforced at Layer-1 exact only: shards sealed against an older recorded
    shield have the newer exact targets evicted; no delta-screen receipts are required.
    """
    root = Path(megacorpus_root).resolve()
    comp_root = Path(complement_root).resolve() if complement_root is not None else root
    listed = _ShardListing(root, shard_rel_paths)

    comp_seq_dirs = listed(_discover_shard_subdirs(comp_root / SEQ_COMPLEMENT_DIRNAME))
    comp_s3d_dirs = listed(_discover_shard_subdirs(comp_root / STRUCT3D_COMPLEMENT_DIRNAME))
    if require_nonempty_complement and not comp_seq_dirs and not comp_s3d_dirs:
        raise RuntimeError(
            f"Track B require_nonempty_complement=True, but {comp_root} has 0 complement sequence or 3D shards"
        )

    conf_table = (
        StructureConfidenceTable.load(confidence_table, confidence_table_source_tags)
        if confidence_table is not None
        else None
    )
    conf_filter = _structure_confidence_filter(min_plddt, null_confidence, conf_table, drop_confidence_kinds)
    conf_counts_by_tag: dict[str, dict[str, dict[str, int]]] = {}
    lineage = load_shield_lineage(Path(shield_dir)) if shield_dir is not None else None
    cert = _new_shield_certification(lineage)
    shield_drops: dict[str, list[int]] = {}
    excluded: dict[str, dict[str, dict[str, int]]] = {}
    common = {
        "verify_binary_sha256": verify_binary_sha256,
        "include_source_tags": include_source_tags,
        "exclude_source_tags": exclude_source_tags,
        "lineage": lineage,
        "require_delta_screen": False,
        "receipts_root": None,
        "certify_layer1_only": False,
        "cert": cert,
        "shield_drops": shield_drops,
        "excluded": excluded,
    }

    seq_specs: list[tuple[Path, str, str, dict[str, Any], str]] = [
        (d, ORIGIN_TRACK_A_BASE, CORPUS_TRACK_ZERO_LEAKAGE, doc, m_sha)
        for d, doc, m_sha in _collect_shard_specs(
            listed(_discover_shard_subdirs(root / SEQ_BASE_DIRNAME)),
            modality="sequence",
            origin_track=ORIGIN_TRACK_A_BASE,
            **common,
        )
    ]
    seq_specs += [
        (d, ORIGIN_TRACK_B_COMPLEMENT, CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT, doc, m_sha)
        for d, doc, m_sha in _collect_shard_specs(
            comp_seq_dirs, modality="sequence", origin_track=ORIGIN_TRACK_B_COMPLEMENT, **common
        )
    ]

    def _sorted_3d(dirs: Sequence[Path], origin: str) -> list[tuple[Path, dict[str, Any], str]]:
        specs = _collect_shard_specs(dirs, modality="struct3d", origin_track=origin, **common)
        return [(d, doc3, m3) for d, doc3, m3 in sorted(specs, key=lambda it: _struct3d_dedup_priority(it[0], it[1]))]

    s3d_specs = [
        *[
            (d, ORIGIN_TRACK_A_BASE, CORPUS_TRACK_ZERO_LEAKAGE, doc3, m_sha3)
            for d, doc3, m_sha3 in _sorted_3d(
                listed(_discover_shard_subdirs(root / STRUCT3D_BASE_DIRNAME)), ORIGIN_TRACK_A_BASE
            )
        ],
        *[
            (d, ORIGIN_TRACK_B_COMPLEMENT, CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT, doc3_c, m_sha3_c)
            for d, doc3_c, m_sha3_c in _sorted_3d(comp_s3d_dirs, ORIGIN_TRACK_B_COMPLEMENT)
        ],
    ]
    listed.check_complete()

    out_p = Path(output_path).resolve() if output_path is not None else None
    sidecar_dir = (out_p.parent / f".{out_p.stem}_dedup_masks") if out_p is not None else None
    index_base_dir = out_p.parent if out_p is not None else None
    dedup_log = _new_dedup_log()

    seq_entries, seq_s_off, seq_t_off, source_clusters = _index_sequence_shards_stream(
        seq_specs,
        megacorpus_root=root,
        deduplicate_sequences=deduplicate_sequences,
        seen_shard_ids={},
        seen_seq_h64=set(),
        allow_skip_duplicate_shard_id=True,
        sidecar_dir=sidecar_dir,
        index_base_dir=index_base_dir,
        dedup_log=dedup_log,
        shield_drops=shield_drops,
    )
    s3d_entries, s3d_s_off, s3d_r_off = _index_struct3d_shards_stream(
        s3d_specs,
        megacorpus_root=root,
        deduplicate_struct3d=deduplicate_struct3d,
        seen_shard_ids={},
        allow_skip_duplicate_shard_id=True,
        sidecar_dir=sidecar_dir,
        index_base_dir=index_base_dir,
        dedup_log=dedup_log,
        shield_drops=shield_drops,
        confidence_filter=conf_filter,
        confidence_table=conf_table,
        confidence_counts=conf_counts_by_tag,
    )

    del seq_specs, s3d_specs  # every selected shard's manifest, no longer read
    if require_nonempty and not seq_entries and not s3d_entries:
        raise RuntimeError(f"Track B index at {root} contains 0 sequence shards and 0 struct3d shards")

    payload = _assemble_index_payload(
        schema=STAGE3_TRACK_B_INDEX_SCHEMA,
        track_id=TRACK_B_ID,
        seq_entries=seq_entries,
        seq_sample_offsets=seq_s_off,
        seq_token_offsets=seq_t_off,
        s3d_entries=s3d_entries,
        s3d_sample_offsets=s3d_s_off,
        s3d_residue_offsets=s3d_r_off,
        dedup_log=dedup_log,
        verify_binary_sha256=verify_binary_sha256,
        shield_certification=cert,
        structure_confidence_filter=conf_filter,
        confidence_counts=conf_counts_by_tag,
        source_clusters=source_clusters,
    )
    payload["source_tag_selection"] = _source_tag_selection(include_source_tags, exclude_source_tags, excluded)
    if out_p is not None:
        write_json_with_sha256(out_p, payload)
    return payload


def build_stage3_dual_track_indices(
    megacorpus_root: Path | str,
    *,
    output_dir: Path | str | None = None,
    complement_root: Path | str | None = None,
    shield_dir: Path | str | None = None,
    verify_binary_sha256: bool = True,
    require_nonempty_complement: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build and atomically seal both Track A (`zero_leakage`) and Track B (`open_comparable`) JSON indices."""
    root = Path(megacorpus_root).resolve()
    out_dir = Path(output_dir).resolve() if output_dir is not None else root
    out_dir.mkdir(parents=True, exist_ok=True)

    track_a_path = out_dir / TRACK_A_DEFAULT_INDEX_FILENAME
    track_b_path = out_dir / TRACK_B_DEFAULT_INDEX_FILENAME

    track_a_doc = build_track_a_zero_leakage_index(
        root,
        output_path=track_a_path,
        shield_dir=shield_dir,
        verify_binary_sha256=verify_binary_sha256,
    )
    track_b_doc = build_track_b_open_comparable_index(
        root,
        output_path=track_b_path,
        complement_root=complement_root,
        shield_dir=shield_dir,
        verify_binary_sha256=verify_binary_sha256,
        require_nonempty_complement=require_nonempty_complement,
    )
    return {
        TRACK_A_ID: track_a_doc,
        TRACK_B_ID: track_b_doc,
    }


# --------------------------------------------------------------------------- #
# 3. O(log N_shards) Deterministic Multi-Node DDP Index Lookup & Zero-Copy Dataset
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ShardSampleLocation:
    """Resolved `(shard_index, active_local_index, raw_local_index)` from an $O(\\log N_{\\mathrm{shards}})$ lookup."""

    modality: str
    global_sample_index: int
    shard_index: int
    shard_id: str
    rel_path: str
    origin_track: str
    active_local_index: int
    raw_local_index: int


@dataclass(frozen=True)
class ShardTokenLocation:
    """Resolved shard & shard-relative token/residue offset from an $O(\\log N_{\\mathrm{shards}})$ prefix lookup."""

    modality: str
    global_token_offset: int
    shard_index: int
    shard_id: str
    rel_path: str
    origin_track: str
    shard_token_offset: int


def _load_dropped_gaps_array(entry: Mapping[str, Any], index_base_dir: Path | None) -> np.ndarray | None:
    inline = entry.get("dropped_local_indices")
    if inline is not None:
        if len(inline) == 0:
            return None
        d_arr = np.asarray(inline, dtype=np.int64)
    else:
        sidecar = entry.get("dropped_sidecar")
        if not isinstance(sidecar, Mapping):
            return None
        if index_base_dir is None:
            raise RuntimeError(f"index_base_dir required to load dropped_sidecar for {entry.get('shard_id')!r}")
        sc_p = (index_base_dir / str(sidecar["rel_path"])).resolve()
        if not sc_p.is_file() or sha256_file(sc_p) != str(sidecar["sha256"]):
            raise RuntimeError(f"Missing or corrupt dropped_sidecar file: {sc_p}")
        d_arr = np.fromfile(sc_p, dtype=np.uint32).astype(np.int64)
        if d_arr.size == 0:
            return None
    return d_arr - np.arange(d_arr.size, dtype=np.int64)


def _active_to_raw_local_index(active_local_idx: int, dropped_gaps: np.ndarray | None) -> int:
    if dropped_gaps is None or dropped_gaps.size == 0:
        return int(active_local_idx)
    shift = int(np.searchsorted(dropped_gaps, int(active_local_idx), side="right"))
    return int(active_local_idx) + shift


def _active_raw_local_indices(n_raw: int, n_act: int, dropped_gaps: np.ndarray | None) -> np.ndarray:
    """Vectorized C-speed inversion of `dropped_gaps` into sorted active raw local indices."""
    if dropped_gaps is None or dropped_gaps.size == 0:
        return np.arange(int(n_act), dtype=np.int32)
    keep = np.ones(int(n_raw), dtype=np.bool_)
    d_raw = dropped_gaps + np.arange(dropped_gaps.size, dtype=np.int64)
    keep[d_raw] = False
    out = np.flatnonzero(keep).astype(np.int32)
    if out.size != int(n_act):
        raise RuntimeError(
            f"Active count mismatch after applying dropped_gaps: expected {int(n_act)}, got {out.size}"
        )
    return out


class DualTrackCorpusIndex:
    """In-memory $O(\\log N_{\\mathrm{shards}})$ prefix-table index over Track A or Track B memmap shards."""

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        megacorpus_root: Path | str,
        index_base_dir: Path | str | None = None,
        index_sha256: str = "",
    ) -> None:
        schema = payload.get("schema")
        if schema not in (STAGE3_TRACK_A_INDEX_SCHEMA, STAGE3_TRACK_B_INDEX_SCHEMA):
            raise ValueError(f"Unsupported dual-track index schema: {schema!r}")

        self.payload: dict[str, Any] = dict(payload)
        self.schema: str = str(schema)
        self.track_id: str = str(payload["track_id"])
        self.megacorpus_root: Path = Path(megacorpus_root).resolve()
        self.index_base_dir: Path = Path(index_base_dir).resolve() if index_base_dir is not None else self.megacorpus_root
        self.index_sha256: str = str(index_sha256)

        self.seq_shards: list[dict[str, Any]] = [dict(e) for e in payload.get("seq_shards", ())]
        self.struct3d_shards: list[dict[str, Any]] = [dict(e) for e in payload.get("struct3d_shards", ())]

        offs = payload["shard_offsets"]
        self.seq_sample_offsets: np.ndarray = np.asarray(offs["seq_sample_offsets"], dtype=np.int64)
        self.seq_token_offsets: np.ndarray = np.asarray(offs["seq_token_offsets"], dtype=np.int64)
        self.struct3d_sample_offsets: np.ndarray = np.asarray(offs["struct3d_sample_offsets"], dtype=np.int64)
        self.struct3d_residue_offsets: np.ndarray = np.asarray(offs["struct3d_residue_offsets"], dtype=np.int64)

        self._seq_dropped_gaps: list[np.ndarray | None] = [
            _load_dropped_gaps_array(e, self.index_base_dir) for e in self.seq_shards
        ]
        self._s3d_dropped_gaps: list[np.ndarray | None] = [
            _load_dropped_gaps_array(e, self.index_base_dir) for e in self.struct3d_shards
        ]

    @classmethod
    def load(
        cls,
        index_path: Path | str,
        *,
        megacorpus_root: Path | str | None = None,
    ) -> DualTrackCorpusIndex:
        p = Path(index_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Dual-track index file does not exist: {p}")
        idx_sha = sha256_file(p)
        sidecar = Path(f"{p}.sha256")
        if sidecar.is_file():
            exp = sidecar.read_text(encoding="utf-8").strip().split()
            if not exp or exp[0] != idx_sha:
                raise RuntimeError(f"Index SHA-256 mismatch for {p}: expected {exp[:1]}, got {idx_sha}")
        doc = json.loads(p.read_text(encoding="utf-8"))
        eff_root = Path(megacorpus_root).resolve() if megacorpus_root is not None else p.parent
        return cls(doc, megacorpus_root=eff_root, index_base_dir=p.parent, index_sha256=idx_sha)

    @property
    def total_sequences(self) -> int:
        return int(self.seq_sample_offsets[-1])

    @property
    def total_sequence_tokens(self) -> int:
        return int(self.seq_token_offsets[-1])

    @property
    def total_structures_3d(self) -> int:
        return int(self.struct3d_sample_offsets[-1])

    @property
    def total_residues_3d(self) -> int:
        return int(self.struct3d_residue_offsets[-1])

    def resolve_shard_path(self, rel_path: str) -> Path:
        return (self.megacorpus_root / rel_path).resolve()

    def select_shards(self, seq_rel_paths: Sequence[str], struct3d_rel_paths: Sequence[str]) -> DualTrackCorpusIndex:
        """A view over the named shards only, in index order, for one epoch's staged subset.

        Offsets, totals and each entry's position fields are recomputed over the selection; dedup drops are carried
        and `index_sha256` stays the parent's. An unknown or repeated `rel_path` raises.
        """

        def pick(entries: list[dict[str, Any]], rel_paths: Sequence[str], what: str) -> list[int]:
            pos = {str(e["rel_path"]): i for i, e in enumerate(entries)}
            wanted = [str(r) for r in rel_paths]
            unknown = sorted(set(wanted) - set(pos))
            if unknown or len(set(wanted)) != len(wanted):
                raise ValueError(f"select_shards: {what} rel_paths unknown {unknown[:5]} or repeated")
            return sorted(pos[r] for r in wanted)

        def renumber(
            entries: list[dict[str, Any]], count: str, size: str, unit: str
        ) -> tuple[list[dict[str, Any]], list[int], list[int]]:
            out, n_off, t_off = [], [0], [0]
            for i, e in enumerate(entries):
                n_off.append(n_off[-1] + int(e[count]))
                t_off.append(t_off[-1] + int(e[size]))
                out.append({**e, "shard_index": i, "sample_start": n_off[-2], "sample_end": n_off[-1],
                            f"{unit}_start": t_off[-2], f"{unit}_end": t_off[-1]})
            return out, n_off, t_off

        seq_keep = pick(self.seq_shards, seq_rel_paths, "sequence")
        s3d_keep = pick(self.struct3d_shards, struct3d_rel_paths, "struct3d")
        seq_entries, seq_n, seq_t = renumber(
            [self.seq_shards[i] for i in seq_keep], "n_sequences_active", "total_tokens_active", "token"
        )
        s3d_entries, s3d_n, s3d_r = renumber(
            [self.struct3d_shards[i] for i in s3d_keep], "n_chains_active", "total_residues_active", "residue"
        )
        view = copy.copy(self)
        view.seq_shards, view.struct3d_shards = seq_entries, s3d_entries
        view.seq_sample_offsets, view.seq_token_offsets = np.asarray(seq_n, np.int64), np.asarray(seq_t, np.int64)
        view.struct3d_sample_offsets = np.asarray(s3d_n, np.int64)
        view.struct3d_residue_offsets = np.asarray(s3d_r, np.int64)
        view._seq_dropped_gaps = [self._seq_dropped_gaps[i] for i in seq_keep]
        view._s3d_dropped_gaps = [self._s3d_dropped_gaps[i] for i in s3d_keep]
        view.payload = {
            **self.payload,
            "seq_shards": seq_entries,
            "struct3d_shards": s3d_entries,
            "shard_offsets": {
                "seq_sample_offsets": seq_n,
                "seq_token_offsets": seq_t,
                "struct3d_sample_offsets": s3d_n,
                "struct3d_residue_offsets": s3d_r,
            },
            "total_sequences": seq_n[-1],
            "total_sequence_tokens": seq_t[-1],
            "total_structures_3d": s3d_n[-1],
            "total_residues_3d": s3d_r[-1],
            "total_combined_tokens": seq_t[-1] + s3d_r[-1],
        }
        return view

    def locate_sequence_sample(self, global_seq_idx: int) -> ShardSampleLocation:
        """Resolve `global_seq_idx` in $O(\\log N_{\\mathrm{shards}})$ time via `seq_sample_offsets`."""
        g = int(global_seq_idx)
        if g < 0 or g >= self.total_sequences:
            raise IndexError(f"global_seq_idx={g} out of range [0, {self.total_sequences})")
        s_idx = int(np.searchsorted(self.seq_sample_offsets, g, side="right")) - 1
        entry = self.seq_shards[s_idx]
        act_loc = g - int(self.seq_sample_offsets[s_idx])
        raw_loc = _active_to_raw_local_index(act_loc, self._seq_dropped_gaps[s_idx])
        return ShardSampleLocation(
            modality="sequence",
            global_sample_index=g,
            shard_index=s_idx,
            shard_id=str(entry["shard_id"]),
            rel_path=str(entry["rel_path"]),
            origin_track=str(entry["origin_track"]),
            active_local_index=act_loc,
            raw_local_index=raw_loc,
        )

    def locate_sequence_by_token(self, global_token_offset: int) -> ShardTokenLocation:
        """Resolve `global_token_offset` in $O(\\log N_{\\mathrm{shards}})$ time via `seq_token_offsets`."""
        t = int(global_token_offset)
        if t < 0 or t >= self.total_sequence_tokens:
            raise IndexError(f"global_token_offset={t} out of range [0, {self.total_sequence_tokens})")
        s_idx = int(np.searchsorted(self.seq_token_offsets, t, side="right")) - 1
        entry = self.seq_shards[s_idx]
        return ShardTokenLocation(
            modality="sequence",
            global_token_offset=t,
            shard_index=s_idx,
            shard_id=str(entry["shard_id"]),
            rel_path=str(entry["rel_path"]),
            origin_track=str(entry["origin_track"]),
            shard_token_offset=t - int(self.seq_token_offsets[s_idx]),
        )

    def locate_struct3d_sample(self, global_3d_idx: int) -> ShardSampleLocation:
        """Resolve `global_3d_idx` in $O(\\log N_{\\mathrm{shards}})$ time via `struct3d_sample_offsets`."""
        g = int(global_3d_idx)
        if g < 0 or g >= self.total_structures_3d:
            raise IndexError(f"global_3d_idx={g} out of range [0, {self.total_structures_3d})")
        s_idx = int(np.searchsorted(self.struct3d_sample_offsets, g, side="right")) - 1
        entry = self.struct3d_shards[s_idx]
        act_loc = g - int(self.struct3d_sample_offsets[s_idx])
        raw_loc = _active_to_raw_local_index(act_loc, self._s3d_dropped_gaps[s_idx])
        return ShardSampleLocation(
            modality="struct3d",
            global_sample_index=g,
            shard_index=s_idx,
            shard_id=str(entry["shard_id"]),
            rel_path=str(entry["rel_path"]),
            origin_track=str(entry["origin_track"]),
            active_local_index=act_loc,
            raw_local_index=raw_loc,
        )

    def locate_struct3d_by_residue(self, global_residue_offset: int) -> ShardTokenLocation:
        """Resolve `global_residue_offset` in $O(\\log N_{\\mathrm{shards}})$ time via `struct3d_residue_offsets`."""
        r = int(global_residue_offset)
        if r < 0 or r >= self.total_residues_3d:
            raise IndexError(f"global_residue_offset={r} out of range [0, {self.total_residues_3d})")
        s_idx = int(np.searchsorted(self.struct3d_residue_offsets, r, side="right")) - 1
        entry = self.struct3d_shards[s_idx]
        return ShardTokenLocation(
            modality="struct3d",
            global_token_offset=r,
            shard_index=s_idx,
            shard_id=str(entry["shard_id"]),
            rel_path=str(entry["rel_path"]),
            origin_track=str(entry["origin_track"]),
            shard_token_offset=r - int(self.struct3d_residue_offsets[s_idx]),
        )


class IndexedPanModalDataset(_TorchDataset[dict[str, Any]]):
    """Zero-copy `np.memmap` dataset driven by `DualTrackCorpusIndex` (`Track A` or `Track B`).

    Drop-in compatible with `StratifiedPanModalMegacorpusSampler` and `PanModalMegacorpusDataset.collate_batch`.
    """

    def __init__(self, index: DualTrackCorpusIndex) -> None:
        self.index = index
        self.seq_shards: list[SequenceMegacorpusShard] = [
            SequenceMegacorpusShard(index.resolve_shard_path(str(e["rel_path"]))) for e in index.seq_shards
        ]
        for e, sh in zip(index.seq_shards, self.seq_shards):  # family ids that are not Layer-1 families read as absent
            layer1 = family_ids_description(str(e.get("source_tag", ""))) == LAYER1_FAMILY_IDS
            if e.get("family_ids_layer1", layer1) != layer1:
                raise ValueError(f"{e['shard_id']}: the index declares family_ids_layer1={e['family_ids_layer1']}, "
                                 f"but source {e.get('source_tag')!r} is now declared {layer1}; rebuild the index")
            if not layer1:
                sh.family_ids = np.broadcast_to(np.uint32(0), (sh.n_sequences,))
        self.struct3d_shards: list[Struct3DMegacorpusShard] = [
            Struct3DMegacorpusShard(index.resolve_shard_path(str(e["rel_path"]))) for e in index.struct3d_shards
        ]
        if self.struct3d_shards:  # accession-prefix buckets in 3D family ids read as absent
            pseudo_ids = struct3d_pseudo_family_ids()
            for sh3 in self.struct3d_shards:
                fam = np.asarray(sh3.family_ids)
                hit = _in_sorted(fam, pseudo_ids)
                if hit.any():
                    sh3.family_ids = np.where(hit, np.uint32(0), fam).astype(np.uint32)

        seq_raw_cum = [0]
        has_any_seq_drops = False
        for e, sh in zip(index.seq_shards, self.seq_shards):
            seq_raw_cum.append(seq_raw_cum[-1] + sh.n_sequences)
            if int(e.get("n_sequences_dropped_dedup", 0)) > 0:
                has_any_seq_drops = True
        self.seq_shard_cum = np.asarray(seq_raw_cum, dtype=np.int64)
        self.n_seq_total_raw = int(self.seq_shard_cum[-1])

        self._has_any_seq_drops = bool(has_any_seq_drops)
        self._cached_active_seq_global_indices: np.ndarray | None = None

        s3d_shard_chunks: list[np.ndarray] = []
        s3d_local_chunks: list[np.ndarray] = []
        s3d_lengths: list[np.ndarray] = []
        for s_idx, sh3 in enumerate(self.struct3d_shards):
            offs = sh3.offsets
            lens_sh = (offs[1:] - offs[:-1]).astype(np.int32)
            n_act = int(index.struct3d_shards[s_idx]["n_chains_active"])
            gaps3 = index._s3d_dropped_gaps[s_idx]
            if gaps3 is None or gaps3.size == 0:
                s3d_shard_chunks.append(np.full(sh3.n_chains, s_idx, dtype=np.int32))
                s3d_local_chunks.append(np.arange(sh3.n_chains, dtype=np.int32))
                s3d_lengths.append(lens_sh)
            else:
                kept_raw = _active_raw_local_indices(sh3.n_chains, n_act, gaps3)
                if kept_raw.size > 0:
                    s3d_shard_chunks.append(np.full(kept_raw.size, s_idx, dtype=np.int32))
                    s3d_local_chunks.append(kept_raw)
                    s3d_lengths.append(lens_sh[kept_raw])

        self.struct3d_ref_shard = (
            np.concatenate(s3d_shard_chunks, axis=0) if s3d_shard_chunks else np.zeros((0,), dtype=np.int32)
        )
        self.struct3d_ref_local = (
            np.concatenate(s3d_local_chunks, axis=0) if s3d_local_chunks else np.zeros((0,), dtype=np.int32)
        )
        self.struct3d_lengths = (
            np.concatenate(s3d_lengths, axis=0) if s3d_lengths else np.zeros((0,), dtype=np.int32)
        )

    @property
    def active_seq_global_indices(self) -> np.ndarray | None:
        if not self._has_any_seq_drops:
            return None
        if self._cached_active_seq_global_indices is None:
            chunks: list[np.ndarray] = []
            for s_idx, sh in enumerate(self.seq_shards):
                base = int(self.seq_shard_cum[s_idx])
                n_act = int(self.index.seq_shards[s_idx]["n_sequences_active"])
                gaps = self.index._seq_dropped_gaps[s_idx]
                loc = _active_raw_local_indices(sh.n_sequences, n_act, gaps)
                if loc.size > 0:
                    chunks.append(base + loc.astype(np.int64))
            self._cached_active_seq_global_indices = (
                np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.int64)
            )
        return self._cached_active_seq_global_indices

    def get_active_seq_shard_view(self, s_idx: int) -> tuple[int, np.ndarray | None]:
        """Return `(active_global_base, active_raw_local_indices_or_None)` for shard `s_idx` in C-speed."""
        si = int(s_idx)
        base = int(self.index.seq_sample_offsets[si])
        gaps = self.index._seq_dropped_gaps[si]
        if gaps is None or gaps.size == 0:
            return base, None
        sh = self.seq_shards[si]
        n_act = int(self.index.seq_shards[si]["n_sequences_active"])
        return base, _active_raw_local_indices(sh.n_sequences, n_act, gaps)

    @classmethod
    def from_index_file(
        cls,
        index_path: Path | str,
        *,
        megacorpus_root: Path | str | None = None,
    ) -> IndexedPanModalDataset:
        return cls(DualTrackCorpusIndex.load(index_path, megacorpus_root=megacorpus_root))

    @property
    def track_id(self) -> str:
        return self.index.track_id

    @property
    def n_seq_items(self) -> int:
        return self.index.total_sequences

    @property
    def n_3d_items(self) -> int:
        return int(self.struct3d_ref_shard.size)

    @property
    def total_seq_tokens(self) -> int:
        return self.index.total_sequence_tokens

    @property
    def total_3d_residues(self) -> int:
        return int(self.struct3d_lengths.astype(np.int64).sum())

    def __len__(self) -> int:
        return self.n_seq_items + self.n_3d_items

    @staticmethod
    def encode_3d_item_id(idx_3d: int) -> int:
        return -int(idx_3d) - 1

    @staticmethod
    def decode_3d_item_id(item_id: int) -> int:
        return (-int(item_id)) - 1

    def get_seq_length(self, seq_item_idx: int) -> int:
        loc = self.index.locate_sequence_sample(int(seq_item_idx))
        sh = self.seq_shards[loc.shard_index]
        return int(sh.offsets[loc.raw_local_index + 1] - sh.offsets[loc.raw_local_index])

    def get_item_length(self, item_id: int) -> int:
        iid = int(item_id)
        if iid >= 0:
            return self.get_seq_length(iid)
        idx_3d = self.decode_3d_item_id(iid)
        return int(self.struct3d_lengths[idx_3d])

    def get_seq_family_id(self, seq_item_idx: int) -> int:
        loc = self.index.locate_sequence_sample(int(seq_item_idx))
        sh = self.seq_shards[loc.shard_index]
        return int(sh.family_ids[loc.raw_local_index])

    def __getitem__(self, item_id: int) -> dict[str, Any]:
        iid = int(item_id)
        if iid >= 0:
            loc = self.index.locate_sequence_sample(iid)
            sh = self.seq_shards[loc.shard_index]
            s0 = int(sh.offsets[loc.raw_local_index])
            s1 = int(sh.offsets[loc.raw_local_index + 1])
            return {
                "item_id": iid,
                "has_3d": False,
                "origin_track": loc.origin_track,
                "tokens": np.asarray(sh.tokens[s0:s1], dtype=np.uint8),
                "family_id": int(sh.family_ids[loc.raw_local_index]),
                "coords_ncaco": None,
                "coord_mask": None,
                "z1_3di": None,
                "mean_plddt": float("nan"),
            }

        idx_3d = self.decode_3d_item_id(iid)
        loc3 = self.index.locate_struct3d_sample(idx_3d)
        sh3 = self.struct3d_shards[loc3.shard_index]
        r_loc = loc3.raw_local_index
        s0 = int(sh3.offsets[r_loc])
        s1 = int(sh3.offsets[r_loc + 1])
        return {
            "item_id": iid,
            "has_3d": True,
            "origin_track": loc3.origin_track,
            "tokens": np.asarray(sh3.tokens[s0:s1], dtype=np.uint8),
            "family_id": int(sh3.family_ids[r_loc]),
            "coords_ncaco": np.asarray(sh3.coords_ncaco[s0:s1], dtype=np.float32),
            "coord_mask": np.asarray(sh3.coord_mask[s0:s1], dtype=np.bool_),
            "z1_3di": np.asarray(sh3.z1_3di[s0:s1], dtype=np.uint8),
            "mean_plddt": float(sh3.mean_plddt[r_loc]),
        }

    def collate_batch(
        self,
        item_ids: Sequence[int] | np.ndarray,
        *,
        max_len: int = 1024,
        pad_aa_id: int = PAD_AA_ID,
        device: Any = None,
    ) -> dict[str, Any]:
        """Collate a mixed 3D + sequence batch into padded Arena-compatible tensors."""
        if torch is None:  # pragma: no cover
            raise RuntimeError("PyTorch is required for IndexedPanModalDataset.collate_batch")
        rows = [self[int(i)] for i in item_ids]
        bsz = len(rows)
        if bsz == 0:
            raise ValueError("Cannot collate an empty batch")
        padded_len = min(int(max_len), max(max(1, int(r["tokens"].size)) for r in rows))

        tok_buf = np.full((bsz, padded_len), int(pad_aa_id), dtype=np.int64)
        val_buf = np.zeros((bsz, padded_len), dtype=np.bool_)
        ncaco_buf = np.full((bsz, padded_len, 4, 3), np.nan, dtype=np.float32)
        z1_buf = np.full((bsz, padded_len), -1, dtype=np.int64)
        has_3d_buf = np.zeros((bsz,), dtype=np.bool_)
        fam_buf = np.zeros((bsz,), dtype=np.int64)

        for r_idx, row in enumerate(rows):
            toks = row["tokens"]
            ln = min(padded_len, int(toks.size))
            tok_buf[r_idx, :ln] = toks[:ln].astype(np.int64)
            val_buf[r_idx, :ln] = True
            fam_buf[r_idx] = int(row["family_id"])
            if row["has_3d"]:
                has_3d_buf[r_idx] = True
                crd = row["coords_ncaco"][:ln].astype(np.float32)
                msk = row["coord_mask"][:ln]
                ncaco_buf[r_idx, :ln] = np.where(msk[:, None, None], crd, np.nan)
                z1_slice = row["z1_3di"][:ln].astype(np.int64)
                z1_buf[r_idx, :ln] = np.where(msk, z1_slice, -1)

        dev = device if device is not None else torch.device("cpu")
        coords_ncaco_t = torch.from_numpy(ncaco_buf).to(device=dev, dtype=torch.float32)
        return {
            "targets_aa": torch.from_numpy(tok_buf).to(device=dev, dtype=torch.long),
            "valid_mask": torch.from_numpy(val_buf).to(device=dev, dtype=torch.bool),
            "coords_ncaco": coords_ncaco_t,
            "coords_xyz": coords_ncaco_t[:, :, 1, :],
            "z1_targets": torch.from_numpy(z1_buf).to(device=dev, dtype=torch.long),
            "has_3d": torch.from_numpy(has_3d_buf).to(device=dev, dtype=torch.bool),
            "family_ids": torch.from_numpy(fam_buf).to(device=dev, dtype=torch.long),
        }

    def collate_packed_batch(
        self,
        item_ids: Sequence[int] | np.ndarray,
        *,
        pack_max_tokens: int = 4096,
        max_seq_len: int = 1024,
        align_multiple: int = 128,
        pad_aa_id: int = PAD_AA_ID,
        device: Any = None,
    ) -> dict[str, Any]:
        """Pack variable-length 3D + sequence items into document-isolated bins with `<3%` padding waste."""
        if torch is None:  # pragma: no cover
            raise RuntimeError("PyTorch is required for IndexedPanModalDataset.collate_packed_batch")
        rows = [self[int(i)] for i in item_ids]
        return pack_panmodal_items_ffd(
            rows,
            pack_max_tokens=pack_max_tokens,
            max_seq_len=max_seq_len,
            align_multiple=align_multiple,
            pad_aa_id=pad_aa_id,
            device=device,
        )


# --------------------------------------------------------------------------- #
# 4. WSD 70%-80% Plateau Bifurcation Plan & Atomic Fork Checkpoint Serialization
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DataStreamCursorState:
    """Deterministic `(epoch, shard_cursor, sample_offset)` DataLoader stream state across WSD bifurcation."""

    epoch: int
    shard_cursor: int
    sample_offset: int
    global_step: int
    consumed_tokens: int
    active_track_id: str
    active_index_relpath: str
    active_index_sha256: str = ""
    rng_seed: int = 20261207
    forked_from_track_a_step: int | None = None
    realized_tokens_seen: int | None = None

    def __post_init__(self) -> None:
        if int(self.epoch) < 0 or int(self.shard_cursor) < 0 or int(self.sample_offset) < 0:
            raise ValueError(
                f"Negative cursor component in DataStreamCursorState: "
                f"({self.epoch}, {self.shard_cursor}, {self.sample_offset})"
            )
        if int(self.global_step) < 0 or int(self.consumed_tokens) < 0:
            raise ValueError("global_step and consumed_tokens must be >= 0")
        if self.realized_tokens_seen is None:
            object.__setattr__(self, "realized_tokens_seen", int(self.consumed_tokens))
        else:
            if int(self.realized_tokens_seen) < 0:
                raise ValueError("realized_tokens_seen must be >= 0")
            object.__setattr__(self, "realized_tokens_seen", int(self.realized_tokens_seen))
        if self.active_track_id not in (TRACK_A_ID, TRACK_B_ID):
            raise ValueError(f"Unsupported active_track_id {self.active_track_id!r}")
        assert_no_forbidden_infra_strings(self.active_index_relpath, label="active_index_relpath")

    @classmethod
    def derive_from_index(
        cls,
        index: DualTrackCorpusIndex,
        *,
        global_step: int,
        global_batch_tokens: int,
        global_batch_samples: int,
        active_index_relpath: str,
        rng_seed: int = 20261207,
        forked_from_track_a_step: int | None = None,
        realized_tokens_seen: int | None = None,
    ) -> DataStreamCursorState:
        """Compute deterministic `(epoch, shard_cursor, sample_offset)` at `global_step` on `index`."""
        step = int(global_step)
        if realized_tokens_seen is not None:
            real_toks = int(realized_tokens_seen)
            consumed_toks = real_toks
        else:
            consumed_toks = step * int(global_batch_tokens)
            real_toks = consumed_toks
        total_seq = index.total_sequences
        if total_seq > 0:
            total_seq_drawn = step * max(1, int(global_batch_samples))
            epoch = total_seq_drawn // total_seq
            within_epoch = total_seq_drawn % total_seq
            loc = index.locate_sequence_sample(within_epoch)
            shard_cursor = loc.shard_index
            sample_offset = loc.active_local_index
        elif index.total_structures_3d > 0:
            total_3d_drawn = step * max(1, int(global_batch_samples))
            epoch = total_3d_drawn // index.total_structures_3d
            within_epoch = total_3d_drawn % index.total_structures_3d
            loc3 = index.locate_struct3d_sample(within_epoch)
            shard_cursor = loc3.shard_index
            sample_offset = loc3.active_local_index
        else:
            epoch, shard_cursor, sample_offset = 0, 0, 0

        return cls(
            epoch=int(epoch),
            shard_cursor=int(shard_cursor),
            sample_offset=int(sample_offset),
            global_step=step,
            consumed_tokens=int(consumed_toks),
            active_track_id=index.track_id,
            active_index_relpath=str(active_index_relpath),
            active_index_sha256=index.index_sha256,
            rng_seed=int(rng_seed),
            forked_from_track_a_step=forked_from_track_a_step,
            realized_tokens_seen=int(real_toks),
        )

    def transition_to_track_b(
        self,
        *,
        track_b_index_relpath: str = TRACK_B_DEFAULT_INDEX_FILENAME,
        track_b_index: DualTrackCorpusIndex | None = None,
        track_b_rng_seed: int | None = None,
    ) -> DataStreamCursorState:
        """Switch DataLoader stream state from Track A onto Track B at the WSD plateau bifurcation point."""
        b_sha = track_b_index.index_sha256 if track_b_index is not None else ""
        next_epoch = int(self.epoch) + 1
        eff_seed = int(track_b_rng_seed) if track_b_rng_seed is not None else (int(self.rng_seed) ^ 0x54524B42)
        real_toks = int(self.consumed_tokens if self.realized_tokens_seen is None else self.realized_tokens_seen)
        return DataStreamCursorState(
            epoch=next_epoch,
            shard_cursor=0,
            sample_offset=0,
            global_step=int(self.global_step),
            consumed_tokens=int(self.consumed_tokens),
            active_track_id=TRACK_B_ID,
            active_index_relpath=str(track_b_index_relpath),
            active_index_sha256=b_sha,
            rng_seed=eff_seed,
            forked_from_track_a_step=int(self.global_step),
            realized_tokens_seen=real_toks,
        )

    def to_dict(self) -> dict[str, Any]:
        real_toks = int(self.consumed_tokens if self.realized_tokens_seen is None else self.realized_tokens_seen)
        out = {
            "epoch": int(self.epoch),
            "shard_cursor": int(self.shard_cursor),
            "sample_offset": int(self.sample_offset),
            "global_step": int(self.global_step),
            "consumed_tokens": int(self.consumed_tokens),
            "realized_tokens_seen": real_toks,
            "active_track_id": self.active_track_id,
            "active_index_relpath": self.active_index_relpath,
            "active_index_sha256": self.active_index_sha256,
            "rng_seed": int(self.rng_seed),
            "forked_from_track_a_step": (
                None if self.forked_from_track_a_step is None else int(self.forked_from_track_a_step)
            ),
        }
        assert_no_forbidden_infra_strings(out, label="DataStreamCursorState")
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DataStreamCursorState:
        raw_fork = data.get("forked_from_track_a_step")
        raw_realized = data.get("realized_tokens_seen")
        raw_consumed = data.get("consumed_tokens")
        if raw_consumed is None:
            consumed_val = 0 if raw_realized is None else int(raw_realized)
        else:
            consumed_val = int(raw_consumed)
        realized_val = consumed_val if raw_realized is None else int(raw_realized)
        return cls(
            epoch=int(data["epoch"]),
            shard_cursor=int(data["shard_cursor"]),
            sample_offset=int(data["sample_offset"]),
            global_step=int(data["global_step"]),
            consumed_tokens=consumed_val,
            active_track_id=str(data["active_track_id"]),
            active_index_relpath=str(data["active_index_relpath"]),
            active_index_sha256=str(data.get("active_index_sha256", "")),
            rng_seed=int(data.get("rng_seed", 20261207)),
            forked_from_track_a_step=None if raw_fork is None else int(raw_fork),
            realized_tokens_seen=realized_val,
        )


@dataclass(frozen=True)
class Stage3BifurcationSpec:
    """Configuration contract for Stage-3 realized-token WSD plateau Track A -> Track B bifurcation."""

    total_tokens: int
    global_batch_tokens: int
    warmup_fraction: float = 0.02
    bifurcation_fraction: float = 0.75
    cooldown_fraction: float = 0.20
    min_lr_ratio: float = 0.05
    track_b_mode: str = "fork_from_track_a_wsd_plateau"
    track_b_branch_tokens_override: int | None = None
    global_batch_samples: int = 256
    seed: int = 20261207
    track_a_index_relpath: str = TRACK_A_DEFAULT_INDEX_FILENAME
    track_b_index_relpath: str = TRACK_B_DEFAULT_INDEX_FILENAME
    fork_checkpoint_filename: str = WSD_FORK_CHECKPOINT_FILENAME
    open_ended_wsd_plateau: bool = False
    warmup_tokens_override: int | None = None
    cooldown_tokens_override: int | None = None

    def __post_init__(self) -> None:
        if int(self.total_tokens) <= 0:
            raise ValueError(f"total_tokens must be > 0, got {self.total_tokens}")
        if int(self.global_batch_tokens) <= 0:
            raise ValueError(f"global_batch_tokens must be > 0, got {self.global_batch_tokens}")
        if self.warmup_tokens_override is not None:
            if int(self.warmup_tokens_override) < 0 or int(self.warmup_tokens_override) >= int(self.total_tokens):
                raise ValueError(
                    f"warmup_tokens_override must lie in [0, total_tokens), got {self.warmup_tokens_override}"
                )
        if self.cooldown_tokens_override is not None:
            if int(self.cooldown_tokens_override) <= 0 or int(self.cooldown_tokens_override) > int(self.total_tokens):
                raise ValueError(
                    f"cooldown_tokens_override must lie in (0, total_tokens], got {self.cooldown_tokens_override}"
                )
        if not bool(self.open_ended_wsd_plateau):
            if not (0.0 <= float(self.warmup_fraction) < 0.70):
                raise ValueError(f"warmup_fraction must lie in [0.0, 0.70), got {self.warmup_fraction}")
            if not (0.70 <= float(self.bifurcation_fraction) <= 0.80):
                raise ValueError(
                    f"bifurcation_fraction must lie within WSD plateau window [0.70, 0.80], got {self.bifurcation_fraction}"
                )
            if not (0.0 < float(self.cooldown_fraction) <= 0.30):
                raise ValueError(f"cooldown_fraction must lie in (0.0, 0.30], got {self.cooldown_fraction}")
            if self.cooldown_tokens_override is None and (
                float(self.bifurcation_fraction) > (1.0 - float(self.cooldown_fraction)) + 1e-12
            ):
                raise ValueError(
                    f"bifurcation_fraction ({self.bifurcation_fraction}) exceeds WSD plateau end "
                    f"1 - cooldown_fraction ({1.0 - float(self.cooldown_fraction):.4f}); fork would fall inside LR decay!"
                )
        else:
            if not (0.0 <= float(self.warmup_fraction) < 0.95):
                raise ValueError(f"warmup_fraction must lie in [0.0, 0.95), got {self.warmup_fraction}")
            if not (0.0 < float(self.bifurcation_fraction) < 1.0):
                raise ValueError(f"bifurcation_fraction must lie in (0.0, 1.0), got {self.bifurcation_fraction}")
            if not (0.0 < float(self.cooldown_fraction) < 1.0):
                raise ValueError(f"cooldown_fraction must lie in (0.0, 1.0), got {self.cooldown_fraction}")
        if not (0.0 < float(self.min_lr_ratio) <= 1.0):
            raise ValueError(f"min_lr_ratio must lie in (0.0, 1.0], got {self.min_lr_ratio}")
        if self.track_b_mode not in TRACK_B_BRANCH_MODES:
            raise ValueError(f"track_b_mode must be one of {TRACK_B_BRANCH_MODES}, got {self.track_b_mode!r}")
        if self.track_b_branch_tokens_override is not None and int(self.track_b_branch_tokens_override) <= 0:
            raise ValueError("track_b_branch_tokens_override must be > 0 when specified")
        if int(self.global_batch_samples) < 1:
            raise ValueError(f"global_batch_samples must be >= 1, got {self.global_batch_samples}")
        assert_no_forbidden_infra_strings(self.track_a_index_relpath, label="track_a_index_relpath")
        assert_no_forbidden_infra_strings(self.track_b_index_relpath, label="track_b_index_relpath")
        assert_no_forbidden_infra_strings(self.fork_checkpoint_filename, label="fork_checkpoint_filename")


def compute_wsd_lr_multiplier(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    cooldown_steps: int,
    min_lr_ratio: float = 0.05,
) -> float:
    """Evaluate WSD learning-rate multiplier in `[min_lr_ratio, 1.0]` at 0-indexed optimizer `step`."""
    s = max(0, min(int(total_steps), int(step)))
    if int(warmup_steps) > 0 and s < int(warmup_steps):
        return float(s + 1) / float(warmup_steps)
    plateau_end = int(total_steps) - int(cooldown_steps)
    if s <= plateau_end or int(cooldown_steps) <= 0:
        return 1.0
    decay_progress = float(s - plateau_end) / float(cooldown_steps)
    decay_progress = min(1.0, max(0.0, decay_progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine


def compute_wsd_token_lr_multiplier(
    realized_tokens_seen: int,
    *,
    total_tokens: int,
    warmup_tokens: int,
    cooldown_tokens: int,
    min_lr_ratio: float = 0.05,
    open_ended_wsd_plateau: bool = False,
    cooldown_start_realized_tokens: int | None = None,
    cooldown_schedule: str = "cosine",
) -> tuple[float, bool]:
    """Evaluate `(lr_multiplier, in_cooldown)` strictly from cross-rank summed `realized_tokens_seen`."""
    tok = max(0, int(realized_tokens_seen))
    min_r = float(min_lr_ratio)

    def _decay(progress: float) -> float:
        p = min(1.0, max(0.0, float(progress)))
        if cooldown_schedule == "linear":
            return min_r + (1.0 - min_r) * (1.0 - p)
        cosine = 0.5 * (1.0 + math.cos(math.pi * p))
        return min_r + (1.0 - min_r) * cosine

    if cooldown_start_realized_tokens is None and int(warmup_tokens) > 0 and tok < int(warmup_tokens):
        return max(0.0, float(tok) / float(warmup_tokens)), False

    if cooldown_start_realized_tokens is not None:
        cd_tok = max(1, int(cooldown_tokens))
        elapsed = tok - int(cooldown_start_realized_tokens)
        if elapsed <= 0:
            return 1.0, False
        return _decay(float(elapsed) / float(cd_tok)), True

    if bool(open_ended_wsd_plateau):
        return 1.0, False

    plat_end = max(int(warmup_tokens), int(total_tokens) - max(0, int(cooldown_tokens)))
    if tok <= plat_end or int(cooldown_tokens) <= 0:
        return 1.0, False
    prog = float(tok - plat_end) / float(cooldown_tokens)
    return _decay(prog), True


@dataclass(frozen=True)
class Stage3BifurcationPlan:
    """Resolved realized-token WSD schedule, step estimates, & deterministic fork cursor manifest for Track A / Track B."""

    spec: Stage3BifurcationSpec
    total_steps: int
    warmup_steps: int
    plateau_start_step: int
    plateau_end_step: int
    bifurcation_step: int
    lr_multiplier_at_bifurcation: float
    track_a_post_fork_plateau_steps: int
    track_a_cooldown_steps: int
    track_a_remaining_steps: int
    track_b_start_step: int
    track_b_warmup_steps: int
    track_b_plateau_adapt_steps: int
    track_b_cooldown_steps: int
    track_b_branch_steps: int
    track_a_fork_cursor: DataStreamCursorState
    track_b_entry_cursor: DataStreamCursorState
    warmup_tokens: int = 0
    plateau_start_tokens: int = 0
    plateau_end_tokens: int = 0
    bifurcation_tokens: int = 0
    track_a_cooldown_tokens: int = 0
    track_b_warmup_tokens: int = 0
    track_b_plateau_adapt_tokens: int = 0
    track_b_cooldown_tokens: int = 0
    track_b_branch_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return int(self.spec.total_tokens)

    def lr_multiplier_track_a(self, step: int) -> float:
        return compute_wsd_lr_multiplier(
            step,
            total_steps=self.total_steps,
            warmup_steps=self.warmup_steps,
            cooldown_steps=self.track_a_cooldown_steps,
            min_lr_ratio=self.spec.min_lr_ratio,
        )

    def lr_multiplier_track_b(self, branch_local_step: int) -> float:
        loc = max(0, min(self.track_b_branch_steps, int(branch_local_step)))
        if self.spec.track_b_mode == "from_scratch_full_budget":
            return compute_wsd_lr_multiplier(
                loc,
                total_steps=self.track_b_branch_steps,
                warmup_steps=self.track_b_warmup_steps,
                cooldown_steps=self.track_b_cooldown_steps,
                min_lr_ratio=self.spec.min_lr_ratio,
            )
        if loc <= self.track_b_plateau_adapt_steps or self.track_b_cooldown_steps <= 0:
            return 1.0
        decay_progress = float(loc - self.track_b_plateau_adapt_steps) / float(self.track_b_cooldown_steps)
        decay_progress = min(1.0, max(0.0, decay_progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        return float(self.spec.min_lr_ratio) + (1.0 - float(self.spec.min_lr_ratio)) * cosine

    def lr_multiplier_track_a_tokens(
        self,
        realized_tokens_seen: int,
        *,
        cooldown_start_realized_tokens: int | None = None,
        cooldown_schedule: str = "cosine",
    ) -> tuple[float, bool]:
        return compute_wsd_token_lr_multiplier(
            realized_tokens_seen,
            total_tokens=self.total_tokens,
            warmup_tokens=self.warmup_tokens,
            cooldown_tokens=self.track_a_cooldown_tokens,
            min_lr_ratio=self.spec.min_lr_ratio,
            open_ended_wsd_plateau=self.spec.open_ended_wsd_plateau,
            cooldown_start_realized_tokens=cooldown_start_realized_tokens,
            cooldown_schedule=cooldown_schedule,
        )

    def lr_multiplier_track_b_tokens(
        self,
        branch_realized_tokens_seen: int,
        *,
        cooldown_schedule: str = "cosine",
    ) -> tuple[float, bool]:
        loc_tok = max(0, min(int(self.track_b_branch_tokens), int(branch_realized_tokens_seen)))
        if self.spec.track_b_mode == "from_scratch_full_budget":
            return compute_wsd_token_lr_multiplier(
                loc_tok,
                total_tokens=self.track_b_branch_tokens,
                warmup_tokens=self.track_b_warmup_tokens,
                cooldown_tokens=self.track_b_cooldown_tokens,
                min_lr_ratio=self.spec.min_lr_ratio,
                open_ended_wsd_plateau=False,
                cooldown_schedule=cooldown_schedule,
            )
        if loc_tok <= int(self.track_b_plateau_adapt_tokens) or int(self.track_b_cooldown_tokens) <= 0:
            return 1.0, False
        return compute_wsd_token_lr_multiplier(
            loc_tok,
            total_tokens=self.track_b_branch_tokens,
            warmup_tokens=0,
            cooldown_tokens=self.track_b_cooldown_tokens,
            min_lr_ratio=self.spec.min_lr_ratio,
            open_ended_wsd_plateau=False,
            cooldown_start_realized_tokens=self.track_b_plateau_adapt_tokens,
            cooldown_schedule=cooldown_schedule,
        )

    def to_dict(self) -> dict[str, Any]:
        eff_bif_toks = (
            int(self.bifurcation_tokens)
            if int(self.bifurcation_tokens) > 0
            else int(self.bifurcation_step * self.spec.global_batch_tokens)
        )
        doc = {
            "schema": STAGE3_WSD_BIFURCATION_SCHEMA,
            "created_utc": _now_utc(),
            "accounting_unit": "realized_non_pad_tokens",
            "open_ended_wsd_plateau": bool(self.spec.open_ended_wsd_plateau),
            "total_tokens": int(self.spec.total_tokens),
            "global_batch_tokens": int(self.spec.global_batch_tokens),
            "global_batch_samples": int(self.spec.global_batch_samples),
            "warmup_fraction": float(self.spec.warmup_fraction),
            "bifurcation_fraction": float(self.spec.bifurcation_fraction),
            "cooldown_fraction": float(self.spec.cooldown_fraction),
            "min_lr_ratio": float(self.spec.min_lr_ratio),
            "track_b_mode": self.spec.track_b_mode,
            "warmup_tokens": int(self.warmup_tokens),
            "plateau_start_tokens": int(self.plateau_start_tokens),
            "plateau_end_tokens": int(self.plateau_end_tokens),
            "bifurcation_tokens": eff_bif_toks,
            "track_a_cooldown_tokens": int(self.track_a_cooldown_tokens),
            "track_b_warmup_tokens": int(self.track_b_warmup_tokens),
            "track_b_plateau_adapt_tokens": int(self.track_b_plateau_adapt_tokens),
            "track_b_cooldown_tokens": int(self.track_b_cooldown_tokens),
            "track_b_branch_tokens": int(self.track_b_branch_tokens),
            "total_steps": int(self.total_steps),
            "warmup_steps": int(self.warmup_steps),
            "plateau_start_step": int(self.plateau_start_step),
            "plateau_end_step": int(self.plateau_end_step),
            "bifurcation_step": int(self.bifurcation_step),
            "lr_multiplier_at_bifurcation": float(self.lr_multiplier_at_bifurcation),
            "is_strictly_inside_wsd_peak_plateau": bool(
                self.plateau_start_tokens <= eff_bif_toks <= self.plateau_end_tokens
                and abs(self.lr_multiplier_at_bifurcation - 1.0) < 1e-12
            ),
            "track_a_post_fork_plateau_steps": int(self.track_a_post_fork_plateau_steps),
            "track_a_cooldown_steps": int(self.track_a_cooldown_steps),
            "track_a_remaining_steps": int(self.track_a_remaining_steps),
            "track_b_start_step": int(self.track_b_start_step),
            "track_b_warmup_steps": int(self.track_b_warmup_steps),
            "track_b_plateau_adapt_steps": int(self.track_b_plateau_adapt_steps),
            "track_b_cooldown_steps": int(self.track_b_cooldown_steps),
            "track_b_branch_steps": int(self.track_b_branch_steps),
            "fork_checkpoint_filename": self.spec.fork_checkpoint_filename,
            "fork_checkpoint_sha256_filename": f"{self.spec.fork_checkpoint_filename}.sha256",
            "track_a_index_relpath": self.spec.track_a_index_relpath,
            "track_b_index_relpath": self.spec.track_b_index_relpath,
            "track_a_fork_cursor": self.track_a_fork_cursor.to_dict(),
            "track_b_entry_cursor": self.track_b_entry_cursor.to_dict(),
        }
        assert_no_forbidden_infra_strings(doc, label="Stage3BifurcationPlan")
        return doc


def build_wsd_bifurcation_plan(
    spec: Stage3BifurcationSpec | None = None,
    *,
    total_tokens: int | None = None,
    global_batch_tokens: int | None = None,
    warmup_fraction: float = 0.02,
    bifurcation_fraction: float = 0.75,
    cooldown_fraction: float = 0.20,
    min_lr_ratio: float = 0.05,
    track_b_mode: str = "fork_from_track_a_wsd_plateau",
    track_b_branch_tokens_override: int | None = None,
    global_batch_samples: int = 256,
    seed: int = 20261207,
    open_ended_wsd_plateau: bool = False,
    warmup_tokens_override: int | None = None,
    cooldown_tokens_override: int | None = None,
    track_a_index: DualTrackCorpusIndex | None = None,
    track_b_index: DualTrackCorpusIndex | None = None,
    output_path: Path | str | None = None,
) -> Stage3BifurcationPlan:
    """Compute realized-token WSD schedule, step estimates, and deterministic DataLoader fork cursors."""
    if spec is None:
        if total_tokens is None or global_batch_tokens is None:
            raise ValueError("Either `spec` or both `total_tokens` and `global_batch_tokens` must be provided")
        spec = Stage3BifurcationSpec(
            total_tokens=int(total_tokens),
            global_batch_tokens=int(global_batch_tokens),
            warmup_fraction=float(warmup_fraction),
            bifurcation_fraction=float(bifurcation_fraction),
            cooldown_fraction=float(cooldown_fraction),
            min_lr_ratio=float(min_lr_ratio),
            track_b_mode=str(track_b_mode),
            track_b_branch_tokens_override=track_b_branch_tokens_override,
            global_batch_samples=int(global_batch_samples),
            seed=int(seed),
            open_ended_wsd_plateau=bool(open_ended_wsd_plateau),
            warmup_tokens_override=warmup_tokens_override,
            cooldown_tokens_override=cooldown_tokens_override,
        )

    t_toks = int(spec.total_tokens)
    b_toks = int(spec.global_batch_tokens)
    total_steps = max(1, (t_toks + b_toks - 1) // b_toks)
    if total_steps < 10 and not bool(spec.open_ended_wsd_plateau):
        raise ValueError(
            f"total_steps={total_steps} is too small for WSD plateau bifurcation (requires >= 10 optimizer steps)"
        )
    if total_steps < 2:
        raise ValueError(f"total_steps={total_steps} must be >= 2")

    if spec.warmup_tokens_override is not None:
        warmup_tokens = int(spec.warmup_tokens_override)
    elif float(spec.warmup_fraction) > 0.0:
        warmup_tokens = min(
            max(0, t_toks - 1),
            max(min(b_toks, t_toks - 1), int(round(float(spec.warmup_fraction) * float(t_toks)))),
        )
    else:
        warmup_tokens = 0

    if spec.cooldown_tokens_override is not None:
        cooldown_tokens = int(spec.cooldown_tokens_override)
    else:
        cooldown_tokens = max(
            min(b_toks, t_toks),
            int(round(float(spec.cooldown_fraction) * float(t_toks))),
        )

    plateau_start_tokens = warmup_tokens
    plateau_end_tokens = t_toks - cooldown_tokens
    if plateau_end_tokens < plateau_start_tokens:
        raise ValueError(
            f"warmup_tokens ({warmup_tokens}) + cooldown_tokens ({cooldown_tokens}) exceeds total_tokens ({t_toks})"
        )

    if bool(spec.open_ended_wsd_plateau):
        bifurcation_tokens = plateau_end_tokens
    else:
        bifurcation_tokens = int(round(float(spec.bifurcation_fraction) * float(t_toks)))
        if not (plateau_start_tokens <= bifurcation_tokens <= plateau_end_tokens) or bifurcation_tokens <= 0:
            raise ValueError(
                f"bifurcation_tokens={bifurcation_tokens} falls outside WSD constant-LR plateau "
                f"[{plateau_start_tokens}, {plateau_end_tokens}] (total_tokens={t_toks})"
            )
        if warmup_tokens > 0 and bifurcation_tokens <= warmup_tokens:
            raise ValueError(
                f"bifurcation_tokens={bifurcation_tokens} must be strictly after warmup_tokens={warmup_tokens}"
            )

    warmup_steps = int(round(float(warmup_tokens) / float(b_toks))) if warmup_tokens > 0 else 0
    if warmup_tokens > 0 and warmup_steps == 0:
        warmup_steps = 1
    cooldown_steps = max(1, int(round(float(cooldown_tokens) / float(b_toks))))
    plateau_start = warmup_steps
    plateau_end = max(plateau_start, total_steps - cooldown_steps)
    bifurcation_step = min(plateau_end, max(max(1, plateau_start), int(round(float(bifurcation_tokens) / float(b_toks)))))

    if not bool(spec.open_ended_wsd_plateau):
        if not (plateau_start <= bifurcation_step <= plateau_end) or bifurcation_step <= 0 or bifurcation_step >= total_steps:
            raise ValueError(
                f"bifurcation_step={bifurcation_step} falls outside WSD constant-LR plateau "
                f"[{plateau_start}, {plateau_end}] (total_steps={total_steps})"
            )
        if warmup_steps > 0 and bifurcation_step <= warmup_steps:
            raise ValueError(
                f"bifurcation_step={bifurcation_step} must be strictly after warmup_steps={warmup_steps}"
            )

    lr_mult_at_fork, in_cd_at_fork = compute_wsd_token_lr_multiplier(
        bifurcation_tokens,
        total_tokens=t_toks,
        warmup_tokens=warmup_tokens,
        cooldown_tokens=cooldown_tokens,
        min_lr_ratio=spec.min_lr_ratio,
        open_ended_wsd_plateau=spec.open_ended_wsd_plateau,
    )
    if in_cd_at_fork or abs(lr_mult_at_fork - 1.0) > 1e-12:
        raise RuntimeError(
            f"Internal WSD invariant violated: lr_multiplier at bifurcation_tokens={bifurcation_tokens} is {lr_mult_at_fork} != 1.0"
        )

    track_a_post_fork_plateau = max(0, plateau_end - bifurcation_step)
    track_a_remaining = max(1, total_steps - bifurcation_step)

    if spec.track_b_mode == "fork_from_track_a_wsd_plateau":
        track_b_start_step = bifurcation_step
        track_b_warmup = 0
        tb_warmup_tokens = 0
        if spec.track_b_branch_tokens_override is not None:
            tb_branch_tokens = int(spec.track_b_branch_tokens_override)
            tb_cooldown_tokens = min(tb_branch_tokens, cooldown_tokens)
            tb_branch_steps = max(1, (tb_branch_tokens + b_toks - 1) // b_toks)
            tb_cooldown = min(tb_branch_steps, cooldown_steps)
        elif bool(spec.open_ended_wsd_plateau):
            default_adapt_tokens = max(b_toks, int(round(0.05 * float(t_toks))))
            tb_cooldown_tokens = cooldown_tokens
            tb_branch_tokens = default_adapt_tokens + tb_cooldown_tokens
            tb_branch_steps = max(1, (tb_branch_tokens + b_toks - 1) // b_toks)
            tb_cooldown = min(tb_branch_steps, cooldown_steps)
        else:
            tb_branch_tokens = max(1, t_toks - bifurcation_tokens)
            tb_cooldown_tokens = min(tb_branch_tokens, cooldown_tokens)
            tb_branch_steps = track_a_remaining
            tb_cooldown = min(tb_branch_steps, cooldown_steps)
        tb_plateau_adapt_tokens = max(0, tb_branch_tokens - tb_cooldown_tokens)
        tb_plateau_adapt = max(0, tb_branch_steps - tb_cooldown)
    else:
        track_b_start_step = 0
        if spec.track_b_branch_tokens_override is not None:
            tb_branch_tokens = int(spec.track_b_branch_tokens_override)
            tb_branch_steps = max(2 if spec.open_ended_wsd_plateau else 10, (tb_branch_tokens + b_toks - 1) // b_toks)
            tb_warmup_tokens = (
                int(spec.warmup_tokens_override)
                if spec.warmup_tokens_override is not None
                else (
                    min(
                        max(0, tb_branch_tokens - 1),
                        max(min(b_toks, tb_branch_tokens - 1), int(round(float(spec.warmup_fraction) * float(tb_branch_tokens)))),
                    )
                    if float(spec.warmup_fraction) > 0.0
                    else 0
                )
            )
            tb_cooldown_tokens = (
                min(tb_branch_tokens, int(spec.cooldown_tokens_override))
                if spec.cooldown_tokens_override is not None
                else max(min(b_toks, tb_branch_tokens), int(round(float(spec.cooldown_fraction) * float(tb_branch_tokens))))
            )
            track_b_warmup = int(round(tb_branch_steps * float(spec.warmup_fraction)))
            tb_cooldown = max(1, int(round(tb_branch_steps * float(spec.cooldown_fraction))))
        else:
            tb_branch_tokens = t_toks
            tb_warmup_tokens = warmup_tokens
            tb_cooldown_tokens = cooldown_tokens
            tb_branch_steps = total_steps
            track_b_warmup = warmup_steps
            tb_cooldown = cooldown_steps
        tb_plateau_adapt_tokens = max(0, tb_branch_tokens - tb_warmup_tokens - tb_cooldown_tokens)
        tb_plateau_adapt = max(0, tb_branch_steps - track_b_warmup - tb_cooldown)

    if track_a_index is not None:
        a_cursor = DataStreamCursorState.derive_from_index(
            track_a_index,
            global_step=bifurcation_step,
            global_batch_tokens=b_toks,
            global_batch_samples=spec.global_batch_samples,
            active_index_relpath=spec.track_a_index_relpath,
            rng_seed=spec.seed,
            realized_tokens_seen=bifurcation_tokens,
        )
    else:
        a_cursor = DataStreamCursorState(
            epoch=0,
            shard_cursor=0,
            sample_offset=bifurcation_step * int(spec.global_batch_samples),
            global_step=bifurcation_step,
            consumed_tokens=bifurcation_tokens,
            active_track_id=TRACK_A_ID,
            active_index_relpath=spec.track_a_index_relpath,
            rng_seed=spec.seed,
            realized_tokens_seen=bifurcation_tokens,
        )

    if spec.track_b_mode == "fork_from_track_a_wsd_plateau":
        b_cursor = a_cursor.transition_to_track_b(
            track_b_index_relpath=spec.track_b_index_relpath,
            track_b_index=track_b_index,
        )
    else:
        b_cursor = DataStreamCursorState(
            epoch=0,
            shard_cursor=0,
            sample_offset=0,
            global_step=0,
            consumed_tokens=0,
            active_track_id=TRACK_B_ID,
            active_index_relpath=spec.track_b_index_relpath,
            active_index_sha256=track_b_index.index_sha256 if track_b_index is not None else "",
            rng_seed=int(spec.seed) ^ 0x54524B42,
            forked_from_track_a_step=None,
            realized_tokens_seen=0,
        )

    plan = Stage3BifurcationPlan(
        spec=spec,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        plateau_start_step=plateau_start,
        plateau_end_step=plateau_end,
        bifurcation_step=bifurcation_step,
        lr_multiplier_at_bifurcation=lr_mult_at_fork,
        track_a_post_fork_plateau_steps=track_a_post_fork_plateau,
        track_a_cooldown_steps=cooldown_steps,
        track_a_remaining_steps=track_a_remaining,
        track_b_start_step=track_b_start_step,
        track_b_warmup_steps=track_b_warmup,
        track_b_plateau_adapt_steps=tb_plateau_adapt,
        track_b_cooldown_steps=tb_cooldown,
        track_b_branch_steps=tb_branch_steps,
        track_a_fork_cursor=a_cursor,
        track_b_entry_cursor=b_cursor,
        warmup_tokens=warmup_tokens,
        plateau_start_tokens=plateau_start_tokens,
        plateau_end_tokens=plateau_end_tokens,
        bifurcation_tokens=bifurcation_tokens,
        track_a_cooldown_tokens=cooldown_tokens,
        track_b_warmup_tokens=tb_warmup_tokens,
        track_b_plateau_adapt_tokens=tb_plateau_adapt_tokens,
        track_b_cooldown_tokens=tb_cooldown_tokens,
        track_b_branch_tokens=tb_branch_tokens,
    )
    if output_path is not None:
        write_json_with_sha256(Path(output_path), plan.to_dict())
    return plan


def save_atomic_wsd_bifurcation_fork_checkpoint(
    checkpoint_dir: Path | str,
    state_payload: Mapping[str, Any],
    *,
    plan: Stage3BifurcationPlan,
    track_a_cursor: DataStreamCursorState | None = None,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Atomically write immutable `ckpt_wsd_bifurcation_fork.pt` (+ `.sha256`) and companion fork manifest."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required to save ckpt_wsd_bifurcation_fork.pt")
    out_dir = Path(checkpoint_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / plan.spec.fork_checkpoint_filename
    manifest_path = out_dir / WSD_FORK_MANIFEST_FILENAME

    if ckpt_path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Refusing to overwrite immutable WSD bifurcation fork checkpoint: {ckpt_path}"
        )

    eff_a_cursor = track_a_cursor if track_a_cursor is not None else plan.track_a_fork_cursor
    eff_b_cursor = eff_a_cursor.transition_to_track_b(
        track_b_index_relpath=plan.spec.track_b_index_relpath,
    )
    if not eff_b_cursor.active_index_sha256 and plan.track_b_entry_cursor.active_index_sha256:
        eff_b_cursor = DataStreamCursorState.from_dict(
            {
                **eff_b_cursor.to_dict(),
                "active_index_sha256": plan.track_b_entry_cursor.active_index_sha256,
            }
        )

    actual_bif_step = int(eff_a_cursor.global_step)
    actual_bif_tokens = int(
        eff_a_cursor.consumed_tokens
        if eff_a_cursor.realized_tokens_seen is None
        else eff_a_cursor.realized_tokens_seen
    )
    actual_lr_mult = float(state_payload.get("lr_multiplier_at_fork", plan.lr_multiplier_at_bifurcation))

    wrapped_payload = {
        **dict(state_payload),
        "wsd_bifurcation": {
            "schema": STAGE3_FORK_CHECKPOINT_MANIFEST_SCHEMA,
            "bifurcation_step": actual_bif_step,
            "bifurcation_realized_tokens": actual_bif_tokens,
            "lr_multiplier_at_bifurcation": actual_lr_mult,
            "track_a_fork_cursor": eff_a_cursor.to_dict(),
            "track_b_entry_cursor": eff_b_cursor.to_dict(),
            "plan": plan.to_dict(),
        },
    }

    from .training import atomic_torch_save_streaming_sha256

    ckpt_sha = atomic_torch_save_streaming_sha256(ckpt_path, wrapped_payload)
    ckpt_size = int(ckpt_path.stat().st_size)

    fork_manifest = {
        "schema": STAGE3_FORK_CHECKPOINT_MANIFEST_SCHEMA,
        "created_utc": _now_utc(),
        "checkpoint_file": ckpt_path.name,
        "checkpoint_size_bytes": ckpt_size,
        "checkpoint_sha256": ckpt_sha,
        "bifurcation_step": actual_bif_step,
        "bifurcation_realized_tokens": actual_bif_tokens,
        "lr_multiplier_at_bifurcation": actual_lr_mult,
        "source_index_relpath": plan.spec.track_a_index_relpath,
        "target_track_b_index_relpath": plan.spec.track_b_index_relpath,
        "track_a_fork_cursor": eff_a_cursor.to_dict(),
        "track_b_entry_cursor": eff_b_cursor.to_dict(),
    }
    assert_no_forbidden_infra_strings(fork_manifest, label="ckpt_wsd_bifurcation_fork_manifest")
    write_json_with_sha256(manifest_path, fork_manifest)
    return fork_manifest


def load_verified_wsd_bifurcation_fork_checkpoint(
    checkpoint_path: Path | str,
    *,
    map_location: str = "cpu",
) -> tuple[dict[str, Any], DataStreamCursorState]:
    """Verify `ckpt_wsd_bifurcation_fork.pt.sha256` and return `(checkpoint_dict, track_b_entry_cursor)`."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required to load ckpt_wsd_bifurcation_fork.pt")
    ckpt_p = Path(checkpoint_path).resolve()
    sha_p = Path(f"{ckpt_p}.sha256")
    if not ckpt_p.is_file() or not sha_p.is_file():
        raise RuntimeError(f"Missing WSD bifurcation fork checkpoint or .sha256 sidecar: {ckpt_p}")

    expected_tokens = sha_p.read_text(encoding="utf-8").strip().split()
    actual_sha = sha256_file(ckpt_p)
    if not expected_tokens or expected_tokens[0] != actual_sha:
        raise RuntimeError(
            f"SHA-256 verification failed for WSD fork checkpoint {ckpt_p}: "
            f"expected {expected_tokens[:1]}, got {actual_sha}"
        )

    payload = torch.load(ckpt_p, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "wsd_bifurcation" not in payload:
        raise RuntimeError(f"Checkpoint {ckpt_p} is missing mandatory 'wsd_bifurcation' metadata block")
    fork_meta = payload["wsd_bifurcation"]
    b_cursor = DataStreamCursorState.from_dict(fork_meta["track_b_entry_cursor"])
    if b_cursor.active_track_id != TRACK_B_ID:
        raise RuntimeError(f"Expected Track B entry cursor in fork checkpoint, got {b_cursor.active_track_id!r}")
    return payload, b_cursor


__all__ = [
    "CONFIDENCE_TABLE_DTYPE",
    "CONFIDENCE_TABLE_SCHEMA",
    "STRUCTURE_CONFIDENCE_KINDS",
    "StructureConfidenceTable",
    "CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT",
    "CORPUS_TRACK_ZERO_LEAKAGE",
    "DataStreamCursorState",
    "DualTrackCorpusIndex",
    "IndexedPanModalDataset",
    "ORIGIN_TRACK_A_BASE",
    "ORIGIN_TRACK_B_COMPLEMENT",
    "SEQ_BASE_DIRNAME",
    "SEQ_COMPLEMENT_DIRNAME",
    "STAGE3_FORK_CHECKPOINT_MANIFEST_SCHEMA",
    "STAGE3_TRACK_A_INDEX_SCHEMA",
    "STAGE3_TRACK_B_INDEX_SCHEMA",
    "STAGE3_WSD_BIFURCATION_SCHEMA",
    "STRUCT3D_BASE_DIRNAME",
    "STRUCT3D_COMPLEMENT_DIRNAME",
    "ShardSampleLocation",
    "ShardTokenLocation",
    "Stage3BifurcationPlan",
    "Stage3BifurcationSpec",
    "TRACK_A_DEFAULT_INDEX_FILENAME",
    "TRACK_A_ID",
    "TRACK_B_BRANCH_MODES",
    "TRACK_B_DEFAULT_INDEX_FILENAME",
    "TRACK_B_ID",
    "VALID_CORPUS_TRACKS",
    "WSD_BIFURCATION_DEFAULT_FILENAME",
    "WSD_FORK_CHECKPOINT_FILENAME",
    "WSD_FORK_MANIFEST_FILENAME",
    "build_stage3_dual_track_indices",
    "build_track_a_zero_leakage_index",
    "build_track_b_open_comparable_index",
    "build_wsd_bifurcation_plan",
    "compute_wsd_lr_multiplier",
    "compute_wsd_token_lr_multiplier",
    "load_and_verify_shard_manifest",
    "load_holdout_sha256_sets",
    "load_verified_wsd_bifurcation_fork_checkpoint",
    "save_atomic_wsd_bifurcation_fork_checkpoint",
    "validate_open_complement_shard",
    "validate_track_a_zero_leakage_shard",
    "verify_staged_shard",
]
