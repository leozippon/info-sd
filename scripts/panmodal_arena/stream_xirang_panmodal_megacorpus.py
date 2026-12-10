#!/usr/bin/env python3
"""Distributed Zero-Leakage Pan-Modal Megacorpus Streamer & LAN Shard Hub for Xirang.

Provides self-contained subcommands with hard `os.statvfs` root-overlay protection:
  1. `prepare-shield`: Packages the consolidated 3-Layer Decontamination Shield
     (`layer1_forbidden_sigs.txt`, `layer1_forbidden_accs.txt.gz`, `layer1_clean_acc_fam.tsv.gz`,
     `holdout_sha256.bin`, `strict_30.dmnd`, `homolog_50.dmnd`, `foldseek_targets/` + target map,
     plus `diamond` and `foldseek` binaries) onto `/dev/shm/liuzipeng/megacorpus_shield/`.
  2. `hub-server`: Runs on the shared-volume storage node (`/home/dataset-assist-0/liuzipeng/s3_5_panmodal_megacorpus/`),
     receiving compact binary memmap shards over the datacenter LAN, verifying per-file SHA-256 seals once on
     upload (cached thereafter), atomically committing `seq_shards/` and `struct3d_shards/`, updating
     `build_progress.json`, and serving a leased work queue (`/work_pop`, `/work_renew`, `/work_ack`; expired
     leases are reclaimed, and a stale lease token can neither renew nor ack).
  3. `stream-struct3d`: Streams EBI AlphaFold v6 tarballs (`swissprot_pdb_v6.tar` + `UP*_v6.tar`) and
     `CATH-S40` via `curl` -> streaming `tarfile.open(..., mode='r|*')` -> 4-atom `[N, CA, C, O]` +
     `mean_plddt >= 75.0` + `50 <= L <= 1024` + Layer-1 -> batches of `~25,000` through Layer-2
     `DIAMOND --ultra-sensitive --masking 0` and Layer-3 `Foldseek` (`TM < 0.50 & LDDT < 0.60` + `3Di`) ->
     publishes compact binary `struct3d_shards` and deletes `/dev/shm` scratch files immediately.
  4. `stream-sequences`: Streams `UniRef90` (`121.5M` clusters via FASTA/TSV stream or chunk spool) and
     `OMG_prot50` (`32` parquet shards via multi-range HTTP download), filtering `50 <= L <= 1024`,
     `AA20`, Shannon entropy `H >= 2.85`, exact 64-bit/SHA-256 deduplication, Layer-1 purge, and
     Layer-2 `DIAMOND --ultra-sensitive --masking 0` -> emits compact `uint8` memmap `seq_shards`.
     Named sources are fail-closed: terminal `*` is stripped, internal stops reject the record, a non-empty
     source that yields 0 records raises, MGnify `FL=0` fragments can be split off Track A, and every shard
     carries exactly one `source_tag`. Predicted Foldseek-DB structures need a per-entry pLDDT (and pTM) map.
  5. `extend-shield`: Seals a new shield = existing shield + delta targets (new homolog panels, CATH 4.2
     held-out chains at all three layers), recording the predecessor and the delta files in `lineage`.
  6. `delta-screen`: Screens one sealed Track A shard against only a shield delta (Layer-2, plus Layer-3 for
     3D) and writes the receipt the index builder requires for shards sealed against the predecessor.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
import concurrent.futures
import csv
from datetime import datetime, timezone
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

# Enforce zero GPU visibility before importing torch via megacorpus
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import importlib.util
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import types  # noqa: E402

if importlib.util.find_spec("torch") is None:
    # Allow lightweight 0-GPU storage hub nodes without PyTorch to load `megacorpus.py`
    for _pkg_name, _pkg_rel in (
        ("src", "src"),
        ("src.infosd", "src/infosd"),
        ("src.infosd.panmodal_arena", "src/infosd/panmodal_arena"),
    ):
        if _pkg_name not in sys.modules:
            _mod = types.ModuleType(_pkg_name)
            _mod.__path__ = [str(REPO_ROOT / _pkg_rel)]  # type: ignore[attr-defined]
            sys.modules[_pkg_name] = _mod

from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
    CORPUS_TRACK_ZERO_LEAKAGE,
    SEQ_BASE_DIRNAME,
    SEQ_COMPLEMENT_DIRNAME,
    STRUCT3D_BASE_DIRNAME,
    STRUCT3D_COMPLEMENT_DIRNAME,
    VALID_CORPUS_TRACKS,
)
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    ALPHAFOLD_CDN_PDB_V6_TEMPLATE,
    ATOM_ORDER,
    CANONICAL_EBI_AFDB_V6_TARBALLS,
    Layer1ShieldIndex,
    MEGACORPUS_PROGRESS_SCHEMA,
    MEGACORPUS_SEQ_SHARD_SCHEMA,
    MEGACORPUS_SHIELD_MANIFEST_SCHEMA,
    MEGACORPUS_STRUCT3D_SHARD_SCHEMA,
    OMG_PROT50_HF_OFFICIAL_TEMPLATE,
    OMG_PROT50_NUM_SHARDS,
    SequenceMegacorpusShard,
    StreamingCandidate3D,
    Struct3DMegacorpusShard,
    UNIREF90_UNIPROT_HTTPS_URL,
    assert_safe_storage_mount,
    assert_scratch_budget,
    collect_decontamination_shield_fingerprints,
    decode_tokens_u8,
    encode_aa20_bytes,
    enforce_cpu_only_worker_limits,
    extract_uniprot_accession,
    family_str_to_uint32,
    is_family_forbidden,
    iter_afdb_tar_stream,
    iter_foldseek_flat_db,
    load_afdb_cluster_rep_plddt_map,
    load_entry_quality_tsv,
    measure_directory_gib,
    normalize_family_id,
    parse_ncaco_pdb_bytes,
    partition_afdb_tarballs_balanced,
    run_diamond_against_prebuilt_dmnd,
    screen_batch_layer2_diamond,
    screen_batch_layer3_foldseek_and_3di,
    seq_sha256_bytes32,
    shannon_entropy_bits_tokens,
    verify_sealed_shard_dir,
    write_ncaco_pdb_for_foldseek,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
    EXPERIMENTAL_PLDDT_PROVENANCE,
    SOURCE_RECORD_KINDS,
)
from src.infosd.supply_demand.corpus import (  # noqa: E402
    AA20_SET,
    CATH_H_RE,
    AnnotatedSequence,
    cath_topology_of,
    load_packed_split_npz,
    seq_sha256,
    sha256_file,
)
from src.infosd.supply_demand.spec import assert_no_forbidden_infra_strings  # noqa: E402


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(msg: str, log_path: Path | None = None) -> None:
    line = f"[{_now_utc()}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


ALLOWED_SHARD_UPLOAD_KINDS: tuple[str, ...] = (
    SEQ_BASE_DIRNAME,
    STRUCT3D_BASE_DIRNAME,
    SEQ_COMPLEMENT_DIRNAME,
    STRUCT3D_COMPLEMENT_DIRNAME,
)


def _collect_l1_exact_holdout_fingerprint(shield_dir: Path) -> dict[str, dict[str, Any]]:
    """Verify mandatory non-empty `holdout_sha256.bin` for `open_comparable_complement` shards."""
    s_dir = Path(shield_dir)
    hp = s_dir / "holdout_sha256.bin"
    if not hp.is_file():
        raise RuntimeError(f"Missing mandatory Layer-1 holdout_sha256.bin shield file: {hp}")
    sz = int(hp.stat().st_size)
    if sz < 32 or (sz % 32) != 0:
        raise RuntimeError(f"Empty or corrupt Layer-1 holdout_sha256.bin {hp}: size={sz} bytes")
    sm_path = s_dir / "shield_manifest.json"
    if sm_path.is_file():
        try:
            sm_doc = json.loads(sm_path.read_text(encoding="utf-8"))
            pre = sm_doc.get("shield_files", {}).get("holdout_sha256.bin")
            if isinstance(pre, Mapping) and int(pre.get("size_bytes", -1)) == sz and len(str(pre.get("sha256", ""))) == 64:
                return {"holdout_sha256.bin": {"size_bytes": sz, "sha256": str(pre["sha256"])}}
        except Exception:
            pass
    return {"holdout_sha256.bin": {"size_bytes": sz, "sha256": sha256_file(hp)}}


def _build_exact_only_layer1_shield(full_layer1: Layer1ShieldIndex) -> Layer1ShieldIndex:
    """Retain mandatory L1 exact benchmark-test SHA-256 exclusion while unlocking homologous families."""
    if not full_layer1.holdout_sha256_b32:
        raise RuntimeError("Layer-1 exact holdout_sha256_b32 set is empty; refusing to run open_comparable_complement!")
    return Layer1ShieldIndex(
        forbidden_sigs=frozenset(),
        forbidden_accs=set(),
        clean_acc_to_fam=full_layer1.clean_acc_to_fam.without(labels=("FORBIDDEN", "FORBIDDEN_BRIDGE")),
        holdout_sha256_b32=full_layer1.holdout_sha256_b32,
        holdout_hash64=full_layer1.holdout_hash64,
    )


class SortedU64Set:
    """Zero-Python-object sorted `uint64` membership set (~8 bytes/hash vs ~88 bytes in `set[int]`)."""

    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray | None = None) -> None:
        if arr is None or int(arr.size) == 0:
            self._arr = np.empty(0, dtype=np.uint64)
        else:
            u = np.ascontiguousarray(arr, dtype=np.uint64)
            u.sort()
            self._arr = u

    def __len__(self) -> int:
        return int(self._arr.size)

    def __bool__(self) -> bool:
        return bool(self._arr.size > 0)

    def __contains__(self, item: object) -> bool:
        n = int(self._arr.size)
        if n == 0 or not isinstance(item, (int, np.integer)):
            return False
        val = np.uint64(int(item) & 0xFFFFFFFFFFFFFFFF)
        idx = int(np.searchsorted(self._arr, val, side="left"))
        return idx < n and bool(self._arr[idx] == val)


def _load_existing_track_a_seq_hashes(
    *,
    local_megacorpus_dir: Path | None,
    hub_url: str | None = None,
    hub_token: str = "",
) -> SortedU64Set:
    """Load `seq_hash64` values already stored in Track A `seq_shards/` into a compact `SortedU64Set`."""
    arrays: list[np.ndarray] = []
    if local_megacorpus_dir is not None:
        seq_root = Path(local_megacorpus_dir) / SEQ_BASE_DIRNAME
        if seq_root.is_dir():
            for d in sorted(seq_root.iterdir()):
                if not d.is_dir() or d.name.startswith("."):
                    continue
                doc = verify_sealed_shard_dir(d)
                if doc is None or doc.get("schema") != MEGACORPUS_SEQ_SHARD_SCHEMA:
                    continue
                n_s = int(doc["n_sequences"])
                h_p = d / "seq_hash64.bin"
                if n_s > 0 and h_p.is_file():
                    arrays.append(np.fromfile(h_p, dtype=np.uint64, count=n_s))
    if hub_url:
        headers: dict[str, str] = {}
        if hub_token:
            headers["X-Megacorpus-Token"] = hub_token
        req = urllib.request.Request(
            f"{hub_url.rstrip('/')}/existing_hashes/{SEQ_BASE_DIRNAME}",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            clen = int(resp.headers.get("Content-Length") or 0)
            if clen > 0:
                if clen % 8 != 0:
                    raise RuntimeError(f"Corrupt seq_hash64 Content-Length from Hub ({clen} bytes)")
                buf = bytearray(clen)
                mv = memoryview(buf)
                off = 0
                while off < clen:
                    got = resp.readinto(mv[off:])
                    if not got:
                        raise RuntimeError(f"Truncated seq_hash64 stream from Hub ({off}/{clen} bytes)")
                    off += int(got)
                arrays.append(np.frombuffer(buf, dtype=np.uint64).copy())
                del mv, buf
            else:
                raw = resp.read()
                if len(raw) % 8 != 0:
                    raise RuntimeError(f"Corrupt seq_hash64 stream from Hub ({len(raw)} bytes)")
                if raw:
                    arrays.append(np.frombuffer(raw, dtype=np.uint64).copy())
    if not arrays:
        return SortedU64Set()
    merged = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
    del arrays
    return SortedU64Set(merged)


def _load_existing_track_a_struct3d_shas(
    *,
    local_megacorpus_dir: Path | None,
    hub_url: str | None = None,
    hub_token: str = "",
) -> set[bytes]:
    """Load 32-byte `seq_sha256` digests already stored in Track A `struct3d_shards/` (locally and/or via LAN Hub)."""
    out: set[bytes] = set()
    if local_megacorpus_dir is not None:
        s3d_root = Path(local_megacorpus_dir) / STRUCT3D_BASE_DIRNAME
        if s3d_root.is_dir():
            for d in sorted(s3d_root.iterdir()):
                if not d.is_dir() or d.name.startswith("."):
                    continue
                doc = verify_sealed_shard_dir(d)
                if doc is None or doc.get("schema") != MEGACORPUS_STRUCT3D_SHARD_SCHEMA:
                    continue
                n_c = int(doc["n_chains"])
                sha_p = d / "seq_sha256.bin"
                if n_c > 0 and sha_p.is_file():
                    mm = np.memmap(sha_p, dtype=np.uint8, mode="r", shape=(n_c, 32))
                    for idx_c in range(n_c):
                        out.add(bytes(mm[idx_c]))
    if hub_url:
        headers: dict[str, str] = {}
        if hub_token:
            headers["X-Megacorpus-Token"] = hub_token
        req = urllib.request.Request(
            f"{hub_url.rstrip('/')}/existing_hashes/{STRUCT3D_BASE_DIRNAME}",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
        if len(raw) % 32 != 0:
            raise RuntimeError(f"Corrupt seq_sha256 stream from Hub ({len(raw)} bytes)")
        for off in range(0, len(raw), 32):
            out.add(raw[off : off + 32])
    return out


def _extract_complement_3di_batch(
    foldseek_bin: Path | None,
    candidates_3d: Sequence[StreamingCandidate3D],
    work_dir: Path,
    *,
    threads: int = 16,
    existing_3di_by_b32: Mapping[bytes, np.ndarray] | None = None,
) -> list[tuple[StreamingCandidate3D, np.ndarray]]:
    """Extract aligned `uint8[L]` Foldseek `3Di` tokens for complement 3D backbones without L3 homology eviction."""
    from src.infosd.multimodal.data import discretize_local_3di_fallback, encode_3di_sequence

    if not candidates_3d:
        return []
    threads_capped = max(1, min(24, int(threads)))
    batch_work = Path(tempfile.mkdtemp(prefix="fs_comp_3di_", dir=str(work_dir)))
    need_dir = batch_work / "need_3di"
    need_dir.mkdir(parents=True, exist_ok=True)
    try:
        cached_z1: dict[int, np.ndarray] = {}
        valid_idx_map: dict[int, list[int]] = {}
        use_fs = foldseek_bin is not None and foldseek_bin.is_file() and os.access(foldseek_bin, os.X_OK)

        for idx, cand in enumerate(candidates_3d):
            L = len(cand.sequence)
            prev_z = existing_3di_by_b32.get(cand.seq_sha256_b32) if existing_3di_by_b32 else None
            if prev_z is not None and int(prev_z.shape[0]) == L:
                cached_z1[idx] = np.asarray(prev_z, dtype=np.uint8)
            elif cand.precomputed_3di_u8 is not None and int(cand.precomputed_3di_u8.shape[0]) == L:
                cached_z1[idx] = np.asarray(cand.precomputed_3di_u8, dtype=np.uint8)
            elif use_fs:
                qkey = f"q_{idx:06d}"
                v_idx = write_ncaco_pdb_for_foldseek(
                    need_dir / f"{qkey}.pdb",
                    cand.sequence,
                    cand.coords_ncaco,
                    cand.coord_mask,
                    cand.plddt,
                    min_residues=20,
                )
                if v_idx:
                    valid_idx_map[idx] = v_idx

        raw_3di_by_idx: dict[int, str] = {}
        if valid_idx_map and use_fs and foldseek_bin is not None:
            desc_tsv = batch_work / "desc.tsv"
            subprocess.run(
                [
                    str(foldseek_bin),
                    "structureto3didescriptor",
                    str(need_dir),
                    str(desc_tsv),
                    "--threads",
                    str(threads_capped),
                    "-v",
                    "0",
                ],
                check=True,
            )
            if desc_tsv.is_file():
                with desc_tsv.open("r", encoding="utf-8", buffering=1 << 20) as fh:
                    for line in fh:
                        cols = line.rstrip("\n").split("\t")
                        if len(cols) >= 3:
                            stem = cols[0].split()[0].removesuffix(".pdb")
                            if stem.startswith("q_") and stem[2:].isdigit():
                                raw_3di_by_idx[int(stem[2:])] = cols[2].strip().upper()

        out: list[tuple[StreamingCandidate3D, np.ndarray]] = []
        for idx, cand in enumerate(candidates_3d):
            L = len(cand.sequence)
            if idx in cached_z1:
                out.append((cand, cached_z1[idx]))
                continue
            fs_str = raw_3di_by_idx.get(idx)
            if fs_str is not None and len(fs_str) == L:
                out.append((cand, np.asarray(encode_3di_sequence(fs_str), dtype=np.uint8)))
                continue
            ca_xyz = np.asarray(cand.coords_ncaco[:, 1, :], dtype=np.float32)
            z1 = np.asarray(encode_3di_sequence(discretize_local_3di_fallback(ca_xyz, cand.coord_mask)), dtype=np.uint8)
            v_idx_list = valid_idx_map.get(idx, [])
            if fs_str is not None and len(fs_str) == len(v_idx_list) and v_idx_list:
                z1[np.asarray(v_idx_list, dtype=np.int64)] = encode_3di_sequence(fs_str)
            out.append((cand, z1))
        return out
    finally:
        shutil.rmtree(batch_work, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 1. Consolidated 3-Layer Decontamination Shield Packager
# --------------------------------------------------------------------------- #


def _write_fasta(path: Path, pairs: Iterable[tuple[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", buffering=1 << 20) as fh:
        for sid, sq in pairs:
            fh.write(f">{sid}\n{sq}\n")
            n += 1
    return n


def prepare_consolidated_3layer_shield(
    *,
    shield_dir: Path,
    work_dir: Path,
    s3_4_bundle_dir: Path,
    diamond_bin: Path,
    foldseek_tarball_or_bin: Path,
    wt_backbones_3d_dir: Path | None = None,
    wt_scope: str = "all_10294",
    s2_2_bundle_dir: Path | None = None,
    afdb_dir: Path | None = None,
    panmodal_panels_dir: Path | None = None,
    interpro_dir: Path | None = None,
    stage2_root: Path | None = None,
    open_audit_root: Path | None = None,
    mm3d_root: Path | None = None,
    uniref50_cath_parquet: Path | None = None,
    proteingym_csv: Path | None = None,
    domainome_zip: Path | None = None,
    precomputed_layer1_dir: Path | None = None,
    per_fam_acc_cap: int = 4096,
    threads: int = 24,
    min_free_gib: float = 80.0,
    forbid_root_overlay: bool = True,
) -> dict[str, Any]:
    """Build self-contained Layer-1/2/3 shield package (`strict_30.dmnd`, `homolog_50.dmnd`, Foldseek DB, binaries)."""
    from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import (
        FoldseekShieldTarget,
        build_layer1_forbidden_signatures,
        decode_packed_store_fast,
        extract_domainome_wildtypes,
        load_existing_s2_2_3di_and_chains,
        load_wt_backbones_3d_shield_targets,
        parse_afdb_ncaco_pdb_gz,
        parse_interpro_xml_links,
        stream_protein2ipr_layer1_index,
    )
    from src.infosd.multimodal.data import ensure_foldseek_binary

    assert_safe_storage_mount(shield_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)
    assert_safe_storage_mount(work_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)

    shield_dir = shield_dir.resolve()
    work_dir = work_dir.resolve()
    bin_dir = shield_dir / "bin"
    for d in (shield_dir, bin_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Stage DIAMOND and Foldseek binaries into shield_dir/bin
    if not diamond_bin.is_file():
        raise FileNotFoundError(f"Missing DIAMOND binary: {diamond_bin}")
    staged_diamond = bin_dir / "diamond"
    if staged_diamond.resolve() != diamond_bin.resolve():
        shutil.copy2(diamond_bin, staged_diamond)
        staged_diamond.chmod(0o755)

    if foldseek_tarball_or_bin.name.endswith((".tar.gz", ".tgz")):
        fs_extracted = ensure_foldseek_binary(foldseek_tarball_or_bin, work_dir / "foldseek_extract")
    else:
        fs_extracted = foldseek_tarball_or_bin
    if not fs_extracted.is_file():
        raise FileNotFoundError(f"Missing Foldseek binary: {fs_extracted}")
    staged_foldseek = bin_dir / "foldseek"
    if staged_foldseek.resolve() != fs_extracted.resolve():
        shutil.copy2(fs_extracted, staged_foldseek)
        staged_foldseek.chmod(0o755)

    # Assemble held-out topologies, superfamilies, and Layer-2 sequence targets
    held_out_cath_t: set[str] = set()
    held_out_cath_h: set[str] = set()
    unseen_fold_accs: set[str] = set()
    eval_unseen_list: list[AnnotatedSequence] = []
    seen_eval_shas: set[str] = set()

    s34_manifest_p = s3_4_bundle_dir / "bundle_manifest.json"
    if s34_manifest_p.is_file():
        s34_doc = json.loads(s34_manifest_p.read_text(encoding="utf-8"))
        held_out_cath_t.update(str(x) for x in s34_doc.get("unseen_fold_topologies", []) if x)

    s34_uf_npz = s3_4_bundle_dir / "splits/eval_unseen_fold.npz"
    if s34_uf_npz.is_file():
        uf_store, uf_meta = load_packed_split_npz(s34_uf_npz)
        for idx, sq in enumerate(decode_packed_store_fast(uf_store)):
            sid = str(uf_meta["ids"][idx])
            ch = str(uf_meta["cath_h"][idx])
            ct = str(uf_meta["cath_t"][idx]) or (cath_topology_of(ch) if CATH_H_RE.match(ch) else "")
            if ch:
                held_out_cath_h.add(ch)
            if ct:
                held_out_cath_t.add(ct)
            acc = extract_uniprot_accession(sid)
            if acc:
                unseen_fold_accs.add(acc)
            sh = seq_sha256(sq)
            if sh not in seen_eval_shas:
                seen_eval_shas.add(sh)
                eval_unseen_list.append(AnnotatedSequence(seq_id=sid, sequence=sq, cath_h=ch, cath_t=ct))

    oa_unseen: list[dict[str, Any]] = []
    oa_homolog: list[dict[str, Any]] = []
    oa_paired3d: list[dict[str, Any]] = []
    if open_audit_root is not None and open_audit_root.is_dir():
        for fn, dst in (
            ("splits/unseen_fold.jsonl", oa_unseen),
            ("splits/unseen_homolog.jsonl", oa_homolog),
            ("splits/paired_3d_panel.jsonl", oa_paired3d),
        ):
            fp = open_audit_root / fn
            if fp.is_file():
                for ln in fp.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        dst.append(json.loads(ln))
        for rec in oa_unseen:
            ch = str(rec.get("cath_h") or "")
            ct = str(rec.get("cath_t") or (cath_topology_of(ch) if CATH_H_RE.match(ch) else ""))
            if ch:
                held_out_cath_h.add(ch)
            if ct:
                held_out_cath_t.add(ct)
            if rec.get("accession"):
                unseen_fold_accs.add(extract_uniprot_accession(str(rec["accession"])))

    ms_domains: list[dict[str, Any]] = []
    pg_assays: list[dict[str, Any]] = []
    contacts_s2: list[dict[str, Any]] = []
    contacts_mm: list[dict[str, Any]] = []

    bench_stage2 = None
    if stage2_root is not None and (stage2_root / "benchmarks").is_dir():
        bench_stage2 = stage2_root / "benchmarks"
    elif (s3_4_bundle_dir / "benchmarks").is_dir():
        bench_stage2 = s3_4_bundle_dir / "benchmarks"

    if bench_stage2 is not None:
        if (bench_stage2 / "megascale_ddg.json.gz").is_file():
            with gzip.open(bench_stage2 / "megascale_ddg.json.gz", "rt", encoding="utf-8") as fh:
                ms_domains = json.load(fh).get("domains", [])
            for dom in ms_domains:
                if dom.get("stratum") == "unseen_fold_natural":
                    for ct in dom.get("cath_topologies", []) or []:
                        if ct:
                            held_out_cath_t.add(str(ct))
        if (bench_stage2 / "proteingym_substitutions.json.gz").is_file():
            with gzip.open(bench_stage2 / "proteingym_substitutions.json.gz", "rt", encoding="utf-8") as fh:
                pg_assays = json.load(fh).get("assays", [])
            for assay in pg_assays:
                if assay.get("fold_stratum") == "unseen_fold" and assay.get("cath_topology"):
                    held_out_cath_t.add(str(assay["cath_topology"]))
        if (bench_stage2 / "unseen_fold_contacts_meta.json").is_file():
            contacts_s2 = json.loads(
                (bench_stage2 / "unseen_fold_contacts_meta.json").read_text(encoding="utf-8")
            ).get("domains", [])
            for dom in contacts_s2:
                if dom.get("cath_topology"):
                    held_out_cath_t.add(str(dom["cath_topology"]))

    if mm3d_root is not None and (mm3d_root / "benchmarks/unseen_fold_contacts_meta.json").is_file():
        contacts_mm = json.loads(
            (mm3d_root / "benchmarks/unseen_fold_contacts_meta.json").read_text(encoding="utf-8")
        ).get("domains", [])
        for dom in contacts_mm:
            if dom.get("cath_topology"):
                held_out_cath_t.add(str(dom["cath_topology"]))

    acc_to_cath_single: dict[str, str] = {}
    multidomain_cath_accs: set[str] = set()
    if interpro_dir is not None and (interpro_dir / "cath_superfamily.tsv").is_file():
        seen_c: dict[str, str] = {}
        with (interpro_dir / "cath_superfamily.tsv").open("r", encoding="utf-8") as fh:
            for idx_l, ln in enumerate(fh):
                pts = ln.rstrip("\n").split("\t")
                if len(pts) < 2 or (idx_l == 0 and not CATH_H_RE.match(pts[1])):
                    continue
                acc, ch = pts[0], pts[1]
                if not CATH_H_RE.match(ch):
                    continue
                if cath_topology_of(ch) in held_out_cath_t:
                    held_out_cath_h.add(ch)
                if acc not in seen_c:
                    seen_c[acc] = ch
                elif seen_c[acc] != ch:
                    multidomain_cath_accs.add(acc)
        acc_to_cath_single = {a: h for a, h in seen_c.items() if a not in multidomain_cath_accs}

    if uniref50_cath_parquet is not None and uniref50_cath_parquet.is_file():
        tbl = pq.read_table(uniref50_cath_parquet, columns=["accession", "cath_h", "cath_t", "is_multidomain"])
        for acc, ch, ct, is_m in zip(
            tbl.column("accession").to_pylist(),
            tbl.column("cath_h").to_pylist(),
            tbl.column("cath_t").to_pylist(),
            tbl.column("is_multidomain").to_pylist(),
        ):
            if ct and ct in held_out_cath_t and ch:
                held_out_cath_h.add(str(ch))
            if not acc:
                continue
            if is_m:
                multidomain_cath_accs.add(str(acc))
                acc_to_cath_single.pop(str(acc), None)
            elif ch and str(acc) not in multidomain_cath_accs:
                acc_to_cath_single.setdefault(str(acc), str(ch))
        del tbl

    sig_to_iprs: dict[str, set[str]] = defaultdict(set)
    ipr_to_sigs: dict[str, set[str]] = defaultdict(set)
    unseen_fold_pfams: set[str] = set()
    acc_to_pfam_single: dict[str, str] = {}
    pfam_bridge_accs: set[str] = set()

    if interpro_dir is not None and interpro_dir.is_dir():
        sig_to_iprs, ipr_to_sigs = parse_interpro_xml_links(interpro_dir / "interpro.xml.gz")
        pf_tsv = interpro_dir / "pfam_residue.tsv"
        if pf_tsv.is_file():
            acc_pfs: dict[str, set[str]] = defaultdict(set)
            with pf_tsv.open("r", encoding="utf-8") as fh:
                for idx_l, ln in enumerate(fh):
                    pts = ln.rstrip("\n").split("\t")
                    if len(pts) >= 4 and not (idx_l == 0 and not pts[3].startswith("PF")):
                        acc_pfs[pts[0]].add(pts[3])
            for u_acc in unseen_fold_accs:
                unseen_fold_pfams.update(acc_pfs.get(u_acc, set()))
            for acc, pfs in acc_pfs.items():
                if len(pfs) == 1:
                    acc_to_pfam_single[acc] = next(iter(pfs))
                elif len(pfs) > 1 and any(pf in unseen_fold_pfams for pf in pfs):
                    pfam_bridge_accs.add(acc)

    forbidden_sigs = build_layer1_forbidden_signatures(
        held_out_cath_t,
        held_out_cath_h,
        sig_to_iprs,
        ipr_to_sigs,
        unseen_fold_pfams=unseen_fold_pfams,
    )

    # Layer-1 accession index (from precomputed cache or protein2ipr.dat.gz)
    if (
        precomputed_layer1_dir is not None
        and (precomputed_layer1_dir / "layer1_forbidden_accs.txt.gz").is_file()
        and (precomputed_layer1_dir / "layer1_clean_acc_fam.tsv.gz").is_file()
    ):
        if (precomputed_layer1_dir / "layer1_forbidden_sigs.txt").is_file():
            for ln in (precomputed_layer1_dir / "layer1_forbidden_sigs.txt").read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    forbidden_sigs.add(ln.strip())
        if precomputed_layer1_dir.resolve() != shield_dir.resolve():
            shutil.copy2(precomputed_layer1_dir / "layer1_forbidden_accs.txt.gz", shield_dir / "layer1_forbidden_accs.txt.gz")
            shutil.copy2(precomputed_layer1_dir / "layer1_clean_acc_fam.tsv.gz", shield_dir / "layer1_clean_acc_fam.tsv.gz")
        with gzip.open(shield_dir / "layer1_forbidden_accs.txt.gz", "rt", encoding="utf-8") as fh:
            n_forb_accs = sum(1 for ln in fh if ln.strip())
        with gzip.open(shield_dir / "layer1_clean_acc_fam.tsv.gz", "rt", encoding="utf-8") as fh:
            n_clean_accs = sum(1 for ln in fh if ln.strip())
    else:
        ipr_gz = (interpro_dir / "protein2ipr.dat.gz") if interpro_dir is not None else Path("/nonexistent")
        forb_p, clean_p, _ = stream_protein2ipr_layer1_index(
            ipr_gz,
            forbidden_sigs,
            work_dir,
            per_fam_acc_cap=per_fam_acc_cap,
        )
        forbidden_accs: set[str] = set(unseen_fold_accs) | multidomain_cath_accs | pfam_bridge_accs
        with forb_p.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    forbidden_accs.add(ln.strip())
        for acc, ch in list(acc_to_cath_single.items()):
            if is_family_forbidden(f"CATH:{ch}", forbidden_sigs):
                forbidden_accs.add(acc)
                del acc_to_cath_single[acc]
        for acc, pf in list(acc_to_pfam_single.items()):
            if is_family_forbidden(f"PF:{pf}", forbidden_sigs):
                forbidden_accs.add(acc)
                del acc_to_pfam_single[acc]

        clean_acc_to_fam: dict[str, str] = {}
        with clean_p.open("r", encoding="utf-8") as fh:
            for ln in fh:
                pts = ln.rstrip("\n").split("\t")
                if len(pts) == 2 and pts[0] not in forbidden_accs and not is_family_forbidden(pts[1], forbidden_sigs):
                    clean_acc_to_fam[pts[0]] = pts[1]
        for acc, pf in acc_to_pfam_single.items():
            if acc not in forbidden_accs and acc not in clean_acc_to_fam:
                clean_acc_to_fam[acc] = f"PF:{pf}"
        for acc, ch in acc_to_cath_single.items():
            if acc not in forbidden_accs:
                clean_acc_to_fam[acc] = f"CATH:{ch}"

        with gzip.open(shield_dir / "layer1_forbidden_accs.txt.gz", "wt", encoding="utf-8", compresslevel=6) as fh:
            for acc in sorted(forbidden_accs):
                fh.write(f"{acc}\n")
        with gzip.open(shield_dir / "layer1_clean_acc_fam.tsv.gz", "wt", encoding="utf-8", compresslevel=6) as fh:
            for acc, fam in sorted(clean_acc_to_fam.items()):
                fh.write(f"{acc}\t{fam}\n")
        n_forb_accs = len(forbidden_accs)
        n_clean_accs = len(clean_acc_to_fam)

    (shield_dir / "layer1_forbidden_sigs.txt").write_text(
        "\n".join(sorted(forbidden_sigs)) + "\n", encoding="utf-8"
    )

    # Assemble Layer-2 strict_30 and homolog_50 target sets and build .dmnd databases
    strict_30_pairs: list[tuple[str, str]] = []
    homolog_50_pairs: list[tuple[str, str]] = []
    strict_30_shas: set[str] = set()
    homolog_50_shas: set[str] = set()
    s30_by_src: Counter[str] = Counter()
    h50_by_src: Counter[str] = Counter()

    def _reg30(src: str, sid: str, raw_seq: str) -> None:
        sq = str(raw_seq or "").strip().upper()
        if len(sq) >= 20 and set(sq).issubset(AA20_SET):
            strict_30_pairs.append((f"{src}|{sid}", sq))
            strict_30_shas.add(seq_sha256(sq))
            s30_by_src[src] += 1

    def _reg50(src: str, sid: str, raw_seq: str) -> None:
        sq = str(raw_seq or "").strip().upper()
        if len(sq) >= 20 and set(sq).issubset(AA20_SET):
            sh = seq_sha256(sq)
            if sh not in strict_30_shas:
                homolog_50_pairs.append((f"{src}|{sid}", sq))
                homolog_50_shas.add(sh)
                h50_by_src[src] += 1

    for rec in eval_unseen_list:
        _reg30("eval_unseen_fold", rec.seq_id, rec.sequence)
    for rec in oa_unseen:
        _reg30("open_audit_unseen_fold", str(rec.get("record_id", "oa")), str(rec.get("sequence", "")))
    for rec in oa_paired3d:
        _reg30("open_audit_paired_3d_panel", str(rec.get("record_id", "p3d")), str(rec.get("sequence", "")))
    for dom in contacts_s2:
        _reg30("cath_contacts_s2", str(dom["domain_id"]), str(dom["sequence"]))
    for dom in contacts_mm:
        _reg30("cath_contacts_mm", str(dom["domain_id"]), str(dom["sequence"]))
    for dom in ms_domains:
        nm = re.sub(r"\s+", "_", str(dom.get("wt_name", "ms")))
        if str(dom.get("stratum", "")) in ("unseen_fold_natural", "de_novo_design", "design_with_uniref_hit"):
            _reg30("megascale_unseen_or_denovo", nm, str(dom.get("wildtype", "")))
        else:
            _reg50("megascale_seen_wt", nm, str(dom.get("wildtype", "")))

    pg_unseen_ids = {str(a["dms_id"]) for a in pg_assays if str(a.get("fold_stratum", "")) == "unseen_fold"}
    for assay in pg_assays:
        did = str(assay["dms_id"])
        if did in pg_unseen_ids:
            _reg30("proteingym_unseen_wt", did, str(assay.get("wildtype", "")))
        else:
            _reg50("proteingym_seen_wt", did, str(assay.get("wildtype", "")))

    if proteingym_csv is not None and proteingym_csv.is_file():
        with proteingym_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                did = str(row["DMS_id"])
                if did in pg_unseen_ids:
                    _reg30("proteingym_217_unseen_wt", did, str(row["target_seq"]))
                else:
                    _reg50("proteingym_217_seen_wt", did, str(row["target_seq"]))

    for dom in (extract_domainome_wildtypes(domainome_zip) if domainome_zip else []):
        if dom["pfam_id"] in forbidden_sigs:
            _reg30("domainome_unseen_fold", dom["domain_id"], dom["sequence"])
        else:
            _reg50("domainome_seen_wt", dom["domain_id"], dom["sequence"])

    if panmodal_panels_dir is not None and panmodal_panels_dir.is_dir():
        for panel_p in sorted(panmodal_panels_dir.glob("*.jsonl")):
            for idx_l, ln in enumerate(panel_p.read_text(encoding="utf-8").splitlines()):
                if ln.strip():
                    row = json.loads(ln)
                    if row.get("sequence"):
                        _reg30(f"panmodal_panel_{panel_p.stem}", str(row.get("record_id") or idx_l), str(row["sequence"]))

    for rec in oa_homolog:
        _reg50("open_audit_unseen_homolog", str(rec.get("record_id", "oah")), str(rec.get("sequence", "")))
    for h_split in (
        "eval_unseen_homolog_M500",
        "eval_unseen_homolog_M1000",
        "eval_unseen_homolog_M2000",
        "eval_unseen_homolog_s3_4_expanded_balanced_full",
    ):
        hp = s3_4_bundle_dir / f"splits/{h_split}.npz"
        if hp.is_file():
            hs_store, hs_meta = load_packed_split_npz(hp)
            for idx, sq in enumerate(decode_packed_store_fast(hs_store)):
                _reg50(h_split, str(hs_meta["ids"][idx]), sq)

    all_holdout_shas = sorted(strict_30_shas | homolog_50_shas)
    with (shield_dir / "holdout_sha256.bin").open("wb") as fh:
        for hex_sha in all_holdout_shas:
            fh.write(bytes.fromhex(hex_sha))

    if not strict_30_pairs:
        raise RuntimeError(
            "prepare_consolidated_3layer_shield: strict_30_pairs is empty (0 unseen-fold/de-novo benchmark sequences)."
        )
    if not homolog_50_pairs:
        raise RuntimeError(
            "prepare_consolidated_3layer_shield: homolog_50_pairs is empty (0 seen-homolog/WT benchmark sequences)."
        )
    s30_faa = shield_dir / "strict_30.fasta"
    h50_faa = shield_dir / "homolog_50.fasta"
    _write_fasta(s30_faa, strict_30_pairs)
    _write_fasta(h50_faa, homolog_50_pairs)
    subprocess.run(
        [str(staged_diamond), "makedb", "--in", str(s30_faa), "-d", str(shield_dir / "strict_30"), "--tmpdir", str(work_dir), "--quiet"],
        check=True,
    )
    subprocess.run(
        [str(staged_diamond), "makedb", "--in", str(h50_faa), "-d", str(shield_dir / "homolog_50"), "--tmpdir", str(work_dir), "--quiet"],
        check=True,
    )

    # Assemble Layer-3 Foldseek target database (all 10,294 WT 3D structures + 97+ unseen-fold 3D structures)
    unseen_3d_targets: list[FoldseekShieldTarget] = []
    if bench_stage2 is not None and (bench_stage2 / "unseen_fold_contacts.npz").is_file():
        with np.load(bench_stage2 / "unseen_fold_contacts.npz", allow_pickle=False) as cz:
            for dom in contacts_s2:
                did = str(dom["domain_id"])
                if f"cb_{did}" in cz:
                    unseen_3d_targets.append(
                        FoldseekShieldTarget(
                            target_id=f"s2c_{did}",
                            sequence=str(dom["sequence"]),
                            coords=np.asarray(cz[f"cb_{did}"], dtype=np.float32),
                            coord_mask=np.asarray(cz[f"mask_{did}"], dtype=np.bool_),
                            is_unseen_fold=True,
                        )
                    )
    if mm3d_root is not None and (mm3d_root / "benchmarks/unseen_fold_contacts.npz").is_file():
        with np.load(mm3d_root / "benchmarks/unseen_fold_contacts.npz", allow_pickle=False) as cz:
            for dom in contacts_mm:
                did = str(dom["domain_id"])
                if f"cb_{did}" in cz:
                    unseen_3d_targets.append(
                        FoldseekShieldTarget(
                            target_id=f"mmc_{did}",
                            sequence=str(dom["sequence"]),
                            coords=np.asarray(cz[f"cb_{did}"], dtype=np.float32),
                            coord_mask=np.asarray(cz[f"mask_{did}"], dtype=np.bool_),
                            is_unseen_fold=True,
                        )
                    )
    if open_audit_root is not None and (open_audit_root / "splits/panel_3d_coords.npz").is_file():
        with np.load(open_audit_root / "splits/panel_3d_coords.npz", allow_pickle=False) as pz:
            for rec in oa_paired3d:
                ck = str(rec.get("coords_key", ""))
                if ck in pz.files:
                    unseen_3d_targets.append(
                        FoldseekShieldTarget(
                            target_id=f"oap_{rec['record_id']}",
                            sequence=str(rec["sequence"]),
                            coords=np.asarray(pz[ck], dtype=np.float32),
                            is_unseen_fold=True,
                        )
                    )
    if afdb_dir is not None and afdb_dir.is_dir():
        for rec in eval_unseen_list:
            u_acc = extract_uniprot_accession(rec.seq_id)
            p6 = afdb_dir / f"AF-{u_acc}-F1-model_v6.pdb.gz"
            if p6.is_file():
                pr = parse_afdb_ncaco_pdb_gz(p6, min_plddt=0.0, min_len=20, max_len=2048, min_valid_frac=0.5)
                if pr is not None:
                    unseen_3d_targets.append(
                        FoldseekShieldTarget(
                            target_id=f"uf_{u_acc}",
                            sequence=pr.sequence,
                            coords=pr.coords_ncaco,
                            coord_mask=pr.coord_mask,
                            is_unseen_fold=True,
                        )
                    )

    wt_3d_targets, wt_3d_stats = (
        load_wt_backbones_3d_shield_targets(
            wt_backbones_3d_dir,
            strict_30_shas=strict_30_shas,
            homolog_50_shas=homolog_50_shas,
            scope=wt_scope,
        )
        if wt_backbones_3d_dir is not None and wt_backbones_3d_dir.is_dir()
        else ([], {"n_manifest_total_entries": 0, "n_selected_for_foldseek": 0})
    )

    tgt_pdb_dir = work_dir / "fs_shield_target_pdbs"
    shutil.rmtree(tgt_pdb_dir, ignore_errors=True)
    tgt_pdb_dir.mkdir(parents=True, exist_ok=True)
    tkey_is_unseen: dict[str, bool] = {}

    for idx, tgt in enumerate([*unseen_3d_targets, *wt_3d_targets]):
        tkey = f"tgt_{idx:07d}"
        v_idx = write_ncaco_pdb_for_foldseek(
            tgt_pdb_dir / f"{tkey}.pdb",
            tgt.sequence,
            tgt.coords,
            tgt.coord_mask,
            min_residues=20,
        )
        if v_idx:
            tkey_is_unseen[tkey] = bool(tgt.is_unseen_fold)

    if not tkey_is_unseen:
        shutil.rmtree(tgt_pdb_dir, ignore_errors=True)
        raise RuntimeError(
            "prepare_consolidated_3layer_shield: 0 valid 3D shield target structures found for Layer-3 Foldseek DB."
        )
    fs_db_dir = shield_dir / "foldseek_target_db"
    shutil.rmtree(fs_db_dir, ignore_errors=True)
    fs_db_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(staged_foldseek),
            "createdb",
            str(tgt_pdb_dir),
            str(fs_db_dir / "shield_db"),
            "--threads",
            str(max(1, min(24, int(threads)))),
            "-v",
            "0",
        ],
        check=True,
    )
    shutil.rmtree(tgt_pdb_dir, ignore_errors=True)
    write_json_with_sha256(shield_dir / "foldseek_target_unseen_map.json", tkey_is_unseen)

    # Optional cached 3Di table from s2_2 bundle
    n_cached_3di = 0
    if s2_2_bundle_dir is not None and s2_2_bundle_dir.is_dir():
        z1_map, _ = load_existing_s2_2_3di_and_chains(
            s2_2_bundle_dir,
            forbidden_sigs=forbidden_sigs,
            forbidden_shas=set(all_holdout_shas),
        )
        if z1_map:
            shas_b = np.frombuffer(b"".join(bytes.fromhex(k) for k in z1_map), dtype=np.uint8).reshape(len(z1_map), 32)
            z_lens = np.asarray([int(v.size) for v in z1_map.values()], dtype=np.int32)
            z_offs = np.zeros(len(z1_map) + 1, dtype=np.int64)
            np.cumsum(z_lens, out=z_offs[1:])
            z_flat = np.concatenate([np.asarray(v, dtype=np.uint8) for v in z1_map.values()], axis=0)
            np.savez_compressed(shield_dir / "cached_s2_2_3di.npz", sha256_b32=shas_b, offsets=z_offs, z1_flat=z_flat)
            n_cached_3di = len(z1_map)

    shield_files_meta: dict[str, dict[str, Any]] = {}
    for rel_f in (
        "holdout_sha256.bin",
        "layer1_forbidden_sigs.txt",
        "strict_30.fasta",
        "strict_30.dmnd",
        "homolog_50.fasta",
        "homolog_50.dmnd",
        "foldseek_target_unseen_map.json",
        "foldseek_target_db/shield_db",
        "foldseek_target_db/shield_db.index",
    ):
        fp_s = shield_dir / rel_f
        if fp_s.is_file():
            shield_files_meta[rel_f] = {
                "size_bytes": int(fp_s.stat().st_size),
                "sha256": sha256_file(fp_s),
            }

    manifest = {
        "schema": MEGACORPUS_SHIELD_MANIFEST_SCHEMA,
        "created_utc": _now_utc(),
        "shield_files": shield_files_meta,
        "layer1": {
            "n_held_out_cath_t": len(held_out_cath_t),
            "n_held_out_cath_h": len(held_out_cath_h),
            "n_forbidden_signatures": len(forbidden_sigs),
            "n_forbidden_accessions": int(n_forb_accs),
            "n_clean_mapped_accessions": int(n_clean_accs),
            "n_holdout_exact_sha256": len(all_holdout_shas),
        },
        "layer2": {
            "n_strict_30_targets": len(strict_30_pairs),
            "strict_30_by_source": dict(sorted(s30_by_src.items())),
            "n_homolog_50_targets": len(homolog_50_pairs),
            "homolog_50_by_source": dict(sorted(h50_by_src.items())),
            "strict_30_dmnd": "strict_30.dmnd",
            "homolog_50_dmnd": "homolog_50.dmnd",
        },
        "layer3": {
            "wt_scope": str(wt_scope),
            "n_unseen_fold_3d_targets": len(unseen_3d_targets),
            "n_wt_backbones_3d_inventoried": int(wt_3d_stats["n_manifest_total_entries"]),
            "n_total_foldseek_3d_targets": len(tkey_is_unseen),
            "foldseek_db_prefix": "foldseek_target_db/shield_db",
            "n_cached_s2_2_3di": int(n_cached_3di),
        },
    }
    assert_no_forbidden_infra_strings(manifest, label="shield_manifest.json")
    write_json_with_sha256(shield_dir / "shield_manifest.json", manifest)
    return manifest


SHIELD_DELTA_RECEIPT_SCHEMA: str = "panmodal_megacorpus_shield_delta_screen_receipt"
SHIELD_DELTA_DIRNAME: str = "delta"
SHIELD_DELTA_RECEIPTS_DIRNAME: str = "shield_delta_screens"
CATH42_BENCHMARK_SOURCE: str = "cath42_ingraham2019"
_FOLDSEEK_DB_SUFFIXES: tuple[str, ...] = ("", "_ss", "_ca", "_h")


def _read_fasta_pairs(path: Path) -> list[tuple[str, str]]:
    return [(rid, sq) for rid, _fam, sq in _iter_fasta_records(path)]


def _diamond_dump_sequences(diamond_bin: Path, dmnd: Path, out_fasta: Path) -> list[tuple[str, str]]:
    subprocess.run([str(diamond_bin), "getseq", "-d", str(dmnd), "--out", str(out_fasta), "--quiet"], check=True)
    pairs = _read_fasta_pairs(out_fasta)
    if not pairs:
        raise RuntimeError(f"diamond getseq returned 0 sequences from {dmnd}")
    return pairs


def _shield_file_fingerprints(shield_dir: Path, rels: Iterable[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rel in rels:
        fp = shield_dir / rel
        if fp.is_file():
            out[rel] = {"size_bytes": int(fp.stat().st_size), "sha256": sha256_file(fp)}
    return out


def _load_cath42_benchmark_chains(
    chain_set_jsonl: Path,
    splits_json: Path,
    split_names: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the Ingraham et al. (2019) CATH 4.2 held-out chains (sequence + N/CA/C/O backbone) for `split_names`."""
    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    wanted: dict[str, str] = {}
    for split in split_names:
        if split not in splits:
            raise KeyError(f"CATH 4.2 split {split!r} missing from {splits_json}")
        for name in splits[split]:
            wanted[str(name)] = split
    chains: list[dict[str, Any]] = []
    with chain_set_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            name = str(row.get("name", ""))
            if name not in wanted:
                continue
            coords = np.stack(
                [np.asarray(row["coords"][atom], dtype=np.float32).reshape(-1, 3) for atom in ATOM_ORDER],
                axis=1,
            )
            seq = str(row["seq"]).strip().upper()
            if coords.shape[0] != len(seq):
                raise ValueError(f"CATH 4.2 chain {name}: {coords.shape[0]} coordinates for {len(seq)} residues")
            mask = np.isfinite(coords).all(axis=(1, 2))
            chains.append(
                {
                    "name": name,
                    "split": wanted[name],
                    "sequence": seq,
                    "coords": np.nan_to_num(coords, nan=0.0),
                    "mask": mask,
                }
            )
    missing = sorted(set(wanted) - {c["name"] for c in chains})
    if missing:
        raise RuntimeError(f"{len(missing)} CATH 4.2 held-out chains absent from {chain_set_jsonl}: {missing[:5]}")
    provenance = {
        "chain_set_jsonl_sha256": sha256_file(chain_set_jsonl),
        "chain_set_splits_json_sha256": sha256_file(splits_json),
        "n_chains_by_split": dict(sorted(Counter(c["split"] for c in chains).items())),
        "n_chains_with_backbone": int(sum(1 for c in chains if int(c["mask"].sum()) >= 20)),
    }
    return chains, provenance



def extend_shield_with_delta_targets(
    *,
    shield_dir: Path,
    output_shield_dir: Path,
    work_dir: Path,
    delta_id: str,
    s3_4_bundle_dirs: Sequence[Path],
    homolog_splits: Sequence[str],
    cath42_chain_set_jsonl: Path,
    cath42_splits_json: Path,
    cath42_split_names: Sequence[str] = ("test", "validation"),
    threads: int = 4,
) -> dict[str, Any]:
    """Write a new sealed shield = `shield_dir` + delta targets, recording the predecessor in `lineage`.

    Delta targets: `homolog_splits` panels from every bundle in `s3_4_bundle_dirs` (the union, when several bundle
    variants of a panel exist) join `homolog_50` (<50% identity rule, as in
    `prepare-shield`); CATH 4.2 held-out chains join `strict_30` (<30% + twilight rule), the Layer-3 Foldseek target
    DB (as unseen-fold targets), and `holdout_sha256.bin`. Delta-only DIAMOND/Foldseek DBs and the delta holdout
    digests are written under `delta/<delta_id>/` for screening shards that were sealed against the predecessor.
    """
    from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import decode_packed_store_fast

    delta_id = slugify_source_tag(delta_id)
    if output_shield_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing shield directory {output_shield_dir}")
    diamond_bin = shield_dir / "bin/diamond"
    foldseek_bin = shield_dir / "bin/foldseek"
    old_fps = collect_decontamination_shield_fingerprints(shield_dir, require_layer3=True)
    old_manifest = json.loads((shield_dir / "shield_manifest.json").read_text(encoding="utf-8"))
    work_dir.mkdir(parents=True, exist_ok=True)

    strict_pairs = _diamond_dump_sequences(diamond_bin, shield_dir / "strict_30.dmnd", work_dir / "old_strict_30.fasta")
    homolog_pairs = _diamond_dump_sequences(diamond_bin, shield_dir / "homolog_50.dmnd", work_dir / "old_homolog_50.fasta")
    strict_shas = {seq_sha256(sq) for _, sq in strict_pairs}
    homolog_shas = {seq_sha256(sq) for _, sq in homolog_pairs}
    old_holdout_raw = (shield_dir / "holdout_sha256.bin").read_bytes()
    old_holdout = {old_holdout_raw[i : i + 32] for i in range(0, len(old_holdout_raw), 32)}

    new_holdout: set[bytes] = set()
    delta_h50: list[tuple[str, str]] = []
    h50_by_src: Counter[str] = Counter()
    split_inputs: dict[str, Any] = {}
    for bundle_dir, split in ((b, sp) for b in s3_4_bundle_dirs for sp in homolog_splits):
        npz_p = bundle_dir / f"splits/{split}.npz"
        store, meta = load_packed_split_npz(npz_p)
        split_inputs[f"{bundle_dir.name}/{split}"] = {"sha256": sha256_file(npz_p), "n_sequences": int(len(meta["ids"]))}
        for idx, raw_sq in enumerate(decode_packed_store_fast(store)):
            sq = str(raw_sq).strip().upper()
            if len(sq) < 20 or not set(sq).issubset(AA20_SET):
                continue
            sh = seq_sha256(sq)
            new_holdout.add(bytes.fromhex(sh))
            if sh in strict_shas or sh in homolog_shas:
                continue
            homolog_shas.add(sh)
            delta_h50.append((f"{split}|{meta['ids'][idx]}", sq))
            h50_by_src[split] += 1

    cath_chains, cath_provenance = _load_cath42_benchmark_chains(
        cath42_chain_set_jsonl, cath42_splits_json, cath42_split_names
    )
    delta_s30: list[tuple[str, str]] = []
    for ch in cath_chains:
        sq = ch["sequence"]
        new_holdout.add(bytes.fromhex(seq_sha256(sq)))
        sh = seq_sha256(sq)
        if len(sq) >= 20 and sh not in strict_shas:
            strict_shas.add(sh)
            delta_s30.append((f"{CATH42_BENCHMARK_SOURCE}_{ch['split']}|{ch['name']}", "".join(
                c if c in AA20_SET else "X" for c in sq
            )))
    delta_holdout = sorted(new_holdout - old_holdout)

    shutil.copytree(shield_dir, output_shield_dir)
    out = output_shield_dir
    delta_dir = out / SHIELD_DELTA_DIRNAME / delta_id
    delta_dir.mkdir(parents=True, exist_ok=False)

    def _makedb(fasta: Path, db: Path) -> None:
        subprocess.run(
            [str(diamond_bin), "makedb", "--in", str(fasta), "-d", str(db), "--tmpdir", str(work_dir), "--quiet"],
            check=True,
        )

    _write_fasta(out / "strict_30.fasta", [*strict_pairs, *delta_s30])
    _write_fasta(out / "homolog_50.fasta", [*homolog_pairs, *delta_h50])
    _makedb(out / "strict_30.fasta", out / "strict_30")
    _makedb(out / "homolog_50.fasta", out / "homolog_50")
    if delta_s30:
        _write_fasta(delta_dir / "delta_strict_30.fasta", delta_s30)
        _makedb(delta_dir / "delta_strict_30.fasta", delta_dir / "delta_strict_30")
    if delta_h50:
        _write_fasta(delta_dir / "delta_homolog_50.fasta", delta_h50)
        _makedb(delta_dir / "delta_homolog_50.fasta", delta_dir / "delta_homolog_50")
    with (out / "holdout_sha256.bin").open("wb") as fh:
        for d in sorted(old_holdout | new_holdout):
            fh.write(d)
    with (delta_dir / "delta_holdout_sha256.bin").open("wb") as fh:
        for d in delta_holdout:
            fh.write(d)

    # Layer-3: delta Foldseek target DB of CATH 4.2 backbones, concatenated onto the predecessor target DB
    tgt_pdb_dir = work_dir / "cath42_target_pdbs"
    shutil.rmtree(tgt_pdb_dir, ignore_errors=True)
    tgt_pdb_dir.mkdir(parents=True)
    delta_tmap: dict[str, bool] = {}
    for ch in cath_chains:
        tkey = f"{CATH42_BENCHMARK_SOURCE}_{ch['name']}"
        if write_ncaco_pdb_for_foldseek(
            tgt_pdb_dir / f"{tkey}.pdb", ch["sequence"], ch["coords"], ch["mask"], min_residues=20
        ):
            delta_tmap[tkey] = True
    if not delta_tmap:
        raise RuntimeError("0 CATH 4.2 held-out chains produced a valid Foldseek target structure")
    (delta_dir / "foldseek_target_db").mkdir()
    subprocess.run(
        [str(foldseek_bin), "createdb", str(tgt_pdb_dir), str(delta_dir / "foldseek_target_db/shield_db"),
         "--threads", str(max(1, int(threads))), "-v", "0"],
        check=True,
    )
    write_json_with_sha256(delta_dir / "foldseek_target_unseen_map.json", delta_tmap)
    fs_old = shield_dir / "foldseek_target_db/shield_db"
    fs_new = out / "foldseek_target_db/shield_db"
    for p_old in (out / "foldseek_target_db").iterdir():
        p_old.unlink()
    for suf in _FOLDSEEK_DB_SUFFIXES:
        subprocess.run(
            [str(foldseek_bin), "concatdbs", f"{fs_old}{suf}", f"{delta_dir / 'foldseek_target_db/shield_db'}{suf}",
             f"{fs_new}{suf}", "--threads", "1", "-v", "0"],
            check=True,
        )
    full_tmap = {**json.loads((shield_dir / "foldseek_target_unseen_map.json").read_text(encoding="utf-8")), **delta_tmap}
    write_json_with_sha256(out / "foldseek_target_unseen_map.json", full_tmap)

    std_rels = (
        "holdout_sha256.bin",
        "layer1_forbidden_sigs.txt",
        "strict_30.fasta",
        "strict_30.dmnd",
        "homolog_50.fasta",
        "homolog_50.dmnd",
        "foldseek_target_unseen_map.json",
        "foldseek_target_db/shield_db",
        "foldseek_target_db/shield_db.index",
    )
    delta_rels = [
        f"{SHIELD_DELTA_DIRNAME}/{delta_id}/{rel}"
        for rel in (
            "delta_holdout_sha256.bin",
            "delta_strict_30.dmnd",
            "delta_homolog_50.dmnd",
            "foldseek_target_unseen_map.json",
            "foldseek_target_db/shield_db",
            "foldseek_target_db/shield_db.index",
        )
    ]
    manifest = json.loads(json.dumps(old_manifest))
    manifest["created_utc"] = _now_utc()
    manifest["layer1"]["n_holdout_exact_sha256"] = len(old_holdout | new_holdout)
    manifest["layer2"]["n_strict_30_targets"] = len(strict_pairs) + len(delta_s30)
    manifest["layer2"]["n_homolog_50_targets"] = len(homolog_pairs) + len(delta_h50)
    manifest["layer2"]["strict_30_by_source"][f"{CATH42_BENCHMARK_SOURCE}_{'_'.join(cath42_split_names)}"] = len(delta_s30)
    for src, n in h50_by_src.items():
        manifest["layer2"]["homolog_50_by_source"][src] = int(n)
    manifest["layer3"]["n_total_foldseek_3d_targets"] = len(full_tmap)
    manifest["layer3"]["n_unseen_fold_3d_targets"] = int(manifest["layer3"]["n_unseen_fold_3d_targets"]) + len(delta_tmap)
    manifest["shield_files"] = _shield_file_fingerprints(out, std_rels)
    manifest["lineage"] = [
        *old_manifest.get("lineage", []),
        {
            "delta_id": delta_id,
            "created_utc": _now_utc(),
            "predecessor_holdout_sha256": old_fps["holdout_sha256.bin"]["sha256"],
            "predecessor_shield_files": old_fps,
            "added_holdout_exact_sha256": len(delta_holdout),
            "added_homolog_50_by_source": dict(sorted(h50_by_src.items())),
            "added_strict_30": {CATH42_BENCHMARK_SOURCE: len(delta_s30)},
            "added_foldseek_3d_targets": {CATH42_BENCHMARK_SOURCE: len(delta_tmap)},
            "inputs": {"homolog_splits": split_inputs, CATH42_BENCHMARK_SOURCE: cath_provenance},
            "delta_files": _shield_file_fingerprints(out, delta_rels),
        },
    ]
    assert_no_forbidden_infra_strings(manifest, label="shield_manifest.json")
    write_json_with_sha256(out / "shield_manifest.json", manifest)
    shutil.rmtree(tgt_pdb_dir, ignore_errors=True)
    return manifest


def _shield_lineage_entry(shield_dir: Path, delta_id: str) -> dict[str, Any]:
    sm = json.loads((shield_dir / "shield_manifest.json").read_text(encoding="utf-8"))
    for entry in sm.get("lineage", []):
        if entry.get("delta_id") == delta_id:
            return entry
    raise KeyError(f"Shield {shield_dir} has no lineage entry with delta_id={delta_id!r}")


def run_shield_delta_screen(
    *,
    shard_dir: Path,
    shard_kind: str,
    shield_dir: Path,
    delta_id: str,
    work_dir: Path,
    receipt_path: Path,
    batch_sequences: int = 400_000,
    threads: int = 4,
) -> dict[str, Any]:
    """Screen one sealed Track A shard against ONLY the delta targets of `delta_id` and write a receipt.

    Sequence shards: Layer-2 DIAMOND vs `delta_strict_30` (<30% + twilight) and `delta_homolog_50` (<50%).
    3D shards: the same Layer-2 pass on chain sequences plus Layer-3 Foldseek vs the delta target DB. Delta Layer-1
    exact eviction is applied at index build time. The receipt lists evicted local indices for the index builder.
    """
    if shard_kind not in (SEQ_BASE_DIRNAME, STRUCT3D_BASE_DIRNAME):
        raise ValueError(f"Delta screens apply to Track A shards only, got kind={shard_kind!r}")
    entry = _shield_lineage_entry(shield_dir, delta_id)
    delta_dir = shield_dir / SHIELD_DELTA_DIRNAME / delta_id
    for rel, fp_info in entry["delta_files"].items():
        if sha256_file(shield_dir / rel) != fp_info["sha256"]:
            raise RuntimeError(f"Delta shield file {rel} does not match its lineage fingerprint")
    manifest = verify_sealed_shard_dir(shard_dir, check_file_hashes=True)
    if manifest is None:
        raise RuntimeError(f"Shard {shard_dir} failed seal verification")
    shard_holdout = manifest["decontamination_shields"]["holdout_sha256.bin"]["sha256"]
    work_dir.mkdir(parents=True, exist_ok=True)
    diamond_bin = shield_dir / "bin/diamond"
    s30 = delta_dir / "delta_strict_30.dmnd"
    h50 = delta_dir / "delta_homolog_50.dmnd"

    is_seq = shard_kind == SEQ_BASE_DIRNAME
    shard: SequenceMegacorpusShard | Struct3DMegacorpusShard
    if is_seq:
        shard = SequenceMegacorpusShard(shard_dir)
        n_items = shard.n_sequences
    else:
        shard = Struct3DMegacorpusShard(shard_dir)
        n_items = shard.n_chains

    def _seq(i: int) -> str:
        return decode_tokens_u8(shard.tokens[int(shard.offsets[i]) : int(shard.offsets[i + 1])])

    evicted_l2: set[int] = set()
    for b0 in range(0, n_items, int(batch_sequences)):
        idxs = range(b0, min(n_items, b0 + int(batch_sequences)))
        q_fa = work_dir / f"delta_q_{b0}.fasta"
        _write_fasta(q_fa, ((f"i{i}", _seq(i)) for i in idxs))
        try:
            for dmnd, pid, twilight in ((s30, 30.0, True), (h50, 50.0, False)):
                if dmnd.is_file():
                    hits, _, _ = run_diamond_against_prebuilt_dmnd(
                        diamond_bin, q_fa, dmnd, work_dir, tag=f"delta_{dmnd.stem}_{b0}",
                        min_pident=pid, check_twilight_evalue=twilight, threads=threads,
                    )
                    evicted_l2.update(int(q[1:]) for q in hits)
        finally:
            q_fa.unlink(missing_ok=True)

    evicted_l3: set[int] = set()
    if not is_seq:
        tmap = json.loads((delta_dir / "foldseek_target_unseen_map.json").read_text(encoding="utf-8"))
        survivors = [i for i in range(n_items) if i not in evicted_l2]
        for b0 in range(0, len(survivors), 5000):
            batch_idx = survivors[b0 : b0 + 5000]
            cands = []
            for i in batch_idx:
                r0, r1 = int(shard.offsets[i]), int(shard.offsets[i + 1])
                sq = _seq(i)
                cands.append(
                    StreamingCandidate3D(
                        record_id=f"delta_{i}",
                        sequence=sq,
                        tokens_u8=np.asarray(shard.tokens[r0:r1], dtype=np.uint8),
                        coords_ncaco=np.asarray(shard.coords_ncaco[r0:r1], dtype=np.float16),
                        coord_mask=np.asarray(shard.coord_mask[r0:r1], dtype=bool),
                        plddt=np.full(r1 - r0, float(shard.mean_plddt[i]), dtype=np.float32),
                        mean_plddt=float(shard.mean_plddt[i]),
                        family_str="",
                        family_id_u32=0,
                        seq_sha256_b32=bytes(shard.seq_sha256[i]),
                        source_kind="delta_screen",
                        precomputed_3di_u8=np.asarray(shard.z1_3di[r0:r1], dtype=np.uint8),
                    )
                )
            kept, _ = screen_batch_layer3_foldseek_and_3di(
                shield_dir / "bin/foldseek",
                cands,
                delta_dir / "foldseek_target_db/shield_db",
                tmap,
                work_dir,
                threads=threads,
            )
            kept_ids = {int(c.record_id.split("_", 1)[1]) for c, _ in kept}
            evicted_l3.update(i for i in batch_idx if i not in kept_ids)

    receipt = {
        "schema": SHIELD_DELTA_RECEIPT_SCHEMA,
        "delta_id": delta_id,
        "shard_kind": shard_kind,
        "shard_id": str(manifest["shard_id"]),
        "manifest_sha256": sha256_file(shard_dir / "shard_manifest.json"),
        "shard_holdout_sha256": shard_holdout,
        "delta_files": entry["delta_files"],
        "layers_screened": ["l2_diamond"] + ([] if is_seq else ["l3_foldseek"]),
        "n_screened": int(n_items),
        "n_evicted_l2_diamond": len(evicted_l2),
        "n_evicted_l3_foldseek": len(evicted_l3),
        "evicted_local_indices": sorted(evicted_l2 | evicted_l3),
        "created_utc": _now_utc(),
    }
    assert_no_forbidden_infra_strings(receipt, label="shield_delta_screen_receipt")
    write_json_with_sha256(receipt_path, receipt)
    return receipt


def _load_cached_3di_map(shield_dir: Path) -> dict[bytes, np.ndarray]:
    npz_p = shield_dir / "cached_s2_2_3di.npz"
    if not npz_p.is_file():
        return {}
    out: dict[bytes, np.ndarray] = {}
    with np.load(npz_p, allow_pickle=False) as z:
        shas = np.asarray(z["sha256_b32"], dtype=np.uint8)
        offs = np.asarray(z["offsets"], dtype=np.int64)
        flat = np.asarray(z["z1_flat"], dtype=np.uint8)
        for i in range(int(shas.shape[0])):
            out[bytes(shas[i])] = flat[int(offs[i]) : int(offs[i + 1])].copy()
    return out


# --------------------------------------------------------------------------- #
# 2. LAN HTTP Shard Hub Server & Client Publisher (Zero-Bloat Atomic Commits)
# --------------------------------------------------------------------------- #


DEFAULT_TASK_PRIORITY: int = 100
MAX_TASK_LEASE_EXPIRIES: int = 3
# `build_progress.json` lists every shard, so it is rewritten at most this often rather than on every upload and
# heartbeat: that rewrite runs under the lock every queue call takes, and its cost grows with the corpus.
PROGRESS_WRITE_INTERVAL_SEC: float = 60.0


class MegacorpusHubState:
    """Thread-safe hub state: shard receipts verified once on upload, cached progress, and a leased work queue.

    Shards are hashed in full exactly once (on upload, outside the lock); the hub then caches their manifest
    summary and digest, so uploads and heartbeats never rescan the store. `refresh_progress()` performs an explicit
    manifest-level rescan (sealed manifest + byte sizes) for operators and start-up.

    Work-queue tasks are claimed with a lease (`lease_token`, `lease_expires_unix`). Only the current lease holder
    may renew or acknowledge a task; expired leases are reclaimed into `pending/` (or `failed/` after
    `MAX_TASK_LEASE_EXPIRIES` expiries), so a re-queued task never runs twice concurrently. The queue has its own
    lock (`queue_lock`), so task requests never wait behind shard installs and progress writes (`lock`).
    """

    def __init__(
        self,
        megacorpus_root: Path,
        *,
        min_free_gib: float = 80.0,
        forbid_root_overlay: bool = True,
        auth_token: str = "",
        lease_sec: float = 900.0,
    ) -> None:
        self.root = megacorpus_root.resolve()
        self.min_free_gib = float(min_free_gib)
        self.forbid_root_overlay = bool(forbid_root_overlay)
        self.auth_token = str(auth_token)
        self.lease_sec = float(lease_sec)
        self.lock = threading.Lock()
        self.queue_lock = threading.Lock()
        assert_safe_storage_mount(
            self.root,
            min_free_gib=self.min_free_gib,
            forbid_root_overlay=self.forbid_root_overlay,
        )
        for kind in ALLOWED_SHARD_UPLOAD_KINDS:
            (self.root / kind).mkdir(parents=True, exist_ok=True)
        self.queue_root = self.root / "_work_queue"
        for sub in ("pending", "running", "done", "failed"):
            (self.queue_root / sub).mkdir(parents=True, exist_ok=True)
        self.partitions: dict[str, dict[str, Any]] = {}
        self.progress_path = self.root / "build_progress.json"
        if self.progress_path.is_file():
            try:
                prev = json.loads(self.progress_path.read_text(encoding="utf-8"))
                if isinstance(prev.get("partitions"), dict):
                    self.partitions = dict(prev["partitions"])
            except Exception:
                pass
        self.shards: dict[str, dict[str, dict[str, Any]]] = {}
        self.seen_3d_sha: set[bytes] = set()
        self.unique_3d_residues = 0
        self.task_meta: dict[str, tuple[int, str]] = {}  # pending file name -> (priority, kind)
        self.progress: dict[str, Any] = {}
        self.progress_written = 0.0  # time.monotonic() of the last progress write
        self.refresh_progress()

    # -- shard cache ------------------------------------------------------- #

    def _register_shard_locked(self, kind: str, shard_dir: Path, doc: Mapping[str, Any]) -> None:
        is_seq = doc.get("schema") == MEGACORPUS_SEQ_SHARD_SCHEMA
        meta: dict[str, Any] = {
            "shard_id": doc["shard_id"],
            "source_tag": doc.get("source_tag", ""),
            "manifest_sha256": sha256_file(shard_dir / "shard_manifest.json"),
        }
        if is_seq:
            meta["n_sequences"] = int(doc["n_sequences"])
            meta["total_tokens"] = int(doc["total_tokens"])
            meta["n_distinct_annotated_families"] = int(doc.get("n_distinct_annotated_families", 0))
        else:
            meta["n_chains"] = int(doc["n_chains"])
            meta["n_ca_reconstructed_chains"] = int(doc.get("n_ca_reconstructed_chains", 0))
            meta["total_residues"] = int(doc["total_residues"])
        self.shards.setdefault(kind, {})[str(doc["shard_id"])] = meta
        if kind == STRUCT3D_BASE_DIRNAME and meta["n_chains"] > 0:
            n_c = meta["n_chains"]
            shas = np.fromfile(shard_dir / "seq_sha256.bin", dtype=np.uint8).reshape(n_c, 32)
            offs = np.fromfile(shard_dir / "offsets.bin", dtype=np.int64)
            for idx_c in range(n_c):
                b32 = shas[idx_c].tobytes()
                if b32 not in self.seen_3d_sha:
                    self.seen_3d_sha.add(b32)
                    self.unique_3d_residues += int(offs[idx_c + 1] - offs[idx_c])

    def _progress_doc_locked(self) -> dict[str, Any]:
        mount_info = assert_safe_storage_mount(
            self.root,
            min_free_gib=self.min_free_gib,
            forbid_root_overlay=self.forbid_root_overlay,
        )

        def _pool(kind: str) -> list[dict[str, Any]]:
            return [dict(m) for _, m in sorted(self.shards.get(kind, {}).items())]

        seq_meta = _pool(SEQ_BASE_DIRNAME)
        s3d_meta = _pool(STRUCT3D_BASE_DIRNAME)
        comp_seq_meta = _pool(SEQ_COMPLEMENT_DIRNAME)
        comp_s3d_meta = _pool(STRUCT3D_COMPLEMENT_DIRNAME)
        return {
            "schema": MEGACORPUS_PROGRESS_SCHEMA,
            "updated_utc": _now_utc(),
            "storage_free_gib": float(mount_info["avail_gib"]),
            "storage_total_gib": float(mount_info["total_gib"]),
            "sequence_pool": {
                "n_shards": len(seq_meta),
                "total_sequences": int(sum(s["n_sequences"] for s in seq_meta)),
                "total_tokens": int(sum(s["total_tokens"] for s in seq_meta)),
                "shards": seq_meta,
            },
            "struct3d_pool": {
                "n_shards": len(s3d_meta),
                "total_chains_raw": int(sum(s["n_chains"] for s in s3d_meta)),
                "total_chains_dedup": len(self.seen_3d_sha),
                "total_residues_dedup": int(self.unique_3d_residues),
                "shards": s3d_meta,
            },
            "open_complement_sequence_pool": {
                "n_shards": len(comp_seq_meta),
                "total_sequences": int(sum(s["n_sequences"] for s in comp_seq_meta)),
                "total_tokens": int(sum(s["total_tokens"] for s in comp_seq_meta)),
                "shards": comp_seq_meta,
            },
            "open_complement_struct3d_pool": {
                "n_shards": len(comp_s3d_meta),
                "total_chains_raw": int(sum(s["n_chains"] for s in comp_s3d_meta)),
                "total_residues_raw": int(sum(s["total_residues"] for s in comp_s3d_meta)),
                "shards": comp_s3d_meta,
            },
            "partitions": dict(sorted(self.partitions.items())),
        }

    def _write_progress_locked(self, *, force: bool = False) -> dict[str, Any]:
        """Rewrite `build_progress.json` at most every PROGRESS_WRITE_INTERVAL_SEC (unless forced); return the last one."""
        if force or not self.progress or time.monotonic() - self.progress_written >= PROGRESS_WRITE_INTERVAL_SEC:
            progress = self._progress_doc_locked()
            assert_no_forbidden_infra_strings(progress, label="build_progress.json")
            write_json_with_sha256(self.progress_path, progress)
            self.progress, self.progress_written = progress, time.monotonic()
        return self.progress

    def refresh_progress(self) -> dict[str, Any]:
        """Rescan every shard directory (manifest seal + byte sizes) and rewrite `build_progress.json`."""
        with self.lock:
            self.shards = {}
            self.seen_3d_sha = set()
            self.unique_3d_residues = 0
            for kind in ALLOWED_SHARD_UPLOAD_KINDS:
                exp_schema = (
                    MEGACORPUS_SEQ_SHARD_SCHEMA
                    if kind in (SEQ_BASE_DIRNAME, SEQ_COMPLEMENT_DIRNAME)
                    else MEGACORPUS_STRUCT3D_SHARD_SCHEMA
                )
                for d in sorted((self.root / kind).iterdir()):
                    if d.is_dir() and not d.name.startswith("."):
                        doc = verify_sealed_shard_dir(d)
                        if doc is not None and doc.get("schema") == exp_schema:
                            self._register_shard_locked(kind, d, doc)
            return self._write_progress_locked(force=True)

    def install_verified_shard(self, kind: str, shard_id: str, verified_dir: Path, doc: Mapping[str, Any]) -> dict[str, Any]:
        """Atomically install a shard whose per-file SHA-256 seals were already verified by the caller."""
        final_dir = self.root / kind / shard_id
        with self.lock:
            if final_dir.exists():
                shutil.rmtree(final_dir)
            os.replace(verified_dir, final_dir)
            self._register_shard_locked(kind, final_dir, doc)
            return self._write_progress_locked()

    def update_heartbeat(self, partition_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        clean_pid = re.sub(r"[^A-Za-z0-9_]", "_", str(partition_id))
        assert_no_forbidden_infra_strings(clean_pid, label="partition_id")
        assert_no_forbidden_infra_strings(payload, label="heartbeat_payload")
        with self.lock:
            entry = dict(self.partitions.get(clean_pid, {}))
            entry.update(payload)
            entry["updated_utc"] = _now_utc()
            self.partitions[clean_pid] = entry
            return self._write_progress_locked()

    def shard_files(self, kind: str, bin_name: str) -> list[Path]:
        with self.lock:
            ids = sorted(self.shards.get(kind, {}))
        return [self.root / kind / sid / bin_name for sid in ids]

    # -- leased work queue -------------------------------------------------- #

    def _write_task_locked(self, path: Path, doc: Mapping[str, Any]) -> None:
        tmp = path.parent / f".{path.name}.tmp"
        tmp.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def _reclaim_expired_leases_locked(self) -> list[dict[str, Any]]:
        """Move expired leases back to pending (or to failed); return the tasks whose leases are still live."""
        now = time.time()
        live: list[dict[str, Any]] = []
        for run_p in sorted((self.queue_root / "running").glob("*.json")):
            try:
                doc = json.loads(run_p.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            expires = float(doc.get("lease_expires_unix", run_p.stat().st_mtime + self.lease_sec))
            if expires >= now:
                live.append(doc)
                continue
            n_exp = int(doc.get("n_lease_expiries", 0)) + 1
            for k in ("lease_token", "lease_expires_unix", "claimed_by", "claimed_utc", "claimed_unix"):
                doc.pop(k, None)
            doc["n_lease_expiries"] = n_exp
            dest_sub = "failed" if n_exp >= MAX_TASK_LEASE_EXPIRIES else "pending"
            if dest_sub == "failed":
                doc["ack"] = {"ok": False, "error": f"lease expired {n_exp} times"}
            self._write_task_locked(self.queue_root / dest_sub / run_p.name, doc)
            run_p.unlink(missing_ok=True)
            _log(f"[megacorpus-hub] Reclaimed expired lease {run_p.stem} -> {dest_sub} (expiry #{n_exp})")
        return live

    def _task_meta_locked(self, pend_p: Path) -> tuple[int, str]:
        meta = self.task_meta.get(pend_p.name)
        if meta is None:
            try:
                doc = json.loads(pend_p.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                return DEFAULT_TASK_PRIORITY, ""
            meta = (int(doc.get("priority", DEFAULT_TASK_PRIORITY)), str(doc.get("kind", "")))
            self.task_meta[pend_p.name] = meta
        return meta

    def pop_task(self, worker_id: str, kinds: Sequence[str] = ()) -> dict[str, Any] | None:
        """Lease the highest-priority pending task, restricted to `kinds` when given.

        A worker pops only while it holds no task, so a task leased to the same worker id less than one renewal
        interval (a third of the lease) ago is a pop whose response never reached it (a client timeout on a busy hub).
        That lease is handed back unchanged rather than left idle until it expires, which would also count against the
        task's expiry allowance. The window runs from the original claim, so a task that keeps killing its worker
        still expires as before.
        """
        with self.queue_lock:
            now = time.time()
            for doc in self._reclaim_expired_leases_locked():
                if doc.get("claimed_by") == worker_id and float(doc.get("claimed_unix", 0.0)) > now - self.lease_sec / 3:
                    return doc
            pend_d = self.queue_root / "pending"
            for pend_p in sorted(pend_d.glob("*.json"), key=lambda p: (self._task_meta_locked(p)[0], p.name)):
                if kinds and self._task_meta_locked(pend_p)[1] not in kinds:
                    continue
                try:
                    doc = json.loads(pend_p.read_text(encoding="utf-8"))
                except (FileNotFoundError, json.JSONDecodeError):
                    continue
                doc["claimed_by"] = worker_id
                doc["claimed_utc"] = _now_utc()
                doc["claimed_unix"] = now
                doc["lease_token"] = uuid.uuid4().hex
                doc["lease_expires_unix"] = now + self.lease_sec
                doc["n_claims"] = int(doc.get("n_claims", 0)) + 1
                self._write_task_locked(self.queue_root / "running" / pend_p.name, doc)
                pend_p.unlink(missing_ok=True)
                self.task_meta.pop(pend_p.name, None)
                return doc
        return None

    def _leased_task_locked(self, task_id: str, lease_token: str) -> tuple[Path, dict[str, Any]] | None:
        run_p = self.queue_root / "running" / f"{task_id}.json"
        try:
            doc = json.loads(run_p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        if not lease_token or doc.get("lease_token") != lease_token:
            return None
        return run_p, doc

    def renew_lease(self, task_id: str, lease_token: str) -> bool:
        with self.queue_lock:
            found = self._leased_task_locked(task_id, lease_token)
            if found is None:
                return False
            run_p, doc = found
            doc["lease_expires_unix"] = time.time() + self.lease_sec
            self._write_task_locked(run_p, doc)
            return True

    def ack_task(self, task_id: str, lease_token: str, ack: Mapping[str, Any]) -> bool:
        with self.queue_lock:
            found = self._leased_task_locked(task_id, lease_token)
            if found is None:
                return False
            run_p, doc = found
            doc["completed_utc"] = _now_utc()
            doc["ack"] = dict(ack)
            dest_sub = "done" if bool(ack.get("ok", False)) else "failed"
            self._write_task_locked(self.queue_root / dest_sub / run_p.name, doc)
            run_p.unlink(missing_ok=True)
            return True


def _make_hub_handler(state: MegacorpusHubState) -> type[BaseHTTPRequestHandler]:
    class HubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _check_auth(self) -> bool:
            if not state.auth_token:
                return True
            got = self.headers.get("X-Megacorpus-Token", "")
            if got != state.auth_token:
                self._send_json(403, {"error": "forbidden"})
                return False
            return True

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, sort_keys=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/status":
                with state.lock:
                    if state.progress_path.is_file():
                        raw = state.progress_path.read_bytes()
                    else:
                        raw = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/refresh":
                prog = state.refresh_progress()
                self._send_json(200, prog)
                return

            if parsed.path.startswith("/u90_list/"):
                try:
                    p_idx = int(parsed.path[len("/u90_list/") :].strip("/"))
                except ValueError:
                    self._send_json(400, {"error": "invalid_partition"})
                    return
                sp_dir = state.root / "u90_spool" / f"part{p_idx:02d}"
                if not sp_dir.is_dir():
                    self._send_json(200, {"chunks": [], "eof": False})
                    return
                chunks = sorted(
                    p.name
                    for p in sp_dir.iterdir()
                    if p.is_file()
                    and not p.name.startswith(".")
                    and not p.name.endswith(".tmp")
                    and p.name != "_EOF.done"
                )
                eof = (sp_dir / "_EOF.done").is_file()
                self._send_json(200, {"chunks": chunks, "eof": eof})
                return

            if parsed.path.startswith("/existing_hashes/"):
                h_kind = parsed.path[len("/existing_hashes/") :].strip("/")
                if h_kind not in (SEQ_BASE_DIRNAME, STRUCT3D_BASE_DIRNAME):
                    self._send_json(400, {"error": "invalid_hash_kind"})
                    return
                bin_name = "seq_hash64.bin" if h_kind == SEQ_BASE_DIRNAME else "seq_sha256.bin"
                file_specs = [(bp, int(bp.stat().st_size)) for bp in state.shard_files(h_kind, bin_name)]
                total_len = sum(sz for _, sz in file_specs)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(total_len))
                self.end_headers()
                for bp, sz in file_specs:
                    with bp.open("rb") as fh:
                        rem = sz
                        while rem > 0:
                            blk = fh.read(min(4 << 20, rem))
                            if not blk:
                                break
                            self.wfile.write(blk)
                            rem -= len(blk)
                return

            if parsed.path.startswith("/file/"):
                rel = urllib.parse.unquote(parsed.path[len("/file/") :]).lstrip("/")
                target = (state.root / rel).resolve()
                if not str(target).startswith(str(state.root) + os.sep) or not target.is_file():
                    self._send_json(404, {"error": "not_found"})
                    return
                fsize = int(target.stat().st_size)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(fsize))
                self.end_headers()
                with target.open("rb") as fh:
                    shutil.copyfileobj(fh, self.wfile, length=4 << 20)
                return

            self._send_json(404, {"error": "unknown_route"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/reset_partitions":
                with state.lock:
                    state.partitions.clear()
                    prog = state._write_progress_locked(force=True)
                self._send_json(200, {"ok": True, "progress": prog})
                return
            if parsed.path.startswith("/u90_ack/"):
                pts = [p for p in parsed.path[len("/u90_ack/") :].split("/") if p]
                if len(pts) != 2:
                    self._send_json(400, {"error": "invalid_ack"})
                    return
                try:
                    p_idx = int(pts[0])
                except ValueError:
                    self._send_json(400, {"error": "invalid_partition"})
                    return
                cname = os.path.basename(pts[1])
                if cname != pts[1] or cname.startswith(".") or cname == "_EOF.done":
                    self._send_json(400, {"error": "invalid_chunk"})
                    return
                target = (state.root / "u90_spool" / f"part{p_idx:02d}" / cname).resolve()
                if str(target).startswith(str(state.root) + os.sep):
                    target.unlink(missing_ok=True)
                self._send_json(200, {"ok": True})
                return
            if parsed.path.startswith("/work_pop/"):
                wid = re.sub(r"[^A-Za-z0-9_.-]+", "_", parsed.path[len("/work_pop/") :].strip("/")) or "worker"
                clen = int(self.headers.get("Content-Length", "0"))
                body_p = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
                kinds_p = [str(k) for k in body_p.get("kinds") or ()]
                self._send_json(200, {"ok": True, "task": state.pop_task(wid, kinds_p)})
                return
            if parsed.path.startswith(("/work_renew/", "/work_ack/")):
                route = "/work_renew/" if parsed.path.startswith("/work_renew/") else "/work_ack/"
                pts_w = [p for p in parsed.path[len(route) :].split("/") if p]
                clen = int(self.headers.get("Content-Length", "0"))
                body_w = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
                if len(pts_w) != 2 or os.path.basename(pts_w[1]) != pts_w[1]:
                    self._send_json(400, {"error": "invalid_work_route"})
                    return
                tid = pts_w[1]
                token = str(body_w.pop("lease_token", ""))
                ok_lease = (
                    state.renew_lease(tid, token) if route == "/work_renew/" else state.ack_task(tid, token, body_w)
                )
                if ok_lease:
                    self._send_json(200, {"ok": True})
                else:
                    self._send_json(409, {"error": "lease_lost"})
                return
            if parsed.path.startswith("/heartbeat/"):
                pid = parsed.path[len("/heartbeat/") :].strip("/")
                clen = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
                prog = state.update_heartbeat(pid, body)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "total_seq_tokens": prog["sequence_pool"]["total_tokens"],
                        "total_3d_chains": prog["struct3d_pool"]["total_chains_dedup"],
                    },
                )
                return
            self._send_json(404, {"error": "unknown_route"})

        def do_PUT(self) -> None:
            if not self._check_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/stage_file/"):
                rel = urllib.parse.unquote(parsed.path[len("/stage_file/") :]).lstrip("/")
                target = (state.root / rel).resolve()
                if not str(target).startswith(str(state.root) + os.sep):
                    self._send_json(400, {"error": "invalid_relpath"})
                    return
                assert_safe_storage_mount(
                    state.root,
                    min_free_gib=state.min_free_gib,
                    forbid_root_overlay=state.forbid_root_overlay,
                )
                clen = int(self.headers.get("Content-Length", "0"))
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = target.parent / f".{target.name}.tmp_{threading.get_ident()}"
                rem = clen
                try:
                    with tmp_p.open("wb") as fh:
                        while rem > 0:
                            chunk = self.rfile.read(min(4 << 20, rem))
                            if not chunk:
                                break
                            fh.write(chunk)
                            rem -= len(chunk)
                    if rem != 0:
                        raise RuntimeError(f"Incomplete PUT stream ({rem} bytes missing)")
                    os.replace(tmp_p, target)
                    self._send_json(200, {"ok": True, "size_bytes": clen, "sha256": sha256_file(target)})
                except Exception as exc:
                    tmp_p.unlink(missing_ok=True)
                    self._send_json(500, {"error": str(exc)})
                return

            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) != 3 or parts[0] != "upload" or parts[1] not in ALLOWED_SHARD_UPLOAD_KINDS:
                self._send_json(400, {"error": "invalid_upload_path"})
                return
            kind, shard_id = parts[1], parts[2]
            if not re.match(r"^[A-Za-z0-9_.-]+$", shard_id) or shard_id.startswith("."):
                self._send_json(400, {"error": "invalid_shard_id"})
                return

            assert_safe_storage_mount(
                state.root,
                min_free_gib=state.min_free_gib,
                forbid_root_overlay=state.forbid_root_overlay,
            )
            clen = int(self.headers.get("Content-Length", "0"))
            kind_dir = state.root / kind
            tmp_dir = kind_dir / f".{shard_id}.upload_{threading.get_ident()}_{int(time.time() * 1000)}"
            tmp_tar = kind_dir / f".{shard_id}.upload_{threading.get_ident()}.tar"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            try:
                rem = clen
                with tmp_tar.open("wb") as fh:
                    while rem > 0:
                        chunk = self.rfile.read(min(4 << 20, rem))
                        if not chunk:
                            break
                        fh.write(chunk)
                        rem -= len(chunk)
                if rem != 0:
                    raise RuntimeError(f"Truncated shard upload for {shard_id}: {rem} bytes missing")

                _verify_tar_archive_integrity(tmp_tar)
                with tarfile.open(tmp_tar, _detect_local_tar_open_mode(tmp_tar)) as tf:
                    for member in tf.getmembers():
                        mname = os.path.basename(member.name)
                        if not member.isfile() or mname != member.name or mname.startswith(".."):
                            raise ValueError(f"Unsafe tar member {member.name!r}")
                        src_f = tf.extractfile(member)
                        if src_f is not None:
                            with (tmp_dir / mname).open("wb") as out_f:
                                shutil.copyfileobj(src_f, out_f, length=4 << 20)
                tmp_tar.unlink(missing_ok=True)

                verified = verify_sealed_shard_dir(tmp_dir, check_file_hashes=True)
                if verified is None:
                    raise ValueError(f"SHA-256 verification failed for uploaded shard {shard_id}")
                declared_track = str(verified.get("corpus_track", CORPUS_TRACK_ZERO_LEAKAGE))
                if kind in (SEQ_BASE_DIRNAME, STRUCT3D_BASE_DIRNAME) and declared_track != CORPUS_TRACK_ZERO_LEAKAGE:
                    raise ValueError(
                        f"Refusing upload of {declared_track!r} shard {shard_id} into zero-leakage directory {kind}"
                    )
                if (
                    kind in (SEQ_COMPLEMENT_DIRNAME, STRUCT3D_COMPLEMENT_DIRNAME)
                    and declared_track != CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT
                ):
                    raise ValueError(
                        f"Refusing upload of {declared_track!r} shard {shard_id} into complement directory {kind}"
                    )

                prog = state.install_verified_shard(kind, shard_id, tmp_dir, verified)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "shard_id": shard_id,
                        "manifest_sha256": state.shards[kind][shard_id]["manifest_sha256"],
                        "total_seq_tokens": prog["sequence_pool"]["total_tokens"],
                        "total_3d_chains": prog["struct3d_pool"]["total_chains_dedup"],
                    },
                )
            except Exception as exc:
                tmp_tar.unlink(missing_ok=True)
                shutil.rmtree(tmp_dir, ignore_errors=True)
                self._send_json(500, {"error": str(exc)})

    return HubHandler


UPLOAD_RETRY_SEC: float = 600.0  # how long a shard upload is retried while the hub does not answer


def publish_shard_to_hub_or_dir(
    local_shard_dir: Path,
    *,
    kind: str,
    shard_id: str,
    hub_url: str | None = None,
    hub_token: str = "",
    dest_megacorpus_dir: Path | None = None,
    delete_local_after_publish: bool = True,
    min_free_gib: float = 80.0,
    forbid_root_overlay: bool = True,
) -> dict[str, Any]:
    """Publish a verified local `/dev/shm` shard over LAN HTTP (or to `dest_megacorpus_dir`) and delete scratch."""
    if kind not in ALLOWED_SHARD_UPLOAD_KINDS:
        raise ValueError(f"Invalid shard kind {kind!r}")
    verified_local = verify_sealed_shard_dir(local_shard_dir, check_file_hashes=True)
    if verified_local is None:
        raise RuntimeError(f"Local shard {local_shard_dir} failed pre-publish SHA-256 verification")
    declared_track = str(verified_local.get("corpus_track", CORPUS_TRACK_ZERO_LEAKAGE))
    if kind in (SEQ_BASE_DIRNAME, STRUCT3D_BASE_DIRNAME) and declared_track != CORPUS_TRACK_ZERO_LEAKAGE:
        raise RuntimeError(f"Cannot publish {declared_track!r} shard {shard_id} into zero-leakage directory {kind}")
    if (
        kind in (SEQ_COMPLEMENT_DIRNAME, STRUCT3D_COMPLEMENT_DIRNAME)
        and declared_track != CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT
    ):
        raise RuntimeError(f"Cannot publish {declared_track!r} shard {shard_id} into complement directory {kind}")

    result: dict[str, Any] = {"shard_id": shard_id, "kind": kind}

    if dest_megacorpus_dir is not None:
        assert_safe_storage_mount(
            dest_megacorpus_dir,
            min_free_gib=min_free_gib,
            forbid_root_overlay=forbid_root_overlay,
        )
        dst_kind = Path(dest_megacorpus_dir) / kind
        dst_kind.mkdir(parents=True, exist_ok=True)
        final_dst = dst_kind / shard_id
        if local_shard_dir.resolve() != final_dst.resolve():
            tmp_dst = dst_kind / f".{shard_id}.copy_{os.getpid()}"
            shutil.rmtree(tmp_dst, ignore_errors=True)
            shutil.copytree(local_shard_dir, tmp_dst)
            if verify_sealed_shard_dir(tmp_dst, check_file_hashes=True) is None:
                shutil.rmtree(tmp_dst, ignore_errors=True)
                raise RuntimeError(f"Copied shard {tmp_dst} failed SHA-256 verification")
            if final_dst.exists():
                shutil.rmtree(final_dst)
            os.replace(tmp_dst, final_dst)
        result["dest_dir"] = str(final_dst)

    if hub_url:
        tar_tmp = local_shard_dir.parent / f".{shard_id}.upload_{os.getpid()}.tar"
        try:
            with tarfile.open(tar_tmp, "w:") as tf:
                for fp in sorted(local_shard_dir.iterdir()):
                    if fp.is_file():
                        tf.add(fp, arcname=fp.name)
            tar_size = int(tar_tmp.stat().st_size)
            url = f"{hub_url.rstrip('/')}/upload/{kind}/{shard_id}"
            # A hub restart or a stall under load must not fail a task after hours of work: retry for
            # UPLOAD_RETRY_SEC (the worker keeps renewing the lease meanwhile); a 4xx refusal is final at once.
            deadline, attempt = time.monotonic() + UPLOAD_RETRY_SEC, 0
            while True:
                attempt += 1
                try:
                    with tar_tmp.open("rb") as fh:
                        headers = {
                            "Content-Type": "application/x-tar",
                            "Content-Length": str(tar_size),
                        }
                        if hub_token:
                            headers["X-Megacorpus-Token"] = hub_token
                        req = urllib.request.Request(url, data=fh, headers=headers, method="PUT")
                        with urllib.request.urlopen(req, timeout=300) as resp:
                            resp_doc = json.loads(resp.read().decode("utf-8"))
                            if not resp_doc.get("ok"):
                                raise RuntimeError(f"Hub rejected upload: {resp_doc}")
                            result["hub_receipt"] = resp_doc
                            break
                except Exception as exc:
                    refused = isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500
                    if refused or time.monotonic() >= deadline:
                        raise RuntimeError(f"Failed uploading shard {shard_id} after {attempt} attempts: {exc}") from exc
                    time.sleep(min(60.0, 2.0 * attempt))
        finally:
            tar_tmp.unlink(missing_ok=True)

    if delete_local_after_publish and (hub_url or (dest_megacorpus_dir is not None and local_shard_dir.resolve() != (Path(dest_megacorpus_dir) / kind / shard_id).resolve())):
        shutil.rmtree(local_shard_dir, ignore_errors=True)

    return result


def post_hub_heartbeat(
    hub_url: str | None,
    partition_id: str,
    payload: dict[str, Any],
    *,
    hub_token: str = "",
) -> None:
    if not hub_url:
        return
    try:
        raw = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Content-Length": str(len(raw))}
        if hub_token:
            headers["X-Megacorpus-Token"] = hub_token
        req = urllib.request.Request(
            f"{hub_url.rstrip('/')}/heartbeat/{partition_id}",
            data=raw,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# 3. Proxy-Aware Multi-Range Fail-Fast Downloader & Archive Integrity Guards
# --------------------------------------------------------------------------- #

_HTTP_USER_AGENT: str = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _effective_proxy_for_url(url: str, proxy_url: str | None) -> str | None:
    """Return `proxy_url` for external hosts, bypassing proxy for private LAN / loopback Hub URLs."""
    p_clean = str(proxy_url or "").strip()
    if not p_clean:
        return None
    host = (urllib.parse.urlparse(url).hostname or "").strip()
    if not host or host == "localhost":
        return None
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_private or ip_obj.is_loopback:
            return None
    except ValueError:
        pass
    return p_clean


def _is_socks_proxy(proxy_url: str | None) -> bool:
    return bool(proxy_url and proxy_url.strip().lower().startswith(("socks4://", "socks4a://", "socks5://", "socks5h://")))


def _build_url_opener(proxy_url: str | None) -> urllib.request.OpenerDirector:
    if proxy_url and not _is_socks_proxy(proxy_url):
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
    return urllib.request.build_opener()


def _curl_fetch_range_bytes(
    url: str,
    s0: int,
    s1: int,
    *,
    proxy_url: str | None,
    base_headers: Mapping[str, str],
    timeout_sec: float = 60.0,
) -> bytes:
    """Fetch exact byte range `[s0, s1]` via `curl` (supports Xray HTTP & SOCKS5 proxies)."""
    expected_len = s1 - s0 + 1
    cmd = [
        "curl",
        "-4",
        "-fsSL",
        "--connect-timeout",
        "20",
        "--max-time",
        str(max(20, int(timeout_sec))),
        "-r",
        f"{s0}-{s1}",
    ]
    if proxy_url:
        cmd.extend(["-x", proxy_url])
    for hk, hv in base_headers.items():
        cmd.extend(["-H", f"{hk}: {hv}"])
    cmd.append(url)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err_txt = proc.stderr.decode("utf-8", errors="replace").strip()[:200]
        raise RuntimeError(f"curl range {s0}-{s1} failed (rc={proc.returncode}): {err_txt}")
    if len(proc.stdout) != expected_len:
        raise RuntimeError(f"Short curl range read {len(proc.stdout)} != {expected_len}")
    return proc.stdout


def _probe_remote_size_and_range(
    url: str,
    *,
    opener: urllib.request.OpenerDirector,
    base_headers: Mapping[str, str],
    proxy_url: str | None = None,
    max_retries: int = 8,
    timeout_sec: float = 30.0,
) -> tuple[str, int | None, bool]:
    """Query `(final_url, expected_size_or_None, supports_http206)` supporting HTTP & SOCKS5 proxies."""
    last_err: Exception | None = None
    use_socks_curl = _is_socks_proxy(proxy_url)

    for attempt in range(max(1, int(max_retries))):
        try:
            if use_socks_curl:
                cmd = [
                    "curl",
                    "-4",
                    "-sSL",
                    "-D",
                    "-",
                    "-o",
                    "/dev/null",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    str(max(20, int(timeout_sec))),
                    "-r",
                    "0-0",
                    "-x",
                    str(proxy_url),
                    "-w",
                    "\n__FINAL_URL__:%{url_effective}\n__HTTP_CODE__:%{http_code}\n",
                ]
                for hk, hv in base_headers.items():
                    cmd.extend(["-H", f"{hk}: {hv}"])
                cmd.append(url)
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"curl probe rc={proc.returncode}: {proc.stderr.strip()[:200]}")
                final_url = url
                status = 0
                cr = ""
                cl = ""
                for raw_ln in proc.stdout.splitlines():
                    ln = raw_ln.strip()
                    if ln.startswith("__FINAL_URL__:"):
                        final_url = ln.split(":", 1)[1].strip() or url
                    elif ln.startswith("__HTTP_CODE__:"):
                        code_s = ln.split(":", 1)[1].strip()
                        status = int(code_s) if code_s.isdigit() else 0
                    elif ":" in ln:
                        k_h, v_h = ln.split(":", 1)
                        kl = k_h.strip().lower()
                        if kl == "content-range":
                            cr = v_h.strip()
                        elif kl == "content-length":
                            cl = v_h.strip()
                if status == 206 and "/" in cr:
                    tail = cr.rsplit("/", 1)[-1].strip()
                    if tail.isdigit() and int(tail) > 0:
                        return final_url, int(tail), True
                if status == 200:
                    if cl.isdigit():
                        if int(cl) <= 0:
                            raise RuntimeError(f"Remote server returned zero Content-Length for {url}")
                        return final_url, int(cl), False
                    if cl == "":
                        return final_url, None, False
                raise RuntimeError(
                    f"SOCKS probe failed for {url}: status={status}, cr={cr!r}, cl={cl!r}"
                )

            rng_headers = {**base_headers, "Range": "bytes=0-0"}
            req = urllib.request.Request(url, headers=rng_headers)
            resp = opener.open(req, timeout=timeout_sec)
            try:
                final_url = resp.geturl()
                status = int(getattr(resp, "status", 200))
                cr = str(resp.headers.get("Content-Range", "") or "")
                cl = str(resp.headers.get("Content-Length", "") or "")
                resp.read(1)
            finally:
                resp.close()

            if status == 206 and "/" in cr:
                tail = cr.rsplit("/", 1)[-1].strip()
                if tail.isdigit() and int(tail) > 0:
                    return final_url, int(tail), True

            if status == 200 and cl.isdigit():
                if int(cl) <= 0:
                    raise RuntimeError(f"Remote server returned non-positive Content-Length={cl!r} for {url}")
                return final_url, int(cl), False

            head_req = urllib.request.Request(url, headers=dict(base_headers), method="HEAD")
            h_resp = opener.open(head_req, timeout=timeout_sec)
            try:
                final_url = h_resp.geturl()
                h_status = int(getattr(h_resp, "status", 200))
                hcl = str(h_resp.headers.get("Content-Length", "") or "")
                ar = str(h_resp.headers.get("Accept-Ranges", "") or "").lower()
            finally:
                h_resp.close()
            if hcl.isdigit():
                if int(hcl) <= 0:
                    raise RuntimeError(f"Remote server returned non-positive Content-Length={hcl!r} for {url}")
                return final_url, int(hcl), ("bytes" in ar and status == 206)
            if status == 200 and h_status == 200 and cl == "" and hcl == "":
                # Chunked transfer response with no Content-Length header; caller will single-stream + verify EOF
                return final_url, None, False
            raise RuntimeError(f"Remote server returned invalid Content-Length for {url} (cr={cr!r}, cl={cl!r})")
        except Exception as exc:
            last_err = exc
            if attempt + 1 < int(max_retries):
                time.sleep(min(20.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Failed probing Content-Length for {url} after {max_retries} attempts: {last_err}") from last_err


def download_url_parallel_ranges(
    url: str,
    dest_path: Path,
    *,
    proxy_url: str | None = None,
    hub_token: str = "",
    num_connections: int = 16,
    chunk_bytes: int = 4 << 20,
    max_retries: int = 8,
) -> Path:
    """Download an HTTP/HTTPS asset (HTTP or SOCKS5 proxy) + strict `Content-Length` check when provided."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_dl = dest_path.parent / f".{dest_path.name}.part_dl_{os.getpid()}"
    part_dl.unlink(missing_ok=True)

    eff_proxy = _effective_proxy_for_url(url, proxy_url)
    use_socks_curl = _is_socks_proxy(eff_proxy)
    opener = _build_url_opener(eff_proxy)
    base_headers: dict[str, str] = {"User-Agent": _HTTP_USER_AGENT}
    if hub_token and eff_proxy is None:
        base_headers["X-Megacorpus-Token"] = hub_token

    final_url, expected_size, supports_ranges = _probe_remote_size_and_range(
        url,
        opener=opener,
        base_headers=base_headers,
        proxy_url=eff_proxy,
        max_retries=max_retries,
    )
    if expected_size is not None and expected_size <= 0:
        raise RuntimeError(f"Invalid expected_size={expected_size} for {url}")

    def _run_curl_single_stream() -> None:
        last_err: Exception | None = None
        for attempt in range(max(1, int(max_retries))):
            part_dl.unlink(missing_ok=True)
            cmd = [
                "curl",
                "-4",
                "--retry",
                "4",
                "--retry-connrefused",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "20",
                "-A",
                _HTTP_USER_AGENT,
                "-fsSL",
                "-o",
                str(part_dl),
            ]
            if eff_proxy:
                cmd.extend(["-x", eff_proxy])
            if hub_token and eff_proxy is None:
                cmd.extend(["-H", f"X-Megacorpus-Token: {hub_token}"])
            cmd.append(url)
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False)
            if proc.returncode == 0 and part_dl.is_file():
                got_sz = int(part_dl.stat().st_size)
                if got_sz > 0 and (expected_size is None or got_sz == expected_size):
                    return
            got_sz = int(part_dl.stat().st_size) if part_dl.is_file() else -1
            last_err = RuntimeError(
                f"curl rc={proc.returncode} size={got_sz}/{expected_size} stderr={proc.stderr.strip()[:200]}"
            )
            if attempt + 1 < int(max_retries):
                time.sleep(min(20.0, 1.5 * (attempt + 1)))
        part_dl.unlink(missing_ok=True)
        raise RuntimeError(f"Single-stream download failed for {url}: {last_err}")

    try:
        if (
            expected_size is None
            or not supports_ranges
            or expected_size <= int(chunk_bytes) * 2
            or int(num_connections) <= 1
        ):
            _run_curl_single_stream()
        else:
            with part_dl.open("wb") as fh:
                fh.truncate(expected_size)

            ranges: list[tuple[int, int]] = []
            step = max(65536, int(chunk_bytes))
            for start in range(0, expected_size, step):
                end = min(expected_size - 1, start + step - 1)
                ranges.append((start, end))

            url_lock = threading.Lock()
            active_url_box = [final_url]

            def _fetch_span(span: tuple[int, int]) -> int:
                s0, s1 = span
                expected_span = s1 - s0 + 1
                last_span_err: Exception | None = None
                for attempt in range(max(1, int(max_retries))):
                    target_u = active_url_box[0] if attempt == 0 else url
                    try:
                        if use_socks_curl:
                            data = _curl_fetch_range_bytes(
                                target_u,
                                s0,
                                s1,
                                proxy_url=eff_proxy,
                                base_headers=base_headers,
                                timeout_sec=60.0,
                            )
                        else:
                            req = urllib.request.Request(
                                target_u,
                                headers={**base_headers, "Range": f"bytes={s0}-{s1}"},
                            )
                            resp = opener.open(req, timeout=60)
                            try:
                                st_code = int(getattr(resp, "status", 200))
                                new_u = resp.geturl()
                                data = resp.read()
                            finally:
                                resp.close()
                            if st_code != 206:
                                raise RuntimeError(f"Expected HTTP 206 for Range {s0}-{s1}, got {st_code}")
                            if len(data) != expected_span:
                                raise RuntimeError(f"Short range read {len(data)} != {expected_span}")
                            if target_u == url and new_u and new_u != active_url_box[0]:
                                with url_lock:
                                    active_url_box[0] = new_u
                        with part_dl.open("r+b") as out_f:
                            out_f.seek(s0)
                            out_f.write(data)
                        return expected_span
                    except Exception as exc:
                        last_span_err = exc
                        if attempt + 1 < int(max_retries):
                            time.sleep(min(15.0, 1.2 * (attempt + 1)))
                raise RuntimeError(f"Exhausted {max_retries} retries on span {s0}-{s1} of {url}: {last_span_err}")

            n_workers = max(1, min(16, int(num_connections)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                total_written = sum(ex.map(_fetch_span, ranges))
            if total_written != expected_size:
                raise RuntimeError(f"Range sum mismatch for {url}: {total_written} != {expected_size}")

        actual_size = int(part_dl.stat().st_size) if part_dl.is_file() else -1
        if actual_size <= 0:
            raise RuntimeError(f"Downloaded empty/missing file for {url}: actual_size={actual_size}")
        if expected_size is not None and actual_size != expected_size:
            raise RuntimeError(f"Strict Content-Length check failed for {url}: {actual_size} != {expected_size}")
        os.replace(part_dl, dest_path)
        return dest_path
    except BaseException:
        part_dl.unlink(missing_ok=True)
        raise


class TarArchiveIntegrityError(RuntimeError, tarfile.ReadError):
    """Raised when a local `.tar`, `.tar.gz`, or `.tgz` fails magic-byte, gzip EOF, or POSIX TAR trailer checks."""


def _detect_local_tar_open_mode(tar_path: Path) -> str:
    """Auto-detect gzip (`'r:gz'`) vs uncompressed POSIX tar (`'r:'`) from the first 2 magic bytes."""
    if not tar_path.is_file():
        raise FileNotFoundError(f"Archive does not exist: {tar_path}")
    with tar_path.open("rb") as fh:
        header = fh.read(2)
    return "r:gz" if header == b"\x1f\x8b" else "r:"


def _validate_posix_tar_header_block(head_512: bytes, archive_name: str) -> None:
    """Verify the first 512-byte block is a non-empty valid POSIX/GNU tar header."""
    if len(head_512) < 512:
        raise TarArchiveIntegrityError(
            f"Truncated tar header in {archive_name}: got {len(head_512)} < 512 bytes"
        )
    if head_512 == (b"\x00" * 512):
        raise TarArchiveIntegrityError(
            f"Empty tar archive {archive_name}: first 512-byte header block is all zeros"
        )
    try:
        tarfile.TarInfo.frombuf(head_512, encoding=tarfile.ENCODING, errors="surrogateescape")
    except (tarfile.TarError, ValueError, EOFError) as exc:
        raise TarArchiveIntegrityError(
            f"Invalid POSIX tar header in {archive_name}: {exc}"
        ) from exc


def _verify_tar_archive_integrity(tar_path: Path) -> None:
    """Verify full `.tar`, `.tar.gz`, or `.tgz` archive stream EOF, POSIX tar header, and 512-byte zero trailer.

    Inspects the first 2 magic bytes (`\\x1f\\x8b`) rather than filename suffix so `.tgz`-named
    uncompressed POSIX tarballs (e.g. upstream `cath-dataset-nonredundant-S40.pdb.tgz`) validate cleanly.
    """
    if not tar_path.is_file():
        raise FileNotFoundError(f"Archive does not exist: {tar_path}")
    sz = int(tar_path.stat().st_size)
    if sz <= 0:
        raise TarArchiveIntegrityError(f"Empty archive {tar_path.name}: size=0 bytes")

    tar_mode = _detect_local_tar_open_mode(tar_path)
    if tar_mode == "r:":
        if sz < 1024 or (sz % 512) != 0:
            raise TarArchiveIntegrityError(
                f"Truncated or misaligned tar archive {tar_path.name}: size={sz} bytes"
            )
        with tar_path.open("rb") as fh:
            head_512 = fh.read(512)
            fh.seek(-512, os.SEEK_END)
            tail = fh.read(512)
        _validate_posix_tar_header_block(head_512, tar_path.name)
        if tail != (b"\x00" * 512):
            raise TarArchiveIntegrityError(
                f"Truncated tar archive {tar_path.name}: missing mandatory 512-byte zero EOF block"
            )
        return

    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    uncomp_total = 0
    head_buf = bytearray()
    tail_buf = bytearray()
    try:
        with tar_path.open("rb") as fh:
            while True:
                chunk = fh.read(4 << 20)
                if not chunk:
                    break
                out = decomp.decompress(chunk)
                if out:
                    uncomp_total += len(out)
                    if len(head_buf) < 512:
                        head_buf.extend(out[: 512 - len(head_buf)])
                    if len(out) >= 512:
                        tail_buf = bytearray(out[-512:])
                    else:
                        tail_buf.extend(out)
                        if len(tail_buf) > 512:
                            del tail_buf[:-512]
                while decomp.eof and decomp.unused_data:
                    unused = decomp.unused_data
                    if not unused.strip(b"\x00"):
                        break
                    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    out2 = decomp.decompress(unused)
                    if out2:
                        uncomp_total += len(out2)
                        if len(head_buf) < 512:
                            head_buf.extend(out2[: 512 - len(head_buf)])
                        if len(out2) >= 512:
                            tail_buf = bytearray(out2[-512:])
                        else:
                            tail_buf.extend(out2)
                            if len(tail_buf) > 512:
                                del tail_buf[:-512]
        rem = decomp.flush()
    except zlib.error as exc:
        raise TarArchiveIntegrityError(
            f"Corrupt gzip tar archive {tar_path.name}: {exc}"
        ) from exc
    if rem:
        uncomp_total += len(rem)
        if len(head_buf) < 512:
            head_buf.extend(rem[: 512 - len(head_buf)])
        if len(rem) >= 512:
            tail_buf = bytearray(rem[-512:])
        else:
            tail_buf.extend(rem)
            if len(tail_buf) > 512:
                del tail_buf[:-512]
    if not decomp.eof:
        raise TarArchiveIntegrityError(
            f"Truncated gzip tar archive {tar_path.name}: missing gzip CRC32/ISIZE EOF trailer"
        )
    if uncomp_total < 1024 or (uncomp_total % 512) != 0:
        raise TarArchiveIntegrityError(
            f"Truncated or misaligned inner tar stream in {tar_path.name}: uncomp_size={uncomp_total}"
        )
    _validate_posix_tar_header_block(bytes(head_buf[:512]), tar_path.name)
    if bytes(tail_buf) != (b"\x00" * 512):
        raise TarArchiveIntegrityError(
            f"Truncated inner tar stream in {tar_path.name}: missing mandatory 512-byte zero EOF block"
        )


def _verify_uncompressed_tar_eof(tar_path: Path) -> None:
    """Backward-compatible alias invoking full `.tar` / `.tar.gz` / `.tgz` EOF verification."""
    _verify_tar_archive_integrity(tar_path)


def _discover_foldseek_db_prefix(extract_dir: Path) -> Path:
    """Find `<prefix>` inside `extract_dir` where `<prefix>_ca.index` and `<prefix>_ss.index` exist."""
    for ca_idx_p in sorted(extract_dir.rglob("*_ca.index")):
        stem_s = str(ca_idx_p)[: -len("_ca.index")]
        pref = Path(stem_s)
        if Path(f"{pref}.index").is_file() and Path(f"{pref}_ss.index").is_file() and Path(f"{pref}_h.index").is_file():
            return pref
    raise FileNotFoundError(f"No valid Foldseek flat DB (`*_ca.index`, `*_ss.index`, `*_h.index`) in {extract_dir}")


# --------------------------------------------------------------------------- #
# 4. Universe-Wide Zero-Leakage 3D Streaming Worker
#    (`CATH-S40` + `Swiss-Prot v6` + `Foldseek AFDB50` + Reference Proteomes)
# --------------------------------------------------------------------------- #


def run_struct3d_streaming_worker(
    *,
    partition_idx: int,
    num_partitions: int,
    shield_dir: Path,
    work_dir: Path,
    hub_url: str | None = None,
    hub_token: str = "",
    proxy_url: str | None = None,
    dest_megacorpus_dir: Path | None = None,
    corpus_track: str = CORPUS_TRACK_ZERO_LEAKAGE,
    track_a_megacorpus_dir: Path | None = None,
    complement_shield_evicted_only: bool = False,
    cath_s40_tgz: Path | str | None = None,
    stripe_cath_s40: bool = False,
    foldseek_db_sources: Sequence[str] | None = None,
    afdb50_reps_tsv: Path | str | None = None,
    entry_quality_tsv: Path | None = None,
    min_ptm: float = 0.0,
    experimental_structures: bool = False,
    enable_afdb50_cdn_4atom: bool = False,
    afdb50_cdn_chunk_size: int = 4000,
    afdb50_cdn_max_chunks: int = 0,
    tarball_sources: Sequence[str] | None = None,
    skip_default_ebi_tarballs: bool = False,
    stripe_swissprot: bool = True,
    batch_size: int = 25000,
    first_shard_batch_size: int = 5000,
    min_len: int = 50,
    max_len: int = 1024,
    min_plddt: float = 75.0,
    max_archive_retries: int = 3,
    threads: int = 16,
    min_free_gib: float = 80.0,
    max_scratch_gib: float = 120.0,
    forbid_root_overlay: bool = True,
    worker_tag: str = "",
    same_pass_complement_tag: str = "",
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Stream universe-wide 3D archives through Layer-1/2/3 shields (or open_comparable_complement) with fail-fast integrity.

    `same_pass_complement_tag` (Track A over Foldseek flat DBs only) also publishes the Track B complement of the same
    pass: every chain the Layer-1 annotation, Layer-2 or Layer-3 shield evicts (never a Layer-1 exact holdout), under
    the part label a separate complement run with that worker tag would use. Track A output is unchanged.
    """
    if corpus_track not in VALID_CORPUS_TRACKS:
        raise ValueError(f"Unsupported corpus_track={corpus_track!r}; expected {VALID_CORPUS_TRACKS}")
    is_complement = corpus_track == CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT
    same_pass = bool(str(same_pass_complement_tag).strip())
    if same_pass and (
        is_complement or tarball_sources or cath_s40_tgz or enable_afdb50_cdn_4atom or not skip_default_ebi_tarballs
    ):
        raise ValueError("same_pass_complement_tag needs a Track A run over Foldseek flat DB sources only")

    enforce_cpu_only_worker_limits(max_threads=threads, nice_level=15)
    assert_safe_storage_mount(work_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)
    assert_safe_storage_mount(shield_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)
    if dest_megacorpus_dir is not None:
        assert_safe_storage_mount(dest_megacorpus_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)

    work_dir = work_dir.resolve()
    wtag_suffix = f"_{slugify_source_tag(worker_tag)}" if str(worker_tag).strip() else ""
    part_label = (
        f"struct3d_open_comp{wtag_suffix}_part{partition_idx:02d}"
        if is_complement
        else f"struct3d{wtag_suffix}_part{partition_idx:02d}"
    )
    comp_part_label = (
        f"struct3d_open_comp_{slugify_source_tag(same_pass_complement_tag)}_part{partition_idx:02d}" if same_pass else ""
    )
    p_work = work_dir / part_label
    ckpt_dir = p_work / "completed_sources"
    p_work.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    diamond_bin = shield_dir / "bin/diamond"
    foldseek_bin = shield_dir / "bin/foldseek"
    strict30_dmnd = shield_dir / "strict_30.dmnd"
    homolog50_dmnd = shield_dir / "homolog_50.dmnd"
    fs_db_path = shield_dir / "foldseek_target_db/shield_db"
    tmap_p = shield_dir / "foldseek_target_unseen_map.json"

    full_layer1 = Layer1ShieldIndex.load_from_dir(shield_dir)
    if is_complement:
        layer1 = _build_exact_only_layer1_shield(full_layer1)
        shield_fps = _collect_l1_exact_holdout_fingerprint(shield_dir)
        if complement_shield_evicted_only:
            collect_decontamination_shield_fingerprints(shield_dir, require_layer3=True)
            tkey_is_unseen = json.loads(tmap_p.read_text(encoding="utf-8"))
        else:
            tkey_is_unseen = {}
        track_a_existing_b32 = _load_existing_track_a_struct3d_shas(
            local_megacorpus_dir=(track_a_megacorpus_dir or dest_megacorpus_dir),
            hub_url=hub_url,
            hub_token=hub_token,
        )
    else:
        layer1 = full_layer1
        shield_fps = collect_decontamination_shield_fingerprints(shield_dir, require_layer3=True)
        tkey_is_unseen = json.loads(tmap_p.read_text(encoding="utf-8"))
        track_a_existing_b32 = set()

    comp_shield_fps = _collect_l1_exact_holdout_fingerprint(shield_dir) if same_pass else {}
    cached_3di = _load_cached_3di_map(shield_dir)
    seen_b32: set[bytes] = set()

    shard_counter = 0
    totals: dict[str, int] = {
        "n_tar_members_seen": 0,
        "n_candidates_l1_kept": 0,
        "n_l2_evicted": 0,
        "n_l3_evicted": 0,
        "n_3d_chains_emitted": 0,
        "n_3d_residues_emitted": 0,
        "n_shards_emitted": 0,
    }
    if is_complement:
        totals["n_track_a_existing_skipped"] = 0
    if same_pass:
        totals["n_complement_chains_emitted"] = 0
        totals["n_complement_shards_emitted"] = 0
    comp_counter = 0
    comp_buf: list[StreamingCandidate3D] = []
    comp_owner: dict[str, str] = {}
    pending_l1_exact = 0
    pending_l1_ann = 0
    pending_l2_evicted = 0
    pending_l3_evicted = 0
    pending_screened = 0

    def _flush_candidate_batch(cands: list[StreamingCandidate3D], source_tag: str, plddt_provenance: str) -> None:
        nonlocal shard_counter, pending_l1_exact, pending_l1_ann, pending_l2_evicted, pending_l3_evicted, pending_screened
        if not cands:
            return
        assert_scratch_budget(work_dir, max_used_gib=max_scratch_gib)
        shard_id = f"{part_label}_shard{shard_counter:04d}"

        if not is_complement:
            # Layer-2 DIAMOND (<30% + twilight vs strict_30.dmnd, <50% vs homolog_50.dmnd)
            q_pairs = [(f"c{i}", c.sequence) for i, c in enumerate(cands)]
            l2 = screen_batch_layer2_diamond(
                diamond_bin,
                q_pairs,
                strict30_dmnd,
                homolog50_dmnd,
                p_work,
                threads=threads,
                tag_prefix=f"{shard_id}_b",
            )
            ev_l2 = l2["evicted_all"]
            totals["n_l2_evicted"] += len(ev_l2)
            l2_survivors = [c for i, c in enumerate(cands) if f"c{i}" not in ev_l2]

            # Layer-3 Foldseek (TM < 0.50 & LDDT < 0.60 vs 10,294 WT + 97+ unseen-fold) + aligned uint8 3Di
            chains_to_emit, l3_st = screen_batch_layer3_foldseek_and_3di(
                foldseek_bin,
                l2_survivors,
                fs_db_path,
                tkey_is_unseen,
                p_work,
                threads=threads,
                existing_3di_by_b32=cached_3di,
            )
            n_l3_here = int(l3_st["n_evicted_unseen"] + l3_st["n_evicted_wt"])
            totals["n_l3_evicted"] += n_l3_here
            pending_l2_evicted += len(ev_l2)
            pending_l3_evicted += n_l3_here
            pending_screened += len(cands)
            if same_pass:
                kept_shas = {c_ok.seq_sha256_b32 for c_ok, _ in chains_to_emit}
                _queue_complement([c for c in cands if c.seq_sha256_b32 not in kept_shas], source_tag, plddt_provenance)
        elif complement_shield_evicted_only:
            comp_selected: list[StreamingCandidate3D] = []
            l1_survivors: list[StreamingCandidate3D] = []
            for c in cands:
                ok_full, _ = full_layer1.resolve_and_check(c.record_id, c.family_str, c.seq_sha256_b32)
                if not ok_full:
                    comp_selected.append(c)
                else:
                    l1_survivors.append(c)
            if l1_survivors:
                q_pairs_c = [(f"c{i}", c.sequence) for i, c in enumerate(l1_survivors)]
                l2_c = screen_batch_layer2_diamond(
                    diamond_bin,
                    q_pairs_c,
                    strict30_dmnd,
                    homolog50_dmnd,
                    p_work,
                    threads=threads,
                    tag_prefix=f"{shard_id}_cb",
                )
                ev_l2_c = l2_c["evicted_all"]
                l2_rem: list[StreamingCandidate3D] = []
                for i, c in enumerate(l1_survivors):
                    if f"c{i}" in ev_l2_c:
                        comp_selected.append(c)
                    else:
                        l2_rem.append(c)
                if l2_rem:
                    l3_clean, _ = screen_batch_layer3_foldseek_and_3di(
                        foldseek_bin,
                        l2_rem,
                        fs_db_path,
                        tkey_is_unseen,
                        p_work,
                        threads=threads,
                        existing_3di_by_b32=cached_3di,
                    )
                    clean_shas = {c_ok.seq_sha256_b32 for c_ok, _ in l3_clean}
                    for c in l2_rem:
                        if c.seq_sha256_b32 not in clean_shas:
                            comp_selected.append(c)
            pending_screened += len(cands)
            chains_to_emit = _extract_complement_3di_batch(
                foldseek_bin,
                comp_selected,
                p_work,
                threads=threads,
                existing_3di_by_b32=cached_3di,
            )
        else:
            pending_screened += len(cands)
            chains_to_emit = _extract_complement_3di_batch(
                foldseek_bin,
                cands,
                p_work,
                threads=threads,
                existing_3di_by_b32=cached_3di,
            )

        if not chains_to_emit:
            return

        shard_counter += 1
        shard_screened = pending_l1_exact + pending_l1_ann + pending_screened
        shard_evicted = {
            "l1_exact": pending_l1_exact,
            "l1_annotation": pending_l1_ann,
            "l2_diamond": pending_l2_evicted,
            "l3_foldseek": pending_l3_evicted,
            "kept_count": len(chains_to_emit),
        }
        pending_l1_exact = 0
        pending_l1_ann = 0
        pending_l2_evicted = 0
        pending_l3_evicted = 0
        pending_screened = 0

        _publish_shard(
            chains_to_emit,
            shard_id,
            source_tag,
            plddt_provenance,
            complement=is_complement,
            shields=shield_fps,
            screened_count=shard_screened,
            evicted_counts=shard_evicted,
        )

    def _publish_shard(
        chains: list[tuple[StreamingCandidate3D, np.ndarray]],
        shard_id: str,
        source_tag: str,
        plddt_provenance: str,
        *,
        complement: bool,
        shields: Mapping[str, Any],
        screened_count: int | None,
        evicted_counts: Mapping[str, int] | None,
    ) -> None:
        local_shard = p_work / shard_id
        manifest = write_struct3d_megacorpus_shard(
            local_shard,
            chains,
            shard_id=shard_id,
            source_tag=source_tag,
            decontamination_shields=shields,
            screened_count=screened_count,
            evicted_counts=evicted_counts,
            plddt_provenance=plddt_provenance,
            min_free_gib=min_free_gib,
            forbid_root_overlay=forbid_root_overlay,
        )
        if complement:
            manifest["corpus_track"] = CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT
            assert_no_forbidden_infra_strings(manifest, label="struct3d_open_complement_shard_manifest")
            write_json_with_sha256(local_shard / "shard_manifest.json", manifest)
        publish_shard_to_hub_or_dir(
            local_shard,
            kind=STRUCT3D_COMPLEMENT_DIRNAME if complement else STRUCT3D_BASE_DIRNAME,
            shard_id=shard_id,
            hub_url=hub_url,
            hub_token=hub_token,
            dest_megacorpus_dir=dest_megacorpus_dir,
            delete_local_after_publish=True,
            min_free_gib=min_free_gib,
            forbid_root_overlay=forbid_root_overlay,
        )
        if same_pass and complement:
            totals["n_complement_chains_emitted"] += int(manifest["n_chains"])
            totals["n_complement_shards_emitted"] += 1
        else:
            totals["n_3d_chains_emitted"] += int(manifest["n_chains"])
            totals["n_3d_residues_emitted"] += int(manifest["total_residues"])
            totals["n_shards_emitted"] += 1
        _log(
            f"[{part_label}] Published {shard_id} ({source_tag}): chains={manifest['n_chains']:,}, "
            f"residues={manifest['total_residues']:,}, cum_chains={totals['n_3d_chains_emitted']:,}",
            log_path,
        )
        post_hub_heartbeat(
            hub_url,
            part_label,
            {
                "role": "struct3d_open_complement" if is_complement else "struct3d",
                "corpus_track": corpus_track,
                "status": "streaming",
                "active_source": source_tag,
                "scratch_used_gib": round(measure_directory_gib(work_dir), 3),
                **totals,
            },
            hub_token=hub_token,
        )

    def _flush_complement() -> None:
        """Publish the buffered same-pass complement as one Track B shard (Layer-1 exact holdouts never reach it)."""
        nonlocal comp_counter
        if not comp_buf:
            return
        chains = _extract_complement_3di_batch(
            foldseek_bin, comp_buf, p_work, threads=threads, existing_3di_by_b32=cached_3di
        )
        n_cands = len(comp_buf)
        comp_buf.clear()
        if not chains:
            return
        shard_id = f"{comp_part_label}_shard{comp_counter:04d}"
        comp_counter += 1
        _publish_shard(
            chains,
            shard_id,
            comp_owner["source_tag"],
            comp_owner["plddt_provenance"],
            complement=True,
            shields=comp_shield_fps,
            screened_count=n_cands,
            evicted_counts=None,
        )

    def _queue_complement(cands: Sequence[StreamingCandidate3D], source_tag: str, plddt_provenance: str) -> None:
        if comp_buf and comp_owner.get("source_tag") != source_tag:
            _flush_complement()
        comp_owner["source_tag"] = source_tag
        comp_owner["plddt_provenance"] = plddt_provenance
        for cand in cands:
            comp_buf.append(cand)
            if len(comp_buf) >= int(batch_size):
                _flush_complement()

    # Candidate buffer holds chains of exactly one source tag (and one pLDDT provenance) at a time
    buf_3d: list[StreamingCandidate3D] = []
    buf_owner: dict[str, str] = {}

    def _flush_buffer() -> None:
        if buf_3d:
            _flush_candidate_batch(buf_3d, buf_owner["source_tag"], buf_owner["plddt_provenance"])
            buf_3d.clear()

    def _commit_verified_source_candidates(
        source_cands: list[StreamingCandidate3D],
        source_seen_b32: set[bytes],
        source_tag: str,
        plddt_provenance: str,
        *,
        flush_immediately_if_first: bool = True,
    ) -> None:
        if buf_3d and buf_owner.get("source_tag") != source_tag:
            _flush_buffer()
        buf_owner["source_tag"] = source_tag
        buf_owner["plddt_provenance"] = plddt_provenance
        seen_b32.update(source_seen_b32)
        for cand in source_cands:
            if cand.l1_annotation_evicted:
                _queue_complement([cand], source_tag, plddt_provenance)
                continue
            if is_complement and cand.seq_sha256_b32 in track_a_existing_b32:
                totals["n_track_a_existing_skipped"] += 1
                continue
            buf_3d.append(cand)
            cur_target_bs = int(first_shard_batch_size) if totals["n_shards_emitted"] == 0 else int(batch_size)
            if len(buf_3d) >= cur_target_bs:
                _flush_buffer()
        if flush_immediately_if_first and totals["n_shards_emitted"] == 0:
            _flush_buffer()

    def _ingest_tar_archive_transactional(
        src_url_or_path: str,
        *,
        slice_tag: str,
        source_kind: str,
        require_plddt: bool,
        eff_min_plddt: float,
        mod_off: int,
        mod_stride: int,
    ) -> None:
        nonlocal pending_l1_exact, pending_l1_ann
        done_flag = ckpt_dir / f"{slice_tag}.done"
        if done_flag.is_file():
            return
        is_remote = src_url_or_path.startswith(("http://", "https://"))
        max_tries = max(1, int(max_archive_retries)) if is_remote else 1
        last_err: Exception | None = None

        for attempt in range(max_tries):
            _log(
                f"[{part_label}] Streaming {source_kind} slice {slice_tag} (attempt {attempt + 1}/{max_tries})...",
                log_path,
            )
            post_hub_heartbeat(
                hub_url,
                part_label,
                {
                    "role": "struct3d",
                    "status": "streaming",
                    "active_source": slice_tag,
                    "scratch_used_gib": round(measure_directory_gib(work_dir), 3),
                    **totals,
                },
                hub_token=hub_token,
            )
            temp_tar_path: Path | None = None
            source_cands: list[StreamingCandidate3D] = []
            source_seen = set(seen_b32)
            st_a: dict[str, int] = {}
            try:
                if is_remote:
                    assert_scratch_budget(work_dir, max_used_gib=max_scratch_gib)
                    ext = ".tar.gz" if src_url_or_path.endswith((".tar.gz", ".tgz")) else ".tar"
                    temp_tar_path = p_work / f".{slice_tag}.spool{ext}"
                    download_url_parallel_ranges(
                        src_url_or_path,
                        temp_tar_path,
                        proxy_url=proxy_url,
                        hub_token=hub_token,
                        num_connections=16,
                        max_retries=8,
                    )
                    tar_open_path = temp_tar_path
                else:
                    tar_open_path = Path(src_url_or_path)

                _verify_uncompressed_tar_eof(tar_open_path)
                with tar_open_path.open("rb") as stream_fh:
                    for cand in iter_afdb_tar_stream(
                        stream_fh,
                        layer1=layer1,
                        seen_sha256_b32=source_seen,
                        source_kind=source_kind,
                        min_len=min_len,
                        max_len=max_len,
                        min_plddt=eff_min_plddt,
                        require_plddt=require_plddt,
                        member_mod_offset=mod_off,
                        member_mod_stride=mod_stride,
                        stats_out=st_a,
                    ):
                        source_cands.append(cand)

                totals["n_tar_members_seen"] += int(st_a.get("n_tar_members_seen", 0))
                totals["n_candidates_l1_kept"] += int(st_a.get("n_candidates_yielded", 0))
                pending_l1_exact += int(st_a.get("n_layer1_exact_evicted", 0))
                pending_l1_ann += int(st_a.get("n_layer1_annotation_evicted", 0))
                _commit_verified_source_candidates(
                    source_cands,
                    source_seen,
                    slice_tag,
                    "per_residue_bfactor_plddt" if require_plddt else EXPERIMENTAL_PLDDT_PROVENANCE,
                )
                done_flag.write_text(_now_utc() + "\n", encoding="utf-8")
                return
            except Exception as exc:
                last_err = exc
                source_cands.clear()
                _log(
                    f"[{part_label}] Archive error on {slice_tag} (attempt {attempt + 1}/{max_tries}): {exc}",
                    log_path,
                )
                if attempt + 1 < max_tries:
                    time.sleep(min(20.0, 2.0 * (attempt + 1)))
            finally:
                if temp_tar_path is not None:
                    temp_tar_path.unlink(missing_ok=True)

        raise RuntimeError(
            f"[{part_label}] Fail-fast abort on corrupt/truncated 3D archive {slice_tag} after {max_tries} attempts: {last_err}"
        ) from last_err

    # 4a. Tier-1 Priority: CATH-S40 experimental crystal 4-atom [N, CA, C, O] domains
    if cath_s40_tgz is not None:
        cath_s = str(cath_s40_tgz).strip()
        if cath_s and (cath_s.startswith(("http://", "https://")) or Path(cath_s).is_file()):
            c_stride = max(1, int(num_partitions)) if stripe_cath_s40 else 1
            c_off = int(partition_idx) % c_stride if stripe_cath_s40 else 0
            c_tag = f"cath_s40_m{c_off}of{c_stride}" if c_stride > 1 else "cath_s40"
            _ingest_tar_archive_transactional(
                cath_s,
                slice_tag=c_tag,
                source_kind="cath_s40",
                require_plddt=False,
                eff_min_plddt=0.0,
                mod_off=c_off,
                mod_stride=c_stride,
            )
            _flush_buffer()

    # Optional AFDB-Cluster v6 universe-wide representative pLDDT lookup (`2,597,930` clusters)
    rep_plddt_map: dict[str, float] | None = None
    local_reps_tsv: Path | None = None
    if afdb50_reps_tsv is not None and str(afdb50_reps_tsv).strip():
        reps_s = str(afdb50_reps_tsv).strip()
        if reps_s.startswith(("http://", "https://")):
            dl_reps = p_work / "afdb_clu_v6_reps.tsv.gz"
            if not dl_reps.is_file():
                download_url_parallel_ranges(
                    reps_s,
                    dl_reps,
                    proxy_url=proxy_url,
                    hub_token=hub_token,
                    num_connections=8,
                    max_retries=8,
                )
            local_reps_tsv = dl_reps
        elif Path(reps_s).is_file():
            local_reps_tsv = Path(reps_s)
        if local_reps_tsv is not None and local_reps_tsv.is_file():
            rep_plddt_map = load_afdb_cluster_rep_plddt_map(
                local_reps_tsv,
                min_len=min_len,
                max_len=max_len,
                min_plddt=0.0,
            )
            _log(
                f"[{part_label}] Loaded {len(rep_plddt_map):,} AFDB-Cluster v6 representative pLDDTs",
                log_path,
            )

    # Foldseek flat DBs carry no confidence values: predicted entries take theirs from a per-entry pLDDT (and pTM)
    # map; entries absent from the map are kept with a null confidence (never a defaulted value).
    fs_plddt_by_entry: dict[str, float] | None = None
    fs_ptm_by_entry: dict[str, float] | None = None
    if experimental_structures:
        fs_plddt_provenance = EXPERIMENTAL_PLDDT_PROVENANCE
    elif entry_quality_tsv is not None:
        fs_plddt_by_entry, fs_ptm_by_entry = load_entry_quality_tsv(Path(entry_quality_tsv))
        fs_plddt_provenance = "per_entry_quality_tsv"
    else:
        fs_plddt_by_entry = rep_plddt_map
        fs_plddt_provenance = "afdb_cluster_rep_plddt"
    if foldseek_db_sources and not experimental_structures and fs_plddt_by_entry is None:
        raise ValueError(
            "Predicted Foldseek DB sources need --entry-quality-tsv or --afdb50-reps-tsv "
            "(or --experimental-structures for PDB/CATH); entries the map lacks get a null confidence"
        )

    # 4b. Tier-2 Priority: Universe-Wide Foldseek Flat Databases (e.g. `afdb_swissprot.tar.gz` 542k, `afdb50.tar.gz`)
    for raw_fs_src in list(foldseek_db_sources or ()):
        if "=" in str(raw_fs_src) and not str(raw_fs_src).startswith(("http://", "https://")):
            explicit_fs_tag, fs_src = str(raw_fs_src).split("=", 1)
            explicit_fs_tag = slugify_source_tag(explicit_fs_tag)
        else:
            explicit_fs_tag = ""
            fs_src = str(raw_fs_src)
        fs_stem = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.basename(fs_src))
        for suf in (".tar.gz", ".tgz", ".tar"):
            if fs_stem.endswith(suf):
                fs_stem = fs_stem[: -len(suf)]
                break
        f_stride = max(1, int(num_partitions))
        f_off = int(partition_idx) % f_stride
        base_fs_tag = explicit_fs_tag or f"foldseek_{fs_stem}"
        f_tag = f"{base_fs_tag}_m{f_off}of{f_stride}" if (f_stride > 1 and not explicit_fs_tag) else base_fs_tag
        done_fs = ckpt_dir / f"{f_tag}.done"
        if done_fs.is_file():
            continue

        is_remote_fs = fs_src.startswith(("http://", "https://"))
        max_tries = max(1, int(max_archive_retries)) if is_remote_fs else 1
        last_fs_err: Exception | None = None
        for attempt in range(max_tries):
            _log(
                f"[{part_label}] Streaming Foldseek universe DB {f_tag} (attempt {attempt + 1}/{max_tries})...",
                log_path,
            )
            post_hub_heartbeat(
                hub_url,
                part_label,
                {
                    "role": "struct3d",
                    "status": "streaming_foldseek_db",
                    "active_source": f_tag,
                    "scratch_used_gib": round(measure_directory_gib(work_dir), 3),
                    **totals,
                },
                hub_token=hub_token,
            )
            tmp_fs_tar: Path | None = None
            extract_dir = p_work / f".{f_tag}_extract_{os.getpid()}"
            shutil.rmtree(extract_dir, ignore_errors=True)
            source_cands_fs: list[StreamingCandidate3D] = []
            source_seen_fs = set(seen_b32)
            st_fs: dict[str, int] = {}
            try:
                if is_remote_fs:
                    assert_scratch_budget(work_dir, max_used_gib=max_scratch_gib)
                    tmp_fs_tar = p_work / f".{f_tag}.spool.tar.gz"
                    download_url_parallel_ranges(
                        fs_src,
                        tmp_fs_tar,
                        proxy_url=proxy_url,
                        hub_token=hub_token,
                        num_connections=16,
                        max_retries=8,
                    )
                    fs_path = tmp_fs_tar
                else:
                    fs_path = Path(fs_src)

                if fs_path.is_dir():
                    db_pref = _discover_foldseek_db_prefix(fs_path)
                elif Path(f"{fs_path}.index").is_file() and Path(f"{fs_path}_ca.index").is_file():
                    db_pref = fs_path
                else:
                    _verify_tar_archive_integrity(fs_path)
                    fs_tar_mode = _detect_local_tar_open_mode(fs_path)
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(fs_path, fs_tar_mode) as tf_fs:
                        for member in tf_fs:
                            if not member.isfile():
                                continue
                            mbase = os.path.basename(member.name)
                            if not mbase or mbase.startswith(".."):
                                continue
                            src_f = tf_fs.extractfile(member)
                            if src_f is not None:
                                dst_p = extract_dir / mbase
                                with dst_p.open("wb") as out_f:
                                    shutil.copyfileobj(src_f, out_f, length=4 << 20)
                                if int(member.size) > 0 and int(dst_p.stat().st_size) != int(member.size):
                                    raise tarfile.ReadError(
                                        f"Truncated Foldseek tar member {mbase}: {dst_p.stat().st_size} != {member.size}"
                                    )
                    if tmp_fs_tar is not None:
                        tmp_fs_tar.unlink(missing_ok=True)
                    db_pref = _discover_foldseek_db_prefix(extract_dir)

                stream_batch_cap = max(1000, min(int(batch_size), 3500))
                for cand in iter_foldseek_flat_db(
                    db_pref,
                    layer1=layer1,
                    seen_sha256_b32=source_seen_fs,
                    plddt_by_entry=fs_plddt_by_entry,
                    ptm_by_entry=fs_ptm_by_entry,
                    experimental_structures=experimental_structures,
                    source_kind=base_fs_tag,
                    min_len=min_len,
                    max_len=max_len,
                    min_plddt=min_plddt,
                    min_ptm=min_ptm,
                    member_mod_offset=f_off,
                    member_mod_stride=f_stride,
                    stats_out=st_fs,
                    keep_l1_annotation_evicted=same_pass,
                ):
                    source_cands_fs.append(cand)
                    if not is_remote_fs and len(source_cands_fs) >= stream_batch_cap:
                        _commit_verified_source_candidates(
                            source_cands_fs, source_seen_fs, f_tag, fs_plddt_provenance
                        )
                        source_cands_fs.clear()

                # Delete extracted multi-GB Foldseek flat DB files BEFORE final DIAMOND/Foldseek screening
                shutil.rmtree(extract_dir, ignore_errors=True)
                totals["n_tar_members_seen"] += int(st_fs.get("n_db_entries_seen", 0))
                totals["n_candidates_l1_kept"] += int(st_fs.get("n_candidates_yielded", 0))
                totals["n_confidence_null_kept"] = totals.get("n_confidence_null_kept", 0) + int(
                    st_fs.get("n_confidence_null_kept", 0)
                )
                pending_l1_exact += int(st_fs.get("n_layer1_exact_evicted", 0))
                pending_l1_ann += int(st_fs.get("n_layer1_annotation_evicted", 0))
                _log(
                    f"[{part_label}] {f_tag} pLDDT coverage ({fs_plddt_provenance}): "
                    f"selected={st_fs.get('n_db_entries_selected', 0):,}, "
                    f"confidence_null_kept={st_fs.get('n_confidence_null_kept', 0):,}, "
                    f"quality_or_len_filtered={st_fs.get('n_plddt_or_len_filtered', 0):,}, "
                    f"candidates={st_fs.get('n_candidates_yielded', 0):,}",
                    log_path,
                )
                if source_cands_fs:
                    _commit_verified_source_candidates(source_cands_fs, source_seen_fs, f_tag, fs_plddt_provenance)
                    source_cands_fs.clear()
                done_fs.write_text(_now_utc() + "\n", encoding="utf-8")
                last_fs_err = None
                break
            except Exception as exc:
                last_fs_err = exc
                source_cands_fs.clear()
                _log(
                    f"[{part_label}] Foldseek DB error on {f_tag} (attempt {attempt + 1}/{max_tries}): {exc}",
                    log_path,
                )
                if attempt + 1 < max_tries:
                    time.sleep(min(20.0, 2.0 * (attempt + 1)))
            finally:
                if tmp_fs_tar is not None:
                    tmp_fs_tar.unlink(missing_ok=True)
                shutil.rmtree(extract_dir, ignore_errors=True)
        if last_fs_err is not None:
            raise RuntimeError(
                f"[{part_label}] Fail-fast abort on Foldseek DB {f_tag} after {max_tries} attempts: {last_fs_err}"
            ) from last_fs_err

    # 4c. Tier-3 Priority: Universe-Wide AFDB50 / AFDB-Cluster v6 Full 4-Atom [N, CA, C, O] Representatives
    if enable_afdb50_cdn_4atom and local_reps_tsv is not None and local_reps_tsv.is_file():
        my_rep_accs: list[str] = []
        opener_r = gzip.open if local_reps_tsv.name.endswith(".gz") else open
        r_stride = max(1, int(num_partitions))
        r_off = int(partition_idx) % r_stride
        valid_idx = -1
        with opener_r(local_reps_tsv, "rt", encoding="utf-8", errors="replace") as fh_r:
            for ln in fh_r:
                pts = ln.rstrip("\n").split("\t")
                if len(pts) < 6:
                    continue
                try:
                    r_len = int(pts[3])
                    r_pld = float(pts[5])
                except ValueError:
                    continue
                if r_len < int(min_len) or r_len > int(max_len) or r_pld < float(min_plddt):
                    continue
                valid_idx += 1
                if (valid_idx % r_stride) != r_off:
                    continue
                acc = extract_uniprot_accession(pts[0])
                if acc in layer1.forbidden_accs:
                    continue
                mfam = layer1.clean_acc_to_fam.get(acc, "")
                if mfam in ("FORBIDDEN", "FORBIDDEN_BRIDGE") or is_family_forbidden(mfam, layer1.forbidden_sigs):
                    continue
                my_rep_accs.append(acc)

        c_sz = max(64, int(afdb50_cdn_chunk_size))
        n_chunks_total = (len(my_rep_accs) + c_sz - 1) // c_sz
        if int(afdb50_cdn_max_chunks) > 0:
            n_chunks_total = min(n_chunks_total, int(afdb50_cdn_max_chunks))
        _log(
            f"[{part_label}] Queued {len(my_rep_accs):,} Layer-1-clean AFDB50 universe-wide 4-atom representatives "
            f"across {n_chunks_total} chunks",
            log_path,
        )
        eff_cdn_proxy = _effective_proxy_for_url(
            ALPHAFOLD_CDN_PDB_V6_TEMPLATE.format(accession="P00533"),
            proxy_url,
        )
        for c_idx in range(n_chunks_total):
            c_tag = f"afdb50_4atom_p{partition_idx:02d}_c{c_idx:04d}"
            done_c = ckpt_dir / f"{c_tag}.done"
            if done_c.is_file():
                continue
            chunk_accs = my_rep_accs[c_idx * c_sz : (c_idx + 1) * c_sz]
            if not chunk_accs:
                continue
            assert_scratch_budget(work_dir, max_used_gib=max_scratch_gib)
            post_hub_heartbeat(
                hub_url,
                part_label,
                {
                    "role": "struct3d",
                    "status": "fetching_afdb50_4atom",
                    "active_source": c_tag,
                    "scratch_used_gib": round(measure_directory_gib(work_dir), 3),
                    **totals,
                },
                hub_token=hub_token,
            )
            pdb_dl_dir = p_work / f".{c_tag}_pdbs"
            cfg_file = p_work / f".{c_tag}_curl.cfg"
            shutil.rmtree(pdb_dl_dir, ignore_errors=True)
            pdb_dl_dir.mkdir(parents=True, exist_ok=True)
            try:
                remaining_accs = list(chunk_accs)
                for dl_try in range(max(1, int(max_archive_retries))):
                    cfg_lines: list[str] = []
                    for acc in remaining_accs:
                        out_p = pdb_dl_dir / f"{acc}.pdb"
                        if not out_p.is_file() or out_p.stat().st_size == 0:
                            u_pdb = ALPHAFOLD_CDN_PDB_V6_TEMPLATE.format(accession=acc)
                            cfg_lines.append(f'url = "{u_pdb}"\noutput = "{out_p}"\n')
                    if not cfg_lines:
                        break
                    cfg_file.write_text("".join(cfg_lines), encoding="utf-8")
                    cmd_c = [
                        "curl",
                        "--parallel",
                        "--parallel-max",
                        "4",
                        "--compressed",
                        "--retry",
                        "2",
                        "--connect-timeout",
                        "12",
                        "--speed-time",
                        "10",
                        "--speed-limit",
                        "1024",
                        "--max-time",
                        "25",
                        "-A",
                        _HTTP_USER_AGENT,
                        "-fsSL",
                        "-K",
                        str(cfg_file),
                    ]
                    if eff_cdn_proxy:
                        cmd_c.extend(["-x", eff_cdn_proxy])
                    subprocess.run(cmd_c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                    for fp in list(pdb_dl_dir.iterdir()):
                        if fp.is_file() and fp.stat().st_size == 0:
                            fp.unlink(missing_ok=True)
                    got_now = {fp.stem for fp in pdb_dl_dir.glob("*.pdb") if fp.stat().st_size > 0}
                    remaining_accs = [a for a in chunk_accs if a not in got_now]
                    if len(got_now) >= int(0.85 * len(chunk_accs)):
                        break
                    if dl_try + 1 < max(1, int(max_archive_retries)):
                        time.sleep(2.0 * (dl_try + 1))

                pdb_files = sorted(fp for fp in pdb_dl_dir.glob("*.pdb") if fp.stat().st_size > 0)
                if len(pdb_files) < max(1, int(0.50 * len(chunk_accs))):
                    raise RuntimeError(
                        f"AFDB50 4-atom chunk {c_tag} fetched only {len(pdb_files)}/{len(chunk_accs)} PDBs (<50% quorum)"
                    )

                cands_chunk: list[StreamingCandidate3D] = []
                seen_chunk = set(seen_b32)
                for fp in pdb_files:
                    acc = fp.stem
                    raw_b = fp.read_bytes()
                    if b"END" not in raw_b[-64:] and b"ATOM  " not in raw_b:
                        continue
                    mfam = normalize_family_id(layer1.clean_acc_to_fam.get(acc, "")) or f"AF3D:{acc[:4] or 'UNKN'}"
                    parsed = parse_ncaco_pdb_bytes(
                        raw_b,
                        record_id=f"AFDB50_{acc}",
                        source_kind="afdb50_v6_4atom",
                        min_len=min_len,
                        max_len=max_len,
                        min_plddt=min_plddt,
                        require_plddt=True,
                        family_str=mfam,
                    )
                    if parsed is None:
                        continue
                    if parsed.seq_sha256_b32 in layer1.holdout_sha256_b32 or parsed.seq_sha256_b32 in seen_chunk:
                        continue
                    seen_chunk.add(parsed.seq_sha256_b32)
                    cands_chunk.append(parsed)

                shutil.rmtree(pdb_dl_dir, ignore_errors=True)
                cfg_file.unlink(missing_ok=True)
                totals["n_tar_members_seen"] += len(pdb_files)
                totals["n_candidates_l1_kept"] += len(cands_chunk)
                _commit_verified_source_candidates(cands_chunk, seen_chunk, c_tag, "per_residue_bfactor_plddt")
                done_c.write_text(_now_utc() + "\n", encoding="utf-8")
            finally:
                shutil.rmtree(pdb_dl_dir, ignore_errors=True)
                cfg_file.unlink(missing_ok=True)

    # 4d. Tier-4: Assigned EBI AlphaFold v6 tarball schedule (`swissprot_pdb_v6.tar` striped at front + 48 UP proteomes)
    if tarball_sources is not None:
        all_names = list(tarball_sources)
        is_custom_paths = any("/" in s or Path(s).exists() for s in all_names)
    elif skip_default_ebi_tarballs:
        all_names = []
        is_custom_paths = True
    else:
        all_names = list(CANONICAL_EBI_AFDB_V6_TARBALLS)
        is_custom_paths = False

    if is_custom_paths:
        my_slices = [
            (
                s,
                os.path.basename(s).removesuffix(".tar.gz").removesuffix(".tgz").removesuffix(".tar").removesuffix(".gz"),
                0,
                1,
            )
            for idx, s in enumerate(all_names)
            if (idx % max(1, int(num_partitions))) == int(partition_idx)
        ]
    else:
        balanced = partition_afdb_tarballs_balanced(
            all_names,
            num_partitions=num_partitions,
            stripe_swissprot=stripe_swissprot,
        )[partition_idx]
        my_slices = [(w.url, w.slice_tag, w.member_mod_offset, w.member_mod_stride) for w in balanced]

    for src_url_or_path, slice_tag, mod_off, mod_stride in my_slices:
        _ingest_tar_archive_transactional(
            src_url_or_path,
            slice_tag=slice_tag,
            source_kind="afdb_v6",
            require_plddt=True,
            eff_min_plddt=min_plddt,
            mod_off=mod_off,
            mod_stride=mod_stride,
        )

    _flush_buffer()
    _flush_complement()

    post_hub_heartbeat(
        hub_url,
        part_label,
        {
            "role": "struct3d",
            "status": "complete",
            "active_source": "done",
            "scratch_used_gib": round(measure_directory_gib(work_dir), 3),
            **totals,
        },
        hub_token=hub_token,
    )
    return totals


# --------------------------------------------------------------------------- #
# 5. 18B–25B+ Zero-Leakage Sequence Streaming Worker & UniRef90 Hub Feeder
# --------------------------------------------------------------------------- #


FASTA_FRAGMENT_HEADER_TOKEN: str = "FL=0"  # MGnify header flag for a fragment (not full-length) ORF
FASTA_FRAGMENT_MODES: tuple[str, ...] = ("include", "exclude", "only")
# Chunk-header token carrying a record's source-defined cluster id (written by the ingestion orchestrator)
SOURCE_CLUSTER_HEADER_PREFIX: str = "SC="


def _iter_fasta_records(
    path: Path,
    *,
    member_mod_offset: int = 0,
    member_mod_stride: int = 1,
    fragments: str = "include",
    stats: dict[str, int] | None = None,
    source_cluster: bool = False,
) -> Iterator[tuple[Any, ...]]:
    """Stream `(record_id, raw_fam, sequence)` from `.fasta` or `.fasta.gz` in O(1) memory.

    `fragments` selects records by the MGnify `FL=0` header flag (`include` all, `exclude` fragments, or `only`
    fragments). `stats["n_records_read"]` counts every parsed record before striping and fragment selection.
    With `source_cluster`, every header must carry `SC=<int>` and records gain that id as a fourth element.
    """
    if fragments not in FASTA_FRAGMENT_MODES:
        raise ValueError(f"fragments must be one of {FASTA_FRAGMENT_MODES}, got {fragments!r}")
    st = stats if stats is not None else {}
    st.setdefault("n_records_read", 0)
    st.setdefault("n_fragment_records", 0)
    opener = gzip.open if path.name.endswith(".gz") else open
    stride = max(1, int(member_mod_stride))
    offset = int(member_mod_offset) % stride
    rec_idx = -1
    hdr_toks: list[str] | None = None
    chunks: list[str] = []

    def _record() -> tuple[Any, ...]:
        assert hdr_toks is not None
        rec = ((hdr_toks[0] if hdr_toks else ""), "", "".join(chunks))
        if not source_cluster:
            return rec
        sc = [t[len(SOURCE_CLUSTER_HEADER_PREFIX) :] for t in hdr_toks[1:] if t.startswith(SOURCE_CLUSTER_HEADER_PREFIX)]
        if len(sc) != 1 or not sc[0].isdigit():
            raise ValueError(f"{path}: record {rec[0]!r} lacks one {SOURCE_CLUSTER_HEADER_PREFIX}<int> header token")
        return (*rec, int(sc[0]))

    def _selected() -> bool:
        assert hdr_toks is not None
        st["n_records_read"] += 1
        is_fragment = FASTA_FRAGMENT_HEADER_TOKEN in hdr_toks[1:]
        st["n_fragment_records"] += int(is_fragment)
        if stride > 1 and (rec_idx % stride) != offset:
            return False
        return fragments == "include" or (fragments == "only") == is_fragment

    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if hdr_toks is not None:
                    rec_idx += 1
                    if _selected():
                        yield _record()
                hdr_toks = line[1:].split()
                chunks = []
            else:
                chunks.append(line.strip().upper())
        if hdr_toks is not None:
            rec_idx += 1
            if _selected():
                yield _record()


def _iter_tsv_records(path: Path) -> Iterator[tuple[str, str, str]]:
    """Stream `(record_id, raw_fam, sequence)` from `.tsv` or `.tsv.gz` (`id\\tfam\\tseq` or `id\\tseq`)."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            pts = line.rstrip("\n").split("\t")
            if len(pts) >= 3:
                yield pts[0], pts[1], pts[2]
            elif len(pts) == 2:
                yield pts[0], "", pts[1]


def _iter_parquet_records(parquet_path: Path) -> Iterator[tuple[str, str, str]]:
    """Stream `(short_id, omg_group_fam, sequence)` from an `OMG_prot50` parquet shard."""
    pf = pq.ParquetFile(parquet_path)
    schema_names = set(pf.schema.names)
    id_col = "id" if "id" in schema_names else pf.schema.names[0]
    seq_col = "sequence" if "sequence" in schema_names else pf.schema.names[-1]
    for batch in pf.iter_batches(batch_size=131072, columns=[id_col, seq_col]):
        ids_l = batch.column(0).to_pylist()
        seqs_l = batch.column(1).to_pylist()
        for raw_id, raw_seq in zip(ids_l, seqs_l):
            if not raw_seq:
                continue
            rid_s = str(raw_id or "")
            prefix = rid_s.split("|", 1)[0][:24] if "|" in rid_s else rid_s[:16]
            fam = f"OMG:{prefix}" if prefix else "OMG:UNKN"
            short_id = f"OMG50_{hashlib.blake2b(rid_s.encode('utf-8'), digest_size=8).hexdigest()}"
            yield short_id, fam, str(raw_seq).strip().upper()


MMSEQS_DBTYPE_AMINO_ACIDS: int = 0
NO_SOURCE_CLUSTER: int = 0xFFFFFFFF  # `cluster_of` sentinel for a member key no cluster lists
# A source whose records mostly fail AA20 decoding (e.g. untranslated stop codons) is a parse failure, not data
MAX_ALPHABET_REJECT_FRACTION: float = 0.5


def _iter_mmseqs_seq_flat_db(
    db_prefix: Path,
    *,
    source_tag: str,
    min_len: int = 50,
    max_len: int = 1024,
    member_mod_offset: int = 0,
    member_mod_stride: int = 1,
    cluster_of: np.ndarray | None = None,
) -> Iterator[tuple[Any, ...]]:
    """Stream `(record_id, raw_fam, sequence)` from an MMseqs2 amino-acid flat DB (e.g. ColabFoldDB `*_db_seq`).

    Requires `<db>.dbtype` = amino acids (uncompressed); walks `<db>.index` and `<db>_h.index` in lockstep (both are
    key-sorted) so header RAM stays O(1). Every index entry is read (`stats` semantics match the FASTA reader).
    With `cluster_of` (member key -> cluster key, `NO_SOURCE_CLUSTER` where unknown), records gain their cluster key as
    a fourth element; a yielded member without a cluster raises.
    """
    seq_data_p = Path(str(db_prefix))
    seq_idx_p = Path(f"{db_prefix}.index")
    dbtype_p = Path(f"{db_prefix}.dbtype")
    for req_p in (seq_data_p, seq_idx_p, dbtype_p):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing MMseqs2 flat DB component: {req_p}")
    raw_dbtype = dbtype_p.read_bytes()
    if len(raw_dbtype) != 4:
        raise ValueError(f"Corrupt MMseqs2 dbtype file {dbtype_p} ({len(raw_dbtype)} bytes)")
    dbtype = int.from_bytes(raw_dbtype, "little", signed=False)
    if (dbtype & 0xFFFF) != MMSEQS_DBTYPE_AMINO_ACIDS or (dbtype >> 16) & 1:
        raise ValueError(f"{seq_data_p} is not an uncompressed MMseqs2 amino-acid DB (dbtype=0x{dbtype:08x})")

    def _idx_rows(idx_p: Path) -> Iterator[tuple[int, int, int]]:
        with idx_p.open("r", encoding="ascii") as fh:
            for ln in fh:
                pts = ln.rstrip("\n").split("\t")
                if len(pts) < 3:
                    raise ValueError(f"Malformed MMseqs2 index row in {idx_p}: {ln[:80]!r}")
                yield int(pts[0]), int(pts[1]), int(pts[2])

    h_data_p = Path(f"{db_prefix}_h")
    h_idx_p = Path(f"{db_prefix}_h.index")
    has_headers = h_data_p.is_file() and h_idx_p.is_file() and h_data_p.stat().st_size > 0
    h_rows = _idx_rows(h_idx_p) if has_headers else iter(())
    h_cur = next(h_rows, None)

    stride = max(1, int(member_mod_stride))
    offset = int(member_mod_offset) % stride
    tag_upper = slugify_source_tag(source_tag).upper()[:12] or "MMSEQS"
    entry_ord = -1

    with seq_data_p.open("rb") as f_seq, (h_data_p.open("rb") if has_headers else open(os.devnull, "rb")) as f_h:
        for key_id, s_off, s_len in _idx_rows(seq_idx_p):
            entry_ord += 1
            while h_cur is not None and h_cur[0] < key_id:
                h_cur = next(h_rows, None)
            if stride > 1 and (entry_ord % stride) != offset:
                continue
            if s_len < int(min_len):
                continue
            f_seq.seek(s_off)
            sq = f_seq.read(s_len).rstrip(b"\x00\r\n ").decode("ascii", errors="replace").upper()
            if "\n" in sq or sq.startswith(">"):
                raise ValueError(f"Multi-line entry {key_id} in amino-acid DB {seq_data_p}; not a flat sequence DB")
            if not (int(min_len) <= len(sq) <= int(max_len)):
                continue
            rid = f"{tag_upper}_{key_id}"
            if h_cur is not None and h_cur[0] == key_id:
                f_h.seek(h_cur[1])
                hdr_h = f_h.read(h_cur[2]).rstrip(b"\x00\r\n ").decode("utf-8", errors="replace").split()
                if hdr_h:
                    rid = hdr_h[0].lstrip(">")
            if cluster_of is None:
                yield rid, f"{tag_upper}:{key_id // 64}", sq
                continue
            cid = int(cluster_of[key_id]) if key_id < cluster_of.size else NO_SOURCE_CLUSTER
            if cid == NO_SOURCE_CLUSTER:
                raise ValueError(f"Member key {key_id} of {seq_data_p} has no source cluster")
            yield rid, f"{tag_upper}:{key_id // 64}", sq, cid


def iter_a3m_ffdata_stream_records(ffdata_stream: Any, *, block_bytes: int = 16 << 20) -> Iterator[tuple[str, str, str]]:
    """Stream every member `(record_id, "", sequence)` of an HH-suite `*_a3m.ffdata` (NUL-separated A3M entries).

    Used for BFD, whose tarball ships `_a3m.ffdata`/`.ffindex` instead of a flat sequence DB. Gaps (`-`, `.`) are
    removed and lowercase insertion states are upper-cased, so each member yields the residues present in the A3M
    (match + insert states). Only the ffdata byte stream is needed, so the tar member can be read without extraction.
    """
    for entry in iter_a3m_ffdata_stream_entries(ffdata_stream, block_bytes=block_bytes):
        yield from _parse_a3m_entry(entry)


def iter_a3m_ffdata_stream_entries(ffdata_stream: Any, *, block_bytes: int = 16 << 20) -> Iterator[bytes]:
    """Stream the NUL-separated A3M entries (one MSA, i.e. one source cluster, each) of an `*_a3m.ffdata`."""
    pending = b""
    while True:
        blk = ffdata_stream.read(block_bytes)
        if not blk:
            break
        parts = (pending + blk).split(b"\x00")
        pending = parts.pop()
        yield from parts
    if pending.strip():
        yield pending


def _parse_a3m_entry(entry: bytes) -> Iterator[tuple[str, str, str]]:
    hdr = ""
    chunks: list[str] = []
    for raw_ln in entry.decode("ascii", errors="replace").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith(">"):
            if hdr and chunks:
                yield hdr, "", "".join(chunks)
            hdr = (ln[1:].split() or [""])[0]
            chunks = []
        else:
            chunks.append(ln.replace("-", "").replace(".", "").upper())
    if hdr and chunks:
        yield hdr, "", "".join(chunks)


def _iter_tar_fasta_records(
    tar_path: Path,
    *,
    source_tag: str,
    member_mod_offset: int = 0,
    member_mod_stride: int = 1,
) -> Iterator[tuple[str, str, str]]:
    """Stream FASTA `(record_id, raw_fam, sequence)` entries from `.tar`, `.tar.gz`, or `.tgz`."""
    stride = max(1, int(member_mod_stride))
    offset = int(member_mod_offset) % stride
    rec_idx = -1
    tag_upper = slugify_source_tag(source_tag).upper()[:12] or "TARSEQ"
    with tarfile.open(tar_path, mode="r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            mname = member.name.lower()
            if not mname.endswith((".fa", ".faa", ".fasta", ".fa.gz", ".faa.gz", ".fasta.gz")):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            stream_fh = gzip.open(fobj, "rt", encoding="utf-8", errors="replace") if mname.endswith(".gz") else (
                line.decode("utf-8", errors="replace") for line in fobj
            )
            hdr = ""
            chunks: list[str] = []
            for line in stream_fh:
                if line.startswith(">"):
                    if hdr:
                        rec_idx += 1
                        if stride == 1 or (rec_idx % stride) == offset:
                            yield hdr, f"{tag_upper}:{Path(member.name).stem[:20]}", "".join(chunks)
                    hdr = line[1:].strip().split()[0]
                    chunks = []
                else:
                    chunks.append(line.strip().upper())
            if hdr:
                rec_idx += 1
                if stride == 1 or (rec_idx % stride) == offset:
                    yield hdr, f"{tag_upper}:{Path(member.name).stem[:20]}", "".join(chunks)


def slugify_source_tag(raw_tag: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw_tag).strip().lower()).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid empty source_tag from {raw_tag!r}")
    return cleaned


def parse_named_seq_source_spec(spec: str) -> tuple[str, str]:
    """Parse `<SOURCE_TAG>=<PATH_OR_URL>` into `(canonical_source_tag, path_or_url)`."""
    if "=" not in str(spec):
        raise ValueError(f"--named-seq-source must have format <SOURCE_TAG>=<PATH_OR_URL>, got {spec!r}")
    raw_tag, raw_loc = str(spec).split("=", 1)
    tag = slugify_source_tag(raw_tag)
    loc = raw_loc.strip()
    if not loc:
        raise ValueError(f"--named-seq-source location cannot be empty in {spec!r}")
    return tag, loc


def run_sequence_streaming_worker(
    *,
    partition_idx: int,
    num_partitions: int,
    shield_dir: Path,
    work_dir: Path,
    hub_url: str | None = None,
    hub_token: str = "",
    proxy_url: str | None = None,
    dest_megacorpus_dir: Path | None = None,
    corpus_track: str = CORPUS_TRACK_ZERO_LEAKAGE,
    track_a_megacorpus_dir: Path | None = None,
    complement_shield_evicted_only: bool = False,
    s3_4_bundle_dir: Path | None = None,
    uniref90_fasta: Path | None = None,
    uniref90_spool_dir: Path | None = None,
    pull_hub_u90_spool: bool = False,
    omg_parquet_paths: Sequence[Path] | None = None,
    enable_omg_remote_download: bool = False,
    omg_url_template: str = OMG_PROT50_HF_OFFICIAL_TEMPLATE,
    omg_shard_indices: Sequence[int] | None = None,
    named_seq_sources: Sequence[str] | None = None,
    split_fasta_fragments: bool = False,
    source_records: str | None = None,
    source_cluster_kind: str | None = None,
    diamond_batch_sequences: int = 350000,
    first_shard_target_tokens: int = 80_000_000,
    shard_target_tokens: int = 400_000_000,
    min_len: int = 50,
    max_len: int = 1024,
    min_entropy_bits: float = 2.85,
    max_archive_retries: int = 3,
    threads: int = 16,
    min_free_gib: float = 80.0,
    max_scratch_gib: float = 120.0,
    forbid_root_overlay: bool = True,
    spool_poll_sec: float = 5.0,
    spool_idle_timeout_sec: float = 7200.0,
    worker_tag: str = "",
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Stream `UniRef90` + `OMG_prot50` sequences into `seq_shards` (`zero_leakage`) or `seq_open_complement_shards`."""
    if corpus_track not in VALID_CORPUS_TRACKS:
        raise ValueError(f"Unsupported corpus_track={corpus_track!r}; expected {VALID_CORPUS_TRACKS}")
    is_complement = corpus_track == CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT

    enforce_cpu_only_worker_limits(max_threads=threads, nice_level=15)
    assert_safe_storage_mount(work_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)
    assert_safe_storage_mount(shield_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)
    if dest_megacorpus_dir is not None:
        assert_safe_storage_mount(dest_megacorpus_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)

    work_dir = work_dir.resolve()
    wtag_suffix = f"_{slugify_source_tag(worker_tag)}" if str(worker_tag).strip() else ""
    part_label = (
        f"seq_open_comp{wtag_suffix}_part{partition_idx:02d}"
        if is_complement
        else f"seq{wtag_suffix}_part{partition_idx:02d}"
    )
    named_source_tags = {parse_named_seq_source_spec(s)[0] for s in (named_seq_sources or ())}
    target_shard_kind = SEQ_COMPLEMENT_DIRNAME if is_complement else SEQ_BASE_DIRNAME
    p_work = work_dir / part_label
    ckpt_dir = p_work / "completed_sources"
    p_work.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    diamond_bin = shield_dir / "bin/diamond"
    strict30_dmnd = shield_dir / "strict_30.dmnd"
    homolog50_dmnd = shield_dir / "homolog_50.dmnd"
    full_layer1 = Layer1ShieldIndex.load_from_dir(shield_dir)

    if is_complement:
        layer1 = _build_exact_only_layer1_shield(full_layer1)
        shield_fps = _collect_l1_exact_holdout_fingerprint(shield_dir)
        if complement_shield_evicted_only:
            collect_decontamination_shield_fingerprints(shield_dir, require_layer3=False)
            track_a_existing_h64: SortedU64Set = SortedU64Set()
        else:
            track_a_existing_h64 = _load_existing_track_a_seq_hashes(
                local_megacorpus_dir=(track_a_megacorpus_dir or dest_megacorpus_dir),
                hub_url=hub_url,
                hub_token=hub_token,
            )
    else:
        layer1 = full_layer1
        shield_fps = collect_decontamination_shield_fingerprints(shield_dir, require_layer3=False)
        track_a_existing_h64 = SortedU64Set()

    seen_h64: set[int] = set()
    shard_counter = 0

    totals: dict[str, int] = {
        "n_records_scanned": 0,
        "n_terminal_stop_stripped": 0,
        "n_internal_stop_rejected": 0,
        "n_fragment_records_excluded": 0,
        "n_len_or_aa20_filtered": 0,
        "n_low_entropy_filtered": 0,
        "n_duplicate_filtered": 0,
        "n_layer1_evicted": 0,
        "n_layer2_evicted": 0,
        "n_sequences_emitted": 0,
        "n_tokens_emitted": 0,
        "n_shards_emitted": 0,
    }
    if is_complement:
        totals["n_track_a_existing_skipped"] = 0
    shard_l1_exact = 0
    shard_l1_ann = 0
    shard_l2_diamond = 0

    # Pre-DIAMOND candidate staging buffer & post-DIAMOND verified memmap shard accumulator. Both hold records of
    # exactly one source tag (`active_source["tag"]`); switching sources force-emits the previous source's shard.
    # `sc` is the record's source cluster id, or None when the source carries none (see `source_cluster_kind`)
    cand_buf: list[tuple[str, np.ndarray, int, int, int | None]] = []  # (seq_str, tokens_u8, fam_u32, h64, sc)
    clean_accum: list[tuple[np.ndarray, int, int, int | None]] = []    # (tokens_u8, fam_u32, h64, sc)
    clean_accum_tokens = 0
    active_source: dict[str, str] = {}

    def _emit_ready_shard() -> None:
        nonlocal shard_counter, clean_accum_tokens, shard_l1_exact, shard_l1_ann, shard_l2_diamond
        if not clean_accum:
            return
        source_tag = active_source["tag"]
        assert_scratch_budget(work_dir, max_used_gib=max_scratch_gib)
        if source_tag in named_source_tags and not wtag_suffix:
            shard_id = f"{part_label}_{source_tag}_shard{shard_counter:04d}"
        else:
            shard_id = f"{part_label}_shard{shard_counter:04d}"
        shard_counter += 1
        local_shard = p_work / shard_id
        shard_screened = shard_l1_exact + shard_l1_ann + shard_l2_diamond + len(clean_accum)
        shard_evicted = {
            "l1_exact": shard_l1_exact,
            "l1_annotation": shard_l1_ann,
            "l2_diamond": shard_l2_diamond,
            "l3_foldseek": 0,
            "kept_count": len(clean_accum),
        }
        shard_l1_exact = 0
        shard_l1_ann = 0
        shard_l2_diamond = 0
        manifest = write_sequence_megacorpus_shard(
            local_shard,
            clean_accum,
            shard_id=shard_id,
            source_tag=source_tag,
            decontamination_shields=shield_fps,
            screened_count=shard_screened,
            evicted_counts=shard_evicted,
            source_records=source_records,
            source_cluster_kind=source_cluster_kind,
            min_free_gib=min_free_gib,
            forbid_root_overlay=forbid_root_overlay,
        )
        if is_complement:
            manifest["corpus_track"] = CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT
            assert_no_forbidden_infra_strings(manifest, label="seq_open_complement_shard_manifest")
            write_json_with_sha256(local_shard / "shard_manifest.json", manifest)
        publish_shard_to_hub_or_dir(
            local_shard,
            kind=target_shard_kind,
            shard_id=shard_id,
            hub_url=hub_url,
            hub_token=hub_token,
            dest_megacorpus_dir=dest_megacorpus_dir,
            delete_local_after_publish=True,
            min_free_gib=min_free_gib,
            forbid_root_overlay=forbid_root_overlay,
        )
        totals["n_sequences_emitted"] += int(manifest["n_sequences"])
        totals["n_tokens_emitted"] += int(manifest["total_tokens"])
        totals["n_shards_emitted"] += 1
        clean_accum.clear()
        clean_accum_tokens = 0
        _log(
            f"[{part_label}] Published {shard_id} ({source_tag}): seqs={manifest['n_sequences']:,}, "
            f"tokens={manifest['total_tokens']:,}, cum_tokens={totals['n_tokens_emitted']:,}",
            log_path,
        )
        post_hub_heartbeat(
            hub_url,
            part_label,
            {
                "role": "sequence_open_complement" if is_complement else "sequence",
                "corpus_track": corpus_track,
                "status": "streaming",
                "active_source": source_tag,
                "scratch_used_gib": round(measure_directory_gib(work_dir), 3),
                **totals,
            },
            hub_token=hub_token,
        )

    def _flush_diamond_batch(*, force_emit_shard: bool = False) -> None:
        nonlocal clean_accum_tokens, shard_l2_diamond
        if cand_buf:
            q_pairs = [(f"q{i}", item[0]) for i, item in enumerate(cand_buf)]
            l2 = screen_batch_layer2_diamond(
                diamond_bin,
                q_pairs,
                strict30_dmnd,
                homolog50_dmnd,
                p_work,
                threads=threads,
                tag_prefix=f"{part_label}_b{totals['n_shards_emitted']:04d}",
            )
            ev = l2["evicted_all"]
            if not is_complement:
                totals["n_layer2_evicted"] += len(ev)
                shard_l2_diamond += len(ev)
                for i, (_sq_s, toks_u8, fam_u32, h64, sc) in enumerate(cand_buf):
                    if f"q{i}" in ev:
                        continue
                    clean_accum.append((toks_u8, fam_u32, h64, sc))
                    clean_accum_tokens += int(toks_u8.size)
            else:
                # In complement_shield_evicted_only mode, admit ONLY candidates evicted by L2 DIAMOND!
                for i, (_sq_s, toks_u8, fam_u32, h64, sc) in enumerate(cand_buf):
                    if f"q{i}" in ev:
                        clean_accum.append((toks_u8, fam_u32, h64, sc))
                        clean_accum_tokens += int(toks_u8.size)
            cand_buf.clear()

        target_tok = int(first_shard_target_tokens) if totals["n_shards_emitted"] == 0 else int(shard_target_tokens)
        if clean_accum and (force_emit_shard or clean_accum_tokens >= target_tok):
            _emit_ready_shard()

    def _ingest_stream(
        records_iter: Iterable[tuple[Any, ...]],
        source_tag: str,
        *,
        admit_all_l1_clean: bool = False,
    ) -> int:
        """Screen one source's records into the single-source buffers; return the number of records read.

        Records are `(record_id, raw_fam, sequence)`, optionally followed by a source cluster id.

        Raises when more than `MAX_ALPHABET_REJECT_FRACTION` of the length-eligible records fail AA20 decoding
        (a parse/alphabet failure such as untranslated stop codons must never pass silently).
        """
        nonlocal shard_l1_exact, shard_l1_ann, clean_accum_tokens
        if active_source.get("tag") not in (None, source_tag):
            _flush_diamond_batch(force_emit_shard=True)
        active_source["tag"] = source_tag
        n_read = 0
        n_alphabet_rejected = 0
        for rid, raw_fam, sq, *sc_opt in records_iter:
            sc = sc_opt[0] if sc_opt else None
            n_read += 1
            totals["n_records_scanned"] += 1
            if sq.endswith("*"):
                sq = sq[:-1]
                totals["n_terminal_stop_stripped"] += 1
            if "*" in sq:
                totals["n_internal_stop_rejected"] += 1
                n_alphabet_rejected += 1
                continue
            slen = len(sq)
            if slen < int(min_len) or slen > int(max_len):
                totals["n_len_or_aa20_filtered"] += 1
                continue
            toks = encode_aa20_bytes(sq)
            if toks is None:
                totals["n_len_or_aa20_filtered"] += 1
                n_alphabet_rejected += 1
                continue
            if shannon_entropy_bits_tokens(toks) < float(min_entropy_bits):
                totals["n_low_entropy_filtered"] += 1
                continue
            b32 = seq_sha256_bytes32(sq)
            if b32 in layer1.holdout_sha256_b32:
                totals["n_layer1_evicted"] += 1
                shard_l1_exact += 1
                continue
            h64 = int.from_bytes(b32[:8], "little", signed=False)
            if is_complement and h64 in track_a_existing_h64:
                totals["n_track_a_existing_skipped"] += 1
                continue
            if h64 in seen_h64:
                totals["n_duplicate_filtered"] += 1
                continue
            if not is_complement:
                ok_l1, eff_fam = layer1.resolve_and_check(rid, raw_fam, b32)
                if not ok_l1:
                    totals["n_layer1_evicted"] += 1
                    shard_l1_ann += 1
                    continue
                seen_h64.add(h64)
                cand_buf.append((sq, toks, family_str_to_uint32(eff_fam), h64, sc))
                if len(cand_buf) >= int(diamond_batch_sequences):
                    _flush_diamond_batch()
            else:
                _, eff_fam = layer1.resolve_and_check(rid, raw_fam, b32)
                fam_u32 = family_str_to_uint32(eff_fam)
                seen_h64.add(h64)
                if complement_shield_evicted_only and not admit_all_l1_clean:
                    ok_full_l1, _ = full_layer1.resolve_and_check(rid, raw_fam, b32)
                    if ok_full_l1:
                        cand_buf.append((sq, toks, fam_u32, h64, sc))
                        if len(cand_buf) >= int(diamond_batch_sequences):
                            _flush_diamond_batch()
                        continue
                clean_accum.append((toks, fam_u32, h64, sc))
                clean_accum_tokens += int(toks.size)
                target_tok = (
                    int(first_shard_target_tokens) if totals["n_shards_emitted"] == 0 else int(shard_target_tokens)
                )
                if clean_accum_tokens >= target_tok:
                    _emit_ready_shard()
        if n_read > 0 and n_alphabet_rejected > MAX_ALPHABET_REJECT_FRACTION * n_read:
            raise RuntimeError(
                f"[{part_label}] Source {source_tag!r}: {n_alphabet_rejected:,}/{n_read:,} records fail AA20 decoding "
                f"or contain internal stops (> {MAX_ALPHABET_REJECT_FRACTION:.0%}); refusing silent loss"
            )
        return n_read

    def _require_records(n_read: int, source_tag: str, src_path: Path | None) -> None:
        if n_read == 0 and (src_path is None or src_path.stat().st_size > 0):
            raise RuntimeError(f"[{part_label}] Reader yielded 0 records from non-empty source {source_tag!r}")

    # 4a. Optional clean seed stream from `s3_4_expanded_bundle` (striped across all partitions so
    # every box immediately exercises Layer-1 + Layer-2 DIAMOND and emits initial verified seq_shards!)
    if s3_4_bundle_dir is not None:
        s34_npz = s3_4_bundle_dir / "splits/train_s3_4_expanded_balanced_full.npz"
        done_s34 = ckpt_dir / "s3_4_seed.done"
        if s34_npz.is_file() and not done_s34.is_file():
            from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import (
                decode_packed_store_fast,
            )

            _log(f"[{part_label}] Streaming striped s3_4 seed split...", log_path)
            st_s34, meta_s34 = load_packed_split_npz(s34_npz)
            seqs_s34 = decode_packed_store_fast(st_s34)
            ids_s34 = meta_s34["ids"]
            fams_s34 = meta_s34["cath_h"]
            n_s34 = _ingest_stream(
                (
                    (str(ids_s34[i]), str(fams_s34[i]), seqs_s34[i])
                    for i in range(int(partition_idx), len(seqs_s34), max(1, int(num_partitions)))
                ),
                "s3_4_expanded_seed",
            )
            _require_records(n_s34, "s3_4_expanded_seed", s34_npz)
            del st_s34, seqs_s34
            _flush_diamond_batch(force_emit_shard=(totals["n_shards_emitted"] == 0))
            done_s34.write_text(_now_utc() + "\n", encoding="utf-8")

    # 4b. Stream local or direct UniRef90 FASTA file if provided
    if uniref90_fasta is not None and uniref90_fasta.is_file():
        done_u90 = ckpt_dir / "uniref90_direct.done"
        if not done_u90.is_file():
            _log(f"[{part_label}] Streaming UniRef90 FASTA {uniref90_fasta.name}...", log_path)
            n_u90 = _ingest_stream(
                _iter_fasta_records(
                    uniref90_fasta,
                    member_mod_offset=partition_idx,
                    member_mod_stride=num_partitions,
                ),
                "uniref90",
            )
            _require_records(n_u90, "uniref90", uniref90_fasta)
            _flush_diamond_batch()
            done_u90.write_text(_now_utc() + "\n", encoding="utf-8")

    def _ingest_fasta_source(fa_path: Path, src_tag: str, *, mod_offset: int, mod_stride: int) -> int:
        """Ingest a FASTA source; with `split_fasta_fragments`, `FL=0` fragments never enter Track A and enter
        Track B only under the distinct `<src_tag>_fragment` tag (admitted whenever Layer-1-exact clean)."""
        fa_stats: dict[str, int] = {}
        _ingest_stream(
            _iter_fasta_records(
                fa_path,
                member_mod_offset=mod_offset,
                member_mod_stride=mod_stride,
                fragments="exclude" if split_fasta_fragments else "include",
                stats=fa_stats,
                source_cluster=source_cluster_kind is not None,
            ),
            src_tag,
        )
        if split_fasta_fragments:
            if is_complement:
                _ingest_stream(
                    _iter_fasta_records(
                        fa_path,
                        member_mod_offset=mod_offset,
                        member_mod_stride=mod_stride,
                        fragments="only",
                        source_cluster=source_cluster_kind is not None,
                    ),
                    f"{src_tag}_fragment",
                    admit_all_l1_clean=True,
                )
            else:
                totals["n_fragment_records_excluded"] += int(fa_stats["n_fragment_records"])
        return int(fa_stats["n_records_read"])

    # 4b2. Stream modular named sequence sources (`<SOURCE_TAG>=<PATH_OR_URL>`, striped across all partitions
    # for local files/MMseqs2 flat DBs, or downloaded per URL into `/dev/shm` scratch with fail-fast retry!)
    for src_ord, raw_named_spec in enumerate(named_seq_sources or ()):
        src_tag, src_loc = parse_named_seq_source_spec(raw_named_spec)
        loc_hash = hashlib.blake2b(f"{src_tag}={src_loc}".encode("utf-8"), digest_size=6).hexdigest()
        done_ns = ckpt_dir / f"named_seq_{src_tag}_{loc_hash}.done"
        if done_ns.is_file():
            continue
        is_remote_url = src_loc.startswith(("http://", "https://", "ftp://"))
        if is_remote_url:
            if (src_ord % max(1, int(num_partitions))) != int(partition_idx):
                continue
            assert_scratch_budget(work_dir, max_used_gib=max_scratch_gib)
            url_base = os.path.basename(urllib.parse.urlparse(src_loc).path) or f"{src_tag}.fa.gz"
            dl_ns = p_work / f".dl_{src_tag}_{loc_hash}_{url_base}"
            try:
                _log(f"[{part_label}] Downloading named sequence source {src_tag} from {src_loc}...", log_path)
                download_url_parallel_ranges(
                    src_loc,
                    dl_ns,
                    proxy_url=proxy_url,
                    num_connections=16,
                    max_retries=max(3, int(max_archive_retries) * 2),
                )
                low_dl = dl_ns.name.lower()
                if low_dl.endswith((".tar", ".tar.gz", ".tgz")):
                    n_ns = _ingest_stream(_iter_tar_fasta_records(dl_ns, source_tag=src_tag), src_tag)
                elif low_dl.endswith(".parquet"):
                    n_ns = _ingest_stream(_iter_parquet_records(dl_ns), src_tag)
                elif low_dl.endswith((".tsv", ".tsv.gz")):
                    n_ns = _ingest_stream(_iter_tsv_records(dl_ns), src_tag)
                else:
                    n_ns = _ingest_fasta_source(dl_ns, src_tag, mod_offset=0, mod_stride=1)
                _require_records(n_ns, src_tag, dl_ns)
                _flush_diamond_batch(force_emit_shard=True)
                done_ns.write_text(_now_utc() + "\n", encoding="utf-8")
            finally:
                dl_ns.unlink(missing_ok=True)
        else:
            src_p = Path(src_loc)
            mmseqs_idx = Path(f"{src_p}.index")
            if src_p.is_file() and mmseqs_idx.is_file():
                _log(f"[{part_label}] Streaming striped MMseqs2 flat DB {src_tag} ({src_p.name})...", log_path)
                n_ns = _ingest_stream(
                    _iter_mmseqs_seq_flat_db(
                        src_p,
                        source_tag=src_tag,
                        min_len=min_len,
                        max_len=max_len,
                        member_mod_offset=partition_idx,
                        member_mod_stride=num_partitions,
                    ),
                    src_tag,
                )
            elif src_p.is_file():
                low_p = src_p.name.lower()
                _log(f"[{part_label}] Streaming striped local sequence source {src_tag} ({src_p.name})...", log_path)
                if low_p.endswith((".tar", ".tar.gz", ".tgz")):
                    n_ns = _ingest_stream(
                        _iter_tar_fasta_records(
                            src_p,
                            source_tag=src_tag,
                            member_mod_offset=partition_idx,
                            member_mod_stride=num_partitions,
                        ),
                        src_tag,
                    )
                elif low_p.endswith(".parquet"):
                    if (src_ord % max(1, int(num_partitions))) != int(partition_idx):
                        continue
                    n_ns = _ingest_stream(_iter_parquet_records(src_p), src_tag)
                elif low_p.endswith((".tsv", ".tsv.gz")):
                    n_ns = _ingest_stream(
                        (
                            rec
                            for idx_r, rec in enumerate(_iter_tsv_records(src_p))
                            if (idx_r % max(1, int(num_partitions))) == int(partition_idx)
                        ),
                        src_tag,
                    )
                else:
                    n_ns = _ingest_fasta_source(
                        src_p, src_tag, mod_offset=partition_idx, mod_stride=num_partitions
                    )
            else:
                raise FileNotFoundError(f"Named sequence source {src_tag!r} path does not exist: {src_p}")
            _require_records(n_ns, src_tag, src_p)
            _flush_diamond_batch(force_emit_shard=True)
            done_ns.write_text(_now_utc() + "\n", encoding="utf-8")

    # 4c. Stream local or remote `OMG_prot50` parquet shards (1 parquet in `/dev/shm` at a time!)
    local_parquets = list(omg_parquet_paths or ())
    for pq_idx, pq_p in enumerate(local_parquets):
        if (pq_idx % max(1, int(num_partitions))) != int(partition_idx):
            continue
        if not pq_p.is_file():
            continue
        done_pq = ckpt_dir / f"local_omg_{pq_p.name}.done"
        if done_pq.is_file():
            continue
        _log(f"[{part_label}] Streaming local OMG_prot50 shard {pq_p.name}...", log_path)
        n_pq = _ingest_stream(_iter_parquet_records(pq_p), f"omg_prot50_{pq_p.stem}")
        _require_records(n_pq, f"omg_prot50_{pq_p.stem}", pq_p)
        _flush_diamond_batch(force_emit_shard=True)
        done_pq.write_text(_now_utc() + "\n", encoding="utf-8")

    def _drain_available_spool_chunks() -> bool:
        """Process any complete `chunk_*` files in local `uniref90_spool_dir` and/or LAN Hub `u90_spool`."""
        local_done = True
        if uniref90_spool_dir is not None and uniref90_spool_dir.is_dir():
            processed_local = False
            for chunk_p in sorted(uniref90_spool_dir.iterdir()):
                cname = chunk_p.name
                if cname.startswith(".") or cname.endswith(".tmp") or cname == "_EOF.done":
                    continue
                if not chunk_p.is_file():
                    continue
                processed_local = True
                _log(f"[{part_label}] Processing local UniRef90 spool chunk {cname}...", log_path)
                if cname.endswith((".tsv", ".tsv.gz")):
                    n_sp = _ingest_stream(_iter_tsv_records(chunk_p), "uniref90_stream")
                else:
                    n_sp = _ingest_stream(_iter_fasta_records(chunk_p), "uniref90_stream")
                _require_records(n_sp, "uniref90_stream", chunk_p)
                chunk_p.unlink(missing_ok=True)
                _flush_diamond_batch()
            eof_present = (uniref90_spool_dir / "_EOF.done").is_file()
            remaining = [
                p
                for p in uniref90_spool_dir.iterdir()
                if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp") and p.name != "_EOF.done"
            ]
            local_done = bool(eof_present and not remaining and not processed_local)

        hub_done = True
        if pull_hub_u90_spool and hub_url:
            headers_h: dict[str, str] = {}
            if hub_token:
                headers_h["X-Megacorpus-Token"] = hub_token
            try:
                list_req = urllib.request.Request(
                    f"{hub_url.rstrip('/')}/u90_list/{partition_idx}",
                    headers=headers_h,
                )
                with urllib.request.urlopen(list_req, timeout=20) as resp:
                    list_doc = json.loads(resp.read().decode("utf-8"))
                hub_chunks = [str(c) for c in list_doc.get("chunks", [])]
                hub_eof = bool(list_doc.get("eof", False))
            except Exception as exc:
                _log(f"[{part_label}] Hub u90_list poll transient error: {exc}", log_path)
                hub_chunks = []
                hub_eof = False

            processed_hub = False
            for cname in hub_chunks:
                done_hc = ckpt_dir / f"hub_u90_{cname}.done"
                if done_hc.is_file():
                    ack_req = urllib.request.Request(
                        f"{hub_url.rstrip('/')}/u90_ack/{partition_idx}/{cname}",
                        data=b"{}",
                        headers={**headers_h, "Content-Type": "application/json"},
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(ack_req, timeout=15) as r_ack:
                            r_ack.read()
                    except Exception:
                        pass
                    continue

                assert_scratch_budget(work_dir, max_used_gib=max_scratch_gib)
                local_c = p_work / f".hub_u90_{cname}"
                try:
                    file_u = f"{hub_url.rstrip('/')}/file/u90_spool/part{partition_idx:02d}/{cname}"
                    download_url_parallel_ranges(
                        file_u,
                        local_c,
                        proxy_url=None,
                        hub_token=hub_token,
                        num_connections=4,
                        max_retries=6,
                    )
                    processed_hub = True
                    _log(f"[{part_label}] Processing Hub UniRef90 spool chunk {cname}...", log_path)
                    if cname.endswith((".tsv", ".tsv.gz")):
                        n_hc = _ingest_stream(_iter_tsv_records(local_c), "uniref90_stream")
                    else:
                        n_hc = _ingest_stream(_iter_fasta_records(local_c), "uniref90_stream")
                    _require_records(n_hc, "uniref90_stream", local_c)
                    _flush_diamond_batch()
                    done_hc.write_text(_now_utc() + "\n", encoding="utf-8")
                    ack_req = urllib.request.Request(
                        f"{hub_url.rstrip('/')}/u90_ack/{partition_idx}/{cname}",
                        data=b"{}",
                        headers={**headers_h, "Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(ack_req, timeout=15) as r_ack:
                        r_ack.read()
                finally:
                    local_c.unlink(missing_ok=True)
            hub_done = bool(hub_eof and not hub_chunks and not processed_hub)

        return bool(local_done and hub_done)

    if enable_omg_remote_download:
        if omg_shard_indices is not None:
            my_omg_indices = [int(i) for i in omg_shard_indices]
        else:
            my_omg_indices = [
                i for i in range(OMG_PROT50_NUM_SHARDS) if (i % max(1, int(num_partitions))) == int(partition_idx)
            ]
        for s_idx in my_omg_indices:
            if uniref90_spool_dir is not None or pull_hub_u90_spool:
                _drain_available_spool_chunks()
            done_omg = ckpt_dir / f"omg_remote_{s_idx:05d}.done"
            if done_omg.is_file():
                continue
            assert_scratch_budget(work_dir, max_used_gib=max_scratch_gib)
            url = str(omg_url_template).format(shard_idx=s_idx)
            dl_path = p_work / f"train-{s_idx:05d}-of-00032.parquet"
            max_tries = max(1, int(max_archive_retries))
            last_omg_err: Exception | None = None
            for attempt in range(max_tries):
                _log(
                    f"[{part_label}] Downloading OMG_prot50 shard {s_idx:02d}/32 via 16-range HTTP "
                    f"(attempt {attempt + 1}/{max_tries})...",
                    log_path,
                )
                post_hub_heartbeat(
                    hub_url,
                    part_label,
                    {
                        "role": "sequence",
                        "status": "downloading_omg_parquet",
                        "active_source": f"omg_prot50_{s_idx:05d}",
                        "scratch_used_gib": round(measure_directory_gib(work_dir), 3),
                        **totals,
                    },
                    hub_token=hub_token,
                )
                try:
                    download_url_parallel_ranges(
                        url,
                        dl_path,
                        proxy_url=proxy_url,
                        num_connections=16,
                        max_retries=8,
                    )
                    # Verify Parquet footer & row count before streaming into buffers
                    pf_check = pq.ParquetFile(dl_path)
                    if pf_check.metadata.num_rows <= 0:
                        raise RuntimeError(f"Empty OMG_prot50 parquet shard {dl_path.name}")
                    del pf_check
                    n_omg = _ingest_stream(_iter_parquet_records(dl_path), f"omg_prot50_{s_idx:05d}")
                    _require_records(n_omg, f"omg_prot50_{s_idx:05d}", dl_path)
                    _flush_diamond_batch(force_emit_shard=True)
                    done_omg.write_text(_now_utc() + "\n", encoding="utf-8")
                    last_omg_err = None
                    break
                except Exception as exc:
                    last_omg_err = exc
                    _log(
                        f"[{part_label}] OMG_prot50 shard {s_idx:05d} error (attempt {attempt + 1}/{max_tries}): {exc}",
                        log_path,
                    )
                    if attempt + 1 < max_tries:
                        time.sleep(min(20.0, 2.0 * (attempt + 1)))
                finally:
                    dl_path.unlink(missing_ok=True)
            if last_omg_err is not None:
                raise RuntimeError(
                    f"[{part_label}] Fail-fast abort on OMG_prot50 shard {s_idx:05d} after {max_tries} attempts: {last_omg_err}"
                ) from last_omg_err

    # 4d. Drain UniRef90 spool directory (local and/or LAN Hub) until `_EOF.done` sentinel arrives
    if uniref90_spool_dir is not None or pull_hub_u90_spool:
        if uniref90_spool_dir is not None:
            uniref90_spool_dir.mkdir(parents=True, exist_ok=True)
        last_activity = time.monotonic()
        while True:
            before_scanned = totals["n_records_scanned"]
            finished = _drain_available_spool_chunks()
            if totals["n_records_scanned"] > before_scanned:
                last_activity = time.monotonic()
            if finished:
                break
            if (time.monotonic() - last_activity) > float(spool_idle_timeout_sec):
                _log(f"[{part_label}] UniRef90 spool idle timeout reached; finalizing.", log_path)
                break
            time.sleep(max(0.2, float(spool_poll_sec)))

    _flush_diamond_batch(force_emit_shard=True)
    post_hub_heartbeat(
        hub_url,
        part_label,
        {
            "role": "sequence",
            "status": "complete",
            "active_source": "done",
            "scratch_used_gib": round(measure_directory_gib(work_dir), 3),
            **totals,
        },
        hub_token=hub_token,
    )
    return totals


def run_uniref90_hub_feeder(
    *,
    megacorpus_root: Path,
    uniref90_url: str = UNIREF90_UNIPROT_HTTPS_URL,
    proxy_url: str | None = None,
    num_partitions: int = 8,
    num_connections: int = 16,
    range_block_bytes: int = 4 << 20,
    records_per_chunk: int = 150000,
    max_pending_chunks_per_part: int = 8,
    min_len: int = 50,
    max_len: int = 1024,
    min_free_gib: float = 80.0,
    forbid_root_overlay: bool = True,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Stream `uniref90.fasta.gz` via 16-connection sliding-window Range into `u90_spool/part00..part07/`."""
    assert_safe_storage_mount(megacorpus_root, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)
    spool_root = megacorpus_root.resolve() / "u90_spool"
    part_dirs = [spool_root / f"part{p:02d}" for p in range(int(num_partitions))]
    for pd in part_dirs:
        pd.mkdir(parents=True, exist_ok=True)
        (pd / "_EOF.done").unlink(missing_ok=True)

    eff_proxy = _effective_proxy_for_url(uniref90_url, proxy_url)
    use_socks_curl = _is_socks_proxy(eff_proxy)
    opener = _build_url_opener(eff_proxy)
    base_headers = {"User-Agent": _HTTP_USER_AGENT}
    final_url, total_bytes, supports_ranges = _probe_remote_size_and_range(
        uniref90_url,
        opener=opener,
        base_headers=base_headers,
        proxy_url=eff_proxy,
        max_retries=8,
    )
    if total_bytes is None or total_bytes <= 0 or not supports_ranges:
        raise RuntimeError(
            f"UniRef90 feeder requires positive size & HTTP 206 Range support, got size={total_bytes}, 206={supports_ranges}"
        )

    _log(
        f"[u90-feeder] Streaming {uniref90_url} ({total_bytes / float(1 << 30):.2f} GiB) "
        f"across {num_partitions} partitions via {num_connections} Range workers...",
        log_path,
    )

    step = max(262144, int(range_block_bytes))
    spans = [(s, min(total_bytes - 1, s + step - 1)) for s in range(0, total_bytes, step)]
    n_workers = max(1, min(16, int(num_connections)))

    def _fetch_compressed_block(span: tuple[int, int]) -> bytes:
        s0, s1 = span
        exp_len = s1 - s0 + 1
        last_err: Exception | None = None
        for attempt in range(8):
            target_u = final_url if attempt == 0 else uniref90_url
            try:
                if use_socks_curl:
                    return _curl_fetch_range_bytes(
                        target_u,
                        s0,
                        s1,
                        proxy_url=eff_proxy,
                        base_headers=base_headers,
                        timeout_sec=60.0,
                    )
                req = urllib.request.Request(
                    target_u,
                    headers={**base_headers, "Range": f"bytes={s0}-{s1}"},
                )
                resp = opener.open(req, timeout=60)
                try:
                    st_code = int(getattr(resp, "status", 200))
                    data = resp.read()
                finally:
                    resp.close()
                if st_code != 206 or len(data) != exp_len:
                    raise RuntimeError(f"Range {s0}-{s1}: status={st_code}, len={len(data)}/{exp_len}")
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(min(15.0, 1.2 * (attempt + 1)))
        raise RuntimeError(f"UniRef90 block {s0}-{s1} failed after 8 attempts: {last_err}")

    chunk_counter = 0
    total_clusters_seen = 0
    total_clusters_emitted = 0
    bytes_downloaded = 0
    cur_rows: list[str] = []

    def _flush_chunk_round_robin() -> None:
        nonlocal chunk_counter, total_clusters_emitted
        if not cur_rows:
            return
        target_part = chunk_counter % int(num_partitions)
        p_dir = part_dirs[target_part]
        while True:
            pending = [
                p
                for p in p_dir.iterdir()
                if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp") and p.name != "_EOF.done"
            ]
            if len(pending) < int(max_pending_chunks_per_part):
                break
            time.sleep(2.0)

        assert_safe_storage_mount(megacorpus_root, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)
        cname = f"chunk_{chunk_counter:06d}.tsv.gz"
        tmp_c = p_dir / f".{cname}.tmp"
        with gzip.open(tmp_c, "wt", encoding="utf-8", compresslevel=3) as gz_out:
            gz_out.writelines(cur_rows)
        os.replace(tmp_c, p_dir / cname)
        total_clusters_emitted += len(cur_rows)
        if chunk_counter % 8 == 0:
            _log(
                f"[u90-feeder] Emitted {cname} -> part{target_part:02d} | "
                f"dl={bytes_downloaded / float(1 << 30):.2f}/{total_bytes / float(1 << 30):.2f} GiB | "
                f"clusters_kept={total_clusters_emitted:,}/{total_clusters_seen:,}",
                log_path,
            )
        chunk_counter += 1
        cur_rows.clear()

    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    carry_line = ""
    cur_hdr = ""
    seq_parts: list[str] = []

    def _consume_text_lines(text_block: str, *, is_final: bool = False) -> None:
        nonlocal carry_line, cur_hdr, total_clusters_seen
        combined = carry_line + text_block
        lines = combined.split("\n")
        if not is_final:
            carry_line = lines.pop()
        else:
            carry_line = ""

        for raw_ln in lines:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if cur_hdr:
                    total_clusters_seen += 1
                    sq = "".join(seq_parts)
                    if int(min_len) <= len(sq) <= int(max_len) and encode_aa20_bytes(sq) is not None:
                        cur_rows.append(f"{cur_hdr}\t\t{sq}\n")
                        if len(cur_rows) >= int(records_per_chunk):
                            _flush_chunk_round_robin()
                cur_hdr = ln[1:].split()[0]
                seq_parts.clear()
            else:
                seq_parts.append(ln.upper())

        if is_final and cur_hdr:
            total_clusters_seen += 1
            sq = "".join(seq_parts)
            if int(min_len) <= len(sq) <= int(max_len) and encode_aa20_bytes(sq) is not None:
                cur_rows.append(f"{cur_hdr}\t\t{sq}\n")
            cur_hdr = ""
            seq_parts.clear()

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        in_flight: dict[int, concurrent.futures.Future[bytes]] = {}
        next_submit = 0
        window = n_workers * 2
        while next_submit < min(len(spans), window):
            in_flight[next_submit] = ex.submit(_fetch_compressed_block, spans[next_submit])
            next_submit += 1

        for idx_b in range(len(spans)):
            fut = in_flight.pop(idx_b)
            comp_bytes = fut.result()
            bytes_downloaded += len(comp_bytes)
            if next_submit < len(spans):
                in_flight[next_submit] = ex.submit(_fetch_compressed_block, spans[next_submit])
                next_submit += 1

            raw_txt = decomp.decompress(comp_bytes).decode("ascii", errors="ignore")
            while decomp.eof and decomp.unused_data:
                tail_unused = decomp.unused_data
                decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                raw_txt += decomp.decompress(tail_unused).decode("ascii", errors="ignore")
            _consume_text_lines(raw_txt, is_final=False)

    rem_bytes = decomp.flush()
    if not decomp.eof:
        raise RuntimeError(
            "Truncated UniRef90 gzip stream: missing gzip CRC32/ISIZE trailer (decomp.eof is False)"
        )
    _consume_text_lines(rem_bytes.decode("ascii", errors="ignore"), is_final=True)
    if bytes_downloaded != total_bytes:
        raise RuntimeError(f"UniRef90 byte total mismatch: {bytes_downloaded} != {total_bytes}")
    _flush_chunk_round_robin()

    for pd in part_dirs:
        (pd / "_EOF.done").write_text(_now_utc() + "\n", encoding="utf-8")

    summary = {
        "total_bytes": int(total_bytes),
        "total_clusters_seen": int(total_clusters_seen),
        "total_clusters_emitted": int(total_clusters_emitted),
        "n_chunks_emitted": int(chunk_counter),
    }
    _log(f"[u90-feeder] COMPLETE: {summary}", log_path)
    return summary


# --------------------------------------------------------------------------- #
# 6. CLI Entry Point
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="subcmd", required=True)

    # 1. prepare-shield
    ps = sub.add_parser("prepare-shield", help="Package consolidated 3-layer decontamination shield.")
    ps.add_argument("--shield-dir", type=Path, required=True)
    ps.add_argument("--work-dir", type=Path, required=True)
    ps.add_argument("--s3-4-bundle-dir", type=Path, required=True)
    ps.add_argument("--diamond-bin", type=Path, default=REPO_ROOT / "external/tools/diamond/diamond")
    ps.add_argument(
        "--foldseek-tarball-or-bin",
        type=Path,
        default=REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz",
    )
    ps.add_argument("--wt-backbones-3d-dir", type=Path, default=None)
    ps.add_argument("--wt-scope", choices=("all_10294", "benchmark_wts"), default="all_10294")
    ps.add_argument("--s2-2-bundle-dir", type=Path, default=None)
    ps.add_argument("--afdb-dir", type=Path, default=None)
    ps.add_argument("--panmodal-panels-dir", type=Path, default=None)
    ps.add_argument("--interpro-dir", type=Path, default=None)
    ps.add_argument("--stage2-root", type=Path, default=None)
    ps.add_argument("--open-audit-root", type=Path, default=None)
    ps.add_argument("--mm3d-root", type=Path, default=None)
    ps.add_argument("--uniref50-cath-parquet", type=Path, default=None)
    ps.add_argument("--proteingym-csv", type=Path, default=None)
    ps.add_argument("--domainome-zip", type=Path, default=None)
    ps.add_argument("--precomputed-layer1-dir", type=Path, default=None)
    ps.add_argument("--per-fam-acc-cap", type=int, default=4096)
    ps.add_argument("--threads", type=int, default=24)
    ps.add_argument("--min-free-gib", type=float, default=80.0)

    # 2. hub-server
    ph = sub.add_parser("hub-server", help="Run LAN HTTP shard receiver & progress aggregator.")
    ph.add_argument("--megacorpus-root", type=Path, required=True)
    ph.add_argument("--bind-host", type=str, default="0.0.0.0")
    ph.add_argument("--port", type=int, default=18765)
    ph.add_argument("--auth-token", type=str, default="")
    ph.add_argument("--min-free-gib", type=float, default=80.0)
    ph.add_argument("--lease-sec", type=float, default=900.0, help="Work-queue lease length; renewed by workers.")

    # 3. stream-struct3d
    p3 = sub.add_parser(
        "stream-struct3d",
        help="Stream universe-wide CATH-S40 + Swiss-Prot + Foldseek AFDB50 + EBI AFDB v6 3D backbones.",
    )
    p3.add_argument("--partition-idx", type=int, required=True)
    p3.add_argument("--num-partitions", type=int, default=8)
    p3.add_argument("--shield-dir", type=Path, required=True)
    p3.add_argument("--work-dir", type=Path, required=True)
    p3.add_argument("--hub-url", type=str, default=None)
    p3.add_argument("--hub-token", type=str, default="")
    p3.add_argument("--proxy-url", type=str, default=None)
    p3.add_argument("--dest-megacorpus-dir", type=Path, default=None)
    p3.add_argument(
        "--corpus-track",
        choices=VALID_CORPUS_TRACKS,
        default=CORPUS_TRACK_ZERO_LEAKAGE,
        help="Emit zero_leakage struct3d_shards (default) or L1-exact-clean homologous struct3d_open_complement_shards.",
    )
    p3.add_argument("--track-a-megacorpus-dir", type=Path, default=None)
    p3.add_argument("--complement-shield-evicted-only", action="store_true")
    p3.add_argument(
        "--same-pass-complement-tag",
        type=str,
        default="",
        help="Track A over Foldseek flat DBs: also publish the shield-evicted Track B complement under this worker tag",
    )
    p3.add_argument("--cath-s40-tgz", type=str, default=None)
    p3.add_argument("--stripe-cath-s40", action="store_true")
    p3.add_argument("--foldseek-db-source", action="append", default=None)
    p3.add_argument("--afdb50-reps-tsv", type=str, default=None)
    p3.add_argument(
        "--entry-quality-tsv",
        type=Path,
        default=None,
        help="Per-entry `id<TAB>pLDDT(0-100)<TAB>pTM(0-1)` map for predicted Foldseek sources (missing entries rejected).",
    )
    p3.add_argument("--min-ptm", type=float, default=0.0)
    p3.add_argument(
        "--experimental-structures",
        action="store_true",
        help="Foldseek sources are experimental (PDB/CATH): no pLDDT gate.",
    )
    p3.add_argument(
        "--allow-root-overlay-scratch",
        action="store_true",
        help="Permit scratch on the pod's root overlay disk (CPU ingestion pods have no other local disk).",
    )
    p3.add_argument("--enable-afdb50-cdn-4atom", action="store_true")
    p3.add_argument("--afdb50-cdn-chunk-size", type=int, default=4000)
    p3.add_argument("--afdb50-cdn-max-chunks", type=int, default=0)
    p3.add_argument("--tarball-source", action="append", default=None)
    p3.add_argument("--skip-default-ebi-tarballs", action="store_true")
    p3.add_argument("--no-stripe-swissprot", action="store_true")
    p3.add_argument("--batch-size", type=int, default=25000)
    p3.add_argument("--first-shard-batch-size", type=int, default=5000)
    p3.add_argument("--min-len", type=int, default=50)
    p3.add_argument("--max-len", type=int, default=1024)
    p3.add_argument("--min-plddt", type=float, default=75.0)
    p3.add_argument("--max-archive-retries", type=int, default=3)
    p3.add_argument("--threads", type=int, default=16)
    p3.add_argument("--min-free-gib", type=float, default=80.0)
    p3.add_argument("--max-scratch-gib", type=float, default=120.0)
    p3.add_argument("--worker-tag", type=str, default="", help="Distinct batch/source tag preventing shard_id collision")
    p3.add_argument("--log-path", type=Path, default=None)

    # 4. stream-sequences
    pq_cmd = sub.add_parser("stream-sequences", help="Stream 18B-25B+ zero-leakage UniRef90 + OMG_prot50 sequences.")
    pq_cmd.add_argument("--partition-idx", type=int, required=True)
    pq_cmd.add_argument("--num-partitions", type=int, default=8)
    pq_cmd.add_argument("--shield-dir", type=Path, required=True)
    pq_cmd.add_argument("--work-dir", type=Path, required=True)
    pq_cmd.add_argument("--hub-url", type=str, default=None)
    pq_cmd.add_argument("--hub-token", type=str, default="")
    pq_cmd.add_argument("--proxy-url", type=str, default=None)
    pq_cmd.add_argument("--dest-megacorpus-dir", type=Path, default=None)
    pq_cmd.add_argument(
        "--corpus-track",
        choices=VALID_CORPUS_TRACKS,
        default=CORPUS_TRACK_ZERO_LEAKAGE,
        help="Emit zero_leakage seq_shards (default) or L1-exact-clean homologous seq_open_complement_shards.",
    )
    pq_cmd.add_argument("--track-a-megacorpus-dir", type=Path, default=None)
    pq_cmd.add_argument("--complement-shield-evicted-only", action="store_true")
    pq_cmd.add_argument("--s3-4-bundle-dir", type=Path, default=None)
    pq_cmd.add_argument("--uniref90-fasta", type=Path, default=None)
    pq_cmd.add_argument("--uniref90-spool-dir", type=Path, default=None)
    pq_cmd.add_argument("--pull-hub-u90-spool", action="store_true")
    pq_cmd.add_argument("--omg-parquet", type=Path, action="append", default=None)
    pq_cmd.add_argument("--enable-omg-remote-download", action="store_true")
    pq_cmd.add_argument("--omg-url-template", type=str, default=OMG_PROT50_HF_OFFICIAL_TEMPLATE)
    pq_cmd.add_argument(
        "--named-seq-source",
        type=str,
        action="append",
        default=None,
        help="Modular <SOURCE_TAG>=<PATH_OR_URL> sequence source (.fa[.gz], .tar[.gz], .tsv[.gz], .parquet, or MMseqs2 flat DB).",
    )
    pq_cmd.add_argument(
        "--split-fasta-fragments",
        action="store_true",
        help="FASTA `FL=0` fragments: excluded from Track A; Track B ingests them under `<source_tag>_fragment`.",
    )
    pq_cmd.add_argument(
        "--source-records",
        choices=SOURCE_RECORD_KINDS,
        default=None,
        help="What the source's records are with respect to its own clustering (recorded in shard manifests).",
    )
    pq_cmd.add_argument(
        "--source-cluster-kind",
        default=None,
        help="Name of the source's own cluster id carried as `SC=<int>` in FASTA chunk headers (cluster members only).",
    )
    pq_cmd.add_argument("--allow-root-overlay-scratch", action="store_true")
    pq_cmd.add_argument("--diamond-batch-sequences", type=int, default=350000)
    pq_cmd.add_argument("--first-shard-target-tokens", type=int, default=80_000_000)
    pq_cmd.add_argument("--shard-target-tokens", type=int, default=400_000_000)
    pq_cmd.add_argument("--min-len", type=int, default=50)
    pq_cmd.add_argument("--max-len", type=int, default=1024)
    pq_cmd.add_argument("--min-entropy-bits", type=float, default=2.85)
    pq_cmd.add_argument("--max-archive-retries", type=int, default=3)
    pq_cmd.add_argument("--threads", type=int, default=16)
    pq_cmd.add_argument("--min-free-gib", type=float, default=80.0)
    pq_cmd.add_argument("--max-scratch-gib", type=float, default=120.0)
    pq_cmd.add_argument("--spool-poll-sec", type=float, default=5.0)
    pq_cmd.add_argument("--spool-idle-timeout-sec", type=float, default=7200.0)
    pq_cmd.add_argument("--worker-tag", type=str, default="", help="Distinct batch/source tag preventing shard_id collision")
    pq_cmd.add_argument("--log-path", type=Path, default=None)

    # 5. feed-uniref90-spool
    pf_cmd = sub.add_parser(
        "feed-uniref90-spool",
        help="Stream UniRef90 via 16-range sliding window into Hub u90_spool/part00..part07.",
    )
    pf_cmd.add_argument("--megacorpus-root", type=Path, required=True)
    pf_cmd.add_argument("--uniref90-url", type=str, default=UNIREF90_UNIPROT_HTTPS_URL)
    pf_cmd.add_argument("--proxy-url", type=str, default=None)
    pf_cmd.add_argument("--num-partitions", type=int, default=8)
    pf_cmd.add_argument("--num-connections", type=int, default=16)
    pf_cmd.add_argument("--range-block-mb", type=int, default=4)
    pf_cmd.add_argument("--records-per-chunk", type=int, default=150000)
    pf_cmd.add_argument("--max-pending-chunks-per-part", type=int, default=8)
    pf_cmd.add_argument("--min-len", type=int, default=50)
    pf_cmd.add_argument("--max-len", type=int, default=1024)
    pf_cmd.add_argument("--min-free-gib", type=float, default=80.0)
    pf_cmd.add_argument("--log-path", type=Path, default=None)

    # 6. extend-shield
    pe = sub.add_parser("extend-shield", help="Seal a new shield = existing shield + delta targets (with lineage).")
    pe.add_argument("--shield-dir", type=Path, required=True)
    pe.add_argument("--output-shield-dir", type=Path, required=True)
    pe.add_argument("--work-dir", type=Path, required=True)
    pe.add_argument("--delta-id", type=str, required=True)
    pe.add_argument("--s3-4-bundle-dir", type=Path, action="append", required=True)
    pe.add_argument("--homolog-split", action="append", required=True)
    pe.add_argument("--cath42-chain-set-jsonl", type=Path, required=True)
    pe.add_argument("--cath42-splits-json", type=Path, required=True)
    pe.add_argument("--threads", type=int, default=4)

    # 7. delta-screen
    pd_cmd = sub.add_parser("delta-screen", help="Screen one sealed Track A shard against a shield delta only.")
    pd_cmd.add_argument("--shard-dir", type=Path, required=True)
    pd_cmd.add_argument("--shard-kind", choices=(SEQ_BASE_DIRNAME, STRUCT3D_BASE_DIRNAME), required=True)
    pd_cmd.add_argument("--shield-dir", type=Path, required=True)
    pd_cmd.add_argument("--delta-id", type=str, required=True)
    pd_cmd.add_argument("--work-dir", type=Path, required=True)
    pd_cmd.add_argument("--receipt-path", type=Path, required=True)
    pd_cmd.add_argument("--threads", type=int, default=4)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.subcmd == "prepare-shield":
        enforce_cpu_only_worker_limits(max_threads=min(24, max(1, int(args.threads))), nice_level=15)
        res = prepare_consolidated_3layer_shield(
            shield_dir=args.shield_dir,
            work_dir=args.work_dir,
            s3_4_bundle_dir=args.s3_4_bundle_dir,
            diamond_bin=args.diamond_bin,
            foldseek_tarball_or_bin=args.foldseek_tarball_or_bin,
            wt_backbones_3d_dir=args.wt_backbones_3d_dir,
            wt_scope=args.wt_scope,
            s2_2_bundle_dir=args.s2_2_bundle_dir,
            afdb_dir=args.afdb_dir,
            panmodal_panels_dir=args.panmodal_panels_dir,
            interpro_dir=args.interpro_dir,
            stage2_root=args.stage2_root,
            open_audit_root=args.open_audit_root,
            mm3d_root=args.mm3d_root,
            uniref50_cath_parquet=args.uniref50_cath_parquet,
            proteingym_csv=args.proteingym_csv,
            domainome_zip=args.domainome_zip,
            precomputed_layer1_dir=args.precomputed_layer1_dir,
            per_fam_acc_cap=args.per_fam_acc_cap,
            threads=min(24, max(1, int(args.threads))),
            min_free_gib=args.min_free_gib,
        )
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0

    if args.subcmd == "hub-server":
        state = MegacorpusHubState(
            args.megacorpus_root,
            min_free_gib=args.min_free_gib,
            auth_token=args.auth_token,
            lease_sec=args.lease_sec,
        )
        server = ThreadingHTTPServer((args.bind_host, int(args.port)), _make_hub_handler(state))
        _log(f"[megacorpus-hub] Listening on {args.bind_host}:{args.port} -> {args.megacorpus_root}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    if args.subcmd == "stream-struct3d":
        res3 = run_struct3d_streaming_worker(
            partition_idx=args.partition_idx,
            num_partitions=args.num_partitions,
            shield_dir=args.shield_dir,
            work_dir=args.work_dir,
            hub_url=args.hub_url,
            hub_token=args.hub_token,
            proxy_url=args.proxy_url,
            dest_megacorpus_dir=args.dest_megacorpus_dir,
            corpus_track=args.corpus_track,
            track_a_megacorpus_dir=args.track_a_megacorpus_dir,
            complement_shield_evicted_only=bool(args.complement_shield_evicted_only),
            same_pass_complement_tag=args.same_pass_complement_tag,
            cath_s40_tgz=args.cath_s40_tgz,
            stripe_cath_s40=bool(args.stripe_cath_s40),
            foldseek_db_sources=args.foldseek_db_source,
            afdb50_reps_tsv=args.afdb50_reps_tsv,
            entry_quality_tsv=args.entry_quality_tsv,
            min_ptm=args.min_ptm,
            experimental_structures=bool(args.experimental_structures),
            enable_afdb50_cdn_4atom=bool(args.enable_afdb50_cdn_4atom),
            afdb50_cdn_chunk_size=args.afdb50_cdn_chunk_size,
            afdb50_cdn_max_chunks=args.afdb50_cdn_max_chunks,
            tarball_sources=args.tarball_source,
            skip_default_ebi_tarballs=bool(args.skip_default_ebi_tarballs),
            stripe_swissprot=not bool(args.no_stripe_swissprot),
            batch_size=args.batch_size,
            first_shard_batch_size=args.first_shard_batch_size,
            min_len=args.min_len,
            max_len=args.max_len,
            min_plddt=args.min_plddt,
            max_archive_retries=args.max_archive_retries,
            threads=min(24, max(1, int(args.threads))),
            min_free_gib=args.min_free_gib,
            max_scratch_gib=args.max_scratch_gib,
            forbid_root_overlay=not bool(args.allow_root_overlay_scratch),
            worker_tag=args.worker_tag,
            log_path=args.log_path,
        )
        print(json.dumps(res3, indent=2, sort_keys=True), flush=True)
        return 0

    if args.subcmd == "stream-sequences":
        res_q = run_sequence_streaming_worker(
            partition_idx=args.partition_idx,
            num_partitions=args.num_partitions,
            shield_dir=args.shield_dir,
            work_dir=args.work_dir,
            hub_url=args.hub_url,
            hub_token=args.hub_token,
            proxy_url=args.proxy_url,
            dest_megacorpus_dir=args.dest_megacorpus_dir,
            corpus_track=args.corpus_track,
            track_a_megacorpus_dir=args.track_a_megacorpus_dir,
            complement_shield_evicted_only=bool(args.complement_shield_evicted_only),
            s3_4_bundle_dir=args.s3_4_bundle_dir,
            uniref90_fasta=args.uniref90_fasta,
            uniref90_spool_dir=args.uniref90_spool_dir,
            pull_hub_u90_spool=bool(args.pull_hub_u90_spool),
            omg_parquet_paths=args.omg_parquet,
            enable_omg_remote_download=bool(args.enable_omg_remote_download),
            omg_url_template=args.omg_url_template,
            named_seq_sources=args.named_seq_source,
            split_fasta_fragments=bool(args.split_fasta_fragments),
            source_records=args.source_records,
            source_cluster_kind=args.source_cluster_kind,
            diamond_batch_sequences=args.diamond_batch_sequences,
            first_shard_target_tokens=args.first_shard_target_tokens,
            shard_target_tokens=args.shard_target_tokens,
            min_len=args.min_len,
            max_len=args.max_len,
            min_entropy_bits=args.min_entropy_bits,
            max_archive_retries=args.max_archive_retries,
            threads=min(24, max(1, int(args.threads))),
            min_free_gib=args.min_free_gib,
            max_scratch_gib=args.max_scratch_gib,
            forbid_root_overlay=not bool(args.allow_root_overlay_scratch),
            spool_poll_sec=args.spool_poll_sec,
            spool_idle_timeout_sec=args.spool_idle_timeout_sec,
            worker_tag=args.worker_tag,
            log_path=args.log_path,
        )
        print(json.dumps(res_q, indent=2, sort_keys=True), flush=True)
        return 0

    if args.subcmd == "feed-uniref90-spool":
        enforce_cpu_only_worker_limits(max_threads=8, nice_level=15)
        res_f = run_uniref90_hub_feeder(
            megacorpus_root=args.megacorpus_root,
            uniref90_url=args.uniref90_url,
            proxy_url=args.proxy_url,
            num_partitions=args.num_partitions,
            num_connections=args.num_connections,
            range_block_bytes=max(1, int(args.range_block_mb)) << 20,
            records_per_chunk=args.records_per_chunk,
            max_pending_chunks_per_part=args.max_pending_chunks_per_part,
            min_len=args.min_len,
            max_len=args.max_len,
            min_free_gib=args.min_free_gib,
            log_path=args.log_path,
        )
        print(json.dumps(res_f, indent=2, sort_keys=True), flush=True)
        return 0

    if args.subcmd == "extend-shield":
        enforce_cpu_only_worker_limits(max_threads=max(1, int(args.threads)), nice_level=15)
        res_e = extend_shield_with_delta_targets(
            shield_dir=args.shield_dir,
            output_shield_dir=args.output_shield_dir,
            work_dir=args.work_dir,
            delta_id=args.delta_id,
            s3_4_bundle_dirs=args.s3_4_bundle_dir,
            homolog_splits=args.homolog_split,
            cath42_chain_set_jsonl=args.cath42_chain_set_jsonl,
            cath42_splits_json=args.cath42_splits_json,
            threads=args.threads,
        )
        print(json.dumps(res_e["lineage"][-1], indent=2, sort_keys=True), flush=True)
        return 0

    if args.subcmd == "delta-screen":
        enforce_cpu_only_worker_limits(max_threads=max(1, int(args.threads)), nice_level=15)
        res_d = run_shield_delta_screen(
            shard_dir=args.shard_dir,
            shard_kind=args.shard_kind,
            shield_dir=args.shield_dir,
            delta_id=args.delta_id,
            work_dir=args.work_dir,
            receipt_path=args.receipt_path,
            threads=args.threads,
        )
        print(json.dumps({k: v for k, v in res_d.items() if k != "evicted_local_indices"}, sort_keys=True), flush=True)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
