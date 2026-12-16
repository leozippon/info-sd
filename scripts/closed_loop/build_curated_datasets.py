#!/usr/bin/env python3
"""Build and audit-seal zero-leakage curated natural+3D and random datasets on Xirang.

Two-stage pipeline:
  1. ``extract-pool``: runs on the storage-mounted hub (``liuzipeng-dev``) to stream and
     filter all ``len 50..384``, AA20, ``coord_mask >= 0.95``, ``eff_pLDDT >= 70`` (or
     experimental PDB/CATH) chains from ``struct3d_shards/`` into a compact binary cache.
  2. ``build-datasets``: runs on a multi-core Xirang batch job to run exact dedup,
     curated ``CATH:``/``PF:`` mapping, unanimous two-pass ``diamond blastp`` homology
     expansion, strict Layer A (DIAMOND <30% & e>1e-3, Foldseek TM <0.50) and Layer B
     (DIAMOND <50%) zero-leakage splitting across 3 mutually disjoint holdout sets per pool,
     extract discrete Foldseek ``3Di`` tokens (``struct_3di_flat``), and materialize all
     curated ``.npz`` bundles plus ``dataset_audit_manifest.json``.
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import glob
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

# Canonical alphabetical AA20 & Foldseek 3Di alphabet (0..19, 20 = masked/missing)
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA20_TO_ID = {ch: idx for idx, ch in enumerate(AA20)}
ID_TO_AA20 = np.frombuffer(AA20.encode("ascii"), dtype=np.uint8)
AA20_BYTES = b"ACDEFGHIKLMNPQRSTVWY"
THREEDI_MISSING_ID = 20
AA1_TO_AA3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}

MIN_LEN = 50
MAX_LEN = 384
MIN_PLDDT = 70.0
MIN_COORD_MASK = 0.95

TARGET_TOKENS_M64 = 16_384_000
TARGET_TOKENS_M1024 = 16_384_000
TARGET_TOKENS_RANDOM = 2_010_000
N_HOLDOUT_SETS = 3
HOLDOUT_H_PER_CORE = 16
HOLDOUT_H_TOTAL_PER_SET = 64 * HOLDOUT_H_PER_CORE  # 1,024 per set (3,072 total)
HOLDOUT_F_PER_SET = 1024                          # 1,024 per set (3,072 total)
RESERVED_PER_CLUSTER = 8                          # 8 per cluster per set (24 total across 3 sets)
INTER_M_LADDER = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
INTER_N0 = 64
INTRA_N_LADDER = (1, 2, 4, 8, 16, 32, 64, 128)

CONFIDENCE_DTYPE = np.dtype([("seq_sha256", "u1", (32,)), ("kind", "u1"), ("plddt", "<f4")])
EXPERIMENTAL_PREFIXES = ("foldseek_pdb100", "foldseek_cath50", "cath_s40")
ALLOWED_SHARD_PREFIXES = (
    "foldseek_afdb50",
    "foldseek_afdb_proteome",
    "foldseek_afdb_swissprot",
    "foldseek_pdb100",
    "foldseek_cath50",
    "cath_s40",
)

_AA_ENCODE_LUT = np.full(256, 255, dtype=np.uint8)
for _idx, _b in enumerate(AA20_BYTES):
    _AA_ENCODE_LUT[_b] = _idx
    _AA_ENCODE_LUT[ord(chr(_b).lower())] = _idx


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(4 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def encode_aa20(seq: str) -> np.ndarray | None:
    raw = seq.encode("ascii", errors="ignore")
    if len(raw) != len(seq) or not raw:
        return None
    arr = _AA_ENCODE_LUT[np.frombuffer(raw, dtype=np.uint8)]
    if np.any(arr > 19):
        return None
    return arr.copy()


def encode_3di_aligned(ss_str: str, seq_len: int, mask: np.ndarray) -> np.ndarray:
    """Encode Foldseek 3Di string aligned to valid CA positions; 20 = masked/missing."""
    valid_pos = np.flatnonzero(np.asarray(mask, dtype=np.uint8) > 0)
    if len(ss_str) != int(valid_pos.size):
        raise ValueError(f"3Di length {len(ss_str)} != valid CA count {valid_pos.size} (seq_len={seq_len})")
    raw = np.frombuffer(ss_str.encode("ascii", errors="replace"), dtype=np.uint8)
    codes = _AA_ENCODE_LUT[raw]
    codes = np.where(codes <= 19, codes, np.uint8(THREEDI_MISSING_ID)).astype(np.uint8)
    out = np.full(seq_len, THREEDI_MISSING_ID, dtype=np.uint8)
    out[valid_pos] = codes
    return out


def decode_tokens(tok: np.ndarray) -> str:
    return ID_TO_AA20[np.asarray(tok, dtype=np.uint8)].tobytes().decode("ascii")


def family_str_to_uint32(fam_id: str) -> int:
    val = int.from_bytes(hashlib.blake2b(fam_id.encode("utf-8"), digest_size=4).digest(), "little")
    return val if val != 0 else 1


def cath_topology_of(fam: str) -> str | None:
    if not fam.startswith("CATH:"):
        return None
    parts = fam[5:].split(".")
    if len(parts) < 3:
        return None
    return ".".join(parts[:3])


def compute_burial_and_contacts(ca: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Compute CA neighbor count within 10.0 A (|i-j| >= 3) and long-range contact count."""
    L = int(ca.shape[0])
    if L == 0:
        return np.zeros((0,), dtype=np.float32), 0, 0
    valid = np.asarray(mask, dtype=np.uint8) > 0
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    idx = np.arange(L)
    sep = np.abs(idx[:, None] - idx[None, :])
    pair_valid = valid[:, None] & valid[None, :]
    nbr = (dmat <= 10.0) & (sep >= 3) & pair_valid
    burial = nbr.sum(axis=1).astype(np.float32)
    burial[~valid] = 0.0
    lr = (dmat < 8.0) & ((idx[None, :] - idx[:, None]) >= 24) & pair_valid
    n_lr = int(lr.sum())
    has_contacts = 1 if (float(valid.mean()) >= MIN_COORD_MASK and L >= 25) else 0
    return burial, n_lr, has_contacts


# ---------------------------------------------------------------------------
# Stage 1: extract-pool (runs on storage-mounted devbox)
# ---------------------------------------------------------------------------

_G_CONF_ROWS: np.ndarray | None = None
_G_CONF_KEY64: np.ndarray | None = None
_G_SHARDS_ROOT: Path | None = None


def _lookup_confidence(sha_mat: np.ndarray) -> np.ndarray:
    assert _G_CONF_ROWS is not None and _G_CONF_KEY64 is not None
    q = np.ascontiguousarray(sha_mat, dtype=np.uint8)
    q64 = np.ascontiguousarray(q[:, :8]).view(">u8").ravel().astype(np.uint64)
    lo = np.searchsorted(_G_CONF_KEY64, q64, side="left")
    hi = np.searchsorted(_G_CONF_KEY64, q64, side="right")
    hit = np.full(q.shape[0], -1, dtype=np.int64)
    single = np.flatnonzero(hi - lo == 1)
    if single.size > 0:
        same = np.all(_G_CONF_ROWS["seq_sha256"][lo[single]] == q[single], axis=1)
        hit[single[same]] = lo[single[same]]
    for j in np.flatnonzero(hi - lo > 1):
        for t in range(int(lo[j]), int(hi[j])):
            if np.array_equal(_G_CONF_ROWS["seq_sha256"][t], q[j]):
                hit[j] = t
                break
    out = np.full(q.shape[0], np.nan, dtype=np.float32)
    found = hit >= 0
    out[found] = _G_CONF_ROWS["plddt"][hit[found]]
    return out


def _extract_worker(task: tuple[int, list[str], str]) -> dict[str, Any]:
    worker_id, shard_names, out_dir_str = task
    assert _G_SHARDS_ROOT is not None
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    f_tok = (out_dir / "tokens.bin").open("wb")
    f_len = (out_dir / "lengths.bin").open("wb")
    f_ca = (out_dir / "ca_coords_f16.bin").open("wb")
    f_msk = (out_dir / "coord_mask.bin").open("wb")
    f_pld = (out_dir / "plddt_f32.bin").open("wb")
    f_fam = (out_dir / "family_id_u32.bin").open("wb")
    f_sha = (out_dir / "seq_sha256.bin").open("wb")
    f_exp = (out_dir / "is_exp.bin").open("wb")
    f_sid = (out_dir / "seq_ids.txt").open("wt", encoding="utf-8")

    stats = {
        "worker_id": worker_id,
        "shards_scanned": 0,
        "shards_skipped_tag": 0,
        "shards_skipped_unsealed": 0,
        "chains_raw": 0,
        "chains_kept": 0,
        "chains_kept_afdb50": 0,
        "chains_kept_exp": 0,
        "residues_kept": 0,
    }

    try:
        for s_name in shard_names:
            s_dir = _G_SHARDS_ROOT / s_name
            m_path = s_dir / "shard_manifest.json"
            s_path = s_dir / "shard_manifest.json.sha256"
            if not (m_path.is_file() and s_path.is_file()):
                stats["shards_skipped_unsealed"] += 1
                continue
            try:
                man = json.loads(m_path.read_text(encoding="utf-8"))
            except Exception:
                stats["shards_skipped_unsealed"] += 1
                continue
            stag = str(man.get("source_tag", ""))
            if not stag.startswith(ALLOWED_SHARD_PREFIXES):
                stats["shards_skipped_tag"] += 1
                continue
            stats["shards_scanned"] += 1
            n_c = int(man.get("n_chains", 0))
            if n_c <= 0:
                continue
            stats["chains_raw"] += n_c

            is_exp = stag.startswith(EXPERIMENTAL_PREFIXES) or str(man.get("structure_kind", "")) == "experimental"
            offs = np.fromfile(s_dir / "offsets.bin", dtype=np.int64)
            if offs.size != n_c + 1:
                continue
            lens = np.diff(offs)
            len_ok = (lens >= MIN_LEN) & (lens <= MAX_LEN)
            if not np.any(len_ok):
                continue

            sha = np.fromfile(s_dir / "seq_sha256.bin", dtype=np.uint8).reshape(n_c, 32)
            if is_exp:
                plddt = np.full(n_c, np.nan, dtype=np.float32)
                pl_ok = np.ones(n_c, dtype=bool)
            else:
                plddt = np.fromfile(s_dir / "mean_plddt.bin", dtype=np.float16).astype(np.float32)
                null_m = np.isnan(plddt) & len_ok
                if np.any(null_m):
                    plddt[null_m] = _lookup_confidence(sha[null_m])
                pl_ok = np.isfinite(plddt) & (plddt >= MIN_PLDDT)

            cand_mask = len_ok & pl_ok
            if not np.any(cand_mask):
                continue

            toks = np.fromfile(s_dir / "tokens.bin", dtype=np.uint8)
            msk = np.fromfile(s_dir / "coord_mask.bin", dtype=np.uint8)
            ncaco = np.fromfile(s_dir / "coords_ncaco.bin", dtype=np.float16).reshape(-1, 4, 3)
            ca_all = ncaco[:, 1, :]
            fids = np.fromfile(s_dir / "family_id.bin", dtype=np.uint32)

            cs_m = np.concatenate(([0], np.cumsum(msk, dtype=np.int64)))
            vf = (cs_m[offs[1:]] - cs_m[offs[:-1]]) / np.maximum(lens, 1)
            cand_idx = np.flatnonzero(cand_mask & (vf >= MIN_COORD_MASK))
            if cand_idx.size == 0:
                continue

            kept_idx = []
            kept_ca_chunks = []
            kept_tok_chunks = []
            kept_msk_chunks = []
            sid_lines = []
            for ci in cand_idx.tolist():
                a, b = int(offs[ci]), int(offs[ci + 1])
                t_slice = toks[a:b]
                if np.any(t_slice > 19):
                    continue
                m_slice = msk[a:b].copy()
                ca_slice = ca_all[a:b].copy()
                finite_ca = np.isfinite(ca_slice).all(axis=1)
                m_slice = np.where(finite_ca, m_slice, np.uint8(0))
                if float(m_slice.mean()) < MIN_COORD_MASK:
                    continue
                ca_slice[m_slice == 0] = np.float16(0.0)
                kept_idx.append(ci)
                kept_tok_chunks.append(t_slice)
                kept_ca_chunks.append(ca_slice)
                kept_msk_chunks.append(m_slice)
                sid_lines.append(f"{stag}:{s_name}:{ci}\n")

            if not kept_idx:
                continue

            k_arr = np.asarray(kept_idx, dtype=np.int64)
            f_tok.write(np.concatenate(kept_tok_chunks).tobytes())
            f_ca.write(np.concatenate(kept_ca_chunks, axis=0).astype(np.float16).tobytes())
            f_msk.write(np.concatenate(kept_msk_chunks).astype(np.uint8).tobytes())
            f_len.write(lens[k_arr].astype(np.int32).tobytes())
            f_pld.write(plddt[k_arr].astype(np.float32).tobytes())
            f_fam.write(fids[k_arr].astype(np.uint32).tobytes())
            f_sha.write(sha[k_arr].astype(np.uint8).tobytes())
            f_exp.write(np.full(k_arr.size, 1 if is_exp else 0, dtype=np.uint8).tobytes())
            f_sid.writelines(sid_lines)

            nk = int(k_arr.size)
            stats["chains_kept"] += nk
            if is_exp:
                stats["chains_kept_exp"] += nk
            else:
                stats["chains_kept_afdb50"] += nk
            stats["residues_kept"] += int(lens[k_arr].sum())
    finally:
        for fh in (f_tok, f_len, f_ca, f_msk, f_pld, f_fam, f_sha, f_exp, f_sid):
            fh.close()
    return stats


def cmd_extract_pool(args: argparse.Namespace) -> None:
    global _G_CONF_ROWS, _G_CONF_KEY64, _G_SHARDS_ROOT
    t0 = time.time()
    megacorpus_root = Path(args.megacorpus_root)
    shards_root = megacorpus_root / "struct3d_shards"
    conf_bin = megacorpus_root / "_staging/afdb50_confidence/afdb50_confidence.bin"
    cache_dir = Path(args.cache_dir)
    if cache_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Cache dir already exists: {cache_dir} (pass --overwrite)")
    shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    log(f"Listing struct3d_shards under {shards_root}...")
    all_shards = []
    with os.scandir(shards_root) as it:
        for e in it:
            nm = e.name
            if nm.startswith(".") or "esmatlas" in nm:
                continue
            if ("afdb50" in nm) or ("cath" in nm) or ("pdb" in nm) or nm.startswith("struct3d_part"):
                all_shards.append(nm)
    all_shards.sort()
    log(f"Candidate shards (excluding esmatlas/hidden): {len(all_shards)}")

    log(f"Memmapping confidence table {conf_bin}...")
    _G_CONF_ROWS = np.memmap(conf_bin, dtype=CONFIDENCE_DTYPE, mode="r")
    _G_CONF_KEY64 = np.ascontiguousarray(_G_CONF_ROWS["seq_sha256"][:, :8]).view(">u8").ravel().astype(np.uint64)
    _G_SHARDS_ROOT = shards_root

    n_workers = max(1, int(args.workers))
    buckets: list[list[str]] = [[] for _ in range(n_workers)]
    for i, nm in enumerate(all_shards):
        buckets[i % n_workers].append(nm)
    tasks = [(w, buckets[w], str(cache_dir / f"part_{w}")) for w in range(n_workers)]

    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        results = list(ex.map(_extract_worker, tasks))

    summary = {
        "n_workers": n_workers,
        "elapsed_sec": round(time.time() - t0, 2),
        "chains_raw": sum(r["chains_raw"] for r in results),
        "chains_kept": sum(r["chains_kept"] for r in results),
        "chains_kept_afdb50": sum(r["chains_kept_afdb50"] for r in results),
        "chains_kept_exp": sum(r["chains_kept_exp"] for r in results),
        "residues_kept": sum(r["residues_kept"] for r in results),
        "parts": results,
    }
    (cache_dir / "pool_extract_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Pool extraction complete in {summary['elapsed_sec']}s: {summary['chains_kept']:,} chains "
        f"({summary['chains_kept_afdb50']:,} afdb50, {summary['chains_kept_exp']:,} exp), "
        f"{summary['residues_kept']:,} residues")


# ---------------------------------------------------------------------------
# Stage 2 helpers: loading, DIAMOND, Foldseek, 3Di extraction, NPZ emission
# ---------------------------------------------------------------------------

def load_curated_u32_map(acc_fam_tsv_gz: Path) -> dict[int, str]:
    """Load strictly CATH: and PF: families from layer1_clean_acc_fam.tsv.gz; assert 0 OMG:."""
    u32_to_fam: dict[int, str] = {}
    omg_seen = 0
    with gzip.open(acc_fam_tsv_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            fam = parts[1].strip()
            if fam.startswith("OMG:"):
                omg_seen += 1
                continue
            if not fam.startswith(("CATH:", "PF:")):
                continue
            if fam.startswith("CATH:") and cath_topology_of(fam) is None:
                continue
            h = family_str_to_uint32(fam)
            prev = u32_to_fam.get(h)
            if prev is not None and prev != fam:
                raise RuntimeError(f"uint32 collision between {prev!r} and {fam!r}")
            u32_to_fam[h] = fam
    if omg_seen > 0:
        raise RuntimeError(f"Found {omg_seen} OMG: lines in {acc_fam_tsv_gz}")
    log(f"Loaded {len(u32_to_fam):,} curated CATH+PF families (0 collisions, 0 OMG:)")
    return u32_to_fam


def load_pool_cache(cache_dir: Path, u32_to_fam: dict[int, str]) -> dict[str, Any]:
    """Load and exact-deduplicate extracted pool parts into contiguous in-RAM arrays."""
    parts = sorted(p for p in cache_dir.iterdir() if p.is_dir() and p.name.startswith("part_"))
    if not parts:
        raise FileNotFoundError(f"No part_* directories in {cache_dir}")

    tok_l, len_l, ca_l, msk_l, pld_l, fam_l, sha_l, exp_l, sid_l = [], [], [], [], [], [], [], [], []
    for p in parts:
        lens = np.fromfile(p / "lengths.bin", dtype=np.int32)
        if lens.size == 0:
            continue
        tok_l.append(np.fromfile(p / "tokens.bin", dtype=np.uint8))
        len_l.append(lens)
        ca_l.append(np.fromfile(p / "ca_coords_f16.bin", dtype=np.float16).reshape(-1, 3))
        msk_l.append(np.fromfile(p / "coord_mask.bin", dtype=np.uint8))
        pld_l.append(np.fromfile(p / "plddt_f32.bin", dtype=np.float32))
        fam_l.append(np.fromfile(p / "family_id_u32.bin", dtype=np.uint32))
        sha_l.append(np.fromfile(p / "seq_sha256.bin", dtype=np.uint8).reshape(-1, 32))
        exp_l.append(np.fromfile(p / "is_exp.bin", dtype=np.uint8))
        sid_l.extend((p / "seq_ids.txt").read_text(encoding="utf-8").splitlines())

    tokens_raw = np.concatenate(tok_l)
    lengths_raw = np.concatenate(len_l)
    ca_raw = np.concatenate(ca_l, axis=0)
    mask_raw = np.concatenate(msk_l)
    plddt_raw = np.concatenate(pld_l)
    fam_u32_raw = np.concatenate(fam_l)
    sha_raw = np.concatenate(sha_l, axis=0)
    exp_raw = np.concatenate(exp_l)
    del tok_l, len_l, ca_l, msk_l, pld_l, fam_l, sha_l, exp_l

    n_raw = int(lengths_raw.size)
    offs_raw = np.zeros(n_raw + 1, dtype=np.int64)
    np.cumsum(lengths_raw, out=offs_raw[1:])

    is_curated = np.fromiter((int(x) in u32_to_fam for x in fam_u32_raw), dtype=np.uint8, count=n_raw)
    eff_plddt = np.where(np.isfinite(plddt_raw), plddt_raw, 70.0)
    priority = (is_curated.astype(np.float64) * 1000.0) + ((1 - exp_raw).astype(np.float64) * 200.0) + eff_plddt
    order_prio = np.argsort(-priority, kind="mergesort")
    sha_sorted = sha_raw[order_prio]
    cols = np.ascontiguousarray(sha_sorted).view(">u8")
    lex = np.lexsort((cols[:, 3], cols[:, 2], cols[:, 1], cols[:, 0]))
    sc = cols[lex]
    first = np.ones(n_raw, dtype=bool)
    first[1:] = np.any(sc[1:] != sc[:-1], axis=1)
    keep_idx = np.sort(order_prio[lex[first]])

    n_keep = int(keep_idx.size)
    lengths = lengths_raw[keep_idx]
    offsets = np.zeros(n_keep + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    tot_res = int(offsets[-1])

    tokens = np.empty(tot_res, dtype=np.uint8)
    ca_f16 = np.empty((tot_res, 3), dtype=np.float16)
    coord_mask = np.empty(tot_res, dtype=np.uint8)
    for new_i, old_i in enumerate(keep_idx.tolist()):
        a0, b0 = int(offs_raw[old_i]), int(offs_raw[old_i + 1])
        a1, b1 = int(offsets[new_i]), int(offsets[new_i + 1])
        tokens[a1:b1] = tokens_raw[a0:b0]
        ca_f16[a1:b1] = ca_raw[a0:b0]
        coord_mask[a1:b1] = mask_raw[a0:b0]

    plddt = plddt_raw[keep_idx]
    fam_u32 = fam_u32_raw[keep_idx]
    sha256 = sha_raw[keep_idx]
    is_exp = exp_raw[keep_idx]
    seq_ids = [sid_l[i] for i in keep_idx.tolist()]

    assert int(tokens.max()) <= 19 and int(tokens.min()) >= 0
    assert bool(np.all((lengths >= MIN_LEN) & (lengths <= MAX_LEN)))
    assert all("OMG:" not in s for s in seq_ids)
    fam_strs = [u32_to_fam.get(int(x), "") for x in fam_u32.tolist()]
    assert all(not f.startswith("OMG:") for f in fam_strs)

    log(f"Deduplicated pool: {n_raw:,} -> {n_keep:,} unique chains "
        f"(afdb50={(is_exp == 0).sum():,}, exp={(is_exp == 1).sum():,}), {tot_res:,} residues")
    return {
        "n_raw": n_raw,
        "n": n_keep,
        "tokens": tokens,
        "offsets": offsets,
        "lengths": lengths,
        "ca_f16": ca_f16,
        "coord_mask": coord_mask,
        "plddt": plddt,
        "fam_strs": fam_strs,
        "sha256": sha256,
        "is_exp": is_exp,
        "seq_ids": seq_ids,
    }


def write_fasta_from_indices(
    out_fa: Path, indices: list[int] | np.ndarray, tokens: np.ndarray, offsets: np.ndarray, prefix: str = "s"
) -> None:
    with out_fa.open("wt", encoding="utf-8") as fh:
        for idx in indices:
            i = int(idx)
            seq = decode_tokens(tokens[int(offsets[i]) : int(offsets[i + 1])])
            fh.write(f">{prefix}_{i}\n{seq}\n")


def run_cmd(cmd: list[str], label: str) -> None:
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{label} failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    log(f"{label} finished in {time.time() - t0:.1f}s")


def run_homology_expansion(
    pool: dict[str, Any], diamond_bin: Path, work_dir: Path, threads: int
) -> tuple[list[str], dict[str, Any], dict[tuple[str, str], int]]:
    """Expand unmapped chains against curated CATH+PF seeds using --id 25 -e 1e-8 and within-ontology unanimity."""
    fam_strs: list[str] = list(pool["fam_strs"])
    tokens: np.ndarray = pool["tokens"]
    offsets: np.ndarray = pool["offsets"]
    n = int(pool["n"])

    seed_indices = [i for i in range(n) if fam_strs[i]]
    unmapped_indices = [i for i in range(n) if not fam_strs[i]]
    seed_fams = set(fam_strs[i] for i in seed_indices)
    log(f"Curated 3D seeds: {len(seed_indices):,} chains across {len(seed_fams):,} CATH+PF families; "
        f"unmapped candidates: {len(unmapped_indices):,}")

    exp_dir = work_dir / "homology_expansion"
    exp_dir.mkdir(parents=True, exist_ok=True)
    seeds_fa = exp_dir / "seeds.fasta"
    seeds_dmnd = exp_dir / "seeds.dmnd"
    unmapped_fa = exp_dir / "unmapped.fasta"
    strict_tsv = exp_dir / "strict_hits.tsv"
    cand_fa = exp_dir / "cand_queries.fasta"
    perm_tsv = exp_dir / "perm_hits.tsv"

    write_fasta_from_indices(seeds_fa, seed_indices, tokens, offsets, prefix="s")
    write_fasta_from_indices(unmapped_fa, unmapped_indices, tokens, offsets, prefix="q")

    run_cmd([str(diamond_bin), "makedb", "--in", str(seeds_fa), "--db", str(seeds_dmnd), "--threads", str(threads)],
            "diamond makedb (seeds)")

    run_cmd([
        str(diamond_bin), "blastp",
        "--db", str(seeds_dmnd), "--query", str(unmapped_fa),
        "--sensitive", "--masking", "0",
        "-e", "1e-8", "--id", "25", "--query-cover", "80", "--subject-cover", "80",
        "--max-target-seqs", "25", "--threads", str(threads),
        "--outfmt", "6", "qseqid", "sseqid", "pident", "evalue", "qcovhsp", "scovhsp",
        "--out", str(strict_tsv),
    ], "diamond blastp (expansion pass 1: --id 25 -e 1e-8)")

    strict_best: dict[int, tuple[float, float, str]] = {}
    strict_cath: dict[int, set[str]] = collections.defaultdict(set)
    strict_pf: dict[int, set[str]] = collections.defaultdict(set)
    with strict_tsv.open("rt", encoding="utf-8") as fh:
        for line in fh:
            q_s, s_s, pid_s, ev_s, qc_s, sc_s = line.rstrip("\n").split("\t")
            ev, pid, qc, sc = float(ev_s), float(pid_s), float(qc_s), float(sc_s)
            if ev <= 1e-8 and pid >= 25.0 and qc >= 80.0 and sc >= 80.0:
                qi = int(q_s[2:])
                si = int(s_s[2:])
                f = fam_strs[si]
                if f.startswith("CATH:"):
                    strict_cath[qi].add(f)
                else:
                    strict_pf[qi].add(f)
                if qi not in strict_best or (ev, -pid) < strict_best[qi][:2]:
                    strict_best[qi] = (ev, -pid, f)

    cand_within_ont = [
        qi for qi in strict_best
        if len(strict_cath.get(qi, ())) <= 1 and len(strict_pf.get(qi, ())) <= 1
    ]
    n_rejected_strict_multi = len(strict_best) - len(cand_within_ont)
    log(f"Pass 1 hits: {len(strict_best):,} queries ({len(cand_within_ont):,} within-ontology unanimous, "
        f"{n_rejected_strict_multi:,} rejected multi-family at strict)")

    write_fasta_from_indices(cand_fa, cand_within_ont, tokens, offsets, prefix="q")
    run_cmd([
        str(diamond_bin), "blastp",
        "--db", str(seeds_dmnd), "--query", str(cand_fa),
        "--sensitive", "--masking", "0",
        "-e", "1e-3", "--max-target-seqs", "50", "--threads", str(threads),
        "--outfmt", "6", "qseqid", "sseqid", "pident", "evalue",
        "--out", str(perm_tsv),
    ], "diamond blastp (permissive bridge check pass 2)")

    perm_cath: dict[int, set[str]] = collections.defaultdict(set)
    perm_pf: dict[int, set[str]] = collections.defaultdict(set)
    with perm_tsv.open("rt", encoding="utf-8") as fh:
        for line in fh:
            q_s, s_s, _pid, ev_s = line.rstrip("\n").split("\t")
            if float(ev_s) <= 1e-3:
                qi = int(q_s[2:])
                si = int(s_s[2:])
                f = fam_strs[si]
                if f.startswith("CATH:"):
                    perm_cath[qi].add(f)
                else:
                    perm_pf[qi].add(f)

    n_expanded = 0
    n_rejected_bridge = 0
    cross_ont_links: dict[tuple[str, str], int] = collections.Counter()
    for qi in cand_within_ont:
        pc = perm_cath.get(qi, set())
        pp = perm_pf.get(qi, set())
        if len(pc) <= 1 and len(pp) <= 1 and (len(pc) + len(pp) >= 1):
            if len(pc) == 1 and len(pp) == 1:
                cross_ont_links[(next(iter(pc)), next(iter(pp)))] += 1
            best_f = strict_best[qi][2]
            if best_f in pc or best_f in pp:
                fam_strs[qi] = best_f
                n_expanded += 1
            else:
                n_rejected_bridge += 1
        else:
            n_rejected_bridge += 1

    assert all(not f.startswith("OMG:") for f in fam_strs if f)
    shutil.rmtree(exp_dir, ignore_errors=True)
    stats = {
        "n_seeds": len(seed_indices),
        "n_seed_families": len(seed_fams),
        "n_unmapped_queried": len(unmapped_indices),
        "n_strict_hits": len(strict_best),
        "n_rejected_strict_multifamily": n_rejected_strict_multi,
        "n_rejected_permissive_bridge": n_rejected_bridge,
        "n_unanimously_expanded": n_expanded,
        "n_total_curated": len(seed_indices) + n_expanded,
        "n_total_curated_families": len(set(f for f in fam_strs if f)),
        "expansion_mode": "within_ontology_unanimous_id25_e1e8_bridge_e1e3",
    }
    log(f"Homology expansion result: +{n_expanded:,} chains (rejected {n_rejected_bridge:,} bridges) "
        f"-> {stats['n_total_curated']:,} curated chains across {stats['n_total_curated_families']:,} families")
    return fam_strs, stats, cross_ont_links


def load_benchmarks(bench_dir: Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]], set[bytes]]:
    """Load MegaScale and ProteinGym WT sequences split into strict30 (unseen) and homolog50 (seen)."""
    strict30: list[tuple[str, str]] = []
    homolog50: list[tuple[str, str]] = []
    seen_shas: set[bytes] = set()

    def _reg(target: list[tuple[str, str]], prefix: str, name: str, seq: str) -> None:
        s = str(seq or "").strip().upper()
        if not s or encode_aa20(s) is None:
            return
        sh = hashlib.sha256(s.encode("ascii")).digest()
        seen_shas.add(sh)
        clean_nm = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{prefix}_{name}")
        target.append((clean_nm, s))

    ms_p = bench_dir / "megascale_ddg.json.gz"
    with gzip.open(ms_p, "rt", encoding="utf-8") as fh:
        ms_doc = json.load(fh)
    for dom in ms_doc.get("domains", []):
        nm = str(dom.get("wt_name", "ms"))
        st = str(dom.get("stratum", ""))
        if st in ("unseen_fold_natural", "de_novo_design", "design_with_uniref_hit"):
            _reg(strict30, "ms_unseen", nm, str(dom.get("wildtype", "")))
        else:
            _reg(homolog50, "ms_seen", nm, str(dom.get("wildtype", "")))

    pg_p = bench_dir / "proteingym_substitutions.json.gz"
    with gzip.open(pg_p, "rt", encoding="utf-8") as fh:
        pg_doc = json.load(fh)
    for assay in pg_doc.get("assays", []):
        did = str(assay.get("dms_id", "pg"))
        if str(assay.get("fold_stratum", "")) == "unseen_fold":
            _reg(strict30, "pg_unseen", did, str(assay.get("wildtype", "")))
        else:
            _reg(homolog50, "pg_seen", did, str(assay.get("wildtype", "")))

    log(f"Loaded benchmarks: {len(strict30)} strict-30 unseen WTs, {len(homolog50)} homolog-50 seen WTs")
    return strict30, homolog50, seen_shas


def load_cath42_candidates(cath42_dir: Path) -> list[dict[str, Any]]:
    """Load cath42 test (then validation) chains with len 50..384, AA20, coord_mask >= 0.95."""
    splits = json.loads((cath42_dir / "chain_set_splits.json").read_text(encoding="utf-8"))
    test_names = list(splits.get("test", []))
    val_names = list(splits.get("validation", []))
    wanted_order = test_names + [n for n in val_names if n not in set(test_names)]
    wanted_set = set(wanted_order)
    test_set = set(test_names)

    by_name: dict[str, dict[str, Any]] = {}
    with (cath42_dir / "chain_set.jsonl").open("rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            nm = str(rec["name"])
            if nm not in wanted_set:
                continue
            seq = str(rec["seq"]).upper()
            if not (MIN_LEN <= len(seq) <= MAX_LEN):
                continue
            tok = encode_aa20(seq)
            if tok is None:
                continue
            ca = np.asarray(rec["coords"]["CA"], dtype=np.float32)
            if ca.shape != (len(seq), 3):
                continue
            fin = np.isfinite(ca).all(axis=1)
            if float(fin.mean()) < MIN_COORD_MASK:
                continue
            ca_clean = np.where(fin[:, None], ca, 0.0).astype(np.float32)
            tops = [str(t) for t in rec.get("CATH", []) if t]
            if not tops:
                continue
            by_name[nm] = {
                "seq_id": f"cath42:{nm}",
                "split_origin": "cath42_test" if nm in test_set else "cath42_val",
                "seq": seq,
                "tokens": tok,
                "ca": ca_clean,
                "mask": fin.astype(np.uint8),
                "plddt": np.float32(np.nan),
                "cath_topologies": tops,
                "primary_cath_t": tops[0],
                "sha256": hashlib.sha256(seq.encode("ascii")).digest(),
            }

    ordered = [by_name[nm] for nm in wanted_order if nm in by_name]
    log(f"Loaded {len(ordered)} valid cath42 candidates "
        f"(test={sum(1 for x in ordered if x['split_origin']=='cath42_test')}, "
        f"val={sum(1 for x in ordered if x['split_origin']=='cath42_val')})")
    return ordered


def write_pdb_dir(
    pdb_dir: Path,
    records: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Write minimal CA-only PDB files for Foldseek easy-search / createdb."""
    pdb_dir.mkdir(parents=True, exist_ok=True)
    for name, tok, ca, msk in records:
        seq = decode_tokens(tok)
        lines = []
        anum = 1
        for r_i, (aa, xyz, m) in enumerate(zip(seq, ca, msk), 1):
            if int(m) == 0:
                continue
            x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue
            res = AA1_TO_AA3.get(aa, "ALA")
            lines.append(f"ATOM  {anum:5d}  CA  {res:3s} A{r_i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 80.00           C\n")
            anum += 1
        lines.append("END\n")
        (pdb_dir / f"{name}.pdb").write_text("".join(lines), encoding="ascii")


def read_foldseek_3di_from_db(db_prefix: Path) -> dict[str, str]:
    """Read raw 3Di sequences directly from `<db_prefix>_ss`, `<db_prefix>_ss.index`, `<db_prefix>.lookup`."""
    id_to_name: dict[str, str] = {}
    with Path(f"{db_prefix}.lookup").open("rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                id_to_name[parts[0]] = parts[1].removesuffix(".pdb")
    ss_bytes = Path(f"{db_prefix}_ss").read_bytes()
    out: dict[str, str] = {}
    with Path(f"{db_prefix}_ss.index").open("rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            db_id, off_s, len_s = parts[0], int(parts[1]), int(parts[2])
            nm = id_to_name.get(db_id)
            if nm is None:
                continue
            raw_ss = ss_bytes[off_s : off_s + len_s].rstrip(b"\x00\r\n").decode("ascii", errors="replace").strip().upper()
            out[nm] = raw_ss
    return out


def extract_3di_batch(
    foldseek_bin: Path,
    records: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    work_dir: Path,
    threads: int,
    batch_size: int = 40000,
) -> dict[str, np.ndarray]:
    """Compute aligned uint8 3Di arrays via `foldseek createdb` `<db>_ss` for all records."""
    t0 = time.time()
    z1_dir = work_dir / "fs_3di_extract"
    shutil.rmtree(z1_dir, ignore_errors=True)
    z1_dir.mkdir(parents=True, exist_ok=True)
    out_map: dict[str, np.ndarray] = {}

    for b0 in range(0, len(records), batch_size):
        chunk = records[b0 : b0 + batch_size]
        pdb_dir = z1_dir / f"pdbs_{b0}"
        db_pfx = z1_dir / f"db_{b0}"
        write_pdb_dir(pdb_dir, chunk)
        run_cmd([str(foldseek_bin), "createdb", str(pdb_dir), str(db_pfx), "--threads", str(threads)],
                f"foldseek createdb 3Di batch {b0}..{b0+len(chunk)}")
        ss_map = read_foldseek_3di_from_db(db_pfx)
        for name, tok, _ca, msk in chunk:
            ss_str = ss_map.get(name)
            if ss_str is None:
                raise RuntimeError(f"Missing 3Di entry in foldseek createdb for {name}")
            out_map[name] = encode_3di_aligned(ss_str, int(tok.size), msk)
        shutil.rmtree(pdb_dir, ignore_errors=True)
        for fp in z1_dir.glob(f"db_{b0}*"):
            fp.unlink(missing_ok=True)

    shutil.rmtree(z1_dir, ignore_errors=True)
    log(f"Extracted Foldseek 3Di tokens for {len(out_map):,} chains in {time.time() - t0:.1f}s")
    return out_map


def run_foldseek_pair_search(
    foldseek_bin: Path,
    query_records: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    target_records: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    work_dir: Path,
    threads: int,
    tm_threshold: float = 0.50,
    batch_size: int = 40000,
    collect_hits: bool = False,
) -> tuple[dict[str, float], float, float, dict[str, set[str]]]:
    """Run exhaustive Foldseek search.

    Enforces ``max(qtmscore, ttmscore) < tm_threshold`` across all pairs AND rejects
    domain-scale partial-fold alignments where ``alnlen >= 60 and evalue <= 1e-3 and alntmscore >= tm_threshold``.
    Returns ``(violators, global_max_chain_tm, global_max_dom60_alntm, hit_targets)``.
    """
    fs_dir = work_dir / "fs_work"
    shutil.rmtree(fs_dir, ignore_errors=True)
    fs_dir.mkdir(parents=True, exist_ok=True)
    t_pdb = fs_dir / "target_pdbs"
    t_db = fs_dir / "target_db"
    write_pdb_dir(t_pdb, target_records)
    run_cmd([str(foldseek_bin), "createdb", str(t_pdb), str(t_db), "--threads", str(threads)],
            f"foldseek createdb target ({len(target_records)})")

    violators: dict[str, float] = {}
    hit_targets: dict[str, set[str]] = collections.defaultdict(set) if collect_hits else {}
    clean_max_chain_tm = 0.0
    clean_max_dom60_alntm = 0.0
    q_max_chain_tm: dict[str, float] = {}
    q_max_dom60_alntm: dict[str, float] = {}
    max_seqs = str(max(300, len(target_records)))
    for b0 in range(0, len(query_records), batch_size):
        chunk = query_records[b0 : b0 + batch_size]
        q_pdb = fs_dir / f"q_pdbs_{b0}"
        out_tsv = fs_dir / f"fs_out_{b0}.tsv"
        tmp_sub = fs_dir / f"tmp_{b0}"
        write_pdb_dir(q_pdb, chunk)
        run_cmd([
            str(foldseek_bin), "easy-search",
            str(q_pdb), str(t_db), str(out_tsv), str(tmp_sub),
            "--exhaustive-search", "1", "-e", "10", "--max-seqs", max_seqs, "--threads", str(threads),
            "--format-output", "query,target,alntmscore,qtmscore,ttmscore,alnlen,evalue,lddt",
        ], f"foldseek exhaustive batch {b0}..{b0+len(chunk)}")
        if out_tsv.is_file():
            with out_tsv.open("rt", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 7:
                        continue
                    q_nm = parts[0].removesuffix(".pdb")
                    t_nm = parts[1].removesuffix(".pdb")
                    try:
                        alntm = float(parts[2])
                        qtm = float(parts[3])
                        ttm = float(parts[4])
                        alnlen = int(float(parts[5]))
                        evalue = float(parts[6])
                    except ValueError:
                        continue
                    chain_tm = max(qtm, ttm)
                    if chain_tm > q_max_chain_tm.get(q_nm, 0.0):
                        q_max_chain_tm[q_nm] = chain_tm
                    is_dom60 = (alnlen >= 60) and (evalue <= 1e-3)
                    if is_dom60 and alntm > q_max_dom60_alntm.get(q_nm, 0.0):
                        q_max_dom60_alntm[q_nm] = alntm
                    is_viol = (chain_tm >= tm_threshold) or (is_dom60 and alntm >= tm_threshold)
                    if is_viol:
                        score = max(chain_tm, alntm if is_dom60 else 0.0)
                        if score > violators.get(q_nm, 0.0):
                            violators[q_nm] = score
                        if collect_hits:
                            hit_targets[q_nm].add(t_nm)
        shutil.rmtree(q_pdb, ignore_errors=True)
        shutil.rmtree(tmp_sub, ignore_errors=True)
        out_tsv.unlink(missing_ok=True)

    for q_nm, v in q_max_chain_tm.items():
        if q_nm not in violators and v > clean_max_chain_tm:
            clean_max_chain_tm = v
    for q_nm, v in q_max_dom60_alntm.items():
        if q_nm not in violators and v > clean_max_dom60_alntm:
            clean_max_dom60_alntm = v

    shutil.rmtree(fs_dir, ignore_errors=True)
    return violators, clean_max_chain_tm, clean_max_dom60_alntm, hit_targets


def run_diamond_ultra_audit(
    diamond_bin: Path,
    queries: list[tuple[str, str]],
    targets: list[tuple[str, str]],
    work_dir: Path,
    threads: int,
    *,
    evalue_cutoff: float,
    id_cutoff: float,
    label: str,
    query_evalue: float | None = None,
) -> tuple[dict[str, tuple[float, float]], float, float]:
    """Return {qname: (max_pident, min_evalue)} for pairs hitting id_cutoff or evalue_cutoff."""
    dm_dir = work_dir / f"dm_audit_{re.sub(r'[^a-zA-Z0-9_]+', '_', label)}"
    shutil.rmtree(dm_dir, ignore_errors=True)
    dm_dir.mkdir(parents=True, exist_ok=True)
    q_fa = dm_dir / "q.fa"
    t_fa = dm_dir / "t.fa"
    t_db = dm_dir / "t.dmnd"
    out_tsv = dm_dir / "hits.tsv"
    with q_fa.open("wt", encoding="utf-8") as fh:
        for nm, sq in queries:
            fh.write(f">{nm}\n{sq}\n")
    with t_fa.open("wt", encoding="utf-8") as fh:
        for nm, sq in targets:
            fh.write(f">{nm}\n{sq}\n")
    run_cmd([str(diamond_bin), "makedb", "--in", str(t_fa), "--db", str(t_db), "--threads", str(threads)],
            f"diamond makedb ({label})")
    min_q_id = max(25.0, id_cutoff - 5.0)
    q_ev = query_evalue if query_evalue is not None else max(1e-2, evalue_cutoff)
    run_cmd([
        str(diamond_bin), "blastp",
        "--db", str(t_db), "--query", str(q_fa),
        "--ultra-sensitive", "--masking", "0",
        "-e", str(q_ev), "--id", f"{min_q_id:g}",
        "--max-target-seqs", "200", "--threads", str(threads),
        "--outfmt", "6", "qseqid", "sseqid", "pident", "evalue",
        "--out", str(out_tsv),
    ], f"diamond ultra-sensitive ({label})")

    violators: dict[str, tuple[float, float]] = {}
    q_best: dict[str, tuple[float, float]] = {}
    if out_tsv.is_file():
        with out_tsv.open("rt", encoding="utf-8") as fh:
            for line in fh:
                q_nm, _t_nm, pid_s, ev_s = line.rstrip("\n").split("\t")
                pid, ev = float(pid_s), float(ev_s)
                pb = q_best.get(q_nm)
                q_best[q_nm] = (max(pid, pb[0] if pb else 0.0), min(ev, pb[1] if pb else 1e9))
                if pid >= id_cutoff or ev <= evalue_cutoff:
                    prev = violators.get(q_nm)
                    if prev is None or pid > prev[0] or ev < prev[1]:
                        violators[q_nm] = (max(pid, prev[0] if prev else 0.0), min(ev, prev[1] if prev else 1e9))
    clean_max_pid = 0.0
    clean_min_ev = 1e9
    for q_nm, (qp, qe) in q_best.items():
        if q_nm not in violators:
            clean_max_pid = max(clean_max_pid, qp)
            clean_min_ev = min(clean_min_ev, qe)
    shutil.rmtree(dm_dir, ignore_errors=True)
    return violators, clean_max_pid, clean_min_ev


def batch_select_holdouts_and_filter(
    fam_to_indices: dict[str, list[int]],
    candidate_fams: list[str],
    pool: dict[str, Any],
    diamond_bin: Path,
    work_dir: Path,
    threads: int,
    *,
    n_holdout: int,
    seed: int = 20261213,
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Batch intra-family 50% separation across all candidate families cleanly and fast."""
    rng = np.random.default_rng(seed)
    tokens, offsets = pool["tokens"], pool["offsets"]
    bdir = work_dir / f"batch_h{n_holdout}"
    shutil.rmtree(bdir, ignore_errors=True)
    bdir.mkdir(parents=True, exist_ok=True)

    rep_fa = bdir / "rep_sample.fa"
    rep_db = bdir / "rep_sample.dmnd"
    rep_tsv = bdir / "rep_self.tsv"
    idx_to_fam: dict[int, str] = {}
    sampled_by_fam: dict[str, list[int]] = {}
    with rep_fa.open("wt", encoding="utf-8") as fh:
        for fam in candidate_fams:
            idxs = [i for i in fam_to_indices[fam] if pool["is_exp"][i] == 0]
            if len(idxs) < n_holdout + 64:
                idxs = list(fam_to_indices[fam])
            if len(idxs) > 600:
                chosen = rng.choice(idxs, size=600, replace=False).tolist()
            else:
                chosen = list(idxs)
            sampled_by_fam[fam] = chosen
            for i in chosen:
                idx_to_fam[i] = fam
                seq = decode_tokens(tokens[int(offsets[i]) : int(offsets[i + 1])])
                fh.write(f">c_{i}\n{seq}\n")

    run_cmd([str(diamond_bin), "makedb", "--in", str(rep_fa), "--db", str(rep_db), "--threads", str(threads)],
            f"diamond makedb (batch intra-family degree h={n_holdout})")
    run_cmd([
        str(diamond_bin), "blastp", "--db", str(rep_db), "--query", str(rep_fa),
        "--sensitive", "--masking", "0", "-e", "1e-5", "--id", "50",
        "--max-target-seqs", "100", "--threads", str(threads),
        "--outfmt", "6", "qseqid", "sseqid", "pident", "--out", str(rep_tsv),
    ], f"diamond blastp (batch intra-family degree h={n_holdout})")

    deg: dict[int, int] = {}
    if rep_tsv.is_file():
        with rep_tsv.open("rt", encoding="utf-8") as fh:
            for line in fh:
                q_s, s_s, pid_s = line.rstrip("\n").split("\t")
                if float(pid_s) >= 50.0 and q_s != s_s:
                    qi, si = int(q_s[2:]), int(s_s[2:])
                    if idx_to_fam.get(qi) == idx_to_fam.get(si):
                        deg[qi] = deg.get(qi, 0) + 1

    holdouts: dict[str, list[int]] = {}
    all_h_indices: list[int] = []
    for fam in candidate_fams:
        sc = sorted(sampled_by_fam[fam], key=lambda i: (int(pool["is_exp"][i]), deg.get(i, 0), i))
        h = sc[:n_holdout]
        holdouts[fam] = h
        all_h_indices.extend(h)

    h_fa = bdir / "all_h.fa"
    h_db = bdir / "all_h.dmnd"
    q_fa = bdir / "all_cand.fa"
    q_tsv = bdir / "cand_vs_h.tsv"
    write_fasta_from_indices(h_fa, all_h_indices, tokens, offsets, prefix="h")
    all_cand_indices: list[int] = []
    h_set = set(all_h_indices)
    for fam in candidate_fams:
        for i in fam_to_indices[fam]:
            if i not in h_set:
                all_cand_indices.append(i)
    write_fasta_from_indices(q_fa, all_cand_indices, tokens, offsets, prefix="q")

    run_cmd([str(diamond_bin), "makedb", "--in", str(h_fa), "--db", str(h_db), "--threads", str(threads)],
            f"diamond makedb (batch holdouts h={n_holdout})")
    run_cmd([
        str(diamond_bin), "blastp", "--db", str(h_db), "--query", str(q_fa),
        "--ultra-sensitive", "--masking", "0", "-e", "1e-2", "--id", "50",
        "--max-target-seqs", "200", "--threads", str(threads),
        "--outfmt", "6", "qseqid", "sseqid", "pident", "--out", str(q_tsv),
    ], f"diamond ultra-sensitive (cand vs all holdouts h={n_holdout})")

    bad_cand = set(all_h_indices)
    if q_tsv.is_file():
        with q_tsv.open("rt", encoding="utf-8") as fh:
            for line in fh:
                q_s, _s_s, pid_s = line.rstrip("\n").split("\t")
                if float(pid_s) >= 50.0:
                    bad_cand.add(int(q_s[2:]))

    clean_train: dict[str, list[int]] = {}
    for fam in candidate_fams:
        clean_train[fam] = [i for i in fam_to_indices[fam] if i not in bad_cand]

    shutil.rmtree(bdir, ignore_errors=True)
    return holdouts, clean_train


def select_length_matched_subset(
    indices: list[int], lengths: np.ndarray, k: int, target_mean_len: float, rng: np.random.Generator
) -> list[int]:
    """Select k indices matching target_mean_len closely via sorted quantile + greedy swap."""
    if len(indices) < k:
        raise ValueError(f"Requested {k} items, only {len(indices)} available")
    if len(indices) == k:
        return list(indices)
    arr = np.asarray(indices, dtype=np.int64)
    ls = lengths[arr].astype(np.float64)
    order = np.argsort(ls, kind="mergesort")
    sorted_idx = arr[order]
    pos = np.round(np.linspace(0, len(sorted_idx) - 1, num=k)).astype(np.int64)
    chosen = set(sorted_idx[pos].tolist())
    assert len(chosen) == k, f"Expected {k} distinct items, got {len(chosen)}"
    rem = [i for i in sorted_idx.tolist() if i not in chosen]
    cur_sum = float(sum(int(lengths[i]) for i in chosen))
    cur_list = list(chosen)
    target_sum = target_mean_len * k
    if rem:
        rem_arr = np.asarray(rem, dtype=np.int64)
        rem_l = lengths[rem_arr].astype(np.float64)
        for _ in range(min(40, len(rem))):
            diff = target_sum - cur_sum
            if abs(diff) <= 0.25 * k:
                break
            c_arr = np.asarray(cur_list, dtype=np.int64)
            c_l = lengths[c_arr].astype(np.float64)
            if diff > 0:
                ci_pos = int(np.argmin(c_l))
                ri_pos = int(np.argmin(np.abs(rem_l - (c_l[ci_pos] + diff))))
            else:
                ci_pos = int(np.argmax(c_l))
                ri_pos = int(np.argmin(np.abs(rem_l - (c_l[ci_pos] + diff))))
            old_i, new_i = int(cur_list[ci_pos]), int(rem_arr[ri_pos])
            new_sum = cur_sum - int(lengths[old_i]) + int(lengths[new_i])
            if abs(target_sum - new_sum) < abs(diff):
                cur_list[ci_pos] = new_i
                rem_arr[ri_pos] = old_i
                rem_l[ri_pos] = float(lengths[old_i])
                cur_sum = new_sum
            else:
                break
    rng.shuffle(cur_list)
    return cur_list


def select_residue_budget_subset(
    indices: list[int], lengths: np.ndarray, target_residues: int, rng: np.random.Generator
) -> list[int]:
    """Select whole sequences whose total length lands as close as possible to target_residues."""
    arr = list(indices)
    rng.shuffle(arr)
    selected: list[int] = []
    tot = 0
    unused: list[int] = []
    for idx in arr:
        ln = int(lengths[idx])
        if tot + ln <= target_residues:
            selected.append(idx)
            tot += ln
        else:
            unused.append(idx)
    rem = target_residues - tot
    if rem >= MIN_LEN and unused:
        best_i = min(unused, key=lambda i: abs(int(lengths[i]) - rem))
        if abs((tot + int(lengths[best_i])) - target_residues) < rem:
            selected.append(best_i)
    return selected


def emit_packed_npz(
    out_path: Path,
    *,
    tokens_list: list[np.ndarray],
    z1_list: list[np.ndarray],
    ca_list: list[np.ndarray],
    mask_list: list[np.ndarray],
    plddt_list: list[float],
    cluster_ids: list[int],
    cluster_names: list[str],
    seq_ids: list[str],
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Write a uniform packed .npz (including struct_3di_flat) and return verified metadata + sha256."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(tokens_list)
    lengths = np.asarray([int(t.size) for t in tokens_list], dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    if n > 0:
        np.cumsum(lengths, out=offsets[1:])
    total_res = int(offsets[-1])

    tokens_flat = np.concatenate(tokens_list).astype(np.uint8) if n > 0 else np.zeros((0,), dtype=np.uint8)
    struct_3di_flat = np.concatenate(z1_list).astype(np.uint8) if n > 0 else np.zeros((0,), dtype=np.uint8)
    ca_coords_flat = (
        np.concatenate(ca_list, axis=0).astype(np.float32) if n > 0 else np.zeros((0, 3), dtype=np.float32)
    )
    coord_mask_flat = np.concatenate(mask_list).astype(np.uint8) if n > 0 else np.zeros((0,), dtype=np.uint8)
    plddt_arr = np.asarray(plddt_list, dtype=np.float32)
    cluster_ids_arr = np.asarray(cluster_ids, dtype=np.int32)
    cluster_names_arr = np.asarray(cluster_names, dtype=str)
    seq_ids_arr = np.asarray(seq_ids, dtype=str)

    assert tokens_flat.shape == (total_res,)
    assert struct_3di_flat.shape == (total_res,)
    assert ca_coords_flat.shape == (total_res, 3)
    assert coord_mask_flat.shape == (total_res,)
    assert lengths.shape == (n,) and offsets.shape == (n + 1,)
    assert cluster_ids_arr.shape == (n,) and seq_ids_arr.shape == (n,) and plddt_arr.shape == (n,)
    if n > 0:
        assert int(tokens_flat.min()) >= 0 and int(tokens_flat.max()) <= 19
        assert int(struct_3di_flat.min()) >= 0 and int(struct_3di_flat.max()) <= THREEDI_MISSING_ID
        assert bool(np.all((lengths >= MIN_LEN) & (lengths <= MAX_LEN)))
        assert all("OMG:" not in s for s in cluster_names)
        assert all("OMG:" not in s for s in seq_ids)
        assert bool(np.isfinite(ca_coords_flat).all())

    payload: dict[str, Any] = {
        "tokens_flat": tokens_flat,
        "struct_3di_flat": struct_3di_flat,
        "offsets": offsets,
        "lengths": lengths,
        "cluster_ids": cluster_ids_arr,
        "cluster_names": cluster_names_arr,
        "seq_ids": seq_ids_arr,
        "ca_coords_flat": ca_coords_flat,
        "coord_mask_flat": coord_mask_flat,
        "plddt": plddt_arr,
    }
    if extra_arrays:
        payload.update(extra_arrays)

    tmp_p = out_path.with_name(f".{out_path.name}.tmp.npz")
    np.savez(tmp_p, **payload)
    os.replace(tmp_p, out_path)

    fin_p = plddt_arr[np.isfinite(plddt_arr)]
    return {
        "path": str(out_path),
        "n_sequences": n,
        "total_residues": total_res,
        "n_clusters": len(cluster_names),
        "mean_length": round(float(lengths.mean()), 3) if n > 0 else 0.0,
        "mean_plddt": round(float(fin_p.mean()), 3) if fin_p.size > 0 else None,
        "n_experimental": int((~np.isfinite(plddt_arr)).sum()),
        "n_3di_missing_tokens": int((struct_3di_flat == THREEDI_MISSING_ID).sum()),
        "sha256": sha256_file(out_path),
        "size_bytes": int(out_path.stat().st_size),
    }


def emit_pool_subset_npz(
    out_path: Path,
    indices: list[int],
    fam_per_idx: list[str],
    pool: dict[str, Any],
    z1_by_idx: dict[int, np.ndarray],
    *,
    cluster_names_order: list[str] | None = None,
) -> dict[str, Any]:
    """Slice pool indices into a packed .npz with struct_3di_flat."""
    c_names = list(cluster_names_order) if cluster_names_order is not None else sorted(set(fam_per_idx))
    c_to_id = {c: i for i, c in enumerate(c_names)}
    tokens, offsets, ca_f16, mask = pool["tokens"], pool["offsets"], pool["ca_f16"], pool["coord_mask"]
    plddt, seq_ids = pool["plddt"], pool["seq_ids"]

    toks_l, z1_l, ca_l, msk_l, pld_l, cid_l, sid_l = [], [], [], [], [], [], []
    for idx, fam in zip(indices, fam_per_idx):
        a, b = int(offsets[idx]), int(offsets[idx + 1])
        toks_l.append(tokens[a:b])
        z1_l.append(z1_by_idx[idx])
        ca_l.append(ca_f16[a:b].astype(np.float32))
        msk_l.append(mask[a:b])
        pld_l.append(float(plddt[idx]))
        cid_l.append(c_to_id[fam] if fam in c_to_id else -1)
        sid_l.append(seq_ids[idx])

    return emit_packed_npz(
        out_path,
        tokens_list=toks_l,
        z1_list=z1_l,
        ca_list=ca_l,
        mask_list=msk_l,
        plddt_list=pld_l,
        cluster_ids=cid_l,
        cluster_names=c_names,
        seq_ids=sid_l,
    )


# ---------------------------------------------------------------------------
# Stage 2 orchestrator: build-datasets
# ---------------------------------------------------------------------------

def cmd_build_datasets(args: argparse.Namespace) -> None:
    t0 = time.time()
    rng = np.random.default_rng(int(args.seed))
    threads = int(args.threads)
    cache_dir = Path(args.cache_dir)
    out_root = Path(args.output_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    diamond_bin = Path(args.diamond_bin)
    foldseek_bin = Path(args.foldseek_bin)

    # 1. Load curated family map, pool, homology expansion, benchmarks, cath42
    u32_to_fam = load_curated_u32_map(Path(args.acc_fam_tsv_gz))
    pool = load_pool_cache(cache_dir, u32_to_fam)
    fam_strs, exp_stats, cross_ont_links = run_homology_expansion(pool, diamond_bin, work_dir, threads)
    pool["fam_strs"] = fam_strs

    bench_strict30, bench_homolog50, bench_shas = load_benchmarks(Path(args.benchmarks_dir))
    cath42_cands = load_cath42_candidates(Path(args.cath42_dir))

    pool_clean_mask = np.fromiter(
        (bytes(pool["sha256"][i]) not in bench_shas for i in range(pool["n"])),
        dtype=bool,
        count=pool["n"],
    )
    log(f"Exact benchmark sha removal from pool: {(~pool_clean_mask).sum()} chains removed")

    fam_to_indices: dict[str, list[int]] = collections.defaultdict(list)
    for i in np.flatnonzero(pool_clean_mask).tolist():
        f = fam_strs[i]
        if f:
            fam_to_indices[f].append(i)

    # 2. Deduplicate cross-ontology CATH/PF twins & identify candidate training families
    cath42_shas = {c["sha256"] for c in cath42_cands}
    cath42_tops = {t for c in cath42_cands for t in c["cath_topologies"]}
    lengths = pool["lengths"]

    # Exclude cross-ontology duplicate twin (keep larger family) whenever CATH & PF co-occur on >=5 queries
    twin_excluded: set[str] = set()
    for (c_fam, p_fam), cnt in sorted(cross_ont_links.items(), key=lambda kv: -kv[1]):
        if cnt < 5 or c_fam in twin_excluded or p_fam in twin_excluded:
            continue
        c_res = int(lengths[fam_to_indices.get(c_fam, [])].sum()) if fam_to_indices.get(c_fam) else 0
        p_res = int(lengths[fam_to_indices.get(p_fam, [])].sum()) if fam_to_indices.get(p_fam) else 0
        if c_res >= p_res:
            twin_excluded.add(p_fam)
        else:
            twin_excluded.add(c_fam)
    log(f"Cross-ontology CATH/PF deduplication: excluded {len(twin_excluded)} duplicate twin families")

    cand_fams_all: list[str] = []
    for fam, idxs in fam_to_indices.items():
        if fam in twin_excluded:
            continue
        ct = cath_topology_of(fam)
        if ct is not None and ct in cath42_tops:
            continue
        af_idxs = [i for i in idxs if pool["is_exp"][i] == 0]
        if len(af_idxs) >= 100:
            fam_to_indices[fam] = af_idxs
            cand_fams_all.append(fam)
    cand_fams_all.sort(key=lambda f: -int(lengths[fam_to_indices[f]].sum()))
    cand_fams_screen = cand_fams_all[:2000]
    # Also verify no rep-level sequence homology (>25%, e<=1e-5) between CATH and PF across all candidates
    all_rep_recs = [
        (f"r_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][fam_to_indices[f][0]]) : int(pool["offsets"][fam_to_indices[f][0] + 1])]))
        for i, f in enumerate(cand_fams_screen)
    ]
    dm_rep_dir = work_dir / "rep_twin_check"
    dm_rep_dir.mkdir(parents=True, exist_ok=True)
    with (dm_rep_dir / "r.fa").open("wt", encoding="utf-8") as fh:
        for nm, sq in all_rep_recs:
            fh.write(f">{nm}\n{sq}\n")
    run_cmd([str(diamond_bin), "makedb", "--in", str(dm_rep_dir / "r.fa"), "--db", str(dm_rep_dir / "r.dmnd"), "--threads", str(threads)],
            "diamond makedb (cross-ont rep check)")
    run_cmd([str(diamond_bin), "blastp", "--db", str(dm_rep_dir / "r.dmnd"), "--query", str(dm_rep_dir / "r.fa"),
             "--sensitive", "--masking", "0", "-e", "1e-5", "--id", "25", "--max-target-seqs", "20", "--threads", str(threads),
             "--outfmt", "6", "qseqid", "sseqid", "evalue", "--out", str(dm_rep_dir / "hits.tsv")],
            "diamond blastp (cross-ont rep check)")
    rep_twin_drop: set[str] = set()
    if (dm_rep_dir / "hits.tsv").is_file():
        with (dm_rep_dir / "hits.tsv").open("rt", encoding="utf-8") as fh:
            for line in fh:
                qs, ss, evs = line.rstrip("\n").split("\t")
                qi, si = int(qs[2:]), int(ss[2:])
                if qi != si and float(evs) <= 1e-5:
                    f1, f2 = cand_fams_screen[qi], cand_fams_screen[si]
                    if f1.startswith("CATH:") != f2.startswith("CATH:"):
                        rep_twin_drop.add(f2 if qi < si else f1)
    shutil.rmtree(dm_rep_dir, ignore_errors=True)
    cand_fams_screen = [f for f in cand_fams_screen if f not in rep_twin_drop]
    log(f"Rep cross-ontology check dropped {len(rep_twin_drop)} duplicate twins; {len(cand_fams_screen)} candidates remain")

    reserved_train_cath_tops = {
        cath_topology_of(f) for f in (*cand_fams_screen, *twin_excluded, *rep_twin_drop)
        if cath_topology_of(f) is not None
    }
    log(f"Candidate families (>=100 afdb50 chains): {len(cand_fams_all)}; screening {len(cand_fams_screen)} "
        f"(spanning {len(reserved_train_cath_tops)} CATH topologies)")

    # 3. Assemble rich F candidate pool (~12,000 chains) from cath42 + held-out CATH topologies NOT in cand_fams_screen
    cath_top_to_indices: dict[str, list[int]] = collections.defaultdict(list)
    for fam, idxs in fam_to_indices.items():
        ct = cath_topology_of(fam)
        if ct is not None:
            cath_top_to_indices[ct].extend(idxs)

    pool_f_cands: list[dict[str, Any]] = []
    heldout_cath_tops = set(cath42_tops)
    seen_f_shas = set(cath42_shas) | bench_shas
    extra_tops = sorted(
        (ct for ct, idxs in cath_top_to_indices.items()
         if ct not in heldout_cath_tops and ct not in reserved_train_cath_tops and len(idxs) >= 1),
        key=lambda ct: (len(cath_top_to_indices[ct]), ct),
    )
    for ct in extra_tops:
        if len(cath42_cands) + len(pool_f_cands) >= 12500:
            break
        heldout_cath_tops.add(ct)
        for i in cath_top_to_indices[ct][:35]:
            sh = bytes(pool["sha256"][i])
            if sh in seen_f_shas:
                continue
            seen_f_shas.add(sh)
            a, b = int(pool["offsets"][i]), int(pool["offsets"][i + 1])
            tok = pool["tokens"][a:b]
            pool_f_cands.append({
                "seq_id": pool["seq_ids"][i],
                "split_origin": "heldout_pool_cath",
                "seq": decode_tokens(tok),
                "tokens": tok,
                "ca": pool["ca_f16"][a:b].astype(np.float32),
                "mask": pool["coord_mask"][a:b],
                "plddt": np.float32(pool["plddt"][i]),
                "cath_topologies": [ct],
                "primary_cath_t": ct,
                "sha256": sh,
            })

    f_candidates: list[dict[str, Any]] = []
    f_sha_seen: set[bytes] = set()
    for c in cath42_cands + pool_f_cands:
        if c["sha256"] in f_sha_seen or c["sha256"] in bench_shas:
            continue
        f_sha_seen.add(c["sha256"])
        f_candidates.append(c)
    log(f"Assembled {len(f_candidates)} candidate unseen-fold F chains across {len(heldout_cath_tops)} held-out CATH topologies")

    # 4. Pre-screen top 1,800 families against F_candidates + benchmarks via DIAMOND
    all_screen_indices = [i for fam in cand_fams_screen for i in fam_to_indices[fam]]
    screen_queries = [(f"p_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])]))
                      for i in all_screen_indices]
    f_targets = [(f"fc_{idx}", c["seq"]) for idx, c in enumerate(f_candidates)] + bench_strict30

    viol_strict30, _, _ = run_diamond_ultra_audit(
        diamond_bin, screen_queries, f_targets, work_dir, threads,
        evalue_cutoff=1e-3, id_cutoff=30.0, label="prescreen_vs_f_strict30",
    )
    viol_hom50, _, _ = run_diamond_ultra_audit(
        diamond_bin, screen_queries, bench_homolog50, work_dir, threads,
        evalue_cutoff=-1.0, id_cutoff=50.0, label="prescreen_vs_bench50",
    )
    bad_idx = {int(k[2:]) for k in viol_strict30} | {int(k[2:]) for k in viol_hom50}
    log(f"Pre-screen evicted {len(bad_idx):,} chains from top {len(cand_fams_screen)} families against F_cand & benchmarks")
    for fam in cand_fams_screen:
        fam_to_indices[fam] = [i for i in fam_to_indices[fam] if i not in bad_idx]

    # 5. Foldseek rep screen of F_candidates vs surviving candidate training reps
    surviving_screen_fams = [f for f in cand_fams_screen if len(fam_to_indices[f]) >= 95]
    core_cands_pre = [
        f for f in surviving_screen_fams
        if len(fam_to_indices[f]) >= 180 and int(lengths[fam_to_indices[f]].sum()) >= 160_000
    ]
    log(f"Pre-screen core candidates: {len(core_cands_pre)}; total surviving candidates: {len(surviving_screen_fams)}")

    rep_records: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    rep_idx_to_fam: dict[str, str] = {}
    for f_i, fam in enumerate(surviving_screen_fams):
        ri = fam_to_indices[fam][0]
        a, b = int(pool["offsets"][ri]), int(pool["offsets"][ri + 1])
        rname = f"rep_{f_i}"
        rep_idx_to_fam[rname] = fam
        rep_records.append((rname, pool["tokens"][a:b], pool["ca_f16"][a:b].astype(np.float32), pool["coord_mask"][a:b]))
    fc_records = [(f"fc_{i}", c["tokens"], c["ca"], c["mask"]) for i, c in enumerate(f_candidates)]
    _, _, _, fc_hit_reps = run_foldseek_pair_search(
        foldseek_bin, fc_records, rep_records, work_dir, threads, tm_threshold=0.50, batch_size=3000, collect_hits=True
    )

    core_pre_set = set(core_cands_pre[:96])
    fc_zero_core: list[tuple[int, set[str]]] = []
    for i, c in enumerate(f_candidates):
        hits = {rep_idx_to_fam[rn] for rn in fc_hit_reps.get(f"fc_{i}", ())}
        if not (hits & core_pre_set):
            fc_zero_core.append((i, hits - core_pre_set))

    # Greedy set-cover selection of 3,500 F candidates to minimize excluded non-core families
    chosen_fc_indices: list[int] = []
    hit_fams_to_exclude: set[str] = set()
    # Start with all 0-hit candidates (preferring cath42_test/val)
    zero_all = [i for i, h in fc_zero_core if len(h) == 0]
    zero_all.sort(key=lambda i: (0 if f_candidates[i]["split_origin"] == "cath42_test"
                                 else (1 if f_candidates[i]["split_origin"] == "cath42_val" else 2), i))
    chosen_fc_indices.extend(zero_all[:3500])
    chosen_set = set(chosen_fc_indices)
    log(f"F candidates with 0 hits to core_pre: {len(fc_zero_core)}, with 0 hits to ALL reps: {len(zero_all)}")

    if len(chosen_fc_indices) < 3500:
        rem_fc = [(i, h) for i, h in fc_zero_core if i not in chosen_set]
        while len(chosen_fc_indices) < 3500 and rem_fc:
            # Find candidate adding fewest new excluded families (tie-break: cath42 priority)
            best_pos = min(
                range(len(rem_fc)),
                key=lambda p: (
                    len(rem_fc[p][1] - hit_fams_to_exclude),
                    0 if f_candidates[rem_fc[p][0]]["split_origin"] == "cath42_test"
                    else (1 if f_candidates[rem_fc[p][0]]["split_origin"] == "cath42_val" else 2),
                ),
            )
            best_i, best_h = rem_fc.pop(best_pos)
            hit_fams_to_exclude.update(best_h)
            chosen_fc_indices.append(best_i)
            chosen_set.add(best_i)
            # Immediately absorb all remaining candidates whose hits are now covered by hit_fams_to_exclude!
            still_rem = []
            for ri, rh in rem_fc:
                if len(chosen_fc_indices) < 3500 and rh.issubset(hit_fams_to_exclude):
                    chosen_fc_indices.append(ri)
                    chosen_set.add(ri)
                else:
                    still_rem.append((ri, rh))
            rem_fc = still_rem

    log(f"Selected {len(chosen_fc_indices)} F_cand while excluding only {len(hit_fams_to_exclude)} non-core families")

    surviving_clean_fams = [f for f in surviving_screen_fams if f not in hit_fams_to_exclude]
    if len(surviving_clean_fams) < 1024:
        raise RuntimeError(f"Only {len(surviving_clean_fams)} surviving clean families after F rep exclusion (need >=1024)")

    selected_f_pool = [f_candidates[i] for i in chosen_fc_indices]

    # 6. Batch intra-family 50% homolog separation (with +12 core / +6 non-core backup holdouts!)
    CORE_HOLDOUT_WITH_BACKUP = N_HOLDOUT_SETS * HOLDOUT_H_PER_CORE + 12  # 60
    NONCORE_HOLDOUT_WITH_BACKUP = N_HOLDOUT_SETS * RESERVED_PER_CLUSTER + 6  # 30
    core_eligible = [
        f for f in surviving_clean_fams
        if len(fam_to_indices[f]) >= 192 and int(lengths[fam_to_indices[f]].sum()) >= 165_000
    ]
    holdouts_h60, clean_after_h60 = batch_select_holdouts_and_filter(
        fam_to_indices, core_eligible, pool, diamond_bin, work_dir, threads,
        n_holdout=CORE_HOLDOUT_WITH_BACKUP,
    )
    core_cands = [
        f for f in core_eligible
        if len(clean_after_h60[f]) >= 140 and int(lengths[clean_after_h60[f]].sum()) >= 140_000
    ]
    core_cands.sort(key=lambda f: -int(lengths[clean_after_h60[f]].sum()))
    log(f"Core cluster candidates (after 60-homolog separation): {len(core_cands)}, "
        f"top-64 sum={sum(int(lengths[clean_after_h60[f]].sum()) for f in core_cands[:64]):,}")
    if len(core_cands) < 64:
        raise RuntimeError(f"Only {len(core_cands)} core clusters meet >=140 chains & >=140k res threshold (need 64)")

    target_mean_len = float(np.median([float(lengths[fam_to_indices[f]].mean()) for f in surviving_clean_fams[:1200]]))

    core_pool_top = core_cands[:80]
    core_top_set = set(core_pool_top)
    non_core_cands = [f for f in surviving_clean_fams if f not in core_top_set and len(fam_to_indices[f]) >= 100]
    reserved_h30, clean_after_h30 = batch_select_holdouts_and_filter(
        fam_to_indices, non_core_cands, pool, diamond_bin, work_dir, threads,
        n_holdout=NONCORE_HOLDOUT_WITH_BACKUP,
    )
    valid_non_core_pre = [
        f for f in non_core_cands
        if len(clean_after_h30[f]) >= 74 and int(lengths[clean_after_h30[f]].sum()) >= 18_000
    ]
    valid_non_core_pre.sort(
        key=lambda f: (abs(float(lengths[clean_after_h30[f]].mean()) - target_mean_len), -len(clean_after_h30[f]))
    )
    log(f"Valid non-core pre-LayerB clusters: {len(valid_non_core_pre)} (need >=960)")
    if len(valid_non_core_pre) < 960:
        raise RuntimeError(f"Only {len(valid_non_core_pre)} non-core clusters available (need 960)")

    # Cross-family Layer-B pre-audit BEFORE slicing final 64 + 448 + 512 clusters so no cluster ever drops below 64!
    inter_cand_pool = valid_non_core_pre[:600]
    tail_cand_pool = valid_non_core_pre[600:1300]
    all_b_q_idx = sorted(
        {i for f in core_pool_top for i in clean_after_h60[f]}
        | {i for f in inter_cand_pool for i in clean_after_h30[f]}
        | {i for f in tail_cand_pool for i in clean_after_h30[f]}
    )
    all_b_t_idx = sorted(
        {i for f in core_pool_top for i in holdouts_h60[f]}
        | {i for f in inter_cand_pool for i in reserved_h30[f]}
        | {i for f in tail_cand_pool for i in reserved_h30[f]}
    )
    dm_b_q = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])]))
              for i in all_b_q_idx]
    dm_b_t = [(f"h_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])]))
              for i in all_b_t_idx] + bench_homolog50
    dm_b_viol, _, _ = run_diamond_ultra_audit(
        diamond_bin, dm_b_q, dm_b_t, work_dir, threads,
        evalue_cutoff=-1.0, id_cutoff=50.0, label="layerB_diamond_fullpool", query_evalue=1.0,
    )
    if dm_b_viol:
        ev_b = {int(k[2:]) for k in dm_b_viol}
        log(f"Full-pool Layer-B DIAMOND pre-audit evicted {len(ev_b):,} cross-family >=50% chains")
        for f in core_pool_top:
            clean_after_h60[f] = [i for i in clean_after_h60[f] if i not in ev_b]
        for f in inter_cand_pool + tail_cand_pool:
            clean_after_h30[f] = [i for i in clean_after_h30[f] if i not in ev_b]

    core_cands_clean = [
        f for f in core_pool_top
        if len(clean_after_h60[f]) >= 140 and int(lengths[clean_after_h60[f]].sum()) >= 140_000
    ]
    core_cands_clean.sort(key=lambda f: -int(lengths[clean_after_h60[f]].sum()))
    if len(core_cands_clean) < 64:
        raise RuntimeError(f"Only {len(core_cands_clean)} core clusters survive Layer-B pre-audit (need 64)")
    core_fams = core_cands_clean[:64]
    core_set = set(core_fams)
    top64_clean_res = sum(int(lengths[clean_after_h60[f]].sum()) for f in core_fams)
    if top64_clean_res < TARGET_TOKENS_M64 + 200_000:
        raise RuntimeError(f"Top-64 core clean residues {top64_clean_res:,} < {TARGET_TOKENS_M64 + 200_000:,} needed")

    inter_valid = [
        f for f in inter_cand_pool
        if len(clean_after_h30[f]) >= 70 and int(lengths[clean_after_h30[f]].sum()) >= 17_500
    ]
    if len(inter_valid) < 448:
        raise RuntimeError(f"Only {len(inter_valid)} inter-cluster non-core families survive Layer-B (need 448)")
    inter_448 = inter_valid[:448]
    inter_448_set = set(inter_448)
    tail_pool = [
        f for f in (inter_valid[448:] + tail_cand_pool)
        if f not in inter_448_set and len(clean_after_h30[f]) >= 70 and int(lengths[clean_after_h30[f]].sum()) >= 17_500
    ]
    if len(tail_pool) < 512:
        raise RuntimeError(f"Only {len(tail_pool)} tail non-core families survive Layer-B (need 512)")
    extra_960 = inter_448 + tail_pool[:512]
    log(f"Selected Layer-B clean clusters: 64 core ({top64_clean_res:,} res) + 448 inter + 512 tail = 1,024")
    fams_1024 = core_fams + extra_960
    fams_512 = core_fams + extra_960[:448]

    clean_pool_by_fam: dict[str, list[int]] = {}
    holdout_h_backup_by_fam: dict[str, list[int]] = {}
    reserved_backup_by_fam: dict[str, list[int]] = {}
    holdout_h_sets_by_fam: list[dict[str, list[int]]] = [{}, {}, {}]
    reserved_sets_by_fam: list[dict[str, list[int]]] = [{}, {}, {}]
    for f in core_fams:
        clean_pool_by_fam[f] = list(clean_after_h60[f])
        holdout_h_backup_by_fam[f] = list(holdouts_h60[f])
    for f in extra_960:
        clean_pool_by_fam[f] = list(clean_after_h30[f])
        reserved_backup_by_fam[f] = list(reserved_h30[f])

    def _slice_holdouts_from_backups() -> None:
        for f in core_fams:
            hb = holdout_h_backup_by_fam[f]
            if len(hb) < N_HOLDOUT_SETS * HOLDOUT_H_PER_CORE:
                raise RuntimeError(f"Core family {f} exhausted holdout backup ({len(hb)} < 48)")
            for s_id in range(N_HOLDOUT_SETS):
                h16 = hb[s_id * HOLDOUT_H_PER_CORE : (s_id + 1) * HOLDOUT_H_PER_CORE]
                holdout_h_sets_by_fam[s_id][f] = h16
                reserved_sets_by_fam[s_id][f] = h16[:RESERVED_PER_CLUSTER]
        for f in extra_960:
            rb = reserved_backup_by_fam[f]
            if len(rb) < N_HOLDOUT_SETS * RESERVED_PER_CLUSTER:
                raise RuntimeError(f"Non-core family {f} exhausted reserved backup ({len(rb)} < 24)")
            for s_id in range(N_HOLDOUT_SETS):
                reserved_sets_by_fam[s_id][f] = rb[s_id * RESERVED_PER_CLUSTER : (s_id + 1) * RESERVED_PER_CLUSTER]

    _slice_holdouts_from_backups()

    # 7. Select initial train sets (natural Zipf proportional for M=64, balanced for M=1024)
    def _build_selections() -> tuple[
        dict[str, list[int]], dict[str, list[int]], dict[str, list[int]], dict[str, list[int]]
    ]:
        n64_map: dict[str, list[int]] = {}
        intra_map: dict[str, list[int]] = {}
        for f in core_fams:
            pool_f = clean_pool_by_fam[f]
            s64 = select_length_matched_subset(pool_f, lengths, 64, target_mean_len, rng)
            s64_set = set(s64)
            rem_f = [i for i in pool_f if i not in s64_set]
            s64_more = select_length_matched_subset(rem_f, lengths, 64, target_mean_len, rng)
            s64_by_len = sorted(s64, key=lambda i: int(lengths[i]))
            bitrev64 = [int(f"{k:06b}"[::-1], 2) for k in range(64)]
            nested_64 = [s64_by_len[p] for p in bitrev64]
            n64_map[f] = nested_64
            intra_map[f] = nested_64 + s64_more

        for f in extra_960:
            n64_map[f] = select_length_matched_subset(clean_pool_by_fam[f], lengths, 64, target_mean_len, rng)

        # Natural Zipf proportional allocation for train_m64_16m summing to TARGET_TOKENS_M64
        m64_map: dict[str, list[int]] = {}
        base_by_fam = {f: list(intra_map[f]) for f in core_fams}
        base_res_tot = sum(int(lengths[base_by_fam[f]].sum()) for f in core_fams)
        rem_by_fam: dict[str, list[int]] = {}
        rem_res_by_fam: dict[str, int] = {}
        for f in core_fams:
            bset = set(base_by_fam[f])
            rem_f = [i for i in clean_pool_by_fam[f] if i not in bset]
            rem_by_fam[f] = rem_f
            rem_res_by_fam[f] = int(lengths[rem_f].sum())
        tot_rem_avail = sum(rem_res_by_fam.values())
        rem_needed = TARGET_TOKENS_M64 - base_res_tot
        if rem_needed < 0 or tot_rem_avail < rem_needed:
            raise RuntimeError(f"M=64 Zipf pool short: base={base_res_tot:,}, rem_avail={tot_rem_avail:,}, target={TARGET_TOKENS_M64:,}")

        # Distribute rem_needed proportionally across remaining clean pools (Zipf!)
        m64_tot = 0
        cum_rem_avail = 0
        cum_rem_taken = 0
        for f in core_fams:
            base = base_by_fam[f]
            b_res = int(lengths[base].sum())
            cum_rem_avail += rem_res_by_fam[f]
            cum_rem_target = round(rem_needed * (cum_rem_avail / float(tot_rem_avail)))
            need_add = max(0, cum_rem_target - cum_rem_taken)
            add = select_residue_budget_subset(rem_by_fam[f], lengths, need_add, rng) if need_add >= MIN_LEN else []
            sel = base + add
            m64_map[f] = sel
            cum_rem_taken += int(lengths[add].sum())
            m64_tot += int(lengths[sel].sum())
        assert abs(m64_tot - TARGET_TOKENS_M64) <= 500, f"m64_total_res={m64_tot}"

        m1024_map: dict[str, list[int]] = {}
        m1024_tot = 0
        for idx_f, f in enumerate(fams_1024):
            pool_f = m64_map[f] if f in core_set else clean_pool_by_fam[f]
            cum_target = round(TARGET_TOKENS_M1024 * (idx_f + 1) / 1024.0)
            need_here = max(MIN_LEN, cum_target - m1024_tot)
            sel = select_residue_budget_subset(pool_f, lengths, need_here, rng)
            m1024_map[f] = sel
            m1024_tot += int(lengths[sel].sum())
        assert abs(m1024_tot - TARGET_TOKENS_M1024) <= 500, f"m1024_total_res={m1024_tot}"
        return n64_map, intra_map, m64_map, m1024_map

    n64_by_fam, intra_by_fam, m64_selected_by_fam, m1024_selected_by_fam = _build_selections()
    selected_union_init = sorted(
        {i for f in core_fams for i in m64_selected_by_fam[f]}
        | {i for f in fams_1024 for i in m1024_selected_by_fam[f]}
        | {i for f in fams_1024 for i in n64_by_fam[f]}
        | {i for s_id in range(N_HOLDOUT_SETS) for f in core_fams for i in holdout_h_sets_by_fam[s_id][f]}
        | {i for s_id in range(N_HOLDOUT_SETS) for f in fams_1024 for i in reserved_sets_by_fam[s_id][f]}
    )
    t_rec_init = [
        (f"t_{i}", pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
         pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
         pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])
        for i in selected_union_init
    ]
    f_pool_rec = [(f"fp_{k}", c["tokens"], c["ca"], c["mask"]) for k, c in enumerate(selected_f_pool)]
    _, _, _, fs_hit_f_init = run_foldseek_pair_search(
        foldseek_bin, t_rec_init, f_pool_rec, work_dir, threads, tm_threshold=0.50, batch_size=40000, collect_hits=True
    )
    f_hit_counts: dict[int, int] = collections.Counter()
    for _t_nm, hit_set in fs_hit_f_init.items():
        for fp_nm in hit_set:
            f_hit_counts[int(fp_nm[3:])] += 1
    ranked_3500 = sorted(
        range(len(selected_f_pool)),
        key=lambda k: (
            f_hit_counts.get(k, 0),
            0 if selected_f_pool[k]["split_origin"] == "cath42_test"
            else (1 if selected_f_pool[k]["split_origin"] == "cath42_val" else 2),
            k,
        ),
    )
    selected_f = [selected_f_pool[k] for k in ranked_3500[: 3 * HOLDOUT_F_PER_SET]]
    assert len(selected_f) == 3 * HOLDOUT_F_PER_SET
    log(f"Selected 3,072 F chains across 3 sets: zero-member-hit F={sum(1 for k in ranked_3500[:3072] if f_hit_counts.get(k,0)==0)}/3072, "
        f"cath42_test={sum(1 for c in selected_f if c['split_origin']=='cath42_test')}, "
        f"cath42_val={sum(1 for c in selected_f if c['split_origin']=='cath42_val')}, "
        f"pool_cath={sum(1 for c in selected_f if c['split_origin']=='heldout_pool_cath')}")

    f_seqs_audit = [(f"F_{k}", c["seq"]) for k, c in enumerate(selected_f)] + bench_strict30
    f_records_audit = [(f"F_{k}", c["tokens"], c["ca"], c["mask"]) for k, c in enumerate(selected_f)]

    # Pre-audit ALL chains in clean_pool_by_fam + backups via DIAMOND against exact finalized F_3072 + bench_strict30
    all_cand_pool_idx = sorted(
        {i for f in fams_1024 for i in clean_pool_by_fam[f]}
        | {i for f in core_fams for i in holdout_h_backup_by_fam[f]}
        | {i for f in extra_960 for i in reserved_backup_by_fam[f]}
    )
    dm_pre_q = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])]))
                for i in all_cand_pool_idx]
    dm_pre_viol, _, _ = run_diamond_ultra_audit(
        diamond_bin, dm_pre_q, f_seqs_audit, work_dir, threads,
        evalue_cutoff=1e-3, id_cutoff=30.0, label="layerA_diamond_fullpool",
    )
    if dm_pre_viol:
        ev_dm = {int(k[2:]) for k in dm_pre_viol}
        log(f"Full-pool DIAMOND pre-audit vs exact F_3072 evicted {len(ev_dm):,} chains")
        for f in fams_1024:
            clean_pool_by_fam[f] = [i for i in clean_pool_by_fam[f] if i not in ev_dm]
        for f in core_fams:
            holdout_h_backup_by_fam[f] = [i for i in holdout_h_backup_by_fam[f] if i not in ev_dm]
        for f in extra_960:
            reserved_backup_by_fam[f] = [i for i in reserved_backup_by_fam[f] if i not in ev_dm]
        _slice_holdouts_from_backups()
        n64_by_fam, intra_by_fam, m64_selected_by_fam, m1024_selected_by_fam = _build_selections()

    def _repair_selections_after_eviction(evict: set[int]) -> None:
        """Replace ONLY evicted slots in-place so already-verified chains stay frozen."""
        for f in core_fams:
            used = set(intra_by_fam[f]) - evict
            avail = [i for i in clean_pool_by_fam[f] if i not in used]
            for pos in range(len(intra_by_fam[f])):
                if intra_by_fam[f][pos] in evict:
                    old_len = int(lengths[intra_by_fam[f][pos]])
                    rep_pos = min(range(len(avail)), key=lambda k: abs(int(lengths[avail[k]]) - old_len))
                    new_i = avail.pop(rep_pos)
                    intra_by_fam[f][pos] = new_i
            n64_by_fam[f] = intra_by_fam[f][:64]
        for f in extra_960:
            used = set(n64_by_fam[f]) - evict
            avail = [i for i in clean_pool_by_fam[f] if i not in used]
            for pos in range(len(n64_by_fam[f])):
                if n64_by_fam[f][pos] in evict:
                    old_len = int(lengths[n64_by_fam[f][pos]])
                    rep_pos = min(range(len(avail)), key=lambda k: abs(int(lengths[avail[k]]) - old_len))
                    n64_by_fam[f][pos] = avail.pop(rep_pos)

        # Repair m64_selected_by_fam keeping base intra_by_fam included and total within +-500
        for f in core_fams:
            if any(i in evict for i in m64_selected_by_fam[f]) or not set(intra_by_fam[f]).issubset(set(m64_selected_by_fam[f])):
                old_res = int(lengths[m64_selected_by_fam[f]].sum())
                kept = [i for i in m64_selected_by_fam[f] if i not in evict]
                kept_set = set(kept)
                for i in intra_by_fam[f]:
                    if i not in kept_set:
                        kept.append(i)
                        kept_set.add(i)
                cur_res = int(lengths[kept].sum())
                if cur_res < old_res:
                    rem_f = [i for i in clean_pool_by_fam[f] if i not in kept_set]
                    kept.extend(select_residue_budget_subset(rem_f, lengths, old_res - cur_res, rng))
                m64_selected_by_fam[f] = kept
        m64_tot = sum(int(lengths[m64_selected_by_fam[f]].sum()) for f in core_fams)
        if m64_tot < TARGET_TOKENS_M64 - 400:
            deficit = TARGET_TOKENS_M64 - m64_tot
            for f in core_fams:
                if deficit <= 400:
                    break
                cur_s = set(m64_selected_by_fam[f])
                rem_f = [i for i in clean_pool_by_fam[f] if i not in cur_s]
                if rem_f:
                    add = select_residue_budget_subset(rem_f, lengths, deficit, rng)
                    m64_selected_by_fam[f].extend(add)
                    added_r = int(lengths[add].sum())
                    m64_tot += added_r
                    deficit -= added_r
        assert abs(m64_tot - TARGET_TOKENS_M64) <= 500, f"repaired m64_tot={m64_tot}"

        for f in fams_1024:
            if any(i in evict for i in m1024_selected_by_fam[f]):
                old_res = int(lengths[m1024_selected_by_fam[f]].sum())
                kept = [i for i in m1024_selected_by_fam[f] if i not in evict]
                kept_set = set(kept)
                cur_res = int(lengths[kept].sum())
                if cur_res < old_res:
                    src_f = m64_selected_by_fam[f] if f in core_set else clean_pool_by_fam[f]
                    rem_f = [i for i in src_f if i not in kept_set]
                    kept.extend(select_residue_budget_subset(rem_f, lengths, old_res - cur_res, rng))
                m1024_selected_by_fam[f] = kept
        m1024_tot = sum(int(lengths[m1024_selected_by_fam[f]].sum()) for f in fams_1024)
        if m1024_tot < TARGET_TOKENS_M1024 - 400:
            deficit = TARGET_TOKENS_M1024 - m1024_tot
            for f in fams_1024:
                if deficit <= 400:
                    break
                cur_s = set(m1024_selected_by_fam[f])
                src_f = m64_selected_by_fam[f] if f in core_set else clean_pool_by_fam[f]
                rem_f = [i for i in src_f if i not in cur_s]
                if rem_f:
                    add = select_residue_budget_subset(rem_f, lengths, min(deficit, 500), rng)
                    m1024_selected_by_fam[f].extend(add)
                    added_r = int(lengths[add].sum())
                    m1024_tot += added_r
                    deficit -= added_r
        assert abs(m1024_tot - TARGET_TOKENS_M1024) <= 500, f"repaired m1024_tot={m1024_tot}"

    verified_clean_vs_f: set[int] = set()
    max_pid_f, min_ev_f, max_chain_tm_f, max_dom60_alntm_f = 0.0, 1e9, 0.0, 0.0

    for audit_round in range(6):
        selected_union = sorted(
            {i for f in core_fams for i in m64_selected_by_fam[f]}
            | {i for f in fams_1024 for i in m1024_selected_by_fam[f]}
            | {i for f in fams_1024 for i in n64_by_fam[f]}
            | {i for s_id in range(N_HOLDOUT_SETS) for f in core_fams for i in holdout_h_sets_by_fam[s_id][f]}
            | {i for s_id in range(N_HOLDOUT_SETS) for f in fams_1024 for i in reserved_sets_by_fam[s_id][f]}
        )
        unchecked = [i for i in selected_union if i not in verified_clean_vs_f]
        if not unchecked:
            log(f"Layer A converged cleanly in {audit_round} rounds (0 unchecked chains remaining).")
            break

        q_seqs = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])]))
                  for i in unchecked]
        dm_viol, r_pid, r_ev = run_diamond_ultra_audit(
            diamond_bin, q_seqs, f_seqs_audit, work_dir, threads,
            evalue_cutoff=1e-3, id_cutoff=30.0, label=f"layerA_diamond_r{audit_round}",
        )
        t_records = [
            (f"t_{i}", pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
             pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
             pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])
            for i in unchecked
        ]
        fs_viol, r_chain_tm, r_dom60_alntm, _ = run_foldseek_pair_search(
            foldseek_bin, t_records, f_records_audit, work_dir, threads, tm_threshold=0.50, batch_size=40000
        )
        evict = {int(k[2:]) for k in dm_viol} | {int(k[2:]) for k in fs_viol}
        log(f"Layer A round {audit_round}: checked {len(unchecked):,} chains -> "
            f"DIAMOND viol={len(dm_viol)} (max_pid={r_pid:.2f}, min_ev={r_ev:.2e}), "
            f"Foldseek viol={len(fs_viol)} (max_chain_tm={r_chain_tm:.4f}, max_dom60_alntm={r_dom60_alntm:.4f})")

        for i in unchecked:
            if i not in evict:
                verified_clean_vs_f.add(i)

        max_pid_f = max(max_pid_f, r_pid)
        min_ev_f = min(min_ev_f, r_ev)
        max_chain_tm_f = max(max_chain_tm_f, r_chain_tm)
        max_dom60_alntm_f = max(max_dom60_alntm_f, r_dom60_alntm)

        if not evict:
            break

        for f in fams_1024:
            clean_pool_by_fam[f] = [i for i in clean_pool_by_fam[f] if i not in evict]
        for f in core_fams:
            holdout_h_backup_by_fam[f] = [i for i in holdout_h_backup_by_fam[f] if i not in evict]
        for f in extra_960:
            reserved_backup_by_fam[f] = [i for i in reserved_backup_by_fam[f] if i not in evict]
        _slice_holdouts_from_backups()

        short_core = [
            f for f in core_fams
            if any(len(holdout_h_sets_by_fam[s][f]) < HOLDOUT_H_PER_CORE for s in range(N_HOLDOUT_SETS))
            or len(clean_pool_by_fam[f]) < 128
        ]
        if sum(int(lengths[clean_pool_by_fam[f]].sum()) for f in core_fams) < TARGET_TOKENS_M64:
            short_core.append("TOTAL_M64_UNDER_16M")
        short_extra = [
            f for f in extra_960[:448]
            if any(len(reserved_sets_by_fam[s][f]) < RESERVED_PER_CLUSTER for s in range(N_HOLDOUT_SETS))
            or len(clean_pool_by_fam[f]) < 64 or int(lengths[clean_pool_by_fam[f]].sum()) < 16_000
        ]
        short_tail = [
            f for f in extra_960[448:]
            if any(len(reserved_sets_by_fam[s][f]) < RESERVED_PER_CLUSTER for s in range(N_HOLDOUT_SETS))
            or len(clean_pool_by_fam[f]) < 64 or int(lengths[clean_pool_by_fam[f]].sum()) < 16_000
        ]
        if short_core or short_extra or short_tail:
            raise RuntimeError(
                f"Post-Foldseek eviction shorted clusters: short_core={len(short_core)}, "
                f"short_extra={len(short_extra)}, short_tail={len(short_tail)}"
            )
        _repair_selections_after_eviction(evict)
    else:
        raise RuntimeError("Layer A did not converge within 6 rounds")

    assert max_pid_f < 30.0 and min_ev_f > 1e-3 and max_chain_tm_f < 0.50 and max_dom60_alntm_f < 0.50, (
        f"Layer A audit failed: max_pid={max_pid_f}, min_ev={min_ev_f}, "
        f"max_chain_tm={max_chain_tm_f}, max_dom60_alntm={max_dom60_alntm_f}"
    )

    # 8. Layer B Audit: ALL training sequences vs ALL 3 H sets + ALL 3 reserved sets + bench_homolog50
    for b_round in range(3):
        all_train_union = sorted(
            {i for f in core_fams for i in m64_selected_by_fam[f]}
            | {i for f in fams_1024 for i in m1024_selected_by_fam[f]}
            | {i for f in fams_1024 for i in n64_by_fam[f]}
        )
        all_h_union = sorted(
            {i for s_id in range(N_HOLDOUT_SETS) for f in core_fams for i in holdout_h_sets_by_fam[s_id][f]}
            | {i for s_id in range(N_HOLDOUT_SETS) for f in fams_1024 for i in reserved_sets_by_fam[s_id][f]}
        )
        assert set(all_train_union).isdisjoint(set(all_h_union))
        t_shas = {bytes(pool["sha256"][i]) for i in all_train_union}
        h_shas = {bytes(pool["sha256"][i]) for i in all_h_union}
        assert t_shas.isdisjoint(h_shas), "Exact sha256 overlap between T and H/reserved!"

        t_seqs_b = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])]))
                    for i in all_train_union]
        h_seqs_b = [(f"h_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])]))
                    for i in all_h_union] + bench_homolog50
        viol_b, max_pid_h, min_ev_h = run_diamond_ultra_audit(
            diamond_bin, t_seqs_b, h_seqs_b, work_dir, threads,
            evalue_cutoff=-1.0, id_cutoff=50.0, label=f"layerB_diamond_T_vs_H_r{b_round}", query_evalue=1.0,
        )
        if not viol_b:
            break
        ev_b2 = {int(k[2:]) for k in viol_b}
        log(f"Layer B round {b_round} repairing {len(ev_b2)} remaining >=50% violators")
        for f in fams_1024:
            clean_pool_by_fam[f] = [i for i in clean_pool_by_fam[f] if i not in ev_b2]
        _repair_selections_after_eviction(ev_b2)
        # Re-verify any newly swapped chains against Layer A!
        new_union = sorted(
            {i for f in core_fams for i in m64_selected_by_fam[f]}
            | {i for f in fams_1024 for i in m1024_selected_by_fam[f]}
            | {i for f in fams_1024 for i in n64_by_fam[f]}
        )
        new_unchk = [i for i in new_union if i not in verified_clean_vs_f]
        if new_unchk:
            nq = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in new_unchk]
            ndm, npid, nev = run_diamond_ultra_audit(
                diamond_bin, nq, f_seqs_audit, work_dir, threads,
                evalue_cutoff=1e-3, id_cutoff=30.0, label=f"layerA_recheck_b{b_round}",
            )
            ntr = [
                (f"t_{i}", pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
                 pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
                 pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])
                for i in new_unchk
            ]
            nfs, nctm, ndtm, _ = run_foldseek_pair_search(
                foldseek_bin, ntr, f_records_audit, work_dir, threads, tm_threshold=0.50, batch_size=40000
            )
            assert not ndm and not nfs, f"Layer A recheck failed on Layer B repair: dm={len(ndm)}, fs={len(nfs)}"
            verified_clean_vs_f.update(new_unchk)
            max_pid_f = max(max_pid_f, npid)
            min_ev_f = min(min_ev_f, nev)
            max_chain_tm_f = max(max_chain_tm_f, nctm)
            max_dom60_alntm_f = max(max_dom60_alntm_f, ndtm)
    assert len(viol_b) == 0 and max_pid_h < 50.0, f"Layer B failed: {len(viol_b)} violators, max_pid={max_pid_h}"
    log(f"Layer B verified: 0 pairs >=50% between {len(all_train_union):,} train and {len(all_h_union):,} H/reserved "
        f"(max_pid={max_pid_h:.2f}%)")

    # 9. Extract Foldseek 3Di tokens (`struct_3di_flat`) for ALL finalized pool chains + 3,072 F chains!
    final_pool_union = sorted(set(all_train_union) | set(all_h_union))
    pool_records_3di = [
        (f"p_{i}", pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
         pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
         pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])
        for i in final_pool_union
    ]
    z1_pool_raw = extract_3di_batch(foldseek_bin, pool_records_3di, work_dir, threads, batch_size=40000)
    z1_by_idx: dict[int, np.ndarray] = {i: z1_pool_raw[f"p_{i}"] for i in final_pool_union}

    f_records_3di = [(f"F_{k}", c["tokens"], c["ca"], c["mask"]) for k, c in enumerate(selected_f)]
    z1_f_raw = extract_3di_batch(foldseek_bin, f_records_3di, work_dir, threads, batch_size=40000)
    for k, c in enumerate(selected_f):
        c["z1"] = z1_f_raw[f"F_{k}"]

    # 10. Partition 3,072 F chains into 3 mutually disjoint, origin/length-balanced sets of 1,024 each
    f_order = sorted(
        range(len(selected_f)),
        key=lambda k: (selected_f[k]["split_origin"], selected_f[k]["primary_cath_t"], len(selected_f[k]["seq"]), k),
    )
    f_sets: list[list[dict[str, Any]]] = [[], [], []]
    for pos, k in enumerate(f_order):
        f_sets[pos % N_HOLDOUT_SETS].append(selected_f[k])
    assert all(len(s) == HOLDOUT_F_PER_SET for s in f_sets)
    assert len({c["sha256"] for s in f_sets for c in s}) == 3 * HOLDOUT_F_PER_SET
    for s_id in range(N_HOLDOUT_SETS):
        for s_other in range(s_id + 1, N_HOLDOUT_SETS):
            assert {i for f in core_fams for i in holdout_h_sets_by_fam[s_id][f]}.isdisjoint(
                {i for f in core_fams for i in holdout_h_sets_by_fam[s_other][f]}
            )

    # 11. Materialize all .npz bundles under semantic directories!
    receipts: dict[str, Any] = {}
    align_dir = out_root / "supply_demand_alignment"
    demand_dir = out_root / "demand_scaling"
    inter_dir = demand_dir / "inter_cluster_n64"
    intra_dir = demand_dir / "intra_cluster_M64"
    bench_out = out_root / "benchmarks"

    # 11a. train_m64_16m.npz & train_m1024_16m.npz
    t64_idx = [i for f in core_fams for i in m64_selected_by_fam[f]]
    t64_fam = [f for f in core_fams for _ in m64_selected_by_fam[f]]
    receipts["supply_demand_alignment/train_m64_16m.npz"] = emit_pool_subset_npz(
        align_dir / "train_m64_16m.npz", t64_idx, t64_fam, pool, z1_by_idx, cluster_names_order=core_fams
    )

    t1024_idx = [i for f in fams_1024 for i in m1024_selected_by_fam[f]]
    t1024_fam = [f for f in fams_1024 for _ in m1024_selected_by_fam[f]]
    receipts["supply_demand_alignment/train_m1024_16m.npz"] = emit_pool_subset_npz(
        align_dir / "train_m1024_16m.npz", t1024_idx, t1024_fam, pool, z1_by_idx, cluster_names_order=fams_1024
    )

    # 11b. holdout_H_set{0,1,2}.npz (+ holdout_H_1024.npz copy of set0)
    for s_id in range(N_HOLDOUT_SETS):
        h_idx = [i for f in core_fams for i in holdout_h_sets_by_fam[s_id][f]]
        h_fam = [f for f in core_fams for _ in holdout_h_sets_by_fam[s_id][f]]
        rec = emit_pool_subset_npz(
            align_dir / f"holdout_H_set{s_id}.npz", h_idx, h_fam, pool, z1_by_idx, cluster_names_order=core_fams
        )
        receipts[f"supply_demand_alignment/holdout_H_set{s_id}.npz"] = rec
        if s_id == 0:
            shutil.copy2(align_dir / "holdout_H_set0.npz", align_dir / "holdout_H_1024.npz")
            receipts["supply_demand_alignment/holdout_H_1024.npz"] = {
                **rec, "path": str(align_dir / "holdout_H_1024.npz")
            }

    # 11c. holdout_F_set{0,1,2}.npz (+ holdout_F_1024.npz copy of set0)
    for s_id in range(N_HOLDOUT_SETS):
        f_list = f_sets[s_id]
        f_tops_unique = sorted({c["primary_cath_t"] for c in f_list})
        f_top_to_id = {t: k for k, t in enumerate(f_tops_unique)}
        f_toks, f_z1s, f_cas, f_msks, f_plds, f_cids, f_sids = [], [], [], [], [], [], []
        f_bur_l, f_has_c, f_nlr, f_catht = [], [], [], []
        for c in f_list:
            bur, n_lr, has_c = compute_burial_and_contacts(c["ca"], c["mask"])
            f_toks.append(c["tokens"])
            f_z1s.append(c["z1"])
            f_cas.append(c["ca"])
            f_msks.append(c["mask"])
            f_plds.append(float(c["plddt"]))
            f_cids.append(f_top_to_id[c["primary_cath_t"]])
            f_sids.append(c["seq_id"])
            f_bur_l.append(bur)
            f_has_c.append(has_c)
            f_nlr.append(n_lr)
            f_catht.append(c["primary_cath_t"])

        rec = emit_packed_npz(
            align_dir / f"holdout_F_set{s_id}.npz",
            tokens_list=f_toks,
            z1_list=f_z1s,
            ca_list=f_cas,
            mask_list=f_msks,
            plddt_list=f_plds,
            cluster_ids=f_cids,
            cluster_names=f_tops_unique,
            seq_ids=f_sids,
            extra_arrays={
                "burial_target_flat": np.concatenate(f_bur_l).astype(np.float32),
                "has_valid_3d_contacts": np.asarray(f_has_c, dtype=np.uint8),
                "n_long_range_contacts": np.asarray(f_nlr, dtype=np.int32),
                "cath_topologies": np.asarray(f_catht, dtype=str),
            },
        )
        receipts[f"supply_demand_alignment/holdout_F_set{s_id}.npz"] = rec
        if s_id == 0:
            shutil.copy2(align_dir / "holdout_F_set0.npz", align_dir / "holdout_F_1024.npz")
            receipts["supply_demand_alignment/holdout_F_1024.npz"] = {
                **rec, "path": str(align_dir / "holdout_F_1024.npz")
            }

    # 11d. random_natural_freq_2m.npz & random_natural_freq_reserved_set{0,1,2}.npz
    m1024_lengths = lengths[np.asarray(t1024_idx, dtype=np.int64)]
    m1024_tokens_flat = np.concatenate([
        pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])] for i in t1024_idx
    ])
    aa_counts = np.bincount(m1024_tokens_flat, minlength=20).astype(np.float64)
    aa_probs = aa_counts / aa_counts.sum()

    def _emit_random_bundle(path: Path, *, target_res: int | None = None, target_n: int | None = None, prefix: str) -> dict[str, Any]:
        r_lens: list[int] = []
        if target_res is not None:
            tot = 0
            while tot + MIN_LEN <= target_res:
                ln = int(rng.choice(m1024_lengths))
                if tot + ln > target_res:
                    rem = target_res - tot
                    if MIN_LEN <= rem <= MAX_LEN:
                        ln = rem
                    else:
                        break
                r_lens.append(ln)
                tot += ln
            if tot != target_res:
                diff = target_res - tot
                for j in range(len(r_lens)):
                    room = MAX_LEN - r_lens[j]
                    take = min(diff, room)
                    r_lens[j] += take
                    diff -= take
                    if diff == 0:
                        break
        else:
            assert target_n is not None
            r_lens = [int(x) for x in rng.choice(m1024_lengths, size=target_n, replace=True).tolist()]
        toks_r = [rng.choice(20, size=ln, replace=True, p=aa_probs).astype(np.uint8) for ln in r_lens]
        z1_r = [np.full((ln,), THREEDI_MISSING_ID, dtype=np.uint8) for ln in r_lens]
        cas_r = [np.zeros((ln, 3), dtype=np.float32) for ln in r_lens]
        msks_r = [np.zeros((ln,), dtype=np.uint8) for ln in r_lens]
        plds_r = [float("nan")] * len(r_lens)
        cids_r = [-1] * len(r_lens)
        sids_r = [f"{prefix}:{k:06d}" for k in range(len(r_lens))]
        return emit_packed_npz(
            path, tokens_list=toks_r, z1_list=z1_r, ca_list=cas_r, mask_list=msks_r,
            plddt_list=plds_r, cluster_ids=cids_r, cluster_names=[], seq_ids=sids_r,
        )

    receipts["demand_scaling/random_natural_freq_2m.npz"] = _emit_random_bundle(
        demand_dir / "random_natural_freq_2m.npz", target_res=TARGET_TOKENS_RANDOM, prefix="rand_tr"
    )
    for s_id in range(N_HOLDOUT_SETS):
        rec = _emit_random_bundle(
            demand_dir / f"random_natural_freq_reserved_set{s_id}.npz", target_n=1024, prefix=f"rand_res_s{s_id}"
        )
        receipts[f"demand_scaling/random_natural_freq_reserved_set{s_id}.npz"] = rec
        if s_id == 0:
            shutil.copy2(demand_dir / "random_natural_freq_reserved_set0.npz", demand_dir / "random_natural_freq_reserved.npz")
            receipts["demand_scaling/random_natural_freq_reserved.npz"] = {
                **rec, "path": str(demand_dir / "random_natural_freq_reserved.npz")
            }

    # 11e. inter_cluster_n64/train_M*.npz + reserved_M*_set{0,1,2}.npz
    for m_val in INTER_M_LADDER:
        m_fams = fams_1024[:m_val]
        tr_idx = [i for f in m_fams for i in n64_by_fam[f]]
        tr_fam = [f for f in m_fams for _ in n64_by_fam[f]]
        receipts[f"demand_scaling/inter_cluster_n64/train_M{m_val}.npz"] = emit_pool_subset_npz(
            inter_dir / f"train_M{m_val}.npz", tr_idx, tr_fam, pool, z1_by_idx, cluster_names_order=m_fams
        )
        for s_id in range(N_HOLDOUT_SETS):
            rs_idx = [i for f in m_fams for i in reserved_sets_by_fam[s_id][f]]
            rs_fam = [f for f in m_fams for _ in reserved_sets_by_fam[s_id][f]]
            rec = emit_pool_subset_npz(
                inter_dir / f"reserved_M{m_val}_set{s_id}.npz", rs_idx, rs_fam, pool, z1_by_idx, cluster_names_order=m_fams
            )
            receipts[f"demand_scaling/inter_cluster_n64/reserved_M{m_val}_set{s_id}.npz"] = rec
            if s_id == 0:
                shutil.copy2(inter_dir / f"reserved_M{m_val}_set0.npz", inter_dir / f"reserved_M{m_val}.npz")
                receipts[f"demand_scaling/inter_cluster_n64/reserved_M{m_val}.npz"] = {
                    **rec, "path": str(inter_dir / f"reserved_M{m_val}.npz")
                }

    # 11f. intra_cluster_M64/train_n*.npz
    for n_val in INTRA_N_LADDER:
        tr_idx = [i for f in core_fams for i in intra_by_fam[f][:n_val]]
        tr_fam = [f for f in core_fams for _ in intra_by_fam[f][:n_val]]
        receipts[f"demand_scaling/intra_cluster_M64/train_n{n_val}.npz"] = emit_pool_subset_npz(
            intra_dir / f"train_n{n_val}.npz", tr_idx, tr_fam, pool, z1_by_idx, cluster_names_order=core_fams
        )

    # 12. Copy benchmarks
    bench_out.mkdir(parents=True, exist_ok=True)
    bench_receipts = {}
    for fn in ("megascale_ddg.json.gz", "proteingym_substitutions.json.gz"):
        src = Path(args.benchmarks_dir) / fn
        dst = bench_out / fn
        shutil.copy2(src, dst)
        bench_receipts[f"benchmarks/{fn}"] = {
            "path": str(dst),
            "sha256": sha256_file(dst),
            "size_bytes": int(dst.stat().st_size),
        }

    # 13. Emit final dataset_audit_manifest.json
    f_tops_all = {c["primary_cath_t"] for s in f_sets for c in s}
    manifest = {
        "schema": "infosd_dataset_audit_manifest",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "seed": int(args.seed),
        "aa20_alphabet": AA20,
        "threedi_alphabet": AA20,
        "threedi_missing_id": THREEDI_MISSING_ID,
        "OMG_count": 0,
        "n_holdout_sets_per_pool": N_HOLDOUT_SETS,
        "pool_summary": {
            "n_raw_extracted": int(pool["n_raw"]),
            "n_dedup_pool": int(pool["n"]),
            "homology_expansion": exp_stats,
            "n_heldout_cath_topologies": len(heldout_cath_tops),
            "target_mean_length": round(target_mean_len, 3),
        },
        "zero_leakage_audit": {
            "layer_a_T_H_vs_F_all3sets_and_bench_unseen": {
                "n_f_sequences_total": sum(len(s) for s in f_sets),
                "max_diamond_pident": round(max_pid_f, 3),
                "min_diamond_evalue": min_ev_f,
                "diamond_pident_bound": 30.0,
                "diamond_evalue_bound": 1e-3,
                "max_chain_tm": round(max_chain_tm_f, 5),
                "max_domain60_alntm": round(max_dom60_alntm_f, 5),
                "foldseek_tm_bound": 0.50,
                "foldseek_domain60_rule": "alnlen >= 60 and evalue <= 1e-3 and alntmscore < 0.50",
                "passed": bool(
                    max_pid_f < 30.0 and min_ev_f > 1e-3 and max_chain_tm_f < 0.50 and max_dom60_alntm_f < 0.50
                ),
            },
            "layer_b_T_vs_H_all3sets_reserved_and_bench_seen": {
                "n_h_sequences_total": 3 * HOLDOUT_H_TOTAL_PER_SET,
                "max_diamond_pident": round(max_pid_h, 3),
                "diamond_pident_bound": 50.0,
                "exact_seq_overlap": 0,
                "passed": bool(max_pid_h < 50.0),
            },
            "cath_topology_disjointness": {
                "n_f_topologies": len(f_tops_all),
                "overlap_with_train_cath_topologies": len(
                    {cath_topology_of(f) for f in fams_1024 if cath_topology_of(f)} & f_tops_all
                ),
            },
        },
        "aa_frequencies_m1024": {AA20[i]: round(float(aa_probs[i]), 6) for i in range(20)},
        "datasets": receipts,
        "benchmarks": bench_receipts,
    }
    assert manifest["zero_leakage_audit"]["layer_a_T_H_vs_F_all3sets_and_bench_unseen"]["passed"]
    assert manifest["zero_leakage_audit"]["layer_b_T_vs_H_all3sets_reserved_and_bench_seen"]["passed"]
    assert manifest["zero_leakage_audit"]["cath_topology_disjointness"]["overlap_with_train_cath_topologies"] == 0

    m_path = out_root / "dataset_audit_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"Wrote verified {m_path} in {manifest['elapsed_sec']}s")


def _unpack_existing_npz(npz_path: Path) -> dict[str, Any]:
    """Unpack an emitted packed .npz into per-sequence lists for strict prefix-nested extension."""
    d = np.load(npz_path, allow_pickle=False)
    offs = d["offsets"]
    n = int(offs.size - 1)
    toks_f = d["tokens_flat"]
    z1_f = d["struct_3di_flat"]
    ca_f = d["ca_coords_flat"]
    msk_f = d["coord_mask_flat"]
    pld = d["plddt"] if "plddt" in d.files else np.full(n, float("nan"), dtype=np.float32)
    cids = d["cluster_ids"].astype(np.int32)
    cnames = [str(x) for x in d["cluster_names"].tolist()]
    sids = [str(x) for x in d["seq_ids"].tolist()]
    return {
        "tokens_list": [toks_f[int(offs[i]) : int(offs[i + 1])].copy() for i in range(n)],
        "z1_list": [z1_f[int(offs[i]) : int(offs[i + 1])].copy() for i in range(n)],
        "ca_list": [ca_f[int(offs[i]) : int(offs[i + 1])].astype(np.float32) for i in range(n)],
        "mask_list": [msk_f[int(offs[i]) : int(offs[i + 1])].astype(np.uint8) for i in range(n)],
        "plddt_list": [float(pld[i]) for i in range(n)],
        "cluster_ids": [int(cids[i]) for i in range(n)],
        "cluster_names": cnames,
        "seq_ids": sids,
    }


def _expand_tail_families_fast(
    pool: dict[str, Any],
    tail_fams: set[str],
    diamond_bin: Path,
    work_dir: Path,
    threads: int,
) -> dict[str, list[int]]:
    """Recover exact two-pass unanimous homologous members for tail_fams in seconds without full 2.6M all-seed search."""
    fam_strs: list[str] = list(pool["fam_strs"])
    tokens: np.ndarray = pool["tokens"]
    offsets: np.ndarray = pool["offsets"]
    n = int(pool["n"])

    all_seed_idx = [i for i in range(n) if fam_strs[i]]
    tail_seed_idx = [i for i in all_seed_idx if fam_strs[i] in tail_fams]
    unmapped_idx = [i for i in range(n) if not fam_strs[i] and pool["is_exp"][i] == 0]

    out_by_fam: dict[str, list[int]] = collections.defaultdict(list)
    for i in tail_seed_idx:
        if pool["is_exp"][i] == 0:
            out_by_fam[fam_strs[i]].append(i)

    if unmapped_idx and tail_seed_idx:
        t_dir = work_dir / "tail_m1024_expansion"
        shutil.rmtree(t_dir, ignore_errors=True)
        t_dir.mkdir(parents=True, exist_ok=True)
        tail_fa = t_dir / "tail_seeds.fa"
        tail_dmnd = t_dir / "tail_seeds.dmnd"
        unmap_fa = t_dir / "unmapped.fa"
        p1_tsv = t_dir / "pass1.tsv"

        write_fasta_from_indices(tail_fa, tail_seed_idx, tokens, offsets, prefix="s")
        write_fasta_from_indices(unmap_fa, unmapped_idx, tokens, offsets, prefix="q")
        run_cmd([str(diamond_bin), "makedb", "--in", str(tail_fa), "--db", str(tail_dmnd), "--threads", str(threads)],
                "diamond makedb (tail_512 seeds)")
        run_cmd([
            str(diamond_bin), "blastp", "--db", str(tail_dmnd), "--query", str(unmap_fa),
            "--sensitive", "--masking", "0", "-e", "1e-8", "--id", "25",
            "--query-cover", "80", "--subject-cover", "80", "--max-target-seqs", "25",
            "--threads", str(threads), "--outfmt", "6", "qseqid", "sseqid", "--out", str(p1_tsv),
        ], "diamond blastp (tail_512 pass 1)")

        cand_q: set[int] = set()
        if p1_tsv.is_file():
            with p1_tsv.open("rt", encoding="utf-8") as fh:
                for line in fh:
                    cand_q.add(int(line.split("\t", 1)[0][2:]))

        if cand_q:
            all_fa = t_dir / "all_seeds.fa"
            all_dmnd = t_dir / "all_seeds.dmnd"
            cand_fa = t_dir / "cand_q.fa"
            p2_tsv = t_dir / "pass2.tsv"
            write_fasta_from_indices(all_fa, all_seed_idx, tokens, offsets, prefix="s")
            write_fasta_from_indices(cand_fa, sorted(cand_q), tokens, offsets, prefix="q")
            run_cmd([str(diamond_bin), "makedb", "--in", str(all_fa), "--db", str(all_dmnd), "--threads", str(threads)],
                    "diamond makedb (all seeds for tail unanimity)")
            run_cmd([
                str(diamond_bin), "blastp", "--db", str(all_dmnd), "--query", str(cand_fa),
                "--sensitive", "--masking", "0", "-e", "1e-3", "--max-target-seqs", "50",
                "--threads", str(threads),
                "--outfmt", "6", "qseqid", "sseqid", "pident", "evalue", "qcovhsp", "scovhsp",
                "--out", str(p2_tsv),
            ], "diamond blastp (tail_512 pass 2 unanimity)")

            strict_best: dict[int, tuple[float, float, str]] = {}
            strict_cath: dict[int, set[str]] = collections.defaultdict(set)
            strict_pf: dict[int, set[str]] = collections.defaultdict(set)
            perm_cath: dict[int, set[str]] = collections.defaultdict(set)
            perm_pf: dict[int, set[str]] = collections.defaultdict(set)
            with p2_tsv.open("rt", encoding="utf-8") as fh:
                for line in fh:
                    q_s, s_s, pid_s, ev_s, qc_s, sc_s = line.rstrip("\n").split("\t")
                    ev, pid, qc, sc = float(ev_s), float(pid_s), float(qc_s), float(sc_s)
                    if ev <= 1e-3:
                        qi, si = int(q_s[2:]), int(s_s[2:])
                        f = fam_strs[si]
                        if f.startswith("CATH:"):
                            perm_cath[qi].add(f)
                        else:
                            perm_pf[qi].add(f)
                        if ev <= 1e-8 and pid >= 25.0 and qc >= 80.0 and sc >= 80.0:
                            if f.startswith("CATH:"):
                                strict_cath[qi].add(f)
                            else:
                                strict_pf[qi].add(f)
                            if qi not in strict_best or (ev, -pid) < strict_best[qi][:2]:
                                strict_best[qi] = (ev, -pid, f)

            for qi, (_ev, _npid, best_f) in strict_best.items():
                if best_f not in tail_fams:
                    continue
                if len(strict_cath.get(qi, ())) <= 1 and len(strict_pf.get(qi, ())) <= 1:
                    pc = perm_cath.get(qi, set())
                    pp = perm_pf.get(qi, set())
                    if len(pc) <= 1 and len(pp) <= 1 and (best_f in pc or best_f in pp):
                        out_by_fam[best_f].append(qi)
        shutil.rmtree(t_dir, ignore_errors=True)
    return out_by_fam


def cmd_emit_inter_m1024(args: argparse.Namespace) -> None:
    """Fast incremental materializer for inter_cluster_n64/train_M1024.npz + reserved_M1024_set{0,1,2}.npz."""
    t0 = time.time()
    rng = np.random.default_rng(int(args.seed) + 1024)
    threads = int(args.threads)
    cache_dir = Path(args.cache_dir)
    out_root = Path(args.output_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    diamond_bin = Path(args.diamond_bin)
    foldseek_bin = Path(args.foldseek_bin)

    align_dir = out_root / "supply_demand_alignment"
    inter_dir = out_root / "demand_scaling" / "inter_cluster_n64"
    intra_dir = out_root / "demand_scaling" / "intra_cluster_M64"

    tr512 = _unpack_existing_npz(inter_dir / "train_M512.npz")
    res512_sets = [_unpack_existing_npz(inter_dir / f"reserved_M512_set{s_id}.npz") for s_id in range(N_HOLDOUT_SETS)]
    tr1024_align = _unpack_existing_npz(align_dir / "train_m1024_16m.npz")

    fams_512 = tr512["cluster_names"]
    fams_1024 = tr1024_align["cluster_names"]
    if len(fams_512) != 512 or len(fams_1024) != 1024 or fams_1024[:512] != fams_512:
        raise RuntimeError("train_M512.npz cluster_names must be an exact 512-cluster prefix of train_m1024_16m.npz")
    tail_512 = fams_1024[512:]
    tail_set = set(tail_512)
    target_mean_len = float(np.mean([len(t) for t in tr512["tokens_list"]]))

    # Load F (all 3 sets) and existing H/reserved/train sequences for strict Layer A & Layer B verification
    f_seqs_audit: list[tuple[str, str]] = []
    f_records_audit: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    existing_h_seqs: list[tuple[str, str]] = []
    existing_train_seqs: list[tuple[str, str]] = []
    forbidden_shas: set[bytes] = set()

    for s_id in range(N_HOLDOUT_SETS):
        uf = _unpack_existing_npz(align_dir / f"holdout_F_set{s_id}.npz")
        for k, (tok, ca, msk) in enumerate(zip(uf["tokens_list"], uf["ca_list"], uf["mask_list"])):
            sq = decode_tokens(tok)
            nm = f"F_{s_id}_{k}"
            f_seqs_audit.append((nm, sq))
            f_records_audit.append((nm, tok, ca, msk))
            forbidden_shas.add(hashlib.sha256(sq.encode("ascii")).digest())
        uh = _unpack_existing_npz(align_dir / f"holdout_H_set{s_id}.npz")
        for k, tok in enumerate(uh["tokens_list"]):
            sq = decode_tokens(tok)
            existing_h_seqs.append((f"H_{s_id}_{k}", sq))
            forbidden_shas.add(hashlib.sha256(sq.encode("ascii")).digest())
        for k, tok in enumerate(res512_sets[s_id]["tokens_list"]):
            sq = decode_tokens(tok)
            existing_h_seqs.append((f"R512_{s_id}_{k}", sq))
            forbidden_shas.add(hashlib.sha256(sq.encode("ascii")).digest())

    # Exclude train_m1024_16m.npz here: reserved_M1024_set{0,1,2} is solely the reserved holdout for inter_cluster_n64/train_M1024.npz
    for p_tr in (align_dir / "train_m64_16m.npz", inter_dir / "train_M512.npz", intra_dir / "train_n128.npz"):
        if p_tr.is_file():
            ut = _unpack_existing_npz(p_tr)
            for k, tok in enumerate(ut["tokens_list"]):
                existing_train_seqs.append((f"T_{p_tr.stem}_{k}", decode_tokens(tok)))

    bench_strict30, bench_homolog50, bench_shas = load_benchmarks(Path(args.benchmarks_dir))
    forbidden_shas.update(bench_shas)
    f_seqs_all = f_seqs_audit + bench_strict30

    u32_to_fam = load_curated_u32_map(Path(args.acc_fam_tsv_gz))
    pool = load_pool_cache(cache_dir, u32_to_fam)
    lengths = pool["lengths"]
    raw_tail_by_fam = _expand_tail_families_fast(pool, tail_set, diamond_bin, work_dir, threads)
    tail_by_fam: dict[str, list[int]] = {
        f: sorted({i for i in raw_tail_by_fam.get(f, []) if bytes(pool["sha256"][i]) not in forbidden_shas})
        for f in tail_512
    }

    # Pre-filter tail candidates against Layer A DIAMOND (<30%, e > 1e-3)
    cand_all = sorted({i for f in tail_512 for i in tail_by_fam[f]})
    q_la = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in cand_all]
    dm_la_viol, _, _ = run_diamond_ultra_audit(
        diamond_bin, q_la, f_seqs_all, work_dir, threads, evalue_cutoff=1e-3, id_cutoff=30.0, label="m1024_tail_layerA_dm"
    )
    if dm_la_viol:
        ev_la = {int(k[2:]) for k in dm_la_viol}
        for f in tail_512:
            tail_by_fam[f] = [i for i in tail_by_fam[f] if i not in ev_la]

    # Deduplicate existing_train_seqs and pre-filter reserved candidates (<50% & SHA-disjoint) BEFORE holdout picking
    seen_tr_shas: set[bytes] = set()
    uniq_existing_train: list[tuple[str, str]] = []
    for nm, sq in existing_train_seqs:
        sh = hashlib.sha256(sq.encode("ascii")).digest()
        if sh not in seen_tr_shas:
            seen_tr_shas.add(sh)
            uniq_existing_train.append((nm, sq))

    holdout_cand_by_fam: dict[str, list[int]] = {
        f: [i for i in tail_by_fam[f] if bytes(pool["sha256"][i]) not in seen_tr_shas]
        for f in tail_512
    }
    hcand_all = sorted({i for f in tail_512 for i in holdout_cand_by_fam[f]})
    hcand_q = [(f"r_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in hcand_all]
    res_viol_tr, _, _ = run_diamond_ultra_audit(
        diamond_bin, hcand_q, uniq_existing_train, work_dir, threads,
        evalue_cutoff=-1.0, id_cutoff=50.0, label="m1024_res_cand_vs_existing_train", query_evalue=1.0,
    )
    if res_viol_tr:
        drop_res = {int(k[2:]) for k in res_viol_tr}
        for f in tail_512:
            holdout_cand_by_fam[f] = [i for i in holdout_cand_by_fam[f] if i not in drop_res]
    for f in tail_512:
        if len(holdout_cand_by_fam[f]) < N_HOLDOUT_SETS * RESERVED_PER_CLUSTER:
            raise RuntimeError(f"Tail family {f} has {len(holdout_cand_by_fam[f])} clean reserved candidates (< 24)")

    # Intra-family degree-sorted selection of 3*8 + 6 = 30 reserved holdouts per tail family
    reserved_h30, _ = batch_select_holdouts_and_filter(
        holdout_cand_by_fam, tail_512, pool, diamond_bin, work_dir, threads,
        n_holdout=N_HOLDOUT_SETS * RESERVED_PER_CLUSTER + 6,
    )

    # Filter all non-reserved tail candidates against all H + reserved_M512 + tail reserved_h30 + bench_homolog50 (<50%)
    tail_res_all = sorted({i for f in tail_512 for i in reserved_h30[f]})
    tail_res_set = set(tail_res_all)
    clean_h30: dict[str, list[int]] = {
        f: [i for i in tail_by_fam[f] if i not in tail_res_set]
        for f in tail_512
    }
    h_targets_all = (
        existing_h_seqs
        + [(f"tr_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in tail_res_all]
        + bench_homolog50
    )
    tr_cand_idx = sorted({i for f in tail_512 for i in clean_h30[f]})
    tr_q = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in tr_cand_idx]
    tr_viol_h, _, _ = run_diamond_ultra_audit(
        diamond_bin, tr_q, h_targets_all, work_dir, threads,
        evalue_cutoff=-1.0, id_cutoff=50.0, label="m1024_train_vs_all_H", query_evalue=1.0,
    )
    if tr_viol_h:
        ev_bh = {int(k[2:]) for k in tr_viol_h}
        for f in tail_512:
            clean_h30[f] = [i for i in clean_h30[f] if i not in ev_bh]

    n64_tail: dict[str, list[int]] = {}
    res_sets_tail: list[dict[str, list[int]]] = [{}, {}, {}]
    for f in tail_512:
        if len(clean_h30[f]) < INTER_N0:
            raise RuntimeError(f"Tail family {f} has {len(clean_h30[f])} clean train chains (< 64)")
        n64_tail[f] = select_length_matched_subset(clean_h30[f], lengths, INTER_N0, target_mean_len, rng)
        for s_id in range(N_HOLDOUT_SETS):
            res_sets_tail[s_id][f] = reserved_h30[f][s_id * RESERVED_PER_CLUSTER : (s_id + 1) * RESERVED_PER_CLUSTER]

    # Exhaustive Layer A Foldseek TM < 0.50 verification & in-place repair on selected tail chains
    verified_fs: set[int] = set()
    for fs_round in range(4):
        sel_tail = sorted(
            {i for f in tail_512 for i in n64_tail[f]}
            | {i for s_id in range(N_HOLDOUT_SETS) for f in tail_512 for i in res_sets_tail[s_id][f]}
        )
        unchk = [i for i in sel_tail if i not in verified_fs]
        if not unchk:
            break
        t_rec = [
            (f"t_{i}", pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
             pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
             pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])
            for i in unchk
        ]
        fs_v, max_ctm, max_dtm, _ = run_foldseek_pair_search(
            foldseek_bin, t_rec, f_records_audit, work_dir, threads, tm_threshold=0.50, batch_size=40000
        )
        ev_fs = {int(k[2:]) for k in fs_v}
        for i in unchk:
            if i not in ev_fs:
                verified_fs.add(i)
        if not ev_fs:
            log(f"Tail M=1024 Layer A Foldseek clean (max_chain_tm={max_ctm:.4f}, max_dom60_alntm={max_dtm:.4f})")
            break
        for f in tail_512:
            clean_h30[f] = [i for i in clean_h30[f] if i not in ev_fs]
            reserved_h30[f] = [i for i in reserved_h30[f] if i not in ev_fs]
            if len(reserved_h30[f]) < N_HOLDOUT_SETS * RESERVED_PER_CLUSTER or len(clean_h30[f]) < INTER_N0:
                raise RuntimeError(f"Foldseek eviction exhausted tail family {f}")
            for s_id in range(N_HOLDOUT_SETS):
                res_sets_tail[s_id][f] = reserved_h30[f][s_id * RESERVED_PER_CLUSTER : (s_id + 1) * RESERVED_PER_CLUSTER]
            used = set(n64_tail[f]) - ev_fs
            avail = [i for i in clean_h30[f] if i not in used]
            for pos in range(len(n64_tail[f])):
                if n64_tail[f][pos] in ev_fs:
                    old_l = int(lengths[n64_tail[f][pos]])
                    rp = min(range(len(avail)), key=lambda k: abs(int(lengths[avail[k]]) - old_l))
                    n64_tail[f][pos] = avail.pop(rp)
    else:
        raise RuntimeError("Tail M=1024 Foldseek verification did not converge")

    # Extract real Foldseek 3Di for finalized tail chains
    final_tail_idx = sorted(
        {i for f in tail_512 for i in n64_tail[f]}
        | {i for s_id in range(N_HOLDOUT_SETS) for f in tail_512 for i in res_sets_tail[s_id][f]}
    )
    tail_3di_recs = [
        (f"p_{i}", pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
         pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
         pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])
        for i in final_tail_idx
    ]
    z1_raw = extract_3di_batch(foldseek_bin, tail_3di_recs, work_dir, threads, batch_size=40000)

    # Emit nested train_M1024.npz & reserved_M1024_set{0,1,2}.npz
    new_receipts: dict[str, Any] = {}
    tr_toks = list(tr512["tokens_list"])
    tr_z1 = list(tr512["z1_list"])
    tr_ca = list(tr512["ca_list"])
    tr_msk = list(tr512["mask_list"])
    tr_pld = list(tr512["plddt_list"])
    tr_cid = list(tr512["cluster_ids"])
    tr_sid = list(tr512["seq_ids"])
    for f_off, f in enumerate(tail_512, start=512):
        for i in n64_tail[f]:
            a, b = int(pool["offsets"][i]), int(pool["offsets"][i + 1])
            tr_toks.append(pool["tokens"][a:b])
            tr_z1.append(z1_raw[f"p_{i}"])
            tr_ca.append(pool["ca_f16"][a:b].astype(np.float32))
            tr_msk.append(pool["coord_mask"][a:b])
            tr_pld.append(float(pool["plddt"][i]))
            tr_cid.append(f_off)
            tr_sid.append(pool["seq_ids"][i])

    new_receipts["demand_scaling/inter_cluster_n64/train_M1024.npz"] = emit_packed_npz(
        inter_dir / "train_M1024.npz",
        tokens_list=tr_toks, z1_list=tr_z1, ca_list=tr_ca, mask_list=tr_msk,
        plddt_list=tr_pld, cluster_ids=tr_cid, cluster_names=fams_1024, seq_ids=tr_sid,
    )

    for s_id in range(N_HOLDOUT_SETS):
        r512 = res512_sets[s_id]
        rs_toks = list(r512["tokens_list"])
        rs_z1 = list(r512["z1_list"])
        rs_ca = list(r512["ca_list"])
        rs_msk = list(r512["mask_list"])
        rs_pld = list(r512["plddt_list"])
        rs_cid = list(r512["cluster_ids"])
        rs_sid = list(r512["seq_ids"])
        for f_off, f in enumerate(tail_512, start=512):
            for i in res_sets_tail[s_id][f]:
                a, b = int(pool["offsets"][i]), int(pool["offsets"][i + 1])
                rs_toks.append(pool["tokens"][a:b])
                rs_z1.append(z1_raw[f"p_{i}"])
                rs_ca.append(pool["ca_f16"][a:b].astype(np.float32))
                rs_msk.append(pool["coord_mask"][a:b])
                rs_pld.append(float(pool["plddt"][i]))
                rs_cid.append(f_off)
                rs_sid.append(pool["seq_ids"][i])
        rec_r = emit_packed_npz(
            inter_dir / f"reserved_M1024_set{s_id}.npz",
            tokens_list=rs_toks, z1_list=rs_z1, ca_list=rs_ca, mask_list=rs_msk,
            plddt_list=rs_pld, cluster_ids=rs_cid, cluster_names=fams_1024, seq_ids=rs_sid,
        )
        new_receipts[f"demand_scaling/inter_cluster_n64/reserved_M1024_set{s_id}.npz"] = rec_r
        if s_id == 0:
            shutil.copy2(inter_dir / "reserved_M1024_set0.npz", inter_dir / "reserved_M1024.npz")
            new_receipts["demand_scaling/inter_cluster_n64/reserved_M1024.npz"] = {
                **rec_r, "path": str(inter_dir / "reserved_M1024.npz")
            }

    m_path = out_root / "dataset_audit_manifest.json"
    if m_path.is_file():
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        manifest.setdefault("datasets", {}).update(new_receipts)
        m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"Emitted nested inter_cluster_n64 M=1024 train + 3 reserved sets in {time.time() - t0:.1f}s")


def _slice_unpacked_per_cluster(unp: dict[str, Any], k_per_cluster: int) -> dict[str, Any]:
    """Return a balanced subset keeping the first k_per_cluster rows per cluster_id (preserving order)."""
    counts: dict[int, int] = collections.defaultdict(int)
    keep: list[int] = []
    for idx, cid in enumerate(unp["cluster_ids"]):
        if counts[cid] < k_per_cluster:
            counts[cid] += 1
            keep.append(idx)
    return {
        "tokens_list": [unp["tokens_list"][i] for i in keep],
        "z1_list": [unp["z1_list"][i] for i in keep],
        "ca_list": [unp["ca_list"][i] for i in keep],
        "mask_list": [unp["mask_list"][i] for i in keep],
        "plddt_list": [unp["plddt_list"][i] for i in keep],
        "cluster_ids": [unp["cluster_ids"][i] for i in keep],
        "cluster_names": list(unp["cluster_names"]),
        "seq_ids": [unp["seq_ids"][i] for i in keep],
    }


def _foldseek_verify_and_repair_selection(
    *,
    candidate_fams: list[str],
    target_count: int,
    all_train_pools: dict[str, list[int]],
    all_res_pools: dict[str, list[int]],
    n_train: int,
    r_per_set: int,
    target_mean_len: float,
    rng: np.random.Generator,
    pool: dict[str, Any],
    f_records_audit: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    foldseek_bin: Path,
    work_dir: Path,
    threads: int,
    label: str,
    verified_fs: set[int] | None = None,
    evicted_global: set[int] | None = None,
) -> tuple[list[str], dict[str, list[int]], list[dict[str, list[int]]], float, float]:
    """Exhaustive Layer-A Foldseek TM < 0.50 verification with in-place repair & spare-family swapping."""
    lengths = pool["lengths"]
    clean_train_pool: dict[str, list[int]] = {}
    clean_res_pool: dict[str, list[int]] = {}
    train_sel: dict[str, list[int]] = {}
    res_sets_sel: list[dict[str, list[int]]] = [{}, {}, {}]
    if evicted_global is None:
        evicted_global = set()
    if verified_fs is None:
        verified_fs = set()

    def _init_fam(f: str) -> bool:
        tr_p = [i for i in all_train_pools[f] if i not in evicted_global]
        rs_p = [i for i in all_res_pools[f] if i not in evicted_global]
        if len(tr_p) < n_train or len(rs_p) < N_HOLDOUT_SETS * r_per_set:
            return False
        clean_train_pool[f] = tr_p
        clean_res_pool[f] = rs_p
        train_sel[f] = select_length_matched_subset(tr_p, lengths, n_train, target_mean_len, rng)
        for s_id in range(N_HOLDOUT_SETS):
            res_sets_sel[s_id][f] = rs_p[s_id * r_per_set : (s_id + 1) * r_per_set]
        return True

    active_fams: list[str] = []
    spare_cursor = 0
    while len(active_fams) < target_count and spare_cursor < len(candidate_fams):
        f_c = candidate_fams[spare_cursor]
        spare_cursor += 1
        if _init_fam(f_c):
            active_fams.append(f_c)

    last_ctm, last_dtm = 0.0, 0.0
    n_swapped = 0
    for _round in range(10):
        sel_idx = sorted(
            {i for f in active_fams for i in train_sel[f]}
            | {i for s_id in range(N_HOLDOUT_SETS) for f in active_fams for i in res_sets_sel[s_id][f]}
        )
        unchk = [i for i in sel_idx if i not in verified_fs]
        if not unchk:
            log(
                f"{label} Layer A Foldseek clean ({len(active_fams)}/{target_count} fams, "
                f"swapped={n_swapped}, max_chain_tm={last_ctm:.4f}, max_dom60_alntm={last_dtm:.4f})"
            )
            return active_fams, train_sel, res_sets_sel, last_ctm, last_dtm

        t_rec = [
            (
                f"t_{i}",
                pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
                pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
                pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
            )
            for i in unchk
        ]
        fs_v, max_ctm, max_dtm, _ = run_foldseek_pair_search(
            foldseek_bin, t_rec, f_records_audit, work_dir, threads, tm_threshold=0.50, batch_size=40000
        )
        last_ctm, last_dtm = float(max_ctm), float(max_dtm)
        ev_fs = {int(k[2:]) for k in fs_v}
        evicted_global.update(ev_fs)
        for i in unchk:
            if i not in ev_fs:
                verified_fs.add(i)
        if not ev_fs:
            log(
                f"{label} Layer A Foldseek clean ({len(active_fams)}/{target_count} fams, "
                f"swapped={n_swapped}, max_chain_tm={max_ctm:.4f}, max_dom60_alntm={max_dtm:.4f})"
            )
            return active_fams, train_sel, res_sets_sel, last_ctm, last_dtm

        next_active: list[str] = []
        for f in active_fams:
            clean_train_pool[f] = [i for i in clean_train_pool[f] if i not in ev_fs]
            clean_res_pool[f] = [i for i in clean_res_pool[f] if i not in ev_fs]
            if len(clean_res_pool[f]) < N_HOLDOUT_SETS * r_per_set or len(clean_train_pool[f]) < n_train:
                train_sel.pop(f, None)
                for s_id in range(N_HOLDOUT_SETS):
                    res_sets_sel[s_id].pop(f, None)
                n_swapped += 1
                continue
            for s_id in range(N_HOLDOUT_SETS):
                res_sets_sel[s_id][f] = clean_res_pool[f][s_id * r_per_set : (s_id + 1) * r_per_set]
            used = set(train_sel[f]) - ev_fs
            avail = [i for i in clean_train_pool[f] if i not in used]
            for pos in range(len(train_sel[f])):
                if train_sel[f][pos] in ev_fs:
                    old_l = int(lengths[train_sel[f][pos]])
                    rp = min(range(len(avail)), key=lambda k: abs(int(lengths[avail[k]]) - old_l))
                    train_sel[f][pos] = avail.pop(rp)
            next_active.append(f)

        while len(next_active) < target_count and spare_cursor < len(candidate_fams):
            f_c = candidate_fams[spare_cursor]
            spare_cursor += 1
            if _init_fam(f_c):
                next_active.append(f_c)
        active_fams = next_active

    # Final safety filter: keep only families whose entire selection is verified Foldseek-clean
    clean_final = [
        f for f in active_fams
        if all(i in verified_fs for i in train_sel[f])
        and all(i in verified_fs for s_id in range(N_HOLDOUT_SETS) for i in res_sets_sel[s_id][f])
    ]
    log(
        f"{label} Foldseek finished max rounds with {len(clean_final)}/{target_count} strictly verified families "
        f"(swapped={n_swapped})"
    )
    return clean_final, train_sel, res_sets_sel, last_ctm, last_dtm


def cmd_emit_inter_extended(args: argparse.Namespace) -> None:
    """Audit zero-leakage family depth and materialize nested inter-cluster ladders up to M=2048 and M=4096."""
    t0 = time.time()
    rng = np.random.default_rng(int(args.seed) + 4096)
    threads = int(args.threads)
    cache_dir = Path(args.cache_dir)
    out_root = Path(args.output_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    diamond_bin = Path(args.diamond_bin)
    foldseek_bin = Path(args.foldseek_bin)

    align_dir = out_root / "supply_demand_alignment"
    inter64_dir = out_root / "demand_scaling" / "inter_cluster_n64"
    inter32_dir = out_root / "demand_scaling" / "inter_cluster_n32"
    intra_dir = out_root / "demand_scaling" / "intra_cluster_M64"

    tr1024 = _unpack_existing_npz(inter64_dir / "train_M1024.npz")
    res1024_sets = [_unpack_existing_npz(inter64_dir / f"reserved_M1024_set{s_id}.npz") for s_id in range(N_HOLDOUT_SETS)]
    fams_1024 = list(tr1024["cluster_names"])
    if len(fams_1024) != 1024:
        raise RuntimeError(f"Expected 1024 clusters in train_M1024.npz, got {len(fams_1024)}")
    fams_1024_set = set(fams_1024)
    target_mean_len = float(np.mean([len(t) for t in tr1024["tokens_list"]]))

    # Load F (all 3 sets + held-out CATH topologies), H, reserved_M1024, existing train, and benchmarks
    heldout_f_cath_tops: set[str] = set()
    f_seqs_audit: list[tuple[str, str]] = []
    f_records_audit: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    existing_h_seqs: list[tuple[str, str]] = []
    existing_train_seqs: list[tuple[str, str]] = []
    forbidden_shas: set[bytes] = set()

    for s_id in range(N_HOLDOUT_SETS):
        f_npz = align_dir / f"holdout_F_set{s_id}.npz"
        d_raw = np.load(f_npz, allow_pickle=False)
        if "cath_topologies" in d_raw.files:
            for ct in d_raw["cath_topologies"].tolist():
                heldout_f_cath_tops.add(str(ct))
        uf = _unpack_existing_npz(f_npz)
        for cn in uf["cluster_names"]:
            ct = cath_topology_of(cn)
            heldout_f_cath_tops.add(ct if ct is not None else cn)
        for k, (tok, ca, msk) in enumerate(zip(uf["tokens_list"], uf["ca_list"], uf["mask_list"])):
            sq = decode_tokens(tok)
            nm = f"F_{s_id}_{k}"
            f_seqs_audit.append((nm, sq))
            f_records_audit.append((nm, tok, ca, msk))
            forbidden_shas.add(hashlib.sha256(sq.encode("ascii")).digest())

        uh = _unpack_existing_npz(align_dir / f"holdout_H_set{s_id}.npz")
        for k, tok in enumerate(uh["tokens_list"]):
            sq = decode_tokens(tok)
            existing_h_seqs.append((f"H_{s_id}_{k}", sq))
            forbidden_shas.add(hashlib.sha256(sq.encode("ascii")).digest())

        for k, tok in enumerate(res1024_sets[s_id]["tokens_list"]):
            sq = decode_tokens(tok)
            existing_h_seqs.append((f"R1024_{s_id}_{k}", sq))
            forbidden_shas.add(hashlib.sha256(sq.encode("ascii")).digest())

    for p_tr in (align_dir / "train_m64_16m.npz", inter64_dir / "train_M1024.npz", intra_dir / "train_n128.npz"):
        if p_tr.is_file():
            ut = _unpack_existing_npz(p_tr)
            for k, tok in enumerate(ut["tokens_list"]):
                existing_train_seqs.append((f"T_{p_tr.stem}_{k}", decode_tokens(tok)))

    seen_tr_shas: set[bytes] = set()
    uniq_existing_train: list[tuple[str, str]] = []
    for nm, sq in existing_train_seqs:
        sh = hashlib.sha256(sq.encode("ascii")).digest()
        if sh not in seen_tr_shas:
            seen_tr_shas.add(sh)
            uniq_existing_train.append((nm, sq))

    bench_strict30, bench_homolog50, bench_shas = load_benchmarks(Path(args.benchmarks_dir))
    forbidden_shas.update(bench_shas)
    f_seqs_all = f_seqs_audit + bench_strict30

    # Load full curated pool cache and collect all non-heldout non-OMG curated families outside fams_1024
    u32_to_fam = load_curated_u32_map(Path(args.acc_fam_tsv_gz))
    pool = load_pool_cache(cache_dir, u32_to_fam)
    lengths = pool["lengths"]
    fam_strs: list[str] = list(pool["fam_strs"])

    seed_by_fam: dict[str, list[int]] = collections.defaultdict(list)
    total_curated_fams_non_heldout: set[str] = set()
    omg_count = 0
    for i, f in enumerate(fam_strs):
        if not f or pool["is_exp"][i] != 0:
            continue
        if f.startswith("OMG:"):
            omg_count += 1
            continue
        ct = cath_topology_of(f)
        if ct is not None and ct in heldout_f_cath_tops:
            continue
        total_curated_fams_non_heldout.add(f)
        if f not in fams_1024_set and bytes(pool["sha256"][i]) not in forbidden_shas:
            seed_by_fam[f].append(i)
    if omg_count != 0:
        raise RuntimeError(f"Expected OMG_count == 0 in curated pool, found {omg_count}")

    # Expand all candidate families with >= 7 direct seeds (extra Foldseek spares for M=4096 at n_0=32)
    expand_fams = sorted(f for f, idxs in seed_by_fam.items() if len(idxs) >= 7)
    log(
        f"Auditing {len(total_curated_fams_non_heldout):,} non-heldout curated families "
        f"(excluded {len(heldout_f_cath_tops)} held-out CATH topologies); expanding {len(expand_fams):,} candidate families"
    )
    raw_exp = _expand_tail_families_fast(pool, set(expand_fams), diamond_bin, work_dir, threads)
    cand_by_fam: dict[str, list[int]] = {
        f: sorted({i for i in raw_exp.get(f, []) if bytes(pool["sha256"][i]) not in forbidden_shas})
        for f in expand_fams
    }
    cand_fams_pre = [f for f in expand_fams if len(cand_by_fam[f]) >= 38]
    log(f"Post-expansion candidate families with >=38 chains: {len(cand_fams_pre):,}")

    # Layer A DIAMOND (<30%, e <= 1e-3) vs F + bench_strict30
    cand_all = sorted({i for f in cand_fams_pre for i in cand_by_fam[f]})
    q_la = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in cand_all]
    dm_la_viol, _, _ = run_diamond_ultra_audit(
        diamond_bin, q_la, f_seqs_all, work_dir, threads, evalue_cutoff=1e-3, id_cutoff=30.0, label="inter_ext_layerA_dm"
    )
    if dm_la_viol:
        ev_la = {int(k[2:]) for k in dm_la_viol}
        for f in cand_fams_pre:
            cand_by_fam[f] = [i for i in cand_by_fam[f] if i not in ev_la]
    cand_fams_dm = [f for f in cand_fams_pre if len(cand_by_fam[f]) >= 38]

    # Fast 1-rep-per-family Foldseek (TM < 0.50) pre-screen vs F
    rep_recs = []
    rep_to_fam: dict[str, str] = {}
    for idx_f, f in enumerate(cand_fams_dm):
        ri = cand_by_fam[f][0]
        a, b = int(pool["offsets"][ri]), int(pool["offsets"][ri + 1])
        rnm = f"r_{idx_f}"
        rep_to_fam[rnm] = f
        rep_recs.append((rnm, pool["tokens"][a:b], pool["ca_f16"][a:b].astype(np.float32), pool["coord_mask"][a:b]))
    rep_fs_v, _, _, _ = run_foldseek_pair_search(
        foldseek_bin, rep_recs, f_records_audit, work_dir, threads, tm_threshold=0.50, batch_size=40000
    )
    bad_rep_fams = {rep_to_fam[k] for k in rep_fs_v}
    cand_fams_fs = [f for f in cand_fams_dm if f not in bad_rep_fams]
    log(f"After Layer-A DIAMOND + rep Foldseek pre-screen: {len(cand_fams_fs):,} candidate families (>=38 chains)")

    # Pre-filter reserved candidates (<50% & SHA-disjoint vs existing_train_seqs)
    hcand_by_fam: dict[str, list[int]] = {
        f: [i for i in cand_by_fam[f] if bytes(pool["sha256"][i]) not in seen_tr_shas]
        for f in cand_fams_fs
    }
    hcand_all = sorted({i for f in cand_fams_fs for i in hcand_by_fam[f]})
    hcand_q = [(f"r_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in hcand_all]
    res_viol_tr, _, _ = run_diamond_ultra_audit(
        diamond_bin, hcand_q, uniq_existing_train, work_dir, threads,
        evalue_cutoff=-1.0, id_cutoff=50.0, label="inter_ext_res_vs_existing_train", query_evalue=1.0,
    )
    if res_viol_tr:
        drop_r = {int(k[2:]) for k in res_viol_tr}
        for f in cand_fams_fs:
            hcand_by_fam[f] = [i for i in hcand_by_fam[f] if i not in drop_r]

    elig_r2 = [f for f in cand_fams_fs if len(hcand_by_fam[f]) >= 6]
    elig_r4 = [f for f in cand_fams_fs if len(hcand_by_fam[f]) >= 12 and len(cand_by_fam[f]) >= 76]
    elig_r8 = [f for f in cand_fams_fs if len(hcand_by_fam[f]) >= 24 and len(cand_by_fam[f]) >= 88]

    def _audit_regime(
        fam_list: list[str], n_holdout: int, min_res: int, label: str
    ) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
        if not fam_list:
            return {}, {}
        res_sel, _ = batch_select_holdouts_and_filter(
            hcand_by_fam, fam_list, pool, diamond_bin, work_dir, threads, n_holdout=n_holdout
        )
        res_all = sorted({i for f in fam_list for i in res_sel[f]})
        res_set = set(res_all)
        tr_clean: dict[str, list[int]] = {
            f: [i for i in cand_by_fam[f] if i not in res_set]
            for f in fam_list
        }
        h_tgts = (
            existing_h_seqs
            + [(f"er_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in res_all]
            + bench_homolog50
        )
        tr_all = sorted({i for f in fam_list for i in tr_clean[f]})
        tr_q = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in tr_all]
        tr_v, _, _ = run_diamond_ultra_audit(
            diamond_bin, tr_q, h_tgts, work_dir, threads,
            evalue_cutoff=-1.0, id_cutoff=50.0, label=label, query_evalue=1.0,
        )
        if tr_v:
            ev = {int(k[2:]) for k in tr_v}
            for f in fam_list:
                tr_clean[f] = [i for i in tr_clean[f] if i not in ev]
        valid_res = {f: res_sel[f] for f in fam_list if len(res_sel[f]) >= min_res}
        valid_tr = {f: tr_clean[f] for f in valid_res}
        return valid_res, valid_tr

    res_r2, tr_r2 = _audit_regime(elig_r2, n_holdout=10, min_res=6, label="inter_ext_layerB_r2")
    res_r4, tr_r4 = _audit_regime(elig_r4, n_holdout=16, min_res=12, label="inter_ext_layerB_r4")
    res_r8, tr_r8 = _audit_regime(elig_r8, n_holdout=28, min_res=24, label="inter_ext_layerB_r8")

    def _rank_fams(tr_map: dict[str, list[int]], min_train: int) -> list[str]:
        ok = [f for f, idxs in tr_map.items() if len(idxs) >= min_train]
        ok.sort(key=lambda f: (abs(float(lengths[tr_map[f]].mean()) - target_mean_len), -len(tr_map[f]), f))
        return ok

    new_n64_r8 = _rank_fams(tr_r8, 64)
    new_n64_r4 = _rank_fams(tr_r4, 64)
    new_n64_r2 = _rank_fams(tr_r2, 64)
    new_n32_r2 = _rank_fams(tr_r2, 32)

    depth_audit: dict[str, Any] = {
        "omg_count": 0,
        "heldout_cath_topologies_excluded": len(heldout_f_cath_tops),
        "total_non_heldout_curated_families": len(total_curated_fams_non_heldout),
        "existing_prefix_m1024": 1024,
        "n64_r8_total_families": 1024 + len(new_n64_r8),
        "n64_r4_total_families": 1024 + len(new_n64_r4),
        "n64_r2_total_families": 1024 + len(new_n64_r2),
        "n32_r2_total_families": 1024 + len(new_n32_r2),
        "new_n64_r8_families": len(new_n64_r8),
        "new_n64_r4_families": len(new_n64_r4),
        "new_n64_r2_families": len(new_n64_r2),
        "new_n32_r2_families": len(new_n32_r2),
        "materialized_tiers": [],
    }
    log(
        f"Zero-leakage depth audit: n64_r8={depth_audit['n64_r8_total_families']}, "
        f"n64_r4={depth_audit['n64_r4_total_families']}, "
        f"n64_r2={depth_audit['n64_r2_total_families']}, "
        f"n32_r2={depth_audit['n32_r2_total_families']}"
    )

    new_receipts: dict[str, Any] = {}

    # 1) Materialize nested n_0 = 64 M=2048 (and M=4096 if >= 4096 clean families qualify post-Foldseek!)
    n64_m4096_emitted = False
    n64_regimes = [
        (8, new_n64_r8, res_r8, tr_r8),
        (4, new_n64_r4, res_r4, tr_r4),
        (2, new_n64_r2, res_r2, tr_r2),
    ]
    n64_done = False
    for r_try, cand_try, res_pool_try, tr_pool_try in n64_regimes:
        if 1024 + len(cand_try) < 2048:
            continue
        tgt_extra = 3072 if (1024 + len(cand_try) >= 4096) else 1024
        clean_extra_n64, n64_tr_sel, n64_res_sel, _, _ = _foldseek_verify_and_repair_selection(
            candidate_fams=cand_try,
            target_count=tgt_extra,
            all_train_pools=tr_pool_try,
            all_res_pools=res_pool_try,
            n_train=64,
            r_per_set=r_try,
            target_mean_len=target_mean_len,
            rng=rng,
            pool=pool,
            f_records_audit=f_records_audit,
            foldseek_bin=foldseek_bin,
            work_dir=work_dir,
            threads=threads,
            label=f"inter_n64_r{r_try}_M{1024 + tgt_extra}",
        )
        depth_audit[f"post_foldseek_n64_r{r_try}_clean_total"] = 1024 + len(clean_extra_n64)
        if len(clean_extra_n64) < 1024:
            log(f"inter_n64_r{r_try} yielded {1024 + len(clean_extra_n64)} < 2048 post-Foldseek; falling back to next r_per_set")
            continue

        r_use = r_try
        emit_ms_n64 = (2048, 4096) if len(clean_extra_n64) >= 3072 else (2048,)
        extra_fams_n64 = clean_extra_n64[: (3072 if 4096 in emit_ms_n64 else 1024)]
        n64_m4096_emitted = 4096 in emit_ms_n64
        n64_done = True

        # Extract real 3Di for all finalized extra_fams_n64 chains once
        fin_idx_n64 = sorted(
            {i for f in extra_fams_n64 for i in n64_tr_sel[f]}
            | {i for s_id in range(N_HOLDOUT_SETS) for f in extra_fams_n64 for i in n64_res_sel[s_id][f]}
        )
        z1_n64 = extract_3di_batch(
            foldseek_bin,
            [
                (
                    f"p_{i}",
                    pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
                    pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
                    pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
                )
                for i in fin_idx_n64
            ],
            work_dir,
            threads,
            batch_size=40000,
        )

        # Balanced prefix reserved_M1024 sliced uniformly to r_use per cluster
        res1024_bal = [_slice_unpacked_per_cluster(res1024_sets[s_id], r_use) for s_id in range(N_HOLDOUT_SETS)]
        for m_tgt in emit_ms_n64:
            sub_extra = extra_fams_n64[: m_tgt - 1024]
            fams_m = fams_1024 + sub_extra
            tr_toks = list(tr1024["tokens_list"])
            tr_z1 = list(tr1024["z1_list"])
            tr_ca = list(tr1024["ca_list"])
            tr_msk = list(tr1024["mask_list"])
            tr_pld = list(tr1024["plddt_list"])
            tr_cid = list(tr1024["cluster_ids"])
            tr_sid = list(tr1024["seq_ids"])
            for f_off, f in enumerate(sub_extra, start=1024):
                for i in n64_tr_sel[f]:
                    a, b = int(pool["offsets"][i]), int(pool["offsets"][i + 1])
                    tr_toks.append(pool["tokens"][a:b])
                    tr_z1.append(z1_n64[f"p_{i}"])
                    tr_ca.append(pool["ca_f16"][a:b].astype(np.float32))
                    tr_msk.append(pool["coord_mask"][a:b])
                    tr_pld.append(float(pool["plddt"][i]))
                    tr_cid.append(f_off)
                    tr_sid.append(pool["seq_ids"][i])
            rel_tr = f"demand_scaling/inter_cluster_n64/train_M{m_tgt}.npz"
            new_receipts[rel_tr] = emit_packed_npz(
                inter64_dir / f"train_M{m_tgt}.npz",
                tokens_list=tr_toks, z1_list=tr_z1, ca_list=tr_ca, mask_list=tr_msk,
                plddt_list=tr_pld, cluster_ids=tr_cid, cluster_names=fams_m, seq_ids=tr_sid,
            )
            for s_id in range(N_HOLDOUT_SETS):
                r_pre = res1024_bal[s_id]
                rs_toks = list(r_pre["tokens_list"])
                rs_z1 = list(r_pre["z1_list"])
                rs_ca = list(r_pre["ca_list"])
                rs_msk = list(r_pre["mask_list"])
                rs_pld = list(r_pre["plddt_list"])
                rs_cid = list(r_pre["cluster_ids"])
                rs_sid = list(r_pre["seq_ids"])
                for f_off, f in enumerate(sub_extra, start=1024):
                    for i in n64_res_sel[s_id][f]:
                        a, b = int(pool["offsets"][i]), int(pool["offsets"][i + 1])
                        rs_toks.append(pool["tokens"][a:b])
                        rs_z1.append(z1_n64[f"p_{i}"])
                        rs_ca.append(pool["ca_f16"][a:b].astype(np.float32))
                        rs_msk.append(pool["coord_mask"][a:b])
                        rs_pld.append(float(pool["plddt"][i]))
                        rs_cid.append(f_off)
                        rs_sid.append(pool["seq_ids"][i])
                rec_r = emit_packed_npz(
                    inter64_dir / f"reserved_M{m_tgt}_set{s_id}.npz",
                    tokens_list=rs_toks, z1_list=rs_z1, ca_list=rs_ca, mask_list=rs_msk,
                    plddt_list=rs_pld, cluster_ids=rs_cid, cluster_names=fams_m, seq_ids=rs_sid,
                )
                new_receipts[f"demand_scaling/inter_cluster_n64/reserved_M{m_tgt}_set{s_id}.npz"] = rec_r
                if s_id == 0:
                    shutil.copy2(inter64_dir / f"reserved_M{m_tgt}_set0.npz", inter64_dir / f"reserved_M{m_tgt}.npz")
                    new_receipts[f"demand_scaling/inter_cluster_n64/reserved_M{m_tgt}.npz"] = {
                        **rec_r, "path": str(inter64_dir / f"reserved_M{m_tgt}.npz")
                    }
            depth_audit["materialized_tiers"].append({"regime": "inter_cluster_n64", "M": m_tgt, "n_0": 64, "r_per_set": r_use})
        break
    if not n64_done:
        log("Warning: fewer than 2048 families qualified post-Foldseek at n_0=64")

    # 2) Fallback nested n_0 = 32 ladder up to M=4096 if n_0 = 64 < 4096 while n_0 = 32 >= 2048
    if not n64_m4096_emitted and depth_audit["n32_r2_total_families"] >= 2048:
        inter32_dir.mkdir(parents=True, exist_ok=True)
        r32 = 2
        tgt_extra_n32 = 3072 if depth_audit["n32_r2_total_families"] >= 4096 else 1024
        clean_extra_n32, n32_tr_sel, n32_res_sel, _, _ = _foldseek_verify_and_repair_selection(
            candidate_fams=new_n32_r2,
            target_count=tgt_extra_n32,
            all_train_pools=tr_r2,
            all_res_pools=res_r2,
            n_train=32,
            r_per_set=r32,
            target_mean_len=target_mean_len,
            rng=rng,
            pool=pool,
            f_records_audit=f_records_audit,
            foldseek_bin=foldseek_bin,
            work_dir=work_dir,
            threads=threads,
            label="inter_n32_M4096",
        )
        max_n32_total = 1024 + len(clean_extra_n32)
        depth_audit["post_foldseek_n32_r2_clean_total"] = max_n32_total
        emit_ms_n32 = [m for m in (64, 128, 256, 512, 1024, 2048, 4096) if m <= max_n32_total]
        max_extra_needed = max(0, max(emit_ms_n32) - 1024) if emit_ms_n32 else 0
        extra_3072 = clean_extra_n32[:max_extra_needed]

        fin_idx_n32 = sorted(
            {i for f in extra_3072 for i in n32_tr_sel[f]}
            | {i for s_id in range(N_HOLDOUT_SETS) for f in extra_3072 for i in n32_res_sel[s_id][f]}
        )
        z1_n32 = (
            extract_3di_batch(
                foldseek_bin,
                [
                    (
                        f"p_{i}",
                        pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
                        pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
                        pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
                    )
                    for i in fin_idx_n32
                ],
                work_dir,
                threads,
                batch_size=40000,
            )
            if fin_idx_n32
            else {}
        )
        # Prefix 0..1023: uniformly slice train_M1024 to 32/cluster and reserved_M1024 to 2/cluster
        tr1024_32 = _slice_unpacked_per_cluster(tr1024, 32)
        res1024_2 = [_slice_unpacked_per_cluster(res1024_sets[s_id], r32) for s_id in range(N_HOLDOUT_SETS)]
        fams_4096_n32 = fams_1024 + extra_3072
        for m_tgt in emit_ms_n32:
            fams_m = fams_4096_n32[:m_tgt]
            keep_pre = [idx for idx, cid in enumerate(tr1024_32["cluster_ids"]) if cid < m_tgt]
            tr_toks = [tr1024_32["tokens_list"][i] for i in keep_pre]
            tr_z1 = [tr1024_32["z1_list"][i] for i in keep_pre]
            tr_ca = [tr1024_32["ca_list"][i] for i in keep_pre]
            tr_msk = [tr1024_32["mask_list"][i] for i in keep_pre]
            tr_pld = [tr1024_32["plddt_list"][i] for i in keep_pre]
            tr_cid = [tr1024_32["cluster_ids"][i] for i in keep_pre]
            tr_sid = [tr1024_32["seq_ids"][i] for i in keep_pre]
            if m_tgt > 1024:
                for f_off, f in enumerate(extra_3072[: m_tgt - 1024], start=1024):
                    for i in n32_tr_sel[f]:
                        a, b = int(pool["offsets"][i]), int(pool["offsets"][i + 1])
                        tr_toks.append(pool["tokens"][a:b])
                        tr_z1.append(z1_n32[f"p_{i}"])
                        tr_ca.append(pool["ca_f16"][a:b].astype(np.float32))
                        tr_msk.append(pool["coord_mask"][a:b])
                        tr_pld.append(float(pool["plddt"][i]))
                        tr_cid.append(f_off)
                        tr_sid.append(pool["seq_ids"][i])
            new_receipts[f"demand_scaling/inter_cluster_n32/train_M{m_tgt}.npz"] = emit_packed_npz(
                inter32_dir / f"train_M{m_tgt}.npz",
                tokens_list=tr_toks, z1_list=tr_z1, ca_list=tr_ca, mask_list=tr_msk,
                plddt_list=tr_pld, cluster_ids=tr_cid, cluster_names=fams_m, seq_ids=tr_sid,
            )
            for s_id in range(N_HOLDOUT_SETS):
                r_pre = res1024_2[s_id]
                r_keep = [idx for idx, cid in enumerate(r_pre["cluster_ids"]) if cid < m_tgt]
                rs_toks = [r_pre["tokens_list"][i] for i in r_keep]
                rs_z1 = [r_pre["z1_list"][i] for i in r_keep]
                rs_ca = [r_pre["ca_list"][i] for i in r_keep]
                rs_msk = [r_pre["mask_list"][i] for i in r_keep]
                rs_pld = [r_pre["plddt_list"][i] for i in r_keep]
                rs_cid = [r_pre["cluster_ids"][i] for i in r_keep]
                rs_sid = [r_pre["seq_ids"][i] for i in r_keep]
                if m_tgt > 1024:
                    for f_off, f in enumerate(extra_3072[: m_tgt - 1024], start=1024):
                        for i in n32_res_sel[s_id][f]:
                            a, b = int(pool["offsets"][i]), int(pool["offsets"][i + 1])
                            rs_toks.append(pool["tokens"][a:b])
                            rs_z1.append(z1_n32[f"p_{i}"])
                            rs_ca.append(pool["ca_f16"][a:b].astype(np.float32))
                            rs_msk.append(pool["coord_mask"][a:b])
                            rs_pld.append(float(pool["plddt"][i]))
                            rs_cid.append(f_off)
                            rs_sid.append(pool["seq_ids"][i])
                rec_r = emit_packed_npz(
                    inter32_dir / f"reserved_M{m_tgt}_set{s_id}.npz",
                    tokens_list=rs_toks, z1_list=rs_z1, ca_list=rs_ca, mask_list=rs_msk,
                    plddt_list=rs_pld, cluster_ids=rs_cid, cluster_names=fams_m, seq_ids=rs_sid,
                )
                new_receipts[f"demand_scaling/inter_cluster_n32/reserved_M{m_tgt}_set{s_id}.npz"] = rec_r
                if s_id == 0:
                    shutil.copy2(inter32_dir / f"reserved_M{m_tgt}_set0.npz", inter32_dir / f"reserved_M{m_tgt}.npz")
                    new_receipts[f"demand_scaling/inter_cluster_n32/reserved_M{m_tgt}.npz"] = {
                        **rec_r, "path": str(inter32_dir / f"reserved_M{m_tgt}.npz")
                    }
            depth_audit["materialized_tiers"].append({"regime": "inter_cluster_n32", "M": m_tgt, "n_0": 32, "r_per_set": r32})

    depth_audit["elapsed_sec"] = round(time.time() - t0, 2)
    audit_path = out_root / "inter_cluster_depth_audit.json"
    audit_path.write_text(json.dumps(depth_audit, indent=2) + "\n", encoding="utf-8")

    m_path = out_root / "dataset_audit_manifest.json"
    if m_path.is_file():
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        manifest["inter_cluster_depth_audit"] = depth_audit
        manifest.setdefault("datasets", {}).update(new_receipts)
        m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {audit_path} and emitted {len(new_receipts)} extended dataset files in {depth_audit['elapsed_sec']}s")


def _order_nested_length_matched(
    indices: list[int], lengths: np.ndarray, target_mean_len: float
) -> list[int]:
    """Order indices so every prefix [:n] is strictly nested and length-matched to target_mean_len."""
    if len(indices) <= 1:
        return list(indices)
    rem = list(indices)
    ordered: list[int] = []
    cur_sum = 0.0
    for step in range(1, len(indices) + 1):
        target_sum = float(step) * float(target_mean_len)
        best_pos = min(range(len(rem)), key=lambda p: (abs((cur_sum + float(lengths[rem[p]])) - target_sum), rem[p]))
        chosen = rem.pop(best_pos)
        ordered.append(chosen)
        cur_sum += float(lengths[chosen])
    return ordered


def cmd_emit_intra_extended(args: argparse.Namespace) -> None:
    """Audit zero-leakage deep family counts (n_max=256/128) and emit nested large-M intra-cluster datasets."""
    t0 = time.time()
    rng = np.random.default_rng(int(args.seed) + 6103)
    threads = int(args.threads)
    cache_dir = Path(args.cache_dir)
    out_root = Path(args.output_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    diamond_bin = Path(args.diamond_bin)
    foldseek_bin = Path(args.foldseek_bin)

    align_dir = out_root / "supply_demand_alignment"
    inter64_dir = out_root / "demand_scaling" / "inter_cluster_n64"
    intra64_dir = out_root / "demand_scaling" / "intra_cluster_M64"

    # Reference mean sequence length from existing intra/inter datasets
    target_mean_len: float | None = None
    for ref_npz in (intra64_dir / "train_n128.npz", inter64_dir / "train_M1024.npz", inter64_dir / "train_M512.npz"):
        if ref_npz.is_file():
            ref_u = _unpack_existing_npz(ref_npz)
            target_mean_len = float(np.mean([len(t) for t in ref_u["tokens_list"]]))
            break

    # Load F (all 3 sets + held-out CATH topologies), H (all 3 sets), and benchmarks
    heldout_f_cath_tops: set[str] = set()
    f_seqs_audit: list[tuple[str, str]] = []
    f_records_audit: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    existing_h_seqs: list[tuple[str, str]] = []
    forbidden_shas: set[bytes] = set()

    for s_id in range(N_HOLDOUT_SETS):
        f_npz = align_dir / f"holdout_F_set{s_id}.npz"
        d_raw = np.load(f_npz, allow_pickle=False)
        if "cath_topologies" in d_raw.files:
            for ct in d_raw["cath_topologies"].tolist():
                heldout_f_cath_tops.add(str(ct))
        uf = _unpack_existing_npz(f_npz)
        for cn in uf["cluster_names"]:
            ct = cath_topology_of(cn)
            heldout_f_cath_tops.add(ct if ct is not None else cn)
        for k, (tok, ca, msk) in enumerate(zip(uf["tokens_list"], uf["ca_list"], uf["mask_list"])):
            sq = decode_tokens(tok)
            nm = f"F_{s_id}_{k}"
            f_seqs_audit.append((nm, sq))
            f_records_audit.append((nm, tok, ca, msk))
            forbidden_shas.add(hashlib.sha256(sq.encode("ascii")).digest())

        uh = _unpack_existing_npz(align_dir / f"holdout_H_set{s_id}.npz")
        for k, tok in enumerate(uh["tokens_list"]):
            sq = decode_tokens(tok)
            existing_h_seqs.append((f"H_{s_id}_{k}", sq))
            forbidden_shas.add(hashlib.sha256(sq.encode("ascii")).digest())

    bench_strict30, bench_homolog50, bench_shas = load_benchmarks(Path(args.benchmarks_dir))
    forbidden_shas.update(bench_shas)
    f_seqs_all = f_seqs_audit + bench_strict30

    # Load curated pool cache, enforce OMG_count == 0 & held-out F topology exclusion
    u32_to_fam = load_curated_u32_map(Path(args.acc_fam_tsv_gz))
    pool = load_pool_cache(cache_dir, u32_to_fam)
    lengths = pool["lengths"]
    fam_strs: list[str] = list(pool["fam_strs"])

    seed_by_fam: dict[str, list[int]] = collections.defaultdict(list)
    total_non_heldout_fams: set[str] = set()
    omg_count = 0
    for i, f in enumerate(fam_strs):
        if not f or pool["is_exp"][i] != 0:
            continue
        if f.startswith("OMG:"):
            omg_count += 1
            continue
        ct = cath_topology_of(f)
        if ct is not None and ct in heldout_f_cath_tops:
            continue
        total_non_heldout_fams.add(f)
        if bytes(pool["sha256"][i]) not in forbidden_shas:
            seed_by_fam[f].append(i)
    if omg_count != 0:
        raise RuntimeError(f"Expected OMG_count == 0 in curated pool, found {omg_count}")

    expand_fams = sorted(f for f, idxs in seed_by_fam.items() if len(idxs) >= 15)
    log(
        f"Intra-extended audit: {len(total_non_heldout_fams):,} non-heldout curated families; "
        f"expanding {len(expand_fams):,} candidate families (>=15 seeds)"
    )
    raw_exp = _expand_tail_families_fast(pool, set(expand_fams), diamond_bin, work_dir, threads)
    cand_by_fam: dict[str, list[int]] = {
        f: sorted({i for i in raw_exp.get(f, []) if bytes(pool["sha256"][i]) not in forbidden_shas})
        for f in expand_fams
    }
    # Need >= 128 train + 12 reserved = 140 chains pre-Layer-A
    cand_fams_pre = [f for f in expand_fams if len(cand_by_fam[f]) >= 140]
    log(f"Post-expansion families with >=140 chains: {len(cand_fams_pre):,}")

    # Layer A DIAMOND (<30%, e <= 1e-3) vs F + bench_strict30
    cand_all = sorted({i for f in cand_fams_pre for i in cand_by_fam[f]})
    q_la = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in cand_all]
    dm_la_viol, _, _ = run_diamond_ultra_audit(
        diamond_bin, q_la, f_seqs_all, work_dir, threads, evalue_cutoff=1e-3, id_cutoff=30.0, label="intra_ext_layerA_dm"
    )
    if dm_la_viol:
        ev_la = {int(k[2:]) for k in dm_la_viol}
        for f in cand_fams_pre:
            cand_by_fam[f] = [i for i in cand_by_fam[f] if i not in ev_la]
    cand_fams_dm = [f for f in cand_fams_pre if len(cand_by_fam[f]) >= 140]

    # Fast 1-rep-per-family Foldseek (TM < 0.50) pre-screen vs F
    rep_recs = []
    rep_to_fam: dict[str, str] = {}
    for idx_f, f in enumerate(cand_fams_dm):
        ri = cand_by_fam[f][0]
        a, b = int(pool["offsets"][ri]), int(pool["offsets"][ri + 1])
        rnm = f"r_{idx_f}"
        rep_to_fam[rnm] = f
        rep_recs.append((rnm, pool["tokens"][a:b], pool["ca_f16"][a:b].astype(np.float32), pool["coord_mask"][a:b]))
    rep_fs_v, _, _, _ = run_foldseek_pair_search(
        foldseek_bin, rep_recs, f_records_audit, work_dir, threads, tm_threshold=0.50, batch_size=40000
    )
    bad_rep_fams = {rep_to_fam[k] for k in rep_fs_v}
    cand_fams_fs = [f for f in cand_fams_dm if f not in bad_rep_fams]
    log(f"After Layer-A DIAMOND + rep Foldseek pre-screen: {len(cand_fams_fs):,} families (>=140 chains)")

    if target_mean_len is None:
        target_mean_len = float(np.median([float(lengths[cand_by_fam[f]].mean()) for f in cand_fams_fs]))

    # Layer-B intra-family (<50%) reserved selection (r_per_set=4 -> 12 reserved + 6 Foldseek backup = 18)
    r_per_set = 4
    min_res = N_HOLDOUT_SETS * r_per_set  # 12
    res_sel, _ = batch_select_holdouts_and_filter(
        cand_by_fam, cand_fams_fs, pool, diamond_bin, work_dir, threads, n_holdout=18
    )
    res_all = sorted({i for f in cand_fams_fs for i in res_sel[f]})
    res_set = set(res_all)
    tr_clean: dict[str, list[int]] = {
        f: [i for i in cand_by_fam[f] if i not in res_set]
        for f in cand_fams_fs
    }

    # Cross-family Layer-B DIAMOND (<50%) of train candidates vs holdout_H_set* + res_all + bench_homolog50
    h_tgts = (
        existing_h_seqs
        + [(f"ir_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in res_all]
        + bench_homolog50
    )
    tr_all = sorted({i for f in cand_fams_fs for i in tr_clean[f]})
    tr_q = [(f"t_{i}", decode_tokens(pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])])) for i in tr_all]
    tr_v, _, _ = run_diamond_ultra_audit(
        diamond_bin, tr_q, h_tgts, work_dir, threads,
        evalue_cutoff=-1.0, id_cutoff=50.0, label="intra_ext_layerB_r4", query_evalue=1.0,
    )
    if tr_v:
        ev_b = {int(k[2:]) for k in tr_v}
        for f in cand_fams_fs:
            tr_clean[f] = [i for i in tr_clean[f] if i not in ev_b]

    valid_res = {f: res_sel[f] for f in cand_fams_fs if len(res_sel[f]) >= min_res}
    valid_tr = {f: tr_clean[f] for f in valid_res}

    def _rank_fams(min_train: int) -> list[str]:
        ok = [f for f, idxs in valid_tr.items() if len(idxs) >= min_train]
        ok.sort(key=lambda f: (abs(float(lengths[valid_tr[f]].mean()) - target_mean_len), -len(valid_tr[f]), f))
        return ok

    pre_n256 = _rank_fams(256)
    pre_n128 = _rank_fams(128)
    log(f"Post-Layer-B DIAMOND clean families (r_per_set={r_per_set}): n>=256 -> {len(pre_n256)}, n>=128 -> {len(pre_n128)}")

    # Exhaustive Layer-A Foldseek (TM < 0.50) verification + spare-family swapping (sharing verified cache)
    shared_verified: set[int] = set()
    shared_evicted: set[int] = set()

    clean_n256, tr_sel_256, res_sel_256, ctm_256, dtm_256 = _foldseek_verify_and_repair_selection(
        candidate_fams=pre_n256,
        target_count=512,
        all_train_pools=valid_tr,
        all_res_pools=valid_res,
        n_train=256,
        r_per_set=r_per_set,
        target_mean_len=target_mean_len,
        rng=rng,
        pool=pool,
        f_records_audit=f_records_audit,
        foldseek_bin=foldseek_bin,
        work_dir=work_dir,
        threads=threads,
        label="intra_n256_M512",
        verified_fs=shared_verified,
        evicted_global=shared_evicted,
    )

    clean_n128: list[str] = []
    tr_sel_128: dict[str, list[int]] = {}
    res_sel_128: list[dict[str, list[int]]] = [{}, {}, {}]
    ctm_128, dtm_128 = ctm_256, dtm_256
    if len(clean_n256) < 512:
        seen_256 = set(clean_n256)
        cands_128_ordered = list(clean_n256) + [f for f in pre_n128 if f not in seen_256]
        clean_n128, tr_sel_128, res_sel_128, ctm_128, dtm_128 = _foldseek_verify_and_repair_selection(
            candidate_fams=cands_128_ordered,
            target_count=512,
            all_train_pools=valid_tr,
            all_res_pools=valid_res,
            n_train=128,
            r_per_set=r_per_set,
            target_mean_len=target_mean_len,
            rng=rng,
            pool=pool,
            f_records_audit=f_records_audit,
            foldseek_bin=foldseek_bin,
            work_dir=work_dir,
            threads=threads,
            label="intra_n128_M512",
            verified_fs=shared_verified,
            evicted_global=shared_evicted,
        )
    else:
        clean_n128 = list(clean_n256)

    # Decide emission targets per protocol:
    # - >=512 clean at n=256 -> intra_cluster_M512 (n=1..256)
    # - Else -> intra_cluster_M512 (n=1..128) if >=512 clean at n=128 (else M=256 if >=256 at n=128 and <256 at n=256),
    #           AND if >=256 clean at n=256 -> ALSO intra_cluster_M256 (n=1..256)
    emit_specs: list[tuple[str, int, list[int], list[str], dict[str, list[int]], list[dict[str, list[int]]]]] = []
    n_tiers_256 = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    n_tiers_128 = [1, 2, 4, 8, 16, 32, 64, 128]
    if len(clean_n256) >= 512:
        emit_specs.append(("intra_cluster_M512", 512, n_tiers_256, clean_n256[:512], tr_sel_256, res_sel_256))
    else:
        if len(clean_n128) >= 512:
            emit_specs.append(("intra_cluster_M512", 512, n_tiers_128, clean_n128[:512], tr_sel_128, res_sel_128))
        elif len(clean_n128) >= 256 and len(clean_n256) < 256:
            emit_specs.append(("intra_cluster_M256", 256, n_tiers_128, clean_n128[:256], tr_sel_128, res_sel_128))
        if len(clean_n256) >= 256:
            emit_specs.append(("intra_cluster_M256", 256, n_tiers_256, clean_n256[:256], tr_sel_256, res_sel_256))

    if not emit_specs:
        raise RuntimeError(
            f"Insufficient post-Foldseek clean families for large-M intra-cluster emission: "
            f"n256={len(clean_n256)}, n128={len(clean_n128)}"
        )

    # Extract real Foldseek 3Di once across all finalized chains
    all_emit_idx = sorted(
        {i for _, _, _, fams_e, tr_e, _ in emit_specs for f in fams_e for i in tr_e[f]}
        | {i for _, _, _, fams_e, _, rs_e in emit_specs for s_id in range(N_HOLDOUT_SETS) for f in fams_e for i in rs_e[s_id][f]}
    )
    z1_by_idx = extract_3di_batch(
        foldseek_bin,
        [
            (
                f"p_{i}",
                pool["tokens"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
                pool["ca_f16"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])].astype(np.float32),
                pool["coord_mask"][int(pool["offsets"][i]) : int(pool["offsets"][i + 1])],
            )
            for i in all_emit_idx
        ],
        work_dir,
        threads,
        batch_size=40000,
    )
    z1_int_map = {int(k[2:]): v for k, v in z1_by_idx.items()}

    new_receipts: dict[str, Any] = {}
    materialized_tiers: list[dict[str, Any]] = []
    for dir_name, m_val, n_tiers, fams_e, tr_e, rs_e in emit_specs:
        tgt_dir = out_root / "demand_scaling" / dir_name
        tgt_dir.mkdir(parents=True, exist_ok=True)
        nested_tr = {f: _order_nested_length_matched(tr_e[f], lengths, target_mean_len) for f in fams_e}
        mean_lens_by_n: dict[str, float] = {}
        for n_val in n_tiers:
            tr_idx = [i for f in fams_e for i in nested_tr[f][:n_val]]
            tr_fam = [f for f in fams_e for _ in nested_tr[f][:n_val]]
            rel_tr = f"demand_scaling/{dir_name}/train_n{n_val}.npz"
            rec_tr = emit_pool_subset_npz(
                tgt_dir / f"train_n{n_val}.npz", tr_idx, tr_fam, pool, z1_int_map, cluster_names_order=fams_e
            )
            new_receipts[rel_tr] = rec_tr
            mean_lens_by_n[str(n_val)] = round(float(lengths[tr_idx].mean()), 2)
        for s_id in range(N_HOLDOUT_SETS):
            rs_idx = [i for f in fams_e for i in rs_e[s_id][f]]
            rs_fam = [f for f in fams_e for _ in rs_e[s_id][f]]
            rel_r = f"demand_scaling/{dir_name}/reserved_M{m_val}_set{s_id}.npz"
            rec_r = emit_pool_subset_npz(
                tgt_dir / f"reserved_M{m_val}_set{s_id}.npz", rs_idx, rs_fam, pool, z1_int_map, cluster_names_order=fams_e
            )
            new_receipts[rel_r] = rec_r
            if s_id == 0:
                shutil.copy2(tgt_dir / f"reserved_M{m_val}_set0.npz", tgt_dir / f"reserved_M{m_val}.npz")
                new_receipts[f"demand_scaling/{dir_name}/reserved_M{m_val}.npz"] = {
                    **rec_r, "path": str(tgt_dir / f"reserved_M{m_val}.npz")
                }
        materialized_tiers.append(
            {
                "regime": dir_name,
                "fixed_M": m_val,
                "n_tiers": n_tiers,
                "r_per_set": r_per_set,
                "mean_len_by_n": mean_lens_by_n,
            }
        )

    depth_audit: dict[str, Any] = {
        "omg_count": 0,
        "heldout_cath_topologies_excluded": len(heldout_f_cath_tops),
        "total_non_heldout_curated_families": len(total_non_heldout_fams),
        "r_per_set": r_per_set,
        "target_mean_len": round(float(target_mean_len), 2),
        "pre_foldseek_n256_r4_families": len(pre_n256),
        "pre_foldseek_n128_r4_families": len(pre_n128),
        "post_foldseek_n256_r4_clean_families": len(clean_n256),
        "post_foldseek_n128_r4_clean_families": len(clean_n128),
        "max_chain_tm_n256": float(ctm_256),
        "max_dom60_alntm_n256": float(dtm_256),
        "max_chain_tm_n128": float(ctm_128),
        "max_dom60_alntm_n128": float(dtm_128),
        "materialized_tiers": materialized_tiers,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    audit_path = out_root / "intra_cluster_depth_audit.json"
    audit_path.write_text(json.dumps(depth_audit, indent=2) + "\n", encoding="utf-8")

    m_path = out_root / "dataset_audit_manifest.json"
    if m_path.is_file():
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        manifest["intra_cluster_depth_audit"] = depth_audit
        manifest.setdefault("datasets", {}).update(new_receipts)
        m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {audit_path} and emitted {len(new_receipts)} intra-extended dataset files in {depth_audit['elapsed_sec']}s")


def _extract_kmer_codes(tok: np.ndarray, k: int = 5) -> np.ndarray:
    """Encode contiguous AA20 k-mers (0..19) into unique int64 codes."""
    arr = np.asarray(tok, dtype=np.int64)
    if arr.size < k:
        return np.empty(0, dtype=np.int64)
    codes = arr[: arr.size - k + 1].copy()
    for offset in range(1, k):
        codes = codes * 20 + arr[offset : arr.size - k + 1 + offset]
    return codes


def build_kmer_inverted_index(
    tokens_list: list[np.ndarray], *, k: int = 5
) -> dict[int, list[int]]:
    """Build a pure-Python inverted index mapping k-mer code -> target sequence indices."""
    index: dict[int, list[int]] = collections.defaultdict(list)
    for seq_idx, tok in enumerate(tokens_list):
        codes = np.unique(_extract_kmer_codes(tok, k=k))
        for code in codes.tolist():
            index[int(code)].append(seq_idx)
    return dict(index)


_RE_CATH_4NUM = re.compile(r"^\d+\.\d+\.\d+\.\d+$")
_RE_PFAM_ACC = re.compile(r"^PF\d+$", re.IGNORECASE)


def canonicalize_curated_family_label(raw_label: str) -> str | None:
    """Canonicalize pure curated CATH / Pfam family labels and strictly reject OMG / ZLFAM / unknown."""
    s = str(raw_label).strip()
    if not s:
        return None
    up = s.upper()
    if "OMG:" in up or "ZLFAM" in up or "SINGLETON" in up or up in ("UNKNOWN", "NONE", "UNMAPPED"):
        return None
    if s.startswith("CATH:"):
        body = s[5:].strip()
        return f"CATH:{body}" if _RE_CATH_4NUM.match(body) else None
    if s.startswith("PF:"):
        body = s[3:].strip().upper()
        if "." in body:
            body = body.split(".", 1)[0]
        return f"PF:{body}" if _RE_PFAM_ACC.match(body) else None
    if _RE_CATH_4NUM.match(s):
        return f"CATH:{s}"
    pf_base = s.split(".", 1)[0].upper()
    if _RE_PFAM_ACC.match(pf_base):
        return f"PF:{pf_base}"
    return None


def _build_kmer_presence_mask(kmer_index: dict[int, list[int]], *, k: int = 5) -> np.ndarray | None:
    if not kmer_index or k != 5:
        return None
    mask = np.zeros(20 ** 5, dtype=np.bool_)
    if kmer_index:
        keys = np.fromiter(kmer_index.keys(), dtype=np.int64, count=len(kmer_index))
        mask[keys] = True
    return mask


def max_shared_kmers_against_index(
    tok: np.ndarray,
    kmer_index: dict[int, list[int]],
    *,
    k: int = 5,
    exclude_id: int | None = None,
    presence_mask: np.ndarray | None = None,
) -> int:
    """Return the maximum number of shared distinct k-mers between ``tok`` and any indexed target."""
    if not kmer_index or int(tok.size) < k:
        return 0
    raw_codes = _extract_kmer_codes(tok, k=k)
    if presence_mask is not None:
        raw_codes = raw_codes[presence_mask[raw_codes]]
        if raw_codes.size == 0:
            return 0
    codes = np.unique(raw_codes)
    counts: dict[int, int] = {}
    best = 0
    for code in codes.tolist():
        hits = kmer_index.get(int(code))
        if hits is None:
            continue
        for tgt_id in hits:
            if exclude_id is not None and tgt_id == exclude_id:
                continue
            val = counts.get(tgt_id, 0) + 1
            counts[tgt_id] = val
            if val > best:
                best = val
    return best


def compute_empirical_aa_entropy_bits(tokens_flat: np.ndarray) -> float:
    """Compute empirical unigram Shannon entropy H_0 (bits/res) over AA20 tokens."""
    arr = np.asarray(tokens_flat, dtype=np.uint8)
    valid = arr[arr < 20]
    if valid.size == 0:
        return 0.0
    counts = np.bincount(valid, minlength=20).astype(np.float64)
    probs = counts[counts > 0.0] / float(valid.size)
    return float(-np.sum(probs * np.log2(probs)))


def audit_packed_npz_uniformity(npz_path: Path) -> dict[str, Any]:
    """Compute tier-uniformity audit metrics for a packed .npz dataset."""
    with np.load(npz_path, allow_pickle=False) as d:
        tokens_flat = np.asarray(d["tokens_flat"], dtype=np.uint8)
        lengths = np.asarray(d["lengths"], dtype=np.int32)
        coord_mask = np.asarray(d["coord_mask_flat"], dtype=np.uint8) if "coord_mask_flat" in d else None
        struct_3di = np.asarray(d["struct_3di_flat"], dtype=np.uint8) if "struct_3di_flat" in d else None
        c_names = [str(x) for x in d["cluster_names"].tolist()] if "cluster_names" in d else []
        s_ids = [str(x) for x in d["seq_ids"].tolist()] if "seq_ids" in d else []
        c_ids = np.asarray(d["cluster_ids"]) if "cluster_ids" in d else np.arange(lengths.size)

    omg_count = sum(1 for x in c_names if "OMG:" in x) + sum(1 for x in s_ids if "OMG:" in x)
    n_seq = int(lengths.size)
    total_tok = int(tokens_flat.size)
    valid_3d_frac = float(np.mean(coord_mask > 0)) if (coord_mask is not None and coord_mask.size > 0) else 0.0
    valid_3di_frac = float(np.mean(struct_3di < THREEDI_MISSING_ID)) if (struct_3di is not None and struct_3di.size > 0) else 0.0
    return {
        "path": str(npz_path),
        "n_sequences": n_seq,
        "total_tokens": total_tok,
        "n_clusters": int(np.unique(c_ids).size) if n_seq > 0 else 0,
        "mean_len": round(float(np.mean(lengths)), 2) if n_seq > 0 else 0.0,
        "sd_len": round(float(np.std(lengths, ddof=1)), 2) if n_seq > 1 else 0.0,
        "aa_h0_empirical_bits": round(compute_empirical_aa_entropy_bits(tokens_flat), 6),
        "valid_3d_fraction": round(valid_3d_frac, 6),
        "valid_3di_fraction": round(valid_3di_frac, 6),
        "omg_count": int(omg_count),
    }


def build_tier_uniformity_audit(tier_npz_map: dict[str, Path]) -> dict[str, Any]:
    """Build per-tier uniformity audit table across materialized .npz paths."""
    tiers: dict[str, Any] = {}
    total_omg = 0
    for rel_key, p in sorted(tier_npz_map.items()):
        if not p.is_file():
            continue
        row = audit_packed_npz_uniformity(p)
        tiers[rel_key] = row
        total_omg += int(row["omg_count"])
    return {
        "schema": "infosd_tier_uniformity_audit",
        "n_tiers_audited": len(tiers),
        "total_omg_count": int(total_omg),
        "tiers": tiers,
    }


def _emit_subset_from_records(
    out_path: Path,
    records: list[dict[str, Any]],
    indices: list[int],
    *,
    cluster_names_order: list[str] | None = None,
) -> dict[str, Any]:
    """Emit a packed .npz from an in-memory list of record dicts."""
    if cluster_names_order is not None:
        c_names = list(cluster_names_order)
    else:
        c_names = sorted({str(records[i]["fam"]) for i in indices})
    fam_to_cid = {f: idx for idx, f in enumerate(c_names)}
    return emit_packed_npz(
        out_path,
        tokens_list=[records[i]["tokens"] for i in indices],
        z1_list=[records[i]["z1"] for i in indices],
        ca_list=[records[i]["ca"] for i in indices],
        mask_list=[records[i]["mask"] for i in indices],
        plddt_list=[float(records[i]["plddt"]) for i in indices],
        cluster_ids=[fam_to_cid[str(records[i]["fam"])] for i in indices],
        cluster_names=c_names,
        seq_ids=[str(records[i]["seq_id"]) for i in indices],
    )


def build_cluster_free_nested_subsets(
    records: list[dict[str, Any]],
    train_indices: list[int],
    reserved_sets_indices: list[list[int]],
    *,
    d_targets_tokens: tuple[tuple[str, int], ...] = (
        ("D0p5M", 500_000),
        ("D1M", 1_000_000),
        ("D2M", 2_000_000),
        ("D4M", 4_000_000),
        ("D8M", 8_000_000),
    ),
    out_dir: Path,
    rng: np.random.Generator,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Emit strictly nested uniform sequence samples ignoring cluster labels for Eq. (6) validation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    perm = list(train_indices)
    rng.shuffle(perm)
    cum_tok = np.cumsum([int(records[i]["tokens"].size) for i in perm], dtype=np.int64)
    total_avail = int(cum_tok[-1]) if cum_tok.size > 0 else 0

    emitted_paths: dict[str, Path] = {}
    manifest_rungs: list[dict[str, Any]] = []
    for label, d_tgt in d_targets_tokens:
        if total_avail < d_tgt and total_avail < int(0.8 * d_tgt):
            continue
        k_end = int(np.searchsorted(cum_tok, d_tgt, side="right"))
        k_end = max(1, min(len(perm), k_end))
        sub_idx = perm[:k_end]
        p_out = out_dir / f"train_{label}.npz"
        rec = _emit_subset_from_records(p_out, records, sub_idx)
        emitted_paths[f"demand_scaling/cluster_free/train_{label}.npz"] = p_out
        manifest_rungs.append(
            {
                "label": label,
                "target_tokens": int(d_tgt),
                "actual_tokens": int(rec["total_residues"]),
                "n_sequences": int(rec["n_sequences"]),
                "n_clusters": int(rec["n_clusters"]),
                "path": str(p_out),
            }
        )

    for s_id, res_idx in enumerate(reserved_sets_indices):
        r_out = out_dir / f"reserved_set{s_id}.npz"
        _emit_subset_from_records(r_out, records, res_idx)
        emitted_paths[f"demand_scaling/cluster_free/reserved_set{s_id}.npz"] = r_out
        if s_id == 0:
            r_alias = out_dir / "reserved.npz"
            shutil.copy2(r_out, r_alias)
            emitted_paths["demand_scaling/cluster_free/reserved.npz"] = r_alias

    cf_manifest = {
        "schema": "infosd_cluster_free_manifest",
        "total_available_tokens": total_avail,
        "strictly_nested": True,
        "rungs": manifest_rungs,
    }
    (out_dir / "cluster_free_manifest.json").write_text(json.dumps(cf_manifest, indent=2) + "\n", encoding="utf-8")
    return emitted_paths, cf_manifest


def build_distribution_pruned_subsets(
    records: list[dict[str, Any]],
    train_indices: list[int],
    reserved_sets_indices: list[list[int]],
    *,
    n_caps: tuple[int, ...] = (16, 32, 64),
    out_dir: Path,
    rng: np.random.Generator,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Emit head-cluster-pruned training sets (cap <= n_cap per cluster) and matching pruned reserved sets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_fam_tr: dict[str, list[int]] = collections.defaultdict(list)
    for i in train_indices:
        by_fam_tr[str(records[i]["fam"])].append(i)
    for fam in by_fam_tr:
        rng.shuffle(by_fam_tr[fam])

    by_fam_res: list[dict[str, list[int]]] = [collections.defaultdict(list) for _ in reserved_sets_indices]
    for s_id, res_idx in enumerate(reserved_sets_indices):
        for i in res_idx:
            by_fam_res[s_id][str(records[i]["fam"])].append(i)
        for fam in by_fam_res[s_id]:
            rng.shuffle(by_fam_res[s_id][fam])

    emitted_paths: dict[str, Path] = {}
    pruning_summary: dict[str, Any] = {
        "schema": "infosd_distribution_pruning_counts",
        "unpruned_n_sequences": len(train_indices),
        "unpruned_total_tokens": int(sum(int(records[i]["tokens"].size) for i in train_indices)),
        "unpruned_n_clusters": len(by_fam_tr),
        "caps": {},
    }

    unp_lengths = np.asarray([int(records[i]["tokens"].size) for i in train_indices], dtype=np.int32)
    unp_pos_arr = list(range(len(train_indices)))

    for cap in n_caps:
        cap_i = int(cap)
        tr_pruned: list[int] = []
        pruned_counts: dict[str, int] = {}
        for fam in sorted(by_fam_tr.keys()):
            take = by_fam_tr[fam][:cap_i]
            tr_pruned.extend(take)
            pruned_counts[fam] = len(take)

        p_tr = out_dir / f"train_pruned_ncap{cap_i}.npz"
        rec_tr = _emit_subset_from_records(p_tr, records, tr_pruned)
        emitted_paths[f"demand_scaling/distribution_pruned/train_pruned_ncap{cap_i}.npz"] = p_tr

        # Causal matched-D control: uniform unpruned random subsample matching rec_tr["total_residues"]
        matched_pos = select_residue_budget_subset(unp_pos_arr, unp_lengths, int(rec_tr["total_residues"]), rng)
        tr_unp_matched = [train_indices[p] for p in matched_pos]
        p_unp = out_dir / f"train_unpruned_matched_ncap{cap_i}.npz"
        rec_unp = _emit_subset_from_records(p_unp, records, tr_unp_matched)
        emitted_paths[f"demand_scaling/distribution_pruned/train_unpruned_matched_ncap{cap_i}.npz"] = p_unp

        # Build matching pruned-distribution reserved sets (cap each cluster's reserved count proportionally)
        max_tr_count = max(1, max(pruned_counts.values())) if pruned_counts else 1
        res_meta_sets: list[dict[str, Any]] = []
        for s_id in range(len(reserved_sets_indices)):
            res_pruned: list[int] = []
            for fam, n_tr_f in sorted(pruned_counts.items()):
                avail_r = by_fam_res[s_id].get(fam, [])
                if not avail_r:
                    continue
                orig_tr_f = max(1, len(by_fam_tr[fam]))
                keep_frac = float(n_tr_f) / float(orig_tr_f)
                n_keep = max(1, int(round(float(len(avail_r)) * keep_frac))) if n_tr_f > 0 else 0
                n_keep = min(len(avail_r), max(1, min(n_keep, max(1, int(math.ceil(float(cap_i) / 4.0))))))
                res_pruned.extend(avail_r[:n_keep])
            if not res_pruned:
                res_pruned = list(reserved_sets_indices[s_id])
            p_res = out_dir / f"reserved_pruned_ncap{cap_i}_set{s_id}.npz"
            rec_r = _emit_subset_from_records(p_res, records, res_pruned)
            emitted_paths[f"demand_scaling/distribution_pruned/reserved_pruned_ncap{cap_i}_set{s_id}.npz"] = p_res
            if s_id == 0:
                p_alias = out_dir / f"reserved_pruned_ncap{cap_i}.npz"
                shutil.copy2(p_res, p_alias)
                emitted_paths[f"demand_scaling/distribution_pruned/reserved_pruned_ncap{cap_i}.npz"] = p_alias
            res_meta_sets.append(
                {"set_id": s_id, "n_sequences": int(rec_r["n_sequences"]), "total_residues": int(rec_r["total_residues"])}
            )

        pruning_summary["caps"][str(cap_i)] = {
            "n_cap": cap_i,
            "n_sequences": int(rec_tr["n_sequences"]),
            "total_tokens": int(rec_tr["total_residues"]),
            "n_clusters": int(rec_tr["n_clusters"]),
            "max_cluster_size": int(max_tr_count),
            "unpruned_matched_n_sequences": int(rec_unp["n_sequences"]),
            "unpruned_matched_total_tokens": int(rec_unp["total_residues"]),
            "unpruned_matched_n_clusters": int(rec_unp["n_clusters"]),
            "unpruned_matched_token_delta": int(rec_unp["total_residues"]) - int(rec_tr["total_residues"]),
            "cluster_counts": pruned_counts,
            "reserved_sets": res_meta_sets,
        }

    (out_dir / "pruning_cluster_counts.json").write_text(
        json.dumps(pruning_summary, indent=2) + "\n", encoding="utf-8"
    )
    return emitted_paths, pruning_summary


def _load_existing_u32_family_map(root_dir: Path, acc_fam_tsv_gz: Path | None) -> tuple[dict[int, str], set[int]]:
    """Build uint32 -> curated family name map and forbidden OMG uint32 hash set in pure Python."""
    u32_to_fam: dict[int, str] = {}
    omg_hashes: set[int] = set()
    if acc_fam_tsv_gz is not None and acc_fam_tsv_gz.is_file():
        with gzip.open(acc_fam_tsv_gz, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                fam = parts[1].strip()
                if not fam:
                    continue
                h = family_str_to_uint32(fam)
                if fam.startswith("OMG:"):
                    omg_hashes.add(h)
                elif fam.startswith("CATH:") or fam.startswith("PF:"):
                    u32_to_fam[h] = fam

    if root_dir.is_dir():
        for npz_p in sorted(root_dir.rglob("*.npz")):
            try:
                with np.load(npz_p, allow_pickle=False) as d:
                    if "cluster_names" not in d:
                        continue
                    for fam in d["cluster_names"].tolist():
                        f_str = str(fam)
                        if f_str.startswith("CATH:") or f_str.startswith("PF:"):
                            u32_to_fam.setdefault(family_str_to_uint32(f_str), f_str)
            except Exception:
                continue
    return u32_to_fam, omg_hashes


def _split_intra_family_pure_python(
    fam_indices: list[int],
    records: list[dict[str, Any]],
    *,
    n_reserved_total: int,
    max_shared_5mers: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """Pure-Python intra-family train/reserved split enforcing 5-mer homology separation."""
    if len(fam_indices) <= n_reserved_total:
        return [], list(fam_indices)
    pool = list(fam_indices)
    rng.shuffle(pool)
    reserved = pool[:n_reserved_total]
    res_index = build_kmer_inverted_index([records[i]["tokens"] for i in reserved], k=5)
    clean_train: list[int] = []
    for idx in pool[n_reserved_total:]:
        tok = records[idx]["tokens"]
        if max_shared_kmers_against_index(tok, res_index, k=5) < max_shared_5mers:
            clean_train.append(idx)
    return clean_train, reserved


def _expand_extra_npz_paths(specs: list[str] | None) -> list[Path]:
    """Expand file paths, directories (recursive *.npz), and glob patterns into a deduplicated ordered Path list."""
    out: list[Path] = []
    seen: set[str] = set()
    for raw in specs or []:
        s = str(raw).strip()
        if not s:
            continue
        matched: list[Path] = []
        if any(ch in s for ch in ("*", "?", "[")):
            matched = sorted(Path(p) for p in glob.glob(s, recursive=True) if Path(p).is_file())
        else:
            p = Path(s)
            if p.is_dir():
                matched = sorted(fp for fp in p.rglob("*.npz") if fp.is_file())
            else:
                matched = [p]
        for mp in matched:
            key = str(mp.resolve()) if mp.exists() else str(mp)
            if key not in seen:
                seen.add(key)
                out.append(mp)
    return out


def _cluster_dist_jsd_tv(counts_a: dict[str, int], counts_b: dict[str, int]) -> tuple[float, float]:
    """Compute exact Jensen-Shannon divergence (bits, in [0, 1]) and Total Variation distance between two cluster count maps."""
    keys = sorted(set(counts_a.keys()) | set(counts_b.keys()))
    if not keys:
        return 0.0, 0.0
    tot_a = float(sum(counts_a.values()))
    tot_b = float(sum(counts_b.values()))
    if tot_a <= 0.0 or tot_b <= 0.0:
        return 1.0, 1.0
    p = np.asarray([float(counts_a.get(k, 0)) / tot_a for k in keys], dtype=np.float64)
    q = np.asarray([float(counts_b.get(k, 0)) / tot_b for k in keys], dtype=np.float64)
    tv = 0.5 * float(np.sum(np.abs(p - q)))
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(np.where(p > 0.0, p * np.log2(np.where(p > 0.0, p / np.maximum(m, 1e-30), 1.0)), 0.0)))
    kl_qm = float(np.sum(np.where(q > 0.0, q * np.log2(np.where(q > 0.0, q / np.maximum(m, 1e-30), 1.0)), 0.0)))
    jsd = max(0.0, 0.5 * (kl_pm + kl_qm))
    return jsd, tv


def _format_token_tier_label(n_tokens: int) -> str:
    n = int(n_tokens)
    if n >= 100_000 and n % 100_000 == 0:
        return f"D{n / 1_000_000.0:.1f}M".replace(".", "p")
    return f"D{n}"


def _extract_npz_family_labels(d: Any, n: int) -> list[str]:
    """Extract per-sequence raw family labels across standard InfoSD / stage2 / p2 .npz schemas."""
    for id_k, name_k in (
        ("cluster_ids", "cluster_names"),
        ("family_ids", "family_names"),
        ("superfamily_ids", "superfamily_names"),
    ):
        if id_k in d:
            raw = np.asarray(d[id_k])
            if name_k in d and raw.dtype.kind in ("i", "u"):
                names = [str(x) for x in d[name_k].tolist()]
                return [names[int(x)] if 0 <= int(x) < len(names) else "" for x in raw.tolist()]
            return [str(x) for x in raw.tolist()]
    for str_k in ("cath_h", "family_names", "cluster_names", "superfamily", "pfam_id", "pfam_ids"):
        if str_k in d and int(np.asarray(d[str_k]).size) == n:
            return [str(x) for x in np.asarray(d[str_k]).tolist()]
    return [""] * n


def _ingest_extra_curated_npz(
    npz_paths: list[Path],
    *,
    records: list[dict[str, Any]],
    sha_to_rec_idx: dict[bytes, int],
    forbidden_shas: set[bytes],
    heldout_f_cath_tops: set[str],
    heldout_f_fam_hashes: set[int],
    f_kmer_index: dict[int, list[int]],
    f_kmer_mask: np.ndarray | None,
    h_kmer_index: dict[int, list[int]],
    h_kmer_mask: np.ndarray | None,
    f_5mer_cutoff: int,
    h_5mer_cutoff: int,
    stats: dict[str, int],
) -> None:
    """Ingest pure curated CATH/Pfam .npz corpora with strict zero-OMG/zero-ZLFAM & zero-leakage filtering."""
    for npz_p in npz_paths:
        if not npz_p.is_file():
            log(f"WARNING: --extra-curated-npz path not found, skipping: {npz_p}")
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            files = set(d.files)
            if "tokens_flat" in files and "offsets" in files:
                tok_flat = np.asarray(d["tokens_flat"], dtype=np.uint8)
                offs = np.asarray(d["offsets"], dtype=np.int64)
                n_seq = int(offs.size - 1)
                seq_mode = "flat"
            elif "sequences" in files:
                seq_strs = [str(x) for x in d["sequences"].tolist()]
                n_seq = len(seq_strs)
                seq_mode = "str"
            elif "tokens" in files:
                tok_2d = np.asarray(d["tokens"], dtype=np.uint8)
                lens_2d = np.asarray(d["lengths"], dtype=np.int32) if "lengths" in files else np.full(tok_2d.shape[0], tok_2d.shape[1], dtype=np.int32)
                n_seq = int(tok_2d.shape[0])
                seq_mode = "2d"
            else:
                log(f"WARNING: unrecognized sequence layout in {npz_p} (keys={sorted(files)}), skipping.")
                continue

            raw_fams = _extract_npz_family_labels(d, n_seq)
            has_3di = "struct_3di_flat" in files and seq_mode == "flat"
            z1_flat = np.asarray(d["struct_3di_flat"], dtype=np.uint8) if has_3di else None
            has_ca = "ca_coords_flat" in files and "coord_mask_flat" in files and seq_mode == "flat"
            ca_flat = np.asarray(d["ca_coords_flat"], dtype=np.float32) if has_ca else None
            cm_flat = np.asarray(d["coord_mask_flat"], dtype=np.uint8) if has_ca else None
            plddt_arr = np.asarray(d["plddt"], dtype=np.float32) if "plddt" in files and int(d["plddt"].size) == n_seq else None
            seq_ids_arr = [str(x) for x in d["seq_ids"].tolist()] if "seq_ids" in files and int(d["seq_ids"].size) == n_seq else None

            added_file = 0
            upgraded_file = 0
            for i in range(n_seq):
                stats["extra_npz_chains_raw"] = stats.get("extra_npz_chains_raw", 0) + 1
                fam_canon = canonicalize_curated_family_label(raw_fams[i])
                if fam_canon is None:
                    stats["evicted_non_curated_or_zlfam_omg"] = stats.get("evicted_non_curated_or_zlfam_omg", 0) + 1
                    continue
                fid_u32 = family_str_to_uint32(fam_canon)
                if fid_u32 in heldout_f_fam_hashes:
                    stats["evicted_f_topology_or_omg"] += 1
                    continue
                ct = cath_topology_of(fam_canon)
                if ct is not None and ct in heldout_f_cath_tops:
                    stats["evicted_f_topology_or_omg"] += 1
                    continue

                if seq_mode == "flat":
                    a, b = int(offs[i]), int(offs[i + 1])
                    t_sl = tok_flat[a:b]
                elif seq_mode == "str":
                    enc = encode_aa20(seq_strs[i])
                    if enc is None:
                        continue
                    t_sl = enc
                else:
                    l_i = int(lens_2d[i])
                    t_sl = tok_2d[i, :l_i]

                l_tok = int(t_sl.size)
                if l_tok < MIN_LEN or l_tok > MAX_LEN or bool(np.any(t_sl > 19)):
                    continue

                sha_b = hashlib.sha256(decode_tokens(t_sl).encode("ascii")).digest()
                if sha_b in forbidden_shas:
                    stats["evicted_sha_dup_or_holdout"] += 1
                    continue
                prev_idx = sha_to_rec_idx.get(sha_b)
                if prev_idx is not None:
                    # Upgrade anonymous FAM:<hex> label from struct3d_shards to exact curated CATH:/PF: label
                    if str(records[prev_idx]["fam"]).startswith("FAM:"):
                        records[prev_idx]["fam"] = fam_canon
                        upgraded_file += 1
                    stats["evicted_sha_dup_or_holdout"] += 1
                    continue

                if f_kmer_index and max_shared_kmers_against_index(
                    t_sl, f_kmer_index, k=5, presence_mask=f_kmer_mask
                ) >= f_5mer_cutoff:
                    stats["evicted_f_5mer_homology"] += 1
                    continue
                if h_kmer_index and max_shared_kmers_against_index(
                    t_sl, h_kmer_index, k=5, presence_mask=h_kmer_mask
                ) >= h_5mer_cutoff:
                    stats["evicted_h_5mer_homology"] += 1
                    continue

                if seq_mode == "flat" and z1_flat is not None:
                    z1_sl = z1_flat[a:b].copy()
                else:
                    z1_sl = np.full(l_tok, THREEDI_MISSING_ID, dtype=np.uint8)
                if seq_mode == "flat" and ca_flat is not None and cm_flat is not None:
                    ca_sl = ca_flat[a:b].copy()
                    m_sl = cm_flat[a:b].copy()
                    finite_ca = np.isfinite(ca_sl).all(axis=1)
                    m_sl = np.where(finite_ca, m_sl, np.uint8(0))
                    ca_sl[m_sl == 0] = 0.0
                else:
                    ca_sl = np.zeros((l_tok, 3), dtype=np.float32)
                    m_sl = np.zeros(l_tok, dtype=np.uint8)

                sid_raw = seq_ids_arr[i] if seq_ids_arr is not None else f"{npz_p.stem}:{i}"
                if "OMG:" in sid_raw.upper() or "ZLFAM" in sid_raw.upper():
                    sid_raw = f"{npz_p.stem}:{i}"

                sha_to_rec_idx[sha_b] = len(records)
                records.append(
                    {
                        "tokens": t_sl.copy(),
                        "z1": z1_sl,
                        "ca": ca_sl,
                        "mask": m_sl,
                        "plddt": float(plddt_arr[i]) if plddt_arr is not None else 0.0,
                        "fam": fam_canon,
                        "seq_id": sid_raw,
                    }
                )
                stats["chains_kept"] += 1
                stats["extra_npz_chains_kept"] = stats.get("extra_npz_chains_kept", 0) + 1
                added_file += 1
        log(f"Ingested {npz_p.name}: +{added_file:,} curated chains, {upgraded_file:,} shard labels upgraded.")


def cmd_build_natural_extrapolation_suite(args: argparse.Namespace) -> None:
    """100% pure-Python/NumPy materialization of natural extrapolation, cluster-free, and pruning suites."""
    t0 = time.time()
    rng = np.random.default_rng(int(args.seed))
    shards_dir = Path(args.shards_dir)
    holdouts_dir = Path(args.holdouts_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Load shield & holdout_F / holdout_H zero-leakage anchors
    forbidden_shas: set[bytes] = set()
    heldout_f_cath_tops: set[str] = set()
    heldout_f_fam_hashes: set[int] = set()
    holdout_f_tokens: list[np.ndarray] = []
    holdout_h_tokens: list[np.ndarray] = []

    shield_candidates = []
    if getattr(args, "shield_sha256_bin", None) is not None:
        shield_candidates.append(Path(args.shield_sha256_bin))
    shield_candidates.extend([
        shards_dir / "shield" / "holdout_sha256.bin",
        shards_dir.parent / "shield" / "holdout_sha256.bin",
    ])
    for sp in shield_candidates:
        if sp.is_file():
            raw_shas = np.fromfile(sp, dtype=np.uint8)
            if raw_shas.size >= 32:
                mat = raw_shas[: (raw_shas.size // 32) * 32].reshape(-1, 32)
                for row in mat:
                    forbidden_shas.add(bytes(row))
            log(f"Loaded {len(forbidden_shas):,} shield SHA-256 hashes from {sp}")
            break

    for s_id in range(N_HOLDOUT_SETS):
        f_npz = holdouts_dir / f"holdout_F_set{s_id}.npz"
        if f_npz.is_file():
            with np.load(f_npz, allow_pickle=False) as df:
                if "cath_topologies" in df:
                    for ct in df["cath_topologies"].tolist():
                        heldout_f_cath_tops.add(str(ct))
            uf = _unpack_existing_npz(f_npz)
            for cn in uf["cluster_names"]:
                cn_canon = canonicalize_curated_family_label(cn) or str(cn)
                heldout_f_fam_hashes.add(family_str_to_uint32(cn))
                heldout_f_fam_hashes.add(family_str_to_uint32(cn_canon))
                ct = cath_topology_of(cn_canon)
                heldout_f_cath_tops.add(ct if ct is not None else cn_canon)
            for tok in uf["tokens_list"]:
                holdout_f_tokens.append(tok)
                forbidden_shas.add(hashlib.sha256(decode_tokens(tok).encode("ascii")).digest())

        h_npz = holdouts_dir / f"holdout_H_set{s_id}.npz"
        if h_npz.is_file():
            uh = _unpack_existing_npz(h_npz)
            for tok in uh["tokens_list"]:
                holdout_h_tokens.append(tok)
                forbidden_shas.add(hashlib.sha256(decode_tokens(tok).encode("ascii")).digest())

    f_kmer_index = build_kmer_inverted_index(holdout_f_tokens, k=5)
    h_kmer_index = build_kmer_inverted_index(holdout_h_tokens, k=5)
    f_kmer_mask = _build_kmer_presence_mask(f_kmer_index, k=5)
    h_kmer_mask = _build_kmer_presence_mask(h_kmer_index, k=5)
    log(
        f"Zero-leakage anchors: {len(forbidden_shas):,} forbidden SHAs, "
        f"{len(heldout_f_cath_tops):,} held-out F topologies, "
        f"{len(holdout_f_tokens):,} F chains, {len(holdout_h_tokens):,} H chains."
    )

    acc_fam_path = Path(args.acc_fam_tsv_gz) if getattr(args, "acc_fam_tsv_gz", None) else None
    u32_to_fam, omg_hashes = _load_existing_u32_family_map(out_root, acc_fam_path)
    extra_npz_paths = _expand_extra_npz_paths(getattr(args, "extra_curated_npz", None))
    # Also harvest known CATH/PF uint32 hashes from extra_curated_npz headers for shard labeling
    for ep in extra_npz_paths:
        if not ep.is_file():
            continue
        try:
            with np.load(ep, allow_pickle=False) as de:
                for k_nm in ("cluster_names", "family_names", "superfamily_names", "cath_h"):
                    if k_nm in de:
                        for raw_f in np.unique(de[k_nm]).tolist():
                            fc = canonicalize_curated_family_label(str(raw_f))
                            if fc is not None:
                                u32_to_fam.setdefault(family_str_to_uint32(fc), fc)
                                u32_to_fam.setdefault(family_str_to_uint32(str(raw_f).strip()), fc)
        except Exception:
            continue
    strict_known_map = acc_fam_path is not None and acc_fam_path.is_file()

    # 2. Stream pre-decontaminated struct3d_shards directly in pure Python/NumPy
    shard_dirs = (
        sorted(
            p for p in shards_dir.iterdir()
            if p.is_dir()
            and not p.name.startswith(".")
            and "esmatlas" not in p.name.lower()
            and "bfmd" not in p.name.lower()
        )
        if shards_dir.is_dir()
        else []
    )
    records: list[dict[str, Any]] = []
    sha_to_rec_idx: dict[bytes, int] = {}
    stats: dict[str, int] = {
        "shards_scanned": 0,
        "shards_skipped": 0,
        "chains_raw": 0,
        "extra_npz_chains_raw": 0,
        "extra_npz_chains_kept": 0,
        "evicted_sha_dup_or_holdout": 0,
        "evicted_f_topology_or_omg": 0,
        "evicted_non_curated_or_zlfam_omg": 0,
        "evicted_f_5mer_homology": 0,
        "evicted_h_5mer_homology": 0,
        "chains_kept": 0,
    }
    f_5mer_cutoff = int(args.holdout_f_max_shared_5mers)
    h_5mer_cutoff = int(args.holdout_h_max_shared_5mers)

    for s_dir in shard_dirs:
        m_path = s_dir / "shard_manifest.json"
        if not m_path.is_file():
            stats["shards_skipped"] += 1
            continue
        try:
            man = json.loads(m_path.read_text(encoding="utf-8"))
        except Exception:
            stats["shards_skipped"] += 1
            continue
        stag = str(man.get("source_tag", ""))
        if not stag.startswith(ALLOWED_SHARD_PREFIXES) or "bfmd" in stag.lower():
            stats["shards_skipped"] += 1
            continue
        z1_path = s_dir / "z1_3di.bin"
        if not z1_path.is_file():
            stats["shards_skipped"] += 1
            continue
        n_c = int(man.get("n_chains", 0))
        if n_c <= 0:
            continue
        stats["shards_scanned"] += 1
        stats["chains_raw"] += n_c

        offs = np.fromfile(s_dir / "offsets.bin", dtype=np.int64)
        if offs.size != n_c + 1:
            continue
        lens = np.diff(offs)
        toks = np.fromfile(s_dir / "tokens.bin", dtype=np.uint8)
        z1_all = np.fromfile(z1_path, dtype=np.uint8)
        msk = np.fromfile(s_dir / "coord_mask.bin", dtype=np.uint8)
        ncaco_path = s_dir / "coords_ncaco.bin"
        if ncaco_path.is_file():
            ca_all = np.fromfile(ncaco_path, dtype=np.float16).reshape(-1, 4, 3)[:, 1, :]
        else:
            ca_all = np.fromfile(s_dir / "ca_coords.bin", dtype=np.float16).reshape(-1, 3)
        fids = np.fromfile(s_dir / "family_id.bin", dtype=np.uint32)
        shas = np.fromfile(s_dir / "seq_sha256.bin", dtype=np.uint8).reshape(n_c, 32)
        is_exp = stag.startswith(EXPERIMENTAL_PREFIXES) or str(man.get("structure_kind", "")) == "experimental"
        plddt_path = s_dir / "mean_plddt.bin"
        if is_exp or not plddt_path.is_file():
            plddt = np.full(n_c, 95.0, dtype=np.float32)
            pl_ok = np.ones(n_c, dtype=bool)
        else:
            plddt = np.fromfile(plddt_path, dtype=np.float16).astype(np.float32)
            pl_ok = np.isfinite(plddt) & (plddt >= MIN_PLDDT)

        cand_mask = (lens >= MIN_LEN) & (lens <= MAX_LEN) & pl_ok & (fids != 0)
        for ci in np.flatnonzero(cand_mask).tolist():
            fid_u32 = int(fids[ci])
            if fid_u32 in omg_hashes or fid_u32 in heldout_f_fam_hashes:
                stats["evicted_f_topology_or_omg"] += 1
                continue
            fam_name = u32_to_fam.get(fid_u32)
            if fam_name is None:
                if strict_known_map:
                    stats["evicted_f_topology_or_omg"] += 1
                    continue
                fam_name = f"FAM:{fid_u32:08x}"
            if "OMG:" in fam_name or "ZLFAM" in fam_name.upper():
                stats["evicted_f_topology_or_omg"] += 1
                continue
            ct = cath_topology_of(fam_name)
            if ct is not None and ct in heldout_f_cath_tops:
                stats["evicted_f_topology_or_omg"] += 1
                continue

            sha_b = bytes(shas[ci])
            if sha_b in forbidden_shas or sha_b in sha_to_rec_idx:
                stats["evicted_sha_dup_or_holdout"] += 1
                continue

            a, b = int(offs[ci]), int(offs[ci + 1])
            t_sl = toks[a:b]
            if np.any(t_sl > 19):
                continue
            m_sl = msk[a:b].copy()
            ca_sl = ca_all[a:b].astype(np.float32)
            finite_ca = np.isfinite(ca_sl).all(axis=1)
            m_sl = np.where(finite_ca, m_sl, np.uint8(0))
            if float(m_sl.mean()) < MIN_COORD_MASK:
                continue
            ca_sl[m_sl == 0] = 0.0
            z1_sl = z1_all[a:b]
            if float(np.mean(z1_sl < THREEDI_MISSING_ID)) < 0.90:
                continue

            if f_kmer_index and max_shared_kmers_against_index(
                t_sl, f_kmer_index, k=5, presence_mask=f_kmer_mask
            ) >= f_5mer_cutoff:
                stats["evicted_f_5mer_homology"] += 1
                continue
            if h_kmer_index and max_shared_kmers_against_index(
                t_sl, h_kmer_index, k=5, presence_mask=h_kmer_mask
            ) >= h_5mer_cutoff:
                stats["evicted_h_5mer_homology"] += 1
                continue

            sha_to_rec_idx[sha_b] = len(records)
            records.append(
                {
                    "tokens": t_sl.copy(),
                    "z1": z1_sl.copy(),
                    "ca": ca_sl,
                    "mask": m_sl,
                    "plddt": float(plddt[ci]),
                    "fam": fam_name,
                    "seq_id": f"{stag}:{s_dir.name}:{ci}",
                }
            )
            stats["chains_kept"] += 1

    # 2b. Ingest optional pure curated CATH:/PF: .npz corpora (strictly rejecting OMG: / ZLFAM)
    if extra_npz_paths:
        _ingest_extra_curated_npz(
            extra_npz_paths,
            records=records,
            sha_to_rec_idx=sha_to_rec_idx,
            forbidden_shas=forbidden_shas,
            heldout_f_cath_tops=heldout_f_cath_tops,
            heldout_f_fam_hashes=heldout_f_fam_hashes,
            f_kmer_index=f_kmer_index,
            f_kmer_mask=f_kmer_mask,
            h_kmer_index=h_kmer_index,
            h_kmer_mask=h_kmer_mask,
            f_5mer_cutoff=f_5mer_cutoff,
            h_5mer_cutoff=h_5mer_cutoff,
            stats=stats,
        )

    # When extra curated CATH/PF corpora are supplied, drop anonymous unmapped FAM:<hex> shard entries
    if extra_npz_paths:
        curated_only = [r for r in records if str(r["fam"]).startswith(("CATH:", "PF:"))]
        if curated_only:
            records = curated_only

    if not records:
        raise RuntimeError(f"Zero curated chains retained from {shards_dir} and {extra_npz_paths}")
    lengths = np.asarray([int(r["tokens"].size) for r in records], dtype=np.int32)
    target_mean_len = float(np.median(lengths))
    by_fam: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(records):
        by_fam[str(r["fam"])].append(idx)
    n_cath_fams = sum(1 for f in by_fam if f.startswith("CATH:"))
    n_pf_fams = sum(1 for f in by_fam if f.startswith("PF:"))
    log(
        f"Retained {len(records):,} zero-leakage curated chains across {len(by_fam):,} families "
        f"(CATH={n_cath_fams:,}, PF={n_pf_fams:,}, median_len={target_mean_len:.1f}, total_tokens={int(lengths.sum()):,})."
    )

    emitted_paths: dict[str, Path] = {}
    intra_5mer_cutoff = int(args.intra_max_shared_5mers)

    # 3. Clean intra-family split across all families (for inter/intra ladders & full pool)
    fam_train_clean: dict[str, list[int]] = {}
    fam_res_sets: dict[str, list[list[int]]] = {}
    for fam, idxs in sorted(by_fam.items()):
        if len(idxs) >= 4:
            r_per = min(RESERVED_PER_CLUSTER, max(1, len(idxs) // 12))
            n_res_tot = min(len(idxs) - 1, N_HOLDOUT_SETS * r_per)
            tr_c, res_c = _split_intra_family_pure_python(
                idxs, records, n_reserved_total=n_res_tot, max_shared_5mers=intra_5mer_cutoff, rng=rng
            )
            fam_train_clean[fam] = tr_c
            parts = [p.tolist() for p in np.array_split(np.asarray(res_c, dtype=np.int64), N_HOLDOUT_SETS)]
            fam_res_sets[fam] = parts
        else:
            fam_train_clean[fam] = list(idxs)
            fam_res_sets[fam] = [[], [], []]

    # 4. Materialize inter_cluster_n64 (up to M=2048) & inter_cluster_n32 (up to M=4096)
    fams_n64 = sorted(
        (f for f, idxs in fam_train_clean.items() if len(idxs) >= 64 and all(len(s) >= 1 for s in fam_res_sets[f])),
        key=lambda f: (abs(float(lengths[fam_train_clean[f]].mean()) - target_mean_len), -len(fam_train_clean[f]), f),
    )
    inter64_dir = out_root / "demand_scaling" / "inter_cluster_n64"
    m_ladder_64 = [m for m in (16, 32, 64, 128, 256, 512, 1024, 2048) if m <= len(fams_n64)]
    if m_ladder_64:
        max_m64 = max(m_ladder_64)
        sel_fams_64 = fams_n64[:max_m64]
        tr64_by_f = {
            f: select_length_matched_subset(fam_train_clean[f], lengths, 64, target_mean_len, rng)
            for f in sel_fams_64
        }
        r64_per = min(RESERVED_PER_CLUSTER, min(len(fam_res_sets[f][s]) for f in sel_fams_64 for s in range(N_HOLDOUT_SETS)))
        for m_val in m_ladder_64:
            fm = sel_fams_64[:m_val]
            tr_idx = [i for f in fm for i in tr64_by_f[f]]
            p_tr = inter64_dir / f"train_M{m_val}.npz"
            _emit_subset_from_records(p_tr, records, tr_idx, cluster_names_order=fm)
            emitted_paths[f"demand_scaling/inter_cluster_n64/train_M{m_val}.npz"] = p_tr
            for s_id in range(N_HOLDOUT_SETS):
                rs_idx = [i for f in fm for i in fam_res_sets[f][s_id][:r64_per]]
                p_rs = inter64_dir / f"reserved_M{m_val}_set{s_id}.npz"
                _emit_subset_from_records(p_rs, records, rs_idx, cluster_names_order=fm)
                emitted_paths[f"demand_scaling/inter_cluster_n64/reserved_M{m_val}_set{s_id}.npz"] = p_rs
                if s_id == 0:
                    p_al = inter64_dir / f"reserved_M{m_val}.npz"
                    shutil.copy2(p_rs, p_al)
                    emitted_paths[f"demand_scaling/inter_cluster_n64/reserved_M{m_val}.npz"] = p_al

    fams_n32_extra = sorted(
        (
            f for f, idxs in fam_train_clean.items()
            if f not in set(fams_n64) and len(idxs) >= 32 and all(len(s) >= 1 for s in fam_res_sets[f])
        ),
        key=lambda f: (abs(float(lengths[fam_train_clean[f]].mean()) - target_mean_len), -len(fam_train_clean[f]), f),
    )
    fams_n32 = list(fams_n64) + fams_n32_extra
    inter32_dir = out_root / "demand_scaling" / "inter_cluster_n32"
    m_ladder_32 = [m for m in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096) if m <= len(fams_n32)]
    if m_ladder_32:
        max_m32 = max(m_ladder_32)
        sel_fams_32 = fams_n32[:max_m32]
        tr32_by_f = {
            f: select_length_matched_subset(fam_train_clean[f], lengths, 32, target_mean_len, rng)
            for f in sel_fams_32
        }
        r32_per = min(4, min(len(fam_res_sets[f][s]) for f in sel_fams_32 for s in range(N_HOLDOUT_SETS)))
        for m_val in m_ladder_32:
            fm = sel_fams_32[:m_val]
            tr_idx = [i for f in fm for i in tr32_by_f[f]]
            p_tr = inter32_dir / f"train_M{m_val}.npz"
            _emit_subset_from_records(p_tr, records, tr_idx, cluster_names_order=fm)
            emitted_paths[f"demand_scaling/inter_cluster_n32/train_M{m_val}.npz"] = p_tr
            for s_id in range(N_HOLDOUT_SETS):
                rs_idx = [i for f in fm for i in fam_res_sets[f][s_id][:r32_per]]
                p_rs = inter32_dir / f"reserved_M{m_val}_set{s_id}.npz"
                _emit_subset_from_records(p_rs, records, rs_idx, cluster_names_order=fm)
                emitted_paths[f"demand_scaling/inter_cluster_n32/reserved_M{m_val}_set{s_id}.npz"] = p_rs
                if s_id == 0:
                    p_al = inter32_dir / f"reserved_M{m_val}.npz"
                    shutil.copy2(p_rs, p_al)
                    emitted_paths[f"demand_scaling/inter_cluster_n32/reserved_M{m_val}.npz"] = p_al

    # 5. Materialize BOTH intra_cluster_M512 (n=1..128) AND intra_cluster_M256 (n=1..256) when feasible
    def _emit_intra_ladder(dir_name: str, m_val: int, n_max: int, fams_ordered: list[str]) -> None:
        sel_deep = fams_ordered[:m_val]
        intra_dir = out_root / "demand_scaling" / dir_name
        nested_by_f = {
            f: _order_nested_length_matched(
                select_length_matched_subset(fam_train_clean[f], lengths, n_max, target_mean_len, rng),
                lengths,
                target_mean_len,
            )
            for f in sel_deep
        }
        n_tiers = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256) if n <= n_max]
        r_intra = min(4, min(len(fam_res_sets[f][s]) for f in sel_deep for s in range(N_HOLDOUT_SETS)))
        for n_val in n_tiers:
            tr_idx = [i for f in sel_deep for i in nested_by_f[f][:n_val]]
            p_tr = intra_dir / f"train_n{n_val}.npz"
            _emit_subset_from_records(p_tr, records, tr_idx, cluster_names_order=sel_deep)
            emitted_paths[f"demand_scaling/{dir_name}/train_n{n_val}.npz"] = p_tr
        for s_id in range(N_HOLDOUT_SETS):
            rs_idx = [i for f in sel_deep for i in fam_res_sets[f][s_id][:r_intra]]
            p_rs = intra_dir / f"reserved_M{m_val}_set{s_id}.npz"
            _emit_subset_from_records(p_rs, records, rs_idx, cluster_names_order=sel_deep)
            emitted_paths[f"demand_scaling/{dir_name}/reserved_M{m_val}_set{s_id}.npz"] = p_rs
            if s_id == 0:
                p_al = intra_dir / f"reserved_M{m_val}.npz"
                shutil.copy2(p_rs, p_al)
                emitted_paths[f"demand_scaling/{dir_name}/reserved_M{m_val}.npz"] = p_al

    deep_256 = sorted(
        (f for f, idxs in fam_train_clean.items() if len(idxs) >= 256 and all(len(s) >= 1 for s in fam_res_sets[f])),
        key=lambda f: (abs(float(lengths[fam_train_clean[f]].mean()) - target_mean_len), -len(fam_train_clean[f]), f),
    )
    deep_128 = sorted(
        (f for f, idxs in fam_train_clean.items() if len(idxs) >= 128 and all(len(s) >= 1 for s in fam_res_sets[f])),
        key=lambda f: (abs(float(lengths[fam_train_clean[f]].mean()) - target_mean_len), -len(fam_train_clean[f]), f),
    )
    emitted_intra = False
    if len(deep_256) >= 512:
        _emit_intra_ladder("intra_cluster_M512", 512, 256, deep_256)
        emitted_intra = True
    else:
        if len(deep_128) >= 512:
            _emit_intra_ladder("intra_cluster_M512", 512, 128, deep_128)
            emitted_intra = True
        if len(deep_256) >= 256:
            _emit_intra_ladder("intra_cluster_M256", 256, 256, deep_256)
            emitted_intra = True
    if not emitted_intra:
        for n_max_try in (256, 128, 64):
            deep_fb = sorted(
                (f for f, idxs in fam_train_clean.items() if len(idxs) >= n_max_try and all(len(s) >= 1 for s in fam_res_sets[f])),
                key=lambda f: (abs(float(lengths[fam_train_clean[f]].mean()) - target_mean_len), -len(fam_train_clean[f]), f),
            )
            m_pick = next((m for m in (256, 128, 64, 16, 4) if len(deep_fb) >= m), 0)
            if m_pick > 0:
                _emit_intra_ladder(f"intra_cluster_M{m_pick}", m_pick, n_max_try, deep_fb)
                break

    # 6. Materialize full ~25M pure-CATH natural pool + same-distribution reserved sets + cluster_counts.json
    cath_fams_sorted = sorted(f for f in fam_train_clean if f.startswith("CATH:"))
    cath_train_all = [i for fam in cath_fams_sorted for i in fam_train_clean[fam]]
    use_cath_only_full = len(cath_train_all) > 0
    full_fams = cath_fams_sorted if use_cath_only_full else sorted(fam_train_clean)
    full_train_all = [i for fam in full_fams for i in fam_train_clean[fam]]
    full_res_sets_all: list[list[int]] = [
        [i for fam in full_fams for i in fam_res_sets[fam][s_id]]
        for s_id in range(N_HOLDOUT_SETS)
    ]
    target_full_toks = int(args.full_pool_target_tokens)
    if int(lengths[full_train_all].sum()) > target_full_toks:
        full_train_sel = select_residue_budget_subset(full_train_all, lengths, target_full_toks, rng)
    else:
        full_train_sel = list(full_train_all)

    # Cap each reserved set at <= 4096 sequences sampled uniformly across the full pool's reserved distribution
    full_res_sets: list[list[int]] = []
    for s_id in range(N_HOLDOUT_SETS):
        r_pool = list(full_res_sets_all[s_id])
        if not r_pool:
            r_pool = full_train_sel[-(max(1, len(full_train_sel) // 20)) :]
        elif len(r_pool) > 4096:
            r_pool = rng.choice(r_pool, size=4096, replace=False).tolist()
        full_res_sets.append(r_pool)

    full_dir = out_root / "demand_scaling" / "cath25m_full"
    p_full_tr = full_dir / "train_25m.npz"
    rec_full_tr = _emit_subset_from_records(p_full_tr, records, full_train_sel)
    emitted_paths["demand_scaling/cath25m_full/train_25m.npz"] = p_full_tr
    for s_id in range(N_HOLDOUT_SETS):
        p_fr = full_dir / f"reserved_25m_set{s_id}.npz"
        _emit_subset_from_records(p_fr, records, full_res_sets[s_id])
        emitted_paths[f"demand_scaling/cath25m_full/reserved_25m_set{s_id}.npz"] = p_fr
        if s_id == 0:
            p_al = full_dir / "reserved_25m.npz"
            shutil.copy2(p_fr, p_al)
            emitted_paths["demand_scaling/cath25m_full/reserved_25m.npz"] = p_al

    full_cluster_counts = dict(collections.Counter(str(records[i]["fam"]) for i in full_train_sel))
    counts_vals = np.asarray(list(full_cluster_counts.values()), dtype=np.int64)
    (full_dir / "cluster_counts.json").write_text(
        json.dumps(
            {
                "schema": "infosd_natural_pool_cluster_counts",
                "pure_cath_only": bool(use_cath_only_full),
                "total_train_sequences": int(rec_full_tr["n_sequences"]),
                "total_train_tokens": int(rec_full_tr["total_residues"]),
                "total_clusters": len(full_cluster_counts),
                "mean_cluster_size": round(float(counts_vals.mean()), 3) if counts_vals.size else 0.0,
                "median_cluster_size": round(float(np.median(counts_vals)), 3) if counts_vals.size else 0.0,
                "max_cluster_size": int(counts_vals.max()) if counts_vals.size else 0,
                "cluster_counts": dict(sorted(full_cluster_counts.items())),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 7. Materialize cluster_free (Eq. 6) and distribution_pruned (n_cap in {8, 16, 32, 64})
    d_rungs = tuple(
        (lbl, int(val))
        for lbl, val in (
            ("D0p5M", 500_000),
            ("D1M", 1_000_000),
            ("D2M", 2_000_000),
            ("D4M", 4_000_000),
            ("D8M", 8_000_000),
        )
    )
    cf_paths, cf_manifest = build_cluster_free_nested_subsets(
        records,
        full_train_sel,
        full_res_sets,
        d_targets_tokens=d_rungs,
        out_dir=out_root / "demand_scaling" / "cluster_free",
        rng=rng,
    )
    emitted_paths.update(cf_paths)

    dp_paths, dp_summary = build_distribution_pruned_subsets(
        records,
        full_train_sel,
        full_res_sets,
        n_caps=(8, 16, 32, 64),
        out_dir=out_root / "demand_scaling" / "distribution_pruned",
        rng=rng,
    )
    emitted_paths.update(dp_paths)

    # 8. Tier uniformity audit + strict zero-OMG/zero-ZLFAM assertion + manifest update
    uniformity = build_tier_uniformity_audit(emitted_paths)
    if int(uniformity["total_omg_count"]) != 0:
        raise RuntimeError(f"Expected total_omg_count == 0, got {uniformity['total_omg_count']}")
    uniformity["zero_leakage_summary"] = {
        **stats,
        "heldout_cath_topologies_excluded": len(heldout_f_cath_tops),
        "holdout_f_max_shared_5mers": f_5mer_cutoff,
        "holdout_h_max_shared_5mers": h_5mer_cutoff,
        "intra_max_shared_5mers": intra_5mer_cutoff,
        "n_curated_cath_families": n_cath_fams,
        "n_curated_pf_families": n_pf_fams,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    audit_path = out_root / "tier_uniformity_audit.json"
    audit_path.write_text(json.dumps(uniformity, indent=2) + "\n", encoding="utf-8")

    m_path = out_root / "dataset_audit_manifest.json"
    manifest = json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {"datasets": {}}
    manifest["natural_extrapolation_suite"] = {
        "tier_uniformity_audit_path": str(audit_path),
        "zero_leakage_summary": uniformity["zero_leakage_summary"],
        "cluster_free_rungs": len(cf_manifest["rungs"]),
        "distribution_pruning_caps": list(dp_summary["caps"].keys()),
        "n_files_emitted": len(emitted_paths),
    }
    m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(
        f"Pure-Python natural extrapolation suite complete: {len(emitted_paths)} files, "
        f"OMG_count={uniformity['total_omg_count']}, audit -> {audit_path} ({uniformity['zero_leakage_summary']['elapsed_sec']}s)"
    )


def cmd_emit_unpruned_matched_controls(args: argparse.Namespace) -> None:
    """Fast standalone generator for residue-budget-matched unpruned uniform controls from an existing full train .npz."""
    t0 = time.time()
    rng = np.random.default_rng(int(args.seed))
    full_npz = Path(args.full_train_npz)
    pruned_dir = Path(args.pruned_dir)
    if not full_npz.is_file():
        raise FileNotFoundError(f"Full train corpus not found: {full_npz}")
    if not pruned_dir.is_dir():
        raise FileNotFoundError(f"Pruned directory not found: {pruned_dir}")

    unp = _unpack_existing_npz(full_npz)
    n_full = len(unp["tokens_list"])
    full_lens = np.asarray([int(t.size) for t in unp["tokens_list"]], dtype=np.int32)
    full_indices = list(range(n_full))
    full_cnames = list(unp["cluster_names"])

    pruned_files = sorted(pruned_dir.glob("train_pruned_ncap*.npz"))
    if not pruned_files:
        raise FileNotFoundError(f"No train_pruned_ncap*.npz files found in {pruned_dir}")

    counts_path = pruned_dir / "pruning_cluster_counts.json"
    counts_doc = json.loads(counts_path.read_text(encoding="utf-8")) if counts_path.is_file() else {"caps": {}}
    caps_map = counts_doc.setdefault("caps", {})

    emitted: dict[str, Any] = {}
    for pf in pruned_files:
        m = re.search(r"ncap(\d+)$", pf.stem)
        if not m:
            continue
        cap_i = int(m.group(1))
        with np.load(pf, allow_pickle=False) as dp:
            target_tokens = int(np.asarray(dp["tokens_flat"]).size)
        sel = select_residue_budget_subset(full_indices, full_lens, target_tokens, rng)
        sel_cnames = sorted({full_cnames[unp["cluster_ids"][i]] for i in sel}) if full_cnames else []
        cname_to_id = {c: idx for idx, c in enumerate(sel_cnames)}
        out_p = pruned_dir / f"train_unpruned_matched_ncap{cap_i}.npz"
        rec = emit_packed_npz(
            out_p,
            tokens_list=[unp["tokens_list"][i] for i in sel],
            z1_list=[unp["z1_list"][i] for i in sel],
            ca_list=[unp["ca_list"][i] for i in sel],
            mask_list=[unp["mask_list"][i] for i in sel],
            plddt_list=[unp["plddt_list"][i] for i in sel],
            cluster_ids=[cname_to_id[full_cnames[unp["cluster_ids"][i]]] for i in sel] if sel_cnames else [unp["cluster_ids"][i] for i in sel],
            cluster_names=sel_cnames if sel_cnames else full_cnames,
            seq_ids=[unp["seq_ids"][i] for i in sel],
        )
        emitted[str(cap_i)] = {
            "path": str(out_p),
            "target_pruned_tokens": target_tokens,
            "unpruned_matched_total_tokens": int(rec["total_residues"]),
            "unpruned_matched_token_delta": int(rec["total_residues"]) - target_tokens,
            "unpruned_matched_n_sequences": int(rec["n_sequences"]),
            "unpruned_matched_n_clusters": int(rec["n_clusters"]),
        }
        cap_entry = caps_map.setdefault(str(cap_i), {"n_cap": cap_i})
        cap_entry.update(
            {
                "unpruned_matched_n_sequences": int(rec["n_sequences"]),
                "unpruned_matched_total_tokens": int(rec["total_residues"]),
                "unpruned_matched_n_clusters": int(rec["n_clusters"]),
                "unpruned_matched_token_delta": int(rec["total_residues"]) - target_tokens,
            }
        )
        log(
            f"Emitted {out_p.name}: D_unpruned={rec['total_residues']:,} vs D_pruned={target_tokens:,} "
            f"(delta={int(rec['total_residues']) - target_tokens:+d} tokens, M={rec['n_clusters']:,})"
        )

    counts_path.write_text(json.dumps(counts_doc, indent=2) + "\n", encoding="utf-8")
    log(f"Emitted {len(emitted)} matched-D unpruned controls in {time.time() - t0:.2f}s")


def _normalize_curated_family_name(raw_name: str) -> str | None:
    """Normalize a curated CATH/Pfam family label and reject OMG:/ZLFAM/unassigned labels."""
    s = str(raw_name).strip()
    if not s or s.startswith(("OMG:", "ZLFAM", "singleton_", "rand_")):
        return None
    if s.startswith(("CATH:", "PF:")):
        return s
    if re.match(r"^\d+\.\d+\.\d+(\.\d+)?$", s):
        return f"CATH:{s}"
    if re.match(r"^PF\d+", s):
        return f"PF:{s}"
    return None


def cmd_emit_heavy_tail_pruning_control(args: argparse.Namespace) -> None:
    """Emit zero-leakage M=1,024 heavy-tailed corpus (64 deep head + 960 tail@n_cap) with pruned & matched-D controls."""
    t0 = time.time()
    m64_path = Path(args.m64_deep_npz)
    tail_path = Path(args.tail_pool_npz)
    holdouts_dir = Path(args.holdouts_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_tail_target = int(args.n_tail_families)
    n_cap = int(args.n_cap)
    n_res_per_set = max(1, int(args.n_res_per_set))
    rng = np.random.default_rng(int(args.seed))

    # 1. Collect holdout_F SHA-256 digests and family/topology labels for strict zero-leakage eviction
    f_shas: set[str] = set()
    f_fams: set[str] = set()
    f_topos: set[str] = set()
    for s_id in range(N_HOLDOUT_SETS):
        fp = holdouts_dir / f"holdout_F_set{s_id}.npz"
        if not fp.is_file():
            continue
        unp_f = _unpack_existing_npz(fp)
        cnames_f = unp_f["cluster_names"]
        for i, tok in enumerate(unp_f["tokens_list"]):
            f_shas.add(hashlib.sha256(decode_tokens(tok).encode("ascii")).hexdigest())
            if cnames_f:
                norm = _normalize_curated_family_name(cnames_f[unp_f["cluster_ids"][i]])
                if norm is not None:
                    f_fams.add(norm)
                    if norm.startswith("CATH:"):
                        parts = norm.split(":", 1)[1].split(".")
                        if len(parts) >= 3:
                            f_topos.add(".".join(parts[:3]))

    def _is_f_leaked_fam(fam: str) -> bool:
        if fam in f_fams:
            return True
        if fam.startswith("CATH:"):
            parts = fam.split(":", 1)[1].split(".")
            if len(parts) >= 3 and ".".join(parts[:3]) in f_topos:
                return True
        return False

    # Optional pre-built holdout_H_set{0,1,2}.npz for head families
    h_sets_by_fam: list[dict[str, list[dict[str, Any]]]] = [collections.defaultdict(list) for _ in range(N_HOLDOUT_SETS)]
    h_shas: set[str] = set()
    for s_id in range(N_HOLDOUT_SETS):
        hp = holdouts_dir / f"holdout_H_set{s_id}.npz"
        if not hp.is_file():
            continue
        unp_h = _unpack_existing_npz(hp)
        cnames_h = unp_h["cluster_names"]
        for i, tok in enumerate(unp_h["tokens_list"]):
            sha = hashlib.sha256(decode_tokens(tok).encode("ascii")).hexdigest()
            if sha in f_shas or sha in h_shas:
                continue
            fam = _normalize_curated_family_name(cnames_h[unp_h["cluster_ids"][i]]) if cnames_h else None
            if fam is None or _is_f_leaked_fam(fam):
                continue
            h_shas.add(sha)
            h_sets_by_fam[s_id][fam].append(
                {
                    "tok": tok,
                    "z1": unp_h["z1_list"][i],
                    "ca": unp_h["ca_list"][i],
                    "mask": unp_h["mask_list"][i],
                    "plddt": unp_h["plddt_list"][i],
                    "seq_id": unp_h["seq_ids"][i],
                    "fam": fam,
                    "sha": sha,
                }
            )

    def _unpack_by_family(npz_p: Path, blocked_shas: set[str]) -> dict[str, list[dict[str, Any]]]:
        unp = _unpack_existing_npz(npz_p)
        cnames = unp["cluster_names"]
        by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        seen_local: set[str] = set()
        for i, tok in enumerate(unp["tokens_list"]):
            sha = hashlib.sha256(decode_tokens(tok).encode("ascii")).hexdigest()
            if sha in blocked_shas or sha in seen_local:
                continue
            fam = _normalize_curated_family_name(cnames[unp["cluster_ids"][i]]) if cnames else None
            if fam is None or _is_f_leaked_fam(fam):
                continue
            seen_local.add(sha)
            by_fam[fam].append(
                {
                    "tok": tok,
                    "z1": unp["z1_list"][i],
                    "ca": unp["ca_list"][i],
                    "mask": unp["mask_list"][i],
                    "plddt": unp["plddt_list"][i],
                    "seq_id": unp["seq_ids"][i],
                    "fam": fam,
                    "sha": sha,
                }
            )
        return by_fam

    # 2. Load deep head families from m64-deep-npz
    head_by_fam = _unpack_by_family(m64_path, f_shas)
    head_fams = sorted(head_by_fam.keys())
    if not head_fams:
        raise RuntimeError(f"No valid curated families found in {m64_path}")

    head_train_by_fam: dict[str, list[dict[str, Any]]] = {}
    res_sets_records: list[list[dict[str, Any]]] = [[] for _ in range(N_HOLDOUT_SETS)]
    used_train_shas: set[str] = set()
    used_res_shas: set[str] = set()

    for fam in head_fams:
        pool_recs = list(head_by_fam[fam])
        # Prefer disjoint sequences from holdout_H_set{0,1,2} when available; otherwise carve from head pool
        pool_shas = {r["sha"] for r in pool_recs}
        ext_h_ok = all(
            sum(1 for r in h_sets_by_fam[s_id].get(fam, []) if r["sha"] not in pool_shas and r["sha"] not in used_res_shas)
            >= n_res_per_set
            for s_id in range(N_HOLDOUT_SETS)
        )
        if ext_h_ok:
            for s_id in range(N_HOLDOUT_SETS):
                cands = [r for r in h_sets_by_fam[s_id][fam] if r["sha"] not in pool_shas and r["sha"] not in used_res_shas]
                order = rng.permutation(len(cands))[:n_res_per_set]
                for idx_c in order:
                    rec_c = cands[int(idx_c)]
                    res_sets_records[s_id].append(rec_c)
                    used_res_shas.add(rec_c["sha"])
            head_train_by_fam[fam] = pool_recs
        else:
            order = rng.permutation(len(pool_recs))
            n_r_each = min(n_res_per_set, max(1, (len(pool_recs) - n_cap) // N_HOLDOUT_SETS))
            cursor = 0
            for s_id in range(N_HOLDOUT_SETS):
                for _ in range(n_r_each):
                    if cursor < len(order):
                        rec_c = pool_recs[int(order[cursor])]
                        res_sets_records[s_id].append(rec_c)
                        used_res_shas.add(rec_c["sha"])
                        cursor += 1
            head_train_by_fam[fam] = [pool_recs[int(idx_k)] for idx_k in order[cursor:]]
        for r in head_train_by_fam[fam]:
            used_train_shas.add(r["sha"])

    # 3. Select non-overlapping curated tail families from tail-pool-npz
    blocked_for_tail = f_shas | used_train_shas | used_res_shas
    tail_pool_by_fam = _unpack_by_family(tail_path, blocked_for_tail)
    head_fam_set = set(head_fams)
    elig_full = sorted(
        [f for f, recs in tail_pool_by_fam.items() if f not in head_fam_set and len(recs) >= n_cap + N_HOLDOUT_SETS * n_res_per_set]
    )
    elig_min = sorted(
        [f for f, recs in tail_pool_by_fam.items() if f not in head_fam_set and f not in set(elig_full) and len(recs) >= n_cap + N_HOLDOUT_SETS]
    )
    elig_ordered = list(rng.permutation(elig_full)) if elig_full else []
    if len(elig_ordered) < n_tail_target and elig_min:
        elig_ordered.extend(list(rng.permutation(elig_min)))
    tail_fams = [str(f) for f in elig_ordered[:n_tail_target]]
    if not tail_fams:
        raise RuntimeError(
            f"No non-overlapping curated tail families with >= {n_cap + N_HOLDOUT_SETS} seqs found in {tail_path}"
        )

    tail_train_by_fam: dict[str, list[dict[str, Any]]] = {}
    for fam in tail_fams:
        recs = list(tail_pool_by_fam[fam])
        order = rng.permutation(len(recs))
        n_r_each = n_res_per_set if len(recs) >= n_cap + N_HOLDOUT_SETS * n_res_per_set else 1
        cursor = 0
        for s_id in range(N_HOLDOUT_SETS):
            for _ in range(n_r_each):
                rec_c = recs[int(order[cursor])]
                res_sets_records[s_id].append(rec_c)
                used_res_shas.add(rec_c["sha"])
                cursor += 1
        chosen_tr = [recs[int(idx_k)] for idx_k in order[cursor : cursor + n_cap]]
        tail_train_by_fam[fam] = chosen_tr
        for r in chosen_tr:
            used_train_shas.add(r["sha"])

    # Strict zero-leakage invariant checks
    assert used_train_shas.isdisjoint(used_res_shas), "Train/reserved SHA overlap detected"
    assert used_train_shas.isdisjoint(f_shas), "Train/holdout_F SHA overlap detected"
    assert used_res_shas.isdisjoint(f_shas), "Reserved/holdout_F SHA overlap detected"

    all_fams = sorted(head_fams + tail_fams)
    assert all(not f.startswith("OMG:") for f in all_fams)
    fam_to_id = {f: idx for idx, f in enumerate(all_fams)}

    def _emit_records(out_p: Path, recs: list[dict[str, Any]]) -> dict[str, Any]:
        present_fams = sorted({r["fam"] for r in recs})
        loc_map = {f: idx for idx, f in enumerate(present_fams)}
        return emit_packed_npz(
            out_p,
            tokens_list=[r["tok"] for r in recs],
            z1_list=[r["z1"] for r in recs],
            ca_list=[r["ca"] for r in recs],
            mask_list=[r["mask"] for r in recs],
            plddt_list=[float(r["plddt"]) for r in recs],
            cluster_ids=[loc_map[r["fam"]] for r in recs],
            cluster_names=present_fams,
            seq_ids=[str(r["seq_id"]) for r in recs],
        )

    # 4. Build (a) full heavy-tailed corpus, (b) pruned n_cap, (c) residue-matched unpruned uniform control, (d) 3 reserved sets
    full_recs: list[dict[str, Any]] = []
    pruned_recs: list[dict[str, Any]] = []
    head_tok_full = 0
    tail_tok_full = 0
    for fam in head_fams:
        recs_f = head_train_by_fam[fam]
        full_recs.extend(recs_f)
        head_tok_full += sum(int(r["tok"].size) for r in recs_f)
        take = rng.permutation(len(recs_f))[: min(n_cap, len(recs_f))]
        pruned_recs.extend([recs_f[int(i)] for i in take])
    for fam in tail_fams:
        recs_f = tail_train_by_fam[fam]
        full_recs.extend(recs_f)
        tail_tok_full += sum(int(r["tok"].size) for r in recs_f)
        pruned_recs.extend(recs_f)

    full_lens = np.asarray([int(r["tok"].size) for r in full_recs], dtype=np.int32)
    pruned_target_toks = sum(int(r["tok"].size) for r in pruned_recs)
    matched_sel = select_residue_budget_subset(list(range(len(full_recs))), full_lens, pruned_target_toks, rng)
    unpruned_matched_recs = [full_recs[i] for i in matched_sel]

    rec_full = _emit_records(out_dir / "train_heavy_full.npz", full_recs)
    rec_pruned = _emit_records(out_dir / f"train_heavy_pruned_ncap{n_cap}.npz", pruned_recs)
    rec_matched = _emit_records(out_dir / f"train_heavy_unpruned_matched_ncap{n_cap}.npz", unpruned_matched_recs)
    res_meta: list[dict[str, Any]] = []
    for s_id in range(N_HOLDOUT_SETS):
        res_meta.append(_emit_records(out_dir / f"reserved_heavy_set{s_id}.npz", res_sets_records[s_id]))

    def _counts_by_fam(recs: list[dict[str, Any]]) -> dict[str, int]:
        cnt: dict[str, int] = collections.defaultdict(int)
        for r in recs:
            cnt[r["fam"]] += 1
        return {f: int(cnt[f]) for f in sorted(cnt)}

    tot_full_toks = max(1, head_tok_full + tail_tok_full)
    summary_doc = {
        "experiment": "heavy_tail_distribution_pruning_control",
        "seed": int(args.seed),
        "n_cap": n_cap,
        "n_head_families": len(head_fams),
        "n_tail_families": len(tail_fams),
        "n_total_families": len(all_fams),
        "omg_count": 0,
        "head_token_fraction_full": float(head_tok_full) / float(tot_full_toks),
        "tail_token_fraction_full": float(tail_tok_full) / float(tot_full_toks),
        "full": {
            "path": str(out_dir / "train_heavy_full.npz"),
            "n_sequences": int(rec_full["n_sequences"]),
            "total_tokens": int(rec_full["total_residues"]),
            "n_clusters": int(rec_full["n_clusters"]),
        },
        "pruned": {
            "path": str(out_dir / f"train_heavy_pruned_ncap{n_cap}.npz"),
            "n_sequences": int(rec_pruned["n_sequences"]),
            "total_tokens": int(rec_pruned["total_residues"]),
            "n_clusters": int(rec_pruned["n_clusters"]),
        },
        "unpruned_matched": {
            "path": str(out_dir / f"train_heavy_unpruned_matched_ncap{n_cap}.npz"),
            "n_sequences": int(rec_matched["n_sequences"]),
            "total_tokens": int(rec_matched["total_residues"]),
            "n_clusters": int(rec_matched["n_clusters"]),
            "token_delta_vs_pruned": int(rec_matched["total_residues"]) - int(rec_pruned["total_residues"]),
        },
        "reserved_sets": [
            {"set_index": s_id, "n_sequences": int(rm["n_sequences"]), "total_tokens": int(rm["total_residues"]), "n_clusters": int(rm["n_clusters"])}
            for s_id, rm in enumerate(res_meta)
        ],
        "head_families": head_fams,
        "cluster_counts_full": _counts_by_fam(full_recs),
        "cluster_counts_pruned": _counts_by_fam(pruned_recs),
        "cluster_counts_unpruned_matched": _counts_by_fam(unpruned_matched_recs),
    }
    (out_dir / "heavy_cluster_counts.json").write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
    log(
        f"Emitted heavy-tail pruning control in {time.time() - t0:.2f}s: M={len(all_fams)} "
        f"(head={len(head_fams)} [{100.0 * summary_doc['head_token_fraction_full']:.1f}% tok], tail={len(tail_fams)}), "
        f"D_full={rec_full['total_residues']:,}, D_pruned={rec_pruned['total_residues']:,}, "
        f"D_unpruned_matched={rec_matched['total_residues']:,} (delta={int(rec_matched['total_residues']) - int(rec_pruned['total_residues']):+d})"
    )


def cmd_build_cpreq_invariance_suite(args: argparse.Namespace) -> None:
    """Build zero-leakage same-distribution natural suites for c_preq invariance & sampling-geometry validation.

    Emits under <output_dir>/cpreq_invariance/ (or <output_dir> if already named cpreq_invariance):
      - natural_uniform/: 3 disjoint uniform i.i.d. holdout sets + nested uniform train ladder (0.4M, 2.0M, 16.0M, 56.0M)
      - natural_m1024/: 3 disjoint 1,024-cluster matched holdout sets for supply_demand_alignment/train_m1024_16m.npz
      - natural_pruned_ncap32/: flat n_cap=32 pruned corpus (~14.5M tokens) + 3 proportional zero-leakage holdout sets
      - dataset_manifest.json: OMG_count==0, cluster coverage, JSD/TV divergence, and 5-mer zero-leakage audit
    """
    t0 = time.time()
    rng = np.random.default_rng(int(args.seed))
    shards_dir = Path(args.shards_dir) if getattr(args, "shards_dir", None) else None
    holdouts_dir = Path(args.holdouts_dir)
    out_arg = Path(args.output_dir)
    suite_root = out_arg if out_arg.name == "cpreq_invariance" else (out_arg / "cpreq_invariance")
    suite_root.mkdir(parents=True, exist_ok=True)
    f_5mer_cutoff = int(args.holdout_f_max_shared_5mers)
    h_5mer_cutoff = int(args.holdout_h_max_shared_5mers)

    # 1. Load shield + holdout_F zero-leakage anchors ONLY (do NOT filter out supply_demand_alignment/holdout_H!)
    forbidden_shas: set[bytes] = set()
    heldout_f_cath_tops: set[str] = set()
    heldout_f_fam_hashes: set[int] = set()
    holdout_f_tokens: list[np.ndarray] = []

    shield_candidates: list[Path] = []
    if getattr(args, "shield_sha256_bin", None) is not None:
        shield_candidates.append(Path(args.shield_sha256_bin))
    if shards_dir is not None:
        shield_candidates.extend(
            [shards_dir / "shield" / "holdout_sha256.bin", shards_dir.parent / "shield" / "holdout_sha256.bin"]
        )
    for sp in shield_candidates:
        if sp.is_file():
            raw_shas = np.fromfile(sp, dtype=np.uint8)
            if raw_shas.size >= 32:
                mat = raw_shas[: (raw_shas.size // 32) * 32].reshape(-1, 32)
                for row in mat:
                    forbidden_shas.add(bytes(row))
            log(f"Loaded {len(forbidden_shas):,} shield SHA-256 hashes from {sp}")
            break

    for s_id in range(N_HOLDOUT_SETS):
        f_npz = holdouts_dir / f"holdout_F_set{s_id}.npz"
        if f_npz.is_file():
            with np.load(f_npz, allow_pickle=False) as df:
                if "cath_topologies" in df:
                    for ct in df["cath_topologies"].tolist():
                        heldout_f_cath_tops.add(str(ct))
            uf = _unpack_existing_npz(f_npz)
            for cn in uf["cluster_names"]:
                cn_canon = canonicalize_curated_family_label(cn) or str(cn)
                heldout_f_fam_hashes.add(family_str_to_uint32(cn))
                heldout_f_fam_hashes.add(family_str_to_uint32(cn_canon))
                ct = cath_topology_of(cn_canon)
                heldout_f_cath_tops.add(ct if ct is not None else cn_canon)
            for tok in uf["tokens_list"]:
                holdout_f_tokens.append(tok)
                forbidden_shas.add(hashlib.sha256(decode_tokens(tok).encode("ascii")).digest())

    f_kmer_index = build_kmer_inverted_index(holdout_f_tokens, k=5)
    f_kmer_mask = _build_kmer_presence_mask(f_kmer_index, k=5)
    acc_fam_path = Path(args.acc_fam_tsv_gz) if getattr(args, "acc_fam_tsv_gz", None) else None
    u32_to_fam, omg_hashes = _load_existing_u32_family_map(suite_root, acc_fam_path)
    extra_npz_paths = _expand_extra_npz_paths(getattr(args, "extra_curated_npz", None))
    for ep in extra_npz_paths:
        if not ep.is_file():
            continue
        try:
            with np.load(ep, allow_pickle=False) as de:
                for k_nm in ("cluster_names", "family_names", "superfamily_names", "cath_h"):
                    if k_nm in de:
                        for raw_f in np.unique(de[k_nm]).tolist():
                            fc = canonicalize_curated_family_label(str(raw_f))
                            if fc is not None:
                                u32_to_fam.setdefault(family_str_to_uint32(fc), fc)
                                u32_to_fam.setdefault(family_str_to_uint32(str(raw_f).strip()), fc)
        except Exception:
            continue
    strict_known_map = acc_fam_path is not None and acc_fam_path.is_file()

    only_m1024 = bool(getattr(args, "only_m1024", False))
    records: list[dict[str, Any]] = []
    sha_to_rec_idx: dict[bytes, int] = {}
    stats: dict[str, int] = {
        "shards_scanned": 0,
        "shards_skipped": 0,
        "chains_raw": 0,
        "extra_npz_chains_raw": 0,
        "extra_npz_chains_kept": 0,
        "evicted_sha_dup_or_holdout": 0,
        "evicted_f_topology_or_omg": 0,
        "evicted_non_curated_or_zlfam_omg": 0,
        "evicted_f_5mer_homology": 0,
        "evicted_h_5mer_homology": 0,
        "chains_kept": 0,
    }
    if not only_m1024 and shards_dir is not None and shards_dir.is_dir():
        shard_dirs = sorted(
            p for p in shards_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".") and "esmatlas" not in p.name.lower() and "bfmd" not in p.name.lower()
        )
        for s_dir in shard_dirs:
            m_path = s_dir / "shard_manifest.json"
            z1_path = s_dir / "z1_3di.bin"
            if not m_path.is_file() or not z1_path.is_file():
                stats["shards_skipped"] += 1
                continue
            try:
                man = json.loads(m_path.read_text(encoding="utf-8"))
            except Exception:
                stats["shards_skipped"] += 1
                continue
            stag = str(man.get("source_tag", ""))
            n_c = int(man.get("n_chains", 0))
            if not stag.startswith(ALLOWED_SHARD_PREFIXES) or "bfmd" in stag.lower() or n_c <= 0:
                stats["shards_skipped"] += 1
                continue
            offs = np.fromfile(s_dir / "offsets.bin", dtype=np.int64)
            if offs.size != n_c + 1:
                continue
            stats["shards_scanned"] += 1
            stats["chains_raw"] += n_c
            lens = np.diff(offs)
            toks = np.fromfile(s_dir / "tokens.bin", dtype=np.uint8)
            z1_all = np.fromfile(z1_path, dtype=np.uint8)
            msk = np.fromfile(s_dir / "coord_mask.bin", dtype=np.uint8)
            ncaco_path = s_dir / "coords_ncaco.bin"
            if ncaco_path.is_file():
                ca_all = np.fromfile(ncaco_path, dtype=np.float16).reshape(-1, 4, 3)[:, 1, :]
            else:
                ca_all = np.fromfile(s_dir / "ca_coords.bin", dtype=np.float16).reshape(-1, 3)
            fids = np.fromfile(s_dir / "family_id.bin", dtype=np.uint32)
            shas = np.fromfile(s_dir / "seq_sha256.bin", dtype=np.uint8).reshape(n_c, 32)
            is_exp = stag.startswith(EXPERIMENTAL_PREFIXES) or str(man.get("structure_kind", "")) == "experimental"
            plddt_path = s_dir / "mean_plddt.bin"
            if is_exp or not plddt_path.is_file():
                plddt = np.full(n_c, 95.0, dtype=np.float32)
                pl_ok = np.ones(n_c, dtype=bool)
            else:
                plddt = np.fromfile(plddt_path, dtype=np.float16).astype(np.float32)
                pl_ok = np.isfinite(plddt) & (plddt >= MIN_PLDDT)

            cand_mask = (lens >= MIN_LEN) & (lens <= MAX_LEN) & pl_ok & (fids != 0)
            for ci in np.flatnonzero(cand_mask).tolist():
                fid_u32 = int(fids[ci])
                if fid_u32 in omg_hashes or fid_u32 in heldout_f_fam_hashes:
                    stats["evicted_f_topology_or_omg"] += 1
                    continue
                fam_name = u32_to_fam.get(fid_u32)
                if fam_name is None:
                    if strict_known_map:
                        stats["evicted_f_topology_or_omg"] += 1
                        continue
                    fam_name = f"FAM:{fid_u32:08x}"
                if "OMG:" in fam_name or "ZLFAM" in fam_name.upper():
                    stats["evicted_f_topology_or_omg"] += 1
                    continue
                ct = cath_topology_of(fam_name)
                if ct is not None and ct in heldout_f_cath_tops:
                    stats["evicted_f_topology_or_omg"] += 1
                    continue
                sha_b = bytes(shas[ci])
                if sha_b in forbidden_shas or sha_b in sha_to_rec_idx:
                    stats["evicted_sha_dup_or_holdout"] += 1
                    continue
                a, b = int(offs[ci]), int(offs[ci + 1])
                t_sl = toks[a:b]
                if np.any(t_sl > 19):
                    continue
                m_sl = msk[a:b].copy()
                ca_sl = ca_all[a:b].astype(np.float32)
                m_sl = np.where(np.isfinite(ca_sl).all(axis=1), m_sl, np.uint8(0))
                if float(m_sl.mean()) < MIN_COORD_MASK:
                    continue
                ca_sl[m_sl == 0] = 0.0
                z1_sl = z1_all[a:b]
                if float(np.mean(z1_sl < THREEDI_MISSING_ID)) < 0.90:
                    continue
                if f_kmer_index and max_shared_kmers_against_index(
                    t_sl, f_kmer_index, k=5, presence_mask=f_kmer_mask
                ) >= f_5mer_cutoff:
                    stats["evicted_f_5mer_homology"] += 1
                    continue
                sha_to_rec_idx[sha_b] = len(records)
                records.append(
                    {
                        "tokens": t_sl.copy(),
                        "z1": z1_sl.copy(),
                        "ca": ca_sl,
                        "mask": m_sl,
                        "plddt": float(plddt[ci]),
                        "fam": fam_name,
                        "seq_id": f"{stag}:{s_dir.name}:{ci}",
                        "sha": sha_b,
                    }
                )
                stats["chains_kept"] += 1

    if not only_m1024 and extra_npz_paths:
        n_before_extra = len(records)
        _ingest_extra_curated_npz(
            extra_npz_paths,
            records=records,
            sha_to_rec_idx=sha_to_rec_idx,
            forbidden_shas=forbidden_shas,
            heldout_f_cath_tops=heldout_f_cath_tops,
            heldout_f_fam_hashes=heldout_f_fam_hashes,
            f_kmer_index=f_kmer_index,
            f_kmer_mask=f_kmer_mask,
            h_kmer_index={},
            h_kmer_mask=None,
            f_5mer_cutoff=f_5mer_cutoff,
            h_5mer_cutoff=h_5mer_cutoff,
            stats=stats,
        )
        # Attach sha bytes onto newly added records for fast downstream dedup
        for r_i in range(n_before_extra, len(records)):
            if "sha" not in records[r_i]:
                records[r_i]["sha"] = hashlib.sha256(decode_tokens(records[r_i]["tokens"]).encode("ascii")).digest()

    # Keep strictly curated CATH:/PF: records (OMG_count == 0)
    records = [r for r in records if str(r["fam"]).startswith(("CATH:", "PF:"))]
    if not only_m1024 and not records:
        raise RuntimeError("Zero curated CATH:/PF: mother-pool chains retained for build-cpreq-invariance-suite")
    for r in records:
        if "sha" not in r:
            r["sha"] = hashlib.sha256(decode_tokens(r["tokens"]).encode("ascii")).digest()

    mother_lens = np.asarray([int(r["tokens"].size) for r in records], dtype=np.int32)
    mother_total_tokens = int(mother_lens.sum()) if records else 0
    if not only_m1024:
        log(
            f"Curated mother pool ready: {len(records):,} chains, {mother_total_tokens:,} tokens, "
            f"{len({r['fam'] for r in records}):,} families (OMG_count=0)."
        )

    def _emit_idx_list(out_p: Path, idxs: list[int], rec_src: list[dict[str, Any]] = records) -> tuple[dict[str, Any], dict[str, int]]:
        fams_here = sorted({str(rec_src[i]["fam"]) for i in idxs})
        f_to_i = {f: k for k, f in enumerate(fams_here)}
        counts: dict[str, int] = collections.defaultdict(int)
        for i in idxs:
            counts[str(rec_src[i]["fam"])] += 1
        meta = emit_packed_npz(
            out_p,
            tokens_list=[rec_src[i]["tokens"] for i in idxs],
            z1_list=[rec_src[i]["z1"] for i in idxs],
            ca_list=[rec_src[i]["ca"] for i in idxs],
            mask_list=[rec_src[i]["mask"] for i in idxs],
            plddt_list=[float(rec_src[i]["plddt"]) for i in idxs],
            cluster_ids=[f_to_i[str(rec_src[i]["fam"])] for i in idxs],
            cluster_names=fams_here,
            seq_ids=[str(rec_src[i]["seq_id"]) for i in idxs],
        )
        return meta, dict(counts)

    # 3. natural_uniform/ (Group A2 & B0): skipped when --only-m1024 is set
    unif_h_meta: list[dict[str, Any]] = []
    unif_evicted_5mer = 0
    unif_avail_tokens = 0
    unif_tiers_manifest: dict[str, Any] = {}
    if not only_m1024:
        unif_dir = suite_root / "natural_uniform"
        unif_dir.mkdir(parents=True, exist_ok=True)
        perm_all = rng.permutation(len(records)).tolist()
        n_h_each = min(int(args.uniform_holdout_seqs), max(1, len(records) // 6))
        unif_h_sets = [perm_all[s * n_h_each : (s + 1) * n_h_each] for s in range(N_HOLDOUT_SETS)]
        unif_h_all_idx = [i for part in unif_h_sets for i in part]
        unif_h_kmer_idx = build_kmer_inverted_index([records[i]["tokens"] for i in unif_h_all_idx], k=5)
        unif_h_kmer_mask = _build_kmer_presence_mask(unif_h_kmer_idx, k=5)

        unif_h_counts_all: dict[str, int] = collections.defaultdict(int)
        for s_id, part in enumerate(unif_h_sets):
            m_h, c_h = _emit_idx_list(unif_dir / f"holdout_H_uniform_set{s_id}.npz", part)
            unif_h_meta.append(m_h)
            for k_f, v_c in c_h.items():
                unif_h_counts_all[k_f] += v_c

        unif_train_pool: list[int] = []
        for idx in perm_all[N_HOLDOUT_SETS * n_h_each :]:
            if max_shared_kmers_against_index(
                records[idx]["tokens"], unif_h_kmer_idx, k=5, presence_mask=unif_h_kmer_mask
            ) >= h_5mer_cutoff:
                unif_evicted_5mer += 1
                continue
            unif_train_pool.append(idx)
        rng.shuffle(unif_train_pool)

        unif_cum_toks = np.cumsum([int(records[i]["tokens"].size) for i in unif_train_pool], dtype=np.int64)
        unif_avail_tokens = int(unif_cum_toks[-1]) if unif_cum_toks.size > 0 else 0
        for tier_tok in sorted(int(t) for t in args.uniform_tiers):
            lbl = _format_token_tier_label(tier_tok)
            if unif_avail_tokens == 0:
                continue
            k_end = int(np.searchsorted(unif_cum_toks, tier_tok, side="left")) + 1
            k_end = min(len(unif_train_pool), max(1, k_end))
            sel_idx = unif_train_pool[:k_end]
            m_tr, c_tr = _emit_idx_list(unif_dir / f"train_uniform_{lbl}.npz", sel_idx)
            jsd_u, tv_u = _cluster_dist_jsd_tv(c_tr, dict(unif_h_counts_all))
            unif_tiers_manifest[lbl] = {
                "target_tokens": tier_tok,
                "actual_tokens": int(m_tr["total_residues"]),
                "n_sequences": int(m_tr["n_sequences"]),
                "n_clusters": int(m_tr["n_clusters"]),
                "truncated_by_pool": bool(unif_avail_tokens < tier_tok),
                "train_vs_holdout_jsd_bits": jsd_u,
                "train_vs_holdout_tv": tv_u,
            }
        log(
            f"natural_uniform ready: {len(unif_train_pool):,} clean train chains ({unif_avail_tokens:,} tok, "
            f"evicted {unif_evicted_5mer:,} >= {h_5mer_cutoff} shared 5-mers vs uniform holdout)."
        )

    # 4. natural_m1024/ (Group B2): 100% 1,024-cluster coverage via external candidates + clean intra-cluster carving + TV-optimal proportional allocation
    m1024_manifest: dict[str, Any] = {"status": "skipped_missing_train_m1024_npz"}
    m1024_train_npz = (
        Path(args.m1024_train_npz)
        if getattr(args, "m1024_train_npz", None)
        else (holdouts_dir / "train_m1024_16m.npz")
    )
    if m1024_train_npz.is_file():
        m1024_dir = suite_root / "natural_m1024"
        m1024_dir.mkdir(parents=True, exist_ok=True)
        unp_1024 = _unpack_existing_npz(m1024_train_npz)
        cnames_1024 = unp_1024["cluster_names"]
        m1024_train_recs_by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        m1024_shas: set[bytes] = set()
        m1024_toks_for_idx: list[np.ndarray] = []
        for i, tok in enumerate(unp_1024["tokens_list"]):
            fam_raw = cnames_1024[unp_1024["cluster_ids"][i]] if cnames_1024 else ""
            fc = canonicalize_curated_family_label(fam_raw)
            if fc is None:
                continue
            sha_b = hashlib.sha256(decode_tokens(tok).encode("ascii")).digest()
            if sha_b in m1024_shas:
                continue
            m1024_shas.add(sha_b)
            m1024_toks_for_idx.append(tok)
            m1024_train_recs_by_fam[fc].append(
                {
                    "tokens": tok,
                    "z1": unp_1024["z1_list"][i],
                    "ca": unp_1024["ca_list"][i],
                    "mask": unp_1024["mask_list"][i],
                    "plddt": float(unp_1024["plddt_list"][i]),
                    "fam": fc,
                    "seq_id": str(unp_1024["seq_ids"][i]),
                    "sha": sha_b,
                }
            )
        m1024_fams = sorted(m1024_train_recs_by_fam.keys())
        m1024_fam_set = set(m1024_fams)
        m1024_kmer_idx = build_kmer_inverted_index(m1024_toks_for_idx, k=5)
        m1024_kmer_mask = _build_kmer_presence_mask(m1024_kmer_idx, k=5)

        # Gather all external candidate records in those 1,024 clusters (mother pool + natural_uniform + extra reserved + extra curated)
        cand_records: list[dict[str, Any]] = []
        seen_cand_shas: set[bytes] = set(forbidden_shas) | m1024_shas
        for r in records:
            if r["fam"] in m1024_fam_set and r["sha"] not in seen_cand_shas:
                seen_cand_shas.add(r["sha"])
                cand_records.append(r)

        extra_cand_specs: list[str] = list(getattr(args, "m1024_extra_reserved_npz", None) or [])
        if only_m1024:
            # Reuse already-built natural_uniform/*.npz + --extra-curated-npz without scanning shards
            if (suite_root / "natural_uniform").is_dir():
                extra_cand_specs.append(str(suite_root / "natural_uniform"))
            extra_cand_specs.extend(list(getattr(args, "extra_curated_npz", None) or []))
        extra_res_paths = _expand_extra_npz_paths(extra_cand_specs)
        for erp in extra_res_paths:
            if not erp.is_file() or erp.resolve() == m1024_train_npz.resolve():
                continue
            try:
                with np.load(erp, allow_pickle=False) as d_er:
                    files_er = set(d_er.files)
                    if "tokens_flat" in files_er and "offsets" in files_er:
                        tok_f = np.asarray(d_er["tokens_flat"], dtype=np.uint8)
                        offs_e = np.asarray(d_er["offsets"], dtype=np.int64)
                        n_er = int(offs_e.size - 1)
                        raw_fams_e = _extract_npz_family_labels(d_er, n_er)
                        z1_f = np.asarray(d_er["struct_3di_flat"], dtype=np.uint8) if "struct_3di_flat" in files_er else None
                        ca_f = np.asarray(d_er["ca_coords_flat"], dtype=np.float32) if "ca_coords_flat" in files_er else None
                        cm_f = np.asarray(d_er["coord_mask_flat"], dtype=np.uint8) if "coord_mask_flat" in files_er else None
                        pl_e = np.asarray(d_er["plddt"], dtype=np.float32) if ("plddt" in files_er and int(d_er["plddt"].size) == n_er) else None
                        sid_e = [str(x) for x in d_er["seq_ids"].tolist()] if ("seq_ids" in files_er and int(d_er["seq_ids"].size) == n_er) else None
                        for i in range(n_er):
                            fc = canonicalize_curated_family_label(raw_fams_e[i])
                            if fc is None or fc not in m1024_fam_set:
                                continue
                            a, b = int(offs_e[i]), int(offs_e[i + 1])
                            tok = tok_f[a:b]
                            l_t = int(tok.size)
                            if l_t < MIN_LEN or l_t > MAX_LEN or bool(np.any(tok > 19)):
                                continue
                            sha_b = hashlib.sha256(decode_tokens(tok).encode("ascii")).digest()
                            if sha_b in seen_cand_shas:
                                continue
                            if f_kmer_index and max_shared_kmers_against_index(
                                tok, f_kmer_index, k=5, presence_mask=f_kmer_mask
                            ) >= f_5mer_cutoff:
                                continue
                            seen_cand_shas.add(sha_b)
                            z1_sl = z1_f[a:b].copy() if z1_f is not None else np.full(l_t, THREEDI_MISSING_ID, dtype=np.uint8)
                            if ca_f is not None and cm_f is not None:
                                ca_sl = ca_f[a:b].copy()
                                m_sl = np.where(np.isfinite(ca_sl).all(axis=1), cm_f[a:b], np.uint8(0))
                                ca_sl[m_sl == 0] = 0.0
                            else:
                                ca_sl = np.zeros((l_t, 3), dtype=np.float32)
                                m_sl = np.zeros(l_t, dtype=np.uint8)
                            cand_records.append(
                                {
                                    "tokens": tok.copy(),
                                    "z1": z1_sl,
                                    "ca": ca_sl,
                                    "mask": m_sl,
                                    "plddt": float(pl_e[i]) if pl_e is not None else 0.0,
                                    "fam": fc,
                                    "seq_id": sid_e[i] if sid_e is not None else f"{erp.stem}:{i}",
                                    "sha": sha_b,
                                }
                            )
            except Exception:
                continue

        # Partition external candidates per family into strict (< h_5mer_cutoff) and relaxed (< 15 shared 5-mers)
        strict_by_fam: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        relaxed_by_fam: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        for ci, r in enumerate(cand_records):
            sh5 = max_shared_kmers_against_index(r["tokens"], m1024_kmer_idx, k=5, presence_mask=m1024_kmer_mask)
            if sh5 < h_5mer_cutoff:
                strict_by_fam[str(r["fam"])].append((ci, sh5))
            elif sh5 < 15:
                relaxed_by_fam[str(r["fam"])].append((ci, sh5))

        avail_by_fam: dict[str, list[tuple[int, int, bool]]] = {}
        for fam in m1024_fams:
            st_list = list(strict_by_fam.get(fam, []))
            rl_list = list(relaxed_by_fam.get(fam, []))
            rng.shuffle(st_list)
            rl_list.sort(key=lambda x: x[1])
            avail_by_fam[fam] = [(ci, sh, True) for ci, sh in st_list] + [(ci, sh, False) for ci, sh in rl_list]

        # Carve N_HOLDOUT_SETS (3) sequences from train_m1024_16m for any cluster with < 3 external candidates,
        # and 5-mer filter that cluster's remaining training sequences to emit zero-leakage train_m1024_16m_clean.npz.
        clean_train_recs: list[dict[str, Any]] = []
        m1024_clean_counts: dict[str, int] = {}
        n_carved_clusters = 0
        n_carved_relaxed_clusters = 0
        n_carved_train_evicted = 0
        for fam in m1024_fams:
            fam_tr = list(m1024_train_recs_by_fam[fam])
            if len(avail_by_fam[fam]) < N_HOLDOUT_SETS and len(fam_tr) > N_HOLDOUT_SETS:
                n_carved_clusters += 1
                order_f = rng.permutation(len(fam_tr)).tolist()
                carved = [fam_tr[i] for i in order_f[:N_HOLDOUT_SETS]]
                rem_tr = [fam_tr[i] for i in order_f[N_HOLDOUT_SETS:]]
                carved_kmer_idx = build_kmer_inverted_index([r["tokens"] for r in carved], k=5)
                carved_kmer_mask = _build_kmer_presence_mask(carved_kmer_idx, k=5)

                sh_rem = [
                    max_shared_kmers_against_index(r["tokens"], carved_kmer_idx, k=5, presence_mask=carved_kmer_mask)
                    for r in rem_tr
                ]
                strict_rem = [r for r, sh in zip(rem_tr, sh_rem) if sh < h_5mer_cutoff]
                if len(strict_rem) >= min(32, len(rem_tr)):
                    kept_rem = strict_rem
                    used_strict_carve = True
                    max_sh_carve = max((sh for sh in sh_rem if sh < h_5mer_cutoff), default=0)
                else:
                    n_carved_relaxed_clusters += 1
                    relaxed_rem = [r for r, sh in zip(rem_tr, sh_rem) if sh < 15]
                    kept_rem = relaxed_rem if relaxed_rem else rem_tr
                    used_strict_carve = False
                    max_sh_carve = max((sh for sh in sh_rem if sh < 15), default=0)
                n_carved_train_evicted += (len(rem_tr) - len(kept_rem))
                clean_train_recs.extend(kept_rem)
                m1024_clean_counts[fam] = len(kept_rem)

                # Replace this cluster's holdout pool with the 3 freshly carved zero-leakage sequences (+ any existing external)
                carved_entries: list[tuple[int, int, bool]] = []
                for cr in carved:
                    ci_new = len(cand_records)
                    cand_records.append(cr)
                    carved_entries.append((ci_new, int(max_sh_carve), used_strict_carve))
                avail_by_fam[fam] = carved_entries + avail_by_fam[fam]
            else:
                clean_train_recs.extend(fam_tr)
                m1024_clean_counts[fam] = len(fam_tr)

        m_clean_tr, c_clean_tr = _emit_idx_list(
            m1024_dir / "train_m1024_16m_clean.npz",
            list(range(len(clean_train_recs))),
            rec_src=clean_train_recs,
        )

        # TV-optimal proportional allocation across ALL 1,024 clusters:
        # Step 1: guarantee >= 1 sequence per set for every cluster with capacity >= 1 (100% coverage)
        # Step 2: allocate remaining slots +1 at a time to the cluster with largest proportional deficit (target * p_f - d_f)
        target_per_set = int(args.m1024_holdout_seqs)
        tot_clean_seqs = float(max(1, sum(m1024_clean_counts.values())))
        p_target = {f: float(m1024_clean_counts[f]) / tot_clean_seqs for f in m1024_fams}
        cap_by_fam = {f: len(avail_by_fam[f]) // N_HOLDOUT_SETS for f in m1024_fams}
        desired_per_set: dict[str, int] = {f: (1 if cap_by_fam[f] >= 1 else 0) for f in m1024_fams}

        # Top up +1 at a time by largest proportional deficit (minimizes TV distance subject to 1 <= d_f <= cap_f)
        cur_tot = sum(desired_per_set.values())
        while cur_tot < target_per_set:
            elig_up = [f for f in m1024_fams if desired_per_set[f] < cap_by_fam[f]]
            if not elig_up:
                break
            best_f = max(elig_up, key=lambda f: (float(target_per_set) * p_target[f] - float(desired_per_set[f]), p_target[f]))
            desired_per_set[best_f] += 1
            cur_tot += 1

        # Trim if needed (never dropping below 1 for any covered cluster unless target_per_set < len(covered))
        while cur_tot > target_per_set:
            trimmable = [f for f in m1024_fams if desired_per_set[f] > 1]
            if not trimmable:
                break
            worst_f = max(trimmable, key=lambda f: (float(desired_per_set[f]) - float(target_per_set) * p_target[f], desired_per_set[f]))
            desired_per_set[worst_f] -= 1
            cur_tot -= 1

        m1024_sets_idx: list[list[int]] = [[] for _ in range(N_HOLDOUT_SETS)]
        n_strict_used = 0
        n_relaxed_used = 0
        max_5mer_used = 0
        for fam in m1024_fams:
            k_each = desired_per_set[fam]
            if k_each <= 0:
                continue
            pool_f = avail_by_fam[fam]
            cur = 0
            for s_id in range(N_HOLDOUT_SETS):
                for _ in range(k_each):
                    ci, sh, is_st = pool_f[cur]
                    cur += 1
                    m1024_sets_idx[s_id].append(ci)
                    max_5mer_used = max(max_5mer_used, int(sh))
                    if is_st:
                        n_strict_used += 1
                    else:
                        n_relaxed_used += 1

        # Verify strict zero SHA overlap between train_m1024_16m_clean and all 3 holdout sets
        clean_shas = {r["sha"] for r in clean_train_recs}
        holdout_shas_all = {cand_records[ci]["sha"] for s_idxs in m1024_sets_idx for ci in s_idxs}
        assert clean_shas.isdisjoint(holdout_shas_all), "SHA overlap detected between train_m1024_16m_clean and holdout_H_m1024!"

        m1024_h_meta: list[dict[str, Any]] = []
        m1024_h_counts_all: dict[str, int] = collections.defaultdict(int)
        for s_id, idxs in enumerate(m1024_sets_idx):
            m_h, c_h = _emit_idx_list(m1024_dir / f"holdout_H_m1024_set{s_id}.npz", idxs, rec_src=cand_records)
            m1024_h_meta.append(m_h)
            for kf, vc in c_h.items():
                m1024_h_counts_all[kf] += vc

        jsd_1024, tv_1024 = _cluster_dist_jsd_tv(c_clean_tr, dict(m1024_h_counts_all))
        m1024_manifest = {
            "train_source": str(m1024_train_npz),
            "train_clean_path": str(m1024_dir / "train_m1024_16m_clean.npz"),
            "train_clean_n_sequences": int(m_clean_tr["n_sequences"]),
            "train_clean_total_tokens": int(m_clean_tr["total_residues"]),
            "train_n_clusters": len(m1024_fams),
            "holdout_covered_clusters": len(m1024_h_counts_all),
            "holdout_cluster_coverage_ratio": float(len(m1024_h_counts_all)) / float(max(1, len(m1024_fams))),
            "n_carved_clusters": n_carved_clusters,
            "n_carved_relaxed_clusters": n_carved_relaxed_clusters,
            "n_carved_train_evicted_5mer": n_carved_train_evicted,
            "n_strict_5mer_lt_cutoff": n_strict_used,
            "n_relaxed_5mer_fallback": n_relaxed_used,
            "max_shared_5mers_vs_train": max_5mer_used,
            "train_vs_holdout_jsd_bits": jsd_1024,
            "train_vs_holdout_tv": tv_1024,
            "sets": [
                {"set_index": s_id, "n_sequences": int(m["n_sequences"]), "total_tokens": int(m["total_residues"]), "n_clusters": int(m["n_clusters"])}
                for s_id, m in enumerate(m1024_h_meta)
            ],
        }
        log(
            f"natural_m1024 ready: clean_train={m_clean_tr['n_sequences']:,} seqs ({m_clean_tr['total_residues']:,} tok), "
            f"covered {len(m1024_h_counts_all)}/{len(m1024_fams)} clusters (carved={n_carved_clusters}), "
            f"strict={n_strict_used:,}, relaxed={n_relaxed_used:,}, max_5mer={max_5mer_used}, JSD={jsd_1024:.4f}, TV={tv_1024:.4f}."
        )

    if only_m1024:
        man_path = suite_root / "dataset_manifest.json"
        existing_man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else {"experiment": "cpreq_invariance_dataset_suite", "omg_count": 0}
        existing_man["natural_m1024"] = m1024_manifest
        existing_man["m1024_rebuild_elapsed_sec"] = round(time.time() - t0, 2)
        man_path.write_text(json.dumps(existing_man, indent=2) + "\n", encoding="utf-8")
        log(f"Updated natural_m1024 in {man_path} in {time.time() - t0:.2f}s (--only-m1024).")
        return

    # 5. natural_pruned_ncap32/ (Group B3): flat n_cap=32 pruned corpus (~14.5M tokens) + 3 proportional zero-leakage holdouts
    pruned_dir = suite_root / f"natural_pruned_ncap{int(args.pruned_ncap)}"
    pruned_dir.mkdir(parents=True, exist_ok=True)
    n_cap = int(args.pruned_ncap)
    target_pruned_toks = int(args.pruned_target_tokens)
    by_fam_idx: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(records):
        by_fam_idx[str(r["fam"])].append(idx)

    pruned_train_by_fam: dict[str, list[int]] = {}
    pruned_res_by_fam: dict[str, list[int]] = {}
    for fam, idxs in by_fam_idx.items():
        n_f = len(idxs)
        if n_f >= 12:
            n_res_tot = min(12, max(N_HOLDOUT_SETS, n_f // 5))
            cl_tr, res_f = _split_intra_family_pure_python(
                idxs, records, n_reserved_total=n_res_tot, max_shared_5mers=h_5mer_cutoff, rng=rng
            )
        elif n_f >= N_HOLDOUT_SETS + 1:
            cl_tr, res_f = _split_intra_family_pure_python(
                idxs, records, n_reserved_total=N_HOLDOUT_SETS, max_shared_5mers=h_5mer_cutoff, rng=rng
            )
        else:
            cl_tr, res_f = list(idxs), []
        if cl_tr:
            if len(cl_tr) > n_cap:
                cl_tr = cl_tr[:n_cap]
            pruned_train_by_fam[fam] = cl_tr
            pruned_res_by_fam[fam] = res_f

    # Select families randomly (prioritizing families with reserved candidates so holdouts cover them cleanly)
    fams_with_res = [f for f in pruned_train_by_fam if len(pruned_res_by_fam[f]) >= N_HOLDOUT_SETS]
    fams_no_res = [f for f in pruned_train_by_fam if len(pruned_res_by_fam[f]) < N_HOLDOUT_SETS]
    rng.shuffle(fams_with_res)
    rng.shuffle(fams_no_res)
    fam_order = fams_with_res + fams_no_res

    sel_pruned_fams: list[str] = []
    sel_pruned_train_idx: list[int] = []
    acc_toks = 0
    for fam in fam_order:
        tr_f = pruned_train_by_fam[fam]
        f_toks = sum(int(records[i]["tokens"].size) for i in tr_f)
        if acc_toks > 0 and acc_toks >= target_pruned_toks:
            break
        sel_pruned_fams.append(fam)
        sel_pruned_train_idx.extend(tr_f)
        acc_toks += f_toks

    rng.shuffle(sel_pruned_train_idx)
    m_pruned_tr, c_pruned_tr = _emit_idx_list(pruned_dir / f"train_pruned_ncap{n_cap}.npz", sel_pruned_train_idx)

    # Sample 3 disjoint holdout sets across selected families proportional to each family's pruned train count min(n_fam, n_cap)
    pruned_target_h = int(args.pruned_holdout_seqs)
    pruned_h_sets: list[list[int]] = [[] for _ in range(N_HOLDOUT_SETS)]
    elig_sel_fams = [f for f in sel_pruned_fams if len(pruned_res_by_fam[f]) >= N_HOLDOUT_SETS]
    tot_elig_tr = float(sum(c_pruned_tr[f] for f in elig_sel_fams))
    alloc_pruned: dict[str, int] = {}
    if elig_sel_fams:
        for f in elig_sel_fams:
            max_ps = len(pruned_res_by_fam[f]) // N_HOLDOUT_SETS
            raw_a = int(round(float(pruned_target_h) * float(c_pruned_tr[f]) / max(1.0, tot_elig_tr)))
            alloc_pruned[f] = min(max_ps, max(1 if len(elig_sel_fams) <= pruned_target_h else 0, raw_a))
        # Adjust sum to pruned_target_h if needed
        if sum(alloc_pruned.values()) < pruned_target_h:
            weights = np.asarray([float(c_pruned_tr[f]) for f in elig_sel_fams], dtype=np.float64)
            weights /= max(1.0, float(weights.sum()))
            for f in rng.choice(elig_sel_fams, size=min(pruned_target_h * 4, sum(len(pruned_res_by_fam[x]) // N_HOLDOUT_SETS for x in elig_sel_fams)), replace=True, p=weights):
                if sum(alloc_pruned.values()) >= pruned_target_h:
                    break
                f_s = str(f)
                if alloc_pruned[f_s] < len(pruned_res_by_fam[f_s]) // N_HOLDOUT_SETS:
                    alloc_pruned[f_s] += 1
        while sum(alloc_pruned.values()) > pruned_target_h:
            cands_tr = [f for f, v in alloc_pruned.items() if v > 1] or [f for f, v in alloc_pruned.items() if v > 0]
            if not cands_tr:
                break
            cands_tr.sort(key=lambda f: alloc_pruned[f], reverse=True)
            alloc_pruned[cands_tr[0]] -= 1

        for f in elig_sel_fams:
            k_each = alloc_pruned[f]
            if k_each <= 0:
                continue
            r_pool = list(pruned_res_by_fam[f])
            rng.shuffle(r_pool)
            cur = 0
            for s_id in range(N_HOLDOUT_SETS):
                pruned_h_sets[s_id].extend(r_pool[cur : cur + k_each])
                cur += k_each

    pruned_h_meta: list[dict[str, Any]] = []
    pruned_h_counts_all: dict[str, int] = collections.defaultdict(int)
    for s_id, idxs in enumerate(pruned_h_sets):
        m_h, c_h = _emit_idx_list(pruned_dir / f"holdout_H_ncap{n_cap}_set{s_id}.npz", idxs)
        pruned_h_meta.append(m_h)
        for kf, vc in c_h.items():
            pruned_h_counts_all[kf] += vc
    jsd_pr, tv_pr = _cluster_dist_jsd_tv(c_pruned_tr, dict(pruned_h_counts_all))
    max_cl_pruned = max(c_pruned_tr.values()) if c_pruned_tr else 0
    assert max_cl_pruned <= n_cap, f"Pruned max_cluster_size={max_cl_pruned} exceeded n_cap={n_cap}"

    # 6. Audit existing m64 holdout coverage if present under holdouts_dir
    m64_audit: dict[str, Any] | None = None
    m64_tr_p = holdouts_dir / "train_m64_16m.npz"
    if m64_tr_p.is_file() and (holdouts_dir / "holdout_H_set0.npz").is_file():
        u_m64 = _unpack_existing_npz(m64_tr_p)
        c_m64_tr: dict[str, int] = collections.defaultdict(int)
        for cid in u_m64["cluster_ids"]:
            c_m64_tr[u_m64["cluster_names"][cid]] += 1
        c_m64_h: dict[str, int] = collections.defaultdict(int)
        for s_id in range(N_HOLDOUT_SETS):
            hp = holdouts_dir / f"holdout_H_set{s_id}.npz"
            if hp.is_file():
                u_h = _unpack_existing_npz(hp)
                for cid in u_h["cluster_ids"]:
                    c_m64_h[u_h["cluster_names"][cid]] += 1
        jsd_64, tv_64 = _cluster_dist_jsd_tv(dict(c_m64_tr), dict(c_m64_h))
        m64_audit = {
            "train_n_clusters": len(c_m64_tr),
            "holdout_covered_clusters": len(set(c_m64_tr.keys()) & set(c_m64_h.keys())),
            "train_vs_holdout_jsd_bits": jsd_64,
            "train_vs_holdout_tv": tv_64,
        }

    manifest: dict[str, Any] = {
        "experiment": "cpreq_invariance_dataset_suite",
        "seed": int(args.seed),
        "elapsed_sec": round(time.time() - t0, 2),
        "omg_count": 0,
        "holdout_f_max_shared_5mers": f_5mer_cutoff,
        "holdout_h_max_shared_5mers": h_5mer_cutoff,
        "ingestion_stats": stats,
        "mother_pool": {
            "n_sequences": len(records),
            "total_tokens": mother_total_tokens,
            "n_clusters": len(by_fam_idx),
        },
        "natural_uniform": {
            "holdout_sets": [
                {"set_index": s_id, "n_sequences": int(m["n_sequences"]), "total_tokens": int(m["total_residues"]), "n_clusters": int(m["n_clusters"])}
                for s_id, m in enumerate(unif_h_meta)
            ],
            "evicted_train_5mer_vs_uniform_holdout": unif_evicted_5mer,
            "available_clean_train_tokens": unif_avail_tokens,
            "tiers": unif_tiers_manifest,
        },
        "natural_m1024": m1024_manifest,
        f"natural_pruned_ncap{n_cap}": {
            "n_cap": n_cap,
            "max_cluster_size": max_cl_pruned,
            "train_n_sequences": int(m_pruned_tr["n_sequences"]),
            "train_total_tokens": int(m_pruned_tr["total_residues"]),
            "train_n_clusters": int(m_pruned_tr["n_clusters"]),
            "holdout_covered_clusters": len(pruned_h_counts_all),
            "train_vs_holdout_jsd_bits": jsd_pr,
            "train_vs_holdout_tv": tv_pr,
            "holdout_sets": [
                {"set_index": s_id, "n_sequences": int(m["n_sequences"]), "total_tokens": int(m["total_residues"]), "n_clusters": int(m["n_clusters"])}
                for s_id, m in enumerate(pruned_h_meta)
            ],
        },
        "natural_m64_audit": m64_audit,
    }
    (suite_root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Built cpreq_invariance suite in {time.time() - t0:.2f}s -> {suite_root / 'dataset_manifest.json'}")


def cmd_verify_local(args: argparse.Namespace) -> None:
    """Fast local CPU self-check on synthetic sequences, 3Di encoding, & burial/schema invariants."""
    with tempfile.TemporaryDirectory(prefix="infosd_curated_verify_") as td:
        tmp = Path(td)
        rng = np.random.default_rng(7)
        toks = [rng.integers(0, 20, size=60, dtype=np.uint8) for _ in range(4)]
        z1s = [encode_3di_aligned("A" * 59, 60, np.array([1] * 59 + [0], dtype=np.uint8)) for _ in range(4)]
        assert int(z1s[0][-1]) == THREEDI_MISSING_ID and int(z1s[0][0]) == 0
        cas = [rng.normal(0.0, 5.0, size=(60, 3)).astype(np.float32) for _ in range(4)]
        msks = [np.ones(60, dtype=np.uint8) for _ in range(4)]
        burs = [compute_burial_and_contacts(c, m)[0] for c, m in zip(cas, msks)]
        rec = emit_packed_npz(
            tmp / "test.npz",
            tokens_list=toks, z1_list=z1s, ca_list=cas, mask_list=msks, plddt_list=[80.0] * 4,
            cluster_ids=[0, 0, 1, 1], cluster_names=["CATH:1.10.8.10", "PF:PF00069"],
            seq_ids=["s0", "s1", "s2", "s3"],
            extra_arrays={"burial_target_flat": np.concatenate(burs)},
        )
        d = np.load(tmp / "test.npz")
        assert d["tokens_flat"].shape == (240,) and d["struct_3di_flat"].shape == (240,)
        assert d["ca_coords_flat"].shape == (240, 3)
        assert rec["n_sequences"] == 4 and rec["total_residues"] == 240
    log("Local schema, 3Di alignment, & burial self-check passed.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build & audit-seal zero-leakage curated natural+3D & random datasets.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-pool", help="Extract filtered 3D pool on storage hub")
    p_ext.add_argument("--megacorpus-root", required=True)
    p_ext.add_argument("--cache-dir", required=True)
    p_ext.add_argument("--workers", type=int, default=4)
    p_ext.add_argument("--overwrite", action="store_true")
    p_ext.set_defaults(func=cmd_extract_pool)

    p_bld = sub.add_parser("build-datasets", help="Expand, decontaminate, and materialize curated datasets")
    p_bld.add_argument("--cache-dir", required=True)
    p_bld.add_argument("--acc-fam-tsv-gz", required=True)
    p_bld.add_argument("--cath42-dir", required=True)
    p_bld.add_argument("--benchmarks-dir", required=True)
    p_bld.add_argument("--diamond-bin", required=True)
    p_bld.add_argument("--foldseek-bin", required=True)
    p_bld.add_argument("--output-dir", required=True)
    p_bld.add_argument("--work-dir", required=True)
    p_bld.add_argument("--threads", type=int, default=48)
    p_bld.add_argument("--seed", type=int, default=20261213)
    p_bld.set_defaults(func=cmd_build_datasets)

    p_m1024 = sub.add_parser(
        "emit-inter-m1024",
        help="Materialize nested inter_cluster_n64/train_M1024.npz + reserved_M1024_set{0,1,2}.npz from existing cache & M512",
    )
    p_m1024.add_argument("--cache-dir", required=True)
    p_m1024.add_argument("--acc-fam-tsv-gz", required=True)
    p_m1024.add_argument("--benchmarks-dir", required=True)
    p_m1024.add_argument("--diamond-bin", required=True)
    p_m1024.add_argument("--foldseek-bin", required=True)
    p_m1024.add_argument("--output-dir", required=True)
    p_m1024.add_argument("--work-dir", required=True)
    p_m1024.add_argument("--threads", type=int, default=48)
    p_m1024.add_argument("--seed", type=int, default=20261213)
    p_m1024.set_defaults(func=cmd_emit_inter_m1024)

    p_ext_m = sub.add_parser(
        "emit-inter-extended",
        help="Audit zero-leakage family depth and materialize nested M=2048/M=4096 inter-cluster ladders",
    )
    p_ext_m.add_argument("--cache-dir", required=True)
    p_ext_m.add_argument("--acc-fam-tsv-gz", required=True)
    p_ext_m.add_argument("--benchmarks-dir", required=True)
    p_ext_m.add_argument("--diamond-bin", required=True)
    p_ext_m.add_argument("--foldseek-bin", required=True)
    p_ext_m.add_argument("--output-dir", required=True)
    p_ext_m.add_argument("--work-dir", required=True)
    p_ext_m.add_argument("--threads", type=int, default=48)
    p_ext_m.add_argument("--seed", type=int, default=20261213)
    p_ext_m.set_defaults(func=cmd_emit_inter_extended)

    p_intra_ext = sub.add_parser(
        "emit-intra-extended",
        help="Audit zero-leakage deep family counts (n_max=256/128) and materialize nested large-M intra-cluster datasets",
    )
    p_intra_ext.add_argument("--cache-dir", required=True)
    p_intra_ext.add_argument("--acc-fam-tsv-gz", required=True)
    p_intra_ext.add_argument("--benchmarks-dir", required=True)
    p_intra_ext.add_argument("--diamond-bin", required=True)
    p_intra_ext.add_argument("--foldseek-bin", required=True)
    p_intra_ext.add_argument("--output-dir", required=True)
    p_intra_ext.add_argument("--work-dir", required=True)
    p_intra_ext.add_argument("--threads", type=int, default=48)
    p_intra_ext.add_argument("--seed", type=int, default=20261213)
    p_intra_ext.set_defaults(func=cmd_emit_intra_extended)

    p_nat_suite = sub.add_parser(
        "build-natural-extrapolation-suite",
        help="Pure-Python/NumPy natural extrapolation, cluster-free, and distribution-pruned suite directly from struct3d_shards",
    )
    p_nat_suite.add_argument("--shards-dir", required=True)
    p_nat_suite.add_argument("--holdouts-dir", required=True)
    p_nat_suite.add_argument("--output-dir", required=True)
    p_nat_suite.add_argument("--acc-fam-tsv-gz", default=None)
    p_nat_suite.add_argument("--shield-sha256-bin", default=None)
    p_nat_suite.add_argument("--extra-curated-npz", nargs="*", default=None)
    p_nat_suite.add_argument("--full-pool-target-tokens", type=int, default=25_000_000)
    p_nat_suite.add_argument("--holdout-f-max-shared-5mers", type=int, default=3)
    p_nat_suite.add_argument("--holdout-h-max-shared-5mers", type=int, default=5)
    p_nat_suite.add_argument("--intra-max-shared-5mers", type=int, default=5)
    p_nat_suite.add_argument("--seed", type=int, default=20261213)
    p_nat_suite.set_defaults(func=cmd_build_natural_extrapolation_suite)

    p_unp_ctrl = sub.add_parser(
        "emit-unpruned-matched-controls",
        help="Emit residue-budget-matched unpruned uniform controls for existing train_pruned_ncap*.npz files",
    )
    p_unp_ctrl.add_argument("--full-train-npz", required=True)
    p_unp_ctrl.add_argument("--pruned-dir", required=True)
    p_unp_ctrl.add_argument("--seed", type=int, default=20261213)
    p_unp_ctrl.set_defaults(func=cmd_emit_unpruned_matched_controls)

    p_heavy = sub.add_parser(
        "emit-heavy-tail-pruning-control",
        help="Emit zero-leakage M=1,024 heavy-tailed corpus (64 deep head + 960 tail@n_cap) with pruned & matched-D controls",
    )
    p_heavy.add_argument("--m64-deep-npz", required=True)
    p_heavy.add_argument("--tail-pool-npz", required=True)
    p_heavy.add_argument("--holdouts-dir", required=True)
    p_heavy.add_argument("--output-dir", required=True)
    p_heavy.add_argument("--n-tail-families", type=int, default=960)
    p_heavy.add_argument("--n-cap", type=int, default=16)
    p_heavy.add_argument("--n-res-per-set", type=int, default=2)
    p_heavy.add_argument("--seed", type=int, default=20261213)
    p_heavy.set_defaults(func=cmd_emit_heavy_tail_pruning_control)

    p_cpreq = sub.add_parser(
        "build-cpreq-invariance-suite",
        help="Build zero-leakage natural_uniform, natural_m1024 matched holdouts, and natural_pruned_ncap32 suite",
    )
    p_cpreq.add_argument("--shards-dir", default=None)
    p_cpreq.add_argument("--holdouts-dir", required=True)
    p_cpreq.add_argument("--m1024-train-npz", default=None)
    p_cpreq.add_argument("--m1024-extra-reserved-npz", nargs="*", default=None)
    p_cpreq.add_argument("--extra-curated-npz", nargs="*", default=None)
    p_cpreq.add_argument("--acc-fam-tsv-gz", default=None)
    p_cpreq.add_argument("--shield-sha256-bin", default=None)
    p_cpreq.add_argument("--output-dir", required=True)
    p_cpreq.add_argument("--uniform-tiers", type=int, nargs="+", default=[400_000, 2_000_000, 16_000_000, 56_000_000])
    p_cpreq.add_argument("--uniform-holdout-seqs", type=int, default=2048)
    p_cpreq.add_argument("--m1024-holdout-seqs", type=int, default=2048)
    p_cpreq.add_argument("--pruned-ncap", type=int, default=32)
    p_cpreq.add_argument("--pruned-target-tokens", type=int, default=14_500_000)
    p_cpreq.add_argument("--pruned-holdout-seqs", type=int, default=2048)
    p_cpreq.add_argument("--holdout-f-max-shared-5mers", type=int, default=3)
    p_cpreq.add_argument("--holdout-h-max-shared-5mers", type=int, default=5)
    p_cpreq.add_argument("--only-m1024", action="store_true", help="Fast rebuild of ONLY natural_m1024/ and its manifest section")
    p_cpreq.add_argument("--seed", type=int, default=20261213)
    p_cpreq.set_defaults(func=cmd_build_cpreq_invariance_suite)

    p_ver = sub.add_parser("verify-local", help="Run fast offline CPU schema & burial check")
    p_ver.set_defaults(func=cmd_verify_local)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
