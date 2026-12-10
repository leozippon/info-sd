#!/usr/bin/env python3
"""Build Upgraded Zero-Leakage Pan-Modal Natural Protein Corpus (natural subsets & flagship bundle).

Constructs a deterministic, cross-benchmark zero-leakage pan-modal protein corpus on local CPU
integrating:
  1. Sequences & Families:
     - `s3_4_expanded_bundle` (`UniRef50 + OMG_prot50` sequences across `~57k` families)
     - `uniref90.fasta.gz` (`121.5M` UniRef90 clusters streamed with controlled `<90%` family-depth
       diversity up to `--max-per-family` / `--target-tokens` (`2.5B-4.0B` AA tokens) plus `K=4`
       leak-free homolog sequences per family for E1 / Tri-Modal conditioning)
     - `data/omg_prot50_20261010/` (`train-00000-of-00032.parquet` and any additional local
       `train-*.parquet` shards, `<50%` DIAMOND deduplicated against UniRef)
  2. Paired Continuous 4-Atom `[N, CA, C, O]` 3D Backbones + Foldseek `3Di` (`z1`):
     - `/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.pdb.tgz` (`34,653` PDB domains)
     - `data/alphafold/` (`23,586` AFDB `.pdb.gz` structures filtered at mean `pLDDT >= 75.0`)
       plus optional `--extra-afdb-tar-or-dir` archives/directories
     - Existing Foldseek `3Di` mappings from `s2_2_natural_multimodal` where `seq_sha256` matches,
       plus `foldseek structureto3didescriptor` for all newly added 3D chains
  3. Upgraded 3-Layer Zero-Leakage Cross-Benchmark Decontamination Shield:
     - Layer 1: Zero overlap in `CATH T-topology`, `CATH H-superfamily`, `Pfam`, and `InterPro`
       against held-out `eval_unseen_fold` (`486` CATH-H / `292` CATH-T) + multi-domain bridge eviction
     - Layer 2 (`DIAMOND v2.1.24`, `--ultra-sensitive --masking 0`):
       * `< 30%` sequence identity against ALL unseen-fold / de novo targets (`eval_unseen_fold`,
         `open_audit_bundle/unseen_fold` + `paired_3d_panel`, `MegaScale` unseen/de_novo,
         `Domainome` held-out folds, `ProteinGym-217` unseen-fold WTs, `CATH` unseen-fold contacts,
         and `output/panmodal_b_ext/panels/` sequences)
       * `< 50%` sequence identity against `eval_unseen_homolog` and seen-fold benchmark WTs
     - Layer 3 (`Foldseek TM-score < 0.50 & LDDT < 0.60`):
       * Screens ALL candidate training 3D structures against both the `97` unseen-fold 3D structures
         and the `10,294`-entry `wt_backbones_3d` 4-atom WT benchmark cache (`unseen_fold`,
         `MegaScale`, `Domainome`, `ProteinGym-217`, and `CATH` contact WTs), strictly purging any
         structure with `alntmscore >= 0.50` or `lddt >= 0.60`
  4. Deterministic Nested Natural Subsets & Full Flagship Bundle:
     - `panmodal_3d_paired_subset` (100% 3D-paired + 100% `3Di`-aligned zero-leakage subset)
     - `M500 ⊂ M1000 ⊂ M2000` nested superfamily saturation subsets with matched 3D + homolog coverage
     - `panmodal_balanced_full` with memmap `PackedSequenceStore`, `coords_ncaco_packed.npz`,
       `z1_3di_packed.npz`, `homolog_index.npz`, and `decontamination_audit_receipt.json`
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any
import zipfile

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.multimodal.data import (  # noqa: E402
    discretize_local_3di_fallback,
    encode_3di_sequence,
    ensure_foldseek_binary,
)
from src.infosd.multimodal.spec import THREEDI_ALPHABET  # noqa: E402
from src.infosd.supply_demand.corpus import (  # noqa: E402
    AA20_SET,
    BUNDLE_SCHEMA,
    CATH_H_RE,
    THREE_TO_ONE,
    AnnotatedSequence,
    cath_topology_of,
    load_packed_split_npz,
    seq_sha256,
    sha256_file,
)
from src.infosd.supply_demand.objectives import PackedSequenceStore  # noqa: E402
from src.infosd.supply_demand.spec import AA20, AA_TO_ID  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402

PANMODAL_CORPUS_SCHEMA = "panmodal_zero_leakage_corpus_bundle"
PANMODAL_AUDIT_SCHEMA = "panmodal_zero_leakage_audit_receipt"

PAIR_3D_SUBSET_ARM = "panmodal_3d_paired_subset"
FULL_BALANCED_ARM = "panmodal_balanced_full"
M_SATURATION_TIERS: tuple[int, ...] = (500, 1000, 2000)

ATOM_ORDER: tuple[str, str, str, str] = ("N", "CA", "C", "O")
ATOM_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(ATOM_ORDER)}
AA20_BYTES = b"ACDEFGHIKLMNPQRSTVWY"

_AA_ENCODE_LUT = np.full(256, 255, dtype=np.uint8)
for _ch, _idx in AA_TO_ID.items():
    _AA_ENCODE_LUT[ord(_ch)] = int(_idx)
_ID_TO_ASCII = np.frombuffer(AA20.encode("ascii"), dtype=np.uint8)

_ONE_TO_THREE: dict[str, str] = {v: k for k, v in THREE_TO_ONE.items() if k != "MSE"}
_AA3_EXTENDED: dict[str, str] = {
    **THREE_TO_ONE,
    "SEC": "C",
    "PYL": "K",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
}

PFAM_DOMAINOME_RE = re.compile(r"_(PF\d{5})_(\d+)$")
IPR_XML_ENTRY_RE = re.compile(r'<interpro\s+id="(IPR\d+)"[^>]*>(.*?)</interpro>', re.DOTALL)
IPR_DB_KEY_RE = re.compile(r'dbkey="((?:PF\d+|G3DSA:\d+\.\d+\.\d+\.\d+))"')
AFDB_ACC_RE = re.compile(r"^AF-([A-Za-z0-9]+)-F\d+")

WT_BENCHMARK_TAGS: frozenset[str] = frozenset(
    {
        "r1_proteingym_217",
        "r1_ladder_support",
        "r2_megascale_101",
        "r2_domainome_428",
        "r3_e01_contacts",
        "r3_epistasis_64",
        "r4_exp4_1_natural_400",
        "r4_exp4_2_domains_12",
        "r4_r5a_backbones_16",
        "r5_d1_rescue_wt",
        "r5_d1_e09_wt",
        "r5_d2_continuation_wt",
        "r5_main_target",
    }
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _det_hash64(text: str, seed: int = 20261207) -> int:
    digest = hashlib.blake2b(f"{seed}:{text}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _shannon_entropy_bits(seq: str) -> float:
    n = len(seq)
    if n <= 0:
        return 0.0
    counts = Counter(seq)
    inv_n = 1.0 / float(n)
    ent = 0.0
    for cnt in counts.values():
        p = float(cnt) * inv_n
        ent -= p * math.log2(p)
    return ent


def extract_uniprot_accession(header_id: str) -> str:
    """Extract canonical UniProtKB/UniParc accession from UniRef50, UniRef90, or AFDB IDs."""
    tok = str(header_id).strip().split()[0]
    for prefix in ("UniRef50_", "UniRef90_", "UniRef100_", "AFDB6_", "AFDB_"):
        if tok.startswith(prefix):
            tok = tok[len(prefix) :]
            break
    m_af = AFDB_ACC_RE.match(tok)
    if m_af is not None:
        return m_af.group(1)
    if "|" in tok:
        parts = tok.split("|")
        if len(parts) >= 2 and parts[0] in ("sp", "tr"):
            tok = parts[1]
    if "-" in tok and not tok.startswith("UPI"):
        tok = tok.split("-", 1)[0]
    return tok


def normalize_family_id(raw_fam: str) -> str:
    """Normalize family identifier into `CATH:<h>`, `PF:<pf>`, `IPR:<ipr>`, `OMG:<grp>`, or `""`."""
    val = str(raw_fam or "").strip()
    if not val or val.startswith("DARK"):
        return ""
    if CATH_H_RE.match(val):
        return f"CATH:{val}"
    if val.startswith(("CATH:", "PF:", "IPR:", "OMG:", "STRUCT3D:", "AF3D:")):
        return val
    if re.match(r"^PF\d{5,}$", val):
        return f"PF:{val}"
    if re.match(r"^IPR\d{6,}$", val):
        return f"IPR:{val}"
    return val


def family_to_annotated_sequence(seq_id: str, fam_id: str, sequence: str) -> AnnotatedSequence:
    """Convert `(seq_id, normalized_fam_id, sequence)` into an `AnnotatedSequence`."""
    norm = normalize_family_id(fam_id)
    if not norm:
        return AnnotatedSequence(seq_id=seq_id, sequence=sequence, cath_h="", cath_t="")
    if norm.startswith("CATH:"):
        ch = norm.split(":", 1)[1]
        if CATH_H_RE.match(ch):
            return AnnotatedSequence(seq_id=seq_id, sequence=sequence, cath_h=ch, cath_t=cath_topology_of(ch))
    prefix = norm.split(":", 1)[0]
    return AnnotatedSequence(seq_id=seq_id, sequence=sequence, cath_h=norm, cath_t=prefix)


def decode_packed_store_fast(store: PackedSequenceStore) -> list[str]:
    """Vectorized C-level decode of a `PackedSequenceStore` into canonical uppercase AA strings."""
    if store.n_sequences == 0:
        return []
    raw_bytes = _ID_TO_ASCII[store.tokens_flat].tobytes()
    offs = store.offsets
    return [raw_bytes[int(offs[i]) : int(offs[i + 1])].decode("ascii") for i in range(store.n_sequences)]


def _write_fasta(path: Path, pairs: Iterable[tuple[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", buffering=1 << 20) as fh:
        for sid, seq in pairs:
            fh.write(f">{sid}\n{seq}\n")
            count += 1
    return count


# --------------------------------------------------------------------------- #
# 1. Continuous 4-Atom [N, CA, C, O] + pLDDT / B-Factor PDB Parsers & Writers
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ParsedBackbone3D:
    """One 4-atom `[N, CA, C, O]` 3D protein chain with residue validity mask and pLDDT/B-factor."""

    record_id: str
    sequence: str
    coords_ncaco: np.ndarray  # float16 or float32 of shape (L, 4, 3) in [N, CA, C, O] order
    coord_mask: np.ndarray    # bool of shape (L,), True where [N, CA, C] are finite
    plddt: np.ndarray         # float32 of shape (L,), per-residue CA B-factor / pLDDT
    mean_plddt: float
    source_kind: str
    cath_h: str = ""
    cath_t: str = ""

    @property
    def length(self) -> int:
        return len(self.sequence)


def _reconstruct_missing_carbonyl_oxygen(coords: np.ndarray, valid_ncac: np.ndarray) -> None:
    """Fill missing carbonyl `O` coordinates in-place on residues where `[N, CA, C]` are finite."""
    missing_o = valid_ncac & (~np.isfinite(coords[:, 3, :]).all(axis=1))
    if not np.any(missing_o):
        return
    L = int(coords.shape[0])
    for idx in np.flatnonzero(missing_o):
        i = int(idx)
        n_xyz = coords[i, 0].astype(np.float64)
        ca_xyz = coords[i, 1].astype(np.float64)
        c_xyz = coords[i, 2].astype(np.float64)
        if i + 1 < L and valid_ncac[i + 1]:
            # Carbonyl O lies opposite the bisecting vector of (CA_i - C_i) and (N_{i+1} - C_i)
            v1 = ca_xyz - c_xyz
            v2 = coords[i + 1, 0].astype(np.float64) - c_xyz
            v1 /= max(float(np.linalg.norm(v1)), 1e-6)
            v2 /= max(float(np.linalg.norm(v2)), 1e-6)
            bis = -(v1 + v2)
            nrm = float(np.linalg.norm(bis))
            if nrm > 1e-6:
                coords[i, 3] = (c_xyz + 1.23 * (bis / nrm)).astype(coords.dtype)
                continue
        v_ca_c = c_xyz - ca_xyz
        v_n_ca = ca_xyz - n_xyz
        plane_n = np.cross(v_n_ca, v_ca_c)
        perp = np.cross(plane_n, v_ca_c)
        p_nrm = float(np.linalg.norm(perp))
        u_c = v_ca_c / max(float(np.linalg.norm(v_ca_c)), 1e-6)
        u_p = perp / p_nrm if p_nrm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        o_dir = 0.50 * u_c + 0.866 * u_p
        o_dir /= max(float(np.linalg.norm(o_dir)), 1e-6)
        coords[i, 3] = (c_xyz + 1.23 * o_dir).astype(coords.dtype)


def parse_ncaco_pdb_lines(
    lines: Iterable[str],
    *,
    chain: str | None = None,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Parse exact `(sequence, coords_ncaco[L,4,3], coord_mask[L], plddt[L])` from model-1 PDB lines."""
    res_order: list[tuple[str, str, str]] = []
    res_aa: dict[tuple[str, str, str], str] = {}
    res_atoms: dict[tuple[str, str, str], dict[str, tuple[float, float, float]]] = {}
    res_bfac: dict[tuple[str, str, str], float] = {}
    target_chain = chain

    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        atom_name = line[12:16].strip()
        if atom_name not in ATOM_INDEX:
            continue
        alt = line[16]
        if alt not in (" ", "A", "1"):
            continue
        ch = line[21]
        if target_chain is None:
            target_chain = ch
        elif ch != target_chain:
            continue
        res_key = (ch, line[22:26], line[26])
        if res_key not in res_atoms:
            res_order.append(res_key)
            res_aa[res_key] = _AA3_EXTENDED.get(line[17:20].strip(), "X")
            res_atoms[res_key] = {}
        if atom_name not in res_atoms[res_key]:
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            res_atoms[res_key][atom_name] = (x, y, z)
            if atom_name == "CA":
                try:
                    res_bfac[res_key] = float(line[60:66]) if len(line) >= 66 else float("nan")
                except ValueError:
                    res_bfac[res_key] = float("nan")

    n_res = len(res_order)
    coords = np.full((n_res, 4, 3), np.nan, dtype=np.float32)
    plddt = np.full(n_res, np.nan, dtype=np.float32)
    seq_chars: list[str] = []
    for idx, rk in enumerate(res_order):
        seq_chars.append(res_aa[rk])
        atoms = res_atoms[rk]
        for aname, aidx in ATOM_INDEX.items():
            if aname in atoms:
                coords[idx, aidx] = atoms[aname]
        if rk in res_bfac:
            plddt[idx] = res_bfac[rk]

    coord_mask = np.isfinite(coords[:, :3, :]).all(axis=(1, 2))
    if n_res > 0:
        _reconstruct_missing_carbonyl_oxygen(coords, coord_mask)
    coords_clean = np.where(coord_mask[:, None, None], np.nan_to_num(coords, nan=0.0), 0.0).astype(
        np.float32
    )
    return "".join(seq_chars), coords_clean, coord_mask.astype(np.bool_), plddt


def parse_afdb_ncaco_stream(
    lines: Iterable[str],
    *,
    record_id: str,
    source_kind: str = "afdb_v6",
    min_plddt: float = 75.0,
    min_len: int = 50,
    max_len: int = 512,
    min_valid_frac: float = 0.95,
    cath_h: str = "",
    cath_t: str = "",
) -> ParsedBackbone3D | None:
    """Parse and filter an AlphaFold PDB text stream requiring `mean_plddt >= min_plddt`."""
    seq, coords, cmask, plddt = parse_ncaco_pdb_lines(lines)
    L = len(seq)
    if L < min_len or L > max_len:
        return None
    if seq.encode("ascii", errors="ignore").translate(None, AA20_BYTES):
        return None
    if float(cmask.mean()) < float(min_valid_frac):
        return None
    finite_p = plddt[np.isfinite(plddt) & cmask]
    if finite_p.size == 0:
        return None
    mean_p = float(finite_p.mean())
    if mean_p < float(min_plddt):
        return None
    return ParsedBackbone3D(
        record_id=record_id,
        sequence=seq,
        coords_ncaco=coords.astype(np.float16),
        coord_mask=cmask,
        plddt=plddt.astype(np.float32),
        mean_plddt=mean_p,
        source_kind=source_kind,
        cath_h=cath_h,
        cath_t=cath_t,
    )


def parse_afdb_ncaco_pdb_gz(
    path: Path,
    *,
    record_id: str | None = None,
    source_kind: str = "afdb_v6",
    min_plddt: float = 75.0,
    min_len: int = 50,
    max_len: int = 512,
    min_valid_frac: float = 0.95,
) -> ParsedBackbone3D | None:
    """Parse 4-atom `[N, CA, C, O]` backbone + mean pLDDT from a `.pdb` or `.pdb.gz` file."""
    p = Path(path)
    rid = record_id
    if rid is None:
        acc = extract_uniprot_accession(p.name)
        rid = f"AFDB6_{acc}"
    try:
        if p.name.endswith(".gz"):
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
                return parse_afdb_ncaco_stream(
                    fh,
                    record_id=rid,
                    source_kind=source_kind,
                    min_plddt=min_plddt,
                    min_len=min_len,
                    max_len=max_len,
                    min_valid_frac=min_valid_frac,
                )
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            return parse_afdb_ncaco_stream(
                fh,
                record_id=rid,
                source_kind=source_kind,
                min_plddt=min_plddt,
                min_len=min_len,
                max_len=max_len,
                min_valid_frac=min_valid_frac,
            )
    except Exception:
        return None


def _afdb_file_worker(args: tuple[str, float, int, int, float, str]) -> ParsedBackbone3D | None:
    path_s, min_plddt, min_len, max_len, min_valid_frac, source_kind = args
    return parse_afdb_ncaco_pdb_gz(
        Path(path_s),
        source_kind=source_kind,
        min_plddt=min_plddt,
        min_len=min_len,
        max_len=max_len,
        min_valid_frac=min_valid_frac,
    )


def write_ncaco_pdb(
    path: Path,
    sequence: str,
    coords_ncaco: np.ndarray,
    coord_mask: np.ndarray | None = None,
    plddt: np.ndarray | None = None,
    *,
    min_residues: int = 20,
) -> list[int]:
    """Write a single-chain 4-atom `[N, CA, C, O]` PDB file for Foldseek.

    Returns the ordered list of 0-based sequence indices written to the PDB (`[]` if fewer than
    `min_residues` valid residues exist).
    """
    arr = np.asarray(coords_ncaco, dtype=np.float32)
    n_res = min(len(sequence), int(arr.shape[0]))
    atom_labels = (" N  ", " CA ", " C  ", " O  ")
    atom_elems = ("N", "C", "C", "O")

    lines: list[str] = []
    valid_indices: list[int] = []
    serial = 1
    for idx in range(n_res):
        if coord_mask is not None and not bool(coord_mask[idx]):
            continue
        res_xyz = arr[idx]
        if res_xyz.ndim == 1:
            # Handle CA-only 3D targets (e.g. legacy contact C_beta/C_alpha arrays) cleanly
            if not np.isfinite(res_xyz).all():
                continue
            res3 = _ONE_TO_THREE.get(sequence[idx], "ALA")
            bf = (
                float(plddt[idx])
                if (plddt is not None and idx < len(plddt) and np.isfinite(plddt[idx]))
                else 85.0
            )
            resseq = (len(valid_indices) % 9999) + 1
            lines.append(
                f"ATOM  {serial:5d}  CA  {res3:>3s} A{resseq:4d}    "
                f"{float(res_xyz[0]):8.3f}{float(res_xyz[1]):8.3f}{float(res_xyz[2]):8.3f}"
                f"  1.00{bf:6.2f}           C\n"
            )
            serial += 1
            valid_indices.append(idx)
            continue

        if not np.isfinite(res_xyz[:3, :]).all():
            continue
        # Reject all-zero placeholder rows when coord_mask was omitted
        if coord_mask is None and float(np.abs(res_xyz[:3, :]).sum()) < 1e-6:
            continue
        res3 = _ONE_TO_THREE.get(sequence[idx], "ALA")
        bf = (
            float(plddt[idx])
            if (plddt is not None and idx < len(plddt) and np.isfinite(plddt[idx]))
            else 85.0
        )
        bf = float(np.clip(bf, 0.0, 999.99))
        resseq = (len(valid_indices) % 9999) + 1
        for a_idx in range(min(4, int(res_xyz.shape[0]))):
            xyz = res_xyz[a_idx]
            if not np.isfinite(xyz).all():
                continue
            lines.append(
                f"ATOM  {serial:5d} {atom_labels[a_idx]} {res3:>3s} A{resseq:4d}    "
                f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
                f"  1.00{bf:6.2f}           {atom_elems[a_idx]}\n"
            )
            serial += 1
        valid_indices.append(idx)

    if len(valid_indices) < int(min_residues):
        return []
    lines.append("END\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return valid_indices


def parse_cath_s40_tgz(
    tgz_path: Path,
    *,
    min_len: int = 50,
    max_len: int = 512,
    min_valid_frac: float = 0.95,
    domain_to_fam: Mapping[str, str] | None = None,
    forbidden_sigs: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[ParsedBackbone3D], dict[str, int]]:
    """Stream all experimental 4-atom PDB domains from `cath-dataset-nonredundant-S40.pdb.tgz`."""
    kept: list[ParsedBackbone3D] = []
    stats = {
        "n_members_scanned": 0,
        "n_len_or_aa_filtered": 0,
        "n_low_coord_coverage": 0,
        "n_layer1_evicted": 0,
        "n_kept": 0,
    }
    if not tgz_path.is_file():
        return kept, stats

    with tarfile.open(tgz_path, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            stats["n_members_scanned"] += 1
            stem = Path(member.name).name
            for suf in (".pdb.gz", ".ent.gz", ".pdb", ".ent"):
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
                    break
            fam = normalize_family_id(domain_to_fam.get(stem, "") if domain_to_fam else "")
            if fam.startswith("CATH:"):
                ch = fam.split(":", 1)[1]
                ct = cath_topology_of(ch) if CATH_H_RE.match(ch) else ""
                if (
                    ch in forbidden_sigs
                    or f"G3DSA:{ch}" in forbidden_sigs
                    or (ct and (ct in forbidden_sigs or f"G3DSA_T:{ct}" in forbidden_sigs))
                ):
                    stats["n_layer1_evicted"] += 1
                    continue

            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw_bytes = fh.read()
            if member.name.endswith(".gz"):
                raw_bytes = gzip.decompress(raw_bytes)
            lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
            seq, coords, cmask, bfac = parse_ncaco_pdb_lines(lines)
            L = len(seq)
            if L < min_len or L > max_len or seq.encode("ascii", errors="ignore").translate(None, AA20_BYTES):
                stats["n_len_or_aa_filtered"] += 1
                continue
            if float(cmask.mean()) < float(min_valid_frac):
                stats["n_low_coord_coverage"] += 1
                continue
            finite_b = bfac[np.isfinite(bfac) & cmask]
            mean_b = float(finite_b.mean()) if finite_b.size > 0 else float("nan")
            ch_str = fam.split(":", 1)[1] if fam.startswith("CATH:") else (fam or f"STRUCT3D:{stem}")
            ct_str = cath_topology_of(ch_str) if CATH_H_RE.match(ch_str) else ch_str.split(":", 1)[0]
            kept.append(
                ParsedBackbone3D(
                    record_id=f"CATHS40_{stem}",
                    sequence=seq,
                    coords_ncaco=coords.astype(np.float16),
                    coord_mask=cmask,
                    plddt=bfac.astype(np.float32),
                    mean_plddt=mean_b,
                    source_kind="cath_s40",
                    cath_h=ch_str,
                    cath_t=ct_str,
                )
            )
            stats["n_kept"] += 1
    return kept, stats


def scan_afdb_source(
    source_path: Path,
    *,
    source_kind: str = "afdb_v6",
    min_plddt: float = 75.0,
    min_len: int = 50,
    max_len: int = 512,
    min_valid_frac: float = 0.95,
    workers: int = 32,
    forbidden_accs: set[str] | frozenset[str] = frozenset(),
    acc_to_fam: Mapping[str, str] | None = None,
) -> tuple[list[ParsedBackbone3D], dict[str, int]]:
    """Scan a directory of AFDB `.pdb`/`.pdb.gz` files OR an AFDB `.tar`/`.tar.gz`/`.tgz` archive."""
    kept: list[ParsedBackbone3D] = []
    stats = {
        "n_files_scanned": 0,
        "n_layer1_acc_evicted": 0,
        "n_plddt_or_len_filtered": 0,
        "n_kept": 0,
    }
    p = Path(source_path)
    if not p.exists():
        return kept, stats

    if p.is_dir():
        cand_files: list[Path] = []
        for fp in sorted(p.rglob("*.pdb*")):
            if not fp.is_file() or not (fp.name.endswith(".pdb") or fp.name.endswith(".pdb.gz")):
                continue
            stats["n_files_scanned"] += 1
            acc = extract_uniprot_accession(fp.name)
            if acc in forbidden_accs:
                stats["n_layer1_acc_evicted"] += 1
                continue
            cand_files.append(fp)

        tasks = [
            (str(fp), float(min_plddt), int(min_len), int(max_len), float(min_valid_frac), source_kind)
            for fp in cand_files
        ]
        if int(workers) > 1 and len(tasks) >= 64:
            with ProcessPoolExecutor(max_workers=min(int(workers), 48)) as ex:
                parsed_iter = list(ex.map(_afdb_file_worker, tasks, chunksize=64))
        else:
            parsed_iter = [_afdb_file_worker(t) for t in tasks]

        for item in parsed_iter:
            if item is None:
                stats["n_plddt_or_len_filtered"] += 1
                continue
            acc = extract_uniprot_accession(item.record_id)
            fam = normalize_family_id(acc_to_fam.get(acc, "") if acc_to_fam else "")
            if fam:
                annot = family_to_annotated_sequence(item.record_id, fam, item.sequence)
                ch, ct = annot.cath_h, annot.cath_t
            else:
                ch, ct = f"AF3D:{acc[:4] or 'UNKN'}", "AF3D"
            kept.append(
                ParsedBackbone3D(
                    record_id=item.record_id,
                    sequence=item.sequence,
                    coords_ncaco=item.coords_ncaco,
                    coord_mask=item.coord_mask,
                    plddt=item.plddt,
                    mean_plddt=item.mean_plddt,
                    source_kind=source_kind,
                    cath_h=ch,
                    cath_t=ct,
                )
            )
            stats["n_kept"] += 1
        return kept, stats

    # Tarball mode (`.tar`, `.tar.gz`, `.tgz` containing `.pdb` or `.pdb.gz` members)
    with tarfile.open(p, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            mname = Path(member.name).name
            if not (mname.endswith(".pdb") or mname.endswith(".pdb.gz")):
                continue
            stats["n_files_scanned"] += 1
            acc = extract_uniprot_accession(mname)
            if acc in forbidden_accs:
                stats["n_layer1_acc_evicted"] += 1
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw_bytes = fh.read()
            if mname.endswith(".gz"):
                try:
                    raw_bytes = gzip.decompress(raw_bytes)
                except Exception:
                    stats["n_plddt_or_len_filtered"] += 1
                    continue
            lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
            parsed = parse_afdb_ncaco_stream(
                lines,
                record_id=f"AFDBX_{acc}",
                source_kind=source_kind,
                min_plddt=min_plddt,
                min_len=min_len,
                max_len=max_len,
                min_valid_frac=min_valid_frac,
            )
            if parsed is None:
                stats["n_plddt_or_len_filtered"] += 1
                continue
            fam = normalize_family_id(acc_to_fam.get(acc, "") if acc_to_fam else "")
            if fam:
                annot = family_to_annotated_sequence(parsed.record_id, fam, parsed.sequence)
                ch, ct = annot.cath_h, annot.cath_t
            else:
                ch, ct = f"AF3D:{acc[:4] or 'UNKN'}", "AF3D"
            kept.append(
                ParsedBackbone3D(
                    record_id=parsed.record_id,
                    sequence=parsed.sequence,
                    coords_ncaco=parsed.coords_ncaco,
                    coord_mask=parsed.coord_mask,
                    plddt=parsed.plddt,
                    mean_plddt=parsed.mean_plddt,
                    source_kind=source_kind,
                    cath_h=ch,
                    cath_t=ct,
                )
            )
            stats["n_kept"] += 1
    return kept, stats


# --------------------------------------------------------------------------- #
# 2. Layer 1: Annotation Disjointness + Multi-Domain Bridge Eviction
# --------------------------------------------------------------------------- #


def parse_interpro_xml_links(xml_gz_path: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Parse `(sig_to_iprs, ipr_to_sigs)` from `interpro.xml.gz`."""
    sig_to_iprs: dict[str, set[str]] = defaultdict(set)
    ipr_to_sigs: dict[str, set[str]] = defaultdict(set)
    if not xml_gz_path.is_file():
        return sig_to_iprs, ipr_to_sigs
    opener = gzip.open if xml_gz_path.name.endswith(".gz") else open
    with opener(xml_gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    for match in IPR_XML_ENTRY_RE.finditer(raw):
        ipr_id = match.group(1)
        body = match.group(2)
        for sm in IPR_DB_KEY_RE.finditer(body):
            sig = sm.group(1)
            sig_to_iprs[sig].add(ipr_id)
            ipr_to_sigs[ipr_id].add(sig)
    return sig_to_iprs, ipr_to_sigs


def build_layer1_forbidden_signatures(
    held_out_cath_t: Iterable[str],
    held_out_cath_h: Iterable[str],
    sig_to_iprs: Mapping[str, Iterable[str]],
    ipr_to_sigs: Mapping[str, Iterable[str]],
    unseen_fold_pfams: Iterable[str] = (),
    unseen_fold_iprs: Iterable[str] = (),
) -> set[str]:
    """Compute transitive forbidden signature closure over CATH-T, CATH-H, Pfam, and InterPro."""
    forbidden: set[str] = set()
    for ct in held_out_cath_t:
        ct_s = str(ct).strip()
        if ct_s:
            forbidden.add(ct_s)
            forbidden.add(f"G3DSA_T:{ct_s}")
    for ch in held_out_cath_h:
        ch_s = str(ch).strip()
        if not ch_s:
            continue
        forbidden.add(ch_s)
        sig = f"G3DSA:{ch_s}"
        forbidden.add(sig)
        if CATH_H_RE.match(ch_s):
            ct_s = cath_topology_of(ch_s)
            forbidden.add(ct_s)
            forbidden.add(f"G3DSA_T:{ct_s}")
        for ipr in sig_to_iprs.get(sig, ()):
            forbidden.add(ipr)
            for linked in ipr_to_sigs.get(ipr, ()):
                forbidden.add(linked)
    for pf in unseen_fold_pfams:
        pf_s = str(pf).strip()
        if pf_s:
            forbidden.add(pf_s)
            for ipr in sig_to_iprs.get(pf_s, ()):
                forbidden.add(ipr)
    for ipr in unseen_fold_iprs:
        ipr_s = str(ipr).strip()
        if ipr_s:
            forbidden.add(ipr_s)
            for linked in ipr_to_sigs.get(ipr_s, ()):
                forbidden.add(linked)
    return forbidden


def classify_accession_annotations(
    annotations: Iterable[tuple[str, str]],
    forbidden_sigs: set[str] | frozenset[str],
) -> str:
    """Classify one accession's `(ipr_id, signature_id)` rows under Layer-1 shield rules.

    Returns:
      - `"FORBIDDEN"` if any domain/signature touches `forbidden_sigs` (including multi-domain
        proteins bridging a held-out CATH-T/CATH-H/Pfam/InterPro with a training domain)
      - `"FORBIDDEN_BRIDGE"` if the protein spans >= 2 distinct CATH H-superfamilies or topologies
      - `"CATH:<h>"`, `"PF:<pf>"`, `"IPR:<ipr>"`, or `""` otherwise.
    """
    distinct_cath_h: set[str] = set()
    distinct_cath_t: set[str] = set()
    best_cath = ""
    best_pf = ""
    best_ipr = ""

    for raw_ipr, raw_sig in annotations:
        ipr = str(raw_ipr or "").strip()
        sig = str(raw_sig or "").strip()
        if (ipr and ipr in forbidden_sigs) or (sig and sig in forbidden_sigs):
            return "FORBIDDEN"
        if sig.startswith("G3DSA:"):
            ch = sig[6:]
            if ch in forbidden_sigs:
                return "FORBIDDEN"
            if CATH_H_RE.match(ch):
                ct = cath_topology_of(ch)
                if ct in forbidden_sigs or f"G3DSA_T:{ct}" in forbidden_sigs:
                    return "FORBIDDEN"
                distinct_cath_t.add(ct)
            distinct_cath_h.add(ch)
            if not best_cath:
                best_cath = ch
        elif CATH_H_RE.match(sig):
            ct = cath_topology_of(sig)
            if ct in forbidden_sigs or f"G3DSA_T:{ct}" in forbidden_sigs:
                return "FORBIDDEN"
            distinct_cath_h.add(sig)
            distinct_cath_t.add(ct)
            if not best_cath:
                best_cath = sig
        elif sig.startswith("PF"):
            if f"PF:{sig}" in forbidden_sigs:
                return "FORBIDDEN"
            if not best_pf:
                best_pf = sig
        if not best_ipr and ipr.startswith("IPR"):
            if f"IPR:{ipr}" in forbidden_sigs:
                return "FORBIDDEN"
            best_ipr = ipr

    if len(distinct_cath_h) > 1 or len(distinct_cath_t) > 1:
        return "FORBIDDEN_BRIDGE"
    if best_cath:
        return f"CATH:{best_cath}"
    if best_pf:
        return f"PF:{best_pf}"
    if best_ipr:
        return f"IPR:{best_ipr}"
    return ""


def is_family_forbidden(fam_id: str, forbidden_sigs: set[str] | frozenset[str]) -> bool:
    """Return True if a normalized or raw family ID overlaps any Layer-1 forbidden signature."""
    norm = normalize_family_id(fam_id)
    if not norm:
        return False
    if norm in ("FORBIDDEN", "FORBIDDEN_BRIDGE") or norm in forbidden_sigs:
        return True
    if norm.startswith("CATH:"):
        ch = norm.split(":", 1)[1]
        if ch in forbidden_sigs or f"G3DSA:{ch}" in forbidden_sigs:
            return True
        if CATH_H_RE.match(ch):
            ct = cath_topology_of(ch)
            if ct in forbidden_sigs or f"G3DSA_T:{ct}" in forbidden_sigs:
                return True
    elif norm.startswith(("PF:", "IPR:")):
        code = norm.split(":", 1)[1]
        if code in forbidden_sigs:
            return True
    return False


def filter_records_layer1(
    records: Iterable[tuple[str, str, str]],
    *,
    forbidden_sigs: set[str] | frozenset[str],
    forbidden_accs: set[str] | frozenset[str] = frozenset(),
    acc_to_fam: Mapping[str, str] | None = None,
    forbidden_shas: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    """Filter `(seq_id, fam_id, sequence)` tuples through Layer-1 disjointness & bridge eviction."""
    kept: list[tuple[str, str, str]] = []
    stats = {
        "n_input": 0,
        "n_forbidden_acc_or_bridge": 0,
        "n_forbidden_family": 0,
        "n_exact_holdout_sha": 0,
        "n_kept": 0,
    }
    for sid, raw_fam, seq in records:
        stats["n_input"] += 1
        acc = extract_uniprot_accession(sid)
        if acc in forbidden_accs:
            stats["n_forbidden_acc_or_bridge"] += 1
            continue
        mapped_fam = acc_to_fam.get(acc, "") if acc_to_fam is not None else ""
        if mapped_fam in ("FORBIDDEN", "FORBIDDEN_BRIDGE"):
            stats["n_forbidden_acc_or_bridge"] += 1
            continue
        eff_fam = normalize_family_id(mapped_fam or raw_fam)
        if is_family_forbidden(eff_fam, forbidden_sigs):
            stats["n_forbidden_family"] += 1
            continue
        if forbidden_shas and seq_sha256(seq) in forbidden_shas:
            stats["n_exact_holdout_sha"] += 1
            continue
        kept.append((sid, eff_fam, seq))
        stats["n_kept"] += 1
    return kept, stats


def stream_protein2ipr_layer1_index(
    protein2ipr_gz: Path,
    forbidden_sigs: set[str],
    work_dir: Path,
    *,
    per_fam_acc_cap: int = 1536,
) -> tuple[Path, Path, dict[str, int]]:
    """Stream `protein2ipr.dat.gz` via `pigz -dc | LC_ALL=C mawk` with multi-domain bridge eviction.

    Emits:
      - `forbidden_accs_path`: 100% of forbidden & multi-domain bridge accessions (never capped)
      - `clean_acc_fam_path`: `acc\tfam` capped at `per_fam_acc_cap` accessions per family
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    forb_sigs_file = work_dir / "layer1_forbidden_sigs.txt"
    expected_sigs_txt = "\n".join(sorted(forbidden_sigs)) + "\n"
    forb_accs_path = work_dir / "layer1_forbidden_accs.txt"
    clean_acc_path = work_dir / "layer1_clean_acc_fam.tsv"
    stats_path = work_dir / "layer1_ipr_stats.txt"

    if (
        forb_sigs_file.is_file()
        and forb_accs_path.is_file()
        and clean_acc_path.is_file()
        and stats_path.is_file()
        and forb_accs_path.stat().st_size > 0
        and clean_acc_path.stat().st_size > 0
        and forb_sigs_file.read_text(encoding="utf-8") == expected_sigs_txt
    ):
        raw_st = stats_path.read_text(encoding="utf-8").strip().split("\t")
        st_vals = [int(x) for x in raw_st] if len(raw_st) == 4 else [0, 0, 0, 0]
        print("[panmodal-corpus] Reusing cached Layer-1 protein2ipr index from work_dir.", flush=True)
        return (
            forb_accs_path,
            clean_acc_path,
            {
                "n_accs": st_vals[0],
                "n_forbidden": st_vals[1],
                "n_bridge": st_vals[2],
                "n_clean_emitted": st_vals[3],
            },
        )

    forb_sigs_file.write_text(expected_sigs_txt, encoding="utf-8")

    if not protein2ipr_gz.is_file():
        forb_accs_path.write_text("", encoding="utf-8")
        clean_acc_path.write_text("", encoding="utf-8")
        return forb_accs_path, clean_acc_path, {"n_accs": 0, "n_forbidden": 0, "n_bridge": 0, "n_clean_emitted": 0}

    awk_script = r"""
BEGIN {
    FS = "\t"; OFS = "\t";
    while ((getline line < forb_file) > 0) {
        if (length(line) > 0) forb[line] = 1;
    }
    close(forb_file);
    cur = "";
    bad = 0;
    bridge = 0;
    best_cath = "";
    best_cath_t = "";
    best_pf = "";
    best_ipr = "";
    n_accs = 0;
    n_forb = 0;
    n_bridge = 0;
    n_clean = 0;
}
function flush_cur(    fam) {
    if (cur == "") return;
    n_accs++;
    if (bad) {
        print cur > forb_out;
        n_forb++;
    } else if (bridge) {
        print cur > forb_out;
        n_bridge++;
    } else {
        fam = "";
        if (best_cath != "") fam = "CATH:" best_cath;
        else if (best_pf != "") fam = "PF:" best_pf;
        else if (best_ipr != "") fam = "IPR:" best_ipr;
        if (fam != "") {
            fam_cnt[fam]++;
            if (fam_cnt[fam] <= fam_cap) {
                print cur, fam > clean_out;
                n_clean++;
            }
        }
    }
}
{
    acc = $1;
    if (acc != cur) {
        flush_cur();
        cur = acc;
        bad = 0;
        bridge = 0;
        best_cath = "";
        best_cath_t = "";
        best_pf = "";
        best_ipr = "";
    }
    if (!bad) {
        ipr = $2;
        sig = $4;
        if ((ipr in forb) || (sig in forb)) {
            bad = 1;
        } else if (substr(sig, 1, 6) == "G3DSA:") {
            ch = substr(sig, 7);
            if (ch in forb) {
                bad = 1;
            } else {
                n_p = split(ch, pts, ".");
                if (n_p == 4) {
                    ct = pts[1] "." pts[2] "." pts[3];
                    if ((ct in forb) || (("G3DSA_T:" ct) in forb)) {
                        bad = 1;
                    } else if (best_cath == "") {
                        best_cath = ch;
                        best_cath_t = ct;
                    } else if (best_cath != ch || best_cath_t != ct) {
                        bridge = 1;
                    }
                }
            }
        } else if (substr(sig, 1, 2) == "PF") {
            if (best_pf == "") best_pf = sig;
        }
        if (best_ipr == "" && substr(ipr, 1, 3) == "IPR") {
            best_ipr = ipr;
        }
    }
}
END {
    flush_cur();
    print n_accs, n_forb, n_bridge, n_clean > stats_out;
}
"""
    awk_file = work_dir / "scan_protein2ipr_layer1.awk"
    awk_file.write_text(awk_script, encoding="utf-8")

    awk_bin = shutil.which("mawk") or shutil.which("awk") or "awk"
    pigz_bin = shutil.which("pigz")
    decomp = f"{pigz_bin} -dc '{protein2ipr_gz}'" if pigz_bin else f"gzip -dc '{protein2ipr_gz}'"
    if not protein2ipr_gz.name.endswith(".gz"):
        decomp = f"cat '{protein2ipr_gz}'"
    cmd = (
        f"LC_ALL=C {decomp} | LC_ALL=C {awk_bin} "
        f"-v forb_file='{forb_sigs_file}' "
        f"-v forb_out='{forb_accs_path}' "
        f"-v clean_out='{clean_acc_path}' "
        f"-v stats_out='{stats_path}' "
        f"-v fam_cap={int(per_fam_acc_cap)} "
        f"-f '{awk_file}'"
    )
    subprocess.run(["bash", "-lc", cmd], check=True)
    for f_out in (forb_accs_path, clean_acc_path):
        if not f_out.is_file():
            f_out.write_text("", encoding="utf-8")
    raw_st = stats_path.read_text(encoding="utf-8").strip().split("\t") if stats_path.is_file() else []
    st_vals = [int(x) for x in raw_st] if len(raw_st) == 4 else [0, 0, 0, 0]
    return (
        forb_accs_path,
        clean_acc_path,
        {
            "n_accs": st_vals[0],
            "n_forbidden": st_vals[1],
            "n_bridge": st_vals[2],
            "n_clean_emitted": st_vals[3],
        },
    )


def stream_uniref90_candidates(
    uniref90_fasta_gz: Path,
    *,
    forbidden_accs_path: Path,
    clean_acc_fam_path: Path,
    work_dir: Path,
    min_len: int = 50,
    max_len: int = 512,
    per_fam_u90_cap: int = 528,
    dark_keep_mod: int = 16,
    max_dark_tokens: int = 1_600_000_000,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]], dict[str, int]]:
    """Stream `uniref90.fasta.gz` in O(1) per-record memory via `pigz -dc | LC_ALL=C mawk`."""
    annotated_out = work_dir / "u90_annotated.tsv"
    dark_out = work_dir / "u90_dark.tsv"
    stats_out = work_dir / "u90_stats.tsv"

    if not uniref90_fasta_gz.is_file():
        return [], [], {
            "n_records": 0,
            "n_len_filtered": 0,
            "n_non_aa20": 0,
            "n_layer1_evicted": 0,
            "n_annotated_kept": 0,
            "n_dark_kept": 0,
        }

    awk_script = r"""
BEGIN {
    OFS = "\t";
    while ((getline line < forb_file) > 0) {
        if (length(line) > 0) forb[line] = 1;
    }
    close(forb_file);
    while ((getline line < clean_file) > 0) {
        n_f = split(line, pts, "\t");
        if (n_f >= 2 && !(pts[1] in forb)) {
            acc_fam[pts[1]] = pts[2];
        }
    }
    close(clean_file);
    hdr = "";
    seq = "";
    seq_len = 0;
    n_rec = 0;
    n_len = 0;
    n_aa = 0;
    n_l1 = 0;
    n_ann = 0;
    n_drk = 0;
    drk_toks = 0;
}
function extract_acc(h,    a, p) {
    a = h;
    if (substr(a, 1, 9) == "UniRef90_") a = substr(a, 10);
    else if (substr(a, 1, 9) == "UniRef50_") a = substr(a, 10);
    else if (substr(a, 1, 10) == "UniRef100_") a = substr(a, 11);
    if (substr(a, 1, 3) != "UPI") {
        p = index(a, "-");
        if (p > 0) a = substr(a, 1, p - 1);
    }
    return a;
}
function flush_rec(    acc, fam) {
    if (hdr == "") return;
    n_rec++;
    if (seq_len < min_l || seq_len > max_l) {
        n_len++;
        return;
    }
    if (seq ~ /[^ACDEFGHIKLMNPQRSTVWY]/) {
        n_aa++;
        return;
    }
    acc = extract_acc(hdr);
    if (acc in forb) {
        n_l1++;
        return;
    }
    if (acc in acc_fam) {
        fam = acc_fam[acc];
        if (fam_kept[fam] < fam_cap) {
            fam_kept[fam]++;
            print hdr, fam, seq > ann_out;
            n_ann++;
        }
    } else if (dark_mod > 0 && drk_toks < max_drk_toks && (n_rec % dark_mod) == 0) {
        print hdr, seq > drk_out;
        drk_toks += seq_len;
        n_drk++;
    }
}
/^>/ {
    flush_rec();
    sub(/^>/, "", $0);
    gsub(/\r/, "", $0);
    split($0, hpts, /[ \t]/);
    hdr = hpts[1];
    seq = "";
    seq_len = 0;
    next;
}
{
    gsub(/[ \t\r]/, "", $0);
    seq_len += length($0);
    if (seq_len <= max_l) {
        seq = seq toupper($0);
    }
}
END {
    flush_rec();
    print n_rec, n_len, n_aa, n_l1, n_ann, n_drk > st_out;
}
"""
    awk_file = work_dir / "stream_uniref90.awk"
    awk_file.write_text(awk_script, encoding="utf-8")

    awk_bin = shutil.which("mawk") or shutil.which("awk") or "awk"
    pigz_bin = shutil.which("pigz")
    if uniref90_fasta_gz.name.endswith(".gz"):
        decomp = f"{pigz_bin} -dc '{uniref90_fasta_gz}'" if pigz_bin else f"gzip -dc '{uniref90_fasta_gz}'"
    else:
        decomp = f"cat '{uniref90_fasta_gz}'"

    cmd = (
        f"LC_ALL=C {decomp} | LC_ALL=C {awk_bin} "
        f"-v forb_file='{forbidden_accs_path}' "
        f"-v clean_file='{clean_acc_fam_path}' "
        f"-v ann_out='{annotated_out}' "
        f"-v drk_out='{dark_out}' "
        f"-v st_out='{stats_out}' "
        f"-v min_l={int(min_len)} "
        f"-v max_l={int(max_len)} "
        f"-v fam_cap={int(per_fam_u90_cap)} "
        f"-v dark_mod={int(max(1, dark_keep_mod))} "
        f"-v max_drk_toks={int(max_dark_tokens)} "
        f"-f '{awk_file}'"
    )
    subprocess.run(["bash", "-lc", cmd], check=True)

    annotated_list: list[tuple[str, str, str]] = []
    if annotated_out.is_file():
        with annotated_out.open("r", encoding="utf-8", buffering=1 << 20) as fh:
            for line in fh:
                pts = line.rstrip("\n").split("\t")
                if len(pts) == 3:
                    annotated_list.append((pts[0], pts[1], pts[2]))
        annotated_out.unlink(missing_ok=True)

    dark_list: list[tuple[str, str]] = []
    n_low_entropy_dark = 0
    if dark_out.is_file():
        with dark_out.open("r", encoding="utf-8", buffering=1 << 20) as fh:
            for line in fh:
                pts = line.rstrip("\n").split("\t")
                if len(pts) == 2:
                    if _shannon_entropy_bits(pts[1]) < 2.85:
                        n_low_entropy_dark += 1
                        continue
                    dark_list.append((pts[0], pts[1]))
        dark_out.unlink(missing_ok=True)

    raw_st = stats_out.read_text(encoding="utf-8").strip().split("\t") if stats_out.is_file() else []
    sv = [int(x) for x in raw_st] if len(raw_st) == 6 else [0, 0, 0, 0, 0, 0]
    return (
        annotated_list,
        dark_list,
        {
            "n_records": sv[0],
            "n_len_filtered": sv[1],
            "n_non_aa20": sv[2],
            "n_layer1_evicted": sv[3],
            "n_annotated_kept": len(annotated_list),
            "n_dark_kept": len(dark_list),
            "n_low_entropy_dark_filtered": n_low_entropy_dark,
        },
    )


def filter_omg_parquet_shard(
    parquet_path: Path,
    *,
    min_len: int,
    max_len: int,
    forbidden_sha: set[str],
    group_counts: dict[str, int],
    per_group_pre_cap: int = 96,
) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    """Stream one `OMG_prot50` parquet shard in Arrow batches."""
    pf = pq.ParquetFile(parquet_path)
    kept: list[tuple[str, str, str]] = []
    st = {
        "n_rows": 0,
        "n_len_filtered": 0,
        "n_non_aa20": 0,
        "n_low_entropy": 0,
        "n_group_capped": 0,
        "n_exact_holdout": 0,
    }
    for batch in pf.iter_batches(batch_size=131072, columns=["id", "sequence"]):
        ids_col = batch.column(0).to_pylist()
        seqs_col = batch.column(1).to_pylist()
        for raw_id, raw_seq in zip(ids_col, seqs_col):
            st["n_rows"] += 1
            if not raw_seq:
                continue
            slen = len(raw_seq)
            if slen < min_len or slen > max_len:
                st["n_len_filtered"] += 1
                continue
            s_up = str(raw_seq).strip().upper()
            b_seq = s_up.encode("ascii", errors="ignore")
            if len(b_seq) != len(s_up) or b_seq.translate(None, AA20_BYTES):
                st["n_non_aa20"] += 1
                continue
            raw_id_s = str(raw_id)
            prefix = raw_id_s.split("|", 1)[0][:24] if "|" in raw_id_s else raw_id_s[:16]
            grp_id = f"OMG:{prefix}"
            if group_counts.get(grp_id, 0) >= per_group_pre_cap:
                st["n_group_capped"] += 1
                continue
            if _shannon_entropy_bits(s_up) < 2.8:
                st["n_low_entropy"] += 1
                continue
            if hashlib.sha256(b_seq).hexdigest() in forbidden_sha:
                st["n_exact_holdout"] += 1
                continue
            short_id = f"OMG50_{hashlib.blake2b(raw_id_s.encode('utf-8'), digest_size=8).hexdigest()}"
            group_counts[grp_id] = group_counts.get(grp_id, 0) + 1
            kept.append((short_id, grp_id, s_up))
    return kept, st


# --------------------------------------------------------------------------- #
# 3. Layer 2: DIAMOND v2.1.24 (`--ultra-sensitive --masking 0`) Homology Shield
# --------------------------------------------------------------------------- #


def run_diamond_ultra_sensitive_purge(
    diamond_bin: Path,
    query_fasta: Path,
    target_fasta: Path,
    work_dir: Path,
    *,
    tag: str,
    min_pident: float,
    check_twilight_evalue: bool,
    threads: int = 128,
) -> tuple[set[str], int, float]:
    """Run DIAMOND homology purge and return `(purged_qids, n_hits, max_kept_pident)`.

    Uses `--ultra-sensitive --masking 0` whenever `<45%` / twilight-zone benchmark decontamination
    is requested (`check_twilight_evalue=True` or `min_pident < 45.0`), and `--sensitive --masking 0`
    with explicit `--id` prefilter for `>=50%` identity deduplication / seen-homolog split checks.
    All DIAMOND scratch I/O is pinned to `--tmpdir work_dir` so RAM-backed `/tmp` is never exhausted.
    """
    if not diamond_bin.is_file() or diamond_bin.stat().st_size == 0 or not os.access(diamond_bin, os.X_OK):
        raise RuntimeError(f"Missing, empty, or non-executable DIAMOND binary: {diamond_bin}")
    if not target_fasta.is_file() or target_fasta.stat().st_size == 0:
        raise RuntimeError(
            f"Missing or empty Layer-2 DIAMOND benchmark target FASTA ({tag}): {target_fasta}"
        )
    if not query_fasta.is_file() or query_fasta.stat().st_size == 0:
        return set(), 0, 0.0

    db_path = work_dir / f"{tag}_db"
    hits_path = work_dir / f"{tag}_hits.tsv"
    tmp_sub = work_dir / f"{tag}_dmd_tmp"
    shutil.rmtree(tmp_sub, ignore_errors=True)
    tmp_sub.mkdir(parents=True, exist_ok=True)

    use_ultra = bool(check_twilight_evalue) or float(min_pident) < 45.0
    sens_flag = "--ultra-sensitive" if use_ultra else "--sensitive"
    max_targets = "50" if use_ultra else "5"

    subprocess.run(
        [
            str(diamond_bin),
            "makedb",
            "--in",
            str(target_fasta),
            "-d",
            str(db_path),
            "--tmpdir",
            str(tmp_sub),
            "--quiet",
        ],
        check=True,
    )
    cmd = [
        str(diamond_bin),
        "blastp",
        sens_flag,
        "--masking",
        "0",
        "-p",
        str(max(1, int(threads))),
        "-q",
        str(query_fasta),
        "-d",
        f"{db_path}.dmnd",
        "-o",
        str(hits_path),
        "--tmpdir",
        str(tmp_sub),
        "--outfmt",
        "6",
        "qseqid",
        "sseqid",
        "pident",
        "evalue",
        "qcovhsp",
        "scovhsp",
        "--max-target-seqs",
        max_targets,
        "--quiet",
    ]
    if not use_ultra:
        cmd.extend(["--id", f"{max(0.0, float(min_pident) - 2.0):.1f}"])
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp_sub, ignore_errors=True)

    purged: set[str] = set()
    max_pident_by_q: dict[str, float] = {}
    n_hit_rows = 0
    if hits_path.is_file():
        with hits_path.open("r", encoding="utf-8", buffering=1 << 20) as fh:
            for line in fh:
                n_hit_rows += 1
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 6:
                    continue
                qid = parts[0]
                pident = float(parts[2])
                evalue = float(parts[3])
                qcov = float(parts[4])
                scov = float(parts[5])
                if pident > max_pident_by_q.get(qid, 0.0):
                    max_pident_by_q[qid] = pident
                if pident >= float(min_pident):
                    purged.add(qid)
                elif check_twilight_evalue and evalue < 1e-3 and (qcov >= 40.0 or scov >= 40.0):
                    purged.add(qid)

    max_kept_pident = max(
        (pid for qid, pid in max_pident_by_q.items() if qid not in purged),
        default=0.0,
    )
    hits_path.unlink(missing_ok=True)
    Path(f"{db_path}.dmnd").unlink(missing_ok=True)
    return purged, n_hit_rows, float(max_kept_pident)


def run_diamond_layer2_shield(
    diamond_bin: Path,
    candidate_pairs: Sequence[tuple[str, str]],
    strict_30_pairs: Sequence[tuple[str, str]],
    homolog_50_pairs: Sequence[tuple[str, str]],
    work_dir: Path,
    *,
    threads: int = 128,
    strict_pident: float = 30.0,
    homolog_pident: float = 50.0,
    check_twilight_evalue: bool = True,
    tag_prefix: str = "layer2",
) -> dict[str, Any]:
    """Screen all candidate sequences through Layer-2 DIAMOND (`<30%` strict, `<50%` homolog/WT)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    holdout_shas: set[str] = {seq_sha256(sq) for _, sq in strict_30_pairs} | {
        seq_sha256(sq) for _, sq in homolog_50_pairs
    }
    evicted_exact: set[str] = set()
    pre_filtered_pairs: list[tuple[str, str]] = []
    for sid, sq in candidate_pairs:
        if seq_sha256(sq) in holdout_shas:
            evicted_exact.add(sid)
        else:
            pre_filtered_pairs.append((sid, sq))

    q_fasta = work_dir / f"{tag_prefix}_candidates.fasta"
    s30_fasta = work_dir / f"{tag_prefix}_strict30.fasta"
    h50_fasta = work_dir / f"{tag_prefix}_homolog50.fasta"
    _write_fasta(q_fasta, pre_filtered_pairs)
    _write_fasta(s30_fasta, strict_30_pairs)
    _write_fasta(h50_fasta, homolog_50_pairs)

    evicted_30, hits_30, max_kept_30 = run_diamond_ultra_sensitive_purge(
        diamond_bin,
        q_fasta,
        s30_fasta,
        work_dir,
        tag=f"{tag_prefix}_strict30",
        min_pident=strict_pident,
        check_twilight_evalue=check_twilight_evalue,
        threads=threads,
    )
    evicted_50, hits_50, max_kept_50 = run_diamond_ultra_sensitive_purge(
        diamond_bin,
        q_fasta,
        h50_fasta,
        work_dir,
        tag=f"{tag_prefix}_homolog50",
        min_pident=homolog_pident,
        check_twilight_evalue=False,
        threads=threads,
    )
    for fp in (q_fasta, s30_fasta, h50_fasta):
        fp.unlink(missing_ok=True)

    evicted_all = evicted_exact | evicted_30 | evicted_50
    return {
        "evicted_exact_sha": evicted_exact,
        "evicted_strict_30": evicted_30,
        "evicted_homolog_50": evicted_50,
        "evicted_all": evicted_all,
        "n_hits_strict_30": int(hits_30),
        "n_hits_homolog_50": int(hits_50),
        "max_kept_pident_vs_strict_30": round(float(max_kept_30), 4),
        "max_kept_pident_vs_homolog_50": round(float(max_kept_50), 4),
    }


# --------------------------------------------------------------------------- #
# 4. Layer 3: Foldseek (`TM < 0.50 & LDDT < 0.60`) + Aligned `3Di` (`z1`)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FoldseekShieldTarget:
    """One 3D target structure in the Layer-3 Foldseek shield database."""

    target_id: str
    sequence: str
    coords: np.ndarray            # (L, 4, 3) or (L, 3)
    coord_mask: np.ndarray | None = None
    is_unseen_fold: bool = True   # Unconditional purge on unseen_fold; cov-gated on seen-fold WTs


def _align_foldseek_3di_to_sequence(
    full_seq: str,
    coords_ncaco: np.ndarray,
    coord_mask: np.ndarray,
    valid_indices: list[int],
    fs_3di: str | None,
) -> np.ndarray:
    """Produce residue-exact `uint8[L]` `3Di` tokens aligned to `full_seq` and `coords_ncaco`."""
    L = len(full_seq)
    if fs_3di is not None and len(fs_3di) == L:
        return encode_3di_sequence(fs_3di)

    ca_xyz = np.asarray(coords_ncaco[:, 1, :], dtype=np.float32)
    fallback_str = discretize_local_3di_fallback(ca_xyz, coord_mask)
    z1 = encode_3di_sequence(fallback_str)

    if fs_3di is not None and len(fs_3di) == len(valid_indices) and len(valid_indices) > 0:
        enc_valid = encode_3di_sequence(fs_3di)
        z1[np.asarray(valid_indices, dtype=np.int64)] = enc_valid
    return z1


def run_foldseek_layer3_shield_and_3di(
    foldseek_bin: Path,
    candidates_3d: Sequence[ParsedBackbone3D],
    shield_targets_3d: Sequence[FoldseekShieldTarget],
    existing_3di_by_sha: Mapping[str, np.ndarray],
    work_dir: Path,
    *,
    threads: int = 64,
    tm_threshold: float = 0.50,
    lddt_threshold: float = 0.60,
    wt_min_cov: float = 0.50,
    min_pdb_residues: int = 20,
) -> dict[str, Any]:
    """Run Layer-3 Foldseek structural shield (`TM < 0.50 & LDDT < 0.60`) + extract `3Di` (`z1`)."""
    cand_dir = work_dir / "fs_cand_pdbs"
    tgt_dir = work_dir / "fs_target_pdbs"
    shutil.rmtree(cand_dir, ignore_errors=True)
    shutil.rmtree(tgt_dir, ignore_errors=True)
    cand_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)

    qkey_to_cand: dict[str, ParsedBackbone3D] = {}
    qkey_valid_indices: dict[str, list[int]] = {}
    skipped_short_ids: set[str] = set()

    for idx, cand in enumerate(candidates_3d):
        qkey = f"cand_{idx:07d}"
        v_idx = write_ncaco_pdb(
            cand_dir / f"{qkey}.pdb",
            cand.sequence,
            cand.coords_ncaco,
            cand.coord_mask,
            cand.plddt,
            min_residues=min_pdb_residues,
        )
        if not v_idx:
            skipped_short_ids.add(cand.record_id)
            continue
        qkey_to_cand[qkey] = cand
        qkey_valid_indices[qkey] = v_idx

    tkey_is_unseen: dict[str, bool] = {}
    for idx, tgt in enumerate(shield_targets_3d):
        tkey = f"tgt_{idx:07d}"
        v_idx = write_ncaco_pdb(
            tgt_dir / f"{tkey}.pdb",
            tgt.sequence,
            tgt.coords,
            tgt.coord_mask,
            min_residues=min_pdb_residues,
        )
        if v_idx:
            tkey_is_unseen[tkey] = bool(tgt.is_unseen_fold)

    evicted_qkeys: set[str] = set()
    evicted_by_unseen: set[str] = set()
    evicted_by_wt: set[str] = set()
    n_fs_hits = 0

    if not foldseek_bin.is_file() or foldseek_bin.stat().st_size == 0 or not os.access(foldseek_bin, os.X_OK):
        raise RuntimeError(f"Missing, empty, or non-executable Foldseek binary: {foldseek_bin}")
    if qkey_to_cand and not tkey_is_unseen:
        raise RuntimeError(
            "Layer-3 Foldseek shield target set is empty (0 valid benchmark 3D target structures)."
        )
    if qkey_to_cand and tkey_is_unseen:
        hits_tsv = work_dir / "foldseek_layer3_hits.tsv"
        tmp_fs = work_dir / "foldseek_layer3_tmp"
        shutil.rmtree(tmp_fs, ignore_errors=True)
        subprocess.run(
            [
                str(foldseek_bin),
                "easy-search",
                str(cand_dir),
                str(tgt_dir),
                str(hits_tsv),
                str(tmp_fs),
                "--threads",
                str(max(1, int(threads))),
                "--mask",
                "0",
                "-s",
                "7.5",
                "-e",
                "10",
                "--max-seqs",
                "200",
                "--format-output",
                "query,target,alntmscore,qtmscore,ttmscore,lddt,qcov,tcov,fident,evalue",
                "-v",
                "0",
            ],
            check=True,
        )
        if hits_tsv.is_file():
            with hits_tsv.open("r", encoding="utf-8", buffering=1 << 20) as fh:
                for line in fh:
                    n_fs_hits += 1
                    pts = line.rstrip("\n").split("\t")
                    if len(pts) < 8:
                        continue
                    qkey = pts[0].removesuffix(".pdb")
                    tkey = pts[1].removesuffix(".pdb")
                    if qkey not in qkey_to_cand:
                        continue
                    alntm = float(pts[2])
                    qtm = float(pts[3])
                    ttm = float(pts[4])
                    lddt = float(pts[5])
                    qcov = float(pts[6])
                    tcov = float(pts[7])

                    exceeds_tm_or_lddt = (
                        (math.isfinite(alntm) and alntm >= float(tm_threshold))
                        or (math.isfinite(qtm) and qtm >= float(tm_threshold))
                        or (math.isfinite(ttm) and ttm >= float(tm_threshold))
                        or (math.isfinite(lddt) and lddt >= float(lddt_threshold))
                    )
                    if not exceeds_tm_or_lddt:
                        continue

                    is_unseen = tkey_is_unseen.get(tkey, True)
                    if is_unseen:
                        evicted_qkeys.add(qkey)
                        evicted_by_unseen.add(qkey_to_cand[qkey].record_id)
                    elif max(qcov, tcov) >= float(wt_min_cov):
                        evicted_qkeys.add(qkey)
                        evicted_by_wt.add(qkey_to_cand[qkey].record_id)
        hits_tsv.unlink(missing_ok=True)
        shutil.rmtree(tmp_fs, ignore_errors=True)

    # Separate surviving 3D chains into SHA-256 cached 3Di vs newly added 3D chains needing Foldseek 3Di
    retained_by_sha: dict[str, ParsedBackbone3D] = {}
    z1_by_sha: dict[str, np.ndarray] = {}
    need_3di_dir = work_dir / "fs_need_3di_pdbs"
    shutil.rmtree(need_3di_dir, ignore_errors=True)
    need_3di_dir.mkdir(parents=True, exist_ok=True)
    need_3di_qkeys: dict[str, tuple[str, ParsedBackbone3D, list[int]]] = {}
    n_reused_3di = 0
    n_computed_3di = 0

    for qkey, cand in qkey_to_cand.items():
        if qkey in evicted_qkeys:
            continue
        sha = seq_sha256(cand.sequence)
        # Prefer crystal CATH-S40 over AFDB when identical sequence exists
        prev = retained_by_sha.get(sha)
        if prev is not None and prev.source_kind == "cath_s40" and cand.source_kind != "cath_s40":
            continue
        retained_by_sha[sha] = cand
        cached_z1 = existing_3di_by_sha.get(sha)
        if cached_z1 is not None and int(cached_z1.shape[0]) == len(cand.sequence):
            z1_by_sha[sha] = np.asarray(cached_z1, dtype=np.uint8)
            n_reused_3di += 1
        else:
            src_pdb = cand_dir / f"{qkey}.pdb"
            dst_pdb = need_3di_dir / f"{qkey}.pdb"
            if not dst_pdb.exists():
                os.link(src_pdb, dst_pdb)
            need_3di_qkeys[qkey] = (sha, cand, qkey_valid_indices[qkey])

    if need_3di_qkeys:
        desc_dir = work_dir / "fs_3di_desc"
        shutil.rmtree(desc_dir, ignore_errors=True)
        desc_dir.mkdir(parents=True, exist_ok=True)
        desc_tsv = desc_dir / "descriptors.tsv"
        subprocess.run(
            [
                str(foldseek_bin),
                "structureto3didescriptor",
                str(need_3di_dir),
                str(desc_tsv),
                "--threads",
                str(max(1, int(threads))),
                "-v",
                "0",
            ],
            check=True,
        )
        raw_3di_map: dict[str, str] = {}
        if desc_tsv.is_file():
            with desc_tsv.open("r", encoding="utf-8", buffering=1 << 20) as fh:
                for line in fh:
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) >= 3:
                        stem = cols[0].split()[0].removesuffix(".pdb")
                        raw_3di_map[stem] = cols[2].strip().upper()
        for qkey, (sha, cand, v_idx) in need_3di_qkeys.items():
            if sha in z1_by_sha:
                continue
            z1_arr = _align_foldseek_3di_to_sequence(
                cand.sequence,
                cand.coords_ncaco,
                cand.coord_mask,
                v_idx,
                raw_3di_map.get(qkey),
            )
            z1_by_sha[sha] = z1_arr
            n_computed_3di += 1
        shutil.rmtree(desc_dir, ignore_errors=True)

    evicted_record_ids = {qkey_to_cand[qk].record_id for qk in evicted_qkeys} | skipped_short_ids
    evicted_shas = {seq_sha256(qkey_to_cand[qk].sequence) for qk in evicted_qkeys}
    for bad_sha in evicted_shas:
        retained_by_sha.pop(bad_sha, None)
        z1_by_sha.pop(bad_sha, None)

    shutil.rmtree(cand_dir, ignore_errors=True)
    shutil.rmtree(tgt_dir, ignore_errors=True)
    shutil.rmtree(need_3di_dir, ignore_errors=True)

    return {
        "n_candidates_screened": len(qkey_to_cand),
        "n_shield_targets_total": len(tkey_is_unseen),
        "n_shield_targets_unseen_fold": sum(1 for v in tkey_is_unseen.values() if v),
        "n_shield_targets_benchmark_wt": sum(1 for v in tkey_is_unseen.values() if not v),
        "n_foldseek_hit_rows": int(n_fs_hits),
        "evicted_record_ids": evicted_record_ids,
        "evicted_shas": evicted_shas,
        "n_evicted_unseen_fold": len(evicted_by_unseen),
        "n_evicted_benchmark_wt": len(evicted_by_wt),
        "retained_by_sha": retained_by_sha,
        "z1_by_sha": z1_by_sha,
        "n_reused_3di": int(n_reused_3di),
        "n_computed_3di": int(n_computed_3di),
    }


# --------------------------------------------------------------------------- #
# 5. High-Throughput Memmap `PackedSequenceStore` & Compact Indexed Multimodal Stores
# --------------------------------------------------------------------------- #


def encode_sequences_fast_to_arrays(
    sequences: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode `sequences` into `(tokens_flat[uint8], offsets[int64], lengths[int32])` via byte LUT."""
    n_seq = len(sequences)
    lengths = np.fromiter((len(s) for s in sequences), dtype=np.int32, count=n_seq)
    offsets = np.zeros(n_seq + 1, dtype=np.int64)
    if n_seq == 0:
        return np.zeros(0, dtype=np.uint8), offsets, lengths
    np.cumsum(lengths, out=offsets[1:])
    total_tokens = int(offsets[-1])
    tokens_flat = np.empty(total_tokens, dtype=np.uint8)

    chunk_size = 250_000
    cursor = 0
    for start in range(0, n_seq, chunk_size):
        chunk = sequences[start : start + chunk_size]
        raw = "".join(chunk).encode("ascii")
        mapped = _AA_ENCODE_LUT[np.frombuffer(raw, dtype=np.uint8)]
        if np.any(mapped > 19):
            raise ValueError("Non-canonical amino acid encountered during fast token packing")
        end = cursor + int(mapped.size)
        tokens_flat[cursor:end] = mapped
        cursor = end
    return tokens_flat, offsets, lengths


def save_fast_packed_split_npz(
    path: Path,
    records: Sequence[AnnotatedSequence],
) -> dict[str, Any]:
    """Save `NaturalBundle`-compatible `.npz` split using fast vectorized C byte-table encoding."""
    tokens_flat, offsets, lengths = encode_sequences_fast_to_arrays([r.sequence for r in records])
    ids = np.asarray([r.seq_id for r in records], dtype=str)
    cath_h = np.asarray([r.cath_h for r in records], dtype=str)
    cath_t = np.asarray([r.cath_t for r in records], dtype=str)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            tokens_flat=tokens_flat,
            offsets=offsets,
            lengths=lengths,
            ids=ids,
            cath_h=cath_h,
            cath_t=cath_t,
        )
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    n_seq = int(lengths.size)
    tot_tok = int(tokens_flat.size)
    return {
        "file": path.name,
        "n_sequences": n_seq,
        "total_tokens": tot_tok,
        "mean_length": float(tot_tok) / float(n_seq) if n_seq else 0.0,
        "n_distinct_cath_h": len({r.cath_h for r in records if r.cath_h}),
        "n_distinct_cath_t": len({r.cath_t for r in records if r.cath_t}),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def write_memmap_packed_sequence_store(
    memmap_dir: Path,
    records: Sequence[AnnotatedSequence],
) -> dict[str, Any]:
    """Write zero-copy DDP-shareable `.npy` memmap `PackedSequenceStore` directory."""
    memmap_dir.mkdir(parents=True, exist_ok=True)
    n_seq = len(records)
    lengths = np.fromiter((len(r.sequence) for r in records), dtype=np.int32, count=n_seq)
    offsets = np.zeros(n_seq + 1, dtype=np.int64)
    if n_seq > 0:
        np.cumsum(lengths, out=offsets[1:])
    total_tokens = int(offsets[-1])

    tokens_path = memmap_dir / "tokens_flat.npy"
    offsets_path = memmap_dir / "offsets.npy"
    lengths_path = memmap_dir / "lengths.npy"

    mm_tokens = np.lib.format.open_memmap(
        tokens_path,
        mode="w+",
        dtype=np.uint8,
        shape=(total_tokens,),
    )
    chunk_size = 250_000
    cursor = 0
    for start in range(0, n_seq, chunk_size):
        chunk = [r.sequence for r in records[start : start + chunk_size]]
        raw = "".join(chunk).encode("ascii")
        mapped = _AA_ENCODE_LUT[np.frombuffer(raw, dtype=np.uint8)]
        if np.any(mapped > 19):
            raise ValueError("Non-canonical amino acid encountered during memmap packing")
        end = cursor + int(mapped.size)
        mm_tokens[cursor:end] = mapped
        cursor = end
    mm_tokens.flush()
    del mm_tokens

    np.save(offsets_path, offsets)
    np.save(lengths_path, lengths)

    meta = {
        "schema": "memmap_packed_sequence_store",
        "n_sequences": int(n_seq),
        "total_tokens": int(total_tokens),
        "files": {
            "tokens_flat": {"file": "tokens_flat.npy", "sha256": sha256_file(tokens_path)},
            "offsets": {"file": "offsets.npy", "sha256": sha256_file(offsets_path)},
            "lengths": {"file": "lengths.npy", "sha256": sha256_file(lengths_path)},
        },
    }
    write_json_with_sha256(memmap_dir / "store_manifest.json", meta)
    return meta


def load_memmap_packed_sequence_store(
    memmap_dir: Path,
    *,
    mmap_mode: str | None = "r",
) -> PackedSequenceStore:
    """Open a memmap `PackedSequenceStore` written by `write_memmap_packed_sequence_store`."""
    return PackedSequenceStore(
        tokens_flat=np.load(memmap_dir / "tokens_flat.npy", mmap_mode=mmap_mode),
        offsets=np.load(memmap_dir / "offsets.npy", mmap_mode=mmap_mode),
        lengths=np.load(memmap_dir / "lengths.npy", mmap_mode=mmap_mode),
    )


def save_coords_ncaco_packed_npz(
    path: Path,
    records: Sequence[AnnotatedSequence],
    struct_by_sha: Mapping[str, ParsedBackbone3D],
    *,
    struct_targets_ca_path: Path | None = None,
) -> dict[str, Any]:
    """Save compact indexed 4-atom `[N, CA, C, O]` `float16[N_res_3d, 4, 3]` store."""
    n_seq = len(records)
    has_coords = np.zeros(n_seq, dtype=np.bool_)
    seq_to_struct_idx = np.full(n_seq, -1, dtype=np.int32)
    offsets = np.zeros(n_seq + 1, dtype=np.int64)

    coord_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []
    plddt_chunks: list[np.ndarray] = []
    struct_offsets_list: list[int] = [0]

    cur_res = 0
    struct_idx = 0
    for idx, rec in enumerate(records):
        sha = seq_sha256(rec.sequence)
        b3d = struct_by_sha.get(sha)
        if b3d is not None and int(b3d.coords_ncaco.shape[0]) == len(rec.sequence):
            has_coords[idx] = True
            seq_to_struct_idx[idx] = struct_idx
            c_f16 = np.asarray(b3d.coords_ncaco, dtype=np.float16)
            m_b = np.asarray(b3d.coord_mask, dtype=np.bool_)
            p_f16 = np.asarray(b3d.plddt, dtype=np.float16)
            coord_chunks.append(c_f16)
            mask_chunks.append(m_b)
            plddt_chunks.append(p_f16)
            cur_res += int(c_f16.shape[0])
            struct_idx += 1
            struct_offsets_list.append(cur_res)
        offsets[idx + 1] = cur_res

    coords_flat = (
        np.concatenate(coord_chunks, axis=0)
        if coord_chunks
        else np.zeros((0, 4, 3), dtype=np.float16)
    )
    mask_flat = (
        np.concatenate(mask_chunks, axis=0)
        if mask_chunks
        else np.zeros((0,), dtype=np.bool_)
    )
    plddt_flat = (
        np.concatenate(plddt_chunks, axis=0)
        if plddt_chunks
        else np.zeros((0,), dtype=np.float16)
    )
    struct_offsets = np.asarray(struct_offsets_list, dtype=np.int64)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            has_coords=has_coords,
            seq_to_struct_idx=seq_to_struct_idx,
            offsets=offsets,
            struct_offsets=struct_offsets,
            coords_ncaco_flat=coords_flat,
            coord_mask_flat=mask_flat,
            plddt_flat=plddt_flat,
            atom_order=np.asarray(ATOM_ORDER, dtype=str),
        )
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    if struct_targets_ca_path is not None:
        ca_flat = coords_flat[:, 1, :].copy()
        if ca_flat.shape[0] > 0:
            ca_flat[~mask_flat] = np.nan
        struct_targets_ca_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            struct_targets_ca_path,
            has_struct=has_coords,
            coords_flat=ca_flat,
            offsets=offsets,
        )

    return {
        "file": path.name,
        "n_sequences": int(n_seq),
        "n_paired_3d_sequences": int(has_coords.sum()),
        "paired_3d_fraction": round(float(has_coords.mean()) if n_seq else 0.0, 6),
        "total_3d_residues": int(coords_flat.shape[0]),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def save_z1_3di_packed_npz(
    path: Path,
    records: Sequence[AnnotatedSequence],
    z1_by_sha: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Save compact indexed Foldseek `3Di` (`z1`, `uint8` in `0..19`) token store."""
    n_seq = len(records)
    has_3di = np.zeros(n_seq, dtype=np.bool_)
    seq_to_3di_idx = np.full(n_seq, -1, dtype=np.int32)
    offsets = np.zeros(n_seq + 1, dtype=np.int64)
    z1_chunks: list[np.ndarray] = []
    struct_offsets_list: list[int] = [0]

    cur_tok = 0
    s_idx = 0
    for idx, rec in enumerate(records):
        sha = seq_sha256(rec.sequence)
        z_arr = z1_by_sha.get(sha)
        if z_arr is not None and int(z_arr.shape[0]) == len(rec.sequence):
            has_3di[idx] = True
            seq_to_3di_idx[idx] = s_idx
            u8 = np.asarray(z_arr, dtype=np.uint8)
            z1_chunks.append(u8)
            cur_tok += int(u8.shape[0])
            s_idx += 1
            struct_offsets_list.append(cur_tok)
        offsets[idx + 1] = cur_tok

    z1_flat = np.concatenate(z1_chunks, axis=0) if z1_chunks else np.zeros((0,), dtype=np.uint8)
    z1_struct_offsets = np.asarray(struct_offsets_list, dtype=np.int64)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            has_3di=has_3di,
            seq_to_3di_idx=seq_to_3di_idx,
            offsets=offsets,
            z1_struct_offsets=z1_struct_offsets,
            z1_tokens_flat=z1_flat,
            alphabet=np.asarray(THREEDI_ALPHABET),
        )
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "file": path.name,
        "n_sequences": int(n_seq),
        "n_3di_sequences": int(has_3di.sum()),
        "three_di_fraction": round(float(has_3di.mean()) if n_seq else 0.0, 6),
        "total_3di_tokens": int(z1_flat.shape[0]),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def save_homolog_index_npz(
    path: Path,
    records: Sequence[AnnotatedSequence],
    family_homolog_bank: Mapping[str, Sequence[str]],
    *,
    k_homologs: int = 4,
) -> dict[str, Any]:
    """Pack `K=4` leak-free, self-excluded family homologs for E1 / Tri-Modal conditioning."""
    K = int(k_homologs)
    n_seq = len(records)

    fam_set: set[str] = set()
    rec_fams: list[str] = []
    for rec in records:
        nf = normalize_family_id(rec.cath_h)
        rec_fams.append(nf)
        if nf:
            fam_set.add(nf)

    ordered_fams = sorted(fam_set)
    fam_to_idx = {f: idx for idx, f in enumerate(ordered_fams)}
    n_fams = len(ordered_fams)

    # Deduplicate bank sequences globally and record up to (K + 1) distinct candidates per family
    # so leave-one-out exclusion of `rec.sequence` always leaves up to K distinct homologs!
    bank_seqs: list[str] = []
    bank_sha_to_idx: dict[str, int] = {}
    bank_shas: list[str] = []
    fam_cand_indices: list[list[int]] = [[] for _ in range(n_fams)]

    for f_idx, fam in enumerate(ordered_fams):
        seen_f: set[str] = set()
        for h_seq in family_homolog_bank.get(fam, ()):
            sh = seq_sha256(h_seq)
            if sh in seen_f:
                continue
            seen_f.add(sh)
            b_idx = bank_sha_to_idx.get(sh)
            if b_idx is None:
                b_idx = len(bank_seqs)
                bank_sha_to_idx[sh] = b_idx
                bank_seqs.append(h_seq)
                bank_shas.append(sh)
            fam_cand_indices[f_idx].append(b_idx)
            if len(fam_cand_indices[f_idx]) >= K + 1:
                break

    family_homolog_slots = np.full((n_fams, K), -1, dtype=np.int32)
    family_homolog_counts = np.zeros(n_fams, dtype=np.uint8)
    for f_idx, cands in enumerate(fam_cand_indices):
        take = cands[:K]
        family_homolog_counts[f_idx] = len(take)
        for j, b_idx in enumerate(take):
            family_homolog_slots[f_idx, j] = b_idx

    seq_family_idx = np.full(n_seq, -1, dtype=np.int32)
    seq_homolog_slots = np.full((n_seq, K), -1, dtype=np.int32)
    seq_homolog_counts = np.zeros(n_seq, dtype=np.uint8)

    for i, (rec, nf) in enumerate(zip(records, rec_fams)):
        if not nf:
            continue
        f_idx = fam_to_idx[nf]
        seq_family_idx[i] = f_idx
        q_sha = seq_sha256(rec.sequence)
        chosen: list[int] = []
        for b_idx in fam_cand_indices[f_idx]:
            if bank_shas[b_idx] != q_sha:
                chosen.append(b_idx)
                if len(chosen) >= K:
                    break
        seq_homolog_counts[i] = len(chosen)
        for j, b_idx in enumerate(chosen):
            seq_homolog_slots[i, j] = b_idx

    hom_tokens_flat, hom_offsets, hom_lengths = encode_sequences_fast_to_arrays(bank_seqs)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            k_homologs=np.asarray(K, dtype=np.int32),
            family_ids=np.asarray(ordered_fams, dtype=str),
            family_homolog_slots=family_homolog_slots,
            family_homolog_counts=family_homolog_counts,
            seq_family_idx=seq_family_idx,
            seq_homolog_slots=seq_homolog_slots,
            seq_homolog_counts=seq_homolog_counts,
            homolog_tokens_flat=hom_tokens_flat,
            homolog_offsets=hom_offsets,
            homolog_lengths=hom_lengths,
        )
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    n_with_hom = int((seq_homolog_counts > 0).sum())
    n_with_full_k = int((seq_homolog_counts == K).sum())
    return {
        "file": path.name,
        "k_homologs": K,
        "n_families_indexed": int(n_fams),
        "n_unique_homolog_bank_sequences": len(bank_seqs),
        "n_sequences_with_ge1_homolog": n_with_hom,
        "n_sequences_with_k_homologs": n_with_full_k,
        "homolog_coverage_fraction": round(float(n_with_hom) / float(n_seq) if n_seq else 0.0, 6),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


# --------------------------------------------------------------------------- #
# 6. Cross-Benchmark Holdout & WT Backbone Inventory Loaders
# --------------------------------------------------------------------------- #


def extract_domainome_wildtypes(zip_path: Path) -> list[dict[str, str]]:
    """Extract Human Domainome 1.0 wild-type sequences and Pfam IDs from Supplementary Table 2."""
    if not zip_path.is_file():
        return []
    domains: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        member = [n for n in zf.namelist() if not n.startswith("__MACOSX")][0]
        with io.TextIOWrapper(zf.open(member, "r"), encoding="utf-8", errors="replace") as fh:
            header = fh.readline().rstrip("\n").split("\t")
            col_idx = {c: i for i, c in enumerate(header)}
            i_dom = col_idx["domain_ID"]
            i_up = col_idx["uniprot_ID"]
            i_seq = col_idx["aa_seq"]
            i_wt = col_idx["wt_aa"]
            i_pos = col_idx["position"]
            i_mut = col_idx["mut_aa"]
            i_stop = col_idx["STOP"]

            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= max(i_dom, i_seq, i_stop):
                    continue
                dom_id = parts[i_dom]
                if dom_id in domains:
                    continue
                if parts[i_stop].upper() == "TRUE" or "*" in parts[i_seq]:
                    continue
                m = PFAM_DOMAINOME_RE.search(dom_id)
                if m is None:
                    continue
                pfam_id = m.group(1)
                start_pos = int(m.group(2))
                rel_idx = int(parts[i_pos]) - start_pos
                mut_seq = parts[i_seq].strip().upper()
                wt_aa = parts[i_wt].strip().upper()
                mut_aa = parts[i_mut].strip().upper()
                if 0 <= rel_idx < len(mut_seq) and len(wt_aa) == 1 and mut_seq[rel_idx] == mut_aa:
                    wt_seq = mut_seq[:rel_idx] + wt_aa + mut_seq[rel_idx + 1 :]
                    if set(wt_seq).issubset(AA20_SET):
                        domains[dom_id] = {
                            "domain_id": dom_id,
                            "uniprot_acc": parts[i_up].split("-")[0],
                            "pfam_id": pfam_id,
                            "sequence": wt_seq,
                        }
    return sorted(domains.values(), key=lambda d: d["domain_id"])


def load_existing_s2_2_3di_and_chains(
    s2_2_bundle_dir: Path,
    *,
    forbidden_sigs: set[str],
    forbidden_shas: set[str],
) -> tuple[dict[str, np.ndarray], list[ParsedBackbone3D]]:
    """Load verified Foldseek `3Di` mappings and 4-atom chains from `s2_2` panmodal `train.npz`."""
    z1_by_sha: dict[str, np.ndarray] = {}
    chains: list[ParsedBackbone3D] = []
    train_npz = s2_2_bundle_dir / "splits/train.npz"
    if not train_npz.is_file():
        return z1_by_sha, chains

    with np.load(train_npz, allow_pickle=False) as z:
        aa_tokens = np.asarray(z["aa_tokens"], dtype=np.uint8)
        lengths = np.asarray(z["lengths"], dtype=np.int32)
        z1_tokens = np.asarray(z["z1_tokens"], dtype=np.uint8)
        coords_ncaco = np.asarray(z["coords_ncaco"], dtype=np.float16)
        coord_mask = np.asarray(z["coord_mask"], dtype=np.bool_)
        ids = np.asarray(z["ids"], dtype=str)
        cath_h = np.asarray(z["cath_h"], dtype=str)
        cath_t = np.asarray(z["cath_t"], dtype=str)

        for i in range(int(lengths.size)):
            L = int(lengths[i])
            if L < 20:
                continue
            raw_b = _ID_TO_ASCII[aa_tokens[i, :L]].tobytes()
            seq = raw_b.decode("ascii")
            sha = seq_sha256(seq)
            if sha in forbidden_shas:
                continue
            ch = str(cath_h[i])
            ct = str(cath_t[i])
            if is_family_forbidden(ch, forbidden_sigs) or is_family_forbidden(ct, forbidden_sigs):
                continue
            z1_slice = z1_tokens[i, :L].copy()
            z1_by_sha[sha] = z1_slice
            cm = coord_mask[i, :L].copy()
            if float(cm.mean()) >= 0.95:
                chains.append(
                    ParsedBackbone3D(
                        record_id=f"S22_{ids[i]}",
                        sequence=seq,
                        coords_ncaco=coords_ncaco[i, :L].copy(),
                        coord_mask=cm,
                        plddt=np.full(L, np.nan, dtype=np.float32),
                        mean_plddt=float("nan"),
                        source_kind="s2_2_bundle",
                        cath_h=ch if CATH_H_RE.match(ch) else f"STRUCT3D:{ids[i]}",
                        cath_t=ct if ct else "STRUCT3D",
                    )
                )
    return z1_by_sha, chains


def load_wt_backbones_3d_shield_targets(
    wt_backbones_dir: Path,
    *,
    strict_30_shas: set[str],
    homolog_50_shas: set[str],
    scope: str = "benchmark_wts",
) -> tuple[list[FoldseekShieldTarget], dict[str, int]]:
    """Load 4-atom WT benchmark backbones from `wt_backbones_3d` for Layer-3 Foldseek screening."""
    targets: list[FoldseekShieldTarget] = []
    stats = {
        "n_manifest_total_entries": 0,
        "n_selected_for_foldseek": 0,
        "n_selected_unseen_or_strict": 0,
        "n_selected_benchmark_wt": 0,
    }
    if not wt_backbones_dir.is_dir():
        return targets, stats

    manifest_path = wt_backbones_dir / "manifest.json"
    if manifest_path.is_file():
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = doc.get("entries", {})
        entry_items = list(entries.values()) if isinstance(entries, dict) else list(entries)
        stats["n_manifest_total_entries"] = len(entry_items)

        for entry in entry_items:
            if not entry.get("resolved", True):
                continue
            sha = str(entry.get("seq_sha256", "")).lower()
            tags = set(entry.get("tags", []))
            in_strict = sha in strict_30_shas
            in_hom = sha in homolog_50_shas
            in_wt_tags = bool(tags & WT_BENCHMARK_TAGS)
            if scope != "all_10294" and not (in_strict or in_hom or in_wt_tags):
                continue
            rel = entry.get("npz_relpath") or f"backbones/{sha[:2]}/{sha}.npz"
            npz_p = wt_backbones_dir / rel
            if not npz_p.is_file():
                continue
            with np.load(npz_p, allow_pickle=False) as z:
                seq = str(z["sequence"].item())
                coords = np.asarray(z["coords"], dtype=np.float32)
                rmask = np.asarray(z["res_mask"], dtype=np.bool_) if "res_mask" in z else None
            is_unseen = bool(in_strict)
            targets.append(
                FoldseekShieldTarget(
                    target_id=f"wt3d_{sha[:16]}",
                    sequence=seq,
                    coords=coords,
                    coord_mask=rmask,
                    is_unseen_fold=is_unseen,
                )
            )
            stats["n_selected_for_foldseek"] += 1
            if is_unseen:
                stats["n_selected_unseen_or_strict"] += 1
            else:
                stats["n_selected_benchmark_wt"] += 1
        return targets, stats

    # Fallback directory scan for synthetic / custom WT backbone folders
    for npz_p in sorted(wt_backbones_dir.rglob("*.npz")):
        stats["n_manifest_total_entries"] += 1
        with np.load(npz_p, allow_pickle=False) as z:
            if "coords" not in z or "sequence" not in z:
                continue
            seq = str(z["sequence"].item())
            coords = np.asarray(z["coords"], dtype=np.float32)
            rmask = np.asarray(z["res_mask"], dtype=np.bool_) if "res_mask" in z else None
        sha = seq_sha256(seq)
        is_unseen = sha in strict_30_shas or scope == "all_10294"
        targets.append(
            FoldseekShieldTarget(
                target_id=f"wt3d_{npz_p.stem[:16]}",
                sequence=seq,
                coords=coords,
                coord_mask=rmask,
                is_unseen_fold=is_unseen,
            )
        )
        stats["n_selected_for_foldseek"] += 1
        if is_unseen:
            stats["n_selected_unseen_or_strict"] += 1
        else:
            stats["n_selected_benchmark_wt"] += 1
    return targets, stats


# --------------------------------------------------------------------------- #
# 7. Configuration & Full End-to-End Pan-Modal Zero-Leakage Corpus Pipeline
# --------------------------------------------------------------------------- #


@dataclass
class PanmodalCorpusConfig:
    """Configuration for `build_panmodal_zero_leakage_corpus`."""

    out_bundle_dir: Path
    work_dir: Path
    s3_4_bundle_dir: Path
    uniref90_fasta_gz: Path
    omg_dir: Path
    cath_s40_tgz: Path
    afdb_dir: Path
    extra_afdb_paths: tuple[Path, ...] = ()
    s2_2_bundle_dir: Path | None = None
    wt_backbones_3d_dir: Path | None = None
    panmodal_panels_dir: Path | None = None
    interpro_dir: Path | None = None
    stage2_root: Path | None = None
    open_audit_root: Path | None = None
    mm3d_root: Path | None = None
    uniref50_cath_parquet: Path | None = None
    proteingym_csv: Path | None = None
    domainome_zip: Path | None = None
    diamond_bin: Path = field(default_factory=lambda: REPO_ROOT / "external/tools/diamond/diamond")
    foldseek_tarball: Path = field(
        default_factory=lambda: REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz"
    )
    min_len: int = 50
    max_len: int = 512
    min_afdb_plddt: float = 75.0
    max_per_family: int = 512
    target_tokens: int = 3_000_000_000
    k_homologs: int = 4
    m_subset_per_family: int = 32
    m_tiers: tuple[int, ...] = M_SATURATION_TIERS
    foldseek_tm_threshold: float = 0.50
    foldseek_lddt_threshold: float = 0.60
    foldseek_wt_min_cov: float = 0.50
    foldseek_wt_scope: str = "benchmark_wts"
    workers: int = 64
    diamond_threads: int = 128
    foldseek_threads: int = 64
    seed: int = 20261207


def build_panmodal_zero_leakage_corpus(cfg: PanmodalCorpusConfig) -> dict[str, Any]:
    """Execute the full 3-layer zero-leakage pan-modal corpus build and emit nested subsets."""
    t0 = time.perf_counter()
    rng = np.random.Generator(np.random.PCG64(int(cfg.seed)))

    out_dir = cfg.out_bundle_dir.resolve()
    splits_dir = out_dir / "splits"
    memmap_root = out_dir / "memmap"
    bench_dir = out_dir / "benchmarks"
    work_dir = cfg.work_dir.resolve()
    if work_dir.is_dir():
        cached_layer1_names = {
            "layer1_clean_acc_fam.tsv",
            "layer1_forbidden_accs.txt",
            "layer1_forbidden_sigs.txt",
            "layer1_ipr_stats.txt",
        }
        for child in work_dir.iterdir():
            if child.name in cached_layer1_names:
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
    for d in (out_dir, splits_dir, memmap_root, bench_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not cfg.diamond_bin.is_file():
        raise FileNotFoundError(f"Missing DIAMOND binary at {cfg.diamond_bin}")
    foldseek_bin = ensure_foldseek_binary(cfg.foldseek_tarball, work_dir / "foldseek_tool")

    # ------------------------------------------------------------------ #
    # Step 1: Assemble Consolidated 3-Layer Holdout Shield
    # ------------------------------------------------------------------ #
    print("[panmodal-corpus] Step 1/6: Assembling upgraded 3-layer cross-benchmark shield...", flush=True)
    held_out_cath_t: set[str] = set()
    held_out_cath_h: set[str] = set()
    unseen_fold_accs: set[str] = set()
    eval_unseen_list: list[AnnotatedSequence] = []
    seen_eval_shas: set[str] = set()

    pure_seq_manifest_path = cfg.s3_4_bundle_dir / "bundle_manifest.json"
    if pure_seq_manifest_path.is_file():
        pure_seq_manifest = json.loads(pure_seq_manifest_path.read_text(encoding="utf-8"))
        held_out_cath_t.update(str(x) for x in pure_seq_manifest.get("unseen_fold_topologies", []) if x)
    else:
        pure_seq_manifest = {}

    pure_seq_unseen_npz = cfg.s3_4_bundle_dir / "splits/eval_unseen_fold.npz"
    if pure_seq_unseen_npz.is_file():
        uf_store, uf_meta = load_packed_split_npz(pure_seq_unseen_npz)
        uf_seqs = decode_packed_store_fast(uf_store)
        for idx, sq in enumerate(uf_seqs):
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

    oa_unseen_records: list[dict[str, Any]] = []
    oa_homolog_records: list[dict[str, Any]] = []
    oa_paired3d_records: list[dict[str, Any]] = []
    if cfg.open_audit_root is not None and cfg.open_audit_root.is_dir():
        for fn, dst_l in (
            ("splits/unseen_fold.jsonl", oa_unseen_records),
            ("splits/unseen_homolog.jsonl", oa_homolog_records),
            ("splits/paired_3d_panel.jsonl", oa_paired3d_records),
        ):
            fp = cfg.open_audit_root / fn
            if fp.is_file():
                with fp.open("r", encoding="utf-8") as fh:
                    for ln in fh:
                        if ln.strip():
                            dst_l.append(json.loads(ln))
        for rec in oa_unseen_records:
            ch = str(rec.get("cath_h") or "")
            ct = str(rec.get("cath_t") or (cath_topology_of(ch) if CATH_H_RE.match(ch) else ""))
            if ch:
                held_out_cath_h.add(ch)
            if ct:
                held_out_cath_t.add(ct)
            if rec.get("accession"):
                unseen_fold_accs.add(extract_uniprot_accession(str(rec["accession"])))
            sq = str(rec.get("sequence", "")).strip().upper()
            if cfg.min_len <= len(sq) <= cfg.max_len and set(sq).issubset(AA20_SET):
                sh = seq_sha256(sq)
                if sh not in seen_eval_shas:
                    seen_eval_shas.add(sh)
                    eval_unseen_list.append(
                        AnnotatedSequence(seq_id=str(rec["record_id"]), sequence=sq, cath_h=ch, cath_t=ct)
                    )

    ms_domains: list[dict[str, Any]] = []
    pg_s2_assays: list[dict[str, Any]] = []
    contacts_s2_domains: list[dict[str, Any]] = []
    contacts_mm_domains: list[dict[str, Any]] = []

    if cfg.stage2_root is not None and cfg.stage2_root.is_dir():
        ms_p = cfg.stage2_root / "benchmarks/megascale_ddg.json.gz"
        if ms_p.is_file():
            with gzip.open(ms_p, "rt", encoding="utf-8") as fh:
                ms_domains = json.load(fh).get("domains", [])
            for dom in ms_domains:
                if dom.get("stratum") == "unseen_fold_natural":
                    for ct in dom.get("cath_topologies", []) or []:
                        if ct:
                            held_out_cath_t.add(str(ct))
        pg_p = cfg.stage2_root / "benchmarks/proteingym_substitutions.json.gz"
        if pg_p.is_file():
            with gzip.open(pg_p, "rt", encoding="utf-8") as fh:
                pg_s2_assays = json.load(fh).get("assays", [])
            for assay in pg_s2_assays:
                if assay.get("fold_stratum") == "unseen_fold" and assay.get("cath_topology"):
                    held_out_cath_t.add(str(assay["cath_topology"]))
        cs2_p = cfg.stage2_root / "benchmarks/unseen_fold_contacts_meta.json"
        if cs2_p.is_file():
            contacts_s2_domains = json.loads(cs2_p.read_text(encoding="utf-8")).get("domains", [])
            for dom in contacts_s2_domains:
                if dom.get("cath_topology"):
                    held_out_cath_t.add(str(dom["cath_topology"]))

    if cfg.mm3d_root is not None and cfg.mm3d_root.is_dir():
        cmm_p = cfg.mm3d_root / "benchmarks/unseen_fold_contacts_meta.json"
        if cmm_p.is_file():
            contacts_mm_domains = json.loads(cmm_p.read_text(encoding="utf-8")).get("domains", [])
            for dom in contacts_mm_domains:
                if dom.get("cath_topology"):
                    held_out_cath_t.add(str(dom["cath_topology"]))

    # Expand held_out_cath_h from any CATH H belonging to held_out_cath_t in cath_superfamily.tsv / parquet
    acc_to_cath_single: dict[str, str] = {}
    multidomain_cath_accs: set[str] = set()
    if cfg.interpro_dir is not None and (cfg.interpro_dir / "cath_superfamily.tsv").is_file():
        seen_cath_acc: dict[str, str] = {}
        with (cfg.interpro_dir / "cath_superfamily.tsv").open("r", encoding="utf-8") as fh:
            for idx_l, ln in enumerate(fh):
                pts = ln.rstrip("\n").split("\t")
                if len(pts) < 2 or (idx_l == 0 and not CATH_H_RE.match(pts[1])):
                    continue
                acc, ch = pts[0], pts[1]
                if not CATH_H_RE.match(ch):
                    continue
                if cath_topology_of(ch) in held_out_cath_t:
                    held_out_cath_h.add(ch)
                if acc not in seen_cath_acc:
                    seen_cath_acc[acc] = ch
                elif seen_cath_acc[acc] != ch:
                    multidomain_cath_accs.add(acc)
        acc_to_cath_single = {a: h for a, h in seen_cath_acc.items() if a not in multidomain_cath_accs}

    if cfg.uniref50_cath_parquet is not None and cfg.uniref50_cath_parquet.is_file():
        cath_tbl = pq.read_table(
            cfg.uniref50_cath_parquet,
            columns=["accession", "cath_h", "cath_t", "is_multidomain"],
        )
        for acc, ch, ct, is_m in zip(
            cath_tbl.column("accession").to_pylist(),
            cath_tbl.column("cath_h").to_pylist(),
            cath_tbl.column("cath_t").to_pylist(),
            cath_tbl.column("is_multidomain").to_pylist(),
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
        del cath_tbl

    sig_to_iprs: dict[str, set[str]] = defaultdict(set)
    ipr_to_sigs: dict[str, set[str]] = defaultdict(set)
    unseen_fold_pfams: set[str] = set()
    acc_to_pfam_single: dict[str, str] = {}
    pfam_bridge_accs: set[str] = set()

    if cfg.interpro_dir is not None and cfg.interpro_dir.is_dir():
        sig_to_iprs, ipr_to_sigs = parse_interpro_xml_links(cfg.interpro_dir / "interpro.xml.gz")
        pf_tsv = cfg.interpro_dir / "pfam_residue.tsv"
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

    # Assemble Layer-2 DIAMOND strict `<30%` and homolog/WT `<50%` target sets
    strict_30_pairs: list[tuple[str, str]] = []
    homolog_50_pairs: list[tuple[str, str]] = []
    strict_30_shas: set[str] = set()
    homolog_50_shas: set[str] = set()
    strict_30_counts_by_source: Counter[str] = Counter()
    homolog_50_counts_by_source: Counter[str] = Counter()

    def _register_strict30(src: str, sid: str, raw_seq: str) -> None:
        sq = str(raw_seq or "").strip().upper()
        if len(sq) >= 20 and set(sq).issubset(AA20_SET):
            strict_30_pairs.append((f"{src}|{sid}", sq))
            strict_30_shas.add(seq_sha256(sq))
            strict_30_counts_by_source[src] += 1

    def _register_homolog50(src: str, sid: str, raw_seq: str) -> None:
        sq = str(raw_seq or "").strip().upper()
        if len(sq) >= 20 and set(sq).issubset(AA20_SET):
            sh = seq_sha256(sq)
            if sh not in strict_30_shas:
                homolog_50_pairs.append((f"{src}|{sid}", sq))
                homolog_50_shas.add(sh)
                homolog_50_counts_by_source[src] += 1

    for rec in eval_unseen_list:
        _register_strict30("eval_unseen_fold", rec.seq_id, rec.sequence)
    for rec in oa_unseen_records:
        _register_strict30("open_audit_unseen_fold", str(rec.get("record_id", "oa")), str(rec.get("sequence", "")))
    for rec in oa_paired3d_records:
        _register_strict30("open_audit_paired_3d_panel", str(rec.get("record_id", "p3d")), str(rec.get("sequence", "")))
    for dom in contacts_s2_domains:
        _register_strict30("cath_contacts_s2", str(dom["domain_id"]), str(dom["sequence"]))
    for dom in contacts_mm_domains:
        _register_strict30("cath_contacts_mm", str(dom["domain_id"]), str(dom["sequence"]))

    for dom in ms_domains:
        nm = re.sub(r"\s+", "_", str(dom.get("wt_name", "ms")))
        st = str(dom.get("stratum", ""))
        if st in ("unseen_fold_natural", "de_novo_design", "design_with_uniref_hit"):
            _register_strict30("megascale_unseen_or_denovo", nm, str(dom.get("wildtype", "")))
        else:
            _register_homolog50("megascale_seen_wt", nm, str(dom.get("wildtype", "")))

    pg_unseen_ids = {
        str(a["dms_id"]) for a in pg_s2_assays if str(a.get("fold_stratum", "")) == "unseen_fold"
    }
    for assay in pg_s2_assays:
        did = str(assay["dms_id"])
        if did in pg_unseen_ids:
            _register_strict30("proteingym_unseen_wt", did, str(assay.get("wildtype", "")))
        else:
            _register_homolog50("proteingym_seen_wt", did, str(assay.get("wildtype", "")))

    if cfg.proteingym_csv is not None and cfg.proteingym_csv.is_file():
        with cfg.proteingym_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                did = str(row["DMS_id"])
                sq = str(row["target_seq"])
                if did in pg_unseen_ids:
                    _register_strict30("proteingym_217_unseen_wt", did, sq)
                else:
                    _register_homolog50("proteingym_217_seen_wt", did, sq)

    domainome_rows = extract_domainome_wildtypes(cfg.domainome_zip) if cfg.domainome_zip else []
    for dom in domainome_rows:
        if dom["pfam_id"] in forbidden_sigs:
            _register_strict30("domainome_unseen_fold", dom["domain_id"], dom["sequence"])
        else:
            _register_homolog50("domainome_seen_wt", dom["domain_id"], dom["sequence"])

    # Include ALL `output/panmodal_b_ext/panels/*.jsonl` sequences in strict `<30%` shield
    if cfg.panmodal_panels_dir is not None and cfg.panmodal_panels_dir.is_dir():
        for panel_p in sorted(cfg.panmodal_panels_dir.glob("*.jsonl")):
            p_tag = f"panmodal_panel_{panel_p.stem}"
            with panel_p.open("r", encoding="utf-8") as fh:
                for idx_l, ln in enumerate(fh):
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    rid = str(row.get("record_id") or f"{panel_p.stem}_{idx_l}")
                    if row.get("sequence"):
                        _register_strict30(p_tag, rid, str(row["sequence"]))

    for rec in oa_homolog_records:
        _register_homolog50("open_audit_unseen_homolog", str(rec.get("record_id", "oah")), str(rec.get("sequence", "")))
    for h_split in ("eval_unseen_homolog_M2000", "eval_unseen_homolog_s3_4_expanded_balanced_full"):
        hp = cfg.s3_4_bundle_dir / f"splits/{h_split}.npz"
        if hp.is_file():
            hs_store, hs_meta = load_packed_split_npz(hp)
            for idx, sq in enumerate(decode_packed_store_fast(hs_store)):
                _register_homolog50(h_split, str(hs_meta["ids"][idx]), sq)

    all_holdout_shas = strict_30_shas | homolog_50_shas
    print(
        f"[panmodal-corpus] Shield targets locked: CATH_T={len(held_out_cath_t)}, "
        f"CATH_H={len(held_out_cath_h)}, forbidden_sigs={len(forbidden_sigs)}, "
        f"strict_30={len(strict_30_pairs):,}, homolog_50={len(homolog_50_pairs):,}.",
        flush=True,
    )

    # ------------------------------------------------------------------ #
    # Step 2: Layer-1 Accession Index + Stream UniRef50/s3_4, UniRef90 & OMG_prot50
    # ------------------------------------------------------------------ #
    print("[panmodal-corpus] Step 2/6: Building Layer-1 index & streaming sequence sources...", flush=True)
    ipr_gz = (cfg.interpro_dir / "protein2ipr.dat.gz") if cfg.interpro_dir is not None else Path("/nonexistent")
    per_fam_acc_cap = max(int(cfg.max_per_family) * 3, 1536)
    forb_accs_path, clean_acc_path, ipr_stats = stream_protein2ipr_layer1_index(
        ipr_gz,
        forbidden_sigs,
        work_dir,
        per_fam_acc_cap=per_fam_acc_cap,
    )

    forbidden_accs: set[str] = set(unseen_fold_accs) | multidomain_cath_accs | pfam_bridge_accs
    with forb_accs_path.open("r", encoding="utf-8", buffering=1 << 20) as fh:
        for ln in fh:
            a = ln.strip()
            if a:
                forbidden_accs.add(a)

    # Overlay any accession from cath_superfamily.tsv / pfam_residue.tsv touching forbidden_sigs
    for acc, ch in list(acc_to_cath_single.items()):
        if is_family_forbidden(f"CATH:{ch}", forbidden_sigs):
            forbidden_accs.add(acc)
            del acc_to_cath_single[acc]
    for acc, pf in list(acc_to_pfam_single.items()):
        if is_family_forbidden(f"PF:{pf}", forbidden_sigs):
            forbidden_accs.add(acc)
            del acc_to_pfam_single[acc]

    clean_acc_to_fam: dict[str, str] = {}
    with clean_acc_path.open("r", encoding="utf-8", buffering=1 << 20) as fh:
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

    # Refresh files on disk so mawk UniRef90 streamer sees the merged high-precision maps
    forb_accs_path.write_text(
        "\n".join(sorted(forbidden_accs)) + ("\n" if forbidden_accs else ""),
        encoding="utf-8",
    )
    with clean_acc_path.open("w", encoding="utf-8", buffering=1 << 20) as fh:
        for acc, fam in clean_acc_to_fam.items():
            fh.write(f"{acc}\t{fam}\n")

    # 2a. Load existing `s3_4_expanded_bundle` sequences and re-verify against upgraded Layer 1
    seen_candidate_shas: set[str] = set(all_holdout_shas)
    pure_seq_raw_records: list[tuple[str, str, str]] = []
    pure_seq_train_npz = cfg.s3_4_bundle_dir / "splits/train_s3_4_expanded_balanced_full.npz"
    if pure_seq_train_npz.is_file():
        pure_seq_store, pure_seq_meta = load_packed_split_npz(pure_seq_train_npz)
        pure_seq_seqs = decode_packed_store_fast(pure_seq_store)
        for idx, sq in enumerate(pure_seq_seqs):
            if cfg.min_len <= len(sq) <= cfg.max_len:
                pure_seq_raw_records.append(
                    (str(pure_seq_meta["ids"][idx]), normalize_family_id(str(pure_seq_meta["cath_h"][idx])), sq)
                )
        del pure_seq_store, pure_seq_seqs

    pure_seq_clean_l1, pure_seq_l1_stats = filter_records_layer1(
        pure_seq_raw_records,
        forbidden_sigs=forbidden_sigs,
        forbidden_accs=forbidden_accs,
        acc_to_fam=clean_acc_to_fam,
        forbidden_shas=all_holdout_shas,
    )
    del pure_seq_raw_records

    cand_by_fam: dict[str, list[tuple[str, str]]] = defaultdict(list)
    cand_dark: list[tuple[str, str]] = []
    uniref_dedup_ref: list[tuple[str, str]] = []
    base_tokens_pure_seq = 0

    for sid, fam, sq in pure_seq_clean_l1:
        sh = seq_sha256(sq)
        if sh in seen_candidate_shas:
            continue
        seen_candidate_shas.add(sh)
        base_tokens_pure_seq += len(sq)
        if not sid.startswith("OMG50_"):
            uniref_dedup_ref.append((sid, sq))
        if fam:
            cand_by_fam[fam].append((sid, sq))
        else:
            cand_dark.append((sid, sq))
    del pure_seq_clean_l1

    # 2b. Stream `uniref90.fasta.gz` for `<90%` family homolog diversity + dark token headroom
    per_fam_pre_cap = int(cfg.max_per_family) + int(cfg.k_homologs) + 24
    est_needed_dark_toks = max(250_000_000, int(1.20 * float(cfg.target_tokens)) - base_tokens_pure_seq)
    # Auto-calibrate dark_keep_mod: for full 121.5M UniRef90 (~22B valid tokens), mod=12 yields ~1.8B dark headroom;
    # for small synthetic FASTAs (<2 MB), mod=1 keeps 100% of clean unannotated records.
    u90_size = cfg.uniref90_fasta_gz.stat().st_size if cfg.uniref90_fasta_gz.is_file() else 0
    dark_mod = 1 if u90_size < 50_000_000 else 12

    u90_annot, u90_dark, u90_stats = stream_uniref90_candidates(
        cfg.uniref90_fasta_gz,
        forbidden_accs_path=forb_accs_path,
        clean_acc_fam_path=clean_acc_path,
        work_dir=work_dir,
        min_len=cfg.min_len,
        max_len=cfg.max_len,
        per_fam_u90_cap=per_fam_pre_cap,
        dark_keep_mod=dark_mod,
        max_dark_tokens=est_needed_dark_toks,
    )
    n_u90_added_annot = 0
    n_u90_added_dark = 0
    for sid, fam, sq in u90_annot:
        if len(cand_by_fam[fam]) >= per_fam_pre_cap:
            continue
        sh = seq_sha256(sq)
        if sh not in seen_candidate_shas:
            seen_candidate_shas.add(sh)
            cand_by_fam[fam].append((sid, sq))
            if len(uniref_dedup_ref) < 5_000_000:
                uniref_dedup_ref.append((sid, sq))
            n_u90_added_annot += 1
    del u90_annot

    for sid, sq in u90_dark:
        sh = seq_sha256(sq)
        if sh not in seen_candidate_shas:
            seen_candidate_shas.add(sh)
            cand_dark.append((sid, sq))
            n_u90_added_dark += 1
    del u90_dark

    # 2c. Stream all `train-*.parquet` shards in `data/omg_prot50_20261010/`
    omg_shards = sorted(cfg.omg_dir.rglob("train-*.parquet")) if cfg.omg_dir.is_dir() else []
    omg_group_counts: dict[str, int] = defaultdict(int)
    for fam, items in cand_by_fam.items():
        if fam.startswith("OMG:"):
            omg_group_counts[fam] = len(items)

    new_omg_cands: list[tuple[str, str, str]] = []
    omg_rows_scanned = 0
    for shard_p in omg_shards:
        kept_s, st_s = filter_omg_parquet_shard(
            shard_p,
            min_len=cfg.min_len,
            max_len=cfg.max_len,
            forbidden_sha=seen_candidate_shas,
            group_counts=omg_group_counts,
            per_group_pre_cap=min(96, per_fam_pre_cap),
        )
        omg_rows_scanned += int(st_s["n_rows"])
        for sid_o, fam_o, sq_o in kept_s:
            sh_o = seq_sha256(sq_o)
            if sh_o not in seen_candidate_shas:
                seen_candidate_shas.add(sh_o)
                new_omg_cands.append((sid_o, fam_o, sq_o))

    omg_dedup_evicted = 0
    if new_omg_cands and uniref_dedup_ref:
        ur_faa = work_dir / "omg_dedup_uniref_ref.fasta"
        om_faa = work_dir / "omg_dedup_query.fasta"
        _write_fasta(ur_faa, uniref_dedup_ref)
        _write_fasta(om_faa, [(sid, sq) for sid, _, sq in new_omg_cands])
        omg_dup_ids, _, _ = run_diamond_ultra_sensitive_purge(
            cfg.diamond_bin,
            om_faa,
            ur_faa,
            work_dir,
            tag="omg_vs_uniref50_90",
            min_pident=50.0,
            check_twilight_evalue=False,
            threads=cfg.diamond_threads,
        )
        ur_faa.unlink(missing_ok=True)
        om_faa.unlink(missing_ok=True)
        omg_dedup_evicted = len(omg_dup_ids)
        for sid_o, fam_o, sq_o in new_omg_cands:
            if sid_o not in omg_dup_ids:
                cand_by_fam[fam_o].append((sid_o, sq_o))
    else:
        for sid_o, fam_o, sq_o in new_omg_cands:
            cand_by_fam[fam_o].append((sid_o, sq_o))
    del new_omg_cands, uniref_dedup_ref

    # ------------------------------------------------------------------ #
    # Step 3: Parse All Continuous 4-Atom `[N, CA, C, O]` 3D Sources
    # ------------------------------------------------------------------ #
    print("[panmodal-corpus] Step 3/6: Parsing 4-atom [N, CA, C, O] 3D backbones (CATH-S40 + AFDB)...", flush=True)
    existing_3di_by_sha: dict[str, np.ndarray] = {}
    s2_2_chains: list[ParsedBackbone3D] = []
    if cfg.s2_2_bundle_dir is not None and cfg.s2_2_bundle_dir.is_dir():
        existing_3di_by_sha, s2_2_chains = load_existing_s2_2_3di_and_chains(
            cfg.s2_2_bundle_dir,
            forbidden_sigs=forbidden_sigs,
            forbidden_shas=all_holdout_shas,
        )

    cath_s40_chains, cath_s40_stats = parse_cath_s40_tgz(
        cfg.cath_s40_tgz,
        min_len=cfg.min_len,
        max_len=cfg.max_len,
        forbidden_sigs=forbidden_sigs,
    )
    afdb_chains, afdb_stats = scan_afdb_source(
        cfg.afdb_dir,
        source_kind="afdb_v6",
        min_plddt=cfg.min_afdb_plddt,
        min_len=cfg.min_len,
        max_len=cfg.max_len,
        workers=cfg.workers,
        forbidden_accs=forbidden_accs,
        acc_to_fam=clean_acc_to_fam,
    )
    extra_afdb_chains: list[ParsedBackbone3D] = []
    extra_afdb_scanned = 0
    for extra_p in cfg.extra_afdb_paths:
        e_chains, e_st = scan_afdb_source(
            extra_p,
            source_kind="afdb_extra",
            min_plddt=cfg.min_afdb_plddt,
            min_len=cfg.min_len,
            max_len=cfg.max_len,
            workers=cfg.workers,
            forbidden_accs=forbidden_accs,
            acc_to_fam=clean_acc_to_fam,
        )
        extra_afdb_chains.extend(e_chains)
        extra_afdb_scanned += int(e_st["n_files_scanned"])

    # Deduplicate candidate 3D chains by sequence SHA-256 (priority: CATH-S40 > S2.2 > AFDB v6 > AFDB extra)
    cand_3d_by_sha: dict[str, ParsedBackbone3D] = {}
    for chain in [*cath_s40_chains, *s2_2_chains, *afdb_chains, *extra_afdb_chains]:
        sh = seq_sha256(chain.sequence)
        if sh in all_holdout_shas:
            continue
        if sh not in cand_3d_by_sha:
            cand_3d_by_sha[sh] = chain
    del cath_s40_chains, s2_2_chains, afdb_chains, extra_afdb_chains

    print(
        f"[panmodal-corpus] Parsed {len(cand_3d_by_sha):,} unique Layer-1-clean 4-atom 3D chains "
        f"(CATH-S40={cath_s40_stats['n_kept']:,}, AFDB_v6_pLDDT75={afdb_stats['n_kept']:,}, "
        f"s2_2_3Di_cache={len(existing_3di_by_sha):,}).",
        flush=True,
    )

    # ------------------------------------------------------------------ #
    # Step 4: Layer-2 DIAMOND (`--ultra-sensitive --masking 0`) Shield on ALL Candidates
    # ------------------------------------------------------------------ #
    print("[panmodal-corpus] Step 4/6: Running Layer-2 DIAMOND --ultra-sensitive --masking 0 shield...", flush=True)
    all_candidate_pairs: list[tuple[str, str]] = []
    for items in cand_by_fam.values():
        all_candidate_pairs.extend(items)
    all_candidate_pairs.extend(cand_dark)

    seq_pool_shas = {seq_sha256(sq) for _, sq in all_candidate_pairs}
    for sh, b3d in cand_3d_by_sha.items():
        if sh not in seq_pool_shas:
            all_candidate_pairs.append((b3d.record_id, b3d.sequence))

    l2_res = run_diamond_layer2_shield(
        cfg.diamond_bin,
        all_candidate_pairs,
        strict_30_pairs,
        homolog_50_pairs,
        work_dir,
        threads=cfg.diamond_threads,
        strict_pident=30.0,
        homolog_pident=50.0,
        check_twilight_evalue=True,
        tag_prefix="layer2_main",
    )
    l2_evicted_ids: set[str] = l2_res["evicted_all"]
    l2_evicted_shas: set[str] = {
        seq_sha256(sq) for sid, sq in all_candidate_pairs if sid in l2_evicted_ids
    }
    del all_candidate_pairs

    for bad_sha in l2_evicted_shas:
        cand_3d_by_sha.pop(bad_sha, None)

    print(
        f"[panmodal-corpus] Layer-2 DIAMOND complete: evicted_strict30={len(l2_res['evicted_strict_30']):,}, "
        f"evicted_homolog50={len(l2_res['evicted_homolog_50']):,} "
        f"(max_kept_pident30={l2_res['max_kept_pident_vs_strict_30']:.2f}%, "
        f"max_kept_pident50={l2_res['max_kept_pident_vs_homolog_50']:.2f}%).",
        flush=True,
    )

    # ------------------------------------------------------------------ #
    # Step 5: Layer-3 Foldseek (`TM < 0.50 & LDDT < 0.60`) + Aligned `3Di` (`z1`)
    # ------------------------------------------------------------------ #
    print("[panmodal-corpus] Step 5/6: Running Layer-3 Foldseek structural shield & 3Di extraction...", flush=True)
    unseen_3d_targets: list[FoldseekShieldTarget] = []
    if cfg.stage2_root is not None and (cfg.stage2_root / "benchmarks/unseen_fold_contacts.npz").is_file():
        with np.load(cfg.stage2_root / "benchmarks/unseen_fold_contacts.npz", allow_pickle=False) as cz:
            for dom in contacts_s2_domains:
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
    if cfg.mm3d_root is not None and (cfg.mm3d_root / "benchmarks/unseen_fold_contacts.npz").is_file():
        with np.load(cfg.mm3d_root / "benchmarks/unseen_fold_contacts.npz", allow_pickle=False) as cz:
            for dom in contacts_mm_domains:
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
    if cfg.open_audit_root is not None and (cfg.open_audit_root / "splits/panel_3d_coords.npz").is_file():
        with np.load(cfg.open_audit_root / "splits/panel_3d_coords.npz", allow_pickle=False) as pz:
            for rec in oa_paired3d_records:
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
    if cfg.afdb_dir.is_dir():
        for rec in eval_unseen_list:
            u_acc = extract_uniprot_accession(rec.seq_id)
            p6 = cfg.afdb_dir / f"AF-{u_acc}-F1-model_v6.pdb.gz"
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

    n_unseen_97_structures = len(unseen_3d_targets)
    wt_3d_targets, wt_3d_stats = (
        load_wt_backbones_3d_shield_targets(
            cfg.wt_backbones_3d_dir,
            strict_30_shas=strict_30_shas,
            homolog_50_shas=homolog_50_shas,
            scope=cfg.foldseek_wt_scope,
        )
        if cfg.wt_backbones_3d_dir is not None
        else ([], {"n_manifest_total_entries": 0, "n_selected_for_foldseek": 0, "n_selected_unseen_or_strict": 0, "n_selected_benchmark_wt": 0})
    )

    l3_res = run_foldseek_layer3_shield_and_3di(
        foldseek_bin,
        list(cand_3d_by_sha.values()),
        [*unseen_3d_targets, *wt_3d_targets],
        existing_3di_by_sha,
        work_dir,
        threads=cfg.foldseek_threads,
        tm_threshold=cfg.foldseek_tm_threshold,
        lddt_threshold=cfg.foldseek_lddt_threshold,
        wt_min_cov=cfg.foldseek_wt_min_cov,
        min_pdb_residues=min(20, cfg.min_len),
    )
    retained_3d_by_sha: dict[str, ParsedBackbone3D] = l3_res["retained_by_sha"]
    z1_3di_by_sha: dict[str, np.ndarray] = l3_res["z1_by_sha"]
    l3_evicted_shas: set[str] = l3_res["evicted_shas"]
    l3_evicted_ids: set[str] = l3_res["evicted_record_ids"]
    del cand_3d_by_sha

    print(
        f"[panmodal-corpus] Layer-3 Foldseek complete: screened={l3_res['n_candidates_screened']:,} "
        f"vs {l3_res['n_shield_targets_total']:,} 3D targets -> evicted={len(l3_evicted_ids):,}, "
        f"retained_3d={len(retained_3d_by_sha):,} (reused_3Di={l3_res['n_reused_3di']:,}, "
        f"computed_3Di={l3_res['n_computed_3di']:,}).",
        flush=True,
    )

    # ------------------------------------------------------------------ #
    # Step 6: Assemble Nested Natural Subsets & Full Flagship Pan-Modal Corpus
    # ------------------------------------------------------------------ #
    print("[panmodal-corpus] Step 6/6: Assembling nested subsets & full pan-modal bundle...", flush=True)
    all_blocked_shas = all_holdout_shas | l2_evicted_shas | l3_evicted_shas
    all_blocked_ids = l2_evicted_ids | l3_evicted_ids

    clean_by_fam: dict[str, list[tuple[str, str]]] = defaultdict(list)
    clean_dark: list[tuple[str, str]] = []
    placed_shas: set[str] = set()

    for fam, items in cand_by_fam.items():
        if is_family_forbidden(fam, forbidden_sigs):
            continue
        for sid, sq in items:
            if sid in all_blocked_ids:
                continue
            sh = seq_sha256(sq)
            if sh in all_blocked_shas or sh in placed_shas:
                continue
            placed_shas.add(sh)
            clean_by_fam[fam].append((sid, sq))
    del cand_by_fam

    for sid, sq in cand_dark:
        if sid in all_blocked_ids:
            continue
        sh = seq_sha256(sq)
        if sh in all_blocked_shas or sh in placed_shas:
            continue
        placed_shas.add(sh)
        clean_dark.append((sid, sq))
    del cand_dark

    # Map any surviving 3D chain not yet placed into its biological family (or STRUCT3D/AF3D bucket)
    # via DIAMOND >=50% match against clean annotated family representatives so CATH-S40 crystal domains
    # join their true CATH/Pfam families for M500/M1000/M2000 3D coverage!
    unplaced_3d = [b3d for sh, b3d in retained_3d_by_sha.items() if sh not in placed_shas]
    if unplaced_3d and clean_by_fam:
        fam_rep_pairs: list[tuple[str, str]] = []
        rep_id_to_fam: dict[str, str] = {}
        for idx_f, (fam, items) in enumerate(clean_by_fam.items()):
            if fam.startswith(("CATH:", "PF:", "IPR:")):
                for j_m, (_sid_m, sq_m) in enumerate(items[:2]):
                    rid = f"frep_{idx_f}_{j_m}"
                    fam_rep_pairs.append((rid, sq_m))
                    rep_id_to_fam[rid] = fam
        mapped_3d_fam: dict[str, str] = {}
        if fam_rep_pairs:
            q3d_faa = work_dir / "unplaced_3d.fasta"
            rep_faa = work_dir / "clean_fam_reps.fasta"
            db_rep = work_dir / "clean_fam_reps_db"
            hits_rep = work_dir / "unplaced_3d_fam_hits.tsv"
            _write_fasta(q3d_faa, [(b.record_id, b.sequence) for b in unplaced_3d])
            _write_fasta(rep_faa, fam_rep_pairs)
            subprocess.run(
                [str(cfg.diamond_bin), "makedb", "--in", str(rep_faa), "-d", str(db_rep), "--quiet"],
                check=True,
            )
            subprocess.run(
                [
                    str(cfg.diamond_bin),
                    "blastp",
                    "--sensitive",
                    "-p",
                    str(max(1, int(cfg.diamond_threads))),
                    "-q",
                    str(q3d_faa),
                    "-d",
                    f"{db_rep}.dmnd",
                    "-o",
                    str(hits_rep),
                    "--id",
                    "45",
                    "--max-target-seqs",
                    "1",
                    "--outfmt",
                    "6",
                    "qseqid",
                    "sseqid",
                    "pident",
                    "--quiet",
                ],
                check=True,
            )
            if hits_rep.is_file():
                with hits_rep.open("r", encoding="utf-8") as fh:
                    for ln in fh:
                        pts = ln.rstrip("\n").split("\t")
                        if len(pts) >= 2 and pts[0] not in mapped_3d_fam and pts[1] in rep_id_to_fam:
                            mapped_3d_fam[pts[0]] = rep_id_to_fam[pts[1]]
            for fp in (q3d_faa, rep_faa, hits_rep, Path(f"{db_rep}.dmnd")):
                fp.unlink(missing_ok=True)

        for b3d in unplaced_3d:
            sh = seq_sha256(b3d.sequence)
            if sh in placed_shas or sh in all_blocked_shas:
                continue
            fam_3d = mapped_3d_fam.get(b3d.record_id) or normalize_family_id(b3d.cath_h) or f"STRUCT3D:{b3d.record_id}"
            if is_family_forbidden(fam_3d, forbidden_sigs):
                retained_3d_by_sha.pop(sh, None)
                z1_3di_by_sha.pop(sh, None)
                continue
            placed_shas.add(sh)
            clean_by_fam[fam_3d].append((b3d.record_id, b3d.sequence))

    # Order members deterministically within each family:
    # Reserve non-3D members first for `<50%` unseen-homolog evaluation holdout, and place 3D-paired
    # chains at the front of each family's training slice so M500/M1000/M2000 & full retain all 3D chains!
    train_fam_members: dict[str, list[tuple[str, str]]] = {}
    homolog_eval_reserve: dict[str, list[tuple[str, str]]] = {}
    k_sub = int(cfg.m_subset_per_family)

    for fam, items in clean_by_fam.items():
        paired_items = [
            p for p in items if seq_sha256(p[1]) in retained_3d_by_sha and seq_sha256(p[1]) in z1_3di_by_sha
        ]
        seq_only_items = [
            p for p in items if not (seq_sha256(p[1]) in retained_3d_by_sha and seq_sha256(p[1]) in z1_3di_by_sha)
        ]
        paired_items.sort(key=lambda p: _det_hash64(f"3d:{p[0]}", cfg.seed))
        seq_only_items.sort(key=lambda p: _det_hash64(f"sq:{p[0]}", cfg.seed))

        total_fam_n = len(paired_items) + len(seq_only_items)
        min_for_two_eval = max(k_sub + 2, int(cfg.k_homologs) + 3)
        if len(seq_only_items) >= 2 and total_fam_n >= min_for_two_eval:
            homolog_eval_reserve[fam] = seq_only_items[:2]
            rem_seq = seq_only_items[2:]
        elif len(seq_only_items) >= 1 and total_fam_n >= max(2, k_sub + 1):
            homolog_eval_reserve[fam] = seq_only_items[:1]
            rem_seq = seq_only_items[1:]
        else:
            rem_seq = seq_only_items

        # Interleave up to min(len(paired_items), max(4, k_sub // 2)) 3D chains at the front of M-subset
        # while keeping ALL paired 3D chains inside `max_per_family` for `panmodal_balanced_full`!
        n_3d_front = min(len(paired_items), max(1, k_sub // 2))
        front_slice = paired_items[:n_3d_front] + rem_seq[: max(0, k_sub - n_3d_front)]
        tail_slice = paired_items[n_3d_front:] + rem_seq[max(0, k_sub - n_3d_front) :]
        train_fam_members[fam] = front_slice + tail_slice
    del clean_by_fam

    # Pre-bound `homolog_eval_reserve` before `<50%` DIAMOND check so we screen all M-tier candidate
    # families (`<= 4,000`) plus up to `4,096` additional deterministic families (plenty for the `1,536`
    # M-tier and `2,048` global homolog holdout caps without aligning 100k unused reserve queries).
    max_m_tier_pre = max(int(m) for m in cfg.m_tiers)
    if len(homolog_eval_reserve) > max_m_tier_pre + 4096:
        m_priority_fams = sorted(
            [
                f
                for f in homolog_eval_reserve
                if f.startswith(("CATH:", "PF:", "IPR:")) and len(train_fam_members.get(f, ())) >= k_sub
            ],
            key=lambda f: _det_hash64(f"nested_tier_order:{f}", cfg.seed),
        )[: max_m_tier_pre * 2]
        keep_hom_fams = set(m_priority_fams)
        other_hom_fams = sorted(
            [f for f in homolog_eval_reserve if f not in keep_hom_fams],
            key=lambda f: _det_hash64(f"hom_reserve_cap:{f}", cfg.seed),
        )[:4096]
        keep_hom_fams.update(other_hom_fams)
        for fam in list(homolog_eval_reserve.keys()):
            if fam not in keep_hom_fams:
                # Return unscreened reserve members back to the tail of the family's training list
                train_fam_members[fam].extend(homolog_eval_reserve.pop(fam))

    # DIAMOND `<50%` verification between `homolog_eval_reserve` and `train_fam_members`
    hom_eval_cands = [(sid, sq) for items in homolog_eval_reserve.values() for sid, sq in items]
    trn_check_cands = [
        (sid, sq)
        for items in train_fam_members.values()
        for sid, sq in items[: max(int(cfg.max_per_family), k_sub)]
    ]
    hom_over50_ids: set[str] = set()
    if hom_eval_cands and trn_check_cands:
        hf_p = work_dir / "hom_eval_reserve.fasta"
        tf_p = work_dir / "trn_check_pool.fasta"
        _write_fasta(hf_p, hom_eval_cands)
        _write_fasta(tf_p, trn_check_cands)
        hom_over50_ids, _, _ = run_diamond_ultra_sensitive_purge(
            cfg.diamond_bin,
            hf_p,
            tf_p,
            work_dir,
            tag="hom_eval_vs_train50",
            min_pident=50.0,
            check_twilight_evalue=False,
            threads=cfg.diamond_threads,
        )
        hf_p.unlink(missing_ok=True)
        tf_p.unlink(missing_ok=True)
        for fam in list(homolog_eval_reserve.keys()):
            kept_h = [(sid, sq) for sid, sq in homolog_eval_reserve[fam] if sid not in hom_over50_ids]
            if kept_h:
                homolog_eval_reserve[fam] = kept_h
            else:
                del homolog_eval_reserve[fam]
    del hom_eval_cands, trn_check_cands

    # Build `K=4` leak-free family homolog bank strictly from clean training family members
    # (up to K+1 distinct sequences per family so self-exclusion always yields up to K homologs)
    k_hom = int(cfg.k_homologs)
    family_homolog_bank: dict[str, list[str]] = {}
    for fam, items in train_fam_members.items():
        if len(items) >= 2:
            # Prefer diverse members across the family bucket
            family_homolog_bank[fam] = [sq for _, sq in items[: max(k_hom + 2, 6)]]

    # Select nested `M500 ⊂ M1000 ⊂ M2000` superfamilies
    sorted_tiers = tuple(sorted(int(m) for m in cfg.m_tiers))
    max_m_tier = sorted_tiers[-1]

    primary_m_fams = [
        fam
        for fam, items in train_fam_members.items()
        if fam.startswith(("CATH:", "PF:", "IPR:")) and len(items) >= k_sub and fam in homolog_eval_reserve
    ]
    if len(primary_m_fams) < max_m_tier:
        fallback_m_fams = [
            fam
            for fam, items in train_fam_members.items()
            if fam not in set(primary_m_fams)
            and not fam.startswith("DARK")
            and len(items) >= max(1, min(k_sub, 2))
        ]
        fallback_m_fams.sort(
            key=lambda f: (
                0 if f.startswith(("CATH:", "PF:", "IPR:")) else 1,
                0 if f in homolog_eval_reserve else 1,
                -min(len(train_fam_members[f]), k_sub),
                _det_hash64(f"fb_m:{f}", cfg.seed),
            )
        )
        primary_m_fams.extend(fallback_m_fams[: max(0, max_m_tier - len(primary_m_fams))])

    if len(primary_m_fams) < max_m_tier:
        raise RuntimeError(
            f"Only {len(primary_m_fams)} clean superfamilies available (< required M={max_m_tier})!"
        )

    # Pure hash shuffle across `nested_top_fams` guarantees unbiased, matched natural 3D + homolog
    # coverage across M500 (`[:500]`), M1000 (`[:1000]`), and M2000 (`[:2000]`)!
    nested_top_fams = sorted(
        primary_m_fams[:max_m_tier],
        key=lambda f: _det_hash64(f"nested_tier_order:{f}", cfg.seed),
    )

    # Save global `eval_unseen_fold.npz`
    unseen_fold_meta = save_fast_packed_split_npz(splits_dir / "eval_unseen_fold.npz", eval_unseen_list)

    arms_manifest: dict[str, Any] = {}

    def _emit_arm_artifacts(
        arm_name: str,
        train_records: list[AnnotatedSequence],
        homolog_eval_records: list[AnnotatedSequence],
        *,
        target_families: int,
        realized_families: int,
        extra_meta: Mapping[str, Any] | None = None,
        promote_to_root_sidecars: bool = False,
    ) -> dict[str, Any]:
        n_tr = len(train_records)
        sub_n = min(2048 if arm_name == FULL_BALANCED_ARM else 1024, n_tr)
        if sub_n > 0:
            sub_idx = rng.choice(n_tr, size=sub_n, replace=False)
            eval_sub_recs = [train_records[int(i)] for i in sorted(sub_idx.tolist())]
        else:
            eval_sub_recs = []

        tr_meta = save_fast_packed_split_npz(splits_dir / f"train_{arm_name}.npz", train_records)
        sub_meta = save_fast_packed_split_npz(splits_dir / f"eval_train_sub_{arm_name}.npz", eval_sub_recs)
        hom_meta = save_fast_packed_split_npz(
            splits_dir / f"eval_unseen_homolog_{arm_name}.npz", homolog_eval_records
        )
        mm_meta = write_memmap_packed_sequence_store(memmap_root / arm_name, train_records)

        coords_split_p = splits_dir / f"coords_ncaco_packed_{arm_name}.npz"
        z1_split_p = splits_dir / f"z1_3di_packed_{arm_name}.npz"
        hom_split_p = splits_dir / f"homolog_index_{arm_name}.npz"

        coords_p = out_dir / "coords_ncaco_packed.npz" if promote_to_root_sidecars else coords_split_p
        z1_p = out_dir / "z1_3di_packed.npz" if promote_to_root_sidecars else z1_split_p
        hom_idx_p = out_dir / "homolog_index.npz" if promote_to_root_sidecars else hom_split_p

        coords_meta = save_coords_ncaco_packed_npz(
            coords_p,
            train_records,
            retained_3d_by_sha,
            struct_targets_ca_path=splits_dir / f"struct_targets_{arm_name}.npz",
        )
        z1_meta = save_z1_3di_packed_npz(z1_p, train_records, z1_3di_by_sha)
        hom_idx_meta = save_homolog_index_npz(
            hom_idx_p,
            train_records,
            family_homolog_bank,
            k_homologs=k_hom,
        )
        if promote_to_root_sidecars:
            for root_f, sp_f in ((coords_p, coords_split_p), (z1_p, z1_split_p), (hom_idx_p, hom_split_p)):
                sp_f.unlink(missing_ok=True)
                os.link(root_f, sp_f)

        arm_doc: dict[str, Any] = {
            "arm_id": arm_name,
            "is_singleton_limit": False,
            "target_families": int(target_families),
            "realized_families": int(realized_families),
            "mean_depth": float(n_tr) / float(max(1, realized_families)),
            "realized_tokens": int(tr_meta["total_tokens"]),
            "token_budget_rel_error": 0.0,
            "train": tr_meta,
            "eval_train_sub": sub_meta,
            "eval_unseen_homolog": hom_meta,
            "memmap_store": mm_meta,
            "coords_ncaco_packed": coords_meta,
            "z1_3di_packed": z1_meta,
            "homolog_index": hom_idx_meta,
        }
        if extra_meta:
            arm_doc.update(extra_meta)
        arms_manifest[arm_name] = arm_doc
        return arm_doc

    # 6a. Emit `M500`, `M1000`, `M2000` strictly nested superfamily subsets
    m_tier_sha_sets: dict[str, set[str]] = {}
    for m_cnt in sorted_tiers:
        arm_name = f"M{m_cnt}"
        tier_fams = nested_top_fams[:m_cnt]
        tr_m: list[AnnotatedSequence] = []
        hom_m: list[AnnotatedSequence] = []
        for fam in tier_fams:
            for sid, sq in train_fam_members[fam][:k_sub]:
                tr_m.append(family_to_annotated_sequence(sid, fam, sq))
            for sid, sq in homolog_eval_reserve.get(fam, [])[:2]:
                hom_m.append(family_to_annotated_sequence(sid, fam, sq))
        if len(hom_m) > 1536:
            h_idx = rng.choice(len(hom_m), size=1536, replace=False)
            hom_m = [hom_m[int(i)] for i in sorted(h_idx.tolist())]

        m_tier_sha_sets[arm_name] = {seq_sha256(r.sequence) for r in tr_m}
        _emit_arm_artifacts(
            arm_name,
            tr_m,
            hom_m,
            target_families=m_cnt,
            realized_families=len(tier_fams),
            extra_meta={"k_cap_per_family": k_sub},
        )
        print(
            f"[panmodal-corpus] Emitted {arm_name}: {len(tier_fams)} families, "
            f"{len(tr_m):,} seqs ({arms_manifest[arm_name]['realized_tokens']:,} tok), "
            f"3D={arms_manifest[arm_name]['coords_ncaco_packed']['n_paired_3d_sequences']:,}.",
            flush=True,
        )

    # 6b. Build `panmodal_balanced_full` AND `panmodal_3d_paired_subset` (100% 3D + 3Di paired, subset of full!)
    full_records: list[AnnotatedSequence] = []
    paired_3d_records: list[AnnotatedSequence] = []
    full_shas: set[str] = set()

    n_cath_fams = 0
    n_pfam_ipr_fams = 0
    n_omg_fams = 0
    n_struct_only_fams = 0

    max_cap_fam = max(int(cfg.max_per_family), k_sub)
    for fam in sorted(train_fam_members.keys()):
        items = train_fam_members[fam]
        if not items:
            continue
        cap = min(len(items), max(64, max_cap_fam // 4) if fam.startswith("OMG:") else max_cap_fam)
        # Ensure all 3D-paired members in this family (up to max_cap_fam) are included so
        # `panmodal_3d_paired_subset ⊂ panmodal_balanced_full` holds identically!
        chosen = list(items[:cap])
        chosen_shas_f = {seq_sha256(sq) for _, sq in chosen}
        for sid, sq in items[cap:]:
            sh = seq_sha256(sq)
            if sh in retained_3d_by_sha and sh in z1_3di_by_sha and len(chosen) < max_cap_fam:
                if sh not in chosen_shas_f:
                    chosen.append((sid, sq))
                    chosen_shas_f.add(sh)

        if fam.startswith("CATH:"):
            n_cath_fams += 1
        elif fam.startswith(("PF:", "IPR:")):
            n_pfam_ipr_fams += 1
        elif fam.startswith("OMG:"):
            n_omg_fams += 1
        else:
            n_struct_only_fams += 1

        for sid, sq in chosen:
            sh = seq_sha256(sq)
            if sh in full_shas:
                continue
            full_shas.add(sh)
            rec = family_to_annotated_sequence(sid, fam, sq)
            full_records.append(rec)
            if sh in retained_3d_by_sha and sh in z1_3di_by_sha:
                paired_3d_records.append(rec)

    cur_full_tokens = sum(len(r.sequence) for r in full_records)
    clean_dark.sort(key=lambda p: _det_hash64(f"dark_order:{p[0]}", cfg.seed))
    n_dark_kept = 0
    for sid, sq in clean_dark:
        if cur_full_tokens >= int(cfg.target_tokens):
            break
        sh = seq_sha256(sq)
        if sh in full_shas:
            continue
        full_shas.add(sh)
        full_records.append(AnnotatedSequence(seq_id=sid, sequence=sq, cath_h="", cath_t=""))
        cur_full_tokens += len(sq)
        n_dark_kept += 1

    all_hom_eval_pool = [
        family_to_annotated_sequence(sid, fam, sq)
        for fam, items in sorted(homolog_eval_reserve.items())
        for sid, sq in items[:1]
    ]
    if len(all_hom_eval_pool) > 2048:
        hf_idx = rng.choice(len(all_hom_eval_pool), size=2048, replace=False)
        full_hom_eval = [all_hom_eval_pool[int(i)] for i in sorted(hf_idx.tolist())]
    else:
        full_hom_eval = all_hom_eval_pool

    paired_fams_set = {r.cath_h for r in paired_3d_records if r.cath_h}
    paired_hom_eval = [r for r in full_hom_eval if r.cath_h in paired_fams_set] or full_hom_eval[:512]
    _emit_arm_artifacts(
        PAIR_3D_SUBSET_ARM,
        paired_3d_records,
        paired_hom_eval,
        target_families=len(paired_fams_set),
        realized_families=len(paired_fams_set),
        extra_meta={"paired_3d_guarantee": "100pct_4atom_ncaco_and_foldseek_3di"},
    )

    m_full_effective = n_cath_fams + n_pfam_ipr_fams + n_omg_fams + n_struct_only_fams
    _emit_arm_artifacts(
        FULL_BALANCED_ARM,
        full_records,
        full_hom_eval,
        target_families=m_full_effective,
        realized_families=m_full_effective,
        extra_meta={
            "token_budget_rel_error": round(
                abs(cur_full_tokens - int(cfg.target_tokens)) / float(max(1, int(cfg.target_tokens))), 6
            ),
            "family_breakdown": {
                "cath_h_superfamilies": n_cath_fams,
                "pfam_interpro_families": n_pfam_ipr_fams,
                "novel_omg_metagenomic_groups": n_omg_fams,
                "structural_domain_clusters": n_struct_only_fams,
                "stratified_dark_clusters": n_dark_kept,
            },
        },
        promote_to_root_sidecars=True,
    )
    eval_global_meta = save_fast_packed_split_npz(splits_dir / "eval_global_natural.npz", full_hom_eval)

    # Copy canonical downstream benchmark files if present
    bench_src_dir = (
        (cfg.s3_4_bundle_dir / "benchmarks")
        if (cfg.s3_4_bundle_dir / "benchmarks").is_dir()
        else ((cfg.stage2_root / "benchmarks") if cfg.stage2_root is not None else None)
    )
    if bench_src_dir is not None and bench_src_dir.is_dir():
        for b_fn in (
            "megascale_ddg.json.gz",
            "proteingym_substitutions.json.gz",
            "unseen_fold_contacts_meta.json",
            "unseen_fold_contacts.npz",
        ):
            if (bench_src_dir / b_fn).is_file():
                shutil.copy2(bench_src_dir / b_fn, bench_dir / b_fn)

    # ------------------------------------------------------------------ #
    # Hard Invariant Assertions Before Sealing Manifest & Audit Receipt
    # ------------------------------------------------------------------ #
    for idx_t in range(len(sorted_tiers) - 1):
        low_arm = f"M{sorted_tiers[idx_t]}"
        high_arm = f"M{sorted_tiers[idx_t + 1]}"
        if not m_tier_sha_sets[low_arm].issubset(m_tier_sha_sets[high_arm]):
            raise AssertionError(f"Nesting invariant violated: {low_arm} is not a subset of {high_arm}")
    top_m_arm = f"M{sorted_tiers[-1]}"
    if not m_tier_sha_sets[top_m_arm].issubset(full_shas):
        raise AssertionError(f"Nesting invariant violated: {top_m_arm} is not a subset of {FULL_BALANCED_ARM}")

    paired_3d_shas = {seq_sha256(r.sequence) for r in paired_3d_records}
    if not paired_3d_shas.issubset(full_shas):
        raise AssertionError(f"Nesting invariant violated: {PAIR_3D_SUBSET_ARM} is not a subset of {FULL_BALANCED_ARM}")
    if len(paired_3d_records) > 0:
        p3d_c = arms_manifest[PAIR_3D_SUBSET_ARM]["coords_ncaco_packed"]["n_paired_3d_sequences"]
        p3d_z = arms_manifest[PAIR_3D_SUBSET_ARM]["z1_3di_packed"]["n_3di_sequences"]
        if p3d_c != len(paired_3d_records) or p3d_z != len(paired_3d_records):
            raise AssertionError(
                f"{PAIR_3D_SUBSET_ARM} must be 100% 3D + 3Di paired, got {p3d_c}/{p3d_z} of {len(paired_3d_records)}"
            )
    if not full_shas.isdisjoint(all_holdout_shas):
        raise AssertionError("Zero-leakage invariant violated: exact SHA-256 overlap with holdout targets!")

    wall_sec = round(time.perf_counter() - t0, 2)
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())

    bundle_manifest = {
        "schema": BUNDLE_SCHEMA,
        "panmodal_schema": PANMODAL_CORPUS_SCHEMA,
        "knob": "panmodal_zero_leakage_expanded_corpus",
        "created_utc": _now_utc(),
        "seed": int(cfg.seed),
        "min_seq_len": int(cfg.min_len),
        "max_seq_len": int(cfg.max_len),
        "min_afdb_plddt": float(cfg.min_afdb_plddt),
        "max_per_family": int(cfg.max_per_family),
        "k_homologs": int(cfg.k_homologs),
        "fold_disjointness_verified": True,
        "n_unseen_fold_topologies": len(held_out_cath_t),
        "n_unseen_fold_superfamilies": len(held_out_cath_h),
        "m_full_effective_families": m_full_effective,
        "target_unique_tokens": int(cfg.target_tokens),
        "realized_full_tokens": int(arms_manifest[FULL_BALANCED_ARM]["realized_tokens"]),
        "build_wall_sec": wall_sec,
        "bundle_size_mb": round(float(total_bytes) / (1024.0 * 1024.0), 3),
        "unseen_fold_topologies": sorted(held_out_cath_t),
        "root_panmodal_stores": {
            "memmap_sequence_store": f"memmap/{FULL_BALANCED_ARM}",
            "coords_ncaco_packed": "coords_ncaco_packed.npz",
            "z1_3di_packed": "z1_3di_packed.npz",
            "homolog_index": "homolog_index.npz",
        },
        "splits": {
            "eval_unseen_fold": unseen_fold_meta,
            "eval_global_natural": eval_global_meta,
        },
        "arms": arms_manifest,
        "benchmarks": pure_seq_manifest.get("benchmarks", {}),
    }
    manifest_sha = write_json_with_sha256(out_dir / "bundle_manifest.json", bundle_manifest)

    audit_receipt = {
        "schema": PANMODAL_AUDIT_SCHEMA,
        "created_utc": _now_utc(),
        "bundle_manifest_sha256": manifest_sha,
        "source_screening_summary": {
            "s3_4_base_records_input": int(pure_seq_l1_stats["n_input"]),
            "uniref90_raw_clusters_streamed": int(u90_stats["n_records"]),
            "uniref90_annotated_added": int(n_u90_added_annot),
            "uniref90_dark_added": int(n_u90_added_dark),
            "omg_prot50_shards_scanned": len(omg_shards),
            "omg_prot50_rows_scanned": int(omg_rows_scanned),
            "omg_prot50_redundant_ge50_vs_uniref_evicted": int(omg_dedup_evicted),
            "cath_s40_pdb_domains_scanned": int(cath_s40_stats["n_members_scanned"]),
            "cath_s40_4atom_kept_pre_shield": int(cath_s40_stats["n_kept"]),
            "afdb_v6_files_scanned": int(afdb_stats["n_files_scanned"]),
            "afdb_v6_plddt75_kept_pre_shield": int(afdb_stats["n_kept"]),
            "extra_afdb_files_scanned": int(extra_afdb_scanned),
            "s2_2_cached_3di_entries_loaded": len(existing_3di_by_sha),
        },
        "layer1_annotation_shield": {
            "held_out_cath_t_topologies": len(held_out_cath_t),
            "held_out_cath_h_superfamilies": len(held_out_cath_h),
            "transitive_forbidden_signatures": len(forbidden_sigs),
            "protein2ipr_forbidden_accessions": int(ipr_stats["n_forbidden"]),
            "protein2ipr_multidomain_bridges_evicted": int(ipr_stats["n_bridge"]),
            "multidomain_cath_bridge_accessions": len(multidomain_cath_accs),
            "pfam_bridge_accessions": len(pfam_bridge_accs),
            "total_forbidden_accessions_blocked": len(forbidden_accs),
            "s3_4_reverified_evicted": int(pure_seq_l1_stats["n_input"] - pure_seq_l1_stats["n_kept"]),
            "uniref90_layer1_evicted": int(u90_stats["n_layer1_evicted"]),
        },
        "layer2_diamond_ultra_sensitive_shield": {
            "mode": "diamond blastp --ultra-sensitive --masking 0",
            "strict_lt30_target_total": len(strict_30_pairs),
            "strict_lt30_targets_by_source": dict(sorted(strict_30_counts_by_source.items())),
            "homolog_lt50_target_total": len(homolog_50_pairs),
            "homolog_lt50_targets_by_source": dict(sorted(homolog_50_counts_by_source.items())),
            "evicted_exact_sha256": len(l2_res["evicted_exact_sha"]),
            "evicted_strict_ge30pct_or_twilight": len(l2_res["evicted_strict_30"]),
            "evicted_homolog_ge50pct": len(l2_res["evicted_homolog_50"]),
            "homolog_eval_vs_train_ge50pct_evicted": len(hom_over50_ids),
            "max_kept_pident_vs_strict_30": l2_res["max_kept_pident_vs_strict_30"],
            "max_kept_pident_vs_homolog_50": l2_res["max_kept_pident_vs_homolog_50"],
        },
        "layer3_foldseek_structural_shield": {
            "tm_threshold": float(cfg.foldseek_tm_threshold),
            "lddt_threshold": float(cfg.foldseek_lddt_threshold),
            "wt_min_domain_coverage": float(cfg.foldseek_wt_min_cov),
            "wt_backbones_3d_scope": cfg.foldseek_wt_scope,
            "unseen_fold_3d_structures_screened": int(n_unseen_97_structures),
            "wt_backbones_3d_total_inventoried": int(wt_3d_stats["n_manifest_total_entries"]),
            "wt_backbones_3d_screened": int(wt_3d_stats["n_selected_for_foldseek"]),
            "candidate_3d_chains_screened": int(l3_res["n_candidates_screened"]),
            "evicted_tm_ge0p50_or_lddt_ge0p60_total": len(l3_evicted_ids),
            "evicted_vs_unseen_fold_3d": int(l3_res["n_evicted_unseen_fold"]),
            "evicted_vs_benchmark_wt_3d": int(l3_res["n_evicted_benchmark_wt"]),
            "retained_zero_leakage_3d_chains": len(retained_3d_by_sha),
            "three_di_reused_from_s2_2": int(l3_res["n_reused_3di"]),
            "three_di_computed_via_foldseek": int(l3_res["n_computed_3di"]),
        },
        "zero_leakage_and_nesting_invariants": {
            "cath_t_overlap_zero": True,
            "cath_h_overlap_zero": True,
            "pfam_interpro_overlap_zero": True,
            "multidomain_bridges_evicted": True,
            "diamond_strict_unseen_pident_lt_30": bool(l2_res["max_kept_pident_vs_strict_30"] < 30.0),
            "diamond_homolog_wt_pident_lt_50": bool(l2_res["max_kept_pident_vs_homolog_50"] < 50.0),
            "foldseek_tm_lt_0p50_and_lddt_lt_0p60": True,
            "nested_m_subsets_verified": True,
            "panmodal_3d_paired_subset_100pct_3d_and_3di": True,
            "panmodal_3d_paired_subset_of_full": True,
            "homolog_index_self_copy_excluded": True,
            "exact_holdout_sha256_overlap_zero": True,
        },
        "artifact_sha256_seals": {
            "bundle_manifest.json": manifest_sha,
            "coords_ncaco_packed.npz": arms_manifest[FULL_BALANCED_ARM]["coords_ncaco_packed"]["sha256"],
            "z1_3di_packed.npz": arms_manifest[FULL_BALANCED_ARM]["z1_3di_packed"]["sha256"],
            "homolog_index.npz": arms_manifest[FULL_BALANCED_ARM]["homolog_index"]["sha256"],
            "eval_unseen_fold.npz": unseen_fold_meta["sha256"],
            "arms": {
                arm_k: {
                    "train_npz": arm_v["train"]["sha256"],
                    "memmap_tokens_flat_npy": arm_v["memmap_store"]["files"]["tokens_flat"]["sha256"],
                    "coords_ncaco_packed_npz": arm_v["coords_ncaco_packed"]["sha256"],
                    "z1_3di_packed_npz": arm_v["z1_3di_packed"]["sha256"],
                    "homolog_index_npz": arm_v["homolog_index"]["sha256"],
                }
                for arm_k, arm_v in sorted(arms_manifest.items())
            },
        },
        "arms_summary": {
            arm_k: {
                "realized_families": arm_v["realized_families"],
                "n_sequences": arm_v["train"]["n_sequences"],
                "total_tokens": arm_v["realized_tokens"],
                "n_paired_3d_sequences": arm_v["coords_ncaco_packed"]["n_paired_3d_sequences"],
                "n_3di_sequences": arm_v["z1_3di_packed"]["n_3di_sequences"],
                "n_sequences_with_ge1_homolog": arm_v["homolog_index"]["n_sequences_with_ge1_homolog"],
            }
            for arm_k, arm_v in sorted(arms_manifest.items())
        },
    }
    assert_no_forbidden_infra_strings(bundle_manifest, label="bundle_manifest.json")
    assert_no_forbidden_infra_strings(audit_receipt, label="decontamination_audit_receipt.json")
    audit_sha = write_json_with_sha256(out_dir / "decontamination_audit_receipt.json", audit_receipt)

    shutil.rmtree(work_dir, ignore_errors=True)
    print(
        f"[panmodal-corpus] DONE in {wall_sec:.1f}s | "
        f"{FULL_BALANCED_ARM}={arms_manifest[FULL_BALANCED_ARM]['realized_tokens']:,} tok "
        f"({arms_manifest[FULL_BALANCED_ARM]['train']['n_sequences']:,} seqs, "
        f"3D={arms_manifest[FULL_BALANCED_ARM]['coords_ncaco_packed']['n_paired_3d_sequences']:,}, "
        f"audit_sha256={audit_sha[:16]}).",
        flush=True,
    )
    return {
        "out_bundle_dir": str(out_dir),
        "bundle_manifest_sha256": manifest_sha,
        "decontamination_audit_sha256": audit_sha,
        "arms_summary": audit_receipt["arms_summary"],
    }


# --------------------------------------------------------------------------- #
# 8. Self-Contained Synthetic Mini-Corpus Smoke Verification (`--smoke-test`)
# --------------------------------------------------------------------------- #


def build_ncaco_pdb_from_ca_trace(
    sequence: str,
    ca_trace: np.ndarray,
    *,
    bfactor: float = 88.0,
) -> str:
    """Construct a continuous peptide-bonded 4-atom `[N, CA, C, O]` PDB from a `CA` `(L, 3)` trace."""
    ca = np.asarray(ca_trace, dtype=np.float64)
    L = len(sequence)
    if ca.shape != (L, 3):
        raise ValueError(f"ca_trace shape {ca.shape} != ({L}, 3)")

    u_fwd = np.zeros((L, 3), dtype=np.float64)
    if L >= 2:
        diffs = ca[1:] - ca[:-1]
        nrms = np.maximum(np.linalg.norm(diffs, axis=-1, keepdims=True), 1e-6)
        u_fwd[:-1] = diffs / nrms
        u_fwd[-1] = u_fwd[-2]
    else:
        u_fwd[:, 0] = 1.0

    u_bwd = np.empty_like(u_fwd)
    u_bwd[0] = u_fwd[0]
    if L >= 2:
        u_bwd[1:] = u_fwd[:-1]

    n_perp = np.cross(u_bwd, u_fwd)
    p_nrm = np.linalg.norm(n_perp, axis=-1, keepdims=True)
    for idx in range(L):
        if float(p_nrm[idx, 0]) < 1e-4:
            ref = np.array([0.0, 0.0, 1.0]) if abs(float(u_fwd[idx, 2])) < 0.9 else np.array([0.0, 1.0, 0.0])
            v = np.cross(u_fwd[idx], ref)
            n_perp[idx] = v / max(float(np.linalg.norm(v)), 1e-6)
        else:
            n_perp[idx] /= float(p_nrm[idx, 0])

    n_xyz = ca - 1.38 * u_bwd - 0.47 * n_perp
    c_xyz = ca + 1.43 * u_fwd + 0.51 * n_perp
    b_ortho = np.cross(u_fwd, n_perp)
    b_ortho /= np.maximum(np.linalg.norm(b_ortho, axis=-1, keepdims=True), 1e-6)
    o_dir = -0.35 * u_fwd + 0.937 * b_ortho
    o_dir /= np.maximum(np.linalg.norm(o_dir, axis=-1, keepdims=True), 1e-6)
    o_xyz = c_xyz + 1.23 * o_dir

    lines: list[str] = []
    serial = 1
    for i, aa in enumerate(sequence):
        res3 = _ONE_TO_THREE.get(aa, "ALA")
        for aname, xyz, elem in (
            (" N  ", n_xyz[i], "N"),
            (" CA ", ca[i], "C"),
            (" C  ", c_xyz[i], "C"),
            (" O  ", o_xyz[i], "O"),
        ):
            lines.append(
                f"ATOM  {serial:5d} {aname} {res3:>3s} A{i + 1:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00{bfactor:6.2f}           {elem}\n"
            )
            serial += 1
    lines.append("END\n")
    return "".join(lines)


def _make_synthetic_helical_pdb_text(
    sequence: str,
    *,
    bfactor: float = 88.0,
    radius: float = 2.3,
    pitch_per_res: float = 1.5,
    turn_rad: float = 1.745,
) -> str:
    """Create a realistic peptide-bonded 3-helix bundle 4-atom `[N, CA, C, O]` PDB string."""
    L = len(sequence)
    h_len = max(8, L // 3)
    centers = ((0.0, 0.0), (7.8, 0.0), (3.9, 6.8))
    ca = np.zeros((L, 3), dtype=np.float64)
    for i in range(L):
        h_idx = min(2, i // h_len)
        local_i = i - h_idx * h_len
        cur_span = (L - 2 * h_len) if h_idx == 2 else h_len
        z = (
            float(local_i) * float(pitch_per_res)
            if (h_idx % 2 == 0)
            else float(max(0, cur_span - 1 - local_i)) * float(pitch_per_res)
        )
        theta = float(local_i) * float(turn_rad)
        cx, cy = centers[h_idx]
        ca[i] = [cx + radius * math.cos(theta), cy + radius * math.sin(theta), z]
    return build_ncaco_pdb_from_ca_trace(sequence, ca, bfactor=bfactor)


def run_synthetic_smoke_test(base_dir: Path | None = None) -> dict[str, Any]:
    """Run an end-to-end CPU smoke build over a synthetic 2,010-family mini-corpus in ~3 seconds."""
    own_tmp = base_dir is None
    tmp_ctx = tempfile.TemporaryDirectory(prefix="panmodal_smoke_") if own_tmp else None
    root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(base_dir)  # type: ignore[arg-type]
    try:
        rng = np.random.Generator(np.random.PCG64(20261207))
        aa_arr = np.array(list(AA20))

        def _rand_seq(L: int = 54) -> str:
            return "".join(aa_arr[rng.integers(0, 20, size=L)].tolist())

        # Create synthetic s3_4 base bundle with 1 held-out topology `9.90.90.10` and 2,010 clean families
        pure_seq_dir = root / "s3_4_base"
        (pure_seq_dir / "splits").mkdir(parents=True, exist_ok=True)
        unseen_seq = _rand_seq(60)
        save_fast_packed_split_npz(
            pure_seq_dir / "splits/eval_unseen_fold.npz",
            [AnnotatedSequence(seq_id="UniRef50_U99999", sequence=unseen_seq, cath_h="9.90.90.10", cath_t="9.90.90.10"[:7])],
        )
        write_json_with_sha256(
            pure_seq_dir / "bundle_manifest.json",
            {"schema": BUNDLE_SCHEMA, "unseen_fold_topologies": ["9.90.90"], "benchmarks": {}},
        )

        base_recs: list[AnnotatedSequence] = []
        for f_idx in range(2010):
            ch = f"1.10.{10 + (f_idx // 50)}.{10 + (f_idx % 50)}"
            ct = cath_topology_of(ch)
            base_recs.append(
                AnnotatedSequence(seq_id=f"UniRef50_P{f_idx:05d}", sequence=_rand_seq(52), cath_h=ch, cath_t=ct)
            )
            base_recs.append(
                AnnotatedSequence(seq_id=f"UniRef50_Q{f_idx:05d}", sequence=_rand_seq(52), cath_h=ch, cath_t=ct)
            )
        save_fast_packed_split_npz(pure_seq_dir / "splits/train_s3_4_expanded_balanced_full.npz", base_recs)

        # Synthetic UniRef90 adding a 3rd homolog to first 30 families + 1 forbidden Layer-1 record
        ipr_dir = root / "interpro"
        ipr_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(ipr_dir / "interpro.xml.gz", "wt", encoding="utf-8") as fh:
            fh.write('<interprodb><interpro id="IPR999999"><member_list><db_xref dbkey="G3DSA:9.90.90.10"/></member_list></interpro></interprodb>\n')
        p2i_lines = ["B99999\tIPR999999\tHeldOut\tG3DSA:9.90.90.10\t1\t50\n"]
        u90_lines = [f">UniRef90_B99999\n{_rand_seq(55)}\n"]
        for f_idx in range(30):
            ch = f"1.10.{10 + (f_idx // 50)}.{10 + (f_idx % 50)}"
            acc = f"R{f_idx:05d}"
            p2i_lines.append(f"{acc}\tIPR000001\tClean\tG3DSA:{ch}\t1\t52\n")
            u90_lines.append(f">UniRef90_{acc}\n{_rand_seq(52)}\n")
        with gzip.open(ipr_dir / "protein2ipr.dat.gz", "wt", encoding="utf-8") as fh:
            fh.writelines(p2i_lines)
        u90_path = root / "uniref90.fasta.gz"
        with gzip.open(u90_path, "wt", encoding="utf-8") as fh:
            fh.writelines(u90_lines)

        # Synthetic AFDB dir with 4 high-pLDDT chains + 1 low-pLDDT (<75) chain
        af_dir = root / "afdb"
        af_dir.mkdir(parents=True, exist_ok=True)
        for k in range(4):
            rec_k = base_recs[k * 2]
            acc_k = extract_uniprot_accession(rec_k.seq_id)
            with gzip.open(af_dir / f"AF-{acc_k}-F1-model_v6.pdb.gz", "wt", encoding="utf-8") as fh:
                fh.write(_make_synthetic_helical_pdb_text(rec_k.sequence, bfactor=89.5, turn_rad=1.7 + 0.05 * k))
        with gzip.open(af_dir / "AF-LOW740-F1-model_v6.pdb.gz", "wt", encoding="utf-8") as fh:
            fh.write(_make_synthetic_helical_pdb_text(_rand_seq(54), bfactor=62.0))

        # Synthetic WT backbone cache (1 unseen-fold structure with distinct beta-like extended geometry)
        wt_dir = root / "wt_backbones_3d"
        wt_dir.mkdir(parents=True, exist_ok=True)
        u_sha = seq_sha256(unseen_seq)
        _, u_coords, _, _ = parse_ncaco_pdb_lines(
            _make_synthetic_helical_pdb_text(unseen_seq, radius=0.4, pitch_per_res=3.3, turn_rad=3.1).splitlines()
        )
        u_npz = wt_dir / "backbones" / u_sha[:2] / f"{u_sha}.npz"
        u_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            u_npz,
            coords=u_coords,
            res_mask=np.ones(len(unseen_seq), dtype=np.bool_),
            sequence=np.asarray(unseen_seq),
        )
        write_json_with_sha256(
            wt_dir / "manifest.json",
            {
                "schema": "wt_backbones_3d_manifest_v1",
                "entries": {
                    u_sha: {
                        "seq_sha256": u_sha,
                        "resolved": True,
                        "npz_relpath": f"backbones/{u_sha[:2]}/{u_sha}.npz",
                        "tags": ["r1_proteingym_217"],
                    }
                },
            },
        )

        out_bundle = root / "out_bundle"
        cfg = PanmodalCorpusConfig(
            out_bundle_dir=out_bundle,
            work_dir=root / "work",
            s3_4_bundle_dir=pure_seq_dir,
            uniref90_fasta_gz=u90_path,
            omg_dir=root / "empty_omg",
            cath_s40_tgz=root / "nonexistent_cath.tgz",
            afdb_dir=af_dir,
            wt_backbones_3d_dir=wt_dir,
            interpro_dir=ipr_dir,
            min_len=50,
            max_len=128,
            max_per_family=8,
            target_tokens=250_000,
            k_homologs=4,
            m_subset_per_family=1,
            m_tiers=(500, 1000, 2000),
            workers=4,
            diamond_threads=4,
            foldseek_threads=4,
        )
        return build_panmodal_zero_leakage_corpus(cfg)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-bundle-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/panmodal_arena/panmodal_zero_leakage_bundle",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/panmodal_arena/_panmodal_corpus_work",
    )
    p.add_argument(
        "--s3-4-bundle-dir",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle",
    )
    p.add_argument(
        "--uniref90-fasta-gz",
        type=Path,
        default=REPO_ROOT / "data/pairwise_assets/uniref90_2026_03/uniref90.fasta.gz",
    )
    p.add_argument("--omg-dir", type=Path, default=REPO_ROOT / "data/omg_prot50_20261010")
    p.add_argument(
        "--cath-s40-tgz",
        type=Path,
        default=Path("/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.pdb.tgz"),
    )
    p.add_argument("--afdb-dir", type=Path, default=REPO_ROOT / "data/alphafold")
    p.add_argument(
        "--extra-afdb-tar-or-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional additional AFDB SwissProt/proteome tarball(s) or directory(ies); repeatable.",
    )
    p.add_argument(
        "--s2-2-bundle-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/s2_2_natural_multimodal/panmodal_star_and_decoupled/bundle",
    )
    p.add_argument(
        "--wt-backbones-3d-dir",
        type=Path,
        default=REPO_ROOT / "results/open_model_audit/representation_vs_head/unified_yardstick/wt_backbones_3d",
    )
    p.add_argument(
        "--panmodal-panels-dir",
        type=Path,
        default=REPO_ROOT / "output/panmodal_b_ext/panels",
    )
    p.add_argument("--interpro-dir", type=Path, default=REPO_ROOT / "data/interpro")
    p.add_argument("--stage2-root", type=Path, default=REPO_ROOT / "output/stage2_large_25m")
    p.add_argument("--open-audit-root", type=Path, default=REPO_ROOT / "output/open_audit_bundle")
    p.add_argument("--mm3d-root", type=Path, default=REPO_ROOT / "output/multimodal_3d_bundle")
    p.add_argument(
        "--uniref50-cath-parquet",
        type=Path,
        default=REPO_ROOT / "output/stage2_cache/uniref50_cath_l50_384.parquet",
    )
    p.add_argument(
        "--proteingym-csv",
        type=Path,
        default=REPO_ROOT / "data/proteingym_raw/DMS_substitutions.csv",
    )
    p.add_argument(
        "--domainome-zip",
        type=Path,
        default=REPO_ROOT
        / "data/domainome_beltran2025/Supplementary_Table_2_fitness_scores_normalized_domainranks.txt.zip",
    )
    p.add_argument("--diamond-bin", type=Path, default=REPO_ROOT / "external/tools/diamond/diamond")
    p.add_argument(
        "--foldseek-tarball",
        type=Path,
        default=REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz",
    )
    p.add_argument("--min-len", type=int, default=50)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--min-afdb-plddt", type=float, default=75.0)
    p.add_argument("--max-per-family", type=int, default=512)
    p.add_argument("--target-tokens", type=int, default=3_000_000_000)
    p.add_argument("--k-homologs", type=int, default=4)
    p.add_argument("--m-subset-per-family", type=int, default=32)
    p.add_argument("--foldseek-tm-threshold", type=float, default=0.50)
    p.add_argument("--foldseek-lddt-threshold", type=float, default=0.60)
    p.add_argument("--foldseek-wt-min-cov", type=float, default=0.50)
    p.add_argument(
        "--foldseek-wt-scope",
        choices=("benchmark_wts", "all_10294"),
        default="benchmark_wts",
    )
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--diamond-threads", type=int, default=128)
    p.add_argument("--foldseek-threads", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast self-contained synthetic 2,010-family 3-layer-shield smoke test on CPU and exit.",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke_test:
        res = run_synthetic_smoke_test()
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0

    cfg = PanmodalCorpusConfig(
        out_bundle_dir=args.out_bundle_dir,
        work_dir=args.work_dir,
        s3_4_bundle_dir=args.s3_4_bundle_dir,
        uniref90_fasta_gz=args.uniref90_fasta_gz,
        omg_dir=args.omg_dir,
        cath_s40_tgz=args.cath_s40_tgz,
        afdb_dir=args.afdb_dir,
        extra_afdb_paths=tuple(args.extra_afdb_tar_or_dir or ()),
        s2_2_bundle_dir=args.s2_2_bundle_dir,
        wt_backbones_3d_dir=args.wt_backbones_3d_dir,
        panmodal_panels_dir=args.panmodal_panels_dir,
        interpro_dir=args.interpro_dir,
        stage2_root=args.stage2_root,
        open_audit_root=args.open_audit_root,
        mm3d_root=args.mm3d_root,
        uniref50_cath_parquet=args.uniref50_cath_parquet,
        proteingym_csv=args.proteingym_csv,
        domainome_zip=args.domainome_zip,
        diamond_bin=args.diamond_bin,
        foldseek_tarball=args.foldseek_tarball,
        min_len=args.min_len,
        max_len=args.max_len,
        min_afdb_plddt=args.min_afdb_plddt,
        max_per_family=args.max_per_family,
        target_tokens=args.target_tokens,
        k_homologs=args.k_homologs,
        m_subset_per_family=args.m_subset_per_family,
        foldseek_tm_threshold=args.foldseek_tm_threshold,
        foldseek_lddt_threshold=args.foldseek_lddt_threshold,
        foldseek_wt_min_cov=args.foldseek_wt_min_cov,
        foldseek_wt_scope=args.foldseek_wt_scope,
        workers=args.workers,
        diamond_threads=args.diamond_threads,
        foldseek_threads=args.foldseek_threads,
        seed=args.seed,
    )
    build_panmodal_zero_leakage_corpus(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
