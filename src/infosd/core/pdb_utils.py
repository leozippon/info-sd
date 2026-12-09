"""Standalone PDB backbone, FASTA/MSA, and hidden-block projection utilities for InfoSD."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ATOM_INDEX: dict[str, int] = {"N": 0, "CA": 1, "C": 2, "O": 3}
AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}
FEATURE_BLOCKS: tuple[str, ...] = ("middle_mean", "middle_last", "final_mean", "final_last")
PROJECTION_DIM: int = 256
PROJECTION_SEED: int = 20260923
MIN_MSA_COVERAGE: float = 0.5
REFERENCE_SCHEMA: str = "family-reference-structures-v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("ascii")).hexdigest()


def _open_text_maybe_gz(path: Path):
    p = Path(path)
    if p.name.endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    return p.open("r", encoding="utf-8", errors="replace")


def backbone_npz_relpath(digest: str) -> Path:
    d = digest.strip().lower()
    return Path("by_sha256") / d[:2] / f"{d}.npz"


def parse_pdb_backbone_lines(
    lines: Iterable[str],
    chain: str | None = None,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Parse exact ``(sequence, coords[L,4,3], bfactor_or_plddt[L])`` from PDB text lines."""
    res_order: list[tuple[str, str, str]] = []
    res_aa: dict[tuple[str, str, str], str] = {}
    res_atoms: dict[tuple[str, str, str], dict[str, tuple[float, float, float]]] = {}
    res_bfac: dict[tuple[str, str, str], float] = {}
    target_chain = chain

    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  "):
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
            res_aa[res_key] = AA3_TO_1.get(line[17:20].strip(), "X")
            res_atoms[res_key] = {}
        if atom_name not in res_atoms[res_key]:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            res_atoms[res_key][atom_name] = (x, y, z)
            if atom_name == "CA":
                try:
                    res_bfac[res_key] = float(line[60:66])
                except ValueError:
                    res_bfac[res_key] = float("nan")

    n_res = len(res_order)
    coords = np.full((n_res, 4, 3), np.nan, dtype=np.float32)
    plddt = np.full(n_res, np.nan, dtype=np.float32)
    seq_chars: list[str] = []
    for i, rk in enumerate(res_order):
        seq_chars.append(res_aa[rk])
        atoms = res_atoms[rk]
        for aname, aidx in ATOM_INDEX.items():
            if aname in atoms:
                coords[i, aidx] = atoms[aname]
        if rk in res_bfac:
            plddt[i] = res_bfac[rk]
    return "".join(seq_chars), coords, plddt


def parse_pdb_backbone(path: Path, chain: str | None = None) -> tuple[str, np.ndarray, np.ndarray]:
    """Parse exact ``(sequence, coords[L,4,3], plddt[L])`` from model 1 of a PDB / ``.pdb.gz`` file."""
    with _open_text_maybe_gz(path) as handle:
        return parse_pdb_backbone_lines(handle, chain=chain)


def load_backbone_npz(cache_dir: Path, seq_or_sha: str) -> dict[str, Any]:
    """Load a cached 3D backbone by raw sequence or 64-hex SHA-256 digest."""
    key = seq_or_sha.strip()
    digest = key.lower() if len(key) == 64 and all(c in "0123456789abcdef" for c in key.lower()) else _seq_sha256(key)
    path = Path(cache_dir) / backbone_npz_relpath(digest)
    if not path.is_file():
        raise FileNotFoundError(f"Backbone {digest} not found in {cache_dir}")
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, Any] = {
            "seq_sha256": digest,
            "sequence": str(data["sequence"].item()),
            "coords": np.asarray(data["coords"], dtype=np.float32),
            "res_mask": np.asarray(data["res_mask"], dtype=np.bool_),
            "ca_mask": np.asarray(data["ca_mask"], dtype=np.bool_),
            "plddt": np.asarray(data["plddt"], dtype=np.float32),
            "source_kind": str(data["source_kind"].item()),
            "source_path": str(data["source_path"].item()),
        }
        if "dplm2_struct_tokens" in data:
            out["dplm2_struct_tokens"] = np.asarray(data["dplm2_struct_tokens"], dtype=np.int32)
        if "dplm2_lfq_bits" in data:
            out["dplm2_lfq_bits"] = np.asarray(data["dplm2_lfq_bits"], dtype=np.int8)
    return out


def read_fasta(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, list[str]]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            entries.append((line[1:].strip(), []))
        elif line.strip():
            entries[-1][1].append(line.strip())
    return [(name, "".join(parts)) for name, parts in entries]


def load_msa(msa_dir: Path, domain: str, length: int, option: str = "--msa-dir") -> list[str]:
    path = Path(msa_dir) / f"{domain}.pdb.fasta"
    if not path.is_file():
        raise FileNotFoundError(f"Missing MSA asset ({option}): {path}")
    rows = [seq for _, seq in read_fasta(path)]
    bad = [i for i, row in enumerate(rows) if len(row) != length]
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows do not have {length} columns")
    return rows


def load_reference_manifest(path: Path) -> dict[str, Any]:
    p = Path(path)
    manifest = json.loads(p.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != REFERENCE_SCHEMA:
        raise ValueError(f"{p}: not a {REFERENCE_SCHEMA} manifest")
    for domain, entry in manifest["domains"].items():
        pdb = p.parent / entry["pdb"]
        if _sha256_file(pdb) != entry["pdb_sha256"]:
            raise ValueError(f"reference structure for {domain} does not match its recorded hash")
    return manifest


def max_msa_identity(sequence: str, msa: Sequence[str]) -> float:
    query = np.frombuffer(sequence.upper().encode("ascii"), dtype=np.uint8)
    best = 0.0
    for row in msa:
        codes = np.frombuffer(row.upper().encode("ascii"), dtype=np.uint8)
        aligned = codes != ord("-")
        n = int(aligned.sum())
        if n < MIN_MSA_COVERAGE * len(sequence):
            continue
        best = max(best, 100.0 * float(np.sum((codes == query) & aligned)) / n)
    return best


def projection_matrices(
    width: int,
    *,
    dim: int = PROJECTION_DIM,
    seed: int = PROJECTION_SEED,
) -> list[np.ndarray]:
    if width < 1 or dim < 1:
        raise ValueError("projection needs a positive width and target dimension")
    return [
        np.random.default_rng(seed + index).normal(0, 1 / np.sqrt(dim), size=(width, dim)).astype(np.float32)
        for index in range(len(FEATURE_BLOCKS))
    ]


def project_four_blocks(
    raw_blocks: np.ndarray,
    *,
    dim: int = PROJECTION_DIM,
    seed: int = PROJECTION_SEED,
) -> np.ndarray:
    arr = np.asarray(raw_blocks, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != len(FEATURE_BLOCKS):
        raise ValueError(f"Expected raw_blocks shape (N, {len(FEATURE_BLOCKS)}, H), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values in raw hidden-state blocks")
    mats = projection_matrices(arr.shape[2], dim=dim, seed=seed)
    projected = [arr[:, idx, :] @ mat for idx, mat in enumerate(mats)]
    out = np.concatenate(projected, axis=1).astype(np.float32, copy=False)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values after Gaussian projection")
    return out
