"""Zero-leakage streaming pan-modal megacorpus storage guards, binary memmap shards, and stratified 3D+sequence DDP sampler."""
from __future__ import annotations

from array import array
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
    from torch.utils.data import Sampler as _TorchSampler
except ImportError:  # pragma: no cover - lightweight storage hub nodes without PyTorch
    torch = None  # type: ignore[assignment]

    class _TorchDataset:  # type: ignore[no-redef]
        def __class_getitem__(cls, _item: Any) -> Any:
            return cls

    class _TorchSampler:  # type: ignore[no-redef]
        def __class_getitem__(cls, _item: Any) -> Any:
            return cls

from ..core.io import write_json_with_sha256
from ..supply_demand.corpus import (
    CATH_H_RE,
    THREE_TO_ONE,
    cath_topology_of,
    sha256_file,
)
from ..supply_demand.spec import AA20, AA_TO_ID, assert_no_forbidden_infra_strings
from .epoch_shard_plan import SEQUENCE_COMPONENTS, STRUCTURE_COMPONENT
from .spec import PAD_AA_ID

MEGACORPUS_SEQ_SHARD_SCHEMA: str = "panmodal_megacorpus_seq_shard"
MEGACORPUS_STRUCT3D_SHARD_SCHEMA: str = "panmodal_megacorpus_struct3d_shard"
MEGACORPUS_SHIELD_MANIFEST_SCHEMA: str = "panmodal_megacorpus_shield_manifest"
MEGACORPUS_PROGRESS_SCHEMA: str = "panmodal_megacorpus_build_progress"

ATOM_ORDER: tuple[str, str, str, str] = ("N", "CA", "C", "O")
# Per-chain confidence (`mean_plddt.bin`): a predicted chain carries its mean pLDDT, or NaN (null) when its source
# has no per-entry value; an experimental chain always carries NaN, because it has no pLDDT and B-factors are not
# confidences. Each 3D shard manifest records `structure_kind` and `n_chains_confidence_null`.
STRUCTURE_KINDS: tuple[str, str] = ("experimental", "predicted")
# What a sequence source's records are with respect to its own clustering (recorded in shard manifests)
SOURCE_RECORD_KINDS: tuple[str, str] = ("cluster_representatives", "cluster_members")
EXPERIMENTAL_PLDDT_PROVENANCE: str = "experimental_structure"
# 3D shards sealed before `structure_kind` was recorded: these PDB/CATH sources hold a placeholder (Foldseek DBs) or
# crystallographic B-factors (CATH S40 PDB files) in `mean_plddt.bin`, which readers never expose.
LEGACY_EXPERIMENTAL_SOURCE_TAG_PREFIXES: tuple[str, ...] = ("foldseek_pdb100", "foldseek_cath50", "cath_s40")


def struct3d_structure_kind(manifest: Mapping[str, Any]) -> str:
    """`experimental` or `predicted` for a 3D shard manifest; legacy shards are classified by source tag."""
    kind = manifest.get("structure_kind")
    if kind is None:
        tag = str(manifest.get("source_tag", ""))
        return "experimental" if tag.startswith(LEGACY_EXPERIMENTAL_SOURCE_TAG_PREFIXES) else "predicted"
    if kind not in STRUCTURE_KINDS:
        raise ValueError(f"3D shard {manifest.get('shard_id')!r} has unknown structure_kind {kind!r}")
    return str(kind)
ATOM_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(ATOM_ORDER)}
AA20_BYTES: bytes = b"ACDEFGHIKLMNPQRSTVWY"

EBI_AFDB_V6_BASE_URL: str = "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest"
FOLDSEEK_DATABASES_BASE_URL: str = "https://foldseek.steineggerlab.workers.dev"
FOLDSEEK_AFDB50_TAR_URL: str = f"{FOLDSEEK_DATABASES_BASE_URL}/afdb50.tar.gz"
FOLDSEEK_AFDB_SWISSPROT_TAR_URL: str = f"{FOLDSEEK_DATABASES_BASE_URL}/afdb_swissprot.tar.gz"
FOLDSEEK_AFDB_PROTEOME_TAR_URL: str = f"{FOLDSEEK_DATABASES_BASE_URL}/afdb_proteome.tar.gz"
AFDB_CLUSTER_V6_REPS_TSV_URL: str = (
    "https://steineggerlab.s3.amazonaws.com/afdb-cluster/v6/"
    "2-repId_isDark_nMem_repLen_avgLen_repPlddt_avgPlddt_LCAtaxId.tsv.gz"
)
ALPHAFOLD_CDN_PDB_V6_TEMPLATE: str = "https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v6.pdb"

UNIREF90_UNIPROT_HTTPS_URL: str = (
    "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref90/uniref90.fasta.gz"
)
UNIREF90_EBI_HTTPS_URL: str = (
    "https://ftp.ebi.ac.uk/pub/databases/uniprot/uniref/uniref90/uniref90.fasta.gz"
)
OMG_PROT50_HF_OFFICIAL_TEMPLATE: str = (
    "https://huggingface.co/datasets/tattabio/OMG_prot50/resolve/main/data/train-{shard_idx:05d}-of-00032.parquet"
)
OMG_PROT50_HF_MIRROR_TEMPLATE: str = (
    "https://hf-mirror.com/datasets/tattabio/OMG_prot50/resolve/main/data/train-{shard_idx:05d}-of-00032.parquet"
)
OMG_PROT50_NUM_SHARDS: int = 32

CANONICAL_EBI_AFDB_V6_UP_TARBALLS: tuple[str, ...] = (
    "UP000000429_85962_HELPY_v6.tar",
    "UP000000437_7955_DANRE_v6.tar",
    "UP000000535_242231_NEIG1_v6.tar",
    "UP000000559_237561_CANAL_v6.tar",
    "UP000000579_71421_HAEIN_v6.tar",
    "UP000000586_171101_STRR6_v6.tar",
    "UP000000589_10090_MOUSE_v6.tar",
    "UP000000625_83333_ECOLI_v6.tar",
    "UP000000799_192222_CAMJE_v6.tar",
    "UP000000803_7227_DROME_v6.tar",
    "UP000000805_243232_METJA_v6.tar",
    "UP000000806_272631_MYCLE_v6.tar",
    "UP000001014_99287_SALTY_v6.tar",
    "UP000001450_36329_PLAF7_v6.tar",
    "UP000001584_83332_MYCTU_v6.tar",
    "UP000001631_447093_AJECG_v6.tar",
    "UP000001940_6239_CAEEL_v6.tar",
    "UP000002059_502779_PARBA_v6.tar",
    "UP000002195_44689_DICDI_v6.tar",
    "UP000002296_353153_TRYCC_v6.tar",
    "UP000002311_559292_YEAST_v6.tar",
    "UP000002438_208964_PSEAE_v6.tar",
    "UP000002485_284812_SCHPO_v6.tar",
    "UP000002494_10116_RAT_v6.tar",
    "UP000002716_300267_SHIDS_v6.tar",
    "UP000005640_9606_HUMAN_v6.tar",
    "UP000006304_1133849_9NOCA1_v6.tar",
    "UP000006548_3702_ARATH_v6.tar",
    "UP000006672_6279_BRUMA_v6.tar",
    "UP000007305_4577_MAIZE_v6.tar",
    "UP000007841_1125630_KLEPH_v6.tar",
    "UP000008153_5671_LEIIN_v6.tar",
    "UP000008524_185431_TRYB2_v6.tar",
    "UP000008816_93061_STAA8_v6.tar",
    "UP000008827_3847_SOYBN_v6.tar",
    "UP000008854_6183_SCHMA_v6.tar",
    "UP000018087_1391915_SPOS1_v6.tar",
    "UP000024404_6282_ONCVO_v6.tar",
    "UP000030665_36087_TRITR_v6.tar",
    "UP000035681_6248_STRER_v6.tar",
    "UP000053029_1442368_9EURO2_v6.tar",
    "UP000059680_39947_ORYSJ_v6.tar",
    "UP000078237_100816_9PEZI1_v6.tar",
    "UP000094526_86049_9EURO1_v6.tar",
    "UP000270924_6293_WUCBA_v6.tar",
    "UP000274756_318479_DRAME_v6.tar",
)
SWISSPROT_AFDB_V6_TARBALL: str = "swissprot_pdb_v6.tar"
CANONICAL_EBI_AFDB_V6_TARBALLS: tuple[str, ...] = (
    SWISSPROT_AFDB_V6_TARBALL,
    *CANONICAL_EBI_AFDB_V6_UP_TARBALLS,
)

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
_AFDB_ACC_RE = re.compile(r"^AF-([A-Za-z0-9]+)-F\d+")


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# 1. Hard Programmatic Storage & Resource Safety Guards
# --------------------------------------------------------------------------- #


class StorageSafetyError(RuntimeError):
    """Raised when a target path falls on a root overlay or violates free-space / scratch caps."""


def _resolve_existing_ancestor(path: Path | str) -> Path:
    cur = Path(path).expanduser()
    if not cur.is_absolute():
        cur = (Path.cwd() / cur)
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return Path(os.path.realpath(cur))


def _unescape_proc_mount_path(raw: str) -> str:
    return (
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def find_mount_entry(
    resolved_dir: Path,
    *,
    mounts_text: str | None = None,
) -> tuple[str, str]:
    """Return `(mountpoint, fstype)` with longest prefix matching `resolved_dir`."""
    if mounts_text is None:
        proc_mounts = Path("/proc/mounts")
        if not proc_mounts.is_file():
            return "/", "unknown"
        mounts_text = proc_mounts.read_text(encoding="utf-8", errors="replace")

    target_s = str(resolved_dir)
    best_mp = "/"
    best_fs = "unknown"
    best_len = -1
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mp = _unescape_proc_mount_path(parts[1])
        fs = parts[2]
        if mp == "/":
            match = True
        else:
            mp_clean = mp.rstrip("/")
            match = target_s == mp_clean or target_s.startswith(mp_clean + "/")
        if match and len(mp) >= best_len:
            best_mp = mp
            best_fs = fs
            best_len = len(mp)
    return best_mp, best_fs


def assert_safe_storage_mount(
    path: Path | str,
    min_free_gib: float = 80.0,
    *,
    forbid_root_overlay: bool = True,
    mounts_text: str | None = None,
) -> dict[str, Any]:
    """Verify `path` resides on a non-overlay high-capacity mount with `>= min_free_gib` available.

    Prevents accidental writes to a container's `50 GB` `/` root overlay (including unmounted
    mountpoint directories like `/home/dataset-assist-0` on compute nodes where only `/dev/shm`
    is mounted).
    """
    ancestor = _resolve_existing_ancestor(path)
    st = os.statvfs(ancestor)
    gib = float(1 << 30)
    total_gib = (float(st.f_frsize) * float(st.f_blocks)) / gib
    avail_gib = (float(st.f_frsize) * float(st.f_bavail)) / gib
    mountpoint, fstype = find_mount_entry(ancestor, mounts_text=mounts_text)

    if forbid_root_overlay and mountpoint == "/":
        if fstype in ("overlay", "overlayfs", "rootfs") or total_gib < 80.0:
            raise StorageSafetyError(
                f"Refusing to write to root container overlay {path!s} "
                f"(resolved={ancestor!s}, mount={mountpoint!r}, fstype={fstype!r}, "
                f"total_gib={total_gib:.2f}, avail_gib={avail_gib:.2f})"
            )

    if avail_gib < float(min_free_gib):
        raise StorageSafetyError(
            f"Insufficient free space for {path!s} on mount {mountpoint!r} ({fstype}): "
            f"avail={avail_gib:.2f} GiB < required min_free_gib={float(min_free_gib):.2f} GiB"
        )

    return {
        "path": str(path),
        "resolved_ancestor": str(ancestor),
        "mountpoint": mountpoint,
        "fstype": fstype,
        "total_gib": round(total_gib, 3),
        "avail_gib": round(avail_gib, 3),
    }


def measure_directory_gib(root: Path | str) -> float:
    """Return total size in GiB of all regular files inside `root` (`0.0` if absent)."""
    p = Path(root)
    if not p.exists():
        return 0.0
    total_bytes = 0
    for dirpath, _dirnames, filenames in os.walk(p):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            try:
                st = os.lstat(fp)
            except OSError:
                continue
            if os.path.isfile(fp) and not os.path.islink(fp):
                total_bytes += int(st.st_size)
    return float(total_bytes) / float(1 << 30)


def assert_scratch_budget(scratch_dir: Path | str, max_used_gib: float = 120.0) -> float:
    """Ensure `scratch_dir` usage stays strictly within `max_used_gib` (e.g. `<= 120 GiB` on `/dev/shm`)."""
    used_gib = measure_directory_gib(scratch_dir)
    if used_gib > float(max_used_gib):
        raise StorageSafetyError(
            f"Scratch directory {scratch_dir!s} uses {used_gib:.2f} GiB > budget {float(max_used_gib):.2f} GiB"
        )
    return used_gib


def enforce_cpu_only_worker_limits(*, max_threads: int = 24, nice_level: int = 15) -> dict[str, Any]:
    """Pin current process to zero GPUs (`CUDA_VISIBLE_DEVICES=''`), cap threads `<= 24`, and nice CPU."""
    if int(max_threads) < 1 or int(max_threads) > 24:
        raise ValueError(f"max_threads must be in [1, 24] to protect co-resident DDP training, got {max_threads}")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    per_lib = str(min(4, int(max_threads)))
    for env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_key] = per_lib
    if torch is not None:
        try:
            torch.set_num_threads(min(4, int(max_threads)))
        except Exception:
            pass
    applied_nice = 0
    if hasattr(os, "nice"):
        try:
            cur_nice = os.nice(0)
            if cur_nice < int(nice_level):
                applied_nice = os.nice(int(nice_level) - cur_nice)
            else:
                applied_nice = cur_nice
        except OSError:
            applied_nice = 0
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "max_threads": int(max_threads),
        "nice_level": int(applied_nice),
    }


# --------------------------------------------------------------------------- #
# 2. Sequence Encoding, Entropy, Family Hashing, & Layer-1 Filtering Primitives
# --------------------------------------------------------------------------- #


def extract_uniprot_accession(header_id: str) -> str:
    """Extract canonical UniProtKB/UniParc accession from UniRef50, UniRef90, Foldseek, or AFDB IDs."""
    tok = str(header_id).strip().split()[0]
    for suf in (".pdb.gz", ".ent.gz", ".cif.gz", ".pdb", ".ent", ".cif"):
        if tok.endswith(suf):
            tok = tok[: -len(suf)]
            break
    for prefix in (
        "UniRef50_",
        "UniRef90_",
        "UniRef100_",
        "AFDB50_",
        "AFDB6_",
        "AFDBX_",
        "AFDB_",
        "FSSP_",
        "FS50_",
    ):
        if tok.startswith(prefix):
            tok = tok[len(prefix) :]
            break
    m_af = _AFDB_ACC_RE.match(tok)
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
    """Normalize family identifier into `CATH:<h>`, `PF:<pf>`, `IPR:<ipr>`, or `""` (unclustered).

    Metagenomic assembly-bucket pseudo-families (`OMG:...`) are explicitly rejected.
    """
    val = str(raw_fam or "").strip()
    if not val or val.startswith(("DARK", "UNCLUSTERED")):
        return ""
    if val.startswith("OMG:"):
        raise ValueError(f"OMG assembly-bucket pseudo-family labels are forbidden: {val!r}")
    if CATH_H_RE.match(val):
        return f"CATH:{val}"
    if val.startswith(("CATH:", "PF:", "IPR:", "STRUCT3D:", "AF3D:")):
        return val
    if re.match(r"^PF\d{5,}$", val):
        return f"PF:{val}"
    if re.match(r"^IPR\d{6,}$", val):
        return f"IPR:{val}"
    return val


def family_str_to_uint32(fam_id: str) -> int:
    """Map normalized family ID deterministically to `uint32` (`0` = unannotated/dark, `1..2^32-1` = named)."""
    norm = normalize_family_id(fam_id)
    if not norm:
        return 0
    val = int.from_bytes(hashlib.blake2b(norm.encode("utf-8"), digest_size=4).digest(), "little")
    return val if val != 0 else 1


def is_family_forbidden(fam_id: str, forbidden_sigs: set[str] | frozenset[str]) -> bool:
    """Return True iff `fam_id` overlaps any Layer-1 held-out CATH-T, CATH-H, Pfam, or InterPro signature."""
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


def seq_sha256_bytes32(seq: str | bytes) -> bytes:
    """Return raw 32-byte SHA-256 digest of canonical uppercase amino-acid sequence."""
    raw = seq.encode("ascii") if isinstance(seq, str) else seq
    return hashlib.sha256(raw).digest()


def seq_hash64(seq: str | bytes) -> int:
    """Return deterministic unsigned 64-bit sequence digest (little-endian first 8 bytes of SHA-256)."""
    return int.from_bytes(seq_sha256_bytes32(seq)[:8], "little", signed=False)


def encode_aa20_bytes(seq: str | bytes) -> np.ndarray | None:
    """Encode uppercase ASCII sequence into `uint8[L]` in `0..19`, returning `None` if non-AA20."""
    raw = seq.encode("ascii", errors="ignore") if isinstance(seq, str) else seq
    if isinstance(seq, str) and len(raw) != len(seq):
        return None
    if len(raw) == 0 or raw.translate(None, AA20_BYTES):
        return None
    return _AA_ENCODE_LUT[np.frombuffer(raw, dtype=np.uint8)].copy()


def decode_tokens_u8(tokens: np.ndarray) -> str:
    """Decode `uint8[L]` (`0..19`) back into canonical uppercase amino-acid string."""
    return _ID_TO_ASCII[np.asarray(tokens, dtype=np.uint8)].tobytes().decode("ascii")


def shannon_entropy_bits_tokens(tokens_u8: np.ndarray) -> float:
    """Compute amino-acid Shannon entropy in bits (`[0, log2(20)]`) from `uint8[L]` tokens."""
    n = int(tokens_u8.size)
    if n <= 0:
        return 0.0
    counts = np.bincount(tokens_u8, minlength=20)
    nz = counts[counts > 0].astype(np.float64)
    probs = nz / float(n)
    return float(-(probs * np.log2(probs)).sum())


def shannon_entropy_bits_fast(seq: str | bytes) -> float:
    """Compute amino-acid Shannon entropy in bits for an uppercase AA20 sequence."""
    toks = encode_aa20_bytes(seq)
    if toks is None:
        return 0.0
    return shannon_entropy_bits_tokens(toks)


def _accession_key(acc: str) -> int:
    return int.from_bytes(hashlib.blake2b(acc.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


class CompactAccessionMap:
    """Read-only accession -> label map held as sorted 64-bit BLAKE2b keys (~12 bytes per accession).

    The Layer-1 shield lists tens of millions of accessions; as Python `set`/`dict` objects they need > 5 GB and
    OOM-kill 8 GB ingestion pods. Supports `in`, `.get()` and `len()` like the dict/set it replaces. A 64-bit key
    collision can only make an unlisted accession look listed: for the forbidden set that evicts it (fail-closed),
    for the clean map it borrows another accession's family label. Duplicate accessions keep the last label.
    """

    def __init__(self, keys: np.ndarray, labels: np.ndarray, names: Sequence[str]) -> None:
        self._keys, self._labels, self._names = keys, labels, list(names)

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[str, str]]) -> CompactAccessionMap:
        keys, labels, names = array("q"), array("i"), {}
        for acc, label in pairs:
            keys.append(_accession_key(acc))
            labels.append(names.setdefault(label, len(names)))
        k = np.frombuffer(keys, dtype=np.int64)
        order = np.argsort(k, kind="stable")
        is_last = np.ones(order.size, dtype=bool)  # last of each equal-key run = last occurrence in the input
        is_last[:-1] = k[order[1:]] != k[order[:-1]]
        sel = order[is_last]
        return cls(k[sel], np.frombuffer(labels, dtype=np.int32)[sel], list(names))

    def __len__(self) -> int:
        return int(self._keys.size)

    def _find(self, acc: object) -> int:
        if not isinstance(acc, str):
            return -1
        key = _accession_key(acc)
        i = int(np.searchsorted(self._keys, key))
        return i if i < self._keys.size and int(self._keys[i]) == key else -1

    def __contains__(self, acc: object) -> bool:
        return self._find(acc) >= 0

    def get(self, acc: str, default: str = "") -> str:
        i = self._find(acc)
        return self._names[int(self._labels[i])] if i >= 0 else default

    def without(self, *, keys_of: CompactAccessionMap | None = None, labels: Iterable[str] = ()) -> CompactAccessionMap:
        """Copy without the accessions listed in `keys_of` and without entries carrying any of `labels`."""
        drop = set(labels)
        keep = np.ones(self._keys.size, dtype=bool)
        for i in (i for i, n in enumerate(self._names) if n in drop):
            keep &= self._labels != i
        if keys_of is not None and len(keys_of):  # both key arrays are sorted: membership by searchsorted
            pos = np.minimum(np.searchsorted(keys_of._keys, self._keys), keys_of._keys.size - 1)
            keep &= keys_of._keys[pos] != self._keys
        return CompactAccessionMap(self._keys[keep], self._labels[keep], self._names)


def _iter_shield_lines(fp: Path) -> Iterator[str]:
    with (gzip.open(fp, "rt", encoding="utf-8") if fp.name.endswith(".gz") else fp.open(encoding="utf-8")) as fh:
        yield from fh


@dataclass
class Layer1ShieldIndex:
    """Consolidated in-memory Layer-1 annotation & holdout SHA-256 shield."""

    forbidden_sigs: frozenset[str]
    forbidden_accs: set[str] | CompactAccessionMap
    clean_acc_to_fam: dict[str, str] | CompactAccessionMap
    holdout_sha256_b32: set[bytes]
    holdout_hash64: set[int]

    @classmethod
    def empty(cls) -> Layer1ShieldIndex:
        return cls(
            forbidden_sigs=frozenset(),
            forbidden_accs=set(),
            clean_acc_to_fam={},
            holdout_sha256_b32=set(),
            holdout_hash64=set(),
        )

    @classmethod
    def load_from_dir(cls, shield_dir: Path) -> Layer1ShieldIndex:
        """Load packaged Layer-1 shield files (`forbidden_sigs.txt`, `forbidden_accs.txt[.gz]`, `clean_acc_fam.tsv[.gz]`, `holdout_sha256.bin`)."""
        sigs: set[str] = set()
        sigs_p = shield_dir / "layer1_forbidden_sigs.txt"
        if sigs_p.is_file():
            for ln in sigs_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    sigs.add(ln.strip())

        forb_accs = CompactAccessionMap.from_pairs(())
        for cand_name in ("layer1_forbidden_accs.txt.gz", "layer1_forbidden_accs.txt"):
            fp = shield_dir / cand_name
            if fp.is_file():
                forb_accs = CompactAccessionMap.from_pairs((a, "") for a in map(str.strip, _iter_shield_lines(fp)) if a)
                break

        acc_to_fam = CompactAccessionMap.from_pairs(())
        for cand_name in ("layer1_clean_acc_fam.tsv.gz", "layer1_clean_acc_fam.tsv"):
            fp = shield_dir / cand_name
            if fp.is_file():
                rows = (ln.rstrip("\n").split("\t") for ln in _iter_shield_lines(fp))
                acc_to_fam = CompactAccessionMap.from_pairs((p[0], p[1]) for p in rows if len(p) >= 2)
                acc_to_fam = acc_to_fam.without(keys_of=forb_accs)
                break

        holdout_b32: set[bytes] = set()
        holdout_h64: set[int] = set()
        sha_bin = shield_dir / "holdout_sha256.bin"
        if not sha_bin.is_file():
            raise RuntimeError(f"Missing mandatory Layer-1 holdout SHA-256 shield file: {sha_bin}")
        raw = sha_bin.read_bytes()
        if len(raw) < 32 or (len(raw) % 32) != 0:
            raise RuntimeError(
                f"Empty or corrupt Layer-1 holdout SHA-256 shield file {sha_bin}: size={len(raw)} bytes"
            )
        for off in range(0, len(raw), 32):
            d = raw[off : off + 32]
            holdout_b32.add(d)
            holdout_h64.add(int.from_bytes(d[:8], "little", signed=False))

        return cls(
            forbidden_sigs=frozenset(sigs),
            forbidden_accs=forb_accs,
            clean_acc_to_fam=acc_to_fam,
            holdout_sha256_b32=holdout_b32,
            holdout_hash64=holdout_h64,
        )

    def resolve_and_check(self, record_id: str, raw_fam: str, seq_b32: bytes) -> tuple[bool, str]:
        """Return `(is_allowed, normalized_family_id)` under Layer-1 rules."""
        if seq_b32 in self.holdout_sha256_b32:
            return False, ""
        acc = extract_uniprot_accession(record_id)
        if acc in self.forbidden_accs:
            return False, ""
        mapped = self.clean_acc_to_fam.get(acc, "")
        if mapped in ("FORBIDDEN", "FORBIDDEN_BRIDGE"):
            return False, ""
        eff_fam = normalize_family_id(mapped or raw_fam)
        if is_family_forbidden(eff_fam, self.forbidden_sigs):
            return False, ""
        return True, eff_fam


# --------------------------------------------------------------------------- #
# 3. Streaming 4-Atom [N, CA, C, O] 3D Tarball Parser & Partition Balancer
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AfdbTarWorkItem:
    """One partition slice of an EBI AlphaFold v6 tarball (supports modulo member striping)."""

    tarball_name: str
    member_mod_offset: int = 0
    member_mod_stride: int = 1

    @property
    def url(self) -> str:
        return f"{EBI_AFDB_V6_BASE_URL}/{self.tarball_name}"

    @property
    def slice_tag(self) -> str:
        stem = self.tarball_name.removesuffix(".tar").removesuffix(".gz")
        if self.member_mod_stride > 1:
            return f"{stem}_m{self.member_mod_offset}of{self.member_mod_stride}"
        return stem


def partition_afdb_tarballs_balanced(
    tarballs: Sequence[str] = CANONICAL_EBI_AFDB_V6_TARBALLS,
    *,
    num_partitions: int = 8,
    stripe_swissprot: bool = True,
) -> list[list[AfdbTarWorkItem]]:
    """Partition EBI AFDB v6 tarballs across `num_partitions` boxes with universe-wide Swiss-Prot priority.

    Places `swissprot_pdb_v6.tar` (`542,378` chains across the tree of life, striped across all
    partitions) at the front of every partition's queue ahead of the 48 single-species reference
    proteome tarballs.
    """
    if int(num_partitions) < 1:
        raise ValueError(f"num_partitions must be >= 1, got {num_partitions}")
    buckets: list[list[AfdbTarWorkItem]] = [[] for _ in range(int(num_partitions))]
    proteomes = [t for t in tarballs if t != SWISSPROT_AFDB_V6_TARBALL and "_cif_" not in t]
    has_sp = any(t == SWISSPROT_AFDB_V6_TARBALL for t in tarballs)

    if has_sp:
        if stripe_swissprot and int(num_partitions) > 1:
            for p_idx in range(int(num_partitions)):
                buckets[p_idx].append(
                    AfdbTarWorkItem(
                        tarball_name=SWISSPROT_AFDB_V6_TARBALL,
                        member_mod_offset=p_idx,
                        member_mod_stride=int(num_partitions),
                    )
                )
        else:
            buckets[0].append(AfdbTarWorkItem(tarball_name=SWISSPROT_AFDB_V6_TARBALL))

    for idx, tname in enumerate(sorted(proteomes)):
        buckets[idx % int(num_partitions)].append(AfdbTarWorkItem(tarball_name=tname))
    return buckets


@dataclass(frozen=True)
class StreamingCandidate3D:
    """In-memory 4-atom `[N, CA, C, O]` candidate structure prior to Layer-2/Layer-3 batch screening."""

    record_id: str
    sequence: str
    tokens_u8: np.ndarray       # uint8[L]
    coords_ncaco: np.ndarray    # float16[L, 4, 3]
    coord_mask: np.ndarray      # bool[L]
    plddt: np.ndarray           # float32[L]
    mean_plddt: float
    family_str: str
    family_id_u32: int
    seq_sha256_b32: bytes       # bytes of length 32
    source_kind: str
    is_ca_reconstructed: bool = False
    precomputed_3di_u8: np.ndarray | None = None
    l1_annotation_evicted: bool = False  # yielded only for a same-pass Track B complement, never for Track A


def _reconstruct_missing_carbonyl_oxygen(coords: np.ndarray, valid_ncac: np.ndarray) -> None:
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


def parse_ncaco_pdb_bytes(
    raw_bytes: bytes,
    *,
    record_id: str,
    source_kind: str = "afdb_v6",
    min_len: int = 50,
    max_len: int = 1024,
    min_plddt: float = 75.0,
    min_valid_frac: float = 0.95,
    require_plddt: bool = True,
    family_str: str = "",
    seq_b32_precomputed: bytes | None = None,
) -> StreamingCandidate3D | None:
    """Parse 4-atom `[N, CA, C, O]` + pLDDT directly from in-memory uncompressed PDB bytes.

    `require_plddt=False` marks experimental structures: their B-factors are not confidences, so `mean_plddt` is NaN.
    """
    res_order: list[tuple[str, str, str]] = []
    res_aa: dict[tuple[str, str, str], str] = {}
    res_atoms: dict[tuple[str, str, str], dict[str, tuple[float, float, float]]] = {}
    res_bfac: dict[tuple[str, str, str], float] = {}
    target_chain: str | None = None

    for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        atom_name = line[12:16].strip()
        if atom_name not in ATOM_INDEX:
            continue
        if line[16] not in (" ", "A", "1"):
            continue
        ch = line[21]
        if target_chain is None:
            target_chain = ch
        elif ch != target_chain:
            continue
        rk = (ch, line[22:26], line[26])
        if rk not in res_atoms:
            res_order.append(rk)
            if len(res_order) > int(max_len):
                return None
            res_aa[rk] = _AA3_EXTENDED.get(line[17:20].strip(), "X")
            res_atoms[rk] = {}
        if atom_name not in res_atoms[rk]:
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            res_atoms[rk][atom_name] = (x, y, z)
            if atom_name == "CA":
                try:
                    res_bfac[rk] = float(line[60:66]) if len(line) >= 66 else float("nan")
                except ValueError:
                    res_bfac[rk] = float("nan")

    n_res = len(res_order)
    if n_res < int(min_len) or n_res > int(max_len):
        return None
    seq = "".join(res_aa[rk] for rk in res_order)
    toks = encode_aa20_bytes(seq)
    if toks is None:
        return None

    coords = np.full((n_res, 4, 3), np.nan, dtype=np.float32)
    plddt = np.full(n_res, np.nan, dtype=np.float32)
    for idx, rk in enumerate(res_order):
        atoms = res_atoms[rk]
        for aname, aidx in ATOM_INDEX.items():
            if aname in atoms:
                coords[idx, aidx] = atoms[aname]
        if rk in res_bfac:
            plddt[idx] = res_bfac[rk]

    coord_mask = np.isfinite(coords[:, :3, :]).all(axis=(1, 2))
    if float(coord_mask.mean()) < float(min_valid_frac):
        return None
    finite_p = plddt[np.isfinite(plddt) & coord_mask]
    if require_plddt:
        if finite_p.size == 0:
            return None
        mean_p = float(finite_p.mean())
        if mean_p < float(min_plddt):
            return None
    else:
        mean_p = float("nan")

    _reconstruct_missing_carbonyl_oxygen(coords, coord_mask)
    coords_f16 = np.where(coord_mask[:, None, None], np.nan_to_num(coords, nan=0.0), 0.0).astype(np.float16)
    b32 = seq_b32_precomputed if seq_b32_precomputed is not None else seq_sha256_bytes32(seq)
    norm_fam = normalize_family_id(family_str)
    return StreamingCandidate3D(
        record_id=record_id,
        sequence=seq,
        tokens_u8=toks,
        coords_ncaco=coords_f16,
        coord_mask=coord_mask.astype(np.bool_),
        plddt=plddt.astype(np.float32),
        mean_plddt=mean_p,
        family_str=norm_fam,
        family_id_u32=family_str_to_uint32(norm_fam),
        seq_sha256_b32=b32,
        source_kind=source_kind,
    )


def iter_afdb_tar_stream(
    fileobj: Any,
    *,
    layer1: Layer1ShieldIndex,
    seen_sha256_b32: set[bytes],
    source_kind: str = "afdb_v6",
    min_len: int = 50,
    max_len: int = 1024,
    min_plddt: float = 75.0,
    min_valid_frac: float = 0.95,
    require_plddt: bool = True,
    member_mod_offset: int = 0,
    member_mod_stride: int = 1,
    stats_out: dict[str, int] | None = None,
) -> Iterator[StreamingCandidate3D]:
    """Stream `.pdb.gz` / `.pdb` members sequentially via `tarfile.open(fileobj=..., mode='r|')`."""
    st = stats_out if stats_out is not None else {}
    for k in (
        "n_tar_members_seen",
        "n_tar_members_selected",
        "n_layer1_evicted",
        "n_layer1_exact_evicted",
        "n_layer1_annotation_evicted",
        "n_duplicate_sha",
        "n_plddt_or_len_filtered",
        "n_candidates_yielded",
    ):
        st.setdefault(k, 0)

    stride = max(1, int(member_mod_stride))
    offset = int(member_mod_offset) % stride
    pdb_idx = -1

    with tarfile.open(fileobj=fileobj, mode="r|*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            mname = os.path.basename(member.name)
            is_cath_dom = source_kind == "cath_s40" and "." not in mname and len(mname) >= 5
            if not (
                is_cath_dom
                or mname.endswith(".pdb.gz")
                or mname.endswith(".pdb")
                or mname.endswith(".ent.gz")
                or mname.endswith(".ent")
            ):
                continue
            pdb_idx += 1
            st["n_tar_members_seen"] += 1
            if stride > 1 and (pdb_idx % stride) != offset:
                continue
            st["n_tar_members_selected"] += 1

            acc = extract_uniprot_accession(mname)
            if acc in layer1.forbidden_accs:
                st["n_layer1_evicted"] += 1
                st["n_layer1_annotation_evicted"] += 1
                continue
            mapped_fam = layer1.clean_acc_to_fam.get(acc, "")
            if mapped_fam in ("FORBIDDEN", "FORBIDDEN_BRIDGE") or is_family_forbidden(
                mapped_fam, layer1.forbidden_sigs
            ):
                st["n_layer1_evicted"] += 1
                st["n_layer1_annotation_evicted"] += 1
                continue

            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw_bytes = fh.read()
            if int(member.size) > 0 and len(raw_bytes) != int(member.size):
                raise tarfile.ReadError(
                    f"Truncated tar member {mname}: read {len(raw_bytes)} bytes != header size {member.size}"
                )
            if mname.endswith(".gz"):
                raw_bytes = gzip.decompress(raw_bytes)

            rid = f"AFDB6_{acc}" if source_kind.startswith("afdb") else f"STRUCT3D_{acc}"
            eff_fam = normalize_family_id(mapped_fam) or (f"AF3D:{acc[:4] or 'UNKN'}" if source_kind.startswith("afdb") else f"STRUCT3D:{acc}")
            parsed = parse_ncaco_pdb_bytes(
                raw_bytes,
                record_id=rid,
                source_kind=source_kind,
                min_len=min_len,
                max_len=max_len,
                min_plddt=min_plddt,
                min_valid_frac=min_valid_frac,
                require_plddt=require_plddt,
                family_str=eff_fam,
            )
            if parsed is None:
                st["n_plddt_or_len_filtered"] += 1
                continue
            if parsed.seq_sha256_b32 in layer1.holdout_sha256_b32:
                st["n_layer1_evicted"] += 1
                st["n_layer1_exact_evicted"] += 1
                continue
            if parsed.seq_sha256_b32 in seen_sha256_b32:
                st["n_duplicate_sha"] += 1
                continue
            seen_sha256_b32.add(parsed.seq_sha256_b32)
            st["n_candidates_yielded"] += 1
            yield parsed


# --------------------------------------------------------------------------- #
# 3b. Native Foldseek Flat Database (`Coordinate16` C_alpha + 3Di) Decoder
# --------------------------------------------------------------------------- #


def decode_foldseek_ca_entry(raw_entry: bytes | memoryview, seq_len: int) -> np.ndarray | None:
    """Decode Foldseek `_ca` `Coordinate16` (or float32 fallback) bytes into `float32[L, 3]` Angstroms."""
    L = int(seq_len)
    if L <= 0:
        return None
    n_bytes = len(raw_entry)
    # Large-jump (>32.767 A) entries fall back to raw float32 `[x_0..x_{L-1}, y_0..y_{L-1}, z_0..z_{L-1}]`
    if n_bytes in (12 * L, 12 * L + 1, 12 * L + 2):
        arr = np.frombuffer(raw_entry, dtype="<f4", count=3 * L).reshape(3, L).T.copy()
        return arr if bool(np.isfinite(arr).all()) else None

    expected_c16 = 3 * (4 + 2 * max(0, L - 1))
    if n_bytes < expected_c16:
        return None
    pos = 0
    axes: list[np.ndarray] = []
    for _ in range(3):
        start_mm = int.from_bytes(raw_entry[pos : pos + 4], "little", signed=True)
        vals = np.empty(L, dtype=np.float32)
        vals[0] = float(start_mm) * 0.001
        if L > 1:
            diffs = np.frombuffer(raw_entry, dtype="<i2", count=L - 1, offset=pos + 4).astype(np.int64)
            vals[1:] = (start_mm + np.cumsum(diffs)).astype(np.float64) * 0.001
        axes.append(vals)
        pos += 4 + 2 * max(0, L - 1)
    out = np.stack(axes, axis=-1)
    return out if bool(np.isfinite(out).all()) else None


def reconstruct_ncaco_from_ca_trace(ca_trace: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct approximate 4-atom `[N, CA, C, O]` (`float16[L, 4, 3]`) + `coord_mask` (`bool[L]`) from `C_alpha`."""
    ca = np.asarray(ca_trace, dtype=np.float64)
    L = int(ca.shape[0])
    if L == 0 or ca.ndim != 2 or ca.shape[1] != 3:
        return np.zeros((0, 4, 3), dtype=np.float16), np.zeros((0,), dtype=np.bool_)

    valid_ca = np.isfinite(ca).all(axis=1)
    safe_ca = np.where(valid_ca[:, None], ca, 0.0)

    u_fwd = np.zeros((L, 3), dtype=np.float64)
    if L >= 2:
        diffs = safe_ca[1:] - safe_ca[:-1]
        nrms = np.linalg.norm(diffs, axis=-1, keepdims=True)
        good_f = (nrms[:, 0] > 1e-5) & valid_ca[:-1] & valid_ca[1:]
        u_fwd[:-1] = np.where(good_f[:, None], diffs / np.maximum(nrms, 1e-6), np.array([1.0, 0.0, 0.0]))
        u_fwd[-1] = u_fwd[-2]
    else:
        u_fwd[:, 0] = 1.0

    u_bwd = np.empty_like(u_fwd)
    u_bwd[0] = u_fwd[0]
    if L >= 2:
        u_bwd[1:] = u_fwd[:-1]

    n_perp = np.cross(u_bwd, u_fwd)
    p_nrm = np.linalg.norm(n_perp, axis=-1, keepdims=True)
    degen = p_nrm[:, 0] < 1e-4
    if bool(np.any(degen)):
        for idx in np.flatnonzero(degen):
            i = int(idx)
            ref = np.array([0.0, 0.0, 1.0]) if abs(float(u_fwd[i, 2])) < 0.9 else np.array([0.0, 1.0, 0.0])
            v = np.cross(u_fwd[i], ref)
            n_perp[i] = v / max(float(np.linalg.norm(v)), 1e-6)
            p_nrm[i, 0] = 1.0
    n_perp = n_perp / np.maximum(p_nrm, 1e-6)

    n_xyz = safe_ca - 1.38 * u_bwd - 0.47 * n_perp
    c_xyz = safe_ca + 1.43 * u_fwd + 0.51 * n_perp
    b_ortho = np.cross(u_fwd, n_perp)
    b_ortho /= np.maximum(np.linalg.norm(b_ortho, axis=-1, keepdims=True), 1e-6)
    o_dir = -0.35 * u_fwd + 0.937 * b_ortho
    o_dir /= np.maximum(np.linalg.norm(o_dir, axis=-1, keepdims=True), 1e-6)
    o_xyz = c_xyz + 1.23 * o_dir

    ncaco = np.stack([n_xyz, safe_ca, c_xyz, o_xyz], axis=1)
    ncaco = np.where(valid_ca[:, None, None], ncaco, 0.0).astype(np.float16)
    return ncaco, valid_ca.astype(np.bool_)


def load_afdb_cluster_rep_plddt_map(
    tsv_path: Path,
    *,
    min_len: int = 50,
    max_len: int = 1024,
    min_plddt: float = 0.0,
) -> dict[str, float]:
    """Load `{rep_accession: rep_plddt}` from AFDB-Cluster v6 `2-repId_..._repPlddt_...tsv[.gz]`."""
    out: dict[str, float] = {}
    if not tsv_path.is_file():
        return out
    opener = gzip.open if tsv_path.name.endswith(".gz") else open
    with opener(tsv_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            pts = line.rstrip("\n").split("\t")
            if len(pts) < 6:
                continue
            try:
                rep_len = int(pts[3])
                rep_plddt = float(pts[5])
            except ValueError:
                continue
            if int(min_len) <= rep_len <= int(max_len) and rep_plddt >= float(min_plddt):
                out[extract_uniprot_accession(pts[0])] = rep_plddt
    return out


def load_entry_quality_tsv(tsv_path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Load per-entry `(pLDDT [0, 100], pTM [0, 1])` maps from an `id<TAB>plddt<TAB>ptm` TSV (optionally gzipped)."""
    plddt_by_id: dict[str, float] = {}
    ptm_by_id: dict[str, float] = {}
    opener = gzip.open if tsv_path.name.endswith(".gz") else open
    with opener(tsv_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            pts = line.rstrip("\n").split("\t")
            if len(pts) != 3:
                raise ValueError(f"Malformed entry-quality row in {tsv_path}: {line[:120]!r}")
            acc = extract_uniprot_accession(pts[0])
            plddt_by_id[acc] = float(pts[1])
            ptm_by_id[acc] = float(pts[2])
    if not plddt_by_id:
        raise ValueError(f"Entry-quality TSV {tsv_path} contains 0 entries")
    return plddt_by_id, ptm_by_id


def _read_mmseqs_index_map(index_path: Path) -> dict[int, tuple[int, int]]:
    out: dict[int, tuple[int, int]] = {}
    with index_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            pts = line.rstrip("\n").split("\t")
            if len(pts) >= 3:
                out[int(pts[0])] = (int(pts[1]), int(pts[2]))
    return out


def iter_foldseek_flat_db(
    db_prefix: Path,
    *,
    layer1: Layer1ShieldIndex,
    seen_sha256_b32: set[bytes],
    plddt_by_entry: Mapping[str, float] | None = None,
    ptm_by_entry: Mapping[str, float] | None = None,
    experimental_structures: bool = False,
    source_kind: str = "foldseek_afdb50",
    min_len: int = 50,
    max_len: int = 1024,
    min_plddt: float = 75.0,
    min_ptm: float = 0.0,
    min_valid_frac: float = 0.95,
    member_mod_offset: int = 0,
    member_mod_stride: int = 1,
    stats_out: dict[str, int] | None = None,
    keep_l1_annotation_evicted: bool = False,
) -> Iterator[StreamingCandidate3D]:
    """Stream `(id, sequence, 3Di, Coordinate16 C_alpha)` from a Foldseek flat DB with `is_ca_reconstructed=True`.

    With `keep_l1_annotation_evicted`, entries evicted by the Layer-1 annotation shield are also yielded, flagged
    `l1_annotation_evicted` and with the family an exact-only shield would give them, for a Track B complement
    built in the same pass; they leave `stats_out` and the duplicate set exactly as if they had been dropped.

    Foldseek flat DBs store no confidence values, so predicted structures take them from the supplied per-entry
    maps: an entry whose values are known must pass `min_plddt` (and `min_ptm`); an entry missing from a map is
    kept with a null (NaN) confidence and counted in `n_confidence_null_kept`, so an index can apply or waive a
    threshold later. Experimental structures (`experimental_structures`) have no confidence and carry NaN.
    """
    from ..core.fold_geometry import encode_3di_sequence

    if not experimental_structures and plddt_by_entry is None:
        raise ValueError(f"Predicted Foldseek source {source_kind!r} requires a per-entry pLDDT map")
    if float(min_ptm) > 0.0 and ptm_by_entry is None:
        raise ValueError(f"Foldseek source {source_kind!r} has min_ptm={min_ptm} but no per-entry pTM map")

    st = stats_out if stats_out is not None else {}
    for k in (
        "n_db_entries_seen",
        "n_db_entries_selected",
        "n_layer1_evicted",
        "n_layer1_exact_evicted",
        "n_layer1_annotation_evicted",
        "n_duplicate_sha",
        "n_confidence_null_kept",
        "n_plddt_or_len_filtered",
        "n_candidates_yielded",
    ):
        st.setdefault(k, 0)
    n_entries_here = 0

    seq_data_p = Path(str(db_prefix))
    seq_idx_p = Path(f"{db_prefix}.index")
    ss_data_p = Path(f"{db_prefix}_ss")
    ss_idx_p = Path(f"{db_prefix}_ss.index")
    ca_data_p = Path(f"{db_prefix}_ca")
    ca_idx_p = Path(f"{db_prefix}_ca.index")
    h_data_p = Path(f"{db_prefix}_h")
    h_idx_p = Path(f"{db_prefix}_h.index")

    for req_p in (seq_data_p, seq_idx_p, ss_data_p, ss_idx_p, ca_data_p, ca_idx_p, h_data_p, h_idx_p):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required Foldseek DB component: {req_p}")

    ss_idx = _read_mmseqs_index_map(ss_idx_p)
    ca_idx = _read_mmseqs_index_map(ca_idx_p)
    h_idx = _read_mmseqs_index_map(h_idx_p)

    seq_mm = np.memmap(seq_data_p, dtype=np.uint8, mode="r") if seq_data_p.stat().st_size > 0 else np.zeros((0,), dtype=np.uint8)
    ss_mm = np.memmap(ss_data_p, dtype=np.uint8, mode="r") if ss_data_p.stat().st_size > 0 else np.zeros((0,), dtype=np.uint8)
    ca_mm = np.memmap(ca_data_p, dtype=np.uint8, mode="r") if ca_data_p.stat().st_size > 0 else np.zeros((0,), dtype=np.uint8)
    h_mm = np.memmap(h_data_p, dtype=np.uint8, mode="r") if h_data_p.stat().st_size > 0 else np.zeros((0,), dtype=np.uint8)

    stride = max(1, int(member_mod_stride))
    offset = int(member_mod_offset) % stride
    entry_ord = -1

    with seq_idx_p.open("r", encoding="utf-8", errors="replace") as fh_idx:
        for line in fh_idx:
            pts = line.rstrip("\n").split("\t")
            if len(pts) < 3:
                continue
            entry_ord += 1
            n_entries_here += 1
            st["n_db_entries_seen"] += 1
            if stride > 1 and (entry_ord % stride) != offset:
                continue
            st["n_db_entries_selected"] += 1

            key_id = int(pts[0])
            s_off, s_len = int(pts[1]), int(pts[2])
            # Quick byte-length screen before decoding header/coords
            if s_len < int(min_len) or s_len > int(max_len) + 8:
                st["n_plddt_or_len_filtered"] += 1
                continue
            if key_id not in h_idx or key_id not in ca_idx or key_id not in ss_idx:
                st["n_plddt_or_len_filtered"] += 1
                continue

            h_off, h_len = h_idx[key_id]
            hdr_raw = bytes(h_mm[h_off : h_off + h_len]).rstrip(b"\x00\r\n ").decode("utf-8", errors="replace")
            if not hdr_raw:
                st["n_plddt_or_len_filtered"] += 1
                continue
            acc = extract_uniprot_accession(hdr_raw)
            mapped_fam = layer1.clean_acc_to_fam.get(acc, "")
            ann_evicted = (
                acc in layer1.forbidden_accs
                or mapped_fam in ("FORBIDDEN", "FORBIDDEN_BRIDGE")
                or is_family_forbidden(mapped_fam, layer1.forbidden_sigs)
            )
            cnt = st
            if ann_evicted:
                st["n_layer1_evicted"] += 1
                st["n_layer1_annotation_evicted"] += 1
                if not keep_l1_annotation_evicted:
                    continue
                cnt = defaultdict(int)  # later filters of an evicted entry do not count
                if mapped_fam in ("FORBIDDEN", "FORBIDDEN_BRIDGE"):
                    mapped_fam = ""

            mean_p = float("nan")
            if not experimental_structures:
                assert plddt_by_entry is not None
                entry_plddt = plddt_by_entry.get(acc)
                entry_ptm = ptm_by_entry.get(acc) if ptm_by_entry is not None else None
                if (entry_plddt is not None and float(entry_plddt) < float(min_plddt)) or (
                    entry_ptm is not None and float(entry_ptm) < float(min_ptm)
                ):
                    cnt["n_plddt_or_len_filtered"] += 1
                    continue
                if entry_plddt is None or (ptm_by_entry is not None and entry_ptm is None):
                    cnt["n_confidence_null_kept"] += 1  # incomplete confidence is null, never a guessed value
                else:
                    mean_p = float(entry_plddt)

            seq_str = bytes(seq_mm[s_off : s_off + s_len]).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").upper()
            L = len(seq_str)
            if L < int(min_len) or L > int(max_len):
                cnt["n_plddt_or_len_filtered"] += 1
                continue
            toks = encode_aa20_bytes(seq_str)
            if toks is None:
                cnt["n_plddt_or_len_filtered"] += 1
                continue

            b32 = seq_sha256_bytes32(seq_str)
            if b32 in layer1.holdout_sha256_b32:
                cnt["n_layer1_evicted"] += 1
                cnt["n_layer1_exact_evicted"] += 1
                continue
            if not ann_evicted and b32 in seen_sha256_b32:
                cnt["n_duplicate_sha"] += 1
                continue

            ca_off, ca_len = ca_idx[key_id]
            ca_xyz = decode_foldseek_ca_entry(memoryview(ca_mm)[ca_off : ca_off + ca_len], L)
            if ca_xyz is None:
                cnt["n_plddt_or_len_filtered"] += 1
                continue
            coords_ncaco, coord_mask = reconstruct_ncaco_from_ca_trace(ca_xyz)
            if float(coord_mask.mean()) < float(min_valid_frac):
                cnt["n_plddt_or_len_filtered"] += 1
                continue

            ss_off, ss_len = ss_idx[key_id]
            ss_str = bytes(ss_mm[ss_off : ss_off + ss_len]).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").upper()
            z1_pre = encode_3di_sequence(ss_str) if len(ss_str) == L else None

            if not ann_evicted:
                seen_sha256_b32.add(b32)
            eff_fam = normalize_family_id(mapped_fam) or f"AF3D:{acc[:4] or 'UNKN'}"
            plddt_arr = np.full(L, mean_p, dtype=np.float32)
            cnt["n_candidates_yielded"] += 1
            yield StreamingCandidate3D(
                record_id=f"AFDB50_{acc}",
                sequence=seq_str,
                tokens_u8=toks,
                coords_ncaco=coords_ncaco,
                coord_mask=coord_mask,
                plddt=plddt_arr,
                mean_plddt=mean_p,
                family_str=eff_fam,
                family_id_u32=family_str_to_uint32(eff_fam),
                seq_sha256_b32=b32,
                source_kind=source_kind,
                is_ca_reconstructed=True,
                precomputed_3di_u8=z1_pre,
                l1_annotation_evicted=ann_evicted,
            )
    if n_entries_here == 0:
        raise RuntimeError(f"Foldseek flat DB {db_prefix} yielded 0 index entries (corrupt or empty .index)")


# --------------------------------------------------------------------------- #
# 4. Pre-Built Layer-2 DIAMOND & Layer-3 Foldseek Batch Decontamination Engines
# --------------------------------------------------------------------------- #


def write_ncaco_pdb_for_foldseek(
    path: Path,
    sequence: str,
    coords_ncaco: np.ndarray,
    coord_mask: np.ndarray | None = None,
    plddt: np.ndarray | None = None,
    *,
    min_residues: int = 20,
) -> list[int]:
    """Write a single-chain 4-atom `[N, CA, C, O]` (or CA-only) PDB for Foldseek."""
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
            if not np.isfinite(res_xyz).all():
                continue
            res3 = _ONE_TO_THREE.get(sequence[idx], "ALA")
            bf = float(plddt[idx]) if (plddt is not None and idx < len(plddt) and np.isfinite(plddt[idx])) else 85.0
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
        if coord_mask is None and float(np.abs(res_xyz[:3, :]).sum()) < 1e-6:
            continue
        res3 = _ONE_TO_THREE.get(sequence[idx], "ALA")
        bf = float(plddt[idx]) if (plddt is not None and idx < len(plddt) and np.isfinite(plddt[idx])) else 85.0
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


_VERIFIED_DMND_SEQ_COUNTS: dict[tuple[str, int, int], int] = {}


def validate_diamond_shield_db(diamond_bin: Path, dmnd_path: Path) -> int:
    """Verify `diamond_bin` is executable and `dmnd_path` is a non-empty `.dmnd` with `> 0` sequences."""
    d_bin = Path(diamond_bin)
    if not d_bin.is_file() or int(d_bin.stat().st_size) == 0 or not os.access(d_bin, os.X_OK):
        raise RuntimeError(f"Missing, empty, or non-executable DIAMOND binary: {d_bin}")
    db_p = Path(dmnd_path)
    if not db_p.is_file():
        raise RuntimeError(f"Missing mandatory Layer-2 DIAMOND shield database: {db_p}")
    st = db_p.stat()
    if int(st.st_size) == 0:
        raise RuntimeError(f"Empty Layer-2 DIAMOND shield database (size == 0): {db_p}")

    cache_key = (str(db_p.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached_cnt = _VERIFIED_DMND_SEQ_COUNTS.get(cache_key)
    if cached_cnt is not None:
        return cached_cnt

    proc = subprocess.run(
        [str(d_bin), "dbinfo", "-d", str(db_p)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Unreadable or corrupt Layer-2 DIAMOND shield database {db_p} "
            f"(rc={proc.returncode}): {proc.stderr.strip()[:240]}"
        )
    n_seqs: int | None = None
    for ln in (proc.stdout + "\n" + proc.stderr).splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2 and parts[0].lower() == "sequences" and parts[-1].isdigit():
            n_seqs = int(parts[-1])
            break
    if n_seqs is None or n_seqs <= 0:
        raise RuntimeError(
            f"Layer-2 DIAMOND shield database {db_p} contains 0 reference sequences (dbinfo={proc.stdout.strip()!r})"
        )
    _VERIFIED_DMND_SEQ_COUNTS[cache_key] = n_seqs
    return n_seqs


def validate_foldseek_shield_targets(
    foldseek_bin: Path,
    target_db_or_dir: Path,
    target_is_unseen_map: Mapping[str, bool],
) -> int:
    """Verify `foldseek_bin`, `target_is_unseen_map`, and `target_db_or_dir` exist and contain `> 0` 3D targets."""
    fs_bin = Path(foldseek_bin)
    if not fs_bin.is_file() or int(fs_bin.stat().st_size) == 0 or not os.access(fs_bin, os.X_OK):
        raise RuntimeError(f"Missing, empty, or non-executable Foldseek binary: {fs_bin}")
    if not isinstance(target_is_unseen_map, Mapping) or len(target_is_unseen_map) == 0:
        raise RuntimeError(
            "Layer-3 Foldseek shield target_is_unseen_map is missing or empty (0 reference entries)."
        )

    tgt = Path(target_db_or_dir)
    if tgt.is_dir():
        pdb_files = [p for p in tgt.glob("*.pdb") if p.is_file() and int(p.stat().st_size) > 0]
        if not pdb_files:
            raise RuntimeError(f"Layer-3 Foldseek shield target directory {tgt} contains 0 non-empty .pdb files.")
        return len(pdb_files)

    idx_p = Path(f"{tgt}.index")
    if not tgt.is_file() or int(tgt.stat().st_size) == 0 or not idx_p.is_file() or int(idx_p.stat().st_size) == 0:
        raise RuntimeError(
            f"Missing or empty Layer-3 Foldseek shield database at prefix {tgt} (requires non-empty {tgt} & {idx_p})."
        )
    n_entries = sum(1 for ln in idx_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
    if n_entries <= 0:
        raise RuntimeError(f"Layer-3 Foldseek shield index {idx_p} contains 0 reference entries.")
    return n_entries


def collect_decontamination_shield_fingerprints(
    shield_dir: Path,
    *,
    require_layer3: bool = False,
) -> dict[str, dict[str, Any]]:
    """Collect verified SHA-256 hashes and byte sizes of all decontamination shield artifacts in `shield_dir`."""
    s_dir = Path(shield_dir)
    if not s_dir.is_dir():
        raise RuntimeError(f"Shield directory does not exist: {s_dir}")

    validate_diamond_shield_db(s_dir / "bin/diamond", s_dir / "strict_30.dmnd")
    validate_diamond_shield_db(s_dir / "bin/diamond", s_dir / "homolog_50.dmnd")

    tmap_p = s_dir / "foldseek_target_unseen_map.json"
    fs_db_pref = s_dir / "foldseek_target_db/shield_db"
    if require_layer3 or fs_db_pref.is_file():
        if not tmap_p.is_file() or int(tmap_p.stat().st_size) == 0:
            raise RuntimeError(f"Missing or empty Foldseek target mapping file: {tmap_p}")
        tmap_doc = json.loads(tmap_p.read_text(encoding="utf-8"))
        validate_foldseek_shield_targets(s_dir / "bin/foldseek", fs_db_pref, tmap_doc)

    # Reuse precomputed hashes from shield_manifest.json when size matches, else compute streaming SHA-256
    precomputed: dict[str, Mapping[str, Any]] = {}
    sm_path = s_dir / "shield_manifest.json"
    if sm_path.is_file():
        try:
            sm_doc = json.loads(sm_path.read_text(encoding="utf-8"))
            if isinstance(sm_doc.get("shield_files"), Mapping):
                precomputed = dict(sm_doc["shield_files"])
        except Exception:
            precomputed = {}

    mandatory_rels = [
        "holdout_sha256.bin",
        "strict_30.dmnd",
        "homolog_50.dmnd",
    ]
    if require_layer3:
        mandatory_rels.extend(
            [
                "foldseek_target_unseen_map.json",
                "foldseek_target_db/shield_db",
                "foldseek_target_db/shield_db.index",
            ]
        )
    optional_rels = [
        "strict_30.fasta",
        "homolog_50.fasta",
        "layer1_forbidden_sigs.txt",
        "foldseek_target_unseen_map.json",
        "foldseek_target_db/shield_db",
        "foldseek_target_db/shield_db.index",
        "shield_manifest.json",
    ]

    out: dict[str, dict[str, Any]] = {}
    seen_rels: set[str] = set()
    for rel in [*mandatory_rels, *optional_rels]:
        if rel in seen_rels:
            continue
        seen_rels.add(rel)
        fp = s_dir / rel
        is_req = rel in mandatory_rels
        if not fp.is_file():
            if is_req:
                raise RuntimeError(f"Missing mandatory decontamination shield file: {fp}")
            continue
        sz = int(fp.stat().st_size)
        if sz <= 0 and is_req:
            raise RuntimeError(f"Empty mandatory decontamination shield file (size == 0): {fp}")
        pre = precomputed.get(rel)
        if (
            isinstance(pre, Mapping)
            and int(pre.get("size_bytes", -1)) == sz
            and isinstance(pre.get("sha256"), str)
            and len(str(pre["sha256"])) == 64
        ):
            sha = str(pre["sha256"])
        else:
            sha = sha256_file(fp)
        out[rel] = {"size_bytes": sz, "sha256": sha}
    return out


def run_diamond_against_prebuilt_dmnd(
    diamond_bin: Path,
    query_fasta: Path,
    dmnd_path: Path,
    work_dir: Path,
    *,
    tag: str,
    min_pident: float,
    check_twilight_evalue: bool,
    threads: int = 24,
) -> tuple[set[str], int, float]:
    """Screen `query_fasta` against a pre-built `.dmnd` database with `--masking 0` (strictly fail-fast)."""
    validate_diamond_shield_db(diamond_bin, dmnd_path)
    if not query_fasta.is_file() or query_fasta.stat().st_size == 0:
        return set(), 0, 0.0

    threads_capped = max(1, min(24, int(threads)))
    hits_path = work_dir / f"{tag}_hits.tsv"
    tmp_sub = work_dir / f"{tag}_dmd_tmp"
    shutil.rmtree(tmp_sub, ignore_errors=True)
    tmp_sub.mkdir(parents=True, exist_ok=True)

    use_ultra = bool(check_twilight_evalue) or float(min_pident) < 45.0
    sens_flag = "--ultra-sensitive" if use_ultra else "--sensitive"
    max_targets = "50" if use_ultra else "5"

    cmd = [
        str(diamond_bin),
        "blastp",
        sens_flag,
        "--masking",
        "0",
        "-b",
        "0.4",
        "-c",
        "1",
        "-p",
        str(threads_capped),
        "-q",
        str(query_fasta),
        "-d",
        str(dmnd_path),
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
    try:
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp_sub, ignore_errors=True)

    purged: set[str] = set()
    max_pident_by_q: dict[str, float] = {}
    n_hits = 0
    if hits_path.is_file():
        with hits_path.open("r", encoding="utf-8", buffering=1 << 20) as fh:
            for line in fh:
                n_hits += 1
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
        hits_path.unlink(missing_ok=True)

    max_kept = max((pid for qid, pid in max_pident_by_q.items() if qid not in purged), default=0.0)
    return purged, n_hits, float(max_kept)


def screen_batch_layer2_diamond(
    diamond_bin: Path,
    query_pairs: Sequence[tuple[str, str]],
    strict30_dmnd: Path,
    homolog50_dmnd: Path,
    work_dir: Path,
    *,
    threads: int = 24,
    tag_prefix: str = "l2_batch",
) -> dict[str, Any]:
    """Screen `(qid, sequence)` batch against `strict_30.dmnd` (`<30%` + twilight) and `homolog_50.dmnd` (`<50%`)."""
    validate_diamond_shield_db(diamond_bin, strict30_dmnd)
    validate_diamond_shield_db(diamond_bin, homolog50_dmnd)
    if not query_pairs:
        return {
            "evicted_strict_30": set(),
            "evicted_homolog_50": set(),
            "evicted_all": set(),
            "max_kept_pident_vs_strict_30": 0.0,
            "max_kept_pident_vs_homolog_50": 0.0,
        }
    work_dir.mkdir(parents=True, exist_ok=True)
    q_fasta = work_dir / f"{tag_prefix}_q.fasta"
    with q_fasta.open("w", encoding="utf-8", buffering=1 << 20) as fh:
        for qid, sq in query_pairs:
            fh.write(f">{qid}\n{sq}\n")
    try:
        ev30, _, max30 = run_diamond_against_prebuilt_dmnd(
            diamond_bin,
            q_fasta,
            strict30_dmnd,
            work_dir,
            tag=f"{tag_prefix}_s30",
            min_pident=30.0,
            check_twilight_evalue=True,
            threads=threads,
        )
        ev50, _, max50 = run_diamond_against_prebuilt_dmnd(
            diamond_bin,
            q_fasta,
            homolog50_dmnd,
            work_dir,
            tag=f"{tag_prefix}_h50",
            min_pident=50.0,
            check_twilight_evalue=False,
            threads=threads,
        )
    finally:
        q_fasta.unlink(missing_ok=True)

    return {
        "evicted_strict_30": ev30,
        "evicted_homolog_50": ev50,
        "evicted_all": ev30 | ev50,
        "max_kept_pident_vs_strict_30": round(max30, 4),
        "max_kept_pident_vs_homolog_50": round(max50, 4),
    }


def _align_foldseek_3di_tokens(
    seq_len: int,
    coords_ncaco: np.ndarray,
    coord_mask: np.ndarray,
    valid_indices: list[int],
    fs_3di: str | None,
) -> np.ndarray:
    from ..core.fold_geometry import discretize_local_3di_fallback, encode_3di_sequence

    if fs_3di is not None and len(fs_3di) == seq_len:
        return encode_3di_sequence(fs_3di)
    ca_xyz = np.asarray(coords_ncaco[:, 1, :], dtype=np.float32)
    fallback_str = discretize_local_3di_fallback(ca_xyz, coord_mask)
    z1 = encode_3di_sequence(fallback_str)
    if fs_3di is not None and len(fs_3di) == len(valid_indices) and len(valid_indices) > 0:
        z1[np.asarray(valid_indices, dtype=np.int64)] = encode_3di_sequence(fs_3di)
    return np.asarray(z1, dtype=np.uint8)


def screen_batch_layer3_foldseek_and_3di(
    foldseek_bin: Path,
    candidates_3d: Sequence[StreamingCandidate3D],
    target_db_or_dir: Path,
    target_is_unseen_map: Mapping[str, bool],
    work_dir: Path,
    *,
    threads: int = 24,
    tm_threshold: float = 0.50,
    lddt_threshold: float = 0.60,
    wt_min_cov: float = 0.50,
    existing_3di_by_b32: Mapping[bytes, np.ndarray] | None = None,
) -> tuple[list[tuple[StreamingCandidate3D, np.ndarray]], dict[str, int]]:
    """Screen candidate 3D batch against Layer-3 Foldseek shield (`TM < 0.50 & LDDT < 0.60`) + extract `uint8 3Di`."""
    validate_foldseek_shield_targets(foldseek_bin, target_db_or_dir, target_is_unseen_map)
    if not candidates_3d:
        return [], {"n_screened": 0, "n_evicted_unseen": 0, "n_evicted_wt": 0, "n_kept": 0}

    threads_capped = max(1, min(24, int(threads)))
    batch_work = Path(tempfile.mkdtemp(prefix="fs_l3_batch_", dir=str(work_dir)))
    cand_dir = batch_work / "cand_pdbs"
    cand_dir.mkdir(parents=True, exist_ok=True)

    try:
        qkey_to_cand: dict[str, StreamingCandidate3D] = {}
        qkey_valid_idx: dict[str, list[int]] = {}
        for idx, cand in enumerate(candidates_3d):
            qkey = f"q_{idx:06d}"
            v_idx = write_ncaco_pdb_for_foldseek(
                cand_dir / f"{qkey}.pdb",
                cand.sequence,
                cand.coords_ncaco,
                cand.coord_mask,
                cand.plddt,
                min_residues=20,
            )
            if v_idx:
                qkey_to_cand[qkey] = cand
                qkey_valid_idx[qkey] = v_idx

        evicted_qkeys: set[str] = set()
        n_ev_unseen = 0
        n_ev_wt = 0

        if qkey_to_cand:
            hits_tsv = batch_work / "hits.tsv"
            tmp_fs = batch_work / "fs_tmp"
            subprocess.run(
                [
                    str(foldseek_bin),
                    "easy-search",
                    str(cand_dir),
                    str(target_db_or_dir),
                    str(hits_tsv),
                    str(tmp_fs),
                    "--threads",
                    str(threads_capped),
                    "--mask",
                    "0",
                    "-s",
                    "7.5",
                    "-e",
                    "10",
                    "--max-seqs",
                    "200",
                    "--split-memory-limit",
                    "1200M",
                    "--format-output",
                    "query,target,alntmscore,qtmscore,ttmscore,lddt,qcov,tcov",
                    "-v",
                    "0",
                ],
                check=True,
            )
            if hits_tsv.is_file():
                with hits_tsv.open("r", encoding="utf-8", buffering=1 << 20) as fh:
                    for line in fh:
                        pts = line.rstrip("\n").split("\t")
                        if len(pts) < 8:
                            continue
                        qkey = pts[0].removesuffix(".pdb")
                        tkey = pts[1].removesuffix(".pdb")
                        if qkey in evicted_qkeys or qkey not in qkey_to_cand:
                            continue
                        alntm, qtm, ttm, lddt, qcov, tcov = (
                            float(pts[2]),
                            float(pts[3]),
                            float(pts[4]),
                            float(pts[5]),
                            float(pts[6]),
                            float(pts[7]),
                        )
                        bad = (
                            (math.isfinite(alntm) and alntm >= float(tm_threshold))
                            or (math.isfinite(qtm) and qtm >= float(tm_threshold))
                            or (math.isfinite(ttm) and ttm >= float(tm_threshold))
                            or (math.isfinite(lddt) and lddt >= float(lddt_threshold))
                        )
                        if not bad:
                            continue
                        if target_is_unseen_map.get(tkey, True):
                            evicted_qkeys.add(qkey)
                            n_ev_unseen += 1
                        elif max(qcov, tcov) >= float(wt_min_cov):
                            evicted_qkeys.add(qkey)
                            n_ev_wt += 1
            shutil.rmtree(tmp_fs, ignore_errors=True)

        need_3di_dir = batch_work / "need_3di"
        need_3di_dir.mkdir(parents=True, exist_ok=True)
        need_keys: list[str] = []
        cached_z1: dict[str, np.ndarray] = {}

        for qkey, cand in qkey_to_cand.items():
            if qkey in evicted_qkeys:
                continue
            prev_z = existing_3di_by_b32.get(cand.seq_sha256_b32) if existing_3di_by_b32 else None
            if prev_z is not None and int(prev_z.shape[0]) == len(cand.sequence):
                cached_z1[qkey] = np.asarray(prev_z, dtype=np.uint8)
            elif cand.precomputed_3di_u8 is not None and int(cand.precomputed_3di_u8.shape[0]) == len(cand.sequence):
                cached_z1[qkey] = np.asarray(cand.precomputed_3di_u8, dtype=np.uint8)
            else:
                os.link(cand_dir / f"{qkey}.pdb", need_3di_dir / f"{qkey}.pdb")
                need_keys.append(qkey)

        raw_3di_map: dict[str, str] = {}
        if need_keys:
            desc_tsv = batch_work / "desc.tsv"
            subprocess.run(
                [
                    str(foldseek_bin),
                    "structureto3didescriptor",
                    str(need_3di_dir),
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
                            raw_3di_map[stem] = cols[2].strip().upper()

        survivors: list[tuple[StreamingCandidate3D, np.ndarray]] = []
        for qkey, cand in qkey_to_cand.items():
            if qkey in evicted_qkeys:
                continue
            if qkey in cached_z1:
                z1_arr = cached_z1[qkey]
            else:
                z1_arr = _align_foldseek_3di_tokens(
                    len(cand.sequence),
                    cand.coords_ncaco,
                    cand.coord_mask,
                    qkey_valid_idx[qkey],
                    raw_3di_map.get(qkey),
                )
            survivors.append((cand, z1_arr))

        return survivors, {
            "n_screened": len(qkey_to_cand),
            "n_evicted_unseen": n_ev_unseen,
            "n_evicted_wt": n_ev_wt,
            "n_kept": len(survivors),
        }
    finally:
        shutil.rmtree(batch_work, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 5. Compact Raw Binary Memmap Shard Writers & Zero-Copy Readers
# --------------------------------------------------------------------------- #


def _write_raw_bin(path: Path, arr: np.ndarray) -> dict[str, Any]:
    c_arr = np.ascontiguousarray(arr)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(memoryview(c_arr))
    return {
        "file": path.name,
        "dtype": str(c_arr.dtype),
        "shape": list(c_arr.shape),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _normalize_shard_evicted_counts(
    evicted_counts: Mapping[str, int] | None,
    *,
    kept_count: int,
) -> dict[str, int]:
    raw = {str(k): int(v) for k, v in (evicted_counts or {}).items()}
    out: dict[str, int] = {
        "l1_exact": int(raw.get("l1_exact", 0)),
        "l1_annotation": int(raw.get("l1_annotation", 0)),
        "l2_diamond": int(raw.get("l2_diamond", 0)),
        "l3_foldseek": int(raw.get("l3_foldseek", 0)),
    }
    for k, v in sorted(raw.items()):
        if k not in out and k != "kept_count":
            out[k] = int(v)
    out["kept_count"] = int(kept_count)
    return out


def write_sequence_megacorpus_shard(
    shard_dir: Path,
    records: Sequence[tuple[np.ndarray, int, int]],
    *,
    shard_id: str,
    source_tag: str = "uniref90_omg50",
    decontamination_shields: Mapping[str, Mapping[str, Any]] | None = None,
    screened_count: int | None = None,
    evicted_counts: Mapping[str, int] | None = None,
    source_records: str | None = None,
    source_cluster_kind: str | None = None,
    min_free_gib: float = 80.0,
    forbid_root_overlay: bool = True,
) -> dict[str, Any]:
    """Write a compact zero-copy `uint8` memmap sequence shard (`tokens.bin`, `offsets.bin`, `family_id.bin`, `seq_hash64.bin`).

    Each element of `records` is `(tokens_u8, family_id_u32, seq_hash64_u64)`, optionally followed by the record's
    source cluster id (`int` or `None`). `source_records` states what the source's records are (one of
    `SOURCE_RECORD_KINDS`). Cluster members carry their source's own cluster id, named by `source_cluster_kind`, in
    `source_cluster_ids.bin` (`uint64`, stored as id + 1 so that 0 always means "no source cluster"), separate from
    the Layer-1 `family_id`; every record must then have one.
    """
    assert_safe_storage_mount(shard_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)
    if source_records is not None and source_records not in SOURCE_RECORD_KINDS:
        raise ValueError(f"source_records must be one of {SOURCE_RECORD_KINDS}, got {source_records!r}")
    if (source_records == "cluster_members") != (source_cluster_kind is not None):
        raise ValueError("source_cluster_kind is required exactly when source_records='cluster_members'")
    n_seq = len(records)
    has_cluster = [len(r) > 3 and r[3] is not None for r in records]
    if source_cluster_kind is not None and not all(has_cluster):
        raise ValueError(f"Shard {shard_id}: {has_cluster.count(False):,} records lack a {source_cluster_kind} id")
    if source_cluster_kind is None and any(has_cluster):
        raise ValueError(f"Shard {shard_id}: records carry source cluster ids but no source_cluster_kind")
    lengths = np.fromiter((int(r[0].size) for r in records), dtype=np.int64, count=n_seq)
    offsets = np.zeros(n_seq + 1, dtype=np.int64)
    if n_seq > 0:
        np.cumsum(lengths, out=offsets[1:])
    total_tokens = int(offsets[-1])

    tokens_flat = np.empty(total_tokens, dtype=np.uint8)
    family_ids = np.empty(n_seq, dtype=np.uint32)
    seq_hashes = np.empty(n_seq, dtype=np.uint64)

    cur = 0
    for i, rec in enumerate(records):
        toks, fid, h64 = rec[0], rec[1], rec[2]
        ln = int(toks.size)
        tokens_flat[cur : cur + ln] = toks
        cur += ln
        family_ids[i] = int(fid) & 0xFFFFFFFF
        seq_hashes[i] = int(h64) & 0xFFFFFFFFFFFFFFFF

    if n_seq > 0 and bool(np.any(tokens_flat > 19)):
        raise ValueError(f"Sequence shard {shard_id} contains non-canonical AA token > 19")

    shard_dir = Path(shard_dir)
    tmp_dir = shard_dir.parent / f".{shard_dir.name}.tmp_{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        f_tok = _write_raw_bin(tmp_dir / "tokens.bin", tokens_flat)
        f_off = _write_raw_bin(tmp_dir / "offsets.bin", offsets)
        f_fam = _write_raw_bin(tmp_dir / "family_id.bin", family_ids)
        f_h64 = _write_raw_bin(tmp_dir / "seq_hash64.bin", seq_hashes)
        source_meta: dict[str, Any] = {} if source_records is None else {"source_records": source_records}
        cluster_files: dict[str, Any] = {}
        if source_cluster_kind is not None:
            cluster_ids = np.fromiter((int(r[3]) + 1 for r in records), dtype=np.uint64, count=n_seq)
            cluster_files["source_cluster_ids"] = _write_raw_bin(tmp_dir / "source_cluster_ids.bin", cluster_ids)
            source_meta["source_cluster_kind"] = str(source_cluster_kind)
            source_meta["n_source_clusters"] = int(np.unique(cluster_ids).size)

        nz_fams = family_ids[family_ids > 0]
        norm_evicted = _normalize_shard_evicted_counts(evicted_counts, kept_count=int(n_seq))
        default_screened = (
            norm_evicted["l1_exact"]
            + norm_evicted["l1_annotation"]
            + norm_evicted["l2_diamond"]
            + norm_evicted["l3_foldseek"]
            + int(n_seq)
        )
        eff_screened = int(screened_count) if screened_count is not None else int(default_screened)
        manifest = {
            "schema": MEGACORPUS_SEQ_SHARD_SCHEMA,
            "shard_id": str(shard_id),
            "source_tag": str(source_tag),
            "created_utc": _now_utc(),
            "n_sequences": int(n_seq),
            "total_tokens": int(total_tokens),
            "n_distinct_annotated_families": int(np.unique(nz_fams).size) if nz_fams.size > 0 else 0,
            "n_dark_sequences": int((family_ids == 0).sum()),
            "decontamination_shields": {str(k): dict(v) for k, v in (decontamination_shields or {}).items()},
            "screened_count": eff_screened,
            "evicted_counts": norm_evicted,
            **source_meta,
            "files": {
                "tokens": f_tok,
                "offsets": f_off,
                "family_id": f_fam,
                "seq_hash64": f_h64,
                **cluster_files,
            },
        }
        assert_no_forbidden_infra_strings(manifest, label="seq_shard_manifest")
        write_json_with_sha256(tmp_dir / "shard_manifest.json", manifest)
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        os.replace(tmp_dir, shard_dir)
        return manifest
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def write_struct3d_megacorpus_shard(
    shard_dir: Path,
    chains: Sequence[tuple[StreamingCandidate3D, np.ndarray]],
    *,
    shard_id: str,
    source_tag: str = "afdb_v6_cath_s40",
    decontamination_shields: Mapping[str, Mapping[str, Any]] | None = None,
    screened_count: int | None = None,
    evicted_counts: Mapping[str, int] | None = None,
    plddt_provenance: str | None = None,
    min_free_gib: float = 80.0,
    forbid_root_overlay: bool = True,
) -> dict[str, Any]:
    """Write a compact zero-copy 4-atom `[N, CA, C, O]` + Foldseek `3Di` binary memmap shard.

    `plddt_provenance=EXPERIMENTAL_PLDDT_PROVENANCE` marks an experimental shard, whose chains must all carry a null
    (NaN) confidence; any other shard is predicted, with NaN only where a chain's confidence is unknown.
    """
    assert_safe_storage_mount(shard_dir, min_free_gib=min_free_gib, forbid_root_overlay=forbid_root_overlay)
    n_chains = len(chains)
    structure_kind = "experimental" if plddt_provenance == EXPERIMENTAL_PLDDT_PROVENANCE else "predicted"
    lengths = np.fromiter((int(c.tokens_u8.size) for c, _ in chains), dtype=np.int64, count=n_chains)
    offsets = np.zeros(n_chains + 1, dtype=np.int64)
    if n_chains > 0:
        np.cumsum(lengths, out=offsets[1:])
    total_res = int(offsets[-1])

    tokens_flat = np.empty(total_res, dtype=np.uint8)
    coords_flat = np.empty((total_res, 4, 3), dtype=np.float16)
    mask_flat = np.empty(total_res, dtype=np.uint8)
    z1_flat = np.empty(total_res, dtype=np.uint8)
    mean_plddt = np.empty(n_chains, dtype=np.float16)
    family_ids = np.empty(n_chains, dtype=np.uint32)
    seq_sha_arr = np.empty((n_chains, 32), dtype=np.uint8)

    cur = 0
    for i, (cand, z1_u8) in enumerate(chains):
        ln = int(cand.tokens_u8.size)
        if int(cand.coords_ncaco.shape[0]) != ln or int(z1_u8.shape[0]) != ln:
            raise ValueError(
                f"Length mismatch in 3D shard {shard_id}: seq={ln}, coords={cand.coords_ncaco.shape}, z1={z1_u8.shape}"
            )
        if len(cand.seq_sha256_b32) != 32:
            raise ValueError(f"Expected 32-byte SHA-256 digest, got {len(cand.seq_sha256_b32)}")
        tokens_flat[cur : cur + ln] = cand.tokens_u8
        coords_flat[cur : cur + ln] = np.asarray(cand.coords_ncaco, dtype=np.float16)
        mask_flat[cur : cur + ln] = np.asarray(cand.coord_mask, dtype=np.uint8)
        z1_flat[cur : cur + ln] = np.asarray(z1_u8, dtype=np.uint8)
        cur += ln
        mean_plddt[i] = np.float16(cand.mean_plddt)
        family_ids[i] = int(cand.family_id_u32) & 0xFFFFFFFF
        seq_sha_arr[i] = np.frombuffer(cand.seq_sha256_b32, dtype=np.uint8)

    if n_chains > 0 and (bool(np.any(tokens_flat > 19)) or bool(np.any(z1_flat > 19))):
        raise ValueError(f"3D shard {shard_id} contains out-of-range AA or 3Di token > 19")
    known_plddt = mean_plddt[np.isfinite(mean_plddt)].astype(np.float32)
    if structure_kind == "experimental" and known_plddt.size > 0:
        raise ValueError(f"Experimental 3D shard {shard_id} has {known_plddt.size} chains with a confidence value")

    shard_dir = Path(shard_dir)
    tmp_dir = shard_dir.parent / f".{shard_dir.name}.tmp_{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        f_tok = _write_raw_bin(tmp_dir / "tokens.bin", tokens_flat)
        f_off = _write_raw_bin(tmp_dir / "offsets.bin", offsets)
        f_crd = _write_raw_bin(tmp_dir / "coords_ncaco.bin", coords_flat)
        f_msk = _write_raw_bin(tmp_dir / "coord_mask.bin", mask_flat)
        f_z1 = _write_raw_bin(tmp_dir / "z1_3di.bin", z1_flat)
        f_pld = _write_raw_bin(tmp_dir / "mean_plddt.bin", mean_plddt)
        f_fam = _write_raw_bin(tmp_dir / "family_id.bin", family_ids)
        f_sha = _write_raw_bin(tmp_dir / "seq_sha256.bin", seq_sha_arr)

        n_ca_recon = int(sum(1 for c, _ in chains if c.is_ca_reconstructed))
        norm_evicted = _normalize_shard_evicted_counts(evicted_counts, kept_count=int(n_chains))
        default_screened = (
            norm_evicted["l1_exact"]
            + norm_evicted["l1_annotation"]
            + norm_evicted["l2_diamond"]
            + norm_evicted["l3_foldseek"]
            + int(n_chains)
        )
        eff_screened = int(screened_count) if screened_count is not None else int(default_screened)
        manifest = {
            "schema": MEGACORPUS_STRUCT3D_SHARD_SCHEMA,
            "shard_id": str(shard_id),
            "source_tag": str(source_tag),
            "atom_order": list(ATOM_ORDER),
            "created_utc": _now_utc(),
            "n_chains": int(n_chains),
            "n_ca_reconstructed_chains": n_ca_recon,
            "is_ca_reconstructed": bool(n_chains > 0 and n_ca_recon == n_chains),
            "total_residues": int(total_res),
            "structure_kind": structure_kind,
            "n_chains_confidence_null": int(n_chains - known_plddt.size),
            "mean_plddt_avg": round(float(known_plddt.mean()), 3) if known_plddt.size > 0 else None,
            **({"plddt_provenance": str(plddt_provenance)} if plddt_provenance else {}),
            "decontamination_shields": {str(k): dict(v) for k, v in (decontamination_shields or {}).items()},
            "screened_count": eff_screened,
            "evicted_counts": norm_evicted,
            "files": {
                "tokens": f_tok,
                "offsets": f_off,
                "coords_ncaco": f_crd,
                "coord_mask": f_msk,
                "z1_3di": f_z1,
                "mean_plddt": f_pld,
                "family_id": f_fam,
                "seq_sha256": f_sha,
            },
        }
        assert_no_forbidden_infra_strings(manifest, label="struct3d_shard_manifest")
        write_json_with_sha256(tmp_dir / "shard_manifest.json", manifest)
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        os.replace(tmp_dir, shard_dir)
        return manifest
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


# Files a training job reads from a shard. A staged shard directory holds the ones its manifest lists (a sequence shard
# has `source_cluster_ids.bin` only with source clusters), the manifest and its sidecar, and nothing else; the
# sequence digests the index build deduplicates with stay in the corpus.
SEQ_SHARD_TRAINING_FILES: tuple[str, ...] = ("tokens.bin", "offsets.bin", "family_id.bin", "source_cluster_ids.bin")
STRUCT3D_SHARD_TRAINING_FILES: tuple[str, ...] = (
    "tokens.bin",
    "offsets.bin",
    "coords_ncaco.bin",
    "coord_mask.bin",
    "z1_3di.bin",
    "mean_plddt.bin",
    "family_id.bin",
)
SHARD_MANIFEST_FILENAME: str = "shard_manifest.json"
SHARD_MANIFEST_SIDECAR_FILENAME: str = "shard_manifest.json.sha256"


def shard_training_files(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """`{file name: {"size_bytes", "sha256"}}` of the training files a sealed shard manifest lists."""
    schema = manifest.get("schema")
    if schema == MEGACORPUS_SEQ_SHARD_SCHEMA:
        names, optional = SEQ_SHARD_TRAINING_FILES, {"source_cluster_ids.bin"}
    elif schema == MEGACORPUS_STRUCT3D_SHARD_SCHEMA:
        names, optional = STRUCT3D_SHARD_TRAINING_FILES, set()
    else:
        raise ValueError(f"Not a megacorpus shard manifest: schema {schema!r}")
    out = {
        str(f["file"]): {"size_bytes": int(f["size_bytes"]), "sha256": str(f["sha256"])}
        for f in manifest["files"].values()
        if str(f["file"]) in names
    }
    missing = sorted(set(names) - optional - set(out))
    if missing:
        raise ValueError(f"Shard {manifest.get('shard_id')!r} manifest lists no {missing}")
    return out


def verify_sealed_shard_dir(
    shard_dir: Path, *, check_file_hashes: bool = False, files: Collection[str] | None = None
) -> dict[str, Any] | None:
    """Return parsed `shard_manifest.json` iff `.sha256` sidecar and binary file sizes match.

    With `files`, only the manifest's files of those names are checked (a staged shard holds no others).
    """
    m_path = Path(shard_dir) / "shard_manifest.json"
    s_path = Path(shard_dir) / "shard_manifest.json.sha256"
    if not (m_path.is_file() and s_path.is_file()):
        return None
    expected = s_path.read_text(encoding="utf-8").strip().split()
    if not expected or expected[0] != sha256_file(m_path):
        return None
    doc = json.loads(m_path.read_text(encoding="utf-8"))
    for finfo in doc.get("files", {}).values():
        if files is not None and finfo["file"] not in files:
            continue
        fp = Path(shard_dir) / finfo["file"]
        if not fp.is_file() or int(fp.stat().st_size) != int(finfo["size_bytes"]):
            return None
        if check_file_hashes and sha256_file(fp) != finfo["sha256"]:
            return None
    return doc


class SequenceMegacorpusShard:
    """Zero-copy read-only `np.memmap` view over a single `seq_shards/<shard_id>/` directory.

    Opens a directory holding only `SEQ_SHARD_TRAINING_FILES` and the sealed manifest; `seq_hash64` is read on first
    use. `source_cluster_ids` holds each sequence's source cluster id + 1, and zeros when the shard has none.
    """

    def __init__(self, shard_dir: Path) -> None:
        self.shard_dir = Path(shard_dir)
        manifest = verify_sealed_shard_dir(self.shard_dir, files=SEQ_SHARD_TRAINING_FILES)
        if manifest is None or manifest.get("schema") != MEGACORPUS_SEQ_SHARD_SCHEMA:
            raise ValueError(f"Invalid or unsealed sequence megacorpus shard: {self.shard_dir}")
        self.manifest = manifest
        self.shard_id = str(manifest["shard_id"])
        self.n_sequences = int(manifest["n_sequences"])
        self.total_tokens = int(manifest["total_tokens"])
        self.tokens: np.ndarray = (
            np.memmap(self.shard_dir / "tokens.bin", dtype=np.uint8, mode="r", shape=(self.total_tokens,))
            if self.total_tokens > 0
            else np.zeros((0,), dtype=np.uint8)
        )
        self.offsets: np.ndarray = np.memmap(
            self.shard_dir / "offsets.bin", dtype=np.int64, mode="r", shape=(self.n_sequences + 1,)
        )
        self.family_ids: np.ndarray = (
            np.memmap(self.shard_dir / "family_id.bin", dtype=np.uint32, mode="r", shape=(self.n_sequences,))
            if self.n_sequences > 0
            else np.zeros((0,), dtype=np.uint32)
        )
        self.source_cluster_ids: np.ndarray = (
            np.memmap(self.shard_dir / "source_cluster_ids.bin", dtype=np.uint64, mode="r", shape=(self.n_sequences,))
            if manifest.get("source_cluster_kind") is not None and self.n_sequences > 0
            else np.zeros((self.n_sequences,), dtype=np.uint64)
        )

    @cached_property
    def seq_hash64(self) -> np.ndarray:
        if self.n_sequences == 0:
            return np.zeros((0,), dtype=np.uint64)
        return np.memmap(self.shard_dir / "seq_hash64.bin", dtype=np.uint64, mode="r", shape=(self.n_sequences,))


class Struct3DMegacorpusShard:
    """Zero-copy read-only `np.memmap` view over a single `struct3d_shards/<shard_id>/` directory.

    Opens a directory holding only `STRUCT3D_SHARD_TRAINING_FILES` and the sealed manifest; `seq_sha256` is read on
    first use.
    """

    def __init__(self, shard_dir: Path) -> None:
        self.shard_dir = Path(shard_dir)
        manifest = verify_sealed_shard_dir(self.shard_dir, files=STRUCT3D_SHARD_TRAINING_FILES)
        if manifest is None or manifest.get("schema") != MEGACORPUS_STRUCT3D_SHARD_SCHEMA:
            raise ValueError(f"Invalid or unsealed struct3d megacorpus shard: {self.shard_dir}")
        self.manifest = manifest
        self.shard_id = str(manifest["shard_id"])
        self.structure_kind = struct3d_structure_kind(manifest)
        self.n_chains = int(manifest["n_chains"])
        self.total_residues = int(manifest["total_residues"])
        self.tokens: np.ndarray = (
            np.memmap(self.shard_dir / "tokens.bin", dtype=np.uint8, mode="r", shape=(self.total_residues,))
            if self.total_residues > 0
            else np.zeros((0,), dtype=np.uint8)
        )
        self.offsets: np.ndarray = np.memmap(
            self.shard_dir / "offsets.bin", dtype=np.int64, mode="r", shape=(self.n_chains + 1,)
        )
        self.coords_ncaco: np.ndarray = (
            np.memmap(
                self.shard_dir / "coords_ncaco.bin",
                dtype=np.float16,
                mode="r",
                shape=(self.total_residues, 4, 3),
            )
            if self.total_residues > 0
            else np.zeros((0, 4, 3), dtype=np.float16)
        )
        self.coord_mask: np.ndarray = (
            np.memmap(self.shard_dir / "coord_mask.bin", dtype=np.uint8, mode="r", shape=(self.total_residues,))
            if self.total_residues > 0
            else np.zeros((0,), dtype=np.uint8)
        )
        self.z1_3di: np.ndarray = (
            np.memmap(self.shard_dir / "z1_3di.bin", dtype=np.uint8, mode="r", shape=(self.total_residues,))
            if self.total_residues > 0
            else np.zeros((0,), dtype=np.uint8)
        )
        # Per-chain confidence, NaN where null; experimental chains are always null (legacy placeholders hidden).
        self.mean_plddt: np.ndarray = (
            np.memmap(self.shard_dir / "mean_plddt.bin", dtype=np.float16, mode="r", shape=(self.n_chains,))
            if self.n_chains > 0 and self.structure_kind == "predicted"
            else np.full((self.n_chains,), np.nan, dtype=np.float16)
        )
        self.family_ids: np.ndarray = (
            np.memmap(self.shard_dir / "family_id.bin", dtype=np.uint32, mode="r", shape=(self.n_chains,))
            if self.n_chains > 0
            else np.zeros((0,), dtype=np.uint32)
        )

    @cached_property
    def seq_sha256(self) -> np.ndarray:
        if self.n_chains == 0:
            return np.zeros((0, 32), dtype=np.uint8)
        return np.memmap(self.shard_dir / "seq_sha256.bin", dtype=np.uint8, mode="r", shape=(self.n_chains, 32))


# --------------------------------------------------------------------------- #
# 6. Zero-Copy Multi-Shard Dataset & Stratified 40% 3D + 60% Seq DDP Sampler
# --------------------------------------------------------------------------- #


class PanModalMegacorpusDataset(_TorchDataset[dict[str, Any]]):
    """Zero-copy multi-shard `np.memmap` Pan-Modal Megacorpus Dataset.

    Signed `int64` item indexing convention:
      - `item_id >= 0`: sequence pool global index `0 <= item_id < n_seq_items`
      - `item_id < 0`: globally SHA-256-deduplicated 3D pool index `idx_3d = (-item_id) - 1`
    """

    def __init__(
        self,
        megacorpus_root: Path | str,
        *,
        deduplicate_3d_across_shards: bool = True,
        deduplicate_seq_across_shards: bool = False,
    ) -> None:
        self.root = Path(megacorpus_root)
        seq_root = self.root / "seq_shards"
        s3d_root = self.root / "struct3d_shards"

        self.seq_shards: list[SequenceMegacorpusShard] = []
        if seq_root.is_dir():
            for d in sorted(seq_root.iterdir()):
                if d.is_dir() and not d.name.startswith(".") and verify_sealed_shard_dir(d) is not None:
                    sh = SequenceMegacorpusShard(d)
                    if sh.n_sequences > 0:
                        self.seq_shards.append(sh)

        # Order crystal CATH-S40 shards first, then full 4-atom [N, CA, C, O] shards, then CA-reconstructed shards
        raw_3d_items: list[tuple[int, str, Struct3DMegacorpusShard]] = []
        if s3d_root.is_dir():
            for d in sorted(s3d_root.iterdir()):
                if d.is_dir() and not d.name.startswith(".") and verify_sealed_shard_dir(d) is not None:
                    sh3 = Struct3DMegacorpusShard(d)
                    if sh3.n_chains > 0:
                        st_tag = str(sh3.manifest.get("source_tag", "")).lower()
                        is_cath = "cath" in d.name.lower() or "cath" in st_tag
                        is_ca_rec = int(sh3.manifest.get("n_ca_reconstructed_chains", 0)) > 0 or bool(
                            sh3.manifest.get("is_ca_reconstructed", False)
                        )
                        prio = 0 if is_cath else (2 if is_ca_rec else 1)
                        raw_3d_items.append((prio, d.name, sh3))
        raw_3d_items.sort(key=lambda item: (item[0], item[1]))
        self.struct3d_shards: list[Struct3DMegacorpusShard] = [item[2] for item in raw_3d_items]

        # Build sequence pool cumulative shard offsets (zero-copy over memmaps; optional cross-shard hash64 dedup)
        seq_cum = [0]
        for sh in self.seq_shards:
            seq_cum.append(seq_cum[-1] + sh.n_sequences)
        self.seq_shard_cum = np.asarray(seq_cum, dtype=np.int64)
        self.n_seq_total_raw = int(self.seq_shard_cum[-1])

        if deduplicate_seq_across_shards and self.n_seq_total_raw > 0:
            seen_h64: set[int] = set()
            keep_seq: list[int] = []
            act_cum = [0]
            per_shard_locs: list[np.ndarray | None] = []
            act_seq_tok_total = 0
            for s_idx, sh in enumerate(self.seq_shards):
                base = int(self.seq_shard_cum[s_idx])
                offs_sh = sh.offsets
                loc_keep: list[int] = []
                for loc_i, h_val in enumerate(sh.seq_hash64.tolist()):
                    hv = int(h_val)
                    if hv not in seen_h64:
                        seen_h64.add(hv)
                        keep_seq.append(base + loc_i)
                        loc_keep.append(loc_i)
                        act_seq_tok_total += int(offs_sh[loc_i + 1] - offs_sh[loc_i])
                act_cum.append(act_cum[-1] + len(loc_keep))
                per_shard_locs.append(np.asarray(loc_keep, dtype=np.int32))
            self.active_seq_global_indices: np.ndarray | None = np.asarray(keep_seq, dtype=np.int64)
            self._seq_active_offsets = np.asarray(act_cum, dtype=np.int64)
            self._seq_active_local_per_shard = per_shard_locs
            self._total_active_seq_tokens = int(act_seq_tok_total)
        else:
            self.active_seq_global_indices = None
            self._seq_active_offsets = self.seq_shard_cum
            self._seq_active_local_per_shard = [None] * len(self.seq_shards)
            self._total_active_seq_tokens = int(sum(sh.total_tokens for sh in self.seq_shards))

        # Build globally cross-shard deduplicated 3D index `(shard_idx, local_idx)` using `bytes32 seq_sha256`
        s3d_shard_ids: list[int] = []
        s3d_local_ids: list[int] = []
        s3d_lengths: list[np.ndarray] = []
        seen_3d_b32: set[bytes] = set()

        for s_idx, sh3 in enumerate(self.struct3d_shards):
            offs = sh3.offsets
            lens_sh = (offs[1:] - offs[:-1]).astype(np.int32)
            if not deduplicate_3d_across_shards:
                s3d_shard_ids.extend([s_idx] * sh3.n_chains)
                s3d_local_ids.extend(range(sh3.n_chains))
                s3d_lengths.append(lens_sh)
                continue
            kept_loc: list[int] = []
            sha_mat = sh3.seq_sha256
            for loc_i in range(sh3.n_chains):
                digest = bytes(sha_mat[loc_i])
                if digest not in seen_3d_b32:
                    seen_3d_b32.add(digest)
                    s3d_shard_ids.append(s_idx)
                    s3d_local_ids.append(loc_i)
                    kept_loc.append(loc_i)
            if kept_loc:
                s3d_lengths.append(lens_sh[np.asarray(kept_loc, dtype=np.int64)])

        self.struct3d_ref_shard = np.asarray(s3d_shard_ids, dtype=np.int32)
        self.struct3d_ref_local = np.asarray(s3d_local_ids, dtype=np.int32)
        self.struct3d_lengths = (
            np.concatenate(s3d_lengths, axis=0) if s3d_lengths else np.zeros((0,), dtype=np.int32)
        )

    @property
    def n_seq_items(self) -> int:
        if self.active_seq_global_indices is not None:
            return int(self.active_seq_global_indices.size)
        return self.n_seq_total_raw

    @property
    def n_3d_items(self) -> int:
        return int(self.struct3d_ref_shard.size)

    @property
    def total_seq_tokens(self) -> int:
        return int(self._total_active_seq_tokens)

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

    def get_active_seq_shard_view(self, s_idx: int) -> tuple[int, np.ndarray | None]:
        """Return `(active_global_base, active_raw_local_indices_or_None)` for shard `s_idx`."""
        si = int(s_idx)
        return int(self._seq_active_offsets[si]), self._seq_active_local_per_shard[si]

    def _resolve_seq_raw_index(self, seq_item_idx: int) -> tuple[SequenceMegacorpusShard, int]:
        raw_idx = (
            int(self.active_seq_global_indices[seq_item_idx])
            if self.active_seq_global_indices is not None
            else int(seq_item_idx)
        )
        s_idx = int(np.searchsorted(self.seq_shard_cum, raw_idx, side="right")) - 1
        sh = self.seq_shards[s_idx]
        loc_idx = raw_idx - int(self.seq_shard_cum[s_idx])
        return sh, loc_idx

    def get_seq_length(self, seq_item_idx: int) -> int:
        sh, loc = self._resolve_seq_raw_index(seq_item_idx)
        return int(sh.offsets[loc + 1] - sh.offsets[loc])

    def get_item_length(self, item_id: int) -> int:
        iid = int(item_id)
        if iid >= 0:
            return self.get_seq_length(iid)
        idx_3d = self.decode_3d_item_id(iid)
        return int(self.struct3d_lengths[idx_3d])

    def get_seq_family_id(self, seq_item_idx: int) -> int:
        sh, loc = self._resolve_seq_raw_index(seq_item_idx)
        return int(sh.family_ids[loc])

    def __getitem__(self, item_id: int) -> dict[str, Any]:
        iid = int(item_id)
        if iid >= 0:
            sh, loc = self._resolve_seq_raw_index(iid)
            s0 = int(sh.offsets[loc])
            s1 = int(sh.offsets[loc + 1])
            return {
                "item_id": iid,
                "has_3d": False,
                "tokens": np.asarray(sh.tokens[s0:s1], dtype=np.uint8),
                "family_id": int(sh.family_ids[loc]),
                "coords_ncaco": None,
                "coord_mask": None,
                "z1_3di": None,
                "mean_plddt": float("nan"),
            }

        idx_3d = self.decode_3d_item_id(iid)
        sh3 = self.struct3d_shards[int(self.struct3d_ref_shard[idx_3d])]
        loc3 = int(self.struct3d_ref_local[idx_3d])
        s0 = int(sh3.offsets[loc3])
        s1 = int(sh3.offsets[loc3 + 1])
        return {
            "item_id": iid,
            "has_3d": True,
            "tokens": np.asarray(sh3.tokens[s0:s1], dtype=np.uint8),
            "family_id": int(sh3.family_ids[loc3]),
            "coords_ncaco": np.asarray(sh3.coords_ncaco[s0:s1], dtype=np.float32),
            "coord_mask": np.asarray(sh3.coord_mask[s0:s1], dtype=np.bool_),
            "z1_3di": np.asarray(sh3.z1_3di[s0:s1], dtype=np.uint8),
            "mean_plddt": float(sh3.mean_plddt[loc3]),
        }

    def collate_batch(
        self,
        item_ids: Sequence[int] | np.ndarray,
        *,
        max_len: int = 1024,
        pad_aa_id: int = PAD_AA_ID,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Collate a mixed 3D + sequence batch into padded Arena-compatible tensors."""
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
                crd_masked = np.where(msk[:, None, None], crd, np.nan)
                ncaco_buf[r_idx, :ln] = crd_masked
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
            raise RuntimeError("PyTorch is required for PanModalMegacorpusDataset.collate_packed_batch")
        rows = [self[int(i)] for i in item_ids]
        return pack_panmodal_items_ffd(
            rows,
            pack_max_tokens=pack_max_tokens,
            max_seq_len=max_seq_len,
            align_multiple=align_multiple,
            pad_aa_id=pad_aa_id,
            device=device,
        )


def _bin_pack_indices_ffd(
    trunc_lens: Sequence[int],
    *,
    pack_max_tokens: int,
    balance_bins: bool = True,
) -> tuple[list[list[int]], list[int]]:
    """Pack `0 .. len(trunc_lens) - 1` into bins of capacity `pack_max_tokens` via FFD (+ optional LPT balance)."""
    cap = int(pack_max_tokens)
    if cap < 1:
        raise ValueError(f"pack_max_tokens must be >= 1, got {pack_max_tokens}")
    sorted_items = sorted(enumerate(trunc_lens), key=lambda pair: (-int(pair[1]), int(pair[0])))
    ffd_bins: list[list[int]] = []
    ffd_used: list[int] = []
    for orig_i, raw_ln in sorted_items:
        ln = int(raw_ln)
        placed = False
        for b_idx, used in enumerate(ffd_used):
            if used + ln <= cap:
                ffd_bins[b_idx].append(orig_i)
                ffd_used[b_idx] = used + ln
                placed = True
                break
        if not placed:
            ffd_bins.append([orig_i])
            ffd_used.append(ln)

    if balance_bins and len(ffd_bins) >= 2:
        n_bins = len(ffd_bins)
        bal_bins: list[list[int]] = [[] for _ in range(n_bins)]
        bal_used: list[int] = [0] * n_bins
        all_fit = True
        for orig_i, raw_ln in sorted_items:
            ln = int(raw_ln)
            best_b = -1
            best_u = cap + 1
            for b_idx, u_val in enumerate(bal_used):
                if u_val + ln <= cap and u_val < best_u:
                    best_u = u_val
                    best_b = b_idx
            if best_b < 0:
                all_fit = False
                break
            bal_bins[best_b].append(orig_i)
            bal_used[best_b] += ln
        if all_fit and all(len(b) > 0 for b in bal_bins) and max(bal_used) < max(ffd_used):
            return bal_bins, bal_used
    return ffd_bins, ffd_used


def partition_items_into_packed_bins(
    item_ids: Sequence[int] | np.ndarray,
    item_lengths: Sequence[int] | np.ndarray,
    *,
    pack_max_tokens: int = 4096,
    max_seq_len: int = 1024,
) -> list[list[int]]:
    """Partition `item_ids` into First-Fit-Decreasing bins of capacity `pack_max_tokens` without loading tokens."""
    ids_list = [int(i) for i in item_ids]
    if not ids_list:
        return []
    eff_max_seq = max(1, min(int(max_seq_len), int(pack_max_tokens)))
    trunc_lens = [max(1, min(eff_max_seq, int(ln))) for ln in item_lengths]
    if len(trunc_lens) != len(ids_list):
        raise ValueError("item_ids and item_lengths must have identical length")
    bins_idx, _ = _bin_pack_indices_ffd(
        trunc_lens,
        pack_max_tokens=int(pack_max_tokens),
        balance_bins=False,
    )
    return [[ids_list[orig_i] for orig_i in b] for b in bins_idx]


def pack_panmodal_items_ffd(
    rows: Sequence[Mapping[str, Any]],
    *,
    pack_max_tokens: int = 4096,
    max_seq_len: int = 1024,
    align_multiple: int = 128,
    pad_aa_id: int = PAD_AA_ID,
    device: Any = None,
) -> dict[str, Any]:
    """Single-source First-Fit-Decreasing variable-length pan-modal sequence & 4-atom 3D packer."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for pack_panmodal_items_ffd")
    n_docs = len(rows)
    if n_docs == 0:
        raise ValueError("Cannot collate an empty packed batch")
    cap = int(pack_max_tokens)
    if cap < 1:
        raise ValueError(f"pack_max_tokens must be >= 1, got {pack_max_tokens}")
    if int(max_seq_len) < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    eff_max_seq = max(1, min(int(max_seq_len), cap))

    trunc_lens = [max(1, min(eff_max_seq, int(r["tokens"].size))) for r in rows]
    chosen_bins, chosen_used = _bin_pack_indices_ffd(
        trunc_lens,
        pack_max_tokens=cap,
        balance_bins=True,
    )
    b_pack = max(1, len(chosen_bins))
    max_used = max(1, max(chosen_used) if chosen_used else 1)
    align = max(1, int(align_multiple))
    l_pack = min(cap, ((max_used + align - 1) // align) * align)

    tok_buf = np.full((b_pack, l_pack), int(pad_aa_id), dtype=np.int64)
    doc_id_buf = np.full((b_pack, l_pack), -1, dtype=np.int64)
    pos_id_buf = np.zeros((b_pack, l_pack), dtype=np.int64)
    ncaco_buf = np.full((b_pack, l_pack, 4, 3), np.nan, dtype=np.float32)
    z1_buf = np.full((b_pack, l_pack), -1, dtype=np.int64)
    has_3d_buf = np.zeros((n_docs,), dtype=np.bool_)
    fam_buf = np.zeros((n_docs,), dtype=np.int64)

    doc_item_ids: list[int] = []
    doc_spans: list[tuple[int, int, int]] = []
    doc_lengths: list[int] = []

    doc_idx = 0
    for row_b, bin_orig_indices in enumerate(chosen_bins):
        col = 0
        for orig_i in bin_orig_indices:
            row = rows[orig_i]
            ln = trunc_lens[orig_i]
            s0 = col
            s1 = col + ln
            toks = row["tokens"]
            tok_take = min(ln, int(toks.size))
            if tok_take > 0:
                tok_buf[row_b, s0 : s0 + tok_take] = toks[:tok_take].astype(np.int64)
            doc_id_buf[row_b, s0:s1] = doc_idx
            pos_id_buf[row_b, s0:s1] = np.arange(ln, dtype=np.int64)
            fam_buf[doc_idx] = int(row["family_id"])
            if bool(row["has_3d"]):
                has_3d_buf[doc_idx] = True
                if tok_take > 0:
                    crd = row["coords_ncaco"][:tok_take].astype(np.float32)
                    msk = row["coord_mask"][:tok_take]
                    ncaco_buf[row_b, s0 : s0 + tok_take] = np.where(msk[:, None, None], crd, np.nan)
                    z1_slice = row["z1_3di"][:tok_take].astype(np.int64)
                    z1_buf[row_b, s0 : s0 + tok_take] = np.where(msk, z1_slice, -1)
            doc_item_ids.append(int(row["item_id"]))
            doc_spans.append((int(row_b), int(s0), int(s1)))
            doc_lengths.append(int(ln))
            col = s1
            doc_idx += 1

    dev = device if device is not None else torch.device("cpu")
    doc_ids_t = torch.from_numpy(doc_id_buf).to(device=dev, dtype=torch.long)
    coords_ncaco_t = torch.from_numpy(ncaco_buf).to(device=dev, dtype=torch.float32)
    return {
        "targets_aa": torch.from_numpy(tok_buf).to(device=dev, dtype=torch.long),
        "valid_mask": (doc_ids_t >= 0),
        "doc_ids": doc_ids_t,
        "pos_ids": torch.from_numpy(pos_id_buf).to(device=dev, dtype=torch.long),
        "coords_ncaco": coords_ncaco_t,
        "coords_xyz": coords_ncaco_t[:, :, 1, :],
        "z1_targets": torch.from_numpy(z1_buf).to(device=dev, dtype=torch.long),
        "has_3d": torch.from_numpy(has_3d_buf).to(device=dev, dtype=torch.bool),
        "family_ids": torch.from_numpy(fam_buf).to(device=dev, dtype=torch.long),
        "doc_item_ids": doc_item_ids,
        "doc_spans": doc_spans,
        "doc_lengths": doc_lengths,
    }


def estimate_empirical_mean_item_tokens(
    dataset: Any,
    p_3d_batch_ratio: float = 0.40,
    *,
    max_seq_len: int = 1024,
) -> float:
    """Compute empirical mean active residue length `(1 - p_3d) * mean_seq_len + p_3d * mean_3d_len`."""
    n_seq = int(dataset.n_seq_items)
    n_3d = int(dataset.n_3d_items)
    if n_seq <= 0 and n_3d <= 0:
        raise ValueError("Dataset has zero sequence and zero 3D items")
    cap_len = float(max(1, int(max_seq_len)))

    mean_seq_len = (
        min(cap_len, max(1.0, float(dataset.total_seq_tokens) / float(n_seq)))
        if n_seq > 0
        else 0.0
    )
    if n_3d > 0:
        s3d_lens = getattr(dataset, "struct3d_lengths", None)
        if isinstance(s3d_lens, np.ndarray) and s3d_lens.size > 0:
            mean_3d_len = float(np.minimum(s3d_lens, int(max_seq_len)).astype(np.float64).mean())
        else:
            mean_3d_len = min(cap_len, max(1.0, float(dataset.total_3d_residues) / float(n_3d)))
    else:
        mean_3d_len = 0.0

    if n_3d == 0:
        eff_p3d = 0.0
    elif n_seq == 0:
        eff_p3d = 1.0
    else:
        eff_p3d = float(np.clip(p_3d_batch_ratio, 0.0, 1.0))

    return max(1.0, (1.0 - eff_p3d) * mean_seq_len + eff_p3d * mean_3d_len)


def resolve_real_token_global_batch_size(
    dataset: Any,
    *,
    target_global_real_tokens: int,
    p_3d_batch_ratio: float = 0.40,
    num_replicas: int = 1,
    max_seq_len: int = 1024,
) -> int:
    """Compute `global_batch_size` (rounded to a positive multiple of `num_replicas`) delivering `~target_global_real_tokens`."""
    if int(target_global_real_tokens) <= 0:
        raise ValueError(f"target_global_real_tokens must be > 0, got {target_global_real_tokens}")
    ws = max(1, int(num_replicas))
    mean_len = estimate_empirical_mean_item_tokens(
        dataset,
        p_3d_batch_ratio,
        max_seq_len=max_seq_len,
    )
    per_rank_items = max(1, int(round((float(target_global_real_tokens) / mean_len) / float(ws))))
    return per_rank_items * ws


def _interleave_3d_and_seq_evenly(ids_3d: np.ndarray, ids_seq: np.ndarray) -> np.ndarray:
    """Interleave `n_3d` and `n_seq` items uniformly so `batch[rank::world_size]` is balanced across all DDP ranks."""
    n_3d = int(ids_3d.size)
    n_seq = int(ids_seq.size)
    total = n_3d + n_seq
    if n_3d == 0:
        return ids_seq.copy()
    if n_seq == 0:
        return ids_3d.copy()
    out = np.empty(total, dtype=np.int64)
    # Exact Bresenham slot placement for 3D items across [0, total)
    slots_3d = np.floor((np.arange(n_3d, dtype=np.float64) + 0.5) * float(total) / float(n_3d)).astype(np.int64)
    slots_3d = np.clip(slots_3d, 0, total - 1)
    used = np.zeros(total, dtype=np.bool_)
    for idx_k, s in enumerate(slots_3d.tolist()):
        pos = int(s)
        while pos < total and used[pos]:
            pos += 1
        if pos >= total:
            pos = int(s)
            while pos >= 0 and used[pos]:
                pos -= 1
        used[pos] = True
        out[pos] = ids_3d[idx_k]
    out[~used] = ids_seq
    return out


def _keep_within_cap(
    keys: np.ndarray, cap: int, known_k: np.ndarray, known_v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mask of the first `cap` occurrences of each key in `keys`, counting those earlier calls already took.

    `known_k` (sorted keys) and `known_v` (how many of each were taken) carry the count across calls; the updated
    pair is returned with the mask.
    """
    order = np.argsort(keys, kind="mergesort")
    k_sorted = keys[order]
    uniq, first, cnts = np.unique(k_sorted, return_index=True, return_counts=True)
    intra_rank = np.arange(k_sorted.size, dtype=np.int64) - np.repeat(first, cnts)
    if known_k.size > 0:
        ins = np.searchsorted(known_k, uniq)
        safe = np.minimum(ins, known_k.size - 1)
        found = (ins < known_k.size) & (known_k[safe] == uniq)
        prior = np.where(found, known_v[safe], 0)
    else:
        ins = np.zeros(uniq.size, dtype=np.int64)
        found = np.zeros(uniq.size, dtype=bool)
        prior = np.zeros(uniq.size, dtype=known_v.dtype)
    rem = np.maximum(0, int(cap) - prior)
    keep = np.zeros(keys.size, dtype=np.bool_)
    keep[order[intra_rank < np.repeat(rem, cnts)]] = True
    added = np.minimum(cnts, rem).astype(known_v.dtype)
    if bool(found.any()):
        known_v[ins[found]] += added[found]
    new = ~found
    if bool(new.any()):
        known_k = np.insert(known_k, ins[new], uniq[new])
        known_v = np.insert(known_v, ins[new], added[new])
    return keep, known_k, known_v


class StratifiedPanModalMegacorpusSampler(_TorchSampler[list[int]]):
    """Length-bucketed DDP batch sampler drawing `p_3d_batch_ratio` (`40%`) 3D + `60%` superfamily-balanced sequences.

    Guarantees:
      1. Every global batch draws exact `round(global_batch_size * p_3d_batch_ratio)` items from the
         zero-leakage 4-atom 3D pool (cycling cleanly with fresh epoch permutations so 3D gradients
         never starve across `18B–25B+` sequence sweeps) and the remaining `60%` from the
         superfamily-balanced sequence pool.
      2. Within each window of `length_bucket_window` batches, 3D and sequence items are sorted by
         length (`±4` residue jitter) and paired by matching length quantile so sequence-only and
         3D items in the same batch share tightly matched lengths.
      3. Within every batch, 3D and sequence items are Bresenham-interleaved prior to DDP rank
         striping (`batch[rank::num_replicas]`), ensuring every rank on `64xA100` receives continuous
         3D supervision on every optimizer step.
    """

    def __init__(
        self,
        dataset: PanModalMegacorpusDataset,
        *,
        global_batch_size: int | None = None,
        target_global_real_tokens: int | None = None,
        max_seq_len: int = 1024,
        p_3d_batch_ratio: float = 0.40,
        num_replicas: int = 1,
        rank: int = 0,
        steps_per_epoch: int | None = None,
        max_per_family_per_epoch: int = 64,
        dark_keep_fraction: float = 0.35,
        length_bucket_window: int = 64,
        balance_packed_step_tokens: bool | None = None,
        seed: int = 20261207,
    ) -> None:
        if int(num_replicas) < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not (0.0 <= float(p_3d_batch_ratio) <= 1.0):
            raise ValueError(f"p_3d_batch_ratio must lie in [0.0, 1.0], got {p_3d_batch_ratio}")
        if not (0 <= int(rank) < int(num_replicas)):
            raise ValueError(f"rank {rank} out of range for num_replicas={num_replicas}")
        if dataset.n_3d_items == 0 and dataset.n_seq_items == 0:
            raise ValueError("PanModalMegacorpusDataset has zero sequence and zero 3D items")

        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.p_3d_batch_ratio = float(p_3d_batch_ratio)
        self.max_seq_len = max(1, int(max_seq_len))
        self.empirical_mean_item_tokens = estimate_empirical_mean_item_tokens(
            dataset,
            self.p_3d_batch_ratio,
            max_seq_len=self.max_seq_len,
        )

        if target_global_real_tokens is not None:
            if int(target_global_real_tokens) <= 0:
                raise ValueError(
                    f"target_global_real_tokens must be > 0 when provided, got {target_global_real_tokens}"
                )
            self.target_global_real_tokens: int | None = int(target_global_real_tokens)
            resolved_gbs = resolve_real_token_global_batch_size(
                dataset,
                target_global_real_tokens=self.target_global_real_tokens,
                p_3d_batch_ratio=self.p_3d_batch_ratio,
                num_replicas=self.num_replicas,
                max_seq_len=self.max_seq_len,
            )
        else:
            if global_batch_size is None:
                raise ValueError("Either global_batch_size or target_global_real_tokens must be provided")
            self.target_global_real_tokens = None
            resolved_gbs = int(global_batch_size)

        if resolved_gbs < self.num_replicas or (resolved_gbs % self.num_replicas) != 0:
            raise ValueError(
                f"global_batch_size ({resolved_gbs}) must be a positive multiple of num_replicas ({self.num_replicas})"
            )

        self.global_batch_size = resolved_gbs
        self.per_rank_batch_size = self.global_batch_size // self.num_replicas
        self.estimated_global_real_tokens = float(self.global_batch_size) * self.empirical_mean_item_tokens
        self.max_per_family_per_epoch = max(1, int(max_per_family_per_epoch))
        self.dark_keep_fraction = float(np.clip(dark_keep_fraction, 0.01, 1.0))
        self.length_bucket_window = max(1, int(length_bucket_window))
        self.balance_packed_step_tokens = (
            (self.target_global_real_tokens is not None)
            if balance_packed_step_tokens is None
            else bool(balance_packed_step_tokens)
        )
        self.seed = int(seed)
        self.epoch = 0

        if self.dataset.n_3d_items == 0:
            self.n_3d_per_batch = 0
        elif self.dataset.n_seq_items == 0:
            self.n_3d_per_batch = self.global_batch_size
        else:
            self.n_3d_per_batch = int(round(self.global_batch_size * self.p_3d_batch_ratio))
            if self.p_3d_batch_ratio > 0.0:
                self.n_3d_per_batch = max(1, min(self.global_batch_size - 1, self.n_3d_per_batch))
        self.n_seq_per_batch = self.global_batch_size - self.n_3d_per_batch

        if steps_per_epoch is not None:
            self._steps_per_epoch = max(1, int(steps_per_epoch))
        elif self.n_seq_per_batch > 0 and self.dataset.n_seq_items > 0:
            self._steps_per_epoch = max(1, self.dataset.n_seq_items // self.n_seq_per_batch)
        else:
            self._steps_per_epoch = max(1, self.dataset.n_3d_items // max(1, self.n_3d_per_batch))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self._steps_per_epoch

    def _sample_superfamily_balanced_seq_pool(
        self,
        rng: np.random.Generator,
        needed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw `needed` superfamily-balanced sequence global indices and their lengths without loading tokens."""
        if needed <= 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int32)

        # Vectorized C-speed shard metadata pass (`family_ids` & `offsets` memmaps only — zero Python sequence loops)
        # in randomized shard order with exact cross-shard per-superfamily epoch cap `max_per_family_per_epoch`.
        shard_order = rng.permutation(len(self.dataset.seq_shards)).tolist()
        known_k = np.zeros((0,), dtype=np.uint32)
        known_v = np.zeros((0,), dtype=np.int32)
        chosen_global: list[np.ndarray] = []
        chosen_lengths: list[np.ndarray] = []
        cap = int(self.max_per_family_per_epoch)

        for s_idx in shard_order:
            sh = self.dataset.seq_shards[int(s_idx)]
            active_base, active_raw_locs = self.dataset.get_active_seq_shard_view(int(s_idx))
            n_act = sh.n_sequences if active_raw_locs is None else int(active_raw_locs.size)
            if n_act == 0:
                continue
            act_perm = rng.permutation(n_act).astype(np.int32)
            raw_perm = act_perm if active_raw_locs is None else active_raw_locs[act_perm]
            fids_all = np.asarray(sh.family_ids, dtype=np.uint32)
            offs_all = np.asarray(sh.offsets, dtype=np.int64)
            fids_sh = fids_all[raw_perm]
            lens_perm = (offs_all[raw_perm + 1] - offs_all[raw_perm]).astype(np.int32)

            keep_mask = np.zeros(n_act, dtype=np.bool_)
            dark_mask = fids_sh == 0
            if bool(dark_mask.any()):
                if self.dark_keep_fraction >= 1.0:
                    keep_mask[dark_mask] = True
                else:
                    keep_mask[dark_mask] = rng.random(int(dark_mask.sum())) <= self.dark_keep_fraction

            pos_idx = np.flatnonzero(~dark_mask)
            if pos_idx.size > 0:
                keep_pos, known_k, known_v = _keep_within_cap(fids_sh[pos_idx], cap, known_k, known_v)
                keep_mask[pos_idx[keep_pos]] = True

            if bool(keep_mask.any()):
                chosen_global.append(int(active_base) + act_perm[keep_mask].astype(np.int64))
                chosen_lengths.append(lens_perm[keep_mask])

        if chosen_global:
            chosen_arr = np.concatenate(chosen_global, axis=0)
            len_arr = np.concatenate(chosen_lengths, axis=0)
        else:
            # Fallback if dark_keep_fraction filtered everything on a tiny synthetic shard
            all_g = np.arange(self.dataset.n_seq_items, dtype=np.int64)
            rng.shuffle(all_g)
            chosen_arr = all_g
            len_arr = np.asarray([self.dataset.get_seq_length(int(i)) for i in all_g.tolist()], dtype=np.int32)

        # Shuffle across shards and cycle with fresh permutations if `needed > chosen_arr.size`
        out_ids = np.empty(needed, dtype=np.int64)
        out_lens = np.empty(needed, dtype=np.int32)
        filled = 0
        while filled < needed:
            p = rng.permutation(chosen_arr.size)
            take = min(int(p.size), needed - filled)
            sel = p[:take]
            out_ids[filled : filled + take] = chosen_arr[sel]
            out_lens[filled : filled + take] = len_arr[sel]
            filled += take
        return out_ids, out_lens

    def _sample_3d_pool(self, rng: np.random.Generator, needed: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw `needed` negative-encoded 3D item IDs cycling through fresh permutations of the 3D pool."""
        if needed <= 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int32)
        n3 = self.dataset.n_3d_items
        out_ids = np.empty(needed, dtype=np.int64)
        out_lens = np.empty(needed, dtype=np.int32)
        filled = 0
        while filled < needed:
            perm = rng.permutation(n3)
            take = min(n3, needed - filled)
            sel = perm[:take]
            out_ids[filled : filled + take] = -sel.astype(np.int64) - 1
            out_lens[filled : filled + take] = self.dataset.struct3d_lengths[sel]
            filled += take
        return out_ids, out_lens

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.Generator(np.random.PCG64([self.seed, self.epoch, 0x5335A100]))
        total_steps = self._steps_per_epoch
        total_3d = total_steps * self.n_3d_per_batch
        total_seq = total_steps * self.n_seq_per_batch

        ids_3d_all, lens_3d_all = self._sample_3d_pool(rng, total_3d)
        ids_seq_all, lens_seq_all = self._sample_superfamily_balanced_seq_pool(rng, total_seq)
        yield from self._iter_window_batches(rng, ids_3d_all, lens_3d_all, ids_seq_all, lens_seq_all, total_steps)

    def _iter_window_batches(
        self,
        rng: np.random.Generator,
        ids_3d_all: np.ndarray,
        lens_3d_all: np.ndarray,
        ids_seq_all: np.ndarray,
        lens_seq_all: np.ndarray,
        total_steps: int,
    ) -> Iterator[list[int]]:
        """This rank's slice of `total_steps` global batches cut from the epoch's pools in length-bucketed windows."""
        win = self.length_bucket_window
        for step_start in range(0, total_steps, win):
            w_steps = min(win, total_steps - step_start)
            s3_0 = step_start * self.n_3d_per_batch
            s3_1 = (step_start + w_steps) * self.n_3d_per_batch
            sq_0 = step_start * self.n_seq_per_batch
            sq_1 = (step_start + w_steps) * self.n_seq_per_batch

            w_3d = ids_3d_all[s3_0:s3_1]
            w_3d_len = lens_3d_all[s3_0:s3_1]
            if w_3d.size > 0:
                ord_3d = np.argsort(-(w_3d_len.astype(np.float64) + rng.uniform(-4.0, 4.0, size=w_3d.size)))
                w_3d = w_3d[ord_3d]

            w_sq = ids_seq_all[sq_0:sq_1]
            w_sq_len = lens_seq_all[sq_0:sq_1]
            if w_sq.size > 0:
                ord_sq = np.argsort(-(w_sq_len.astype(np.float64) + rng.uniform(-4.0, 4.0, size=w_sq.size)))
                w_sq = w_sq[ord_sq]

            # Shuffle batch execution order within the length-bucketed window so step-to-step length doesn't sawtooth
            batch_order = rng.permutation(w_steps).tolist()
            for b_i in batch_order:
                if self.balance_packed_step_tokens:
                    b_3d = w_3d[b_i::w_steps]
                    b_sq = w_sq[b_i::w_steps]
                else:
                    b_3d = w_3d[b_i * self.n_3d_per_batch : (b_i + 1) * self.n_3d_per_batch]
                    b_sq = w_sq[b_i * self.n_seq_per_batch : (b_i + 1) * self.n_seq_per_batch]
                global_batch = _interleave_3d_and_seq_evenly(b_3d, b_sq)
                rank_slice = global_batch[self.rank :: self.num_replicas]
                yield rank_slice.tolist()


class BudgetedEpochPanModalSampler(StratifiedPanModalMegacorpusSampler):
    """One traversal per epoch of a fresh sequence pool drawn under explicit per-component token budgets.

    Every sequence belongs to one component: `annotated_family` (it has a Layer-1 family id), `source_cluster` (no
    family, but a cluster id of its source) or `cluster_less`. For each epoch the pool takes from every component
    a random subset within the per-family and per-cluster caps whose training tokens fill that component's budget
    (`None`: everything the caps allow; `0`: nothing), is shuffled once and consumed without repetition, so the
    epoch has as many steps as the pool has full batches and no sequence is seen twice in it. A budget the dataset
    cannot fill is an error; it is never met by repetition. Structure chains keep cycling through fresh
    permutations of their pool at `p_3d_batch_ratio` documents per batch.

    `epoch_pool_summary` describes the current epoch's pool per component (candidates under the caps and what was
    taken, in documents and tokens), and for structure chains how many the dataset holds and how many draws the
    epoch makes of them: more draws than chains means chains repeat inside the epoch.
    """

    def __init__(
        self,
        dataset: PanModalMegacorpusDataset,
        *,
        sequence_token_budgets: Mapping[str, int | None],
        max_per_source_cluster_per_epoch: int,
        **kwargs: Any,
    ) -> None:
        if "steps_per_epoch" in kwargs or "dark_keep_fraction" in kwargs:
            raise ValueError("the epoch length and the family-less share follow from sequence_token_budgets")
        super().__init__(dataset, **kwargs)
        if set(sequence_token_budgets) != set(SEQUENCE_COMPONENTS):
            raise ValueError(
                f"sequence_token_budgets needs exactly {list(SEQUENCE_COMPONENTS)}, got {sorted(sequence_token_budgets)}"
            )
        if self.n_seq_per_batch < 1:
            raise ValueError("a budgeted epoch needs at least one sequence per batch")
        self.sequence_token_budgets: dict[str, int | None] = {
            name: (None if sequence_token_budgets[name] is None else int(sequence_token_budgets[name]))
            for name in SEQUENCE_COMPONENTS
        }
        if any(b is not None and b < 0 for b in self.sequence_token_budgets.values()):
            raise ValueError(f"sequence_token_budgets must be >= 0 or None, got {self.sequence_token_budgets}")
        self.max_per_source_cluster_per_epoch = max(1, int(max_per_source_cluster_per_epoch))
        self.epoch_pool_summary: dict[str, dict[str, int]] = {}
        self._pool: tuple[int, np.ndarray, np.ndarray] | None = None

    def _epoch_sequence_pool(self) -> tuple[np.ndarray, np.ndarray]:
        """The current epoch's sequence documents (global indices and lengths) in consumption order."""
        if self._pool is not None and self._pool[0] == self.epoch:
            return self._pool[1], self._pool[2]
        rng = np.random.Generator(np.random.PCG64([self.seed, self.epoch, 0x5335A101]))
        wanted = {name for name, budget in self.sequence_token_budgets.items() if budget != 0}
        cand_ids: dict[str, list[np.ndarray]] = {name: [] for name in SEQUENCE_COMPONENTS}
        cand_lens: dict[str, list[np.ndarray]] = {name: [] for name in SEQUENCE_COMPONENTS}
        family_k, family_v = np.zeros((0,), dtype=np.uint32), np.zeros((0,), dtype=np.int32)
        cluster_k, cluster_v = np.zeros((0,), dtype=np.uint64), np.zeros((0,), dtype=np.int32)

        # One pass over the shards' metadata (family ids, cluster ids, offsets) in a seeded order; no tokens are read
        for s_idx in rng.permutation(len(self.dataset.seq_shards)).tolist():
            sh = self.dataset.seq_shards[int(s_idx)]
            active_base, active_raw_locs = self.dataset.get_active_seq_shard_view(int(s_idx))
            n_act = sh.n_sequences if active_raw_locs is None else int(active_raw_locs.size)
            if n_act == 0:
                continue
            act_perm = rng.permutation(n_act).astype(np.int64)
            raw_perm = act_perm if active_raw_locs is None else active_raw_locs[act_perm]
            family = np.asarray(sh.family_ids, dtype=np.uint32)[raw_perm]
            cluster = np.asarray(sh.source_cluster_ids, dtype=np.uint64)[raw_perm]
            offs = np.asarray(sh.offsets, dtype=np.int64)
            lens = np.minimum(offs[raw_perm + 1] - offs[raw_perm], self.max_seq_len).astype(np.int32)

            in_family = family != 0
            in_cluster = ~in_family & (cluster != 0)
            taken: dict[str, np.ndarray] = {"cluster_less": np.flatnonzero(~in_family & ~in_cluster)}
            idx = np.flatnonzero(in_family)
            if idx.size > 0 and "annotated_family" in wanted:
                keep, family_k, family_v = _keep_within_cap(family[idx], self.max_per_family_per_epoch, family_k, family_v)
                taken["annotated_family"] = idx[keep]
            idx = np.flatnonzero(in_cluster)
            if idx.size > 0 and "source_cluster" in wanted:
                keep, cluster_k, cluster_v = _keep_within_cap(
                    cluster[idx], self.max_per_source_cluster_per_epoch, cluster_k, cluster_v
                )
                taken["source_cluster"] = idx[keep]
            for name, pos in taken.items():
                if name in wanted and pos.size > 0:
                    cand_ids[name].append(int(active_base) + act_perm[pos])
                    cand_lens[name].append(lens[pos])

        pool_ids: list[np.ndarray] = []
        pool_lens: list[np.ndarray] = []
        summary: dict[str, dict[str, int]] = {}
        for name in SEQUENCE_COMPONENTS:
            ids = np.concatenate(cand_ids[name]) if cand_ids[name] else np.zeros((0,), dtype=np.int64)
            lens = np.concatenate(cand_lens[name]) if cand_lens[name] else np.zeros((0,), dtype=np.int32)
            order = rng.permutation(ids.size)
            ids, lens = ids[order], lens[order]
            budget = self.sequence_token_budgets[name]
            n_take = int(ids.size)
            if budget is not None:
                cum = np.cumsum(lens, dtype=np.int64)
                supplied = int(cum[-1]) if cum.size > 0 else 0
                if supplied < budget:
                    raise ValueError(
                        f"epoch {self.epoch}: component {name!r} supplies {supplied:,} tokens in {ids.size:,} sequences "
                        f"under the caps, short of its budget of {budget:,}; lower the budget, raise the cap or stage more"
                    )
                n_take = int(np.searchsorted(cum, budget, side="left")) + 1 if budget > 0 else 0
            summary[name] = {
                "candidate_documents": int(ids.size),
                "candidate_tokens": int(lens.sum(dtype=np.int64)),
                "documents": n_take,
                "tokens": int(lens[:n_take].sum(dtype=np.int64)),
            }
            pool_ids.append(ids[:n_take])
            pool_lens.append(lens[:n_take])

        ids_all, lens_all = np.concatenate(pool_ids), np.concatenate(pool_lens)
        steps = int(ids_all.size) // self.n_seq_per_batch
        if steps < 1:
            raise ValueError(
                f"epoch {self.epoch}: a pool of {ids_all.size:,} sequences does not fill one batch of {self.n_seq_per_batch:,}"
            )
        order = rng.permutation(ids_all.size)[: steps * self.n_seq_per_batch]
        summary[STRUCTURE_COMPONENT] = {
            "candidate_documents": int(self.dataset.n_3d_items),
            "documents": steps * self.n_3d_per_batch,
        }
        self.epoch_pool_summary = summary
        self._pool = (self.epoch, ids_all[order], lens_all[order])
        return self._pool[1], self._pool[2]

    def __len__(self) -> int:
        return int(self._epoch_sequence_pool()[0].size) // self.n_seq_per_batch

    def __iter__(self) -> Iterator[list[int]]:
        ids_seq_all, lens_seq_all = self._epoch_sequence_pool()
        total_steps = int(ids_seq_all.size) // self.n_seq_per_batch
        rng = np.random.Generator(np.random.PCG64([self.seed, self.epoch, 0x5335A100]))
        ids_3d_all, lens_3d_all = self._sample_3d_pool(rng, total_steps * self.n_3d_per_batch)
        yield from self._iter_window_batches(rng, ids_3d_all, lens_3d_all, ids_seq_all, lens_seq_all, total_steps)


__all__ = [
    "AFDB_CLUSTER_V6_REPS_TSV_URL",
    "ALPHAFOLD_CDN_PDB_V6_TEMPLATE",
    "ATOM_ORDER",
    "AfdbTarWorkItem",
    "BudgetedEpochPanModalSampler",
    "CANONICAL_EBI_AFDB_V6_TARBALLS",
    "CANONICAL_EBI_AFDB_V6_UP_TARBALLS",
    "EBI_AFDB_V6_BASE_URL",
    "FOLDSEEK_AFDB50_TAR_URL",
    "FOLDSEEK_AFDB_PROTEOME_TAR_URL",
    "FOLDSEEK_AFDB_SWISSPROT_TAR_URL",
    "FOLDSEEK_DATABASES_BASE_URL",
    "CompactAccessionMap",
    "Layer1ShieldIndex",
    "MEGACORPUS_PROGRESS_SCHEMA",
    "MEGACORPUS_SEQ_SHARD_SCHEMA",
    "MEGACORPUS_SHIELD_MANIFEST_SCHEMA",
    "MEGACORPUS_STRUCT3D_SHARD_SCHEMA",
    "OMG_PROT50_HF_MIRROR_TEMPLATE",
    "OMG_PROT50_HF_OFFICIAL_TEMPLATE",
    "OMG_PROT50_NUM_SHARDS",
    "PanModalMegacorpusDataset",
    "SWISSPROT_AFDB_V6_TARBALL",
    "SEQ_SHARD_TRAINING_FILES",
    "SHARD_MANIFEST_FILENAME",
    "SHARD_MANIFEST_SIDECAR_FILENAME",
    "STRUCT3D_SHARD_TRAINING_FILES",
    "SequenceMegacorpusShard",
    "StorageSafetyError",
    "StratifiedPanModalMegacorpusSampler",
    "StreamingCandidate3D",
    "Struct3DMegacorpusShard",
    "shard_training_files",
    "UNIREF90_EBI_HTTPS_URL",
    "UNIREF90_UNIPROT_HTTPS_URL",
    "assert_safe_storage_mount",
    "assert_scratch_budget",
    "collect_decontamination_shield_fingerprints",
    "decode_foldseek_ca_entry",
    "decode_tokens_u8",
    "encode_aa20_bytes",
    "enforce_cpu_only_worker_limits",
    "estimate_empirical_mean_item_tokens",
    "extract_uniprot_accession",
    "family_str_to_uint32",
    "find_mount_entry",
    "is_family_forbidden",
    "iter_afdb_tar_stream",
    "iter_foldseek_flat_db",
    "load_afdb_cluster_rep_plddt_map",
    "measure_directory_gib",
    "normalize_family_id",
    "pack_panmodal_items_ffd",
    "parse_ncaco_pdb_bytes",
    "partition_afdb_tarballs_balanced",
    "partition_items_into_packed_bins",
    "reconstruct_ncaco_from_ca_trace",
    "resolve_real_token_global_batch_size",
    "run_diamond_against_prebuilt_dmnd",
    "screen_batch_layer2_diamond",
    "screen_batch_layer3_foldseek_and_3di",
    "seq_hash64",
    "seq_sha256_bytes32",
    "shannon_entropy_bits_fast",
    "shannon_entropy_bits_tokens",
    "validate_diamond_shield_db",
    "validate_foldseek_shield_targets",
    "verify_sealed_shard_dir",
    "write_ncaco_pdb_for_foldseek",
    "write_sequence_megacorpus_shard",
    "write_struct3d_megacorpus_shard",
    "struct3d_structure_kind",
    "STRUCTURE_KINDS",
    "SOURCE_RECORD_KINDS",
    "EXPERIMENTAL_PLDDT_PROVENANCE",
]
