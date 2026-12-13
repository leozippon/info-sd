"""Unified dataset & deterministic slice loader for frozen supply-side benchmark pools.

Provides:
1. ``SyntheticPoolStore`` and ``SyntheticSliceView`` (a ``torch.utils.data.Dataset``
   and direct NumPy/memmap view) over ``synthetic_gt_100m``:
   - ``store.get_slice(D_tokens, M_families)`` across ``M in {64..4096}`` and
     ``D in {5_000_000, 25_000_000, 100_000_000}`` with strict prefix nesting and
     exact balance across ``0..M_families-1``.
   - ``store.get_holdout(split, M_families=...)`` across ``train_eval``,
     ``unseen_seq_seen_family`` (``unseen_homolog``), and ``unseen_family``
     (``unseen_fold``).
2. ``PureRandomPoolStore`` and ``PureRandomMultiTrackDataset`` over
   ``pure_random_multitrack`` supporting ``single``, ``dual_indep``,
   ``dual_coupled`` (20x20 channel), ``cont_indep``, and ``cont_coupled`` across
   capacity ratios ``0.25x..16x`` and scales ``0.5m..150m``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ..supply_demand.spec import SCALE_ORDER, SCALE_SPECS
from .hamiltonian import (
    ExactBlockTreeSolver,
    LN2,
    M_SEEN_FAMILIES,
    N_HOLDOUT_EVAL,
    N_TRAIN_SEQUENCES,
    SEQ_LEN,
    SEQS_PER_SEEN_FAMILY,
    SyntheticHamiltonian,
    VOCAB_AA,
)
from .multimodal_tracks import (
    MultimodalTrackParams,
    X_CONT_DIM,
    Z_VOCAB_SIZE,
    sample_multimodal_tracks,
)

C_GRID_PRIOR_BITS_PER_PARAM: float = 3.5
DEFAULT_DATA_CHUNK_SIZE: int = 65_536

CANONICAL_LOCAL_FROZEN_ROOT = Path(
    "/Data/lzp/plm-capability-boundaries/output/canonical/frozen_pools"
)
CANONICAL_CUIHU_FROZEN_ROOT = Path(
    "/mnt/c20250608/liuzipeng/plm-capability-boundaries/data/frozen_pools"
)
ALT_CUIHU_FROZEN_ROOT = Path(
    "/mnt/c20250608/liuzipeng/data/frozen_pools"
)


def dataset_entropy_bits(
    n_sequences: int,
    seq_len: int = SEQ_LEN,
    vocab_size: int = VOCAB_AA,
) -> float:
    """Unordered distinct-set entropy N * L * log2(V) - log2(N!) in bits."""
    if n_sequences < 0:
        raise ValueError(f"n_sequences must be >= 0, got {n_sequences}")
    if seq_len < 1 or vocab_size < 2:
        raise ValueError(f"Invalid seq_len={seq_len} or vocab_size={vocab_size}")
    if n_sequences == 0:
        return 0.0
    return (
        float(n_sequences) * float(seq_len) * math.log2(float(vocab_size))
        - math.lgamma(n_sequences + 1) / LN2
    )


def solve_sequence_count_for_entropy(
    target_bits: float,
    seq_len: int = SEQ_LEN,
    vocab_size: int = VOCAB_AA,
) -> int:
    """Exact binary search for smallest N >= 1 with dataset_entropy_bits(N) >= target_bits."""
    if not math.isfinite(target_bits):
        raise ValueError(f"target_bits must be finite, got {target_bits!r}")
    if seq_len < 1 or vocab_size < 2:
        raise ValueError(f"Invalid seq_len={seq_len} or vocab_size={vocab_size}")

    seq_null_bits = float(seq_len) * math.log2(float(vocab_size))
    if target_bits <= dataset_entropy_bits(1, seq_len=seq_len, vocab_size=vocab_size):
        return 1

    lo = 1
    hi = max(2, int(target_bits / max(1.0, seq_null_bits - 32.0)))
    while dataset_entropy_bits(hi, seq_len=seq_len, vocab_size=vocab_size) < target_bits:
        if math.log2(float(hi)) >= seq_null_bits:
            raise ValueError(
                f"target_bits={target_bits} exceeds maximum distinct-set entropy for "
                f"seq_len={seq_len}, vocab_size={vocab_size}"
            )
        lo = hi
        hi *= 2
        if math.log2(float(hi)) > seq_null_bits:
            hi = int(vocab_size ** seq_len)
            if dataset_entropy_bits(hi, seq_len=seq_len, vocab_size=vocab_size) < target_bits:
                raise ValueError(
                    f"target_bits={target_bits} exceeds maximum distinct-set entropy"
                )
            break

    while lo < hi:
        mid = (lo + hi) // 2
        if dataset_entropy_bits(mid, seq_len=seq_len, vocab_size=vocab_size) >= target_bits:
            hi = mid
        else:
            lo = mid + 1
    return lo


def compute_row_hashes_uint64(
    sequences: np.ndarray,
    *,
    row_chunk_size: int = DEFAULT_DATA_CHUNK_SIZE,
) -> np.ndarray:
    """Compute a fast SplitMix64 row digest over uint8 sequences of shape (N, L)."""
    if sequences.ndim != 2 or sequences.dtype != np.uint8:
        raise ValueError(
            f"compute_row_hashes_uint64 expects 2D uint8 array, got shape={sequences.shape}, "
            f"dtype={sequences.dtype}"
        )
    n_rows, seq_len = sequences.shape
    out = np.empty(n_rows, dtype=np.uint64)
    if n_rows == 0:
        return out

    pad_bytes = (-seq_len) % 8
    c0 = np.uint64(0x9E3779B97F4A7C15)
    m1 = np.uint64(0xBF58476D1CE4E5B9)
    m2 = np.uint64(0x94D049BB133111EB)
    m3 = np.uint64(0xD6E8FEB86659FD93)
    add_c = np.uint64(0xA5A5A5A5A5A5A5A5)
    s30 = np.uint64(30)
    s27 = np.uint64(27)
    s31 = np.uint64(31)
    s32 = np.uint64(32)
    init_val = np.uint64(0x9E3779B97F4A7C15 ^ seq_len)

    with np.errstate(over="ignore"):
        for start in range(0, n_rows, row_chunk_size):
            end = min(n_rows, start + row_chunk_size)
            chunk = np.ascontiguousarray(sequences[start:end])
            if pad_bytes > 0:
                padded = np.zeros((end - start, seq_len + pad_bytes), dtype=np.uint8)
                padded[:, :seq_len] = chunk
                words = padded.view(np.uint64)
            else:
                words = chunk.view(np.uint64)

            h = np.full(end - start, init_val, dtype=np.uint64)
            for col in range(words.shape[1]):
                k = words[:, col] + c0 + np.uint64(col)
                k = (k ^ (k >> s30)) * m1
                k = (k ^ (k >> s27)) * m2
                k = k ^ (k >> s31)
                h = (h ^ k) * m3 + add_c
                h = h ^ (h >> s32)
            out[start:end] = h

    return out


def verify_and_deduplicate_sequences(
    sequences: np.ndarray,
    *,
    data_seed: int,
    vocab_size: int = VOCAB_AA,
    max_attempts_per_row: int = 10_000,
) -> tuple[np.ndarray, int]:
    """Verify exact sequence uniqueness via 64-bit row hash + byte check."""
    if sequences.ndim != 2 or sequences.dtype != np.uint8:
        raise ValueError("sequences must be a 2D uint8 array")
    n_rows, seq_len = sequences.shape
    if n_rows <= 1:
        return sequences, 0
    if math.log2(float(n_rows)) > float(seq_len) * math.log2(float(vocab_size)):
        raise ValueError(
            f"Cannot generate {n_rows} unique sequences when vocab_size**seq_len = "
            f"{vocab_size}**{seq_len}"
        )

    hashes = compute_row_hashes_uint64(sequences)
    order = np.argsort(hashes, kind="mergesort")
    sorted_hashes = hashes[order]
    if not np.any(sorted_hashes[1:] == sorted_hashes[:-1]):
        return sequences, 0

    duplicate_indices: list[int] = []
    idx = 0
    while idx < n_rows - 1:
        if sorted_hashes[idx] != sorted_hashes[idx + 1]:
            idx += 1
            continue
        run_end = idx + 2
        while run_end < n_rows and sorted_hashes[run_end] == sorted_hashes[idx]:
            run_end += 1
        group_rows = order[idx:run_end]
        kept: list[int] = []
        for row_idx_np in group_rows:
            r_i = int(row_idx_np)
            if any(bool(np.array_equal(sequences[r_i], sequences[prev_i])) for prev_i in kept):
                duplicate_indices.append(r_i)
            else:
                kept.append(r_i)
        idx = run_end

    if not duplicate_indices:
        return sequences, 0

    duplicate_indices.sort()
    hash_to_rows: dict[int, list[int]] = {}
    dup_set = set(duplicate_indices)
    for r_i in range(n_rows):
        if r_i not in dup_set:
            hash_to_rows.setdefault(int(hashes[r_i]), []).append(r_i)

    n_resampled = 0
    for dup_i in duplicate_indices:
        resolved = False
        for attempt in range(max_attempts_per_row):
            resample_rng = np.random.Generator(
                np.random.PCG64([int(data_seed), int(dup_i), int(attempt), 0x517CC1B7])
            )
            candidate = resample_rng.integers(0, vocab_size, size=(1, seq_len), dtype=np.uint8)
            cand_h = int(compute_row_hashes_uint64(candidate)[0])
            bucket = hash_to_rows.get(cand_h, [])
            if not any(bool(np.array_equal(candidate[0], sequences[p_i])) for p_i in bucket):
                sequences[dup_i] = candidate[0]
                hashes[dup_i] = np.uint64(cand_h)
                hash_to_rows.setdefault(cand_h, []).append(dup_i)
                n_resampled += 1
                resolved = True
                break
        if not resolved:
            raise RuntimeError(
                f"Failed to deduplicate row {dup_i} after {max_attempts_per_row} attempts"
            )

    return sequences, n_resampled


def generate_iid_aa_dataset(
    n_sequences: int,
    *,
    seq_len: int = SEQ_LEN,
    vocab_size: int = VOCAB_AA,
    data_seed: int = 20261127,
    data_cache_dir: Path | str | None = None,
    verify_unique: bool = True,
    chunk_size: int = DEFAULT_DATA_CHUNK_SIZE,
) -> np.ndarray:
    """Generate or load deterministic (n_sequences, seq_len) uint8 sequences in {0..vocab_size-1}."""
    if n_sequences < 1:
        raise ValueError(f"n_sequences must be >= 1, got {n_sequences}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if not (2 <= vocab_size <= 255):
        raise ValueError(f"vocab_size must be in [2, 255], got {vocab_size}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    cache_path: Path | None = None
    if data_cache_dir is not None:
        cache_path = (
            Path(data_cache_dir)
            / f"iid_aa{vocab_size}_L{seq_len}_seed{data_seed}_N{n_sequences}.npy"
        )
        if cache_path.is_file():
            cached = np.load(cache_path, allow_pickle=False)
            if (
                cached.ndim == 2
                and cached.shape == (n_sequences, seq_len)
                and cached.dtype == np.uint8
            ):
                return np.ascontiguousarray(cached)

    rng = np.random.Generator(np.random.PCG64(int(data_seed)))
    sequences = np.empty((n_sequences, seq_len), dtype=np.uint8)
    for start in range(0, n_sequences, chunk_size):
        block = rng.integers(0, vocab_size, size=(chunk_size, seq_len), dtype=np.uint8)
        take = min(chunk_size, n_sequences - start)
        sequences[start : start + take] = block[:take]

    if verify_unique:
        sequences, _ = verify_and_deduplicate_sequences(
            sequences,
            data_seed=data_seed,
            vocab_size=vocab_size,
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f".{cache_path.name}.tmp-{os.getpid()}.npy")
        try:
            with tmp_path.open("wb") as handle:
                np.save(handle, sequences, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            tmp_path.replace(cache_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    return sequences

HOLDOUT_SPLIT_ALIASES: dict[str, str] = {
    "train": "train_eval",
    "train_eval": "train_eval",
    "unseen_homolog": "unseen_seq_seen_family",
    "unseen_seq_seen_family": "unseen_seq_seen_family",
    "seen_family_unseen_seq": "unseen_seq_seen_family",
    "unseen_fold": "unseen_family",
    "unseen_family": "unseen_family",
}

PURE_RANDOM_CAPACITY_RATIOS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
PURE_RANDOM_MODES: tuple[str, ...] = (
    "single",
    "dual_indep",
    "dual_coupled",
    "cont_indep",
    "cont_coupled",
    "all",
)


def resolve_frozen_pools_root(root: Path | str | None = None) -> Path:
    """Resolve the frozen pools root across local ``/Data``, env override, or Cuihu mount."""
    if root is not None:
        return Path(root)
    env_override = os.environ.get("PLM_FROZEN_POOLS_ROOT")
    if env_override:
        return Path(env_override)
    for candidate in (
        CANONICAL_LOCAL_FROZEN_ROOT,
        CANONICAL_CUIHU_FROZEN_ROOT,
        ALT_CUIHU_FROZEN_ROOT,
    ):
        if candidate.exists():
            return candidate
    return CANONICAL_LOCAL_FROZEN_ROOT


def resolve_synthetic_pool_dir(pool_dir: Path | str | None = None) -> Path:
    """Resolve ``synthetic_gt_100m`` directory path."""
    if pool_dir is not None:
        p = Path(pool_dir)
        if (p / "synthetic_gt_100m").is_dir() and not (p / "manifest.json").exists():
            return p / "synthetic_gt_100m"
        return p
    return resolve_frozen_pools_root() / "synthetic_gt_100m"


def resolve_pure_random_pool_dir(pool_dir: Path | str | None = None) -> Path:
    """Resolve ``pure_random_multitrack`` directory path."""
    if pool_dir is not None:
        p = Path(pool_dir)
        if (p / "pure_random_multitrack").is_dir() and not (p / "manifest.json").exists():
            return p / "pure_random_multitrack"
        return p
    return resolve_frozen_pools_root() / "pure_random_multitrack"


def token_budget_to_sequence_count(d_tokens: int, *, seq_len: int = SEQ_LEN) -> int:
    """Deterministically convert ``D_tokens`` to sequence count ``N`` at ``L = 256``.

    Maps the nominal ``100_000_000`` tier to ``393,216`` (``4,096 x 96 = 100,663,296``
    residues, exact full frozen pool), and other budgets to ``round(D_tokens / L)``.
    """
    if d_tokens <= 0:
        raise ValueError(f"D_tokens must be positive, got {d_tokens}")
    if int(d_tokens) == 100_000_000 and int(seq_len) == SEQ_LEN:
        return N_TRAIN_SEQUENCES
    return max(1, int(round(float(d_tokens) / float(seq_len))))


class SyntheticSliceView(Dataset):
    """Balanced deterministic slice or holdout view over ``synthetic_gt_100m``.

    Works simultaneously as:
    - Direct array container (``.sequences``, ``.family_ids``, ``.z1``, ``.z2``, ``.x_cont``)
    - PyTorch ``Dataset`` yielding ``dict[str, torch.Tensor]`` per sample:
      ``{"seq": LongTensor[256], "family_id": LongTensor[], "z1": LongTensor[256],
      "z2": LongTensor[256], "x_cont": FloatTensor[256, 6]}`` (filtered by ``tracks``).
    """

    def __init__(
        self,
        *,
        name: str,
        sequences: np.ndarray,
        family_ids: np.ndarray,
        z1: np.ndarray | None = None,
        z2: np.ndarray | None = None,
        x_cont: np.ndarray | None = None,
        m_families: int = M_SEEN_FAMILIES,
        d_tokens_requested: int | None = None,
        tracks: tuple[str, ...] = ("s", "z1", "z2", "x_cont"),
    ) -> None:
        self.name = name
        self.sequences = sequences
        self.family_ids = family_ids
        self.z1 = z1
        self.z2 = z2
        self.x_cont = x_cont
        self.m_families = int(m_families)
        self.d_tokens_requested = d_tokens_requested
        self.tracks = tuple(t.lower() for t in tracks)

    @property
    def n_sequences(self) -> int:
        return int(self.sequences.shape[0])

    @property
    def n_tokens(self) -> int:
        return int(self.sequences.shape[0]) * int(self.sequences.shape[1])

    def __len__(self) -> int:
        return int(self.sequences.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item: dict[str, torch.Tensor] = {
            "seq": torch.as_tensor(np.asarray(self.sequences[idx], dtype=np.int64), dtype=torch.long),
            "family_id": torch.tensor(int(self.family_ids[idx]), dtype=torch.long),
        }
        if "z1" in self.tracks and self.z1 is not None:
            item["z1"] = torch.as_tensor(np.asarray(self.z1[idx], dtype=np.int64), dtype=torch.long)
        if "z2" in self.tracks and self.z2 is not None:
            item["z2"] = torch.as_tensor(np.asarray(self.z2[idx], dtype=np.int64), dtype=torch.long)
        if "x_cont" in self.tracks and self.x_cont is not None:
            item["x_cont"] = torch.as_tensor(
                np.asarray(self.x_cont[idx], dtype=np.float32), dtype=torch.float32
            )
        return item

    def with_tracks(self, tracks: tuple[str, ...] | list[str]) -> SyntheticSliceView:
        """Return a shallow view yielding only the requested modality tracks."""
        return SyntheticSliceView(
            name=self.name,
            sequences=self.sequences,
            family_ids=self.family_ids,
            z1=self.z1,
            z2=self.z2,
            x_cont=self.x_cont,
            m_families=self.m_families,
            d_tokens_requested=self.d_tokens_requested,
            tracks=tuple(tracks),
        )


class SyntheticPoolStore:
    """Memory-mapped reader and deterministic prefix-slice engine for ``synthetic_gt_100m``."""

    def __init__(self, pool_dir: Path | str | None = None, *, mmap: bool = True) -> None:
        self.pool_dir = resolve_synthetic_pool_dir(pool_dir)
        if not self.pool_dir.is_dir():
            raise FileNotFoundError(f"Synthetic pool directory not found: {self.pool_dir}")
        self._mmap_mode: str | None = "r" if mmap else None

        manifest_path = self.pool_dir / "manifest.json"
        self.manifest: dict[str, Any] = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        )
        self.n_seen_families: int = int(self.manifest.get("n_seen_families", M_SEEN_FAMILIES))
        self.seqs_per_seen_family: int = int(
            self.manifest.get("seqs_per_seen_family", SEQS_PER_SEEN_FAMILY)
        )
        self.n_train_sequences: int = int(
            self.manifest.get("n_train_sequences", self.n_seen_families * self.seqs_per_seen_family)
        )

        self.train_sequences: np.ndarray = np.load(
            self.pool_dir / "train_sequences.npy", mmap_mode=self._mmap_mode
        )
        self.train_family_ids: np.ndarray = np.load(
            self.pool_dir / "train_family_id.npy", mmap_mode=self._mmap_mode
        )
        self.train_z1: np.ndarray = np.load(
            self.pool_dir / "train_z1.npy", mmap_mode=self._mmap_mode
        )
        self.train_z2: np.ndarray = np.load(
            self.pool_dir / "train_z2.npy", mmap_mode=self._mmap_mode
        )
        self.train_x_cont: np.ndarray = np.load(
            self.pool_dir / "train_x_cont.npy", mmap_mode=self._mmap_mode
        )

        self._holdouts_npz = np.load(self.pool_dir / "holdouts.npz", allow_pickle=False)
        self._ham_cache: SyntheticHamiltonian | None = None
        self._mm_params_cache: MultimodalTrackParams | None = None
        self._ext_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def load_hamiltonian_and_track_params(self) -> tuple[SyntheticHamiltonian, MultimodalTrackParams]:
        """Lazy-load frozen ``SyntheticHamiltonian`` and ``MultimodalTrackParams``."""
        if self._ham_cache is None or self._mm_params_cache is None:
            npz = np.load(self.pool_dir / "hamiltonian_params.npz", allow_pickle=False)
            self._ham_cache = SyntheticHamiltonian.from_npz(npz)
            self._mm_params_cache = MultimodalTrackParams.from_npz(npz)
        return self._ham_cache, self._mm_params_cache

    def _synthesize_deep_rep_chunk(
        self,
        m_families: int,
        rep_chunk_idx: int,
        *,
        reps_per_chunk: int = 64,
        device: str = "cpu",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Deterministically synthesize ``rep_idx >= 96`` equilibrium samples when ``N > 96 * M``.

        Seeded strictly by ``(master_seed, m_families_power_bucket, rep_chunk_idx)`` on a
        per-``(rep_idx, family_id)`` grid so ``D=5M`` is a bit-for-bit prefix of ``D=25M``
        and ``D=100M`` even at ``M=64``!
        """
        key = (m_families, rep_chunk_idx)
        if key in self._ext_cache:
            return self._ext_cache[key]

        ham, mm_params = self.load_hamiltonian_and_track_params()
        solver = ExactBlockTreeSolver(ham, device=device)

        fids = np.tile(np.arange(m_families, dtype=np.uint16), reps_per_chunk)
        seed_base = int(ham.config.master_seed) + 7919 * (rep_chunk_idx + 1) + 104729 * m_families
        seqs = solver.sample_equilibrium_sequences(fids, seed=seed_base, batch_size=2048)
        x_cont, z1, z2 = sample_multimodal_tracks(
            seqs,
            fids,
            ham,
            mm_params,
            seed=seed_base + 31,
            device=device,
            batch_size=4096,
        )
        res = (seqs, z1, z2, x_cont)
        self._ext_cache[key] = res
        return res

    def get_slice(
        self,
        D_tokens: int = 100_000_000,
        M_families: int = M_SEEN_FAMILIES,
        *,
        tracks: tuple[str, ...] = ("s", "z1", "z2", "x_cont"),
        extension_device: str = "cpu",
    ) -> SyntheticSliceView:
        """Return an exact deterministic balanced ``(D_tokens, M_families)`` training slice.

        Properties:
        1. All returned ``family_ids`` lie strictly in ``0 .. M_families - 1``, balanced
           within at most ``1`` sequence across families (round-robin ``rep_idx`` order).
        2. For any ``D1 < D2`` at fixed ``M_families``, ``get_slice(D1, M_families)`` is an
           exact prefix of ``get_slice(D2, M_families)``.
        3. When ``M_families == 4096``, returns zero-copy memory-mapped ``[:N]`` views!
        """
        if M_families < 1 or M_families > self.n_seen_families:
            raise ValueError(f"M_families must be in [1, {self.n_seen_families}], got {M_families}")
        n_target = (
            self.n_train_sequences
            if int(D_tokens) == 100_000_000 and M_families == self.n_seen_families
            else token_budget_to_sequence_count(D_tokens, seq_len=SEQ_LEN)
        )
        tracks_norm = tuple(t.lower() for t in tracks)
        need_z1 = "z1" in tracks_norm
        need_z2 = "z2" in tracks_norm
        need_x = "x_cont" in tracks_norm

        # Fast zero-copy path when M_families == n_seen_families (pool is stored in round-robin order!)
        if M_families == self.n_seen_families and n_target <= self.n_train_sequences:
            return SyntheticSliceView(
                name=f"train_D{D_tokens}_M{M_families}",
                sequences=self.train_sequences[:n_target],
                family_ids=self.train_family_ids[:n_target],
                z1=self.train_z1[:n_target] if need_z1 else None,
                z2=self.train_z2[:n_target] if need_z2 else None,
                x_cont=self.train_x_cont[:n_target] if need_x else None,
                m_families=M_families,
                d_tokens_requested=D_tokens,
                tracks=tracks_norm,
            )

        max_frozen_for_m = self.seqs_per_seen_family * M_families
        n_from_frozen = min(n_target, max_frozen_for_m)

        # In round-robin layout row = rep * n_seen_families + fam, the first n_from_frozen rows with fam < M
        reps_needed = (n_from_frozen + M_families - 1) // M_families
        rep_grid = np.arange(reps_needed, dtype=np.int64)[:, None]
        fam_grid = np.arange(M_families, dtype=np.int64)[None, :]
        row_indices = (rep_grid * self.n_seen_families + fam_grid).reshape(-1)[:n_from_frozen]

        seq_base = np.asarray(self.train_sequences[row_indices], dtype=np.uint8)
        fid_base = np.asarray(self.train_family_ids[row_indices], dtype=np.uint16)
        z1_base = np.asarray(self.train_z1[row_indices], dtype=np.uint8) if need_z1 else None
        z2_base = np.asarray(self.train_z2[row_indices], dtype=np.uint8) if need_z2 else None
        x_base = np.asarray(self.train_x_cont[row_indices], dtype=np.float16) if need_x else None

        if n_target <= max_frozen_for_m:
            return SyntheticSliceView(
                name=f"train_D{D_tokens}_M{M_families}",
                sequences=seq_base,
                family_ids=fid_base,
                z1=z1_base,
                z2=z2_base,
                x_cont=x_base,
                m_families=M_families,
                d_tokens_requested=D_tokens,
                tracks=tracks_norm,
            )

        # Deterministic equilibrium extension when low M_families requests deep D_tokens > 96 * M
        n_extra = n_target - max_frozen_for_m
        reps_per_chunk = 64
        n_per_chunk = reps_per_chunk * M_families
        n_chunks = (n_extra + n_per_chunk - 1) // n_per_chunk

        seq_parts = [seq_base]
        fid_parts = [fid_base]
        z1_parts = [z1_base] if need_z1 and z1_base is not None else []
        z2_parts = [z2_base] if need_z2 and z2_base is not None else []
        x_parts = [x_base] if need_x and x_base is not None else []

        rem = n_extra
        for c_idx in range(n_chunks):
            take = min(rem, n_per_chunk)
            s_ext, z1_ext, z2_ext, x_ext = self._synthesize_deep_rep_chunk(
                M_families, c_idx, reps_per_chunk=reps_per_chunk, device=extension_device
            )
            f_ext = np.tile(np.arange(M_families, dtype=np.uint16), reps_per_chunk)[:take]
            seq_parts.append(s_ext[:take])
            fid_parts.append(f_ext)
            if need_z1:
                z1_parts.append(z1_ext[:take])
            if need_z2:
                z2_parts.append(z2_ext[:take])
            if need_x:
                x_parts.append(x_ext[:take])
            rem -= take

        return SyntheticSliceView(
            name=f"train_D{D_tokens}_M{M_families}",
            sequences=np.concatenate(seq_parts, axis=0),
            family_ids=np.concatenate(fid_parts, axis=0),
            z1=np.concatenate(z1_parts, axis=0) if need_z1 else None,
            z2=np.concatenate(z2_parts, axis=0) if need_z2 else None,
            x_cont=np.concatenate(x_parts, axis=0) if need_x else None,
            m_families=M_families,
            d_tokens_requested=D_tokens,
            tracks=tracks_norm,
        )

    def get_holdout(
        self,
        split: str,
        *,
        M_families: int = M_SEEN_FAMILIES,
        max_sequences: int | None = N_HOLDOUT_EVAL,
        tracks: tuple[str, ...] = ("s", "z1", "z2", "x_cont"),
    ) -> SyntheticSliceView:
        """Load one of the 3 frozen holdouts cleanly filtered to ``M_families``.

        Splits (and aliases):
        - ``"train_eval"`` (``"train"``): training subsample from ``rep_idx = 0`` filtered
          to ``family_id < M_families`` (guaranteed inside ``get_slice(D, M)`` for ``D >= 5M``!).
        - ``"unseen_seq_seen_family"`` (``"unseen_homolog"``): independent equilibrium
          sequences from seen families filtered to ``family_id < M_families``.
        - ``"unseen_family"`` (``"unseen_fold"``): ``2,048`` independent equilibrium
          sequences from ``512`` completely disjoint unseen families (``4096..4607``).
        """
        canon = HOLDOUT_SPLIT_ALIASES.get(split.strip().lower())
        if canon is None:
            raise ValueError(
                f"Unknown holdout split {split!r}; expected one of {sorted(HOLDOUT_SPLIT_ALIASES)}"
            )
        if M_families < 1 or M_families > self.n_seen_families:
            raise ValueError(f"M_families must be in [1, {self.n_seen_families}], got {M_families}")

        tracks_norm = tuple(t.lower() for t in tracks)
        seqs = self._holdouts_npz[f"{canon}_sequences"]
        fids = self._holdouts_npz[f"{canon}_family_id"]
        z1 = self._holdouts_npz[f"{canon}_z1"] if "z1" in tracks_norm else None
        z2 = self._holdouts_npz[f"{canon}_z2"] if "z2" in tracks_norm else None
        x_cont = self._holdouts_npz[f"{canon}_x_cont"] if "x_cont" in tracks_norm else None

        if canon in ("train_eval", "unseen_seq_seen_family"):
            mask = fids < M_families
            seqs = seqs[mask]
            fids = fids[mask]
            if z1 is not None:
                z1 = z1[mask]
            if z2 is not None:
                z2 = z2[mask]
            if x_cont is not None:
                x_cont = x_cont[mask]

        if max_sequences is not None and seqs.shape[0] > max_sequences:
            # Deterministic even stride across families so all active clades stay balanced
            stride_idx = np.linspace(0, seqs.shape[0] - 1, int(max_sequences), dtype=np.int64)
            seqs = seqs[stride_idx]
            fids = fids[stride_idx]
            if z1 is not None:
                z1 = z1[stride_idx]
            if z2 is not None:
                z2 = z2[stride_idx]
            if x_cont is not None:
                x_cont = x_cont[stride_idx]

        return SyntheticSliceView(
            name=f"{canon}_M{M_families}",
            sequences=seqs,
            family_ids=fids,
            z1=z1,
            z2=z2,
            x_cont=x_cont,
            m_families=M_families,
            tracks=tracks_norm,
        )

    def get_holdout_sets(
        self,
        split: str,
        *,
        M_families: int = M_SEEN_FAMILIES,
        max_sequences: int | None = N_HOLDOUT_EVAL,
        tracks: tuple[str, ...] = ("s", "z1", "z2", "x_cont"),
    ) -> list[SyntheticSliceView]:
        """Return 3 mutually non-overlapping independent holdout sets for ``split``."""
        canon = HOLDOUT_SPLIT_ALIASES.get(split.strip().lower())
        if canon is None:
            raise ValueError(
                f"Unknown holdout split {split!r}; expected one of {sorted(HOLDOUT_SPLIT_ALIASES)}"
            )
        if M_families < 1 or M_families > self.n_seen_families:
            raise ValueError(f"M_families must be in [1, {self.n_seen_families}], got {M_families}")
        tracks_norm = tuple(t.lower() for t in tracks)
        prefix = "unseen_homolog" if canon == "unseen_seq_seen_family" else "unseen_fold" if canon == "unseen_family" else None

        if prefix is not None and f"{prefix}_set0_sequences" in self._holdouts_npz:
            views: list[SyntheticSliceView] = []
            for s_idx in range(3):
                key = f"{prefix}_set{s_idx}"
                seqs = self._holdouts_npz[f"{key}_sequences"]
                fids = self._holdouts_npz[f"{key}_family_id"]
                z1 = self._holdouts_npz[f"{key}_z1"] if "z1" in tracks_norm else None
                z2 = self._holdouts_npz[f"{key}_z2"] if "z2" in tracks_norm else None
                x_cont = self._holdouts_npz[f"{key}_x_cont"] if "x_cont" in tracks_norm else None
                if prefix == "unseen_homolog":
                    mask = fids < M_families
                    seqs, fids = seqs[mask], fids[mask]
                    z1 = z1[mask] if z1 is not None else None
                    z2 = z2[mask] if z2 is not None else None
                    x_cont = x_cont[mask] if x_cont is not None else None
                if max_sequences is not None and seqs.shape[0] > max_sequences:
                    stride_idx = np.linspace(0, seqs.shape[0] - 1, int(max_sequences), dtype=np.int64)
                    seqs, fids = seqs[stride_idx], fids[stride_idx]
                    z1 = z1[stride_idx] if z1 is not None else None
                    z2 = z2[stride_idx] if z2 is not None else None
                    x_cont = x_cont[stride_idx] if x_cont is not None else None
                views.append(
                    SyntheticSliceView(
                        name=f"{key}_M{M_families}",
                        sequences=seqs,
                        family_ids=fids,
                        z1=z1,
                        z2=z2,
                        x_cont=x_cont,
                        m_families=M_families,
                        tracks=tracks_norm,
                    )
                )
            return views

        # Fallback: partition single holdout into 3 disjoint non-overlapping slices
        base = self.get_holdout(split, M_families=M_families, max_sequences=None, tracks=tracks)
        views = []
        for s_idx in range(3):
            sl = slice(s_idx, None, 3)
            seqs = base.sequences[sl]
            fids = base.family_ids[sl]
            z1 = base.z1[sl] if base.z1 is not None else None
            z2 = base.z2[sl] if base.z2 is not None else None
            x_cont = base.x_cont[sl] if base.x_cont is not None else None
            if max_sequences is not None and seqs.shape[0] > max_sequences:
                stride_idx = np.linspace(0, seqs.shape[0] - 1, int(max_sequences), dtype=np.int64)
                seqs, fids = seqs[stride_idx], fids[stride_idx]
                z1 = z1[stride_idx] if z1 is not None else None
                z2 = z2[stride_idx] if z2 is not None else None
                x_cont = x_cont[stride_idx] if x_cont is not None else None
            views.append(
                SyntheticSliceView(
                    name=f"{base.name}_set{s_idx}",
                    sequences=seqs,
                    family_ids=fids,
                    z1=z1,
                    z2=z2,
                    x_cont=x_cont,
                    m_families=M_families,
                    tracks=tracks_norm,
                )
            )
        return views

    def get_all_holdouts(
        self,
        *,
        M_families: int = M_SEEN_FAMILIES,
        max_sequences: int | None = N_HOLDOUT_EVAL,
        tracks: tuple[str, ...] = ("s", "z1", "z2", "x_cont"),
    ) -> dict[str, SyntheticSliceView]:
        """Return ``{"train_eval", "unseen_seq_seen_family", "unseen_family"}`` views."""
        return {
            split: self.get_holdout(
                split, M_families=M_families, max_sequences=max_sequences, tracks=tracks
            )
            for split in ("train_eval", "unseen_seq_seen_family", "unseen_family")
        }


@dataclass(frozen=True)
class PureRandomSpec:
    """Resolved dataset size and analytical entropy spec for ``pure_random_multitrack``."""

    mode: str
    scale_id: str | None
    capacity_ratio: float | None
    n_sequences: int
    seq_len: int
    vocab_size: int
    bits_per_pos_s: float
    mutual_info_s_z_bits_per_pos: float
    mutual_info_s_x_bits_per_pos: float


def resolve_pure_random_n_sequences(
    *,
    scale_id: str = "8m",
    capacity_ratio: float = 1.0,
    c_prior_bits_per_param: float = C_GRID_PRIOR_BITS_PER_PARAM,
    bits_per_position: float | None = None,
) -> int:
    """Compute sequence count ``N`` matching ``capacity_ratio * c_prior * P_non_emb`` bits."""
    if scale_id not in SCALE_SPECS:
        raise ValueError(f"Unknown scale_id={scale_id!r}; expected one of {sorted(SCALE_SPECS)}")
    if capacity_ratio <= 0.0:
        raise ValueError(f"capacity_ratio must be > 0, got {capacity_ratio}")
    p_non_emb = SCALE_SPECS[scale_id].exact_non_embedding_params
    target_bits = float(capacity_ratio) * float(c_prior_bits_per_param) * float(p_non_emb)
    if bits_per_position is None:
        return solve_sequence_count_for_entropy(target_bits, seq_len=SEQ_LEN, vocab_size=VOCAB_AA)
    seq_bits = float(SEQ_LEN) * float(bits_per_position)
    return max(1, int(math.ceil(target_bits / max(1.0, seq_bits))))


class PureRandomMultiTrackDataset(Dataset):
    """Deterministic prefix-invariant multi-track random benchmark (``L=256, V=20``).

    Reads pre-frozen ``.npy`` arrays for ``idx < n_frozen`` and deterministically
    synthesizes ``idx >= n_frozen`` per-row via counter-based PCG64 so ANY ``N1 < N2``
    across ``0.25x..16x`` and ``0.5m..150m`` is bit-for-bit prefix-identical!
    """

    def __init__(
        self,
        *,
        n_sequences: int,
        mode: str = "all",
        pool_dir: Path | str | None = None,
        seed: int = 20261131,
        scale_id: str | None = None,
        capacity_ratio: float | None = None,
    ) -> None:
        mode_norm = mode.strip().lower()
        if mode_norm not in PURE_RANDOM_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {PURE_RANDOM_MODES}")
        if n_sequences < 1:
            raise ValueError(f"n_sequences must be >= 1, got {n_sequences}")

        self.n_sequences = int(n_sequences)
        self.mode = mode_norm
        self.seed = int(seed)
        self.scale_id = scale_id
        self.capacity_ratio = capacity_ratio

        self.pool_dir = resolve_pure_random_pool_dir(pool_dir)
        self._has_frozen = (self.pool_dir / "seq_s.npy").exists()
        if self._has_frozen:
            self._s_frozen = np.load(self.pool_dir / "seq_s.npy", mmap_mode="r")
            self._z_indep_frozen = np.load(self.pool_dir / "track_z_indep.npy", mmap_mode="r")
            self._z_coup_frozen = np.load(self.pool_dir / "track_z_coupled.npy", mmap_mode="r")
            self._x_coup_anchor = np.load(
                self.pool_dir / "x_rand_coupled_anchor.npy", mmap_mode="r"
            )
            chan = np.load(self.pool_dir / "channel_params.npz", allow_pickle=False)
            self._aa_emb_6d = np.array(chan["aa_emb_6d"], dtype=np.float32)
            self._edges4 = np.array(chan["edges4"], dtype=np.float32)
            self._edges5 = np.array(chan["edges5"], dtype=np.float32)
            self._alpha_cont = float(chan["alpha_sigma"][0])
            self._sigma_cont = float(chan["alpha_sigma"][1])
            self.p_z_given_s = np.array(chan["p_z_given_s"], dtype=np.float64)
            self.mi_sz_coupled = float(chan["metrics"][0])
            self.mi_sx_coupled = float(chan["metrics"][1])
        else:
            from .multimodal_tracks import build_pure_random_coupled_channel

            ch = build_pure_random_coupled_channel(seed=self.seed)
            self._s_frozen = np.empty((0, SEQ_LEN), dtype=np.uint8)
            self._z_indep_frozen = np.empty((0, SEQ_LEN), dtype=np.uint8)
            self._z_coup_frozen = np.empty((0, SEQ_LEN), dtype=np.uint8)
            self._x_coup_anchor = np.empty((0, SEQ_LEN, X_CONT_DIM), dtype=np.float16)
            self._aa_emb_6d = ch["aa_emb_6d"]
            self._edges4 = ch["edges4"]
            self._edges5 = ch["edges5"]
            self._alpha_cont = float(ch["alpha_cont"])
            self._sigma_cont = float(ch["sigma_cont"])
            self.p_z_given_s = ch["p_z_given_s"]
            self.mi_sz_coupled = float(ch["I_S_Z_coupled_bits_per_res"])
            self.mi_sx_coupled = float(ch["I_S_X_rand_coupled_bits_per_res"])

    def __len__(self) -> int:
        return self.n_sequences

    def _row_rng(self, idx: int, stream_id: int) -> np.random.Generator:
        return np.random.Generator(
            np.random.PCG64([self.seed, int(idx), int(stream_id), 0x9E3779B9])
        )

    def get_row_numpy(self, idx: int) -> dict[str, np.ndarray]:
        """Return deterministic row ``idx`` as NumPy arrays."""
        if idx < 0 or idx >= self.n_sequences:
            raise IndexError(f"Index {idx} out of range for n_sequences={self.n_sequences}")

        if idx < self._s_frozen.shape[0]:
            s = np.asarray(self._s_frozen[idx], dtype=np.uint8)
        else:
            s = self._row_rng(idx, 0).integers(0, VOCAB_AA, size=SEQ_LEN, dtype=np.uint8)

        out: dict[str, np.ndarray] = {"seq": s}
        if self.mode == "single":
            return out

        if self.mode in ("dual_indep", "all"):
            if idx < self._z_indep_frozen.shape[0]:
                z_ind = np.asarray(self._z_indep_frozen[idx], dtype=np.uint8)
            else:
                z_ind = self._row_rng(idx, 1).integers(0, Z_VOCAB_SIZE, size=SEQ_LEN, dtype=np.uint8)
            out["z_indep"] = z_ind
            if self.mode == "dual_indep":
                out["z"] = z_ind
                return out

        if self.mode in ("cont_indep", "all"):
            x_ind = self._row_rng(idx, 2).standard_normal((SEQ_LEN, X_CONT_DIM)).astype(np.float16)
            out["x_rand_indep"] = x_ind
            if self.mode == "cont_indep":
                out["x_rand"] = x_ind
                return out

        # Coupled continuous & quantized 20x20 discrete channel (exact Markov chain S -> X_rand_coupled -> Z_coupled)
        if idx < self._x_coup_anchor.shape[0]:
            x_coup = np.asarray(self._x_coup_anchor[idx], dtype=np.float16)
        else:
            eps = self._row_rng(idx, 3).standard_normal((SEQ_LEN, X_CONT_DIM)).astype(np.float32)
            x_coup = (self._alpha_cont * self._aa_emb_6d[s] + self._sigma_cont * eps).astype(np.float16)

        if idx < self._z_coup_frozen.shape[0]:
            z_coup = np.asarray(self._z_coup_frozen[idx], dtype=np.uint8)
        else:
            xf = x_coup.astype(np.float32)
            b4 = np.digitize(xf[:, 0], self._edges4[1:-1]).astype(np.uint8)
            b5 = np.digitize(xf[:, 1], self._edges5[1:-1]).astype(np.uint8)
            z_coup = (b4 * np.uint8(5) + b5).astype(np.uint8)

        if self.mode == "dual_coupled":
            out["z_coupled"] = z_coup
            out["z"] = z_coup
            return out
        if self.mode == "cont_coupled":
            out["x_rand_coupled"] = x_coup
            out["x_rand"] = x_coup
            out["z_coupled"] = z_coup
            out["z"] = z_coup
            return out

        # mode == "all"
        out["z_coupled"] = z_coup
        out["x_rand_coupled"] = x_coup
        out["z"] = z_coup
        out["x_rand"] = x_coup
        return out

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        raw = self.get_row_numpy(idx)
        out: dict[str, torch.Tensor] = {}
        for k, arr in raw.items():
            if arr.dtype == np.uint8:
                out[k] = torch.as_tensor(arr.astype(np.int64), dtype=torch.long)
            else:
                out[k] = torch.as_tensor(arr.astype(np.float32), dtype=torch.float32)
        return out


class PureRandomPoolStore:
    """Factory over ``pure_random_multitrack`` across ``0.25x..16x`` capacity ratios."""

    def __init__(self, pool_dir: Path | str | None = None) -> None:
        self.pool_dir = resolve_pure_random_pool_dir(pool_dir)
        manifest_path = self.pool_dir / "manifest.json"
        self.manifest: dict[str, Any] = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        )

    def get_dataset(
        self,
        *,
        scale_id: str = "8m",
        capacity_ratio: float = 1.0,
        mode: str = "single",
        n_sequences: int | None = None,
    ) -> PureRandomMultiTrackDataset:
        """Return a deterministic ``PureRandomMultiTrackDataset`` for ``(scale_id, capacity_ratio, mode)``."""
        n_seq = (
            int(n_sequences)
            if n_sequences is not None
            else resolve_pure_random_n_sequences(scale_id=scale_id, capacity_ratio=capacity_ratio)
        )
        return PureRandomMultiTrackDataset(
            n_sequences=n_seq,
            mode=mode,
            pool_dir=self.pool_dir,
            scale_id=scale_id,
            capacity_ratio=capacity_ratio,
        )
