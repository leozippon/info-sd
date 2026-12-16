"""Data loading, 3D derangement, objective batching, 7-pass disjoint masking, and Eq. (10) calibration."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import datetime
import math
from contextlib import nullcontext
import os
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F

from .backbone import (
    H_0,
    LN2,
    PAD_TOKEN_ID,
    SPECIAL_TOKEN_ID,
    STRUCT_3DI_PAD_ID,
    VOCAB_AA,
    canonicalize_objective,
)

AA20: str = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID: dict[str, int] = {aa: idx for idx, aa in enumerate(AA20)}
DISJOINT_PASSES: int = 7


def encode_aa_sequence(seq: str) -> np.ndarray:
    s = seq.strip().upper()
    out = np.empty(len(s), dtype=np.uint8)
    for i, ch in enumerate(s):
        out[i] = AA_TO_ID[ch]
    return out


def decode_aa_tokens(tokens: np.ndarray | Sequence[int]) -> str:
    chars: list[str] = []
    for t in tokens:
        ti = int(t)
        if ti == PAD_TOKEN_ID:
            break
        if 0 <= ti < VOCAB_AA:
            chars.append(AA20[ti])
    return "".join(chars)


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats and numpy/Path values for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def quantize_ca_to_20states(
    ca_coords: np.ndarray,
    coord_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Quantize local C_alpha geometry deterministically into 20 SE(3)-invariant structural states.

    Used when pre-computed Foldseek 3Di tokens are absent from a corpus archive.
    Combines 5 local virtual-bond cosine angle bins with 4 spatial neighbor-density
    bins within 10 A (5 * 4 = 20 states in ``0..19``), using ``STRUCT_3DI_PAD_ID`` (20)
    where coordinates are missing.
    """
    n_res = int(ca_coords.shape[0])
    out = np.full(n_res, STRUCT_3DI_PAD_ID, dtype=np.uint8)
    if n_res == 0:
        return out
    mask = np.ones(n_res, dtype=np.bool_) if coord_mask is None else np.asarray(coord_mask, dtype=np.bool_)
    ca = np.asarray(ca_coords, dtype=np.float32)

    cos_theta = np.zeros(n_res, dtype=np.float32)
    if n_res >= 3:
        v_prev = ca[:-2] - ca[1:-1]
        v_next = ca[2:] - ca[1:-1]
        n_prev = np.linalg.norm(v_prev, axis=-1, keepdims=True)
        n_next = np.linalg.norm(v_next, axis=-1, keepdims=True)
        valid_mid = (n_prev[:, 0] > 1e-4) & (n_next[:, 0] > 1e-4) & mask[:-2] & mask[1:-1] & mask[2:]
        dots = np.sum((v_prev / np.maximum(n_prev, 1e-6)) * (v_next / np.maximum(n_next, 1e-6)), axis=-1)
        cos_theta[1:-1] = np.where(valid_mid, np.clip(dots, -1.0, 1.0), 0.0)
        cos_theta[0] = cos_theta[1]
        cos_theta[-1] = cos_theta[-2]

    diff = ca[:, None, :] - ca[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    pair_ok = mask[:, None] & mask[None, :]
    nbr_cnt = np.sum((dist2 < 100.0) & (dist2 > 1e-4) & pair_ok, axis=-1)

    ang_edges = np.array([-0.6, -0.15, 0.25, 0.6], dtype=np.float32)
    den_edges = np.array([4, 8, 12], dtype=np.int64)
    ang_bin = np.searchsorted(ang_edges, cos_theta, side="right")
    den_bin = np.searchsorted(den_edges, nbr_cnt, side="right")
    states = (ang_bin * 4 + den_bin).astype(np.uint8)
    out[mask] = np.clip(states[mask], 0, VOCAB_AA - 1)
    return out


@dataclass
class ClosedLoopCorpus:
    """In-memory compact corpus supporting variable-length sequences, clusters, folds, 3D CA coords, 3Di, and seq conditioning."""

    tokens_flat: np.ndarray              # uint8[total_tokens] in 0..19 (or 20=missing for 3Di target mode)
    offsets: np.ndarray                  # int64[N + 1]
    lengths: np.ndarray                  # int32[N]
    cluster_ids: np.ndarray              # str[N]
    fold_ids: np.ndarray                 # str[N]
    seq_ids: np.ndarray                  # str[N]
    ca_coords_flat: np.ndarray | None = None   # float32[total_tokens, 3]
    coord_mask_flat: np.ndarray | None = None  # bool[total_tokens]
    struct_3di_flat: np.ndarray | None = None  # uint8[total_tokens] in 0..19 (20=pad/unmasked)
    cond_seq_flat: np.ndarray | None = None    # uint8[total_tokens] in 0..19 (unmasked AA seq for struct/subordinate conditioning)

    def __post_init__(self) -> None:
        self.tokens_flat = np.asarray(self.tokens_flat, dtype=np.uint8)
        self.offsets = np.asarray(self.offsets, dtype=np.int64)
        self.lengths = np.asarray(self.lengths, dtype=np.int32)
        self.cluster_ids = np.asarray(self.cluster_ids, dtype=str)
        self.fold_ids = np.asarray(self.fold_ids, dtype=str)
        self.seq_ids = np.asarray(self.seq_ids, dtype=str)
        if self.offsets.size != self.lengths.size + 1:
            raise ValueError(f"offsets size {self.offsets.size} != lengths size {self.lengths.size} + 1")
        expected_total = int(self.offsets[-1]) if self.offsets.size > 0 else 0
        if self.tokens_flat.size != expected_total:
            raise ValueError(f"tokens_flat size {self.tokens_flat.size} != offsets[-1] {expected_total}")
        if self.ca_coords_flat is not None:
            self.ca_coords_flat = np.asarray(self.ca_coords_flat, dtype=np.float32)
            if self.ca_coords_flat.shape != (expected_total, 3):
                raise ValueError(f"ca_coords_flat shape {self.ca_coords_flat.shape} != ({expected_total}, 3)")
        if self.coord_mask_flat is not None:
            self.coord_mask_flat = np.asarray(self.coord_mask_flat, dtype=np.bool_)
            if self.coord_mask_flat.shape != (expected_total,):
                raise ValueError(f"coord_mask_flat shape {self.coord_mask_flat.shape} != ({expected_total},)")
        if self.struct_3di_flat is not None:
            self.struct_3di_flat = np.asarray(self.struct_3di_flat, dtype=np.uint8)
            if self.struct_3di_flat.shape != (expected_total,):
                raise ValueError(f"struct_3di_flat shape {self.struct_3di_flat.shape} != ({expected_total},)")
            if expected_total > 0 and int(self.struct_3di_flat.max()) > STRUCT_3DI_PAD_ID:
                raise ValueError(f"struct_3di_flat contains invalid token > {STRUCT_3DI_PAD_ID}")
        if self.cond_seq_flat is not None:
            self.cond_seq_flat = np.asarray(self.cond_seq_flat, dtype=np.uint8)
            if self.cond_seq_flat.shape != (expected_total,):
                raise ValueError(f"cond_seq_flat shape {self.cond_seq_flat.shape} != ({expected_total},)")

    @property
    def n_sequences(self) -> int:
        return int(self.lengths.size)

    @property
    def total_tokens(self) -> int:
        return int(self.tokens_flat.size)

    @property
    def has_3d(self) -> bool:
        return self.ca_coords_flat is not None and self.coord_mask_flat is not None

    @property
    def has_3di(self) -> bool:
        return self.struct_3di_flat is not None

    @property
    def has_cond_seq(self) -> bool:
        return self.cond_seq_flat is not None

    def as_struct_3di_target(
        self,
        *,
        condition_on_seq: bool = False,
        allow_synthetic_ca_quantization: bool = False,
    ) -> ClosedLoopCorpus:
        """Return a view with struct_3di_flat as primary target tokens and optional unmasked AA sequence conditioning."""
        ensured = self.ensure_struct_3di(allow_synthetic_ca_quantization=allow_synthetic_ca_quantization)
        assert ensured.struct_3di_flat is not None
        return ClosedLoopCorpus(
            tokens_flat=ensured.struct_3di_flat.copy(),
            offsets=ensured.offsets.copy(),
            lengths=ensured.lengths.copy(),
            cluster_ids=ensured.cluster_ids.copy(),
            fold_ids=ensured.fold_ids.copy(),
            seq_ids=ensured.seq_ids.copy(),
            ca_coords_flat=ensured.ca_coords_flat,
            coord_mask_flat=ensured.coord_mask_flat,
            struct_3di_flat=ensured.struct_3di_flat,
            cond_seq_flat=ensured.tokens_flat.copy() if condition_on_seq else None,
        )

    def ensure_struct_3di(self, *, allow_synthetic_ca_quantization: bool = False) -> ClosedLoopCorpus:
        """Verify real Foldseek 3Di tokens are present (failing fast on natural data lacking struct_3di_flat)."""
        if self.has_3di and self.struct_3di_flat is not None:
            if self.total_tokens > 0 and not bool(np.any(self.struct_3di_flat < VOCAB_AA)):
                raise ValueError(
                    "Corpus carries struct_3di_flat with zero valid 3Di tokens (all STRUCT_3DI_PAD_ID=20); "
                    "cannot run discrete_3di conditioning on unannotated/random sequences."
                )
            return self
        if not allow_synthetic_ca_quantization:
            raise ValueError(
                "discrete_3di conditioning requires real Foldseek struct_3di_flat in the corpus archive; "
                "silent heuristic CA quantization fallback is disabled (pass allow_synthetic_ca_quantization=True "
                "only for synthetic 3D scaffolds)."
            )
        if not self.has_3d or self.ca_coords_flat is None or self.coord_mask_flat is None:
            raise ValueError("Cannot derive synthetic discrete_3di tokens without 3D coordinates")
        out_3di = np.empty(self.total_tokens, dtype=np.uint8)
        for i in range(self.n_sequences):
            s, e = int(self.offsets[i]), int(self.offsets[i + 1])
            out_3di[s:e] = quantize_ca_to_20states(self.ca_coords_flat[s:e], self.coord_mask_flat[s:e])
        return ClosedLoopCorpus(
            tokens_flat=self.tokens_flat,
            offsets=self.offsets,
            lengths=self.lengths,
            cluster_ids=self.cluster_ids,
            fold_ids=self.fold_ids,
            seq_ids=self.seq_ids,
            ca_coords_flat=self.ca_coords_flat,
            coord_mask_flat=self.coord_mask_flat,
            struct_3di_flat=out_3di,
        )

    def get_tokens(self, idx: int) -> np.ndarray:
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
        return self.tokens_flat[s:e]

    def get_sequence(self, idx: int) -> str:
        return decode_aa_tokens(self.get_tokens(idx))

    def subset(self, indices: Sequence[int] | np.ndarray) -> ClosedLoopCorpus:
        idx_arr = np.asarray(indices, dtype=np.int64)
        lens = self.lengths[idx_arr]
        offsets = np.zeros(idx_arr.size + 1, dtype=np.int64)
        np.cumsum(lens, out=offsets[1:])
        total = int(offsets[-1])
        tok_flat = np.empty(total, dtype=np.uint8)
        ca_flat = np.empty((total, 3), dtype=np.float32) if self.has_3d else None
        cm_flat = np.empty(total, dtype=np.bool_) if self.has_3d else None
        s3di_flat = np.empty(total, dtype=np.uint8) if self.has_3di else None
        cseq_flat = np.empty(total, dtype=np.uint8) if self.has_cond_seq else None
        for out_i, src_i in enumerate(idx_arr):
            s0, e0 = int(self.offsets[src_i]), int(self.offsets[src_i + 1])
            s1, e1 = int(offsets[out_i]), int(offsets[out_i + 1])
            tok_flat[s1:e1] = self.tokens_flat[s0:e0]
            if self.has_3d and ca_flat is not None and cm_flat is not None:
                ca_flat[s1:e1] = self.ca_coords_flat[s0:e0]
                cm_flat[s1:e1] = self.coord_mask_flat[s0:e0]
            if self.has_3di and s3di_flat is not None and self.struct_3di_flat is not None:
                s3di_flat[s1:e1] = self.struct_3di_flat[s0:e0]
            if self.has_cond_seq and cseq_flat is not None and self.cond_seq_flat is not None:
                cseq_flat[s1:e1] = self.cond_seq_flat[s0:e0]
        return ClosedLoopCorpus(
            tokens_flat=tok_flat,
            offsets=offsets,
            lengths=lens,
            cluster_ids=self.cluster_ids[idx_arr],
            fold_ids=self.fold_ids[idx_arr],
            seq_ids=self.seq_ids[idx_arr],
            ca_coords_flat=ca_flat,
            coord_mask_flat=cm_flat,
            struct_3di_flat=s3di_flat,
            cond_seq_flat=cseq_flat,
        )

    def collate_batch(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        device: torch.device | str | None = None,
        pad_to_multiple: int = 8,
        donor_indices_3d: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.size)
        lens = self.lengths[idx_arr]
        max_len = int(lens.max())
        padded = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple if pad_to_multiple > 1 else max_len

        tok_buf = np.full((bsz, padded), PAD_TOKEN_ID, dtype=np.uint8)
        for row_i, seq_i in enumerate(idx_arr):
            s, e = int(self.offsets[seq_i]), int(self.offsets[seq_i + 1])
            tok_buf[row_i, : e - s] = self.tokens_flat[s:e]

        ca_t: torch.Tensor | None = None
        cm_t: torch.Tensor | None = None
        if self.has_3d and self.ca_coords_flat is not None and self.coord_mask_flat is not None:
            ca_buf = np.zeros((bsz, padded, 3), dtype=np.float32)
            cm_buf = np.zeros((bsz, padded), dtype=np.bool_)
            src_3d = donor_indices_3d[idx_arr] if donor_indices_3d is not None else idx_arr
            for row_i, (seq_i, d_i) in enumerate(zip(idx_arr, src_3d)):
                l_seq = int(self.lengths[seq_i])
                ds, de = int(self.offsets[int(d_i)]), int(self.offsets[int(d_i) + 1])
                take = min(l_seq, de - ds)
                ca_buf[row_i, :take] = self.ca_coords_flat[ds : ds + take]
                cm_buf[row_i, :take] = self.coord_mask_flat[ds : ds + take]
            ca_t = torch.from_numpy(ca_buf).to(device=device)
            cm_t = torch.from_numpy(cm_buf).to(device=device)

        tok_t = torch.from_numpy(tok_buf).to(device=device, dtype=torch.long)
        len_t = torch.from_numpy(lens.astype(np.int64, copy=False)).to(device=device, dtype=torch.long)
        return tok_t, len_t, ca_t, cm_t

    def collate_3di(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        device: torch.device | str | None = None,
        pad_to_multiple: int = 8,
        donor_indices_3d: np.ndarray | None = None,
    ) -> torch.Tensor | None:
        if self.struct_3di_flat is None:
            return None
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.size)
        lens = self.lengths[idx_arr]
        max_len = int(lens.max())
        padded = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple if pad_to_multiple > 1 else max_len
        buf = np.full((bsz, padded), STRUCT_3DI_PAD_ID, dtype=np.uint8)
        src_3d = donor_indices_3d[idx_arr] if donor_indices_3d is not None else idx_arr
        for row_i, (seq_i, d_i) in enumerate(zip(idx_arr, src_3d)):
            l_seq = int(self.lengths[seq_i])
            ds, de = int(self.offsets[int(d_i)]), int(self.offsets[int(d_i) + 1])
            take = min(l_seq, de - ds)
            buf[row_i, :take] = self.struct_3di_flat[ds : ds + take]
        return torch.from_numpy(buf).to(device=device, dtype=torch.long)

    def collate_cond_seq(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        device: torch.device | str | None = None,
        pad_to_multiple: int = 8,
    ) -> torch.Tensor | None:
        if self.cond_seq_flat is None:
            return None
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.size)
        lens = self.lengths[idx_arr]
        max_len = int(lens.max())
        padded = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple if pad_to_multiple > 1 else max_len
        buf = np.full((bsz, padded), PAD_TOKEN_ID, dtype=np.uint8)
        for row_i, seq_i in enumerate(idx_arr):
            s, e = int(self.offsets[seq_i]), int(self.offsets[seq_i + 1])
            buf[row_i, : e - s] = self.cond_seq_flat[s:e]
        return torch.from_numpy(buf).to(device=device, dtype=torch.long)

    def collate_batch_with_3di(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        device: torch.device | str | None = None,
        pad_to_multiple: int = 8,
        donor_indices_3d: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        tok_t, len_t, ca_t, cm_t = self.collate_batch(
            indices,
            device=device,
            pad_to_multiple=pad_to_multiple,
            donor_indices_3d=donor_indices_3d,
        )
        s3di_t = self.collate_3di(
            indices,
            device=device,
            pad_to_multiple=pad_to_multiple,
            donor_indices_3d=donor_indices_3d,
        )
        return tok_t, len_t, ca_t, cm_t, s3di_t

    @classmethod
    def from_sequences(
        cls,
        sequences: Sequence[str | np.ndarray],
        *,
        cluster_ids: Sequence[str] | None = None,
        fold_ids: Sequence[str] | None = None,
        seq_ids: Sequence[str] | None = None,
        ca_coords_list: Sequence[np.ndarray] | None = None,
        coord_mask_list: Sequence[np.ndarray] | None = None,
        struct_3di_list: Sequence[np.ndarray] | None = None,
    ) -> ClosedLoopCorpus:
        encoded = [
            encode_aa_sequence(s) if isinstance(s, str) else np.asarray(s, dtype=np.uint8)
            for s in sequences
        ]
        n = len(encoded)
        lens = np.asarray([len(a) for a in encoded], dtype=np.int32)
        offsets = np.zeros(n + 1, dtype=np.int64)
        if n > 0:
            np.cumsum(lens, out=offsets[1:])
            tok_flat = np.concatenate(encoded).astype(np.uint8, copy=False)
        else:
            tok_flat = np.zeros(0, dtype=np.uint8)

        cids = np.asarray(cluster_ids if cluster_ids is not None else [f"c_{i}" for i in range(n)], dtype=str)
        fids = np.asarray(fold_ids if fold_ids is not None else [f"f_{i}" for i in range(n)], dtype=str)
        sids = np.asarray(seq_ids if seq_ids is not None else [f"s_{i}" for i in range(n)], dtype=str)

        ca_flat = None
        cm_flat = None
        if ca_coords_list is not None:
            ca_flat = np.concatenate([np.asarray(c, dtype=np.float32) for c in ca_coords_list], axis=0)
            if coord_mask_list is not None:
                cm_flat = np.concatenate([np.asarray(m, dtype=np.bool_) for m in coord_mask_list], axis=0)
            else:
                cm_flat = np.ones(tok_flat.size, dtype=np.bool_)
        s3di_flat = None
        if struct_3di_list is not None:
            s3di_flat = np.concatenate([np.asarray(s, dtype=np.uint8) for s in struct_3di_list], axis=0)
        return cls(
            tokens_flat=tok_flat,
            offsets=offsets,
            lengths=lens,
            cluster_ids=cids,
            fold_ids=fids,
            seq_ids=sids,
            ca_coords_flat=ca_flat,
            coord_mask_flat=cm_flat,
            struct_3di_flat=s3di_flat,
        )

    @classmethod
    def from_npz(cls, path: Path | str) -> ClosedLoopCorpus:
        p = Path(path)
        with np.load(p, allow_pickle=False) as d:
            tokens_flat = np.asarray(d["tokens_flat"], dtype=np.uint8)
            offsets = np.asarray(d["offsets"], dtype=np.int64)
            lengths = np.asarray(d["lengths"], dtype=np.int32)
            n = int(lengths.size)
            if "cluster_ids" in d:
                raw_cids = np.asarray(d["cluster_ids"])
                if "cluster_names" in d and raw_cids.dtype.kind in ("i", "u"):
                    c_names = np.asarray(d["cluster_names"], dtype=str)
                    cids = np.asarray(
                        [
                            c_names[int(x)]
                            if 0 <= int(x) < c_names.size
                            else (f"singleton_{idx}" if int(x) < 0 else f"c_{int(x)}")
                            for idx, x in enumerate(raw_cids)
                        ],
                        dtype=str,
                    )
                else:
                    cids = raw_cids.astype(str)
            elif "cath_h" in d:
                cids = np.asarray(d["cath_h"], dtype=str)
            else:
                cids = np.asarray([f"c_{i}" for i in range(n)], dtype=str)

            if "fold_ids" in d:
                fids = np.asarray(d["fold_ids"], dtype=str)
            elif "cath_topologies" in d:
                fids = np.asarray(d["cath_topologies"], dtype=str)
            elif "cath_t" in d:
                fids = np.asarray(d["cath_t"], dtype=str)
            else:
                fids = np.asarray([f"f_{i}" for i in range(n)], dtype=str)

            if "seq_ids" in d:
                sids = np.asarray(d["seq_ids"], dtype=str)
            elif "ids" in d:
                sids = np.asarray(d["ids"], dtype=str)
            else:
                sids = np.asarray([f"s_{i}" for i in range(n)], dtype=str)

            ca_flat = np.asarray(d["ca_coords_flat"], dtype=np.float32) if "ca_coords_flat" in d else None
            cm_flat = np.asarray(d["coord_mask_flat"], dtype=np.bool_) if "coord_mask_flat" in d else None
            if ca_flat is None and "ca_coords" in d:
                ca_pad = np.asarray(d["ca_coords"], dtype=np.float32)
                cm_pad = np.asarray(d["coord_mask"], dtype=np.bool_) if "coord_mask" in d else np.ones(ca_pad.shape[:2], dtype=np.bool_)
                ca_flat = np.concatenate([ca_pad[i, : int(lengths[i])] for i in range(n)], axis=0)
                cm_flat = np.concatenate([cm_pad[i, : int(lengths[i])] for i in range(n)], axis=0)
            s3di_flat = None
            if "struct_3di_flat" in d:
                s3di_flat = np.asarray(d["struct_3di_flat"], dtype=np.uint8)
            elif "tokens_3di_flat" in d:
                s3di_flat = np.asarray(d["tokens_3di_flat"], dtype=np.uint8)
        return cls(
            tokens_flat=tokens_flat,
            offsets=offsets,
            lengths=lengths,
            cluster_ids=cids,
            fold_ids=fids,
            seq_ids=sids,
            ca_coords_flat=ca_flat,
            coord_mask_flat=cm_flat,
            struct_3di_flat=s3di_flat,
        )


def build_deranged_3d_indices(
    lengths: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    seed: int = 20261213,
) -> np.ndarray:
    """Construct a cross-cluster length-matched derangement with zero fixed points."""
    n = int(lengths.size)
    if n < 2:
        raise ValueError("Cannot construct a derangement for fewer than 2 sequences")
    rng = np.random.Generator(np.random.PCG64(seed))
    donor = np.full(n, -1, dtype=np.int64)
    uniq_clusters = np.unique(cluster_ids)
    has_multi_cluster = uniq_clusters.size > 1

    by_len: dict[int, np.ndarray] = {}
    for l_val in np.unique(lengths):
        by_len[int(l_val)] = np.flatnonzero(lengths == l_val)

    all_idx = np.arange(n, dtype=np.int64)
    for i in range(n):
        l_i = int(lengths[i])
        c_i = cluster_ids[i]
        same_len = by_len[l_i]
        cands = same_len[cluster_ids[same_len] != c_i] if has_multi_cluster else same_len[same_len != i]
        if cands.size == 0:
            # Relax to nearest-length sequences from other clusters (>= l_i preferred)
            other = all_idx[cluster_ids != c_i] if has_multi_cluster else all_idx[all_idx != i]
            diffs = np.abs(lengths[other].astype(np.int64) - l_i)
            min_d = int(diffs.min())
            cands = other[diffs == min_d]
        donor[i] = int(cands[int(rng.integers(0, cands.size))])

    if np.any(donor == all_idx):
        raise RuntimeError("Derangement produced a fixed point")
    if has_multi_cluster and np.any(cluster_ids[donor] == cluster_ids):
        raise RuntimeError("Cross-cluster derangement matched same cluster")
    return donor


@dataclass(frozen=True)
class ClosedLoopBatch:
    """Prepared batch with canonical input_vocab=22 (0..19 AA, 20 SPECIAL, 21 PAD)."""

    objective: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    targets: torch.Tensor
    loss_mask: torch.Tensor
    n_loss_per_seq: torch.Tensor
    lengths: torch.Tensor
    ca_coords: torch.Tensor | None = None
    coord_mask: torch.Tensor | None = None
    struct_3di: torch.Tensor | None = None


def _sample_uniform_subset_mask(
    lengths: torch.Tensor,
    n_mask: torch.Tensor,
    max_len: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    bsz = int(lengths.shape[0])
    device = lengths.device
    pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
    valid = pos < lengths.unsqueeze(1)
    noise = torch.rand((bsz, max_len), device=device, generator=generator, dtype=torch.float32)
    priorities = torch.where(valid, noise, torch.full_like(noise, 2.0))
    order = torch.argsort(priorities, dim=-1)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    mask.scatter_(1, order, pos < n_mask.unsqueeze(1))
    return mask & valid


def prepare_closed_loop_batch(
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    objective: str,
    *,
    ca_coords: torch.Tensor | None = None,
    coord_mask: torch.Tensor | None = None,
    struct_3di: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> ClosedLoopBatch:
    """Prepare AR, MLM-15%, or MDM (OA-Uniform) batch using input_vocab=22."""
    canon = canonicalize_objective(objective)
    bsz, max_len = tokens.shape
    device = tokens.device
    pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
    valid = pos < lengths.unsqueeze(1)
    targets = torch.where(valid, tokens.to(dtype=torch.long), PAD_TOKEN_ID)

    valid_tok = valid & (tokens.to(dtype=torch.long) < VOCAB_AA)

    if canon == "ar":
        input_ids = torch.full((bsz, max_len), PAD_TOKEN_ID, dtype=torch.long, device=device)
        input_ids[:, 0] = SPECIAL_TOKEN_ID
        if max_len > 1:
            shifted_valid = pos[:, 1:] < lengths.unsqueeze(1)
            shifted_tok = torch.where(tokens[:, :-1].to(dtype=torch.long) < VOCAB_AA, tokens[:, :-1].to(dtype=torch.long), SPECIAL_TOKEN_ID)
            input_ids[:, 1:] = torch.where(shifted_valid, shifted_tok, PAD_TOKEN_ID)
        return ClosedLoopBatch(
            objective="ar",
            input_ids=input_ids,
            attention_mask=valid,
            targets=targets,
            loss_mask=valid_tok,
            n_loss_per_seq=valid_tok.sum(dim=-1).to(dtype=torch.long),
            lengths=lengths.to(dtype=torch.long),
            ca_coords=ca_coords,
            coord_mask=coord_mask,
            struct_3di=struct_3di,
        )

    if canon == "mlm_15":
        k_mask = torch.clamp(torch.round(lengths.float() * 0.15).long(), min=1)
        k_mask = torch.minimum(k_mask, lengths.long())
    else:  # oa_uniform
        perm = torch.randperm(bsz, device=device, generator=generator, dtype=torch.long).float()
        jitter = torch.rand(bsz, device=device, generator=generator, dtype=torch.float32)
        u = (perm + jitter) / float(max(1, bsz))
        k_mask = torch.clamp(torch.floor(u * lengths.float()).long() + 1, min=1)
        k_mask = torch.minimum(k_mask, lengths.long())

    loss_mask = _sample_uniform_subset_mask(lengths, k_mask, max_len, generator=generator) & valid_tok
    safe_inputs = torch.where(valid_tok, targets, torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID))
    input_ids = torch.where(loss_mask, SPECIAL_TOKEN_ID, safe_inputs)
    return ClosedLoopBatch(
        objective=canon,
        input_ids=input_ids,
        attention_mask=valid,
        targets=targets,
        loss_mask=loss_mask,
        n_loss_per_seq=loss_mask.sum(dim=-1).to(dtype=torch.long).clamp(min=1),
        lengths=lengths.to(dtype=torch.long),
        ca_coords=ca_coords,
        coord_mask=coord_mask,
        struct_3di=struct_3di,
    )


def compute_closed_loop_loss(logits: torch.Tensor, batch: ClosedLoopBatch) -> torch.Tensor:
    """Compute exact fp32 objective cross-entropy in nats/residue."""
    safe_targets = torch.where(batch.loss_mask, batch.targets, torch.zeros_like(batch.targets))
    tok_ce = F.cross_entropy(logits.float().transpose(1, 2), safe_targets, reduction="none")
    masked_ce = torch.where(batch.loss_mask, tok_ce, torch.zeros_like(tok_ce))

    if batch.objective == "oa_uniform":
        per_seq = masked_ce.sum(dim=-1) / batch.n_loss_per_seq.float().clamp(min=1.0)
        weights = batch.lengths.float()
        return (per_seq * weights).sum() / weights.sum().clamp(min=1.0)
    return masked_ce.sum() / batch.loss_mask.sum().float().clamp(min=1.0)


def expected_loss_tokens_for_lengths(lengths: np.ndarray | Sequence[int], objective: str) -> float:
    """Exact global step denominator matching compute_closed_loop_loss across DDP ranks & micro-batches."""
    canon = canonicalize_objective(objective)
    arr = np.asarray(lengths, dtype=np.int64)
    if arr.size == 0:
        return 0.0
    if canon == "mlm_15":
        k_m = np.maximum(1, np.minimum(arr, np.rint(arr.astype(np.float32) * np.float32(0.15)).astype(np.int64)))
        return float(k_m.sum())
    return float(arr.sum())


def micro_batch_loss_weight(
    batch: ClosedLoopBatch,
    total_step_denom: float,
    world_size: int,
    *,
    lengths_np: np.ndarray | Sequence[int] | None = None,
) -> float:
    """Exact micro-batch multiplier without GPU-CPU sync when lengths_np is provided."""
    if lengths_np is not None:
        num = expected_loss_tokens_for_lengths(lengths_np, batch.objective)
    elif batch.objective == "mlm_15":
        num = float(batch.loss_mask.sum().item())
    else:
        num = float(batch.lengths.sum().item())
    return float(world_size) * num / max(1.0, float(total_step_denom))


def compute_disjoint_mask_groups(
    seq_indices: Sequence[int] | np.ndarray,
    lengths: np.ndarray,
    max_len: int,
    *,
    n_groups: int = DISJOINT_PASSES,
    seed: int = 20261213,
) -> np.ndarray:
    """Partition every sequence's real positions [0, L_i) into ``n_groups`` disjoint exhaustive masks."""
    idx_arr = np.asarray(seq_indices, dtype=np.int64)
    groups = np.full((idx_arr.size, max_len), -1, dtype=np.int16)
    for row_i, seq_id in enumerate(idx_arr):
        l_i = int(lengths[row_i])
        rng = np.random.Generator(np.random.PCG64([int(seed), int(seq_id)]))
        perm = rng.permutation(l_i)
        groups[row_i, :l_i] = (perm % int(n_groups)).astype(np.int16)
    return groups


@torch.no_grad()
def golden_section_temperature_calibration(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    log_tau_bounds: tuple[float, float] = (-6.0, 10.0),
    n_iter: int = 44,
    chunk_size: int = 262_144,
) -> dict[str, float | bool | tuple[float, float]]:
    """Solve convex Eq. (10): L_F = min_{tau>0} L_F(tau) + Delta_cal in bits/res."""
    n_tok = int(targets.numel())
    w = (
        torch.ones(n_tok, dtype=torch.float64, device=logits.device)
        if weights is None
        else weights.to(dtype=torch.float64, device=logits.device).reshape(-1)
    )
    w_sum = float(w.sum().item())
    if n_tok == 0 or w_sum <= 0.0:
        return {
            **dict.fromkeys(("L_raw", "L_cal", "tau_star", "delta_cal"), float("nan")),
            "tau_at_bound": False,
            "log_tau_bounds": log_tau_bounds,
        }

    tgt = targets.reshape(-1).long()
    lg = logits.reshape(-1, VOCAB_AA)

    def _eval_tau(tau: float) -> float:
        inv_t = 1.0 / float(tau)
        total_nats = 0.0
        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            ce = F.cross_entropy(lg[s:e].float() * inv_t, tgt[s:e], reduction="none").double()
            total_nats += float((ce * w[s:e]).sum().item())
        return total_nats / (w_sum * LN2)

    l_raw = _eval_tau(1.0)
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = float(log_tau_bounds[0]), float(log_tau_bounds[1])
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = _eval_tau(math.exp(c))
    fd = _eval_tau(math.exp(d))

    for _ in range(int(n_iter)):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _eval_tau(math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _eval_tau(math.exp(d))

    best_log_tau = 0.5 * (a + b)
    tau_star = math.exp(best_log_tau)
    l_cal = min(l_raw, _eval_tau(tau_star), H_0)
    if l_cal >= l_raw:
        tau_star = 1.0
        l_cal = l_raw
    delta_cal = max(0.0, l_raw - l_cal)
    return {
        "L_raw": float(l_raw),
        "L_cal": float(l_cal),
        "tau_star": float(tau_star),
        "delta_cal": float(delta_cal),
        "tau_at_bound": min(abs(best_log_tau - bound) for bound in log_tau_bounds) <= 1e-4,
        "log_tau_bounds": log_tau_bounds,
    }


@torch.no_grad()
def sharded_gpu_temperature_calibration(
    logits_local: torch.Tensor,
    targets_local: torch.Tensor,
    weights_local: torch.Tensor | None = None,
    *,
    is_dist: bool | None = None,
    device: torch.device | str | None = None,
    log_tau_bounds: tuple[float, float] = (-6.0, 10.0),
    chunk_size: int = 32_768,
) -> dict[str, float | bool | tuple[float, float]]:
    """Distributed 3-stage vectorized GPU temperature calibration without CPU all_gather or duplicate scans."""
    eff_dist = (dist.is_available() and dist.is_initialized()) if is_dist is None else bool(is_dist)
    dev = torch.device(device) if device is not None else logits_local.device
    lg = logits_local.to(device=dev, dtype=torch.float32).reshape(-1, VOCAB_AA)
    tgt = targets_local.to(device=dev, dtype=torch.long).reshape(-1)
    n_loc = int(tgt.numel())
    if weights_local is None:
        wt = torch.ones((n_loc,), dtype=torch.float64, device=dev)
    else:
        wt = weights_local.to(device=dev, dtype=torch.float64).reshape(-1)

    w_loc_sum = float(wt.sum().item()) if n_loc > 0 else 0.0
    w_tot = _dist_all_reduce_sum_f64(w_loc_sum, dev) if eff_dist else w_loc_sum
    if w_tot <= 0.0:
        return {
            **dict.fromkeys(("L_raw", "L_cal", "tau_star", "delta_cal"), float("nan")),
            "tau_at_bound": False,
            "log_tau_bounds": log_tau_bounds,
        }

    def _eval_grid(log_taus: torch.Tensor) -> torch.Tensor:
        inv_ts = torch.exp(-log_taus.to(device=dev, dtype=torch.float32))  # [G]
        n_g = int(inv_ts.numel())
        acc = torch.zeros((n_g,), dtype=torch.float64, device=dev)
        if n_loc > 0:
            # Vectorized evaluation over chunks of tokens * G temperatures
            t_chunk = max(256, min(int(chunk_size), 524_288 // max(1, n_g)))
            for s in range(0, n_loc, t_chunk):
                e = min(n_loc, s + t_chunk)
                lg_c = lg[s:e]  # [M, V]
                tg_c = tgt[s:e]  # [M]
                wt_c = wt[s:e]  # [M]
                true_lg = lg_c.gather(1, tg_c.unsqueeze(1)).squeeze(1)  # [M]
                scaled = lg_c.unsqueeze(1) * inv_ts[None, :, None]  # [M, G, V]
                lse = torch.logsumexp(scaled, dim=-1)  # [M, G]
                ce = (lse - true_lg.unsqueeze(1) * inv_ts[None, :]).double()  # [M, G]
                acc += (ce * wt_c.unsqueeze(1)).sum(dim=0)
        if eff_dist:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        return acc / (w_tot * LN2)

    # Stage 1: coarse 65-point sweep over [-6.0, 10.0] + exact tau=1.0 (log_tau=0.0)
    lo, hi = float(log_tau_bounds[0]), float(log_tau_bounds[1])
    grid1 = torch.linspace(lo, hi, 65, device=dev, dtype=torch.float64)
    grid1_ext = torch.cat([grid1, torch.zeros(1, device=dev, dtype=torch.float64)], dim=0)
    vals1_ext = _eval_grid(grid1_ext)
    vals1 = vals1_ext[:-1]
    l_raw = float(vals1_ext[-1].item())
    best_i1 = int(torch.argmin(vals1).item())
    step1 = (hi - lo) / 64.0
    lo2 = max(lo, float(grid1[best_i1].item()) - 1.5 * step1)
    hi2 = min(hi, float(grid1[best_i1].item()) + 1.5 * step1)

    # Stage 2: medium 65-point sweep around Stage-1 minimum
    grid2 = torch.linspace(lo2, hi2, 65, device=dev, dtype=torch.float64)
    vals2 = _eval_grid(grid2)
    best_i2 = int(torch.argmin(vals2).item())
    step2 = (hi2 - lo2) / 64.0
    lo3 = max(lo2, float(grid2[best_i2].item()) - 1.5 * step2)
    hi3 = min(hi2, float(grid2[best_i2].item()) + 1.5 * step2)

    # Stage 3: fine 33-point sweep (step < 0.001 in log_tau -> < 1e-6 bits/res error)
    grid3 = torch.linspace(lo3, hi3, 33, device=dev, dtype=torch.float64)
    vals3 = _eval_grid(grid3)
    best_i3 = int(torch.argmin(vals3).item())
    best_log_tau = float(grid3[best_i3].item())
    best_val = float(vals3[best_i3].item())

    tau_star = math.exp(best_log_tau)
    l_cal = min(l_raw, best_val, H_0)
    if l_cal >= l_raw:
        tau_star = 1.0
        l_cal = l_raw
    delta_cal = max(0.0, l_raw - l_cal)
    return {
        "L_raw": float(l_raw),
        "L_cal": float(l_cal),
        "tau_star": float(tau_star),
        "delta_cal": float(delta_cal),
        "tau_at_bound": min(abs(best_log_tau - bound) for bound in log_tau_bounds) <= 1e-4,
        "log_tau_bounds": log_tau_bounds,
    }


def _autocast_ctx(device: torch.device, precision: str) -> Any:
    if str(precision).lower() == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _dist_all_reduce_sum_f64(val: float, device: torch.device) -> float:
    if not (dist.is_available() and dist.is_initialized()):
        return float(val)
    t = torch.tensor([float(val)], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def init_closed_loop_distributed(timeout_minutes: int = 30) -> tuple[torch.device, bool, int]:
    """Initialize DDP with 30-minute timeout and device_id (with fallback for older PyTorch)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        timeout = datetime.timedelta(minutes=int(timeout_minutes))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dev = torch.device(f"cuda:{local_rank}")
            try:
                dist.init_process_group(backend="nccl", timeout=timeout, device_id=dev)
            except TypeError:
                dist.init_process_group(backend="nccl", timeout=timeout)
            return dev, True, int(os.environ["RANK"])
        dist.init_process_group(backend="gloo", timeout=timeout)
        return torch.device("cpu"), True, int(os.environ["RANK"])
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return dev, False, 0


@torch.no_grad()
def evaluate_corpus_nll(
    model: nn.Module,
    corpus: ClosedLoopCorpus,
    *,
    objective: str,
    eval_mode: str = "native",
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = 16,
    eval_seed: int = 20261213,
    donor_indices_3d: np.ndarray | None = None,
    active_3d: bool = True,
    eval_temperature_calibration: bool = False,
    cal_max_tokens: int = 2_097_152,
    return_per_sequence: bool = False,
    distributed: bool | None = None,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Evaluate per-residue cross-entropy (bits/res) in 'native' or '7pass' disjoint-mask mode."""
    if float(temperature) <= 0.0 or not math.isfinite(float(temperature)):
        raise ValueError(f"temperature must be finite and positive, got {temperature!r}")
    inv_temp = 1.0 / float(temperature)
    scale_logits = abs(float(temperature) - 1.0) > 1e-9
    canon = canonicalize_objective(objective)
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()
    device = next(raw_model.parameters()).device
    ac_ctx = _autocast_ctx(device, precision)

    n_seq = corpus.n_sequences
    if n_seq == 0:
        raise ValueError("Cannot evaluate empty corpus")

    is_dist = (dist.is_available() and dist.is_initialized()) if distributed is None else bool(distributed)
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1

    order_idx = np.argsort(corpus.lengths, kind="mergesort")
    batches = [order_idx[s : s + batch_size] for s in range(0, n_seq, batch_size)]

    total_bits_weighted = 0.0
    total_residues = 0.0
    per_seq_bits = np.zeros(n_seq, dtype=np.float64)
    cal_logits: list[torch.Tensor] = []
    cal_targets: list[torch.Tensor] = []
    cal_weights: list[torch.Tensor] = []
    collected_cal = 0
    local_cal_cap = max(2048, int(cal_max_tokens) // max(1, world))

    try:
        for b_idx in range(rank, len(batches), world):
            idx_arr = batches[b_idx]
            toks, lens, ca, cm, s3di = corpus.collate_batch_with_3di(
                idx_arr,
                device=device,
                donor_indices_3d=donor_indices_3d,
            )
            cseq = corpus.collate_cond_seq(idx_arr, device=device)
            bsz, max_len = toks.shape
            has_struct = (ca is not None) or (s3di is not None)
            act_t = torch.full((bsz,), bool(active_3d), dtype=torch.bool, device=device) if has_struct else None
            pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < lens.unsqueeze(1)
            valid_tok = valid & (toks < VOCAB_AA)

            if canon == "ar":
                batch = prepare_closed_loop_batch(toks, lens, "ar", ca_coords=ca, coord_mask=cm, struct_3di=s3di)
                with ac_ctx:
                    logits = raw_model(
                        batch.input_ids,
                        batch.attention_mask,
                        ca_coords=batch.ca_coords,
                        coord_mask=batch.coord_mask,
                        struct_3di=batch.struct_3di,
                        cond_seq_ids=cseq,
                        active_3d=act_t,
                    )
                safe_t = torch.where(batch.loss_mask, batch.targets, torch.zeros_like(batch.targets))
                lg_f = logits.float() * inv_temp if scale_logits else logits.float()
                ce = F.cross_entropy(lg_f.transpose(1, 2), safe_t, reduction="none") / LN2
                ce_m = torch.where(batch.loss_mask, ce, torch.zeros_like(ce))
                seq_sum = ce_m.sum(dim=-1)
                seq_cnt = batch.loss_mask.sum(dim=-1).float().clamp(min=1.0)
                per_seq_bits[idx_arr] = (seq_sum / seq_cnt).cpu().numpy()
                total_bits_weighted += float(seq_sum.sum().item())
                total_residues += float(batch.loss_mask.sum().item())

                if eval_temperature_calibration and collected_cal < local_cal_cap:
                    m_flat = batch.loss_mask.reshape(-1)
                    lg_sel = lg_f.reshape(-1, VOCAB_AA)[m_flat]
                    take = min(int(lg_sel.shape[0]), local_cal_cap - collected_cal)
                    if take > 0:
                        cal_logits.append(lg_sel[:take].detach())
                        cal_targets.append(batch.targets.reshape(-1)[m_flat][:take].detach())
                        cal_weights.append(torch.ones(take, dtype=torch.float32, device=device))
                        collected_cal += take

            elif eval_mode == "7pass":
                groups_np = compute_disjoint_mask_groups(
                    idx_arr, corpus.lengths[idx_arr], max_len, n_groups=DISJOINT_PASSES, seed=eval_seed
                )
                groups_t = torch.from_numpy(groups_np).to(device=device, dtype=torch.long)
                seq_bits_sum = torch.zeros(bsz, dtype=torch.float64, device=device)
                seq_cnt_sum = torch.zeros(bsz, dtype=torch.float64, device=device)
                safe_base = torch.where(valid_tok, toks, torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID))
                for g in range(DISJOINT_PASSES):
                    l_mask = (groups_t == g) & valid_tok
                    if not bool(l_mask.any()):
                        continue
                    inp = torch.where(l_mask, SPECIAL_TOKEN_ID, safe_base)
                    with ac_ctx:
                        logits = raw_model(
                            inp,
                            valid,
                            ca_coords=ca,
                            coord_mask=cm,
                            struct_3di=s3di,
                            cond_seq_ids=cseq,
                            active_3d=act_t,
                        )
                    safe_t = torch.where(l_mask, toks, torch.zeros_like(toks))
                    lg_f = logits.float() * inv_temp if scale_logits else logits.float()
                    ce = F.cross_entropy(lg_f.transpose(1, 2), safe_t, reduction="none") / LN2
                    ce_m = torch.where(l_mask, ce, torch.zeros_like(ce)).double()
                    seq_bits_sum += ce_m.sum(dim=-1)
                    seq_cnt_sum += l_mask.double().sum(dim=-1)
                    if eval_temperature_calibration and collected_cal < local_cal_cap:
                        m_flat = l_mask.reshape(-1)
                        lg_sel = lg_f.reshape(-1, VOCAB_AA)[m_flat]
                        take = min(int(lg_sel.shape[0]), local_cal_cap - collected_cal)
                        if take > 0:
                            cal_logits.append(lg_sel[:take].detach())
                            cal_targets.append(toks.reshape(-1)[m_flat][:take].detach())
                            cal_weights.append(torch.ones(take, dtype=torch.float32, device=device))
                            collected_cal += take

                per_seq_bits[idx_arr] = (seq_bits_sum / seq_cnt_sum.clamp(min=1.0)).cpu().numpy()
                total_bits_weighted += float(seq_bits_sum.sum().item())
                total_residues += float(seq_cnt_sum.sum().item())

            else:
                # Native 16-draw evaluation for MLM-15% and MDM (OA-Uniform)
                seq_bits_accum = torch.zeros(bsz, dtype=torch.float64, device=device)
                gen = torch.Generator(device=device)
                safe_base = torch.where(valid_tok, toks, torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID))
                for d_i in range(int(n_draws)):
                    gen.manual_seed(int(eval_seed) + 10_007 * d_i + int(b_idx))
                    if canon == "mlm_15":
                        k_m = torch.clamp(torch.round(lens.float() * 0.15).long(), min=1)
                        k_m = torch.minimum(k_m, lens)
                    else:
                        # Stratified OA-Uniform across n_draws
                        u = (float(d_i) + ((idx_arr % max(1, n_draws)) + 0.5) / float(n_draws)) / float(n_draws)
                        u_t = torch.tensor(u, device=device, dtype=torch.float32)
                        k_m = torch.clamp(torch.floor(u_t * lens.float()).long() + 1, min=1)
                        k_m = torch.minimum(k_m, lens)
                    l_mask = _sample_uniform_subset_mask(lens, k_m, max_len, generator=gen) & valid_tok
                    inp = torch.where(l_mask, SPECIAL_TOKEN_ID, safe_base)
                    with ac_ctx:
                        logits = raw_model(
                            inp,
                            valid,
                            ca_coords=ca,
                            coord_mask=cm,
                            struct_3di=s3di,
                            cond_seq_ids=cseq,
                            active_3d=act_t,
                        )
                    safe_t = torch.where(l_mask, toks, torch.zeros_like(toks))
                    lg_f = logits.float() * inv_temp if scale_logits else logits.float()
                    ce = F.cross_entropy(lg_f.transpose(1, 2), safe_t, reduction="none") / LN2
                    ce_m = torch.where(l_mask, ce, torch.zeros_like(ce)).double()
                    k_eff = l_mask.double().sum(dim=-1).clamp(min=1.0)
                    seq_draw_bpr = ce_m.sum(dim=-1) / k_eff
                    seq_bits_accum += seq_draw_bpr * valid_tok.double().sum(dim=-1)

                    if eval_temperature_calibration and collected_cal < local_cal_cap:
                        m_flat = l_mask.reshape(-1)
                        lg_sel = lg_f.reshape(-1, VOCAB_AA)[m_flat]
                        take = min(int(lg_sel.shape[0]), local_cal_cap - collected_cal)
                        if take > 0:
                            pos_w = (valid_tok.float().sum(dim=-1) / k_eff.float()).unsqueeze(1).expand_as(l_mask)
                            cal_logits.append(lg_sel[:take].detach())
                            cal_targets.append(toks.reshape(-1)[m_flat][:take].detach())
                            cal_weights.append(pos_w.reshape(-1)[m_flat][:take].detach())
                            collected_cal += take

                seq_mean_b = seq_bits_accum / float(n_draws)
                valid_cnt = valid_tok.double().sum(dim=-1)
                per_seq_bits[idx_arr] = (seq_mean_b / valid_cnt.clamp(min=1.0)).cpu().numpy()
                total_bits_weighted += float(seq_mean_b.sum().item())
                total_residues += float(valid_cnt.sum().item())
    finally:
        if was_training:
            raw_model.train()

    if is_dist:
        total_bits_weighted = _dist_all_reduce_sum_f64(total_bits_weighted, device)
        total_residues = _dist_all_reduce_sum_f64(total_residues, device)
    mean_bpr = total_bits_weighted / max(1.0, total_residues)

    if is_dist and return_per_sequence:
        arr_t = torch.from_numpy(per_seq_bits).to(device=device)
        dist.all_reduce(arr_t, op=dist.ReduceOp.SUM)
        per_seq_bits = arr_t.cpu().numpy()

    res: dict[str, Any] = {
        "loss_bits_per_res": float(mean_bpr),
        "n_sequences": int(n_seq),
        "total_residues": int(round(total_residues)),
    }
    if return_per_sequence:
        res["per_sequence_bits_per_res"] = per_seq_bits

    if eval_temperature_calibration:
        lg_local = (
            torch.cat(cal_logits, dim=0)
            if cal_logits
            else torch.empty((0, VOCAB_AA), dtype=torch.float32, device=device)
        )
        tg_local = (
            torch.cat(cal_targets, dim=0)
            if cal_targets
            else torch.empty((0,), dtype=torch.long, device=device)
        )
        wt_local = (
            torch.cat(cal_weights, dim=0)
            if cal_weights
            else torch.empty((0,), dtype=torch.float32, device=device)
        )
        cal = sharded_gpu_temperature_calibration(
            lg_local,
            tg_local,
            wt_local,
            is_dist=is_dist,
            device=device,
        )
        res["L_cal"] = max(float(mean_bpr) - float(cal["delta_cal"]), 0.0)
        res["tau_star"] = float(cal["tau_star"])
        res["delta_cal"] = float(cal["delta_cal"])
        res["tau_at_bound"] = cal["tau_at_bound"]
        res["log_tau_bounds"] = cal["log_tau_bounds"]

    return res


def synthetic_slice_to_corpora(
    store: Any,
    *,
    m_clusters: int,
    n_per_cluster: int,
    mode_3d: str = "seq_only",
) -> tuple[ClosedLoopCorpus, list[ClosedLoopCorpus], list[ClosedLoopCorpus]]:
    """Load bit-identical synthetic train slice, 3 unseen-homolog reserved sets, and 3 unseen-fold F sets."""
    d_tokens = int(m_clusters) * int(n_per_cluster) * 256
    sl = store.get_slice(D_tokens=d_tokens, M_families=int(m_clusters))
    uh_views = store.get_holdout_sets("unseen_homolog", M_families=int(m_clusters))
    uf_views = store.get_holdout_sets("unseen_fold", M_families=int(m_clusters))

    need_3d = str(mode_3d).strip().lower() not in ("seq_only", "none")
    ham = store.load_hamiltonian_and_track_params()[0] if need_3d else None

    def _to_corpus(view: Any) -> ClosedLoopCorpus:
        ca_list = (
            [ham.scaffolds_xyz[int(fid)] for fid in view.family_ids]
            if (need_3d and ham is not None)
            else None
        )
        s3di_list = (
            list(np.asarray(view.z1, dtype=np.uint8))
            if (need_3d and getattr(view, "z1", None) is not None)
            else None
        )
        return ClosedLoopCorpus.from_sequences(
            list(view.sequences),
            cluster_ids=[f"syn_{int(f)}" for f in view.family_ids],
            fold_ids=[f"syn_f_{int(f) // 8}" for f in view.family_ids],
            ca_coords_list=ca_list,
            struct_3di_list=s3di_list,
        )

    return _to_corpus(sl), [_to_corpus(v) for v in uh_views], [_to_corpus(v) for v in uf_views]


def load_holdout_sets(
    path_or_dir: Path | str | Sequence[Path | str],
    *,
    max_sets: int = 3,
    ensure_3di: bool = False,
    allow_synthetic_ca_quantization: bool = False,
) -> list[ClosedLoopCorpus]:
    """Load 1..N holdout corpora (supports comma-separated paths, lists, or auto-discovering *_set{0,1,2}.npz)."""
    explicit_list = False
    if isinstance(path_or_dir, (list, tuple)):
        paths = [Path(p) for p in path_or_dir]
        explicit_list = True
    elif isinstance(path_or_dir, (str, Path)) and "," in str(path_or_dir):
        paths = [Path(tok.strip()) for tok in str(path_or_dir).split(",") if tok.strip()]
        explicit_list = True
    else:
        p = Path(path_or_dir)
        paths = []
        if p.is_dir():
            for cand_prefix in ("set", "holdout_set"):
                found = [p / f"{cand_prefix}{i}.npz" for i in range(max_sets) if (p / f"{cand_prefix}{i}.npz").exists()]
                if found:
                    paths = found
                    break
        else:
            stem = p.stem
            base_stem = re.sub(r"_set\d+$", "", stem)
            candidates = [p.parent / f"{base_stem}_set{i}.npz" for i in range(max_sets)]
            found = [c for c in candidates if c.exists()]
            if not found and re.search(r"_\d+$", base_stem):
                trimmed = re.sub(r"_\d+$", "", base_stem)
                found = [p.parent / f"{trimmed}_set{i}.npz" for i in range(max_sets) if (p.parent / f"{trimmed}_set{i}.npz").exists()]
            if found:
                paths = found
            elif p.exists():
                paths = [p]

    if not paths:
        raise FileNotFoundError(f"Could not locate holdout corpus file(s) for {path_or_dir}")
    chosen_paths = paths if explicit_list else paths[:max_sets]
    corpora = [ClosedLoopCorpus.from_npz(cp) for cp in chosen_paths]
    if ensure_3di:
        corpora = [c.ensure_struct_3di(allow_synthetic_ca_quantization=allow_synthetic_ca_quantization) for c in corpora]
    return corpora


def compute_empirical_unigram_entropy_bits(
    tokens_flat: np.ndarray,
    *,
    vocab_size: int = VOCAB_AA,
) -> float:
    """Compute empirical unigram Shannon entropy H_0 (bits/token) over valid tokens in [0, vocab_size)."""
    arr = np.asarray(tokens_flat, dtype=np.int64).ravel()
    valid = arr[(arr >= 0) & (arr < int(vocab_size))]
    if valid.size == 0:
        return 0.0
    counts = np.bincount(valid, minlength=int(vocab_size)).astype(np.float64)
    probs = counts[counts > 0.0] / float(valid.size)
    return float(-np.sum(probs * np.log2(probs)))


def compute_subordinate_burial_targets(
    ca_coords: np.ndarray,
    coord_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute normalized 10 A C_alpha neighbor burial in [0, 1] (|i - j| >= 3)."""
    ca = np.asarray(ca_coords, dtype=np.float32)
    n_res = int(ca.shape[0])
    if n_res == 0:
        return np.zeros((0,), dtype=np.float32)
    mask = np.ones(n_res, dtype=np.bool_) if coord_mask is None else np.asarray(coord_mask, dtype=np.bool_)
    diff = ca[:, None, :] - ca[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    idx = np.arange(n_res)
    sep_ok = np.abs(idx[:, None] - idx[None, :]) >= 3
    pair_ok = mask[:, None] & mask[None, :] & sep_ok
    cnt = np.sum((d2 <= 100.0) & pair_ok, axis=-1).astype(np.float32)
    out = np.clip(cnt / 24.0, 0.0, 1.0)
    out[~mask] = 0.0
    return out


def compute_subordinate_ca_dist_profile_targets(
    ca_coords: np.ndarray,
    coord_mask: np.ndarray | None = None,
    *,
    k_neighbors: int = 8,
) -> np.ndarray:
    """Compute normalized mean distance to the k closest non-self valid C_alpha atoms in [0, 1]."""
    ca = np.asarray(ca_coords, dtype=np.float32)
    n_res = int(ca.shape[0])
    if n_res == 0:
        return np.zeros((0,), dtype=np.float32)
    mask = np.ones(n_res, dtype=np.bool_) if coord_mask is None else np.asarray(coord_mask, dtype=np.bool_)
    diff = ca[:, None, :] - ca[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    eye = np.eye(n_res, dtype=np.bool_)
    pair_ok = mask[:, None] & mask[None, :] & (~eye)
    dist_masked = np.where(pair_ok, dist, np.inf)
    k_eff = min(int(k_neighbors), max(1, n_res - 1))
    part = np.partition(dist_masked, k_eff - 1, axis=-1)[:, :k_eff]
    finite = np.isfinite(part)
    mean_d = np.where(
        finite.any(axis=-1),
        np.sum(np.where(finite, part, 0.0), axis=-1) / np.maximum(1, np.sum(finite, axis=-1)),
        0.0,
    )
    out = np.clip(mean_d / 15.0, 0.0, 1.0).astype(np.float32)
    out[~mask] = 0.0
    return out


def extract_corpus_subordinate_targets(
    corpus: ClosedLoopCorpus,
    target_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-residue subordinate continuous targets in [0, 1] and validity mask across a corpus."""
    mode = str(target_mode).strip().lower()
    if mode not in ("burial", "ca_dist_profile"):
        raise ValueError(f"Unsupported subordinate target_mode={target_mode!r}")
    if not corpus.has_3d or corpus.ca_coords_flat is None or corpus.coord_mask_flat is None:
        raise ValueError(f"Subordinate target_mode={mode!r} requires 3D ca_coords_flat and coord_mask_flat")
    vals = np.zeros(corpus.total_tokens, dtype=np.float32)
    for i in range(corpus.n_sequences):
        s, e = int(corpus.offsets[i]), int(corpus.offsets[i + 1])
        ca = corpus.ca_coords_flat[s:e]
        cm = corpus.coord_mask_flat[s:e]
        if mode == "burial":
            vals[s:e] = compute_subordinate_burial_targets(ca, cm)
        else:
            vals[s:e] = compute_subordinate_ca_dist_profile_targets(ca, cm)
    return vals, corpus.coord_mask_flat.copy()


def discretize_continuous_target_2eps(
    values: np.ndarray,
    eps: float,
    *,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Quantize continuous target values in [vmin, vmax] into uniform 2*eps-width discrete bins."""
    eps_f = float(eps)
    if eps_f <= 0.0 or not math.isfinite(eps_f):
        raise ValueError(f"eps must be finite and positive, got {eps}")
    span = max(1e-9, float(vmax) - float(vmin))
    n_bins = max(2, int(math.ceil(span / (2.0 * eps_f))))
    arr = np.asarray(values, dtype=np.float64)
    scaled = np.clip((arr - float(vmin)) / span, 0.0, 1.0 - 1e-12)
    bins = np.floor(scaled * float(n_bins)).astype(np.int64)
    return np.clip(bins, 0, n_bins - 1), int(n_bins)


def gaussian_tolerance_nll_bits(mse: float, eps: float, *, dim: int = 1) -> float:
    """Method B Gaussian tolerance-smoothed NLL in bits: (d/2) * log2(1 + MSE / eps^2)."""
    eps_f = float(eps)
    if eps_f <= 0.0 or not math.isfinite(eps_f):
        raise ValueError(f"eps must be finite and positive, got {eps}")
    mse_pos = max(0.0, float(mse))
    return 0.5 * float(dim) * math.log2(1.0 + mse_pos / (eps_f * eps_f))


def gaussian_tolerance_h0_bits(var_0: float, eps: float, *, dim: int = 1) -> float:
    """Method B Gaussian tolerance-smoothed prior entropy in bits: (d/2) * log2(1 + sigma_0^2 / eps^2)."""
    return gaussian_tolerance_nll_bits(max(0.0, float(var_0)), eps, dim=dim)


def _mean_and_se(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), 0.0
    mean = float(np.mean(arr))
    if arr.size < 2:
        return mean, 0.0
    se = float(np.std(arr, ddof=1) / math.sqrt(float(arr.size)))
    return mean, se


@torch.no_grad()
def evaluate_holdout_sets_nll(
    model: nn.Module,
    corpora: ClosedLoopCorpus | Sequence[ClosedLoopCorpus],
    *,
    objective: str,
    eval_mode: str = "native",
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = 16,
    eval_seed: int = 20261213,
    donor_indices_list: Sequence[np.ndarray | None] | None = None,
    active_3d: bool = True,
    eval_temperature_calibration: bool = False,
    cal_max_tokens: int = 2_097_152,
    return_per_sequence: bool = False,
    distributed: bool | None = None,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Evaluate 1..3 disjoint holdout corpora independently and aggregate mean + 3-set SE."""
    corpus_list = [corpora] if isinstance(corpora, ClosedLoopCorpus) else list(corpora)
    if not corpus_list:
        raise ValueError("corpora must be non-empty")

    per_set_raw: list[dict[str, Any]] = []
    for set_idx, corp in enumerate(corpus_list):
        donors = None if donor_indices_list is None else donor_indices_list[set_idx]
        ev = evaluate_corpus_nll(
            model,
            corp,
            objective=objective,
            eval_mode=eval_mode,
            batch_size=batch_size,
            precision=precision,
            n_draws=n_draws,
            eval_seed=int(eval_seed) + 100_003 * set_idx,
            donor_indices_3d=donors,
            active_3d=active_3d,
            eval_temperature_calibration=eval_temperature_calibration,
            cal_max_tokens=cal_max_tokens,
            return_per_sequence=return_per_sequence,
            distributed=distributed,
            temperature=temperature,
        )
        per_set_raw.append(ev)

    losses = [float(r["loss_bits_per_res"]) for r in per_set_raw]
    mean_loss, se_loss = _mean_and_se(losses)
    out: dict[str, Any] = {
        "loss_bits_per_res": mean_loss,
        "loss_bits_per_res_per_set": losses,
        "loss_bits_per_res_se_3set": se_loss,
        "n_holdout_sets": len(corpus_list),
        "n_sequences": int(sum(int(r["n_sequences"]) for r in per_set_raw)),
        "total_residues": int(sum(int(r["total_residues"]) for r in per_set_raw)),
    }
    if return_per_sequence:
        out["per_sequence_bits_per_res_list"] = [r["per_sequence_bits_per_res"] for r in per_set_raw]
        out["per_sequence_bits_per_res"] = per_set_raw[0]["per_sequence_bits_per_res"]

    if eval_temperature_calibration:
        l_cal_list = [float(r["L_cal"]) for r in per_set_raw]
        d_cal_list = [float(r["delta_cal"]) for r in per_set_raw]
        tau_list = [float(r["tau_star"]) for r in per_set_raw]
        l_cal_mean, l_cal_se = _mean_and_se(l_cal_list)
        d_cal_mean, d_cal_se = _mean_and_se(d_cal_list)
        tau_mean, _ = _mean_and_se(tau_list)
        out["L_cal"] = l_cal_mean
        out["L_cal_per_set"] = l_cal_list
        out["L_cal_se_3set"] = l_cal_se
        out["delta_cal"] = d_cal_mean
        out["delta_cal_per_set"] = d_cal_list
        out["delta_cal_se_3set"] = d_cal_se
        out["tau_star"] = tau_mean
        out["tau_star_per_set"] = tau_list
        out["tau_at_bound_per_set"] = [r["tau_at_bound"] for r in per_set_raw]
        out["tau_at_bound"] = any(out["tau_at_bound_per_set"])
        out["log_tau_bounds"] = per_set_raw[0]["log_tau_bounds"]
    return out


def ddp_sync_context(model: nn.Module, is_last_micro_batch: bool):
    if not is_last_micro_batch and isinstance(model, DDP):
        return model.no_sync()
    return nullcontext()


def build_token_budgeted_batches(
    lengths: np.ndarray,
    *,
    target_tokens: int,
    seed: int,
    epoch: int,
) -> list[np.ndarray]:
    """Shuffle indices and pack variable-length sequences into ~target_tokens batches."""
    rng = np.random.Generator(np.random.PCG64([int(seed), int(epoch)]))
    perm = rng.permutation(int(lengths.size))
    batches: list[np.ndarray] = []
    cur: list[int] = []
    cur_toks = 0
    for idx in perm:
        l_i = int(lengths[int(idx)])
        if cur and cur_toks + l_i > int(target_tokens):
            batches.append(np.asarray(cur, dtype=np.int64))
            cur = [int(idx)]
            cur_toks = l_i
        else:
            cur.append(int(idx))
            cur_toks += l_i
    if cur:
        batches.append(np.asarray(cur, dtype=np.int64))
    return batches


def slice_geometric_prefix_corpus(
    corpus: ClosedLoopCorpus,
    prefix_index: int,
    *,
    num_prefixes: int = 10,
    min_tokens: int = 4096,
    shuffle_seed: int = 20261213,
) -> tuple[ClosedLoopCorpus, dict[str, Any]]:
    """Slice deterministic nested geometric prefix k in 1..num_prefixes from corpus.

    Permutes sequence indices once with ``PCG64(shuffle_seed)``, computes geometric target token
    budgets ``u_k = u_min * (D / u_min) ** ((k - 1) / (K - 1))`` with ``u_K = D``, and selects
    strictly increasing nested prefixes ``perm[:m_1] subset ... subset perm[:m_K]`` (all sequences
    at ``k == K``).
    """
    k = int(prefix_index)
    n_pref = int(num_prefixes)
    if n_pref < 1:
        raise ValueError(f"num_prefixes must be >= 1, got {num_prefixes}")
    if not (1 <= k <= n_pref):
        raise ValueError(f"prefix_index must be in 1..{n_pref}, got {prefix_index}")
    n_seq = int(corpus.n_sequences)
    full_d = int(corpus.total_tokens)
    if n_seq <= 0 or full_d <= 0:
        raise ValueError("Cannot slice geometric prefix from empty corpus")

    rng = np.random.Generator(np.random.PCG64(int(shuffle_seed)))
    perm = rng.permutation(n_seq)
    cum_tokens = np.cumsum(corpus.lengths[perm], dtype=np.int64)

    u_min = float(min(max(1, int(min_tokens)), full_d))
    if n_pref == 1:
        targets = [float(full_d)]
    else:
        ratio = float(full_d) / u_min
        targets = [
            u_min * (ratio ** (float(j - 1) / float(n_pref - 1)))
            for j in range(1, n_pref + 1)
        ]
        targets[-1] = float(full_d)

    m_counts: list[int] = []
    for j in range(n_pref):
        if j == n_pref - 1:
            m_j = n_seq
        else:
            t_req = int(math.ceil(targets[j]))
            raw_m = int(np.searchsorted(cum_tokens, t_req, side="left")) + 1
            raw_m = min(n_seq, max(1, raw_m))
            if n_seq >= n_pref:
                min_allowed = (m_counts[-1] + 1) if m_counts else 1
                max_allowed = n_seq - (n_pref - 1 - j)
                m_j = min(max(raw_m, min_allowed), max_allowed)
            else:
                m_j = raw_m
        m_counts.append(int(m_j))

    m_k = m_counts[k - 1]
    sub = corpus.subset(perm[:m_k])
    meta: dict[str, Any] = {
        "prefix_index": k,
        "num_prefixes": n_pref,
        "target_tokens": int(round(targets[k - 1])),
        "actual_tokens": int(sub.total_tokens),
        "n_sequences": int(sub.n_sequences),
        "full_D_tokens": full_d,
        "shuffle_seed": int(shuffle_seed),
    }
    return sub, meta
