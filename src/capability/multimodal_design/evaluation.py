"""Unified data adapters, Eq. (3a-3b) bit/calibration evaluators, chain-rule & OOD mask evaluators,
write-dynamics fitters, and closed-form layerwise Ridge probes for S1.1-1.4 & S2.2.
"""
from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ..distributed_eval import (
    all_reduce_sum_f64,
    broadcast_object_from_rank0,
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
    gather_indexed_objects,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..supply_demand.evaluation import (
    NUM_EVAL_STRATA,
    _deterministic_valid_mask,
)
from ..supply_demand.objectives import prepare_ar_batch
from ..supply_demand.vocab_natural import NaturalProteinTokenizer, SubwordSequenceStore
from .spec import (
    AA20,
    BOS_TOKEN_ID,
    CROSS_MASK_EVAL_RATES,
    LN2,
    LOG2_10,
    LOG2_20,
    LOG2_400,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    SYNTHETIC_SEQ_LEN,
    TRACK_ABSENT_ID,
    canonicalize_objective,
    default_mask_rate_for_objective,
    is_fixed_mask_objective,
)
from .star_matrix import ENV_NUM_SLOTS, ENV_VOCAB_PER_SLOT, MSA_FEATURE_DIM, MultimodalStarTransformer
from .vocab_fusion import (
    CARTESIAN_BOS_ID,
    CARTESIAN_JOINT_MASK_ID,
    CARTESIAN_S_MASK_BASE,
    VocabFusionTransformer,
    map_aa_tokens_to_murphy10,
    marginalize_cartesian400_to_aa20,
    uplift_murphy10_logits_to_aa20,
)

RIDGE_LAMBDAS: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4)


def _eval_autocast(device: torch.device, precision: str) -> Any:
    if precision == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    ok = np.isfinite(xa) & np.isfinite(ya)
    if int(ok.sum()) < 3:
        return 0.0
    if float(np.std(xa[ok])) <= 1e-12 or float(np.std(ya[ok])) <= 1e-12:
        return 0.0
    val = float(spearmanr(xa[ok], ya[ok]).statistic)
    return val if math.isfinite(val) else 0.0


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    ok = np.isfinite(yt) & np.isfinite(yp)
    if int(ok.sum()) < 2:
        return 0.0
    yt, yp = yt[ok], yp[ok]
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    val = 1.0 - float(np.sum((yt - yp) ** 2)) / ss_tot
    return val if math.isfinite(val) else 0.0


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    ok = np.isfinite(ys)
    yt, ys = yt[ok], ys[ok]
    if yt.size < 4 or len(np.unique(yt)) < 2:
        return 0.5
    return float(roc_auc_score(yt, ys))


# --------------------------------------------------------------------------- #
# 1. Unified Multi-Track Split Store (Fixed-L Synthetic/Random & Variable-L Real)
# --------------------------------------------------------------------------- #


@dataclass
class MultiTrackSplitData:
    """In-memory / mmap-friendly multi-track split supporting both fixed-L and variable-L records."""

    aa_tokens: np.ndarray                        # uint8 (N, L) or flat
    lengths: np.ndarray                          # int32 (N,)
    z1_tokens: np.ndarray | None = None          # uint8 (N, L)
    z2_tokens: np.ndarray | None = None          # uint8 (N, L)
    x_cont: np.ndarray | None = None             # float16/float32 (N, L, C)
    coords_ncaco: np.ndarray | None = None       # float32 (N, L, 4, 3)
    coord_mask: np.ndarray | None = None         # bool (N, L)
    msa_feats: np.ndarray | None = None          # float16/float32 (N, L, 22)
    msa_consensus: np.ndarray | None = None      # uint8 (N, L)
    msa_present: np.ndarray | None = None        # bool (N,)
    env_tags: np.ndarray | None = None           # uint8 (N, 4)
    env_present: np.ndarray | None = None        # bool (N,)
    family_ids: np.ndarray | None = None         # int32 (N,)
    burial_targets: np.ndarray | None = None     # float32 (N, L)
    contact_maps: np.ndarray | None = None       # uint8 (N, L, L) or sparse
    multihop_targets: dict[str, np.ndarray] | None = None  # {"hop1": ..., "hop2": ..., "hop3": ...}

    @property
    def n_sequences(self) -> int:
        return int(self.lengths.shape[0])

    @property
    def total_tokens(self) -> int:
        return int(self.lengths.sum())

    def decode_sequences(self, max_count: int | None = None) -> list[str]:
        n = self.n_sequences if max_count is None else min(self.n_sequences, int(max_count))
        out: list[str] = []
        for i in range(n):
            L = int(self.lengths[i])
            row = self.aa_tokens[i, :L]
            out.append("".join(AA20[int(t)] for t in row))
        return out

    def collate_indices(
        self,
        indices: np.ndarray,
        *,
        device: torch.device,
        pad_to_multiple: int = 8,
    ) -> dict[str, torch.Tensor]:
        idx = np.asarray(indices, dtype=np.int64)
        lens = self.lengths[idx].astype(np.int64)
        max_l = int(lens.max()) if lens.size > 0 else 1
        if pad_to_multiple > 1 and max_l % pad_to_multiple != 0:
            max_l = ((max_l + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
        max_l = min(max_l, int(self.aa_tokens.shape[1]))
        bsz = int(idx.size)

        aa = np.full((bsz, max_l), PAD_TOKEN_ID, dtype=np.int64)
        raw_aa = self.aa_tokens[idx, :max_l]
        for r in range(bsz):
            L = int(lens[r])
            aa[r, :L] = raw_aa[r, :L]

        out: dict[str, torch.Tensor] = {
            "aa_tokens": torch.from_numpy(aa).to(device=device, dtype=torch.long),
            "lengths": torch.from_numpy(lens).to(device=device, dtype=torch.long),
        }
        if self.z1_tokens is not None:
            z1 = np.full((bsz, max_l), TRACK_ABSENT_ID, dtype=np.int64)
            raw_z1 = self.z1_tokens[idx, :max_l]
            for r in range(bsz):
                L = int(lens[r])
                z1[r, :L] = raw_z1[r, :L]
            out["z1_tokens"] = torch.from_numpy(z1).to(device=device, dtype=torch.long)

        if self.z2_tokens is not None:
            z2 = np.full((bsz, max_l), TRACK_ABSENT_ID, dtype=np.int64)
            raw_z2 = self.z2_tokens[idx, :max_l]
            for r in range(bsz):
                L = int(lens[r])
                z2[r, :L] = raw_z2[r, :L]
            out["z2_tokens"] = torch.from_numpy(z2).to(device=device, dtype=torch.long)

        if self.x_cont is not None:
            xc = np.zeros((bsz, max_l, self.x_cont.shape[-1]), dtype=np.float32)
            raw_xc = self.x_cont[idx, :max_l]
            for r in range(bsz):
                L = int(lens[r])
                xc[r, :L] = raw_xc[r, :L]
            out["x_cont"] = torch.from_numpy(xc).to(device=device, dtype=torch.float32)

        if self.coords_ncaco is not None:
            nc = np.zeros((bsz, max_l, 4, 3), dtype=np.float32)
            raw_nc = self.coords_ncaco[idx, :max_l]
            for r in range(bsz):
                L = int(lens[r])
                nc[r, :L] = raw_nc[r, :L]
            out["coords_ncaco"] = torch.from_numpy(nc).to(device=device, dtype=torch.float32)

        if self.coord_mask is not None:
            cm = np.zeros((bsz, max_l), dtype=np.bool_)
            raw_cm = self.coord_mask[idx, :max_l]
            for r in range(bsz):
                L = int(lens[r])
                cm[r, :L] = raw_cm[r, :L]
            out["coord_mask"] = torch.from_numpy(cm).to(device=device, dtype=torch.bool)

        if self.msa_feats is not None:
            mf = np.zeros((bsz, max_l, MSA_FEATURE_DIM), dtype=np.float32)
            raw_mf = self.msa_feats[idx, :max_l]
            for r in range(bsz):
                L = int(lens[r])
                mf[r, :L] = raw_mf[r, :L]
            out["msa_feats"] = torch.from_numpy(mf).to(device=device, dtype=torch.float32)

        if self.msa_consensus is not None:
            mc = np.full((bsz, max_l), TRACK_ABSENT_ID, dtype=np.int64)
            raw_mc = self.msa_consensus[idx, :max_l]
            for r in range(bsz):
                L = int(lens[r])
                mc[r, :L] = raw_mc[r, :L]
            out["msa_consensus"] = torch.from_numpy(mc).to(device=device, dtype=torch.long)

        if self.msa_present is not None:
            out["msa_present"] = torch.from_numpy(self.msa_present[idx].astype(np.bool_)).to(device=device)

        if self.env_tags is not None:
            out["env_tags"] = torch.from_numpy(self.env_tags[idx].astype(np.int64)).to(device=device)

        if self.env_present is not None:
            out["env_present"] = torch.from_numpy(self.env_present[idx].astype(np.bool_)).to(device=device)

        return out


@dataclass
class DualPoolBenchmarkBundle:
    """Unified container holding train + 3-tier holdout splits + optional analytical ground truth."""

    pool_kind: str
    train: MultiTrackSplitData
    eval_train: MultiTrackSplitData
    eval_unseen_homolog: MultiTrackSplitData
    eval_unseen_fold: MultiTrackSplitData
    ddg_seen: dict[str, np.ndarray] | None = None
    ddg_unseen: dict[str, np.ndarray] | None = None
    metadata: dict[str, Any] | None = None
    eval_suite: Any = None


# --------------------------------------------------------------------------- #
# 2. Deterministic Pure-Random Multi-Track & Synthetic Pool Loaders
# --------------------------------------------------------------------------- #


def build_pure_random_multitrack_bundle(
    *,
    pool_kind: str = "pure_random_multitrack",
    nominal_params: int = 8_000_000,
    capacity_multiplier: float = 1.0,
    seq_len: int = SYNTHETIC_SEQ_LEN,
    coupling_bits: float = 0.90,
    n_eval_seqs: int = 512,
    seed: int = 20261129,
) -> DualPoolBenchmarkBundle:
    """Construct deterministic pure-random single-track or multi-track benchmark bundle (L=256, V=20).

    - ``pure_random_single``: uniform independent S in [0..19].
    - ``pure_random_dual_indep``: independent S and Z_1 (I(S; Z_1) = 0).
    - ``pure_random_dual_coupled`` / ``pure_random_multitrack``: exact marginal uniform S in [0..19]
      paired with coupled Z_1, Z_2, and continuous 3D/feature track X_cont with tunable mutual
      information I(S; Z_1) ~= coupling_bits and I(S; X_cont) > I(S; Z_1)!
    """
    rng = np.random.default_rng(int(seed))
    bits_per_seq = float(seq_len) * LOG2_20
    target_bits = max(bits_per_seq * 16.0, float(nominal_params) * 3.5 * float(capacity_multiplier))
    n_train = max(32, int(round(target_bits / bits_per_seq)))

    # Calibrate mixture copy probability alpha so I(S; Z_1) matches coupling_bits on V=20
    # When Z_1 = S with prob alpha and Uniform(20) with prob (1-alpha), p_match = alpha + (1-alpha)/20.
    alpha_z1 = 0.0 if pool_kind == "pure_random_dual_indep" else min(0.85, max(0.0, math.sqrt(float(coupling_bits) / LOG2_20) * 0.52))
    alpha_z2 = 0.0 if pool_kind == "pure_random_dual_indep" else min(0.85, alpha_z1 * 0.75)

    # Fixed 20-class 3D prototypes on a smooth helix-like curve for X_cont continuous coupling
    proto_angles = np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False, dtype=np.float32)
    proto_vec = np.stack(
        [np.cos(proto_angles), np.sin(proto_angles), np.cos(2.0 * proto_angles)], axis=-1
    )  # (20, 3)

    def _sample_split(n_seq: int, split_seed: int) -> MultiTrackSplitData:
        srng = np.random.default_rng(int(split_seed))
        aa = srng.integers(0, 20, size=(n_seq, seq_len), dtype=np.uint8)
        lens = np.full((n_seq,), seq_len, dtype=np.int32)
        if pool_kind == "pure_random_single":
            return MultiTrackSplitData(aa_tokens=aa, lengths=lens)

        u1 = srng.random((n_seq, seq_len))
        rand_z1 = srng.integers(0, 20, size=(n_seq, seq_len), dtype=np.uint8)
        z1 = np.where(u1 < alpha_z1, aa, rand_z1).astype(np.uint8)

        u2 = srng.random((n_seq, seq_len))
        rand_z2 = srng.integers(0, 20, size=(n_seq, seq_len), dtype=np.uint8)
        coupled_z2 = ((aa.astype(np.int32) + z1.astype(np.int32)) % 20).astype(np.uint8)
        z2 = np.where(u2 < alpha_z2, coupled_z2, rand_z2).astype(np.uint8)

        # Smooth random walk 3D trace + continuous local packing scalars carrying unquantized signal
        idx_t = np.arange(seq_len, dtype=np.float32)
        base_helix = np.stack(
            [
                6.0 * np.cos(idx_t * 0.6),
                6.0 * np.sin(idx_t * 0.6),
                1.5 * idx_t,
            ],
            axis=-1,
        )[None, :, :]
        jitter = srng.normal(0.0, 0.45, size=(n_seq, seq_len, 3)).astype(np.float32)
        coords = base_helix + jitter + (0.65 * proto_vec[aa] if alpha_z1 > 0 else 0.0)
        scalars = (
            (proto_vec[aa] * 0.9 + srng.normal(0.0, 0.55, size=(n_seq, seq_len, 3)).astype(np.float32))
            if alpha_z1 > 0
            else srng.normal(0.0, 1.0, size=(n_seq, seq_len, 3)).astype(np.float32)
        )
        x_cont = np.concatenate([coords, scalars], axis=-1).astype(np.float16)
        return MultiTrackSplitData(
            aa_tokens=aa,
            lengths=lens,
            z1_tokens=z1,
            z2_tokens=z2,
            x_cont=x_cont,
        )

    train_split = _sample_split(n_train, int(seed) + 11)
    sub_n = min(int(n_eval_seqs), n_train)
    sub_idx = rng.choice(n_train, size=sub_n, replace=False)
    eval_tr = MultiTrackSplitData(
        aa_tokens=train_split.aa_tokens[sub_idx],
        lengths=train_split.lengths[sub_idx],
        z1_tokens=None if train_split.z1_tokens is None else train_split.z1_tokens[sub_idx],
        z2_tokens=None if train_split.z2_tokens is None else train_split.z2_tokens[sub_idx],
        x_cont=None if train_split.x_cont is None else train_split.x_cont[sub_idx],
    )
    eval_hom = _sample_split(int(n_eval_seqs), int(seed) + 29)
    eval_unf = _sample_split(int(n_eval_seqs), int(seed) + 47)

    return DualPoolBenchmarkBundle(
        pool_kind=pool_kind,
        train=train_split,
        eval_train=eval_tr,
        eval_unseen_homolog=eval_hom,
        eval_unseen_fold=eval_unf,
        metadata={
            "n_train_sequences": int(n_train),
            "n_train_tokens": int(n_train * seq_len),
            "capacity_multiplier": float(capacity_multiplier),
            "alpha_z1": float(alpha_z1),
        },
    )


def _extract_array_flexible(mapping: Mapping[str, Any], candidates: Sequence[str]) -> np.ndarray | None:
    for key in candidates:
        if key in mapping and mapping[key] is not None:
            return np.asarray(mapping[key])
    return None


def _slice_view_to_split(view: Any) -> MultiTrackSplitData:
    """Convert a SyntheticSliceView from src.capability.synthetic_pool into MultiTrackSplitData."""
    aa = np.asarray(view.sequences, dtype=np.uint8)
    n, seq_len = aa.shape
    return MultiTrackSplitData(
        aa_tokens=aa,
        lengths=np.full((n,), seq_len, dtype=np.int32),
        z1_tokens=None if getattr(view, "z1", None) is None else np.asarray(view.z1, dtype=np.uint8),
        z2_tokens=None if getattr(view, "z2", None) is None else np.asarray(view.z2, dtype=np.uint8),
        x_cont=None if getattr(view, "x_cont", None) is None else np.asarray(view.x_cont),
        family_ids=None if getattr(view, "family_ids", None) is None else np.asarray(view.family_ids, dtype=np.int32),
        burial_targets=None if getattr(view, "burial_targets", None) is None else np.asarray(view.burial_targets, dtype=np.float32),
        contact_maps=None if getattr(view, "long_range_contacts", None) is None else np.asarray(view.long_range_contacts),
    )


def _ddg_panel_to_dict(panel: Any) -> dict[str, np.ndarray] | None:
    if panel is None:
        return None
    if isinstance(panel, Mapping):
        wt = _extract_array_flexible(panel, ("wt_sequences", "wt_tokens", "wt_seqs"))
        pos = _extract_array_flexible(panel, ("mut_positions", "mut_pos", "positions"))
        alt = _extract_array_flexible(panel, ("mut_aa", "alt_aa"))
        val = _extract_array_flexible(panel, ("ddg_true", "ddg"))
    else:
        wt = getattr(panel, "wt_sequences", getattr(panel, "wt_tokens", None))
        pos = getattr(panel, "mut_positions", getattr(panel, "mut_pos", None))
        alt = getattr(panel, "mut_aa", None)
        val = getattr(panel, "ddg_true", None)
    if wt is None or pos is None or alt is None or val is None:
        return None
    return {
        "wt_tokens": np.asarray(wt, dtype=np.uint8),
        "mut_pos": np.asarray(pos, dtype=np.int32),
        "mut_aa": np.asarray(alt, dtype=np.uint8),
        "ddg_true": np.asarray(val, dtype=np.float32),
    }


def load_synthetic_gt_pool_bundle(
    pool_dir: Path | str | None = None,
    *,
    d_tokens: int = 25_000_000,
    m_families: int = 4096,
) -> DualPoolBenchmarkBundle:
    """Load a slice ``(D_tokens, M_families)`` from ``synthetic_gt_100m`` via SyntheticPoolStore or direct mmap."""
    # 1. Canonical SyntheticPoolStore & SyntheticEvalSuite reader API (#418)
    try:
        from src.capability.synthetic_pool import (  # type: ignore[import-not-found]
            SyntheticEvalSuite,
            SyntheticPoolStore,
        )

        root_arg = Path(pool_dir).resolve() if (pool_dir is not None and Path(pool_dir).exists()) else None
        store = SyntheticPoolStore(root_arg) if root_arg is not None else SyntheticPoolStore()
        train_view = store.get_slice(
            D_tokens=int(d_tokens),
            M_families=int(m_families),
            tracks=("s", "z1", "z2", "x_cont"),
        )
        holdouts = store.get_all_holdouts(M_families=int(m_families), max_sequences=2048)
        suite = SyntheticEvalSuite(root_arg) if root_arg is not None else SyntheticEvalSuite()
        ddg_s = _ddg_panel_to_dict(suite.get_ddg_panel("seen_family"))
        ddg_u = _ddg_panel_to_dict(suite.get_ddg_panel("unseen_family"))

        unf_split = _slice_view_to_split(holdouts["unseen_family"])
        return DualPoolBenchmarkBundle(
            pool_kind="synthetic_gt_100m",
            train=_slice_view_to_split(train_view),
            eval_train=_slice_view_to_split(holdouts["train_eval"]),
            eval_unseen_homolog=_slice_view_to_split(holdouts["unseen_seq_seen_family"]),
            eval_unseen_fold=unf_split,
            ddg_seen=ddg_s,
            ddg_unseen=ddg_u,
            metadata={
                "d_tokens": int(d_tokens),
                "m_families": int(m_families),
                "pool_dir": str(root_arg or "auto_resolved"),
            },
            eval_suite=suite,
        )
    except ImportError:
        pass

    if pool_dir is None:
        raise FileNotFoundError("pool_dir is required when src.capability.synthetic_pool is not installed")
    root = Path(pool_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Synthetic ground-truth pool directory not found: {root}")
    return _load_synthetic_pool_direct(root, d_tokens=int(d_tokens), m_families=int(m_families))


def _dict_to_multitrack_split(raw: Mapping[str, Any], *, max_family_id: int | None = None) -> MultiTrackSplitData:
    aa = _extract_array_flexible(raw, ("S", "aa_tokens", "seq_tokens", "sequences", "tokens"))
    if aa is None:
        raise KeyError(f"Could not find sequence array in split keys {list(raw.keys())}")
    aa = np.asarray(aa, dtype=np.uint8)
    n, seq_len = aa.shape
    fams = _extract_array_flexible(raw, ("family_id", "family_ids", "families"))
    keep = np.ones((n,), dtype=np.bool_)
    if max_family_id is not None and fams is not None:
        f_arr = np.asarray(fams, dtype=np.int64)
        if np.any(f_arr < int(max_family_id)):
            keep = f_arr < int(max_family_id)

    aa = aa[keep]
    n_kept = int(aa.shape[0])
    lens_raw = _extract_array_flexible(raw, ("lengths",))
    lens = (
        np.asarray(lens_raw, dtype=np.int32)[keep]
        if lens_raw is not None
        else np.full((n_kept,), seq_len, dtype=np.int32)
    )

    def _opt(keys: Sequence[str], dtype: Any = None) -> np.ndarray | None:
        arr = _extract_array_flexible(raw, keys)
        if arr is None:
            return None
        sliced = arr[keep]
        return sliced.astype(dtype) if dtype is not None else sliced

    mh: dict[str, np.ndarray] | None = None
    mh_arr = _extract_array_flexible(raw, ("multihop_targets", "multihop_labels"))
    if mh_arr is not None:
        mh_s = mh_arr[keep]
        if mh_s.ndim == 3 and mh_s.shape[-1] >= 3:
            mh = {"hop1": mh_s[:, :, 0], "hop2": mh_s[:, :, 1], "hop3": mh_s[:, :, 2]}
    else:
        h1 = _opt(("hop1_targets", "u1_targets", "hop_1"))
        h2 = _opt(("hop2_targets", "u2_targets", "hop_2"))
        h3 = _opt(("hop3_targets", "u3_targets", "hop_3"))
        if h1 is not None and h2 is not None and h3 is not None:
            mh = {"hop1": h1, "hop2": h2, "hop3": h3}

    return MultiTrackSplitData(
        aa_tokens=aa,
        lengths=lens,
        z1_tokens=_opt(("Z_1", "z1", "z1_tokens"), np.uint8),
        z2_tokens=_opt(("Z_2", "z2", "z2_tokens"), np.uint8),
        x_cont=_opt(("X_cont", "x_cont")),
        family_ids=_opt(("family_id", "family_ids", "families"), np.int32),
        burial_targets=_opt(("burial_targets", "burial"), np.float32),
        contact_maps=_opt(("long_range_contacts", "contact_maps", "contacts")),
        multihop_targets=mh,
    )


def _convert_synthetic_pool_slice_object(
    sl: Any,
    root: Path,
    *,
    d_tokens: int,
    m_families: int,
) -> DualPoolBenchmarkBundle:
    if isinstance(sl, Mapping):
        tr_raw = sl.get("train", sl)
        etr_raw = sl.get("train_eval", sl.get("eval_train", tr_raw))
        ehom_raw = sl.get("unseen_seq_seen_family", sl.get("unseen_homolog"))
        eunf_raw = sl.get("unseen_family", sl.get("unseen_fold"))
        if ehom_raw is not None and eunf_raw is not None:
            ddg_s, ddg_u = _load_synthetic_ddg_benchmarks(root)
            return DualPoolBenchmarkBundle(
                pool_kind="synthetic_gt_100m",
                train=_dict_to_multitrack_split(tr_raw),
                eval_train=_dict_to_multitrack_split(etr_raw),
                eval_unseen_homolog=_dict_to_multitrack_split(ehom_raw),
                eval_unseen_fold=_dict_to_multitrack_split(eunf_raw),
                ddg_seen=ddg_s,
                ddg_unseen=ddg_u,
                metadata={"d_tokens": int(d_tokens), "m_families": int(m_families), "pool_dir": str(root)},
            )
    return _load_synthetic_pool_direct(root, d_tokens=d_tokens, m_families=m_families)


def _load_npz_or_dir(root: Path, stem_candidates: Sequence[str]) -> dict[str, Any]:
    for stem in stem_candidates:
        npz_p = root / f"{stem}.npz"
        if npz_p.is_file():
            with np.load(npz_p, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        sub_d = root / stem
        if sub_d.is_dir():
            out: dict[str, Any] = {}
            for npy_p in sub_d.glob("*.npy"):
                out[npy_p.stem] = np.load(npy_p, mmap_mode="r")
            if out:
                return out
    raise FileNotFoundError(f"None of {stem_candidates} found under {root}")


def _load_synthetic_ddg_benchmarks(root: Path) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
    eb_path = root / "eval_bundle.npz"
    if not eb_path.is_file():
        return None, None
    with np.load(eb_path, allow_pickle=False) as z:
        files = set(z.files)

        def _extract_ddg(prefix: str) -> dict[str, np.ndarray] | None:
            wt_k = next((k for k in (f"{prefix}_wt_seqs", f"{prefix}_wt", f"{prefix}_S_wt") if k in files), None)
            pos_k = next((k for k in (f"{prefix}_mut_pos", f"{prefix}_positions", f"{prefix}_pos") if k in files), None)
            aa_k = next((k for k in (f"{prefix}_mut_aa", f"{prefix}_alt_aa", f"{prefix}_alt") if k in files), None)
            val_k = next((k for k in (f"{prefix}_ddg", f"{prefix}_values", f"{prefix}_delta_e") if k in files), None)
            if wt_k and pos_k and aa_k and val_k:
                return {
                    "wt_tokens": np.asarray(z[wt_k], dtype=np.uint8),
                    "mut_pos": np.asarray(z[pos_k], dtype=np.int32),
                    "mut_aa": np.asarray(z[aa_k], dtype=np.uint8),
                    "ddg_true": np.asarray(z[val_k], dtype=np.float32),
                }
            return None

        return _extract_ddg("ddg_seen_family"), _extract_ddg("ddg_unseen_family")


def _load_synthetic_pool_direct(
    root: Path,
    *,
    d_tokens: int,
    m_families: int,
) -> DualPoolBenchmarkBundle:
    # Load train arrays (mmap if .npy files exist at top-level or in train/)
    top_npy = {p.stem: np.load(p, mmap_mode="r") for p in root.glob("train_*.npy")}
    if top_npy:
        tr_dict = {k.removeprefix("train_"): v for k, v in top_npy.items()}
    else:
        tr_dict = _load_npz_or_dir(root, ("train", "train_pool", "splits/train"))

    full_train = _dict_to_multitrack_split(tr_dict, max_family_id=int(m_families))
    seq_len = int(full_train.aa_tokens.shape[1])
    target_seqs = max(1, min(full_train.n_sequences, int(round(float(d_tokens) / float(seq_len)))))

    # Balanced round-robin prefix slice across the M families
    if full_train.family_ids is not None:
        order_by_fam: dict[int, list[int]] = {}
        for idx, fid in enumerate(full_train.family_ids.tolist()):
            order_by_fam.setdefault(int(fid), []).append(idx)
        sel_idx: list[int] = []
        round_i = 0
        fams_sorted = sorted(order_by_fam.keys())
        while len(sel_idx) < target_seqs and fams_sorted:
            added = False
            for fid in fams_sorted:
                bucket = order_by_fam[fid]
                if round_i < len(bucket):
                    sel_idx.append(bucket[round_i])
                    added = True
                    if len(sel_idx) >= target_seqs:
                        break
            if not added:
                break
            round_i += 1
        idx_arr = np.asarray(sel_idx, dtype=np.int64)
    else:
        idx_arr = np.arange(target_seqs, dtype=np.int64)

    train_sliced = MultiTrackSplitData(
        aa_tokens=np.asarray(full_train.aa_tokens[idx_arr], dtype=np.uint8),
        lengths=np.asarray(full_train.lengths[idx_arr], dtype=np.int32),
        z1_tokens=None if full_train.z1_tokens is None else np.asarray(full_train.z1_tokens[idx_arr], dtype=np.uint8),
        z2_tokens=None if full_train.z2_tokens is None else np.asarray(full_train.z2_tokens[idx_arr], dtype=np.uint8),
        x_cont=None if full_train.x_cont is None else np.asarray(full_train.x_cont[idx_arr]),
        family_ids=None if full_train.family_ids is None else np.asarray(full_train.family_ids[idx_arr], dtype=np.int32),
    )

    # Load holdouts & enrich with eval_bundle.npz probe targets if stored separately
    eb_dict: dict[str, Any] = {}
    if (root / "eval_bundle.npz").is_file():
        with np.load(root / "eval_bundle.npz", allow_pickle=False) as z:
            eb_dict = {k: z[k] for k in z.files}

    try:
        etr_raw = _load_npz_or_dir(root, ("train_eval", "eval_train", "splits/train_eval"))
        eval_tr = _dict_to_multitrack_split(etr_raw, max_family_id=int(m_families))
    except FileNotFoundError:
        sub_n = min(1024, train_sliced.n_sequences)
        eval_tr = MultiTrackSplitData(
            aa_tokens=train_sliced.aa_tokens[:sub_n],
            lengths=train_sliced.lengths[:sub_n],
            z1_tokens=None if train_sliced.z1_tokens is None else train_sliced.z1_tokens[:sub_n],
            z2_tokens=None if train_sliced.z2_tokens is None else train_sliced.z2_tokens[:sub_n],
            x_cont=None if train_sliced.x_cont is None else train_sliced.x_cont[:sub_n],
        )

    ehom_raw = _load_npz_or_dir(
        root, ("unseen_seq_seen_family", "unseen_homolog", "splits/unseen_seq_seen_family", "splits/unseen_homolog")
    )
    eunf_raw = dict(
        _load_npz_or_dir(root, ("unseen_family", "unseen_fold", "splits/unseen_family", "splits/unseen_fold"))
    )
    # Attach probe targets from eval_bundle.npz onto unseen_family if present
    for k_src, k_dst in (
        ("unseen_family_burial", "burial_targets"),
        ("burial_targets", "burial_targets"),
        ("unseen_family_contacts", "long_range_contacts"),
        ("long_range_contacts", "long_range_contacts"),
        ("unseen_family_multihop", "multihop_targets"),
        ("multihop_targets", "multihop_targets"),
    ):
        if k_src in eb_dict and k_dst not in eunf_raw:
            if eb_dict[k_src].shape[0] == eunf_raw[next(iter(eunf_raw))].shape[0]:
                eunf_raw[k_dst] = eb_dict[k_src]

    eval_hom = _dict_to_multitrack_split(ehom_raw, max_family_id=int(m_families))
    eval_unf = _dict_to_multitrack_split(eunf_raw)
    ddg_s, ddg_u = _load_synthetic_ddg_benchmarks(root)

    return DualPoolBenchmarkBundle(
        pool_kind="synthetic_gt_100m",
        train=train_sliced,
        eval_train=eval_tr,
        eval_unseen_homolog=eval_hom,
        eval_unseen_fold=eval_unf,
        ddg_seen=ddg_s,
        ddg_unseen=ddg_u,
        metadata={
            "pool_dir": str(root),
            "d_tokens": int(d_tokens),
            "m_families": int(m_families),
            "realized_train_sequences": train_sliced.n_sequences,
            "realized_train_tokens": train_sliced.total_tokens,
        },
    )


def build_mini_synthetic_gt_bundle_in_memory(
    *,
    n_train: int = 256,
    n_eval: int = 64,
    seq_len: int = 64,
    m_families: int = 16,
    seed: int = 20261129,
) -> DualPoolBenchmarkBundle:
    """Fast analytical mini synthetic ground-truth bundle for unit tests & GPU smoke validation."""
    rng = np.random.default_rng(int(seed))
    total_fams = m_families + 8
    # Per-family compact 3D scaffolds & site fields
    t_grid = np.linspace(0.0, 4.0 * math.pi, seq_len, dtype=np.float32)
    scaffolds = np.zeros((total_fams, seq_len, 3), dtype=np.float32)
    burials = np.zeros((total_fams, seq_len), dtype=np.float32)
    contacts = np.zeros((total_fams, seq_len, seq_len), dtype=np.uint8)
    site_logits = rng.normal(0.0, 0.9, size=(total_fams, seq_len, 20)).astype(np.float32)

    ii, jj = np.indices((seq_len, seq_len))
    sep24 = np.abs(ii - jj) >= min(24, max(6, seq_len // 3))

    for f in range(total_fams):
        freq = 1.0 + 0.25 * (f % 5)
        phase = 0.4 * f
        xyz = np.stack(
            [
                7.0 * np.cos(freq * t_grid + phase),
                7.0 * np.sin(freq * t_grid + phase),
                4.5 * np.cos(0.5 * t_grid - phase),
            ],
            axis=-1,
        )
        scaffolds[f] = xyz
        dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        c_map = ((dmat < 8.5) & sep24).astype(np.uint8)
        contacts[f] = c_map
        center = xyz.mean(axis=0, keepdims=True)
        rad = np.linalg.norm(xyz - center, axis=-1)
        burials[f] = 1.0 - (rad - rad.min()) / max(1e-5, float(rad.max() - rad.min()))

    # Universal local 3-mer grammar + 3-hop chord bias
    univ_bias = rng.normal(0.0, 0.5, size=(20, 20)).astype(np.float32)
    proto_3d = rng.normal(0.0, 1.0, size=(20, 3)).astype(np.float32)

    def _gen(fams_list: np.ndarray, split_seed: int) -> MultiTrackSplitData:
        srng = np.random.default_rng(int(split_seed))
        n = int(fams_list.size)
        aa = np.zeros((n, seq_len), dtype=np.uint8)
        hop1 = np.zeros((n, seq_len), dtype=np.int64)
        hop2 = np.zeros((n, seq_len), dtype=np.int64)
        hop3 = np.zeros((n, seq_len), dtype=np.int64)
        for i in range(n):
            fid = int(fams_list[i])
            prev = int(srng.integers(0, 20))
            aa[i, 0] = prev
            for pos in range(1, seq_len):
                lg = site_logits[fid, pos] + univ_bias[prev]
                probs = np.exp(lg - lg.max())
                probs /= probs.sum()
                cur = int(srng.choice(20, p=probs))
                aa[i, pos] = cur
                prev = cur
            # Construct exact 1-hop, 2-hop, 3-hop parity labels over stride s_hop
            s_hop = max(4, seq_len // 6)
            for pos in range(seq_len):
                p0 = (pos - 3 * s_hop) % seq_len
                p1 = (pos - 2 * s_hop) % seq_len
                p2 = (pos - s_hop) % seq_len
                u1 = (int(aa[i, p0]) + int(aa[i, p1])) % 4
                u2 = (u1 * 3 + int(aa[i, p2])) % 4
                u3 = (u2 + int(aa[i, pos])) % 4
                hop1[i, pos] = u1
                hop2[i, pos] = u2
                hop3[i, pos] = u3

        xyz = scaffolds[fams_list] + srng.normal(0.0, 0.35, size=(n, seq_len, 3)).astype(np.float32)
        packing = proto_3d[aa] + srng.normal(0.0, 0.45, size=(n, seq_len, 3)).astype(np.float32)
        x_cont = np.concatenate([xyz, packing], axis=-1).astype(np.float32)
        # Quantized Z_1 loses continuous packing resolution relative to X_cont
        z1_noisy = np.where(srng.random((n, seq_len)) < 0.58, aa, srng.integers(0, 20, size=(n, seq_len))).astype(np.uint8)
        z2_noisy = np.where(srng.random((n, seq_len)) < 0.48, (aa + 3) % 20, srng.integers(0, 20, size=(n, seq_len))).astype(np.uint8)

        return MultiTrackSplitData(
            aa_tokens=aa,
            lengths=np.full((n,), seq_len, dtype=np.int32),
            z1_tokens=z1_noisy,
            z2_tokens=z2_noisy,
            x_cont=x_cont,
            family_ids=fams_list.astype(np.int32),
            burial_targets=burials[fams_list],
            contact_maps=contacts[fams_list],
            multihop_targets={"hop1": hop1, "hop2": hop2, "hop3": hop3},
        )

    tr_fams = np.arange(n_train, dtype=np.int32) % m_families
    hom_fams = np.arange(n_eval, dtype=np.int32) % m_families
    unf_fams = m_families + (np.arange(n_eval, dtype=np.int32) % 8)

    tr_split = _gen(tr_fams, seed + 1)
    hom_split = _gen(hom_fams, seed + 2)
    unf_split = _gen(unf_fams, seed + 3)

    # Analytical ddG benchmark on 8 WT sequences x 16 single mutations
    def _make_ddg(split_obj: MultiTrackSplitData, dseed: int) -> dict[str, np.ndarray]:
        drng = np.random.default_rng(dseed)
        n_wt = min(8, split_obj.n_sequences)
        n_mut = 16
        wt_tok = split_obj.aa_tokens[:n_wt]
        fids = split_obj.family_ids[:n_wt]
        assert fids is not None
        m_pos = drng.integers(1, seq_len, size=(n_wt, n_mut), dtype=np.int32)
        m_aa = drng.integers(0, 20, size=(n_wt, n_mut), dtype=np.uint8)
        ddg_val = np.zeros((n_wt, n_mut), dtype=np.float32)
        for w in range(n_wt):
            fid = int(fids[w])
            for m_i in range(n_mut):
                p = int(m_pos[w, m_i])
                alt = int(m_aa[w, m_i])
                orig = int(wt_tok[w, p])
                prev_aa = int(wt_tok[w, p - 1])
                e_wt = -(site_logits[fid, p, orig] + univ_bias[prev_aa, orig])
                e_mut = -(site_logits[fid, p, alt] + univ_bias[prev_aa, alt])
                ddg_val[w, m_i] = float(e_mut - e_wt)
        return {"wt_tokens": wt_tok, "mut_pos": m_pos, "mut_aa": m_aa, "ddg_true": ddg_val}

    return DualPoolBenchmarkBundle(
        pool_kind="synthetic_gt_100m",
        train=tr_split,
        eval_train=MultiTrackSplitData(
            aa_tokens=tr_split.aa_tokens[: min(n_eval, n_train)],
            lengths=tr_split.lengths[: min(n_eval, n_train)],
            z1_tokens=tr_split.z1_tokens[: min(n_eval, n_train)] if tr_split.z1_tokens is not None else None,
            z2_tokens=tr_split.z2_tokens[: min(n_eval, n_train)] if tr_split.z2_tokens is not None else None,
            x_cont=tr_split.x_cont[: min(n_eval, n_train)] if tr_split.x_cont is not None else None,
            family_ids=tr_split.family_ids[: min(n_eval, n_train)] if tr_split.family_ids is not None else None,
        ),
        eval_unseen_homolog=hom_split,
        eval_unseen_fold=unf_split,
        ddg_seen=_make_ddg(hom_split, seed + 101),
        ddg_unseen=_make_ddg(unf_split, seed + 202),
        metadata={"mini_in_memory": True, "seq_len": seq_len, "m_families": m_families},
    )


# --------------------------------------------------------------------------- #
# 3. Generic 20-AA Split Evaluator (Eq. 3a-3b, B_ext(Z), Cross-Mask OOD)
# --------------------------------------------------------------------------- #


def _shuffle_batch_conditions(batch: dict[str, torch.Tensor], *, seed: int) -> dict[str, torch.Tensor]:
    """Deterministically permute conditioning modalities within/across batch to break alignment."""
    out = dict(batch)
    lengths = batch["lengths"]
    bsz = int(lengths.shape[0])
    dev = lengths.device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    for key in ("z1_tokens", "z2_tokens", "x_cont", "msa_feats"):
        if key not in batch:
            continue
        src = batch[key]
        shuf = src.clone()
        for i in range(bsz):
            L = int(lengths[i].item())
            if L > 1:
                perm = torch.randperm(L, generator=gen).to(device=dev)
                shuf[i, :L] = src[i, perm]
        out[key] = shuf

    if "coords_ncaco" in batch:
        # Permuting residue indices destroys true 3D local & pairwise geometry
        nc = batch["coords_ncaco"]
        shuf_nc = nc.clone()
        for i in range(bsz):
            L = int(lengths[i].item())
            if L > 1:
                perm = torch.randperm(L, generator=gen).to(device=dev)
                shuf_nc[i, :L] = nc[i, perm]
        out["coords_ncaco"] = shuf_nc

    if "env_tags" in batch and bsz > 1:
        # Derangement cyclic shift across batch items for sequence-level tags
        out["env_tags"] = torch.roll(batch["env_tags"], shifts=1, dims=0)
    elif "env_tags" in batch:
        out["env_tags"] = (batch["env_tags"] + 3) % ENV_VOCAB_PER_SLOT

    return out


@torch.no_grad()
def evaluate_aa20_split_generic(
    forward_logits_fn: Callable[[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]], torch.Tensor],
    split: MultiTrackSplitData,
    *,
    objective: str,
    condition_mode: str = "null",  # "null", "true", "shuf"
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = NUM_EVAL_STRATA,
    mask_rate_override: float | None = None,
    eval_temperature_calibration: bool = True,
    cal_max_tokens: int = 131_072,
    eval_seed: int = 20261129,
    device: torch.device,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate exact 20-AA cross-entropy (bits/res) & Eq. (3b) calibration for any 20-AA logits callable."""
    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    canon_obj = canonicalize_objective(objective)
    autocast_ctx = _eval_autocast(device, precision)
    eff_mask = (
        float(mask_rate_override)
        if mask_rate_override is not None
        else default_mask_rate_for_objective(canon_obj)
    )
    use_fixed_mask = (mask_rate_override is not None) or is_fixed_mask_objective(canon_obj)

    n_seq = split.n_sequences
    order_idx = np.argsort(split.lengths, kind="mergesort")
    canon_batches = build_canonical_batches(n_seq, batch_size=batch_size, order_idx=order_idx)
    my_batches = stripe_canonical_batches(canon_batches, rank=ctx.rank, world_size=ctx.world_size)

    batch_cal_cap: dict[int, int] = {}
    if eval_temperature_calibration:
        running_cal = 0
        cap_tot = max(0, int(cal_max_tokens))
        for cb_item in canon_batches:
            lens_b = torch.from_numpy(split.lengths[cb_item.indices].astype(np.int64))
            if canon_obj == "ar" and mask_rate_override is None:
                b_toks = int(lens_b.sum().item())
            elif use_fixed_mask:
                k_b = torch.clamp(
                    torch.round(lens_b.to(dtype=torch.float32) * eff_mask).to(dtype=torch.int64),
                    min=1,
                )
                k_b = torch.minimum(k_b, lens_b)
                b_toks = int(k_b.sum().item()) * int(n_draws)
            else:
                g_b = torch.from_numpy(cb_item.indices).to(dtype=torch.int64)
                b_toks = 0
                for s_i in range(int(n_draws)):
                    off_b = torch.remainder(g_b + 7 * s_i, int(n_draws))
                    u_b = (
                        float(s_i) + (off_b.to(dtype=torch.float64) + 0.5) / float(n_draws)
                    ) / float(n_draws)
                    m_b = torch.clamp(
                        torch.floor(u_b * lens_b.to(dtype=torch.float64)).to(dtype=torch.int64) + 1,
                        min=1,
                    )
                    m_b = torch.minimum(m_b, lens_b)
                    b_toks += int(m_b.sum().item())
            rem_b = max(0, cap_tot - running_cal)
            take_b = min(b_toks, rem_b)
            batch_cal_cap[cb_item.batch_idx] = take_b
            running_cal += take_b

    total_weighted_bits = 0.0
    total_residues = 0
    total_correct = 0.0
    total_eval_tokens = 0.0

    cal_logits: list[torch.Tensor] = []
    cal_targets: list[torch.Tensor] = []
    cal_weights: list[torch.Tensor] = []
    cur_batch_cal_count = 0
    cur_batch_cal_limit = 0

    def _push_cal(lg: torch.Tensor, tgt: torch.Tensor, msk: torch.Tensor, wt: torch.Tensor) -> None:
        nonlocal cur_batch_cal_count
        if not eval_temperature_calibration or cur_batch_cal_count >= cur_batch_cal_limit:
            return
        sl = lg[msk].detach().to(device="cpu", dtype=torch.float16)
        st = tgt[msk].detach().to(device="cpu", dtype=torch.uint8)
        sw = wt[msk].detach().to(device="cpu", dtype=torch.float32)
        rem = cur_batch_cal_limit - cur_batch_cal_count
        if int(st.numel()) > rem:
            sl, st, sw = sl[:rem], st[:rem], sw[:rem]
        if int(st.numel()) > 0:
            cal_logits.append(sl)
            cal_targets.append(st)
            cal_weights.append(sw)
            cur_batch_cal_count += int(st.numel())

    t0 = time.perf_counter()
    for cb in my_batches:
        start = cb.start
        b_np = cb.indices
        cur_batch_cal_count = 0
        cur_batch_cal_limit = batch_cal_cap.get(cb.batch_idx, 0)
        batch = split.collate_indices(b_np, device=device, pad_to_multiple=8)
        if condition_mode == "shuf":
            batch = _shuffle_batch_conditions(batch, seed=int(eval_seed) + start)
        batch["condition_active"] = torch.full(
            (int(b_np.size),),
            condition_mode in ("true", "shuf"),
            dtype=torch.bool,
            device=device,
        )

        tokens = batch["aa_tokens"]
        lengths = batch["lengths"]
        bsz, max_len = tokens.shape
        g_idx = torch.from_numpy(b_np).to(device=device, dtype=torch.int64)
        pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
        valid = pos < lengths.unsqueeze(1)

        if canon_obj == "ar" and mask_rate_override is None:
            prep = prepare_ar_batch(tokens, lengths)
            with autocast_ctx:
                logits = forward_logits_fn(prep.input_ids, prep.attention_mask, batch)
            safe_t = torch.where(prep.loss_mask, prep.targets, torch.zeros_like(prep.targets))
            tok_bits = (
                F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").to(torch.float64)
                / LN2
            )
            tok_bits = torch.where(prep.loss_mask, tok_bits, torch.zeros_like(tok_bits))
            total_weighted_bits += float(tok_bits.sum().item())
            total_residues += int(lengths.sum().item())
            preds = logits.argmax(dim=-1)
            total_correct += float(((preds == safe_t) & prep.loss_mask).sum().item())
            total_eval_tokens += float(lengths.sum().item())
            _push_cal(logits, safe_t, prep.loss_mask, torch.ones_like(safe_t, dtype=torch.float32))

        elif use_fixed_mask:
            k_mask = torch.clamp(
                torch.round(lengths.to(dtype=torch.float32) * eff_mask).to(dtype=torch.int64),
                min=1,
            )
            k_mask = torch.minimum(k_mask, lengths.to(dtype=torch.int64))
            h_draws = torch.empty((bsz, int(n_draws)), dtype=torch.float64, device=device)
            for d in range(int(n_draws)):
                mask = _deterministic_valid_mask(g_idx, lengths, k_mask, max_len, draw_idx=d, eval_seed=eval_seed)
                safe_t = torch.where(valid, tokens, torch.zeros_like(tokens))
                if canon_obj == "ar":
                    # OOD mask check is skipped or causal prefix evaluated; for bidirectional models:
                    inp = prepare_ar_batch(tokens, lengths).input_ids
                else:
                    inp = torch.where(mask, MASK_TOKEN_ID, tokens)
                with autocast_ctx:
                    logits = forward_logits_fn(inp, valid, batch)
                tok_bits = (
                    F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").to(torch.float64)
                    / LN2
                )
                masked_bits = torch.where(mask, tok_bits, torch.zeros_like(tok_bits))
                h_draws[:, d] = masked_bits.sum(dim=-1) / k_mask.to(dtype=torch.float64)
                preds = logits.argmax(dim=-1)
                total_correct += float(((preds == safe_t) & mask).sum().item())
                total_eval_tokens += float(mask.sum().item())
                w_row = lengths.to(dtype=torch.float32) / (k_mask.to(dtype=torch.float32) * float(n_draws))
                _push_cal(logits, safe_t, mask, w_row.unsqueeze(1).expand_as(safe_t))

            seq_h = h_draws.mean(dim=-1)
            total_weighted_bits += float((seq_h * lengths.to(dtype=torch.float64)).sum().item())
            total_residues += int(lengths.sum().item())

        else:
            # 16-stratum order-averaged MDM readout (oa_uniform and mdm_cosine)
            h_draws = torch.empty((bsz, int(n_draws)), dtype=torch.float64, device=device)
            for s in range(int(n_draws)):
                off = torch.remainder(g_idx + 7 * s, int(n_draws))
                u = (float(s) + (off.to(dtype=torch.float64) + 0.5) / float(n_draws)) / float(n_draws)
                m_mask = torch.clamp(
                    torch.floor(u * lengths.to(dtype=torch.float64)).to(dtype=torch.int64) + 1,
                    min=1,
                )
                m_mask = torch.minimum(m_mask, lengths.to(dtype=torch.int64))
                mask = _deterministic_valid_mask(g_idx, lengths, m_mask, max_len, draw_idx=s, eval_seed=eval_seed)
                safe_t = torch.where(valid, tokens, torch.zeros_like(tokens))
                inp = torch.where(mask, MASK_TOKEN_ID, tokens)
                with autocast_ctx:
                    logits = forward_logits_fn(inp, valid, batch)
                tok_bits = (
                    F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").to(torch.float64)
                    / LN2
                )
                masked_bits = torch.where(mask, tok_bits, torch.zeros_like(tok_bits))
                h_draws[:, s] = masked_bits.sum(dim=-1) / m_mask.to(dtype=torch.float64)
                preds = logits.argmax(dim=-1)
                total_correct += float(((preds == safe_t) & mask).sum().item())
                total_eval_tokens += float(mask.sum().item())
                w_row = lengths.to(dtype=torch.float32) / (m_mask.to(dtype=torch.float32) * float(n_draws))
                _push_cal(logits, safe_t, mask, w_row.unsqueeze(1).expand_as(safe_t))

            seq_h = h_draws.mean(dim=-1)
            total_weighted_bits += float((seq_h * lengths.to(dtype=torch.float64)).sum().item())
            total_residues += int(lengths.sum().item())

    red = all_reduce_sum_f64(
        [total_weighted_bits, float(total_residues), total_correct, total_eval_tokens],
        device=device,
        is_distributed=ctx.is_distributed,
    )
    total_weighted_bits = float(red[0])
    total_residues = int(round(float(red[1])))
    total_correct = float(red[2])
    total_eval_tokens = float(red[3])

    h_bits = float(total_weighted_bits / max(1, total_residues))
    res: dict[str, Any] = {
        "cross_entropy_bits_per_res": h_bits,
        "accuracy": float(total_correct / max(1.0, total_eval_tokens)),
        "n_sequences": int(n_seq),
        "n_residues": int(total_residues),
        "wall_sec": round(time.perf_counter() - t0, 3),
    }
    if eval_temperature_calibration:
        c_lg = torch.cat(cal_logits, dim=0) if cal_logits else None
        c_tg = torch.cat(cal_targets, dim=0) if cal_targets else None
        c_wt = (
            torch.cat(cal_weights, dim=0)
            if cal_weights
            else torch.empty((0,), dtype=torch.float32)
        )
        cal = compute_distributed_temperature_calibrated_bits(
            c_lg,
            c_tg,
            weights=c_wt,
            device=device,
            is_distributed=ctx.is_distributed,
        )
        if math.isfinite(cal["calibrated_bits_per_tok"]):
            res["H_cal"] = float(cal["calibrated_bits_per_tok"])
            res["Delta_cal"] = float(cal["Delta_cal"])
            res["T_opt"] = float(cal["optimal_temperature"])
    return res


def compute_three_tier_summary(
    tr_eval: Mapping[str, Any],
    hom_eval: Mapping[str, Any],
    unf_eval: Mapping[str, Any],
    *,
    h0_bits: float = LOG2_20,
) -> dict[str, Any]:
    """Compute Eq. (3a-3b) three-tier bit decomposition + temperature calibration."""
    h_tr = float(tr_eval["cross_entropy_bits_per_res"])
    h_hom = float(hom_eval["cross_entropy_bits_per_res"])
    h_unf = float(unf_eval["cross_entropy_bits_per_res"])
    h_unf_cal = float(unf_eval.get("H_cal", h_unf))
    d_cal = float(unf_eval.get("Delta_cal", max(0.0, h_unf - h_unf_cal)))
    t_opt = float(unf_eval.get("T_opt", 1.0))

    return {
        "H_0": float(h0_bits),
        "H_train": h_tr,
        "H_unseen_homolog": h_hom,
        "H_unseen_fold": h_unf,
        "H_unseen_fold_cal": h_unf_cal,
        "Delta_cal": d_cal,
        "T_opt": t_opt,
        "delta_h_univ": float(h0_bits - h_unf),
        "delta_h_univ_cal": float(h0_bits - h_unf_cal),
        "delta_h_spec": float(h_unf - h_hom),
        "delta_h_spec_cal": float(h_unf_cal - float(hom_eval.get("H_cal", h_hom))),
        "delta_h_res": float(h_hom - h_tr),
        "total_absorbed_bits_per_res": float(h0_bits - h_tr),
    }


def evaluate_cross_mask_ood_suite(
    forward_logits_fn: Callable[[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]], torch.Tensor],
    split: MultiTrackSplitData,
    *,
    objective: str,
    condition_mode: str = "null",
    mask_rates: Sequence[float] = CROSS_MASK_EVAL_RATES,
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = 4,
    device: torch.device,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate cross-mask-rate OOD calibration across ``m in {0.15, 0.30, 0.50, 0.70, 0.85}``."""
    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    canon = canonicalize_objective(objective)
    if canon == "ar":
        return {"applicable": False, "reason": "causal_ar_has_no_mask_token"}
    by_rate: dict[str, Any] = {}
    deltas: list[float] = []
    for m_rate in mask_rates:
        key = f"m_{int(round(float(m_rate) * 100)):02d}"
        ev = evaluate_aa20_split_generic(
            forward_logits_fn,
            split,
            objective=canon,
            condition_mode=condition_mode,
            batch_size=batch_size,
            precision=precision,
            n_draws=n_draws,
            mask_rate_override=float(m_rate),
            eval_temperature_calibration=True,
            device=device,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        by_rate[key] = {
            "mask_rate": float(m_rate),
            "H_raw": ev["cross_entropy_bits_per_res"],
            "H_cal": ev.get("H_cal", ev["cross_entropy_bits_per_res"]),
            "Delta_cal": ev.get("Delta_cal", 0.0),
            "T_opt": ev.get("T_opt", 1.0),
        }
        deltas.append(float(ev.get("Delta_cal", 0.0)))
    return {
        "applicable": True,
        "by_mask_rate": by_rate,
        "mean_ood_Delta_cal": float(np.mean(deltas)) if deltas else 0.0,
        "max_ood_Delta_cal": float(np.max(deltas)) if deltas else 0.0,
    }


# --------------------------------------------------------------------------- #
# 4. Output Chain-Rule & Subword / Vocab-Fusion Evaluators
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_star_output_chain_rule(
    model: MultimodalStarTransformer,
    split: MultiTrackSplitData,
    *,
    base_s_eval: Mapping[str, Any],
    batch_size: int = 64,
    precision: str = "bf16",
    device: torch.device,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate exact output chain rule ``Delta h(S) + Delta h(Z_1 | S) + Delta h(Z_2 | S, Z_1)``."""
    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    autocast_ctx = _eval_autocast(device, precision)
    dh_s = float(LOG2_20 - float(base_s_eval["cross_entropy_bits_per_res"]))
    out: dict[str, Any] = {
        "H_S_bits": float(base_s_eval["cross_entropy_bits_per_res"]),
        "delta_h_S_bits": dh_s,
        "delta_h_Z1_given_S_bits": 0.0,
        "delta_h_Z2_given_S_Z1_bits": 0.0,
        "delta_h_MSA_given_S_bits": 0.0,
        "delta_h_Env_given_S_bits_per_seq": 0.0,
    }

    if not (model.use_z1_out or model.use_z2_out or model.use_msa_out or model.use_env_out or model.use_flow_out):
        out["delta_h_total_chain_bits"] = dh_s
        return out

    n_seq = split.n_sequences
    canon_batches = build_canonical_batches(n_seq, batch_size=batch_size)
    my_batches = stripe_canonical_batches(canon_batches, rank=ctx.rank, world_size=ctx.world_size)

    z1_bits_sum, z2_bits_sum, msa_kl_bits_sum = 0.0, 0.0, 0.0
    env_bits_sum, n_env_seqs = 0.0, 0
    flow_r2_num, flow_r2_den = 0.0, 0.0
    n_flow_seqs = 0
    tot_res = 0

    for cb in my_batches:
        start = cb.start
        idx = cb.indices
        batch = split.collate_indices(idx, device=device, pad_to_multiple=8)
        tokens = batch["aa_tokens"]
        lengths = batch["lengths"]
        bsz, max_len = tokens.shape
        pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
        valid = pos < lengths.unsqueeze(1)
        tot_res += int(lengths.sum().item())

        if model.is_causal:
            inp_s = prepare_ar_batch(tokens, lengths).input_ids
        else:
            inp_s = tokens

        z1_true = batch.get("z1_tokens")
        z2_true = batch.get("z2_tokens")

        # Never feed target track as unmasked input when measuring conditional output chain rule!
        with autocast_ctx:
            fwd = model(
                inp_s,
                valid,
                z1_in=None,
                z1_present=torch.zeros((bsz,), dtype=torch.bool, device=device),
                z2_in=None,
                z2_present=torch.zeros((bsz,), dtype=torch.bool, device=device),
                x_cont_in=batch.get("x_cont"),
                coords_ncaco=batch.get("coords_ncaco"),
                coord_mask=batch.get("coord_mask"),
                x_present=torch.zeros((bsz,), dtype=torch.bool, device=device),
                msa_feats_in=None,
                msa_present=torch.zeros((bsz,), dtype=torch.bool, device=device),
                env_tags_in=None,
                env_present=torch.zeros((bsz,), dtype=torch.bool, device=device),
                chain_s_tokens=tokens,
                chain_z1_tokens=z1_true,
                right_padded=True,
            )

        if model.use_z1_out and fwd.z1_logits is not None and z1_true is not None:
            safe_z1 = torch.where(valid, z1_true.clamp(0, 19), torch.zeros_like(z1_true))
            ce1 = F.cross_entropy(fwd.z1_logits.float().transpose(1, 2), safe_z1, reduction="none") / LN2
            z1_bits_sum += float(torch.where(valid, ce1, torch.zeros_like(ce1)).sum().item())

        if model.use_z2_out and fwd.z2_logits is not None and z2_true is not None:
            safe_z2 = torch.where(valid, z2_true.clamp(0, 19), torch.zeros_like(z2_true))
            ce2 = F.cross_entropy(fwd.z2_logits.float().transpose(1, 2), safe_z2, reduction="none") / LN2
            z2_bits_sum += float(torch.where(valid, ce2, torch.zeros_like(ce2)).sum().item())

        if model.use_msa_out and fwd.msa_logits is not None and "msa_feats" in batch:
            # Target distribution = empirical 20-AA homolog profile (channels 0..19)
            p_tgt = batch["msa_feats"][:, :, :20].float().clamp(min=1e-6)
            p_tgt = p_tgt / p_tgt.sum(dim=-1, keepdim=True)
            log_q = F.log_softmax(fwd.msa_logits.float(), dim=-1)
            ce_msa = -(p_tgt * log_q).sum(dim=-1) / LN2
            msa_kl_bits_sum += float(torch.where(valid, ce_msa, torch.zeros_like(ce_msa)).sum().item())

        if model.use_env_out and fwd.env_logits is not None and "env_tags" in batch:
            e_tgt = batch["env_tags"].clamp(0, ENV_VOCAB_PER_SLOT - 1)
            ce_env = F.cross_entropy(
                fwd.env_logits.float().transpose(1, 2), e_tgt, reduction="none"
            ).sum(dim=-1) / LN2
            env_bits_sum += float(ce_env.sum().item())
            n_env_seqs += int(bsz)

        if model.use_flow_out and model.flow_out_head is not None and fwd.flow_targets is not None and fwd.hidden_last is not None:
            pred_flow = model.flow_out_head.sample_euler(fwd.hidden_last, n_steps=12, seed=20261129 + start)
            tgt_f = fwd.flow_targets.float()
            m_f = valid.unsqueeze(-1).expand_as(tgt_f)
            diff2 = ((pred_flow - tgt_f) ** 2)[m_f]
            var2 = ((tgt_f - tgt_f[m_f].mean()) ** 2)[m_f]
            flow_r2_num += float(diff2.sum().item())
            flow_r2_den += float(var2.sum().item())
            n_flow_seqs += int(bsz)

    red = all_reduce_sum_f64(
        [
            z1_bits_sum,
            z2_bits_sum,
            msa_kl_bits_sum,
            float(tot_res),
            env_bits_sum,
            float(n_env_seqs),
            flow_r2_num,
            flow_r2_den,
            float(n_flow_seqs),
        ],
        device=device,
        is_distributed=ctx.is_distributed,
    )
    z1_bits_sum = float(red[0])
    z2_bits_sum = float(red[1])
    msa_kl_bits_sum = float(red[2])
    tot_res = int(round(float(red[3])))
    env_bits_sum = float(red[4])
    n_env_seqs = int(round(float(red[5])))
    flow_r2_num = float(red[6])
    flow_r2_den = float(red[7])
    n_flow_seqs = int(round(float(red[8])))

    if model.use_z1_out and split.z1_tokens is not None:
        h_z1 = z1_bits_sum / max(1, tot_res)
        out["H_Z1_given_S_bits"] = h_z1
        out["delta_h_Z1_given_S_bits"] = float(LOG2_20 - h_z1)

    if model.use_z2_out and split.z2_tokens is not None:
        h_z2 = z2_bits_sum / max(1, tot_res)
        out["H_Z2_given_S_Z1_bits"] = h_z2
        out["delta_h_Z2_given_S_Z1_bits"] = float(LOG2_20 - h_z2)

    if model.use_msa_out and split.msa_feats is not None:
        h_msa = msa_kl_bits_sum / max(1, tot_res)
        out["H_MSA_given_S_bits"] = h_msa
        out["delta_h_MSA_given_S_bits"] = float(LOG2_20 - h_msa)

    if model.use_env_out and split.env_tags is not None and n_env_seqs > 0:
        h_env = env_bits_sum / float(n_env_seqs)
        h0_env = float(ENV_NUM_SLOTS * math.log2(float(ENV_VOCAB_PER_SLOT)))
        out["H_Env_given_S_bits_per_seq"] = h_env
        out["delta_h_Env_given_S_bits_per_seq"] = float(h0_env - h_env)

    if model.use_flow_out and n_flow_seqs > 0 and flow_r2_den > 1e-9:
        out["flow_geometry_recon_r2"] = float(1.0 - flow_r2_num / flow_r2_den)
        out["flow_geometry_recon_rmse"] = float(math.sqrt(flow_r2_num / max(1, tot_res)))

    out["delta_h_total_chain_bits"] = (
        dh_s
        + float(out["delta_h_Z1_given_S_bits"])
        + float(out["delta_h_Z2_given_S_Z1_bits"])
        + float(out["delta_h_MSA_given_S_bits"])
    )
    return out


@torch.no_grad()
def evaluate_subword_vocab_arm_split(
    model: VocabFusionTransformer,
    split: MultiTrackSplitData,
    *,
    objective: str,
    within_class_lp: torch.Tensor | None = None,
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = 8,
    device: torch.device,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate any 1.3 VocabFusionTransformer arm returning exact ``bits/AA_residue`` & native bits."""
    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    arm = model.arm
    canon = canonicalize_objective(objective)
    autocast_ctx = _eval_autocast(device, precision)

    # Subword horizontal arms (v400_dipeptide, v8000_tripeptide, bpe4096)
    if model.tokenizer is not None:
        tok_obj: NaturalProteinTokenizer = model.tokenizer
        cache_attr = "_eval_subword_store_cache"
        store_cache: dict[tuple[int, int], SubwordSequenceStore] | None = getattr(tok_obj, cache_attr, None)
        if store_cache is None:
            store_cache = {}
            object.__setattr__(tok_obj, cache_attr, store_cache)
        cache_key = (id(split.aa_tokens), int(split.n_sequences))
        store = store_cache.get(cache_key)
        if store is None:
            seqs = split.decode_sequences()
            store = SubwordSequenceStore.from_sequences(seqs, tok_obj)
            store_cache[cache_key] = store
        n_seq = store.n_sequences
        total_nll_bits = 0.0
        total_aa = int(store.total_aa_residues)

        canon_batches = build_canonical_batches(n_seq, batch_size=batch_size)
        my_batches = stripe_canonical_batches(canon_batches, rank=ctx.rank, world_size=ctx.world_size)
        for cb in my_batches:
            idx = cb.indices
            b_tok, t_lens, _aa_lens = store.collate_indices(idx, device=device, pad_to_multiple=8)
            bsz, max_t = b_tok.shape
            pos = torch.arange(max_t, device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < t_lens.unsqueeze(1)

            if canon == "ar":
                inp = torch.full((bsz, max_t), tok_obj.pad_token_id, dtype=torch.long, device=device)
                inp[:, 0] = tok_obj.bos_token_id
                if max_t > 1:
                    inp[:, 1:] = b_tok[:, :-1]
                    inp = torch.where(valid, inp, tok_obj.pad_token_id)
                with autocast_ctx:
                    logits = model(inp, valid, right_padded=True).primary_logits
                safe_t = torch.where(valid, b_tok, torch.zeros_like(b_tok))
                ce = F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").to(torch.float64) / LN2
                total_nll_bits += float(torch.where(valid, ce, torch.zeros_like(ce)).sum().item())
            else:
                g_idx = torch.from_numpy(idx).to(device=device, dtype=torch.int64)
                eff_m = default_mask_rate_for_objective(canon)
                seq_bits_draws = torch.zeros((bsz,), dtype=torch.float64, device=device)
                for d in range(int(n_draws)):
                    if is_fixed_mask_objective(canon):
                        k_m = torch.clamp(torch.round(t_lens.float() * eff_m).long(), min=1)
                    else:
                        off = torch.remainder(g_idx + 7 * d, int(n_draws))
                        u = (float(d) + (off.double() + 0.5) / float(n_draws)) / float(n_draws)
                        k_m = torch.clamp(torch.floor(u * t_lens.double()).long() + 1, min=1)
                    k_m = torch.minimum(k_m, t_lens.long())
                    mask = _deterministic_valid_mask(g_idx, t_lens, k_m, max_t, draw_idx=d, eval_seed=20261129)
                    inp = torch.where(mask, tok_obj.mask_token_id, b_tok)
                    safe_t = torch.where(valid, b_tok, torch.zeros_like(b_tok))
                    with autocast_ctx:
                        logits = model(inp, valid).primary_logits
                    ce = F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").to(torch.float64) / LN2
                    # Scale masked token NLL by (T_subword / k_masked) to estimate full-sequence NLL unbiasedly!
                    est_seq_bits = torch.where(mask, ce, torch.zeros_like(ce)).sum(dim=-1) * (
                        t_lens.double() / k_m.double()
                    )
                    seq_bits_draws += est_seq_bits / float(n_draws)
                total_nll_bits += float(seq_bits_draws.sum().item())

        total_nll_bits = float(
            all_reduce_sum_f64([total_nll_bits], device=device, is_distributed=ctx.is_distributed)[0]
        )
        bits_per_aa = float(total_nll_bits / max(1, total_aa))
        return {
            "cross_entropy_bits_per_res": bits_per_aa,
            "H_cal": bits_per_aa,
            "Delta_cal": 0.0,
            "T_opt": 1.0,
            "n_sequences": int(n_seq),
            "n_residues": int(total_aa),
        }

    # Murphy-10 reduced AA arm (v10_reduced)
    if arm == "v10_reduced":
        assert within_class_lp is not None
        # Native 10-class bits (out of log2(10)) + uplifted 20-AA bits (out of log2(20))
        native10_bits_sum = 0.0
        tot_res_10 = 0
        canon_batches_10 = build_canonical_batches(split.n_sequences, batch_size=batch_size)
        my_batches_10 = stripe_canonical_batches(canon_batches_10, rank=ctx.rank, world_size=ctx.world_size)
        for cb in my_batches_10:
            idx = cb.indices
            batch = split.collate_indices(idx, device=device, pad_to_multiple=8)
            c_tok = map_aa_tokens_to_murphy10(batch["aa_tokens"])
            lens = batch["lengths"]
            _bsz, max_l = c_tok.shape
            pos = torch.arange(max_l, device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < lens.unsqueeze(1)
            c_tok = torch.where(valid, c_tok, 12)
            if canon == "ar":
                inp = torch.full_like(c_tok, 12)
                inp[:, 0] = 10
                if max_l > 1:
                    inp[:, 1:] = c_tok[:, :-1]
                    inp = torch.where(valid, inp, 12)
                with autocast_ctx:
                    lg10 = model(inp, valid, right_padded=True).primary_logits
                safe_c = torch.where(valid, c_tok.clamp(0, 9), torch.zeros_like(c_tok))
                ce10 = F.cross_entropy(lg10.float().transpose(1, 2), safe_c, reduction="none").double() / LN2
                native10_bits_sum += float(torch.where(valid, ce10, torch.zeros_like(ce10)).sum().item())
            else:
                g_idx = torch.from_numpy(idx).to(device=device, dtype=torch.int64)
                k_m = torch.clamp(torch.round(lens.float() * default_mask_rate_for_objective(canon)).long(), min=1)
                mask = _deterministic_valid_mask(g_idx, lens, k_m, max_l, draw_idx=0, eval_seed=20261129)
                inp = torch.where(mask, 11, c_tok)
                safe_c = torch.where(valid, c_tok.clamp(0, 9), torch.zeros_like(c_tok))
                with autocast_ctx:
                    lg10 = model(inp, valid).primary_logits
                ce10 = F.cross_entropy(lg10.float().transpose(1, 2), safe_c, reduction="none").double() / LN2
                native10_bits_sum += float(
                    (torch.where(mask, ce10, torch.zeros_like(ce10)).sum(dim=-1) * (lens.double() / k_m.double())).sum().item()
                )
            tot_res_10 += int(lens.sum().item())

        red10 = all_reduce_sum_f64(
            [native10_bits_sum, float(tot_res_10)],
            device=device,
            is_distributed=ctx.is_distributed,
        )
        native10_bits_sum = float(red10[0])
        tot_res_10 = int(round(float(red10[1])))

        def _v10_to_aa20_fn(inp20: torch.Tensor, val: torch.Tensor, _b: dict[str, torch.Tensor]) -> torch.Tensor:
            # Map 20-AA input tokens (with 20=BOS, 21=MASK, 22=PAD) -> v10 input tokens (10=BOS, 11=MASK, 12=PAD)
            c_in = map_aa_tokens_to_murphy10(inp20.clamp(0, 19))
            c_in = torch.where(inp20 == BOS_TOKEN_ID, torch.full_like(c_in, 10), c_in)
            c_in = torch.where(inp20 == MASK_TOKEN_ID, torch.full_like(c_in, 11), c_in)
            c_in = torch.where(inp20 == PAD_TOKEN_ID, torch.full_like(c_in, 12), c_in)
            lg10 = model(c_in, val, right_padded=True).primary_logits
            return uplift_murphy10_logits_to_aa20(lg10, within_class_lp)

        ev20 = evaluate_aa20_split_generic(
            _v10_to_aa20_fn,
            split,
            objective=canon,
            batch_size=batch_size,
            precision=precision,
            n_draws=n_draws,
            device=device,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        ev20["native_class10_bits_per_res"] = float(native10_bits_sum / max(1, tot_res_10))
        ev20["native_H0_bits"] = LOG2_10
        return ev20

    # Dual Cartesian 20x20=400 arm (SaProt-style)
    if arm == "dual_cartesian_400":
        def _cart_fn(inp20: torch.Tensor, val: torch.Tensor, b: dict[str, torch.Tensor]) -> torch.Tensor:
            cond_on = bool(b["condition_active"][0].item()) and ("z1_tokens" in b)
            z1_t = b["z1_tokens"].clamp(0, 19) if "z1_tokens" in b else torch.zeros_like(inp20)
            if canon == "ar":
                # Shifted right: inp20[:, 0] == BOS, inp20[:, t] == s_{t-1}
                z_prev = torch.zeros_like(z1_t)
                if z1_t.shape[1] > 1:
                    z_prev[:, 1:] = z1_t[:, :-1]
                joint_in = inp20.clamp(0, 19) * 20 + z_prev
                joint_in = torch.where(inp20 == BOS_TOKEN_ID, torch.full_like(joint_in, CARTESIAN_BOS_ID), joint_in)
                joint_in = torch.where(~val, torch.full_like(joint_in, model.pad_token_id), joint_in)
                lg400 = model(joint_in, val, right_padded=True).primary_logits
                return marginalize_cartesian400_to_aa20(lg400, known_z1=z1_t if cond_on else None)
            # Masked bidirectional: at masked S positions, use <S_MASK_Z_z> if Z1 known else <JOINT_MASK>
            is_msk = inp20 == MASK_TOKEN_ID
            unmasked_joint = inp20.clamp(0, 19) * 20 + z1_t
            masked_tok = (CARTESIAN_S_MASK_BASE + z1_t) if cond_on else torch.full_like(inp20, CARTESIAN_JOINT_MASK_ID)
            joint_in = torch.where(is_msk, masked_tok, unmasked_joint)
            joint_in = torch.where(~val, torch.full_like(joint_in, model.pad_token_id), joint_in)
            lg400 = model(joint_in, val).primary_logits
            return marginalize_cartesian400_to_aa20(lg400, known_z1=z1_t if cond_on else None)

        ev_null = evaluate_aa20_split_generic(
            _cart_fn,
            split,
            objective=canon,
            condition_mode="null",
            batch_size=batch_size,
            precision=precision,
            n_draws=n_draws,
            device=device,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        if split.z1_tokens is not None:
            ev_true = evaluate_aa20_split_generic(
                _cart_fn,
                split,
                objective=canon,
                condition_mode="true",
                batch_size=batch_size,
                precision=precision,
                n_draws=n_draws,
                device=device,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            ev_null["conditioned_H_bits"] = ev_true["cross_entropy_bits_per_res"]
            ev_null["b_ext_z1_bits"] = ev_null["cross_entropy_bits_per_res"] - ev_true["cross_entropy_bits_per_res"]
            ev_null["joint_H0_bits"] = LOG2_400
        return ev_null

    # Remaining 20-AA sequence-token arms (v20_baseline, dual_sum_esm3, dual_concat_2l, recommended_iso_*)
    def _v20_fn(inp20: torch.Tensor, val: torch.Tensor, b: dict[str, torch.Tensor]) -> torch.Tensor:
        cond_on = b["condition_active"]
        z1_in = b.get("z1_tokens")
        return model(
            inp20,
            val,
            z1_input_ids=z1_in,
            z1_present=cond_on if z1_in is not None else None,
            right_padded=True,
        ).primary_logits

    ev_null = evaluate_aa20_split_generic(
        _v20_fn,
        split,
        objective=canon,
        condition_mode="null",
        batch_size=batch_size,
        precision=precision,
        n_draws=n_draws,
        device=device,
        rank=ctx.rank,
        world_size=ctx.world_size,
    )
    if model.has_z1_in and split.z1_tokens is not None:
        ev_true = evaluate_aa20_split_generic(
            _v20_fn,
            split,
            objective=canon,
            condition_mode="true",
            batch_size=batch_size,
            precision=precision,
            n_draws=n_draws,
            device=device,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        ev_null["conditioned_H_bits"] = ev_true["cross_entropy_bits_per_res"]
        ev_null["b_ext_z1_bits"] = ev_null["cross_entropy_bits_per_res"] - ev_true["cross_entropy_bits_per_res"]
    return ev_null


# --------------------------------------------------------------------------- #
# 5. Write-Dynamics Fitter (E_gen, E_mem, W = E_mem / E_gen, c_eff)
# --------------------------------------------------------------------------- #


def fit_write_dynamics_trajectory(
    trajectory: Sequence[Mapping[str, Any]],
    *,
    n_params_core: int,
    n_params_total: int,
    n_train_tokens: int,
) -> dict[str, Any]:
    """Estimate ``E_gen``, ``E_mem``, ``W = E_mem / E_gen``, and ``c_eff`` from milestone trajectory."""
    pts = [
        p
        for p in trajectory
        if int(p.get("epoch", 0)) >= 1 and isinstance(p.get("three_tier"), Mapping)
    ]
    pts.sort(key=lambda r: int(r["epoch"]))
    if not pts:
        return {
            "E_gen": None,
            "E_mem": None,
            "W": None,
            "peak_delta_h_univ_cal": None,
            "final_c_eff_core_bits_per_param": None,
            "final_c_eff_total_bits_per_param": None,
        }

    epochs = np.asarray([float(p["epoch"]) for p in pts], dtype=np.float64)
    u_vals = np.asarray([float(p["three_tier"].get("delta_h_univ_cal", 0.0)) for p in pts], dtype=np.float64)
    r_vals = np.asarray([float(p["three_tier"].get("delta_h_res", 0.0)) for p in pts], dtype=np.float64)
    tot_abs = np.asarray([float(p["three_tier"].get("total_absorbed_bits_per_res", 0.0)) for p in pts], dtype=np.float64)

    peak_u = float(np.max(u_vals))
    # 1. E_gen: log-interpolated epoch reaching 80% of peak universal entropy gain (or peak memorized bits on pure-random)
    e_gen: float
    if peak_u > 0.03:
        target_u = 0.80 * peak_u
        e_gen = float(epochs[-1])
        for i, val in enumerate(u_vals):
            if val >= target_u:
                if i == 0:
                    e_gen = float(epochs[0])
                else:
                    denom = max(1e-9, float(u_vals[i] - u_vals[i - 1]))
                    frac = min(max((target_u - float(u_vals[i - 1])) / denom, 0.0), 1.0)
                    e_gen = float(math.exp(math.log(epochs[i - 1]) + frac * (math.log(epochs[i]) - math.log(epochs[i - 1]))))
                break
    else:
        e_gen = float(epochs[0])

    # 2. E_mem: log-interpolated epoch where residual sample memorization delta_h_res crosses 0.10 bits/res
    mem_thresh = 0.10
    e_mem: float | None = None
    for i, rv in enumerate(r_vals):
        if rv >= mem_thresh:
            if i == 0:
                e_mem = float(epochs[0])
            else:
                denom = max(1e-9, float(r_vals[i] - r_vals[i - 1]))
                frac = min(max((mem_thresh - float(r_vals[i - 1])) / denom, 0.0), 1.0)
                e_mem = float(math.exp(math.log(epochs[i - 1]) + frac * (math.log(epochs[i]) - math.log(epochs[i - 1]))))
            break

    # Lower bound E_mem > max_epochs if model has not yet entered residual memorization
    e_mem_lower_bound = False
    if e_mem is None:
        e_mem = float(epochs[-1])
        e_mem_lower_bound = True

    w_ratio = float(e_mem / max(1e-6, e_gen))
    final_bits_total = max(0.0, float(tot_abs[-1])) * float(n_train_tokens)
    peak_bits_total = max(0.0, float(np.max(tot_abs))) * float(n_train_tokens)

    return {
        "E_gen": round(e_gen, 4),
        "E_mem": round(e_mem, 4),
        "E_mem_is_lower_bound": bool(e_mem_lower_bound),
        "W": round(w_ratio, 4),
        "peak_delta_h_univ_cal": round(peak_u, 6),
        "final_delta_h_res": round(float(r_vals[-1]), 6),
        "final_c_eff_core_bits_per_param": float(final_bits_total / max(1, int(n_params_core))),
        "final_c_eff_total_bits_per_param": float(final_bits_total / max(1, int(n_params_total))),
        "peak_c_eff_core_bits_per_param": float(peak_bits_total / max(1, int(n_params_core))),
        "peak_c_eff_total_bits_per_param": float(peak_bits_total / max(1, int(n_params_total))),
    }


# --------------------------------------------------------------------------- #
# 6. Synthetic Analytical Ground-Truth Downstream & Closed-Form Layerwise Probes
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_synthetic_ddg_zero_shot(
    forward_logits_fn: Callable[[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]], torch.Tensor],
    ddg_bench: Mapping[str, np.ndarray] | None,
    *,
    objective: str,
    precision: str = "bf16",
    device: torch.device,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any] | None:
    """Evaluate zero-shot mutation Spearman rho against analytical Delta Delta G."""
    if ddg_bench is None:
        return None
    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    canon = canonicalize_objective(objective)
    autocast_ctx = _eval_autocast(device, precision)
    wt_arr = np.asarray(ddg_bench["wt_tokens"], dtype=np.int64)
    mut_pos = np.asarray(ddg_bench["mut_pos"], dtype=np.int64)
    mut_aa = np.asarray(ddg_bench["mut_aa"], dtype=np.int64)
    ddg_true = np.asarray(ddg_bench["ddg_true"], dtype=np.float64)

    n_wt, seq_len = wt_arr.shape
    n_mut = mut_pos.shape[1]
    my_wt_indices = list(range(n_wt))[ctx.rank :: ctx.world_size]
    local_rhos: list[tuple[int, float]] = []

    for w in my_wt_indices:
        wt_t = torch.from_numpy(wt_arr[w : w + 1]).to(device=device, dtype=torch.long)
        len_t = torch.tensor([seq_len], dtype=torch.long, device=device)
        val_t = torch.ones((1, seq_len), dtype=torch.bool, device=device)
        dummy_b = {
            "aa_tokens": wt_t,
            "lengths": len_t,
            "condition_active": torch.zeros((1,), dtype=torch.bool, device=device),
        }

        if canon != "ar":
            # Masked marginal log P(mut_aa | S_{-i}) - log P(wt_aa | S_{-i})
            u_pos = np.unique(mut_pos[w])
            pos_to_lp: dict[int, np.ndarray] = {}
            chunk = 32
            for s in range(0, len(u_pos), chunk):
                ps = u_pos[s : s + chunk]
                b_inp = wt_t.repeat(len(ps), 1)
                for r_i, p_val in enumerate(ps):
                    b_inp[r_i, int(p_val)] = MASK_TOKEN_ID
                b_val = torch.ones_like(b_inp, dtype=torch.bool)
                b_dict = {
                    "aa_tokens": b_inp,
                    "lengths": torch.full((len(ps),), seq_len, dtype=torch.long, device=device),
                    "condition_active": torch.zeros((len(ps),), dtype=torch.bool, device=device),
                }
                with autocast_ctx:
                    lg = forward_logits_fn(b_inp, b_val, b_dict)
                lp = F.log_softmax(lg.float(), dim=-1).cpu().numpy()
                for r_i, p_val in enumerate(ps):
                    pos_to_lp[int(p_val)] = lp[r_i, int(p_val)]

            scores = np.zeros((n_mut,), dtype=np.float64)
            for m_i in range(n_mut):
                p_val = int(mut_pos[w, m_i])
                alt = int(mut_aa[w, m_i])
                orig = int(wt_arr[w, p_val])
                # Note: higher ddG_true = destabilizing (higher energy E_mut - E_wt), so -delta_ll correlates positively with -ddG or we report spearman(-delta_ll, ddg_true) AND abs!
                # Follow MegaScale convention in supply_demand/evaluation.py: score = log P(mut) - log P(wt), report spearman(score, -ddg_true) = stability correlation!
                scores[m_i] = float(pos_to_lp[p_val][alt] - pos_to_lp[p_val][orig])
            local_rhos.append((w, float(_safe_spearman(scores, -ddg_true[w]))))
        else:
            # Exact causal AR whole-sequence log-likelihood difference
            prep_wt = prepare_ar_batch(wt_t, len_t)
            with autocast_ctx:
                lg_wt = forward_logits_fn(prep_wt.input_ids, val_t, dummy_b)
            ll_wt = float(
                -F.cross_entropy(lg_wt.float().transpose(1, 2), prep_wt.targets, reduction="sum").item()
            )
            mut_seqs = np.repeat(wt_arr[w : w + 1], n_mut, axis=0)
            for m_i in range(n_mut):
                mut_seqs[m_i, int(mut_pos[w, m_i])] = int(mut_aa[w, m_i])
            scores = np.zeros((n_mut,), dtype=np.float64)
            chunk = 32
            for s in range(0, n_mut, chunk):
                e = min(n_mut, s + chunk)
                m_t = torch.from_numpy(mut_seqs[s:e]).to(device=device, dtype=torch.long)
                l_t = torch.full((e - s,), seq_len, dtype=torch.long, device=device)
                prep_m = prepare_ar_batch(m_t, l_t)
                b_d = {
                    "aa_tokens": m_t,
                    "lengths": l_t,
                    "condition_active": torch.zeros((e - s,), dtype=torch.bool, device=device),
                }
                with autocast_ctx:
                    lg_m = forward_logits_fn(prep_m.input_ids, prep_m.attention_mask, b_d)
                ce_m = F.cross_entropy(lg_m.float().transpose(1, 2), prep_m.targets, reduction="none").sum(dim=-1)
                scores[s:e] = (-ce_m).cpu().numpy() - ll_wt
            local_rhos.append((w, float(_safe_spearman(scores, -ddg_true[w]))))

    gathered_rhos = gather_indexed_objects(local_rhos, is_distributed=ctx.is_distributed)
    rhos = [float(r_val) for _w, r_val in gathered_rhos]
    return {
        "n_wt": int(n_wt),
        "n_mutations_total": int(n_wt * n_mut),
        "mean_spearman_rho": float(np.mean(rhos)) if rhos else 0.0,
        "median_spearman_rho": float(np.median(rhos)) if rhos else 0.0,
    }


def _closed_form_ridge_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    is_binary: bool = False,
    n_folds: int = 5,
    lambdas: Sequence[float] = RIDGE_LAMBDAS,
) -> dict[str, float]:
    """Fast closed-form eigenspace Ridge with group-disjoint 5-fold CV."""
    Xf = np.asarray(X, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    n, p = Xf.shape
    if n < 10 or p < 1:
        return {"r2": 0.0, "spearman": 0.0, "auroc": 0.5}

    u_groups = np.unique(groups)
    eff_folds = min(int(n_folds), int(u_groups.size))
    if eff_folds < 2:
        fold_ids = np.arange(n) % 2
        eff_folds = 2
    else:
        g_to_f = {int(g): idx % eff_folds for idx, g in enumerate(u_groups)}
        fold_ids = np.asarray([g_to_f[int(g)] for g in groups], dtype=np.int64)

    oof_preds = np.zeros((len(lambdas), n), dtype=np.float64)
    for f in range(eff_folds):
        te = fold_ids == f
        tr = ~te
        if int(tr.sum()) < 2 or int(te.sum()) < 1:
            continue
        X_tr = Xf[tr]
        y_tr = yf[tr]
        mu_x = X_tr.mean(axis=0, keepdims=True)
        sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        Z_tr = (X_tr - mu_x) / sd_x
        Z_te = (Xf[te] - mu_x) / sd_x
        mu_y = float(y_tr.mean())
        yc = y_tr - mu_y

        gram = Z_tr.T @ Z_tr
        rhs = Z_tr.T @ yc
        eigvals, eigvecs = np.linalg.eigh(gram)
        eigvals = np.maximum(eigvals, 0.0)
        proj_rhs = eigvecs.T @ rhs
        for l_idx, lam in enumerate(lambdas):
            w = eigvecs @ (proj_rhs / (eigvals + float(lam)))
            oof_preds[l_idx, te] = Z_te @ w + mu_y

    if is_binary:
        best_auc = max(_safe_auroc(yf.astype(np.int64), oof_preds[k]) for k in range(len(lambdas)))
        return {"auroc": float(best_auc)}

    best_k = int(np.argmax([_safe_r2(yf, oof_preds[k]) for k in range(len(lambdas))]))
    return {
        "r2": _safe_r2(yf, oof_preds[best_k]),
        "spearman": _safe_spearman(yf, oof_preds[best_k]),
    }


def _closed_form_multiclass_ridge_acc(
    X: np.ndarray,
    y_cls: np.ndarray,
    groups: np.ndarray,
    *,
    n_folds: int = 5,
    lam: float = 10.0,
) -> float:
    """Group-disjoint closed-form multi-output Ridge classifier accuracy for 1/2/3-hop circuit probes."""
    Xf = np.asarray(X, dtype=np.float64)
    yi = np.asarray(y_cls, dtype=np.int64)
    classes = np.unique(yi)
    n_cls = int(classes.max()) + 1 if classes.size > 0 else 2
    if Xf.shape[0] < 10 or classes.size < 2:
        return 0.0
    Y_oh = np.eye(n_cls, dtype=np.float64)[np.clip(yi, 0, n_cls - 1)]

    u_groups = np.unique(groups)
    eff_folds = min(int(n_folds), max(2, int(u_groups.size)))
    g_to_f = {int(g): idx % eff_folds for idx, g in enumerate(u_groups)}
    fold_ids = (
        np.asarray([g_to_f[int(g)] for g in groups], dtype=np.int64)
        if u_groups.size >= 2
        else (np.arange(Xf.shape[0]) % 2)
    )

    preds = np.zeros_like(yi)
    for f in range(eff_folds):
        te = fold_ids == f
        tr = ~te
        if int(tr.sum()) < 2 or int(te.sum()) < 1:
            continue
        mu_x = Xf[tr].mean(axis=0, keepdims=True)
        sd_x = np.maximum(Xf[tr].std(axis=0, keepdims=True), 1e-6)
        Z_tr = (Xf[tr] - mu_x) / sd_x
        Z_te = (Xf[te] - mu_x) / sd_x
        gram = Z_tr.T @ Z_tr + float(lam) * np.eye(Z_tr.shape[1], dtype=np.float64)
        W = np.linalg.solve(gram, Z_tr.T @ Y_oh[tr])
        preds[te] = np.argmax(Z_te @ W, axis=-1)
    return float((preds == yi).mean())


@torch.no_grad()
def evaluate_layerwise_ridge_probes(
    hidden_extractor_fn: Callable[[torch.Tensor, torch.Tensor], list[torch.Tensor]],
    split: MultiTrackSplitData,
    *,
    objective: str,
    eval_suite: Any = None,
    max_probe_seqs: int = 128,
    max_contact_pairs_per_seq: int = 64,
    batch_size: int = 32,
    precision: str = "bf16",
    device: torch.device,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Run closed-form Ridge probes across all layers (burial R^2, long-range contacts AUROC, 1/2/3-hop)."""
    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    canon = canonicalize_objective(objective)
    autocast_ctx = _eval_autocast(device, precision)

    if eval_suite is not None and hasattr(eval_suite, "run_layerwise_probes"):
        n_use_s = min(int(max_probe_seqs), split.n_sequences)
        idx_s = (
            np.linspace(0, split.n_sequences - 1, n_use_s, dtype=np.int64)
            if split.n_sequences > n_use_s
            else np.arange(n_use_s, dtype=np.int64)
        )
        canon_s = build_canonical_batches(n_use_s, batch_size=batch_size, order_idx=idx_s)
        my_s = stripe_canonical_batches(canon_s, rank=ctx.rank, world_size=ctx.world_size)
        seq_w = int(split.aa_tokens.shape[1])

        local_hs_s: list[tuple[int, list[np.ndarray]]] = []
        for cb in my_s:
            b_idx = cb.indices
            batch = split.collate_indices(b_idx, device=device, pad_to_multiple=8)
            tokens = batch["aa_tokens"]
            lengths = batch["lengths"]
            pos = torch.arange(tokens.shape[1], device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < lengths.unsqueeze(1)
            inp = prepare_ar_batch(tokens, lengths).input_ids if canon == "ar" else tokens
            with autocast_ctx:
                hs = hidden_extractor_fn(inp, valid)
            local_hs_s.append((cb.batch_idx, [h_t[:, :seq_w].float().cpu().numpy() for h_t in hs]))

        gathered_hs_s = gather_indexed_objects(local_hs_s, is_distributed=ctx.is_distributed)
        n_layers_s = len(gathered_hs_s[0][1])
        hs_4d = np.stack(
            [np.concatenate([b_layers[l_i] for _bi, b_layers in gathered_hs_s], axis=0) for l_i in range(n_layers_s)],
            axis=0,
        )

        masked_hop_hs: list[np.ndarray] | None = None
        suite_bundle = getattr(eval_suite, "bundle", None)
        if isinstance(suite_bundle, Mapping) and "multihop_chords" in suite_bundle:
            chords_s1 = np.asarray(suite_bundle["multihop_chords"], dtype=np.int64)
            if canon == "ar":
                # In prepare_ar_batch, input_ids[:, pos_k] already holds s_{pos_k - 1} (causal slot before s_{pos_k})
                masked_hop_hs = [hs_4d[:, :, chords_s1[:, hk + 1], :] for hk in (0, 1, 2)]
            else:
                masked_hop_hs = []
                for hk in (0, 1, 2):
                    pos_k_t = torch.from_numpy(chords_s1[:, hk + 1]).to(device=device, dtype=torch.long)
                    local_mh: list[tuple[int, list[np.ndarray]]] = []
                    for cb in my_s:
                        b_idx = cb.indices
                        batch = split.collate_indices(b_idx, device=device, pad_to_multiple=8)
                        tokens = batch["aa_tokens"]
                        lengths = batch["lengths"]
                        pos = torch.arange(tokens.shape[1], device=device, dtype=torch.long).unsqueeze(0)
                        valid = pos < lengths.unsqueeze(1)
                        inp_m = tokens.clone()
                        inp_m[:, pos_k_t] = MASK_TOKEN_ID
                        with autocast_ctx:
                            hs_m = hidden_extractor_fn(inp_m, valid)
                        local_mh.append((cb.batch_idx, [h_t[:, pos_k_t, :].float().cpu().numpy() for h_t in hs_m]))
                    gathered_mh = gather_indexed_objects(local_mh, is_distributed=ctx.is_distributed)
                    n_l_mh = len(gathered_mh[0][1])
                    masked_hop_hs.append(
                        np.stack(
                            [
                                np.concatenate([b_layers[l_i] for _bi, b_layers in gathered_mh], axis=0)
                                for l_i in range(n_l_mh)
                            ],
                            axis=0,
                        )
                    )

        out_suite: dict[str, Any] | None = None
        if ctx.is_rank0:
            try:
                suite_call_kw: dict[str, Any] = {
                    "split": "unseen_family",
                    "max_sequences": int(split.n_sequences),
                    "sequence_indices": idx_s,
                }
                if masked_hop_hs is not None:
                    suite_call_kw["masked_hop_hidden_states"] = masked_hop_hs
                res_suite = eval_suite.run_layerwise_probes(hs_4d, **suite_call_kw)
            except TypeError:
                res_suite = eval_suite.run_layerwise_probes(hs_4d, split="unseen_family")
            if isinstance(res_suite, Mapping):
                out_suite = {"applicable": True, **dict(res_suite)}
            elif isinstance(res_suite, Sequence) and len(res_suite) > 0:
                per_layer_list = [dict(r) for r in res_suite]
                out_s1: dict[str, Any] = {
                    "applicable": True,
                    "n_layers": len(per_layer_list),
                    "per_layer": per_layer_list,
                    "best_burial_r2": max(float(r.get("burial_r2", float("nan"))) for r in per_layer_list),
                    "last_burial_r2": float(per_layer_list[-1].get("burial_r2", float("nan"))),
                    "best_contact_auroc": max(float(r.get("long_range_contact_auroc", float("nan"))) for r in per_layer_list),
                    "last_contact_auroc": float(per_layer_list[-1].get("long_range_contact_auroc", float("nan"))),
                    "best_hop3_acc": max(float(r.get("hop3_acc", float("nan"))) for r in per_layer_list),
                    "last_hop3_acc": float(per_layer_list[-1].get("hop3_acc", float("nan"))),
                }
                if "masked_hop3_acc" in per_layer_list[0]:
                    mmh_dict: dict[str, Any] = {}
                    for hk_lbl, col in (("1_hop", "masked_hop1_acc"), ("2_hop", "masked_hop2_acc"), ("3_hop", "masked_hop3_acc")):
                        if col in per_layer_list[0]:
                            vals_m = [float(r[col]) for r in per_layer_list]
                            mmh_dict[hk_lbl] = {
                                "accuracy_by_layer": vals_m,
                                "emb": float(vals_m[0]),
                                "peak": float(max(vals_m)),
                                "final": float(vals_m[-1]),
                                "random_baseline": 0.25,
                            }
                    out_s1["masked_multihop"] = mmh_dict
                    out_s1["emb_masked_hop3_acc"] = float(per_layer_list[0]["masked_hop3_acc"])
                    out_s1["best_masked_hop3_acc"] = max(float(r["masked_hop3_acc"]) for r in per_layer_list)
                    out_s1["last_masked_hop3_acc"] = float(per_layer_list[-1]["masked_hop3_acc"])
                out_suite = out_s1
        out_suite = broadcast_object_from_rank0(out_suite, is_distributed=ctx.is_distributed)
        if out_suite is not None:
            return out_suite

    has_burial = split.burial_targets is not None
    has_contacts = split.contact_maps is not None
    has_multihop = split.multihop_targets is not None
    if not (has_burial or has_contacts or has_multihop):
        return {"applicable": False}
    n_use = min(int(max_probe_seqs), split.n_sequences)
    idx_all = np.arange(n_use, dtype=np.int64)
    canon_p = build_canonical_batches(n_use, batch_size=batch_size, order_idx=idx_all)
    my_p = stripe_canonical_batches(canon_p, rank=ctx.rank, world_size=ctx.world_size)

    local_batch_hs: list[tuple[int, tuple[np.ndarray, np.ndarray, list[np.ndarray]]]] = []
    for cb in my_p:
        b_idx = cb.indices
        batch = split.collate_indices(b_idx, device=device, pad_to_multiple=8)
        tokens = batch["aa_tokens"]
        lengths = batch["lengths"]
        pos = torch.arange(tokens.shape[1], device=device, dtype=torch.long).unsqueeze(0)
        valid = pos < lengths.unsqueeze(1)
        inp = prepare_ar_batch(tokens, lengths).input_ids if canon == "ar" else tokens

        with autocast_ctx:
            hs = hidden_extractor_fn(inp, valid)
        hs_cpu = [h.float().cpu().numpy() for h in hs]
        lens_cpu = lengths.cpu().numpy().astype(np.int64)
        local_batch_hs.append((cb.batch_idx, (b_idx, lens_cpu, hs_cpu)))

    gathered_batch_hs = gather_indexed_objects(local_batch_hs, is_distributed=ctx.is_distributed)
    summary_out: dict[str, Any] | None = None
    if ctx.is_rank0:
        layer_feats: list[list[np.ndarray]] = []
        seq_groups: list[np.ndarray] = []
        burial_y: list[np.ndarray] = []
        hop_y: dict[str, list[np.ndarray]] = {"hop1": [], "hop2": [], "hop3": []}

        # Contact pair sampling indices per sequence
        rng = np.random.default_rng(20261129)
        contact_pair_specs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

        for _b_i, (b_idx, lens_cpu, hs_cpu) in gathered_batch_hs:
            if not layer_feats:
                layer_feats = [[] for _ in range(len(hs_cpu))]
            for r_local, g_i in enumerate(b_idx.tolist()):
                L = int(lens_cpu[r_local])
                fam_g = int(split.family_ids[g_i]) if split.family_ids is not None else int(g_i)
                for l_idx in range(len(hs_cpu)):
                    layer_feats[l_idx].append(hs_cpu[l_idx][r_local, :L])
                seq_groups.append(np.full((L,), fam_g, dtype=np.int64))
                if has_burial and split.burial_targets is not None:
                    burial_y.append(split.burial_targets[g_i, :L])
                if has_multihop and split.multihop_targets is not None:
                    for hk in ("hop1", "hop2", "hop3"):
                        if hk in split.multihop_targets:
                            hop_y[hk].append(split.multihop_targets[hk][g_i, :L])
                if has_contacts and split.contact_maps is not None and split.contact_maps.ndim == 3:
                    cmap = split.contact_maps[g_i, :L, :L]
                    ii, jj = np.indices((L, L))
                    sep = (jj - ii) >= min(24, max(6, L // 3))
                    pos_pairs = np.argwhere(sep & (cmap > 0))
                    neg_pairs = np.argwhere(sep & (cmap == 0))
                    if len(pos_pairs) >= 2 and len(neg_pairs) >= 2:
                        k_half = max(2, int(max_contact_pairs_per_seq) // 2)
                        p_sel = pos_pairs[rng.choice(len(pos_pairs), size=min(k_half, len(pos_pairs)), replace=False)]
                        n_sel = neg_pairs[rng.choice(len(neg_pairs), size=min(k_half, len(neg_pairs)), replace=False)]
                        pairs = np.concatenate([p_sel, n_sel], axis=0)
                        labels = np.concatenate(
                            [np.ones(len(p_sel), dtype=np.int64), np.zeros(len(n_sel), dtype=np.int64)]
                        )
                        contact_pair_specs.append((len(seq_groups) - 1, pairs[:, 0], pairs[:, 1], labels))

        n_layers_tot = len(layer_feats)
        grp_flat = np.concatenate(seq_groups, axis=0)
        per_layer: list[dict[str, Any]] = []

        y_bur = np.concatenate(burial_y, axis=0) if burial_y else None
        y_hops = {hk: np.concatenate(vals, axis=0) for hk, vals in hop_y.items() if vals}

        for l_idx in range(n_layers_tot):
            X_res = np.concatenate(layer_feats[l_idx], axis=0)
            # Subsample residue rows to <= 8192 for rapid closed-form eigendecomposition
            if X_res.shape[0] > 8192:
                r_sub = np.linspace(0, X_res.shape[0] - 1, 8192, dtype=np.int64)
            else:
                r_sub = np.arange(X_res.shape[0], dtype=np.int64)

            row_info: dict[str, Any] = {"layer_index": int(l_idx)}
            if y_bur is not None:
                b_res = _closed_form_ridge_cv(X_res[r_sub], y_bur[r_sub], grp_flat[r_sub], is_binary=False)
                row_info["burial_r2"] = round(b_res["r2"], 5)
                row_info["burial_spearman"] = round(b_res["spearman"], 5)

            for hk, yh in y_hops.items():
                acc = _closed_form_multiclass_ridge_acc(X_res[r_sub], yh[r_sub], grp_flat[r_sub])
                row_info[f"{hk}_acc"] = round(acc, 5)

            if contact_pair_specs:
                pair_x: list[np.ndarray] = []
                pair_y: list[np.ndarray] = []
                pair_g: list[np.ndarray] = []
                for seq_slot, pi, pj, plab in contact_pair_specs:
                    h_seq = layer_feats[l_idx][seq_slot]
                    hi, hj = h_seq[pi], h_seq[pj]
                    pf = np.concatenate([hi * hj, np.abs(hi - hj)], axis=-1)
                    pair_x.append(pf)
                    pair_y.append(plab)
                    pair_g.append(np.full((len(plab),), int(seq_groups[seq_slot][0]), dtype=np.int64))
                c_res = _closed_form_ridge_cv(
                    np.concatenate(pair_x, axis=0),
                    np.concatenate(pair_y, axis=0),
                    np.concatenate(pair_g, axis=0),
                    is_binary=True,
                )
                row_info["long_range_contact_auroc"] = round(c_res["auroc"], 5)

            per_layer.append(row_info)

        summary: dict[str, Any] = {"applicable": True, "n_layers": n_layers_tot, "layers": per_layer}
        if per_layer and "burial_r2" in per_layer[0]:
            vals = [float(r["burial_r2"]) for r in per_layer]
            summary["peak_burial_r2"] = max(vals)
            summary["final_burial_r2"] = vals[-1]
            summary["burial_topdown_erasure_drop"] = round(max(vals) - vals[-1], 5)
        if per_layer and "long_range_contact_auroc" in per_layer[0]:
            cvals = [float(r["long_range_contact_auroc"]) for r in per_layer]
            summary["peak_contact_auroc"] = max(cvals)
            summary["final_contact_auroc"] = cvals[-1]
            summary["contact_topdown_erasure_drop"] = round(max(cvals) - cvals[-1], 5)
        if per_layer and "hop3_acc" in per_layer[0]:
            h3 = [float(r["hop3_acc"]) for r in per_layer]
            summary["peak_hop3_acc"] = max(h3)
            summary["final_hop3_acc"] = h3[-1]
        summary_out = summary

    res_bcast = broadcast_object_from_rank0(summary_out, is_distributed=ctx.is_distributed)
    assert isinstance(res_bcast, dict)
    return res_bcast


__all__ = [
    "DualPoolBenchmarkBundle",
    "MultiTrackSplitData",
    "RIDGE_LAMBDAS",
    "build_mini_synthetic_gt_bundle_in_memory",
    "build_pure_random_multitrack_bundle",
    "compute_three_tier_summary",
    "evaluate_aa20_split_generic",
    "evaluate_cross_mask_ood_suite",
    "evaluate_layerwise_ridge_probes",
    "evaluate_star_output_chain_rule",
    "evaluate_subword_vocab_arm_split",
    "evaluate_synthetic_ddg_zero_shot",
    "fit_write_dynamics_trajectory",
    "load_synthetic_gt_pool_bundle",
]
