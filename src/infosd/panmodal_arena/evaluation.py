"""Zero-stall multi-GPU DDP parallel evaluation suite for the Pan-Modal Architecture Arena.

Implements 100% all-rank parallel evaluation built on `src.infosd.distributed_eval`:
  1. Pure-Random Calibration Track (`pure_random_multitrack`):
     Exact `H_train(E)`, smooth Hill saturation curve fit `c(E) = c_inf * E^gamma / (E_50^gamma + E^gamma)`,
     asymptotic `c_inf_per_p_total` (`bits/param`), and `5%` takeoff `E_mem`.
  2. 100M Multimodal Synthetic Arena Track (`synthetic_gt_100m`):
     - Pure-Sequence Mode (`B_ext = 0`): 3-tier holdouts (`train_eval`, `unseen_homolog`, `unseen_fold`),
       distributed golden-section `H_unseen_fold_cal`, `Delta_cal`, `delta_h_shared_cal`, `delta_h_family`,
       `delta_h_individual`, `E_gen` (`90%` of peak `delta_h_shared_cal`), `W = E_mem / E_gen`, plus MDM calibration.
     - Conditioned Mode (`3D` / `Homolog` / `Joint`): `H_cond_cal`, `b_ext_3d_cal = H_pure_cal - H_3d_cal`,
       `b_ext_vs_shuffled_3d`, `b_ext_homolog_cal`, `b_ext_vs_shuffled_homolog`, `b_ext_joint_cal`.
     - Downstream & Depth Erasure: Zero-shot `ddG` Spearman (`seen_family` & `unseen_family`),
       `|i-j| >= 24` unseen-fold contact `AUROC` & `P@L` (linear-probe & zero-shot),
       layerwise `burial R^2` across `stem / loop1 / loop2 / final` (`peak_burial_r2`, `final_burial_r2`,
       `erasure_drop`), 3-hop circuit probe accuracy, and 16-step Euler Flow Matching 3D pairwise-distance
       reconstruction `R^2` & Kabsch RMSD on held-out `unseen_family`.
  3. Natural Pan-Modal Subsets (`M in {500, 1000, 2000}` via `NaturalBundle`):
     3-tier holdout calibration, `b_ext_3d_cal` / `b_ext_homolog_cal`, MegaScale `ddG`, unseen-fold
     contacts `AUROC` & `P@L`, layerwise `burial R^2` erasure, and 16-step Euler Flow 3D reconstruction.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import contextlib
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.notation import normalize_infosd_record
from ..distributed_eval import (
    all_reduce_sum_f64,
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
    gather_indexed_objects,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..multimodal.data import compute_backbone_geom_features, discretize_local_3di_fallback, encode_3di_sequence
from ..supply_demand.corpus import NaturalBundle
from ..supply_demand.objectives import PackedSequenceStore, encode_aa_sequence
from ..synthetic_pool.dataset import PureRandomMultiTrackDataset, SyntheticPoolStore, SyntheticSliceView
from ..synthetic_pool.evaluation import (
    SyntheticEvalSuite,
    binary_auroc,
    pearson_corr,
    spearman_corr,
)
from .models import PanModalArenaModel, SE3FlashFlowHead, count_arena_parameters
from .spec import (
    AA_TO_ID,
    DEFAULT_HOMOLOG_K,
    LN2,
    LOG2_20,
    MASK_AA_ID,
    ONLINE_DELTA_CAL_GUARDRAIL,
    PAD_AA_ID,
    VOCAB_AA,
)


def unwrap_arena_model(model: nn.Module) -> PanModalArenaModel:
    """Unwrap `DDP` / `torch.compile` wrapper to access `PanModalArenaModel`."""
    cur: Any = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        cur = getattr(cur, "module", getattr(cur, "_orig_mod", cur))
    if not isinstance(cur, PanModalArenaModel):
        raise TypeError(f"Expected PanModalArenaModel, got {type(cur).__name__}")
    return cur


def _eval_autocast(device: torch.device, precision: str) -> Any:
    if precision == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _lcp_len_bytes(a: bytes, i: int, b: bytes, j: int) -> int:
    """Fast longest-common-prefix length between `a[i:]` and `b[j:]`."""
    rem = min(len(a) - i, len(b) - j)
    if rem <= 0:
        return 0
    if a[i : i + rem] == b[j : j + rem]:
        return rem
    off = 0
    while off + 64 <= rem and a[i + off : i + off + 64] == b[j + off : j + off + 64]:
        off += 64
    while off < rem and a[i + off] == b[j + off]:
        off += 1
    return off


def _within_edit_distance_bytes(s1: bytes, s2: bytes, max_edits: int) -> bool:
    """Return True iff Levenshtein edit distance `d(s1, s2) <= max_edits` (`O(max_edits^2)` wavefront)."""
    n = len(s1)
    m = len(s2)
    if max_edits < 0 or abs(n - m) > max_edits:
        return False
    i0 = _lcp_len_bytes(s1, 0, s2, 0)
    if i0 == n and i0 == m:
        return True
    v: dict[int, int] = {0: i0}
    for d in range(1, max_edits + 1):
        next_v: dict[int, int] = {}
        for k in range(-d, d + 1):
            cand_del = (v[k + 1] + 1) if (k + 1) in v else -1
            cand_ins = v[k - 1] if (k - 1) in v else -1
            cand_sub = (v[k] + 1) if k in v else -1
            best_i = max(cand_del, cand_ins, cand_sub)
            best_j = best_i + k
            if 0 <= best_i <= n and 0 <= best_j <= m:
                ext = _lcp_len_bytes(s1, best_i, s2, best_j)
                reach_i = best_i + ext
                reach_j = best_j + ext
                if reach_i == n and reach_j == m:
                    return True
                next_v[k] = reach_i
        v = next_v
    return False


def _strip_pad_tokens_1d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.int64).reshape(-1)
    if a.size == 0:
        return a
    valid = (a >= 0) & (a < VOCAB_AA)
    return a[valid] if not bool(np.all(valid)) else a


def is_near_identical_homolog_tokens(
    query_tokens: np.ndarray,
    cand_tokens: np.ndarray,
    *,
    min_len_ratio: float = 0.98,
    max_identity: float = 0.99,
) -> bool:
    """Return True if `cand_tokens` leaks `query_tokens` via exact match, substring, or `>=99%` identity.

    Excludes:
      1. Exact match (`query == cand`),
      2. Exact substring containment with length ratio `min(L_q, L_c) / max(L_q, L_c) >= 0.98`,
      3. Same/similar-length (`min/max >= 0.98`) ungapped or gapped pairwise sequence identity `>= 0.99`.
    """
    q = _strip_pad_tokens_1d(query_tokens)
    c = _strip_pad_tokens_1d(cand_tokens)
    lq = int(q.size)
    lc = int(c.size)
    if lq == 0 or lc == 0:
        return lq == lc
    if lq == lc and np.array_equal(q, c):
        return True
    ls = min(lq, lc)
    ll = max(lq, lc)
    if float(ls) / float(ll) < float(min_len_ratio) - 1e-12:
        return False

    short_s, long_s = (q, c) if lq <= lc else (c, q)
    delta = ll - ls
    for off in range(delta + 1):
        matches = int(np.count_nonzero(long_s[off : off + ls] == short_s))
        if matches == ls:
            return True
        if (float(matches) / float(ls)) >= float(max_identity) - 1e-12:
            return True

    max_global_edits = int(math.floor((1.0 - float(max_identity)) * float(ll) + 1e-9))
    if delta <= max_global_edits and max_global_edits > 0:
        b_short = short_s.astype(np.uint8).tobytes()
        b_long = long_s.astype(np.uint8).tobytes()
        if _within_edit_distance_bytes(b_short, b_long, max_global_edits):
            return True
    return False


def is_near_identical_homolog_sequence(
    query_seq: str,
    cand_seq: str,
    *,
    min_len_ratio: float = 0.98,
    max_identity: float = 0.99,
) -> bool:
    """String convenience wrapper around `is_near_identical_homolog_tokens`."""
    q_str = query_seq.strip().upper()
    c_str = cand_seq.strip().upper()
    if q_str == c_str:
        return True
    if not q_str or not c_str:
        return False
    q_tok = np.frombuffer(q_str.encode("ascii", errors="replace"), dtype=np.uint8)
    c_tok = np.frombuffer(c_str.encode("ascii", errors="replace"), dtype=np.uint8)
    lq = int(q_tok.size)
    lc = int(c_tok.size)
    ls = min(lq, lc)
    ll = max(lq, lc)
    if float(ls) / float(ll) < float(min_len_ratio) - 1e-12:
        return False
    short_s, long_s = (q_tok, c_tok) if lq <= lc else (c_tok, q_tok)
    delta = ll - ls
    for off in range(delta + 1):
        matches = int(np.count_nonzero(long_s[off : off + ls] == short_s))
        if matches == ls or (float(matches) / float(ls)) >= float(max_identity) - 1e-12:
            return True
    max_global_edits = int(math.floor((1.0 - float(max_identity)) * float(ll) + 1e-9))
    if delta <= max_global_edits and max_global_edits > 0:
        if _within_edit_distance_bytes(short_s.tobytes(), long_s.tobytes(), max_global_edits):
            return True
    return False


def normalize_megascale_stratum(raw_stratum: str) -> str:
    """Normalize MegaScale stratum/category labels onto canonical `S3.4` stratum names."""
    s = str(raw_stratum or "").strip().lower()
    if s in ("seen_pool_natural", "seen", "seen_fold", "seen_pool", "seen_family"):
        return "seen_pool_natural"
    if s in ("unseen_fold_natural", "unseen_fold", "unseen", "unseen_family"):
        return "unseen_fold_natural"
    if s in ("de_novo_design", "de_novo", "denovo", "denovo_design"):
        return "de_novo_design"
    if s == "design_with_uniref_hit":
        return "design_with_uniref_hit"
    return str(raw_stratum or "unknown").strip() or "unknown"


def parse_megascale_wt_entries(
    ms_doc: Mapping[str, Any] | None,
    *,
    max_seq_len: int | None = None,
    min_variants: int = 3,
) -> list[dict[str, Any]]:
    """Parse canonical MegaScale `"domains"` (412 WTs) or non-empty synthetic test `"targets"` fallback.

    Enforces strict fail-fast semantics: if `ms_doc` is provided (non-None) yet contains zero valid
    wild-type entries with `>= min_variants` canonical AA20 single-site variants, immediately raises
    `RuntimeError` rather than silently returning empty/zero scores.

    Variant target convention matches `S3.4` (`evaluate_megascale_ddg` & `probes.py`):
    `stability_target` (`v[3]`) is physical folding stability (higher = more stable), scored against
    signed `log P(mut) - log P(wt)` without `abs(...)`. For `kind == "synthetic_gt_hetero"` domains,
    if `target_sign_convention` (domain-level or top-level) is `"stability_positive_neg_delta_e"`,
    `+float(raw_y)` is used directly; if a legacy `synthetic_gt_hetero` bundle lacks that sign
    convention (exported as destabilizing-positive `+Delta E_total`), `-float(raw_y)` is applied
    explicitly on load to convert to physical stability (`-Delta E_total`).
    """
    if ms_doc is None:
        return []
    if not isinstance(ms_doc, Mapping) or len(ms_doc) == 0:
        raise RuntimeError("MegaScale payload is present on disk but empty or not a JSON object.")

    doc_sign = str(ms_doc.get("target_sign_convention") or "").strip()
    raw_domains = ms_doc.get("domains")
    raw_targets = ms_doc.get("targets")
    use_domains_schema = isinstance(raw_domains, Sequence) and len(raw_domains) > 0
    use_targets_fallback = (not use_domains_schema) and isinstance(raw_targets, Sequence) and len(raw_targets) > 0

    if not use_domains_schema and not use_targets_fallback:
        raise RuntimeError(
            f"MegaScale payload has no non-empty 'domains' (or synthetic 'targets' fallback); "
            f"keys={sorted(str(k) for k in ms_doc.keys())}"
        )

    source_list = list(raw_domains) if use_domains_schema else list(raw_targets)  # type: ignore[arg-type]
    parsed_entries: list[dict[str, Any]] = []

    for idx, rec in enumerate(source_list):
        if not isinstance(rec, Mapping):
            continue
        wt_seq = str(rec.get("wildtype") or rec.get("wt_sequence") or rec.get("sequence") or "").strip().upper()
        if not wt_seq:
            continue
        if any(ch not in AA_TO_ID for ch in wt_seq):
            continue
        ln_w = len(wt_seq)
        if max_seq_len is not None and ln_w > int(max_seq_len):
            continue

        wt_name = str(rec.get("wt_name") or rec.get("target_id") or f"wt_{idx:04d}")
        raw_cat = str(rec.get("stratum") or rec.get("category") or rec.get("split") or "unknown")
        stratum = normalize_megascale_stratum(raw_cat)
        cath_tops = rec.get("cath_topologies")
        cath_h = str(
            rec.get("cath_h")
            or (cath_tops[0] if isinstance(cath_tops, Sequence) and not isinstance(cath_tops, str) and len(cath_tops) > 0 else "")
        )
        dom_kind = str(rec.get("kind") or "").strip()
        raw_dom_sign = rec.get("target_sign_convention")
        dom_sign = str(raw_dom_sign if raw_dom_sign is not None else doc_sign).strip()
        negate_legacy_hetero = (
            dom_kind == "synthetic_gt_hetero"
            and dom_sign != "stability_positive_neg_delta_e"
        )

        raw_vars = rec.get("variants") if rec.get("variants") is not None else rec.get("mutations")
        if not isinstance(raw_vars, Sequence):
            continue

        variants: list[tuple[int, str, str, float]] = []
        for item in raw_vars:
            if isinstance(item, (list, tuple)) and len(item) >= 4:
                p0 = int(item[0])
                w_ch = str(item[1]).strip().upper()
                m_ch = str(item[2]).strip().upper()
                raw_y_val = float(item[3])
                y_val = -raw_y_val if negate_legacy_hetero else raw_y_val
            elif isinstance(item, Mapping):
                if "pos0" in item:
                    p0 = int(item["pos0"])
                else:
                    pos_1 = int(item.get("pos", item.get("position", 0)))
                    if pos_1 < 1:
                        continue
                    p0 = pos_1 - 1
                w_ch = str(
                    item.get("wt_aa")
                    or item.get("from_aa")
                    or (wt_seq[p0] if 0 <= p0 < ln_w else "")
                ).strip().upper()
                m_ch = str(item.get("mut_aa") or item.get("to_aa") or "").strip().upper()
                raw_y = (
                    item["stability"]
                    if "stability" in item
                    else item.get("ddg", item.get("score"))
                )
                if raw_y is None:
                    continue
                raw_y_val = float(raw_y)
                y_val = -raw_y_val if negate_legacy_hetero else raw_y_val
            else:
                continue

            if (
                0 <= p0 < ln_w
                and w_ch in AA_TO_ID
                and m_ch in AA_TO_ID
                and wt_seq[p0] == w_ch
                and math.isfinite(y_val)
            ):
                variants.append((p0, w_ch, m_ch, y_val))

        if len(variants) >= int(min_variants):
            parsed_entries.append(
                {
                    "wt_name": wt_name,
                    "wt_sequence": wt_seq,
                    "stratum": stratum,
                    "cath_h": cath_h,
                    "variants": variants,
                }
            )

    if not parsed_entries:
        raise RuntimeError(
            f"MegaScale payload contained {len(source_list)} raw records (schema="
            f"{'domains' if use_domains_schema else 'targets'}) but yielded 0 valid WT entries "
            f"(min_variants={min_variants}, max_seq_len={max_seq_len})."
        )
    return parsed_entries


def aggregate_megascale_spearman_rows(
    rows: Sequence[tuple[str, float]],
) -> dict[str, Any]:
    """Aggregate per-WT signed MegaScale Spearman correlations without `abs(...)` or missing-stratum imputation."""
    by_stratum: dict[str, list[float]] = defaultdict(list)
    all_rhos: list[float] = []
    for raw_st, rho in rows:
        val = float(rho)
        if not math.isfinite(val):
            continue
        st = normalize_megascale_stratum(raw_st)
        by_stratum[st].append(val)
        all_rhos.append(val)

    seen_rhos = by_stratum.get("seen_pool_natural", [])
    unseen_rhos = by_stratum.get("unseen_fold_natural", [])
    de_novo_rhos = by_stratum.get("de_novo_design", [])
    ood_rhos = unseen_rhos + de_novo_rhos

    stratum_summary = {
        st: {
            "n_domains": len(vals),
            "spearman_mean": float(np.mean(vals)),
        }
        for st, vals in sorted(by_stratum.items())
        if vals
    }
    return {
        "n_wt_targets": len(all_rhos),
        "ddg_seen_spearman": float(np.mean(seen_rhos)) if seen_rhos else None,
        "ddg_unseen_spearman": float(np.mean(unseen_rhos)) if unseen_rhos else None,
        "ddg_de_novo_spearman": float(np.mean(de_novo_rhos)) if de_novo_rhos else None,
        "ddg_ood_unseen_and_de_novo_spearman": float(np.mean(ood_rhos)) if ood_rhos else None,
        "ddg_overall_spearman": float(np.mean(all_rhos)) if all_rhos else None,
        "ddg_by_stratum": stratum_summary,
    }


class FamilyHomologBank:
    """Deterministic zero-leakage family/superfamily homolog retriever (`K=4`) + shuffled control."""

    def __init__(
        self,
        sequences: np.ndarray | PackedSequenceStore,
        group_keys: Sequence[Any],
        *,
        max_homologs: int = DEFAULT_HOMOLOG_K,
    ) -> None:
        self.sequences = sequences
        self.is_packed = isinstance(sequences, PackedSequenceStore)
        self.max_homologs = int(max_homologs)
        self.group_keys = [str(k) for k in group_keys]

        by_group: dict[str, list[int]] = defaultdict(list)
        for idx, gk in enumerate(self.group_keys):
            if gk:
                by_group[gk].append(idx)
        self.group_to_indices: dict[str, np.ndarray] = {
            gk: np.asarray(idxs, dtype=np.int64) for gk, idxs in by_group.items() if len(idxs) > 0
        }
        self.sorted_groups: list[str] = sorted(self.group_to_indices.keys())
        self.group_rank: dict[str, int] = {gk: i for i, gk in enumerate(self.sorted_groups)}

        # Precompute sequence lengths & 64-bit sequence fingerprints once for vectorized self/near-identity exclusion
        fp_rng = np.random.Generator(np.random.PCG64(0x5BD1E995))
        if not self.is_packed:
            assert isinstance(sequences, np.ndarray)
            seq_w = int(sequences.shape[1]) if sequences.ndim == 2 else 0
            self._fp_weights = fp_rng.integers(1, 1 << 30, size=max(1, seq_w), dtype=np.int64)
            if sequences.ndim == 2 and sequences.shape[0] > 0 and seq_w > 0:
                n_tot = int(sequences.shape[0])
                fps = np.empty(n_tot, dtype=np.int64)
                lens_arr = np.empty(n_tot, dtype=np.int64)
                w_vec = self._fp_weights[:seq_w]
                for s0 in range(0, n_tot, 16384):
                    s1 = min(n_tot, s0 + 16384)
                    chunk = np.asarray(sequences[s0:s1], dtype=np.int64)
                    valid_c = (chunk >= 0) & (chunk < VOCAB_AA)
                    lens_arr[s0:s1] = valid_c.sum(axis=1)
                    fps[s0:s1] = chunk @ w_vec + 1000003 * seq_w
                self._seq_fingerprints = fps
                self._seq_lengths = lens_arr
            else:
                self._seq_fingerprints = np.zeros(int(sequences.shape[0]), dtype=np.int64)
                self._seq_lengths = np.zeros(int(sequences.shape[0]), dtype=np.int64)
        else:
            assert isinstance(sequences, PackedSequenceStore)
            n_tot = int(sequences.n_sequences)
            max_l = max(1, int(sequences.lengths.max())) if n_tot > 0 else 1
            self._fp_weights = fp_rng.integers(1, 1 << 30, size=max_l, dtype=np.int64)
            fps = np.zeros(n_tot, dtype=np.int64)
            self._seq_lengths = np.asarray(sequences.lengths, dtype=np.int64)
            for idx in range(n_tot):
                s0 = int(sequences.offsets[idx])
                s1 = int(sequences.offsets[idx + 1])
                ln = max(0, min(max_l, s1 - s0))
                if ln > 0:
                    arr = np.asarray(sequences.tokens_flat[s0 : s0 + ln], dtype=np.int64)
                    fps[idx] = int(np.dot(arr, self._fp_weights[:ln])) + 1000003 * int(s1 - s0)
            self._seq_fingerprints = fps

    def _compute_query_fp(self, seq_1d: np.ndarray) -> int:
        ln = int(seq_1d.shape[0])
        take = min(ln, int(self._fp_weights.shape[0]))
        dot_v = int(np.dot(seq_1d[:take], self._fp_weights[:take])) if take > 0 else 0
        return dot_v + 1000003 * ln

    def _fetch_seq(self, idx: int) -> np.ndarray:
        if self.is_packed:
            assert isinstance(self.sequences, PackedSequenceStore)
            s0 = int(self.sequences.offsets[idx])
            s1 = int(self.sequences.offsets[idx + 1])
            return np.asarray(self.sequences.tokens_flat[s0:s1], dtype=np.int64)
        assert isinstance(self.sequences, np.ndarray)
        return np.asarray(self.sequences[idx], dtype=np.int64)

    def retrieve_batch(
        self,
        query_groups: Sequence[Any],
        *,
        padded_len: int,
        device: torch.device,
        exclude_bank_indices: Sequence[int | None] | None = None,
        exclude_sequences: np.ndarray | Sequence[np.ndarray] | None = None,
        canonical_item_ids: Sequence[int] | None = None,
        k_homologs: int | None = None,
        shuffled: bool = False,
        seed: int = 20261207,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(homolog_ids [B, K, padded_len], homolog_valid [B, K])`."""
        bsz = len(query_groups)
        k_use = int(k_homologs if k_homologs is not None else self.max_homologs)
        hom_buf = np.full((bsz, k_use, int(padded_len)), PAD_AA_ID, dtype=np.int64)
        hom_val = np.zeros((bsz, k_use), dtype=np.bool_)

        if not self.sorted_groups or k_use <= 0:
            return (
                torch.from_numpy(hom_buf).to(device=device, dtype=torch.long),
                torch.from_numpy(hom_val).to(device=device, dtype=torch.bool),
            )

        n_groups = len(self.sorted_groups)
        for b_i, raw_gk in enumerate(query_groups):
            gk = str(raw_gk)
            item_seed = int(canonical_item_ids[b_i]) if canonical_item_ids is not None else b_i
            if shuffled:
                if n_groups < 2:
                    continue
                if gk in self.group_rank:
                    alt_rank = (self.group_rank[gk] + max(1, n_groups // 2)) % n_groups
                else:
                    alt_rank = item_seed % n_groups
                target_gk = self.sorted_groups[alt_rank]
                excl = None
                excl_seq = None
            else:
                target_gk = gk
                excl = (
                    int(exclude_bank_indices[b_i])
                    if (exclude_bank_indices is not None and exclude_bank_indices[b_i] is not None)
                    else None
                )
                excl_seq = (
                    np.asarray(exclude_sequences[b_i], dtype=np.int64)
                    if exclude_sequences is not None
                    else None
                )

            pool = self.group_to_indices.get(target_gk)
            if pool is None or pool.size == 0:
                continue
            if excl is not None:
                cands = pool[pool != excl]
            else:
                cands = pool
            if excl_seq is not None and cands.size > 0:
                q_clean = _strip_pad_tokens_1d(excl_seq)
                lq = int(q_clean.size)
                if lq > 0:
                    cand_lens = self._seq_lengths[cands]
                    min_l = np.minimum(cand_lens, lq)
                    max_l = np.maximum(cand_lens, lq).clip(min=1)
                    close_len = (min_l.astype(np.float64) / max_l.astype(np.float64)) >= (0.98 - 1e-12)
                    if np.any(close_len):
                        keep_mask = np.ones(cands.size, dtype=np.bool_)
                        for loc_idx in np.flatnonzero(close_len).tolist():
                            cand_arr = self._fetch_seq(int(cands[loc_idx]))
                            if is_near_identical_homolog_tokens(
                                q_clean, cand_arr, min_len_ratio=0.98, max_identity=0.99
                            ):
                                keep_mask[loc_idx] = False
                        cands = cands[keep_mask]
            if cands.size == 0:
                continue

            rng = np.random.Generator(np.random.PCG64([int(seed), item_seed, 1 if shuffled else 0, 0x9E3779B9]))
            if cands.size <= k_use:
                chosen = cands
            else:
                chosen = cands[rng.choice(cands.size, size=k_use, replace=False)]

            if not self.is_packed:
                assert isinstance(self.sequences, np.ndarray)
                take = min(int(padded_len), int(self.sequences.shape[1]))
                if take > 0 and chosen.size > 0:
                    hom_buf[b_i, : chosen.size, :take] = self.sequences[chosen, :take]
                    hom_val[b_i, : chosen.size] = True
            else:
                for slot_j, bank_idx in enumerate(chosen.tolist()):
                    arr = self._fetch_seq(int(bank_idx))
                    take = min(int(padded_len), int(arr.shape[0]))
                    if take > 0:
                        hom_buf[b_i, slot_j, :take] = arr[:take]
                        hom_val[b_i, slot_j] = True

        return (
            torch.from_numpy(hom_buf).to(device=device, dtype=torch.long),
            torch.from_numpy(hom_val).to(device=device, dtype=torch.bool),
        )


def _deterministic_seq_mlm_mask(
    seq_idx: int,
    valid_len: int,
    *,
    draw_idx: int,
    mask_rate: float = 0.15,
    seed: int = 20261207,
) -> np.ndarray:
    """Per-sequence canonical cyclic `MLM` mask independent of DDP `world_size`."""
    out = np.zeros(valid_len, dtype=np.bool_)
    if valid_len <= 0:
        return out
    rng = np.random.Generator(np.random.PCG64([int(seed), int(seq_idx), 0x517CC1B7]))
    perm = rng.permutation(valid_len)
    k = max(1, min(valid_len, int(round(float(mask_rate) * float(valid_len)))))
    start = (int(draw_idx) * k) % valid_len
    idxs = np.arange(start, start + k) % valid_len
    out[perm[idxs]] = True
    return out


def _deterministic_seq_mdm_mask(
    seq_idx: int,
    valid_len: int,
    *,
    stratum_idx: int,
    n_strata: int = 4,
    u_min: float = 0.05,
    u_max: float = 0.95,
    seed: int = 20261207,
) -> np.ndarray:
    """Per-sequence stratified `MDM` mask `u_s in [0.05, 0.95]` independent of DDP `world_size`."""
    out = np.zeros(valid_len, dtype=np.bool_)
    if valid_len <= 0:
        return out
    u = float(u_min) + (float(u_max) - float(u_min)) * ((float(stratum_idx) + 0.5) / float(max(1, n_strata)))
    rng = np.random.Generator(np.random.PCG64([int(seed), int(seq_idx), int(stratum_idx), 0x27D4EB2F]))
    perm = rng.permutation(valid_len)
    k = max(1, min(valid_len, int(round(u * float(valid_len)))))
    out[perm[:k]] = True
    return out


# --------------------------------------------------------------------------- #
# 1. Pure-Random Calibration & Smooth Hill Saturation Curve Fitter
# --------------------------------------------------------------------------- #


def fit_hill_saturation_curve(
    epochs: Sequence[float],
    c_values: Sequence[float],
) -> dict[str, float]:
    """Fit smooth Hill saturation curve `c(E) = c_inf * E^gamma / (E_50^gamma + E^gamma)`.

    Extracts asymptotic `c_inf` (`bits/param`), half-saturation `E_50`, steepness `gamma`,
    fit `R^2`, and exact `5%` noise-memorization takeoff `E_mem = E_50 * (0.05 / 0.95)^(1 / gamma)`.
    """
    pairs = [
        (float(e), max(0.0, float(c)))
        for e, c in zip(epochs, c_values)
        if float(e) > 0.0 and math.isfinite(float(e)) and math.isfinite(float(c))
    ]
    if not pairs:
        return {
            "c_inf_per_p_total": 0.0,
            "e_50_epochs": 100.0,
            "hill_gamma": 1.5,
            "hill_r2": 0.0,
            "e_mem_epochs": 100.0,
            "e_mem_10pct_epochs": 150.0,
            "observed_peak_c_bpp": 0.0,
        }

    pairs.sort(key=lambda kv: kv[0])
    e_arr = np.asarray([p[0] for p in pairs], dtype=np.float64)
    y_arr = np.asarray([p[1] for p in pairs], dtype=np.float64)
    y_max = float(np.max(y_arr))
    if y_max <= 1e-7:
        e_hi = float(e_arr[-1])
        return {
            "c_inf_per_p_total": 0.0,
            "e_50_epochs": e_hi * 4.0,
            "hill_gamma": 1.5,
            "hill_r2": 1.0,
            "e_mem_epochs": e_hi * 2.0,
            "e_mem_10pct_epochs": e_hi * 3.0,
            "observed_peak_c_bpp": 0.0,
        }

    log_e = np.log(e_arr)
    e_min_log = float(np.min(log_e)) - 1.5
    e_max_log = float(np.max(log_e)) + 3.0

    # Physical asymptote bounds: c_inf >= observed peak y_max, capped at 1.35 * y_max (<= 2.5 bpp)
    c_lower = y_max
    c_upper = max(c_lower, min(2.5, 1.35 * y_max))

    def _eval_grid(gammas: np.ndarray, log_e50s: np.ndarray) -> tuple[float, float, float, float]:
        # diff_mat: [G, M, N] where G=len(gammas), M=len(log_e50s), N=len(e_arr)
        g_col = gammas[:, None, None]
        le50_col = log_e50s[None, :, None]
        z = np.clip(g_col * (log_e[None, None, :] - le50_col), -50.0, 50.0)
        f = 1.0 / (1.0 + np.exp(-z))  # E^g / (E50^g + E^g)
        denom = np.sum(f * f, axis=-1) + 1.0e-15
        numer = np.sum(f * y_arr[None, None, :], axis=-1)
        c_hat = np.clip(numer / denom, c_lower, c_upper)
        resid = c_hat[:, :, None] * f - y_arr[None, None, :]
        sse = np.sum(resid * resid, axis=-1)
        flat_idx = int(np.argmin(sse))
        gi, mi = divmod(flat_idx, len(log_e50s))
        return float(sse[gi, mi]), float(c_hat[gi, mi]), float(gammas[gi]), float(log_e50s[mi])

    # Stage 1: Coarse 2D grid
    g_coarse = np.linspace(0.5, 5.0, 55, dtype=np.float64)
    le_coarse = np.linspace(e_min_log, e_max_log, 110, dtype=np.float64)
    _, _, best_g, best_le = _eval_grid(g_coarse, le_coarse)

    # Stage 2: Fine zoom around coarse optimum
    g_fine = np.linspace(max(0.4, best_g - 0.25), min(6.0, best_g + 0.25), 61, dtype=np.float64)
    le_fine = np.linspace(max(e_min_log, best_le - 0.35), min(e_max_log, best_le + 0.35), 81, dtype=np.float64)
    best_sse, best_c, best_g, best_le = _eval_grid(g_fine, le_fine)

    e_50 = float(math.exp(best_le))
    ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
    r2 = 1.0 - (best_sse / ss_tot) if ss_tot > 1e-12 else 1.0
    r2 = float(max(0.0, min(1.0, r2)))

    # 5% takeoff: c(E_mem) = 0.05 * c_inf  =>  E_mem = E_50 * (0.05 / 0.95)^(1 / gamma)
    e_mem_5 = float(e_50 * ((0.05 / 0.95) ** (1.0 / max(0.25, best_g))))
    e_mem_10 = float(e_50 * ((0.10 / 0.90) ** (1.0 / max(0.25, best_g))))

    return {
        "c_inf_per_p_total": float(best_c),
        "e_50_epochs": e_50,
        "hill_gamma": float(best_g),
        "hill_r2": r2,
        "e_mem_epochs": e_mem_5,
        "e_mem_10pct_epochs": e_mem_10,
        "observed_peak_c_bpp": y_max,
    }


@torch.no_grad()
def evaluate_pure_random_track(
    model: nn.Module,
    dataset: PureRandomMultiTrackDataset,
    *,
    batch_size: int = 128,
    precision: str = "bf16",
    max_eval_sequences: int = 4096,
    mlm_num_draws: int = 2,
    eval_seed: int = 20261207,
) -> dict[str, float]:
    """DDP-parallel exact `H_train(E)` & memorization bits/param evaluation on `pure_random_multitrack`."""
    raw_model = unwrap_arena_model(model)
    param_counts = count_arena_parameters(raw_model)
    was_training = model.training
    raw_model.eval()

    device = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = _eval_autocast(device, precision)

    n_corpus_seq = len(dataset)
    d_corpus_tokens = float(n_corpus_seq * 256)
    n_eval = min(int(n_corpus_seq), int(max_eval_sequences))

    batches = build_canonical_batches(n_eval, batch_size)
    my_batches = stripe_canonical_batches(batches, ctx.rank, ctx.world_size)

    local_nll_sum = 0.0
    local_tok_cnt = 0.0
    local_correct = 0.0

    try:
        for cb in my_batches:
            idxs = cb.indices
            bsz = int(idxs.shape[0])
            if hasattr(dataset, "_s_frozen") and int(idxs.max()) < int(dataset._s_frozen.shape[0]):
                seqs_np = np.asarray(dataset._s_frozen[idxs], dtype=np.int64)
            else:
                seqs_np = np.stack([dataset.get_row_numpy(int(i))["seq"] for i in idxs], axis=0).astype(np.int64)
            seq_len = int(seqs_np.shape[1])
            tgt_t = torch.from_numpy(seqs_np).to(device=device, dtype=torch.long)
            valid_t = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

            for d_i in range(max(1, int(mlm_num_draws))):
                masks_np = np.stack(
                    [
                        _deterministic_seq_mlm_mask(
                            int(s_i), seq_len, draw_idx=d_i, mask_rate=0.15, seed=eval_seed
                        )
                        for s_i in idxs
                    ],
                    axis=0,
                )
                mask_t = torch.from_numpy(masks_np).to(device=device, dtype=torch.bool)
                inp_t = torch.where(mask_t, torch.full_like(tgt_t, MASK_AA_ID), tgt_t)
                with ac_ctx:
                    out = raw_model(inp_t, valid_t)
                logits_m = out.aa_logits[mask_t].float()
                targets_m = tgt_t[mask_t]
                if targets_m.numel() > 0:
                    nll = F.cross_entropy(logits_m, targets_m, reduction="none").to(torch.float64)
                    local_nll_sum += float(nll.sum().item())
                    local_tok_cnt += float(targets_m.numel())
                    local_correct += float((logits_m.argmax(dim=-1) == targets_m).sum().item())
    finally:
        if was_training:
            raw_model.train()

    red = all_reduce_sum_f64([local_nll_sum, local_tok_cnt, local_correct], device=device)
    tot_nll, tot_tok, tot_corr = float(red[0]), max(1.0, float(red[1])), float(red[2])
    h_train = float((tot_nll / tot_tok) / LN2)
    mem_bpr = max(0.0, float(LOG2_20 - h_train))
    tot_mem_bits = d_corpus_tokens * mem_bpr

    p_total = float(param_counts["P_total"])
    p_active = float(param_counts["P_active"])
    return {
        "H_train_bits_per_res": h_train,
        "memorized_bits_per_res": mem_bpr,
        "total_memorized_bits": tot_mem_bits,
        "c_total_bpp": tot_mem_bits / max(1.0, p_total),
        "c_active_bpp": tot_mem_bits / max(1.0, p_active),
        "masked_token_acc": tot_corr / tot_tok,
        "n_eval_tokens": tot_tok,
        "corpus_tokens": d_corpus_tokens,
    }


# --------------------------------------------------------------------------- #
# 2. Synthetic 100M & Natural Holdout Split Scorers (Pure-Seq & Conditioned)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def _score_synthetic_view_ddp(
    raw_model: PanModalArenaModel,
    view: SyntheticSliceView,
    *,
    batch_size: int,
    precision: str,
    mode: str = "pure_seq",  # "pure_seq" | "3d" | "3d_shuffled" | "homolog" | "homolog_shuffled" | "joint" | "mdm_pure"
    homolog_bank: FamilyHomologBank | None = None,
    exclude_self_in_bank: bool = False,
    num_draws: int = 2,
    collect_logits: bool = True,
    eval_seed: int = 20261207,
) -> tuple[float, dict[str, float] | None, torch.Tensor | None, torch.Tensor | None]:
    """All-rank DDP scorer over a `SyntheticSliceView`.

    Returns `(raw_bits_per_res, calibration_dict | None, local_logits_20 | None, local_targets_20 | None)`.
    """
    device = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = _eval_autocast(device, precision)

    n_seq = len(view)
    seq_len = int(view.sequences.shape[1])
    batches = build_canonical_batches(n_seq, batch_size)
    my_batches = stripe_canonical_batches(batches, ctx.rank, ctx.world_size)

    local_nll = 0.0
    local_cnt = 0.0
    logits_chunks: list[torch.Tensor] = []
    targets_chunks: list[torch.Tensor] = []

    shift_shuf = max(4, n_seq // 2)

    for cb in my_batches:
        idxs = cb.indices
        bsz = int(idxs.shape[0])
        seqs_np = np.asarray(view.sequences[idxs], dtype=np.int64)
        tgt_t = torch.from_numpy(seqs_np).to(device=device, dtype=torch.long)
        valid_t = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

        coords_t: torch.Tensor | None = None
        loc_t: torch.Tensor | None = None
        z1_t: torch.Tensor | None = None
        hom_ids_t: torch.Tensor | None = None
        hom_val_t: torch.Tensor | None = None

        if mode in ("3d", "3d_shuffled", "joint"):
            src_idxs = ((idxs + shift_shuf) % n_seq) if mode == "3d_shuffled" else idxs
            if view.x_cont is not None:
                xc = np.asarray(view.x_cont[src_idxs], dtype=np.float32)
                coords_t = torch.from_numpy(xc[:, :, :3]).to(device=device, dtype=torch.float32)
                loc_t = torch.from_numpy(xc[:, :, 3:6]).to(device=device, dtype=torch.float32)
            if view.z1 is not None:
                z1_np = np.asarray(view.z1[src_idxs], dtype=np.int64)
                z1_t = torch.from_numpy(z1_np).to(device=device, dtype=torch.long)

        if mode in ("homolog", "homolog_shuffled", "joint") and homolog_bank is not None:
            fids = [int(view.family_ids[i]) for i in idxs.tolist()]
            same_index_space = (
                exclude_self_in_bank
                and (not homolog_bank.is_packed)
                and len(homolog_bank.group_keys) == n_seq
                and bsz > 0
                and np.array_equal(
                    np.asarray(homolog_bank.sequences[int(idxs[0])], dtype=np.int64),
                    seqs_np[0],
                )
            )
            excl_idx = idxs.tolist() if same_index_space else None
            excl_seqs = None if mode == "homolog_shuffled" else seqs_np
            hom_ids_t, hom_val_t = homolog_bank.retrieve_batch(
                fids,
                padded_len=seq_len,
                device=device,
                exclude_bank_indices=excl_idx,
                exclude_sequences=excl_seqs,
                canonical_item_ids=idxs.tolist(),
                shuffled=(mode == "homolog_shuffled"),
                seed=eval_seed,
            )

        is_mdm = mode == "mdm_pure"
        n_d = max(1, int(num_draws))
        for d_i in range(n_d):
            if is_mdm:
                masks_np = np.stack(
                    [
                        _deterministic_seq_mdm_mask(
                            int(s_i), seq_len, stratum_idx=d_i, n_strata=n_d, seed=eval_seed
                        )
                        for s_i in idxs
                    ],
                    axis=0,
                )
            else:
                masks_np = np.stack(
                    [
                        _deterministic_seq_mlm_mask(
                            int(s_i), seq_len, draw_idx=d_i, mask_rate=0.15, seed=eval_seed
                        )
                        for s_i in idxs
                    ],
                    axis=0,
                )
            mask_t = torch.from_numpy(masks_np).to(device=device, dtype=torch.bool)
            inp_t = torch.where(mask_t, torch.full_like(tgt_t, MASK_AA_ID), tgt_t)
            with ac_ctx:
                out = raw_model(
                    inp_t,
                    valid_t,
                    coords_xyz=coords_t,
                    local_geom=loc_t,
                    z1_ids=z1_t,
                    homolog_ids=hom_ids_t,
                    homolog_valid=hom_val_t,
                )
            lg_m = out.aa_logits[mask_t].float()
            tg_m = tgt_t[mask_t]
            if tg_m.numel() > 0:
                local_nll += float(F.cross_entropy(lg_m, tg_m, reduction="none").to(torch.float64).sum().item())
                local_cnt += float(tg_m.numel())
                if collect_logits:
                    logits_chunks.append(lg_m.detach().cpu())
                    targets_chunks.append(tg_m.detach().cpu())

    red = all_reduce_sum_f64([local_nll, local_cnt], device=device)
    raw_bits = float((red[0] / max(1.0, red[1])) / LN2)

    if not collect_logits:
        return raw_bits, None, None, None

    loc_lg = torch.cat(logits_chunks, dim=0) if logits_chunks else torch.empty((0, VOCAB_AA), dtype=torch.float32)
    loc_tg = torch.cat(targets_chunks, dim=0) if targets_chunks else torch.empty((0,), dtype=torch.long)
    cal = compute_distributed_temperature_calibrated_bits(loc_lg, loc_tg, device=device)
    return raw_bits, cal, loc_lg, loc_tg


def _eval_bits_at_temperature_ddp(
    local_logits: torch.Tensor | None,
    local_targets: torch.Tensor | None,
    temperature: float,
    *,
    device: torch.device,
) -> float:
    """Evaluate exact DDP-reduced bits/token at an externally transferred temperature `T*`."""
    inv_t = 1.0 / max(1e-6, float(temperature))
    if local_logits is None or local_targets is None or local_targets.numel() == 0:
        loc_nll = 0.0
        loc_cnt = 0.0
    else:
        loc_nll = float(
            F.cross_entropy(local_logits.float() * inv_t, local_targets.long(), reduction="none")
            .to(torch.float64)
            .sum()
            .item()
        )
        loc_cnt = float(local_targets.numel())
    red = all_reduce_sum_f64([loc_nll, loc_cnt], device=device)
    return float((red[0] / max(1.0, red[1])) / LN2)


# --------------------------------------------------------------------------- #
# 3. Synthetic Downstream: Zero-Shot ddG, Contact P@L, Layerwise Burial, Flow 3D
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_synthetic_ddg_ddp(
    raw_model: PanModalArenaModel,
    suite: SyntheticEvalSuite,
    *,
    split: str,
    batch_size: int = 128,
    precision: str = "bf16",
) -> dict[str, float]:
    """All-rank DDP zero-shot masked-marginal `ddG` evaluation (`64` WTs x `128` single-site mutations)."""
    panel = suite.get_ddg_panel(split)
    wt_seqs = np.asarray(panel["wt_sequences"], dtype=np.int64)  # [64, 256]
    mut_pos = np.asarray(panel["mut_positions"], dtype=np.int64)  # [64, 128]
    wt_aa = np.asarray(panel["wt_aa"], dtype=np.int64)  # [64, 128]
    mut_aa = np.asarray(panel["mut_aa"], dtype=np.int64)  # [64, 128]

    n_wt, n_mut = mut_pos.shape
    seq_len = wt_seqs.shape[1]
    n_total = n_wt * n_mut

    device = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = _eval_autocast(device, precision)

    batches = build_canonical_batches(n_total, batch_size)
    my_batches = stripe_canonical_batches(batches, ctx.rank, ctx.world_size)
    local_scores: list[tuple[int, float]] = []

    for cb in my_batches:
        flat_idxs = cb.indices
        bsz = int(flat_idxs.shape[0])
        w_idxs = flat_idxs // n_mut
        m_idxs = flat_idxs % n_mut
        pos_vec = mut_pos[w_idxs, m_idxs]

        inp_np = wt_seqs[w_idxs].copy()
        inp_np[np.arange(bsz), pos_vec] = MASK_AA_ID
        inp_t = torch.from_numpy(inp_np).to(device=device, dtype=torch.long)
        valid_t = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

        with ac_ctx:
            out = raw_model(inp_t, valid_t)
        row_ar = torch.arange(bsz, device=device)
        pos_t = torch.from_numpy(pos_vec).to(device=device, dtype=torch.long)
        site_log_probs = F.log_softmax(out.aa_logits[row_ar, pos_t].float(), dim=-1).cpu().numpy()

        wa = wt_aa[w_idxs, m_idxs]
        ma = mut_aa[w_idxs, m_idxs]
        # Positive ddG_true = destabilizing = log P(wt) - log P(mut)
        deltas = site_log_probs[np.arange(bsz), wa] - site_log_probs[np.arange(bsz), ma]
        for f_i, sc in zip(flat_idxs.tolist(), deltas.tolist()):
            local_scores.append((int(f_i), float(sc)))

    gathered = gather_indexed_objects(local_scores)
    pred_flat = np.asarray([sc for _, sc in gathered], dtype=np.float64).reshape(n_wt, n_mut)
    return suite.evaluate_ddg_predictions(pred_flat, split=split)


def kabsch_rmsd_angstrom(pred_xyz: np.ndarray, true_xyz: np.ndarray, valid_mask: np.ndarray) -> float:
    """Compute exact optimal rigid-body SO(3) Kabsch-superimposed C_alpha RMSD in Angstroms."""
    m = np.asarray(valid_mask, dtype=bool)
    p = np.asarray(pred_xyz, dtype=np.float64)[m]
    q = np.asarray(true_xyz, dtype=np.float64)[m]
    if p.shape[0] < 4 or not (np.isfinite(p).all() and np.isfinite(q).all()):
        return float("nan")
    p_c = p - p.mean(axis=0, keepdims=True)
    q_c = q - q.mean(axis=0, keepdims=True)
    cov = p_c.T @ q_c
    u, _, vt = np.linalg.svd(cov)
    det_sign = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    d_mat = np.diag([1.0, 1.0, det_sign])
    r_opt = u @ d_mat @ vt
    aligned = p_c @ r_opt
    sq_dist = np.sum((aligned - q_c) ** 2, axis=-1)
    return float(math.sqrt(float(np.mean(sq_dist))))


def _fit_contact_ridge_weights(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    l2_reg: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit standardized linear ridge weights `w` for pairwise contact features `[h_i * h_j, |h_i - h_j|]`."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    mu_x = x_tr.mean(axis=0)
    std_x = x_tr.std(axis=0) + 1.0e-6
    xz = (x_tr - mu_x[None, :]) / std_x[None, :]
    mu_y = float(y_tr.mean())
    yc = y_tr - mu_y
    p = xz.shape[1]
    gram = xz.T @ xz + float(l2_reg) * np.eye(p, dtype=np.float64)
    w_std = np.linalg.solve(gram, xz.T @ yc)
    w_eff = w_std / std_x
    b_eff = mu_y - float(np.dot(mu_x, w_eff))
    return w_eff, mu_x, std_x, b_eff


def _compute_full_domain_contact_p_at_l(
    score_mat: np.ndarray,
    true_cmap: np.ndarray,
    valid_res: np.ndarray | None = None,
    *,
    min_sep: int = 24,
) -> tuple[float, float, float]:
    """Compute `(AUROC, P@L, P@L/5)` over all upper-triangular `j - i >= min_sep` pairs of a chain."""
    if true_cmap.ndim != 2 or score_mat.shape != true_cmap.shape:
        raise ValueError(f"Contact map shape mismatch: score_mat={score_mat.shape} vs true_cmap={true_cmap.shape}")
    seq_len = int(true_cmap.shape[0])
    ii, jj = np.triu_indices(seq_len, k=int(min_sep))
    if valid_res is not None:
        v = np.asarray(valid_res, dtype=bool)
        ok = v[ii] & v[jj]
        ii, jj = ii[ok], jj[ok]
        eff_l = max(1, int(v.sum()))
    else:
        eff_l = seq_len
    if ii.size == 0:
        return 0.5, 0.0, 0.0

    scores = np.asarray(score_mat[ii, jj], dtype=np.float64)
    labels = (np.asarray(true_cmap[ii, jj]) > 0).astype(np.int64)
    if int(labels.sum()) == 0:
        return 0.5, 0.0, 0.0

    auroc = binary_auroc(scores, labels)
    order = np.argsort(-scores, kind="mergesort")
    top_l = min(eff_l, order.size)
    top_l5 = max(1, min(max(1, eff_l // 5), order.size))
    p_at_l = float(np.mean(labels[order[:top_l]]))
    p_at_l5 = float(np.mean(labels[order[:top_l5]]))
    return float(auroc), p_at_l, p_at_l5


def _apc_cosine_contact_matrix(h_seq: np.ndarray) -> np.ndarray:
    """Zero-shot Average-Product-Corrected (APC) hidden-state cosine contact score `[L, L]`."""
    h = np.asarray(h_seq, dtype=np.float64)
    norms = np.linalg.norm(h, axis=-1, keepdims=True) + 1.0e-8
    hn = h / norms
    sim = hn @ hn.T
    np.fill_diagonal(sim, 0.0)
    shift = sim - sim.min()
    row_m = shift.mean(axis=1, keepdims=True)
    col_m = shift.mean(axis=0, keepdims=True)
    tot_m = max(1.0e-8, float(shift.mean()))
    return shift - (row_m @ col_m) / tot_m


@torch.no_grad()
def evaluate_synthetic_probes_contacts_and_flow_ddp(
    raw_model: PanModalArenaModel,
    view_unseen_fold: SyntheticSliceView,
    suite: SyntheticEvalSuite,
    *,
    batch_size: int = 64,
    precision: str = "bf16",
    flow_steps: int = 16,
    eval_seed: int = 20261207,
) -> dict[str, Any]:
    """Single-pass DDP extraction of 4 depth taps, unseen-fold contact P@L, 3-hop, and 16-step Euler Flow 3D."""
    device = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = _eval_autocast(device, precision)

    n_seq = len(view_unseen_fold)
    seq_len = int(view_unseen_fold.sequences.shape[1])
    batches = build_canonical_batches(n_seq, batch_size)
    my_batches = stripe_canonical_batches(batches, ctx.rank, ctx.world_size)

    local_taps: list[tuple[int, np.ndarray]] = []
    local_zs_contacts: list[tuple[int, np.ndarray]] = []
    local_flow_stats: list[tuple[int, tuple[float, float, float]]] = []

    ii_f, jj_f = np.triu_indices(seq_len, k=6)

    for cb in my_batches:
        idxs = cb.indices
        bsz = int(idxs.shape[0])
        seqs_np = np.asarray(view_unseen_fold.sequences[idxs], dtype=np.int64)
        inp_t = torch.from_numpy(seqs_np).to(device=device, dtype=torch.long)
        valid_t = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

        # Strictly Pure-Sequence Mode (B_ext = 0): zero 3D coords, zero 3Di, zero homologs
        with ac_ctx:
            out = raw_model(
                inp_t,
                valid_t,
                coords_xyz=None,
                struct_mask=None,
                local_geom=None,
                z1_ids=None,
                homolog_ids=None,
                homolog_valid=None,
                record_depth_taps=True,
            )

        # Stack canonical 4 taps: stem, loop1, loop2, final -> [B, 4, L, d] in float16 to keep gather compact
        tap_map = {name: t.detach().float().cpu().numpy() for name, t in out.depth_taps}
        h_fin_np = out.h_final.detach().float().cpu().numpy()
        ordered_4 = np.stack(
            [
                tap_map.get("stem", h_fin_np),
                tap_map.get("loop1", h_fin_np),
                tap_map.get("loop2", h_fin_np),
                tap_map.get("final", h_fin_np),
            ],
            axis=1,
        ).astype(np.float16)

        for b_i, s_idx in enumerate(idxs.tolist()):
            local_taps.append((int(s_idx), ordered_4[b_i]))

        # Zero-shot contact map predictions
        c_logits_flow: torch.Tensor | None = None
        c_factors_flow: torch.Tensor | None = None
        if raw_model.aux_head is not None:
            h_aux_eval = raw_model.get_aux_conditioning(out).detach()
            c_logits_flow = raw_model.aux_head.predict_contact_logits(h_aux_eval)
            if isinstance(raw_model.flow_head, SE3FlashFlowHead):
                with ac_ctx:
                    c_factors_flow = raw_model.aux_head.extract_contact_factors(h_aux_eval)
            zs_mat = c_logits_flow.detach().cpu().numpy().astype(np.float16)
            for b_i, s_idx in enumerate(idxs.tolist()):
                local_zs_contacts.append((int(s_idx), zs_mat[b_i]))
        else:
            for b_i, s_idx in enumerate(idxs.tolist()):
                local_zs_contacts.append((int(s_idx), _apc_cosine_contact_matrix(h_fin_np[b_i]).astype(np.float16)))

        # 16-step Euler Flow Matching 3D reconstruction on Pure-Sequence trunk states (0% input coords!)
        if raw_model.flow_head is not None and view_unseen_fold.x_cont is not None:
            h_flow_eval = raw_model.get_flow_conditioning(out, for_training=False)
            if isinstance(raw_model.flow_head, SE3FlashFlowHead):
                with ac_ctx:
                    xyz_pred_t, _ = raw_model.flow_head.sample_euler_3d(
                        h_flow_eval,
                        valid_t,
                        contact_factors=c_factors_flow,
                        sequence_indices=idxs.tolist(),
                        n_steps=flow_steps,
                        seed=eval_seed,
                    )
            else:
                xyz_pred_t, _ = raw_model.flow_head.sample_euler_3d(
                    h_flow_eval,
                    valid_t,
                    contact_logits=c_logits_flow,
                    sequence_indices=idxs.tolist(),
                    n_steps=flow_steps,
                    seed=eval_seed,
                )
            xyz_pred_np = xyz_pred_t.detach().cpu().numpy()
            xyz_true_np = np.asarray(view_unseen_fold.x_cont[idxs, :, :3], dtype=np.float64)
            v_ones = np.ones(seq_len, dtype=bool)
            for b_i, s_idx in enumerate(idxs.tolist()):
                xp = xyz_pred_np[b_i].astype(np.float64)
                xt = xyz_true_np[b_i]
                dp = np.linalg.norm(xp[ii_f] - xp[jj_f], axis=-1)
                dt = np.linalg.norm(xt[ii_f] - xt[jj_f], axis=-1)
                ss_res = float(np.sum((dt - dp) ** 2))
                ss_tot = float(np.sum((dt - dt.mean()) ** 2)) + 1.0e-12
                r2_d = 1.0 - ss_res / ss_tot
                r_d = pearson_corr(dp, dt)
                rmsd_v = kabsch_rmsd_angstrom(xp, xt, v_ones)
                local_flow_stats.append((int(s_idx), (float(r2_d), float(r_d), float(rmsd_v))))

    gathered_taps = gather_indexed_objects(local_taps)
    # Shape: [4, N_seq, L, d]
    all_taps_np = np.stack([arr for _, arr in gathered_taps], axis=0).transpose(1, 0, 2, 3).astype(np.float32)

    layer_rows = suite.run_layerwise_probes(
        all_taps_np,
        split="unseen_family",
        max_sequences=n_seq,
    )
    tap_names = ("stem", "loop1", "loop2", "final")
    burial_by_tap = {tap_names[i]: float(layer_rows[i]["burial_r2"]) for i in range(4)}
    peak_burial = max(burial_by_tap.values())
    final_burial = burial_by_tap["final"]
    erasure_drop = float(max(0.0, peak_burial - final_burial))

    hop3_by_tap = {tap_names[i]: float(layer_rows[i]["hop3_acc"]) for i in range(4)}
    peak_hop3 = max(hop3_by_tap.values())
    final_hop3 = hop3_by_tap["final"]

    # Full-domain unseen-fold |i-j| >= 24 Contact P@L & AUROC (both Linear-Probe & Zero-Shot)
    targets = suite.get_probe_targets("unseen_family", max_sequences=n_seq)
    fids = targets["family_ids"]
    pairs = targets["contact_probe_pairs"]
    fold_ids = fids // 8
    uniq_folds = np.unique(fold_ids)
    n_tr_folds = max(1, int(0.75 * uniq_folds.size))
    tr_fold_set = {int(x) for x in uniq_folds[:n_tr_folds]}
    tr_mask = np.array([int(f) in tr_fold_set for f in fold_ids], dtype=bool)
    te_mask = ~tr_mask
    if not np.any(te_mask):
        tr_mask = np.arange(n_seq) < max(1, int(0.75 * n_seq))
        te_mask = ~tr_mask

    # Choose best representation layer from inner training folds (or final) and score held-out test folds
    hl_fin = all_taps_np[3]  # [N, L, d]
    d_dim = hl_fin.shape[-1]
    tr_idx = np.flatnonzero(tr_mask)[:384]
    te_idx = np.flatnonzero(te_mask)[:128]
    pi_tr, pj_tr, y_c_tr = pairs[tr_idx, :, 0], pairs[tr_idx, :, 1], pairs[tr_idx, :, 2].reshape(-1)
    hi_tr = hl_fin[tr_idx[:, None], pi_tr]
    hj_tr = hl_fin[tr_idx[:, None], pj_tr]
    xc_tr = np.concatenate([hi_tr * hj_tr, np.abs(hi_tr - hj_tr)], axis=-1).reshape(-1, 2 * d_dim)
    w_eff, _, _, b_eff = _fit_contact_ridge_weights(xc_tr, y_c_tr, l2_reg=50.0)
    w_prod = w_eff[:d_dim]
    w_diff = w_eff[d_dim:]

    te_cmaps = suite.get_full_contact_maps(fids[te_idx])
    gathered_zs = dict(gather_indexed_objects(local_zs_contacts))

    ii_24, jj_24 = np.triu_indices(seq_len, k=24)
    lr_aurocs: list[float] = []
    lr_p_at_ls: list[float] = []
    lr_p_at_l5s: list[float] = []
    zs_aurocs: list[float] = []
    zs_p_at_ls: list[float] = []

    for local_k, seq_i in enumerate(te_idx.tolist()):
        h_s = hl_fin[seq_i].astype(np.float64)  # [L, d]
        # Fast exact pairwise linear probe score across all upper-triangular |i-j| >= 24 pairs
        prod_mat = (h_s * w_prod[None, :]) @ h_s.T + b_eff
        diff_scores = np.abs(h_s[ii_24] - h_s[jj_24]) @ w_diff
        score_mat = prod_mat.copy()
        score_mat[ii_24, jj_24] = prod_mat[ii_24, jj_24] + diff_scores
        auc_lr, pl_lr, pl5_lr = _compute_full_domain_contact_p_at_l(score_mat, te_cmaps[local_k], min_sep=24)
        lr_aurocs.append(auc_lr)
        lr_p_at_ls.append(pl_lr)
        lr_p_at_l5s.append(pl5_lr)

        zs_mat = gathered_zs[int(seq_i)].astype(np.float64)
        auc_zs, pl_zs, _ = _compute_full_domain_contact_p_at_l(zs_mat, te_cmaps[local_k], min_sep=24)
        zs_aurocs.append(auc_zs)
        zs_p_at_ls.append(pl_zs)

    flow_summary: dict[str, float | None] = {
        "flow_pairwise_dist_r2": None,
        "flow_pairwise_dist_pearson_r": None,
        "flow_kabsch_rmsd_angstrom": None,
    }
    if raw_model.flow_head is not None:
        g_flow = gather_indexed_objects(local_flow_stats)
        if g_flow:
            r2_vals = [v[0] for _, v in g_flow if math.isfinite(v[0])]
            r_vals = [v[1] for _, v in g_flow if math.isfinite(v[1])]
            rmsd_vals = [v[2] for _, v in g_flow if math.isfinite(v[2])]
            flow_summary = {
                "flow_pairwise_dist_r2": float(np.mean(r2_vals)) if r2_vals else 0.0,
                "flow_pairwise_dist_pearson_r": float(np.mean(r_vals)) if r_vals else 0.0,
                "flow_kabsch_rmsd_angstrom": float(np.mean(rmsd_vals)) if rmsd_vals else None,
            }

    return {
        "burial_r2_by_tap": burial_by_tap,
        "peak_burial_r2": float(peak_burial),
        "final_burial_r2": float(final_burial),
        "erasure_drop": erasure_drop,
        "hop1_acc_final": float(layer_rows[3]["hop1_acc"]),
        "hop2_acc_final": float(layer_rows[3]["hop2_acc"]),
        "hop3_acc_by_tap": hop3_by_tap,
        "peak_hop3_acc": float(peak_hop3),
        "final_hop3_acc": float(final_hop3),
        "lr_contact_auroc": float(np.mean(lr_aurocs)) if lr_aurocs else 0.5,
        "lr_contact_p_at_l": float(np.mean(lr_p_at_ls)) if lr_p_at_ls else 0.0,
        "lr_contact_p_at_l5": float(np.mean(lr_p_at_l5s)) if lr_p_at_l5s else 0.0,
        "zero_shot_contact_auroc": float(np.mean(zs_aurocs)) if zs_aurocs else 0.5,
        "zero_shot_contact_p_at_l": float(np.mean(zs_p_at_ls)) if zs_p_at_ls else 0.0,
        **flow_summary,
    }


@torch.no_grad()
def evaluate_synthetic_arena_milestone(
    model: nn.Module,
    store: SyntheticPoolStore,
    suite: SyntheticEvalSuite,
    *,
    epoch: int,
    m_families: int = 4096,
    max_eval_sequences: int = 512,
    batch_size: int = 64,
    precision: str = "bf16",
    train_homolog_bank: FamilyHomologBank | None = None,
    mlm_num_draws: int = 2,
    flow_steps: int = 16,
    eval_seed: int = 20261207,
) -> dict[str, Any]:
    """Full dual-pool `synthetic_gt_100m` milestone evaluation across all DDP ranks."""
    t0 = time.perf_counter()
    raw_model = unwrap_arena_model(model)
    was_training = model.training
    raw_model.eval()
    device = next(raw_model.parameters()).device

    holdouts = store.get_all_holdouts(
        M_families=int(m_families),
        max_sequences=int(max_eval_sequences),
        tracks=("s", "z1", "z2", "x_cont"),
    )
    v_train = holdouts["train_eval"]
    v_hom = holdouts["unseen_seq_seen_family"]
    v_uf = holdouts["unseen_family"]

    try:
        # 1. Pure-Sequence Mode (B_ext = 0) 3-tier holdouts & golden-section calibration
        h_tr_raw, _, _, _ = _score_synthetic_view_ddp(
            raw_model,
            v_train,
            batch_size=batch_size,
            precision=precision,
            mode="pure_seq",
            num_draws=mlm_num_draws,
            collect_logits=False,
            eval_seed=eval_seed,
        )
        h_hom_raw, _, hom_lg, hom_tg = _score_synthetic_view_ddp(
            raw_model,
            v_hom,
            batch_size=batch_size,
            precision=precision,
            mode="pure_seq",
            num_draws=mlm_num_draws,
            collect_logits=True,
            eval_seed=eval_seed,
        )
        h_uf_raw, uf_cal, _, _ = _score_synthetic_view_ddp(
            raw_model,
            v_uf,
            batch_size=batch_size,
            precision=precision,
            mode="pure_seq",
            num_draws=mlm_num_draws,
            collect_logits=True,
            eval_seed=eval_seed,
        )
        assert uf_cal is not None
        h_uf_cal = float(uf_cal["calibrated_bits_per_tok"])
        t_opt_uf = float(uf_cal["optimal_temperature"])
        delta_cal = float(uf_cal["Delta_cal"])
        h_hom_at_t_uf = _eval_bits_at_temperature_ddp(hom_lg, hom_tg, t_opt_uf, device=device)

        # Stratified multi-mask-rate MDM generative calibration on unseen_fold
        h_uf_mdm_raw, mdm_cal, _, _ = _score_synthetic_view_ddp(
            raw_model,
            v_uf,
            batch_size=batch_size,
            precision=precision,
            mode="mdm_pure",
            num_draws=4,
            collect_logits=True,
            eval_seed=eval_seed + 17,
        )
        assert mdm_cal is not None

        # 2. Conditioned Mode (3D / Homolog / Joint) realized external supply b_ext
        b_ext_3d_cal: float | None = None
        b_ext_vs_shuffled_3d: float | None = None
        h_3d_cal: float | None = None
        h_3d_shuf_cal: float | None = None

        if raw_model.spec.supports_3d_conditioning:
            _, cal_3d, _, _ = _score_synthetic_view_ddp(
                raw_model,
                v_uf,
                batch_size=batch_size,
                precision=precision,
                mode="3d",
                num_draws=mlm_num_draws,
                collect_logits=True,
                eval_seed=eval_seed,
            )
            _, cal_3d_shuf, _, _ = _score_synthetic_view_ddp(
                raw_model,
                v_uf,
                batch_size=batch_size,
                precision=precision,
                mode="3d_shuffled",
                num_draws=mlm_num_draws,
                collect_logits=True,
                eval_seed=eval_seed,
            )
            assert cal_3d is not None and cal_3d_shuf is not None
            h_3d_cal = float(cal_3d["calibrated_bits_per_tok"])
            h_3d_shuf_cal = float(cal_3d_shuf["calibrated_bits_per_tok"])
            b_ext_3d_cal = float(h_uf_cal - h_3d_cal)
            b_ext_vs_shuffled_3d = float(h_3d_shuf_cal - h_3d_cal)

        b_ext_homolog_cal: float | None = None
        b_ext_vs_shuffled_homolog: float | None = None
        h_hom_cond_cal: float | None = None
        b_ext_joint_cal: float | None = None

        if raw_model.spec.supports_homolog_conditioning:
            # Build zero-leakage unseen-family homolog bank from FULL unseen_family split (4 draws per family; exclude self!)
            full_uf = store.get_all_holdouts(
                M_families=int(m_families),
                max_sequences=None,
                tracks=("s",),
            )["unseen_family"]
            uf_bank = FamilyHomologBank(
                full_uf.sequences,
                [int(f) for f in full_uf.family_ids.tolist()],
                max_homologs=raw_model.spec.max_homologs,
            )
            _, cal_hom_c, _, _ = _score_synthetic_view_ddp(
                raw_model,
                v_uf,
                batch_size=batch_size,
                precision=precision,
                mode="homolog",
                homolog_bank=uf_bank,
                exclude_self_in_bank=True,
                num_draws=mlm_num_draws,
                collect_logits=True,
                eval_seed=eval_seed,
            )
            _, cal_hom_shuf, _, _ = _score_synthetic_view_ddp(
                raw_model,
                v_uf,
                batch_size=batch_size,
                precision=precision,
                mode="homolog_shuffled",
                homolog_bank=uf_bank,
                exclude_self_in_bank=True,
                num_draws=mlm_num_draws,
                collect_logits=True,
                eval_seed=eval_seed,
            )
            assert cal_hom_c is not None and cal_hom_shuf is not None
            h_hom_cond_cal = float(cal_hom_c["calibrated_bits_per_tok"])
            b_ext_homolog_cal = float(h_uf_cal - h_hom_cond_cal)
            b_ext_vs_shuffled_homolog = float(cal_hom_shuf["calibrated_bits_per_tok"] - h_hom_cond_cal)

            if raw_model.spec.supports_3d_conditioning:
                _, cal_joint, _, _ = _score_synthetic_view_ddp(
                    raw_model,
                    v_uf,
                    batch_size=batch_size,
                    precision=precision,
                    mode="joint",
                    homolog_bank=uf_bank,
                    exclude_self_in_bank=True,
                    num_draws=mlm_num_draws,
                    collect_logits=True,
                    eval_seed=eval_seed,
                )
                assert cal_joint is not None
                b_ext_joint_cal = float(h_uf_cal - float(cal_joint["calibrated_bits_per_tok"]))

        # 3. Zero-shot ddG Spearman (seen_family & unseen_family WTs)
        ddg_seen = evaluate_synthetic_ddg_ddp(
            raw_model, suite, split="seen_family", batch_size=batch_size * 2, precision=precision
        )
        ddg_unseen = evaluate_synthetic_ddg_ddp(
            raw_model, suite, split="unseen_family", batch_size=batch_size * 2, precision=precision
        )

        # 4. Layerwise burial erasure, unseen-fold contact AUROC & P@L, 3-hop, and 16-step Euler Flow 3D
        downstream = evaluate_synthetic_probes_contacts_and_flow_ddp(
            raw_model,
            v_uf,
            suite,
            batch_size=batch_size,
            precision=precision,
            flow_steps=flow_steps,
            eval_seed=eval_seed,
        )
    finally:
        if was_training:
            raw_model.train()

    delta_h_shared = float(LOG2_20 - h_uf_raw)
    delta_h_shared_cal = float(LOG2_20 - h_uf_cal)
    delta_h_family = float(h_uf_raw - h_hom_raw)
    delta_h_family_cal = float(h_uf_cal - h_hom_at_t_uf)
    delta_h_individual = float(h_hom_raw - h_tr_raw)

    # Primary realized external supply (3D if 3D-conditioned, else homolog if homolog-only, else 0.0)
    b_ext_primary = (
        b_ext_3d_cal
        if b_ext_3d_cal is not None
        else (b_ext_homolog_cal if b_ext_homolog_cal is not None else 0.0)
    )

    return {
        "epoch": int(epoch),
        "H_train": h_tr_raw,
        "H_unseen_homolog": h_hom_raw,
        "H_unseen_homolog_at_T_uf": h_hom_at_t_uf,
        "H_unseen_fold": h_uf_raw,
        "H_unseen_fold_cal": h_uf_cal,
        "optimal_temperature": t_opt_uf,
        "Delta_cal": delta_cal,
        "guardrail_violated": bool(delta_cal > ONLINE_DELTA_CAL_GUARDRAIL),
        "delta_h_shared": delta_h_shared,
        "delta_h_shared_cal": delta_h_shared_cal,
        "delta_h_family": delta_h_family,
        "delta_h_family_cal": delta_h_family_cal,
        "delta_h_individual": delta_h_individual,
        "H_unseen_fold_mdm": h_uf_mdm_raw,
        "H_unseen_fold_mdm_cal": float(mdm_cal["calibrated_bits_per_tok"]),
        "Delta_cal_mdm": float(mdm_cal["Delta_cal"]),
        "H_3d_cal": h_3d_cal,
        "H_3d_shuffled_cal": h_3d_shuf_cal,
        "b_ext_3d_cal": b_ext_3d_cal,
        "b_ext_vs_shuffled_3d": b_ext_vs_shuffled_3d,
        "H_homolog_cal": h_hom_cond_cal,
        "b_ext_homolog_cal": b_ext_homolog_cal,
        "b_ext_vs_shuffled_homolog": b_ext_vs_shuffled_homolog,
        "b_ext_joint_cal": b_ext_joint_cal,
        "b_ext_primary_cal": float(b_ext_primary),
        "ddg_seen_spearman": float(ddg_seen["mean_per_wt_spearman_rho"]),
        "ddg_unseen_spearman": float(ddg_unseen["mean_per_wt_spearman_rho"]),
        **downstream,
        "eval_wall_sec": round(time.perf_counter() - t0, 3),
    }


def extract_e_gen_and_window(
    milestones: Sequence[Mapping[str, Any]],
    *,
    e_mem_epochs: float | None = None,
) -> dict[str, float | None]:
    """Compute `E_gen` (`90%` of peak `delta_h_shared_cal`) and controlled window `W = E_mem / E_gen`.

    Sealed receipts carry the legacy `delta_h_univ_cal` key; `normalize_infosd_record` maps it read-only.
    """
    records = [normalize_infosd_record(m) for m in milestones]
    pts = [
        (float(m["epoch"]), float(m["delta_h_shared_cal"]))
        for m in records
        if m.get("epoch") is not None and m.get("delta_h_shared_cal") is not None
    ]
    pts.sort(key=lambda kv: kv[0])
    if not pts:
        return {"E_gen_epochs": None, "peak_delta_h_univ_cal": 0.0, "W_window": None}

    peak_g = max(g for _, g in pts)
    if peak_g <= 1e-6:
        e_gen = float(pts[-1][0])
    else:
        target = 0.90 * peak_g
        e_gen = float(pts[-1][0])
        for i, (ep, g) in enumerate(pts):
            if g >= target:
                if i == 0:
                    e_gen = ep
                else:
                    ep0, g0 = pts[i - 1]
                    frac = (target - g0) / max(1e-12, g - g0)
                    e_gen = ep0 + min(1.0, max(0.0, frac)) * (ep - ep0)
                break

    w_win = (float(e_mem_epochs) / max(1e-6, e_gen)) if (e_mem_epochs is not None and e_mem_epochs > 0.0) else None
    return {
        "E_gen_epochs": float(e_gen),
        "peak_delta_h_univ_cal": float(peak_g),
        "W_window": w_win,
    }


# --------------------------------------------------------------------------- #
# 4. Natural Pan-Modal Subsets (M in {500, 1000, 2000}) DDP Evaluator
# --------------------------------------------------------------------------- #


def _collate_packed_slice(
    store: PackedSequenceStore,
    indices: np.ndarray,
    *,
    align_multiple: int = 16,
    max_len: int = 1024,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Collate variable-length `PackedSequenceStore` sequences into `(tokens [B, T], valid [B, T], lengths)`."""
    bsz = int(indices.shape[0])
    lens = [min(int(max_len), int(store.lengths[int(i)])) for i in indices.tolist()]
    raw_max = max(1, max(lens))
    padded_t = ((raw_max + align_multiple - 1) // align_multiple) * align_multiple
    tok = np.full((bsz, padded_t), PAD_AA_ID, dtype=np.int64)
    val = np.zeros((bsz, padded_t), dtype=np.bool_)
    for row_i, seq_i in enumerate(indices.tolist()):
        s0 = int(store.offsets[int(seq_i)])
        ln = lens[row_i]
        tok[row_i, :ln] = store.tokens_flat[s0 : s0 + ln].astype(np.int64)
        val[row_i, :ln] = True
    return tok, val, lens


@torch.no_grad()
def _score_natural_split_ddp(
    raw_model: PanModalArenaModel,
    store: PackedSequenceStore,
    *,
    batch_size: int = 32,
    precision: str = "bf16",
    homolog_bank: FamilyHomologBank | None = None,
    split_cath_h: Sequence[str] | None = None,
    num_draws: int = 2,
    collect_logits: bool = True,
    eval_seed: int = 20261207,
) -> tuple[float, dict[str, float] | None, torch.Tensor | None, torch.Tensor | None]:
    """Length-sorted all-rank DDP scorer over a natural `PackedSequenceStore` split."""
    device = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = _eval_autocast(device, precision)

    n_seq = int(store.n_sequences)
    order = np.argsort(-store.lengths, kind="mergesort")
    batches = build_canonical_batches(n_seq, batch_size, order_idx=order)
    my_batches = stripe_canonical_batches(batches, ctx.rank, ctx.world_size)

    local_nll = 0.0
    local_cnt = 0.0
    lg_list: list[torch.Tensor] = []
    tg_list: list[torch.Tensor] = []

    for cb in my_batches:
        idxs = cb.indices
        tok_np, val_np, lens = _collate_packed_slice(store, idxs, max_len=raw_model.spec.max_seq_len)
        tgt_t = torch.from_numpy(tok_np).to(device=device, dtype=torch.long)
        val_t = torch.from_numpy(val_np).to(device=device, dtype=torch.bool)
        padded_t = int(tok_np.shape[1])

        hom_ids_t: torch.Tensor | None = None
        hom_val_t: torch.Tensor | None = None
        if homolog_bank is not None and split_cath_h is not None:
            gks = [str(split_cath_h[int(i)]) for i in idxs.tolist()]
            excl_seqs_nat = [tok_np[r_i, :ln] for r_i, ln in enumerate(lens)]
            hom_ids_t, hom_val_t = homolog_bank.retrieve_batch(
                gks,
                padded_len=padded_t,
                device=device,
                exclude_sequences=excl_seqs_nat,
                canonical_item_ids=idxs.tolist(),
                seed=eval_seed,
            )

        for d_i in range(max(1, int(num_draws))):
            mask_np = np.zeros_like(val_np)
            for r_i, (s_idx, ln) in enumerate(zip(idxs.tolist(), lens)):
                mask_np[r_i, :ln] = _deterministic_seq_mlm_mask(
                    int(s_idx), ln, draw_idx=d_i, mask_rate=0.15, seed=eval_seed
                )
            mask_t = torch.from_numpy(mask_np).to(device=device, dtype=torch.bool)
            inp_t = torch.where(mask_t, torch.full_like(tgt_t, MASK_AA_ID), tgt_t)
            with ac_ctx:
                out = raw_model(inp_t, val_t, homolog_ids=hom_ids_t, homolog_valid=hom_val_t)
            lg_m = out.aa_logits[mask_t].float()
            tg_m = tgt_t[mask_t]
            if tg_m.numel() > 0:
                local_nll += float(F.cross_entropy(lg_m, tg_m, reduction="none").to(torch.float64).sum().item())
                local_cnt += float(tg_m.numel())
                if collect_logits:
                    lg_list.append(lg_m.detach().cpu())
                    tg_list.append(tg_m.detach().cpu())

    red = all_reduce_sum_f64([local_nll, local_cnt], device=device)
    raw_bits = float((red[0] / max(1.0, red[1])) / LN2)
    if not collect_logits:
        return raw_bits, None, None, None
    loc_lg = torch.cat(lg_list, dim=0) if lg_list else torch.empty((0, VOCAB_AA), dtype=torch.float32)
    loc_tg = torch.cat(tg_list, dim=0) if tg_list else torch.empty((0,), dtype=torch.long)
    cal = compute_distributed_temperature_calibrated_bits(loc_lg, loc_tg, device=device)
    return raw_bits, cal, loc_lg, loc_tg


@torch.no_grad()
def evaluate_natural_panmodal_milestone(
    model: nn.Module,
    bundle: NaturalBundle,
    *,
    arm_id: str,
    epoch: int,
    batch_size: int = 32,
    precision: str = "bf16",
    train_homolog_bank: FamilyHomologBank | None = None,
    mlm_num_draws: int = 2,
    flow_steps: int = 16,
    eval_seed: int = 20261207,
) -> dict[str, Any]:
    """Full Natural Pan-Modal Subsets (`M in {500, 1000, 2000}`) DDP evaluation."""
    t0 = time.perf_counter()
    raw_model = unwrap_arena_model(model)
    was_training = model.training
    raw_model.eval()
    device = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = _eval_autocast(device, precision)

    splits = bundle.load_arm_splits(arm_id)
    _, hom_meta = bundle.load_split(f"eval_unseen_homolog_{arm_id}")
    hom_cath = hom_meta["cath_h"].tolist()

    try:
        # 1. Pure-Sequence 3-tier holdouts
        h_tr_raw, _, _, _ = _score_natural_split_ddp(
            raw_model, splits["eval_train_sub"], batch_size=batch_size, precision=precision,
            num_draws=mlm_num_draws, collect_logits=False, eval_seed=eval_seed,
        )
        h_hom_raw, _, hom_lg, hom_tg = _score_natural_split_ddp(
            raw_model, splits["eval_unseen_homolog"], batch_size=batch_size, precision=precision,
            num_draws=mlm_num_draws, collect_logits=True, eval_seed=eval_seed,
        )
        h_uf_raw, uf_cal, _, _ = _score_natural_split_ddp(
            raw_model, splits["eval_unseen_fold"], batch_size=batch_size, precision=precision,
            num_draws=mlm_num_draws, collect_logits=True, eval_seed=eval_seed,
        )
        assert uf_cal is not None
        h_uf_cal = float(uf_cal["calibrated_bits_per_tok"])
        t_opt_uf = float(uf_cal["optimal_temperature"])
        delta_cal = float(uf_cal["Delta_cal"])
        h_hom_at_t_uf = _eval_bits_at_temperature_ddp(hom_lg, hom_tg, t_opt_uf, device=device)

        # Optional Homolog-Conditioned b_ext on eval_unseen_homolog using training superfamily bank
        b_ext_homolog_cal: float | None = None
        if raw_model.spec.supports_homolog_conditioning and train_homolog_bank is not None:
            _, hom_cond_cal, _, _ = _score_natural_split_ddp(
                raw_model,
                splits["eval_unseen_homolog"],
                batch_size=batch_size,
                precision=precision,
                homolog_bank=train_homolog_bank,
                split_cath_h=hom_cath,
                num_draws=mlm_num_draws,
                collect_logits=True,
                eval_seed=eval_seed,
            )
            _, hom_pure_in_cal, _, _ = _score_natural_split_ddp(
                raw_model,
                splits["eval_unseen_homolog"],
                batch_size=batch_size,
                precision=precision,
                num_draws=mlm_num_draws,
                collect_logits=True,
                eval_seed=eval_seed,
            )
            if hom_cond_cal is not None and hom_pure_in_cal is not None:
                b_ext_homolog_cal = float(
                    hom_pure_in_cal["calibrated_bits_per_tok"] - hom_cond_cal["calibrated_bits_per_tok"]
                )

        # 2. Held-out Unseen-Fold 3D Domains: b_ext_3d_cal, Contact AUROC & P@L, Layerwise Burial, Flow 3D
        domains = bundle.load_contacts()
        b_ext_3d_cal: float | None = None
        contact_p_at_l = 0.0
        contact_auroc = 0.5
        burial_by_tap = {"stem": 0.0, "loop1": 0.0, "loop2": 0.0, "final": 0.0}
        flow_r2: float | None = None
        flow_rmsd: float | None = None

        if domains:
            n_dom = len(domains)
            dom_batches = build_canonical_batches(n_dom, 1)
            my_dom_batches = stripe_canonical_batches(dom_batches, ctx.rank, ctx.world_size)

            loc_pure_lg: list[torch.Tensor] = []
            loc_3d_lg: list[torch.Tensor] = []
            loc_dom_tg: list[torch.Tensor] = []
            loc_dom_payloads: list[tuple[int, dict[str, Any]]] = []

            for cb in my_dom_batches:
                d_idx = int(cb.indices[0])
                dom = domains[d_idx]
                seq_str = str(dom["sequence"])
                seq_u8 = encode_aa_sequence(seq_str)
                ln = int(seq_u8.shape[0])
                cb_xyz = np.asarray(dom["cb_coords"], dtype=np.float32)
                cb_mask = np.asarray(dom["cb_mask"], dtype=bool)

                tgt_t = torch.from_numpy(seq_u8.astype(np.int64)).unsqueeze(0).to(device=device)
                val_t = torch.ones((1, ln), dtype=torch.bool, device=device)

                # Strictly Pure-Sequence Mode (B_ext = 0): zero 3D coords, zero 3Di, zero homologs
                with ac_ctx:
                    out_pure = raw_model(
                        tgt_t,
                        val_t,
                        coords_xyz=None,
                        struct_mask=None,
                        local_geom=None,
                        z1_ids=None,
                        homolog_ids=None,
                        homolog_valid=None,
                        record_depth_taps=True,
                    )
                tap_map = {nm: t[0].detach().float().cpu().numpy() for nm, t in out_pure.depth_taps}
                h_fin = out_pure.h_final[0].detach().float().cpu().numpy()
                taps_4 = np.stack(
                    [
                        tap_map.get("stem", h_fin),
                        tap_map.get("loop1", h_fin),
                        tap_map.get("loop2", h_fin),
                        tap_map.get("final", h_fin),
                    ],
                    axis=0,
                ).astype(np.float16)

                c_logits_dom: torch.Tensor | None = None
                c_factors_dom: torch.Tensor | None = None
                if raw_model.aux_head is not None:
                    h_aux_dom = raw_model.get_aux_conditioning(out_pure).detach()
                    c_logits_dom = raw_model.aux_head.predict_contact_logits(h_aux_dom)
                    if isinstance(raw_model.flow_head, SE3FlashFlowHead):
                        with ac_ctx:
                            c_factors_dom = raw_model.aux_head.extract_contact_factors(h_aux_dom)
                    zs_c = c_logits_dom[0].detach().cpu().numpy()
                else:
                    zs_c = _apc_cosine_contact_matrix(h_fin)

                dmat = np.linalg.norm(cb_xyz[:, None, :] - cb_xyz[None, :, :], axis=-1)
                ii_d, jj_d = np.indices((ln, ln))
                true_cmap = (dmat < 8.0) & (np.abs(ii_d - jj_d) >= 24) & cb_mask[:, None] & cb_mask[None, :]
                bur_true = compute_backbone_geom_features(cb_xyz, cb_mask)[:, 14]  # 8A burial density

                auc_d, pl_d, _ = _compute_full_domain_contact_p_at_l(zs_c, true_cmap, valid_res=cb_mask, min_sep=24)
                dom_rec: dict[str, Any] = {
                    "taps_4": taps_4,
                    "bur_true": bur_true.astype(np.float32),
                    "cb_mask": cb_mask,
                    "zs_auroc": auc_d,
                    "zs_p_at_l": pl_d,
                }

                if raw_model.flow_head is not None and int(cb_mask.sum()) >= 8:
                    h_flow_dom = raw_model.get_flow_conditioning(out_pure, for_training=False)
                    if isinstance(raw_model.flow_head, SE3FlashFlowHead):
                        with ac_ctx:
                            xp_t, _ = raw_model.flow_head.sample_euler_3d(
                                h_flow_dom,
                                val_t,
                                contact_factors=c_factors_dom,
                                sequence_indices=[d_idx],
                                n_steps=flow_steps,
                                seed=eval_seed,
                            )
                    else:
                        xp_t, _ = raw_model.flow_head.sample_euler_3d(
                            h_flow_dom,
                            val_t,
                            contact_logits=c_logits_dom,
                            sequence_indices=[d_idx],
                            n_steps=flow_steps,
                            seed=eval_seed,
                        )
                    xp = xp_t[0].detach().cpu().numpy().astype(np.float64)
                    ii_6, jj_6 = np.triu_indices(ln, k=6)
                    ok_6 = cb_mask[ii_6] & cb_mask[jj_6]
                    if np.any(ok_6):
                        dp = np.linalg.norm(xp[ii_6[ok_6]] - xp[jj_6[ok_6]], axis=-1)
                        dt = dmat[ii_6[ok_6], jj_6[ok_6]].astype(np.float64)
                        ss_r = float(np.sum((dt - dp) ** 2))
                        ss_t = float(np.sum((dt - dt.mean()) ** 2)) + 1.0e-12
                        dom_rec["flow_r2"] = 1.0 - ss_r / ss_t
                        dom_rec["flow_rmsd"] = kabsch_rmsd_angstrom(xp, cb_xyz, cb_mask)

                loc_dom_payloads.append((d_idx, dom_rec))

                # 3D-conditioned vs pure-seq masked log-likelihood on this unseen-fold 3D domain
                if raw_model.spec.supports_3d_conditioning:
                    xyz_t = torch.from_numpy(cb_xyz).unsqueeze(0).to(device=device, dtype=torch.float32)
                    z1_str = discretize_local_3di_fallback(cb_xyz, cb_mask)
                    z1_t = torch.from_numpy(encode_3di_sequence(z1_str).astype(np.int64)).unsqueeze(0).to(device=device)
                    sm_t = torch.from_numpy(cb_mask).unsqueeze(0).to(device=device, dtype=torch.bool)
                    m_np = _deterministic_seq_mlm_mask(d_idx, ln, draw_idx=0, mask_rate=0.15, seed=eval_seed)
                    m_t = torch.from_numpy(m_np).unsqueeze(0).to(device=device, dtype=torch.bool)
                    inp_m = torch.where(m_t, torch.full_like(tgt_t, MASK_AA_ID), tgt_t)
                    with ac_ctx:
                        o_p = raw_model(inp_m, val_t)
                        o_3 = raw_model(inp_m, val_t, coords_xyz=xyz_t, z1_ids=z1_t, struct_mask=sm_t)
                    loc_pure_lg.append(o_p.aa_logits[m_t].float().detach().cpu())
                    loc_3d_lg.append(o_3.aa_logits[m_t].float().detach().cpu())
                    loc_dom_tg.append(tgt_t[m_t].detach().cpu())

            if raw_model.spec.supports_3d_conditioning:
                p_lg = torch.cat(loc_pure_lg, dim=0) if loc_pure_lg else torch.empty((0, VOCAB_AA))
                c_lg = torch.cat(loc_3d_lg, dim=0) if loc_3d_lg else torch.empty((0, VOCAB_AA))
                d_tg = torch.cat(loc_dom_tg, dim=0) if loc_dom_tg else torch.empty((0,), dtype=torch.long)
                cal_p = compute_distributed_temperature_calibrated_bits(p_lg, d_tg, device=device)
                cal_c = compute_distributed_temperature_calibrated_bits(c_lg, d_tg, device=device)
                b_ext_3d_cal = float(cal_p["calibrated_bits_per_tok"] - cal_c["calibrated_bits_per_tok"])

            g_doms = [rec for _, rec in gather_indexed_objects(loc_dom_payloads)]
            if g_doms:
                contact_auroc = float(np.mean([r["zs_auroc"] for r in g_doms]))
                contact_p_at_l = float(np.mean([r["zs_p_at_l"] for r in g_doms]))
                f_r2s = [r["flow_r2"] for r in g_doms if "flow_r2" in r and math.isfinite(r["flow_r2"])]
                f_rmsds = [r["flow_rmsd"] for r in g_doms if "flow_rmsd" in r and math.isfinite(r["flow_rmsd"])]
                if f_r2s:
                    flow_r2 = float(np.mean(f_r2s))
                    flow_rmsd = float(np.mean(f_rmsds)) if f_rmsds else None

                # Domain-disjoint 75/25 ridge probe for burial R^2 across stem/loop1/loop2/final
                n_tr_d = max(1, int(0.75 * len(g_doms)))
                tr_doms = g_doms[:n_tr_d]
                te_doms = g_doms[n_tr_d:] if n_tr_d < len(g_doms) else g_doms
                tap_names = ("stem", "loop1", "loop2", "final")
                for t_i, t_nm in enumerate(tap_names):
                    x_tr_b = np.concatenate(
                        [r["taps_4"][t_i][r["cb_mask"]].astype(np.float64) for r in tr_doms], axis=0
                    )
                    y_tr_b = np.concatenate([r["bur_true"][r["cb_mask"]].astype(np.float64) for r in tr_doms], axis=0)
                    x_te_b = np.concatenate(
                        [r["taps_4"][t_i][r["cb_mask"]].astype(np.float64) for r in te_doms], axis=0
                    )
                    y_te_b = np.concatenate([r["bur_true"][r["cb_mask"]].astype(np.float64) for r in te_doms], axis=0)
                    w_b, _, _, b_b = _fit_contact_ridge_weights(x_tr_b, y_tr_b, l2_reg=25.0)
                    pred_b = x_te_b @ w_b + b_b
                    ss_r = float(np.sum((y_te_b - pred_b) ** 2))
                    ss_t = float(np.sum((y_te_b - y_te_b.mean()) ** 2)) + 1.0e-12
                    burial_by_tap[t_nm] = float(1.0 - ss_r / ss_t)

        # 3. MegaScale zero-shot signed ddG Spearman across all DDP ranks (S3.4 physical stability sign)
        ms_doc = bundle.load_megascale()
        ddg_seen_rho: float | None = None
        ddg_unseen_rho: float | None = None
        ddg_de_novo_rho: float | None = None
        ddg_ood_rho: float | None = None
        ddg_overall_rho: float | None = None
        ddg_by_stratum: dict[str, Any] = {}
        ddg_n_wt = 0
        if ms_doc is not None:
            ms_entries = parse_megascale_wt_entries(
                ms_doc,
                max_seq_len=int(raw_model.spec.max_seq_len),
                min_variants=3,
            )
            t_batches = build_canonical_batches(len(ms_entries), 1)
            my_t_batches = stripe_canonical_batches(t_batches, ctx.rank, ctx.world_size)
            loc_ms: list[tuple[int, tuple[str, float]]] = []
            for cb in my_t_batches:
                t_idx = int(cb.indices[0])
                entry = ms_entries[t_idx]
                wt_u8 = encode_aa_sequence(entry["wt_sequence"]).astype(np.int64)
                parsed_vars: list[tuple[int, int, int, float]] = [
                    (int(p0), int(AA_TO_ID[w_ch]), int(AA_TO_ID[m_ch]), float(y_val))
                    for p0, w_ch, m_ch, y_val in entry["variants"]
                ]
                uniq_sites = sorted({p[0] for p in parsed_vars})
                site_to_row = {s: idx for idx, s in enumerate(uniq_sites)}
                inp_w = np.repeat(wt_u8[None, :], len(uniq_sites), axis=0)
                inp_w[np.arange(len(uniq_sites)), uniq_sites] = MASK_AA_ID
                inp_wt = torch.from_numpy(inp_w).to(device=device, dtype=torch.long)
                val_wt = torch.ones_like(inp_wt, dtype=torch.bool)
                site_lp = np.zeros((len(uniq_sites), VOCAB_AA), dtype=np.float32)
                for s_start in range(0, len(uniq_sites), max(1, batch_size)):
                    s_end = min(len(uniq_sites), s_start + max(1, batch_size))
                    with ac_ctx:
                        o_w = raw_model(
                            inp_wt[s_start:s_end],
                            val_wt[s_start:s_end],
                            coords_xyz=None,
                            struct_mask=None,
                            local_geom=None,
                            z1_ids=None,
                            homolog_ids=None,
                            homolog_valid=None,
                        )
                    sub_sites = torch.tensor(uniq_sites[s_start:s_end], device=device, dtype=torch.long)
                    ar_s = torch.arange(s_end - s_start, device=device)
                    site_lp[s_start:s_end] = (
                        F.log_softmax(o_w.aa_logits[ar_s, sub_sites].float(), dim=-1).detach().cpu().numpy()
                    )
                # S3.4 signed physical stability convention: log P(mut) - log P(wt) vs MegaScale stability target
                preds_m = np.asarray(
                    [site_lp[site_to_row[p0], ma] - site_lp[site_to_row[p0], wa] for p0, wa, ma, _ in parsed_vars],
                    dtype=np.float64,
                )
                gts_m = np.asarray([vy for _, _, _, vy in parsed_vars], dtype=np.float64)
                rho_w = float(spearman_corr(preds_m, gts_m))
                loc_ms.append((t_idx, (str(entry["stratum"]), rho_w)))

            g_ms = [v for _, v in gather_indexed_objects(loc_ms)]
            if not g_ms:
                raise RuntimeError(
                    f"MegaScale evaluation scored 0 valid WT entries out of {len(ms_entries)} parsed domains."
                )
            ms_agg = aggregate_megascale_spearman_rows(g_ms)
            ddg_n_wt = int(ms_agg["n_wt_targets"])
            ddg_seen_rho = ms_agg["ddg_seen_spearman"]
            ddg_unseen_rho = ms_agg["ddg_unseen_spearman"]
            ddg_de_novo_rho = ms_agg["ddg_de_novo_spearman"]
            ddg_ood_rho = ms_agg["ddg_ood_unseen_and_de_novo_spearman"]
            ddg_overall_rho = ms_agg["ddg_overall_spearman"]
            ddg_by_stratum = dict(ms_agg["ddg_by_stratum"])
    finally:
        if was_training:
            raw_model.train()

    peak_bur = max(burial_by_tap.values())
    fin_bur = burial_by_tap["final"]
    b_ext_prim = b_ext_3d_cal if b_ext_3d_cal is not None else (b_ext_homolog_cal or 0.0)

    return {
        "epoch": int(epoch),
        "arm_id": arm_id,
        "H_train": h_tr_raw,
        "H_unseen_homolog": h_hom_raw,
        "H_unseen_homolog_at_T_uf": h_hom_at_t_uf,
        "H_unseen_fold": h_uf_raw,
        "H_unseen_fold_cal": h_uf_cal,
        "optimal_temperature": t_opt_uf,
        "Delta_cal": delta_cal,
        "guardrail_violated": bool(delta_cal > ONLINE_DELTA_CAL_GUARDRAIL),
        "delta_h_shared": float(LOG2_20 - h_uf_raw),
        "delta_h_shared_cal": float(LOG2_20 - h_uf_cal),
        "delta_h_family": float(h_uf_raw - h_hom_raw),
        "delta_h_family_cal": float(h_uf_cal - h_hom_at_t_uf),
        "delta_h_individual": float(h_hom_raw - h_tr_raw),
        "b_ext_3d_cal": b_ext_3d_cal,
        "b_ext_homolog_cal": b_ext_homolog_cal,
        "b_ext_primary_cal": float(b_ext_prim),
        "ddg_n_wt_targets": ddg_n_wt,
        "ddg_seen_spearman": ddg_seen_rho,
        "ddg_unseen_spearman": ddg_unseen_rho,
        "ddg_de_novo_spearman": ddg_de_novo_rho,
        "ddg_ood_unseen_and_de_novo_spearman": ddg_ood_rho,
        "ddg_overall_spearman": ddg_overall_rho,
        "ddg_by_stratum": ddg_by_stratum,
        "burial_r2_by_tap": burial_by_tap,
        "peak_burial_r2": float(peak_bur),
        "final_burial_r2": float(fin_bur),
        "erasure_drop": float(max(0.0, peak_bur - fin_bur)),
        "lr_contact_auroc": contact_auroc,
        "lr_contact_p_at_l": contact_p_at_l,
        "flow_pairwise_dist_r2": flow_r2,
        "flow_kabsch_rmsd_angstrom": flow_rmsd,
        "eval_wall_sec": round(time.perf_counter() - t0, 3),
    }


__all__ = [
    "FamilyHomologBank",
    "aggregate_megascale_spearman_rows",
    "evaluate_natural_panmodal_milestone",
    "evaluate_pure_random_track",
    "evaluate_synthetic_arena_milestone",
    "evaluate_synthetic_ddg_ddp",
    "evaluate_synthetic_probes_contacts_and_flow_ddp",
    "extract_e_gen_and_window",
    "fit_hill_saturation_curve",
    "is_near_identical_homolog_sequence",
    "is_near_identical_homolog_tokens",
    "kabsch_rmsd_angstrom",
    "normalize_megascale_stratum",
    "parse_megascale_wt_entries",
    "unwrap_arena_model",
]
