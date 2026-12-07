"""Natural protein iso-P_total vocabulary & BPE benchmark (V=20, 400, 8000, BPE-1024, BPE-4096).

Provides:
  1. Deterministic lossless tokenizers for ``aa20``, ``dipeptide400``, ``tripeptide8000``,
     ``bpe1024``, and ``bpe4096`` (BPE trained strictly on natural ``train`` sequences only)
     with exact ``(aa_start, aa_end)`` character spans per token.
  2. Strict iso-``P_total`` architecture matcher tuning ``(d_model, n_layers, n_heads, d_ff)``
     per vocabulary so ``P_total = P_trunk + P_emb`` matches ``8.0M`` / ``35.0M`` within ``<2%``.
  3. Exact ``bits / amino-acid residue`` (``sequence_nll_bits / L_AA``) evaluation for
     ``H_train``, ``H_unseen_homolog``, ``H_unseen_fold``, ``H_cal``, and ``Delta_cal``.
  4. Exact whole-sequence log-likelihood difference (``log P(mut) - log P(wt)``) evaluation for
     MegaScale ddG and ProteinGym substitutions under AR, MLM-15%, and MDM-16.
  5. Residue-level hidden-state projection (broadcasting subword hidden states onto constituent
     AA spans) enabling direct 3D linear probing (``Burial R^2`` and ``Long-Range Contacts``).
"""
from __future__ import annotations

import contextlib
import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..distributed_eval import (
    all_reduce_sum_f64,
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
    gather_indexed_objects,
    lpt_partition_indices,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from .evaluation import (
    _parse_mut_string,
    _safe_spearman,
)
from .model import VariableLengthProteinTransformer
from .spec import (
    AA20,
    AA_TO_ID,
    LN2,
    LOG2_20,
    ScaleSpec,
    canonicalize_objective,
    default_mask_rate_for_objective,
    is_fixed_mask_objective,
    objective_display_name,
)

VOCAB_NATURAL_MODES: tuple[str, ...] = (
    "aa20",
    "dipeptide400",
    "tripeptide8000",
    "bpe1024",
    "bpe4096",
)

ISO_TARGET_TOTAL_PARAMS: dict[str, int] = {
    "8m": 8_000_000,
    "35m": 35_000_000,
}

# --------------------------------------------------------------------------- #
# 1. Deterministic Lossless Protein Subword Tokenizers with Exact AA Spans
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TokenizedSequence:
    """Lossless subword tokenization carrying exact ``(aa_start, aa_end)`` spans."""

    token_ids: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    aa_length: int

    @property
    def token_length(self) -> int:
        return len(self.token_ids)


class NaturalProteinTokenizer:
    """Deterministic lossless protein tokenizer supporting aa20, k-mers (400/8000), and BPE."""

    def __init__(
        self,
        mode: str,
        id_to_token: Sequence[str],
        *,
        merges: Sequence[tuple[str, str]] = (),
        bpe_train_meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.mode = str(mode).strip().lower()
        if self.mode not in VOCAB_NATURAL_MODES:
            raise ValueError(f"Unsupported vocab mode {mode!r}; expected {VOCAB_NATURAL_MODES}")
        self.id_to_token: tuple[str, ...] = tuple(str(t) for t in id_to_token)
        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}
        if len(self.token_to_id) != len(self.id_to_token):
            raise ValueError("Duplicate tokens in vocabulary")
        self.merges: tuple[tuple[str, str], ...] = tuple((str(a), str(b)) for a, b in merges)
        self.merge_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self.bpe_train_meta: dict[str, Any] = dict(bpe_train_meta or {})

    @property
    def output_vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def bos_token_id(self) -> int:
        return self.output_vocab_size

    @property
    def mask_token_id(self) -> int:
        return self.output_vocab_size + 1

    @property
    def pad_token_id(self) -> int:
        return self.output_vocab_size + 2

    @property
    def input_vocab_size(self) -> int:
        return self.output_vocab_size + 3

    def encode(self, sequence: str) -> TokenizedSequence:
        """Encode canonical 20-AA sequence into token IDs and exact ``(aa_start, aa_end)`` spans."""
        seq = sequence.strip().upper()
        if not seq:
            raise ValueError("Cannot tokenize empty sequence")
        for idx, ch in enumerate(seq):
            if ch not in AA_TO_ID:
                raise ValueError(f"Non-canonical AA {ch!r} at pos {idx}")

        n = len(seq)
        if self.mode == "aa20":
            ids = tuple(AA_TO_ID[ch] for ch in seq)
            spans = tuple((i, i + 1) for i in range(n))
            return TokenizedSequence(token_ids=ids, spans=spans, aa_length=n)

        if self.mode in ("dipeptide400", "tripeptide8000"):
            k = 2 if self.mode == "dipeptide400" else 3
            ids_list: list[int] = []
            spans_list: list[tuple[int, int]] = []
            i = 0
            while i + k <= n:
                tok = seq[i : i + k]
                ids_list.append(self.token_to_id[tok])
                spans_list.append((i, i + k))
                i += k
            while i < n:
                tok = seq[i : i + 1]
                ids_list.append(self.token_to_id[tok])
                spans_list.append((i, i + 1))
                i += 1
            return TokenizedSequence(
                token_ids=tuple(ids_list),
                spans=tuple(spans_list),
                aa_length=n,
            )

        # BPE greedy merge-rank application preserving exact AA character spans
        pieces, spans_bpe = _bpe_merge_linked(seq, self.merge_ranks)
        ids_bpe = tuple(self.token_to_id[p] for p in pieces)
        return TokenizedSequence(token_ids=ids_bpe, spans=tuple(spans_bpe), aa_length=n)

    def decode(self, token_ids: Sequence[int]) -> str:
        """Exact lossless decode back to canonical amino-acid sequence."""
        out: list[str] = []
        for tid in token_ids:
            t = int(tid)
            if t == self.pad_token_id:
                break
            if not (0 <= t < self.output_vocab_size):
                raise ValueError(f"Cannot decode special/invalid token id {t}")
            out.append(self.id_to_token[t])
        return "".join(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "output_vocab_size": self.output_vocab_size,
            "input_vocab_size": self.input_vocab_size,
            "bos_token_id": self.bos_token_id,
            "mask_token_id": self.mask_token_id,
            "pad_token_id": self.pad_token_id,
            "id_to_token": list(self.id_to_token),
            "merges": [[a, b] for a, b in self.merges],
            "bpe_train_meta": self.bpe_train_meta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NaturalProteinTokenizer:
        return cls(
            mode=str(data["mode"]),
            id_to_token=list(data["id_to_token"]),
            merges=[(str(a), str(b)) for a, b in data.get("merges", ())],
            bpe_train_meta=data.get("bpe_train_meta"),
        )


def _bpe_merge_linked(
    seq: str,
    merge_ranks: Mapping[tuple[str, str], int],
) -> tuple[list[str], list[tuple[int, int]]]:
    """Exact rank-batched O(L log L) BPE merge preserving bit-identical spans and tie-breaking."""
    n = len(seq)
    if n == 0:
        return [], []
    if n == 1 or not merge_ranks:
        return list(seq), [(i, i + 1) for i in range(n)]

    tok = list(seq)
    span_end = [i + 1 for i in range(n)]
    prv = [i - 1 for i in range(n)]
    nxt = [i + 1 for i in range(n)]
    nxt[n - 1] = -1
    alive = [True] * n

    heap: list[tuple[int, int, int, int, int]] = []
    for i in range(n - 1):
        r = merge_ranks.get((tok[i], tok[i + 1]))
        if r is not None:
            heap.append((r, i, i + 1, i + 1, i + 2))
    if not heap:
        return tok, [(i, i + 1) for i in range(n)]
    heapq.heapify(heap)

    while heap:
        best_rank: int | None = None
        first_valid: tuple[int, int] | None = None
        while heap:
            rk, li, le, ri, re_ = heapq.heappop(heap)
            if alive[li] and alive[ri] and nxt[li] == ri and span_end[li] == le and span_end[ri] == re_:
                best_rank = rk
                first_valid = (li, ri)
                break
        if best_rank is None or first_valid is None:
            break

        candidates: list[tuple[int, int]] = [first_valid]
        while heap and heap[0][0] == best_rank:
            rk, li, le, ri, re_ = heapq.heappop(heap)
            if alive[li] and alive[ri] and nxt[li] == ri and span_end[li] == le and span_end[ri] == re_:
                candidates.append((li, ri))

        merged_lefts: list[int] = []
        for li, ri in candidates:
            if not (alive[li] and alive[ri] and nxt[li] == ri):
                continue
            tok[li] = tok[li] + tok[ri]
            span_end[li] = span_end[ri]
            alive[ri] = False
            nn = nxt[ri]
            nxt[li] = nn
            if nn != -1:
                prv[nn] = li
            merged_lefts.append(li)

        merged_set = set(merged_lefts)
        for li in merged_lefts:
            if not alive[li]:
                continue
            pl = prv[li]
            if pl != -1 and alive[pl] and pl not in merged_set:
                r_l = merge_ranks.get((tok[pl], tok[li]))
                if r_l is not None:
                    heapq.heappush(heap, (r_l, pl, span_end[pl], li, span_end[li]))
            nr = nxt[li]
            if nr != -1 and alive[nr]:
                r_r = merge_ranks.get((tok[li], tok[nr]))
                if r_r is not None:
                    heapq.heappush(heap, (r_r, li, span_end[li], nr, span_end[nr]))

    out_pieces: list[str] = []
    out_spans: list[tuple[int, int]] = []
    cur = 0
    while cur != -1:
        out_pieces.append(tok[cur])
        out_spans.append((cur, span_end[cur]))
        cur = nxt[cur]
    return out_pieces, out_spans


def _build_fixed_kmer_vocab(k: int) -> list[str]:
    if k == 1:
        return list(AA20)
    if k == 2:
        # 400 canonical dipeptides + 20 single-AA remainder tokens for odd-length sequences
        return [a + b for a in AA20 for b in AA20] + list(AA20)
    if k == 3:
        # 8000 canonical tripeptides + 20 single-AA remainder tokens for L % 3 != 0
        return [a + b + c for a in AA20 for b in AA20 for c in AA20] + list(AA20)
    raise ValueError(f"Unsupported fixed k-mer size {k}")


def train_protein_bpe_tokenizer(
    train_sequences: Sequence[str],
    *,
    target_vocab_size: int,
    mode: str | None = None,
    max_train_sequences: int = 50_000,
    seed: int = 20261128,
) -> NaturalProteinTokenizer:
    """Train deterministic protein BPE strictly on natural ``train_sequences`` only.

    Uses an indexed word-counter + max-heap over adjacent symbol pairs so training BPE-1024 /
    BPE-4096 on tens of thousands of natural proteins completes quickly with deterministic
    lexicographic tie-breaking.
    """
    v_target = int(target_vocab_size)
    if v_target < 21:
        raise ValueError(f"BPE target_vocab_size must be >= 21, got {v_target}")
    if not train_sequences:
        raise ValueError("Cannot train BPE on empty train_sequences")

    eff_mode = mode or (f"bpe{v_target}" if f"bpe{v_target}" in VOCAB_NATURAL_MODES else "bpe1024")
    seqs = [s.strip().upper() for s in train_sequences if s and s.strip()]
    if len(seqs) > int(max_train_sequences):
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(len(seqs), size=int(max_train_sequences), replace=False)
        seqs = [seqs[int(i)] for i in sorted(idx)]

    # Represent each unique sequence as a list of symbols with multiplicity
    seq_counts = Counter(seqs)
    words: list[list[str]] = []
    weights: list[int] = []
    for s, cnt in sorted(seq_counts.items()):
        words.append(list(s))
        weights.append(int(cnt))

    vocab: list[str] = list(AA20)
    vocab_set = set(vocab)
    merges: list[tuple[str, str]] = []

    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)
    for w_idx, syms in enumerate(words):
        w_wt = weights[w_idx]
        for j in range(len(syms) - 1):
            pair = (syms[j], syms[j + 1])
            pair_counts[pair] += w_wt
            pair_to_words[pair].add(w_idx)

    # Max-heap storing (-count, pair) for deterministic lexicographic tie-breaking on equal counts
    heap: list[tuple[int, tuple[str, str]]] = [
        (-cnt, pair) for pair, cnt in pair_counts.items() if cnt > 0
    ]
    heapq.heapify(heap)

    n_merges_needed = v_target - len(vocab)
    for _ in range(n_merges_needed):
        best_pair: tuple[str, str] | None = None
        while heap:
            neg_cnt, cand_pair = heapq.heappop(heap)
            cur_cnt = pair_counts.get(cand_pair, 0)
            if cur_cnt <= 0:
                continue
            if -neg_cnt != cur_cnt:
                heapq.heappush(heap, (-cur_cnt, cand_pair))
                continue
            best_pair = cand_pair
            break
        if best_pair is None:
            break

        a, b = best_pair
        merged_tok = a + b
        merges.append(best_pair)
        if merged_tok not in vocab_set:
            vocab.append(merged_tok)
            vocab_set.add(merged_tok)

        affected_words = list(pair_to_words.pop(best_pair, ()))
        dirty_pairs: set[tuple[str, str]] = set()
        for w_idx in affected_words:
            syms = words[w_idx]
            m = len(syms)
            if m < 2:
                continue
            first_j = -1
            for j in range(m - 1):
                if syms[j] == a and syms[j + 1] == b:
                    first_j = j
                    break
            if first_j < 0:
                continue

            w_wt = weights[w_idx]
            in_merge = [False] * m
            new_syms: list[str] = syms[:first_j]
            new_is_merged: list[bool] = [False] * first_j
            j = first_j
            while j < m:
                if j + 1 < m and syms[j] == a and syms[j + 1] == b:
                    in_merge[j] = True
                    in_merge[j + 1] = True
                    new_syms.append(merged_tok)
                    new_is_merged.append(True)
                    j += 2
                else:
                    new_syms.append(syms[j])
                    new_is_merged.append(False)
                    j += 1

            start_idx = max(0, first_j - 1)
            for k in range(start_idx, m - 1):
                if in_merge[k] or in_merge[k + 1]:
                    p_old = (syms[k], syms[k + 1])
                    pair_counts[p_old] -= w_wt
                    dirty_pairs.add(p_old)

            words[w_idx] = new_syms
            nm = len(new_syms)
            for u in range(start_idx, nm - 1):
                if new_is_merged[u] or new_is_merged[u + 1]:
                    p_new = (new_syms[u], new_syms[u + 1])
                    pair_counts[p_new] += w_wt
                    pair_to_words[p_new].add(w_idx)
                    dirty_pairs.add(p_new)

        pair_counts[best_pair] = 0
        for dp in dirty_pairs:
            cnt_dp = pair_counts.get(dp, 0)
            if cnt_dp > 0:
                heapq.heappush(heap, (-cnt_dp, dp))

    return NaturalProteinTokenizer(
        mode=eff_mode,
        id_to_token=vocab,
        merges=merges,
        bpe_train_meta={
            "n_train_sequences_used": len(seqs),
            "target_vocab_size": v_target,
            "realized_vocab_size": len(vocab),
            "n_merges": len(merges),
            "seed": int(seed),
        },
    )


def build_natural_tokenizer(
    mode: str,
    *,
    train_sequences: Sequence[str] | None = None,
    seed: int = 20261128,
) -> NaturalProteinTokenizer:
    """Factory constructing any of the 5 natural protein vocabularies."""
    m = str(mode).strip().lower()
    if m == "aa20":
        return NaturalProteinTokenizer("aa20", _build_fixed_kmer_vocab(1))
    if m == "dipeptide400":
        return NaturalProteinTokenizer("dipeptide400", _build_fixed_kmer_vocab(2))
    if m == "tripeptide8000":
        return NaturalProteinTokenizer("tripeptide8000", _build_fixed_kmer_vocab(3))
    if m == "bpe1024":
        if train_sequences is None:
            raise ValueError("bpe1024 requires train_sequences strictly from training split")
        return train_protein_bpe_tokenizer(train_sequences, target_vocab_size=1024, mode="bpe1024", seed=seed)
    if m == "bpe4096":
        if train_sequences is None:
            raise ValueError("bpe4096 requires train_sequences strictly from training split")
        return train_protein_bpe_tokenizer(train_sequences, target_vocab_size=4096, mode="bpe4096", seed=seed)
    raise ValueError(f"Unsupported vocab mode {mode!r}; expected {VOCAB_NATURAL_MODES}")


# --------------------------------------------------------------------------- #
# 2. Strict Iso-P_total Architecture Matcher (<2% total parameter tolerance)
# --------------------------------------------------------------------------- #


def exact_total_params_for_vocab(
    *,
    n_layers: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    input_vocab_size: int,
    output_vocab_size: int,
) -> tuple[int, int, int]:
    """Return ``(p_non_emb, p_emb, p_total)`` matching VariableLengthProteinTransformer exactly."""
    head_dim = d_model // n_heads
    per_layer = (
        4 * (d_model ** 2)
        + 3 * d_model * d_ff
        + 2 * d_model
        + 2 * head_dim
    )
    p_non_emb = n_layers * per_layer + d_model
    p_emb = (int(input_vocab_size) + int(output_vocab_size)) * d_model
    return int(p_non_emb), int(p_emb), int(p_non_emb + p_emb)


def match_iso_total_param_scale_spec(
    target_scale_id: str,
    *,
    input_vocab_size: int,
    output_vocab_size: int,
    vocab_mode: str = "custom",
    rel_tol: float = 0.02,
) -> tuple[ScaleSpec, dict[str, Any]]:
    """Tune ``(d_model, n_layers, n_heads, d_ff)`` so ``P_total`` matches ``8.0M`` or ``35.0M`` within ``<2%``.

    Balances depth/width cleanly (preferring standard aspect ratios ``d_ff ~= 8/3 * d_model``,
    even ``head_dim in {32, 48, 64}``, ``n_layers >= 3``) while strictly enforcing
    ``|P_total - target| / target < rel_tol``.
    """
    key = str(target_scale_id).strip().lower()
    if key not in ISO_TARGET_TOTAL_PARAMS:
        raise ValueError(f"target_scale_id must be one of {tuple(ISO_TARGET_TOTAL_PARAMS)}, got {target_scale_id!r}")
    target_total = int(ISO_TARGET_TOTAL_PARAMS[key])
    base_lr = 1.2e-3 if key == "8m" else 8.0e-4
    max_bs = 256 if key == "8m" else 128

    d_candidates = (
        [192, 224, 256, 288, 320, 352, 384]
        if key == "8m"
        else [320, 384, 448, 480, 512, 576, 640]
    )
    layer_range = range(3, 13) if key == "8m" else range(5, 19)

    best: tuple[float, ScaleSpec, dict[str, Any]] | None = None
    for d_model in d_candidates:
        # Choose clean head_dim (prefer 64, then 32/48)
        head_opts = [h for h in (d_model // 64, d_model // 32, d_model // 48) if h >= 2 and d_model % h == 0 and (d_model // h) % 2 == 0]
        if not head_opts:
            continue
        n_heads = head_opts[0]
        head_dim = d_model // n_heads
        p_emb = (int(input_vocab_size) + int(output_vocab_size)) * d_model
        if p_emb >= target_total * 0.85:
            continue
        rem_trunk = target_total - p_emb

        for n_layers in layer_range:
            # Solve for d_ff such that n_layers * (4 d^2 + 3 d d_ff + 2 d + 2 head_dim) + d ~= rem_trunk
            fixed_per_layer = 4 * (d_model ** 2) + 2 * d_model + 2 * head_dim
            avail_ff_total = rem_trunk - d_model - n_layers * fixed_per_layer
            if avail_ff_total <= 0:
                continue
            ideal_d_ff = avail_ff_total / float(3 * n_layers * d_model)
            # Keep SwiGLU expansion ratio in a clean modern Transformer range [1.5, 4.0]
            if not (1.5 * d_model <= ideal_d_ff <= 4.0 * d_model):
                continue
            d_ff = max(64, int(round(ideal_d_ff / 32.0)) * 32)
            p_ne, p_e, p_tot = exact_total_params_for_vocab(
                n_layers=n_layers,
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                input_vocab_size=input_vocab_size,
                output_vocab_size=output_vocab_size,
            )
            rel_err = abs(p_tot - target_total) / float(target_total)
            # Prefer small rel_err, SwiGLU ratio close to 8/3, and reasonable trunk fraction
            ratio_pen = abs((d_ff / float(d_model)) - (8.0 / 3.0)) * 0.005
            depth_pen = abs(n_layers - (6 if key == "8m" else 11)) * 0.0005
            score = rel_err + ratio_pen + depth_pen

            if best is None or score < best[0]:
                spec = ScaleSpec(
                    scale_id=f"{key}_{vocab_mode}_iso",
                    nominal_params=target_total,
                    n_layers=n_layers,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    base_lr=base_lr,
                    max_batch_size=max_bs,
                )
                meta = {
                    "target_scale_id": key,
                    "vocab_mode": vocab_mode,
                    "target_total_params": target_total,
                    "n_params_non_embedding": p_ne,
                    "n_params_embedding": p_e,
                    "n_params_total": p_tot,
                    "embedding_param_fraction": float(p_e) / float(p_tot),
                    "total_param_rel_error": float(rel_err),
                }
                best = (score, spec, meta)

    if best is None or best[2]["total_param_rel_error"] >= float(rel_tol):
        err_val = None if best is None else best[2]["total_param_rel_error"]
        raise ValueError(
            f"Could not match iso-P_total={target_total} within rel_tol={rel_tol} for "
            f"vocab ({input_vocab_size}, {output_vocab_size}); best rel_err={err_val}"
        )
    return best[1], best[2]


# --------------------------------------------------------------------------- #
# 3. Variable-Vocab Packed Token Store, Training Batching, and bits/AA Eval
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SubwordSequenceStore:
    """Contiguous int32 token store preserving exact AA lengths for bits/AA-residue normalization."""

    tokens_flat: np.ndarray     # int32 (total_subword_tokens,)
    offsets: np.ndarray         # int64 (n_sequences + 1,)
    token_lengths: np.ndarray   # int32 (n_sequences,)
    aa_lengths: np.ndarray      # int32 (n_sequences,)
    pad_token_id: int

    @property
    def n_sequences(self) -> int:
        return int(self.token_lengths.size)

    @property
    def total_subword_tokens(self) -> int:
        return int(self.tokens_flat.size)

    @property
    def total_aa_residues(self) -> int:
        return int(self.aa_lengths.sum())

    @classmethod
    def from_sequences(
        cls,
        sequences: Sequence[str],
        tokenizer: NaturalProteinTokenizer,
    ) -> SubwordSequenceStore:
        enc = [tokenizer.encode(s) for s in sequences]
        n_seq = len(enc)
        tok_lens = np.asarray([e.token_length for e in enc], dtype=np.int32)
        aa_lens = np.asarray([e.aa_length for e in enc], dtype=np.int32)
        offsets = np.zeros(n_seq + 1, dtype=np.int64)
        if n_seq > 0:
            np.cumsum(tok_lens, out=offsets[1:])
            flat = np.concatenate([np.asarray(e.token_ids, dtype=np.int32) for e in enc])
        else:
            flat = np.zeros(0, dtype=np.int32)
        return cls(
            tokens_flat=flat,
            offsets=offsets,
            token_lengths=tok_lens,
            aa_lengths=aa_lens,
            pad_token_id=tokenizer.pad_token_id,
        )

    def collate_indices(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        device: torch.device | str | None = None,
        pad_to_multiple: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.size)
        if bsz == 0:
            raise ValueError("Cannot collate empty index batch")
        t_lens = self.token_lengths[idx_arr]
        aa_lens = self.aa_lengths[idx_arr]
        max_len = int(t_lens.max())
        padded_len = (
            ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
            if pad_to_multiple > 1
            else max_len
        )
        buf = np.full((bsz, padded_len), int(self.pad_token_id), dtype=np.int32)
        for row_i, seq_idx in enumerate(idx_arr):
            s = int(self.offsets[seq_idx])
            e = int(self.offsets[seq_idx + 1])
            buf[row_i, : e - s] = self.tokens_flat[s:e]
        return (
            torch.from_numpy(buf).to(device=device, dtype=torch.long),
            torch.from_numpy(t_lens.astype(np.int64, copy=False)).to(device=device, dtype=torch.long),
            torch.from_numpy(aa_lens.astype(np.int64, copy=False)).to(device=device, dtype=torch.long),
        )


@dataclass(frozen=True)
class SubwordPreparedBatch:
    objective: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    targets: torch.Tensor
    loss_mask: torch.Tensor
    n_loss_per_seq: torch.Tensor
    token_lengths: torch.Tensor
    aa_lengths: torch.Tensor


def prepare_subword_objective_batch(
    objective: str,
    batch_tokens: torch.Tensor,
    token_lengths: torch.Tensor,
    aa_lengths: torch.Tensor,
    *,
    tokenizer: NaturalProteinTokenizer,
    mask_fraction: float | None = None,
    generator: torch.Generator | None = None,
) -> SubwordPreparedBatch:
    """Prepare variable-length subword batch for AR, fixed-rate MLM, or OA-Uniform MDM."""
    canon = canonicalize_objective(objective)
    bsz, max_len = batch_tokens.shape
    device = batch_tokens.device
    pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
    valid = pos < token_lengths.unsqueeze(1)
    pad_id = tokenizer.pad_token_id
    bos_id = tokenizer.bos_token_id
    mask_id = tokenizer.mask_token_id

    if canon == "ar":
        targets = torch.where(valid, batch_tokens, pad_id)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        input_ids[:, 0] = bos_id
        if max_len > 1:
            shifted_valid = pos[:, 1:] < token_lengths.unsqueeze(1)
            input_ids[:, 1:] = torch.where(shifted_valid, batch_tokens[:, :-1], pad_id)
        return SubwordPreparedBatch(
            objective="ar",
            input_ids=input_ids,
            attention_mask=valid,
            targets=targets,
            loss_mask=valid,
            n_loss_per_seq=token_lengths,
            token_lengths=token_lengths,
            aa_lengths=aa_lengths,
        )

    if is_fixed_mask_objective(canon):
        rate = float(mask_fraction) if mask_fraction is not None else default_mask_rate_for_objective(canon)
        k_mask = torch.clamp(
            torch.round(token_lengths.float() * rate).long(),
            min=1,
        )
        k_mask = torch.minimum(k_mask, token_lengths)
    elif canon == "oa_uniform":
        perm = torch.randperm(bsz, device=device, generator=generator, dtype=torch.long).float()
        jitter = torch.rand(bsz, device=device, generator=generator, dtype=torch.float32)
        u = (perm + jitter) / float(bsz)
        k_mask = torch.clamp(torch.floor(u * token_lengths.float()).long() + 1, min=1)
        k_mask = torch.minimum(k_mask, token_lengths)
    else:
        raise ValueError(f"Unsupported objective {objective!r}")

    noise = torch.rand((bsz, max_len), device=device, generator=generator, dtype=torch.float32)
    prio = torch.where(valid, noise, torch.full_like(noise, 2.0))
    order = torch.argsort(prio, dim=-1)
    loss_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    loss_mask.scatter_(1, order, pos < k_mask.unsqueeze(1))
    loss_mask = loss_mask & valid

    targets = torch.where(valid, batch_tokens, pad_id)
    input_ids = torch.where(loss_mask, mask_id, targets)
    return SubwordPreparedBatch(
        objective=canon,
        input_ids=input_ids,
        attention_mask=valid,
        targets=targets,
        loss_mask=loss_mask,
        n_loss_per_seq=k_mask,
        token_lengths=token_lengths,
        aa_lengths=aa_lengths,
    )


def compute_subword_objective_loss(
    logits: torch.Tensor,
    prepared: SubwordPreparedBatch,
) -> torch.Tensor:
    """Compute exact fp32 subword objective loss in nats/subword-token (OA-Uniform length-weighted)."""
    safe_t = torch.where(prepared.loss_mask, prepared.targets, torch.zeros_like(prepared.targets))
    tok_ce = F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none")
    masked_ce = torch.where(prepared.loss_mask, tok_ce, torch.zeros_like(tok_ce))
    canon = canonicalize_objective(prepared.objective)
    if canon == "oa_uniform":
        per_seq = masked_ce.sum(dim=-1) / prepared.n_loss_per_seq.float().clamp(min=1.0)
        weights = prepared.token_lengths.float()
        return (per_seq * weights).sum() / weights.sum().clamp(min=1.0)
    return masked_ce.sum() / prepared.loss_mask.sum().float().clamp(min=1.0)


@torch.no_grad()
def evaluate_subword_split_bits_per_aa(
    model: nn.Module,
    store: SubwordSequenceStore,
    tokenizer: NaturalProteinTokenizer,
    *,
    objective: str,
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = 16,
    eval_seed: int = 20261129,
    eval_temperature_calibration: bool = True,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate split entropy strictly in ``bits / amino-acid residue`` (``sequence_nll_bits / L_AA``).

    Also computes exact Eq. (3b) scalar temperature calibration ``H_cal`` and ``Delta_cal``
    strictly converted to ``bits / AA residue``.
    """
    canon = canonicalize_objective(objective)
    if store.n_sequences == 0:
        raise ValueError("Cannot evaluate empty SubwordSequenceStore")
    ctx = resolve_eval_dist_context(rank, world_size)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    autocast_ctx: Any = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (precision == "bf16" and device.type == "cuda")
        else contextlib.nullcontext()
    )

    order = np.argsort(store.token_lengths, kind="mergesort")
    all_batches = build_canonical_batches(store.n_sequences, batch_size, order_idx=order)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
    total_seq_nll_bits = 0.0
    total_aa_residues = 0
    total_subword_tokens = 0

    cal_logits_chunks: list[torch.Tensor] = []
    cal_targets_chunks: list[torch.Tensor] = []
    cal_weights_chunks: list[torch.Tensor] = []
    total_cal_aa_denom = 0.0

    try:
        for cb in my_batches:
            start = int(cb.start)
            b_idx = cb.indices
            tokens, tok_lens, aa_lens = store.collate_indices(b_idx, device=device, pad_to_multiple=8)
            bsz, max_len = tokens.shape
            pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < tok_lens.unsqueeze(1)

            if canon == "ar":
                prep = prepare_subword_objective_batch(
                    "ar", tokens, tok_lens, aa_lens, tokenizer=tokenizer
                )
                with autocast_ctx:
                    logits = model(prep.input_ids, prep.attention_mask, right_padded=True)
                safe_t = torch.where(prep.loss_mask, prep.targets, torch.zeros_like(prep.targets))
                tok_bits = (
                    F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").double()
                    / LN2
                )
                tok_bits = torch.where(prep.loss_mask, tok_bits, torch.zeros_like(tok_bits))
                total_seq_nll_bits += float(tok_bits.sum().item())
                total_aa_residues += int(aa_lens.sum().item())
                total_subword_tokens += int(tok_lens.sum().item())

                if eval_temperature_calibration:
                    # Each valid subword token contributes 1.0 to sequence NLL; dividing sum by total_aa_residues gives bits/AA
                    cal_logits_chunks.append(logits[prep.loss_mask].detach().to(device="cpu", dtype=torch.float16))
                    cal_targets_chunks.append(safe_t[prep.loss_mask].detach().to(device="cpu", dtype=torch.int32))
                    cal_weights_chunks.append(
                        torch.ones(int(prep.loss_mask.sum().item()), dtype=torch.float32)
                    )
                    total_cal_aa_denom += float(aa_lens.sum().item())
            else:
                gen = torch.Generator(device=device)
                gen.manual_seed(int(eval_seed) + start * 97)
                seq_bits_accum = torch.zeros(bsz, dtype=torch.float64, device=device)
                rate = default_mask_rate_for_objective(canon)
                for draw_i in range(int(n_draws)):
                    if is_fixed_mask_objective(canon):
                        k_mask = torch.clamp(torch.round(tok_lens.float() * rate).long(), min=1)
                        k_mask = torch.minimum(k_mask, tok_lens)
                    else:
                        # Stratified 16-stratum OA-ARDM mask count across [1, T_i]
                        u_val = (float(draw_i) + 0.5) / float(n_draws)
                        k_mask = torch.clamp(
                            torch.floor(torch.full_like(tok_lens, u_val, dtype=torch.float32) * tok_lens.float()).long() + 1,
                            min=1,
                        )
                        k_mask = torch.minimum(k_mask, tok_lens)
                    noise = torch.rand((bsz, max_len), device=device, generator=gen, dtype=torch.float32)
                    prio = torch.where(valid, noise, torch.full_like(noise, 2.0))
                    ord_p = torch.argsort(prio, dim=-1)
                    mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
                    mask.scatter_(1, ord_p, pos < k_mask.unsqueeze(1))
                    mask = mask & valid
                    inp = torch.where(mask, tokenizer.mask_token_id, torch.where(valid, tokens, tokenizer.pad_token_id))
                    with autocast_ctx:
                        logits = model(inp, valid, right_padded=True)
                    safe_t = torch.where(mask, tokens, torch.zeros_like(tokens))
                    tok_bits = (
                        F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").double()
                        / LN2
                    )
                    tok_bits = torch.where(mask, tok_bits, torch.zeros_like(tok_bits))
                    # Unbiased per-sequence NLL estimate in bits = T_i * (1 / k_i) * sum_{masked} tok_bits
                    draw_seq_bits = tok_lens.double() * (tok_bits.sum(dim=-1) / k_mask.double().clamp(min=1.0))
                    seq_bits_accum += draw_seq_bits

                    if eval_temperature_calibration:
                        # Per-masked-position weight so weighted sum / (n_draws * total_aa) = bits/AA
                        w_pos = (tok_lens.float() / k_mask.float().clamp(min=1.0)).unsqueeze(1).expand_as(mask)
                        cal_logits_chunks.append(logits[mask].detach().to(device="cpu", dtype=torch.float16))
                        cal_targets_chunks.append(safe_t[mask].detach().to(device="cpu", dtype=torch.int32))
                        cal_weights_chunks.append(w_pos[mask].detach().to(device="cpu", dtype=torch.float32))
                        total_cal_aa_denom += float(aa_lens.sum().item())

                total_seq_nll_bits += float((seq_bits_accum / float(n_draws)).sum().item())
                total_aa_residues += int(aa_lens.sum().item())
                total_subword_tokens += int(tok_lens.sum().item())

        local_lg: torch.Tensor | None = torch.cat(cal_logits_chunks, dim=0) if cal_logits_chunks else None
        local_tg: torch.Tensor | None = torch.cat(cal_targets_chunks, dim=0).long() if cal_targets_chunks else None
        local_w: torch.Tensor | None = torch.cat(cal_weights_chunks, dim=0) if cal_weights_chunks else None
        local_w_sum = float(local_w.double().sum().item()) if local_w is not None else 0.0

        red = all_reduce_sum_f64(
            [
                total_seq_nll_bits,
                float(total_aa_residues),
                float(total_subword_tokens),
                total_cal_aa_denom,
                local_w_sum,
            ],
            device=device,
            is_distributed=ctx.is_distributed,
        )
        total_seq_nll_bits = float(red[0])
        total_aa_residues = int(round(float(red[1])))
        total_subword_tokens = int(round(float(red[2])))
        global_cal_aa_denom = float(red[3])
        global_w_sum = float(red[4])

        raw_bits_per_aa = float(total_seq_nll_bits / float(max(1, total_aa_residues)))
        mean_tokens_per_aa = float(total_subword_tokens) / float(max(1, total_aa_residues))

        cal_res: dict[str, Any] = {
            "H_raw_bits_per_aa": raw_bits_per_aa,
            "H_cal_bits_per_aa": raw_bits_per_aa,
            "Delta_cal_bits_per_aa": 0.0,
            "T_opt": 1.0,
        }
        if eval_temperature_calibration and global_cal_aa_denom > 0.0 and global_w_sum > 0.0:
            # compute_distributed_temperature_calibrated_bits normalizes by sum(weights);
            # scale by (global_w_sum / global_cal_aa_denom) to obtain exact bits / AA residue!
            cal_raw = compute_distributed_temperature_calibrated_bits(
                local_lg,
                local_tg,
                weights=local_w,
                device=device,
                is_distributed=ctx.is_distributed,
            )
            scale_to_aa = global_w_sum / float(global_cal_aa_denom)
            h_raw_aa = float(cal_raw["raw_bits_per_tok"]) * scale_to_aa
            h_cal_aa = float(cal_raw["calibrated_bits_per_tok"]) * scale_to_aa
            delta_cal_aa = float(max(0.0, h_raw_aa - h_cal_aa))
            cal_res = {
                "H_raw_bits_per_aa": raw_bits_per_aa,
                "H_cal_bits_per_aa": h_cal_aa,
                "Delta_cal_bits_per_aa": delta_cal_aa,
                "T_opt": float(cal_raw["optimal_temperature"]),
            }

        return {
            "objective": canon,
            "paradigm_display": objective_display_name(canon),
            "vocab_mode": tokenizer.mode,
            "output_vocab_size": tokenizer.output_vocab_size,
            "n_sequences": int(store.n_sequences),
            "total_aa_residues": int(total_aa_residues),
            "total_subword_tokens": int(total_subword_tokens),
            "mean_tokens_per_aa": mean_tokens_per_aa,
            "bits_per_aa": raw_bits_per_aa,
            "bits_per_subword_token": float(total_seq_nll_bits / float(max(1, total_subword_tokens))),
            **cal_res,
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def evaluate_subword_three_tier_bits_per_aa(
    model: nn.Module,
    *,
    train_sub_store: SubwordSequenceStore,
    unseen_homolog_store: SubwordSequenceStore,
    unseen_fold_store: SubwordSequenceStore,
    tokenizer: NaturalProteinTokenizer,
    objective: str,
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = 16,
    eval_seed: int = 20261129,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Compute Eq. (3a)-(3b) three-tier bits strictly in ``bits / amino-acid residue``."""
    r_tr = evaluate_subword_split_bits_per_aa(
        model, train_sub_store, tokenizer, objective=objective,
        batch_size=batch_size, precision=precision, n_draws=n_draws, eval_seed=eval_seed,
        eval_temperature_calibration=False, rank=rank, world_size=world_size,
    )
    r_hom = evaluate_subword_split_bits_per_aa(
        model, unseen_homolog_store, tokenizer, objective=objective,
        batch_size=batch_size, precision=precision, n_draws=n_draws, eval_seed=eval_seed + 101,
        eval_temperature_calibration=True, rank=rank, world_size=world_size,
    )
    r_unf = evaluate_subword_split_bits_per_aa(
        model, unseen_fold_store, tokenizer, objective=objective,
        batch_size=batch_size, precision=precision, n_draws=n_draws, eval_seed=eval_seed + 202,
        eval_temperature_calibration=True, rank=rank, world_size=world_size,
    )
    h_tr = float(r_tr["bits_per_aa"])
    h_hom = float(r_hom["bits_per_aa"])
    h_unf = float(r_unf["bits_per_aa"])
    h_cal = float(r_unf["H_cal_bits_per_aa"])
    delta_cal = float(r_unf["Delta_cal_bits_per_aa"])
    return {
        "units": "bits_per_aa_residue",
        "H_0": float(LOG2_20),
        "H_train": h_tr,
        "H_unseen_homolog": h_hom,
        "H_unseen_fold": h_unf,
        "H_cal": h_cal,
        "Delta_cal": delta_cal,
        "T_opt": float(r_unf["T_opt"]),
        "delta_h_univ": float(LOG2_20 - h_unf),
        "delta_h_univ_cal": float(LOG2_20 - h_cal),
        "delta_h_spec": float(h_unf - h_hom),
        "delta_h_res": float(h_hom - h_tr),
        "splits": {
            "train": r_tr,
            "unseen_homolog": r_hom,
            "unseen_fold": r_unf,
        },
    }


# --------------------------------------------------------------------------- #
# 4. Exact Whole-Sequence Log-Likelihood Difference (MegaScale & ProteinGym)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def score_whole_sequence_log_likelihood(
    model: nn.Module,
    sequences: Sequence[str],
    tokenizer: NaturalProteinTokenizer,
    *,
    objective: str,
    batch_size: int = 64,
    precision: str = "bf16",
    mdm_draws: int = 16,
    eval_seed: int = 20261129,
    rank: int | None = None,
    world_size: int | None = None,
) -> np.ndarray:
    """Compute exact whole-sequence log-likelihood ``log P(seq)`` (in nats) for each sequence.

    - ``ar``: exact causal ``sum_t log p(u_t | u_{<t})``.
    - ``mlm_15``: exact deterministic LOO pseudo-log-likelihood ``sum_t log p(u_t | u_{\\t})``.
    - ``oa_uniform`` (MDM): deterministic 16-stratum OA-ARDM log-likelihood bound
      ``-T * mean_{s=1..16} (1/m_s) sum_{t in M_s} NLL(u_t | u_{\\M_s})``.
    """
    canon = canonicalize_objective(objective)
    if not sequences:
        return np.zeros(0, dtype=np.float64)
    ctx = resolve_eval_dist_context(rank, world_size)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    autocast_ctx: Any = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (precision == "bf16" and device.type == "cuda")
        else contextlib.nullcontext()
    )

    store = SubwordSequenceStore.from_sequences(sequences, tokenizer)
    local_pairs: list[tuple[int, float]] = []

    try:
        if canon == "ar":
            all_batches = build_canonical_batches(store.n_sequences, batch_size)
            my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
            for cb in my_batches:
                b_idx = cb.indices
                tokens, tok_lens, aa_lens = store.collate_indices(b_idx, device=device, pad_to_multiple=8)
                prep = prepare_subword_objective_batch("ar", tokens, tok_lens, aa_lens, tokenizer=tokenizer)
                with autocast_ctx:
                    logits = model(prep.input_ids, prep.attention_mask, right_padded=True)
                safe_t = torch.where(prep.loss_mask, prep.targets, torch.zeros_like(prep.targets))
                tok_nll = F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").double()
                tok_nll = torch.where(prep.loss_mask, tok_nll, torch.zeros_like(tok_nll))
                vals = (-tok_nll.sum(dim=-1)).cpu().tolist()
                for seq_i, val in zip(b_idx.tolist(), vals):
                    local_pairs.append((int(seq_i), float(val)))
        elif is_fixed_mask_objective(canon):
            # Exact token-level Leave-One-Out pseudo-log-likelihood: sum_t log P(u_t | u_{-t})
            costs = [float(max(1, int(tl)) ** 2) for tl in store.token_lengths.tolist()]
            my_seq_indices = lpt_partition_indices(costs, rank=ctx.rank, world_size=ctx.world_size)
            for seq_i in my_seq_indices:
                s = int(store.offsets[seq_i])
                e = int(store.offsets[seq_i + 1])
                tok_arr = store.tokens_flat[s:e]
                t_len = int(tok_arr.size)
                base = torch.from_numpy(tok_arr).to(device=device, dtype=torch.long)
                ll_sum = 0.0
                for pos_start in range(0, t_len, max(1, int(batch_size))):
                    pos_end = min(t_len, pos_start + int(batch_size))
                    chunk_b = pos_end - pos_start
                    masked_batch = base.unsqueeze(0).expand(chunk_b, t_len).clone()
                    pos_ids = torch.arange(pos_start, pos_end, device=device, dtype=torch.long)
                    row_ids = torch.arange(chunk_b, device=device, dtype=torch.long)
                    targets = base[pos_ids]
                    masked_batch[row_ids, pos_ids] = tokenizer.mask_token_id
                    attn = torch.ones((chunk_b, t_len), dtype=torch.bool, device=device)
                    with autocast_ctx:
                        logits = model(masked_batch, attn, right_padded=True)
                    sel_logits = logits[row_ids, pos_ids].float()
                    ll_sum -= float(F.cross_entropy(sel_logits, targets, reduction="sum").double().item())
                local_pairs.append((int(seq_i), float(ll_sum)))
        else:
            # MDM-16 whole-sequence ELBO log-likelihood
            all_batches = build_canonical_batches(store.n_sequences, batch_size)
            my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
            for cb in my_batches:
                b_idx = cb.indices
                tokens, tok_lens, _ = store.collate_indices(b_idx, device=device, pad_to_multiple=8)
                bsz, max_len = tokens.shape
                pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
                valid = pos < tok_lens.unsqueeze(1)
                gen = torch.Generator(device=device).manual_seed(int(eval_seed))
                seq_nll_sum = torch.zeros(bsz, dtype=torch.float64, device=device)
                for draw_i in range(int(mdm_draws)):
                    u_val = (float(draw_i) + 0.5) / float(mdm_draws)
                    k_mask = torch.clamp(
                        torch.floor(torch.full_like(tok_lens, u_val, dtype=torch.float32) * tok_lens.float()).long() + 1,
                        min=1,
                    )
                    k_mask = torch.minimum(k_mask, tok_lens)
                    noise = torch.rand((bsz, max_len), device=device, generator=gen, dtype=torch.float32)
                    prio = torch.where(valid, noise, torch.full_like(noise, 2.0))
                    ord_p = torch.argsort(prio, dim=-1)
                    mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
                    mask.scatter_(1, ord_p, pos < k_mask.unsqueeze(1))
                    mask = mask & valid
                    inp = torch.where(mask, tokenizer.mask_token_id, torch.where(valid, tokens, tokenizer.pad_token_id))
                    with autocast_ctx:
                        logits = model(inp, valid, right_padded=True)
                    safe_t = torch.where(mask, tokens, torch.zeros_like(tokens))
                    tok_nll = F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").double()
                    tok_nll = torch.where(mask, tok_nll, torch.zeros_like(tok_nll))
                    seq_nll_sum += tok_lens.double() * (tok_nll.sum(dim=-1) / k_mask.double().clamp(min=1.0))
                vals = (-(seq_nll_sum / float(mdm_draws))).cpu().tolist()
                for seq_i, val in zip(b_idx.tolist(), vals):
                    local_pairs.append((int(seq_i), float(val)))

        merged = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
        out = np.empty(store.n_sequences, dtype=np.float64)
        for seq_i, val in merged:
            out[int(seq_i)] = float(val)
        return out
    finally:
        if was_training:
            model.train()


def _apply_mutations_to_wt(wt_seq: str, mutation_str: str) -> str:
    """Apply colon-separated 1-based substitution(s) (e.g. 'A12G' or 'A12G:K45R') to wt_seq."""
    chars = list(wt_seq.strip().upper())
    for pos0, _wt_id, mut_id in _parse_mut_string(str(mutation_str)):
        if not (0 <= pos0 < len(chars)):
            raise ValueError(f"Mutation position {pos0 + 1} out of range for length {len(chars)}")
        chars[pos0] = AA20[mut_id]
    return "".join(chars)


def _apply_single_substitution(wt_seq: str, pos0: int, mut_aa: str) -> str:
    """Apply a single 0-indexed amino acid substitution to ``wt_seq`` with bounds check."""
    chars = list(wt_seq)
    if not (0 <= pos0 < len(chars)):
        raise ValueError(f"MegaScale variant position {pos0} out of range for length {len(chars)}")
    chars[pos0] = str(mut_aa).strip().upper()
    return "".join(chars)


def _extract_wt_seq(record: Mapping[str, Any], *, label: str) -> str:
    """Extract uppercase wildtype sequence from canonical ('wildtype') or synthetic ('wt_seq') schema."""
    raw = record.get("wildtype")
    if not raw:
        raw = record.get("wt_seq")
    if not raw:
        raise KeyError(f"{label} missing 'wildtype'/'wt_seq'")
    return str(raw).strip().upper()


def _subsample_variants(variants: Sequence[Any], max_variants: int | None) -> list[Any]:
    """Uniformly subsample variants with stride when exceeding max_variants, matching evaluation.py."""
    items = list(variants)
    if max_variants is not None and len(items) > int(max_variants):
        step = max(1, len(items) // int(max_variants))
        items = items[::step][: int(max_variants)]
    return items


@torch.no_grad()
def evaluate_subword_megascale_ddg(
    model: nn.Module,
    megascale_data: Mapping[str, Any],
    tokenizer: NaturalProteinTokenizer,
    *,
    objective: str,
    batch_size: int = 64,
    precision: str = "bf16",
    max_variants_per_wt: int | None = 400,
    mdm_draws: int = 16,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate MegaScale ddG via exact whole-sequence ``log P(mut) - log P(wt)``."""
    ctx = resolve_eval_dist_context(rank, world_size)
    domains = list(megascale_data.get("domains", []))
    costs: list[float] = []
    for dom in domains:
        wt_len = len(str(dom.get("wildtype") or dom.get("wt_seq") or ""))
        n_v = len(dom.get("variants", []))
        if max_variants_per_wt is not None:
            n_v = min(n_v, int(max_variants_per_wt))
        costs.append(float(max(1, n_v) * max(1, wt_len)))
    my_dom_indices = lpt_partition_indices(costs, rank=ctx.rank, world_size=ctx.world_size)
    local_pairs: list[tuple[int, tuple[str, float]]] = []

    for dom_idx in my_dom_indices:
        dom = domains[dom_idx]
        wt_seq = _extract_wt_seq(dom, label="MegaScale domain")
        variants = _subsample_variants(dom.get("variants", []), max_variants_per_wt)
        if len(variants) < 3:
            continue
        mut_seqs: list[str] = []
        y_true: list[float] = []
        for var in variants:
            if isinstance(var, Mapping):
                if "mut_seq" in var and var["mut_seq"]:
                    mseq = str(var["mut_seq"]).strip().upper()
                elif "pos" in var and "mut" in var:
                    mseq = _apply_single_substitution(wt_seq, int(var["pos"]), str(var["mut"]))
                else:
                    mseq = _apply_mutations_to_wt(wt_seq, str(var["mutant"]))
                ddg_val = float(var["ddg"])
            else:
                # Canonical compact 4-tuple schema: [pos_0idx, wt_aa, mut_aa, ddg]
                mseq = _apply_single_substitution(wt_seq, int(var[0]), str(var[2]))
                ddg_val = float(var[3])
            mut_seqs.append(mseq)
            y_true.append(ddg_val)

        ll_all = score_whole_sequence_log_likelihood(
            model,
            [wt_seq, *mut_seqs],
            tokenizer,
            objective=objective,
            batch_size=batch_size,
            precision=precision,
            mdm_draws=mdm_draws,
            rank=0,
            world_size=1,
        )
        delta_ll = ll_all[1:] - ll_all[0]
        rho = _safe_spearman(delta_ll, np.asarray(y_true, dtype=np.float64))
        if math.isfinite(rho):
            local_pairs.append((dom_idx, (str(dom.get("stratum", "unknown")), rho)))

    gathered = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
    by_stratum: dict[str, list[float]] = defaultdict(list)
    all_rhos: list[float] = []
    for _dom_idx, (st_name, rho) in gathered:
        all_rhos.append(rho)
        by_stratum[st_name].append(rho)

    return {
        "scoring_protocol": "exact_whole_sequence_delta_log_likelihood",
        "n_domains_evaluated": len(all_rhos),
        "overall_spearman_mean": float(np.mean(all_rhos)) if all_rhos else float("nan"),
        "by_stratum": {
            st: {"n_domains": len(vals), "spearman_mean": float(np.mean(vals))}
            for st, vals in sorted(by_stratum.items())
        },
    }


@torch.no_grad()
def evaluate_subword_proteingym_substitutions(
    model: nn.Module,
    proteingym_data: Mapping[str, Any],
    tokenizer: NaturalProteinTokenizer,
    *,
    objective: str,
    milestone_only: bool = True,
    batch_size: int = 64,
    precision: str = "bf16",
    max_variants_per_assay: int | None = 400,
    mdm_draws: int = 16,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate ProteinGym substitutions via exact whole-sequence ``log P(mut) - log P(wt)``."""
    ctx = resolve_eval_dist_context(rank, world_size)
    raw_assays = list(proteingym_data.get("assays", []))
    assays = [
        a
        for a in raw_assays
        if (not milestone_only) or bool(a.get("in_milestone_subset", a.get("in_milestone", False)))
    ]
    costs: list[float] = []
    for assay in assays:
        wt_len = len(str(assay.get("wildtype") or assay.get("wt_seq") or ""))
        n_v = (
            len(assay["milestone_variant_indices"])
            if (milestone_only and "milestone_variant_indices" in assay)
            else len(assay.get("variants", []))
        )
        if max_variants_per_assay is not None:
            n_v = min(n_v, int(max_variants_per_assay))
        costs.append(float(max(1, n_v) * max(1, wt_len)))
    my_assay_indices = lpt_partition_indices(costs, rank=ctx.rank, world_size=ctx.world_size)
    local_pairs: list[tuple[int, tuple[str, str | None, float]]] = []

    for assay_idx in my_assay_indices:
        assay = assays[assay_idx]
        wt_seq = _extract_wt_seq(assay, label="ProteinGym assay")
        all_vars = list(assay.get("variants", []))
        if milestone_only and "milestone_variant_indices" in assay:
            sel_vars = [all_vars[int(i)] for i in assay["milestone_variant_indices"]]
        else:
            sel_vars = all_vars
        variants = _subsample_variants(sel_vars, max_variants_per_assay)
        if len(variants) < 3:
            continue
        mut_seqs: list[str] = []
        y_true: list[float] = []
        for var in variants:
            if isinstance(var, Mapping):
                if "mut_seq" in var and var["mut_seq"]:
                    mseq = str(var["mut_seq"]).strip().upper()
                elif "mutant" in var:
                    mseq = _apply_mutations_to_wt(wt_seq, str(var["mutant"]))
                else:
                    c = list(wt_seq)
                    for pos, mut_aa in zip(var["positions"], var["mut_aas"]):
                        c[int(pos)] = str(mut_aa).upper()
                    mseq = "".join(c)
                score_val = float(var["score"])
            else:
                # Canonical compact 2-tuple schema: [mutant_str, score]
                mseq = _apply_mutations_to_wt(wt_seq, str(var[0]))
                score_val = float(var[1])
            mut_seqs.append(mseq)
            y_true.append(score_val)

        ll_all = score_whole_sequence_log_likelihood(
            model,
            [wt_seq, *mut_seqs],
            tokenizer,
            objective=objective,
            batch_size=batch_size,
            precision=precision,
            mdm_draws=mdm_draws,
            rank=0,
            world_size=1,
        )
        delta_ll = ll_all[1:] - ll_all[0]
        rho = _safe_spearman(delta_ll, np.asarray(y_true, dtype=np.float64))
        if math.isfinite(rho):
            stratum = str(assay.get("fold_stratum") or assay.get("stratum") or "unknown")
            raw_cluster = assay.get("cluster_id") or assay.get("dms_id") or assay.get("assay_id")
            local_pairs.append((assay_idx, (stratum, str(raw_cluster) if raw_cluster else None, rho)))

    gathered = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
    by_stratum: dict[str, list[float]] = defaultdict(list)
    cluster_rhos: dict[str, list[float]] = defaultdict(list)
    all_rhos: list[float] = []
    for _assay_idx, (stratum, raw_cluster, rho) in gathered:
        all_rhos.append(rho)
        cluster = raw_cluster if raw_cluster is not None else str(len(all_rhos))
        by_stratum[stratum].append(rho)
        cluster_rhos[cluster].append(rho)

    cluster_means = [float(np.mean(v)) for v in cluster_rhos.values() if v]
    return {
        "scoring_protocol": "exact_whole_sequence_delta_log_likelihood",
        "scope": "milestone_subset" if milestone_only else "full_le384",
        "n_assays_evaluated": len(all_rhos),
        "n_clusters": len(cluster_means),
        "overall_spearman_mean": float(np.mean(all_rhos)) if all_rhos else float("nan"),
        "assay_mean_spearman": float(np.mean(all_rhos)) if all_rhos else float("nan"),
        "cluster_mean_spearman": float(np.mean(cluster_means)) if cluster_means else float("nan"),
        "by_stratum": {
            st: {"n_assays": len(vals), "spearman_mean": float(np.mean(vals))}
            for st, vals in sorted(by_stratum.items())
        },
    }


# --------------------------------------------------------------------------- #
# 5. Residue-Level Hidden-State Broadcast/Pooling for 3D Linear Probes
# --------------------------------------------------------------------------- #


def project_subword_hidden_to_residues(
    token_hidden: np.ndarray,
    spans: Sequence[tuple[int, int]],
    aa_length: int,
) -> np.ndarray:
    """Broadcast/pool subword hidden states ``(T, d)`` onto exact residue positions ``(L_AA, d)``."""
    h_tok = np.asarray(token_hidden, dtype=np.float32)
    if h_tok.ndim != 2:
        raise ValueError(f"Expected 2D token_hidden (T, d), got shape {h_tok.shape}")
    if len(spans) != h_tok.shape[0]:
        raise ValueError(f"Span count {len(spans)} != token_hidden length {h_tok.shape[0]}")
    d_model = int(h_tok.shape[1])
    acc = np.zeros((int(aa_length), d_model), dtype=np.float32)
    counts = np.zeros((int(aa_length), 1), dtype=np.float32)
    for tok_i, (s_aa, e_aa) in enumerate(spans):
        if not (0 <= s_aa < e_aa <= int(aa_length)):
            raise ValueError(f"Invalid AA span {(s_aa, e_aa)} for aa_length={aa_length}")
        acc[s_aa:e_aa] += h_tok[tok_i]
        counts[s_aa:e_aa] += 1.0
    if float(counts.min()) <= 0.0:
        raise ValueError("Spans did not cover every amino acid residue in [0, aa_length)")
    return acc / counts


@torch.no_grad()
def extract_subword_residue_layerwise_hidden_states(
    model: VariableLengthProteinTransformer,
    sequences: Sequence[str],
    tokenizer: NaturalProteinTokenizer,
    *,
    objective: str | None = None,
    batch_size: int = 32,
    precision: str = "bf16",
    layer_indices: Sequence[int] | None = None,
    rank: int | None = None,
    world_size: int | None = None,
) -> list[list[np.ndarray]]:
    """Extract residue-level ``(L_AA, d_model)`` layerwise hidden states for subword models.

    Runs the subword transformer on tokenized inputs (prepending ``<BOS>`` for causal AR so
    position ``t + 1`` reflects having observed ``u_0..u_t``) and projects each token's hidden
    vector onto its constituent AA span via ``project_subword_hidden_to_residues``.
    Returns ``result[seq_idx][tap_idx]`` directly consumable by ``evaluate_burial_layerwise_probe``
    and ``evaluate_contact_layerwise_probe``.
    """
    if not sequences:
        return []
    ctx = resolve_eval_dist_context(rank, world_size)
    obj = canonicalize_objective(objective if objective is not None else model.objective)
    n_taps = len(model.blocks) + 2
    sel_order = list(range(n_taps)) if layer_indices is None else [int(i) for i in layer_indices]
    sel_set = set(sel_order)

    tokenized = [tokenizer.encode(s) for s in sequences]
    device = next(model.parameters()).device
    autocast_ctx: Any = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (precision == "bf16" and device.type == "cuda")
        else contextlib.nullcontext()
    )

    was_training = model.training
    model.eval()
    all_batches = build_canonical_batches(len(tokenized), batch_size)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
    local_pairs: list[tuple[int, list[np.ndarray]]] = []
    try:
        for cb in my_batches:
            start = int(cb.start)
            chunk = [tokenized[int(idx_i)] for idx_i in cb.indices]
            bsz = len(chunk)
            max_t = max(c.token_length for c in chunk)
            offset = 1 if obj == "ar" else 0
            in_len = max_t + offset
            inp = torch.full((bsz, in_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
            attn = torch.zeros((bsz, in_len), dtype=torch.bool, device=device)
            for row_i, tc in enumerate(chunk):
                t_l = tc.token_length
                if obj == "ar":
                    inp[row_i, 0] = tokenizer.bos_token_id
                    inp[row_i, 1 : 1 + t_l] = torch.tensor(tc.token_ids, dtype=torch.long, device=device)
                    attn[row_i, : 1 + t_l] = True
                else:
                    inp[row_i, :t_l] = torch.tensor(tc.token_ids, dtype=torch.long, device=device)
                    attn[row_i, :t_l] = True

            collected: dict[int, np.ndarray] = {}
            with autocast_ctx:
                cos, sin = model._get_rope_tables(in_len, device)
                sdpa_mask = model._build_sdpa_mask(inp, attn, right_padded=True)
                x = model.tok_emb(inp)
                if 0 in sel_set:
                    collected[0] = x[:, offset : offset + max_t, :].float().cpu().numpy()
                for blk_idx, blk in enumerate(model.blocks, start=1):
                    x = blk(x, cos, sin, sdpa_mask=sdpa_mask)
                    if blk_idx in sel_set:
                        collected[blk_idx] = x[:, offset : offset + max_t, :].float().cpu().numpy()
                h = model.norm_f(x)
                norm_idx = len(model.blocks) + 1
                if norm_idx in sel_set:
                    collected[norm_idx] = h[:, offset : offset + max_t, :].float().cpu().numpy()

            for row_i, tc in enumerate(chunk):
                t_l = tc.token_length
                local_pairs.append(
                    (
                        int(start + row_i),
                        [
                            project_subword_hidden_to_residues(
                                collected[tap][row_i, :t_l, :],
                                tc.spans,
                                tc.aa_length,
                            )
                            for tap in sel_order
                        ],
                    )
                )
        merged = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
        return [taps_row for _seq_i, taps_row in merged]
    finally:
        if was_training:
            model.train()
