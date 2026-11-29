"""Iso-P_total (<1%) vocabulary & multimodal fusion architectures (Section 6.1 item 1.3).

Implements all 10 controlled arms across 8M and 35M budgets:
  (a) ``v20_baseline``: single-track V=20 canonical AA baseline
  (b) Horizontal single-track vocabularies:
      - ``v10_reduced``: Murphy-10 reduced AA alphabet (V=10, with exact 20-AA class-prior uplift)
      - ``v400_dipeptide``: lossless V=400 dipeptides (+20 single-AA remainder tokens)
      - ``v8000_tripeptide``: lossless V=8000 tripeptides (+20 single-AA remainder tokens)
      - ``bpe4096``: lossless BPE-4096 trained strictly on training split sequences
  (c) ``dual_cartesian_400``: SaProt-style joint Cartesian product V = 20 x 20 = 400
  (d) ``dual_sum_esm3``: ESM-3-style per-track embedding sum emb(S) + emb(Z_1) + separate heads
  (e) ``dual_concat_2l``: DPLM-2-style length concatenation [S; Z_1] of length 2L
  (f) Theory-Recommended Design:
      - ``recommended_iso_ptotal``: V=20 trunk + vertical p(Z_1 | h) auxiliary head + bypass 3/4/5-mer Engram (strict iso-P_total <1%)
      - ``recommended_iso_pcore``: V=20 trunk (matched P_core) + vertical p(Z_1 | h) head + 1x P_core bypass 3/4/5-mer Engram
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..supply_demand.model import (
    RMSNorm,
    TransformerBlock,
    precompute_rope_cos_sin,
)
from ..supply_demand.vocab_natural import (
    NaturalProteinTokenizer,
    build_natural_tokenizer,
)
from .spec import (
    AA20,
    AA_ID_TO_MURPHY10,
    BOS_TOKEN_ID,
    ISO_PTOTAL_TARGETS,
    IsoTotalScaleResult,
    MASK_TOKEN_ID,
    MURPHY10_GROUPS,
    PAD_TOKEN_ID,
    SCALE_SPECS,
    SYNTHETIC_SEQ_LEN,
    TRACK_ABSENT_ID,
    TRACK_INPUT_VOCAB_SIZE,
    TRACK_PAD_ID,
    VOCAB_FUSION_ARMS,
    VOCAB_Z_TRACK,
    canonicalize_objective,
    match_strict_iso_ptotal,
    transformer_core_params,
)

# Cartesian 20x20 token layout:
# 0..399: 20 * s + z1
# 400: <BOS>
# 401: <JOINT_MASK> (both s and z1 masked)
# 402..421: <S_MASK_Z_0..19> (s masked, z1 known = 0..19)
# 422..441: <Z_MASK_S_0..19> (z1 masked, s known = 0..19)
# 442: <PAD>
CARTESIAN_BOS_ID: int = 400
CARTESIAN_JOINT_MASK_ID: int = 401
CARTESIAN_S_MASK_BASE: int = 402
CARTESIAN_Z_MASK_BASE: int = 422
CARTESIAN_PAD_ID: int = 442
CARTESIAN_INPUT_VOCAB: int = 443
CARTESIAN_OUTPUT_VOCAB: int = 400

# Distinct odd primes for multi-head multiplicative k-gram hashing
_HASH_PRIMES: tuple[int, ...] = (
    1_000_003,
    1_000_033,
    1_000_037,
    1_000_039,
    1_000_081,
    1_000_099,
    1_000_117,
    1_000_121,
)


def _punctured_offsets_for_order(k: int, *, is_causal: bool) -> tuple[int, ...]:
    """Return strictly leak-free context offsets (NEVER including offset 0!)."""
    if int(k) < 2 or int(k) >= 7:
        raise ValueError(
            f"Engram k-mer order must satisfy 2 <= k <= 6 (got k={k}); k >= 7 is forbidden"
        )
    if is_causal:
        # Note: in AR mode, input_ids[:, t] ALREADY holds s_{t-1} (shifted right by BOS at 0)!
        # Therefore offsets -(k-1)..0 on shifted AR input_ids correspond strictly to s_{t-k}..s_{t-1}!
        return tuple(range(-(int(k) - 1), 1))
    # Bidirectional MLM/MDM: input_ids[:, t] corresponds to position t, so offset 0 MUST BE EXCLUDED!
    left_n = (int(k) + 1) // 2
    right_n = int(k) - left_n
    offsets = tuple(range(-left_n, 0)) + tuple(range(1, right_n + 1))
    assert 0 not in offsets and len(offsets) == int(k)
    return offsets


def _next_prime_at_least(n: int) -> int:
    cand = max(17, int(n))
    if cand % 2 == 0:
        cand += 1
    while True:
        is_p = True
        lim = int(math.isqrt(cand))
        for d in range(3, lim + 1, 2):
            if cand % d == 0:
                is_p = False
                break
        if is_p:
            return cand
        cand += 2


class BypassEngramLookup(nn.Module):
    """Anti-leakage multi-head multiplicative k-gram sparse lookup module (3/4/5-mer).

    Guarantees:
      - ``k >= 7`` raises ``ValueError``.
      - Under ``AR`` (``is_causal=True``), ``input_ids`` is right-shifted with ``<BOS>`` at index 0
        so ``input_ids[:, t] = s_{t-1}``; offsets ``-(k-1)..0`` read ``(s_{t-k}, ..., s_{t-1})`` and
        NEVER touch target ``s_t``.
      - Under ``MLM / MDM`` (``is_causal=False``), punctured offsets strictly exclude offset ``0``,
        so mutating ``input_ids[:, t]`` at position ``t`` produces bit-identical Engram outputs at ``t``.
      - Embedding table names contain ``"embed"`` so ``MuonWithAdamW`` automatically routes dense
        core weights to ``Muon`` and sparse Engram tables to ``AdamW``.
    """

    def __init__(
        self,
        *,
        d_model: int,
        orders: Sequence[int] = (3, 4, 5),
        n_heads_per_order: int = 4,
        d_mem: int = 128,
        target_table_params: int = 1_500_000,
        is_causal: bool = False,
        pad_token_id: int = PAD_TOKEN_ID,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.orders = tuple(int(k) for k in orders)
        for k in self.orders:
            if k < 2 or k >= 7:
                raise ValueError(f"Engram order k={k} forbidden; must satisfy 2 <= k <= 6")
        self.n_heads_per_order = int(n_heads_per_order)
        self.d_mem = int(d_mem)
        self.is_causal = bool(is_causal)
        self.pad_token_id = int(pad_token_id)

        n_tables = len(self.orders) * self.n_heads_per_order
        if n_tables < 1 or self.d_mem < n_tables:
            raise ValueError(f"d_mem ({self.d_mem}) must be >= total hash tables ({n_tables})")

        # Exact integer partition of d_mem across all (order, head) tables
        base_dim = self.d_mem // n_tables
        rem_dim = self.d_mem % n_tables
        self.table_dims: tuple[int, ...] = tuple(
            base_dim + (1 if idx < rem_dim else 0) for idx in range(n_tables)
        )
        assert sum(self.table_dims) == self.d_mem

        # Choose prime bucket count so sum(num_buckets * dim) = num_buckets * d_mem ~= target_table_params
        raw_buckets = max(64, int(round(float(target_table_params) / float(self.d_mem))))
        self.num_buckets = _next_prime_at_least(raw_buckets)

        self.offsets_by_order: tuple[tuple[int, ...], ...] = tuple(
            _punctured_offsets_for_order(k, is_causal=self.is_causal) for k in self.orders
        )
        self.engram_embed_tables = nn.ModuleList(
            [nn.Embedding(self.num_buckets, dim) for dim in self.table_dims]
        )
        self.mem_norm = RMSNorm(self.d_mem, eps=norm_eps)
        self.mem_proj = nn.Linear(self.d_mem, self.d_model, bias=False)
        self.gate_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        for tbl in self.engram_embed_tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.mem_proj.weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_mem)))
        nn.init.zeros_(self.gate_proj.weight)

    @property
    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _gather_shifted(self, ids: torch.Tensor, shift: int) -> torch.Tensor:
        bsz, seq_len = ids.shape
        if shift == 0:
            return ids
        pad_val = self.pad_token_id
        if shift < 0:
            k = -shift
            if k >= seq_len:
                return torch.full_like(ids, pad_val)
            pad = torch.full((bsz, k), pad_val, dtype=ids.dtype, device=ids.device)
            return torch.cat([pad, ids[:, : seq_len - k]], dim=1)
        if shift >= seq_len:
            return torch.full_like(ids, pad_val)
        pad = torch.full((bsz, shift), pad_val, dtype=ids.dtype, device=ids.device)
        return torch.cat([ids[:, shift:], pad], dim=1)

    def forward(self, input_ids: torch.Tensor, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        ids_i64 = input_ids.to(dtype=torch.int64)
        chunks: list[torch.Tensor] = []
        tbl_idx = 0
        nb = int(self.num_buckets)

        for ord_idx, offsets in enumerate(self.offsets_by_order):
            shifted_tokens = [self._gather_shifted(ids_i64, off) + 1 for off in offsets]
            for head_i in range(self.n_heads_per_order):
                acc = torch.zeros_like(ids_i64)
                seed_salt = (ord_idx * 17 + head_i * 31 + 7) * 2654435761
                acc = acc + (seed_salt % nb)
                for pos_j, tok_t in enumerate(shifted_tokens):
                    prime = _HASH_PRIMES[(pos_j + head_i + ord_idx) % len(_HASH_PRIMES)]
                    acc = torch.remainder(acc * prime + tok_t * (pos_j + 3), nb)
                emb = self.engram_embed_tables[tbl_idx](acc)
                chunks.append(emb)
                tbl_idx += 1

        mem = torch.cat(chunks, dim=-1).to(dtype=h.dtype)
        proj = self.mem_proj(self.mem_norm(mem))
        gate = torch.sigmoid(self.gate_proj(h))
        delta = gate * proj
        delta = torch.where(valid_mask.unsqueeze(-1), delta, torch.zeros_like(delta))
        return h + delta


@dataclass
class VocabFusionOutput:
    """Unified forward output for all 1.3 vocabulary & multimodal fusion models."""

    primary_logits: torch.Tensor               # (B, T_tok, V_out) fp32
    aux_z1_logits: torch.Tensor | None = None  # (B, T_tok, 20) fp32 when dual/aux Z_1 active
    hidden_states: list[torch.Tensor] | None = None


class VocabFusionTransformer(nn.Module):
    """Unified Pre-LN QK-Norm RoPE SwiGLU Transformer implementing all 10 Section 1.3 arms."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(
        self,
        *,
        arm: str,
        target_scale_id: str,
        objective: str,
        max_seq_len: int = SYNTHETIC_SEQ_LEN,
        bpe_tokenizer: NaturalProteinTokenizer | None = None,
        engram_orders: Sequence[int] = (3, 4, 5),
        engram_heads: int = 4,
        engram_d_mem: int = 128,
        rel_tol: float = 0.01,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if arm not in VOCAB_FUSION_ARMS:
            raise ValueError(f"Unsupported vocab_fusion_arm {arm!r}; expected {VOCAB_FUSION_ARMS}")
        self.arm = str(arm)
        self.target_scale_id = str(target_scale_id).strip().lower()
        self.objective = canonicalize_objective(objective)
        self.is_causal = self.objective == "ar"
        self.rope_base = float(rope_base)
        self.tokenizer: NaturalProteinTokenizer | None = None

        # Configure I/O vocabularies & modality structure per arm
        if self.arm == "v20_baseline":
            in_vocab, out_vocab = 23, 20
            has_z1_in, has_z1_head, is_concat_2l = False, False, False
            emb_coeff = in_vocab + out_vocab
        elif self.arm == "v10_reduced":
            in_vocab, out_vocab = 13, 10
            has_z1_in, has_z1_head, is_concat_2l = False, False, False
            emb_coeff = in_vocab + out_vocab
        elif self.arm == "v400_dipeptide":
            self.tokenizer = build_natural_tokenizer("dipeptide400")
            in_vocab, out_vocab = self.tokenizer.input_vocab_size, self.tokenizer.output_vocab_size
            has_z1_in, has_z1_head, is_concat_2l = False, False, False
            emb_coeff = in_vocab + out_vocab
        elif self.arm == "v8000_tripeptide":
            self.tokenizer = build_natural_tokenizer("tripeptide8000")
            in_vocab, out_vocab = self.tokenizer.input_vocab_size, self.tokenizer.output_vocab_size
            has_z1_in, has_z1_head, is_concat_2l = False, False, False
            emb_coeff = in_vocab + out_vocab
        elif self.arm == "bpe4096":
            if bpe_tokenizer is None:
                raise ValueError("bpe4096 arm requires a trained NaturalProteinTokenizer")
            self.tokenizer = bpe_tokenizer
            in_vocab, out_vocab = self.tokenizer.input_vocab_size, self.tokenizer.output_vocab_size
            has_z1_in, has_z1_head, is_concat_2l = False, False, False
            emb_coeff = in_vocab + out_vocab
        elif self.arm == "dual_cartesian_400":
            in_vocab, out_vocab = CARTESIAN_INPUT_VOCAB, CARTESIAN_OUTPUT_VOCAB
            has_z1_in, has_z1_head, is_concat_2l = False, False, False
            emb_coeff = in_vocab + out_vocab
        elif self.arm == "dual_sum_esm3":
            in_vocab, out_vocab = 23, 20
            has_z1_in, has_z1_head, is_concat_2l = True, True, False
            emb_coeff = in_vocab + out_vocab + TRACK_INPUT_VOCAB_SIZE + VOCAB_Z_TRACK
        elif self.arm == "dual_concat_2l":
            in_vocab, out_vocab = 23, 20
            has_z1_in, has_z1_head, is_concat_2l = True, True, True
            # Segment embedding (2 * d) + Z1 token emb + Z1 head
            emb_coeff = in_vocab + out_vocab + TRACK_INPUT_VOCAB_SIZE + VOCAB_Z_TRACK + 2
        elif self.arm in ("recommended_iso_ptotal", "recommended_iso_pcore"):
            in_vocab, out_vocab = 23, 20
            has_z1_in, has_z1_head, is_concat_2l = False, True, False
            emb_coeff = in_vocab + out_vocab + VOCAB_Z_TRACK
        else:
            raise AssertionError(f"Unhandled arm {self.arm!r}")

        self.in_vocab = int(in_vocab)
        self.out_vocab = int(out_vocab)
        self.has_z1_in = bool(has_z1_in)
        self.has_z1_head = bool(has_z1_head)
        self.is_concat_2l = bool(is_concat_2l)
        eff_max_len = int(max_seq_len) * (2 if self.is_concat_2l else 1) + 4
        self.max_seq_len = eff_max_len

        # Parameter matching
        self.engram: BypassEngramLookup | None = None
        if self.arm == "recommended_iso_pcore":
            ref = SCALE_SPECS[self.target_scale_id]
            self.n_layers = ref.n_layers
            self.d_model = ref.d_model
            self.n_heads = ref.n_heads
            self.d_ff = ref.d_ff
            self.base_lr = ref.base_lr
            self.engram = BypassEngramLookup(
                d_model=self.d_model,
                orders=engram_orders,
                n_heads_per_order=engram_heads,
                d_mem=engram_d_mem,
                target_table_params=ref.exact_non_embedding_params,
                is_causal=self.is_causal,
                pad_token_id=PAD_TOKEN_ID,
                norm_eps=norm_eps,
            )
            p_core = transformer_core_params(
                n_layers=self.n_layers,
                d_model=self.d_model,
                n_heads=self.n_heads,
                d_ff=self.d_ff,
            )
            self.iso_meta = IsoTotalScaleResult(
                target_scale_id=self.target_scale_id,
                arm_name=self.arm,
                target_total_params=ISO_PTOTAL_TARGETS[self.target_scale_id],
                n_layers=self.n_layers,
                d_model=self.d_model,
                n_heads=self.n_heads,
                d_ff=self.d_ff,
                base_lr=self.base_lr,
                max_batch_size=ref.max_batch_size,
                p_core=p_core,
                p_emb_head=emb_coeff * self.d_model,
                p_engram=self.engram.exact_param_count,
            )
        elif self.arm == "recommended_iso_ptotal":
            target_tot = ISO_PTOTAL_TARGETS[self.target_scale_id]
            # Allocate ~22% of P_total to sparse Engram lookup tables, ~78% to core + I/O
            target_tbl = int(round(0.22 * target_tot))
            dummy_buckets = _next_prime_at_least(max(64, int(round(target_tbl / float(engram_d_mem)))))
            fixed_eng_params = dummy_buckets * int(engram_d_mem) + int(engram_d_mem)
            # Engram linear projections add (engram_d_mem * d_model + d_model * d_model) -> refine iteratively
            prelim = match_strict_iso_ptotal(
                self.target_scale_id,
                arm_name=self.arm,
                emb_head_coeff_per_d=emb_coeff + int(engram_d_mem),
                extra_fixed_emb_params=fixed_eng_params,
                rel_tol=0.05,
            )
            # Exact second pass accounting for gate_proj (d_model^2)
            exact_iso = match_strict_iso_ptotal(
                self.target_scale_id,
                arm_name=self.arm,
                emb_head_coeff_per_d=emb_coeff + int(engram_d_mem),
                extra_fixed_emb_params=fixed_eng_params + prelim.d_model * prelim.d_model,
                rel_tol=rel_tol,
            )
            # Re-verify if d_model shifted in second pass
            if exact_iso.d_model != prelim.d_model:
                exact_iso = match_strict_iso_ptotal(
                    self.target_scale_id,
                    arm_name=self.arm,
                    emb_head_coeff_per_d=emb_coeff + int(engram_d_mem),
                    extra_fixed_emb_params=fixed_eng_params + exact_iso.d_model * exact_iso.d_model,
                    rel_tol=rel_tol,
                )
            self.n_layers = exact_iso.n_layers
            self.d_model = exact_iso.d_model
            self.n_heads = exact_iso.n_heads
            self.d_ff = exact_iso.d_ff
            self.base_lr = exact_iso.base_lr
            self.engram = BypassEngramLookup(
                d_model=self.d_model,
                orders=engram_orders,
                n_heads_per_order=engram_heads,
                d_mem=engram_d_mem,
                target_table_params=dummy_buckets * int(engram_d_mem),
                is_causal=self.is_causal,
                pad_token_id=PAD_TOKEN_ID,
                norm_eps=norm_eps,
            )
            self.iso_meta = IsoTotalScaleResult(
                target_scale_id=self.target_scale_id,
                arm_name=self.arm,
                target_total_params=target_tot,
                n_layers=self.n_layers,
                d_model=self.d_model,
                n_heads=self.n_heads,
                d_ff=self.d_ff,
                base_lr=self.base_lr,
                max_batch_size=exact_iso.max_batch_size,
                p_core=exact_iso.p_core,
                p_emb_head=emb_coeff * self.d_model,
                p_engram=self.engram.exact_param_count,
            )
        else:
            iso = match_strict_iso_ptotal(
                self.target_scale_id,
                arm_name=self.arm,
                emb_head_coeff_per_d=emb_coeff,
                rel_tol=rel_tol,
            )
            self.n_layers = iso.n_layers
            self.d_model = iso.d_model
            self.n_heads = iso.n_heads
            self.d_ff = iso.d_ff
            self.base_lr = iso.base_lr
            self.iso_meta = iso

        self.head_dim = self.d_model // self.n_heads
        self.tok_emb = nn.Embedding(self.in_vocab, self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.out_vocab, bias=False)

        self.z1_emb = nn.Embedding(TRACK_INPUT_VOCAB_SIZE, self.d_model) if self.has_z1_in else None
        self.segment_emb = nn.Embedding(2, self.d_model) if self.is_concat_2l else None
        self.z1_head = nn.Linear(self.d_model, VOCAB_Z_TRACK, bias=False) if self.has_z1_head else None

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    is_causal=self.is_causal,
                    norm_eps=norm_eps,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.norm_f = RMSNorm(self.d_model, eps=norm_eps)

        cos, sin = precompute_rope_cos_sin(self.max_seq_len, self.head_dim, base=self.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        base_std = 0.02
        residual_std = base_std / math.sqrt(2.0 * float(self.n_layers))
        readout_std = base_std / math.sqrt(float(self.d_model))
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=base_std)
        for block in self.blocks:
            assert isinstance(block, TransformerBlock)
            nn.init.normal_(block.attn.W_qkv.weight, mean=0.0, std=base_std)
            nn.init.normal_(block.attn.W_o.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.W_gate_up.weight, mean=0.0, std=base_std)
            nn.init.normal_(block.ffn.W_down.weight, mean=0.0, std=residual_std)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=readout_std)
        if self.z1_emb is not None:
            nn.init.normal_(self.z1_emb.weight, mean=0.0, std=base_std)
            with torch.no_grad():
                self.z1_emb.weight[TRACK_PAD_ID].zero_()
                self.z1_emb.weight[TRACK_ABSENT_ID].zero_()
        if self.segment_emb is not None:
            nn.init.normal_(self.segment_emb.weight, mean=0.0, std=base_std)
        if self.z1_head is not None:
            nn.init.normal_(self.z1_head.weight, mean=0.0, std=readout_std)

    def parameter_breakdown(self) -> dict[str, Any]:
        p_total = sum(p.numel() for p in self.parameters())
        p_core = sum(p.numel() for p in self.blocks.parameters()) + sum(
            p.numel() for p in self.norm_f.parameters()
        )
        p_engram = 0 if self.engram is None else self.engram.exact_param_count
        p_emb_head = p_total - p_core - p_engram
        target_tot = ISO_PTOTAL_TARGETS[self.target_scale_id]
        return {
            "arm": self.arm,
            "target_scale_id": self.target_scale_id,
            "target_total_params": int(target_tot),
            "n_layers": int(self.n_layers),
            "d_model": int(self.d_model),
            "n_heads": int(self.n_heads),
            "d_ff": int(self.d_ff),
            "n_params_core": int(p_core),
            "n_params_emb_head": int(p_emb_head),
            "n_params_engram": int(p_engram),
            "n_params_total": int(p_total),
            "total_param_rel_error": abs(p_total - target_tot) / float(target_tot),
            "emb_plus_engram_fraction": float(p_emb_head + p_engram) / float(max(1, p_total)),
        }

    @property
    def pad_token_id(self) -> int:
        if self.tokenizer is not None:
            return self.tokenizer.pad_token_id
        if self.arm == "v10_reduced":
            return 12
        if self.arm == "dual_cartesian_400":
            return CARTESIAN_PAD_ID
        return PAD_TOKEN_ID

    @property
    def bos_token_id(self) -> int:
        if self.tokenizer is not None:
            return self.tokenizer.bos_token_id
        if self.arm == "v10_reduced":
            return 10
        if self.arm == "dual_cartesian_400":
            return CARTESIAN_BOS_ID
        return BOS_TOKEN_ID

    @property
    def mask_token_id(self) -> int:
        if self.tokenizer is not None:
            return self.tokenizer.mask_token_id
        if self.arm == "v10_reduced":
            return 11
        if self.arm == "dual_cartesian_400":
            return CARTESIAN_JOINT_MASK_ID
        return MASK_TOKEN_ID

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.shape[2]:
            return self.rope_cos[:, :, :seq_len, :], self.rope_sin[:, :, :seq_len, :]
        return precompute_rope_cos_sin(seq_len, self.head_dim, base=self.rope_base, device=device)

    def _build_sdpa_mask(self, valid: torch.Tensor, *, right_padded: bool) -> torch.Tensor | None:
        seq_len = valid.shape[1]
        if self.is_causal:
            if right_padded:
                return None
            tril = torch.ones((seq_len, seq_len), dtype=torch.bool, device=valid.device).tril()
            mask = tril.unsqueeze(0).unsqueeze(1) & valid[:, None, None, :]
            diag = torch.eye(seq_len, dtype=torch.bool, device=valid.device).unsqueeze(0).unsqueeze(1)
            return mask | diag
        return valid[:, None, None, :]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        z1_input_ids: torch.Tensor | None = None,
        z1_present: torch.Tensor | None = None,
        right_padded: bool = False,
        return_hidden_states: bool = False,
    ) -> VocabFusionOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        valid = (
            (input_ids != self.pad_token_id)
            if attention_mask is None
            else attention_mask.to(dtype=torch.bool)
        )

        if self.is_concat_2l:
            assert self.z1_emb is not None and self.segment_emb is not None
            if z1_input_ids is None:
                z1_tok = torch.full((bsz, seq_len), TRACK_ABSENT_ID, dtype=torch.long, device=device)
            else:
                z1_tok = z1_input_ids
                if z1_present is not None:
                    z1_tok = torch.where(z1_present.unsqueeze(1), z1_tok, TRACK_ABSENT_ID)
            seg0 = self.segment_emb.weight[0].view(1, 1, -1)
            seg1 = self.segment_emb.weight[1].view(1, 1, -1)
            h_s = self.tok_emb(input_ids) + seg0
            z_emb = self.z1_emb(z1_tok)
            if z1_present is not None:
                z_emb = torch.where(z1_present.view(bsz, 1, 1), z_emb, torch.zeros_like(z_emb))
            h_z = z_emb + seg1
            h = torch.cat([h_s, h_z], dim=1)
            valid_full = torch.cat([valid, valid], dim=1)
        else:
            h = self.tok_emb(input_ids)
            if self.has_z1_in and self.z1_emb is not None and z1_input_ids is not None:
                z_emb = self.z1_emb(z1_input_ids)
                if z1_present is not None:
                    z_emb = torch.where(z1_present.view(bsz, 1, 1), z_emb, torch.zeros_like(z_emb))
                h = h + z_emb
            valid_full = valid

        tot_len = h.shape[1]
        cos, sin = self._get_rope(tot_len, device)
        sdpa_mask = self._build_sdpa_mask(valid_full, right_padded=right_padded and not self.is_concat_2l)

        h_list: list[torch.Tensor] | None = [h[:, :seq_len].detach()] if return_hidden_states else None
        engram_inject_layer = min(1, self.n_layers - 1)

        for idx, block in enumerate(self.blocks):
            if idx == engram_inject_layer and self.engram is not None:
                h = self.engram(input_ids, h, valid_full)
            h = block(h, cos, sin, sdpa_mask=sdpa_mask)
            if h_list is not None:
                h_list.append(h[:, :seq_len].detach())

        h_norm = self.norm_f(h)
        if self.is_concat_2l:
            h_s_out = h_norm[:, :seq_len]
            h_z_out = h_norm[:, seq_len:]
            prim_logits = self.lm_head(h_s_out).float()
            aux_logits = self.z1_head(h_z_out).float() if self.z1_head is not None else None
        else:
            prim_logits = self.lm_head(h_norm).float()
            aux_logits = self.z1_head(h_norm).float() if self.z1_head is not None else None

        if h_list is not None:
            h_list[-1] = (h_norm[:, :seq_len] if self.is_concat_2l else h_norm).detach()

        return VocabFusionOutput(
            primary_logits=prim_logits,
            aux_z1_logits=aux_logits,
            hidden_states=h_list,
        )


def map_aa_tokens_to_murphy10(aa_tokens: torch.Tensor) -> torch.Tensor:
    """Map canonical AA indices 0..19 -> Murphy-10 class indices 0..9."""
    lut = torch.tensor(AA_ID_TO_MURPHY10, dtype=torch.long, device=aa_tokens.device)
    clamped = aa_tokens.clamp(0, 19).to(dtype=torch.long)
    return lut[clamped]


def compute_murphy10_within_class_log_probs(
    train_aa_tokens: np.ndarray,
    *,
    pseudocount: float = 1.0,
) -> torch.Tensor:
    """Compute log P_train(aa | murphy10_class(aa)) in natural nats for all 20 canonical AAs.

    Guarantees exact normalization ``sum_{aa in class c} P(aa | c) = 1`` so lifting 10-class
    logits via ``log_p_20[aa] = log_p_10[c(aa)] + log_p_within[aa]`` yields a valid 20-AA distribution!
    """
    flat = np.asarray(train_aa_tokens, dtype=np.int64).reshape(-1)
    flat = flat[(flat >= 0) & (flat < 20)]
    counts = np.bincount(flat, minlength=20).astype(np.float64) + float(pseudocount)
    log_within = np.zeros(20, dtype=np.float32)
    for grp in MURPHY10_GROUPS:
        idxs = [AA20.index(ch) for ch in grp]
        grp_sum = float(counts[idxs].sum())
        for idx in idxs:
            log_within[idx] = float(math.log(counts[idx] / grp_sum))
    return torch.from_numpy(log_within)


def uplift_murphy10_logits_to_aa20(
    class10_logits: torch.Tensor,
    within_class_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Lift (..., 10) Murphy-10 class logits to exact normalized (..., 20) AA log-probabilities."""
    log_p10 = F.log_softmax(class10_logits.float(), dim=-1)
    lut = torch.tensor(AA_ID_TO_MURPHY10, dtype=torch.long, device=class10_logits.device)
    w_lp = within_class_log_probs.to(device=class10_logits.device, dtype=torch.float32)
    return log_p10[..., lut] + w_lp


def marginalize_cartesian400_to_aa20(
    joint400_logits: torch.Tensor,
    *,
    known_z1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract exact 20-AA log-probabilities from 20x20=400 SaProt-style Cartesian logits.

    - When ``known_z1 is None`` (unconditioned): ``log sum_{z1=0..19} P(s, z1)``.
    - When ``known_z1`` is given (conditioned on Z_1): ``log P(s | z1) = logits[s, z1] - logsumexp_s``.
    """
    grid = joint400_logits.float().view(*joint400_logits.shape[:-1], 20, 20)
    if known_z1 is None:
        log_joint = F.log_softmax(joint400_logits.float(), dim=-1).view(*grid.shape)
        return torch.logsumexp(log_joint, dim=-1)
    z_idx = known_z1.clamp(0, 19).to(dtype=torch.long).unsqueeze(-1).unsqueeze(-1)
    z_idx_exp = z_idx.expand(*grid.shape[:-2], 20, 1)
    sliced = torch.gather(grid, dim=-1, index=z_idx_exp).squeeze(-1)
    return F.log_softmax(sliced, dim=-1)


__all__ = [
    "BypassEngramLookup",
    "CARTESIAN_BOS_ID",
    "CARTESIAN_INPUT_VOCAB",
    "CARTESIAN_JOINT_MASK_ID",
    "CARTESIAN_OUTPUT_VOCAB",
    "CARTESIAN_PAD_ID",
    "CARTESIAN_S_MASK_BASE",
    "CARTESIAN_Z_MASK_BASE",
    "VocabFusionOutput",
    "VocabFusionTransformer",
    "compute_murphy10_within_class_log_probs",
    "map_aa_tokens_to_murphy10",
    "marginalize_cartesian400_to_aa20",
    "uplift_murphy10_logits_to_aa20",
]
