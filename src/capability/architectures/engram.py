"""1.5 Sparse Lookup (Engram): Anti-leakage multi-head prime-hashed n-gram memory."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .spec import (
    BOS_TOKEN_ID,
    FIXED_SPECIAL_TOKEN_ID,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    VOCAB_AA,
    EngramConfig,
    validate_engram_orders,
)

ENGRAM_MASK_TOKEN_ID: int = 20
ENGRAM_BOUNDARY_TOKEN_ID: int = 21
ENGRAM_ALPHABET_SIZE: int = 22  # 0..19 canonical AA, 20=<MASK>, 21=<BOUNDARY>/<BOS>/<PAD>

# Punctured bidirectional context offsets strictly excluding offset 0 (target position t)
PUNCTURED_BIDIRECTIONAL_OFFSETS: dict[int, tuple[int, ...]] = {
    2: (-1, 1),
    3: (-2, -1, 1),
    4: (-2, -1, 1, 2),
    5: (-3, -2, -1, 1, 2),
    6: (-3, -2, -1, 1, 2, 3),
}

# Distinct large 31-bit odd primes for multiplicative multi-head rolling hash
_HASH_MULTIPLIER_PRIMES: tuple[int, ...] = (
    1_000_000_007,
    1_000_000_009,
    1_000_000_021,
    1_000_000_033,
    1_000_000_087,
    1_000_000_093,
    1_000_000_097,
    1_000_000_103,
    1_000_000_123,
    1_000_000_181,
    1_000_000_207,
    1_000_000_223,
    1_000_000_241,
    1_000_000_271,
    1_000_000_289,
    1_000_000_297,
    1_000_000_321,
    1_000_000_349,
    1_000_000_363,
    1_000_000_403,
    1_000_000_409,
    1_000_000_411,
    1_000_000_427,
    1_000_000_433,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    limit = int(math.isqrt(n))
    f = 5
    while f <= limit:
        if n % f == 0 or n % (f + 2) == 0:
            return False
        f += 6
    return True


def next_prime(n: int) -> int:
    """Return the smallest prime >= max(2, n)."""
    cand = max(2, int(n))
    if cand > 2 and cand % 2 == 0:
        cand += 1
    while not _is_prime(cand):
        cand += 2 if cand > 2 else 1
    return cand


def prev_prime(n: int) -> int:
    """Return the largest prime <= n (or 2 if n <= 2)."""
    cand = int(n)
    if cand <= 2:
        return 2
    if cand % 2 == 0:
        cand -= 1
    while cand > 2 and not _is_prime(cand):
        cand -= 2
    return max(2, cand)


def distinct_primes_near(target: int, count: int, *, step_stride: int = 17) -> tuple[int, ...]:
    """Generate `count` strictly distinct primes symmetrically straddling `target`."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    base = max(53, int(target))
    stride = max(2, int(step_stride))
    n_low = count // 2

    seen: set[int] = set()
    low_primes: list[int] = []
    cur_low = max(13, base - stride)
    while len(low_primes) < n_low and cur_low >= 13:
        p = prev_prime(cur_low)
        if p >= 13 and p not in seen:
            seen.add(p)
            low_primes.append(p)
        cur_low = p - stride

    high_primes: list[int] = []
    cur_high = base
    while len(low_primes) + len(high_primes) < count:
        p = next_prime(cur_high)
        if p not in seen:
            seen.add(p)
            high_primes.append(p)
        cur_high = p + stride

    return tuple(sorted(low_primes + high_primes))


class _EngramRMSNorm(nn.Module):
    """FP32-variance RMSNorm used inside Engram context-gated projection."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms * self.weight.float()).to(dtype=x.dtype)


def get_anti_leakage_offsets(
    order: int,
    *,
    is_causal: bool,
    inputs_are_shifted: bool = True,
) -> tuple[int, ...]:
    """Return relative position offsets around `t` with mathematically proven zero target leakage.

    - ``is_causal=True``:
      * When ``inputs_are_shifted=True`` (standard AR forward pass where ``input_ids[:, t]`` holds
        ``s_{t-1}`` and ``input_ids[:, 0] == <BOS>``), offsets ``(-order + 1, ..., 0)`` read
        ``(s_{t-order}, ..., s_{t-1})`` and NEVER read ``input_ids[:, t + 1] == s_t``.
      * When ``inputs_are_shifted=False`` (raw unshifted ``[s_0, ..., s_{L-1}]``), offsets
        ``(-order, ..., -1)`` likewise read ``(s_{t-order}, ..., s_{t-1})`` and NEVER read ``s_t``.
    - ``is_causal=False`` (MLM / MDM):
      * Punctured neighborhood offsets around ``t`` strictly excluding offset ``0`` (``s_t``),
        e.g. ``(-2, -1, +1)`` for 3-mer, ``(-2, -1, +1, +2)`` for 4-mer,
        ``(-3, -2, -1, +1, +2)`` for 5-mer, ``(-3, -2, -1, +1, +2, +3)`` for 6-mer.
    """
    validate_engram_orders((order,))
    k = int(order)
    if is_causal:
        if inputs_are_shifted:
            return tuple(range(-k + 1, 1))
        return tuple(range(-k, 0))
    return PUNCTURED_BIDIRECTIONAL_OFFSETS[k]


def normalize_tokens_for_engram(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    is_causal: bool,
) -> torch.Tensor:
    """Normalize token IDs into {0..19: AA, 20: <MASK>, 21: <BOUNDARY>/<BOS>/<PAD>}.

    Ensures both Stage-1 fixed-length ``<MASK>=20`` and Stage-2 variable-length ``<MASK>=21``
    map identically to ``ENGRAM_MASK_TOKEN_ID = 20`` in bidirectional modes, while ``<BOS>``,
    ``<PAD>``, and invalid positions map to ``ENGRAM_BOUNDARY_TOKEN_ID = 21``.
    """
    tok = input_ids.to(dtype=torch.long)
    out = torch.full_like(tok, ENGRAM_BOUNDARY_TOKEN_ID)

    is_aa = (tok >= 0) & (tok < VOCAB_AA)
    out = torch.where(is_aa, tok, out)

    if is_causal:
        # In causal mode there are no <MASK> tokens; token 20 is <BOS> -> boundary sentinel 21.
        is_mask = tok == MASK_TOKEN_ID
    else:
        # In MLM/MDM, both fixed-length SPECIAL_TOKEN_ID (20) and variable-length MASK_TOKEN_ID (21)
        # represent <MASK> and map cleanly to ENGRAM_MASK_TOKEN_ID (20).
        is_mask = (tok == MASK_TOKEN_ID) | (tok == FIXED_SPECIAL_TOKEN_ID)
    out = torch.where(is_mask, torch.full_like(out, ENGRAM_MASK_TOKEN_ID), out)

    is_pad = tok == PAD_TOKEN_ID
    if is_causal:
        is_pad = is_pad | (tok == BOS_TOKEN_ID)
    out = torch.where(is_pad, torch.full_like(out, ENGRAM_BOUNDARY_TOKEN_ID), out)

    if attention_mask is not None:
        valid = attention_mask.to(dtype=torch.bool)
        out = torch.where(valid, out, torch.full_like(out, ENGRAM_BOUNDARY_TOKEN_ID))

    return out


def extract_context_kmer_tokens(
    norm_tokens: torch.Tensor,
    order: int,
    *,
    is_causal: bool,
    inputs_are_shifted: bool = True,
    valid_mask: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract anti-leakage k-mer context tuples of shape (B, T, order) in {0..21}."""
    offsets = get_anti_leakage_offsets(
        order,
        is_causal=is_causal,
        inputs_are_shifted=inputs_are_shifted,
    )
    bsz, seq_len = norm_tokens.shape
    device = norm_tokens.device
    pos = torch.arange(seq_len, device=device, dtype=torch.long)

    gathered_cols: list[torch.Tensor] = []
    for off in offsets:
        src_pos = pos + int(off)
        in_bounds = (src_pos >= 0) & (src_pos < seq_len)
        clamped_pos = src_pos.clamp(0, max(0, seq_len - 1))
        vals = norm_tokens[:, clamped_pos]
        if valid_mask is not None:
            src_valid = valid_mask[:, clamped_pos] & in_bounds.unsqueeze(0)
        else:
            src_valid = in_bounds.unsqueeze(0).expand(bsz, seq_len)
        if doc_ids is not None:
            same_doc = (doc_ids >= 0) & (doc_ids[:, clamped_pos] == doc_ids)
            src_valid = src_valid & same_doc
        col = torch.where(
            src_valid,
            vals,
            torch.full_like(vals, ENGRAM_BOUNDARY_TOKEN_ID),
        )
        gathered_cols.append(col)

    return torch.stack(gathered_cols, dim=-1)


class MultiHeadPrimeEngramLookup(nn.Module):
    """Multi-head multiplicative prime-hashed k-mer lookup table with zero target leakage."""

    hash_multipliers: torch.Tensor
    hash_salts: torch.Tensor
    bucket_primes: torch.Tensor

    def __init__(
        self,
        *,
        orders: tuple[int, ...] = (3, 4, 5),
        n_heads: int = 4,
        d_mem: int = 128,
        target_table_params: int,
        is_causal: bool,
        layer_seed_offset: int = 0,
    ) -> None:
        super().__init__()
        self.orders = validate_engram_orders(orders)
        self.n_heads = int(n_heads)
        self.d_mem = int(d_mem)
        self.is_causal = bool(is_causal)
        self.total_heads = len(self.orders) * self.n_heads
        if self.d_mem < self.total_heads:
            raise ValueError(
                f"d_mem ({self.d_mem}) must be >= total_heads ({self.total_heads})"
            )

        # Exact partition of d_mem across all (order, head) slots so concat dim == d_mem
        base_dim, rem = divmod(self.d_mem, self.total_heads)
        self.head_dims: tuple[int, ...] = tuple(
            base_dim + (1 if idx < rem else 0) for idx in range(self.total_heads)
        )
        assert sum(self.head_dims) == self.d_mem

        # Choose distinct prime bucket counts per head so sum(M_i * head_dim_i) ~= target_table_params
        raw_buckets = max(53, int(round(float(max(1, target_table_params)) / float(self.d_mem))))
        primes = distinct_primes_near(
            raw_buckets + int(layer_seed_offset) * 2,
            self.total_heads,
            step_stride=6 + 2 * (int(layer_seed_offset) % 5),
        )
        self.bucket_counts: tuple[int, ...] = primes

        max_k = max(self.orders)
        mult_mat = torch.zeros((self.total_heads, max_k), dtype=torch.int64)
        salts = torch.zeros((self.total_heads,), dtype=torch.int64)
        for slot_idx in range(self.total_heads):
            salts[slot_idx] = int(
                (slot_idx + 1 + 17 * int(layer_seed_offset)) * 0x27D4EB2F165667C5
            ) & 0x3FFFFFFFFFFFFFFF
            for j in range(max_k):
                p_idx = (slot_idx * 7 + j * 3 + int(layer_seed_offset) * 5) % len(
                    _HASH_MULTIPLIER_PRIMES
                )
                # Shift each position j by an extra power factor so permutations never collide
                pos_factor = (ENGRAM_ALPHABET_SIZE + 9 + 2 * j) ** (j + 1)
                mult_mat[slot_idx, j] = int(_HASH_MULTIPLIER_PRIMES[p_idx]) * int(pos_factor)

        self.register_buffer("hash_multipliers", mult_mat, persistent=False)
        self.register_buffer("hash_salts", salts, persistent=False)
        self.register_buffer(
            "bucket_primes",
            torch.tensor(self.bucket_counts, dtype=torch.int64),
            persistent=False,
        )

        # Named `engram_embed_tables` so Muon optimizer strictly excludes sparse tables -> AdamW!
        self.engram_embed_tables = nn.ModuleList(
            [
                nn.Embedding(num_embeddings=int(primes[idx]), embedding_dim=int(self.head_dims[idx]))
                for idx in range(self.total_heads)
            ]
        )
        self._init_tables()

    def _init_tables(self) -> None:
        for emb in self.engram_embed_tables:
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)

    @property
    def exact_table_params(self) -> int:
        return int(sum(emb.weight.numel() for emb in self.engram_embed_tables))

    def compute_bucket_indices(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        inputs_are_shifted: bool = True,
        doc_ids: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Compute deterministic prime-hashed bucket indices [(B, T), ...] across all (order, head) slots."""
        eff_mask = attention_mask
        if doc_ids is not None:
            doc_valid = doc_ids >= 0
            eff_mask = doc_valid if eff_mask is None else (eff_mask.to(dtype=torch.bool) & doc_valid)
        norm_tok = normalize_tokens_for_engram(
            input_ids,
            eff_mask,
            is_causal=self.is_causal,
        )
        valid_mask = eff_mask.to(dtype=torch.bool) if eff_mask is not None else None
        indices_per_slot: list[torch.Tensor] = []

        slot_base = 0
        for order in self.orders:
            kmers = extract_context_kmer_tokens(
                norm_tok,
                order,
                is_causal=self.is_causal,
                inputs_are_shifted=inputs_are_shifted,
                valid_mask=valid_mask,
                doc_ids=doc_ids,
            )  # (B, T, k)
            # Vectorized computation across all H heads for this n-gram order k:
            # kmers_plus1: (B, T, 1, k), mults: (1, 1, H, k)
            kmers_p1 = kmers.to(dtype=torch.int64).unsqueeze(2) + 1
            mults = self.hash_multipliers[slot_base : slot_base + self.n_heads, :order].view(
                1, 1, self.n_heads, order
            )
            salts = self.hash_salts[slot_base : slot_base + self.n_heads].view(1, 1, self.n_heads)
            moduli = self.bucket_primes[slot_base : slot_base + self.n_heads].view(
                1, 1, self.n_heads
            )

            raw_h = (kmers_p1 * mults).sum(dim=-1) + salts  # (B, T, H) positive int64
            mixed = raw_h ^ (raw_h >> 16) ^ (raw_h >> 31)
            mixed = mixed & 0x7FFFFFFFFFFFFFFF
            buckets = torch.remainder(mixed, moduli)  # (B, T, H)
            for h_i in range(self.n_heads):
                indices_per_slot.append(buckets[:, :, h_i])
            slot_base += self.n_heads

        return indices_per_slot

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        inputs_are_shifted: bool = True,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bucket_list = self.compute_bucket_indices(
            input_ids,
            attention_mask=attention_mask,
            inputs_are_shifted=inputs_are_shifted,
            doc_ids=doc_ids,
        )
        head_embs = [
            self.engram_embed_tables[idx](bucket_list[idx])
            for idx in range(self.total_heads)
        ]
        return torch.cat(head_embs, dim=-1)


class ContextGatedEngramBlock(nn.Module):
    """Context-gated RMSNorm linear projection fusing static Engram memory into backbone block."""

    def __init__(
        self,
        *,
        d_model: int,
        config: EngramConfig,
        target_table_params: int,
        is_causal: bool,
        n_layers_total: int,
        layer_idx: int,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_mem = int(config.d_mem)
        self.layer_idx = int(layer_idx)

        self.lookup = MultiHeadPrimeEngramLookup(
            orders=config.orders,
            n_heads=config.n_heads,
            d_mem=config.d_mem,
            target_table_params=target_table_params,
            is_causal=is_causal,
            layer_seed_offset=layer_idx,
        )
        self.mem_norm = _EngramRMSNorm(self.d_mem, eps=norm_eps)
        self.ctx_norm = _EngramRMSNorm(self.d_model, eps=norm_eps)

        # Dense 2D projections in d_mem space (trained with Muon when optimizer='muon')
        self.W_engram_val = nn.Linear(self.d_mem, self.d_model, bias=False)
        self.W_engram_gate_h = nn.Linear(self.d_model, self.d_mem, bias=False)
        self.W_engram_gate_e = nn.Linear(self.d_mem, self.d_mem, bias=False)

        residual_std = 0.02 / math.sqrt(2.0 * float(max(1, n_layers_total)))
        nn.init.normal_(self.W_engram_val.weight, mean=0.0, std=residual_std)
        nn.init.normal_(self.W_engram_gate_h.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.W_engram_gate_e.weight, mean=0.0, std=0.02)

    @property
    def exact_sparse_table_params(self) -> int:
        return self.lookup.exact_table_params

    def lookup_memory(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        inputs_are_shifted: bool = True,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lookup(
            input_ids,
            attention_mask=attention_mask,
            inputs_are_shifted=inputs_are_shifted,
            doc_ids=doc_ids,
        )

    def forward(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        inputs_are_shifted: bool = True,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        e_raw = self.lookup(
            input_ids,
            attention_mask=attention_mask,
            inputs_are_shifted=inputs_are_shifted,
            doc_ids=doc_ids,
        ).to(dtype=h.dtype)
        e_norm = self.mem_norm(e_raw)
        h_norm = self.ctx_norm(h)
        gate = torch.sigmoid(self.W_engram_gate_h(h_norm) + self.W_engram_gate_e(e_norm))
        return self.W_engram_val(gate * e_norm)


__all__ = [
    "ContextGatedEngramBlock",
    "ENGRAM_ALPHABET_SIZE",
    "ENGRAM_BOUNDARY_TOKEN_ID",
    "ENGRAM_MASK_TOKEN_ID",
    "MultiHeadPrimeEngramLookup",
    "PUNCTURED_BIDIRECTIONAL_OFFSETS",
    "distinct_primes_near",
    "extract_context_kmer_tokens",
    "get_anti_leakage_offsets",
    "next_prime",
    "normalize_tokens_for_engram",
]
