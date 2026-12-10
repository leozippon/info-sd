"""Pan-Modal Architecture Arena models: 5 Controlled SOTA Gatekeepers + 5 Novel ISD Candidates."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import (
        create_block_mask as _create_flex_block_mask,
        flex_attention as _raw_flex_attention,
    )

    _HAS_FLEX_ATTENTION = True
except Exception:  # pragma: no cover
    _create_flex_block_mask = None  # type: ignore[assignment]
    _raw_flex_attention = None  # type: ignore[assignment]
    _HAS_FLEX_ATTENTION = False

_COMPILED_FLEX_ATTENTION: Any = None
_FLEX_ATTENTION_DISABLED: bool = False

from ..architectures.engram import MultiHeadPrimeEngramLookup
from ..architectures.residual_routing import attnres_depth_aggregate, attnres_key_rmsnorm
from .spec import (
    ALT_MASK_AA_ID,
    AUX_BURIAL_DIM,
    AUX_CONTACT_PROJ_DIM,
    ArenaModelSpec,
    FLOW_FORMER_HEADS,
    FLOW_TARGET_DIM,
    FLOW_TIME_DIM,
    ITER_PAIR_RANK,
    MASK_AA_ID,
    MASK_Z_ID,
    PAD_AA_ID,
    PAD_Z_ID,
    PROSST_COMPOUND_VOCAB_SIZE,
    PROSST_OUTPUT_VOCAB_SIZE,
    PROSST_PAD_ID,
    PROSST_PAIR_RANK,
    PROSST_REL_POS_BINS,
    SE3_FLASH_NODE_IN_DIM,
    SE3_KNN_EDGE_IN_DIM,
    SE3_KNN_K,
    SE3_KNN_RBF_KERNELS,
    SE3_NODE_IN_DIM,
    SE3_PAIR_HIDDEN_DIM,
    SE3_PAIR_IN_DIM,
    SE3_RBF_KERNELS,
    SEQ_INPUT_VOCAB_SIZE,
    VOCAB_AA,
    Z_INPUT_VOCAB_SIZE,
    Z_VOCAB_SIZE,
    exact_arena_param_breakdown,
    resolve_champion_cross_homolog_layers,
    resolve_champion_macro_block_ends,
    resolve_cross_homolog_layers,
    resolve_flash_looped_partition,
    resolve_looped_partition,
    solve_arena_scale,
)

LOCAL_OFFSETS: tuple[int, ...] = (-4, -3, -2, -1, 1, 2, 3, 4)


class RMSNorm(nn.Module):
    """FP32-variance RMSNorm preserving precision under BF16 autocast."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms * self.weight.float()).to(dtype=x.dtype)


def precompute_rope_cos_sin(
    max_seq_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute `(cos, sin)` tables of shape `(1, 1, max_seq_len, head_dim // 2)` in float32."""
    half = int(head_dim) // 2
    inv_freq = 1.0 / (
        float(base) ** (torch.arange(0, half, dtype=torch.float32, device=device) / float(half))
    )
    pos = torch.arange(int(max_seq_len), dtype=torch.float32, device=device)
    angles = torch.outer(pos, inv_freq)  # [T, half]
    return torch.cos(angles).view(1, 1, -1, half), torch.sin(angles).view(1, 1, -1, half)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply rotary positional embedding to `x` of shape `[B, H, T, head_dim]`."""
    seq_len = x.shape[2]
    if pos_ids is not None:
        c = cos[0, 0, pos_ids].unsqueeze(1).to(dtype=x.dtype)
        s = sin[0, 0, pos_ids].unsqueeze(1).to(dtype=x.dtype)
    else:
        c = cos[:, :, :seq_len, :].to(dtype=x.dtype)
        s = sin[:, :, :seq_len, :].to(dtype=x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def extract_doc_spans_from_doc_ids(doc_ids: torch.Tensor) -> list[tuple[int, int, int]]:
    """Extract `[(row_b, col_s0, col_s1), ...]` ordered by document ID `0 .. N_docs - 1`."""
    doc_np = doc_ids.detach().cpu().numpy()
    max_d = int(doc_np.max()) if doc_np.size > 0 else -1
    if max_d < 0:
        return []
    spans: list[tuple[int, int, int] | None] = [None] * (max_d + 1)
    for row_b in range(int(doc_np.shape[0])):
        row = doc_np[row_b]
        pos = np.flatnonzero(row >= 0)
        if pos.size == 0:
            continue
        vals = row[pos]
        breaks = np.flatnonzero(vals[1:] != vals[:-1]) + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [pos.size]))
        for st_i, en_i in zip(starts.tolist(), ends.tolist()):
            d_id = int(vals[st_i])
            s0 = int(pos[st_i])
            s1 = int(pos[en_i - 1]) + 1
            spans[d_id] = (int(row_b), s0, s1)
    return [sp for sp in spans if sp is not None]


def derive_pos_ids_from_doc_spans(
    doc_ids: torch.Tensor,
    doc_spans: Sequence[tuple[int, int, int]],
) -> torch.Tensor:
    """Construct intra-document `0 .. L_d - 1` residue position IDs (`0` on tail pad) from `doc_spans`."""
    pos_buf = np.zeros(tuple(int(x) for x in doc_ids.shape), dtype=np.int64)
    for row_b, s0, s1 in doc_spans:
        ln = max(0, int(s1 - s0))
        if ln > 0:
            pos_buf[int(row_b), int(s0) : int(s1)] = np.arange(ln, dtype=np.int64)
    return torch.from_numpy(pos_buf).to(device=doc_ids.device, dtype=torch.long)


def build_packed_doc_sdpa_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build exact pad-safe boolean SDPA mask `[B, 1, L, L]` isolating packed documents."""
    bsz, seq_len = doc_ids.shape
    del bsz
    same_real_doc = (doc_ids[:, None, :, None] >= 0) & (
        doc_ids[:, None, :, None] == doc_ids[:, None, None, :]
    )
    if bool((doc_ids < 0).any().item()):
        diag = torch.eye(seq_len, dtype=torch.bool, device=doc_ids.device).view(1, 1, seq_len, seq_len)
        return same_real_doc | diag
    return same_real_doc


def _get_compiled_flex_attention() -> Any | None:
    global _COMPILED_FLEX_ATTENTION, _FLEX_ATTENTION_DISABLED
    if not _HAS_FLEX_ATTENTION or _FLEX_ATTENTION_DISABLED or _raw_flex_attention is None:
        return None
    if _COMPILED_FLEX_ATTENTION is None:
        try:
            _COMPILED_FLEX_ATTENTION = torch.compile(_raw_flex_attention)
        except Exception:
            _FLEX_ATTENTION_DISABLED = True
            return None
    return _COMPILED_FLEX_ATTENTION


@dataclass
class PackedDocumentAttentionMask:
    """Per-forward document-isolated attention mask wrapping CUDA FlexAttention BlockMask + SDPA fallback."""

    doc_ids: torch.Tensor
    flex_block_mask: Any | None = None
    _sdpa_bool_mask: torch.Tensor | None = None

    def get_sdpa_mask(self) -> torch.Tensor:
        if self._sdpa_bool_mask is None:
            self._sdpa_bool_mask = build_packed_doc_sdpa_mask(self.doc_ids)
        return self._sdpa_bool_mask


def build_packed_document_attention_mask(
    doc_ids: torch.Tensor,
    *,
    pair_bias: torch.Tensor | None = None,
    allow_flex_attention: bool = True,
) -> PackedDocumentAttentionMask | torch.Tensor:
    """Construct document-isolated attention mask once per forward pass."""
    if pair_bias is not None:
        bsz, seq_len = doc_ids.shape
        sdpa_bool = build_packed_doc_sdpa_mask(doc_ids)
        float_mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=pair_bias.dtype, device=doc_ids.device)
        float_mask.masked_fill_(~sdpa_bool, -1.0e4)
        return pair_bias + float_mask

    if (
        allow_flex_attention
        and doc_ids.is_cuda
        and _HAS_FLEX_ATTENTION
        and not _FLEX_ATTENTION_DISABLED
        and _create_flex_block_mask is not None
    ):
        compiled_fn = _get_compiled_flex_attention()
        if compiled_fn is not None:
            try:
                bsz, seq_len = doc_ids.shape

                def _doc_mask_mod(
                    b: torch.Tensor,
                    _h: torch.Tensor,
                    q_idx: torch.Tensor,
                    kv_idx: torch.Tensor,
                ) -> torch.Tensor:
                    d_q = doc_ids[b, q_idx]
                    d_kv = doc_ids[b, kv_idx]
                    return ((d_q >= 0) & (d_q == d_kv)) | (q_idx == kv_idx)

                bm = _create_flex_block_mask(
                    _doc_mask_mod,
                    B=bsz,
                    H=None,
                    Q_LEN=seq_len,
                    KV_LEN=seq_len,
                    device=doc_ids.device,
                )
                return PackedDocumentAttentionMask(doc_ids=doc_ids, flex_block_mask=bm)
            except Exception:
                pass

    return PackedDocumentAttentionMask(
        doc_ids=doc_ids,
        flex_block_mask=None,
        _sdpa_bool_mask=build_packed_doc_sdpa_mask(doc_ids),
    )


def _run_self_attention_kernel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_bias: torch.Tensor | PackedDocumentAttentionMask | None,
) -> torch.Tensor:
    """Dispatch self-attention via compiled CUDA FlexAttention BlockMask or exact SDPA fallback."""
    global _FLEX_ATTENTION_DISABLED
    if isinstance(attn_bias, PackedDocumentAttentionMask):
        if attn_bias.flex_block_mask is not None and not _FLEX_ATTENTION_DISABLED:
            compiled_fn = _get_compiled_flex_attention()
            if compiled_fn is not None:
                try:
                    return compiled_fn(q, k, v, block_mask=attn_bias.flex_block_mask)
                except Exception:
                    _FLEX_ATTENTION_DISABLED = True
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.get_sdpa_mask())
    mask = attn_bias.to(dtype=q.dtype) if (attn_bias is not None and attn_bias.is_floating_point()) else attn_bias
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def attnres_key_rmsnorm_fp32(x_fp32: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free FP32 RMSNorm key normalization for Block-AttnRes routing."""
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return x_fp32 * inv_rms


def attnres_depth_aggregate_fp32(
    query_vec: torch.Tensor,
    sources_fp32: Sequence[torch.Tensor],
    normed_keys_fp32: Sequence[torch.Tensor],
    *,
    out_dtype: torch.dtype,
    scaled_by_sqrt_d: bool = False,
) -> torch.Tensor:
    """Exact FP32 cross-depth softmax routing across block taps for zero geometric erasure."""
    amp_dev = "cuda" if query_vec.is_cuda else "cpu"
    with torch.amp.autocast(amp_dev, enabled=False):
        d = max(1, int(query_vec.shape[-1]))
        scale = (1.0 / math.sqrt(float(d))) if scaled_by_sqrt_d else min(1.0, 512.0 / float(d))
        q_f = query_vec.float() * scale
        if len(sources_fp32) == 1:
            return sources_fp32[0].to(dtype=out_dtype)
        logits = torch.stack([torch.matmul(k, q_f) for k in normed_keys_fp32], dim=0)  # [S, B, L]
        alpha = F.softmax(logits, dim=0)
        out_f = alpha[0].unsqueeze(-1) * sources_fp32[0]
        for idx in range(1, len(sources_fp32)):
            out_f = out_f + alpha[idx].unsqueeze(-1) * sources_fp32[idx]
    return out_f.to(dtype=out_dtype)


def _dihedral_sin_cos(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    valid: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(sin, cos)` of 4-point torsion angle strictly gated by `valid`."""
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_u = b1 / torch.linalg.norm(b1, dim=-1, keepdim=True).clamp(min=eps)
    v = b0 - (b0 * b1_u).sum(dim=-1, keepdim=True) * b1_u
    w = b2 - (b2 * b1_u).sum(dim=-1, keepdim=True) * b1_u
    x = (v * w).sum(dim=-1)
    y = (torch.cross(b1_u, v, dim=-1) * w).sum(dim=-1)
    r = torch.sqrt((x * x + y * y).clamp(min=eps * eps))
    return (
        torch.where(valid, y / r, torch.zeros_like(y)),
        torch.where(valid, x / r, torch.zeros_like(x)),
    )


def build_strict_se3_local_frames(
    ca_safe: torch.Tensor,
    active_3d_mask: torch.Tensor,
    *,
    coords_ncaco: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build proper SO(3) per-residue frames `(R_i, frame_ok, has_4atom)` strictly from `active_3d_mask`.

    Guarantees ZERO coordinate leakage from any residue where `active_3d_mask == False` or across packed documents.
    """
    bsz, seq_len, _ = ca_safe.shape
    dev = ca_safe.device
    act = active_3d_mask.to(dtype=torch.bool)
    if doc_ids is not None:
        act = act & (doc_ids >= 0)

    has_4atom = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
    if coords_ncaco is not None and coords_ncaco.shape[2] >= 3:
        ncaco = coords_ncaco.float()
        n_raw = ncaco[:, :, 0, :]
        ca_raw = ncaco[:, :, 1, :]
        c_raw = ncaco[:, :, 2, :]
        ok_ncac = (
            act
            & torch.isfinite(n_raw).all(dim=-1)
            & torch.isfinite(ca_raw).all(dim=-1)
            & torch.isfinite(c_raw).all(dim=-1)
        )
        n_s = torch.where(ok_ncac.unsqueeze(-1), n_raw, torch.zeros_like(n_raw))
        ca_s = torch.where(ok_ncac.unsqueeze(-1), ca_raw, torch.zeros_like(ca_raw))
        c_s = torch.where(ok_ncac.unsqueeze(-1), c_raw, torch.zeros_like(c_raw))
        u1 = c_s - ca_s
        u2 = n_s - ca_s
        frame_ok = ok_ncac
        has_4atom = ok_ncac
    elif doc_ids is not None:
        if seq_len < 3:
            eye = torch.eye(3, dtype=torch.float32, device=dev).view(1, 1, 3, 3).expand(bsz, seq_len, 3, 3)
            z_b = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
            return eye, z_b, z_b
        pad_d = torch.full((bsz, 2), -2, dtype=doc_ids.dtype, device=dev)
        d_pad = torch.cat([pad_d, doc_ids, pad_d], dim=1)  # [B, L+4]
        z_ca = torch.zeros((bsz, 2, 3), dtype=ca_safe.dtype, device=dev)
        ca_pad = torch.cat([z_ca, ca_safe, z_ca], dim=1)
        z_m = torch.zeros((bsz, 2), dtype=torch.bool, device=dev)
        act_pad = torch.cat([z_m, act, z_m], dim=1)

        d_cur = d_pad[:, 2:-2]
        d_m1 = d_pad[:, 1:-3]
        d_m2 = d_pad[:, 0:-4]
        d_p1 = d_pad[:, 3:-1]
        d_p2 = d_pad[:, 4:]

        ca_cur = ca_pad[:, 2:-2]
        ca_m1 = ca_pad[:, 1:-3]
        ca_m2 = ca_pad[:, 0:-4]
        ca_p1 = ca_pad[:, 3:-1]
        ca_p2 = ca_pad[:, 4:]

        act_m1 = act_pad[:, 1:-3]
        act_m2 = act_pad[:, 0:-4]
        act_p1 = act_pad[:, 3:-1]
        act_p2 = act_pad[:, 4:]

        is_real = d_cur >= 0
        has_prev = is_real & (d_m1 == d_cur)
        has_next = is_real & (d_p1 == d_cur)
        is_start = is_real & (~has_prev) & has_next & (d_p2 == d_cur)
        is_end = is_real & (~has_next) & has_prev & (d_m2 == d_cur)
        is_mid = has_prev & has_next

        u1 = torch.where(
            is_end.unsqueeze(-1),
            ca_cur - ca_m1,
            ca_p1 - ca_cur,
        )
        u2 = torch.where(
            is_start.unsqueeze(-1),
            ca_p2 - ca_cur,
            torch.where(is_end.unsqueeze(-1), ca_m2 - ca_cur, ca_m1 - ca_cur),
        )
        frame_ok = (
            (is_mid & act & act_m1 & act_p1)
            | (is_start & act & act_p1 & act_p2)
            | (is_end & act & act_m1 & act_m2)
        )
    else:
        if seq_len < 3:
            eye = torch.eye(3, dtype=torch.float32, device=dev).view(1, 1, 3, 3).expand(bsz, seq_len, 3, 3)
            z_b = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
            return eye, z_b, z_b
        ca_next = torch.cat([ca_safe[:, 1:, :], ca_safe[:, -1:, :]], dim=1)
        ca_prev = torch.cat([ca_safe[:, 2:3, :], ca_safe[:, :-1, :]], dim=1)
        u1 = ca_next - ca_safe
        u1[:, -1, :] = ca_safe[:, -1, :] - ca_safe[:, -2, :]
        u2 = ca_prev - ca_safe
        u2[:, -1, :] = ca_safe[:, -3, :] - ca_safe[:, -1, :]

        m_next = torch.cat([act[:, 1:], act[:, -2:-1]], dim=1)
        m_prev = torch.cat([act[:, 2:3], act[:, :-1]], dim=1)
        m_prev[:, -1] = act[:, -3]
        frame_ok = act & m_next & m_prev

    e1 = u1 / torch.linalg.norm(u1, dim=-1, keepdim=True).clamp(min=eps)
    orth = u2 - (u2 * e1).sum(dim=-1, keepdim=True) * e1
    orth_norm = torch.linalg.norm(orth, dim=-1, keepdim=True)
    frame_ok = frame_ok & (orth_norm.squeeze(-1) > 1e-4)
    e2 = orth / orth_norm.clamp(min=eps)
    e3 = torch.cross(e1, e2, dim=-1)
    R = torch.stack([e1, e2, e3], dim=-1)
    eye = torch.eye(3, dtype=torch.float32, device=dev).view(1, 1, 3, 3)
    R = torch.where(frame_ok.view(bsz, seq_len, 1, 1), R, eye)
    return R, frame_ok, has_4atom


class SE3ContinuousReader(nn.Module):
    """Quantization-free SE(3)-invariant continuous 3D geometric reader.

    Supports both legacy dual-level dropout and Round-2 Zero-Gated Tri-State Stratified 3D Conditioning:
      - `zero_gated_tristate=True` (`Cand-R1` & `Cand-R2`):
        * Zero-initialized `se3_node_gate` and `se3_pair_gate` (`0` variance shock to Layer-0 `tok_emb`).
        * Exact `0.0` node perturbation and `None` pair bias in `0%`-coord Pure-Sequence Mode.
        * Masked-site `local_geom` blanking (`seq_is_masked`) preventing micro-feature target leakage.
        * Soft-capped pairwise bias `4.0 * tanh(pair_raw / 4.0) * se3_pair_gate`.
        * Tri-State Stratified 3D Dropout in training (`45%` Pure-Seq `0%`, `30%` Intact `100%` 3D,
          `25%` Partial `U[0.35, 0.85]` 3D).
      - Bit-for-bit forward equivalence between `coords_xyz=None` (`0%`-coord) and `(coords_xyz, struct_mask=0)`.
    """

    rbf_centers: torch.Tensor
    rbf_gamma: torch.Tensor

    def __init__(
        self,
        *,
        d_model: int,
        pair_heads: int,
        p_chain_drop: float = 0.40,
        p_res_drop: float = 0.30,
        norm_eps: float = 1e-6,
        zero_gated_tristate: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.pair_heads = int(pair_heads)
        self.p_chain_drop = float(p_chain_drop)
        self.p_res_drop = float(p_res_drop)
        self.zero_gated_tristate = bool(zero_gated_tristate)

        centers = torch.linspace(2.0, 22.0, SE3_RBF_KERNELS, dtype=torch.float32)
        step = 20.0 / float(max(1, SE3_RBF_KERNELS - 1))
        gamma = torch.tensor(1.0 / (2.0 * step * step), dtype=torch.float32)
        self.register_buffer("rbf_centers", centers, persistent=False)
        self.register_buffer("rbf_gamma", gamma, persistent=False)

        if self.zero_gated_tristate:
            self.null_3d_emb: nn.Parameter | None = None
            self.se3_node_gate: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.d_model, dtype=torch.float32)
            )
            self.se3_pair_gate: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.pair_heads, dtype=torch.float32)
            )
        else:
            self.null_3d_emb = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))
            self.se3_node_gate = None
            self.se3_pair_gate = None

        self.node_fc1 = nn.Linear(SE3_NODE_IN_DIM, self.d_model, bias=False)
        self.node_fc2 = nn.Linear(self.d_model, self.d_model, bias=False)
        self.node_norm = RMSNorm(self.d_model, eps=norm_eps)

        self.pair_fc1 = nn.Linear(SE3_PAIR_IN_DIM, SE3_PAIR_HIDDEN_DIM, bias=False)
        self.pair_fc2 = nn.Linear(SE3_PAIR_HIDDEN_DIM, self.pair_heads, bias=False)

        if self.null_3d_emb is not None:
            nn.init.normal_(self.null_3d_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.node_fc1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.node_fc2.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pair_fc1.weight, mean=0.0, std=0.02)
        if self.zero_gated_tristate:
            # Non-zero projection under zero-init se3_pair_gate gives immediate first-order gate gradients
            nn.init.normal_(self.pair_fc2.weight, mean=0.0, std=0.02)
        else:
            nn.init.zeros_(self.pair_fc2.weight)

    def resolve_active_3d_mask(
        self,
        *,
        valid_mask: torch.Tensor,
        coords_xyz: torch.Tensor | None,
        coords_ncaco: torch.Tensor | None,
        struct_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(has_gt_3d_res [B, L], active_3d_res [B, L])` after dropout."""
        bsz, seq_len = valid_mask.shape
        dev = valid_mask.device
        v_mask = valid_mask.to(dtype=torch.bool)

        ca_src = (
            coords_ncaco[:, :, 1, :]
            if (coords_ncaco is not None and coords_ncaco.shape[2] >= 2)
            else coords_xyz
        )
        if ca_src is None:
            z = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
            return z, z

        has_gt = v_mask & torch.isfinite(ca_src).all(dim=-1)
        if struct_mask is not None:
            sm = struct_mask.to(device=dev, dtype=torch.bool)
            if sm.ndim == 1:
                sm = sm.unsqueeze(1).expand(bsz, seq_len)
            active = has_gt & sm
            return has_gt, active

        if self.training:
            if self.zero_gated_tristate:
                # Tri-State Stratified 3D Dropout: 45% Pure-Seq, 30% Intact 100% 3D, 25% Partial U[0.35, 0.85]
                strata = (
                    torch.arange(bsz, dtype=torch.float32, device=dev) + torch.rand((bsz,), device=dev)
                ) / float(max(1, bsz))
                u_b = strata[torch.randperm(bsz, device=dev)].unsqueeze(1)
                is_intact = (u_b >= 0.45) & (u_b < 0.75)
                is_partial = u_b >= 0.75
                keep_rate_b = 0.35 + 0.50 * torch.rand((bsz, 1), device=dev)
                partial_mask = torch.rand((bsz, seq_len), device=dev) < keep_rate_b
                active = has_gt & (is_intact | (is_partial & partial_mask))
                return has_gt, active
            keep_chain = torch.rand((bsz, 1), device=dev) >= self.p_chain_drop
            keep_res = torch.rand((bsz, seq_len), device=dev) >= self.p_res_drop
            active = has_gt & keep_chain & keep_res
            return has_gt, active

        return has_gt, has_gt

    def forward(
        self,
        *,
        valid_mask: torch.Tensor,
        coords_xyz: torch.Tensor | None = None,
        coords_ncaco: torch.Tensor | None = None,
        local_geom: torch.Tensor | None = None,
        struct_mask: torch.Tensor | None = None,
        seq_is_masked: torch.Tensor | None = None,
        target_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Return `(node_emb [B, L, d], pair_bias [B, H_pair, L, L] | None, has_gt_3d, active_3d)`."""
        bsz, seq_len = valid_mask.shape
        dev = valid_mask.device
        v_mask = valid_mask.to(dtype=torch.bool)

        has_gt_3d, active_3d = self.resolve_active_3d_mask(
            valid_mask=v_mask,
            coords_xyz=coords_xyz,
            coords_ncaco=coords_ncaco,
            struct_mask=struct_mask,
        )

        # Fast path: 0%-coord Pure-Sequence Mode OR struct_mask == 0
        if not bool(active_3d.any().item()):
            if self.zero_gated_tristate:
                z_node = torch.zeros((bsz, seq_len, self.d_model), dtype=target_dtype, device=dev)
                return z_node, None, has_gt_3d, active_3d
            assert self.null_3d_emb is not None
            null_vec = self.null_3d_emb.to(dtype=target_dtype).view(1, 1, self.d_model).expand(bsz, seq_len, -1)
            null_masked = torch.where(v_mask.unsqueeze(-1), null_vec, torch.zeros_like(null_vec))
            return null_masked, None, has_gt_3d, active_3d

        ca_raw = (
            coords_ncaco[:, :, 1, :].float()
            if (coords_ncaco is not None and coords_ncaco.shape[2] >= 2)
            else (coords_xyz.float() if coords_xyz is not None else torch.zeros((bsz, seq_len, 3), device=dev))
        )
        # Strictly zero out coordinates wherever active_3d is False BEFORE any arithmetic!
        ca_safe = torch.where(active_3d.unsqueeze(-1), ca_raw, torch.zeros_like(ca_raw))
        R, frame_ok, has_4atom = build_strict_se3_local_frames(
            ca_safe,
            active_3d,
            coords_ncaco=coords_ncaco,
        )

        node_parts: list[torch.Tensor] = []
        # 1) 8 sequential offsets: local-frame displacement + inverse distance (32 channels)
        for off in LOCAL_OFFSETS:
            if abs(off) >= seq_len:
                node_parts.append(torch.zeros((bsz, seq_len, 4), dtype=torch.float32, device=dev))
                continue
            if off > 0:
                sh = torch.cat([ca_safe[:, off:, :], torch.zeros((bsz, off, 3), device=dev)], dim=1)
                m_sh = torch.cat([active_3d[:, off:], torch.zeros((bsz, off), dtype=torch.bool, device=dev)], dim=1)
            else:
                k = -off
                sh = torch.cat([torch.zeros((bsz, k, 3), device=dev), ca_safe[:, :-k, :]], dim=1)
                m_sh = torch.cat([torch.zeros((bsz, k), dtype=torch.bool, device=dev), active_3d[:, :-k]], dim=1)
            both_act = active_3d & m_sh
            delta_w = sh - ca_safe
            dist = torch.linalg.norm(delta_w, dim=-1, keepdim=True)
            inv_d = torch.where(both_act.unsqueeze(-1), 1.0 / (1.0 + dist * 0.25), torch.zeros_like(dist))
            v_loc = torch.einsum("blij,bli->blj", R, delta_w) * 0.25
            v_loc = torch.where((frame_ok & m_sh).unsqueeze(-1), v_loc, torch.zeros_like(v_loc))
            node_parts.append(torch.cat([v_loc, inv_d], dim=-1))

        # 2) Backbone / virtual C_alpha bond & torsion (sin, cos) (6 channels)
        if coords_ncaco is not None and coords_ncaco.shape[2] >= 3 and seq_len >= 2:
            ncaco = coords_ncaco.float()
            n_s = torch.where(has_4atom.unsqueeze(-1), ncaco[:, :, 0, :], torch.zeros_like(ca_safe))
            ca_s = torch.where(has_4atom.unsqueeze(-1), ncaco[:, :, 1, :], torch.zeros_like(ca_safe))
            c_s = torch.where(has_4atom.unsqueeze(-1), ncaco[:, :, 2, :], torch.zeros_like(ca_safe))
            phi_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            phi_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            psi_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            psi_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            omg_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            omg_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            vp = has_4atom[:, :-1] & has_4atom[:, 1:]
            sp, cp = _dihedral_sin_cos(c_s[:, :-1], n_s[:, 1:], ca_s[:, 1:], c_s[:, 1:], vp)
            phi_s[:, 1:], phi_c[:, 1:] = sp, cp
            ss, cs = _dihedral_sin_cos(n_s[:, :-1], ca_s[:, :-1], c_s[:, :-1], n_s[:, 1:], vp)
            psi_s[:, :-1], psi_c[:, :-1] = ss, cs
            so, co = _dihedral_sin_cos(ca_s[:, :-1], c_s[:, :-1], n_s[:, 1:], ca_s[:, 1:], vp)
            omg_s[:, 1:], omg_c[:, 1:] = so, co
            node_parts.append(torch.stack([phi_s, phi_c, psi_s, psi_c, omg_s, omg_c], dim=-1))
        else:
            t1_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            t1_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            t2_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            t2_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            ba_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            ba_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
            if seq_len >= 4:
                v4 = active_3d[:, :-3] & active_3d[:, 1:-2] & active_3d[:, 2:-1] & active_3d[:, 3:]
                st, ct = _dihedral_sin_cos(
                    ca_safe[:, :-3], ca_safe[:, 1:-2], ca_safe[:, 2:-1], ca_safe[:, 3:], v4
                )
                t1_s[:, 1:-2], t1_c[:, 1:-2] = st, ct
                t2_s[:, 2:-1], t2_c[:, 2:-1] = st, ct
            if seq_len >= 3:
                v3 = active_3d[:, :-2] & active_3d[:, 1:-1] & active_3d[:, 2:]
                up = ca_safe[:, :-2] - ca_safe[:, 1:-1]
                un = ca_safe[:, 2:] - ca_safe[:, 1:-1]
                up = up / torch.linalg.norm(up, dim=-1, keepdim=True).clamp(min=1e-6)
                un = un / torch.linalg.norm(un, dim=-1, keepdim=True).clamp(min=1e-6)
                ca_ang = (up * un).sum(dim=-1).clamp(-1.0, 1.0)
                sa_ang = torch.sqrt((1.0 - ca_ang * ca_ang).clamp(min=0.0))
                ba_s[:, 1:-1] = torch.where(v3, sa_ang, torch.zeros_like(sa_ang))
                ba_c[:, 1:-1] = torch.where(v3, ca_ang, torch.zeros_like(ca_ang))
            node_parts.append(torch.stack([t1_s, t1_c, t2_s, t2_c, ba_s, ba_c], dim=-1))

        # 3) Optional local continuous geometry padded/clamped to 6 channels
        # Blank out local_geom at sequence-masked target sites in zero_gated_tristate mode to prevent micro-feature leakage
        loc_buf = torch.zeros((bsz, seq_len, 6), dtype=torch.float32, device=dev)
        if local_geom is not None and local_geom.shape[-1] > 0:
            c_take = min(6, int(local_geom.shape[-1]))
            lg = local_geom[..., :c_take].float()
            lg_allow = active_3d
            if self.zero_gated_tristate and seq_is_masked is not None:
                lg_allow = lg_allow & (~seq_is_masked.to(device=dev, dtype=torch.bool))
            lg = torch.where(lg_allow.unsqueeze(-1) & torch.isfinite(lg), lg, torch.zeros_like(lg))
            loc_buf[:, :, :c_take] = lg
        node_parts.append(loc_buf)

        # 4) Frame & 4-atom validity indicators (2 channels) -> total 46 channels
        node_parts.append(
            torch.stack([frame_ok.to(torch.float32), has_4atom.to(torch.float32)], dim=-1)
        )
        node_in = torch.cat(node_parts, dim=-1).to(dtype=target_dtype)
        h_geom = self.node_norm(self.node_fc2(F.silu(self.node_fc1(node_in))))
        amp_dev = "cuda" if node_in.is_cuda else "cpu"
        if self.zero_gated_tristate:
            assert self.se3_node_gate is not None
            with torch.amp.autocast(amp_dev, enabled=False):
                gated_geom = (h_geom.float() * self.se3_node_gate.float()).to(dtype=target_dtype)
            node_out = torch.where(
                (active_3d & v_mask).unsqueeze(-1),
                gated_geom,
                torch.zeros_like(gated_geom),
            )
        else:
            assert self.null_3d_emb is not None
            null_vec = self.null_3d_emb.to(dtype=target_dtype).view(1, 1, self.d_model).expand(bsz, seq_len, -1)
            node_out = torch.where(active_3d.unsqueeze(-1), h_geom, null_vec)
            node_out = torch.where(v_mask.unsqueeze(-1), node_out, torch.zeros_like(node_out))

        # Pairwise SE(3)-invariant features [B, L, L, 23]: 16 RBFs + 3 local unit dir + 4 clamped seq sep
        diff_ij = ca_safe.unsqueeze(2) - ca_safe.unsqueeze(1)
        vec_ij = -diff_ij  # x_j - x_i: [B, L, L, 3]
        dist_ij = torch.sqrt((vec_ij * vec_ij).sum(dim=-1).clamp(min=1e-12))
        rbf = torch.exp(
            -self.rbf_gamma * ((dist_ij.unsqueeze(-1) - self.rbf_centers.view(1, 1, 1, -1)) ** 2)
        )  # [B, L, L, 16]
        unit_world = vec_ij / (dist_ij.unsqueeze(-1) + 1.0e-5)
        # R_i^T @ unit_world_{ij}: R has shape [B, L, 3_world, 3_local]
        unit_local = torch.einsum("blwc,blmw->blmc", R, unit_world)
        unit_local = torch.where(
            frame_ok.view(bsz, seq_len, 1, 1),
            unit_local,
            torch.zeros_like(unit_local),
        )

        pos_idx = torch.arange(seq_len, dtype=torch.float32, device=dev)
        rel_sep = pos_idx.view(1, -1) - pos_idx.view(-1, 1)  # j - i: [L, L]
        sep_signed = (rel_sep.clamp(-32.0, 32.0) / 32.0).view(1, seq_len, seq_len, 1).expand(bsz, -1, -1, 1)
        sep_abs = (rel_sep.abs().clamp(0.0, 64.0) / 64.0).view(1, seq_len, seq_len, 1).expand(bsz, -1, -1, 1)
        sep_short = (rel_sep.abs() <= 5.0).to(torch.float32).view(1, seq_len, seq_len, 1).expand(bsz, -1, -1, 1)
        sep_long = (rel_sep.abs() >= 24.0).to(torch.float32).view(1, seq_len, seq_len, 1).expand(bsz, -1, -1, 1)

        pair_feat = torch.cat([rbf, unit_local, sep_signed, sep_abs, sep_short, sep_long], dim=-1)
        pair_raw = self.pair_fc2(F.silu(self.pair_fc1(pair_feat.to(dtype=target_dtype)))).permute(0, 3, 1, 2)
        pair_3d_ok = active_3d.unsqueeze(2) & active_3d.unsqueeze(1)
        if self.zero_gated_tristate:
            assert self.se3_pair_gate is not None
            with torch.amp.autocast(amp_dev, enabled=False):
                pair_capped = 4.0 * torch.tanh(pair_raw.float() / 4.0)
                pair_gated = (pair_capped * self.se3_pair_gate.float().view(1, -1, 1, 1)).to(dtype=target_dtype)
            pair_bias = torch.where(pair_3d_ok.unsqueeze(1), pair_gated, torch.zeros_like(pair_gated))
        else:
            pair_bias = torch.where(pair_3d_ok.unsqueeze(1), pair_raw, torch.zeros_like(pair_raw))
        return node_out, pair_bias, has_gt_3d, active_3d


@dataclass
class SpatialKNNPack:
    """Precomputed `torch.no_grad()` `K=12` spatial-KNN graph pack (`0` `attn_bias`, `<0.3ms` BF16 MP)."""

    knn_idx: torch.Tensor  # [B, L, K] int64
    knn_edge_feat: torch.Tensor  # [B, L, K, 12] float32
    knn_valid: torch.Tensor  # [B, L, K] bool
    active_3d: torch.Tensor  # [B, L] bool


class SpatialKNNMessageBlock(nn.Module):
    """Zero-initialized BF16 `K=12` Spatial-KNN message-passing residual block (`ZERO` `attn_mask`!)."""

    def __init__(self, d_model: int, d_knn: int, *, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_knn = int(d_knn)
        self.norm = RMSNorm(self.d_model, eps=norm_eps)
        self.v_proj = nn.Linear(self.d_model, self.d_knn, bias=False)
        self.edge_proj = nn.Linear(SE3_KNN_EDGE_IN_DIM, self.d_knn, bias=True)
        self.w_knn_out = nn.Linear(self.d_knn, self.d_model, bias=False)

        nn.init.normal_(self.v_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.edge_proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.edge_proj.bias, 0.5)
        nn.init.zeros_(self.w_knn_out.weight)

    def forward(self, x: torch.Tensor, pack: SpatialKNNPack) -> torch.Tensor:
        h_v = self.v_proj(self.norm(x))  # [B, L, d_knn]
        bsz, seq_len, k_eff = pack.knn_idx.shape
        flat_idx = pack.knn_idx.reshape(bsz, seq_len * k_eff, 1).expand(-1, -1, self.d_knn)
        h_nbr = torch.gather(h_v, dim=1, index=flat_idx).view(bsz, seq_len, k_eff, self.d_knn)
        e_gate = F.silu(self.edge_proj(pack.knn_edge_feat.to(dtype=h_v.dtype)))
        e_gate = torch.where(pack.knn_valid.unsqueeze(-1), e_gate, torch.zeros_like(e_gate))
        agg = (h_nbr * e_gate).sum(dim=2) * (1.0 / math.sqrt(float(SE3_KNN_K)))
        out = self.w_knn_out(agg)
        return torch.where(pack.active_3d.unsqueeze(-1), out, torch.zeros_like(out))


class SE3FlashKNNReader(nn.Module):
    """Fast BF16 Token + `K=12` Spatial-KNN Continuous `SE(3)` Reader (`0` `[B,H,L,L]` `attn_bias`!).

    - Tri-State Stratified 3D Dropout in training (`45%` `0%` coords Pure-Seq, `30%` `100%` intact 3D,
      `25%` partial `U[0.35, 0.85]` 3D).
    - `0.0 ms` immediate bypass when `0%` coords (`active_3d` all False -> returns `None, None`).
    - `torch.no_grad()` `SE(3)`-invariant local frames, masked-site `local_geom` blanking, `16`-bin
      spatial RBF contact density histogram (`46 + 16 = 62` node channels), and `K=12` spatial neighbor
      graph (`12` edge channels), plus 2 zero-initialized BF16 `SpatialKNNMessageBlock` layers.
    """

    rbf_centers: torch.Tensor
    rbf_gamma: torch.Tensor
    edge_rbf_centers: torch.Tensor
    edge_rbf_gamma: torch.Tensor

    def __init__(
        self,
        *,
        d_model: int,
        d_knn: int,
        norm_eps: float = 1e-6,
        bifurcated_mode: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_knn = int(d_knn)
        self.bifurcated_mode = bool(bifurcated_mode)

        centers16 = torch.linspace(2.0, 22.0, SE3_RBF_KERNELS, dtype=torch.float32)
        step16 = 20.0 / float(max(1, SE3_RBF_KERNELS - 1))
        gamma16 = torch.tensor(1.0 / (2.0 * step16 * step16), dtype=torch.float32)
        self.register_buffer("rbf_centers", centers16, persistent=False)
        self.register_buffer("rbf_gamma", gamma16, persistent=False)

        centers8 = torch.linspace(2.0, 20.0, SE3_KNN_RBF_KERNELS, dtype=torch.float32)
        step8 = 18.0 / float(max(1, SE3_KNN_RBF_KERNELS - 1))
        gamma8 = torch.tensor(1.0 / (2.0 * step8 * step8), dtype=torch.float32)
        self.register_buffer("edge_rbf_centers", centers8, persistent=False)
        self.register_buffer("edge_rbf_gamma", gamma8, persistent=False)

        self.se3_node_gate = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))
        self.node_fc1 = nn.Linear(SE3_FLASH_NODE_IN_DIM, self.d_model, bias=False)
        self.node_fc2 = nn.Linear(self.d_model, self.d_model, bias=False)
        self.node_norm = RMSNorm(self.d_model, eps=norm_eps)

        self.knn_mp_layers = nn.ModuleList(
            [SpatialKNNMessageBlock(self.d_model, self.d_knn, norm_eps=norm_eps) for _ in range(2)]
        )

        nn.init.normal_(self.node_fc1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.node_fc2.weight, mean=0.0, std=0.02)

    def resolve_active_3d_mask(
        self,
        *,
        valid_mask: torch.Tensor,
        coords_xyz: torch.Tensor | None,
        coords_ncaco: torch.Tensor | None,
        struct_mask: torch.Tensor | None,
        doc_ids: torch.Tensor | None = None,
        n_docs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = valid_mask.shape
        dev = valid_mask.device
        v_mask = valid_mask.to(dtype=torch.bool)
        if doc_ids is not None:
            v_mask = v_mask & (doc_ids >= 0)

        ca_src = (
            coords_ncaco[:, :, 1, :]
            if (coords_ncaco is not None and coords_ncaco.shape[2] >= 2)
            else coords_xyz
        )
        if ca_src is None:
            z = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
            return z, z

        has_gt = v_mask & torch.isfinite(ca_src).all(dim=-1)
        if struct_mask is not None:
            sm = struct_mask.to(device=dev, dtype=torch.bool)
            if sm.ndim == 1:
                if doc_ids is not None and (
                    (n_docs is not None and int(sm.shape[0]) == int(n_docs)) or int(sm.shape[0]) != bsz
                ):
                    sm = sm[doc_ids.clamp(min=0)] & (doc_ids >= 0)
                else:
                    sm = sm.unsqueeze(1).expand(bsz, seq_len)
            return has_gt, has_gt & sm

        if self.training:
            if doc_ids is not None:
                eff_n_docs = (
                    int(n_docs)
                    if n_docs is not None
                    else (int(doc_ids.max().item()) + 1 if bool((doc_ids >= 0).any().item()) else 0)
                )
                if eff_n_docs <= 0:
                    return has_gt, torch.zeros_like(has_gt)
                strata_d = (
                    torch.arange(eff_n_docs, dtype=torch.float32, device=dev)
                    + torch.rand((eff_n_docs,), device=dev)
                ) / float(max(1, eff_n_docs))
                u_d = strata_d[torch.randperm(eff_n_docs, device=dev)]
                if self.bifurcated_mode:
                    is_intact_d = (u_d >= 0.50) & (u_d < 0.70)
                    is_partial_d = u_d >= 0.70
                    keep_rate_d = 0.25 + 0.60 * torch.rand((eff_n_docs,), device=dev)
                else:
                    is_intact_d = (u_d >= 0.45) & (u_d < 0.75)
                    is_partial_d = u_d >= 0.75
                    keep_rate_d = 0.35 + 0.50 * torch.rand((eff_n_docs,), device=dev)
                d_clamped = doc_ids.clamp(min=0)
                d_valid = doc_ids >= 0
                is_intact = is_intact_d[d_clamped] & d_valid
                is_partial = is_partial_d[d_clamped] & d_valid
                keep_rate_tok = keep_rate_d[d_clamped]
                partial_mask = torch.rand((bsz, seq_len), device=dev) < keep_rate_tok
                return has_gt, has_gt & (is_intact | (is_partial & partial_mask))

            strata = (
                torch.arange(bsz, dtype=torch.float32, device=dev) + torch.rand((bsz,), device=dev)
            ) / float(max(1, bsz))
            u_b = strata[torch.randperm(bsz, device=dev)].unsqueeze(1)
            if self.bifurcated_mode:
                # Round-3 Anti-Fingerprint 3D Dropout: 50% Pure-Seq 0%, 20% Full-Chain 100%, 30% Partial U[0.25, 0.85]
                is_intact = (u_b >= 0.50) & (u_b < 0.70)
                is_partial = u_b >= 0.70
                keep_rate_b = 0.25 + 0.60 * torch.rand((bsz, 1), device=dev)
            else:
                # Legacy Round-2 3D Dropout: 45% Pure-Seq 0%, 30% Intact 100% 3D, 25% Partial U[0.35, 0.85]
                is_intact = (u_b >= 0.45) & (u_b < 0.75)
                is_partial = u_b >= 0.75
                keep_rate_b = 0.35 + 0.50 * torch.rand((bsz, 1), device=dev)
            partial_mask = torch.rand((bsz, seq_len), device=dev) < keep_rate_b
            return has_gt, has_gt & (is_intact | (is_partial & partial_mask))

        return has_gt, has_gt

    def forward(
        self,
        *,
        valid_mask: torch.Tensor,
        coords_xyz: torch.Tensor | None = None,
        coords_ncaco: torch.Tensor | None = None,
        local_geom: torch.Tensor | None = None,
        struct_mask: torch.Tensor | None = None,
        seq_is_masked: torch.Tensor | None = None,
        target_dtype: torch.dtype = torch.float32,
        doc_ids: torch.Tensor | None = None,
        doc_spans: Sequence[tuple[int, int, int]] | None = None,
    ) -> tuple[torch.Tensor | None, SpatialKNNPack | None, torch.Tensor, torch.Tensor]:
        """Return `(node_emb [B, L, d] | None, knn_pack | None, has_gt_3d, active_3d)`."""
        bsz, seq_len = valid_mask.shape
        dev = valid_mask.device
        v_mask = valid_mask.to(dtype=torch.bool)
        eff_spans: list[tuple[int, int, int]] | None = None
        eff_n_docs: int | None = None
        if doc_ids is not None:
            v_mask = v_mask & (doc_ids >= 0)
            eff_spans = list(doc_spans) if doc_spans is not None else extract_doc_spans_from_doc_ids(doc_ids)
            eff_n_docs = len(eff_spans)

        has_gt_3d, active_3d = self.resolve_active_3d_mask(
            valid_mask=v_mask,
            coords_xyz=coords_xyz,
            coords_ncaco=coords_ncaco,
            struct_mask=struct_mask,
            doc_ids=doc_ids,
            n_docs=eff_n_docs,
        )
        if not bool(active_3d.any().item()):
            return None, None, has_gt_3d, active_3d

        with torch.no_grad():
            if self.bifurcated_mode and self.training:
                # Independent per-document (or per-chain) thermal B-factor Gaussian jitter sigma ~ U[0.20, 0.50] A
                if doc_ids is not None and eff_n_docs is not None and eff_n_docs > 0:
                    sigma_d = 0.20 + 0.30 * torch.rand((eff_n_docs,), dtype=torch.float32, device=dev)
                    sigma_scale = sigma_d[doc_ids.clamp(min=0)].unsqueeze(-1)
                else:
                    sigma_scale = 0.20 + 0.30 * torch.rand((bsz, 1, 1), dtype=torch.float32, device=dev)
                res_jitter = sigma_scale * torch.randn((bsz, seq_len, 3), dtype=torch.float32, device=dev)
                if coords_ncaco is not None and coords_ncaco.shape[2] >= 2:
                    ncaco_base = coords_ncaco.float()
                    ncaco_work: torch.Tensor | None = (
                        ncaco_base + res_jitter.unsqueeze(2) + 0.08 * torch.randn_like(ncaco_base)
                    )
                    ca_in = ncaco_work[:, :, 1, :]
                else:
                    ncaco_work = coords_ncaco
                    ca_raw = (
                        coords_xyz.float()
                        if coords_xyz is not None
                        else torch.zeros((bsz, seq_len, 3), dtype=torch.float32, device=dev)
                    )
                    ca_in = ca_raw + res_jitter
            else:
                ncaco_work = coords_ncaco
                ca_in = (
                    coords_ncaco[:, :, 1, :].float()
                    if (coords_ncaco is not None and coords_ncaco.shape[2] >= 2)
                    else (
                        coords_xyz.float()
                        if coords_xyz is not None
                        else torch.zeros((bsz, seq_len, 3), dtype=torch.float32, device=dev)
                    )
                )
            ca_safe = torch.where(active_3d.unsqueeze(-1), ca_in, torch.zeros_like(ca_in))
            R, frame_ok, has_4atom = build_strict_se3_local_frames(
                ca_safe,
                active_3d,
                coords_ncaco=ncaco_work,
                doc_ids=doc_ids,
            )

            node_parts: list[torch.Tensor] = []
            for off in LOCAL_OFFSETS:
                if abs(off) >= seq_len:
                    node_parts.append(torch.zeros((bsz, seq_len, 4), dtype=torch.float32, device=dev))
                    continue
                if off > 0:
                    sh = torch.cat([ca_safe[:, off:, :], torch.zeros((bsz, off, 3), device=dev)], dim=1)
                    m_sh = torch.cat([active_3d[:, off:], torch.zeros((bsz, off), dtype=torch.bool, device=dev)], dim=1)
                    if doc_ids is not None:
                        d_sh = torch.cat(
                            [doc_ids[:, off:], torch.full((bsz, off), -2, dtype=doc_ids.dtype, device=dev)],
                            dim=1,
                        )
                        m_sh = m_sh & (doc_ids >= 0) & (doc_ids == d_sh)
                else:
                    k = -off
                    sh = torch.cat([torch.zeros((bsz, k, 3), device=dev), ca_safe[:, :-k, :]], dim=1)
                    m_sh = torch.cat([torch.zeros((bsz, k), dtype=torch.bool, device=dev), active_3d[:, :-k]], dim=1)
                    if doc_ids is not None:
                        d_sh = torch.cat(
                            [torch.full((bsz, k), -2, dtype=doc_ids.dtype, device=dev), doc_ids[:, :-k]],
                            dim=1,
                        )
                        m_sh = m_sh & (doc_ids >= 0) & (doc_ids == d_sh)
                both_act = active_3d & m_sh
                delta_w = sh - ca_safe
                dist = torch.linalg.norm(delta_w, dim=-1, keepdim=True)
                inv_d = torch.where(both_act.unsqueeze(-1), 1.0 / (1.0 + dist * 0.25), torch.zeros_like(dist))
                v_loc = torch.einsum("blij,bli->blj", R, delta_w) * 0.25
                v_loc = torch.where((frame_ok & m_sh).unsqueeze(-1), v_loc, torch.zeros_like(v_loc))
                node_parts.append(torch.cat([v_loc, inv_d], dim=-1))

            if ncaco_work is not None and ncaco_work.shape[2] >= 3 and seq_len >= 2:
                ncaco = ncaco_work.float()
                n_s = torch.where(has_4atom.unsqueeze(-1), ncaco[:, :, 0, :], torch.zeros_like(ca_safe))
                ca_s = torch.where(has_4atom.unsqueeze(-1), ncaco[:, :, 1, :], torch.zeros_like(ca_safe))
                c_s = torch.where(has_4atom.unsqueeze(-1), ncaco[:, :, 2, :], torch.zeros_like(ca_safe))
                phi_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                phi_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                psi_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                psi_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                omg_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                omg_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                vp = has_4atom[:, :-1] & has_4atom[:, 1:]
                if doc_ids is not None:
                    vp = vp & (doc_ids[:, :-1] >= 0) & (doc_ids[:, :-1] == doc_ids[:, 1:])
                sp, cp = _dihedral_sin_cos(c_s[:, :-1], n_s[:, 1:], ca_s[:, 1:], c_s[:, 1:], vp)
                phi_s[:, 1:], phi_c[:, 1:] = sp, cp
                ss, cs = _dihedral_sin_cos(n_s[:, :-1], ca_s[:, :-1], c_s[:, :-1], n_s[:, 1:], vp)
                psi_s[:, :-1], psi_c[:, :-1] = ss, cs
                so, co = _dihedral_sin_cos(ca_s[:, :-1], c_s[:, :-1], n_s[:, 1:], ca_s[:, 1:], vp)
                omg_s[:, 1:], omg_c[:, 1:] = so, co
                node_parts.append(torch.stack([phi_s, phi_c, psi_s, psi_c, omg_s, omg_c], dim=-1))
            else:
                t1_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                t1_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                t2_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                t2_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                ba_s = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                ba_c = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                if seq_len >= 4:
                    v4 = active_3d[:, :-3] & active_3d[:, 1:-2] & active_3d[:, 2:-1] & active_3d[:, 3:]
                    if doc_ids is not None:
                        v4 = (
                            v4
                            & (doc_ids[:, :-3] >= 0)
                            & (doc_ids[:, :-3] == doc_ids[:, 1:-2])
                            & (doc_ids[:, :-3] == doc_ids[:, 2:-1])
                            & (doc_ids[:, :-3] == doc_ids[:, 3:])
                        )
                    st, ct = _dihedral_sin_cos(
                        ca_safe[:, :-3], ca_safe[:, 1:-2], ca_safe[:, 2:-1], ca_safe[:, 3:], v4
                    )
                    t1_s[:, 1:-2], t1_c[:, 1:-2] = st, ct
                    t2_s[:, 2:-1], t2_c[:, 2:-1] = st, ct
                if seq_len >= 3:
                    v3 = active_3d[:, :-2] & active_3d[:, 1:-1] & active_3d[:, 2:]
                    if doc_ids is not None:
                        v3 = (
                            v3
                            & (doc_ids[:, :-2] >= 0)
                            & (doc_ids[:, :-2] == doc_ids[:, 1:-1])
                            & (doc_ids[:, :-2] == doc_ids[:, 2:])
                        )
                    up = ca_safe[:, :-2] - ca_safe[:, 1:-1]
                    un = ca_safe[:, 2:] - ca_safe[:, 1:-1]
                    up = up / torch.linalg.norm(up, dim=-1, keepdim=True).clamp(min=1e-6)
                    un = un / torch.linalg.norm(un, dim=-1, keepdim=True).clamp(min=1e-6)
                    ca_ang = (up * un).sum(dim=-1).clamp(-1.0, 1.0)
                    sa_ang = torch.sqrt((1.0 - ca_ang * ca_ang).clamp(min=0.0))
                    ba_s[:, 1:-1] = torch.where(v3, sa_ang, torch.zeros_like(sa_ang))
                    ba_c[:, 1:-1] = torch.where(v3, ca_ang, torch.zeros_like(ca_ang))
                node_parts.append(torch.stack([t1_s, t1_c, t2_s, t2_c, ba_s, ba_c], dim=-1))

            loc_buf = torch.zeros((bsz, seq_len, 6), dtype=torch.float32, device=dev)
            if local_geom is not None and local_geom.shape[-1] > 0:
                c_take = min(6, int(local_geom.shape[-1]))
                lg = local_geom[..., :c_take].float()
                lg_in = (lg + 0.05 * torch.randn_like(lg)) if (self.bifurcated_mode and self.training) else lg
                lg_allow = active_3d
                if seq_is_masked is not None:
                    lg_allow = lg_allow & (~seq_is_masked.to(device=dev, dtype=torch.bool))
                lg_clean = torch.where(lg_allow.unsqueeze(-1) & torch.isfinite(lg), lg_in, torch.zeros_like(lg))
                loc_buf[:, :, :c_take] = lg_clean
            node_parts.append(loc_buf)
            node_parts.append(
                torch.stack([frame_ok.to(torch.float32), has_4atom.to(torch.float32)], dim=-1)
            )

            # Top K=12 spatial 3D neighbors strictly among active_3d with |i - j| >= 4 (no O(L^2) autograd!)
            if eff_spans is not None:
                k_pack = min(SE3_KNN_K, max(1, seq_len))
                knn_idx = torch.zeros((bsz, seq_len, k_pack), dtype=torch.long, device=dev)
                knn_valid = torch.zeros((bsz, seq_len, k_pack), dtype=torch.bool, device=dev)
                knn_edge_feat = torch.zeros(
                    (bsz, seq_len, k_pack, SE3_KNN_EDGE_IN_DIM), dtype=torch.float32, device=dev
                )
                spatial_rbf_hist = torch.zeros((bsz, seq_len, SE3_RBF_KERNELS), dtype=torch.float32, device=dev)

                for b_r, s0, s1 in eff_spans:
                    ln_d = int(s1 - s0)
                    if ln_d <= 0:
                        continue
                    knn_idx[b_r, s0:s1, :] = int(s0)
                    act_d = active_3d[b_r : b_r + 1, s0:s1]
                    if not bool(act_d.any().item()):
                        continue
                    v_d = v_mask[b_r : b_r + 1, s0:s1]
                    ca_d = ca_safe[b_r : b_r + 1, s0:s1]
                    r_d = R[b_r : b_r + 1, s0:s1]
                    f_ok_d = frame_ok[b_r : b_r + 1, s0:s1]

                    dist_d = torch.cdist(ca_d, ca_d, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
                    pos_d = torch.arange(ln_d, device=dev)
                    sep_ge4_d = (pos_d.view(1, -1) - pos_d.view(-1, 1)).abs() >= 4
                    elig_d = act_d.unsqueeze(2) & act_d.unsqueeze(1) & sep_ge4_d.unsqueeze(0)
                    dist_masked_d = torch.where(elig_d, dist_d, torch.full_like(dist_d, 1.0e6))

                    k_d = min(k_pack, max(1, ln_d))
                    knn_dists_d, knn_idx_d = torch.topk(dist_masked_d, k=k_d, dim=-1, largest=False)
                    knn_valid_d = (act_d & v_d).unsqueeze(-1) & (knn_dists_d < 1.0e5)

                    rbf16_d = torch.exp(
                        -self.rbf_gamma * ((knn_dists_d.unsqueeze(-1) - self.rbf_centers.view(1, 1, 1, -1)) ** 2)
                    )
                    rbf16_d = torch.where(knn_valid_d.unsqueeze(-1), rbf16_d, torch.zeros_like(rbf16_d))
                    spatial_rbf_hist[b_r, s0:s1] = (rbf16_d.sum(dim=2) * (1.0 / math.sqrt(float(SE3_KNN_K))))[0]

                    rbf8_d = torch.exp(
                        -self.edge_rbf_gamma
                        * ((knn_dists_d.unsqueeze(-1) - self.edge_rbf_centers.view(1, 1, 1, -1)) ** 2)
                    )
                    flat_c_d = knn_idx_d.reshape(1, ln_d * k_d, 1).expand(-1, -1, 3)
                    ca_nbr_d = torch.gather(ca_d, dim=1, index=flat_c_d).view(1, ln_d, k_d, 3)
                    vec_d = ca_nbr_d - ca_d.unsqueeze(2)
                    unit_world_d = vec_d / (knn_dists_d.unsqueeze(-1) + 1.0e-5)
                    unit_local_d = torch.einsum("blwc,blkw->blkc", r_d, unit_world_d)
                    dir_ok_d = (f_ok_d.unsqueeze(-1) & knn_valid_d).unsqueeze(-1)
                    unit_local_d = torch.where(dir_ok_d, unit_local_d, torch.zeros_like(unit_local_d))
                    sep_signed_d = (
                        (knn_idx_d - pos_d.view(1, ln_d, 1)).to(torch.float32).clamp(-64.0, 64.0) / 64.0
                    ).unsqueeze(-1)
                    edge_d = torch.cat([rbf8_d, unit_local_d, sep_signed_d], dim=-1)
                    edge_d = torch.where(knn_valid_d.unsqueeze(-1), edge_d, torch.zeros_like(edge_d))

                    knn_idx[b_r, s0:s1, :k_d] = knn_idx_d[0] + int(s0)
                    knn_valid[b_r, s0:s1, :k_d] = knn_valid_d[0]
                    knn_edge_feat[b_r, s0:s1, :k_d, :] = edge_d[0]

                node_parts.append(spatial_rbf_hist)
                node_in = torch.cat(node_parts, dim=-1)  # [B, L, 62]
            else:
                dist_ij = torch.cdist(ca_safe, ca_safe, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
                pos_idx = torch.arange(seq_len, device=dev)
                sep_ge4 = (pos_idx.view(1, -1) - pos_idx.view(-1, 1)).abs() >= 4
                elig_ij = active_3d.unsqueeze(2) & active_3d.unsqueeze(1) & sep_ge4.unsqueeze(0)
                dist_masked = torch.where(elig_ij, dist_ij, torch.full_like(dist_ij, 1.0e6))

                k_eff = min(SE3_KNN_K, max(1, seq_len))
                knn_dists, knn_idx = torch.topk(dist_masked, k=k_eff, dim=-1, largest=False)
                knn_valid = (active_3d & v_mask).unsqueeze(-1) & (knn_dists < 1.0e5)

                rbf16 = torch.exp(
                    -self.rbf_gamma * ((knn_dists.unsqueeze(-1) - self.rbf_centers.view(1, 1, 1, -1)) ** 2)
                )
                rbf16 = torch.where(knn_valid.unsqueeze(-1), rbf16, torch.zeros_like(rbf16))
                spatial_rbf_hist = rbf16.sum(dim=2) * (1.0 / math.sqrt(float(SE3_KNN_K)))
                node_parts.append(spatial_rbf_hist)

                node_in = torch.cat(node_parts, dim=-1)  # [B, L, 62]

                # Precompute K=12 spatial edge features [B, L, K, 12]: 8 RBFs + 3 local unit dir + 1 signed seq sep
                rbf8 = torch.exp(
                    -self.edge_rbf_gamma
                    * ((knn_dists.unsqueeze(-1) - self.edge_rbf_centers.view(1, 1, 1, -1)) ** 2)
                )
                flat_c_idx = knn_idx.reshape(bsz, seq_len * k_eff, 1).expand(-1, -1, 3)
                ca_nbr = torch.gather(ca_safe, dim=1, index=flat_c_idx).view(bsz, seq_len, k_eff, 3)
                vec_ij = ca_nbr - ca_safe.unsqueeze(2)  # x_j - x_i
                unit_world = vec_ij / (knn_dists.unsqueeze(-1) + 1.0e-5)
                unit_local = torch.einsum("blwc,blkw->blkc", R, unit_world)
                dir_ok = (frame_ok.unsqueeze(-1) & knn_valid).unsqueeze(-1)
                unit_local = torch.where(dir_ok, unit_local, torch.zeros_like(unit_local))
                sep_signed = (
                    (knn_idx - pos_idx.view(1, seq_len, 1)).to(torch.float32).clamp(-64.0, 64.0) / 64.0
                ).unsqueeze(-1)
                knn_edge_feat = torch.cat([rbf8, unit_local, sep_signed], dim=-1)
                knn_edge_feat = torch.where(knn_valid.unsqueeze(-1), knn_edge_feat, torch.zeros_like(knn_edge_feat))

        h_geom = self.node_norm(self.node_fc2(F.silu(self.node_fc1(node_in.to(dtype=target_dtype)))))
        gated_geom = (h_geom.float() * self.se3_node_gate.float()).to(dtype=target_dtype)
        act_valid = active_3d & v_mask
        node_out = torch.where(act_valid.unsqueeze(-1), gated_geom, torch.zeros_like(gated_geom))
        pack = SpatialKNNPack(
            knn_idx=knn_idx,
            knn_edge_feat=knn_edge_feat,
            knn_valid=knn_valid,
            active_3d=act_valid,
        )
        return node_out, pack, has_gt_3d, active_3d

    def apply_knn_layer(self, slot_idx: int, x: torch.Tensor, pack: SpatialKNNPack) -> torch.Tensor:
        return self.knn_mp_layers[int(slot_idx)](x, pack)


@torch.no_grad()
def build_canonical_se3_flow_targets(
    coords_xyz: torch.Tensor,
    valid_gt_mask: torch.Tensor,
) -> torch.Tensor:
    """Build rigid-motion SE(3)-canonical zero-COM RMS-standardized target `Y_1` in `R^{B x L x 12}`.

    Uses deterministic Chain-Moment Gram-Schmidt `R_chain in SO(3)` (linear N->C dipole `e_1` and
    arch moment `e_2`), which has ZERO eigenvector sign ambiguity and is 100% invariant to any global
    rotation `Q in SO(3)` and translation `c in R^3`, while allowing direct 3D coordinate reconstruction!
    """
    ca = coords_xyz.float()
    bsz, seq_len, _ = ca.shape
    dev = ca.device
    mask = valid_gt_mask.to(dtype=torch.bool) & torch.isfinite(ca).all(dim=-1)
    mask_f = mask.to(dtype=torch.float32)
    counts = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]

    ca_safe = torch.where(mask.unsqueeze(-1), ca, torch.zeros_like(ca))
    com = ca_safe.sum(dim=1, keepdim=True) / counts.unsqueeze(-1)
    centered = torch.where(mask.unsqueeze(-1), ca_safe - com, torch.zeros_like(ca_safe))

    # RMS radius per chain (in Angstroms)
    rms = torch.sqrt(((centered * centered).sum(dim=-1).sum(dim=1, keepdim=True) / (3.0 * counts)).clamp(min=1e-4))
    log_rad = torch.log(rms / 5.0).clamp(-3.0, 3.0).unsqueeze(-1).expand(bsz, seq_len, 1)

    # Chain-intrinsic dipole & arch moments for unambiguous SO(3) canonical orientation
    idx = torch.arange(seq_len, dtype=torch.float32, device=dev).view(1, seq_len, 1)
    denom_l = float(max(1, seq_len))
    w1 = ((2.0 * idx - float(seq_len - 1)) / denom_l) * mask_f.unsqueeze(-1)
    w2 = torch.cos(2.0 * math.pi * idx / denom_l) * mask_f.unsqueeze(-1)

    u1 = (centered * w1).sum(dim=1) / counts  # [B, 3]
    u2 = (centered * w2).sum(dim=1) / counts  # [B, 3]
    e1 = u1 / torch.linalg.norm(u1, dim=-1, keepdim=True).clamp(min=1e-6)
    orth = u2 - (u2 * e1).sum(dim=-1, keepdim=True) * e1
    orth_n = torch.linalg.norm(orth, dim=-1, keepdim=True)
    # Deterministic fallback axis if chain happens to be perfectly collinear
    fallback = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev).view(1, 3).expand(bsz, 3)
    orth = torch.where(orth_n > 1e-4, orth, fallback - (fallback * e1).sum(dim=-1, keepdim=True) * e1)
    e2 = orth / torch.linalg.norm(orth, dim=-1, keepdim=True).clamp(min=1e-6)
    e3 = torch.cross(e1, e2, dim=-1)
    R_chain = torch.stack([e1, e2, e3], dim=-1)  # [B, 3, 3]

    # Canonical standardized 3D coordinates: zero-COM, unit-RMS, SE(3)-invariant!
    x_canon = torch.einsum("bij,bli->blj", R_chain, centered) / rms.unsqueeze(-1)

    # 8 SE(3)-invariant local internal channels: 4 inverse distances (-2,-1,+1,+2) + 4 torsion/angle sin/cos
    internal_ch: list[torch.Tensor] = []
    for off in (-2, -1, 1, 2):
        if abs(off) >= seq_len:
            internal_ch.append(torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev))
            continue
        if off > 0:
            sh = torch.cat([ca_safe[:, off:, :], torch.zeros((bsz, off, 3), device=dev)], dim=1)
            m_sh = torch.cat([mask[:, off:], torch.zeros((bsz, off), dtype=torch.bool, device=dev)], dim=1)
        else:
            k = -off
            sh = torch.cat([torch.zeros((bsz, k, 3), device=dev), ca_safe[:, :-k, :]], dim=1)
            m_sh = torch.cat([torch.zeros((bsz, k), dtype=torch.bool, device=dev), mask[:, :-k]], dim=1)
        d_loc = torch.linalg.norm(sh - ca_safe, dim=-1)
        inv_loc = torch.where(mask & m_sh, (1.0 / (1.0 + d_loc / 6.0)) * 2.0 - 1.0, torch.zeros_like(d_loc))
        internal_ch.append(inv_loc)

    ts = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
    tc = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
    bs_a = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
    bc_a = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
    if seq_len >= 4:
        v4 = mask[:, :-3] & mask[:, 1:-2] & mask[:, 2:-1] & mask[:, 3:]
        st, ct = _dihedral_sin_cos(ca_safe[:, :-3], ca_safe[:, 1:-2], ca_safe[:, 2:-1], ca_safe[:, 3:], v4)
        ts[:, 1:-2], tc[:, 1:-2] = st, ct
    if seq_len >= 3:
        v3 = mask[:, :-2] & mask[:, 1:-1] & mask[:, 2:]
        up = ca_safe[:, :-2] - ca_safe[:, 1:-1]
        un = ca_safe[:, 2:] - ca_safe[:, 1:-1]
        up = up / torch.linalg.norm(up, dim=-1, keepdim=True).clamp(min=1e-6)
        un = un / torch.linalg.norm(un, dim=-1, keepdim=True).clamp(min=1e-6)
        ca_ang = (up * un).sum(dim=-1).clamp(-1.0, 1.0)
        sa_ang = torch.sqrt((1.0 - ca_ang * ca_ang).clamp(min=0.0))
        bs_a[:, 1:-1] = torch.where(v3, sa_ang, torch.zeros_like(sa_ang))
        bc_a[:, 1:-1] = torch.where(v3, ca_ang, torch.zeros_like(ca_ang))
    internal_ch.extend([ts, tc, bs_a, bc_a])

    y1 = torch.cat([x_canon, log_rad, torch.stack(internal_ch, dim=-1)], dim=-1)
    return torch.where(mask.unsqueeze(-1), y1, torch.zeros_like(y1))


class _AdaLNZeroMLPBlock(nn.Module):
    """Single DiT-style AdaLN-Zero residual MLP block."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        self.ada_mod = nn.Linear(self.hidden_dim, 3 * self.hidden_dim, bias=True)
        self.fc1 = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)

        nn.init.zeros_(self.ada_mod.weight)
        nn.init.zeros_(self.ada_mod.bias)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada_mod(F.silu(cond)).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(F.silu(self.fc1(h)))
        return x + gate * h


class SE3RectifiedFlowHead(nn.Module):
    """2-layer AdaLN-Zero Rectified Flow velocity head trained exclusively on dropped-3D residues."""

    freq_bands: torch.Tensor

    def __init__(self, d_model: int, hidden_dim: int, *, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        half = FLOW_TIME_DIM // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(half, dtype=torch.float32) / float(max(1, half - 1))
        )
        self.register_buffer("freq_bands", freqs, persistent=False)

        self.h_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.cond_h = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.cond_t = nn.Linear(FLOW_TIME_DIM, self.hidden_dim, bias=True)
        self.y_in = nn.Linear(FLOW_TARGET_DIM, self.hidden_dim, bias=True)
        self.blocks = nn.ModuleList([_AdaLNZeroMLPBlock(self.hidden_dim) for _ in range(2)])
        self.final_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        self.final_ada = nn.Linear(self.hidden_dim, 2 * self.hidden_dim, bias=True)
        self.y_out = nn.Linear(self.hidden_dim, FLOW_TARGET_DIM, bias=True)

        nn.init.normal_(self.cond_h.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.cond_t.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cond_t.bias)
        nn.init.normal_(self.y_in.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.y_in.bias)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        nn.init.zeros_(self.y_out.weight)
        nn.init.zeros_(self.y_out.bias)

    def _embed_time(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.float().unsqueeze(-1) * self.freq_bands.view(*([1] * t.ndim), -1) * (2.0 * math.pi)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(self, h_trunk: torch.Tensor, y_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        amp_dev = "cuda" if h_trunk.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            h_f = self.h_norm(h_trunk).float()
            t_emb = self._embed_time(t)
            if t_emb.ndim == 2:
                t_emb = t_emb.unsqueeze(1).expand(-1, h_f.shape[1], -1)
            cond = self.cond_h(h_f) + self.cond_t(t_emb)
            x = self.y_in(y_t.float())
            for blk in self.blocks:
                x = blk(x, cond)
            shift, scale = self.final_ada(F.silu(cond)).chunk(2, dim=-1)
            x = self.final_norm(x) * (1.0 + scale) + shift
            return self.y_out(x)

    def compute_loss(
        self,
        h_trunk: torch.Tensor,
        coords_xyz: torch.Tensor,
        *,
        has_gt_3d: torch.Tensor,
        active_3d_input: torch.Tensor,
        contact_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Compute rectified flow velocity MSE strictly on dropped-3D positions (`has_gt & ~active`)."""
        del contact_logits
        flow_mask = has_gt_3d & (~active_3d_input)
        if not bool(flow_mask.any().item()):
            zero = h_trunk.float().sum() * 0.0
            return zero, 0.0

        y1 = build_canonical_se3_flow_targets(coords_xyz, has_gt_3d)
        bsz, seq_len, _ = y1.shape
        dev = y1.device
        eps = torch.randn((bsz, seq_len, FLOW_TARGET_DIM), dtype=torch.float32, device=dev)
        t = torch.rand((bsz, 1), dtype=torch.float32, device=dev).expand(bsz, seq_len)
        t_u = t.unsqueeze(-1)
        y_t = (1.0 - t_u) * eps + t_u * y1
        v_target = y1 - eps
        v_pred = self.forward(h_trunk, y_t, t)
        sq = ((v_pred - v_target) ** 2).mean(dim=-1)
        n_pos = flow_mask.sum().to(dtype=torch.float32).clamp(min=1.0)
        loss = torch.where(flow_mask, sq, torch.zeros_like(sq)).sum() / n_pos
        return loss, float(loss.detach().item())

    @torch.no_grad()
    def sample_euler_3d(
        self,
        h_trunk: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        contact_logits: torch.Tensor | None = None,
        sequence_indices: Sequence[int] | None = None,
        n_steps: int = 16,
        seed: int = 20261207,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate 16-step Euler ODE from `t=0` to `t=1` and decode 3D `C_alpha` coordinates in Angstroms.

        Seeds initial Gaussian noise deterministically per canonical `sequence_index` so `world_size=1`
        and `world_size>=2` DDP evaluations match to machine precision!
        """
        del contact_logits
        bsz, seq_len, _ = h_trunk.shape
        dev = h_trunk.device
        if sequence_indices is not None and len(sequence_indices) == bsz:
            rows = []
            for s_idx in sequence_indices:
                g = torch.Generator(device="cpu").manual_seed(int(seed) + 10007 * int(s_idx))
                rows.append(torch.randn((seq_len, FLOW_TARGET_DIM), generator=g, dtype=torch.float32))
            y = torch.stack(rows, dim=0).to(device=dev)
        else:
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            y = torch.randn((bsz, seq_len, FLOW_TARGET_DIM), generator=g, dtype=torch.float32).to(device=dev)

        dt = 1.0 / float(max(1, int(n_steps)))
        for step_i in range(int(n_steps)):
            t_val = (float(step_i) + 0.5) * dt
            t_mat = torch.full((bsz, seq_len), t_val, dtype=torch.float32, device=dev)
            v = self.forward(h_trunk, y, t_mat)
            y = y + dt * v

        v_mask = valid_mask.to(dtype=torch.bool)
        v_f = v_mask.to(dtype=torch.float32)
        cnt = v_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_log_r = ((y[:, :, 3] * v_f).sum(dim=1, keepdim=True) / cnt).clamp(-2.5, 2.5)
        rad = (5.0 * torch.exp(mean_log_r)).unsqueeze(-1)  # [B, 1, 1]
        xyz_pred = y[:, :, 0:3] * rad
        xyz_pred = torch.where(v_mask.unsqueeze(-1), xyz_pred, torch.zeros_like(xyz_pred))
        return xyz_pred, y


class _AdaLNZeroFlowFormerBlock(nn.Module):
    """Cross-residue DiT-style `RoPE + Per-Head QK-RMSNorm + AdaLN-Zero + SwiGLU` flow block."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_heads: int = FLOW_FORMER_HEADS,
        d_ff: int | None = None,
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_dim // self.n_heads
        self.d_ff = int(d_ff if d_ff is not None else 2 * self.hidden_dim)
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        self.ada_mod = nn.Linear(self.hidden_dim, 6 * self.hidden_dim, bias=True)

        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.o_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)

        self.w_gate = nn.Linear(self.hidden_dim, self.d_ff, bias=False)
        self.w_up = nn.Linear(self.hidden_dim, self.d_ff, bias=False)
        self.w_down = nn.Linear(self.d_ff, self.hidden_dim, bias=False)

        nn.init.zeros_(self.ada_mod.weight)
        nn.init.zeros_(self.ada_mod.bias)
        fan_std = 1.0 / math.sqrt(float(self.hidden_dim))
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.w_gate, self.w_up):
            nn.init.normal_(proj.weight, mean=0.0, std=fan_std)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(float(self.hidden_dim)))
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_ff)))

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_mod(F.silu(cond)).chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        q = self.q_proj(h1).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h1).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h1).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn_out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim))
        x = x + gate_msa * attn_out

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        ffn_act = F.silu(self.w_gate(h2)) * self.w_up(h2)
        if self.training and self.dropout > 0.0:
            ffn_act = F.dropout(ffn_act, p=self.dropout, training=True)
        ffn_out = self.w_down(ffn_act)
        return x + gate_mlp * ffn_out


class SE3FlowFormerHead(nn.Module):
    """2-Layer Cross-Residue Geometric Flow Denoiser (`Cand-R1` & `Cand-R2`).

    Integrates cross-residue `RoPE + QK-RMSNorm + AdaLN-Zero + SwiGLU` attention guided by detached
    soft-capped contact logits `2 * tanh(c_logits / 2)`, supervised strictly on `0%`-coord Pure-Sequence
    chains with velocity MSE + algebraic 1-step endpoint pairwise distance SmoothL1 consistency.
    """

    freq_bands: torch.Tensor
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        *,
        n_heads: int = FLOW_FORMER_HEADS,
        max_seq_len: int = 1024,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_dim // self.n_heads
        self.max_seq_len = int(max_seq_len)
        self.rope_base = float(rope_base)

        half = FLOW_TIME_DIM // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(half, dtype=torch.float32) / float(max(1, half - 1))
        )
        self.register_buffer("freq_bands", freqs, persistent=False)
        cos, sin = precompute_rope_cos_sin(self.max_seq_len, self.head_dim, base=self.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.h_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.cond_h = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.cond_t = nn.Linear(FLOW_TIME_DIM, self.hidden_dim, bias=True)
        self.y_in = nn.Linear(FLOW_TARGET_DIM, self.hidden_dim, bias=True)
        self.blocks = nn.ModuleList(
            [
                _AdaLNZeroFlowFormerBlock(
                    self.hidden_dim,
                    n_heads=self.n_heads,
                    d_ff=2 * self.hidden_dim,
                    norm_eps=norm_eps,
                )
                for _ in range(2)
            ]
        )
        self.final_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        self.final_ada = nn.Linear(self.hidden_dim, 2 * self.hidden_dim, bias=True)
        self.y_out = nn.Linear(self.hidden_dim, FLOW_TARGET_DIM, bias=True)

        nn.init.normal_(self.cond_h.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.cond_t.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cond_t.bias)
        nn.init.normal_(self.y_in.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.y_in.bias)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        nn.init.normal_(self.y_out.weight, mean=0.0, std=0.01 / math.sqrt(float(self.hidden_dim)))
        nn.init.zeros_(self.y_out.bias)

    def _ensure_rope_length(self, needed_len: int, device: torch.device) -> None:
        if needed_len > int(self.rope_cos.shape[2]) or self.rope_cos.device != device:
            new_len = max(needed_len, self.max_seq_len)
            cos, sin = precompute_rope_cos_sin(new_len, self.head_dim, base=self.rope_base, device=device)
            self.rope_cos = cos
            self.rope_sin = sin

    def _embed_time(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.float().unsqueeze(-1) * self.freq_bands.view(*([1] * t.ndim), -1) * (2.0 * math.pi)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def _build_flow_attn_bias(
        self,
        contact_logits: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        *,
        seq_len: int,
        bsz: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        all_valid = valid_mask is None or bool(valid_mask.all().item())
        if contact_logits is None and all_valid:
            return None
        c_bias: torch.Tensor | None = None
        if contact_logits is not None:
            c_bias = (2.0 * torch.tanh(contact_logits.detach().float() / 2.0)).unsqueeze(1)  # [B, 1, L, L]
        if all_valid:
            return c_bias
        assert valid_mask is not None
        v_b = valid_mask.to(device=device, dtype=torch.bool)
        safe_v = torch.where(v_b.any(dim=1, keepdim=True), v_b, torch.ones_like(v_b))
        pad_bias = torch.zeros((bsz, 1, 1, seq_len), dtype=torch.float32, device=device)
        pad_bias.masked_fill_(~safe_v[:, None, None, :], -1.0e4)
        if c_bias is None:
            return pad_bias
        pair_ok = (v_b.unsqueeze(2) & v_b.unsqueeze(1)).unsqueeze(1)
        c_masked = torch.where(pair_ok, c_bias, torch.zeros_like(c_bias))
        return c_masked + pad_bias

    def forward(
        self,
        h_trunk: torch.Tensor,
        y_t: torch.Tensor,
        t: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        contact_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_trunk.shape
        dev = h_trunk.device
        self._ensure_rope_length(seq_len, dev)
        amp_dev = "cuda" if h_trunk.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            h_f = self.h_norm(h_trunk).float()
            t_emb = self._embed_time(t)
            if t_emb.ndim == 2:
                t_emb = t_emb.unsqueeze(1).expand(-1, seq_len, -1)
            cond = self.cond_h(h_f) + self.cond_t(t_emb)
            x = self.y_in(y_t.float())
            attn_bias = self._build_flow_attn_bias(
                contact_logits,
                valid_mask,
                seq_len=seq_len,
                bsz=bsz,
                device=dev,
            )
            for blk in self.blocks:
                x = blk(x, cond, self.rope_cos, self.rope_sin, attn_bias=attn_bias)
            shift, scale = self.final_ada(F.silu(cond)).chunk(2, dim=-1)
            x = self.final_norm(x) * (1.0 + scale) + shift
            return self.y_out(x)

    def compute_loss(
        self,
        h_trunk: torch.Tensor,
        coords_xyz: torch.Tensor,
        *,
        has_gt_3d: torch.Tensor,
        active_3d_input: torch.Tensor,
        contact_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Supervise strictly on `0%`-coord Pure-Sequence chains (`has_gt & ~any_active_3d`) with pairwise SmoothL1."""
        pure_seq_chains = has_gt_3d.any(dim=1) & (~active_3d_input.any(dim=1))
        if not bool(pure_seq_chains.any().item()):
            zero = h_trunk.float().sum() * 0.0
            return zero, 0.0

        sel = torch.nonzero(pure_seq_chains, as_tuple=False).squeeze(-1)
        h_sub = h_trunk[sel]
        coords_sub = coords_xyz[sel]
        gt_sub = has_gt_3d[sel]
        c_sub = contact_logits[sel] if contact_logits is not None else None

        amp_dev = "cuda" if h_trunk.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            y1 = build_canonical_se3_flow_targets(coords_sub, gt_sub)
            b_sub, seq_len, _ = y1.shape
            dev = y1.device
            eps = torch.randn((b_sub, seq_len, FLOW_TARGET_DIM), dtype=torch.float32, device=dev)
            t = torch.rand((b_sub, 1), dtype=torch.float32, device=dev).expand(b_sub, seq_len)
            t_u = t.unsqueeze(-1)
            y_t = (1.0 - t_u) * eps + t_u * y1
            v_target = y1 - eps
            v_pred = self.forward(h_sub, y_t, t, valid_mask=gt_sub, contact_logits=c_sub)

            sq = ((v_pred - v_target) ** 2).mean(dim=-1)
            n_pos = gt_sub.sum().to(dtype=torch.float32).clamp(min=1.0)
            vel_loss = torch.where(gt_sub, sq, torch.zeros_like(sq)).sum() / n_pos

            # Algebraic 1-step clean endpoint reconstruction + SE(3)-invariant pairwise distance consistency
            y1_hat = y_t + (1.0 - t_u) * v_pred
            gt_f = gt_sub.to(dtype=torch.float32)
            cnt = gt_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_log_r = ((y1_hat[:, :, 3] * gt_f).sum(dim=1, keepdim=True) / cnt).clamp(-2.5, 2.5)
            rad = (5.0 * torch.exp(mean_log_r)).unsqueeze(-1)  # [B_sub, 1, 1]
            xyz_hat_1 = torch.where(gt_sub.unsqueeze(-1), y1_hat[:, :, 0:3] * rad, torch.zeros_like(y1_hat[:, :, 0:3]))
            xyz_true = torch.where(gt_sub.unsqueeze(-1), coords_sub.float(), torch.zeros_like(xyz_hat_1))

            diff_hat = xyz_hat_1.unsqueeze(2) - xyz_hat_1.unsqueeze(1)
            cdist_hat = torch.sqrt((diff_hat * diff_hat).sum(dim=-1) + 1.0e-8)
            with torch.no_grad():
                diff_true = xyz_true.unsqueeze(2) - xyz_true.unsqueeze(1)
                cdist_true = torch.sqrt((diff_true * diff_true).sum(dim=-1) + 1.0e-8)

            idx = torch.arange(seq_len, device=dev)
            sep_ge6 = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() >= 6
            pair_ok = gt_sub.unsqueeze(2) & gt_sub.unsqueeze(1) & sep_ge6.unsqueeze(0)
            if bool(pair_ok.any().item()):
                dist_l1 = F.smooth_l1_loss(
                    cdist_hat[pair_ok] / 10.0,
                    cdist_true[pair_ok] / 10.0,
                    reduction="mean",
                )
            else:
                dist_l1 = vel_loss * 0.0

            loss = vel_loss + 0.25 * dist_l1
            return loss, float(loss.detach().item())

    @torch.no_grad()
    def sample_euler_3d(
        self,
        h_trunk: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        contact_logits: torch.Tensor | None = None,
        sequence_indices: Sequence[int] | None = None,
        n_steps: int = 16,
        seed: int = 20261207,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate 16-step Euler ODE from `t=0` to `t=1` guided by predicted contact logits."""
        bsz, seq_len, _ = h_trunk.shape
        dev = h_trunk.device
        if sequence_indices is not None and len(sequence_indices) == bsz:
            rows = []
            for s_idx in sequence_indices:
                g = torch.Generator(device="cpu").manual_seed(int(seed) + 10007 * int(s_idx))
                rows.append(torch.randn((seq_len, FLOW_TARGET_DIM), generator=g, dtype=torch.float32))
            y = torch.stack(rows, dim=0).to(device=dev)
        else:
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            y = torch.randn((bsz, seq_len, FLOW_TARGET_DIM), generator=g, dtype=torch.float32).to(device=dev)

        v_mask = valid_mask.to(dtype=torch.bool)
        dt = 1.0 / float(max(1, int(n_steps)))
        for step_i in range(int(n_steps)):
            t_val = (float(step_i) + 0.5) * dt
            t_mat = torch.full((bsz, seq_len), t_val, dtype=torch.float32, device=dev)
            v = self.forward(h_trunk, y, t_mat, valid_mask=v_mask, contact_logits=contact_logits)
            y = y + dt * v

        v_f = v_mask.to(dtype=torch.float32)
        cnt = v_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_log_r = ((y[:, :, 3] * v_f).sum(dim=1, keepdim=True) / cnt).clamp(-2.5, 2.5)
        rad = (5.0 * torch.exp(mean_log_r)).unsqueeze(-1)
        xyz_pred = y[:, :, 0:3] * rad
        xyz_pred = torch.where(v_mask.unsqueeze(-1), xyz_pred, torch.zeros_like(xyz_pred))
        return xyz_pred, y


class SE3FlashFlowHead(nn.Module):
    """2-Layer Native BF16 FlashAttention-2 (`attn_mask=None`) Geometric Flow Denoiser (`Cand-F1..F4`).

    Eliminates all `[B, H, L, L]` `attn_bias` and FP32 block overrides so PyTorch executes 100% Native
    BF16 FlashAttention-2 across both denoiser blocks! Conditioned per residue on
    `cond_h(h_norm(h_final)) + cond_t(t_emb) + cond_pair(cat([q_contact, k_contact]))` with full `1.0x`
    undamped trunk gradients on `0%`-coord Pure-Sequence chains.
    """

    freq_bands: torch.Tensor
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        *,
        n_heads: int = FLOW_FORMER_HEADS,
        max_seq_len: int = 1024,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
        n_blocks: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_dim // self.n_heads
        self.max_seq_len = int(max_seq_len)
        self.rope_base = float(rope_base)
        self.n_blocks = max(1, int(n_blocks))
        self.dropout = float(dropout)

        half = FLOW_TIME_DIM // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(half, dtype=torch.float32) / float(max(1, half - 1))
        )
        self.register_buffer("freq_bands", freqs, persistent=False)
        cos, sin = precompute_rope_cos_sin(self.max_seq_len, self.head_dim, base=self.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.h_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.cond_h = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.cond_pair = nn.Linear(2 * AUX_CONTACT_PROJ_DIM, self.hidden_dim, bias=False)
        self.cond_t = nn.Linear(FLOW_TIME_DIM, self.hidden_dim, bias=True)
        self.y_in = nn.Linear(FLOW_TARGET_DIM, self.hidden_dim, bias=True)
        self.blocks = nn.ModuleList(
            [
                _AdaLNZeroFlowFormerBlock(
                    self.hidden_dim,
                    n_heads=self.n_heads,
                    d_ff=2 * self.hidden_dim,
                    norm_eps=norm_eps,
                    dropout=self.dropout,
                )
                for _ in range(self.n_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        self.final_ada = nn.Linear(self.hidden_dim, 2 * self.hidden_dim, bias=True)
        self.y_out = nn.Linear(self.hidden_dim, FLOW_TARGET_DIM, bias=True)

        nn.init.normal_(self.cond_h.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.cond_pair.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.cond_t.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cond_t.bias)
        nn.init.normal_(self.y_in.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.y_in.bias)
        if self.n_blocks == 1:
            nn.init.normal_(self.final_ada.weight, mean=0.0, std=0.01 / math.sqrt(float(self.hidden_dim)))
        else:
            nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        nn.init.normal_(self.y_out.weight, mean=0.0, std=0.01 / math.sqrt(float(self.hidden_dim)))
        nn.init.zeros_(self.y_out.bias)

    def _ensure_rope_length(self, needed_len: int, device: torch.device) -> None:
        if needed_len > int(self.rope_cos.shape[2]) or self.rope_cos.device != device:
            new_len = max(needed_len, self.max_seq_len)
            cos, sin = precompute_rope_cos_sin(new_len, self.head_dim, base=self.rope_base, device=device)
            self.rope_cos = cos
            self.rope_sin = sin

    def _embed_time(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.float().unsqueeze(-1) * self.freq_bands.view(*([1] * t.ndim), -1) * (2.0 * math.pi)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(
        self,
        h_trunk: torch.Tensor,
        y_t: torch.Tensor,
        t: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        contact_factors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_trunk.shape
        dev = h_trunk.device
        self._ensure_rope_length(seq_len, dev)

        h_n = self.h_norm(h_trunk)
        work_dtype = h_n.dtype
        t_emb = self._embed_time(t).to(dtype=work_dtype)
        if t_emb.ndim == 2:
            t_emb = t_emb.unsqueeze(1).expand(-1, seq_len, -1)
        cond = self.cond_h(h_n) + self.cond_t(t_emb)
        if contact_factors is not None:
            cond = cond + self.cond_pair(contact_factors.to(dtype=work_dtype))
        else:
            cond = cond + (self.cond_pair.weight.sum() * 0.0).to(dtype=work_dtype)
        if self.training and self.dropout > 0.0:
            cond = F.dropout(cond, p=self.dropout, training=True)

        x = self.y_in(y_t.to(dtype=work_dtype))
        pad_bias: torch.Tensor | None = None
        if valid_mask is not None and not bool(valid_mask.all().item()):
            v_b = valid_mask.to(device=dev, dtype=torch.bool)
            safe_v = torch.where(v_b.any(dim=1, keepdim=True), v_b, torch.ones_like(v_b))
            pad_bias = torch.zeros((bsz, 1, 1, seq_len), dtype=x.dtype, device=dev)
            pad_bias.masked_fill_(~safe_v[:, None, None, :], -1.0e4)

        for blk in self.blocks:
            x = blk(x, cond, self.rope_cos, self.rope_sin, attn_bias=pad_bias)
        shift, scale = self.final_ada(F.silu(cond)).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return self.y_out(x).float()

    def compute_loss(
        self,
        h_trunk: torch.Tensor,
        coords_xyz: torch.Tensor,
        *,
        has_gt_3d: torch.Tensor,
        active_3d_input: torch.Tensor,
        contact_factors: torch.Tensor | None = None,
        contact_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Supervise on `0%`-coord Pure-Sequence chains (`has_gt & ~any_active_3d`) in native BF16 FlashAttention-2."""
        del contact_logits
        pure_seq_chains = has_gt_3d.any(dim=1) & (~active_3d_input.any(dim=1))
        if not bool(pure_seq_chains.any().item()):
            zero = h_trunk.float().sum() * 0.0
            return zero, 0.0

        sel = torch.nonzero(pure_seq_chains, as_tuple=False).squeeze(-1)
        h_sub = h_trunk[sel]
        coords_sub = coords_xyz[sel]
        gt_sub = has_gt_3d[sel]
        cf_sub = contact_factors[sel] if contact_factors is not None else None

        y1 = build_canonical_se3_flow_targets(coords_sub, gt_sub)
        b_sub, seq_len, _ = y1.shape
        dev = y1.device
        eps = torch.randn((b_sub, seq_len, FLOW_TARGET_DIM), dtype=torch.float32, device=dev)
        t = torch.rand((b_sub, 1), dtype=torch.float32, device=dev).expand(b_sub, seq_len)
        t_u = t.unsqueeze(-1)
        y_t = (1.0 - t_u) * eps + t_u * y1
        v_target = y1 - eps

        # Execute denoiser forward under active BF16 autocast so SDPA hits Native BF16 FlashAttention-2!
        v_pred = self.forward(h_sub, y_t, t, valid_mask=gt_sub, contact_factors=cf_sub)

        amp_dev = "cuda" if h_trunk.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            v_pred_f = v_pred.float()
            sq = ((v_pred_f - v_target) ** 2).mean(dim=-1)
            n_pos = gt_sub.sum().to(dtype=torch.float32).clamp(min=1.0)
            vel_loss = torch.where(gt_sub, sq, torch.zeros_like(sq)).sum() / n_pos

            y1_hat = y_t + (1.0 - t_u) * v_pred_f
            gt_f = gt_sub.to(dtype=torch.float32)
            cnt = gt_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_log_r = ((y1_hat[:, :, 3] * gt_f).sum(dim=1, keepdim=True) / cnt).clamp(-2.5, 2.5)
            rad = (5.0 * torch.exp(mean_log_r)).unsqueeze(-1)
            xyz_hat_1 = torch.where(gt_sub.unsqueeze(-1), y1_hat[:, :, 0:3] * rad, torch.zeros_like(y1_hat[:, :, 0:3]))
            xyz_true = torch.where(gt_sub.unsqueeze(-1), coords_sub.float(), torch.zeros_like(xyz_hat_1))

            diff_hat = xyz_hat_1.unsqueeze(2) - xyz_hat_1.unsqueeze(1)
            cdist_hat = torch.sqrt((diff_hat * diff_hat).sum(dim=-1) + 1.0e-8)
            with torch.no_grad():
                diff_true = xyz_true.unsqueeze(2) - xyz_true.unsqueeze(1)
                cdist_true = torch.sqrt((diff_true * diff_true).sum(dim=-1) + 1.0e-8)

            idx = torch.arange(seq_len, device=dev)
            sep_ge6 = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() >= 6
            pair_ok = gt_sub.unsqueeze(2) & gt_sub.unsqueeze(1) & sep_ge6.unsqueeze(0)
            if bool(pair_ok.any().item()):
                dist_l1 = F.smooth_l1_loss(
                    cdist_hat[pair_ok] / 10.0,
                    cdist_true[pair_ok] / 10.0,
                    reduction="mean",
                )
            else:
                dist_l1 = vel_loss * 0.0

            loss = vel_loss + 0.25 * dist_l1
            return loss, float(loss.detach().item())

    @torch.no_grad()
    def sample_euler_3d(
        self,
        h_trunk: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        contact_factors: torch.Tensor | None = None,
        contact_logits: torch.Tensor | None = None,
        sequence_indices: Sequence[int] | None = None,
        n_steps: int = 16,
        seed: int = 20261207,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate 16-step Euler ODE from `t=0` to `t=1` using Native BF16 FlashAttention-2."""
        del contact_logits
        bsz, seq_len, _ = h_trunk.shape
        dev = h_trunk.device
        if sequence_indices is not None and len(sequence_indices) == bsz:
            rows = []
            for s_idx in sequence_indices:
                g = torch.Generator(device="cpu").manual_seed(int(seed) + 10007 * int(s_idx))
                rows.append(torch.randn((seq_len, FLOW_TARGET_DIM), generator=g, dtype=torch.float32))
            y = torch.stack(rows, dim=0).to(device=dev)
        else:
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            y = torch.randn((bsz, seq_len, FLOW_TARGET_DIM), generator=g, dtype=torch.float32).to(device=dev)

        v_mask = valid_mask.to(dtype=torch.bool)
        dt = 1.0 / float(max(1, int(n_steps)))
        for step_i in range(int(n_steps)):
            t_val = (float(step_i) + 0.5) * dt
            t_mat = torch.full((bsz, seq_len), t_val, dtype=torch.float32, device=dev)
            v = self.forward(h_trunk, y, t_mat, valid_mask=v_mask, contact_factors=contact_factors)
            y = y + dt * v

        v_f = v_mask.to(dtype=torch.float32)
        cnt = v_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_log_r = ((y[:, :, 3] * v_f).sum(dim=1, keepdim=True) / cnt).clamp(-2.5, 2.5)
        rad = (5.0 * torch.exp(mean_log_r)).unsqueeze(-1)
        xyz_pred = y[:, :, 0:3] * rad
        xyz_pred = torch.where(v_mask.unsqueeze(-1), xyz_pred, torch.zeros_like(xyz_pred))
        return xyz_pred, y


class BiophysicalAuxHead(nn.Module):
    """Longitudinal biophysical auxiliary head: long-range emphasized contact BCE + burial SmoothL1."""

    def __init__(self, d_model: int, hidden_dim: int, *, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.aux_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.bur_fc1 = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.bur_fc2 = nn.Linear(self.hidden_dim, AUX_BURIAL_DIM, bias=True)
        self.pair_q = nn.Linear(self.d_model, AUX_CONTACT_PROJ_DIM, bias=False)
        self.pair_k = nn.Linear(self.d_model, AUX_CONTACT_PROJ_DIM, bias=False)
        self.pair_bias = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

        nn.init.normal_(self.bur_fc1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.bur_fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.bur_fc2.bias)
        nn.init.normal_(self.pair_q.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pair_k.weight, mean=0.0, std=0.02)

    def extract_contact_factors(self, h_trunk: torch.Tensor) -> torch.Tensor:
        """Return per-residue `[q_contact, k_contact]` (`[B, L, 64]`) without materializing `[B, L, L]`."""
        h_n = self.aux_norm(h_trunk)
        return torch.cat([self.pair_q(h_n), self.pair_k(h_n)], dim=-1)

    def predict_contact_logits(self, h_trunk: torch.Tensor) -> torch.Tensor:
        amp_dev = "cuda" if h_trunk.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            h_n = self.aux_norm(h_trunk).float()
            q = self.pair_q(h_n)
            k = self.pair_k(h_n)
            scale = 1.0 / math.sqrt(float(AUX_CONTACT_PROJ_DIM))
            return 0.5 * (torch.matmul(q, k.transpose(1, 2)) + torch.matmul(k, q.transpose(1, 2))) * scale + self.pair_bias

    @torch.no_grad()
    def _build_aux_3d_targets(
        self,
        coords_xyz: torch.Tensor,
        has_gt_3d: torch.Tensor,
        sup_res: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ca = torch.where(has_gt_3d.unsqueeze(-1), coords_xyz.float(), torch.zeros_like(coords_xyz.float()))
        seq_len = ca.shape[1]
        dists = torch.cdist(ca, ca, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
        idx = torch.arange(seq_len, device=ca.device)
        sep_abs = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        sep_ge6 = sep_abs >= 6
        gt_pair_ok = has_gt_3d.unsqueeze(2) & has_gt_3d.unsqueeze(1) & sep_ge6.unsqueeze(0)

        c_8 = ((dists < 8.5) & gt_pair_ok).to(torch.float32)
        c_12 = ((dists < 12.0) & gt_pair_ok).to(torch.float32)
        bur_tgt = torch.stack(
            [(c_8.sum(dim=-1) / 16.0).clamp(0.0, 2.0), (c_12.sum(dim=-1) / 16.0).clamp(0.0, 2.0)],
            dim=-1,
        )
        sup_pair_ok = gt_pair_ok & (sup_res.unsqueeze(2) | sup_res.unsqueeze(1))
        return c_8, bur_tgt, sep_abs, sup_pair_ok

    def compute_loss(
        self,
        h_trunk: torch.Tensor,
        coords_xyz: torch.Tensor,
        has_gt_3d: torch.Tensor,
        *,
        supervise_res_mask: torch.Tensor | None = None,
        long_range_emphasis: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Return `(contact_bce_loss, burial_l1_loss, metrics)` using true 3D targets from full `has_gt_3d`."""
        sup_res = (has_gt_3d & supervise_res_mask) if supervise_res_mask is not None else has_gt_3d
        amp_dev = "cuda" if h_trunk.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            if not bool(sup_res.any().item()):
                z = h_trunk.float().sum() * 0.0
                return z, z, {"contact_bce": 0.0, "burial_l1": 0.0}

            c_8, bur_tgt, sep_abs, sup_pair_ok = self._build_aux_3d_targets(
                coords_xyz, has_gt_3d, sup_res
            )

            h_n = self.aux_norm(h_trunk).float()
            bur_pred = self.bur_fc2(F.silu(self.bur_fc1(h_n)))
            l1_elem = F.smooth_l1_loss(bur_pred, bur_tgt, reduction="none").mean(dim=-1)
            n_res = sup_res.sum().to(torch.float32).clamp(min=1.0)
            bur_loss = torch.where(sup_res, l1_elem, torch.zeros_like(l1_elem)).sum() / n_res

            if bool(sup_pair_ok.any().item()):
                q = self.pair_q(h_n)
                k = self.pair_k(h_n)
                scale = 1.0 / math.sqrt(float(AUX_CONTACT_PROJ_DIM))
                logits = 0.5 * (torch.matmul(q, k.transpose(1, 2)) + torch.matmul(k, q.transpose(1, 2))) * scale + self.pair_bias
                pos_w = torch.tensor(4.0, dtype=torch.float32, device=coords_xyz.device)
                bce_elem = F.binary_cross_entropy_with_logits(logits, c_8, pos_weight=pos_w, reduction="none")
                if long_range_emphasis:
                    lr_w = torch.where(sep_abs >= 24, 2.0, 0.5).to(dtype=torch.float32).unsqueeze(0)
                    w_mask = torch.where(sup_pair_ok, lr_w, torch.zeros_like(bce_elem))
                    c_loss = (bce_elem * w_mask).sum() / w_mask.sum().clamp(min=1.0)
                else:
                    n_pairs = sup_pair_ok.sum().to(torch.float32).clamp(min=1.0)
                    c_loss = torch.where(sup_pair_ok, bce_elem, torch.zeros_like(bce_elem)).sum() / n_pairs
            else:
                c_loss = h_n.sum() * 0.0

            return c_loss, bur_loss, {
                "contact_bce": float(c_loss.detach().item()),
                "burial_l1": float(bur_loss.detach().item()),
            }

    def compute_bifurcated_loss(
        self,
        h_mid: torch.Tensor,
        h_final: torch.Tensor,
        final_burial_head: nn.Linear,
        coords_xyz: torch.Tensor,
        has_gt_3d: torch.Tensor,
        *,
        supervise_res_mask: torch.Tensor | None = None,
        long_range_emphasis: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Mid-trunk biophysical geometric anchor (`h_mid`) + zero-erasure final-layer linear burial (`h_final`)."""
        sup_res = (has_gt_3d & supervise_res_mask) if supervise_res_mask is not None else has_gt_3d
        amp_dev = "cuda" if h_mid.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            if not bool(sup_res.any().item()):
                z = (h_mid.float().sum() + h_final.float().sum()) * 0.0
                return z, z, z, {"contact_bce": 0.0, "burial_l1": 0.0, "final_burial_l1": 0.0}

            c_8, bur_tgt, sep_abs, sup_pair_ok = self._build_aux_3d_targets(
                coords_xyz, has_gt_3d, sup_res
            )
            n_res = sup_res.sum().to(torch.float32).clamp(min=1.0)

            h_mid_n = self.aux_norm(h_mid).float()
            bur_pred_mid = self.bur_fc2(F.silu(self.bur_fc1(h_mid_n)))
            l1_mid = F.smooth_l1_loss(bur_pred_mid, bur_tgt, reduction="none").mean(dim=-1)
            bur_loss_mid = torch.where(sup_res, l1_mid, torch.zeros_like(l1_mid)).sum() / n_res

            bur_pred_fin = F.linear(
                h_final.float(),
                final_burial_head.weight.float(),
                final_burial_head.bias.float() if final_burial_head.bias is not None else None,
            )
            l1_fin = F.smooth_l1_loss(bur_pred_fin, bur_tgt, reduction="none").mean(dim=-1)
            bur_loss_final = torch.where(sup_res, l1_fin, torch.zeros_like(l1_fin)).sum() / n_res

            if bool(sup_pair_ok.any().item()):
                q = self.pair_q(h_mid_n)
                k = self.pair_k(h_mid_n)
                scale = 1.0 / math.sqrt(float(AUX_CONTACT_PROJ_DIM))
                logits = 0.5 * (torch.matmul(q, k.transpose(1, 2)) + torch.matmul(k, q.transpose(1, 2))) * scale + self.pair_bias
                pos_w = torch.tensor(4.0, dtype=torch.float32, device=coords_xyz.device)
                bce_elem = F.binary_cross_entropy_with_logits(logits, c_8, pos_weight=pos_w, reduction="none")
                if long_range_emphasis:
                    lr_w = torch.where(sep_abs >= 24, 2.0, 0.5).to(dtype=torch.float32).unsqueeze(0)
                    w_mask = torch.where(sup_pair_ok, lr_w, torch.zeros_like(bce_elem))
                    c_loss = (bce_elem * w_mask).sum() / w_mask.sum().clamp(min=1.0)
                else:
                    n_pairs = sup_pair_ok.sum().to(torch.float32).clamp(min=1.0)
                    c_loss = torch.where(sup_pair_ok, bce_elem, torch.zeros_like(bce_elem)).sum() / n_pairs
            else:
                c_loss = h_mid_n.sum() * 0.0

            return c_loss, bur_loss_mid, bur_loss_final, {
                "contact_bce": float(c_loss.detach().item()),
                "burial_l1": float(bur_loss_mid.detach().item()),
                "final_burial_l1": float(bur_loss_final.detach().item()),
            }


class ProSSTRelZPairBias(nn.Module):
    """Disentangled relative `Z_1` pair attention bias for `sota_prosst_saprot` (`0.0` on `<MASK_Z>`)."""

    def __init__(self, n_heads: int) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.rank = PROSST_PAIR_RANK
        self.z_pair_q = nn.Embedding(Z_INPUT_VOCAB_SIZE, self.n_heads * self.rank)
        self.z_pair_k = nn.Embedding(Z_INPUT_VOCAB_SIZE, self.n_heads * self.rank)
        self.rel_pos_emb = nn.Embedding(PROSST_REL_POS_BINS, self.n_heads)

        nn.init.normal_(self.z_pair_q.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.z_pair_k.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.rel_pos_emb.weight)

    def forward(
        self,
        z_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        target_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        z_active = valid_mask.to(dtype=torch.bool) & (z_tokens >= 0) & (z_tokens < Z_VOCAB_SIZE)
        if not bool(z_active.any().item()):
            return None
        bsz, seq_len = z_tokens.shape
        safe_z = z_tokens.clamp(0, Z_INPUT_VOCAB_SIZE - 1)
        qz = self.z_pair_q(safe_z).to(dtype=target_dtype).view(bsz, seq_len, self.n_heads, self.rank)
        kz = self.z_pair_k(safe_z).to(dtype=target_dtype).view(bsz, seq_len, self.n_heads, self.rank)
        qz = torch.where(z_active.view(bsz, seq_len, 1, 1), qz, torch.zeros_like(qz))
        kz = torch.where(z_active.view(bsz, seq_len, 1, 1), kz, torch.zeros_like(kz))
        z_pair = torch.einsum("blhr,bmhr->bhlm", qz, kz) * (1.0 / math.sqrt(float(self.rank)))

        pos = torch.arange(seq_len, device=z_tokens.device)
        rel = (pos.view(1, -1) - pos.view(-1, 1)).clamp(-32, 32) + 32
        rel_b = self.rel_pos_emb(rel).to(dtype=target_dtype).permute(2, 0, 1).unsqueeze(0)
        pair_ok = (z_active.unsqueeze(2) & z_active.unsqueeze(1)).unsqueeze(1)
        return torch.where(pair_ok, z_pair + rel_b, torch.zeros_like(z_pair))


class FlashQKNormSelfAttention(nn.Module):
    """Pre-LN + Per-Head QK-RMSNorm + RoPE + Flash SDPA self-attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        norm_eps: float = 1e-6,
        balanced_fan_in_init: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads

        self.attn_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)

        qkv_std = (1.0 if balanced_fan_in_init else 0.02) / math.sqrt(float(self.d_model))
        for proj in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=qkv_std)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_model)))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        pos_ids: torch.Tensor | None = None,
        attn_bias: torch.Tensor | PackedDocumentAttentionMask | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(self.q_norm(q), cos, sin, pos_ids=pos_ids)
        k = apply_rope(self.k_norm(k), cos, sin, pos_ids=pos_ids)
        out = _run_self_attention_kernel(q, k, v, attn_bias)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model))


class DiffQKNormSelfAttention(nn.Module):
    """Differential Per-Head QK-RMSNorm + RoPE Flash SDPA (`Cand D` & `Cand E`, FP32 lambda)."""

    def __init__(self, d_model: int, n_heads: int, *, layer_idx: int = 0, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        if self.n_heads % 2 != 0:
            raise ValueError(f"DiffQKNormSelfAttention requires even n_heads, got {self.n_heads}")
        self.n_diff_heads = self.n_heads // 2
        self.head_dim = self.d_model // self.n_heads
        self.v_head_dim = 2 * self.head_dim
        self.lambda_init = float(0.8 - 0.6 * math.exp(-0.3 * float(layer_idx)))

        self.attn_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.q1_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.q2_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k1_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k2_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.subln = RMSNorm(self.v_head_dim, eps=norm_eps)

        self.lambda_q1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32))

        for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_model)))
        for lp in (self.lambda_q1, self.lambda_k1, self.lambda_q2, self.lambda_k2):
            nn.init.normal_(lp, mean=0.0, std=0.1)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        pos_ids: torch.Tensor | None = None,
        attn_bias: torch.Tensor | PackedDocumentAttentionMask | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.attn_norm(x)
        q_raw = self.q_proj(h).view(bsz, seq_len, self.n_diff_heads, 2, self.head_dim)
        k_raw = self.k_proj(h).view(bsz, seq_len, self.n_diff_heads, 2, self.head_dim)
        v = self.v_proj(h).view(bsz, seq_len, self.n_diff_heads, self.v_head_dim).transpose(1, 2)

        q1 = apply_rope(self.q1_norm(q_raw[:, :, :, 0, :].transpose(1, 2)), cos, sin, pos_ids=pos_ids)
        q2 = apply_rope(self.q2_norm(q_raw[:, :, :, 1, :].transpose(1, 2)), cos, sin, pos_ids=pos_ids)
        k1 = apply_rope(self.k1_norm(k_raw[:, :, :, 0, :].transpose(1, 2)), cos, sin, pos_ids=pos_ids)
        k2 = apply_rope(self.k2_norm(k_raw[:, :, :, 1, :].transpose(1, 2)), cos, sin, pos_ids=pos_ids)

        out1 = _run_self_attention_kernel(q1, k1, v, attn_bias)
        out2 = _run_self_attention_kernel(q2, k2, v, attn_bias)

        amp_dev = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            lam1 = torch.exp((self.lambda_q1.float() * self.lambda_k1.float()).sum())
            lam2 = torch.exp((self.lambda_q2.float() * self.lambda_k2.float()).sum())
            lam = lam1 - lam2 + self.lambda_init
            diff_out = (out1.float() - lam * out2.float()).to(dtype=x.dtype)

        normed = self.subln(diff_out) * (1.0 - self.lambda_init)
        return self.o_proj(normed.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model))


class SwiGLUFFN(nn.Module):
    """Pre-LN SwiGLU feed-forward sublayer."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        norm_eps: float = 1e-6,
        balanced_fan_in_init: bool = False,
    ) -> None:
        super().__init__()
        self.ffn_norm = RMSNorm(d_model, eps=norm_eps)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        std = (1.0 if balanced_fan_in_init else 0.02) / math.sqrt(float(d_model))
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02 / math.sqrt(float(d_ff)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ffn_norm(x)
        return self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class _SwiGLUExpert(nn.Module):
    """Single SwiGLU expert inside `SparseTop2MoEFFN`."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        std = 0.02 / math.sqrt(float(d_model))
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02 / math.sqrt(float(d_ff)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SparseTop2MoEFFN(nn.Module):
    """AIDO-style Top-2 of 8 Sparse SwiGLU Experts with FP32 router z-loss and load-balance loss."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        n_experts: int = 8,
        top_k: int = 2,
        z_loss_coeff: float = 1.0e-3,
        balance_loss_coeff: float = 1.0e-2,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.z_loss_coeff = float(z_loss_coeff)
        self.balance_loss_coeff = float(balance_loss_coeff)

        self.ffn_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.router = nn.Linear(self.d_model, self.n_experts, bias=False)
        self.experts = nn.ModuleList([_SwiGLUExpert(self.d_model, d_ff) for _ in range(self.n_experts)])
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d = x.shape
        h = self.ffn_norm(x)
        flat_h = h.reshape(-1, d)
        flat_valid = valid_mask.reshape(-1).to(dtype=torch.bool)

        amp_dev = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            router_logits = F.linear(flat_h.float(), self.router.weight.float())  # [N, E]
            probs = F.softmax(router_logits, dim=-1)
            top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)  # [N, K]
            gates = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            if bool(flat_valid.any().item()):
                v_logits = router_logits[flat_valid]
                v_probs = probs[flat_valid]
                v_top = top_idx[flat_valid]
                z_loss = (torch.logsumexp(v_logits, dim=-1) ** 2).mean()
                one_hot_sel = F.one_hot(v_top, num_classes=self.n_experts).to(torch.float32).mean(dim=1)  # [N_v, E]
                f_e = one_hot_sel.mean(dim=0)
                p_e = v_probs.mean(dim=0)
                bal_loss = float(self.n_experts) * (f_e * p_e).sum()
                aux_loss = self.z_loss_coeff * z_loss + self.balance_loss_coeff * bal_loss
            else:
                aux_loss = router_logits.sum() * 0.0

        out_flat = torch.zeros_like(flat_h)
        for exp_id, expert in enumerate(self.experts):
            match = top_idx == exp_id  # [N, K]
            tok_mask = match.any(dim=-1) & flat_valid
            if bool(tok_mask.any().item()):
                tok_pos = torch.nonzero(tok_mask, as_tuple=False).squeeze(-1)
                exp_w = (gates[tok_pos] * match[tok_pos].to(dtype=gates.dtype)).sum(dim=-1, keepdim=True)
                exp_out = expert(flat_h[tok_pos])
                out_flat[tok_pos] = out_flat[tok_pos] + (exp_out.float() * exp_w).to(dtype=out_flat.dtype)
            elif self.training and torch.is_grad_enabled():
                # Touch unrouted expert with 0.0 so DDP `find_unused_parameters=False` never hangs
                z_touch = (
                    expert.w_gate.weight.sum()
                    + expert.w_up.weight.sum()
                    + expert.w_down.weight.sum()
                ) * 0.0
                out_flat = out_flat + z_touch.to(dtype=out_flat.dtype)

        return out_flat.view(bsz, seq_len, d), aux_loss


class BatchedSparseTop2MoEFFN(nn.Module):
    """High-throughput Batched Top-2 of 8 Sparse SwiGLU MoE FFN (`2` `torch.bmm` GEMMs + FP32 z-loss & balance loss).

    - Exact FP32 `softmax` routing with explicit `z_loss` (`1e-3`) and load-balancing loss (`1e-2`) matching
      `SparseTop2MoEFFN` (`sota_aido_moe`), computed over valid tokens without materializing `[N_v, K, E]` one-hot tensors.
    - Unpadded expert-sorted dispatch: one GEMM per expert segment and a single host sync per layer, so compute and
      activation memory scale with the routed tokens rather than with the most loaded expert.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        n_experts: int = 8,
        top_k: int = 2,
        z_loss_coeff: float = 1.0e-3,
        balance_loss_coeff: float = 1.0e-2,
        n_layers: int = 1,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.z_loss_coeff = float(z_loss_coeff)
        self.balance_loss_coeff = float(balance_loss_coeff)

        self.ffn_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.router = nn.Linear(self.d_model, self.n_experts, bias=False)
        self.expert_w12 = nn.Parameter(torch.empty((self.n_experts, self.d_model, 2 * self.d_ff)))
        self.expert_w3 = nn.Parameter(torch.empty((self.n_experts, self.d_ff, self.d_model)))

        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.expert_w12, mean=0.0, std=0.02)
        nn.init.normal_(self.expert_w3, mean=0.0, std=0.02 / math.sqrt(2.0 * float(max(1, int(n_layers)))))

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d = x.shape
        h = self.ffn_norm(x)
        flat_h = h.reshape(-1, d)
        flat_valid = valid_mask.reshape(-1).to(dtype=torch.bool)

        amp_dev = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            router_logits = F.linear(flat_h.float(), self.router.weight.float())
            probs = F.softmax(router_logits, dim=-1)
            top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
            gates = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            with torch.no_grad():
                assign_exp = torch.where(
                    flat_valid.unsqueeze(1),
                    top_idx,
                    torch.full_like(top_idx, self.n_experts),
                ).reshape(-1)
                counts_all = torch.zeros(self.n_experts + 1, dtype=torch.long, device=x.device)
                counts_all.scatter_add_(0, assign_exp, torch.ones_like(assign_exp))
                counts_all = counts_all[: self.n_experts]
            # The layer's only host sync: per-expert segment lengths of the expert-sorted assignment list
            counts = [int(c) for c in counts_all.tolist()]
            n_assigned = sum(counts)
            if n_assigned > 0:
                # Means over valid tokens as masked sums (each valid token holds exactly `top_k` assignments)
                n_valid = float(n_assigned // self.top_k)
                valid_f = flat_valid.to(dtype=torch.float32)
                z_loss = ((torch.logsumexp(router_logits, dim=-1) ** 2) * valid_f).sum() / n_valid
                # Exact algebraic identity with F.one_hot(v_top, E).float().mean(dim=1).mean(dim=0):
                # sum_i sum_k 1[v_top[i, k] == e] / (N_v * K) == counts_all[e] / counts_all.sum()
                f_e = counts_all.to(dtype=torch.float32) / float(n_assigned)
                p_e = (probs * valid_f.unsqueeze(-1)).sum(dim=0) / n_valid
                bal_loss = float(self.n_experts) * (f_e * p_e).sum()
                aux_loss = self.z_loss_coeff * z_loss + self.balance_loss_coeff * bal_loss
            else:
                aux_loss = router_logits.sum() * 0.0

        if n_assigned == 0:
            zero_touch = (self.router.weight.sum() + self.expert_w12.sum() + self.expert_w3.sum()) * 0.0
            zero_out = (flat_h * 0.0 + zero_touch.to(dtype=flat_h.dtype)).to(dtype=x.dtype)
            return zero_out.view(bsz, seq_len, d), aux_loss

        # Unpadded dispatch: assignments sorted by expert (pad tokens carry id E and sort last), one GEMM per expert
        # segment, so cost and activation memory follow the routed tokens instead of `E * max(expert load)`
        compute_dtype = torch.get_autocast_dtype(amp_dev) if torch.is_autocast_enabled(amp_dev) else flat_h.dtype
        _, perm = torch.sort(assign_exp, stable=True)
        perm_v = perm[:n_assigned]
        tok_v = torch.div(perm_v, self.top_k, rounding_mode="floor")
        gate_v = gates.reshape(-1).index_select(0, perm_v)
        x_v = flat_h.to(dtype=compute_dtype).index_select(0, tok_v).split(counts)
        w12 = self.expert_w12.to(dtype=compute_dtype).unbind(0)
        w3 = self.expert_w3.to(dtype=compute_dtype).unbind(0)
        gu = torch.cat([torch.mm(x_e, w_e) for x_e, w_e in zip(x_v, w12)])
        g_act, u_act = gu.chunk(2, dim=-1)
        act = (F.silu(g_act) * u_act).split(counts)
        y_v = torch.cat([torch.mm(a_e, w_e) for a_e, w_e in zip(act, w3)])
        # bf16 * fp32 promotes to fp32: the same product as `y.float() * gate` without keeping an fp32 copy of `y`
        y_w = (y_v * gate_v.unsqueeze(-1)).to(dtype=flat_h.dtype)

        out_flat = torch.zeros_like(flat_h)
        out_flat.index_add_(0, tok_v, y_w)
        return out_flat.view(bsz, seq_len, d), aux_loss


# Backward-compatible alias for package exports
AuxLossFreeBatchedMoEFFN = BatchedSparseTop2MoEFFN


class ArenaTransformerBlock(nn.Module):
    """Unified Transformer block supporting Flash QK-Norm OR DiffAttn, and SwiGLU OR Sparse MoE."""

    def __init__(self, spec: ArenaModelSpec, *, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.uses_moe = spec.uses_moe
        use_bal_init = (
            spec.is_champion_fusion_isd_candidate
            or spec.is_flash2_isd_candidate
            or spec.is_legacy_r2_isd_candidate
        )
        if spec.uses_diff_attn:
            self.attn: nn.Module = DiffQKNormSelfAttention(
                spec.d_model, spec.n_heads, layer_idx=layer_idx, norm_eps=spec.norm_eps
            )
        else:
            self.attn = FlashQKNormSelfAttention(
                spec.d_model,
                spec.n_heads,
                norm_eps=spec.norm_eps,
                balanced_fan_in_init=use_bal_init,
            )

        if spec.uses_batched_moe:
            self.ffn: nn.Module = BatchedSparseTop2MoEFFN(
                spec.d_model,
                spec.d_ff,
                n_experts=spec.moe_n_experts,
                top_k=spec.moe_top_k,
                z_loss_coeff=spec.moe_z_loss_coeff,
                balance_loss_coeff=spec.moe_balance_loss_coeff,
                n_layers=spec.n_layers,
                norm_eps=spec.norm_eps,
            )
        elif spec.uses_moe:
            self.ffn = SparseTop2MoEFFN(
                spec.d_model,
                spec.d_ff,
                n_experts=spec.moe_n_experts,
                top_k=spec.moe_top_k,
                z_loss_coeff=spec.moe_z_loss_coeff,
                balance_loss_coeff=spec.moe_balance_loss_coeff,
                norm_eps=spec.norm_eps,
            )
        else:
            self.ffn = SwiGLUFFN(
                spec.d_model,
                spec.d_ff,
                norm_eps=spec.norm_eps,
                balanced_fan_in_init=use_bal_init,
            )

    def forward_standard(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        pos_ids: torch.Tensor | None = None,
        attn_bias: torch.Tensor | PackedDocumentAttentionMask | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = x + self.attn(x, cos, sin, pos_ids=pos_ids, attn_bias=attn_bias)
        if self.uses_moe:
            ffn_out, aux_loss = self.ffn(x, valid_mask)
            x = x + ffn_out
            return x, aux_loss
        x = x + self.ffn(x)
        return x, x.new_zeros(())


class HomologContextualizer(nn.Module):
    """Shared 1-layer RoPE self-attention contextualizer over `K` retrieved homologs (`Profluent E1` & `Cand-F3/F4`)."""

    def __init__(self, spec: ArenaModelSpec) -> None:
        super().__init__()
        self.max_homologs = int(spec.max_homologs)
        self.d_model = int(spec.d_model)
        self.hom_role_emb = nn.Parameter(torch.zeros((self.max_homologs, self.d_model), dtype=torch.float32))
        self.ctx_attn = FlashQKNormSelfAttention(
            self.d_model,
            spec.n_heads,
            norm_eps=spec.norm_eps,
            balanced_fan_in_init=(spec.is_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate),
        )
        nn.init.normal_(self.hom_role_emb, mean=0.0, std=0.02)

    def forward(
        self,
        tok_emb: nn.Embedding,
        homolog_ids: torch.Tensor,
        homolog_valid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return `(hom_kv [B, K*L_h, d], hom_tok_valid [B, K*L_h], all_hom_valid)`."""
        bsz, k_hom, l_hom = homolog_ids.shape
        safe_ids = homolog_ids.clamp(0, SEQ_INPUT_VOCAB_SIZE - 1)
        h = tok_emb(safe_ids)  # [B, K, L_h, d]
        k_use = min(k_hom, self.max_homologs)
        role = self.hom_role_emb[:k_use].to(dtype=h.dtype).view(1, k_use, 1, self.d_model)
        h[:, :k_use] = h[:, :k_use] + role

        tok_valid = homolog_valid.to(dtype=torch.bool).unsqueeze(-1) & (safe_ids != PAD_AA_ID)
        flat_h = h.reshape(bsz * k_hom, l_hom, self.d_model)
        flat_v = tok_valid.reshape(bsz * k_hom, l_hom)
        all_valid = bool(flat_v.all().item())
        bias = None
        if not all_valid:
            # Keep row valid even for completely padded homolog slots to avoid NaN softmax
            safe_row_v = torch.where(flat_v.any(dim=1, keepdim=True), flat_v, torch.ones_like(flat_v))
            bias = torch.zeros((bsz * k_hom, 1, 1, l_hom), dtype=flat_h.dtype, device=flat_h.device)
            bias.masked_fill_(~safe_row_v[:, None, None, :], -1.0e4)
        flat_h = flat_h + self.ctx_attn(flat_h, cos, sin, attn_bias=bias)
        if not all_valid:
            flat_h = torch.where(flat_v.unsqueeze(-1), flat_h, torch.zeros_like(flat_h))
        return flat_h.view(bsz, k_hom * l_hom, self.d_model), tok_valid.view(bsz, k_hom * l_hom), all_valid


class CrossHomologAttention(nn.Module):
    """Native BF16 FlashAttention-2 (`attn_mask=None`) cross-homolog attention interleaved every 3rd block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        norm_eps: float = 1e-6,
        balanced_fan_in_init: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads

        self.q_norm_in = RMSNorm(self.d_model, eps=norm_eps)
        self.kv_norm_in = RMSNorm(self.d_model, eps=norm_eps)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_head_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k_head_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.gate = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))

        qkv_std = (1.0 if balanced_fan_in_init else 0.02) / math.sqrt(float(self.d_model))
        for proj in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=qkv_std)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_model)))

    def forward(
        self,
        x_query: torch.Tensor,
        hom_kv: torch.Tensor,
        hom_tok_valid: torch.Tensor,
        *,
        k_hom: int,
        l_hom: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        all_hom_valid: bool | None = None,
    ) -> torch.Tensor:
        bsz, l_q, _ = x_query.shape
        is_all_valid = bool(hom_tok_valid.all().item()) if all_hom_valid is None else bool(all_hom_valid)
        if not is_all_valid:
            has_any = hom_tok_valid.any(dim=1)  # [B]
            if not bool(has_any.any().item()):
                return torch.zeros_like(x_query)
        else:
            has_any = None

        qn = self.q_norm_in(x_query)
        kvn = self.kv_norm_in(hom_kv)
        q = self.q_proj(qn).view(bsz, l_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(bsz, k_hom, l_hom, self.n_heads, self.head_dim)
        v = self.v_proj(kvn).view(bsz, k_hom * l_hom, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(self.q_head_norm(q), cos, sin)
        # Apply residue-aligned RoPE within each homolog slice 0..l_hom-1
        k_flat = k.permute(0, 1, 3, 2, 4).reshape(bsz * k_hom, self.n_heads, l_hom, self.head_dim)
        k_rot = apply_rope(self.k_head_norm(k_flat), cos, sin)
        k_all = k_rot.view(bsz, k_hom, self.n_heads, l_hom, self.head_dim).permute(0, 2, 1, 3, 4).reshape(
            bsz, self.n_heads, k_hom * l_hom, self.head_dim
        )

        if is_all_valid:
            bias = None
        else:
            assert has_any is not None
            safe_valid = torch.where(has_any.unsqueeze(1), hom_tok_valid, torch.ones_like(hom_tok_valid))
            bias = torch.zeros((bsz, 1, 1, k_hom * l_hom), dtype=q.dtype, device=q.device)
            bias.masked_fill_(~safe_valid[:, None, None, :], -1.0e4)

        out = F.scaled_dot_product_attention(q, k_all, v, attn_mask=bias)
        proj = self.o_proj(out.transpose(1, 2).contiguous().view(bsz, l_q, self.d_model))

        g = torch.tanh(self.gate.float()).to(dtype=x_query.dtype).view(1, 1, self.d_model)
        gated = proj * g
        if is_all_valid:
            return gated
        assert has_any is not None
        return torch.where(has_any.view(bsz, 1, 1), gated, torch.zeros_like(gated))


class CompactSwiGLUEngram(nn.Module):
    """Context-Gated Compact Multi-Order `3,4,5-mer` Engram at stem exit (with optional token-mask regularization)."""

    def __init__(self, spec: ArenaModelSpec) -> None:
        super().__init__()
        self.d_model = int(spec.d_model)
        self.d_mem = int(spec.engram_d_mem)
        use_reg = spec.is_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate
        self.token_mask_prob: float = 0.25 if use_reg else 0.0
        self.output_dropout: float = 0.15 if use_reg else 0.0
        self.lookup = MultiHeadPrimeEngramLookup(
            orders=spec.engram_orders,
            n_heads=spec.engram_n_heads,
            d_mem=self.d_mem,
            target_table_params=spec.engram_target_table_params,
            is_causal=False,
            layer_seed_offset=0,
        )
        self.mem_norm = RMSNorm(self.d_mem, eps=spec.norm_eps)
        self.ctx_norm = RMSNorm(self.d_model, eps=spec.norm_eps)
        self.w_ctx_gate = nn.Linear(self.d_model, self.d_mem, bias=False)
        self.w_ctx_up = nn.Linear(self.d_model, self.d_mem, bias=False)
        self.w_engram_out = nn.Linear(self.d_mem, self.d_model, bias=False)

        nn.init.normal_(self.w_ctx_gate.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_ctx_up.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_engram_out.weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_mem)))

    def forward(
        self,
        h_stem: torch.Tensor,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eff_ids = input_ids
        eff_valid = valid_mask & (doc_ids >= 0) if doc_ids is not None else valid_mask
        if self.training and self.token_mask_prob > 0.0:
            drop_tok = (torch.rand(input_ids.shape, device=input_ids.device) < self.token_mask_prob) & eff_valid
            eff_ids = torch.where(drop_tok, torch.full_like(input_ids, MASK_AA_ID), input_ids)
        e_raw = self.lookup(
            eff_ids,
            attention_mask=eff_valid,
            inputs_are_shifted=False,
            doc_ids=doc_ids,
        ).to(dtype=h_stem.dtype)
        e_norm = self.mem_norm(e_raw)
        h_n = self.ctx_norm(h_stem)
        ctx_swiglu = F.silu(self.w_ctx_gate(h_n)) * self.w_ctx_up(h_n)
        out = self.w_engram_out(ctx_swiglu * e_norm)
        if self.training and self.output_dropout > 0.0:
            out = F.dropout(out, p=self.output_dropout, training=True)
        return torch.where(eff_valid.unsqueeze(-1), out, torch.zeros_like(out))


class IterativePairBiasRefiner(nn.Module):
    """Synthesizes/refines `B_pair` from Pass-1 hidden states for Pass 2 & Readout (`Cand D` & `Cand E`)."""

    def __init__(self, d_model: int, n_diff_heads: int, *, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_diff_heads = int(n_diff_heads)
        self.rank = ITER_PAIR_RANK
        self.pair_ref_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.pair_u = nn.Linear(self.d_model, self.n_diff_heads * self.rank, bias=False)
        self.pair_v = nn.Linear(self.d_model, self.n_diff_heads * self.rank, bias=False)
        self.pair_scale = nn.Parameter(torch.full((self.n_diff_heads,), 0.1, dtype=torch.float32))

        nn.init.normal_(self.pair_u.weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.pair_v.weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_model)))

    def forward(
        self,
        h_pass1: torch.Tensor,
        valid_mask: torch.Tensor,
        base_pair_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_pass1.shape
        h_n = self.pair_ref_norm(h_pass1)
        u = self.pair_u(h_n).view(bsz, seq_len, self.n_diff_heads, self.rank)
        v = self.pair_v(h_n).view(bsz, seq_len, self.n_diff_heads, self.rank)
        raw = torch.einsum("blhr,bmhr->bhlm", u, v) * (1.0 / math.sqrt(float(self.rank)))

        amp_dev = "cuda" if h_pass1.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            sc = self.pair_scale.float().view(1, self.n_diff_heads, 1, 1)
            delta = (torch.tanh(raw.float()) * sc).to(dtype=h_pass1.dtype)

        pair_ok = (valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)).unsqueeze(1)
        delta = torch.where(pair_ok, delta, torch.zeros_like(delta))
        if base_pair_bias is None:
            return delta
        return base_pair_bias + delta


class GatedCrossHomologSummaryInjector(nn.Module):
    """Lightweight gated cross-homolog summary injector at stem exit (`Cand E`)."""

    def __init__(self, spec: ArenaModelSpec) -> None:
        super().__init__()
        self.d_model = int(spec.d_model)
        self.n_heads = int(spec.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.max_homologs = int(spec.max_homologs)

        self.hom_role_emb = nn.Parameter(torch.zeros((self.max_homologs, self.d_model), dtype=torch.float32))
        self.q_norm_in = RMSNorm(self.d_model, eps=spec.norm_eps)
        self.kv_norm_in = RMSNorm(self.d_model, eps=spec.norm_eps)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_head_norm = RMSNorm(self.head_dim, eps=spec.norm_eps)
        self.k_head_norm = RMSNorm(self.head_dim, eps=spec.norm_eps)
        self.gate_norm = RMSNorm(self.d_model, eps=spec.norm_eps)
        self.w_gate = nn.Linear(2 * self.d_model, self.d_model, bias=True)

        nn.init.normal_(self.hom_role_emb, mean=0.0, std=0.02)
        if spec.is_round2_isd_candidate:
            fan_std = 1.0 / math.sqrt(float(self.d_model))
            for proj in (self.q_proj, self.k_proj, self.v_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=fan_std)
            # Zero-init w_out (o_proj) so step 0 and K=0 have exact 0 residual without shock
            nn.init.zeros_(self.o_proj.weight)
            nn.init.zeros_(self.w_gate.weight)
            nn.init.zeros_(self.w_gate.bias)
        else:
            for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_model)))
            nn.init.zeros_(self.w_gate.weight)
            nn.init.constant_(self.w_gate.bias, -2.0)

    def forward(
        self,
        h_stem: torch.Tensor,
        tok_emb: nn.Embedding,
        homolog_ids: torch.Tensor,
        homolog_valid: torch.Tensor,
        valid_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, l_q, _ = h_stem.shape
        _, k_hom, l_hom = homolog_ids.shape
        safe_ids = homolog_ids.clamp(0, SEQ_INPUT_VOCAB_SIZE - 1)
        tok_ok = homolog_valid.to(dtype=torch.bool).unsqueeze(-1) & (safe_ids != PAD_AA_ID)
        has_any = tok_ok.view(bsz, -1).any(dim=1)
        if not bool(has_any.any().item()):
            return torch.zeros_like(h_stem)

        h_hom = tok_emb(safe_ids)
        k_use = min(k_hom, self.max_homologs)
        h_hom[:, :k_use] = h_hom[:, :k_use] + self.hom_role_emb[:k_use].to(dtype=h_hom.dtype).view(
            1, k_use, 1, self.d_model
        )
        hom_flat = h_hom.view(bsz, k_hom * l_hom, self.d_model)
        tok_flat = tok_ok.view(bsz, k_hom * l_hom)

        qn = self.q_norm_in(h_stem)
        kvn = self.kv_norm_in(hom_flat)
        q = apply_rope(
            self.q_head_norm(self.q_proj(qn).view(bsz, l_q, self.n_heads, self.head_dim).transpose(1, 2)),
            cos,
            sin,
        )
        k = self.k_proj(kvn).view(bsz, k_hom, l_hom, self.n_heads, self.head_dim)
        k_flat = k.permute(0, 1, 3, 2, 4).reshape(bsz * k_hom, self.n_heads, l_hom, self.head_dim)
        k_rot = apply_rope(self.k_head_norm(k_flat), cos, sin)
        k_all = k_rot.view(bsz, k_hom, self.n_heads, l_hom, self.head_dim).permute(0, 2, 1, 3, 4).reshape(
            bsz, self.n_heads, k_hom * l_hom, self.head_dim
        )
        v = self.v_proj(kvn).view(bsz, k_hom * l_hom, self.n_heads, self.head_dim).transpose(1, 2)

        safe_tok = torch.where(has_any.unsqueeze(1), tok_flat, torch.ones_like(tok_flat))
        bias = torch.zeros((bsz, 1, 1, k_hom * l_hom), dtype=q.dtype, device=q.device)
        bias.masked_fill_(~safe_tok[:, None, None, :], -1.0e4)
        summary = self.o_proj(
            F.scaled_dot_product_attention(q, k_all, v, attn_mask=bias)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, l_q, self.d_model)
        )

        amp_dev = "cuda" if h_stem.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            s_norm = self.gate_norm(summary).float()
            g = torch.sigmoid(self.w_gate(torch.cat([qn.float(), s_norm], dim=-1)))
            injected = (g * summary.float()).to(dtype=h_stem.dtype)
        active = has_any.view(bsz, 1, 1) & valid_mask.unsqueeze(-1)
        return torch.where(active, injected, torch.zeros_like(injected))


def _run_packed_cross_homolog_layer(
    cur_x: torch.Tensor,
    cross_layer: CrossHomologAttention,
    *,
    sel_spans: Sequence[tuple[int, int, int]],
    l_q_max: int,
    hom_kv: torch.Tensor,
    hom_tok_valid: torch.Tensor,
    k_hom: int,
    l_hom: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    all_hom_valid: bool,
) -> torch.Tensor:
    """Gather packed active-homolog document slices, apply `CrossHomologAttention` (`RoPE 0..L_d-1`), and scatter-add."""
    x_sub = cur_x.new_zeros((len(sel_spans), l_q_max, cur_x.shape[-1]))
    for idx_h, (b_r, s0, s1) in enumerate(sel_spans):
        ln_d = int(s1 - s0)
        if ln_d > 0:
            x_sub[idx_h, :ln_d] = cur_x[b_r, s0:s1]
    delta_sub = cross_layer(
        x_sub,
        hom_kv,
        hom_tok_valid,
        k_hom=k_hom,
        l_hom=l_hom,
        cos=cos,
        sin=sin,
        all_hom_valid=all_hom_valid,
    ).to(dtype=cur_x.dtype)
    delta_full = torch.zeros_like(cur_x)
    for idx_h, (b_r, s0, s1) in enumerate(sel_spans):
        ln_d = int(s1 - s0)
        if ln_d > 0:
            delta_full[b_r, s0:s1] = delta_sub[idx_h, :ln_d]
    return cur_x + delta_full


@dataclass
class ArenaForwardOutput:
    """Unified forward pass outputs across all Pan-Modal Arena architectures."""

    aa_logits: torch.Tensor  # [B, L, 20] float32 marginal/direct AA20 logits
    h_final: torch.Tensor  # [B, L, d_model] post-norm_f trunk representations
    h_mid: torch.Tensor | None = None  # [B, L, d_model] post-mid_norm bifurcated mid-trunk representations
    compound_logits_400: torch.Tensor | None = None  # [B, L, 400] for sota_prosst_saprot
    z1_logits: torch.Tensor | None = None  # [B, L, 20] for sota_dplm2_esm3
    moe_aux_loss: torch.Tensor | None = None  # scalar tensor for sota_aido_moe
    has_gt_3d: torch.Tensor | None = None  # [B, L] bool
    active_3d_input: torch.Tensor | None = None  # [B, L] bool
    depth_taps: list[tuple[str, torch.Tensor]] = field(default_factory=list)


class PanModalArenaModel(nn.Module):
    """Unified module instantiating any of the 5 SOTA Gatekeepers or 5 Novel ISD Candidates."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, spec: ArenaModelSpec | str, *, scale_tier: str = "35m") -> None:
        super().__init__()
        if isinstance(spec, str):
            spec = solve_arena_scale(spec, scale_tier)
        self.spec = spec
        d = spec.d_model
        fam = spec.arch_family

        cos, sin = precompute_rope_cos_sin(spec.max_seq_len, spec.head_dim, base=spec.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # 1. Input token / compound embeddings
        if fam == "sota_prosst_saprot":
            self.compound_emb: nn.Embedding | None = nn.Embedding(PROSST_COMPOUND_VOCAB_SIZE, d)
            self.tok_emb: nn.Embedding | None = None
            self.z1_emb: nn.Embedding | None = None
            self.prosst_pair_bias: ProSSTRelZPairBias | None = ProSSTRelZPairBias(spec.n_heads)
            nn.init.normal_(self.compound_emb.weight, mean=0.0, std=0.02)
        elif fam == "sota_dplm2_esm3":
            self.compound_emb = None
            self.tok_emb = nn.Embedding(SEQ_INPUT_VOCAB_SIZE, d)
            self.z1_emb = nn.Embedding(Z_INPUT_VOCAB_SIZE, d)
            self.prosst_pair_bias = None
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.z1_emb.weight, mean=0.0, std=0.02)
        else:
            self.compound_emb = None
            self.tok_emb = nn.Embedding(SEQ_INPUT_VOCAB_SIZE, d)
            self.z1_emb = None
            self.prosst_pair_bias = None
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        # 2. SE(3) Continuous Reader (Flash-2 Spatial-KNN Reader or legacy SE3ContinuousReader)
        if spec.uses_flash_se3_knn:
            self.se3_reader: SE3FlashKNNReader | SE3ContinuousReader | None = SE3FlashKNNReader(
                d_model=d,
                d_knn=spec.knn_hidden_dim,
                norm_eps=spec.norm_eps,
                bifurcated_mode=(
                    spec.is_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate
                ),
            )
        elif spec.is_isd_candidate:
            pair_heads = (spec.n_heads // 2) if spec.uses_diff_attn else spec.n_heads
            self.se3_reader = SE3ContinuousReader(
                d_model=d,
                pair_heads=pair_heads,
                p_chain_drop=spec.p_chain_struct_drop,
                p_res_drop=spec.p_res_struct_drop,
                norm_eps=spec.norm_eps,
                zero_gated_tristate=spec.uses_zero_gated_tristate_se3,
            )
        else:
            self.se3_reader = None

        # 3. Transformer blocks + Optional Zero-Overhead Mid-Layer Skip Highway & Bifurcated Mid-Norm
        self.blocks = nn.ModuleList(
            [ArenaTransformerBlock(spec, layer_idx=idx) for idx in range(spec.n_layers)]
        )
        self.norm_f = RMSNorm(d, eps=spec.norm_eps)
        self.mid_norm: RMSNorm | None = (
            RMSNorm(d, eps=spec.norm_eps)
            if (spec.is_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate)
            else None
        )
        highway_init = 0.15 if spec.is_bifurcated_flash2_isd_candidate else 0.20
        self.mid_highway_gate: nn.Parameter | None = (
            nn.Parameter(torch.full((d,), highway_init, dtype=torch.float32))
            if spec.uses_mid_highway
            else None
        )

        # 4. Profluent E1, Flash-2 Trimodal, & Champion Fusion interleaved cross-homolog modules
        if fam == "sota_profluent_e1" or spec.uses_flash_cross_homolog:
            self.homolog_ctx: HomologContextualizer | None = HomologContextualizer(spec)
            x_layers = (
                resolve_champion_cross_homolog_layers(spec.n_layers)
                if spec.is_champion_fusion_isd_candidate
                else resolve_cross_homolog_layers(spec.n_layers)
            )
            self._xattn_layer_map: dict[int, int] = {l_idx: slot for slot, l_idx in enumerate(x_layers)}
            self.cross_homolog_layers: nn.ModuleList | None = nn.ModuleList(
                [
                    CrossHomologAttention(
                        d,
                        spec.n_heads,
                        norm_eps=spec.norm_eps,
                        balanced_fan_in_init=(
                            spec.is_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate
                        ),
                    )
                    for _ in x_layers
                ]
            )
        else:
            self.homolog_ctx = None
            self._xattn_layer_map = {}
            self.cross_homolog_layers = None

        # 5. Champion 4-Block FP32 AttnRes OR BF16 Selective Looped Mid-Core (Flash-2) OR Legacy Looped-k2
        if spec.uses_champion_block_attnres:
            self.stem_layers = 0
            self.core_layers = spec.n_layers
            self.readout_layers = 0
            self.loop_step_emb: nn.Parameter | None = None
            self.loop_pass_scale: nn.Parameter | None = None
            self.loop_gates: nn.Parameter | None = None
            n_mb = len(resolve_champion_macro_block_ends(spec.n_layers))
            self.attnres_queries: nn.Parameter | None = nn.Parameter(
                torch.zeros((n_mb, d), dtype=torch.float32)
            )
            init_ar_gates = torch.full((n_mb, d), 0.05, dtype=torch.float32)
            init_ar_gates[-1].fill_(0.15)
            self.attnres_gates: nn.Parameter | None = nn.Parameter(init_ar_gates)
        elif spec.uses_flash_looped_core:
            stem_l, core_l, read_l = resolve_flash_looped_partition(spec.n_layers)
            self.stem_layers = stem_l
            self.core_layers = core_l
            self.readout_layers = read_l
            self.loop_step_emb = nn.Parameter(
                torch.zeros((spec.k_loop, d), dtype=torch.float32)
            )
            init_pass_scale = torch.ones((spec.k_loop, core_l), dtype=torch.float32)
            if spec.k_loop > 1:
                init_pass_scale[1:].fill_(0.5)
            self.loop_pass_scale = nn.Parameter(init_pass_scale)
            self.loop_gates = None
            self.attnres_queries = None
            self.attnres_gates = None
        elif spec.uses_looped:
            stem_l, core_l, read_l = resolve_looped_partition(spec.n_layers)
            self.stem_layers = stem_l
            self.core_layers = core_l
            self.readout_layers = read_l
            self.loop_step_emb = nn.Parameter(
                torch.zeros((spec.k_loop, d), dtype=torch.float32)
            )
            self.loop_pass_scale = None
            self.loop_gates = nn.Parameter(
                torch.zeros((spec.k_loop, core_l), dtype=torch.float32)
            )
            n_exec_sub = (
                2 * (stem_l + spec.k_loop * core_l + read_l)
                + (1 if spec.uses_engram else 0)
                + (1 if spec.uses_homolog_injector else 0)
            )
            self.attnres_queries = nn.Parameter(
                torch.zeros((n_exec_sub + 1, d), dtype=torch.float32)
            )
            self.attnres_gates = None
        else:
            self.stem_layers = 0
            self.core_layers = spec.n_layers
            self.readout_layers = 0
            self.loop_step_emb = None
            self.loop_pass_scale = None
            self.loop_gates = None
            self.attnres_queries = None
            self.attnres_gates = None

        self.compact_engram: CompactSwiGLUEngram | None = (
            CompactSwiGLUEngram(spec) if spec.uses_engram else None
        )
        self.iter_pair_refiner: IterativePairBiasRefiner | None = (
            IterativePairBiasRefiner(d, spec.n_heads // 2, norm_eps=spec.norm_eps)
            if spec.uses_iter_pair_update
            else None
        )
        self.homolog_injector: GatedCrossHomologSummaryInjector | None = (
            GatedCrossHomologSummaryInjector(spec)
            if spec.uses_homolog_injector
            else None
        )

        # 6. Output heads
        out_std = 0.02 / math.sqrt(float(d))
        if fam == "sota_prosst_saprot":
            self.compound_head: nn.Linear | None = nn.Linear(d, PROSST_OUTPUT_VOCAB_SIZE, bias=False)
            self.lm_head: nn.Linear | None = None
            self.z1_head: nn.Linear | None = None
            nn.init.normal_(self.compound_head.weight, mean=0.0, std=out_std)
        elif fam == "sota_dplm2_esm3":
            self.compound_head = None
            self.lm_head = nn.Linear(d, VOCAB_AA, bias=False)
            self.z1_head = nn.Linear(d, Z_VOCAB_SIZE, bias=False)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=out_std)
            nn.init.normal_(self.z1_head.weight, mean=0.0, std=out_std)
        else:
            self.compound_head = None
            self.lm_head = nn.Linear(d, VOCAB_AA, bias=False)
            self.z1_head = None
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=out_std)

        if spec.is_isd_candidate:
            if not spec.has_flow_head:
                self.flow_head: SE3FlashFlowHead | SE3RectifiedFlowHead | SE3FlowFormerHead | None = None
            elif spec.uses_flash_flow_head:
                self.flow_head = SE3FlashFlowHead(
                    d,
                    spec.flow_hidden_dim,
                    n_heads=FLOW_FORMER_HEADS,
                    max_seq_len=spec.max_seq_len,
                    rope_base=spec.rope_base,
                    norm_eps=spec.norm_eps,
                    n_blocks=(1 if spec.is_bifurcated_flash2_isd_candidate else 2),
                    dropout=(0.10 if spec.is_bifurcated_flash2_isd_candidate else 0.0),
                )
            elif spec.uses_flowformer_head:
                self.flow_head = SE3FlowFormerHead(
                    d,
                    spec.flow_hidden_dim,
                    n_heads=FLOW_FORMER_HEADS,
                    max_seq_len=spec.max_seq_len,
                    rope_base=spec.rope_base,
                    norm_eps=spec.norm_eps,
                )
            else:
                self.flow_head = SE3RectifiedFlowHead(
                    d, spec.flow_hidden_dim, norm_eps=spec.norm_eps
                )
            self.aux_head: BiophysicalAuxHead | None = BiophysicalAuxHead(
                d, spec.aux_hidden_dim, norm_eps=spec.norm_eps
            )
            if spec.is_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate:
                self.final_burial_head: nn.Linear | None = nn.Linear(d, AUX_BURIAL_DIM, bias=True)
                nn.init.normal_(self.final_burial_head.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.final_burial_head.bias)
            else:
                self.final_burial_head = None
        else:
            self.flow_head = None
            self.aux_head = None
            self.final_burial_head = None

        # Precompute conditional-module parameters once so DDP zero-touch never scans 35M trunk tensors
        cond_params: list[nn.Parameter] = []
        for c_mod in (
            self.se3_reader,
            self.mid_norm,
            self.flow_head,
            self.aux_head,
            self.final_burial_head,
            self.homolog_ctx,
            self.cross_homolog_layers,
            self.homolog_injector,
            self.prosst_pair_bias,
            self.z1_emb,
            self.z1_head,
            self.compound_head,
        ):
            if c_mod is not None:
                for p in c_mod.parameters():
                    if p.requires_grad:
                        cond_params.append(p)
        self._ddp_conditional_params: tuple[nn.Parameter, ...] = tuple(cond_params)

    def get_aux_conditioning(self, out: ArenaForwardOutput) -> torch.Tensor:
        """Return mid-trunk `out.h_mid` for bifurcated Flash-2 & Champion Fusion candidates, else `out.h_final`."""
        if (
            self.spec.is_bifurcated_flash2_isd_candidate
            or self.spec.is_champion_fusion_isd_candidate
        ) and out.h_mid is not None:
            return out.h_mid
        return out.h_final

    @torch.no_grad()
    def step_moe_router_biases(self, *, sync_ddp: bool = True) -> None:
        """No-op under explicit FP32 softmax z-loss + load-balancing loss; updates `router_bias` only if present."""
        if not self.spec.uses_aux_loss_free_moe or len(self.blocks) == 0:
            return
        dev = next(self.parameters()).device
        n_exp = int(self.spec.moe_n_experts)
        rows: list[torch.Tensor] = []
        for blk in self.blocks:
            acc = getattr(blk.ffn, "_accum_counts", None)
            if hasattr(blk.ffn, "_accum_counts"):
                blk.ffn._accum_counts = None  # type: ignore[union-attr]
            if acc is None:
                rows.append(torch.zeros(n_exp, dtype=torch.float64, device=dev))
            else:
                rows.append(acc.to(device=dev, dtype=torch.float64))
        stacked = torch.stack(rows, dim=0)
        if sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
        target = 1.0 / float(max(1, n_exp))
        for l_idx, blk in enumerate(self.blocks):
            rb = getattr(blk.ffn, "router_bias", None)
            if rb is None:
                continue
            row = stacked[l_idx]
            row_sum = float(row.sum().item())
            if row_sum <= 0.0:
                continue
            fracs = (row / row_sum).to(dtype=torch.float32)
            rate = float(getattr(blk.ffn, "bias_update_rate", 1.0e-3))
            delta = torch.sign(torch.full_like(fracs, target) - fracs) * rate
            rb.add_(delta.to(device=rb.device, dtype=rb.dtype))
            rb.sub_(rb.mean())
            rb.clamp_(-0.25, 0.25)

    def get_flow_conditioning(
        self,
        out: ArenaForwardOutput,
        *,
        for_training: bool = False,
        trunk_grad_alpha: float = 0.05,
    ) -> torch.Tensor:
        """Return consistent `h_mid` conditioning for CD finalists (`0.5*(h_mid+h_final)` for R3, `h_final` legacy)."""
        if self.spec.is_cd_bifurcated_flash2_isd_candidate and out.h_mid is not None:
            if for_training:
                alpha = max(0.0, min(1.0, float(trunk_grad_alpha)))
                if alpha <= 0.0:
                    return out.h_mid.detach()
                return alpha * out.h_mid + (1.0 - alpha) * out.h_mid.detach()
            return out.h_mid
        if self.spec.is_bifurcated_flash2_isd_candidate and out.h_mid is not None:
            if for_training:
                return 0.05 * out.h_mid + 0.45 * out.h_mid.detach() + 0.50 * out.h_final.detach()
            return 0.50 * (out.h_mid + out.h_final)
        return out.h_final

    def _ensure_rope_length(self, needed_len: int, device: torch.device) -> None:
        if needed_len > int(self.rope_cos.shape[2]) or self.rope_cos.device != device:
            new_len = max(needed_len, int(self.spec.max_seq_len))
            cos, sin = precompute_rope_cos_sin(
                new_len, self.spec.head_dim, base=self.spec.rope_base, device=device
            )
            self.rope_cos = cos
            self.rope_sin = sin

    def _compose_sdpa_bias(
        self,
        valid_mask: torch.Tensor,
        pair_bias: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        all_valid = bool(valid_mask.all().item())
        if pair_bias is None and all_valid:
            return None
        bsz, seq_len = valid_mask.shape
        if pair_bias is None:
            pad_bias = torch.zeros((bsz, 1, 1, seq_len), dtype=dtype, device=valid_mask.device)
            pad_bias.masked_fill_(~valid_mask[:, None, None, :], -1.0e4)
            return pad_bias
        pb = pair_bias.to(dtype=dtype)
        if all_valid:
            return pb
        pad_bias = torch.zeros((bsz, 1, 1, seq_len), dtype=dtype, device=valid_mask.device)
        pad_bias.masked_fill_(~valid_mask[:, None, None, :], -1.0e4)
        return pb + pad_bias

    def _resolve_homolog_mask(
        self,
        homolog_ids: torch.Tensor | None,
        homolog_valid: torch.Tensor | None,
        *,
        device: torch.device,
    ) -> torch.Tensor | None:
        if homolog_ids is None:
            return None
        bsz, k_hom, _ = homolog_ids.shape
        hv = (
            homolog_valid.to(device=device, dtype=torch.bool)
            if homolog_valid is not None
            else torch.ones((bsz, k_hom), dtype=torch.bool, device=device)
        )
        if self.training and self.spec.p_homolog_drop > 0.0:
            if self.spec.is_legacy_r2_isd_candidate:
                # Legacy per-row Variable-K dropout
                max_k = max(1, min(int(k_hom), int(self.spec.max_homologs)))
                use_hom = torch.rand((bsz,), device=device) >= float(self.spec.p_homolog_drop)
                k_pos = torch.randint(1, max_k + 1, (bsz,), device=device)
                k_keep = torch.where(use_hom, k_pos, torch.zeros_like(k_pos))
                slot_idx = torch.arange(k_hom, device=device).unsqueeze(0)
                hv = hv & (slot_idx < k_keep.unsqueeze(1))
            else:
                keep_pack = torch.rand((bsz, 1), device=device) >= self.spec.p_homolog_drop
                hv = hv & keep_pack
        return hv

    def _resolve_discrete_z1_input(
        self,
        z1_ids: torch.Tensor | None,
        valid_mask: torch.Tensor,
        struct_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Prepare discrete `Z_1` tokens (`0..19` or `<MASK_Z>=20`) with 40% chain-level drop in training."""
        bsz, seq_len = valid_mask.shape
        dev = valid_mask.device
        if z1_ids is None:
            return torch.full((bsz, seq_len), MASK_Z_ID, dtype=torch.long, device=dev)

        z = z1_ids.to(device=dev, dtype=torch.long)
        valid_z = valid_mask & (z >= 0) & (z < Z_VOCAB_SIZE)
        if struct_mask is not None:
            sm = struct_mask.to(device=dev, dtype=torch.bool)
            if sm.ndim == 1:
                sm = sm.unsqueeze(1).expand(bsz, seq_len)
            keep = valid_z & sm
        elif self.training:
            keep_chain = torch.rand((bsz, 1), device=dev) >= self.spec.p_chain_struct_drop
            keep = valid_z & keep_chain
        else:
            keep = valid_z

        z_out = torch.where(keep, z, torch.full_like(z, MASK_Z_ID))
        z_out = torch.where(valid_mask, z_out, torch.full_like(z_out, PAD_Z_ID))
        return z_out

    def forward(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        coords_xyz: torch.Tensor | None = None,
        coords_ncaco: torch.Tensor | None = None,
        local_geom: torch.Tensor | None = None,
        z1_ids: torch.Tensor | None = None,
        struct_mask: torch.Tensor | None = None,
        homolog_ids: torch.Tensor | None = None,
        homolog_valid: torch.Tensor | None = None,
        homolog_pre_sampled: bool = False,
        record_depth_taps: bool = False,
        doc_ids: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
        doc_spans: Sequence[tuple[int, int, int]] | None = None,
    ) -> ArenaForwardOutput:
        """Unified forward pass supporting Pure-Seq, 3D-Cond, Homolog-Cond, Joint, and Packed Document Isolation."""
        bsz, seq_len = input_ids.shape
        dev = input_ids.device
        v_mask = (
            valid_mask.to(device=dev, dtype=torch.bool)
            if valid_mask is not None
            else (input_ids != PAD_AA_ID)
        )
        eff_doc_ids: torch.Tensor | None = None
        eff_doc_spans: list[tuple[int, int, int]] | None = None
        eff_pos_ids: torch.Tensor | None = None
        if doc_ids is not None:
            eff_doc_ids = doc_ids.to(device=dev, dtype=torch.long)
            v_mask = v_mask & (eff_doc_ids >= 0)
            eff_doc_spans = (
                [(int(b_r), int(s0), int(s1)) for (b_r, s0, s1) in doc_spans]
                if doc_spans is not None
                else extract_doc_spans_from_doc_ids(eff_doc_ids)
            )
            eff_pos_ids = (
                pos_ids.to(device=dev, dtype=torch.long)
                if pos_ids is not None
                else derive_pos_ids_from_doc_spans(eff_doc_ids, eff_doc_spans)
            )
        elif pos_ids is not None:
            eff_pos_ids = pos_ids.to(device=dev, dtype=torch.long)

        max_doc_len = (
            max((int(s1 - s0) for (_, s0, s1) in eff_doc_spans), default=0)
            if eff_doc_spans is not None
            else 0
        )
        max_len_needed = max(
            seq_len,
            max_doc_len,
            int(homolog_ids.shape[2]) if homolog_ids is not None else 0,
        )
        self._ensure_rope_length(max_len_needed, dev)

        fam = self.spec.arch_family
        pair_bias: torch.Tensor | None = None
        knn_pack: SpatialKNNPack | None = None
        has_gt_3d: torch.Tensor | None = None
        active_3d: torch.Tensor | None = None

        # Normalize sequence token IDs (`ALT_MASK_AA_ID=21` -> `MASK_AA_ID=20`)
        seq_tok = torch.where(
            input_ids == ALT_MASK_AA_ID,
            torch.full_like(input_ids, MASK_AA_ID),
            input_ids,
        ).clamp(0, SEQ_INPUT_VOCAB_SIZE - 1)

        if fam == "sota_prosst_saprot":
            assert self.compound_emb is not None and self.prosst_pair_bias is not None
            z_in = self._resolve_discrete_z1_input(z1_ids, v_mask, struct_mask)
            aa_21 = seq_tok.clamp(0, 20)
            z_21 = z_in.clamp(0, 20)
            comp_ids = torch.where(
                v_mask,
                aa_21 * 21 + z_21,
                torch.full_like(seq_tok, PROSST_PAD_ID),
            )
            x = self.compound_emb(comp_ids)
            pair_bias = self.prosst_pair_bias(z_in, v_mask, target_dtype=x.dtype)
        elif fam == "sota_dplm2_esm3":
            assert self.tok_emb is not None and self.z1_emb is not None
            z_in = self._resolve_discrete_z1_input(z1_ids, v_mask, struct_mask)
            x = self.tok_emb(seq_tok) + self.z1_emb(z_in)
        elif self.spec.is_flash2_isd_candidate or self.spec.is_champion_fusion_isd_candidate:
            assert self.tok_emb is not None and isinstance(self.se3_reader, SE3FlashKNNReader)
            x = self.tok_emb(seq_tok)
            node_3d, knn_pack, has_gt_3d, active_3d = self.se3_reader(
                valid_mask=v_mask,
                coords_xyz=coords_xyz,
                coords_ncaco=coords_ncaco,
                local_geom=local_geom,
                struct_mask=struct_mask,
                seq_is_masked=(seq_tok == MASK_AA_ID),
                target_dtype=x.dtype,
                doc_ids=eff_doc_ids,
                doc_spans=eff_doc_spans,
            )
            if node_3d is not None:
                x = x + node_3d
        else:
            assert self.tok_emb is not None
            x = self.tok_emb(seq_tok)
            eff_struct_mask = struct_mask
            coupled_hom_k: torch.Tensor | None = None
            if (
                self.training
                and self.spec.is_legacy_r2_isd_candidate
                and struct_mask is None
                and (coords_xyz is not None or coords_ncaco is not None)
            ):
                strata = (
                    torch.arange(bsz, dtype=torch.float32, device=dev) + torch.rand((bsz,), device=dev)
                ) / float(max(1, bsz))
                u_mode = strata[torch.randperm(bsz, device=dev)]
                u_col = u_mode.unsqueeze(1)
                is_intact_3d = ((u_col >= 0.50) & (u_col < 0.67)) | ((u_col >= 0.90) & (u_col < 0.97))
                is_partial_3d = ((u_col >= 0.67) & (u_col < 0.75)) | (u_col >= 0.97)
                keep_rate_b = 0.35 + 0.50 * torch.rand((bsz, 1), device=dev)
                partial_3d_res = torch.rand((bsz, seq_len), device=dev) < keep_rate_b
                eff_struct_mask = is_intact_3d | (is_partial_3d & partial_3d_res)

                max_k_c = max(1, int(homolog_ids.shape[1]) if homolog_ids is not None else int(self.spec.max_homologs))
                max_k_c = min(max_k_c, int(self.spec.max_homologs))
                k_draw = torch.randint(1, max_k_c + 1, (bsz,), device=dev)
                coupled_hom_k = torch.where(u_mode >= 0.75, k_draw, torch.zeros_like(k_draw))

            if isinstance(self.se3_reader, SE3ContinuousReader):
                node_3d_leg, pair_bias, has_gt_3d, active_3d = self.se3_reader(
                    valid_mask=v_mask,
                    coords_xyz=coords_xyz,
                    coords_ncaco=coords_ncaco,
                    local_geom=local_geom,
                    struct_mask=eff_struct_mask,
                    seq_is_masked=(seq_tok == MASK_AA_ID),
                    target_dtype=x.dtype,
                )
                x = x + node_3d_leg

        # Resolve homolog conditioning tensors (per-document when packed, per-row when unpacked)
        eff_hom_ids = homolog_ids
        eff_hom_valid: torch.Tensor | None = None
        if self.spec.supports_homolog_conditioning and homolog_ids is not None:
            n_hom_units = int(homolog_ids.shape[0])
            if eff_doc_spans is not None and n_hom_units != len(eff_doc_spans):
                raise ValueError(
                    f"Packed homolog_ids batch dim ({n_hom_units}) must equal N_docs ({len(eff_doc_spans)})"
                )
            if self.spec.uses_flash_cross_homolog:
                k_avail = int(homolog_ids.shape[1])
                base_hv = (
                    homolog_valid.to(device=dev, dtype=torch.bool)
                    if homolog_valid is not None
                    else torch.ones((n_hom_units, k_avail), dtype=torch.bool, device=dev)
                )
                if self.spec.is_bifurcated_flash2_isd_candidate or self.spec.is_champion_fusion_isd_candidate:
                    if self.training and (not homolog_pre_sampled) and self.spec.p_homolog_drop > 0.0 and k_avail > 0:
                        max_k = max(1, min(k_avail, int(self.spec.max_homologs)))
                        strata_h = (
                            torch.arange(n_hom_units, dtype=torch.float32, device=dev)
                            + torch.rand((n_hom_units,), device=dev)
                        ) / float(max(1, n_hom_units))
                        u_hom = strata_h[torch.randperm(n_hom_units, device=dev)]
                        use_hom_row = u_hom >= float(self.spec.p_homolog_drop)
                        k_row = torch.randint(1, max_k + 1, (n_hom_units,), device=dev)
                        k_keep_row = torch.where(use_hom_row, k_row, torch.zeros_like(k_row))
                        slot_idx = torch.arange(k_avail, device=dev).unsqueeze(0)
                        eff_hom_valid = base_hv & (slot_idx < k_keep_row.unsqueeze(1))
                    else:
                        eff_hom_valid = base_hv
                elif self.training and (not homolog_pre_sampled) and self.spec.p_homolog_drop > 0.0:
                    use_hom_batch = bool((torch.rand((), device=dev) >= float(self.spec.p_homolog_drop)).item())
                    if use_hom_batch and k_avail > 0:
                        max_k = max(1, min(k_avail, int(self.spec.max_homologs)))
                        k_keep = int(torch.randint(1, max_k + 1, (), device=dev).item())
                        eff_hom_ids = homolog_ids[:, :k_keep, :]
                        eff_hom_valid = base_hv[:, :k_keep]
                    else:
                        eff_hom_ids = None
                        eff_hom_valid = None
                else:
                    eff_hom_valid = base_hv
            elif (
                self.training
                and self.spec.is_legacy_r2_isd_candidate
                and "coupled_hom_k" in locals()
                and coupled_hom_k is not None
            ):
                k_hom_dim = int(homolog_ids.shape[1])
                base_hv = (
                    homolog_valid.to(device=dev, dtype=torch.bool)
                    if homolog_valid is not None
                    else torch.ones((n_hom_units, k_hom_dim), dtype=torch.bool, device=dev)
                )
                slot_ar = torch.arange(k_hom_dim, device=dev).unsqueeze(0)
                eff_hom_valid = base_hv & (slot_ar < coupled_hom_k.unsqueeze(1))
            else:
                eff_hom_valid = self._resolve_homolog_mask(homolog_ids, homolog_valid, device=dev)

        depth_taps: list[tuple[str, torch.Tensor]] = []
        moe_aux_total: torch.Tensor | None = None
        h_mid: torch.Tensor | None = None

        if self.spec.is_champion_fusion_isd_candidate:
            # Champion Fusion: Batched Sparse Top-2 MoE (FP32 z-loss + balance loss) + 4-Block FP32 AttnRes + SE(3) KNN + 2-Layer Homolog
            assert (
                isinstance(self.se3_reader, SE3FlashKNNReader)
                and self.mid_norm is not None
                and self.attnres_queries is not None
                and self.attnres_gates is not None
            )
            sdpa_bias: torch.Tensor | PackedDocumentAttentionMask | None = (
                build_packed_document_attention_mask(eff_doc_ids, pair_bias=None)
                if eff_doc_ids is not None
                else self._compose_sdpa_bias(v_mask, None, x.dtype)
            )

            hom_kv_c: torch.Tensor | None = None
            hom_tok_valid_c: torch.Tensor | None = None
            all_hom_valid_c = False
            sel_hom_c: torch.Tensor | None = None
            sel_spans_c: list[tuple[int, int, int]] | None = None
            l_q_max_c = 0
            if (
                self.spec.uses_flash_cross_homolog
                and self.homolog_ctx is not None
                and self.tok_emb is not None
                and eff_hom_ids is not None
                and eff_hom_valid is not None
                and bool(eff_hom_valid.any().item())
            ):
                n_units_c = int(eff_hom_ids.shape[0])
                unit_has_hom = (eff_hom_valid.unsqueeze(-1) & (eff_hom_ids != PAD_AA_ID)).view(n_units_c, -1).any(dim=1)
                if bool(unit_has_hom.any().item()):
                    if eff_doc_spans is not None:
                        sel_hom_c = torch.nonzero(unit_has_hom, as_tuple=False).squeeze(-1)
                        sel_spans_c = [eff_doc_spans[int(d_i)] for d_i in sel_hom_c.tolist()]
                        l_q_max_c = max((int(s1 - s0) for (_, s0, s1) in sel_spans_c), default=1)
                        hom_kv_c, hom_tok_valid_c, all_hom_valid_c = self.homolog_ctx(
                            self.tok_emb,
                            eff_hom_ids.index_select(0, sel_hom_c),
                            eff_hom_valid.index_select(0, sel_hom_c),
                            self.rope_cos,
                            self.rope_sin,
                        )
                    elif bool(unit_has_hom.all().item()):
                        hom_kv_c, hom_tok_valid_c, all_hom_valid_c = self.homolog_ctx(
                            self.tok_emb, eff_hom_ids, eff_hom_valid, self.rope_cos, self.rope_sin
                        )
                    else:
                        sel_hom_c = torch.nonzero(unit_has_hom, as_tuple=False).squeeze(-1)
                        hom_kv_c, hom_tok_valid_c, all_hom_valid_c = self.homolog_ctx(
                            self.tok_emb,
                            eff_hom_ids.index_select(0, sel_hom_c),
                            eff_hom_valid.index_select(0, sel_hom_c),
                            self.rope_cos,
                            self.rope_sin,
                        )

            def _maybe_run_champ_xattn(cur_x: torch.Tensor, layer_idx: int) -> torch.Tensor:
                if (
                    layer_idx in self._xattn_layer_map
                    and self.cross_homolog_layers is not None
                    and hom_kv_c is not None
                    and hom_tok_valid_c is not None
                    and eff_hom_ids is not None
                ):
                    slot = self._xattn_layer_map[layer_idx]
                    if sel_spans_c is not None:
                        return _run_packed_cross_homolog_layer(
                            cur_x,
                            self.cross_homolog_layers[slot],
                            sel_spans=sel_spans_c,
                            l_q_max=l_q_max_c,
                            hom_kv=hom_kv_c,
                            hom_tok_valid=hom_tok_valid_c,
                            k_hom=int(eff_hom_ids.shape[1]),
                            l_hom=int(eff_hom_ids.shape[2]),
                            cos=self.rope_cos,
                            sin=self.rope_sin,
                            all_hom_valid=all_hom_valid_c,
                        )
                    if sel_hom_c is None:
                        return cur_x + self.cross_homolog_layers[slot](
                            cur_x,
                            hom_kv_c,
                            hom_tok_valid_c,
                            k_hom=int(eff_hom_ids.shape[1]),
                            l_hom=int(eff_hom_ids.shape[2]),
                            cos=self.rope_cos,
                            sin=self.rope_sin,
                            all_hom_valid=all_hom_valid_c,
                        )
                    x_sub = cur_x.index_select(0, sel_hom_c)
                    delta_sub = self.cross_homolog_layers[slot](
                        x_sub,
                        hom_kv_c,
                        hom_tok_valid_c,
                        k_hom=int(eff_hom_ids.shape[1]),
                        l_hom=int(eff_hom_ids.shape[2]),
                        cos=self.rope_cos,
                        sin=self.rope_sin,
                        all_hom_valid=all_hom_valid_c,
                    )
                    return cur_x.index_add(0, sel_hom_c, delta_sub.to(dtype=cur_x.dtype))
                return cur_x

            macro_ends = resolve_champion_macro_block_ends(len(self.blocks))
            end_to_mb = {end_l: mb_i for mb_i, end_l in enumerate(macro_ends)}
            n_mb = len(macro_ends)
            mid_mb = max(0, n_mb // 2 - 1)
            knn_mb_0 = 0
            knn_mb_1 = min(n_mb - 2, 2) if n_mb >= 3 else (1 if n_mb == 2 else 0)

            bank_srcs_c: list[torch.Tensor] = [x.float()]
            bank_keys_c: list[torch.Tensor] = [attnres_key_rmsnorm(x, eps=self.spec.norm_eps)]
            x_mid = x

            for l_idx, blk in enumerate(self.blocks):
                assert isinstance(blk, ArenaTransformerBlock)
                x, blk_aux = blk.forward_standard(
                    x,
                    self.rope_cos,
                    self.rope_sin,
                    v_mask,
                    pos_ids=eff_pos_ids,
                    attn_bias=sdpa_bias,
                )
                if blk_aux is not None:
                    moe_aux_total = blk_aux if moe_aux_total is None else (moe_aux_total + blk_aux)
                x = _maybe_run_champ_xattn(x, l_idx)
                if l_idx in end_to_mb:
                    mb_i = end_to_mb[l_idx]
                    if mb_i == 0 and self.compact_engram is not None:
                        x = x + self.compact_engram(x, seq_tok, v_mask, doc_ids=eff_doc_ids)
                    if knn_pack is not None:
                        if mb_i == knn_mb_0:
                            x = x + self.se3_reader.apply_knn_layer(0, x, knn_pack)
                        elif mb_i == knn_mb_1 and knn_mb_1 != knn_mb_0:
                            x = x + self.se3_reader.apply_knn_layer(1, x, knn_pack)
                    h_depth, _ = attnres_depth_aggregate(
                        self.attnres_queries[mb_i],
                        bank_srcs_c,
                        bank_keys_c,
                    )
                    x = x + (self.attnres_gates[mb_i].float() * h_depth.float()).to(dtype=x.dtype)
                    if mb_i < n_mb - 1:
                        bank_srcs_c.append(x.float())
                        bank_keys_c.append(attnres_key_rmsnorm(x, eps=self.spec.norm_eps))
                    if mb_i == mid_mb:
                        x_mid = x
                    if record_depth_taps:
                        if mb_i == 0:
                            depth_taps.append(("stem", x))
                        elif mb_i == 1:
                            depth_taps.append(("loop1", x))
                        elif mb_i == 2:
                            depth_taps.append(("loop2", x))

            h_mid = self.mid_norm(x_mid)
            h_final = self.norm_f(x)
            if record_depth_taps:
                existing = {name for name, _ in depth_taps}
                for req_name in ("stem", "loop1", "loop2"):
                    if req_name not in existing:
                        depth_taps.append((req_name, x))
                depth_taps.append(("final", h_final))

        elif self.spec.is_flash2_isd_candidate:
            # 100% Native BF16 FlashAttention-2 (`sdpa_bias is None` on unpadded batches!) + Mid-Highway
            assert isinstance(self.se3_reader, SE3FlashKNNReader) and self.mid_highway_gate is not None
            sdpa_bias = (
                build_packed_document_attention_mask(eff_doc_ids, pair_bias=None)
                if eff_doc_ids is not None
                else self._compose_sdpa_bias(v_mask, None, x.dtype)
            )

            hom_kv: torch.Tensor | None = None
            hom_tok_valid: torch.Tensor | None = None
            all_hom_valid = False
            sel_hom: torch.Tensor | None = None
            sel_spans_f: list[tuple[int, int, int]] | None = None
            l_q_max_f = 0
            if (
                self.spec.uses_flash_cross_homolog
                and self.homolog_ctx is not None
                and self.tok_emb is not None
                and eff_hom_ids is not None
                and eff_hom_valid is not None
                and bool(eff_hom_valid.any().item())
            ):
                n_units_f = int(eff_hom_ids.shape[0])
                unit_has_hom_f = (
                    (eff_hom_valid.unsqueeze(-1) & (eff_hom_ids != PAD_AA_ID)).view(n_units_f, -1).any(dim=1)
                )
                if bool(unit_has_hom_f.any().item()):
                    if eff_doc_spans is not None:
                        sel_hom = torch.nonzero(unit_has_hom_f, as_tuple=False).squeeze(-1)
                        sel_spans_f = [eff_doc_spans[int(d_i)] for d_i in sel_hom.tolist()]
                        l_q_max_f = max((int(s1 - s0) for (_, s0, s1) in sel_spans_f), default=1)
                        hom_kv, hom_tok_valid, all_hom_valid = self.homolog_ctx(
                            self.tok_emb,
                            eff_hom_ids.index_select(0, sel_hom),
                            eff_hom_valid.index_select(0, sel_hom),
                            self.rope_cos,
                            self.rope_sin,
                        )
                    elif bool(unit_has_hom_f.all().item()):
                        hom_kv, hom_tok_valid, all_hom_valid = self.homolog_ctx(
                            self.tok_emb, eff_hom_ids, eff_hom_valid, self.rope_cos, self.rope_sin
                        )
                    else:
                        sel_hom = torch.nonzero(unit_has_hom_f, as_tuple=False).squeeze(-1)
                        hom_kv, hom_tok_valid, all_hom_valid = self.homolog_ctx(
                            self.tok_emb,
                            eff_hom_ids.index_select(0, sel_hom),
                            eff_hom_valid.index_select(0, sel_hom),
                            self.rope_cos,
                            self.rope_sin,
                        )

            def _maybe_run_flash_xattn(cur_x: torch.Tensor, layer_idx: int) -> torch.Tensor:
                if (
                    layer_idx in self._xattn_layer_map
                    and self.cross_homolog_layers is not None
                    and hom_kv is not None
                    and hom_tok_valid is not None
                    and eff_hom_ids is not None
                ):
                    slot = self._xattn_layer_map[layer_idx]
                    if sel_spans_f is not None:
                        return _run_packed_cross_homolog_layer(
                            cur_x,
                            self.cross_homolog_layers[slot],
                            sel_spans=sel_spans_f,
                            l_q_max=l_q_max_f,
                            hom_kv=hom_kv,
                            hom_tok_valid=hom_tok_valid,
                            k_hom=int(eff_hom_ids.shape[1]),
                            l_hom=int(eff_hom_ids.shape[2]),
                            cos=self.rope_cos,
                            sin=self.rope_sin,
                            all_hom_valid=all_hom_valid,
                        )
                    if sel_hom is None:
                        return cur_x + self.cross_homolog_layers[slot](
                            cur_x,
                            hom_kv,
                            hom_tok_valid,
                            k_hom=int(eff_hom_ids.shape[1]),
                            l_hom=int(eff_hom_ids.shape[2]),
                            cos=self.rope_cos,
                            sin=self.rope_sin,
                            all_hom_valid=all_hom_valid,
                        )
                    x_sub = cur_x.index_select(0, sel_hom)
                    delta_sub = self.cross_homolog_layers[slot](
                        x_sub,
                        hom_kv,
                        hom_tok_valid,
                        k_hom=int(eff_hom_ids.shape[1]),
                        l_hom=int(eff_hom_ids.shape[2]),
                        cos=self.rope_cos,
                        sin=self.rope_sin,
                        all_hom_valid=all_hom_valid,
                    )
                    return cur_x.index_add(0, sel_hom, delta_sub.to(dtype=cur_x.dtype))
                return cur_x

            if not self.spec.uses_flash_looped_core:
                # Minimalist Dense FlashAttention-2 + Spatial-KNN-12 + Mid-Highway (`Cand-F1` & `Cand-F3`)
                n_l = len(self.blocks)
                knn_idx_0 = max(0, n_l // 3 - 1)
                knn_idx_1 = max(knn_idx_0 + 1, (2 * n_l) // 3 - 1) if n_l >= 2 else 0
                mid_idx = max(0, n_l // 2 - 1)
                tap_points = {
                    max(0, n_l // 4 - 1): "stem",
                    mid_idx: "loop1",
                    max(0, (3 * n_l) // 4 - 1): "loop2",
                }
                x_mid = x
                for l_idx, blk in enumerate(self.blocks):
                    assert isinstance(blk, ArenaTransformerBlock)
                    x, _ = blk.forward_standard(
                        x,
                        self.rope_cos,
                        self.rope_sin,
                        v_mask,
                        pos_ids=eff_pos_ids,
                        attn_bias=sdpa_bias,
                    )
                    if knn_pack is not None:
                        if l_idx == knn_idx_0:
                            x = x + self.se3_reader.apply_knn_layer(0, x, knn_pack)
                        elif l_idx == knn_idx_1:
                            x = x + self.se3_reader.apply_knn_layer(1, x, knn_pack)
                    x = _maybe_run_flash_xattn(x, l_idx)
                    if l_idx == mid_idx:
                        x_mid = x
                    if record_depth_taps and l_idx in tap_points:
                        depth_taps.append((tap_points[l_idx], x))
            else:
                # Occam's-Razor BF16 Selective Looped Mid-Core + Compact Engram + Mid-Highway (`Cand-F2` & `Cand-F4`)
                assert self.loop_step_emb is not None and self.loop_pass_scale is not None
                # Stage 1: Stem + Compact 3,4,5-mer Engram + Spatial-KNN MP 0
                for s_i in range(self.stem_layers):
                    blk = self.blocks[s_i]
                    assert isinstance(blk, ArenaTransformerBlock)
                    x, _ = blk.forward_standard(
                        x,
                        self.rope_cos,
                        self.rope_sin,
                        v_mask,
                        pos_ids=eff_pos_ids,
                        attn_bias=sdpa_bias,
                    )
                    x = _maybe_run_flash_xattn(x, s_i)
                if self.compact_engram is not None:
                    x = x + self.compact_engram(x, seq_tok, v_mask, doc_ids=eff_doc_ids)
                if knn_pack is not None:
                    x = x + self.se3_reader.apply_knn_layer(0, x, knn_pack)
                if record_depth_taps:
                    depth_taps.append(("stem", x))

                # Stage 2: Selective BF16 Looped Mid-Core (`k_loop` passes, zero Block-AttnRes!)
                x_mid = x
                k_lp = int(self.spec.k_loop)
                for pass_idx in range(k_lp):
                    x = x + self.loop_step_emb[pass_idx].to(dtype=x.dtype).view(1, 1, -1)
                    for c_off in range(self.core_layers):
                        l_idx = self.stem_layers + c_off
                        blk = self.blocks[l_idx]
                        assert isinstance(blk, ArenaTransformerBlock)
                        sc = self.loop_pass_scale[pass_idx, c_off].to(dtype=x.dtype)
                        x = x + sc * blk.attn(
                            x,
                            self.rope_cos,
                            self.rope_sin,
                            pos_ids=eff_pos_ids,
                            attn_bias=sdpa_bias,
                        )
                        x = x + sc * blk.ffn(x)
                        if pass_idx == 0:
                            x = _maybe_run_flash_xattn(x, l_idx)
                    if pass_idx == 0:
                        x_mid = x
                    if record_depth_taps:
                        tap_lbl = "loop1" if pass_idx == 0 else f"loop{pass_idx + 1}"
                        depth_taps.append((tap_lbl, x))

                if knn_pack is not None:
                    x = x + self.se3_reader.apply_knn_layer(1, x, knn_pack)

                # Stage 3: Readout blocks
                read_start = self.stem_layers + self.core_layers
                for r_off in range(self.readout_layers):
                    l_idx = read_start + r_off
                    blk = self.blocks[l_idx]
                    assert isinstance(blk, ArenaTransformerBlock)
                    x, _ = blk.forward_standard(
                        x,
                        self.rope_cos,
                        self.rope_sin,
                        v_mask,
                        pos_ids=eff_pos_ids,
                        attn_bias=sdpa_bias,
                    )
                    x = _maybe_run_flash_xattn(x, l_idx)

            h_mid = self.mid_norm(x_mid) if self.mid_norm is not None else None
            h_final = self.norm_f(x + self.mid_highway_gate.to(dtype=x.dtype) * x_mid)
            if record_depth_taps:
                existing = {name for name, _ in depth_taps}
                for req_name in ("stem", "loop1", "loop2"):
                    if req_name not in existing:
                        depth_taps.append((req_name, x))
                depth_taps.append(("final", h_final))

        elif not self.spec.uses_looped:
            # Non-looped forward path (all 5 SOTA Gatekeepers + legacy ISD Cand A)
            hom_kv = None
            hom_tok_valid = None
            all_hom_valid = False
            sel_spans_e1: list[tuple[int, int, int]] | None = None
            l_q_max_e1 = 0
            if (
                fam == "sota_profluent_e1"
                and self.homolog_ctx is not None
                and self.tok_emb is not None
                and homolog_ids is not None
                and eff_hom_valid is not None
                and bool(eff_hom_valid.any().item())
            ):
                if eff_doc_spans is not None:
                    n_u_e1 = int(homolog_ids.shape[0])
                    has_h_e1 = (eff_hom_valid.unsqueeze(-1) & (homolog_ids != PAD_AA_ID)).view(n_u_e1, -1).any(dim=1)
                    if bool(has_h_e1.any().item()):
                        sel_e1 = torch.nonzero(has_h_e1, as_tuple=False).squeeze(-1)
                        sel_spans_e1 = [eff_doc_spans[int(d_i)] for d_i in sel_e1.tolist()]
                        l_q_max_e1 = max((int(s1 - s0) for (_, s0, s1) in sel_spans_e1), default=1)
                        hom_kv, hom_tok_valid, all_hom_valid = self.homolog_ctx(
                            self.tok_emb,
                            homolog_ids.index_select(0, sel_e1),
                            eff_hom_valid.index_select(0, sel_e1),
                            self.rope_cos,
                            self.rope_sin,
                        )
                else:
                    hom_kv, hom_tok_valid, all_hom_valid = self.homolog_ctx(
                        self.tok_emb, homolog_ids, eff_hom_valid, self.rope_cos, self.rope_sin
                    )

            sdpa_bias = (
                build_packed_document_attention_mask(eff_doc_ids, pair_bias=pair_bias)
                if eff_doc_ids is not None
                else self._compose_sdpa_bias(v_mask, pair_bias, x.dtype)
            )
            n_l = len(self.blocks)
            tap_points = {
                max(0, n_l // 4 - 1): "stem",
                max(0, n_l // 2 - 1): "loop1",
                max(0, (3 * n_l) // 4 - 1): "loop2",
            }

            for l_idx, blk in enumerate(self.blocks):
                assert isinstance(blk, ArenaTransformerBlock)
                x, blk_aux = blk.forward_standard(
                    x,
                    self.rope_cos,
                    self.rope_sin,
                    v_mask,
                    pos_ids=eff_pos_ids,
                    attn_bias=sdpa_bias,
                )
                if self.spec.uses_moe and blk_aux is not None:
                    moe_aux_total = blk_aux if moe_aux_total is None else (moe_aux_total + blk_aux)
                if (
                    fam == "sota_profluent_e1"
                    and l_idx in self._xattn_layer_map
                    and self.cross_homolog_layers is not None
                    and hom_kv is not None
                    and hom_tok_valid is not None
                    and homolog_ids is not None
                ):
                    slot = self._xattn_layer_map[l_idx]
                    if sel_spans_e1 is not None:
                        x = _run_packed_cross_homolog_layer(
                            x,
                            self.cross_homolog_layers[slot],
                            sel_spans=sel_spans_e1,
                            l_q_max=l_q_max_e1,
                            hom_kv=hom_kv,
                            hom_tok_valid=hom_tok_valid,
                            k_hom=int(homolog_ids.shape[1]),
                            l_hom=int(homolog_ids.shape[2]),
                            cos=self.rope_cos,
                            sin=self.rope_sin,
                            all_hom_valid=all_hom_valid,
                        )
                    else:
                        x = x + self.cross_homolog_layers[slot](
                            x,
                            hom_kv,
                            hom_tok_valid,
                            k_hom=int(homolog_ids.shape[1]),
                            l_hom=int(homolog_ids.shape[2]),
                            cos=self.rope_cos,
                            sin=self.rope_sin,
                            all_hom_valid=all_hom_valid,
                        )
                if record_depth_taps and l_idx in tap_points:
                    depth_taps.append((tap_points[l_idx], x))

            h_final = self.norm_f(x)
            if record_depth_taps:
                existing = {name for name, _ in depth_taps}
                for req_name in ("stem", "loop1", "loop2"):
                    if req_name not in existing:
                        depth_taps.append((req_name, x))
                depth_taps.append(("final", h_final))
        else:
            # Legacy FP32 Block-AttnRes + Step-Conditioned Gated Looped-k2 forward (pruned Cand B..E & R1..R2)
            assert (
                self.attnres_queries is not None
                and self.loop_step_emb is not None
                and self.loop_gates is not None
            )
            eps = self.spec.norm_eps
            work_dtype = x.dtype
            x_f32 = x.float()
            bank_srcs: list[torch.Tensor] = [x_f32]
            bank_keys: list[torch.Tensor] = [attnres_key_rmsnorm_fp32(x_f32, eps=eps)]
            partial: torch.Tensor | None = None
            q_idx = 0
            use_cumulative_scaled_attnres = self.spec.is_legacy_r2_isd_candidate

            def _agg_current(q_vec: torch.Tensor) -> torch.Tensor:
                if partial is not None:
                    pf = (bank_srcs[-1] + partial.float()) if use_cumulative_scaled_attnres else partial.float()
                    srcs = bank_srcs + [pf]
                    keys = bank_keys + [attnres_key_rmsnorm_fp32(pf, eps=eps)]
                else:
                    srcs = bank_srcs
                    keys = bank_keys
                return attnres_depth_aggregate_fp32(
                    q_vec,
                    srcs,
                    keys,
                    out_dtype=work_dtype,
                    scaled_by_sqrt_d=use_cumulative_scaled_attnres,
                )

            def _accum_and_maybe_seal(branch_out: torch.Tensor, seal: bool) -> None:
                nonlocal partial
                partial = branch_out if partial is None else (partial + branch_out)
                if seal and partial is not None:
                    pf = (bank_srcs[-1] + partial.float()) if use_cumulative_scaled_attnres else partial.float()
                    bank_srcs.append(pf)
                    bank_keys.append(attnres_key_rmsnorm_fp32(pf, eps=eps))
                    partial = None

            sdpa_bias_cur: torch.Tensor | PackedDocumentAttentionMask | None = (
                build_packed_document_attention_mask(eff_doc_ids, pair_bias=pair_bias)
                if eff_doc_ids is not None
                else self._compose_sdpa_bias(v_mask, pair_bias, work_dtype)
            )

            # Stage 1: Stem blocks (0 .. stem_layers - 1)
            fuse_stem_addons = self.spec.is_legacy_r2_isd_candidate and (
                self.compact_engram is not None or self.homolog_injector is not None
            )
            for s_i in range(self.stem_layers):
                blk = self.blocks[s_i]
                assert isinstance(blk, ArenaTransformerBlock)
                h_in = _agg_current(self.attnres_queries[q_idx])
                q_idx += 1
                _accum_and_maybe_seal(
                    blk.attn(h_in, self.rope_cos, self.rope_sin, pos_ids=eff_pos_ids, attn_bias=sdpa_bias_cur),
                    seal=False,
                )
                h_in = _agg_current(self.attnres_queries[q_idx])
                q_idx += 1
                is_last_stem = s_i == (self.stem_layers - 1)
                _accum_and_maybe_seal(
                    blk.ffn(h_in),
                    seal=(not (is_last_stem and fuse_stem_addons)),
                )

            # Optional Compact 3,4,5-mer Engram at stem exit
            if self.compact_engram is not None:
                h_in = _agg_current(self.attnres_queries[q_idx])
                q_idx += 1
                seal_after_engram = (not fuse_stem_addons) or (self.homolog_injector is None)
                _accum_and_maybe_seal(
                    self.compact_engram(h_in, seq_tok, v_mask, doc_ids=eff_doc_ids),
                    seal=seal_after_engram,
                )

            # Optional Lightweight Gated Cross-Homolog Summary Injector at stem exit
            if self.homolog_injector is not None and self.tok_emb is not None:
                h_in = _agg_current(self.attnres_queries[q_idx])
                q_idx += 1
                if (
                    homolog_ids is not None
                    and eff_hom_valid is not None
                    and bool(eff_hom_valid.any().item())
                ):
                    inj_out = self.homolog_injector(
                        h_in,
                        self.tok_emb,
                        homolog_ids,
                        eff_hom_valid,
                        v_mask,
                        self.rope_cos,
                        self.rope_sin,
                    )
                else:
                    inj_out = torch.zeros_like(h_in)
                _accum_and_maybe_seal(inj_out, seal=True)

            if record_depth_taps:
                depth_taps.append(("stem", bank_srcs[-1].to(dtype=work_dtype)))

            # Stage 2: Looped-k2 Core passes
            k_lp = int(self.spec.k_loop)
            amp_dev = "cuda" if x.is_cuda else "cpu"
            for pass_idx in range(k_lp):
                s_emb = self.loop_step_emb[pass_idx].to(dtype=work_dtype).view(1, 1, -1)
                for c_off in range(self.core_layers):
                    blk = self.blocks[self.stem_layers + c_off]
                    assert isinstance(blk, ArenaTransformerBlock)
                    with torch.amp.autocast(amp_dev, enabled=False):
                        gate_fp32 = torch.sigmoid(self.loop_gates[pass_idx, c_off].float()) * (
                            2.0 / float(max(1, k_lp))
                        )

                    h_in = _agg_current(self.attnres_queries[q_idx])
                    q_idx += 1
                    if c_off == 0:
                        h_in = h_in + s_emb
                    a_out = blk.attn(
                        h_in,
                        self.rope_cos,
                        self.rope_sin,
                        pos_ids=eff_pos_ids,
                        attn_bias=sdpa_bias_cur,
                    )
                    a_out = (a_out.float() * gate_fp32).to(dtype=work_dtype)
                    _accum_and_maybe_seal(a_out, seal=False)

                    h_in = _agg_current(self.attnres_queries[q_idx])
                    q_idx += 1
                    f_out = blk.ffn(h_in)
                    f_out = (f_out.float() * gate_fp32).to(dtype=work_dtype)
                    seal_here = (c_off % 2 == 1) or (c_off == self.core_layers - 1)
                    _accum_and_maybe_seal(f_out, seal=seal_here)

                h_pass_end = bank_srcs[-1].to(dtype=work_dtype)
                if record_depth_taps:
                    tap_lbl = "loop1" if pass_idx == 0 else f"loop{pass_idx + 1}"
                    depth_taps.append((tap_lbl, h_pass_end))

                # Iterative Pair-State Update after Pass 1 for Pass 2 & Readout (Cand D & Cand E)
                if pass_idx == 0 and self.iter_pair_refiner is not None:
                    pair_bias = self.iter_pair_refiner(h_pass_end, v_mask, pair_bias)
                    sdpa_bias_cur = (
                        build_packed_document_attention_mask(eff_doc_ids, pair_bias=pair_bias)
                        if eff_doc_ids is not None
                        else self._compose_sdpa_bias(v_mask, pair_bias, work_dtype)
                    )

            # Stage 3: Readout blocks
            read_start = self.stem_layers + self.core_layers
            for r_off in range(self.readout_layers):
                blk = self.blocks[read_start + r_off]
                assert isinstance(blk, ArenaTransformerBlock)
                h_in = _agg_current(self.attnres_queries[q_idx])
                q_idx += 1
                _accum_and_maybe_seal(
                    blk.attn(h_in, self.rope_cos, self.rope_sin, pos_ids=eff_pos_ids, attn_bias=sdpa_bias_cur),
                    seal=False,
                )
                h_in = _agg_current(self.attnres_queries[q_idx])
                q_idx += 1
                _accum_and_maybe_seal(blk.ffn(h_in), seal=True)

            pooled = _agg_current(self.attnres_queries[q_idx])
            h_final = self.norm_f(pooled)
            if record_depth_taps:
                depth_taps.append(("final", h_final))

        # 7. Exact FP32 sequence & multimodal discrete heads
        amp_dev = "cuda" if h_final.is_cuda else "cpu"
        comp_logits_400: torch.Tensor | None = None
        z1_logits_20: torch.Tensor | None = None
        with torch.amp.autocast(amp_dev, enabled=False):
            hf_32 = h_final.float()
            if fam == "sota_prosst_saprot":
                assert self.compound_head is not None
                comp_logits_400 = F.linear(hf_32, self.compound_head.weight.float())
                # Marginalize 400 (20 AA x 20 Z_1) logits via logsumexp over the 20 Z_1 states per AA!
                aa_logits = torch.logsumexp(
                    comp_logits_400.view(bsz, seq_len, VOCAB_AA, Z_VOCAB_SIZE),
                    dim=-1,
                )
            elif fam == "sota_dplm2_esm3":
                assert self.lm_head is not None and self.z1_head is not None
                aa_logits = F.linear(hf_32, self.lm_head.weight.float())
                z1_logits_20 = F.linear(hf_32, self.z1_head.weight.float())
            else:
                assert self.lm_head is not None
                aa_logits = F.linear(hf_32, self.lm_head.weight.float())

        return ArenaForwardOutput(
            aa_logits=aa_logits,
            h_final=h_final,
            h_mid=h_mid,
            compound_logits_400=comp_logits_400,
            z1_logits=z1_logits_20,
            moe_aux_loss=moe_aux_total,
            has_gt_3d=has_gt_3d,
            active_3d_input=active_3d,
            depth_taps=depth_taps,
        )


def count_arena_parameters(model: nn.Module) -> dict[str, int]:
    """Count exact live parameters (`P_total`, `P_active`, `P_trunk`, `P_sparse_or_embed`) on `model`."""
    cur: Any = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        cur = getattr(cur, "module", getattr(cur, "_orig_mod", cur))
    if not isinstance(cur, PanModalArenaModel):
        raise TypeError(f"Expected PanModalArenaModel, got {type(cur).__name__}")

    def _mod_params(mod: nn.Module | None) -> int:
        return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0

    live_total = int(sum(p.numel() for p in cur.parameters()))
    live_embed = _mod_params(cur.compound_emb) + _mod_params(cur.tok_emb) + _mod_params(cur.z1_emb)
    live_reader = _mod_params(cur.prosst_pair_bias) + _mod_params(cur.se3_reader)
    live_heads = (
        _mod_params(cur.compound_head)
        + _mod_params(cur.lm_head)
        + _mod_params(cur.z1_head)
        + _mod_params(cur.flow_head)
        + _mod_params(cur.aux_head)
        + _mod_params(cur.final_burial_head)
    )
    live_engram_tables = int(
        sum(p.numel() for n, p in cur.named_parameters() if "engram_embed" in n)
    )
    live_moe_experts_total = int(
        sum(
            p.numel()
            for blk in cur.blocks
            if isinstance(blk, ArenaTransformerBlock)
            for n, p in blk.ffn.named_parameters()
            if n.startswith(("experts.", "expert_w12", "expert_w3"))
        )
    )
    if cur.spec.uses_moe and live_moe_experts_total > 0:
        n_exp = int(cur.spec.moe_n_experts)
        top_k = int(cur.spec.moe_top_k)
        live_moe_experts_active = (live_moe_experts_total // n_exp) * top_k
    else:
        live_moe_experts_active = 0
    live_moe_experts_inactive = live_moe_experts_total - live_moe_experts_active
    live_trunk_dense = (
        live_total
        - live_embed
        - live_reader
        - live_heads
        - live_engram_tables
        - live_moe_experts_total
    )
    live_map = {
        "P_total": live_total,
        "P_active": live_total - live_engram_tables - live_moe_experts_inactive,
        "P_trunk": live_trunk_dense + live_moe_experts_active,
        "P_sparse_or_embed": live_embed + live_engram_tables + live_moe_experts_inactive,
        "P_embed": live_embed,
        "P_reader": live_reader,
        "P_heads": live_heads,
        "P_engram_tables": live_engram_tables,
        "P_moe_experts_total": live_moe_experts_total,
        "P_moe_experts_active": live_moe_experts_active,
        "P_moe_experts_inactive": live_moe_experts_inactive,
    }
    brk = exact_arena_param_breakdown(cur.spec)
    for k_check, live_v in live_map.items():
        if live_v != brk[k_check]:
            raise AssertionError(
                f"Parameter accounting drift for {cur.spec.arch_family} on {k_check}: "
                f"live={live_v:,} != analytical={brk[k_check]:,}"
            )
    return brk


__all__ = [
    "ArenaForwardOutput",
    "ArenaTransformerBlock",
    "AuxLossFreeBatchedMoEFFN",
    "BatchedSparseTop2MoEFFN",
    "BiophysicalAuxHead",
    "CompactSwiGLUEngram",
    "CrossHomologAttention",
    "DiffQKNormSelfAttention",
    "FlashQKNormSelfAttention",
    "GatedCrossHomologSummaryInjector",
    "HomologContextualizer",
    "IterativePairBiasRefiner",
    "PackedDocumentAttentionMask",
    "PanModalArenaModel",
    "ProSSTRelZPairBias",
    "RMSNorm",
    "SE3ContinuousReader",
    "SE3FlashFlowHead",
    "SE3FlashKNNReader",
    "SE3FlowFormerHead",
    "SE3RectifiedFlowHead",
    "SparseTop2MoEFFN",
    "SpatialKNNMessageBlock",
    "SpatialKNNPack",
    "SwiGLUFFN",
    "apply_rope",
    "attnres_depth_aggregate_fp32",
    "build_canonical_se3_flow_targets",
    "build_packed_doc_sdpa_mask",
    "build_packed_document_attention_mask",
    "build_strict_se3_local_frames",
    "count_arena_parameters",
    "derive_pos_ids_from_doc_spans",
    "extract_doc_spans_from_doc_ids",
    "precompute_rope_cos_sin",
]
