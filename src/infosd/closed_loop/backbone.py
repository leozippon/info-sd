"""Strict proportional Transformer backbone and continuous SE(3) local-frame encoder."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from ..core.optimizers import compute_width_scaled_lr as _compute_width_scaled_lr

VOCAB_AA: int = 20
SPECIAL_TOKEN_ID: int = 20  # <BOS> for AR, <MASK> for MLM/MDM
PAD_TOKEN_ID: int = 21
INPUT_VOCAB_SIZE: int = 22
STRUCT_3DI_VOCAB: int = 21  # 0..19 discrete Foldseek 3Di states, 20 = pad/unobserved
STRUCT_3DI_PAD_ID: int = 20

H_0: float = math.log2(float(VOCAB_AA))
LN2: float = math.log(2.0)

PROPORTIONAL_LAYERS_ALIGNMENT: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
PROPORTIONAL_LAYERS_ALL: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 18, 20)

OBJECTIVES: tuple[str, ...] = ("ar", "mlm_15", "oa_uniform")
OBJECTIVE_ALIASES: dict[str, str] = {
    "ar": "ar",
    "mlm_15": "mlm_15",
    "mlm15": "mlm_15",
    "mdm": "oa_uniform",
    "oa_uniform": "oa_uniform",
}

STRUCT_MODES: tuple[str, ...] = ("none", "discrete_3di", "se3_jitter")
STRUCT_MODE_ALIASES: dict[str, str] = {
    "none": "none",
    "seq_only": "none",
    "discrete_3di": "discrete_3di",
    "deranged_3di": "discrete_3di",
    "se3_jitter": "se3_jitter",
    "deranged_se3": "se3_jitter",
    "real_3d": "se3_jitter",
    "deranged_3d": "se3_jitter",
}


def canonicalize_objective(objective: str) -> str:
    """Canonicalize training objective ('ar', 'mlm_15', 'oa_uniform')."""
    key = str(objective).strip().lower()
    if key not in OBJECTIVE_ALIASES:
        raise ValueError(f"Unsupported objective {objective!r}; expected {OBJECTIVES}")
    return OBJECTIVE_ALIASES[key]


def canonicalize_struct_mode(struct_mode: str) -> str:
    """Canonicalize conditioning structure mode ('none', 'discrete_3di', 'se3_jitter')."""
    key = str(struct_mode).strip().lower()
    if key not in STRUCT_MODE_ALIASES:
        raise ValueError(f"Unsupported struct_mode {struct_mode!r}; expected {STRUCT_MODES}")
    return STRUCT_MODE_ALIASES[key]


def default_micro_batch_seqs(n_layers: int) -> int:
    """Return memory-safe micro-batch sequence ceiling across proportional scales L=1..20."""
    if int(n_layers) >= 20:
        return 16
    if int(n_layers) >= 18:
        return 24
    if int(n_layers) >= 16:
        return 32
    return 64


def compute_width_scaled_lr(
    d_model: int,
    objective: str = "mlm_15",
    lr_mult: float = 1.0,
) -> tuple[float, float]:
    """Compute width-scaled (adamw_peak_lr, muon_peak_lr) anchored at d_ref=128."""
    _ = canonicalize_objective(objective)
    return _compute_width_scaled_lr(d_model, lr_mult=lr_mult)


def resolve_calibrated_lrs(
    n_layers: int,
    objective: str,
    *,
    lr_table_path: Path | str | None = None,
    peak_lr_override: float | None = None,
    muon_lr_override: float | None = None,
    lr_mult: float = 1.0,
) -> tuple[float, float]:
    """Resolve (adamw_peak_lr, muon_peak_lr) from calibrated_lr_table.json or width-scaling law."""
    if int(n_layers) < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if float(lr_mult) <= 0.0 or not math.isfinite(float(lr_mult)):
        raise ValueError(f"lr_mult must be finite and positive, got {lr_mult}")
    canon = canonicalize_objective(objective)
    d_model = 32 * int(n_layers)
    adamw_lr, muon_lr = compute_width_scaled_lr(d_model, canon, lr_mult=1.0)

    if lr_table_path is not None:
        path = Path(lr_table_path)
        if not path.is_file():
            raise FileNotFoundError(f"Calibrated LR table is missing: {path}")
        doc = json.loads(path.read_text(encoding="utf-8"))
        entries = (doc.get("entries") or {}).get(canon) or {}
        if not entries:
            raise ValueError(f"Calibrated LR table has no entries for {canon}")
        if str(int(n_layers)) in entries:
            row = entries[str(int(n_layers))]
            if not bool(row.get("stable", False)):
                raise ValueError(f"Calibrated LR table row for {canon} at L={n_layers} is unstable")
            adamw_lr = float(row["adamw_lr"])
            muon_lr = float(row["muon_lr"])
        else:
            depths = sorted(map(int, entries))
            lower = max((depth for depth in depths if depth < n_layers), default=depths[0])
            upper = min((depth for depth in depths if depth > n_layers), default=depths[-1])
            anchors = [entries[str(depth)] for depth in (lower, upper)]
            if not all(bool(row.get("stable", False)) for row in anchors):
                raise ValueError(f"Calibrated LR table uses an unstable anchor for {canon} at L={n_layers}")
            lo_mult, hi_mult = (float(row["lr_mult"]) for row in anchors)
            fraction = math.log(n_layers / lower) / math.log(upper / lower) if lower != upper else 0.0
            mult = lo_mult + fraction * (hi_mult - lo_mult)
            adamw_lr, muon_lr = compute_width_scaled_lr(d_model, canon, lr_mult=mult)

    adamw_lr = float(adamw_lr) * float(lr_mult)
    muon_lr = float(muon_lr) * float(lr_mult)
    if peak_lr_override is not None:
        adamw_lr = float(peak_lr_override)
    if muon_lr_override is not None:
        muon_lr = float(muon_lr_override)
    return float(adamw_lr), float(muon_lr)


def width_law_lr_multiplier(peak_lr: float, n_layers: int, objective: str = "mlm_15") -> float:
    """Return a realized AdamW peak LR as a multiplier of the width law at depth n_layers.

    compute_width_scaled_lr is the only documented depth dependence of the learning rate in this
    repository. Any residual multiplier (a calibrated-table row, an explicit --peak-lr, or an
    lr_mult) is an undocumented second depth dependence, and because the measured per-parameter
    capacity moves strongly with LR, two rungs that differ in this multiplier are not comparable.
    Every receipt that participates in a ladder therefore records this number.
    """
    base, _ = compute_width_scaled_lr(32 * int(n_layers), objective, lr_mult=1.0)
    lr = float(peak_lr)
    if lr <= 0.0 or not math.isfinite(lr):
        raise ValueError(f"peak_lr must be finite and positive, got {peak_lr}")
    return lr / float(base)


LADDER_LR_MULT_TOL: float = 1e-6


def check_ladder_lr_comparability(
    rungs: Sequence[Mapping[str, Any]],
    *,
    ladder: str,
    allow_monotone_multiplier: bool = False,
) -> dict[str, Any]:
    """Refuse a ladder whose rungs were not trained under one LR mode and one documented multiplier rule.

    Every rung must carry 'source', 'n_layers', 'lr_scaling_mode' and 'lr_mult_vs_width_law'; a rung
    that predates those fields cannot be certified and is refused rather than assumed comparable.
    The multiplier rule is 'constant' (the default, required whenever the rungs' readouts are
    compared against each other, such as a c ladder) or, with allow_monotone_multiplier, monotone
    non-increasing in depth, which is the only depth-dependent rule this repository documents: LR
    headroom above the width law never grows with width.
    """
    if not rungs:
        raise ValueError(f"LR comparability check for ladder {ladder!r} needs at least one rung, got none")
    rows: list[tuple[int, str, float, str]] = []
    for r in rungs:
        src = str(r.get("source", "<unnamed>"))
        missing = [k for k in ("n_layers", "lr_scaling_mode", "lr_mult_vs_width_law") if r.get(k) is None]
        if missing:
            raise ValueError(
                f"Ladder {ladder!r} rung {src!r} is missing LR provenance {missing}; "
                f"it cannot be certified comparable (receipts written before these fields existed must be remeasured)"
            )
        rows.append((int(r["n_layers"]), str(r["lr_scaling_mode"]), float(r["lr_mult_vs_width_law"]), src))
    rows.sort()

    modes = {m for _, m, _, _ in rows}
    if len(modes) > 1:
        detail = ", ".join(f"L{n}:{m}({s})" for n, m, _, s in rows)
        raise ValueError(
            f"Ladder {ladder!r} mixes LR scaling modes {sorted(modes)} across rungs [{detail}]; "
            f"rungs of one ladder must share a single lr_scaling_mode"
        )
    mults = [mu for _, _, mu, _ in rows]
    if allow_monotone_multiplier:
        for i in range(len(rows) - 1):
            if mults[i + 1] > mults[i] + LADDER_LR_MULT_TOL:
                raise ValueError(
                    f"Ladder {ladder!r} LR multiplier rises with depth: "
                    f"L{rows[i][0]}={mults[i]:.4g} ({rows[i][3]}) -> L{rows[i + 1][0]}={mults[i + 1]:.4g} "
                    f"({rows[i + 1][3]}); the documented rule is monotone non-increasing in depth"
                )
        rule = "monotone_non_increasing"
    else:
        if max(mults) - min(mults) > LADDER_LR_MULT_TOL:
            detail = ", ".join(f"L{n}:{mu:.4g}({s})" for n, _, mu, s in rows)
            raise ValueError(
                f"Ladder {ladder!r} LR multipliers relative to the width law are not constant across rungs "
                f"[{detail}]; a ladder whose readouts are compared against each other must hold the "
                f"multiplier fixed so the only depth dependence is the width law"
            )
        rule = "constant"
    return {
        "ladder": str(ladder),
        "n_rungs": len(rows),
        "lr_scaling_mode": sorted(modes)[0],
        "lr_multiplier_rule": rule,
        "lr_mult_vs_width_law_by_L": {str(n): mu for n, _, mu, _ in rows},
    }


@dataclass(frozen=True)
class ProportionalConfig:
    """Strict proportional architecture specification: d = 32L, n_heads = L, d_ff = 3d = 96L."""

    n_layers: int
    objective: str = "mlm_15"
    struct_mode: str = "none"  # 'none', 'discrete_3di', 'se3_jitter'
    use_se3: bool = False
    se3_k_neighbors: int = 16
    se3_dropout_prob: float = 0.0
    se3_noise_std_angstrom: float = 0.15
    max_seq_len: int = 512
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    cond_seq: bool = False
    dual_head_3di: bool = False
    output_vocab_size: int = VOCAB_AA
    freeze_output_head: bool = False
    continuous_out_dim: int = 0

    def __post_init__(self) -> None:
        if int(self.n_layers) < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if int(self.se3_k_neighbors) < 1:
            raise ValueError(f"se3_k_neighbors must be >= 1, got {self.se3_k_neighbors}")
        if not (0.0 <= float(self.se3_dropout_prob) < 1.0):
            raise ValueError(f"se3_dropout_prob must be in [0.0, 1.0), got {self.se3_dropout_prob}")
        if float(self.se3_noise_std_angstrom) < 0.0:
            raise ValueError(f"se3_noise_std_angstrom must be >= 0.0, got {self.se3_noise_std_angstrom}")
        if int(self.max_seq_len) < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")
        if int(self.output_vocab_size) < 2:
            raise ValueError(f"output_vocab_size must be >= 2, got {self.output_vocab_size}")
        if int(self.continuous_out_dim) < 0:
            raise ValueError(f"continuous_out_dim must be >= 0, got {self.continuous_out_dim}")
        object.__setattr__(self, "objective", canonicalize_objective(self.objective))
        canon_sm = canonicalize_struct_mode(self.struct_mode)
        if canon_sm == "none" and bool(self.use_se3):
            canon_sm = "se3_jitter"
        object.__setattr__(self, "struct_mode", canon_sm)
        object.__setattr__(self, "use_se3", canon_sm == "se3_jitter")

    @property
    def d_model(self) -> int:
        return 32 * int(self.n_layers)

    @property
    def n_heads(self) -> int:
        return int(self.n_layers)

    @property
    def head_dim(self) -> int:
        return 32

    @property
    def d_ff(self) -> int:
        return 3 * self.d_model

    @property
    def is_causal(self) -> bool:
        return self.objective == "ar"

    @property
    def exact_core_params(self) -> int:
        d = self.d_model
        dff = self.d_ff
        hd = self.head_dim
        per_layer = 4 * d * d + 3 * d * dff + 2 * d + 2 * hd
        return int(self.n_layers) * per_layer + d

    @property
    def exact_embedding_params(self) -> int:
        d = self.d_model
        p = (INPUT_VOCAB_SIZE + int(self.output_vocab_size)) * d
        if self.dual_head_3di:
            p += (INPUT_VOCAB_SIZE + VOCAB_AA) * d
        if int(self.continuous_out_dim) > 0:
            p += int(self.continuous_out_dim) * (d + 1)
        return int(p)

    @property
    def exact_struct_params(self) -> int:
        d = self.d_model
        p = 0
        if self.struct_mode == "se3_jitter":
            in_dim = 36
            proj_p = (in_dim * max(8, d // 4) + max(8, d // 4) * d) if d < 64 else (in_dim * d)
            p += in_dim + proj_p + 2 * d
        elif self.struct_mode == "discrete_3di":
            p += (STRUCT_3DI_VOCAB + 2) * d
        if self.cond_seq:
            p += (INPUT_VOCAB_SIZE + 2) * d
        return int(p)

    @property
    def exact_total_params(self) -> int:
        return self.exact_core_params + self.exact_embedding_params + self.exact_struct_params


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization with fp32 variance calculation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms * self.weight.float()).to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def precompute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute fp32 rotary tables of shape (1, 1, seq_len, head_dim)."""
    inv_freq = 1.0 / (
        float(base)
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim))
    )
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE in fp32 and cast back to q/k dtype."""
    target_dtype = q.dtype
    q_f = q.float()
    k_f = k.float()
    q_rot = (q_f * cos + _rotate_half(q_f) * sin).to(dtype=target_dtype)
    k_rot = (k_f * cos + _rotate_half(k_f) * sin).to(dtype=target_dtype)
    return q_rot, k_rot


class SelfAttention(nn.Module):
    """Multi-head self-attention with per-head QK-Norm, RoPE, and FlashAttention/SDPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        is_causal: bool,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.is_causal = bool(is_causal)

        self.W_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.W_o = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q, k, v = self.W_qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if sdpa_mask is not None:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=self.is_causal
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.W_o(attn_out)


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(int(d_model), 2 * int(d_ff), bias=False)
        self.w_down = nn.Linear(int(d_ff), int(d_model), bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with residual connections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        is_causal: bool,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(d_model, eps=norm_eps)
        self.attn = SelfAttention(d_model, n_heads, is_causal=is_causal, norm_eps=norm_eps)
        self.norm_ffn = RMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x), cos, sin, sdpa_mask=sdpa_mask)
        x = x + self.ffn(self.norm_ffn(x))
        return x


def _build_local_ca_frames(
    coords: torch.Tensor,
    coord_mask: torch.Tensor,
) -> torch.Tensor:
    """Construct proper SO(3) local Gram-Schmidt frames from (CA_{i-1}, CA_i, CA_{i+1})."""
    bsz, seq_len, _ = coords.shape
    device = coords.device

    c_prev = torch.zeros_like(coords)
    m_prev = torch.zeros_like(coord_mask)
    if seq_len > 1:
        c_prev[:, 1:] = coords[:, :-1]
        m_prev[:, 1:] = coord_mask[:, :-1]

    c_prev2 = torch.zeros_like(coords)
    m_prev2 = torch.zeros_like(coord_mask)
    if seq_len > 2:
        c_prev2[:, 2:] = coords[:, :-2]
        m_prev2[:, 2:] = coord_mask[:, :-2]

    c_next = torch.zeros_like(coords)
    m_next = torch.zeros_like(coord_mask)
    if seq_len > 1:
        c_next[:, :-1] = coords[:, 1:]
        m_next[:, :-1] = coord_mask[:, 1:]

    c_next2 = torch.zeros_like(coords)
    m_next2 = torch.zeros_like(coord_mask)
    if seq_len > 2:
        c_next2[:, :-2] = coords[:, 2:]
        m_next2[:, :-2] = coord_mask[:, 2:]

    fallback_x = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=torch.float32).view(1, 1, 3)
    fallback_y = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32).view(1, 1, 3)

    v1 = torch.where(
        m_next.unsqueeze(-1),
        c_next - coords,
        torch.where(m_prev.unsqueeze(-1), coords - c_prev, fallback_x.expand(bsz, seq_len, 3)),
    )
    e1 = v1 / v1.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    # Use CA_{i-1} - CA_i when both CA_{i+1} and CA_{i-1} exist; at C-term (no CA_{i+1}) use CA_{i-2} - CA_i;
    # at N-term (no CA_{i-1}) use CA_{i+2} - CA_i so v1 and v2 are never collinear.
    v2 = torch.where(
        (m_prev & m_next).unsqueeze(-1),
        c_prev - coords,
        torch.where(
            m_prev2.unsqueeze(-1),
            c_prev2 - coords,
            torch.where(m_next2.unsqueeze(-1), c_next2 - coords, fallback_y.expand(bsz, seq_len, 3)),
        ),
    )
    u2 = v2 - (v2 * e1).sum(dim=-1, keepdim=True) * e1
    u2_norm = u2.norm(dim=-1, keepdim=True)
    # Deterministic orthogonal fallback if v1 and v2 are near-collinear
    alt_axis = torch.where(
        e1[..., 1:2].abs() < 0.9,
        fallback_y.expand(bsz, seq_len, 3),
        fallback_x.expand(bsz, seq_len, 3),
    )
    u2_alt = alt_axis - (alt_axis * e1).sum(dim=-1, keepdim=True) * e1
    u2_safe = torch.where(u2_norm > 1e-5, u2, u2_alt)
    e2 = u2_safe / u2_safe.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    return torch.stack((e1, e2, e3), dim=-1)  # [B, S, 3, 3]


class SE3GeometryEncoder(nn.Module):
    """SE(3)-invariant local-frame k-NN geometry encoder with zero-initialized gate."""

    IN_FEAT_DIM: int = 36  # 16 RBF + 3 dir + 9 rot + 8 seq_sep

    def __init__(
        self,
        d_model: int,
        *,
        k_neighbors: int = 16,
        dropout_prob: float = 0.50,
        noise_std_angstrom: float = 0.15,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.k_neighbors = int(k_neighbors)
        self.dropout_prob = float(dropout_prob)
        self.noise_std_angstrom = float(noise_std_angstrom)

        centers = torch.linspace(2.0, 22.0, 16, dtype=torch.float32)
        self.register_buffer("rbf_centers", centers, persistent=False)
        self.rbf_inv_var = 1.0 / ((20.0 / 15.0) ** 2)

        self.nbr_attn = nn.Linear(self.IN_FEAT_DIM, 1, bias=False)
        if self.d_model < 64:
            # Keeps SE3 overhead < 5% even at L=1 (d=32)
            self.se3_proj = nn.Sequential(
                nn.Linear(self.IN_FEAT_DIM, max(8, self.d_model // 4), bias=False),
                nn.Linear(max(8, self.d_model // 4), self.d_model, bias=False),
            )
        else:
            self.se3_proj = nn.Linear(self.IN_FEAT_DIM, self.d_model, bias=False)
        self.se3_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.se3_gate = nn.Parameter(torch.zeros(self.d_model))

    def forward(
        self,
        ca_coords: torch.Tensor,
        coord_mask: torch.Tensor,
        *,
        active_3d: torch.Tensor | None = None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        bsz, seq_len, _ = ca_coords.shape
        device = ca_coords.device

        if active_3d is None:
            if self.training:
                active = torch.rand(bsz, device=device) >= self.dropout_prob
            else:
                active = torch.ones(bsz, dtype=torch.bool, device=device)
        else:
            active = active_3d.to(device=device, dtype=torch.bool)

        if not bool(active.any()):
            dummy_zero = sum((p.float().sum() for p in self.parameters()), torch.zeros((), device=device)) * 0.0
            return torch.zeros((bsz, seq_len, self.d_model), device=device, dtype=out_dtype) + dummy_zero.to(dtype=out_dtype)

        coords = ca_coords.float()
        cmask = coord_mask.to(device=device, dtype=torch.bool)
        if self.training and self.noise_std_angstrom > 0.0:
            eps = torch.randn_like(coords) * self.noise_std_angstrom
            noise_mask = (active[:, None] & cmask).unsqueeze(-1)
            coords = torch.where(noise_mask, coords + eps, coords)

        # Mask invalid coords cleanly to origin before distance computation
        coords = torch.where(cmask.unsqueeze(-1), coords, torch.zeros_like(coords))
        frames = _build_local_ca_frames(coords, cmask)  # [B, S, 3, 3]

        dmat = torch.cdist(coords, coords)  # [B, S, S]
        eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0)
        pair_valid = cmask.unsqueeze(2) & cmask.unsqueeze(1) & (~eye)
        d_masked = torch.where(pair_valid, dmat, torch.full_like(dmat, 1.0e9))

        k_eff = min(self.k_neighbors, max(1, seq_len - 1))
        nbr_dist, nbr_idx = torch.topk(d_masked, k=k_eff, dim=-1, largest=False)  # [B, S, k]
        nbr_valid = nbr_dist < 1.0e8

        b_ar = torch.arange(bsz, device=device)[:, None, None]
        nbr_coords = coords[b_ar, nbr_idx]  # [B, S, k, 3]
        disp = nbr_coords - coords.unsqueeze(2)  # [B, S, k, 3]
        unit_disp = disp / nbr_dist.clamp(min=1e-6).unsqueeze(-1)
        dir_local = torch.einsum("bsij,bski->bskj", frames, unit_disp)  # [B, S, k, 3]

        nbr_frames = frames[b_ar, nbr_idx]  # [B, S, k, 3, 3]
        rot_rel = torch.einsum("bsij,bskic->bskjc", frames, nbr_frames).reshape(bsz, seq_len, k_eff, 9)

        rbf = torch.exp(-0.5 * ((nbr_dist.unsqueeze(-1) - self.rbf_centers) ** 2) * self.rbf_inv_var)

        pos = torch.arange(seq_len, device=device, dtype=torch.float32)[None, :, None]
        delta = nbr_idx.to(dtype=torch.float32) - pos
        abs_d = delta.abs()
        log_d = torch.log1p(abs_d)
        seq_sep = torch.stack(
            (
                torch.sign(delta) * (log_d / math.log(385.0)),
                torch.tanh(delta),
                torch.tanh(delta / 3.0),
                torch.tanh(delta / 8.0),
                torch.tanh(delta / 24.0),
                torch.tanh(delta / 64.0),
                torch.cos(log_d),
                torch.sin(log_d),
            ),
            dim=-1,
        )

        edge_feats = torch.cat((rbf, dir_local, rot_rel, seq_sep), dim=-1)
        edge_feats = torch.where(nbr_valid.unsqueeze(-1), edge_feats, torch.zeros_like(edge_feats))

        attn_logits = self.nbr_attn(edge_feats.to(dtype=self.nbr_attn.weight.dtype)).squeeze(-1)
        attn_logits = torch.where(nbr_valid, attn_logits, torch.full_like(attn_logits, -1.0e9))
        has_any = nbr_valid.any(dim=-1, keepdim=True)
        weights = torch.softmax(attn_logits.float(), dim=-1)
        weights = torch.where(has_any, weights, torch.zeros_like(weights))

        pooled = (weights.unsqueeze(-1) * edge_feats).sum(dim=-2)  # [B, S, 36]
        proj = self.se3_proj(pooled.to(dtype=self.se3_norm.weight.dtype))
        normed = self.se3_norm(proj)
        gated = normed.float() * self.se3_gate.float()
        out_mask = (active[:, None] & cmask).unsqueeze(-1)
        return torch.where(out_mask, gated, torch.zeros_like(gated)).to(dtype=out_dtype)


class Discrete3DiEncoder(nn.Module):
    """Discrete 20-state Foldseek 3Di structural conditioning with RMSNorm and zero-init gate."""

    def __init__(self, d_model: int, *, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.struct_3di_emb = nn.Embedding(STRUCT_3DI_VOCAB, self.d_model)
        self.struct_3di_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.struct_3di_gate = nn.Parameter(torch.zeros(self.d_model))

    def forward(
        self,
        struct_3di: torch.Tensor,
        *,
        active_3d: torch.Tensor | None = None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        bsz, seq_len = struct_3di.shape
        device = struct_3di.device
        active = (
            torch.ones(bsz, dtype=torch.bool, device=device)
            if active_3d is None
            else active_3d.to(device=device, dtype=torch.bool)
        )
        if not bool(active.any()):
            dummy_zero = sum((p.float().sum() for p in self.parameters()), torch.zeros((), device=device)) * 0.0
            return torch.zeros((bsz, seq_len, self.d_model), device=device, dtype=out_dtype) + dummy_zero.to(dtype=out_dtype)

        valid = (struct_3di >= 0) & (struct_3di < VOCAB_AA)
        safe_ids = torch.where(valid, struct_3di.long(), STRUCT_3DI_PAD_ID)
        emb = self.struct_3di_norm(self.struct_3di_emb(safe_ids))
        gated = emb.float() * self.struct_3di_gate.float()
        out_mask = (active[:, None] & valid).unsqueeze(-1)
        return torch.where(out_mask, gated, torch.zeros_like(gated)).to(dtype=out_dtype)


class DiscreteSeqEncoder(nn.Module):
    """Unmasked amino-acid sequence conditioning encoder with RMSNorm and zero-init gate."""

    def __init__(self, d_model: int, *, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.cond_seq_emb = nn.Embedding(INPUT_VOCAB_SIZE, self.d_model)
        self.cond_seq_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.cond_seq_gate = nn.Parameter(torch.zeros(self.d_model))

    def forward(
        self,
        cond_seq_ids: torch.Tensor,
        *,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        valid = (cond_seq_ids >= 0) & (cond_seq_ids < VOCAB_AA)
        safe_ids = torch.where(valid, cond_seq_ids.long(), PAD_TOKEN_ID)
        emb = self.cond_seq_norm(self.cond_seq_emb(safe_ids))
        gated = emb.float() * self.cond_seq_gate.float()
        return torch.where(valid.unsqueeze(-1), gated, torch.zeros_like(gated)).to(dtype=out_dtype)


class ProportionalTransformer(nn.Module):
    """Strict proportional Transformer supporting AA20, multi-target 3Di/joint, heterogeneous VQ, and continuous heads."""

    def __init__(self, config: ProportionalConfig) -> None:
        super().__init__()
        self.config = config
        self.is_causal = config.is_causal
        self.tok_emb = nn.Embedding(INPUT_VOCAB_SIZE, config.d_model)
        self.se3_encoder: SE3GeometryEncoder | None = (
            SE3GeometryEncoder(
                config.d_model,
                k_neighbors=config.se3_k_neighbors,
                dropout_prob=config.se3_dropout_prob,
                noise_std_angstrom=config.se3_noise_std_angstrom,
                norm_eps=config.norm_eps,
            )
            if config.struct_mode == "se3_jitter"
            else None
        )
        self.struct_3di_encoder: Discrete3DiEncoder | None = (
            Discrete3DiEncoder(config.d_model, norm_eps=config.norm_eps)
            if config.struct_mode == "discrete_3di"
            else None
        )
        self.cond_seq_encoder: DiscreteSeqEncoder | None = (
            DiscreteSeqEncoder(config.d_model, norm_eps=config.norm_eps)
            if config.cond_seq
            else None
        )
        self.joint_3di_emb: nn.Embedding | None = (
            nn.Embedding(INPUT_VOCAB_SIZE, config.d_model) if config.dual_head_3di else None
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config.d_model,
                    config.n_heads,
                    config.d_ff,
                    is_causal=config.is_causal,
                    norm_eps=config.norm_eps,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, int(config.output_vocab_size), bias=False)
        self.joint_3di_head: nn.Linear | None = (
            nn.Linear(config.d_model, VOCAB_AA, bias=False) if config.dual_head_3di else None
        )
        self.cont_head: nn.Linear | None = (
            nn.Linear(config.d_model, int(config.continuous_out_dim), bias=True)
            if int(config.continuous_out_dim) > 0
            else None
        )

        cos, sin = precompute_rope_cos_sin(config.max_seq_len, config.head_dim, base=config.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()
        if config.freeze_output_head:
            self.lm_head.weight.requires_grad_(False)

    def _init_weights(self) -> None:
        base_std = 0.02
        res_std = base_std / math.sqrt(2.0 * float(self.config.n_layers))
        readout_std = base_std / math.sqrt(float(self.config.d_model))
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=base_std)
        if self.config.freeze_output_head and int(self.config.output_vocab_size) >= self.config.d_model:
            # Isotropic random unit-norm rows for frozen VQ readout codebook
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=1.0 / math.sqrt(float(self.config.d_model)))
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=readout_std)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.W_qkv.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.attn.W_o.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn.w_gate_up.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=res_std)
        if self.se3_encoder is not None:
            nn.init.zeros_(self.se3_encoder.se3_gate)
        if self.struct_3di_encoder is not None:
            nn.init.normal_(self.struct_3di_encoder.struct_3di_emb.weight, mean=0.0, std=base_std)
            nn.init.zeros_(self.struct_3di_encoder.struct_3di_gate)
        if self.cond_seq_encoder is not None:
            nn.init.normal_(self.cond_seq_encoder.cond_seq_emb.weight, mean=0.0, std=base_std)
            nn.init.zeros_(self.cond_seq_encoder.cond_seq_gate)
        if self.joint_3di_emb is not None:
            nn.init.normal_(self.joint_3di_emb.weight, mean=0.0, std=base_std)
        if self.joint_3di_head is not None:
            nn.init.normal_(self.joint_3di_head.weight, mean=0.0, std=readout_std)
        if self.cont_head is not None:
            nn.init.normal_(self.cont_head.weight, mean=0.0, std=readout_std)
            nn.init.zeros_(self.cont_head.bias)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.shape[2]:
            return (
                self.rope_cos[:, :, :seq_len, :].to(device=device),
                self.rope_sin[:, :, :seq_len, :].to(device=device),
            )
        return precompute_rope_cos_sin(seq_len, self.config.head_dim, base=self.config.rope_base, device=device)

    def _build_sdpa_mask(
        self,
        attention_mask: torch.Tensor | None,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if attention_mask is None:
            return None
        valid = attention_mask.to(dtype=torch.bool, device=device)
        if not self.is_causal and bool(valid.all()):
            return None
        if self.is_causal:
            if bool(valid.all()):
                return None  # triggers fast causal FlashAttention path
            tril = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
            mask = tril.unsqueeze(0) & valid.unsqueeze(1)
            row_idx = torch.arange(seq_len, device=device)
            mask[:, row_idx, row_idx] = True
            return mask.unsqueeze(1)
        mask = valid.unsqueeze(1) & valid.unsqueeze(2)
        row_idx = torch.arange(seq_len, device=device)
        mask[:, row_idx, row_idx] = True
        return mask.unsqueeze(1)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        ca_coords: torch.Tensor | None = None,
        coord_mask: torch.Tensor | None = None,
        struct_3di: torch.Tensor | None = None,
        cond_seq_ids: torch.Tensor | None = None,
        joint_3di_input_ids: torch.Tensor | None = None,
        active_3d: torch.Tensor | None = None,
        gradient_checkpointing: bool = False,
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        x = self.tok_emb(input_ids)
        if self.se3_encoder is not None:
            if ca_coords is not None and coord_mask is not None:
                x = x + self.se3_encoder(
                    ca_coords,
                    coord_mask,
                    active_3d=active_3d,
                    out_dtype=x.dtype,
                )
            elif self.training and (active_3d is None or bool(active_3d.any())):
                raise ValueError("ProportionalTransformer(struct_mode='se3_jitter') requires ca_coords and coord_mask during training")
        elif self.struct_3di_encoder is not None:
            if struct_3di is not None:
                x = x + self.struct_3di_encoder(
                    struct_3di,
                    active_3d=active_3d,
                    out_dtype=x.dtype,
                )
            elif self.training and (active_3d is None or bool(active_3d.any())):
                raise ValueError("ProportionalTransformer(struct_mode='discrete_3di') requires struct_3di tokens during training")
        if self.cond_seq_encoder is not None and cond_seq_ids is not None:
            x = x + self.cond_seq_encoder(cond_seq_ids, out_dtype=x.dtype)
        if self.joint_3di_emb is not None and joint_3di_input_ids is not None:
            x = x + self.joint_3di_emb(joint_3di_input_ids)

        cos, sin = self._get_rope(seq_len, x.device)
        sdpa_mask = self._build_sdpa_mask(attention_mask, seq_len, x.device)
        for blk in self.blocks:
            if gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = activation_checkpoint(blk, x, cos, sin, sdpa_mask, use_reentrant=False)
            else:
                x = blk(x, cos, sin, sdpa_mask=sdpa_mask)
        return self.norm_f(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        ca_coords: torch.Tensor | None = None,
        coord_mask: torch.Tensor | None = None,
        struct_3di: torch.Tensor | None = None,
        cond_seq_ids: torch.Tensor | None = None,
        joint_3di_input_ids: torch.Tensor | None = None,
        active_3d: torch.Tensor | None = None,
        gradient_checkpointing: bool = False,
        return_continuous: bool = False,
        return_joint: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_hidden(
            input_ids,
            attention_mask,
            ca_coords=ca_coords,
            coord_mask=coord_mask,
            struct_3di=struct_3di,
            cond_seq_ids=cond_seq_ids,
            joint_3di_input_ids=joint_3di_input_ids,
            active_3d=active_3d,
            gradient_checkpointing=gradient_checkpointing,
        )
        h_f = h.float()
        if return_continuous:
            if self.cont_head is None:
                raise ValueError("return_continuous=True requires ProportionalConfig(continuous_out_dim > 0)")
            return self.cont_head(h_f)
        if return_joint:
            if self.joint_3di_head is None:
                raise ValueError("return_joint=True requires ProportionalConfig(dual_head_3di=True)")
            return self.lm_head(h_f), self.joint_3di_head(h_f)
        return self.lm_head(h_f)

    def forward_joint(
        self,
        input_ids: torch.Tensor,
        joint_3di_input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        gradient_checkpointing: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.joint_3di_head is None:
            raise ValueError("forward_joint requires ProportionalConfig(dual_head_3di=True)")
        h = self.forward_hidden(
            input_ids,
            attention_mask,
            joint_3di_input_ids=joint_3di_input_ids,
            gradient_checkpointing=gradient_checkpointing,
        )
        h_f = h.float()
        return self.lm_head(h_f), self.joint_3di_head(h_f)

    def forward_continuous(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        cond_seq_ids: torch.Tensor | None = None,
        gradient_checkpointing: bool = False,
    ) -> torch.Tensor:
        if self.cont_head is None:
            raise ValueError("forward_continuous requires ProportionalConfig(continuous_out_dim > 0)")
        h = self.forward_hidden(
            input_ids,
            attention_mask,
            cond_seq_ids=cond_seq_ids,
            gradient_checkpointing=gradient_checkpointing,
        )
        return self.cont_head(h.float())


def count_proportional_parameters(model: ProportionalTransformer) -> dict[str, Any]:
    """Return exact parameter counts (total, trainable, core/backbone, heads, and conditioning overhead)."""
    cfg = model.config
    emb = int(model.tok_emb.weight.numel() + model.lm_head.weight.numel())
    if model.joint_3di_emb is not None:
        emb += int(model.joint_3di_emb.weight.numel())
    if model.joint_3di_head is not None:
        emb += int(model.joint_3di_head.weight.numel())
    if model.cont_head is not None:
        emb += sum(int(p.numel()) for p in model.cont_head.parameters())
    se3 = (
        sum(int(p.numel()) for p in model.se3_encoder.parameters())
        if model.se3_encoder is not None
        else 0
    )
    s3di = (
        sum(int(p.numel()) for p in model.struct_3di_encoder.parameters())
        if model.struct_3di_encoder is not None
        else 0
    )
    cseq = (
        sum(int(p.numel()) for p in model.cond_seq_encoder.parameters())
        if model.cond_seq_encoder is not None
        else 0
    )
    struct_p = se3 + s3di + cseq
    out_head = int(model.lm_head.weight.numel())
    if model.joint_3di_head is not None:
        out_head += int(model.joint_3di_head.weight.numel())
    if model.cont_head is not None:
        out_head += sum(int(p.numel()) for p in model.cont_head.parameters())
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    core = total - emb - struct_p
    return {
        "n_layers": int(cfg.n_layers),
        "d_model": int(cfg.d_model),
        "n_heads": int(cfg.n_heads),
        "d_ff": int(cfg.d_ff),
        "struct_mode": str(cfg.struct_mode),
        "n_params_core": int(core),
        "n_params_backbone": int(core),
        "n_params_embedding": int(emb),
        "n_params_output_head": int(out_head),
        "n_params_frozen": int(total - trainable),
        "n_params_se3": int(se3),
        "n_params_struct_3di": int(s3di),
        "n_params_cond_seq": int(cseq),
        "n_params_struct": int(struct_p),
        "n_params_base_total": int(core + emb),
        "n_params_total": int(total),
        "n_params_trainable": int(trainable),
        "se3_overhead_fraction": float(struct_p) / float(max(1, core + emb)),
        "struct_overhead_fraction": float(struct_p) / float(max(1, core + emb)),
    }
