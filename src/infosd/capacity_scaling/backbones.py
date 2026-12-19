"""Matched total-parameter ladders for three sequence model families."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import chain
import math
import re
from types import MappingProxyType

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .data import (
    INPUT_VOCAB_SIZE,
    PAD_TOKEN_ID,
    STRUCT_3DI_PAD_ID,
    STRUCT_3DI_VOCAB,
    VOCAB_SIZE,
    coarse_targets,
)

ARCH_NAMES = ("dense_transformer", "sparse_moe", "gated_conv")
# Labels denote approximate dense Transformer counts. Fits use measured counts.
_SPINE = {
    "p0056k": (1, 64, 192),
    "p0110k": (2, 64, 192),
    "p0163k": (3, 64, 192),
    "p0646k": (3, 128, 384),
    "p01p07m": (5, 128, 384),
    "p02p41m": (5, 192, 576),
    "p03p85m": (8, 192, 576),
    "p06p83m": (8, 256, 768),
    "p13p3m": (10, 320, 960),
    "p23p0m": (12, 384, 1152),
    "p36p6m": (14, 448, 1344),
    "p54p6m": (16, 512, 1536),
    "p107m": (20, 640, 1920),
    "p184m": (24, 768, 2304),
    "p292m": (28, 896, 2688),
    "p436m": (32, 1024, 3072),
}
LADDER_RUNGS = tuple(_SPINE)
_LEGACY_RUNGS = MappingProxyType({
    "p0217k": (4, 64, 192),
    "p0432k": (2, 128, 384),
    "p01p45m": (3, 192, 576),
    "d64_l1_ff192": (1, 64, 192),
    "d64_l4_ff192": (4, 64, 192),
})


@dataclass(frozen=True)
class BackboneConfig:
    arch: str
    rung: str
    objective: str
    n_layers: int
    d_model: int
    head_dim: int
    d_ff: int
    use_input_3di: bool = False
    use_aux_3di: bool = False
    use_aux_coarse: bool = False
    aux_3di_weight: float = 1.0
    aux_coarse_weight: float = 1.0
    dropout: float = 0.0
    max_seq_len: int = 512
    # None partitions one dense feedforward block across the default experts (matched total).
    # A count keeps the top-k experts equal to one dense block (fixed active) and adds routed capacity.
    n_experts: int | None = None

    def __post_init__(self):
        if self.arch not in ARCH_NAMES or self.objective not in ("ar", "mlm_15"):
            raise ValueError("Unsupported architecture or objective")
        if self.d_ff != 3 * self.d_model:
            raise ValueError("Feedforward width must be three times model width")
        if self.head_dim != 64 or self.d_model % 64 or self.max_seq_len < 1:
            raise ValueError("Expected 64-dimensional heads and positive sequence length")
        if not 0 <= self.dropout < 1 or (self.dropout and self.arch != "dense_transformer"):
            raise ValueError("Residual dropout requires a dense transformer and 0 <= dropout < 1")
        if self.n_experts is not None and (
            self.arch != "sparse_moe" or type(self.n_experts) is not int or self.n_experts < SparseMoE.top_k
        ):
            raise ValueError("A fixed-active expert count requires a sparse MoE and at least top-k experts")


def _lattice_shape(d, layers, ff):
    # Adjacent widths meet at a common depth, including between independently refined brackets.
    return (d >= 64 and d % 64 == 0 and ff == 3 * d and 20 * layers <= d <= 44 * layers
            and (d < 256 or abs(d - 32 * layers) <= 32))


def ladder_config(arch, rung, objective="mlm_15", **options):
    if rung in _SPINE:
        layers, d, ff = _SPINE[rung]
    elif rung in _LEGACY_RUNGS:
        layers, d, ff = _LEGACY_RUNGS[rung]
    else:
        match = re.fullmatch(r"d([1-9][0-9]*)_l([1-9][0-9]*)_ff([1-9][0-9]*)", rung)
        if not match or not _lattice_shape(*map(int, match.groups())):
            raise ValueError(f"Invalid adaptive rung {rung}")
        d, layers, ff = map(int, match.groups())
    return BackboneConfig(arch, rung, objective, layers, d, 64, ff, **options)


def backbone_parameter_count(cfg):
    """Count lattice candidates without allocating any model tensors."""
    d = cfg.d_model
    heads = INPUT_VOCAB_SIZE + VOCAB_SIZE + 1
    heads += STRUCT_3DI_VOCAB * cfg.use_input_3di + 5 * cfg.use_aux_coarse + 20 * cfg.use_aux_3di
    mixer = 3 * d * d + 8 * d if cfg.arch == "gated_conv" else 4 * d * d + 2 * cfg.head_dim
    hidden = router = 0
    if cfg.arch == "sparse_moe":
        router, width = SparseMoE.expert_shape(cfg.d_ff, cfg.n_experts)
        hidden = router * width
    return heads * d + cfg.n_layers * (mixer + d * (2 + 3 * (hidden or cfg.d_ff) + router))


def _shape(cfg):
    return cfg.n_layers, cfg.d_model, cfg.d_ff


def _follows(left, right):
    return all(a <= b for a, b in zip(left, right, strict=True))


def _spine_counts(arch, objective, options):
    return [(backbone_parameter_count(cfg), cfg) for cfg in (
        ladder_config(arch, rung, objective, **options) for rung in LADDER_RUNGS
    )]


def _lattice(arch, upper, objective, options, spine):
    counts = [p for p, _ in spine]
    shapes = [_shape(cfg) for _, cfg in spine]
    # The smallest mixer and FF together cost at least 12 d² per layer.
    d = 64
    while 12 * d**3 / 44 <= upper:
        for layers in range(math.ceil(d / 44), d // 20 + 1):
            if not _lattice_shape(d, layers, 3 * d):
                continue
            cfg = ladder_config(arch, f"d{d}_l{layers}_ff{3 * d}", objective, **options)
            p = backbone_parameter_count(cfg)
            i = bisect_left(counts, p)
            shape = _shape(cfg)
            if ((i == 0 or _follows(shapes[i - 1], shape))
                    and (i == len(spine) or _follows(shape, shapes[i]))):
                yield p, cfg
        d += 64


def resolve_adaptive_rung(arch, target_p, objective="mlm_15", **options) -> BackboneConfig:
    if not 0 < target_p < math.inf:
        raise ValueError("Expected a finite positive parameter target")
    spine = _spine_counts(arch, objective, options)
    candidates = chain(_lattice(arch, 4 * target_p, objective, options, spine), spine)
    return min(candidates, key=lambda item: abs(math.log(item[0] / target_p)))[1]


def build_adaptive_rungs_in_bracket(arch, p_lo, p_hi, existing_ps, max_new=3):
    if not 0 < p_lo < p_hi < math.inf or max_new < 0:
        raise ValueError("Invalid turning bracket")
    # Split the largest remaining log gap first. Include new points in the exclusion zone.
    points = list(existing_ps)
    spine = _spine_counts(arch, "mlm_15", {})
    candidates = [(p, cfg) for p, cfg in _lattice(arch, p_hi, "mlm_15", {}, spine) if p_lo < p < p_hi]
    chosen = []
    for _ in range(max_new):
        candidates = [(p, cfg) for p, cfg in candidates if all(abs(p - q) >= 0.12 * q for q in points)]
        if not candidates:
            break
        edges = sorted([p_lo, p_hi, *(q for q in points if p_lo < q < p_hi)])
        gaps = sorted(zip(edges, edges[1:]), key=lambda gap: gap[1] / gap[0], reverse=True)
        for left, right in gaps:
            inside = [item for item in candidates if left < item[0] < right]
            if inside:
                p, cfg = min(inside, key=lambda item: abs(math.log(item[0] / math.sqrt(left * right))))
                points.append(p)
                chosen.append((p, cfg))
                break
    return [cfg for _, cfg in sorted(chosen, key=lambda item: item[0])]


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
        return x * scale.to(x.dtype) * self.weight.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.w_gate_up = nn.Linear(d, 2 * width, bias=False)
        self.w_down = nn.Linear(width, d, bias=False)

    def forward(self, x):
        gate, up = self.w_gate_up(x).chunk(2, -1)
        return self.w_down(F.silu(gate) * up)


@torch._dynamo.disable
def _dispatch_experts_bmm(tokens, expert, weights, w_gate_up, w_down):
    if tokens.numel() == 0:
        return torch.zeros_like(tokens)

    n_experts = w_gate_up.size(0)
    top_k = expert.size(1)
    d = tokens.size(-1)
    flat_exp = expert.reshape(-1)
    order = flat_exp.argsort()
    sorted_exp = flat_exp.index_select(0, order)
    counts = torch.bincount(sorted_exp, minlength=n_experts)
    # Size every expert for the busiest one so no assignments are dropped.
    max_c = max(64, ((int(counts.max().item()) + 63) // 64) * 64)
    starts = (counts.cumsum(0) - counts).index_select(0, sorted_exp)
    slot = torch.arange(sorted_exp.numel(), device=tokens.device) - starts
    flat_idx = sorted_exp * max_c + slot

    picked = tokens.index_select(0, order // top_k)
    dtype = picked.dtype
    buf = picked.new_zeros((n_experts * max_c, d)).index_copy(0, flat_idx, picked).view(n_experts, max_c, d)
    gate, val = torch.bmm(buf, w_gate_up.to(dtype).transpose(1, 2)).chunk(2, dim=-1)
    out_buf = torch.bmm(F.silu(gate) * val, w_down.to(dtype).transpose(1, 2)).reshape(n_experts * max_c, d)
    sorted_out = out_buf.index_select(0, flat_idx)
    routed = sorted_out.new_zeros(sorted_out.shape).index_copy(0, order, sorted_out)
    mixed = (routed.view(tokens.size(0), top_k, d) * weights.to(routed.dtype).unsqueeze(-1)).sum(dim=1)
    return mixed.to(tokens.dtype)


class SparseMoE(nn.Module):
    matched_total_experts = 8
    top_k = 2

    @classmethod
    def expert_shape(cls, width, n_experts=None):
        """Expert count and hidden width of each expert for a dense feedforward width."""
        if n_experts is None:
            # Match total FF parameters across architectures by partitioning the hidden units.
            return cls.matched_total_experts, width // cls.matched_total_experts
        # Fixed active capacity: the top-k experts together hold one dense feedforward block.
        return n_experts, width // cls.top_k

    def __init__(self, d, width, n_experts=None):
        super().__init__()
        self.n_experts, width = self.expert_shape(width, n_experts)
        self.router = nn.Linear(d, self.n_experts, bias=False)
        self.w_gate_up = nn.Parameter(torch.empty(self.n_experts, 2 * width, d))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, d, width))
        for w in (self.w_gate_up, self.w_down):
            bound = 1 / math.sqrt(w.size(-1))
            nn.init.uniform_(w, -bound, bound)

    def forward(self, x, valid_mask):
        mask_3d = valid_mask.unsqueeze(-1)
        tokens = (x * mask_3d).reshape(-1, x.size(-1))
        logits = self.router(tokens)
        probs = logits.float().softmax(-1)
        weights, expert = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)

        vf = valid_mask.reshape(-1).to(probs.dtype)
        n_valid = vf.sum().clamp_min(1.0)
        assignments = F.one_hot(expert, self.n_experts).to(probs.dtype).sum(1)
        load = (assignments * vf.unsqueeze(-1)).sum(0) / (n_valid * self.top_k)
        mean_probs = (probs * vf.unsqueeze(-1)).sum(0) / n_valid
        balance = self.n_experts * (mean_probs * load).sum()
        z_loss = (logits.float().logsumexp(-1).square() * vf).sum() / n_valid
        penalty = 1e-2 * balance + 1e-4 * z_loss

        mixed = _dispatch_experts_bmm(tokens.to(logits.dtype), expert, weights, self.w_gate_up, self.w_down)
        result = mixed.view_as(x).to(x.dtype) * mask_3d
        return result, penalty


@torch._dynamo.disable
def _padded_cuda_sdpa(q, k, v, bias):
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg.d_model, cfg.head_dim
        self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(h)
        self.k_norm = RMSNorm(h)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.dropout = cfg.dropout
        self.causal = cfg.objective == "ar"

    def forward(self, x, valid, rope, has_pad, attention_bias):
        batch, length, d = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, -1, self.h).unbind(2)
        cos, sin = rope

        def rotate(t):
            a, b = t.transpose(1, 2).chunk(2, -1)
            return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(v.dtype)

        qr, kr, vt = rotate(self.q_norm(q)), rotate(self.k_norm(k)), v.transpose(1, 2)
        if has_pad:
            mask = valid[:, None, :, None]
            qr, kr, vt = qr * mask, kr * mask, vt * mask
        if attention_bias is not None:
            if qr.is_cuda:
                y = _padded_cuda_sdpa(qr, kr, vt, attention_bias)
            else:
                y = F.scaled_dot_product_attention(qr, kr, vt, attn_mask=attention_bias, is_causal=False)
        else:
            # Right padding cannot affect an earlier causal prediction.
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(qr, kr, vt, attn_mask=None, is_causal=self.causal)
        if has_pad:
            y = y * mask
        out = self.out_proj(y.transpose(1, 2).reshape(batch, length, d))
        return F.dropout(out, self.dropout, self.training) if self.dropout else out


class GatedConv(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        d = cfg.d_model
        dilation = 4 ** (layer % 4)
        self.padding = (6 * dilation, 0) if cfg.objective == "ar" else (3 * dilation, 3 * dilation)
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.conv = nn.Conv1d(d, d, 7, groups=d, dilation=dilation, bias=True)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, valid_mask, rope, has_pad, attention_bias):
        mask = valid_mask.unsqueeze(-1)
        u, v = self.in_proj(x * mask).chunk(2, -1)
        padded = F.pad((u * mask).transpose(1, 2), self.padding)
        conv_u = self.conv(padded).transpose(1, 2) * mask
        return self.out_proj(conv_u * F.silu(v))


class Block(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        d = cfg.d_model
        self.dropout = cfg.dropout
        self.mix_norm = RMSNorm(d)
        self.ff_norm = RMSNorm(d)
        self.mixer = GatedConv(cfg, layer) if cfg.arch == "gated_conv" else Attention(cfg)
        self.ff = SparseMoE(d, cfg.d_ff, cfg.n_experts) if cfg.arch == "sparse_moe" else SwiGLU(d, cfg.d_ff)

    def forward(self, x, valid_mask, rope, has_pad, attention_bias):
        mask_3d = valid_mask.unsqueeze(-1)
        x = (x + self.mixer(self.mix_norm(x), valid_mask, rope, has_pad, attention_bias)) * mask_3d
        if isinstance(self.ff, SparseMoE):
            y, penalty = self.ff(self.ff_norm(x), valid_mask)
        else:
            y, penalty = self.ff(self.ff_norm(x)), 0.0
        if self.dropout:
            y = F.dropout(y, self.dropout, self.training)
        return (x + y) * mask_3d, penalty


class Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        d = cfg.d_model
        if cfg.arch != "gated_conv":
            self._set_rope(cfg.max_seq_len)
        self.tok_emb = nn.Embedding(INPUT_VOCAB_SIZE, d, padding_idx=PAD_TOKEN_ID)
        if cfg.use_input_3di:
            self.struct_3di = nn.Embedding(STRUCT_3DI_VOCAB, d, padding_idx=STRUCT_3DI_PAD_ID)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, VOCAB_SIZE, bias=False)
        if cfg.use_aux_coarse:
            self.coarse_head = nn.Linear(d, 5, bias=False)
        if cfg.use_aux_3di:
            self.struct_head = nn.Linear(d, 20, bias=False)

    def _set_rope(self, length, device=None):
        h = self.config.head_dim
        freq = 10000.0 ** (-torch.arange(0, h, 2, device=device).float() / h)
        angle = torch.arange(length, device=device)[:, None] * freq
        self.register_buffer("rope_cos", angle.cos())
        self.register_buffer("rope_sin", angle.sin())

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Checkpoints and screened snapshots may have grown to different lengths.
        cached = state_dict.get(prefix + "rope_cos")
        if cached is not None and cached.size(0) != self.rope_cos.size(0):
            self._set_rope(cached.size(0), self.rope_cos.device)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(
        self,
        input_ids,
        valid_mask=None,
        *,
        has_pad: bool = True,
        loss_indices=None,
        loss_mask=None,
        struct_3di=None,
        targets=None,
    ):
        """Return sequence logits for inference, or a scalar optimization loss with targets."""
        cfg = self.config
        if valid_mask is None:
            valid_mask = input_ids != PAD_TOKEN_ID
        x = self.tok_emb(input_ids)
        if cfg.use_input_3di:
            if struct_3di is None:
                raise ValueError("Missing 3Di conditioning")
            x = x + self.struct_3di(struct_3di)
        mask_3d = valid_mask.unsqueeze(-1)
        x = x * mask_3d
        rope = attention_bias = None
        if cfg.arch != "gated_conv":
            length = x.size(1)
            if length > self.rope_cos.size(0):
                self._set_rope(length, x.device)
            rope = self.rope_cos[:length], self.rope_sin[:length]
            if has_pad and cfg.objective != "ar":
                # Match the QKV linear projection under autocast, including BF16 rounding of the bias.
                dtype = x.dtype
                if dtype != torch.float64 and torch.is_autocast_enabled(x.device.type):
                    dtype = torch.get_autocast_dtype(x.device.type)
                attention_bias = (~valid_mask[:, None, None, :]).to(dtype) * -1e4
        penalty = 0.0
        for layer in self.layers:
            x, aux = layer(x, valid_mask, rope, has_pad, attention_bias)
            penalty = penalty + aux
        if loss_mask is not None:
            loss_indices = torch.arange(input_ids.numel(), device=x.device)[loss_mask.flatten()]
        if loss_indices is not None:
            x = x.flatten(0, 1).index_select(0, loss_indices)
        h = self.norm(x)
        logits = self.lm_head(h)
        if targets is None:
            return logits
        if loss_indices is None:
            raise ValueError("Training requires selected loss positions")
        labels = targets.flatten()[loss_indices]
        loss = F.cross_entropy(logits.float(), labels) + penalty
        if cfg.use_aux_coarse:
            loss = loss + cfg.aux_coarse_weight * F.cross_entropy(self.coarse_head(h).float(), coarse_targets(labels))
        if cfg.use_aux_3di:
            if struct_3di is None:
                raise ValueError("Missing 3Di targets")
            codes = struct_3di.flatten()[loss_indices]
            aux = F.cross_entropy(self.struct_head(h).float(), codes, ignore_index=STRUCT_3DI_PAD_ID, reduction="sum")
            loss = loss + cfg.aux_3di_weight * aux / (codes != STRUCT_3DI_PAD_ID).sum().clamp_min(1)
        return loss


def build_backbone(arch, rung, objective="mlm_15", **options):
    return Backbone(ladder_config(arch, rung, objective, **options))


def count_backbone_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    embeddings = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Embedding))
    inactive = sum(
        (m.w_gate_up.numel() + m.w_down.numel()) * (m.n_experts - m.top_k) // m.n_experts
        for m in model.modules()
        if isinstance(m, SparseMoE)
    )
    return dict(
        P_total=total,
        P_active=total - inactive,
        P_non_embedding=total - embeddings,
        n_layers=model.config.n_layers,
        d_model=model.config.d_model,
    )
