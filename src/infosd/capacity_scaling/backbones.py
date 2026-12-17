"""Matched total-parameter ladders for three sequence model families."""

from __future__ import annotations

from dataclasses import dataclass
import math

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
LADDER_RUNGS = tuple(f"r{i:02d}" for i in range(13))

# (layers, width, head dimension, feedforward width). Expert width equals model width.
_LADDER = {
    "dense_transformer": [
        (4, 38, 38, 64),
        (4, 48, 48, 128),
        (4, 64, 64, 192),
        (4, 96, 48, 256),
        (4, 144, 48, 320),
        (5, 192, 64, 384),
        (6, 224, 56, 576),
        (8, 256, 64, 768),
        (11, 320, 64, 896),
        (13, 448, 64, 1024),
        (17, 512, 64, 1408),
        (21, 640, 64, 1856),
        (26, 832, 64, 2240),
    ],
    "sparse_moe": [
        (4, 22, 22, 22),
        (4, 32, 32, 32),
        (5, 40, 40, 40),
        (5, 56, 56, 56),
        (5, 80, 40, 80),
        (5, 112, 56, 112),
        (6, 144, 48, 144),
        (8, 176, 44, 176),
        (10, 224, 56, 224),
        (12, 288, 48, 288),
        (16, 352, 32, 352),
        (21, 432, 48, 432),
        (25, 560, 56, 560),
    ],
    "gated_conv": [
        (4, 40, 40, 64),
        (4, 48, 48, 128),
        (4, 56, 56, 256),
        (4, 88, 22, 320),
        (5, 128, 64, 320),
        (6, 160, 40, 448),
        (7, 224, 56, 512),
        (8, 288, 48, 704),
        (10, 352, 32, 960),
        (13, 448, 64, 1152),
        (16, 576, 64, 1408),
        (21, 672, 56, 1920),
        (26, 864, 48, 2368),
    ],
}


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

    def __post_init__(self):
        if not 0 <= self.dropout < 1 or (self.dropout and self.arch != "dense_transformer"):
            raise ValueError("Residual dropout requires a dense transformer and 0 <= dropout < 1")


def ladder_config(arch, rung, objective="mlm_15", **options):
    if arch not in ARCH_NAMES or objective not in ("ar", "mlm_15"):
        raise ValueError("Unsupported architecture or objective")
    return BackboneConfig(arch, rung, objective, *_LADDER[arch][LADDER_RUNGS.index(rung)], **options)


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
    n_experts = 8
    top_k = 2

    def __init__(self, d):
        super().__init__()
        self.router = nn.Linear(d, self.n_experts, bias=False)
        self.w_gate_up = nn.Parameter(torch.empty(self.n_experts, 2 * d, d))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, d, d))
        for w in (self.w_gate_up, self.w_down):
            nn.init.uniform_(w, -1 / math.sqrt(d), 1 / math.sqrt(d))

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


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg.d_model, cfg.head_dim
        self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = nn.RMSNorm(h, eps=1e-5)
        self.k_norm = nn.RMSNorm(h, eps=1e-5)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.dropout = cfg.dropout
        self.causal = cfg.objective == "ar"

    def forward(self, x, valid, rope):
        batch, length, d = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, -1, self.h).unbind(2)
        cos, sin = rope

        def rotate(t):
            a, b = t.transpose(1, 2).chunk(2, -1)
            return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(v.dtype)

        q_mask = valid[:, None, :, None]
        qr = rotate(self.q_norm(q)) * q_mask
        kr = rotate(self.k_norm(k)) * q_mask
        vt = v.transpose(1, 2) * q_mask
        if self.causal:
            y = F.scaled_dot_product_attention(qr, kr, vt, attn_mask=None, is_causal=True)
        else:
            # Avoid non-finite mask values and cuDNN's unstable bf16 backward on Hopper.
            attn_bias = torch.zeros((batch, 1, 1, length), dtype=qr.dtype, device=qr.device)
            attn_bias = attn_bias.masked_fill(~valid[:, None, None, :], -1e4)
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(qr, kr, vt, attn_mask=attn_bias, is_causal=False)
        y = y * q_mask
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

    def forward(self, x, valid_mask, rope):
        mask = valid_mask.unsqueeze(-1)
        u, v = self.in_proj(x * mask).chunk(2, -1)
        padded = F.pad((u * mask).transpose(1, 2), self.padding)
        conv_u = self.conv(padded).transpose(1, 2) * mask
        return self.out_proj(conv_u * F.silu(v))


@torch._dynamo.disable
def _eager_noncausal_attention_block(mix_norm, mixer, x, valid_mask, rope, mask_3d):
    return (x + mixer(mix_norm(x), valid_mask, rope)) * mask_3d


class Block(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        d = cfg.d_model
        self.dropout = cfg.dropout
        self.mix_norm = nn.RMSNorm(d, eps=1e-5)
        self.ff_norm = nn.RMSNorm(d, eps=1e-5)
        self.mixer = GatedConv(cfg, layer) if cfg.arch == "gated_conv" else Attention(cfg)
        self.ff = SparseMoE(d) if cfg.arch == "sparse_moe" else SwiGLU(d, cfg.d_ff)

    def forward(self, x, valid_mask, rope):
        mask_3d = valid_mask.unsqueeze(-1)
        x = x * mask_3d
        if isinstance(self.mixer, Attention) and not self.mixer.causal:
            x = _eager_noncausal_attention_block(self.mix_norm, self.mixer, x, valid_mask, rope, mask_3d)
        else:
            x = (x + self.mixer(self.mix_norm(x), valid_mask, rope)) * mask_3d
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
        self.tok_emb = nn.Embedding(INPUT_VOCAB_SIZE, d, padding_idx=PAD_TOKEN_ID)
        if cfg.use_input_3di:
            self.struct_3di = nn.Embedding(STRUCT_3DI_VOCAB, d, padding_idx=STRUCT_3DI_PAD_ID)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.lm_head = nn.Linear(d, VOCAB_SIZE, bias=False)
        if cfg.use_aux_coarse:
            self.coarse_head = nn.Linear(d, 5, bias=False)
        if cfg.use_aux_3di:
            self.struct_head = nn.Linear(d, 20, bias=False)

    def forward(
        self,
        input_ids,
        valid_mask=None,
        *,
        valid_indices=None,
        has_pad=None,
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
        rope = None
        if cfg.arch != "gated_conv":
            freq = 10000.0 ** (-torch.arange(0, cfg.head_dim, 2, device=x.device).float() / cfg.head_dim)
            angle = torch.arange(x.size(1), device=x.device)[:, None] * freq
            rope = angle.cos(), angle.sin()
        penalty = 0.0
        for layer in self.layers:
            x, aux = layer(x, valid_mask, rope)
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
        loss = F.cross_entropy(logits, labels) + penalty
        if cfg.use_aux_coarse:
            loss = loss + cfg.aux_coarse_weight * F.cross_entropy(self.coarse_head(h), coarse_targets(labels))
        if cfg.use_aux_3di:
            if struct_3di is None:
                raise ValueError("Missing 3Di targets")
            codes = struct_3di.flatten()[loss_indices]
            aux = F.cross_entropy(self.struct_head(h), codes, ignore_index=STRUCT_3DI_PAD_ID, reduction="sum")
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
