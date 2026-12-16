"""Matched total-parameter ladders for three sequence model families."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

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
        (5, 160, 40, 512),
        (6, 224, 56, 576),
        (8, 272, 16, 704),
        (11, 320, 64, 896),
        (13, 432, 48, 1088),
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

    def forward(self, x, indices):
        tokens = x.flatten(0, 1).index_select(0, indices)
        logits = self.router(tokens)
        probs = logits.float().softmax(-1)
        weights, expert = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        order = expert.flatten().argsort()
        sorted_exp = expert.flatten()[order]
        if sorted_exp.is_cuda:
            # Fixed-size bincount avoids the CUDA max-to-host read used to
            # allocate a dynamically sized histogram.
            counts = sorted_exp.new_zeros(self.n_experts)
            counts.scatter_add_(0, sorted_exp, torch.ones_like(sorted_exp))
        else:
            counts = torch.bincount(sorted_exp, minlength=self.n_experts)
        offs = counts.cumsum(0).to(torch.int32)
        balance = self.n_experts * (probs.mean(0) * (counts / expert.numel())).sum()
        penalty = 1e-2 * balance + 1e-4 * logits.float().logsumexp(-1).square().mean()
        picked = tokens.index_select(0, order // self.top_k).to(logits.dtype)
        if picked.is_cuda and picked.dtype == torch.bfloat16:
            # Align the smallest expert without adding trainable parameters.
            d = picked.size(-1)
            pad = -d % 8
            up = (
                F.pad(self.w_gate_up.to(picked.dtype), (0, pad, 0, 2 * pad))
                if pad
                else self.w_gate_up.to(picked.dtype)
            )
            down = (
                F.pad(self.w_down.to(picked.dtype), (0, pad, 0, pad)) if pad else self.w_down.to(picked.dtype)
            )
            projected = torch._grouped_mm(F.pad(picked, (0, pad)) if pad else picked, up.mT, offs=offs)
            gate, value = projected[:, : 2 * d].chunk(2, -1)
            hidden = F.silu(gate) * value
            out = torch._grouped_mm(F.pad(hidden, (0, pad)) if pad else hidden, down.mT, offs=offs)[:, :d]
        else:
            pieces = []
            for e, part in enumerate(picked.split(counts.tolist())):
                gate, value = F.linear(part, self.w_gate_up[e]).chunk(2, -1)
                pieces.append(F.linear(F.silu(gate) * value, self.w_down[e]))
            out = torch.cat(pieces)
        routed = out.new_empty(out.shape).index_copy_(0, order, out)
        mixed = (routed.view(*weights.shape, -1) * weights.to(out.dtype).unsqueeze(-1)).sum(1)
        result = torch.zeros_like(x).flatten(0, 1).index_copy_(0, indices, mixed.to(x.dtype))
        return result.view_as(x), penalty


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg.d_model, cfg.head_dim
        self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = nn.RMSNorm(h)
        self.k_norm = nn.RMSNorm(h)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.causal = cfg.objective == "ar"

    def forward(self, x, valid, has_pad, rope):
        batch, length, d = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, -1, self.h).unbind(2)
        cos, sin = rope

        def rotate(t):
            a, b = t.transpose(1, 2).chunk(2, -1)
            return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(v.dtype)

        qr = rotate(self.q_norm(q))
        kr = rotate(self.k_norm(k))
        vt = v.transpose(1, 2)
        mask = valid[:, None, None, :] if has_pad and not self.causal else None
        y = F.scaled_dot_product_attention(qr, kr, vt, attn_mask=mask, is_causal=self.causal)
        return self.out_proj(y.transpose(1, 2).reshape(batch, length, d))


class GatedConv(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        d = cfg.d_model
        dilation = 4 ** (layer % 4)
        self.padding = (6 * dilation, 0) if cfg.objective == "ar" else (3 * dilation, 3 * dilation)
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.conv = nn.Conv1d(d, d, 7, groups=d, dilation=dilation, bias=True)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, valid, has_pad, rope):
        mask = valid.unsqueeze(-1)
        u, v = self.in_proj(x * mask).chunk(2, -1)
        padded = F.pad((u * mask).transpose(1, 2), self.padding)
        conv_u = self.conv(padded).transpose(1, 2) * mask
        return self.out_proj(conv_u * F.silu(v))


class Block(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        d = cfg.d_model
        self.mix_norm = nn.RMSNorm(d)
        self.ff_norm = nn.RMSNorm(d)
        self.mixer = GatedConv(cfg, layer) if cfg.arch == "gated_conv" else Attention(cfg)
        self.ff = SparseMoE(d) if cfg.arch == "sparse_moe" else SwiGLU(d, cfg.d_ff)

    def forward(self, x, valid, indices, has_pad, rope):
        x = x + self.mixer(self.mix_norm(x), valid, has_pad, rope)
        if isinstance(self.ff, SparseMoE):
            y, penalty = self.ff(self.ff_norm(x), indices)
            return x + y, penalty
        return x + self.ff(self.ff_norm(x)), 0.0


class Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        d = cfg.d_model
        self.tok_emb = nn.Embedding(INPUT_VOCAB_SIZE, d, padding_idx=PAD_TOKEN_ID)
        if cfg.use_input_3di:
            self.struct_3di = nn.Embedding(STRUCT_3DI_VOCAB, d, padding_idx=STRUCT_3DI_PAD_ID)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = nn.RMSNorm(d)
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
        has_pad=True,
        loss_indices=None,
        loss_mask=None,
        struct_3di=None,
        targets=None,
    ):
        """Return sequence logits for inference, or a scalar optimization loss with targets."""
        cfg = self.config
        if valid_mask is None:
            valid_mask = input_ids != PAD_TOKEN_ID
        if valid_indices is None and cfg.arch == "sparse_moe":
            valid_indices = torch.arange(input_ids.numel(), device=input_ids.device)[valid_mask.flatten()]
        x = self.tok_emb(input_ids)
        if cfg.use_input_3di:
            if struct_3di is None:
                raise ValueError("Missing 3Di conditioning")
            x = x + self.struct_3di(struct_3di)
        rope = None
        if cfg.arch != "gated_conv":
            freq = 10000.0 ** (-torch.arange(0, cfg.head_dim, 2, device=x.device).float() / cfg.head_dim)
            angle = torch.arange(x.size(1), device=x.device)[:, None] * freq
            rope = angle.cos(), angle.sin()
        penalty = 0.0
        for layer in self.layers:
            x, aux = layer(x, valid_mask, valid_indices, has_pad, rope)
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
