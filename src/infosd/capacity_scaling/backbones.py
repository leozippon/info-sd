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

try:
    from flash_attn import flash_attn_varlen_func
except ModuleNotFoundError as exc:
    if exc.name != "flash_attn":
        raise
    flash_attn_varlen_func = None

from .data import (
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
    vocab_size: int = VOCAB_SIZE
    prior_vocab_size: int = 0

    def __post_init__(self):
        if not 2 <= self.vocab_size <= 256 or self.prior_vocab_size < 0:
            raise ValueError("Invalid vocabulary size")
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
    heads = (cfg.vocab_size + 2) + cfg.vocab_size + 1
    if cfg.prior_vocab_size:
        heads += cfg.prior_vocab_size + 1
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


def _grouped_swiglu(picked, w_gate_up, w_down, ends):
    up = w_gate_up.to(picked.dtype).transpose(1, 2)
    down = w_down.to(picked.dtype).transpose(1, 2)
    gate, val = torch._grouped_mm(picked, up, offs=ends).chunk(2, dim=-1)
    return torch._grouped_mm(F.silu(gate) * val, down, offs=ends)


# PyTorch 2.9's grouped GEMM meta kernel only accepts BF16. Keep the native
# FP16 and FP32 kernels without changing precision or reading offsets on the host.
_eager_grouped_swiglu = torch.compiler.disable(_grouped_swiglu)


def _dispatch_experts(tokens, expert, weights, w_gate_up, w_down):
    if tokens.numel() == 0:
        return torch.zeros_like(tokens)

    n_experts = w_gate_up.size(0)
    top_k = expert.size(1)
    d = tokens.size(-1)
    flat_exp = expert.reshape(-1)
    order = flat_exp.argsort()
    sorted_exp = flat_exp.index_select(0, order)
    # End offsets include empty experts. No host read of the busiest expert's
    # size, padding to that size, or dropped assignments.
    ends = torch.searchsorted(sorted_exp, torch.arange(n_experts, device=tokens.device), right=True, out_int32=True)
    picked = tokens.index_select(0, order // top_k)
    dtype = picked.dtype
    if hasattr(torch, "_grouped_mm") and dtype in (torch.float16, torch.bfloat16, torch.float32):
        grouped = _grouped_swiglu if dtype == torch.bfloat16 else _eager_grouped_swiglu
        sorted_out = grouped(picked, w_gate_up, w_down, ends)
    else:
        # Double precision and builds without grouped GEMM still accept the padded API.
        chunks = picked.split(ends.diff(prepend=ends.new_zeros(1)).tolist())
        outputs = []
        for chunk, up, down in zip(chunks, w_gate_up, w_down, strict=True):
            gate, val = F.linear(chunk, up.to(dtype)).chunk(2, dim=-1)
            outputs.append(F.linear(F.silu(gate) * val, down.to(dtype)))
        sorted_out = torch.cat(outputs)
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

        mixed = _dispatch_experts(tokens.to(logits.dtype), expert, weights, self.w_gate_up, self.w_down)
        result = mixed.view_as(x).to(x.dtype) * mask_3d
        return result, penalty


def _flash_varlen(q, k, v, packed, causal):
    cu, _, length = packed
    if flash_attn_varlen_func is not None:
        return flash_attn_varlen_func(q, k, v, cu, cu, length, length, causal=causal)
    # Same varlen operator as jagged SDPA. Its autograd kernel uses the saved
    # log-sum-exp and offsets, without constructing nested tensors per layer.
    return torch.ops.aten._flash_attention_forward(
        q, k, v, cu, cu, length, length, 0.0, causal, False
    )[0]


def _pad_tokens(x, valid, indices):
    out = x.new_zeros(valid.numel(), *x.shape[1:])
    return out.index_copy_(0, indices, x).view(*valid.shape, *x.shape[1:])


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg.d_model, cfg.head_dim
        self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(h)
        self.k_norm = RMSNorm(h)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.causal = cfg.objective == "ar"

    def forward(self, x, valid, rope, has_pad, attention_bias, packed, padded_indices):
        q, k, v = self.qkv(x).view(*x.shape[:-1], 3, -1, self.h).unbind(-3)
        cos, sin = rope

        def rotate(t):
            a, b = t.chunk(2, -1)
            return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(v.dtype)

        q, k = rotate(self.q_norm(q)), rotate(self.k_norm(k))
        if packed is not None and valid is None:
            y = _flash_varlen(q, k, v, packed, self.causal)
        else:
            if packed is not None:
                q, k, v = (_pad_tokens(t, valid, padded_indices) for t in (q, k, v))
            elif has_pad:
                mask = valid[..., None, None]
                q, k, v = q * mask, k * mask, v * mask
            # Right padding cannot affect an earlier causal prediction.
            backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
            if attention_bias is None or not q.is_cuda:
                backends.append(SDPBackend.FLASH_ATTENTION)
            with sdpa_kernel(backends):
                y = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                    attn_mask=attention_bias, is_causal=self.causal,
                ).transpose(1, 2)
            if packed is not None:
                y = y.flatten(0, 1).index_select(0, padded_indices)
            elif has_pad:
                y = y * mask
        return self.out_proj(y.reshape_as(x))


class GatedConv(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        d = cfg.d_model
        dilation = 4 ** (layer % 4)
        self.padding = (6 * dilation, 0) if cfg.objective == "ar" else (3 * dilation, 3 * dilation)
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.conv = nn.Conv1d(d, d, 7, groups=d, dilation=dilation, bias=True)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, valid_mask, rope, has_pad, attention_bias, packed, padded_indices):
        if packed is not None:
            x = _pad_tokens(x, valid_mask, padded_indices)
        mask = valid_mask.unsqueeze(-1)
        u, v = self.in_proj(x * mask).chunk(2, -1)
        padded = F.pad((u * mask).transpose(1, 2), self.padding)
        conv_u = self.conv(padded).transpose(1, 2) * mask
        out = self.out_proj(conv_u * F.silu(v))
        return out.flatten(0, 1).index_select(0, padded_indices) if packed is not None else out


class Block(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        d = cfg.d_model
        self.dropout = cfg.dropout
        self.mix_norm = RMSNorm(d)
        self.ff_norm = RMSNorm(d)
        self.mixer = GatedConv(cfg, layer) if cfg.arch == "gated_conv" else Attention(cfg)
        self.ff = SparseMoE(d, cfg.d_ff, cfg.n_experts) if cfg.arch == "sparse_moe" else SwiGLU(d, cfg.d_ff)

    def _dropout(self, x, padding):
        if not self.training or not self.dropout:
            return x
        if padding is None:
            return F.dropout(x, self.dropout)
        size, indices = padding
        padded = x.new_zeros((size, x.size(-1))).index_copy_(0, indices, x)
        return F.dropout(padded, self.dropout).index_select(0, indices)

    def forward(self, x, valid_mask, rope, has_pad, attention_bias, packed, padded_indices, dropout_padding):
        mixed = self.mixer(self.mix_norm(x), valid_mask, rope, has_pad, attention_bias, packed, padded_indices)
        x = x + self._dropout(mixed, dropout_padding)
        if packed is None:
            x = x * valid_mask.unsqueeze(-1)
        if isinstance(self.ff, SparseMoE):
            mask = valid_mask if packed is None else torch.ones(x.size(0), dtype=torch.bool, device=x.device)
            y, penalty = self.ff(self.ff_norm(x), mask)
        else:
            y, penalty = self.ff(self.ff_norm(x)), 0.0
        x = x + self._dropout(y, dropout_padding)
        return (x if packed is not None else x * valid_mask.unsqueeze(-1)), penalty


class Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.base_prior = None
        d = cfg.d_model
        if cfg.arch != "gated_conv":
            self._set_rope(cfg.max_seq_len)
        self.tok_emb = nn.Embedding(cfg.vocab_size + 2, d, padding_idx=cfg.vocab_size)
        if cfg.prior_vocab_size:
            self.prior_emb = nn.Embedding(cfg.prior_vocab_size + 1, d, padding_idx=cfg.prior_vocab_size)
        if cfg.use_input_3di:
            self.struct_3di = nn.Embedding(STRUCT_3DI_VOCAB, d, padding_idx=STRUCT_3DI_PAD_ID)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        if cfg.use_aux_coarse:
            self.coarse_head = nn.Linear(d, 5, bias=False)
        if cfg.use_aux_3di:
            self.struct_head = nn.Linear(d, 20, bias=False)

    def set_base_prior(self, prior):
        """Attach an objective-matched frozen AA20 prior."""
        if prior is not None:
            from .explicit_priors import canonical_prior_kind

            if self.config.vocab_size != VOCAB_SIZE:
                raise ValueError("A base prior requires the protein alphabet")
            if any(True for _ in prior.parameters()):
                raise ValueError("A base prior must have zero parameters")
            if (canonical_prior_kind(prior.meta.get("kind", "")) != "unigram"
                    and prior.meta.get("objective", "ar") != self.config.objective):
                raise ValueError("Prior objective mismatch between AR model and MLM model")
            prior.to(self.tok_emb.weight.device)
        self.base_prior = prior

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
        prior_channel=None,
        targets=None,
        packed=None,
        return_base_offset=False,
    ):
        """Return sequence logits for inference, or a scalar optimization loss with targets."""
        cfg = self.config
        if input_ids.ndim != (1 if packed is not None else 2):
            raise ValueError("Packed 1D inputs require a packed layout")
        if packed is None and valid_mask is None:
            valid_mask = input_ids != cfg.vocab_size
        x = self.tok_emb(input_ids)
        if cfg.prior_vocab_size:
            if prior_channel is None:
                raise ValueError("Missing prior conditioning")
            x = x + self.prior_emb(prior_channel)
        if cfg.use_input_3di:
            if struct_3di is None:
                raise ValueError("Missing 3Di conditioning")
            x = x + self.struct_3di(struct_3di)
        dtype = x.dtype
        if dtype != torch.float64 and torch.is_autocast_enabled(x.device.type):
            dtype = torch.get_autocast_dtype(x.device.type)
        # Embeddings stay FP32 under autocast. Inductor can fuse the residual
        # with a linear projection into addmm, whose inputs must match.
        if x.dtype != dtype:
            x = x.to(dtype)
        padded_indices = dropout_padding = None
        if packed is None:
            x = x * valid_mask.unsqueeze(-1)
            length = x.size(1)
        else:
            length = packed.max_seqlen
            valid_mask = None
            width = (length + 7) // 8 * 8
            if self.training and cfg.dropout:
                # Draw dropout in the original coordinates to preserve both masks
                # and the RNG state used by the next microbatch.
                batch = packed.cu_seqlens.numel() - 1
                if input_ids.numel() != batch * length:
                    linear = torch.arange(input_ids.numel(), dtype=torch.int32, device=x.device)
                    rows = torch.searchsorted(packed.cu_seqlens[1:], linear, right=True)
                    dropout_padding = batch * width, rows * width + packed.positions
            # Keep the token count explicit so packing and its backward pass compile without
            # data-dependent shapes. Reuse the same map for every mixer.
            if cfg.arch == "gated_conv" or not x.is_cuda or dtype not in (torch.float16, torch.bfloat16):
                valid_mask = torch.arange(width, device=x.device) < packed.cu_seqlens.diff()[:, None]
                padded_indices = torch.nonzero_static(valid_mask.flatten(), size=input_ids.numel()).flatten()
            has_pad = valid_mask is not None
        rope = attention_bias = None
        if cfg.arch != "gated_conv":
            if length > self.rope_cos.size(0):
                self._set_rope(length, x.device)
            positions = slice(None, length) if packed is None else packed.positions
            rope = self.rope_cos[positions, None], self.rope_sin[positions, None]
            if has_pad and cfg.objective != "ar":
                # Match the QKV linear projection under autocast, including BF16 rounding of the bias.
                attention_bias = (~valid_mask[:, None, None, :]).to(dtype) * -1e4
        penalty = 0.0
        for layer in self.layers:
            x, aux = layer(x, valid_mask, rope, has_pad, attention_bias, packed, padded_indices, dropout_padding)
            penalty = penalty + aux
        if loss_mask is not None:
            loss_indices = torch.arange(input_ids.numel(), device=x.device)[loss_mask.flatten()]
        if loss_indices is not None:
            x = x.reshape(-1, x.size(-1)).index_select(0, loss_indices)
        h = self.norm(x)
        logits = self.lm_head(h)
        if self.base_prior is not None:
            base = self.base_prior(input_ids, packed=packed, loss_indices=loss_indices)
            if targets is None and return_base_offset:
                return logits, base
            logits = logits.float() + base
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
