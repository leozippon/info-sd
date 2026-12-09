"""Unified modular Transformer backbone supporting Dense, Engram, Looped, AttnRes, mHC, ValRes, GatedAttn, and MoE."""
from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .engram import ContextGatedEngramBlock
from .looped import LoopedCoreController
from .residual_routing import (
    AttnResEvalAccumulator,
    FineGrainedSwiGLUMoE,
    MHCReadoutPool,
    MHCSublayerConnector,
    attnres_depth_aggregate,
    attnres_key_rmsnorm,
)
from .spec import (
    ArchitectureSpec,
    DEFAULT_MAX_SEQ_LEN,
    INPUT_VOCAB_SIZE,
    PAD_TOKEN_ID,
    VOCAB_AA,
    build_architecture_spec,
    canonicalize_objective,
)


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization with float32 variance calculation."""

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
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def precompute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute float32 rotary position embedding tables of shape (1, 1, seq_len, head_dim)."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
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
    """Apply RoPE in float32 and cast back to q/k dtype so SDPA dtypes match v."""
    target_dtype = q.dtype
    q_f = q.float()
    k_f = k.float()
    q_rot = (q_f * cos + _rotate_half(q_f) * sin).to(dtype=target_dtype)
    k_rot = (k_f * cos + _rotate_half(k_f) * sin).to(dtype=target_dtype)
    return q_rot, k_rot


class ModularSelfAttention(nn.Module):
    """Standard full multi-head self-attention (zero KV compression) with optional ValRes & GatedAttn."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        layer_idx: int,
        is_causal: bool,
        use_value_residual: bool = False,
        attn_gate_mode: str = "none",
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.layer_idx = int(layer_idx)
        self.is_causal = bool(is_causal)
        self.use_value_residual = bool(use_value_residual and self.layer_idx > 0)
        self.attn_gate_mode = str(attn_gate_mode)

        self.W_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.W_o = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)

        if self.use_value_residual:
            # Learned per-head mixing logit w_l: V_l <- (1 - sigmoid(w_l)) * V_l + sigmoid(w_l) * V_0
            self.val_res_logit = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        else:
            self.register_parameter("val_res_logit", None)

        if self.attn_gate_mode == "headwise":
            self.W_attn_gate = nn.Linear(self.d_model, self.n_heads, bias=False)
        elif self.attn_gate_mode == "elementwise":
            self.W_attn_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        else:
            self.W_attn_gate = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        qkv = self.W_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        next_v0 = v if v0 is None else v0
        if self.use_value_residual and v0 is not None:
            assert self.val_res_logit is not None
            lam = torch.sigmoid(self.val_res_logit.float()).view(1, self.n_heads, 1, 1).to(dtype=v.dtype)
            v = (1.0 - lam) * v + lam * v0.to(dtype=v.dtype)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if sdpa_mask is not None:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=sdpa_mask,
                dropout_p=0.0,
                is_causal=False,
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=0.0,
                is_causal=self.is_causal,
            )

        if self.W_attn_gate is not None:
            if self.attn_gate_mode == "headwise":
                # (B, T, H) -> (B, H, T, 1)
                gate = torch.sigmoid(self.W_attn_gate(x)).transpose(1, 2).unsqueeze(-1)
                attn_out = attn_out * gate.to(dtype=attn_out.dtype)
                flat_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            else:
                flat_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
                gate = torch.sigmoid(self.W_attn_gate(x)).to(dtype=flat_out.dtype)
                flat_out = flat_out * gate
        else:
            flat_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

        return self.W_o(flat_out), next_v0


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU feed-forward network with zero dropout."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.W_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.W_gate_up(x).chunk(2, dim=-1)
        return self.W_down(F.silu(gate) * up)


class ModularTransformerBlock(nn.Module):
    """Pre-LN Transformer block supporting standard, AttnRes, or mHC streams, Engram lookup, and SwiGLU/MoE."""

    def __init__(
        self,
        *,
        layer_idx: int,
        n_layers_total: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        is_causal: bool,
        arch_spec: ArchitectureSpec,
        engram_target_params: int = 0,
        attach_engram: bool = False,
        attach_moe: bool = False,
        is_loop_core_block: bool = False,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.use_mhc = bool(arch_spec.routing.mhc.enabled)
        self.use_attnres = bool(arch_spec.routing.attnres.enabled)
        self.attach_engram = bool(attach_engram)
        self.attach_moe = bool(attach_moe)
        self.attnres_step_indep = bool(
            self.use_attnres
            and is_loop_core_block
            and arch_spec.looped.enabled
            and not arch_spec.routing.attnres.loop_share_queries
        )
        self.attnres_max_loop_steps = (
            int(arch_spec.looped.max_loop_steps) if self.attnres_step_indep else 0
        )

        if self.attach_engram:
            self.engram = ContextGatedEngramBlock(
                d_model=d_model,
                config=arch_spec.engram,
                target_table_params=engram_target_params,
                is_causal=is_causal,
                n_layers_total=n_layers_total,
                layer_idx=layer_idx,
                norm_eps=norm_eps,
            )
            if self.use_mhc:
                self.mhc_engram = MHCSublayerConnector(
                    arch_spec.routing.mhc,
                    sublayer_idx=3 * layer_idx,
                )
            else:
                self.mhc_engram = None
        else:
            self.engram = None
            self.mhc_engram = None

        self.attn_norm = RMSNorm(d_model, eps=norm_eps)
        self.attn = ModularSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            layer_idx=layer_idx,
            is_causal=is_causal,
            use_value_residual=arch_spec.routing.use_value_residual,
            attn_gate_mode=arch_spec.routing.attn_gate_mode,
            norm_eps=norm_eps,
        )

        self.ffn_norm = RMSNorm(d_model, eps=norm_eps)
        if self.attach_moe:
            d_ff_exp = arch_spec.routing.resolved_d_ff_expert(d_ff)
            self.ffn: nn.Module = FineGrainedSwiGLUMoE(
                d_model=d_model,
                n_experts=arch_spec.routing.moe_n_experts,
                top_k=arch_spec.routing.moe_top_k,
                d_ff_expert=d_ff_exp,
                bias_update_rate=arch_spec.routing.moe_bias_update_rate,
                n_layers_total=n_layers_total,
            )
        else:
            self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff)

        if self.use_mhc:
            self.mhc_attn = MHCSublayerConnector(
                arch_spec.routing.mhc,
                sublayer_idx=2 * layer_idx,
            )
            self.mhc_ffn = MHCSublayerConnector(
                arch_spec.routing.mhc,
                sublayer_idx=2 * layer_idx + 1,
            )
        else:
            self.mhc_attn = None
            self.mhc_ffn = None

        if self.use_attnres:
            if self.attnres_step_indep:
                if self.attach_engram:
                    self.attnres_loop_query_engram = nn.Parameter(
                        torch.zeros(self.attnres_max_loop_steps, d_model, dtype=torch.float32)
                    )
                self.attnres_loop_query_attn = nn.Parameter(
                    torch.zeros(self.attnres_max_loop_steps, d_model, dtype=torch.float32)
                )
                self.attnres_loop_query_ffn = nn.Parameter(
                    torch.zeros(self.attnres_max_loop_steps, d_model, dtype=torch.float32)
                )
            else:
                if self.attach_engram:
                    self.attnres_query_engram = nn.Parameter(
                        torch.zeros(d_model, dtype=torch.float32)
                    )
                self.attnres_query_attn = nn.Parameter(
                    torch.zeros(d_model, dtype=torch.float32)
                )
                self.attnres_query_ffn = nn.Parameter(
                    torch.zeros(d_model, dtype=torch.float32)
                )

    def get_attnres_query(
        self,
        kind: str,
        *,
        step_idx: int | None,
        device: torch.device,
    ) -> torch.Tensor:
        if self.attnres_step_indep:
            if step_idx is None:
                raise ValueError("step_idx is required for step-independent looped AttnRes query")
            q_mat: torch.Tensor = getattr(self, f"attnres_loop_query_{kind}")
            one_hot = F.one_hot(
                torch.tensor(step_idx, device=device, dtype=torch.long),
                num_classes=self.attnres_max_loop_steps,
            ).to(dtype=torch.float32)
            # Keep the DDP-safe dense gradient without rounding the selected row.
            with torch.autocast(q_mat.device.type, enabled=False):
                return one_hot @ q_mat.float()
        return getattr(self, f"attnres_query_{kind}")

    def run_engram_sublayer(
        self,
        h_in: torch.Tensor,
        input_ids: torch.Tensor,
        valid_token_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.engram is not None
        return self.engram(h_in, input_ids, attention_mask=valid_token_mask)

    def run_attn_sublayer(
        self,
        h_in: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None,
        v0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.attn(self.attn_norm(h_in), cos, sin, sdpa_mask=sdpa_mask, v0=v0)

    def run_ffn_sublayer(
        self,
        h_in: torch.Tensor,
        valid_token_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if isinstance(self.ffn, FineGrainedSwiGLUMoE):
            return self.ffn(self.ffn_norm(h_in), valid_token_mask=valid_token_mask)
        return self.ffn(self.ffn_norm(h_in))

    def forward(
        self,
        state: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        input_ids: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
        valid_token_mask: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_mhc:
            x = state
            if self.engram is not None:
                x = x + self.engram(x, input_ids, attention_mask=valid_token_mask)
            attn_out, next_v0 = self.attn(self.attn_norm(x), cos, sin, sdpa_mask=sdpa_mask, v0=v0)
            x = x + attn_out
            if isinstance(self.ffn, FineGrainedSwiGLUMoE):
                x = x + self.ffn(self.ffn_norm(x), valid_token_mask=valid_token_mask)
            else:
                x = x + self.ffn(self.ffn_norm(x))
            return x, next_v0

        # Multi-stream mHC mode: state has shape (B, T, n_s, d)
        h_streams = state
        if self.engram is not None:
            assert self.mhc_engram is not None
            h_ctx = self.mhc_engram.aggregate_input(h_streams)
            eng_out = self.engram(h_ctx, input_ids, attention_mask=valid_token_mask)
            h_streams = self.mhc_engram.mix_and_update(h_streams, eng_out)

        assert self.mhc_attn is not None and self.mhc_ffn is not None
        attn_in = self.mhc_attn.aggregate_input(h_streams)
        attn_out, next_v0 = self.attn(self.attn_norm(attn_in), cos, sin, sdpa_mask=sdpa_mask, v0=v0)
        h_streams = self.mhc_attn.mix_and_update(h_streams, attn_out)

        ffn_in = self.mhc_ffn.aggregate_input(h_streams)
        if isinstance(self.ffn, FineGrainedSwiGLUMoE):
            ffn_out = self.ffn(self.ffn_norm(ffn_in), valid_token_mask=valid_token_mask)
        else:
            ffn_out = self.ffn(self.ffn_norm(ffn_in))
        h_streams = self.mhc_ffn.mix_and_update(h_streams, ffn_out)
        return h_streams, next_v0


class ArchitectureTransformer(nn.Module):
    """Unified Transformer supporting AR, MLM-{15,30,50}%, and MDM across 1.5/1.6/1.7/2.1."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(
        self,
        arch_spec: ArchitectureSpec | str,
        objective: str,
        *,
        scale_id: str = "35m",
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        input_vocab_size: int = INPUT_VOCAB_SIZE,
        output_vocab_size: int = VOCAB_AA,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(arch_spec, str):
            arch_spec = build_architecture_spec(arch_spec, scale_id=scale_id)
        canon_obj = canonicalize_objective(objective)

        self.arch_spec = arch_spec
        self.spec = arch_spec.scale
        self.objective = canon_obj
        self.max_seq_len = int(max_seq_len)
        self.input_vocab_size = int(input_vocab_size)
        self.output_vocab_size = int(output_vocab_size)
        self.rope_base = float(rope_base)
        self.is_causal = canon_obj == "ar"
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.use_mhc = bool(arch_spec.routing.mhc.enabled)
        self.use_attnres = bool(arch_spec.routing.attnres.enabled)

        n_layers = self.spec.n_layers
        p_core_dense = self.spec.exact_non_embedding_params

        if arch_spec.looped.enabled:
            self.stem_layers, self.core_layers, self.readout_layers = (
                arch_spec.looped.resolved_partition(n_layers)
            )
        else:
            self.stem_layers = n_layers
            self.core_layers = 0
            self.readout_layers = 0

        if arch_spec.engram.enabled:
            engram_layers = set(arch_spec.engram.resolved_inject_layers(n_layers))
            total_engram_budget = int(round(float(arch_spec.engram.table_multiplier) * float(p_core_dense)))
            per_layer_engram = max(128, total_engram_budget // max(1, len(engram_layers)))
        else:
            engram_layers = set()
            per_layer_engram = 0

        moe_layers = set(arch_spec.routing.resolved_moe_layers(n_layers))
        core_layer_set = (
            set(range(self.stem_layers, self.stem_layers + self.core_layers))
            if arch_spec.looped.enabled
            else set()
        )

        self.tok_emb = nn.Embedding(self.input_vocab_size, self.spec.d_model)
        self.blocks = nn.ModuleList(
            [
                ModularTransformerBlock(
                    layer_idx=idx,
                    n_layers_total=n_layers,
                    d_model=self.spec.d_model,
                    n_heads=self.spec.n_heads,
                    d_ff=self.spec.d_ff,
                    is_causal=self.is_causal,
                    arch_spec=arch_spec,
                    engram_target_params=per_layer_engram if idx in engram_layers else 0,
                    attach_engram=(idx in engram_layers),
                    attach_moe=(idx in moe_layers),
                    is_loop_core_block=(idx in core_layer_set),
                    norm_eps=norm_eps,
                )
                for idx in range(n_layers)
            ]
        )

        if arch_spec.looped.enabled:
            self.loop_controller: LoopedCoreController | None = LoopedCoreController(
                self.spec.d_model,
                arch_spec.looped,
            )
        else:
            self.loop_controller = None

        if self.use_mhc:
            self.mhc_readout: MHCReadoutPool | None = MHCReadoutPool(
                n_streams=arch_spec.routing.mhc.n_streams
            )
        else:
            self.mhc_readout = None

        if self.use_attnres:
            self.attnres_readout_query: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.spec.d_model, dtype=torch.float32)
            )
            site_labels, n_exec_sublayers = self._build_attnres_site_labels()
            attnres_cfg = arch_spec.routing.attnres
            eff_n_blocks = (
                min(n_exec_sublayers, attnres_cfg.resolved_n_blocks(n_layers))
                if attnres_cfg.mode == "block"
                else None
            )
            self._attnres_eval_accum: AttnResEvalAccumulator | None = AttnResEvalAccumulator(
                mode=attnres_cfg.mode,
                n_blocks=eff_n_blocks,
                loop_share_queries=attnres_cfg.loop_share_queries,
                site_labels=site_labels,
            )
        else:
            self.attnres_readout_query = None
            self._attnres_eval_accum = None

        self.norm_f = RMSNorm(self.spec.d_model, eps=norm_eps)
        self.lm_head = nn.Linear(self.spec.d_model, self.output_vocab_size, bias=False)

        cos, sin = precompute_rope_cos_sin(
            self.max_seq_len,
            self.spec.head_dim,
            base=self.rope_base,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_backbone_weights()

    def _init_backbone_weights(self) -> None:
        base_std = 0.02
        eff_depth = self.arch_spec.looped.effective_depth(self.spec.n_layers)
        residual_std = base_std / math.sqrt(2.0 * float(max(1, eff_depth)))
        readout_std = base_std / math.sqrt(float(self.spec.d_model))

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=base_std)
        for block in self.blocks:
            assert isinstance(block, ModularTransformerBlock)
            nn.init.normal_(block.attn.W_qkv.weight, mean=0.0, std=base_std)
            nn.init.normal_(block.attn.W_o.weight, mean=0.0, std=residual_std)
            if block.attn.W_attn_gate is not None:
                nn.init.normal_(block.attn.W_attn_gate.weight, mean=0.0, std=base_std)
            if isinstance(block.ffn, SwiGLUFFN):
                nn.init.normal_(block.ffn.W_gate_up.weight, mean=0.0, std=base_std)
                nn.init.normal_(block.ffn.W_down.weight, mean=0.0, std=residual_std)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=readout_std)

    def _get_rope_tables(
        self,
        cur_seq_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cur_seq_len <= self.rope_cos.shape[2]:
            return (
                self.rope_cos[:, :, :cur_seq_len, :],
                self.rope_sin[:, :, :cur_seq_len, :],
            )
        return precompute_rope_cos_sin(
            cur_seq_len,
            self.spec.head_dim,
            base=self.rope_base,
            device=device,
        )

    def _resolve_valid_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if attention_mask is not None:
            return attention_mask.to(dtype=torch.bool)
        if self.input_vocab_size > PAD_TOKEN_ID:
            return input_ids != PAD_TOKEN_ID
        return None

    def _build_sdpa_mask(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor | None,
        *,
        right_padded: bool,
    ) -> torch.Tensor | None:
        if self.is_causal:
            if right_padded or valid_mask is None:
                return None
            cur_len = input_ids.shape[1]
            tril = torch.ones((cur_len, cur_len), dtype=torch.bool, device=input_ids.device).tril()
            mask = tril.unsqueeze(0).unsqueeze(1) & valid_mask[:, None, None, :]
            diag = torch.eye(cur_len, dtype=torch.bool, device=input_ids.device).unsqueeze(0).unsqueeze(1)
            return mask | diag

        if valid_mask is None:
            return None
        return valid_mask[:, None, None, :]

    def _run_block(
        self,
        block: ModularTransformerBlock,
        state: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        input_ids: torch.Tensor,
        sdpa_mask: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        v0: torch.Tensor | None,
        *,
        use_ckpt: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if use_ckpt:
            return activation_checkpoint(
                block,
                state,
                cos,
                sin,
                input_ids,
                sdpa_mask,
                valid_mask,
                v0,
                use_reentrant=False,
            )
        return block(
            state,
            cos,
            sin,
            input_ids,
            sdpa_mask=sdpa_mask,
            valid_token_mask=valid_mask,
            v0=v0,
        )

    def _pool_state_for_tap(self, state: torch.Tensor) -> torch.Tensor:
        if not self.use_mhc:
            return state
        assert self.mhc_readout is not None
        return self.mhc_readout(state)

    def _build_attnres_execution_stages(
        self,
    ) -> list[tuple[str, str, list[ModularTransformerBlock], int | None]]:
        """Return ordered execution stages `(tap_name, stage_prefix, blocks, step_idx)`."""
        blocks_typed = [blk for blk in self.blocks if isinstance(blk, ModularTransformerBlock)]
        if self.loop_controller is None:
            return [
                (f"block_{idx + 1}", f"b{idx + 1}", [blocks_typed[idx]], None)
                for idx in range(self.spec.n_layers)
            ]
        core_start = self.stem_layers
        core_end = self.stem_layers + self.core_layers
        core_blks = blocks_typed[core_start:core_end]
        stages: list[tuple[str, str, list[ModularTransformerBlock], int | None]] = []
        for idx in range(self.stem_layers):
            stages.append((f"stem_{idx + 1}", f"stem{idx + 1}", [blocks_typed[idx]], None))
        for step_idx in range(self.loop_controller.k_loop):
            stages.append((f"loop_{step_idx + 1}", f"loop{step_idx + 1}", core_blks, step_idx))
        for r_off, idx in enumerate(range(core_end, self.spec.n_layers)):
            stages.append((f"readout_{r_off + 1}", f"readout{r_off + 1}", [blocks_typed[idx]], None))
        return stages

    def _build_attnres_site_labels(self) -> tuple[list[str], int]:
        stages = self._build_attnres_execution_stages()
        labels: list[str] = []
        n_exec = 0
        for _, prefix, stage_blks, _ in stages:
            multi = len(stage_blks) > 1
            for b_off, blk in enumerate(stage_blks):
                blk_prefix = f"{prefix}_c{b_off + 1}" if multi else prefix
                if blk.engram is not None:
                    labels.append(f"{blk_prefix}_engram")
                    n_exec += 1
                labels.append(f"{blk_prefix}_attn")
                labels.append(f"{blk_prefix}_ffn")
                n_exec += 2
        labels.append("final_readout")
        return labels, n_exec

    def reset_attnres_eval_stats(self, max_batches: int = 16) -> None:
        """Reset eval-only depth-attention weight and entropy accumulators."""
        if self._attnres_eval_accum is not None:
            self._attnres_eval_accum.reset(max_batches=max_batches)

    def freeze_attnres_eval_stats(self) -> None:
        """Freeze eval-only depth-attention statistics so probe passes do not overwrite them."""
        if self._attnres_eval_accum is not None:
            self._attnres_eval_accum.freeze()

    def _forward_attnres_with_layer_taps(
        self,
        input_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid_mask: torch.Tensor | None,
        sdpa_mask: torch.Tensor | None,
        *,
        record_taps: bool,
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        attnres_cfg = self.arch_spec.routing.attnres
        eps = float(attnres_cfg.norm_eps)
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        emb = self.tok_emb(input_ids)
        taps: list[tuple[str, torch.Tensor]] = []
        if record_taps:
            taps.append(("emb", emb))

        stages = self._build_attnres_execution_stages()
        n_exec = sum(
            (3 if blk.engram is not None else 2)
            for _, _, stage_blks, _ in stages
            for blk in stage_blks
        )
        n_blocks = (
            min(n_exec, attnres_cfg.resolved_n_blocks(self.spec.n_layers))
            if attnres_cfg.mode == "block"
            else n_exec
        )

        record_stats = (
            self._attnres_eval_accum is not None
            and self._attnres_eval_accum.can_record(self.training)
        )

        bank: list[tuple[torch.Tensor, torch.Tensor]] = []
        partial: torch.Tensor | None = None
        mhc_bank: list[torch.Tensor] = []
        mhc_partial: torch.Tensor | None = None
        h_streams: torch.Tensor | None = None

        if not self.use_mhc:
            bank.append((emb, attnres_key_rmsnorm(emb, eps=eps)))
        else:
            n_s = self.arch_spec.routing.mhc.n_streams
            h_streams = emb.unsqueeze(2).expand(-1, -1, n_s, -1).contiguous()
            mhc_bank.append(h_streams)

        def _aggregate_site(
            cur_site_idx: int,
            query_vec: torch.Tensor,
            mhc_pooler: Callable[[torch.Tensor], torch.Tensor] | None,
        ) -> torch.Tensor:
            if not self.use_mhc:
                if attnres_cfg.mode == "full" or partial is None:
                    srcs = [pair[0] for pair in bank]
                    keys = [pair[1] for pair in bank]
                else:
                    srcs = [pair[0] for pair in bank] + [partial]
                    keys = [pair[1] for pair in bank] + [attnres_key_rmsnorm(partial, eps=eps)]
            else:
                assert mhc_pooler is not None
                cand_streams = (
                    mhc_bank
                    if (attnres_cfg.mode == "full" or mhc_partial is None)
                    else (mhc_bank + [mhc_partial])
                )
                srcs = [mhc_pooler(u_s) for u_s in cand_streams]
                keys = [attnres_key_rmsnorm(u, eps=eps) for u in srcs]

            h_agg, alpha = attnres_depth_aggregate(query_vec, srcs, keys)
            if record_stats and self._attnres_eval_accum is not None:
                self._attnres_eval_accum.record_site(
                    cur_site_idx,
                    alpha,
                    valid_token_mask=valid_mask,
                )
            return h_agg

        v0: torch.Tensor | None = None
        sublayer_idx = 0
        site_idx = 0
        pending_tap_name: str | None = None

        for tap_name, _, stage_blks, step_idx in stages:
            if step_idx is not None:
                assert self.loop_controller is not None
                step_emb, step_gate = self.loop_controller.step_embedding_and_gate(
                    step_idx,
                    dtype=emb.dtype,
                    device=emb.device,
                )
            else:
                step_emb = None
                step_gate = None

            for block in stage_blks:
                sublayers: list[tuple[str, MHCSublayerConnector | None]] = []
                if block.engram is not None:
                    sublayers.append(("engram", block.mhc_engram))
                sublayers.append(("attn", block.mhc_attn))
                sublayers.append(("ffn", block.mhc_ffn))

                for kind, mhc_conn in sublayers:
                    q_vec = block.get_attnres_query(kind, step_idx=step_idx, device=emb.device)
                    pooler = mhc_conn.aggregate_input if mhc_conn is not None else None
                    h_agg = _aggregate_site(site_idx, q_vec, pooler)
                    site_idx += 1

                    if record_taps and pending_tap_name is not None:
                        taps.append((pending_tap_name, h_agg))
                        pending_tap_name = None

                    h_in = (h_agg + step_emb) if step_emb is not None else h_agg

                    if kind == "engram":
                        if use_ckpt:
                            branch_out = activation_checkpoint(
                                block.run_engram_sublayer,
                                h_in,
                                input_ids,
                                valid_mask,
                                use_reentrant=False,
                            )
                        else:
                            branch_out = block.run_engram_sublayer(h_in, input_ids, valid_mask)
                    elif kind == "attn":
                        if use_ckpt:
                            branch_out, v0 = activation_checkpoint(
                                block.run_attn_sublayer,
                                h_in,
                                cos,
                                sin,
                                sdpa_mask,
                                v0,
                                use_reentrant=False,
                            )
                        else:
                            branch_out, v0 = block.run_attn_sublayer(
                                h_in,
                                cos,
                                sin,
                                sdpa_mask,
                                v0,
                            )
                    else:
                        if use_ckpt:
                            branch_out = activation_checkpoint(
                                block.run_ffn_sublayer,
                                h_in,
                                valid_mask,
                                use_reentrant=False,
                            )
                        else:
                            branch_out = block.run_ffn_sublayer(h_in, valid_mask)

                    if step_gate is not None:
                        branch_out = step_gate * branch_out

                    cur_blk_id = (sublayer_idx * n_blocks) // n_exec
                    seal_block = (sublayer_idx == n_exec - 1) or (
                        ((sublayer_idx + 1) * n_blocks) // n_exec != cur_blk_id
                    )

                    if not self.use_mhc:
                        if attnres_cfg.mode == "full":
                            bank.append((branch_out, attnres_key_rmsnorm(branch_out, eps=eps)))
                        else:
                            partial = branch_out if partial is None else (partial + branch_out)
                            if seal_block:
                                bank.append((partial, attnres_key_rmsnorm(partial, eps=eps)))
                                partial = None
                    else:
                        assert mhc_conn is not None and h_streams is not None
                        next_h_streams = mhc_conn.mix_and_update(h_streams, branch_out)
                        delta_streams = next_h_streams - h_streams
                        h_streams = next_h_streams
                        if attnres_cfg.mode == "full":
                            mhc_bank.append(delta_streams)
                        else:
                            mhc_partial = (
                                delta_streams
                                if mhc_partial is None
                                else (mhc_partial + delta_streams)
                            )
                            if seal_block:
                                mhc_bank.append(mhc_partial)
                                mhc_partial = None

                    sublayer_idx += 1

            if record_taps:
                pending_tap_name = tap_name

        assert self.attnres_readout_query is not None
        pooled = _aggregate_site(
            site_idx,
            self.attnres_readout_query,
            self.mhc_readout if self.use_mhc else None,
        )
        if record_taps and pending_tap_name is not None:
            taps.append((pending_tap_name, pooled))
            pending_tap_name = None

        if record_stats and self._attnres_eval_accum is not None:
            self._attnres_eval_accum.finish_batch()

        h_final = self.norm_f(pooled)
        if record_taps:
            taps.append(("norm_f", h_final))

        amp_device = "cuda" if h_final.is_cuda else "cpu"
        with torch.amp.autocast(amp_device, enabled=False):
            logits = F.linear(h_final.float(), self.lm_head.weight.float())
        return logits, taps

    def forward_with_layer_taps(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        right_padded: bool = True,
        record_taps: bool = True,
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        """Forward pass returning both fp32 20-AA logits and ordered hidden-state taps."""
        cur_seq_len = input_ids.shape[1]
        cos, sin = self._get_rope_tables(cur_seq_len, input_ids.device)
        valid_mask = self._resolve_valid_mask(input_ids, attention_mask)
        sdpa_mask = self._build_sdpa_mask(input_ids, valid_mask, right_padded=right_padded)

        if self.use_attnres:
            return self._forward_attnres_with_layer_taps(
                input_ids,
                cos,
                sin,
                valid_mask,
                sdpa_mask,
                record_taps=record_taps,
            )

        emb = self.tok_emb(input_ids)
        taps: list[tuple[str, torch.Tensor]] = []
        if record_taps:
            taps.append(("emb", emb))

        if self.use_mhc:
            n_s = self.arch_spec.routing.mhc.n_streams
            state: torch.Tensor = emb.unsqueeze(2).expand(-1, -1, n_s, -1).contiguous()
        else:
            state = emb

        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        v0: torch.Tensor | None = None

        if self.loop_controller is None:
            for idx, block in enumerate(self.blocks):
                assert isinstance(block, ModularTransformerBlock)
                state, v0 = self._run_block(
                    block,
                    state,
                    cos,
                    sin,
                    input_ids,
                    sdpa_mask,
                    valid_mask,
                    v0,
                    use_ckpt=use_ckpt,
                )
                if record_taps:
                    taps.append((f"block_{idx + 1}", self._pool_state_for_tap(state)))
        else:
            # 1. Shallow stem (1x)
            for idx in range(self.stem_layers):
                block = self.blocks[idx]
                assert isinstance(block, ModularTransformerBlock)
                state, v0 = self._run_block(
                    block,
                    state,
                    cos,
                    sin,
                    input_ids,
                    sdpa_mask,
                    valid_mask,
                    v0,
                    use_ckpt=use_ckpt,
                )
                if record_taps:
                    taps.append((f"stem_{idx + 1}", self._pool_state_for_tap(state)))

            # 2. Middle looped core group (k_loop x)
            core_start = self.stem_layers
            core_end = self.stem_layers + self.core_layers

            def _core_runner(
                s_in: torch.Tensor,
                cur_v0: torch.Tensor | None,
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                s_cur = s_in
                v_cur = cur_v0
                for c_idx in range(core_start, core_end):
                    c_blk = self.blocks[c_idx]
                    assert isinstance(c_blk, ModularTransformerBlock)
                    s_cur, v_cur = self._run_block(
                        c_blk,
                        s_cur,
                        cos,
                        sin,
                        input_ids,
                        sdpa_mask,
                        valid_mask,
                        v_cur,
                        use_ckpt=use_ckpt,
                    )
                return s_cur, v_cur

            state, v0, loop_taps = self.loop_controller.run_loops(
                state,
                _core_runner,
                v0=v0,
                is_multistream=self.use_mhc,
                record_taps=record_taps,
                stream_pooler=self._pool_state_for_tap if self.use_mhc else None,
            )
            if record_taps:
                taps.extend(loop_taps)

            # 3. Top readout group (1x)
            for r_offset, idx in enumerate(range(core_end, self.spec.n_layers)):
                block = self.blocks[idx]
                assert isinstance(block, ModularTransformerBlock)
                state, v0 = self._run_block(
                    block,
                    state,
                    cos,
                    sin,
                    input_ids,
                    sdpa_mask,
                    valid_mask,
                    v0,
                    use_ckpt=use_ckpt,
                )
                if record_taps:
                    taps.append((f"readout_{r_offset + 1}", self._pool_state_for_tap(state)))

        pooled = self._pool_state_for_tap(state)
        h_final = self.norm_f(pooled)
        if record_taps:
            taps.append(("norm_f", h_final))

        amp_device = "cuda" if h_final.is_cuda else "cpu"
        with torch.amp.autocast(amp_device, enabled=False):
            logits = F.linear(h_final.float(), self.lm_head.weight.float())
        return logits, taps

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        right_padded: bool = True,
    ) -> torch.Tensor:
        logits, _ = self.forward_with_layer_taps(
            input_ids,
            attention_mask=attention_mask,
            right_padded=right_padded,
            record_taps=False,
        )
        return logits

    def step_moe_router_biases(self, *, sync_ddp: bool = True) -> None:
        """Advance auxiliary-loss-free load-balancing biases across all MoE blocks."""
        for block in self.blocks:
            assert isinstance(block, ModularTransformerBlock)
            if isinstance(block.ffn, FineGrainedSwiGLUMoE):
                block.ffn.step_router_bias(sync_ddp=sync_ddp)

    def architecture_diagnostics(self) -> dict[str, Any]:
        diag: dict[str, Any] = {
            "arch_id": self.arch_spec.arch_id,
            "family": self.arch_spec.family,
            "scale_id": self.arch_spec.scale_id,
            "effective_depth": self.arch_spec.looped.effective_depth(self.spec.n_layers),
        }
        if self.loop_controller is not None:
            diag["looped"] = self.loop_controller.diagnostics()
        moe_diags: list[dict[str, Any]] = []
        for idx, block in enumerate(self.blocks):
            assert isinstance(block, ModularTransformerBlock)
            if isinstance(block.ffn, FineGrainedSwiGLUMoE):
                d = block.ffn.routing_diagnostics()
                d["layer_idx"] = idx
                moe_diags.append(d)
        if moe_diags:
            diag["moe"] = moe_diags
        if self.use_mhc:
            with torch.no_grad():
                first_blk = self.blocks[0]
                assert isinstance(first_blk, ModularTransformerBlock) and first_blk.mhc_attn is not None
                m0 = first_blk.mhc_attn.doubly_stochastic_matrix()
                diag["mhc"] = {
                    "n_streams": self.arch_spec.routing.mhc.n_streams,
                    "sinkhorn_iters": self.arch_spec.routing.mhc.sinkhorn_iters,
                    "layer0_diag_mean": float(torch.diag(m0).mean().item()),
                    "layer0_row_sum_err": float((m0.sum(dim=-1) - 1.0).abs().max().item()),
                    "layer0_col_sum_err": float((m0.sum(dim=-2) - 1.0).abs().max().item()),
                }
        if self._attnres_eval_accum is not None:
            diag["attnres"] = self._attnres_eval_accum.export_diagnostics()
        return diag


def count_architecture_parameters(model: ArchitectureTransformer) -> dict[str, int]:
    """Compute exact parameter breakdown across core compute, sparse MoE, sparse Engram, and embeddings."""
    unwrapped = model
    while hasattr(unwrapped, "module") or hasattr(unwrapped, "_orig_mod"):
        unwrapped = getattr(unwrapped, "module", getattr(unwrapped, "_orig_mod", unwrapped))

    n_emb = int(unwrapped.tok_emb.weight.numel() + unwrapped.lm_head.weight.numel())
    n_grand_total = int(sum(p.numel() for p in unwrapped.parameters()))
    n_non_emb_total = n_grand_total - n_emb

    n_sparse_engram = 0
    n_sparse_moe = 0
    for block in unwrapped.blocks:
        assert isinstance(block, ModularTransformerBlock)
        if block.engram is not None:
            n_sparse_engram += int(block.engram.exact_sparse_table_params)
        if isinstance(block.ffn, FineGrainedSwiGLUMoE):
            n_sparse_moe += int(block.ffn.exact_inactive_expert_params)

    n_core_with_moe = n_non_emb_total - n_sparse_engram
    n_active_core = n_core_with_moe - n_sparse_moe
    n_dense_ref = int(unwrapped.spec.exact_non_embedding_params)

    if unwrapped.arch_spec.arch_id == "dense":
        if n_non_emb_total != n_dense_ref:
            raise AssertionError(
                f"Dense baseline non-embedding param mismatch for {unwrapped.spec.scale_id}: "
                f"got {n_non_emb_total}, expected {n_dense_ref}"
            )

    return {
        "n_params_dense_reference": n_dense_ref,
        "n_params_active_core": int(n_active_core),
        "n_params_core": int(n_core_with_moe),
        "n_params_sparse_moe": int(n_sparse_moe),
        "n_params_sparse_engram": int(n_sparse_engram),
        "n_params_non_embedding": int(n_active_core if n_sparse_moe == 0 else n_core_with_moe),
        "n_params_non_embedding_total": int(n_non_emb_total),
        "n_params_embedding": int(n_emb),
        "n_params_total": int(n_grand_total),
    }


__all__ = [
    "ArchitectureTransformer",
    "ModularSelfAttention",
    "ModularTransformerBlock",
    "RMSNorm",
    "SwiGLUFFN",
    "apply_rotary_pos_emb",
    "count_architecture_parameters",
    "precompute_rope_cos_sin",
]
