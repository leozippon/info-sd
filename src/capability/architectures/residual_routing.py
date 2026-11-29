"""1.7 Residual Anti-Erasure (mHC, Value Residual, Gated Attention) & Fine-Grained SwiGLU MoE."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .spec import MHCConfig


def sinkhorn_knopp_birkhoff(
    logits: torch.Tensor,
    *,
    n_iters: int = 5,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project square matrix logits onto the Birkhoff polytope of doubly-stochastic matrices.

    Applies row-stabilized exponentiation followed by ``n_iters`` alternating row and column
    normalizations in float32, yielding ``M >= 0`` with ``M @ 1 == 1``, ``1^T @ M == 1^T``,
    and spectral norm ``||M||_2 <= 1``.
    """
    if logits.ndim < 2 or logits.shape[-1] != logits.shape[-2]:
        raise ValueError(f"Sinkhorn-Knopp expects square (..., S, S) logits, got {logits.shape}")
    shifted = logits.float() - logits.float().amax(dim=-1, keepdim=True)
    mat = torch.exp(shifted)
    for _ in range(int(n_iters)):
        mat = mat / (mat.sum(dim=-1, keepdim=True) + float(eps))
        mat = mat / (mat.sum(dim=-2, keepdim=True) + float(eps))
    return mat


class MHCSublayerConnector(nn.Module):
    """Manifold-Constrained Hyper-Connection around one residual sublayer (Attn or FFN).

    Maintains ``n_s`` parallel residual streams ``H in R^{B x T x n_s x d}``, mixing streams via
    a Birkhoff doubly-stochastic matrix ``M_res`` (``T_sinkhorn = 5``) and non-negative stream
    input/output weights ``alpha_in, alpha_out >= 0`` initialized asymmetrically across sublayers
    so parallel streams specialize without permutation-symmetry collapse.
    """

    def __init__(
        self,
        config: MHCConfig,
        *,
        sublayer_idx: int,
    ) -> None:
        super().__init__()
        self.n_streams = int(config.n_streams)
        self.sinkhorn_iters = int(config.sinkhorn_iters)
        self.sublayer_idx = int(sublayer_idx)

        # Near-identity doubly-stochastic logits
        init_res = torch.eye(self.n_streams, dtype=torch.float32) * float(config.diag_init)
        self.mhc_res_logits = nn.Parameter(init_res)

        # Symmetry-broken convex input selector (alpha_in >= 0, sum == 1)
        in_logits = torch.zeros(self.n_streams, dtype=torch.float32)
        in_logits[self.sublayer_idx % self.n_streams] = 1.5
        self.mhc_alpha_in_logits = nn.Parameter(in_logits)

        # Symmetry-broken non-negative output writer (alpha_out = softplus(...) >= 0)
        # Target initial alpha_out sums to ~1.0 across streams so sublayer update scale matches Pre-LN
        target_out = torch.full((self.n_streams,), 0.12, dtype=torch.float32)
        primary_out_stream = (self.sublayer_idx + 1) % self.n_streams
        target_out[primary_out_stream] = max(0.40, 1.0 - 0.12 * (self.n_streams - 1))
        # Inverse softplus: log(exp(y) - 1)
        inv_sp = torch.log(torch.expm1(target_out).clamp(min=1e-6))
        self.mhc_alpha_out_logits = nn.Parameter(inv_sp)

    def doubly_stochastic_matrix(self) -> torch.Tensor:
        return sinkhorn_knopp_birkhoff(self.mhc_res_logits, n_iters=self.sinkhorn_iters)

    def alpha_in(self) -> torch.Tensor:
        return F.softmax(self.mhc_alpha_in_logits.float(), dim=-1)

    def alpha_out(self) -> torch.Tensor:
        return F.softplus(self.mhc_alpha_out_logits.float())

    def aggregate_input(self, h_streams: torch.Tensor) -> torch.Tensor:
        """Aggregate (B, T, n_s, d) parallel streams into single sublayer input (B, T, d)."""
        w_in = self.alpha_in()
        out = torch.einsum("blsd,s->bld", h_streams.float(), w_in)
        return out.to(dtype=h_streams.dtype)

    def mix_and_update(self, h_streams: torch.Tensor, branch_out: torch.Tensor) -> torch.Tensor:
        """Apply doubly-stochastic stream mixing M_res and add non-negative branch residual."""
        m_res = self.doubly_stochastic_matrix()
        w_out = self.alpha_out().view(1, 1, self.n_streams, 1)
        mixed = torch.einsum("st,bltd->blsd", m_res, h_streams.float())
        updated = mixed + w_out * branch_out.float().unsqueeze(2)
        return updated.to(dtype=h_streams.dtype)


class MHCReadoutPool(nn.Module):
    """Non-negative convex readout pooling ``n_s`` residual streams back into ``R^{B x T x d}``."""

    def __init__(self, n_streams: int = 4) -> None:
        super().__init__()
        self.n_streams = int(n_streams)
        self.mhc_readout_logits = nn.Parameter(torch.zeros(self.n_streams, dtype=torch.float32))

    def weights(self) -> torch.Tensor:
        return F.softmax(self.mhc_readout_logits.float(), dim=-1)

    def forward(self, h_streams: torch.Tensor) -> torch.Tensor:
        w = self.weights()
        return torch.einsum("blsd,s->bld", h_streams.float(), w).to(dtype=h_streams.dtype)


class SwiGLUExpert(nn.Module):
    """Single fine-grained bias-free SwiGLU expert (2D weights trained with Muon)."""

    def __init__(self, d_model: int, d_ff_expert: int) -> None:
        super().__init__()
        self.W_gate_up = nn.Linear(d_model, 2 * d_ff_expert, bias=False)
        self.W_down = nn.Linear(d_ff_expert, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.W_gate_up(x).chunk(2, dim=-1)
        return self.W_down(F.silu(gate) * up)


class FineGrainedSwiGLUMoE(nn.Module):
    """Fine-grained SwiGLU Mixture-of-Experts with auxiliary-loss-free bias load balancing.

    - ``n_experts`` fine-grained SwiGLU experts (e.g. ``E_exp = 8`` or ``16``) with ``top_k = 2``
      active experts per token.
    - Auxiliary-loss-free load-balancing bias ``router_bias`` (persistent buffer): selection uses
      ``sigmoid(W_router(x)) + router_bias`` while gating weights normalize unbiased
      ``sigmoid(W_router(x))`` over the selected ``top_k`` experts, preserving exact LM objective
      gradients without auxiliary-loss interference.
    - Buffer updates occur strictly outside ``forward()`` via ``step_router_bias()`` so activation
      checkpointing and multi-step gradient accumulation remain 100% deterministic.
    """

    router_bias: torch.Tensor

    def __init__(
        self,
        d_model: int,
        *,
        n_experts: int = 8,
        top_k: int = 2,
        d_ff_expert: int,
        bias_update_rate: float = 1e-3,
        n_layers_total: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.d_ff_expert = int(d_ff_expert)
        self.bias_update_rate = float(bias_update_rate)

        # Named `W_router` so Muon excludes it -> trained with AdamW
        self.W_router = nn.Linear(self.d_model, self.n_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.experts = nn.ModuleList(
            [SwiGLUExpert(self.d_model, self.d_ff_expert) for _ in range(self.n_experts)]
        )

        self._accum_counts: torch.Tensor | None = None
        self._last_load_fractions: list[float] | None = None
        self._init_weights(n_layers_total=n_layers_total)

    def _init_weights(self, *, n_layers_total: int) -> None:
        base_std = 0.02
        residual_std = base_std / math.sqrt(2.0 * float(max(1, n_layers_total)))
        nn.init.normal_(self.W_router.weight, mean=0.0, std=base_std)
        for exp in self.experts:
            assert isinstance(exp, SwiGLUExpert)
            nn.init.normal_(exp.W_gate_up.weight, mean=0.0, std=base_std)
            nn.init.normal_(exp.W_down.weight, mean=0.0, std=residual_std)

    @property
    def exact_total_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @property
    def exact_active_params(self) -> int:
        per_expert = 3 * self.d_model * self.d_ff_expert
        return int(self.W_router.weight.numel() + self.top_k * per_expert)

    @property
    def exact_inactive_expert_params(self) -> int:
        per_expert = 3 * self.d_model * self.d_ff_expert
        return int((self.n_experts - self.top_k) * per_expert)

    def forward(
        self,
        x: torch.Tensor,
        valid_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        x_flat = x.reshape(-1, dim)  # (N_tok, d)

        router_logits = self.W_router(x_flat).float()
        scores = torch.sigmoid(router_logits)  # (N_tok, E)
        choice_scores = scores + self.router_bias.unsqueeze(0)
        _, topk_idx = torch.topk(choice_scores, k=self.top_k, dim=-1)  # (N_tok, k)

        raw_weights = scores.gather(dim=-1, index=topk_idx)  # (N_tok, k)
        gate_weights = raw_weights / (raw_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Record expert selection counts on valid tokens without mutating module buffers in forward()
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                if valid_token_mask is not None:
                    valid_flat = valid_token_mask.reshape(-1).to(dtype=torch.bool)
                    routed = topk_idx[valid_flat].reshape(-1)
                else:
                    routed = topk_idx.reshape(-1)
                if routed.numel() > 0:
                    counts = torch.bincount(routed, minlength=self.n_experts).to(dtype=torch.float64)
                    if self._accum_counts is None:
                        self._accum_counts = counts
                    else:
                        self._accum_counts = self._accum_counts + counts

        out_flat = torch.zeros_like(x_flat)
        zero_touch: torch.Tensor | None = None
        need_ddp_touch = self.training and torch.is_grad_enabled()

        for exp_idx, expert in enumerate(self.experts):
            match_pos = torch.nonzero(topk_idx == exp_idx, as_tuple=False)
            if match_pos.numel() == 0:
                if need_ddp_touch:
                    # Ensure DDP sees a valid zero gradient tensor even if 0 tokens route here on a rank
                    exp_zero = sum(p.reshape(-1)[0] * 0.0 for p in expert.parameters())
                    zero_touch = exp_zero if zero_touch is None else (zero_touch + exp_zero)
                continue
            tok_indices = match_pos[:, 0]
            slot_indices = match_pos[:, 1]
            x_exp = x_flat.index_select(0, tok_indices)
            y_exp = expert(x_exp)
            w_exp = gate_weights[tok_indices, slot_indices].unsqueeze(-1).to(dtype=out_flat.dtype)
            out_flat.index_add_(0, tok_indices, y_exp.to(dtype=out_flat.dtype) * w_exp)

        if zero_touch is not None:
            out_flat = out_flat + zero_touch.to(dtype=out_flat.dtype)

        return out_flat.view(bsz, seq_len, dim)

    @torch.no_grad()
    def step_router_bias(self, *, sync_ddp: bool = True) -> None:
        """Apply one auxiliary-loss-free router bias update from accumulated step counts."""
        if self._accum_counts is None:
            return
        counts = self._accum_counts.clone()
        self._accum_counts = None

        if sync_ddp and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)

        total = float(counts.sum().item())
        if total <= 0.0:
            return
        fracs = (counts / total).to(dtype=torch.float32)
        self._last_load_fractions = [float(v) for v in fracs.detach().cpu().tolist()]
        target = 1.0 / float(self.n_experts)
        delta = torch.sign(torch.full_like(fracs, target) - fracs) * float(self.bias_update_rate)
        self.router_bias.add_(delta.to(device=self.router_bias.device, dtype=self.router_bias.dtype))
        self.router_bias.clamp_(-0.5, 0.5)

    def routing_diagnostics(self) -> dict[str, Any]:
        bias_cpu = self.router_bias.detach().float().cpu()
        out: dict[str, Any] = {
            "n_experts": self.n_experts,
            "top_k": self.top_k,
            "bias_abs_max": float(bias_cpu.abs().max().item()),
            "bias_std": float(bias_cpu.std(unbiased=False).item()),
        }
        if self._last_load_fractions is not None:
            arr = self._last_load_fractions
            mean_f = sum(arr) / float(len(arr))
            max_f = max(arr)
            min_f = min(arr)
            out["last_load_max_over_mean"] = float(max_f / max(1e-12, mean_f))
            out["last_load_min_over_mean"] = float(min_f / max(1e-12, mean_f))
        return out


__all__ = [
    "FineGrainedSwiGLUMoE",
    "MHCReadoutPool",
    "MHCSublayerConnector",
    "SwiGLUExpert",
    "sinkhorn_knopp_birkhoff",
]
