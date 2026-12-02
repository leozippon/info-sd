"""1.7 Residual Anti-Erasure (AttnRes, mHC, Value Residual, Gated Attention) & Fine-Grained SwiGLU MoE."""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .spec import MHCConfig


def attnres_key_rmsnorm(u: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free float32 key RMSNorm over the feature dimension."""
    u_f = u.float()
    inv_rms = torch.rsqrt(u_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return u_f * inv_rms


def attnres_depth_aggregate(
    query: torch.Tensor,
    sources: Sequence[torch.Tensor],
    normed_keys: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Kimi Attention Residuals softmax depth aggregation in float32.

    Given candidate sources ``[u_0, ..., u_{S-1}]`` (each ``(B, T, d)``), pre-normalized
    float32 keys ``[u_hat_0, ..., u_hat_{S-1}]``, and pseudo-query ``w_l in R^d``:
        l_{i -> l} = w_l^T u_hat_i,   alpha_{i -> l} = softmax_i(l_{i -> l}),
        h_l = sum_i alpha_{i -> l} u_i.
    The aggregate is cast to the first source dtype; depth weights stay in float32.
    Even when ``S == 1``, runs ``logits -> softmax`` so ``query`` stays in the autograd graph
    with a valid zero gradient tensor for PyTorch DDP ``find_unused_parameters=False``.
    """
    if not sources or len(sources) != len(normed_keys):
        raise ValueError("attnres_depth_aggregate requires matching non-empty sources and normed_keys")
    # Autocast can downcast both einsums even when their inputs are float32.
    with torch.autocast(query.device.type, enabled=False):
        q_f = query.float()
        if len(sources) == 1:
            logits = torch.einsum("btd,d->bt", normed_keys[0].float(), q_f).unsqueeze(0)
            alpha = F.softmax(logits, dim=0)
            out_f = alpha.squeeze(0).unsqueeze(-1) * sources[0].float()
        else:
            k_stack = torch.stack(list(normed_keys), dim=0).float()
            v_stack = torch.stack([u.float() for u in sources], dim=0)
            logits = torch.einsum("sbtd,d->sbt", k_stack, q_f)
            alpha = F.softmax(logits, dim=0)
            out_f = torch.einsum("sbt,sbtd->btd", alpha, v_stack)
    return out_f.to(dtype=sources[0].dtype), alpha


class AttnResEvalAccumulator:
    """Eval-only accumulator for per-site depth-attention weights and entropies."""

    def __init__(
        self,
        *,
        mode: str,
        n_blocks: int | None,
        loop_share_queries: bool,
        site_labels: Sequence[str],
        max_batches: int = 16,
    ) -> None:
        self.mode = str(mode)
        self.n_blocks = int(n_blocks) if n_blocks is not None else None
        self.loop_share_queries = bool(loop_share_queries)
        self.site_labels = [str(s) for s in site_labels]
        self.n_sites = len(self.site_labels)
        self.max_batches = max(1, int(max_batches))
        self.batches_recorded = 0
        self.frozen = False
        self._alpha_sums: list[torch.Tensor | None] = [None] * self.n_sites
        self._entropy_sums: list[float] = [0.0] * self.n_sites
        self._token_counts: list[float] = [0.0] * self.n_sites

    def reset(self, *, max_batches: int = 16) -> None:
        self.max_batches = max(1, int(max_batches))
        self.batches_recorded = 0
        self.frozen = False
        self._alpha_sums = [None] * self.n_sites
        self._entropy_sums = [0.0] * self.n_sites
        self._token_counts = [0.0] * self.n_sites

    def freeze(self) -> None:
        self.frozen = True

    def can_record(self, training: bool) -> bool:
        return (not training) and (not self.frozen) and (self.batches_recorded < self.max_batches)

    @torch.no_grad()
    def record_site(
        self,
        site_idx: int,
        alpha: torch.Tensor,
        valid_token_mask: torch.Tensor | None = None,
    ) -> None:
        if not (0 <= site_idx < self.n_sites):
            return
        a64 = alpha.detach().to(dtype=torch.float64)
        # Entropy in bits: -E[sum_i alpha_i log2(alpha_i + 1e-12)], clamped >= 0 for S_l == 1
        neg_sum = -(a64 * torch.log2((a64 + 1e-12).clamp(max=1.0))).sum(dim=0)
        tok_ent = neg_sum.clamp(min=0.0)
        if valid_token_mask is not None:
            w = valid_token_mask.detach().to(dtype=torch.float64)
            n_tok = float(w.sum().item())
            if n_tok <= 0.0:
                return
            a_sum = (a64 * w.unsqueeze(0)).sum(dim=(1, 2)).cpu()
            e_sum = float((tok_ent * w).sum().item())
        else:
            n_tok = float(a64.shape[1] * a64.shape[2])
            if n_tok <= 0.0:
                return
            a_sum = a64.sum(dim=(1, 2)).cpu()
            e_sum = float(tok_ent.sum().item())

        prev = self._alpha_sums[site_idx]
        self._alpha_sums[site_idx] = a_sum if prev is None else (prev + a_sum)
        self._entropy_sums[site_idx] += e_sum
        self._token_counts[site_idx] += n_tok

    def finish_batch(self) -> None:
        self.batches_recorded += 1

    def export_diagnostics(self) -> dict[str, Any]:
        unrounded_rows: list[list[float]] = []
        mean_alpha_matrix: list[list[float]] = []
        entropy_bits_per_site: list[float] = []
        effective_depth_per_site: list[float] = []
        normalized_entropy_per_site: list[float] = []

        has_stats = all(c > 0.0 and a is not None for c, a in zip(self._token_counts, self._alpha_sums))
        if has_stats:
            for site_idx in range(self.n_sites):
                cnt = self._token_counts[site_idx]
                a_tensor = self._alpha_sums[site_idx]
                assert a_tensor is not None
                raw_row = [float(v) for v in (a_tensor / cnt).tolist()]
                s_l = len(raw_row)
                h_l = max(0.0, float(self._entropy_sums[site_idx] / cnt))
                if s_l > 1:
                    max_h = math.log2(float(s_l))
                    h_l = min(h_l, max_h)
                    norm_h = float(h_l / max_h)
                else:
                    h_l = 0.0
                    norm_h = 0.0
                unrounded_rows.append(raw_row)
                mean_alpha_matrix.append([round(v, 6) for v in raw_row])
                entropy_bits_per_site.append(round(h_l, 6))
                effective_depth_per_site.append(round(float(2.0 ** h_l), 6))
                normalized_entropy_per_site.append(round(norm_h, 6))

            q_count = max(1, math.ceil(float(self.n_sites) / 4.0))
            q_start = self.n_sites - q_count
            lookback_masses: list[float] = []
            for site_idx in range(q_start, self.n_sites):
                row = unrounded_rows[site_idx]
                s_l = len(row)
                if s_l > 1:
                    cutoff = math.ceil((2.0 * float(s_l)) / 3.0)
                    lookback_masses.append(float(sum(row[:cutoff])))
                else:
                    lookback_masses.append(0.0)
            deep_lookback_mass = round(
                float(sum(lookback_masses) / float(max(1, len(lookback_masses)))),
                6,
            )
            readout_alpha = list(mean_alpha_matrix[-1]) if mean_alpha_matrix else []
        else:
            deep_lookback_mass = 0.0
            readout_alpha = []

        return {
            "mode": self.mode,
            "n_blocks": self.n_blocks,
            "loop_share_queries": self.loop_share_queries,
            "n_sites": self.n_sites,
            "site_labels": list(self.site_labels),
            "mean_alpha_matrix": mean_alpha_matrix,
            "entropy_bits_per_site": entropy_bits_per_site,
            "effective_depth_per_site": effective_depth_per_site,
            "normalized_entropy_per_site": normalized_entropy_per_site,
            "deep_lookback_early_mid_mass": deep_lookback_mass,
            "readout_alpha": readout_alpha,
        }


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
    "AttnResEvalAccumulator",
    "FineGrainedSwiGLUMoE",
    "MHCReadoutPool",
    "MHCSublayerConnector",
    "SwiGLUExpert",
    "attnres_depth_aggregate",
    "attnres_key_rmsnorm",
    "sinkhorn_knopp_birkhoff",
]
