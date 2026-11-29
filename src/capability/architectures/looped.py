"""1.6 Depth Reuse (Looped): Middle-core iteration at strictly constant parameter budget P_core."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spec import LoopedConfig


class LoopedCoreController(nn.Module):
    """Step-conditioned gated residual loop controller at strictly invariant parameter count.

    Allocates ``loop_step_weight`` and ``loop_gate_logit`` of fixed shape ``(max_loop_steps, d_model)``
    and indexes step ``s in 0..k_loop-1`` via ``one_hot(s, max_loop_steps) @ W`` so that:
      1. ``P_core`` is **bit-for-bit identical** across ``k_loop in {1, 2, 4}``.
      2. Every row of ``loop_step_weight`` and ``loop_gate_logit`` participates in the autograd
         graph with a dense (zero for ``s >= k_loop``) gradient tensor, making PyTorch DDP work
         cleanly with ``find_unused_parameters=False``.
      3. Each loop iteration updates ``h <- h + sigmoid(g_step) * f_core(h, step)``, scaling
         effective circuit depth ``P_compute^*`` without altering ``c_infty * P_core``.
    """

    def __init__(self, d_model: int, config: LoopedConfig) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.k_loop = int(config.k_loop)
        self.max_loop_steps = int(config.max_loop_steps)
        if self.k_loop > self.max_loop_steps:
            raise ValueError(f"k_loop ({self.k_loop}) exceeds max_loop_steps ({self.max_loop_steps})")

        # Named with `loop_step` so Muon excludes these step-conditioning parameters -> AdamW
        self.loop_step_weight = nn.Parameter(
            torch.zeros(self.max_loop_steps, self.d_model, dtype=torch.float32)
        )
        # Initialize gate logit to 0.0 -> sigmoid(0.0) = 0.5 smooth residual step scaling
        self.loop_gate_logit = nn.Parameter(
            torch.zeros(self.max_loop_steps, self.d_model, dtype=torch.float32)
        )

    def step_embedding_and_gate(
        self,
        step_idx: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not (0 <= step_idx < self.max_loop_steps):
            raise ValueError(f"step_idx {step_idx} out of [0, {self.max_loop_steps})")
        one_hot = F.one_hot(
            torch.tensor(step_idx, device=device, dtype=torch.long),
            num_classes=self.max_loop_steps,
        ).to(dtype=torch.float32)  # (max_loop_steps,)
        step_emb = (one_hot @ self.loop_step_weight).view(1, 1, self.d_model).to(dtype=dtype)
        gate = torch.sigmoid(one_hot @ self.loop_gate_logit).view(1, 1, self.d_model).to(dtype=dtype)
        return step_emb, gate

    def run_loops(
        self,
        state: torch.Tensor,
        core_runner: Callable[[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor | None]],
        *,
        v0: torch.Tensor | None = None,
        is_multistream: bool = False,
        record_taps: bool = False,
        stream_pooler: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[str, torch.Tensor]]]:
        """Execute ``k_loop`` gated residual passes over the middle core block group."""
        cur = state
        cur_v0 = v0
        taps: list[tuple[str, torch.Tensor]] = []

        for step_idx in range(self.k_loop):
            step_emb, gate = self.step_embedding_and_gate(
                step_idx,
                dtype=cur.dtype,
                device=cur.device,
            )
            if is_multistream:
                # cur has shape (B, T, n_s, d_model)
                cond = cur + step_emb.unsqueeze(2)
                after, cur_v0 = core_runner(cond, cur_v0)
                f_core = after - cond
                cur = cur + gate.unsqueeze(2) * f_core
                if record_taps:
                    pooled = stream_pooler(cur) if stream_pooler is not None else cur.mean(dim=2)
                    taps.append((f"loop_{step_idx + 1}", pooled))
            else:
                # cur has shape (B, T, d_model)
                cond = cur + step_emb
                after, cur_v0 = core_runner(cond, cur_v0)
                f_core = after - cond
                cur = cur + gate * f_core
                if record_taps:
                    taps.append((f"loop_{step_idx + 1}", cur))

        return cur, cur_v0, taps

    def diagnostics(self) -> dict[str, Any]:
        with torch.no_grad():
            gates = torch.sigmoid(self.loop_gate_logit[: self.k_loop].detach().float()).mean(dim=-1)
        return {
            "k_loop": self.k_loop,
            "max_loop_steps": self.max_loop_steps,
            "mean_step_gates": [float(v) for v in gates.cpu().tolist()],
        }


__all__ = ["LoopedCoreController"]
