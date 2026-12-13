"""The fused AdamW branch of `MuonWithAdamW` reproduces the per-parameter update it replaced."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.optimizers import MuonWithAdamW  # noqa: E402


def _reference_adamw_step(params, state, *, lr, wd, beta1, beta2, eps) -> None:
    """The per-parameter AdamW loop `MuonWithAdamW.step` ran before the fused kernel (verbatim arithmetic)."""
    for p in params:
        g = p.grad
        st = state.setdefault(p, {})
        if len(st) == 0:
            st["step"] = 0
            st["exp_avg"] = torch.zeros_like(p)
            st["exp_avg_sq"] = torch.zeros_like(p)
        st["step"] += 1
        step_t = int(st["step"])
        if wd != 0.0:
            p.mul_(1.0 - lr * wd)
        st["exp_avg"].mul_(beta1).add_(g, alpha=1.0 - beta1)
        st["exp_avg_sq"].mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        step_size = lr / (1.0 - beta1**step_t)
        denom = (st["exp_avg_sq"].sqrt() / math.sqrt(1.0 - beta2**step_t)).add_(eps)
        p.addcdiv_(st["exp_avg"], denom, value=-step_size)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not (torch.cuda.is_available() and torch.cuda.device_count() > 0),
                reason="needs a GPU",
            ),
        ),
    ],
)
def test_fused_adamw_branch_matches_per_parameter_update(device: str) -> None:
    gen = torch.Generator().manual_seed(11)
    shapes = [(4, 24, 40), (24, 40), (40,)]  # expert stack, embedding-like matrix, norm gain
    init = [torch.randn(s, generator=gen) for s in shapes]
    fused = [torch.nn.Parameter(t.clone().to(device)) for t in init]
    ref = [t.clone().to(device) for t in init]
    groups = [
        {"params": fused[:2], "use_muon": False, "lr": 3e-3, "peak_lr": 3e-3, "weight_decay": 0.1},
        {"params": fused[2:], "use_muon": False, "lr": 3e-3, "peak_lr": 3e-3, "weight_decay": 0.0},
    ]
    opt = MuonWithAdamW(groups, lr=3e-3)
    ref_state: dict = {}
    for step, lr in enumerate((3e-3, 1.5e-3, 0.0, 3e-3), start=1):
        for g in opt.param_groups:
            g["lr"] = lr
        for p_f, p_r in zip(fused, ref):
            grad = torch.randn(p_f.shape, generator=gen).to(device) * (10.0 ** -step)
            p_f.grad, p_r.grad = grad.clone(), grad.clone()
        opt.step()
        _reference_adamw_step(ref[:2], ref_state, lr=lr, wd=0.1, beta1=0.9, beta2=0.95, eps=1e-8)
        _reference_adamw_step(ref[2:], ref_state, lr=lr, wd=0.0, beta1=0.9, beta2=0.95, eps=1e-8)
        # Round-off scale: a few fp32 ulps of each tensor's magnitude (moments cancel where 0.9*m ~ -0.1*g)
        for p_f, p_r in zip(fused, ref):
            for got, want in [(p_f.detach(), p_r), *((opt.state[p_f][k], ref_state[p_r][k]) for k in ("exp_avg", "exp_avg_sq"))]:
                torch.testing.assert_close(got, want, rtol=2e-6, atol=4e-7 * float(want.abs().max()))

    # Same state-dict layout as before: plain integer step plus the two moment tensors per parameter.
    sd = opt.state_dict()
    assert all(set(s) == {"step", "exp_avg", "exp_avg_sq"} and type(s["step"]) is int and s["step"] == 4
               for s in sd["state"].values())
    reloaded = MuonWithAdamW([{**g, "params": list(g["params"])} for g in groups], lr=3e-3)
    reloaded.load_state_dict(sd)
    assert reloaded.state[fused[0]]["step"] == 4
