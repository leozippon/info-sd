"""The fused AdamW branch of `MuonWithAdamW` reproduces the per-parameter update it replaced."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.closed_loop.backbone import compute_width_scaled_lr
from src.infosd.core.optimizers import MuonWithAdamW, build_infosd_optimizer, zeropower_via_newtonschulz5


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
    step_tensors = []
    for step, lr in enumerate((3e-3, 1.5e-3, 0.0, 3e-3), start=1):
        for g in opt.param_groups:
            g["lr"] = lr
        for p_f, p_r in zip(fused, ref):
            grad = torch.randn(p_f.shape, generator=gen).to(device) * (10.0 ** -step)
            p_f.grad, p_r.grad = grad.clone(), grad.clone()
        opt.step()
        if step == 1:
            step_tensors = [opt.state[p]["step"] for p in fused]
        for p, step_tensor in zip(fused, step_tensors):
            assert opt.state[p]["step"] is step_tensor
            assert step_tensor.shape == torch.Size([])
            assert step_tensor.dtype == torch.float32 and step_tensor.device == p.device
            assert step_tensor.item() == step
        _reference_adamw_step(ref[:2], ref_state, lr=lr, wd=0.1, beta1=0.9, beta2=0.95, eps=1e-8)
        _reference_adamw_step(ref[2:], ref_state, lr=lr, wd=0.0, beta1=0.9, beta2=0.95, eps=1e-8)
        # Round-off scale: a few fp32 ulps of each tensor's magnitude (moments cancel where 0.9*m ~ -0.1*g)
        for p_f, p_r in zip(fused, ref):
            for got, want in [(p_f.detach(), p_r), *((opt.state[p_f][k], ref_state[p_r][k]) for k in ("exp_avg", "exp_avg_sq"))]:
                torch.testing.assert_close(got, want, rtol=2e-6, atol=4e-7 * float(want.abs().max()))

    sd = opt.state_dict()
    assert len(sd["state"]) == len(fused)
    for state in sd["state"].values():
        assert set(state) == {"step", "exp_avg", "exp_avg_sq"}
        assert state["step"].ndim == 0 and state["step"].item() == 4

    # Legacy integer steps resume from the saved count with one persistent scalar tensor.
    for state in sd["state"].values():
        state["step"] = int(state["step"])
    reloaded = MuonWithAdamW([{**g, "params": list(g["params"])} for g in groups], lr=3e-3)
    reloaded.load_state_dict(sd)
    reloaded.step()
    for p in fused:
        state_step = reloaded.state[p]["step"]
        assert state_step.ndim == 0 and state_step.item() == 5
        assert state_step.dtype == torch.float32 and state_step.device == p.device


@pytest.mark.parametrize("shape", [(3, 7, 4), (3, 4, 7), (3, 1, 7), (3, 7, 1)])
def test_muon_expert_batch_matches_independent_matrix_updates(shape: tuple[int, ...]) -> None:
    generator = torch.Generator().manual_seed(71)
    model = nn.Module()
    model.experts = nn.Parameter(torch.randn(shape, generator=generator))
    lr, wd = 0.013, 0.01
    opt = build_infosd_optimizer(model, optimizer_name="muon", peak_lr=0.001, muon_lr=lr, device=torch.device("cpu"))
    expected = model.experts.detach().clone()
    momentum = torch.zeros_like(expected)
    aspect = math.sqrt(max(1.0, shape[-2] / shape[-1]))
    for _ in range(3):
        grad = torch.randn(shape, generator=generator)
        grad[0].zero_()
        grad[-1].mul_(40.0)
        model.experts.grad = grad
        momentum.mul_(0.95).add_(grad)
        update = grad.add(momentum, alpha=0.95)
        orth = torch.stack([zeropower_via_newtonschulz5(expert) for expert in update])
        torch.testing.assert_close(zeropower_via_newtonschulz5(update), orth)
        expected.mul_(1.0 - lr * wd).add_(orth, alpha=-lr * aspect)
        opt.step()
        torch.testing.assert_close(model.experts, expected)
        torch.testing.assert_close(opt.state[model.experts]["momentum_buffer"], momentum)


def test_optimizer_parameter_routing() -> None:
    model = nn.Module()
    model.router = nn.Linear(8, 3, bias=False)
    model.w_router = nn.Parameter(torch.zeros(3, 8))
    model.norm = nn.LayerNorm(8)
    model.hidden = nn.Linear(8, 8)
    model.experts = nn.Parameter(torch.zeros(3, 1, 8))
    model.embedding = nn.Embedding(12, 8)
    model.lm_head = nn.Linear(8, 12)
    model.condition_proj = nn.Linear(4, 8, bias=False)
    model.depthwise = nn.Conv1d(4, 4, 3, groups=4, bias=False)
    model.depthwise_multiplier = nn.Conv1d(4, 8, 3, groups=4, bias=False)
    model.pointwise = nn.Conv1d(4, 8, 1, bias=False)
    model.grouped = nn.Conv1d(4, 8, 3, groups=2, bias=False)
    for name in ("a_log", "d", "dt_bias", "mhc_mix", "loop_step", "loop_gate", "attnres_mix"):
        model.register_parameter(name, nn.Parameter(torch.zeros(2, 2)))

    opt = build_infosd_optimizer(model, optimizer_name="muon", peak_lr=0.001, device=torch.device("cpu"))
    group_by_param = {p: group for group in opt.param_groups for p in group["params"]}
    expected_names = {
        "adamw_no_decay": {
            "router.weight", "w_router", "norm.weight", "norm.bias", "hidden.bias", "lm_head.bias",
            "depthwise.weight", "depthwise_multiplier.weight",
            "a_log", "d", "dt_bias", "mhc_mix", "loop_step", "loop_gate", "attnres_mix",
        },
        "adamw_decay": {"embedding.weight", "lm_head.weight", "condition_proj.weight", "pointwise.weight", "grouped.weight"},
        "muon": {"hidden.weight", "experts"},
    }
    assert len(group_by_param) == len(list(model.parameters()))
    for name, param in model.named_parameters():
        group = group_by_param[param]
        assert name in expected_names[group["name"]]
        assert group["weight_decay"] == (0.0 if group["name"] == "adamw_no_decay" else 0.01)
        assert group["use_muon"] == (group["name"] == "muon")


@pytest.mark.parametrize("d_model", [16, 128, 256, 4096])
def test_width_scaled_optimizer_learning_rates(d_model: int) -> None:
    model = nn.Linear(8, 8)
    kwargs = {"optimizer_name": "muon", "d_model": d_model, "lr_mult": 0.7, "device": torch.device("cpu")}
    adamw_lr, muon_lr = compute_width_scaled_lr(d_model, lr_mult=0.7)
    for opt, expected in (
        (build_infosd_optimizer(model, **kwargs), {"muon": muon_lr, "adamw_no_decay": adamw_lr}),
        (
            build_infosd_optimizer(model, **kwargs, peak_lr=0.005, muon_lr=0.1),
            {"muon": 0.1, "adamw_no_decay": 0.005},
        ),
    ):
        assert {group["name"]: group["peak_lr"] for group in opt.param_groups} == pytest.approx(expected)
        assert {group["name"]: group["lr"] for group in opt.param_groups} == pytest.approx(expected)
