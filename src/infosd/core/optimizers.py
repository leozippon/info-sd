"""Supply-side optimizers: fused AdamW and hybrid Muon (Newton-Schulz 5) + AdamW."""
from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch.nn as nn

OPTIMIZERS: tuple[str, ...] = ("adamw", "muon")
DEFAULT_MUON_LR: float = 0.02
DEFAULT_MUON_MOMENTUM: float = 0.95
DEFAULT_MUON_NS_STEPS: int = 5


def compute_width_scaled_lr(d_model: int, *, lr_mult: float = 1.0) -> tuple[float, float]:
    """Return AdamW and Muon peak learning rates anchored at width 128."""
    if d_model < 1:
        raise ValueError(f"d_model must be >= 1, got {d_model}")
    if lr_mult <= 0.0 or not math.isfinite(lr_mult):
        raise ValueError(f"lr_mult must be finite and positive, got {lr_mult}")
    width_ratio = 128.0 / d_model
    adamw_lr = min(3.0e-3, max(4.0e-4, 1.5e-3 * math.sqrt(width_ratio)))
    muon_lr = min(0.03, max(0.008, DEFAULT_MUON_LR * width_ratio ** 0.25))
    return lr_mult * adamw_lr, lr_mult * muon_lr


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    *,
    steps: int = DEFAULT_MUON_NS_STEPS,
    eps: float = 1e-7,
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization approximating polar factor U @ V^T.

    Operates in bfloat16 on CUDA for throughput and float32 on CPU for numerical fidelity.
    """
    if grad.ndim not in (2, 3):
        raise ValueError(f"Newton-Schulz orthogonalization requires a 2D or 3D tensor, got {grad.ndim}D")
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = grad.dtype
    x = grad.bfloat16() if grad.is_cuda else grad.float()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + float(eps))
    for _ in range(int(steps)):
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.mT
    return x.to(dtype=orig_dtype)


def _uses_no_weight_decay(name: str, param: torch.Tensor, owner: nn.Module) -> bool:
    name = name.lower()
    parts = name.split(".")
    leaf = parts[-1]
    return (
        param.ndim < 2
        or leaf in {"bias", "a_log", "d", "dt_bias"}
        or any(part in {"router", "w_router"} for part in parts)
        or any(token in name for token in ("mhc_", "loop_step", "loop_gate", "attnres_"))
        or (isinstance(owner, nn.Conv1d) and owner.groups == owner.in_channels)
    )


def _is_embedding_or_readout(name: str, owner: nn.Module) -> bool:
    return isinstance(owner, nn.Embedding) or any(
        token in name.lower()
        for token in (
            "tok_emb", "aa_emb", "embed", "lm_head", "readout", "_head", "head.",
            "struct_3di", "pair_dist_emb", "geom_proj", "se3_", "nbr_attn", "cond_seq", "joint_3di",
            "cond_proj", "condition_proj", "conditioning",
        )
    )


class MuonWithAdamW(torch.optim.Optimizer):
    """Hybrid optimizer applying Newton-Schulz 5 Muon to hidden matrices and stacked expert matrices and AdamW to the rest."""

    def __init__(
        self,
        param_groups: Iterable[dict[str, Any]],
        *,
        lr: float = 1e-3,
        muon_lr: float = DEFAULT_MUON_LR,
        momentum: float = DEFAULT_MUON_MOMENTUM,
        nesterov: bool = True,
        ns_steps: int = DEFAULT_MUON_NS_STEPS,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "peak_lr": float(lr),
            "use_muon": False,
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        super().__init__(param_groups, defaults)
        self.base_adamw_peak_lr = float(lr)
        self.base_muon_peak_lr = float(muon_lr)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))

            if use_muon:
                momentum = float(group.get("momentum", DEFAULT_MUON_MOMENTUM))
                nesterov = bool(group.get("nesterov", True))
                ns_steps = int(group.get("ns_steps", DEFAULT_MUON_NS_STEPS))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("MuonWithAdamW does not support sparse gradients")
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    update = g.add(buf, alpha=momentum) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    d_out, d_in = p.shape[-2:]
                    aspect_scale = math.sqrt(max(1.0, d_out / d_in))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * aspect_scale)
            else:
                beta1, beta2 = group.get("betas", (0.9, 0.95))
                eps = float(group.get("eps", 1e-8))
                params = [p for p in group["params"] if p.grad is not None]
                for p in params:
                    if p.grad.is_sparse:
                        raise RuntimeError("MuonWithAdamW does not support sparse gradients")
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    step = state["step"]
                    if not isinstance(step, torch.Tensor):
                        # Older checkpoints stored a Python integer.
                        step = state["step"] = torch.tensor(step, dtype=torch.float32, device=p.device)
                    elif step.device != p.device or step.dtype != torch.float32 or step.ndim != 0:
                        step = state["step"] = step.to(device=p.device, dtype=torch.float32).reshape(())
                    step.add_(1)
                if params:
                    states = [self.state[p] for p in params]
                    torch._fused_adamw_(
                        params,
                        [p.grad for p in params],
                        [s["exp_avg"] for s in states],
                        [s["exp_avg_sq"] for s in states],
                        [],
                        [s["step"] for s in states],
                        lr=lr,
                        beta1=float(beta1),
                        beta2=float(beta2),
                        weight_decay=wd,
                        eps=eps,
                        amsgrad=False,
                        maximize=False,
                    )

        return loss


def build_infosd_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "adamw",
    peak_lr: float | None = None,
    weight_decay: float = 0.01,
    device: torch.device,
    muon_lr: float | None = None,
    d_model: int | None = None,
    lr_mult: float = 1.0,
    muon_lr_scale: float | None = None,
    muon_momentum: float = DEFAULT_MUON_MOMENTUM,
    muon_nesterov: bool = True,
    muon_ns_steps: int = DEFAULT_MUON_NS_STEPS,
) -> torch.optim.Optimizer:
    """Create fused AdamW or hybrid Muon + AdamW, with width-based defaults when given d_model."""
    opt_key = str(optimizer_name).strip().lower()
    if opt_key not in OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}; expected {OPTIMIZERS}")

    if d_model is not None:
        adamw_width_lr, muon_width_lr = compute_width_scaled_lr(d_model, lr_mult=lr_mult)
        if peak_lr is None:
            peak_lr = adamw_width_lr
        if muon_lr is None:
            muon_lr = muon_width_lr
    if peak_lr is None:
        raise ValueError("Provide peak_lr or d_model to resolve the AdamW learning rate")
    if muon_lr is None:
        muon_lr = DEFAULT_MUON_LR
    eff_muon_lr = float(peak_lr) * float(muon_lr_scale) if muon_lr_scale is not None else float(muon_lr)
    params_by_group: dict[str, list[nn.Parameter]] = {
        "muon": [],
        "adamw_decay": [],
        "adamw_no_decay": [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        module_path, _, _ = name.rpartition(".")
        owner = model.get_submodule(module_path)
        if _uses_no_weight_decay(name, param, owner):
            group_name = "adamw_no_decay"
        elif (
            opt_key == "muon"
            and param.ndim in (2, 3)
            and not isinstance(owner, nn.Conv1d)
            and not _is_embedding_or_readout(name, owner)
        ):
            group_name = "muon"
        else:
            group_name = "adamw_decay"
        params_by_group[group_name].append(param)

    groups: list[dict[str, Any]] = []
    for name, params in params_by_group.items():
        if params:
            use_muon = name == "muon"
            lr = eff_muon_lr if use_muon else float(peak_lr)
            groups.append({
                "params": params,
                "name": name,
                "use_muon": use_muon,
                "lr": lr,
                "peak_lr": lr,
                "weight_decay": 0.0 if name == "adamw_no_decay" else float(weight_decay),
            })
    if opt_key == "adamw":
        return torch.optim.AdamW(
            groups, lr=float(peak_lr), betas=(0.9, 0.95), eps=1e-8, fused=device.type == "cuda"
        )
    return MuonWithAdamW(
        groups,
        lr=float(peak_lr),
        muon_lr=eff_muon_lr,
        momentum=float(muon_momentum),
        nesterov=bool(muon_nesterov),
        ns_steps=int(muon_ns_steps),
        weight_decay=float(weight_decay),
    )


def set_optimizer_lr(
    optimizer: torch.optim.Optimizer,
    current_lr: float,
    *,
    peak_lr: float,
) -> None:
    """Scale each parameter group's LR proportionally to its group-specific peak_lr."""
    ratio = float(current_lr) / float(peak_lr) if float(peak_lr) > 0.0 else 0.0
    for group in optimizer.param_groups:
        g_peak = group.get("peak_lr")
        if g_peak is not None:
            group["lr"] = float(g_peak) * ratio
        else:
            group["lr"] = float(current_lr)
