"""Supply calibration runner: unsaturated V=20 random pool, WSD plateau detection, per-parameter capacity readout.

What this module measures
-------------------------
A run reports ``c = D [H_0 - L_T]_+ / P`` on a zero-rule uniform random pool. The canonical symbol
``c_inf`` (Eq. 15) is the *asymptotic* ceiling of that quantity, and the measured value only
estimates it when two conditions hold:

1. the run has stopped gaining capacity over its last doubling of epochs
   (``abs(late_c_rel_gain) <= plateau_rel_tol``), and
2. the zero-rule precondition ``D H_0 >> c P`` holds, i.e. the pool is far from memorized.

Otherwise the number is a **budget-limited lower bound** on ``c_inf``: more epochs, or a different
learning rate, would move it. Receipts therefore always carry the realized epoch budget, the
last-doubling gain, the tolerances that produced the verdict, and the LR multiplier relative to the
width law, and ``measured_quantity`` names which of the two the value is. Stored verdict flags are
never trusted on read: use :func:`evaluate_supply_receipt`, which re-derives the verdict from the
receipt's own trajectory, and :func:`require_comparable_supply_ladder` before any sizing decision.

Capacity denominator
--------------------
``c_inf`` keeps the canonical total-parameter denominator ``P``. Two companion readouts exist
because ``P`` is not always the right denominator for a *memorization* measure: ``c_inf_core``
excludes embeddings, output head and conditioning overhead, and ``c_inf_trainable`` excludes frozen
parameters, which cannot hold any of the memorized bits and so inflate ``P`` without contributing
capacity. For a frozen or large-vocabulary head, ``c_inf_trainable`` and ``c_inf_core`` are the
readouts to compare across depth; ``head_dominated`` marks the receipts where this matters.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from ..core.optimizers import build_infosd_optimizer, set_optimizer_lr
from .backbone import (
    H_0,
    LN2,
    VOCAB_AA,
    ProportionalConfig,
    ProportionalTransformer,
    canonicalize_objective,
    check_ladder_lr_comparability,
    compute_width_scaled_lr,
    count_proportional_parameters,
    default_micro_batch_seqs,
    resolve_calibrated_lrs,
    width_law_lr_multiplier,
)
from .data import (
    ClosedLoopCorpus,
    _autocast_ctx,
    _mean_and_se,
    compute_closed_loop_loss,
    ddp_sync_context,
    evaluate_holdout_sets_nll,
    gaussian_tolerance_h0_bits,
    gaussian_tolerance_nll_bits,
    prepare_closed_loop_batch,
    sanitize_json,
)

VALID_TARGET_HEADS: tuple[str, ...] = (
    "aa20",
    "struct_3di_20",
    "vq_4096_trainable",
    "vq_4096_frozen",
    "cont_geom_eps",
)
VALID_LR_SCALING_MODES: tuple[str, ...] = ("smooth_width", "table")

# Log-doubling plateau criterion. A run counts as plateaued only when c has stopped moving over its
# last doubling of epochs, both relatively and absolutely, above a floor that excludes pre-takeoff
# runs. Single source for the runner, for SupplyCalibrationConfig defaults, and for the reader-side
# recomputation that re-derives the verdict of a receipt written under an older criterion.
PLATEAU_REL_TOL: float = 0.015
PLATEAU_ABS_TOL_BPP: float = 0.02
MIN_C_FOR_PLATEAU: float = 0.05

# Zero-rule precondition D H_0 >> c P of Eq. (15). The pool is sized so that D H_0 / P equals
# target_bits_per_param exactly, so the headroom r = D H_0 / (c P) = target / c, and 1 / r is
# exactly the fraction of the pool's entropy the model has already memorized. The bar below leaves
# at least 7/8 of the pool unlearned, so the pool cannot be the binding constraint on [H_0 - L_T]_+
# and the residual saturation bias on c stays near the 3-set standard error of the measurement.
ZERO_RULE_HEADROOM_MIN: float = 8.0

# Largest spread in non-core parameter fraction tolerated between rungs of one c ladder. Above this
# a shrinking head fraction alone moves c across rungs by more than the measurement's own
# late-doubling drift, so an accounting artifact would read as a capacity gain.
LADDER_NON_CORE_FRACTION_SPREAD_MAX: float = 0.05

# Output-head share of P above which the total-P readout of c is dominated by head accounting.
HEAD_DOMINATED_FRACTION: float = 0.10

SUPPLY_STATUS_SCHEMA: str = "infosd_supply_status"
WAIVABLE_SUPPLY_CONDITIONS: tuple[str, ...] = ("converged_plateau", "zero_rule_headroom")


def default_max_epochs_for_objective(objective: str) -> int:
    canon = canonicalize_objective(objective)
    if canon == "oa_uniform":
        return 40_000
    if canon == "mlm_15":
        return 25_000
    return 8_000


def default_peak_lr_for_d_model(d_model: int) -> float:
    adamw_lr, _ = compute_width_scaled_lr(d_model, "mlm_15")
    return float(adamw_lr)


@dataclass(frozen=True)
class SupplyCalibrationConfig:
    """Configuration for unsaturated random-pool supply calibration across homogeneous and heterogeneous heads."""

    n_layers: int = 8
    objective: str = "mlm_15"
    optimizer: str = "muon"
    precision: str = "bf16"
    weight_decay: float = 0.0
    peak_lr: float | None = None
    muon_lr: float | None = None
    lr_table_path: str | Path | None = None
    lr_scaling_mode: str = "smooth_width"  # 'smooth_width' or 'table'
    lr_mult: float = 1.0
    target_head: str = "aa20"  # 'aa20', 'struct_3di_20', 'vq_4096_trainable', 'vq_4096_frozen', 'cont_geom_eps'
    cont_dim: int = 1
    tolerance_eps: float = 0.15
    target_bits_per_param: float = 7.20
    seq_len: int = 256
    fixed_steps_per_epoch: int | None = 25
    steps_per_epoch: int = 25
    max_global_batch_seqs: int = 2048
    micro_batch_seqs: int | None = None
    warmup_epochs: int = 4
    min_epochs_before_plateau: int = 40
    min_c_for_plateau: float = MIN_C_FOR_PLATEAU
    max_epochs: int | None = None
    plateau_rel_tol: float = PLATEAU_REL_TOL
    plateau_abs_tol_bpp: float = PLATEAU_ABS_TOL_BPP
    plateau_consecutive_checks: int = 2
    cooldown_fraction: float = 0.10
    use_compile: bool = False
    eval_max_seqs: int = 2048
    seed: int = 20261213
    checkpoint_path: str | Path | None = None
    checkpoint_every_epochs: int = 500


def _head_prior_entropy_bits(target_head: str, *, cont_dim: int = 1, tolerance_eps: float = 0.15) -> float:
    head = str(target_head).strip().lower()
    if head in ("aa20", "struct_3di_20"):
        return H_0
    if head in ("vq_4096_trainable", "vq_4096_frozen"):
        return math.log2(4096.0)
    if head == "cont_geom_eps":
        return gaussian_tolerance_h0_bits(1.0, float(tolerance_eps), dim=int(cont_dim))
    raise ValueError(f"Unsupported target_head={target_head!r}; expected one of {VALID_TARGET_HEADS}")


def generate_unsaturated_random_pool(
    p_total: int,
    *,
    target_bits_per_param: float = 7.20,
    seq_len: int = 256,
    min_sequences: int = 25,
    h0_bits_per_token: float = H_0,
    seed: int = 20261213,
) -> ClosedLoopCorpus:
    """Generate unsaturated uniform V=20 random sequence pool with D * H_{0,q} / P >= target_bits_per_param."""
    n_seqs = max(
        int(min_sequences),
        int(math.ceil(float(target_bits_per_param) * float(p_total) / (float(seq_len) * max(1e-6, float(h0_bits_per_token))))),
    )
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    seqs = rng.integers(0, VOCAB_AA, size=(n_seqs, int(seq_len)), dtype=np.uint8)
    lens = np.full(n_seqs, int(seq_len), dtype=np.int32)
    offsets = np.arange(0, (n_seqs + 1) * int(seq_len), int(seq_len), dtype=np.int64)
    cids = np.asarray([f"rand_{i}" for i in range(n_seqs)], dtype=str)
    return ClosedLoopCorpus(
        tokens_flat=seqs.reshape(-1),
        offsets=offsets,
        lengths=lens,
        cluster_ids=cids,
        fold_ids=cids,
        seq_ids=cids,
    )


ALIGNMENT_MATCHED_STEPS: int = 37_500  # 150 epochs * 250 steps/epoch in alignment dynamics


def _lookup_c_at_half_epoch(trajectory: Sequence[Mapping[str, Any]], epoch: int) -> float | None:
    """Return recorded c(E/2) (interpolated across trajectory epochs) for strict log-doubling plateau check."""
    if not trajectory or epoch < 2:
        return None
    half_ep = 0.5 * float(epoch)
    pts = [(float(r["epoch"]), float(r["c"])) for r in trajectory if "epoch" in r and "c" in r]
    if not pts or pts[0][0] > half_ep:
        return None
    eps = np.asarray([p[0] for p in pts], dtype=np.float64)
    cs = np.asarray([p[1] for p in pts], dtype=np.float64)
    return float(np.interp(half_ep, eps, cs))


def evaluate_plateau(
    trajectory: Sequence[Mapping[str, Any]],
    *,
    rel_tol: float = PLATEAU_REL_TOL,
    abs_tol_bpp: float = PLATEAU_ABS_TOL_BPP,
    min_c: float = MIN_C_FOR_PLATEAU,
) -> dict[str, Any]:
    """Derive the log-doubling plateau verdict from a capacity trajectory alone.

    Shared by the runner and by the reader-side recomputation so one criterion produces every
    verdict. A trajectory that does not span a full epoch doubling cannot be judged: that case is
    reported as ``capacity_status='unevaluable'`` with ``converged_plateau=False``, never as
    converged.
    """
    recs = [r for r in trajectory if "epoch" in r and "c" in r]
    if not recs:
        return {
            "converged_plateau": False,
            "capacity_status": "unevaluable",
            "final_epoch": None,
            "final_c": None,
            "c_at_half_budget": None,
            "late_c_rel_gain": None,
            "plateau_rel_tol": float(rel_tol),
            "plateau_abs_tol_bpp": float(abs_tol_bpp),
            "min_c_for_plateau": float(min_c),
            "unevaluable_reason": "trajectory holds no (epoch, c) points",
        }
    final = recs[-1]
    final_ep = int(round(float(final["epoch"])))
    final_c = float(final["c"])
    c_half = _lookup_c_at_half_epoch(recs[:-1], final_ep)
    out: dict[str, Any] = {
        "final_epoch": final_ep,
        "final_c": final_c,
        "c_at_half_budget": c_half,
        "plateau_rel_tol": float(rel_tol),
        "plateau_abs_tol_bpp": float(abs_tol_bpp),
        "min_c_for_plateau": float(min_c),
    }
    if c_half is None:
        out.update({
            "converged_plateau": False,
            "capacity_status": "unevaluable",
            "late_c_rel_gain": None,
            "unevaluable_reason": f"trajectory does not reach E/2 = {0.5 * final_ep} below its final epoch {final_ep}",
        })
        return out
    late_rel_gain = (final_c - c_half) / max(abs(final_c), 1e-6)
    converged = bool(
        final_c >= float(min_c)
        and final_c >= c_half - float(abs_tol_bpp)
        and abs(late_rel_gain) <= float(rel_tol)
    )
    out.update({
        "late_c_rel_gain": float(late_rel_gain),
        "converged_plateau": converged,
        "capacity_status": "converged_plateau" if converged else "budget_limited",
    })
    return out


def _receipt_plateau_tolerances(doc: Mapping[str, Any]) -> dict[str, float]:
    """Resolve the plateau tolerances a receipt was judged under, falling back to the current criterion."""
    return {
        "rel_tol": float(doc["plateau_rel_tol"]) if doc.get("plateau_rel_tol") is not None else PLATEAU_REL_TOL,
        "abs_tol_bpp": (
            float(doc["plateau_abs_tol_bpp"]) if doc.get("plateau_abs_tol_bpp") is not None else PLATEAU_ABS_TOL_BPP
        ),
        "min_c": float(doc["min_c_for_plateau"]) if doc.get("min_c_for_plateau") is not None else MIN_C_FOR_PLATEAU,
    }


def evaluate_supply_receipt(doc: Mapping[str, Any], *, source: str) -> dict[str, Any]:
    """Re-derive one supply receipt's convergence verdict and zero-rule headroom from its own record.

    The stored ``converged_plateau`` / ``capacity_status`` flags are never trusted: receipts written
    under an earlier criterion carry flags that contradict their own recorded ``late_c_rel_gain``.
    ``stale_converged_flag`` marks that disagreement so it is visible rather than silently corrected.
    """
    if str(doc.get("experiment", "")) != "supply_capacity_calibration":
        raise ValueError(
            f"Supply receipt {source!r} has experiment={doc.get('experiment')!r}; "
            f"expected 'supply_capacity_calibration'"
        )
    if doc.get("c_inf") is None:
        raise ValueError(f"Supply receipt {source!r} has no c_inf and cannot be evaluated")
    tols = _receipt_plateau_tolerances(doc)
    verdict = evaluate_plateau(list(doc.get("trajectory") or []), **tols)
    c_val = float(doc["c_inf"])

    p_total = float(doc["P"]) if doc.get("P") is not None else None
    if doc.get("D_H0_over_P") is not None:
        d_h0_over_p: float | None = float(doc["D_H0_over_P"])
    elif doc.get("D") is not None and doc.get("H_0") is not None and p_total:
        d_h0_over_p = float(doc["D"]) * float(doc["H_0"]) / p_total
    else:
        d_h0_over_p = None
    headroom = (d_h0_over_p / c_val) if (d_h0_over_p is not None and c_val > 0.0) else None

    p_core = float(doc["P_core"]) if doc.get("P_core") is not None else None
    non_core_fraction = (1.0 - p_core / p_total) if (p_core is not None and p_total) else None
    p_trainable = float(doc["P_trainable"]) if doc.get("P_trainable") is not None else None
    frozen_fraction = (1.0 - p_trainable / p_total) if (p_trainable is not None and p_total) else None

    peak_lr = doc.get("peak_lr")
    n_layers = doc.get("n_layers")
    lr_mult_vs_law: float | None = doc.get("lr_mult_vs_width_law")
    if lr_mult_vs_law is None and peak_lr is not None and n_layers is not None:
        lr_mult_vs_law = width_law_lr_multiplier(float(peak_lr), int(n_layers), str(doc["objective"]))

    stored_conv = doc.get("converged_plateau")
    failed: list[str] = []
    if verdict["capacity_status"] == "unevaluable":
        failed.append("evaluable_trajectory")
    elif not verdict["converged_plateau"]:
        failed.append("converged_plateau")
    if headroom is None:
        failed.append("zero_rule_headroom_recoverable")
    elif headroom < ZERO_RULE_HEADROOM_MIN:
        failed.append("zero_rule_headroom")

    return {
        "source": str(source),
        "objective": str(doc["objective"]),
        "n_layers": int(n_layers) if n_layers is not None else None,
        "target_head": str(doc.get("target_head", "aa20")),
        "P": int(p_total) if p_total is not None else None,
        "c_inf": c_val,
        "c_inf_core": doc.get("c_inf_core"),
        "c_inf_trainable": doc.get("c_inf_trainable"),
        "max_epochs_budget": doc.get("max_epochs_budget"),
        "lr_scaling_mode": doc.get("lr_scaling_mode"),
        "lr_mult_vs_width_law": lr_mult_vs_law,
        "zero_rule_headroom": headroom,
        "zero_rule_headroom_required": ZERO_RULE_HEADROOM_MIN,
        "non_core_fraction": non_core_fraction,
        "frozen_fraction": frozen_fraction,
        "stored_converged_plateau": stored_conv,
        "stale_converged_flag": bool(stored_conv is not None and bool(stored_conv) != verdict["converged_plateau"]),
        "failed_conditions": failed,
        **verdict,
    }


def require_comparable_supply_ladder(
    verdicts: Sequence[Mapping[str, Any]],
    *,
    ladder: str,
    allow_provisional_c: bool = False,
) -> dict[str, Any]:
    """Refuse a supply ladder that cannot back a P* or eta sizing decision, and stamp the one that can.

    Raises naming the receipt and the failed condition. ``allow_provisional_c`` is the explicit
    opt-in for proceeding on a known-unconverged or low-headroom value: it waives only the
    conditions in :data:`WAIVABLE_SUPPLY_CONDITIONS` and stamps the result ``provisional``, so the
    downstream receipt records that it was sized against a value that is not ``c_inf``. It never
    waives an unevaluable receipt, LR incomparability, or parameter-accounting incomparability,
    because those make the ladder meaningless rather than merely preliminary.
    """
    if not verdicts:
        raise ValueError(f"Supply ladder {ladder!r} has no receipts; refusing to size against a missing measurement")

    hard_failures: list[str] = []
    waived: list[str] = []
    for v in verdicts:
        for cond in v["failed_conditions"]:
            detail = (
                f"{v['source']} (L={v['n_layers']}, c={v['c_inf']:.4g}, "
                f"late_c_rel_gain={v['late_c_rel_gain']}, headroom={v['zero_rule_headroom']}): {cond}"
            )
            if cond in WAIVABLE_SUPPLY_CONDITIONS and allow_provisional_c:
                waived.append(detail)
            else:
                hard_failures.append(detail)
    if hard_failures:
        raise ValueError(
            f"Supply ladder {ladder!r} is not usable for P* / eta; failed conditions:\n  "
            + "\n  ".join(hard_failures)
            + (
                ""
                if allow_provisional_c
                else "\n  (pass the explicit provisional opt-in to proceed on a known-unconverged or "
                "low-headroom c; it cannot waive an unevaluable receipt)"
            )
        )

    lr_stamp = check_ladder_lr_comparability(list(verdicts), ladder=ladder)

    fracs = [(v["non_core_fraction"], v["source"], v["n_layers"]) for v in verdicts]
    if any(f is None for f, _, _ in fracs):
        unknown = [s for f, s, _ in fracs if f is None]
        raise ValueError(
            f"Supply ladder {ladder!r} cannot verify parameter accounting: receipts {unknown} do not record P_core"
        )
    spread = max(f for f, _, _ in fracs) - min(f for f, _, _ in fracs)  # type: ignore[type-var]
    if spread > LADDER_NON_CORE_FRACTION_SPREAD_MAX:
        detail = ", ".join(f"L{n}:{f:.4f}({s})" for f, s, n in sorted(fracs, key=lambda x: x[2]))
        raise ValueError(
            f"Supply ladder {ladder!r} non-core parameter fraction spans {spread:.4f} across rungs [{detail}], "
            f"above the {LADDER_NON_CORE_FRACTION_SPREAD_MAX:.2f} limit; a shrinking head fraction would read as a "
            f"capacity gain. Compare c_inf_core instead of c_inf for these rungs."
        )

    provisional = bool(waived)
    return {
        "schema": SUPPLY_STATUS_SCHEMA,
        "ladder": str(ladder),
        "sources": [str(v["source"]) for v in verdicts],
        "n_layers": [v["n_layers"] for v in verdicts],
        "c_inf_by_source": {str(v["source"]): float(v["c_inf"]) for v in verdicts},
        "capacity_status": "provisional_budget_limited" if provisional else "converged_plateau",
        "provisional": provisional,
        "waived_conditions": waived,
        "late_c_rel_gain_max": max(
            (abs(float(v["late_c_rel_gain"])) for v in verdicts if v["late_c_rel_gain"] is not None),
            default=None,
        ),
        "zero_rule_headroom_min_observed": min(
            (float(v["zero_rule_headroom"]) for v in verdicts if v["zero_rule_headroom"] is not None),
            default=None,
        ),
        "zero_rule_headroom_min_required": ZERO_RULE_HEADROOM_MIN,
        "stale_converged_flags": [str(v["source"]) for v in verdicts if v["stale_converged_flag"]],
        "non_core_fraction_spread": float(spread),
        **lr_stamp,
    }


def extract_budget_matched_c(
    doc_or_trajectory: Any,
    *,
    steps_per_epoch: int = 25,
    converged_plateau: bool = False,
    target_steps: int = ALIGNMENT_MATCHED_STEPS,
    target_epoch: float = 150.0,
) -> dict[str, float | None]:
    """Extract step-matched c_eff_150ep (37,500 steps) and epoch-matched c_at_epoch_150 from a supply receipt or trajectory.

    When the budget target falls beyond the end of the trajectory the final value may only stand in
    for it if the run plateaued. For a receipt both the verdict and the matched values are re-derived
    from the stored trajectory rather than read from the stored fields, so a stale
    ``converged_plateau=True`` cannot extrapolate a budget-matched capacity that was never measured;
    the stored fields are used only when the receipt carries no trajectory to re-derive them from.
    """
    if isinstance(doc_or_trajectory, dict):
        traj = list(doc_or_trajectory.get("trajectory") or [])
        steps_per_ep = max(1, int(doc_or_trajectory.get("steps_per_epoch", steps_per_epoch)))
        conv = bool(
            evaluate_plateau(traj, **_receipt_plateau_tolerances(doc_or_trajectory))["converged_plateau"]
        )
        c_eff_saved = None if traj else doc_or_trajectory.get("c_eff_150ep")
        c_ep150_saved = None if traj else doc_or_trajectory.get("c_at_epoch_150")
    else:
        traj = list(doc_or_trajectory or [])
        steps_per_ep = max(1, int(steps_per_epoch))
        conv = bool(converged_plateau)
        c_eff_saved = None
        c_ep150_saved = None

    c_eff: float | None = float(c_eff_saved) if c_eff_saved is not None else None
    c_ep150: float | None = float(c_ep150_saved) if c_ep150_saved is not None else None
    if traj and (c_eff is None or c_ep150 is None):
        pts = sorted(
            (
                float(r["epoch"]),
                float(r.get("global_step", int(r["epoch"]) * steps_per_ep)),
                float(r["c"]),
            )
            for r in traj
            if "epoch" in r and "c" in r
        )
        if pts:
            eps = np.asarray([p[0] for p in pts], dtype=np.float64)
            stps = np.asarray([p[1] for p in pts], dtype=np.float64)
            cs = np.asarray([p[2] for p in pts], dtype=np.float64)
            if c_eff is None:
                if float(target_steps) <= float(stps[-1]):
                    c_eff = float(np.interp(float(target_steps), stps, cs))
                elif conv:
                    c_eff = float(cs[-1])
            if c_ep150 is None:
                if float(target_epoch) <= float(eps[-1]):
                    c_ep150 = float(np.interp(float(target_epoch), eps, cs))
                elif conv:
                    c_ep150 = float(cs[-1])
    return {"c_eff_150ep": c_eff, "c_at_epoch_150": c_ep150}


def _build_eval_milestones(max_epochs: int, steps_per_epoch: int = 25) -> set[int]:
    milestones: set[int] = set()
    e = 1
    while e <= max_epochs:
        milestones.add(e)
        e *= 2
    ep_matched = max(1, int(round(float(ALIGNMENT_MATCHED_STEPS) / float(max(1, steps_per_epoch)))))
    for extra in (ep_matched, 150, 300, 600, 1200, 1500, 2500, 3000, 6000, 12_000, 20_000, 24_000, 30_000, 40_000):
        if extra <= max_epochs:
            milestones.add(extra)
    milestones.add(max_epochs)
    return milestones


def _resolve_supply_lrs(cfg: SupplyCalibrationConfig, canon: str) -> tuple[float, float]:
    mode = str(cfg.lr_scaling_mode).strip().lower()
    if mode not in VALID_LR_SCALING_MODES:
        raise ValueError(f"Unsupported lr_scaling_mode={cfg.lr_scaling_mode!r}; expected one of {VALID_LR_SCALING_MODES}")
    if mode == "smooth_width":
        adamw_lr, muon_lr = compute_width_scaled_lr(32 * int(cfg.n_layers), canon, lr_mult=float(cfg.lr_mult))
        if cfg.peak_lr is not None:
            adamw_lr = float(cfg.peak_lr)
        if cfg.muon_lr is not None:
            muon_lr = float(cfg.muon_lr)
        return float(adamw_lr), float(muon_lr)
    return resolve_calibrated_lrs(
        cfg.n_layers,
        canon,
        lr_table_path=cfg.lr_table_path,
        peak_lr_override=cfg.peak_lr,
        muon_lr_override=cfg.muon_lr,
        lr_mult=cfg.lr_mult,
    )


def run_supply_calibration(
    cfg: SupplyCalibrationConfig,
    *,
    device: torch.device | str = "cuda:0",
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Train proportional backbone on unsaturated uniform random pool with WSD plateau cooldown."""
    dev = torch.device(device)
    canon = canonicalize_objective(cfg.objective)
    head = str(cfg.target_head).strip().lower()
    if head not in VALID_TARGET_HEADS:
        raise ValueError(f"Unsupported target_head={cfg.target_head!r}; expected one of {VALID_TARGET_HEADS}")
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1
    ac_ctx = _autocast_ctx(dev, cfg.precision)

    is_vq = head in ("vq_4096_trainable", "vq_4096_frozen")
    is_cont = head == "cont_geom_eps"
    out_vocab = 4096 if is_vq else VOCAB_AA
    cont_dim = int(cfg.cont_dim) if is_cont else 0
    if is_cont and cont_dim < 1:
        raise ValueError(f"cont_dim must be >= 1 for target_head='cont_geom_eps', got {cont_dim}")
    h0_head = _head_prior_entropy_bits(head, cont_dim=max(1, cont_dim), tolerance_eps=float(cfg.tolerance_eps))

    m_cfg = ProportionalConfig(
        n_layers=cfg.n_layers,
        objective=canon,
        use_se3=False,
        max_seq_len=cfg.seq_len,
        output_vocab_size=out_vocab,
        freeze_output_head=(head == "vq_4096_frozen"),
        continuous_out_dim=cont_dim,
    )
    eff_peak_lr, eff_muon_lr = _resolve_supply_lrs(cfg, canon)
    eff_max_epochs = int(cfg.max_epochs) if cfg.max_epochs is not None else default_max_epochs_for_objective(canon)

    torch.manual_seed(cfg.seed)
    base_model = ProportionalTransformer(m_cfg).to(device=dev)
    p_info = count_proportional_parameters(base_model)
    p_total = int(p_info["n_params_total"])
    p_core = int(p_info["n_params_core"])
    p_trainable = int(p_info["n_params_trainable"])

    min_pool_seqs = max(
        25,
        int(cfg.fixed_steps_per_epoch) if cfg.fixed_steps_per_epoch is not None else int(cfg.steps_per_epoch),
    )
    corpus = generate_unsaturated_random_pool(
        p_total,
        target_bits_per_param=cfg.target_bits_per_param,
        seq_len=cfg.seq_len,
        min_sequences=min_pool_seqs,
        h0_bits_per_token=h0_head,
        seed=cfg.seed + 71,
    )
    n_seqs = corpus.n_sequences
    d_tokens = corpus.total_tokens

    # Independent random high-cardinality VQ targets or continuous Gaussian targets when heterogeneous head is active
    rng_tgt = np.random.Generator(np.random.PCG64(int(cfg.seed) + 131))
    vq_targets_all: np.ndarray | None = (
        rng_tgt.integers(0, out_vocab, size=(n_seqs, int(cfg.seq_len)), dtype=np.int32) if is_vq else None
    )
    cont_targets_all: np.ndarray | None = (
        rng_tgt.standard_normal(size=(n_seqs, int(cfg.seq_len), cont_dim)).astype(np.float32) if is_cont else None
    )

    eval_n = min(n_seqs, int(cfg.eval_max_seqs))
    eval_idx = np.arange(eval_n, dtype=np.int64)
    if eval_n >= 3:
        eval_idx_parts = [np.asarray(part, dtype=np.int64) for part in np.array_split(eval_idx, 3)]
        eval_sets = [corpus.subset(part) for part in eval_idx_parts]
    else:
        eval_idx_parts = [eval_idx]
        eval_sets = [corpus.subset(eval_idx)]

    if cfg.use_compile and hasattr(torch, "compile"):
        base_model = torch.compile(base_model)  # type: ignore[assignment]
    if is_dist:
        model: nn.Module = DDP(
            base_model,
            device_ids=[dev.index] if dev.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=is_cont,
        )
    else:
        model = base_model

    opt = build_infosd_optimizer(
        model,
        optimizer_name=cfg.optimizer,
        peak_lr=eff_peak_lr,
        muon_lr=eff_muon_lr,
        weight_decay=cfg.weight_decay,
        device=dev,
    )

    mb_seqs = int(cfg.micro_batch_seqs) if cfg.micro_batch_seqs is not None else default_micro_batch_seqs(cfg.n_layers)
    if cfg.fixed_steps_per_epoch is not None:
        steps_per_ep = max(1, int(cfg.fixed_steps_per_epoch))
    else:
        steps_per_ep = max(
            1,
            int(cfg.steps_per_epoch),
            int(math.ceil(float(n_seqs) / float(max(16, int(cfg.max_global_batch_seqs))))),
        )
    warmup_steps = max(1, int(cfg.warmup_epochs) * steps_per_ep)
    gen = torch.Generator(device=dev)
    eval_milestones = _build_eval_milestones(eff_max_epochs, steps_per_ep)
    mandatory_cd_start = (
        max(1, int(round((1.0 - float(cfg.cooldown_fraction)) * float(eff_max_epochs))))
        if eff_max_epochs >= 20
        else None
    )
    if mandatory_cd_start is not None:
        eval_milestones.add(mandatory_cd_start)

    trajectory: list[dict[str, Any]] = []
    best_loss: float = float("inf")
    e_mem_0p02: int | None = None
    e_mem_0p05: int | None = None
    prev_check_c: float | None = None
    consecutive_low_gain = 0
    early_plateau_triggered = False
    cooldown_start_epoch: int | None = None
    cooldown_end_epoch: int | None = None
    global_step = 0
    epoch = 0

    def _unwrap_model(m: nn.Module) -> nn.Module:
        cur = m.module if hasattr(m, "module") else m
        if hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        return cur

    ckpt_path = Path(cfg.checkpoint_path) if cfg.checkpoint_path is not None else None

    def _save_resume_checkpoint(ep: int) -> None:
        if ckpt_path is None or rank != 0:
            return
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        mc_cur = extract_budget_matched_c(trajectory, steps_per_epoch=steps_per_ep, converged_plateau=False)
        state = {
            "meta": {
                "n_layers": int(cfg.n_layers),
                "objective": canon,
                "target_head": head,
                "optimizer": str(cfg.optimizer),
                "seed": int(cfg.seed),
                "steps_per_epoch": int(steps_per_ep),
            },
            "epoch": int(ep),
            "global_step": int(global_step),
            "model": {k: v.detach().cpu() for k, v in _unwrap_model(model).state_dict().items()},
            "optimizer": opt.state_dict(),
            "best_loss": float(best_loss),
            "plateau_count": int(consecutive_low_gain),
            "early_plateau_triggered": bool(early_plateau_triggered),
            "prev_check_c": prev_check_c,
            "e_mem_0p02": e_mem_0p02,
            "e_mem_0p05": e_mem_0p05,
            "cooldown_start_epoch": cooldown_start_epoch,
            "cooldown_end_epoch": cooldown_end_epoch,
            "history": list(trajectory),
            "c_eff_150ep": mc_cur["c_eff_150ep"],
        }
        tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
        torch.save(state, tmp_path)
        os.replace(tmp_path, ckpt_path)

    # Seamless Spot-preemption resume if checkpoint_path exists
    has_ckpt = ckpt_path is not None and ckpt_path.is_file()
    if is_dist:
        flag_box = [has_ckpt]
        dist.broadcast_object_list(flag_box, src=0)
        has_ckpt = bool(flag_box[0])
    if has_ckpt and ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = ckpt.get("meta") or {}
        if meta and (
            meta.get("n_layers") != int(cfg.n_layers)
            or meta.get("objective") != canon
            or meta.get("target_head", "aa20") != head
            or meta.get("optimizer") != str(cfg.optimizer)
            or meta.get("seed") != int(cfg.seed)
        ):
            raise ValueError(
                f"Supply resume checkpoint {ckpt_path} metadata {meta} does not match config "
                f"(n_layers={cfg.n_layers}, objective={canon}, target_head={head}, optimizer={cfg.optimizer}, seed={cfg.seed})"
            )
        raw_m = _unwrap_model(model)
        raw_m.load_state_dict(ckpt["model"])
        if is_dist:
            for p in raw_m.parameters():
                dist.broadcast(p.data, src=0)
            for b in raw_m.buffers():
                dist.broadcast(b.data, src=0)
        opt.load_state_dict(ckpt["optimizer"])
        for st in opt.state.values():
            if isinstance(st, dict):
                for k_st, v_st in list(st.items()):
                    if isinstance(v_st, torch.Tensor):
                        st[k_st] = v_st.to(device=dev)
        epoch = int(ckpt["epoch"])
        global_step = int(ckpt.get("global_step", epoch * steps_per_ep))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        consecutive_low_gain = int(ckpt.get("plateau_count", 0))
        early_plateau_triggered = bool(ckpt.get("early_plateau_triggered", False))
        prev_check_c = ckpt.get("prev_check_c")
        e_mem_0p02 = ckpt.get("e_mem_0p02")
        e_mem_0p05 = ckpt.get("e_mem_0p05")
        cooldown_start_epoch = ckpt.get("cooldown_start_epoch")
        cooldown_end_epoch = ckpt.get("cooldown_end_epoch")
        trajectory = list(ckpt.get("history") or [])
        if rank == 0:
            print(
                f"[supply:{canon}:{head}:L{cfg.n_layers}] resumed from {ckpt_path} at epoch={epoch} "
                f"(global_step={global_step}, history={len(trajectory)}, plateau_count={consecutive_low_gain})",
                flush=True,
            )

    @torch.no_grad()
    def _eval_heterogeneous_sets() -> dict[str, Any]:
        raw_m = _unwrap_model(model)
        was_t = raw_m.training
        raw_m.eval()
        per_set_loss: list[float] = []
        per_set_mse: list[float] = []
        ev_bs = min(mb_seqs, 64)
        ev_gen = torch.Generator(device=dev)
        try:
            for s_idx, idx_part in enumerate(eval_idx_parts):
                num_sum = 0.0
                den_sum = 0.0
                my_part = idx_part[rank::world]
                for st_i in range(0, my_part.size, ev_bs):
                    sub_i = my_part[st_i : st_i + ev_bs]
                    toks, lens, _, _ = corpus.collate_batch(sub_i, device=dev, pad_to_multiple=1)
                    ev_gen.manual_seed(cfg.seed + 999 + 10007 * s_idx + st_i)
                    batch = prepare_closed_loop_batch(toks, lens, canon, generator=ev_gen)
                    if is_vq:
                        assert vq_targets_all is not None
                        tgt_v = torch.from_numpy(vq_targets_all[sub_i]).to(device=dev, dtype=torch.long)
                        with ac_ctx:
                            logits = raw_m(batch.input_ids, batch.attention_mask)
                        ce = F.cross_entropy(logits.float().transpose(1, 2), tgt_v, reduction="none") / LN2
                        num_sum += float(torch.where(batch.loss_mask, ce, torch.zeros_like(ce)).sum().item())
                        den_sum += float(batch.loss_mask.sum().item())
                    else:
                        assert cont_targets_all is not None
                        tgt_c = torch.from_numpy(cont_targets_all[sub_i]).to(device=dev, dtype=torch.float32)
                        with ac_ctx:
                            pred = raw_m.forward_continuous(batch.input_ids, batch.attention_mask)
                        sq = (pred.float() - tgt_c) ** 2
                        msk_e = batch.loss_mask.unsqueeze(-1).expand_as(sq)
                        num_sum += float(torch.where(msk_e, sq, torch.zeros_like(sq)).sum().item())
                        den_sum += float(msk_e.sum().item())
                if is_dist:
                    t_r = torch.tensor([num_sum, den_sum], dtype=torch.float64, device=dev)
                    dist.all_reduce(t_r, op=dist.ReduceOp.SUM)
                    num_sum, den_sum = float(t_r[0].item()), float(t_r[1].item())
                metric = num_sum / max(1.0, den_sum)
                if is_cont:
                    per_set_mse.append(metric)
                    per_set_loss.append(gaussian_tolerance_nll_bits(metric, float(cfg.tolerance_eps), dim=cont_dim))
                else:
                    per_set_loss.append(metric)
        finally:
            if was_t:
                raw_m.train()
        m_l, se_l = _mean_and_se(per_set_loss)
        out_ev: dict[str, Any] = {
            "loss_bits_per_res": m_l,
            "loss_bits_per_res_per_set": per_set_loss,
            "loss_bits_per_res_se_3set": se_l,
        }
        if is_cont:
            m_mse, _ = _mean_and_se(per_set_mse)
            out_ev["mse_T"] = m_mse
        return out_ev

    def _eval_and_record(ep: int, phase: str) -> float:
        nonlocal best_loss, e_mem_0p02, e_mem_0p05
        if is_vq or is_cont:
            ev = _eval_heterogeneous_sets()
        else:
            ev = evaluate_holdout_sets_nll(
                model,
                eval_sets,
                objective=canon,
                eval_mode="native",
                batch_size=min(mb_seqs, 64),
                precision=cfg.precision,
                n_draws=16,
                eval_seed=cfg.seed + 999,
            )
        l_t = float(ev["loss_bits_per_res"])
        if l_t < best_loss:
            best_loss = l_t
        l_t_per_set = list(ev["loss_bits_per_res_per_set"])
        c_val = float(d_tokens) * max(0.0, h0_head - l_t) / float(p_total)
        c_per_set = [float(d_tokens) * max(0.0, h0_head - lv) / float(p_total) for lv in l_t_per_set]
        _, c_se_3set = _mean_and_se(c_per_set)
        c_core = float(d_tokens) * max(0.0, h0_head - l_t) / float(p_core)
        c_train = float(d_tokens) * max(0.0, h0_head - l_t) / float(max(1, p_trainable))
        if e_mem_0p02 is None and c_val >= 0.02:
            e_mem_0p02 = ep
        if e_mem_0p05 is None and c_val >= 0.05:
            e_mem_0p05 = ep
        rec: dict[str, Any] = {
            "epoch": int(ep),
            "global_step": int(global_step),
            "phase": phase,
            "L_T": l_t,
            "L_T_per_set": l_t_per_set,
            "L_T_se_3set": float(ev["loss_bits_per_res_se_3set"]),
            "c": c_val,
            "c_per_set": c_per_set,
            "c_se_3set": c_se_3set,
            "c_core": c_core,
            "c_backbone": c_core,
            "c_trainable": c_train,
        }
        if is_cont and "mse_T" in ev:
            rec["mse_T"] = float(ev["mse_T"])
        trajectory.append(rec)
        if progress_callback is not None and rank == 0:
            progress_callback(rec)
        return c_val

    if not trajectory:
        _eval_and_record(0, "init")

    while epoch < (cooldown_end_epoch if cooldown_end_epoch is not None else eff_max_epochs):
        epoch += 1
        model.train()
        rng = np.random.Generator(np.random.PCG64([cfg.seed, epoch]))
        perm = rng.permutation(n_seqs)
        step_splits = np.array_split(perm, steps_per_ep)

        for s_i, step_idx in enumerate(step_splits):
            if step_idx.size == 0:
                continue
            global_step += 1
            if cooldown_start_epoch is not None and cooldown_end_epoch is not None:
                tot_cd_steps = max(1, (cooldown_end_epoch - cooldown_start_epoch) * steps_per_ep)
                cd_progress = min(
                    1.0,
                    float((epoch - cooldown_start_epoch - 1) * steps_per_ep + s_i + 1) / float(tot_cd_steps),
                )
                lr_scale = 0.5 * (1.0 + math.cos(math.pi * cd_progress))
            else:
                lr_scale = min(1.0, float(global_step) / float(warmup_steps))
            set_optimizer_lr(opt, eff_peak_lr * lr_scale, peak_lr=eff_peak_lr)
            for g in opt.param_groups:
                if g.get("use_muon", False):
                    g["lr"] = eff_muon_lr * lr_scale

            opt.zero_grad(set_to_none=True)
            total_step_seqs = float(step_idx.size)
            my_idx = step_idx[rank::world]
            if my_idx.size > 0:
                mb_chunks = [my_idx[k : k + mb_seqs] for k in range(0, my_idx.size, mb_seqs)]
                for c_i, mb_idx in enumerate(mb_chunks):
                    is_last = c_i == (len(mb_chunks) - 1)
                    toks, lens, _, _ = corpus.collate_batch(mb_idx, device=dev, pad_to_multiple=(1 if (is_vq or is_cont) else 8))
                    gen.manual_seed(cfg.seed + 3001 * global_step + 19 * rank + c_i)
                    batch = prepare_closed_loop_batch(toks, lens, canon, generator=gen)
                    w = float(world) * float(mb_idx.size) / max(1.0, total_step_seqs)
                    with ddp_sync_context(model, is_last):
                        with ac_ctx:
                            if is_vq:
                                assert vq_targets_all is not None
                                tgt_v = torch.from_numpy(vq_targets_all[mb_idx]).to(device=dev, dtype=torch.long)
                                logits = model(batch.input_ids, batch.attention_mask)
                                ce = F.cross_entropy(logits.float().transpose(1, 2), tgt_v, reduction="none")
                                loss = (torch.where(batch.loss_mask, ce, torch.zeros_like(ce)).sum() / batch.loss_mask.float().sum().clamp(min=1.0)) * w
                            elif is_cont:
                                assert cont_targets_all is not None
                                tgt_c = torch.from_numpy(cont_targets_all[mb_idx]).to(device=dev, dtype=torch.float32)
                                pred = model(batch.input_ids, batch.attention_mask, return_continuous=True)
                                sq = (pred.float() - tgt_c) ** 2
                                msk_e = batch.loss_mask.unsqueeze(-1).expand_as(sq)
                                loss = (torch.where(msk_e, sq, torch.zeros_like(sq)).sum() / msk_e.float().sum().clamp(min=1.0)) * w
                            else:
                                logits = model(batch.input_ids, batch.attention_mask)
                                loss = compute_closed_loop_loss(logits, batch) * w
                        loss.backward()
            else:
                toks, lens, _, _ = corpus.collate_batch(step_idx[:1], device=dev, pad_to_multiple=(1 if (is_vq or is_cont) else 8))
                batch = prepare_closed_loop_batch(toks, lens, canon)
                with ac_ctx:
                    if is_cont:
                        pred = model(batch.input_ids, batch.attention_mask, return_continuous=True)
                        loss = (pred.float() ** 2).mean() * 0.0
                    else:
                        logits = model(batch.input_ids, batch.attention_mask)
                        loss = (logits.float() ** 2).mean() * 0.0
                loss.backward()

            raw = model.module if hasattr(model, "module") else model
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            opt.step()

        if cooldown_end_epoch is not None and epoch >= cooldown_end_epoch:
            _eval_and_record(epoch, "cooldown_final")
            break

        if cooldown_start_epoch is None and epoch in eval_milestones:
            c_cur = _eval_and_record(epoch, "constant_lr")
            min_plat_ep = max(
                int(cfg.min_epochs_before_plateau),
                2 * int(e_mem_0p05) if e_mem_0p05 is not None else int(cfg.min_epochs_before_plateau),
            )
            c_half = _lookup_c_at_half_epoch(trajectory[:-1], epoch)
            if (
                e_mem_0p05 is not None
                and epoch >= min_plat_ep
                and c_cur >= float(cfg.min_c_for_plateau)
                and c_half is not None
            ):
                doubling_abs_gain = c_cur - c_half
                doubling_rel_gain = doubling_abs_gain / max(c_cur, 1e-6)
                mono_ok = (
                    c_cur >= c_half - 0.5 * float(cfg.plateau_abs_tol_bpp)
                    and c_cur >= (float(prev_check_c) if prev_check_c is not None else 0.0) - 0.5 * float(cfg.plateau_abs_tol_bpp)
                )
                if (
                    mono_ok
                    and abs(doubling_rel_gain) <= float(cfg.plateau_rel_tol)
                    and abs(doubling_abs_gain) <= float(cfg.plateau_abs_tol_bpp)
                ):
                    consecutive_low_gain += 1
                else:
                    consecutive_low_gain = 0
                if consecutive_low_gain >= cfg.plateau_consecutive_checks:
                    early_plateau_triggered = True
                    cooldown_start_epoch = epoch
                    cooldown_epochs = max(5, int(round(cfg.cooldown_fraction * float(epoch))))
                    cooldown_end_epoch = epoch + cooldown_epochs
            if cooldown_start_epoch is None and mandatory_cd_start is not None and epoch >= mandatory_cd_start:
                cooldown_start_epoch = epoch
                cooldown_epochs = max(5, eff_max_epochs - epoch)
                cooldown_end_epoch = epoch + cooldown_epochs
            prev_check_c = c_cur
            _save_resume_checkpoint(epoch)
        elif (
            ckpt_path is not None
            and int(cfg.checkpoint_every_epochs) > 0
            and epoch % int(cfg.checkpoint_every_epochs) == 0
        ):
            _save_resume_checkpoint(epoch)

    if not trajectory or trajectory[-1]["epoch"] != epoch:
        _eval_and_record(epoch, "final")

    final_rec = trajectory[-1]
    final_c = float(final_rec["c"])
    late_loss_slope = 0.0
    if len(trajectory) >= 3:
        prev_rec = trajectory[-2]
        dep = max(1, int(final_rec["epoch"]) - int(prev_rec["epoch"]))
        late_loss_slope = (float(final_rec["L_T"]) - float(prev_rec["L_T"])) / float(dep)
    verdict = evaluate_plateau(
        trajectory,
        rel_tol=float(cfg.plateau_rel_tol),
        abs_tol_bpp=float(cfg.plateau_abs_tol_bpp),
        min_c=float(cfg.min_c_for_plateau),
    )
    converged_plateau = bool(verdict["converged_plateau"])
    capacity_status = str(verdict["capacity_status"])

    matched_c = extract_budget_matched_c(
        trajectory,
        steps_per_epoch=steps_per_ep,
        converged_plateau=converged_plateau,
    )
    # c estimates the asymptotic ceiling c_inf only when the run plateaued *and* the zero-rule pool
    # is far from memorized; otherwise it is a lower bound set by this run's epoch budget, learning
    # rate and pool size.
    zero_rule_headroom = (
        float(d_tokens) * h0_head / float(p_total) / final_c if final_c > 0.0 else None
    )
    measured_quantity = (
        "c_inf_plateau_estimate"
        if (converged_plateau and zero_rule_headroom is not None and zero_rule_headroom >= ZERO_RULE_HEADROOM_MIN)
        else "c_budget_limited_lower_bound"
    )
    non_core_fraction = 1.0 - float(p_core) / float(p_total)
    head_fraction = float(p_info["n_params_output_head"]) / float(p_total)

    return sanitize_json({
        "experiment": "supply_capacity_calibration",
        "objective": canon,
        "target_head": head,
        "cont_dim": cont_dim,
        "tolerance_eps": float(cfg.tolerance_eps) if is_cont else None,
        "optimizer": str(cfg.optimizer),
        "precision": str(cfg.precision),
        "weight_decay": float(cfg.weight_decay),
        "lr_scaling_mode": str(cfg.lr_scaling_mode),
        "peak_lr": eff_peak_lr,
        "muon_lr": eff_muon_lr,
        "lr_mult": float(cfg.lr_mult),
        "lr_mult_vs_width_law": width_law_lr_multiplier(eff_peak_lr, int(cfg.n_layers), canon),
        "fixed_steps_per_epoch": cfg.fixed_steps_per_epoch,
        "steps_per_epoch": int(steps_per_ep),
        "alignment_matched_steps": ALIGNMENT_MATCHED_STEPS,
        "max_epochs_budget": int(eff_max_epochs),
        "target_bits_per_param": float(cfg.target_bits_per_param),
        "n_layers": int(cfg.n_layers),
        "P": p_total,
        "P_core": p_core,
        "P_backbone": p_core,
        "P_trainable": p_trainable,
        "P_output_head": int(p_info["n_params_output_head"]),
        "P_frozen": int(p_info["n_params_frozen"]),
        "non_core_fraction": non_core_fraction,
        "head_fraction": head_fraction,
        "frozen_fraction": float(p_info["n_params_frozen"]) / float(p_total),
        # Frozen parameters cannot hold any of the memorized bits, so they inflate the canonical
        # total-P denominator without contributing capacity; c_inf_trainable is the readout that
        # excludes them, and head_dominated marks where the total-P reading is head accounting.
        "capacity_denominator": "P_total",
        "head_dominated": bool(head_fraction > HEAD_DOMINATED_FRACTION),
        "head_dominated_fraction_threshold": HEAD_DOMINATED_FRACTION,
        "D": int(d_tokens),
        "n_sequences": int(n_seqs),
        "seq_len": int(cfg.seq_len),
        "H_0": h0_head,
        "D_H0_over_P": float(d_tokens) * h0_head / float(p_total),
        "zero_rule_headroom": zero_rule_headroom,
        "zero_rule_headroom_min_required": ZERO_RULE_HEADROOM_MIN,
        "L_T": float(final_rec["L_T"]),
        "L_T_per_set": final_rec["L_T_per_set"],
        "L_T_se_3set": float(final_rec["L_T_se_3set"]),
        "c_inf": final_c,
        "c_inf_per_set": final_rec["c_per_set"],
        "c_inf_se_3set": float(final_rec["c_se_3set"]),
        "c_inf_core": float(final_rec["c_core"]),
        "c_inf_backbone": float(final_rec["c_backbone"]),
        "c_inf_trainable": float(final_rec["c_trainable"]),
        "c_eff_150ep": matched_c["c_eff_150ep"],
        "c_at_epoch_150": matched_c["c_at_epoch_150"],
        "E_mem": e_mem_0p05,
        "E_mem_0p02": e_mem_0p02,
        "E_mem_0p05": e_mem_0p05,
        "cooldown_start_epoch": cooldown_start_epoch,
        "final_epoch": int(final_rec["epoch"]),
        "final_global_step": int(final_rec["global_step"]),
        "late_loss_slope": late_loss_slope,
        "late_c_rel_gain": verdict["late_c_rel_gain"],
        "c_at_half_budget": verdict["c_at_half_budget"],
        "plateau_rel_tol": float(cfg.plateau_rel_tol),
        "plateau_abs_tol_bpp": float(cfg.plateau_abs_tol_bpp),
        "plateau_consecutive_checks": int(cfg.plateau_consecutive_checks),
        "min_c_for_plateau": float(cfg.min_c_for_plateau),
        "early_plateau_triggered": early_plateau_triggered,
        "converged_plateau": converged_plateau,
        "capacity_status": capacity_status,
        "measured_quantity": measured_quantity,
        "trajectory": trajectory,
    })
