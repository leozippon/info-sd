"""Full-residue scoring, temperature fitting and three-way cross-fitting."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .data import DISJOINT_PASSES, LN2, VOCAB_SIZE, make_batch, plan_batches, use_packed_batches

ALL_PASSES = tuple(range(DISJOINT_PASSES))
LOG_TAU_BOUNDS = (-5.0, 5.0)


def _gather(rows, sizes):
    if len(sizes) == 1:
        return rows
    padded = rows.new_zeros((max(sizes), *rows.shape[1:]))
    padded[: len(rows)] = rows
    parts = [torch.empty_like(padded) for _ in sizes]
    dist.all_gather(parts, padded)
    return torch.cat([part[:n] for part, n in zip(parts, sizes)])


@torch.no_grad()
def cache_split_logits(model, split, objective, batch_tokens=65536, *, mask_passes=ALL_PASSES):
    passes = tuple(mask_passes) if objective == "mlm_15" else (None,)
    if objective == "mlm_15" and (
        not passes or len(set(passes)) != len(passes) or not set(passes) <= set(ALL_PASSES)
    ):
        raise ValueError("Expected distinct mask passes in 0..6")
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    plans = plan_batches(split, batch_tokens, rank=rank, world_size=world)
    full = objective == "ar" or len(passes) == DISJOINT_PASSES
    n = sum(p.tokens if full else sum(p.pass_counts[i] for i in passes) for p in plans)
    vocab_size = model.config.vocab_size
    logits = torch.empty(n, vocab_size, device=split.device)
    targets = torch.empty(n, device=split.device, dtype=torch.long)
    offsets = torch.empty_like(logits) if getattr(model, "base_prior", None) is not None else None
    offset = 0
    packed = use_packed_batches(split.device, model.config.arch)
    for plan in plans:
        for mask_pass in passes:
            batch = make_batch(split, plan, objective, mask_pass=mask_pass, packed=packed, vocab_size=vocab_size)
            end = offset + len(batch.loss_indices)
            if end == offset:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=split.device.type == "cuda"):
                if offsets is None:
                    logits[offset:end] = model(batch.input_ids, **batch.model_args())
                else:
                    logits[offset:end], offsets[offset:end] = model(
                        batch.input_ids, **batch.model_args(), return_base_offset=True
                    )
            targets[offset:end] = batch.targets.flatten()[batch.loss_indices]
            offset = end
    sizes = [n]
    if world > 1:
        counts = torch.empty(world, dtype=torch.long, device=split.device)
        dist.all_gather_into_tensor(counts, torch.tensor([n], device=split.device))
        sizes = counts.tolist()
    if offset != n or (full and sum(sizes) != split.total_tokens):
        raise RuntimeError("Incomplete residue coverage")
    cache = _gather(logits, sizes), _gather(targets, sizes)
    return cache if offsets is None else (*cache, _gather(offsets, sizes))


def _nll(logits, targets, base_offset=None):
    scores = logits.float()
    if base_offset is not None:
        scores = scores + base_offset
    return F.cross_entropy(scores, targets) / LN2


@torch.no_grad()
def score_at_frozen_temperature(logits, targets, tau_star, base_offset=None):
    if tau_star <= 0 or not math.isfinite(tau_star):
        raise ValueError("Invalid temperature")
    raw, cal = torch.stack((
        _nll(logits, targets, base_offset), _nll(logits.float() / tau_star, targets, base_offset)
    )).tolist()
    return dict(L_raw=raw, L_cal=cal, delta_cal=raw - cal)


@torch.no_grad()
def solve_temperature_calibration(logits, targets, log_tau_bounds=LOG_TAU_BOUNDS, base_offset=None):
    """Bracket in log temperature, then use convexity in inverse temperature."""
    lo, hi = log_tau_bounds
    if not lo < hi or not len(targets):
        raise ValueError("Invalid calibration bounds or empty pool")
    x = logits.float()
    raw = _nll(x, targets, base_offset)
    centered = x - x.gather(1, targets[:, None])
    base = None if base_offset is None else base_offset - base_offset.gather(1, targets[:, None])
    grid = torch.linspace(-hi, -lo, 41, device=x.device).exp()
    losses = grid.new_zeros(len(grid))
    for start in range(0, len(centered), 32768):
        chunk = centered[start:start + 32768]
        values = chunk.unsqueeze(0) * grid[:, None, None]
        if base is not None:
            values.add_(base[start:start + 32768])
        losses += values.logsumexp(-1).sum(1)
    best = losses.argmin().view(1)
    left, inv, right = grid.index_select(0, (best + best.new_tensor([-1, 0, 1])).clamp(0, len(grid) - 1))
    for _ in range(16):
        scaled = centered * inv
        prob = (scaled if base is None else scaled + base).softmax(-1)
        mean = (prob * centered).sum(-1, keepdim=True)
        grad = mean.sum()
        curvature = (prob * (centered - mean).square()).sum()
        left = torch.where(grad < 0, inv, left)
        right = torch.where(grad > 0, inv, right)
        proposal = inv - grad / curvature.clamp_min(1e-20)
        inv = torch.where((proposal >= left) & (proposal <= right), proposal, (left + right) * 0.5)
    cal = _nll(x * inv, targets, base_offset)
    # A flat objective has no evidence for rescaling.
    if lo <= 0 <= hi:
        reset = cal > raw if base is None else (cal > raw) | (centered == 0).all()
        inv = torch.where(reset, torch.ones_like(inv), inv)
        cal = torch.minimum(cal, raw)
    raw, cal, log_tau = torch.stack((raw, cal, -inv.log())).tolist()
    if not math.isfinite(cal + raw):
        raise ValueError("Nonfinite calibration loss")
    return dict(
        L_raw=raw,
        L_cal=cal,
        delta_cal=max(0.0, raw - cal),
        tau_star=math.exp(log_tau),
        log_tau_star=log_tau,
        tau_at_bound=min(abs(log_tau - lo), abs(log_tau - hi)) <= 1e-4,
        log_tau_bounds=list(log_tau_bounds),
    )


def cross_fit_logits(train, homolog, fold, *, step, log_tau_bounds=LOG_TAU_BOUNDS):
    """Only the complementary pair of splits enters each temperature fit."""
    rows = [{"fold": s, "L_T_test": float(_nll(*train[s]))} for s in range(3)]
    if not homolog:
        for row in rows:
            row.update(L_H_pool=None, L_H_pool_cal=None, L_H_test=None, L_H_test_cal=None,
                       delta_cal_H_pool=None, delta_cal_H_test=None, tau_H=None, tau_H_at_bound=None)
    for tier, caches in (("H", homolog), ("F", fold)):
        if tier == "H" and not caches:
            continue
        for s, row in enumerate(rows):
            pool = [c for i, c in enumerate(caches) if i != s]
            x, y, *offset = (torch.cat(a) for a in zip(*pool, strict=True))
            fit = solve_temperature_calibration(x, y, log_tau_bounds, *offset)
            test_x, test_y, *test_offset = caches[s]
            test = score_at_frozen_temperature(test_x, test_y, fit["tau_star"], *test_offset)
            row[f"tau_{tier}"] = fit["tau_star"]
            row[f"tau_{tier}_at_bound"] = fit["tau_at_bound"]
            for label, scores in (("pool", fit), ("test", test)):
                row[f"L_{tier}_{label}_cal"] = scores["L_cal"]
                row[f"L_{tier}_{label}"] = scores["L_raw"]
                row[f"delta_cal_{tier}_{label}"] = scores["delta_cal"]
    return dict(step=step, folds=rows)


@torch.no_grad()
def evaluate_milestone_three_tier(
    model, bundle, *, step, batch_tokens=65536, log_tau_bounds=LOG_TAU_BOUNDS, mask_passes=ALL_PASSES
):
    was_training = model.training
    model.eval()
    try:
        def cache(splits):
            return [cache_split_logits(model, split, model.config.objective, batch_tokens, mask_passes=mask_passes)
                    for split in splits]

        train = cache(bundle.train_eval_sets)
        point = cross_fit_logits(train, cache(bundle.holdout_H), cache(bundle.holdout_F),
                                 step=step, log_tau_bounds=log_tau_bounds)
        for name, splits in bundle.extra_holdout_F.items():
            track = (point if splits is bundle.holdout_F else
                     cross_fit_logits(train, [], cache(splits), step=step, log_tau_bounds=log_tau_bounds))
            for row, extra in zip(point["folds"], track["folds"], strict=True):
                row.setdefault("extra_holdout_F", {})[name] = {
                    key: value for key, value in extra.items() if "_F" in key and key != "extra_holdout_F"
                }
        return point
    finally:
        model.train(was_training)


def eligible_pool_steps(trajectory, s, *, f_collapse_margin=0.12, max_loss_margin=0.05,
                        selection_tier="H", vocab_size=VOCAB_SIZE):
    """Return admissible steps using only the two complementary pools."""
    ordered = sorted(trajectory, key=lambda point: point["step"])
    if selection_tier not in ("H", "F"):
        raise ValueError("Expected selection_tier H or F")
    max_loss = math.log2(vocab_size) + max_loss_margin
    candidates = []
    min_f_pool_cal = float("inf")
    for point in ordered:
        row = point["folds"][s]
        primary, f = row[f"L_{selection_tier}_pool_cal"], row["L_F_pool_cal"]
        if (row[f"tau_{selection_tier}_at_bound"] or row["tau_F_at_bound"] or primary is None
                or not (math.isfinite(primary) and math.isfinite(f))):
            continue
        min_f_pool_cal = min(min_f_pool_cal, f)
        if primary <= max_loss and f <= max_loss and f <= min_f_pool_cal + f_collapse_margin:
            candidates.append((point["step"], row))
    return candidates


def select_cross_fitted_trajectory_optimum(trajectory, *, f_collapse_margin=0.12, max_loss_margin=0.05,
                                          selection_tier="H", vocab_size=VOCAB_SIZE):
    """Select on calibrated pool losses, then report the blind test folds."""
    selected = []
    for s in range(3):
        candidates = eligible_pool_steps(
            trajectory, s, f_collapse_margin=f_collapse_margin, max_loss_margin=max_loss_margin,
            selection_tier=selection_tier, vocab_size=vocab_size
        )
        if not candidates:
            return dict(
                calibration_status="refused_miscalibrated",
                L_H_cal=None,
                L_F_cal=None,
                L_T=None,
                SE_3=None,
                selected_folds=[],
            )
        step, row = min(candidates, key=lambda pair: pair[1][f"L_{selection_tier}_pool_cal"])
        selected.append(dict(step=step, **row))
    result = dict(calibration_status="ok", selected_folds=selected)
    for key, source in (
        ("L_T", "L_T_test"),
        ("L_H", "L_H_test"),
        ("L_F", "L_F_test"),
        ("L_H_cal", "L_H_test_cal"),
        ("L_F_cal", "L_F_test_cal"),
        ("delta_cal_H", "delta_cal_H_test"),
        ("delta_cal_F", "delta_cal_F_test"),
    ):
        values = [r.get(source) for r in selected]
        if None in values:
            result[key] = result[f"{key}_se"] = None
            continue
        result[key] = float(np.mean(values))
        result[f"{key}_se"] = float(np.std(values, ddof=1) / math.sqrt(3))
    h, f = result["L_H_cal"], result["L_F_cal"]
    entropy = math.log2(vocab_size)
    # Compare paired views at the same primary pool-selected step in each fold.
    for name in selected[0].get("extra_holdout_F", {}):
        rows = [r["extra_holdout_F"][name] for r in selected]
        losses = [r["L_F_test_cal"] for r in rows]
        loss = float(np.mean(losses))
        result.setdefault("extra_holdout_F", {})[name] = dict(
            L_F_cal=loss, L_F_cal_se=float(np.std(losses, ddof=1) / math.sqrt(3)),
            delta_h_global=entropy - loss, delta_cal_F=float(np.mean([r["delta_cal_F_test"] for r in rows])),
            calibration_status="refused_miscalibrated" if any(r["tau_F_at_bound"] for r in rows) else "ok",
        )
    return dict(
        result,
        SE_3=result[f"L_{selection_tier}_cal_se"],
        delta_h_global=entropy - f,
        delta_h_cluster=None if h is None else f - h,
        delta_h_reuse=None if h is None else entropy - h,
        delta_h_instance=None if h is None else max(0.0, h - result["L_T"]),
    )


def rescore_singleton_receipt_on_F(receipt):
    """Return an in-memory F-selected view, keeping the legacy H-selected measurement for comparison.

    A legacy MLM trajectory only contains full evaluations for H winners. Screening
    covers all milestones but uses one mask pass, so its provenance must stay visible.
    """
    config = receipt.get("config", {})
    screening = receipt.get("screening_trajectory")
    trajectory = receipt.get("trajectory")
    h_paths = receipt.get("holdout_H_paths", config.get("holdout_H_paths"))
    h_pool_losses = (fold.get("L_H_pool_cal") for points in (screening, trajectory)
                     for point in points or () for fold in point["folds"])
    if (receipt.get("selection_tier") == "F" or config.get("selection_tier") == "F"
            or (h_paths == [] and all(loss is None for loss in h_pool_losses))):
        return dict(receipt, f_selection_source="native_F")
    view = dict(receipt, L_F_cal_h_selected=receipt.get("L_F_cal"),
                L_F_cal_se_h_selected=receipt.get("L_F_cal_se"))
    points = screening or trajectory
    if not points:
        return dict(view, f_selection_source="receipt_fallback")
    vocab = receipt.get("vocab_size", config.get("vocab_size", config.get("model", {}).get("vocab_size", VOCAB_SIZE)))
    metrics = select_cross_fitted_trajectory_optimum(points, selection_tier="F", vocab_size=vocab)
    view.update(metrics, f_selection_source="retroactive_screening_F" if screening else "trajectory_F")
    view["L_F_cal_se"] = view["SE_3_F"] = metrics["SE_3"]
    return view
