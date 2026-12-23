"""Saturation inference from calibrated losses, whole-curve capacity surfaces and log-scale extrapolation."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import norm, spearmanr

from .backbones import LADDER_RUNGS, backbone_parameter_count, ladder_config
from .data import H_0, VOCAB_SIZE
from .evaluator import rescore_singleton_receipt_on_F
from .study import FROZEN_STUDIES, MIN_CALIBRATION_TOKENS, SEED_INDICES, SINGLETON_CONTROL, read_sealed_json

EPSILONS = (0.005, 0.01, 0.015, 0.02)
ALPHA_BOUNDS = (0.02, 1.0)
BETA_BOUNDS = (0.02, 1.0)
MIN_GLOBAL_SCALE = 1e3
SINGLETON_MIN_HEADROOM_RATIO = 5.0
SINGLETON_REGRETS = (0.02, 0.01, 0.005)
MIN_SIGNAL = 0.03
DROP_FLOOR = 0.40  # bits/res
MAX_SLICE_BASELINE = 150_000.0
TOP_RUNGS = LADDER_RUNGS[LADDER_RUNGS.index("p107m"):]
# The rounded p36p6m label denotes 36,561,728 measured dense parameters.
MIN_PRUNING_P = backbone_parameter_count(ladder_config("dense_transformer", "p36p6m"))


def is_calibration_cell(item):
    """Every measured seed and rung must clear the token floor before a cell enters a fit."""
    return (
        item.get("role", "calibration") == "calibration"
        and item.get("D", MIN_CALIBRATION_TOKENS) >= MIN_CALIBRATION_TOKENS
        and all(d >= MIN_CALIBRATION_TOKENS for d in item.get("D_by_seed", {}).values())
        and all(r.get("D", MIN_CALIBRATION_TOKENS) >= MIN_CALIBRATION_TOKENS for r in item.get("rungs", ()))
    )


def ladder_loss_key(item):
    return "L_F_cal" if item.get("role") == SINGLETON_CONTROL else "L_H_cal"


def _validate_loss_key(loss_key):
    if loss_key not in ("L_H_cal", "L_F_cal"):
        raise ValueError("Expected loss_key='L_H_cal' or 'L_F_cal'")


def _rung_se(row, loss_key):
    if loss_key == "L_F_cal":
        for key in ("SE_3_F", "L_F_cal_se", "SE_3", "SE"):
            if row.get(key) is not None:
                return row[key]
    return row.get("SE_3", row.get("SE"))


def aggregate_multiseed_rungs(rung_records, *, loss_key="L_H_cal"):
    """Combine calibrated runs without treating folds from one seed as independent runs."""
    _validate_loss_key(loss_key)
    groups = {}
    for row in rung_records:
        if row.get("calibration_status", row.get("status", "ok")) != "ok" or row.get(loss_key) is None:
            continue
        ladder = (row.get("dataset"), row.get("arch"), row.get("objective"))
        rung = row.get("rung", row["P_total"])
        config = row.get("config", {})
        seed = row.get("seed", config.get("seed", row.get("seed_idx", config.get("seed_idx", 0))))
        by_seed = groups.setdefault(ladder, {}).setdefault(rung, {})
        if seed in by_seed or any(r["P_total"] != row["P_total"] for r in by_seed.values()):
            raise ValueError("Duplicate seed or inconsistent parameter count for rung")
        by_seed[seed] = row
    result = [r for ladder in groups.values() for r in _aggregate_ladder(ladder.values(), loss_key)]
    return sorted(result, key=lambda row: row["P_total"])


def _aggregate_ladder(rungs, loss_key="L_H_cal"):
    raw = [r for r in rungs if all("n_seeds" not in row for row in r.values())]
    seeds = sorted({seed for r in raw for seed in r})
    offsets = {}
    if len(seeds) > 1 and any(len(r) < len(seeds) for r in raw):
        shared = np.array([[r[s][loss_key] for s in seeds] for r in raw if len(r) == len(seeds)])
        if len(shared):
            offsets = dict(zip(seeds, (shared - shared.mean(axis=1, keepdims=True)).mean(axis=0)))

    for by_seed in rungs:
        rows = list(by_seed.values())
        first = rows[0]
        k = len(rows)
        if k == 1 and "n_seeds" in first:
            yield first
            continue
        merged = first.copy() if k == 1 else {key: first[key] for key in (
            "dataset", "arch", "objective", "rung", "P_total", "n_layers", "d_model"
        ) if key in first}
        merged.update(calibration_status="ok", seeds=sorted(by_seed), n_seeds=k)
        for key in ("D", "L_H_cal", "L_F_cal", "L_F_cal_se", "L_T", "L_H", "L_F", "delta_h_global",
                    "delta_h_cluster", "delta_h_reuse", "delta_h_instance"):
            if k > 1 and all(r.get(key) is not None for r in rows):
                merged[key] = float(np.mean([r[key] for r in rows]))
        if k == 1:
            if first.get("L_F_cal") is not None and first.get("L_F_cal_se") is not None:
                merged.setdefault("SE_3_F", first["L_F_cal_se"])
        else:
            if "cluster_counts" in first and all(r.get("cluster_counts") == first["cluster_counts"] for r in rows):
                merged["cluster_counts"] = first["cluster_counts"]
            for key, sem, se in (("L_H_cal", "SEM", "SE_3"), ("L_F_cal", "SEM_F", "SE_3_F")):
                if key not in merged:
                    continue
                within = np.array([_rung_se(r, key) for r in rows], float)
                if not np.isfinite(within).all() or np.any(within < 0):
                    if key != loss_key:
                        continue
                    raise ValueError("Invalid within-seed SE")
                between = np.var([r[key] for r in rows], ddof=1)
                merged[sem] = math.sqrt(between / k)
                merged[se] = math.sqrt((between + np.mean(within**2)) / k)
        if offsets and k < len(seeds):
            # Align only the fitted loss. The H singleton guard uses the original F measurements.
            shift = float(np.mean([offsets[s] for s in by_seed]))
            merged[loss_key] -= shift
            if loss_key == "L_F_cal":
                if merged.get("delta_h_global") is not None:
                    merged["delta_h_global"] += shift
                if merged.get("delta_h_cluster") is not None:
                    merged["delta_h_cluster"] -= shift
            else:
                for key in ("delta_h_cluster", "delta_h_reuse"):
                    if key in merged:
                        merged[key] += shift
                if merged.get("delta_h_instance") is not None and merged.get("L_T") is not None:
                    merged["delta_h_instance"] = max(0.0, merged["L_H_cal"] - merged["L_T"])
        yield merged


def _eligible(records, *, loss_key="L_H_cal"):
    rows = aggregate_multiseed_rungs(records, loss_key=loss_key)
    if any(r["P_total"] <= 0 for r in rows) or len({r["P_total"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct positive parameter counts")
    return rows


def _bound_mask(fit, bounds, exponent_index=None):
    lower, upper = map(np.asarray, bounds)
    mask = (fit.active_mask != 0) | (np.minimum(fit.x - lower, upper - fit.x) <= 1e-5)
    # The extensive limit is physical for both cluster and token scaling.
    if exponent_index is not None and upper[exponent_index] - fit.x[exponent_index] <= 1e-5:
        mask[exponent_index] = False
    return mask


def _pinned(fit, bounds, *, exponent_index=None, free_baseline=False):
    mask = _bound_mask(fit, bounds, exponent_index)
    if free_baseline:
        # A zero intercept is physical. Only the upper limit constrains the fit.
        lower, upper = bounds[:, -1]
        mask[-1] &= fit.x[-1] - lower >= upper - fit.x[-1]
    return bool(np.any(mask))


def _suppress_overcapacity_rebound(y, sigma, *, min_rebound=0.008):
    """Keep significant post-minimum rebounds from lifting the attainable loss."""
    y_env, sigma_env = y.copy(), sigma.copy()
    # A later improvement must not reinstate an earlier significant rebound.
    best = 0
    for j in range(1, len(y)):
        if y[j] < y[best]:
            best = j
        elif y[j] - y[best] > max(2.0 * math.hypot(sigma[best], sigma[j]), min_rebound):
            y_env[j] = y[best]
            sigma_env[j] = max(sigma[j], sigma[best])
    return y_env, sigma_env


def _pav(y, weights):
    blocks = []
    for value, w in zip(y, weights):
        blocks.append((value, w, 1))
        while len(blocks) >= 2 and blocks[-2][0] < blocks[-1][0]:
            b, wb, nb = blocks.pop()
            a, wa, na = blocks.pop()
            blocks.append(((a * wa + b * wb) / (wa + wb), wa + wb, na + nb))
    return np.concatenate([np.full(n, value) for value, _, n in blocks])


def _curve(x, params, excess=None):
    """Eq. (9) with optional post-parity drift or a first-rung excess, never both."""
    level, top, center, w = params[:4]
    loss = level + (top - level) * _phi(x, math.exp(center), w, x[0])
    if excess is not None:
        loss -= params[4] * excess
    elif len(params) == 5:
        loss[0] += params[4]
    return loss


def _linear_slope(params, x_min):
    """Magnitude of the log-linear slope before the undrifted transition."""
    level, top, center, w = params[:4]
    return (top - level) / (w * np.logaddexp(0, (center - x_min) / w))


def _scale_at_regret(params, x_min, eps):
    """Invert the normalized soft hinge, restricting the crossing to P >= P_min."""
    level, top, center, w = params[:4]
    if eps >= top - level:
        return math.exp(x_min)
    t = eps / (_linear_slope(params, x_min) * w)
    return math.exp(center - w * (t + math.log(-math.expm1(-t))))


def _slope_scale(params, x_min):
    """Crossing of -dL/d ln P = 0.015 on the undrifted ladder."""
    center, w = params[2:4]
    ratio = _linear_slope(params, x_min) / 0.015
    if ratio <= 1:
        return None
    crossing = center + w * math.log(ratio - 1)
    return math.exp(crossing) if crossing >= x_min else None


def _token_parity(rows, default=None):
    tokens = np.median([r["D"] for r in rows]) if all(r.get("D") for r in rows) else default
    return math.log(tokens) if tokens else None


def _tail_gate(x, y, weights, parity=None, entropy=H_0):
    iso = _pav(y, weights)
    gain = entropy - iso
    if gain[-1] < MIN_SIGNAL - 1e-12:
        return "refused_no_signal"
    if gain[-1] - gain[0] < 0.02 and y[0] - y.min() < MIN_SIGNAL:
        return "saturated_below_grid"
    span = np.flatnonzero(x[-1] - x >= math.log(2) - 1e-12)
    if not len(span):
        return "refused_unsaturated"
    i = span[-1]
    tail = (gain[-1] - gain[i]) / (x[-1] - x[i])
    peak = np.max((gain[2:] - gain[:-2]) / (x[2:] - x[:-2]))
    unresolved = (parity is not None and x[-3] > parity and x[i] >= parity
                  and gain[-1] - gain[i] <= 2 * math.sqrt(1 / weights[i] + 1 / weights[-1]))
    if tail > 0.015 and tail / max(peak, 1e-6) > 0.15:
        if unresolved and tail < 0.5 * peak:
            return "check_drift"
        return "refused_unsaturated"
    # Tiny corpora can pass token parity during the first two steps. A flat
    # last doubling can then hide substantial slow drift after the initial drop.
    if unresolved and len(x) > 3 and x[2] >= parity:
        early = (gain[2] - gain[0]) / (x[2] - x[0])
        late = (gain[-1] - gain[2]) / (x[-1] - x[2])
        if 0.015 < late < 0.5 * early:
            return "check_drift"


def _resolved_interior_drop(x, y, sigma):
    """Distinguish a sharp first step followed by further learning from a soft-hinge tail."""
    i = np.argmin(y)
    total, remaining = y[0] - y[i], y[1] - y[i]
    if total < MIN_SIGNAL or remaining <= 2.5 * math.hypot(sigma[1], sigma[i]):
        return False
    # A sub-grid soft hinge decays at least as fast as the exponential
    # extrapolated from its first two observations in log P.
    tail = total * (remaining / total) ** ((x[2:i] - x[0]) / (x[1] - x[0]))
    return np.any(y[2:i] - y[i] > tail + sigma[2:i])


def _fit_curve(x, y_env, sigma_env, initial=None, *, excess=None, first_step=False, fixed_width=None, entropy=H_0):
    """Fit Eq. (9) with ordered endpoints and a grid-resolved transition."""
    fit_width = fixed_width is None
    if not fit_width and not 0 < fixed_width < math.inf:
        raise ValueError("Expected a positive finite fixed width")
    if np.ptp(y_env) > entropy:
        return "refused_bound_pinned", None
    # Cap the contrast in relative shape errors at 10:1 so a precise plateau
    # cannot overwhelm the initial drop.
    remaining = np.maximum(y_env - y_env.min(), 0.1 * np.ptp(y_env))
    sigma = np.hypot(sigma_env, 0.05 * remaining)
    floor = _transition_floor(x)
    # The midpoint tangent spans 4w in log P. Penalize spans beyond one
    # decade, allowing for a coarser grid's own resolution.
    broad = max(math.log(10) / 4, math.sqrt(2) * floor)
    lower = [0, 0, x[0]]
    upper = [entropy, 1, x[-1] + 3]
    if fit_width:
        lower.append(0)
        upper.append(np.inf)
    if excess is not None or first_step:
        lower.append(0)
        upper.append(np.inf)
    bounds = lower, upper

    def unpack(theta):
        level, fraction, center = theta[:3]
        w = math.hypot(floor, theta[3]) if fit_width else fixed_width
        top = level + (entropy - level) * fraction
        return np.array([level, top, center, w, *theta[4 if fit_width else 3:]])

    def residual(theta):
        params = unpack(theta)
        errors = (_curve(x, params, excess) - y_env) / sigma
        if not fit_width:
            return errors
        penalties = [max(0, (floor / theta[3]) ** 2 - 1), max(0, params[3] / broad - 1)]
        return np.concatenate((errors, penalties))

    def jacobian(theta):
        params = unpack(theta)
        level, _, center, w = params[:4]
        phi = _phi(x, math.exp(center), w, x[0])
        u = (center - x) / w
        slope = _linear_slope(params, x[0]) * expit(u)
        jac = np.zeros((len(x) + (2 if fit_width else 0), len(theta)))
        data = jac[:len(x)]
        data[:, 0] = 1 - theta[1] * phi
        data[:, 1] = (entropy - level) * phi
        data[:, 2] = slope - slope[0] * phi
        if fit_width:
            width = theta[3]
            data[:, 3] = (u[0] * slope[0] * phi - u * slope) * width / w
            if width < floor:
                jac[-2, 3] = -2 * floor**2 / width**3
            if w > broad:
                jac[-1, 3] = width / (w * broad)
        if excess is not None:
            data[:, -1] = -excess
        elif first_step:
            data[0, -1] = 1
        data /= sigma[:, None]
        return jac

    def solve(start):
        level, top, center, w = start[:4]
        level = np.clip(level, 0, entropy)
        fraction = (top - level) / (entropy - level) if level < entropy else 0
        theta = [level, fraction, center]
        if fit_width:
            theta.append(math.sqrt(max(w**2 - floor**2, floor**2 / 4)))
        theta.extend(start[4:])
        return least_squares(residual, np.clip(theta, *bounds), jac=jacobian, bounds=bounds)

    if initial is not None:
        best = solve(initial)
    else:
        starts = []
        for center in np.quantile(x, [0.1, 0.3, 0.6, 0.85]):
            level = y_env.min() if excess is None else np.interp(center, x, y_env)
            start = [level, y_env[0], center, broad]
            if excess is not None or first_step:
                start.append(0.01)
            starts.append(start)
        fits = (solve(start) for start in starts)
        best = min((f for f in fits if f.success), key=lambda f: f.cost, default=None)
    if best is None or not best.success:
        return "refused_fit_failed", None
    params = unpack(best.x)
    level, top, center, _ = params[:4]
    if excess is not None and (params[4] >= _linear_slope(params, x[0]) or center >= x[-2]):
        return "refused_unsaturated", None
    if center <= x[0] + 1e-5 or (not first_step and top - level < 0.02):
        if first_step or y_env[0] - y_env.min() >= 0.10:
            return "refused_unidentified", None
        if excess is None and _resolved_interior_drop(x, y_env, sigma_env):
            # A free first-rung excess leaves the knee to the remaining rungs.
            return _fit_curve(x, y_env, sigma_env, first_step=True, fixed_width=fixed_width, entropy=entropy)
        return "saturated_below_grid", None
    if center >= upper[2] - 1e-5:
        return "refused_unsaturated", None
    # Width penalties supply no observational information.
    jac = best.jac[:len(x)]
    if np.linalg.matrix_rank(jac) < jac.shape[1]:
        return ("refused_unsaturated" if center > x[-1] else "refused_unidentified"), None
    return "ok", params


def _curve_metrics(actual, predicted):
    """Score predictions in the same coordinates as the observations."""
    if predicted is None or not len(actual):
        return dict(r2=None, rmse=None, mae=None)
    residual = np.subtract(actual, predicted)
    mse = float(np.mean(residual**2))
    return dict(r2=float(1 - mse / np.var(actual)) if np.ptp(actual) else None,
                rmse=math.sqrt(mse), mae=float(np.mean(np.abs(residual))))


def _observed_optimum(rows, *, loss_key="L_H_cal"):
    intervals = optimal_intervals(rows, loss_key=loss_key)
    low = high = None
    if intervals:
        best = min(rows, key=lambda r: r[loss_key])["P_total"]
        # Keep disconnected near-optimal regions separate across a rebound.
        low, high = next(interval for interval in intervals if interval[0] <= best <= interval[1])
    return dict(optimal_intervals=intervals, P_opt_low=low, P_opt_high=high)


def _empty_saturation_fit(rows, loss_key):
    """Keep observations and empty inference fields for any unresolved fit."""
    result = dict(
        n_rungs=len(rows),
        P_total=[r["P_total"] for r in rows],
        **{f"{loss_key}_hat": None},
        **_curve_metrics([], None),
        **_observed_optimum(rows, loss_key=loss_key),
        P_star_low=None,
        P_star_high=None,
        P_knee=None,
        turning_bracket=None,
        rung_seeds=[dict(P_total=r["P_total"], n_seeds=r["n_seeds"], seeds=r["seeds"]) for r in rows],
        P_sat=None,
        P_sat_lower_bound=None,
        P_sat_upper_bound=None,
        delta_h_reuse_max=None,
        delta_h_cluster_at_max=None,
        L_0=None,
        L_inf=None,
        x_0=None,
        tau_s=None,
        P_slope=None,
        isotonic_consistent=None,
        predictions=None,
        ci_lo=None,
        ci_hi=None,
        se_ln_p_sat=None,
        regret=None,
        rho_cluster=None,
    )
    if loss_key == "L_F_cal":
        result["delta_h_global_max"] = None
    result.update({"P_iso_0.01": None, "P_iso_0.02": None})
    result.update({f"P_sat_{eps}": None for eps in EPSILONS})
    return result


def estimate_saturation_scale(rung_records, *, min_rungs=8, bootstrap_draws=400, seed=0, fixed_width=None,
                              loss_key="L_H_cal", vocab_size=VOCAB_SIZE, min_headroom_ratio=None):
    if min_headroom_ratio is not None and not 0 < min_headroom_ratio < math.inf:
        raise ValueError("Expected a positive finite headroom ratio")
    entropy = math.log2(vocab_size)
    rows = _eligible(rung_records, loss_key=loss_key)
    global_loss = loss_key == "L_F_cal"
    prediction_key = f"{loss_key}_hat"
    result = _empty_saturation_fit(rows, loss_key)
    if len(rows) < max(4, min_rungs):
        return dict(result, status="refused_insufficient_rungs")
    top = rows[-1]["P_total"]
    x = np.log([r["P_total"] for r in rows])
    y_raw = np.array([r[loss_key] for r in rows])
    # Only a wholly single-seed ladder has comparable paired fold measurements.
    fold_key = "L_F_test_cal" if global_loss else "L_H_test_cal"
    if all(r["n_seeds"] == 1 and r["seeds"] == rows[0]["seeds"]
           and len(r.get("selected_folds") or ()) == 3
           and (not global_loss or all(f.get(fold_key) is not None for f in r["selected_folds"])) for r in rows):
        fmat = np.array([[f[fold_key] for f in r["selected_folds"]] for r in rows], dtype=float)
        centered = fmat - fmat.mean(axis=0, keepdims=True) + fmat.mean()
        se = centered.std(axis=1, ddof=1) / math.sqrt(3)
    else:
        se = np.array([_rung_se(r, loss_key) for r in rows], float)
    if not np.all(np.isfinite(y_raw + se)) or np.any(se < 0):
        raise ValueError("Invalid rung measurements")
    sigma = np.hypot(se, 0.001)
    # A fixed 0.008 threshold can hide most of a shallow ladder's interior gain.
    min_rebound = min(0.008, 0.1 * (y_raw[0] - y_raw.min()))
    y_env, sigma_env = _suppress_overcapacity_rebound(y_raw, sigma, min_rebound=min_rebound)
    weights_env = 1.0 / sigma_env**2
    iso = _pav(y_env, weights_env)
    parity = _token_parity(rows)
    if global_loss:
        result["delta_h_global_max"] = float(entropy - iso[-1])
    else:
        # Singleton clusters cannot reveal shared within-family rules (s(1) = 0).
        # Keep a measurable H knee only when F itself resolves a gain.
        singleton = all(r.get("cluster_counts") and cluster_histogram(r["cluster_counts"])[0].max() == 1 for r in rows)
        if singleton and not any(r.get("L_F_cal") is not None and entropy - r["L_F_cal"] >= 0.03 for r in rows):
            return dict(result, status="refused_no_signal")
    gate = _tail_gate(x, y_env, weights_env, parity, entropy)
    if gate in ("refused_no_signal", "refused_unsaturated"):
        return dict(result, status=gate, P_sat_lower_bound=top if gate == "refused_unsaturated" else None)
    for eps in (0.01, 0.02):
        result[f"P_iso_{eps}"] = math.exp(np.interp(-iso[-1] - eps, -iso, x))
    if not global_loss:
        result["delta_h_reuse_max"] = float(entropy - iso[-1])
        if rows[-1].get("L_F_cal") is not None:
            result["delta_h_cluster_at_max"] = float(rows[-1]["L_F_cal"] - iso[-1])
    if gate == "saturated_below_grid":
        result["P_iso_0.01"] = rows[0]["P_total"]
        return dict(result, status=gate, P_sat_upper_bound=rows[0]["P_total"])
    # A single replicated rung cannot establish typical variance across scales.
    sem_key = "SEM_F" if global_loss else "SEM"
    if sum(r.get(sem_key) is not None for r in rows) > 1:
        sigma_env = _seed_adjusted_sigma(rows, sigma_env, _seed_variance([rows], sem_key), sem_key)
    excess = np.maximum(x - parity, 0) if gate == "check_drift" else None
    status, params = _fit_curve(x, y_env, sigma_env, excess=excess, fixed_width=fixed_width, entropy=entropy)
    if status == "saturated_below_grid":
        return dict(result, status=status, P_sat_upper_bound=rows[0]["P_total"])
    if status == "refused_unsaturated" or (status == "ok" and params[2] > x[-1]):
        return dict(result, status="refused_unsaturated", P_sat_lower_bound=top)
    if status != "ok":
        return dict(result, status=status)
    level, top_loss, center, w = params[:4].tolist()
    fitted = _curve(x, params, excess)
    first_step = excess is None and len(params) == 5
    if first_step:
        result["first_rung_excess"] = float(params[4])
    elif excess is not None:
        result["overcapacity_drift"] = float(params[4])
    knee = math.exp(center)

    def check_headroom(estimate):
        if min_headroom_ratio is None:
            return estimate
        estimate["headroom_ratio"] = top / knee
        if top < min_headroom_ratio * knee:
            lo = estimate["ci_lo"]
            return dict(estimate, status="refused_insufficient_headroom", P_sat=None, P_knee=None, tau_s=w,
                        P_sat_lower_bound=min(lo, knee) if lo is not None and math.isfinite(lo) else knee,
                        P_sat_uncensored_estimate=knee)
        return estimate

    if bootstrap_draws:
        rng = np.random.default_rng(seed)
        logs = []
        above_ladder = 0
        for _ in range(bootstrap_draws):
            sample = fitted + (y_env - fitted) * rng.choice([-1.0, 1.0], len(x))
            sample, draw_sigma = _suppress_overcapacity_rebound(sample, sigma_env, min_rebound=min_rebound)
            if excess is None:
                draw_gate = _tail_gate(x, sample, 1.0 / draw_sigma**2, parity, entropy)
                if draw_gate and draw_gate != "check_drift":
                    above_ladder += int(draw_gate == "refused_unsaturated")
                    continue
            status, draw = _fit_curve(x, sample, draw_sigma, initial=params, excess=excess,
                                      first_step=first_step, fixed_width=fixed_width, entropy=entropy)
            above_ladder += int(status == "refused_unsaturated")
            if status == "ok":
                value = draw[2]
                # Retain fitted values beyond the ladder in the uncertainty
                # interval when the overall censoring gate permits inference.
                above_ladder += int(value > x[-1])
                logs.append(value)
        result["censored_fraction"] = above_ladder / bootstrap_draws
        if result["censored_fraction"] > 0.25:
            # The point fit was in range. Right-censored draws occupy the
            # upper tail only, so they need not force the lower bound to P_max.
            draws = [v for v in logs if v <= x[-1]] + [np.inf] * above_ladder
            lower = np.quantile(draws, 0.025, method="inverted_cdf")
            ci_lo = math.exp(lower) if lower < x[-1] else top
            return check_headroom(dict(result, status="refused_bootstrap_censored", ci_lo=ci_lo, P_sat_lower_bound=ci_lo))
        if len(logs) < max(20, int(0.4 * bootstrap_draws)):
            return check_headroom(dict(result, status="refused_insufficient_bootstrap"))
        result["ci_lo"], result["ci_hi"] = np.exp(np.quantile(logs, [0.025, 0.975])).tolist()
        q84, q16 = np.quantile(logs, [0.84134475, 0.15865525])
        result["se_ln_p_sat"] = float(max(1e-6, 0.5 * (q84 - q16)))
    result = check_headroom(result)
    if "status" in result:
        return result
    regret = y_raw - level
    for eps in EPSILONS:
        result[f"P_sat_{eps}"] = _scale_at_regret(params, x[0], eps)
    ratio = result["P_sat_0.01"] / result["P_iso_0.01"]
    return dict(
        result,
        status="ok",
        P_knee=knee,
        P_sat=knee,
        turning_bracket=[0.45 * knee, 2.2 * knee],
        L_0=top_loss,
        L_inf=level,
        x_0=center,
        tau_s=w,
        P_slope=_slope_scale(params, x[0]),
        isotonic_consistent=bool(ratio > 0 and abs(math.log(ratio)) <= np.diff(x).max()),
        predictions=fitted.tolist(),
        **{prediction_key: fitted.tolist()},
        **_curve_metrics(y_raw, fitted),
        P_star_low=result["P_sat_0.02"],
        P_star_high=result["P_sat_0.005"],
        regret=regret.tolist(),
        rho_cluster=(regret / max(1e-4, rows[-1]["L_F_cal"] - level)).tolist()
        if not global_loss and rows[-1].get("L_F_cal") is not None else None,
    )


def cluster_histogram(counts):
    """Read either a per-cluster count list or a compact depth-frequency map."""
    if isinstance(counts, dict):
        n = np.asarray([int(depth) for depth in counts])
        freq = np.asarray(list(counts.values()))
    else:
        n, freq = np.unique(counts, return_counts=True)
    if (not len(n) or not np.isfinite(n).all() or np.any(n < 1) or not np.all(n == np.floor(n))
            or not np.isfinite(freq).all() or np.any(freq < 1) or not np.all(freq == np.floor(freq))):
        raise ValueError("Cluster multiplicities and frequencies must be positive integers")
    return n.astype(float), freq


HILL_EXPONENT_MIN = 1.0
HILL_EXPONENT_MAX = 16.0
EFFECTIVE_DEPTH_MODEL = "leave_one_out_hill"
SINGLETON_TAIL_MIN_M = 131_072


def effective_depth(n, m_plus, alpha, *, freq=None, n_50=None, k=None):
    """Pool repeats from other multi-sample clusters, keeping singletons at depth one.

    Each histogram row uses its own count m_plus of multi-sample clusters.
    Without Hill parameters use exact pooling for the analytical synthetic model.
    """
    n = np.asarray(n, float)
    m = np.asarray(m_plus, float)
    if (n_50 is None) != (k is None):
        raise ValueError("Supply both n_50 and k for empirical depth")
    if freq is not None:
        freq = np.asarray(freq, float)
        if freq.ndim == 2:
            m = m.reshape(-1, 1)
    repeats = np.maximum(n - 1, 0)
    if n_50 is None:
        multiplier = np.maximum(m, 0) ** (1 - alpha)
        return 1 + np.where(m > 0, multiplier, 0.0) * repeats

    multiplier = np.maximum(m, 1) ** (1 - alpha)
    log_ratio = np.log(np.maximum(repeats, 1e-300)) - math.log(n_50 - 1)
    donor = repeats * np.exp(-np.logaddexp(0, k * log_ratio) / k)
    if freq is not None:
        total = np.sum(freq * donor, axis=-1, keepdims=True)
        others = np.maximum(total - donor, 0)
        donor = np.divide(others, m - 1, where=m > 1, out=np.zeros_like(others))
    return np.where((n > 1) & (m > 0), n + (multiplier - 1) * donor, 1.0)


def _hill_share(n, n_50, k):
    """Depth saturation ``s(n) = (n-1)^k / ((n-1)^k + (n_50-1)^k)`` in a form that cannot overflow. Zero at ``n <= 1``."""
    n = np.asarray(n, float)
    share = expit(k * (np.log(np.maximum(n - 1, 1e-300)) - math.log(n_50 - 1)))
    return np.where(n <= 1, 0.0, share)


def _valid_hill_params(hill_params):
    """Return validated ``{alpha, n_50, k}`` floats or ``None`` when incomplete or invalid."""
    if not isinstance(hill_params, dict):
        return None
    try:
        alpha = float(hill_params["alpha"])
        n_50 = float(hill_params["n_50"])
        k = float(hill_params["k"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(alpha) and alpha > 0
            and math.isfinite(n_50) and n_50 > 1.0
            and math.isfinite(k) and k > 0):
        return None
    return dict(alpha=alpha, n_50=n_50, k=k)


def effective_clusters(item, alpha, n_50, k):
    """Compute a cell's effective cluster count ``M_eff = sum_m s(n_eff,m)``."""
    if item.get("cluster_counts_by_seed") or item.get("cluster_counts"):
        depths, freq = _seed_histogram(item)
        pooled = effective_depth(depths, freq[depths > 1].sum(), alpha, freq=freq, n_50=n_50, k=k)
        return float(freq @ _hill_share(pooled, n_50, k))
    m = float(item["M"])
    n = float(item["n"])
    if n <= 1:
        return 0.0
    return float(m * _hill_share(effective_depth(n, m, alpha, n_50=n_50, k=k), n_50, k))


def build_empirical_global_curve(singleton_track):
    """Anchor the global contribution at resolved singleton knees and the last sub-grid limit."""
    cells = singleton_track["cells"] if isinstance(singleton_track, dict) else singleton_track
    resolved, subgrid = {}, {}
    for cell in cells:
        m = cell.get("M")
        if m is None or not 0 < m < math.inf:
            continue
        if cell.get("status") == "ok":
            p = cell.get("P_star_global")
            if p is not None and 0 < p < math.inf:
                resolved.setdefault(float(m), float(p))
        elif cell.get("status") == "saturated_below_grid":
            limit = cell.get("P_sat_upper_bound")
            if limit is not None and 0 < limit < math.inf:
                subgrid[float(m)] = float(limit)
    if len(resolved) < 2:
        return None
    widths = sorted(resolved)
    scales = [resolved[m] for m in widths]
    slope = float(np.clip(np.polyfit(np.log(widths), np.log(scales), 1)[0], 0, 1.5))
    # Pool only reversals in the observed knees, with equal weight per width in log space.
    if np.any(np.diff(scales) < 0):
        scales = np.exp(-_pav(-np.log(scales), np.ones(len(scales)))).tolist()
    last = max((m for m in subgrid if m < widths[0]), default=None)
    if last is not None:
        anchor = min(scales[0] * (last / widths[0]) ** slope, subgrid[last])
        widths.insert(0, last)
        scales.insert(0, max(MIN_GLOBAL_SCALE, anchor))
    return dict(knots_M=widths, knots_P=scales, subgrid_M_max=last, subgrid_upper_bound=subgrid.get(last),
                slope_low=slope, slope_high=slope, floor=MIN_GLOBAL_SCALE)


def evaluate_empirical_global_curve(curve, M_total):
    """Interpolate in log-log space, extrapolating with the resolved trend on either side."""
    widths = np.asarray(M_total, dtype=float)
    if not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError("Expected positive finite cluster counts")
    x = np.log(widths.reshape(-1))
    knots, levels = np.log(curve["knots_M"]), np.log(curve["knots_P"])
    y = np.interp(x, knots, levels)
    y += curve["slope_low"] * np.minimum(x - knots[0], 0)
    y += curve["slope_high"] * np.maximum(x - knots[-1], 0)
    p = np.exp(y)
    low = x < knots[0]
    p[low] = np.maximum(p[low], curve["floor"])
    if curve.get("subgrid_upper_bound") is not None:
        low = x <= knots[0]
        p[low] = np.minimum(p[low], curve["subgrid_upper_bound"])
    return float(p[0]) if widths.ndim == 0 else p


def _prediction(params, form, inputs, empirical_global_curve=None):
    if form == "passive":
        return params["P_global"] + params["B"] * inputs ** params["beta"]
    n, freq = inputs
    if form == "hill":
        n_eff = effective_depth(n, freq[n > 1].sum(), params["alpha"], freq=freq,
                                n_50=params["n_half"], k=params["gamma"])
        s = _hill_share(n_eff, params["n_half"], params["gamma"])
    else:
        s = np.log(n) / (np.log(n) + params["log_half_depth"])
    base = (params["P_global"] if empirical_global_curve is None
            else evaluate_empirical_global_curve(empirical_global_curve, freq.sum()))
    return float(base + params["A_coeff"] * (freq @ s) ** params["alpha"])


def _fit_scale_parameters(residual, starts, bounds):
    # Resolve shallow optima tightly enough to distinguish an active bound
    # from an interior solution before reporting parameter uncertainty.
    fits = (least_squares(residual, start, bounds=bounds, ftol=1e-11, xtol=1e-11, max_nfev=1500)
            for start in starts)
    return min((f for f in fits if f.success), key=lambda f: f.cost, default=None)


def _fit_law(items, form, empirical_global_curve=None):
    if len({r.get("arch") for r in items}) > 1 or len({r.get("objective") for r in items}) > 1:
        raise ValueError("Fit one architecture and objective at a time")
    names = {
        "hill": ("P_global", "A_coeff", "alpha", "gamma", "n_half"),
        "logarithmic": ("P_global", "A_coeff", "alpha", "log_half_depth"),
        "passive": ("P_global", "B", "beta"),
    }[form]
    metadata = dict(saturation_form=form)
    if form != "passive" and empirical_global_curve is not None:
        names = names[1:]
        metadata.update(empirical_global_curve=empirical_global_curve, global_baseline_mode="empirical_curve")
    empty = dict(metadata, parameters=None, predictions=None, **dict.fromkeys(names))
    rows = [r for r in items if r.get("status", "ok") == "ok" and r.get("P_sat") is not None]
    if len(rows) < len(names):
        return dict(empty, status="refused_insufficient_data")
    inputs = [r["D"] if form == "passive" else cluster_histogram(r["cluster_counts"]) for r in rows]
    y = np.log([r["P_sat"] for r in rows])
    sigma = np.hypot([r["se_ln_p_sat"] for r in rows], 0.05)
    if not np.isfinite(y + sigma).all():
        raise ValueError("Invalid saturation measurements")
    limits = {
        "P_global": (1e-3, 1e12),
        "A_coeff": (1e-8, 1e12),
        "B": (1e-12, 1e12),
        "alpha": ALPHA_BOUNDS,
        "beta": BETA_BOUNDS,
        "gamma": (HILL_EXPONENT_MIN, HILL_EXPONENT_MAX),
        "n_half": (1.001, 1e6),
        "log_half_depth": (0.001, 1e4),
    }
    bounds = np.log([limits[k] for k in names]).T

    def unpack(theta):
        return dict(zip(names, np.exp(theta).tolist()))

    def predict(params):
        return [_prediction(params, form, data, empirical_global_curve) for data in inputs]

    def residual(theta):
        return (np.log(predict(unpack(theta))) - y) / sigma

    starts = []
    for depth in (2.0, 16.0, 128.0):
        for slope in (0.5, 1.0):
            start = dict(
                P_global=math.exp(y.min()) * 0.7,
                A_coeff=math.exp(y.mean()) / 50**slope,
                B=math.exp(y.mean()) / 1e6**slope,
                beta=slope,
                alpha=slope,
                gamma=1.0,
                n_half=depth,
                log_half_depth=depth / 8,
            )
            starts.append(np.clip(np.log([start[k] for k in names]), *bounds))
    fit = _fit_scale_parameters(residual, starts, bounds)
    if fit is None:
        return dict(empty, status="refused_fit_failed")
    pinned = _pinned(fit, bounds, exponent_index=names.index("beta" if form == "passive" else "alpha"))
    if (pinned and form == "passive") or np.linalg.matrix_rank(fit.jac) < len(names):
        return dict(empty, status="refused_bound_pinned" if pinned else "refused_unidentified")
    params = unpack(fit.x)
    predictions = predict(params)
    uncertainty = _law_uncertainty(fit, bounds, names)
    return dict(
        uncertainty=uncertainty,
        **(_alpha_stats(params["alpha"], uncertainty) if "alpha" in params else {}),
        r2_log=_r2(y, np.log(predictions), sigma),
        rmse_log=float(np.sqrt(np.mean((y - np.log(predictions))**2))),
        status="refused_bound_pinned" if pinned else "ok",
        **metadata,
        parameters=params,
        **params,
        predictions=predictions,
        weighted_log_error=2 * float(fit.cost),
    )


def fit_clustered_scaling_law(calibration_items, saturation_form="hill", *, empirical_global_curve=None):
    if saturation_form not in ("hill", "logarithmic"):
        raise ValueError("Unknown saturation form")
    return _fit_law([r for r in calibration_items if is_calibration_cell(r)], saturation_form, empirical_global_curve)


def fit_passive_scaling_law(calibration_items):
    return _fit_law(calibration_items, "passive")


def predict_blind_p_sat(fit_result, cluster_counts, *, empirical_global_curve=None):
    if fit_result["status"] != "ok":
        return None
    form = fit_result["saturation_form"]
    inputs = cluster_counts if form == "passive" else cluster_histogram(cluster_counts)
    if empirical_global_curve is None:
        empirical_global_curve = fit_result.get("empirical_global_curve")
    return _prediction(fit_result["parameters"], form, inputs, empirical_global_curve)


def evaluate_regret_bracket(rung_records, p_hat, *, L_inf=None):
    rows = _eligible(rung_records)
    if L_inf is None:
        L_inf = estimate_saturation_scale(rows, bootstrap_draws=0)["L_inf"]
    x = np.log([r["P_total"] for r in rows])
    y = [r["L_H_cal"] for r in rows]
    bracket = []
    for c in (0.25, 0.5, 1.0, 2.0):
        p = c * p_hat
        loss = float(np.interp(math.log(p), x, y)) if len(x) and x[0] <= math.log(p) <= x[-1] else None
        bracket.append(
            dict(
                c=c,
                P_total=p,
                L_H_cal=loss,
                regret=loss - L_inf if loss is not None and L_inf is not None else None,
            )
        )
    return bracket


def estimate_routed_capacity_ratio(dense_rungs, sweep_rungs, p_star):
    """Iso-loss ``c_2 / c_1 = (P_1* - P_1) / P_2*`` of a fixed-active expert sweep.

    The sweep holds the active count ``P_1 = P_active`` below the dense matched scale ``P_1*`` and
    varies the routed count ``P_2 = P_total - P_active``. ``P_2*`` is the routed count at which
    the sweep reaches the dense loss at ``P_1*``. Both curves are read off their running minima,
    interpolated linearly in ``ln P_total``. A sweep that never reaches the dense loss bounds the
    ratio from above.
    """
    dense = sorted(dense_rungs, key=lambda r: r["P_total"])
    sweep = sorted(sweep_rungs, key=lambda r: r["P_total"])
    if not p_star or not 0 < p_star < math.inf:
        # An unsaturated or refused dense ladder has no matched scale to exchange against.
        return dict(status="refused_no_dense_matched_scale")
    if len(dense) < 2 or len(sweep) < 2:
        return dict(status="refused_insufficient_data")
    active = np.array([r["P_active"] for r in sweep], float)
    total = np.array([r["P_total"] for r in sweep], float)
    # Routers grow with the expert count, so the active count is fixed only up to their size.
    p_1 = float(np.median(active))
    report = dict(P_1=p_1, P_1_range=[float(active.min()), float(active.max())], P_1_star=float(p_star),
                  P_2=np.maximum(total - active, 0).tolist())
    dense_p = np.array([r["P_total"] for r in dense], float)
    if not dense_p[0] <= p_star <= dense_p[-1]:
        return dict(report, status="refused_matched_scale_outside_ladder")
    if p_1 >= p_star:
        return dict(report, status="refused_base_not_undercapacity")
    dense_loss = np.minimum.accumulate([r["L_H_cal"] for r in dense])
    target = float(np.interp(math.log(p_star), np.log(dense_p), dense_loss))
    loss = np.minimum.accumulate([r["L_H_cal"] for r in sweep])
    report.update(L_iso=target, L_H_cal=loss.tolist(), headroom=float(p_star - p_1))
    if loss[0] <= target:
        return dict(report, status="refused_base_already_matched")
    censored = loss[-1] > target
    crossing = total[-1]
    if not censored:
        hit = int(np.argmax(loss <= target))
        weight = (loss[hit - 1] - target) / (loss[hit - 1] - loss[hit])
        crossing = total[hit - 1] * (total[hit] / total[hit - 1]) ** weight
    routed = float(crossing - p_1)
    if routed <= 0:
        return dict(report, status="refused_no_routed_capacity")
    ratio = float((p_star - p_1) / routed)
    if censored:
        return dict(report, status="censored", c2_over_c1_upper_bound=ratio)
    return dict(report, status="ok", P_2_star=routed, c2_over_c1=ratio)


def _r2(y, fitted, sigma):
    total = np.sum(((y - np.average(y, weights=sigma**-2)) / sigma) ** 2)
    return float(1 - np.sum(((y - fitted) / sigma) ** 2) / total) if total > 0 else None


def _parameter_se(jac, residuals, index):
    # Absolute input SEs set a lower bound. Inflate for excess residual variance.
    dof = len(residuals) - jac.shape[1]
    scale = max(1, float(residuals @ residuals) / dof) if dof else 1
    return math.sqrt(scale) * float(np.linalg.norm(np.linalg.pinv(jac)[index]))


def _law_uncertainty(fit, bounds, names, base_scale=None):
    """Wald intervals in fit coordinates, restricted to the model's support."""
    result = {}
    for i, name in enumerate(names):
        se = _parameter_se(fit.jac, fit.fun, i)
        limits = np.clip(fit.x[i] + np.array([-1.96, 1.96]) * se, *bounds[:, i])
        if name in ("P_0", "P_base"):
            interval = limits * base_scale
            se *= base_scale
        else:
            interval = np.exp(limits)
            if name == "n_half" and base_scale is not None:
                interval += 1  # The slice fits log(n_half - 1).
            se *= math.exp(fit.x[i])
        result[name] = dict(se=float(se), ci95=interval.tolist())
    return result


def _alpha_stats(alpha, uncertainty):
    return dict(alpha_hat=alpha, alpha_at_upper_bound=ALPHA_BOUNDS[1] - alpha <= 1e-5,
                alpha_se=uncertainty["alpha"]["se"], alpha_ci95=uncertainty["alpha"]["ci95"])


def _measurements(rows, key="P_sat"):
    p = np.asarray([r[key] for r in rows], dtype=float)
    se = np.asarray([r["se_ln_p_sat"] for r in rows], dtype=float)
    if not np.isfinite(p + se).all() or np.any(p <= 0) or np.any(se < 0):
        raise ValueError("Invalid saturation scale or log SE")
    return p, np.maximum(se, 1e-6)


def _fit_slice(rows, axis, p_global_fixed=None, *, alpha=1.0, hill_params=None, max_baseline=MAX_SLICE_BASELINE,
               empirical_global_curve=None):
    if not 0 < max_baseline < math.inf:
        raise ValueError("Expected a positive finite max_baseline")
    inter = axis == "M"
    rows = [r for r in rows if is_calibration_cell(r) and r.get("status", "ok") == "ok" and r.get("P_sat") is not None]
    fixed = "n" if inter else "M"
    if len({r.get(fixed) for r in rows}) > 1:
        raise ValueError(f"Expected fixed {fixed}")
    raw_x = np.array([r[axis] for r in rows], dtype=float)
    if np.any(raw_x < 1) or not np.isfinite(raw_x).all():
        raise ValueError("Invalid slice coordinates")
    hill = _valid_hill_params(hill_params)
    if inter:
        if hill is not None:
            m_eff = np.array([effective_clusters(r, **hill) for r in rows], dtype=float)
            keep = m_eff >= 1.0
            rows = [r for r, flag in zip(rows, keep) if flag]
            raw_m = raw_x[keep]
            x = m_eff[keep]
            coordinates = dict(
                M=raw_m.tolist(),
                M_eff=x.tolist(),
                n_points=len(x),
                x_axis="M_eff",
                hill_params=hill,
            )
        else:
            x = raw_x
            coordinates = dict(M=x.tolist(), n_points=len(x), x_axis="M")
    else:
        coordinates = {axis: raw_x.tolist()}
        x = effective_depth(raw_x, [r.get("M", 1) for r in rows], **(hill or dict(alpha=alpha)))
        coordinates.update(alpha=hill["alpha"] if hill else alpha, n_eff=x.tolist(), hill_params=hill)
    if len(np.unique(x)) < 4:
        return dict(status="refused_insufficient_data", predictions=None, **coordinates)
    p, sigma = _measurements(rows)
    y = np.log(p)

    if inter and empirical_global_curve is not None and p_global_fixed is None:
        baseline = evaluate_empirical_global_curve(empirical_global_curve, coordinates["M"])
        p_global_fixed = np.minimum(baseline, p / 2)
        coordinates["global_baseline_mode"] = "empirical_curve"
    elif inter and hill is not None and p_global_fixed is None and hill_params.get("K_global_over_c") is not None:
        # Keep at least half of the smallest measured knee available for cluster
        # demand. This bounds the log-slope amplification P/(P - P_0) by two.
        baseline = hill_params["K_global_over_c"]
        if not 0 <= baseline < math.inf:
            raise ValueError("Invalid cohort global scale")
        p_global_fixed = min(baseline, float(p.min()) / 2)

    # Scale the nonnegative intercept linearly so the pure power law is attainable.
    def unpack(theta):
        base = p_global_fixed if p_global_fixed is not None else float(theta[-1] * p.min())
        coeff, exponent = map(math.exp, theta[:2])
        if inter:
            return base + coeff * x**exponent, dict(P_0=base, B=coeff)
        half = 1 + math.exp(theta[2])
        return base + coeff * _hill_share(x, half, exponent), dict(
            P_base=base, C=coeff, gamma=exponent, n_half=half
        )

    def residual(theta):
        return (np.log(unpack(theta)[0]) - y) / sigma

    if inter:
        bounds = [(-50, 50), np.log(ALPHA_BOUNDS)]
        starts = [[y.mean() - a * np.log(x).mean(), math.log(a)] for a in (0.5, 1.0)]
    else:
        bounds = [(-50, 50), (math.log(HILL_EXPONENT_MIN), math.log(HILL_EXPONENT_MAX)), (-7, math.log(1e6))]
        starts = [[y.max(), 0, math.log(h)] for h in (1, 16, 128)]
    if p_global_fixed is None:
        # A larger intercept would overshoot every scale even at zero cluster gain.
        upper_theta = min(p.max(), max_baseline) / p.min()
        lower_theta = 0.0 if inter else min(1e-10, 0.1 * upper_theta)
        bounds.append((lower_theta, upper_theta))
        for start in starts:
            start.append(0.8 * min(1, upper_theta))
    limits = np.asarray(bounds).T
    fit = _fit_scale_parameters(residual, starts, limits)
    if fit is None:
        return dict(status="refused_fit_failed", **coordinates)
    pinned = _pinned(fit, limits, exponent_index=1 if inter else None, free_baseline=p_global_fixed is None)
    if np.linalg.matrix_rank(fit.jac) < len(fit.x):
        return dict(status="refused_unidentified", **coordinates)
    predicted, params = unpack(fit.x)
    names = ("B", "alpha", "P_0") if inter else ("C", "gamma", "n_half", "P_base")
    uncertainty = _law_uncertainty(fit, limits, names[:len(fit.x)], p.min())
    if inter:
        params.update(_alpha_stats(math.exp(fit.x[1]), uncertainty))
        shifted = p - params["P_0"]
        if isinstance(params["P_0"], np.ndarray):
            params["P_0"] = params["P_0"].tolist()
        params["ols_slope_shifted"] = (
            float(np.polyfit(np.log(x), np.log(shifted), 1)[0]) if np.all(shifted > 0) else None
        )
        params["ols_slope_raw"] = float(np.polyfit(np.log(x), y, 1)[0])
    return dict(
        status="refused_bound_pinned" if pinned else "ok",
        pinned=pinned,
        uncertainty=uncertainty,
        **params,
        r2_log=_r2(y, np.log(predicted), sigma),
        rmse_log=float(np.sqrt(np.mean((y - np.log(predicted))**2))),
        predictions=predicted.tolist(),
        **coordinates,
    )


def fit_inter_cluster_slice_power_law(rows, *, p_global_fixed=None, hill_params=None, max_baseline=MAX_SLICE_BASELINE,
                                      empirical_global_curve=None):
    """Fit a fixed-depth offset power law in effective clusters ``M_eff`` (or raw ``M``) and report OLS slopes."""
    if p_global_fixed is not None and not 0 <= p_global_fixed < math.inf:
        raise ValueError("Invalid fixed global scale")
    return _fit_slice(rows, "M", p_global_fixed, hill_params=hill_params, max_baseline=max_baseline,
                      empirical_global_curve=empirical_global_curve)


def fit_intra_cluster_slice_hill(rows, alpha=1.0, *, hill_params=None, max_baseline=MAX_SLICE_BASELINE):
    """Fit the Hill curve in effective depth at a fixed cohort exponent."""
    return _fit_slice(rows, "n", alpha=alpha, hill_params=hill_params, max_baseline=max_baseline)


SINGLETON_CELL_FIELDS = (
    "dataset", "M", "n", "role", "full_spine", "D", "n_rungs", "P_max", "status", "P_star_global",
    "ci_lo", "ci_hi", "se_ln_p_sat", "P_sat_lower_bound", "P_sat_upper_bound", "L_F_cal_0", "L_F_cal_inf",
    "L_F_cal_min", "L_F_cal_at_P_max", "delta_tail_L_F_cal", "delta_h_global_max", "turning_bracket",
    "P_sat_uncensored_estimate", "headroom_ratio", "P_eps", "free_width_P_star_global", "free_width_w",
    "free_width_status", "n_native_F_receipts", "n_retroactive_F_receipts", "n_fallback_receipts",
    "L_F_cal_min_h_selected", "P_star_global_h_selected", "delta_L_F_cal_f_minus_h",
)


def singleton_acquisition(m, p_0, p_inf, m_sat, gamma):
    """Global knee as the singleton pool grows from the lower shelf to its asymptote."""
    return p_0 + (p_inf - p_0) * expit(gamma * (np.log(m) - math.log(m_sat)))


def _singleton_plateau(rows, scope):
    """Compare laws by a penalized log-scale information criterion with one-sided censoring penalties."""
    exact = [r for r in rows if r.get("status", "ok") == "ok" and r.get("P_star_global") is not None]
    right = [r for r in rows if r.get("P_sat_lower_bound") is not None]
    left = [r for r in rows if r.get("P_sat_upper_bound") is not None]
    n = len(exact)
    rows = exact + right + left
    sigma_censor = 0.15
    models = {name: dict(status="refused_insufficient_data") for name in ("constant", "power_law", "saturating_hill")}
    result = dict(scope=scope, n_cells=len(rows), n_resolved=n, n_censored_right=len(right), n_censored_left=len(left),
                  criterion_note=("The aic field reports a penalized log-scale information criterion (chi2 + 2k). "
                                  "Censored scales contribute squared one-sided residuals "
                                  f"(log-scale error {sigma_censor}) in place of a censored likelihood."),
                  censored_consistent=None, status="refused_insufficient_data", model=None, models=models)
    if n < 2:
        return result
    if any(r.get("se_ln_p_sat") is None for r in exact):
        return dict(result, status="refused_missing_uncertainty")
    p, sigma = _measurements(exact, "P_star_global")
    m = np.asarray([r["M"] for r in rows])
    x, y = np.log(m), np.log(p)
    lower = np.log([r["P_sat_lower_bound"] for r in right])
    upper = np.log([r["P_sat_upper_bound"] for r in left])

    def errors(pred):
        return np.concatenate(((pred[:n] - y) / sigma,
                               np.maximum(0, lower - pred[n:n + len(right)]) / sigma_censor,
                               np.maximum(0, pred[n + len(right):] - upper) / sigma_censor))

    def record(name, fit, pred, **params):
        chi2 = float(fit.fun @ fit.fun)
        dof = len(rows) - len(fit.x)
        models[name] = dict(status="ok", **params, chi2=chi2, dof=dof, chi2_dof=chi2 / dof if dof else None,
                            aic=chi2 + 2 * len(fit.x), censored_consistent=bool(np.all(fit.fun[n:] <= 1e-8)),
                            r2_log=_r2(y, pred[:n], sigma) if np.ptp(y) else None,
                            predictions=np.exp(pred).tolist())

    def plateau(fit):
        center = float(fit.x[0])
        se = _parameter_se(fit.jac, fit.fun, 0)
        return dict(P_star_global_inf=math.exp(center), se_ln_p_star_global_inf=se,
                    ci_lo=math.exp(center - 1.96 * se), ci_hi=math.exp(center + 1.96 * se))

    center = np.average(y, weights=sigma**-2)
    flat = least_squares(lambda t: errors(np.full(len(m), t[0])), [center])
    record("constant", flat, np.full(len(m), flat.x[0]), **plateau(flat))
    if len(np.unique(m[:n])) < 2:
        return dict(result, status="refused_unidentified")
    power = least_squares(lambda t: errors(t[0] + t[1] * x), [center, 0.0])
    a, alpha = power.x.tolist()
    alpha_se = _parameter_se(power.jac, power.fun, 1)
    result.update(a=a, alpha_global=alpha, alpha_global_se=alpha_se,
                  alpha_global_ci_lo=alpha - 1.96 * alpha_se, alpha_global_ci_hi=alpha + 1.96 * alpha_se)
    record("power_law", power, a + alpha * x, a=a, alpha_global=alpha)

    def unpack(theta):
        p_inf, fraction, m_sat, gamma = np.exp(theta).tolist()
        return p_inf * fraction, p_inf, m_sat, gamma

    def hill(theta):
        return np.log(singleton_acquisition(m, *unpack(theta)))

    if len(np.unique(m)) >= 4:
        extrema = np.concatenate((y, lower, upper))
        bounds = np.array([[extrema.min(), -50, x.min(), -7], [extrema.max() + 5, 0, x.max(), 7]])
        starts = [[extrema.max(), max(-50, extrema.min() - extrema.max()), mid, math.log(steepness)]
                  for mid in np.quantile(x, [0.35, 0.7]) for steepness in (1, 4)]
        fit = _fit_scale_parameters(lambda theta: errors(hill(theta)), starts, bounds)
        if (fit is None or _pinned(fit, bounds) or np.linalg.matrix_rank(fit.jac) < 4
                or 1.96 * _parameter_se(fit.jac, fit.fun, 0) >= np.ptp(extrema)):
            models["saturating_hill"] = dict(status="refused_unidentified")
        else:
            p_0, _, m_sat, gamma = unpack(fit.x)
            record("saturating_hill", fit, hill(fit.x), P_0=p_0, M_sat=m_sat, gamma=gamma, **plateau(fit))
    best = min(models, key=lambda name: models[name].get("aic", math.inf))
    return dict(result, model=best, **models[best])


def _singleton_width(ladders):
    """Jointly profile ordered F endpoints over one width and one log matched scale per ladder."""
    if not ladders:
        return None
    variance = _seed_variance(ladders, "SEM_F")
    index, x, y, sigma, anchor, _ = _stack_ladders([(None, r) for r in ladders], variance, loss_key="L_F_cal")
    floor = _transition_floor(x)

    def residual(theta):
        w = math.exp(theta[0])
        phi = _phi(x, np.exp(theta[1:])[index], w, anchor)
        top, level = _profile_endpoints(phi, y, sigma, index)
        errors = (level[index] + (top - level)[index] * phi - y) / sigma
        return np.append(errors, max(0, (floor / w) ** 2 - 1))

    low = np.log([r[0]["P_total"] for r in ladders])
    high = np.log([r[-1]["P_total"] for r in ladders])
    bounds = (np.r_[math.log(0.03), low], np.r_[math.log(5), high + 3])
    starts = [np.r_[math.log(w), low + q * (high - low)] for w, q in ((0.5, 0.5), (0.2, 0.2), (1.0, 0.8))]
    fit = _fit_scale_parameters(residual, starts, bounds)
    if fit is None or _bound_mask(fit, bounds)[0] or not np.any(np.abs(fit.jac[:-1, 0]) > 1e-8):
        return None
    return math.exp(fit.x[0])


def _singleton_crossing(p, loss, threshold, *, require_tail=False):
    """First crossing of a nonincreasing envelope, interpolating linearly in log P."""
    if loss[-1] > threshold:
        return dict(P=None, status="right_censored", censored=True, side="right", P_lower_bound=float(p[-1]))
    loss = np.asarray(loss)
    hit = int(np.searchsorted(-loss, -threshold))
    if hit == 0 and loss[0] < threshold:
        return dict(P=None, censored=True, side="left", P_upper_bound=p[0])
    if hit == 0:
        value = p[0]
    else:
        fraction = (loss[hit - 1] - threshold) / (loss[hit - 1] - loss[hit])
        value = p[hit - 1] * (p[hit] / p[hit - 1]) ** fraction
    if require_tail and hit == len(loss) - 1:
        return dict(P=None, status="unconfirmed_final_interval", censored=True, side=None,
                    P_unconfirmed=float(value), P_lower_bound=None)
    return dict(P=float(value), censored=False, side=None)


def _iso_loss_contours(ladders):
    """Choose common levels inside the pooled transition band and retain out-of-range cells."""
    if not ladders:
        return []
    # Near-flat shelves still contribute bounds, but should not set the
    # transition band. Prefer levels crossed by every informative ladder.
    bands = [(loss[-1], loss[0]) for _, _, loss in ladders if loss[0] - loss[-1] >= MIN_SIGNAL]
    if not bands:
        return []
    ends, starts = zip(*bands)
    low, high = max(ends), min(starts)
    if high - low < 0.03:  # Less than six 0.005 bits/res intervals in common.
        low, high = min(ends), max(starts)
    levels = np.unique(np.round(np.linspace(low, high, 8)[1:-1] * 200) / 200)
    contours = []
    for ell in levels:
        points = [dict(M=item["M"], dataset=item["dataset"], **_singleton_crossing(p, loss, ell))
                  for item, p, loss in ladders]
        valid = [row for row in points if not row["censored"]]
        slope = None
        if len({row["M"] for row in valid}) >= 2:
            slope = float(np.polyfit(np.log([r["M"] for r in valid]), np.log([r["P"] for r in valid]), 1)[0])
        contours.append(dict(ell=float(ell), points=points, slope=slope))
    return contours


def _singleton_summary(cells):
    large = [r for r in cells if r["M"] >= 4096]
    fits = {"large_M": _singleton_plateau(large, "large_M"), "all": _singleton_plateau(cells, "all")}
    tail = [r for r in large if r["M"] >= SINGLETON_TAIL_MIN_M]
    if len(tail) >= 2:
        fits["tail_131k"] = dict(_singleton_plateau(tail, "tail_131k"), M_min=SINGLETON_TAIL_MIN_M)
    return dict(cells=cells, plateau_fits=fits, plateau_fit=fits["large_M" if fits["large_M"]["n_resolved"] >= 2 else "all"])


def _singleton_cells(ladders, min_rungs, bootstrap_draws, control_fits=None):
    options = dict(loss_key="L_F_cal", min_rungs=min_rungs, min_headroom_ratio=SINGLETON_MIN_HEADROOM_RATIO)
    free = [estimate_saturation_scale(rows, bootstrap_draws=0, **options) for _, rows in ladders]
    width = _singleton_width([rows for (_, rows), fit in zip(ladders, free)
                              if fit["status"] in ("ok", "refused_insufficient_headroom", "refused_unsaturated")])
    cells, curves = [], []
    for (item, rows), diagnostic in zip(ladders, free):
        if width is not None:
            fit = estimate_saturation_scale(rows, bootstrap_draws=bootstrap_draws, fixed_width=width, **options)
        elif diagnostic["status"] == "ok":
            fit = dict(_empty_saturation_fit(rows, "L_F_cal"), status="refused_unidentified")
        else:
            fit = diagnostic
        if control_fits is not None and item.get("role") == SINGLETON_CONTROL:
            control_fits[item["dataset"]] = dict(fit, rungs=rows)
        loss = np.array([r["L_F_cal"] for r in rows])
        minimum = float(loss.min()) if rows else None
        last = float(loss[-1]) if rows else None
        regret = {str(eps): dict(observed=None, fitted=None) for eps in SINGLETON_REGRETS}
        if rows:
            p = fit["P_total"]
            envelope = np.minimum.accumulate(loss)
            se = np.asarray([_rung_se(r, "L_F_cal") or 0 for r in rows])
            curves.append((item, p, _pav(loss, 1 / (se**2 + 0.001**2))))
            for eps in SINGLETON_REGRETS:
                fitted = None
                if fit["status"] == "ok":
                    value = fit[f"P_sat_{eps}"]
                    if value > p[-1]:
                        fitted = dict(P=None, censored=True, side="right", P_lower_bound=p[-1])
                    elif fit["L_inf"] + eps > fit["L_0"]:
                        fitted = dict(P=None, censored=True, side="left", P_upper_bound=p[0])
                    else:
                        fitted = dict(P=value, censored=False, side=None)
                observed = _singleton_crossing(p, envelope, minimum + eps, require_tail=True)
                regret[str(eps)] = dict(observed=observed, fitted=fitted)
        cell = dict(
            fit, dataset=item["dataset"], M=item["M"], n=1, role=item.get("role", "calibration"),
            full_spine=item.get("full_spine", False), D=item.get("D"),
            P_max=rows[-1]["P_total"] if rows else None, P_star_global=fit["P_sat"],
            L_F_cal_0=fit["L_0"], L_F_cal_inf=fit["L_inf"], L_F_cal_min=minimum, L_F_cal_at_P_max=last,
            delta_tail_L_F_cal=last - minimum if rows else None, P_eps=regret,
            free_width_P_star_global=diagnostic["P_sat"] or diagnostic.get("P_sat_uncensored_estimate"),
            free_width_w=diagnostic["tau_s"],
            free_width_status=diagnostic["status"],
        )
        cells.append({key: cell.get(key) for key in SINGLETON_CELL_FIELDS})
    return width, cells, curves


def _paired_selection_delta(rows):
    """Compare minima of rung means using the same measured seeds for both selections."""
    pairs = defaultdict(list)
    for row in rows:
        f, h = row.get("L_F_cal"), row.get("L_F_cal_h_selected")
        if f is not None and h is not None and row.get("calibration_status", row.get("status", "ok")) == "ok":
            pairs[row.get("rung", row["P_total"])].append((f, h))
    if not pairs:
        return None
    best_f, best_h = np.min([np.mean(values, axis=0) for values in pairs.values()], axis=0)
    return float(best_f - best_h)


def analyze_singleton_global_track(items, *, bootstrap_draws=400, min_rungs=8, control_fits=None):
    """Fit F-selected singleton ladders and independently report legacy H-selected measurements."""
    primary, legacy, diagnostics = [], [], []
    for item in sorted((r for r in items if r.get("n") == 1), key=lambda r: r["M"]):
        rows = [r if "f_selection_source" in r else rescore_singleton_receipt_on_F(r) for r in item["rungs"]]
        sources = Counter(r["f_selection_source"] for r in rows)
        diagnostics.append(dict(
            delta_L_F_cal_f_minus_h=_paired_selection_delta(rows),
            n_native_F_receipts=sources["native_F"],
            n_retroactive_F_receipts=sources["retroactive_screening_F"] + sources["trajectory_F"],
            n_fallback_receipts=sources["receipt_fallback"],
        ))

        def aggregate(records):
            return [dict(D=item.get("D")) | r for r in _eligible(records, loss_key="L_F_cal")]

        primary.append((item, aggregate(rows)))
        historical = []
        for old, view in zip(item["rungs"], rows):
            if view.get("L_F_cal_h_selected") is None:
                continue
            if "f_selection_source" in old:
                se = old.get("L_F_cal_se_h_selected")
                old = dict(old, L_F_cal=old["L_F_cal_h_selected"], L_F_cal_se=se, SE_3_F=se, selected_folds=None)
            historical.append(old)
        if historical:
            legacy.append((item, aggregate(historical)))

    width, cells, curves = _singleton_cells(primary, min_rungs, bootstrap_draws, control_fits)
    h_width, historical, _ = _singleton_cells(legacy, min_rungs, bootstrap_draws)
    comparisons = {r["dataset"]: r for r in historical}
    for cell, diagnostic in zip(cells, diagnostics):
        prior = comparisons.get(cell["dataset"], {})
        cell.update(diagnostic, L_F_cal_min_h_selected=prior.get("L_F_cal_min"),
                    P_star_global_h_selected=prior.get("P_star_global"))
    free = [dict(M=c["M"], dataset=c["dataset"], P_star_global=c["free_width_P_star_global"],
                 status=c["free_width_status"], w=c["free_width_w"]) for c in cells]
    return dict(_singleton_summary(cells), selection_tier="F", w_shared=width, free_width_cells=free,
                h_selected=dict(_singleton_summary(historical), w_shared=h_width),
                iso_loss_contours=_iso_loss_contours(curves),
                **{key: sum(r[key] for r in diagnostics)
                   for key in ("n_native_F_receipts", "n_retroactive_F_receipts", "n_fallback_receipts")})


def _tracking_stats(rows):
    result = dict(n_cells=len(rows), status="refused_insufficient_data")
    if not rows:
        return result
    k = np.array([r["K_reuse_true_bits"] for r in rows], dtype=float)
    if not np.isfinite(k).all() or np.any(k <= 0):
        raise ValueError("Expected positive finite reusable demand")
    if any(row["se_ln_p_sat"] is None for row in rows):
        # Point-only analysis retains the cells and surfaces but cannot weight a log-scale regression.
        return dict(result, status="refused_missing_uncertainty")
    p, sigma = _measurements(rows)
    c = k / p
    result["c_eff_bits_per_param"] = dict(
        median=float(np.median(c)),
        mean=float(c.mean()),
        std=float(c.std()),
        cv=float(c.std() / c.mean()),
        max_min_ratio=float(c.max() / c.min()),
    )
    if len(rows) < 3 or np.ptp(k) == 0:
        return result
    x, y = np.log(k), np.log(p)
    design = np.column_stack([np.ones_like(x), x]) / sigma[:, None]
    theta, _, rank, _ = np.linalg.lstsq(design, y / sigma, rcond=None)
    if rank < 2:
        return dict(result, status="refused_unidentified")
    a, beta = theta.tolist()
    return dict(
        result,
        status="ok",
        a=a,
        beta_K=beta,
        beta_K_se=_parameter_se(design, design @ theta - y / sigma, 1),
        r2_log=_r2(y, a + beta * x, sigma),
        r_log=float(np.corrcoef(x, y)[0, 1]) if np.ptp(y) else None,
        rho=float(spearmanr(k, p).statistic) if np.ptp(y) else None,
    )


def _tracking_fits(rows, alphas):
    return dict(global_fit=_tracking_stats(rows),
                by_alpha={str(a): _tracking_stats([r for r in rows if r["alpha"] == a]) for a in alphas})


def _monotonic_fraction(triplets):
    return sum(t["strict_monotonic"] for t in triplets) / len(triplets) if triplets else None


def evaluate_synthetic_mdl_tracking(rows, true_demand_by_cell):
    """Regress accepted scales on demand, using post-ignition rows when annotated.

    The original monotonic fraction covers all matched triplets. Report the
    fraction for wholly post-ignition triplets alongside it.
    """
    rows = list(rows)
    annotated = any("ignition_regime" in r for r in rows)
    matched, groups, missing = [], {}, []
    for row in rows:
        if row.get("status", "ok") != "ok" or row.get("P_sat") is None:
            continue
        alpha, m, n = key = (row["alpha"], row["M"], row["n"])
        truth = true_demand_by_cell.get(key)
        if truth is None:
            missing.append(key)
            continue
        if truth.get("D_tokens", row["D"]) != row["D"]:
            raise ValueError(f"Demand token count mismatch for {key}")
        group = groups.setdefault((m, n), {})
        if alpha in group:
            raise ValueError(f"Duplicate measurement for {key}")
        point = {k: row[k] for k in ("alpha", "M", "n", "D", "P_sat", "se_ln_p_sat")}
        point.update(
            delta_h_reuse_max=row.get("delta_h_reuse_max"),
            demand_source=truth.get("source"),
            K_reuse_true_bits=truth["K_reuse_true_bits"],
            K_cluster_true_bits=truth.get("K_cluster_true_bits"),
            delta_h_reuse_star=truth.get("delta_h_reuse_star"),
        )
        if "ignition_regime" in row:
            point.update({k: row.get(k) for k in IGNITION_FIELDS})
        matched.append(point)
        group[alpha] = point
    alphas = (0.5, 0.7, 1.0)
    summary = _regime_summary(matched) if annotated else None
    triplets = []
    for (m, n), group in sorted(groups.items()):
        if not all(a in group for a in alphas):
            continue
        points = [group[a] for a in alphas]
        if len({r["D"] for r in points}) != 1:
            raise ValueError("Cross-alpha triplet has unequal token counts")
        p = [r["P_sat"] for r in points]
        k = [r["K_reuse_true_bits"] for r in points]
        star = [r["delta_h_reuse_star"] for r in points]
        triplets.append(
            dict(
                M=m,
                n=n,
                D=points[0]["D"],
                P_sat=p,
                K_reuse_true_bits=k,
                delta_h_reuse_max=[r["delta_h_reuse_max"] for r in points],
                delta_h_reuse_star=star,
                delta_h_star_range=max(star) - min(star) if None not in star else None,
                strict_monotonic=p[0] < p[1] < p[2],
                all_post_ignition=all(r["ignition_regime"] == "post_ignition" for r in points) if annotated else None,
                P_ratio=p[2] / p[0],
                K_ratio=k[2] / k[0],
            )
        )
    result = dict(cells=matched, missing_truth=missing, triplet_alphas=list(alphas), triplets=triplets,
                  n_triplets=len(triplets), monotonic_fraction=_monotonic_fraction(triplets))
    if not annotated:
        return dict(result, **_tracking_fits(matched, alphas))
    post = [r for r in matched if r["ignition_regime"] == "post_ignition"]
    sub = [r for r in matched if r["ignition_regime"] == "sub_ignition"]
    summary["sub_ignition_by_alpha"] = {str(a): sum(r["alpha"] == a for r in sub) for a in alphas}
    post_triplets = [t for t in triplets if t["all_post_ignition"]]
    return dict(result, ignition_regime="post_ignition", **_tracking_fits(post, alphas), regime_summary=summary,
                sub_ignition_fit=_tracking_fits(sub, alphas), all_cells_fit=_tracking_fits(matched, alphas),
                n_post_ignition_triplets=len(post_triplets),
                post_ignition_monotonic_fraction=_monotonic_fraction(post_triplets))


SURFACE_FORMS = ("clustered_hill", "token_1d", "constant_p_star")


def _seed_histogram(item):
    seed_counts = item.get("cluster_counts_by_seed")
    if not seed_counts:
        return cluster_histogram(item["cluster_counts"])
    histograms = [cluster_histogram(counts) for counts in seed_counts]
    depths = np.unique(np.concatenate([n for n, _ in histograms]))
    totals = np.zeros(len(depths))
    for n, freq in histograms:
        totals[np.searchsorted(depths, n)] += freq
    return depths, totals / len(seed_counts)


def _surface_inputs(datasets, form):
    if form == "constant_p_star":
        return np.ones(len(datasets))
    if form == "token_1d":
        d = np.asarray([item["D"] for item in datasets], float)
        if np.any(~np.isfinite(d) | (d <= 0)):
            raise ValueError("Expected positive token counts")
        return d
    hist = [_seed_histogram(item) for item in datasets]
    n = np.unique(np.concatenate([pair[0] for pair in hist]))
    freq = np.zeros((len(hist), len(n)))
    for row, (depths, counts) in zip(freq, hist):
        row[np.searchsorted(n, depths)] = counts
    return n, freq


def _training_breadth(n, freq):
    """Inverse probability that two independent training sequences share a family.

    Equal-depth grids give M exactly. Pruning a dominant family can increase
    breadth at constant M without changing the definition of cluster demand.
    """
    return (freq @ n) ** 2 / (freq @ (n * n))


def _surface_scales(params, inputs, *, empirical_global_curve=None):
    """Matched scale ``P* = (K_global + K_cluster) / c`` and, for the auxiliary joint fit, a structural loss floor.

    Only the token baseline consumes a token count.
    """
    if "P_star" in params:
        return params["P_star"] * inputs, None
    if "B" in params:
        scale = params["K_global_over_c"] + params["B"] * inputs ** params["beta"]
        if "c_0" not in params:
            return scale, None
        z = np.log(inputs)
        return scale, params["c_0"] - params["c_1"] * z / (1 + z / params["log_D_0"])
    n, freq = inputs
    evaluable = freq[:, n > 1].sum(axis=1)
    n_eff = effective_depth(n, evaluable[:, None], params["alpha"], freq=freq, n_50=params["n_50"], k=params["k"])
    share = _hill_share(n_eff, params["n_50"], params["k"])
    effective = (freq * share).sum(axis=1)
    base = (params["K_global_over_c"] if empirical_global_curve is None
            else evaluate_empirical_global_curve(empirical_global_curve, freq.sum(axis=1)))
    scale = base + params["A_over_c"] * effective ** params["alpha"]
    if "M_0" not in params:
        return scale, None
    # Both natural studies sample eligible H families uniformly. The training histogram
    # only proxies eligibility. Singletons carry no directly identifiable cluster gain.
    mean_share = np.divide(effective, evaluable, out=np.zeros_like(effective), where=evaluable > 0)
    # Cross-family matches depend on pairs of effective families. Bound their gain
    # separately from the global width correction and the within-family gain.
    coverage = (effective / params["M_0"]) ** 2
    level = (params["L_global_inf"] + params["g_M"] / (1 + _training_breadth(n, freq) / params["M_0"])
             - params["g_cluster"] * mean_share - params["g_remote"] * coverage / (1 + coverage))
    return scale, np.maximum(level, 0)


def _phi(log_p, scale, w, log_p_min):
    """Remaining loss fraction ``ln(1 + (P*/P)^(1/w)) / ln(1 + (P*/P_min)^(1/w))``.

    It equals one at the smallest ladder scale ``P_min``, falls linearly in ``ln P`` below ``P*``
    and decays to zero within the transition width ``w`` above it. It has no curvature exponent.
    """
    log_scale = np.log(scale)
    log_p = np.maximum(log_p, log_p_min)

    def hinge(z):
        # Keep the linear term outside the division by a potentially tiny width.
        return np.maximum(z, 0) + w * np.logaddexp(0, -np.abs(z) / w)

    with np.errstate(over="ignore", under="ignore"):
        anchor = hinge(log_scale - log_p_min)
        # Far above the knee both hinges underflow. Their ratio is exponential.
        tiny = np.finfo(float).tiny
        return np.where(anchor < tiny, np.exp((log_p_min - log_p) / w),
                        hinge(log_scale - log_p) / np.maximum(anchor, tiny))


def saturation_curve(P_total, *, P_star, w, P_min, L_0, L_inf):
    """Canonical calibrated loss ``L_inf + (L_0 - L_inf) phi(P)``, equal to ``L_0`` at ``P_min``."""
    if not math.isfinite(w) or w <= 0:
        raise ValueError("Expected positive transition width")
    return L_inf + (L_0 - L_inf) * _phi(np.log(P_total), P_star, w, math.log(P_min))


def _profile_endpoints(phi, y, sigma, index, floors=None):
    """Concentrate each ladder's ``(L_0, L_inf)`` out of ``y = L_inf + (L_0 - L_inf) phi`` by weighted least squares.

    The collapse requires 0 <= L_inf <= L_0 <= H_0. With structural floors given only L_0 is free.
    """
    count = int(index.max()) + 1
    weight = sigma**-2

    def total(values):
        return np.bincount(index, weights=weight * values, minlength=count)

    if floors is None:
        s, sp, spp, sy, spy = total(np.ones_like(y)), total(phi), total(phi * phi), total(y), total(phi * y)
        det = s * spp - sp**2
        amplitude = np.divide(s * spy - sp * sy, det, out=np.zeros(count), where=det > 1e-12 * s * spp)
        amplitude = np.maximum(amplitude, 0)
        floors = (sy - amplitude * sp) / s
        # A zero floor changes the optimal slope to the weighted through-origin fit.
        clipped = floors < 0
        amplitude[clipped] = np.maximum(spy[clipped] / spp[clipped], 0)
        floors = np.maximum(floors, 0)
        # When the ceiling binds, re-fit the floor against (1 - phi).
        top = floors + amplitude
        capped = top > H_0
        if capped.any():
            q = 1 - phi
            norm = total(q * q)
            levels = np.divide(total(q * (y - H_0 * phi)), norm, out=np.full(count, H_0), where=norm > 0)
            floors[capped] = np.clip(levels[capped], 0, H_0)
            top[capped] = H_0
        return top, floors
    amplitude = np.maximum(total(phi * (y - floors[index])) / total(phi * phi), 0)
    return floors + amplitude, floors


def _seed_variance(ladders, sem_key="SEM"):
    """Typical single-run variance across replicated calibration rungs, robust to very small families."""
    estimates = [r["n_seeds"] * r[sem_key] ** 2 for rows in ladders for r in rows if r.get(sem_key) is not None]
    return float(np.median(estimates)) if estimates else 0.0


def _surface_rows(rows, seed_variance=0.0, *, loss_key="L_H_cal"):
    if not rows:
        raise ValueError("No calibrated rungs")
    raw = np.array([r[loss_key] for r in rows], float)
    se = np.array([_rung_se(r, loss_key) for r in rows], float)
    x = np.log([r["P_total"] for r in rows])
    if not np.all(np.isfinite(raw + se + x)) or np.any(se < 0):
        raise ValueError("Invalid surface measurements")
    env, sigma = _suppress_overcapacity_rebound(raw, np.hypot(se, 0.001))
    sem = "SEM_F" if loss_key == "L_F_cal" else "SEM"
    return rows, x, env, _seed_adjusted_sigma(rows, sigma, seed_variance, sem)


def _seed_adjusted_sigma(rows, sigma, seed_variance, sem_key="SEM"):
    # SE_3 already contains SEM² for replicated measurements. Top up only the
    # missing variance, without changing the observed rebound or blind scores.
    extra = [max(0, seed_variance / r.get("n_seeds", 1) - (r.get(sem_key) or 0) ** 2) for r in rows]
    return np.sqrt(sigma**2 + extra)


GLOBAL_LOSS_BOUNDS = dict(L_global_inf=(0.01, H_0), g_M=(1e-6, H_0), M_0=(0.01, 1e7))
NU_F_MIN = 0.2


def _global_loss_bracket(ladders, clusters):
    """Fit the attainable F envelope at the top of each calibration ladder.

    A specialization rebound cannot raise a previously attained minimum. Give each
    width one vote irrespective of its depth sweep. The lower endpoint extrapolates
    the slowest admitted decay, so it is conditional on NU_F_MIN. The best observed
    F loss bounds the other end. No small-P transition is fitted to these endpoints.
    """
    widths, groups = np.unique(clusters, return_inverse=True)
    if len(widths) < 4:
        return None
    floors = np.array([np.min(np.asarray([r.get("L_F_cal") for r in rows], float)) for rows in ladders])
    if not np.isfinite(floors).all() or np.ptp(floors) == 0:
        return None
    loss = np.bincount(groups, weights=floors) / np.bincount(groups)
    upper = float(floors.min())
    lower = GLOBAL_LOSS_BOUNDS["L_global_inf"][0]
    if upper <= lower + 1e-6:
        return None
    spec = dict(lower=(lower, upper - 1e-6), g_F=GLOBAL_LOSS_BOUNDS["g_M"],
                M_F=GLOBAL_LOSS_BOUNDS["M_0"])
    low, high = np.log(list(spec.values())).T

    def residual(theta):
        level, gain, half = np.exp(theta)
        return level + gain / (1 + (widths / half) ** NU_F_MIN) - loss

    starts = [np.clip(np.log([upper, 2 * np.ptp(floors), half]), low, high)
              for half in np.geomspace(widths.min(), widths.max(), 3)]
    fits = []
    for start in starts:
        try:
            fits.append(least_squares(residual, start, bounds=(low, high), x_scale="jac"))
        except (ValueError, np.linalg.LinAlgError):
            continue
    best = min((f for f in fits if f.success), key=lambda f: f.cost, default=None)
    if best is None:
        return None
    return dict(zip(spec, np.exp(best.x).tolist()), upper=upper, nu_F=NU_F_MIN, n_ladders=len(ladders),
                n_widths=len(widths), rmse=float(np.sqrt(np.mean(best.fun ** 2))))


def _surface_uncertainty(fit, index, parameters, bounds):
    """Ladder-clustered sandwich intervals in log coordinates, conditional on the F bracket."""
    # The resolution penalties affect curvature but contribute no sampling noise.
    influence = np.linalg.pinv(fit.jac)[:, :len(index)] * fit.fun[:len(index)]
    scores = np.array([np.bincount(index, weights=row) for row in influence])
    groups = scores.shape[1]
    se = np.linalg.norm(scores, axis=1) * math.sqrt(groups / (groups - 1))
    intervals = np.exp(np.clip(fit.x + np.outer([-1.96, 1.96], se), *bounds))
    return {key: dict(se=float(value * error), ci95=(interval - (key == "g_remote")).tolist())
            for key, value, error, interval in zip(parameters, np.exp(fit.x), se, intervals.T)}


def complete_spine_prefix(rows, *, loss_key="L_H_cal"):
    """Return consecutive, fully paired spine rungs, ignoring adaptive measurements."""
    _validate_loss_key(loss_key)
    by_rung = {row.get("rung"): row for row in rows}
    prefix = []
    for rung in LADDER_RUNGS:
        row = by_rung.get(rung)
        if not row or row.get(loss_key) is None or row.get("n_seeds") != len(SEED_INDICES):
            break
        if row.get("calibration_status", row.get("status", "ok")) != "ok":
            break
        if len(set(row.get("seeds", ()))) != len(SEED_INDICES):
            break
        if prefix and row["seeds"] != prefix[0]["seeds"]:
            break
        prefix.append(row)
    return prefix


def pruned_top_rungs(item, rows, *, fit=None):
    """Certify a plateau from a complete spine prefix alone, independent of adaptive or cohort fits."""
    control = item.get("role") == SINGLETON_CONTROL
    if control and item.get("full_spine"):
        return ()
    if not control and not is_calibration_cell(dict(item, rungs=rows)):
        return ()
    if item.get("dataset", item.get("name", "")).startswith(FROZEN_STUDIES):
        return ()
    loss_key = ladder_loss_key(item)
    prefix = complete_spine_prefix(rows, loss_key=loss_key)
    if not prefix or prefix[-1].get("P_total", 0) < MIN_PRUNING_P or len(prefix) == len(LADDER_RUNGS):
        return ()
    remaining = LADDER_RUNGS[len(prefix):]
    # A configured extension must be measured before certifying the rest of the tail.
    if control and item.get("extended_max_rung") in remaining:
        return ()
    if any(r.get("rung") in remaining and (control or r.get("n_seeds", 0) >= len(SEED_INDICES)) for r in rows):
        return ()  # A hole below a completed rung must be filled first.
    if fit is None:
        # Use the analytical 0.005 bits/res regret crossing. Bootstrapping every
        # cell on every manifest refresh is unnecessary for this conservative gate.
        # Compact analysis tables store the parity and cluster metadata once per cell.
        rows = [dict(D=item.get("D"), cluster_counts=item.get("cluster_counts")) | r for r in prefix]
        fit = estimate_saturation_scale(rows, bootstrap_draws=0, loss_key=loss_key)
    if fit["status"] != "ok" or fit.get("overcapacity_drift"):
        return ()
    upper = max(fit["P_sat"], fit.get("P_star_high") or 0, fit.get("ci_hi") or 0)
    if not 0 < SINGLETON_MIN_HEADROOM_RATIO * upper <= prefix[-1]["P_total"]:
        return ()
    return tuple(rung for rung in remaining if rung in TOP_RUNGS)


def _unfinished(item, rows, cohort_top):
    """A partial, still falling spine cannot establish its own loss floor."""
    if rows[-1]["P_total"] >= 0.5 * cohort_top:
        return False
    if item.get("status"):
        if item["status"] not in ("refused_unsaturated", "refused_insufficient_rungs", "refused_bootstrap_censored"):
            return False
        # A later fixed-width or adaptive fit cannot revoke a completed spine.
        return not pruned_top_rungs(item, rows)
    # Direct callers may supply measurements without a single-ladder fit.
    if len(rows) < 3:
        return True
    _, x, y, sigma = _surface_rows(rows)
    falling = _tail_gate(x, y, sigma**-2, _token_parity(rows, item.get("D"))) == "refused_unsaturated"
    return falling and not pruned_top_rungs(item, rows)


def _calibration_ladders(dataset_records):
    """Guard both whole-curve fits before computing any shared quantities."""
    datasets = list(dataset_records)
    if any(item.get("role") in ("blind", "passive") for item in datasets):
        raise ValueError("Expected distinct calibration datasets")
    eligible = [(item, rows) for item in datasets
                if is_calibration_cell(item) and (rows := _eligible(item.get("rungs", ())))]
    if any(len({item.get(key) for item, _ in eligible}) > 1 for key in ("arch", "objective")):
        raise ValueError("Fit one architecture and objective at a time")
    if len({item["dataset"] for item, _ in eligible}) != len(eligible):
        raise ValueError("Expected distinct calibration datasets")
    # The pooled demand fit must use the union of the individual alpha cohorts.
    tops = defaultdict(float)
    for item, rows in eligible:
        alpha = item.get("alpha")
        tops[alpha] = max(tops[alpha], rows[-1]["P_total"])
    return [(item, rows) for item, rows in eligible if not _unfinished(item, rows, tops[item.get("alpha")])]


def _stack_ladders(eligible, variance=0.0, *, loss_key="L_H_cal"):
    ladders = [_surface_rows(rows, variance, loss_key=loss_key) for _, rows in eligible]
    sizes = np.array([len(r[0]) for r in ladders])
    index = np.repeat(np.arange(len(ladders)), sizes)
    x, y, sigma = (np.concatenate(column) for column in list(zip(*ladders))[1:])
    # Use the same 5% shape allowance in the endpoint solve and outer residual.
    # A common floor prevents flat ladders from dominating per bit of error.
    drops = [env[0] - env.min() for _, _, env, _ in ladders]
    effective_drops = np.maximum(drops, DROP_FLOOR)
    sigma = np.hypot(sigma, 0.05 * np.repeat(effective_drops, sizes))
    # Give each cell the same total rung weight before accounting for noise.
    # Preserve the overall weight scale relative to the resolution penalties.
    sigma *= np.sqrt(sizes[index] / sizes.mean())
    # Each ladder has its own normalization, including ladders missing lower rungs.
    anchor = np.repeat([r[1][0] for r in ladders], sizes)
    p_min = min(rows[0]["P_total"] for _, rows in eligible)
    return index, x, y, sigma, anchor, float(p_min)


def _turning_metrics(items, scale, p_min):
    resolved = [(item["P_sat"], p) for item, p in zip(items, scale)
                if item.get("status") == "ok" and item.get("P_sat") is not None]
    empirical, predicted = zip(*resolved) if resolved else ([], [])
    turning = _curve_metrics(np.log(empirical), np.log(np.maximum(predicted, p_min)))
    return dict(n_resolved_p_star=len(resolved), **{f"{key}_log_p_star": value for key, value in turning.items()})


def _surface_metrics(eligible, scale, p_min, phi):
    """Score grid-bounded knees and normalize each envelope by its observed drop."""
    normalized, expected = [], []
    offset = n_cells = 0
    for _, rows in eligible:
        _, _, env, _ = _surface_rows(rows)
        plateau = env.min()
        drop = env[0] - plateau
        if drop >= MIN_SIGNAL:
            normalized.extend((env - plateau) / drop)
            expected.extend(phi[offset:offset + len(rows)])
            n_cells += 1
        offset += len(rows)
    shape = _curve_metrics(normalized, expected)
    return dict(n_norm_cells=n_cells, n_norm_rungs=len(normalized),
                **_turning_metrics((item for item, _ in eligible), scale, p_min),
                **{f"{key}_norm": value for key, value in shape.items()})


def _transition_floor(log_grid):
    """Logistic width whose midpoint tangent spans the unit range in one typical grid step."""
    gaps = np.diff(np.unique(log_grid))
    return float(np.median(gaps) / 4) if len(gaps) else 0.0


def fit_continuous_capacity_surface(dataset_records, *, form="clustered_hill", global_scale_prior=None,
                                    empirical_global_curve=None):
    """Calibrate the canonical saturation surface on all eligible calibration rungs.

    The primary ``collapse`` fits ``L_H_cal(P) = L_inf + (L_0 - L_inf) phi(P; P*, w, P_min)`` with one
    matched-scale law ``P* = (K_global + A M_eff^alpha) / c`` (``M_eff = sum_m s(n_eff,m)``, ``0 < alpha <= 1``)
    and one transition width ``w``. Each ladder's ``(L_0, L_inf)`` is concentrated out by WLS, so no
    loss-floor model enters. The global scale can lie below the first measured rung.
    A singleton scale or empirical width curve fixes the global contribution in both fits.
    Reported uncertainty then conditions on this independent measurement.
    The token and constant baselines change only the matched-scale law.
    For the two input-dependent forms, the auxiliary ``joint`` replaces free floors with a structural model.
    It never feeds the primary calibration or blind scoring.
    """
    if form not in SURFACE_FORMS:
        raise ValueError(f"Unknown capacity surface {form}")
    if global_scale_prior is not None and empirical_global_curve is not None:
        raise ValueError("global_scale_prior and empirical_global_curve are mutually exclusive")
    metadata = {}
    if form == "clustered_hill" and empirical_global_curve is not None:
        metadata.update(empirical_global_curve=empirical_global_curve, global_baseline_mode="empirical_curve")
    eligible = _calibration_ladders(dataset_records)
    datasets = [item for item, _ in eligible]
    names = [item["dataset"] for item in datasets]
    if len(names) < 3:
        return dict(form=form, datasets=names, status="refused_insufficient_data", **metadata)
    inputs = _surface_inputs(datasets, form)
    variance = _seed_variance(rows for _, rows in eligible)
    index, x, y, sigma, anchor, p_min = _stack_ladders(eligible, variance)
    scale_name = "P_star" if form == "constant_p_star" else "K_global_over_c"
    spec = {scale_name: (max(2 * p_min, MIN_GLOBAL_SCALE), MIN_GLOBAL_SCALE, 1e10), "w": (0.5, 0.03, 5)}
    width_floor = _transition_floor(x)
    bracket = None
    if form == "clustered_hill":
        if global_scale_prior is not None and not 0 < global_scale_prior < math.inf:
            raise ValueError("Expected a positive finite singleton scale")
        if global_scale_prior is not None or empirical_global_curve is not None:
            del spec[scale_name]
        depths = inputs[0]
        hill_floor = _transition_floor(np.log(depths[depths > 1] - 1))
        spec.update(A_over_c=(3e4, 1e-5, 1e10), alpha=(0.8, *ALPHA_BOUNDS), n_50=(64, 1.01, 1e6),
                    k=(1.5, HILL_EXPONENT_MIN, HILL_EXPONENT_MAX))
        floor = dict(L_global_inf=(3.8, *GLOBAL_LOSS_BOUNDS["L_global_inf"]), g_M=(0.3, *GLOBAL_LOSS_BOUNDS["g_M"]),
                     M_0=(512, *GLOBAL_LOSS_BOUNDS["M_0"]), g_cluster=(0.5, 1e-6, H_0),
                     g_remote=(1.2, 1, 1 + H_0))
        # The calibration unseen-family loss brackets the global asymptote, so the joint fit cannot
        # trade it against cluster gain beyond that bracket. The seen-family width decay stays free.
        bracket = _global_loss_bracket([rows for _, rows in eligible], _training_breadth(*inputs))
        if bracket:
            lower, upper = bracket["lower"], bracket["upper"]
            floor["L_global_inf"] = (math.sqrt(lower * upper), lower, upper)
    elif form == "token_1d":
        spec.update(B=(50, 1e-10, 1e10), beta=(0.65, *BETA_BOUNDS))
        floor = dict(c_0=(4.3, 0.1, 10), c_1=(0.1, 1e-6, 10), log_D_0=(16, 0.1, 1e5))

    def fit(joint, warm=None):
        parameters = {**spec, **floor} if joint else spec
        if len(x) <= len(parameters) + len(names) * (1 if joint else 2):
            return dict(status="refused_insufficient_data")
        initial, lower, upper = np.log(list(parameters.values())).T

        def solve(theta):
            params = dict(zip(parameters, np.exp(theta).tolist()))
            if form == "clustered_hill" and global_scale_prior is not None:
                params[scale_name] = global_scale_prior
            # log1p allows zero transfer without losing rank at the null model.
            if "g_remote" in params:
                params["g_remote"] -= 1
            scale, floors = _surface_scales(params, inputs, empirical_global_curve=empirical_global_curve)
            phi = _phi(x, scale[index], params["w"], anchor)
            top, floors = _profile_endpoints(phi, y, sigma, index, floors)
            return (floors[index] + (top - floors)[index] * phi - y) / sigma, params, scale, phi, top, floors

        def objective(theta):
            residual, params, *_ = solve(theta)
            # Both -d(soft hinge)/d ln P and s(n) are logistic. A slope ratio
            # above one means a single grid step can span the entire transition.
            penalties = [max(0, (width_floor / params["w"]) ** 2 - 1)]
            if form == "clustered_hill":
                # Each ladder supplies one depth observation. Charge the squared
                # excess Hill slope once per ladder, regardless of rung count.
                penalties.append(math.sqrt(len(names)) * max(0, hill_floor * params["k"] - 1))
            return np.concatenate((residual, penalties))

        starts = [initial]
        if warm:
            starts.insert(0, np.log([warm.get(k, v[0]) for k, v in parameters.items()]))
        if form == "constant_p_star":
            # Start across the spine to separate a broad sub-grid decay from an interior knee.
            starts.extend([p, initial[1]] for p in np.quantile(x, [0.5, 0.85]) if lower[0] < p < upper[0])
        elif form == "clustered_hill":
            # The joint floor can move the optimum away from the warm collapse solution.
            halves = (16, 128) if joint else (8, 32, 128, 512)
            slopes = (1.2, 3.0) if joint else (1.2, 3.0, 8.0)
            for alpha, half, k in product((0.7, 0.9), halves, slopes):
                start = dict(zip(parameters, initial), alpha=math.log(alpha), n_50=math.log(half), k=math.log(k))
                starts.append(list(start.values()))
        candidates = []
        for start in starts:
            result = least_squares(objective, start, bounds=(lower, upper), x_scale="jac", max_nfev=1500)
            if result.success:
                candidates.append(result)
                if result.cost < 1e-12:
                    break
        if not candidates:
            return dict(status="refused_fit_failed")
        result = min(candidates, key=lambda r: r.cost)
        residual, params, scale, phi, top, floors = solve(result.x)
        # A resolution penalty cannot identify a missing depth or width sweep.
        singular = np.linalg.svd(result.jac[:len(x)], compute_uv=False)
        identified = singular[-1] > singular[0] * 1e-8
        if not joint:
            # After profiling two endpoints, each distinct ladder with >=3 rungs
            # supplies at most one scale, in addition to the shared width.
            design = inputs[1] if form == "clustered_hill" else inputs
            informative = design[np.bincount(index) >= 3]
            identified &= len(np.unique(informative, axis=0)) >= len(spec) - 1
        exponent = next((k for k in ("alpha", "beta") if k in parameters), None)
        exponent_index = list(parameters).index(exponent) if exponent else None
        pinned = _bound_mask(result, (lower, upper), exponent_index)
        # A negligible global contribution is physical, just like a zero slice intercept.
        if form == "clustered_hill" and scale_name in spec and result.x[0] - lower[0] <= 1e-5:
            pinned[0] = False
        at_bound = [name for name, hit in zip(parameters, pinned) if hit]
        report = dict(params=params, at_bound=at_bound, pinned=bool(at_bound),
                      **_surface_metrics(eligible, scale, p_min, phi),
                      status="ok" if identified else "refused_unidentified",
                      **_curve_metrics(y, y + residual * sigma),
                      L_0=dict(zip(names, top.tolist())), L_inf=dict(zip(names, floors.tolist())))
        if exponent:
            report[f"{exponent}_at_upper_bound"] = 1 - params[exponent] <= 1e-5
        if identified:
            report["uncertainty"] = _surface_uncertainty(result, index, parameters, (lower, upper))
        return report

    collapse = fit(False)
    result = dict(status=collapse["status"], form=form, datasets=names, n_rungs=len(x), P_min=p_min,
                  sigma_seed=math.sqrt(variance), collapse=collapse, **metadata)
    if form != "constant_p_star":
        result["joint"] = fit(True, collapse.get("params"))
    if form == "clustered_hill" and global_scale_prior is not None:
        result["global_scale_prior"] = global_scale_prior
    return dict(result, global_loss_anchor=bracket) if bracket else result


def shared_width(surface):
    """Use the cohort collapse width for cell fits, capped at 0.25 log units."""
    collapse = surface.get("collapse", {})
    if collapse.get("status") != "ok":
        return None
    width = collapse.get("params", {}).get("w")
    return min(width, 0.25) if width is not None and 0 < width < math.inf else None


def predict_saturation_scale(fit, *, cluster_counts=None, cluster_counts_by_seed=None, D=None):
    """Blind matched scale ``P*`` from the calibrated collapse law. It reads no target loss."""
    if fit["status"] != "ok":
        raise ValueError("Cannot predict from an unidentified capacity surface")
    item = dict(D=D, cluster_counts=cluster_counts, cluster_counts_by_seed=cluster_counts_by_seed)
    scale, _ = _surface_scales(fit["collapse"]["params"], _surface_inputs([item], fit["form"]),
                               empirical_global_curve=fit.get("empirical_global_curve"))
    return float(scale[0])


def optimal_intervals(rows, tolerance=0.01, *, loss_key="L_H_cal"):
    """Observed intervals within tolerance of the best loss, interpolated in log P."""
    if not rows:
        return []
    p = [row["P_total"] for row in rows]
    y = [row[loss_key] for row in rows]
    limit = min(y) + tolerance
    intervals = []
    left = p[0] if y[0] <= limit else None
    for a, b, ya, yb in zip(p, p[1:], y, y[1:]):
        if (ya <= limit) == (yb <= limit):
            continue
        crossing = a * (b / a) ** ((limit - ya) / (yb - ya))
        if ya <= limit:
            intervals.append([left, crossing])
            left = None
        else:
            left = crossing
    if left is not None:
        intervals.append([left, p[-1]])
    return intervals


def _score_blind_ladder(item, form, fit):
    """Score one blind ladder at the calibrated ``(P*_pred, w)``, with no scale or width tuned on it.

    Use the first and lowest measured losses as the two vertical anchors, without
    fitting the interior of the blind ladder. On a falling ladder the second anchor
    is an observed minimum, not an extrapolated asymptote. The scale error
    needs a resolved empirical ``P*``. A ladder that never flattens only bounds ``P*`` from below and is
    checked for right-censored consistency. Selection regret is the measured loss at ``P*_pred`` above
    the lowest measured loss, which is a lower bound when the ladder has no resolved plateau.
    """
    rows, _, env, _ = _surface_rows(_eligible(item["rungs"]))
    p = [r["P_total"] for r in rows]
    losses = [r["L_H_cal"] for r in rows]
    features = {}
    if form == "token_1d":
        features["D"] = item["D"]
    elif form == "clustered_hill":
        features.update(cluster_counts=item["cluster_counts"], cluster_counts_by_seed=item.get("cluster_counts_by_seed"))
    scale = predict_saturation_scale(fit, **features)
    w = fit["collapse"]["params"]["w"]
    top, plateau = losses[0], min(losses)
    phi = _phi(np.log(p), scale, w, math.log(p[0]))
    curve = plateau + (top - plateau) * phi
    # Flat blind ladders still have a scale prediction but no defined shape.
    if top > plateau:
        normalized = (np.asarray(losses) - plateau) / (top - plateau)
    else:
        normalized, phi = [], []
    shape = _curve_metrics(normalized, phi)
    emp = item.get("P_sat") if item.get("status") == "ok" else None
    lower = item.get("P_sat_lower_bound")
    bracket = evaluate_regret_bracket(rows, scale, L_inf=plateau)
    regret = bracket[2]["regret"]
    target = dict(dataset=item["dataset"], P_star_pred=scale, w=w, P_min=p[0], L_0=top, L_inf=plateau,
                  P_total=p, L_H_cal_hat=curve.tolist(), delta_h_reuse_hat=(H_0 - curve).tolist(),
                  shape_r2=shape["r2"], shape_rmse=shape["rmse"], shape_mae=shape["mae"],
                  ladder_status=item.get("status"), P_star_emp=emp, P_star_emp_lower_bound=lower,
                  P_star_emp_upper_bound=item.get("P_sat_upper_bound"),
                  P_star_log_error=None, P_star_log10_error=None,
                  censored_consistent=None, censored_log_margin=None,
                  plateau_obs=plateau, L_H_obs=bracket[2]["L_H_cal"], regret_bits_per_res=regret,
                  regret_status=("outside_grid" if regret is None else "ok" if emp else "unresolved_plateau"),
                  optimum_bracket=bracket, **_observed_optimum(rows), turning_bracket=item.get("turning_bracket"),
                  delta_h_reuse_env=(H_0 - env).tolist())
    if emp:
        target.update(P_star_log_error=math.log(scale / emp), P_star_log10_error=math.log10(scale / emp))
    elif lower:
        target.update(censored_consistent=bool(scale >= lower), censored_log_margin=math.log(scale / lower))
    return target, (normalized, phi)


def compare_capacity_surfaces(calibration, blind, *, clustered_hill=None, global_scale_prior=None,
                              empirical_global_curve=None):
    """Calibrate each surface on calibration ladders and score blind ladders out of sample.

    Blind ladders never enter a fit. Each is scored at the calibrated collapse ``(P*_pred, w)`` by its
    curve-shape error, its ``P*`` log-error when its own ladder resolves ``P*`` (right-censored
    consistency otherwise) and its selection regret at ``P*_pred``.
    """
    calibration, blind = list(calibration), list(blind)
    if empirical_global_curve is None and clustered_hill is not None:
        empirical_global_curve = clustered_hill.get("empirical_global_curve")
    if global_scale_prior is not None and empirical_global_curve is not None:
        raise ValueError("global_scale_prior and empirical_global_curve are mutually exclusive")
    if {r["dataset"] for r in calibration}.intersection(r["dataset"] for r in blind):
        raise ValueError("Blind dataset in calibration")
    if clustered_hill is not None:
        # Reuse only fits with the same singleton curve and eligible calibration ladders.
        eligible = _calibration_ladders(calibration)
        if (clustered_hill.get("datasets") != [item["dataset"] for item, _ in eligible]
                or clustered_hill.get("empirical_global_curve") != empirical_global_curve):
            clustered_hill = None
    results = {}
    for form in SURFACE_FORMS:
        if form == "clustered_hill" and clustered_hill is not None:
            # The collapse supplied the common width before any empirical knees were known.
            fit = clustered_hill
            by_name = {item["dataset"]: item for item in calibration}
            items = [by_name[name] for name in fit.get("datasets", ())]
            for kind in ("collapse", "joint"):
                if params := fit.get(kind, {}).get("params"):
                    scale, _ = _surface_scales(params, _surface_inputs(items, form),
                                               empirical_global_curve=empirical_global_curve)
                    fit[kind].update(_turning_metrics(items, scale, fit["P_min"]))
        else:
            fit = fit_continuous_capacity_surface(calibration, form=form, global_scale_prior=global_scale_prior,
                                                  empirical_global_curve=empirical_global_curve)
        results[form] = fit
        if fit["status"] != "ok":
            continue
        targets, actual, predicted = [], [], []
        for item in blind:
            target, (normalized, phi) = _score_blind_ladder(item, form, fit)
            targets.append(target)
            actual.extend(normalized)
            predicted.extend(phi)
        pooled = _curve_metrics(actual, predicted)
        metrics = dict(blind_targets=len(targets), blind_rungs=sum(len(t["P_total"]) for t in targets),
                       blind_r2_norm=pooled["r2"], blind_rmse_norm=pooled["rmse"], blind_mae_norm=pooled["mae"])
        for key, summarize in (("P_star_log_error", lambda v: np.mean(np.abs(v))), ("regret_bits_per_res", np.mean),
                               ("censored_log_margin", np.mean), ("shape_r2", np.mean)):
            values = [t[key] for t in targets if t[key] is not None]
            name = "mean_abs_" + key if key == "P_star_log_error" else "mean_" + key
            metrics["n_" + key] = len(values)
            metrics[name] = float(summarize(values)) if values else None
        censored = [t["censored_consistent"] for t in targets if t["censored_consistent"] is not None]
        metrics["censored_consistent_fraction"] = float(np.mean(censored)) if censored else None
        fit.update(blind=targets, metrics=metrics)
    return results


DEMAND_P_REF = 10_000_000.0
DEMAND_SURFACE_SCALES = ("P_0", "K_global_over_c", "C_ref_bits", "c_at_P_ref", "eta", "w")


def _demand_inputs(eligible):
    demand = np.array([item["K_cluster_true_bits"] for item, _ in eligible], float)
    saturation = np.array([item["saturation_true"] for item, _ in eligible], float)
    if np.any(~np.isfinite(demand) | (demand < 0)) or np.any(~np.isfinite(saturation) | (saturation < 0) | (saturation > 1)):
        raise ValueError("Expected nonnegative cluster demand and saturation in [0, 1]")
    return demand, saturation


def _pre_ignition_mask(eligible, demand, saturation):
    """Screen for a low plateau relative to the drop at analytical saturation."""
    active = (demand > 0) & np.array([item.get("n") != 1 for item, _ in eligible], dtype=bool)
    reference = active & (saturation >= 0.5)
    if not reference.any():
        return np.zeros(len(eligible), dtype=bool)
    # Estimate a full-saturation drop from the upper quartile, so the plateau
    # itself does not define ignition. Avoid dividing by small saturations.
    drops = np.empty(len(eligible))
    censored = np.zeros(len(eligible), dtype=bool)
    for i, (item, rows) in enumerate(eligible):
        _, x, env, sigma = _surface_rows(rows)
        drops[i] = env[0] - env.min()
        status = item.get("status")
        if not status and len(rows) >= 3:
            status = _tail_gate(x, env, sigma**-2, _token_parity(rows, item.get("D")))
        censored[i] = status in ("refused_unsaturated", "refused_bootstrap_censored")
    full_drop = np.quantile(drops[reference] / saturation[reference], 0.75)
    threshold = 0.5 * full_drop * saturation
    # Only call a twofold shortfall when the cutoff itself clears the common
    # drop floor. On a still-falling full spine the drop is only a lower bound.
    return active & ~censored & (threshold >= DROP_FLOOR) & (drops < threshold)


def _stalled_datasets(eligible):
    cohorts = defaultdict(list)
    for item, rows in eligible:
        cohorts[item.get("alpha")].append((item, rows))
    stalled = set()
    for cohort in cohorts.values():
        mask = _pre_ignition_mask(cohort, *_demand_inputs(cohort))
        stalled.update(item["dataset"] for (item, _), flag in zip(cohort, mask) if flag)
    return stalled


IGNITION_FIELDS = ("ignition_regime", "sub_ignition_reason", "n_eff_analytical", "n_eff_empirical",
                   "saturation_true", "saturation_empirical")


def annotate_ignition_regimes(records, hill_by_alpha):
    """Annotate synthetic cells in place after fitting the full depth sweep.

    The analytical test uses exact table information. Only an accepted cohort
    collapse supplies the second test, with its own fitted sharing exponent.
    """
    records = list(records)
    stalled = _stalled_datasets(_calibration_ladders(r for r in records if is_calibration_cell(r)))
    for row in records:
        n, m, alpha = row["n"], row["M"], row["alpha"]
        hill = hill_by_alpha.get(alpha) or hill_by_alpha.get(str(alpha))
        empirical_depth = empirical = None
        if hill:
            empirical_depth = float(effective_depth(n, m, hill["alpha"], n_50=hill["n_50"], k=hill["k"]))
            empirical = float(_hill_share(empirical_depth, hill["n_50"], hill["k"]))
        reason = None
        if n == 1:
            reason = "singleton"
        elif row["saturation_true"] < 0.5:
            reason = "below_analytical_n50"
        elif empirical is not None and empirical < 0.5:
            reason = "below_empirical_n50"
        elif row.get("dataset") in stalled:
            reason = "stalled_plateau"
        row.update(ignition_regime="sub_ignition" if reason else "post_ignition", sub_ignition_reason=reason,
                   n_eff_analytical=float(effective_depth(n, m, alpha)), n_eff_empirical=empirical_depth,
                   saturation_empirical=empirical)


def _regime_summary(rows):
    if any(r.get("ignition_regime") not in ("post_ignition", "sub_ignition") for r in rows):
        raise ValueError("Expected a known ignition regime for every cell")
    sub = [r for r in rows if r["ignition_regime"] == "sub_ignition"]
    return dict(n_post_ignition=len(rows) - len(sub), n_sub_ignition=len(sub),
                sub_ignition_by_reason=dict(Counter(r["sub_ignition_reason"] for r in sub)))


def fit_demand_capacity_surface(dataset_records, *, linear=False, post_ignition=False):
    """Fit post-ignition ladders when annotated, retaining a pooled diagnostic.

    For unannotated inputs, request the analytical and plateau checks with
    post_ignition=True. The default retains the historical plateau screen alone.
    """
    records = list(dataset_records)
    annotated = any("ignition_regime" in r for r in records)
    if post_ignition and not annotated:
        records = [r.copy() for r in records]
        annotate_ignition_regimes(records, {})
    eligible = _calibration_ladders(records)
    if not (annotated or post_ignition):
        excluded = sorted(_stalled_datasets(eligible))
        active = [(item, rows) for item, rows in eligible if item["dataset"] not in excluded]
        return dict(_fit_demand_ladders(active, linear), ignition_regime="all", excluded_pre_ignition=excluded)

    summary = _regime_summary([item for item, _ in eligible])
    active = [(item, rows) for item, rows in eligible if item["ignition_regime"] == "post_ignition"]
    excluded = sorted(item["dataset"] for item, _ in eligible if item["ignition_regime"] == "sub_ignition")
    result = _fit_demand_ladders(active, linear)
    pooled = _fit_demand_ladders(eligible, linear) if excluded else result
    diagnostic = dict(status=pooled["status"], n_datasets=len(eligible))
    for kind in ("collapse", "joint"):
        if kind in pooled:
            report = pooled[kind]
            diagnostic[kind] = dict(status=report["status"], eta=report.get("params", {}).get("eta"),
                                    r2_log_p_star=report.get("r2_log_p_star"), r2_norm=report.get("r2_norm"),
                                    pinned=report.get("pinned"))
    return dict(result, ignition_regime="post_ignition", **summary, sub_ignition_datasets=excluded,
                excluded_pre_ignition=excluded, all_cells=diagnostic)


def _fit_demand_ladders(eligible, linear):
    """Fit eligible rungs to the canonical saturation curve driven by analytical cluster demand.

    ``P* = P_0 + P_ref (K_cluster_true / C_ref_bits)^(1/eta)`` inverts
    ``K_pred(P) = C_ref_bits (max(P - P_0, 0) / P_ref)^eta``. Here ``eta`` denotes the dimensionless
    capacity exponent. Only the linear model has a constant capacity in bits per parameter. The collapse
    fit concentrates each cell's ``(L_0, L_inf)`` out by WLS. The joint fit predicts the floor from the
    cell's analytical saturation ``s = K_cluster_true / K_cluster_prior`` as ``L_inf = L_unsaturated - g_cluster s``
    and keeps only ``L_0`` free. Pool seed variance only within the selected cells.
    """
    demand, saturation = _demand_inputs(eligible)
    names = [item["dataset"] for item, _ in eligible]
    result = dict(linear=linear, datasets=names)
    if len(names) < 3:
        return dict(result, status="refused_insufficient_data")
    variance = _seed_variance(rows for _, rows in eligible)
    index, x, y, sigma, anchor, p_min = _stack_ladders(eligible, variance)
    spec = dict(P_0=(max(2 * p_min, MIN_GLOBAL_SCALE), MIN_GLOBAL_SCALE, 1e10),
                C_ref_bits=(0.1 * DEMAND_P_REF, 1e-6 * DEMAND_P_REF, 1e6 * DEMAND_P_REF), w=(0.5, 0.03, 5))
    if not linear:
        spec["eta"] = (1, 0.2, 5)
    floor = dict(L_unsaturated=(4, 0.01, H_0 + 0.5), g_cluster=(1, 1e-6, H_0))
    if len(x) < len(spec) + len(names) + max(len(names), len(floor)) + 1:
        return dict(result, status="refused_insufficient_data")

    def fit(joint, warm=None):
        parameters = {**spec, **floor} if joint else spec
        initial, lower, upper = np.log(list(parameters.values())).T

        def solve(theta):
            params = dict(zip(parameters, np.exp(theta).tolist()))
            scale = params["P_0"] + DEMAND_P_REF * (demand / params["C_ref_bits"]) ** (1 / params.get("eta", 1))
            phi = _phi(x, scale[index], params["w"], anchor)
            floors = params["L_unsaturated"] - params["g_cluster"] * saturation if joint else None
            top, floors = _profile_endpoints(phi, y, sigma, index, floors)
            return (floors[index] + (top - floors)[index] * phi - y) / sigma, params, scale, phi, top, floors

        starts = [np.log([warm[k] for k in parameters])] if warm else []
        for c in (0.01, 0.1, 1, 10):
            start = dict(zip(parameters, initial), C_ref_bits=math.log(c * DEMAND_P_REF))
            starts.append(list(start.values()))
        candidates = []
        for start in starts:
            found = least_squares(lambda z: solve(z)[0], np.clip(start, lower, upper), bounds=(lower, upper),
                                  x_scale="jac", max_nfev=1500)
            if found.success:
                candidates.append(found)
                if found.cost < 1e-12:
                    break
        if not candidates:
            return dict(status="refused_fit_failed")
        best = min(candidates, key=lambda r: r.cost)
        residual, params, scale, phi, top, floors = solve(best.x)
        singular = np.linalg.svd(best.jac, compute_uv=False)
        # Profiled loss levels spend one or two degrees of freedom per cell. Inflate for excess residual variance.
        dof = len(x) - len(parameters) - len(names) * (1 if joint else 2)
        chi2 = float(residual @ residual)
        identified = dof > 0 and singular[-1] > singular[0] * 1e-8
        at_bound = [name for name, hit in zip(parameters, _bound_mask(best, (lower, upper))) if hit]
        params.update(K_global_over_c=params["P_0"], P_ref=DEMAND_P_REF, c_at_P_ref=params["C_ref_bits"] / DEMAND_P_REF)
        if linear:
            params.update(eta=1.0, c=params["c_at_P_ref"])
        report = dict(status="ok" if identified else "refused_unidentified",
                      params=params,
                      at_bound=at_bound, pinned=bool(at_bound), **_curve_metrics(y, y + residual * sigma),
                      **_surface_metrics(eligible, scale, p_min, phi),
                      chi2=chi2, dof=dof, P_star=dict(zip(names, scale.tolist())),
                      L_0=dict(zip(names, top.tolist())), L_inf=dict(zip(names, floors.tolist())))
        if identified:
            se = np.linalg.norm(np.linalg.pinv(best.jac), axis=1) * math.sqrt(max(1.0, chi2 / dof))
            intervals = np.exp(np.clip(best.x + np.outer([-1.96, 1.96], se), lower, upper))
            report["uncertainty"] = {
                name: dict(se=float(params[name] * error), ci95=interval.tolist())
                for name, error, interval in zip(parameters, se, intervals.T) if name in DEMAND_SURFACE_SCALES
            }
            uncertainty = report["uncertainty"]
            uncertainty["K_global_over_c"] = uncertainty["P_0"]
            capacity = uncertainty["C_ref_bits"]
            uncertainty["c_at_P_ref"] = dict(se=capacity["se"] / DEMAND_P_REF,
                                              ci95=[v / DEMAND_P_REF for v in capacity["ci95"]])
            if linear:
                uncertainty["c"] = uncertainty["c_at_P_ref"]
        return report

    collapse = fit(False)
    joint = fit(True, {**{k: v[0] for k, v in floor.items()}, **collapse["params"]} if "params" in collapse else None)
    return dict(result, status=collapse["status"], n_rungs=len(x), P_min=p_min, sigma_seed=math.sqrt(variance),
                collapse=collapse, joint=joint)


def compare_demand_capacity_surfaces(dataset_records, *, post_ignition=False):
    """Fit the free and linear demand surfaces and test capacity-scaling linearity ``eta = 1``."""
    records = list(dataset_records)
    free = fit_demand_capacity_surface(records, post_ignition=post_ignition)
    linear = fit_demand_capacity_surface(records, linear=True, post_ignition=post_ignition)
    tests = {}
    for kind in ("collapse", "joint"):
        report, nested = free.get(kind, {}), linear.get(kind, {})
        if report.get("status") != "ok" or nested.get("status") != "ok":
            continue
        uncertainty = (report.get("uncertainty") or {}).get("eta") or {}
        se = uncertainty.get("se")
        if se is None or se <= 0 or not math.isfinite(se):
            continue
        eta = report["params"]["eta"]
        low, high = uncertainty["ci95"]
        # Match the log-scale Wald interval used for the same hypothesis.
        z = math.log(eta) * eta / se
        tests[kind] = dict(eta=eta, eta_se=se, eta_ci95=[low, high], z_linear=z, p_linear=float(2 * norm.sf(abs(z))),
                           linear_within_ci95=bool(low <= 1 <= high),
                           rmse_free=report["rmse"], rmse_linear=nested["rmse"],
                           chi2_free=report["chi2"], chi2_linear=nested["chi2"])
    return dict(free=free, linear=linear, eta_test=tests)


def summarize_supply_measurement(supply_dir):
    """Summarize recorded plateau decisions with at least 1.5 times the measured capacity in data."""
    groups = {}
    for path in sorted(Path(supply_dir).glob("supply_c_inf_*.json")):
        row = read_sealed_json(path) if path.with_suffix(".json.sha256").exists() else json.loads(path.read_text())
        capacity = float(row["c_inf"]) if row.get("c_inf") is not None else None
        ceiling = row.get("D_H0_over_P")
        if ceiling is None and row.get("D") and row.get("H_0") and row.get("P"):
            ceiling = row["D"] * row["H_0"] / row["P"]
        if ((capacity is not None and not 0 <= capacity < math.inf)
                or (ceiling is not None and not 0 <= ceiling < math.inf)):
            raise ValueError(f"Invalid supply measurement in {path.name}")
        reasons = []
        if row.get("converged_plateau") is not True or row.get("plateau") is False:
            reasons.append("budget_unconverged")
        if row.get("headroom_verified") is False or (
                ceiling is not None and capacity is not None and ceiling < 1.5 * capacity):
            reasons.append("data_starved")
        elif ceiling is None and row.get("headroom_verified") is not True:
            reasons.append("unknown_headroom")
        if capacity is None and not reasons:
            raise ValueError(f"Missing converged capacity in {path.name}")
        group = groups.setdefault(row["objective"], dict(converged_rungs=[], filtered_rungs=[]))
        rung = dict(source=path.name, n_layers=row.get("n_layers"), P=row.get("P"), c_inf=capacity,
                    D_H0_over_P=ceiling)
        if reasons:
            group["filtered_rungs"].append(dict(rung, exclusion_reasons=reasons))
        else:
            group["converged_rungs"].append(rung)
    if not groups:
        raise ValueError("No supply measurements found")
    for group in groups.values():
        values = [r["c_inf"] for r in group["converged_rungs"]]
        group["canonical_c_inf"] = dict(median=float(np.median(values)) if values else None,
                                        mean=float(np.mean(values)) if values else None)
    return dict(by_objective=groups)
