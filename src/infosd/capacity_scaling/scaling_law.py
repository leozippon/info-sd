"""Calibration-gated saturation inference, whole-curve capacity surfaces and log-scale extrapolation."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import norm, spearmanr

from .data import H_0

EPSILONS = (0.005, 0.01, 0.015, 0.02)
ALPHA_BOUNDS = (0.02, 1.0)
KNEE_WIDTH_MAX = 4.0


def aggregate_multiseed_rungs(rung_records):
    """Combine calibrated runs without treating folds from one seed as independent runs."""
    groups = {}
    for row in rung_records:
        if row.get("calibration_status", row.get("status", "ok")) != "ok" or row.get("L_H_cal") is None:
            continue
        ladder = (row.get("dataset"), row.get("arch"), row.get("objective"))
        rung = row.get("rung", row["P_total"])
        seed = row.get("seed", row.get("config", {}).get("seed", 0))
        by_seed = groups.setdefault(ladder, {}).setdefault(rung, {})
        if seed in by_seed or any(r["P_total"] != row["P_total"] for r in by_seed.values()):
            raise ValueError("Duplicate seed or inconsistent parameter count for rung")
        by_seed[seed] = row
    result = [r for ladder in groups.values() for r in _aggregate_ladder(ladder.values())]
    return sorted(result, key=lambda row: row["P_total"])


def _aggregate_ladder(rungs):
    raw = [r for r in rungs if all("n_seeds" not in row for row in r.values())]
    seeds = sorted({seed for r in raw for seed in r})
    offsets = {}
    if len(seeds) > 1 and any(len(r) < len(seeds) for r in raw):
        shared = np.array([[r[s]["L_H_cal"] for s in seeds] for r in raw if len(r) == len(seeds)])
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
        for key in ("D", "L_H_cal", "L_F_cal", "L_T", "L_H", "L_F", "delta_h_global",
                    "delta_h_cluster", "delta_h_reuse", "delta_h_instance"):
            if k > 1 and all(r.get(key) is not None for r in rows):
                merged[key] = float(np.mean([r[key] for r in rows]))
        if k > 1:
            within = np.array([r.get("SE_3", r.get("SE")) for r in rows], float)
            if not np.isfinite(within).all() or np.any(within < 0):
                raise ValueError("Invalid within-seed SE")
            between = np.var([r["L_H_cal"] for r in rows], ddof=1)
            merged["SEM"] = math.sqrt(between / k)
            merged["SE_3"] = math.sqrt((between + np.mean(within**2)) / k)
        if offsets and k < len(seeds):
            shift = float(np.mean([offsets[s] for s in by_seed]))
            merged["L_H_cal"] -= shift
            for key in ("delta_h_cluster", "delta_h_reuse"):
                if key in merged:
                    merged[key] += shift
            if merged.get("delta_h_instance") is not None and merged.get("L_T") is not None:
                merged["delta_h_instance"] = max(0.0, merged["L_H_cal"] - merged["L_T"])
        yield merged


def _eligible(records):
    rows = aggregate_multiseed_rungs(records)
    if any(r["P_total"] <= 0 for r in rows) or len({r["P_total"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct positive parameter counts")
    return rows


def _pinned(fit, bounds, indices=None, *, alpha_index=None):
    lower, upper = map(np.asarray, bounds)
    pinned = (fit.active_mask != 0) | (np.minimum(fit.x - lower, upper - fit.x) <= 1e-5)
    # Independent clusters can attain the physical ceiling exactly.
    if alpha_index is not None and upper[alpha_index] - fit.x[alpha_index] <= 1e-5:
        pinned[alpha_index] = False
    if indices is not None:
        pinned = pinned[list(indices)]
    return bool(np.any(pinned))


def _suppress_overcapacity_rebound(y, sigma):
    """Keep significant post-minimum rebounds from lifting the attainable loss."""
    y_env, sigma_env = y.copy(), sigma.copy()
    # A later improvement must not reinstate an earlier significant rebound.
    best = 0
    for j in range(1, len(y)):
        if y[j] < y[best]:
            best = j
        elif y[j] - y[best] > max(2.0 * math.hypot(sigma[best], sigma[j]), 0.008):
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


def _curve(x, params):
    level, b, center, tau = params
    return level + b * tau * np.logaddexp(0.0, (center - x) / tau)


def _log_scale(params, eps):
    _, b, center, tau = params
    t = eps / (b * tau)
    return center - tau * (t + math.log(-math.expm1(-t)))


def _tail_gate(x, y, weights, parity=None):
    iso = _pav(y, weights)
    gain = H_0 - iso
    if gain[-1] < 0.03 - 1e-12:
        return "refused_no_signal"
    if gain[-1] - gain[0] < 0.02:
        return "saturated_below_grid"
    span = np.flatnonzero(x[-1] - x >= math.log(2) - 1e-12)
    if not len(span):
        return "refused_unsaturated"
    i = span[-1]
    tail = (gain[-1] - gain[i]) / (x[-1] - x[i])
    peak = np.max((gain[2:] - gain[:-2]) / (x[2:] - x[:-2]))
    if tail > 0.015 and tail / max(peak, 1e-6) > 0.15:
        # Only a slow, statistically unresolved last doubling entirely beyond
        # token parity can be attributed to interpolation drift.
        if (parity is not None and x[-3] > parity and x[i] >= parity and tail < 0.5 * peak
                and gain[-1] - gain[i] <= 2 * math.sqrt(1 / weights[i] + 1 / weights[-1])):
            return "check_drift"
        return "refused_unsaturated"


def _drift_curve(x, params, excess):
    level, b, center, drift = params
    return level + b * np.maximum(center - x, 0) - drift * excess


def _fit_drift_knee(x, y, sigma, excess, initial=None):
    """Separate a sharp capacity knee from a slower trend in log(P/D) above parity.

    The sharp hinge has no free width. Drift is zero at and below token parity,
    so the fitted level is the undrifted knee plateau.
    """
    def residual(theta):
        return (_drift_curve(x, theta, excess) - y) / sigma

    def jacobian(theta):
        _, b, center, _ = theta
        return np.column_stack((np.ones_like(x), np.maximum(center - x, 0), b * (x < center), -excess)) / sigma[:, None]

    bounds = ([0, 0, x[1], 0], [H_0 + 0.5, 5, x[-2], 5])
    if initial is None:
        starts = []
        for center in x[1:-2]:
            level_start = float(np.interp(center, x, y))
            b_start = max(0.001, (y[0] - level_start) / (center - x[0]))
            starts.append([level_start, b_start, center, 0.01])
    else:
        starts = [initial]
    fits = (least_squares(residual, np.clip(start, *bounds), jac=jacobian, bounds=bounds)
            for start in starts)
    fit = min((f for f in fits if f.success), key=lambda f: f.cost, default=None)
    if fit is None or np.linalg.matrix_rank(fit.jac) < 4:
        return "refused_unidentified", None
    _, b, center, drift = fit.x
    if drift >= b or center >= x[-2] - 1e-5:
        return "refused_unsaturated", None
    if b * (center - x[0]) < 0.02:
        return "saturated_below_grid", None
    return "ok", fit.x


def _fit_curve(x, y_env, sigma_env, initial=None):
    plateau = float(np.min(y_env[-3:]))
    bounds = (
        [max(0.0, plateau - 0.15), 1e-5, x[0] - 3.0, 0.02],
        [min(H_0 + 0.5, float(y_env[-1]) + 0.15), 5.0, x[-1] + 3.0, KNEE_WIDTH_MAX],
    )

    def residual(params):
        return (_curve(x, params) - y_env) / sigma_env

    def jacobian(params):
        _, b, center, tau = params
        u = (center - x) / tau
        p, sp = expit(u), np.logaddexp(0.0, u)
        return np.column_stack((np.ones_like(x), tau * sp, b * p, b * (sp - p * u))) / sigma_env[:, None]

    def identified(fit):
        # A sharp hinge can identify its level, slope and knee even when
        # no observed rung resolves its transition width.
        if fit.x[3] <= 0.10 and x[0] < fit.x[2] < x[-1]:
            return np.linalg.matrix_rank(fit.jac[:, :3]) == 3
        return np.linalg.matrix_rank(fit.jac) == 4

    grid_starts = [
        (
            np.clip(plateau, bounds[0][0], bounds[1][0]),
            np.clip((y_env[0] - plateau) / max(center - x[0], 1e-3), 0.001, 4.0),
            center,
            tau,
        )
        for center in np.quantile(x, [0.3, 0.6, 0.85])
        for tau in (0.35, 1.5)
    ]
    if initial is not None:
        initial = np.clip(initial, *bounds)
        first = least_squares(residual, initial, jac=jacobian, method="trf", bounds=bounds)
        if first.success and not _pinned(first, bounds, indices=(1, 2)) and identified(first):
            return "ok", first.x
    fits = (
        least_squares(residual, start, jac=jacobian, method="trf", bounds=bounds) for start in grid_starts
    )
    best = min((f for f in fits if f.success), key=lambda f: f.cost, default=None)
    if best is None:
        return "refused_fit_failed", None
    if _pinned(best, bounds, indices=(1, 2)):
        return "refused_bound_pinned", None
    if not identified(best):
        return "refused_unidentified", None
    return "ok", best.x


def _curve_metrics(actual, predicted):
    """Score predictions against measured losses in bits per residue."""
    if predicted is None or not len(actual):
        return dict(r2=None, rmse=None, mae=None)
    residual = np.subtract(actual, predicted)
    mse = float(np.mean(residual**2))
    return dict(r2=float(1 - mse / np.var(actual)) if np.ptp(actual) else None,
                rmse=math.sqrt(mse), mae=float(np.mean(np.abs(residual))))


def _observed_optimum(rows):
    intervals = optimal_intervals(rows)
    low = high = None
    if intervals:
        best = min(rows, key=lambda r: r["L_H_cal"])["P_total"]
        # Keep disconnected near-optimal regions separate across a rebound.
        low, high = next(interval for interval in intervals if interval[0] <= best <= interval[1])
    return dict(optimal_intervals=intervals, P_opt_low=low, P_opt_high=high)


def estimate_saturation_scale(rung_records, *, min_rungs=8, bootstrap_draws=400, seed=0):
    rows = _eligible(rung_records)
    result = dict(
        n_rungs=len(rows),
        P_total=[r["P_total"] for r in rows],
        L_H_cal_hat=None,
        **_curve_metrics([], None),
        **_observed_optimum(rows),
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
        L_inf=None,
        b=None,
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
    result.update({"P_iso_0.01": None, "P_iso_0.02": None})
    result.update({f"P_sat_{eps}": None for eps in EPSILONS})
    if len(rows) < max(4, min_rungs):
        return dict(result, status="refused_insufficient_rungs")
    top = rows[-1]["P_total"]
    x = np.log([r["P_total"] for r in rows])
    y_raw = np.array([r["L_H_cal"] for r in rows])
    # Only a wholly single-seed ladder has comparable paired fold measurements.
    if all(r["n_seeds"] == 1 and r["seeds"] == rows[0]["seeds"]
           and len(r.get("selected_folds") or ()) == 3 for r in rows):
        fmat = np.array([[f["L_H_test_cal"] for f in r["selected_folds"]] for r in rows], dtype=float)
        centered = fmat - fmat.mean(axis=0, keepdims=True) + fmat.mean()
        se = centered.std(axis=1, ddof=1) / math.sqrt(3)
    else:
        se = np.array([r.get("SE_3", r.get("SE")) for r in rows], float)
    if not np.all(np.isfinite(y_raw + se)) or np.any(se < 0):
        raise ValueError("Invalid rung measurements")
    sigma = np.hypot(se, 0.001)
    y_env, sigma_env = _suppress_overcapacity_rebound(y_raw, sigma)
    weights_env = 1.0 / sigma_env**2
    iso = _pav(y_env, weights_env)
    parity = math.log(np.median([r["D"] for r in rows])) if all(r.get("D") for r in rows) else None
    gate = _tail_gate(x, y_env, weights_env, parity)
    if gate in ("refused_no_signal", "refused_unsaturated"):
        return dict(result, status=gate, P_sat_lower_bound=top if gate == "refused_unsaturated" else None)
    for eps in (0.01, 0.02):
        result[f"P_iso_{eps}"] = math.exp(np.interp(-iso[-1] - eps, -iso, x))
    result["delta_h_reuse_max"] = float(H_0 - iso[-1])
    if rows[-1].get("L_F_cal") is not None:
        result["delta_h_cluster_at_max"] = float(rows[-1]["L_F_cal"] - iso[-1])
    if gate == "saturated_below_grid":
        result["P_iso_0.01"] = rows[0]["P_total"]
        return dict(result, status=gate, P_sat_upper_bound=rows[0]["P_total"])
    status, params = (gate, None) if gate else _fit_curve(x, y_env, sigma_env)
    excess = None
    # A soft hinge at maximum width can absorb a whole second slope.
    width_pinned = status == "ok" and params[3] >= KNEE_WIDTH_MAX - 1e-5
    if parity is not None and x[-3] > parity and (width_pinned or status in ("check_drift", "refused_bound_pinned")):
        drift_excess = np.maximum(x, parity) - parity
        drift_status, drift_params = _fit_drift_knee(x, y_env, sigma_env, drift_excess)
        if status != "ok" or drift_status == "ok":
            excess, status, params = drift_excess, drift_status, drift_params
        if status == "saturated_below_grid":
            return dict(result, status=status, P_sat_upper_bound=rows[0]["P_total"])
    if status == "refused_unsaturated" or (status == "ok" and params[2] > x[-1]):
        return dict(result, status="refused_unsaturated", P_sat_lower_bound=top)
    if status != "ok":
        return dict(result, status=status)
    if excess is None:
        level, b, center, tau = params.tolist()
        fitted = _curve(x, params)
    else:
        level, b, center, drift = params.tolist()
        tau = 0.0
        fitted = _drift_curve(x, params, excess)
        result["overcapacity_drift"] = drift
    if bootstrap_draws:
        rng = np.random.default_rng(seed)
        logs = []
        above_ladder = 0
        for _ in range(bootstrap_draws):
            sample = fitted + (y_env - fitted) * rng.choice([-1.0, 1.0], len(x))
            sample, draw_sigma = _suppress_overcapacity_rebound(sample, sigma_env)
            if excess is None:
                draw_gate = _tail_gate(x, sample, 1.0 / draw_sigma**2, parity)
                if draw_gate and draw_gate != "check_drift":
                    above_ladder += int(draw_gate == "refused_unsaturated")
                    continue
                status, draw = _fit_curve(x, sample, draw_sigma, initial=params)
            else:
                # Re-estimate both slopes. A noisy last difference alone cannot
                # censor a draw with a resolved break and a slower residual slope.
                status, draw = _fit_drift_knee(x, sample, draw_sigma, excess, initial=params)
                above_ladder += int(status == "refused_unsaturated")
            if status == "ok":
                value = draw[2]
                # Retain fitted values beyond the ladder in the uncertainty
                # interval when the overall censoring gate permits inference.
                above_ladder += int(value > x[-1])
                logs.append(value)
        result["censored_fraction"] = above_ladder / bootstrap_draws
        if result["censored_fraction"] > 0.25:
            return dict(result, status="refused_bootstrap_censored", P_sat_lower_bound=top)
        if len(logs) < max(20, int(0.4 * bootstrap_draws)):
            return dict(result, status="refused_insufficient_bootstrap")
        result["ci_lo"], result["ci_hi"] = np.exp(np.quantile(logs, [0.025, 0.975])).tolist()
        q84, q16 = np.quantile(logs, [0.84134475, 0.15865525])
        result["se_ln_p_sat"] = float(max(1e-6, 0.5 * (q84 - q16)))
    knee = math.exp(center)
    ln_iso = math.log(result["P_iso_0.01"])
    regret = y_raw - level
    for eps in EPSILONS:
        crossing = _log_scale(params, eps) if tau else center - eps / b
        result[f"P_sat_{eps}"] = math.exp(crossing)
    return dict(
        result,
        status="ok",
        P_knee=knee,
        P_sat=knee,
        turning_bracket=[min(0.45 * knee, result["ci_lo"] or knee), max(2.2 * knee, result["ci_hi"] or knee)],
        L_inf=level,
        b=b,
        x_0=center,
        tau_s=tau,
        P_slope=math.exp(center + tau * math.log(b / 0.015 - 1)) if b > 0.015 and tau else None,
        isotonic_consistent=bool(abs(math.log(result["P_sat_0.01"]) - ln_iso) <= np.diff(x).max()),
        predictions=fitted.tolist(),
        L_H_cal_hat=fitted.tolist(),
        **_curve_metrics(y_raw, fitted),
        P_star_low=result["P_sat_0.02"],
        P_star_high=result["P_sat_0.005"],
        regret=regret.tolist(),
        rho_cluster=(regret / max(1e-4, rows[-1]["L_F_cal"] - level)).tolist()
        if rows[-1].get("L_F_cal") is not None else None,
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


GAMMA_MAX = 16.0


def _hill_share(n, n_half, gamma):
    """Depth saturation ``(n-1)^g / ((n-1)^g + (n_half-1)^g)`` in a form that cannot overflow. Zero at ``n <= 1``."""
    n = np.asarray(n, float)
    share = expit(gamma * (np.log(np.maximum(n - 1, 1e-300)) - math.log(n_half - 1)))
    return np.where(n <= 1, 0.0, share)


def _prediction(params, form, inputs):
    if form == "passive":
        return params["P_global"] + params["B"] * inputs ** params["beta"]
    n, freq = inputs
    if form == "hill":
        s = _hill_share(n, params["n_half"], params["gamma"])
    else:
        s = np.log(n) / (np.log(n) + params["kappa"])
    return float(params["P_global"] + params["A_coeff"] * (freq @ s) ** params["alpha"])


def _fit_scale_parameters(residual, starts, bounds):
    # Resolve shallow optima tightly enough to distinguish an active bound
    # from an interior solution before reporting parameter uncertainty.
    fits = (least_squares(residual, start, bounds=bounds, ftol=1e-11, xtol=1e-11, max_nfev=1500)
            for start in starts)
    return min((f for f in fits if f.success), key=lambda f: f.cost, default=None)


def _fit_law(items, form):
    if len({r.get("arch") for r in items}) > 1 or len({r.get("objective") for r in items}) > 1:
        raise ValueError("Fit one architecture and objective at a time")
    names = {
        "hill": ("P_global", "A_coeff", "alpha", "gamma", "n_half"),
        "logarithmic": ("P_global", "A_coeff", "alpha", "kappa"),
        "passive": ("P_global", "B", "beta"),
    }[form]
    empty = dict(saturation_form=form, parameters=None, predictions=None, **dict.fromkeys(names))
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
        "beta": (0.02, 1.25),
        "gamma": (0.02, GAMMA_MAX),
        "n_half": (1.001, 1e6),
        "kappa": (0.001, 1e4),
    }
    bounds = np.log([limits[k] for k in names]).T

    def unpack(theta):
        return dict(zip(names, np.exp(theta).tolist()))

    def residual(theta):
        p = unpack(theta)
        return (np.log([_prediction(p, form, data) for data in inputs]) - y) / sigma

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
                kappa=depth / 8,
            )
            starts.append(np.clip(np.log([start[k] for k in names]), *bounds))
    fit = _fit_scale_parameters(residual, starts, bounds)
    if fit is None:
        return dict(empty, status="refused_fit_failed")
    pinned = _pinned(fit, bounds, alpha_index=names.index("alpha") if "alpha" in names else None)
    if (pinned and form == "passive") or np.linalg.matrix_rank(fit.jac) < len(names):
        return dict(empty, status="refused_bound_pinned" if pinned else "refused_unidentified")
    params = unpack(fit.x)
    predictions = [_prediction(params, form, data) for data in inputs]
    uncertainty = _law_uncertainty(fit, bounds, names)
    return dict(
        uncertainty=uncertainty,
        **(_alpha_stats(params["alpha"], uncertainty) if "alpha" in params else {}),
        r2_log=_r2(y, np.log(predictions), sigma),
        rmse_log=float(np.sqrt(np.mean((y - np.log(predictions))**2))),
        status="refused_bound_pinned" if pinned else "ok",
        saturation_form=form,
        parameters=params,
        **params,
        predictions=predictions,
        weighted_log_error=2 * float(fit.cost),
    )


def fit_clustered_scaling_law(calibration_items, saturation_form="hill"):
    if saturation_form not in ("hill", "logarithmic"):
        raise ValueError("Unknown saturation form")
    return _fit_law(calibration_items, saturation_form)


def fit_passive_scaling_law(calibration_items):
    return _fit_law(calibration_items, "passive")


def predict_blind_p_sat(fit_result, cluster_counts):
    if fit_result["status"] != "ok":
        return None
    form = fit_result["saturation_form"]
    inputs = cluster_counts if form == "passive" else cluster_histogram(cluster_counts)
    return _prediction(fit_result["parameters"], form, inputs)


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
                  P_2=(total - active).tolist())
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
    if loss[-1] > target:
        return dict(report, status="censored", c2_over_c1_upper_bound=float((p_star - p_1) / (total[-1] - p_1)))
    hit = int(np.argmax(loss <= target))
    weight = (loss[hit - 1] - target) / (loss[hit - 1] - loss[hit])
    crossing = math.exp(math.log(total[hit - 1]) + weight * math.log(total[hit] / total[hit - 1]))
    return dict(report, status="ok", P_2_star=crossing - p_1, c2_over_c1=float((p_star - p_1) / (crossing - p_1)))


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


def _measurements(rows):
    p = np.asarray([r["P_sat"] for r in rows], dtype=float)
    se = np.asarray([r["se_ln_p_sat"] for r in rows], dtype=float)
    if not np.isfinite(p + se).all() or np.any(p <= 0) or np.any(se < 0):
        raise ValueError("Invalid saturation scale or log SE")
    return p, np.maximum(se, 1e-6)


def _fit_slice(rows, axis, p_global_fixed=None):
    inter = axis == "M"
    rows = [r for r in rows if r.get("status", "ok") == "ok" and r.get("P_sat") is not None]
    fixed = "n" if inter else "M"
    if len({r.get(fixed) for r in rows}) > 1:
        raise ValueError(f"Expected fixed {fixed}")
    x = np.array([r[axis] for r in rows], dtype=float)
    if np.any(x < 1) or not np.isfinite(x).all():
        raise ValueError("Invalid slice coordinates")
    if len(np.unique(x)) < 4:
        return dict(status="refused_insufficient_data", predictions=None)
    p, sigma = _measurements(rows)
    y = np.log(p)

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
        bounds = [(-50, 50), (math.log(0.02), math.log(GAMMA_MAX)), (-7, math.log(1e6))]
        starts = [[y.max(), 0, math.log(h)] for h in (1, 16, 128)]
    if p_global_fixed is None:
        bounds.append((0 if inter else 1e-10, np.inf))
        for start in starts:
            start.append(0.8)
    limits = np.asarray(bounds).T
    fit = _fit_scale_parameters(residual, starts, limits)
    if fit is None:
        return dict(status="refused_fit_failed")
    pinned = _pinned(fit, limits, (0, 1) if inter else None, alpha_index=1 if inter else None)
    if np.linalg.matrix_rank(fit.jac) < len(fit.x):
        return dict(status="refused_unidentified")
    predicted, params = unpack(fit.x)
    names = ("B", "alpha", "P_0") if inter else ("C", "gamma", "n_half", "P_base")
    uncertainty = _law_uncertainty(fit, limits, names[:len(fit.x)], p.min())
    if inter:
        params.update(_alpha_stats(math.exp(fit.x[1]), uncertainty))
        shifted = p - params["P_0"]
        params["ols_slope_shifted"] = (
            float(np.polyfit(np.log(x), np.log(shifted), 1)[0]) if np.all(shifted > 0) else None
        )
        params["ols_slope_raw"] = float(np.polyfit(np.log(x), y, 1)[0])
    return dict(
        status="refused_bound_pinned" if pinned else "ok",
        uncertainty=uncertainty,
        **params,
        r2_log=_r2(y, np.log(predicted), sigma),
        rmse_log=float(np.sqrt(np.mean((y - np.log(predicted))**2))),
        predictions=predicted.tolist(),
        **{axis: x.tolist()},
    )


def fit_inter_cluster_slice_power_law(rows, *, p_global_fixed=None):
    """Fit a fixed-depth offset power law and report shifted and raw OLS slopes."""
    if p_global_fixed is not None and not 0 <= p_global_fixed < math.inf:
        raise ValueError("Invalid fixed global scale")
    return _fit_slice(rows, "M", p_global_fixed)


def fit_intra_cluster_slice_hill(rows):
    """Fit the Hill curve with zero cluster contribution at depth one."""
    return _fit_slice(rows, "n")


def _tracking_stats(rows):
    result = dict(n_cells=len(rows), status="refused_insufficient_data")
    if not rows:
        return result
    p, sigma = _measurements(rows)
    k = np.array([r["K_reuse_true_bits"] for r in rows], dtype=float)
    if not np.isfinite(k).all() or np.any(k <= 0):
        raise ValueError("Expected positive finite reusable demand")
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


def evaluate_synthetic_mdl_tracking(rows, true_demand_by_cell):
    """Match accepted measurements to analytical cells keyed by (alpha, M, n)."""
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
        matched.append(point)
        group[alpha] = point
    alphas = (0.5, 0.7, 1.0)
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
                P_ratio=p[2] / p[0],
                K_ratio=k[2] / k[0],
            )
        )
    return dict(
        global_fit=_tracking_stats(matched),
        by_alpha={str(a): _tracking_stats([r for r in matched if r["alpha"] == a]) for a in alphas},
        cells=matched,
        missing_truth=missing,
        triplet_alphas=list(alphas),
        triplets=triplets,
        n_triplets=len(triplets),
        monotonic_fraction=sum(t["strict_monotonic"] for t in triplets) / len(triplets)
        if triplets
        else None,
    )


SURFACE_FORMS = ("clustered_hill", "token_1d")
P_MIN = 1e4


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


def _surface_scales(params, inputs):
    """Only the null model consumes a token count."""
    if "B" in params:
        scale = params["P_global"] + params["B"] * inputs ** params["beta"]
        if "c_0" not in params:
            return scale, None
        z = np.log(inputs)
        return scale, params["c_0"] - params["c_1"] * z / (1 + z / params["log_D_0"])
    n, freq = inputs
    share = _hill_share(n, params["n_half"], params["gamma"])
    effective = freq @ share
    scale = params["P_global"] + params["A"] * effective ** params["alpha"]
    if "M_0" not in params:
        return scale, None
    # Both natural studies sample eligible H families uniformly. The training histogram
    # only proxies eligibility. Singletons carry no directly identifiable cluster gain.
    evaluable = freq[:, n > 1].sum(axis=1)
    mean_share = np.divide(effective, evaluable, out=np.zeros_like(effective), where=evaluable > 0)
    # Cross-family matches depend on pairs of effective families. Bound their gain
    # separately from the global width correction and the within-family gain.
    coverage = (effective / params["M_0"]) ** 2
    level = (params["L_global_inf"] + params["g_M"] / (1 + _training_breadth(n, freq) / params["M_0"])
             - params["g_cluster"] * mean_share - params["g_remote"] * coverage / (1 + coverage))
    return scale, np.clip(level, 0, params["L_0"])


def _phi(log_p, scale, tau, kappa=1.0):
    """Remaining loss fraction. Curvature of the acquired gain is independent of knee width."""
    log_scale = np.log(scale)
    phi = np.logaddexp(0, (log_scale - log_p) / tau) / np.logaddexp(0, (log_scale - math.log(P_MIN)) / tau)
    if kappa == 1:
        return phi
    with np.errstate(divide="ignore"):
        return -np.expm1(kappa * np.log1p(-np.minimum(phi, 1)))


def _seed_variance(ladders):
    """Typical single-run variance across replicated calibration rungs, robust to very small families."""
    estimates = [r["n_seeds"] * r["SEM"] ** 2 for rows in ladders for r in rows if r.get("SEM") is not None]
    return float(np.median(estimates)) if estimates else 0.0


def _surface_rows(rows, seed_variance=0.0):
    if not rows:
        raise ValueError("No calibrated rungs")
    raw = np.array([r["L_H_cal"] for r in rows], float)
    se = np.array([r.get("SE_3", r.get("SE")) for r in rows], float)
    x = np.log([r["P_total"] for r in rows])
    if not np.all(np.isfinite(raw + se + x)) or np.any(se < 0):
        raise ValueError("Invalid surface measurements")
    env, sigma = _suppress_overcapacity_rebound(raw, np.hypot(se, 0.001))
    # SE_3 already contains SEM² for replicated measurements. Top up only the
    # missing variance, without changing the observed rebound or blind scores.
    extra = [max(0, seed_variance / r.get("n_seeds", 1) - (r.get("SEM") or 0) ** 2) for r in rows]
    return rows, x, env, np.sqrt(sigma**2 + extra)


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
    spec = dict(lower=(GLOBAL_LOSS_BOUNDS["L_global_inf"][0], upper - 1e-6), g_F=GLOBAL_LOSS_BOUNDS["g_M"],
                M_F=GLOBAL_LOSS_BOUNDS["M_0"])
    low, high = np.log(list(spec.values())).T

    def residual(theta):
        level, gain, half = np.exp(theta)
        return level + gain / (1 + (widths / half) ** NU_F_MIN) - loss

    starts = [np.clip(np.log([upper, 2 * np.ptp(floors), half]), low, high)
              for half in np.geomspace(widths.min(), widths.max(), 3)]
    fits = [least_squares(residual, start, bounds=(low, high), x_scale="jac") for start in starts]
    best = min((f for f in fits if f.success), key=lambda f: f.cost, default=None)
    if best is None:
        raise ValueError("Unable to fit the unseen-family loss envelope")
    return dict(zip(spec, np.exp(best.x).tolist()), upper=upper, nu_F=NU_F_MIN, n_ladders=len(ladders),
                n_widths=len(widths), rmse=float(np.sqrt(np.mean(best.fun ** 2))))


def _surface_uncertainty(fit, index, parameters, bounds):
    """Ladder-clustered sandwich intervals in log coordinates, conditional on the F bracket."""
    influence = np.linalg.pinv(fit.jac) * fit.fun
    scores = np.array([np.bincount(index, weights=row) for row in influence])
    groups = scores.shape[1]
    se = np.linalg.norm(scores, axis=1) * math.sqrt(groups / (groups - 1))
    intervals = np.exp(np.clip(fit.x + np.outer([-1.96, 1.96], se), *bounds))
    return {key: dict(se=float(value * error), ci95=(interval - (key == "g_remote")).tolist())
            for key, value, error, interval in zip(parameters, np.exp(fit.x), se, intervals.T)}


def fit_continuous_capacity_surface(dataset_records, *, form="clustered_hill"):
    """Fit one common small-model anchor, with profiled and predicted loss floors."""
    if form not in SURFACE_FORMS:
        raise ValueError(f"Unknown capacity surface {form}")
    datasets = list(dataset_records)
    if any(item.get("role") in ("blind", "passive") for item in datasets):
        raise ValueError("Expected distinct calibration datasets")
    eligible = [(item, rows) for item in datasets if (rows := _eligible(item.get("rungs", ())))]
    datasets = [item for item, _ in eligible]
    names = [item["dataset"] for item in datasets]
    if any(len({item.get(key) for item in datasets}) > 1 for key in ("arch", "objective")):
        raise ValueError("Fit one architecture and objective at a time")
    if len(set(names)) != len(names):
        raise ValueError("Expected distinct calibration datasets")
    if len(names) < 3:
        return dict(form=form, status="refused_insufficient_data")
    inputs = _surface_inputs(datasets, form)
    variance = _seed_variance(rows for _, rows in eligible)
    ladders = [_surface_rows(rows, variance) for _, rows in eligible]
    index = np.repeat(np.arange(len(names)), [len(r[0]) for r in ladders])
    x, y, sigma = (np.concatenate(column) for column in list(zip(*ladders))[1:])
    spec = dict(P_global=(1e5, P_MIN, 1e10), tau=(0.5, 0.03, 5), L_0=(4.25, 3.8, 4.5))
    anchor = None
    if form == "clustered_hill":
        spec.update(A=(3e4, 1e-5, 1e10), alpha=(0.8, *ALPHA_BOUNDS), n_half=(64, 1.01, 1e5),
                    gamma=(1.2, 0.05, GAMMA_MAX), kappa=(1, 0.1, 10))
        ceiling = dict(L_global_inf=(3.8, *GLOBAL_LOSS_BOUNDS["L_global_inf"]), g_M=(0.3, *GLOBAL_LOSS_BOUNDS["g_M"]),
                       M_0=(512, *GLOBAL_LOSS_BOUNDS["M_0"]), g_cluster=(0.5, 1e-6, H_0),
                       g_remote=(1.2, 1, 1 + H_0))
        # The calibration unseen-family loss brackets the global asymptote, so the joint fit cannot
        # trade it against cluster gain beyond that bracket. The seen-family width decay stays free.
        anchor = _global_loss_bracket([rows for _, rows in eligible], _training_breadth(*inputs))
        if anchor:
            lower, upper = anchor["lower"], anchor["upper"]
            ceiling["L_global_inf"] = (math.sqrt(lower * upper), lower, upper)
    else:
        spec.update(B=(50, 1e-10, 1e10), beta=(0.65, 0.02, 1.25))
        ceiling = dict(c_0=(4.3, 0.1, 10), c_1=(0.1, 1e-6, 10), log_D_0=(16, 0.1, 1e5))
    if len(x) < len(spec) + max(len(names), len(ceiling)):
        return dict(form=form, status="refused_insufficient_data")

    def fit(joint, warm=None):
        parameters = {**spec, **ceiling} if joint else spec
        initial, lower, upper = np.log(list(parameters.values())).T

        def solve(theta):
            params = dict(zip(parameters, np.exp(theta).tolist()))
            # log1p allows zero transfer without losing rank at the null model.
            if "g_remote" in params:
                params["g_remote"] -= 1
            scale, levels = _surface_scales(params, inputs)
            phi = _phi(x, scale[index], params["tau"], params.get("kappa", 1))
            offset = params["L_0"] * phi
            if not joint:
                # WLS on the coefficient (1 - Phi) of each free loss floor.
                design = (1 - phi) / sigma
                norm = np.bincount(index, weights=design**2)
                if np.any(norm == 0):
                    raise ValueError("A ladder at the anchor alone cannot identify its loss floor")
                levels = np.bincount(index, weights=design * (y - offset) / sigma) / norm
                levels = np.clip(levels, 0.01, params["L_0"] - 1e-4)
            return (offset + (1 - phi) * levels[index] - y) / sigma, params, levels

        starts = [initial]
        if warm:
            starts.insert(0, np.log([warm.get(k, v[0]) for k, v in parameters.items()]))
        if form == "clustered_hill":
            deep = dict(zip(parameters, initial))
            deep.update(A=math.log(5e4), n_half=math.log(128), kappa=math.log(2), L_0=math.log(4.05))
            starts.append(list(deep.values()))
        candidates = []
        for start in starts:
            result = least_squares(lambda z: solve(z)[0], start, bounds=(lower, upper), x_scale="jac", max_nfev=1500)
            if result.success:
                candidates.append(result)
                if result.cost < 1e-12:
                    break
        if not candidates:
            return dict(status="refused_fit_failed")
        result = min(candidates, key=lambda r: r.cost)
        residual, params, levels = solve(result.x)
        singular = np.linalg.svd(result.jac, compute_uv=False)
        identified = singular[-1] > singular[0] * 1e-8
        alpha_index = list(parameters).index("alpha") if "alpha" in parameters else None
        report = dict(params=params, pinned=_pinned(result, (lower, upper), alpha_index=alpha_index),
                      status="ok" if identified else "refused_unidentified",
                      **_curve_metrics(y, y + residual * sigma))
        if alpha_index is not None:
            report["alpha_at_upper_bound"] = ALPHA_BOUNDS[1] - params["alpha"] <= 1e-5
        if identified:
            report["uncertainty"] = _surface_uncertainty(result, index, parameters, (lower, upper))
        if not joint:
            report["L_inf"] = dict(zip(names, levels.tolist()))
        return report

    collapse = fit(False)
    joint = fit(True, collapse.get("params"))
    status = next((f["status"] for f in (collapse, joint) if f["status"] != "ok"), "ok")
    result = dict(status=status, form=form, datasets=names, n_rungs=len(x), sigma_seed=math.sqrt(variance),
                  collapse=collapse, joint=joint)
    return dict(result, global_loss_anchor=anchor) if anchor else result


def predict_capacity_surface(fit, *, P_total, cluster_counts=None, cluster_counts_by_seed=None, D=None):
    """Predict a blind scale, loss floor and curve from the joint fit, without target losses.

    The collapse fit profiles one loss floor per calibration ladder and has none for an unseen
    dataset, so every predicted quantity comes from the joint parameters.
    """
    if fit["status"] != "ok":
        raise ValueError("Cannot predict from an unidentified capacity surface")
    item = dict(D=D, cluster_counts=cluster_counts, cluster_counts_by_seed=cluster_counts_by_seed)
    joint = fit["joint"]["params"]
    demand, levels = _surface_scales(joint, _surface_inputs([item], fit["form"]))
    p = np.asarray(P_total, float)
    if np.any(~np.isfinite(p) | (p <= 0)):
        raise ValueError("Expected positive parameter counts")
    kappa = joint.get("kappa", 1)
    loss = levels[0] + (joint["L_0"] - levels[0]) * _phi(np.log(p), demand[0], joint["tau"], kappa)
    # Invert the normalized softplus analytically. These are loss tolerances,
    # independent of the fitted demand scale and its sampling uncertainty.
    center, tau = math.log(demand[0]), joint["tau"]
    norm = np.logaddexp(0, (center - math.log(P_MIN)) / tau)
    amplitude = joint["L_0"] - levels[0]

    def crossing(eps):
        if amplitude <= 0:
            return None
        if eps >= amplitude:
            return P_MIN
        fraction = -math.expm1(math.log1p(-eps / amplitude) / kappa)
        return math.exp(_log_scale((levels[0], 1 / (tau * norm), center, tau), fraction))

    return dict(P_star=float(demand[0]), L_inf=float(levels[0]),
                P_star_low=crossing(0.02), P_star_high=crossing(0.005),
                L_H_cal_hat=loss.tolist(), delta_h_reuse_hat=(H_0 - loss).tolist())


def optimal_intervals(rows, tolerance=0.01):
    """Observed intervals within tolerance of the best loss, interpolated in log P."""
    if not rows:
        return []
    p = [row["P_total"] for row in rows]
    y = [row["L_H_cal"] for row in rows]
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
    """Score one blind ladder by its whole predicted curve, then by what its own ladder identifies.

    A saturated ladder supplies its fitted scale and loss floor for the scale error and regret.
    An unsaturated ladder only bounds its scale from below, so it is checked for right-censored
    consistency and its lowest observed loss never stands in for a loss floor.
    """
    rows, _, env, _ = _surface_rows(_eligible(item["rungs"]))
    p = [r["P_total"] for r in rows]
    losses = [r["L_H_cal"] for r in rows]
    features = (dict(D=item["D"]) if form == "token_1d" else
                dict(cluster_counts=item["cluster_counts"], cluster_counts_by_seed=item.get("cluster_counts_by_seed")))
    pred = predict_capacity_surface(fit, P_total=p, **features)
    scale = pred.pop("P_star")
    observed, floor, lower = (item.get(key) for key in ("P_sat", "L_inf", "P_sat_lower_bound"))
    target = dict(dataset=item["dataset"], P_star_pred=scale, L_inf_pred=pred.pop("L_inf"), **pred, P_total=p,
                  **_curve_metrics(losses, pred["L_H_cal_hat"]), ladder_status=item.get("status"),
                  P_sat_obs=observed, L_inf_obs=floor, P_sat_lower_bound=lower,
                  censored_consistent=None, censored_log_margin=None, abs_log_error=None,
                  optimum_bracket=None, regret_status="unavailable", regret_bits_per_res=None, L_H_obs=None,
                  **_observed_optimum(rows), turning_bracket=item.get("turning_bracket"),
                  min_L_H_obs=min(losses), delta_h_reuse_env=(H_0 - env).tolist())
    if lower:
        target.update(censored_consistent=bool(scale >= lower), censored_log_margin=math.log(scale / lower),
                      regret_status="censored")
    elif observed and floor is not None:
        bracket = evaluate_regret_bracket(rows, scale, L_inf=floor)
        score = bracket[2]
        target.update(abs_log_error=abs(math.log(scale / observed)), optimum_bracket=bracket,
                      regret_status="outside_grid" if score["regret"] is None else "ok",
                      regret_bits_per_res=score["regret"], L_H_obs=score["L_H_cal"])
    return target, losses


def compare_capacity_surfaces(calibration, blind):
    """Fit both surfaces on calibration ladders and score blind ladders out of sample.

    The primary score is the whole-curve error over every observed blind rung. Scale error and
    regret are reported for saturated blind ladders, right-censored consistency for unsaturated ones.
    """
    calibration, blind = list(calibration), list(blind)
    if {r["dataset"] for r in calibration}.intersection(r["dataset"] for r in blind):
        raise ValueError("Blind dataset in calibration")
    results = {}
    for form in SURFACE_FORMS:
        fit = fit_continuous_capacity_surface(calibration, form=form)
        results[form] = fit
        if fit["status"] != "ok":
            continue
        targets, actual, predicted = [], [], []
        for item in blind:
            target, losses = _score_blind_ladder(item, form, fit)
            targets.append(target)
            actual.extend(losses)
            predicted.extend(target["L_H_cal_hat"])
        metrics = dict(blind_targets=len(targets), blind_rungs=len(actual), **_curve_metrics(actual, predicted))
        for key in ("abs_log_error", "regret_bits_per_res", "censored_log_margin"):
            values = [t[key] for t in targets if t[key] is not None]
            metrics["n_" + key] = len(values)
            metrics["mean_" + key] = float(np.mean(values)) if values else None
        censored = [t["censored_consistent"] for t in targets if t["censored_consistent"] is not None]
        metrics["censored_consistent_fraction"] = float(np.mean(censored)) if censored else None
        fit.update(blind=targets, metrics=metrics)
    return results


DEMAND_SURFACE_SCALES = ("P_0", "c", "eta", "tau")


def fit_demand_capacity_surface(dataset_records, *, linear=False):
    """Fit every rung of every cell to one curve family driven by analytical cluster demand.

    ``L_hat(P) = L_inf + (L_0 - L_inf) phi(ln P; P*, tau)`` with ``P* = P_0 + (K_cluster_true / c)^(1/eta)``.
    Here ``eta`` is the capacity-scaling exponent of the architecture, not the supply-demand ratio:
    the parameters beyond ``P_0`` supply ``c (P - P_0)^eta`` bits, so ``eta = 1`` is the linear matched
    scale ``P* = P_0 + K_cluster_true / c`` and ``linear=True`` fixes it. The collapse fit profiles one
    loss floor per cell. The joint fit predicts the floor from the cell's analytical saturation
    ``s = K_cluster_true / K_cluster_prior`` as ``L_inf = L_unsaturated - g_cluster s``. No per-cell
    saturation estimate enters, so ladders that never flatten stay in the fit.
    """
    eligible = [(item, rows) for item in dataset_records if (rows := _eligible(item.get("rungs", ())))]
    datasets = [item for item, _ in eligible]
    names = [item["dataset"] for item in datasets]
    if any(len({item.get(key) for item in datasets}) > 1 for key in ("arch", "objective")):
        raise ValueError("Fit one architecture and objective at a time")
    if len(set(names)) != len(names):
        raise ValueError("Expected distinct calibration datasets")
    demand = np.array([item["K_cluster_true_bits"] for item in datasets], float)
    saturation = np.array([item["saturation_true"] for item in datasets], float)
    if np.any(~np.isfinite(demand) | (demand < 0)) or np.any(~np.isfinite(saturation) | (saturation < 0) | (saturation > 1)):
        raise ValueError("Expected nonnegative cluster demand and saturation in [0, 1]")
    result = dict(linear=linear, datasets=names)
    if len(names) < 3:
        return dict(result, status="refused_insufficient_data")
    ladders = [_surface_rows(rows) for _, rows in eligible]
    index = np.repeat(np.arange(len(names)), [len(r[0]) for r in ladders])
    x, y, sigma = (np.concatenate(column) for column in list(zip(*ladders))[1:])
    spec = dict(P_0=(1e5, 1, 1e10), c=(0.1, 1e-6, 1e6), tau=(0.5, 0.03, 5), L_0=(4.25, 3.8, 4.5))
    if not linear:
        spec["eta"] = (1, 0.2, 5)
    floor = dict(L_unsaturated=(4, 0.01, H_0 + 0.5), g_cluster=(1, 1e-6, H_0))
    if len(x) < len(spec) + max(len(names), len(floor)) + 1:
        return dict(result, status="refused_insufficient_data")

    def fit(joint, warm=None):
        parameters = {**spec, **floor} if joint else spec
        initial, lower, upper = np.log(list(parameters.values())).T

        def solve(theta):
            params = dict(zip(parameters, np.exp(theta).tolist()))
            scale = params["P_0"] + (demand / params["c"]) ** (1 / params.get("eta", 1))
            phi = _phi(x, scale[index], params["tau"])
            offset = params["L_0"] * phi
            if joint:
                levels = params["L_unsaturated"] - params["g_cluster"] * saturation
            else:
                # WLS on the coefficient (1 - Phi) of each free loss floor.
                design = (1 - phi) / sigma
                norm = np.bincount(index, weights=design**2)
                if np.any(norm == 0):
                    raise ValueError("A ladder at the anchor alone cannot identify its loss floor")
                levels = np.bincount(index, weights=design * (y - offset) / sigma) / norm
                levels = np.clip(levels, 0.01, params["L_0"] - 1e-4)
            return (offset + (1 - phi) * levels[index] - y) / sigma, params, scale, levels

        starts = [np.log([warm[k] for k in parameters])] if warm else []
        for c in (0.01, 0.1, 1, 10):
            start = dict(zip(parameters, initial), c=math.log(c))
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
        residual, params, scale, levels = solve(best.x)
        singular = np.linalg.svd(best.jac, compute_uv=False)
        # Profiled floors spend one degree of freedom per cell. Inflate for excess residual variance.
        dof = len(x) - len(parameters) - (0 if joint else len(names))
        chi2 = float(residual @ residual)
        covariance = max(1, chi2 / dof) * np.linalg.pinv(best.jac.T @ best.jac)
        uncertainty = {}
        for name, value, se in zip(parameters, params.values(), np.sqrt(np.diag(covariance))):
            if name in DEMAND_SURFACE_SCALES:
                # An unidentified log scale has an unbounded interval. exp overflows past about 709.
                spread = math.exp(1.96 * se) if 1.96 * se <= 700 else math.inf
                uncertainty[name] = dict(se=value * se, ci95=[value / spread, value * spread])
        return dict(status="ok" if singular[-1] > singular[0] * 1e-8 else "refused_unidentified",
                    params=dict(params, eta=params.get("eta", 1.0)), uncertainty=uncertainty,
                    pinned=_pinned(best, (lower, upper)), **_curve_metrics(y, y + residual * sigma),
                    chi2=chi2, dof=dof, P_star=dict(zip(names, scale.tolist())),
                    L_inf=dict(zip(names, np.broadcast_to(levels, len(names)).tolist())))

    collapse = fit(False)
    joint = fit(True, {**{k: v[0] for k, v in floor.items()}, **collapse["params"]} if "params" in collapse else None)
    status = next((f["status"] for f in (collapse, joint) if f["status"] != "ok"), "ok")
    return dict(result, status=status, n_rungs=len(x), collapse=collapse, joint=joint)


def compare_demand_capacity_surfaces(dataset_records):
    """Fit the free and linear demand surfaces and test capacity-scaling linearity ``eta = 1``."""
    records = list(dataset_records)
    free = fit_demand_capacity_surface(records)
    linear = fit_demand_capacity_surface(records, linear=True)
    tests = {}
    for kind in ("collapse", "joint"):
        report, nested = free.get(kind, {}), linear.get(kind, {})
        if report.get("status") != "ok" or nested.get("status") != "ok":
            continue
        eta, se = report["params"]["eta"], report["uncertainty"]["eta"]["se"]
        low, high = report["uncertainty"]["eta"]["ci95"]
        z = (eta - 1) / se
        tests[kind] = dict(eta=eta, eta_se=se, eta_ci95=[low, high], z_linear=z, p_linear=float(2 * norm.sf(abs(z))),
                           linear_within_ci95=bool(low <= 1 <= high),
                           rmse_free=report["rmse"], rmse_linear=nested["rmse"],
                           chi2_free=report["chi2"], chi2_linear=nested["chi2"])
    return dict(free=free, linear=linear, eta_test=tests)
