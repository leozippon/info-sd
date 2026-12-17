"""Calibration-gated saturation inference and log-scale extrapolation."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import spearmanr

from .data import H_0

EPSILONS = (0.005, 0.01, 0.015, 0.02)


def _eligible(records):
    rows = sorted(
        (
            r
            for r in records
            if r["calibration_status"] == "ok" and r["n_layers"] >= 4 and r["L_H_cal"] is not None
        ),
        key=lambda r: r["P_total"],
    )
    if any(r["P_total"] <= 0 for r in rows) or len({r["P_total"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct positive parameter counts")
    return rows


def _pinned(fit, bounds, indices=None):
    lower, upper = map(np.asarray, bounds)
    mask, x = fit.active_mask, fit.x
    if indices is not None:
        idx = list(indices)
        lower, upper, mask, x = lower[idx], upper[idx], mask[idx], x[idx]
    return bool(np.any(mask) or np.any(np.minimum(x - lower, upper - x) <= 1e-5))


def _suppress_overcapacity_rebound(y, sigma):
    """Keep significant post-minimum rebounds from lifting the attainable loss."""
    y_env, sigma_env = y.copy(), sigma.copy()
    k_min = int(np.argmin(y))
    y_min = float(y[k_min])
    for j in range(k_min + 1, len(y)):
        threshold = max(2.0 * math.hypot(sigma[k_min], sigma[j]), 0.008)
        if y[j] > y_min + threshold:
            y_env[j] = y_min
            sigma_env[j] = max(sigma[j], sigma[k_min])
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


def _tail_gate(x, y, weights):
    iso = _pav(y, weights)
    gain = H_0 - iso
    if gain[-1] < 0.03:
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
        return "refused_unsaturated"


def _curve_sigma(sigma, excess):
    return np.hypot(sigma, 0.08 * np.maximum(0.0, excess))


def _fit_curve(x, iso, sigma_env, initial=None):
    plateau = float(iso[-1])
    sigma_fit = _curve_sigma(sigma_env, iso - plateau)
    bounds = (
        [max(0.0, plateau - 0.025), 1e-5, x[0] - 3.0, 0.10],
        [min(H_0 + 1.0, plateau + 0.025), 5.0, x[-1] + 3.0, 3.0],
    )

    def residual(params):
        return (_curve(x, params) - iso) / sigma_fit

    def jacobian(params):
        _, b, center, tau = params
        u = (center - x) / tau
        p, sp = expit(u), np.logaddexp(0.0, u)
        return np.column_stack((np.ones_like(x), tau * sp, b * p, b * (sp - p * u))) / sigma_fit[:, None]

    grid_starts = [
        (
            plateau,
            np.clip((iso[0] - plateau) / max(center - x[0], 1e-3), 0.001, 4.0),
            center,
            tau,
        )
        for center in np.quantile(x, [0.3, 0.6, 0.85])
        for tau in (0.35, 1.5)
    ]
    if initial is not None:
        initial = np.clip(initial, *bounds)
        first = least_squares(residual, initial, jac=jacobian, method="trf", bounds=bounds)
        if first.success and not _pinned(first, bounds, indices=(1, 2)):
            return "ok", first.x
    fits = (
        least_squares(residual, start, jac=jacobian, method="trf", bounds=bounds) for start in grid_starts
    )
    best = min((f for f in fits if f.success), key=lambda f: f.cost, default=None)
    if best is None:
        return "refused_fit_failed", None
    # The plateau anchors the level and a sharp knee can legitimately pin tau.
    if _pinned(best, bounds, indices=(1, 2)):
        return "refused_bound_pinned", None
    return "ok", best.x


def estimate_saturation_scale(rung_records, *, min_rungs=8, bootstrap_draws=400, seed=0):
    rows = _eligible(rung_records)
    result = dict(
        n_rungs=len(rows),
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
    if all(len(r.get("selected_folds") or ()) == 3 for r in rows):
        fmat = np.array([[f["L_H_test_cal"] for f in r["selected_folds"]] for r in rows], dtype=float)
        centered = fmat - fmat.mean(axis=0, keepdims=True) + fmat.mean()
        se = centered.std(axis=1, ddof=1) / math.sqrt(3)
    else:
        se = np.array([r["SE_3"] for r in rows])
    if not np.all(np.isfinite(y_raw + se)) or np.any(se < 0):
        raise ValueError("Invalid rung measurements")
    sigma = np.hypot(se, 0.001)
    y_env, sigma_env = _suppress_overcapacity_rebound(y_raw, sigma)
    weights_env = 1.0 / sigma_env**2
    iso = _pav(y_env, weights_env)
    gate = _tail_gate(x, y_env, weights_env)
    if gate in ("refused_no_signal", "refused_unsaturated"):
        return dict(result, status=gate, P_sat_lower_bound=top if gate == "refused_unsaturated" else None)
    for eps in (0.01, 0.02):
        result[f"P_iso_{eps}"] = math.exp(np.interp(-iso[-1] - eps, -iso, x))
    result["delta_h_reuse_max"] = float(H_0 - iso[-1])
    result["delta_h_cluster_at_max"] = float(rows[-1]["L_F_cal"] - iso[-1])
    if gate == "saturated_below_grid":
        result["P_iso_0.01"] = rows[0]["P_total"]
        return dict(result, status=gate, P_sat_upper_bound=rows[0]["P_total"])
    status, params = _fit_curve(x, iso, sigma_env)
    if status != "ok":
        return dict(result, status=status)
    ln_sat = _log_scale(params, 0.01)
    if ln_sat > x[-1]:
        return dict(result, status="refused_unsaturated", P_sat_lower_bound=top)
    fitted = _curve(x, params)
    if bootstrap_draws:
        rng = np.random.default_rng(seed)
        logs = []
        above_ladder = 0
        for _ in range(bootstrap_draws):
            sample = fitted + (y_env - fitted) * rng.choice([-1.0, 1.0], len(iso)) + rng.normal(0.0, sigma_env)
            sample, draw_sigma = _suppress_overcapacity_rebound(sample, sigma_env)
            draw_weights = 1.0 / draw_sigma**2
            draw_gate = _tail_gate(x, sample, draw_weights)
            if draw_gate:
                above_ladder += int(draw_gate == "refused_unsaturated")
                continue
            status, draw = _fit_curve(x, _pav(sample, draw_weights), draw_sigma, initial=params)
            if status == "ok":
                value = _log_scale(draw, 0.01)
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
    level, b, center, tau = params.tolist()
    ln_iso = math.log(result["P_iso_0.01"])
    regret = y_raw - level
    for eps in EPSILONS:
        result[f"P_sat_{eps}"] = math.exp(_log_scale(params, eps))
    return dict(
        result,
        status="ok",
        P_sat=math.exp(ln_sat),
        L_inf=level,
        b=b,
        x_0=center,
        tau_s=tau,
        P_slope=math.exp(center + tau * math.log(b / 0.015 - 1)) if b > 0.015 else None,
        isotonic_consistent=bool(abs(ln_sat - ln_iso) <= np.diff(x).max()),
        predictions=fitted.tolist(),
        P_total=[r["P_total"] for r in rows],
        regret=regret.tolist(),
        rho_cluster=(regret / max(1e-4, rows[-1]["L_F_cal"] - level)).tolist(),
    )


def _histogram(counts):
    n, freq = np.unique(counts, return_counts=True)
    if not len(n) or np.any(n < 1) or not np.all(n == np.floor(n)):
        raise ValueError("Cluster multiplicities must be positive integers")
    return n.astype(float), freq


def _prediction(params, form, inputs):
    if form == "passive":
        return params["P_global"] + params["B"] * inputs ** params["beta"]
    n, freq = inputs
    if form == "hill":
        t = (n - 1) ** params["gamma"]
        s = t / (t + (params["n_half"] - 1) ** params["gamma"])
    else:
        s = np.log(n) / (np.log(n) + params["kappa"])
    return float(params["P_global"] + params["A_coeff"] * (freq @ s) ** params["alpha"])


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
    inputs = [r["D"] if form == "passive" else _histogram(r["cluster_counts"]) for r in rows]
    y = np.log([r["P_sat"] for r in rows])
    sigma = np.hypot([r["se_ln_p_sat"] for r in rows], 0.05)
    if not np.isfinite(y + sigma).all():
        raise ValueError("Invalid saturation measurements")
    limits = {
        "P_global": (1e-3, 1e12),
        "A_coeff": (1e-8, 1e12),
        "B": (1e-12, 1e12),
        "alpha": (0.02, 1.25),
        "beta": (0.02, 1.25),
        "gamma": (0.02, 8.0),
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
    fits = (least_squares(residual, start, bounds=bounds, method="trf") for start in starts)
    fit = min((f for f in fits if f.success), key=lambda f: f.cost, default=None)
    if fit is None:
        return dict(empty, status="refused_fit_failed")
    if _pinned(fit, bounds):
        return dict(empty, status="refused_bound_pinned")
    if np.linalg.matrix_rank(fit.jac) < len(names):
        return dict(empty, status="refused_unidentified")
    params = unpack(fit.x)
    predictions = [_prediction(params, form, data) for data in inputs]
    uncertainty = {}
    if "alpha" in params:
        uncertainty = _alpha_stats(params["alpha"], fit, names.index("alpha"))
    return dict(
        **uncertainty,
        r2_log=_r2(y, np.log(predictions), sigma),
        status="ok",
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
    inputs = cluster_counts if form == "passive" else _histogram(cluster_counts)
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


def _r2(y, fitted, sigma):
    total = np.sum(((y - np.average(y, weights=sigma**-2)) / sigma) ** 2)
    return float(1 - np.sum(((y - fitted) / sigma) ** 2) / total) if total > 0 else None


def _parameter_se(jac, residuals, index):
    # Absolute input SEs set a lower bound. Inflate for excess residual variance.
    dof = len(residuals) - jac.shape[1]
    scale = max(1, float(residuals @ residuals) / dof) if dof else 1
    return math.sqrt(scale) * float(np.linalg.norm(np.linalg.pinv(jac)[index]))


def _alpha_stats(alpha, fit, index):
    se = alpha * _parameter_se(fit.jac, fit.fun, index)
    return dict(alpha_hat=alpha, alpha_se=se, alpha_ci95=[alpha - 1.96 * se, alpha + 1.96 * se])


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
        t = (x - 1) ** exponent
        return base + coeff * t / (t + (half - 1) ** exponent), dict(
            P_base=base, C=coeff, gamma=exponent, n_half=half
        )

    def residual(theta):
        return (np.log(unpack(theta)[0]) - y) / sigma

    if inter:
        bounds = [(-50, 50), (math.log(0.02), math.log(1.25))]
        starts = [[y.mean() - a * np.log(x).mean(), math.log(a)] for a in (0.5, 1.0)]
    else:
        bounds = [(-50, 50), (math.log(0.02), math.log(8)), (-7, math.log(1e6))]
        starts = [[y.max(), 0, math.log(h)] for h in (1, 16, 128)]
    if p_global_fixed is None:
        bounds.append((0 if inter else 1e-10, np.inf))
        for start in starts:
            start.append(0.8)
    limits = np.asarray(bounds).T
    fits = (least_squares(residual, start, bounds=limits) for start in starts)
    fit = min((f for f in fits if f.success), key=lambda f: f.cost, default=None)
    if fit is None:
        return dict(status="refused_fit_failed")
    if _pinned(fit, limits, (0, 1) if inter else None):
        return dict(status="refused_bound_pinned")
    if np.linalg.matrix_rank(fit.jac) < len(fit.x):
        return dict(status="refused_unidentified")
    predicted, params = unpack(fit.x)
    if inter:
        params.update(_alpha_stats(math.exp(fit.x[1]), fit, 1))
        shifted = p - params["P_0"]
        params["alpha_loglog"] = (
            float(np.polyfit(np.log(x), np.log(shifted), 1)[0]) if np.all(shifted > 0) else None
        )
        params["alpha_loglog_raw"] = float(np.polyfit(np.log(x), y, 1)[0])
    return dict(
        status="ok",
        **params,
        r2_log=_r2(y, np.log(predicted), sigma),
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


SURFACE_FORMS = ("token_1d", "clustered_hill", "unified_shared_clustered")


def _surface_inputs(datasets):
    d = np.asarray([item["D"] for item in datasets], float)
    if np.any(~np.isfinite(d) | (d <= 0)):
        raise ValueError("Expected positive token counts")
    hist = [_histogram(item["cluster_counts"]) for item in datasets]
    n = np.unique(np.concatenate([pair[0] for pair in hist]))
    freq = np.zeros((len(d), len(n)))
    for row, (depths, counts) in zip(freq, hist):
        row[np.searchsorted(n, depths)] = counts
    return d, n, freq


def _surface_design(params, inputs):
    """Return demand in parameter units and the blind gain design matrix."""
    d, n, freq = inputs
    demand = np.full_like(d, params["P_0"])
    features = [np.ones_like(d)]
    if "B" in params:
        demand += params["B"] * d ** params["beta"]
        features.append(np.log(d))
    if "A" in params:
        t = (n - 1) ** params["gamma"]
        mass = freq @ (t / (t + (params["n_half"] - 1) ** params["gamma"]))
        demand += params["A"] * mass ** params["alpha"]
        # Distinguish breadth from average saturation at equal total mass.
        features.extend((np.log1p(mass), mass / freq.sum(axis=1)))
    return demand, np.column_stack(features)


def _surface_rows(dataset):
    rows = _eligible([{"calibration_status": "ok", "n_layers": 4, **r} for r in dataset["rungs"]])
    if not rows:
        raise ValueError("No calibrated rungs")
    raw = np.array([r["L_H_cal"] for r in rows], float)
    se = np.array([r.get("SE_3", r.get("SE")) for r in rows], float)
    x = np.log([r["P_total"] for r in rows])
    if not np.all(np.isfinite(raw + se + x)) or np.any(se < 0):
        raise ValueError("Invalid surface measurements")
    env, sigma = _suppress_overcapacity_rebound(raw, np.hypot(se, 0.001))
    return rows, x, env, sigma


def fit_continuous_capacity_surface(dataset_records, *, form="unified_shared_clustered"):
    """Fit calibration ladders with free plateaus and with a shared ceiling model.

    Each item has dataset, D, cluster_counts and rungs. Linear nuisance terms
    are solved exactly at every nonlinear step by weighted least squares.
    """
    if form not in SURFACE_FORMS:
        raise ValueError(f"Unknown capacity surface {form}")
    datasets = list(dataset_records)
    names = [item["dataset"] for item in datasets]
    if any(len({item.get(key) for item in datasets}) > 1 for key in ("arch", "objective")):
        raise ValueError("Fit one architecture and objective at a time")
    if len(set(names)) != len(names) or any(item.get("role") in ("blind", "passive") for item in datasets):
        raise ValueError("Expected distinct calibration datasets")
    if len(names) < 3:
        return dict(form=form, status="refused_insufficient_data")
    inputs = _surface_inputs(datasets)
    ladders = [_surface_rows(item) for item in datasets]
    index = np.repeat(np.arange(len(names)), [len(r[0]) for r in ladders])
    x, y, sigma = (np.concatenate(column) for column in list(zip(*ladders))[1:])
    # Apply the ladder estimator's plateau tolerance only where the tail
    # supports a plateau. Incomplete ladders still inform the curve shape.
    collapse_sigma = sigma.copy()
    floor = np.zeros(len(names))
    upper_loss = np.full(len(names), H_0)
    for j, (_, log_p, env, errors) in enumerate(ladders):
        plateau = _pav(env, errors**-2)[-1]
        collapse_sigma[index == j] = _curve_sigma(errors, env - plateau)
        if len(env) >= 8 and _tail_gate(log_p, env, errors**-2) in (None, "saturated_below_grid"):
            floor[j] = max(0, plateau - 0.025)
            upper_loss[j] = min(H_0, plateau + 0.025)
    # Optimize log coefficients to accommodate widely separated scales.
    spec = {"P_0": (1e5, 1e-4, 1e10), "b": (0.08, 1e-5, 5), "tau": (0.5, 0.03, 4)}
    if form != "clustered_hill":
        spec.update(B=(50, 1e-10, 1e10), beta=(0.65, 0.02, 1))
    if form != "token_1d":
        spec.update(A=(3e4, 1e-5, 1e10), alpha=(0.8, 0.02, 1), n_half=(16, 1.01, 1e5), gamma=(1.2, 0.05, 8))
    if len(x) - len(names) < len(spec):
        return dict(form=form, status="refused_insufficient_data")
    initial, lower, upper = np.log(list(spec.values())).T

    def solve(theta, joint):
        params = dict(zip(spec, np.exp(theta).tolist()))
        k, design = _surface_design(params, inputs)
        penalty = _curve(x, (0, params["b"], np.log(k)[index], params["tau"]))
        errors = sigma if joint else collapse_sigma
        w = errors**-2
        weights = np.bincount(index, weights=w)
        levels = np.bincount(index, weights=w * (y - penalty)) / weights
        if joint:
            scale = np.sqrt(weights)
            coeff = np.linalg.lstsq(design * scale[:, None], (H_0 - levels) * scale, rcond=None)[0]
            params["gain_coefficients"] = coeff.tolist()
            levels = H_0 - design @ coeff
        else:
            levels = np.clip(levels, floor, upper_loss)
        return (levels[index] + penalty - y) / errors, params, levels

    def fit(starts, joint):
        candidates = []
        for start in starts:
            result = least_squares(lambda z: solve(z, joint)[0], start, bounds=(lower, upper), max_nfev=1500)
            if result.success:
                candidates.append(result)
            if result.cost < 1e-12:
                break
        if not candidates:
            raise RuntimeError("Capacity surface optimization failed")
        result = min(candidates, key=lambda r: r.cost)
        residual, params, levels = solve(result.x, joint)
        errors = sigma if joint else collapse_sigma
        return result.x, dict(params=params, pinned=_pinned(result, (lower, upper)),
                              rmse=float(np.mean((residual * errors)**2)**0.5)), levels

    # A vanishing cluster term can trap the unified fit on the token-only
    # solution. Also start in the deep, cluster-dominated regime.
    starts = [initial]
    if "A" in spec:
        deep = dict(zip(spec, initial))
        deep.update(A=math.log(2e5), n_half=math.log(256), gamma=math.log(2))
        if "B" in spec:
            deep["B"] = math.log(0.1)
        starts.append(np.array(list(deep.values())))
    theta, collapse, levels = fit(starts, False)
    collapse["L_inf"] = dict(zip(names, levels.tolist()))
    _, joint, _ = fit([theta, *starts], True)
    return dict(status="ok", form=form, datasets=names, n_rungs=len(x), collapse=collapse, joint=joint)


def predict_capacity_surface(fit, *, D, cluster_counts, P_total):
    """Predict a saturation scale and blind gains without any target measurements."""
    inputs = _surface_inputs([dict(D=D, cluster_counts=cluster_counts)])
    params = fit["collapse"]["params"]
    k = _surface_design(params, inputs)[0][0]
    scale = math.exp(_log_scale((0, params["b"], math.log(k), params["tau"]), 0.01))
    joint = fit["joint"]["params"]
    demand, design = _surface_design(joint, inputs)
    ceiling = (design @ joint["gain_coefficients"])[0]
    p = np.asarray(P_total, float)
    if np.any(~np.isfinite(p) | (p <= 0)):
        raise ValueError("Expected positive parameter counts")
    penalty = _curve(np.log(p), (0, joint["b"], math.log(demand[0]), joint["tau"]))
    return dict(P_sat_pred=scale, delta_h_reuse_hat=(ceiling - penalty).tolist())


def compare_capacity_surfaces(calibration, blind):
    """Evaluate true blind ladders. Only raw observed losses enter regret."""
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
            rows, _, env, _ = _surface_rows(item)
            p = [r["P_total"] for r in rows]
            pred = predict_capacity_surface(fit, D=item["D"], cluster_counts=item["cluster_counts"], P_total=p)
            scale, observed = pred["P_sat_pred"], item["P_sat"]
            best = min(r["L_H_cal"] for r in rows)
            score = evaluate_regret_bracket(rows, scale, L_inf=best)[2]
            targets.append(dict(dataset=item["dataset"], **pred, P_total=p, P_sat_obs=observed,
                                regret_status="outside_grid" if score["regret"] is None else "ok",
                                abs_log_error=abs(math.log(scale / observed)) if observed else None,
                                regret_bits_per_res=score["regret"], L_H_obs=score["L_H_cal"],
                                min_L_H_obs=best, delta_h_reuse_env=(H_0 - env).tolist()))
            actual.extend(H_0 - env)
            predicted.extend(pred["delta_h_reuse_hat"])
        metrics = dict(blind_targets=len(targets), blind_rungs=len(actual), r2=None, rmse=None)
        if actual:
            mse = float(np.mean(np.square(np.subtract(actual, predicted))))
            metrics.update(rmse=math.sqrt(mse), r2=float(1 - mse / np.var(actual)) if np.var(actual) else None)
        for key in ("abs_log_error", "regret_bits_per_res"):
            values = [t[key] for t in targets if t[key] is not None]
            metrics["n_" + key] = len(values)
            metrics["mean_" + key] = float(np.mean(values)) if values else None
        fit.update(blind=targets, metrics=metrics)
    return results
