"""Calibration-gated saturation inference and log-scale extrapolation."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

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
    if gain[-1] - gain[0] < 0.03:
        return "refused_no_signal"
    span = np.flatnonzero(x[-1] - x >= math.log(2) - 1e-12)
    if not len(span):
        return "refused_unsaturated"
    i = span[-1]
    tail = (gain[-1] - gain[i]) / (x[-1] - x[i])
    peak = np.max((gain[2:] - gain[:-2]) / (x[2:] - x[:-2]))
    if tail > 0.015 and tail / max(peak, 1e-6) > 0.15:
        return "refused_unsaturated"


def _fit_curve(x, y, sigma, initial=None):
    bounds = ([0.0, 1e-6, x[0] - 4, 0.15], [H_0 + 1, 5.0, x[-1] + 4, 3.0])

    def residual(params):
        return (_curve(x, params) - y) / sigma

    def jacobian(params):
        _, b, center, tau = params
        u = (center - x) / tau
        p, sp = expit(u), np.logaddexp(0.0, u)
        return np.column_stack((np.ones_like(x), tau * sp, b * p, b * (sp - p * u))) / sigma[:, None]

    grid_starts = [
        (np.clip(y[-1], 0.01, H_0), np.clip((y[0] - y[-1]) / max(center - x[0], 1e-3), 0.001, 4.0), center, tau)
        for center in np.quantile(x, [0.3, 0.6, 0.85])
        for tau in (0.35, 1.5)
    ]
    if initial is not None:
        first = least_squares(residual, initial, jac=jacobian, method="trf", bounds=bounds)
        if first.success and not _pinned(first, bounds, indices=(0, 1, 2)):
            return "ok", first.x
    fits = (least_squares(residual, start, jac=jacobian, method="trf", bounds=bounds) for start in grid_starts)
    best = min((f for f in fits if f.success), key=lambda f: f.cost, default=None)
    if best is None:
        return "refused_fit_failed", None
    # Corner sharpness tau_s naturally hits hinge/smooth boundaries on discrete grids;
    # refuse only when physical asymptote, slope, or scale (L_inf, b, x_0) pins at a bound.
    if _pinned(best, bounds, indices=(0, 1, 2)):
        return "refused_bound_pinned", None
    return "ok", best.x


def estimate_saturation_scale(rung_records, *, min_rungs=8, bootstrap_draws=400, seed=0):
    rows = _eligible(rung_records)
    result = dict(
        n_rungs=len(rows),
        P_sat=None,
        P_sat_lower_bound=None,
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
    result["P_iso_0.01"] = None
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
    weights = 1 / sigma**2
    iso = _pav(y_raw, weights)
    gate = _tail_gate(x, y_raw, weights)
    if gate:
        return dict(result, status=gate, P_sat_lower_bound=top if gate == "refused_unsaturated" else None)
    status, params = _fit_curve(x, iso, sigma)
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
            sample = fitted + (iso - fitted) * rng.choice([-1.0, 1.0], len(iso)) + rng.normal(0.0, se)
            if _tail_gate(x, sample, weights):
                continue
            status, draw = _fit_curve(x, sample, sigma, params)
            if status == "ok":
                value = _log_scale(draw, 0.01)
                # Retain fitted values beyond the ladder in the uncertainty
                # interval when the overall censoring gate permits inference.
                above_ladder += int(value > x[-1])
                logs.append(value)
        result["censored_fraction"] = (bootstrap_draws - len(logs) + above_ladder) / bootstrap_draws
        if result["censored_fraction"] > 0.1:
            return dict(result, status="refused_bootstrap_censored", P_sat_lower_bound=top)
        result["ci_lo"], result["ci_hi"] = np.exp(np.quantile(logs, [0.025, 0.975])).tolist()
        if len(logs) > 1:
            q84, q16 = np.quantile(logs, [0.84134475, 0.15865525])
            result["se_ln_p_sat"] = float(max(1e-6, 0.5 * (q84 - q16)))
        else:
            result["se_ln_p_sat"] = None
    level, b, center, tau = params.tolist()
    ln_iso = np.interp(-iso[-1] - 0.01, -iso, x)
    regret = y_raw - level
    for eps in EPSILONS:
        result[f"P_sat_{eps}"] = math.exp(_log_scale(params, eps))
    result["P_iso_0.01"] = math.exp(ln_iso)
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
        "alpha": (0.02, 1.05),
        "beta": (0.02, 1.05),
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
    return dict(
        status="ok",
        saturation_form=form,
        parameters=params,
        **params,
        predictions=[_prediction(params, form, data) for data in inputs],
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
