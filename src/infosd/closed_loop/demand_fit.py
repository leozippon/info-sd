"""Eq. (5)-(7) demand scaling fits: clustered power-law, cluster-free power-law, s(n), pruning, and conditional reduction."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

#: A parameter is treated as resting on an optimizer bound when its relative distance to that
#: bound falls to or below this value. The bounded optimum is then identical for every data set
#: whose unconstrained optimum lies at or beyond the bound, so the number carries no information.
BOUND_REL_TOL = 1e-6


class ProbeDepthMismatchError(ValueError):
    """Raised when a demand growth-law fit would span rungs measured with different probe depths.

    Varying the frozen-probe depth at fixed D moves the measured ``K_reuse`` by 3-15%, so an
    exponent fitted across rungs of differing depth confounds the growth law with probe capacity.
    """

    def __init__(self, message: str, *, probe_depths: Sequence[int]) -> None:
        super().__init__(message)
        self.probe_depths = [int(x) for x in probe_depths]


def _require_uniform_probe_depth(
    probe_n_layers: Sequence[int] | None,
    x_all: np.ndarray,
    mask_fit: np.ndarray,
    *,
    order: np.ndarray,
    x_name: str,
    fit_name: str,
) -> list[int] | None:
    """Return the single probe depth of the fitted rungs, or raise when the fitted rungs disagree.

    ``probe_n_layers`` is aligned with the caller's original (unsorted) input order; ``order`` is the
    sort permutation already applied to ``x_all``. ``None`` means the values are not probe readouts
    (analytic ground truth), which skips the check.
    """
    if probe_n_layers is None:
        return None
    depths_raw = np.asarray(probe_n_layers, dtype=np.float64)
    if depths_raw.size != x_all.size:
        raise ValueError(
            f"probe_n_layers size {depths_raw.size} != {x_name} size {x_all.size} in {fit_name}"
        )
    depths_sorted = depths_raw[order]
    depths_fit = depths_sorted[mask_fit]
    if not np.all(np.isfinite(depths_fit)):
        raise ValueError(f"probe_n_layers must be finite integers for every fitted rung in {fit_name}")
    distinct = sorted({int(round(float(x))) for x in depths_fit})
    if len(distinct) > 1:
        pairs = ", ".join(
            f"{x_name}={x:g}:L{int(round(float(depth)))}"
            for x, depth in zip(x_all[mask_fit], depths_fit)
        )
        raise ProbeDepthMismatchError(
            f"{fit_name} refuses a growth-law fit over rungs with differing probe depth "
            f"(depths {distinct}; {pairs}). Varying the probe at fixed D moves K_reuse by 3-15%, so the "
            f"fitted exponent would confound the growth law with probe capacity.",
            probe_depths=distinct,
        )
    return distinct


def _bound_report(
    *,
    optimizer_values: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    names: Sequence[str],
    reported: Mapping[str, float],
) -> dict[str, Any]:
    """Report, per fitted parameter, whether the bounded optimum rests on one of its own bounds.

    Distances are measured in the optimizer's own (internally rescaled) coordinates, where the bounds
    were actually enforced, so the verdict is exact rather than a reconstruction.
    """
    diagnostics: dict[str, Any] = {}
    pinned: list[str] = []
    for name, x_s, lo, hi in zip(names, optimizer_values, lower, upper):
        x_f = float(x_s)
        entry: dict[str, Any] = {
            "value": float(reported[name]),
            "optimizer_value": x_f,
            "lower_bound": float(lo) if np.isfinite(lo) else None,
            "upper_bound": float(hi) if np.isfinite(hi) else None,
            "at_lower_bound": False,
            "at_upper_bound": False,
            "rel_distance_to_lower": None,
            "rel_distance_to_upper": None,
        }
        for bnd, dist_key, flag_key in (
            (lo, "rel_distance_to_lower", "at_lower_bound"),
            (hi, "rel_distance_to_upper", "at_upper_bound"),
        ):
            if not np.isfinite(bnd):
                continue
            scale = max(abs(float(bnd)), abs(x_f)) if bnd != 0.0 else 1.0
            rel = abs(x_f - float(bnd)) / scale
            entry[dist_key] = float(rel)
            entry[flag_key] = bool(rel <= BOUND_REL_TOL)
        if entry["at_lower_bound"] or entry["at_upper_bound"]:
            pinned.append(str(name))
        diagnostics[str(name)] = entry
    return {
        "at_bound": bool(pinned),
        "at_bound_parameters": pinned,
        "bound_diagnostics": diagnostics,
    }


def fit_inter_cluster_power_law(
    m_values: Sequence[int | float],
    k_reuse_bits: Sequence[float],
    *,
    probe_n_layers: Sequence[int] | None,
    fit_min_m: int = 1,
    fit_max_m: int = 64,
    extrapolate_m: Sequence[int] = (128, 256, 512, 1024),
) -> dict[str, Any]:
    """Fit Eq. (5): K_reuse(M) = K_global + A_n0 * M^alpha on fit_min_m <= M <= fit_max_m and extrapolate blindly.

    ``probe_n_layers`` gives the frozen-probe depth behind each ``k_reuse_bits`` entry, or ``None``
    when the values are analytic ground truth rather than probe readouts; a fit spanning rungs of
    differing depth is refused (``ProbeDepthMismatchError``). Parameters resting on an optimizer
    bound are recorded in the diagnostics. A pinned fit returns empty estimates and predictions.
    """
    m_all = np.asarray(m_values, dtype=np.float64)
    k_all = np.asarray(k_reuse_bits, dtype=np.float64)
    if m_all.size != k_all.size:
        raise ValueError(f"m_values size {m_all.size} != k_reuse_bits size {k_all.size}")
    if not (np.all(np.isfinite(m_all)) and np.all(m_all > 0.0)):
        raise ValueError("m_values must be finite and strictly positive")
    if not (np.all(np.isfinite(k_all)) and np.all(k_all >= 0.0)):
        raise ValueError("k_reuse_bits must be finite and non-negative")

    order_all = np.argsort(m_all, kind="mergesort")
    m_all = m_all[order_all]
    k_all = k_all[order_all]

    mask_fit = (m_all >= float(fit_min_m)) & (m_all <= float(fit_max_m))
    m_fit = m_all[mask_fit]
    k_fit = k_all[mask_fit]
    if m_fit.size < 3:
        raise ValueError(
            f"Need at least 3 M tiers in [{fit_min_m}, {fit_max_m}] to fit (K_global, A_n0, alpha), got {m_fit.size}"
        )
    probe_depths = _require_uniform_probe_depth(
        probe_n_layers,
        m_all,
        mask_fit,
        order=order_all,
        x_name="M",
        fit_name="fit_inter_cluster_power_law",
    )

    scale_k = max(1.0, float(np.max(k_fit)))
    k_scaled = k_fit / scale_k
    ub_kg = float(np.max(k_scaled)) + 1e-6

    best_res = None
    for alpha0 in (0.35, 0.55, 0.75, 0.90):
        m_a = m_fit ** alpha0
        slope0 = max(1e-6, float((k_scaled[-1] - k_scaled[0]) / max(1e-6, m_a[-1] - m_a[0])))
        k0 = min(ub_kg * 0.99, max(0.0, float(k_scaled[0] - slope0 * m_a[0])))
        x0 = np.array([k0, slope0, alpha0], dtype=np.float64)

        def _resid(params: np.ndarray) -> np.ndarray:
            kg, a_n0, al = params
            return (kg + a_n0 * (m_fit ** al)) - k_scaled

        res = least_squares(
            _resid,
            x0=x0,
            bounds=([0.0, 0.0, 0.05], [ub_kg, np.inf, 1.0]),
            method="trf",
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    k_global = float(best_res.x[0]) * scale_k
    a_n0 = float(best_res.x[1]) * scale_k
    alpha = float(best_res.x[2])

    report = _bound_report(
        optimizer_values=[float(best_res.x[0]), float(best_res.x[1]), float(best_res.x[2])],
        lower=[0.0, 0.0, 0.05],
        upper=[ub_kg, np.inf, 1.0],
        names=["K_global", "A_n0", "alpha"],
        reported={"K_global": k_global, "A_n0": a_n0, "alpha": alpha},
    )
    metadata = {
        **report,
        "fit_m_values": [int(x) for x in m_fit],
        "probe_n_layers_fitted": probe_depths,
    }
    if report["at_bound"]:
        return {
            **metadata,
            "K_global": None,
            "A_n0": None,
            "alpha": None,
            "fit_r2": None,
            "predictions_all_m": {},
            "blind_extrapolation": {},
        }

    pred_fit = k_global + a_n0 * (m_fit ** alpha)
    ss_res = float(np.sum((k_fit - pred_fit) ** 2))
    ss_tot = float(np.sum((k_fit - np.mean(k_fit)) ** 2))
    r2_fit = 1.0 - ss_res / max(1e-18, ss_tot)

    extrap: dict[str, Any] = {}
    for m_target in extrapolate_m:
        pred_val = float(k_global + a_n0 * (float(m_target) ** alpha))
        row: dict[str, Any] = {"M": int(m_target), "K_reuse_pred_bits": pred_val}
        idx_obs = np.flatnonzero(m_all == float(m_target))
        if idx_obs.size > 0:
            obs_val = float(k_all[int(idx_obs[0])])
            row["K_reuse_obs_bits"] = obs_val
            row["relative_error"] = (pred_val - obs_val) / max(1e-12, obs_val)
        extrap[str(int(m_target))] = row

    all_pred = k_global + a_n0 * (m_all ** alpha)
    return {
        **metadata,
        "K_global": k_global,
        "A_n0": a_n0,
        "alpha": alpha,
        "fit_r2": float(r2_fit),
        "predictions_all_m": {str(int(m)): float(p) for m, p in zip(m_all, all_pred)},
        "blind_extrapolation": extrap,
    }


def fit_separated_cluster_power_law(
    m_values: Sequence[int | float],
    k_cluster_bits: Sequence[float],
    *,
    probe_n_layers: Sequence[int] | None,
    fit_min_m: int = 1,
    fit_max_m: int | None = None,
    extrapolate_m: Sequence[int] = (128, 256, 512, 1024),
) -> dict[str, Any]:
    """Fit pure separated cluster power law K_cluster(M) = A_n0 * M^alpha directly (no continuous K_global offset).

    ``probe_n_layers`` and the bound-pinning contract match ``fit_inter_cluster_power_law``. Note that
    ``alpha_loglog`` is an unbounded log-log OLS readout and therefore stays available as an estimate
    even when the bounded ``alpha`` is refused.
    """
    m_all = np.asarray(m_values, dtype=np.float64)
    k_all = np.asarray(k_cluster_bits, dtype=np.float64)
    if m_all.size != k_all.size:
        raise ValueError(f"m_values size {m_all.size} != k_cluster_bits size {k_all.size}")
    if not (np.all(np.isfinite(m_all)) and np.all(m_all > 0.0)):
        raise ValueError("m_values must be finite and strictly positive")
    if not (np.all(np.isfinite(k_all)) and np.all(k_all >= 0.0)):
        raise ValueError("k_cluster_bits must be finite and non-negative")

    order_all = np.argsort(m_all, kind="mergesort")
    m_all = m_all[order_all]
    k_all = k_all[order_all]

    if fit_max_m is not None:
        mask_fit = (m_all >= float(fit_min_m)) & (m_all <= float(fit_max_m))
    else:
        mask_fit = m_all >= float(fit_min_m)
    m_fit = m_all[mask_fit]
    k_fit = k_all[mask_fit]
    if m_fit.size < 2:
        raise ValueError(f"Need at least 2 M tiers in [{fit_min_m}, {fit_max_m}] to fit A_n0 * M^alpha, got {m_fit.size}")
    probe_depths = _require_uniform_probe_depth(
        probe_n_layers,
        m_all,
        mask_fit,
        order=order_all,
        x_name="M",
        fit_name="fit_separated_cluster_power_law",
    )

    # Log-log OLS closed-form fit on strictly positive entries (for init and scale-invariant alpha readout)
    pos = k_fit > 0.0
    if int(np.sum(pos)) >= 2:
        log_m = np.log(m_fit[pos])
        log_k = np.log(k_fit[pos])
        alpha_loglog, intercept_log = np.polyfit(log_m, log_k, 1)
        alpha_loglog_f = float(alpha_loglog)
        a_loglog = float(np.exp(intercept_log))
    else:
        alpha_loglog_f = 0.7
        a_loglog = max(1e-6, float(np.mean(k_fit)))

    scale_k = max(1.0, float(np.max(k_fit)))
    k_scaled = k_fit / scale_k

    best_res = None
    inits = sorted({0.45, 0.70, 0.95, float(np.clip(alpha_loglog_f, 0.08, 0.98))})
    for alpha0 in inits:
        a0 = max(1e-9, float(np.mean(k_scaled / (m_fit ** alpha0))))
        res = least_squares(
            lambda params: (params[0] * (m_fit ** params[1])) - k_scaled,
            x0=np.array([a0, alpha0], dtype=np.float64),
            bounds=([0.0, 0.05], [np.inf, 1.05]),
            method="trf",
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    a_n0 = float(best_res.x[0]) * scale_k
    alpha = float(best_res.x[1])

    report = _bound_report(
        optimizer_values=[float(best_res.x[0]), float(best_res.x[1])],
        lower=[0.0, 0.05],
        upper=[np.inf, 1.05],
        names=["A_n0", "alpha"],
        reported={"A_n0": a_n0, "alpha": alpha},
    )
    metadata = {
        **report,
        "alpha_loglog": alpha_loglog_f,
        "A_n0_loglog": a_loglog,
        "fit_m_values": [int(x) for x in m_fit],
        "probe_n_layers_fitted": probe_depths,
    }
    if report["at_bound"]:
        return {
            **metadata,
            "A_n0": None,
            "alpha": None,
            "fit_r2": None,
            "predictions_all_m": {},
            "blind_extrapolation": {},
        }

    pred_fit = a_n0 * (m_fit ** alpha)
    ss_res = float(np.sum((k_fit - pred_fit) ** 2))
    ss_tot = float(np.sum((k_fit - np.mean(k_fit)) ** 2))
    r2_fit = 1.0 - ss_res / max(1e-18, ss_tot)

    extrap: dict[str, Any] = {}
    for m_target in extrapolate_m:
        pred_val = float(a_n0 * (float(m_target) ** alpha))
        row: dict[str, Any] = {"M": int(m_target), "K_cluster_pred_bits": pred_val}
        idx_obs = np.flatnonzero(m_all == float(m_target))
        if idx_obs.size > 0:
            obs_val = float(k_all[int(idx_obs[0])])
            row["K_cluster_obs_bits"] = obs_val
            row["relative_error"] = (pred_val - obs_val) / max(1e-12, obs_val)
        extrap[str(int(m_target))] = row

    all_pred = a_n0 * (m_all ** alpha)
    return {
        **metadata,
        "A_n0": a_n0,
        "alpha": alpha,
        "fit_r2": float(r2_fit),
        "predictions_all_m": {str(int(m)): float(p) for m, p in zip(m_all, all_pred)},
        "blind_extrapolation": extrap,
    }


def _fit_clarke_barron_curve(
    n_arr: np.ndarray,
    k_clust: np.ndarray,
    *,
    fixed_m: int,
    alpha: float,
) -> dict[str, Any]:
    """Fit Clarke-Barron saturation A * M^alpha * s(n)^alpha with s(n) = ln(n) / (ln(n) + kappa)."""
    m_pow = float(fixed_m) ** float(alpha)
    a_s_alpha = k_clust / m_pow  # = A * s(n)^alpha
    raw_prod = np.power(np.maximum(0.0, a_s_alpha), 1.0 / float(alpha))  # = A^{1/alpha} * s(n)

    log_n = np.log(np.maximum(1.0, n_arr))
    pos_mask = n_arr > 1.0
    scale_c = max(1.0, float(np.max(k_clust)))
    k_clust_scaled = k_clust / scale_c
    a_init_scaled = max(1e-5, float(np.max(a_s_alpha)) * 1.15 / scale_c)

    def _resid_bits(params: np.ndarray) -> np.ndarray:
        a_scaled, kappa = params
        s_pred = np.where(log_n > 0.0, log_n / (log_n + kappa), 0.0)
        return (a_scaled * m_pow * np.power(s_pred, float(alpha))) - k_clust_scaled

    best = None
    for kappa0 in (1.0, 2.5, 5.0):
        res = least_squares(
            _resid_bits,
            x0=np.array([a_init_scaled, kappa0], dtype=np.float64),
            bounds=([1e-9, 0.05], [np.inf, 100.0]),
            method="trf",
        )
        if best is None or res.cost < best.cost:
            best = res

    assert best is not None
    a_asymp = float(best.x[0]) * scale_c
    kappa = float(best.x[1])
    report = _bound_report(
        optimizer_values=[float(best.x[0]), float(best.x[1])],
        lower=[1e-9, 0.05],
        upper=[np.inf, 100.0],
        names=["A_asymptotic_bits_per_cluster", "kappa_log_saturation"],
        reported={"A_asymptotic_bits_per_cluster": a_asymp, "kappa_log_saturation": kappa},
    )
    n1_idx = np.flatnonzero(n_arr == 1.0)
    k_at_1 = float(k_clust[int(n1_idx[0])]) if n1_idx.size > 0 else None
    if report["at_bound"]:
        return {
            **report,
            "A_asymptotic_bits_per_cluster": None,
            "kappa_log_saturation": None,
            "fit_r2": None,
            "s_at_n1": None,
            "K_cluster_at_n1_bits": k_at_1,
            "s_empirical": [None] * n_arr.size,
            "s_fit": [None] * n_arr.size,
        }

    a_eff = float(a_asymp ** (1.0 / float(alpha)))

    s_empirical = raw_prod / max(1e-18, a_eff)
    s_fit = np.where(log_n > 0.0, log_n / (log_n + kappa), 0.0)

    s_at_1 = float(s_empirical[int(n1_idx[0])]) if n1_idx.size > 0 else None

    pred_k_clust = a_asymp * m_pow * np.power(s_fit, float(alpha))
    ss_res = float(np.sum((k_clust - pred_k_clust) ** 2))
    ss_tot = float(np.sum((k_clust - np.mean(k_clust)) ** 2))
    fit_r2 = 1.0 - ss_res / max(1e-18, ss_tot) if pos_mask.any() else 0.0
    return {
        **report,
        "A_asymptotic_bits_per_cluster": a_asymp,
        "kappa_log_saturation": kappa,
        "fit_r2": float(fit_r2),
        "s_at_n1": s_at_1,
        "K_cluster_at_n1_bits": k_at_1,
        "s_empirical": s_empirical,
        "s_fit": s_fit,
    }


def solve_intra_cluster_saturation(
    n_values: Sequence[int],
    k_reuse_bits: Sequence[float],
    *,
    probe_n_layers: Sequence[int] | None,
    fixed_m: int,
    k_global: float,
    alpha: float,
    k_cluster_direct_bits: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Solve s(n) across n={1..256} at fixed M on both [K_reuse - K_global]_+ and optional F-separated K_cluster(n).

    ``probe_n_layers`` and the bound-pinning contract match ``fit_inter_cluster_power_law``.
    """
    if int(fixed_m) < 1:
        raise ValueError(f"fixed_m must be >= 1, got {fixed_m}")
    if alpha is None or k_global is None:
        raise ValueError(
            "solve_intra_cluster_saturation requires interior (K_global, alpha) estimates; received "
            f"K_global={k_global!r}, alpha={alpha!r}. A None value means the upstream Eq. (5) fit "
            "refused that parameter as bound-pinned - see its bound_diagnostics."
        )
    if not (0.0 < float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in (0.0, 1.0], got {alpha}")
    if float(k_global) < 0.0 or not np.isfinite(float(k_global)):
        raise ValueError(f"k_global must be finite and non-negative, got {k_global}")

    n_arr = np.asarray(n_values, dtype=np.float64)
    k_arr = np.asarray(k_reuse_bits, dtype=np.float64)
    if n_arr.size != k_arr.size or n_arr.size < 3:
        raise ValueError("Need at least 3 n tiers to fit intra-cluster saturation s(n)")
    if not (np.all(np.isfinite(n_arr)) and np.all(n_arr >= 1.0)):
        raise ValueError("n_values must be finite integers >= 1")
    if not (np.all(np.isfinite(k_arr)) and np.all(k_arr >= 0.0)):
        raise ValueError("k_reuse_bits must be finite and non-negative")

    order = np.argsort(n_arr, kind="mergesort")
    n_arr = n_arr[order]
    k_arr = k_arr[order]
    probe_depths = _require_uniform_probe_depth(
        probe_n_layers,
        n_arr,
        np.ones_like(n_arr, dtype=bool),
        order=order,
        x_name="n",
        fit_name="solve_intra_cluster_saturation",
    )

    k_clust = np.maximum(0.0, k_arr - float(k_global))
    fit_sub = _fit_clarke_barron_curve(n_arr, k_clust, fixed_m=int(fixed_m), alpha=float(alpha))

    out: dict[str, Any] = {
        "fixed_M": int(fixed_m),
        "K_global": float(k_global),
        "alpha": float(alpha),
        "probe_n_layers_fitted": probe_depths,
        "A_asymptotic_bits_per_cluster": fit_sub["A_asymptotic_bits_per_cluster"],
        "kappa_log_saturation": fit_sub["kappa_log_saturation"],
        "fit_r2": fit_sub["fit_r2"],
        "at_bound": fit_sub["at_bound"],
        "at_bound_parameters": fit_sub["at_bound_parameters"],
        "bound_diagnostics": fit_sub["bound_diagnostics"],
        "s_at_n1": fit_sub["s_at_n1"],
        "K_cluster_excess_at_n1_bits": fit_sub["K_cluster_at_n1_bits"],
        "by_n": [
            {
                "n": int(n_v),
                "K_reuse_obs_bits": float(k_v),
                "s_n_empirical": float(s_e) if s_e is not None else None,
                "s_n_clarke_barron_fit": float(s_f) if s_f is not None else None,
            }
            for n_v, k_v, s_e, s_f in zip(n_arr, k_arr, fit_sub["s_empirical"], fit_sub["s_fit"])
        ],
    }

    if k_cluster_direct_bits is not None:
        kd_arr = np.asarray(k_cluster_direct_bits, dtype=np.float64)
        if kd_arr.size != n_arr.size:
            raise ValueError(f"k_cluster_direct_bits size {kd_arr.size} != n_values size {n_arr.size}")
        if not (np.all(np.isfinite(kd_arr)) and np.all(kd_arr >= 0.0)):
            raise ValueError("k_cluster_direct_bits must be finite and non-negative")
        kd_arr = kd_arr[order]
        fit_dir = _fit_clarke_barron_curve(n_arr, kd_arr, fixed_m=int(fixed_m), alpha=float(alpha))
        out["direct_k_cluster_fit"] = {
            "fixed_M": int(fixed_m),
            "alpha": float(alpha),
            "probe_n_layers_fitted": probe_depths,
            "A_asymptotic_bits_per_cluster": fit_dir["A_asymptotic_bits_per_cluster"],
            "kappa_log_saturation": fit_dir["kappa_log_saturation"],
            "fit_r2": fit_dir["fit_r2"],
            "at_bound": fit_dir["at_bound"],
            "at_bound_parameters": fit_dir["at_bound_parameters"],
            "bound_diagnostics": fit_dir["bound_diagnostics"],
            "s_at_n1": fit_dir["s_at_n1"],
            "K_cluster_at_n1_bits": fit_dir["K_cluster_at_n1_bits"],
            "by_n": [
                {
                    "n": int(n_v),
                    "K_cluster_obs_bits": float(kc_v),
                    "s_n_empirical": float(s_e) if s_e is not None else None,
                    "s_n_clarke_barron_fit": float(s_f) if s_f is not None else None,
                }
                for n_v, kc_v, s_e, s_f in zip(n_arr, kd_arr, fit_dir["s_empirical"], fit_dir["s_fit"])
            ],
        }
    return out


def predict_corpus_k_reuse(
    cluster_counts: Sequence[int] | np.ndarray,
    *,
    k_global: float,
    a_asymp: float,
    alpha: float,
    kappa: float,
) -> dict[str, float]:
    """Evaluate closed-form Eq. (1) + Eq. (5): K_reuse = K_global + A * (sum_{m=1}^M s(n_m))^alpha."""
    counts = np.asarray(cluster_counts, dtype=np.float64)
    counts = counts[counts >= 1.0]
    if counts.size == 0:
        raise ValueError("cluster_counts must contain at least one non-empty cluster")
    missing = [
        nm
        for nm, vl in (("k_global", k_global), ("a_asymp", a_asymp), ("alpha", alpha), ("kappa", kappa))
        if vl is None
    ]
    if missing:
        raise ValueError(
            f"predict_corpus_k_reuse received None for {missing}; a None Eq. (5) parameter means the "
            "upstream fit refused it as bound-pinned (see its bound_diagnostics), so no corpus "
            "prediction can be formed from it."
        )
    if not (0.0 < float(alpha) <= 1.0) or float(kappa) <= 0.0 or float(a_asymp) < 0.0 or float(k_global) < 0.0:
        raise ValueError("Invalid Eq. (5) parameters for predict_corpus_k_reuse")
    log_n = np.log(counts)
    s_vals = np.where(counts > 1.0, log_n / (log_n + float(kappa)), 0.0)
    eff_m = float(np.sum(s_vals))
    k_cluster = float(a_asymp) * (eff_m ** float(alpha)) if eff_m > 0.0 else 0.0
    k_reuse = float(k_global) + k_cluster
    return {
        "M_clusters": float(counts.size),
        "effective_saturated_clusters": eff_m,
        "K_global": float(k_global),
        "K_cluster": k_cluster,
        "K_reuse": k_reuse,
    }


def compute_conditional_demand_reduction(
    uncond_k_reuse_bits: float,
    cond_k_reuse_bits: float,
    deranged_k_reuse_bits: float | None = None,
) -> dict[str, Any]:
    """Compute Eq. (7) conditional demand reduction Delta K_cond = K_reuse(Y) - K_reuse(Y | X) in bits.

    Conditioning cannot lengthen a description, so Eq. (7) requires K_reuse(Y | X) <= K_reuse(Y). When
    the measured pair violates that, ``delta_K_cond`` and ``relative_reduction`` are refused (set to
    ``None``) and ``chain_rule_violation`` records the pair, because the difference of two prequential
    integrals each normalised to its own endpoint loss is not a conditional description length: a
    model that learns more sits further above its own endpoint and so integrates to more bits, in
    the opposite direction to the chain rule. The two measured values are kept verbatim.
    """
    k_u = float(uncond_k_reuse_bits)
    k_c = float(cond_k_reuse_bits)
    delta_k = k_u - k_c
    violated = bool(k_c > k_u * (1.0 + 1e-9) + 1e-9)
    out: dict[str, Any] = {
        "K_reuse_uncond_bits": k_u,
        "K_reuse_cond_bits": k_c,
        "delta_K_cond": None if violated else delta_k,
        "relative_reduction": None if violated else delta_k / max(1e-12, k_u),
        "chain_rule_violation": (
            {
                "invariant": "K_reuse(Y | X) <= K_reuse(Y)",
                "K_reuse_uncond_bits": k_u,
                "K_reuse_cond_bits": k_c,
                "excess_bits": k_c - k_u,
                "excess_relative": (k_c - k_u) / max(1e-12, k_u),
                "reason": (
                    "Conditional prequential demand exceeds the unconditional one. Each integral is "
                    "normalised to its own endpoint loss, so the two are not on a common code-length "
                    "scale and their difference is not Delta K_cond."
                ),
            }
            if violated
            else None
        ),
    }
    if deranged_k_reuse_bits is not None:
        k_d = float(deranged_k_reuse_bits)
        out["K_reuse_deranged_bits"] = k_d
        out["deranged_minus_uncond_bits"] = k_d - k_u
    return out


def fit_cluster_free_power_law(
    d_values: Sequence[int | float],
    k_reuse_bits: Sequence[float],
    *,
    probe_n_layers: Sequence[int] | None,
    fit_max_d: int | float | None = None,
    extrapolate_d: Sequence[int | float] = (25_000_000,),
) -> dict[str, Any]:
    """Fit Eq. (6) passive-sampling power law: K_reuse(D) = K_global + B * D^beta (0 < beta <= 1).

    ``probe_n_layers`` and the bound-pinning contract match ``fit_inter_cluster_power_law``.
    """
    d_all = np.asarray(d_values, dtype=np.float64)
    k_all = np.asarray(k_reuse_bits, dtype=np.float64)
    if d_all.size != k_all.size:
        raise ValueError(f"d_values size {d_all.size} != k_reuse_bits size {k_all.size}")
    if not (np.all(np.isfinite(d_all)) and np.all(d_all > 0.0)):
        raise ValueError("d_values must be finite and strictly positive")
    if not (np.all(np.isfinite(k_all)) and np.all(k_all >= 0.0)):
        raise ValueError("k_reuse_bits must be finite and non-negative")

    order = np.argsort(d_all, kind="mergesort")
    d_all = d_all[order]
    k_all = k_all[order]

    mask_fit = (d_all <= float(fit_max_d)) if fit_max_d is not None else np.ones_like(d_all, dtype=bool)
    d_fit = d_all[mask_fit]
    k_fit = k_all[mask_fit]
    if d_fit.size < 3:
        raise ValueError(f"Need at least 3 D tiers <= {fit_max_d} to fit Eq. (6) (K_global, B, beta), got {d_fit.size}")
    probe_depths = _require_uniform_probe_depth(
        probe_n_layers,
        d_all,
        mask_fit,
        order=order,
        x_name="D",
        fit_name="fit_cluster_free_power_law",
    )

    d_ref = float(d_fit[0])
    u_fit = d_fit / d_ref
    scale_k = max(1.0, float(np.max(k_fit)))
    k_scaled = k_fit / scale_k
    ub_kg = float(np.max(k_scaled)) + 1e-6

    best_res = None
    for beta0 in (0.35, 0.55, 0.75, 0.90):
        u_b = u_fit ** beta0
        b0 = max(1e-6, float((k_scaled[-1] - k_scaled[0]) / max(1e-6, u_b[-1] - u_b[0])))
        k0 = min(ub_kg * 0.99, max(0.0, float(k_scaled[0] - b0 * u_b[0])))
        res = least_squares(
            lambda p: (p[0] + p[1] * (u_fit ** p[2])) - k_scaled,
            x0=np.array([k0, b0, beta0], dtype=np.float64),
            bounds=([0.0, 0.0, 0.05], [ub_kg, np.inf, 1.0]),
            method="trf",
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    k_global = float(best_res.x[0]) * scale_k
    b_scaled = float(best_res.x[1]) * scale_k
    beta = float(best_res.x[2])
    b_coeff = b_scaled / (d_ref ** beta)

    report = _bound_report(
        optimizer_values=[float(best_res.x[0]), float(best_res.x[1]), float(best_res.x[2])],
        lower=[0.0, 0.0, 0.05],
        upper=[ub_kg, np.inf, 1.0],
        names=["K_global", "B", "beta"],
        reported={"K_global": k_global, "B": b_coeff, "beta": beta},
    )
    metadata = {
        **report,
        "fit_d_values": [int(round(float(x))) for x in d_fit],
        "probe_n_layers_fitted": probe_depths,
    }
    if report["at_bound"]:
        return {
            **metadata,
            "K_global": None,
            "B": None,
            "beta": None,
            "fit_r2": None,
            "predictions_all_d": {},
            "blind_extrapolation": {},
        }

    pred_fit = k_global + b_coeff * (d_fit ** beta)
    ss_res = float(np.sum((k_fit - pred_fit) ** 2))
    ss_tot = float(np.sum((k_fit - np.mean(k_fit)) ** 2))
    r2_fit = 1.0 - ss_res / max(1e-18, ss_tot)

    extrap: dict[str, Any] = {}
    for d_t in extrapolate_d:
        d_f = float(d_t)
        pred_v = float(k_global + b_coeff * (d_f ** beta))
        row: dict[str, Any] = {"D_tokens": int(round(d_f)), "K_reuse_pred_bits": pred_v}
        idx_obs = np.flatnonzero(np.isclose(d_all, d_f, rtol=1e-4, atol=1.0))
        if idx_obs.size > 0:
            obs_v = float(k_all[int(idx_obs[0])])
            row["K_reuse_obs_bits"] = obs_v
            row["relative_error"] = (pred_v - obs_v) / max(1e-12, obs_v)
        extrap[str(int(round(d_f)))] = row

    all_pred = k_global + b_coeff * (d_all ** beta)
    return {
        **metadata,
        "K_global": k_global,
        "B": b_coeff,
        "beta": beta,
        "fit_r2": float(r2_fit),
        "predictions_all_d": {str(int(round(float(d)))): float(p) for d, p in zip(d_all, all_pred)},
        "blind_extrapolation": extrap,
    }


def evaluate_distribution_pruning(
    pruned_cluster_counts: Sequence[int] | np.ndarray,
    d_pruned_tokens: float,
    k_reuse_obs_bits: float,
    *,
    cluster_fit_params: dict[str, float],
    cluster_free_fit_params: dict[str, float],
    unpruned_d_tokens: float | None = None,
    unpruned_k_reuse_bits: float | None = None,
    unpruned_matched_d_tokens: float | None = None,
    unpruned_matched_k_reuse_bits: float | None = None,
) -> dict[str, Any]:
    """Compare Eq. (5) clustered vs Eq. (6) passive power-law vs matched-D unpruned control against pruned K_reuse."""
    eq5 = predict_corpus_k_reuse(
        pruned_cluster_counts,
        k_global=float(cluster_fit_params["K_global"]),
        a_asymp=float(cluster_fit_params["A_asymptotic_bits_per_cluster"]),
        alpha=float(cluster_fit_params["alpha"]),
        kappa=float(cluster_fit_params["kappa_log_saturation"]),
    )
    k_eq5 = float(eq5["K_reuse"])
    cf_missing = [nm for nm in ("K_global", "B", "beta") if cluster_free_fit_params.get(nm) is None]
    if cf_missing:
        raise ValueError(
            f"evaluate_distribution_pruning received None for Eq. (6) parameters {cf_missing}; the "
            "upstream cluster-free fit refused them as bound-pinned (see its bound_diagnostics), so "
            "no Eq. (6) comparison baseline can be formed."
        )
    k_eq6 = float(cluster_free_fit_params["K_global"]) + float(cluster_free_fit_params["B"]) * (
        float(d_pruned_tokens) ** float(cluster_free_fit_params["beta"])
    )
    k_obs = float(k_reuse_obs_bits)
    out: dict[str, Any] = {
        "D_pruned_tokens": float(d_pruned_tokens),
        "M_clusters": int(eq5["M_clusters"]),
        "effective_saturated_clusters": float(eq5["effective_saturated_clusters"]),
        "K_reuse_obs_bits": k_obs,
        "K_reuse_eq5_pred_bits": k_eq5,
        "K_reuse_eq6_pred_bits": k_eq6,
        "eq5_relative_error": (k_eq5 - k_obs) / max(1e-12, k_obs),
        "eq6_relative_error": (k_eq6 - k_obs) / max(1e-12, k_obs),
        "eq5_beats_eq6": bool(abs(k_eq5 - k_obs) < abs(k_eq6 - k_obs)),
    }
    if unpruned_d_tokens is not None and float(unpruned_d_tokens) > 0.0:
        out["token_retention_ratio"] = float(d_pruned_tokens) / float(unpruned_d_tokens)
    if unpruned_k_reuse_bits is not None and float(unpruned_k_reuse_bits) > 0.0:
        out["demand_retention_ratio"] = k_obs / float(unpruned_k_reuse_bits)
    if unpruned_matched_d_tokens is not None:
        out["D_unpruned_matched_tokens"] = float(unpruned_matched_d_tokens)
    if unpruned_matched_k_reuse_bits is not None:
        k_um = float(unpruned_matched_k_reuse_bits)
        out["K_reuse_unpruned_matched_bits"] = k_um
        out["pruned_minus_unpruned_matched_bits"] = k_obs - k_um
        out["pruned_over_unpruned_matched_ratio"] = k_obs / max(1e-12, k_um)
    return out
