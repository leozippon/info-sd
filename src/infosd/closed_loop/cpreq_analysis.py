"""Objective continuous broken-stick knee regression and c_preq cross-scale invariance analysis (Eq. 14 & Eq. 16)."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .backbone import H_0
from .prequential import (
    _integrate_trapezoidal_gated_bits,
    _mean_and_se,
    recompute_7pass_nodal_trapezoid_from_receipt,
)


def _eval_broken_stick_sse(
    ln_p: np.ndarray,
    y: np.ndarray,
    ln_p_star: float,
) -> tuple[float, float, float]:
    """Closed-form OLS for y(x) = delta_h_max - b * max(0, ln_p_star - x) with b >= 0.

    Returns (sse, delta_h_max, b_slope).
    """
    # Let u = -max(0, ln_p_star - x) <= 0, so y = delta_h_max + b * u with b >= 0.
    u = -np.maximum(0.0, float(ln_p_star) - ln_p)
    u_mean = float(np.mean(u))
    y_mean = float(np.mean(y))
    du = u - u_mean
    suu = float(np.sum(du * du))
    if suu <= 1e-18:
        b = 0.0
        dh_max = y_mean
    else:
        b = max(0.0, float(np.sum(du * (y - y_mean))) / suu)
        dh_max = y_mean - b * u_mean
    resid = y - (dh_max + b * u)
    return float(np.sum(resid * resid)), float(dh_max), float(b)


def _minimize_scalar_bounded(fn: Any, lo: float, hi: float) -> tuple[float, float]:
    """Minimize scalar function on [lo, hi] via scipy.optimize.minimize_scalar with golden-section fallback."""
    if hi <= lo + 1e-15:
        x_mid = 0.5 * (lo + hi)
        return x_mid, float(fn(x_mid))
    try:
        from scipy.optimize import minimize_scalar

        res = minimize_scalar(fn, bounds=(float(lo), float(hi)), method="bounded", options={"xatol": 1e-9})
        return float(res.x), float(res.fun)
    except Exception:
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        a, b = float(lo), float(hi)
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc, fd = float(fn(c)), float(fn(d))
        for _ in range(60):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = float(fn(c))
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = float(fn(d))
        x_best = 0.5 * (a + b)
        return x_best, float(fn(x_best))


def _estimate_p_bifurcation_cal(
    p_sorted: np.ndarray,
    dcal_sorted: np.ndarray,
    *,
    min_under_points: int = 3,
    delta_above_floor: float = 0.03,
    fallback_threshold: float = 0.05,
) -> dict[str, Any]:
    """Log-linear interpolated P where delta_cal_H crosses noise_floor + 0.03 (fallback 0.05 bits/res)."""
    n_floor = max(1, min(int(min_under_points), int(dcal_sorted.size)))
    noise_floor = float(np.median(dcal_sorted[:n_floor]))
    primary_thr = noise_floor + float(delta_above_floor)

    def _cross(thr: float) -> float | None:
        above = np.flatnonzero(dcal_sorted >= thr)
        if above.size == 0:
            return None
        idx = int(above[0])
        if idx == 0:
            return float(p_sorted[0])
        y0, y1 = float(dcal_sorted[idx - 1]), float(dcal_sorted[idx])
        lx0, lx1 = math.log(float(p_sorted[idx - 1])), math.log(float(p_sorted[idx]))
        if y1 <= y0 + 1e-12:
            return float(p_sorted[idx])
        frac = min(1.0, max(0.0, (thr - y0) / (y1 - y0)))
        return float(math.exp(lx0 + frac * (lx1 - lx0)))

    p_bif = _cross(primary_thr)
    thr_used = primary_thr
    if p_bif is None and abs(primary_thr - float(fallback_threshold)) > 1e-9:
        p_bif = _cross(float(fallback_threshold))
        if p_bif is not None:
            thr_used = float(fallback_threshold)
    return {
        "P_bifurcation_cal": p_bif,
        "noise_floor_delta_cal": noise_floor,
        "threshold_used": float(thr_used),
    }


def fit_broken_stick_knee(
    p_params: Sequence[float] | np.ndarray,
    delta_h_values: Sequence[float] | np.ndarray,
    delta_cal_values: Sequence[float] | np.ndarray | None = None,
    *,
    min_under_points: int = 3,
    min_over_points: int = 2,
    n_grid: int = 2000,
    n_bootstrap: int = 400,
    seed: int = 20261213,
    trailing_gains: Sequence[float] | np.ndarray | None = None,
    exclude_min_p_sensitivity: bool = True,
) -> dict[str, Any]:
    """Fit continuous broken-stick model delta_h(P) = delta_h_max - b * [ln P* - ln P]_+ (b > 0).

    Minimizes SSE over continuous ln P* via dense 2,000-point grid search + bounded scalar refinement,
    enforcing at least ``min_under_points`` scales <= P* and ``min_over_points`` scales >= P*.
    """
    p_arr = np.asarray(p_params, dtype=np.float64)
    y_arr = np.asarray(delta_h_values, dtype=np.float64)
    if p_arr.shape != y_arr.shape or p_arr.ndim != 1:
        raise ValueError("p_params and delta_h_values must be 1D arrays of identical length")
    dcal_arr = (
        np.asarray(delta_cal_values, dtype=np.float64)
        if delta_cal_values is not None
        else None
    )
    tg_arr = (
        np.asarray(trailing_gains, dtype=np.float64)
        if trailing_gains is not None
        else None
    )
    if dcal_arr is not None and dcal_arr.shape != p_arr.shape:
        raise ValueError("delta_cal_values must match p_params shape")
    if tg_arr is not None and tg_arr.shape != p_arr.shape:
        raise ValueError("trailing_gains must match p_params shape")

    mask = np.isfinite(p_arr) & (p_arr > 0.0) & np.isfinite(y_arr)
    p_arr = p_arr[mask]
    y_arr = y_arr[mask]
    if dcal_arr is not None:
        dcal_arr = dcal_arr[mask]
    if tg_arr is not None:
        tg_arr = tg_arr[mask]

    n = int(p_arr.size)
    min_u = max(2, int(min_under_points))
    min_o = max(1, int(min_over_points))
    if n < min_u + min_o:
        raise ValueError(
            f"fit_broken_stick_knee requires at least min_under_points + min_over_points = {min_u + min_o} points, got {n}"
        )

    order = np.argsort(p_arr)
    p_s = p_arr[order]
    y_s = y_arr[order]
    ln_p = np.log(p_s)
    if dcal_arr is not None:
        dcal_s = dcal_arr[order]
    else:
        dcal_s = None
    if tg_arr is not None:
        tg_s = tg_arr[order]
    else:
        tg_s = None

    # Valid continuous knot interval guaranteeing >= min_u points <= P* and >= min_o points >= P*
    lo_knot = float(ln_p[min_u - 1])
    hi_knot = float(ln_p[n - min_o])
    if hi_knot <= lo_knot + 1e-12:
        raise ValueError("Degenerate parameter scale range for broken-stick knot interval")

    def _fit_on_xy(lx: np.ndarray, yy: np.ndarray, lo_k: float, hi_k: float, grid_n: int) -> tuple[float, float, float, float]:
        grid = np.linspace(lo_k, hi_k, max(32, int(grid_n)))
        sse_vals = np.empty(grid.size, dtype=np.float64)
        for idx_g, g_k in enumerate(grid):
            sse_vals[idx_g] = _eval_broken_stick_sse(lx, yy, float(g_k))[0]
        bi = int(np.argmin(sse_vals))
        sub_lo = float(grid[max(0, bi - 2)])
        sub_hi = float(grid[min(grid.size - 1, bi + 2)])
        best_k, _ = _minimize_scalar_bounded(lambda k: _eval_broken_stick_sse(lx, yy, float(k))[0], sub_lo, sub_hi)
        best_sse, best_dh, best_b = _eval_broken_stick_sse(lx, yy, best_k)
        return best_k, best_sse, best_dh, best_b

    ln_p_star, best_sse, dh_max, b_slope = _fit_on_xy(ln_p, y_s, lo_knot, hi_knot, n_grid)
    p_star = float(math.exp(ln_p_star))
    a_intercept = float(dh_max - b_slope * ln_p_star)

    y_hat = dh_max - b_slope * np.maximum(0.0, ln_p_star - ln_p)
    y_mean = float(np.mean(y_s))
    sst = float(np.sum((y_s - y_mean) ** 2))
    r2_global = 1.0 - (best_sse / sst) if sst > 1e-18 else 1.0

    under_mask = ln_p <= ln_p_star + 1e-12
    over_mask = ln_p >= ln_p_star - 1e-12
    n_under = int(np.sum(under_mask))
    n_over = int(np.sum(over_mask))
    if n_under >= 2:
        y_u = y_s[under_mask]
        yhat_u = y_hat[under_mask]
        sst_u = float(np.sum((y_u - float(np.mean(y_u))) ** 2))
        sse_u = float(np.sum((y_u - yhat_u) ** 2))
        r2_under = 1.0 - (sse_u / sst_u) if sst_u > 1e-18 else 1.0
    else:
        r2_under = float("nan")

    # Profile-SSE 95% confidence interval + residual bootstrap 95% CI on P*
    ci_prof_lo, ci_prof_hi = p_star, p_star
    if n > 3 and best_sse > 0.0:
        try:
            from scipy.stats import f as f_dist

            f_crit = float(f_dist.ppf(0.95, 1, n - 3))
        except Exception:
            f_crit = 4.0 + 12.0 / float(max(1, n - 3))
        sse_thr = best_sse * (1.0 + f_crit / float(n - 3))
        prof_grid = np.linspace(lo_knot, hi_knot, 400)
        prof_ok = [float(gk) for gk in prof_grid if _eval_broken_stick_sse(ln_p, y_s, float(gk))[0] <= sse_thr]
        if prof_ok:
            ci_prof_lo = float(math.exp(min(prof_ok)))
            ci_prof_hi = float(math.exp(max(prof_ok)))

    ci_boot_lo, ci_boot_hi = p_star, p_star
    if int(n_bootstrap) > 0 and n >= min_u + min_o:
        resid = y_s - y_hat
        if float(np.max(np.abs(resid))) > 1e-12:
            rng = np.random.Generator(np.random.PCG64(int(seed)))
            boot_knots = np.empty(int(n_bootstrap), dtype=np.float64)
            for b_i in range(int(n_bootstrap)):
                # Wild / centered residual bootstrap preserves exact design points ln_p
                signs = rng.choice(np.array([-1.0, 1.0]), size=n)
                y_b = y_hat + resid * signs
                bk, _, _, _ = _fit_on_xy(ln_p, y_b, lo_knot, hi_knot, 200)
                boot_knots[b_i] = bk
            ci_boot_lo = float(math.exp(float(np.percentile(boot_knots, 2.5))))
            ci_boot_hi = float(math.exp(float(np.percentile(boot_knots, 97.5))))

    out: dict[str, Any] = {
        "P_star": p_star,
        "ln_P_star": float(ln_p_star),
        "a_intercept": a_intercept,
        "b_slope": float(b_slope),
        "delta_h_max": float(dh_max),
        "R2": float(r2_global),
        "R2_under": float(r2_under),
        "sse": float(best_sse),
        "rmse": float(math.sqrt(best_sse / float(n))),
        "n_points": n,
        "n_under": n_under,
        "n_over": n_over,
        "P_star_ci95_low": float(min(ci_prof_lo, ci_boot_lo)),
        "P_star_ci95_high": float(max(ci_prof_hi, ci_boot_hi)),
        "P_star_profile_ci95": [ci_prof_lo, ci_prof_hi],
        "P_star_bootstrap_ci95": [ci_boot_lo, ci_boot_hi],
    }

    if dcal_s is not None and np.all(np.isfinite(dcal_s)):
        bif = _estimate_p_bifurcation_cal(p_s, dcal_s, min_under_points=min_u)
        out.update(bif)
    else:
        out["P_bifurcation_cal"] = None

    if tg_s is not None:
        tg_under = tg_s[under_mask]
        tg_fin = tg_under[np.isfinite(tg_under)]
        out["undercapacity_trailing_gain_max"] = float(np.max(tg_fin)) if tg_fin.size > 0 else None
    else:
        out["undercapacity_trailing_gain_max"] = None

    if exclude_min_p_sensitivity and (n - 1) >= (min_u + min_o):
        sub_fit = fit_broken_stick_knee(
            p_s[1:],
            y_s[1:],
            dcal_s[1:] if dcal_s is not None else None,
            min_under_points=min_u,
            min_over_points=min_o,
            n_grid=min(n_grid, 1000),
            n_bootstrap=0,
            exclude_min_p_sensitivity=False,
        )
        out["sensitivity_exclude_smallest_scale"] = {
            "excluded_P": float(p_s[0]),
            "P_star_excl_L1": float(sub_fit["P_star"]),
            "rel_shift_excl_L1": float((sub_fit["P_star"] - p_star) / max(1e-12, p_star)),
            "R2_excl_L1": float(sub_fit["R2"]),
        }
    else:
        out["sensitivity_exclude_smallest_scale"] = None
    return out


def extract_alignment_scale_point(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Extract standardized scale-point metrics from one alignment dynamics JSON receipt."""
    ckpts = sorted(receipt.get("checkpoints") or [], key=lambda c: float(c.get("epoch", 0.0)))
    if not ckpts:
        raise ValueError("Alignment receipt has no checkpoints")

    dh_vals: list[float] = []
    lh_cal_vals: list[float] = []
    dcal_h_vals: list[float] = []
    for c in ckpts:
        lh_cal = float(c.get("L_H_cal", H_0 - float(c.get("delta_h_reuse_cal", c.get("delta_h_reuse", 0.0)))))
        dh_r = float(c.get("delta_h_reuse_cal", c.get("delta_h_reuse", H_0 - lh_cal)))
        dcal_h = float(c.get("delta_cal_H", max(0.0, float(c.get("L_H", lh_cal)) - lh_cal)))
        dh_vals.append(dh_r)
        lh_cal_vals.append(lh_cal)
        dcal_h_vals.append(dcal_h)

    peak_idx = int(np.argmax(dh_vals))
    trailing_gain = float(dh_vals[-1] - dh_vals[-2]) if len(dh_vals) >= 2 else 0.0
    return {
        "group_name": str(receipt.get("group_name", "")),
        "objective": str(receipt.get("objective", "mlm_15")),
        "n_layers": int(receipt["n_layers"]),
        "P": int(receipt["P"]),
        "D": int(receipt.get("D", 0)),
        "total_epochs": int(receipt.get("total_epochs", 150)),
        "peak_delta_h_reuse_cal": float(dh_vals[peak_idx]),
        "peak_epoch": float(ckpts[peak_idx].get("epoch", 0.0)),
        "final_delta_h_reuse_cal": float(dh_vals[-1]),
        "best_L_H_cal": float(min(lh_cal_vals)),
        "final_delta_cal_H": float(dcal_h_vals[-1]),
        "max_delta_cal_H": float(max(dcal_h_vals)),
        "final_delta_cal_F": float(ckpts[-1].get("delta_cal", 0.0)),
        "trailing_checkpoint_gain": trailing_gain,
        "early_stopped_post_emem": bool(receipt.get("early_stopped_post_emem", False)),
        "n_checkpoints": len(ckpts),
    }


def extract_demand_k_preq(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical nodal-trapezoid K_preq (and stream-chunk diagnostic) from a 7-pass demand receipt."""
    chunks = receipt.get("chunks") or []
    has_nodal_h = bool(chunks) and (
        "L_H_cal_bits_per_res_per_set" in chunks[0] or "L_H_cal_bits_per_res" in chunks[0]
    )
    if has_nodal_h and ("L_D_cal_per_set" in receipt or "L_D_cal" in receipt):
        recomp = recompute_7pass_nodal_trapezoid_from_receipt(dict(receipt))
        k_trap = float(recomp["K_reuse_trapz"])
        k_trap_se = float(recomp["K_reuse_trapz_se_3set"])
        k_global = recomp.get("K_global_trapz")
        k_cluster = recomp.get("K_cluster_trapz")
    else:
        k_trap = float(receipt["K_reuse"])
        k_trap_se = float(receipt.get("K_reuse_se_3set", 0.0))
        k_global = receipt.get("K_global")
        k_cluster = receipt.get("K_cluster")

    k_stream = (
        float(receipt["K_reuse_stream_chunks"])
        if receipt.get("K_reuse_stream_chunks") is not None
        else float(receipt["K_reuse"])
    )
    return {
        "D_tokens": int(receipt.get("D_tokens", 0)),
        "n_layers": int(receipt.get("n_layers", 0)),
        "K_preq": k_trap,
        "K_preq_se_3set": k_trap_se,
        "K_preq_stream_chunks": k_stream,
        "K_global": float(k_global) if k_global is not None else None,
        "K_cluster": float(k_cluster) if k_cluster is not None else None,
        "delta_cal_final": float(receipt.get("delta_cal_final", 0.0)) if receipt.get("delta_cal_final") is not None else None,
        "L_D_cal": float(receipt.get("L_D_cal", receipt.get("L_D", float("nan")))),
        "L_F_cal": float(receipt["L_F_cal"]) if receipt.get("L_F_cal") is not None else None,
    }


def compute_cpreq_and_blind_extrapolation(
    dataset_entries: Mapping[str, Mapping[str, Any]],
    *,
    anchor_id: str | None = None,
) -> dict[str, Any]:
    """Compute c_preq = K_preq / P* across datasets and Eq. (16) blind extrapolation from anchor_id."""
    rows: dict[str, dict[str, Any]] = {}
    for did, ent in dataset_entries.items():
        knee = ent.get("knee_fit")
        dem = ent.get("demand")
        p_star = float(knee["P_star"]) if (knee and knee.get("P_star") is not None) else None
        k_preq = float(dem["K_preq"]) if (dem and dem.get("K_preq") is not None) else None
        k_stream = float(dem["K_preq_stream_chunks"]) if (dem and dem.get("K_preq_stream_chunks") is not None) else None
        c_preq = (k_preq / p_star) if (k_preq is not None and p_star is not None and p_star > 0.0) else None
        c_preq_stream = (k_stream / p_star) if (k_stream is not None and p_star is not None and p_star > 0.0) else None

        probe_check = ent.get("demand_larger_probe")
        probe_ratio = (
            float(probe_check["K_preq"]) / k_preq
            if (probe_check is not None and k_preq is not None and k_preq > 0.0)
            else None
        )
        rows[did] = {
            "dataset_id": did,
            "group": str(ent.get("group", "")),
            "D_tokens": int(dem["D_tokens"]) if dem else int(ent.get("D_tokens", 0)),
            "K_preq": k_preq,
            "K_preq_se_3set": float(dem["K_preq_se_3set"]) if dem else None,
            "K_preq_stream_chunks": k_stream,
            "probe_n_layers": int(dem["n_layers"]) if dem else None,
            "probe_delta_cal_final": dem.get("delta_cal_final") if dem else None,
            "probe_scale_invariance_ratio": probe_ratio,
            "P_star": p_star,
            "P_star_ci95_low": float(knee["P_star_ci95_low"]) if knee else None,
            "P_star_ci95_high": float(knee["P_star_ci95_high"]) if knee else None,
            "P_bifurcation_cal": knee.get("P_bifurcation_cal") if knee else None,
            "knee_R2": float(knee["R2"]) if knee else None,
            "knee_R2_under": float(knee["R2_under"]) if knee else None,
            "c_preq": c_preq,
            "c_preq_stream_chunks": c_preq_stream,
            "P_star_pred_eq16": None,
            "eq16_rel_error": None,
            "eq16_pct_error": None,
        }

    anchor_row = rows.get(anchor_id) if anchor_id is not None else None
    if (
        anchor_row is not None
        and anchor_row["P_star"] is not None
        and anchor_row["K_preq"] is not None
        and anchor_row["K_preq"] > 0.0
    ):
        p0 = float(anchor_row["P_star"])
        k0 = float(anchor_row["K_preq"])
        for r in rows.values():
            if r["K_preq"] is not None:
                p_pred = p0 * (float(r["K_preq"]) / k0)
                r["P_star_pred_eq16"] = float(p_pred)
                if r["P_star"] is not None and r["P_star"] > 0.0:
                    rel = (p_pred - float(r["P_star"])) / float(r["P_star"])
                    r["eq16_rel_error"] = float(rel)
                    r["eq16_pct_error"] = float(100.0 * rel)

    valid_c = [float(r["c_preq"]) for r in rows.values() if r["c_preq"] is not None and math.isfinite(r["c_preq"])]
    c_stats: dict[str, Any] = {}
    if valid_c:
        arr = np.asarray(valid_c, dtype=np.float64)
        mean_c = float(np.mean(arr))
        std_c = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        c_stats = {
            "n_datasets": int(arr.size),
            "c_preq_mean": mean_c,
            "c_preq_std": std_c,
            "c_preq_cv": float(std_c / max(1e-12, mean_c)),
            "c_preq_min": float(np.min(arr)),
            "c_preq_max": float(np.max(arr)),
            "c_preq_max_over_min": float(np.max(arr) / max(1e-12, float(np.min(arr)))),
        }

    return {
        "anchor_id": anchor_id,
        "c_preq_summary": c_stats,
        "by_dataset": rows,
    }


def extract_prefix_node_metrics(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Extract calibrated prefix-node metrics from one single-prefix alignment receipt."""
    ckpts = sorted(receipt.get("checkpoints") or [], key=lambda c: float(c.get("epoch", 0.0)))
    if not ckpts:
        raise ValueError("Prefix-node receipt has no checkpoints")

    lh_vals: list[float] = []
    dcal_h_vals: list[float] = []
    dcal_f_vals: list[float] = []
    for c in ckpts:
        lh_cal = float(c.get("L_H_cal", H_0 - float(c.get("delta_h_reuse_cal", c.get("delta_h_reuse", 0.0)))))
        dcal_h = float(c.get("delta_cal_H", max(0.0, float(c.get("L_H", lh_cal)) - lh_cal)))
        dcal_f = float(c.get("delta_cal", 0.0))
        lh_vals.append(lh_cal)
        dcal_h_vals.append(dcal_h)
        dcal_f_vals.append(dcal_f)

    best_idx = int(np.argmin(lh_vals))
    best_c = ckpts[best_idx]
    lh_best = float(lh_vals[best_idx])

    raw_lh_per = best_c.get("L_H_cal_per_set")
    if isinstance(raw_lh_per, list) and raw_lh_per:
        lh_per_set = [float(x) for x in raw_lh_per]
    else:
        lh_per_set = [lh_best]

    lf_best = float(best_c["L_F_cal"]) if best_c.get("L_F_cal") is not None else None
    raw_lf_per = best_c.get("L_F_cal_per_set")
    if isinstance(raw_lf_per, list) and raw_lf_per:
        lf_per_set: list[float] | None = [float(x) for x in raw_lf_per]
    elif lf_best is not None:
        lf_per_set = [lf_best] * len(lh_per_set)
    else:
        lf_per_set = None

    pl = receipt.get("prefix_ladder") if isinstance(receipt.get("prefix_ladder"), Mapping) else None
    u_tokens = int(pl["actual_tokens"]) if (pl and pl.get("actual_tokens") is not None) else int(receipt.get("D", 0))
    prefix_idx = int(pl["prefix_index"]) if (pl and pl.get("prefix_index") is not None) else None
    num_pref = int(pl["num_prefixes"]) if (pl and pl.get("num_prefixes") is not None) else None
    target_tok = int(pl["target_tokens"]) if (pl and pl.get("target_tokens") is not None) else u_tokens
    full_d = int(pl["full_D_tokens"]) if (pl and pl.get("full_D_tokens") is not None) else u_tokens

    return {
        "prefix_index": prefix_idx,
        "num_prefixes": num_pref,
        "target_tokens": target_tok,
        "u_tokens": u_tokens,
        "full_D_tokens": full_d,
        "n_sequences": int(receipt.get("n_train_sequences", pl.get("n_sequences", 0) if pl else 0)),
        "group_name": str(receipt.get("group_name", "")),
        "objective": str(receipt.get("objective", "mlm_15")),
        "n_layers": int(receipt["n_layers"]),
        "P": int(receipt.get("P", 0)),
        "weight_decay": float(receipt.get("weight_decay", 0.0)),
        "total_epochs": int(receipt.get("total_epochs", 150)),
        "target_tokens_per_step": int(receipt.get("target_tokens_per_step", pl.get("target_tokens_per_step", 65536) if pl else 65536)),
        "L_H_cal": lh_best,
        "L_H_cal_per_set": lh_per_set,
        "L_F_cal_at_best": lf_best,
        "L_F_cal_per_set_at_best": lf_per_set,
        "best_epoch": float(best_c.get("epoch", 0.0)),
        "delta_cal_at_best": float(dcal_h_vals[best_idx]),
        "max_delta_cal": float(max(dcal_h_vals)),
        "delta_cal_F_at_best": float(dcal_f_vals[best_idx]),
        "max_delta_cal_F": float(max(dcal_f_vals)),
        "final_L_H_cal": float(lh_vals[-1]),
        "n_checkpoints": len(ckpts),
    }


def compute_block_ladder_integral(
    nodes: Sequence[Mapping[str, Any]],
    *,
    h_0: float = H_0,
) -> dict[str, Any]:
    """Compute gated nodal-trapezoid K_preq (and 3-set SE + algebraic K_global/K_cluster) from prefix nodes.

    Prepends anchor node ``(u_0 = 0, L_H_cal(0) = h_0)`` and integrates
    ``sum_k 0.5 * (u_{k+1} - u_k) * ([L(u_k) - L(u_K)]_+ + [L(u_{k+1}) - L(u_K)]_+)``.
    """
    if not nodes:
        raise ValueError("Cannot integrate empty block-ladder node list")
    ordered = sorted(nodes, key=lambda n: (int(n["u_tokens"]), int(n.get("prefix_index") or 0)))
    u_pos = [float(n["u_tokens"]) for n in ordered]
    if u_pos[0] <= 0.0:
        raise ValueError(f"Prefix token counts must be strictly positive, got {u_pos[0]}")
    for i in range(1, len(u_pos)):
        if u_pos[i] < u_pos[i - 1]:
            raise ValueError("Prefix token counts must be non-decreasing")

    u_nodes = np.asarray([0.0] + u_pos, dtype=np.float64)
    d_total = float(u_nodes[-1])

    per_set_lists = [
        [float(x) for x in (n.get("L_H_cal_per_set") or [float(n["L_H_cal"])])]
        for n in ordered
    ]
    n_sets = min(len(ps) for ps in per_set_lists)
    if n_sets <= 0:
        raise ValueError("Prefix nodes missing L_H_cal values")

    k_per_set: list[float] = []
    for s_i in range(n_sets):
        lh_nodes = np.asarray([float(h_0)] + [ps[s_i] for ps in per_set_lists], dtype=np.float64)
        l_d_s = float(lh_nodes[-1])
        diff = lh_nodes - l_d_s
        gate = diff > 0.0
        k_per_set.append(_integrate_trapezoidal_gated_bits(u_nodes, diff, gate))

    k_mean, k_se = _mean_and_se(k_per_set)
    lh_mean_nodes = np.asarray([float(h_0)] + [float(n["L_H_cal"]) for n in ordered], dtype=np.float64)
    l_d_mean = float(lh_mean_nodes[-1])
    diff_mean = lh_mean_nodes - l_d_mean
    k_scalar = _integrate_trapezoidal_gated_bits(u_nodes, diff_mean, diff_mean > 0.0)

    # Per-segment contributions (bits) on the mean trajectory
    seg_bits: list[float] = []
    for i in range(len(u_nodes) - 1):
        du = float(u_nodes[i + 1] - u_nodes[i])
        y0 = max(0.0, float(diff_mean[i]))
        y1 = max(0.0, float(diff_mean[i + 1]))
        seg_bits.append(0.5 * du * (y0 + y1))

    out: dict[str, Any] = {
        "n_nodes": len(ordered),
        "D_tokens": int(round(d_total)),
        "u_nodes": [float(x) for x in u_nodes],
        "L_H_cal_nodes": [float(x) for x in lh_mean_nodes],
        "L_D_cal": l_d_mean,
        "K_preq": float(k_mean),
        "K_preq_scalar_mean_curve": float(k_scalar),
        "K_preq_per_set": k_per_set,
        "K_preq_se_3set": float(k_se),
        "K_preq_bits_per_res": float(k_mean) / max(1.0, d_total),
        "segment_contributions_bits": seg_bits,
    }

    has_lf = all(n.get("L_F_cal_per_set_at_best") is not None or n.get("L_F_cal_at_best") is not None for n in ordered)
    if has_lf:
        lf_lists = [
            [float(x) for x in (n.get("L_F_cal_per_set_at_best") or [float(n["L_F_cal_at_best"])] * n_sets)]
            for n in ordered
        ]
        n_pair = min(n_sets, *(len(ls) for ls in lf_lists))
        kg_per: list[float] = []
        kc_per: list[float] = []
        for s_i in range(n_pair):
            lh_nodes = np.asarray([float(h_0)] + [ps[s_i] for ps in per_set_lists], dtype=np.float64)
            lf_nodes = np.asarray([float(h_0)] + [ls[s_i] for ls in lf_lists], dtype=np.float64)
            lh_diff = lh_nodes - float(lh_nodes[-1])
            lf_diff = lf_nodes - float(lf_nodes[-1])
            cl_diff = lh_diff - lf_diff
            gate = lh_diff > 0.0
            kg_per.append(_integrate_trapezoidal_gated_bits(u_nodes, lf_diff, gate))
            kc_per.append(_integrate_trapezoidal_gated_bits(u_nodes, cl_diff, gate))
        kg_m, kg_se = _mean_and_se(kg_per)
        kc_m, kc_se = _mean_and_se(kc_per)
        out.update(
            {
                "L_F_cal_end": float(ordered[-1].get("L_F_cal_at_best", float("nan"))),
                "K_global": float(kg_m),
                "K_global_per_set": kg_per,
                "K_global_se_3set": float(kg_se),
                "K_cluster": float(kc_m),
                "K_cluster_per_set": kc_per,
                "K_cluster_se_3set": float(kc_se),
                "closure_error_bits": abs(float(kg_m + kc_m) - float(k_mean)),
            }
        )
    return out


def compute_lower_envelope_nodes(
    nodes_by_layer: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    h_0: float = H_0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct pointwise lower envelope L*(u_k) = min_L L_H_cal(u_k; L) and integrate via trapezoid."""
    if not nodes_by_layer:
        raise ValueError("nodes_by_layer cannot be empty")

    # Bucket candidates by prefix_index (when available) or u_tokens
    by_key: dict[tuple[int, int], list[tuple[int, Mapping[str, Any]]]] = {}
    for layer_id in sorted(int(l) for l in nodes_by_layer.keys()):
        for nd in nodes_by_layer[layer_id]:
            p_idx = int(nd["prefix_index"]) if nd.get("prefix_index") is not None else -1
            u_tok = int(nd["u_tokens"])
            key = (p_idx, u_tok) if p_idx > 0 else (-1, u_tok)
            by_key.setdefault(key, []).append((layer_id, nd))

    # Merge keys that share the same prefix_index > 0 (preferring consistent u_tokens)
    grouped: dict[int, list[tuple[int, Mapping[str, Any]]]] = {}
    fallback_idx = 0
    for (p_idx, u_tok), items in sorted(by_key.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        g_key = p_idx if p_idx > 0 else (10_000_000 + u_tok + fallback_idx)
        fallback_idx += 1
        grouped.setdefault(g_key, []).extend(items)

    envelope_nodes: list[dict[str, Any]] = []
    for _gk, candidates in sorted(
        grouped.items(),
        key=lambda kv: (int(kv[1][0][1]["u_tokens"]), int(kv[1][0][1].get("prefix_index") or 0)),
    ):
        # Tie-break toward smaller (more parsimonious) n_layers
        win_l, win_nd = min(candidates, key=lambda pair: (float(pair[1]["L_H_cal"]), int(pair[0])))
        l_map = {str(l_id): float(nd["L_H_cal"]) for l_id, nd in sorted(candidates, key=lambda x: x[0])}
        env_node: dict[str, Any] = {
            "prefix_index": win_nd.get("prefix_index"),
            "num_prefixes": win_nd.get("num_prefixes"),
            "target_tokens": int(win_nd.get("target_tokens", win_nd["u_tokens"])),
            "u_tokens": int(win_nd["u_tokens"]),
            "full_D_tokens": int(win_nd.get("full_D_tokens", win_nd["u_tokens"])),
            "L_H_cal": float(win_nd["L_H_cal"]),
            "L_H_cal_per_set": list(win_nd.get("L_H_cal_per_set") or [float(win_nd["L_H_cal"])]),
            "L_F_cal_at_best": win_nd.get("L_F_cal_at_best"),
            "L_F_cal_per_set_at_best": (
                list(win_nd["L_F_cal_per_set_at_best"])
                if win_nd.get("L_F_cal_per_set_at_best") is not None
                else None
            ),
            "winning_n_layers": int(win_l),
            "best_epoch": float(win_nd.get("best_epoch", 0.0)),
            "delta_cal_at_best": float(win_nd.get("delta_cal_at_best", 0.0)),
            "max_delta_cal": float(win_nd.get("max_delta_cal", 0.0)),
            "n_scales_available": len(candidates),
            "L_H_cal_by_layer": l_map,
        }
        envelope_nodes.append(env_node)

    integral = compute_block_ladder_integral(envelope_nodes, h_0=h_0)
    integral["winning_n_layers_by_prefix"] = [int(n["winning_n_layers"]) for n in envelope_nodes]
    integral["candidate_layers"] = sorted(int(l) for l in nodes_by_layer.keys())
    return envelope_nodes, integral
