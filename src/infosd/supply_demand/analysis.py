"""Natural-corpus supply-demand campaign analysis: peaks, bit allocation, and master-equation fit."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

from .spec import LOG2_20, canonicalize_objective, objective_display_name
from ..core.io import assert_no_forbidden_infra_strings
from .training import RUN_RECEIPT_SCHEMA
from ..core.notation import load_infosd_json

ANALYSIS_SCHEMA: str = "plm_supply_demand_analysis_v1"

NATURAL_ARM_ORDER: tuple[str, ...] = (
    "M64",
    "M256",
    "M1024",
    "M1802_all_cath",
    "M4096",
    "M_max_singleton",
)


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _log_linear_first_crossing(
    epochs: Sequence[float],
    values: Sequence[float],
    threshold: float,
    *,
    sustained: bool = False,
) -> float | None:
    """First exposure e > 0 where values cross >= threshold via log-linear interpolation.

    When ``sustained=True``, requires all subsequent observations from the crossing onward
    to remain >= threshold (suppressing single-epoch ep=1 Monte-Carlo jitter).
    """
    pts = [
        (float(e), float(v))
        for e, v in zip(epochs, values)
        if e is not None and v is not None and math.isfinite(float(e)) and math.isfinite(float(v)) and float(e) > 0.0
    ]
    if not pts:
        return None
    pts.sort(key=lambda kv: kv[0])
    thr = float(threshold)
    for idx, (e1, v1) in enumerate(pts):
        if v1 < thr:
            continue
        if sustained and any(v_later < thr - 1e-9 for _, v_later in pts[idx + 1 :]):
            continue
        if idx == 0:
            return e1
        e0, v0 = pts[idx - 1]
        if v1 <= v0 + 1e-15:
            return e1
        frac = min(max((thr - v0) / (v1 - v0), 0.0), 1.0)
        return float(math.exp(math.log(e0) + frac * (math.log(e1) - math.log(e0))))
    return None


def _safe_corr(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    n = len(pairs)
    if n < 3:
        return {"n": n, "spearman_r": None, "spearman_p": None, "pearson_r": None, "pearson_p": None}
    xa = np.asarray([p[0] for p in pairs], dtype=np.float64)
    ya = np.asarray([p[1] for p in pairs], dtype=np.float64)
    if float(np.std(xa)) <= 1e-15 or float(np.std(ya)) <= 1e-15:
        return {"n": n, "spearman_r": None, "spearman_p": None, "pearson_r": None, "pearson_p": None}
    sr = spearmanr(xa, ya)
    pr = pearsonr(xa, ya)
    return {
        "n": n,
        "spearman_r": _safe_float(sr.statistic),
        "spearman_p": _safe_float(sr.pvalue),
        "pearson_r": _safe_float(pr.statistic),
        "pearson_p": _safe_float(pr.pvalue),
    }


def _canonical_objective(raw: str) -> str:
    s = str(raw).strip().lower()
    if s in ("mlm", "mdm", "mdm_uniform"):
        return "oa_uniform"
    if s == "oa_cosine":
        return "mdm_cosine"
    try:
        return canonicalize_objective(s)
    except ValueError:
        return s


def load_natural_run_receipts(
    runs_dir: Path | str,
    *,
    include_in_progress: bool = True,
) -> list[dict[str, Any]]:
    """Load all natural-corpus run JSON receipts (skipping .sha256 sidecars) in deterministic order."""
    root = Path(runs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Natural-corpus runs directory does not exist: {root}")
    docs: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        try:
            doc = load_infosd_json(path)
        except Exception:
            continue
        if not isinstance(doc, dict) or doc.get("schema") != RUN_RECEIPT_SCHEMA:
            continue
        if (not include_in_progress) and doc.get("status") != "complete":
            continue
        docs.append(doc)
    return docs


def load_random_supply_capacity_lookup(random_supply_path: Path | str | None) -> dict[str, dict[str, Any]]:
    """Load random-supply calibrated c_eff(O, e) & e_crit(O) from a summary JSON or runs/ directory."""
    if random_supply_path is None:
        return {}
    p = Path(random_supply_path)
    if not p.exists():
        raise FileNotFoundError(f"Random-supply calibration path not found: {p}")

    out: dict[str, dict[str, Any]] = {}
    if p.is_file():
        doc = load_infosd_json(p)
        curves = doc.get("exposure_discount_curves", {})
        for raw_obj, entry in curves.items():
            obj = _canonical_objective(raw_obj)
            pts: list[tuple[float, float]] = []
            for row in entry.get("pooled_by_exposure", []):
                e = _safe_float(row.get("epoch"))
                c = _safe_float(
                    row.get("c_eff_empirical_mean", row.get("c_eff_at_2x_mean"))
                )
                if e is not None and e > 0.0 and c is not None:
                    pts.append((e, c))
            pts.sort(key=lambda kv: kv[0])
            ec_np = entry.get("pooled_e_crit_nonparametric") or {}
            e_crit = (
                _safe_float(ec_np.get("e_crit_c_eff_0p02"))
                or _safe_float(ec_np.get("e_crit_c_eff_0p05"))
                or _safe_float(ec_np.get("e_crit_delta_bpt_0p05"))
            )
            out[obj] = {
                "source": "stage1_summary_json",
                "curve_points": pts,
                "e_crit": e_crit,
                "c_inf_ref": _safe_float(ec_np.get("c_inf_reference_empirical")),
            }
        return out

    # Directory of random-supply run JSONs: aggregate median c_eff(e) across capacity-limited runs (r >= 1.0)
    by_obj_ep: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rp in sorted(p.glob("*.json")):
        try:
            doc = load_infosd_json(rp)
        except Exception:
            continue
        if not isinstance(doc, dict) or "exposures" not in doc:
            continue
        raw_par = doc.get("paradigm") or (doc.get("run_spec") or {}).get("paradigm")
        mult = _safe_float(doc.get("multiplier") or (doc.get("run_spec") or {}).get("multiplier"))
        if not raw_par or mult is None or mult < 1.0 - 1e-9:
            continue
        obj = _canonical_objective(str(raw_par))
        for rec in doc.get("exposures", []):
            ep = rec.get("epoch")
            c_val = _safe_float(
                rec.get("pseudo_bits_per_non_emb_param")
                if obj == "mlm_15"
                else rec.get("bits_per_non_emb_param")
            )
            if ep is not None and int(ep) > 0 and c_val is not None:
                by_obj_ep[obj][int(ep)].append(c_val)

    for obj, ep_map in by_obj_ep.items():
        pts = sorted((float(e), float(np.median(vals))) for e, vals in ep_map.items() if vals)
        e_arr = [pt[0] for pt in pts]
        c_arr = [pt[1] for pt in pts]
        out[obj] = {
            "source": "stage1_runs_dir",
            "curve_points": pts,
            "e_crit": _log_linear_first_crossing(e_arr, c_arr, 0.02),
            "c_inf_ref": max(c_arr) if c_arr else None,
        }
    return out


def interpolate_random_supply_c_t(
    random_supply_lookup: Mapping[str, Mapping[str, Any]],
    objective: str,
    epoch: float,
) -> float | None:
    """Log-linearly interpolate random-supply c_eff(O, e) in bits/non-emb param."""
    entry = random_supply_lookup.get(_canonical_objective(objective))
    if not entry:
        return None
    pts = entry.get("curve_points") or []
    if not pts or epoch <= 0.0:
        return None
    if epoch <= pts[0][0]:
        return float(pts[0][1])
    if epoch >= pts[-1][0]:
        return float(pts[-1][1])
    log_e = math.log(float(epoch))
    for i in range(1, len(pts)):
        e0, c0 = pts[i - 1]
        e1, c1 = pts[i]
        if e0 <= epoch <= e1:
            if e1 <= e0:
                return float(c1)
            frac = (log_e - math.log(e0)) / (math.log(e1) - math.log(e0))
            return float(c0 + frac * (c1 - c0))
    return float(pts[-1][1])


def _extract_milestone_point(m: Mapping[str, Any]) -> dict[str, Any]:
    tt_all = m.get("three_tier_bits") or {}
    tt = tt_all.get("native") or {}
    tt_loo = tt_all.get("loo") or {}
    ms = m.get("megascale") or {}
    ms_bs = ms.get("by_stratum") or {}
    pg = m.get("proteingym_milestone") or {}
    pg_full = m.get("proteingym_full") or {}
    ct = m.get("contacts") or {}
    ct_lr = ct.get("long_range_sep_ge_24") or {}
    ct_s6 = ct.get("sep_ge_6") or {}

    h0 = _safe_float(tt.get("H_0")) or LOG2_20
    h_tr = _safe_float(tt.get("H_train"))
    h_hom = _safe_float(tt.get("H_unseen_homolog"))
    h_uf = _safe_float(tt.get("H_unseen_fold"))
    dh_univ = _safe_float(tt.get("delta_h_univ"))
    dh_spec = _safe_float(tt.get("delta_h_spec"))
    dh_res = _safe_float(tt.get("delta_h_res"))

    pos_univ = max(0.0, dh_univ) if dh_univ is not None else None
    pos_spec = max(0.0, dh_spec) if dh_spec is not None else None
    clipped_res = (
        min(h0, max(0.0, h0 - h_tr - pos_univ - pos_spec))
        if (h_tr is not None and pos_univ is not None and pos_spec is not None)
        else None
    )
    ood_excess = max(0.0, h_uf - h0) if h_uf is not None else None
    tcal = tt_all.get("temperature_calibration") if isinstance(tt_all.get("temperature_calibration"), Mapping) else {}
    h_uf_cal_raw = (
        tt.get("H_unseen_fold_cal")
        if tt.get("H_unseen_fold_cal") is not None
        else (
            tcal.get("calibrated_bits_per_tok")
            if tcal.get("calibrated_bits_per_tok") is not None
            else tcal.get("H_unseen_fold_calibrated")
        )
    )
    h_uf_cal = _safe_float(h_uf_cal_raw)
    exact_delta_cal_raw = (
        tt.get("Delta_cal")
        if tt.get("Delta_cal") is not None
        else (
            tcal.get("Delta_cal")
            if tcal.get("Delta_cal") is not None
            else (
                tcal.get("calibration_excess_bits")
                if tcal.get("calibration_excess_bits") is not None
                else tcal.get("Delta_cal_bits")
            )
        )
    )
    # Strictly NEVER proxy missing Eq. (3b) Delta_cal with ood_miscalibration_excess.
    delta_cal = _safe_float(exact_delta_cal_raw)

    return {
        "epoch": int(m.get("epoch", 0)),
        "global_step": int(m.get("global_step", 0)),
        "tokens_seen": int(m.get("tokens_seen", 0)),
        "lr": _safe_float(m.get("lr")),
        "H_train": h_tr,
        "H_unseen_homolog": h_hom,
        "H_unseen_fold": h_uf,
        "H_unseen_fold_cal": h_uf_cal,
        "Delta_cal": delta_cal,
        "delta_h_univ": dh_univ,
        "delta_h_spec": dh_spec,
        "delta_h_res": dh_res,
        "delta_h_total": _safe_float(tt.get("delta_h_total")),
        "positive_univ_bits": pos_univ,
        "positive_spec_bits": pos_spec,
        "clipped_memorized_res_bits": clipped_res,
        "ood_miscalibration_excess": ood_excess,
        "loo_delta_h_univ": _safe_float(tt_loo.get("delta_h_univ")),
        "loo_delta_h_spec": _safe_float(tt_loo.get("delta_h_spec")),
        "loo_delta_h_res": _safe_float(tt_loo.get("delta_h_res")),
        "megascale_overall": _safe_float(ms.get("overall_spearman_mean")),
        "megascale_de_novo": _safe_float((ms_bs.get("de_novo_design") or {}).get("spearman_mean")),
        "megascale_unseen_fold": _safe_float((ms_bs.get("unseen_fold_natural") or {}).get("spearman_mean")),
        "megascale_seen_pool": _safe_float((ms_bs.get("seen_pool_natural") or {}).get("spearman_mean")),
        "proteingym_assay": _safe_float(pg.get("assay_mean_spearman")),
        "proteingym_cluster": _safe_float(pg.get("cluster_mean_spearman")),
        "proteingym_full_assay": _safe_float(pg_full.get("assay_mean_spearman")),
        "proteingym_full_cluster": _safe_float(pg_full.get("cluster_mean_spearman")),
        "contacts_lr_p_at_L": _safe_float(ct_lr.get("p_at_L")),
        "contacts_lr_p_at_L_over_5": _safe_float(ct_lr.get("p_at_L_over_5")),
        "contacts_lr_auroc": _safe_float(ct_lr.get("auroc")),
        "contacts_sep6_auroc": _safe_float(ct_s6.get("auroc")),
    }


def _summarize_metric_peak_and_drop(
    trajectory: Sequence[Mapping[str, Any]],
    metric_key: str,
    *,
    positive_epochs_only: bool = True,
) -> dict[str, Any]:
    pts = [
        pt
        for pt in trajectory
        if pt.get(metric_key) is not None and ((not positive_epochs_only) or int(pt["epoch"]) > 0)
    ]
    if not pts:
        return {
            "n_points": 0,
            "peak_epoch": None,
            "peak_value": None,
            "final_epoch": None,
            "final_value": None,
            "overfitting_drop": None,
            "max_post_peak_drop": None,
            "delta_h_res_at_peak": None,
        }
    peak_idx = max(range(len(pts)), key=lambda i: float(pts[i][metric_key]))
    peak_pt = pts[peak_idx]
    final_pt = pts[-1]
    peak_val = float(peak_pt[metric_key])
    final_val = float(final_pt[metric_key])
    post_vals = [float(p[metric_key]) for p in pts[peak_idx:]]
    min_post = min(post_vals)
    return {
        "n_points": len(pts),
        "peak_epoch": int(peak_pt["epoch"]),
        "peak_value": peak_val,
        "final_epoch": int(final_pt["epoch"]),
        "final_value": final_val,
        "overfitting_drop": float(final_val - peak_val),
        "max_post_peak_drop": float(min_post - peak_val),
        "delta_h_res_at_peak": _safe_float(peak_pt.get("delta_h_res")),
    }


TRACKED_METRICS: tuple[str, ...] = (
    "delta_h_univ",
    "delta_h_spec",
    "megascale_overall",
    "megascale_de_novo",
    "megascale_unseen_fold",
    "megascale_seen_pool",
    "proteingym_assay",
    "proteingym_cluster",
    "contacts_lr_p_at_L",
    "contacts_lr_p_at_L_over_5",
    "contacts_lr_auroc",
    "contacts_sep6_auroc",
)


def analyze_natural_run(
    doc: Mapping[str, Any],
    *,
    random_supply_lookup: Mapping[str, Mapping[str, Any]] | None = None,
    res_takeoff_threshold_bpr: float = 0.05,
) -> dict[str, Any]:
    """Compute peak/drop, marginal bit allocation, K_res takeoff, and supply-demand terms for one run."""
    raw_pts: list[Mapping[str, Any]] = []
    if isinstance(doc.get("init_eval"), Mapping):
        raw_pts.append(doc["init_eval"])
    raw_pts.extend(m for m in doc.get("milestones", []) if isinstance(m, Mapping))

    by_epoch: dict[int, dict[str, Any]] = {}
    for m in raw_pts:
        pt = _extract_milestone_point(m)
        by_epoch[pt["epoch"]] = pt
    trajectory = [by_epoch[e] for e in sorted(by_epoch.keys())]

    param_counts = doc.get("parameter_counts") or {}
    p_non_emb = int(param_counts.get("n_params_non_embedding") or 0)
    corpus_stats = doc.get("corpus_stats") or {}
    t_uniq = int(corpus_stats.get("n_train_unique_tokens") or 0)
    objective = _canonical_objective(str(doc.get("objective", "")))

    # Marginal bit allocation d(delta_h)/d(ln e) across consecutive positive milestones
    pos_traj = [pt for pt in trajectory if pt["epoch"] > 0]
    marginal_allocation: list[dict[str, Any]] = []
    for i in range(1, len(pos_traj)):
        p0, p1 = pos_traj[i - 1], pos_traj[i]
        d_ln_e = math.log(float(p1["epoch"]) / float(p0["epoch"]))
        if d_ln_e <= 0.0:
            continue
        def _slope(key: str) -> float | None:
            v0, v1 = p0.get(key), p1.get(key)
            if v0 is None or v1 is None:
                return None
            return float((v1 - v0) / d_ln_e)
        marginal_allocation.append(
            {
                "epoch_start": int(p0["epoch"]),
                "epoch_end": int(p1["epoch"]),
                "d_delta_h_univ_d_ln_e": _slope("delta_h_univ"),
                "d_delta_h_spec_d_ln_e": _slope("delta_h_spec"),
                "d_delta_h_res_d_ln_e": _slope("delta_h_res"),
            }
        )

    peaks_and_drops = {
        key: _summarize_metric_peak_and_drop(trajectory, key, positive_epochs_only=True)
        for key in TRACKED_METRICS
    }

    pos_epochs = [float(pt["epoch"]) for pt in pos_traj]
    pos_dh_res = [pt["delta_h_res"] for pt in pos_traj]
    res_takeoff_epoch = _log_linear_first_crossing(
        [e for e, v in zip(pos_epochs, pos_dh_res) if v is not None],
        [float(v) for v in pos_dh_res if v is not None],
        res_takeoff_threshold_bpr,
        sustained=True,
    )

    univ_peak_ep = peaks_and_drops["delta_h_univ"]["peak_epoch"]
    univ_peak_val = peaks_and_drops["delta_h_univ"]["peak_value"]
    pos_univ_vals = [pt["positive_univ_bits"] for pt in pos_traj]
    peak_pos_univ = max((float(v) for v in pos_univ_vals if v is not None), default=0.0)
    e_conv_univ = (
        _log_linear_first_crossing(
            [e for e, v in zip(pos_epochs, pos_univ_vals) if v is not None],
            [float(v) for v in pos_univ_vals if v is not None],
            0.80 * peak_pos_univ,
            sustained=False,
        )
        if peak_pos_univ > 0.02
        else None
    )
    epoch_done = int(doc.get("epoch_done", 0))
    adiabatic_gamma = (
        float(res_takeoff_epoch / e_conv_univ)
        if (res_takeoff_epoch is not None and e_conv_univ is not None and e_conv_univ > 0.0)
        else None
    )
    adiabatic_gamma_lb = (
        float(epoch_done / e_conv_univ)
        if (res_takeoff_epoch is None and e_conv_univ is not None and e_conv_univ > 0.0 and epoch_done > 0)
        else adiabatic_gamma
    )
    pre_blowup_pts = [
        pt
        for pt in pos_traj
        if pt.get("delta_h_res") is not None and float(pt["delta_h_res"]) <= 1.0
    ]
    pre_blowup_spec_max = (
        max(
            (float(pt["delta_h_spec"]) for pt in pre_blowup_pts if pt.get("delta_h_spec") is not None),
            default=None,
        )
    )
    absorption_order_holds: bool | None = None
    if univ_peak_ep is not None and res_takeoff_epoch is not None:
        absorption_order_holds = bool(float(univ_peak_ep) <= float(res_takeoff_epoch) + 1e-9)
    elif univ_peak_ep is not None and pos_traj:
        # Never crossed K_res takeoff while delta_h_univ rose cleanly
        absorption_order_holds = bool((univ_peak_val or 0.0) > 0.0)

    # Empirical bit demand & random-supply supply-demand alignment
    k_univ_bits = (
        max(0.0, float(univ_peak_val)) * float(t_uniq)
        if (univ_peak_val is not None and t_uniq > 0)
        else None
    )
    k_spec_bits = (
        max(0.0, float(pre_blowup_spec_max)) * float(t_uniq)
        if (pre_blowup_spec_max is not None and t_uniq > 0)
        else None
    )
    k_useful_bits = (
        float(k_univ_bits + k_spec_bits)
        if (k_univ_bits is not None and k_spec_bits is not None)
        else None
    )

    random_supply_entry = (random_supply_lookup or {}).get(objective)
    random_supply_e_crit = random_supply_entry.get("e_crit") if random_supply_entry else None
    res_to_random_supply_ratio = (
        float(res_takeoff_epoch / random_supply_e_crit)
        if (res_takeoff_epoch is not None and random_supply_e_crit is not None and random_supply_e_crit > 0.0)
        else None
    )

    supply_curve: list[dict[str, Any]] = []
    predicted_e_star_supply: float | None = None
    if random_supply_lookup and p_non_emb > 0:
        for pt in pos_traj:
            c_eff = interpolate_random_supply_c_t(random_supply_lookup, objective, float(pt["epoch"]))
            b_supply = float(c_eff * p_non_emb) if c_eff is not None else None
            ratio = (
                float(b_supply / k_useful_bits)
                if (b_supply is not None and k_useful_bits is not None and k_useful_bits > 0.0)
                else None
            )
            supply_curve.append(
                {
                    "epoch": int(pt["epoch"]),
                    "stage1_c_eff_bpp": c_eff,
                    "b_param_supply_bits": b_supply,
                    "supply_to_useful_demand_ratio": ratio,
                }
            )
        if random_supply_entry and k_useful_bits is not None and k_useful_bits > 0.0:
            random_supply_points = random_supply_entry.get("curve_points") or []
            if random_supply_points:
                predicted_e_star_supply = _log_linear_first_crossing(
                    [pt[0] for pt in random_supply_points],
                    [pt[1] * float(p_non_emb) for pt in random_supply_points],
                    k_useful_bits,
                )

    final_pt = pos_traj[-1] if pos_traj else (trajectory[-1] if trajectory else {})
    p_display = objective_display_name(objective) if objective else ""
    final_delta_cal = final_pt.get("Delta_cal")
    return {
        "run_id": str(doc["run_id"]),
        "arm_id": str(doc["arm_id"]),
        "objective": objective,
        "paradigm_display": p_display,
        "scale_id": str(doc["scale_id"]),
        "status": str(doc.get("status", "unknown")),
        "epoch_done": int(doc.get("epoch_done", 0)),
        "max_epochs": int((doc.get("run_spec") or {}).get("max_epochs", 0)),
        "n_params_non_embedding": p_non_emb,
        "n_train_sequences": int(corpus_stats.get("n_train_sequences") or 0),
        "n_train_unique_tokens": t_uniq,
        "E_gen": e_conv_univ,
        "E_mem": res_takeoff_epoch,
        "W_window": adiabatic_gamma,
        "W_window_lower_bound": adiabatic_gamma_lb,
        "Delta_cal": final_delta_cal,
        "H_unseen_fold_cal": final_pt.get("H_unseen_fold_cal"),
        "final_three_tier": {
            "H_train": final_pt.get("H_train"),
            "H_unseen_homolog": final_pt.get("H_unseen_homolog"),
            "H_unseen_fold": final_pt.get("H_unseen_fold"),
            "H_unseen_fold_cal": final_pt.get("H_unseen_fold_cal"),
            "Delta_cal": final_delta_cal,
            "delta_h_univ": final_pt.get("delta_h_univ"),
            "delta_h_spec": final_pt.get("delta_h_spec"),
            "delta_h_res": final_pt.get("delta_h_res"),
            "positive_univ_bits": final_pt.get("positive_univ_bits"),
            "positive_spec_bits": final_pt.get("positive_spec_bits"),
            "clipped_memorized_res_bits": final_pt.get("clipped_memorized_res_bits"),
            "ood_miscalibration_excess": final_pt.get("ood_miscalibration_excess"),
        },
        "res_takeoff_threshold_bpr": float(res_takeoff_threshold_bpr),
        "e_conv_univ": e_conv_univ,
        "e_crit_res": res_takeoff_epoch,
        "res_takeoff_epoch": res_takeoff_epoch,
        "adiabatic_window_gamma": adiabatic_gamma,
        "adiabatic_window_gamma_lower_bound": adiabatic_gamma_lb,
        "stage1_e_crit": random_supply_e_crit,
        "res_takeoff_to_stage1_ecrit_ratio": res_to_random_supply_ratio,
        "absorption_order_holds": absorption_order_holds,
        "peaks_and_drops": peaks_and_drops,
        "marginal_allocation": marginal_allocation,
        "demand_and_supply": {
            "k_univ_empirical_bits": k_univ_bits,
            "k_spec_pre_blowup_bits": k_spec_bits,
            "k_useful_empirical_bits": k_useful_bits,
            "k_useful_bits_per_param": (
                float(k_useful_bits / p_non_emb)
                if (k_useful_bits is not None and p_non_emb > 0)
                else None
            ),
            "predicted_e_star_from_stage1_supply": predicted_e_star_supply,
            "supply_by_milestone": supply_curve,
        },
        "trajectory": trajectory,
    }


def summarize_supply_demand_campaign(
    runs_dir: Path | str,
    *,
    random_supply_path: Path | str | None = None,
    include_in_progress: bool = True,
    res_takeoff_threshold_bpr: float = 0.05,
) -> dict[str, Any]:
    """Aggregate natural-corpus runs into absorption-order, inversion, and supply-demand master summaries."""
    docs = load_natural_run_receipts(runs_dir, include_in_progress=include_in_progress)
    random_supply_lookup = load_random_supply_capacity_lookup(random_supply_path) if random_supply_path is not None else {}

    per_run = [
        analyze_natural_run(
            doc,
            random_supply_lookup=random_supply_lookup,
            res_takeoff_threshold_bpr=res_takeoff_threshold_bpr,
        )
        for doc in docs
    ]

    # 1. Objective-level K_res takeoff summary (tests AR << MLM-15% << OA-Uniform)
    by_objective: dict[str, Any] = {}
    for obj in sorted({r["objective"] for r in per_run}):
        subset = [r for r in per_run if r["objective"] == obj]
        takeoffs = [float(r["res_takeoff_epoch"]) for r in subset if r["res_takeoff_epoch"] is not None]
        ms_peaks = [
            float(r["peaks_and_drops"]["megascale_overall"]["peak_value"])
            for r in subset
            if r["peaks_and_drops"]["megascale_overall"]["peak_value"] is not None
        ]
        ms_drops = [
            float(r["peaks_and_drops"]["megascale_overall"]["overfitting_drop"])
            for r in subset
            if r["peaks_and_drops"]["megascale_overall"]["overfitting_drop"] is not None
        ]
        gammas = [
            float(r["adiabatic_window_gamma"])
            for r in subset
            if r["adiabatic_window_gamma"] is not None
        ]
        gamma_lbs = [
            float(r["adiabatic_window_gamma_lower_bound"])
            for r in subset
            if r["adiabatic_window_gamma_lower_bound"] is not None
        ]
        e_gens = [float(r["E_gen"]) for r in subset if r.get("E_gen") is not None]
        d_cals = [float(r["Delta_cal"]) for r in subset if r.get("Delta_cal") is not None]
        by_objective[obj] = {
            "paradigm_display": objective_display_name(obj),
            "n_runs": len(subset),
            "n_crossed_res_takeoff": len(takeoffs),
            "E_gen": float(np.median(e_gens)) if e_gens else None,
            "E_mem": float(np.median(takeoffs)) if takeoffs else None,
            "W_window": float(np.median(gammas)) if gammas else None,
            "W_window_lower_bound": float(np.median(gamma_lbs)) if gamma_lbs else None,
            "Delta_cal": float(np.median(d_cals)) if d_cals else None,
            "res_takeoff_epoch_median": float(np.median(takeoffs)) if takeoffs else None,
            "res_takeoff_epoch_min": float(min(takeoffs)) if takeoffs else None,
            "res_takeoff_epoch_max": float(max(takeoffs)) if takeoffs else None,
            "adiabatic_window_gamma_median": float(np.median(gammas)) if gammas else None,
            "adiabatic_window_gamma_lower_bound_median": (
                float(np.median(gamma_lbs)) if gamma_lbs else None
            ),
            "stage1_e_crit": (random_supply_lookup.get(obj) or {}).get("e_crit"),
            "megascale_peak_mean": float(np.mean(ms_peaks)) if ms_peaks else None,
            "megascale_overfitting_drop_mean": float(np.mean(ms_drops)) if ms_drops else None,
        }

    # 1b. Temporal adiabatic window grouped by (objective, scale, arm)
    adiabatic_by_obj_scale: dict[str, dict[str, Any]] = {}
    for obj, sc in sorted({(r["objective"], r["scale_id"]) for r in per_run}):
        sub = [r for r in per_run if r["objective"] == obj and r["scale_id"] == sc]
        gs = [float(r["adiabatic_window_gamma"]) for r in sub if r["adiabatic_window_gamma"] is not None]
        glbs = [float(r["adiabatic_window_gamma_lower_bound"]) for r in sub if r["adiabatic_window_gamma_lower_bound"] is not None]
        er = [float(r["e_crit_res"]) for r in sub if r["e_crit_res"] is not None]
        ec = [float(r["e_conv_univ"]) for r in sub if r["e_conv_univ"] is not None]
        adiabatic_by_obj_scale[f"{obj}:{sc}"] = {
            "objective": obj,
            "scale_id": sc,
            "n_runs": len(sub),
            "e_conv_univ_median": float(np.median(ec)) if ec else None,
            "e_crit_res_median": float(np.median(er)) if er else None,
            "gamma_median": float(np.median(gs)) if gs else None,
            "gamma_lower_bound_median": float(np.median(glbs)) if glbs else None,
        }
    adiabatic_by_arm_obj: dict[str, dict[str, Any]] = {}
    for arm, obj, sc in sorted({(r["arm_id"], r["objective"], r["scale_id"]) for r in per_run}):
        sub = [r for r in per_run if r["arm_id"] == arm and r["objective"] == obj and r["scale_id"] == sc]
        r0 = sub[0]
        adiabatic_by_arm_obj[f"{arm}:{obj}:{sc}"] = {
            "arm_id": arm,
            "objective": obj,
            "scale_id": sc,
            "e_conv_univ": r0["e_conv_univ"],
            "e_crit_res": r0["e_crit_res"],
            "gamma": r0["adiabatic_window_gamma"],
            "gamma_lower_bound": r0["adiabatic_window_gamma_lower_bound"],
            "final_clipped_res_bits": r0["final_three_tier"]["clipped_memorized_res_bits"],
            "final_ood_miscalibration_excess": r0["final_three_tier"]["ood_miscalibration_excess"],
        }

    # 2. Family-breadth (arm_id) summary across natural arms
    arm_order_idx = {a: i for i, a in enumerate(NATURAL_ARM_ORDER)}
    all_arms = sorted({r["arm_id"] for r in per_run}, key=lambda a: (arm_order_idx.get(a, 999), a))
    by_arm: dict[str, Any] = {}
    for arm in all_arms:
        subset = [r for r in per_run if r["arm_id"] == arm]
        univ_peaks = [
            float(r["peaks_and_drops"]["delta_h_univ"]["peak_value"])
            for r in subset
            if r["peaks_and_drops"]["delta_h_univ"]["peak_value"] is not None
        ]
        k_useful_vals = [
            float(r["demand_and_supply"]["k_useful_empirical_bits"])
            for r in subset
            if r["demand_and_supply"]["k_useful_empirical_bits"] is not None
        ]
        by_arm[arm] = {
            "n_runs": len(subset),
            "objectives_present": sorted({r["objective"] for r in subset}),
            "scales_present": sorted({r["scale_id"] for r in subset}),
            "delta_h_univ_peak_mean": float(np.mean(univ_peaks)) if univ_peaks else None,
            "k_useful_empirical_bits_mean": float(np.mean(k_useful_vals)) if k_useful_vals else None,
            "runs": [
                {
                    "run_id": r["run_id"],
                    "objective": r["objective"],
                    "scale_id": r["scale_id"],
                    "epoch_done": r["epoch_done"],
                    "res_takeoff_epoch": r["res_takeoff_epoch"],
                    "delta_h_univ_peak": r["peaks_and_drops"]["delta_h_univ"]["peak_value"],
                    "megascale_peak_epoch": r["peaks_and_drops"]["megascale_overall"]["peak_epoch"],
                    "megascale_peak": r["peaks_and_drops"]["megascale_overall"]["peak_value"],
                    "megascale_drop": r["peaks_and_drops"]["megascale_overall"]["overfitting_drop"],
                    "proteingym_peak": r["peaks_and_drops"]["proteingym_assay"]["peak_value"],
                    "proteingym_drop": r["peaks_and_drops"]["proteingym_assay"]["overfitting_drop"],
                }
                for r in subset
            ],
        }

    # 3. Likelihood-stability inversion correlations vs delta_h_res across all positive milestones
    inversion_metrics = (
        "megascale_overall",
        "megascale_de_novo",
        "megascale_unseen_fold",
        "megascale_seen_pool",
        "proteingym_assay",
        "contacts_lr_auroc",
        "contacts_lr_p_at_L",
    )
    inversion_vs_delta_h_res: dict[str, Any] = {}
    post_peak_inversion_vs_delta_h_res: dict[str, Any] = {}
    for mkey in inversion_metrics:
        xs_all: list[float] = []
        ys_all: list[float] = []
        xs_post: list[float] = []
        ys_post: list[float] = []
        for r in per_run:
            pk_ep = r["peaks_and_drops"][mkey]["peak_epoch"]
            for pt in r["trajectory"]:
                if pt["epoch"] <= 0:
                    continue
                dh_res = pt.get("delta_h_res")
                mval = pt.get(mkey)
                if dh_res is not None and mval is not None:
                    xs_all.append(float(dh_res))
                    ys_all.append(float(mval))
                    if pk_ep is not None and int(pt["epoch"]) >= int(pk_ep):
                        xs_post.append(float(dh_res))
                        ys_post.append(float(mval))
        inversion_vs_delta_h_res[mkey] = _safe_corr(xs_all, ys_all)
        post_peak_inversion_vs_delta_h_res[mkey] = _safe_corr(xs_post, ys_post)

    # 4. Master-equation optimal sizing P*(M, O, e) & observed vs predicted e* alignment
    master_equation_points: list[dict[str, Any]] = []
    for r in per_run:
        ds = r["demand_and_supply"]
        k_use = ds["k_useful_empirical_bits"]
        ms_pk_ep = r["peaks_and_drops"]["megascale_overall"]["peak_epoch"]
        obs_e_star = ms_pk_ep or r["peaks_and_drops"]["delta_h_univ"]["peak_epoch"]
        c_eff_at_obs = (
            interpolate_random_supply_c_t(random_supply_lookup, r["objective"], float(obs_e_star))
            if (random_supply_lookup and obs_e_star is not None)
            else None
        )
        p_star_at_obs = (
            float(k_use / c_eff_at_obs)
            if (k_use is not None and c_eff_at_obs is not None and c_eff_at_obs > 1e-6)
            else None
        )
        master_equation_points.append(
            {
                "run_id": r["run_id"],
                "arm_id": r["arm_id"],
                "objective": r["objective"],
                "scale_id": r["scale_id"],
                "n_params_non_embedding": r["n_params_non_embedding"],
                "k_useful_empirical_bits": k_use,
                "observed_e_star": obs_e_star,
                "predicted_e_star_from_stage1_supply": ds["predicted_e_star_from_stage1_supply"],
                "stage1_c_eff_at_obs_e_star": c_eff_at_obs,
                "optimal_params_P_star_at_obs_e_star": p_star_at_obs,
            }
        )

    summary: dict[str, Any] = {
        "schema": ANALYSIS_SCHEMA,
        "n_runs_analyzed": len(per_run),
        "n_runs_complete": sum(1 for r in per_run if r["status"] == "complete"),
        "res_takeoff_threshold_bpr": float(res_takeoff_threshold_bpr),
        "stage1_objectives_loaded": sorted(random_supply_lookup.keys()),
        "by_objective": by_objective,
        "adiabatic_window_summary": {
            "by_objective_scale": adiabatic_by_obj_scale,
            "by_arm_objective_scale": adiabatic_by_arm_obj,
        },
        "by_arm": by_arm,
        "inversion_vs_delta_h_res_all_milestones": inversion_vs_delta_h_res,
        "inversion_vs_delta_h_res_post_peak": post_peak_inversion_vs_delta_h_res,
        "master_equation_alignment": master_equation_points,
        "runs": per_run,
    }
    assert_no_forbidden_infra_strings(summary, label="supply_demand_summary")
    return summary
