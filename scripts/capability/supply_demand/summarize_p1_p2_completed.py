#!/usr/bin/env python3
"""Summarize completed P0/P1/P2 experimental blocks into compact JSON + .sha256 reports.

Blocks covered (all strictly read-only on completed output directories):
1. P1.4 Multimodal Output-Track Bits (``output/track_bits/``):
   - Open ESM-3, DPLM-2 (150m/650m/bit-650m/3b), and 12/12 controlled ``joint_to_seq`` runs.
   - Summarizes ``delta_h(X|S)`` vs empirical ``H0(X)`` and uniform ``log2(V_X)`` reference,
     ``Delta_cal(X|S)``, total multi-track demand ``K(S, X) = K(S) + K(X|S)`` (including UniRef50
     Gbits scaling), and the AR sacrificial structure-head sink phenomenon.
2. P2.8 Fine-Grained Family Diversity Scaling (``output/p2_m4096/``):
   - 21/21 completed 8M {AR, MLM-15%, MDM} E=150 runs across M in {64..4096} at fixed 5M AA tokens.
   - Fits quantitative scaling of ``delta_h_univ(M)``, ``delta_h_spec(M)``, ``delta_h_res(M)``,
     ``Delta_cal(M)`` (including ``Delta_cal <= 0.25`` crossover ``M_min``), and downstream
     MegaScale, ProteinGym, and C_lr24 (P@L, AUROC) across M.
3. P2.10b Wide-Backbone T=0.1, M=2,000 ProteinMPNN Semi-Synthetic Control (``output/knob3_m2000/``):
   - Compares M=2,000 (3/3 2M E=300 runs + 27-ckpt layerwise probes) directly against the prior
     T=0.1, M=256 Knob-3 baseline, quantifying 3D burial R^2 upper-layer retention and Delta_cal collapse.
4. P0.1 Clean-Decontaminated Multimodal Rescore (``output/multimodal_3d_clean_rescore/``):
   - Integrates 36/36 decontaminated checkpoint rescore metrics into ``multimodal_supply_demand_summary.json``
     without touching actively synced ``output/multimodal_3d/runs``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.capability.multimodal.summarize_multimodal_supply_demand import (
    merge_clean_rescore_into_summary,
)
from src.capability.memory_theory.io_utils import write_json_with_sha256
from src.capability.supply_demand.spec import (
    LOG2_20,
    assert_no_forbidden_infra_strings,
    canonicalize_objective,
)

MAX_SUMMARY_BYTES = 800 * 1024
UNIREF50_ELIGIBLE_RESIDUES = 5_378_061_546
UNIREF50_ALL_RESIDUES = 17_282_055_792
SCALE_ORDER = ("0.5m", "2m", "8m", "35m")
OBJ_ORDER = ("ar", "mlm_15", "oa_uniform")
M_GRID = (64, 128, 256, 512, 1024, 2048, 4096)


def _resolve_git_commit(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "unknown"


def _bundle_sha256_from_files(files: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(files, key=lambda x: x.name):
        if p.is_file():
            h.update(p.name.encode("utf-8"))
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _estimate_trajectory_takeoff_abs005(traj: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Compute E_gen (50% peak universal bits) and fixed-0.05-bits/res E_takeoff_abs005 / W_abs005."""
    pts = [p for p in traj if int(p.get("epoch", 0)) > 0]
    if not pts:
        return {"E_gen": None, "E_takeoff_abs005": None, "W_abs005": None}
    u_vals = [float(p.get("delta_h_univ_cal") if p.get("delta_h_univ_cal") is not None else (p.get("delta_h_univ") or 0.0)) for p in pts]
    peak_u = max(u_vals) if u_vals else 0.0
    e_gen: float | None = None
    if peak_u > 0.02:
        target = 0.5 * peak_u
        for p, uv in zip(pts, u_vals):
            if uv >= target:
                e_gen = float(p["epoch"])
                break
    e_takeoff: float | None = None
    for p in pts:
        rv = p.get("delta_h_res")
        if rv is not None and float(rv) >= 0.05:
            e_takeoff = float(p["epoch"])
            break
    w_abs005 = round(e_takeoff / e_gen, 4) if (e_takeoff is not None and e_gen is not None and e_gen > 0.0) else None
    return {"E_gen": e_gen, "E_takeoff_abs005": e_takeoff, "W_abs005": w_abs005}


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _round_opt(v: float | None, ndigits: int = 5) -> float | None:
    return round(float(v), ndigits) if v is not None and math.isfinite(float(v)) else None


def _delta(a: float | None, b: float | None, ndigits: int = 5) -> float | None:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), ndigits)


def _rankdata(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx = _rankdata(xs)
    ry = _rankdata(ys)
    rx = rx - float(np.mean(rx))
    ry = ry - float(np.mean(ry))
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-15:
        return None
    return round(float(np.sum(rx * ry) / denom), 5)


def _fit_semilog2(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """Fit y = intercept + slope * log2(x) via OLS."""
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if x > 0.0 and math.isfinite(y)]
    if len(pairs) < 2:
        return {"n": len(pairs), "slope_per_doubling": None, "intercept": None, "r2": None}
    lx = np.asarray([math.log2(p[0]) for p in pairs], dtype=np.float64)
    yv = np.asarray([p[1] for p in pairs], dtype=np.float64)
    slope, intercept = np.polyfit(lx, yv, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((yv - pred) ** 2))
    ss_tot = float(np.sum((yv - float(np.mean(yv))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0
    return {
        "n": len(pairs),
        "slope_per_doubling": round(float(slope), 6),
        "intercept": round(float(intercept), 6),
        "r2": round(float(r2), 5),
    }


def _fit_power_law_decay(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """Fit y = a * x^(-alpha) on strictly positive (x, y) pairs via log-log OLS."""
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if x > 0.0 and y > 0.0 and math.isfinite(y)]
    if len(pairs) < 2:
        return {
            "n_positive": len(pairs),
            "a": None,
            "alpha": None,
            "r2_log": None,
            "r2_linear": None,
        }
    xv = np.asarray([p[0] for p in pairs], dtype=np.float64)
    yv = np.asarray([p[1] for p in pairs], dtype=np.float64)
    lx = np.log(xv)
    ly = np.log(yv)
    slope, intercept = np.polyfit(lx, ly, 1)
    alpha = -float(slope)
    a = float(math.exp(float(intercept)))
    ly_pred = slope * lx + intercept
    ss_res_log = float(np.sum((ly - ly_pred) ** 2))
    ss_tot_log = float(np.sum((ly - float(np.mean(ly))) ** 2))
    r2_log = 1.0 - ss_res_log / ss_tot_log if ss_tot_log > 1e-15 else 1.0
    y_pred = a * (xv ** (-alpha))
    ss_res_lin = float(np.sum((yv - y_pred) ** 2))
    ss_tot_lin = float(np.sum((yv - float(np.mean(yv))) ** 2))
    r2_lin = 1.0 - ss_res_lin / ss_tot_lin if ss_tot_lin > 1e-15 else 1.0
    return {
        "n_positive": len(pairs),
        "a": round(a, 5),
        "alpha": round(alpha, 5),
        "r2_log": round(float(r2_log), 5),
        "r2_linear": round(float(r2_lin), 5),
    }


def _fit_saturating_power_law(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """Fit y(x) = y_inf - a * x^(-beta) via deterministic grid + golden-section profile OLS over beta."""
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if x > 0.0 and math.isfinite(y)]
    if len(pairs) < 3:
        return {"n": len(pairs), "y_inf": None, "a": None, "beta": None, "r2": None}
    xv = np.asarray([p[0] for p in pairs], dtype=np.float64)
    yv = np.asarray([p[1] for p in pairs], dtype=np.float64)
    ss_tot = float(np.sum((yv - float(np.mean(yv))) ** 2))
    if ss_tot <= 1e-15:
        return {"n": len(pairs), "y_inf": round(float(yv[0]), 6), "a": 0.0, "beta": 0.0, "r2": 1.0}

    def _eval_beta(beta: float) -> tuple[float, float, float]:
        z = xv ** (-beta)
        # Solve y = y_inf - a * z  =>  y = c0 + c1 * z with a = -c1
        z_mean = float(np.mean(z))
        y_mean = float(np.mean(yv))
        denom = float(np.sum((z - z_mean) ** 2))
        if denom <= 1e-18:
            return float("inf"), y_mean, 0.0
        c1 = float(np.sum((z - z_mean) * (yv - y_mean)) / denom)
        c0 = y_mean - c1 * z_mean
        pred = c0 + c1 * z
        sse = float(np.sum((yv - pred) ** 2))
        return sse, c0, -c1

    # Coarse log-spaced + linear grid over beta in [0.05, 3.0]
    grid = np.unique(np.concatenate([np.geomspace(0.05, 3.0, 120), np.linspace(0.05, 3.0, 60)]))
    best_beta = float(grid[0])
    best_sse, best_yinf, best_a = _eval_beta(best_beta)
    for b in grid[1:]:
        sse, yinf, a = _eval_beta(float(b))
        if sse < best_sse:
            best_sse, best_yinf, best_a, best_beta = sse, yinf, a, float(b)

    # Local refinement around best_beta
    lo = max(0.02, best_beta * 0.85)
    hi = min(4.0, best_beta * 1.15)
    for b in np.linspace(lo, hi, 81):
        sse, yinf, a = _eval_beta(float(b))
        if sse < best_sse:
            best_sse, best_yinf, best_a, best_beta = sse, yinf, a, float(b)

    r2 = 1.0 - best_sse / ss_tot
    return {
        "n": len(pairs),
        "y_inf": round(float(best_yinf), 6),
        "a": round(float(best_a), 6),
        "beta": round(float(best_beta), 5),
        "r2": round(float(r2), 5),
    }


# ---------------------------------------------------------------------------
# Block 1: P1.4 Multimodal Output-Track Bits
# ---------------------------------------------------------------------------


def _extract_open_readout(vals: Mapping[str, Any], h0_emp: float, h_unif: float) -> dict[str, Any]:
    h_raw = _safe_float(vals.get("H_theta_X_given_S_bits"))
    h_cal = _safe_float(vals.get("H_theta_X_given_S_cal_bits"))
    dcal = _safe_float(vals.get("Delta_cal_X_given_S_bits"))
    dh_emp = _safe_float(vals.get("delta_h_X_given_S_bits"))
    dh_emp_cal = _safe_float(vals.get("delta_h_X_given_S_cal_bits"))
    dh_unif = (h_unif - h_raw) if h_raw is not None else None
    dh_unif_cal = (h_unif - h_cal) if h_cal is not None else None
    return {
        "H_theta_X_given_S_bits": _round_opt(h_raw),
        "H_theta_X_given_S_cal_bits": _round_opt(h_cal),
        "Delta_cal_X_given_S_bits": _round_opt(dcal),
        "optimal_temperature": _round_opt(_safe_float(vals.get("optimal_temperature")), 4),
        "delta_h_X_given_S_empirical_bits": _round_opt(dh_emp),
        "delta_h_X_given_S_empirical_cal_bits": _round_opt(dh_emp_cal),
        "delta_h_X_given_S_uniform_ref_bits": _round_opt(dh_unif),
        "delta_h_X_given_S_uniform_ref_cal_bits": _round_opt(dh_unif_cal),
        "token_accuracy": _round_opt(_safe_float(vals.get("token_accuracy"))),
        "n_sequences": vals.get("n_sequences"),
        "total_residues": vals.get("total_residues"),
    }


def _uniref50_gbits_entry(
    delta_h_x_raw: float | None,
    delta_h_x_cal: float | None,
    delta_h_s_raw: float | None,
    delta_h_s_cal: float | None,
    n_params_non_emb: int | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, n_res in (
        ("uniref50_eligible_5p38B", UNIREF50_ELIGIBLE_RESIDUES),
        ("uniref50_all_17p28B", UNIREF50_ALL_RESIDUES),
    ):
        kx_raw = (delta_h_x_raw * n_res / 1e9) if delta_h_x_raw is not None else None
        kx_cal = (delta_h_x_cal * n_res / 1e9) if delta_h_x_cal is not None else None
        ks_raw = (delta_h_s_raw * n_res / 1e9) if delta_h_s_raw is not None else None
        ks_cal = (delta_h_s_cal * n_res / 1e9) if delta_h_s_cal is not None else None
        ksx_raw = (ks_raw + kx_raw) if (ks_raw is not None and kx_raw is not None) else None
        ksx_cal = (ks_cal + kx_cal) if (ks_cal is not None and kx_cal is not None) else None
        bpp_x_cal = (
            (kx_cal * 1e9 / float(n_params_non_emb))
            if (kx_cal is not None and n_params_non_emb and n_params_non_emb > 0)
            else None
        )
        bpp_sx_cal = (
            (ksx_cal * 1e9 / float(n_params_non_emb))
            if (ksx_cal is not None and n_params_non_emb and n_params_non_emb > 0)
            else None
        )
        out[label] = {
            "K_X_given_S_raw_gbits": _round_opt(kx_raw, 4),
            "K_X_given_S_cal_gbits": _round_opt(kx_cal, 4),
            "K_S_raw_gbits": _round_opt(ks_raw, 4),
            "K_S_cal_gbits": _round_opt(ks_cal, 4),
            "K_SX_total_raw_gbits": _round_opt(ksx_raw, 4),
            "K_SX_total_cal_gbits": _round_opt(ksx_cal, 4),
            "c_app_X_given_S_cal_bpp_non_emb": _round_opt(bpp_x_cal, 4),
            "c_app_SX_total_cal_bpp_non_emb": _round_opt(bpp_sx_cal, 4),
        }
    return out


def summarize_track_bits(
    track_bits_dir: Path,
    *,
    open_audit_summary_path: Path | None = None,
    rescore_dir: Path | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Summarize P1.4 Multimodal Output-Track Bits across open models and 12/12 controlled joint_to_seq runs."""
    if not track_bits_dir.is_dir():
        raise FileNotFoundError(f"track_bits directory not found: {track_bits_dir}")

    # Load open PLM audit sequence baselines when available (for cross-reference only, never faking joint_bits)
    open_audit_by_id: dict[str, Mapping[str, Any]] = {}
    if open_audit_summary_path is not None and open_audit_summary_path.is_file():
        oa = json.loads(open_audit_summary_path.read_text(encoding="utf-8"))
        for m in oa.get("models") or []:
            if isinstance(m, Mapping) and m.get("model_id"):
                open_audit_by_id[str(m["model_id"])] = m

    # Load pure_seq clean rescore Delta_cal(S) for AR sacrificial sink comparison
    pure_seq_rescore: dict[tuple[str, str], Mapping[str, Any]] = {}
    if rescore_dir is not None and rescore_dir.is_dir():
        for rf in sorted(rescore_dir.glob("rescore_mm_pure_seq_*.json")):
            doc = json.loads(rf.read_text(encoding="utf-8"))
            sc = str(doc.get("scale_id") or "")
            obj = canonicalize_objective(str(doc.get("objective") or ""))
            pure_seq_rescore[(sc, obj)] = doc

    codebook_refs: dict[str, dict[str, Any]] = {}
    for ref_name in ("ref_hist_esm3.json", "ref_hist_dplm2.json"):
        rp = track_bits_dir / ref_name
        if rp.is_file():
            rd = json.loads(rp.read_text(encoding="utf-8"))
            tid = str(rd.get("tokenizer_id") or ref_name)
            codebook_refs[tid] = {
                "codebook_size": int(rd["codebook_size"]),
                "H_uniform_codebook_bits": _round_opt(_safe_float(rd.get("H_uniform_codebook_bits"))),
                "H0_empirical_bits": _round_opt(_safe_float(rd.get("H0_empirical_bits"))),
                "H0_miller_madow_bits": _round_opt(_safe_float(rd.get("H0_miller_madow_bits"))),
                "codebook_nonuniformity_bits": _round_opt(_safe_float(rd.get("codebook_nonuniformity_bits"))),
                "n_active_codes": int(rd.get("n_active_codes", 0)),
                "codebook_utilization": _round_opt(_safe_float(rd.get("codebook_utilization"))),
                "n_ref_domains": int(rd.get("n_ref_domains", 0)),
                "n_ref_tokens": int(rd.get("n_ref_tokens", 0)),
                "reference_source": str(rd.get("reference_source") or ""),
            }

    open_model_files = sorted(
        f
        for f in track_bits_dir.glob("track_bits_*.json")
        if not f.name.startswith("track_bits_summary_")
        and not f.name.startswith("track_bits_mm_joint_to_seq_")
        and not f.name.endswith(".sha256")
    )
    open_models: list[dict[str, Any]] = []
    open_by_id: dict[str, dict[str, Any]] = {}

    for mf in open_model_files:
        doc = json.loads(mf.read_text(encoding="utf-8"))
        mid = str(doc.get("model_id") or mf.stem.removeprefix("track_bits_"))
        m_meta = doc.get("model") or {}
        h0_info = doc.get("h0_codebook") or {}
        h0_emp = float(h0_info["H0_empirical_bits"])
        h_unif = float(h0_info["H_uniform_codebook_bits"])
        p_ne = m_meta.get("n_params_non_emb")
        p_tot = m_meta.get("n_params_total")
        if p_ne is None and mid in open_audit_by_id:
            p_ne = open_audit_by_id[mid].get("n_params_non_emb")
            p_tot = open_audit_by_id[mid].get("n_params_total")
        p_ne_int = int(p_ne) if p_ne is not None else None
        p_tot_int = int(p_tot) if p_tot is not None else None

        by_group_out: dict[str, dict[str, Any]] = {}
        for grp, ro_map in sorted((doc.get("by_domain_group") or {}).items()):
            by_group_out[grp] = {
                ro: _extract_open_readout(vals, h0_emp, h_unif)
                for ro, vals in sorted(ro_map.items())
                if isinstance(vals, Mapping)
            }
        overall_out = {
            ro: _extract_open_readout(vals, h0_emp, h_unif)
            for ro, vals in sorted((doc.get("overall") or {}).items())
            if isinstance(vals, Mapping)
        }

        # Paired joint demand K(S, X) = K(S) + K(X|S)
        jb = doc.get("joint_bits")
        joint_summary: dict[str, Any] = {"has_direct_joint_bits": isinstance(jb, Mapping)}
        if isinstance(jb, Mapping):
            for scope_key in ("overall",):
                scope_map = jb.get(scope_key) or {}
                joint_summary[scope_key] = {}
                for ro, jv in sorted(scope_map.items()):
                    dh_s = _safe_float(jv.get("delta_h_S_bits"))
                    dh_s_cal = _safe_float(jv.get("delta_h_S_cal_bits"))
                    dh_x = _safe_float(jv.get("delta_h_X_given_S_bits"))
                    dh_x_cal = _safe_float(jv.get("delta_h_X_given_S_cal_bits"))
                    dh_sx = _safe_float(jv.get("delta_h_S_X_joint_bits"))
                    dh_sx_cal = _safe_float(jv.get("delta_h_S_X_joint_cal_bits"))
                    joint_summary[scope_key][ro] = {
                        "delta_h_S_bits": _round_opt(dh_s),
                        "delta_h_S_cal_bits": _round_opt(dh_s_cal),
                        "delta_h_X_given_S_bits": _round_opt(dh_x),
                        "delta_h_X_given_S_cal_bits": _round_opt(dh_x_cal),
                        "delta_h_S_X_joint_bits": _round_opt(dh_sx),
                        "delta_h_S_X_joint_cal_bits": _round_opt(dh_sx_cal),
                        "structure_track_share_of_joint_cal": _round_opt(
                            dh_x_cal / dh_sx_cal if (dh_x_cal is not None and dh_sx_cal and dh_sx_cal > 0) else None, 4
                        ),
                        "joint_to_seq_multiplier_cal": _round_opt(
                            dh_sx_cal / dh_s_cal if (dh_sx_cal is not None and dh_s_cal and dh_s_cal > 0) else None, 4
                        ),
                    }
            joint_summary["by_domain_group"] = {}
            for grp, gmap in sorted((jb.get("by_domain_group") or {}).items()):
                joint_summary["by_domain_group"][grp] = {}
                for ro, jv in sorted(gmap.items()):
                    dh_s_cal = _safe_float(jv.get("delta_h_S_cal_bits"))
                    dh_x_cal = _safe_float(jv.get("delta_h_X_given_S_cal_bits"))
                    dh_sx_cal = _safe_float(jv.get("delta_h_S_X_joint_cal_bits"))
                    joint_summary["by_domain_group"][grp][ro] = {
                        "delta_h_S_bits": _round_opt(_safe_float(jv.get("delta_h_S_bits"))),
                        "delta_h_S_cal_bits": _round_opt(dh_s_cal),
                        "delta_h_X_given_S_bits": _round_opt(_safe_float(jv.get("delta_h_X_given_S_bits"))),
                        "delta_h_X_given_S_cal_bits": _round_opt(dh_x_cal),
                        "delta_h_S_X_joint_bits": _round_opt(_safe_float(jv.get("delta_h_S_X_joint_bits"))),
                        "delta_h_S_X_joint_cal_bits": _round_opt(dh_sx_cal),
                        "structure_track_share_of_joint_cal": _round_opt(
                            dh_x_cal / dh_sx_cal if (dh_x_cal is not None and dh_sx_cal and dh_sx_cal > 0) else None, 4
                        ),
                    }

        # UniRef50 Gbits scaling on natural_cath_s40 across key readouts (mdm_16, mlm_15, all_mask)
        nat = by_group_out.get("natural_cath_s40") or {}
        jb_nat = ((jb or {}).get("by_domain_group") or {}).get("natural_cath_s40") or {}
        uniref50_scaling: dict[str, Any] = {}
        for ro in ("mdm_16", "mlm_15", "loo", "all_mask"):
            if ro not in nat:
                continue
            r_nat = nat[ro]
            j_ro = jb_nat.get(ro) or {}
            uniref50_scaling[ro] = _uniref50_gbits_entry(
                delta_h_x_raw=r_nat.get("delta_h_X_given_S_empirical_bits"),
                delta_h_x_cal=r_nat.get("delta_h_X_given_S_empirical_cal_bits"),
                delta_h_s_raw=_safe_float(j_ro.get("delta_h_S_bits")),
                delta_h_s_cal=_safe_float(j_ro.get("delta_h_S_cal_bits")),
                n_params_non_emb=p_ne_int,
            )

        # Optional open-audit sequence reference for models with direct audit entry
        oa_ref = open_audit_by_id.get(mid)
        open_audit_seq_ref = None
        if oa_ref is not None:
            open_audit_seq_ref = {
                "primary_readout": oa_ref.get("primary_readout"),
                "B_total_gbits_elig": oa_ref.get("B_total_gbits_elig"),
                "B_total_gbits_all": oa_ref.get("B_total_gbits_all"),
                "c_app_bpp_elig": oa_ref.get("c_app_bpp_elig"),
                "c_app_bpp_all": oa_ref.get("c_app_bpp_all"),
            }

        entry = {
            "model_id": mid,
            "model_family": str(doc.get("model_family") or ""),
            "codebook_name": str(doc.get("codebook_name") or ""),
            "codebook_size": int(doc.get("codebook_size", 0)),
            "is_factorized_bit_head": bool(doc.get("is_factorized_bit_head", False)),
            "n_params_non_emb": p_ne_int,
            "n_params_total": p_tot_int,
            "H0_empirical_bits": _round_opt(h0_emp),
            "H_uniform_codebook_bits": _round_opt(h_unif),
            "by_domain_group": by_group_out,
            "overall": overall_out,
            "joint_demand_K_S_X": joint_summary,
            "uniref50_gbits_scaling_natural": uniref50_scaling,
            "open_audit_seq_reference": open_audit_seq_ref,
        }
        open_models.append(entry)
        open_by_id[mid] = entry

    # DPLM-2 scaling ladder & factorized bit-head comparison
    dplm2_ladder_ids = ["dplm2-150m", "dplm2-650m", "dplm2-3b"]
    dplm2_ladder: list[dict[str, Any]] = []
    for mid in dplm2_ladder_ids:
        if mid not in open_by_id:
            continue
        em = open_by_id[mid]
        nat = em["by_domain_group"].get("natural_cath_s40") or {}
        dn = em["by_domain_group"].get("de_novo_zero_hit") or {}
        dplm2_ladder.append(
            {
                "model_id": mid,
                "n_params_non_emb": em["n_params_non_emb"],
                "natural_mdm16_delta_h_X_given_S_emp": (nat.get("mdm_16") or {}).get("delta_h_X_given_S_empirical_bits"),
                "natural_mdm16_delta_h_X_given_S_cal": (nat.get("mdm_16") or {}).get("delta_h_X_given_S_empirical_cal_bits"),
                "natural_mdm16_Delta_cal": (nat.get("mdm_16") or {}).get("Delta_cal_X_given_S_bits"),
                "natural_all_mask_delta_h_X_given_S_emp": (nat.get("all_mask") or {}).get("delta_h_X_given_S_empirical_bits"),
                "natural_all_mask_Delta_cal": (nat.get("all_mask") or {}).get("Delta_cal_X_given_S_bits"),
                "denovo_mdm16_delta_h_X_given_S_emp": (dn.get("mdm_16") or {}).get("delta_h_X_given_S_empirical_bits"),
                "denovo_mdm16_Delta_cal": (dn.get("mdm_16") or {}).get("Delta_cal_X_given_S_bits"),
                "uniref50_elig_K_X_given_S_cal_gbits_mdm16": (
                    (em["uniref50_gbits_scaling_natural"].get("mdm_16") or {})
                    .get("uniref50_eligible_5p38B", {})
                    .get("K_X_given_S_cal_gbits")
                ),
            }
        )

    bit_head_comparison = None
    if "dplm2-650m" in open_by_id and "dplm2-bit-650m" in open_by_id:
        sm = open_by_id["dplm2-650m"]
        bm = open_by_id["dplm2-bit-650m"]
        bit_head_comparison = {}
        for grp in ("natural_cath_s40", "de_novo_zero_hit"):
            bit_head_comparison[grp] = {}
            for ro in ("all_mask", "mdm_16", "mlm_15", "loo"):
                s_ro = (sm["by_domain_group"].get(grp) or {}).get(ro) or {}
                b_ro = (bm["by_domain_group"].get(grp) or {}).get(ro) or {}
                bit_head_comparison[grp][ro] = {
                    "softmax_delta_h_emp": s_ro.get("delta_h_X_given_S_empirical_bits"),
                    "bit_head_delta_h_emp": b_ro.get("delta_h_X_given_S_empirical_bits"),
                    "softmax_delta_h_cal": s_ro.get("delta_h_X_given_S_empirical_cal_bits"),
                    "bit_head_delta_h_cal": b_ro.get("delta_h_X_given_S_empirical_cal_bits"),
                    "softmax_Delta_cal": s_ro.get("Delta_cal_X_given_S_bits"),
                    "bit_head_Delta_cal": b_ro.get("Delta_cal_X_given_S_bits"),
                    "delta_Delta_cal_bit_minus_softmax": _delta(
                        b_ro.get("Delta_cal_X_given_S_bits"), s_ro.get("Delta_cal_X_given_S_bits")
                    ),
                    "softmax_token_acc": s_ro.get("token_accuracy"),
                    "bit_head_token_acc": b_ro.get("token_accuracy"),
                }

    # Controlled 12/12 joint_to_seq runs
    j2s_files = sorted(
        f
        for f in track_bits_dir.glob("track_bits_mm_joint_to_seq_*.json")
        if not f.name.endswith(".sha256")
    )
    j2s_runs: list[dict[str, Any]] = []
    j2s_by_cell: dict[tuple[str, str], dict[str, Any]] = {}
    n_train_tokens_3di: int | None = None

    for jf in j2s_files:
        doc = json.loads(jf.read_text(encoding="utf-8"))
        h0_info = doc.get("h0_codebook") or {}
        if "foldseek_3di" not in codebook_refs and h0_info:
            codebook_refs["foldseek_3di"] = {
                "codebook_size": int(h0_info.get("codebook_size", 20)),
                "H_uniform_codebook_bits": _round_opt(_safe_float(h0_info.get("H_uniform_codebook_bits"))),
                "H0_empirical_bits": _round_opt(_safe_float(h0_info.get("H0_empirical_bits"))),
                "H0_miller_madow_bits": _round_opt(_safe_float(h0_info.get("H0_miller_madow_bits"))),
                "codebook_nonuniformity_bits": _round_opt(_safe_float(h0_info.get("codebook_nonuniformity_bits"))),
                "n_active_codes": int(h0_info.get("n_active_codes", 20)),
                "codebook_utilization": _round_opt(_safe_float(h0_info.get("codebook_utilization"))),
                "n_ref_domains": int(h0_info.get("n_ref_domains", 0)),
                "n_ref_tokens": int(h0_info.get("n_ref_tokens", 0)),
                "reference_source": str(h0_info.get("reference_source") or ""),
            }
        if n_train_tokens_3di is None and h0_info.get("n_ref_tokens"):
            n_train_tokens_3di = int(h0_info["n_ref_tokens"])

        run_id = str(doc.get("run_id") or jf.stem.removeprefix("track_bits_"))
        obj = canonicalize_objective(str(doc.get("objective") or ""))
        scale = str(doc.get("scale_id") or "")
        dec = doc.get("decomposition") or {}
        jb_uf = (doc.get("joint_bits") or {}).get("unseen_fold") or {}
        jb_tr = (doc.get("joint_bits") or {}).get("train") or {}
        h_unif = float(dec.get("H_uniform_codebook_bits") or LOG2_20)
        h_uf_x = _safe_float(dec.get("H_unseen_fold_X_given_S"))
        dcal_x = _safe_float(dec.get("Delta_cal_unseen_fold_X_given_S"))
        h_uf_x_cal = (h_uf_x - dcal_x) if (h_uf_x is not None and dcal_x is not None) else None

        dh_s_raw = _safe_float(jb_uf.get("delta_h_S_bits"))
        dh_s_cal = _safe_float(jb_uf.get("delta_h_S_cal_bits"))
        dcal_s = (dh_s_cal - dh_s_raw) if (dh_s_cal is not None and dh_s_raw is not None) else None
        dh_x_raw = _safe_float(dec.get("delta_h_univ_X_given_S"))
        dh_x_cal = _safe_float(dec.get("delta_h_univ_X_given_S_cal"))
        dh_sx_raw = _safe_float(jb_uf.get("delta_h_S_X_joint_bits"))
        dh_sx_cal = _safe_float(jb_uf.get("delta_h_S_X_joint_cal_bits"))

        n_tok = int(h0_info.get("n_ref_tokens") or 0)
        k_s_train_mbits = (
            _round_opt(_safe_float(jb_tr.get("delta_h_S_bits")) * n_tok / 1e6, 4)
            if (n_tok > 0 and _safe_float(jb_tr.get("delta_h_S_bits")) is not None)
            else None
        )
        k_x_train_mbits = (
            _round_opt(_safe_float(jb_tr.get("delta_h_X_given_S_bits")) * n_tok / 1e6, 4)
            if (n_tok > 0 and _safe_float(jb_tr.get("delta_h_X_given_S_bits")) is not None)
            else None
        )
        k_sx_train_mbits = (
            _round_opt(_safe_float(jb_tr.get("delta_h_S_X_joint_bits")) * n_tok / 1e6, 4)
            if (n_tok > 0 and _safe_float(jb_tr.get("delta_h_S_X_joint_bits")) is not None)
            else None
        )

        rec = {
            "run_id": run_id,
            "scale_id": scale,
            "objective": obj,
            "epoch": int(doc.get("epoch", 200)),
            "H0_empirical_bits": _round_opt(_safe_float(dec.get("H0_empirical_bits"))),
            "H_uniform_codebook_bits": _round_opt(h_unif),
            "H_train_X_given_S": _round_opt(_safe_float(dec.get("H_train_X_given_S"))),
            "H_unseen_homolog_X_given_S": _round_opt(_safe_float(dec.get("H_unseen_homolog_X_given_S"))),
            "H_unseen_fold_X_given_S": _round_opt(h_uf_x),
            "H_unseen_fold_X_given_S_cal": _round_opt(h_uf_x_cal),
            "Delta_cal_X_given_S": _round_opt(dcal_x),
            "delta_h_univ_X_given_S_emp": _round_opt(dh_x_raw),
            "delta_h_univ_X_given_S_emp_cal": _round_opt(dh_x_cal),
            "delta_h_univ_X_given_S_unif_ref": _round_opt((h_unif - h_uf_x) if h_uf_x is not None else None),
            "delta_h_univ_X_given_S_unif_ref_cal": _round_opt(
                (h_unif - h_uf_x_cal) if h_uf_x_cal is not None else None
            ),
            "delta_h_spec_X_given_S": _round_opt(_safe_float(dec.get("delta_h_spec_X_given_S"))),
            "delta_h_res_X_given_S": _round_opt(_safe_float(dec.get("delta_h_res_X_given_S"))),
            "delta_h_S_unseen_fold": _round_opt(dh_s_raw),
            "delta_h_S_unseen_fold_cal": _round_opt(dh_s_cal),
            "Delta_cal_S_inferred_from_joint": _round_opt(dcal_s),
            "delta_h_S_X_joint_unseen_fold": _round_opt(dh_sx_raw),
            "delta_h_S_X_joint_unseen_fold_cal": _round_opt(dh_sx_cal),
            "structure_track_share_of_joint_cal": _round_opt(
                (dh_x_cal / dh_sx_cal) if (dh_x_cal is not None and dh_sx_cal is not None and dh_sx_cal > 0.05) else None,
                4,
            ),
            "train_corpus_K_S_mbits": k_s_train_mbits,
            "train_corpus_K_X_given_S_mbits": k_x_train_mbits,
            "train_corpus_K_SX_total_mbits": k_sx_train_mbits,
        }
        j2s_runs.append(rec)
        j2s_by_cell[(scale, obj)] = rec

    j2s_runs.sort(
        key=lambda r: (
            SCALE_ORDER.index(r["scale_id"]) if r["scale_id"] in SCALE_ORDER else 99,
            OBJ_ORDER.index(r["objective"]) if r["objective"] in OBJ_ORDER else 99,
        )
    )

    # AR sacrificial structure-head sink diagnostic across scales and objectives
    sink_rows: list[dict[str, Any]] = []
    for sc in SCALE_ORDER:
        for obj in OBJ_ORDER:
            jr = j2s_by_cell.get((sc, obj))
            if jr is None:
                continue
            ps_doc = pure_seq_rescore.get((sc, obj))
            ps_dcal_s = None
            if ps_doc is not None:
                ps_tt = (ps_doc.get("three_tier_bits") or {}).get("native") or {}
                ps_dcal_s = _safe_float(ps_tt.get("Delta_cal"))
            j_dcal_s = jr.get("Delta_cal_S_inferred_from_joint")
            j_dcal_x = jr.get("Delta_cal_X_given_S")
            reduction_frac = (
                round((ps_dcal_s - j_dcal_s) / ps_dcal_s, 4)
                if (ps_dcal_s is not None and j_dcal_s is not None and ps_dcal_s > 1e-6)
                else None
            )
            sink_ratio = (
                round(j_dcal_x / j_dcal_s, 4)
                if (j_dcal_x is not None and j_dcal_s is not None and j_dcal_s > 1e-6)
                else None
            )
            sink_rows.append(
                {
                    "scale_id": sc,
                    "objective": obj,
                    "pure_seq_Delta_cal_S": _round_opt(ps_dcal_s),
                    "joint_to_seq_Delta_cal_S": j_dcal_s,
                    "seq_Delta_cal_reduction_frac": reduction_frac,
                    "joint_to_seq_Delta_cal_X_given_S": j_dcal_x,
                    "joint_to_seq_delta_h_res_X_given_S": jr.get("delta_h_res_X_given_S"),
                    "joint_to_seq_delta_h_univ_X_given_S_cal": jr.get("delta_h_univ_X_given_S_emp_cal"),
                    "struct_to_seq_Delta_cal_ratio": sink_ratio,
                }
            )

    report: dict[str, Any] = {
        "schema": "multimodal_output_track_bits_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _resolve_git_commit(git_commit),
        "bundle_sha256": _bundle_sha256_from_files(list(open_model_files) + list(j2s_files)),
        "counts": {
            "n_open_models": len(open_models),
            "n_controlled_joint_to_seq": len(j2s_runs),
            "n_codebooks": len(codebook_refs),
        },
        "uniref50_residue_anchors": {
            "uniref50_eligible_5p38B": UNIREF50_ELIGIBLE_RESIDUES,
            "uniref50_all_17p28B": UNIREF50_ALL_RESIDUES,
        },
        "codebook_references": codebook_refs,
        "open_multimodal_models": sorted(open_models, key=lambda r: r["model_id"]),
        "dplm2_scaling_and_bit_head": {
            "scale_ladder": dplm2_ladder,
            "softmax_650m_vs_factorized_bit_650m": bit_head_comparison,
        },
        "controlled_joint_to_seq_12": j2s_runs,
        "ar_sacrificial_structure_head_sink": {
            "interpretation": (
                "Under AR joint pretraining (0.5M-8M), the auxiliary 3Di structure output head absorbs "
                "overcapacity memorization (Delta_cal(X|S)=0.31->2.42->15.49 bits, delta_h_res(X|S)=19.09 bits at 8M), "
                "reducing sequence-track Delta_cal(S) by 91.6%-97.5% relative to pure_seq AR until 35M overflows both "
                "heads (Delta_cal(S)=16.58, Delta_cal(X|S)=12.94). In contrast, MDM retains positive universal "
                "structure bits (+0.75..+0.96 bits/res) with near-zero calibration excess (<=0.094 bits) across all scales."
            ),
            "by_scale_objective": sink_rows,
        },
    }
    assert_no_forbidden_infra_strings(report, label="multimodal_output_track_bits_summary")
    return report


# ---------------------------------------------------------------------------
# Block 2: P2.8 Fine-Grained Family Diversity Scaling (M = 64 .. 4096)
# ---------------------------------------------------------------------------


def _extract_m4096_milestone(m: Mapping[str, Any]) -> dict[str, Any]:
    tt_all = m.get("three_tier_bits") or {}
    tt = tt_all.get("native") or {}
    tcal = tt_all.get("temperature_calibration") or {}
    msg = m.get("megascale") or {}
    ms_bs = msg.get("by_stratum") or {}
    pg_ms = m.get("proteingym_milestone") or {}
    pg_full = m.get("proteingym_full") or {}
    ct_lr = (m.get("contacts") or {}).get("long_range_sep_ge_24") or {}

    h_uf = _safe_float(tt.get("H_unseen_fold"))
    h_uf_cal = _safe_float(
        tt.get("H_unseen_fold_cal")
        if tt.get("H_unseen_fold_cal") is not None
        else tcal.get("calibrated_bits_per_tok")
    )
    # Strictly NEVER proxy missing Delta_cal
    dcal = _safe_float(
        tt.get("Delta_cal")
        if tt.get("Delta_cal") is not None
        else (
            tcal.get("Delta_cal")
            if tcal.get("Delta_cal") is not None
            else tcal.get("calibration_excess_bits")
        )
    )
    dh_u_cal = (LOG2_20 - h_uf_cal) if h_uf_cal is not None else None
    return {
        "epoch": int(m.get("epoch", 0)),
        "H_train": _round_opt(_safe_float(tt.get("H_train"))),
        "H_unseen_homolog": _round_opt(_safe_float(tt.get("H_unseen_homolog"))),
        "H_unseen_fold": _round_opt(h_uf),
        "H_unseen_fold_cal": _round_opt(h_uf_cal),
        "Delta_cal": _round_opt(dcal),
        "delta_h_univ": _round_opt(_safe_float(tt.get("delta_h_univ"))),
        "delta_h_univ_cal": _round_opt(dh_u_cal),
        "delta_h_spec": _round_opt(_safe_float(tt.get("delta_h_spec"))),
        "delta_h_res": _round_opt(_safe_float(tt.get("delta_h_res"))),
        "megascale_all": _round_opt(_safe_float(msg.get("overall_spearman_mean"))),
        "megascale_unseen_fold": _round_opt(_safe_float((ms_bs.get("unseen_fold_natural") or {}).get("spearman_mean"))),
        "megascale_de_novo": _round_opt(_safe_float((ms_bs.get("de_novo_design") or {}).get("spearman_mean"))),
        "proteingym_milestone": _round_opt(_safe_float(pg_ms.get("assay_mean_spearman"))),
        "proteingym_full": _round_opt(_safe_float(pg_full.get("assay_mean_spearman"))),
        "contacts_lr24_p_at_L": _round_opt(_safe_float(ct_lr.get("p_at_L"))),
        "contacts_lr24_auroc": _round_opt(_safe_float(ct_lr.get("auroc"))),
    }


def _peak_metric(traj: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    pts = [p for p in traj if p.get(key) is not None and int(p["epoch"]) > 0]
    if not pts:
        return {"epoch": None, "value": None}
    best = max(pts, key=lambda p: float(p[key]))
    return {"epoch": int(best["epoch"]), "value": float(best[key])}


def _parse_arm_m(arm_id: str) -> int:
    s = str(arm_id).strip().upper()
    if s.startswith("M") and s[1:].isdigit():
        return int(s[1:])
    raise ValueError(f"Cannot parse integer M from arm_id {arm_id!r}")


def summarize_family_diversity_m4096(
    p2_m4096_dir: Path,
    *,
    bundle_manifest_path: Path | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Summarize P2.8 Fine-Grained Family Diversity Scaling (21 runs across M=64..4096)."""
    rdir = p2_m4096_dir / "runs" if (p2_m4096_dir / "runs").is_dir() else p2_m4096_dir
    files = sorted(f for f in rdir.glob("*.json") if not f.name.endswith(".sha256"))
    if not files:
        raise FileNotFoundError(f"No p2_m4096 run JSONs found in {rdir}")

    runs_out: list[dict[str, Any]] = []
    by_obj: dict[str, list[dict[str, Any]]] = {o: [] for o in OBJ_ORDER}
    corpus_by_m: dict[int, dict[str, Any]] = {}

    for jf in files:
        doc = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping) or "milestones" not in doc:
            continue
        arm_id = str(doc.get("arm_id") or (doc.get("run_spec") or {}).get("arm_id") or "")
        m_val = _parse_arm_m(arm_id)
        obj = canonicalize_objective(str(doc.get("objective") or ""))
        cs = doc.get("corpus_stats") or {}
        pc = doc.get("parameter_counts") or {}
        traj = [_extract_m4096_milestone(m) for m in doc.get("milestones", []) if isinstance(m, Mapping)]
        traj.sort(key=lambda x: x["epoch"])
        final = traj[-1] if traj else {}

        n_seq = int(cs.get("n_train_sequences", 0))
        n_tok = int(cs.get("n_train_unique_tokens", 0))
        if m_val not in corpus_by_m and n_tok > 0:
            corpus_by_m[m_val] = {
                "M": m_val,
                "n_train_sequences": n_seq,
                "n_train_unique_tokens": n_tok,
                "mean_seqs_per_family": round(float(n_seq) / float(m_val), 3),
                "mean_tokens_per_family": round(float(n_tok) / float(m_val), 1),
            }

        takeoff = _estimate_trajectory_takeoff_abs005(traj)
        entry = {
            "run_id": str(doc.get("run_id") or jf.stem),
            "arm_id": arm_id,
            "M": m_val,
            "objective": obj,
            "scale_id": str(doc.get("scale_id") or "8m"),
            "status": str(doc.get("status") or "unknown"),
            "epoch_done": int(doc.get("epoch_done", final.get("epoch", 0))),
            "n_params_non_embedding": int(pc.get("n_params_non_embedding", 0)),
            "n_train_sequences": n_seq,
            "n_train_unique_tokens": n_tok,
            "E_gen": takeoff["E_gen"],
            "E_takeoff_abs005": takeoff["E_takeoff_abs005"],
            "W_abs005": takeoff["W_abs005"],
            "final_e150": final,
            "peaks": {
                "delta_h_univ": _peak_metric(traj, "delta_h_univ"),
                "megascale_all": _peak_metric(traj, "megascale_all"),
                "megascale_unseen_fold": _peak_metric(traj, "megascale_unseen_fold"),
                "proteingym_milestone": _peak_metric(traj, "proteingym_milestone"),
                "contacts_lr24_p_at_L": _peak_metric(traj, "contacts_lr24_p_at_L"),
                "contacts_lr24_auroc": _peak_metric(traj, "contacts_lr24_auroc"),
            },
            "trajectory": traj,
        }
        runs_out.append(entry)
        by_obj.setdefault(obj, []).append(entry)

    bundle_meta: dict[str, Any] = {}
    if bundle_manifest_path is not None and bundle_manifest_path.is_file():
        bm = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
        bundle_meta = {
            "knob": bm.get("knob"),
            "target_unique_tokens": bm.get("target_unique_tokens"),
            "fold_disjointness_verified": bm.get("fold_disjointness_verified"),
            "n_unseen_families": bm.get("n_unseen_families"),
            "eval_unseen_fold_sequences": (bm.get("splits") or {}).get("eval_unseen_fold", {}).get("n_sequences"),
            "eval_unseen_fold_tokens": (bm.get("splits") or {}).get("eval_unseen_fold", {}).get("total_tokens"),
        }

    # Fit quantitative scaling laws per objective across M
    scaling_fits: dict[str, Any] = {}
    for obj in OBJ_ORDER:
        grp = sorted(by_obj.get(obj, []), key=lambda r: r["M"])
        if not grp:
            continue
        ms = [float(r["M"]) for r in grp]
        finals = [r["final_e150"] for r in grp]

        def _series(key: str, *, use_peak: bool = False) -> list[float | None]:
            if use_peak:
                return [r["peaks"][key]["value"] for r in grp]
            return [f.get(key) for f in finals]

        dh_u = _series("delta_h_univ")
        dh_u_cal = _series("delta_h_univ_cal")
        dh_s = _series("delta_h_spec")
        dh_r = _series("delta_h_res")
        dcal = _series("Delta_cal")

        # Crossover M_min for Delta_cal <= 0.25 at E=150 and across all epochs
        def _m_min_le(vals: Sequence[float | None], threshold: float) -> int | None:
            passing = [int(m) for m, v in zip(ms, vals) if v is not None and v <= threshold]
            return min(passing) if passing else None

        m_min_dcal_e150 = _m_min_le(dcal, 0.25)
        m_min_by_epoch: dict[str, int | None] = {}
        all_epochs = sorted({int(pt["epoch"]) for r in grp for pt in r["trajectory"] if int(pt["epoch"]) > 0})
        for ep in all_epochs:
            ep_vals = [
                next((pt.get("Delta_cal") for pt in r["trajectory"] if int(pt["epoch"]) == ep), None)
                for r in grp
            ]
            m_min_by_epoch[f"E{ep}"] = _m_min_le(ep_vals, 0.25)

        # First epoch where Delta_cal > 0.25 per M (useful for AR calibration failure onset)
        first_fail_epoch_by_m: dict[str, int | None] = {}
        for r in grp:
            bad = [int(pt["epoch"]) for pt in r["trajectory"] if pt.get("Delta_cal") is not None and float(pt["Delta_cal"]) > 0.25]
            first_fail_epoch_by_m[f"M{r['M']}"] = min(bad) if bad else None

        def _paired_clean(vals: Sequence[float | None]) -> tuple[list[float], list[float]]:
            xs_c, ys_c = [], []
            for m, v in zip(ms, vals):
                if v is not None:
                    xs_c.append(m)
                    ys_c.append(float(v))
            return xs_c, ys_c

        xs_u, ys_u = _paired_clean(dh_u)
        xs_uc, ys_uc = _paired_clean(dh_u_cal)
        xs_s, ys_s = _paired_clean(dh_s)
        xs_r, ys_r = _paired_clean(dh_r)
        xs_dc, ys_dc = _paired_clean(dcal)

        downstream_summary: dict[str, Any] = {}
        for metric_name, key, is_peak in (
            ("megascale_all_final", "megascale_all", False),
            ("megascale_all_peak", "megascale_all", True),
            ("megascale_unseen_fold_final", "megascale_unseen_fold", False),
            ("megascale_unseen_fold_peak", "megascale_unseen_fold", True),
            ("proteingym_full_final", "proteingym_full", False),
            ("proteingym_milestone_peak", "proteingym_milestone", True),
            ("contacts_lr24_p_at_L_final", "contacts_lr24_p_at_L", False),
            ("contacts_lr24_p_at_L_peak", "contacts_lr24_p_at_L", True),
            ("contacts_lr24_auroc_final", "contacts_lr24_auroc", False),
            ("contacts_lr24_auroc_peak", "contacts_lr24_auroc", True),
        ):
            vals = _series(key, use_peak=is_peak)
            x_c, y_c = _paired_clean(vals)
            downstream_summary[metric_name] = {
                "by_M": {f"M{int(m)}": v for m, v in zip(ms, vals)},
                "spearman_r_vs_M": _spearman_r(x_c, y_c),
                "semilog2_fit": _fit_semilog2(x_c, y_c),
            }

        scaling_fits[obj] = {
            "M_values": [int(m) for m in ms],
            "delta_h_univ_vs_M": {
                "raw_by_M": {f"M{int(m)}": v for m, v in zip(ms, dh_u)},
                "cal_by_M": {f"M{int(m)}": v for m, v in zip(ms, dh_u_cal)},
                "raw_spearman_r": _spearman_r(xs_u, ys_u),
                "cal_spearman_r": _spearman_r(xs_uc, ys_uc),
                "raw_semilog2_fit": _fit_semilog2(xs_u, ys_u),
                "cal_semilog2_fit": _fit_semilog2(xs_uc, ys_uc),
                "raw_saturating_power_law": _fit_saturating_power_law(xs_u, ys_u),
                "cal_saturating_power_law": _fit_saturating_power_law(xs_uc, ys_uc),
            },
            "delta_h_spec_vs_M": {
                "by_M": {f"M{int(m)}": v for m, v in zip(ms, dh_s)},
                "spearman_r": _spearman_r(xs_s, ys_s),
                "power_law_decay_fit": _fit_power_law_decay(xs_s, ys_s),
                "semilog2_fit": _fit_semilog2(xs_s, ys_s),
                "M_min_delta_h_spec_le_0p05": _m_min_le(dh_s, 0.05),
            },
            "delta_h_res_vs_M": {
                "by_M": {f"M{int(m)}": v for m, v in zip(ms, dh_r)},
                "spearman_r": _spearman_r(xs_r, ys_r),
                "semilog2_fit": _fit_semilog2(xs_r, ys_r),
            },
            "Delta_cal_vs_M": {
                "by_M": {f"M{int(m)}": v for m, v in zip(ms, dcal)},
                "spearman_r": _spearman_r(xs_dc, ys_dc),
                "semilog2_fit": _fit_semilog2(xs_dc, ys_dc),
                "threshold_bits": 0.25,
                "M_min_delta_cal_le_0p25_at_E150": m_min_dcal_e150,
                "M_min_status_at_E150": (
                    f"le_{m_min_dcal_e150}" if m_min_dcal_e150 is not None else "exceeds_4096_at_fixed_5M_tokens"
                ),
                "M_min_delta_cal_le_0p25_by_epoch": m_min_by_epoch,
                "first_epoch_exceeding_0p25_by_M": first_fail_epoch_by_m,
            },
            "downstream_vs_M": downstream_summary,
        }

    runs_out.sort(key=lambda r: (OBJ_ORDER.index(r["objective"]) if r["objective"] in OBJ_ORDER else 99, r["M"]))

    b_sha = (
        hashlib.sha256(bundle_manifest_path.read_bytes()).hexdigest()
        if bundle_manifest_path is not None and bundle_manifest_path.is_file()
        else _bundle_sha256_from_files(files)
    )
    report: dict[str, Any] = {
        "schema": "family_diversity_m4096_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _resolve_git_commit(git_commit),
        "bundle_sha256": b_sha,
        "counts": {
            "n_runs_total": len(runs_out),
            "n_runs_complete": sum(1 for r in runs_out if r["status"] == "complete"),
            "n_M_levels": len(corpus_by_m),
            "n_objectives": len(scaling_fits),
        },
        "design": {
            "scale_id": "8m",
            "max_epochs": 150,
            "M_grid": sorted(corpus_by_m.keys()),
            "bundle_metadata": bundle_meta,
            "corpus_by_M": [corpus_by_m[m] for m in sorted(corpus_by_m.keys())],
        },
        "scaling_fits_by_objective": scaling_fits,
        "runs": runs_out,
    }
    assert_no_forbidden_infra_strings(report, label="family_diversity_m4096_summary")
    return report


# ---------------------------------------------------------------------------
# Block 3: P2.10b Wide-Backbone T=0.1, M=2,000 Knob-3 Semi-Synthetic Control
# ---------------------------------------------------------------------------


def summarize_knob3_wide_backbone_m2000(
    knob3_m2000_dir: Path,
    *,
    prior_layerwise_summary_path: Path | None = None,
    prior_stage2_summary_path: Path | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Compare wide-backbone T=0.1, M=2,000 Knob-3 runs + 27 probes against prior T=0.1, M=256 baseline."""
    rdir = knob3_m2000_dir / "runs" if (knob3_m2000_dir / "runs").is_dir() else knob3_m2000_dir
    run_files = sorted(f for f in rdir.glob("*.json") if not f.name.endswith(".sha256"))
    if not run_files:
        raise FileNotFoundError(f"No knob3_m2000 run JSONs found in {rdir}")

    probe_path = knob3_m2000_dir / "probing" / "probe_summary.json"
    probe_doc = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.is_file() else {}

    # Load M=256 T=0.1 prior baselines
    prior_probe_t0p1: dict[str, Mapping[str, Any]] = {}
    prior_probe_sweep: dict[str, Mapping[str, Any]] = {}
    if prior_layerwise_summary_path is not None and prior_layerwise_summary_path.is_file():
        lp = json.loads(prior_layerwise_summary_path.read_text(encoding="utf-8"))
        k3_syn = (lp.get("endpoints_43_synthesis") or {}).get("knob3_temperature_sweep_2m") or {}
        prior_probe_sweep = dict(k3_syn.get("by_objective") or {})
        for ck in (lp.get("endpoints_43_synthesis") or {}).get("per_checkpoint") or []:
            if ck.get("arm_id") == "T0p1":
                prior_probe_t0p1[canonicalize_objective(str(ck.get("objective") or ""))] = ck

    prior_run_t0p1: dict[str, Mapping[str, Any]] = {}
    if prior_stage2_summary_path is not None and prior_stage2_summary_path.is_file():
        s2 = json.loads(prior_stage2_summary_path.read_text(encoding="utf-8"))
        for r in s2.get("runs") or []:
            if r.get("arm_id") == "T0p1" and str(r.get("scale_id")) == "2m":
                prior_run_t0p1[canonicalize_objective(str(r.get("objective") or ""))] = r

    # Parse M=2,000 runs
    m2000_runs: dict[str, dict[str, Any]] = {}
    corpus_meta: dict[str, Any] = {}
    for rf in run_files:
        doc = json.loads(rf.read_text(encoding="utf-8"))
        obj = canonicalize_objective(str(doc.get("objective") or ""))
        cs = doc.get("corpus_stats") or {}
        if not corpus_meta and cs:
            corpus_meta = {
                "M_backbones": 2000,
                "temperature": 0.1,
                "n_train_sequences": int(cs.get("n_train_sequences", 0)),
                "n_train_unique_tokens": int(cs.get("n_train_unique_tokens", 0)),
                "n_eval_unseen_fold": int(cs.get("n_eval_unseen_fold", 0)),
                "n_eval_unseen_homolog": int(cs.get("n_eval_unseen_homolog", 0)),
            }
        traj = []
        for m in doc.get("milestones", []):
            tt = (m.get("three_tier_bits") or {}).get("native") or {}
            tcal = (m.get("three_tier_bits") or {}).get("temperature_calibration") or {}
            ct_lr = (m.get("contacts") or {}).get("long_range_sep_ge_24") or {}
            dcal = _safe_float(tt.get("Delta_cal") if tt.get("Delta_cal") is not None else tcal.get("Delta_cal"))
            traj.append(
                {
                    "epoch": int(m.get("epoch", 0)),
                    "H_train": _round_opt(_safe_float(tt.get("H_train"))),
                    "H_unseen_homolog": _round_opt(_safe_float(tt.get("H_unseen_homolog"))),
                    "H_unseen_fold": _round_opt(_safe_float(tt.get("H_unseen_fold"))),
                    "H_unseen_fold_cal": _round_opt(_safe_float(tt.get("H_unseen_fold_cal"))),
                    "Delta_cal": _round_opt(dcal),
                    "delta_h_univ": _round_opt(_safe_float(tt.get("delta_h_univ"))),
                    "delta_h_spec": _round_opt(_safe_float(tt.get("delta_h_spec"))),
                    "delta_h_res": _round_opt(_safe_float(tt.get("delta_h_res"))),
                    "contacts_lr24_auroc": _round_opt(_safe_float(ct_lr.get("auroc"))),
                    "contacts_lr24_p_at_L": _round_opt(_safe_float(ct_lr.get("p_at_L"))),
                }
            )
        traj.sort(key=lambda x: x["epoch"])
        takeoff = _estimate_trajectory_takeoff_abs005(traj)
        m2000_runs[obj] = {
            "run_id": str(doc.get("run_id") or rf.stem),
            "objective": obj,
            "scale_id": str(doc.get("scale_id") or "2m"),
            "status": str(doc.get("status") or "unknown"),
            "epoch_done": int(doc.get("epoch_done", 0)),
            "n_params_non_embedding": int((doc.get("parameter_counts") or {}).get("n_params_non_embedding", 0)),
            "E_gen": takeoff["E_gen"],
            "E_takeoff_abs005": takeoff["E_takeoff_abs005"],
            "W_abs005": takeoff["W_abs005"],
            "final_e300": traj[-1] if traj else {},
            "trajectory": traj,
        }

    # Parse M=2,000 27-checkpoint probing trajectories & final E=300 profiles
    probing_by_obj: dict[str, dict[str, Any]] = {}
    ckpts_by_obj: dict[str, list[Mapping[str, Any]]] = {o: [] for o in OBJ_ORDER}
    for ck in probe_doc.get("checkpoints") or []:
        obj = canonicalize_objective(str(ck.get("objective") or ""))
        ckpts_by_obj.setdefault(obj, []).append(ck)

    traj_profiles = probe_doc.get("trajectories") or {}
    for obj in OBJ_ORDER:
        cks = ckpts_by_obj.get(obj) or []
        # Deduplicate e0300 vs final by preferring *_final for epoch 300 in unique-epoch trajectory
        by_ep: dict[int, Mapping[str, Any]] = {}
        for ck in sorted(cks, key=lambda x: (int(x.get("E", 0)), 1 if str(x.get("checkpoint_id", "")).endswith("_final") else 0)):
            by_ep[int(ck.get("E", 0))] = ck
        probe_traj = []
        for ep in sorted(by_ep.keys()):
            ck = by_ep[ep]
            bur = ck.get("burial_pooled_r2") or {}
            ct = ck.get("contacts_lr_auroc") or {}
            probe_traj.append(
                {
                    "epoch": ep,
                    "checkpoint_id": str(ck.get("checkpoint_id") or ""),
                    "Delta_cal": _round_opt(_safe_float(ck.get("Delta_cal"))),
                    "H_unseen_fold": _round_opt(_safe_float(ck.get("H_unseen_fold"))),
                    "H_cal": _round_opt(_safe_float(ck.get("H_cal"))),
                    "burial_best_layer_idx": bur.get("best_layer_idx"),
                    "burial_best_layer_r2": _round_opt(_safe_float(bur.get("best_layer_score"))),
                    "burial_final_norm_retention": _round_opt(_safe_float(bur.get("final_norm_retention_ratio"))),
                    "contacts_lr_best_layer_idx": ct.get("best_layer_idx"),
                    "contacts_lr_best_layer_auroc": _round_opt(_safe_float(ct.get("best_layer_score"))),
                    "contacts_lr_zeroshot_auroc": _round_opt(_safe_float(ct.get("zeroshot_score"))),
                    "contacts_lr_head_retention": _round_opt(_safe_float(ct.get("head_retention_ratio"))),
                }
            )

        # Find layer_degradation_profile for this objective
        tprof = None
        for tk, tv in traj_profiles.items():
            if f"__{obj}__" in tk or (obj == "oa_uniform" and ("__oa_uniform__" in tk or "__mdm__" in tk)):
                tprof = tv.get("layer_degradation_profile") or {}
                break
        bur_layers = []
        if isinstance(tprof, Mapping):
            for lrec in (tprof.get("burial_pooled_r2") or {}).get("per_layer") or []:
                bur_layers.append(
                    {
                        "layer_idx": int(lrec["layer_idx"]),
                        "layer_name": str(lrec["layer_name"]),
                        "rel_depth": _round_opt(_safe_float(lrec.get("rel_depth")), 3),
                        "r2_at_E_peak": _round_opt(_safe_float(lrec.get("score_at_E_peak"))),
                        "r2_at_E_final": _round_opt(_safe_float(lrec.get("score_at_E_final"))),
                        "retention_peak_to_final": _round_opt(_safe_float(lrec.get("retention_ratio_peak_to_final"))),
                    }
                )
        final_probe = probe_traj[-1] if probe_traj else {}
        norm_f_r2 = next((layer["r2_at_E_final"] for layer in bur_layers if layer["layer_name"] == "norm_f"), None)
        if norm_f_r2 is None and final_probe.get("burial_best_layer_r2") is not None and final_probe.get("burial_final_norm_retention") is not None:
            norm_f_r2 = round(float(final_probe["burial_best_layer_r2"]) * float(final_probe["burial_final_norm_retention"]), 5)

        probing_by_obj[obj] = {
            "n_probed_checkpoints_raw": len(cks),
            "n_unique_epochs": len(probe_traj),
            "final_e300_probe": {**final_probe, "burial_norm_f_r2": norm_f_r2},
            "burial_per_layer_profile": bur_layers,
            "trajectory": probe_traj,
        }

    # Direct paired comparison: M=256 (T=0.1) vs M=2,000 (T=0.1) at 2M, E=300
    paired_comparison: list[dict[str, Any]] = []
    for obj in OBJ_ORDER:
        m2k_run = m2000_runs.get(obj)
        m2k_pr = (probing_by_obj.get(obj) or {}).get("final_e300_probe") or {}
        if m2k_run is None:
            continue
        m2k_f = m2k_run["final_e300"]
        p_pr = prior_probe_t0p1.get(obj) or {}
        p_rn = (prior_run_t0p1.get(obj) or {}).get("final_three_tier") or {}
        p_sw = prior_probe_sweep.get(obj) or {}

        dcal_m256 = _safe_float(p_pr.get("Delta_cal") if p_pr.get("Delta_cal") is not None else p_rn.get("Delta_cal"))
        dcal_m2000 = _safe_float(m2k_pr.get("Delta_cal") if m2k_pr.get("Delta_cal") is not None else m2k_f.get("Delta_cal"))
        dcal_fold = round(dcal_m256 / dcal_m2000, 3) if (dcal_m256 is not None and dcal_m2000 and dcal_m2000 > 1e-9) else None
        dcal_pct = round(100.0 * (dcal_m2000 - dcal_m256) / dcal_m256, 2) if (dcal_m256 and dcal_m2000 is not None) else None

        b256 = p_pr.get("burial_r2") or {}
        b_ret_256 = _safe_float(b256.get("retention_frac"))
        b_ret_2000 = _safe_float(m2k_pr.get("burial_final_norm_retention"))
        b_nf_256 = _safe_float(b256.get("final_value"))
        b_nf_2000 = _safe_float(m2k_pr.get("burial_norm_f_r2"))
        b_pk_256 = _safe_float(b256.get("peak_value"))
        b_pk_2000 = _safe_float(m2k_pr.get("burial_best_layer_r2"))

        c256 = p_pr.get("contacts_lr_auroc") or {}
        paired_comparison.append(
            {
                "objective": obj,
                "M256_T0p1": {
                    "Delta_cal": _round_opt(dcal_m256),
                    "H_unseen_fold": _round_opt(_safe_float(p_rn.get("H_unseen_fold") or p_pr.get("H_unseen_fold"))),
                    "H_unseen_fold_cal": _round_opt(_safe_float(p_rn.get("H_unseen_fold_cal") or p_pr.get("H_cal"))),
                    "delta_h_univ": _round_opt(_safe_float(p_rn.get("delta_h_univ"))),
                    "delta_h_spec": _round_opt(_safe_float(p_rn.get("delta_h_spec"))),
                    "delta_h_res": _round_opt(_safe_float(p_rn.get("delta_h_res"))),
                    "burial_peak_r2": _round_opt(b_pk_256),
                    "burial_norm_f_r2": _round_opt(b_nf_256),
                    "burial_final_norm_retention": _round_opt(b_ret_256),
                    "contacts_lr_peak_auroc": _round_opt(_safe_float(c256.get("peak_value"))),
                    "contacts_lr_final_norm_auroc": _round_opt(_safe_float(c256.get("final_value"))),
                    "sweep_mean_Delta_cal_T0p1_to_T1p2": _round_opt(_safe_float(p_sw.get("mean_Delta_cal"))),
                },
                "M2000_T0p1": {
                    "Delta_cal": _round_opt(dcal_m2000),
                    "H_unseen_fold": m2k_f.get("H_unseen_fold"),
                    "H_unseen_fold_cal": m2k_f.get("H_unseen_fold_cal"),
                    "delta_h_univ": m2k_f.get("delta_h_univ"),
                    "delta_h_spec": m2k_f.get("delta_h_spec"),
                    "delta_h_res": m2k_f.get("delta_h_res"),
                    "burial_peak_r2": _round_opt(b_pk_2000),
                    "burial_norm_f_r2": _round_opt(b_nf_2000),
                    "burial_final_norm_retention": _round_opt(b_ret_2000),
                    "contacts_lr_peak_auroc": m2k_pr.get("contacts_lr_best_layer_auroc"),
                    "contacts_lr_zeroshot_auroc": m2k_pr.get("contacts_lr_zeroshot_auroc"),
                    "contacts_lr_head_retention": m2k_pr.get("contacts_lr_head_retention"),
                },
                "shift_M256_to_M2000": {
                    "delta_Delta_cal_bits": _delta(dcal_m2000, dcal_m256),
                    "Delta_cal_pct_change": dcal_pct,
                    "Delta_cal_collapse_factor": dcal_fold,
                    "delta_burial_final_norm_retention": _delta(b_ret_2000, b_ret_256),
                    "delta_burial_norm_f_r2": _delta(b_nf_2000, b_nf_256),
                    "burial_norm_f_r2_ratio": (
                        round(b_nf_2000 / b_nf_256, 3) if (b_nf_2000 is not None and b_nf_256 and b_nf_256 > 1e-9) else None
                    ),
                    "delta_delta_h_univ": _delta(m2k_f.get("delta_h_univ"), _safe_float(p_rn.get("delta_h_univ"))),
                    "delta_delta_h_spec": _delta(m2k_f.get("delta_h_spec"), _safe_float(p_rn.get("delta_h_spec"))),
                },
            }
        )

    report: dict[str, Any] = {
        "schema": "knob3_wide_backbone_m2000_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _resolve_git_commit(git_commit),
        "bundle_sha256": _bundle_sha256_from_files(list(run_files) + ([probe_path] if probe_path.is_file() else [])),
        "counts": {
            "n_runs_m2000": len(m2000_runs),
            "n_runs_complete": sum(1 for r in m2000_runs.values() if r["status"] == "complete"),
            "n_probed_checkpoints_m2000": int(probe_doc.get("n_checkpoints", 0)),
            "n_paired_objectives": len(paired_comparison),
        },
        "corpus_m2000": corpus_meta,
        "paired_m256_vs_m2000_t0p1": paired_comparison,
        "m2000_runs": [m2000_runs[o] for o in OBJ_ORDER if o in m2000_runs],
        "m2000_layerwise_probing": probing_by_obj,
    }
    assert_no_forbidden_infra_strings(report, label="knob3_wide_backbone_m2000_summary")
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _write_and_verify(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    assert_no_forbidden_infra_strings(payload, label=path.stem)
    write_json_with_sha256(path, payload)
    size_bytes = path.stat().st_size
    if size_bytes >= MAX_SUMMARY_BYTES:
        raise ValueError(f"Written summary {path.name} is {size_bytes} bytes (>= {MAX_SUMMARY_BYTES} byte limit)")
    sha_path = Path(f"{path}.sha256")
    if not sha_path.is_file():
        raise FileNotFoundError(f"Missing sha256 sidecar: {sha_path}")
    return {
        "file": path.name,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "sha256_sidecar": sha_path.name,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Summarize completed P0/P1/P2 experimental blocks (track_bits, p2_m4096, "
            "knob3_m2000, and multimodal_3d_clean_rescore) into compact JSON + .sha256 reports."
        )
    )
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "output")
    p.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results/extensions/supply_demand_phase2_20261128",
    )
    p.add_argument(
        "--skip-multimodal-merge",
        action="store_true",
        help="Skip updating multimodal_supply_demand_summary.json with multimodal_3d_clean_rescore.",
    )
    p.add_argument("--git-commit", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root: Path = args.output_root
    res_dir: Path = args.results_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    git_c = _resolve_git_commit(args.git_commit)
    receipts: list[dict[str, Any]] = []

    # 1. P1.4 Multimodal Output-Track Bits
    tb_report = summarize_track_bits(
        out_root / "track_bits",
        open_audit_summary_path=res_dir / "open_plm_audit_summary.json",
        rescore_dir=out_root / "multimodal_3d_clean_rescore",
        git_commit=git_c,
    )
    receipts.append(_write_and_verify(res_dir / "multimodal_output_track_bits_summary.json", tb_report))

    # 2. P2.8 Fine-Grained Family Diversity Scaling (M=64..4096)
    m4096_report = summarize_family_diversity_m4096(
        out_root / "p2_m4096",
        bundle_manifest_path=out_root / "p2_m4096_bundle" / "bundle_manifest.json",
        git_commit=git_c,
    )
    receipts.append(_write_and_verify(res_dir / "family_diversity_m4096_summary.json", m4096_report))

    # 3. P2.10b Wide-Backbone T=0.1, M=2,000 Knob-3 Control
    k3_report = summarize_knob3_wide_backbone_m2000(
        out_root / "knob3_m2000",
        prior_layerwise_summary_path=res_dir / "layerwise_probing_summary.json",
        prior_stage2_summary_path=out_root / "stage2_inversion" / "stage2_wave3_analysis_summary.json",
        git_commit=git_c,
    )
    receipts.append(_write_and_verify(res_dir / "knob3_wide_backbone_m2000_summary.json", k3_report))

    # 4. P0.1 Clean-Decontaminated Multimodal Rescore merged into existing multimodal_supply_demand_summary.json
    if not args.skip_multimodal_merge:
        mm_summary_path = res_dir / "multimodal_supply_demand_summary.json"
        if not mm_summary_path.is_file():
            raise FileNotFoundError(f"Expected existing multimodal summary at {mm_summary_path}")
        existing_mm = json.loads(mm_summary_path.read_text(encoding="utf-8"))
        updated_mm = merge_clean_rescore_into_summary(existing_mm, out_root / "multimodal_3d_clean_rescore")
        updated_mm["git_commit"] = git_c
        updated_mm["bundle_sha256"] = _bundle_sha256_from_files(
            sorted((out_root / "multimodal_3d_clean_rescore").glob("*.json"))
        )
        receipts.append(_write_and_verify(mm_summary_path, updated_mm))

    print(json.dumps({"status": "ok", "written": receipts}, indent=2))


if __name__ == "__main__":
    main()
