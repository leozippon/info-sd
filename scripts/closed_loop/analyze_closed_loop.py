"""Analysis and publication figure/table exporter for closed-loop demand, supply, and alignment."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import write_json_with_sha256
from src.infosd.closed_loop.alignment import PRE_TAKEOFF_C_FLOOR
from src.infosd.closed_loop.data import sanitize_json
from src.infosd.closed_loop.demand_fit import fit_inter_cluster_power_law, fit_separated_cluster_power_law
from src.infosd.closed_loop.prequential import recompute_7pass_nodal_trapezoid_from_receipt
from src.infosd.closed_loop.supply import extract_budget_matched_c

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load_dir_jsons(directory: Path) -> list[dict[str, Any]]:
    if not directory.exists():
        return []
    docs: list[dict[str, Any]] = []
    for p in sorted(directory.rglob("*.json")):
        if p.name.endswith(".sha256"):
            continue
        try:
            docs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return docs


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fit_broken_stick_linear_plateau(
    xs: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    *,
    n_grid: int = 200,
) -> dict[str, float]:
    """Fit non-decreasing broken-stick linear-plateau model y(x) = a + b * min(x, x_star) (b >= 0)."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        raise ValueError(f"fit_broken_stick_linear_plateau requires >= 3 finite points, got {x.size}")
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    x_min, x_max = float(x[0]), float(x[-1])
    if x_max <= x_min:
        raise ValueError("fit_broken_stick_linear_plateau requires spread in xs")

    # Candidate knots: dense interior grid union all unique observed x values
    cands = np.unique(np.concatenate([np.linspace(x_min, x_max, max(16, int(n_grid))), x]))
    y_mean = float(np.mean(y))
    sst = float(np.sum((y - y_mean) ** 2))
    best_sse = float("inf")
    best_a = y_mean
    best_b = 0.0
    best_x_star = x_max

    for x_k in cands:
        z = np.minimum(x, float(x_k))
        z_mean = float(np.mean(z))
        dz = z - z_mean
        szz = float(np.sum(dz * dz))
        if szz > 1e-18:
            b = max(0.0, float(np.sum(dz * (y - y_mean))) / szz)
            a = y_mean - b * z_mean
        else:
            b = 0.0
            a = y_mean
        resid = y - (a + b * z)
        sse = float(np.sum(resid * resid))
        if sse < best_sse - 1e-15:
            best_sse = sse
            best_a = a
            best_b = b
            best_x_star = float(x_k)

    r2 = 1.0 - (best_sse / sst) if sst > 1e-18 else 1.0
    return {
        "x_star": float(best_x_star),
        "intercept": float(best_a),
        "slope": float(best_b),
        "plateau": float(best_a + best_b * best_x_star),
        "r2": float(r2),
        "sse": float(best_sse),
        "n_points": int(x.size),
    }


def _find_e_crossing(epochs: np.ndarray, values: np.ndarray, threshold: float) -> float | None:
    idx = np.flatnonzero((epochs > 0) & (values >= threshold))
    if idx.size == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(epochs[0])
    e0, e1 = float(epochs[i - 1]), float(epochs[i])
    v0, v1 = float(values[i - 1]), float(values[i])
    if v1 <= v0:
        return e1
    frac = (threshold - v0) / (v1 - v0)
    return e0 + frac * (e1 - e0)


def build_synthetic_positive_control_comparison(demand_dir: Path) -> dict[str, Any] | None:
    """Pair n=96 & n=512 synthetic ground-truth summaries one-to-one against empirical 7.1 receipts across (alpha, M, n)."""
    syn_dir = demand_dir / "synthetic_controls"
    gt_candidates = [
        ("n96", syn_dir / "synthetic_pools_ground_truth_summary.json"),
        ("n512", syn_dir / "synthetic_pools_n512_ground_truth_summary.json"),
    ]
    gt_sources: dict[str, str] = {}
    pools_by_tag_alpha: dict[tuple[str, float], dict[str, Any]] = {}
    for gt_tag, gt_path in gt_candidates:
        if not gt_path.is_file():
            continue
        gt_sources[gt_tag] = str(gt_path)
        gt_doc = json.loads(gt_path.read_text(encoding="utf-8"))
        for _pname, pinfo in (gt_doc.get("pools") or {}).items():
            if isinstance(pinfo, dict) and pinfo.get("alpha") is not None:
                pools_by_tag_alpha[(gt_tag, round(float(pinfo["alpha"]), 4))] = pinfo
    if not pools_by_tag_alpha:
        return None

    skip_names = {
        "synthetic_pools_ground_truth_summary.json",
        "synthetic_pools_n512_ground_truth_summary.json",
        "synthetic_positive_control_comparison.json",
    }
    per_run: list[dict[str, Any]] = []
    for p in sorted(syn_dir.rglob("*.json")):
        if p.name in skip_names or p.name.endswith(".sha256"):
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if rec.get("alpha") is None or rec.get("M_clusters") is None or rec.get("K_reuse") is None:
            continue
        al_key = round(float(rec["alpha"]), 4)
        m_val = int(rec["M_clusters"])
        n_val = int(rec.get("n_per_cluster") or 96)
        preferred_tag = "n512" if n_val >= 256 else "n96"
        pinfo = (
            pools_by_tag_alpha.get((preferred_tag, al_key))
            or pools_by_tag_alpha.get(("n512", al_key))
            or pools_by_tag_alpha.get(("n96", al_key))
        )
        if pinfo is None:
            continue
        gt_ent = pinfo.get("ground_truth_entropies") or {}
        gt_cell = ((pinfo.get("true_demand") or {}).get("grid") or {}).get(f"M{m_val}", {}).get(f"n{n_val}") or {}

        k_reuse_mbit = float(rec["K_reuse"]) / 1e6
        k_global_mbit = (float(rec["K_global"]) / 1e6) if rec.get("K_global") is not None else None
        k_cluster_mbit = (float(rec["K_cluster"]) / 1e6) if rec.get("K_cluster") is not None else None
        k_cluster_r001_mbit = (float(rec["K_cluster_res001"]) / 1e6) if rec.get("K_cluster_res001") is not None else None
        l_d_val = float(rec["L_D"]) if rec.get("L_D") is not None else None
        l_f_cal_val = float(rec["L_F_cal"]) if rec.get("L_F_cal") is not None else None
        l_f_star = float(gt_ent["L_F_star"]) if gt_ent.get("L_F_star") is not None else None
        l_h_mix = float(gt_ent["L_H_mixture_seen"]) if gt_ent.get("L_H_mixture_seen") is not None else None
        kc_true = float(gt_cell["K_cluster_true_Mbit"]) if gt_cell.get("K_cluster_true_Mbit") is not None else None
        kc_motif = float(gt_cell["K_cluster_motif_only_Mbit"]) if gt_cell.get("K_cluster_motif_only_Mbit") is not None else None
        kg_true = float(gt_cell["K_global_true_Mbit"]) if gt_cell.get("K_global_true_Mbit") is not None else None

        per_run.append(
            {
                "receipt_file": str(p.relative_to(syn_dir)),
                "alpha": float(rec["alpha"]),
                "M_clusters": m_val,
                "n_per_cluster": n_val,
                "objective": str(rec.get("objective", "mlm_15")),
                "estimator": str(rec.get("estimator", "disjoint_mask_7pass")),
                "n_layers": int(rec["n_layers"]) if rec.get("n_layers") is not None else None,
                "ground_truth": {
                    "L_F_star": l_f_star,
                    "L_H_mixture_seen": l_h_mix,
                    "L_F_mlm15_star": gt_cell.get("L_F_mlm15_star") or gt_ent.get("L_F_mlm15_star"),
                    "L_H_mlm15_star": gt_cell.get("L_H_mlm15_star") or gt_ent.get("L_H_mlm15_star"),
                    "L_F_ideal_D": gt_cell.get("L_F_ideal_D"),
                    "L_H_ideal_D": gt_cell.get("L_H_ideal_D"),
                    "K_global_true_Mbit": kg_true,
                    "K_cluster_true_Mbit": kc_true,
                    "K_cluster_motif_only_Mbit": kc_motif,
                    "K_reuse_true_Mbit": gt_cell.get("K_reuse_true_Mbit"),
                },
                "empirical": {
                    "L_D": l_d_val,
                    "L_D_cal": rec.get("L_D_cal"),
                    "L_F": rec.get("L_F"),
                    "L_F_cal": l_f_cal_val,
                    "delta_cal_final": rec.get("delta_cal_final"),
                    "K_reuse_Mbit": k_reuse_mbit,
                    "K_global_Mbit": k_global_mbit,
                    "K_cluster_Mbit": k_cluster_mbit,
                    "K_cluster_res001_Mbit": k_cluster_r001_mbit,
                },
                "comparison": {
                    "L_D_minus_L_H_mixture_seen": (l_d_val - l_h_mix) if (l_d_val is not None and l_h_mix is not None) else None,
                    "L_F_cal_minus_L_F_star": (l_f_cal_val - l_f_star) if (l_f_cal_val is not None and l_f_star is not None) else None,
                    "K_cluster_emp_over_true": (k_cluster_mbit / kc_true) if (k_cluster_mbit is not None and kc_true and kc_true > 0.0) else None,
                    "K_cluster_emp_over_motif_only": (k_cluster_mbit / kc_motif) if (k_cluster_mbit is not None and kc_motif and kc_motif > 0.0) else None,
                },
            }
        )

    # Aggregate alpha-level power-law comparisons per (alpha, n_per_cluster, objective, estimator), keeping max n_layers per M
    grouped: dict[tuple[float, int, str, str], dict[int, dict[str, Any]]] = {}
    for row in per_run:
        gkey = (round(float(row["alpha"]), 4), int(row["n_per_cluster"]), row["objective"], row["estimator"])
        m_val = int(row["M_clusters"])
        prev = grouped.setdefault(gkey, {}).get(m_val)
        if prev is None or (row["n_layers"] or 0) >= (prev["n_layers"] or 0):
            grouped[gkey][m_val] = row

    by_alpha_series: dict[str, Any] = {}
    for (al_key, n_val, obj, est), by_m in sorted(grouped.items()):
        preferred_tag = "n512" if n_val >= 256 else "n96"
        pinfo = (
            pools_by_tag_alpha.get((preferred_tag, al_key))
            or pools_by_tag_alpha.get(("n512", al_key))
            or pools_by_tag_alpha.get(("n96", al_key))
        )
        assert pinfo is not None
        gt_ent = pinfo.get("ground_truth_entropies") or {}
        gt_pl = ((pinfo.get("true_demand") or {}).get("power_law_fits") or {}).get(f"n{n_val}") or {}
        rows_s = [by_m[m] for m in sorted(by_m)]
        ms = [int(r["M_clusters"]) for r in rows_s]
        skey = f"alpha_{al_key:.2f}_n{n_val}_{obj}_{est}"
        series_entry: dict[str, Any] = {
            "alpha": al_key,
            "n_per_cluster": n_val,
            "objective": obj,
            "estimator": est,
            "m_values": ms,
            "n_layers_by_m": {str(r["M_clusters"]): r["n_layers"] for r in rows_s},
            "ground_truth_summary": {
                "L_F_star": gt_ent.get("L_F_star"),
                "L_H_mixture_seen": gt_ent.get("L_H_mixture_seen"),
                "alpha_true_fit": gt_pl.get("alpha_true_fit"),
                "alpha_true_fit_K_reuse": gt_pl.get("alpha_true_fit_K_reuse"),
                "alpha_motif_only_fit": gt_pl.get("alpha_motif_only_fit"),
                "alpha_motif_only_k_fit": gt_pl.get("alpha_motif_only_k_fit"),
            },
            "empirical_fits": {},
            "by_m": rows_s,
        }
        if len(ms) >= 3:
            series_entry["empirical_fits"]["joint_k_reuse_fit"] = fit_inter_cluster_power_law(
                ms, [float(r["empirical"]["K_reuse_Mbit"]) * 1e6 for r in rows_s], fit_max_m=max(ms), extrapolate_m=()
            )
        if len(ms) >= 2 and all(r["empirical"]["K_cluster_Mbit"] is not None for r in rows_s):
            series_entry["empirical_fits"]["cluster_power_law_fit"] = fit_separated_cluster_power_law(
                ms, [float(r["empirical"]["K_cluster_Mbit"]) * 1e6 for r in rows_s], extrapolate_m=()
            )
        if len(ms) >= 2 and all(r["empirical"]["K_cluster_res001_Mbit"] is not None for r in rows_s):
            series_entry["empirical_fits"]["cluster_power_law_fit_res001"] = fit_separated_cluster_power_law(
                ms, [float(r["empirical"]["K_cluster_res001_Mbit"]) * 1e6 for r in rows_s], extrapolate_m=()
            )
        by_alpha_series[skey] = series_entry

    comparison_doc: dict[str, Any] = {
        "experiment": "synthetic_positive_control_comparison",
        "ground_truth_sources": gt_sources,
        "n_paired_runs": len(per_run),
        "by_alpha_series": by_alpha_series,
        "per_run_comparisons": per_run,
    }
    out_path = syn_dir / "synthetic_positive_control_comparison.json"
    write_json_with_sha256(out_path, sanitize_json(comparison_doc))
    return comparison_doc


def summarize_and_plot(
    *,
    demand_dir: Path,
    supply_dir: Path,
    alignment_dir: Path,
    figures_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    """Load closed-loop receipts, emit CSV/JSON summary tables, and export publication figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    demand_docs = _load_dir_jsons(demand_dir)
    supply_docs = _load_dir_jsons(supply_dir)
    align_docs = [
        d for d in _load_dir_jsons(alignment_dir)
        if d.get("experiment") == "supply_demand_alignment_dynamics"
    ]

    summary: dict[str, Any] = {
        "n_demand_receipts": len(demand_docs),
        "n_supply_receipts": len(supply_docs),
        "n_alignment_receipts": len(align_docs),
        "figures_written": [],
    }

    # --- 1. Demand summary & figure ---
    inter_docs = [d for d in demand_docs if d.get("experiment") == "demand_inter_cluster_power_law"]
    sat_docs = [d for d in demand_docs if d.get("experiment") == "demand_intra_cluster_saturation"]
    syn_docs = [
        d for d in demand_docs
        if d.get("corpus_kind") == "synthetic"
        and d.get("experiment") not in ("synthetic_pools_ground_truth_summary", "synthetic_positive_control_comparison")
    ]
    syn_cmp = build_synthetic_positive_control_comparison(demand_dir)
    if syn_cmp is not None:
        summary["synthetic_positive_control_comparison"] = {
            "output_path": str(demand_dir / "synthetic_controls" / "synthetic_positive_control_comparison.json"),
            "n_paired_runs": syn_cmp["n_paired_runs"],
            "n_series": len(syn_cmp["by_alpha_series"]),
        }

    # Fit separated A*M^alpha on K_cluster (and joint K_0 + A*M^alpha on K_reuse) for grouped synthetic M-ladders
    syn_fits_by_alpha: dict[str, Any] = {}
    by_alpha_m: dict[str, list[dict[str, Any]]] = {}
    for d in syn_docs:
        if d.get("M_clusters") is not None and d.get("K_reuse") is not None and d.get("alpha") is not None:
            key = f"alpha_{float(d['alpha']):.2f}_{d.get('estimator', 'est')}_L{d.get('n_layers', '')}"
            by_alpha_m.setdefault(key, []).append(d)
    for key, rows in by_alpha_m.items():
        rows_s = sorted(rows, key=lambda x: int(x["M_clusters"]))
        ms = [int(r["M_clusters"]) for r in rows_s]
        if len(set(ms)) < 2:
            continue
        entry: dict[str, Any] = {"m_values": ms}
        if len(ms) >= 3:
            entry["joint_k_reuse_fit"] = fit_inter_cluster_power_law(
                ms, [float(r["K_reuse"]) for r in rows_s], fit_max_m=max(ms), extrapolate_m=()
            )
        if all(r.get("K_cluster") is not None for r in rows_s):
            entry["cluster_power_law_fit"] = fit_separated_cluster_power_law(
                ms, [float(r["K_cluster"]) for r in rows_s], extrapolate_m=()
            )
        if all(r.get("K_cluster_res001") is not None for r in rows_s):
            entry["cluster_power_law_fit_res001"] = fit_separated_cluster_power_law(
                ms, [float(r["K_cluster_res001"]) for r in rows_s], extrapolate_m=()
            )
        syn_fits_by_alpha[key] = entry
    if syn_fits_by_alpha:
        summary["synthetic_power_law_fits"] = syn_fits_by_alpha

    if inter_docs or sat_docs or syn_docs:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
        if inter_docs:
            doc = inter_docs[0]
            runs = sorted(doc.get("runs", []), key=lambda x: x["M_clusters"])
            ms = np.array([r["M_clusters"] for r in runs], dtype=np.float64)
            ks = np.array([r["K_reuse"] for r in runs], dtype=np.float64) / 1e6
            ses = np.array([float(r.get("K_reuse_se_3set") or 0.0) for r in runs], dtype=np.float64) / 1e6
            ms_int = [int(r["M_clusters"]) for r in runs]
            has_hi_win = sum(1 for m in ms_int if 64 <= m <= 512) >= 3
            f_min, f_max = (64, 512) if has_hi_win else (1, 64)
            extrap_ms = tuple(m for m in (1024, 2048, 4096) if m in ms_int) or ((1024, 2048, 4096) if has_hi_win else (128, 256, 512, 1024))

            nat_fits: dict[str, Any] = {}
            fit = doc.get("power_law_fit") or {}
            if sum(1 for m in ms_int if f_min <= m <= f_max) >= 3:
                fit = fit_inter_cluster_power_law(
                    ms_int,
                    [float(r["K_reuse"]) for r in runs],
                    fit_min_m=f_min,
                    fit_max_m=f_max,
                    extrapolate_m=extrap_ms,
                )
                nat_fits["joint_k_reuse_fit"] = fit
            if sum(1 for m in ms_int if f_min <= m <= f_max) >= 2 and all(r.get("K_cluster") is not None for r in runs):
                nat_fits["cluster_power_law_fit"] = fit_separated_cluster_power_law(
                    ms_int,
                    [float(r["K_cluster"]) for r in runs],
                    fit_min_m=f_min,
                    fit_max_m=f_max,
                    extrapolate_m=extrap_ms,
                )
            if sum(1 for m in ms_int if f_min <= m <= f_max) >= 2 and all(r.get("K_cluster_res001") is not None for r in runs):
                nat_fits["cluster_power_law_fit_res001"] = fit_separated_cluster_power_law(
                    ms_int,
                    [float(r["K_cluster_res001"]) for r in runs],
                    fit_min_m=f_min,
                    fit_max_m=f_max,
                    extrapolate_m=extrap_ms,
                )
            if nat_fits:
                summary["natural_inter_cluster_fits"] = nat_fits

            axes[0].errorbar(ms, ks, yerr=ses if np.any(ses > 0) else None, fmt="o", color="#1f77b4", label="Measured 7-pass")
            if "K_global" in fit and "A_n0" in fit and "alpha" in fit:
                m_grid = np.geomspace(max(1.0, ms.min()), max(ms.max(), 4096.0), 100)
                k_grid = (fit["K_global"] + fit["A_n0"] * (m_grid ** fit["alpha"])) / 1e6
                axes[0].plot(
                    m_grid,
                    k_grid,
                    "--",
                    color="#d62728",
                    label=f"Fit M in [{f_min},{f_max}] (alpha={fit['alpha']:.2f})",
                )
            axes[0].set_xscale("log")
            axes[0].set_yscale("log")
            axes[0].set_xlabel(r"Clusters $M$")
            axes[0].set_ylabel(r"$K_{\mathrm{reuse}}$ (Mbit)")
            axes[0].set_title("Inter-Cluster Power Law & Extrapolation")
            axes[0].legend()
        else:
            axes[0].set_title("Inter-Cluster Power Law (pending)")

        if sat_docs:
            sfit = sat_docs[0].get("saturation_fit") or {}
            by_n = sfit.get("by_n", [])
            if by_n:
                ns = np.array([r["n"] for r in by_n], dtype=np.float64)
                se = np.array([r["s_n_empirical"] for r in by_n], dtype=np.float64)
                sf = np.array([r["s_n_clarke_barron_fit"] for r in by_n], dtype=np.float64)
                axes[1].plot(ns, se, "o", color="#2ca02c", label="Measured s(n) [K_reuse-K_g]")
                axes[1].plot(ns, sf, "-", color="#111111", label="Clarke-Barron fit")
                dfit = sfit.get("direct_k_cluster_fit") or {}
                d_by_n = dfit.get("by_n") or []
                if d_by_n:
                    d_ns = np.array([r["n"] for r in d_by_n], dtype=np.float64)
                    d_se = np.array([r["s_n_empirical"] for r in d_by_n], dtype=np.float64)
                    d_sf = np.array([r["s_n_clarke_barron_fit"] for r in d_by_n], dtype=np.float64)
                    axes[1].plot(d_ns, d_se, "s", color="#1f77b4", label="Direct F-sep s(n)")
                    axes[1].plot(d_ns, d_sf, "--", color="#1f77b4", label="Direct Clarke-Barron")
                axes[1].axhline(0.0, color="#888888", ls=":", lw=0.8)
            axes[1].set_xscale("log")
            axes[1].set_xlabel(r"Sequences per Cluster $n$")
            axes[1].set_ylabel(r"Saturation $s(n)$")
            axes[1].set_title(r"Intra-Cluster Saturation ($s(1)=0$)")
            axes[1].legend()
        else:
            axes[1].set_title("Intra-Cluster Saturation (pending)")

        if syn_docs:
            xs = np.arange(len(syn_docs))
            vals = [float(d.get("K_reuse_bits_per_res", 0.0)) for d in syn_docs]
            axes[2].bar(xs, vals, color="#9467bd")
            axes[2].set_ylabel(r"$K_{\mathrm{reuse}} / D$ (bits/res)")
            axes[2].set_title("Synthetic & Null Controls")
        else:
            axes[2].set_title("Synthetic Controls (pending)")

        fig.tight_layout()
        p_dem = figures_dir / "demand-scaling.png"
        fig.savefig(p_dem, bbox_inches="tight")
        plt.close(fig)
        summary["figures_written"].append(str(p_dem))

    # --- 2. Supply invariance & Eq. (7) conditional demand reduction ---
    cap_docs = [d for d in supply_docs if d.get("experiment") == "supply_capacity_calibration"]
    cond_docs = [d for d in demand_docs if d.get("experiment") == "demand_conditional_reduction"]

    cinf_by_obj_vals: dict[str, list[float]] = {}
    c150_by_obj_vals: dict[str, list[float]] = {}
    cep150_by_obj_vals: dict[str, list[float]] = {}
    supply_rows: list[dict[str, Any]] = []
    for d in cap_docs:
        mc = extract_budget_matched_c(d)
        obj = str(d["objective"])
        is_mainline = (
            str(d.get("optimizer", "muon")) == "muon"
            and str(d.get("precision", "bf16")) == "bf16"
            and abs(float(d.get("weight_decay", 0.0))) < 1e-12
        )
        if is_mainline:
            cinf_by_obj_vals.setdefault(obj, []).append(float(d["c_inf"]))
            if mc["c_eff_150ep"] is not None:
                c150_by_obj_vals.setdefault(obj, []).append(float(mc["c_eff_150ep"]))
            if mc["c_at_epoch_150"] is not None:
                cep150_by_obj_vals.setdefault(obj, []).append(float(mc["c_at_epoch_150"]))
        supply_rows.append(
            {
                "objective": obj,
                "n_layers": d["n_layers"],
                "P": d["P"],
                "c_inf": d["c_inf"],
                "c_inf_se_3set": d.get("c_inf_se_3set", 0.0),
                "c_eff_150ep": mc["c_eff_150ep"],
                "c_at_epoch_150": mc["c_at_epoch_150"],
                "E_mem": d.get("E_mem"),
                "optimizer": d.get("optimizer", "muon"),
                "precision": d.get("precision", "bf16"),
                "weight_decay": d.get("weight_decay", 0.0),
                "converged_plateau": d.get("converged_plateau"),
            }
        )
    _write_csv(tables_dir / "supply_calibration_summary.csv", supply_rows)
    cinf_lookup = {k: float(sum(v) / len(v)) for k, v in cinf_by_obj_vals.items() if v}
    c150_lookup = {k: float(sum(v) / len(v)) for k, v in c150_by_obj_vals.items() if v}
    cep150_lookup = {k: float(sum(v) / len(v)) for k, v in cep150_by_obj_vals.items() if v}

    if cap_docs or cond_docs:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        obj_colors = {"ar": "#d62728", "mlm_15": "#1f77b4", "oa_uniform": "#2ca02c"}
        obj_labels = {"ar": "AR", "mlm_15": "MLM-15%", "oa_uniform": "MDM"}
        for obj in ("ar", "mlm_15", "oa_uniform"):
            sub = sorted([d for d in cap_docs if d["objective"] == obj], key=lambda x: x["P"])
            if sub:
                ps = [d["P"] / 1e6 for d in sub]
                cs = [d["c_inf"] for d in sub]
                axes[0].plot(ps, cs, "o-", color=obj_colors[obj], label=obj_labels[obj])
        axes[0].set_xscale("log")
        axes[0].set_xlabel("Parameters $P$ (M)")
        axes[0].set_ylabel(r"$c_\infty$ (bits/param)")
        axes[0].set_title(r"Scale Invariance of $c_\infty(P)$")
        axes[0].legend()

        if cond_docs:
            cdoc = cond_docs[0]
            csum = cdoc.get("conditional_demand_summary", {})
            mode_order = [
                ("seq_only", "Uncond S", "#1f77b4"),
                ("discrete_3di", "S | 3Di", "#2ca02c"),
                ("deranged_3di", "S | Deranged 3Di", "#98df8a"),
                ("se3_jitter", "S | SE(3)", "#17becf"),
                ("deranged_se3", "S | Deranged SE(3)", "#aec7e8"),
            ]
            labels: list[str] = []
            vals: list[float] = []
            colors: list[str] = []
            for m_key, m_lbl, m_col in mode_order:
                if m_key in cdoc and isinstance(cdoc[m_key], dict):
                    labels.append(m_lbl)
                    vals.append(float(cdoc[m_key].get("K_reuse", 0.0)) / 1e6)
                    colors.append(m_col)
            if not labels:
                labels = ["Uncond S", "Cond S | X", "Deranged X"]
                vals = [
                    csum.get("K_reuse_uncond_bits", 0.0) / 1e6,
                    csum.get("K_reuse_cond_bits", 0.0) / 1e6,
                    csum.get("K_reuse_deranged_bits", 0.0) / 1e6,
                ]
                colors = ["#1f77b4", "#2ca02c", "#7f7f7f"]
            axes[1].bar(labels, vals, color=colors)
            axes[1].set_ylabel(r"$K_{\mathrm{reuse}}$ (Mbit)")
            axes[1].set_title(rf"Conditional Demand Reduction $\Delta K_{{\mathrm{{cond}}}} = {csum.get('delta_K_cond', 0.0)/1e6:.2f}$ Mbit")
            axes[1].tick_params(axis="x", rotation=18)
        else:
            axes[1].set_title(r"Conditional Demand Reduction $\Delta K_{\mathrm{cond}}$ (pending)")

        fig.tight_layout()
        p_sup = figures_dir / "supply-invariance.png"
        fig.savefig(p_sup, bbox_inches="tight")
        plt.close(fig)
        summary["figures_written"].append(str(p_sup))

    # --- 3. Alignment & Training Dynamics ---
    align_rows: list[dict[str, Any]] = []
    for d in align_docs:
        ckpts = sorted(d.get("checkpoints", []), key=lambda c: c["epoch"])
        if not ckpts:
            continue
        eps = np.array([c["epoch"] for c in ckpts], dtype=np.float64)
        dh_reuse = np.array([c["delta_h_reuse"] for c in ckpts], dtype=np.float64)
        dh_glob_cal = np.array([float(c["delta_h_global_cal"]) for c in ckpts], dtype=np.float64)
        dh_inst = np.array([c["delta_h_instance"] for c in ckpts], dtype=np.float64)
        pos_ep = eps > 0.0
        e_gen_fit_r2: float | None = None
        if int(np.sum(pos_ep)) >= 3 and np.unique(eps[pos_ep]).size >= 3:
            try:
                eg_fit = fit_broken_stick_linear_plateau(np.log(eps[pos_ep]), dh_glob_cal[pos_ep])
                e_gen: float | None = float(math.exp(eg_fit["x_star"])) if eg_fit["slope"] > 0.0 else None
                e_gen_fit_r2 = float(eg_fit["r2"])
            except ValueError:
                e_gen = _find_e_crossing(eps, dh_glob_cal, 0.5 * float(np.max(dh_glob_cal)))
        else:
            e_gen = _find_e_crossing(eps, dh_glob_cal, 0.5 * float(np.max(dh_glob_cal)))
        e_mem = _find_e_crossing(eps, dh_inst, 0.05)
        w_win = (e_mem / e_gen) if (e_mem is not None and e_gen is not None and e_gen > 0) else None
        final = ckpts[-1]
        obj = str(d["objective"])
        p_tot = float(d["P"])
        k_reuse = float(d["K_reuse"]) if d.get("K_reuse") is not None else None
        k_dem = max(0.0, k_reuse) if k_reuse is not None else None

        c_inf_v = float(d["c_inf"]) if d.get("c_inf") is not None else cinf_lookup.get(obj)
        p_star_inf = (
            float(d.get("P_star_c_inf", d["P_star"]))
            if (d.get("P_star_c_inf") is not None or d.get("P_star") is not None)
            else ((k_dem / c_inf_v) if (k_dem is not None and c_inf_v is not None and c_inf_v > 0.0) else None)
        )
        eta_inf = (
            float(d.get("eta_c_inf", d["eta"]))
            if (d.get("eta_c_inf") is not None or d.get("eta") is not None)
            else ((p_tot / p_star_inf) if (p_star_inf is not None and p_star_inf > 0.0) else None)
        )

        c_150_v = float(d["c_eff_150ep"]) if d.get("c_eff_150ep") is not None else c150_lookup.get(obj)
        c_ep150_v = float(d["c_at_epoch_150"]) if d.get("c_at_epoch_150") is not None else cep150_lookup.get(obj)
        if c_150_v is None:
            c_150_stat = str(d.get("c_150_status") or "unavailable")
            p_star_150 = float(d["P_star_c_150"]) if d.get("P_star_c_150") is not None else None
            eta_150 = float(d["eta_c_150"]) if d.get("eta_c_150") is not None else None
        elif c_150_v <= PRE_TAKEOFF_C_FLOOR:
            c_150_stat = "pre_takeoff"
            p_star_150 = None
            eta_150 = (c_150_v * p_tot / k_dem) if (k_dem is not None and k_dem > 0.0) else None
        else:
            c_150_stat = "measured"
            p_star_150 = (
                float(d["P_star_c_150"])
                if d.get("P_star_c_150") is not None
                else ((k_dem / c_150_v) if k_dem is not None else None)
            )
            eta_150 = (
                float(d["eta_c_150"])
                if d.get("eta_c_150") is not None
                else ((c_150_v * p_tot / k_dem) if (k_dem is not None and k_dem > 0.0) else None)
            )

        align_rows.append(
            {
                "group_name": d["group_name"],
                "objective": obj,
                "struct_mode": d.get("struct_mode", "none"),
                "n_layers": d["n_layers"],
                "P": d["P"],
                "c_inf": c_inf_v,
                "P_star": p_star_inf,
                "P_star_c_inf": p_star_inf,
                "eta": eta_inf,
                "eta_c_inf": eta_inf,
                "c_eff_150ep": c_150_v,
                "c_at_epoch_150": c_ep150_v,
                "c_150_status": c_150_stat,
                "P_star_c_150": p_star_150,
                "eta_c_150": eta_150,
                "peak_delta_h_reuse": float(np.max(dh_reuse)),
                "final_delta_h_global_cal": float(final["delta_h_global_cal"]),
                "final_delta_h_cluster": float(final["delta_h_cluster"]),
                "final_delta_h_instance": float(final["delta_h_instance"]),
                "final_delta_cal": float(final["delta_cal"]),
                "E_gen": e_gen,
                "E_gen_fit_r2": e_gen_fit_r2,
                "E_mem": e_mem,
                "W": w_win,
                "converged_plateau": d.get("converged_plateau"),
            }
        )
    _write_csv(tables_dir / "alignment_dynamics_summary.csv", align_rows)
    summary["alignment_rows"] = align_rows

    # Uniform broken-stick linear-plateau regression y(ln eta) = a + b * min(ln eta, ln eta*) per group
    eta_star_fits: dict[str, dict[str, Any]] = {}
    for g_name in sorted({str(r["group_name"]) for r in align_rows}):
        sub_g = [r for r in align_rows if str(r["group_name"]) == g_name]
        g_fit_entry: dict[str, Any] = {}
        for eta_key, out_prefix in (("eta_c_inf", "c_inf"), ("eta_c_150", "c_150")):
            pts = [
                (float(r[eta_key]), float(r["peak_delta_h_reuse"]))
                for r in sub_g
                if r.get(eta_key) is not None and math.isfinite(float(r[eta_key])) and float(r[eta_key]) > 0.0
            ]
            if len(pts) >= 3 and len({p[0] for p in pts}) >= 3:
                try:
                    bs = fit_broken_stick_linear_plateau(
                        [math.log(p[0]) for p in pts],
                        [p[1] for p in pts],
                    )
                    g_fit_entry[out_prefix] = {
                        "eta_star": float(math.exp(bs["x_star"])),
                        "ln_eta_star": float(bs["x_star"]),
                        "intercept": float(bs["intercept"]),
                        "slope": float(bs["slope"]),
                        "plateau": float(bs["plateau"]),
                        "r2": float(bs["r2"]),
                        "n_points": int(bs["n_points"]),
                    }
                except ValueError:
                    pass
        if g_fit_entry:
            eta_star_fits[g_name] = g_fit_entry
    if eta_star_fits:
        summary["eta_star_fits"] = eta_star_fits

    if align_docs:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
        grp_colors = {
            "m64_ar": "#d62728",
            "m64_mlm15": "#1f77b4",
            "m64_mdm": "#2ca02c",
            "m1024_ar": "#ff7f0e",
            "m1024_mlm15": "#9467bd",
            "m64_se3_mlm15": "#17becf",
        }
        for g_name, col in grp_colors.items():
            sub = sorted([r for r in align_rows if r["group_name"] == g_name], key=lambda x: x["P"])
            if not sub:
                continue
            ps = [r["P"] / 1e6 for r in sub]
            ys = [r["peak_delta_h_reuse"] for r in sub]
            axes[0].plot(ps, ys, "o-", color=col, label=g_name)
            etas_inf = [r["eta_c_inf"] for r in sub if r["eta_c_inf"] is not None and r["eta_c_inf"] > 0.0]
            y_eta_inf = [r["peak_delta_h_reuse"] for r in sub if r["eta_c_inf"] is not None and r["eta_c_inf"] > 0.0]
            if etas_inf:
                axes[1].plot(etas_inf, y_eta_inf, "o-", color=col, label=g_name)
            etas_150 = [r["eta_c_150"] for r in sub if r["eta_c_150"] is not None and r["eta_c_150"] > 0.0]
            y_eta_150 = [r["peak_delta_h_reuse"] for r in sub if r["eta_c_150"] is not None and r["eta_c_150"] > 0.0]
            if etas_150:
                axes[2].plot(etas_150, y_eta_150, "o-", color=col, label=g_name)
        axes[0].set_xscale("log")
        axes[0].set_xlabel(r"Parameters $P$ (M)")
        axes[0].set_ylabel(r"Peak $\Delta h_{\mathrm{reuse}}$ (bits/res)")
        axes[0].set_title(r"Undercapacity Log Gain $\Delta h_{\mathrm{reuse}} \propto \ln P$")
        axes[0].legend(fontsize=7.5)

        axes[1].axvline(1.0, color="#111111", ls="--", lw=1.2, label=r"$\eta = 1$")
        axes[1].set_xscale("log")
        axes[1].set_xlabel(r"Asymptotic Ratio $\eta(c_\infty) = c_\infty P / K_{\mathrm{reuse}}$")
        axes[1].set_ylabel(r"Peak $\Delta h_{\mathrm{reuse}}$ (bits/res)")
        axes[1].set_title(r"Collapse vs Asymptotic $\eta(c_\infty)$")
        axes[1].legend(fontsize=7.5)

        axes[2].axvline(1.0, color="#111111", ls="--", lw=1.2, label=r"$\eta_{150} = 1$")
        axes[2].set_xscale("log")
        axes[2].set_xlabel(r"150-Epoch Ratio $\eta(c_{150}) = c_{150} P / K_{\mathrm{reuse}}$")
        axes[2].set_ylabel(r"Peak $\Delta h_{\mathrm{reuse}}$ (bits/res)")
        axes[2].set_title(r"Collapse vs 150-Epoch Matched $\eta(c_{150})$")
        axes[2].legend(fontsize=7.5)
        fig.tight_layout()
        p_col = figures_dir / "supply-demand-collapse.png"
        fig.savefig(p_col, bbox_inches="tight")
        plt.close(fig)
        summary["figures_written"].append(str(p_col))

        ref_group = "m64_mlm15" if any(d["group_name"] == "m64_mlm15" for d in align_docs) else align_docs[0]["group_name"]
        ref_docs = sorted([d for d in align_docs if d["group_name"] == ref_group], key=lambda x: x["P"])

        mid_doc = ref_docs[len(ref_docs) // 2]
        ckpts = sorted(mid_doc["checkpoints"], key=lambda c: c["epoch"])
        eps = np.array([max(0.05, c["epoch"]) for c in ckpts])
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(eps, [c["delta_h_global_cal"] for c in ckpts], "o-", label=r"$\Delta h_{\mathrm{global}}^{\mathrm{cal}}$")
        ax.plot(eps, [c["delta_h_cluster"] for c in ckpts], "s-", label=r"$\Delta h_{\mathrm{cluster}}$")
        ax.plot(eps, [c["delta_h_instance"] for c in ckpts], "^-", label=r"$\Delta h_{\mathrm{instance}}$")
        ax.plot(eps, [c["delta_cal"] for c in ckpts], "--", color="#d62728", label=r"$\Delta_{\mathrm{cal}}$")
        ax.set_xscale("log")
        ax.set_xlabel("Epoch $E$")
        ax.set_ylabel("Entropy Reduction / Error (bits/res)")
        ax.set_title(f"Empirical Window & Entropy Dynamics ({ref_group}, L={mid_doc['n_layers']})")
        ax.legend()
        fig.tight_layout()
        p_win = figures_dir / "window-entropy-dynamics-empirical.png"
        fig.savefig(p_win, bbox_inches="tight")
        plt.close(fig)
        summary["figures_written"].append(str(p_win))

        under_docs = [d for d in ref_docs if d.get("eta") is None or d["eta"] < 1.0][:4] or ref_docs[:3]
        over_docs = [d for d in ref_docs if d.get("eta") is not None and d["eta"] >= 1.0][:4] or ref_docs[-3:]

        for fname, sub_list, title_str in (
            ("undercapacity-scaling-empirical.png", under_docs, f"Empirical Undercapacity Scaling ({ref_group})"),
            ("overcapacity-scaling-empirical.png", over_docs, f"Empirical Overcapacity Scaling ({ref_group})"),
        ):
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            for d in sub_list:
                cks = sorted(d["checkpoints"], key=lambda c: c["epoch"])
                ep_x = [max(0.05, c["epoch"]) for c in cks]
                eta_lbl = f", eta={d['eta']:.2f}" if d.get("eta") is not None else ""
                ax.plot(ep_x, [c["delta_h_reuse"] for c in cks], "o-", label=f"L={d['n_layers']} ({d['P']/1e6:.2f}M{eta_lbl})")
            ax.set_xscale("log")
            ax.set_xlabel("Epoch $E$")
            ax.set_ylabel(r"$\Delta h_{\mathrm{reuse}}$ (bits/res)")
            ax.set_title(title_str)
            ax.legend()
            fig.tight_layout()
            p_fig = figures_dir / fname
            fig.savefig(p_fig, bbox_inches="tight")
            plt.close(fig)
            summary["figures_written"].append(str(p_fig))

        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
        for d in ref_docs:
            cks = sorted(d["checkpoints"], key=lambda c: c["epoch"])
            inst_x = [c["delta_h_instance"] for c in cks]
            glob_y = [c["delta_h_global_cal"] for c in cks]
            axes[0].plot(inst_x, glob_y, "o-", alpha=0.85, label=f"L={d['n_layers']}")

            for c in cks:
                pr = c.get("probes")
                if not pr:
                    continue
                d_cal_x = c["delta_cal"]
                bur = (pr.get("geometric_linear_probes") or {}).get("burial_r2")
                ct = (pr.get("geometric_linear_probes") or {}).get("contact_p_at_l5")
                if bur is not None and math.isfinite(bur):
                    axes[1].scatter([d_cal_x], [bur], color="#1f77b4", s=24)
                if ct is not None and math.isfinite(ct):
                    axes[1].scatter([d_cal_x], [ct], color="#2ca02c", marker="^", s=24)
        axes[0].set_xlabel(r"Memorized Residual $\Delta h_{\mathrm{instance}}$ (bits/res)")
        axes[0].set_ylabel(r"Calibrated Global Gain $\Delta h_{\mathrm{global}}^{\mathrm{cal}}$")
        axes[0].set_title(r"Overtraining Degradation Collapse vs $\Delta h_{\mathrm{instance}}$")
        axes[0].legend(fontsize=7.5)

        axes[1].scatter([], [], color="#1f77b4", label=r"Burial $R^2$")
        axes[1].scatter([], [], color="#2ca02c", marker="^", label=r"Contact P@L/5")
        axes[1].set_xlabel(r"Calibration Error $\Delta_{\mathrm{cal}}$ (bits/res)")
        axes[1].set_ylabel("Probe Score")
        axes[1].set_title(r"Representation Retention vs $\Delta_{\mathrm{cal}}$")
        axes[1].legend()

        fig.tight_layout()
        p_deg = figures_dir / "overtraining-degradation-collapse.png"
        fig.savefig(p_deg, bbox_inches="tight")
        plt.close(fig)
        summary["figures_written"].append(str(p_deg))

    write_json_with_sha256(tables_dir / "closed_loop_summary.json", sanitize_json(summary))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demand-dir", type=Path, default=Path("results/demand_measurement"))
    parser.add_argument("--supply-dir", type=Path, default=Path("results/supply_measurement"))
    parser.add_argument("--alignment-dir", type=Path, default=Path("results/supply_demand_alignment"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/closed_loop_tables"))
    args = parser.parse_args(argv)

    res = summarize_and_plot(
        demand_dir=args.demand_dir,
        supply_dir=args.supply_dir,
        alignment_dir=args.alignment_dir,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
    )
    print(json.dumps({"n_figures": len(res["figures_written"]), "figures": res["figures_written"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
