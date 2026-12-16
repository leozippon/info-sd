"""Multi-scale envelope & 3-definition parallel block_step_ladder analyzer and plotter."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import write_json_with_sha256
from src.infosd.closed_loop.backbone import H_0, canonicalize_objective
from src.infosd.closed_loop.cpreq_analysis import (
    compute_block_ladder_integral,
    compute_lower_envelope_nodes,
    extract_alignment_scale_point,
    extract_demand_k_preq,
    extract_prefix_node_metrics,
    fit_broken_stick_knee,
)
from src.infosd.closed_loop.data import sanitize_json

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
        "figure.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

CANONICAL_5_DATASETS: tuple[str, ...] = (
    "nat_m64_16m",
    "nat_m1024_h1024",
    "nat_uniform_d16p0m",
    "nat_pruned_ncap32",
    "nat_uniform_d2p0m",
)

DATASET_DISPLAY_LABELS: dict[str, str] = {
    "nat_m64_16m": "M=64 (16M)",
    "nat_m1024_h1024": "M=1024 (16M)",
    "nat_uniform_d16p0m": "Uniform (16M)",
    "nat_pruned_ncap32": "Pruned n<=32",
    "nat_uniform_d2p0m": "Uniform (2M)",
}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _load_jsons(directory: Path | None) -> list[tuple[Path, dict[str, Any]]]:
    if directory is None or not directory.exists():
        return []
    out: list[tuple[Path, dict[str, Any]]] = []
    for p in sorted(directory.rglob("*.json")):
        if p.name.endswith(".sha256"):
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                out.append((p, doc))
        except Exception:
            continue
    return out


def _canonical_dataset_tag(raw: str) -> str:
    """Normalize dataset / grid group_name / demand stem into canonical dataset tag."""
    s = str(raw).strip()
    # Strip leading alignment_ prefix from legacy alignment_dynamics receipts
    s = re.sub(r"^alignment_", "", s)
    # Strip trailing probe/layer/objective/estimator suffixes
    s = re.sub(r"(_7pass|_seq|_mlm_?15|_ar|_oa_uniform|_L\d+)+$", "", s, flags=re.IGNORECASE)
    low = s.lower()
    if low in ("m64", "natural_m64_16m", "nat_m64_16m"):
        return "nat_m64_16m"
    if low in ("natural_m1024_h1024", "nat_m1024_h1024"):
        return "nat_m1024_h1024"
    if low in ("natural_uniform_d16p0m", "nat_uniform_d16p0m"):
        return "nat_uniform_d16p0m"
    if low in ("natural_pruned_ncap32", "nat_pruned_ncap32"):
        return "nat_pruned_ncap32"
    if low in ("natural_uniform_d2p0m", "nat_uniform_d2p0m"):
        return "nat_uniform_d2p0m"
    return s


def _extract_7pass_trajectory(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Extract nodal (u_nodes, L_H_cal_nodes) trajectory plus K_preq metrics from a 7-pass demand receipt."""
    info = extract_demand_k_preq(doc)
    chunks = doc.get("chunks") or []
    u_nodes = [0.0]
    lh_nodes = [float(doc.get("H_0", H_0))]
    if chunks:
        cum = 0.0
        for idx, c in enumerate(chunks):
            lh_c = c.get("L_H_cal_bits_per_res")
            if idx == 0 and lh_c is not None:
                lh_nodes[0] = float(lh_c)
            elif lh_c is not None:
                u_nodes.append(cum)
                lh_nodes.append(float(lh_c))
            cum += float(c.get("chunk_tokens", 0.0))
        u_nodes.append(cum)
        lh_nodes.append(float(doc.get("L_D_cal", doc.get("L_D", lh_nodes[-1]))))
    info["u_nodes"] = u_nodes
    info["L_H_cal_nodes"] = lh_nodes
    info["objective"] = canonicalize_objective(str(doc.get("objective", "mlm_15")))
    return info


def _series_key_from_node(nd: Mapping[str, Any]) -> tuple[str, int, float]:
    obj = canonicalize_objective(str(nd.get("objective", "mlm_15")))
    n_layers = int(nd["n_layers"])
    wd = round(float(nd.get("weight_decay", 0.0)), 6)
    return (obj, n_layers, wd)


def _format_series_tag(obj: str, n_layers: int, wd: float) -> str:
    obj_short = "mlm15" if obj == "mlm_15" else obj
    base = f"{obj_short}_L{n_layers}"
    if abs(wd) > 1e-12:
        wd_s = f"{wd:g}".replace(".", "p")
        base = f"{base}_wd{wd_s}"
    return base


def _cpreq_spread_stats(vals: Mapping[str, float | None]) -> dict[str, Any]:
    valid = {k: float(v) for k, v in vals.items() if v is not None and math.isfinite(float(v)) and float(v) > 0.0}
    if not valid:
        return {"n_datasets": 0, "mean": None, "std": None, "cv": None, "min": None, "max": None, "max_over_min": None}
    arr = np.asarray(list(valid.values()), dtype=np.float64)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    return {
        "n_datasets": int(arr.size),
        "mean": mean_v,
        "std": std_v,
        "cv": float(std_v / max(1e-12, mean_v)),
        "min": min_v,
        "max": max_v,
        "max_over_min": float(max_v / max(1e-12, min_v)),
        "by_dataset": valid,
    }


def _compute_gap_attribution(ref_ratio: float | None, alt_ratio: float | None) -> dict[str, float | None]:
    """Quantify fraction of ref_ratio (>1) gap explained by moving from ref_ratio to alt_ratio."""
    if ref_ratio is None or alt_ratio is None or ref_ratio <= 1.0 + 1e-9 or alt_ratio <= 0.0:
        return {"log_gap_explained_frac": None, "excess_ratio_explained_frac": None}
    log_ref = math.log(float(ref_ratio))
    log_alt = math.log(max(1.0, float(alt_ratio)))
    log_frac = (log_ref - log_alt) / max(1e-12, log_ref)
    lin_frac = ((float(ref_ratio) - 1.0) - (max(1.0, float(alt_ratio)) - 1.0)) / max(1e-12, float(ref_ratio) - 1.0)
    return {
        "log_gap_explained_frac": float(log_frac),
        "excess_ratio_explained_frac": float(lin_frac),
    }


def _knee_matched_layer_for_dataset(dataset_id: str, available_mlm_layers: list[int]) -> int | None:
    """Resolve knee-matched layer (L=8 default, falling back to closest available if absent)."""
    if 8 in available_mlm_layers:
        return 8
    if not available_mlm_layers:
        return None
    return min(available_mlm_layers, key=lambda l: (abs(l - 8), l))


def analyze_parallel_block_ladder(
    *,
    ladder_dir: Path,
    demand_dir: Path,
    grids_dir: Path,
    extra_grids_dir: Path | None = None,
    cpreq_summary_json: Path | None = None,
    output_dir: Path,
    min_under_points: int = 3,
    min_over_points: int = 2,
) -> dict[str, Any]:
    """Analyze parallel 10-prefix block_step_ladder receipts against 7-pass demand and 150-epoch grids."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load block_ladder node receipts: dataset_id -> (objective, n_layers, weight_decay) -> list[node]
    ladder_by_ds: dict[str, dict[tuple[str, int, float], list[dict[str, Any]]]] = {}
    for p, doc in _load_jsons(ladder_dir):
        if doc.get("experiment") != "supply_demand_alignment_dynamics":
            continue
        if not doc.get("checkpoints"):
            continue
        nd = extract_prefix_node_metrics(doc)
        # Prefer parent directory name under ladder_dir when structured as ladder_dir/<dataset>/<series>_k*.json
        if p.parent != ladder_dir:
            ds_id = _canonical_dataset_tag(p.parent.name)
        else:
            ds_id = _canonical_dataset_tag(nd["group_name"] or p.stem)
        # Fallback prefix_index parse from filename _k<int> if receipt lacked prefix_ladder block
        if nd["prefix_index"] is None:
            m_k = re.search(r"_k(\d+)$", p.stem)
            if m_k:
                nd["prefix_index"] = int(m_k.group(1))
        nd["receipt_file"] = str(p.relative_to(ladder_dir))
        skey = _series_key_from_node(nd)
        ladder_by_ds.setdefault(ds_id, {}).setdefault(skey, []).append(nd)

    # Deduplicate same (ds_id, skey, prefix_index or u_tokens), keeping highest checkpoint count
    for ds_id, series_map in ladder_by_ds.items():
        for skey, nds in list(series_map.items()):
            by_slot: dict[tuple[int | None, int], dict[str, Any]] = {}
            for nd in nds:
                slot = (nd["prefix_index"], int(nd["u_tokens"]))
                prev = by_slot.get(slot)
                if prev is None or int(nd["n_checkpoints"]) >= int(prev["n_checkpoints"]):
                    by_slot[slot] = nd
            series_map[skey] = sorted(
                by_slot.values(),
                key=lambda x: (int(x["u_tokens"]), int(x["prefix_index"] or 0)),
            )

    # 2. Load 7-pass demand receipts grouped by (dataset_id, objective)
    demand_by_ds_obj: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for p, doc in _load_jsons(demand_dir):
        if "K_reuse" not in doc or doc.get("estimator") != "disjoint_mask_7pass":
            continue
        if str(doc.get("target_mode", "seq")).strip().lower() != "seq":
            continue
        if str(doc.get("struct_mode", "none")).strip().lower() != "none":
            continue
        raw_ds = str(doc.get("dataset_id") or p.stem)
        ds_id = _canonical_dataset_tag(raw_ds)
        d_info = _extract_7pass_trajectory(doc)
        d_info["receipt_file"] = str(p.name)
        demand_by_ds_obj.setdefault((ds_id, d_info["objective"]), []).append(d_info)

    # 3. Load 150-epoch grid receipts from grids_dir (+ optional extra_grids_dir fallback with strict primary precedence)
    grid_by_ds_obj: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}

    def _ingest_grids(gdir: Path | None, *, fallback_only: bool) -> None:
        existing_keys = set(grid_by_ds_obj.keys()) if fallback_only else set()
        for _p, doc in _load_jsons(gdir):
            if doc.get("experiment") != "supply_demand_alignment_dynamics":
                continue
            if not doc.get("checkpoints"):
                continue
            if abs(float(doc.get("weight_decay", 0.0))) > 1e-12:
                continue
            if str(doc.get("struct_mode", "none")).strip().lower() != "none":
                continue
            pt = extract_alignment_scale_point(doc)
            ds_id = _canonical_dataset_tag(pt["group_name"])
            obj = canonicalize_objective(pt["objective"])
            if fallback_only and (ds_id, obj) in existing_keys:
                continue
            lv = int(pt["n_layers"])
            slot = grid_by_ds_obj.setdefault((ds_id, obj), {})
            prev = slot.get(lv)
            if prev is None or int(pt["n_checkpoints"]) >= int(prev["n_checkpoints"]):
                slot[lv] = pt

    _ingest_grids(grids_dir, fallback_only=False)
    _ingest_grids(extra_grids_dir, fallback_only=True)

    # Optional pre-fitted P* lookup from cpreq_invariance_summary.json
    prefit_p_star: dict[str, float] = {}
    if cpreq_summary_json is not None and cpreq_summary_json.is_file():
        s_doc = json.loads(cpreq_summary_json.read_text(encoding="utf-8"))
        for raw_k, row in ((s_doc.get("c_preq_analysis") or {}).get("by_dataset") or {}).items():
            if row.get("P_star") is not None:
                prefit_p_star[_canonical_dataset_tag(raw_k)] = float(row["P_star"])

    # Determine ordered dataset list: canonical 5 first (if present), followed by any extras
    present_ds = sorted(ladder_by_ds.keys())
    ordered_ds = [d for d in CANONICAL_5_DATASETS if d in ladder_by_ds] + [
        d for d in present_ds if d not in CANONICAL_5_DATASETS
    ]

    datasets_out: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    cpreq_collectors: dict[str, dict[str, float | None]] = {
        "7pass_trapz": {},
        "7pass_stream": {},
        "block_L13": {},
        "block_knee_matched": {},
        "block_lower_envelope": {},
        "block_L6": {},
        "block_L10": {},
        "block_L13_wd0p01": {},
        "ar_7pass_trapz": {},
        "ar_block_L8": {},
        "ar_block_L13": {},
        "ar_block_lower_envelope": {},
    }

    for ds_id in ordered_ds:
        series_map = ladder_by_ds[ds_id]

        # Fit broken-stick P* for MLM (and AR if grid present)
        def _resolve_grid_and_p_star(obj: str) -> tuple[dict[int, dict[str, Any]], dict[str, Any] | None, float | None]:
            g_map = grid_by_ds_obj.get((ds_id, obj), {})
            pts = [g_map[k] for k in sorted(g_map)]
            knee_fit = None
            if len(pts) >= (min_under_points + min_over_points):
                try:
                    knee_fit = fit_broken_stick_knee(
                        [pt["P"] for pt in pts],
                        [pt["peak_delta_h_reuse_cal"] for pt in pts],
                        [pt["max_delta_cal_H"] for pt in pts],
                        min_under_points=min_under_points,
                        min_over_points=min_over_points,
                        trailing_gains=[pt["trailing_checkpoint_gain"] for pt in pts],
                    )
                except ValueError:
                    knee_fit = None
            p_star = (
                float(knee_fit["P_star"])
                if (knee_fit and knee_fit.get("P_star") is not None)
                else (prefit_p_star.get(ds_id) if obj == "mlm_15" else None)
            )
            return g_map, knee_fit, p_star

        mlm_grid_map, mlm_knee_fit, p_star_mlm = _resolve_grid_and_p_star("mlm_15")
        ar_grid_map, ar_knee_fit, p_star_ar = _resolve_grid_and_p_star("ar")

        # 7-pass reference receipts (prefer largest probe layer for MLM if multiple exist, or record all)
        mlm_dems = sorted(demand_by_ds_obj.get((ds_id, "mlm_15"), []), key=lambda x: int(x.get("n_layers", 0)))
        mlm_dem_primary = mlm_dems[0] if mlm_dems else None
        mlm_dem_largest = mlm_dems[-1] if mlm_dems else None
        ar_dems = sorted(demand_by_ds_obj.get((ds_id, "ar"), []), key=lambda x: int(x.get("n_layers", 0)))
        ar_dem_primary = ar_dems[0] if ar_dems else None

        # Integrate every (obj, L, wd) series & compute endpoint parity vs 150-epoch grid
        series_results: dict[str, Any] = {}
        mlm_clean_by_layer: dict[int, list[dict[str, Any]]] = {}
        ar_clean_by_layer: dict[int, list[dict[str, Any]]] = {}
        endpoint_parity: dict[str, Any] = {}

        for (obj, n_l, wd), nds in sorted(series_map.items()):
            stag = _format_series_tag(obj, n_l, wd)
            integ = compute_block_ladder_integral(nds)
            g_map = mlm_grid_map if obj == "mlm_15" else ar_grid_map
            g_pt = g_map.get(n_l)
            grid_best_lh = float(g_pt["best_L_H_cal"]) if g_pt is not None else None
            end_lh = float(nds[-1]["L_H_cal"])
            end_gap = (end_lh - grid_best_lh) if grid_best_lh is not None else None

            p_star_use = p_star_mlm if obj == "mlm_15" else p_star_ar
            c_preq_s = (
                float(integ["K_preq"]) / float(p_star_use)
                if (p_star_use is not None and p_star_use > 0.0)
                else None
            )

            series_results[stag] = {
                "series_tag": stag,
                "objective": obj,
                "n_layers": n_l,
                "weight_decay": wd,
                "n_nodes": len(nds),
                "D_tokens": int(integ["D_tokens"]),
                "K_preq": float(integ["K_preq"]),
                "K_preq_se_3set": float(integ["K_preq_se_3set"]),
                "K_global": integ.get("K_global"),
                "K_cluster": integ.get("K_cluster"),
                "closure_error_bits": integ.get("closure_error_bits"),
                "L_D_cal": float(integ["L_D_cal"]),
                "grid_best_L_H_cal": grid_best_lh,
                "endpoint_gap_bits_per_res": end_gap,
                "c_preq": c_preq_s,
                "nodes": nds,
                "integral": integ,
            }

            if obj == "mlm_15" and abs(wd) < 1e-12:
                mlm_clean_by_layer[n_l] = nds
                endpoint_parity[f"L{n_l}"] = {
                    "n_layers": n_l,
                    "u_end_tokens": int(nds[-1]["u_tokens"]),
                    "L_H_cal_end": end_lh,
                    "grid_best_L_H_cal": grid_best_lh,
                    "endpoint_gap_bits_per_res": end_gap,
                    "best_epoch_at_end": float(nds[-1]["best_epoch"]),
                    "delta_cal_at_best_end": float(nds[-1]["delta_cal_at_best"]),
                }
            elif obj == "ar" and abs(wd) < 1e-12:
                ar_clean_by_layer[n_l] = nds

        # Multi-scale MLM lower envelope L*(u_k) = min_L L_H_cal(u_k; L)
        mlm_env_nodes: list[dict[str, Any]] = []
        mlm_env_integ: dict[str, Any] | None = None
        if mlm_clean_by_layer:
            mlm_env_nodes, mlm_env_integ = compute_lower_envelope_nodes(mlm_clean_by_layer)

        # 2-scale AR lower envelope (when AR scales exist)
        ar_env_nodes: list[dict[str, Any]] = []
        ar_env_integ: dict[str, Any] | None = None
        if ar_clean_by_layer:
            ar_env_nodes, ar_env_integ = compute_lower_envelope_nodes(ar_clean_by_layer)

        # Canonical 3 definitions for MLM
        mlm_layers_sorted = sorted(mlm_clean_by_layer.keys())
        knee_l = _knee_matched_layer_for_dataset(ds_id, mlm_layers_sorted)
        s_l13 = series_results.get("mlm15_L13")
        s_knee = series_results.get(f"mlm15_L{knee_l}") if knee_l is not None else None
        s_l6 = series_results.get("mlm15_L6")
        s_l4 = series_results.get("mlm15_L4")
        s_l10 = series_results.get("mlm15_L10")
        s_wd01 = next(
            (v for v in series_results.values() if v["objective"] == "mlm_15" and v["n_layers"] == 13 and abs(v["weight_decay"] - 0.01) < 1e-6),
            None,
        )
        s_ar8 = series_results.get("ar_L8")
        s_ar13 = series_results.get("ar_L13")

        def _c_div(k_val: float | None, p_s: float | None) -> float | None:
            if k_val is None or p_s is None or p_s <= 0.0:
                return None
            return float(k_val) / float(p_s)

        k_7p_trapz = float(mlm_dem_primary["K_preq"]) if mlm_dem_primary else None
        k_7p_stream = float(mlm_dem_primary["K_preq_stream_chunks"]) if mlm_dem_primary else None
        k_l13 = float(s_l13["K_preq"]) if s_l13 else None
        k_knee = float(s_knee["K_preq"]) if s_knee else None
        k_env = float(mlm_env_integ["K_preq"]) if mlm_env_integ else None
        k_l6 = float(s_l6["K_preq"]) if s_l6 else None
        k_l4 = float(s_l4["K_preq"]) if s_l4 else None
        k_l10 = float(s_l10["K_preq"]) if s_l10 else None
        k_wd01 = float(s_wd01["K_preq"]) if s_wd01 else None

        c_7p_trapz = _c_div(k_7p_trapz, p_star_mlm)
        c_7p_stream = _c_div(k_7p_stream, p_star_mlm)
        c_l13 = _c_div(k_l13, p_star_mlm)
        c_knee = _c_div(k_knee, p_star_mlm)
        c_env = _c_div(k_env, p_star_mlm)
        c_l6 = _c_div(k_l6, p_star_mlm)
        c_l4 = _c_div(k_l4, p_star_mlm)
        c_l10 = _c_div(k_l10, p_star_mlm)
        c_wd01 = _c_div(k_wd01, p_star_mlm)

        k_ar_7p = float(ar_dem_primary["K_preq"]) if ar_dem_primary else None
        k_ar_l8 = float(s_ar8["K_preq"]) if s_ar8 else None
        k_ar_l13 = float(s_ar13["K_preq"]) if s_ar13 else None
        k_ar_env = float(ar_env_integ["K_preq"]) if ar_env_integ else None

        c_ar_7p = _c_div(k_ar_7p, p_star_ar)
        c_ar_l8 = _c_div(k_ar_l8, p_star_ar)
        c_ar_l13 = _c_div(k_ar_l13, p_star_ar)
        c_ar_env = _c_div(k_ar_env, p_star_ar)

        cpreq_collectors["7pass_trapz"][ds_id] = c_7p_trapz
        cpreq_collectors["7pass_stream"][ds_id] = c_7p_stream
        cpreq_collectors["block_L13"][ds_id] = c_l13
        cpreq_collectors["block_knee_matched"][ds_id] = c_knee
        cpreq_collectors["block_lower_envelope"][ds_id] = c_env
        cpreq_collectors["block_L6"][ds_id] = c_l6
        cpreq_collectors["block_L10"][ds_id] = c_l10
        cpreq_collectors["block_L13_wd0p01"][ds_id] = c_wd01
        cpreq_collectors["ar_7pass_trapz"][ds_id] = c_ar_7p
        cpreq_collectors["ar_block_L8"][ds_id] = c_ar_l8
        cpreq_collectors["ar_block_L13"][ds_id] = c_ar_l13
        cpreq_collectors["ar_block_lower_envelope"][ds_id] = c_ar_env

        # Extra small-scale knee sensitivity (L4/L6 for nat_uniform_d2p0m or any dataset with L4)
        small_scale_readouts: dict[str, Any] = {}
        if s_l4 is not None:
            small_scale_readouts["L4"] = {"K_preq": k_l4, "K_preq_se_3set": s_l4["K_preq_se_3set"], "c_preq": c_l4}
        if s_l6 is not None:
            small_scale_readouts["L6"] = {"K_preq": k_l6, "K_preq_se_3set": s_l6["K_preq_se_3set"], "c_preq": c_l6}

        datasets_out[ds_id] = {
            "dataset_id": ds_id,
            "display_label": DATASET_DISPLAY_LABELS.get(ds_id, ds_id),
            "P_star_hinge_mlm15": p_star_mlm,
            "knee_fit_mlm15": mlm_knee_fit,
            "P_star_hinge_ar": p_star_ar,
            "knee_fit_ar": ar_knee_fit,
            "demand_7pass_mlm15": mlm_dem_primary,
            "demand_7pass_mlm15_largest_probe": mlm_dem_largest,
            "demand_7pass_ar": ar_dem_primary,
            "endpoint_parity_vs_150ep_grid": endpoint_parity,
            "knee_matched_layer": knee_l,
            "definitions_mlm15": {
                "K_preq_7pass_trapz": k_7p_trapz,
                "K_preq_7pass_stream": k_7p_stream,
                "K_preq_block_L13": k_l13,
                "K_preq_block_L13_se_3set": s_l13["K_preq_se_3set"] if s_l13 else None,
                "K_preq_block_knee_matched": k_knee,
                "K_preq_block_knee_matched_se_3set": s_knee["K_preq_se_3set"] if s_knee else None,
                "K_preq_block_lower_envelope": k_env,
                "K_preq_block_lower_envelope_se_3set": mlm_env_integ["K_preq_se_3set"] if mlm_env_integ else None,
                "K_preq_block_L6": k_l6,
                "K_preq_block_L10": k_l10,
                "K_preq_block_L13_wd0p01": k_wd01,
                "c_preq_7pass_trapz": c_7p_trapz,
                "c_preq_7pass_stream": c_7p_stream,
                "c_preq_block_L13": c_l13,
                "c_preq_block_knee_matched": c_knee,
                "c_preq_block_lower_envelope": c_env,
                "c_preq_block_L6": c_l6,
                "c_preq_block_L10": c_l10,
                "c_preq_block_L13_wd0p01": c_wd01,
                "ratio_block_L13_over_7pass": (k_l13 / k_7p_trapz) if (k_l13 is not None and k_7p_trapz and k_7p_trapz > 0.0) else None,
                "ratio_block_envelope_over_7pass": (k_env / k_7p_trapz) if (k_env is not None and k_7p_trapz and k_7p_trapz > 0.0) else None,
                "ratio_wd0p01_over_wd0": (k_wd01 / k_l13) if (k_wd01 is not None and k_l13 and k_l13 > 0.0) else None,
                "small_scale_readouts": small_scale_readouts,
            },
            "definitions_ar": {
                "K_preq_ar_7pass_trapz": k_ar_7p,
                "K_preq_ar_block_L8": k_ar_l8,
                "K_preq_ar_block_L13": k_ar_l13,
                "K_preq_ar_block_lower_envelope": k_ar_env,
                "c_preq_ar_7pass_trapz": c_ar_7p,
                "c_preq_ar_block_L8": c_ar_l8,
                "c_preq_ar_block_L13": c_ar_l13,
                "c_preq_ar_block_lower_envelope": c_ar_env,
            },
            "lower_envelope_mlm15": {
                "nodes": mlm_env_nodes,
                "integral": mlm_env_integ,
            } if mlm_env_integ is not None else None,
            "lower_envelope_ar": {
                "nodes": ar_env_nodes,
                "integral": ar_env_integ,
            } if ar_env_integ is not None else None,
            "series": series_results,
        }

        csv_rows.append(
            {
                "dataset_id": ds_id,
                "P_star_hinge_mlm15": p_star_mlm,
                "K_preq_7pass_trapz": k_7p_trapz,
                "K_preq_7pass_stream": k_7p_stream,
                "K_preq_block_L13": k_l13,
                "K_preq_block_knee_matched": k_knee,
                "knee_matched_layer": knee_l,
                "K_preq_block_lower_envelope": k_env,
                "K_preq_block_L6": k_l6,
                "K_preq_block_L10": k_l10,
                "K_preq_block_L13_wd0p01": k_wd01,
                "c_preq_7pass_trapz": c_7p_trapz,
                "c_preq_7pass_stream": c_7p_stream,
                "c_preq_block_L13": c_l13,
                "c_preq_block_knee_matched": c_knee,
                "c_preq_block_lower_envelope": c_env,
                "c_preq_block_L6": c_l6,
                "c_preq_block_L10": c_l10,
                "c_preq_block_L13_wd0p01": c_wd01,
                "endpoint_gap_L8": endpoint_parity.get("L8", {}).get("endpoint_gap_bits_per_res"),
                "endpoint_gap_L13": endpoint_parity.get("L13", {}).get("endpoint_gap_bits_per_res"),
                "winning_L_envelope": ",".join(str(x) for x in (mlm_env_integ or {}).get("winning_n_layers_by_prefix", [])),
                "K_preq_ar_block_L8": k_ar_l8,
                "K_preq_ar_block_L13": k_ar_l13,
                "K_preq_ar_block_lower_envelope": k_ar_env,
            }
        )

    # Cross-dataset spread & gap attribution
    spread_summary = {name: _cpreq_spread_stats(vals) for name, vals in cpreq_collectors.items()}
    ref_ratio = spread_summary["7pass_trapz"].get("max_over_min")
    gap_attribution = {
        "reference_7pass_trapz_max_over_min": ref_ratio,
        "block_L13_vs_7pass": _compute_gap_attribution(ref_ratio, spread_summary["block_L13"].get("max_over_min")),
        "block_knee_matched_vs_7pass": _compute_gap_attribution(ref_ratio, spread_summary["block_knee_matched"].get("max_over_min")),
        "block_lower_envelope_vs_7pass": _compute_gap_attribution(ref_ratio, spread_summary["block_lower_envelope"].get("max_over_min")),
    }

    _write_csv(output_dir / "block_ladder_investigation_summary.csv", csv_rows)

    figures_written: list[str] = []
    if ordered_ds:
        p_traj = _plot_trajectories(ordered_ds, datasets_out, figures_dir / "block-ladder-trajectories-5datasets.png")
        figures_written.append(str(p_traj))
        p_comp = _plot_cpreq_comparison(ordered_ds, datasets_out, spread_summary, figures_dir / "block-ladder-cpreq-comparison.png")
        figures_written.append(str(p_comp))

    payload: dict[str, Any] = {
        "experiment": "parallel_block_step_ladder_investigation",
        "datasets_order": ordered_ds,
        "c_preq_spread_by_definition": spread_summary,
        "gap_attribution": gap_attribution,
        "datasets": datasets_out,
        "figures_written": figures_written,
    }
    write_json_with_sha256(output_dir / "block_ladder_investigation_summary.json", sanitize_json(payload))
    return payload


def _plot_trajectories(
    ordered_ds: list[str],
    datasets_out: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """5-panel (or N-panel) L_H^cal(u) vs log10(u) trajectories comparing 7-pass, fresh-init scales, envelope, and 150ep grid."""
    n = len(ordered_ds)
    ncols = min(3, max(1, n))
    nrows = int(math.ceil(n / float(ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.9 * nrows), squeeze=False)

    layer_styles: dict[str, tuple[str, str, str, float]] = {
        "mlm15_L4": ("#9467bd", "o-", "Block L=4", 1.3),
        "mlm15_L6": ("#1f77b4", "o-", "Block L=6", 1.4),
        "mlm15_L8": ("#2ca02c", "s-", "Block L=8", 1.6),
        "mlm15_L10": ("#ff7f0e", "^-", "Block L=10", 1.5),
        "mlm15_L13": ("#d62728", "D-", "Block L=13", 1.6),
        "mlm15_L13_wd0p01": ("#8c564b", "x--", "Block L=13 (wd=0.01)", 1.3),
    }

    for idx, ds_id in enumerate(ordered_ds):
        ax = axes[idx // ncols][idx % ncols]
        ent = datasets_out[ds_id]
        s_map = ent.get("series") or {}

        # 7-pass nodal trajectory (skip u=0 on log10 x-axis)
        dem = ent.get("demand_7pass_mlm15")
        if dem and dem.get("u_nodes") and dem.get("L_H_cal_nodes"):
            u7 = np.asarray(dem["u_nodes"], dtype=np.float64)
            y7 = np.asarray(dem["L_H_cal_nodes"], dtype=np.float64)
            m7 = u7 > 0.0
            if np.any(m7):
                ax.plot(
                    np.log10(u7[m7]),
                    y7[m7],
                    "--",
                    color="#444444",
                    lw=1.7,
                    label=f"7-pass (L={dem.get('n_layers', '?')})",
                )

        # Fresh-init 150ep block_ladder scales
        for stag, (col, fmt, lbl, lw) in layer_styles.items():
            if stag not in s_map:
                continue
            nds = s_map[stag]["nodes"]
            us = np.asarray([float(nd["u_tokens"]) for nd in nds], dtype=np.float64)
            ys = np.asarray([float(nd["L_H_cal"]) for nd in nds], dtype=np.float64)
            ax.plot(np.log10(np.maximum(1.0, us)), ys, fmt, color=col, lw=lw, markersize=4.0, alpha=0.88, label=lbl)

        # Lower envelope L*(u)
        env_blk = ent.get("lower_envelope_mlm15")
        if env_blk and env_blk.get("nodes"):
            env_nds = env_blk["nodes"]
            ue = np.asarray([float(nd["u_tokens"]) for nd in env_nds], dtype=np.float64)
            ye = np.asarray([float(nd["L_H_cal"]) for nd in env_nds], dtype=np.float64)
            ax.plot(
                np.log10(np.maximum(1.0, ue)),
                ye,
                "-",
                color="#000000",
                lw=2.3,
                alpha=0.92,
                label=r"Lower Envelope $L^*(u)$",
                zorder=5,
            )

        # 150-epoch grid horizontal benchmark (best calibrated L_H^cal across scales or L=8/L=13)
        ep_par = ent.get("endpoint_parity_vs_150ep_grid") or {}
        grid_vals = [float(v["grid_best_L_H_cal"]) for v in ep_par.values() if v.get("grid_best_L_H_cal") is not None]
        if grid_vals:
            g_best = min(grid_vals)
            ax.axhline(g_best, color="#17becf", ls=":", lw=1.5, label=f"150ep Grid min ({g_best:.3f})")

        ax.set_xlabel(r"$\log_{10}(\mathrm{prefix\ tokens}\ u)$")
        ax.set_ylabel(r"Best Calibrated $L_H^{\mathrm{cal}}(u)$ (bits/res)")
        ax.set_title(ent.get("display_label", ds_id))
        ax.legend(loc="upper right", frameon=True, framealpha=0.88)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle(r"Parallel 10-Prefix Block-Ladder Trajectories vs 7-Pass Stream & 150-Epoch Grid", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_cpreq_comparison(
    ordered_ds: list[str],
    datasets_out: Mapping[str, Any],
    spread_summary: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """2-panel comparison of K_preq (Mbit) and c_preq = K_preq / P* across definitions & ablations."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    labels = [datasets_out[d].get("display_label", d) for d in ordered_ds]
    xs = np.arange(len(ordered_ds), dtype=np.float64)

    bar_defs = [
        ("7-pass (trapz)", "K_preq_7pass_trapz", "c_preq_7pass_trapz", "7pass_trapz", "#7f7f7f"),
        ("Block L=13", "K_preq_block_L13", "c_preq_block_L13", "block_L13", "#d62728"),
        ("Block Knee (L=8)", "K_preq_block_knee_matched", "c_preq_block_knee_matched", "block_knee_matched", "#2ca02c"),
        ("Lower Envelope L*", "K_preq_block_lower_envelope", "c_preq_block_lower_envelope", "block_lower_envelope", "#1f77b4"),
        ("Block L=13 wd=0.01", "K_preq_block_L13_wd0p01", "c_preq_block_L13_wd0p01", "block_L13_wd0p01", "#8c564b"),
    ]
    # Include only bar definitions that have at least one non-None value
    active_defs = [
        bd for bd in bar_defs
        if any(datasets_out[d]["definitions_mlm15"].get(bd[1]) is not None for d in ordered_ds)
    ]
    n_b = max(1, len(active_defs))
    width = 0.78 / float(n_b)

    for b_i, (lbl, k_key, c_key, sp_key, col) in enumerate(active_defs):
        offs = (b_i - 0.5 * (n_b - 1)) * width
        k_vals = [
            float(datasets_out[d]["definitions_mlm15"][k_key]) / 1e6
            if datasets_out[d]["definitions_mlm15"].get(k_key) is not None
            else 0.0
            for d in ordered_ds
        ]
        c_vals = [
            float(datasets_out[d]["definitions_mlm15"][c_key])
            if datasets_out[d]["definitions_mlm15"].get(c_key) is not None
            else 0.0
            for d in ordered_ds
        ]
        ratio_s = spread_summary.get(sp_key, {}).get("max_over_min")
        c_lbl = f"{lbl} ({ratio_s:.2f}x)" if ratio_s is not None else lbl
        axes[0].bar(xs + offs, k_vals, width=width, color=col, alpha=0.88, label=lbl)
        axes[1].bar(xs + offs, c_vals, width=width, color=col, alpha=0.88, label=c_lbl)

    # Overlay AR K_preq lower-envelope markers if present
    ar_k = [
        (i, float(datasets_out[d]["definitions_ar"]["K_preq_ar_block_lower_envelope"]) / 1e6)
        for i, d in enumerate(ordered_ds)
        if datasets_out[d]["definitions_ar"].get("K_preq_ar_block_lower_envelope") is not None
    ]
    if ar_k:
        axes[0].scatter(
            [p[0] for p in ar_k],
            [p[1] for p in ar_k],
            marker="*",
            s=95,
            color="#000000",
            zorder=6,
            label="AR Envelope",
        )

    for ax, ylabel, title in (
        (axes[0], r"Prequential Demand $K_{\mathrm{preq}}$ (Mbit)", r"$K_{\mathrm{preq}}$ Across Estimation Protocols"),
        (axes[1], r"$c_{\mathrm{preq}} = K_{\mathrm{preq}} / P^*$ (bits/param)", r"$c_{\mathrm{preq}}$ Spread Across 5 Datasets (max/min)"),
    ):
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=16, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ladder-dir", type=Path, default=Path("results/cpreq_invariance/block_ladder"))
    parser.add_argument("--demand-dir", type=Path, default=Path("results/cpreq_invariance/demand"))
    parser.add_argument("--grids-dir", type=Path, default=Path("results/cpreq_invariance/grids"))
    parser.add_argument(
        "--extra-grids-dir",
        type=Path,
        default=Path("results/alignment_dynamics"),
        help="Optional secondary alignment grid directory (e.g. legacy m64_mlm15 / m64_ar grids)",
    )
    parser.add_argument(
        "--cpreq-summary-json",
        type=Path,
        default=Path("results/cpreq_invariance/cpreq_invariance_summary.json"),
        help="Optional pre-fitted cpreq_invariance_summary.json fallback for P*",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/cpreq_invariance"))
    parser.add_argument("--min-under-points", type=int, default=3)
    parser.add_argument("--min-over-points", type=int, default=2)
    args = parser.parse_args(argv)

    res = analyze_parallel_block_ladder(
        ladder_dir=args.ladder_dir,
        demand_dir=args.demand_dir,
        grids_dir=args.grids_dir,
        extra_grids_dir=args.extra_grids_dir if args.extra_grids_dir.exists() else None,
        cpreq_summary_json=args.cpreq_summary_json if args.cpreq_summary_json.exists() else None,
        output_dir=args.output_dir,
        min_under_points=args.min_under_points,
        min_over_points=args.min_over_points,
    )
    print(
        json.dumps(
            {
                "datasets": res["datasets_order"],
                "spread": {
                    k: v.get("max_over_min")
                    for k, v in res["c_preq_spread_by_definition"].items()
                    if v.get("n_datasets", 0) > 0
                },
                "gap_attribution": res["gap_attribution"],
                "figures_written": res["figures_written"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
