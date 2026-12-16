"""CLI analyzer and publication plotter for cross-scale c_preq invariance & sampling-boundary validation (Eq. 14 & 16)."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import write_json_with_sha256
from src.infosd.closed_loop.cpreq_analysis import (
    compute_cpreq_and_blind_extrapolation,
    extract_alignment_scale_point,
    extract_demand_k_preq,
    fit_broken_stick_knee,
)
from src.infosd.closed_loop.data import sanitize_json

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


def _load_jsons(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not directory.exists():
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


def _classify_dataset_group(dataset_id: str) -> str:
    lid = dataset_id.lower()
    if lid.startswith("syn"):
        return "A1_synthetic"
    if "uniform" in lid:
        return "A2_natural_uniform"
    if any(tok in lid for tok in ("m64", "m1024", "pruned", "ncap")):
        return "B_sampling_geometry"
    return "other"


def _infer_demand_dataset_id(path: Path, doc: dict[str, Any]) -> str:
    if doc.get("dataset_id"):
        return str(doc["dataset_id"])
    stem = path.stem
    # Strip trailing probe layer suffix e.g. _L13, _L16, _L20, _7pass
    import re

    clean = re.sub(r"(_7pass|_L\d+)+$", "", stem)
    return clean


def analyze_cpreq_invariance(
    *,
    demand_dir: Path,
    alignment_dir: Path,
    output_dir: Path,
    anchor_id: str | None = None,
    min_under_points: int = 3,
    min_over_points: int = 2,
) -> dict[str, Any]:
    """Load demand + alignment receipts, fit continuous broken-stick knees, compute c_preq & Eq. 16 extrapolation, and plot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load alignment scale points grouped by group_name / dataset_tag
    scale_points_by_ds: dict[str, list[dict[str, Any]]] = {}
    all_scale_rows: list[dict[str, Any]] = []
    for _p, doc in _load_jsons(alignment_dir):
        if doc.get("experiment") != "supply_demand_alignment_dynamics":
            continue
        if not doc.get("checkpoints"):
            continue
        pt = extract_alignment_scale_point(doc)
        ds_id = pt["group_name"]
        scale_points_by_ds.setdefault(ds_id, []).append(pt)
        all_scale_rows.append(pt)

    # Deduplicate same (ds_id, n_layers) keeping the run with highest checkpoint count
    for ds_id, pts in list(scale_points_by_ds.items()):
        by_l: dict[int, dict[str, Any]] = {}
        for pt in pts:
            lv = int(pt["n_layers"])
            prev = by_l.get(lv)
            if prev is None or int(pt["n_checkpoints"]) >= int(prev["n_checkpoints"]):
                by_l[lv] = pt
        scale_points_by_ds[ds_id] = [by_l[k] for k in sorted(by_l)]

    # 2. Load demand receipts grouped by inferred dataset_id (supporting primary + larger-L probe cross-check)
    demand_by_ds_list: dict[str, list[dict[str, Any]]] = {}
    for p, doc in _load_jsons(demand_dir):
        if "K_reuse" not in doc or doc.get("estimator") != "disjoint_mask_7pass":
            continue
        ds_id = _infer_demand_dataset_id(p, doc)
        d_info = extract_demand_k_preq(doc)
        d_info["receipt_file"] = str(p.name)
        demand_by_ds_list.setdefault(ds_id, []).append(d_info)

    # 3. Pair each dataset's broken-stick knee fit with its demand K_preq
    all_ds_ids = sorted(set(scale_points_by_ds.keys()) | set(demand_by_ds_list.keys()))
    dataset_entries: dict[str, dict[str, Any]] = {}
    for ds_id in all_ds_ids:
        pts = scale_points_by_ds.get(ds_id, [])
        dems = sorted(demand_by_ds_list.get(ds_id, []), key=lambda x: int(x.get("n_layers", 0)))
        primary_dem = dems[0] if dems else None
        larger_dem = dems[-1] if len(dems) >= 2 else None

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

        dataset_entries[ds_id] = {
            "group": _classify_dataset_group(ds_id),
            "D_tokens": int(primary_dem["D_tokens"]) if primary_dem else (int(pts[0]["D"]) if pts else 0),
            "scale_points": pts,
            "demand": primary_dem,
            "demand_larger_probe": larger_dem,
            "knee_fit": knee_fit,
        }

    # Resolve anchor_id for Eq. (16) blind extrapolation (prefer natural_uniform_D2p0M if present)
    eff_anchor = anchor_id
    if eff_anchor is None:
        for cand in ("natural_uniform_D2p0M", "uniform_D2p0M", "syn_a1p0_m64_n96"):
            if cand in dataset_entries and dataset_entries[cand]["knee_fit"] is not None and dataset_entries[cand]["demand"] is not None:
                eff_anchor = cand
                break
        if eff_anchor is None:
            for ds_id in all_ds_ids:
                if dataset_entries[ds_id]["knee_fit"] is not None and dataset_entries[ds_id]["demand"] is not None:
                    eff_anchor = ds_id
                    break

    cpreq_res = compute_cpreq_and_blind_extrapolation(dataset_entries, anchor_id=eff_anchor)

    # Group-level c_preq summaries (A1 synthetic, A2 natural uniform, B sampling geometry)
    group_summaries: dict[str, Any] = {}
    for grp in ("A1_synthetic", "A2_natural_uniform", "B_sampling_geometry"):
        sub_ids = [did for did, ent in dataset_entries.items() if ent["group"] == grp]
        if not sub_ids:
            continue
        sub_anchor = None
        if grp == "A1_synthetic":
            sub_anchor = next((d for d in sub_ids if "m64" in d.lower()), sub_ids[0])
        elif grp == "A2_natural_uniform":
            sub_anchor = next((d for d in sub_ids if "2p0" in d.lower() or "2m" in d.lower()), sub_ids[0])
        else:
            sub_anchor = eff_anchor if eff_anchor in dataset_entries else sub_ids[0]
        sub_map = {d: dataset_entries[d] for d in sub_ids}
        if sub_anchor is not None and sub_anchor not in sub_map and sub_anchor in dataset_entries:
            sub_map[sub_anchor] = dataset_entries[sub_anchor]
        group_summaries[grp] = compute_cpreq_and_blind_extrapolation(sub_map, anchor_id=sub_anchor)

    # 4. Write CSV tables
    summary_rows = list(cpreq_res["by_dataset"].values())
    _write_csv(output_dir / "cpreq_invariance_summary.csv", summary_rows)
    _write_csv(output_dir / "cpreq_scale_points.csv", all_scale_rows)

    # 5. Publication plots
    figures_written: list[str] = []

    # Plot 1: Per-dataset broken-stick knee fit grid
    fitted_ids = [did for did in all_ds_ids if dataset_entries[did]["knee_fit"] is not None]
    if fitted_ids:
        n_panels = len(fitted_ids)
        ncols = min(4, n_panels)
        nrows = int(math.ceil(n_panels / float(ncols)))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows), squeeze=False)
        for idx, did in enumerate(fitted_ids):
            ax = axes[idx // ncols][idx % ncols]
            ent = dataset_entries[did]
            pts = ent["scale_points"]
            kf = ent["knee_fit"]
            ps = np.array([pt["P"] for pt in pts], dtype=np.float64)
            ys = np.array([pt["peak_delta_h_reuse_cal"] for pt in pts], dtype=np.float64)
            p_grid = np.geomspace(ps.min(), ps.max(), 200)
            y_grid = kf["delta_h_max"] - kf["b_slope"] * np.maximum(0.0, kf["ln_P_star"] - np.log(p_grid))
            ax.plot(ps / 1e6, ys, "o", color="#1f77b4", label=r"Peak $\Delta h_{\mathrm{reuse}}^{\mathrm{cal}}$")
            ax.plot(p_grid / 1e6, y_grid, "-", color="#d62728", lw=1.6, label=f"Broken-stick ($R^2={kf['R2']:.3f}$)")
            ax.axvline(kf["P_star"] / 1e6, color="#d62728", ls="--", lw=1.2, label=rf"$P^*={kf['P_star']/1e6:.2f}$M")
            if kf.get("P_bifurcation_cal") is not None:
                ax.axvline(
                    kf["P_bifurcation_cal"] / 1e6,
                    color="#2ca02c",
                    ls=":",
                    lw=1.2,
                    label=rf"$P_{{\Delta\mathrm{{cal}}}}={kf['P_bifurcation_cal']/1e6:.2f}$M",
                )
            ax.set_xscale("log")
            ax.set_xlabel("Parameters $P$ (M)")
            ax.set_ylabel(r"$\Delta h_{\mathrm{reuse}}^{\mathrm{cal}}$ (bits/res)")
            ax.set_title(did)
            ax.legend(fontsize=7.2)
        for idx in range(n_panels, nrows * ncols):
            axes[idx // ncols][idx % ncols].axis("off")
        fig.tight_layout()
        p1 = figures_dir / "broken-stick-knee-grid.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        figures_written.append(str(p1))

    # Plot 2: c_preq vs K_preq cross-scale invariance (A1 synthetic + A2 natural uniform)
    cross_rows = [
        r for r in summary_rows
        if r["group"] in ("A1_synthetic", "A2_natural_uniform")
        and r["c_preq"] is not None
        and r["K_preq"] is not None
        and r["K_preq"] > 0.0
    ]
    if cross_rows:
        fig, ax = plt.subplots(figsize=(6.8, 4.3))
        for grp, col, mrk, lbl in (
            ("A1_synthetic", "#1f77b4", "o-", r"Group A1: Synthetic ($\alpha=1.0$)"),
            ("A2_natural_uniform", "#d62728", "s-", "Group A2: Natural Uniform i.i.d."),
        ):
            sub = sorted([r for r in cross_rows if r["group"] == grp], key=lambda x: float(x["K_preq"]))
            if not sub:
                continue
            ks = np.array([float(r["K_preq"]) / 1e6 for r in sub], dtype=np.float64)
            cs = np.array([float(r["c_preq"]) for r in sub], dtype=np.float64)
            ax.plot(ks, cs, mrk, color=col, lw=1.8, markersize=6, label=lbl)
            for r in sub:
                ax.annotate(
                    r["dataset_id"],
                    (float(r["K_preq"]) / 1e6, float(r["c_preq"])),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7.5,
                )
        ax.set_xscale("log")
        ax.set_xlabel(r"Prequential Demand $K_{\mathrm{preq}}$ (Mbit)")
        ax.set_ylabel(r"Knee Loading Efficiency $c_{\mathrm{preq}} = K_{\mathrm{preq}} / P^*$ (bits/param)")
        ax.set_title(r"Cross-Scale Invariance of $c_{\mathrm{preq}}$ (Eq. 16)")
        ax.legend()
        fig.tight_layout()
        p2 = figures_dir / "cpreq-cross-scale-invariance.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        figures_written.append(str(p2))

    # Plot 3: Group B sampling-geometry c_preq & Eq. 16 blind extrapolation comparison
    geo_rows = [
        r for r in summary_rows
        if (r["group"] == "B_sampling_geometry" or (r["group"] == "A2_natural_uniform" and "16" in r["dataset_id"]))
        and r["c_preq"] is not None
        and r["P_star"] is not None
    ]
    if geo_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
        labels = [r["dataset_id"] for r in geo_rows]
        xs = np.arange(len(labels))
        c_vals = [float(r["c_preq"]) for r in geo_rows]
        axes[0].bar(xs, c_vals, color="#1f77b4", alpha=0.85)
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels(labels, rotation=18, ha="right")
        axes[0].set_ylabel(r"$c_{\mathrm{preq}} = K_{\mathrm{preq}} / P^*$ (bits/param)")
        axes[0].set_title(r"Sampling-Geometry $c_{\mathrm{preq}}$ Comparison (~16M)")

        p_obs = [float(r["P_star"]) / 1e6 for r in geo_rows]
        p_pred = [float(r["P_star_pred_eq16"]) / 1e6 if r["P_star_pred_eq16"] is not None else 0.0 for r in geo_rows]
        w = 0.36
        axes[1].bar(xs - w / 2, p_obs, width=w, color="#2ca02c", label=r"Measured $P^*$")
        if any(v > 0.0 for v in p_pred):
            axes[1].bar(xs + w / 2, p_pred, width=w, color="#ff7f0e", label=r"Eq. (16) Blind $\hat{P}^*$")
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels(labels, rotation=18, ha="right")
        axes[1].set_ylabel(r"Matched Scale $P^*$ (M params)")
        axes[1].set_title(r"Eq. (16) Blind Extrapolation vs Measured $P^*$")
        axes[1].legend()
        fig.tight_layout()
        p3 = figures_dir / "cpreq-sampling-geometry-comparison.png"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        figures_written.append(str(p3))

    payload: dict[str, Any] = {
        "experiment": "cpreq_cross_scale_invariance",
        "anchor_id": eff_anchor,
        "c_preq_analysis": cpreq_res,
        "by_group": group_summaries,
        "datasets": dataset_entries,
        "figures_written": figures_written,
    }
    write_json_with_sha256(output_dir / "cpreq_invariance_summary.json", sanitize_json(payload))
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demand-dir", type=Path, default=Path("results/cpreq_invariance/demand"))
    parser.add_argument("--alignment-dir", type=Path, default=Path("results/cpreq_invariance/alignment"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/cpreq_invariance"))
    parser.add_argument("--anchor-id", type=str, default=None)
    parser.add_argument("--min-under-points", type=int, default=3)
    parser.add_argument("--min-over-points", type=int, default=2)
    args = parser.parse_args(argv)

    res = analyze_cpreq_invariance(
        demand_dir=args.demand_dir,
        alignment_dir=args.alignment_dir,
        output_dir=args.output_dir,
        anchor_id=args.anchor_id,
        min_under_points=args.min_under_points,
        min_over_points=args.min_over_points,
    )
    print(
        json.dumps(
            {
                "anchor_id": res["anchor_id"],
                "n_datasets": len(res["datasets"]),
                "figures_written": res["figures_written"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
