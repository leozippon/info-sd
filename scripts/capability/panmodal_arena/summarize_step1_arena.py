#!/usr/bin/env python3
"""Aggregate completed Step-1 (and optional Step-2) Pan-Modal Arena receipts into `s3_5_step1_arena_summary.json`.

Pairs Pure-Random Calibration receipts (`c_inf_per_p_total`, `E_mem`) with `synthetic_gt_100m`
Arena receipts (`E_gen`, `W = E_mem / E_gen`, `delta_h_univ_cal`, `delta_h_spec`, `b_ext`,
`ddG_unseen`, `LR_P@L`, `final_burial_r2`, `erasure_drop`, `Flow R^2`, `Delta_cal`), ranks every
ISD Candidate against every Controlled SOTA Gatekeeper, and emits `s3_5_step1_arena_summary.json`
(+ `.sha256`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.architectures.spec import assert_no_forbidden_infra_strings  # noqa: E402
from src.capability.panmodal_arena.evaluation import extract_e_gen_and_window, fit_hill_saturation_curve  # noqa: E402
from src.capability.panmodal_arena.spec import (  # noqa: E402
    ARENA_RUN_RECEIPT_SCHEMA,
    ARENA_SUMMARY_SCHEMA,
    ISD_CANDIDATE_FAMILIES,
    SOTA_GATEKEEPER_FAMILIES,
)
from src.capability.s3_4_nextgen.calibration import fit_superfamily_demand_and_extrapolate  # noqa: E402
from src.capability.supply_demand.corpus import atomic_write_json_with_sha256, sha256_file  # noqa: E402


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_verified_arena_receipts(runs_dir: Path) -> list[dict[str, Any]]:
    """Load all completed `panmodal_arena_run_receipt` JSON files from `runs_dir`."""
    if not runs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for json_path in sorted(runs_dir.glob("*.json")):
        sha_path = json_path.with_name(f"{json_path.name}.sha256")
        if sha_path.is_file():
            parts = sha_path.read_text(encoding="utf-8").strip().split()
            if not parts or parts[0] != sha256_file(json_path):
                continue
        try:
            doc = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if (
            isinstance(doc, dict)
            and doc.get("schema") == ARENA_RUN_RECEIPT_SCHEMA
            and doc.get("status") == "complete"
        ):
            out.append(doc)
    return out


def _arch_arm_label(rec: dict[str, Any]) -> str:
    rspec = rec.get("run_spec") or {}
    tags = rspec.get("extra_tags") or {}
    if tags.get("arch_label"):
        return str(tags["arch_label"])
    mspec = rspec.get("model_spec") or {}
    fam = str(mspec.get("arch_family", "unknown"))
    tier = str(mspec.get("scale_tier", ""))
    if fam == "sota_aido_moe" and tier == "35m_iso_active":
        return "sota_aido_moe_iso_active"
    return fam


def _arch_family_of(rec: dict[str, Any]) -> str:
    rspec = rec.get("run_spec") or {}
    mspec = rspec.get("model_spec") or {}
    return str(mspec.get("arch_family", "unknown"))


def summarize_arena_receipts(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate pure-random, synthetic_gt_100m, and optional Step-2 natural receipts into summary dict."""
    pure_random_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    synthetic_runs: list[dict[str, Any]] = []
    natural_by_arm_and_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in receipts:
        ptype = str(rec.get("pool_type", ""))
        fam = _arch_family_of(rec)
        if ptype == "pure_random":
            pure_random_by_fam[fam].append(rec)
        elif ptype == "synthetic":
            synthetic_runs.append(rec)
        elif ptype == "natural":
            natural_by_arm_and_arch[_arch_arm_label(rec)].append(rec)

    # 1. Pure-Random Calibration Table (c_inf_per_p_total & E_mem per architecture family)
    supply_calibration: dict[str, dict[str, Any]] = {}
    for fam, pr_list in sorted(pure_random_by_fam.items()):
        c_infs: list[float] = []
        e_mems: list[float] = []
        r2s: list[float] = []
        per_scale: dict[str, dict[str, Any]] = {}
        for rec in pr_list:
            mspec = (rec.get("run_spec") or {}).get("model_spec") or {}
            sc_tier = str(mspec.get("scale_tier", "unknown"))
            hill = rec.get("hill_saturation_fit")
            if not isinstance(hill, dict):
                ms = rec.get("milestones") or []
                hill = fit_hill_saturation_curve(
                    [float(m["epoch"]) for m in ms],
                    [float(m.get("c_total_bpp", 0.0)) for m in ms],
                )
            c_v = float(hill.get("c_inf_per_p_total", 0.0))
            em_v = float(hill.get("e_mem_epochs", 0.0))
            r2_v = float(hill.get("hill_r2", 0.0))
            c_infs.append(c_v)
            e_mems.append(em_v)
            r2s.append(r2_v)
            per_scale[sc_tier] = {
                "run_id": rec.get("run_id"),
                "P_total": int((rec.get("parameter_counts") or {}).get("P_total", 0)),
                "P_active": int((rec.get("parameter_counts") or {}).get("P_active", 0)),
                **hill,
            }
        supply_calibration[fam] = {
            "arch_family": fam,
            "cohort": "isd_candidate" if fam in ISD_CANDIDATE_FAMILIES else "sota_gatekeeper",
            "n_pure_random_runs": len(pr_list),
            "c_inf_per_p_total": float(np.median(c_infs)) if c_infs else None,
            "E_mem_epochs": float(np.median(e_mems)) if e_mems else None,
            "median_hill_r2": float(np.median(r2s)) if r2s else None,
            "by_scale": per_scale,
        }

    # 2. Synthetic 100M Multimodal Arena Table (paired with c_inf & E_mem -> W = E_mem / E_gen)
    arena_entries: list[dict[str, Any]] = []
    for rec in sorted(synthetic_runs, key=lambda r: _arch_arm_label(r)):
        arm_label = _arch_arm_label(rec)
        fam = _arch_family_of(rec)
        rspec = rec.get("run_spec") or {}
        mspec = rspec.get("model_spec") or {}
        pcounts = rec.get("parameter_counts") or {}
        ms_list = rec.get("milestones") or []
        fin = rec.get("final_milestone") or (ms_list[-1] if ms_list else {})

        sup = supply_calibration.get(fam) or {}
        c_inf_val = sup.get("c_inf_per_p_total")
        e_mem_val = sup.get("E_mem_epochs")

        win_info = extract_e_gen_and_window(ms_list, e_mem_epochs=e_mem_val)
        e_gen_val = win_info["E_gen_epochs"]
        w_val = win_info["W_window"]

        # Best calibrated universal gain across trajectory & final values
        cal_ms = [m for m in ms_list if float(m.get("Delta_cal", 0.0)) <= 0.25] or ms_list
        best_univ_m = max(cal_ms, key=lambda m: float(m.get("delta_h_univ_cal", -1e9))) if cal_ms else fin

        entry: dict[str, Any] = {
            "run_id": str(rec.get("run_id", "")),
            "arch_label": arm_label,
            "arch_family": fam,
            "cohort": "isd_candidate" if fam in ISD_CANDIDATE_FAMILIES else "sota_gatekeeper",
            "scale_tier": str(mspec.get("scale_tier", "")),
            "objective": str(rspec.get("objective", "")),
            "P_total": int(pcounts.get("P_total", 0)),
            "P_active": int(pcounts.get("P_active", 0)),
            "P_trunk": int(pcounts.get("P_trunk", 0)),
            "P_sparse_or_embed": int(pcounts.get("P_sparse_or_embed", 0)),
            "c_inf_per_p_total": c_inf_val,
            "E_mem_epochs": e_mem_val,
            "E_gen_epochs": e_gen_val,
            "W_window": w_val,
            "delta_h_univ_cal": float(fin.get("delta_h_univ_cal", 0.0)),
            "peak_delta_h_univ_cal": float(best_univ_m.get("delta_h_univ_cal", 0.0)) if best_univ_m else 0.0,
            "delta_h_spec": float(fin.get("delta_h_spec", 0.0)),
            "delta_h_spec_cal": float(fin.get("delta_h_spec_cal", 0.0)),
            "delta_h_res": float(fin.get("delta_h_res", 0.0)),
            "b_ext_primary_cal": float(fin.get("b_ext_primary_cal", 0.0)),
            "b_ext_3d_cal": fin.get("b_ext_3d_cal"),
            "b_ext_vs_shuffled_3d": fin.get("b_ext_vs_shuffled_3d"),
            "b_ext_homolog_cal": fin.get("b_ext_homolog_cal"),
            "b_ext_vs_shuffled_homolog": fin.get("b_ext_vs_shuffled_homolog"),
            "b_ext_joint_cal": fin.get("b_ext_joint_cal"),
            "ddg_unseen": float(fin.get("ddg_unseen_spearman", 0.0)),
            "ddg_seen": float(fin.get("ddg_seen_spearman", 0.0)),
            "LR_P_at_L": float(fin.get("lr_contact_p_at_l", 0.0)),
            "LR_AUROC": float(fin.get("lr_contact_auroc", 0.5)),
            "zero_shot_P_at_L": float(fin.get("zero_shot_contact_p_at_l", 0.0)),
            "final_burial_r2": float(fin.get("final_burial_r2", 0.0)),
            "peak_burial_r2": float(fin.get("peak_burial_r2", 0.0)),
            "erasure_drop": float(fin.get("erasure_drop", 0.0)),
            "final_hop3_acc": float(fin.get("final_hop3_acc", 0.0)),
            "flow_r2": fin.get("flow_pairwise_dist_r2"),
            "flow_rmsd_angstrom": fin.get("flow_kabsch_rmsd_angstrom"),
            "Delta_cal": float(fin.get("Delta_cal", 0.0)),
            "Delta_cal_mdm": fin.get("Delta_cal_mdm"),
            "max_delta_cal_observed": float((rec.get("online_guardrail") or {}).get("max_delta_cal_observed", 0.0)),
            "guardrail_violated": bool((rec.get("online_guardrail") or {}).get("guardrail_violated", False)),
        }
        arena_entries.append(entry)

    # 3. Metric-by-metric rankings & ISD Candidate vs SOTA Gatekeeper comparison
    higher_is_better_metrics: tuple[str, ...] = (
        "c_inf_per_p_total",
        "W_window",
        "delta_h_univ_cal",
        "delta_h_spec",
        "b_ext_primary_cal",
        "ddg_unseen",
        "LR_P_at_L",
        "final_burial_r2",
        "flow_r2",
    )
    lower_is_better_metrics: tuple[str, ...] = (
        "erasure_drop",
        "Delta_cal",
    )

    rankings: dict[str, list[dict[str, Any]]] = {}
    isd_vs_sota_margins: dict[str, dict[str, Any]] = {}

    # Fallback to pure_random supply_calibration when c_inf rankings are requested without synthetic runs
    for m_key in higher_is_better_metrics + lower_is_better_metrics:
        higher = m_key in higher_is_better_metrics
        pool_rows = arena_entries
        if m_key == "c_inf_per_p_total" and not any(r.get(m_key) is not None for r in arena_entries):
            pool_rows = [
                {
                    "arch_label": fam,
                    "arch_family": fam,
                    "cohort": v["cohort"],
                    "c_inf_per_p_total": v["c_inf_per_p_total"],
                }
                for fam, v in supply_calibration.items()
                if v.get("c_inf_per_p_total") is not None
            ]

        valid_rows = [r for r in pool_rows if r.get(m_key) is not None]
        valid_rows.sort(
            key=lambda r: (-float(r[m_key]) if higher else float(r[m_key]), str(r["arch_label"]))
        )
        rankings[m_key] = [
            {
                "rank": idx + 1,
                "arch_label": r["arch_label"],
                "cohort": r["cohort"],
                "value": float(r[m_key]),
            }
            for idx, r in enumerate(valid_rows)
        ]

        isd_vals = [float(r[m_key]) for r in valid_rows if r["cohort"] == "isd_candidate"]
        sota_vals = [float(r[m_key]) for r in valid_rows if r["cohort"] == "sota_gatekeeper"]
        if isd_vals and sota_vals:
            best_isd = max(isd_vals) if higher else min(isd_vals)
            best_sota = max(sota_vals) if higher else min(sota_vals)
            margin = (best_isd - best_sota) if higher else (best_sota - best_isd)
            isd_vs_sota_margins[m_key] = {
                "direction": "higher_is_better" if higher else "lower_is_better",
                "best_isd_value": best_isd,
                "best_sota_value": best_sota,
                "isd_advantage_margin": margin,
                "isd_beats_all_sota": bool(margin > 0.0),
            }

    # Composite calibrated utility score for overall ranking across the Arena
    def _composite_arena_score(r: dict[str, Any]) -> float:
        guard_pen = -2.0 if r.get("guardrail_violated") else 0.0
        fl = float(r["flow_r2"]) if r.get("flow_r2") is not None else 0.0
        return (
            float(r.get("delta_h_univ_cal", 0.0))
            + float(r.get("delta_h_spec", 0.0))
            + 0.5 * float(r.get("b_ext_primary_cal", 0.0))
            + float(r.get("ddg_unseen", 0.0))
            + float(r.get("LR_P_at_L", 0.0))
            + float(r.get("final_burial_r2", 0.0))
            - float(r.get("erasure_drop", 0.0))
            + 0.5 * max(0.0, fl)
            - float(r.get("Delta_cal", 0.0))
            + guard_pen
        )

    overall_leaderboard = sorted(
        [
            {
                "arch_label": r["arch_label"],
                "arch_family": r["arch_family"],
                "cohort": r["cohort"],
                "composite_score": round(_composite_arena_score(r), 6),
                "delta_h_univ_cal": r["delta_h_univ_cal"],
                "delta_h_spec": r["delta_h_spec"],
                "b_ext_primary_cal": r["b_ext_primary_cal"],
                "ddg_unseen": r["ddg_unseen"],
                "LR_P_at_L": r["LR_P_at_L"],
                "final_burial_r2": r["final_burial_r2"],
                "erasure_drop": r["erasure_drop"],
                "flow_r2": r["flow_r2"],
                "Delta_cal": r["Delta_cal"],
            }
            for r in arena_entries
        ],
        key=lambda x: (-float(x["composite_score"]), str(x["arch_label"])),
    )
    for idx, row in enumerate(overall_leaderboard):
        row["rank"] = idx + 1

    # 4. Optional Step-2 Natural Pan-Modal Subset summary (`M in {500, 1000, 2000}`)
    step2_summary: dict[str, Any] = {}
    for arch_lbl, nat_recs in sorted(natural_by_arm_and_arch.items()):
        by_m_rows: list[dict[str, Any]] = []
        arms_detail: dict[str, Any] = {}
        for nrec in sorted(nat_recs, key=lambda r: str((r.get("run_spec") or {}).get("natural_arm_id", ""))):
            arm_id = str((nrec.get("run_spec") or {}).get("natural_arm_id", ""))
            fin_n = nrec.get("final_milestone") or ((nrec.get("milestones") or [{}])[-1])
            arms_detail[arm_id] = {
                "run_id": nrec.get("run_id"),
                "delta_h_univ_cal": fin_n.get("delta_h_univ_cal"),
                "delta_h_spec_cal": fin_n.get("delta_h_spec_cal"),
                "b_ext_primary_cal": fin_n.get("b_ext_primary_cal"),
                "ddg_unseen_spearman": fin_n.get("ddg_unseen_spearman"),
                "lr_contact_p_at_l": fin_n.get("lr_contact_p_at_l"),
                "final_burial_r2": fin_n.get("final_burial_r2"),
                "erasure_drop": fin_n.get("erasure_drop"),
                "flow_pairwise_dist_r2": fin_n.get("flow_pairwise_dist_r2"),
                "Delta_cal": fin_n.get("Delta_cal"),
            }
            if arm_id.upper().startswith("M") and arm_id[1:].isdigit():
                by_m_rows.append(
                    {
                        "m_superfamilies": int(arm_id[1:]),
                        "delta_h_univ_cal": float(fin_n.get("delta_h_univ_cal", 0.0)),
                        "delta_h_spec_cal": max(1e-6, float(fin_n.get("delta_h_spec_cal", 1e-6))),
                    }
                )
        extrap = None
        if len(by_m_rows) >= 2:
            extrap = fit_superfamily_demand_and_extrapolate(by_m_rows, m_full=57_285, n_bootstrap=200)
        step2_summary[arch_lbl] = {
            "arms": arms_detail,
            "superfamily_demand_extrapolation": extrap,
        }

    payload = {
        "schema": ARENA_SUMMARY_SCHEMA,
        "generated_utc": _now_utc(),
        "counts": {
            "n_total_receipts": len(receipts),
            "n_pure_random_receipts": sum(len(v) for v in pure_random_by_fam.values()),
            "n_synthetic_arena_receipts": len(synthetic_runs),
            "n_natural_subset_receipts": sum(len(v) for v in natural_by_arm_and_arch.values()),
            "expected_sota_families": list(SOTA_GATEKEEPER_FAMILIES),
            "expected_isd_families": list(ISD_CANDIDATE_FAMILIES),
        },
        "pure_random_supply_calibration": supply_calibration,
        "synthetic_arena_results": arena_entries,
        "overall_leaderboard": overall_leaderboard,
        "metric_rankings": rankings,
        "isd_vs_sota_head_to_head": isd_vs_sota_margins,
        "step2_natural_subsets": step2_summary,
    }
    assert_no_forbidden_infra_strings(payload, label="s3_5_step1_arena_summary")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarize Pan-Modal Architecture Arena Step-1 & Step-2 runs")
    p.add_argument("--output-dir", type=Path, required=True, help="Arena output root containing runs/")
    p.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Destination path (default: <output-dir>/s3_5_step1_arena_summary.json)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    runs_dir = out_dir / "runs"
    dest = Path(args.summary_json) if args.summary_json is not None else (out_dir / "s3_5_step1_arena_summary.json")

    receipts = load_verified_arena_receipts(runs_dir)
    summary = summarize_arena_receipts(receipts)
    atomic_write_json_with_sha256(dest, summary)
    print(
        f"[panmodal-arena] Summarized {len(receipts)} receipts into {dest} "
        f"(leaderboard entries={len(summary['overall_leaderboard'])})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
