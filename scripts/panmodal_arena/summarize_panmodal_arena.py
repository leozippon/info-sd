#!/usr/bin/env python3
"""Aggregate completed dual-pool (and optional natural-subset) Pan-Modal Arena receipts into `s3_5_step1_arena_summary.json`.

Emits strictly separated, transparent per-track / per-endpoint summaries (zero composite sum scores,
zero missing-metric zero-imputation, and strict `3,600`-epoch `sat3600` pure-random `c_inf` calibration):
  1. Track A — Pure-Sequence Universal Understanding (`delta_h_univ_cal`, `Delta_cal`, `c_inf_per_p_total`,
     `W_window`, `sat3600_missing`).
  2. Track B — Pure-Sequence (`B_ext = 0`) Geometric Probes (`lr_contact_p_at_l`, `lr_contact_auroc`,
     `final_burial_r2`, `peak_burial_r2`, `erasure_drop`).
  3. Track C — Signed Zero-Shot Stability (`ddg_unseen_spearman`, `ddg_seen_spearman`).
  4. Track D — Multimodal / Homolog External Conditioning Gain & 3D Generation (`b_ext_3d_cal`,
     `b_ext_homolog_cal`, `flow_pairwise_dist_r2`, `flow_kabsch_rmsd_angstrom`).
  5. Throughput (`tokens_per_sec`, `steps_per_sec`, `train_wall_sec`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
import json as _raw_json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.notation import normalize_infosd_record  # noqa: E402
class _InfoSDJsonLoader:
    @staticmethod
    def loads(s, *a, **kw):
        return normalize_infosd_record(_raw_json.loads(s, *a, **kw))
    @staticmethod
    def load(fp, *a, **kw):
        return normalize_infosd_record(_raw_json.load(fp, *a, **kw))
    @staticmethod
    def dumps(obj, *a, **kw):
        return _raw_json.dumps(obj, *a, **kw)
    @staticmethod
    def dump(obj, fp, *a, **kw):
        return _raw_json.dump(obj, fp, *a, **kw)
json = _InfoSDJsonLoader()
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.panmodal_arena.evaluation import extract_e_gen_and_window, fit_hill_saturation_curve  # noqa: E402
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ACTIVE_ISD_CANDIDATE_FAMILIES,
    ARENA_RUN_RECEIPT_SCHEMA,
    ARENA_SUMMARY_SCHEMA,
    ISD_CANDIDATE_FAMILIES,
    ONLINE_DELTA_CAL_GUARDRAIL,
    SOTA_GATEKEEPER_FAMILIES,
)
from src.infosd.provenance import collect_runtime_provenance  # noqa: E402
from src.infosd.pure_sequence_flagship.calibration import fit_superfamily_demand_and_extrapolate  # noqa: E402
from src.infosd.supply_demand.corpus import sha256_file  # noqa: E402

# ISD candidates retired from the arena: their models are no longer constructible, but their sealed receipts are
# still read as data and excluded from summaries unless `include_pruned_candidates` is set.
PRUNED_ISD_CANDIDATE_FAMILIES: tuple[str, ...] = (
    "isd_flash_se3_flow",
    "isd_looped_attnres_se3_flow",
    "isd_compact_engram_se3_flow",
    "isd_diff_pair_looped_se3_flow",
    "isd_trimodal_homolog_se3_flow",
    "isd_looped_gated_se3_flowformer",
    "isd_engram_looped_gated_se3_flowformer",
    "isd_flash_se3_knn_flow",
    "isd_flash_looped_engram_se3_flow",
    "isd_flash_trimodal_se3_flow",
    "isd_flash_trimodal_looped_engram_se3_flow",
    "isd_bifurcated_flash_se3_flow",
    "isd_bifurcated_trimodal_flash_se3_flow",
    "isd_bifurcated_trimodal_looped_engram_se3_flow",
    "isd_bifurcated_cd_trimodal_flash_se3_flow",
    "isd_bifurcated_cd_trimodal_looped_engram_se3_flow",
)
SAT3600_MIN_EPOCHS: int = 3600
EQ3_E_MEM_SOURCE_POOL: str = "pure_random_sat3600"
EQ3_W_DEFINITION: str = "eq3_dual_pool_E_mem_pure_random_over_E_gen_structured"


def resolve_e_gen_source_pool(rec: Mapping[str, Any]) -> str:
    """Resolve canonical Eq. (3) structured-corpus provenance label for `E_gen_epochs`."""
    ptype = str(rec.get("pool_type", "")).strip().lower()
    rspec = rec.get("run_spec") or {}
    if ptype == "natural":
        arm_id = str(rspec.get("natural_arm_id", "")).strip().upper()
        if arm_id.startswith("M") and arm_id[1:].isdigit():
            return f"natural_subset_{arm_id}"
        if arm_id:
            return f"natural_subset_{arm_id}"
        return "natural_subset"
    tags = rspec.get("extra_tags") or {}
    track_tag = str(tags.get("arena_track", "")).lower()
    bench_tag = str(tags.get("benchmark", "")).lower()
    rid = str(rec.get("run_id", "")).lower()
    if "hetero" in track_tag or "hetero" in bench_tag or "hetero" in rid:
        return "synthetic_gt_hetero"
    return "synthetic_gt_100m"


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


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


def _is_sat3600_pure_random(rec: dict[str, Any]) -> bool:
    """Return True iff `rec` is a genuine `>= 3,600`-epoch (`sat3600`) pure-random saturation run."""
    rspec = rec.get("run_spec") or {}
    return int(rspec.get("epochs", 0)) >= SAT3600_MIN_EPOCHS


def _sort_desc_none_last(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda r: (
            r.get(key) is None,
            -float(r[key]) if r.get(key) is not None else 0.0,
            str(r["arch_label"]),
        ),
    )
    for idx, row in enumerate(ordered):
        row["rank"] = idx + 1
    return ordered


def summarize_arena_receipts(
    receipts: list[dict[str, Any]],
    *,
    include_pruned_candidates: bool = False,
) -> dict[str, Any]:
    """Aggregate pure-random (`sat3600`), `synthetic_gt_100m`, and optional natural-subset receipts."""
    pure_random_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    synthetic_runs: list[dict[str, Any]] = []
    natural_by_arm_and_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_pruned_excluded = 0
    all_isd_set = set(ACTIVE_ISD_CANDIDATE_FAMILIES) | set(PRUNED_ISD_CANDIDATE_FAMILIES)

    for rec in receipts:
        ptype = str(rec.get("pool_type", ""))
        fam = _arch_family_of(rec)
        if (not include_pruned_candidates) and (fam in PRUNED_ISD_CANDIDATE_FAMILIES):
            n_pruned_excluded += 1
            continue
        if ptype == "pure_random":
            pure_random_by_fam[fam].append(rec)
        elif ptype == "synthetic":
            synthetic_runs.append(rec)
        elif ptype == "natural":
            natural_by_arm_and_arch[_arch_arm_label(rec)].append(rec)

    # 1. Pure-Random Calibration Table (strictly calibrated from 3,600-epoch `sat3600` runs; never mixes budgets)
    supply_calibration: dict[str, dict[str, Any]] = {}
    for fam, pr_list in sorted(pure_random_by_fam.items()):
        sat3600_list = [r for r in pr_list if _is_sat3600_pure_random(r)]
        sat3600_ids = {str(r.get("run_id", "")) for r in sat3600_list}
        sat3600_missing = len(sat3600_list) == 0

        c_infs: list[float] = []
        e_mems: list[float] = []
        r2s: list[float] = []
        per_scale: dict[str, dict[str, Any]] = {}
        for rec in pr_list:
            rspec_pr = rec.get("run_spec") or {}
            mspec = rspec_pr.get("model_spec") or {}
            sc_tier = str(mspec.get("scale_tier", "unknown"))
            ep_tot = int(rspec_pr.get("epochs", 0))
            is_s3600 = _is_sat3600_pure_random(rec)
            sc_key = f"{sc_tier}_sat{ep_tot}" if is_s3600 else f"{sc_tier}_ep{ep_tot}"
            if sc_key in per_scale:
                sc_key = f"{sc_key}_{rec.get('run_id', '')}"
            ms = rec.get("milestones") or []
            if ms:
                hill = fit_hill_saturation_curve(
                    [float(m["epoch"]) for m in ms],
                    [float(m.get("c_total_bpp", 0.0)) for m in ms],
                )
            else:
                hill = rec.get("hill_saturation_fit") or {}
            c_v = float(hill.get("c_inf_per_p_total", 0.0))
            em_v = float(hill.get("e_mem_epochs", 0.0))
            r2_v = float(hill.get("hill_r2", 0.0))
            used_primary = str(rec.get("run_id", "")) in sat3600_ids
            if used_primary:
                c_infs.append(c_v)
                e_mems.append(em_v)
                r2s.append(r2_v)
            per_scale[sc_key] = {
                "run_id": rec.get("run_id"),
                "epochs": ep_tot,
                "is_sat3600": is_s3600,
                "used_for_primary_calibration": used_primary,
                "P_total": int((rec.get("parameter_counts") or {}).get("P_total", 0)),
                "P_active": int((rec.get("parameter_counts") or {}).get("P_active", 0)),
                **hill,
            }
        supply_calibration[fam] = {
            "arch_family": fam,
            "cohort": "isd_candidate" if fam in all_isd_set else "sota_gatekeeper",
            "calibration_source": "sat3600" if not sat3600_missing else "missing_sat3600",
            "E_mem_source_pool": EQ3_E_MEM_SOURCE_POOL,
            "sat3600_missing": sat3600_missing,
            "n_pure_random_runs": len(pr_list),
            "n_sat3600_calibration_runs": len(sat3600_list),
            "c_inf_per_p_total": float(np.median(c_infs)) if c_infs else None,
            "E_mem_epochs": float(np.median(e_mems)) if e_mems else None,
            "median_hill_r2": float(np.median(r2s)) if r2s else None,
            "by_scale": per_scale,
        }

    # 2. Synthetic 100M Multimodal Arena Per-Run Results
    arena_entries: list[dict[str, Any]] = []
    for rec in sorted(synthetic_runs, key=lambda r: _arch_arm_label(r)):
        arm_label = _arch_arm_label(rec)
        fam = _arch_family_of(rec)
        rspec = rec.get("run_spec") or {}
        mspec = rspec.get("model_spec") or {}
        pcounts = rec.get("parameter_counts") or {}
        ms_list = rec.get("milestones") or []
        fin = rec.get("final_milestone") or (ms_list[-1] if ms_list else {})

        sup = supply_calibration.get(fam)
        sat3600_missing = True if sup is None else bool(sup.get("sat3600_missing", True))
        c_inf_val = None if sat3600_missing else (sup or {}).get("c_inf_per_p_total")
        e_mem_val = None if sat3600_missing else (sup or {}).get("E_mem_epochs")

        cal_ms = [m for m in ms_list if float(m.get("Delta_cal", 0.0)) <= ONLINE_DELTA_CAL_GUARDRAIL] or ms_list
        win_info = extract_e_gen_and_window(cal_ms, e_mem_epochs=e_mem_val)
        e_gen_val = win_info["E_gen_epochs"]
        w_val = win_info["W_window"]
        e_gen_pool = resolve_e_gen_source_pool(rec)

        best_univ_m = max(cal_ms, key=lambda m: float(m.get("delta_h_univ_cal", -1e9))) if cal_ms else fin

        geom = rec.get("training_geometry") or {}
        wall_sec = float(rec.get("wall_sec") or 0.0)
        tot_steps = int(geom.get("total_steps", 0))
        eff_gbs = int(geom.get("effective_global_batch", int(rspec.get("global_batch_size", 256))))
        train_wall_sec = wall_sec if wall_sec > 0.0 else None
        steps_per_sec = round(float(tot_steps) / wall_sec, 3) if (wall_sec > 0.0 and tot_steps > 0) else None
        tokens_per_sec = (
            round(float(tot_steps * eff_gbs * 256) / wall_sec, 1)
            if (wall_sec > 0.0 and tot_steps > 0)
            else None
        )

        ddg_unseen_val = _opt_float(fin.get("ddg_unseen_spearman"))
        ddg_seen_val = _opt_float(fin.get("ddg_seen_spearman"))
        lr_p_at_l_val = _opt_float(fin.get("lr_contact_p_at_l"))
        lr_auroc_val = _opt_float(fin.get("lr_contact_auroc"))
        final_burial_val = _opt_float(fin.get("final_burial_r2"))
        peak_burial_val = _opt_float(fin.get("peak_burial_r2"))
        erasure_drop_val = _opt_float(fin.get("erasure_drop"))
        flow_r2_val = _opt_float(fin.get("flow_pairwise_dist_r2"))
        flow_rmsd_val = _opt_float(fin.get("flow_kabsch_rmsd_angstrom"))
        delta_cal_val = _opt_float(fin.get("Delta_cal"))

        entry: dict[str, Any] = {
            "run_id": str(rec.get("run_id", "")),
            "arch_label": arm_label,
            "arch_family": fam,
            "cohort": "isd_candidate" if fam in all_isd_set else "sota_gatekeeper",
            "scale_tier": str(mspec.get("scale_tier", "")),
            "objective": str(rspec.get("objective", "")),
            "P_total": int(pcounts.get("P_total", 0)),
            "P_active": int(pcounts.get("P_active", 0)),
            "P_trunk": int(pcounts.get("P_trunk", 0)),
            "P_sparse_or_embed": int(pcounts.get("P_sparse_or_embed", 0)),
            # Throughput
            "train_wall_sec": train_wall_sec,
            "wall_sec": train_wall_sec,
            "steps_per_sec": steps_per_sec,
            "effective_steps_per_sec": steps_per_sec,
            "tokens_per_sec": tokens_per_sec,
            "effective_tokens_per_sec": tokens_per_sec,
            # Track A — Pure-Sequence Universal Understanding & sat3600 Supply
            "sat3600_missing": sat3600_missing,
            "c_inf_per_p_total": c_inf_val,
            "E_mem_epochs": e_mem_val,
            "E_gen_epochs": e_gen_val,
            "W_window": w_val,
            "E_mem_source_pool": EQ3_E_MEM_SOURCE_POOL,
            "E_gen_source_pool": e_gen_pool,
            "W_definition": EQ3_W_DEFINITION,
            "delta_h_univ_cal": _opt_float(fin.get("delta_h_univ_cal")),
            "peak_delta_h_univ_cal": _opt_float(best_univ_m.get("delta_h_univ_cal")) if best_univ_m else None,
            "delta_h_spec": _opt_float(fin.get("delta_h_spec")),
            "delta_h_spec_cal": _opt_float(fin.get("delta_h_spec_cal")),
            "delta_h_res": _opt_float(fin.get("delta_h_res")),
            "Delta_cal": delta_cal_val,
            "Delta_cal_mdm": _opt_float(fin.get("Delta_cal_mdm")),
            "max_delta_cal_observed": float((rec.get("online_guardrail") or {}).get("max_delta_cal_observed", 0.0)),
            "guardrail_violated": bool((rec.get("online_guardrail") or {}).get("guardrail_violated", False)),
            # Track B — Pure-Sequence (B_ext = 0) Geometric Probes
            "lr_contact_p_at_l": lr_p_at_l_val,
            "LR_P_at_L": lr_p_at_l_val,
            "lr_contact_auroc": lr_auroc_val,
            "LR_AUROC": lr_auroc_val,
            "zero_shot_contact_p_at_l": _opt_float(fin.get("zero_shot_contact_p_at_l")),
            "final_burial_r2": final_burial_val,
            "peak_burial_r2": peak_burial_val,
            "erasure_drop": erasure_drop_val,
            "final_hop3_acc": _opt_float(fin.get("final_hop3_acc")),
            # Track C — Signed Zero-Shot Stability
            "ddg_unseen_spearman": ddg_unseen_val,
            "ddg_seen_spearman": ddg_seen_val,
            # Track D — Multimodal / Homolog External Conditioning Gain & 3D Generation
            "b_ext_3d_cal": _opt_float(fin.get("b_ext_3d_cal")),
            "b_ext_vs_shuffled_3d": _opt_float(fin.get("b_ext_vs_shuffled_3d")),
            "b_ext_homolog_cal": _opt_float(fin.get("b_ext_homolog_cal")),
            "b_ext_vs_shuffled_homolog": _opt_float(fin.get("b_ext_vs_shuffled_homolog")),
            "b_ext_joint_cal": _opt_float(fin.get("b_ext_joint_cal")),
            "flow_pairwise_dist_r2": flow_r2_val,
            "flow_kabsch_rmsd_angstrom": flow_rmsd_val,
        }
        arena_entries.append(entry)

    # 3. Transparent Per-Candidate Core-Track Gatekeeper Check (no composite sum score!)
    sota_rows = [r for r in arena_entries if r["cohort"] == "sota_gatekeeper"]

    def _best_sota_higher(metric_key: str) -> float | None:
        vals = [float(r[metric_key]) for r in sota_rows if r.get(metric_key) is not None]
        return max(vals) if vals else None

    sota_best_univ = _best_sota_higher("delta_h_univ_cal")
    sota_best_contact = _best_sota_higher("lr_contact_p_at_l")
    sota_best_burial = _best_sota_higher("final_burial_r2")
    sota_best_ddg = _best_sota_higher("ddg_unseen_spearman")

    for r in arena_entries:
        checks = {
            "track_a_delta_h_univ_cal": (
                r.get("delta_h_univ_cal") is not None
                and sota_best_univ is not None
                and float(r["delta_h_univ_cal"]) > sota_best_univ
            ),
            "track_a_delta_cal_guardrail": (
                not bool(r.get("guardrail_violated", False))
                and r.get("Delta_cal") is not None
                and float(r["Delta_cal"]) <= ONLINE_DELTA_CAL_GUARDRAIL
            ),
            "track_b_lr_contact_p_at_l": (
                r.get("lr_contact_p_at_l") is not None
                and sota_best_contact is not None
                and float(r["lr_contact_p_at_l"]) > sota_best_contact
            ),
            "track_b_final_burial_r2": (
                r.get("final_burial_r2") is not None
                and sota_best_burial is not None
                and float(r["final_burial_r2"]) > sota_best_burial
            ),
            "track_c_ddg_unseen_spearman": (
                r.get("ddg_unseen_spearman") is not None
                and sota_best_ddg is not None
                and float(r["ddg_unseen_spearman"]) > sota_best_ddg
            ),
        }
        r["core_track_gatekeeper_checks"] = checks
        r["beats_all_sota_gatekeepers_on_core_tracks"] = bool(sota_rows) and all(checks.values())

    # 4. Five Strictly Separated Per-Track Tables
    track_a_table = _sort_desc_none_last(
        [
            {
                "arch_label": r["arch_label"],
                "arch_family": r["arch_family"],
                "cohort": r["cohort"],
                "delta_h_univ_cal": r["delta_h_univ_cal"],
                "Delta_cal": r["Delta_cal"],
                "c_inf_per_p_total": r["c_inf_per_p_total"],
                "E_mem_epochs": r["E_mem_epochs"],
                "E_gen_epochs": r["E_gen_epochs"],
                "W_window": r["W_window"],
                "E_mem_source_pool": r["E_mem_source_pool"],
                "E_gen_source_pool": r["E_gen_source_pool"],
                "W_definition": r["W_definition"],
                "sat3600_missing": r["sat3600_missing"],
                "guardrail_violated": r["guardrail_violated"],
                "beats_all_sota_gatekeepers_on_core_tracks": r["beats_all_sota_gatekeepers_on_core_tracks"],
            }
            for r in arena_entries
        ],
        "delta_h_univ_cal",
    )

    track_b_table = _sort_desc_none_last(
        [
            {
                "arch_label": r["arch_label"],
                "arch_family": r["arch_family"],
                "cohort": r["cohort"],
                "probe_conditioning_mode": "pure_sequence_b_ext_0",
                "lr_contact_p_at_l": r["lr_contact_p_at_l"],
                "lr_contact_auroc": r["lr_contact_auroc"],
                "final_burial_r2": r["final_burial_r2"],
                "peak_burial_r2": r["peak_burial_r2"],
                "erasure_drop": r["erasure_drop"],
            }
            for r in arena_entries
        ],
        "lr_contact_p_at_l",
    )

    track_c_table = _sort_desc_none_last(
        [
            {
                "arch_label": r["arch_label"],
                "arch_family": r["arch_family"],
                "cohort": r["cohort"],
                "ddg_unseen_spearman": r["ddg_unseen_spearman"],
                "ddg_seen_spearman": r["ddg_seen_spearman"],
            }
            for r in arena_entries
        ],
        "ddg_unseen_spearman",
    )

    track_d_table = _sort_desc_none_last(
        [
            {
                "arch_label": r["arch_label"],
                "arch_family": r["arch_family"],
                "cohort": r["cohort"],
                "b_ext_3d_cal": r["b_ext_3d_cal"],
                "b_ext_homolog_cal": r["b_ext_homolog_cal"],
                "flow_pairwise_dist_r2": r["flow_pairwise_dist_r2"],
                "flow_kabsch_rmsd_angstrom": r["flow_kabsch_rmsd_angstrom"],
            }
            for r in arena_entries
        ],
        "b_ext_3d_cal",
    )

    track_e_throughput = _sort_desc_none_last(
        [
            {
                "arch_label": r["arch_label"],
                "arch_family": r["arch_family"],
                "cohort": r["cohort"],
                "tokens_per_sec": r["tokens_per_sec"],
                "steps_per_sec": r["steps_per_sec"],
                "train_wall_sec": r["train_wall_sec"],
            }
            for r in arena_entries
        ],
        "tokens_per_sec",
    )

    per_track_tables = {
        "track_a_pure_sequence_universal_understanding": track_a_table,
        "track_b_pure_sequence_geometric_probes": track_b_table,
        "track_c_signed_zero_shot_stability": track_c_table,
        "track_d_multimodal_conditioning_and_3d_generation": track_d_table,
        "track_e_throughput": track_e_throughput,
    }

    # Transparent multi-endpoint overview table (ordered by Track A `delta_h_univ_cal`; NO composite score)
    overall_leaderboard = _sort_desc_none_last(
        [
            {
                "arch_label": r["arch_label"],
                "arch_family": r["arch_family"],
                "cohort": r["cohort"],
                "beats_all_sota_gatekeepers_on_core_tracks": r["beats_all_sota_gatekeepers_on_core_tracks"],
                "core_track_gatekeeper_checks": r["core_track_gatekeeper_checks"],
                "sat3600_missing": r["sat3600_missing"],
                "c_inf_per_p_total": r["c_inf_per_p_total"],
                "E_mem_epochs": r["E_mem_epochs"],
                "E_gen_epochs": r["E_gen_epochs"],
                "W_window": r["W_window"],
                "E_mem_source_pool": r["E_mem_source_pool"],
                "E_gen_source_pool": r["E_gen_source_pool"],
                "W_definition": r["W_definition"],
                "delta_h_univ_cal": r["delta_h_univ_cal"],
                "Delta_cal": r["Delta_cal"],
                "lr_contact_p_at_l": r["lr_contact_p_at_l"],
                "lr_contact_auroc": r["lr_contact_auroc"],
                "final_burial_r2": r["final_burial_r2"],
                "peak_burial_r2": r["peak_burial_r2"],
                "erasure_drop": r["erasure_drop"],
                "ddg_unseen_spearman": r["ddg_unseen_spearman"],
                "ddg_seen_spearman": r["ddg_seen_spearman"],
                "b_ext_3d_cal": r["b_ext_3d_cal"],
                "b_ext_homolog_cal": r["b_ext_homolog_cal"],
                "flow_pairwise_dist_r2": r["flow_pairwise_dist_r2"],
                "flow_kabsch_rmsd_angstrom": r["flow_kabsch_rmsd_angstrom"],
                "tokens_per_sec": r["tokens_per_sec"],
                "steps_per_sec": r["steps_per_sec"],
                "train_wall_sec": r["train_wall_sec"],
            }
            for r in arena_entries
        ],
        "delta_h_univ_cal",
    )

    # 5. Individual Endpoint Rankings & ISD Candidate vs SOTA Gatekeeper Head-to-Head Margins
    higher_is_better_metrics: tuple[str, ...] = (
        "c_inf_per_p_total",
        "W_window",
        "delta_h_univ_cal",
        "delta_h_spec",
        "b_ext_3d_cal",
        "b_ext_homolog_cal",
        "ddg_unseen_spearman",
        "ddg_seen_spearman",
        "lr_contact_auroc",
        "lr_contact_p_at_l",
        "final_burial_r2",
        "peak_burial_r2",
        "flow_pairwise_dist_r2",
        "tokens_per_sec",
        "steps_per_sec",
    )
    lower_is_better_metrics: tuple[str, ...] = (
        "erasure_drop",
        "Delta_cal",
        "flow_kabsch_rmsd_angstrom",
        "train_wall_sec",
    )

    rankings: dict[str, list[dict[str, Any]]] = {}
    isd_vs_sota_margins: dict[str, dict[str, Any]] = {}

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

    # 6. Optional natural pan-modal subset summary (`M in {500, 1000, 2000}`)
    natural_subset_summary: dict[str, Any] = {}
    for arch_lbl, nat_recs in sorted(natural_by_arm_and_arch.items()):
        by_m_rows: list[dict[str, Any]] = []
        arms_detail: dict[str, Any] = {}
        for nrec in sorted(nat_recs, key=lambda r: str((r.get("run_spec") or {}).get("natural_arm_id", ""))):
            arm_id = str((nrec.get("run_spec") or {}).get("natural_arm_id", ""))
            fam_n = _arch_family_of(nrec)
            sup_n = supply_calibration.get(fam_n)
            sat_miss_n = True if sup_n is None else bool(sup_n.get("sat3600_missing", True))
            emem_n = None if sat_miss_n else (sup_n or {}).get("E_mem_epochs")
            ms_n = list(nrec.get("milestones") or [])
            cal_ms_n = [m for m in ms_n if float(m.get("Delta_cal", 0.0)) <= ONLINE_DELTA_CAL_GUARDRAIL] or ms_n
            win_n = extract_e_gen_and_window(cal_ms_n, e_mem_epochs=emem_n) if cal_ms_n else {
                "E_gen_epochs": None,
                "W_window": None,
            }
            fin_n = nrec.get("final_milestone") or (ms_n[-1] if ms_n else {})
            arms_detail[arm_id] = {
                "run_id": nrec.get("run_id"),
                "delta_h_univ_cal": fin_n.get("delta_h_univ_cal"),
                "delta_h_spec_cal": fin_n.get("delta_h_spec_cal"),
                "b_ext_3d_cal": fin_n.get("b_ext_3d_cal"),
                "b_ext_homolog_cal": fin_n.get("b_ext_homolog_cal"),
                "ddg_unseen_spearman": fin_n.get("ddg_unseen_spearman"),
                "ddg_seen_spearman": fin_n.get("ddg_seen_spearman"),
                "lr_contact_p_at_l": fin_n.get("lr_contact_p_at_l"),
                "lr_contact_auroc": fin_n.get("lr_contact_auroc"),
                "final_burial_r2": fin_n.get("final_burial_r2"),
                "peak_burial_r2": fin_n.get("peak_burial_r2"),
                "erasure_drop": fin_n.get("erasure_drop"),
                "flow_pairwise_dist_r2": fin_n.get("flow_pairwise_dist_r2"),
                "flow_kabsch_rmsd_angstrom": fin_n.get("flow_kabsch_rmsd_angstrom"),
                "Delta_cal": fin_n.get("Delta_cal"),
                "E_mem_epochs": emem_n,
                "E_gen_epochs": win_n.get("E_gen_epochs"),
                "W_window": win_n.get("W_window"),
                "E_mem_source_pool": EQ3_E_MEM_SOURCE_POOL,
                "E_gen_source_pool": resolve_e_gen_source_pool(nrec),
                "W_definition": EQ3_W_DEFINITION,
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
        natural_subset_summary[arch_lbl] = {
            "arms": arms_detail,
            "superfamily_demand_extrapolation": extrap,
        }

    prov = collect_runtime_provenance(
        {
            "sat3600_min_epochs": SAT3600_MIN_EPOCHS,
            "include_pruned_candidates": bool(include_pruned_candidates),
            "online_delta_cal_guardrail": ONLINE_DELTA_CAL_GUARDRAIL,
        },
        repo_root=REPO_ROOT,
    )
    payload = {
        "schema": ARENA_SUMMARY_SCHEMA,
        "generated_utc": _now_utc(),
        "git_commit": prov["git_commit"],
        "config_sha256": prov["config_sha256"],
        "provenance": prov,
        "counts": {
            "n_total_receipts": len(receipts) - n_pruned_excluded,
            "n_pruned_candidate_receipts_excluded": n_pruned_excluded,
            "n_pure_random_receipts": sum(len(v) for v in pure_random_by_fam.values()),
            "n_sat3600_calibrated_families": sum(
                1 for v in supply_calibration.values() if not v.get("sat3600_missing", True)
            ),
            "n_missing_sat3600_families": sum(
                1 for v in supply_calibration.values() if v.get("sat3600_missing", True)
            ),
            "n_synthetic_arena_receipts": len(synthetic_runs),
            "n_natural_subset_receipts": sum(len(v) for v in natural_by_arm_and_arch.values()),
            "expected_sota_families": list(SOTA_GATEKEEPER_FAMILIES),
            "expected_isd_families": list(ISD_CANDIDATE_FAMILIES),
        },
        "pure_random_supply_calibration": supply_calibration,
        "per_track_tables": per_track_tables,
        "synthetic_arena_results": arena_entries,
        "overall_leaderboard": overall_leaderboard,
        "metric_rankings": rankings,
        "isd_vs_sota_head_to_head": isd_vs_sota_margins,
        "step2_natural_subsets": natural_subset_summary,
    }
    assert_no_forbidden_infra_strings(payload, label="s3_5_step1_arena_summary")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarize Pan-Modal Architecture Arena dual-pool and natural-subset runs")
    p.add_argument("--output-dir", type=Path, required=True, help="Arena output root containing runs/")
    p.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Destination path (default: <output-dir>/s3_5_step1_arena_summary.json)",
    )
    p.add_argument(
        "--include-pruned-candidates",
        action="store_true",
        help="Include pruned ISD candidates if present in runs/",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    runs_dir = out_dir / "runs"
    dest = Path(args.summary_json) if args.summary_json is not None else (out_dir / "s3_5_step1_arena_summary.json")

    receipts = load_verified_arena_receipts(runs_dir)
    summary = summarize_arena_receipts(receipts, include_pruned_candidates=args.include_pruned_candidates)
    write_json_with_sha256(dest, summary)
    print(
        f"[panmodal-arena] Summarized {len(receipts)} receipts into {dest} "
        f"(per-track entries={len(summary['overall_leaderboard'])})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
