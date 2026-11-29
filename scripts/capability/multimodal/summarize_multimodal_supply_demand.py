#!/usr/bin/env python3
"""Summarize Multimodal 3D supply-demand runs (pure_seq vs struct_cond vs joint_to_seq) into compact JSON + .sha256."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.memory_theory.io_utils import write_json_with_sha256
from src.capability.supply_demand.analysis import _canonical_objective, _safe_float
from src.capability.supply_demand.spec import assert_no_forbidden_infra_strings

SCHEMA_VERSION = "multimodal_supply_demand_phase2_summary_v1"
SCALE_ORDER = ("0.5m", "2m", "8m", "35m", "150m")
MODE_ORDER = ("pure_seq", "struct_cond", "joint_to_seq")
OBJ_ORDER = ("ar", "mlm_15", "oa_uniform")


def _round_opt(v: float | None, ndigits: int = 5) -> float | None:
    return round(float(v), ndigits) if v is not None and math.isfinite(float(v)) else None


def _extract_mm_milestone(m: Mapping[str, Any]) -> dict[str, Any]:
    tt_all = m.get("three_tier_bits") or {}
    tt = tt_all.get("native") or {}
    tcal = tt_all.get("temperature_calibration") or {}
    bext = tt_all.get("b_ext_diagnostics") or {}
    ms = m.get("megascale") or {}
    ms_bs = ms.get("by_stratum") or {}
    pg = m.get("proteingym_milestone") or {}
    ct = m.get("contacts") or {}
    ct_lr = ct.get("long_range_sep_ge_24") or {}
    s2s = m.get("seq_to_struct_readout") or {}
    s2s_lr = s2s.get("contact_head_long_range_sep_ge_24") or {}

    h_uf = _safe_float(tt.get("H_unseen_fold"))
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
    dcal_raw = (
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
    # Strictly NEVER substitute max(0, H_uf - LOG2_20) for missing Eq. (3b) Delta_cal.
    dcal = _safe_float(dcal_raw)

    # Extract within-model b_ext(Z) diagnostics cleanly across struct_cond & joint_to_seq schemas:
    #   b_ext_vs_empty    = H(S | Z=empty)    - H(S | Z=real)
    #   b_ext_vs_shuffled = H(S | Z=shuffled) - H(S | Z=real)
    b_ext_vs_empty_raw = _safe_float(
        bext.get("b_ext_vs_empty_bits_per_res")
        if bext.get("b_ext_vs_empty_bits_per_res") is not None
        else bext.get("b_ext_conditional_gain_bits_per_res")
    )
    if b_ext_vs_empty_raw is None:
        h_empty = _safe_float(bext.get("H_unseen_fold_Z_empty"))
        h_real = _safe_float(
            bext.get("H_unseen_fold_Z_true")
            if bext.get("H_unseen_fold_Z_true") is not None
            else bext.get("H_unseen_fold_Z_true_diagnostic")
        )
        if h_empty is not None and h_real is not None:
            b_ext_vs_empty_raw = float(h_empty - h_real)

    b_ext_vs_empty_cal = _safe_float(
        bext.get("b_ext_vs_empty_cal_bits_per_res")
        if bext.get("b_ext_vs_empty_cal_bits_per_res") is not None
        else bext.get("b_ext_conditional_gain_cal_bits_per_res")
    )
    if b_ext_vs_empty_cal is None:
        h_empty_c = _safe_float(bext.get("H_unseen_fold_Z_empty_cal"))
        h_real_c = _safe_float(
            bext.get("H_unseen_fold_Z_true_cal")
            if bext.get("H_unseen_fold_Z_true_cal") is not None
            else bext.get("H_unseen_fold_Z_true_diagnostic_cal")
        )
        if h_empty_c is not None and h_real_c is not None:
            b_ext_vs_empty_cal = float(h_empty_c - h_real_c)

    b_ext_vs_shuffled_raw = _safe_float(bext.get("b_ext_vs_shuffled_bits_per_res"))
    if b_ext_vs_shuffled_raw is None:
        h_shuf = _safe_float(bext.get("H_unseen_fold_Z_shuffled"))
        h_real = _safe_float(bext.get("H_unseen_fold_Z_true"))
        if h_shuf is not None and h_real is not None:
            b_ext_vs_shuffled_raw = float(h_shuf - h_real)

    b_ext_vs_shuffled_cal = _safe_float(bext.get("b_ext_vs_shuffled_cal_bits_per_res"))
    if b_ext_vs_shuffled_cal is None:
        h_shuf_c = _safe_float(bext.get("H_unseen_fold_Z_shuffled_cal"))
        h_real_c = _safe_float(bext.get("H_unseen_fold_Z_true_cal"))
        if h_shuf_c is not None and h_real_c is not None:
            b_ext_vs_shuffled_cal = float(h_shuf_c - h_real_c)

    return {
        "epoch": int(m.get("epoch", 0)),
        "global_step": int(m.get("global_step", 0)),
        "tokens_seen": int(m.get("tokens_seen", 0)),
        "H_train": _round_opt(_safe_float(tt.get("H_train"))),
        "H_unseen_homolog": _round_opt(_safe_float(tt.get("H_unseen_homolog"))),
        "H_unseen_fold": _round_opt(h_uf),
        "H_unseen_fold_cal": _round_opt(h_uf_cal),
        "Delta_cal": _round_opt(dcal),
        "delta_h_univ": _round_opt(_safe_float(tt.get("delta_h_univ"))),
        "delta_h_spec": _round_opt(_safe_float(tt.get("delta_h_spec"))),
        "delta_h_res": _round_opt(_safe_float(tt.get("delta_h_res"))),
        "b_ext_vs_empty_raw": _round_opt(b_ext_vs_empty_raw),
        "b_ext_vs_empty_cal": _round_opt(b_ext_vs_empty_cal),
        "b_ext_vs_shuffled_raw": _round_opt(b_ext_vs_shuffled_raw),
        "b_ext_vs_shuffled_cal": _round_opt(b_ext_vs_shuffled_cal),
        "megascale_overall": _round_opt(_safe_float(ms.get("overall_spearman_mean"))),
        "megascale_unseen_fold": _round_opt(_safe_float((ms_bs.get("unseen_fold_natural") or {}).get("spearman_mean"))),
        "megascale_de_novo": _round_opt(_safe_float((ms_bs.get("de_novo_design") or {}).get("spearman_mean"))),
        "proteingym_assay": _round_opt(_safe_float(pg.get("assay_mean_spearman"))),
        "contacts_lr_auroc": _round_opt(_safe_float(ct_lr.get("auroc"))),
        "contacts_lr_p_at_L": _round_opt(_safe_float(ct_lr.get("p_at_L"))),
        "seq2struct_3di_acc": _round_opt(_safe_float(s2s.get("three_di_accuracy"))),
        "seq2struct_3di_xent_bpr": _round_opt(_safe_float(s2s.get("three_di_xent_bits_per_res"))),
        "seq2struct_contact_lr_auroc": _round_opt(_safe_float(s2s_lr.get("auroc"))),
    }


def _peak_of(traj: Sequence[Mapping[str, Any]], key: str, *, minimize: bool = False) -> dict[str, Any]:
    pts = [p for p in traj if p.get(key) is not None and int(p["epoch"]) > 0]
    if not pts:
        return {"epoch": None, "value": None}
    best = min(pts, key=lambda p: float(p[key])) if minimize else max(pts, key=lambda p: float(p[key]))
    return {"epoch": int(best["epoch"]), "value": float(best[key])}


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 5)


def _extract_filtered_external_eval(doc: Mapping[str, Any]) -> dict[str, Any] | None:
    ext = doc.get("external_downstream_filtered_eval")
    if not isinstance(ext, Mapping):
        return None
    ms = ext.get("megascale") or {}
    ms_bs = ms.get("by_stratum") or {}
    pg = ext.get("proteingym_milestone") or ext.get("proteingym") or {}
    return {
        "checkpoint_epoch": ext.get("checkpoint_epoch"),
        "megascale_n_domains": ms.get("n_domains"),
        "megascale_overall": _round_opt(_safe_float(ms.get("overall_spearman_mean"))),
        "megascale_unseen_fold": _round_opt(_safe_float((ms_bs.get("unseen_fold_natural") or {}).get("spearman_mean"))),
        "megascale_de_novo": _round_opt(_safe_float((ms_bs.get("de_novo_design") or {}).get("spearman_mean"))),
        "proteingym_n_assays": pg.get("n_assays"),
        "proteingym_assay": _round_opt(_safe_float(pg.get("assay_mean_spearman"))),
    }


def _extract_rescore_record(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact decontaminated checkpoint rescore metrics (internal + filtered external)."""
    tt_all = doc.get("three_tier_bits") or {}
    tt = tt_all.get("native") or {}
    tcal = tt_all.get("temperature_calibration") or {}
    bext = tt_all.get("b_ext_diagnostics") or {}
    ms = doc.get("megascale") or {}
    ms_bs = ms.get("by_stratum") or {}
    pg = doc.get("proteingym") or {}
    ct = doc.get("contacts") or {}
    ct_lr = ct.get("long_range_sep_ge_24") or {}
    s2s = doc.get("seq_to_struct_readout") or {}
    otb = doc.get("output_track_bits") or {}
    otb_dec = otb.get("decomposition") or {}

    h_uf = _safe_float(tt.get("H_unseen_fold"))
    h_uf_cal = _safe_float(
        tt.get("H_unseen_fold_cal")
        if tt.get("H_unseen_fold_cal") is not None
        else tcal.get("calibrated_bits_per_tok")
    )
    # Strictly NEVER substitute a proxy when Eq. (3b) Delta_cal is absent.
    dcal = _safe_float(
        tt.get("Delta_cal")
        if tt.get("Delta_cal") is not None
        else (
            tcal.get("Delta_cal")
            if tcal.get("Delta_cal") is not None
            else tcal.get("calibration_excess_bits")
        )
    )
    b_emp_raw = _safe_float(
        bext.get("b_ext_vs_empty_bits_per_res")
        if bext.get("b_ext_vs_empty_bits_per_res") is not None
        else bext.get("b_ext_conditional_gain_bits_per_res")
    )
    b_emp_cal = _safe_float(
        bext.get("b_ext_vs_empty_cal_bits_per_res")
        if bext.get("b_ext_vs_empty_cal_bits_per_res") is not None
        else bext.get("b_ext_conditional_gain_cal_bits_per_res")
    )
    b_shuf_raw = _safe_float(bext.get("b_ext_vs_shuffled_bits_per_res"))
    b_shuf_cal = _safe_float(bext.get("b_ext_vs_shuffled_cal_bits_per_res"))

    rec: dict[str, Any] = {
        "checkpoint_epoch": int(doc.get("epoch", 0)),
        "internal_scope": str(tt_all.get("benchmark_scope") or "internal_foldseek_unseen_fold"),
        "H_train": _round_opt(_safe_float(tt.get("H_train"))),
        "H_unseen_homolog": _round_opt(_safe_float(tt.get("H_unseen_homolog"))),
        "H_unseen_fold": _round_opt(h_uf),
        "H_unseen_fold_cal": _round_opt(h_uf_cal),
        "Delta_cal": _round_opt(dcal),
        "delta_h_univ": _round_opt(_safe_float(tt.get("delta_h_univ"))),
        "delta_h_spec": _round_opt(_safe_float(tt.get("delta_h_spec"))),
        "delta_h_res": _round_opt(_safe_float(tt.get("delta_h_res"))),
        "b_ext_vs_empty_raw": _round_opt(b_emp_raw),
        "b_ext_vs_empty_cal": _round_opt(b_emp_cal),
        "b_ext_vs_shuffled_raw": _round_opt(b_shuf_raw),
        "b_ext_vs_shuffled_cal": _round_opt(b_shuf_cal),
        "external_scope": str(ms.get("benchmark_scope") or "external_downstream_filtered"),
        "megascale_n_domains": ms.get("n_domains"),
        "megascale_overall": _round_opt(_safe_float(ms.get("overall_spearman_mean"))),
        "megascale_unseen_fold": _round_opt(_safe_float((ms_bs.get("unseen_fold_natural") or {}).get("spearman_mean"))),
        "megascale_de_novo": _round_opt(_safe_float((ms_bs.get("de_novo_design") or {}).get("spearman_mean"))),
        "proteingym_n_assays": pg.get("n_assays"),
        "proteingym_assay": _round_opt(_safe_float(pg.get("assay_mean_spearman"))),
    }
    if ct_lr:
        rec["contacts_lr_auroc"] = _round_opt(_safe_float(ct_lr.get("auroc")))
        rec["contacts_lr_p_at_L"] = _round_opt(_safe_float(ct_lr.get("p_at_L")))
    if s2s:
        rec["seq2struct_3di_acc"] = _round_opt(_safe_float(s2s.get("three_di_accuracy")))
    if otb_dec:
        rec["delta_h_univ_X_given_S"] = _round_opt(_safe_float(otb_dec.get("delta_h_univ_X_given_S")))
        rec["delta_h_univ_X_given_S_cal"] = _round_opt(_safe_float(otb_dec.get("delta_h_univ_X_given_S_cal")))
        rec["Delta_cal_X_given_S"] = _round_opt(_safe_float(otb_dec.get("Delta_cal_unseen_fold_X_given_S")))
    return rec


def merge_clean_rescore_into_summary(
    report: Mapping[str, Any],
    rescore_dir: Path,
) -> dict[str, Any]:
    """Integrate decontaminated checkpoint rescores into a multimodal summary without touching raw run files."""
    files = sorted(
        f
        for f in rescore_dir.glob("rescore_*.json")
        if f.name != "rescore_summary.json" and not f.name.endswith(".sha256")
    )
    if not files:
        raise FileNotFoundError(f"No rescore_*.json files found in {rescore_dir}")

    merged: dict[str, Any] = json.loads(json.dumps(report))
    rescore_by_run: dict[str, dict[str, Any]] = {}
    rescore_by_cell: dict[tuple[str, str, str], dict[str, Any]] = {}

    for rf in files:
        doc = json.loads(rf.read_text(encoding="utf-8"))
        run_id = str(doc.get("run_id") or rf.stem.removeprefix("rescore_"))
        mode = str(doc.get("mode") or "")
        obj = _canonical_objective(str(doc.get("objective") or ""))
        scale = str(doc.get("scale_id") or "")
        rec = _extract_rescore_record(doc)
        rescore_by_run[run_id] = rec
        rescore_by_cell[(scale, obj, mode)] = {"run_id": run_id, **rec}

    runs_list = list(merged.get("runs") or [])
    by_run_id = {str(r.get("run_id")): r for r in runs_list}
    for run_id, rec in rescore_by_run.items():
        if run_id in by_run_id:
            by_run_id[run_id]["external_downstream_filtered_final"] = rec

    paired_sc_clean: list[dict[str, Any]] = []
    paired_j2s_clean: list[dict[str, Any]] = []
    for sc in SCALE_ORDER:
        for obj in OBJ_ORDER:
            base = rescore_by_cell.get((sc, obj, "pure_seq"))
            if base is None:
                continue
            for target_mode, sink in (("struct_cond", paired_sc_clean), ("joint_to_seq", paired_j2s_clean)):
                other = rescore_by_cell.get((sc, obj, target_mode))
                if other is None:
                    continue
                sink.append(
                    {
                        "scale_id": sc,
                        "objective": obj,
                        "epoch": other["checkpoint_epoch"],
                        "b_ext_paired_raw": _delta(base.get("H_unseen_fold"), other.get("H_unseen_fold")),
                        "b_ext_paired_cal": _delta(base.get("H_unseen_fold_cal"), other.get("H_unseen_fold_cal")),
                        "b_ext_vs_empty_raw": other.get("b_ext_vs_empty_raw"),
                        "b_ext_vs_empty_cal": other.get("b_ext_vs_empty_cal"),
                        "b_ext_vs_shuffled_raw": other.get("b_ext_vs_shuffled_raw"),
                        "b_ext_vs_shuffled_cal": other.get("b_ext_vs_shuffled_cal"),
                        "Delta_cal_pure_seq": base.get("Delta_cal"),
                        "Delta_cal_other": other.get("Delta_cal"),
                        "delta_Delta_cal": _delta(other.get("Delta_cal"), base.get("Delta_cal")),
                        "megascale_overall_pure_seq": base.get("megascale_overall"),
                        "megascale_overall_other": other.get("megascale_overall"),
                        "delta_megascale_overall": _delta(other.get("megascale_overall"), base.get("megascale_overall")),
                        "megascale_unseen_fold_pure_seq": base.get("megascale_unseen_fold"),
                        "megascale_unseen_fold_other": other.get("megascale_unseen_fold"),
                        "delta_megascale_unseen_fold": _delta(
                            other.get("megascale_unseen_fold"), base.get("megascale_unseen_fold")
                        ),
                        "proteingym_assay_pure_seq": base.get("proteingym_assay"),
                        "proteingym_assay_other": other.get("proteingym_assay"),
                        "delta_proteingym_assay": _delta(other.get("proteingym_assay"), base.get("proteingym_assay")),
                    }
                )

    ext_meta = dict(merged.get("external_downstream_filtered") or {})
    ext_meta["n_runs_with_filtered_final_rescore"] = sum(
        1 for r in runs_list if r.get("external_downstream_filtered_final") is not None
    )
    ext_meta["clean_rescore_checkpoints_ingested"] = len(rescore_by_run)
    merged["external_downstream_filtered"] = ext_meta
    merged["clean_rescore_e200"] = {
        "n_checkpoints": len(rescore_by_run),
        "internal_scope": "internal_foldseek_unseen_fold",
        "external_scope": "external_downstream_filtered",
        "megascale_n_domains": 207,
        "proteingym_n_assays": 20,
        "b_ext_coverage": {
            "struct_cond_total": sum(1 for (_, _, m) in rescore_by_cell if m == "struct_cond"),
            "struct_cond_vs_empty_non_null": sum(
                1 for (_, _, m), v in rescore_by_cell.items() if m == "struct_cond" and v.get("b_ext_vs_empty_raw") is not None
            ),
            "struct_cond_vs_shuffled_non_null": sum(
                1 for (_, _, m), v in rescore_by_cell.items() if m == "struct_cond" and v.get("b_ext_vs_shuffled_raw") is not None
            ),
            "joint_to_seq_total": sum(1 for (_, _, m) in rescore_by_cell if m == "joint_to_seq"),
            "joint_to_seq_vs_empty_non_null": sum(
                1 for (_, _, m), v in rescore_by_cell.items() if m == "joint_to_seq" and v.get("b_ext_vs_empty_raw") is not None
            ),
        },
        "paired_struct_cond_vs_pure_seq": paired_sc_clean,
        "paired_joint_to_seq_vs_pure_seq": paired_j2s_clean,
    }
    merged["generated_utc"] = datetime.now(timezone.utc).isoformat()
    assert_no_forbidden_infra_strings(merged, label="multimodal_supply_demand_summary")
    return merged


def summarize_multimodal_suite(
    runs_dir: Path,
    *,
    bundle_manifest_path: Path | None = None,
    rescore_dir: Path | None = None,
) -> dict[str, Any]:
    rdir = runs_dir / "runs" if (runs_dir / "runs").is_dir() else runs_dir
    files = sorted(f for f in rdir.glob("*.json") if not f.name.endswith(".sha256"))
    if not files:
        raise FileNotFoundError(f"No multimodal run JSONs found in {rdir}")

    runs_out: list[dict[str, Any]] = []
    by_cell: dict[tuple[str, str, str], dict[str, Any]] = {}
    b_ext_cov = {
        "total_milestones": 0,
        "struct_cond_milestones": 0,
        "struct_cond_b_ext_vs_empty_raw_non_null": 0,
        "struct_cond_b_ext_vs_empty_cal_non_null": 0,
        "struct_cond_b_ext_vs_shuffled_raw_non_null": 0,
        "struct_cond_b_ext_vs_shuffled_cal_non_null": 0,
        "joint_to_seq_milestones": 0,
        "joint_to_seq_b_ext_vs_empty_raw_non_null": 0,
        "joint_to_seq_b_ext_vs_empty_cal_non_null": 0,
    }

    for jf in files:
        doc = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping) or "milestones" not in doc:
            continue
        rs = doc.get("run_spec") or {}
        mode = str(doc.get("mode") or rs.get("mode") or "")
        obj = _canonical_objective(str(doc.get("objective") or rs.get("objective") or ""))
        scale = str(doc.get("scale_id") or rs.get("scale_id") or "")
        pcounts = doc.get("parameter_counts") or {}
        raw_milestones = [m for m in doc.get("milestones", []) if isinstance(m, Mapping)]
        traj = [_extract_mm_milestone(m) for m in raw_milestones]
        traj.sort(key=lambda x: x["epoch"])
        final = traj[-1] if traj else {}

        for pt in traj:
            b_ext_cov["total_milestones"] += 1
            if mode == "struct_cond":
                b_ext_cov["struct_cond_milestones"] += 1
                if pt.get("b_ext_vs_empty_raw") is not None:
                    b_ext_cov["struct_cond_b_ext_vs_empty_raw_non_null"] += 1
                if pt.get("b_ext_vs_empty_cal") is not None:
                    b_ext_cov["struct_cond_b_ext_vs_empty_cal_non_null"] += 1
                if pt.get("b_ext_vs_shuffled_raw") is not None:
                    b_ext_cov["struct_cond_b_ext_vs_shuffled_raw_non_null"] += 1
                if pt.get("b_ext_vs_shuffled_cal") is not None:
                    b_ext_cov["struct_cond_b_ext_vs_shuffled_cal_non_null"] += 1
            elif mode == "joint_to_seq":
                b_ext_cov["joint_to_seq_milestones"] += 1
                if pt.get("b_ext_vs_empty_raw") is not None:
                    b_ext_cov["joint_to_seq_b_ext_vs_empty_raw_non_null"] += 1
                if pt.get("b_ext_vs_empty_cal") is not None:
                    b_ext_cov["joint_to_seq_b_ext_vs_empty_cal_non_null"] += 1

        # Determine whether trajectory external benchmarks (MegaScale/ProteinGym) were run on the filtered bundle
        has_filtered_traj = any(
            isinstance(m.get("megascale"), Mapping)
            and m["megascale"].get("benchmark_scope") == "external_downstream_filtered"
            for m in raw_milestones
        )
        ext_traj_scope = (
            "external_downstream_filtered" if has_filtered_traj else "external_downstream_legacy_unfiltered"
        )
        ext_filtered_final = _extract_filtered_external_eval(doc)

        entry = {
            "run_id": str(doc.get("run_id") or jf.stem),
            "status": str(doc.get("status", "unknown")),
            "mode": mode,
            "objective": obj,
            "scale_id": scale,
            "epoch_done": int(doc.get("epoch_done", final.get("epoch", 0))),
            "max_epochs": int(rs.get("max_epochs", 200)),
            "n_params_non_embedding": int(pcounts.get("n_params_non_embedding", 0)),
            "n_params_struct_io": int(pcounts.get("n_params_struct_io", 0)),
            "n_params_total": int(pcounts.get("n_params_total", 0)),
            "internal_eval_scope": "internal_foldseek_unseen_fold",
            "external_downstream_trajectory_scope": ext_traj_scope,
            "legacy_pre_decontamination_downstream": not has_filtered_traj,
            "external_downstream_filtered_final": ext_filtered_final,
            "final": final,
            "peaks": {
                "delta_h_univ": _peak_of(traj, "delta_h_univ"),
                "H_unseen_fold_min": _peak_of(traj, "H_unseen_fold", minimize=True),
                "H_unseen_fold_cal_min": _peak_of(traj, "H_unseen_fold_cal", minimize=True),
                "b_ext_vs_empty_raw": _peak_of(traj, "b_ext_vs_empty_raw"),
                "b_ext_vs_shuffled_raw": _peak_of(traj, "b_ext_vs_shuffled_raw"),
                "megascale_unseen_fold": _peak_of(traj, "megascale_unseen_fold"),
                "megascale_de_novo": _peak_of(traj, "megascale_de_novo"),
                "proteingym_assay": _peak_of(traj, "proteingym_assay"),
                "contacts_lr_auroc": _peak_of(traj, "contacts_lr_auroc"),
                "seq2struct_3di_acc": _peak_of(traj, "seq2struct_3di_acc"),
                "seq2struct_contact_lr_auroc": _peak_of(traj, "seq2struct_contact_lr_auroc"),
            },
            "trajectory": traj,
        }
        runs_out.append(entry)
        by_cell[(scale, obj, mode)] = entry

    # Paired comparisons at each (scale, objective):
    # 1. Direct structural offloading b_ext(Z) = H_uf(pure_seq) - H_uf(struct_cond) at matched common epoch & peak
    # 2. Joint pretraining + pure-seq inference (joint_to_seq vs pure_seq, Z = null) at matched common epoch & peak
    paired_struct_offloading: list[dict[str, Any]] = []
    paired_joint_to_seq: list[dict[str, Any]] = []

    for sc in SCALE_ORDER:
        for obj in OBJ_ORDER:
            base = by_cell.get((sc, obj, "pure_seq"))
            if base is None:
                continue
            base_by_ep = {p["epoch"]: p for p in base["trajectory"]}

            for target_mode, sink in (("struct_cond", paired_struct_offloading), ("joint_to_seq", paired_joint_to_seq)):
                other = by_cell.get((sc, obj, target_mode))
                if other is None:
                    continue
                other_by_ep = {p["epoch"]: p for p in other["trajectory"]}
                common_eps = sorted(set(base_by_ep.keys()) & set(other_by_ep.keys()))
                common_ep = common_eps[-1] if common_eps else None
                b_m = base_by_ep[common_ep] if common_ep is not None else base["final"]
                o_m = other_by_ep[common_ep] if common_ep is not None else other["final"]

                # b_ext(Z) = H_uf(pure_seq) - H_uf(other) = delta_h_univ(other) - delta_h_univ(pure_seq)
                b_ext_raw = _delta(b_m.get("H_unseen_fold"), o_m.get("H_unseen_fold"))
                b_ext_cal = _delta(b_m.get("H_unseen_fold_cal"), o_m.get("H_unseen_fold_cal"))
                b_ext_peak_univ = _delta(
                    other["peaks"]["delta_h_univ"]["value"], base["peaks"]["delta_h_univ"]["value"]
                )
                sink.append(
                    {
                        "scale_id": sc,
                        "objective": obj,
                        "comparison": f"{target_mode}_vs_pure_seq",
                        "matched_epoch": common_ep,
                        "pure_seq_epoch_done": base["epoch_done"],
                        "other_epoch_done": other["epoch_done"],
                        "at_matched_epoch": {
                            "b_ext_raw_unseen_fold_bits_per_res": b_ext_raw,
                            "b_ext_cal_unseen_fold_bits_per_res": b_ext_cal,
                            "b_ext_vs_empty_paired_raw": b_ext_raw,
                            "b_ext_vs_empty_paired_cal": b_ext_cal,
                            "b_ext_vs_empty_within_model_raw": o_m.get("b_ext_vs_empty_raw"),
                            "b_ext_vs_empty_within_model_cal": o_m.get("b_ext_vs_empty_cal"),
                            "b_ext_vs_shuffled_within_model_raw": o_m.get("b_ext_vs_shuffled_raw"),
                            "b_ext_vs_shuffled_within_model_cal": o_m.get("b_ext_vs_shuffled_cal"),
                            "delta_h_univ_pure_seq": b_m.get("delta_h_univ"),
                            "delta_h_univ_other": o_m.get("delta_h_univ"),
                            "delta_h_res_pure_seq": b_m.get("delta_h_res"),
                            "delta_h_res_other": o_m.get("delta_h_res"),
                            "Delta_cal_pure_seq": b_m.get("Delta_cal"),
                            "Delta_cal_other": o_m.get("Delta_cal"),
                            "delta_Delta_cal": _delta(o_m.get("Delta_cal"), b_m.get("Delta_cal")),
                            "delta_megascale_unseen_fold": _delta(
                                o_m.get("megascale_unseen_fold"), b_m.get("megascale_unseen_fold")
                            ),
                            "delta_megascale_de_novo": _delta(
                                o_m.get("megascale_de_novo"), b_m.get("megascale_de_novo")
                            ),
                            "delta_contacts_lr_auroc": _delta(
                                o_m.get("contacts_lr_auroc"), b_m.get("contacts_lr_auroc")
                            ),
                        },
                        "at_peak_epoch": {
                            "b_ext_peak_delta_h_univ": b_ext_peak_univ,
                            "pure_seq_peak_delta_h_univ": base["peaks"]["delta_h_univ"]["value"],
                            "other_peak_delta_h_univ": other["peaks"]["delta_h_univ"]["value"],
                            "other_peak_b_ext_vs_empty_raw": other["peaks"]["b_ext_vs_empty_raw"]["value"],
                            "other_peak_b_ext_vs_shuffled_raw": other["peaks"]["b_ext_vs_shuffled_raw"]["value"],
                            "delta_peak_megascale_uf": _delta(
                                other["peaks"]["megascale_unseen_fold"]["value"],
                                base["peaks"]["megascale_unseen_fold"]["value"],
                            ),
                            "delta_peak_megascale_dn": _delta(
                                other["peaks"]["megascale_de_novo"]["value"],
                                base["peaks"]["megascale_de_novo"]["value"],
                            ),
                            "delta_peak_contacts_lr_auroc": _delta(
                                other["peaks"]["contacts_lr_auroc"]["value"],
                                base["peaks"]["contacts_lr_auroc"]["value"],
                            ),
                            "other_peak_seq2struct_3di_acc": other["peaks"]["seq2struct_3di_acc"]["value"],
                            "other_peak_seq2struct_contact_lr_auroc": other["peaks"]["seq2struct_contact_lr_auroc"]["value"],
                        },
                    }
                )

    counts_by_scale = defaultdict(lambda: {"total": 0, "complete": 0})
    for r in runs_out:
        counts_by_scale[r["scale_id"]]["total"] += 1
        if r["status"] == "complete":
            counts_by_scale[r["scale_id"]]["complete"] += 1

    internal_uf_meta: dict[str, Any] = {"scope": "internal_foldseek_unseen_fold"}
    ext_filtered_meta: dict[str, Any] = {
        "scope": "external_downstream_filtered",
        "n_runs_with_filtered_trajectory": sum(
            1 for r in runs_out if not r["legacy_pre_decontamination_downstream"]
        ),
        "n_runs_with_legacy_unfiltered_trajectory": sum(
            1 for r in runs_out if r["legacy_pre_decontamination_downstream"]
        ),
        "n_runs_with_filtered_final_rescore": sum(
            1 for r in runs_out if r["external_downstream_filtered_final"] is not None
        ),
    }
    if bundle_manifest_path is not None and bundle_manifest_path.is_file():
        bm = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
        if isinstance(bm.get("internal_foldseek_unseen_fold"), Mapping):
            internal_uf_meta = dict(bm["internal_foldseek_unseen_fold"])
        if isinstance(bm.get("external_downstream_filtered"), Mapping):
            bm_ext = bm["external_downstream_filtered"]
            ext_filtered_meta["policy"] = bm_ext.get("policy")
            ext_filtered_meta["verified_zero_overlap"] = bm_ext.get("verified_zero_overlap")
            for bname in ("megascale", "proteingym"):
                if isinstance(bm_ext.get(bname), Mapping):
                    binfo = bm_ext[bname]
                    ext_filtered_meta[bname] = {
                        "n_pre_filter": binfo.get("n_pre_filter"),
                        "n_post_filter": binfo.get("n_post_filter"),
                        "n_excluded": binfo.get("n_excluded"),
                        "excluded_by_reason": binfo.get("excluded_by_reason"),
                        "excluded_ids": binfo.get("excluded_ids"),
                    }

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "n_runs_total": len(runs_out),
            "n_runs_complete": sum(1 for r in runs_out if r["status"] == "complete"),
            "by_scale": dict(counts_by_scale),
        },
        "b_ext_extraction_coverage": b_ext_cov,
        "internal_foldseek_unseen_fold": internal_uf_meta,
        "external_downstream_filtered": ext_filtered_meta,
        "paired_struct_cond_vs_pure_seq": paired_struct_offloading,
        "paired_joint_to_seq_vs_pure_seq": paired_joint_to_seq,
        "runs": sorted(runs_out, key=lambda r: (SCALE_ORDER.index(r["scale_id"]) if r["scale_id"] in SCALE_ORDER else 99, r["objective"], r["mode"])),
    }
    if rescore_dir is not None and rescore_dir.is_dir():
        report = merge_clean_rescore_into_summary(report, rescore_dir)
    assert_no_forbidden_infra_strings(report, label="multimodal_supply_demand_summary")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "output/multimodal_3d")
    p.add_argument(
        "--bundle-manifest",
        type=Path,
        default=REPO_ROOT / "output/multimodal_3d_bundle/bundle_manifest.json",
    )
    p.add_argument(
        "--rescore-dir",
        type=Path,
        default=REPO_ROOT / "output/multimodal_3d_clean_rescore",
    )
    p.add_argument(
        "--existing-summary",
        type=Path,
        default=None,
        help="Optional existing summary JSON to augment with --rescore-dir without scanning --runs-dir.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results/extensions/supply_demand_phase2_20261128/multimodal_supply_demand_summary.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.existing_summary is not None:
        base_report = json.loads(args.existing_summary.read_text(encoding="utf-8"))
        report = merge_clean_rescore_into_summary(base_report, args.rescore_dir)
    else:
        report = summarize_multimodal_suite(
            args.runs_dir,
            bundle_manifest_path=args.bundle_manifest if args.bundle_manifest.is_file() else None,
            rescore_dir=args.rescore_dir if args.rescore_dir.is_dir() else None,
        )
    write_json_with_sha256(args.out, report)
    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(args.out),
                "size_kb": round(args.out.stat().st_size / 1024.0, 2),
                "counts": report["counts"],
                "n_paired_struct_cond": len(report["paired_struct_cond_vs_pure_seq"]),
                "n_paired_joint_to_seq": len(report["paired_joint_to_seq_vs_pure_seq"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
