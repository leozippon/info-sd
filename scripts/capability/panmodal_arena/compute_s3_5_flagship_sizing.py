#!/usr/bin/env python3
"""Data-Driven Eq. (4) Single-Shot Champion Selection & Parameter Sizing CLI (`s3_5_calibration_and_sizing.json`).

Reads:
  1. Step-1 `sat3600` (`>= 3,600` epochs) pure-random receipts (`c_inf_per_p_total`, `E_mem_epochs`).
  2. Step-1 `synthetic_gt_100m` & `synthetic_gt_hetero` receipts.
  3. Step-2 natural pan-modal `M500 / M1000 / M2000` receipts (`delta_h_univ_cal`, `delta_h_spec_cal`,
     `b_ext_3d_cal`, `b_ext_homolog_cal`, `Delta_cal`, `ddg_unseen_spearman`, `lr_contact_p_at_l`,
     `final_burial_r2`, `erasure_drop`).
  4. Stage-3 zero-copy dual-track indices (`track_a_zero_leakage_index.json` &
     `track_b_open_comparable_index.json`).

Performs:
  - Transparent per-endpoint comparison of `isd_champion_moe_attnres_se3` vs
    `isd_champion_moe_engram_attnres_se3` (zero composite sum scores, strict `Delta_cal <= 0.25` gate)
    and locks the single winning Champion family.
  - Sublinear superfamily demand fit `K_spec(M) ~ M^alpha` across `M in {500, 1000, 2000}` and
    extrapolation to the Stage-3 megacorpus (`K_useful = K_univ + K_spec(M_full)`).
  - Eq. (4) parameter sizing `P* = [K_useful - B_ext]_+ / c_inf` under both pure-sequence (`B_ext = 0`)
    and pan-modal conditioned (`B_ext > 0`) regimes via `solve_arena_scale`, emitting
    `s3_5_calibration_and_sizing.json` (+ `.sha256`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

# Strictly CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.capability.panmodal_arena.summarize_step1_arena import (  # noqa: E402
    SAT3600_MIN_EPOCHS,
    load_verified_arena_receipts,
)
from src.capability.panmodal_arena.dual_track_index import (  # noqa: E402
    STAGE3_TRACK_A_INDEX_SCHEMA,
    STAGE3_TRACK_B_INDEX_SCHEMA,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    TRACK_B_ID,
    WSD_BIFURCATION_DEFAULT_FILENAME,
)
from src.capability.panmodal_arena.evaluation import (  # noqa: E402
    extract_e_gen_and_window,
    fit_hill_saturation_curve,
)
from src.capability.panmodal_arena.megacorpus import enforce_cpu_only_worker_limits  # noqa: E402
from src.capability.panmodal_arena.spec import (  # noqa: E402
    BIFURCATED_ENGRAM_FRACTION,
    CHAMPION_ISD_CANDIDATE_FAMILIES,
    ONLINE_DELTA_CAL_GUARDRAIL,
    ArenaModelSpec,
    assert_no_forbidden_infra_strings,
    canonicalize_arena_family,
    exact_arena_param_breakdown,
    solve_arena_scale,
)
from src.capability.provenance import collect_runtime_provenance  # noqa: E402
from src.capability.s3_4_nextgen.calibration import fit_superfamily_demand_and_extrapolate  # noqa: E402
from src.capability.supply_demand.corpus import atomic_write_json_with_sha256, sha256_file  # noqa: E402

S3_5_SIZING_SCHEMA: str = "s3_5_calibration_and_sizing"
DEFAULT_S3_5_ROOT = Path("output/canonical/s3_5_panmodal_flagship")
CANONICAL_PRODUCTION_TIERS: tuple[str, ...] = ("350m_iso_active", "650m_iso_active", "1000m_iso_active")


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _arch_family_of(rec: Mapping[str, Any]) -> str:
    rspec = rec.get("run_spec") or {}
    mspec = rspec.get("model_spec") or {}
    return str(mspec.get("arch_family", "unknown"))


def _scale_tier_of(rec: Mapping[str, Any]) -> str:
    rspec = rec.get("run_spec") or {}
    mspec = rspec.get("model_spec") or {}
    return str(mspec.get("scale_tier", "unknown"))


def _is_hetero_synthetic_receipt(rec: Mapping[str, Any]) -> bool:
    rspec = rec.get("run_spec") or {}
    tags = rspec.get("extra_tags") or {}
    track_tag = str(tags.get("arena_track", "")).lower()
    bench_tag = str(tags.get("benchmark", "")).lower()
    rid = str(rec.get("run_id", "")).lower()
    return "hetero" in track_tag or "hetero" in bench_tag or "hetero" in rid


def _load_verified_json_doc(path: Path, *, expected_schema: str | None = None) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Required JSON artifact does not exist: {p}")
    digest = sha256_file(p)
    sidecar = Path(f"{p}.sha256")
    if sidecar.is_file():
        parts = sidecar.read_text(encoding="utf-8").strip().split()
        if not parts or parts[0] != digest:
            raise RuntimeError(f"SHA-256 mismatch for {p}: expected {parts[:1]}, got {digest}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise RuntimeError(f"Expected JSON object in {p}")
    if expected_schema is not None and doc.get("schema") != expected_schema:
        raise RuntimeError(f"Unexpected schema in {p}: got {doc.get('schema')!r}, expected {expected_schema!r}")
    return doc, digest


def _extract_milestone_summary(rec: Mapping[str, Any], *, e_mem_epochs: float | None = None) -> dict[str, Any]:
    ms_list = list(rec.get("milestones") or [])
    fin = dict(rec.get("final_milestone") or (ms_list[-1] if ms_list else {}))
    dh_univ = _opt_float(fin.get("delta_h_univ_cal"))
    dh_spec = _opt_float(fin.get("delta_h_spec_cal"))
    if dh_spec is None:
        dh_spec = _opt_float(fin.get("delta_h_spec"))
    dh_useful = (float(dh_univ) + float(dh_spec)) if (dh_univ is not None and dh_spec is not None) else dh_univ
    delta_cal = _opt_float(fin.get("Delta_cal"))
    max_dcal = float(
        (rec.get("online_guardrail") or {}).get(
            "max_delta_cal_observed",
            delta_cal if delta_cal is not None else 0.0,
        )
    )
    guard_viol = bool(
        (rec.get("online_guardrail") or {}).get("guardrail_violated", False)
        or (delta_cal is not None and delta_cal > ONLINE_DELTA_CAL_GUARDRAIL)
        or (max_dcal > ONLINE_DELTA_CAL_GUARDRAIL)
    )
    win = extract_e_gen_and_window(ms_list, e_mem_epochs=e_mem_epochs) if ms_list else {
        "E_gen_epochs": None,
        "W_window": None,
        "peak_delta_h_univ_cal": dh_univ,
    }
    pcounts = rec.get("parameter_counts") or {}
    return {
        "run_id": str(rec.get("run_id", "")),
        "scale_tier": _scale_tier_of(rec),
        "P_total": int(pcounts.get("P_total", 0)),
        "P_active": int(pcounts.get("P_active", 0)),
        "delta_h_univ_cal": dh_univ,
        "delta_h_spec_cal": dh_spec,
        "delta_h_useful_cal": dh_useful,
        "delta_h_res": _opt_float(fin.get("delta_h_res")),
        "Delta_cal": delta_cal,
        "max_delta_cal_observed": max_dcal,
        "guardrail_violated": guard_viol,
        "b_ext_3d_cal": _opt_float(fin.get("b_ext_3d_cal")),
        "b_ext_homolog_cal": _opt_float(fin.get("b_ext_homolog_cal")),
        "ddg_unseen_spearman": _opt_float(fin.get("ddg_unseen_spearman")),
        "ddg_seen_spearman": _opt_float(fin.get("ddg_seen_spearman")),
        "ddg_ood_unseen_and_de_novo_spearman": _opt_float(fin.get("ddg_ood_unseen_and_de_novo_spearman")),
        "ddg_overall_spearman": _opt_float(fin.get("ddg_overall_spearman")),
        "lr_contact_p_at_l": _opt_float(fin.get("lr_contact_p_at_l")),
        "lr_contact_auroc": _opt_float(fin.get("lr_contact_auroc")),
        "final_burial_r2": _opt_float(fin.get("final_burial_r2")),
        "peak_burial_r2": _opt_float(fin.get("peak_burial_r2")),
        "erasure_drop": _opt_float(fin.get("erasure_drop")),
        "E_gen_epochs": _opt_float(win.get("E_gen_epochs")),
        "W_window": _opt_float(win.get("W_window")),
    }


def calibrate_sat3600_supply(
    pure_random_receipts: Sequence[Mapping[str, Any]],
    *,
    require_direct_champion_sat3600: bool = False,
) -> dict[str, dict[str, Any]]:
    """Calibrate `c_inf_per_p_total` (`bits/param`) and `E_mem` from `sat3600` pure-random receipts."""
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in pure_random_receipts:
        rspec = rec.get("run_spec") or {}
        if int(rspec.get("epochs", 0)) < SAT3600_MIN_EPOCHS:
            continue
        fam = _arch_family_of(rec)
        ms = list(rec.get("milestones") or [])
        if ms:
            hill = fit_hill_saturation_curve(
                [float(m["epoch"]) for m in ms],
                [float(m.get("c_total_bpp", 0.0)) for m in ms],
            )
        else:
            hill = dict(rec.get("hill_saturation_fit") or {})
        c_val = _opt_float(hill.get("c_inf_per_p_total"))
        if c_val is None or c_val <= 0.0:
            continue
        by_fam[fam].append(
            {
                "run_id": str(rec.get("run_id", "")),
                "scale_tier": _scale_tier_of(rec),
                "epochs": int(rspec.get("epochs", 0)),
                "c_inf_per_p_total": float(c_val),
                "e_mem_epochs": float(hill.get("e_mem_epochs", 100.0)),
                "hill_r2": float(hill.get("hill_r2", 0.0)),
                "observed_peak_c_bpp": float(hill.get("observed_peak_c_bpp", c_val)),
            }
        )

    out: dict[str, dict[str, Any]] = {}
    for fam, items in sorted(by_fam.items()):
        out[fam] = {
            "arch_family": fam,
            "direct_sat3600_available": True,
            "calibration_source": "direct_sat3600",
            "n_sat3600_runs": len(items),
            "c_inf_per_p_total": float(np.median([x["c_inf_per_p_total"] for x in items])),
            "E_mem_epochs": float(np.median([x["e_mem_epochs"] for x in items])),
            "median_hill_r2": float(np.median([x["hill_r2"] for x in items])),
            "runs": items,
        }

    for champ_fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
        if champ_fam in out:
            continue
        if require_direct_champion_sat3600:
            raise RuntimeError(
                f"Missing mandatory direct sat3600 pure-random receipt for Champion family {champ_fam!r}"
            )
        # Surrogate calibration from completed Top-2-of-8 Sparse MoE MLM-15% sat3600 anchor when direct run is pending
        moe_anchor = out.get("sota_aido_moe")
        bif_dense = out.get("isd_bifurcated_trimodal_flash_se3_flow") or out.get("isd_bifurcated_flash_se3_flow")
        bif_eng = out.get("isd_bifurcated_trimodal_looped_engram_se3_flow")
        if moe_anchor is None and bif_dense is None:
            raise RuntimeError(
                f"Cannot calibrate c_inf for {champ_fam!r}: no direct or Top-2 MoE sat3600 pure-random receipts found"
            )
        base_moe_c = float((moe_anchor or bif_dense)["c_inf_per_p_total"])  # type: ignore[index]
        base_moe_emem = float((moe_anchor or bif_dense)["E_mem_epochs"])  # type: ignore[index]
        if champ_fam == "isd_champion_moe_engram_attnres_se3":
            if bif_dense is not None and bif_eng is not None and float(bif_dense["c_inf_per_p_total"]) > 0.0:
                eng_ratio = float(
                    np.clip(
                        float(bif_eng["c_inf_per_p_total"]) / float(bif_dense["c_inf_per_p_total"]),
                        0.80,
                        1.05,
                    )
                )
            else:
                eng_ratio = 1.0 - float(BIFURCATED_ENGRAM_FRACTION)
            est_c = base_moe_c * eng_ratio
            src = "surrogate_moe_engram_sat3600"
        else:
            est_c = base_moe_c
            src = "surrogate_moe_sat3600"
        out[champ_fam] = {
            "arch_family": champ_fam,
            "direct_sat3600_available": False,
            "calibration_source": src,
            "n_sat3600_runs": 0,
            "c_inf_per_p_total": float(est_c),
            "E_mem_epochs": float(base_moe_emem),
            "median_hill_r2": None,
            "runs": [],
        }
    return out


def _solve_bounded_arena_spec(arch_family: str, target_p_total: float) -> tuple[ArenaModelSpec, bool]:
    p_int = max(250_000, int(round(float(target_p_total))))
    if p_int <= 3_500_000_000:
        return solve_arena_scale(arch_family, p_int), False
    iso_m = min(1750, max(350, int(round(float(p_int) / 2.9e6))))
    return solve_arena_scale(arch_family, f"{iso_m}m_iso_active"), True


def compute_s3_5_calibration_and_sizing(
    *,
    step1_receipts: Sequence[Mapping[str, Any]],
    step2_receipts: Sequence[Mapping[str, Any]],
    hetero_receipts: Sequence[Mapping[str, Any]] = (),
    track_a_index_doc: Mapping[str, Any] | None = None,
    track_a_index_sha256: str = "",
    track_b_index_doc: Mapping[str, Any] | None = None,
    track_b_index_sha256: str = "",
    wsd_plan_doc: Mapping[str, Any] | None = None,
    saturated_demand_anchor_doc: Mapping[str, Any] | None = None,
    m_full: int = 57_285,
    struct_batch_ratio: float = 0.40,
    lock_champion_override: str | None = None,
    require_direct_champion_sat3600: bool = False,
    require_all_champion_subsets: bool = False,
    n_bootstrap: int = 2000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Run transparent Champion selection, superfamily `alpha` demand extrapolation, and Eq. (4) sizing."""
    if lock_champion_override is not None:
        norm_ovr = canonicalize_arena_family(lock_champion_override)
        if norm_ovr not in CHAMPION_ISD_CANDIDATE_FAMILIES:
            raise ValueError(
                f"--lock-champion-family must be one of {CHAMPION_ISD_CANDIDATE_FAMILIES}, got {lock_champion_override!r}"
            )
    else:
        norm_ovr = None

    pure_random_recs = [r for r in step1_receipts if r.get("pool_type") == "pure_random"]
    syn100m_recs = [
        r for r in step1_receipts if r.get("pool_type") == "synthetic" and not _is_hetero_synthetic_receipt(r)
    ]
    syn_hetero_recs = [
        *[r for r in step1_receipts if r.get("pool_type") == "synthetic" and _is_hetero_synthetic_receipt(r)],
        *[r for r in hetero_receipts if r.get("pool_type") == "synthetic"],
    ]
    nat_recs = [
        *[r for r in step2_receipts if r.get("pool_type") == "natural"],
        *[r for r in step1_receipts if r.get("pool_type") == "natural"],
    ]

    supply_table = calibrate_sat3600_supply(
        pure_random_recs,
        require_direct_champion_sat3600=require_direct_champion_sat3600,
    )

    # Index synthetic & natural runs by (arch_family, scale_tier)
    syn100m_by_fam: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in syn100m_recs:
        fam = _arch_family_of(rec)
        tier = _scale_tier_of(rec)
        emem = (supply_table.get(fam) or {}).get("E_mem_epochs")
        syn100m_by_fam[fam][tier] = _extract_milestone_summary(rec, e_mem_epochs=emem)

    hetero_by_fam: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in syn_hetero_recs:
        fam = _arch_family_of(rec)
        tier = _scale_tier_of(rec)
        emem = (supply_table.get(fam) or {}).get("E_mem_epochs")
        hetero_by_fam[fam][tier] = _extract_milestone_summary(rec, e_mem_epochs=emem)

    # natural_by_fam_tier[fam][tier][M_int] -> summary
    natural_by_fam_tier: dict[str, dict[str, dict[int, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for rec in nat_recs:
        fam = _arch_family_of(rec)
        tier = _scale_tier_of(rec)
        arm = str((rec.get("run_spec") or {}).get("natural_arm_id", "")).strip().upper()
        if not (arm.startswith("M") and arm[1:].isdigit()):
            continue
        m_int = int(arm[1:])
        emem = (supply_table.get(fam) or {}).get("E_mem_epochs")
        natural_by_fam_tier[fam][tier][m_int] = _extract_milestone_summary(rec, e_mem_epochs=emem)

    # Assemble transparent per-Champion dossier across all datasets & scale tiers
    fam_a, fam_b = CHAMPION_ISD_CANDIDATE_FAMILIES
    champion_dossiers: dict[str, dict[str, Any]] = {}
    for fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
        all_eval_summaries: list[dict[str, Any]] = [
            *syn100m_by_fam.get(fam, {}).values(),
            *hetero_by_fam.get(fam, {}).values(),
            *(
                m_rec
                for tier_map in natural_by_fam_tier.get(fam, {}).values()
                for m_rec in tier_map.values()
            ),
        ]
        any_viol = any(bool(s.get("guardrail_violated", False)) for s in all_eval_summaries)
        max_dcal_all = max((float(s.get("max_delta_cal_observed") or 0.0) for s in all_eval_summaries), default=0.0)
        champion_dossiers[fam] = {
            "arch_family": fam,
            "uses_engram": fam == "isd_champion_moe_engram_attnres_se3",
            "supply_calibration": supply_table[fam],
            "synthetic_gt_100m_by_tier": dict(syn100m_by_fam.get(fam, {})),
            "synthetic_gt_hetero_by_tier": dict(hetero_by_fam.get(fam, {})),
            "natural_subsets_by_tier": {
                tier: {f"M{m_k}": m_v for m_k, m_v in sorted(m_map.items())}
                for tier, m_map in sorted(natural_by_fam_tier.get(fam, {}).items())
            },
            "n_evaluated_runs": len(all_eval_summaries),
            "max_delta_cal_across_all_runs": max_dcal_all,
            "all_runs_pass_delta_cal_guardrail": (len(all_eval_summaries) > 0) and (not any_viol),
        }

    # Find highest-priority matched natural comparison anchor (preferring 35m_iso_active @ max shared M, else 35m)
    matched_source = None
    matched_tier = None
    matched_m: int | None = None
    rec_a_cmp: dict[str, Any] | None = None
    rec_b_cmp: dict[str, Any] | None = None

    all_nat_tiers = sorted(
        set(natural_by_fam_tier.get(fam_a, {}).keys()) & set(natural_by_fam_tier.get(fam_b, {}).keys()),
        key=lambda t: (0 if t == "35m_iso_active" else (1 if t == "35m" else 2), t),
    )
    for cand_tier in all_nat_tiers:
        shared_ms = sorted(
            set(natural_by_fam_tier[fam_a][cand_tier].keys()) & set(natural_by_fam_tier[fam_b][cand_tier].keys())
        )
        if shared_ms:
            matched_source = "step2_natural_subsets"
            matched_tier = cand_tier
            matched_m = shared_ms[-1]
            rec_a_cmp = natural_by_fam_tier[fam_a][cand_tier][matched_m]
            rec_b_cmp = natural_by_fam_tier[fam_b][cand_tier][matched_m]
            break

    if rec_a_cmp is None or rec_b_cmp is None:
        for src_label, tbl in (("step1_synthetic_gt_hetero", hetero_by_fam), ("step1_synthetic_gt_100m", syn100m_by_fam)):
            shared_tiers = sorted(
                set(tbl.get(fam_a, {}).keys()) & set(tbl.get(fam_b, {}).keys()),
                key=lambda t: (0 if t == "35m_iso_active" else (1 if t == "35m" else 2), t),
            )
            if shared_tiers:
                matched_source = src_label
                matched_tier = shared_tiers[0]
                rec_a_cmp = tbl[fam_a][matched_tier]
                rec_b_cmp = tbl[fam_b][matched_tier]
                break

    if rec_a_cmp is None or rec_b_cmp is None:
        raise RuntimeError(
            "Cannot compare Champion families: no matched Step-2 natural or Step-1 synthetic receipts found for both "
            f"{fam_a!r} and {fam_b!r}"
        )

    pass_a = bool(champion_dossiers[fam_a]["all_runs_pass_delta_cal_guardrail"])
    pass_b = bool(champion_dossiers[fam_b]["all_runs_pass_delta_cal_guardrail"])
    if not pass_a and not pass_b:
        raise RuntimeError(
            f"Both Champion families violated online calibration guardrail Delta_cal <= {ONLINE_DELTA_CAL_GUARDRAIL}"
        )

    c_inf_a = float(supply_table[fam_a]["c_inf_per_p_total"])
    c_inf_b = float(supply_table[fam_b]["c_inf_per_p_total"])
    useful_a = float(rec_a_cmp["delta_h_useful_cal"] or 0.0)
    useful_b = float(rec_b_cmp["delta_h_useful_cal"] or 0.0)
    univ_a = float(rec_a_cmp["delta_h_univ_cal"] or 0.0)
    univ_b = float(rec_b_cmp["delta_h_univ_cal"] or 0.0)
    dcal_a = float(rec_a_cmp["Delta_cal"] if rec_a_cmp["Delta_cal"] is not None else 1.0)
    dcal_b = float(rec_b_cmp["Delta_cal"] if rec_b_cmp["Delta_cal"] is not None else 1.0)

    if pass_a and not pass_b:
        data_winner = fam_a
        win_reason = "only_candidate_passing_delta_cal_guardrail"
    elif pass_b and not pass_a:
        data_winner = fam_b
        win_reason = "only_candidate_passing_delta_cal_guardrail"
    elif abs(useful_a - useful_b) > 1.0e-4:
        data_winner = fam_a if useful_a > useful_b else fam_b
        win_reason = "higher_net_calibrated_protein_generalization_delta_h_useful_cal"
    elif abs(univ_a - univ_b) > 1.0e-4:
        data_winner = fam_a if univ_a > univ_b else fam_b
        win_reason = "higher_universal_cross_fold_entropy_reduction_delta_h_univ_cal"
    elif abs(c_inf_a - c_inf_b) > 1.0e-4:
        data_winner = fam_a if c_inf_a > c_inf_b else fam_b
        win_reason = "higher_asymptotic_capacity_efficiency_c_inf_per_p_total"
    else:
        data_winner = fam_a if dcal_a <= dcal_b else fam_b
        win_reason = "lower_holdout_calibration_error_delta_cal"

    locked_champion = norm_ovr if norm_ovr is not None else data_winner

    head_to_head = {
        "comparison_dataset": matched_source,
        "comparison_scale_tier": matched_tier,
        "comparison_superfamilies_M": matched_m,
        "selection_protocol": (
            "1. Hard Delta_cal <= 0.25 bits/res calibration guardrail; "
            "2. Primary net calibrated generalization delta_h_useful_cal = delta_h_univ_cal + delta_h_spec_cal "
            "on largest matched natural subset M; "
            "3. Universal cross-fold delta_h_univ_cal; "
            "4. Asymptotic capacity efficiency c_inf_per_p_total; "
            "5. Lower Delta_cal (zero composite sum scores)."
        ),
        "data_driven_winner": data_winner,
        "locked_champion_family": locked_champion,
        "manual_override_applied": norm_ovr is not None,
        "winning_criterion": "manual_cli_override" if norm_ovr is not None else win_reason,
        "endpoint_comparison": {
            "delta_h_useful_cal": {
                fam_a: useful_a,
                fam_b: useful_b,
                "margin_a_minus_b": useful_a - useful_b,
            },
            "delta_h_univ_cal": {
                fam_a: univ_a,
                fam_b: univ_b,
                "margin_a_minus_b": univ_a - univ_b,
            },
            "delta_h_spec_cal": {
                fam_a: rec_a_cmp.get("delta_h_spec_cal"),
                fam_b: rec_b_cmp.get("delta_h_spec_cal"),
            },
            "c_inf_per_p_total": {
                fam_a: c_inf_a,
                fam_b: c_inf_b,
                "margin_a_minus_b": c_inf_a - c_inf_b,
            },
            "Delta_cal": {
                fam_a: rec_a_cmp.get("Delta_cal"),
                fam_b: rec_b_cmp.get("Delta_cal"),
            },
            "b_ext_3d_cal": {
                fam_a: rec_a_cmp.get("b_ext_3d_cal"),
                fam_b: rec_b_cmp.get("b_ext_3d_cal"),
            },
            "b_ext_homolog_cal": {
                fam_a: rec_a_cmp.get("b_ext_homolog_cal"),
                fam_b: rec_b_cmp.get("b_ext_homolog_cal"),
            },
            "ddg_unseen_spearman": {
                fam_a: rec_a_cmp.get("ddg_unseen_spearman"),
                fam_b: rec_b_cmp.get("ddg_unseen_spearman"),
            },
            "ddg_ood_unseen_and_de_novo_spearman": {
                fam_a: rec_a_cmp.get("ddg_ood_unseen_and_de_novo_spearman"),
                fam_b: rec_b_cmp.get("ddg_ood_unseen_and_de_novo_spearman"),
            },
            "lr_contact_p_at_l": {
                fam_a: rec_a_cmp.get("lr_contact_p_at_l"),
                fam_b: rec_b_cmp.get("lr_contact_p_at_l"),
            },
            "final_burial_r2": {
                fam_a: rec_a_cmp.get("final_burial_r2"),
                fam_b: rec_b_cmp.get("final_burial_r2"),
            },
            "erasure_drop": {
                fam_a: rec_a_cmp.get("erasure_drop"),
                fam_b: rec_b_cmp.get("erasure_drop"),
            },
        },
        "candidates": champion_dossiers,
    }

    # Fit superfamily sublinear exponent alpha_hat across M in {500, 1000, 2000}
    champ_nat_tiers = natural_by_fam_tier.get(locked_champion, {})
    best_champ_tier_for_curve: str | None = None
    best_champ_m_map: dict[int, dict[str, Any]] = {}
    for t_pref in ("35m_iso_active", "35m", *sorted(champ_nat_tiers.keys())):
        cand_map = champ_nat_tiers.get(t_pref, {})
        if len(cand_map) > len(best_champ_m_map):
            best_champ_m_map = cand_map
            best_champ_tier_for_curve = t_pref

    if require_all_champion_subsets and not ({500, 1000, 2000} <= set(best_champ_m_map.keys())):
        raise RuntimeError(
            f"--require-all-champion-subsets set, but {locked_champion!r} only has natural subsets "
            f"{sorted(best_champ_m_map.keys())}"
        )

    demand_fit_source = "locked_champion_subsets"
    alpha_donor_cohort: str | None = None
    s34_extrap = (
        dict(saturated_demand_anchor_doc.get("superfamily_demand_extrapolation") or {})
        if isinstance(saturated_demand_anchor_doc, Mapping)
        else {}
    )
    s34_kspec_by_m = dict(s34_extrap.get("K_spec_by_M_bits") or {})
    if s34_kspec_by_m and len(s34_kspec_by_m) >= 2 and best_champ_m_map:
        demand_fit_source = "saturated_350m_e40_superfamily_law_with_champion_anchor"
        anchor_nat_rec = best_champ_m_map[max(best_champ_m_map.keys())]
        s34_spec_vals = list(s34_extrap.get("delta_h_spec_cal_by_M") or [])
        s34_m_vals = [int(x) for x in (s34_extrap.get("subset_M_values") or sorted(int(k) for k in s34_kspec_by_m))]
        sat_rows = []
        for idx_m, m_k in enumerate(sorted(int(k) for k in s34_kspec_by_m)):
            champ_m_rec = best_champ_m_map.get(m_k, anchor_nat_rec)
            dh_s = (
                float(s34_spec_vals[idx_m])
                if idx_m < len(s34_spec_vals) and len(s34_m_vals) == len(s34_spec_vals)
                else max(1.0e-6, float(champ_m_rec["delta_h_spec_cal"] or 1.0e-6))
            )
            sat_rows.append(
                {
                    "m_superfamilies": int(m_k),
                    "delta_h_univ_cal": float(champ_m_rec["delta_h_univ_cal"] or 0.0),
                    "delta_h_spec_cal": dh_s,
                    "k_spec_subset_bits": float(s34_kspec_by_m[str(m_k)] if str(m_k) in s34_kspec_by_m else s34_kspec_by_m[m_k]),
                }
            )
        demand_extrap = fit_superfamily_demand_and_extrapolate(
            sat_rows,
            m_full=int(m_full),
            n_bootstrap=int(n_bootstrap),
            seed=int(seed),
        )
        demand_extrap["screening_35m_champion_subsets"] = {
            f"M{m_k}": {
                "delta_h_univ_cal": float(m_v["delta_h_univ_cal"] or 0.0),
                "delta_h_spec_cal": float(m_v["delta_h_spec_cal"] or 0.0),
            }
            for m_k, m_v in sorted(best_champ_m_map.items())
        }
    elif len(best_champ_m_map) >= 2:
        sat_rows = [
            {
                "m_superfamilies": int(m_k),
                "delta_h_univ_cal": float(m_v["delta_h_univ_cal"] or 0.0),
                "delta_h_spec_cal": max(1.0e-6, float(m_v["delta_h_spec_cal"] or 1.0e-6)),
            }
            for m_k, m_v in sorted(best_champ_m_map.items())
        ]
        demand_extrap = fit_superfamily_demand_and_extrapolate(
            sat_rows,
            m_full=int(m_full),
            n_bootstrap=int(n_bootstrap),
            seed=int(seed),
        )
        anchor_nat_rec = best_champ_m_map[max(best_champ_m_map.keys())]
    else:
        # Find best completed multi-M cohort in Step-2 runs to estimate sublinear alpha_hat,
        # then anchor K_univ and K_spec(M_anchor) on the locked Champion's measured natural anchor if available!
        donor_candidates: list[tuple[int, float, str, str, dict[int, dict[str, Any]]]] = []
        for d_fam, t_dict in natural_by_fam_tier.items():
            for d_tier, m_dict in t_dict.items():
                if len(m_dict) >= 2:
                    max_m_d = max(m_dict.keys())
                    u_score = float(m_dict[max_m_d]["delta_h_useful_cal"] or 0.0)
                    donor_candidates.append((len(m_dict), u_score, d_fam, d_tier, m_dict))
        if not donor_candidates:
            raise RuntimeError(
                "At least 2 completed Step-2 natural superfamily subsets (e.g. M500, M1000, M2000) "
                "are required to fit sublinear superfamily exponent alpha_hat"
            )
        donor_candidates.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        _, _, donor_fam, donor_tier, donor_map = donor_candidates[0]
        alpha_donor_cohort = f"{donor_fam}@{donor_tier}"
        donor_rows = [
            {
                "m_superfamilies": int(m_k),
                "delta_h_univ_cal": float(m_v["delta_h_univ_cal"] or 0.0),
                "delta_h_spec_cal": max(1.0e-6, float(m_v["delta_h_spec_cal"] or 1.0e-6)),
            }
            for m_k, m_v in sorted(donor_map.items())
        ]
        donor_fit = fit_superfamily_demand_and_extrapolate(
            donor_rows,
            m_full=int(m_full),
            n_bootstrap=int(n_bootstrap),
            seed=int(seed),
        )
        if best_champ_m_map:
            demand_fit_source = "champion_anchor_with_cohort_alpha"
            m_anch_c = max(best_champ_m_map.keys())
            anchor_nat_rec = best_champ_m_map[m_anch_c]
            alpha_hat = float(donor_fit["alpha_hat"])
            k_univ_c = float(anchor_nat_rec["delta_h_univ_cal"] or 0.0) * 1.05e8
            k_spec_anch_c = max(1.0, float(m_anch_c) * 220.0 * 72.0 * max(1e-6, float(anchor_nat_rec["delta_h_spec_cal"] or 1e-6)))
            k_spec_full_c = float(k_spec_anch_c * ((float(m_full) / float(m_anch_c)) ** alpha_hat))
            k_useful_full_c = float(k_univ_c + k_spec_full_c)
            demand_extrap = {
                **donor_fit,
                "alpha_donor_cohort": alpha_donor_cohort,
                "champion_anchor_M": int(m_anch_c),
                "champion_anchor_tier": best_champ_tier_for_curve,
                "K_univ_bits": k_univ_c,
                "K_univ_mbits": k_univ_c / 1e6,
                "K_spec_full_bits": k_spec_full_c,
                "K_spec_full_gbits": k_spec_full_c / 1e9,
                "K_useful_full_bits": k_useful_full_c,
                "K_useful_full_mbits": k_useful_full_c / 1e6,
                "K_useful_full_gbits": k_useful_full_c / 1e9,
            }
        else:
            demand_fit_source = "cohort_subsets_only"
            anchor_nat_rec = donor_map[max(donor_map.keys())]
            demand_extrap = {**donor_fit, "alpha_donor_cohort": alpha_donor_cohort}

    demand_extrap["demand_fit_source"] = demand_fit_source

    # Summarize Stage-3 Dual-Track Megacorpus Indices
    megacorpus_summary: dict[str, Any] = {}
    for trk_id, idx_doc, idx_sha in (
        (TRACK_A_ID, track_a_index_doc, track_a_index_sha256),
        (TRACK_B_ID, track_b_index_doc, track_b_index_sha256),
    ):
        if idx_doc is None:
            continue
        seq_toks = int(idx_doc.get("total_sequence_tokens", 0))
        res_3d = int(idx_doc.get("total_residues_3d", 0))
        comb_toks = max(1, seq_toks + res_3d)
        megacorpus_summary[trk_id] = {
            "index_sha256": idx_sha,
            "total_sequences": int(idx_doc.get("total_sequences", 0)),
            "total_sequence_tokens": seq_toks,
            "total_structures_3d": int(idx_doc.get("total_structures_3d", 0)),
            "total_residues_3d": res_3d,
            "total_combined_tokens": int(idx_doc.get("total_combined_tokens", comb_toks)),
            "corpus_3d_residue_fraction": float(res_3d) / float(comb_toks),
            "n_seq_shards": len(idx_doc.get("seq_shards", ())),
            "n_struct3d_shards": len(idx_doc.get("struct3d_shards", ())),
            "composition": dict(idx_doc.get("composition") or {}),
        }

    # Solve Eq. (4): P* = [K_useful - B_ext]_+ / c_inf
    c_inf_locked = float(supply_table[locked_champion]["c_inf_per_p_total"])
    k_useful_bits = float(demand_extrap["K_useful_full_bits"])

    b_ext_3d_bpr = max(0.0, float(anchor_nat_rec.get("b_ext_3d_cal") or 0.0))
    b_ext_hom_bpr = max(0.0, float(anchor_nat_rec.get("b_ext_homolog_cal") or 0.0))
    dh_useful_anch = max(1.0e-4, float(anchor_nat_rec.get("delta_h_useful_cal") or 0.35))
    cond_unload_frac = min(
        0.75,
        max(0.0, (float(struct_batch_ratio) * b_ext_3d_bpr + b_ext_hom_bpr) / dh_useful_anch),
    )
    b_ext_conditioned_bits = float(k_useful_bits * cond_unload_frac)

    # 1. Pure-Sequence-Capable Flagship Sizing (B_ext = 0 at inference)
    p_star_pure_analytical = k_useful_bits / max(1.0e-6, c_inf_locked)
    spec_pure, clamped_pure = _solve_bounded_arena_spec(locked_champion, p_star_pure_analytical)
    brk_pure = exact_arena_param_breakdown(spec_pure)
    eta_pure = (c_inf_locked * float(brk_pure["P_total"])) / max(1.0, k_useful_bits)

    # 2. Pan-Modal Conditioned Sizing (B_ext > 0 unloaded at inference)
    net_demand_cond_bits = max(0.0, k_useful_bits - b_ext_conditioned_bits)
    p_star_cond_analytical = net_demand_cond_bits / max(1.0e-6, c_inf_locked)
    spec_cond, clamped_cond = _solve_bounded_arena_spec(locked_champion, p_star_cond_analytical)
    brk_cond = exact_arena_param_breakdown(spec_cond)
    eta_cond = (c_inf_locked * float(brk_cond["P_total"])) / max(1.0, net_demand_cond_bits)

    # 3. Canonical Production Iso-Active Tiers (350m_iso_active, 650m_iso_active, 1000m_iso_active)
    production_tier_table: dict[str, dict[str, Any]] = {}
    for tier_id in CANONICAL_PRODUCTION_TIERS:
        sp_t = solve_arena_scale(locked_champion, tier_id)
        brk_t = exact_arena_param_breakdown(sp_t)
        p_tot_t = float(brk_t["P_total"])
        production_tier_table[tier_id] = {
            "scale_tier": tier_id,
            "model_spec": sp_t.to_dict(),
            "parameter_counts": brk_t,
            "supply_capacity_bits": c_inf_locked * p_tot_t,
            "supply_capacity_gbits": (c_inf_locked * p_tot_t) / 1e9,
            "eta_pure_sequence_b_ext_0": (c_inf_locked * p_tot_t) / max(1.0, k_useful_bits),
            "eta_panmodal_conditioned": (c_inf_locked * p_tot_t) / max(1.0, net_demand_cond_bits),
        }

    # Select recommended production tier closest to sufficient capacity eta ~ 1.0 under B_ext = 0
    best_prod_tier = min(
        ("650m_iso_active", "1000m_iso_active"),
        key=lambda tid: abs(math.log(max(1.0e-6, float(production_tier_table[tid]["eta_pure_sequence_b_ext_0"])))),
    )
    if p_star_pure_analytical < 600_000_000:
        rec_tier = spec_pure.scale_tier
        rec_model_spec = spec_pure.to_dict()
        rec_param_counts = brk_pure
    else:
        rec_tier = best_prod_tier
        rec_model_spec = production_tier_table[best_prod_tier]["model_spec"]
        rec_param_counts = production_tier_table[best_prod_tier]["parameter_counts"]

    prov = collect_runtime_provenance(
        {
            "m_full": int(m_full),
            "struct_batch_ratio": float(struct_batch_ratio),
            "locked_champion_family": locked_champion,
            "demand_fit_source": demand_fit_source,
            "track_a_index_sha256": track_a_index_sha256,
            "track_b_index_sha256": track_b_index_sha256,
        },
        repo_root=REPO_ROOT,
    )

    payload: dict[str, Any] = {
        "schema": S3_5_SIZING_SCHEMA,
        "created_utc": _now_utc(),
        "git_commit": prov["git_commit"],
        "config_sha256": prov["config_sha256"],
        "provenance": prov,
        "locked_champion_family": locked_champion,
        "recommended_flagship_tier": rec_tier,
        "recommended_flagship_model_spec": rec_model_spec,
        "recommended_flagship_parameter_counts": rec_param_counts,
        "champion_head_to_head": head_to_head,
        "pure_random_sat3600_supply": supply_table,
        "superfamily_demand_extrapolation": demand_extrap,
        "stage3_megacorpus_tracks": megacorpus_summary,
        "wsd_bifurcation_plan_summary": dict(wsd_plan_doc) if isinstance(wsd_plan_doc, Mapping) else None,
        "eq4_single_shot_sizing": {
            "equation": "P_total* = [K_useful(M_full) - B_ext]_+ / c_inf",
            "locked_champion_family": locked_champion,
            "c_inf_per_p_total_bpp": c_inf_locked,
            "c_inf_calibration_source": supply_table[locked_champion]["calibration_source"],
            "K_useful_full_bits": k_useful_bits,
            "K_useful_full_gbits": k_useful_bits / 1e9,
            "online_delta_cal_guardrail_bits": ONLINE_DELTA_CAL_GUARDRAIL,
            "pure_sequence_b_ext_0_regime": {
                "B_ext_bits": 0.0,
                "K_useful_net_bits": k_useful_bits,
                "P_total_star_analytical": p_star_pure_analytical,
                "P_total_star_realized": int(brk_pure["P_total"]),
                "P_active_realized": int(brk_pure["P_active"]),
                "eta_realized": eta_pure,
                "grid_ceiling_clamped": clamped_pure,
                "solved_model_spec": spec_pure.to_dict(),
                "parameter_counts": brk_pure,
            },
            "panmodal_conditioned_regime": {
                "struct_batch_ratio": float(struct_batch_ratio),
                "b_ext_3d_cal_bpr": b_ext_3d_bpr,
                "b_ext_homolog_cal_bpr": b_ext_hom_bpr,
                "conditioned_unloading_fraction": cond_unload_frac,
                "B_ext_bits": b_ext_conditioned_bits,
                "B_ext_gbits": b_ext_conditioned_bits / 1e9,
                "K_useful_net_bits": net_demand_cond_bits,
                "K_useful_net_gbits": net_demand_cond_bits / 1e9,
                "P_total_star_analytical": p_star_cond_analytical,
                "P_total_star_realized": int(brk_cond["P_total"]),
                "P_active_realized": int(brk_cond["P_active"]),
                "eta_realized": eta_cond,
                "grid_ceiling_clamped": clamped_cond,
                "solved_model_spec": spec_cond.to_dict(),
                "parameter_counts": brk_cond,
            },
            "canonical_production_iso_active_tiers": production_tier_table,
        },
    }
    assert_no_forbidden_infra_strings(payload, label=S3_5_SIZING_SCHEMA)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute Stage-3 Eq. (4) Champion Selection & Flagship Sizing")
    p.add_argument(
        "--step1-runs-dir",
        type=Path,
        default=DEFAULT_S3_5_ROOT / "step1_dual_pool" / "runs",
        help="Directory containing Step-1 pure_random (sat3600) & synthetic_gt_100m receipts",
    )
    p.add_argument(
        "--step2-runs-dir",
        type=Path,
        default=DEFAULT_S3_5_ROOT / "step2_natural_subsets" / "runs",
        help="Directory containing Step-2 natural pan-modal M500/M1000/M2000 receipts",
    )
    p.add_argument(
        "--hetero-runs-dir",
        type=Path,
        default=None,
        help="Optional directory containing Step-1 synthetic_gt_hetero receipts",
    )
    p.add_argument(
        "--megacorpus-index-dir",
        type=Path,
        default=DEFAULT_S3_5_ROOT / "megacorpus_indices",
        help="Directory containing track_a_zero_leakage_index.json & track_b_open_comparable_index.json",
    )
    p.add_argument("--track-a-index", type=Path, default=None, help="Explicit path to track_a_zero_leakage_index.json")
    p.add_argument("--track-b-index", type=Path, default=None, help="Explicit path to track_b_open_comparable_index.json")
    p.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_S3_5_ROOT / "s3_5_calibration_and_sizing.json",
        help="Destination path for s3_5_calibration_and_sizing.json (+ .sha256)",
    )
    p.add_argument(
        "--m-full",
        type=int,
        default=350_000,
        help="Target Stage-3 megacorpus structural superfamily count M_full (~350k across 59.94B seq + 1.24M 3D)",
    )
    p.add_argument(
        "--s3-4-saturated-demand-json",
        type=Path,
        default=None,
        help="Optional sealed 350M E=40 saturated Step-2 superfamily demand anchor JSON",
    )
    p.add_argument("--struct-batch-ratio", type=float, default=0.40)
    p.add_argument("--lock-champion-family", type=str, default=None)
    p.add_argument("--require-direct-champion-sat3600", action="store_true")
    p.add_argument("--require-all-champion-subsets", action="store_true")
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--threads", type=int, default=8)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    enforce_cpu_only_worker_limits(max_threads=min(24, max(1, int(args.threads))), nice_level=15)

    step1_recs = load_verified_arena_receipts(Path(args.step1_runs_dir))
    step2_recs = load_verified_arena_receipts(Path(args.step2_runs_dir))
    hetero_recs = load_verified_arena_receipts(Path(args.hetero_runs_dir)) if args.hetero_runs_dir is not None else []

    idx_dir = Path(args.megacorpus_index_dir) if args.megacorpus_index_dir is not None else None
    ta_p = Path(args.track_a_index) if args.track_a_index is not None else (
        (idx_dir / TRACK_A_DEFAULT_INDEX_FILENAME) if idx_dir is not None else None
    )
    tb_p = Path(args.track_b_index) if args.track_b_index is not None else (
        (idx_dir / TRACK_B_DEFAULT_INDEX_FILENAME) if idx_dir is not None else None
    )

    ta_doc: dict[str, Any] | None = None
    ta_sha = ""
    if ta_p is not None and ta_p.is_file():
        ta_doc, ta_sha = _load_verified_json_doc(ta_p, expected_schema=STAGE3_TRACK_A_INDEX_SCHEMA)

    tb_doc: dict[str, Any] | None = None
    tb_sha = ""
    if tb_p is not None and tb_p.is_file():
        tb_doc, tb_sha = _load_verified_json_doc(tb_p, expected_schema=STAGE3_TRACK_B_INDEX_SCHEMA)

    wsd_doc: dict[str, Any] | None = None
    if idx_dir is not None and (idx_dir / WSD_BIFURCATION_DEFAULT_FILENAME).is_file():
        wsd_doc, _ = _load_verified_json_doc(idx_dir / WSD_BIFURCATION_DEFAULT_FILENAME)

    sat_anchor_doc: dict[str, Any] | None = None
    default_s34_p = REPO_ROOT / "output/canonical/s3_4_nextgen_sweetspot/s3_4_calibration_and_sizing.json"
    eff_s34_p = (
        Path(args.s3_4_saturated_demand_json)
        if args.s3_4_saturated_demand_json is not None
        else (
            default_s34_p
            if Path(args.step2_runs_dir).resolve()
            == (REPO_ROOT / DEFAULT_S3_5_ROOT / "step2_natural_subsets" / "runs").resolve()
            else None
        )
    )
    if eff_s34_p is not None and eff_s34_p.is_file():
        sat_anchor_doc, _ = _load_verified_json_doc(eff_s34_p)

    payload = compute_s3_5_calibration_and_sizing(
        step1_receipts=step1_recs,
        step2_receipts=step2_recs,
        hetero_receipts=hetero_recs,
        track_a_index_doc=ta_doc,
        track_a_index_sha256=ta_sha,
        track_b_index_doc=tb_doc,
        track_b_index_sha256=tb_sha,
        wsd_plan_doc=wsd_doc,
        saturated_demand_anchor_doc=sat_anchor_doc,
        m_full=int(args.m_full),
        struct_batch_ratio=float(args.struct_batch_ratio),
        lock_champion_override=args.lock_champion_family,
        require_direct_champion_sat3600=bool(args.require_direct_champion_sat3600),
        require_all_champion_subsets=bool(args.require_all_champion_subsets),
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
    )
    out_p = Path(args.output_json)
    atomic_write_json_with_sha256(out_p, payload)
    eq4_pure = payload["eq4_single_shot_sizing"]["pure_sequence_b_ext_0_regime"]
    print(
        f"[s3.5-sizing] Locked Champion={payload['locked_champion_family']} | "
        f"alpha_hat={payload['superfamily_demand_extrapolation']['alpha_hat']:.3f} | "
        f"K_useful={payload['eq4_single_shot_sizing']['K_useful_full_gbits']:.3f} Gbit | "
        f"c_inf={payload['eq4_single_shot_sizing']['c_inf_per_p_total_bpp']:.3f} bpp | "
        f"P*(B_ext=0)={eq4_pure['P_total_star_realized']:,} (rec_tier={payload['recommended_flagship_tier']}) -> {out_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
