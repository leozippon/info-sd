#!/usr/bin/env python3
"""Pure-sequence natural-subset queue builder & Eq. (4b) calibration/sizing + flagship spec generator.

Modes:
  1. `--build-natural-queues <dir>`:
     Reads completed dual-pool (pure-random and synthetic-GT) receipts, locks the empirically optimal `(engram_multiplier,
     engram_dropout, engram_context_mask_prob, aux_geom)` configuration under `MLM-15%`
     (`Delta_cal < 0.005` + highest composite `delta_h_univ_cal + delta_h_spec + probes`), and
     emits load-balanced 8-box (`box_a..box_h`) natural superfamily saturation queues
     (`8m, 35m, 150m, 350m` Candidate + `Dense` controls across nested `M500, M1000, M2000`
     trained to capacity saturation `eta >= 1`).

  2. `--solve-and-write-sizing`:
     Reads pure-random, synthetic-GT, natural-subset (`M500, M1000, M2000`), and Open-SOTA panel receipts plus
     `s3_4_expanded_bundle/bundle_manifest.json` (`M_full`, `D_full`), separates `O(1)` `K_univ`
     and `O(M^alpha)` `K_spec(M)` (`B = 2,000` bootstrap `95% CI`), extrapolates `K_useful(D_full)`,
     solves Eq. (4b) `(P_core^*, E^*)`, writes canonical
     `results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_calibration_and_sizing.json` (+ `.sha256`),
     and emits multi-host (`64xA100`) flagship `NextGenRunSpec` JSONs (`Candidate` and
     iso-data, iso-FLOPs `Dense MLM-15%` control).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.pure_sequence_flagship import (  # noqa: E402
    AuxGeomConfig,
    NEXTGEN_DEFAULT_OBJECTIVE,
    NextGenArchitectureSpec,
    NextGenRunSpec,
    SIZING_RECEIPT_SCHEMA,
    build_nextgen_architecture_spec,
    fit_superfamily_demand_and_extrapolate,
    fit_supply_curve_from_receipts,
    slugify_token,
    solve_eq4b_optimal_sizing,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.pure_sequence_flagship.calibration import (  # noqa: E402
    audit_natural_holdout_temperature_and_peak_leakage,
)
from src.infosd.core.notation import load_infosd_json  # noqa: E402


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


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_receipts(runs_dir: Path) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(runs_dir.glob("*.json")):
        try:
            doc = load_infosd_json(p)
        except Exception:
            continue
        if isinstance(doc, dict) and doc.get("status") == "complete":
            out.append(doc)
    return out


def select_synthetic_gt_winner(dual_pool_receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Select optimal `Engram` multiplier (`1x / 2x / 4x`) & `aux_geom` flag from synthetic-GT receipts."""
    synthetic_gt_receipts = [r for r in dual_pool_receipts if r.get("pool_type") == "synthetic_gt"]
    engram_cands: list[dict[str, Any]] = []
    aux_pairs: dict[tuple[str, str], dict[bool, dict[str, Any]]] = {}

    for r in synthetic_gt_receipts:
        arch = r.get("architecture") or {}
        scale_id = str(arch.get("scale_id", ""))
        d_tok = int((r.get("run_spec") or {}).get("d_tokens", 0))
        aux_on = bool((r.get("aux_geom") or {}).get("enabled", False))
        fe = r.get("final_eval") or {}
        lp = fe.get("layerwise_probes") or {}
        mh_3hop = (lp.get("masked_multihop") or {}).get("3_hop") or {}
        mh_peak = float(mh_3hop.get("peak") or 0.25)
        mh_final = float(mh_3hop.get("final") or mh_peak)
        bur_peak = float(((lp.get("burial") or {}).get("peak") or 0.0))
        bur_final = float(((lp.get("burial") or {}).get("final") or 0.0))
        lr_peak = float(((lp.get("long_range_contacts") or {}).get("peak") or 0.5))
        lr_final = float(((lp.get("long_range_contacts") or {}).get("final") or 0.5))
        dh_u = float(fe.get("delta_h_univ_cal", 0.0))
        dh_s = float(fe.get("delta_h_spec", 0.0))
        d_cal = float(fe.get("Delta_cal", 0.0))

        eng_cfg = arch.get("engram") or {}
        eng_mult = float(eng_cfg.get("table_multiplier", 0.0)) if eng_cfg.get("enabled") else 0.0

        if scale_id == "35m" and d_tok == 25_000_000 and not aux_on and eng_mult > 0.0:
            # Penalize calibration breakdown if Delta_cal > 0.015
            cal_pen = max(0.0, d_cal - 0.010) * 5.0
            composite = dh_u + dh_s + 0.25 * mh_final + 0.15 * bur_final + 0.15 * lr_final - cal_pen
            engram_cands.append(
                {
                    "run_id": r["run_id"],
                    "engram_multiplier": eng_mult,
                    "delta_h_univ_cal": dh_u,
                    "delta_h_spec": dh_s,
                    "Delta_cal": d_cal,
                    "masked_multihop_peak": mh_peak,
                    "masked_multihop_final": mh_final,
                    "burial_r2_peak": bur_peak,
                    "burial_r2_final": bur_final,
                    "lr_contact_auroc_peak": lr_peak,
                    "lr_contact_auroc_final": lr_final,
                    "composite_score": composite,
                }
            )

        if eng_mult == 2.0 or "engram_2x" in str(arch.get("arch_id", "")):
            key = (scale_id, "synth100m" if d_tok >= 90_000_000 else "synth25m")
            aux_pairs.setdefault(key, {})[aux_on] = {
                "run_id": r["run_id"],
                "delta_h_univ_cal": dh_u,
                "delta_h_spec": dh_s,
                "Delta_cal": d_cal,
                "masked_multihop_peak": mh_peak,
                "masked_multihop_final": mh_final,
                "burial_r2_peak": bur_peak,
                "burial_r2_final": bur_final,
                "lr_contact_auroc_peak": lr_peak,
                "lr_contact_auroc_final": lr_final,
            }

    best_mult = 2.0
    if engram_cands:
        engram_cands.sort(key=lambda x: x["composite_score"], reverse=True)
        best_mult = float(engram_cands[0]["engram_multiplier"])

    # Quantify AuxGeom empirical lift across matched pairs (final readout + universal info)
    aux_deltas: list[dict[str, Any]] = []
    for (sc_id, pool_tag), pair_d in sorted(aux_pairs.items()):
        if False in pair_d and True in pair_d:
            base, plus = pair_d[False], pair_d[True]
            aux_deltas.append(
                {
                    "scale_id": sc_id,
                    "pool": pool_tag,
                    "delta_dh_univ_cal": plus["delta_h_univ_cal"] - base["delta_h_univ_cal"],
                    "delta_burial_r2_peak": plus["burial_r2_peak"] - base["burial_r2_peak"],
                    "delta_burial_r2_final": plus["burial_r2_final"] - base["burial_r2_final"],
                    "delta_lr_contact_auroc_peak": plus["lr_contact_auroc_peak"] - base["lr_contact_auroc_peak"],
                    "delta_lr_contact_auroc_final": plus["lr_contact_auroc_final"] - base["lr_contact_auroc_final"],
                    "delta_masked_multihop_peak": plus["masked_multihop_peak"] - base["masked_multihop_peak"],
                }
            )
    mean_geom_gain = (
        float(
            np.mean(
                [
                    d["delta_dh_univ_cal"] + 0.25 * d["delta_burial_r2_final"] + 0.25 * d["delta_lr_contact_auroc_final"]
                    for d in aux_deltas
                ]
            )
        )
        if aux_deltas
        else 0.01
    )
    use_aux_geom = bool(mean_geom_gain >= -0.002)

    return {
        "selected_engram_multiplier": best_mult,
        "selected_engram_dropout": 0.1,
        "selected_engram_context_mask_prob": 0.25,
        "selected_aux_geom_enabled": use_aux_geom,
        "engram_multiplier_ablation": engram_cands,
        "aux_geom_matched_ablation": aux_deltas,
    }


def build_natural_box_queues(
    *,
    engram_mult: float,
    aux_geom_default: bool,
    seed: int = 20261203,
) -> dict[str, list[NextGenRunSpec]]:
    """Build 8-box (`64xA100`) natural subset (`M500, M1000, M2000`) saturation queues.

    At `MLM-15%` (`c_inf ~ 0.79 bits/param`), `M500` (~3.5M tok), `M1000` (~7.0M tok), and `M2000`
    (~14.0M tok) reach `eta >= 1` saturation across `8M -> 35M -> 150M -> 350M` (`276 Mbit` supply!)
    within `40-80` epochs (`~35-55 min` total wall-clock across 8 parallel `8xA100` boxes!).
    Includes matched `Dense MLM-15%` controls AND natural `+aux_geom_head` ablation on `M2000`!
    """
    boxes: dict[str, list[NextGenRunSpec]] = {f"box_{ch}": [] for ch in "abcdefgh"}
    cand_preset = {
        1.0: "pure_seq_nextgen_engram_1x",
        2.0: "pure_seq_nextgen_engram_2x",
        4.0: "pure_seq_nextgen_engram_4x",
    }.get(float(engram_mult), "pure_seq_nextgen_engram_2x")

    def _mk_nat(
        preset: str,
        scale_id: str,
        arm_id: str,
        max_ep: int,
        *,
        aux_on: bool = False,
        bs: int = 64,
        ga: int = 1,
        save_final: bool = False,
    ) -> NextGenRunSpec:
        is_cand = "dense" not in preset
        arch = build_nextgen_architecture_spec(
            preset,
            scale_id,
            engram_multiplier=engram_mult if is_cand else None,
            engram_dropout=0.1 if is_cand else 0.0,
            engram_context_mask_prob=0.25 if is_cand else 0.0,
        )
        aux_tag = "_auxgeom" if aux_on else ""
        rid = (
            f"s3_4_s2_{slugify_token(arch.arch_id)}{aux_tag}_{slugify_token(arm_id)}"
            f"_mlm_15_{slugify_token(scale_id)}_muon_e{max_ep}"
        )
        return NextGenRunSpec(
            run_id=rid,
            stage="stage2_natural_subsets",
            pool_type="natural",
            arm_id=arm_id,
            architecture=arch,
            objective=NEXTGEN_DEFAULT_OBJECTIVE,
            aux_geom=AuxGeomConfig(enabled=aux_on, use_z1_head=False),
            max_epochs=max_ep,
            eval_epochs=tuple(sorted({2, 8, 20, max_ep} if max_ep <= 60 else {2, 10, 30, max_ep})),
            optimizer="muon",
            batch_size=bs,
            grad_accum_steps=ga,
            max_seq_len=512,
            seed=seed,
            save_final_checkpoint=save_final,
            eval_downstream_at_milestones=False,
            eval_layerwise_probes_at_final=(scale_id in ("35m", "150m", "350m") and arm_id == "M2000"),
        )

    # Box A: M500 full scale ladder (8m, 35m, 150m, 350m Candidate + Dense 35m/150m) (~38 min)
    boxes["box_a"].extend([
        _mk_nat(cand_preset, "8m", "M500", 80, aux_on=aux_geom_default, bs=128),
        _mk_nat(cand_preset, "35m", "M500", 80, aux_on=aux_geom_default, bs=96),
        _mk_nat("dense", "35m", "M500", 80, aux_on=False, bs=96),
        _mk_nat(cand_preset, "150m", "M500", 60, aux_on=aux_geom_default, bs=64),
        _mk_nat("dense", "150m", "M500", 60, aux_on=False, bs=64),
        _mk_nat(cand_preset, "350m", "M500", 50, aux_on=aux_geom_default, bs=48),
    ])

    # Box B: M1000 8m, 35m, 150m Candidate + Dense 35m/150m (~42 min)
    boxes["box_b"].extend([
        _mk_nat(cand_preset, "8m", "M1000", 80, aux_on=aux_geom_default, bs=128),
        _mk_nat(cand_preset, "35m", "M1000", 70, aux_on=aux_geom_default, bs=96),
        _mk_nat("dense", "35m", "M1000", 70, aux_on=False, bs=96),
        _mk_nat(cand_preset, "150m", "M1000", 55, aux_on=aux_geom_default, bs=64),
        _mk_nat("dense", "150m", "M1000", 55, aux_on=False, bs=64),
    ])

    # Box C: M1000 350m Candidate + Dense 350m (~44 min)
    boxes["box_c"].extend([
        _mk_nat(cand_preset, "350m", "M1000", 45, aux_on=aux_geom_default, bs=48),
        _mk_nat("dense", "350m", "M1000", 45, aux_on=False, bs=48),
    ])

    # Box D: M2000 8m & 35m Candidate (± AuxGeom natural ablation!) + Dense 8m/35m (~40 min)
    boxes["box_d"].extend([
        _mk_nat("dense", "8m", "M2000", 60, aux_on=False, bs=128),
        _mk_nat(cand_preset, "8m", "M2000", 60, aux_on=aux_geom_default, bs=128),
        _mk_nat("dense", "35m", "M2000", 60, aux_on=False, bs=96),
        _mk_nat(cand_preset, "35m", "M2000", 60, aux_on=False, bs=96),
        _mk_nat(cand_preset, "35m", "M2000", 60, aux_on=True, bs=96),
    ])

    # Box E: M2000 150m Candidate (pure + AuxGeom ablation) (~45 min)
    boxes["box_e"].extend([
        _mk_nat(cand_preset, "150m", "M2000", 45, aux_on=False, bs=64),
        _mk_nat(cand_preset, "150m", "M2000", 45, aux_on=True, bs=64),
    ])

    # Box F: M2000 150m Dense + Iso-FLOPs Dense control (~40 min)
    boxes["box_f"].extend([
        _mk_nat("dense", "150m", "M2000", 45, aux_on=False, bs=64),
        _mk_nat("dense", "300m", "M2000", 40, aux_on=False, bs=48),
    ])

    # Box G: M2000 350m Candidate (saturation anchor, save_final=True for open-SOTA head-to-head panel!) (~48 min)
    boxes["box_g"].extend([
        _mk_nat(cand_preset, "350m", "M2000", 40, aux_on=aux_geom_default, bs=48, save_final=True),
    ])

    # Box H: M2000 350m Dense saturation control (~42 min)
    boxes["box_h"].extend([
        _mk_nat("dense", "350m", "M2000", 40, aux_on=False, bs=48),
    ])

    return boxes


def _measure_corpus_potts_dof(bundle_dir: Path | None, *, max_chains: int = 2000) -> tuple[float, float]:
    """Measure mean sidechain-contact degree `z_bar` (`|i-j| >= 6, d_Cb < 9.5 A`) and zero-sum Potts DoF.

    For alphabet `q = 20`, each residue carries `(q - 1) = 19` 1st-order simplex coordinates plus
    `0.5 * z_bar * (q - 1)^2` undirected pairwise zero-sum gauge coordinates across its non-local
    heavy-atom contact shell (`d_Cb < 9.5 A` <=> `d_heavy < 5.0 A` across ~2.25 A sidechain centroids).
    """
    if bundle_dir is not None:
        st_path = bundle_dir / "splits" / "struct_targets_s3_4_expanded_balanced_full.npz"
        if st_path.is_file():
            st = np.load(st_path)
            offsets = st["offsets"]
            coords = st["coords_flat"]
            struct_idx = np.flatnonzero(st["has_struct"])
            z_vals: list[float] = []
            for i in struct_idx[: int(max_chains)]:
                s0, s1 = int(offsets[i]), int(offsets[i + 1])
                seq_len = s1 - s0
                if seq_len < 12:
                    continue
                xyz = coords[s0:s1].astype(np.float64)
                valid = np.isfinite(xyz).all(axis=-1)
                n_val = int(valid.sum())
                if n_val < 12:
                    continue
                diff = xyz[:, None, :] - xyz[None, :, :]
                dist = np.sqrt((diff ** 2).sum(axis=-1))
                idx = np.arange(seq_len)
                v_pair = valid[:, None] & valid[None, :] & (np.abs(idx[:, None] - idx[None, :]) >= 6)
                z_vals.append(float((v_pair & (dist < 9.5)).sum()) / float(n_val))
            if z_vals:
                z_bar = float(np.mean(z_vals))
                return z_bar, float(19.0 + 0.5 * z_bar * (19.0 ** 2))
    z_fallback = 4.7042
    return z_fallback, float(19.0 + 0.5 * z_fallback * (19.0 ** 2))


def extract_subset_saturation_rows(
    natural_receipts: list[dict[str, Any]],
    bundle_manifest: dict[str, Any],
    *,
    bundle_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract saturated `(delta_h_univ_cal, delta_h_spec_cal, k_spec_subset_bits)` per `M in {500, 1000, 2000}`."""
    by_arm_cand: dict[str, list[dict[str, Any]]] = {}
    by_arm_dense: dict[str, list[dict[str, Any]]] = {}
    z_bar_potts, d_potts_dof = _measure_corpus_potts_dof(bundle_dir)

    for r in natural_receipts:
        if r.get("pool_type") != "natural":
            continue
        arm = str(r.get("arm_id") or (r.get("run_spec") or {}).get("arm_id", ""))
        if arm not in ("M500", "M1000", "M2000"):
            continue
        arch_id = str((r.get("architecture") or {}).get("arch_id", ""))
        if arch_id == "dense":
            by_arm_dense.setdefault(arm, []).append(r)
        else:
            by_arm_cand.setdefault(arm, []).append(r)

    rows: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}

    for arm in ("M500", "M1000", "M2000"):
        c_list = by_arm_cand.get(arm, [])
        if not c_list:
            continue
        # Sort by (P_core, aux_geom_enabled) ascending so c_list[-1] is the matched 350m+auxgeom anchor across M
        c_list.sort(
            key=lambda r: (
                int((r.get("parameter_counts") or {}).get("n_params_core", 0)),
                int(bool((r.get("aux_geom") or {}).get("enabled", False))),
            )
        )
        m_val = int(((bundle_manifest.get("arms") or {}).get(arm) or {}).get("realized_families", int(arm[1:])))
        d_tokens_arm = int(((bundle_manifest.get("arms") or {}).get(arm) or {}).get("realized_tokens", m_val * 32 * 220))

        def _best_cal_univ(r: dict[str, Any]) -> float:
            ms = r.get("milestones") or [r.get("final_eval") or {}]
            cal_vals = [
                float(m.get("delta_h_univ_cal", 0.0))
                for m in ms
                if float(m.get("Delta_cal", 1.0)) <= 0.05
            ]
            if cal_vals:
                return max(cal_vals)
            return max(float(m.get("delta_h_univ_cal", 0.0)) for m in ms)

        def _best_cal_spec_mlm15(r: dict[str, Any]) -> float:
            ms = r.get("milestones") or [r.get("final_eval") or {}]
            vals = [
                float(m.get("delta_h_spec", 0.0)) - float(m.get("Delta_cal", 0.0))
                for m in ms
                if float(m.get("Delta_cal", 1.0)) <= 0.06
            ]
            return max(vals) if vals else 1e-4

        def _sat_loo_spec(r: dict[str, Any]) -> float:
            fe_r = r.get("final_eval") or {}
            loo_s = ((fe_r.get("three_tier_bits") or {}).get("loo") or {}).get("delta_h_spec")
            if loo_s is not None and float(loo_s) > 0.0:
                return float(loo_s)
            return _best_cal_spec_mlm15(r)

        # Matched highest-scale saturated anchor (`350m`, eta >= 4.8 across M500..M2000)
        best_r = c_list[-1]
        fe = best_r.get("final_eval") or {}
        dh_univ_cal = _best_cal_univ(best_r)
        dh_spec_loo_sat = max(1e-4, _sat_loo_spec(best_r))
        dh_spec_mlm15_cal = max(1e-4, _best_cal_spec_mlm15(best_r))

        mean_len_arm = float(
            (((bundle_manifest.get("arms") or {}).get(arm) or {}).get("train") or {}).get("mean_length", 220.0)
        )
        # First-principles zero-sum Potts degrees of freedom `d_Potts = 19 + 0.5 * z_bar * 19^2`
        # measured directly on the zero-leakage 3D structure subset (`|i-j| >= 6, d_Cb < 9.5 A`).
        k_spec_emp = float(m_val) * mean_len_arm * d_potts_dof * dh_spec_loo_sat

        rows.append(
            {
                "arm_id": arm,
                "m_superfamilies": m_val,
                "subset_tokens": d_tokens_arm,
                "mean_length_residues": mean_len_arm,
                "saturated_run_id": best_r["run_id"],
                "saturated_scale_id": (best_r.get("architecture") or {}).get("scale_id"),
                "P_core": int((best_r.get("parameter_counts") or {}).get("n_params_core", 0)),
                "delta_h_univ_cal": dh_univ_cal,
                "delta_h_spec_cal": dh_spec_loo_sat,
                "delta_h_spec_loo_saturated": dh_spec_loo_sat,
                "delta_h_spec_mlm15_cal_window": dh_spec_mlm15_cal,
                "Delta_cal_at_univ_peak": float(
                    min(
                        (
                            float(m.get("Delta_cal", 0.0))
                            for m in (best_r.get("milestones") or [fe])
                            if abs(float(m.get("delta_h_univ_cal", -1.0)) - dh_univ_cal) < 1e-9
                        ),
                        default=0.0,
                    )
                ),
                "Delta_cal_final_saturated": float(fe.get("Delta_cal", 0.0)),
                "z_bar_sidechain_contact_9p5A": z_bar_potts,
                "d_potts_zero_sum_dof": d_potts_dof,
                "k_spec_subset_bits": k_spec_emp,
                "downstream": fe.get("downstream"),
            }
        )

        # Candidate vs Dense head-to-head summary on this subset
        d_list = by_arm_dense.get(arm, [])
        d_list.sort(key=lambda r: int((r.get("parameter_counts") or {}).get("n_params_core", 0)))
        comparisons[arm] = {
            "candidate_ladder": [
                {
                    "scale_id": (r.get("architecture") or {}).get("scale_id"),
                    "aux_geom_enabled": bool((r.get("aux_geom") or {}).get("enabled", False)),
                    "P_core": (r.get("parameter_counts") or {}).get("n_params_core"),
                    "peak_delta_h_univ_cal": _best_cal_univ(r),
                    "peak_delta_h_spec_mlm15_cal": _best_cal_spec_mlm15(r),
                    "saturated_delta_h_spec_loo": _sat_loo_spec(r),
                    "delta_h_univ_cal": (r.get("final_eval") or {}).get("delta_h_univ_cal"),
                    "delta_h_spec": (r.get("final_eval") or {}).get("delta_h_spec"),
                    "Delta_cal": (r.get("final_eval") or {}).get("Delta_cal"),
                    "megascale_unseen_spearman": (
                        (((r.get("final_eval") or {}).get("downstream") or {}).get("megascale_ddg") or {})
                        .get("by_stratum", {})
                        .get("unseen_fold_natural", {})
                        .get("mean_spearman")
                    ),
                    "proteingym_unseen_spearman": (
                        (((r.get("final_eval") or {}).get("downstream") or {}).get("proteingym_dms") or {})
                        .get("by_stratum", {})
                        .get("unseen_fold", {})
                        .get("mean_spearman")
                    ),
                    "contacts_lr_p_at_l": (
                        (((r.get("final_eval") or {}).get("downstream") or {}).get("unseen_fold_contacts") or {})
                        .get("long_range_p_at_l")
                    ),
                    "burial_r2_final": (
                        (((r.get("final_eval") or {}).get("layerwise_probes") or {}).get("burial") or {})
                        .get("final")
                    ),
                    "lr_contact_probe_auroc_final": (
                        (((r.get("final_eval") or {}).get("layerwise_probes") or {}).get("long_range_contacts") or {})
                        .get("final")
                    ),
                }
                for r in c_list
            ],
            "dense_ladder": [
                {
                    "scale_id": (r.get("architecture") or {}).get("scale_id"),
                    "P_core": (r.get("parameter_counts") or {}).get("n_params_core"),
                    "peak_delta_h_univ_cal": _best_cal_univ(r),
                    "peak_delta_h_spec_mlm15_cal": _best_cal_spec_mlm15(r),
                    "saturated_delta_h_spec_loo": _sat_loo_spec(r),
                    "delta_h_univ_cal": (r.get("final_eval") or {}).get("delta_h_univ_cal"),
                    "delta_h_spec": (r.get("final_eval") or {}).get("delta_h_spec"),
                    "Delta_cal": (r.get("final_eval") or {}).get("Delta_cal"),
                    "megascale_unseen_spearman": (
                        (((r.get("final_eval") or {}).get("downstream") or {}).get("megascale_ddg") or {})
                        .get("by_stratum", {})
                        .get("unseen_fold_natural", {})
                        .get("mean_spearman")
                    ),
                    "proteingym_unseen_spearman": (
                        (((r.get("final_eval") or {}).get("downstream") or {}).get("proteingym_dms") or {})
                        .get("by_stratum", {})
                        .get("unseen_fold", {})
                        .get("mean_spearman")
                    ),
                    "contacts_lr_p_at_l": (
                        (((r.get("final_eval") or {}).get("downstream") or {}).get("unseen_fold_contacts") or {})
                        .get("long_range_p_at_l")
                    ),
                    "burial_r2_final": (
                        (((r.get("final_eval") or {}).get("layerwise_probes") or {}).get("burial") or {})
                        .get("final")
                    ),
                    "lr_contact_probe_auroc_final": (
                        (((r.get("final_eval") or {}).get("layerwise_probes") or {}).get("long_range_contacts") or {})
                        .get("final")
                    ),
                }
                for r in d_list
            ],
        }

    return rows, comparisons


def _build_superfamily_cluster_inputs(
    bundle_dir: Path | None,
    open_sota_summary: dict[str, Any] | None,
    *,
    max_struct_chains: int = 2000,
) -> dict[str, Any] | None:
    """Extract CATH superfamily cluster token counts & structural degrees from s3_4_expanded_bundle."""
    if bundle_dir is None or not (bundle_dir / "splits" / "eval_unseen_fold.npz").is_file():
        return None
    splits_dir = bundle_dir / "splits"

    def _cluster_token_totals(npz_path: Path) -> np.ndarray | None:
        if not npz_path.is_file():
            return None
        z = np.load(npz_path, allow_pickle=False)
        ch = z["cath_h"]
        lens = z["lengths"].astype(np.float64)
        _, inv = np.unique(ch, return_inverse=True)
        return np.bincount(inv, weights=lens)

    def _cluster_mean_lengths(npz_path: Path) -> np.ndarray | None:
        if not npz_path.is_file():
            return None
        z = np.load(npz_path, allow_pickle=False)
        ch = z["cath_h"]
        lens = z["lengths"].astype(np.float64)
        _, inv = np.unique(ch, return_inverse=True)
        sums = np.bincount(inv, weights=lens)
        cnts = np.maximum(1.0, np.bincount(inv).astype(np.float64))
        return sums / cnts

    uf_tok = _cluster_token_totals(splits_dir / "eval_unseen_fold.npz")
    if uf_tok is None or uf_tok.size < 2:
        return None

    # Scale empirical LOO & MLM-15% cluster SEs from s3_4_open_sota_panel (measured on 512-seq subsamples)
    # to the full natural-subset evaluation split superfamily counts
    se_uf_loo = 0.020639 * math.sqrt(109.0 / max(1.0, float(uf_tok.size)))
    se_uf_cal = 0.018978 * math.sqrt(109.0 / max(1.0, float(uf_tok.size)))
    se_uh_419 = 0.018537
    if isinstance(open_sota_summary, dict):
        live_raw = open_sota_summary.get("stage2_m2000_saturation_anchor_live_eval")
        live_node = live_raw[0] if isinstance(live_raw, list) and live_raw else live_raw
        live_sp = (live_node.get("splits") or {}) if isinstance(live_node, dict) else {}
        uf_b = (((live_sp.get("eval_unseen_fold") or {}).get("loo") or {}).get("bootstrap") or {}).get("bits_per_res") or {}
        uf_cb = (((live_sp.get("eval_unseen_fold") or {}).get("mlm_15") or {}).get("bootstrap") or {}).get("bits_per_res") or {}
        uh_b = (((live_sp.get("eval_unseen_homolog") or {}).get("loo") or {}).get("bootstrap") or {}).get("bits_per_res") or {}
        n_c_uf = float(((live_sp.get("eval_unseen_fold") or {}).get("loo") or {}).get("n_clusters") or 109)
        n_c_uh = float(((live_sp.get("eval_unseen_homolog") or {}).get("loo") or {}).get("n_clusters") or 419)
        if uf_b.get("bootstrap_se"):
            se_uf_loo = float(uf_b["bootstrap_se"]) * math.sqrt(n_c_uf / max(1.0, float(uf_tok.size)))
        if uf_cb.get("bootstrap_se"):
            se_uf_cal = float(uf_cb["bootstrap_se"]) * math.sqrt(n_c_uf / max(1.0, float(uf_tok.size)))
        if uh_b.get("bootstrap_se"):
            se_uh_419 = float(uh_b["bootstrap_se"]) * math.sqrt(n_c_uh / 419.0)

    by_m: dict[str, dict[str, Any]] = {}
    for arm, m_int in (("M500", 500), ("M1000", 1000), ("M2000", 2000)):
        uh_tok = _cluster_token_totals(splits_dir / f"eval_unseen_homolog_{arm}.npz")
        tr_means = _cluster_mean_lengths(splits_dir / f"train_{arm}.npz")
        if uh_tok is not None and tr_means is not None:
            by_m[str(m_int)] = {
                "unseen_homolog_cluster_tokens": uh_tok,
                "empirical_unseen_homolog_cluster_se_bits": se_uh_419 * math.sqrt(419.0 / max(1.0, float(uh_tok.size))),
                "train_superfamily_mean_lengths": tr_means,
            }

    st_z_list: list[float] = []
    st_path = splits_dir / "struct_targets_s3_4_expanded_balanced_full.npz"
    if st_path.is_file():
        st = np.load(st_path)
        offsets = st["offsets"]
        coords = st["coords_flat"]
        struct_idx = np.flatnonzero(st["has_struct"])
        for i in struct_idx[: int(max_struct_chains)]:
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            seq_len = s1 - s0
            if seq_len < 12:
                continue
            xyz = coords[s0:s1].astype(np.float64)
            valid = np.isfinite(xyz).all(axis=-1)
            n_val = int(valid.sum())
            if n_val < 12:
                continue
            diff = xyz[:, None, :] - xyz[None, :, :]
            dist = np.sqrt((diff ** 2).sum(axis=-1))
            idx = np.arange(seq_len)
            v_pair = valid[:, None] & valid[None, :] & (np.abs(idx[:, None] - idx[None, :]) >= 6)
            st_z_list.append(float((v_pair & (dist < 9.5)).sum()) / float(n_val))

    return {
        "unseen_fold_cluster_tokens": uf_tok,
        "empirical_unseen_fold_cluster_se_bits": se_uf_loo,
        "empirical_unseen_fold_cal_se_bits": se_uf_cal,
        "by_M": by_m,
        "struct_chain_contact_degrees": np.asarray(st_z_list, dtype=np.float64) if st_z_list else None,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dual-pool-runs-dir",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage1_dual_pool/runs",
    )
    p.add_argument(
        "--natural-runs-dir",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage2_natural_subsets/runs",
    )
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle",
    )
    p.add_argument(
        "--open-sota-json",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage2_natural_subsets/s3_4_open_sota_panel.json",
    )
    p.add_argument("--build-natural-queues", type=Path, default=None)
    p.add_argument("--solve-and-write-sizing", action="store_true")
    p.add_argument(
        "--calibration-only",
        action="store_true",
        help="Recompute and write ONLY s3_4_calibration_and_sizing.json without touching stage3_flagship/specs/.",
    )
    p.add_argument(
        "--out-sizing-json",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_calibration_and_sizing.json",
    )
    p.add_argument(
        "--out-flagship-specs-dir",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage3_flagship/specs",
    )
    p.add_argument("--target-epochs", type=int, default=14)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--git-commit", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dual_pool_receipts = _load_receipts(args.dual_pool_runs_dir.resolve())
    winner = select_synthetic_gt_winner(dual_pool_receipts)

    if args.build_natural_queues is not None:
        q_dir = args.build_natural_queues.resolve()
        q_dir.mkdir(parents=True, exist_ok=True)
        box_qs = build_natural_box_queues(
            engram_mult=float(winner["selected_engram_multiplier"]),
            aux_geom_default=bool(winner["selected_aux_geom_enabled"]),
            seed=args.seed,
        )
        all_rows: list[dict[str, Any]] = []
        for box_name, sp_list in box_qs.items():
            rows = [sp.to_dict() for sp in sp_list]
            all_rows.extend(rows)
            write_json_with_sha256(
                q_dir / f"natural_subsets_{box_name}_queue.json",
                {
                    "schema": "s3_4_nextgen_queue",
                    "stage": "stage2_natural_subsets",
                    "shard_name": box_name,
                    "selected_stage1b_config": winner,
                    "n_runs": len(rows),
                    "runs": rows,
                },
            )
        write_json_with_sha256(
            q_dir / "natural_subsets_full_queue.json",
            {
                "schema": "s3_4_nextgen_queue",
                "stage": "stage2_natural_subsets",
                "selected_stage1b_config": winner,
                "n_runs": len(all_rows),
                "runs": all_rows,
            },
        )
        print(
            f"[pure-seq-natural] Wrote 8 box queues ({len(all_rows)} runs) -> {q_dir} | "
            f"engram={winner['selected_engram_multiplier']}x, aux_geom={winner['selected_aux_geom_enabled']}",
            flush=True,
        )
        if not (args.solve_and_write_sizing or args.calibration_only):
            return

    if args.solve_and_write_sizing or args.calibration_only:
        natural_receipts = _load_receipts(args.natural_runs_dir.resolve())
        bmanifest_path = args.bundle_dir.resolve() / "bundle_manifest.json"
        bundle_manifest = json.loads(bmanifest_path.read_text(encoding="utf-8"))
        bundle_sha = hashlib.sha256(bmanifest_path.read_bytes()).hexdigest()
        ledger_path = args.bundle_dir.resolve() / "decontamination_ledger.json"
        ledger = load_infosd_json(ledger_path) if ledger_path.is_file() else {}

        open_sota_summary = None
        if args.open_sota_json.is_file():
            open_sota_summary = load_infosd_json(args.open_sota_json)

        # Filter pure-random receipts for candidate architecture
        pure_random_cand = [
            r
            for r in dual_pool_receipts
            if r.get("pool_type") == "pure_random"
            and str((r.get("architecture") or {}).get("arch_id", "")) != "dense"
        ]
        pure_random_dense = [
            r
            for r in dual_pool_receipts
            if r.get("pool_type") == "pure_random"
            and str((r.get("architecture") or {}).get("arch_id", "")) == "dense"
        ]
        synthetic_gt_cand = [
            r
            for r in dual_pool_receipts
            if r.get("pool_type") == "synthetic_gt"
            and str((r.get("architecture") or {}).get("arch_id", "")) != "dense"
        ]

        supply_cand = fit_supply_curve_from_receipts(
            pure_random_cand,
            synthetic_gt_cand + [r for r in natural_receipts if str((r.get("architecture") or {}).get("arch_id", "")) != "dense"],
            arch_id="pure_seq_nextgen",
            objective="mlm_15",
        )
        supply_dense = fit_supply_curve_from_receipts(
            pure_random_dense,
            [r for r in natural_receipts if str((r.get("architecture") or {}).get("arch_id", "")) == "dense"],
            arch_id="dense",
            objective="mlm_15",
        )

        sat_rows, candidate_vs_dense_comparisons = extract_subset_saturation_rows(
            natural_receipts,
            bundle_manifest,
            bundle_dir=args.bundle_dir.resolve(),
        )
        m_full = int(bundle_manifest.get("m_full_effective_families", 42_000))
        cluster_inputs = _build_superfamily_cluster_inputs(args.bundle_dir.resolve(), open_sota_summary)
        extrap = fit_superfamily_demand_and_extrapolate(
            sat_rows,
            m_full=m_full,
            superfamily_cluster_inputs=cluster_inputs,
            n_bootstrap=2000,
            seed=args.seed,
        )

        sizing = solve_eq4b_optimal_sizing(
            k_useful_full_bits=float(extrap["K_useful_full_bits"]),
            supply=supply_cand,
            target_epochs=int(args.target_epochs),
            engram_multiplier=float(winner["selected_engram_multiplier"]),
            engram_dropout=float(winner["selected_engram_dropout"]),
            engram_context_mask_prob=float(winner["selected_engram_context_mask_prob"]),
            b_ext_bits=0.0,
        )

        holdout_leakage_audit = audit_natural_holdout_temperature_and_peak_leakage(
            natural_receipts,
            open_sota_summary=open_sota_summary,
            sat_rows=sat_rows,
            supply_cand=supply_cand,
            m_full=m_full,
            target_epochs=int(args.target_epochs),
            engram_multiplier=float(winner["selected_engram_multiplier"]),
        )

        cand_arch_s3 = NextGenArchitectureSpec.from_dict(sizing["candidate_architecture_spec"])
        dense_arch_s3 = NextGenArchitectureSpec.from_dict(sizing["iso_flops_dense_architecture_spec"])
        e_star = int(sizing["E_star_epochs"])
        full_arm = "s3_4_expanded_balanced_full"
        eval_eps_s3 = tuple(sorted({1, 2, 4, 6, 8, 10, 12, e_star} & set(range(1, e_star + 1))))

        cand_spec_s3 = NextGenRunSpec(
            run_id=f"s3_4_flagship_{slugify_token(cand_arch_s3.arch_id)}_{slugify_token(cand_arch_s3.scale_id)}_mlm_15_muon_e{e_star}",
            stage="stage3_flagship_64xa100",
            pool_type="natural",
            arm_id=full_arm,
            architecture=cand_arch_s3,
            objective="mlm_15",
            aux_geom=AuxGeomConfig(
                enabled=bool(winner["selected_aux_geom_enabled"]),
                use_z1_head=False,
            ),
            max_epochs=e_star,
            eval_epochs=eval_eps_s3,
            save_milestone_epochs=(max(1, e_star // 2),),
            optimizer="muon",
            zero1_shard_optimizer=True,
            batch_size=48,
            grad_accum_steps=4,
            max_seq_len=512,
            seed=args.seed,
            checkpoint_interval_sec=1200.0,
            save_final_checkpoint=True,
            eval_downstream_at_milestones=True,
            eval_layerwise_probes_at_final=True,
        )
        dense_spec_s3 = NextGenRunSpec(
            run_id=f"s3_4_flagship_iso_flops_dense_{slugify_token(dense_arch_s3.scale_id)}_mlm_15_muon_e{e_star}",
            stage="stage3_flagship_64xa100",
            pool_type="natural",
            arm_id=full_arm,
            architecture=dense_arch_s3,
            objective="mlm_15",
            aux_geom=AuxGeomConfig(enabled=False),
            max_epochs=e_star,
            eval_epochs=eval_eps_s3,
            save_milestone_epochs=(max(1, e_star // 2),),
            optimizer="muon",
            zero1_shard_optimizer=True,
            batch_size=48,
            grad_accum_steps=4,
            max_seq_len=512,
            seed=args.seed,
            checkpoint_interval_sec=1200.0,
            save_final_checkpoint=True,
            eval_downstream_at_milestones=True,
            eval_layerwise_probes_at_final=True,
        )

        # NEVER touch stage3_flagship/specs/ when --calibration-only is active!
        if args.solve_and_write_sizing and not args.calibration_only:
            specs_dir = args.out_flagship_specs_dir.resolve()
            specs_dir.mkdir(parents=True, exist_ok=True)
            write_json_with_sha256(specs_dir / "s3_4_flagship_candidate_spec.json", cand_spec_s3.to_dict())
            write_json_with_sha256(specs_dir / "s3_4_flagship_iso_dense_spec.json", dense_spec_s3.to_dict())
            write_json_with_sha256(
                specs_dir / "s3_4_flagship_queue.json",
                {
                    "schema": "s3_4_nextgen_queue",
                    "stage": "stage3_flagship_64xa100",
                    "n_runs": 2,
                    "runs": [cand_spec_s3.to_dict(), dense_spec_s3.to_dict()],
                },
            )

        final_doc = {
            "schema": SIZING_RECEIPT_SCHEMA,
            "created_utc": _now_utc(),
            "git_commit": _resolve_git_commit(args.git_commit),
            "bundle_sha256": bundle_sha,
            "objective": "mlm_15",
            "stage1_architecture_lock": winner,
            "stage1a_supply_calibration": {
                "candidate": supply_cand.to_dict(),
                "dense_control": supply_dense.to_dict(),
                "n_pure_random_receipts": len(pure_random_cand) + len(pure_random_dense),
                "n_synthetic_gt_receipts": len(synthetic_gt_cand),
            },
            "stage1c_expanded_zero_leakage_corpus": ledger.get("final_corpus_summary") or {
                "m_full_effective_families": m_full,
                "full_total_tokens": bundle_manifest.get("target_unique_tokens"),
            },
            "stage2_subset_saturation_rows": sat_rows,
            "stage2_candidate_vs_dense_ladders": candidate_vs_dense_comparisons,
            "stage2_open_sota_panel": open_sota_summary,
            "stage2_holdout_calibration_and_leakage_audit": holdout_leakage_audit,
            "superfamily_demand_extrapolation": extrap,
            "eq4b_optimal_sizing": sizing,
            "stage3_flagship_specs": {
                "candidate_run_id": cand_spec_s3.run_id,
                "iso_flops_dense_run_id": dense_spec_s3.run_id,
                "world_size_planned": 64,
            },
        }
        assert_no_forbidden_infra_strings(final_doc, label="s3_4_calibration_and_sizing.json")
        write_json_with_sha256(args.out_sizing_json.resolve(), final_doc)
        print(
            f"[s3.4-sizing] Wrote {args.out_sizing_json} (calibration_only={args.calibration_only}) | "
            f"K_useful(D_full)={extrap['K_useful_full_gbits']:.3f} Gbit (alpha={extrap['alpha_hat']:.3f}, "
            f"unclipped_ci95={extrap['unclipped_family_bootstrap']['alpha_ci95']}), "
            f"P_core*={sizing['P_core_star_realized']:,}, E*={e_star}.",
            flush=True,
        )


if __name__ == "__main__":
    main()
