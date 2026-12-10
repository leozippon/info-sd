#!/usr/bin/env python3
"""Seal blind pre-registered Eq. (4b) prospective forecast for the 240M-token UniRef50 campaign.

Freezes random-supply calibrated ``c_mem(O, E)`` curves and ``K_useful`` demand estimates
(cross-fold ``K_univ`` vs seen-family ``K_univ + K_spec``) BEFORE any 240M-token UniRef50
training begins, writing ``preregistered_eq4b_uniref50_240m_forecast.json`` + ``.sha256``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.supply_demand.corpus import sha256_file  # noqa: E402
from src.infosd.supply_demand.production_criteria import (  # noqa: E402
    DEFAULT_K_FAM_PROFILE_BITS,
    DEFAULT_K_UNIV_BITS,
    DEFAULT_K_UNIV_RANGE_BITS,
    ObjectiveSupplyProfile,
    compute_objective_phase_boundary,
    compute_safe_stopping_horizon,
    default_supply_profiles,
    estimate_k_useful_bits,
    load_calibrated_supply_profiles,
)
from src.infosd.supply_demand.spec import SCALE_SPECS, objective_display_name  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402

PREREG_FORECAST_SCHEMA = "plm_preregistered_eq4b_uniref50_240m_forecast_v1"
DEFAULT_RANDOM_SUPPLY_SUMMARY = Path(
    "/Data/lzp/plm-capability-boundaries/output/stage1_wsd/stage1_combined_wave3_summary.json"
)
DEFAULT_DELTA_CAL_STOP_THRESHOLD_BITS: float = 0.25


def compute_preregistered_eq4b_forecast(
    *,
    supply_profiles: dict[str, ObjectiveSupplyProfile],
    n_uniref50_clusters: int = 1_100_000,
    total_aa_tokens: int = 240_000_000,
    k_univ_bits: float = DEFAULT_K_UNIV_BITS,
    k_univ_range_bits: tuple[float, float] = DEFAULT_K_UNIV_RANGE_BITS,
    k_fam_bits: float = DEFAULT_K_FAM_PROFILE_BITS,
    effective_family_sublinear_alpha: float = 0.75,
    delta_cal_threshold_bits: float = DEFAULT_DELTA_CAL_STOP_THRESHOLD_BITS,
    random_supply_summary_path: Path | None = None,
    random_supply_summary_sha256: str | None = None,
) -> dict[str, Any]:
    """Compute sealed prospective Eq. (4a)-(4b) predictions for {8m, 35m, 150m} x {AR, MLM-15%, MDM}."""
    m_clusters = int(n_uniref50_clusters)
    # Effective independent family count accounting for sublinear cross-family motif sharing
    m_eff_sublinear = max(1, int(round(float(m_clusters) ** float(effective_family_sublinear_alpha))))
    k_cross = estimate_k_useful_bits(
        m_clusters,
        "cross_fold_physics",
        k_univ_bits=float(k_univ_bits),
    )
    k_in_fam_linear = estimate_k_useful_bits(
        m_clusters,
        "in_family_fitness",
        k_univ_bits=float(k_univ_bits),
        k_fam_bits=float(k_fam_bits),
    )
    k_in_fam_sublinear = estimate_k_useful_bits(
        m_eff_sublinear,
        "in_family_fitness",
        k_univ_bits=float(k_univ_bits),
        k_fam_bits=float(k_fam_bits),
    )

    scale_horizons: tuple[tuple[str, int, tuple[int, ...]], ...] = (
        ("8m", 25, (1, 2, 5, 8, 10, 12, 15, 20, 25)),
        ("35m", 25, (1, 2, 5, 8, 10, 12, 15, 20, 25)),
        ("150m", 20, (1, 2, 5, 8, 10, 12, 15, 20)),
    )

    predictions: list[dict[str, Any]] = []
    for scale_id, max_epochs, milestones in scale_horizons:
        p_non_emb = float(SCALE_SPECS[scale_id].exact_non_embedding_params)
        phase_cross = compute_objective_phase_boundary(
            p_non_emb,
            k_cross["K_useful_bits"],
            supply_profiles=supply_profiles,
            planned_epochs=float(max_epochs),
        )
        phase_in_fam = compute_objective_phase_boundary(
            p_non_emb,
            k_in_fam_sublinear["K_useful_bits"],
            supply_profiles=supply_profiles,
            planned_epochs=float(max_epochs),
        )

        for obj in ("ar", "mlm_15", "oa_uniform"):
            prof = supply_profiles[obj]
            stop_cross_mid = compute_safe_stopping_horizon(
                p_non_emb,
                float(k_univ_bits),
                obj,
                supply_profiles=supply_profiles,
            )
            stop_cross_lo = compute_safe_stopping_horizon(
                p_non_emb,
                float(k_univ_range_bits[0]),
                obj,
                supply_profiles=supply_profiles,
            )
            stop_cross_hi = compute_safe_stopping_horizon(
                p_non_emb,
                float(k_univ_range_bits[1]),
                obj,
                supply_profiles=supply_profiles,
            )
            stop_in_fam_sub = compute_safe_stopping_horizon(
                p_non_emb,
                k_in_fam_sublinear["K_useful_bits"],
                obj,
                supply_profiles=supply_profiles,
            )
            stop_in_fam_lin = compute_safe_stopping_horizon(
                p_non_emb,
                k_in_fam_linear["K_useful_bits"],
                obj,
                supply_profiles=supply_profiles,
            )

            e_max_mid = stop_cross_mid["E_max_safe_epochs"]
            e_max_lo = stop_cross_lo["E_max_safe_epochs"]
            e_max_hi = stop_cross_hi["E_max_safe_epochs"]

            # Predict whether Delta_cal > 0.25 bits/res triggers within planned max_epochs:
            # Occurs when residual supply c_mem(O, E) * P overtakes K_univ within [1, max_epochs].
            crosses_delta_cal_within_horizon = (
                e_max_mid is not None and float(e_max_mid) <= float(max_epochs)
            )
            # Snap recommended prospective stopping milestone for Eq. (4b) vs fixed baselines
            if e_max_mid is None:
                eq4b_stop_milestone = int(max_epochs)
            else:
                le_ms = [m for m in milestones if float(m) <= float(e_max_mid)]
                eq4b_stop_milestone = int(le_ms[-1]) if le_ms else int(milestones[0])

            predictions.append(
                {
                    "scale_id": scale_id,
                    "n_params_non_emb": int(p_non_emb),
                    "objective": obj,
                    "paradigm_display": objective_display_name(obj),
                    "planned_max_epochs": int(max_epochs),
                    "planned_total_tokens": int(max_epochs) * int(total_aa_tokens),
                    "milestones": list(milestones),
                    "eta_cross_fold": float(prof.c_inf_bpp * p_non_emb / float(k_univ_bits)),
                    "eta_in_family_sublinear": float(
                        prof.c_inf_bpp * p_non_emb / float(k_in_fam_sublinear["K_useful_bits"])
                    ),
                    "eta_in_family_linear": float(
                        prof.c_inf_bpp * p_non_emb / float(k_in_fam_linear["K_useful_bits"])
                    ),
                    "cross_fold_eq4b": {
                        "E_max_central_epochs": e_max_mid,
                        "E_max_sensitivity_band_epochs": [e_max_lo, e_max_hi],
                        "stopping_regime": stop_cross_mid["stopping_regime"],
                        "predicted_delta_cal_gt_0p25_within_horizon": bool(
                            crosses_delta_cal_within_horizon
                        ),
                        "predicted_delta_cal_crossing_epoch_band": (
                            [e_max_lo, e_max_hi] if crosses_delta_cal_within_horizon else None
                        ),
                        "recommended_eq4b_stop_milestone": int(eq4b_stop_milestone),
                        "recommended_objective_for_scale": phase_cross["recommended_objective"],
                    },
                    "in_family_eq4b": {
                        "E_max_sublinear_epochs": stop_in_fam_sub["E_max_safe_epochs"],
                        "stopping_regime_sublinear": stop_in_fam_sub["stopping_regime"],
                        "E_max_linear_epochs": stop_in_fam_lin["E_max_safe_epochs"],
                        "stopping_regime_linear": stop_in_fam_lin["stopping_regime"],
                        "recommended_objective_for_scale": phase_in_fam["recommended_objective"],
                    },
                    "fixed_epoch_baselines_comparison": {
                        "fixed_e5_risk": (
                            "safe"
                            if (e_max_mid is None or 5.0 <= float(e_max_mid))
                            else "over_capacity_miscalibration_risk"
                        ),
                        "fixed_e10_risk": (
                            "safe"
                            if (e_max_mid is None or 10.0 <= float(e_max_mid))
                            else "over_capacity_miscalibration_risk"
                        ),
                        "fixed_final_epoch_risk": (
                            "safe"
                            if (e_max_mid is None or float(max_epochs) <= float(e_max_mid))
                            else "over_capacity_miscalibration_risk"
                        ),
                    },
                }
            )

    payload = {
        "schema": PREREG_FORECAST_SCHEMA,
        "status": "blind_preregistered_before_training",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus_spec": {
            "corpus_id": "uniref50_240m",
            "n_uniref50_clusters": m_clusters,
            "total_aa_tokens": int(total_aa_tokens),
            "effective_sublinear_families": m_eff_sublinear,
            "effective_family_sublinear_alpha": float(effective_family_sublinear_alpha),
        },
        "frozen_supply_inputs": {
            "stage1_summary_path": str(random_supply_summary_path) if random_supply_summary_path is not None else None,
            "stage1_summary_sha256": random_supply_summary_sha256,
            "profiles": {k: v.to_dict() for k, v in sorted(supply_profiles.items())},
        },
        "frozen_demand_inputs": {
            "delta_cal_redline_bits_per_res": float(delta_cal_threshold_bits),
            "K_univ_central_bits": float(k_univ_bits),
            "K_univ_sensitivity_range_bits": [float(k_univ_range_bits[0]), float(k_univ_range_bits[1])],
            "cross_fold_physics": k_cross,
            "in_family_fitness_sublinear": k_in_fam_sublinear,
            "in_family_fitness_linear": k_in_fam_linear,
        },
        "preregistered_hypotheses": [
            {
                "id": "H1_under_capacity_8m_control",
                "statement": (
                    "On 240M-token UniRef50, 8M is strongly under-capacity for in-family proteome demand "
                    "(eta_in_family << 0.3) and remains calibration-safe across E=1..25 for MLM-15% and MDM, "
                    "while AR achieves highest useful bits/param on seen-family without early blowup."
                ),
            },
            {
                "id": "H2_cross_fold_eq4b_turnover_35m_150m",
                "statement": (
                    "For 35M and 150M AR, cross-fold eta_AR >> 1 implies Delta_cal > 0.25 bits/res onset "
                    "near the prospective Eq. (4b) E_max band on unseen_fold, whereas MLM-15% and MDM "
                    "(E_mem >> 25) remain calibrated (Delta_cal < 0.05) through full training."
                ),
            },
            {
                "id": "H3_eq4b_stopping_beats_fixed_epoch",
                "statement": (
                    "Prospective Eq. (4b) stopping avoids unseen-fold Delta_cal blowup and preserves "
                    "unseen_fold / de_novo MegaScale & ProteinGym Spearman compared to fixed E=20/25 training."
                ),
            },
        ],
        "predictions": predictions,
    }
    assert_no_forbidden_infra_strings(payload, label=PREREG_FORECAST_SCHEMA)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination path (e.g. .../preregistered_eq4b_uniref50_240m_forecast.json)",
    )
    p.add_argument(
        "--random-supply-summary",
        type=Path,
        default=DEFAULT_RANDOM_SUPPLY_SUMMARY,
        help="Frozen random-supply summary JSON for empirical c_mem(O, E) calibration.",
    )
    p.add_argument(
        "--use-theory-reference-fallback",
        action="store_true",
        help="Explicitly allow theory-doc reference supply profiles if --random-supply-summary is absent.",
    )
    p.add_argument("--n-uniref50-clusters", type=int, default=1_100_000)
    p.add_argument("--total-aa-tokens", type=int, default=240_000_000)
    p.add_argument("--k-univ-bits", type=float, default=DEFAULT_K_UNIV_BITS)
    p.add_argument("--k-fam-bits", type=float, default=DEFAULT_K_FAM_PROFILE_BITS)
    p.add_argument("--sublinear-alpha", type=float, default=0.75)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    random_supply_path = Path(args.random_supply_summary)
    random_supply_sha: str | None = None
    if random_supply_path.is_file():
        supply_profiles = load_calibrated_supply_profiles(random_supply_path)
        random_supply_sha = sha256_file(random_supply_path)
    elif args.use_theory_reference_fallback:
        supply_profiles = default_supply_profiles()
        random_supply_path = None
    else:
        raise FileNotFoundError(
            f"Random-supply summary not found at {random_supply_path}; pass --random-supply-summary or "
            "--use-theory-reference-fallback explicitly."
        )

    payload = compute_preregistered_eq4b_forecast(
        supply_profiles=supply_profiles,
        n_uniref50_clusters=int(args.n_uniref50_clusters),
        total_aa_tokens=int(args.total_aa_tokens),
        k_univ_bits=float(args.k_univ_bits),
        k_fam_bits=float(args.k_fam_bits),
        effective_family_sublinear_alpha=float(args.sublinear_alpha),
        random_supply_summary_path=random_supply_path,
        random_supply_summary_sha256=random_supply_sha,
    )
    json.dumps(payload, sort_keys=True, allow_nan=False)
    digest = write_json_with_sha256(args.out, payload)
    print(
        f"[eq4b-prereg] Sealed blind pre-registered forecast ({len(payload['predictions'])} cells) "
        f"-> {args.out} (sha256={digest[:16]}...)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
