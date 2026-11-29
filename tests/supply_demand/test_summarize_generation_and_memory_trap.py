"""Unit and real-output regression tests for summarize_generation_and_memory_trap.py."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.capability.supply_demand.summarize_generation_and_memory_trap import (
    MAX_SUMMARY_BYTES,
    assert_clean_summary_payload,
    main,
    sanitize_payload,
    sanitize_relative_path,
    summarize_controlled_generation_af3,
    summarize_evolutionary_memory_trap_3way,
)
from src.capability.core.io import sha256_file
from src.capability.supply_demand.spec import assert_no_forbidden_infra_strings

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("/Data/lzp/plm-capability-boundaries")
RESULTS_DIR = DATA_ROOT / "results" / "extensions" / "supply_demand_phase2_20261128"


def _make_gen_ckpt(
    *,
    campaign_id: str,
    run_id: str,
    checkpoint_id: str,
    scale_id: str,
    objective: str,
    paradigm_display: str,
    decoding_mode: str,
    epoch: int,
    delta_cal: float | None,
    e_max: float | None,
    past_e_max: bool,
    mean_plddt: float,
    mean_ptm: float,
    pass_rate: float,
    mean_h_seq: float,
    reg_rate: float,
    ge50: float,
    ge90: float,
    nov20: float,
    nov30: float | None = None,
    n_samples: int = 4,
    n_af3: int = 4,
) -> dict:
    return {
        "schema": "controlled_generation_checkpoint_eval_v1",
        "campaign_id": campaign_id,
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "arm_id": "synthetic_arm",
        "scale_id": scale_id,
        "objective": objective,
        "paradigm_display": paradigm_display,
        "optimizer": "adamw",
        "decoding_mode": decoding_mode,
        "epoch": epoch,
        "realized_families_M": 64,
        "tokens_seen": 100_000 * max(1, epoch),
        "n_train_sequences": 1000,
        "Delta_cal": delta_cal,
        "Delta_cal_source": "synthetic",
        "calibration_regime": (
            "unknown"
            if delta_cal is None
            else ("calibrated_le_0p25" if delta_cal <= 0.25 else "over_memorized_gt_0p25")
        ),
        "eq4b_stopping": {
            "E_max_safe_epochs": e_max,
            "past_E_max": past_e_max,
            "stopping_regime": (
                "under_capacity" if e_max is None else "over_capacity_early_stop_required"
            ),
        },
        "n_samples": n_samples,
        "n_af3_scored": n_af3,
        "af3_complete": n_af3 == n_samples,
        "structural_confidence": {
            "mean_plddt": mean_plddt,
            "mean_ptm": mean_ptm,
            "structural_confidence_pass_rate": pass_rate,
            "pass_gate": {"min_plddt": 70.0, "min_ptm": 0.5, "min_H_seq_bits": 3.0},
        },
        "sequence_metrics": {
            "mean_H_seq": mean_h_seq,
            "mean_distinct_5mer": 0.95,
            "regular_sequence_rate": reg_rate,
            "mean_native_nll_bits_per_res": 3.5,
        },
        "max_train_seq_id_summary": {
            "mean": ge50 * 0.8,
            "p95": ge50,
            "high_sim_ge_0p50_rate": ge50,
            "high_sim_ge_0p90_rate": ge90,
        },
        "novel_confident_yield": {
            "novel_confident_yield_lt_0p20": nov20,
            "novel_confident_yield_lt_0p30": nov20 if nov30 is None else nov30,
        },
    }


def _make_memory_trap_stratum(
    *,
    n: int,
    n_esm: int,
    potts_ptm: float,
    gemme_ptm: float,
    plm_ptm: float,
    plm_plddt: float,
    fwl_af3_ptm: float,
    fwl_af3_plddt: float,
    fwl_af3_plddt_5cov: float,
    fwl_esm_ptm: float | None = None,
    fwl_esm_plddt: float | None = None,
    plm_t10_gain: float = 0.02,
    stat_t10_gain: float = 0.03,
) -> dict:
    partial = {
        "plm_vs_af3_ptm_given_potts_gemme_H_seq": {
            "rho": fwl_af3_ptm,
            "n": n,
            "residual_df": max(1, n - 4),
            "status": "measured",
        },
        "plm_vs_af3_plddt_given_potts_gemme_H_seq": {
            "rho": fwl_af3_plddt,
            "n": n,
            "residual_df": max(1, n - 4),
            "status": "measured",
        },
        "plm_vs_af3_plddt_given_potts_gemme_profile_H_d5": {
            "rho": fwl_af3_plddt_5cov,
            "n": n,
            "residual_df": max(1, n - 6),
            "status": "measured",
        },
    }
    if fwl_esm_ptm is not None:
        partial["plm_vs_esmfold2_ptm_given_potts_gemme_H_seq"] = {
            "rho": fwl_esm_ptm,
            "n": n_esm,
            "residual_df": max(1, n_esm - 4),
            "status": "measured",
        }
    if fwl_esm_plddt is not None:
        partial["plm_vs_esmfold2_plddt_given_potts_gemme_H_seq"] = {
            "rho": fwl_esm_plddt,
            "n": n_esm,
            "residual_df": max(1, n_esm - 4),
            "status": "measured",
        }

    def _budgets(gain: float) -> dict:
        return {
            "budgets": {
                "top_1_candidate": {
                    "pool_mean": 0.30,
                    "selected_value": 0.30 + gain,
                    "gain_over_random": gain,
                },
                "top_1_over_10": {
                    "pool_mean": 0.30,
                    "selected_mean": 0.30 + gain,
                    "gain_over_random": gain,
                    "oracle_headroom_share": 0.2,
                },
            }
        }

    conc = (
        {
            "status": "measured",
            "n_paired": n_esm,
            "ptm": {
                "spearman_rho": 0.75,
                "pearson_r": 0.71,
                "af3_mean": 0.35,
                "esmfold2_mean": 0.25,
                "mae": 0.11,
                "rmsd": 0.13,
                "mean_signed_diff_af3_minus_esmfold2": 0.10,
            },
            "plddt": {
                "spearman_rho": 0.65,
                "pearson_r": 0.66,
                "af3_mean": 62.0,
                "esmfold2_mean": 52.0,
                "mae": 11.0,
                "rmsd": 13.0,
                "mean_signed_diff_af3_minus_esmfold2": 10.0,
            },
            "pass_gate_agreement": {
                "concordant_fraction": 0.895,
                "af3_pass_rate": 0.10,
                "esmfold2_pass_rate": 0.01,
                "cohen_kappa": 0.04,
            },
        }
        if n_esm > 0
        else {"status": "no_paired_samples", "n_paired": 0}
    )

    return {
        "n_aligned": n,
        "n_domains": 8,
        "n_with_af3": n,
        "n_with_esmfold2": n_esm,
        "n_with_plm_loglik": n,
        "af3_vs_esmfold2_concordance": conc,
        "spearman": {
            "potts_vs_af3_ptm": {"pooled_rho": potts_ptm, "within_domain_mean_rho": potts_ptm},
            "gemme_vs_af3_ptm": {"pooled_rho": gemme_ptm, "within_domain_mean_rho": gemme_ptm},
            "profile_vs_af3_ptm": {"pooled_rho": potts_ptm, "within_domain_mean_rho": potts_ptm},
            "plm_vs_af3_ptm": {"pooled_rho": plm_ptm, "within_domain_mean_rho": plm_ptm},
            "plm_vs_af3_plddt": {"pooled_rho": plm_plddt, "within_domain_mean_rho": plm_plddt},
            "plm_vs_potts": {"pooled_rho": 0.05, "within_domain_mean_rho": 0.05},
        },
        "partial_spearman": partial,
        "top_1_over_k_selection": {
            "af3_ptm": {
                "Potts_Hamiltonian": _budgets(stat_t10_gain),
                "GEMME": _budgets(stat_t10_gain),
                "Profile": _budgets(stat_t10_gain),
                "PLM_native_loglik": _budgets(plm_t10_gain),
            },
            "af3_plddt": {
                "Potts_Hamiltonian": _budgets(stat_t10_gain),
                "GEMME": _budgets(stat_t10_gain),
                "Profile": _budgets(stat_t10_gain),
                "PLM_native_loglik": _budgets(plm_t10_gain),
            },
        },
    }


def test_cli_help_succeeds() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/capability/supply_demand/summarize_generation_and_memory_trap.py"),
            "--help",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--output-root" in proc.stdout
    assert "--results-dir" in proc.stdout


def test_path_sanitization_and_guardrails() -> None:
    raw_mnt = "/mnt/c20250608/liuzipeng/results/controlled_generation_eval_t0p7/p2_uniref50_240m/af3/af3_scores.jsonl"
    cleaned = sanitize_relative_path(raw_mnt)
    assert cleaned == "output/controlled_generation_eval_t0p7/p2_uniref50_240m/af3/af3_scores.jsonl"
    assert "/mnt/" not in cleaned

    raw_data = "/Data/lzp/plm-capability-boundaries/output/memory_trap_eval/memory_trap_summary.json"
    assert sanitize_relative_path(raw_data) == "output/memory_trap_eval/memory_trap_summary.json"

    nested = sanitize_payload({"path": raw_mnt, "items": [raw_data, None, 3.14]})
    assert_clean_summary_payload(nested, label="sanitized_test")

    with pytest.raises(ValueError, match="forbidden"):
        assert_clean_summary_payload({"host": "worker-0"}, label="bad_infra")

    with pytest.raises(ValueError, match="unsanitized absolute"):
        assert_clean_summary_payload({"raw": raw_mnt}, label="bad_path")

    with pytest.raises(ValueError, match="exceeds"):
        assert_clean_summary_payload({"blob": "x" * (MAX_SUMMARY_BYTES + 10)}, label="too_big")


def test_synthetic_controlled_generation_and_entropy_gate(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    camp_t1 = out_root / "controlled_generation_eval" / "probing_trajectories"
    camp_t07 = out_root / "controlled_generation_eval_t0p7" / "probing_trajectories"
    for camp_dir in (camp_t1, camp_t07):
        (camp_dir / "samples").mkdir(parents=True)
        (camp_dir / "af3").mkdir(parents=True)

    # T=1.0: AR trajectory crossing Delta_cal=0.25 + MLM-15% with missing Delta_cal (must stay null!) + Gibbs20
    ckpts_t1 = [
        _make_gen_ckpt(
            campaign_id="probing_trajectories",
            run_id="probe_ar_35m",
            checkpoint_id="probe_ar_35m_e0010",
            scale_id="35m",
            objective="ar",
            paradigm_display="AR",
            decoding_mode="ancestral_ar",
            epoch=10,
            delta_cal=0.05,
            e_max=20.0,
            past_e_max=False,
            mean_plddt=55.0,
            mean_ptm=0.35,
            pass_rate=0.25,
            mean_h_seq=3.8,
            reg_rate=1.0,
            ge50=0.0,
            ge90=0.0,
            nov20=0.25,
        ),
        _make_gen_ckpt(
            campaign_id="probing_trajectories",
            run_id="probe_ar_35m",
            checkpoint_id="probe_ar_35m_e0150",
            scale_id="35m",
            objective="ar",
            paradigm_display="AR",
            decoding_mode="ancestral_ar",
            epoch=150,
            delta_cal=15.0,
            e_max=20.0,
            past_e_max=True,
            mean_plddt=38.0,
            mean_ptm=0.23,
            pass_rate=0.0,
            mean_h_seq=3.9,
            reg_rate=1.0,
            ge50=0.75,
            ge90=0.50,
            nov20=0.0,
        ),
        _make_gen_ckpt(
            campaign_id="probing_trajectories",
            run_id="probe_mlm_35m",
            checkpoint_id="probe_mlm_35m_e0010",
            scale_id="35m",
            objective="mlm_15",
            paradigm_display="MLM-15%",
            decoding_mode="uniform_unmask_64",
            epoch=10,
            delta_cal=None,  # Missing Delta_cal MUST stay None!
            e_max=None,
            past_e_max=False,
            mean_plddt=72.0,
            mean_ptm=0.45,
            pass_rate=0.0,
            mean_h_seq=1.8,
            reg_rate=0.25,
            ge50=0.0,
            ge90=0.0,
            nov20=0.0,
        ),
        _make_gen_ckpt(
            campaign_id="probing_trajectories",
            run_id="probe_mlm_35m",
            checkpoint_id="probe_mlm_35m_e0010",
            scale_id="35m",
            objective="mlm_15",
            paradigm_display="MLM-15%",
            decoding_mode="uniform_unmask_64_gibbs_20",
            epoch=10,
            delta_cal=None,
            e_max=None,
            past_e_max=False,
            mean_plddt=50.0,
            mean_ptm=0.28,
            pass_rate=0.0,
            mean_h_seq=3.6,
            reg_rate=1.0,
            ge50=0.0,
            ge90=0.0,
            nov20=0.0,
        ),
    ]
    (camp_t1 / "generation_eval_summary.json").write_text(json.dumps({"checkpoints": ckpts_t1}))
    (camp_t07 / "generation_eval_summary.json").write_text(json.dumps({"checkpoints": ckpts_t1[:2]}))

    # Write sample-level JSONL + af3_scores.jsonl (with raw /mnt/c20250608 cif_path) to verify entropy gate!
    sample_rows = [
        {"seq_id": "s1", "paradigm_display": "MLM-15%", "decoding_mode": "uniform_unmask_64", "H_seq": 1.5},
        {"seq_id": "s2", "paradigm_display": "MLM-15%", "decoding_mode": "uniform_unmask_64", "H_seq": 2.1},
        {"seq_id": "s3", "paradigm_display": "MLM-15%", "decoding_mode": "uniform_unmask_64", "H_seq": 3.5},
        {"seq_id": "s4", "paradigm_display": "AR", "decoding_mode": "ancestral_ar", "H_seq": 3.7},
    ]
    af3_rows = [
        {"seq_id": "s1", "plddt": 85.0, "ptm": 0.65, "cif_path": "/mnt/c20250608/u/s1.cif"},
        {"seq_id": "s2", "plddt": 82.0, "ptm": 0.60, "cif_path": "/mnt/c20250608/u/s2.cif"},
        {"seq_id": "s3", "plddt": 75.0, "ptm": 0.55, "cif_path": "/mnt/c20250608/u/s3.cif"},
        {"seq_id": "s4", "plddt": 76.0, "ptm": 0.58, "cif_path": "/mnt/c20250608/u/s4.cif"},
    ]
    (camp_t1 / "samples" / "s.jsonl").write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n")
    (camp_t1 / "af3" / "af3_scores.jsonl").write_text("\n".join(json.dumps(r) for r in af3_rows) + "\n")

    summary = summarize_controlled_generation_af3(out_root)
    assert_clean_summary_payload(summary, label="synthetic_gen")

    inv_t1 = summary["overall_inventory"]["by_regime"]["T_1p0"]
    assert inv_t1["n_primary_checkpoints"] == 3  # Gibbs20 excluded from primary count!
    assert inv_t1["n_checkpoint_modes"] == 4
    assert inv_t1["n_missing_delta_cal"] == 1
    assert inv_t1["by_calibration_regime"]["Delta_cal_missing"]["n_checkpoints"] == 1

    # Missing Delta_cal preserved as None in trajectory series
    mlm_traj = summary["delta_cal_redline_and_eq4b_turnover"]["probing_trajectories_e0_to_e300"]["T_1p0"][
        "probe_mlm_35m"
    ]
    assert mlm_traj["final_checkpoint"]["Delta_cal"] is None

    # AR trajectory peaks while Delta_cal <= 0.25 and collapses past E_max
    ar_traj = summary["delta_cal_redline_and_eq4b_turnover"]["probing_trajectories_e0_to_e300"]["T_1p0"][
        "probe_ar_35m"
    ]
    assert ar_traj["first_epoch_Delta_cal_gt_0p25"] == 150
    assert ar_traj["peak_novel_confident_yield_lt_0p20"]["epoch"] == 10
    assert ar_traj["peak_novel_confident_yield_lt_0p20"]["within_delta_cal_redline"] is True

    # Sample-level entropy gate catches 2/3 (66.67%) MLM-15% ungated passes as H_seq < 3.0!
    mlm_gate = summary["entropy_gate_audit_H_seq_ge_3p0"]["sample_level_ungated_vs_gated_audit"]["T_1p0"][
        "by_paradigm_and_decoding_mode"
    ]["MLM-15%__uniform_unmask_64"]
    assert mlm_gate["ungated_af3_pass_count"] == 3
    assert mlm_gate["gated_pass_count"] == 1
    assert mlm_gate["rejected_low_entropy_af3_passes"] == 2
    assert mlm_gate["false_positive_rejection_share"] == pytest.approx(2 / 3, abs=1e-4)


def test_synthetic_memory_trap_and_cli_roundtrip(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    gen_dir = out_root / "controlled_generation_eval" / "p2_uniref50_240m"
    mt_dir = out_root / "memory_trap_eval"
    gen_dir.mkdir(parents=True)
    mt_dir.mkdir(parents=True)

    # Provide Delta_cal for 2 of the 3 trio checkpoints, leaving MLM-15% missing -> must stay null!
    gen_ckpts = [
        _make_gen_ckpt(
            campaign_id="p2_uniref50_240m",
            run_id="p2_u50_240m_ar_35m_e25",
            checkpoint_id="p2_u50_240m_ar_35m_e25_final",
            scale_id="35m",
            objective="ar",
            paradigm_display="AR",
            decoding_mode="ancestral_ar",
            epoch=25,
            delta_cal=0.0177,
            e_max=21.59,
            past_e_max=True,
            mean_plddt=43.0,
            mean_ptm=0.25,
            pass_rate=0.0,
            mean_h_seq=3.9,
            reg_rate=1.0,
            ge50=0.0,
            ge90=0.0,
            nov20=0.0,
        ),
        _make_gen_ckpt(
            campaign_id="p2_uniref50_240m",
            run_id="p2_u50_240m_oa_uniform_35m_e25",
            checkpoint_id="p2_u50_240m_oa_uniform_35m_e25_final",
            scale_id="35m",
            objective="oa_uniform",
            paradigm_display="MDM",
            decoding_mode="uniform_unmask_64",
            epoch=25,
            delta_cal=0.0001,
            e_max=None,
            past_e_max=False,
            mean_plddt=44.0,
            mean_ptm=0.26,
            pass_rate=0.05,
            mean_h_seq=3.8,
            reg_rate=1.0,
            ge50=0.0,
            ge90=0.0,
            nov20=0.05,
        ),
    ]
    (gen_dir / "generation_eval_summary.json").write_text(json.dumps({"checkpoints": gen_ckpts}))

    def _model_entry(n: int, n_esm: int, fwl_ptm: float, fwl_plddt: float, fwl_esm_ptm: float | None = None) -> dict:
        st_lt20 = _make_memory_trap_stratum(
            n=n,
            n_esm=n_esm,
            potts_ptm=0.10,
            gemme_ptm=0.11,
            plm_ptm=0.15,
            plm_plddt=0.20,
            fwl_af3_ptm=fwl_ptm,
            fwl_af3_plddt=fwl_plddt,
            fwl_af3_plddt_5cov=fwl_plddt - 0.01,
            fwl_esm_ptm=fwl_esm_ptm,
            fwl_esm_plddt=fwl_esm_ptm,
        )
        return {
            "n_candidates_total": n,
            "n_candidates_aligned": n,
            "n_candidates_refused": 0,
            "stratum_counts": {"lt_0p20": n},
            "overall_af3_vs_esmfold2_concordance": st_lt20["af3_vs_esmfold2_concordance"],
            "strata": {"lt_0p20": st_lt20, "whole_pool": st_lt20},
        }

    whole_st = _make_memory_trap_stratum(
        n=500,
        n_esm=200,
        potts_ptm=0.15,
        gemme_ptm=0.16,
        plm_ptm=0.12,
        plm_plddt=0.18,
        fwl_af3_ptm=0.10,
        fwl_af3_plddt=0.11,
        fwl_af3_plddt_5cov=0.10,
        fwl_esm_ptm=0.35,
        fwl_esm_plddt=0.32,
    )
    mt_raw = {
        "schema": "three_way_memory_trap_eval_v1",
        "n_candidates_total": 500,
        "n_candidates_aligned": 500,
        "n_candidates_refused": 0,
        "stratum_counts": {"lt_0p20": 500},
        "overall_af3_vs_esmfold2_concordance": whole_st["af3_vs_esmfold2_concordance"],
        "strata": {"lt_0p20": whole_st, "whole_pool": whole_st},
        "by_model": {
            "p2_u50_240m_ar_35m_e25_final": _model_entry(100, 0, 0.0485, 0.0088),
            "p2_u50_240m_mlm_15_35m_e25_final": _model_entry(100, 0, 0.0835, 0.0594),
            "p2_u50_240m_oa_uniform_35m_e25_final": _model_entry(100, 0, 0.1376, 0.1949),
            "progen3-3b-bfloat16": _model_entry(200, 200, 0.1903, 0.1113, fwl_esm_ptm=0.4694),
        },
    }
    (mt_dir / "memory_trap_summary.json").write_text(json.dumps(mt_raw))

    trap = summarize_evolutionary_memory_trap_3way(out_root)
    assert_clean_summary_payload(trap, label="synthetic_trap")

    # Open model and missing controlled model strictly keep Delta_cal = None
    assert trap["by_model"]["progen3-3b-bfloat16"]["Delta_cal"] is None
    assert trap["by_model"]["p2_u50_240m_mlm_15_35m_e25_final"]["Delta_cal"] is None
    assert trap["by_model"]["p2_u50_240m_ar_35m_e25_final"]["Delta_cal"] == pytest.approx(0.0177)
    assert trap["by_model"]["p2_u50_240m_oa_uniform_35m_e25_final"]["Delta_cal"] == pytest.approx(0.0001)

    trio = trap["matched_comparisons"]["uniref50_240m_35m_e25_trio"]["lt_0p20_no_homolog_highlight"]
    assert trio["fwl_af3_plddt_given_potts_gemme_H_seq"]["AR"] == pytest.approx(0.0088)
    assert trio["fwl_af3_plddt_given_potts_gemme_H_seq"]["MLM-15%"] == pytest.approx(0.0594)
    assert trio["fwl_af3_plddt_given_potts_gemme_H_seq"]["MDM"] == pytest.approx(0.1949)

    bias_p3 = trap["af3_vs_esmfold2_concordance"]["circular_plm_validator_bias_audit"][
        "by_open_model_exact_paired"
    ]["progen3-3b-bfloat16"]["lt_0p20"]
    assert bias_p3["n_exact_paired"] == 200
    assert bias_p3["esmfold2_to_af3_ptm_ratio"] == pytest.approx(0.4694 / 0.1903, abs=1e-2)

    # Full CLI round-trip writing JSON + .sha256 sidecars
    res_dir = tmp_path / "results"
    rc = main(["--output-root", str(out_root), "--results-dir", str(res_dir)])
    assert rc == 0
    for fname in (
        "controlled_generation_af3_summary.json",
        "evolutionary_memory_trap_3way_summary.json",
    ):
        fpath = res_dir / fname
        spath = res_dir / f"{fname}.sha256"
        assert fpath.is_file() and spath.is_file()
        assert fpath.stat().st_size < MAX_SUMMARY_BYTES
        assert spath.read_text().strip() == f"{sha256_file(fpath)}  {fname}"


@pytest.mark.skipif(
    not (RESULTS_DIR / "controlled_generation_af3_summary.json").is_file(),
    reason="Published Phase-2 AF3 generation & memory-trap summaries not present locally",
)
def test_published_real_summaries_integrity_and_key_findings() -> None:
    gen_path = RESULTS_DIR / "controlled_generation_af3_summary.json"
    trap_path = RESULTS_DIR / "evolutionary_memory_trap_3way_summary.json"

    for p in (gen_path, trap_path):
        assert p.stat().st_size < MAX_SUMMARY_BYTES
        sha_path = p.with_name(p.name + ".sha256")
        assert sha_path.is_file()
        assert sha_path.read_text(encoding="utf-8").strip() == f"{sha256_file(p)}  {p.name}"
        payload = json.loads(p.read_text(encoding="utf-8"))
        assert_no_forbidden_infra_strings(payload, label=p.name)
        assert_clean_summary_payload(payload, label=p.name)

    gen = json.loads(gen_path.read_text(encoding="utf-8"))
    inv = gen["overall_inventory"]
    assert inv["total_af3_scored"] == 25_962
    assert len(inv["by_regime"]["T_1p0"]["campaigns"]) == 7
    assert len(inv["by_regime"]["T_0p7"]["campaigns"]) == 3

    plag = gen["delta_cal_redline_and_eq4b_turnover"]["over_memorization_plagiarism_contrast"]
    ar_50_lo, ar_50_hi = plag["natural_corpus_high_plagiarism_ar_T1p0"]["ge_0p50_range"]
    ar_90_lo, ar_90_hi = plag["natural_corpus_high_plagiarism_ar_T1p0"]["ge_0p90_range"]
    assert 0.51 <= ar_50_lo <= 0.52 and 0.84 <= ar_50_hi <= 0.85
    assert 0.31 <= ar_90_lo <= 0.32 and 0.76 <= ar_90_hi <= 0.77
    assert plag["natural_corpus_matched_mdm_and_mlm_T1p0"]["mdm_max_ge_0p50"] == 0.0
    assert plag["natural_corpus_matched_mdm_and_mlm_T1p0"]["mlm_15_max_ge_0p50"] == 0.0

    mlm_t07_gate = gen["entropy_gate_audit_H_seq_ge_3p0"]["sample_level_ungated_vs_gated_audit"][
        "T_0p7"
    ]["by_paradigm_and_decoding_mode"]["MLM-15%__uniform_unmask_64"]
    assert mlm_t07_gate["false_positive_rejection_share"] > 0.95

    trap = json.loads(trap_path.read_text(encoding="utf-8"))
    ov = trap["overview"]
    assert ov["n_candidates_aligned"] == 9792
    assert ov["n_candidates_refused"] == 0
    assert ov["af3_coverage"] == 1.0
    assert ov["n_esmfold2_paired"] == 4800
    assert ov["n_models_total"] == 17

    conc = trap["af3_vs_esmfold2_concordance"]["overall"]
    assert conc["ptm"]["spearman_rho"] == pytest.approx(0.75153, abs=1e-4)
    assert conc["plddt"]["spearman_rho"] == pytest.approx(0.6474, abs=1e-4)
    assert conc["pass_gate_agreement"]["concordant_fraction"] == pytest.approx(0.89458, abs=1e-4)

    for open_mid in ("progen2-medium", "progen3-112m-bfloat16", "progen3-3b-bfloat16", "protgpt2"):
        assert trap["by_model"][open_mid]["Delta_cal"] is None

    trio_hi = trap["matched_comparisons"]["uniref50_240m_35m_e25_trio"][
        "lt_0p20_no_homolog_highlight"
    ]["fwl_af3_plddt_given_potts_gemme_H_seq"]
    assert trio_hi["AR"] == pytest.approx(0.0088, abs=1e-4)
    assert trio_hi["MLM-15%"] == pytest.approx(0.05944, abs=1e-4)
    assert trio_hi["MDM"] == pytest.approx(0.19493, abs=1e-4)
