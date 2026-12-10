"""Fast unit & real-output regression tests for Phase-2 deterministic summary CLIs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.multimodal.summarize_multimodal_supply_demand import summarize_multimodal_suite
from scripts.demand_phase_diagram.summarize_large_scale import summarize_large_scale_suite
from scripts.demand_phase_diagram.summarize_supply_ablations import summarize_supply_ablations
from src.infosd.core.io import assert_no_forbidden_infra_strings

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_SUMMARY_BYTES = 500 * 1024


def _assert_clean_rfc8259_and_size(obj: dict) -> str:
    assert_no_forbidden_infra_strings(obj, label="phase2_summary_test")
    dumped = json.dumps(obj, allow_nan=False)
    assert len(dumped.encode("utf-8")) < MAX_SUMMARY_BYTES
    return dumped


def test_multimodal_summary_synthetic_b_ext_identity(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()

    def _mk_run(mode: str, h_uf: float, h_cal: float, ms_uf: float, extra: dict | None = None) -> dict:
        m = {
            "epoch": 20,
            "tokens_seen": 100000,
            "three_tier_bits": {
                "native": {
                    "H_train": 2.0,
                    "H_unseen_homolog": 3.0,
                    "H_unseen_fold": h_uf,
                    "H_unseen_fold_cal": h_cal,
                    "Delta_cal": h_uf - h_cal,
                    "delta_h_univ": 4.3219 - h_uf,
                    "delta_h_spec": h_uf - 3.0,
                    "delta_h_res": 1.0,
                },
                "temperature_calibration": {
                    "calibrated_bits_per_tok": h_cal,
                    "Delta_cal": h_uf - h_cal,
                },
            },
            "megascale": {
                "by_stratum": {
                    "unseen_fold_natural": {"spearman_mean": ms_uf},
                    "de_novo_design": {"spearman_mean": ms_uf + 0.05},
                }
            },
            "proteingym_milestone": {"assay_mean_spearman": 0.1},
        }
        if extra:
            m.update(extra)
        return {
            "run_id": f"mm_{mode}_ar_2m_e200",
            "status": "complete",
            "scale_id": "2m",
            "mode": mode,
            "objective": "ar",
            "epoch_done": 20,
            "parameter_counts": {"n_params_non_embedding": 2_000_000, "n_params_total": 2_010_000},
            "milestones": [m],
        }

    (runs / "mm_pure_seq_ar_2m_e200.json").write_text(json.dumps(_mk_run("pure_seq", 4.10, 4.00, 0.10)))
    sc_run = _mk_run("struct_cond", 3.20, 3.15, 0.22)
    sc_run["milestones"][0]["three_tier_bits"]["b_ext_diagnostics"] = {
        "eval_condition": "Z_true",
        "B_ext_active_at_eval": True,
        "H_unseen_fold_Z_true": 3.20,
        "H_unseen_fold_Z_empty": 5.10,
        "H_unseen_fold_Z_shuffled": 4.40,
        "b_ext_vs_empty_bits_per_res": 1.90,
        "b_ext_vs_shuffled_bits_per_res": 1.20,
        "b_ext_vs_empty_cal_bits_per_res": 0.95,
        "b_ext_vs_shuffled_cal_bits_per_res": 0.72,
    }
    (runs / "mm_struct_cond_ar_2m_e200.json").write_text(json.dumps(sc_run))
    j2s_run = _mk_run(
        "joint_to_seq",
        3.95,
        3.92,
        0.15,
        extra={
            "contacts": {"long_range_sep_ge_24": {"auroc": 0.62}},
            "seq_to_struct_readout": {
                "three_di_accuracy": 0.35,
                "contact_head_long_range_sep_ge_24": {"auroc": 0.69},
            },
        },
    )
    j2s_run["milestones"][0]["three_tier_bits"]["b_ext_diagnostics"] = {
        "eval_condition": "Z_empty",
        "B_ext_active_at_eval": False,
        "H_unseen_fold_Z_empty": 3.95,
        "H_unseen_fold_Z_true_diagnostic": 3.10,
        "b_ext_conditional_gain_bits_per_res": 0.85,
    }
    (runs / "mm_joint_to_seq_ar_2m_e200.json").write_text(json.dumps(j2s_run))

    rep = summarize_multimodal_suite(tmp_path)
    _assert_clean_rfc8259_and_size(rep)
    assert rep["counts"]["n_runs_total"] == 3
    assert len(rep["paired_struct_cond_vs_pure_seq"]) == 1
    p_sc = rep["paired_struct_cond_vs_pure_seq"][0]["at_matched_epoch"]
    # Exact b_ext = H_uf(pure_seq) - H_uf(struct_cond) AND within-model vs_empty / vs_shuffled
    assert p_sc["b_ext_raw_unseen_fold_bits_per_res"] == pytest.approx(4.10 - 3.20, abs=1e-5)
    assert p_sc["b_ext_cal_unseen_fold_bits_per_res"] == pytest.approx(4.00 - 3.15, abs=1e-5)
    assert p_sc["b_ext_vs_empty_within_model_raw"] == pytest.approx(1.90, abs=1e-5)
    assert p_sc["b_ext_vs_empty_within_model_cal"] == pytest.approx(0.95, abs=1e-5)
    assert p_sc["b_ext_vs_shuffled_within_model_raw"] == pytest.approx(1.20, abs=1e-5)
    assert p_sc["b_ext_vs_shuffled_within_model_cal"] == pytest.approx(0.72, abs=1e-5)
    assert p_sc["delta_megascale_unseen_fold"] == pytest.approx(0.12, abs=1e-5)
    assert len(rep["paired_joint_to_seq_vs_pure_seq"]) == 1
    assert rep["paired_joint_to_seq_vs_pure_seq"][0]["at_matched_epoch"]["b_ext_vs_empty_within_model_raw"] == pytest.approx(
        0.85, abs=1e-5
    )
    assert rep["paired_joint_to_seq_vs_pure_seq"][0]["at_peak_epoch"]["other_peak_seq2struct_3di_acc"] == pytest.approx(
        0.35, abs=1e-5
    )

    # P0.2: Missing Delta_cal in multimodal runs MUST remain None (never proxied by max(0, H_uf - LOG2_20))
    no_cal_run = _mk_run("pure_seq", 12.50, 4.10, 0.05)
    no_cal_run["run_id"] = "mm_pure_seq_ar_8m_e200"
    no_cal_run["scale_id"] = "8m"
    no_cal_run["milestones"][0]["three_tier_bits"]["native"].pop("Delta_cal")
    no_cal_run["milestones"][0]["three_tier_bits"]["native"].pop("H_unseen_fold_cal")
    no_cal_run["milestones"][0]["three_tier_bits"].pop("temperature_calibration")
    (runs / "mm_pure_seq_ar_8m_e200.json").write_text(json.dumps(no_cal_run))
    rep2 = summarize_multimodal_suite(tmp_path)
    r8 = [r for r in rep2["runs"] if r["scale_id"] == "8m"][0]
    assert r8["final"]["H_unseen_fold"] == pytest.approx(12.50)
    assert r8["final"]["Delta_cal"] is None


def test_supply_ablations_synthetic_vocab_and_muon_identities(tmp_path: Path) -> None:
    ablation_runs_dir = tmp_path / "supply_stage1" / "runs"
    natural_muon_runs_dir = tmp_path / "supply_stage2_muon" / "runs"
    ablation_runs_dir.mkdir(parents=True)
    natural_muon_runs_dir.mkdir(parents=True)

    # Vocab run with high embedding fraction (P_ne=500k, P_tot=2.5M -> c_tot == c_ne * 0.2)
    (ablation_runs_dir / "sup_vocab_tripeptide8000_0p5m_r4p0.json").write_text(
        json.dumps(
            {
                "run_id": "sup_vocab_tripeptide8000_0p5m_r4p0",
                "track": "vocab",
                "status": "complete",
                "paradigm": "ar",
                "optimizer": "adamw",
                "vocab_mode": "tripeptide8000",
                "vocab_size": 8000,
                "kmer_size": 3,
                "scale_id": "0.5m",
                "multiplier": 4.0,
                "epoch_done": 1500,
                "max_epochs": 1500,
                "n_params_non_embedding": 500_000,
                "n_params_embedding": 2_000_000,
                "n_params_total": 2_500_000,
                "final_eval": {"bits_per_non_emb_param": 13.5},
                "exposures": [{"epoch": 20, "bits_per_non_emb_param": 0.1}],
            }
        )
    )
    for opt, c_val in (("adamw", 2.80), ("muon", 2.94)):
        (ablation_runs_dir / f"sup_opt_{opt}_ar_0p5m_r1p0.json").write_text(
            json.dumps(
                {
                    "run_id": f"sup_opt_{opt}_ar_0p5m_r1p0",
                    "track": "optimizer",
                    "status": "complete",
                    "paradigm": "ar",
                    "optimizer": opt,
                    "vocab_mode": "aa20",
                    "vocab_size": 20,
                    "kmer_size": 1,
                    "scale_id": "0.5m",
                    "multiplier": 1.0,
                    "epoch_done": 1500,
                    "max_epochs": 1500,
                    "n_params_non_embedding": 500_000,
                    "n_params_embedding": 5_000,
                    "n_params_total": 505_000,
                    "final_eval": {"bits_per_non_emb_param": c_val},
                    "exposures": [{"epoch": 10, "bits_per_non_emb_param": 0.06}],
                }
            )
        )

    rep = summarize_supply_ablations(tmp_path / "supply_stage1", tmp_path / "supply_stage2_muon")
    _assert_clean_rfc8259_and_size(rep)
    tri = [v for v in rep["axis2_vocabulary_granularity"]["by_vocab"] if v["vocab_mode"] == "tripeptide8000"][0]
    sc = tri["by_scale"]["0.5m"]
    assert sc["max_c_non_emb_bpp"] == pytest.approx(13.5)
    assert sc["max_c_total_bpp"] == pytest.approx(13.5 * 500_000 / 2_500_000, abs=1e-5)
    pair = rep["axis1_muon_vs_adamw"]["stage1_paired"][0]
    assert pair["muon_to_adamw_c_ratio"] == pytest.approx(2.94 / 2.80, abs=1e-4)


def test_large_scale_summary_clamps_negative_random_supply_noise(tmp_path: Path) -> None:
    rdir = tmp_path / "runs"
    rdir.mkdir()
    (rdir / "s2lg_test_mlm_150m.json").write_text(
        json.dumps(
            {
                "run_id": "s2lg_test_mlm_150m",
                "status": "in_progress",
                "arm_id": "M2372_all_cath",
                "scale_id": "150m",
                "objective": "mlm_15",
                "epoch_done": 5,
                "parameter_counts": {"n_params_non_embedding": 150_000_000},
                "corpus_stats": {"n_train_tokens": 25_000_000},
                "milestones": [
                    {
                        "epoch": 5,
                        "tokens_seen": 125_000_000,
                        "three_tier_bits": {
                            "H_train": 3.9,
                            "H_unseen_homolog": 3.95,
                            "H_unseen_fold": 4.05,
                            "delta_h_univ": 0.27,
                            "delta_h_spec": 0.10,
                            "delta_h_res": 0.05,
                            "temperature_calibration": {"H_unseen_fold_calibrated": 4.04, "Delta_cal_bits": 0.01},
                        },
                    }
                ],
            }
        )
    )
    random_supply_summary = REPO_ROOT / "output/stage1_wsd/stage1_combined_wave3_summary.json"
    rep = summarize_large_scale_suite(tmp_path, random_supply_summary_path=random_supply_summary if random_supply_summary.is_file() else None)
    _assert_clean_rfc8259_and_size(rep)
    pt = rep["runs"][0]["trajectory"][0]
    if pt["stage1_c_eff_bpp"] is not None:
        assert pt["stage1_c_eff_bpp"] >= 0.0
        assert pt["stage1_b_param_supply_mbits"] >= 0.0


