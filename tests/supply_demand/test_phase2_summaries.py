"""Fast unit & real-output regression tests for Phase-2 deterministic summary CLIs."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scripts.capability.multimodal.summarize_multimodal_supply_demand import summarize_multimodal_suite
from scripts.capability.open_model_audit.summarize_open_model_audit import summarize_open_model_audit
from scripts.capability.probing.summarize_layerwise_probing import build_summary as summarize_layerwise_probing
from scripts.capability.supply_demand.summarize_large_scale import summarize_large_scale_suite
from scripts.capability.supply_demand.summarize_supply_ablations import summarize_supply_ablations
from src.capability.supply_demand.production_criteria import synthesize_production_criteria
from src.capability.supply_demand.spec import assert_no_forbidden_infra_strings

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
    s1 = tmp_path / "supply_stage1" / "runs"
    s2 = tmp_path / "supply_stage2_muon" / "runs"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)

    # Vocab run with high embedding fraction (P_ne=500k, P_tot=2.5M -> c_tot == c_ne * 0.2)
    (s1 / "sup_vocab_tripeptide8000_0p5m_r4p0.json").write_text(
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
        (s1 / f"sup_opt_{opt}_ar_0p5m_r1p0.json").write_text(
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


def test_large_scale_summary_clamps_negative_stage1_noise(tmp_path: Path) -> None:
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
    s1 = REPO_ROOT / "output/stage1_wsd/stage1_combined_wave3_summary.json"
    rep = summarize_large_scale_suite(tmp_path, stage1_summary_path=s1 if s1.is_file() else None)
    _assert_clean_rfc8259_and_size(rep)
    pt = rep["runs"][0]["trajectory"][0]
    if pt["stage1_c_eff_bpp"] is not None:
        assert pt["stage1_c_eff_bpp"] >= 0.0
        assert pt["stage1_b_param_supply_mbits"] >= 0.0


def test_real_synced_phase2_suites_if_present() -> None:
    s1 = REPO_ROOT / "output/stage1_wsd/stage1_combined_wave3_summary.json"
    if not s1.is_file():
        pytest.skip("Local Stage-1/Phase-2 outputs not staged")

    if (REPO_ROOT / "output/multimodal_3d/runs").is_dir():
        mm = summarize_multimodal_suite(
            REPO_ROOT / "output/multimodal_3d",
            bundle_manifest_path=REPO_ROOT / "output/multimodal_3d_bundle/bundle_manifest.json",
        )
        _assert_clean_rfc8259_and_size(mm)
        assert mm["counts"]["n_runs_total"] >= 30
        assert len(mm["paired_struct_cond_vs_pure_seq"]) >= 10
        cov = mm["b_ext_extraction_coverage"]
        assert cov["struct_cond_b_ext_vs_empty_raw_non_null"] == cov["struct_cond_milestones"]
        assert cov["struct_cond_b_ext_vs_shuffled_raw_non_null"] == cov["struct_cond_milestones"]
        assert cov["joint_to_seq_b_ext_vs_empty_raw_non_null"] == cov["joint_to_seq_milestones"]
        assert mm["internal_foldseek_unseen_fold"]["n_sequences"] == 2570
        assert mm["external_downstream_filtered"]["verified_zero_overlap"] is True

    if (REPO_ROOT / "output/supply_stage1/runs").is_dir():
        sa = summarize_supply_ablations(
            REPO_ROOT / "output/supply_stage1",
            REPO_ROOT / "output/supply_stage2_muon",
            stage1_baseline_summary=s1,
            stage2_baseline_summary=REPO_ROOT / "output/stage2_inversion/stage2_wave3_analysis_summary.json",
        )
        _assert_clean_rfc8259_and_size(sa)
        assert sa["counts"]["n_supply_stage1_runs"] >= 30
        # Verify c_total == c_non_emb * P_ne / P_tot on all vocab runs
        for r in sa["stage1_ablation_runs"]:
            if r["c_non_emb_bpp"] is not None and r["c_total_bpp"] is not None and r["n_params_total"] > 0:
                expected = r["c_non_emb_bpp"] * (r["n_params_non_embedding"] / r["n_params_total"])
                assert math.isclose(r["c_total_bpp"], expected, rel_tol=1e-3, abs_tol=2e-4)

    if (REPO_ROOT / "output/stage2_large_25m/runs").is_dir():
        ls = summarize_large_scale_suite(REPO_ROOT / "output/stage2_large_25m", stage1_summary_path=s1)
        _assert_clean_rfc8259_and_size(ls)
        assert ls["counts"]["n_runs_total"] >= 6
        for r in ls["runs"]:
            for pt in r["trajectory"]:
                if pt["stage1_c_eff_bpp"] is not None:
                    assert pt["stage1_c_eff_bpp"] >= 0.0

    if (REPO_ROOT / "output/open_model_audit").is_dir():
        op = summarize_open_model_audit(REPO_ROOT / "output/open_model_audit")
        _assert_clean_rfc8259_and_size(op)
        assert op["counts"]["n_models_total"] >= 25

    if (REPO_ROOT / "output/probing_all43/checkpoints").is_dir() and (
        REPO_ROOT / "output/probing_trajectories/checkpoints"
    ).is_dir():
        pr = summarize_layerwise_probing(REPO_ROOT / "output/probing_all43", REPO_ROOT / "output/probing_trajectories")
        _assert_clean_rfc8259_and_size(pr)
        assert pr["counts"]["n_endpoints_all43"] == 43

    pc = synthesize_production_criteria(
        stage1_summary_path=s1,
        stage2_summary_path=REPO_ROOT / "output/stage2_inversion/stage2_wave3_analysis_summary.json",
        stage2_bundle_manifest_path=REPO_ROOT / "output/stage2_bundle/bundle_manifest.json",
        probing_dir=REPO_ROOT / "output/probing_all43",
        stage2_large_dir=REPO_ROOT / "output/stage2_large_25m",
        open_model_audit_dir=REPO_ROOT / "output/open_model_audit",
        multimodal_3d_dir=REPO_ROOT / "output/multimodal_3d",
        supply_stage1_dir=REPO_ROOT / "output/supply_stage1",
        supply_ablations_dir=REPO_ROOT / "output/supply_stage2_muon",
    )
    _assert_clean_rfc8259_and_size(pc)
    for k in ("stage2_large_25m", "open_model_audit", "multimodal_3d", "supply_stage1", "supply_ablations"):
        assert pc["optional_suites"][k]["status"] == "ingested"
        assert pc["optional_suites"][k]["n_files"] > 0
    assert all(r["final_H_unseen_fold"] is not None for r in pc["optional_suites"]["stage2_large_25m"]["records"])
    assert all(r["final_Delta_cal"] is not None for r in pc["optional_suites"]["supply_ablations"]["records"])
    assert all(r["c_non_emb_bpp"] is not None for r in pc["optional_suites"]["supply_stage1"]["records"])
    # P0.3: open_model_audit must exclude audit_summary.json and only count genuine open_model_audit_report_v1 models
    assert all(r.get("model_id") is not None for r in pc["optional_suites"]["open_model_audit"]["records"])
    assert pc["optional_suites"]["open_model_audit"]["n_files"] == 32
