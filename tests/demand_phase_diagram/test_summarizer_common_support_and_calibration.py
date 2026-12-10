"""Focused unit & real-artifact verification tests for common-support FWL, paired bootstrap, OOF calibration, and pure-sequence sizing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.supply_calibration.run_multimodal_supply_suite import (
    _compute_deduplicated_write_dynamics,
    compute_optimizer_endpoint_paired_contrasts,
)
from scripts.supply_calibration.summarize_architecture_supply_suite import (
    _estimate_onset_epochs,
)
from scripts.demand_phase_diagram.run_explicit_evolutionary_benchmark import (
    compute_2fold_oof_temperature_calibration,
)
from scripts.af3_audit.summarize_multimodal_af3_results import (
    _aggregate_group,
)
from scripts.demand_phase_diagram.summarize_generation_and_memory_trap import (
    compute_paired_common_support_fwl_with_bootstrap,
)
from src.infosd.core.io import sha256_file, assert_no_forbidden_infra_strings
from src.infosd.open_model_audit.metrics import (
    compute_length_matched_ipw_weights,
    reweight_split_summary_to_target_length,
)
from src.infosd.pure_sequence_flagship.calibration import (
    evaluate_superfamily_2fold_oof_temperature_calibration,
    fit_superfamily_demand_and_extrapolate,
)
from src.infosd.supply_demand.panmodal_b_ext import (
    ROW_ORIGIN_ARCHITECTURALLY_UNDEFINED,
    ROW_ORIGIN_CONTROLLED_REFERENCE,
    ROW_ORIGIN_OPEN_MODEL_MEASURED,
    classify_panmodal_row_origin,
)

REPO_ROOT = Path("/Data/lzp/plm-capability-boundaries")


def test_paired_common_support_fwl_ignores_unpaired_af3_rows() -> None:
    """3.3: FWL ratio & paired bootstrap CIs must strictly ignore unpaired AF3-only rows."""
    rng = np.random.default_rng(20261206)
    rows: list[dict[str, Any]] = []
    # 48 paired items with moderate AF3 correlation and stronger ESMFold2 correlation
    for i in range(48):
        dom = f"dom_{i % 4}"
        potts = float(rng.normal())
        gemme = float(rng.normal())
        h_seq = 3.8 + 0.1 * float(rng.normal())
        latent = float(rng.normal())
        plm = 0.5 * potts + 0.8 * latent + 0.2 * float(rng.normal())
        af3_ptm = 0.55 + 0.08 * potts + 0.06 * latent + 0.05 * float(rng.normal())
        esm_ptm = 0.60 + 0.08 * potts + 0.12 * latent + 0.04 * float(rng.normal())
        rows.append(
            {
                "aligned": True,
                "domain": dom,
                "potts_score": potts,
                "gemme_score": gemme,
                "H_seq": h_seq,
                "plm_loglik_bits_per_res": plm,
                "af3_ptm": af3_ptm,
                "af3_plddt": 70.0 + 20.0 * af3_ptm,
                "esmfold2_ptm": esm_ptm,
                "esmfold2_plddt": 72.0 + 20.0 * esm_ptm,
            }
        )

    res_paired_only = compute_paired_common_support_fwl_with_bootstrap(rows, n_bootstrap=200, seed=42)
    assert res_paired_only is not None
    assert res_paired_only["n_paired"] == 48

    # Append 60 AF3-only rows (esmfold2=None) with anti-correlated AF3 noise;
    # paired common-support result MUST remain bit-for-bit identical!
    extended = list(rows)
    for i in range(60):
        extended.append(
            {
                "aligned": True,
                "domain": f"dom_{i % 4}",
                "potts_score": float(rng.normal()),
                "gemme_score": float(rng.normal()),
                "H_seq": 3.9,
                "plm_loglik_bits_per_res": float(rng.normal()),
                "af3_ptm": 0.25,
                "af3_plddt": 40.0,
                "esmfold2_ptm": None,
                "esmfold2_plddt": None,
            }
        )
    res_with_unpaired = compute_paired_common_support_fwl_with_bootstrap(extended, n_bootstrap=200, seed=42)
    assert res_with_unpaired == res_paired_only


def test_main_study_af3_discordance_field_name() -> None:
    """3.2: Ensure esmfold2_pass_af3_fail_discordance_rate is explicitly emitted."""
    rows = [
        {"af3_plddt": 80.0, "af3_ptm": 0.70, "legacy_esmfold_plddt": 82.0, "legacy_esmfold_ptm": 0.75, "H_seq": 4.0},
        {"af3_plddt": 55.0, "af3_ptm": 0.35, "legacy_esmfold_plddt": 78.0, "legacy_esmfold_ptm": 0.65, "H_seq": 4.0},
        {"af3_plddt": 45.0, "af3_ptm": 0.30, "legacy_esmfold_plddt": 50.0, "legacy_esmfold_ptm": 0.35, "H_seq": 4.0},
        {"af3_plddt": 75.0, "af3_ptm": 0.60, "legacy_esmfold_plddt": 60.0, "legacy_esmfold_ptm": 0.45, "H_seq": 4.0},
    ]
    agg = _aggregate_group(rows)
    assert agg["esmfold2_pass_af3_fail_discordance_rate"] == pytest.approx(0.25)
    assert agg["esmfold2_pass_rate_comparison"]["esmfold2_pass_af3_fail_discordance_rate"] == pytest.approx(0.25)


def test_length_matched_ipw_and_moment_reweighting_eliminates_length_shift() -> None:
    """3.1: 6-bin IPW & moment reweighting must eliminate 176-vs-90 aa inter-tier length confounding."""
    rng = np.random.default_rng(7)
    ref_lens = rng.choice([85, 130, 176, 220, 310, 420], size=600, p=[0.08, 0.17, 0.30, 0.22, 0.15, 0.08])
    src_lens = rng.choice([85, 130, 176, 220, 310, 420], size=400, p=[0.42, 0.23, 0.12, 0.10, 0.08, 0.05])
    ipw = compute_length_matched_ipw_weights(ref_lens, src_lens)
    assert abs(ipw["reweighted_seq_mean_len"] - float(np.mean(ref_lens))) < 5.0

    # Linear length gradient h(L) = 3.5 - 0.003 * L: shorter split inflates unweighted H unless reweighted
    true_h_src = 3.5 - 0.003 * src_lens.astype(np.float64)
    src_seq_mean_h = float(np.mean(true_h_src))
    src_res_h = float(np.sum(src_lens * true_h_src) / np.sum(src_lens))
    src_mean_l = float(np.mean(src_lens))
    src_res_l = float(np.sum(src_lens * src_lens) / np.sum(src_lens))
    target_res_l = float(np.sum(ref_lens * ref_lens) / np.sum(ref_lens))
    expected_target_h = 3.5 - 0.003 * target_res_l

    reweighted = reweight_split_summary_to_target_length(
        {"bits_per_res": src_res_h, "seq_mean_bits_per_res": src_seq_mean_h},
        source_seq_mean_len=src_mean_l,
        source_res_weighted_len=src_res_l,
        target_res_weighted_len=target_res_l,
    )
    assert reweighted["raw_bits"] == pytest.approx(expected_target_h, abs=1e-6)


def test_panmodal_row_origin_classification() -> None:
    """3.1: Disjoint row_origin classification across open, controlled, and Prime-690M undefined."""
    assert (
        classify_panmodal_row_origin({"model_id": "prime-690m", "modality_subtype": "env_topt_output_head_only"})
        == ROW_ORIGIN_ARCHITECTURALLY_UNDEFINED
    )
    assert (
        classify_panmodal_row_origin({"model_id": "controlled-struct-cond-8m-ar-e200", "modality_subtype": "controlled_struct_cond_3di"})
        == ROW_ORIGIN_CONTROLLED_REFERENCE
    )
    assert (
        classify_panmodal_row_origin({"model_id": "esm3-sm-open-v1", "modality_subtype": "3d_backbone_tokens"})
        == ROW_ORIGIN_OPEN_MODEL_MEASURED
    )


def test_takeoff_abs005_deduplication_and_endpoint_only_bootstrap() -> None:
    """1.1/1.7 & 1.2: Verify E_takeoff_abs005/W_abs005 naming and strictly terminal paired bootstrap."""
    ms_struct = [
        {"epoch": 1, "delta_h_univ_cal": 0.40, "delta_h_res": 0.002},
        {"epoch": 4, "delta_h_univ_cal": 0.78, "delta_h_res": 0.015},
        {"epoch": 20, "delta_h_univ_cal": 0.79, "delta_h_res": 0.080},
    ]
    on_s = _estimate_onset_epochs(ms_struct, pool_type="synthetic_gt")
    assert on_s["E_mem"] is None
    assert on_s["E_takeoff_abs005"] == 20.0
    assert on_s["W_abs005"] == 20.0
    assert "generalization_window_W" not in on_s

    ms_rand = [
        {"epoch": 2, "c_eff_core": 0.02},
        {"epoch": 10, "c_eff_core": 0.06},
        {"epoch": 50, "c_eff_core": 1.40},
    ]
    on_r = _estimate_onset_epochs(ms_rand, pool_type="pure_random")
    assert on_r["E_takeoff_abs005"] == 10.0
    assert on_r["E_mem"] == 50.0  # 5% of 1.40 = 0.07 > 0.06

    doc_s1 = {
        "pool_kind": "synthetic_gt_100m",
        "corpus_stats": {"n_train_tokens": 1_000_000},
        "parameter_breakdown": {"n_params_core": 500_000},
        "write_dynamics": {"E_gen": 2.0, "E_mem": 40.0, "E_mem_is_lower_bound": False, "W": 20.0},
        "trajectory": [
            {"epoch": 2, "three_tier": {"delta_h_res": 0.01, "total_absorbed_bits_per_res": 0.5}},
            {"epoch": 10, "three_tier": {"delta_h_res": 0.06, "total_absorbed_bits_per_res": 0.8}},
            {"epoch": 40, "three_tier": {"delta_h_res": 0.12, "total_absorbed_bits_per_res": 1.0}},
        ],
    }
    dedup = _compute_deduplicated_write_dynamics(doc_s1)
    assert dedup["E_mem"] is None and dedup["W"] is None
    assert dedup["E_takeoff_abs005"] is not None and dedup["W_abs005"] is not None

    # 1.2: Verify intermediate trajectory milestones have ZERO effect on endpoint paired bootstrap
    base_docs = []
    treat_docs = []
    treat_docs_perturbed_traj = []
    for idx, (obj, sc) in enumerate([("ar", "0.5m"), ("ar", "2m"), ("mlm_15", "0.5m"), ("oa_uniform", "2m")]):
        spec_common = {
            "objective": obj,
            "scale_id": sc,
            "d_tokens": 25_000_000,
            "max_epochs": 80,
            "vocab_fusion_arm": "v20_baseline",
            "cond_drop_prob": 0.0,
            "cond_modality": "none",
        }
        b_doc = {
            "run_id": f"base_{idx}",
            "suite": "s1_1_paradigms",
            "pool_kind": "synthetic_gt_100m",
            "run_spec": {**spec_common, "optimizer": "adamw", "precision": "bf16", "weight_decay": 0.01},
            "write_dynamics": {"final_c_eff_core_bits_per_param": 5.0},
            "trajectory": [{"epoch": 10, "three_tier": {"delta_h_univ_cal": 0.50, "Delta_cal": 0.01}}],
            "final_eval": {"three_tier": {"delta_h_univ_cal": 0.70, "delta_h_univ": 0.69, "Delta_cal": 0.01, "delta_h_spec": 0.1, "delta_h_res": 0.02}},
        }
        t_doc = {
            "run_id": f"treat_{idx}",
            "suite": "s1_2_optimizer",
            "pool_kind": "synthetic_gt_100m",
            "run_spec": {**spec_common, "optimizer": "adamw", "precision": "fp32_strict", "weight_decay": 0.01},
            "write_dynamics": {"final_c_eff_core_bits_per_param": 5.1},
            "trajectory": [{"epoch": 10, "three_tier": {"delta_h_univ_cal": 0.51, "Delta_cal": 0.01}}],
            "final_eval": {"three_tier": {"delta_h_univ_cal": 0.72 + 0.01 * idx, "delta_h_univ": 0.71, "Delta_cal": 0.01, "delta_h_spec": 0.1, "delta_h_res": 0.02}},
        }
        t_pert = json.loads(json.dumps(t_doc))
        t_pert["trajectory"] = [
            {"epoch": ep, "three_tier": {"delta_h_univ_cal": -99.0, "Delta_cal": 999.0}}
            for ep in (1, 2, 5, 10, 20, 40)
        ]
        base_docs.append(b_doc)
        treat_docs.append(t_doc)
        treat_docs_perturbed_traj.append(t_pert)

    c1 = compute_optimizer_endpoint_paired_contrasts(treat_docs, baseline_docs=base_docs, n_boot=200, seed=11)
    c2 = compute_optimizer_endpoint_paired_contrasts(treat_docs_perturbed_traj, baseline_docs=base_docs, n_boot=200, seed=11)
    assert c1 == c2
    assert c1 is not None
    fp32_blk = c1["contrasts"]["precision_fp32_strict_vs_bf16"]
    assert fp32_blk["n_independent_model_pairs"] == 4
    assert fp32_blk["milestone_pooling_used"] is False


def test_explicit_evolutionary_two_fold_oof_temperature_calibration() -> None:
    """2.4: Verify residue-level and family-disjoint 2-fold OOF scalar temperature calibration."""
    rng = np.random.default_rng(123)
    potts_lg = []
    prof_lg = []
    tgs = []
    covs = []
    fams = []
    for f_idx in range(8):
        seq_len = 60
        tg = rng.integers(0, 20, size=seq_len, dtype=np.int64)
        base_prof = rng.normal(0.0, 0.7, size=(seq_len, 20)).astype(np.float32)
        base_prof[np.arange(seq_len), tg] += 1.2
        # Overconfident Potts logits (true optimal T* > 1) with genuine epistatic advantage
        base_potts = (base_prof * 1.8).astype(np.float32)
        base_potts[np.arange(seq_len), tg] += 0.5
        potts_lg.append(base_potts)
        prof_lg.append(base_prof)
        tgs.append(tg)
        covs.append(np.ones(seq_len, dtype=bool))
        fams.append(f"1.10.{10 + (f_idx // 2)}.10")

    out = compute_2fold_oof_temperature_calibration(
        potts_lg, prof_lg, tgs, cov_mask_list=covs, family_ids=fams, seed=99, n_boot=200
    )
    comp = out["full_sequence"]["side_by_side_comparison"]
    assert comp["family_disjoint_2fold_oof_calibrated"]["superfamily_overlap_count"] == 0
    assert comp["residue_2fold_oof_calibrated"]["oof_optimism_gap_potts"] >= -1e-9
    assert comp["family_disjoint_2fold_oof_calibrated"]["oof_optimism_gap_potts"] >= -1e-9
    assert comp["family_disjoint_2fold_oof_calibrated"]["H_potts"] < comp["uncalibrated_raw"]["H_potts"]


def test_pure_seq_unclipped_superfamily_bootstrap_and_oof_temperature() -> None:
    """6.2: Verify unclipped_family_bootstrap allows alpha >= 1.0 and superfamily OOF calibration has zero overlap."""
    # Construct synthetic superlinear rows (alpha_true = 1.15 > 1.0)
    rows = []
    for m_val in (500, 1000, 2000):
        k_spec = 1.0e7 * ((m_val / 500.0) ** 1.15)
        rows.append(
            {
                "m_superfamilies": m_val,
                "delta_h_univ_cal": 0.27,
                "delta_h_spec_cal": 0.20 * ((m_val / 500.0) ** 0.15),
                "k_spec_subset_bits": k_spec,
            }
        )
    fit = fit_superfamily_demand_and_extrapolate(rows, m_full=10_000, n_bootstrap=500, seed=20261203)
    assert fit["alpha_hat"] == pytest.approx(1.15, abs=1e-4)
    ub = fit["unclipped_family_bootstrap"]
    assert ub["alpha_clipped"] is False
    assert ub["alpha_ci95"][1] > 1.05
    assert ub["prob_alpha_ge_1"] > 0.90

    # Superfamily-disjoint 2-fold OOF temperature check
    rng = np.random.default_rng(55)
    y = rng.integers(0, 20, size=400, dtype=np.int64)
    z = rng.normal(0.0, 2.2, size=(400, 20))
    z[np.arange(400), y] += 2.5
    sfs = [f"3.40.50.{i // 50}" for i in range(400)]
    oof_t = evaluate_superfamily_2fold_oof_temperature_calibration(z, y, sfs, seed=55)
    assert oof_t["superfamily_overlap_count"] == 0
    assert oof_t["H_cal_oof_superfamily_disjoint"] >= oof_t["H_cal_in_sample"] - 1e-9
    assert oof_t["Delta_cal_oof"] > 0.0


def test_real_regenerated_summaries_provenance_and_invariants() -> None:
    """Verify git_commit, bundle_sha256, .sha256 sidecars, and exact numerical invariants on real canonical outputs."""
    if not (REPO_ROOT / "results/demand_and_phase_transitions").is_dir():
        pytest.skip("Canonical results directory not mounted")

    # 3.3: Paired common-support FWL ratio (~1.83x on n=4,800)
    mt_path = REPO_ROOT / "results/demand_and_phase_transitions/phase_diagram_63/campaign_summaries/evolutionary_memory_trap_3way_summary.json"
    mt = json.loads(mt_path.read_text(encoding="utf-8"))
    assert len(mt["git_commit"]) >= 7 and len(mt["bundle_sha256"]) == 64
    assert_no_forbidden_infra_strings(mt, label="mt_3way")
    audit_33 = mt["af3_vs_esmfold2_concordance"]["circular_plm_validator_bias_audit"]
    whole_pc = audit_33["by_stratum_paired_common_support"]["whole_pool"]
    assert whole_pc["n_paired"] == 4800
    assert 1.80 <= float(whole_pc["esmfold2_to_af3_ptm_ratio"]) <= 1.86
    assert "af3_full_pool_unpaired_n9792" in audit_33

    # 2.6: Stratified memorization breakdown by T=1.0 and T=0.7
    cg_path = REPO_ROOT / "results/demand_and_phase_transitions/phase_diagram_63/campaign_summaries/controlled_generation_af3_summary.json"
    cg = json.loads(cg_path.read_text(encoding="utf-8"))
    bst = cg["stratified_memorization_and_endpoint_breakdown"]["by_sampling_temperature"]
    assert "T_1p0" in bst and "T_0p7" in bst
    for t_key in ("T_1p0", "T_0p7"):
        blk = bst[t_key]
        assert "calibrated_group_mean_Delta_cal_le_0p25" in blk
        assert "over_memorized_group_mean_Delta_cal_gt_0p25" in blk
        assert "severely_overtrained_endpoints" in blk

    # 3.2: Main-study AF3 discordance rate (~15.41%)
    main_study_af3_path = REPO_ROOT / "results/open_model_audit/af3_circularity_audit/s3_2_main_study_af3_summary.json"
    main_study_af3 = json.loads(main_study_af3_path.read_text(encoding="utf-8"))
    assert main_study_af3["overall"]["esmfold2_pass_af3_fail_discordance_rate"] == pytest.approx(0.154102, abs=1e-4)

    # 3.1: Open-PLM audit parallel eq3a_length_matched & dual population headlines + panmodal 232/12/1
    oa_path = REPO_ROOT / "results/open_model_audit/uniref50_bit_absorption/open_plm_audit_summary.json"
    oa = json.loads(oa_path.read_text(encoding="utf-8"))
    pop = oa["population_information_estimates"]
    assert pop["eligible_sampled_population_ht"]["by_model"]["esmc-6b"]["B_total_gbits"] == pytest.approx(13.0102, abs=0.02)
    assert pop["eligible_sampled_population_ht"]["by_model"]["esm2-15b"]["B_total_gbits"] == pytest.approx(12.1538, abs=0.02)
    assert pop["full_database_stratified_extrapolation"]["by_model"]["esmc-6b"]["B_total_gbits"] == pytest.approx(29.1271, abs=0.02)
    assert pop["full_database_stratified_extrapolation"]["by_model"]["esm2-15b"]["B_total_gbits"] == pytest.approx(27.1432, abs=0.02)
    assert "esmc-6b" in oa["eq3a_length_matched"]["by_model"]

    pm_path = REPO_ROOT / "results/open_model_audit/uniref50_bit_absorption/panmodal_b_ext/panmodal_b_ext_summary.json"
    pm = json.loads(pm_path.read_text(encoding="utf-8"))
    assert pm["row_origin_counts"] == {
        "open_model_measured": 232,
        "controlled_reference": 12,
        "architecturally_undefined_note": 1,
        "total_rows": 245,
    }

    # 1.1/1.7 & 1.2: Takeoff deduplication & terminal-only 12-pair bootstrap
    optimizer_summary_path = REPO_ROOT / "results/supply_calibration/optimizer_precision_invariance/s1_multimodal_summary.json"
    optimizer_summary = json.loads(optimizer_summary_path.read_text(encoding="utf-8"))
    optimizer_fp32 = optimizer_summary["paired_endpoint_contrasts"]["contrasts"]["precision_fp32_strict_vs_bf16"]
    assert optimizer_fp32["n_independent_model_pairs"] == 12
    assert optimizer_fp32["milestone_pooling_used"] is False

    residual_routing_path = REPO_ROOT / "results/supply_calibration/architecture_mechanisms/residual_routing/s1_architecture_suite_summary.json"
    residual_routing = json.loads(residual_routing_path.read_text(encoding="utf-8"))
    assert "E_takeoff_abs005" in residual_routing["runs"][0] and "W_abs005" in residual_routing["runs"][0]
    assert "generalization_window_W" not in residual_routing["runs"][0]

    # 2.4: Explicit evolutionary 15,521-residue 2-fold OOF temperature calibration
    explicit_evolutionary_path = REPO_ROOT / "results/demand_and_phase_transitions/explicit_evolutionary_baselines/s2_4_evolutionary_explicit_summary.json"
    explicit_evolutionary = json.loads(explicit_evolutionary_path.read_text(encoding="utf-8"))
    explicit_evolutionary_oof = explicit_evolutionary["oof_temperature_calibration_m2372_15521"]["full_sequence"]
    assert explicit_evolutionary_oof["n_residues"] == 15_521
    assert explicit_evolutionary_oof["side_by_side_comparison"]["family_disjoint_2fold_oof_calibrated"]["superfamily_overlap_count"] == 0

    # 6.2: pure-sequence calibration unclipped superfamily bootstrap & leakage audit
    pure_seq_sizing_path = REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_calibration_and_sizing.json"
    pure_seq_sizing = json.loads(pure_seq_sizing_path.read_text(encoding="utf-8"))
    assert pure_seq_sizing["superfamily_demand_extrapolation"]["unclipped_family_bootstrap"]["alpha_clipped"] is False
    assert pure_seq_sizing["stage2_holdout_calibration_and_leakage_audit"]["milestone_peak_selection_audit"][
        "zero_milestone_peak_leakage_on_350m_anchors"
    ] is True

    # Check .sha256 sidecars match exact file digests
    for p in (mt_path, cg_path, main_study_af3_path, oa_path, pm_path, optimizer_summary_path, residual_routing_path, explicit_evolutionary_path, pure_seq_sizing_path):
        sidecar = Path(f"{p}.sha256")
        assert sidecar.is_file(), f"Missing sidecar for {p}"
        recorded = sidecar.read_text(encoding="utf-8").strip().split()[0]
        assert recorded == sha256_file(p), f"Digest mismatch for {p}"
