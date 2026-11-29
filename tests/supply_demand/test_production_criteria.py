"""Unit and integration tests for Section-IV production engineering criteria."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.capability.supply_demand.production_criteria import (
    DEFAULT_K_FAM_COUPLED_BITS,
    DEFAULT_K_UNIV_BITS,
    PRODUCTION_CRITERIA_SCHEMA,
    _collect_json_files,
    _ingest_optional_directory,
    analyze_probing_erasure,
    classify_empirical_run_stopping_regime,
    compute_objective_phase_boundary,
    compute_optimal_model_size,
    compute_safe_stopping_horizon,
    compute_structural_parameter_equivalence,
    default_supply_profiles,
    estimate_k_useful_bits,
    load_calibrated_supply_profiles,
    synthesize_production_criteria,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_k_useful_scaling_and_narrow_m_diversity_warning() -> None:
    cross_narrow = estimate_k_useful_bits(64, "cross_fold_physics")
    assert cross_narrow["K_useful_bits"] == pytest.approx(DEFAULT_K_UNIV_BITS)
    assert cross_narrow["K_spec_useful_bits"] == 0.0
    assert cross_narrow["narrow_M_diversity_warning"] is True

    cross_wide = estimate_k_useful_bits(1024, "cross_fold_physics")
    assert cross_wide["K_useful_bits"] == pytest.approx(DEFAULT_K_UNIV_BITS)
    assert cross_wide["narrow_M_diversity_warning"] is False

    fit_small = estimate_k_useful_bits(1_000, "in_family_fitness", k_fam_bits=1_500.0)
    fit_large = estimate_k_useful_bits(20_000_000, "in_family_fitness", k_fam_bits=1_500.0)
    assert fit_small["K_spec_useful_bits"] == pytest.approx(1_500_000.0)
    assert fit_large["K_spec_useful_bits"] == pytest.approx(30_000_000_000.0)
    assert fit_large["K_useful_bits"] > fit_small["K_useful_bits"]

    with pytest.raises(ValueError, match="n_families"):
        estimate_k_useful_bits(0, "cross_fold_physics")
    with pytest.raises(ValueError, match="Unsupported task_type"):
        estimate_k_useful_bits(100, "unknown_task")


def test_optimal_sizing_stopping_and_external_conditioning_equivalence() -> None:
    profiles = default_supply_profiles()
    k_use = 15_000_000.0  # 15 Mbit universal physics

    # Asymptotic P* = K_net / c_inf: AR needs far fewer params than MDM at equal K_net
    p_ar = compute_optimal_model_size(k_use, "ar", 20.0, supply_profiles=profiles)
    p_mdm = compute_optimal_model_size(k_use, "mdm", 20.0, supply_profiles=profiles)
    assert p_ar["P_star_info_asymptotic"] == pytest.approx(k_use / profiles["ar"].c_inf_bpp)
    assert p_mdm["P_star_info_asymptotic"] == pytest.approx(k_use / profiles["oa_uniform"].c_inf_bpp)
    assert p_ar["P_star_info_asymptotic"] < p_mdm["P_star_info_asymptotic"]

    # Compute floor dominates when P_compute > P_info
    p_floor = compute_optimal_model_size(k_use, "ar", 20.0, supply_profiles=profiles, compute_floor_params=50_000_000)
    assert p_floor["P_star_recommended"] == pytest.approx(50_000_000.0)

    # External supply B_ext(Z) reduces net demand and saves Delta_P_saved = B_ext / c_eff
    b_ext = 10_000_000.0
    p_cond = compute_optimal_model_size(k_use, "ar", 20.0, supply_profiles=profiles, b_ext_bits=b_ext)
    equiv = compute_structural_parameter_equivalence(b_ext, "ar", supply_profiles=profiles)
    assert p_cond["K_net_bits"] == pytest.approx(5_000_000.0)
    assert p_ar["P_star_info_asymptotic"] - p_cond["P_star_info_asymptotic"] == pytest.approx(
        equiv["Delta_P_saved_asymptotic"]
    )

    # Under-capacity AR (2M params * 3.69 bpp = 7.38 Mbit < 15 Mbit) is safe from K_res overflow
    stop_under = compute_safe_stopping_horizon(2_000_000.0, k_use, "ar", supply_profiles=profiles)
    assert stop_under["stopping_regime"] == "under_capacity_safe"
    assert stop_under["E_max_safe_epochs"] is None

    # Over-capacity AR (35M params * 3.69 bpp = 129 Mbit >> 15 Mbit) requires strict early stopping;
    # MDM at the same 35M scale has a vastly longer safe horizon than AR!
    stop_over_ar = compute_safe_stopping_horizon(35_000_000.0, k_use, "ar", supply_profiles=profiles)
    stop_over_mdm = compute_safe_stopping_horizon(35_000_000.0, k_use, "mdm", supply_profiles=profiles)
    assert stop_over_ar["E_max_safe_epochs"] is not None
    assert stop_over_ar["E_max_safe_epochs"] < 30.0
    # 35M * 0.29 = 10.15 Mbit < 15 Mbit -> MDM is actually under-capacity safe at 35M!
    assert stop_over_mdm["stopping_regime"] == "under_capacity_safe"


def test_objective_phase_boundary_transitions() -> None:
    profiles = default_supply_profiles()
    k_use = 15_000_000.0

    # Under-capacity: P=2M -> eta_AR = 7.38 / 15 = 0.492 < 1.0 -> AR favorable
    pb_under = compute_objective_phase_boundary(2_000_000.0, k_use, supply_profiles=profiles, planned_epochs=50.0)
    assert pb_under["eta_AR"] < 1.0
    assert pb_under["regime"] == "under_capacity_ar_favorable"
    assert pb_under["recommended_objective"] == "ar"

    # Transition: P=10M -> eta_AR = 2.46 >= 1, eta_MLM = 0.53 < 1, E=50 <= E_mem(MLM) -> MLM-15% favorable
    pb_mid = compute_objective_phase_boundary(10_000_000.0, k_use, supply_profiles=profiles, planned_epochs=50.0)
    assert pb_mid["eta_AR"] >= 1.0
    assert pb_mid["eta_MLM"] < 1.0
    assert pb_mid["regime"] == "transition_mlm_favorable"
    assert pb_mid["recommended_objective"] == "mlm_15"

    # Over-capacity multi-epoch: P=100M -> eta_AR = 24.6, eta_MLM = 5.27 >= 1 -> MDM favorable
    pb_over = compute_objective_phase_boundary(100_000_000.0, k_use, supply_profiles=profiles, planned_epochs=50.0)
    assert pb_over["regime"] == "over_capacity_mdm_favorable"
    assert pb_over["recommended_objective"] == "oa_uniform"

    # Externally satisfied: B_ext >= K_useful
    pb_ext = compute_objective_phase_boundary(
        10_000_000.0, k_use, supply_profiles=profiles, b_ext_bits=20_000_000.0
    )
    assert pb_ext["regime"] == "externally_satisfied"
    assert pb_ext["K_net_bits"] == 0.0


def test_monotone_envelope_and_real_repo_synthesis_if_present() -> None:
    s1 = REPO_ROOT / "output/stage1_wsd/stage1_combined_wave3_summary.json"
    s2 = REPO_ROOT / "output/stage2_inversion/stage2_wave3_analysis_summary.json"
    bm = REPO_ROOT / "output/stage2_bundle/bundle_manifest.json"
    pr = REPO_ROOT / "output/probing_all43"
    if not s1.is_file():
        pytest.skip("Local Stage-1 summary not staged")

    profiles = load_calibrated_supply_profiles(s1, stage2_summary_path=s2 if s2.is_file() else None)
    assert set(profiles.keys()) >= {"ar", "mlm_15", "oa_uniform"}
    # Monotone envelope must be strictly non-decreasing (eliminating any single-epoch dip)
    for prof in profiles.values():
        cs = prof.c_mem_envelope_bpp
        assert all(cs[i] <= cs[i + 1] + 1e-12 for i in range(len(cs) - 1))
        assert prof.w_window > 1.0
    assert profiles["ar"].c_inf_bpp > profiles["mlm_15"].c_inf_bpp > profiles["oa_uniform"].c_inf_bpp
    assert profiles["oa_uniform"].e_mem_epochs > profiles["mlm_15"].e_mem_epochs > profiles["ar"].e_mem_epochs

    if pr.is_dir():
        probe_syn = analyze_probing_erasure(pr)
        assert probe_syn["n_checkpoints"] == 43
        nat = probe_syn["natural_arms"]["by_objective"]
        # Natural arms: MDM has near-zero late-layer erasure while AR suffers severe erasure
        assert abs(nat["oa_uniform"]["burial_erasure"]) < abs(nat["ar"]["burial_erasure"])
        assert abs(nat["oa_uniform"]["contacts_lr_erasure"]) < abs(nat["ar"]["contacts_lr_erasure"])
        assert probe_syn["natural_arms"]["spearman_with_Delta_cal"]["burial_erasure"]["spearman_r"] < -0.5

    report = synthesize_production_criteria(
        stage1_summary_path=s1,
        stage2_summary_path=s2 if s2.is_file() else None,
        stage2_bundle_manifest_path=bm if bm.is_file() else None,
        probing_dir=pr if pr.is_dir() else None,
    )
    assert report["schema"] == PRODUCTION_CRITERIA_SCHEMA
    assert len(report["production_scenarios"]) >= 5
    # Verify strict RFC-8259 JSON serializability (no NaN/Infinity)
    dumped = json.dumps(report, allow_nan=False)
    assert PRODUCTION_CRITERIA_SCHEMA in dumped
    assert DEFAULT_K_FAM_COUPLED_BITS == 50_000.0


def test_p03_safe_stopping_beyond_calibrated_grid_and_right_censored_classification() -> None:
    """P0.3: Over-capacity configurations beyond the finite Stage-1 grid must NEVER be labeled under_capacity_safe."""
    profiles = default_supply_profiles()
    ar = profiles["ar"]  # c_inf=3.69, max_calibrated_c_mem_bpp=3.361 at E=1500
    assert ar.max_calibrated_c_mem_bpp < ar.c_inf_bpp

    # Pick K_net / P = 3.50 bpp: strictly between 3.361 (grid max) and 3.69 (c_inf), so eta = 3.69/3.50 > 1.0!
    p_params = 10_000_000.0
    k_useful = 35_000_000.0  # target_c_bpp = 3.50
    res = compute_safe_stopping_horizon(p_params, k_useful, "ar", supply_profiles=profiles)
    assert res["supply_to_net_demand_ratio"] > 1.0
    assert res["E_eq4_capacity_match_epochs"] is None
    assert res["stopping_regime"] == "over_capacity_crossover_beyond_calibrated_grid"
    assert res["stopping_regime"] != "under_capacity_safe"
    assert res["E_max_safe_epochs"] is None
    assert res["E_max_safe_lower_bound_epochs"] == pytest.approx(ar.max_calibrated_epoch)

    # True under-capacity: target_c_bpp = 4.00 > c_inf=3.69 (eta < 1.0)
    res_under = compute_safe_stopping_horizon(p_params, 40_000_000.0, "ar", supply_profiles=profiles)
    assert res_under["supply_to_net_demand_ratio"] < 1.0
    assert res_under["stopping_regime"] == "under_capacity_safe"
    assert res_under["E_max_safe_lower_bound_epochs"] is None

    # Empirical trajectory classification: eta > 1 stopped pre-crossover MUST be right_censored_pre_crossover
    emp_rc = classify_empirical_run_stopping_regime(
        epoch_done=300.0,
        e_cross_observed=None,
        n_params_non_emb=10_000_000.0,
        k_useful_bits=15_000_000.0,  # AR max supply 36.9M > 15M -> eta = 2.46 > 1
        objective="ar",
        supply_profiles=profiles,
    )
    assert emp_rc["eta_asymptotic"] > 1.0
    assert emp_rc["empirical_stopping_regime"] == "right_censored_pre_crossover"

    emp_under = classify_empirical_run_stopping_regime(
        epoch_done=300.0,
        e_cross_observed=None,
        n_params_non_emb=2_000_000.0,
        k_useful_bits=15_000_000.0,  # AR max supply 7.38M < 15M -> eta < 1
        objective="ar",
        supply_profiles=profiles,
    )
    assert emp_under["empirical_stopping_regime"] == "under_capacity_safe"

    # Edge case 1: exact boundary target_c_bpp == prof.c_inf_bpp (eta == 1.0) vs eta = 1 + 1e-6
    res_eq = compute_safe_stopping_horizon(
        p_params, ar.c_inf_bpp * p_params, "ar", supply_profiles=profiles
    )
    assert res_eq["supply_to_net_demand_ratio"] == pytest.approx(1.0)
    assert res_eq["stopping_regime"] == "under_capacity_safe"
    res_just_over = compute_safe_stopping_horizon(
        p_params, ar.c_inf_bpp * p_params * (1.0 - 1e-6), "ar", supply_profiles=profiles
    )
    assert res_just_over["supply_to_net_demand_ratio"] > 1.0
    assert res_just_over["stopping_regime"] == "over_capacity_crossover_beyond_calibrated_grid"

    # Edge case 2: safety_fraction != 1.0 — eta > 1.0 must NEVER be labeled under_capacity_safe even if safety_fraction > 1
    res_sf_high = compute_safe_stopping_horizon(
        p_params, 30_000_000.0, "ar", supply_profiles=profiles, safety_fraction=1.5
    )
    assert res_sf_high["supply_to_net_demand_ratio"] > 1.0
    assert res_sf_high["stopping_regime"] != "under_capacity_safe"
    assert res_sf_high["stopping_regime"] == "over_capacity_crossover_beyond_calibrated_grid"

    emp_sf_high = classify_empirical_run_stopping_regime(
        epoch_done=300.0,
        e_cross_observed=None,
        n_params_non_emb=p_params,
        k_useful_bits=30_000_000.0,
        objective="ar",
        supply_profiles=profiles,
        safety_fraction=1.5,
    )
    assert emp_sf_high["eta_asymptotic"] > 1.0
    assert emp_sf_high["empirical_stopping_regime"] == "right_censored_pre_crossover"

    # Stricter safety_fraction = 0.8 with eta = 0.9: target = 0.8/0.9 * c_inf < c_inf (stricter margin, finite/beyond-grid stop)
    res_sf_low = compute_safe_stopping_horizon(
        p_params, (ar.c_inf_bpp * p_params) / 0.9, "ar", supply_profiles=profiles, safety_fraction=0.8
    )
    assert res_sf_low["stopping_regime"] != "under_capacity_safe"

    # Edge case 3: b_ext_bits > 0 pushes an otherwise under-capacity model into eta > 1 over-capacity
    res_bext = compute_safe_stopping_horizon(
        p_params, 40_000_000.0, "ar", supply_profiles=profiles, b_ext_bits=5_000_000.0
    )
    assert res_bext["K_net_bits"] == pytest.approx(35_000_000.0)
    assert res_bext["supply_to_net_demand_ratio"] > 1.0
    assert res_bext["stopping_regime"] == "over_capacity_crossover_beyond_calibrated_grid"

    emp_bext = classify_empirical_run_stopping_regime(
        epoch_done=300.0,
        e_cross_observed=None,
        n_params_non_emb=p_params,
        k_useful_bits=40_000_000.0,
        objective="ar",
        supply_profiles=profiles,
        b_ext_bits=5_000_000.0,
    )
    assert emp_bext["eta_asymptotic"] > 1.0
    assert emp_bext["empirical_stopping_regime"] == "right_censored_pre_crossover"


def test_p03_collect_json_files_excludes_summaries_manifests_and_leases(tmp_path: Path) -> None:
    """P0.3: _collect_json_files & open_model_audit ingestion must skip audit_summary.json & non-model JSONs."""
    audit_dir = tmp_path / "open_model_audit"
    audit_dir.mkdir()
    (audit_dir / "audit_esm2-8m.json").write_text(
        json.dumps(
            {
                "schema_version": "open_model_audit_report_v1",
                "model": {"model_id": "esm2-8m", "family_kind": "esm2", "primary_readout": "mlm_15", "n_params_non_emb": 7_500_000},
                "horvitz_thompson_all_uniref50": {"mlm_15": {"B_total_bits": 1e10, "c_app_bits_per_non_emb_param": 1333.0}},
            }
        )
    )
    # Non-model metadata files that MUST be ignored
    for skip_name, payload in (
        ("audit_summary.json", {"n_models": 1, "headlines": []}),
        ("probe_summary.json", {"n_checkpoints": 43}),
        ("custom_summary.json", {"foo": "bar"}),
        ("bundle_manifest.json", {"schema": "v1"}),
        ("run_manifest.json", {"runs": []}),
        ("worker.lease.json", {"pid": 123}),
        ("stray_non_model.json", {"unrelated": True}),
    ):
        (audit_dir / skip_name).write_text(json.dumps(payload))

    collected = _collect_json_files(audit_dir)
    collected_names = {p.name for p in collected}
    assert "audit_esm2-8m.json" in collected_names
    for skip_name in (
        "audit_summary.json",
        "probe_summary.json",
        "custom_summary.json",
        "bundle_manifest.json",
        "run_manifest.json",
        "worker.lease.json",
    ):
        assert skip_name not in collected_names

    ingested = _ingest_optional_directory(audit_dir, kind="open_model_audit")
    assert ingested["status"] == "ingested"
    assert ingested["n_files"] == 1
    assert [r["model_id"] for r in ingested["records"]] == ["esm2-8m"]
