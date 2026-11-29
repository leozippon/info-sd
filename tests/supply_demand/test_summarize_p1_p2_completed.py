"""Unit and real-output regression tests for summarize_p1_p2_completed.py and clean multimodal rescore merge."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.capability.multimodal.summarize_multimodal_supply_demand import (
    merge_clean_rescore_into_summary,
)
from scripts.capability.supply_demand.summarize_p1_p2_completed import (
    MAX_SUMMARY_BYTES,
    UNIREF50_ALL_RESIDUES,
    UNIREF50_ELIGIBLE_RESIDUES,
    summarize_family_diversity_m4096,
    summarize_knob3_wide_backbone_m2000,
    summarize_track_bits,
)
from src.capability.core.io import sha256_file
from src.capability.supply_demand.spec import assert_no_forbidden_infra_strings

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("/Data/lzp/plm-capability-boundaries")


def _assert_clean_and_bounded(obj: dict) -> None:
    assert_no_forbidden_infra_strings(obj, label="p1_p2_summary_test")
    dumped = (json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    assert len(dumped) < MAX_SUMMARY_BYTES


def test_cli_help_succeeds() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/capability/supply_demand/summarize_p1_p2_completed.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--output-root" in proc.stdout


def test_summarize_track_bits_synthetic_identities_and_null_dcal(tmp_path: Path) -> None:
    tb = tmp_path / "track_bits"
    rescore = tmp_path / "rescore"
    tb.mkdir()
    rescore.mkdir()

    (tb / "ref_hist_esm3.json").write_text(
        json.dumps(
            {
                "tokenizer_id": "esm3_vqvae_4096",
                "codebook_size": 4096,
                "H_uniform_codebook_bits": 12.0,
                "H0_empirical_bits": 11.5,
                "H0_miller_madow_bits": 11.52,
                "codebook_nonuniformity_bits": 0.5,
                "n_active_codes": 3800,
                "codebook_utilization": 3800 / 4096,
                "n_ref_domains": 1000,
                "n_ref_tokens": 100_000,
                "reference_source": "cath_s40_natural_reference",
            }
        )
    )
    (tb / "track_bits_esm3-sm-open-v1.json").write_text(
        json.dumps(
            {
                "model_id": "esm3-sm-open-v1",
                "model_family": "esm3",
                "codebook_name": "esm3_vqvae_4096",
                "codebook_size": 4096,
                "model": {"n_params_non_emb": 1_400_000_000, "n_params_total": 1_401_000_000},
                "h0_codebook": {"H0_empirical_bits": 11.5, "H_uniform_codebook_bits": 12.0},
                "by_domain_group": {
                    "natural_cath_s40": {
                        "mdm_16": {
                            "H_theta_X_given_S_bits": 5.5,
                            "H_theta_X_given_S_cal_bits": 5.4,
                            "Delta_cal_X_given_S_bits": 0.1,
                            "delta_h_X_given_S_bits": 6.0,
                            "delta_h_X_given_S_cal_bits": 6.1,
                            "token_accuracy": 0.15,
                            "n_sequences": 64,
                            "total_residues": 9000,
                        }
                    }
                },
                "overall": {
                    "mdm_16": {
                        "H_theta_X_given_S_bits": 5.5,
                        "H_theta_X_given_S_cal_bits": 5.4,
                        "Delta_cal_X_given_S_bits": None,  # must stay None!
                        "delta_h_X_given_S_bits": 6.0,
                        "delta_h_X_given_S_cal_bits": 6.1,
                    }
                },
                "joint_bits": {
                    "by_domain_group": {
                        "natural_cath_s40": {
                            "mdm_16": {
                                "delta_h_S_bits": 1.0,
                                "delta_h_S_cal_bits": 1.05,
                                "delta_h_X_given_S_bits": 6.0,
                                "delta_h_X_given_S_cal_bits": 6.1,
                                "delta_h_S_X_joint_bits": 7.0,
                                "delta_h_S_X_joint_cal_bits": 7.15,
                            }
                        }
                    },
                    "overall": {
                        "mdm_16": {
                            "delta_h_S_bits": 1.0,
                            "delta_h_S_cal_bits": 1.05,
                            "delta_h_X_given_S_bits": 6.0,
                            "delta_h_X_given_S_cal_bits": 6.1,
                            "delta_h_S_X_joint_bits": 7.0,
                            "delta_h_S_X_joint_cal_bits": 7.15,
                        }
                    },
                },
            }
        )
    )
    (tb / "track_bits_mm_joint_to_seq_ar_8m_e200.json").write_text(
        json.dumps(
            {
                "run_id": "mm_joint_to_seq_ar_8m_e200",
                "scale_id": "8m",
                "objective": "ar",
                "epoch": 200,
                "h0_codebook": {
                    "codebook_size": 20,
                    "H0_empirical_bits": 3.89,
                    "H_uniform_codebook_bits": 4.32193,
                    "n_ref_tokens": 2_000_000,
                    "n_ref_domains": 18000,
                },
                "decomposition": {
                    "H0_empirical_bits": 3.89,
                    "H_uniform_codebook_bits": 4.32193,
                    "H_train_X_given_S": 0.15,
                    "H_unseen_homolog_X_given_S": 19.0,
                    "H_unseen_fold_X_given_S": 19.5,
                    "Delta_cal_unseen_fold_X_given_S": 15.5,
                    "delta_h_univ_X_given_S": -15.61,
                    "delta_h_univ_X_given_S_cal": -0.11,
                    "delta_h_spec_X_given_S": 0.5,
                    "delta_h_res_X_given_S": 18.85,
                },
                "joint_bits": {
                    "train": {
                        "delta_h_S_bits": 1.8,
                        "delta_h_X_given_S_bits": 3.74,
                        "delta_h_S_X_joint_bits": 5.54,
                    },
                    "unseen_fold": {
                        "delta_h_S_bits": -2.2,
                        "delta_h_S_cal_bits": 0.05,
                        "delta_h_X_given_S_bits": -15.61,
                        "delta_h_X_given_S_cal_bits": -0.11,
                        "delta_h_S_X_joint_bits": -17.81,
                        "delta_h_S_X_joint_cal_bits": -0.06,
                    },
                },
            }
        )
    )
    (rescore / "rescore_mm_pure_seq_ar_8m_e200.json").write_text(
        json.dumps(
            {
                "run_id": "mm_pure_seq_ar_8m_e200",
                "scale_id": "8m",
                "objective": "ar",
                "three_tier_bits": {"native": {"Delta_cal": 22.5}},
            }
        )
    )

    rep = summarize_track_bits(tb, rescore_dir=rescore)
    _assert_clean_and_bounded(rep)
    assert rep["counts"]["n_open_models"] == 1
    assert rep["counts"]["n_controlled_joint_to_seq"] == 1

    esm = rep["open_multimodal_models"][0]
    nat_ro = esm["by_domain_group"]["natural_cath_s40"]["mdm_16"]
    assert nat_ro["delta_h_X_given_S_empirical_bits"] == pytest.approx(6.0)
    assert nat_ro["delta_h_X_given_S_uniform_ref_bits"] == pytest.approx(12.0 - 5.5)
    assert esm["overall"]["mdm_16"]["Delta_cal_X_given_S_bits"] is None

    u50 = esm["uniref50_gbits_scaling_natural"]["mdm_16"]
    assert u50["uniref50_eligible_5p38B"]["K_X_given_S_cal_gbits"] == pytest.approx(
        6.1 * UNIREF50_ELIGIBLE_RESIDUES / 1e9, rel=1e-4
    )
    assert u50["uniref50_all_17p28B"]["K_SX_total_cal_gbits"] == pytest.approx(
        (1.05 + 6.1) * UNIREF50_ALL_RESIDUES / 1e9, rel=1e-4
    )

    sink = rep["ar_sacrificial_structure_head_sink"]["by_scale_objective"][0]
    assert sink["pure_seq_Delta_cal_S"] == pytest.approx(22.5)
    assert sink["joint_to_seq_Delta_cal_S"] == pytest.approx(2.25)
    assert sink["seq_Delta_cal_reduction_frac"] == pytest.approx(0.9, abs=1e-4)
    assert sink["joint_to_seq_Delta_cal_X_given_S"] == pytest.approx(15.5)


def test_summarize_family_diversity_m4096_exact_fits_and_null_dcal(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    m_vals = (64, 128, 256, 512, 1024, 2048, 4096)

    for m in m_vals:
        # Exact power-law decay delta_h_spec = 16 * M^(-0.75), saturating delta_h_univ = 0.28 - 0.5 * M^(-0.5)
        dh_spec = 16.0 * (m ** -0.75)
        dh_univ = 0.28 - 0.5 * (m ** -0.5)
        dcal = 0.40 if m < 256 else 0.10
        h_uf = 4.321928 - dh_univ
        (runs / f"p2_mdiv_m{m}_oa_uniform_8m_e150.json").write_text(
            json.dumps(
                {
                    "run_id": f"p2_mdiv_m{m}_oa_uniform_8m_e150",
                    "arm_id": f"M{m}",
                    "objective": "oa_uniform",
                    "scale_id": "8m",
                    "status": "complete",
                    "epoch_done": 150,
                    "parameter_counts": {"n_params_non_embedding": 7_992_128},
                    "corpus_stats": {"n_train_sequences": 24_000, "n_train_unique_tokens": 5_000_000},
                    "milestones": [
                        {
                            "epoch": 150,
                            "three_tier_bits": {
                                "native": {
                                    "H_train": 3.5,
                                    "H_unseen_homolog": h_uf - dh_spec,
                                    "H_unseen_fold": h_uf,
                                    "H_unseen_fold_cal": h_uf - dcal,
                                    "Delta_cal": dcal,
                                    "delta_h_univ": dh_univ,
                                    "delta_h_spec": dh_spec,
                                    "delta_h_res": 0.05,
                                }
                            },
                            "megascale": {
                                "overall_spearman_mean": 0.05,
                                "by_stratum": {"unseen_fold_natural": {"spearman_mean": 0.08}},
                            },
                            "proteingym_full": {"assay_mean_spearman": 0.07},
                            "contacts": {"long_range_sep_ge_24": {"p_at_L": 0.025, "auroc": 0.52}},
                        }
                    ],
                }
            )
        )

    # Add an AR run with missing Delta_cal to verify strict None preservation
    (runs / "p2_mdiv_m64_ar_8m_e150.json").write_text(
        json.dumps(
            {
                "run_id": "p2_mdiv_m64_ar_8m_e150",
                "arm_id": "M64",
                "objective": "ar",
                "scale_id": "8m",
                "status": "complete",
                "epoch_done": 150,
                "corpus_stats": {"n_train_sequences": 24_000, "n_train_unique_tokens": 5_000_000},
                "milestones": [
                    {
                        "epoch": 150,
                        "three_tier_bits": {
                            "native": {
                                "H_train": 0.5,
                                "H_unseen_homolog": 10.0,
                                "H_unseen_fold": 20.0,
                                "delta_h_univ": -15.68,
                                "delta_h_spec": 10.0,
                                "delta_h_res": 9.5,
                            }
                        },
                    }
                ],
            }
        )
    )

    rep = summarize_family_diversity_m4096(tmp_path)
    _assert_clean_and_bounded(rep)
    mdm_fit = rep["scaling_fits_by_objective"]["oa_uniform"]
    assert mdm_fit["delta_h_spec_vs_M"]["power_law_decay_fit"]["alpha"] == pytest.approx(0.75, abs=1e-3)
    assert mdm_fit["delta_h_spec_vs_M"]["power_law_decay_fit"]["r2_log"] == pytest.approx(1.0, abs=1e-4)
    sat = mdm_fit["delta_h_univ_vs_M"]["raw_saturating_power_law"]
    assert sat["y_inf"] == pytest.approx(0.28, abs=2e-3)
    assert sat["beta"] == pytest.approx(0.5, abs=0.05)
    assert sat["r2"] > 0.999
    assert mdm_fit["Delta_cal_vs_M"]["M_min_delta_cal_le_0p25_at_E150"] == 256

    ar_run = [r for r in rep["runs"] if r["objective"] == "ar"][0]
    assert ar_run["final_e150"]["Delta_cal"] is None


def test_summarize_knob3_m2000_vs_m256_synthetic(tmp_path: Path) -> None:
    runs = tmp_path / "knob3_m2000" / "runs"
    probing = tmp_path / "knob3_m2000" / "probing"
    runs.mkdir(parents=True)
    probing.mkdir(parents=True)

    (runs / "p2_knob3_m2000_t0p1_mdm_2m_e300.json").write_text(
        json.dumps(
            {
                "run_id": "p2_knob3_m2000_t0p1_mdm_2m_e300",
                "objective": "oa_uniform",
                "scale_id": "2m",
                "status": "complete",
                "epoch_done": 300,
                "corpus_stats": {"n_train_sequences": 37802, "n_train_unique_tokens": 5009844},
                "milestones": [
                    {
                        "epoch": 300,
                        "three_tier_bits": {
                            "native": {
                                "H_train": 2.98,
                                "H_unseen_homolog": 3.07,
                                "H_unseen_fold": 4.18,
                                "H_unseen_fold_cal": 3.90,
                                "Delta_cal": 0.28,
                                "delta_h_univ": 0.14,
                                "delta_h_spec": 1.11,
                                "delta_h_res": 0.09,
                            }
                        },
                    }
                ],
            }
        )
    )
    (probing / "probe_summary.json").write_text(
        json.dumps(
            {
                "n_checkpoints": 1,
                "checkpoints": [
                    {
                        "checkpoint_id": "p2_knob3_m2000_t0p1_mdm_2m_e300_final",
                        "objective": "oa_uniform",
                        "E": 300,
                        "Delta_cal": 0.286,
                        "H_unseen_fold": 4.19,
                        "H_cal": 3.904,
                        "burial_pooled_r2": {
                            "best_layer_idx": 3,
                            "best_layer_score": 0.18,
                            "final_norm_retention_ratio": 0.999,
                        },
                        "contacts_lr_auroc": {
                            "best_layer_idx": 1,
                            "best_layer_score": 0.61,
                            "zeroshot_score": 0.52,
                            "head_retention_ratio": 0.85,
                        },
                    }
                ],
                "trajectories": {},
            }
        )
    )
    prior_lp = tmp_path / "layerwise_probing_summary.json"
    prior_lp.write_text(
        json.dumps(
            {
                "endpoints_43_synthesis": {
                    "per_checkpoint": [
                        {
                            "arm_id": "T0p1",
                            "objective": "oa_uniform",
                            "Delta_cal": 2.677,
                            "H_unseen_fold": 6.77,
                            "H_cal": 4.093,
                            "burial_r2": {
                                "peak_value": 0.1525,
                                "final_value": 0.0688,
                                "retention_frac": 0.451,
                            },
                            "contacts_lr_auroc": {"peak_value": 0.637, "final_value": 0.564},
                        }
                    ]
                }
            }
        )
    )

    rep = summarize_knob3_wide_backbone_m2000(tmp_path / "knob3_m2000", prior_layerwise_summary_path=prior_lp)
    _assert_clean_and_bounded(rep)
    pair = rep["paired_m256_vs_m2000_t0p1"][0]
    assert pair["shift_M256_to_M2000"]["Delta_cal_collapse_factor"] == pytest.approx(2.677 / 0.286, rel=1e-2)
    assert pair["shift_M256_to_M2000"]["delta_burial_final_norm_retention"] == pytest.approx(0.999 - 0.451, abs=1e-3)


def test_merge_clean_rescore_into_summary_synthetic_and_null_dcal(tmp_path: Path) -> None:
    rescore_dir = tmp_path / "rescore"
    rescore_dir.mkdir()
    base_summary = {
        "schema": "multimodal_supply_demand_phase2_summary_v1",
        "counts": {"n_runs_total": 2, "n_runs_complete": 2},
        "external_downstream_filtered": {"n_runs_with_filtered_final_rescore": 0},
        "runs": [
            {"run_id": "mm_pure_seq_mdm_2m_e200", "mode": "pure_seq", "objective": "oa_uniform", "scale_id": "2m"},
            {"run_id": "mm_struct_cond_mdm_2m_e200", "mode": "struct_cond", "objective": "oa_uniform", "scale_id": "2m"},
        ],
    }
    (rescore_dir / "rescore_mm_pure_seq_mdm_2m_e200.json").write_text(
        json.dumps(
            {
                "run_id": "mm_pure_seq_mdm_2m_e200",
                "epoch": 200,
                "mode": "pure_seq",
                "objective": "oa_uniform",
                "scale_id": "2m",
                "three_tier_bits": {
                    "benchmark_scope": "internal_foldseek_unseen_fold",
                    "native": {"H_unseen_fold": 4.10, "H_unseen_fold_cal": 4.10},  # Delta_cal missing -> None!
                },
                "megascale": {
                    "benchmark_scope": "external_downstream_filtered",
                    "n_domains": 207,
                    "overall_spearman_mean": 0.045,
                    "by_stratum": {"unseen_fold_natural": {"spearman_mean": 0.06}},
                },
                "proteingym": {"n_assays": 20, "assay_mean_spearman": 0.119},
            }
        )
    )
    (rescore_dir / "rescore_mm_struct_cond_mdm_2m_e200.json").write_text(
        json.dumps(
            {
                "run_id": "mm_struct_cond_mdm_2m_e200",
                "epoch": 200,
                "mode": "struct_cond",
                "objective": "oa_uniform",
                "scale_id": "2m",
                "three_tier_bits": {
                    "benchmark_scope": "internal_foldseek_unseen_fold",
                    "native": {"H_unseen_fold": 4.24, "H_unseen_fold_cal": 3.50, "Delta_cal": 0.74},
                    "b_ext_diagnostics": {
                        "b_ext_vs_empty_bits_per_res": 5.97,
                        "b_ext_vs_empty_cal_bits_per_res": 0.80,
                        "b_ext_vs_shuffled_bits_per_res": 2.44,
                        "b_ext_vs_shuffled_cal_bits_per_res": 0.81,
                    },
                },
                "megascale": {
                    "benchmark_scope": "external_downstream_filtered",
                    "n_domains": 207,
                    "overall_spearman_mean": 0.110,
                    "by_stratum": {"unseen_fold_natural": {"spearman_mean": 0.14}},
                },
            }
        )
    )

    merged = merge_clean_rescore_into_summary(base_summary, rescore_dir)
    _assert_clean_and_bounded(merged)
    assert merged["external_downstream_filtered"]["n_runs_with_filtered_final_rescore"] == 2
    assert merged["clean_rescore_e200"]["n_checkpoints"] == 2
    ps_rec = merged["runs"][0]["external_downstream_filtered_final"]
    assert ps_rec["Delta_cal"] is None  # strictly never proxied
    pair = merged["clean_rescore_e200"]["paired_struct_cond_vs_pure_seq"][0]
    assert pair["b_ext_paired_cal"] == pytest.approx(4.10 - 3.50, abs=1e-5)
    assert pair["b_ext_vs_empty_cal"] == pytest.approx(0.80, abs=1e-5)
    assert pair["b_ext_vs_shuffled_cal"] == pytest.approx(0.81, abs=1e-5)


def test_real_completed_p1_p2_blocks_and_written_artifacts() -> None:
    out_root = DATA_ROOT / "output"
    res_dir = DATA_ROOT / "results/extensions/supply_demand_phase2_20261128"
    if not (out_root / "track_bits").is_dir() or not (out_root / "p2_m4096/runs").is_dir():
        pytest.skip("Local completed P1/P2 outputs not mounted")

    tb = summarize_track_bits(
        out_root / "track_bits",
        open_audit_summary_path=res_dir / "open_plm_audit_summary.json",
        rescore_dir=out_root / "multimodal_3d_clean_rescore",
    )
    _assert_clean_and_bounded(tb)
    assert tb["counts"]["n_open_models"] == 5
    assert tb["counts"]["n_controlled_joint_to_seq"] == 12

    m4 = summarize_family_diversity_m4096(
        out_root / "p2_m4096",
        bundle_manifest_path=out_root / "p2_m4096_bundle/bundle_manifest.json",
    )
    _assert_clean_and_bounded(m4)
    assert m4["counts"]["n_runs_total"] == 21
    assert m4["counts"]["n_runs_complete"] == 21
    assert m4["scaling_fits_by_objective"]["oa_uniform"]["Delta_cal_vs_M"]["M_min_delta_cal_le_0p25_at_E150"] == 64
    assert m4["scaling_fits_by_objective"]["mlm_15"]["Delta_cal_vs_M"]["M_min_delta_cal_le_0p25_at_E150"] == 64
    assert m4["scaling_fits_by_objective"]["ar"]["Delta_cal_vs_M"]["M_min_delta_cal_le_0p25_at_E150"] is None

    k3 = summarize_knob3_wide_backbone_m2000(
        out_root / "knob3_m2000",
        prior_layerwise_summary_path=res_dir / "layerwise_probing_summary.json",
        prior_stage2_summary_path=out_root / "stage2_inversion/stage2_wave3_analysis_summary.json",
    )
    _assert_clean_and_bounded(k3)
    assert k3["counts"]["n_runs_complete"] == 3
    assert k3["counts"]["n_probed_checkpoints_m2000"] == 27

    # Also verify written artifacts and .sha256 sidecars when present
    for fname in (
        "multimodal_output_track_bits_summary.json",
        "family_diversity_m4096_summary.json",
        "knob3_wide_backbone_m2000_summary.json",
        "multimodal_supply_demand_summary.json",
    ):
        fpath = res_dir / fname
        if fpath.is_file():
            assert fpath.stat().st_size < MAX_SUMMARY_BYTES
            sha_file = Path(f"{fpath}.sha256")
            assert sha_file.is_file()
            expected_hash = sha_file.read_text(encoding="utf-8").strip().split()[0]
            assert sha256_file(fpath) == expected_hash
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            assert_no_forbidden_infra_strings(payload, label=fname)
