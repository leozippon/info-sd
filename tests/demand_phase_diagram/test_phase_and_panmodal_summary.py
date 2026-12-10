"""Focused unit tests for scripts/demand_phase_diagram/summarize_demand_phase_and_panmodal.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.demand_phase_diagram.summarize_demand_phase_and_panmodal import (
    main,
    summarize_panmodal_star_and_decoupled,
    summarize_phase_diagram_63,
    summarize_uniref50_240m,
    summarize_vocab_natural,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_phase_diagram_63_strict_delta_cal_and_boundaries(tmp_path: Path) -> None:
    d5m = tmp_path / "d5m"
    phase_diagram_dir = tmp_path / "phase_diagram_dir"

    # D=5M M=64 AR: over-memorized (Delta_cal > 0.25)
    _write_json(
        d5m / "p2_mdiv_m64_ar_8m_e150.json",
        {
            "run_id": "p2_mdiv_m64_ar_8m_e150",
            "arm_id": "M64",
            "objective": "ar",
            "scale_id": "8m",
            "status": "complete",
            "epoch_done": 150,
            "corpus_stats": {"n_train_sequences": 25000, "n_train_unique_tokens": 5_000_000},
            "milestones": [
                {
                    "epoch": 150,
                    "three_tier_bits": {
                        "native": {
                            "H_0": 4.321928,
                            "H_train": 0.5,
                            "H_unseen_homolog": 18.0,
                            "H_unseen_fold": 19.0,
                            "H_unseen_fold_cal": 4.25,
                            "Delta_cal": 14.75,
                            "delta_h_univ": -14.678,
                            "delta_h_spec": 1.0,
                            "delta_h_res": 17.5,
                        },
                        "temperature_calibration": {"Delta_cal": 14.75},
                    },
                    "proteingym_full": {"assay_mean_spearman": 0.02, "cluster_mean_spearman": 0.02},
                    "contacts": {"long_range_sep_ge_24": {"auroc": 0.51, "p_at_L": 0.02}},
                }
            ],
        },
    )

    # D=5M M=64 MDM: missing Delta_cal must stay None (never proxy-filled!)
    _write_json(
        d5m / "p2_mdiv_m64_oa_uniform_8m_e150.json",
        {
            "run_id": "p2_mdiv_m64_oa_uniform_8m_e150",
            "arm_id": "M64",
            "objective": "oa_uniform",
            "scale_id": "8m",
            "status": "complete",
            "epoch_done": 150,
            "corpus_stats": {"n_train_sequences": 25000, "n_train_unique_tokens": 5_000_000},
            "milestones": [
                {
                    "epoch": 150,
                    "three_tier_bits": {
                        "native": {
                            "H_0": 4.321928,
                            "H_train": 4.0,
                            "H_unseen_homolog": 4.1,
                            "H_unseen_fold": 4.6,
                            "H_unseen_fold_cal": 4.15,
                            "delta_h_spec": 0.5,
                            "delta_h_res": 0.1,
                        },
                    },
                    "proteingym_full": {"assay_mean_spearman": 0.09, "cluster_mean_spearman": 0.08},
                    "contacts": {"long_range_sep_ge_24": {"auroc": 0.61, "p_at_L": 0.05}},
                }
            ],
        },
    )

    # D=100M M=1024 AR: calibrated generalizing
    _write_json(
        phase_diagram_dir / "s2_1_phase_d100m_m1024_ar_8m_e20.json",
        {
            "run_id": "s2_1_phase_d100m_m1024_ar_8m_e20",
            "arm_id": "M1024",
            "objective": "ar",
            "scale_id": "8m",
            "status": "complete",
            "epoch_done": 20,
            "corpus_stats": {"n_train_sequences": 490000, "n_train_unique_tokens": 100_000_000},
            "milestones": [
                {
                    "epoch": 20,
                    "three_tier_bits": {
                        "native": {
                            "H_0": 4.321928,
                            "H_train": 3.55,
                            "H_unseen_homolog": 3.70,
                            "H_unseen_fold": 4.08,
                            "H_unseen_fold_cal": 4.07,
                            "Delta_cal": 0.01,
                            "delta_h_spec": 0.38,
                            "delta_h_res": 0.15,
                        },
                    },
                    "proteingym_full": {"assay_mean_spearman": 0.12, "cluster_mean_spearman": 0.11},
                    "contacts": {"long_range_sep_ge_24": {"auroc": 0.50, "p_at_L": 0.03}},
                }
            ],
        },
    )

    summary = summarize_phase_diagram_63(d5m, phase_diagram_dir)
    assert summary["counts"]["n_expected"] == 63
    assert summary["counts"]["n_runs_total"] == 3
    assert summary["counts"]["n_runs_complete"] == 3

    by_id = {r["run_id"]: r for r in summary["runs"]}
    assert by_id["p2_mdiv_m64_oa_uniform_8m_e150"]["Delta_cal"] is None
    assert (
        by_id["p2_mdiv_m64_oa_uniform_8m_e150"]["regime"]
        == "unclassified_missing_delta_cal"
    )
    assert by_id["p2_mdiv_m64_ar_8m_e150"]["regime"] == "over_memorized_miscalibrated"
    assert by_id["s2_1_phase_d100m_m1024_ar_8m_e20"]["regime"] == "calibrated_generalizing"

    ar_bounds = summary["critical_boundary_curves"]["ar"]
    assert ar_bounds["by_D"]["5M"]["M_min_delta_cal_le_0p25"] is None
    assert ar_bounds["by_D"]["100M"]["M_min_delta_cal_le_0p25"] == 1024


def test_panmodal_quantization_recovery_and_flow_deltas(tmp_path: Path) -> None:
    runs_dir = tmp_path / "panmodal"

    _write_json(
        runs_dir / "s2_2_dec_in_3d_cont_out_s_3d_mdm_8m_e80.json",
        {
            "run_id": "s2_2_dec_in_3d_cont_out_s_3d_mdm_8m_e80",
            "experiment_group": "panmodal_decoupled",
            "status": "complete",
            "run_spec": {
                "objective": "mdm",
                "scale_id": "8m",
                "panmodal_input": "3d_cont",
                "panmodal_output": "s_3d",
                "cond_drop_prob": 0.3,
                "max_epochs": 80,
            },
            "final_eval": {
                "epoch": 80,
                "three_tier": {"Delta_cal": 0.002, "H_unseen_fold_cal": 4.06},
                "b_ext_unseen_fold": {
                    "b_ext_vs_null": 0.50,
                    "b_ext_vs_null_cal": 0.62,
                    "b_ext_vs_shuf": 1.20,
                    "H_cond_cal": 3.44,
                    "H_null_cal": 4.06,
                },
                "b_ext_unseen_homolog": {"b_ext_vs_null": 0.58},
                "output_chain_rule": {"delta_h_Z1_given_S_bits": 1.35},
            },
        },
    )
    _write_json(
        runs_dir / "s2_2_dec_in_3d_disc_out_s_3d_mdm_8m_e80.json",
        {
            "run_id": "s2_2_dec_in_3d_disc_out_s_3d_mdm_8m_e80",
            "experiment_group": "panmodal_decoupled",
            "status": "complete",
            "run_spec": {
                "objective": "mdm",
                "scale_id": "8m",
                "panmodal_input": "3d_disc",
                "panmodal_output": "s_3d",
                "cond_drop_prob": 0.3,
                "max_epochs": 80,
            },
            "final_eval": {
                "epoch": 80,
                "three_tier": {"Delta_cal": 0.001, "H_unseen_fold_cal": 4.05},
                "b_ext_unseen_fold": {
                    "b_ext_vs_null": 0.30,
                    "b_ext_vs_null_cal": 0.32,
                    "b_ext_vs_shuf": 0.52,
                    "H_cond_cal": 3.73,
                    "H_null_cal": 4.05,
                },
                "b_ext_unseen_homolog": {"b_ext_vs_null": 0.37},
                "output_chain_rule": {"delta_h_Z1_given_S_bits": 1.41},
            },
        },
    )
    _write_json(
        runs_dir / "s2_2_dec_in_3d_cont_out_s_3d_decoupled_flow_mdm_8m_e80.json",
        {
            "run_id": "s2_2_dec_in_3d_cont_out_s_3d_decoupled_flow_mdm_8m_e80",
            "experiment_group": "panmodal_decoupled",
            "status": "complete",
            "run_spec": {
                "objective": "mdm",
                "scale_id": "8m",
                "panmodal_input": "3d_cont",
                "panmodal_output": "s_3d_decoupled_flow",
                "cond_drop_prob": 0.3,
                "max_epochs": 80,
            },
            "final_eval": {
                "epoch": 80,
                "three_tier": {"Delta_cal": 0.0002, "H_unseen_fold_cal": 4.07},
                "b_ext_unseen_fold": {
                    "b_ext_vs_null": -0.15,
                    "b_ext_vs_null_cal": 0.60,
                    "b_ext_vs_shuf": 3.30,
                },
                "output_chain_rule": {
                    "delta_h_Z1_given_S_bits": 1.35,
                    "flow_geometry_recon_r2": 0.572,
                    "flow_geometry_recon_rmse": 2.317,
                },
            },
        },
    )

    summary = summarize_panmodal_star_and_decoupled(runs_dir)
    assert summary["counts"]["n_expected"] == 102
    assert summary["counts"]["n_cont_vs_disc_pairs"] == 1
    assert summary["counts"]["n_flow_vs_s3d_pairs"] == 1

    rec = summary["continuous_vs_discrete_quantization_recovery"]
    assert rec["mean_quantization_recovery_b_ext_null_cal"] == pytest.approx(0.30, abs=1e-5)
    assert rec["mean_quantization_recovery_b_ext_shuf"] == pytest.approx(0.68, abs=1e-5)
    flow = summary["decoupled_flow_vs_discrete_output"]
    assert flow["mean_flow_geometry_recon_r2"] == pytest.approx(0.572, abs=1e-5)


def test_vocab_natural_and_uniref50_240m_and_cli(tmp_path: Path) -> None:
    vn = tmp_path / "vocab"
    for vid, hcal, dcal, burial in [("aa20", 4.07, 0.001, 0.20), ("bpe4096", 4.20, 0.05, 0.14)]:
        _write_json(
            vn / f"p2_vocab_{vid}_m1802_oa_uniform_8m_e80.json",
            {
                "run_id": f"p2_vocab_{vid}_m1802_oa_uniform_8m_e80",
                "vocab_mode": vid,
                "objective": "oa_uniform",
                "target_scale_id": "8m",
                "status": "complete",
                "max_epochs": 80,
                "input_vocab_size": 20 if vid == "aa20" else 4096,
                "output_vocab_size": 20 if vid == "aa20" else 4096,
                "parameter_counts": {
                    "n_params_total": 8_000_000,
                    "n_params_non_embedding": 7_900_000 if vid == "aa20" else 5_500_000,
                    "n_params_embedding": 100_000 if vid == "aa20" else 2_500_000,
                },
                "milestones": [
                    {
                        "epoch": 80,
                        "aa_residues_seen": 1000,
                        "subword_tokens_seen": 1000 if vid == "aa20" else 400,
                        "three_tier_bits_per_aa": {
                            "H_cal": hcal,
                            "Delta_cal": dcal,
                            "delta_h_univ_cal": round(4.321928 - hcal, 5),
                            "delta_h_res": 0.02,
                        },
                        "megascale": {
                            "overall_spearman_mean": 0.05,
                            "by_stratum": {"unseen_fold_natural": {"spearman_mean": 0.06}},
                        },
                        "proteingym_milestone": {"assay_mean_spearman": 0.04},
                        "probe_burial_residue": {
                            "layers": [
                                {"pooled_r2": burial + 0.02},
                                {"pooled_r2": burial},
                            ]
                        },
                        "probe_contacts_residue": {
                            "layers": [
                                {"long_range_sep_ge_24": {"auroc": 0.60}},
                                {"long_range_sep_ge_24": {"auroc": 0.58}},
                            ]
                        },
                    }
                ],
            },
        )

    v_summary = summarize_vocab_natural(vn)
    assert v_summary["counts"]["n_expected"] == 30
    assert len(v_summary["matched_vs_aa20_baseline"]) == 1
    m0 = v_summary["matched_vs_aa20_baseline"][0]
    assert m0["vocab_id"] == "bpe4096"
    assert m0["delta_H_unseen_fold_cal"] == pytest.approx(0.13, abs=1e-4)
    assert m0["delta_burial_final_r2"] == pytest.approx(-0.06, abs=1e-4)

    u50 = tmp_path / "u50"
    _write_json(
        u50 / "p2_u50_240m_mlm_15_150m_e20.json",
        {
            "run_id": "p2_u50_240m_mlm_15_150m_e20",
            "scale_id": "150m",
            "objective": "mlm_15",
            "status": "complete",
            "epoch_done": 20,
            "run_spec": {"max_epochs": 20},
            "milestones": [
                {
                    "epoch": 20,
                    "three_tier_bits": {
                        "native": {
                            "H_train": 3.80,
                            "H_unseen_fold": 3.94,
                            "H_unseen_fold_cal": 3.939,
                            "Delta_cal": 0.0001,
                        }
                    },
                    "proteingym_full": {"assay_mean_spearman": 0.1654},
                }
            ],
        },
    )
    _write_json(
        u50 / "p2_u50_240m_ar_8m_e25.json",
        {
            "run_id": "p2_u50_240m_ar_8m_e25",
            "scale_id": "8m",
            "objective": "ar",
            "status": "in_progress",
            "epoch_done": 2,
            "milestones": [],
        },
    )

    u_summary = summarize_uniref50_240m(u50)
    assert u_summary["counts"]["n_expected"] == 9
    assert u_summary["counts"]["n_core_present"] == 1
    assert u_summary["counts"]["n_core_complete"] == 1
    assert u_summary["counts"]["n_auxiliary_present"] == 1

    # End-to-end CLI writes all 4 JSONs + verified .sha256 sidecars
    out_dir = tmp_path / "out"
    main(
        [
            "--d5m-runs-dir",
            str(tmp_path / "empty1"),
            "--phase-diagram-runs-dir",
            str(tmp_path / "empty2"),
            "--panmodal-runs-dir",
            str(tmp_path / "empty3"),
            "--vocab-natural-runs-dir",
            str(vn),
            "--uniref50-240m-runs-dir",
            str(u50),
            "--out-dir",
            str(out_dir),
        ]
    )
    for fname in (
        "s2_1_phase_diagram_63_summary.json",
        "s2_2_panmodal_star_and_decoupled_summary.json",
        "vocab_natural_summary.json",
        "uniref50_240m_scaling_summary.json",
    ):
        jf = out_dir / fname
        sf = out_dir / f"{fname}.sha256"
        assert jf.is_file() and sf.is_file()
        expected_sha = sf.read_text(encoding="utf-8").split()[0]
        actual_sha = hashlib.sha256(jf.read_bytes()).hexdigest()
        assert actual_sha == expected_sha
