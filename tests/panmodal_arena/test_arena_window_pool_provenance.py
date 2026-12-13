"""The arena summary stamps which pools the Eq. (3) window `W = E_mem / E_gen` was measured on."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.summarize_panmodal_arena import (  # noqa: E402
    EQ3_E_MEM_SOURCE_POOL,
    EQ3_W_DEFINITION,
    summarize_arena_receipts,
)
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ARENA_RUN_RECEIPT_SCHEMA,
    CHAMPION_ISD_CANDIDATE_FAMILIES,
)



def test_arena_summary_stamps_eq3_window_pool_provenance() -> None:
    fam_a = CHAMPION_ISD_CANDIDATE_FAMILIES[0]
    fam_b = "sota_aido_moe_iso_active"

    # Build controlled pure_random sat3600 + synthetic_gt_100m + synthetic_gt_hetero + natural M500/M1000/M2000
    dual_pool_recs: list[dict[str, Any]] = []
    natural_subset_recs: list[dict[str, Any]] = []
    hetero_recs: list[dict[str, Any]] = []

    for fam, c_asym in ((fam_a, 0.69), (fam_b, 0.63)):
        dual_pool_recs.append(
            {
                "schema": ARENA_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": f"pr_sat3600_{fam}",
                "pool_type": "pure_random",
                "parameter_counts": {"P_total": 2_000_000, "P_active": 850_000},
                "run_spec": {"epochs": 3600, "model_spec": {"arch_family": fam, "scale_tier": "2m"}},
                "milestones": [
                    {
                        "epoch": ep,
                        "c_total_bpp": float(c_asym * ((ep**1.5) / ((500.0**1.5) + (ep**1.5)))),
                    }
                    for ep in (50, 200, 500, 1000, 1800, 2700, 3600)
                ],
            }
        )
        for container, tag, dh_u in (
            (dual_pool_recs, "synthetic_gt_100m_arena", 1.36 if fam == fam_a else 1.32),
            (hetero_recs, "synthetic_gt_hetero", 1.25 if fam == fam_a else 1.21),
        ):
            m1 = {"epoch": 4, "delta_h_global_cal": dh_u * 0.90, "Delta_cal": 0.002}
            m2 = {"epoch": 12, "delta_h_global_cal": dh_u, "Delta_cal": 0.003, "delta_h_cluster_cal": 0.20}
            container.append(
                {
                    "schema": ARENA_RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": f"{tag}_{fam}",
                    "pool_type": "synthetic",
                    "parameter_counts": {"P_total": 95_000_000, "P_active": 35_000_000},
                    "online_guardrail": {"max_delta_cal_observed": 0.003, "guardrail_violated": False},
                    "run_spec": {
                        "epochs": 12,
                        "objective": "mlm_15",
                        "extra_tags": {"arena_track": tag},
                        "model_spec": {"arch_family": fam, "scale_tier": "35m_iso_active"},
                    },
                    "milestones": [m1, m2],
                    "final_milestone": m2,
                }
            )

        for m_val, d_tok in ((500, 3_131_043), (1000, 6_369_469), (2000, 12_659_061)):
            dh_u_n = 0.320 if fam == fam_a else 0.312
            dh_s_n = (0.070 if fam == fam_a else 0.068) * ((float(m_val) / 500.0) ** (-0.22))
            ms_nat = [
                {
                    "epoch": 4,
                    "realized_tokens_seen": 4 * d_tok,
                    "delta_h_global_cal": dh_u_n * 0.85,
                    "delta_h_cluster_cal": dh_s_n * 0.60,
                    "Delta_cal": 0.001,
                },
                {
                    "epoch": 12,
                    "realized_tokens_seen": 12 * d_tok,
                    "delta_h_global_cal": dh_u_n,
                    "delta_h_cluster_cal": dh_s_n,
                    "Delta_cal": 0.002,
                    "b_ext_3d_cal": 0.24,
                    "b_ext_homolog_cal": 0.03,
                },
            ]
            natural_subset_recs.append(
                {
                    "schema": ARENA_RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": f"nat_m{m_val}_{fam}",
                    "pool_type": "natural",
                    "parameter_counts": {"P_total": 95_000_000, "P_active": 35_000_000},
                    "online_guardrail": {"max_delta_cal_observed": 0.002, "guardrail_violated": False},
                    "run_spec": {
                        "epochs": 12,
                        "natural_arm_id": f"M{m_val}",
                        "d_arm_real_tokens": d_tok,
                        "model_spec": {"arch_family": fam, "scale_tier": "35m_iso_active"},
                    },
                    "milestones": ms_nat,
                    "final_milestone": ms_nat[-1],
                }
            )

    # 1) Verify `summarize_arena_receipts` stamps Eq. (3) pool provenance on synthetic & natural tables
    arena_sum = summarize_arena_receipts([*dual_pool_recs, *hetero_recs, *natural_subset_recs])
    syn_by_id = {r["run_id"]: r for r in arena_sum["synthetic_arena_results"]}
    r_100m = syn_by_id[f"synthetic_gt_100m_arena_{fam_a}"]
    r_het = syn_by_id[f"synthetic_gt_hetero_{fam_a}"]
    assert r_100m["E_mem_source_pool"] == EQ3_E_MEM_SOURCE_POOL == "pure_random_sat3600"
    assert r_100m["E_gen_source_pool"] == "synthetic_gt_100m"
    assert r_100m["W_definition"] == EQ3_W_DEFINITION == "eq3_dual_pool_E_mem_pure_random_over_E_gen_structured"
    # m1 at epoch=4 is exact 0.90 * peak -> E_gen_epochs == 4.0, W_window == E_mem / 4.0!
    assert r_100m["E_gen_epochs"] == pytest.approx(4.0, rel=1e-6)
    assert r_100m["W_window"] == pytest.approx(r_100m["E_mem_epochs"] / 4.0, rel=1e-6)
    assert r_het["E_gen_source_pool"] == "synthetic_gt_hetero"

    nat_arms = arena_sum["step2_natural_subsets"][fam_a]["arms"]
    assert nat_arms["M2000"]["E_mem_source_pool"] == "pure_random_sat3600"
    assert nat_arms["M2000"]["E_gen_source_pool"] == "natural_subset_M2000"
    assert nat_arms["M2000"]["W_definition"] == "eq3_dual_pool_E_mem_pure_random_over_E_gen_structured"
