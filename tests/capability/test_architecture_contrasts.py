"""Dense contrast regression tests using receipt metadata only."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from scripts.capability.s1_supply.run_s1_architecture_suite import (
    build_canonical_s1_architecture_queues,
    build_s1_7_attnres_expansion_queue,
)
from scripts.capability.s1_supply.summarize_s1_architecture_suite import (
    summarize_architecture_receipts,
)
from src.capability.architectures import ARCH_RUN_RECEIPT_SCHEMA, ArchitectureRunSpec

SpecPair = tuple[ArchitectureRunSpec, ArchitectureRunSpec]


@pytest.fixture(scope="module")
def specs() -> SpecPair:
    base = build_canonical_s1_architecture_queues()
    expansion = build_s1_7_attnres_expansion_queue()
    dense = next(s for s in base["s1_5_engram"] if s.run_id == "s1_5_dense_synth25m_ar_150m_muon_e20")
    target = next(
        s for s in expansion
        if s.run_id == "s1_7_attnres_block_looped_k2_shared_synth25m_ar_150m_muon_e20"
    )
    return dense, target


def _receipt(spec: ArchitectureRunSpec, metric: float) -> dict[str, Any]:
    # Mimic the serialized producer, without constructing datasets or models.
    n_train = spec.d_tokens // spec.max_seq_len
    residues = n_train * spec.max_seq_len
    batch = spec.batch_size * spec.grad_accum_steps
    steps_per_epoch = n_train // batch
    total_steps = steps_per_epoch * spec.max_epochs
    tokens_seen = total_steps * batch * spec.max_seq_len
    if spec.pool_type == "natural":
        data_support = {"arm_id": spec.arm_id}
    else:
        data_support = {
            "d_tokens": spec.d_tokens,
            "m_families": spec.m_families,
            "n_train_sequences": n_train,
            "total_train_residues": residues,
        }
    final_eval = {
        **data_support,
        "pool_type": spec.pool_type,
        "epoch": spec.max_epochs,
        "c_eff_core": metric,
        "delta_h_univ_cal": metric,
    }
    return {
        "schema": ARCH_RUN_RECEIPT_SCHEMA,
        "status": "complete",
        "run_id": spec.run_id,
        "pool_type": spec.pool_type,
        "objective": spec.objective,
        "architecture": spec.architecture.to_dict(),
        "run_spec": spec.to_dict(),
        "training_geometry": {
            "world_size": 1,
            "micro_batch_size": spec.batch_size,
            "grad_accum_steps": spec.grad_accum_steps,
            "effective_batch_size": batch,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "n_train_sequences": n_train,
            "total_train_residues": residues,
            "peak_lr": 0.001,
            "warmup_steps": 100,
        },
        "epochs_completed": spec.max_epochs,
        "global_step": total_steps,
        "tokens_seen": tokens_seen,
        "milestones": [final_eval],
        "final_eval": final_eval,
    }


def _row_for(summary: dict[str, Any], run_id: str) -> dict[str, Any]:
    return next(row for row in summary["runs"] if row["run_id"] == run_id)


def _assert_no_contrast(row: dict[str, Any]) -> None:
    assert row.get("dense_baseline_run_id") is None
    assert not any(k.startswith("vs_dense_") and v is not None for k, v in row.items())


def test_cross_campaign_match_uses_dense_with_same_budget(specs: SpecPair) -> None:
    dense, target = specs
    assert dense.batch_size != target.batch_size  # Equal effective batch, different packing.
    longer = replace(dense, run_id=dense.run_id.removesuffix("e20") + "e40", max_epochs=40)
    summary = summarize_architecture_receipts(
        [_receipt(dense, 4.0), _receipt(target, 5.0), _receipt(longer, 12.0)]
    )
    row = _row_for(summary, target.run_id)
    assert row["dense_baseline_run_id"] == dense.run_id
    assert row["vs_dense_c_eff_core"] == 1.0  # The later-sorted 40-epoch receipt would give -7.
    assert row["vs_dense_delta_h_univ_cal"] == 1.0
    assert summary["n_completed_runs"] == 3
    assert summary["counts_by_family"] == {dense.architecture.family: 2, target.architecture.family: 1}


@pytest.mark.parametrize(
    "changes",
    [{"max_epochs": 40}, {"seed": 17}, {"m_families": 1024}, {"grad_accum_steps": 1}],
)
def test_different_budget_seed_or_data_support_does_not_match(specs: SpecPair, changes: dict[str, int]) -> None:
    dense, target = specs
    summary = summarize_architecture_receipts(
        [_receipt(replace(dense, **changes), 4.0), _receipt(target, 5.0)]
    )
    row = _row_for(summary, target.run_id)
    assert row["c_eff_core"] == 5.0
    _assert_no_contrast(row)


def test_natural_matches_data_arm_not_architecture_id(specs: SpecPair) -> None:
    dense, target = (replace(s, pool_type="natural", arm_id="cohort_a") for s in specs)
    other_arm = replace(dense, run_id="other_cohort_dense", arm_id="cohort_b")
    summary = summarize_architecture_receipts([_receipt(other_arm, 12.0), _receipt(target, 5.0)])
    _assert_no_contrast(_row_for(summary, target.run_id))
    summary = summarize_architecture_receipts(
        [_receipt(other_arm, 12.0), _receipt(dense, 4.0), _receipt(target, 5.0)]
    )
    assert _row_for(summary, target.run_id)["dense_baseline_run_id"] == dense.run_id


@pytest.mark.parametrize("missing", ["adamw_baseline", "dense_optimizer", "target_optimizer"])
def test_missing_optimizer_or_same_optimizer_baseline_does_not_match(specs: SpecPair, missing: str) -> None:
    dense, target = specs
    if missing == "adamw_baseline":
        target = replace(target, optimizer="adamw", run_id=target.run_id.replace("_muon_", "_adamw_"))
    reference = _receipt(dense, 4.0)
    treatment = _receipt(target, 5.0)
    if missing == "dense_optimizer":
        del reference["run_spec"]["optimizer"]
    elif missing == "target_optimizer":
        del treatment["run_spec"]["optimizer"]
    summary = summarize_architecture_receipts([reference, treatment])
    row = _row_for(summary, target.run_id)
    assert row["optimizer"] == treatment["run_spec"].get("optimizer")
    _assert_no_contrast(row)


@pytest.mark.parametrize("taps,expected", [(["emb", "norm_f"], 0.95), (["block_1", "norm_f"], None)])
def test_peak_is_reported_alongside_named_embedding_control(specs: SpecPair, taps, expected) -> None:
    rec = _receipt(specs[0], 1.0)
    rec["final_eval"]["layerwise_probes"] = {
        "layer_names": taps,
        "multihop": {"3_hop": {"accuracy_by_layer": [0.95, 0.4], "peak": 0.95, "final": 0.4}},
    }
    row, = summarize_architecture_receipts([rec])["runs"]
    assert row["hop3_embedding_acc"] == expected
    assert row["hop3_peak_acc"] == 0.95 and row["hop3_final_acc"] == 0.4


def test_unbiased_three_hop_columns_and_dense_contrasts(specs: SpecPair) -> None:
    dense, target = specs
    rec_dense = _receipt(dense, 1.0)
    rec_target = _receipt(target, 1.2)
    rec_dense["final_eval"]["layerwise_probes"] = {
        "layer_names": ["emb", "block_1", "norm_f"],
        "multihop": {
            "3_hop": {"accuracy_by_layer": [0.95, 0.90, 0.40], "peak": 0.95, "final": 0.40},
            "3_hop_unbiased": {
                "by_layer": [0.50, 0.62, 0.56],
                "emb": 0.50,
                "peak": 0.62,
                "final": 0.56,
                "peak_layer": "block_1",
                "gain_over_emb": 0.12,
                "erasure_drop": 0.06,
            },
        },
    }
    rec_target["final_eval"]["layerwise_probes"] = {
        "layer_names": ["emb", "block_1", "norm_f"],
        "multihop": {
            "3_hop": {"accuracy_by_layer": [0.95, 0.92, 0.55], "peak": 0.95, "final": 0.55},
            "3_hop_unbiased": {
                "by_layer": [0.50, 0.74, 0.70],
                "emb": 0.50,
                "peak": 0.74,
                "final": 0.70,
                "peak_layer": "block_1",
                "gain_over_emb": 0.24,
                "erasure_drop": 0.04,
            },
        },
    }
    summary = summarize_architecture_receipts([rec_dense, rec_target])
    row = _row_for(summary, target.run_id)
    assert row["hop3_embedding_acc"] == pytest.approx(0.95)
    assert row["hop3_peak_acc"] == pytest.approx(0.95)
    assert row["hop3_final_acc"] == pytest.approx(0.55)
    assert row["hop3_unbiased_emb_acc"] == pytest.approx(0.50)
    assert row["hop3_unbiased_peak_acc"] == pytest.approx(0.74)
    assert row["hop3_unbiased_final_acc"] == pytest.approx(0.70)
    assert row["hop3_unbiased_gain_over_emb"] == pytest.approx(0.24)
    assert row["vs_dense_hop3_unbiased_peak_acc"] == pytest.approx(0.12)
    assert row["vs_dense_hop3_unbiased_final_acc"] == pytest.approx(0.14)


def test_ambiguous_dense_controls_do_not_match(specs: SpecPair) -> None:
    dense, target = specs
    duplicate = replace(dense, run_id="another_dense_control")
    summary = summarize_architecture_receipts(
        [_receipt(dense, 4.0), _receipt(duplicate, 12.0), _receipt(target, 5.0)]
    )
    assert summary["n_completed_runs"] == 3
    for row in summary["runs"]:
        _assert_no_contrast(row)
