"""CPU tests for the common-core holdout of the demand-diversity matrix (supplementary evaluation)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pytest
import torch

from scripts.prospective_validation.run_prospective_demand_supply import main as cli_main
from src.infosd.architectures.spec import LOG2_20
from src.infosd.core.io import write_json_with_sha256
from src.infosd.prospective_validation.demand_supply_matrix import (
    CODE_ROOT,
    COMMON_CORE_ANALYSIS_SCHEMA,
    COMMON_CORE_DETECTABLE_NOTE,
    COMMON_CORE_HOLDOUT_RECEIPT_SCHEMA,
    COMMON_CORE_METRICS,
    CONFIG_A_ID,
    EXPERIMENT_DEMAND_MATRIX,
    FROZEN_DEMAND_REL_PATH,
    PHASE_CALIBRATION,
    POOLED_SCALE_BOOTSTRAP_NOTE,
    PROSPECTIVE_QUEUE_SCHEMA,
    NotFinalCheckpointError,
    ProspectiveNaturalBundle,
    ProspectiveRunSpec,
    analyze_common_core_holdout,
    build_fixed_d_demand_bundles,
    build_prospective_config_model,
    common_core_receipt_path,
    evaluate_common_core_holdout,
    evaluate_unified_three_tier_readout,
    run_prospective_worker_queue,
)
from tests.prospective_validation.test_prospective_demand_supply import _synthesize_source_bundle

CORE_M = 4


def _micro_spec(m_val: int) -> ProspectiveRunSpec:
    return ProspectiveRunSpec(
        run_id=f"demand_cal_m{m_val}_27k_seed20261209",
        experiment=EXPERIMENT_DEMAND_MATRIX,
        phase=PHASE_CALIBRATION,
        config_id=CONFIG_A_ID,
        scale_id="27k",
        target_p_total=27_000,
        m_superfamilies=m_val,
        target_d_tokens=1_200,
        epochs=2,
        target_realized_tokens=2_400,
        seed=20261209,
        max_seq_len=192,
        batch_size=4,
        precision="fp32",
        eval_draws=2,
        eval_max_sequences=6,
    )


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_common_core_holdout_reloads_the_trained_model_and_follows_retraining_workers(tmp_path: Path) -> None:
    """The reloaded weights reproduce a run's own receipt, the common-core score is the registered readout on
    the core tier's unseen-homolog split, a non-final checkpoint is refused, and a retraining worker scores
    every run in the same pass without touching the registered receipts."""
    bundle_dir = tmp_path / "micro_bundle"
    build_fixed_d_demand_bundles(
        bundle_dir,
        source_bundle_dir=_synthesize_source_bundle(tmp_path, seed=20261211),
        target_d_tokens=10_000,
        calibration_m_tiers=(4, 6, 8),
        blind_m_tiers=(10, 12),
        token_abs_tol=140,
        n_length_bins=4,
        min_len=50,
        max_len=160,
        n_unseen_fold_eval=8,
        n_unseen_homolog_eval=8,
        n_train_eval=8,
        seed=20261211,
    )
    specs = [_micro_spec(CORE_M), _micro_spec(8)]
    run_core, run_m8 = (sp.run_id for sp in specs)
    queue = tmp_path / "queue.json"
    write_json_with_sha256(
        queue,
        {
            "schema": PROSPECTIVE_QUEUE_SCHEMA,
            "experiment": EXPERIMENT_DEMAND_MATRIX,
            "phase": PHASE_CALIBRATION,
            "specs": [sp.to_dict() for sp in specs],
        },
    )
    worker_kw: dict[str, Any] = {
        "bundle_dir": bundle_dir,
        "allow_phase": PHASE_CALIBRATION,
        "device": "cpu",
        "checkpoint_interval_sec": 0.0,
        "heartbeat_interval_sec": 0.0,
        "install_signal_handlers": False,
    }

    # Registered runs: the worker without the option writes no common-core receipt
    registered = tmp_path / "registered"
    res = run_prospective_worker_queue(queue, registered, **worker_kw)
    assert res["completed_run_ids"] == [run_core, run_m8]
    assert not (registered / "common_core_holdout").exists()
    registered_bytes = {p.name: p.read_bytes() for p in sorted((registered / "runs").iterdir())}

    # A checkpoint that has not seen every token of the receipt is refused; a run without weights is listed
    stale = tmp_path / "stale"
    shutil.copytree(registered / "runs", stale / "runs")
    shutil.copytree(registered / "checkpoints" / run_m8, stale / "checkpoints" / run_m8)
    stale_ckpt = stale / "checkpoints" / run_m8 / "ckpt_latest.pt"
    payload = torch.load(stale_ckpt, map_location="cpu", weights_only=False)
    payload["realized_tokens_seen"] -= 64
    torch.save(payload, stale_ckpt)
    bundle = ProspectiveNaturalBundle(bundle_dir)
    with pytest.raises(NotFinalCheckpointError, match="not the final state"):
        evaluate_common_core_holdout(run_m8, stale, bundle=bundle, core_m=CORE_M, device="cpu")
    cli_args = ["evaluate-common-core-holdout", "--bundle-dir", str(bundle_dir), "--core-m", str(CORE_M), "--device", "cpu"]
    assert cli_main([*cli_args, "--out-dir", str(stale)]) == 1
    assert not (stale / "common_core_holdout").exists()

    # Existing weights, one job over the output directory
    assert cli_main([*cli_args, "--out-dir", str(registered)]) == 0
    rec_core = _read(common_core_receipt_path(registered, run_core))
    rec_m8 = _read(common_core_receipt_path(registered, run_m8))
    receipt_m8 = _read(registered / "runs" / f"{run_m8}.json")
    for rec in (rec_core, rec_m8):
        assert rec["schema"] == COMMON_CORE_HOLDOUT_RECEIPT_SCHEMA
        assert rec["common_core_m_superfamilies"] == CORE_M
        assert rec["checkpoint"]["realized_tokens_seen"] == 2_400
        assert rec["reproduction"] is None
        # Reload identity: the weights on disk are the model the receipt was evaluated from
        assert max(abs(v) for v in rec["own_holdout"]["rescored_minus_receipt"].values()) < 1.0e-9
        core = rec["common_core"]
        assert math.isclose(core["delta_h_shared_cal"] + core["delta_h_family"], LOG2_20 - core["L_H_cal"], abs_tol=1.0e-9)
    # The core tier's own holdout is the common core; another tier keeps its unseen-fold tier and changes L_H
    assert all(rec_core["common_core"][k] == rec_core["own_holdout"]["receipt"][k] for k in COMMON_CORE_METRICS)
    for key in ("T_F_star", "L_F_cal", "L_T_cal", "delta_h_shared_cal"):
        assert math.isclose(rec_m8["common_core"][key], receipt_m8[key], abs_tol=1.0e-9)
    assert abs(rec_m8["common_core"]["L_H_cal"] - receipt_m8["L_H_cal"]) > 1.0e-4

    # Independent of the evaluation's helpers: the registered readout arguments on the core tier's split
    spec_m8 = specs[1]
    stores = bundle.load_tier_stores(8, eval_max_sequences=spec_m8.eval_max_sequences)
    core_holdout = bundle.load_tier_stores(CORE_M, eval_max_sequences=spec_m8.eval_max_sequences)["unseen_homolog"]
    assert rec_m8["common_core"]["total_residues"] == int(core_holdout.lengths.sum())
    model, _, _ = build_prospective_config_model(
        spec_m8.config_id,
        spec_m8.scale_id,
        target_p_total=spec_m8.target_p_total,
        max_seq_len=max(spec_m8.max_seq_len, int(stores["train"].lengths.max()) + 16),
        device=torch.device("cpu"),
        bpe_vocab_size=spec_m8.bpe_vocab_size,
    )
    final = torch.load(registered / "checkpoints" / run_m8 / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(final["model_state_dict"], strict=True)
    direct = evaluate_unified_three_tier_readout(
        model,
        eval_train_store=stores["eval_train"],
        unseen_homolog_store=core_holdout,
        unseen_fold_store=stores["unseen_fold"],
        batch_size=8,
        precision="fp32",
        n_draws=2,
        eval_seed=20261209,
    )
    for key in COMMON_CORE_METRICS:
        assert math.isclose(rec_m8["common_core"][key], direct[key], abs_tol=1.0e-9)

    # Retraining worker: same run ids, separate output directory, evaluation in the same pass
    retrained = tmp_path / "retrained"
    retrain_kw = {**worker_kw, "common_core_m": CORE_M, "registered_runs_dir": registered / "runs"}
    with pytest.raises(ValueError, match="output directory of their own"):
        run_prospective_worker_queue(queue, registered, **retrain_kw)
    res = run_prospective_worker_queue(queue, retrained, **retrain_kw)
    assert res["completed_run_ids"] == [run_core, run_m8]
    for rid in (run_core, run_m8):
        rec = _read(common_core_receipt_path(retrained, rid))
        deviation = rec["reproduction"]["retrained_minus_registered"]
        assert set(COMMON_CORE_METRICS) <= set(deviation)
        assert max(abs(v) for v in deviation.values()) < 1.0e-9  # CPU retraining is deterministic
        assert max(abs(v) for v in rec["own_holdout"]["rescored_minus_receipt"].values()) < 1.0e-9
    assert {p.name: p.read_bytes() for p in sorted((registered / "runs").iterdir())} == registered_bytes

    # An eviction between the run receipt and the common-core receipt: the next pass evaluates the kept weights
    retrained_run_bytes = (retrained / "runs" / f"{run_m8}.json").read_bytes()
    first = common_core_receipt_path(retrained, run_m8).read_bytes()
    common_core_receipt_path(retrained, run_m8).unlink()
    res = run_prospective_worker_queue(queue, retrained, **retrain_kw)
    assert res["completed_run_ids"] == [run_m8] and res["already_complete_run_ids"] == [run_core]
    assert (retrained / "runs" / f"{run_m8}.json").read_bytes() == retrained_run_bytes
    again = _read(common_core_receipt_path(retrained, run_m8))
    assert {k: v for k, v in again.items() if k != "evaluated_at_utc"} == {
        k: v for k, v in json.loads(first).items() if k != "evaluated_at_utc"
    }
    res = run_prospective_worker_queue(queue, retrained, **retrain_kw)
    assert res["completed_run_ids"] == [] and res["already_complete_run_ids"] == [run_core, run_m8]


# --- Analysis on synthetic curves -------------------------------------------------------------------------

FROZEN_DEMAND = json.loads((CODE_ROOT / FROZEN_DEMAND_REL_PATH).read_text(encoding="utf-8"))
P_TIERS = {str(c["scale_id"]): int(c["P_total"]) for c in FROZEN_DEMAND["calibration_cells"]["512"]}
CURVE_SLOPE = 0.02  # bits/res per unit ln P below the knee
CONSTANT_OFFSET = -0.008


def _knee_curve(log_p: float) -> float:
    """Linear in `ln P` with slope `CURVE_SLOPE` below a knee near 20M parameters, flat above it."""
    width = 0.4
    return 0.47 - CURVE_SLOPE * width * math.log1p(math.exp((math.log(2.0e7) - log_p) / width))


def _write_core_receipt(directory: Path, run_id: str, m_val: int, tier: str, seed: int, reuse: float, **overrides: Any) -> None:
    write_json_with_sha256(
        directory / f"{run_id}.json",
        {
            "schema": COMMON_CORE_HOLDOUT_RECEIPT_SCHEMA,
            "run_id": run_id,
            "experiment": EXPERIMENT_DEMAND_MATRIX,
            "config_id": CONFIG_A_ID,
            "scale_id": tier,
            "seed": seed,
            "m_superfamilies": m_val,
            "parameter_counts": {"n_params_total": P_TIERS[tier]},
            "common_core_m_superfamilies": 512,
            "common_core": {"delta_h_shared_cal": 0.3, "delta_h_family": reuse - 0.3},
            "own_holdout": {"rescored_minus_receipt": dict.fromkeys(COMMON_CORE_METRICS, 1.0e-7)},
            "reproduction": None,
            **overrides,
        },
    )


def test_common_core_analysis_separates_a_capacity_shift_from_a_constant_offset(tmp_path: Path) -> None:
    """On a curve with a knee, over the run ids of the registered design: M = 2048 follows the K_reuse law (a
    horizontal shift, so its offset vanishes above the knee), M = 1024 differs by a constant offset (flat
    trend), M = 4096 is partial."""
    prior = FROZEN_DEMAND["published_prior"]

    def k_reuse(m_val: int) -> float:
        return prior["K_shared_bits"] + prior["A_bits"] * m_val ** prior["alpha"]

    law_2048 = math.log(k_reuse(2048) / k_reuse(512))
    rng = np.random.default_rng(7)
    receipts = tmp_path / "common_core_holdout"
    retrained = tmp_path / "retrained_common_core_holdout"
    worlds = {512: lambda x: _knee_curve(x), 1024: lambda x: _knee_curve(x) + CONSTANT_OFFSET, 2048: lambda x: _knee_curve(x - law_2048)}
    for m_val, curve in worlds.items():
        for cell in FROZEN_DEMAND["calibration_cells"][str(m_val)]:
            for run_id, seed in zip(cell["run_ids"], cell["seeds"]):
                reuse = curve(math.log(cell["P_total"])) + rng.normal(0.0, 4.0e-4)
                _write_core_receipt(receipts, run_id, m_val, cell["scale_id"], seed, reuse)
    # A run the freeze excluded (it shares a cell with its registered rerun) is listed and left out
    excluded = next(r for r in FROZEN_DEMAND["excluded_runs"] if r["cell"][1] in P_TIERS)
    _write_core_receipt(receipts, excluded["run_id"], *excluded["cell"], 0.9)
    for tier in ("8m", "20m", "50m", "125m"):
        _write_core_receipt(
            retrained,
            f"demand_blind_m4096_{tier}_seed20261209",
            4096,
            tier,
            20261209,
            _knee_curve(math.log(P_TIERS[tier])) - 0.01,
            reproduction={
                "registered_receipt_sha256": "0" * 64,
                "retrained_minus_registered": dict.fromkeys(COMMON_CORE_METRICS, -0.002),
            },
        )

    out = tmp_path / "analysis.json"
    assert cli_main(
        ["analyze-common-core-holdout", "--common-core-dir", str(receipts), "--common-core-dir", str(retrained),
         "--output-json", str(out), "--n-bootstrap", "400"]
    ) == 0
    res = _read(out)
    assert res["schema"] == COMMON_CORE_ANALYSIS_SCHEMA and res["common_core_m_superfamilies"] == 512
    assert res["n_runs_by_m"] == {"512": 24, "1024": 24, "2048": 24, "4096": 4}
    assert res["outside_registered_design"] == [excluded["run_id"]]
    assert math.isclose(res["K_reuse_law"]["log_shift_by_m"]["2048"], law_2048, rel_tol=1.0e-12)
    assert len(res["reading"]) == 3 and res["bootstrap"]["method"] == POOLED_SCALE_BOOTSTRAP_NOTE
    assert math.isclose(res["reload_check"]["max_abs_rescored_minus_receipt"]["L_H_cal"], 1.0e-7)
    assert res["reproduction"]["n_retrained_runs_with_registered_receipt"] == 4
    assert math.isclose(res["reproduction"]["max_abs_retrained_minus_registered"]["delta_h_family"], 0.002)

    # Capacity shift: recovered beside the law, with an offset that shrinks towards large P as the law predicts
    shifted = res["by_m"]["2048"]
    assert {key: sd["df"] for key, sd in shifted["seed_sd"].items()} == {"m": 16, "common_core_m": 16}
    assert all(abs(sd["sd"] - 4.0e-4) < 1.5e-4 for sd in shifted["seed_sd"].values())
    lo, hi = shifted["shift"]["interval95"]
    assert abs(shifted["shift"]["delta_hat"] - law_2048) < 0.06 and hi - lo < 0.1
    assert shifted["shift"]["interval_covers"] == {"law": lo <= law_2048 <= hi, "no_shift": False}
    # Every tier of both curves is in the fit; the knee is not a cubic, which the residual of the fit shows
    scatter = shifted["shift"]["residual_to_seed_variance"]
    assert shifted["shift"]["n_tiers_inside_reference_range"] == 7 and scatter > 3.0
    assert f"scatter about the fitted curve with {scatter:.1f} times the seed variance" in shifted["reading"]
    offsets = [t["offset_bits_per_res"] for t in shifted["tiers"]]
    assert abs(offsets[0] + CURVE_SLOPE * law_2048) < 1.5e-3 and abs(offsets[-1]) < 1.5e-3
    predicted = [t["offset_predicted_by_law"] for t in shifted["tiers"]]
    assert predicted[:2] == [None, None]  # P e^-delta lies below the smallest tier: never extrapolated
    assert all(abs(o - p) < 1.5e-3 for o, p in zip(offsets[2:], predicted[2:]))
    trend = shifted["offset_trend"]
    assert trend["interval95"][0] > 0.0 and trend["predicted_by_law"]["scale_ids"] == list(P_TIERS)[2:]
    assert abs(trend["predicted_by_law"]["slope_per_ln_P"] - trend["predicted_by_law"]["measured_slope_on_these_tiers"]) < 5.0e-4
    assert "shrinking in magnitude towards large P" in shifted["reading"]
    # Every offset carries its detectable size: seed noise of both curves over the cells' seed counts
    sd_m, sd_core = (shifted["seed_sd"][key]["sd"] for key in ("m", "common_core_m"))
    for tier in shifted["tiers"]:
        det, law = tier["detectable"], tier["offset_predicted_by_law"]
        assert math.isclose(det["se"], math.sqrt(sd_m**2 / tier["n_seeds"]["m"] + sd_core**2 / tier["n_seeds"]["common_core_m"]))
        assert math.isclose(det["detectable_3se"], 3.0 * det["se"]) and math.isclose(det["detectable_2se"], 2.0 * det["se"])
        assert (det["law_offset_in_se"] is None) == (law is None)
        if law is not None:
            n = det["seeds_per_cell_for_law_offset_at_3se"]
            assert math.sqrt((sd_m**2 + sd_core**2) / n) <= abs(law) / 3.0 < math.sqrt((sd_m**2 + sd_core**2) / max(n - 1, 1e-9))
    law_mean = shifted["law_tiers_mean_offset"]
    assert law_mean["scale_ids"] == list(P_TIERS)[2:] and math.isclose(law_mean["offset_predicted_by_law"], float(np.mean(predicted[2:])))
    assert math.isclose(law_mean["detectable"]["se"], math.sqrt(sum(t["detectable"]["se"] ** 2 for t in shifted["tiers"][2:])) / len(law_mean["scale_ids"]))
    assert f"is {law_mean['detectable']['law_offset_in_se']:+.1f} standard errors" in shifted["reading"]
    assert res["detectable_effect"] == COMMON_CORE_DETECTABLE_NOTE

    # Constant offset: recovered, flat with capacity, and unlike the slope the law predicts on this curve
    constant = res["by_m"]["1024"]
    mean_offset = constant["mean_offset"]
    assert abs(mean_offset["offset_bits_per_res"] - CONSTANT_OFFSET) < 4.0e-4
    assert mean_offset["interval95"][0] < mean_offset["offset_bits_per_res"] < mean_offset["interval95"][1]
    assert all(abs(t["offset_bits_per_res"] - CONSTANT_OFFSET) < 1.5e-3 for t in constant["tiers"])
    flat = constant["offset_trend"]
    assert abs(flat["slope_per_ln_P"]) < 2.5e-4 < flat["predicted_by_law"]["slope_per_ln_P"]
    assert flat["predicted_by_law"]["slope_per_ln_P"] > flat["interval95"][1]
    # The wording follows the interval
    covers_zero = flat["interval95"][0] <= 0.0 <= flat["interval95"][1]
    assert ("no resolved change with capacity" in constant["reading"]) == covers_zero
    # The shift statistic alone cannot tell the two apart: below the knee an offset is a shift of offset / slope
    assert abs(constant["shift"]["delta_hat"] + CONSTANT_OFFSET / CURVE_SLOPE) < 0.08
    assert constant["shift"]["interval_covers"]["no_shift"] is False

    # Partial tier: four capacity tiers with one seed give offsets, no shift, and no interval (no replicated cell)
    partial = res["by_m"]["4096"]
    assert [t["scale_id"] for t in partial["tiers"]] == ["8m", "20m", "50m", "125m"]
    assert abs(partial["mean_offset"]["offset_bits_per_res"] + 0.01) < 1.0e-3
    assert partial["shift"]["status"] == "unresolved" and partial["shift"]["interval95"] is None
    assert partial["shift"]["delta_hat"] is None and partial["shift"]["residual_to_seed_variance"] is None
    assert partial["seed_sd"]["m"] == {"sd": None, "df": 0} and partial["seed_sd"]["common_core_m"]["df"] == 16
    assert partial["mean_offset"]["interval95"] is None and partial["offset_trend"]["interval95"] is None
    assert all(t["interval95"] is None for t in partial["tiers"])
    assert all(t["detectable"] is None for t in partial["tiers"]) and partial["mean_offset"]["detectable"] is None
    assert "unresolved" in partial["reading"] and "No intervals" in partial["reading"]

    # Inconsistent inputs are errors: one run scored twice, or nothing to analyze
    with pytest.raises(RuntimeError, match="More than one common-core receipt"):
        analyze_common_core_holdout([receipts, receipts], tmp_path / "twice.json")
    outside = tmp_path / "outside_design"  # receipts, but none of a registered run
    _write_core_receipt(outside, excluded["run_id"], *excluded["cell"], 0.9)
    with pytest.raises(RuntimeError, match="No common-core receipts of the registered design"):
        analyze_common_core_holdout([outside], tmp_path / "none.json")
    # A directory that holds nothing yet is a state; a path that is no directory is a mistake in the command
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError, match="nothing has been written there yet"):
        analyze_common_core_holdout([tmp_path / "empty"], tmp_path / "none.json")
    with pytest.raises(NotADirectoryError):
        analyze_common_core_holdout([tmp_path / "missing"], tmp_path / "none.json")
