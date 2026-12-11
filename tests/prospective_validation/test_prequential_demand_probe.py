"""CPU tests for the single-pass prequential demand probe."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from scripts.prospective_validation.run_prospective_demand_supply import main as cli_main
from src.infosd.architectures.spec import LN2, LOG2_20
from src.infosd.core.io import write_json_with_sha256
from src.infosd.panmodal_arena import prequential_demand
from src.infosd.prospective_validation.demand_supply_matrix import (
    CODE_ROOT,
    CONFIG_A_ID,
    EXPERIMENT_PREQUENTIAL_PROBE,
    FROZEN_DEMAND_REL_PATH,
    PHASE_MEASUREMENT,
    ProspectiveNaturalBundle,
    ProspectiveRunSpec,
    _build_epoch_length_sorted_microbatches,
    _cell_training_fields,
    build_fixed_d_demand_bundles,
    build_prospective_config_model,
    enforce_prospective_phase_and_blind_gate,
)
from src.infosd.prospective_validation.prequential_demand_probe import (
    ONE_MEASUREMENT_TWO_READINGS_NOTE,
    PROBE_PRIMARY_LEVEL,
    PROBE_TIER_UNITS_NOTE,
    DEMAND_AXIS_NOTE,
    FLAT_DATA_VOLUME_SLOPE_NOTE,
    RELABELLING_IS_INVALID_NOTE,
    PROBE_ANALYSIS_SCHEMA,
    PROBE_FAMILY_COUNT_NOTE,
    PROBE_INTERMEDIATE_EVAL_DRAWS,
    PROBE_LR_SCHEDULE,
    PROBE_MEASUREMENT_NOTE,
    PROBE_QUEUE_SCHEMA,
    PROBE_REFERENCE_WINDOW_STEPS,
    PROBE_RUN_RECEIPT_SCHEMA,
    PROBE_TOTAL_CODE_NOTE,
    PUBLISHED_CORPUS_CROSSING_NOTE,
    analyze_prequential_demand_probe,
    execute_probe_run,
    extrapolate_prequential_demand,
    probe_evaluation_steps,
    probe_receipt_path,
    probe_run_id,
    probe_step_log_path,
    run_probe_worker_queue,
)
from src.infosd.prospective_validation.prequential_demand_probe import _one_measurement_two_readings
from src.infosd.supply_demand.corpus import sha256_file
from src.infosd.supply_demand.objectives import compute_objective_loss, prepare_mlm15_batch
from src.infosd.supply_demand.training import setup_distributed
from tests.prospective_validation.test_prospective_demand_supply import _synthesize_source_bundle

CORE_M = 4
SEED = 20261209


def _micro_spec(m_val: int, seed: int = SEED) -> ProspectiveRunSpec:
    return ProspectiveRunSpec(
        run_id=probe_run_id(m_val, "27k", seed),
        experiment=EXPERIMENT_PREQUENTIAL_PROBE,
        phase=PHASE_MEASUREMENT,
        config_id=CONFIG_A_ID,
        scale_id="27k",
        target_p_total=27_000,
        m_superfamilies=m_val,
        target_d_tokens=10_000,
        epochs=1,
        target_realized_tokens=10_000,
        seed=seed,
        max_seq_len=192,
        batch_size=4,
        lr_schedule=PROBE_LR_SCHEDULE,
        precision="fp32",
        eval_draws=6,
        eval_max_sequences=6,
    )


def _micro_bundle(tmp_path: Path) -> Path:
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
    return bundle_dir


def _write_queue(path: Path, specs: list[ProspectiveRunSpec], *, world_size: int = 1) -> Path:
    write_json_with_sha256(
        path,
        {
            "schema": PROBE_QUEUE_SCHEMA,
            "experiment": EXPERIMENT_PREQUENTIAL_PROBE,
            "world_size": world_size,
            "common_core_m_superfamilies": CORE_M,
            "specs": [sp.to_dict() for sp in specs],
        },
    )
    return path


def _step_log(out_dir: Path, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = probe_step_log_path(out_dir, run_id).read_text(encoding="utf-8").splitlines()
    return json.loads(lines[0]), [json.loads(line) for line in lines[1:]]


def test_probe_queue_replicates_the_demand_design_for_one_pass(tmp_path: Path) -> None:
    """Every M tier of the demand design at the probe sizes and the design's seeds, the small size last, each
    run differing from the design's run only in its length and learning-rate schedule."""
    queue = tmp_path / "queue.json"
    assert cli_main(["queue-prequential-demand-probe", "--queue-json", str(queue)]) == 0
    doc = json.loads(queue.read_text(encoding="utf-8"))
    design = json.loads((CODE_ROOT / FROZEN_DEMAND_REL_PATH).read_text(encoding="utf-8"))["blind_design"]
    specs = [ProspectiveRunSpec.from_dict(item) for item in doc["specs"]]
    assert (doc["world_size"], doc["common_core_m_superfamilies"]) == (8, 512)
    assert (doc["fit_m_tiers"], doc["check_m_tiers"]) == ([512, 1024, 2048], [4096, 8192])
    assert len(specs) == 45 and len({sp.run_id for sp in specs}) == 45
    assert {(sp.m_superfamilies, sp.scale_id) for sp in specs} == {
        (m, s) for m in (512, 1024, 2048, 4096, 8192) for s in ("50m", "125m", "8m")
    }
    assert [sp.scale_id for sp in specs[:30]].count("8m") == 0 and {sp.scale_id for sp in specs[30:]} == {"8m"}
    # The first ten runs are one seed of every M at both large sizes
    assert {(sp.m_superfamilies, sp.scale_id, sp.seed) for sp in specs[:10]} == {
        (m, s, specs[0].seed) for m in (512, 1024, 2048, 4096, 8192) for s in ("50m", "125m")
    }
    for sp in specs:
        assert sp.run_id == probe_run_id(sp.m_superfamilies, sp.scale_id, sp.seed)
        assert sp.seed in design["seeds_by_tier"][sp.scale_id]
        expected = {**_cell_training_fields(design, sp.scale_id), "epochs": 1, "target_realized_tokens": 64_000_000, "lr_schedule": "constant"}
        assert {key: sp.to_dict()[key] for key in expected} == expected
        # The registered worker does not run probe specs
        with pytest.raises(RuntimeError, match="Measurement phase guard"):
            enforce_prospective_phase_and_blind_gate(sp, allow_phase=PHASE_MEASUREMENT)


def test_single_pass_scores_every_sequence_once_before_its_update(tmp_path: Path) -> None:
    """One pass, every training sequence scored exactly once on the weights that have not yet seen it, with the
    step log in the flagship format, evaluations along the pass and a rerun that reproduces the series."""
    bundle_dir = _micro_bundle(tmp_path)
    specs = [_micro_spec(CORE_M), _micro_spec(10)]
    run_core, run_m10 = (sp.run_id for sp in specs)
    queue = _write_queue(tmp_path / "queue.json", specs)
    out = tmp_path / "probe"
    worker = ["run-prequential-demand-probe-worker", "--queue-json", str(queue), "--bundle-dir", str(bundle_dir), "--device", "cpu"]
    assert cli_main([*worker, "--out-dir", str(out)]) == 0
    assert not list((out / "leases").glob("*.lease"))

    bundle = ProspectiveNaturalBundle(bundle_dir)
    for sp in specs:
        receipt = json.loads(probe_receipt_path(out, sp.run_id).read_text(encoding="utf-8"))
        header, records = _step_log(out, sp.run_id)
        train = bundle.load_tier_stores(sp.m_superfamilies)["train"]
        single_pass, learner = receipt["single_pass"], receipt["learner"]
        n_steps = single_pass["n_steps"]
        assert receipt["schema"] == PROBE_RUN_RECEIPT_SCHEMA and receipt["status"] == "complete"

        # Flagship step-log format: header, then one record per step with contiguous steps and token accounting
        assert header["record"] == "segment_header" and header["start_global_step"] == 0 and header["start_realized_tokens"] == 0
        assert header["run_id"] == sp.run_id and header["config_sha256"] == receipt["provenance"]["config_sha256"]
        assert {"index_sha256", "sampler_seed", "global_batch_items", "n_seq_per_global_batch", "n_3d_per_global_batch"} <= set(header)
        counts = header["parameter_counts"]
        assert counts["P_total"] == receipt["parameter_counts"]["n_params_total"] == counts["P_active"] > counts["P_trunk"] > 0
        assert [r["global_step"] for r in records] == list(range(1, n_steps + 1))
        assert {r["phase"] for r in records} == {"mlm_15"} and {r["sampler_epoch"] for r in records} == {0}
        seen = 0
        for r in records:
            assert r["realized_tokens_seen"] - r["step_tokens"] == seen
            seen = r["realized_tokens_seen"]

        # One pass: every residue of the training set is passed once and 15% of each sequence is scored once
        assert seen == single_pass["realized_tokens_seen"] == receipt["realized_dataset_d_tokens"] == int(train.total_tokens)
        scored = int(torch.clamp(torch.round(torch.as_tensor(train.lengths, dtype=torch.float32) * 0.15), min=1).sum())
        assert sum(r["seq_doc_coded_tokens"] for r in records) == single_pass["coded_tokens"] == scored
        assert sum(r["seq_doc_code_bits"] for r in records) == pytest.approx(single_pass["code_bits"], rel=1e-12)
        assert all(r["struct_doc_coded_tokens"] == 0 and r["struct_doc_code_bits"] == 0.0 for r in records)
        assert "before that batch's update" in single_pass["prequential_loss"] and "no active dropout" in single_pass["prequential_loss"]

        # Learner: linear warm-up, then the constant peak rate; the batch and rate are on record
        warmup = learner["warmup_steps"]
        assert [r["lr_multiplier"] for r in records] == [min(1.0, s / warmup) for s in range(1, n_steps + 1)]
        assert records[-1]["lr_multiplier"] == 1.0 and 1 <= warmup < n_steps / 4
        assert learner["global_batch_sequences"] == header["global_batch_items"] == 4 and learner["peak_lr"] == header["peak_lr"] > 0.0

        # Evaluations along the pass, the last at its end with the registered number of masking draws
        evaluations = receipt["evaluations"]
        assert [e["global_step"] for e in evaluations] == probe_evaluation_steps(n_steps) and evaluations[-1]["global_step"] == n_steps
        assert [e["n_draws"] for e in evaluations] == [PROBE_INTERMEDIATE_EVAL_DRAWS] * (len(evaluations) - 1) + [6]
        assert [e["realized_tokens_seen"] for e in evaluations] == [records[e["global_step"] - 1]["realized_tokens_seen"] for e in evaluations]
        assert all(0.0 < e[key] < LOG2_20 + 1.0 for e in evaluations for key in ("L_T", "L_H", "L_F"))
        own_is_core = [e["common_core"]["L_H"] == e["L_H"] for e in evaluations]
        assert all(own_is_core) if sp.m_superfamilies == CORE_M else not any(own_is_core)

    # Scored before the update: step 1 is the freshly initialized model's loss on the first batch, and step 2 is
    # no longer that model's loss on the second batch
    sp = specs[1]
    train = bundle.load_tier_stores(sp.m_superfamilies)["train"]
    _, records = _step_log(out, run_m10)
    torch.manual_seed(SEED)
    fresh, _, _ = build_prospective_config_model(
        CONFIG_A_ID, "27k", target_p_total=27_000, max_seq_len=max(192, int(train.lengths.max()) + 16), device=torch.device("cpu")
    )
    batches = _build_epoch_length_sorted_microbatches(train.lengths, micro_batch_size=4, world_size=1, seed=SEED, epoch_1based=1)
    fresh_bits = []
    for step in (1, 2):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(SEED + 1_000_003 + 97 * (step - 1))
        tokens, lengths = train.collate_indices(batches[step - 1][0], device=torch.device("cpu"), pad_to_multiple=8)
        batch = prepare_mlm15_batch(tokens, lengths, mask_fraction=0.15, objective="mlm_15", generator=gen)
        with torch.no_grad():
            loss = compute_objective_loss(fresh(batch.input_ids, batch.attention_mask, right_padded=True), batch)
        assert int(batch.loss_mask.sum()) == records[step - 1]["seq_doc_coded_tokens"]
        fresh_bits.append(float(loss) / LN2 * int(batch.loss_mask.sum()))
    assert records[0]["seq_doc_code_bits"] == pytest.approx(fresh_bits[0], rel=1e-6)
    assert abs(records[1]["seq_doc_code_bits"] - fresh_bits[1]) > 1e-4 * fresh_bits[1]

    # A second worker pass runs nothing; a rerun elsewhere reproduces the series from the seed
    assert run_probe_worker_queue(queue, out, bundle_dir=bundle_dir, device="cpu") == {
        "status": "ok", "completed_run_ids": [], "already_complete_run_ids": [run_core, run_m10],
    }
    rerun = tmp_path / "rerun"
    res = run_probe_worker_queue(_write_queue(tmp_path / "one.json", [sp]), rerun, bundle_dir=bundle_dir, device="cpu")
    assert res["completed_run_ids"] == [run_m10]
    _, again = _step_log(rerun, run_m10)
    assert [r["seq_doc_coded_tokens"] for r in again] == [r["seq_doc_coded_tokens"] for r in records]
    assert [r["seq_doc_code_bits"] for r in again] == pytest.approx([r["seq_doc_code_bits"] for r in records], rel=1e-9)

    # Refusals: a worker of another world size, and a run spec that is not a probe run
    with pytest.raises(RuntimeError, match="world size 8"):
        run_probe_worker_queue(_write_queue(tmp_path / "wide.json", [sp], world_size=8), tmp_path / "wide", bundle_dir=bundle_dir, device="cpu")
    with pytest.raises(ValueError, match="not a probe run"):
        execute_probe_run(replace(sp, lr_schedule="wsd"), tmp_path / "decayed", bundle=bundle, ctx=setup_distributed(device="cpu"))
    assert not (tmp_path / "decayed").exists()


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #

SYNTHETIC_STEPS = 256
SYNTHETIC_CODED_PER_STEP = 1_000
PLANTED = {"K_shared_bits": 20_000.0, "A_bits": 300.0, "alpha": 0.6}


def _planted_k(m_val: float) -> float:
    return PLANTED["K_shared_bits"] + PLANTED["A_bits"] * float(m_val) ** PLANTED["alpha"]


def _write_synthetic_run(
    out: Path,
    m_val: int,
    scale: str,
    seed: int,
    p_total: int,
    level: Callable[[int], float],
    *,
    step_tokens: int = 6_600,
) -> None:
    """A finished probe run whose stream loss at step `s` is `level(s)`, in the files the worker writes."""
    run_id = probe_run_id(m_val, scale, seed)
    log_path = probe_step_log_path(out, run_id)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "record": "segment_header", "run_id": run_id, "arch_family": CONFIG_A_ID, "scale_tier": scale, "git_commit": "0" * 40,
        "config_sha256": "c" * 64, "start_global_step": 0, "start_realized_tokens": 0, "world_size": 8,
        "parameter_counts": {"P_total": p_total, "P_trunk": p_total - 4_000, "P_active": p_total},
        "index_sha256": f"{m_val:064d}", "sampler_seed": seed, "global_batch_items": 512, "n_seq_per_global_batch": 512,
        "n_3d_per_global_batch": 0,
    }
    records = [
        {
            "global_step": s, "realized_tokens_seen": s * step_tokens, "step_tokens": step_tokens, "sampler_epoch": 0,
            "phase": "mlm_15", "lr_multiplier": 1.0, "loss_total": level(s) * LN2, "seq_doc_coded_tokens": SYNTHETIC_CODED_PER_STEP,
            "seq_doc_code_bits": SYNTHETIC_CODED_PER_STEP * level(s), "struct_doc_coded_tokens": 0, "struct_doc_code_bits": 0.0,
            "step_wall_sec": 0.3, "unix_time": 1_800_000_000.0 + s,
        }
        for s in range(1, SYNTHETIC_STEPS + 1)
    ]
    log_path.write_text("".join(json.dumps(row) + "\n" for row in (header, *records)), encoding="utf-8")
    # After step g the model stands at the loss of the next batch; unseen folds sit 0.1 bits above the homologs
    evaluations = [
        {
            "global_step": g, "realized_tokens_seen": g * step_tokens, "n_draws": 4, "L_T": level(g + 1), "L_H": level(g + 1),
            "L_F": level(g + 1) + 0.1, "delta_h_family": 0.1, "common_core": {"L_H": level(g + 1) + 0.01},
        }
        for g in probe_evaluation_steps(SYNTHETIC_STEPS)
    ]
    write_json_with_sha256(
        probe_receipt_path(out, run_id),
        {
            "schema": PROBE_RUN_RECEIPT_SCHEMA, "status": "complete", "run_id": run_id, "scale_id": scale, "seed": seed,
            "m_superfamilies": m_val,
            "architecture_meta": {"scale_id": scale, "output_vocab_size": 20, "n_params_total": p_total},
            "single_pass": {"n_steps": SYNTHETIC_STEPS, "realized_tokens_seen": SYNTHETIC_STEPS * step_tokens},
            "learner": {"global_batch_sequences": 512, "mean_step_tokens": float(step_tokens), "peak_lr": 1.0e-3, "warmup_steps": 13},
            "step_log": {"file": log_path.name, "sha256": sha256_file(log_path)},
            "evaluations": evaluations,
        },
    )


def test_probe_analysis_recovers_a_planted_law_and_declines_to_fit_a_flat_unsaturated_one(tmp_path: Path) -> None:
    """With a saturating stream whose absorbed bits follow `K_shared + A M^alpha`, the analysis returns the planted
    K_hat, exponent, check-tier predictions and extrapolation, and tells the laws apart; with a loss still falling
    like `-b ln t` and no dependence on M it reports no plateau, the slope `b`, and no identified law."""
    m_tiers = (512, 1024, 2048, 4096, 8192)
    decay = np.exp(-np.arange(1, SYNTHETIC_STEPS + 1) / 8.0).sum()

    saturating = tmp_path / "saturating"
    for scale, p_total in (("50m", 50_000_000), ("125m", 125_000_000)):
        for m_val in m_tiers:
            for seed, jitter in ((20261209, -0.003), (20261219, 0.0), (20261229, 0.003)):
                amplitude = _planted_k(m_val) * (1.0 + jitter) / (SYNTHETIC_CODED_PER_STEP * decay)
                _write_synthetic_run(saturating, m_val, scale, seed, p_total, lambda s, c=amplitude: 3.9 + c * math.exp(-s / 8.0))
    out_json = tmp_path / "saturating.json"
    assert cli_main(["analyze-prequential-demand-probe", "--probe-dir", str(saturating), "--output-json", str(out_json), "--m-full", "57285"]) == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["schema"] == PROBE_ANALYSIS_SCHEMA and doc["n_runs"] == 30 and doc["reading"][-1] == PROBE_MEASUREMENT_NOTE
    assert doc["estimator"]["reference_window_steps"] == PROBE_REFERENCE_WINDOW_STEPS and doc["primary_level"] == "online_window"
    assert (doc["fit_m_tiers"], doc["check_m_tiers"]) == ([512, 1024, 2048], [4096, 8192])
    for scale in ("50m", "125m"):
        for level in ("online_window", "L_H"):
            block = doc["by_scale"][scale]["levels"][level]
            for m_val in m_tiers:
                cell = block["K_hat_bits"]["by_m"][str(m_val)]
                assert cell["mean"] == pytest.approx(_planted_k(m_val), rel=1e-6) and cell["n_seeds"] == 3
                assert cell["interval95"][0] < _planted_k(m_val) < cell["interval95"][1]
                assert block["K_hat_bits_per_coded_residue"]["by_m"][str(m_val)]["mean"] == pytest.approx(
                    _planted_k(m_val) / (SYNTHETIC_STEPS * SYNTHETIC_CODED_PER_STEP), rel=1e-6
                )
                assert block["K_hat_half_pass_over_full_pass"]["by_m"][str(m_val)]["mean"] == pytest.approx(1.0, abs=1e-4)
            assert block["plateau"]["plateaued"] and block["m_dependence_over_calibration_tiers"]["resolved"]

            # The exactly determined law returns what was planted and predicts the check tiers; the two
            # one-degree-of-freedom laws, which the planted curve does not follow, miss them
            exact = block["fits"]["three_parameter"]
            assert {key: exact[key] for key in PLANTED} == pytest.approx(PLANTED, rel=1e-4)
            assert exact["identified"] and exact["law_consistent"] and exact["fit_residual_rms_bits"] == pytest.approx(0.0, abs=1e-6)
            assert exact["interval95"]["alpha"][0] < PLANTED["alpha"] < exact["interval95"]["alpha"][1]
            assert exact["interval95"]["alpha"][1] - exact["interval95"]["alpha"][0] > 0.05  # seed noise reaches the exponent
            for m_val in (4096, 8192):
                row = exact["check"][str(m_val)]
                assert row["predicted_bits"] == pytest.approx(_planted_k(m_val), rel=1e-4) and row["difference_covers_zero"]
                assert row["predicted_interval95"][1] - row["predicted_interval95"][0] > row["measured_interval95"][1] - row["measured_interval95"][0]
            assert block["fits"]["published_alpha"]["alpha"] == pytest.approx(doc["published_alpha"]) and doc["published_alpha"] == pytest.approx(0.7754, abs=1e-4)
            assert block["fits"]["published_alpha"]["fit_residual_rms_bits"] > 50.0
            assert 0.25 < block["fits"]["pure_power_law"]["alpha"] < 0.35 and block["fits"]["pure_power_law"]["K_shared_bits"] == 0.0
            for law in ("published_alpha", "pure_power_law"):
                assert block["fits"][law]["check"]["8192"]["difference_covers_zero"] is False

            # Extrapolation: the law's value at M_full, by the public function and in the receipt
            at_full = exact["at_m_full"]["57285"]
            assert at_full["predicted_bits"] == extrapolate_prequential_demand(exact, 57_285) == pytest.approx(_planted_k(57_285), rel=1e-3)
            assert at_full["interval95"][0] < _planted_k(57_285) < at_full["interval95"][1]
    assert doc["extrapolation_assumes"]["training_tokens_d"] == SYNTHETIC_STEPS * 6_600 and doc["extrapolation_assumes"]["passes"] == 1
    agreement = doc["size_agreement"][0]
    assert (agreement["smaller"], agreement["larger"]) == ("50m", "125m")
    assert all(abs(row["relative_difference"]) < 1e-9 and row["covers_zero"] for row in agreement["by_m"].values())
    assert any("plateaued" in line and "not plateaued" not in line for line in doc["reading"])

    # A loss still falling like -b ln t, the same for every M: K_hat doubles with the data and no law is identified
    falling = tmp_path / "falling"
    for m_val in m_tiers:
        for seed, b in ((20261209, 0.0495), (20261219, 0.05), (20261229, 0.0505)):
            _write_synthetic_run(falling, m_val, "50m", seed, 50_000_000, lambda s, b=b: 4.2 - b * math.log(s))
    res = analyze_prequential_demand_probe(falling, tmp_path / "falling.json")
    block = res["by_scale"]["50m"]["levels"]["L_H"]
    assert not block["plateau"]["plateaued"]
    assert all(0.9 < g < 1.1 for g in block["plateau"]["growth_over_last_doubling_by_m"].values())
    assert all(cell["mean"] == pytest.approx(0.05, rel=0.02) for cell in block["end_slope_bits_per_coded_residue"]["by_m"].values())
    primary = res["by_scale"]["50m"]["levels"]["online_window"]
    assert not primary["plateau"]["plateaued"] and primary["m_dependence_over_calibration_tiers"]["resolved"] is False
    exact = primary["fits"]["three_parameter"]
    assert exact["alpha"] is None and not exact["identified"] and exact["interval95"]["alpha"] is None
    assert exact["check"]["8192"]["predicted_bits"] is None and extrapolate_prequential_demand(exact, 57_285) is None
    assert any("not plateaued" in line for line in res["reading"]) and any("no dependence on M is resolved" in line for line in res["reading"])
    assert any("not identified" in line for line in res["reading"])

    # Refusals: a step log that is not the one the receipt records, and a reference window longer than half a pass
    with pytest.raises(RuntimeError, match="no reading at the middle"):
        analyze_prequential_demand_probe(falling, tmp_path / "wide.json", level_window_steps=(64, 192), reference_window_steps=192)
    log_path = probe_step_log_path(falling, probe_run_id(512, "50m", 20261209))
    log_path.write_text(log_path.read_text(encoding="utf-8").replace('"lr_multiplier": 1.0', '"lr_multiplier": 0.5', 1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not the one its receipt records"):
        analyze_prequential_demand_probe(falling, tmp_path / "tampered.json")
    assert not (tmp_path / "wide.json").exists() and not (tmp_path / "tampered.json").exists()


def test_the_family_count_slope_and_the_per_family_slope_are_one_measurement() -> None:
    """Two readings that were offered as separate refutations are the same number. With a fixed total corpus the
    sequences per family go as D / M, so the per-family function's slope in log depth is exactly 1 minus the
    reusable part's slope in log M: the identity residual is zero to machine precision, and whoever accepts the
    retraction of one reading has retracted the other. The note that says so travels inside the result, and the
    residual is what detects a corpus that is not in fact fixed across the tiers."""
    level, m_tiers, total = PROBE_PRIMARY_LEVEL, [512, 1024, 2048, 4096, 8192], 64_000_000.0

    def reading(m_val: int, seed: int, k_hat: float, residues: float = total) -> dict[str, Any]:
        return {
            "seed": seed,
            "m_superfamilies": m_val,
            "training_tokens": residues,
            "K_hat_bits": {level: k_hat},
            "K_hat_bits_at_half_pass": {level: 0.5 * k_hat},
            "coded_tokens": 1.0e7,
            "coded_tokens_at_half_pass": 5.0e6,
        }

    for truth, p_expected in ((-0.0385, 0.0), (0.0, 1.0), (0.25, 0.0)):
        cells = [[reading(m_val, seed, 3.0e5 * (m_val / 512.0) ** truth) for seed in (1, 2, 3)] for m_val in m_tiers]
        out = _one_measurement_two_readings(m_tiers, cells, level, rng=np.random.default_rng(7), n_draws=400)
        assert out["slope_in_m"]["mean"] == pytest.approx(truth, abs=1e-12)
        assert out["per_family_slope_in_log_depth"]["mean"] == pytest.approx(1.0 - truth, abs=1e-12)
        assert out["identity_residual"] == pytest.approx(0.0, abs=1e-12)
        assert out["note"] == ONE_MEASUREMENT_TWO_READINGS_NOTE
        assert (out["n_seeds"], out["m_tiers"]) == (3, m_tiers)
        # A reusable part that does not move with M is exchangeable across the tiers, so every permutation
        # reproduces its slope; a part that does move is not reproduced by any of them
        assert out["permutation_null_within_seed"]["p_two_sided"] == pytest.approx(p_expected)

    # Tiers that do not share one total corpus are not one measurement, and the residual is what says so: with
    # D going as sqrt(M) the depth falls only as M^-0.5, so the per-family slope doubles to 2 (1 - s)
    uneven = [[reading(m_val, 1, 3.0e5, residues=total * (m_val / 512.0) ** 0.5)] for m_val in m_tiers]
    out = _one_measurement_two_readings(m_tiers, uneven, level, rng=np.random.default_rng(7), n_draws=64)
    assert out["slope_in_m"]["mean"] == pytest.approx(0.0, abs=1e-12)
    assert out["per_family_slope_in_log_depth"]["mean"] == pytest.approx(2.0, abs=1e-12)
    assert out["identity_residual"] == pytest.approx(1.0, abs=1e-12)

    # One tier is not a slope
    assert _one_measurement_two_readings(
        [512], [[reading(512, 1, 1.0)]], level, rng=np.random.default_rng(1), n_draws=4
    ) is None


def test_probe_analysis_reads_the_total_code_length_against_the_published_demand(tmp_path: Path) -> None:
    """The total single-pass code length is read over M as a lower bound on the family term, beside the noise it
    has to clear, and the published K_reuse is set against the corpus's raw size rather than against that total."""
    m_tiers = (512, 1024, 2048, 4096, 8192)
    rise_per_doubling = 0.01  # bits per coded residue added by each doubling of M, planted in the stream
    planted_rise = SYNTHETIC_CODED_PER_STEP * SYNTHETIC_STEPS * rise_per_doubling * math.log2(m_tiers[-1] / m_tiers[0])
    residues, raw_bits = SYNTHETIC_STEPS * 6_600, SYNTHETIC_STEPS * 6_600 * math.log2(20.0)

    probe = tmp_path / "probe"
    for scale, p_total in (("50m", 50_000_000), ("125m", 125_000_000)):
        for m_val in m_tiers:
            offset = rise_per_doubling * math.log2(m_val / m_tiers[0])
            for seed, b in ((20261209, 0.0495), (20261219, 0.05), (20261229, 0.0505)):
                _write_synthetic_run(
                    probe, m_val, scale, seed, p_total, lambda s, b=b, o=offset: 4.2 + o - b * math.log(s)
                )
    doc = analyze_prequential_demand_probe(probe, tmp_path / "analysis.json")

    published = json.loads((CODE_ROOT / FROZEN_DEMAND_REL_PATH).read_text(encoding="utf-8"))["published_prior"]
    published_rise = published["K_reuse_by_m_bits"]["8192"] - published["K_reuse_by_m_bits"]["512"]
    for scale in ("50m", "125m"):
        total = doc["by_scale"][scale]["total_code"]
        curve = [total["code_bits"]["by_m"][str(m)] for m in m_tiers]
        assert [cell["n_seeds"] for cell in curve] == [3] * len(m_tiers)
        assert total["code_bits_per_coded_residue"]["by_m"]["512"]["mean"] == pytest.approx(
            curve[0]["mean"] / (SYNTHETIC_CODED_PER_STEP * SYNTHETIC_STEPS)
        )
        effect = total["family_count_effect"]
        assert (effect["tiers"], effect["bound"], effect["monotonic_in_m"]) == ([512, 8192], "lower", True)
        assert effect["difference_bits"] == pytest.approx(planted_rise, rel=1.0e-6)
        assert effect["interval95"][0] > 0.0 and effect["resolved"] is True
        # The planted rise clears both scales of noise reported beside it
        assert effect["seed_spread_bits_at_smallest_tier"] < 0.5 * effect["difference_bits"]
        assert effect["published_difference_bits"] == pytest.approx(published_rise)
        assert effect["published_over_measured"] == pytest.approx(published_rise / effect["difference_bits"])
        comparison = total["published_comparison"]["8192"]
        assert comparison["single_pass_code_bits"] == pytest.approx(curve[-1]["mean"])
        assert comparison["published_K_reuse_over_single_pass_code"] == pytest.approx(
            published["K_reuse_by_m_bits"]["8192"] / curve[-1]["mean"]
        )
    # Both sizes code the same stream, so the capacity difference is nil and the rise stands above it
    difference = doc["total_code"]["probe_capacity_difference_bits"]["125m_minus_50m"]
    assert set(difference) == {str(m) for m in m_tiers} and all(v == pytest.approx(0.0, abs=1.0e-6) for v in difference.values())

    # The bound a description length cannot cross, which the published demand does cross on a corpus this small
    raw = doc["total_code"]["corpus_raw_size"]
    assert (raw["symbols"], raw["bits_per_residue_raw"]) == (20, pytest.approx(math.log2(20.0)))
    for m_val in m_tiers:
        row = raw["by_m"][str(m_val)]
        assert (row["residues"], row["coded_residues"]) == (residues, SYNTHETIC_CODED_PER_STEP * SYNTHETIC_STEPS)
        assert row["coded_fraction"] == pytest.approx(row["coded_residues"] / residues)
        assert row["raw_size_bits"] == pytest.approx(raw_bits)
        assert row["published_K_reuse_exceeds_raw_size"] is True
        assert row["published_K_reuse_over_raw_size"] == pytest.approx(published["K_reuse_by_m_bits"][str(m_val)] / raw_bits)
    assert doc["total_code"]["published_K_reuse_by_m_bits"]["512"] == pytest.approx(published["K_reuse_by_m_bits"]["512"])
    assert PROBE_FAMILY_COUNT_NOTE in doc["reading"] and PROBE_TOTAL_CODE_NOTE in doc["reading"]
    assert doc["reading"][-1] == PROBE_MEASUREMENT_NOTE
    assert any("crosses it at M = 512, 1024, 2048, 4096, 8192" in line for line in doc["reading"])
    assert any("not a bound on demand" in line for line in doc["reading"])

    # Refusals: one tier whose runs did not pass over one corpus, and runs coded over different alphabets
    mixed = tmp_path / "mixed"
    for m_val in m_tiers:
        for seed, tokens in ((20261209, 6_600), (20261219, 6_600), (20261229, 6_601 if m_val == 512 else 6_600)):
            _write_synthetic_run(mixed, m_val, "50m", seed, 50_000_000, lambda s: 4.2 - 0.05 * math.log(s), step_tokens=tokens)
    with pytest.raises(RuntimeError, match="not one corpus"):
        analyze_prequential_demand_probe(mixed, tmp_path / "mixed.json")
    receipt_path = probe_receipt_path(probe, probe_run_id(512, "50m", 20261209))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["architecture_meta"]["output_vocab_size"] = 21
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(RuntimeError, match="share no raw-size bound"):
        analyze_prequential_demand_probe(probe, tmp_path / "alphabets.json")
    assert not (tmp_path / "mixed.json").exists() and not (tmp_path / "alphabets.json").exists()


def test_probe_analysis_reads_the_trained_runs_through_the_flagship_estimator(tmp_path: Path) -> None:
    """The worker's step logs go through the flagship's reader and estimator unchanged, and the analysis reports
    that estimator's K_hat."""
    bundle_dir = _micro_bundle(tmp_path)
    specs = [_micro_spec(CORE_M), _micro_spec(10)]
    out = tmp_path / "probe"
    run_probe_worker_queue(_write_queue(tmp_path / "queue.json", specs), out, bundle_dir=bundle_dir, device="cpu")
    res = analyze_prequential_demand_probe(out, tmp_path / "analysis.json", level_window_steps=(2, 4, 8), reference_window_steps=4)
    assert res["n_runs"] == 2 and res["by_scale"]["27k"]["m_tiers"] == [CORE_M, 10]
    for sp in specs:
        receipt = json.loads(probe_receipt_path(out, sp.run_id).read_text(encoding="utf-8"))
        n_steps = receipt["single_pass"]["n_steps"]
        estimate = prequential_demand.estimate_prequential_demand(
            prequential_demand.read_step_log(out / "step_logs", sp.run_id), receipt["evaluations"],
            first_pass_steps=n_steps, window_steps=(2, 4, 8), reference_window_steps=4, grid_every_steps=1,
        )
        end = estimate["curve"][-1]
        assert estimate["first_pass_complete"] and end["global_step"] == n_steps
        assert end["seq_doc_coded_tokens_cum"] == receipt["single_pass"]["coded_tokens"]
        assert estimate["parameter_counts"]["P_total"] == receipt["parameter_counts"]["n_params_total"]
        levels = res["by_scale"]["27k"]["levels"]
        cell = {level: levels[level]["K_hat_bits"]["by_m"][str(sp.m_superfamilies)] for level in levels}
        assert cell["online_window"]["values"] == [end["K_hat_bits"]["4"]] and cell["L_H"]["values"] == [end["K_hat_bits_at_level_L_H"]]
        # One seed per tier: a point estimate without an interval
        assert cell["online_window"]["interval95"] is None and cell["online_window"]["n_seeds"] == 1
    # The micro tiers are not the design's calibration tiers: nothing is fitted
    assert all(block["fits"] is None for block in res["by_scale"]["27k"]["levels"].values())


# --------------------------------------------------------------------------- #
# Block prequential estimator
# --------------------------------------------------------------------------- #


def test_block_prequential_estimate_is_the_area_above_the_final_level_and_ignores_a_constant_offset() -> None:
    """On a level falling like `-b ln n` the left sum is the decodable code and tends to `2 ln 2 b n` on a ladder of
    ratio 2, the log-interpolated figure is `b n` exactly past the first rung; a level that stops falling gives an
    estimate that stops growing, a flat level gives zero, and a learner worse by a constant gives the same bits."""
    b, n_top = 0.05, 64_000_000.0
    rungs = [n_top / 2.0**j for j in range(12, -1, -1)]
    falling = [4.0 - b * math.log(n) for n in rungs]
    reference = falling[0]  # no charge for the first block, so the closed forms below are exact
    est = prequential_demand.estimate_block_prequential_demand(rungs, falling, reference_level=reference)
    assert est["schema"] == prequential_demand.BLOCK_PREQUENTIAL_DEMAND_SCHEMA and len(est["curve"]) == 13
    for j, point in enumerate(est["curve"]):
        n_j = rungs[j]
        left = sum((rungs[k + 1] - rungs[k]) * (falling[k] - falling[j]) for k in range(j)) + rungs[0] * (reference - falling[j])
        continuous = b * ((n_j - rungs[0]) - rungs[0] * math.log(n_j / rungs[0])) + rungs[0] * (reference - falling[j])
        assert point["K_hat_bits"] == pytest.approx(left, rel=1e-9, abs=1e-6)
        assert point["K_hat_bits_log_interpolated"] == pytest.approx(continuous, rel=1e-9, abs=1e-6)
        assert point["code_length_bits"] - n_j * point["level_bits_per_token"] == pytest.approx(point["K_hat_bits"], rel=1e-9, abs=1e-3)
    top = est["curve"][-1]
    assert top["K_hat_bits_log_interpolated"] == pytest.approx(b * n_top, rel=0.01)
    assert top["K_hat_bits"] / top["K_hat_bits_log_interpolated"] == pytest.approx(2.0 * math.log(2.0), rel=0.01)
    # It doubles with the data while the level keeps falling
    assert top["K_hat_bits"] / est["curve"][-2]["K_hat_bits"] == pytest.approx(2.0, rel=0.01)

    # A level that reaches its floor at 4M tokens: nothing is added by the data past it
    floor = [max(level, 4.0 - b * math.log(4_000_000.0)) for level in falling]
    saturated = prequential_demand.estimate_block_prequential_demand(rungs, floor, reference_level=reference)["curve"]
    at_floor = [p for p in saturated if p["tokens"] >= 4_000_000.0]
    assert len(at_floor) == 5 and all(p["K_hat_bits"] == pytest.approx(at_floor[0]["K_hat_bits"], rel=1e-12) for p in at_floor)
    assert all(p["K_hat_bits_log_interpolated"] == pytest.approx(at_floor[0]["K_hat_bits_log_interpolated"], rel=1e-12) for p in at_floor)

    # No learning, no bits; a constant offset of every level and the reference changes nothing
    flat = prequential_demand.estimate_block_prequential_demand(rungs, [4.19] * 13, reference_level=4.19)["curve"]
    assert all(abs(p["K_hat_bits"]) < 1e-6 and abs(p["K_hat_bits_log_interpolated"]) < 1e-6 for p in flat)
    shifted = prequential_demand.estimate_block_prequential_demand(rungs, [v + 0.3 for v in falling], reference_level=reference + 0.3)["curve"]
    assert [p["K_hat_bits"] for p in shifted] == pytest.approx([p["K_hat_bits"] for p in est["curve"]], rel=1e-9, abs=1e-4)
    # The reference enters through the first block only
    uniform = prequential_demand.estimate_block_prequential_demand(rungs, falling, reference_level=reference + 0.13)["curve"]
    assert all(u["K_hat_bits"] - p["K_hat_bits"] == pytest.approx(0.13 * rungs[0], rel=1e-9) for u, p in zip(uniform, est["curve"]))

    for bad_tokens, bad_levels in (([2.0, 1.0], [4.0, 3.9]), ([1.0, 2.0], [4.0]), ([0.0, 2.0], [4.0, 3.9]), ([1.0, 2.0], [4.0, float("nan")])):
        with pytest.raises(ValueError):
            prequential_demand.estimate_block_prequential_demand(bad_tokens, bad_levels, reference_level=4.2)


def test_probe_analysis_reads_the_published_demand_against_the_corpora_it_was_calibrated_on(tmp_path: Path) -> None:
    """The refutation that needs no estimator: the demand reported for each calibration corpus against that
    corpus's raw size, with the law at the same family count beside it. The reported values are the basis; the law
    is the slope through the outer arms, so it reproduces those and owes the middle one nothing."""
    m_tiers = (512, 1024, 2048, 4096, 8192)
    probe = tmp_path / "probe"
    for m_val in m_tiers:
        for seed, b in ((20261209, 0.0495), (20261219, 0.05), (20261229, 0.0505)):
            _write_synthetic_run(probe, m_val, "50m", seed, 50_000_000, lambda s, b=b: 4.2 - b * math.log(s))

    # A source receipt in the shape of the flagship's: a shared term, a family term per arm, and the full corpus
    shared, full_reported = 4.0e6, 2.868e8
    arms = {500: (2.0e6, 800_000), 2_000: (2.0e7, 5_000_000)}
    corpus_json = tmp_path / "calibration_corpus.json"
    corpus_json.write_text(
        json.dumps(
            {
                "superfamily_demand_extrapolation": {"K_univ_bits": shared, "K_useful_full_bits": full_reported},
                "stage1c_expanded_zero_leakage_corpus": {
                    "m_full_effective_families": 40_000,
                    "full_total_tokens": 400_000_000,
                    "family_breakdown": {
                        "cath_h_superfamilies": 2_000,
                        "pfam_interpro_substantive_families": 30_000,
                        "novel_omg_substantive_groups": 8_000,
                        "stratified_dark_clusters": 3_000_000,
                    },
                },
                "eq4b_optimal_sizing": {
                    "c_eff_at_E_star_bpp": 0.8,
                    "B_ext_bits": 0.0,
                    "P_core_star_realized": 50_000_000,
                    "P_core_star_analytical": 50_400_000.0,
                },
                "stage2_subset_saturation_rows": [
                    {"m_superfamilies": m, "k_spec_subset_bits": spec, "subset_tokens": tokens}
                    for m, (spec, tokens) in arms.items()
                ],
            }
        ),
        encoding="utf-8",
    )
    k_shared, a_bits, alpha = 4.0e6, 1.0e5, 0.75
    frozen = json.loads((CODE_ROOT / FROZEN_DEMAND_REL_PATH).read_text(encoding="utf-8"))
    frozen["published_prior"] = {
        **frozen["published_prior"],
        "K_shared_bits": k_shared,
        "A_bits": a_bits,
        "alpha": alpha,
        "source_sha256": sha256_file(corpus_json),
    }
    frozen_json = tmp_path / "frozen.json"
    frozen_json.write_text(json.dumps(frozen), encoding="utf-8")

    doc = analyze_prequential_demand_probe(
        probe, tmp_path / "analysis.json", frozen_demand_json=frozen_json, published_corpus_json=corpus_json
    )
    own = doc["total_code"]["published_demand_against_its_own_corpora"]
    assert own["source_sha256"] == sha256_file(corpus_json) and own["note"] == PUBLISHED_CORPUS_CROSSING_NOTE
    assert (own["basis"], own["shared_term_bits"]) == ("reported", shared)
    assert set(own["by_corpus"]) == {"500", "2000", "40000"}
    # The exponent is the slope through the outer arms, which is what `determined_by_arms` records
    assert own["law"]["determined_by_arms"] == [500, 2_000]

    expected = {m: shared + spec for m, (spec, _) in arms.items()} | {40_000: full_reported}
    for m_val, residues in ((500, 800_000), (2_000, 5_000_000), (40_000, 400_000_000)):
        row = own["by_corpus"][str(m_val)]
        raw = residues * math.log2(20.0)
        # Reported is the basis; the law at the same family count sits beside it and may disagree
        assert row["K_reuse_reported_bits"] == pytest.approx(expected[m_val])
        assert row["K_reuse_law_bits"] == pytest.approx(k_shared + a_bits * m_val**alpha)
        assert (row["residues"], row["raw_size_bits"]) == (residues, pytest.approx(raw))
        assert row["K_reuse_reported_over_raw_size"] == pytest.approx(expected[m_val] / raw)
        assert row["K_reuse_law_over_raw_size"] == pytest.approx(row["K_reuse_law_bits"] / raw)
        assert row["shared_term_over_raw_size"] == pytest.approx(shared / raw)
        assert row["exceeds_raw_size"] is (expected[m_val] > raw)
    for m_val in arms:
        residual = own["law"]["law_residual_at_arms"][str(m_val)]
        assert residual == pytest.approx(own["by_corpus"][str(m_val)]["K_reuse_law_bits"] / expected[m_val] - 1.0)
    # Both arms are crossed, the smaller by the shared term on its own; the full corpus is not crossed
    assert own["by_corpus"]["500"]["exceeds_raw_size"] and own["by_corpus"]["2000"]["exceeds_raw_size"]
    assert own["by_corpus"]["500"]["shared_term_over_raw_size"] > 1.0
    assert own["by_corpus"]["2000"]["shared_term_over_raw_size"] < 1.0
    assert not own["by_corpus"]["40000"]["exceeds_raw_size"]
    assert any("exceeds the raw size of the corpora it was calibrated on" in line for line in doc["reading"])
    assert any("shared term alone" in line for line in doc["reading"])

    # Sizing: a numerator bounded above by the corpus and not bounded below by anything measured, so no span
    sizing = own["sizing_numerator"]
    assert (sizing["m_superfamilies"], sizing["published_bits"]) == (40_000, pytest.approx(full_reported))
    assert sizing["raw_size_ceiling_bits"] == pytest.approx(400_000_000 * math.log2(20.0))
    assert sizing["ceiling_over_published"] == pytest.approx(sizing["raw_size_ceiling_bits"] / full_reported)
    assert sizing["measured_lower_bound_bits"] is None and not sizing["published_is_a_code_length"]
    assert "does not carry to a corpus of a different size" in sizing["lower_bound_unavailable_because"]

    # The family count is the law's independent variable, so the output says what it is a count of: a fifth of
    # this one is metagenomic groups, which are assemblies rather than families, and the law read on the
    # remaining curated families is smaller. Dark clusters are not in the count and are reported apart.
    prov = own["family_count_provenance"]
    assert (prov["m_superfamilies"], prov["m_curated_families_only"]) == (40_000, 32_000)
    assert prov["assembly_group_share_of_m"] == pytest.approx(0.2)
    assert prov["components_not_counted"] == {"stratified_dark_clusters": 3_000_000}
    assert prov["K_reuse_law_bits"] == pytest.approx(k_shared + a_bits * 40_000**alpha)
    assert prov["K_reuse_law_at_curated_families_only_bits"] == pytest.approx(k_shared + a_bits * 32_000**alpha)
    assert prov["K_reuse_law_at_curated_families_only_bits"] < prov["K_reuse_law_bits"]
    # Whether the calibration arms carry the same groups is not in this receipt, and is not guessed at
    assert prov["arms_contain_assembly_groups"] is None
    # The argument that forecloses the cheap fix: the gain was measured over the mixed corpus, so relabelling
    # the arms at their curated counts would correct one coordinate and leave the other wrong
    assert "both coordinates" in prov["relabelling_is_invalid_because"]
    assert prov["relabelling_is_invalid_because"] == RELABELLING_IS_INVALID_NOTE
    # What the published model size becomes under the corrected count, flagged as no prediction
    sizing = prov["published_sizing_read_at_each_count"]
    assert (sizing["P_core_as_published_realized"], sizing["is_a_prediction"]) == (50_000_000, False)
    assert sizing["P_core_as_published_analytical"] == 50_400_000.0
    # The two bases are reported apart, so neither is quoted against the other by mistake
    assert sizing["P_core_at_curated_families_only_realized_basis"] == round(
        50_000_000 * sizing["ratio_curated_to_published"]
    )
    assert sizing["P_core_at_curated_families_only"] == round(
        prov["K_reuse_law_at_curated_families_only_bits"] / 0.8
    )
    assert sizing["ratio_curated_to_published"] == pytest.approx(
        prov["K_reuse_law_at_curated_families_only_bits"] / prov["K_reuse_law_bits"]
    )
    # The conclusion travels with the data, and its two halves are kept apart: family count is refuted here,
    # data volume is a conjecture measured at one volume only, so it stays null rather than being asserted
    axis = own["demand_axis"]
    assert axis["family_count_carries_content"] is False
    assert axis["data_volume_carries_content"] is None and axis["data_volumes_measured_here"] == 1
    assert "three data volumes" in axis["data_volume_decided_by"]
    # A reader who reaches a flat slope is given somewhere to go, and told that a flat slope leaves a measured
    # decomposition rather than nothing. Both clauses state limits on what this receipt concludes, not findings
    onward = axis["if_data_volume_is_flat"]
    assert "distinct clusters" in onward["next_axis"] and "effective entropy" in onward["next_axis"]
    assert onward["note"] == FLAT_DATA_VOLUME_SLOPE_NOTE
    assert "without a predictive scaling law" in FLAT_DATA_VOLUME_SLOPE_NOTE
    assert "measured elsewhere in this project and not here" in FLAT_DATA_VOLUME_SLOPE_NOTE
    # The ordering is the argument: what needs no family semantics is stated first and separately from what
    # counts families, so the refutation visibly does not rest on how families were counted
    clean = axis["refutations_without_family_semantics"]
    assert set(clean) == {
        "exceeds_the_raw_size_of_its_own_corpora",
        "shared_term_alone_exceeds_two_of_them",
        "exponent_is_a_two_point_slope_missing_its_third_point",
    }
    assert all("by_corpus" in v or "law." in v for v in clean.values())
    dirty = axis["results_in_units_the_law_was_not_fitted_on"]
    assert dirty["family_count_effect"] == "by_scale.<size>.total_code.family_count_effect"
    assert dirty["why"] == PROBE_TIER_UNITS_NOTE
    # The probe tiers are almost purely assembly groups while the law was fitted on half-curated arms, so
    # the ratio between them is not a test of the law, and the output has to say so rather than imply it
    assert dirty["is_a_test_of_the_published_law"] is False
    assert "not a test of the law on its own" in PROBE_TIER_UNITS_NOTE
    assert "must not be quoted as a refutation" in PROBE_TIER_UNITS_NOTE
    # And the clause refuting the rescue someone will attempt from the exponent barely moving
    assert "is a two-point slope being scale-free" in DEMAND_AXIS_NOTE
    assert axis["family_axis_retired_for_this_corpus"] is True and axis["note"] == DEMAND_AXIS_NOTE
    # The clause that stops the positive half being strengthened ahead of the measurement
    assert "is a conjecture and not a result" in DEMAND_AXIS_NOTE

    # A breakdown whose known components do not account for the count is an error, not a partial reading
    short = tmp_path / "short.json"
    doc_json = json.loads(corpus_json.read_text(encoding="utf-8"))
    doc_json["stage1c_expanded_zero_leakage_corpus"]["family_breakdown"]["novel_omg_substantive_groups"] = 7_999
    short.write_text(json.dumps(doc_json), encoding="utf-8")
    frozen["published_prior"]["source_sha256"] = sha256_file(short)
    short_frozen = tmp_path / "short_frozen.json"
    short_frozen.write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not the corpus's own family count"):
        analyze_prequential_demand_probe(
            probe, tmp_path / "short_out.json", frozen_demand_json=short_frozen, published_corpus_json=short
        )

    # Without the receipt the crossing is not reported at all, rather than guessed at
    plain = analyze_prequential_demand_probe(probe, tmp_path / "plain.json", frozen_demand_json=frozen_json)
    assert plain["total_code"]["published_demand_against_its_own_corpora"] is None
    assert not any("calibrated on" in line for line in plain["reading"])

    # A receipt that is not the one the frozen prediction cites is refused, not read
    other = tmp_path / "other.json"
    other.write_text(corpus_json.read_text(encoding="utf-8").replace("800000", "800001"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not the receipt the published prior cites"):
        analyze_prequential_demand_probe(
            probe, tmp_path / "wrong.json", frozen_demand_json=frozen_json, published_corpus_json=other
        )
    assert not (tmp_path / "wrong.json").exists()
