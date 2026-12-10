"""CPU tests for the single-pass prequential demand probe."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from scripts.prospective_validation.run_prospective_demand_supply import main as cli_main
from src.infosd.architectures.spec import LN2, LOG2_20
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
    atomic_write_canonical_infosd_json,
    build_fixed_d_demand_bundles,
    build_prospective_config_model,
    enforce_prospective_phase_and_blind_gate,
)
from src.infosd.prospective_validation.prequential_demand_probe import (
    PROBE_INTERMEDIATE_EVAL_DRAWS,
    PROBE_LR_SCHEDULE,
    PROBE_QUEUE_SCHEMA,
    PROBE_RUN_RECEIPT_SCHEMA,
    execute_probe_run,
    probe_evaluation_steps,
    probe_receipt_path,
    probe_run_id,
    probe_step_log_path,
    run_probe_worker_queue,
)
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
    atomic_write_canonical_infosd_json(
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
