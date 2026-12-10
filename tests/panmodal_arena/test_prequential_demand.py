"""Prequential demand estimate from flagship step logs: closed form, segment joining and refused inputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.infosd.panmodal_arena.prequential_demand import (  # noqa: E402
    estimate_prequential_demand,
    read_step_log,
    step_log_segment_path,
)

RUN_ID = "toy_run"
STEP_TOKENS = 1000
PARAMS = {"P_total": 4000, "P_trunk": 1000, "P_active": 2000}


def _level(step: int) -> float:
    return 2.0 + 1.5 * float(np.exp(-step / 40.0))


def _record(step: int, *, coded: int = 150, level: float | None = None, phase: str = "mlm_15") -> dict:
    return {
        "global_step": step, "realized_tokens_seen": step * STEP_TOKENS, "step_tokens": STEP_TOKENS,
        "sampler_epoch": 0, "phase": phase, "lr_multiplier": 1.0, "loss_total": 1.0,
        "seq_doc_coded_tokens": coded, "seq_doc_code_bits": coded * (_level(step) if level is None else level),
        "struct_doc_coded_tokens": 3, "struct_doc_code_bits": 9.0, "step_wall_sec": 0.5, "unix_time": 100.0 + step,
    }


def _write_segment(log_dir: Path, start: int, records: list[dict], *, world_size: int = 8, tail: str = "", **header) -> None:
    head = {
        "record": "segment_header", "run_id": RUN_ID, "arch_family": "toy", "scale_tier": "toy", "git_commit": "c" * 40,
        "config_sha256": "a" * 64, "index_sha256": "b" * 64, "parameter_counts": PARAMS, "sampler_seed": 7,
        "global_batch_items": 16, "n_seq_per_global_batch": 14, "n_3d_per_global_batch": 2,
        "steps_per_sampler_epoch": 1000, "start_global_step": start, "start_realized_tokens": start * STEP_TOKENS,
        "world_size": world_size, **header,
    }
    log_dir.mkdir(parents=True, exist_ok=True)
    step_log_segment_path(log_dir, RUN_ID, start).write_text(
        "".join(json.dumps(r) + "\n" for r in [head, *records]) + tail, encoding="utf-8"
    )


def test_absorbed_bits_follow_the_definition_inside_the_first_pass_only(tmp_path: Path) -> None:
    _write_segment(tmp_path, 0, [_record(s) for s in range(1, 301)])
    milestones = [{"global_step": 100, "L_T": 1.9, "L_H": 2.2, "L_F": 2.6}]
    doc = estimate_prequential_demand(
        read_step_log(tmp_path, RUN_ID), milestones, first_pass_steps=220, window_steps=(20, 50),
        reference_window_steps=20, grid_every_steps=100,
    )
    assert [p["global_step"] for p in doc["curve"]] == [100, 200, 220]
    assert doc["first_pass_complete"] and doc["repeated_exposure_from_step"] == 221

    levels = np.asarray([_level(s) for s in range(1, 301)])
    for point in doc["curve"]:
        g = point["global_step"]
        for w in (20, 50):
            current = levels[g - w : g].mean()
            assert point["online_level_bits_per_coded_token"][str(w)] == pytest.approx(current, rel=1e-12)
            assert point["K_hat_bits"][str(w)] == pytest.approx(150 * (levels[:g] - current).sum(), rel=1e-9)
        assert point["K_hat_over_P_tot_bits_per_param"] == pytest.approx(point["K_hat_bits"]["20"] / 4000)
        assert point["K_hat_over_P_core_bits_per_param"] == pytest.approx(point["K_hat_bits"]["20"] / 1000)
        assert point["K_hat_over_P_active_bits_per_param"] == pytest.approx(point["K_hat_bits"]["20"] / 2000)
    at_eval, later = doc["curve"][0], doc["curve"][1]
    assert at_eval["K_hat_bits_at_level_L_H"] == pytest.approx(150 * (levels[:100] - 2.2).sum(), rel=1e-9)
    assert at_eval["K_hat_bits_at_level_L_F"] == pytest.approx(150 * (levels[:100] - 2.6).sum(), rel=1e-9)
    assert "L_H" not in later and "K_hat_bits_at_level_L_H" not in later
    # A longer window lags a falling curve, so it reads a higher current level and fewer absorbed bits
    assert later["K_hat_bits"]["50"] < later["K_hat_bits"]["20"]


def test_segments_join_with_lost_work_superseded_and_a_cut_last_record_dropped(tmp_path: Path) -> None:
    # The first process logged steps 1..10 and died with its last checkpoint at step 6; the relaunch on twice the
    # GPUs redid 7..12 and was killed while writing step 12
    _write_segment(tmp_path, 0, [_record(s, level=5.0) for s in range(1, 11)])
    _write_segment(
        tmp_path, 6, [_record(s, level=3.0) for s in range(7, 12)], world_size=16,
        tail=json.dumps(_record(12))[:40],
    )
    log = read_step_log(tmp_path, RUN_ID)
    assert log.steps["global_step"].tolist() == list(range(1, 12))
    assert log.steps["world_size"].tolist() == [8] * 6 + [16] * 5
    assert (log.steps["seq_doc_code_bits"] / log.steps["seq_doc_coded_tokens"]).tolist() == [5.0] * 6 + [3.0] * 5


def test_broken_or_unusable_logs_are_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_step_log(tmp_path / "absent", RUN_ID)

    gap = tmp_path / "gap"
    _write_segment(gap, 0, [_record(s) for s in (1, 2, 4)])
    with pytest.raises(ValueError, match="not contiguous"):
        read_step_log(gap, RUN_ID)

    missing_segment = tmp_path / "missing_segment"
    _write_segment(missing_segment, 0, [_record(s) for s in range(1, 4)])
    _write_segment(missing_segment, 6, [_record(s) for s in range(7, 9)])
    with pytest.raises(ValueError, match="not contiguous"):
        read_step_log(missing_segment, RUN_ID)

    tokens = tmp_path / "tokens"
    _write_segment(tokens, 0, [_record(1), {**_record(2), "realized_tokens_seen": 2 * STEP_TOKENS + 1}])
    with pytest.raises(ValueError, match="token accounting"):
        read_step_log(tokens, RUN_ID)

    reseeded = tmp_path / "reseeded"
    _write_segment(reseeded, 0, [_record(s) for s in range(1, 4)])
    _write_segment(reseeded, 3, [_record(4)], sampler_seed=8)
    with pytest.raises(ValueError, match="disagree on sampler_seed"):
        read_step_log(reseeded, RUN_ID)

    resumed_only = tmp_path / "resumed_only"
    _write_segment(resumed_only, 3, [_record(s) for s in range(4, 9)])
    with pytest.raises(ValueError, match="from step 1"):
        estimate_prequential_demand(read_step_log(resumed_only, RUN_ID), [], first_pass_steps=8, window_steps=(2,),
                                    reference_window_steps=2, grid_every_steps=2)

    other_objective = tmp_path / "other_objective"
    _write_segment(other_objective, 0, [_record(1), _record(2, phase="hybrid_mdm"), _record(3)])
    with pytest.raises(ValueError, match="mlm_15"):
        estimate_prequential_demand(read_step_log(other_objective, RUN_ID), [], first_pass_steps=3, window_steps=(2,),
                                    reference_window_steps=2, grid_every_steps=1)
