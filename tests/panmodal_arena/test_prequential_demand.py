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

from scripts.panmodal_arena.estimate_prequential_demand import main as estimate_cli  # noqa: E402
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


def _record(
    step: int, *, coded: int = 150, level: float | None = None, phase: str = "mlm_15", sec_per_step: float = 1.0
) -> dict:
    return {
        "global_step": step, "realized_tokens_seen": step * STEP_TOKENS, "step_tokens": STEP_TOKENS,
        "sampler_epoch": 0, "phase": phase, "lr_multiplier": 1.0, "loss_total": 1.0,
        "seq_doc_coded_tokens": coded, "seq_doc_code_bits": coded * (_level(step) if level is None else level),
        "struct_doc_coded_tokens": 3, "struct_doc_code_bits": 9.0,
        "step_wall_sec": 0.5 * sec_per_step, "unix_time": 100.0 + step * sec_per_step,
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


def _write_run(run_dir: Path, *, p_total: int, offset: float, sec_per_step: float, n_steps: int = 200, **header) -> None:
    counts = {"P_total": p_total, "P_trunk": p_total // 4, "P_active": p_total // 2}
    _write_segment(
        run_dir / "step_logs", 0,
        [_record(s, level=_level(s) + offset, sec_per_step=sec_per_step) for s in range(1, n_steps + 1)],
        parameter_counts=counts, peak_lr=1e-3, max_per_family_per_epoch=64, dark_keep_fraction=0.35, **header,
    )
    (run_dir / "milestones").mkdir()
    for step in range(50, n_steps + 1, 50):
        held_out = _level(step) + offset
        (run_dir / "milestones" / f"{RUN_ID}_step_{step:07d}.json").write_text(json.dumps({"milestone": {
            "global_step": step, "realized_tokens_seen": step * STEP_TOKENS, "eval_wall_sec": 2.0,
            "L_T": held_out, "L_H": held_out + 0.1, "L_F": held_out + 0.3, "Delta_cal": 0.01,
            "delta_h_global_cal": 4.3 - held_out + (0.002 if step % 100 else -0.002), "delta_h_cluster": 0.2,
        }}), encoding="utf-8")


def test_cli_compares_sizes_at_matched_steps_and_equal_compute(tmp_path: Path) -> None:
    # Each doubling of the parameter count lowers every level (by 0.20, then 0.15 bits) and doubles the step time
    for name, p_total, offset, sec in (("small", 1000, 0.40, 1.0), ("mid", 2000, 0.20, 2.0), ("big", 4000, 0.05, 4.0)):
        _write_run(tmp_path / name, p_total=p_total, offset=offset, sec_per_step=sec)
    out = tmp_path / "receipt.json"
    common = ["--first-pass-steps", "150", "--window-steps", "20", "--reference-window-steps", "20",
              "--grid-every-steps", "50", "--slope-windows", "3", "--equal-compute-marks", "4"]
    assert estimate_cli([*(f"--run={n}={tmp_path / n}" for n in ("small", "mid", "big")), "--output", str(out), *common]) == 0
    assert out.with_name("receipt.json.sha256").is_file()
    doc = json.loads(out.read_text(encoding="utf-8"))

    big = doc["runs"]["big"]
    assert [p["global_step"] for p in big["prequential_demand"]["curve"]] == [50, 100, 150]
    assert big["training"]["throughput"][0]["tokens_per_sec_per_gpu_in_steps"] == pytest.approx(STEP_TOKENS / 2.0 / 8)
    assert big["training"]["throughput"][0]["tokens_per_sec_per_gpu_wall"] == pytest.approx(
        200 * STEP_TOKENS / (2.0 + 199 * 4.0) / 8
    )
    noise = big["monitored_slope_noise"]["gains"]
    assert noise["delta_h_cluster"]["noise_sd_bits_per_res"] == pytest.approx(0.0, abs=1e-12)
    assert noise["delta_h_global_cal"]["noise_sd_bits_per_res"] > 0.0

    rows = doc["size_comparison"]["matched_steps"]
    assert [(r["global_step"], r["repeated_exposure"]) for r in rows] == [(50, False), (100, False), (150, False), (200, True)]
    assert "K_hat_bits" in rows[2]["runs"]["mid"] and "K_hat_bits" not in rows[3]["runs"]["mid"]
    assert rows[2]["runs"]["big"]["K_hat_bits"] == big["prequential_demand"]["curve"][2]["K_hat_bits"]["20"]
    trend = rows[2]["size_trend"]["L_F"]
    assert trend["sizes_by_P_total"] == ["small", "mid", "big"]
    assert trend["gain_bits_per_doubling"] == pytest.approx([0.20, 0.15])
    level_big = rows[2]["runs"]["big"]["L_F"]
    assert trend["level_if_last_gain_persists"]["2.0"] == pytest.approx(level_big - 0.15)
    assert trend["level_if_gain_keeps_shrinking"]["2.0"] == pytest.approx(level_big - 0.15 * 0.75)

    # Equal GPU-hours reach as far as the shortest log: there the small run is at step 200, the middle one at 100
    # and the big one at 50, which puts the middle size ahead (2.62 against 2.71 and 2.78 bits)
    last = doc["size_comparison"]["equal_gpu_hours"][-1]
    assert last["runs"]["small"]["realized_tokens_seen"] == pytest.approx(200 * STEP_TOKENS)
    assert last["runs"]["big"]["realized_tokens_seen"] == pytest.approx(50 * STEP_TOKENS, rel=0.02)
    assert last["lowest"]["L_F"] == "mid"
    assert doc["size_comparison"]["equal_gpu_hours"][0]["runs"]["big"]["L_F"] is None  # before its first evaluation

    _write_run(tmp_path / "other_order", p_total=8000, offset=0.0, sec_per_step=1.0, sampler_seed=8)
    with pytest.raises(SystemExit, match="sampler_seed"):
        estimate_cli([f"--run=big={tmp_path / 'big'}", f"--run=other={tmp_path / 'other_order'}", "--output", str(out), *common])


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
