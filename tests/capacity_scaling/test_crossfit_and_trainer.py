"""Blind selection and exact recovery of a preempted CPU run."""

import math
import numpy as np
import pytest
import torch

from src.infosd.capacity_scaling import trainer
from src.infosd.capacity_scaling.backbones import build_backbone, count_backbone_parameters
from src.infosd.capacity_scaling.data import load_archive
from src.infosd.capacity_scaling.evaluator import (
    cache_split_logits,
    cross_fit_logits,
    score_at_frozen_temperature,
    select_cross_fitted_trajectory_optimum,
    solve_temperature_calibration,
)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_calibration_and_independent_pool_selection():
    torch.manual_seed(43)
    caches = []
    for _ in range(3):
        logits = torch.randn(2500, 20)
        targets = torch.multinomial(logits.softmax(-1), 1).flatten()
        caches.append((logits, targets))
    logits, targets = caches[0]
    fit = solve_temperature_calibration(2 * logits, targets)
    assert fit["tau_star"] == pytest.approx(2, abs=0.12)
    assert fit["log_tau_bounds"] == [-5.0, 5.0]
    for scale in (0.025, 40.0):
        wide = solve_temperature_calibration(scale * logits, targets)
        assert wide["tau_star"] == pytest.approx(scale, rel=0.06)
        assert not wide["tau_at_bound"]
    assert not fit["tau_at_bound"] and fit["L_cal"] < fit["L_raw"]
    assert score_at_frozen_temperature(logits, targets, 0.1)["delta_cal"] < 0
    assert solve_temperature_calibration(logits, logits.argmax(1))["tau_at_bound"]

    def trajectory(perturb):
        rows = []
        for i, noise in enumerate((0.35, 0.01, 0.2)):
            varied = [(x + noise * x.roll(1, 0), t) for x, t in caches]
            if perturb:
                varied[0] = (logits * 1.2, targets)
            rows.append(cross_fit_logits(caches, varied, caches, step=i))
        return rows

    original, changed = trajectory(False), trajectory(True)
    for a, b in zip(original, changed):
        for k in ("tau_H", "tau_F", "L_H_pool_cal", "delta_cal_H_pool"):
            assert a["folds"][0][k] == b["folds"][0][k]
    result = select_cross_fitted_trajectory_optimum(original)
    assert result["calibration_status"] == "ok"
    assert [r["step"] for r in result["selected_folds"]] == [1] * 3
    assert result["SE_3"] == pytest.approx(
        np.std([r["L_H_test_cal"] for r in original[1]["folds"]], ddof=1) / math.sqrt(3)
    )
    assert select_cross_fitted_trajectory_optimum(changed)["selected_folds"][0]["step"] == 1
    for point in original:
        point["folds"][1]["delta_cal_F_pool"] = 0.06
    refused = select_cross_fitted_trajectory_optimum(original)
    assert refused["calibration_status"] == "refused_miscalibrated"
    assert refused["L_H_cal"] is refused["L_F_cal"] is None


def _task(tmp_path):
    rng = np.random.default_rng(68)

    def archive(name, n):
        path = tmp_path / f"{name}.npz"
        lengths = np.arange(11, 11 + n, dtype=np.int32)
        tokens = rng.integers(20, size=lengths.sum(), dtype=np.uint8)
        np.savez(
            path,
            tokens_flat=tokens,
            offsets=np.r_[0, lengths.cumsum()],
            lengths=lengths,
            cluster_ids=["family"] * n,
        )
        return str(path)

    return dict(
        dataset="tiny",
        arch="dense_transformer",
        rung="r00",
        objective="mlm_15",
        train_path=archive("train", 12),
        holdout_H_paths=[archive(f"h{i}", 3) for i in range(3)],
        holdout_F_paths=[archive(f"f{i}", 3) for i in range(3)],
        loader=dict(min_holdout_sequences=3),
        schedule=dict(s_min=3, s_max=3, min_batch_tokens=64, max_batch_tokens=64, n_milestones=3),
        output_path=str(tmp_path / "tiny.json"),
        checkpoint_interval=1,
    )


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_full_split_coverage(tmp_path, objective):
    split = load_archive(_task(tmp_path)["train_path"])
    logits, targets = cache_split_logits(build_backbone("sparse_moe", "r00", objective), split, objective, 48)
    assert logits.shape == (split.total_tokens, 20)
    assert torch.equal(targets.sort().values, split.tokens_flat.long().sort().values)


def test_adaptive_schedule_and_resume(tmp_path, monkeypatch):
    schedule = trainer.compute_adaptive_schedule(4096)
    assert (schedule["B_tok"], schedule["lr_scale"], schedule["S_total"]) == (2048, 0.35, 6000)
    assert schedule["milestones"][0] == 0 and schedule["milestones"][-1] == 6000
    assert trainer.compute_adaptive_schedule(64_000_000)["S_total"] == 24000
    task = _task(tmp_path)
    baseline = trainer.run_capacity_scaling(dict(task, output_path=str(tmp_path / "baseline.json")))
    save = trainer.save_checkpoint

    def interrupt(*args, **state):
        save(*args, **state)
        raise InterruptedError

    with monkeypatch.context() as context:
        context.setattr(trainer, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            trainer.run_capacity_scaling(task)
    with pytest.raises(ValueError, match="config"):
        trainer.run_capacity_scaling(dict(task, seed=7))
    result = trainer.run_capacity_scaling(task)
    assert result["trajectory"] == baseline["trajectory"]
    assert result["steps_completed"] == 3 and trainer.valid_receipt(task["output_path"])
    (tmp_path / "train.npz").unlink()
    assert trainer.run_capacity_scaling(task) == result


def test_random_pool_empirical_prefix_and_holdout(tmp_path, monkeypatch):
    task = dict(_task(tmp_path), is_random_pool=True, objective="ar", compile=True)
    p = count_backbone_parameters(build_backbone(task["arch"], task["rung"], "ar"))["P_total"]
    task["headroom_bpp"] = 90 / p
    task["schedule"].update(s_min=64, s_max=64)
    task["checkpoint_interval"] = 0
    # The full pool has one bit per token. The six-sequence prefix is skewed 3:1.
    prefix = np.tile([0, 0, 0, 1], 24)
    np.savez(
        task["train_path"],
        tokens_flat=np.r_[prefix, 1 - prefix].astype(np.uint8),
        lengths=np.full(12, 16),
        offsets=np.arange(13) * 16,
        cluster_ids=np.arange(12),
    )
    monkeypatch.setattr(torch, "compile", lambda model: pytest.fail("Compiled a CPU model"))
    point = trainer._random_point

    def check_folds(model, bundle, *args):
        assert [s.n_sequences for s in bundle.train_eval_sets] == [2, 2, 2]
        assert sorted(int(i) for s in bundle.train_eval_sets for i in s.seq_ids) == list(range(6))
        return point(model, bundle, *args)

    monkeypatch.setattr(trainer, "_random_point", check_folds)
    result = trainer.run_capacity_scaling(task)
    entropy = -0.75 * math.log2(0.75) + 0.5
    assert result["D"] == result["audit"]["train"]["tokens"] == 96
    assert result["cluster_counts"] == [1] * 6
    assert result["H_0_emp"] == pytest.approx(entropy)
    assert result["headroom"] == pytest.approx(96 * entropy / p)
    assert result["trajectory"][0]["c_used"] == 0 < result["c_used"]
    assert result["c_used"] == pytest.approx(96 * (entropy - result["L_T"]) / p)
    assert result["L_H_random"] > 0 and math.isfinite(result["L_H_random"])
    checkpoint = torch.load(tmp_path / "tiny.pt", weights_only=False)
    assert all(g["lr"] == g["peak_lr"] for g in checkpoint["optimizer"]["param_groups"])


def test_random_schedule_and_matched_plateau():
    ar = trainer.compute_adaptive_schedule(65536, random_objective="ar")
    assert (ar["B_tok"], ar["S_total"]) == (4096, 24000)
    assert trainer.compute_adaptive_schedule(65536, random_objective="mlm_15")["S_total"] == 120000
    mlm = trainer.compute_adaptive_schedule(65536, random_objective="mlm_15", target_exposures=100)
    assert mlm["S_total"] == 10667
    assert trainer.wsd_multiplier(1, 100, constant_after_warmup=True) == 0.2
    assert all(trainer.wsd_multiplier(i, 100, constant_after_warmup=True) == 1 for i in (5, 90, 100))
    assert trainer.wsd_multiplier(100, 100) == 0.1
    tail = [dict(step=i, c_used=v) for i, v in enumerate((0.79, 0.795, 0.8), 5)]
    assert trainer._plateau(tail, 10, 10, 1, warmup=4)["c_inf"] == 0.8
    assert trainer._plateau(tail, 10, 10, 1, warmup=5)["c_inf"] is None
    assert trainer._plateau(tail, 10, 10, 1, warmup=4, plateau_rel_tol=0.01)["c_inf"] is None
    assert trainer._plateau(tail, 1, 10, 1, warmup=4)["c_inf"] is None


def test_random_early_stop_waits_for_quarter_schedule(tmp_path, monkeypatch):
    task = dict(_task(tmp_path), is_random_pool=True, early_stop=True, holdout_H_paths=[])
    task["schedule"].update(s_min=24, s_max=24, n_milestones=32)

    def stable(model, bundle, budget, step, density, entropy):
        return dict(step=step, c_used=density * entropy / 20)

    monkeypatch.setattr(trainer, "_random_point", stable)
    result = trainer.run_capacity_scaling(task)
    assert result["early_stopped"] and result["steps_completed"] == 6
    assert result["headroom_verified"] and result["plateau"]
    assert result["D"] == load_archive(task["train_path"]).total_tokens


def test_3di_aliases_and_startup_validation(tmp_path):
    task = dict(_task(tmp_path), model={"use_input_3di": True})

    def add_codes(path, key, pad=False):
        with np.load(path) as archive:
            arrays = dict(archive)
        tokens = arrays["tokens_flat"]
        arrays[key] = np.full_like(tokens, 20) if pad else tokens
        np.savez(path, **arrays)

    with pytest.raises(ValueError, match="3Di.*train"):
        trainer.run_capacity_scaling(task)
    add_codes(task["train_path"], "tokens_3di_flat", pad=True)
    with pytest.raises(ValueError, match="3Di.*train"):
        trainer.run_capacity_scaling(dict(task, model={"use_aux_3di": True}))
    add_codes(task["train_path"], "tokens_3di_flat")
    train = load_archive(task["train_path"])
    assert torch.equal(train.struct_3di_flat, train.tokens_flat)
    with pytest.raises(ValueError, match="3Di.*holdout_H_set0"):
        trainer.run_capacity_scaling(task)
    for path in task["holdout_H_paths"] + task["holdout_F_paths"][:2]:
        add_codes(path, "three_di_flat")
    add_codes(task["holdout_F_paths"][2], "struct_3di_flat", pad=True)
    with pytest.raises(ValueError, match="3Di.*holdout_F_set2"):
        trainer.run_capacity_scaling(task)


def _distributed_worker(rank, rendezvous, task):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        result = trainer.run_capacity_scaling(task)
        assert result["steps_completed"] == 2
        split = load_archive(task["train_path"])
        torch.manual_seed(789)
        model = build_backbone("dense_transformer", "r00", "ar")
        logits, targets = cache_split_logits(model, split, "ar", 48)
        assert logits.shape == (split.total_tokens, 20)
        assert torch.equal(targets.sort().values, split.tokens_flat.long().sort().values)
    finally:
        torch.distributed.destroy_process_group()


def test_uneven_distributed_training_and_evaluation(tmp_path):
    task = dict(_task(tmp_path), objective="ar")
    task["schedule"].update(s_min=2, s_max=2)
    torch.multiprocessing.spawn(
        _distributed_worker, args=((tmp_path / "rendezvous").as_uri(), task), nprocs=2
    )
    assert trainer.valid_receipt(task["output_path"])
    checkpoint = torch.load(tmp_path / "tiny.pt", weights_only=False)
    assert len(checkpoint["rng"]) == 2
