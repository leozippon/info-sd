"""Blind selection and exact recovery of a preempted CPU run."""

import json
import math

import numpy as np
import pytest
import torch

from scripts.capacity_scaling import rescore_receipt_trajectories
from src.infosd.capacity_scaling import trainer
from src.infosd.capacity_scaling.backbones import build_backbone, count_backbone_parameters
from src.infosd.capacity_scaling.data import H_0, SequenceSplit, load_archive
from src.infosd.capacity_scaling.evaluator import (
    cache_split_logits,
    cross_fit_logits,
    score_at_frozen_temperature,
    select_cross_fitted_trajectory_optimum,
    solve_temperature_calibration,
)
from src.infosd.core.io import write_json_with_sha256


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
    for row in original[1]["folds"]:
        row["delta_cal_H_pool"] = row["delta_cal_F_pool"] = 1.5
    for best, late in zip(original[1]["folds"], original[2]["folds"]):
        late["L_H_pool_cal"] = best["L_H_pool_cal"] - 0.01
        late["L_F_pool_cal"] = best["L_F_pool_cal"] + 0.13
    result = select_cross_fitted_trajectory_optimum(original[::-1])
    assert result["calibration_status"] == "ok"
    assert [r["step"] for r in result["selected_folds"]] == [1] * 3
    assert result["SE_3"] == pytest.approx(
        np.std([r["L_H_test_cal"] for r in original[1]["folds"]], ddof=1) / math.sqrt(3)
    )
    assert select_cross_fitted_trajectory_optimum(changed)["selected_folds"][0]["step"] == 1
    relaxed = select_cross_fitted_trajectory_optimum(original, f_collapse_margin=0.14)
    assert [r["step"] for r in relaxed["selected_folds"]] == [2] * 3
    for invalid in (
        {"tau_H_at_bound": True}, {"tau_F_at_bound": True},
        {"L_F_pool_cal": H_0 + 0.06}, {"L_H_pool_cal": H_0 + 0.06},
        {"L_H_pool_cal": float("-inf")}, {"L_F_pool_cal": float("nan")},
    ):
        trajectory = []
        for point in original:
            folds = point["folds"].copy()
            folds[1] = dict(folds[1], **invalid)
            trajectory.append(dict(point, folds=folds))
        assert select_cross_fitted_trajectory_optimum(trajectory) == dict(
            calibration_status="refused_miscalibrated",
            L_H_cal=None, L_F_cal=None, L_T=None, SE_3=None, selected_folds=[],
        )


def _point(step, h, f=4.0):
    folds = [
        dict(
            fold=s, tau_H_at_bound=False, tau_F_at_bound=False,
            L_H_pool_cal=h, L_F_pool_cal=f, delta_cal_H_pool=0.2, delta_cal_F_pool=0.2,
            L_T_test=2.0, L_H_test=3.5, L_F_test=4.0,
            L_H_test_cal=3.5, L_F_test_cal=4.0, delta_cal_H_test=0.0, delta_cal_F_test=0.0,
        )
        for s in range(3)
    ]
    return dict(step=step, folds=folds)


def test_regime_stop_requires_two_rebounds_or_stable_losses():
    trajectory = [_point(5, 3.1), _point(10, 3.0), _point(15, 3.03), _point(20, 3.03)]
    assert not trainer._regime_stop(trajectory, 101)
    assert trainer._regime_stop(trajectory, 100)
    for row in trajectory[-1]["folds"]:
        row["delta_cal_H_pool"] = 0
    assert trainer._regime_stop(trajectory, 100)
    for row in trajectory[-1]["folds"]:
        row["L_T_test"] = 3
    assert not trainer._regime_stop(trajectory, 100)
    trajectory[-1] = _point(20, 3.02)
    assert not trainer._regime_stop(trajectory, 100)
    trajectory = [_point(10, 3.1), _point(30, 3), _point(40, 3.002), _point(50, 3.001)]
    assert not trainer._regime_stop(trajectory, 101)
    assert trainer._regime_stop(trajectory, 100)
    trajectory[-2]["folds"][0]["L_T_test"] -= 0.02
    assert not trainer._regime_stop(trajectory, 100)
    for point in trajectory[:2]:
        point["folds"][0]["tau_H_at_bound"] = True
    assert not trainer._regime_stop(trajectory, 50)


def _plateau(steps, *, h, f, train):
    trajectory = [_point(step, h, f) for step in steps]
    for point in trajectory:
        for row in point["folds"]:
            row["L_T_test"] = train
    return trajectory


def test_regime_stop_waits_for_ignition():
    total = 40_000
    early, late = (14_000, 16_000, 18_000, 20_000), (28_000, 30_000, 32_000, 34_000)
    # An ignited model with cluster gain stops on a plateau after half the budget.
    assert trainer._regime_stop(_plateau(early, h=3.2, f=3.9, train=3.0), total)
    # The uniform saddle point is flat on every tier. No plateau or rebound may end it at any step.
    for h, train in ((H_0, H_0), (4.26, 4.0), (4.0, 4.26)):
        for steps in (early, late):
            assert not trainer._regime_stop(_plateau(steps, h=h, f=H_0, train=train), total)
    unignited = _plateau(early, h=4.2, f=H_0, train=3.5)
    for point in unignited[-2:]:
        for row in point["folds"]:
            row.update(L_H_pool_cal=4.30)
    assert not trainer._regime_stop(unignited, total)
    for point in unignited[-2:]:
        for row in point["folds"]:
            row.update(L_H_pool_cal=4.24)
    assert trainer._regime_stop(unignited, total)
    # A global plateau has no cluster gain: homolog and training losses sit on the unseen-family loss.
    stalled = dict(h=3.914, f=3.916, train=3.91)
    assert not trainer._regime_stop(_plateau(early, **stalled), total)
    assert not trainer._regime_stop(_plateau((30_000, 31_000, 32_000, 33_999), **stalled), total)
    assert trainer._regime_stop(_plateau(late, **stalled), total)
    # A short budget never ends a zero-gain plateau before its minimum ignition steps.
    assert not trainer._regime_stop(_plateau((16_000, 17_000, 18_000, 19_999), **stalled), 20_000)
    # Either gap alone is cluster gain or memorization, so the ordinary plateau rule applies.
    assert trainer._regime_stop(_plateau(early, h=3.914, f=3.916, train=3.80), total)
    assert trainer._regime_stop(_plateau(early, h=3.80, f=3.916, train=3.91), total)


def test_rescore_receipt_trajectories(tmp_path, capsys):
    root, output = tmp_path / "receipts", tmp_path / "copies"
    relative = "dense_transformer/ar/p0056k.json"
    path = root / relative
    doc = dict(config={}, trajectory=[_point(10, 3.0, H_0 + 0.01)], L_H_cal=None)
    write_json_with_sha256(path, doc)
    write_json_with_sha256(root / "random.json", {"config": {"is_random_pool": True}})
    write_json_with_sha256(root / "wave.json", {"wave": "full", "tasks": []})
    write_json_with_sha256(root / "summary.json", {"saturation": [], "fits": []})
    (root / ".partial.json").write_text("{")

    def run(*args):
        rescore_receipt_trajectories.main(["--receipts", str(root), *args])
        return json.loads(capsys.readouterr().out)

    expected = dict(scanned=2, rescored=1, changed=1, status_counts={"ok": 1})
    assert run("--dry-run") == expected
    assert json.loads(path.read_text()) == doc
    assert run("--output-dir", str(output)) == expected
    assert list(output.rglob("*.json")) == [output / relative]
    assert trainer.valid_receipt(output / relative)
    scored = json.loads((output / relative).read_text())
    assert scored["L_H_cal"] == 3.5 and scored["selected_folds"][0]["step"] == 10
    assert json.loads(path.read_text()) == doc
    assert run() == expected
    assert trainer.valid_receipt(path) and json.loads(path.read_text()) == scored
    assert run("--dry-run") == dict(expected, changed=0)
    assert run("--max-loss-margin", "0") == dict(expected, status_counts={"refused_miscalibrated": 1})
    assert trainer.valid_receipt(path)
    assert json.loads(path.read_text()) == dict(
        doc, calibration_status="refused_miscalibrated", L_F_cal=None, L_T=None, SE_3=None, selected_folds=[]
    )
    path.write_text("{")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run()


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
        rung="p0056k",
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
    logits, targets = cache_split_logits(build_backbone("sparse_moe", "p0056k", objective), split, objective, 48)
    if objective == "mlm_15":
        model = build_backbone("dense_transformer", "p0056k")
        fast = cache_split_logits(model, split, objective, 48, mask_passes=(0,))
        assert len(fast[1]) == sum((split.lengths + 6) // 7)
        with pytest.raises(ValueError, match="distinct"):
            cache_split_logits(model, split, objective, mask_passes=(0, 0))
    assert logits.shape == (split.total_tokens, 20)
    assert torch.equal(targets.sort().values, split.tokens_flat.long().sort().values)


@pytest.mark.parametrize("synthetic", [False, True])
def test_adaptive_schedule_and_resume(tmp_path, monkeypatch, synthetic):
    task = _task(tmp_path)
    task["schedule"].update(s_min=12, s_max=12, n_milestones=10)
    if synthetic:
        task.update(model=dict(dropout=0.1), weight_decay=0.05)
        task["schedule"]["cooldown_frac"] = 0.85
    baseline = trainer.run_capacity_scaling(dict(task, output_path=str(tmp_path / "baseline.json")))
    save = trainer.save_checkpoint

    def interrupt(*args, **state):
        save(*args, **state)
        if state["step"] == 6:
            assert len(state["snapshots"]) == 4
            assert all(v.dtype == torch.bfloat16 and v.device.type == "cpu"
                       for snapshot in state["snapshots"].values() for v in snapshot.values())
            path = tmp_path / "tiny.pt"
            saved = torch.load(path, weights_only=False)
            progress = saved["progress"]
            assert "snapshots" not in progress and set(progress["snapshot_steps"]) == state["snapshots"].keys()
            snapshots = path.with_suffix(".snapshots")
            assert {p.stem for p in snapshots.glob("*.pt")} == set(map(str, progress["snapshot_steps"]))
            if synthetic:
                progress.pop("snapshot_steps")
                progress.pop("batch_world")
                progress["snapshots"] = state["snapshots"]
                torch.save(saved, path)
                for p in snapshots.iterdir():
                    p.unlink()
                snapshots.rmdir()
            raise InterruptedError

    with monkeypatch.context() as context:
        context.setattr(trainer, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            trainer.run_capacity_scaling(task)
    with pytest.raises(ValueError, match="config"):
        trainer.run_capacity_scaling(dict(task, seed=7))
    result = trainer.run_capacity_scaling(task)
    assert result["config"] == task
    assert result["trajectory"] == baseline["trajectory"]
    assert result["steps_completed"] == 12 and trainer.valid_receipt(task["output_path"])
    assert not (tmp_path / "tiny.pt").exists()
    assert not (tmp_path / "tiny.snapshots").exists()
    assert result["screening_trajectory"] == baseline["screening_trajectory"]
    assert len(result["trajectory"]) == 4 < len(result["screening_trajectory"])
    assert result["trajectory"][-1]["step"] == 12
    assert select_cross_fitted_trajectory_optimum(result["trajectory"])["L_H_cal"] == result["L_H_cal"]
    (tmp_path / "train.npz").unlink()
    assert trainer.run_capacity_scaling(task) == result


def test_checkpoint_reuses_snapshot_files_and_preserves_legacy_batch_groups(tmp_path):
    task = dict(arch="dense_transformer", objective="mlm_15", gpus_per_task=2)
    model = build_backbone(task["arch"], "p0056k", task["objective"])
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "run.pt"
    snapshots = {1: {k: v.bfloat16() for k, v in model.state_dict().items()}}
    trainer.save_checkpoint(path, model, optimizer, task, step=1, snapshots=snapshots)
    candidate = path.with_suffix(".snapshots") / "1.pt"
    inode = candidate.stat().st_ino
    trainer.save_checkpoint(path, model, optimizer, task, step=2001, snapshots=snapshots)
    assert candidate.stat().st_ino == inode

    saved = torch.load(path, weights_only=False)
    saved["rng"] *= 2
    saved["progress"] = dict(step=2001, cursor=7, snapshots=snapshots)
    torch.save(saved, path)
    restored = trainer.load_checkpoint(path, model, optimizer, dict(task, gpus_per_task=1, priority="P0"))
    assert restored["batch_world"] == 2
    assert restored["cursor"] == 7 and restored["snapshots"].keys() == snapshots.keys()
    for key, tensor in snapshots[1].items():
        torch.testing.assert_close(restored["snapshots"][1][key], tensor, rtol=0, atol=0)


def test_microbatch_caps_preserve_global_update_budget():
    budget = 65536
    assert trainer._micro_batch_tokens(budget, 1, 1024) == 16384
    assert trainer._micro_batch_tokens(budget, 1, 768) == 32768
    assert trainer._micro_batch_tokens(budget, 1, 512) == budget

    lengths = torch.full((512,), 256)
    ids = np.arange(len(lengths))
    split = SequenceSplit(torch.zeros(2 * budget, dtype=torch.uint8), torch.arange(513) * 256, lengths, ids, ids)
    groups = trainer._updates(split, budget, 1, seed=0, max_micro_tokens=16384)
    assert [[plan.tokens for plan in group] for group in groups] == [[16384] * 4] * 2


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

    def check_folds(model, bundle, **kwargs):
        assert [s.n_sequences for s in bundle.train_eval_sets] == [2, 2, 2]
        assert sorted(int(i) for s in bundle.train_eval_sets for i in s.seq_ids) == list(range(6))
        return point(model, bundle, **kwargs)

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
    assert not (tmp_path / "tiny.pt").exists()


def test_balanced_schedule():
    previous = 0
    for d in np.geomspace(10_000, 500_000_000, 100).astype(int):
        schedule = trainer.compute_adaptive_schedule(d)
        batch, steps = schedule["B_tok"], schedule["S_total"]
        assert 2048 <= batch <= 262144 and batch >= previous
        assert batch * steps / d >= 36 and steps >= 20000
        previous = batch
        milestones = schedule["milestones"]
        assert len(milestones) == len(set(milestones)) == 18
        assert milestones[:8] == [round(f * steps) for f in (0.03, 0.06, 0.10, 0.15, 0.22, 0.30, 0.40, 0.50)]
        assert milestones[-1] == steps and schedule["lr_schedule"] == "cosine"
    assert trainer.compute_adaptive_schedule(4096)["B_tok"] == 512
    assert trainer.compute_adaptive_schedule(4096, s_max=6)["S_total"] == 6
    for n in (1, 32, 128, 512):
        assert trainer.compute_adaptive_schedule(64 * n * 256)["S_total"] == 20000
    rates = [trainer.cosine_multiplier(i, 100) for i in (5, 20, 50, 80, 100)]
    assert rates[0] == 1 and rates[-1] == 0.1 and np.all(np.diff(rates) < 0)


def test_failed_receipt_preserves_candidates(tmp_path, monkeypatch):
    task = _task(tmp_path)
    def fail(*args):
        raise OSError("write failed")
    with monkeypatch.context() as ctx:
        ctx.setattr(trainer, "write_json_with_sha256", fail)
        with pytest.raises(OSError, match="write failed"):
            trainer.run_capacity_scaling(task)
    path = tmp_path / "tiny.pt"
    state = torch.load(path, weights_only=False)["progress"]
    assert state["step"] in state["snapshot_steps"]
    result = trainer.run_capacity_scaling(task)
    assert result["screening_trajectory"] == state["trajectory"]
    assert not path.exists()


def test_synthetic_cooldown_and_residual_dropout():
    assert trainer.wsd_multiplier(75, 100) == 1
    assert trainer.wsd_multiplier(80, 100, cooldown_frac=0.85) == pytest.approx(0.1 + 0.9 * 20 / 85)
    with pytest.raises(ValueError, match="cooldown_frac"):
        trainer.compute_adaptive_schedule(4096, cooldown_frac=0)
    schedule = trainer.compute_adaptive_schedule(16 * 96 * 256, s_min=2500, cooldown_frac=0.85)
    assert schedule["S_total"] >= 2500 and schedule["cooldown_frac"] == 0.85
    inputs = torch.randint(20, (2, 16))
    plain = build_backbone("dense_transformer", "p0056k")
    regularized = build_backbone("dense_transformer", "p0056k", dropout=0.1)
    regularized.load_state_dict(plain.state_dict())
    assert not torch.equal(regularized(inputs), regularized(inputs))
    assert torch.equal(regularized.eval()(inputs), plain(inputs))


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

    def stable(model, bundle, batch_tokens, step, density, H_0_emp):
        return dict(step=step, c_used=density * H_0_emp / 20)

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
        model = build_backbone("dense_transformer", "p0056k", "ar")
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
    assert not (tmp_path / "tiny.pt").exists()

def test_snapshots_cover_fold_optima_and_final():
    model = torch.nn.Linear(2, 2)
    snapshots, points = {}, []
    for step in range(1, 10):
        point = _point(step, 3.4)
        for i, row in enumerate(point["folds"]):
            row["L_H_pool_cal"] = 3 + abs(step - (i + 1)) * 0.01
            row["L_H_test_cal"] = 0 if step == 8 else 4
        points.append(point)
        trainer._retain_candidates(model, points, snapshots, final=step == 9)
        assert len(snapshots) <= 4
    assert set(snapshots) == {1, 2, 3, 9}
