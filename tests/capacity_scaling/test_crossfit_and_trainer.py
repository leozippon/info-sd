"""Blind selection and exact recovery of a preempted CPU run."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.capacity_scaling import rescore_receipt_trajectories
from src.infosd.capacity_scaling import trainer
from src.infosd.capacity_scaling.backbones import build_backbone, count_backbone_parameters
from src.infosd.capacity_scaling.data import H_0, SequenceSplit, load_archive
from src.infosd.capacity_scaling.evaluator import (
    _tau_at_lower_bound,
    cache_split_logits,
    cross_fit_logits,
    recover_upper_bound_miscalibrated_receipt,
    rescore_singleton_receipt_on_F,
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
    lower = solve_temperature_calibration(logits, logits.argmax(1))
    assert lower["tau_at_bound"] and lower["tau_at_lower_bound"] and not lower["tau_at_upper_bound"]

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
        {"tau_H_at_lower_bound": True}, {"tau_F_at_lower_bound": True},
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


@pytest.mark.parametrize("prior", [False, True])
def test_upper_temperature_shrinks_to_the_pool_and_test_priors(prior):
    logits, targets = -3 * torch.eye(20), torch.arange(20)
    offset = torch.eye(20) if prior else None
    baseline = -math.log2(math.e / (math.e + 19)) if prior else H_0
    fit = solve_temperature_calibration(logits, targets, base_offset=offset)
    assert fit["tau_at_upper_bound"] and not fit["tau_at_lower_bound"] and not fit["tau_at_bound"]
    assert fit["use_prior_only"]
    assert fit["tau_star"] == pytest.approx(math.exp(5))
    assert fit["L_cal"] == pytest.approx(baseline)
    assert fit["delta_cal"] == pytest.approx(fit["L_raw"] - baseline)
    # The blind split can have a different base loss, even above uniform entropy.
    test_offset = -offset if prior else None
    test_baseline = math.log2(1 + 19 * math.e) if prior else H_0
    scored = score_at_frozen_temperature(logits, targets, fit["tau_star"], test_offset, tau_at_upper_bound=True)
    assert scored["L_cal"] == pytest.approx(test_baseline)
    assert scored["delta_cal"] == pytest.approx(scored["L_raw"] - test_baseline)
    # Even when the residual helps on blind labels, the pool has already chosen the prior.
    for flag in ("use_prior_only", "tau_at_upper_bound"):
        blind = score_at_frozen_temperature(-logits, targets, fit["tau_star"], test_offset, **{flag: True})
        assert blind["L_raw"] < blind["L_cal"] == pytest.approx(test_baseline)
        assert blind["delta_cal"] == 0
    caches = [(logits, targets, offset) if prior else (logits, targets)] * 3
    blind_cache = (-logits, targets, test_offset) if prior else (-logits, targets)
    first = cross_fit_logits(caches, [], [blind_cache, *caches[1:]], step=10)["folds"][0]
    assert first["tau_F_use_prior_only"] and first["tau_H_use_prior_only"] is None
    assert first["L_F_test_cal"] == pytest.approx(test_baseline)
    point = cross_fit_logits(caches, [], caches, step=11)
    for row in point["folds"]:
        assert row["tau_H_at_lower_bound"] is row["tau_H_at_upper_bound"] is row["tau_H_at_bound"] is None
        assert row["tau_F_at_upper_bound"] and not row["tau_F_at_lower_bound"] and not row["tau_F_at_bound"]
        assert row["L_F_pool_cal"] == row["L_F_test_cal"] == pytest.approx(baseline)
    metrics = select_cross_fitted_trajectory_optimum([point], selection_tier="F")
    assert metrics["calibration_status"] == "ok"
    assert trainer._winning_snapshot(metrics, [point], "F") == pytest.approx((11, math.exp(5)))


def test_upper_temperature_keeps_residual_when_it_improves_pool_loss():
    logits = torch.tensor([[2.0, 0.0]]).repeat(100, 1)
    pool = logits, torch.tensor([0] * 65 + [1] * 35)
    blind = logits, torch.ones(100, dtype=torch.long)
    caches = [blind, pool, pool]
    row = cross_fit_logits(caches, caches, caches, step=1, log_tau_bounds=(-2, 1))["folds"][0]
    for tier in ("H", "F"):
        assert row[f"tau_{tier}_at_upper_bound"] and not row[f"tau_{tier}_use_prior_only"]
        assert row[f"L_{tier}_pool_cal"] < 1 < row[f"L_{tier}_test_cal"]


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


def test_legacy_temperature_recovery_is_paired_and_preserves_sealed_input(tmp_path):
    tau = math.exp(2)
    points = [_point(step, 3.8, 3.01) for step in (3, 2)]
    for point in points:
        for row in point["folds"]:
            row.update(tau_F=tau, tau_F_at_bound=True, L_F_pool=3.5, L_F_test=3.4, L_F_test_cal=2.98)
            row["extra_holdout_F"] = {"F_denovo": dict(row)}
    receipt = dict(config=dict(holdout_H_paths=[], log_tau_bounds=[-2, 2], model=dict(vocab_size=8)),
                   calibration_status="refused_miscalibrated", trajectory=[], screening_trajectory=points,
                   winning_step=None, temperature=None)
    path = tmp_path / "control.json"
    write_json_with_sha256(path, receipt)
    view = rescore_singleton_receipt_on_F(receipt)
    assert view["upper_bound_recovered"] and view["calibration_status"] == "ok"
    assert view["winning_step"] == 2 and view["temperature"] == pytest.approx(tau)
    assert view["L_F_cal"] == 3 and view["delta_h_global"] == view["L_F_cal_se"] == view["SE_3"] == 0
    assert view["L_T"] == 2 and view["L_H_cal"] == 3.5 and view["L_T_se"] == view["L_H_cal_se"] == 0
    assert view["extra_holdout_F"]["F_denovo"]["calibration_status"] == "ok"
    assert view["extra_holdout_F"]["F_denovo"]["L_F_cal"] == 3
    for row in view["selected_folds"]:
        assert row["tau_F_at_upper_bound"] and not row["tau_F_at_bound"] and not row["tau_F_at_lower_bound"]
        assert row["delta_cal_F_pool"] == 0.5 and row["delta_cal_F_test"] == pytest.approx(0.4)
    assert view == recover_upper_bound_miscalibrated_receipt(view)
    assert trainer.valid_receipt(path) and receipt == json.loads(path.read_text())
    frozen = recover_upper_bound_miscalibrated_receipt(dict(receipt, base_prior_meta={"kind": "unigram"}))
    assert frozen["L_F_cal"] == pytest.approx(2.98)
    for point in points:
        point["folds"][0]["tau_F"] = math.exp(-2)
    assert recover_upper_bound_miscalibrated_receipt(receipt)["calibration_status"] == "refused_miscalibrated"


def test_refusal_needs_a_relevant_upper_pin_and_preserves_explicit_lower_flags():
    point = _point(1, 3.8)
    receipt = dict(trajectory=[point], selection_tier="F", calibration_status="refused_miscalibrated")
    for row in point["folds"]:
        row.update(tau_F=1.0)
    assert recover_upper_bound_miscalibrated_receipt(receipt) == receipt
    for row in point["folds"]:
        row.update(tau_H=math.exp(5), tau_H_at_bound=True)
    assert recover_upper_bound_miscalibrated_receipt(receipt)["calibration_status"] == "refused_miscalibrated"
    for row in point["folds"]:
        row.update(tau_F=math.exp(5), tau_F_at_bound=True)
    point["folds"][0]["tau_F_at_lower_bound"] = True
    view = recover_upper_bound_miscalibrated_receipt(receipt)
    assert view["calibration_status"] == "refused_miscalibrated"
    assert view["trajectory"][0]["folds"][0]["tau_F_at_lower_bound"]


@pytest.mark.parametrize("h_loss", [None, H_0 + 0.1])
def test_f_reselection_normalizes_both_trajectories_even_when_h_replay_fails(h_loss):
    full, screening = _point(1, h_loss), _point(2, h_loss)
    bounds = [-2, 2]
    for point in (full, screening):
        for row in point["folds"]:
            row.update(tau_F=math.exp(2), tau_F_at_bound=True, L_F_pool=4.6, L_F_test=4.1)
    receipt = dict(trajectory=[full], screening_trajectory=[screening], config=dict(log_tau_bounds=bounds),
                   calibration_status="refused_miscalibrated")
    live = select_cross_fitted_trajectory_optimum([full], selection_tier="F", log_tau_bounds=bounds)
    assert live["calibration_status"] == "ok"
    assert recover_upper_bound_miscalibrated_receipt(receipt)["calibration_status"] == "refused_miscalibrated"
    view = rescore_singleton_receipt_on_F(receipt)
    assert view["calibration_status"] == "ok" and view["L_F_cal"] == pytest.approx(H_0)
    for key in ("trajectory", "screening_trajectory"):
        for row in view[key][0]["folds"]:
            assert row["L_F_pool_cal"] == row["L_F_test_cal"] == H_0
            assert row["delta_cal_F_pool"] == pytest.approx(4.6 - H_0)
            assert row["delta_cal_F_test"] == 0
        assert receipt[key][0]["folds"][0]["L_F_test_cal"] == 4.0


def test_legacy_bound_flags_and_partially_recorded_tracks():
    point = _point(3, 3.9)
    for row in point["folds"]:
        row.update(tau_H=math.exp(5), tau_H_at_bound=True, tau_F=1.0)
        row["extra_holdout_F"] = {"F_denovo": dict(row, tau_F=math.exp(5), tau_F_at_bound=True)}
    assert not _tau_at_lower_bound(row, "H")
    assert _tau_at_lower_bound(dict(row, tau_H_at_lower_bound=True), "H")
    assert _tau_at_lower_bound(dict(row, tau_H=math.inf), "H")
    assert _tau_at_lower_bound(dict(row, tau_H=None), "H")
    result = select_cross_fitted_trajectory_optimum([point])
    assert result["extra_holdout_F"]["F_denovo"]["calibration_status"] == "ok"
    assert trainer._winning_snapshot(result, [point], "H") == pytest.approx((3, math.exp(5)))
    point["folds"][1]["extra_holdout_F"] = {}
    assert "extra_holdout_F" not in select_cross_fitted_trajectory_optimum([point])
    receipt = dict(trajectory=[point], calibration_status="ok", extra_holdout_F=result["extra_holdout_F"])
    recovered = recover_upper_bound_miscalibrated_receipt(receipt)
    assert recovered["upper_bound_recovered"] and "extra_holdout_F" not in recovered
    assert "extra_holdout_F" not in rescore_singleton_receipt_on_F(receipt)
    # A custom, higher ceiling leaves a smaller bound pin ineligible.
    refused = dict(receipt, config=dict(log_tau_bounds=[-7, 7]), calibration_status="refused_miscalibrated")
    assert recover_upper_bound_miscalibrated_receipt(refused) == refused
    random_pool = dict(trajectory=[dict(step=1, L_T=4.32)])
    assert recover_upper_bound_miscalibrated_receipt(random_pool) == random_pool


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


def test_f_stop_ignores_h_plateau_and_cluster_ignition():
    points = _plateau((10, 20, 40, 50), h=3.9, f=3.91, train=3.9)
    assert trainer._regime_stop(points, 100, selection_tier="F")
    assert not trainer._regime_stop(points, 100, selection_tier="H")
    for i, point in enumerate(points):
        for row in point["folds"]:
            row.update(L_F_pool_cal=4.1 - i * 0.03, delta_cal_F_pool=0)
    assert trainer._regime_stop(points, 100)
    assert not trainer._regime_stop(points, 100, selection_tier="F")
    for point in points[-2:]:
        for row in point["folds"]:
            row.update(L_F_pool_cal=4.12)
    assert not trainer._regime_stop(points, 100, selection_tier="F")
    for point in points[-2:]:
        for row in point["folds"]:
            row.update(delta_cal_F_pool=0.1)
    assert trainer._regime_stop(points, 100, selection_tier="F")


def test_singleton_rescore_preserves_native_and_legacy_measurements(tmp_path):
    points = [_point(step, 3.0) for step in range(3)]
    for step, point in enumerate(points):
        for fold, row in enumerate(point["folds"]):
            row.update(L_F_pool_cal=3.8 if step == fold else 4.0,
                       L_F_test_cal=4 + fold / 10 if step == fold else 3.6)
    original = dict(config={}, L_H_cal=3.0, L_F_cal=3.9, L_F_cal_se=0.01,
                    screening_trajectory=points, trajectory=points[:1], selected_folds=[{"step": 0}])
    path = tmp_path / "sealed.json"
    write_json_with_sha256(path, original)
    scored = rescore_singleton_receipt_on_F(original)
    assert scored["f_selection_source"] == "retroactive_screening_F"
    assert [r["step"] for r in scored["selected_folds"]] == [0, 1, 2]
    assert scored["L_F_cal"] == pytest.approx(4.1)
    assert scored["L_F_cal_se"] == pytest.approx(0.1 / math.sqrt(3))
    assert (scored["L_F_cal_h_selected"], scored["L_F_cal_se_h_selected"]) == (3.9, 0.01)
    assert trainer.valid_receipt(path) and original == json.loads(path.read_text())
    for native in (dict(selection_tier="F"), dict(config={"selection_tier": "F"}),
                   dict(config={"holdout_H_paths": []}, screening_trajectory=[], trajectory=[])):
        row = dict(original, **native)
        assert rescore_singleton_receipt_on_F(row) == dict(row, f_selection_source="native_F")
    assert rescore_singleton_receipt_on_F(dict(original, screening_trajectory=[]))["f_selection_source"] == "trajectory_F"
    fallback = rescore_singleton_receipt_on_F(dict(original, screening_trajectory=[], trajectory=[]))
    assert fallback["f_selection_source"] == "receipt_fallback" and fallback["L_F_cal"] == 3.9


def test_regime_stop_projects_slow_drift_only_late_in_long_runs():
    def drifting(steps, h_change=0.004, train_change=0.01):
        points = []
        for i, step in enumerate(steps):
            point = _point(step, 3.2 - i * h_change)
            for row in point["folds"]:
                row["L_T_test"] = 3.0 - i * train_change
            points.append(point)
        return points

    # The same drift projects to 0.008 bits/res at 90% and 0.004 bits/res at 95%.
    late = (32_000, 34_000, 36_000, 38_000)
    assert not trainer._regime_stop(drifting((30_000, 32_000, 34_000, 36_000)), 40_000)
    assert trainer._regime_stop(drifting(late), 40_000)
    assert not trainer._regime_stop(drifting(late, train_change=0.025), 40_000)
    assert not trainer._regime_stop(drifting((20_800, 22_100, 23_400, 24_700)), 26_000)
    assert not trainer._regime_stop(drifting((26_000, 28_000, 30_000, 32_000), 0.001, 0.004), 40_000)

    # A newly emerging gain needs a full window, even after the ignition budget.
    points = drifting(late)
    for row in points[-3]["folds"]:
        row["L_F_pool_cal"] = row["L_T_test"]
    assert not trainer._regime_stop(points, 40_000)


def test_rescore_receipt_trajectories(tmp_path, capsys):
    root, output = tmp_path / "receipts", tmp_path / "copies"
    relative = "dense_transformer/ar/p0056k.json"
    path = root / relative
    doc = dict(dataset="tiny", arch="dense_transformer", rung="p0056k", objective="ar", P_total=56256,
               config={"log_tau_bounds": [-2, 2]}, trajectory=[_point(10, 3.0, H_0 + 0.01)], L_H_cal=None)
    doc["trajectory"][0]["folds"][0].update(tau_H=math.exp(2), tau_H_at_bound=True)
    write_json_with_sha256(path, doc)
    write_json_with_sha256(root / "random.json", dict(doc, config={"is_random_pool": True}))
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


def _task(tmp_path, *, learnable=False):
    rng = np.random.default_rng(68)

    def archive(name, n):
        path = tmp_path / f"{name}.npz"
        lengths = np.arange(11, 11 + n, dtype=np.int32)
        tokens = rng.integers(20, size=lengths.sum(), dtype=np.uint8)
        if learnable:
            # A two-token alphabet produces an eligible calibration fit in a short CPU run.
            tokens %= 2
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


@pytest.mark.parametrize("singleton", [True, False])
def test_f_selection_reaches_screening_and_final_evaluation(tmp_path, monkeypatch, singleton):
    task = _task(tmp_path)
    if singleton:
        with np.load(task["train_path"]) as archive:
            updated = dict(archive, cluster_ids=np.arange(12))
        np.savez(task["train_path"], **updated)
        task["holdout_H_paths"] = []
    else:
        task["selection_tier"] = "F"

    def score(model, bundle, *, step, **kwargs):
        return _point(step, 3.0 + step / 10, 4.0 - step / 10)

    monkeypatch.setattr(trainer, "evaluate_milestone_three_tier", score)
    result = trainer.run_capacity_scaling(task)
    assert result["selection_tier"] == "F" and result["config"] == task
    assert [r["step"] for r in result["trajectory"]] == [3]
    assert [r["step"] for r in result["selected_folds"]] == [3] * 3
    assert trainer.run_capacity_scaling(task) == result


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for packed training")
def test_tiny_cuda_task_skips_compile_even_with_legacy_request(tmp_path, monkeypatch):
    task = dict(_task(tmp_path), compile=True, rung="p02p41m", optimizer="adamw")
    task.pop("checkpoint_interval")
    task["schedule"].update(s_min=1, s_max=1, n_milestones=2)
    make_batch = trainer.make_batch
    seen = []

    def observe(*args, **kwargs):
        batch = make_batch(*args, **kwargs)
        seen.append(batch.input_ids.ndim)
        return batch

    monkeypatch.setattr(trainer, "make_batch", observe)
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: pytest.fail("Tiny task requested compilation"))
    result = trainer.run_capacity_scaling(task, device="cuda")
    assert result["steps_completed"] == 1 and result["P_total"] == 2_406_976
    assert set(seen) == {1}


@pytest.mark.parametrize("synthetic", [False, True])
def test_adaptive_schedule_and_resume(tmp_path, monkeypatch, synthetic):
    task = _task(tmp_path, learnable=True)
    counts = count_backbone_parameters(build_backbone(task["arch"], task["rung"]))
    task.update(compile=False, P_total=counts["P_total"])
    task["schedule"].update(s_min=12, s_max=12, n_milestones=10)
    if synthetic:
        task.update(model=dict(dropout=0.1), weight_decay=0.05)
        task["schedule"]["cooldown_frac"] = 0.85
    baseline = trainer.run_capacity_scaling(dict(task, output_path=str(tmp_path / "baseline.json")))
    save = trainer.save_checkpoint

    def interrupt(*args, **state):
        save(*args, **state)
        if state["step"] == 6:
            winners = select_cross_fitted_trajectory_optimum(state["trajectory"])["selected_folds"]
            assert state["snapshots"] and state["snapshots"].keys() == {row["step"] for row in winners}
            assert all(v.dtype == torch.bfloat16 and v.device.type == "cpu"
                       for snapshot in state["snapshots"].values() for v in snapshot.values())
            path = tmp_path / "tiny.pt"
            saved = torch.load(path, weights_only=False)
            progress = saved["progress"]
            assert progress["micro_budget"] == 64
            assert "snapshots" not in progress and set(progress["snapshot_steps"]) == state["snapshots"].keys()
            snapshots = path.with_suffix(".snapshots")
            assert {p.stem for p in snapshots.glob("*.pt")} == set(map(str, progress["snapshot_steps"]))
            if synthetic:
                progress.pop("snapshot_steps")
                progress.pop("batch_world")
                progress.pop("micro_budget")
                progress["snapshots"] = state["snapshots"]
                saved["config"]["compile"] = True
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
    winners = select_cross_fitted_trajectory_optimum(result["screening_trajectory"])["selected_folds"]
    assert [point["step"] for point in result["trajectory"]] == sorted({row["step"] for row in winners})
    assert select_cross_fitted_trajectory_optimum(result["trajectory"])["L_H_cal"] == result["L_H_cal"]
    (tmp_path / "train.npz").unlink()
    assert trainer.run_capacity_scaling(task) == result
    assert trainer.run_capacity_scaling(dict(task, extra_holdout_F_paths={"F_denovo": []})) == result


@pytest.mark.parametrize("winners", [(2, 2, 2), (1, 3, 1), (1, 2, 3), (1, None, 2)])
def test_final_evaluation_scores_distinct_screening_winners(tmp_path, monkeypatch, winners):
    task = _task(tmp_path)
    task.pop("checkpoint_interval")
    calls = []

    def evaluate(model, bundle, *, step, mask_passes=None, **kwargs):
        if mask_passes is None:
            calls.append(step)
        else:
            assert mask_passes == (0,)
        point = _point(step, 3.5)
        for row, winner in zip(point["folds"], winners, strict=True):
            row["tau_H_at_bound"] = winner is None
            if step == winner:
                row["L_H_pool_cal"] = 3.0
            row["L_H_test_cal"] = step + (0.125 if mask_passes is None else 0.0)
        return point

    monkeypatch.setattr(trainer, "evaluate_milestone_three_tier", evaluate)
    monkeypatch.setattr(trainer, "save_checkpoint", lambda *a, **kw: pytest.fail("Unexpected milestone write"))
    result = trainer.run_capacity_scaling(task)
    expected = [] if None in winners else sorted(set(winners))
    assert calls == expected == [point["step"] for point in result["trajectory"]]
    metrics = select_cross_fitted_trajectory_optimum(result["trajectory"])
    assert {key: result[key] for key in metrics} == metrics
    if expected:
        assert result["calibration_status"] == "ok"
        assert [r["step"] for r in result["selected_folds"]] == list(winners)
        assert result["L_H_cal"] == np.mean([step + 0.125 for step in winners])
    else:
        assert result["calibration_status"] == "refused_miscalibrated"
        assert not result["selected_folds"] and result["L_H_cal"] is None


def test_timed_checkpoint_keeps_candidates_and_resumes_between_milestones(tmp_path, monkeypatch):
    task = _task(tmp_path)
    task.pop("checkpoint_interval")
    task["schedule"].update(s_min=5, s_max=5, n_milestones=2)
    save = trainer.save_checkpoint
    times = iter([0, 899, 900])
    # A previous crash published candidate weights before committing its checkpoint.
    orphan = tmp_path / "tiny.snapshots" / "1.pt"
    orphan.parent.mkdir()
    torch.save({"stale": torch.zeros(1)}, orphan)
    monkeypatch.setattr(
        trainer, "evaluate_milestone_three_tier", lambda model, bundle, *, step, **kw: _point(step, 3.0)
    )

    def preempt(*args, **state):
        assert state["step"] == 2 and set(state["snapshots"]) == {1}
        save(*args, **state)
        raise InterruptedError

    with monkeypatch.context() as ctx:
        ctx.setattr(trainer, "time", SimpleNamespace(monotonic=lambda: next(times)))
        ctx.setattr(trainer, "save_checkpoint", preempt)
        with pytest.raises(InterruptedError):
            trainer.run_capacity_scaling(task)
    checkpoint = tmp_path / "tiny.pt"
    progress = torch.load(checkpoint, weights_only=False)["progress"]
    assert progress["snapshot_steps"] == [1] and progress["micro_budget"] == 64
    assert "stale" not in torch.load(orphan, weights_only=True)
    result = trainer.run_capacity_scaling(task)
    assert result["screening_trajectory"][0] == progress["trajectory"][0]
    assert result["steps_completed"] == 5 and not checkpoint.exists()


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
    restored = trainer.load_checkpoint(path, model, optimizer, dict(task, gpus_per_task=1, priority=0))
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


def test_large_memory_caps_and_eval_batches(tmp_path, monkeypatch):
    props = SimpleNamespace(total_memory=75 * 1024**3)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    cuda = torch.device("cuda")
    for width, cap in ((512, 131072), (768, 65536), (1024, 32768)):
        assert trainer._micro_batch_tokens(262144, 1, width, cuda) == cap
        assert trainer._micro_batch_tokens(262144, 1, width, torch.device("cpu")) == cap // 2
        assert trainer._micro_batch_tokens(8192, 2, width, cuda) == 4096
    props.total_memory -= 1
    assert trainer._micro_batch_tokens(262144, 1, 512, cuda) == 65536

    task = _task(tmp_path)
    observed = []

    def evaluate(model, bundle, *, step, batch_tokens, **kwargs):
        observed.append(batch_tokens)
        return _point(step, 3.0)

    monkeypatch.setattr(trainer, "_batch_scale", lambda device: 1 if device is None else 2)
    monkeypatch.setattr(trainer, "evaluate_milestone_three_tier", evaluate)
    result = trainer.run_capacity_scaling(task)
    assert observed == [128] * 4 and result["schedule"]["B_tok"] == 64


@pytest.mark.parametrize("source_cap,destination_cap", [(16, 32), (32, 16), (32, 32)])
def test_changed_device_cap_preserves_epoch_cursor(tmp_path, monkeypatch, source_cap, destination_cap):
    task = _task(tmp_path)
    save = trainer.save_checkpoint
    cap = source_cap

    def preempt(*args, **state):
        save(*args, **state)
        assert state["cursor"] == 1 and state["micro_budget"] == source_cap
        raise InterruptedError

    monkeypatch.setattr(
        trainer, "_micro_batch_tokens", lambda budget, world, d_model, device=None: 16 if device is None else cap
    )
    with monkeypatch.context() as ctx:
        ctx.setattr(trainer, "save_checkpoint", preempt)
        with pytest.raises(InterruptedError):
            trainer.run_capacity_scaling(task)
    cap = destination_cap
    seen = []
    batches = trainer._training_batches

    def track(split, plans, objective, *, packed, merge_limit):
        seen.append((torch.cat([plan.indices for plan in plans]), merge_limit))
        return batches(split, plans, objective, packed=packed, merge_limit=merge_limit)

    monkeypatch.setattr(trainer, "_training_batches", track)
    trainer.run_capacity_scaling(task)
    expected = trainer._updates(load_archive(task["train_path"]), 64, 1, seed=0, max_micro_tokens=16)
    assert torch.equal(seen[0][0], torch.cat([plan.indices for plan in expected[1]]))
    assert seen[0][1] == (32 if min(source_cap, destination_cap) == 32 else 0)


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
@pytest.mark.parametrize("packed", [True, False])
def test_coalescing_preserves_optimizer_groups_and_sampled_sites(objective, packed):
    # Each plan scores two MLM sites. Redrawing over 32 merged tokens would score five.
    lengths = torch.tensor([15, 15, 16, 16] if packed else [16] * 4)
    offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
    ids = np.arange(len(lengths))
    tokens = (torch.arange(offsets[-1]) % 20).byte()
    split = SequenceSplit(tokens, offsets, lengths, ids, ids, tokens)
    groups = trainer._updates(split, 32, 1, seed=0, max_micro_tokens=16)
    assert len(groups) == 2
    for group in groups:
        def batches(limit):
            torch.manual_seed(13)
            return list(trainer._training_batches(split, group, objective, packed=packed, merge_limit=limit))

        (a, first), (b, last) = batches(0)
        assert not first and last
        (merged, last), = batches(32)
        assert last
        for name in ("input_ids", "targets", "struct_3di"):
            assert torch.equal(getattr(merged, name), torch.cat([getattr(a, name), getattr(b, name)]))
        assert torch.equal(merged.loss_indices, torch.cat([a.loss_indices, b.loss_indices + a.targets.numel()]))
        assert len(merged.loss_indices) == sum(plan.training_sites(objective) for plan in group)
        if packed:
            assert merged.packed.cu_seqlens.tolist() == [0, a.targets.numel(), merged.targets.numel()]
            assert torch.equal(merged.packed.positions, torch.cat([a.packed.positions, b.packed.positions]))
        else:
            assert torch.equal(merged.valid_mask, torch.cat([a.valid_mask, b.valid_mask]))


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
    task = _task(tmp_path, learnable=True)
    task["schedule"].update(s_min=12, s_max=12, n_milestones=10)
    def fail(*args):
        raise OSError("write failed")
    with monkeypatch.context() as ctx:
        ctx.setattr(trainer, "write_json_with_sha256", fail)
        with pytest.raises(OSError, match="write failed"):
            trainer.run_capacity_scaling(task)
    path = tmp_path / "tiny.pt"
    state = torch.load(path, weights_only=False)["progress"]
    winners = select_cross_fitted_trajectory_optimum(state["trajectory"])["selected_folds"]
    assert state["snapshot_steps"] == sorted({row["step"] for row in winners}) != []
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

def test_snapshots_cover_only_fold_optima():
    model = torch.nn.Linear(2, 2)
    snapshots, points = {}, []
    for step in range(1, 10):
        point = _point(step, 3.4)
        for i, row in enumerate(point["folds"]):
            row["L_H_pool_cal"] = 3 + abs(step - (i + 1)) * 0.01
            row["L_H_test_cal"] = 0 if step == 8 else 4
        points.append(point)
        trainer._retain_candidates(model, points, snapshots)
        assert len(snapshots) <= 3
    assert set(snapshots) == {1, 2, 3}


def test_checkpoint_selection_tier_is_part_of_snapshot_identity(tmp_path):
    model = build_backbone("dense_transformer", "p0056k", "mlm_15")
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "legacy.pt"
    config = dict(arch="dense_transformer", objective="mlm_15")
    trainer.save_checkpoint(path, model, optimizer, config, step=5)
    assert trainer.load_checkpoint(path, model, optimizer, dict(config, selection_tier="H"))["step"] == 5
    resumed = dict(config, extra_holdout_F_paths={"F_denovo": ["a", "b", "c"]})
    assert trainer.load_checkpoint(path, model, optimizer, resumed)["step"] == 5
    with pytest.raises(ValueError, match="Checkpoint selection_tier mismatch: legacy H-selected checkpoint "
                                        "cannot be resumed under F-selection"):
        trainer.load_checkpoint(path, model, optimizer, dict(config, selection_tier="F"))
    trainer.save_checkpoint(path, model, optimizer, dict(config, selection_tier="F"), step=7)
    with pytest.raises(ValueError, match="F-selected checkpoint cannot be resumed under H-selection"):
        trainer.load_checkpoint(path, model, optimizer, config)


def test_resume_requires_each_eligible_fold_snapshot_under_custom_bounds(tmp_path, monkeypatch):
    task = dict(_task(tmp_path), log_tau_bounds=[-2, 2])
    save = trainer.save_checkpoint

    def score(model, bundle, *, step, **kwargs):
        point = _point(step, 3.8)
        point["folds"][0].update(tau_H=math.exp(2), tau_H_at_bound=True)
        for row in point["folds"][1:]:
            row["tau_H_at_lower_bound"] = True
        return point

    def interrupt(path, model, optimizer, config, **state):
        assert set(state.pop("snapshots")) == {1}
        save(path, model, optimizer, config, **state)
        raise InterruptedError

    with monkeypatch.context() as ctx:
        ctx.setattr(trainer, "evaluate_milestone_three_tier", score)
        ctx.setattr(trainer, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            trainer.run_capacity_scaling(task)
    with pytest.raises(ValueError, match="Checkpoint missing retained snapshot for eligible winning step; restart run cleanly"):
        trainer.run_capacity_scaling(task)


def test_extra_panels_are_additive_for_checkpoints_and_completed_receipts(tmp_path):
    output = tmp_path / "receipt.json"
    checkpoint = tmp_path / "run.pt"
    saved = {"F_pairwise_isolated": ["a", "b", "c"], "F_len_matched": ["d", "e", "f"]}
    config = dict(output_path=str(output), extra_holdout_F_paths=saved)
    receipt = dict(config=config)
    write_json_with_sha256(output, receipt)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    trainer.save_checkpoint(checkpoint, model, optimizer, config, step=5)
    new = dict(saved, F_pairwise_isolated=["./a", "b", "c"], F_denovo=["g", "h", "i"])
    requested = dict(config, extra_holdout_F_paths=new)
    assert trainer.load_checkpoint(checkpoint, model, optimizer, requested)["step"] == 5
    assert trainer.run_capacity_scaling(requested) == receipt
    for panels in ({"F_pairwise_isolated": saved["F_pairwise_isolated"]},
                   dict(new, F_len_matched=["d", "f", "e"])):
        requested = dict(config, extra_holdout_F_paths=panels)
        with pytest.raises(ValueError, match="Checkpoint config"):
            trainer.load_checkpoint(checkpoint, model, optimizer, requested)
        with pytest.raises(ValueError, match="Completed receipt config"):
            trainer.run_capacity_scaling(requested)
