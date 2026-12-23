"""Synthetic recovery, refusal gates, manifest integrity and lease ownership."""

import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.capacity_scaling import analyze_capacity_scaling, run_spot_queue
from scripts.capacity_scaling.analyze_capacity_scaling import analyze, write_summaries
from scripts.capacity_scaling.run_spot_queue import acquire_lease, run_queue
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS
from src.infosd.capacity_scaling.data import H_0
from src.infosd.capacity_scaling.scaling_law import (
    aggregate_multiseed_rungs,
    estimate_saturation_scale,
    evaluate_regret_bracket,
    fit_clustered_scaling_law,
    fit_passive_scaling_law,
    predict_blind_p_sat,
    saturation_curve,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import write_json_with_sha256


def _ladder(tau=0.6, noise=0.0005):
    p = np.geomspace(55000, 218000000, 13)
    y = 3 + 0.12 * tau * np.logaddexp(0, (math.log(3e6) - np.log(p)) / tau)
    y += np.random.default_rng(10).normal(0, noise, 13)
    return [
        dict(P_total=float(t), n_layers=4, calibration_status="ok", L_H_cal=float(v), L_F_cal=4, SE_3=noise)
        for t, v in zip(p, y)
    ]


def test_saturation_and_regret(tmp_path):
    rows = _ladder()
    result = estimate_saturation_scale(rows, bootstrap_draws=40)
    assert result["status"] == "ok"
    expected = 3e6
    assert result["P_sat"] == pytest.approx(expected, rel=0.07)
    assert result["P_knee"] == result["P_sat"]
    assert result["turning_bracket"][0] < expected < result["turning_bracket"][1]
    assert result["ci_lo"] < result["P_sat"] < result["ci_hi"]
    assert result["isotonic_consistent"] and result["se_ln_p_sat"] > 0
    bracket = evaluate_regret_bracket(rows, expected)
    assert [r["c"] for r in bracket] == [0.25, 0.5, 1.0, 2.0]
    interpolated = np.interp(math.log(expected), np.log(result["P_total"]), [r["L_H_cal"] for r in rows])
    assert bracket[2]["regret"] == pytest.approx(interpolated - result["L_inf"])
    receipts = [
        dict(
            r,
            dataset=dataset,
            arch="gated_conv",
            objective="ar",
            D=1000,
            cluster_counts=[4] * 4,
            config={"role": role},
        )
        for dataset, role in (
            ("m64_16m", "blind"),
            ("m1024_16m", "blind"),
            ("uniform", "passive"),
            ("deep", "diagnostic"),
            ("conditioned", "secondary"),
        )
        for r in rows
    ]
    summary = analyze(receipts, bootstrap_draws=25)
    assert {r["dataset"] for r in summary["blind"]} == {"m64_16m", "m1024_16m", "uniform"}
    assert all(r["P_hat"] is None for r in summary["blind"])
    # Translate the same ladder along log P according to a known clustered law.
    for m, n in ((4, 1), (4, 2), (4, 8), (4, 32), (16, 32), (64, 32)):
        scale = 1 + 0.1 * (m * math.log(n) / (math.log(n) + 1.5)) ** 0.9
        receipts.extend(
            dict(
                r,
                dataset=f"cal_{m}_{n}",
                D=1_000_000,
                cluster_counts=[n] * m,
                P_total=r["P_total"] * scale,
                config={"role": "calibration"},
            )
            for r in receipts[:len(rows)]
        )
    summary = analyze(receipts, bootstrap_draws=25)
    scored = [r for r in summary["blind"] if r["saturation_form"] == "logarithmic"]
    assert len(scored) == 3 and all(r["P_hat"] > 0 and r["bracket"] for r in scored)
    assert all(r["observed_ladder"]["r2"] > 0.99 for r in scored)
    assert set(summary["continuous"][0]) >= {"clustered_hill", "token_1d"}
    write_summaries(summary, tmp_path)
    assert valid_receipt(tmp_path / "summary.json") and valid_receipt(tmp_path / "saturation.csv")


def test_mid_wave_directory_analysis(tmp_path):
    root = tmp_path / "results/capacity_scaling"
    manifest = dict(wave="coarse_anchor", tasks=[])
    write_json_with_sha256(root / "manifests/coarse_anchor.json", manifest)
    rungs = {"dense_transformer": 3, "sparse_moe": 2, "gated_conv": 2}
    for arch, count in rungs.items():
        for rung, row in zip(LADDER_RUNGS, _ladder()[:count]):
            receipt = dict(
                row,
                dataset="inter_cluster_M4",
                arch=arch,
                objective="ar",
                rung=rung,
                D=1000,
                cluster_counts=[32] * 4,
                config={"role": "calibration"},
            )
            write_json_with_sha256(root / f"inter_cluster_M4/{arch}/ar/{rung}.json", receipt)
    (root / "inter_cluster_M4/gated_conv/ar/.p0217k.tmp.json").write_text("{")
    (root / ".rsync").mkdir()
    (root / ".rsync/p0217k.json").write_text("{")

    def run(*args):
        command = [sys.executable, "-B", analyze_capacity_scaling.__file__, "--bootstrap-draws", "10", *args]
        return subprocess.run([str(a) for a in command], cwd=tmp_path, capture_output=True, text=True)

    # Outputs inside the default receipt root must not disturb the later runs.
    outputs = {
        root / "analysis/summary.json": ("--output-dir", root / "analysis"),
        root / "summary.json": ("--output-json", root / "summary.json"),
        root / "alias.json": ("--output", root / "alias.json"),
        root / "suffix.json": ("--output-dir", root / "suffix.json"),
    }
    for path, args in outputs.items():
        result = run(*args)
        assert result.returncode == 0, result.stderr
        assert valid_receipt(path)
        summary = json.loads(path.read_text())
        assert {r["arch"] for r in summary["saturation"]} == set(rungs)
        assert {r["status"] for r in summary["saturation"]} == {"refused_insufficient_rungs"}
        assert {r["status"] for r in summary["fits"]} == {"refused_insufficient_data"}
    assert valid_receipt(root / "analysis/saturation.csv")
    assert run().returncode == 2

    result = run("--receipts", root / "manifests", "--output-json", tmp_path / "empty.json")
    assert result.returncode != 0 and "No run receipts found" in result.stderr
    malformed = root / "inter_cluster_M4/gated_conv/ar/p0432k.json"
    write_json_with_sha256(malformed, receipt)
    Path(f"{malformed}.sha256").unlink()
    result = run("--output-json", tmp_path / "unsealed.json")
    assert result.returncode != 0 and f"Receipt checksum mismatch: {malformed.relative_to(tmp_path)}" in result.stderr
    assert not list(tmp_path.glob("*.json"))


def test_scan_skips_metadata_before_checksum_verification(tmp_path):
    receipt = dict(dataset="tiny", P_total=56256, arch="dense_transformer", objective="ar", rung="p0056k")
    path = tmp_path / "p0056k.json"
    write_json_with_sha256(path, receipt)
    for filename in ("staging_inputs.json", "staged_datasets.json", "summary.json", "external_sota.json"):
        metadata = tmp_path / filename
        metadata.write_text(json.dumps({"config": {}, "arch": "dense_transformer"}))
    (tmp_path / "splits.json").write_text("[]")
    assert analyze_capacity_scaling.load_receipts([tmp_path]) == [receipt]
    assert not analyze_capacity_scaling.has_new_receipts(tmp_path, path.stat().st_mtime_ns)
    assert analyze_capacity_scaling.has_new_receipts(tmp_path, 0)
    with pytest.raises(ValueError, match="checksum mismatch"):
        analyze_capacity_scaling.load_receipts([metadata])


def test_scan_waits_once_for_late_sidecar(tmp_path, monkeypatch):
    path = tmp_path / "p0056k.json"
    receipt = dict(dataset="tiny", P_total=56256, arch="dense_transformer", objective="ar", rung=path.stem)
    write_json_with_sha256(path, receipt)
    sidecar = Path(f"{path}.sha256")
    content = sidecar.read_text()
    sidecar.unlink()
    delays = []

    def deliver_sidecar(seconds):
        delays.append(seconds)
        sidecar.write_text(content)

    monkeypatch.setattr(analyze_capacity_scaling.time, "sleep", deliver_sidecar)
    assert analyze_capacity_scaling.load_receipts([tmp_path]) == [receipt]
    assert delays == [0.05]


def test_saturation_after_precise_overcapacity_rebound():
    rows = _ladder(noise=0)
    rows[-3]["SE_3"] = 0.005
    for row in rows[-2:]:
        row["L_H_cal"] += 0.17
    fit = estimate_saturation_scale(rows, bootstrap_draws=40)
    expected = 3e6
    assert fit["status"] == "ok"
    assert fit["P_sat"] == pytest.approx(expected, rel=0.1)
    assert fit["L_inf"] == pytest.approx(3, abs=0.003)
    assert fit["regret"][-1] > 0.16


def test_global_ladder_uses_paired_f_folds_and_f_optimum():
    rows = []
    for i, rung in enumerate(_ladder(noise=0)):
        f = rung["L_H_cal"] + (0.12 if i >= 11 else 0)
        folds = [dict(L_F_test_cal=f + offset) for offset in (-0.1, 0, 0.1)]
        rows.append(dict(P_total=rung["P_total"], L_H_cal=H_0, L_F_cal=f,
                         cluster_counts={"1": 4096}, selected_folds=folds))
    fit = estimate_saturation_scale(rows, bootstrap_draws=25, loss_key="L_F_cal")
    assert fit["status"] == "ok" and fit["P_sat"] == pytest.approx(3e6, rel=0.05)
    assert fit["L_F_cal_hat"] == fit["predictions"]
    assert fit["delta_h_global_max"] == pytest.approx(H_0 - rows[10]["L_F_cal"])
    assert fit["delta_h_reuse_max"] is fit["delta_h_cluster_at_max"] is fit["rho_cluster"] is None
    assert fit["P_opt_low"] <= rows[10]["P_total"] <= fit["P_opt_high"] < rows[11]["P_total"]
    assert fit["regret"][-1] > 0.11
    assert estimate_saturation_scale(rows[:7], loss_key="L_F_cal")["L_F_cal_hat"] is None
    with pytest.raises(ValueError, match="loss_key"):
        estimate_saturation_scale(rows, loss_key="L_T")


def test_global_ladder_aggregates_seed_errors_and_aligns_partial_rungs_independently():
    offsets = [-0.03, 0.01, 0.02]
    errors = [0.001, 0.002, 0.003]
    ladder = _ladder(noise=0)
    rows = [
        dict(P_total=r["P_total"], seed=s, L_H_cal=4.1 + 0.1 * s, SE_3=0.02,
             L_F_cal=r["L_H_cal"] + offsets[s], L_F_cal_se=errors[s])
        for i, r in enumerate(ladder) for s in range(3 if i < 5 else 1)
    ]
    merged = aggregate_multiseed_rungs(rows, loss_key="L_F_cal")
    assert [r["L_F_cal"] for r in merged] == pytest.approx([r["L_H_cal"] for r in ladder])
    assert merged[-1]["SE_3_F"] == errors[0]
    h_rows = aggregate_multiseed_rungs(rows)
    assert [r["L_H_cal"] for r in h_rows] == pytest.approx([4.2] * len(ladder))
    assert h_rows[-1]["L_F_cal"] == rows[-1]["L_F_cal"]
    for rung in (merged[0], h_rows[0]):
        assert rung["L_F_cal_se"] == pytest.approx(np.mean(errors))
        assert rung["SEM_F"] == pytest.approx(np.std(offsets, ddof=1) / math.sqrt(3))
        assert rung["SE_3_F"] == pytest.approx(math.sqrt((np.var(offsets, ddof=1) + np.mean(np.square(errors))) / 3))
    fit = estimate_saturation_scale(rows, bootstrap_draws=0, loss_key="L_F_cal")
    assert fit["status"] == "ok" and fit["P_sat"] == pytest.approx(3e6, rel=0.05)
    assert fit == estimate_saturation_scale(merged, bootstrap_draws=0, loss_key="L_F_cal")
    assert estimate_saturation_scale(rows, bootstrap_draws=0)["status"] == "saturated_below_grid"


def test_global_ladder_error_priority_and_f_only_receipts():
    keys = ("SE_3_F", "L_F_cal_se", "SE_3", "SE")
    fits = []
    for i, key in enumerate(keys):
        errors = {key: 0.0005, **dict.fromkeys(keys[i+1:], -1)}
        rows = [dict(P_total=r["P_total"], L_F_cal=r["L_H_cal"], **errors) for r in _ladder()]
        fits.append(estimate_saturation_scale(rows, bootstrap_draws=0, loss_key="L_F_cal"))
    assert fits[0]["status"] == "ok" and all(fit == fits[0] for fit in fits)


def test_normalized_saturation_and_analytical_crossings_with_mixed_seeds():
    knee, w = 7e7, 0.3

    def loss(p):
        return saturation_curve(p, P_star=knee, w=w, P_min=5e4, L_0=4.1, L_inf=3.5)

    rows = []
    for p in np.geomspace(5e4, 5e8, 18):
        small = p < 1e6
        for seed in range(3 if small or p > 1e8 else 1):
            rows.append(dict(P_total=p, seed=seed, L_H_cal=loss(p), SE_3=0.001 if small else 0.01))
    fit = estimate_saturation_scale(rows, bootstrap_draws=25)
    assert fit["status"] == "ok"
    assert fit["P_sat"] == pytest.approx(knee, rel=1e-4)
    assert {"P_offset", "b"}.isdisjoint(fit)
    assert fit["x_0"] == pytest.approx(math.log(knee))
    assert fit["tau_s"] == pytest.approx(w)
    assert fit["predictions"] == pytest.approx(loss(fit["P_total"]))
    assert fit["L_0"] == pytest.approx(loss(rows[0]["P_total"]))
    assert fit["turning_bracket"][0] < fit["P_iso_0.01"] < fit["turning_bracket"][1]
    for eps in (0.005, 0.01, 0.015, 0.02):
        assert loss(fit[f"P_sat_{eps}"]) == pytest.approx(3.5 + eps)
    p = fit["P_slope"]
    assert (loss(p * math.exp(-1e-4)) - loss(p * math.exp(1e-4))) / 2e-4 == pytest.approx(0.015)


@pytest.mark.parametrize("counts", ([1] * 16, {"1": 16}))
def test_singleton_drift_does_not_imply_unresolved_cluster_demand(counts):
    rows = [dict(P_total=p, cluster_counts=counts, seed=seed, SE_3=0.002,
                 L_H_cal=math.log2(20) - 0.005 - 0.006 * math.log(p / 5e4),
                 L_F_cal=math.log2(20) - 0.02)
            for p in np.geomspace(5e4, 4e8, 16) for seed in (0, 1)]
    fit = estimate_saturation_scale(rows, bootstrap_draws=0)
    assert fit["status"] == "refused_no_signal"
    assert fit["P_sat_lower_bound"] is None
    # An independently resolved global loss improvement can still locate P_0.
    global_rows = [dict(r, cluster_counts=counts, L_F_cal=r["L_H_cal"]) for r in _ladder()]
    assert estimate_saturation_scale(global_rows, bootstrap_draws=0)["status"] == "ok"


def test_tiny_corpus_drift_with_a_flat_last_doubling():
    p = np.geomspace(5e4, 4e8, 16)
    loss = saturation_curve(p, P_star=1e5, P_min=p[0], w=0.5, L_0=3.95, L_inf=3.8)
    loss -= 0.027 * np.maximum(np.log(p / 8e4), 0)
    loss[-2:] = loss[-3]
    rows = [dict(P_total=t, D=80000, SE_3=0.05, L_H_cal=y) for t, y in zip(p, loss)]
    fit = estimate_saturation_scale(rows, bootstrap_draws=40)
    assert fit["status"] == "ok" and fit["P_sat"] == pytest.approx(1e5, rel=0.1)
    assert fit["overcapacity_drift"] == pytest.approx(0.027, rel=0.2)


def test_saturation_refusals():
    rows = _ladder()
    flat = [dict(r, L_H_cal=math.log2(20)) for r in rows]
    assert estimate_saturation_scale(flat)["status"] == "refused_no_signal"
    rising = [dict(r, L_H_cal=4 - 0.03 * i) for i, r in enumerate(rows)]
    result = estimate_saturation_scale(rising)
    assert result["status"] == "refused_unsaturated" and result["P_sat"] is None
    assert result["P_sat_lower_bound"] == rows[-1]["P_total"]
    sharp_elbow = estimate_saturation_scale(_ladder(0.04, 0), bootstrap_draws=40)
    assert sharp_elbow["status"] == "ok"
    # A sub-resolution elbow is localized to within a quarter of a grid step.
    resolution = np.median(np.diff(np.log(sharp_elbow["P_total"]))) / 4
    assert sharp_elbow["tau_s"] >= resolution
    assert abs(math.log(sharp_elbow["P_sat"] / 3e6)) < resolution
    wobbly = _ladder(0.5, 0.0005)
    wobbly[-3]["L_H_cal"] += 0.06
    wobbly[-1]["L_H_cal"] += 0.025
    assert estimate_saturation_scale(wobbly, bootstrap_draws=40)["status"] == "ok"
    steep_pinned = [
        dict(r, L_H_cal=3.0 + 6.0 * 0.4 * math.log1p(math.exp((math.log(3e6) - math.log(r["P_total"])) / 0.4)))
        for r in rows
    ]
    pinned = estimate_saturation_scale(steep_pinned)
    assert pinned["status"] == "refused_bound_pinned"
    assert all(pinned[k] is None for k in ("P_sat", "P_slope", "L_inf", "predictions", "P_sat_0.01"))
    rows[0]["n_layers"] = 3
    rows[1]["calibration_status"] = "refused_miscalibrated"
    assert estimate_saturation_scale(rows[:8])["status"] == "refused_insufficient_rungs"
    censored = estimate_saturation_scale([dict(r, SE_3=0.1) for r in _ladder()], bootstrap_draws=20)
    assert censored["status"] == "ok" and censored["P_sat"] == pytest.approx(3e6, rel=0.05)


@pytest.mark.parametrize("form", ["hill", "logarithmic"])
def test_clustered_law(form):
    def capacity(m, n, alpha=1.0):
        s = (
            (n - 1) ** 1.2 / ((n - 1) ** 1.2 + 7**1.2)
            if form == "hill"
            else math.log(n) / (math.log(n) + 1.5)
        )
        return 1e5 + 2e4 * (m * s) ** alpha

    items = [
        dict(cluster_counts=[n] * m, P_sat=capacity(m, n), se_ln_p_sat=0.01)
        for m, n in [(m, 32) for m in (4, 8, 16, 32, 64, 128, 256)]
        + [(64, n) for n in (1, 2, 4, 8, 16, 64, 128)]
    ]
    items.append(dict(cluster_counts=[16] * 64, P_sat=1e8, se_ln_p_sat=20.0))
    fit = fit_clustered_scaling_law(items, form)
    assert fit["status"] == "ok"
    assert fit["alpha"] == pytest.approx(1.0, abs=0.001)
    deep = predict_blind_p_sat(fit, [1024] * 64)
    shallow = predict_blind_p_sat(fit, [32] * 1024)
    assert shallow > deep
    assert shallow == pytest.approx(capacity(1024, 32), rel=0.005)
    assert deep == pytest.approx(capacity(64, 1024), rel=0.005)
    def constrained_scale(counts):
        # Keep the Hill curve identifiable as the breadth exponent hits its lower bound.
        m, n = len(counts), counts[0]
        if form == "logarithmic":
            return 1e6 / m
        t = ((n - 1) * m**0.985)**1.2
        return 1e5 + 2e5 * (m * t / (t + 600**1.2))**0.015

    pinned = fit_clustered_scaling_law(
        [dict(item, P_sat=constrained_scale(item["cluster_counts"])) for item in items], form
    )
    assert pinned["status"] == "refused_bound_pinned"
    # A constrained diagnostic curve can still be drawn, but cannot drive extrapolation.
    assert pinned["parameters"] and len(pinned["predictions"]) == len(items)
    assert predict_blind_p_sat(pinned, [5]) is None
    superlinear = [
        dict(item, P_sat=capacity(len(item["cluster_counts"]), item["cluster_counts"][0], alpha=1.4))
        for item in items
    ]
    ceiling = fit_clustered_scaling_law(superlinear, form)
    assert ceiling["status"] == "ok" and ceiling["alpha_at_upper_bound"]
    assert ceiling["alpha"] == pytest.approx(1) and ceiling["alpha_ci95"][1] == 1
    assert predict_blind_p_sat(ceiling, [32] * 256) == pytest.approx(ceiling["predictions"][6])


def test_passive_law():
    items = [dict(D=d, P_sat=1e5 + 400 * d**0.5, se_ln_p_sat=0.01) for d in (4e5, 2e6, 16e6, 56e6)]
    fit = fit_passive_scaling_law(items)
    assert fit["status"] == "ok"
    assert fit["beta"] == pytest.approx(0.5)
    superlinear = [dict(item, P_sat=1e5 + 0.01 * item["D"] ** 1.4) for item in items]
    # With beta fixed at its physical ceiling these extreme data also lose the intercept.
    assert fit_passive_scaling_law(superlinear)["status"] == "refused_unidentified"
    extensive = [dict(item, P_sat=2e5 + 0.01 * item["D"] ** 1.1) for item in items]
    fit = fit_passive_scaling_law(extensive)
    assert fit["status"] == "ok" and fit["beta"] == pytest.approx(1.0)
    assert fit["uncertainty"]["beta"]["ci95"][1] == 1


def test_lease_replacement_and_completed_skip(tmp_path):
    path = tmp_path / "task.lease"
    old = acquire_lease(path, 300)
    assert old and acquire_lease(path, 300) is None
    expired = time.time() - 600
    os.utime(path, (expired, expired))
    new = acquire_lease(path, 300)
    assert new is not None
    old.release()
    assert path.exists()
    new.release()
    assert not path.exists()
    receipt = tmp_path / "receipt.json"
    write_json_with_sha256(receipt, {"complete": True})
    tasks = [{"output_path": str(receipt)}, {"output_path": "next"}]
    assert run_queue(tasks, ["0"], dry_run=True) == ["next"]
    receipt.write_text("{}")
    assert run_queue(tasks, ["0"], dry_run=True, max_tasks=1) == [str(receipt)]


def test_lease_heartbeat_keeps_owner_past_original_expiry(tmp_path):
    path = tmp_path / "long-task.lease"
    stale = 0.3
    lease = acquire_lease(path, stale)
    try:
        token = path.read_text()
        first = path.stat().st_mtime
        deadline = time.monotonic() + 5
        while path.stat().st_mtime <= first + stale and time.monotonic() < deadline:
            time.sleep(0.02)
        assert path.stat().st_mtime > first + stale
        assert acquire_lease(path, stale) is None
        assert path.read_text() == token
    finally:
        lease.release()


def test_queue_waits_for_peer_receipt(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    path = tmp_path / "peer.json"
    tasks = [dict(output_path=str(path))]
    lease = acquire_lease(f"{path}.lease", 30)
    delays = []

    class Stop:
        def is_set(self):
            return False

        def wait(self, seconds):
            delays.append(seconds)
            write_json_with_sha256(path, {"complete": True})
    try:
        assert run_queue(tasks, ["0"]) == []
        assert not delays
        assert run_queue(tasks, ["0"], wait_for_peers=True, stale_lease_sec=30, stopped=Stop()) == []
        assert delays == [3.0]
    finally:
        lease.release()


def _queue_worker(task, devices, slot):
    if task["name"] == "failed":
        raise SystemExit(7)
    if task["name"] == "missing":
        return
    if task["name"] == "sibling":
        assert task["queued_started"].wait(60)
    else:
        task["queued_started"].set()
    write_json_with_sha256(task["output_path"], {"complete": True})


@pytest.mark.parametrize("count", [2, 4])
def test_queue_reserves_devices_for_higher_priority_group(tmp_path, monkeypatch, count):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(run_spot_queue, "_worker", _queue_worker)
    queued_started = mp.get_context("spawn").Event()
    tasks = [
        dict(
            name=name,
            output_path=str(tmp_path / f"{name}.json"),
            queued_started=queued_started,
            gpus_per_task=size,
        )
        for name, size in (("first", 1), ("group", count), ("queued", 1))
    ]
    launched = run_queue(tasks, list(map(str, range(count))))
    assert [Path(path).stem for path in launched] == ["first", "group", "queued"]


def test_leased_group_does_not_reserve_local_devices(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(run_spot_queue, "_worker", _queue_worker)
    started = mp.get_context("spawn").Event()
    tasks = [dict(name=name, output_path=str(tmp_path / f"{name}.json"), queued_started=started,
                  gpus_per_task=size) for name, size in (("sibling", 1), ("group", 2), ("queued", 1))]
    lease = acquire_lease(f"{tasks[1]['output_path']}.lease", 30)
    try:
        launched = run_queue(tasks, ["0", "1"], stale_lease_sec=30)
        assert [Path(path).stem for path in launched] == ["sibling", "queued"]
    finally:
        lease.release()


def test_healthy_devices_respects_visibility_order_and_uuids(monkeypatch):
    report = "0, GPU-aaa, 80000\n2, GPU-bbb, 13000\n4, GPU-ccc, 81000\n"

    def query(command, **kwargs):
        assert "--query-gpu=index,uuid,memory.free" in command
        return report

    monkeypatch.setattr(run_spot_queue.subprocess, "check_output", query)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,GPU-ccc,0")
    assert run_spot_queue.healthy_devices(["0", "1"]) == ["GPU-ccc"]
    assert run_spot_queue.healthy_devices(["2", "1", "0"]) == ["0", "GPU-ccc"]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert run_spot_queue.healthy_devices(["4", "2"]) == ["4"]


def _manifest_worker(task, devices, slot):
    write_json_with_sha256(task["output_path"], {"complete": True})


def test_standalone_manifest_runs_active_then_frozen(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(run_spot_queue, "_worker", _manifest_worker)
    anchor, curated = (str(tmp_path / f"{name}.json") for name in ("anchor", "curated"))
    manifest = tmp_path / "manifest.json"
    write_json_with_sha256(manifest, {"tasks": [
        dict(output_path=curated, benchmark="cath_pfam_benchmark"),
        dict(output_path=anchor, benchmark="mmseqs_natural"),
    ]})
    assert run_queue(None, ["0"], manifest_path=manifest) == [anchor, curated]
    assert valid_receipt(anchor) and valid_receipt(curated)
    Path(curated).unlink()

    argv = ["run_spot_queue.py", "--manifest", str(manifest), "--gpus", "0", "--min-free-gpu-mib", "0"]
    monkeypatch.setattr(run_spot_queue.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", [*argv, "--dry-run", "--wait-for-peers"])
    run_spot_queue.main()
    assert capsys.readouterr().out.splitlines() == [curated]


def test_undersized_queue_exits_with_active_work_outstanding(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    manifest = tmp_path / "manifest.json"
    write_json_with_sha256(manifest, {"tasks": [
        dict(output_path=str(tmp_path / "wide.json"), benchmark="mmseqs_natural", gpus_per_task=4),
        dict(output_path=str(tmp_path / "curated.json"), benchmark="cath_pfam_benchmark", gpus_per_task=1),
    ]})
    stopped = SimpleNamespace(is_set=lambda: False, wait=lambda _: pytest.fail("Undersized worker waited"))
    assert run_queue(None, ["0"], manifest_path=manifest, wait_for_peers=True, stopped=stopped) == []


@pytest.mark.parametrize(("stale", "publish_refinement"), [(23.0, False), (900.0, True)])
def test_queue_bounds_refinement_grace_per_manifest(tmp_path, monkeypatch, stale, publish_refinement):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(run_spot_queue, "_worker", _manifest_worker)
    anchor, curated, refined = (str(tmp_path / f"{name}.json") for name in ("anchor", "curated", "refined"))
    manifest = tmp_path / "manifest.json"
    tasks = [dict(output_path=anchor, benchmark="mmseqs_natural"), dict(output_path=curated, benchmark="cath_pfam_benchmark")]
    write_json_with_sha256(manifest, {"tasks": tasks})
    write_json_with_sha256(anchor, {"complete": True})
    now = 0.0
    grace = min(90.0, stale)
    published_at = 0.0

    def advance(seconds):
        nonlocal now, published_at
        assert 0 < seconds <= min(5.0, stale / 10)
        assert not valid_receipt(curated)
        now += seconds
        assert now <= published_at + grace
        if publish_refinement and not published_at:
            published_at = now
            write_json_with_sha256(manifest, {"tasks": [*tasks, dict(tasks[0], output_path=refined)]})
        elif publish_refinement:
            assert valid_receipt(refined)

    monkeypatch.setattr(run_spot_queue, "time", SimpleNamespace(time=time.time, monotonic=lambda: now))
    stopped = SimpleNamespace(is_set=lambda: False, wait=advance)
    launched = run_queue(None, ["0"], manifest_path=manifest, wait_for_peers=True, stale_lease_sec=stale, stopped=stopped)
    assert launched == ([refined, curated] if publish_refinement else [curated])
    assert now == pytest.approx(published_at + grace)


def test_queue_reloads_sealed_manifest_with_a_running_worker(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    manifest = tmp_path / "manifest.json"
    first, old, new = (dict(output_path=str(tmp_path / f"{name}.json")) for name in ("first", "old", "new"))
    write_json_with_sha256(manifest, {"tasks": [first, old]})
    monkeypatch.setattr(run_spot_queue, "_worker", _manifest_worker)
    wait = run_spot_queue.wait
    ticks = []

    def publish_while_waiting(keys, timeout):
        ticks.append(tuple(keys))
        if len(ticks) == 1:
            replacement = tmp_path / "replacement.json"
            replacement.write_text(json.dumps({"tasks": [new]}))
            replacement.replace(manifest)
            return []
        if len(ticks) == 2:
            assert ticks[0] == ticks[1]
            write_json_with_sha256(manifest, {"tasks": [new]})
            return []
        return wait(keys, timeout=timeout)

    monkeypatch.setattr(run_spot_queue, "wait", publish_while_waiting)
    assert run_queue(None, ["0"], manifest_path=manifest) == [first["output_path"], new["output_path"]]
    assert valid_receipt(first["output_path"]) and valid_receipt(new["output_path"])
    assert not Path(old["output_path"]).exists() and not list(tmp_path.glob("*.lease"))


def test_queue_drains_siblings_and_remaining_tasks(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(run_spot_queue, "_worker", _queue_worker)
    queued_started = mp.get_context("spawn").Event()
    tasks = [
        dict(name=name, output_path=str(tmp_path / f"{name}.json"), queued_started=queued_started)
        for name in ("failed", "sibling", "missing", "queued")
    ]
    with pytest.raises(RuntimeError) as exc:
        run_queue(tasks, ["0", "1"])
    errors = capsys.readouterr().err
    for name in ("failed", "missing"):
        path = str(tmp_path / f"{name}.json")
        assert path in str(exc.value) and path in errors
    assert "exitcode=7" in errors and "exitcode=0" in errors
    assert all(valid_receipt(tmp_path / f"{name}.json") for name in ("sibling", "queued"))
    assert not list(tmp_path.glob("*.lease"))



def _packed_worker(task, devices, slot):
    task["ready"][task["index"]].set()
    if task["index"] < 3:
        assert all(flag.wait(30) for flag in task["ready"][:3])
        assert not task["ready"][3].is_set()
        task["checked"][task["index"]].set()
        assert all(flag.wait(30) for flag in task["checked"])
    write_json_with_sha256(task["output_path"], dict(device=devices[0], slot=slot))


def test_three_slots_share_one_gpu(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(run_spot_queue, "_worker", _packed_worker)
    ctx = mp.get_context("spawn")
    ready, checked = [ctx.Event() for _ in range(4)], [ctx.Event() for _ in range(3)]
    tasks = [
        dict(index=i, P_total=56_000, D=5_000_000, ready=ready, checked=checked,
             output_path=str(tmp_path / f"task_{i}.json"))
        for i in range(4)
    ]
    assert len(run_queue(tasks, [0])) == 4
    receipts = [json.loads(Path(t["output_path"]).read_text()) for t in tasks]
    assert {r["slot"] for r in receipts[:3]} == {0, 1, 2}
    assert all(r["device"] == "0" for r in receipts)
