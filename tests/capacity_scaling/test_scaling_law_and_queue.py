"""Synthetic recovery, refusal gates, manifest integrity and lease ownership."""

import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from scripts.capacity_scaling import analyze_capacity_scaling, run_spot_queue
from scripts.capacity_scaling.analyze_capacity_scaling import analyze, write_summaries
from scripts.capacity_scaling.build_experiment_manifests import DEFAULT_CONFIG, WAVES, build_manifest
from scripts.capacity_scaling.run_capacity_scaling import read_manifest
from scripts.capacity_scaling.run_spot_queue import acquire_lease, run_queue
from src.infosd.capacity_scaling.backbones import ARCH_NAMES, LADDER_RUNGS
from src.infosd.capacity_scaling.scaling_law import (
    estimate_saturation_scale,
    evaluate_regret_bracket,
    fit_clustered_scaling_law,
    fit_passive_scaling_law,
    predict_blind_p_sat,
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
    expected = 3e6 * math.expm1(0.01 / (0.12 * 0.6)) ** (-0.6)
    assert result["P_sat"] == pytest.approx(expected, rel=0.07)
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
                cluster_counts=[n] * m,
                P_total=r["P_total"] * scale,
                config={"role": "calibration"},
            )
            for r in receipts[:len(rows)]
        )
    summary = analyze(receipts, bootstrap_draws=25)
    scored = [r for r in summary["blind"] if r["saturation_form"] == "logarithmic"]
    assert len(scored) == 3 and all(r["P_hat"] > 0 and r["bracket"] for r in scored)
    write_summaries(summary, tmp_path)
    assert valid_receipt(tmp_path / "summary.json") and valid_receipt(tmp_path / "saturation.csv")


def test_mid_wave_directory_analysis(tmp_path):
    root = tmp_path / "results/capacity_scaling"
    manifest = build_manifest(json.loads(DEFAULT_CONFIG.read_text()), "primary_ar")
    write_json_with_sha256(root / "manifests/primary_ar.json", manifest)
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
    (root / "inter_cluster_M4/gated_conv/ar/.r02.tmp.json").write_text("{")
    (root / ".rsync").mkdir()
    (root / ".rsync/r02.json").write_text("{")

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
    malformed = root / "inter_cluster_M4/gated_conv/ar/r03.json"
    write_json_with_sha256(malformed, {"arch": "gated_conv"})
    result = run("--output-json", tmp_path / "malformed.json")
    assert result.returncode != 0 and "KeyError: 'config'" in result.stderr
    Path(f"{malformed}.sha256").unlink()
    result = run("--output-json", tmp_path / "unsealed.json")
    assert result.returncode != 0 and f"Receipt checksum mismatch: {malformed.relative_to(tmp_path)}" in result.stderr
    assert not list(tmp_path.glob("*.json"))


def test_scan_waits_once_for_late_sidecar(tmp_path, monkeypatch):
    path = tmp_path / "r00.json"
    write_json_with_sha256(path, {"config": {}})
    sidecar = Path(f"{path}.sha256")
    content = sidecar.read_text()
    sidecar.unlink()
    delays = []

    def deliver_sidecar(seconds):
        delays.append(seconds)
        sidecar.write_text(content)

    monkeypatch.setattr(analyze_capacity_scaling.time, "sleep", deliver_sidecar)
    assert analyze_capacity_scaling.load_receipts([tmp_path]) == [{"config": {}}]
    assert delays == [0.05]


def test_saturation_after_precise_overcapacity_rebound():
    rows = _ladder(noise=0)
    rows[-3]["SE_3"] = 0.005
    for row in rows[-2:]:
        row["L_H_cal"] += 0.17
    fit = estimate_saturation_scale(rows, bootstrap_draws=40)
    expected = 3e6 * math.expm1(0.01 / (0.12 * 0.6)) ** (-0.6)
    assert fit["status"] == "ok"
    assert fit["P_sat"] == pytest.approx(expected, rel=0.1)
    assert fit["L_inf"] == pytest.approx(3, abs=0.003)
    assert fit["regret"][-1] > 0.16


def test_saturation_refusals():
    rows = _ladder()
    flat = [dict(r, L_H_cal=math.log2(20)) for r in rows]
    assert estimate_saturation_scale(flat)["status"] == "refused_no_signal"
    rising = [dict(r, L_H_cal=4 - 0.03 * i) for i, r in enumerate(rows)]
    result = estimate_saturation_scale(rising)
    assert result["status"] == "refused_unsaturated" and result["P_sat"] is None
    assert result["P_sat_lower_bound"] == rows[-1]["P_total"]
    sharp_elbow = estimate_saturation_scale(_ladder(0.04, 0), bootstrap_draws=40)
    assert sharp_elbow["status"] == "ok" and sharp_elbow["tau_s"] == pytest.approx(0.10)
    assert sharp_elbow["P_sat"] == pytest.approx(3e6, rel=0.15)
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
    assert estimate_saturation_scale(rows[:9])["status"] == "refused_insufficient_rungs"
    censored = estimate_saturation_scale([dict(r, SE_3=0.1) for r in _ladder()], bootstrap_draws=20)
    assert censored["status"] == "refused_bootstrap_censored" and censored["P_sat"] is None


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
    pinned = fit_clustered_scaling_law(
        [dict(item, P_sat=1e6 / len(item["cluster_counts"])) for item in items], form
    )
    assert pinned["status"] == "refused_bound_pinned"
    assert pinned["parameters"] is pinned["predictions"] is predict_blind_p_sat(pinned, [5]) is None
    superlinear = [
        dict(item, P_sat=capacity(len(item["cluster_counts"]), item["cluster_counts"][0], alpha=1.4))
        for item in items
    ]
    assert fit_clustered_scaling_law(superlinear, form)["status"] == "refused_bound_pinned"


def test_passive_law():
    items = [dict(D=d, P_sat=1e5 + 400 * d**0.5, se_ln_p_sat=0.01) for d in (4e5, 2e6, 16e6, 56e6)]
    fit = fit_passive_scaling_law(items)
    assert fit["status"] == "ok"
    assert fit["beta"] == pytest.approx(0.5)
    superlinear = [dict(item, P_sat=1e5 + 0.01 * item["D"] ** 1.4) for item in items]
    assert fit_passive_scaling_law(superlinear)["status"] == "refused_bound_pinned"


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


def test_queue_waits_for_peer_receipt(tmp_path, monkeypatch):
    path = tmp_path / "peer.json"
    tasks = [dict(output_path=str(path))]
    lease = acquire_lease(f"{path}.lease", 30)
    delays = []

    def complete(seconds):
        delays.append(seconds)
        write_json_with_sha256(path, {"complete": True})

    monkeypatch.setattr(run_spot_queue.time, "sleep", complete)
    try:
        assert run_queue(tasks, ["0"]) == []
        assert not delays
        assert run_queue(tasks, ["0"], wait_for_peers=True, stale_lease_sec=30) == []
        assert delays == [3.0]
    finally:
        lease.release()


def _queue_worker(task, devices):
    if task["name"] == "failed":
        raise SystemExit(7)
    if task["name"] == "missing":
        return
    if task["name"] == "sibling":
        assert task["queued_started"].wait(60)
    else:
        task["queued_started"].set()
    write_json_with_sha256(task["output_path"], {"complete": True})


def test_queue_backfills_before_waiting_for_gpu_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(run_spot_queue, "_worker", _queue_worker)
    queued_started = mp.get_context("spawn").Event()
    tasks = [
        dict(
            name=name,
            output_path=str(tmp_path / f"{name}.json"),
            queued_started=queued_started,
            gpus_per_task=count,
        )
        for name, count in (("sibling", 1), ("pair", 2), ("queued", 1))
    ]
    launched = run_queue(tasks, ["0", "1"])
    assert [Path(path).stem for path in launched] == ["sibling", "queued", "pair"]


def test_queue_drains_siblings_and_remaining_tasks(tmp_path, monkeypatch, capsys):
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


def test_manifest_waves_and_checksum(tmp_path):
    config = json.loads(DEFAULT_CONFIG.read_text())
    assert WAVES == ("primary_ar", "primary_mlm", "secondary", "full")
    manifests = {wave: build_manifest(config, wave, large_task_gpus=4) for wave in WAVES}
    assert [len(manifests[wave]["tasks"]) for wave in WAVES] == [1137, 1137, 177, 2451]
    full = manifests["full"]["tasks"]
    staged = [task for wave in WAVES[:-1] for task in manifests[wave]["tasks"]]
    assert len({t["output_path"] for t in full}) == len(full) == len(staged)
    assert {t["output_path"]: t for t in full} == {t["output_path"]: t for t in staged}
    assert all(t["compile"] and t["early_stop"] for t in full)
    assert all(t["gpus_per_task"] == 1 for t in full if t["rung"] <= "r10")
    assert {t["dataset"] for t in full if t["gpus_per_task"] == 4} == {
        "m64_16m",
        "m1024_16m",
        "cath25m_full",
        "uniform_D16p0M",
        "uniform_D56p0M",
    }
    assert all(len(t["holdout_H_paths"]) == len(t["holdout_F_paths"]) == 3 for t in full)
    windows = {
        (0, 7): [
            "inter_cluster_M4", "inter_cluster_M8", "inter_cluster_M16",
            *(f"intra_cluster_{depth}n{n}" for depth in ("", "deep_") for n in (1, 2, 4, 8)),
        ],
        (0, 8): [
            "inter_cluster_M32", "inter_cluster_M64", "uniform_D0p4M",
            *(f"intra_cluster_n{n}" for n in (16, 32, 64, 128)),
            *(f"intra_cluster_deep_n{n}" for n in (16, 32, 64, 128, 256, 512, 1024)),
        ],
        (1, 9): ["inter_cluster_M128", "inter_cluster_M256", "intra_cluster_n256", "uniform_D2p0M"],
        (2, 11): ["intra_cluster_n430", "m64_16m", "inter_cluster_M512"],
        (3, 12): [
            "m1024_16m", "inter_cluster_M1024", "inter_cluster_M2048", "cath25m_full", "uniform_D16p0M",
            "pruned_ncap32", "pruned_ncap64", "unpruned_matched_ncap32", "unpruned_matched_ncap64",
        ],
        (4, 12): ["uniform_D56p0M"],
    }
    expected = {wave: set() for wave in WAVES[:-1]}
    for (lo, hi), names in windows.items():
        for name in names:
            for rung in LADDER_RUNGS[lo : hi + 1]:
                expected["primary_ar"].add((name, "ar", rung))
                expected["primary_mlm"].add((name, "mlm_15", rung))
    for objective in ("ar", "mlm_15"):
        for rung in LADDER_RUNGS[1:8]:
            expected["secondary"].add(("random_natural_freq_64m", objective, rung))
    variants = ("unconditioned", "conditioned", "subordinate_coarse", "subordinate_3di", "competition_3di")
    for variant in variants:
        for rung in LADDER_RUNGS[1:10]:
            expected["secondary"].add((f"m64_16m_{variant}", "mlm_15", rung))
    for wave, grid in expected.items():
        tasks = manifests[wave]["tasks"]
        assert len(tasks) == len(grid) * len(ARCH_NAMES)
        for arch in ARCH_NAMES:
            assert {(t["dataset"], t["objective"], t["rung"]) for t in tasks if t["arch"] == arch} == grid
    assert all(t["is_random_pool"] == (t["dataset"] == "random_natural_freq_64m") for t in full)
    blind = {"m64_16m", "m1024_16m", "intra_cluster_n256"}
    assert all(t["role"] == "blind" for t in full if t["dataset"] in blind)
    n256 = next(t for t in full if t["dataset"] == "intra_cluster_n256")
    parent = Path(config["data_root"]) / "demand_scaling/intra_cluster_M64"
    assert n256["train_path"] == str(parent / "train_n256.npz")
    assert n256["holdout_H_paths"] == [str(parent / f"reserved_M64_set{i}.npz") for i in range(3)]
    target = tmp_path / "study.json"
    write_json_with_sha256(target, manifests["secondary"])
    assert read_manifest(target) == manifests["secondary"]["tasks"]
    target.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        read_manifest(target)


def test_manifest_defaults_and_root_relative_holdout():
    config = json.loads(DEFAULT_CONFIG.read_text())
    spec = dict(name="example", role="blind", train="sample/train.npz", holdout_H="shared/H{split}.npz")
    config["datasets"] = [spec, spec]
    tasks = build_manifest(config, "full")["tasks"]
    assert len(tasks) == len(ARCH_NAMES) * len(LADDER_RUNGS)
    assert tasks[0]["holdout_H_paths"][0] == str(Path(config["data_root"]) / "shared/H0.npz")
    spec.update(min_rung="r05", max_rung="r04")
    with pytest.raises(ValueError, match="rung window"):
        build_manifest(config, "full")
