"""Check aligned staging geometry and receipt-driven scheduling."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.capacity_scaling.analyze_capacity_scaling import analyze, load_receipts
from scripts.capacity_scaling import build_scaling_manifest
from scripts.capacity_scaling.build_scaling_manifest import build_joint_manifest, build_manifest, receipt_path, rung_counts
from scripts.capacity_scaling.run_capacity_scaling import read_manifest
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS, backbone_parameter_count, ladder_config
from src.infosd.capacity_scaling.study import (
    CONFIGS,
    INDEX,
    JOINT_STUDIES,
    MMSEQS_CONFIG,
    P0_STUDIES,
    gpu_allocation,
    load_config,
    seed_count,
    study_cells,
)
from src.infosd.core.io import write_json_with_sha256


def test_aligned_studies_and_rounding():
    assert len(list(CONFIGS.glob("*.json"))) == 3
    for path in CONFIGS.glob("*.json"):
        cfg = load_config(path)
        cells = list(study_cells(cfg))
        a = [c for c in cells if c.get("alpha") in (None, 0.5) and "M" in c]
        for n in (32, 128, 512):
            assert sorted(c["M"] for c in a if c["n"] == n and c["breadth"]) == [
                8, 16, 32, 64, 128, 256, 512, 1024, 2048,
            ]
        for m in cfg["grid"]["depth_widths"]:
            assert sorted(c["n"] for c in a if c["M"] == m and c["depth"]) == [
                1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048,
            ]
        assert len([c for c in cells if "ignition_gate" in c["waves"]]) == (12 if "alphas" in cfg else 0)
    counts = rung_counts(load_config())
    assert list(counts.values()) == [
        56256, 109760, 163264, 645632, 1072384, 2406976, 3846208, 6831872,
        13333440, 23030400, 36561728, 54566400, 106551680, 184098048, 292317312, 436321280,
    ]
    for rung, p in {"p0217k": 216768, "p0432k": 432256, "p01p45m": 1447488}.items():
        assert rung not in counts
        assert backbone_parameter_count(ladder_config("dense_transformer", rung)) == p
    assert len(counts) == 16


def staged_config(tmp_path, study=MMSEQS_CONFIG, *, inventory_dir=None):
    config = load_config(study)
    config.update(data_root=str(inventory_dir or tmp_path / "data"), output_root=str(tmp_path / "out"),
                  checkpoint_root=str(tmp_path / "checkpoints"))
    cells = {c["name"]: c for c in study_cells(config)}
    inventory = {}
    for name, c in cells.items():
        d = c["budget"] if "budget" in c else 42_000_000 if "pruned_from" in c else c["M"] * c["n"] * 256
        count = {32: 2, 64: 1, 128: 1}.get(c.get("multiplier"), 3)
        inventory[name] = {str(i): d + (i if name.startswith("mmseqs_natural") else 0) for i in range(count)}
    write_json_with_sha256(Path(config["data_root"]) / INDEX, inventory)
    return config, cells, inventory


def publish_ladder(config, cell, d, indices, *, knee=13e6, level=3.0):
    for i in indices:
        for rung, p in rung_counts(config).items():
            y = level + 0.06 * np.logaddexp(0, math.log(knee / p) / 0.5)
            path = receipt_path(Path(config["output_root"]), config, cell["name"], i, rung)
            write_json_with_sha256(path, dict(
                dataset=cell["name"], seed_idx=i, seed=config["seed"] + i,
                arch=config["arch"], objective=config["objective"], rung=rung,
                P_total=p, D=d[str(i)], L_H_cal=float(y) + i * 0.001, L_F_cal=4.1, SE_3=0.0003,
                cluster_counts=[cell["n"]] * cell["M"] if "M" in cell else {"2048": 1, "1024": 1, "64": 1, "1": 1},
                config=dict(role=cell["role"]),
            ))


def test_tiered_base_and_refinement(tmp_path):
    config, cells, inventory = staged_config(tmp_path)
    tasks = build_manifest(config)["tasks"]
    by_name = {}
    for t in tasks:
        by_name.setdefault(t["dataset"], []).append(t)
        assert Path(t["output_path"]).parts[-5] == f"seed_{t['seed_idx']}"
        assert Path(t["train_path"]).parts[-3] == f"seed_{t['seed_idx']}"
        assert t["seed"] == config["seed"] + t["seed_idx"]
    medium = "mmseqs_natural_M256_n128"
    assert len(by_name["mmseqs_natural_M64_n512"]) == 3 * len(LADDER_RUNGS)
    assert len(by_name["mmseqs_natural_M512_n32"]) == 3 * len(LADDER_RUNGS)
    assert len(by_name[medium]) == len(LADDER_RUNGS)
    for multiplier, k in ((8, 3), (16, 2), (32, 1), (64, 1), (128, 1)):
        name = f"blind_natural_{multiplier}x"
        assert len(by_name[name]) == k * len(LADDER_RUNGS)
        assert {task["D"] for task in by_name[name]} == {4_000_000 * multiplier}

    for cap in (16, 64):
        assert {t["D"] for t in by_name[f"blind_natural_16x_capped{cap}"]} == {64_000_000}
    pruned = "blind_natural_32x_pruned64"
    assert cells[pruned]["pruned_from"] == "blind_natural_32x"
    assert {t["D"] for t in by_name[pruned]} == {42_000_000}
    assert len(by_name[pruned]) == len(LADDER_RUNGS)

    small = "mmseqs_natural_M64_n512"
    publish_ladder(config, cells[small], inventory[small], [0])
    assert small in build_manifest(config, stage="refine")["unrefined_cells"]
    publish_ladder(config, cells[small], inventory[small], [1, 2])
    publish_ladder(config, cells["blind_natural_16x"], inventory["blind_natural_16x"], [0, 1])
    for name in (medium, "blind_natural_32x", "blind_natural_128x"):
        publish_ladder(config, cells[name], inventory[name], [0])
    refined = build_manifest(config, stage="refine")
    assert small not in refined["unrefined_cells"]
    for name, indices in ((medium, {0, 1, 2}), ("blind_natural_16x", {0, 1, 2}),
                          ("blind_natural_32x", {0, 1}), ("blind_natural_128x", {0})):
        new = [t for t in refined["tasks"] if t["dataset"] == name]
        adaptive = [t for t in new if t["rung"] not in LADDER_RUNGS]
        assert adaptive and {t["seed_idx"] for t in new} == indices
        for t in adaptive:
            cfg = ladder_config(t["arch"], t["rung"])
            assert cfg.head_dim == 64 and 24 <= cfg.d_model / cfg.n_layers <= 40
            assert 0.45 * 13e6 < t["P_total"] < 2.2 * 13e6
            if 0.5 * 13e6 <= t["P_total"] <= 2.0 * 13e6:
                assert {a["seed_idx"] for a in adaptive if a["rung"] == t["rung"]} == indices
        for t in new:
            if t["rung"] in LADDER_RUNGS:
                assert 0.5 * 13e6 <= t["P_total"] <= 2.0 * 13e6
    path = tmp_path / "manifest.json"
    write_json_with_sha256(path, refined)
    assert read_manifest(path) == refined["tasks"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        read_manifest(path)


def test_saturation_gate_preserves_breadth(tmp_path):
    config, cells, inventory = staged_config(tmp_path)
    for n in (8, 32):
        name = f"mmseqs_natural_M64_n{n}"
        publish_ladder(config, cells[name], inventory[name], range(3))
    fine = build_manifest(config, "fine_fill")
    assert "mmseqs_natural_M64_n64" in fine["saturated_depth_cells"]
    assert "mmseqs_natural_M64_n128" not in fine["saturated_depth_cells"]
    assert any(t["dataset"] == "mmseqs_natural_M64_n128" for t in fine["tasks"])
    coarse = build_manifest(config, "coarse_anchor")
    assert "mmseqs_natural_M64_n2048" in coarse["saturated_depth_cells"]
    assert any(t["dataset"] == "mmseqs_natural_M2048_n512" for t in coarse["tasks"])


def test_adaptive_rungs_use_turning_seeds_even_outside_three_nearest(tmp_path, monkeypatch):
    config = load_config()
    cell = dict(role="calibration", M=256)
    spine = {"near_below": 95, "near_above": 105, "nearest": 100}
    adaptive = {"outside_below": 48, "inside_below": 51, "inside_above": 195}
    monkeypatch.setattr(build_scaling_manifest, "completed_ladder", lambda *args: [object()])
    monkeypatch.setattr(build_scaling_manifest, "estimate_saturation_scale",
                        lambda *a, **k: dict(status="ok", P_sat=100, turning_bracket=(45, 220)))
    monkeypatch.setattr(build_scaling_manifest, "build_adaptive_rungs_in_bracket",
                        lambda *a: [SimpleNamespace(rung=rung) for rung in adaptive])
    monkeypatch.setattr(build_scaling_manifest, "backbone_parameter_count", lambda cfg: adaptive[cfg.rung])
    tasks = list(build_scaling_manifest.turning_tasks(config, cell, {"0": 6_000_000}, tmp_path, spine))
    assert {i for r, _, i in tasks if r == "outside_below"} == {0}
    for rung in ("inside_below", "inside_above"):
        assert {i for r, _, i in tasks if r == rung} == {0, 1, 2}


def test_joint_manifest_interleaves_waves_and_promotes_new_refinements(tmp_path):
    local, remote, checkpoints = (tmp_path / name for name in ("local", "remote", "checkpoints"))
    studies = {}
    for name in JOINT_STUDIES:
        config, cells, inventory = staged_config(
            tmp_path, CONFIGS / f"{name}_study.json", inventory_dir=local / name,
        )
        config["output_root"] = str(local / name)
        studies[name] = config, cells, inventory
    opts = dict(output_root=remote, checkpoint_root=checkpoints, inventory_root=local, receipts=local)
    before = build_joint_manifest(**opts)
    natural, synthetic = P0_STUDIES
    p1 = JOINT_STUDIES[-1]
    assert len({t["dataset"] for t in before["tasks"] if t["benchmark"] == synthetic}) == 153
    assert len({t["dataset"] for t in before["tasks"] if t["role"] == "blind"}) == 8

    for benchmark, name in ((natural, f"{natural}_M8_n32"), (synthetic, f"{synthetic}_alpha_0p5_M16_n8")):
        config, cells, inventory = studies[benchmark]
        cell, measured = cells[name], inventory[name]
        publish_ladder(config, cell, measured, range(seed_count(cell, max(measured.values()))))
    config, cells, inventory = studies[synthetic]
    name = f"{synthetic}_alpha_0p5_M16_n32"
    publish_ladder(config, cells[name], inventory[name], range(3))
    after = build_joint_manifest(**opts)
    tasks = after["tasks"]
    refinement = [i for i, t in enumerate(tasks) if t["benchmark"] in P0_STUDIES and t["rung"] not in LADDER_RUNGS]
    assert refinement == list(range(len(refinement)))
    assert {tasks[i]["benchmark"] for i in refinement} == set(P0_STUDIES)
    assert f"{synthetic}_alpha_0p5_M16_n256" in after["studies"][synthetic]["saturated_depth_cells"]
    assert all(t["dataset"] != f"{synthetic}_alpha_0p5_M16_n256" for t in tasks)
    waves = [[], [], []]
    rungs = rung_counts(config)
    ignition_limit = rungs[config["ignition_gate"]["max_rung"]]
    for t in tasks[len(refinement):]:
        name = t["benchmark"]
        membership = studies[name][1][t["dataset"]]["waves"]
        early = any(w in membership for w in ("blind", "coarse_anchor")) or (
            "ignition_gate" in membership and t["P_total"] <= ignition_limit
        )
        waves[2 if name == p1 else 0 if early else 1].append(t)
    assert tasks[len(refinement):] == sum(waves, [])
    for wave in waves[:2]:
        assert {t["benchmark"] for t in wave[:12]} == {t["benchmark"] for t in wave[-12:]} == set(P0_STUDIES)
    assert len({t["output_path"] for t in tasks}) == len(tasks)
    for t in tasks:
        tail = Path(t["benchmark"]) / f"seed_{t['seed_idx']}" / t["dataset"] / t["arch"] / t["objective"]
        assert Path(t["output_path"]) == remote / tail / f"{t['rung']}.json"
        assert Path(t["checkpoint_path"]) == checkpoints / tail / f"{t['rung']}.pt"


def test_analysis_discovers_flat_and_seeded_receipts(tmp_path):
    config, cells, inventory = staged_config(tmp_path)
    seeded = "mmseqs_natural_M8_n32"
    blind = "blind_natural_16x"
    for name in (seeded, blind):
        publish_ladder(config, cells[name], inventory[name], [0, 1])
    path = receipt_path(Path(config["output_root"]), config, seeded, 0, "p0056k")
    document = next(iter(load_receipts([path])))
    flat = Path(config["output_root"]) / seeded / config["arch"] / config["objective"] / path.name
    path.unlink()
    Path(f"{path}.sha256").unlink()
    write_json_with_sha256(flat, document)
    result = analyze(load_receipts([Path(config["output_root"])]), config=config, bootstrap_draws=25)
    observed = {row["dataset"]: row for row in result["saturation"]}
    assert observed[seeded]["rungs"][0]["n_seeds"] == 2
    assert observed[seeded]["rungs"][0]["SEM"] == pytest.approx(0.0005)
    assert observed[blind]["optimal_intervals"]
    assert observed[blind]["cluster_counts"] == {"2048": 1, "1024": 1, "64": 1, "1": 1}
    assert blind not in result["fits"]["joint"].get("datasets", [])


def test_analysis_pairs_pruned_depth_counts_and_caps(tmp_path):
    config, cells, inventory = staged_config(tmp_path)
    parent = "blind_natural_32x"
    pruned = parent + "_pruned64"
    capped = ["blind_natural_16x_capped16", "blind_natural_16x_capped64"]
    for name in (parent, pruned, "blind_natural_16x", *capped):
        publish_ladder(config, cells[name], inventory[name], [0])
    rows = load_receipts([Path(config["output_root"])])
    for row in rows:
        if row["dataset"] in capped:
            row["cluster_counts"] = {"16": 100}
        if row["dataset"] == pruned:
            row["cluster_counts"] = {"64": 3, "1": 1}
    result = analyze(rows, config=config, bootstrap_draws=0)
    assert set(result["blind_contrasts"]) == {pruned, *capped}
    assert result["blind_contrasts"][pruned]["D_control"] == 42_000_000
    assert all(len(v["matched_rungs"]) == 16 for v in result["blind_contrasts"].values())
    for row in rows:
        if row["dataset"] == pruned:
            row["cluster_counts"] = {"64": 2, "1": 1}
    with pytest.raises(ValueError, match="pruning"):
        analyze(rows, config=config, bootstrap_draws=0)


def test_unstageable_breadth_and_depth_are_reported_and_skipped(tmp_path):
    config, cells, inventory = staged_config(tmp_path)
    excluded = {
        "mmseqs_natural_M256_n2048": {"available_families": 42, "required": 256},
        "mmseqs_natural_M2048_n512": {"available_families": 450, "required": 2048},
    }
    available = "mmseqs_natural_M64_n512"
    for name in (*excluded, available):
        publish_ladder(config, cells[name], inventory[name], [0])
    for name in excluded:
        del inventory[name]
    inventory["unstageable_cells"] = excluded
    write_json_with_sha256(Path(config["data_root"]) / INDEX, inventory)
    manifest = build_manifest(config, "coarse_anchor")
    assert manifest["unstageable_cells"] == excluded
    assert all(task["dataset"] not in excluded for task in manifest["tasks"])
    result = analyze(load_receipts([Path(config["output_root"])]), config=config, bootstrap_draws=10)
    assert result["unstageable_cells"] == excluded
    assert excluded.keys().isdisjoint(result["missing_ladders"])
    assert [row["dataset"] for row in result["saturation"]] == [available]


@pytest.mark.parametrize(("p", "d", "expected"), [
    (8e6, 25e6, (1, 1)), (13e6, 32e6, (1, 2)), (54e6, 32e6, (1, 3)),
    (184e6, 64e6, (1, 3)), (107e6, 128e6, (2, 3)), (436e6, 32e6, (4, 3)),
    (107e6, 512e6, (4, 3)), (56e3, 512e6, (1, 2)), (8_500_000, 25_000_001, (1, 2)),
    (292e6, 16_777_216, (1, 3)), (292e6, 16_777_217, (2, 3)), (436e6, 16_777_216, (1, 3)),
])
def test_slot_policy(p, d, expected):
    assert gpu_allocation(p, d, 3) == expected
    if p <= 8_500_000:
        assert gpu_allocation(p, d, 1) == (1, 1)
