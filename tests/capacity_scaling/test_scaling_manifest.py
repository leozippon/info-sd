"""Check aligned staging geometry and receipt-driven scheduling."""

from contextlib import closing
import math
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.capacity_scaling.analyze_capacity_scaling import analyze, load_receipts
from scripts.capacity_scaling import build_scaling_manifest
from scripts.capacity_scaling.build_scaling_manifest import build_joint_manifest, build_manifest, receipt_path, rung_counts
from scripts.capacity_scaling.run_capacity_scaling import read_manifest
from scripts.capacity_scaling.run_spot_queue import run_queue
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS, backbone_parameter_count, ladder_config
from src.infosd.capacity_scaling.staging import seal, staging_lock, write_archive
from src.infosd.capacity_scaling.scaling_law import TOP_RUNGS, complete_spine_prefix, pruned_top_rungs
from src.infosd.capacity_scaling.study import (
    BELOW_FLOOR,
    CONFIGS,
    DENOVO_SHOWDOWN,
    EXPLICIT_PRIORS_CONFIG,
    FROZEN_STUDIES,
    INDEX,
    MIN_CALIBRATION_TOKENS,
    MMSEQS_CONFIG,
    MOE_SWEEP,
    CLUSTERED_STUDIES,
    SEED_INDICES,
    SINGLETON_CONTROL,
    WAVES,
    cell_directory,
    gpu_allocation,
    is_priority_task,
    load_config,
    seed_count,
    study_cells,
    synthetic_pool_config,
)
from src.infosd.core.io import write_json_with_sha256
from src.infosd.synthetic_pool import compute_global_rulebook_true_demand

ROLE_ORDER = ("blind", SINGLETON_CONTROL, "calibration")


def test_studies_use_directed_contacts_and_exclude_preemption_sweeps():
    def check_settings(value):
        if isinstance(value, dict):
            assert value.get("zero_marginal_bijective", False) is False
            assert value.get("contact_mode", "directed_conditional") == "directed_conditional"
            for key, child in value.items():
                if key != "zero_marginal_bijective":
                    check_settings(key)
                check_settings(child)
        elif isinstance(value, list):
            for child in value:
                check_settings(child)
        elif isinstance(value, str):
            name = value.lower().replace("-", "_").replace(" ", "")
            assert "zero_marginal_bijective" not in name
            assert "preemption" not in name and "overcapacity" not in name.replace("_", "")
            assert "e_instance<e_cluster" not in name

    assert set(WAVES) == {"ignition_gate", "gate2_pilot", "coarse_anchor", "fine_fill", "blind",
                          "singleton_control", "shallow_wide_triangle"}
    for path in CONFIGS.glob("*.json"):
        config = load_config(path)
        check_settings(config)
        for cell in study_cells(config):
            assert set(cell["waves"]) <= set(WAVES)
            check_settings(cell)
        for stage in ("zero_marginal_bijective", "overcapacity_preemption"):
            with pytest.raises(ValueError, match="Unknown stage"):
                build_manifest(config, stage=stage, inventory={})
        for alpha in config.get("alphas", []):
            for seed_idx in SEED_INDICES:
                pool = synthetic_pool_config(config, alpha, seed_idx)
                assert pool.contact_mode == "directed_conditional"
                assert pool.zero_marginal_bijective is False


def test_aligned_studies_and_rounding():
    aligned = [p for p in CONFIGS.glob("*.json") if "grid" in load_config(p)]
    assert len(aligned) == 3
    for path in aligned:
        cfg = load_config(path)
        cells = list(study_cells(cfg))
        a = [c for c in cells if c.get("alpha") in (None, 0.5) and c["role"] == "calibration"
             and not c.get("shallow_wide")]
        widths = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
        depths = [1, 4, 8, 16, 32, 64, 128, 256, 512]
        if cfg["benchmark"] in CLUSTERED_STUDIES:
            widths = sorted(widths + [48, 96, 192, 384, 768, 1536])
            depths = sorted(depths + [12, 24, 48, 96, 192, 384])
        assert cfg["grid"]["breadth_depths"] == depths
        assert cfg["grid"]["depth_widths"] == [512, 1024, 2048]
        for n in depths:
            assert sorted(c["M"] for c in a if c["n"] == n and c["breadth"]) == widths
        retained = {(c["M"], c["n"]) for c in a if c["n"] > 512}
        assert retained == ({(m, n) for m in (16, 64, 256) for n in (1024, 2048)} if "alphas" in cfg else set())
        assert len(cells) == {"synthetic_benchmark": 700, "mmseqs_natural": 263, "cath_pfam_benchmark": 81}[
            cfg["benchmark"]
        ]
        for m in cfg["grid"]["depth_widths"]:
            assert sorted(c["n"] for c in a if c["M"] == m and c["depth"]) == depths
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
        length = synthetic_pool_config(config, c["alpha"]).seq_len if "alpha" in c else c.get("seq_len", 256)
        d = c["budget"] if "budget" in c else 42_000_000 if "pruned_from" in c else c["M"] * c["n"] * length
        inventory[name] = {str(i): d + (i if name.startswith("mmseqs_natural") else 0) for i in range(3)}
        if "dial_role" in c:
            truth = compute_global_rulebook_true_demand(c["B_bits"], c["M"])
            inventory.setdefault("calibration_truth", {})[name] = dict.fromkeys(inventory[name], truth)
    write_json_with_sha256(Path(config["data_root"]) / INDEX, inventory)
    return config, cells, inventory


def publish_ladder(config, cell, d, indices, *, knee=13e6, level=3.0, rungs=LADDER_RUNGS):
    control = cell["role"] == SINGLETON_CONTROL
    if control:
        counts = {"1": cell["M"]}
    else:
        counts = [cell["n"]] * cell["M"] if "M" in cell else {"2048": 1, "1024": 1, "64": 1, "1": 1}
    for i in indices:
        for rung, p in rung_counts(config).items():
            if rung not in rungs:
                continue
            y = float(level + 0.06 * np.logaddexp(0, math.log(knee / p) / 0.5)) + i * 0.001
            path = receipt_path(Path(config["output_root"]), config, cell["name"], i, rung)
            write_json_with_sha256(path, dict(
                dataset=cell["name"], seed_idx=i, seed=config["seed"] + i,
                arch=config["arch"], objective=config["objective"], rung=rung,
                P_total=p, D=d[str(i)], L_H_cal=4.1 if control else y, L_F_cal=y if control else 4.1,
                SE_3=0.0003, L_F_cal_se=0.0007, cluster_counts=counts, config=dict(role=cell["role"]),
            ))


def test_three_seed_base_and_refinement(tmp_path):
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
    assert len(by_name[medium]) == 3 * len(LADDER_RUNGS)
    for multiplier in (8, 16, 32, 64, 128):
        name = f"blind_natural_{multiplier}x"
        assert len(by_name[name]) == 3 * len(LADDER_RUNGS)
        assert {task["D"] for task in by_name[name]} == {4_000_000 * multiplier}

    for cap in (16, 64):
        assert {t["D"] for t in by_name[f"blind_natural_16x_capped{cap}"]} == {64_000_000}
    pruned = "blind_natural_32x_pruned64"
    assert cells[pruned]["pruned_from"] == "blind_natural_32x"
    assert {t["D"] for t in by_name[pruned]} == {42_000_000}
    assert len(by_name[pruned]) == 3 * len(LADDER_RUNGS)
    # Each P pass runs blind controls, then singletons, then all active grid depths.
    assert all(t["compile"] == (t["P_total"] >= 3_000_000) for t in tasks)
    assert not any(t["compile"] for t in tasks if t["rung"] == "p02p41m" and t["estimated_steps"] >= 1200)
    assert tasks == sorted(tasks, key=lambda t: (
        t["P_total"], ROLE_ORDER.index(t["role"]), min(inventory[t["dataset"]].values()),
        cells[t["dataset"]].get("M", 0), cells[t["dataset"]].get("n", 0), t["seed_idx"],
    ))
    waves = build_scaling_manifest.joint_waves(config, tasks, [], dict(inventory=inventory))
    assert {t["output_path"] for wave in waves for t in wave} == {t["output_path"] for t in tasks}
    assert sum(map(len, waves)) == len(tasks)
    assert {t["rung"] for t in waves[-1]} == {"p107m", "p184m", "p292m", "p436m"}
    assert by_name.keys() == {name for name in cells if min(inventory[name].values()) >= MIN_CALIBRATION_TOKENS}
    for name, group in by_name.items():
        cell = cells[name]
        cap = 13 if cell.get("extended_max_rung") else 11 if cell["role"] == SINGLETON_CONTROL else len(LADDER_RUNGS)
        assert [t["rung"] for t in group if t["objective"] == "mlm_15" and t["seed_idx"] == 0] == list(LADDER_RUNGS[:cap])
        ar = [t for t in group if t["objective"] == "ar"]
        assert len(ar) == (3 * min(12, cap) if cell.get("n") == 1 and cell["M"] in
                           config["singleton_ar_reference"]["widths"] else 0)

    small = "mmseqs_natural_M64_n512"
    publish_ladder(config, cells[small], inventory[small], [0])
    assert small in build_manifest(config, stage="refine")["unrefined_cells"]
    publish_ladder(config, cells[small], inventory[small], [1, 2])
    publish_ladder(config, cells["blind_natural_16x"], inventory["blind_natural_16x"], range(3))
    publish_ladder(config, cells[medium], inventory[medium], range(3))
    publish_ladder(config, cells["blind_natural_128x"], inventory["blind_natural_128x"], [0, 1, 2])
    refined = build_manifest(config, stage="refine")
    assert small not in refined["unrefined_cells"]
    for name, indices in ((medium, {0, 1, 2}), ("blind_natural_16x", {0, 1, 2}),
                          ("blind_natural_128x", {0, 1, 2})):
        new = [t for t in refined["tasks"] if t["dataset"] == name]
        adaptive = [t for t in new if t["rung"] not in LADDER_RUNGS]
        assert adaptive and {t["seed_idx"] for t in new} == indices
        for t in adaptive:
            cfg = ladder_config(t["arch"], t["rung"])
            assert cfg.head_dim == 64 and 24 <= cfg.d_model / cfg.n_layers <= 40
            assert 0.45 * 13e6 < t["P_total"] < 2.2 * 13e6
            assert {a["seed_idx"] for a in adaptive if a["rung"] == t["rung"]} == indices
        assert new == adaptive
    path = tmp_path / "manifest.json"
    write_json_with_sha256(path, refined)
    assert read_manifest(path) == refined["tasks"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        read_manifest(path)


def test_gate_two_pilot_and_expert_sweep_manifests(tmp_path):
    config, cells, inventory = staged_config(tmp_path, CONFIGS / "synthetic_benchmark_study.json")
    pilot = [c for c in cells.values() if "gate2_pilot" in c["waves"]]
    assert sorted(c["name"].split("alpha_1_")[1] for c in pilot) == [
        "M16_n512", "M256_n512", "M512_n512", "M64_n128", "M64_n16",
    ]
    # The pilot needs only its own cells and seed 0 staged, before the rest of the grid exists.
    staged = {c["name"]: {"0": inventory[c["name"]]["0"]} for c in pilot}
    tasks = build_manifest(config, "gate2_pilot", inventory=staged)["tasks"]
    assert len(tasks) == 64 and {t["seed_idx"] for t in tasks} == {0}
    assert {t["dataset"] for t in tasks} == set(staged) - {"synthetic_benchmark_alpha_1_M64_n16"}
    assert {t["rung"] for t in tasks} == set(LADDER_RUNGS)
    assert {(t["arch"], t["objective"], t["D"] % 384) for t in tasks} == {("dense_transformer", "mlm_15", 0)}
    named = build_manifest(config, names=["alpha_1_M64_n128", "alpha_0p5_M8_n32"])["tasks"]
    assert {t["dataset"].split("benchmark_")[1] for t in named} == {"alpha_1_M64_n128"}
    with pytest.raises(ValueError, match="No cell matches"):
        build_manifest(config, names=["M3_n3"])
    with pytest.raises(ValueError, match="Stage"):
        build_manifest(config, inventory=staged)

    sweep = build_manifest(config, stage=MOE_SWEEP, inventory=staged | {
        "synthetic_benchmark_alpha_1_M256_n128": {"0": 256 * 128 * 384},
    })
    assert sweep["stage"] == MOE_SWEEP and len(sweep["tasks"]) == 18
    dense = {t["output_path"] for t in tasks}
    active = {}
    for t in sweep["tasks"]:
        experts = t["model"]["n_experts"]
        cfg = ladder_config("sparse_moe", t["rung"], n_experts=experts)
        assert t["arch"] == "sparse_moe" and t["seed_idx"] == 0 and t["P_total"] == backbone_parameter_count(cfg)
        assert Path(t["output_path"]).name == f"{t['rung']}_experts{experts}.json"
        assert Path(t["output_path"]).parts[-3:-1] == ("sparse_moe", "mlm_15") and t["output_path"] not in dense
        assert Path(t["checkpoint_path"]).name == f"{t['rung']}_experts{experts}.pt"
        routed = (experts - 2) // 2 * cfg.n_layers * 3 * cfg.d_model * cfg.d_ff
        active.setdefault((t["dataset"], t["rung"]), set()).add(t["P_total"] - routed - cfg.n_layers * cfg.d_model * experts)
    # Each anchor holds one active count, the dense count of its base rung, across its six expert counts.
    assert {name.split("alpha_1_")[1]: rung for name, rung in active} == config[MOE_SWEEP]["anchors"]
    assert all(counts == {rung_counts(config)[rung]} for (_, rung), counts in active.items())
    assert len({t["output_path"] for t in sweep["tasks"]}) == 18
    path = receipt_path(Path(config["output_root"]), dict(config, arch="sparse_moe"), sweep["tasks"][0]["dataset"], 0,
                        sweep["tasks"][0]["rung"], sweep["tasks"][0]["model"])
    write_json_with_sha256(path, {})
    assert len(build_manifest(config, stage=MOE_SWEEP, inventory=inventory)["tasks"]) == 17
    with pytest.raises(ValueError, match="anchor cells"):
        build_manifest(config, "gate2_pilot", stage=MOE_SWEEP)


def test_mmseqs_full_spine_survives_agreeing_anchors(tmp_path):
    config, cells, inventory = staged_config(tmp_path)
    for n in (8, 32):
        name = f"mmseqs_natural_M512_n{n}"
        publish_ladder(config, cells[name], inventory[name], range(3))
    manifest = build_manifest(config)
    assert not manifest["saturated_depth_cells"]
    assert {t["dataset"] for t in manifest["tasks"]} == {
        name for name in cells if min(inventory[name].values()) >= MIN_CALIBRATION_TOKENS
    } - {"mmseqs_natural_M512_n8", "mmseqs_natural_M512_n32"}


def test_joint_prunes_only_resolved_paired_prefixes_and_unlocks_turns(tmp_path):
    benchmark, synthetic = CLUSTERED_STUDIES
    config, cells, inventory = staged_config(tmp_path, inventory_dir=tmp_path / benchmark)
    config["output_root"] = str(tmp_path / benchmark)
    early, ready, broad, falling, hole, partial = (
        f"{benchmark}_M512_n{n}" for n in (8, 12, 16, 24, 32, 48)
    )
    blind = "blind_natural_8x"
    names = (early, ready, broad, falling, hole, partial, blind)
    write_json_with_sha256(tmp_path / benchmark / INDEX, {name: inventory[name] for name in names})
    write_json_with_sha256(tmp_path / synthetic / INDEX, {})
    for name in names:
        prefix = LADDER_RUNGS[:11 if name == early else 12]
        knee = {broad: 8e6, falling: 200e6}.get(name, 2e6)
        publish_ladder(config, cells[name], inventory[name], range(3), knee=knee, rungs=prefix)
    # A hole, even with a later measured heavy rung, cannot be hidden by truncating the prefix.
    publish_ladder(config, cells[hole], inventory[hole], range(3), knee=2e6, rungs=["p184m"])
    path = receipt_path(tmp_path / benchmark, config, partial, 1, "p13p3m")
    write_json_with_sha256(path, dict(load_receipts([path])[0], calibration_status="refused_miscalibrated"))
    opts = dict(output_root=tmp_path, checkpoint_root=tmp_path / "ckpt", inventory_root=tmp_path,
                prune_low_value_spines=False)
    report = build_joint_manifest(**opts)
    expected = {name: list(TOP_RUNGS) for name in (early, ready)}
    assert report["pruned_top_rung_cells"] == report["studies"][benchmark]["pruned_top_rung_cells"] == expected
    assert report["pruned_top_rungs"] == report["studies"][benchmark]["pruned_top_rungs"] == 8
    assert build_joint_manifest(stage="base", **opts)["pruned_top_rung_cells"] == expected
    tasks = report["tasks"]
    heavy = [t for t in tasks if t["rung"] in TOP_RUNGS]
    assert tasks[-len(heavy):] == heavy
    assert {t["dataset"] for t in heavy} == {broad, falling, hole, partial, blind}
    assert sum(t["dataset"] == blind for t in heavy) == 3 * len(TOP_RUNGS)
    for name in names:
        pending = [t for t in tasks if t["dataset"] == name]
        assert [t["P_total"] for t in pending] == sorted(t["P_total"] for t in pending)
        if name in (early, ready):
            adaptive = [t for t in pending if t["rung"] not in LADDER_RUNGS]
            assert adaptive and {t["seed_idx"] for t in adaptive} == {0, 1, 2}
            assert all(0.45 * 2e6 <= t["P_total"] <= 2.2 * 2e6 for t in adaptive)
    assert [t["rung"] for t in tasks if t["dataset"] == early and t["rung"] in LADDER_RUNGS] == ["p54p6m"] * 3


def test_singleton_joint_progression_uses_f_knees_and_caps_base_rungs(tmp_path):
    benchmark, synthetic = CLUSTERED_STUDIES
    root = tmp_path / benchmark
    config, cells, staged = staged_config(tmp_path, inventory_dir=root)
    config.update(output_root=str(root), checkpoint_root=str(tmp_path / "checkpoints" / benchmark),
                  data_root=load_config(MMSEQS_CONFIG)["data_root"], inventory_dir=str(root))
    controls = {name: c for name, c in cells.items() if c["role"] == SINGLETON_CONTROL}
    small = f"{benchmark}_M4096_n1"
    staged[small] = {str(i): 850_000 + i for i in range(3)}
    inventory = {name: staged[name] for name in [*controls, f"{benchmark}_M128_n16"]}
    write_json_with_sha256(root / INDEX, inventory)
    write_json_with_sha256(tmp_path / synthetic / INDEX, {})
    opts = dict(output_root=tmp_path, checkpoint_root=tmp_path / "checkpoints", inventory_root=tmp_path)
    tasks = build_joint_manifest(**opts)["tasks"]
    assert len(tasks) == 3 * (4 * 11 + 4 * 13 + 11 + 4 * 12)
    assert all(t["benchmark"] == benchmark and t["role"] == SINGLETON_CONTROL
               and t["arch"] == "dense_transformer" and t["compile"] == (t["P_total"] >= 3_000_000) for t in tasks)
    front = {f"{benchmark}_M{m}_n1" for m in (65536, 131072, 262144, 524288)}
    solo = build_manifest(config, wave=SINGLETON_CONTROL, inventory=inventory)["tasks"]
    assert tasks == sorted(solo, key=lambda t: (
        1 if t["objective"] == "ar" else 0 if t["dataset"] in front and t["P_total"] <= 106_551_680
        else 2 if t["P_total"] <= 36_561_728 else 3, t["P_total"],
    ))
    assert {t["seed_idx"] for t in tasks if t["dataset"] == small} == {0, 1, 2}

    for name in front:
        publish_ladder(config, controls[name], inventory[name], range(3), knee=2e6, rungs=LADDER_RUNGS[:9])
    partial = build_joint_manifest(**opts)
    assert not partial["pruned_top_rung_cells"]
    plateau = [t for t in partial["tasks"] if t["dataset"] in front and t["objective"] == "mlm_15"
               and t["P_total"] <= 36_561_728]
    assert partial["tasks"][:len(plateau)] == plateau
    assert [t["P_total"] for t in plateau] == sorted(t["P_total"] for t in plateau)
    assert any(t["rung"] not in LADDER_RUNGS for t in plateau)
    assert [t["rung"] for t in plateau if t["rung"] in LADDER_RUNGS] == ["p23p0m"] * 12 + ["p36p6m"] * 12

    for name, cell in controls.items():
        rungs = LADDER_RUNGS[9:11] if name in front else LADDER_RUNGS[:11]
        publish_ladder(config, cell, inventory[name], range(3), knee=2e6, rungs=rungs)
    report = build_joint_manifest(**opts)
    assert report["pruned_top_rung_cells"] == {name: list(TOP_RUNGS) for name in controls.keys() - front}
    heavy = [t for t in report["tasks"] if t["rung"] in TOP_RUNGS]
    assert {(t["dataset"], t["rung"], t["seed_idx"]) for t in heavy} == {
        (name, "p107m", i) for name in front for i in range(3)
    }
    for name in front:
        publish_ladder(config, controls[name], inventory[name], range(3), knee=2e6, rungs=LADDER_RUNGS[11:13])
    extended = build_joint_manifest(**opts)
    assert not any(t["rung"] in TOP_RUNGS for t in extended["tasks"])
    turns = [t for t in report["tasks"] if t["rung"] not in LADDER_RUNGS]
    assert {(t["dataset"], t["seed_idx"]) for t in turns} == {(name, i) for name in controls for i in range(3)}
    assert all(0.45 * 2e6 <= t["P_total"] <= 2.2 * 2e6 for t in turns)
    spine = rung_counts(config)
    prefix = build_scaling_manifest.read_spine(root, config, controls[small], spine, inventory[small]).rows
    assert pruned_top_rungs(controls[small], prefix) == TOP_RUNGS
    # Refinement without a cached fit must also ignore the calibration surface's width.
    direct = build_scaling_manifest.turning_tasks(config, controls[small], inventory[small], root, spine,
                                                  rows=prefix, fixed_width=0.001)
    assert list(direct) == [(t["rung"], t["P_total"], t["seed_idx"]) for t in turns if t["dataset"] == small]


def test_extension_and_ar_use_staged_views_and_skip_completed_receipts(tmp_path):
    config, cells, inventory = staged_config(tmp_path)
    name = "mmseqs_natural_M65536_n1"
    root = Path(config["data_root"])
    publish_ladder(config, cells[name], inventory[name], range(3), knee=2e7, rungs=LADDER_RUNGS[:11])
    paths = []
    for i in range(3):
        local = root / cell_directory(name, i)
        local.mkdir(parents=True)
        for j in range(3):
            path = local / f"holdout_F_len_matched_set{j}.npz"
            path.touch()
            paths.append(str(path))
    tasks = build_manifest(config, names=[name])["tasks"]
    ar = [t for t in tasks if t["objective"] == "ar"]
    assert len(ar) == 36 and {t["rung"] for t in ar} == set(LADDER_RUNGS[:12])
    assert all(t["selection_tier"] == "F" for t in tasks)
    assert all(not t["holdout_H_paths"] and t["gpus_per_task"] == 1 and not t["require_disjoint_F_clusters"]
               and Path(t["output_path"]).parent.name == "ar" for t in ar)
    assert {p for t in tasks for p in t["extra_holdout_F_paths"]["F_len_matched"]} == set(paths)
    mlm = [t for t in tasks if t["objective"] == "mlm_15"]
    assert {t["rung"] for t in mlm} == set(LADDER_RUNGS[11:13])
    write_json_with_sha256(Path(ar[0]["output_path"]), {})
    shared = root / "standalone_F"
    shared.mkdir()
    for j in range(3):
        (shared / f"holdout_F_pairwise_isolated_set{j}.npz").touch()
    updated = [t for t in build_manifest(config, names=[name])["tasks"] if t["objective"] == "ar"]
    assert len(updated) == 35
    assert all(t["require_disjoint_F_clusters"] and t["holdout_F_paths"] ==
               t["extra_holdout_F_paths"]["F_pairwise_isolated"] for t in updated)


def test_joint_dial_and_triangle_keep_anchors_and_pause_only_base_spines(tmp_path):
    natural, synthetic = CLUSTERED_STUDIES
    counts = dict.fromkeys(("0", "1", "2"), 2_000_000)
    anchor, fill, triangle = (f"{natural}_M{m}_n{n}" for m, n in ((512, 8), (512, 96), (49152, 2)))
    natural_config = dict(load_config(MMSEQS_CONFIG), output_root=str(tmp_path / natural))
    potts = "synthetic_benchmark_alpha_0p5_M512_n8"
    config = dict(load_config(), output_root=str(tmp_path / synthetic))
    cells = {c["name"]: c for c in study_cells(config)}
    names = [name for name, c in cells.items() if "dial_role" in c]
    inventory = {name: {"0": cells[name]["seq_len"] * cells[name]["M"]} for name in names}
    inventory["calibration_truth"] = {
        name: {"0": compute_global_rulebook_true_demand(cells[name]["B_bits"], cells[name]["M"])} for name in names
    }
    inventory[potts] = counts
    write_json_with_sha256(tmp_path / synthetic / INDEX, inventory)
    write_json_with_sha256(tmp_path / natural / INDEX, dict.fromkeys([anchor, fill, triangle], counts))
    opts = dict(output_root=tmp_path, checkpoint_root=tmp_path, inventory_root=tmp_path)
    tasks = build_joint_manifest(**opts)["tasks"]
    assert {t["dataset"] for t in tasks} == {anchor, triangle, *names}
    dial = [t for t in tasks if t["benchmark"] == synthetic]
    assert len(dial) == 7 * 2 * 12 + 1
    assert [(t["dataset"], t["objective"]) for t in dial if t["rung"] == "p107m"] == [
        ("synthetic_global_bit_dial_B1500000_M16384_n1", "mlm_15")]
    for task in dial:
        assert task["selection_tier"] == "F" and not task["holdout_H_paths"] and task["seed"] == 20261222
        assert task["loader"] == dict(require_disjoint_F_clusters=True, min_holdout_sequences=512,
                                      max_eval_seqs_per_fold=512)
        assert task["calibration_truth"] == inventory["calibration_truth"][task["dataset"]]["0"]
    completed = Path(dial[0]["output_path"])
    write_json_with_sha256(completed, dict(dial[0], config=dict(benchmark="historical")))
    for study, name in ((natural_config, fill), (natural_config, triangle), (config, potts)):
        cell = next(c for c in study_cells(study) if c["name"] == name)
        publish_ladder(study, cell, counts, range(3), knee=2e6, rungs=LADDER_RUNGS[:11])
    report = build_joint_manifest(**opts)
    assert all(Path(t["output_path"]) != completed for t in report["tasks"])
    assert report["pruned_top_rung_cells"][triangle] == list(TOP_RUNGS)
    for name in (triangle, fill, potts):
        pending = [t for t in report["tasks"] if t["dataset"] == name]
        if name != triangle:
            assert all(t["rung"].startswith("d") for t in pending)
        turns = [t for t in pending if t["rung"].startswith("d")]
        assert turns and all(0.45 * 2e6 <= t["P_total"] <= 2.2 * 2e6 for t in turns)


def test_singleton_pruning_requires_a_contiguous_f_prefix_and_conservative_upper_bound():
    rows = [dict(rung=r, P_total=p, L_F_cal=3, n_seeds=3, seeds=[1, 2, 3])
            for r, p in rung_counts(load_config()).items()]
    item = dict(role=SINGLETON_CONTROL, D=850_000)
    limit = rows[10]["P_total"] / 5
    fit = dict(status="ok", P_sat=1e6, P_star_high=limit)
    assert not complete_spine_prefix(rows)
    assert complete_spine_prefix(rows, loss_key="L_F_cal") == rows
    assert pruned_top_rungs(item, rows[:11], fit=fit) == TOP_RUNGS
    assert pruned_top_rungs(item, rows[:13], fit=fit) == TOP_RUNGS[1:]
    assert not pruned_top_rungs(dict(item, full_spine=True), rows[:11], fit=fit)
    extension = dict(item, extended_max_rung="p107m")
    assert not pruned_top_rungs(extension, rows[:12], fit=fit)
    assert pruned_top_rungs(extension, rows[:13], fit=fit) == TOP_RUNGS[1:]
    for change in (dict(ci_hi=limit + 1), dict(P_star_high=limit + 1), dict(P_sat=limit + 1),
                   dict(status="refused_unsaturated"), dict(overcapacity_drift=0.02)):
        assert not pruned_top_rungs(item, rows[:11], fit=dict(fit, **change))
    assert not pruned_top_rungs(item, rows[:10], fit=fit)
    assert not pruned_top_rungs(item, [*rows[:11], rows[12]], fit=fit)
    assert not pruned_top_rungs(item, [*rows[:10], dict(rows[10], L_F_cal=None, L_H_cal=3)], fit=fit)


def test_pruning_uses_upper_bound_and_the_last_contiguous_paired_rung():
    rows = [dict(rung=r, P_total=p, L_H_cal=3, n_seeds=3, seeds=[1, 2, 3])
            for r, p in rung_counts(load_config()).items()]
    item = dict(role="calibration", D=1_000_000)
    limit = rows[10]["P_total"] / 5
    fit = dict(status="ok", P_sat=1e6, P_star_high=limit)
    assert pruned_top_rungs(item, rows[:11], fit=fit) == TOP_RUNGS
    assert pruned_top_rungs(item, rows[:13], fit=fit) == TOP_RUNGS[1:]
    for change in (dict(ci_hi=limit + 1), dict(P_star_high=limit + 1), dict(P_sat=limit + 1),
                   dict(status="refused_unsaturated"), dict(overcapacity_drift=0.02)):
        assert not pruned_top_rungs(item, rows[:11], fit=dict(fit, **change))
    for change in (dict(role="blind"), dict(D=999_999), dict(D_by_seed={1: 999_999})):
        assert not pruned_top_rungs(dict(item, **change), rows[:11], fit=fit)
    for change in (dict(seeds=[2, 3, 4]), dict(seeds=[1, 1, 3]), dict(n_seeds=2),
                   dict(status="refused_miscalibrated"), dict(D=999_999)):
        assert not pruned_top_rungs(item, [dict(rows[0], **change), *rows[1:12]], fit=fit)
    assert not pruned_top_rungs(item, rows[:10], fit=fit)
    assert not pruned_top_rungs(item, rows, fit=fit)


def test_pruned_synthetic_prefix_survives_cohort_and_pooled_surface_gating(tmp_path):
    from scripts.capacity_scaling.plot_scaling_grids import completion_badge

    config, cells, inventory = staged_config(tmp_path, CONFIGS / "synthetic_benchmark_study.json")
    short, full = (f"synthetic_benchmark_alpha_1_M512_n{n}" for n in (12, 48))
    truth = {}
    for name in (short, full):
        c = cells[name]
        publish_ladder(config, c, inventory[name], range(3), knee=2e6,
                       rungs=LADDER_RUNGS[:12] if name == short else LADDER_RUNGS)
        # Keep both cells above half saturation to isolate the pruning and rung gates.
        truth[1.0, c["M"], c["n"]] = {
            i: dict(D_tokens=inventory[name][str(i)], K_cluster_true_bits=6e4, K_reuse_true_bits=7e4,
                    delta_h_reuse_star=0.4, distinct_motif_tables=10, archetype_prior_bits=1e4)
            for i in range(3)
        }
    # A stricter reporting cutoff cannot revoke a spine already certified for pruning.
    report = analyze(load_receipts([Path(config["output_root"])]), config=config, truth=truth,
                     min_rungs=13, bootstrap_draws=0)
    assert report["mdl_tracking"]["global_fit"]["status"] == "refused_missing_uncertainty"
    item = next(r for r in report["saturation"] if r["dataset"] == short)
    assert item["status"] == "refused_insufficient_rungs"
    assert completion_badge(cells[short], item, inventory[short]) == ("12/16*", True)
    item["rungs"].append(dict(rung="extra", n_seeds=3))
    assert completion_badge(cells[short], item, inventory[short]) == ("12/16* +1", True)
    fits = list(report["fits"]["1.0"]["continuous"].values())
    demand = report["demand_surface"]
    for group in (demand, demand["by_alpha"]["1.0"]):
        fits.extend([group["free"], group["linear"]])
    assert all(set(fit["datasets"]) == {short, full} for fit in fits)


@pytest.mark.parametrize("stage", ["base", "refine"])
def test_calibration_threshold_skips_small_cells_and_defers_unknown_sizes(tmp_path, stage):
    config, cells, inventory = staged_config(tmp_path)
    small, borderline, eligible = (f"mmseqs_natural_{key}" for key in ("M8_n1", "M128_n32", "M256_n32"))
    options = dict(stage=stage, names=[small, borderline, eligible], inventory=inventory)
    del inventory[small]
    inventory[borderline]["0"] = MIN_CALIBRATION_TOKENS - 1
    inventory[eligible] = dict.fromkeys(("0", "1", "2"), MIN_CALIBRATION_TOKENS)
    if stage == "refine":
        for name in (borderline, eligible):
            publish_ladder(config, cells[name], inventory[name], range(3))
    result = build_manifest(config, **options)
    assert {t["dataset"] for t in result["tasks"]} == {eligible}
    assert not result["unrefined_cells"] and not result["pending_staging"]
    del inventory[borderline]
    assert build_manifest(config, defer_unstaged=True, **options)["pending_staging"] == [borderline]
    with pytest.raises(ValueError, match="Stage"):
        build_manifest(config, **options)
    inventory[BELOW_FLOOR] = {borderline: MIN_CALIBRATION_TOKENS - 1}
    skipped = build_manifest(config, **options)
    assert not skipped["pending_staging"] and {t["dataset"] for t in skipped["tasks"]} == {eligible}
    assert seed_count(cells[small], MIN_CALIBRATION_TOKENS - 1, turning=stage == "refine") == 0
    assert seed_count(cells["blind_natural_16x"], 1, turning=stage == "refine") == 3


def test_adaptive_rungs_use_all_seeds_throughout_wider_bracket(tmp_path, monkeypatch):
    config = load_config()
    cell = dict(role="calibration", M=256)
    spine = {"near_below": 95, "near_above": 105, "nearest": 100}
    adaptive = {"below": 44, "left": 48, "right": 215, "above": 221}
    monkeypatch.setattr(build_scaling_manifest, "ladder_receipts", lambda *args: [object()])
    monkeypatch.setattr(build_scaling_manifest, "estimate_saturation_scale",
                        lambda *a, **k: dict(status="ok", P_sat=100, turning_bracket=(45, 220)))
    monkeypatch.setattr(build_scaling_manifest, "build_adaptive_rungs_in_bracket",
                        lambda *a: [SimpleNamespace(rung=rung) for rung in adaptive])
    monkeypatch.setattr(build_scaling_manifest, "backbone_parameter_count", lambda cfg: adaptive[cfg.rung])
    tasks = list(build_scaling_manifest.turning_tasks(config, cell, {"0": 6_000_000}, tmp_path, spine))
    assert tasks == [(r, adaptive[r], i) for r in ("left", "right") for i in range(3)]
    assert not list(build_scaling_manifest.turning_tasks(config, cell, {"0": 900_000}, tmp_path, spine))


def test_refinement_uses_complete_cohort_widths_even_for_named_subset(tmp_path, monkeypatch):
    config, cells, inventory = staged_config(tmp_path, CONFIGS / "synthetic_benchmark_study.json")
    complete = ["alpha_0p5_M512_n16", "alpha_0p5_M64_n128", "alpha_1_M256_n512", "alpha_0p7_M512_n32"]
    for key in complete + ["alpha_1_M8_n1", "alpha_1_M512_n64"]:
        name = f"synthetic_benchmark_{key}"
        publish_ladder(config, cells[name], inventory[name], [0] if key.endswith("_n64") else range(3))
    widths = {}

    def surface(items):
        alpha = cells[items[0]["dataset"]]["alpha"]
        assert all(cells[r["dataset"]]["alpha"] == alpha for r in items)
        assert len(items) == (2 if alpha == 0.5 else 1)
        return {"collapse": {"status": "ok", "params": {"w": alpha - 0.3}}} if alpha != 0.7 else {}

    def estimate(rows, *, bootstrap_draws, fixed_width=None, loss_key):
        assert loss_key == "L_H_cal"
        if rows:
            widths[cells[rows[0]["dataset"]]["alpha"]] = fixed_width
        return {"status": "refused_unidentified"}

    monkeypatch.setattr(build_scaling_manifest, "fit_continuous_capacity_surface", surface)
    monkeypatch.setattr(build_scaling_manifest, "estimate_saturation_scale", estimate)
    build_manifest(config, stage="refine", names=complete[1:])
    assert widths == {0.5: 0.2, 0.7: None, 1.0: 0.25}


def test_cath_extensions_only_reachable_through_single_study(tmp_path):
    config, cells, inventory = staged_config(tmp_path, CONFIGS / "cath_pfam_benchmark_study.json")
    censored, edge, small = (
        f"cath_pfam_benchmark_{suffix}" for suffix in ("M256_n256", "M1024_n128", "M64_n128")
    )
    prefix = LADDER_RUNGS[:LADDER_RUNGS.index("p184m") + 1]
    publish_ladder(config, cells[censored], inventory[censored], range(3), knee=250e6, rungs=prefix)
    publish_ladder(config, cells[small], inventory[small], range(3), knee=1e6, rungs=prefix)

    def cath_tasks():
        tasks = build_manifest(config, names=[small, censored, edge])["tasks"]
        assert not any(build_scaling_manifest.joint_waves(config, tasks, tasks, {}))
        assert all(t["priority"] == 1 for t in tasks)
        assert not is_priority_task(dict(tasks[0], priority=0))
        return tasks

    tasks = cath_tasks()
    assert {(t["dataset"], t["rung"], t["seed_idx"]) for t in tasks[:12]} == {
        (name, rung, i) for name in (censored, edge) for rung in ("p292m", "p436m") for i in range(3)
    }
    assert small in {t["dataset"] for t in tasks[12:]}
    assert run_queue(tasks, range(4), dry_run=True, max_tasks=4) == [t["output_path"] for t in tasks[:4]]
    publish_ladder(config, cells[censored], inventory[censored], range(3), knee=250e6, rungs=["p292m"])
    remaining = cath_tasks()
    assert [t["rung"] for t in remaining if t["dataset"] == censored] == ["p436m"] * 3
    assert any(t["dataset"] == censored for t in remaining[:9])


def test_joint_manifest_does_not_require_a_frozen_inventory(tmp_path):
    for benchmark in CLUSTERED_STUDIES:
        write_json_with_sha256(tmp_path / benchmark / INDEX, {})
    result = build_joint_manifest(output_root=tmp_path, checkpoint_root=tmp_path, inventory_root=tmp_path)
    assert not result["tasks"]
    assert FROZEN_STUDIES == ("cath_pfam_benchmark",)
    assert result["studies"]["cath_pfam_benchmark"] == {
        "frozen": True, "saturated_depth_cells": [], "unrefined_cells": [],
        "unstageable_cells": {}, "pending_staging": [],
    }


def test_joint_manifest_seals_singletons_then_figures_before_interpolation_and_heavy_rungs(tmp_path):
    local, remote, checkpoints = (tmp_path / name for name in ("local", "remote", "checkpoints"))
    studies = {}
    for name in (*CLUSTERED_STUDIES, *FROZEN_STUDIES):
        config, cells, inventory = staged_config(
            tmp_path, CONFIGS / f"{name}_study.json", inventory_dir=local / name,
        )
        config["output_root"] = str(local / name)
        studies[name] = config, cells, inventory
    opts = dict(output_root=remote, checkpoint_root=checkpoints, inventory_root=local, receipts=local,
                prune_low_value_spines=False, include_denovo_showdown=False)
    before = build_joint_manifest(**opts)
    natural, synthetic = CLUSTERED_STUDIES
    frozen, = FROZEN_STUDIES
    assert {t["benchmark"] for t in before["tasks"]} == set(CLUSTERED_STUDIES)
    dense = [t for t in before["tasks"] if t["benchmark"] == synthetic and t["role"] == "calibration"]
    synthetic_cells = {name: c for name, c in studies[synthetic][1].items() if "alpha" in c}
    assert len(synthetic_cells) == 693 and {c["alpha"] for c in synthetic_cells.values()} == {0.5, 0.7, 1.0}
    assert {(t["dataset"], t["seed_idx"], t["rung"]) for t in dense} == {
        (name, seed, rung) for name in synthetic_cells if min(studies[synthetic][2][name].values()) >= MIN_CALIBRATION_TOKENS
        for seed in range(3) for rung in LADDER_RUNGS
    }
    assert all(t["D"] == 384 * synthetic_cells[t["dataset"]]["M"] * synthetic_cells[t["dataset"]]["n"] for t in dense)
    assert len({t["dataset"] for t in before["tasks"] if t["role"] == "blind"}) == 11
    assert {t["arch"] for t in before["tasks"]} == {"dense_transformer"}

    # A ready CATH ladder must produce neither refinements nor fallback base tasks.
    expected_order = [
        (natural, "M512_n32"), (synthetic, "alpha_0p5_M64_n128"), (natural, "M256_n24"),
        (synthetic, "alpha_0p5_M1536_n12"), (synthetic, "alpha_0p5_M768_n384"),
    ]
    for benchmark, suffix in [*expected_order, (frozen, "M1024_n128")]:
        config, cells, inventory = studies[benchmark]
        name = f"{benchmark}_{suffix}"
        publish_ladder(config, cells[name], inventory[name], range(3))
    after = build_joint_manifest(**opts)
    tasks = after["tasks"]
    assert {t["benchmark"] for t in tasks} == set(CLUSTERED_STUDIES)
    tasks = [t for t in tasks if "dial_role" not in studies[t["benchmark"]][1][t["dataset"]]]
    assert all(t["priority"] == 0 and t["D"] >= MIN_CALIBRATION_TOKENS for t in tasks)
    refinement = [t for t in tasks if t["rung"] not in LADDER_RUNGS]
    assert list(dict.fromkeys(t["dataset"] for t in refinement)) == [
        f"{study}_{suffix}" for study, suffix in expected_order
    ]
    # Even when consecutive depth anchors agree, all synthetic replicates stay in the queue.
    assert not after["studies"][synthetic]["saturated_depth_cells"]
    assert sum(t["dataset"] == f"{synthetic}_alpha_0p5_M16_n256" for t in tasks) == 3 * len(LADDER_RUNGS)

    # M256_n24 has resolved, so its unlocked turns wait behind the synthetic anchors.
    def tier(t, cell):
        if t["objective"] == "ar":
            return "0b"
        if cell.get("extended_max_rung") and t["P_total"] <= 106_551_680:
            return "0a"
        if t["P_total"] > 54_566_400:
            return "3b"
        if cell["role"] == SINGLETON_CONTROL:
            if t["P_total"] > 36_561_728:
                return "3a"
            return "0c"
        if cell["role"] == "blind" or cell.get("shallow_wide"):
            return "1a"
        if (cell["M"] in (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
                and cell["n"] in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)):
            return "1a" if t["benchmark"] == natural else "2"
        if (t["benchmark"] == natural and cell["n"] in (8, 12, 16, 24, 32, 48)
                and t["dataset"] != f"{natural}_M256_n24"):
            return "1b"
        return "3a"

    ranks = []
    last_p = {}
    for t in tasks:
        _, cells, inventory = studies[t["benchmark"]]
        cell = cells[t["dataset"]]
        d = min(inventory[t["dataset"]].values())
        ranks.append((tier(t, cell), t["P_total"], ROLE_ORDER.index(t["role"]), d, cell.get("M", 0),
                      cell.get("n", 0), t["seed_idx"]))
        key = t["dataset"], t["objective"]
        assert t["P_total"] >= last_p.get(key, 0)
        last_p[key] = t["P_total"]
    assert {rank[0] for rank in ranks} == {"0a", "0b", "0c", "1a", "1b", "2", "3a", "3b"}
    assert ranks == sorted(ranks)
    assert len({t["output_path"] for t in tasks}) == len(tasks)
    for t in tasks:
        tail = Path(t["benchmark"]) / f"seed_{t['seed_idx']}" / t["dataset"] / t["arch"] / t["objective"]
        assert t["arch"] == "dense_transformer" and t["model"] == {}
        stem = t["rung"]
        assert Path(t["output_path"]) == remote / tail / f"{stem}.json"
        assert Path(t["checkpoint_path"]) == checkpoints / tail / f"{stem}.pt"

    # An older staged inventory can still drive the joint fleet during expansion.
    inventory = studies[natural][2]
    missing = ["blind_natural_seq_16m", "mmseqs_natural_M128_n32"]
    del inventory[missing[0]]
    del inventory[missing[1]]["2"]
    inventory["unstageable_cells"] = {"mmseqs_natural_M64_n2048": {}}
    write_json_with_sha256(local / natural / INDEX, inventory)
    staged = studies[synthetic][2]
    del staged[next(name for name in staged if name.endswith("_M256_n32"))]
    write_json_with_sha256(local / synthetic / INDEX, staged)
    excluded = {f"{frozen}_M2048_n512": {"available_families": 100}}
    write_json_with_sha256(local / frozen / INDEX, {"unstageable_cells": excluded})
    partial = build_joint_manifest(**opts, stage="base")
    assert {t["benchmark"] for t in partial["tasks"]} == set(CLUSTERED_STUDIES)
    assert partial["studies"][frozen] == dict(before["studies"][frozen], unstageable_cells=excluded)
    assert len(partial["studies"][synthetic]["pending_staging"]) == 1
    assert partial["studies"][natural]["pending_staging"] == missing
    assert not partial["studies"][natural]["unstageable_cells"]
    assert all(t["arch"] == "dense_transformer" and t["dataset"] not in missing for t in partial["tasks"])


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
    write_json_with_sha256(Path(config["output_root"]) / DENOVO_SHOWDOWN / "rerun.json", document)
    write_json_with_sha256(flat.with_suffix(".benchmarks.json"), dict(sidecar_path="scores.npz", by_stratum={}))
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
        "mmseqs_natural_M128_n512": {"available_families": 100, "required": 128},
        "mmseqs_natural_M2048_n512": {"available_families": 450, "required": 2048},
    }
    available = "mmseqs_natural_M64_n512"
    for name in (*excluded, available):
        publish_ladder(config, cells[name], inventory[name], [0])
    for name in excluded:
        del inventory[name]
    inventory["unstageable_cells"] = dict(excluded, mmseqs_natural_M256_n2048={"required": 256})
    write_json_with_sha256(Path(config["data_root"]) / INDEX, inventory)
    manifest = build_manifest(config, "coarse_anchor")
    assert manifest["unstageable_cells"] == excluded
    assert all(task["dataset"] not in excluded for task in manifest["tasks"])
    result = analyze(load_receipts([Path(config["output_root"])]), config=config, bootstrap_draws=10)
    assert result["unstageable_cells"] == excluded
    assert excluded.keys().isdisjoint(result["missing_ladders"])
    assert [row["dataset"] for row in result["saturation"]] == [available]


@pytest.mark.parametrize(("p", "d", "gpus", "slot_limit"), [
    (8_000_000, 25_000_000, 1, 1),
    (8_000_001, 25_000_000, 1, 2),
    (8_500_000, 25_000_000, 1, 2),
    (8_000_000, 25_000_001, 1, 2),
    (2_999_999, 512_000_000, 1, 2),
    (3_000_000, 64_000_000, 1, 2),
    (3_000_000, 64_000_001, 1, None),
    (8_500_000, 64_000_000, 1, 2),
    (8_500_000, 64_000_001, 1, None),
    (8_500_001, 32_000_000, 1, 2),
    (8_500_001, 32_000_001, 1, None),
    (24_999_999, 32_000_000, 1, 2),
    (25_000_000, 32_000_000, 1, None),
    (54_000_000, 32_000_000, 1, None),
    (99_999_999, 128_000_000, 1, None),
    (100_000_000, 64_000_001, 2, None),
    (100_000_000, 128_000_000, 2, None),
    (100_000_000, 128_000_001, 4, None),
    (200_000_000, 64_000_000, 1, None),
    (200_000_001, 16_777_216, 1, None),
    (200_000_001, 16_777_217, 2, None),
    (299_999_999, 32_000_000, 2, None),
    (300_000_000, 32_000_000, 4, None),
])
def test_slot_policy(p, d, gpus, slot_limit):
    for slots in (1, 3, 4):
        expected = slots if slot_limit is None else min(slots, slot_limit)
        assert gpu_allocation(p, d, slots) == (gpus, expected)


def test_pilot_stages_and_schedules_in_an_overridden_scratch_root(tmp_path, monkeypatch):
    import sys

    from scripts.capacity_scaling import stage_clustered_benchmarks as staging

    canonical = load_config()
    # The committed study keeps the canonical roots. A pilot is isolated on the command line only.
    assert canonical["data_root"] == "/mnt/c20250608/liuzipeng/infosd_datasets/synthetic_benchmark"
    assert canonical["output_root"] == "results/capacity_scaling/synthetic_benchmark"

    class Solver:
        def __init__(self, ham, device):
            self.seq_len = ham.config.seq_len

        def sample_equilibrium_sequences(self, ids, *, seed, batch_size):
            return np.random.default_rng(seed).integers(0, 20, (len(ids), self.seq_len), dtype=np.uint8)

    monkeypatch.setattr(staging, "ExactBlockTreeSolver", Solver)
    monkeypatch.setattr(staging, "build_synthetic_hamiltonian", lambda cfg, *, n_families, n_seen_families, device: (
        SimpleNamespace(config=cfg, motif_table_ids=np.arange(n_seen_families), site_fields=np.arange(n_families))))
    data, out, checkpoints = (tmp_path / name for name in ("scratch_data", "scratch_out", "scratch_checkpoints"))
    pilot = ["--wave", "gate2_pilot", "--cells", "M64_n128"]
    monkeypatch.setattr(sys, "argv", ["stage", "--data-root", str(data), "--device", "cpu", *pilot])
    staging.main()
    name = "synthetic_benchmark_alpha_1_M64_n128"
    folder = data / cell_directory(name, 0)
    assert (folder / "train.npz.sha256").is_file() and (data / INDEX).is_file()
    monkeypatch.setattr(sys, "argv", ["manifest", "--data-root", str(data), "--output-root", str(out),
                                      "--checkpoint-root", str(checkpoints), *pilot])
    build_scaling_manifest.main()
    tasks = read_manifest(out / "manifests" / "gate2_pilot_base.json")
    assert len(tasks) == len(LADDER_RUNGS) and {t["dataset"] for t in tasks} == {name}
    for task in tasks:
        assert task["train_path"] == str(folder / "train.npz")
        assert Path(task["output_path"]).is_relative_to(out) and Path(task["checkpoint_path"]).is_relative_to(checkpoints)


def test_length_diagnostics_use_evaluated_counts_and_separate_ar_ladders(tmp_path):
    config, cells, inventory = staged_config(tmp_path)
    name = "mmseqs_natural_M16384_n1"
    publish_ladder(config, cells[name], inventory[name], [0], rungs=LADDER_RUNGS[:1])
    output = Path(config["output_root"])
    write_json_with_sha256(output / "standalone_F/splits.json", dict(tracks=["F_len_matched"], mean_lengths={}))
    row, = load_receipts([output])
    row.update(audit=dict(train=dict(tokens=630, sequences=2),
                          holdout_H_set0=dict(post_filter=dict(tokens=318, sequences=1)),
                          holdout_F_set0=dict(post_filter=dict(tokens=450, sequences=3),
                                              evaluated=dict(tokens=170, sequences=1)),
                          holdout_F_set1=dict(post_filter=dict(tokens=343, sequences=2)),
                          holdout_F_len_matched_set0=dict(post_filter=dict(tokens=624, sequences=2))),
               extra_holdout_F={"F_len_matched": dict(L_F_cal=3.95)})
    ar = dict(row, objective="ar", L_H_cal=None, L_F_cal=3.8, selection_tier="F")
    report = analyze([row, ar], config=config, bootstrap_draws=0)
    diag = report["length_diagnostics"]
    assert report["saturation"][0]["length_diagnostics"] == diag
    assert [diag[f"mean_len_{k}"] for k in ("T", "H", "F", "F_matched")] == [315, 318, 171, 312]
    assert diag["len_ratio_F_over_T"] == 171 / 315 and diag["len_ratio_F_over_H"] == 171 / 318
    assert diag["delta_L_F_matched_minus_H"] == pytest.approx(3.95 - row["L_H_cal"])
    assert diag["delta_L_F_matched_minus_F"] == pytest.approx(3.95 - row["L_F_cal"])
    reference, = report["singleton_ar_reference"]["cells"]
    assert reference["L_F_cal_min"] == 3.8 and reference["length_diagnostics"]["delta_L_F_matched_minus_H"] is None
    assert analyze([ar], config=config)["singleton_ar_reference"]["n_receipts"] == 1


def test_showdown_preserves_canonical_receipts_and_in_progress_checkpoints(tmp_path):
    config, cells, inventory = staged_config(tmp_path)
    root = Path(config["data_root"])
    with staging_lock(root, {k: v for k, v in config.items() if k != DENOVO_SHOWDOWN}):
        pass
    with staging_lock(root, config):
        pass
    controls = build_manifest(config, wave=SINGLETON_CONTROL)["tasks"]
    assert controls and not any("eval_benchmarks" in t or "final_checkpoint_path" in t for t in controls)
    tasks = build_manifest(config, stage=DENOVO_SHOWDOWN)["tasks"]
    assert len(tasks) == 2 * 2 * 10
    assert all(t["seed_idx"] == 0 and t["save_final_checkpoint"] and t["eval_benchmarks"] for t in tasks)
    assert {t["dataset"] for t in tasks} == {"blind_natural_32x", "blind_natural_128x"}
    assert {t["objective"] for t in tasks} == {"mlm_15", "ar"}
    assert {t["rung"] for t in tasks} == set(config[DENOVO_SHOWDOWN]["clustered_rungs"])

    for study in CLUSTERED_STUDIES:
        write_json_with_sha256(tmp_path / study / INDEX, {
            name: inventory[name] for name in config[DENOVO_SHOWDOWN]["clustered_cells"]
        } if study == config["benchmark"] else {})
    joint = build_joint_manifest(output_root=tmp_path, checkpoint_root=tmp_path, inventory_root=tmp_path)
    assert len({t["output_path"] for t in joint["tasks"]}) == len(joint["tasks"]) == 2 * (3 * len(LADDER_RUNGS) + 10)
    assert sum("eval_benchmarks" in t for t in joint["tasks"]) == len(tasks)
    assert joint["studies"][DENOVO_SHOWDOWN]["pending_tasks"] == len(tasks)

    saved, scored, legacy, active = tasks[:4]
    name = "mmseqs_natural_M131072_n1"
    publish_ladder(config, cells[name], inventory[name], [0], rungs=LADDER_RUNGS[:1])
    for task in (saved, scored, legacy):
        write_json_with_sha256(Path(task["output_path"]), {"keep": True})
    for task in (active, saved):
        checkpoint = Path(task["checkpoint_path"] if task is active else task["final_checkpoint_path"])
        if task is saved:
            assert checkpoint == Path(task["checkpoint_path"]).with_suffix(".final.pt")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.touch()
    sidecar = Path(scored["output_path"]).with_suffix(".benchmarks.npz")
    sidecar.touch()
    seal(sidecar)
    remaining = build_manifest(config, stage=DENOVO_SHOWDOWN)["tasks"]
    assert remaining == build_manifest(config, stage=DENOVO_SHOWDOWN, receipts=tmp_path / "mirror")["tasks"]
    assert len(remaining) == len(tasks) - 2
    reruns = [t for t in remaining if DENOVO_SHOWDOWN in Path(t["output_path"]).parts]
    assert len(reruns) == 2 and {t["dataset"] for t in reruns} == {legacy["dataset"], active["dataset"]}
    assert all(DENOVO_SHOWDOWN in Path(t["checkpoint_path"]).parts for t in reruns)
    assert not {t["output_path"] for t in tasks[:4]}.intersection(t["output_path"] for t in remaining)


def test_explicit_priors_share_training_rows_and_preserve_structure_histograms(tmp_path):
    from scripts.capacity_scaling.stage_explicit_priors import stage

    source = tmp_path / "natural"
    config = dict(load_config(EXPLICIT_PRIORS_CONFIG), source_M=8, fold_size=3, data_root=str(tmp_path / "priors"),
                  output_root=str(tmp_path / "out"), checkpoint_root=str(tmp_path / "checkpoints"))
    name = "mmseqs_natural_M8_n1"
    for arm in config["arms"].values():
        if "base_prior" in arm:
            arm["dataset_source"] = name
    rng = np.random.default_rng(123)
    tokens, states = rng.integers(0, 20, size=(2, 22, 24), dtype=np.uint8)
    folds = np.arange(13, 22).reshape(3, 3)
    for i in config["seed_indices"]:
        folder = source / cell_directory(name, i)
        for j, rows in enumerate([np.arange(1, 9), *folds]):
            path = folder / ("train.npz" if not j else f"holdout_F_pairwise_isolated_set{j - 1}.npz")
            write_archive(path, tokens[rows].ravel(), np.full(len(rows), 24, dtype=np.int32), rows, seq_ids=rows,
                          **({"component_ids": rows} if j else {}))
    labels = np.arange(22)
    labels[9:11] = [1, 2]
    np.savez(source / "partition.npz", train=np.arange(1, 13), labels=labels, folds=folds)
    db_path = source / "01_ingest.sqlite"
    states[11, 0] = 20
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("CREATE TABLE pool(id INTEGER PRIMARY KEY, tokens BLOB, z BLOB)")
        db.executemany("INSERT INTO pool VALUES (?, ?, ?)", (
            (j, tokens[j].tobytes(), None if j == 12 else states[j].tobytes()) for j in range(1, 22)
        ))
        db.commit()
    inventory = stage(config, source)
    assert inventory == stage(config, source)
    assert inventory["structured_M"] == {"0": 8, "1": 8, "2": 8}
    tasks = build_manifest(config)["tasks"]
    assert len(tasks) == 6 * 11 * 3
    assert {t["dataset"] for t in tasks} == set(config["arms"])
    for t in tasks:
        assert t["objective"] == "ar" and t["selection_tier"] == "F" and not t["holdout_H_paths"]
        assert t["gpus_per_task"] == 1 and t["rung"] in LADDER_RUNGS[:11]
        assert t["P_total"] == backbone_parameter_count(ladder_config(t["arch"], t["rung"], "ar", **t["model"]))
        arm = config["arms"][t["dataset"]]
        if "base_prior" in arm:
            prior = inventory["prior_artifacts"][t["dataset"]][str(t["seed_idx"])]
            assert t["base_prior_path"] == prior["path"] and prior["kind"] == arm["base_prior"]
            assert prior["n_params"] > 0 and prior["train_nll_bits"] > 0 and np.isfinite(prior["L_F"])
            assert Path(t["train_path"]) == source / cell_directory(name, t["seed_idx"]) / "train.npz"
        else:
            assert t["model"]["use_input_3di"] == arm["use_input_3di"]
    sample = {t["dataset"]: t for t in tasks if t["seed_idx"] == 0}
    assert sample["structure_baseline"]["train_path"] == sample["structural_3di"]["train_path"]
    aligned, shuffled = sample["structural_3di"], sample["structural_3di_shuffled"]
    for a, b in zip([aligned["train_path"], *aligned["holdout_F_paths"]],
                    [shuffled["train_path"], *shuffled["holdout_F_paths"]], strict=True):
        with np.load(a) as original, np.load(b) as twin:
            for key in ("tokens_flat", "seq_ids", "cluster_ids", "offsets"):
                np.testing.assert_array_equal(original[key], twin[key])
            x, y = (data["struct_3di_flat"].reshape(-1, 24) for data in (original, twin))
            assert x.max() < 20 and not np.array_equal(x, y)
            np.testing.assert_array_equal(np.sort(x, axis=1), np.sort(y, axis=1))
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("UPDATE pool SET z=NULL WHERE id=13")
        db.commit()
    with pytest.raises(ValueError, match="3Di"):
        stage(dict(config, data_root=str(tmp_path / "missing_structure")), source)
    Path(sample["unigram"]["base_prior_path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="sealed archive"):
        stage(config, source)
