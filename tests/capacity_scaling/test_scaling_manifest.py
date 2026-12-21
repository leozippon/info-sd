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
from scripts.capacity_scaling.run_spot_queue import run_queue
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS, backbone_parameter_count, ladder_config
from src.infosd.capacity_scaling.study import (
    CONFIGS,
    INDEX,
    JOINT_STUDIES,
    MIN_CALIBRATION_TOKENS,
    MMSEQS_CONFIG,
    MOE_SWEEP,
    P0_STUDIES,
    cell_directory,
    completes_right_edge,
    gpu_allocation,
    is_priority_task,
    load_config,
    seed_count,
    study_cells,
    synthetic_pool_config,
)
from src.infosd.core.io import write_json_with_sha256


def test_aligned_studies_and_rounding():
    assert len(list(CONFIGS.glob("*.json"))) == 3
    for path in CONFIGS.glob("*.json"):
        cfg = load_config(path)
        cells = list(study_cells(cfg))
        a = [c for c in cells if c.get("alpha") in (None, 0.5) and "M" in c]
        depths = [1, 4, 8, 16, 32, 64, 128, 256, 512]
        assert cfg["grid"]["breadth_depths"] == depths
        assert cfg["grid"]["depth_widths"] == [512, 1024, 2048]
        for n in depths:
            assert sorted(c["M"] for c in a if c["n"] == n and c["breadth"]) == [
                8, 16, 32, 64, 128, 256, 512, 1024, 2048,
            ]
        retained = {(c["M"], c["n"]) for c in a if c["n"] > 512}
        assert retained == ({(m, n) for m in (16, 64, 256) for n in (1024, 2048)} if "alphas" in cfg else set())
        assert len(cells) == {"synthetic_benchmark": 261, "mmseqs_natural": 92, "cath_pfam_benchmark": 81}[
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
        length = synthetic_pool_config(config, c["alpha"]).seq_len if "alpha" in c else 256
        d = c["budget"] if "budget" in c else 42_000_000 if "pruned_from" in c else c["M"] * c["n"] * length
        inventory[name] = {str(i): d + (i if name.startswith("mmseqs_natural") else 0) for i in range(3)}
    write_json_with_sha256(Path(config["data_root"]) / INDEX, inventory)
    return config, cells, inventory


def publish_ladder(config, cell, d, indices, *, knee=13e6, level=3.0, rungs=LADDER_RUNGS):
    for i in indices:
        for rung, p in rung_counts(config).items():
            if rung not in rungs:
                continue
            y = level + 0.06 * np.logaddexp(0, math.log(knee / p) / 0.5)
            path = receipt_path(Path(config["output_root"]), config, cell["name"], i, rung)
            write_json_with_sha256(path, dict(
                dataset=cell["name"], seed_idx=i, seed=config["seed"] + i,
                arch=config["arch"], objective=config["objective"], rung=rung,
                P_total=p, D=d[str(i)], L_H_cal=float(y) + i * 0.001, L_F_cal=4.1, SE_3=0.0003,
                cluster_counts=[cell["n"]] * cell["M"] if "M" in cell else {"2048": 1, "1024": 1, "64": 1, "1": 1},
                config=dict(role=cell["role"]),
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
    # Right-edge cells and the three top rungs lead the queue, right-edge top rungs first.
    edge = {name for name, c in cells.items() if completes_right_edge(c)}
    assert edge == {"blind_natural_64x", "blind_natural_128x", *(n for n in cells if "_M512_" in n or "_M1024_" in n
                                                                  or "_M2048_" in n)}
    ranks = [2 - (t["dataset"] in edge) - (t["rung"] in LADDER_RUNGS[-3:]) for t in tasks]
    assert ranks == sorted(ranks) and set(ranks) == {0, 1, 2}
    assert by_name.keys() == {name for name in cells if min(inventory[name].values()) >= MIN_CALIBRATION_TOKENS}
    assert all(len(group) == 3 * len(LADDER_RUNGS) for group in by_name.values())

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
        return {"collapse": {"params": {"w": alpha - 0.3}}} if alpha != 0.7 else {}

    def estimate(rows, *, bootstrap_draws, fixed_width):
        widths[cells[rows[0]["dataset"]]["alpha"]] = fixed_width
        return {"status": "refused_unidentified"}

    monkeypatch.setattr(build_scaling_manifest, "fit_continuous_capacity_surface", surface)
    monkeypatch.setattr(build_scaling_manifest, "estimate_saturation_scale", estimate)
    build_manifest(config, stage="refine", names=complete[1:])
    assert widths == {0.5: 0.2, 0.7: None, 1.0: 0.25}


def test_cath_censored_and_right_edge_extensions_lead_only_within_priority_two(tmp_path):
    config, cells, inventory = staged_config(tmp_path, CONFIGS / "cath_pfam_benchmark_study.json")
    censored, edge, small = (
        f"cath_pfam_benchmark_{suffix}" for suffix in ("M256_n256", "M1024_n128", "M64_n128")
    )
    prefix = LADDER_RUNGS[:LADDER_RUNGS.index("p184m") + 1]
    publish_ladder(config, cells[censored], inventory[censored], range(3), knee=250e6, rungs=prefix)
    publish_ladder(config, cells[small], inventory[small], range(3), knee=1e6, rungs=prefix)

    def cath_tasks():
        base = build_manifest(config, names=[small, censored, edge])
        *first, deferred = build_scaling_manifest.joint_waves(config, base["tasks"], [], {})
        assert not any(first) and all(t["priority"] == 1 for t in deferred)
        assert not is_priority_task(dict(deferred[0], priority="P0"))
        return deferred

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
    dense = [t for t in before["tasks"] if t["benchmark"] == synthetic and t["arch"] == "dense_transformer"]
    synthetic_cells = studies[synthetic][1]
    assert len(synthetic_cells) == 261 and {c["alpha"] for c in synthetic_cells.values()} == {0.5, 0.7, 1.0}
    assert {(t["dataset"], t["seed_idx"], t["rung"]) for t in dense} == {
        (name, seed, rung) for name in synthetic_cells if min(studies[synthetic][2][name].values()) >= MIN_CALIBRATION_TOKENS
        for seed in range(3) for rung in LADDER_RUNGS
    }
    assert all(t["D"] == 384 * synthetic_cells[t["dataset"]]["M"] * synthetic_cells[t["dataset"]]["n"] for t in dense)
    assert len({t["dataset"] for t in before["tasks"] if t["role"] == "blind"}) == 11
    assert {t["arch"] for t in before["tasks"]} == {"dense_transformer"}

    for benchmark, name in ((natural, f"{natural}_M512_n32"), (synthetic, f"{synthetic}_alpha_0p5_M64_n128"),
                            (p1, f"{p1}_M1024_n128")):
        config, cells, inventory = studies[benchmark]
        cell, measured = cells[name], inventory[name]
        publish_ladder(config, cell, measured, range(seed_count(cell, max(measured.values()))))
    config, cells, inventory = studies[synthetic]
    name = f"{synthetic}_alpha_0p5_M512_n256"
    publish_ladder(config, cells[name], inventory[name], range(3))
    after = build_joint_manifest(**opts)
    tasks = after["tasks"]
    refinement = [i for i, t in enumerate(tasks) if t["benchmark"] in P0_STUDIES and t["rung"] not in LADDER_RUNGS]
    assert refinement == list(range(len(refinement)))
    assert {tasks[i]["benchmark"] for i in refinement} == set(P0_STUDIES)
    assert {tasks[i]["dataset"] for i in refinement[:3]} <= {f"{natural}_M512_n32", name}
    order = [tasks[i]["dataset"].endswith("_M64_n128") for i in refinement]
    assert order == sorted(order) and any(order)
    assert [t["priority"] for t in tasks] == sorted(t["priority"] for t in tasks)
    assert all(t["priority"] == int(t["benchmark"] == p1) for t in tasks)
    assert any(t["priority"] == 1 and t["rung"] not in LADDER_RUNGS for t in tasks)
    assert all(t["D"] >= MIN_CALIBRATION_TOKENS for t in tasks)
    # Even when consecutive depth anchors agree, all synthetic replicates stay in the queue.
    assert not after["studies"][synthetic]["saturated_depth_cells"]
    assert sum(t["dataset"] == f"{synthetic}_alpha_0p5_M16_n256" for t in tasks) == 3 * len(LADDER_RUNGS)
    waves = [[], [], []]
    rungs = rung_counts(config)
    ignition_limit = rungs[config["ignition_gate"]["max_rung"]]
    for t in tasks[len(refinement):]:
        name = t["benchmark"]
        cell = studies[name][1][t["dataset"]]
        if name == p1:
            waves[2].append(t)
            continue
        membership = cell["waves"]
        early = any(w in membership for w in ("blind", "coarse_anchor")) or (
            "ignition_gate" in membership and t["P_total"] <= ignition_limit
        ) or (
            name == natural and (cell["M"] >= 512 or t["rung"] in LADDER_RUNGS[-3:])
        )
        waves[0 if early else 1].append(t)
    assert tasks[len(refinement):] == sum(waves, [])
    for wave in waves[:2]:
        assert {t["benchmark"] for t in wave} == set(P0_STUDIES)
    pending = waves[1][0]
    assert run_queue([waves[2][0], pending], range(4), dry_run=True) == [pending["output_path"]]
    write_json_with_sha256(Path(pending["output_path"]), {"complete": True})
    assert run_queue([waves[2][0], pending], range(4), dry_run=True) == [waves[2][0]["output_path"]]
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
    for study in (p1, synthetic):
        staged = studies[study][2]
        del staged[next(name for name in staged if name.endswith("_M256_n32"))]
        write_json_with_sha256(local / study / INDEX, staged)
    partial = build_joint_manifest(**opts, stage="base")
    for study in (p1, synthetic):
        assert len(partial["studies"][study]["pending_staging"]) == 1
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
