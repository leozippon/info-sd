"""Build staged capacity ladders and refine their measured turning zones."""

from __future__ import annotations

import argparse
from itertools import chain
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.backbones import (
    LADDER_RUNGS,
    backbone_parameter_count,
    build_adaptive_rungs_in_bracket,
    ladder_config,
)
from src.infosd.capacity_scaling.scaling_law import estimate_saturation_scale
from src.infosd.capacity_scaling.study import (
    DEFAULT_CONFIG,
    CONFIGS,
    GRID_WAVES,
    INDEX,
    JOINT_STUDIES,
    P0_STUDIES,
    UNSTAGEABLE,
    WAVES,
    cell_directory,
    gpu_allocation,
    load_config,
    read_sealed_json,
    seed_count,
    staged_cells,
    study_cells,
)
from src.infosd.capacity_scaling.trainer import compute_adaptive_schedule, valid_receipt
from src.infosd.core.io import write_json_with_sha256


def rung_counts(config):
    return {
        rung: backbone_parameter_count(ladder_config(config["arch"], rung, config["objective"]))
        for rung in LADDER_RUNGS
    }


def receipt_path(root, config, name, seed_idx, rung):
    return root / cell_directory(name, seed_idx) / config["arch"] / config["objective"] / f"{rung}.json"


def make_task(config, cell, seed_idx, rung, p, d, slots_per_gpu):
    arch, objective = config["arch"], config["objective"]
    data = Path(config["data_root"]) / cell_directory(cell["name"], seed_idx)
    gpus, slots = gpu_allocation(p, d, slots_per_gpu)
    steps = compute_adaptive_schedule(d)["S_total"]
    return dict(
        dataset=cell["name"], role=cell["role"], benchmark=config["benchmark"], arch=arch,
        objective=objective, rung=rung, model={}, compile=p >= 1_000_000 or steps >= 1200,
        early_stop=True, seed=config["seed"] + seed_idx, seed_idx=seed_idx,
        train_path=str(data / "train.npz"),
        holdout_H_paths=[str(data / f"holdout_H_set{i}.npz") for i in range(3)],
        holdout_F_paths=[str(data / f"holdout_F_set{i}.npz") for i in range(3)],
        loader={"min_homolog_sequences": 8} if "alpha" not in cell else {},
        D=d, P_total=p, estimated_steps=steps, gpus_per_task=gpus, gpu_slots=slots,
        output_path=str(receipt_path(Path(config["output_root"]), config, cell["name"], seed_idx, rung)),
        checkpoint_path=str(receipt_path(Path(config["checkpoint_root"]), config, cell["name"],
                                         seed_idx, rung).with_suffix(".pt")),
    )


def completed_ladder(root, config, cell, indices, rungs, measured):
    rows = []
    for i in indices:
        for rung in rungs:
            path = receipt_path(root, config, cell["name"], i, rung)
            if not valid_receipt(path):
                return []
            row = read_sealed_json(path)
            if (row["dataset"], row["arch"], row["objective"], row["rung"], row["seed_idx"]) != (
                cell["name"], config["arch"], config["objective"], rung, i,
            ):
                raise ValueError(f"Receipt identity mismatch for {cell['name']}/{rung}")
            if (row["seed"] != config["seed"] + i or row["D"] != measured[str(i)]
                    or row["P_total"] != rungs[rung]):
                raise ValueError(f"Receipt differs from the staged seed or spine for {cell['name']}/{rung}")
            rows.append(row)
    return rows


def saturation_cutoffs(config, cells, inventory, receipts, spine):
    """Cut depth-only schedules after two consecutive completed anchor depths agree."""
    cutoffs = {}
    previous = {}
    for cell in cells:
        if GRID_WAVES[0] not in cell["depth"]:
            continue
        key = cell.get("alpha"), cell["M"]
        depth = cell["n"]
        old = previous.get(key)
        previous[key] = depth, None
        measured = inventory.get(cell["name"])
        if not measured or key in cutoffs:
            continue
        k = seed_count(cell, max(measured.values()))
        rows = completed_ladder(receipts, config, cell, range(k), spine, measured)
        if not rows:
            continue
        fit = estimate_saturation_scale(rows, bootstrap_draws=0)
        if fit["status"] != "ok":
            continue
        previous[key] = depth, fit
        if old and old[1]:
            if (abs(fit["L_inf"] - old[1]["L_inf"]) < 0.012
                    and abs(math.log(fit["P_sat"] / old[1]["P_sat"])) < 0.10):
                cutoffs[key] = depth
    return cutoffs


def turning_tasks(config, cell, measured, root, spine):
    d = max(measured.values())
    base_seeds = seed_count(cell, d)
    turn_seeds = seed_count(cell, d, turning=True)
    rows = completed_ladder(root, config, cell, range(base_seeds), spine, measured)
    if not rows:
        return None
    fit = estimate_saturation_scale(rows, bootstrap_draws=0)
    if fit["status"] != "ok":
        return None
    lo, hi = fit["turning_bracket"]
    adaptive = {
        cfg.rung: backbone_parameter_count(cfg)
        for cfg in build_adaptive_rungs_in_bracket(config["arch"], lo, hi, spine.values())
    }
    knee = fit["P_sat"]
    candidates = {r: p for r, p in (spine | adaptive).items() if 0.5 * knee <= p <= 2.0 * knee}
    nearest = sorted(candidates, key=lambda r: abs(math.log(candidates[r] / knee)))
    turning = set(nearest[:3])
    # Ensure the sampled interval includes a rung on each side when available.
    if len(turning) == 3:
        for side in (lambda p: p < knee, lambda p: p >= knee):
            if not any(side(candidates[r]) for r in turning):
                opposite = next((r for r in nearest if side(candidates[r])), None)
                if opposite is not None:
                    turning.remove(nearest[2])
                    turning.add(opposite)
    for rung, p in adaptive.items():
        for i in range(turn_seeds if rung in candidates else base_seeds):
            yield rung, p, i
    for rung in spine:
        if rung in turning:
            for i in range(base_seeds, turn_seeds):
                yield rung, spine[rung], i


def build_manifest(config, wave=None, *, stage="base", receipts=None, slots_per_gpu=3, inventory=None):
    if stage not in ("base", "refine") or (wave is not None and wave not in WAVES):
        raise ValueError("Unknown stage or wave")
    if slots_per_gpu < 1 or (config["arch"], config["objective"]) != ("dense_transformer", "mlm_15"):
        raise ValueError("Expected dense MLM and at least one GPU slot")
    if inventory is None:
        inventory = staged_cells(config)
    root = Path(receipts or config["output_root"])
    cells = list(study_cells(config))
    unstageable = inventory.get(UNSTAGEABLE, {})
    spine = rung_counts(config)
    cutoffs = saturation_cutoffs(
        config, [c for c in cells if "depth" in c and c["name"] not in unstageable], inventory, root, spine
    )
    tasks, skipped, waiting = [], [], []
    excluded = {}
    for cell in sorted(cells, key=lambda c: min(WAVES.index(w) for w in c["waves"])):
        name = cell["name"]
        if wave is not None and wave not in cell["waves"]:
            continue
        if name in unstageable:
            excluded[name] = unstageable[name]
            continue
        if "depth" in cell and cell["n"] > cutoffs.get((cell.get("alpha"), cell["M"]), math.inf):
            if wave != "ignition_gate" and not cell["breadth"]:
                skipped.append(name)
                continue
        if name not in inventory:
            raise ValueError(f"Stage {name} before building its manifest")
        measured = inventory[name]
        expected = range(seed_count(cell, max(measured.values()), turning=True))
        if not set(map(str, expected)) <= measured.keys() or any(d < 1 for d in measured.values()):
            raise ValueError(f"Incomplete paired data inventory for {name}")
        d = max(measured.values())
        if stage == "refine":
            if wave == "ignition_gate":
                raise ValueError("Refine the full ladder after the ignition gate")
            variants = list(turning_tasks(config, cell, measured, root, spine))
            if not variants:
                waiting.append(name)
        else:
            rungs = list(spine)
            if wave == "ignition_gate":
                rungs = rungs[: rungs.index(config[wave]["max_rung"]) + 1]
            variants = [(r, spine[r], i) for r in rungs for i in range(seed_count(cell, d))]
        for rung, p, i in variants:
            task = make_task(config, cell, i, rung, p, measured[str(i)], slots_per_gpu)
            if not valid_receipt(receipt_path(root, config, name, i, rung)):
                tasks.append(task)
    return dict(benchmark=config["benchmark"], wave=wave or "all", stage=stage,
                tasks=tasks, saturated_depth_cells=skipped, unrefined_cells=waiting, unstageable_cells=excluded)


def interleave(first, second):
    """Distribute each study's tasks across the wave in proportion to its remaining ladder."""
    ranked = [
        ((i + 0.5) / len(tasks), task)
        for tasks in (first, second)
        for i, task in enumerate(tasks)
    ]
    return [task for _, task in sorted(ranked, key=lambda entry: entry[0])]


def build_joint_manifest(
    *, output_root, checkpoint_root, receipts=None, inventory_root=None, stage="refine", slots_per_gpu=3,
):
    if stage not in {"base", "refine"}:
        raise ValueError("Unknown joint manifest stage")
    output_root, checkpoint_root = Path(output_root), Path(checkpoint_root)
    receipts = Path(receipts) if receipts is not None else output_root
    waves = {}
    milestones = {}
    for benchmark in JOINT_STUDIES:
        config = load_config(CONFIGS / f"{benchmark}_study.json")
        config.update(output_root=str(output_root / benchmark), checkpoint_root=str(checkpoint_root / benchmark))
        inventory = (
            json.loads((Path(inventory_root) / benchmark / INDEX).read_text())
            if inventory_root is not None else staged_cells(config)
        )
        options = dict(receipts=receipts / benchmark, slots_per_gpu=slots_per_gpu, inventory=inventory)
        base = build_manifest(config, **options)
        refined = build_manifest(config, stage="refine", **options) if stage == "refine" else {"tasks": []}
        cells = {cell["name"]: cell["waves"] for cell in study_cells(config)}
        ignition = []
        if "ignition_gate" in config:
            ignition = build_manifest(config, "ignition_gate", **options)["tasks"]
        covered = {task["output_path"] for task in ignition}
        early, late = [], []
        for task in base["tasks"]:
            if task["output_path"] in covered:
                continue
            membership = cells[task["dataset"]]
            (early if "coarse_anchor" in membership or "blind" in membership else late).append(task)
        early.sort(key=lambda task: task["role"] != "blind")
        waves[benchmark] = (refined["tasks"], ignition + early, late)
        milestones[benchmark] = {
            "saturated_depth_cells": base["saturated_depth_cells"],
            "unrefined_cells": refined.get("unrefined_cells", []),
            "unstageable_cells": base["unstageable_cells"],
        }
    left, right = (waves[benchmark] for benchmark in P0_STUDIES)
    tasks = list(chain.from_iterable(interleave(a, b) for a, b in zip(left, right, strict=True)))
    tasks.extend(chain.from_iterable(waves[JOINT_STUDIES[-1]]))
    return dict(benchmark="joint", wave="all", stage=stage, studies=milestones, tasks=tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", "--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--joint", action="store_true", help="Build both P0 studies and the P1 study")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--inventory-root", type=Path, help="Root of locally mirrored staged inventories for --joint")
    parser.add_argument("--wave", choices=WAVES)
    parser.add_argument("--stage", choices=("base", "refine"), default="base")
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.joint:
        if args.wave or args.data_root:
            parser.error("--joint uses each study's configured data root and all waves")
        root = args.output_root or Path("results/capacity_scaling")
        manifest = build_joint_manifest(
            output_root=root, checkpoint_root=args.checkpoint_root or Path("checkpoints/capacity_scaling"),
            receipts=args.receipts, inventory_root=args.inventory_root, stage=args.stage,
            slots_per_gpu=args.slots_per_gpu,
        )
        write_json_with_sha256(args.output or root / "manifests" / "joint_priority.json", manifest)
        return
    if args.inventory_root:
        parser.error("--inventory-root requires --joint")
    config = load_config(args.study)
    for key in ("data_root", "output_root", "checkpoint_root"):
        if path := getattr(args, key):
            config[key] = str(path)
    manifest = build_manifest(config, args.wave, stage=args.stage, receipts=args.receipts,
                              slots_per_gpu=args.slots_per_gpu)
    stem = f"{args.wave or 'all'}_{args.stage}"
    write_json_with_sha256(args.output or Path(config["output_root"]) / "manifests" / f"{stem}.json", manifest)


if __name__ == "__main__":
    main()
