"""Build staged capacity ladders and refine their measured turning zones."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import chain
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.backbones import (
    LADDER_RUNGS,
    backbone_parameter_count,
    build_adaptive_rungs_in_bracket,
    ladder_config,
)
from src.infosd.capacity_scaling.scaling_law import (
    aggregate_multiseed_rungs,
    estimate_saturation_scale,
    fit_continuous_capacity_surface,
    shared_width,
)
from src.infosd.capacity_scaling.study import (
    CONFIGS,
    DEFAULT_CONFIG,
    FROZEN_STUDIES,
    INDEX,
    JOINT_STUDIES,
    MIN_CALIBRATION_TOKENS,
    MOE_SWEEP,
    P0_STUDIES,
    UNSTAGEABLE,
    WAVES,
    cell_directory,
    completes_right_edge,
    gpu_allocation,
    load_config,
    moe_sweep_variants,
    read_sealed_json,
    seed_count,
    seed_token_bound,
    select_cells,
    staged_cells,
    study_cells,
    wave_seed_indices,
)
from src.infosd.capacity_scaling.trainer import compute_adaptive_schedule, valid_receipt
from src.infosd.core.io import write_json_with_sha256


TOP_RUNGS = LADDER_RUNGS[-3:]
HILL_SLOPE_DEPTHS = (12, 24, 48, 96)


def rung_counts(config):
    return {
        rung: backbone_parameter_count(ladder_config(config["arch"], rung, config["objective"]))
        for rung in LADDER_RUNGS
    }


def rung_stem(rung, model):
    # Expert variants share a rung, so the expert count keeps their receipts apart.
    return f"{rung}_experts{model['n_experts']}" if model and "n_experts" in model else rung


def receipt_path(root, config, name, seed_idx, rung, model=None):
    stem = rung_stem(rung, model)
    return root / cell_directory(name, seed_idx) / config["arch"] / config["objective"] / f"{stem}.json"


def make_task(config, cell, seed_idx, rung, p, d, slots_per_gpu, model=None):
    arch, objective = config["arch"], config["objective"]
    paths = [receipt_path(Path(config[root]), config, cell["name"], seed_idx, rung, model)
             for root in ("output_root", "checkpoint_root")]
    data = Path(config["data_root"]) / cell_directory(cell["name"], seed_idx)
    gpus, slots = gpu_allocation(p, d, slots_per_gpu)
    steps = compute_adaptive_schedule(d)["S_total"]
    return dict(
        dataset=cell["name"], role=cell["role"], benchmark=config["benchmark"], arch=arch,
        priority=0 if config["benchmark"] in P0_STUDIES else 1,
        objective=objective, rung=rung, model=model or {}, compile=p >= 1_000_000 or steps >= 1200,
        early_stop=True, seed=config["seed"] + seed_idx, seed_idx=seed_idx,
        train_path=str(data / "train.npz"),
        holdout_H_paths=[str(data / f"holdout_H_set{i}.npz") for i in range(3)],
        holdout_F_paths=[str(data / f"holdout_F_set{i}.npz") for i in range(3)],
        loader={"min_homolog_sequences": 8} if "alpha" not in cell else {},
        D=d, P_total=p, estimated_steps=steps, gpus_per_task=gpus, gpu_slots=slots,
        output_path=str(paths[0]), checkpoint_path=str(paths[1].with_suffix(".pt")),
    )


def ladder_receipts(root, config, cell, indices, rungs, measured, *, partial=False):
    rows = []
    for i in indices:
        for rung in rungs:
            path = receipt_path(root, config, cell["name"], i, rung)
            if not valid_receipt(path):
                if partial:
                    continue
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


def refinement_ladders(config, cells, inventory, root, spine):
    """Calibrate each cohort on its complete three-seed spines, even for a named subset."""
    cohorts = defaultdict(list)
    ladders = {}
    for cell in cells:
        name = cell["name"]
        if cell["role"] != "calibration" or name in inventory.get(UNSTAGEABLE, {}):
            continue
        measured = inventory.get(name, {})
        d = min(measured.values(), default=0)
        indices = range(seed_count(cell, d))
        if not indices or any(str(i) not in measured for i in indices):
            continue
        rows = ladder_receipts(root, config, cell, indices, spine, measured)
        ladders[name] = aggregate_multiseed_rungs(rows)
        if rows:
            cohorts[cell.get("alpha")].append(dict(
                dataset=name, D=d, cluster_counts={str(cell["n"]): cell["M"]}, rungs=ladders[name],
            ))
    widths = {alpha: shared_width(fit_continuous_capacity_surface(items)) for alpha, items in cohorts.items()}
    return ladders, widths


def turning_tasks(config, cell, measured, root, spine, *, fixed_width=None, rows=None):
    indices = range(seed_count(cell, min(measured.values(), default=0), turning=True))
    if not indices:
        return
    if rows is None:
        rows = ladder_receipts(root, config, cell, indices, spine, measured)
    if not rows:
        return
    fit = estimate_saturation_scale(rows, bootstrap_draws=0, fixed_width=fixed_width)
    if fit["status"] != "ok":
        return
    lo, hi = fit["turning_bracket"]
    for cfg in build_adaptive_rungs_in_bracket(config["arch"], lo, hi, spine.values()):
        p = backbone_parameter_count(cfg)
        if lo <= p <= hi:
            for i in indices:
                yield cfg.rung, p, i


def large_refinement(cell):
    return cell.get("n") in HILL_SLOPE_DEPTHS or (cell.get("M", 0) >= 512 and 12 <= cell["n"] <= 384)


def refinement_order(cell):
    return cell.get("n") not in HILL_SLOPE_DEPTHS, -cell.get("M", 0)


def hill_midpoint(cell):
    return cell["role"] == "calibration" and cell["n"] in HILL_SLOPE_DEPTHS


def base_order(cell, task):
    if hill_midpoint(cell):
        return 0, -cell["M"], cell["n"], LADDER_RUNGS.index(task["rung"]), task["seed_idx"]
    return 3 - completes_right_edge(cell) - (task["rung"] in TOP_RUNGS), -cell.get("M", 0)


def prioritize_early_spine(config, cells, tasks, inventory, root, spine):
    """Finish right-edge and censored ladders first in an explicit CATH study."""
    policy = config["early_spine"]
    upper = spine[policy["from_rung"]]
    threshold = spine[policy["censoring_rung"]]
    full = {c["name"] for c in select_cells(cells, names=policy["full_cells"])}
    pending = {t["dataset"] for t in tasks if t["P_total"] > threshold}
    front = set()
    for cell in cells:
        name = cell["name"]
        if name not in pending:
            continue
        if cell["M"] >= policy["right_edge_min_M"]:
            front.add(name)
            continue
        measured = inventory[name]
        indices = range(seed_count(cell, max(measured.values())))
        rows = ladder_receipts(root, config, cell, indices, spine, measured, partial=True)
        # Preserve the ordering when the first extension arrives, even if it resolves the knee.
        for top in sorted({r["P_total"] for r in rows if r["P_total"] >= threshold}):
            fit = estimate_saturation_scale([r for r in rows if r["P_total"] <= top], bootstrap_draws=0)
            if (fit["P_sat_lower_bound"] or 0) >= threshold:
                front.add(name)
                break

    def rank(task):
        p = task["P_total"]
        if task["dataset"] in front and p > threshold:
            return 0, p
        if p >= upper or task["dataset"] in full:
            return 1, p
        return 2, 0

    tasks.sort(key=rank)


def build_moe_sweep_manifest(config, *, receipts=None, slots_per_gpu=3, inventory=None):
    """Fixed-active expert sweeps: every variant keeps the base rung's active count and adds routed experts."""
    sweep = config[MOE_SWEEP]
    moe = dict(config, arch=sweep["arch"])
    if inventory is None:
        inventory = staged_cells(config)
    root = Path(receipts or config["output_root"])
    tasks = []
    for cell, rung, n_experts in moe_sweep_variants(config):
        measured = inventory.get(cell["name"], {})
        model = {"n_experts": n_experts}
        p = backbone_parameter_count(ladder_config(moe["arch"], rung, moe["objective"], **model))
        for i in sweep["seed_indices"]:
            if str(i) not in measured:
                raise ValueError(f"Stage {cell['name']}, seed {i} before building its expert sweep")
            if not valid_receipt(receipt_path(root, moe, cell["name"], i, rung, model)):
                tasks.append(make_task(moe, cell, i, rung, p, measured[str(i)], slots_per_gpu, model))
    return dict(benchmark=config["benchmark"], wave="all", stage=MOE_SWEEP, tasks=tasks)


def build_manifest(config, wave=None, *, stage="base", receipts=None, slots_per_gpu=3, inventory=None,
                   names=None, defer_unstaged=False):
    if stage == MOE_SWEEP:
        if wave is not None or names:
            raise ValueError("The expert sweep runs on its configured anchor cells")
        return build_moe_sweep_manifest(config, receipts=receipts, slots_per_gpu=slots_per_gpu, inventory=inventory)
    if stage not in ("base", "refine") or (wave is not None and wave not in WAVES):
        raise ValueError("Unknown stage or wave")
    if slots_per_gpu < 1 or (config["arch"], config["objective"]) != ("dense_transformer", "mlm_15"):
        raise ValueError("Expected dense MLM and at least one GPU slot")
    if inventory is None:
        inventory = staged_cells(config)
    root = Path(receipts or config["output_root"])
    cells = list(study_cells(config))
    selected = {c["name"] for c in select_cells(cells, wave, names)}
    seeds = wave_seed_indices(config, wave)
    unstageable = inventory.get(UNSTAGEABLE, {})
    spine = rung_counts(config)
    if stage == "refine":
        if wave == "ignition_gate":
            raise ValueError("Refine the full ladder after the ignition gate")
        ladders, widths = refinement_ladders(config, cells, inventory, root, spine)
    tasks, waiting, pending = [], [], []
    excluded = {}
    for cell in sorted(cells, key=lambda c: min(WAVES.index(w) for w in c["waves"])):
        name = cell["name"]
        if name not in selected:
            continue
        if name in unstageable:
            excluded[name] = unstageable[name]
            continue
        measured = inventory.get(name, {})
        if any(value < 1 for value in measured.values()):
            raise ValueError(f"Invalid staged residue count for {name}")
        d = seed_token_bound(cell, inventory)
        if cell["role"] == "calibration" and d < MIN_CALIBRATION_TOKENS:
            continue
        expected = {str(i) for i in range(seed_count(cell, d)) if i in seeds}
        if not expected <= measured.keys():
            if defer_unstaged:
                pending.append(name)
                continue
            if not measured:
                raise ValueError(f"Stage {name} before building its manifest")
            raise ValueError(f"Incomplete paired data inventory for {name}")
        if stage == "refine":
            variants = list(turning_tasks(config, cell, measured, root, spine,
                                          fixed_width=widths.get(cell.get("alpha")), rows=ladders.get(name)))
            if not variants:
                waiting.append(name)
        else:
            rungs = list(spine)
            if wave == "ignition_gate":
                rungs = rungs[: rungs.index(config[wave]["max_rung"]) + 1]
            variants = [(r, spine[r], i) for r in rungs for i in range(seed_count(cell, d))]
        for rung, p, i in variants:
            if i not in seeds:
                continue
            task = make_task(config, cell, i, rung, p, measured[str(i)], slots_per_gpu)
            if not valid_receipt(receipt_path(root, config, name, i, rung)):
                tasks.append(task)
    by_name = {c["name"]: c for c in cells}
    if stage == "refine":
        order = {name: (not large_refinement(c), *refinement_order(c)) for name, c in by_name.items()}
        tasks.sort(key=lambda task: order[task["dataset"]])
    elif "early_spine" in config:
        prioritize_early_spine(config, cells, tasks, inventory, root, spine)
    else:
        tasks.sort(key=lambda task: base_order(by_name[task["dataset"]], task))
    return dict(benchmark=config["benchmark"], wave=wave or "all", stage=stage,
                tasks=tasks, saturated_depth_cells=[], unrefined_cells=waiting, unstageable_cells=excluded,
                pending_staging=sorted(pending))


def interleave(*groups):
    """Distribute each study's tasks across a tied priority in proportion to its remaining ladder."""
    ranked = [
        ((i + 0.5) / len(tasks), task)
        for tasks in groups
        for i, task in enumerate(tasks)
    ]
    return [task for _, task in sorted(ranked, key=lambda entry: entry[0])]


def merge_wave(*groups):
    """Respect width and rung order across studies, interleaving only equal priorities."""
    return [
        task
        for key in sorted(set().union(*groups))
        for task in interleave(*(group.get(key, ()) for group in groups))
    ]


def joint_waves(config, base, refined, options, *, grouped=False):
    """Prioritize refinements, Hill midpoints, early base tasks and remaining fine fills."""
    waves = tuple(defaultdict(list) for _ in range(5))
    if config["benchmark"] not in P0_STUDIES or config["benchmark"] in FROZEN_STUDIES:
        return waves if grouped else ([], [], [], [], [])

    large, other, midpoints, early, late = waves
    cells = {cell["name"]: cell for cell in study_cells(config)}
    for task in refined:
        cell = cells[task["dataset"]]
        group = large if large_refinement(cell) else other
        group[refinement_order(cell)].append(task)

    ignition = set()
    if "ignition_gate" in config:
        ignition = {t["output_path"] for t in build_manifest(config, "ignition_gate", **options)["tasks"]}
    for task in base:
        cell = cells[task["dataset"]]
        if hill_midpoint(cell):
            midpoints[base_order(cell, task)].append(task)
        elif cell["role"] == "blind" or task["output_path"] in ignition:
            early[0, 0].append(task)
        elif cell["M"] >= 512 or "coarse_anchor" in cell["waves"]:
            early[1, -cell["M"]].append(task)
        else:
            late[-cell["M"]].append(task)
    return waves if grouped else tuple(merge_wave(wave) for wave in waves)


def build_joint_manifest(
    *, output_root, checkpoint_root, receipts=None, inventory_root=None, stage="refine", slots_per_gpu=3,
):
    if stage not in {"base", "refine"}:
        raise ValueError("Unknown joint manifest stage")
    output_root, checkpoint_root = Path(output_root), Path(checkpoint_root)
    receipts = Path(receipts) if receipts is not None else output_root
    waves = []
    milestones = {}
    for benchmark in JOINT_STUDIES:
        config = load_config(CONFIGS / f"{benchmark}_study.json")
        config.update(output_root=str(output_root / benchmark), checkpoint_root=str(checkpoint_root / benchmark))
        index = Path(inventory_root) / benchmark / INDEX if inventory_root is not None else None
        if index is None:
            inventory = staged_cells(config)
        elif benchmark in FROZEN_STUDIES and not index.exists():
            inventory = {}
        else:
            inventory = json.loads(index.read_text())
        if benchmark in FROZEN_STUDIES:
            milestones[benchmark] = {
                "frozen": True, "saturated_depth_cells": [], "unrefined_cells": [],
                "unstageable_cells": inventory.get(UNSTAGEABLE, {}), "pending_staging": [],
            }
            continue
        options = dict(receipts=receipts / benchmark, slots_per_gpu=slots_per_gpu, inventory=inventory,
                       defer_unstaged=True)
        base = build_manifest(config, **options)
        refined = build_manifest(config, stage="refine", **options) if stage == "refine" else {"tasks": []}
        waves.append(joint_waves(config, base["tasks"], refined["tasks"], options, grouped=True))
        milestones[benchmark] = {
            "saturated_depth_cells": base["saturated_depth_cells"],
            "unrefined_cells": refined.get("unrefined_cells", []),
            "unstageable_cells": base["unstageable_cells"],
            "pending_staging": base["pending_staging"],
        }
    tasks = list(chain.from_iterable(merge_wave(*wave) for wave in zip(*waves, strict=True)))
    return dict(benchmark="joint", wave="all", stage=stage, studies=milestones, tasks=tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", "--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--joint", action="store_true", help="Schedule active studies and report frozen study milestones")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--inventory-root", type=Path, help="Root of locally mirrored staged inventories for --joint")
    parser.add_argument("--wave", choices=WAVES)
    parser.add_argument("--cells", nargs="+", help="Cell names or suffixes such as M64_n128")
    parser.add_argument("--stage", choices=("base", "refine", MOE_SWEEP), default="base")
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.joint:
        if args.wave or args.cells or args.data_root or args.stage == MOE_SWEEP:
            parser.error("--joint uses each study's configured data root and Dense waves only")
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
                              slots_per_gpu=args.slots_per_gpu, names=args.cells)
    stem = f"{args.wave or ('cells' if args.cells else 'all')}_{args.stage}"
    write_json_with_sha256(args.output or Path(config["output_root"]) / "manifests" / f"{stem}.json", manifest)


if __name__ == "__main__":
    main()
