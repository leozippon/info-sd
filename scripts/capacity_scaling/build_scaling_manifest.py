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
    MOE_SWEEP,
    P0_STUDIES,
    UNSTAGEABLE,
    WAVES,
    cell_directory,
    completes_right_edge,
    gpu_allocation,
    is_priority_task,
    load_config,
    moe_sweep_variants,
    read_sealed_json,
    seed_count,
    select_cells,
    staged_cells,
    study_cells,
    wave_seed_indices,
)
from src.infosd.capacity_scaling.trainer import compute_adaptive_schedule, valid_receipt
from src.infosd.core.io import write_json_with_sha256


TOP_RUNGS = LADDER_RUNGS[-3:]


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


def saturation_cutoffs(config, cells, inventory, receipts, spine):
    """Cut depth-only schedules after two consecutive completed anchor depths agree."""
    # All three studies require complete schedules, even past a flat depth slice.
    if "alphas" in config or "early_spine" in config or config.get("benchmark") == "mmseqs_natural":
        return {}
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
        rows = ladder_receipts(receipts, config, cell, range(k), spine, measured)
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
    rows = ladder_receipts(root, config, cell, range(base_seeds), spine, measured)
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


def prioritize_early_spine(config, cells, tasks, inventory, root, spine):
    """Finish CATH right-edge and censored ladders before other promoted work."""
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
        # Preserve the promotion when the first extension arrives, even if it resolves the knee.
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
    for task in tasks:
        if rank(task)[0] < 2:
            task["priority"] = "P0"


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
    cutoffs = saturation_cutoffs(
        config, [c for c in cells if "depth" in c and c["name"] not in unstageable], inventory, root, spine
    )
    tasks, skipped, waiting, pending = [], [], [], []
    excluded = {}
    for cell in sorted(cells, key=lambda c: min(WAVES.index(w) for w in c["waves"])):
        name = cell["name"]
        if name not in selected:
            continue
        if name in unstageable:
            excluded[name] = unstageable[name]
            continue
        if "depth" in cell and cell["n"] > cutoffs.get((cell.get("alpha"), cell["M"]), math.inf):
            if wave != "ignition_gate" and not cell["breadth"]:
                skipped.append(name)
                continue
        measured = inventory.get(name, {})
        d = max(measured.values(), default=0)
        expected = {str(i) for i in range(seed_count(cell, d, turning=True)) if i in seeds}
        if any(value < 1 for value in measured.values()):
            raise ValueError(f"Invalid staged residue count for {name}")
        if not expected <= measured.keys():
            if defer_unstaged:
                pending.append(name)
                continue
            if not measured:
                raise ValueError(f"Stage {name} before building its manifest")
            raise ValueError(f"Incomplete paired data inventory for {name}")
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
            if i not in seeds:
                continue
            task = make_task(config, cell, i, rung, p, measured[str(i)], slots_per_gpu)
            if not valid_receipt(receipt_path(root, config, name, i, rung)):
                tasks.append(task)
    if stage == "base" and "early_spine" in config:
        prioritize_early_spine(config, cells, tasks, inventory, root, spine)
    elif edge := {c["name"] for c in cells if completes_right_edge(c)}:
        tasks.sort(key=lambda task: 2 - (task["dataset"] in edge) - (task["rung"] in TOP_RUNGS))
    return dict(benchmark=config["benchmark"], wave=wave or "all", stage=stage,
                tasks=tasks, saturated_depth_cells=skipped, unrefined_cells=waiting, unstageable_cells=excluded,
                pending_staging=sorted(pending))


def interleave(*groups):
    """Distribute each study's tasks across the wave in proportion to its remaining ladder."""
    ranked = [
        ((i + 0.5) / len(tasks), task)
        for tasks in groups
        for i, task in enumerate(tasks)
    ]
    return [task for _, task in sorted(ranked, key=lambda entry: entry[0])]


def joint_waves(config, base, refined, options):
    """Group tasks by unlocked refinements, early spine, fine fill and deferred work."""
    if config["benchmark"] not in P0_STUDIES:
        promoted = [t for t in base if is_priority_task(t)]
        deferred = list(refined) + [t for t in base if not is_priority_task(t)]
        return [], promoted, [], deferred

    cells = {cell["name"]: cell for cell in study_cells(config)}
    ignition = []
    if "ignition_gate" in config:
        ignition = build_manifest(config, "ignition_gate", **options)["tasks"]
    covered = {task["output_path"] for task in ignition}
    early, late = [], []
    for task in base:
        if task["output_path"] in covered:
            continue
        cell = cells[task["dataset"]]
        finish_edge = completes_right_edge(cell) or (
            config["benchmark"] == "mmseqs_natural" and task["rung"] in TOP_RUNGS
        )
        if finish_edge or "coarse_anchor" in cell["waves"] or cell["role"] == "blind":
            early.append(task)
        else:
            late.append(task)
    early.sort(key=lambda task: task["role"] != "blind")
    return refined, ignition + early, late, []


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
        inventory = (
            json.loads((Path(inventory_root) / benchmark / INDEX).read_text())
            if inventory_root is not None else staged_cells(config)
        )
        options = dict(receipts=receipts / benchmark, slots_per_gpu=slots_per_gpu, inventory=inventory)
        # MMseqs2 publishes each new cell one seed at a time during grid expansion.
        options["defer_unstaged"] = benchmark == "mmseqs_natural"
        base = build_manifest(config, **options)
        refined = build_manifest(config, stage="refine", **options) if stage == "refine" else {"tasks": []}
        waves.append(joint_waves(config, base["tasks"], refined["tasks"], options))
        milestones[benchmark] = {
            "saturated_depth_cells": base["saturated_depth_cells"],
            "unrefined_cells": refined.get("unrefined_cells", []),
            "unstageable_cells": base["unstageable_cells"],
            "pending_staging": base["pending_staging"],
        }
    tasks = list(chain.from_iterable(interleave(*wave) for wave in zip(*waves, strict=True)))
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
