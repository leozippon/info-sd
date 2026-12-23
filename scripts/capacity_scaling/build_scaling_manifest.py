"""Build staged capacity ladders and refine their measured turning zones."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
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
from src.infosd.capacity_scaling.evaluator import rescore_singleton_receipt_on_F
from src.infosd.capacity_scaling.scaling_law import (
    TOP_RUNGS,
    aggregate_multiseed_rungs,
    complete_spine_prefix,
    estimate_saturation_scale,
    fit_continuous_capacity_surface,
    ladder_loss_key,
    pruned_top_rungs,
    shared_width,
)
from src.infosd.capacity_scaling.study import (
    CLUSTERED_STUDIES,
    CONFIGS,
    CROSS_DOMAIN,
    DEFAULT_CONFIG,
    DENOVO_SHOWDOWN,
    F_ONLY_STUDIES,
    FROZEN_STUDIES,
    INDEX,
    JOINT_STUDIES,
    MIN_CALIBRATION_TOKENS,
    MOE_SWEEP,
    SINGLETON_CONTROL,
    UNSTAGEABLE,
    WAVES,
    base_rungs,
    cell_directory,
    extra_f_paths,
    fold_paths,
    gpu_allocation,
    load_config,
    moe_sweep_variants,
    seed_count,
    seed_token_bound,
    select_cells,
    staged_cells,
    study_cells,
    wave_seed_indices,
)
from src.infosd.capacity_scaling.trainer import MIN_COMPILE_PARAMETERS, compute_adaptive_schedule, valid_receipt
from src.infosd.core.io import write_json_with_sha256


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
    data = Path(config["data_root"]) / cell_directory(cell.get("dataset_source", cell["name"]), seed_idx)
    gpus, slots = gpu_allocation(p, d, slots_per_gpu)
    steps = compute_adaptive_schedule(d, **config.get("schedule", {}))["S_total"]
    task = dict(
        dataset=cell["name"], role=cell["role"], benchmark=config["benchmark"], arch=arch,
        priority=0 if config["benchmark"] in CLUSTERED_STUDIES else 1,
        objective=objective, rung=rung, model=model or {}, compile=p >= MIN_COMPILE_PARAMETERS,
        early_stop=True, seed=config["seed"] + seed_idx, seed_idx=seed_idx,
        train_path=str(data / "train.npz"),
        holdout_H_paths=fold_paths(data, "H"), holdout_F_paths=fold_paths(data, "F"),
        loader={"min_homolog_sequences": 8} if "alpha" not in cell else {},
        D=d, P_total=p, estimated_steps=steps, gpus_per_task=gpus, gpu_slots=slots,
        output_path=str(paths[0]), checkpoint_path=str(paths[1].with_suffix(".pt")),
    )
    return task


def _benchmark_task(task, showdown):
    task["save_final_checkpoint"] = True
    task["final_checkpoint_path"] = str(Path(task["checkpoint_path"]).with_suffix(".final.pt"))
    task["eval_benchmarks"] = {key: showdown[key] for key in ("megascale_path", "proteingym_path")}
    if showdown.get("exact_variant_pll"):
        task["eval_benchmarks"]["exact_variant_pll"] = True


def ladder_receipts(root, config, cell, indices, rungs, measured, *, partial=False):
    rows = []
    for i in indices:
        for rung in rungs:
            path = receipt_path(root, config, cell["name"], i, rung)
            if not valid_receipt(path):
                if partial:
                    continue
                return []
            row = json.loads(path.read_text())
            if (row["dataset"], row["arch"], row["objective"], row["rung"], row["seed_idx"]) != (
                cell["name"], config["arch"], config["objective"], rung, i,
            ):
                raise ValueError(f"Receipt identity mismatch for {cell['name']}/{rung}")
            if (row["seed"] != config["seed"] + i or row["D"] != measured[str(i)]
                    or row["P_total"] != rungs[rung]):
                raise ValueError(f"Receipt differs from the staged seed or spine for {cell['name']}/{rung}")
            rows.append(row)
    return rows


@dataclass
class Spine:
    received: set
    rows: list
    fit: dict
    pruned: tuple


def read_spine(root, config, cell, spine, measured):
    indices = range(seed_count(cell, min(measured.values())))
    rows = ladder_receipts(root, config, cell, indices, spine, measured, partial=True)
    received = {(r["rung"], r["seed_idx"]) for r in rows}
    loss_key = ladder_loss_key(cell)
    if cell["role"] == SINGLETON_CONTROL:
        rows = [rescore_singleton_receipt_on_F(row) for row in rows]
    aggregated = aggregate_multiseed_rungs(rows, loss_key=loss_key)
    prefix = complete_spine_prefix(aggregated, loss_key=loss_key)
    if cell["role"] == "blind" and len(prefix) < len(spine):
        prefix = []
    fit = estimate_saturation_scale(prefix, bootstrap_draws=0, loss_key=loss_key)
    return Spine(received, prefix, fit, pruned_top_rungs(cell, aggregated, fit=fit))


def refinement_ladders(config, cells, inventory, root, spine, *, cache=None):
    """Calibrate each cohort on its fully paired prefixes, even for a named subset."""
    if cache is None:
        cache = {}
    cohorts = defaultdict(list)
    ladders = {}
    for cell in cells:
        name = cell["name"]
        if cell["role"] != "calibration" or name in inventory.get(UNSTAGEABLE, {}):
            continue
        measured = inventory.get(name, {})
        d = seed_token_bound(cell, inventory)
        indices = range(seed_count(cell, d))
        if not indices or any(str(i) not in measured for i in indices):
            continue
        if name not in cache:
            cache[name] = read_spine(root, config, cell, spine, measured)
        ladder = cache[name]
        ladders[name] = ladder.rows
        if ladder.rows and ladder.fit["status"] != "refused_insufficient_rungs":
            cohorts[cell.get("alpha")].append(dict(
                dataset=name, D=d, cluster_counts={str(cell["n"]): cell["M"]}, rungs=ladder.rows,
                status=ladder.fit["status"],
            ))
    widths = {alpha: shared_width(fit_continuous_capacity_surface(items)) for alpha, items in cohorts.items()}
    return ladders, widths


def turning_tasks(config, cell, measured, root, spine, *, fixed_width=None, rows=None, preliminary=None):
    indices = range(seed_count(cell, min(measured.values(), default=0), turning=True))
    if not indices:
        return
    if rows is None:
        rows = ladder_receipts(root, config, cell, indices, spine, measured)
    if not rows:
        return
    if cell["role"] == SINGLETON_CONTROL:
        fixed_width = None  # The shared width belongs to the H calibration surface.
    fit = preliminary
    if fit is None or fixed_width is not None:
        fit = estimate_saturation_scale(rows, bootstrap_draws=0, fixed_width=fixed_width,
                                        loss_key=ladder_loss_key(cell))
    if fit["status"] != "ok" and preliminary is not None:
        fit = preliminary
    if fit["status"] != "ok":
        return
    lo, hi = fit["turning_bracket"]
    for cfg in build_adaptive_rungs_in_bracket(config["arch"], lo, hi, spine.values()):
        p = backbone_parameter_count(cfg)
        if lo <= p <= hi:
            for i in indices:
                yield cfg.rung, p, i


ROLE_PRIORITY = {"blind": 0, SINGLETON_CONTROL: 1, "calibration": 2}


def refinement_order(cell, task):
    """Sweep each parameter scale through blind, singleton control and calibration cells."""
    return (task["P_total"], ROLE_PRIORITY[cell["role"]], cell.get("D", task["D"]),
            cell.get("M", 0), cell.get("n", 0), task["seed_idx"])


def base_order(cell, task):
    return task["rung"] in TOP_RUNGS, *refinement_order(cell, task)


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


def estimate_manifest_gpu_hours(tasks):
    """Nominal full-budget device hours at 100 TFLOP/s, 6 P per train token.

    B_tok is global across ranks. This work estimate excludes startup, evaluation,
    hardware utilization differences and early stopping.
    """
    hours = 0.0
    for task in tasks:
        schedule = compute_adaptive_schedule(task["D"], **task.get("schedule", {}))
        tokens = schedule["B_tok"] * task.get("estimated_steps", schedule["S_total"])
        hours += 6 * task["P_total"] * tokens / (100e12 * 3600)
    return hours


def _singleton_task(task, extra):
    task["selection_tier"] = "F"
    if extra:
        task["extra_holdout_F_paths"] = extra
        if "F_denovo" in extra:
            task.setdefault("loader", {})["min_extra_holdout_sequences"] = 4
    if task["objective"] == "ar":
        isolated = extra.get("F_pairwise_isolated")
        task.update(holdout_H_paths=[], require_disjoint_F_clusters=bool(isolated))
        if isolated:
            task["holdout_F_paths"] = isolated
    return task


def _reference_tasks(config, cell, measured, root, slots_per_gpu, extras):
    reference = config["singleton_ar_reference"]
    ar = dict(config, objective=reference["objective"])
    counts = rung_counts(ar)
    for rung in base_rungs(cell)[:LADDER_RUNGS.index(reference["max_rung"]) + 1]:
        for i in reference["seed_indices"]:
            if valid_receipt(receipt_path(root, ar, cell["name"], i, rung)):
                continue
            task = make_task(ar, cell, i, rung, counts[rung], measured[str(i)], slots_per_gpu)
            yield _singleton_task(task, extras[i])


def _has_benchmark_eval(path):
    return valid_receipt(path) and "benchmark_eval" in json.loads(path.read_text())


def _showdown_target(study, root, cell, i, rung):
    """Protect both the configured output and any separately mirrored receipt."""
    relative = receipt_path(Path(), study, cell["name"], i, rung)
    checkpoint = (Path(study["checkpoint_root"]) / relative).with_suffix(".pt")
    final_checkpoint = checkpoint.with_suffix(".final.pt")
    roots = {root, Path(study["output_root"])}
    complete = any(valid_receipt(path / relative) for path in roots)
    if complete and (final_checkpoint.is_file() or any(
            valid_receipt((path / relative).with_suffix(".benchmarks.npz")) or _has_benchmark_eval(path / relative)
            for path in roots)):
        return None
    if any(valid_receipt(path / DENOVO_SHOWDOWN / relative) for path in roots):
        return None
    if not complete and final_checkpoint.is_file() and checkpoint.is_file():
        return study  # Interrupted between final weight publication and receipt sealing.
    if checkpoint.exists() or final_checkpoint.exists() or any((path / relative).exists() for path in roots):
        return dict(study, **{key: str(Path(study[key]) / DENOVO_SHOWDOWN)
                             for key in ("output_root", "checkpoint_root")})
    return study


def build_denovo_showdown_manifest(config, *, receipts=None, slots_per_gpu=3, inventory=None, defer_unstaged=False):
    """Fill clustered anchors without replacing sealed receipts or active checkpoints."""
    if DENOVO_SHOWDOWN not in config:
        raise ValueError("The study has no de novo showdown settings")
    policy = config[DENOVO_SHOWDOWN]
    root = Path(receipts or config["output_root"])
    inventory = staged_cells(config) if inventory is None else inventory
    cells = list(study_cells(config))
    clustered = select_cells(cells, names=policy["clustered_cells"])
    tasks = []
    for cell in clustered:
        name = cell["name"]
        for i in policy["clustered_seed_indices"]:
            d = inventory.get(name, {}).get(str(i))
            if d is None and defer_unstaged:
                continue
            if type(d) is not int or d <= 0:
                raise ValueError(f"Stage {name}, seed {i} before building the showdown")
            for objective in policy["clustered_objectives"]:
                study = dict(config, objective=objective)
                counts = rung_counts(study)
                for rung in policy["clustered_rungs"]:
                    target = _showdown_target(study, root, cell, i, rung)
                    if target is None:
                        continue
                    task = make_task(target, cell, i, rung, counts[rung], d, slots_per_gpu)
                    _benchmark_task(task, policy)
                    tasks.append(task)
    tasks.sort(key=lambda t: t["P_total"])
    return dict(benchmark=config["benchmark"], wave="all", stage=DENOVO_SHOWDOWN, tasks=tasks)


def _f_only_tasks(config, cells, root, slots_per_gpu, inventory):
    """Emit only staged seeds for fixed singleton ladders without an H panel."""
    cross_domain = config["benchmark"] == CROSS_DOMAIN
    if (config["arch"], config["objective"], config["selection_tier"]) != ("dense_transformer", "ar", "F"):
        raise ValueError("Expected dense AR with F selection")
    if cross_domain and (config["max_rung"] != LADDER_RUNGS[10] or tuple(config["rungs"]) != LADDER_RUNGS[:11]):
        raise ValueError("Cross-domain study requires the first eleven rungs")
    tasks = []
    structural = config["benchmark"] == DENOVO_SHOWDOWN
    if structural:
        largest = inventory.get("largest_staged_width")
        benchmarks = {config.get("benchmark_rung_map", {}).get(r, r) for r in config["benchmark_rungs"]}
        if unknown := benchmarks.difference(LADDER_RUNGS[:LADDER_RUNGS.index(config["largest_width_max_rung"]) + 1]):
            raise ValueError(f"Unknown structural benchmark rungs: {sorted(unknown)}")
    for objective in config.get("objectives", [config["objective"]]):
        study = dict(config, objective=objective)
        for cell in cells:
            name = cell["name"]
            extended = structural and cell["M"] == largest
            max_rung = cell.get("objective_max_rung", {}).get(objective, config["max_rung"])
            if extended:
                max_rung = config["largest_width_max_rung"]
            allowed = LADDER_RUNGS[:LADDER_RUNGS.index(max_rung) + 1]
            options = ("vocab_size", "prior_vocab_size") if cross_domain else ("use_input_3di",)
            model = {key: cell[key] for key in options if key in cell}
            for i in config["seed_indices"]:
                d = inventory.get(name, {}).get(str(i))
                if d is None or name in inventory.get(UNSTAGEABLE, {}):
                    continue
                if type(d) is not int or d <= 0:
                    raise ValueError(f"Invalid staged token count for {name}")
                truth = inventory.get("calibration_truth", {}).get(name, {}).get(str(i))
                for rung in allowed:
                    if valid_receipt(receipt_path(root, study, name, i, rung)):
                        continue
                    p = backbone_parameter_count(ladder_config(study["arch"], rung, objective, **model))
                    task = make_task(study, cell, i, rung, p, d, slots_per_gpu, model)
                    folder = Path(config["data_root"]) / "F_denovo" if structural else Path(task["train_path"]).parent
                    if "dial_role" in cell and truth is None:
                        raise ValueError(f"Missing staged rulebook truth for {name}, seed {i}")
                    if truth is not None:
                        task["calibration_truth"] = truth
                    loader = dict(require_disjoint_F_clusters=True, min_holdout_sequences=config["fold_size"],
                                  max_eval_seqs_per_fold=config["fold_size"])
                    if structural:
                        loader["min_extra_holdout_sequences"] = config.get("min_denovo_fold_sequences", 4)
                    task.update(**model, priority=3 if cross_domain else 2, selection_tier="F", holdout_H_paths=[],
                                schedule=config.get("schedule", {}), max_rung=max_rung,
                                loader=loader,
                                extra_holdout_F_paths={key: fold_paths(folder, key)
                                                       for key in cell.get("extra_holdout_F", [])})
                    if extended and rung in benchmarks and i in config["benchmark_seed_indices"]:
                        _benchmark_task(task, config)
                    if "base_prior" in cell:
                        artifact = inventory["prior_artifacts"][name][str(i)]
                        if artifact["kind"] != cell["base_prior"]:
                            raise ValueError(f"Staged prior does not match {name}")
                        task.update(train_path=artifact["train_path"], holdout_F_paths=artifact["holdout_F_paths"],
                                    base_prior_path=artifact["path"], base_prior_sha256=artifact["sha256"])
                    tasks.append(task)
    tasks.sort(key=lambda task: (task["objective"] != "ar", task["P_total"]))
    return tasks


def _pause_base_spine(benchmark, cell):
    if cell["role"] != "calibration":
        return False
    if benchmark == "synthetic_benchmark":
        return True
    return (benchmark == "mmseqs_natural" and cell["M"] <= 2048
            and (cell["M"].bit_count() != 1 or cell["n"].bit_count() != 1))


def build_manifest(config, wave=None, *, stage="base", receipts=None, slots_per_gpu=3, inventory=None,
                   names=None, defer_unstaged=False, spine_cache=None, prune_low_value_spines=False):
    if stage not in ("base", "refine", MOE_SWEEP, DENOVO_SHOWDOWN) or (wave is not None and wave not in WAVES):
        raise ValueError("Unknown stage or wave")
    if stage == DENOVO_SHOWDOWN:
        if wave is not None or names:
            raise ValueError("The de novo showdown runs on its configured anchor cells")
        return build_denovo_showdown_manifest(config, receipts=receipts, slots_per_gpu=slots_per_gpu,
                                               inventory=inventory)
    if stage == MOE_SWEEP:
        if wave is not None or names:
            raise ValueError("The expert sweep runs on its configured anchor cells")
        return build_moe_sweep_manifest(config, receipts=receipts, slots_per_gpu=slots_per_gpu, inventory=inventory)
    if inventory is None:
        inventory = staged_cells(config)
    root = Path(receipts or config["output_root"])
    if config["benchmark"] in F_ONLY_STUDIES:
        cells = list(study_cells(config))
        if config["benchmark"] == DENOVO_SHOWDOWN and "largest_staged_width" not in inventory:
            inventory = dict(inventory, largest_staged_width=max(
                (c["M"] for c in cells if inventory.get(c["name"]) and c["name"] not in inventory.get(UNSTAGEABLE, {})),
                default=None,
            ))
        selected = select_cells(cells, wave, names)
        tasks = _f_only_tasks(config, selected, root, slots_per_gpu, inventory) if stage == "base" else []
        return dict(benchmark=config["benchmark"], wave=wave or "all", stage=stage, tasks=tasks)
    if slots_per_gpu < 1 or (config["arch"], config["objective"]) != ("dense_transformer", "mlm_15"):
        raise ValueError("Expected dense MLM and at least one GPU slot")
    cells = [dict(cell, D=seed_token_bound(cell, inventory)) for cell in study_cells(config)]
    selected = {c["name"] for c in select_cells(cells, wave, names)}
    seeds = wave_seed_indices(config, wave)
    unstageable = inventory.get(UNSTAGEABLE, {})
    spine = rung_counts(config)
    if spine_cache is None:
        spine_cache = {}
    pruned = {}
    if stage == "refine":
        if wave == "ignition_gate":
            raise ValueError("Refine the full ladder after the ignition gate")
        ladders, widths = refinement_ladders(config, cells, inventory, root, spine, cache=spine_cache)
    tasks, waiting, pending = [], [], []
    dial_cells = [c for c in cells if "dial_role" in c and c["name"] in selected]
    if dial_cells and stage == "base":
        dial = dict(config, **config["global_rulebook_dial"], objective="ar")
        tasks.extend(_f_only_tasks(dial, dial_cells, root, slots_per_gpu, inventory))
    excluded = {}
    for cell in sorted(cells, key=lambda c: min(WAVES.index(w) for w in c["waves"])):
        name = cell["name"]
        if name not in selected or "dial_role" in cell:
            continue
        if name in unstageable:
            excluded[name] = unstageable[name]
            continue
        measured = inventory.get(name, {})
        if any(value < 1 for value in measured.values()):
            raise ValueError(f"Invalid staged residue count for {name}")
        d = cell["D"]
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
        if stage == "base" and prune_low_value_spines and _pause_base_spine(config["benchmark"], cell):
            continue
        if (config["benchmark"] in CLUSTERED_STUDIES and wave != "ignition_gate"
                and all(str(i) in measured for i in range(seed_count(cell, d))) and name not in spine_cache):
            spine_cache[name] = read_spine(root, config, cell, spine, measured)
        ladder = spine_cache.get(name)
        if ladder and ladder.pruned:
            pruned[name] = list(ladder.pruned)
        if stage == "refine":
            variants = list(turning_tasks(config, cell, measured, root, spine,
                                          fixed_width=widths.get(cell.get("alpha")),
                                          rows=ladder.rows if ladder else ladders.get(name),
                                          preliminary=ladder.fit if ladder else None))
            if not variants:
                waiting.append(name)
        else:
            rungs = [r for r in base_rungs(cell) if r not in pruned.get(name, ())]
            if wave == "ignition_gate":
                rungs = rungs[: rungs.index(config[wave]["max_rung"]) + 1]
            variants = [(r, spine[r], i) for r in rungs for i in range(seed_count(cell, d))]
        if cell["role"] == SINGLETON_CONTROL:
            extras = {i: extra_f_paths(config, cell, i) for i in seeds}
            if stage == "base" and cell["M"] in config.get("singleton_ar_reference", {}).get("widths", ()):
                tasks.extend(_reference_tasks(config, cell, measured, root, slots_per_gpu, extras))
        for rung, p, i in variants:
            if i not in seeds:
                continue
            if stage == "base" and ladder:
                if (rung, i) in ladder.received:
                    continue
            elif valid_receipt(receipt_path(root, config, name, i, rung)):
                continue
            task = make_task(config, cell, i, rung, p, measured[str(i)], slots_per_gpu)
            if cell["role"] == SINGLETON_CONTROL:
                _singleton_task(task, extras[i])
            tasks.append(task)
    by_name = {c["name"]: c for c in cells}
    if stage == "refine":
        tasks.sort(key=lambda task: refinement_order(by_name[task["dataset"]], task))
    elif "early_spine" in config:
        prioritize_early_spine(config, cells, tasks, inventory, root, spine)
    else:
        tasks.sort(key=lambda task: base_order(by_name[task["dataset"]], task))
    return dict(benchmark=config["benchmark"], wave=wave or "all", stage=stage,
                tasks=tasks, saturated_depth_cells=[], unrefined_cells=waiting, unstageable_cells=excluded,
                pending_staging=sorted(pending), pruned_top_rung_cells=pruned,
                pruned_top_rungs=sum(map(len, pruned.values())))


def interleave(*groups):
    """Distribute each study's tasks across a tied priority in proportion to its remaining ladder."""
    ranked = [
        ((i + 0.5) / len(tasks), task)
        for tasks in groups
        for i, task in enumerate(tasks)
    ]
    return [task for _, task in sorted(ranked, key=lambda entry: entry[0])]


def merge_wave(*groups):
    """Interleave studies only where their parameter and cell priorities tie."""
    return [
        task
        for key in sorted(set().union(*groups))
        for task in interleave(*(group.get(key, ()) for group in groups))
    ]


def joint_waves(config, base, refined, options, *, grouped=False):
    """Prioritize singleton extensions and anchors before interpolation."""
    waves = tuple(defaultdict(list) for _ in range(6))
    singletons, natural, synthetic, calibration, interpolation, heavy = waves
    if config["benchmark"] in F_ONLY_STUDIES:
        rank = F_ONLY_STUDIES.index(config["benchmark"])
        for task in base:
            calibration[rank, task["objective"] != "ar", task["P_total"]].append(task)
    if config["benchmark"] not in CLUSTERED_STUDIES:
        return waves if grouped else tuple(merge_wave(wave) for wave in waves)

    inventory = options.get("inventory", {})
    spines = options.get("spine_cache", {})
    cells = {c["name"]: dict(c, D=seed_token_bound(c, inventory)) if c["name"] in inventory else c
             for c in study_cells(config)}
    counts = rung_counts(config)

    def priority(cell, task):
        p = task["P_total"]
        if "dial_role" in cell:
            return calibration, len(F_ONLY_STUDIES)
        if cell["role"] == SINGLETON_CONTROL:
            if task["objective"] == "ar":
                return singletons, 1
            if cell.get("extended_max_rung") and p <= counts[cell["extended_max_rung"]]:
                return singletons, 0
        if p > counts["p54p6m"]:
            return heavy, 0
        if cell["role"] == SINGLETON_CONTROL:
            if p <= counts["p36p6m"]:
                return singletons, 2
            return interpolation, 0
        if cell["role"] == "blind" or cell.get("shallow_wide"):
            return natural, 0
        # Both coordinates must be powers of two, including the retained synthetic depths.
        is_natural = config["benchmark"] == "mmseqs_natural"
        if cell["M"].bit_count() == cell["n"].bit_count() == 1:
            return (natural if is_natural else synthetic), 0
        if is_natural and cell["n"] in (8, 12, 16, 24, 32, 48):
            spine = spines.get(cell["name"])
            if spine is None or spine.fit["status"] != "ok":
                return natural, 1
        return interpolation, 0

    # Apply one P ordering to base and adaptive rungs, even when a bracket spans several pending rungs.
    for task in chain(refined, base):
        cell = cells[task["dataset"]]
        group, rank = priority(cell, task)
        group[(rank, *refinement_order(cell, task))].append(task)
    return waves if grouped else tuple(merge_wave(wave) for wave in waves)


def build_joint_manifest(
    *, output_root, checkpoint_root, receipts=None, inventory_root=None, stage="refine", slots_per_gpu=3,
    include_denovo_showdown=True, prune_low_value_spines=True,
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
        if index is not None:
            config["inventory_dir"] = str(index.parent)
        if index is None:
            inventory = staged_cells(config)
        elif benchmark == CROSS_DOMAIN:
            inventory = staged_cells(dict(config, data_root=index.parent))
        elif benchmark in (*FROZEN_STUDIES, *F_ONLY_STUDIES) and not index.exists():
            inventory = {}
        else:
            inventory = json.loads(index.read_text())
        if benchmark in FROZEN_STUDIES:
            milestones[benchmark] = {
                "frozen": True, "saturated_depth_cells": [], "unrefined_cells": [],
                "unstageable_cells": inventory.get(UNSTAGEABLE, {}), "pending_staging": [],
            }
            continue
        options = dict(receipts=receipts / benchmark, slots_per_gpu=slots_per_gpu, inventory=inventory, spine_cache={},
                       defer_unstaged=True)
        base = build_manifest(config, prune_low_value_spines=prune_low_value_spines, **options)
        if benchmark in F_ONLY_STUDIES:
            waves.append(joint_waves(config, base["tasks"], [], options, grouped=True))
            milestones.setdefault(benchmark, {"pending_tasks": 0})["pending_tasks"] += len(base["tasks"])
            continue
        refined = build_manifest(config, stage="refine", **options) if stage == "refine" else {"tasks": []}
        study_waves = joint_waves(config, base["tasks"], refined["tasks"], options, grouped=True)
        if include_denovo_showdown and DENOVO_SHOWDOWN in config:
            policy = config[DENOVO_SHOWDOWN]
            showdown = build_denovo_showdown_manifest(
                config, receipts=receipts / benchmark, slots_per_gpu=slots_per_gpu, inventory=inventory,
                defer_unstaged=True,
            )["tasks"]
            by_output = {task["output_path"]: task for task in chain(base["tasks"], refined["tasks"])}
            for task in showdown:
                if existing := by_output.get(task["output_path"]):
                    _benchmark_task(existing, policy)
                else:
                    study_waves[3][0, task["objective"] != "ar", task["P_total"]].append(task)
            milestones[DENOVO_SHOWDOWN] = dict(pending_tasks=len(showdown))
        waves.append(study_waves)
        milestones[benchmark] = {
            "saturated_depth_cells": base["saturated_depth_cells"],
            "unrefined_cells": refined.get("unrefined_cells", []),
            "unstageable_cells": base["unstageable_cells"],
            "pending_staging": base["pending_staging"],
            "pruned_top_rungs": base["pruned_top_rungs"],
            "pruned_top_rung_cells": base["pruned_top_rung_cells"],
        }
    tasks = list(chain.from_iterable(merge_wave(*wave) for wave in zip(*waves, strict=True)))
    pruned = {name: rungs for report in milestones.values()
              for name, rungs in report.get("pruned_top_rung_cells", {}).items()}
    return dict(benchmark="joint", wave="all", stage=stage, studies=milestones, tasks=tasks,
                pruned_top_rung_cells=pruned, pruned_top_rungs=sum(map(len, pruned.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", "--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--joint", action="store_true", help="Schedule active studies and report frozen study milestones")
    parser.add_argument("--include-denovo-showdown", action=argparse.BooleanOptionalAction, default=True,
                        help="Schedule clustered showdown anchors in the joint manifest")
    parser.add_argument("--prune-low-value-spines", action=argparse.BooleanOptionalAction,
                        help="Pause intermediate natural and Potts base ladders (default for joint runs)")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--inventory-root", type=Path, help="Root of locally mirrored staged inventories for --joint")
    parser.add_argument("--wave", choices=WAVES)
    parser.add_argument("--cells", nargs="+", help="Cell names or suffixes such as M64_n128")
    parser.add_argument("--stage", choices=("base", "refine", MOE_SWEEP, DENOVO_SHOWDOWN), default="base")
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.joint:
        if args.wave or args.cells or args.data_root or args.stage in (MOE_SWEEP, DENOVO_SHOWDOWN):
            parser.error("--joint uses each study's configured data root and Dense waves only")
        root = args.output_root or Path("results/capacity_scaling")
        manifest = build_joint_manifest(
            output_root=root, checkpoint_root=args.checkpoint_root or Path("checkpoints/capacity_scaling"),
            receipts=args.receipts, inventory_root=args.inventory_root, stage=args.stage,
            slots_per_gpu=args.slots_per_gpu, include_denovo_showdown=args.include_denovo_showdown,
            prune_low_value_spines=args.prune_low_value_spines is not False,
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
                              slots_per_gpu=args.slots_per_gpu, names=args.cells, prune_low_value_spines=args.prune_low_value_spines)
    stem = f"{args.wave or ('cells' if args.cells else 'all')}_{args.stage}"
    write_json_with_sha256(args.output or Path(config["output_root"]) / "manifests" / f"{stem}.json", manifest)


if __name__ == "__main__":
    main()
