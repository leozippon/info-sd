"""Fit whole-curve capacity surfaces, score blind ladders and estimate dataset saturation scales."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from statistics import mean
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.evaluator import recover_upper_bound_miscalibrated_receipt
from src.infosd.capacity_scaling.global_rulebook_dial import analyze_global_rulebook_dial
from src.infosd.capacity_scaling.scaling_law import (
    EFFECTIVE_DEPTH_MODEL,
    MAX_SLICE_BASELINE,
    SINGLETON_CELL_FIELDS,
    aggregate_multiseed_rungs,
    analyze_singleton_global_track,
    annotate_ignition_regimes,
    build_empirical_global_curve,
    compare_capacity_surfaces,
    compare_demand_capacity_surfaces,
    cluster_histogram,
    estimate_routed_capacity_ratio,
    estimate_saturation_scale,
    evaluate_regret_bracket,
    fit_clustered_scaling_law,
    fit_continuous_capacity_surface,
    fit_passive_scaling_law,
    fit_inter_cluster_slice_power_law,
    fit_intra_cluster_slice_hill,
    evaluate_synthetic_mdl_tracking,
    is_calibration_cell,
    ladder_loss_key,
    predict_blind_p_sat,
    shared_width,
)
from src.infosd.capacity_scaling.study import (
    DENOVO_SHOWDOWN,
    MIN_CALIBRATION_TOKENS,
    SINGLETON_CONTROL,
    TRUTH,
    UNSTAGEABLE,
    load_config,
    MOE_SWEEP,
    moe_sweep_variants,
    read_sealed_json,
    staged_cells,
    study_cells,
    synthetic_pool_config,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import sha256_file, write_json_with_sha256


def _analyze_legacy(receipts, *, bootstrap_draws, min_rungs):
    ladders = defaultdict(list)
    random_pools = []
    for row in receipts:
        row = recover_upper_bound_miscalibrated_receipt(row)
        if row["config"].get("is_random_pool"):
            random_pools.append(
                {
                    k: row[k]
                    for k in (
                        "dataset",
                        "arch",
                        "objective",
                        "rung",
                        "P_total",
                        "headroom",
                        "headroom_verified",
                        "plateau",
                        "c_used",
                        "c_inf",
                    )
                }
            )
        else:
            ladders[row["dataset"], row["arch"], row["objective"]].append(row)
    groups = defaultdict(list)
    scales = []
    for (dataset, arch, objective), rows in sorted(ladders.items()):
        row = rows[0]
        role = row["config"]["role"]
        if any(
            r["cluster_counts"] != row["cluster_counts"]
            or r["D"] != row["D"]
            or r["config"]["role"] != role
            or r["config"].get("model") != row["config"].get("model")
            for r in rows
        ):
            raise ValueError(f"Inconsistent ladder for {dataset}")
        estimate = estimate_saturation_scale(rows, bootstrap_draws=bootstrap_draws, min_rungs=min_rungs)
        item = dict(dataset=dataset, arch=arch, objective=objective, role=role, D=row["D"], **estimate)
        scales.append(item)
        groups[arch, objective].append(dict(item, cluster_counts=row["cluster_counts"]))
    fits, blind, continuous = [], [], []
    for (arch, objective), items in groups.items():
        # Scale-only laws cannot predict absolute losses. Fit the same blind
        # surfaces as the study analyzer, keeping architecture groups separate.
        curves = [dict(r, rungs=aggregate_multiseed_rungs(ladders[r["dataset"], arch, objective]))
                  for r in items if r["n_rungs"]]
        surfaces = compare_capacity_surfaces(
            [r for r in curves if is_calibration_cell(r)],
            [r for r in curves if r["role"] in ("blind", "passive")],
        )
        continuous.append(dict(arch=arch, objective=objective, **surfaces))
        calibration = [r for r in items if is_calibration_cell(r) and r["se_ln_p_sat"] is not None]
        passive = [r for r in items if r["role"] == "passive" and r["se_ln_p_sat"] is not None]
        for form in ("hill", "logarithmic", "passive"):
            fit = (
                fit_passive_scaling_law(passive)
                if form == "passive"
                else fit_clustered_scaling_law(calibration, form)
            )
            fits.append(
                dict(
                    arch=arch,
                    objective=objective,
                    **fit,
                    datasets=[r["dataset"] for r in (passive if form == "passive" else calibration)],
                )
            )
            if form == "passive":
                continue
            for item in items:
                if item["role"] not in ("blind", "passive"):
                    continue
                dataset = item["dataset"]
                p = predict_blind_p_sat(fit, item["cluster_counts"])
                measured = item["P_sat"]
                rows = ladders[dataset, arch, objective]
                bracket = (
                    evaluate_regret_bracket(rows, p, L_inf=item["L_inf"])
                    if p and item["status"] == "ok"
                    else None
                )
                blind.append(
                    dict(
                        dataset=dataset,
                        arch=arch,
                        objective=objective,
                        saturation_form=form,
                        status=fit["status"],
                        P_hat=p,
                        P_sat=measured,
                        observed_ladder={k: item[k] for k in (
                            "P_total", "L_H_cal_hat", "r2", "rmse", "mae", "turning_bracket",
                            "P_opt_low", "P_opt_high", "P_star_low", "P_star_high",
                        )},
                        bracket=bracket,
                        log_error=math.log(p / measured) if p and measured else None,
                    )
                )
    return dict(saturation=scales, fits=fits, blind=blind, continuous=continuous, random_pools=random_pools)


def load_truth(path, *, master_seed=None):
    doc = read_sealed_json(path)
    if master_seed is not None and doc["master_seed"] != master_seed:
        raise ValueError("Synthetic demand seed mismatch")
    groups = defaultdict(dict)
    # Geometry and contact mode are the same for every alpha and seed.
    pool = synthetic_pool_config(dict(seed=doc.get("master_seed", 0)), 1.0)
    for row in doc["cells"]:
        key = row["alpha"], row["M"], row["n"]
        seed = row.get("seed_idx", 0)
        if (row.get("archetype_prior_bits"), row.get("contact_mode")) != (pool.domain_prior_bits, pool.contact_mode):
            raise ValueError("Incompatible synthetic archetype. Regenerate analytical demand.")
        if seed in groups[key] or row["source"] != "synthetic_domain":
            raise ValueError("Invalid or duplicate analytical cell")
        groups[key][seed] = row
    return groups


def average_truth(groups, measurements):
    """Average analytical demand over the seeds each measured cell used, saturated or not."""
    truth = {}
    for item in measurements:
        key = item["alpha"], item["M"], item["n"]
        by_seed = groups.get(key, {})
        indices = item["seed_indices"]
        if all(i in by_seed for i in indices):
            rows = [by_seed[i] for i in indices]
            if any(row["D_tokens"] != item["D"] for row in rows):
                raise ValueError(f"Analytical token count mismatch for {key}")
            truth[key] = dict(rows[0], **{
                field: mean(r[field] for r in rows)
                for field in ("K_reuse_true_bits", "K_cluster_true_bits", "delta_h_reuse_star", "distinct_motif_tables")
            })
    return truth


def annotate_synthetic_cells(items, truth, fits):
    """Attach analytical truth and ignition diagnostics to every matched synthetic cell."""
    hill_by_alpha = {}
    for alpha, group in fits.items():
        collapse = group.get("continuous", {}).get("clustered_hill", {}).get("collapse", {})
        if collapse.get("status") == "ok":
            hill_by_alpha[float(alpha)] = collapse["params"]
    matched = []
    for item in items:
        cell = truth.get((item["alpha"], item["M"], item["n"]))
        if cell:
            prior = cell["distinct_motif_tables"] * cell["archetype_prior_bits"]
            item.update(K_cluster_true_bits=cell["K_cluster_true_bits"], saturation_true=cell["K_cluster_true_bits"] / prior)
            matched.append(item)
    annotate_ignition_regimes(matched, hill_by_alpha)


def demand_surfaces(items, truth, alphas):
    """Fit the analytical-demand surface to the pooled calibration cells and each alpha alone."""
    if not truth:
        return None
    records = [r for r in items if is_calibration_cell(r) and r["rungs"] and (r["alpha"], r["M"], r["n"]) in truth]
    if not records:
        return None
    if not any("ignition_regime" in r for r in records):
        records = [r.copy() for r in records]
        annotate_synthetic_cells(records, truth, {})
    return dict(**compare_demand_capacity_surfaces(records), by_alpha={
        str(alpha): compare_demand_capacity_surfaces([r for r in records if r["alpha"] == alpha], post_ignition=True)
        for alpha in alphas
    })


CALIBRATION_METRICS = (
    "r2_log_p_star", "rmse_log_p_star", "mae_log_p_star", "n_resolved_p_star",
    "r2_norm", "rmse_norm", "mae_norm", "n_norm_cells", "n_norm_rungs",
)
SURFACE_FIELDS = (*CALIBRATION_METRICS, "r2", "rmse", "mae", "pinned", "at_bound", "params", "uncertainty")


def surface_tables(fits, demand):
    """Flatten the whole-curve surface fits and blind predictions into tables.

    The canonical collapse is the primary calibration and carries the blind scores. The joint fit is auxiliary.
    """
    surfaces, predictions = [], []
    scopes = {"all": fits} if "continuous" in fits else fits
    for scope, group in scopes.items():
        for form, fit in group["continuous"].items():
            common = dict(scope=scope, form=form, n_datasets=len(fit.get("datasets", ())), n_rungs=fit.get("n_rungs"),
                          P_min=fit.get("P_min"))
            for key in ("global_baseline_mode", "empirical_global_curve"):
                if key in fit:
                    common[key] = fit[key]
            kinds = [kind for kind in ("collapse", "joint") if kind in fit]
            for kind in kinds:
                report = fit[kind]
                row = dict(common, fit=kind, status=report["status"], **{k: report.get(k) for k in SURFACE_FIELDS})
                if kind == "collapse":
                    row.update(fit.get("metrics", {}))
                    if fit.get("blind"):
                        row["blind_scores"] = [{key: target[key] for key in (
                            "dataset", "P_star_pred", "P_star_emp", "P_star_emp_lower_bound", "P_star_emp_upper_bound",
                            "P_star_log_error", "P_star_log10_error", "regret_bits_per_res", "regret_status",
                            "shape_r2", "shape_rmse", "censored_consistent",
                        )} for target in fit["blind"]]
                surfaces.append(row)
            if not kinds:
                surfaces.append(dict(common, fit=None, status=fit["status"]))
            scores = {k: fit.get("collapse", {}).get(k) for k in CALIBRATION_METRICS}
            scores.update(fit.get("metrics", {}))
            predictions.extend(dict(scope=scope, form=form, **target, **scores) for target in fit.get("blind", ()))
    demand_scopes = {"all": demand, **demand["by_alpha"]} if demand else {}
    for scope, group in demand_scopes.items():
        for form in ("free", "linear"):
            fit = group[form]
            common = dict(scope=scope, form=f"true_demand_{form}", n_datasets=len(fit["datasets"]),
                          n_rungs=fit.get("n_rungs"), P_min=fit.get("P_min"),
                          **{k: fit.get(k) for k in ("ignition_regime", "n_post_ignition", "n_sub_ignition",
                                                    "sub_ignition_by_reason", "all_cells")})
            kinds = [kind for kind in ("collapse", "joint") if kind in fit]
            for kind in kinds:
                report = fit[kind]
                surfaces.append(dict(common, fit=kind, status=report["status"],
                                     **{k: report.get(k) for k in SURFACE_FIELDS},
                                     eta_test=group["eta_test"].get(kind) if form == "free" else None))
            if not kinds:
                surfaces.append(dict(common, fit=None, status=fit["status"]))
    return surfaces, predictions


def length_diagnostics(rows):
    """Pool evaluated token and sequence counts once per split and seed, and pair losses within receipts."""
    panels = {"F_len_matched": ("matched", ("H", "F")), "F_pairwise_isolated": ("isolated", ("F",))}
    counts = defaultdict(dict)
    gaps = defaultdict(list)
    for row in rows:
        audit = row.get("audit", {})
        seed = (row.get("dataset"), row.get("seed_idx", row.get("seed", 0)))
        for label, split in audit.items():
            if label == "train":
                tier = "T"
            else:
                tier = label.removeprefix("holdout_").split("_set")[0]
                if tier not in ("H", "F") and tier not in panels:
                    continue
            sample = split.get("evaluated", split.get("post_filter", split))
            if sample.get("sequences"):
                counts[tier][seed, label] = (sample["tokens"], sample["sequences"])
        if row.get("calibration_status", "ok") != "ok":
            continue
        for panel, (_, tiers) in panels.items():
            paired = row.get("extra_holdout_F", {}).get(panel, {})
            loss = paired.get("L_F_cal")
            if loss is None or paired.get("calibration_status", "ok") != "ok":
                continue
            for tier in tiers:
                reference = row.get(f"L_{tier}_cal")
                if reference is not None:
                    gaps[panel, tier].append(loss - reference)

    def average(tier):
        samples = counts[tier].values()
        if samples:
            return sum(t for t, _ in samples) / sum(n for _, n in samples)
        return None

    result = dict(mean_len_T=average("T"), mean_len_H=average("H"), mean_len_F=average("F"))
    for tier in ("T", "H"):
        base = result[f"mean_len_{tier}"]
        result[f"len_ratio_F_over_{tier}"] = result["mean_len_F"] / base if base and result["mean_len_F"] else None
    for panel, (name, tiers) in panels.items():
        result[f"mean_len_F_{name}"] = average(panel)
        for tier in tiers:
            values = gaps[panel, tier]
            result[f"delta_L_F_{name}_minus_{tier}"] = mean(values) if values else None
    return result


def ladder_metadata(rows, cell, config):
    base_seed = config["seed"]
    seq_len = synthetic_pool_config(config, cell["alpha"]).seq_len if "alpha" in cell else None
    seeds = {}
    for r in rows:
        task = r.get("config", {})
        seed = r.get("seed", task.get("seed", base_seed))
        idx = r.get("seed_idx", task.get("seed_idx", seed - base_seed))
        if idx not in (0, 1, 2):
            raise ValueError(f"Unexpected seed index for {cell['name']}")
        depth, frequency = cluster_histogram(r["cluster_counts"])
        counts = dict(zip((str(int(n)) for n in depth), map(int, frequency), strict=True))
        shape = (seed, r["D"], counts)
        if seeds.setdefault(idx, shape) != shape:
            raise ValueError(f"Inconsistent dataset within seed {idx} for {cell['name']}")
        if "M" in cell and counts != {str(cell["n"]): cell["M"]}:
            raise ValueError(f"Unexpected grid geometry for {cell['name']}")
        budget = cell.get("budget", cell["M"] * cell["n"] * seq_len if seq_len else r["D"])
        cap = cell.get("cap", cell.get("prune_cap"))
        if r["D"] != budget or (cap and max(depth) > cap):
            raise ValueError(f"Unexpected budget or cap for {cell['name']}")
    indices = sorted(seeds)
    return dict(D=mean(seeds[i][1] for i in indices), cluster_counts=seeds[indices[0]][2],
                cluster_counts_by_seed=[seeds[i][2] for i in indices], seed_indices=indices,
                D_by_seed={i: seeds[i][1] for i in indices})


def study_fits(items, config, *, clustered_hill=None, empirical_global_curve=None):
    calibration = [r for r in items if is_calibration_cell(r) and r["rungs"]]
    blind = [r for r in items if r["role"] == "blind" and r["rungs"]]
    continuous = compare_capacity_surfaces(calibration, blind, clustered_hill=clustered_hill,
                                           empirical_global_curve=empirical_global_curve)
    surface = continuous["clustered_hill"]
    collapse = surface.get("collapse", {})
    collapse_status = collapse.get("status", surface.get("status"))
    params = collapse.get("params", {}) if collapse_status in ("ok", "refused_bound_pinned") else {}
    alpha = params.get("alpha", 1.0)
    max_baseline = MAX_SLICE_BASELINE
    if params.get("K_global_over_c") is not None:
        max_baseline = max(max_baseline, 1.25 * params["K_global_over_c"])
    accepted = [r for r in calibration if r["status"] == "ok" and r["se_ln_p_sat"] is not None and "M" in r]
    grid = config["grid"]
    inter = {
        n: fit_inter_cluster_slice_power_law(
            [r for r in accepted if r["n"] == n and r["breadth"]],
            hill_params=params or None,
            max_baseline=max_baseline,
            empirical_global_curve=empirical_global_curve,
        )
        for n in sorted(set(grid["breadth_depths"]).union(map(int, config.get("shallow_wide_triangle", {}))))
    }
    intra = {
        m: fit_intra_cluster_slice_hill(
            [r for r in accepted if r["M"] == m and r["depth"]], alpha=alpha,
            hill_params=params or None, max_baseline=max_baseline,
        )
        for m in grid["depth_widths"]
    }
    return dict(inter_cluster=inter, intra_cluster=intra,
                joint=fit_clustered_scaling_law(accepted, empirical_global_curve=empirical_global_curve),
                continuous=continuous, w_shared=shared_width(clustered_hill if clustered_hill is not None else surface))


def blind_contrasts(items):
    """Compare only matching measurements and audit pruning against the parent per seed."""
    contrasts = {}
    for name, control in items.items():
        if "cap" not in control and "pruned_from" not in control:
            continue
        source = control.get("pruned_from", f"blind_natural_{control['multiplier']}x")
        full = items.get(source)
        if not full:
            continue
        if "pruned_from" in control:
            parent = dict(zip(full["seed_indices"], full["cluster_counts_by_seed"], strict=True))
            for idx, counts in zip(control["seed_indices"], control["cluster_counts_by_seed"], strict=True):
                if idx not in parent:
                    continue
                expected = defaultdict(int)
                for n, freq in parent[idx].items():
                    expected[str(min(int(n), control["prune_cap"]))] += freq
                removed = any(int(n) > control["prune_cap"] for n in parent[idx])
                before, after = full["D_by_seed"][idx], control["D_by_seed"][idx]
                if counts != expected or (after >= before if removed else after != before):
                    raise ValueError(f"Inconsistent pruning for {name}, seed {idx}")
        baseline = {r["P_total"]: r for r in full["rungs"]}
        matches = []
        for row in control["rungs"]:
            other = baseline.get(row["P_total"])
            if other and row["seeds"] == other["seeds"]:
                matches.append(dict(P_total=row["P_total"], seeds=row["seeds"],
                                    L_H_cal_capped_minus_full=row["L_H_cal"] - other["L_H_cal"]))
        contrasts[name] = dict(source=source, D_full=full["D"], D_control=control["D"],
                               P_sat_full=full["P_sat"], P_sat_capped=control["P_sat"], matched_rungs=matches)
    return contrasts


def expert_sweeps(receipts, config, items):
    """Score each fixed-active expert sweep against the dense ladder of its anchor cell."""
    sweep = config[MOE_SWEEP]
    reports = []
    for name, rung in sorted({(cell["name"], rung) for cell, rung, _ in moe_sweep_variants(config)}):
        by_experts = defaultdict(list)
        for row in receipts:
            experts = row["config"].get("model", {}).get("n_experts")
            if (row["dataset"], row["arch"], row["objective"], row["rung"]) == (
                name, sweep["arch"], config["objective"], rung,
            ) and experts in sweep["n_experts"] and row.get("L_H_cal") is not None:
                by_experts[experts].append(row)
        rows = [dict(n_experts=experts, **{key: mean(r[key] for r in runs) for key in ("P_total", "P_active", "L_H_cal")})
                for experts, runs in sorted(by_experts.items())]
        dense = items.get(name, {})
        reports.append(dict(
            dataset=name, rung=rung, n_experts=[r["n_experts"] for r in rows],
            **estimate_routed_capacity_ratio(dense.get("rungs", ()), rows, dense.get("P_sat")),
        ))
    return reports


def analyze(receipts, *, config=None, truth=None, bootstrap_draws=400, min_rungs=8):
    if config is None:
        return _analyze_legacy(receipts, bootstrap_draws=bootstrap_draws, min_rungs=min_rungs)
    unstageable = staged_cells(config).get(UNSTAGEABLE, {})
    specs = {c["name"]: c for c in study_cells(config) if c["name"] not in unstageable}
    ladders = defaultdict(list)
    references = defaultdict(list)
    dial_ladders = defaultdict(list)
    ar = config.get("singleton_ar_reference", {}).get("objective", "ar")
    for row in receipts:
        if row["dataset"] not in specs or row["arch"] != config["arch"]:
            continue
        cell = specs[row["dataset"]]
        row = recover_upper_bound_miscalibrated_receipt(row)
        if "dial_role" in cell:
            if row["objective"] in cell["objectives"]:
                dial_ladders[row["dataset"], row["objective"]].append(row)
            continue
        if row["objective"] == ar and cell.get("n") == 1 and ar != config["objective"]:
            references[row["dataset"]].append(row)
        if row["objective"] == config["objective"]:
            ladders[row["dataset"]].append(row)
    if not (ladders or references or dial_ladders):
        raise ValueError("No receipts for the selected study")
    items = {}
    for name, rows in sorted(ladders.items()):
        cell = specs[name]
        metadata = ladder_metadata(rows, cell, config)
        items[name] = dict(dataset=name, arch=config["arch"], objective=config["objective"],
                           **{k: v for k, v in cell.items() if k != "name"}, **metadata,
                           length_diagnostics=length_diagnostics(rows),
                           rungs=aggregate_multiseed_rungs(rows, loss_key=ladder_loss_key(cell)))

    synthetic = [r for r in items.values() if "alpha" in r]
    cell_truth = average_truth(truth or {}, synthetic)
    # Keep the original H ladders for the clustered cohort. F selection needs
    # each seed's complementary pools before aggregation, even for grid cells.
    singletons = [dict(item, rungs=ladders[name]) for name, item in items.items() if item.get("n") == 1]
    control_fits = {}
    track = analyze_singleton_global_track(singletons, bootstrap_draws=bootstrap_draws, min_rungs=min_rungs,
                                            control_fits=control_fits)
    empirical_global_curve = None if config.get("alphas") else build_empirical_global_curve(track)
    for name, fit in control_fits.items():
        items[name].update(fit)

    def fit_cohort(cohort):
        surface_cohort = [r for r in cohort if r["role"] != SINGLETON_CONTROL]
        for item in surface_cohort:
            preliminary = estimate_saturation_scale(item["rungs"], bootstrap_draws=0, min_rungs=min_rungs)
            item["status"] = preliminary["status"]
        surface = fit_continuous_capacity_surface([r for r in surface_cohort if is_calibration_cell(r)],
                                                  empirical_global_curve=empirical_global_curve)
        width = shared_width(surface)
        for item in surface_cohort:
            fit = estimate_saturation_scale(item["rungs"], fixed_width=width, bootstrap_draws=bootstrap_draws,
                                            min_rungs=min_rungs)
            item.update(fit)
        for item in cohort:
            item["rungs"] = [{k: r[k] for k in ("rung", "P_total", "L_H_cal", "L_F_cal", "L_T", "SE_3", "SEM",
                                                "L_F_cal_se", "SE_3_F", "SEM_F",
                                                "n_seeds", "seeds") if k in r} for r in item["rungs"]]
        return study_fits(surface_cohort, config, clustered_hill=surface,
                          empirical_global_curve=empirical_global_curve)

    alpha_values = config.get("alphas", [])
    if alpha_values:
        fits = {str(alpha): fit_cohort([r for r in items.values() if r["alpha"] == alpha])
                for alpha in alpha_values}
        annotate_synthetic_cells(synthetic, cell_truth, fits)
    else:
        fits = fit_cohort(list(items.values()))
    calibration = [r for r in synthetic if is_calibration_cell(r)]
    demand = demand_surfaces(calibration, cell_truth, alpha_values)
    surfaces, predictions = surface_tables(fits, demand)
    summary = dict(
        effective_depth_model=EFFECTIVE_DEPTH_MODEL,
        benchmark=config["benchmark"], min_calibration_tokens=MIN_CALIBRATION_TOKENS,
        surface_fits=surfaces, blind_predictions=predictions,
        length_diagnostics=length_diagnostics(row for rows in ladders.values() for row in rows),
        demand_surface=demand, saturation=list(items.values()), fits=fits,
        missing_ladders=sorted(specs.keys() - ladders.keys() - {name for name, _ in dial_ladders}),
        n_receipts=sum(map(len, ladders.values())) + sum(map(len, dial_ladders.values())),
        unstageable_cells=unstageable,
        blind_contrasts=blind_contrasts(items),
        mdl_tracking=evaluate_synthetic_mdl_tracking(calibration, cell_truth),
        **({MOE_SWEEP: expert_sweeps(receipts, config, items)} if MOE_SWEEP in config else {}),
    )
    if config.get("global_rulebook_dial"):
        summary["global_rulebook_dial"] = analyze_global_rulebook_dial(
            config, [cell for cell in specs.values() if "dial_role" in cell], dial_ladders,
            bootstrap_draws=bootstrap_draws, min_rungs=min_rungs,
        )
    if singletons or SINGLETON_CONTROL in config:
        summary["singleton_global_track"] = track
    if references:
        ref_items = [dict(specs[name], dataset=name, rungs=rows, **ladder_metadata(rows, specs[name], config))
                     for name, rows in references.items()]
        reference = analyze_singleton_global_track(ref_items, bootstrap_draws=bootstrap_draws, min_rungs=min_rungs)
        for cell in reference["cells"]:
            cell["length_diagnostics"] = length_diagnostics(references[cell["dataset"]])
        summary["singleton_ar_reference"] = dict(
            reference, objective=ar, n_receipts=sum(map(len, references.values())),
            length_diagnostics=length_diagnostics(row for rows in references.values() for row in rows),
        )
    return summary


PRIMARY_TABLES = ("surface_fits", "blind_predictions")


def write_summaries(summary, output_dir):
    """Write the full summary, a CSV per table and a sealed JSON per primary whole-curve table."""
    root = Path(output_dir)
    write_json_with_sha256(root / "summary.json", summary)
    for name in PRIMARY_TABLES:
        if name in summary:
            write_json_with_sha256(root / f"{name}.json", dict(table=name, rows=summary[name]))
    for name, rows in summary.items():
        if name == "singleton_global_track":
            rows = rows["cells"]
        elif not isinstance(rows, list) or (not rows and name not in PRIMARY_TABLES):
            continue
        if rows and not isinstance(rows[0], dict):
            continue
        # A study without a blind wave still exports a header-only prediction table.
        empty_fields = SINGLETON_CELL_FIELDS if name == "singleton_global_track" else ["scope", "form", "dataset"]
        fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else empty_fields
        path = root / f"{name}.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                        for k, v in row.items()
                    }
                )
        Path(str(path) + ".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")


def _is_run_receipt(doc):
    return isinstance(doc, dict) and {"dataset", "P_total", "arch", "objective", "rung"} <= doc.keys()


def receipt_paths(root):
    """Skip hidden paths and nested showdown reruns that duplicate a study's ladders."""
    return sorted(
        path for path in root.rglob("*.json")
        if not any(part.startswith(".") or part == DENOVO_SHOWDOWN for part in path.relative_to(root).parts)
    )


def has_new_receipts(root, since_ns):
    """Test freshness without treating analysis exports or manifests as run receipts."""
    return any(
        path.stat().st_mtime_ns > since_ns and _read_run_receipt(path, scanned=True) is not None
        for path in receipt_paths(root)
    )


def _read_run_receipt(path, *, scanned):
    payload = path.read_bytes()
    try:
        doc = json.loads(payload)
    except json.JSONDecodeError:
        if not valid_receipt(path, payload=payload):
            raise ValueError(f"Receipt checksum mismatch: {path}") from None
        raise
    if scanned and not _is_run_receipt(doc):
        return None
    if not valid_receipt(path, payload=payload):
        if scanned:
            # A concurrent sync may deliver the sidecar just after the receipt.
            time.sleep(0.05)
            return _read_run_receipt(path, scanned=False)
        raise ValueError(f"Receipt checksum mismatch: {path}")
    if not _is_run_receipt(doc):
        raise ValueError(f"Expected a run receipt: {path}")
    return doc


def iter_run_receipts(sources):
    """Yield sealed runs, ignoring unrelated JSON only during directory scans."""
    for source in sources:
        scanned = source.is_dir()
        for path in receipt_paths(source) if scanned else [source]:
            doc = _read_run_receipt(path, scanned=scanned)
            if doc is not None:
                yield path, path.relative_to(source if scanned else source.parent), doc


def load_receipts(sources):
    """Read explicit receipt files and every run receipt below directory sources."""
    receipts = [doc for _, _, doc in iter_run_receipts(sources)]
    if not receipts:
        raise ValueError("No run receipts found")
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", "--config", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--true-demand", type=Path)
    parser.add_argument("--receipts", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, help="directory for summary.json and per-table CSV/JSON files")
    parser.add_argument("--output-json", "--output", dest="output_json", type=Path, help="summary JSON file")
    parser.add_argument("--bootstrap-draws", type=int, default=400)
    parser.add_argument("--min-rungs", type=int, default=8)
    args = parser.parse_args()
    output_dir, output_json = args.output_dir, args.output_json
    if output_dir and output_dir.suffix == ".json":
        if output_json:
            parser.error("--output-dir names a JSON file but --output-json is also set")
        output_dir, output_json = None, output_dir
    config = load_config(args.study) if args.study else None
    if config and args.data_root:
        config["data_root"] = str(args.data_root)
    receipt_root = Path(config["output_root"]) if config else Path("results/capacity_scaling")
    if not (output_dir or output_json):
        if config is None:
            parser.error("Specify --output-dir or --output-json when no study is selected")
        output_json = receipt_root / "summary.json"
    truth_path = args.true_demand or (Path(config["data_root"]) / TRUTH if config else None)
    truth = (load_truth(truth_path, master_seed=config["seed"] if config else None)
             if truth_path and (args.true_demand or truth_path.exists()) else None)
    summary = analyze(
        load_receipts(args.receipts or [receipt_root]), config=config, truth=truth,
        bootstrap_draws=args.bootstrap_draws, min_rungs=args.min_rungs,
    )
    if output_dir:
        write_summaries(summary, output_dir)
    if output_json:
        write_json_with_sha256(output_json, summary)


if __name__ == "__main__":
    main()
