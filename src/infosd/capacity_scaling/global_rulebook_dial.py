"""Horizontal shifts of F-selected synthetic singleton ladders with known rule budgets."""

import math

import numpy as np

from ..synthetic_pool import compute_global_rulebook_true_demand
from .backbones import LADDER_RUNGS, backbone_parameter_count, ladder_config
from .data import H_0
from .scaling_law import analyze_singleton_global_track


def rulebook_truth_matches(measured, expected):
    """Allow floating point roundoff between staging and analysis hosts."""
    for key, value in expected.items():
        found = measured.get(key)
        if isinstance(value, float):
            if not isinstance(found, (int, float)) or not math.isclose(found, value, rel_tol=1e-12, abs_tol=1e-12):
                return False
        elif found != value:
            return False
    return True


def differential_shifts(scales, bits):
    """Compare like-for-like horizontal shifts against the lowest informative level."""
    shifts = []
    unresolved = dict(shifts=shifts, slope=None, r2_log=None, bits_per_param=None)
    if not scales:
        return dict(unresolved, status="missing_reference")
    for scale, value in zip(scales[1:], bits[1:], strict=True):
        delta = None if scale is None or scales[0] is None else scale - scales[0]
        demand = None if value is None or bits[0] is None else value - bits[0]
        shifts.append(dict(delta_P=delta, delta_K_global_acquired_bits=demand,
                           bits_per_param=demand / delta if delta and delta > 0 and demand is not None else None))
    if len(shifts) < 3 or any(row["bits_per_param"] is None for row in shifts):
        return dict(unresolved, status="unresolved_or_nonpositive_shift")
    x = np.asarray([row["delta_K_global_acquired_bits"] for row in shifts])
    y = np.asarray([row["delta_P"] for row in shifts])
    if np.any(np.diff(np.r_[0, x]) <= 0) or np.any(np.diff(y) <= 0):
        return dict(unresolved, status="nonmonotone_shift")
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    residual = np.log(y) - intercept - slope * np.log(x)
    return dict(shifts=shifts, status="ok", slope=float(slope),
                r2_log=float(1 - residual @ residual / (len(y) * np.var(np.log(y)))),
                bits_per_param=float((x @ x) / (x @ y)))


def _dial_ladder(cell, rows, objective, dial, counts):
    """Match migrated and new runs by dataset, geometry and rule budget, independent of study label."""
    name = cell["name"]
    truth = compute_global_rulebook_true_demand(cell["B_bits"], cell["M"])
    maximum = cell["objective_max_rung"].get(objective, cell["max_rung"])
    rungs = LADDER_RUNGS[:LADDER_RUNGS.index(maximum) + 1]
    eligible = []
    for row in rows:
        task = row["config"]
        i, rung = row["seed_idx"], row["rung"]
        if (i not in dial["seed_indices"] or row["seed"] != cell["seed_base"] + i
                or rung not in rungs or row["P_total"] != counts[rung]
                or row["cluster_counts"] != {"1": cell["M"]} or row["D"] != cell["M"] * cell["seq_len"]
                or row.get("selection_tier", task.get("selection_tier")) != "F"):
            raise ValueError(f"Receipt does not match rulebook cell {name}/{rung}")
        if not rulebook_truth_matches(task.get("calibration_truth", {}), truth):
            raise ValueError(f"Missing or inconsistent global rule budget for {name}/{rung}")
        if (row.get("calibration_status") == "ok" and row.get("L_F_cal") is not None
                and math.isfinite(row["L_F_cal"]) and row.get("L_F_cal_se") is not None
                and 0 <= row["L_F_cal_se"] < math.inf):
            eligible.append(row)
    complete = len(eligible) == len(dial["seed_indices"]) * len(rungs)
    return dict(cell, dataset=name, D=cell["M"] * cell["seq_len"], rungs=eligible, complete=complete, truth=truth)


def _evaluate_track(items, policy, *, bootstrap_draws, min_rungs):
    """Compare informative rule budgets at one shared width. Fit the zero-bit control separately."""
    active = sorted((item for item in items if item["B_bits"]), key=lambda item: item["B_bits"])
    controls = [item for item in items if not item["B_bits"]]
    bits = [item["truth"]["K_global_acquired_bits"] for item in active]
    options = dict(bootstrap_draws=bootstrap_draws, min_rungs=min_rungs)
    track = analyze_singleton_global_track(active, **options)
    by_name = {cell["dataset"]: cell for cell in track["cells"]}
    cells = [dict(by_name[item["dataset"]], B_bits=item["B_bits"]) for item in active]
    primary = differential_shifts([cell["P_star_global"] for cell in cells], bits)
    contours = []
    for level in track["iso_loss_contours"]:
        points = {p["dataset"]: p["P"] for p in level["points"]}
        result = differential_shifts([points.get(item["dataset"]) for item in active], bits)
        contours.append(dict(ell=level["ell"], **result))
    resolved = [c for c in contours if all(s["delta_P"] is not None for s in c["shifts"])]
    control = analyze_singleton_global_track(controls, **options)["cells"]
    control_passed = False
    if control and control[0]["n_rungs"] >= min_rungs:
        point = control[0]
        point["gain_bits_per_res"] = H_0 - point["L_F_cal_min"]
        control_passed = abs(point["gain_bits_per_res"]) <= policy["max_control_gain_bits_per_res"]
    checks = dict(
        complete=bool(items) and all(item["complete"] for item in items),
        acquired=all(item["truth"]["acquired_fraction"] > 0.98 for item in active),
        shared_width=track["w_shared"] is not None,
        linear=primary["status"] == "ok" and abs(primary["slope"] - 1) <= policy["slope_tolerance"]
               and primary["r2_log"] >= policy["min_r2"],
        iso_loss=sum(c["status"] == "ok" for c in resolved) > len(resolved) / 2,
        negative_control=control_passed,
    )
    return dict(
        passed=all(checks.values()), checks=checks, w_shared=track["w_shared"],
        levels=[item["B_bits"] for item in active], cells=cells, negative_control=control[0] if control else None,
        truth={item["dataset"]: item["truth"] for item in items},
        delta_P_star_global=primary, iso_loss_shifts=contours, c_syn_global=primary["bits_per_param"],
    )


def analyze_global_rulebook_dial(config, cells, ladders, *, bootstrap_draws, min_rungs):
    """Report mixed-width primary and fixed-width diagnostic shifts for each objective."""
    dial = config["global_rulebook_dial"]
    results = {}
    for objective in dial["objectives"]:
        counts = {rung: backbone_parameter_count(ladder_config(config["arch"], rung, objective))
                  for rung in LADDER_RUNGS}
        items = [_dial_ladder(cell, ladders.get((cell["name"], objective), []), objective, dial, counts)
                 for cell in cells]
        tracks = dict(primary=[item for item in items if item["dial_role"] == "primary"],
                      diagnostic_M4096=[item for item in items if item["M"] == 4096])
        results[objective] = {
            key: _evaluate_track(group, dial["gate"], bootstrap_draws=bootstrap_draws, min_rungs=min_rungs)
            for key, group in tracks.items()
        }
    return results
