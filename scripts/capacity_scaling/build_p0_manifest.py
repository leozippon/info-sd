"""Build the prioritized dense MLM capacity grid for the Spot queue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.capacity_scaling.build_experiment_manifests import make_task
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS
from src.infosd.core.io import write_json_with_sha256

MMSEQS_CONFIG = ROOT / "configs/capacity_scaling/mmseqs_natural_study.json"
MMSEQS_AUDIT = "mmseqs_natural_audit_manifest.json"
DEFAULT_CONFIG = ROOT / "configs/capacity_scaling/p0_dense_2d_study.json"
CONTROLS = ROOT / "results/demand_measurement/synthetic_controls"
TRUTH_NAME = "synthetic_domain_true_demand.json"
SYNTHETIC_SOURCE = "synthetic_domain"
GRID = Path("p0_2d_grid")
ANCHORED_RUNS = "anchored"


def load_config(path=DEFAULT_CONFIG):
    study = json.loads(path.read_text())
    if "mmseqs" in study:
        return study
    base = json.loads((path.parent / study["base_study"]).read_text())
    return {**base, **study}


def alpha_tag(alpha):
    return f"alpha_{alpha:g}".replace(".", "p")


def grid_cells(spec):
    """Return unique coordinates with the breadth cohort that supplies each depth curve."""
    cells = {(m, int(n)): int(n) for n, ms in spec["breadth"].items() for m in ms}
    for m, depths in spec["depth"].items():
        cohort = max(n for count, n in cells if count == int(m))
        for n in depths:
            cells[int(m), n] = cohort
    return cells


def natural_name(m, n):
    return f"n{n}_M{m}"


def synthetic_training(config):
    schedule = config["synthetic"]["training"].copy()
    return dict(model=dict(dropout=schedule.pop("dropout")), weight_decay=schedule.pop("weight_decay"), schedule=schedule)


def _synthetic_cells(config, scope):
    spec = config["synthetic"]
    if spec["mode"] != "coherent_domains":
        raise ValueError("P0 synthetic cells require coherent_domains")
    diag = spec["diagnostic"]
    diagnostic = scope == "synthetic_diag"
    tier = 3 if scope == "all" else 1
    for alpha in diag["alphas"] if diagnostic else config["alphas"]:
        tag = alpha_tag(alpha)
        folder = GRID / SYNTHETIC_SOURCE / tag
        for m, n in grid_cells(spec):
            if diagnostic and (m not in diag["M"] or n != diag["n"]):
                continue
            name = f"{SYNTHETIC_SOURCE}_{tag}_M{m}_n{n}"
            yield dict(
                name=name,
                alpha=alpha,
                M=m,
                n=n,
                tier=tier,
                role="synthetic",
                train=folder / f"train_M{m}_n{n}.npz",
                H=folder / "holdout_H_set{split}.npz",
                F=folder / "holdout_F_set{split}.npz",
                D=m * n * 256,
            )


def _natural_cells(config):
    natural = config["natural"]
    for (m, n), cohort in grid_cells(natural).items():
        name = natural_name(m, n)
        if cohort == 64 and m >= 16:
            folder = Path("demand_scaling/inter_cluster_n64")
            train = folder / f"train_M{m}.npz"
            h = folder / f"reserved_M{m}_set{{split}}.npz"
        else:
            folder = GRID / "natural"
            train = folder / f"train_{name}.npz"
            h = folder / f"holdout_H_{natural_name(m, cohort)}_set{{split}}.npz"
        yield dict(
            name=name,
            M=m,
            n=n,
            cohort=cohort,
            tier=1,
            role="p0_natural",
            train=train,
            H=h,
            F=config["holdout_F"],
        )
    for spec in config["datasets"]:
        if not spec.get("primary_mlm"):
            continue
        for value in spec.get("values", [None]):
            name = spec["name"].format(value=value)
            train = Path(spec["train"].format(value=value))
            h = spec["holdout_H"].replace("{value}", str(value))
            coordinates = {}
            if name.startswith("inter_cluster_M"):
                coordinates = dict(M=int(name.split("_M")[-1]), n=32, cohort=32)
            elif name.startswith("intra_cluster_"):
                coordinates = dict(M=18 if "_deep_" in name else 64, n=int(name.split("_n")[-1]))
            yield dict(
                name=name,
                tier=2 if name.startswith("inter_cluster_M") else 1,
                role=spec["role"],
                train=train,
                H=Path(h) if "/" in h else train.parent / h,
                F=config["holdout_F"],
                D=natural["measured_tokens"].get(name, spec.get("D")),
                **coordinates,
            )


def study_cells(config, scope="all"):
    if scope not in ("all", "natural", "synthetic", "synthetic_diag"):
        raise ValueError(f"Unknown scope: {scope}")
    if "mmseqs" in config:
        if scope not in ("all", "natural"):
            raise ValueError("MMseqs study has only natural ladders")
        from src.infosd.capacity_scaling.trainer import valid_receipt
        audit = Path(config["data_root"]) / MMSEQS_AUDIT
        if not valid_receipt(audit):
            raise ValueError("Stage the MMseqs study first or supply its sealed audit under --data-root")
        for cell in json.loads(audit.read_text())["cells"]:
            name = cell["name"]
            if not name.startswith("mmseqs_"):
                raise ValueError("Unexpected MMseqs dataset")
            yield dict(**cell, tier=1, train=f"train_{name}.npz",
                       H="holdout_H_" + cell["homologs"] + "_set{split}.npz", F="holdout_F_set{split}.npz")
        return
    if scope in ("all", "natural"):
        blind = {}
        preignition = []
        for cell in _natural_cells(config):
            if cell["tier"] == 2:
                preignition.append(cell)
            elif "M" in cell:
                yield cell
            else:
                blind[cell["name"]] = cell
        for name in config["natural"]["blind"]:
            if name in blind:
                yield blind.pop(name)
        yield from blind.values()
        yield from preignition
    if scope != "natural":
        yield from _synthetic_cells(config, scope)


def rung_window(cell, d, large):
    m, n = cell.get("M"), cell.get("n")
    if "alpha" in cell:
        if m <= 32 or n <= 16:
            return 0, 8
        if m <= 128 or (m == 256 and n <= 128):
            return 0, 10
        return (1, 11) if m <= 512 else (2, 12)
    if cell["name"] in large or d >= 8_000_000:
        return 2, 12
    return (1, 10) if d >= 1_500_000 else (0, 9)


def build_manifest(config, scope="all"):
    if (config["arch"], config["objective"]) != ("dense_transformer", "mlm_15"):
        raise ValueError("P0 requires dense_transformer and mlm_15")
    root = Path(config["data_root"])
    tasks = {}
    tiers = {}
    planned_tokens = {}
    for cell in study_cells(config, scope):
        train = root / cell["train"]
        d = cell.get("D")
        if "alpha" not in cell and train.is_file():
            with np.load(train) as data:
                d = int(data["lengths"].sum())
                if "mmseqs" in config and d != cell["D"]:
                    raise ValueError("Training token count differs from audit")
        elif d is None:
            # Offline planning only. The staged manifest reads exact lengths above.
            d = cell["M"] * cell["n"] * config["natural"]["planning_mean_length"]
            planned_tokens[cell["name"]] = d
        lo, hi = rung_window(cell, d, config["natural"]["large"])
        if "alpha" in cell:
            diag = config["synthetic"]["diagnostic"]
            if cell["n"] == diag["n"] and cell["M"] in diag["M"]:
                diagnostic_hi = LADDER_RUNGS.index(diag["max_rung"])
                hi = diagnostic_hi if scope == "synthetic_diag" else max(hi, diagnostic_hi)
        h, f = [[str(root / str(cell[key]).format(split=i)) for i in range(3)] for key in ("H", "F")]
        for rung in LADDER_RUNGS[lo : hi + 1]:
            task = make_task(
                config,
                cell["name"],
                cell["role"],
                config["arch"],
                config["objective"],
                rung,
                {},
                train,
                h,
                f,
                False,
                d,
                2,
            )
            if "alpha" in cell:
                task.update(synthetic_training(config))
                # The queue resumes by path. Keep the old unanchored runs separate.
                for key, base in (("output_path", "output_root"), ("checkpoint_path", "checkpoint_root")):
                    directory = Path(config[base])
                    task[key] = str(directory / ANCHORED_RUNS / Path(task[key]).relative_to(directory))
            if task["output_path"] in tasks:
                raise ValueError(f"Duplicate output for {cell['name']}")
            tasks[task["output_path"]] = task
        tiers[cell["name"]] = cell["tier"]
    return dict(wave="mmseqs_natural_mlm" if "mmseqs" in config else "p0_dense_mlm", tiers=tiers, planned_tokens=planned_tokens, tasks=list(tasks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--study", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scope", choices=("all", "natural", "synthetic", "synthetic_diag"), default="all")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_root:
        config["data_root"] = str(args.data_root)
    stem = args.scope if args.scope.startswith("synthetic") else "p0_dense_mlm"
    if "mmseqs" in config:
        stem = "mmseqs_natural_mlm"
    output = args.output or Path(config["output_root"]) / "manifests" / f"{stem}.json"
    manifest = build_manifest(config, args.scope)
    if manifest["planned_tokens"]:
        print("Offline token estimates in use. Rebuild on shared storage after staging for exact windows.")
    write_json_with_sha256(output, manifest)


if __name__ == "__main__":
    main()
