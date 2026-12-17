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

DEFAULT_CONFIG = ROOT / "configs/capacity_scaling/p0_dense_2d_study.json"
CONTROLS = ROOT / "results/demand_measurement/synthetic_controls"
TRUTH_NAME = "synthetic_p0_true_demand.json"
GRID = Path("p0_2d_grid")


def load_config(path=DEFAULT_CONFIG):
    study = json.loads(path.read_text())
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


def _synthetic_cells(config, tier):
    for alpha in config["alphas"]:
        tag = alpha_tag(alpha)
        folder = GRID / "synthetic" / tag
        for m, n in grid_cells(config["synthetic"]):
            name = f"synthetic_{tag}_M{m}_n{n}"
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
    if scope not in ("all", "natural", "synthetic"):
        raise ValueError(f"Unknown scope: {scope}")
    if scope != "synthetic":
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
        yield from _synthetic_cells(config, tier=1 if scope == "synthetic" else 3)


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
        elif d is None:
            # Offline planning only. The staged manifest reads exact lengths above.
            d = cell["M"] * cell["n"] * config["natural"]["planning_mean_length"]
            planned_tokens[cell["name"]] = d
        lo, hi = rung_window(cell, d, config["natural"]["large"])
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
            if task["output_path"] in tasks:
                raise ValueError(f"Duplicate output for {cell['name']}")
            tasks[task["output_path"]] = task
        tiers[cell["name"]] = cell["tier"]
    return dict(wave="p0_dense_mlm", tiers=tiers, planned_tokens=planned_tokens, tasks=list(tasks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scope", choices=("all", "natural", "synthetic"), default="all")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_root:
        config["data_root"] = str(args.data_root)
    output = args.output or Path(config["output_root"]) / "manifests/p0_dense_mlm.json"
    manifest = build_manifest(config, args.scope)
    if manifest["planned_tokens"]:
        print("Offline token estimates in use. Rebuild on shared storage after staging for exact windows.")
    write_json_with_sha256(output, manifest)


if __name__ == "__main__":
    main()
