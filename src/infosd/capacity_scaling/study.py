"""Shared Phase B geometry, staged dataset inventory, and resource policy."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from .trainer import valid_receipt

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs/capacity_scaling"
DEFAULT_CONFIG = CONFIGS / "synthetic_benchmark_study.json"
MMSEQS_CONFIG = CONFIGS / "mmseqs_natural_study.json"
P0_STUDIES = ("mmseqs_natural", "synthetic_benchmark")
JOINT_STUDIES = (*P0_STUDIES, "cath_pfam_benchmark")
INDEX = "staged_datasets.json"
UNSTAGEABLE = "unstageable_cells"
TRUTH = "synthetic_domain_true_demand.json"
GRID_WAVES = ("coarse_anchor", "fine_fill")
WAVES = ("ignition_gate", *GRID_WAVES, "blind")
SEED_INDICES = (0, 1, 2)


def load_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text())


def study_cells(config):
    """Enumerate coordinates once while retaining their membership on both axes."""
    grid = config["grid"]
    coordinates = defaultdict(lambda: [set(), set()])
    for wave in GRID_WAVES:
        for n in grid["breadth_depths"]:
            for m in grid["breadth"][wave]:
                coordinates[m, n][0].add(wave)
        for m in grid["depth_widths"]:
            for n in grid["depth"][wave]:
                coordinates[m, n][1].add(wave)
    ignition = config.get("ignition_gate", {})
    for m in ignition.get("M", []):
        for n in ignition["n"]:
            coordinates[m, n]

    for alpha in config.get("alphas", [None]):
        prefix = config["benchmark"]
        if alpha is not None:
            prefix += f"_alpha_{alpha:g}".replace(".", "p")
        for (m, n), (breadth, depth) in sorted(coordinates.items()):
            is_ignition = m in ignition.get("M", []) and n in ignition["n"]
            waves = breadth | depth | ({"ignition_gate"} if is_ignition else set())
            yield dict(
                name=f"{prefix}_M{m}_n{n}", M=m, n=n, breadth=sorted(breadth),
                depth=sorted(depth), waves=[wave for wave in WAVES if wave in waves],
                role="calibration", **({"alpha": alpha} if alpha is not None else {}),
            )
    if blind := config.get("blind"):
        sources = {f"blind_natural_{m}x": m for m in blind["multipliers"]}
        common = dict(role="blind", waves=["blind"])
        for name, multiplier in sources.items():
            yield dict(name=name, multiplier=multiplier, budget=blind["D_cal"] * multiplier, **common)
        for control in blind.get("controls", []):
            if "pruned_from" in control:
                source = control["pruned_from"]
                cap = control["prune_cap"]
                if source not in sources or type(cap) is not int or cap <= 0:
                    raise ValueError("Invalid blind pruning source or cap")
                yield dict(name=f"{source}_pruned{cap}", multiplier=sources[source],
                           mode="pruned_clusters", **control, **common)
            else:
                multiplier, cap = control["multiplier"], control["cap"]
                source = f"blind_natural_{multiplier}x"
                if source not in sources or type(cap) is not int or cap <= 0:
                    raise ValueError("Invalid blind multiplier or cap")
                yield dict(name=f"{source}_capped{cap}", budget=blind["D_cal"] * multiplier, **control, **common)


def cell_directory(name, seed_idx):
    return Path(f"seed_{seed_idx}") / name


def staged_cells(config):
    path = Path(config["data_root"]) / INDEX
    return json.loads(path.read_text()) if path.exists() else {}


def read_sealed_json(path):
    if not valid_receipt(path):
        raise ValueError(f"Missing or invalid sealed JSON at {path}")
    return json.loads(Path(path).read_text())


def seed_count(cell, d, *, turning=False):
    if cell["role"] == "blind":
        return {8: 3, 16: 3 if turning else 2, 32: 2 if turning else 1, 64: 1, 128: 1}[cell["multiplier"]]
    if cell["M"] <= 128 or d <= 5_000_000:
        return 3
    return 3 if turning else 1


def gpu_allocation(p, d, slots_per_gpu):
    """Return GPU count and slots used on each GPU."""
    if slots_per_gpu < 1:
        raise ValueError("Expected at least one slot per GPU")
    if d > 16_777_216 and (p > 200_000_000 or (p >= 100_000_000 and d > 64_000_000)):
        return (4 if p >= 300_000_000 or d > 128_000_000 else 2), slots_per_gpu
    if p <= 8_500_000 and d > 25_000_000:
        return 1, min(slots_per_gpu, 2)
    if p <= 8_000_000 and d <= 25_000_000:
        return 1, 1
    if 8_000_000 < p <= 55_000_000 and d <= 32_000_000:
        return 1, min(slots_per_gpu, 2 if p <= 25_000_000 else 3)
    return 1, slots_per_gpu
