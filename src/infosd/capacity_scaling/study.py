"""Shared study geometry, staged dataset inventory, and resource policy."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from .backbones import LADDER_RUNGS
from .trainer import MIN_COMPILE_PARAMETERS, valid_receipt
from ..synthetic_pool.hamiltonian import HamiltonianConfig, RULEBOOK_LENGTH

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs/capacity_scaling"
DEFAULT_CONFIG = CONFIGS / "synthetic_benchmark_study.json"
MMSEQS_CONFIG = CONFIGS / "mmseqs_natural_study.json"
MIN_CALIBRATION_TOKENS = 1_000_000
MAX_SEQUENCE_LENGTH = 384
CLUSTERED_STUDIES = ("mmseqs_natural", "synthetic_benchmark")
DENOVO_SHOWDOWN = "denovo_showdown"
DENOVO_SHOWDOWN_CONFIG = CONFIGS / f"{DENOVO_SHOWDOWN}_study.json"
EXPLICIT_PRIORS = "explicit_priors"
EXPLICIT_PRIORS_CONFIG = CONFIGS / f"{EXPLICIT_PRIORS}_study.json"
CROSS_DOMAIN = "cross_domain_global"
CROSS_DOMAIN_CONFIG = CONFIGS / f"{CROSS_DOMAIN}_study.json"
FROZEN_STUDIES = ("cath_pfam_benchmark",)
F_ONLY_STUDIES = (DENOVO_SHOWDOWN, EXPLICIT_PRIORS, CROSS_DOMAIN)
JOINT_STUDIES = (*CLUSTERED_STUDIES, *F_ONLY_STUDIES, *FROZEN_STUDIES)
INDEX = "staged_datasets.json"
UNSTAGEABLE = "unstageable_cells"
BELOW_FLOOR = "below_floor_cells"
TRUTH = "synthetic_domain_true_demand.json"
GRID_WAVES = ("coarse_anchor", "fine_fill")
PILOT_WAVE = "gate2_pilot"
SINGLETON_CONTROL = "singleton_control"
WAVES = ("ignition_gate", PILOT_WAVE, *GRID_WAVES, "blind", SINGLETON_CONTROL, "shallow_wide_triangle")
SEED_INDICES = (0, 1, 2)
MOE_SWEEP = "moe_sweep"


def load_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text())


def study_cells(config):
    """Enumerate coordinates once while retaining their membership on both axes."""
    if config["benchmark"] == DENOVO_SHOWDOWN:
        for m in config["widths"]:
            yield dict(name=f"structural_singletons_M{m}_n1", M=m, n=1, role=SINGLETON_CONTROL,
                       waves=[SINGLETON_CONTROL], selection_tier="F", extra_holdout_F=["F_denovo"])
        return
    if config["benchmark"] == EXPLICIT_PRIORS:
        for name, arm in config["arms"].items():
            yield dict(name=name, n=1, role=SINGLETON_CONTROL, waves=[SINGLETON_CONTROL],
                       objective=config["objective"], selection_tier=config["selection_tier"], **arm)
        return
    if config["benchmark"] == CROSS_DOMAIN:
        common = dict(n=1, waves=[SINGLETON_CONTROL], role=SINGLETON_CONTROL,
                      objective="ar", selection_tier="F", max_rung=config["max_rung"])
        for domain, spec in config["domains"].items():
            for control in ["baseline", *spec.get("controls", [])]:
                prior = spec["prior_vocab_size"] if control in ("prior", "shuffled") else 0
                for m in spec["M"]:
                    yield dict(**common, name=f"{domain}_{control}_M{m}_n1", M=m, domain=domain,
                               control=control, vocab_size=spec["vocab_size"], prior_vocab_size=prior,
                               seq_len=spec["seq_len"], extra_holdout_F=spec.get("extra_holdout_F", []))
        dial = config.get("bit_dial")
        if not dial:
            return
        for v in dial["vocab_sizes"]:
            for bits in dial["B_bits"]:
                yield dict(**common, name=f"bit_dial_V{v}_B{bits}_M{dial['M']}_n1", M=dial["M"],
                           domain="bit_dial", control="baseline", B_bits=bits, vocab_size=v,
                           prior_vocab_size=0, seq_len=dial["seq_len"], extra_holdout_F=[])
        return
    grid = config["grid"]
    retained = grid.get("retained_depth_slices", {})
    coordinates = defaultdict(lambda: [set(), set()])
    for wave in GRID_WAVES:
        for n in grid["breadth_depths"]:
            for m in grid["breadth"][wave]:
                coordinates[m, n][0].add(wave)
        for m in grid["depth_widths"]:
            for n in grid["depth"][wave]:
                coordinates[m, n][1].add(wave)
        for m in retained.get("M", []):
            for n in retained[wave]:
                coordinates[m, n][1].add(wave)
    ignition = config.get("ignition_gate", {})
    for m in ignition.get("M", []):
        for n in ignition["n"]:
            coordinates[m, n]
    pilot = config.get(PILOT_WAVE, {})
    if unknown := set(pilot.get("cells", ())) - {f"M{m}_n{n}" for m, n in coordinates}:
        raise ValueError(f"Pilot cells outside the grid: {sorted(unknown)}")

    for alpha in config.get("alphas", [None]):
        prefix = config["benchmark"]
        if alpha is not None:
            prefix += f"_alpha_{alpha:g}".replace(".", "p")
        for (m, n), (breadth, depth) in sorted(coordinates.items()):
            is_ignition = m in ignition.get("M", []) and n in ignition["n"]
            waves = breadth | depth | ({"ignition_gate"} if is_ignition else set())
            if alpha is not None and alpha == pilot.get("alpha") and f"M{m}_n{n}" in pilot["cells"]:
                waves.add(PILOT_WAVE)
            yield dict(
                name=f"{prefix}_M{m}_n{n}", M=m, n=n, breadth=sorted(breadth),
                depth=sorted(depth), waves=[wave for wave in WAVES if wave in waves],
                role="calibration", **({"alpha": alpha} if alpha is not None else {}),
            )
    for depth, widths in config.get("shallow_wide_triangle", {}).items():
        n = int(depth)
        for m in widths:
            yield dict(name=f"{config['benchmark']}_M{m}_n{n}", M=m, n=n, role="calibration",
                       waves=["shallow_wide_triangle"], breadth=["shallow_wide_triangle"], depth=[], shallow_wide=True)
    if dial := config.get("global_rulebook_dial"):
        for arm in dial["arms"]:
            m = arm["M"]
            for bits in arm["B_bits"]:
                yield dict(name=f"synthetic_global_bit_dial_B{bits}_M{m}_n1", M=m, n=1, B_bits=bits,
                           seq_len=RULEBOOK_LENGTH, role=SINGLETON_CONTROL, waves=[SINGLETON_CONTROL],
                           domain="synthetic_global_bit_dial", dial_role=arm["role"], seed_base=dial["seed"],
                           objectives=dial["objectives"], selection_tier=dial["selection_tier"],
                           max_rung=dial["max_rung"], objective_max_rung={
                               obj: spec.get(str(bits), dial["max_rung"])
                               for obj, spec in arm.get("objective_max_rung", {}).items()
                           })
    if blind := config.get("blind"):
        sources = {f"blind_natural_{m}x": m for m in blind.get("multipliers", [])}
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
        for budget in blind.get("sequence_random_budgets", []):
            if type(budget) is not int or budget <= 0:
                raise ValueError("Expected a positive sequence-random residue budget")
            scale = str(budget) if budget % 1_000_000 else f"{budget // 1_000_000}m"
            yield dict(name=f"blind_natural_seq_{scale}", budget=budget, mode="sequence_random", **common)
    if (control := config.get(SINGLETON_CONTROL)) is not None:
        if not isinstance(control, dict):
            raise ValueError("Expected singleton_control settings")
        widths = control.get("widths")
        if (not isinstance(widths, list) or not widths or any(type(m) is not int or m <= 0 for m in widths)
                or len(set(widths)) != len(widths) or any((m, 1) in coordinates for m in widths)):
            raise ValueError("Expected distinct positive singleton_control widths outside the n=1 grid")
        extended = control.get("extended_widths", [])
        reference = config.get("singleton_ar_reference", {})
        if not set(extended).union(reference.get("widths", [])).issubset(widths):
            raise ValueError("Extension and reference widths must be staged singleton controls")
        for m in widths:
            yield dict(name=f"{config['benchmark']}_M{m}_n1", M=m, n=1, breadth=[], depth=[],
                       waves=[SINGLETON_CONTROL], role=SINGLETON_CONTROL, max_rung=control.get("max_rung"),
                       selection_tier=control.get("selection_tier", "F"),
                       extended_max_rung=control["extended_max_rung"] if m in extended else None)


def base_rungs(cell):
    """Use the configured singleton extension when present, otherwise the standard ceiling."""
    maximum = cell.get("extended_max_rung") or cell.get("max_rung")
    return LADDER_RUNGS[:LADDER_RUNGS.index(maximum) + 1] if maximum else LADDER_RUNGS


def select_cells(cells, wave=None, names=None):
    """Keep the cells of a wave and, when names are given, those whose name is or ends with one of them."""
    chosen = [c for c in cells if wave is None or wave in c["waves"]]
    if names:
        matches = {s: [c for c in chosen if c["name"] == s or c["name"].endswith(f"_{s}")] for s in names}
        if unmatched := [s for s, found in matches.items() if not found]:
            raise ValueError(f"No cell matches {unmatched}")
        chosen = [c for c in chosen if any(c in found for found in matches.values())]
    return chosen


def wave_seed_indices(config, wave):
    """Seed indices a wave stages and trains. Only a wave that names its seeds narrows them."""
    return tuple(config.get(wave, {}).get("seed_indices", SEED_INDICES)) if wave else SEED_INDICES


def synthetic_pool_config(config, alpha, seed_idx=0):
    """The pool of a synthetic study, the one source of its sequence length and contact mode."""
    return HamiltonianConfig.coherent_domains(alpha, master_seed=config["seed"] + seed_idx)


def moe_sweep_variants(config):
    """Yield ``(cell, base rung, n_experts)`` of the fixed-active expert sweeps on the anchor cells."""
    sweep = config[MOE_SWEEP]
    cells = {c["name"]: c for c in study_cells(config)}
    prefix = f"{config['benchmark']}_alpha_{sweep['alpha']:g}".replace(".", "p")
    for anchor, rung in sweep["anchors"].items():
        if f"{prefix}_{anchor}" not in cells:
            raise ValueError(f"Expert sweep anchor {anchor} is outside the grid")
        for n_experts in sweep["n_experts"]:
            yield cells[f"{prefix}_{anchor}"], rung, n_experts


def cell_directory(name, seed_idx):
    return Path(f"seed_{seed_idx}") / name


def staged_cells(config):
    path = Path(config["data_root"]) / INDEX
    if config["benchmark"] == EXPLICIT_PRIORS:
        return read_sealed_json(path) if path.is_file() else {}
    if config["benchmark"] == CROSS_DOMAIN:
        return json.loads(path.read_text().strip() or "{}") if path.is_file() else {}
    inventory = json.loads(path.read_text()) if path.exists() else {}
    if UNSTAGEABLE in inventory or BELOW_FLOOR in inventory:
        names = {cell["name"] for cell in study_cells(config)}
        for key in (UNSTAGEABLE, BELOW_FLOOR):
            if key in inventory:
                inventory[key] = {k: v for k, v in inventory[key].items() if k in names}
    return inventory


def seed_token_bound(cell, inventory):
    """Bound the smallest seed by measured counts, or by sequence length before sampling."""
    name = cell["name"]
    upper = cell.get("M", 0) * cell.get("n", 0) * MAX_SEQUENCE_LENGTH
    measured = inventory.get(name, {})
    return inventory.get(BELOW_FLOOR, {}).get(name, min(measured.values(), default=upper))


def read_sealed_json(path):
    if not valid_receipt(path):
        raise ValueError(f"Missing or invalid sealed JSON at {path}")
    return json.loads(Path(path).read_text())


def fold_paths(folder, track):
    return [str(folder / f"holdout_{track}_set{i}.npz") for i in range(3)]


def extra_f_paths(config, cell, seed_idx):
    """Find complete paired views in the cell or the shared standalone panel."""
    root = Path(config["data_root"])
    inventory = Path(config.get("inventory_dir", root))
    shared = Path("standalone_F")
    metadata = inventory / shared / "splits.json"
    declared = read_sealed_json(metadata)["tracks"] if metadata.is_file() else ()
    paths = {}
    for track in ("F_pairwise_isolated", "F_len_matched", "F_denovo"):
        for relative in (cell_directory(cell["name"], seed_idx), shared):
            if ((relative == shared and track in declared)
                    or all(Path(p).is_file() for p in fold_paths(inventory / relative, track))):
                paths[track] = fold_paths(root / relative, track)
                break
    if "F_denovo" not in paths:
        relative = Path(DENOVO_SHOWDOWN) / "F_denovo"
        locations = [(inventory.parent / relative, root.parent / relative)]
        if config.get("f_denovo_dir"):
            explicit = Path(config["f_denovo_dir"])
            locations.insert(0, (explicit, explicit))
        for source, destination in locations:
            metadata = source / "splits.json"
            if metadata.is_file():
                read_sealed_json(metadata)
            elif not all(Path(p).is_file() for p in fold_paths(source, "F_denovo")):
                continue
            paths["F_denovo"] = fold_paths(destination, "F_denovo")
            break
    return paths


def completes_right_edge(cell):
    """The widest MMseqs2 calibration cells and the largest blind budgets fix the large-M asymptote."""
    if cell["role"] == "blind":
        return cell.get("multiplier", 0) >= 64
    return cell["M"] >= 512 and cell["name"].startswith("mmseqs_natural")


def is_priority_task(task):
    return task.get("benchmark") in (*CLUSTERED_STUDIES, *F_ONLY_STUDIES)


def seed_count(cell, d, *, turning=False):
    return len(SEED_INDICES) if cell["role"] in ("blind", SINGLETON_CONTROL) or d >= MIN_CALIBRATION_TOKENS else 0


def gpu_allocation(p, d, slots_per_gpu):
    """Return GPU count and slots used on each GPU."""
    if slots_per_gpu < 1:
        raise ValueError("Expected at least one slot per GPU")
    if d > 16_777_216 and (p > 200_000_000 or (p >= 100_000_000 and d > 64_000_000)):
        return (4 if p >= 300_000_000 or d > 128_000_000 else 2), slots_per_gpu
    if (p >= 25_000_000
            or (p > 8_500_000 and d > 32_000_000)
            or (p >= MIN_COMPILE_PARAMETERS and d > 64_000_000)):
        return 1, slots_per_gpu
    if p <= 8_000_000 and d <= 25_000_000:
        return 1, 1
    return 1, min(slots_per_gpu, 2)
