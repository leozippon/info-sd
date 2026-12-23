"""Stage the domain-anchored synthetic or curated CATH/Pfam benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.stage_mmseqs_natural_benchmark import add_natural_arguments, natural_options
from scripts.capacity_scaling.stage_mmseqs_natural_benchmark import stage as stage_natural
from src.infosd.capacity_scaling.cross_domain_global import singleton_split, write_singleton_bundle
from src.infosd.capacity_scaling.data import H_0, VOCAB_SIZE
from src.infosd.capacity_scaling.global_rulebook_dial import rulebook_truth_matches
from src.infosd.capacity_scaling.staging import (
    cell_ready,
    linked_archive,
    publish_cell,
    staging_lock,
    write_archive,
)
from src.infosd.capacity_scaling.study import (
    DEFAULT_CONFIG,
    MIN_CALIBRATION_TOKENS,
    SEED_INDICES,
    TRUTH,
    WAVES,
    cell_directory,
    load_config,
    select_cells,
    staged_cells,
    study_cells,
    synthetic_pool_config,
    wave_seed_indices,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import write_json_with_sha256
from src.infosd.synthetic_pool import compute_global_rulebook_true_demand, sample_global_rulebook
from src.infosd.synthetic_pool.hamiltonian import (
    ExactBlockTreeSolver,
    build_synthetic_hamiltonian,
    domain_assignments,
)
from src.infosd.synthetic_pool.true_demand import compute_domain_true_demand, evaluate_gate_one


def fresh(solver, ids, used, seed):
    """Redraw exact collisions against heldout sequences or within the draw."""
    rows = np.empty((len(ids), solver.seq_len), dtype=np.uint8)
    pending = np.arange(len(ids))
    for attempt in range(32):
        if not len(pending):
            return rows
        draws = solver.sample_equilibrium_sequences(ids[pending], seed=seed + attempt, batch_size=512)
        rejected = []
        for i, seq in zip(pending, draws, strict=True):
            key = seq.tobytes()
            if key in used:
                rejected.append(i)
            else:
                rows[i] = seq
                used.add(key)
        pending = np.asarray(rejected, dtype=np.int64)
    raise RuntimeError("Failed to obtain disjoint equilibrium sequences")


def synthetic_archive(path, solver, ids, used, seed):
    if valid_receipt(path):
        with np.load(path) as data:
            used.update(row.tobytes() for row in data["tokens_flat"].reshape(-1, solver.seq_len))
        return
    rows = fresh(solver, ids, used, seed)
    write_archive(path, rows.reshape(-1), np.full(len(ids), solver.seq_len, dtype=np.int32), ids)


def build_truth(config, cells, seed_indices=SEED_INDICES):
    """Exact analytical demand of every cell and seed. It follows from the table draws, not from sequences."""
    seen = max(c["M"] for c in study_cells(config) if "alpha" in c)
    records = []
    for i in seed_indices:
        for alpha in sorted({c["alpha"] for c in cells}):
            cfg = synthetic_pool_config(config, alpha, i)
            selected = [c for c in cells if c["alpha"] == alpha]
            # Staged pools assign tables across all seen families, so narrower cells read a prefix.
            tables = domain_assignments(seen, alpha, cfg.master_seed, cfg.n_domains)[1]
            grid = compute_domain_true_demand(
                cfg, sorted({c["M"] for c in selected}), sorted({c["n"] for c in selected}), tables,
            )["grid"]
            for cell in selected:
                point = grid[f"M{cell['M']}"][f"n{cell['n']}"]
                records.append(dict(
                    alpha=alpha, source="synthetic_domain", seed_idx=i, contact_mode=cfg.contact_mode,
                    delta_h_reuse_star=H_0 - point["L_H_mlm15_star"], **point,
                ))
    return records


def write_truth(config, path):
    """Seal the analytical demand of the whole grid together with the Gate 1 audit of its pool."""
    cells = [c for c in study_cells(config) if "alpha" in c]
    write_json_with_sha256(path, dict(
        cells=build_truth(config, cells), master_seed=config["seed"], gate_one=evaluate_gate_one(config["seed"]),
    ))


def stage_alpha(config, ham, cells, folder, seed_idx, inventory, device):
    solver = ExactBlockTreeSolver(ham, device=device)
    seen = len(ham.motif_table_ids)
    used = set()
    holds = {}
    folds = np.array_split(np.arange(seen, len(ham.site_fields)), 3)
    for i, families in enumerate(folds):
        for tier, ids in (("H", np.repeat(np.arange(seen), 2)), ("F", np.repeat(families, 4))):
            path = folder / f"holdout_{tier}_set{i}.npz"
            synthetic_archive(path, solver, ids, used, 1000 * (i + 1) + (100 if tier == "F" else 0))
            holds[tier, i] = path
    for cell in cells:
        folder = Path(config["data_root"]) / cell_directory(cell["name"], seed_idx)
        for (tier, i), path in holds.items():
            linked_archive(path, folder / f"holdout_{tier}_set{i}.npz")
        m, n = cell["M"], cell["n"]
        ids = np.repeat(np.arange(m), n)
        draw_seed = int(np.random.SeedSequence([config["seed"], seed_idx, m, n]).generate_state(1)[0])
        synthetic_archive(folder / "train.npz", solver, ids, set(used), draw_seed)
        publish_cell(config, cell, seed_idx, inventory, m * n * solver.seq_len)


def stage_rulebook(config, cell, seed_idx, inventory):
    """Share each rulebook across objectives and draw independent training and F panels."""
    name = cell["name"]
    directory = Path(config["data_root"]) / cell_directory(name, seed_idx)
    truth = compute_global_rulebook_true_demand(cell["B_bits"], cell["M"])
    records = inventory.setdefault("calibration_truth", {}).setdefault(name, {})
    key = str(seed_idx)
    if key in inventory.get(name, {}):
        stems = ["train", *(f"holdout_F_set{i}" for i in range(3))]
        if (not rulebook_truth_matches(records.get(key, {}), truth)
                or inventory[name][key] != cell["M"] * cell["seq_len"]
                or not all(valid_receipt(directory / f"{stem}.npz") for stem in stems)):
            raise ValueError(f"Missing or invalid published rulebook for {name}, seed {seed_idx}")
        return

    def draw(n, panel):
        values = sample_global_rulebook(cell["B_bits"], n, seed=cell["seed_base"] + seed_idx, split_index=panel)
        return singleton_split([row.tobytes() for row in values], [f"{panel}_{i}" for i in range(n)], VOCAB_SIZE)

    folds = [draw(config["global_rulebook_dial"]["fold_size"], i + 1) for i in range(3)]
    d = write_singleton_bundle(directory, draw(cell["M"], 0), folds, **truth)
    records[key] = truth
    publish_cell(config, cell, seed_idx, inventory, d)


def stage_synthetic(config, *, wave=None, cells=None, device="cpu", truth=False, min_tokens=MIN_CALIBRATION_TOKENS):
    root = Path(config["data_root"])
    all_cells = list(study_cells(config))
    selected = select_cells(all_cells, wave, cells)
    if not selected:
        raise ValueError("No synthetic cells in the selected wave")
    by_alpha = defaultdict(list)
    rulebooks = []
    for cell in selected:
        if "alpha" in cell:
            by_alpha[cell["alpha"]].append(cell)
        else:
            rulebooks.append(cell)
    seen = max(c["M"] for c in all_cells if "alpha" in c)
    pool = synthetic_pool_config(config, config["alphas"][0])
    # An inventory staged from another pool geometry or contact law must never satisfy this study.
    geometry = dict(seq_len=pool.seq_len, contact_mode=pool.contact_mode, contact_betas=[
        pool.beta_anchor, pool.beta_cons, pool.beta_root, pool.beta_group, pool.beta_partner,
    ])
    with staging_lock(root, dict(config, **geometry)):
        inventory = staged_cells(config)
        for cell in rulebooks:
            for i in config["global_rulebook_dial"]["seed_indices"]:
                stage_rulebook(config, cell, i, inventory)
        for i in wave_seed_indices(config, wave):
            for alpha, alpha_cells in by_alpha.items():
                pending = [c for c in alpha_cells if not cell_ready(config, c, i, inventory)
                           and c["M"] * c["n"] * pool.seq_len >= min_tokens]
                if not pending:
                    continue
                # Every wave draws from the full pool, so a pilot cell is the same dataset as its grid cell.
                ham = build_synthetic_hamiltonian(synthetic_pool_config(config, alpha, i),
                                                  n_families=seen + 3 * 128, n_seen_families=seen, device=device)
                folder = root / f"seed_{i}" / f"alpha_{alpha:g}".replace(".", "p")
                stage_alpha(config, ham, pending, folder, i, inventory, device)
        if truth:
            write_truth(config, root / TRUTH)
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--wave", choices=WAVES)
    parser.add_argument("--cells", nargs="+", help="Synthetic cell names or suffixes such as M64_n128")
    add_natural_arguments(parser)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--truth", action="store_true", help="Also seal the analytical demand in the data root")
    parser.add_argument("--truth-output", type=Path,
                        help="Seal the analytical demand and the Gate 1 audit here without staging sequences")
    args = parser.parse_args()
    config = load_config(args.study)
    if args.data_root:
        config["data_root"] = str(args.data_root)
    if (args.cells or args.truth_output) and config["benchmark"] != "synthetic_benchmark":
        parser.error("--cells and --truth-output apply to the synthetic study")
    if args.truth_output:
        write_truth(config, args.truth_output)
    elif config["benchmark"] == "synthetic_benchmark":
        stage_synthetic(config, wave=args.wave, cells=args.cells, device=args.device, truth=args.truth)
    elif config["benchmark"] == "cath_pfam_benchmark":
        stage_natural(natural_options(config, args), wave=args.wave, chunk_source=args.chunk_source,
                      curated=True, proxy=args.proxy)
    else:
        parser.error("Select the synthetic or curated CATH/Pfam study")


if __name__ == "__main__":
    main()
