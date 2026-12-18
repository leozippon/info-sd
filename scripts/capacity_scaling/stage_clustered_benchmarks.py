"""Stage the domain-anchored synthetic or curated CATH/Pfam benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.stage_mmseqs_natural_benchmark import add_natural_arguments, natural_options
from scripts.capacity_scaling.stage_mmseqs_natural_benchmark import stage as stage_natural
from src.infosd.capacity_scaling.data import H_0
from src.infosd.capacity_scaling.staging import (
    cell_ready,
    linked_archive,
    publish_cell,
    staging_lock,
    write_archive,
)
from src.infosd.capacity_scaling.study import (
    DEFAULT_CONFIG,
    SEED_INDICES,
    TRUTH,
    WAVES,
    cell_directory,
    load_config,
    staged_cells,
    study_cells,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import write_json, write_json_with_sha256
from src.infosd.synthetic_pool.hamiltonian import (
    DOMAIN_CONTACTS,
    ExactBlockTreeSolver,
    HamiltonianConfig,
    build_synthetic_hamiltonian,
)
from src.infosd.synthetic_pool.true_demand import compute_synthetic_true_demand


def fresh(solver, ids, used, seed):
    """Redraw exact collisions against heldout sequences or within the draw."""
    rows = np.empty((len(ids), 256), dtype=np.uint8)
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
            used.update(row.tobytes() for row in data["tokens_flat"].reshape(-1, 256))
        return
    rows = fresh(solver, ids, used, seed)
    write_archive(path, rows.reshape(-1), np.full(len(ids), 256, dtype=np.int32), ids)


def build_truth(ham, cells, device):
    grid = compute_synthetic_true_demand(
        ham, m_grid=sorted({c["M"] for c in cells}), n_grid=sorted({c["n"] for c in cells}), device=device,
    )
    records = []
    for cell in cells:
        m, n = cell["M"], cell["n"]
        point = grid["grid"][f"M{m}"][f"n{n}"]
        records.append(dict(
            alpha=grid["alpha"], source="synthetic_domain",
            delta_h_reuse_star=H_0 - point["L_H_mlm15_star"],
            **point, **grid["domain_identification"][f"M{m}"],
        ))
    return records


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
        if cell_ready(config, cell, seed_idx, inventory):
            continue
        folder = Path(config["data_root"]) / cell_directory(cell["name"], seed_idx)
        for (tier, i), path in holds.items():
            linked_archive(path, folder / f"holdout_{tier}_set{i}.npz")
        m, n = cell["M"], cell["n"]
        ids = np.repeat(np.arange(m), n)
        draw_seed = int(np.random.SeedSequence([config["seed"], seed_idx, m, n]).generate_state(1)[0])
        synthetic_archive(folder / "train.npz", solver, ids, set(used), draw_seed)
        publish_cell(config, cell, seed_idx, inventory, m * n * 256)


def stage_synthetic(config, *, wave=None, device="cpu", truth=False):
    root = Path(config["data_root"])
    all_cells = list(study_cells(config))
    cells = [c for c in all_cells if wave is None or wave in c["waves"]]
    if not cells:
        raise ValueError("No synthetic cells in the selected wave")
    by_alpha = defaultdict(list)
    for cell in all_cells:
        by_alpha[cell["alpha"]].append(cell)
    seen = max(c["M"] for c in all_cells)
    # An inventory from the old five-class pool must never satisfy this study.
    with staging_lock(root, dict(config, amino_acid_contacts_per_domain=DOMAIN_CONTACTS)):
        inventory = staged_cells(config)
        for i in SEED_INDICES:
            for alpha, alpha_cells in by_alpha.items():
                selected = [c for c in cells if c["alpha"] == alpha]
                folder = root / f"seed_{i}" / f"alpha_{alpha:g}".replace(".", "p")
                truth_path = folder / TRUTH
                if (all(cell_ready(config, c, i, inventory) for c in selected)
                        and (not truth or truth_path.is_file())):
                    continue
                cfg = HamiltonianConfig.coherent_domains(alpha, master_seed=config["seed"] + i)
                ham = build_synthetic_hamiltonian(cfg, n_families=seen + 3 * 128, n_seen_families=seen,
                                                  device=device)
                stage_alpha(config, ham, selected, folder, i, inventory, device)
                if truth and not truth_path.is_file():
                    write_json(truth_path, dict(cells=build_truth(ham, alpha_cells, device),
                                                seed_idx=i, master_seed=cfg.master_seed))
        if truth:
            write_json_with_sha256(
                root / TRUTH,
                dict(cells=[dict(row, seed_idx=i)
                            for i in SEED_INDICES for alpha in by_alpha
                            for row in json.loads(
                                (root / f"seed_{i}" / f"alpha_{alpha:g}".replace(".", "p") / TRUTH).read_text()
                            )["cells"]],
                     master_seed=config["seed"]),
            )
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--wave", choices=WAVES)
    add_natural_arguments(parser)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--truth", action="store_true", help="Also stage per-seed analytical demand")
    args = parser.parse_args()
    config = load_config(args.study)
    if args.data_root:
        config["data_root"] = str(args.data_root)
    if config["benchmark"] == "synthetic_benchmark":
        stage_synthetic(config, wave=args.wave, device=args.device, truth=args.truth)
    elif config["benchmark"] == "cath_pfam_benchmark":
        stage_natural(natural_options(config, args), wave=args.wave, chunk_source=args.chunk_source,
                      curated=True, proxy=args.proxy)
    else:
        parser.error("Select the synthetic or curated CATH/Pfam study")


if __name__ == "__main__":
    main()
