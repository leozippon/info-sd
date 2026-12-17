"""Stage nested P0 protein archives and the compact analytical demand table on shared storage."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.build_p0_manifest import (
    CONTROLS,
    DEFAULT_CONFIG,
    GRID,
    TRUTH_NAME,
    SYNTHETIC_SOURCE,
    study_cells,
    alpha_tag,
    grid_cells,
    load_config,
    natural_name,
)
from src.infosd.capacity_scaling.data import H_0, load_archive
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import sha256_file, write_json_with_sha256
from src.infosd.synthetic_pool.hamiltonian import (
    ExactBlockTreeSolver,
    HamiltonianConfig,
    build_synthetic_hamiltonian,
)
from src.infosd.synthetic_pool.true_demand import compute_synthetic_true_demand



def _sealed(path):
    return path.is_file() and Path(f"{path}.sha256").is_file()


def _write_archive(path, tokens, lengths, names, *, overwrite=False, **metadata):
    if not overwrite and _sealed(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    labels, ids = np.unique(names, return_inverse=True)
    np.savez(
        path,
        tokens_flat=tokens,
        lengths=lengths,
        offsets=np.r_[0, lengths.cumsum()],
        cluster_ids=ids.astype(np.int32),
        cluster_names=labels.astype(str),
        **metadata,
    )
    Path(f"{path}.sha256").write_text(f"{sha256_file(path)}  {path.name}\n")


def _write_subset(path, split, indices):
    if _sealed(path):
        return
    subset = split.subset(np.asarray(indices, dtype=np.int64))
    _write_archive(path, subset.tokens_flat.numpy(), subset.lengths.numpy(), subset.cluster_ids)


def _group(split):
    groups = defaultdict(list)
    for i, label in enumerate(split.cluster_ids):
        if split.named_clusters is None or split.named_clusters[i]:
            groups[label].append(i)
    return groups


def _disjoint(splits, forbidden=()):
    seen = set(forbidden)
    for split in splits:
        seqs = split.sequences()
        if not seen.isdisjoint(seqs):
            raise ValueError("Exact sequence overlap between train or holdout splits")
        seen.update(seqs)
    return seen


def stage_cohort(out, train, homologs, folds, cohort, cells):
    """Select families once at maximum depth, preserving row order within each family."""
    grouped = _group(train)
    held = [_group(h) for h in homologs]
    eligible = [k for k, rows in grouped.items() if len(rows) >= cohort and all(k in h for h in held)]
    if cohort != 64:
        eligible.sort(key=lambda k: (-min(len(h[k]) for h in held), -len(grouped[k]), k))
    if len(eligible) < max(m for m, n in cells):
        raise ValueError(f"Only {len(eligible)} eligible clusters at depth {cohort}")
    _disjoint([train, *homologs], folds)
    for m in sorted({m for m, n in cells}):
        labels = eligible[:m]
        for i, (split, h) in enumerate(zip(homologs, held)):
            idx = [j for k in labels for j in h[k]]
            minimum = 3 * m if cohort in (128, 256) and m <= 32 else min(32, max(8, 2 * m))
            if len(idx) < minimum:
                raise ValueError(f"Insufficient homologs for {natural_name(m, cohort)} split {i}")
            _write_subset(out / f"holdout_H_{natural_name(m, cohort)}_set{i}.npz", split, idx)
        for count, n in cells:
            if count == m:
                idx = [j for k in labels for j in grouped[k][:n]]
                _write_subset(out / f"train_{natural_name(m, n)}.npz", train, idx)


def stage_natural(root, config):
    cells = grid_cells(config["natural"])
    out = root / GRID / "natural"
    folds = _disjoint(load_archive(root / config["holdout_F"].format(split=i)) for i in range(3))
    for train_path, pattern, cohorts in (
        ("demand_scaling/inter_cluster_n64/train_M16.npz", "reserved_M16_set{}.npz", (64,)),
        (
            "cpreq_invariance/natural_uniform/train_uniform_D56p0M.npz",
            "holdout_H_uniform_set{}.npz",
            (128, 256),
        ),
        ("supply_demand_alignment/train_m64_16m.npz", "holdout_H_set{}.npz", (512,)),
    ):
        train = load_archive(root / train_path)
        homologs = [load_archive(root / Path(train_path).parent / pattern.format(i)) for i in range(3)]
        for cohort in cohorts:
            selected = [(m, n) for (m, n), c in cells.items() if c == cohort and (c != 64 or m < 16)]
            stage_cohort(out, train, homologs, folds, cohort, selected)


def _fresh(solver, ids, used, seed):
    """Redraw only collisions, retaining their requested family and position."""
    rows = np.empty((len(ids), 256), dtype=np.uint8)
    pending = np.arange(len(ids))
    for attempt in range(32):
        if not len(pending):
            return rows
        draws = solver.sample_equilibrium_sequences(ids[pending], seed=seed + attempt, batch_size=512)
        rejected = []
        for i, seq in zip(pending, draws):
            key = seq.tobytes()
            if key in used:
                rejected.append(i)
            else:
                rows[i] = seq
                used.add(key)
        pending = np.asarray(rejected, dtype=int)
    raise RuntimeError("Failed to obtain disjoint equilibrium sequences")


def stage_synthetic(root, ham, cells, device, *, overwrite=False):
    """Share equilibrium draws between diagnostic and full grids, including on restart."""
    out = root / GRID / SYNTHETIC_SOURCE / alpha_tag(ham.config.motif_sharing_alpha)
    paths = {(m, n): out / f"train_M{m}_n{n}.npz" for m, n in cells}
    holds = {(key, i): out / f"holdout_{key}_set{i}.npz" for key in ("H", "F") for i in range(3)}
    solver = ExactBlockTreeSolver(ham, device=device)
    used = set()
    seen = len(ham.motif_table_ids)
    h_ids = np.repeat(np.arange(seen), np.where(np.arange(seen) < 256, 4, 1))
    folds = np.array_split(np.arange(seen, len(ham.site_fields)), 3)

    def publish(path, seqs, ids):
        if not overwrite and _sealed(path):
            if not valid_receipt(path):
                raise ValueError(f"Invalid checksum for {path.name}")
            with np.load(path) as data:
                names = data["cluster_names"][data["cluster_ids"]]
                if (data.get("master_seed") != ham.config.master_seed
                        or not np.array_equal(data["tokens_flat"], seqs.reshape(-1))
                        or not np.array_equal(names, ids.astype(str))):
                    raise ValueError(f"Inconsistent domain archive {path.name}")
        else:
            _write_archive(path, seqs.reshape(-1), np.full(len(ids), 256, dtype=np.int32), ids,
                           overwrite=overwrite, master_seed=ham.config.master_seed)

    for i, families in enumerate(folds):
        f_ids = np.repeat(families, 4)
        for tier, ids in (("H", h_ids), ("F", f_ids)):
            seed = 1000 * (i + 1) + (100 if tier == "F" else 0)
            publish(holds[tier, i], _fresh(solver, ids, used, seed), ids)

    # Check the deterministic holdouts before trusting a completed grid.
    # A different seed or sampler must never silently reuse older draws.
    def current(path):
        if not valid_receipt(path):
            return False
        with np.load(path) as archive:
            return archive.get("master_seed") == ham.config.master_seed

    if not overwrite and all(current(path) for path in paths.values()):
        return
    # Each depth band uses a separate stream. Extending breadth preserves
    # its prefix, and the diagnostic need only draw its first 256 families.
    bands = []
    for start in range(0, max(n for _, n in cells), 128):
        m = max(count for count, n in cells if n > start)
        ids = np.repeat(np.arange(m), 128)
        bands.append(_fresh(solver, ids, used, 10000 + 100 * start).reshape(m, 128, 256))
        for count, n in cells:
            if start < n <= start + 128:
                rows = np.concatenate([band[:count] for band in bands], axis=1)
                publish(paths[count, n], rows[:, :n], np.repeat(np.arange(count), n))


def build_truth(ham, cells, device):
    grid = compute_synthetic_true_demand(
        ham, m_grid=sorted({m for m, _ in cells}), n_grid=sorted({n for _, n in cells}), device=device
    )
    records = []
    for m, n in cells:
        point = grid["grid"][f"M{m}"][f"n{n}"]
        records.append(dict(
            alpha=grid["alpha"], source=SYNTHETIC_SOURCE,
            delta_h_reuse_star=H_0 - point["L_H_mlm15_star"],
            **point, **grid["domain_identification"][f"M{m}"],
        ))
    return records


def stage_domains(config, root, part, device, *, overwrite=False):
    cells = grid_cells(config["synthetic"])
    seen = max(m for m, n in cells)
    selected = defaultdict(list)
    if part != "truth":
        scope = "synthetic_diag" if part == "synthetic_diag" else "synthetic"
        for cell in study_cells(config, scope):
            selected[cell["alpha"]].append((cell["M"], cell["n"]))
    records = []
    for alpha in config["alphas"]:
        cfg = HamiltonianConfig.coherent_domains(alpha, master_seed=config["synthetic"]["master_seed"])
        ham = build_synthetic_hamiltonian(cfg, n_families=seen + 3 * 128, n_seen_families=seen, device=device)
        if selected[alpha]:
            stage_synthetic(root, ham, selected[alpha], device, overwrite=overwrite)
        records.extend(build_truth(ham, cells, device))
        del ham
    return dict(
        status="complete", master_seed=config["synthetic"]["master_seed"],
        demand_model="discrete_information_interpolation", missing_cells=[], cells=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--controls", type=Path, default=CONTROLS)
    parser.add_argument("--part", choices=("all", "natural", "synthetic", "synthetic_diag", "truth"), default="all")
    parser.add_argument("--overwrite-synthetic", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.data_root or Path(config["data_root"])
    if args.part in ("all", "natural"):
        stage_natural(root, config)
    if args.part == "natural":
        return
    truth = stage_domains(config, root, args.part, args.device, overwrite=args.overwrite_synthetic)
    write_json_with_sha256(root / GRID / SYNTHETIC_SOURCE / TRUTH_NAME, truth)
    write_json_with_sha256(args.controls / TRUTH_NAME, truth)


if __name__ == "__main__":
    main()
