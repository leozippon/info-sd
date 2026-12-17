"""Stage nested P0 protein archives and the compact analytical demand table on shared storage."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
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
    alpha_tag,
    grid_cells,
    load_config,
    natural_name,
)
from src.infosd.capacity_scaling.data import H_0, load_archive
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import sha256_file, write_json_with_sha256
from src.infosd.synthetic_pool.hamiltonian import ExactBlockTreeSolver, SyntheticHamiltonian
from src.infosd.synthetic_pool.true_demand import compute_synthetic_true_demand

SYNTHETIC_SOURCE = "synthetic_pools"


def _sealed(path):
    return path.is_file() and Path(f"{path}.sha256").is_file()


def _write_archive(path, tokens, lengths, names):
    if _sealed(path):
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


def _family_matrix(folder, m, n):
    seqs = np.load(folder / "train_sequences.npy", mmap_mode="r")
    ids = np.load(folder / "train_family_id.npy")
    if (
        seqs.shape != (m * n, 256)
        or seqs.dtype != np.uint8
        or seqs.max() >= 20
        or ids.shape != (m * n,)
        or not np.array_equal(np.bincount(ids), np.full(m, n))
    ):
        raise ValueError(f"Invalid synthetic pool {folder.name}")
    return seqs[np.argsort(ids, kind="stable")].reshape(m, n, 256)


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


def _write_fixed(path, seqs, ids):
    _write_archive(path, seqs.reshape(-1), np.full(len(ids), 256, dtype=np.int32), ids)


def _read_holdouts(folder, m):
    result = {}
    with np.load(folder / "holdouts.npz") as archive:
        for tier, prefix in (("H", "unseen_homolog"), ("F", "unseen_fold")):
            for i in range(3):
                key = f"{prefix}_set{i}"
                seqs = archive[f"{key}_sequences"]
                ids = archive[f"{key}_family_id"].astype(np.int64)
                if (
                    seqs.shape != (len(ids), 256)
                    or seqs.dtype != np.uint8
                    or seqs.max() >= 20
                    or np.any(ids < 0)
                    or np.any((ids < m) != (tier == "H"))
                ):
                    raise ValueError(f"Invalid synthetic split {key}")
                result[tier, i] = seqs, ids
    folds = [set(result["F", i][1]) for i in range(3)]
    if len(set.union(*folds)) != sum(map(len, folds)):
        raise ValueError("Overlapping unseen fold families")
    return result


def _complete_homologs(pair, m, solver, used, seed):
    seqs, ids = pair
    target = np.ones(m, dtype=int)
    target[:256] = 4
    missing = np.repeat(np.arange(m), np.maximum(0, target - np.bincount(ids, minlength=m)))
    extra = _fresh(solver, missing, used, seed)
    return np.concatenate([seqs, extra]), np.concatenate([ids, missing])


def _extend_train(wide, cells, solver, used):
    frozen_depth = wide.shape[1]
    depths = np.full(len(wide), frozen_depth)
    for m, n in cells:
        np.maximum(depths[:m], n, out=depths[:m])
    m_extended = np.count_nonzero(depths > frozen_depth)
    matrix = np.empty((m_extended, depths.max(), wide.shape[2]), dtype=wide.dtype)
    matrix[:, :frozen_depth] = wide[:m_extended]
    start = frozen_depth
    # Each additional depth band serves only the families that reach it.
    for stop in np.unique(depths[depths > frozen_depth]):
        m = np.count_nonzero(depths >= stop)
        ids = np.repeat(np.arange(m), stop - start)
        extra = _fresh(solver, ids, used, 811000 + 100 * start)
        matrix[:m, start:stop] = extra.reshape(m, stop - start, wide.shape[2])
        start = stop
    return matrix


def stage_synthetic(root, alpha, cells, device):
    tag = alpha_tag(alpha)
    out = root / GRID / "synthetic" / tag
    paths = {(m, n): out / f"train_M{m}_n{n}.npz" for m, n in cells}
    holds = {(key, i): out / f"holdout_{key}_set{i}.npz" for key in ("H", "F") for i in range(3)}
    legacy_holds = list(out.glob("holdout_H_deep_set*.npz*"))
    if not legacy_holds and all(_sealed(p) for p in (*paths.values(), *holds.values())):
        return
    wide_dir = root / SYNTHETIC_SOURCE / f"synthetic_gt_{tag}"
    wide = _family_matrix(wide_dir, 4096, 96)
    if any(not (1 <= m <= len(wide) and n >= 1) for m, n in cells):
        raise ValueError("Synthetic cell outside the wide pool family range or with nonpositive depth")
    wh = _read_holdouts(wide_dir, len(wide))
    used = {s.tobytes() for s in wide.reshape(-1, 256)}
    for (tier, i), (seqs, _) in wh.items():
        for seq in seqs:
            key = seq.tobytes()
            if key in used:
                raise ValueError(f"Exact synthetic sequence overlap in {tier} split {i}")
            used.add(key)
    ham = SyntheticHamiltonian.from_npz(wide_dir / "hamiltonian_params.npz")
    if not np.isclose(ham.config.motif_sharing_alpha, alpha):
        raise ValueError("Unexpected planted alpha")
    solver = ExactBlockTreeSolver(ham, device=device)
    homologs = [_complete_homologs(wh["H", i], len(wide), solver, used, 901000 + 100 * i) for i in range(3)]
    extended = _extend_train(wide, cells, solver, used)
    if legacy_holds:
        # Legacy training used the wide pool only at the frozen depth.
        for receipt in out.glob("train_M*_n*.npz.sha256"):
            if not receipt.name.endswith("_n96.npz.sha256"):
                receipt.unlink()
    # Regenerate sampled archives together so a retry uses one set of draws.
    for path in [holds["H", i] for i in range(3)] + [p for (m, n), p in paths.items() if n > wide.shape[1]]:
        Path(f"{path}.sha256").unlink(missing_ok=True)
    for i, pair in enumerate(homologs):
        _write_fixed(holds["F", i], *wh["F", i])
        _write_fixed(holds["H", i], *pair)
    for (m, n), path in paths.items():
        matrix = wide if n <= wide.shape[1] else extended
        _write_fixed(path, matrix[:m, :n], np.repeat(np.arange(m), n))
    for path in legacy_holds:
        path.unlink(missing_ok=True)


def build_truth(root, config, controls, device):
    """Use root=None for an explicitly incomplete inventory when the pools are offline."""
    path = controls / f"{SYNTHETIC_SOURCE}_ground_truth_summary.json"
    # The archived sidecar retains its original filename after the summary was renamed.
    sidecar = Path(f"{path}.sha256")
    if sidecar.exists() and sidecar.read_text().split()[:1] != [sha256_file(path)]:
        raise ValueError(f"Invalid analytical summary: {path.name}")
    summary = json.loads(path.read_text())["pools"]
    cells = grid_cells(config["synthetic"])
    records, pending = [], []
    for alpha in config["alphas"]:
        tag = alpha_tag(alpha)
        grid = summary.get(tag, {}).get("true_demand", {}).get("grid", {})
        found = {(m, n): grid[f"M{m}"][f"n{n}"] for m, n in cells if f"n{n}" in grid.get(f"M{m}", {})}
        missing = cells.keys() - found.keys()
        if missing and root is None:
            pending.extend(dict(alpha=alpha, M=m, n=n) for m, n in sorted(missing))
        elif missing:
            ham = SyntheticHamiltonian.from_npz(
                root / SYNTHETIC_SOURCE / f"synthetic_gt_{tag}" / "hamiltonian_params.npz"
            )
            grid = compute_synthetic_true_demand(
                ham,
                m_grid=sorted({m for m, n in missing}),
                n_grid=sorted({n for m, n in missing}),
                device=device,
            )["grid"]
            for m, n in missing:
                found[m, n] = grid[f"M{m}"][f"n{n}"]
        for m, n in cells:
            if (m, n) not in found:
                continue
            point = found[m, n]
            keys = (
                "M",
                "n",
                "D_tokens",
                "K_global_true_bits",
                "K_cluster_true_bits",
                "K_reuse_true_bits",
                "eps_res_cutoff",
            )
            if (point["M"], point["n"], point["D_tokens"]) != (m, n, m * n * 256):
                raise ValueError(f"Analytical grid mismatch for {tag}, M={m}, n={n}")
            records.append(
                dict(
                    alpha=alpha,
                    source=SYNTHETIC_SOURCE,
                    delta_h_reuse_star=H_0 - point["L_H_star_exact"],
                    **{k: point[k] for k in keys},
                )
            )
    return dict(status="partial" if pending else "complete", missing_cells=pending, cells=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--controls", type=Path, default=CONTROLS)
    parser.add_argument("--part", choices=("all", "natural", "synthetic", "truth"), default="all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.data_root or Path(config["data_root"])
    if args.part in ("all", "natural"):
        stage_natural(root, config)
    if args.part in ("all", "synthetic"):
        for alpha in config["alphas"]:
            stage_synthetic(root, alpha, grid_cells(config["synthetic"]), args.device)
    if args.part in ("all", "synthetic", "truth"):
        table = root / GRID / "synthetic" / TRUTH_NAME
        truth = json.loads(table.read_text()) if valid_receipt(table) else {}
        expected = {(alpha, m, n) for alpha in config["alphas"] for m, n in grid_cells(config["synthetic"])}
        cached = {
            (row["alpha"], row["M"], row["n"]) for row in truth.get("cells", []) if row["source"] == SYNTHETIC_SOURCE
        }
        if truth.get("status") != "complete" or cached != expected or len(truth["cells"]) != len(expected):
            truth = build_truth(root, config, args.controls, args.device)
            write_json_with_sha256(table, truth)
        write_json_with_sha256(args.controls / TRUTH_NAME, truth)


if __name__ == "__main__":
    main()
