"""Stage singleton rulebooks and recoded proteins from sealed, pairwise isolated F panels."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.cross_domain_k_global import singleton_split, write_singleton_bundle
from src.infosd.capacity_scaling.data import VOCAB_SIZE, load_dataset_bundle
from src.infosd.capacity_scaling.global_calibration import (
    PROTEIN, SYNTHETIC, apply_neighbor_keyed_permutation, recode_protein_training,
)
from src.infosd.capacity_scaling.staging import staging_lock
from src.infosd.capacity_scaling.study import (
    GLOBAL_CALIBRATION_CONFIG, INDEX, cell_directory, load_config, read_sealed_json, select_cells, study_cells,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import write_json_with_sha256
from src.infosd.synthetic_pool import compute_global_rulebook_true_demand, sample_global_rulebook


def _synthetic(cell, seed, size):
    truth = compute_global_rulebook_true_demand(cell["B_bits"], cell["M"])

    def draw(n, panel):
        values = sample_global_rulebook(cell["B_bits"], n, seed=seed, split_index=panel)
        return singleton_split([row.tobytes() for row in values], [f"{panel}_{i}" for i in range(n)], VOCAB_SIZE)

    return draw(cell["M"], 0), [draw(size, i + 1) for i in range(3)], {}, truth


def _protein_source(root, m, i, size):
    folder = root / cell_directory(f"mmseqs_natural_M{m}_n1", i)
    train = folder / "train.npz"

    def paths(key):
        for source in (folder, root / "standalone_F"):
            folds = [source / f"holdout_{key}_set{j}.npz" for j in range(3)]
            if all(valid_receipt(path) for path in folds):
                return folds
        raise ValueError(f"Missing sealed {key} folds")

    if not valid_receipt(train):
        raise ValueError("Missing sealed protein training split")
    primary, matched = paths("F_pairwise_isolated"), paths("F_len_matched")
    digests = [Path(f"{path}.sha256").read_text().split()[0] for path in [train, *primary, *matched]]
    bundle = load_dataset_bundle(
        train, holdout_F_paths=primary, selection_tier="F",
        require_disjoint_F_clusters=True, extra_holdout_F_paths={"F_len_matched": matched},
        min_holdout_sequences=size, max_eval_seqs_per_fold=size,
    )
    if bundle.train.n_sequences != m or not np.all(bundle.cluster_counts == 1):
        raise ValueError("Expected one protein per training cluster")
    # Sequence identifiers seed the private control. Paired views may reuse an ID within a fold.
    seen = set(bundle.train.seq_ids)
    if len(seen) != m:
        raise ValueError("Duplicate training sequence ID")
    for pair in zip(bundle.holdout_F, bundle.extra_holdout_F["F_len_matched"], strict=True):
        ids = set()
        for split in pair:
            if split.component_ids is None or len(set(split.seq_ids)) != size:
                raise ValueError("Expected isolated F components and distinct sequence IDs")
            ids.update(split.seq_ids)
        if ids & seen:
            raise ValueError("Sequence ID overlap across T or F folds")
        seen.update(ids)
    return bundle, digests


def _proteins(cell, seed, source):
    train, truth = recode_protein_training(source.train, cell["G"], seed=seed)

    def recode(folds):
        return [apply_neighbor_keyed_permutation(split, cell["G"], seed=seed) for split in folds]

    return train, recode(source.holdout_F), {k: recode(v) for k, v in source.extra_holdout_F.items()}, truth


def stage(config, protein_root=None, *, domains=None, names=None):
    cells = [c for c in select_cells(study_cells(config), names=names) if not domains or c["domain"] in domains]
    if not cells:
        raise ValueError("No calibration cells selected")
    if any(c["domain"] == PROTEIN for c in cells) and protein_root is None:
        raise ValueError("Protein staging requires --protein-root")
    root = Path(config["data_root"])
    index = root / INDEX
    size = config["fold_size"]
    with staging_lock(root, config):
        inventory = read_sealed_json(index) if index.exists() else {}
        for i in config["seed_indices"]:
            seed, source = config["seed"] + i, None
            for cell in cells:
                name = cell["name"]
                directory = root / cell_directory(name, i)
                if str(i) in inventory.get(name, {}):
                    files = ["train", *(f"holdout_{track}_set{j}" for track in ["F", *cell["extra_holdout_F"]]
                                        for j in range(3))]
                    if not all(valid_receipt(directory / f"{stem}.npz") for stem in files):
                        raise ValueError(f"Missing or invalid published archive for {name}")
                    continue
                if cell["domain"] == SYNTHETIC:
                    train, folds, extra, truth = _synthetic(cell, seed, size)
                else:
                    if source is None:
                        source, digests = _protein_source(Path(protein_root), cell["M"], i, size)
                        if inventory.setdefault("protein_source_sha256", {}).setdefault(str(i), digests) != digests:
                            raise ValueError("Protein source changed between calibration conditions")
                    train, folds, extra, truth = _proteins(cell, seed, source)
                d = write_singleton_bundle(directory, train, folds, extra_holdout_F=extra, **truth)
                inventory.setdefault(name, {})[str(i)] = d
                inventory.setdefault("calibration_truth", {}).setdefault(name, {})[str(i)] = truth
                write_json_with_sha256(index, inventory)
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=GLOBAL_CALIBRATION_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--protein-root", type=Path, help="Staged mmseqs_natural data root")
    parser.add_argument("--domains", nargs="+", choices=(SYNTHETIC, PROTEIN))
    parser.add_argument("--cells", nargs="+")
    args = parser.parse_args()
    config = load_config(args.study)
    if args.data_root:
        config["data_root"] = str(args.data_root)
    stage(config, args.protein_root, domains=args.domains, names=args.cells)


if __name__ == "__main__":
    main()
