"""Fit train-only protein priors and stage paired real and shuffled 3Di singleton splits."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.stage_mmseqs_natural_benchmark import records
from src.infosd.capacity_scaling.data import STRUCT_3DI_PAD_ID, load_dataset_bundle
from src.infosd.capacity_scaling.explicit_priors import (
    evaluate_frozen_base_prior,
    fit_local_biophysics_prior,
    fit_unigram_prior,
    save_frozen_base_prior,
)
from src.infosd.capacity_scaling.staging import seal, staging_lock, write_npz
from src.infosd.capacity_scaling.study import (
    EXPLICIT_PRIORS_CONFIG,
    INDEX,
    MMSEQS_CONFIG,
    cell_directory,
    extra_f_paths,
    fold_paths,
    load_config,
    staged_cells,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import write_json_with_sha256


def _sealed_digest(path):
    if not valid_receipt(path):
        raise ValueError(f"Missing or invalid sealed archive at {path}")
    return Path(f"{path}.sha256").read_text().split()[0]


def _bundle(folder, folds, size):
    bundle = load_dataset_bundle(
        folder / "train.npz", holdout_F_paths=folds, selection_tier="F", require_disjoint_F_clusters=True,
        min_holdout_sequences=size, max_eval_seqs_per_fold=size,
    )
    if not np.all(bundle.cluster_counts == 1):
        raise ValueError("Expected singleton training clusters")
    return bundle


def _fit_priors(config, source, root, i, inventory):
    name = f"mmseqs_natural_M{config['source_M']}_n1"
    folder = source / cell_directory(name, i)
    train = folder / "train.npz"
    extras = extra_f_paths({"data_root": source}, {"name": name}, i)
    folds = extras.get("F_pairwise_isolated")
    if not folds:
        raise ValueError("Missing complete F_pairwise_isolated panel")
    hashes = [_sealed_digest(path) for path in (train, *folds)]
    for path in folds:
        with np.load(path, allow_pickle=False) as data:
            for key in ("seq_ids", "component_ids"):
                if key not in data or data[key].shape != (config["fold_size"],):
                    raise ValueError(f"Expected complete {key} in F_pairwise_isolated")
    bundle = _bundle(folder, folds, config["fold_size"])
    if bundle.train.n_sequences != config["source_M"]:
        raise ValueError("Incorrect singleton source width")
    for arm, spec in config["arms"].items():
        if "base_prior" not in spec:
            continue
        if spec["dataset_source"] != name:
            raise ValueError("All frozen priors must use the same natural singleton source")
        kind = spec["base_prior"]
        if kind == "unigram":
            prior = fit_unigram_prior(bundle.train)
        elif kind in ("local_biophysics", "local_biophysics_shuffled"):
            prior = fit_local_biophysics_prior(
                bundle.train, shuffle_context=kind == "local_biophysics_shuffled", seed=config["seed"] + i
            )
        else:
            raise ValueError(f"Unknown base prior {kind}")
        losses = [evaluate_frozen_base_prior(prior, split) for split in bundle.holdout_F]
        path = root / f"seed_{i}" / f"{kind}.npz"
        digest = save_frozen_base_prior(path, prior)
        artifact = dict(prior.meta, path=str(path), sha256=digest, train_path=str(train),
                        holdout_F_paths=folds, source_sha256=hashes, L_F=float(np.mean(losses)), L_F_folds=losses)
        inventory.setdefault("prior_artifacts", {}).setdefault(arm, {})[str(i)] = artifact
        inventory.setdefault(arm, {})[str(i)] = bundle.train.total_tokens
    return bundle.holdout_F


def _structured_pool(db, source):
    with np.load(source / "partition.npz", allow_pickle=False) as partition:
        train, labels = partition["train"], partition["labels"]
    valid = np.zeros(len(labels), dtype=bool)
    for row, states in db.execute("SELECT id,z FROM pool WHERE z IS NOT NULL AND length(z) = length(tokens)"):
        valid[row] = bool(states) and max(states) < STRUCT_3DI_PAD_ID
    eligible = train[valid[train]]
    if not len(eligible) or np.any(labels[eligible] <= 0):
        raise ValueError("Expected structured proteins with 30% cluster assignments")
    return eligible, labels, valid


def _structured_archives(config, db, pool, folds, root, i, inventory):
    eligible, labels, valid = pool
    fold_ids = [split.seq_ids.astype(np.int64) for split in folds]
    ids = np.concatenate(fold_ids)
    if np.any(ids < 0) or np.any(ids >= len(valid)) or not valid[ids].all():
        raise ValueError("Every isolated F sequence requires complete, valid 3Di")
    if np.any(labels[ids] <= 0) or not np.array_equal(
        labels[ids].astype(str), np.concatenate([split.cluster_ids for split in folds])
    ):
        raise ValueError("Isolated F clusters disagree with the partition")
    # MMseqs component IDs are the smallest pool row IDs in each screened component.
    components = np.concatenate([split.component_ids for split in folds]).astype(np.int64)
    if len(np.unique(components)) != len(ids) or np.isin(eligible, components).any():
        raise ValueError("Isolated F component overlap")
    if len(np.unique(labels[ids])) != len(ids) or np.isin(labels[eligible], labels[ids]).any():
        raise ValueError("Isolated F cluster overlap")
    rng = np.random.default_rng([config["seed"], i])
    order = rng.permutation(eligible)
    train = np.sort(order[np.unique(labels[order], return_index=True)[1]])
    paired = root / cell_directory("structured_singleton", i)
    shuffled = root / cell_directory("structured_singleton_shuffled_3di", i)
    for j, ids in enumerate([train, *fold_ids]):
        filename = "train.npz" if not j else f"holdout_F_set{j - 1}.npz"
        tokens, states = zip(*records(db, ids, "tokens,z"), strict=True)
        lengths = np.fromiter(map(len, tokens), dtype=np.int32)
        offsets = np.r_[0, lengths.cumsum(dtype=np.int64)]
        fields = dict(tokens_flat=np.frombuffer(b"".join(tokens), np.uint8), lengths=lengths,
                      offsets=offsets, cluster_ids=labels[ids], seq_ids=ids)
        if j:
            split = folds[j - 1]
            if not (np.array_equal(lengths, split.lengths.numpy())
                    and np.array_equal(fields["tokens_flat"], split.tokens_flat.numpy())):
                raise ValueError("Isolated F sequences disagree with the ingest database")
            fields["component_ids"] = split.component_ids
        channel = np.frombuffer(b"".join(states), np.uint8).copy()
        for directory in (paired, shuffled):
            if directory == shuffled:
                for start, end in zip(offsets[:-1], offsets[1:], strict=True):
                    rng.shuffle(channel[start:end])
            path = directory / filename
            write_npz(path, **fields, struct_3di_flat=channel)
            seal(path)
    # Only the aligned split needs the full disjointness audit. Its twin differs solely in 3Di order.
    bundle = _bundle(paired, fold_paths(paired, "F"), config["fold_size"])
    inventory.setdefault("structured_M", {})[str(i)] = bundle.train.n_sequences
    for name, arm in config["arms"].items():
        if "base_prior" not in arm:
            if arm["dataset_source"] != (shuffled if arm.get("shuffle_3di") else paired).name:
                raise ValueError(f"Incorrect structured source for {name}")
            inventory.setdefault(name, {})[str(i)] = bundle.train.total_tokens


def _published(config, root, i, inventory):
    if str(i) not in inventory.get("structured_M", {}):
        return False
    for arm, spec in config["arms"].items():
        if "base_prior" in spec:
            artifact = inventory["prior_artifacts"][arm][str(i)]
            if _sealed_digest(artifact["path"]) != artifact["sha256"]:
                raise ValueError("Published prior changed")
            paths = [artifact["train_path"], *artifact["holdout_F_paths"]]
            if [_sealed_digest(p) for p in paths] != artifact["source_sha256"]:
                raise ValueError("Natural singleton source changed")
        elif spec["use_input_3di"]:
            folder = root / cell_directory(spec["dataset_source"], i)
            for path in (folder / "train.npz", *fold_paths(folder, "F")):
                _sealed_digest(path)
    return True


def stage(config, protein_root):
    root, source = Path(config["data_root"]), Path(protein_root)
    with staging_lock(root, dict(config, protein_root=str(source), structured_holdout="F_pairwise_isolated")):
        inventory = staged_cells(config)
        pending = [i for i in config["seed_indices"] if not _published(config, root, i, inventory)]
        if pending:
            path = source / "01_ingest.sqlite"
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
                pool = _structured_pool(db, source)
                for i in pending:
                    folds = _fit_priors(config, source, root, i, inventory)
                    _structured_archives(config, db, pool, folds, root, i, inventory)
                    write_json_with_sha256(root / INDEX, inventory)
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", "--config", type=Path, default=EXPLICIT_PRIORS_CONFIG)
    parser.add_argument("--protein-root", "--mmseqs-root", type=Path, default=load_config(MMSEQS_CONFIG)["data_root"])
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    config = load_config(args.study)
    if args.data_root:
        config["data_root"] = str(args.data_root)
    stage(config, args.protein_root)


if __name__ == "__main__":
    main()
