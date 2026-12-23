"""Stage nested structural singleton datasets and the paired de novo F panel."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
from itertools import chain
import math
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.audit_denovo_zero_homology import query_db_structures
from scripts.capacity_scaling.stage_mmseqs_natural_benchmark import DECODE, fasta, identifier, records, run
from src.infosd.capacity_scaling.data import STRUCT_3DI_PAD_ID, VOCAB_SIZE
from src.infosd.capacity_scaling.staging import (
    SEQUENCE_EVALUE_THRESHOLD, linked_archive, publish_path, seal, staging_lock, strict_sequence_hit, write_npz,
)
from src.infosd.capacity_scaling.denovo_showdown import (
    build_denovo_f_folds, build_structural_components, load_denovo_domains, select_structural_f_and_t,
)
from src.infosd.capacity_scaling.study import (
    INDEX, DENOVO_SHOWDOWN_CONFIG, UNSTAGEABLE, cell_directory, load_config, study_cells,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import sha256_file, write_json_with_sha256
from src.infosd.panmodal_arena.megacorpus import write_ncaco_pdb_for_foldseek


def structured_pool(db):
    """Keep only aligned, complete rows and fingerprint the actual search inputs."""
    digest = hashlib.sha256()
    lengths = {}
    rows = db.execute("""
        SELECT id, tokens, ca, z FROM pool
        WHERE length(tokens) > 0 AND length(ca) = 6 * length(tokens) AND length(z) = length(tokens)
        ORDER BY id
    """)
    for i, tokens, ca, z in rows:
        if max(z) >= STRUCT_3DI_PAD_ID or max(tokens) >= VOCAB_SIZE:
            continue
        if not np.isfinite(np.frombuffer(ca, np.float16)).all():
            continue
        lengths[i] = len(tokens)
        digest.update(f"{i}:{len(tokens)}:".encode())
        digest.update(tokens)
        digest.update(ca)
        digest.update(z)
    if not lengths:
        raise ValueError("No complete structured proteins in the natural pool")
    return lengths, digest.hexdigest()


def cluster_edges(path, ids):
    # An unstructured representative can still link two structured members.
    first = {}
    with path.open() as stream:
        for line in stream:
            rep, member = map(identifier, line.split())
            if member in ids:
                anchor = rep if rep in ids else first.setdefault(rep, member)
                if anchor != member:
                    yield anchor, member


def read_edges(path, query, target, *, structural, same_panel, evalue_threshold=SEQUENCE_EVALUE_THRESHOLD):
    sources, targets = set(query), set(target)
    with path.open() as stream:
        for line in stream:
            q, t, *values = line.split()
            q, t = identifier(q), identifier(t)
            if q not in sources or t not in targets:
                raise ValueError(f"Invalid search result in {path.name}")
            if same_panel and q == t:
                continue
            scores = list(map(float, values))
            if len(scores) != 3 or not all(map(math.isfinite, scores)) or scores[-1] < 0:
                raise ValueError(f"Invalid search result in {path.name}")
            if structural:
                qt, tt, _ = scores
                if not all(-0.05 <= v <= 1.05 for v in (qt, tt)):
                    raise ValueError(f"Invalid Foldseek TM score in {path.name}")
                hit = min(1.0, max(0.0, qt, tt)) >= 0.5
            else:
                identity, length, evalue = scores
                if not 0 <= identity <= 100 or length <= 0:
                    raise ValueError(f"Invalid MMseqs alignment in {path.name}")
                # Require statistical significance alongside strict_sequence_hit so exhaustive -e searches
                # never turn 12-aa E=45 noise fragments into false homology edges.
                hit = evalue <= evalue_threshold and strict_sequence_hit(
                    identity, evalue, evalue_threshold=evalue_threshold
                )
            if hit:
                yield q, t


class Search:
    """Only the sealed hit tables survive the scratch workspace."""

    def __init__(self, config, db, designs, coordinates, scratch):
        self.config = config
        self.db = db
        self.designs = designs
        self.coordinates = coordinates
        self.scratch = scratch
        self.work = Path(config["data_root"]) / "work"

    def _fasta(self, path, ids, denovo):
        if not denovo:
            return fasta(self.db, path, ids)
        with path.open("w") as stream:
            for i in ids:
                stream.write(f">s{i}\n{self.designs[i]}\n")
        return path

    def _pdb_rows(self, ids, denovo):
        if denovo:
            for i in ids:
                yield i, self.designs[i], self.coordinates[i]
        else:
            for i, (tokens, ca) in zip(ids, records(self.db, ids, "tokens,ca"), strict=True):
                yield i, tokens.translate(DECODE).decode("ascii"), np.frombuffer(ca, np.float16).reshape(-1, 3)

    def _foldseek_db(self, path, ids, denovo):
        pdbs = path.with_suffix(".pdbs")
        for pos, (i, sequence, coords) in enumerate(self._pdb_rows(ids, denovo)):
            pdb = pdbs / f"batch_{pos // 4096}" / f"s{i}.pdb"
            indices = write_ncaco_pdb_for_foldseek(pdb, sequence, coords, min_residues=4)
            if len(indices) != len(sequence):
                raise ValueError(f"Incomplete Foldseek input for sequence {i}")
        run(self.config, "foldseek", "createdb", pdbs, path)
        with Path(f"{path}.index").open() as index:
            if sum(1 for _ in index) != len(ids):
                raise ValueError("Foldseek omitted or duplicated input structures")
        return path

    def edges(self, name, query, target=None, *, structural=False, denovo=False, verify=False, evalue_scale=1.0):
        same = target is None
        query = sorted(query)
        target = query if same else sorted(target)
        if not query or not target:
            return
        tool = "foldseek" if structural else "mmseqs"
        limit = len(target) if verify else 1000
        exhaustive = ("--exhaustive-search", 1) if verify else ()
        evalue_threshold = SEQUENCE_EVALUE_THRESHOLD * max(1.0, float(evalue_scale))
        if structural:
            # Use full TM-align on compact self-panel audits and 3Di+AA at pool scale.
            # Any pair with max(qtm, ttm) >= 0.50 has both average TM >= 0.25 and alignment TM >= 0.50.
            alignment_type = 1 if (verify and same) else 2
            tm_threshold = 0.0 if (verify and same) else 0.20
            options = ("--alignment-type", alignment_type, "--tmscore-threshold", tm_threshold, "-a", "-e", 10, *exhaustive)
            fields = "query,target,qtmscore,ttmscore,evalue"
            convert_options = ("--exact-tmscore", 1) if (verify and alignment_type == 2) else ()
        else:
            if verify and not same:
                # An E-value in the smallest training prefix can shrink by this factor.
                evalue_threshold *= max(1.0, len(target) / min(self.config["widths"]))
            if verify:
                exhaustive += ("--exhaustive-search-filter", 0)
            cutoff = evalue_threshold
            options = ("-s", 7.5, "-e", cutoff, "--alignment-mode", 3, *exhaustive)
            fields = "query,target,pident,alnlen,evalue"
            convert_options = ()
        # Changing a representative changes the entire search, including
        # negative results that cannot be checked by inspecting TSV hit IDs.
        signature = hashlib.sha256(np.asarray(query, dtype="<i8").tobytes())
        signature.update(f":{len(query)}:{same}:{denovo}:{options}:{convert_options}:{limit}:{fields}:".encode())
        if not same:
            signature.update(np.asarray(target, dtype="<i8").tobytes())
        path = self.work / signature.hexdigest() / f"{name}_{tool}.tsv"
        if not valid_receipt(path):
            with TemporaryDirectory(dir=self.scratch) as folder, publish_path(path) as partial:
                tmp = Path(folder)
                if structural:
                    source = self._foldseek_db(tmp / "query", query, denovo)
                    reference = source if same else self._foldseek_db(tmp / "target", target, False)
                    run(self.config, tool, "search", source, reference, tmp / "align", tmp / "scratch",
                        *options, "--max-seqs", limit)
                    run(self.config, tool, "convertalis", source, reference, tmp / "align", partial,
                        *convert_options, "--format-output", fields)
                else:
                    source = self._fasta(tmp / "query.fa", query, denovo)
                    reference = source if same else self._fasta(tmp / "target.fa", target, False)
                    run(self.config, tool, "easy-search", source, reference, partial, tmp / "scratch",
                        *options, "--max-seqs", limit, "--format-output", fields)
            seal(path)
        yield from read_edges(path, query, target, structural=structural, same_panel=same,
                              evalue_threshold=evalue_threshold)


def design_coordinates(prefix, designs):
    if not prefix.is_file():
        return {}
    ids = {seq: i for i, seq in designs.items()}
    return {ids[seq]: coords for seq, coords, _ in query_db_structures(prefix, ids) if coords is not None}


def verified_train(search, folds, train, designs):
    """Screen the full representative pool before any seed-specific prefix is taken."""
    held_out = [int(i) for fold in folds for i in fold]
    for structural in (False, True):
        pairs = search.edges("holdout_self", held_out, structural=structural, verify=True)
        if any(pairs):
            raise ValueError("Residual homology between F_struct representatives")
    clean = [int(i) for i in train]
    total_purged = 0
    total_design_hits = 0
    for round_idx in range(5):
        tag = "holdout_train" if round_idx == 0 else "holdout_clean"
        dtag = "denovo_train" if round_idx == 0 else "denovo_clean"
        purged = set()
        for structural in (False, True):
            hits = search.edges(tag, held_out, clean, structural=structural, verify=True)
            purged.update(t for _, t in hits)
        design_hits = {t for _, t in search.edges(dtag, designs, clean, denovo=True, verify=True)}
        purged.update(design_hits)
        total_purged += len(purged)
        total_design_hits += len(design_hits)
        if not purged:
            return clean, total_purged, total_design_hits
        # Each T entry is the sole representative of its component. Removing it
        # excludes that entire component from every width and every training seed.
        clean = [i for i in clean if i not in purged]
        if not clean:
            return clean, total_purged, total_design_hits
    raise ValueError("Residual homology to T_struct after component removal")


def save_archive(path, **fields):
    write_npz(path, **fields)
    seal(path)


def structural_archive(path, db, ids, components):
    tokens, states = zip(*records(db, ids, "tokens,z"), strict=True)
    lengths = np.fromiter(map(len, tokens), dtype=np.int32)
    labels = np.array([components[i] for i in ids])
    save_archive(path, tokens_flat=np.frombuffer(b"".join(tokens), np.uint8), lengths=lengths,
                 offsets=np.r_[0, lengths.cumsum(dtype=np.int64)], cluster_ids=labels, seq_ids=np.asarray(ids),
                 component_ids=labels, struct_3di_flat=np.frombuffer(b"".join(states), np.uint8))
    return int(lengths.sum())


def stage(config, *, scratch=None, threads=16):
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    config["threads"] = threads
    root, source = Path(config["data_root"]), Path(config["source_root"])
    clusters = source / "03_cluster30.tsv"
    designs = load_denovo_domains(config["megascale_path"])
    coordinates = design_coordinates(Path(config["foldseek_shield"]), designs)
    uri = (source / "01_ingest.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        lengths, digest = structured_pool(db)
        fingerprint = dict(config, structured_sha256=digest, cluster_sha256=sha256_file(clusters),
                           megascale_sha256=sha256_file(config["megascale_path"]),
                           design_ca_sha256={str(i): hashlib.sha256(coords.tobytes()).hexdigest()
                                             for i, coords in coordinates.items()})
        with staging_lock(root, fingerprint):
            search = Search(config, db, designs, coordinates, scratch)
            base_seq = list(chain(cluster_edges(clusters, lengths), search.edges("pool", lengths)))
            base_struct = list(search.edges("pool", lengths, structural=True))
            components, diagnostics = build_structural_components(lengths, base_seq, base_struct)
            # Oversample F candidates once, screen them exhaustively, merge any discovered pairs,
            # and pick 3 * fold_size strictly pairwise-isolated representatives in one pass.
            fold_size = config["fold_size"]
            required_f = 3 * fold_size
            rng = np.random.default_rng([config["seed"], 79])
            pool_ids = list(lengths)
            rng.shuffle(pool_ids)
            pool_reps = {}
            for node in pool_ids:
                pool_reps.setdefault(components[node], node)
            if len(pool_reps) <= required_f:
                raise ValueError("Insufficient disjoint structural components for three folds and training")
            ordered_reps = sorted(pool_reps.values(), key=lengths.__getitem__)
            cand_count = min(len(ordered_reps) - 1, max(required_f, int(round(3.5 * required_f))))
            cand_idx = ((np.arange(cand_count) + 0.5) * len(ordered_reps) / cand_count).astype(int)
            candidates = [ordered_reps[i] for i in cand_idx]
            cand_scale = max(1.0, len(candidates) / required_f)
            seq_self = list(search.edges("holdout_self", candidates, structural=False, verify=True,
                                         evalue_scale=cand_scale))
            struct_self = list(search.edges("holdout_self", candidates, structural=True, verify=True))
            if seq_self or struct_self:
                components, diagnostics = build_structural_components(
                    lengths, chain(base_seq, seq_self), chain(base_struct, struct_self),
                )
            for _ in range(5):
                try:
                    folds, train, _, _ = select_structural_f_and_t(
                        lengths, lengths, components, fold_size=fold_size, seed=config["seed"],
                        candidate_ids=candidates,
                    )
                except ValueError as exc:
                    if seq_self or struct_self:
                        raise ValueError("Residual homology between F_struct representatives") from exc
                    raise
                held_out = [int(i) for fold in folds for i in fold]
                extra_seq = list(search.edges("holdout_self", held_out, structural=False, verify=True))
                extra_struct = list(search.edges("holdout_self", held_out, structural=True, verify=True))
                if not extra_seq and not extra_struct:
                    break
                seq_self.extend(extra_seq)
                struct_self.extend(extra_struct)
                components, diagnostics = build_structural_components(
                    lengths, chain(base_seq, seq_self), chain(base_struct, struct_self),
                )
            else:
                raise ValueError("Residual homology between F_struct representatives")
            train, purged, design_hits = verified_train(search, folds, train, designs)
            diagnostics.update(M_struct_avail=len(train), n_purged=purged, F_struct_cross_fold_hits=0,
                               F_struct_train_hits=0, F_denovo_train_hits=0)
            denovo, metadata = build_denovo_f_folds(
                config["megascale_path"], seed=config["seed"], n_with_structures=len(coordinates),
                seq_edges=search.edges("denovo", designs, denovo=True, verify=True),
                struct_edges=search.edges("denovo", coordinates, denovo=True, structural=True, verify=True),
            )
            min_denovo = config.get("min_denovo_fold_sequences", 4)
            if min(metadata["fold_sizes"]) < min_denovo:
                raise ValueError(f"F_denovo needs at least {min_denovo} designs per fold "
                                 "after component isolation")
            metadata.update(tracks=["F_denovo"], n_purged_train_components=design_hits, train_sequence_hits=0)
            for i, fields in enumerate(denovo):
                save_archive(root / "F_denovo" / f"holdout_F_denovo_set{i}.npz", **fields)
            write_json_with_sha256(root / "F_denovo" / "splits.json", metadata)
            shared = root / "F_struct"
            for i, ids in enumerate(folds):
                structural_archive(shared / f"holdout_F_set{i}.npz", db, ids, components)
            inventory = {UNSTAGEABLE: {}, "M_struct_avail": len(train), "largest_staged_width": None}
            cells = []
            for cell in study_cells(config):
                if cell["M"] > len(train):
                    inventory[UNSTAGEABLE][cell["name"]] = dict(available_components=len(train), required=cell["M"])
                else:
                    cells.append(cell)
            inventory["largest_staged_width"] = max((cell["M"] for cell in cells), default=None)
            for seed in config["seed_indices"]:
                ordered = np.random.default_rng([config["seed"], seed]).permutation(train)
                for cell in cells:
                    folder = root / cell_directory(cell["name"], seed)
                    d = structural_archive(folder / "train.npz", db, ordered[:cell["M"]], components)
                    for i in range(3):
                        name = f"holdout_F_set{i}.npz"
                        linked_archive(shared / name, folder / name)
                    inventory.setdefault(cell["name"], {})[str(seed)] = d
            write_json_with_sha256(root / "structural_components_diagnostics.json", diagnostics)
            write_json_with_sha256(root / INDEX, inventory)
            return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DENOVO_SHOWDOWN_CONFIG)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp"))
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    stage(load_config(args.study), scratch=args.scratch, threads=args.threads)


if __name__ == "__main__":
    main()
