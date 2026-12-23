"""Stage a resumable sequence-clustered natural benchmark on shared storage."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
import hashlib
from itertools import chain
import json
import logging
import os
from pathlib import Path
import math
import re
import shutil
import sqlite3
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.staging import (
    cell_ready,
    group_rows,
    linked_archive,
    publish_cell,
    publish_path,
    sampled_grid,
    staging_lock,
    strict_sequence_hit,
    write_archive,
    write_npz,
)
from src.infosd.capacity_scaling.study import (
    BELOW_FLOOR,
    INDEX,
    MAX_SEQUENCE_LENGTH,
    MIN_CALIBRATION_TOKENS,
    MMSEQS_CONFIG,
    SEED_INDICES,
    SINGLETON_CONTROL,
    UNSTAGEABLE,
    WAVES,
    cell_directory,
    load_config,
    seed_token_bound,
    staged_cells,
    study_cells,
)
from src.infosd.core.amino_acids import AA20
from src.infosd.core.io import write_json, write_json_with_sha256
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.panmodal_arena.megacorpus import (
    Struct3DMegacorpusShard,
    extract_uniprot_accession,
    write_ncaco_pdb_for_foldseek,
)

ALPHABET = AA20.encode()
DECODE = bytes.maketrans(bytes(range(20)), ALPHABET)
ENCODE = bytes.maketrans(ALPHABET, bytes(range(20)))
VALID_TOKENS = bytes(range(20))
FORBIDDEN = re.compile(r"OMG:|BFD|BFMD", re.IGNORECASE)
LOG = logging.getLogger(__name__)


def prepare_inputs(config, root, chunk_source, *, proxy=None, curated=True):
    """Copy only the named input objects to the shared volume, or read them in place."""
    cached = root / "inputs"
    env = None if proxy is None else dict(os.environ, HTTP_PROXY=proxy, HTTPS_PROXY=proxy,
                                          http_proxy=proxy, https_proxy=proxy)

    def fetch(location):
        remote = re.match(r"^[^/\\:]+:", location)
        if remote is None:
            if not Path(location).exists():
                raise FileNotFoundError(location)
            return location
        key = hashlib.sha256(location.encode()).hexdigest()[:16]
        name = Path(location[remote.end():]).name
        if not name:
            raise ValueError("Expected an object path on the rclone remote")
        destination = cached / key / name
        if not destination.is_file():
            with publish_path(destination) as partial:
                subprocess.run(["rclone", "copyto", location, str(partial)], check=True, env=env)
        return str(destination)

    inputs = [fetch(str(path)) for path in config["inputs"]]
    layer1 = config.get("layer1")
    forbidden = config.get("forbidden_accs")
    if chunk_source is not None:
        chunk_source = str(chunk_source)
        indices = config.get("uniref90_chunk_indices", range(21, 63))
        if (not indices or any(type(i) is not int or not 21 <= i <= 62 for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("UniRef90 chunk indices must be distinct integers from 21 through 62")
        prefix = chunk_source if chunk_source.endswith(":") else f"{chunk_source.rstrip('/')}/"
        inputs.extend(fetch(prefix + config["uniref90_chunks"].format(chunk=i)) for i in indices)
        if layer1 == "layer1_clean_acc_fam.tsv.gz":
            layer1 = prefix + layer1
        if forbidden == "layer1_forbidden_accs.txt.gz":
            forbidden = prefix + forbidden
    prepared = dict(config, inputs=inputs)
    if curated and layer1:
        prepared["layer1"] = fetch(str(layer1))
    if forbidden and (chunk_source is not None or forbidden != "layer1_forbidden_accs.txt.gz"):
        prepared["forbidden_accs"] = fetch(str(forbidden))
    else:
        prepared.pop("forbidden_accs", None)
    return prepared


@contextmanager
def open_text(path):
    if path.suffix != ".gz":
        with path.open() as stream:
            yield stream
        return
    with subprocess.Popen([shutil.which("pigz") or "gzip", "-dc", "--", str(path)],
                          stdout=subprocess.PIPE, text=True) as decoder:
        try:
            yield decoder.stdout
        except BaseException:
            if decoder.poll() is None:
                decoder.terminate()
            raise
        finally:
            decoder.stdout.close()
        if decoder.wait():
            raise subprocess.CalledProcessError(decoder.returncode, decoder.args)


def fasta_records(path):
    header, parts = None, []
    with open_text(path) as stream:
        for line in stream:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts).encode()
                header, parts = line[1:].strip(), []
            elif header is None:
                raise ValueError(f"Missing FASTA header in {path.name}")
            else:
                parts.append(line.strip())
    if header is not None:
        yield header, "".join(parts).encode()


def as_text(item):
    return item.decode() if isinstance(item, bytes) else str(item)


def archive_rows(path, *, curated):
    with np.load(path, allow_pickle=False) as data:
        ids = data.get("accessions")
        if ids is None:
            ids = data.get("seq_ids")
        if ids is None or ids.dtype.kind not in ("SUiu" if curated else "SU"):
            raise ValueError(f"{path.name} requires accession-bearing sequence IDs")
        cluster_ids = data.get("cluster_ids") if curated and "cluster_names" in data else None
        cluster_names = data["cluster_names"] if cluster_ids is not None else None
        cath_h = data.get("cath_h") if curated else None
        if cluster_ids is not None and (
            cluster_ids.shape != ids.shape or cluster_ids.dtype.kind not in "iu"
            or np.any(cluster_ids < 0) or np.any(cluster_ids >= len(cluster_names))
        ):
            raise ValueError(f"Invalid cluster IDs in {path.name}")
        if cath_h is not None and cath_h.shape != ids.shape:
            raise ValueError(f"Invalid cath_h labels in {path.name}")
        source = as_text(data.get("source_tag", np.array("")).item()).lower()
        if FORBIDDEN.search(source) or "omg" in source:
            return
        structured_source = any(marker in source for marker in ("cath", "afdb", "pdb"))
        if not curated and not (source.startswith("uniref90") or structured_source):
            raise ValueError(f"{path.name} must identify its clean UniRef90 or structural source")
        flat = "tokens_flat" in data
        if flat:
            tokens, offsets = data["tokens_flat"], data["offsets"]
            if len(offsets) == len(ids):
                offsets = np.r_[offsets, len(tokens)]
            if (len(offsets) != len(ids) + 1 or offsets[0] != 0 or offsets[-1] != len(tokens)
                    or np.any(np.diff(offsets) <= 0)):
                raise ValueError(f"Invalid offsets in {path.name}")
        elif "sequences" in data:
            sequences = data["sequences"]
        else:
            rows = data["tokens"]
            lengths = data.get("lengths", np.full(len(rows), rows.shape[1]))
        coords, states = data.get("ca_coords_flat"), data.get("struct_3di_flat")
        if structured_source and not curated and coords is None:
            raise ValueError(f"{path.name} has structural provenance but no coordinates")
        if (coords is None) != (states is None) or (coords is not None and not flat):
            raise ValueError(f"Expected aligned flat CA and 3Di arrays in {path.name}")
        for i, ident in enumerate(ids):
            ident = as_text(ident)
            cluster_name = as_text(cluster_names[cluster_ids[i]]) if cluster_names is not None else ""
            cath_name = as_text(cath_h[i]) if cath_h is not None else ""
            if any(FORBIDDEN.search(value) for value in (ident, cluster_name, cath_name)):
                continue
            family = next((value for value in (cluster_name, cath_name) if value.startswith(("CATH:", "PF:"))), None)
            if ids.dtype.kind in "iu" and family is None:
                continue
            ca = z = None
            if flat:
                a, b = offsets[i:i + 2]
                row = tokens[a:b]
                if coords is not None and np.isfinite(coords[a:b]).any():
                    ca, z = coords[a:b], states[a:b].astype(np.uint8).tobytes()
            elif "sequences" in data:
                row = np.frombuffer(as_text(sequences[i]).encode().translate(ENCODE), np.uint8)
            else:
                row = rows[i, :lengths[i]]
            if np.all((row >= 0) & (row < 20)):
                yield ident, row.astype(np.uint8).tobytes(), ca, z, family


def source_rows(path, *, curated):
    if FORBIDDEN.search(path.name):
        LOG.warning("Skipped 1 forbidden input at %s", path.name)
        return
    if path.is_dir():
        if curated:
            raise ValueError("Curated input requires accessions for the Layer-1 join")
        directories = [p for p in sorted(path.iterdir()) if p.is_dir() and not p.name.startswith(".")]
        skipped = sum(bool(FORBIDDEN.search(p.name)) for p in directories)
        if skipped:
            LOG.warning("Skipped %d forbidden shard directories under %s", skipped, path.name)
        for directory in directories:
            if FORBIDDEN.search(directory.name):
                continue
            shard = Struct3DMegacorpusShard(directory)
            tag = shard.manifest.get("source_tag", "")
            if not tag or FORBIDDEN.search(tag):
                continue
            if not any(source in tag.lower() for source in ("cath", "afdb", "pdb")):
                raise ValueError(f"Unrecognized structural source {tag}")
            for a, b in zip(shard.offsets, shard.offsets[1:]):
                if 50 <= b - a <= MAX_SEQUENCE_LENGTH:
                    ca = shard.coords_ncaco[a:b, 1].copy()
                    ca[shard.coord_mask[a:b] == 0] = np.nan
                    yield None, shard.tokens[a:b].tobytes(), ca, shard.z1_3di[a:b].tobytes(), None
    elif path.suffix == ".npz":
        yield from archive_rows(path, curated=curated)
    else:
        for header, seq in fasta_records(path):
            if header.startswith("UniRef90_") and not FORBIDDEN.search(header):
                yield header, seq.translate(ENCODE), None, None, None


def load_layer1(path, curated):
    families = {}
    with open_text(path) as stream:
        for line in stream:
            acc, family, *_ = line.rstrip("\r\n").split("\t")
            if FORBIDDEN.search(acc):
                continue
            if FORBIDDEN.search(family) or family.startswith("FORBIDDEN"):
                family = None
            elif curated and not family.startswith(("CATH:", "PF:")):
                continue
            else:
                family = sys.intern(family)
            previous = families.setdefault(acc, family)
            if previous != family:
                families[acc] = None
    return families


def pool_rows(inputs, families, *, curated, limit, forbidden_accs=frozenset()):
    seen = {}
    for source in inputs:
        with closing(source_rows(source, curated=curated)) as rows:
            for ident, tokens, ca, z, family in rows:
                if not 50 <= len(tokens) <= MAX_SEQUENCE_LENGTH or tokens.translate(None, VALID_TOKENS):
                    continue
                if ident is not None:
                    if not ident.strip() or FORBIDDEN.search(ident):
                        continue
                    accession = extract_uniprot_accession(ident)
                    if accession in forbidden_accs:
                        continue
                    if curated:
                        family = family or families.get(accession)
                if curated and family is None:
                    continue
                if ca is not None:
                    if ca.shape != (len(tokens), 3) or len(z) != len(tokens) or max(z) > 20:
                        raise ValueError("Misaligned structure")
                    if np.isfinite(ca).all(axis=1).sum() < 20:
                        ca = z = None
                key = hashlib.sha256(tokens).digest()[:16]
                rowid = seen.get(key)
                coords = None if ca is None else ca.astype(np.float16).tobytes()
                if rowid is None:
                    rowid = len(seen) + 1
                    seen[key] = rowid
                    yield (rowid, tokens, coords, z, family), None
                    if rowid == limit:
                        return
                elif coords is not None or family is not None:
                    yield None, (coords, z, family, family, family, rowid)


@contextmanager
def ingest_database(path):
    with publish_path(path) as partial:
        for suffix in ("-wal", "-shm"):
            Path(f"{partial}{suffix}").unlink(missing_ok=True)
        with closing(sqlite3.connect(partial)) as db:
            # Staging owns the unpublished database. Exclusive mode keeps WAL
            # bookkeeping local while the file itself lives on shared storage.
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            yield db
            if db.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise RuntimeError("Could not finalize the staged SQLite database")


def ingest(config, path, *, curated):
    if path.exists():
        return
    inputs = [Path(p) for p in config["inputs"]]
    if not inputs:
        raise ValueError("Provide clean UniRef90 chunks or accession-bearing .npz archives")
    limit = config.get("max_sequences")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("max_sequences must be a positive integer")
    families = load_layer1(Path(config["layer1"]), curated) if curated and config.get("layer1") else {}
    forbidden_accs = set()
    if forbidden := config.get("forbidden_accs"):
        with open_text(Path(forbidden)) as stream:
            forbidden_accs.update(line.strip() for line in stream)
    with ingest_database(path) as db:
        # The row ID is SQLite's native key and is filled in sequential order.
        db.execute("CREATE TABLE pool(id INTEGER PRIMARY KEY, tokens BLOB, ca BLOB, z BLOB, family TEXT)")
        inserts, updates = [], []

        def flush():
            db.executemany("INSERT INTO pool VALUES(?,?,?,?,?)", inserts)
            db.executemany(
                """UPDATE pool SET ca=COALESCE(ca,?), z=COALESCE(z,?), family=CASE
                       WHEN family IS NULL THEN ?
                       WHEN ? IS NULL OR family=? THEN family
                       ELSE '' END WHERE id=?""",
                updates,
            )
            db.commit()
            inserts.clear()
            updates.clear()

        for insert, update in pool_rows(inputs, families, curated=curated, limit=limit, forbidden_accs=forbidden_accs):
            if insert is not None:
                inserts.append(insert)
            else:
                updates.append(update)
            if len(inserts) + len(updates) == 50_000:
                flush()
        flush()
        if curated:
            db.execute("DELETE FROM pool WHERE family IS NULL OR family=''")
            db.commit()
        if db.execute("SELECT 1 FROM pool LIMIT 1").fetchone() is None:
            raise ValueError("No eligible sequences after the clean accession join")


def pool_metadata(db):
    size = db.execute("SELECT max(id) FROM pool").fetchone()[0] + 1
    lengths, structured = np.zeros(size, np.int32), np.zeros(size, bool)
    for i, n, present in db.execute("SELECT id,length(tokens),ca IS NOT NULL FROM pool"):
        lengths[i], structured[i] = n, present
    return lengths, structured


def records(db, ids, fields="tokens"):
    if len(ids) <= 4096:
        for i in ids:
            row = db.execute(f"SELECT {fields} FROM pool WHERE id=?", (int(i),)).fetchone()
            if row is None:
                raise ValueError(f"Missing pool record {i}")
            yield row
        return

    ids = np.asarray(ids, dtype=np.int64)
    ordered = np.all(ids[:-1] < ids[1:])
    first, last = (int(ids[0]), int(ids[-1])) if ordered else (int(ids.min()), int(ids.max()))
    wanted = np.zeros(last - first + 1, dtype=bool)
    wanted[ids - first] = True
    rows = db.execute(f"SELECT id, {fields} FROM pool WHERE id BETWEEN ? AND ? ORDER BY id", (first, last))
    selected = (row for row in rows if wanted[row[0] - first])
    if ordered:
        for i in ids:
            row = next(selected, None)
            if row is None or row[0] != i:
                raise ValueError(f"Missing pool record {i}")
            yield row[1:]
    else:
        by_id = {row[0]: row[1:] for row in selected}
        if len(by_id) != np.count_nonzero(wanted):
            raise ValueError("Missing pool records")
        for i in ids:
            yield by_id[i]


def fasta(db, path, ids):
    with path.open("wb") as stream:
        for i, (seq,) in zip(ids, records(db, ids), strict=True):
            stream.write(b">s%d\n%s\n" % (i, seq.translate(DECODE)))
    return path


def identifier(value):
    return int(value.split("_")[0].removesuffix(".pdb").removeprefix("s"))


def run(config, tool, *args):
    subprocess.run([config[tool], *map(str, args), "--threads", str(config["threads"])], check=True)


def work_area(path):
    """Only a tool's unpublished work is disposable on shared storage."""
    workspace = path.with_name(f".{path.stem}_work")
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    return workspace


def cluster(config, db, path, ids, identity, size):
    if not len(ids):
        raise ValueError(f"No sequences available for clustering at {identity}")
    if not path.exists():
        work = work_area(path)
        method = "easy-linclust" if identity == 0.9 else "easy-cluster"
        options = ("--min-seq-id", identity, "-c", 0.8, "--cov-mode", 0)
        if identity != 0.9:
            sensitivity = config.get("cluster_sensitivity", 5.7) if identity == 0.3 else 5.7
            options += ("-s", sensitivity, "--cluster-mode", 0)
        run(config, "mmseqs", method, fasta(db, work / "pool.fa", ids), work / "groups",
            work / "scratch", *options)
        with publish_path(path) as partial:
            (work / "groups_cluster.tsv").replace(partial)
        shutil.rmtree(work)
    labels = np.zeros(size, np.int64)
    labels[ids] = -1
    with path.open() as stream:
        for line in stream:
            rep, member = map(identifier, line.split())
            if not 0 < member < size or not 0 < rep < size or labels[member] != -1:
                raise ValueError("Invalid or duplicate cluster member")
            labels[member] = rep
    if np.any(labels[ids] <= 0) or not np.array_equal(labels[labels[ids]], labels[ids]):
        raise ValueError("Incomplete clustering")
    return labels


def structures(db, root, ids):
    root.mkdir()
    for i, (seq, ca) in zip(ids, records(db, ids, "tokens,ca"), strict=True):
        coords = np.frombuffer(ca, np.float16).reshape(-1, 3)
        if not write_ncaco_pdb_for_foldseek(root / f"s{i}.pdb", seq.translate(DECODE).decode(), coords):
            raise ValueError("Unusable structural sequence")
    return root


def external_targets(config, work, shield):
    if shield.suffix != ".dmnd" or config["benchmark"] == "cath_pfam_benchmark":
        return shield
    path = work / f"{shield.stem}.fasta"
    if not path.exists():
        with publish_path(path) as partial:
            subprocess.run([config["diamond"], "getseq", "-d", str(shield), "--out", str(partial)], check=True)
    return path


def search(config, db, work, query, target, *, structural=False, strict=False, with_target=False):
    """Yield per-batch results. Every completed external-tool batch survives preemption."""
    external = isinstance(target, Path)
    if external and with_target:
        raise ValueError("Pairwise screening requires internal target IDs")
    if not len(query) or (not external and not len(target)):
        return
    diamond = external and not structural and target.suffix == ".dmnd" and config["benchmark"] == "cath_pfam_benchmark"
    batch_size = 10_000 if structural else 1_000_000
    batch_size = config.get("structure_batch_size" if structural else "sequence_batch_size", batch_size)
    if batch_size < 1:
        raise ValueError("Expected a positive search batch size")
    work.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(query), batch_size):
        path = work / f"batch_{start // batch_size:04d}.tsv"
        part = query[start:start + batch_size]
        if not path.exists():
            sub = work_area(path)
            if structural:
                source = structures(db, sub / "query", part)
                reference = target if external else structures(db, sub / "reference", target)
            else:
                source = fasta(db, sub / "query.fa", part)
                reference = external_targets(config, work, target) if external else fasta(db, sub / "ref.fa", target)
            with publish_path(path) as partial:
                if structural:
                    options = ("--exhaustive-search", 1) if target is query else ()
                    if strict and not external:
                        options += ("--max-seqs", len(target))
                    run(config, "foldseek", "easy-search", source, reference, partial, sub / "scratch",
                        *options, "-e", 10, "--tmscore-threshold", 0.5, "--alignment-type", 1,
                        "--format-output", "query,target,alntmscore,alnlen,evalue")
                elif diamond:
                    run(config, "diamond", "blastp", "--query", source, "--db", reference, "--out", partial,
                        "--very-sensitive", "--evalue", 1e-3, "--max-target-seqs", 1000,
                        "--outfmt", 6, "qseqid", "sseqid", "pident", "length", "evalue")
                else:
                    limit = len(target) if strict and not external else 1000
                    run(config, "mmseqs", "easy-search", source, reference, partial, sub / "scratch",
                        "-s", 7.5, "-e", 1e-3, "--max-seqs", limit, "--alignment-mode", 3,
                        "--format-output", "query,target,pident,alnlen,evalue")
            shutil.rmtree(sub)
        with path.open() as stream:
            for line in stream:
                raw_q, raw_t, value, length, e = line.split()
                q, score, length, e = identifier(raw_q), float(value), int(length), float(e)
                i = part.searchsorted(q)
                if (i == len(part) or part[i] != q or not math.isfinite(score)
                        or not -0.05 <= score <= (1.25 if structural else 100)
                        or length <= 0 or not math.isfinite(e) or e < 0):
                    raise ValueError(f"Invalid search result in {path.name}")
                if not external:
                    t = identifier(raw_t)
                    j = target.searchsorted(t)
                    if j == len(target) or target[j] != t:
                        raise ValueError(f"Unexpected search target in {path.name}")
                score = min(1.0 if structural else 100.0, max(0.0, score))
                yield (q, t, score, e) if with_target else (q, score, e)


def _excluded(score, e, mode):
    if mode == "strict":
        return strict_sequence_hit(score, e)
    return score >= {"structure": 0.5, "homolog": 50}[mode]


def screen(hits, labels=None, *, mode):
    return {
        q if labels is None else int(labels[q])
        for q, score, e in hits
        if _excluded(score, e, mode)
    }


def _connected_components(node_ids, edges):
    """Give every row the smallest pool ID in its sequence and structure component."""
    parent = {int(i): int(i) for i in node_ids}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        x, y = find(a), find(b)
        parent[max(x, y)] = min(x, y)
    return {i: find(i) for i in parent}


def _f_edges(config, db, root, train, candidates, structured):
    for mode in ("strict", "structure"):
        structural = mode == "structure"
        targets = candidates[structured[candidates]] if structural else candidates
        if train is None:
            query = targets
            work = root / f"pairwise_{mode}"
        else:
            query = train[structured[train]] if structural else train
            work = root / f"train_to_f_{mode}"
        hits = search(config, db, work, query, targets, structural=structural, strict=True, with_target=True)
        for q, t, score, e in hits:
            if q != t and _excluded(score, e, mode):
                yield q, t


def _stratified_candidates(ids, labels, structured, fold_size, rng, require_structure):
    groups = dict(group_rows(ids, labels))
    candidates = {}
    for k, members in groups.items():
        annotated = members[structured[members]]
        if len(annotated):
            candidates[k] = rng.choice(annotated)
        elif not require_structure:
            candidates[k] = rng.choice(members)
    if len(candidates) < 3 * fold_size:
        raise ValueError("Insufficient structured parents for all three F folds")
    keys = rng.permutation(list(candidates))
    keys = sorted(keys, key=lambda k: len(groups[k]))
    strata = [list(rng.permutation(part)) for part in np.array_split(keys, 4)]
    # Round-robin over size quantiles, with every test fold represented in each quantile.
    order = []
    limit = min(len(keys), 9 * fold_size)
    while len(order) < limit:
        for stratum in strata:
            if stratum and len(order) < limit:
                order.append(stratum.pop())
    return np.array([candidates[k] for k in order])


def stratified_folds(ids, labels, structured, fold_size, rng, *, require_structure=True, pairwise_edges=None):
    order = _stratified_candidates(ids, labels, structured, fold_size, rng, require_structure)
    edges = () if pairwise_edges is None else pairwise_edges(np.sort(order))
    components = _connected_components(order, edges)
    reps = {}
    for row in order:
        reps.setdefault(components[row], row)
        if len(reps) == 3 * fold_size:
            break
    if len(reps) < 3 * fold_size:
        raise ValueError("Insufficient isolated components for all three F folds")
    folds = np.sort(np.array(list(reps.values())).reshape(3, fold_size))
    reserved = labels[[i for i in order if components[i] in reps]]
    if pairwise_edges is None:
        return folds, reserved
    return folds, reserved, np.array([[components[i] for i in fold] for fold in folds])


def f_screen(config, db, root, ids, labels, structured, *, curated):
    path = root / "04_f_screen.npz"
    if not path.exists():
        rng = np.random.default_rng([config["seed"], 73])
        folds, reserved, components = stratified_folds(
            ids, labels, structured, config["fold_size"], rng, require_structure=not curated,
            pairwise_edges=lambda rows: _f_edges(config, db, root, None, rows, structured),
        )
        train = ids[~np.isin(labels[ids], reserved)]
        fold_ids = np.sort(np.concatenate(folds))
        bad = {int(labels[q]) for q, _ in _f_edges(config, db, root, train, fold_ids, structured)}
        for key, query, mode in (
            ("strict_30", train, "strict"),
            ("foldseek_shield", train[structured[train]], "structure"),
        ):
            if target := config.get(key):
                hits = search(config, db, root / key, query, Path(target), structural=mode == "structure")
                bad |= screen(hits, labels, mode=mode)
        train = train[~np.isin(labels[train], list(bad))]
        write_npz(path, train=train, folds=folds, component_ids=components, reserved=reserved, purged=len(bad))
    with np.load(path) as data:
        # Published legacy partitions bypass this step and can add standalone views.
        if "component_ids" not in data:
            raise ValueError("Legacy F screen cannot seed a new partition. Use a fresh data root.")
        return data["train"], data["folds"]


def split_homologs(train, labels, sub, rng):
    """Reserve three or four representatives and exclude their entire subclusters from T."""
    excluded, held = set(), [[], [], []]
    owners = np.zeros_like(labels)
    owners[sub[train]] = labels[train]
    crossed = set(sub[train][owners[sub[train]] != labels[train]])
    for _, members in group_rows(train, labels):
        parts = [(key, part) for key, part in group_rows(members, sub) if key not in crossed]
        if len(parts) < 4:
            continue
        rng.shuffle(parts)
        # Preserve deep training pools while randomly breaking ties between families of equal size.
        parts.sort(key=lambda pair: len(pair[1]))
        count = 4 if len(parts) > 4 else 3
        for dest, (key, part) in zip(rng.permutation(3).tolist() + [int(rng.integers(3))], parts[:count]):
            excluded.add(key)
            held[dest].append(rng.choice(part))
    keep = train[~np.isin(sub[train], list(excluded))]
    if any(not rows for rows in held):
        raise ValueError("Insufficient distinct 50% subclusters for H")
    return keep, [np.sort(rows) for rows in held]


def curated_labels(db, size):
    names = [name for (name,) in db.execute("SELECT DISTINCT family FROM pool WHERE family IS NOT NULL ORDER BY family")]
    lookup = {name: i + 1 for i, name in enumerate(names)}
    labels = np.zeros(size, np.int64)
    for i, name in db.execute("SELECT id,family FROM pool"):
        labels[i] = lookup[name]
    return labels, np.asarray(["", *names])


def partition(config, db, root, lengths, structured, *, curated):
    ids = np.flatnonzero(lengths)
    size = len(lengths)
    if curated:
        labels, names = curated_labels(db, size)
    else:
        c90 = cluster(config, db, root / "02_cluster90.tsv", ids, 0.9, size)
        # Preserve a structured representative whenever a redundancy group has one.
        preferred = np.zeros_like(c90)
        annotated = ids[structured[ids]]
        np.maximum.at(preferred, c90[annotated], annotated)
        assignments = c90[ids]
        ids = np.unique(np.where(preferred[assignments] > 0, preferred[assignments], assignments))
        labels = cluster(config, db, root / "03_cluster30.tsv", ids, 0.3, size)
        names = None
    train, folds = f_screen(config, db, root, ids, labels, structured, curated=curated)
    sub = cluster(config, db, root / "05_subcluster50.tsv", train, 0.5, size)
    return train, labels, names, folds, sub


def sequence_splits(config, db, root, pool, seed_idx):
    train, labels, _, folds, sub = pool
    output = root / f"seed_{seed_idx}"
    path = output / "homolog_split.npz"
    if not path.exists():
        rng = np.random.default_rng([config["seed"], seed_idx, 31])
        train, held = split_homologs(train, labels, sub, rng)
        h_ids = np.sort(np.concatenate(held))
        bad = screen(search(config, db, output / "homolog_sequence", train, h_ids), mode="homolog")
        if shield := config.get("homolog_50"):
            bad |= screen(search(config, db, output / "homolog_50", train, Path(shield)), mode="homolog")
        train = train[~np.isin(train, list(bad))]
        if not len(train):
            raise ValueError("No training sequences after homolog search")
        write_npz(path, train=train, **{f"H{i}": rows for i, rows in enumerate(held)})
    with np.load(path) as data:
        return data["train"], [data[f"H{i}"] for i in range(3)], folds


def closing_subset(keys, weights, budget):
    """Find an exact subset of clusters or sequences using a bounded residue bitset."""
    reachable = 1
    mask = (1 << (budget + 1)) - 1
    history = []
    for key, weight in zip(keys, weights, strict=True):
        if weight > budget:
            continue
        new = reachable | ((reachable << weight) & mask)
        if new == reachable:
            continue
        history.append((key, weight, reachable))
        reachable = new
        if (reachable >> budget) & 1:
            selected = []
            for key, weight, old in reversed(history):
                if not (old >> budget) & 1:
                    selected.append(key)
                    budget -= weight
            return selected
    raise ValueError("No exact residue total exists in the blind draw tail")


def blind_draws(config, cells, families, lengths, seed_idx, *, skip=()):
    """Keep nested cluster draws independent of sequence sampling and publication order."""
    clusters = [c for c in cells if c.get("mode") != "sequence_random"]
    if any(c["name"] not in skip for c in clusters):
        yield from _cluster_draws(config, clusters, families, lengths, seed_idx, skip=skip)

    sequences = [c for c in cells if c.get("mode") == "sequence_random" and c["name"] not in skip]
    if not sequences:
        return
    order = np.sort(np.concatenate(list(families.values())))
    max_budget = max(c["budget"] for c in sequences)
    if int(lengths[order].sum()) < max_budget:
        raise ValueError(f"Insufficient sequence residues for budget {max_budget}")
    min_len = max(1, int(lengths[order].min()))
    np.random.default_rng([config["seed"], seed_idx, 59]).shuffle(order)
    prefix = order[:max_budget // min_len + 1]
    totals = np.r_[0, lengths[prefix].cumsum(dtype=np.int64)]
    for cell in sequences:
        budget = cell["budget"]
        stop = totals.searchsorted(budget - min(8192, budget), side="right") - 1
        remaining = order[stop:]
        tail = closing_subset(remaining, (int(lengths[i]) for i in remaining), budget - int(totals[stop]))
        yield cell, np.concatenate((order[:stop], tail))


def singleton_draws(config, cells, families, seed_idx, *, skip=(), unstageable_cells=None):
    """Sample one sequence per cluster once, then take exact prefixes even on resume."""
    pending = []
    for cell in cells:
        if cell["name"] in skip:
            continue
        if cell["M"] > len(families):
            if unstageable_cells is None:
                raise ValueError(f"Insufficient training clusters for {cell['name']}")
            unstageable_cells[cell["name"]] = {"available_families": len(families), "required": cell["M"]}
        else:
            pending.append(cell)
    if not pending:
        return
    width = max(c["M"] for c in pending)
    order = np.random.default_rng([config["seed"], seed_idx, 67]).permutation(sorted(families))
    rng = np.random.default_rng([config["seed"], seed_idx, 68])
    ids = np.fromiter((rng.choice(families[k]) for k in order[:width]), dtype=np.int64, count=width)
    for cell in pending:
        yield cell, ids[:cell["M"]]


def _cluster_draws(config, cells, families, lengths, seed_idx, *, skip):
    rng = np.random.default_rng([config["seed"], seed_idx, 53])
    order = rng.permutation(sorted(families)).tolist()
    keys = order.copy()
    weights = {k: int(lengths[rows].sum()) for k, rows in families.items()}
    selected, total = [], 0
    pruning = {}
    draws = []
    for cell in cells:
        if "pruned_from" in cell:
            pruning.setdefault(cell["pruned_from"], []).append(cell)
        else:
            draws.append(cell)
    if pruning.keys() - {c["name"] for c in draws if "cap" not in c}:
        raise ValueError("Pruning requires the uncapped source draw")

    def capped_rows(keys, cap):
        sampler = np.random.default_rng([config["seed"], seed_idx, 53, cap])
        for key in keys:
            members = families[key]
            yield key, sampler.choice(members, cap, replace=False) if len(members) > cap else members

    for cell in sorted(draws, key=lambda c: (bool(c.get("cap")), c["budget"])):
        cap = cell.get("cap")
        rows = families
        if cap:
            rows = dict(capped_rows(order, cap))
            weights = {k: int(lengths[v].sum()) for k, v in rows.items()}
            selected, total = [], 0
            keys = order.copy()
        budget = cell["budget"]
        if total + sum(weights[k] for k in keys) < budget:
            raise ValueError(f"Insufficient whole-cluster residues for {cell['name']}")
        remaining = []
        for key in keys:
            if total + weights[key] <= budget - min(32_768, budget):
                selected.append(key)
                total += weights[key]
            else:
                remaining.append(key)
        tail = closing_subset(remaining, [weights[k] for k in remaining], budget - total)
        selected.extend(tail)
        used = set(tail)
        keys = [k for k in remaining if k not in used]
        total = budget
        if cell["name"] not in skip:
            yield cell, np.concatenate([rows[k] for k in selected])
        # Prune before extending the nested draw, even if its parent was already published.
        for control in pruning.get(cell["name"], []):
            if control["name"] not in skip:
                yield control, np.concatenate([v for _, v in capped_rows(selected, control["prune_cap"])])


def archive(path, db, ids, labels, lengths, names=None, *, component_ids=None):
    if valid_receipt(path):
        return
    tokens = np.frombuffer(b"".join(row[0] for row in records(db, ids)), np.uint8)
    cluster = labels[ids] if names is None else names[labels[ids]]
    extra = {} if component_ids is None else dict(component_ids=component_ids)
    write_archive(path, tokens, lengths[ids], cluster, seq_ids=ids, **extra)


def length_matched_folds(candidates, target_lengths, fold_size, rng, *, lengths, fixed_folds=None,
                         max_relative_error=0.05):
    """Sample one row per component from candidate IDs, matching empirical length quantiles.

    The caller supplies independent representatives. Rows already used by another view
    of F are restricted to the same fold. Refuse a missing length band instead of
    labeling a short panel as length matched.
    """
    candidates = np.asarray(candidates)
    if (fold_size <= 0 or not len(target_lengths) or np.min(target_lengths) <= 0
            or len(np.unique(candidates)) != len(candidates) or len(candidates) < 3 * fold_size):
        raise ValueError("Expected distinct candidates and positive target lengths for three folds")
    fixed_folds = fixed_folds or {}
    buckets = [{} for _ in range(4)]  # The fourth bucket is available to all three folds.
    for row in rng.permutation(candidates):
        buckets[fixed_folds.get(row, 3)].setdefault(int(lengths[row]), []).append(row)
    target = np.quantile(target_lengths, (np.arange(fold_size) + 0.5) / fold_size, method="inverted_cdf")
    folds = np.empty((3, fold_size), dtype=np.int64)
    for j, goal in enumerate(target):
        for i in rng.permutation(3):
            options = ((abs(int(goal) - n), k, n) for k in (i, 3) for n in buckets[k])
            choice = min(options, default=None)
            if choice is None:
                raise ValueError("Insufficient isolated candidates for a matched fold")
            _, k, n = choice
            folds[i, j] = buckets[k][n].pop()
            if not buckets[k][n]:
                del buckets[k][n]
    error = np.abs(np.sort(lengths[folds], axis=1) - target).mean(axis=1)
    if max_relative_error is not None and np.any(error > max_relative_error * target.mean()):
        raise ValueError("Insufficient isolated candidates to match the T/H length distribution")
    return np.sort(folds)


def _standalone_panels(config, db, output, train, labels, original, lengths, structured, *, len_matched_fold_size=None):
    """Use only parents outside the entire pre-H partition, across all seeds."""
    size = config["fold_size"]
    matched_size = size if len_matched_fold_size is None else len_matched_fold_size
    rng = np.random.default_rng([config["seed"], 79])
    assigned = {row: i for i, fold in enumerate(original) for row in fold}
    # Prefer historical representatives and oversample replacements near the target lengths.
    outside = np.flatnonzero(structured & (labels > 0))
    outside = outside[~np.isin(labels[outside], labels[np.r_[train, original.ravel()]])]
    rng.shuffle(outside)
    outside = outside[np.unique(labels[outside], return_index=True)[1]]
    target = lengths[train]
    if len(outside) > 12 * size:
        outside = length_matched_folds(outside, target, 4 * size, rng, lengths=lengths,
                                       max_relative_error=None).ravel()
    candidates = np.sort(np.r_[original[structured[original]], outside])
    bad = {t for _, t in _f_edges(config, db, output, train, candidates, structured)}
    candidates = candidates[~np.isin(candidates, list(bad))]
    components = _connected_components(candidates, _f_edges(config, db, output, None, candidates, structured))
    reps = {}
    for row in rng.permutation(candidates):
        if components[row] not in reps or row in assigned:
            reps[components[row]] = row
    if len(reps) < 3 * size:
        raise ValueError("Insufficient isolated F components outside the existing T/H partition")
    isolated = [[], [], []]
    replacements = []
    for row in reps.values():
        if row in assigned:
            isolated[assigned[row]].append(row)
        else:
            replacements.append(row)
    for i, fold in enumerate(isolated):
        while len(fold) < size:
            row = replacements.pop()
            assigned[row] = i
            fold.append(row)
    matched = length_matched_folds(list(reps.values()), target, matched_size, rng, lengths=lengths,
                                   fixed_folds=assigned)
    panels = {"F_pairwise_isolated": np.sort(isolated), "F_len_matched": matched}
    return panels, components


def stage_standalone_f_splits(config, *, allow_partial_train_structure=False, len_matched_fold_size=None):
    """Publish two paired F views without modifying the existing study or its inventory."""
    root = Path(config["data_root"])
    output = root / "standalone_F"
    index = output / "splits.json"
    with staging_lock(output, config):
        if valid_receipt(index):
            meta = json.loads(index.read_text())
            if not all(valid_receipt(output / f"holdout_{track}_set{i}.npz")
                       for track in meta["tracks"] for i in range(3)):
                raise ValueError("Missing or invalid standalone F archives")
            return meta
        with np.load(root / "partition.npz") as data:
            train, labels, original = data["train"], data["labels"], data["folds"]
            names = data.get("names")
            if original.shape != (3, config["fold_size"]):
                raise ValueError("Existing partition does not match the configured F fold size")
        path = root / "01_ingest.sqlite"
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            lengths, structured = pool_metadata(db)
            n_structured = int(structured[train].sum())
            missing = int(len(train) - n_structured)
            if not n_structured or (missing and not allow_partial_train_structure):
                raise ValueError("Cannot verify structural isolation of standalone F. Missing coordinates for "
                                 f"{missing} of {len(train)} T/H rows")
            panels, components = _standalone_panels(
                config, db, output, train, labels, original, lengths, structured,
                len_matched_fold_size=len_matched_fold_size,
            )
            for track, folds in panels.items():
                for i, ids in enumerate(folds):
                    archive(output / f"holdout_{track}_set{i}.npz", db, ids, labels, lengths, names,
                            component_ids=np.array([components[row] for row in ids]))
            meta = dict(tracks=list(panels), fold_size=config["fold_size"],
                        fold_sizes={track: int(folds.shape[1]) for track, folds in panels.items()},
                        n_train_and_homolog=len(train), n_structured_train_and_homolog=n_structured,
                        partial_train_structure_acknowledged=bool(missing and allow_partial_train_structure),
                        mean_len_train_and_homolog=float(lengths[train].mean()),
                        mean_lengths={track: lengths[folds].mean(axis=1).tolist() for track, folds in panels.items()})
            write_json_with_sha256(index, meta)
            return meta


def can_stage(cell, inventory, min_tokens):
    if cell["role"] == "blind":
        return True
    return cell["name"] not in inventory.get(UNSTAGEABLE, {}) and (
        cell["role"] == SINGLETON_CONTROL or seed_token_bound(cell, inventory) >= min_tokens
    )


def plan_grid(config, db, root, lengths, pool, cells, inventory, min_tokens):
    """Check all seeds before publishing a cell. Keep only sampled row IDs across seeds."""
    labels = pool[1]
    plans = {i: [] for i in SEED_INDICES}
    missing, minima = {}, {}
    for seed_idx, draws in plans.items():
        pending = [c for c in cells if c["name"] not in missing and not cell_ready(config, c, seed_idx, inventory)]
        if not pending:
            continue
        train, held, _ = sequence_splits(config, db, root, pool, seed_idx)
        controls = [c for c in pending if c["role"] == SINGLETON_CONTROL]
        if controls:
            # Only the 2D grid requires a homolog in every fold for every training cluster.
            draws.extend(singleton_draws(config, controls, dict(group_rows(train, labels)), seed_idx,
                                         unstageable_cells=missing))
        grid = [c for c in pending if c["role"] == "calibration"]
        if not grid:
            continue
        paired = set.intersection(*(set(labels[rows]) for rows in held))
        families = {k: rows for k, rows in group_rows(train, labels) if k in paired}
        for cell, ids in sampled_grid(config, grid, families, seed_idx, unstageable_cells=missing):
            name = cell["name"]
            d = int(lengths[ids].sum())
            minima[name] = min(d, minima.get(name, d), *inventory.get(name, {}).values())
            if minima[name] >= min_tokens:
                draws.append((cell, ids))

    # Remember measured exclusions separately so a lower floor can retry them.
    below = {name: d for name, d in inventory.get(BELOW_FLOOR, {}).items() if name not in minima}
    below.update({name: d for name, d in minima.items() if d < min_tokens})
    for name in missing:
        below.pop(name, None)
    if missing or below != inventory.get(BELOW_FLOOR, {}):
        if missing:
            inventory.setdefault(UNSTAGEABLE, {}).update(missing)
        if below:
            inventory[BELOW_FLOOR] = below
        else:
            inventory.pop(BELOW_FLOOR, None)
        write_json(root / INDEX, inventory)
    return {i: [(c, ids) for c, ids in draws if c["name"] not in missing and c["name"] not in below]
            for i, draws in plans.items()}


def materialize(config, db, root, lengths, pool, cells, *, min_tokens=MIN_CALIBRATION_TOKENS):
    _, labels, names, _, _ = pool
    components = None
    screen_path = root / "04_f_screen.npz"
    if screen_path.exists():
        with np.load(screen_path) as data:
            components = data.get("component_ids")
            if components is not None and not np.array_equal(data["folds"], pool[3]):
                raise ValueError("F component metadata does not match the published partition")
    inventory = staged_cells(config)
    grid = [c for c in cells if c["role"] in ("calibration", SINGLETON_CONTROL) and can_stage(c, inventory, min_tokens)]
    plans = plan_grid(config, db, root, lengths, pool, grid, inventory, min_tokens)
    blind = [c for c in cells if c["role"] == "blind"]
    for seed_idx, draws in plans.items():
        done = {c["name"] for c in blind if cell_ready(config, c, seed_idx, inventory)}
        if not draws and len(done) == len(blind):
            continue
        train, held, folds = sequence_splits(config, db, root, pool, seed_idx)
        seed_root = root / f"seed_{seed_idx}"
        by_fold = [dict(group_rows(rows, labels)) for rows in held]
        families = dict(group_rows(train, labels)) if len(done) != len(blind) else {}
        for i, ids in enumerate(folds):
            archive(seed_root / f"holdout_F_set{i}.npz", db, ids, labels, lengths, names,
                    component_ids=None if components is None else components[i])
        for cell, ids in chain(draws, blind_draws(config, blind, families, lengths, seed_idx, skip=done)):
            d = int(lengths[ids].sum())
            folder = root / cell_directory(cell["name"], seed_idx)
            keys = np.unique(labels[ids])
            archive(folder / "train.npz", db, ids, labels, lengths, names)
            for i, fold in enumerate(by_fold):
                rng = np.random.default_rng([config["seed"], seed_idx, i])
                eligible = rng.permutation([k for k in keys if k in fold])
                subset = np.concatenate([fold[k] for k in eligible[:config["fold_size"]]]) if len(eligible) else []
                if len(subset) < 8:
                    raise ValueError(f"Insufficient seen-cluster homologs in {cell['name']}, fold {i}")
                archive(folder / f"holdout_H_set{i}.npz", db, subset, labels, lengths, names)
                linked_archive(seed_root / f"holdout_F_set{i}.npz", folder / f"holdout_F_set{i}.npz")
            publish_cell(config, cell, seed_idx, inventory, d)
    return inventory


def stage(config, *, wave=None, chunk_source=None, curated=False, proxy=None, min_tokens=MIN_CALIBRATION_TOKENS):
    root = Path(config["data_root"])
    chunk_source = chunk_source if chunk_source is not None else config.get("chunk_source")
    if chunk_source is not None:
        chunk_source = str(chunk_source)
    with staging_lock(root, dict(config, chunk_source=chunk_source)):
        cells = [c for c in study_cells(config) if wave is None or wave in c["waves"]]
        if not cells:
            raise ValueError("No dataset cells in the selected wave")
        inventory = staged_cells(config)
        if all(not can_stage(cell, inventory, min_tokens) or cell_ready(config, cell, i, inventory)
               for cell in cells for i in SEED_INDICES):
            return inventory
        pool_path = root / "01_ingest.sqlite"
        if not pool_path.exists():
            ingest(prepare_inputs(config, root, chunk_source, proxy=proxy, curated=curated), pool_path, curated=curated)
        with closing(sqlite3.connect(f"{pool_path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            lengths, structured = pool_metadata(db)
            partition_path = root / "partition.npz"
            if not partition_path.exists():
                train, labels, names, folds, sub = partition(config, db, root, lengths, structured, curated=curated)
                write_npz(partition_path, train=train, labels=labels, folds=folds, sub=sub,
                          **({"names": names} if names is not None else {}))
            with np.load(partition_path) as data:
                pool = tuple(data.get(k) for k in ("train", "labels", "names", "folds", "sub"))
            ready = root / "06_splits_ready.json"
            if not valid_receipt(ready):
                for seed_idx in SEED_INDICES:
                    sequence_splits(config, db, root, pool, seed_idx)
                write_json_with_sha256(ready, dict(seeds=list(SEED_INDICES),
                                                   F_sizes=[len(fold) for fold in pool[3]]))
            return materialize(config, db, root, lengths, pool, cells, min_tokens=min_tokens)


def chunk_range(value):
    try:
        start, end = map(int, value.split(":"))
        if 21 <= start <= end <= 62:
            return list(range(start, end + 1))
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected START:END with inclusive endpoints from 21 through 62")


def add_natural_arguments(parser):
    parser.add_argument("--chunk-source", help="Shared chunk directory or configured ZOS rclone remote")
    parser.add_argument("--proxy", help="HTTP(S) proxy for the rclone staging subprocess")
    parser.add_argument("--uniref90-chunks", type=chunk_range, metavar="START:END", help="Inclusive chunk range")
    parser.add_argument("--max-sequences", type=int, help="Stop ingest after this many unique eligible sequences")
    parser.add_argument("--cluster-sensitivity", type=float, help="MMseqs 30%% clustering sensitivity (default 5.7)")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--input", action="append", default=[], help="Additional shared FASTA, NPZ, or structural shard")
    parser.add_argument("--layer1", help="Shared path to layer1_clean_acc_fam.tsv.gz")
    parser.add_argument("--forbidden-accs", help="Shared path to a list of forbidden accessions, optionally gzip-compressed")
    for name in ("strict-30", "homolog-50", "foldseek-shield"):
        parser.add_argument(f"--{name}", help="Optional shared shield database path")


def natural_options(config, args):
    config = dict(config, threads=args.threads, inputs=[*config["inputs"], *args.input])
    for name in ("layer1", "forbidden_accs", "strict_30", "homolog_50", "foldseek_shield", "max_sequences",
                 "cluster_sensitivity"):
        if (value := getattr(args, name)) is not None:
            config[name] = value
    if args.uniref90_chunks is not None:
        config["uniref90_chunk_indices"] = args.uniref90_chunks
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=MMSEQS_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--wave", choices=WAVES)
    parser.add_argument("--stage-standalone-f", action="store_true",
                        help="Build isolated and length-matched F views from an existing partition")
    parser.add_argument("--allow-partial-train-structure", action="store_true",
                        help="Acknowledge UniRef90 T/H rows without 3D coordinates when screening standalone F")
    parser.add_argument("--len-matched-fold-size", type=int,
                        help="Optional per-fold sequence count for F_len_matched (defaults to fold_size)")
    add_natural_arguments(parser)
    args = parser.parse_args()
    config = load_config(args.study)
    if args.data_root:
        config["data_root"] = str(args.data_root)
    if config["benchmark"] != "mmseqs_natural":
        parser.error("Select the unsupervised MMseqs study")
    config = natural_options(config, args)
    if args.stage_standalone_f:
        stage_standalone_f_splits(
            config,
            allow_partial_train_structure=args.allow_partial_train_structure,
            len_matched_fold_size=args.len_matched_fold_size,
        )
    else:
        stage(config, wave=args.wave, chunk_source=args.chunk_source, proxy=args.proxy)


if __name__ == "__main__":
    main()
