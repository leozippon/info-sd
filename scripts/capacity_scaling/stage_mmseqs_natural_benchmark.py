"""Build the unsupervised natural MLM study on shared storage."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from itertools import islice
import math
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.capacity_scaling.build_p0_manifest import (
    MMSEQS_AUDIT,
    MMSEQS_CONFIG,
    build_manifest,
    load_config,
)
from scripts.capacity_scaling.stage_p0_2d_datasets import _write_archive
from src.infosd.core.amino_acids import AA20
from src.infosd.core.io import write_json_with_sha256
from src.infosd.panmodal_arena.megacorpus import (
    SequenceMegacorpusShard,
    Struct3DMegacorpusShard,
    write_ncaco_pdb_for_foldseek,
)

ALPHABET = AA20.encode()
DECODE = bytes.maketrans(bytes(range(20)), ALPHABET)
ENCODE = bytes.maketrans(ALPHABET, bytes(range(20)))


def source_rows(path):
    """Yield token bytes and optional aligned CA trace and 3Di tokens."""
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if "sequences" in data:
                for raw in data["sequences"]:
                    seq = raw.encode() if isinstance(raw, str) else bytes(raw)
                    yield seq.translate(ENCODE), None, None
            elif "tokens_flat" in data:
                tokens, offsets = data["tokens_flat"], data["offsets"]
                if offsets[-1] != len(tokens):
                    offsets = np.append(offsets, len(tokens))
                if offsets[0] or np.any(np.diff(offsets) <= 0) or tokens.dtype != np.uint8:
                    raise ValueError("Invalid flat input")
                for a, b in zip(offsets, offsets[1:]):
                    yield tokens[a:b].tobytes(), None, None
            else:
                rows = data["tokens"]
                lengths = data.get("lengths", np.full(len(rows), rows.shape[1]))
                for row, n in zip(rows, lengths, strict=True):
                    if np.all((row[:n] >= 0) & (row[:n] < 20)):
                        yield row[:n].astype(np.uint8).tobytes(), None, None
        return
    structured = path.name == "struct3d_shards"
    for directory in sorted(path.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        shard = (Struct3DMegacorpusShard if structured else SequenceMegacorpusShard)(directory)
        for a, b in zip(shard.offsets, shard.offsets[1:]):
            if not 50 <= b - a <= 384:
                continue
            ca = z = None
            if structured:
                ca = shard.coords_ncaco[a:b, 1].copy()
                ca[shard.coord_mask[a:b] == 0] = np.nan
                z = shard.z1_3di[a:b].tobytes()
            yield shard.tokens[a:b].tobytes(), ca, z


def ingest(db, inputs):
    """Disk-backed SHA index. A structural occurrence upgrades an earlier sequence."""
    db.execute("CREATE TABLE pool(id INTEGER PRIMARY KEY, sha BLOB UNIQUE, tokens BLOB, ca BLOB, z BLOB)")
    counts = {}
    for path in inputs:
        accepted = 0
        for tokens, ca, z in source_rows(Path(path)):
            if not 50 <= len(tokens) <= 384 or max(tokens) >= 20:
                continue
            if ca is not None and (ca.shape != (len(tokens), 3) or len(z) != len(tokens) or max(z) > 20):
                raise ValueError("Misaligned structure")
            key = hashlib.sha256(tokens.translate(DECODE)).digest()
            db.execute(
                """INSERT INTO pool(sha,tokens,ca,z) VALUES(?,?,?,?)
                          ON CONFLICT(sha) DO UPDATE SET ca=excluded.ca,z=excluded.z
                          WHERE pool.ca IS NULL AND excluded.ca IS NOT NULL""",
                (key, tokens, None if ca is None else ca.astype(np.float16).tobytes(), z),
            )
            accepted += 1
        if not accepted:
            raise ValueError(f"No eligible sequences in {Path(path).name}")
        counts[Path(path).name] = accepted
        db.commit()
    size = db.execute("SELECT count(*) FROM pool").fetchone()[0]
    lengths = np.zeros(size + 1, np.int32)
    structured = np.zeros(size + 1, bool)
    for i, n, present in db.execute("SELECT id,length(tokens),ca IS NOT NULL FROM pool"):
        lengths[i], structured[i] = n, present
    return lengths, structured, dict(inputs=counts, exact_unique=size, structured=int(structured.sum()))


def records(db, ids, fields="tokens"):
    for i in ids:
        yield db.execute(f"SELECT {fields} FROM pool WHERE id=?", (int(i),)).fetchone()


def fasta(db, path, ids):
    with path.open("wb") as stream:
        for i, (seq,) in zip(ids, records(db, ids)):
            stream.write(b">s%d\n%s\n" % (i, seq.translate(DECODE)))
    return path


def identifier(value):
    # Foldseek may append the PDB chain name.
    return int(value.split("_")[0].removesuffix(".pdb").removeprefix("s"))


def run(config, tool, *args):
    subprocess.run([config[tool], *map(str, args), "--threads", str(config["threads"])], check=True)


def cluster(config, db, work, ids, identity, size):
    """Return an exhaustive member-to-representative mapping indexed by pool ID."""
    with TemporaryDirectory(dir=work) as directory:
        root = Path(directory)
        source = fasta(db, root / "pool.fa", ids)
        run(
            config,
            "mmseqs",
            "easy-linclust",
            source,
            root / "groups",
            root / "tmp",
            "--min-seq-id",
            identity,
            "-c",
            0.8,
            "--cov-mode",
            0,
        )
        labels = np.zeros(size, np.int64)
        labels[ids] = -1
        with (root / "groups_cluster.tsv").open() as stream:
            for line in stream:
                rep, member = map(identifier, line.split())
                if member <= 0 or rep <= 0 or labels[member] != -1:
                    raise ValueError("Invalid or duplicate cluster member")
                labels[member] = rep
        if np.any(labels[ids] <= 0) or not np.array_equal(labels[labels[ids]], labels[ids]):
            raise ValueError("Incomplete clustering")
        return labels


def structures(db, root, ids):
    for i, (seq, ca) in zip(ids, records(db, ids, "tokens,ca")):
        coords = np.frombuffer(ca, np.float16).reshape(-1, 3)
        if not write_ncaco_pdb_for_foldseek(root / f"s{i}.pdb", seq.translate(DECODE).decode(), coords):
            raise ValueError("Unusable structural sequence")
    return root


def search(config, db, work, query, target, *, structural=False):
    """Stream hits. Keep the number of simultaneously staged PDBs bounded."""
    tool = "foldseek" if structural else "mmseqs"
    if not len(query) or not len(target):
        return
    lower, upper, ceiling = (-0.05, 1.25, 1.0) if structural else (-0.1, 100.1, 100.0)
    with TemporaryDirectory(dir=work) as directory:
        root = Path(directory)
        if structural:
            reference = structures(db, root / "target", target)
            options = ["--alignment-type", 1, "--format-output", "query,target,alntmscore,alnlen,evalue"]
        else:
            reference = fasta(db, root / "target.fa", target)
            options = [
                "-s",
                7.5,
                "--max-seqs",
                1000,
                "--alignment-mode",
                3,
                "--format-output",
                "query,target,pident,alnlen,evalue",
            ]
        targets = set(target)
        batch = 10000 if structural else 1000000
        for start in range(0, len(query), batch):
            part = query[start : start + batch]
            with TemporaryDirectory(dir=root) as shard:
                sub = Path(shard)
                source = (
                    structures(db, sub / "query", part) if structural else fasta(db, sub / "query.fa", part)
                )
                hits = sub / "hits.tsv"
                run(config, tool, "easy-search", source, reference, hits, sub / "tmp", *options)
                members = set(part)
                with hits.open() as stream:
                    for line in stream:
                        q, t, value, length, e = line.split()
                        q, t, score, length, e = (
                            identifier(q),
                            identifier(t),
                            float(value),
                            int(length),
                            float(e),
                        )
                        if (
                            q not in members
                            or t not in targets
                            or not math.isfinite(score)
                            or not lower <= score <= upper
                            or length <= 0
                            or not e >= 0
                        ):
                            raise ValueError("Invalid search result")
                        score = min(ceiling, max(0.0, score))
                        yield q, score, length, e


def screen(hits, *, tier, labels, structural=False):
    """Mark entire F-hit clusters, or individual H-hit training rows."""
    rejected, maxima = set(), {}
    count = violations = 0
    for q, score, length, evalue in hits:
        count += 1
        key = int(labels[q]) if tier == "F" else q
        if structural and (length < 60 or evalue > 1e-3):
            continue
        threshold = 0.5 if structural else 30 if tier == "F" else 50
        if score >= threshold or (not structural and tier == "F" and evalue <= 1e-3):
            rejected.add(key)
            violations += 1
        else:
            maxima[key] = max(score, maxima.get(key, 0))
    maximum = max((v for k, v in maxima.items() if k not in rejected), default=None)
    return rejected, dict(hits=count, violating_hits=violations, purged=len(rejected), max_retained=maximum)


def groups(ids, labels):
    ordered = ids[np.argsort(labels[ids], kind="stable")]
    start = 0
    for stop in np.r_[np.flatnonzero(np.diff(labels[ordered])) + 1, len(ordered)]:
        if stop > start:
            yield int(labels[ordered[start]]), ordered[start:stop]
        start = stop


def split_homologs(ids, labels, subclusters):
    """Reserve whole small subclusters while preserving training members."""
    held = [defaultdict(list) for _ in range(3)]
    for parent, members in groups(ids, labels):
        parts = sorted((part for _, part in groups(members, subclusters)), key=len)
        if len(parts) < 4:
            continue
        for part in parts[:-1]:
            dest = min(held, key=lambda h: len(h[parent]))
            if len(dest[parent]) >= 2:
                break
            dest[parent].extend(part.tolist())
    return held


def progress(step):
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} Finished {step}", flush=True)


def partition(config, db, work, lengths, structured, audit, rng):
    size = len(lengths)
    ids = np.arange(1, size)
    nonredundant = cluster(config, db, work, ids, 0.9, size)
    progress("cluster 0.9")
    ids = ids[nonredundant[ids] == ids]
    del nonredundant
    labels = cluster(config, db, work, ids, 0.3, size)
    progress("cluster 0.3")
    counts = np.bincount(labels[ids], minlength=size)
    audit.update(nonredundant=len(ids), clusters=int(np.count_nonzero(counts)))
    # Prefer annotated chains from small clusters. Reserve each parent only once.
    candidates = rng.permutation(ids)
    priority = counts[labels[candidates]] + (~structured[candidates]) * size
    candidates = candidates[np.argsort(priority, kind="stable")]
    reserved = {}
    for i in candidates:
        reserved.setdefault(labels[i], i)
        if len(reserved) == 3 * config["fold_size"]:
            break
    if len(reserved) != 3 * config["fold_size"]:
        raise ValueError("Insufficient unseen clusters")
    fold_ids = rng.permutation(list(reserved.values()))
    folds = np.split(fold_ids, 3)
    train = ids[~np.isin(labels[ids], list(reserved))]
    del candidates, priority
    audit["F_structures"] = int(structured[fold_ids].sum())
    audit["candidate_structures"] = int(structured[train].sum())
    bad, audit["F_sequence"] = screen(search(config, db, work, train, fold_ids), tier="F", labels=labels)
    progress("F sequence search")
    structural, audit["F_structure"] = screen(
        search(config, db, work, train[structured[train]], fold_ids[structured[fold_ids]], structural=True),
        tier="F",
        labels=labels,
        structural=True,
    )
    progress("F structural search")
    bad.update(structural)
    audit["purged_clusters"] = len(bad)
    audit["F_purged_sequences"] = int(counts[list(bad)].sum())
    train = train[~np.isin(labels[train], list(bad))]
    eligible = train[counts[labels[train]] >= 4]
    if not len(eligible):
        raise ValueError("No eligible training clusters")
    sub = cluster(config, db, work, eligible, 0.5, size)
    parents = labels[eligible]
    crossed = set(parents[labels[sub[eligible]] != parents])
    audit["crossed_parents"] = len(crossed)
    if crossed:
        representatives = {}
        for i, parent_id in zip(eligible, parents, strict=True):
            key = int(parent_id), int(sub[i])
            sub[i] = representatives.setdefault(key, int(i))
        del representatives
    del parents
    progress("cluster 0.5")
    held = split_homologs(eligible, labels, sub)
    del sub
    homologs = [np.array([i for rows in h.values() for i in rows], dtype=np.int64) for h in held]
    if not all(map(len, homologs)):
        raise ValueError("Insufficient independent homologs")
    h_ids = np.concatenate(homologs)
    train = train[~np.isin(train, h_ids)]
    audit["H_candidate_sequences"] = len(train)
    # Screen across all parents as well as within each parent.
    rejected, audit["H_sequence"] = screen(search(config, db, work, train, h_ids), tier="H", labels=labels)
    progress("H sequence search")
    train = train[~np.isin(train, list(rejected))]
    retained = set(np.unique(labels[train]))
    for h in held:
        for key in h.keys() - retained:
            del h[key]
    combined = np.concatenate([train, h_ids, fold_ids])
    if len(np.unique(combined)) != len(combined) or retained.intersection(reserved):
        raise ValueError("Training or holdout overlap")
    audit.update(
        train=len(train),
        exact_overlap=0,
        F_clusters=len(reserved),
        max_pident_T_vs_F=audit["F_sequence"]["max_retained"],
        max_pident_T_vs_H=audit["H_sequence"]["max_retained"],
        H_sizes=[sum(map(len, h.values())) for h in held],
        F_sizes=list(map(len, folds)),
        train_clusters=len(retained),
    )
    return rng.permutation(train), labels, folds, held


def exact_draw(ids, lengths, budget):
    """Take a prefix and choose a tail with the closest attainable residue count."""
    prefix = np.cumsum(lengths[ids], dtype=np.int64)
    stop = int(prefix.searchsorted(budget))
    if stop == len(ids):
        raise ValueError(f"Insufficient residues for {budget}")
    if prefix[stop] == budget:
        return ids[: stop + 1]
    start = max(0, stop - 20)
    remaining = budget - (int(prefix[start - 1]) if start else 0)
    tolerance = max(384, int(0.001 * budget))
    # The prefix through stop already reaches the budget and bounds any useful overshoot.
    limit = remaining + min(tolerance, int(prefix[stop]) - budget)
    parent = {0: None}
    for i in ids[start:]:
        n = int(lengths[i])
        for value in list(parent):
            if value + n <= limit:
                parent.setdefault(value + n, (value, i))
        if remaining in parent:
            break
    best = min(parent, key=lambda value: (abs(value - remaining), value))
    if abs(best - remaining) > tolerance:
        raise ValueError(f"No residue match within {tolerance} for {budget}")
    tail = []
    while best:
        best, chosen = parent[best]
        tail.append(chosen)
    return np.concatenate([ids[:start], np.asarray(tail, dtype=ids.dtype)])


def calibration_slices(natural, families, audit):
    """Use the same depth-ranked families and prefixes for both calibration axes."""
    requested = {}
    audit["depth_available"] = {}
    for m_str, depths in natural["depth"].items():
        m_req = int(m_str)
        available = {n: sum(len(rows) >= n for rows in families.values()) for n in depths}
        audit["depth_available"][m_str] = {str(n): count for n, count in available.items()}
        reachable = [n for n in available if available[n] >= m_req]
        if len(reachable) < 5 or max(reachable) < 64:
            raise ValueError(f"Insufficient reachable depths for M={m_req}")
        cohort = max(reachable)
        for n in reachable:
            requested[m_req, n] = cohort
        deepest = max(available)
        if 16 <= available[deepest] < m_req:
            requested[available[deepest], deepest] = deepest
    audit["breadth_available"] = {}
    for depth, widths in natural["breadth"].items():
        n = int(depth)
        available = sum(len(rows) >= n for rows in families.values())
        audit["breadth_available"][depth] = available
        if available < 32:
            raise ValueError(f"Insufficient paired families for breadth at n={n}")
        for m in widths:
            requested[min(m, available), n] = n
    for (m, n), cohort in requested.items():
        selected = list(islice(families.values(), m))
        if m == 0 or len(selected) < m or len(selected[-1]) < n:
            raise ValueError(f"Insufficient paired families at M={m}, n={n}")
        yield (
            f"mmseqs_n{n}_M{m}",
            np.concatenate([rows[:n] for rows in selected]),
            dict(M=m, n=n, cohort=cohort),
        )


def blind_slices(
    train, labels, lengths, families, *, full=(16000000, 48000000), contrast=12000000, deep=128, shallow=2048
):
    if len(families) < 256:
        raise ValueError("Insufficient paired clusters for the shallow contrast")
    eff_shallow = min(shallow, len(families))
    for budget in full:
        draw = exact_draw(train, lengths, budget)
        yield f"mmseqs_full_{budget // 1000000}m", draw
    for name, count in (("deep_few", deep), ("shallow_many", eff_shallow)):
        selected = list(islice(families.values(), count))
        # Interleave prefixes so the shallow draw cannot be dominated by the head.
        ordered = np.concatenate(selected)
        depths = np.concatenate([np.arange(len(row)) for row in selected])
        ids = ordered[np.argsort(depths, kind="stable")]
        yield f"mmseqs_{name}_{contrast // 1000000}m", exact_draw(ids, lengths, contrast)
    for cap in (32, 64):
        counts = defaultdict(int)
        keep = []
        for i in draw:
            key = labels[i]
            if counts[key] < cap:
                keep.append(i)
                counts[key] += 1
        pruned = np.asarray(keep)
        yield f"mmseqs_pruned_ncap{cap}", pruned
        yield f"mmseqs_unpruned_matched_ncap{cap}", exact_draw(draw, lengths, int(lengths[pruned].sum()))


def archive(root, name, db, ids, labels, lengths, structured):
    tokens = np.frombuffer(b"".join(row[0] for row in records(db, ids)), np.uint8)
    extra = dict(seq_ids=ids)
    if structured[ids].any():
        coords = np.full((len(tokens), 3), np.nan, np.float16)
        z = np.full(len(tokens), 20, np.uint8)
        offsets = np.r_[0, lengths[ids].cumsum()]
        for row in np.flatnonzero(structured[ids]):
            ca, states = db.execute("SELECT ca,z FROM pool WHERE id=?", (int(ids[row]),)).fetchone()
            slots = slice(offsets[row], offsets[row + 1])
            coords[slots] = np.frombuffer(ca, np.float16).reshape(-1, 3)
            z[slots] = np.frombuffer(states, np.uint8)
        extra.update(ca_coords_flat=coords, coord_mask_flat=np.isfinite(coords).all(1), struct_3di_flat=z)
    _write_archive(root / f"{name}.npz", tokens, lengths[ids], labels[ids], **extra)


def materialize(config, db, root, train, labels, lengths, structured, folds, held, audit):
    def save(name, ids):
        archive(root, name, db, ids, labels, lengths, structured)

    for j, ids in enumerate(folds):
        save(f"holdout_F_set{j}", ids)
    paired = set.intersection(*(set(h) for h in held))
    available = train[np.isin(labels[train], list(paired))]
    families = dict(sorted(groups(available, labels), key=lambda pair: -len(pair[1])))
    cells, published = [], set()

    def publish(name, ids, coords):
        keys, counts = np.unique(labels[ids], return_counts=True)
        homologs = f"mmseqs_M{len(keys)}" if coords else name
        if homologs not in published:
            # Use the same parent order for all three splits. Only seen parents score H.
            eligible = np.random.default_rng(config["seed"]).permutation(sorted(paired.intersection(keys)))
            for j, h in enumerate(held):
                rows = (i for k in eligible for i in h[k])
                subset = np.fromiter(islice(rows, config["fold_size"]), dtype=np.int64)
                if len(subset) < min(32, max(8, 2 * len(keys))):
                    raise ValueError(f"Insufficient paired homologs for {name}")
                save(f"holdout_H_{homologs}_set{j}", subset)
            published.add(homologs)
        save(f"train_{name}", ids)
        cells.append(
            dict(
                name=name,
                role="calibration" if coords else "blind",
                D=int(lengths[ids].sum()),
                homologs=homologs,
                train_clusters=len(keys),
                sequences=len(ids),
                max_depth=int(counts.max()),
                **coords,
            )
        )

    for name, ids, coords in calibration_slices(config["natural"], families, audit):
        publish(name, ids, coords)
    for name, ids in blind_slices(train, labels, lengths, families):
        publish(name, ids, {})
    audit["cells"] = cells


def stage(config):
    root = Path(config["data_root"])
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use an empty MMseqs data root to avoid mixing partitions")
    rng = np.random.default_rng(config["seed"])
    staging = root.parent / f".staging_{root.name}"
    shutil.rmtree(staging, ignore_errors=True)
    with TemporaryDirectory(dir=config.get("work_dir")) as directory:
        work = Path(directory)
        with closing(sqlite3.connect(work / "pool.sqlite")) as db:
            lengths, structured, audit = ingest(db, config["inputs"])
            progress("ingest")
            audit.update(
                seed=config["seed"],
                identity=[0.9, 0.3, 0.5],
                coverage=0.8,
                cov_mode=0,
                search=dict(
                    sensitivity=7.5,
                    max_seqs=1000,
                    F_pident=30,
                    F_evalue=1e-3,
                    H_pident=50,
                    F_alntmscore=0.5,
                    F_alnlen=60,
                    alignment_type=1,
                ),
            )
            splits = partition(config, db, work, lengths, structured, audit, rng)
            train, labels, folds, held = splits
            staging.mkdir(parents=True, exist_ok=True)
            materialize(config, db, staging, train, labels, lengths, structured, folds, held, audit)
            progress("materialize")
            write_json_with_sha256(staging / MMSEQS_AUDIT, audit)
            staging.rename(root)
    manifest = build_manifest(config)
    write_json_with_sha256(Path(config["output_root"]) / "manifests/mmseqs_natural_mlm.json", manifest)
    print(f"Staged {len(audit['cells'])} datasets and {len(manifest['tasks'])} tasks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=MMSEQS_CONFIG)
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    config = load_config(args.study)
    stage(dict(config, threads=args.threads))


if __name__ == "__main__":
    main()
