"""Screen MegaScale and ProteinGym WTs against both natural training regimes."""

import argparse
from functools import partial
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.denovo_showdown import GLOBAL_DATASET, audit_zero_homology, load_benchmarks
from src.infosd.capacity_scaling.study import MMSEQS_CONFIG, SEED_INDICES, cell_directory, load_config, staged_cells
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.amino_acids import AA20
from src.infosd.core.io import write_json_with_sha256
from src.infosd.panmodal_arena.megacorpus import (
    Struct3DMegacorpusShard, decode_foldseek_ca_entry, write_ncaco_pdb_for_foldseek,
)


def training_archives(config, seeds, denovo_data_root=None):
    root = Path(config["data_root"])
    if denovo_data_root is None:
        names = set(staged_cells(config))
        for seed in seeds:
            names.update(p.name for p in (root / f"seed_{seed}").glob("mmseqs_natural_M*_n1"))
        singleton = sorted(name for name in names if (m := re.fullmatch(r"mmseqs_natural_M(\d+)_n1", name))
                           and 0 < int(m[1]) <= 524288)
        if not singleton:
            raise ValueError("No staged singleton training archives")
    else:
        singleton = [GLOBAL_DATASET]
    archives = {}
    for regime, cells in (("singleton", singleton), ("clustered", ["blind_natural_32x", "blind_natural_128x"])):
        folder = Path(denovo_data_root) if regime == "singleton" and denovo_data_root is not None else root
        paths = {(name, seed): folder / cell_directory(name, seed) / "train.npz" for seed in seeds for name in cells}
        for path in paths.values():
            if not valid_receipt(path):
                raise ValueError(f"Missing or invalid sealed training archive: {path}")
        archives[regime] = {key: (path, Path(f"{path}.sha256").read_text().split()[0]) for key, path in paths.items()}
    return archives


def search_sequences(queries, targets, *, args):
    with TemporaryDirectory(dir=args.scratch) as tmp:
        root = Path(tmp)
        for filename, seqs in (("query.fa", queries), ("train.fa", targets)):
            with (root / filename).open("w") as stream:
                for i, seq in enumerate(seqs):
                    stream.write(f">s{i}\n{seq}\n")
        output = root / "hits.tsv"
        subprocess.run([args.mmseqs, "easy-search", root / "query.fa", root / "train.fa", output,
                        root / "work", "--threads", str(args.threads), "-s", "7.5", "-e", "10",
                        "--max-seqs", str(len(targets)), "--alignment-mode", "3",
                        "--format-output", "query,pident,evalue,qcov,tcov"], check=True)
        with output.open() as stream:
            for line in stream:
                q, pident, evalue, qcov, tcov = line.split()
                yield queries[int(q.removeprefix("s"))], float(pident), float(evalue), float(qcov), float(tcov)


def shard_structures(shard_root, sequences):
    """Match by amino acids, independent of pool row numbering and benchmark names."""
    decode = bytes.maketrans(bytes(range(len(AA20))), AA20.encode())
    remaining = set(sequences)
    for directory in sorted(shard_root.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        shard = Struct3DMegacorpusShard(directory)
        data = memoryview(shard.tokens)
        for a, b in zip(shard.offsets, shard.offsets[1:]):
            seq = bytes(data[a:b]).translate(decode).decode("ascii")
            if seq in remaining:
                yield seq, shard.coords_ncaco[a:b], shard.coord_mask[a:b]
                remaining.remove(seq)
                if not remaining:
                    return


def query_db_structures(prefix, queries):
    """Read the uncompressed Foldseek shield. A 3Di string alone has no TM score."""
    def index(suffix):
        with Path(f"{prefix}{suffix}.index").open() as stream:
            for line in stream:
                key, offset, length = map(int, line.split())
                yield key, (offset, length)

    ca_path = Path(f"{prefix}_ca")
    if not Path(f"{prefix}_ss").is_file():
        raise FileNotFoundError(f"Missing Foldseek 3Di database for {prefix}")
    matches = {}
    with prefix.open("rb") as source:
        for key, (offset, length) in index(""):
            source.seek(offset)
            seq = source.read(length).rstrip(b"\0\r\n ").decode("ascii").upper()
            if seq in queries:
                matches[key] = seq
    if matches and ca_path.exists():
        # The shield can have millions of entries. Keep offsets only for matched WTs.
        with ca_path.open("rb") as ca:
            for key, (pos, n) in index("_ca"):
                if key not in matches:
                    continue
                seq = matches.pop(key)
                ca.seek(pos)
                xyz = decode_foldseek_ca_entry(ca.read(n), len(seq))
                if xyz is None:
                    raise ValueError(f"Invalid Foldseek coordinates for entry {key}")
                yield seq, xyz, None
                if not matches:
                    return
    for seq in matches.values():
        yield seq, None, None


def prepare_queries(queries, root, args):
    identifiers = {q: i for i, q in enumerate(queries)}
    checked, only_3di = set(), set()

    def add(rows):
        for seq, coords, mask in rows:
            path = root / "query" / f"s{identifiers[seq]}.pdb"
            if coords is not None and write_ncaco_pdb_for_foldseek(path, seq, coords, mask, min_residues=4):
                checked.add(seq)
            else:
                only_3di.add(seq)

    for prefix in (args.query_structures, args.shield_db):
        if prefix is None or len(checked) == len(queries):
            continue
        if prefix.is_dir():
            db = root / "provided"
            subprocess.run([args.foldseek, "createdb", prefix, db, "--threads", str(args.threads)], check=True)
            prefix = db
        add(query_db_structures(prefix, set(queries) - checked))
    if checked != set(queries):
        add(shard_structures(args.struct3d_shards, set(queries) - checked))
    return checked, only_3di - checked


def search_structures(queries, targets, *, args):
    with TemporaryDirectory(dir=args.scratch) as tmp:
        root = Path(tmp)
        checked, only_3di = prepare_queries(queries, root, args)
        if not checked:
            return checked, only_3di, 0, []
        maxima = {}
        count = 0
        batch_size = 10000

        def run_batch(directory, n):
            output = directory / "hits.tsv"
            subprocess.run([args.foldseek, "easy-search", root / "query", directory / "train", output,
                            directory / "work", "--threads", str(args.threads), "--alignment-type", "1",
                            "--max-seqs", str(n), "-e", "1e9",
                            "--format-output", "query,qtmscore,ttmscore,alntmscore"], check=True)
            with output.open() as stream:
                for line in stream:
                    q, *values = line.split()
                    seq = queries[int(q.split("_")[0].removesuffix(".pdb").removeprefix("s"))]
                    scores = tuple(map(float, values))
                    if len(scores) != 3 or not all(0 <= v <= 1 for v in scores):
                        raise ValueError("Invalid Foldseek scores")
                    prev = maxima.get(seq)
                    maxima[seq] = scores if prev is None else tuple(map(max, prev, scores))

        rows = shard_structures(args.struct3d_shards, targets)
        while True:
            with TemporaryDirectory(dir=root) as batch:
                n = 0
                for seq, coords, mask in rows:
                    path = Path(batch) / "train" / f"t{n}.pdb"
                    if write_ncaco_pdb_for_foldseek(path, seq, coords, mask):
                        n += 1
                    if n == batch_size:
                        break
                if n:
                    run_batch(Path(batch), n)
                    count += n
                if n < batch_size:
                    break
        if not count:
            raise ValueError("No training structures matched the supplied shards")
        return checked, only_3di, count, [(q, *scores) for q, scores in maxima.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=MMSEQS_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--denovo-data-root", type=Path,
                        help="Audit the structural singleton training panel at M=32768 as the global model")
    parser.add_argument("--seed-indices", nargs="+", type=int)
    parser.add_argument("--megascale", type=Path)
    parser.add_argument("--proteingym", type=Path)
    parser.add_argument("--shield-db", type=Path)
    parser.add_argument("--query-structures", type=Path, help="Additional Foldseek DB prefix or PDB directory")
    parser.add_argument("--struct3d-shards", type=Path)
    parser.add_argument("--mmseqs")
    parser.add_argument("--foldseek")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--output", type=Path, default=Path("zero_homology_audit.json"))
    args = parser.parse_args()
    config = load_config(args.study)
    if args.data_root:
        config["data_root"] = args.data_root
    args.mmseqs = args.mmseqs or config["mmseqs"]
    args.foldseek = args.foldseek or config["foldseek"]
    args.shield_db = args.shield_db or Path(config["foldseek_shield"])
    args.struct3d_shards = args.struct3d_shards or Path(config["inputs"][0])
    seeds = args.seed_indices or config.get("seed_indices", SEED_INDICES)
    panel = config.get("denovo_showdown", {})
    benchmarks = load_benchmarks(args.megascale or panel["megascale_path"], args.proteingym or panel["proteingym_path"])
    archives = training_archives(config, seeds, args.denovo_data_root)
    audit = audit_zero_homology(benchmarks, archives, sequence_search=partial(search_sequences, args=args),
                                structure_search=partial(search_structures, args=args))
    audit["seed_indices"] = list(seeds)
    audit["training_cells"] = {k: sorted(audit[f"{k}_archives"]) for k in archives}
    write_json_with_sha256(args.output, audit)


if __name__ == "__main__":
    main()
