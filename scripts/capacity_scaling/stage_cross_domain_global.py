"""Stage cross-domain AR ladders from audited JSONL corpora or synthetic rule tables.

Supply --source DOMAIN=FILE for each selected natural domain. One JSON object
per line contains "sequence" (text or raw symbol string) and every isolation
key listed in the study. Byte sources can instead use "bytes_base64" for
arbitrary binary windows. Isolation keys must come from upstream clustering.
Order records independently of their labels. The first three retained blocks
are fixed F folds, followed by nested train prefixes shared across training seeds.
Use --domains bit_dial to stage only configured dials. A coding RNA source may additionally supply "clade"
and select "codon_permutation" in its study controls (frame zero).
"""

import argparse
import base64
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.cross_domain_global import (
    anonymize_holdout,
    apply_global_alphabet_permutation,
    apply_per_clade_codon_table_permutation,
    apply_per_cluster_alphabet_permutation,
    encode_protein_biophysical_channel,
    encode_python_grammar_channel,
    encode_rna_chemistry_channel,
    shuffle_prior_channel_matched_rate,
    singleton_split,
    write_global_bit_dial_bundle,
    write_singleton_bundle,
)
from src.infosd.capacity_scaling.study import (
    CROSS_DOMAIN_CONFIG, INDEX, cell_directory, load_config, read_sealed_json, select_cells, staged_cells, study_cells,
)
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.amino_acids import AA20
from src.infosd.core.io import sha256_file, write_json_with_sha256

ENCODERS = dict(genomics=encode_rna_chemistry_channel, proteins=encode_protein_biophysical_channel,
                python_code=encode_python_grammar_channel)


def _source_rows(path, spec, count):
    """Greedy independent representatives. Reject absent shields, duplicates and short windows."""
    keys = spec["isolation_keys"]
    seen = {key: set() for key in keys}
    length = spec["seq_len"]
    alphabet = {4: "ACGU", 20: AA20}.get(spec["vocab_size"])
    sequences, clusters, clades = [], [], {}
    content = set()
    with Path(path).open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if any(not isinstance(row.get(k), (str, int)) or not str(row[k]).strip() for k in keys):
                raise ValueError(f"Missing isolation labels, expected {keys}")
            if any(str(row[k]) in seen[k] for k in keys):
                continue
            if alphabet:
                sequence = row["sequence"][:length]
                if spec["vocab_size"] == 4:
                    sequence = sequence.upper().replace("T", "U")
                data = bytes(alphabet.index(symbol) for symbol in sequence)
            elif "bytes_base64" in row:
                data = base64.b64decode(row["bytes_base64"], validate=True)[:length]
            else:
                data = row["sequence"].encode("utf8")[:length]
            if len(data) < length or data in content:
                continue
            content.add(data)
            for key in keys:
                seen[key].add(str(row[key]))
            cluster = str(row[keys[0]])
            sequences.append(data)
            clusters.append(cluster)
            if row.get("clade") is not None:
                clades[cluster] = row["clade"]
            if len(clusters) == count:
                break
    if len(clusters) < count:
        raise ValueError(f"Insufficient independent records, found {len(clusters)} of {count}")
    return singleton_split(sequences, clusters, spec["vocab_size"]), clades


def _transform(split, cell, seed, clades):
    control = cell["control"]
    if control == "baseline":
        return split, {}
    if control in ("prior", "shuffled"):
        encoded = ENCODERS[cell["domain"]](split)
        if encoded.prior_vocab_size != cell["prior_vocab_size"]:
            raise ValueError("Prior vocabulary differs from study")
        if control == "shuffled":
            encoded = shuffle_prior_channel_matched_rate(encoded, seed=seed)
        return encoded, {}
    if control == "codon_permutation":
        transformed, _, bits = apply_per_clade_codon_table_permutation(
            split, clade_ids=[clades[k] for k in split.cluster_ids], seed=seed)
        return transformed, dict(relocated_bits_per_clade=bits)
    transform = {"global_permutation": apply_global_alphabet_permutation,
                 "cluster_permutation": apply_per_cluster_alphabet_permutation}[control]
    transformed, _, bits = transform(split, vocab_size=cell["vocab_size"], seed=seed)
    return transformed, dict(relocated_bits_per_cluster=bits)


def _domain_fingerprint(config, domain, source_path):
    if domain == "bit_dial":
        dial = config["bit_dial"]
        return dict(domain=domain, fold_size=config["fold_size"], seed=config["seed"],
                    vocab_sizes=dial["vocab_sizes"], B_bits=dial["B_bits"], M=dial["M"], seq_len=dial["seq_len"])
    spec = config["domains"][domain]
    return dict(domain=domain, fold_size=config["fold_size"], seed=config["seed"],
                vocab_size=spec["vocab_size"], seq_len=spec["seq_len"],
                isolation_keys=spec["isolation_keys"], source_sha256=sha256_file(source_path))


def _cell_bundle_valid(directory, cell):
    tracks = ["F", *cell.get("extra_holdout_F", ())]
    files = ["train.npz", *(f"holdout_{track}_set{j}.npz" for track in tracks for j in range(3))]
    return all(valid_receipt(directory / name) for name in files)


def stage(config, sources, *, domains=None, names=None):
    cells = select_cells(study_cells(config), names=names)
    if domains:
        if set(domains) - {c["domain"] for c in cells}:
            raise ValueError("Unknown or unselected domain")
        cells = [c for c in cells if c["domain"] in domains]
    root = Path(config["data_root"])
    inventory = staged_cells(config)
    provenance_path = root / "staging_provenance.json"
    provenance = read_sealed_json(provenance_path) if provenance_path.is_file() else {}
    size = config["fold_size"]
    for domain in dict.fromkeys(c["domain"] for c in cells):
        group = [c for c in cells if c["domain"] == domain]
        if domain != "bit_dial" and domain not in sources:
            raise ValueError(f"Missing --source {domain}=FILE")
        fingerprint = _domain_fingerprint(config, domain, sources.get(domain))
        if domain in provenance and provenance[domain] != fingerprint:
            raise ValueError(f"Incompatible restaging for {domain}: source or split settings changed")
        raw = clades = folds = training = None
        pending_any = any(
            str(i) not in inventory.get(cell["name"], {}) or not _cell_bundle_valid(root / cell_directory(cell["name"], i), cell)
            for cell in group for i in config["seed_indices"]
        )
        if domain != "bit_dial" and pending_any:
            count = max(c["M"] for c in group) + 3 * size
            raw, clades = _source_rows(sources[domain], config["domains"][domain], count)
            folds = [raw.subset(range(i * size, (i + 1) * size)) for i in range(3)]
            training = raw.subset(range(3 * size, count))
        for cell in group:
            name = cell["name"]
            for i in config["seed_indices"]:
                seed = config["seed"] + i
                directory = root / cell_directory(name, i)
                if str(i) in inventory.get(name, {}) and _cell_bundle_valid(directory, cell):
                    continue
                if domain == "bit_dial":
                    v = cell["vocab_size"]
                    entries = math.ceil(max(config["bit_dial"]["B_bits"]) / math.floor(math.log2(v)))
                    d = write_global_bit_dial_bundle(
                        directory, vocab_size=v, B_bits=cell["B_bits"], M=cell["M"], fold_size=size,
                        seq_len=cell["seq_len"], context_width=math.ceil(math.log(entries, v)), seed=seed)
                else:
                    train, meta = _transform(training.prefix(cell["M"]), cell, seed, clades)
                    held = [_transform(f, cell, seed, clades)[0] for f in folds]
                    tracks = {}
                    if cell["extra_holdout_F"]:
                        tracks = dict(F_open=held, F_core=[anonymize_holdout(f) for f in held])
                    d = write_singleton_bundle(directory, train, held, extra_holdout_F=tracks, **meta)
                inventory.setdefault(name, {})[str(i)] = d
        provenance[domain] = fingerprint
    write_json_with_sha256(provenance_path, provenance)
    write_json_with_sha256(root / INDEX, inventory)
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=CROSS_DOMAIN_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--source", action="append", default=[], metavar="DOMAIN=FILE")
    parser.add_argument("--domains", nargs="+")
    parser.add_argument("--cells", nargs="+")
    args = parser.parse_args()
    config = load_config(args.study)
    if args.data_root:
        config["data_root"] = str(args.data_root)
    stage(config, dict(arg.split("=", 1) for arg in args.source), domains=args.domains, names=args.cells)


if __name__ == "__main__":
    main()
