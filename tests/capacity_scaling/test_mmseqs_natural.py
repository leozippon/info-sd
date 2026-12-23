"""Exercise natural staging, strict inputs and interruption recovery."""

import argparse
from contextlib import closing
import gzip
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sqlite3
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from scripts.capacity_scaling import stage_mmseqs_natural_benchmark as stage
from src.infosd.capacity_scaling.staging import sampled_grid
from src.infosd.capacity_scaling.study import (
    MMSEQS_CONFIG,
    SINGLETON_CONTROL,
    completes_right_edge,
    load_config,
    seed_count,
    study_cells,
)


def test_ingest_joins_clean_accessions_and_resumes(tmp_path):
    layer = tmp_path / "annotations.tsv"
    layer.write_text("A\tPF:one\nB\tOMG:bucket\nC\tCATH:2.40.50.1\nE\tPF:one\n"
                     "F\tIPR:ignored\nG\tPF:left\nH\tPF:right\n")
    chunks = tmp_path / "uniref90.fasta"
    chunks.write_text(f">UniRef90_A\n{'A' * 50}\n>UniRef90_B\n{'C' * 50}\n"
                      f">UniRef90_C BFD\n{'D' * 50}\n>UniRef90_D\n{'G' * 50}\n"
                      f">UniRef90_E\n{'X' * 50}\n>UniRef90_F\n{'C' * 50}\n"
                      f">UniRef90_G\n{'W' * 50}\n>UniRef90_H\n{'W' * 50}\n")
    curated = tmp_path / "curated.npz"
    np.savez(curated, accessions=["C", "A", "OMG:C"], sequences=["R" * 60, "A" * 50, "T" * 70])
    path = tmp_path / "01_ingest.sqlite"
    config = dict(inputs=[str(chunks), str(curated)], layer1=str(layer))
    stage.ingest(config, path, curated=True)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT family,length(tokens) FROM pool ORDER BY id").fetchall() == [
            ("PF:one", 50), ("CATH:2.40.50.1", 60),
        ]
        assert not db.execute("PRAGMA index_list(pool)").fetchall()
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
    chunks.unlink()
    stage.ingest(config, path, curated=True)


def test_curated_archive_accepts_integer_ids_and_explicit_families(tmp_path):
    source = tmp_path / "curated.npz"
    np.savez(source, seq_ids=np.arange(5), sequences=[aa * 50 for aa in "ACDFG"],
             cluster_names=["CATH:1.2.3.4", "PF:one", "OMG:bucket", "BFD", "unassigned"],
             cluster_ids=[0, 1, 2, 3, 4], cath_h=["", "", "PF:one", "", "CATH:2.3.4.5"])
    rows = list(stage.archive_rows(source, curated=True))
    assert [(ident, family) for ident, _, _, _, family in rows] == [
        ("0", "CATH:1.2.3.4"), ("1", "PF:one"), ("4", "CATH:2.3.4.5"),
    ]


def test_unsupervised_ingest_keeps_unannotated_accessions(tmp_path, monkeypatch):
    chunks = tmp_path / "chunk.fa"
    chunks.write_text("".join(f">UniRef90_{header}\n{aa * 50}\n" for header, aa in (
        ("A", "A"), ("B OMG:bucket", "C"), ("C BFD", "D"), ("D", "F"),
    )))
    forbidden = tmp_path / "forbidden.txt.gz"
    forbidden.write_bytes(gzip.compress(b"D\n"))
    monkeypatch.setattr(stage, "open_text", lambda path: gzip.open(path, "rt") if path == forbidden else path.open())
    config = dict(inputs=[str(chunks)], layer1="missing", forbidden_accs=str(forbidden))
    prepared = stage.prepare_inputs(config, tmp_path, None, curated=False)
    pool = tmp_path / "pool.sqlite"
    stage.ingest(prepared, pool, curated=False)
    with closing(sqlite3.connect(pool)) as db:
        assert db.execute("SELECT tokens,family FROM pool").fetchall() == [(b"A".translate(stage.ENCODE) * 50, None)]


def test_cluster_checkpoints_cascaded_mode(tmp_path, monkeypatch):
    def fake_run(config, tool, method, source, prefix, scratch, *args):
        assert (tool, method) == ("mmseqs", "easy-cluster")
        assert args == ("--min-seq-id", 0.3, "-c", 0.8, "--cov-mode", 0, "-s",
                        config.get("cluster_sensitivity", 5.7), "--cluster-mode", 0)
        prefix.with_name("groups_cluster.tsv").write_text("s1\ts1\ns1\ts2\n")

    monkeypatch.setattr(stage, "run", fake_run)
    monkeypatch.setattr(stage, "fasta", lambda db, path, ids: path)
    path = tmp_path / "03_cluster30.tsv"
    ids = np.arange(1, 3)
    assert stage.cluster({}, None, path, ids, 0.3, 3).tolist() == [0, 1, 1]
    path.unlink()
    assert stage.cluster({"cluster_sensitivity": 6.1}, None, path, ids, 0.3, 3).tolist() == [0, 1, 1]
    monkeypatch.setattr(stage, "run", lambda *args: pytest.fail("completed clustering repeated"))
    assert stage.cluster({}, None, path, ids, 0.3, 3).tolist() == [0, 1, 1]

@pytest.mark.parametrize(("identity", "method", "options"), [
    (0.9, "easy-linclust", ()),
    (0.5, "easy-cluster", ("-s", 5.7, "--cluster-mode", 0)),
])
def test_cluster_uses_identity_specific_method(tmp_path, monkeypatch, identity, method, options):
    def fake_run(config, tool, command, source, prefix, scratch, *args):
        assert (tool, command) == ("mmseqs", method)
        assert args == ("--min-seq-id", identity, "-c", 0.8, "--cov-mode", 0, *options)
        prefix.with_name("groups_cluster.tsv").write_text("s1\ts1\ns1\ts2\n")

    monkeypatch.setattr(stage, "run", fake_run)
    monkeypatch.setattr(stage, "fasta", lambda db, path, ids: path)
    assert stage.cluster({}, None, tmp_path / "clusters.tsv", np.array([1, 2]), identity, 3).tolist() == [0, 1, 1]


def test_records_scan_preserves_order_duplicates_and_fields():
    ids = np.arange(1, 8500, 2)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE pool (id INTEGER PRIMARY KEY, tokens BLOB, ca BLOB)")
        db.executemany("INSERT INTO pool VALUES (?, ?, ?)", (
            (i, i.to_bytes(2, "little"), bytes([i % 256])) for i in range(1, 8500)
        ))
        statements = []
        db.set_trace_callback(statements.append)
        assert list(stage.records(db, [3, 1, 3])) == [(b"\x03\x00",), (b"\x01\x00",), (b"\x03\x00",)]
        for order in (ids, np.r_[ids[::-1], ids[:2]]):
            statements.clear()
            assert list(stage.records(db, order, "tokens,ca")) == [
                (int(i).to_bytes(2, "little"), bytes([int(i) % 256])) for i in order
            ]
            assert len(statements) == 1 and "ORDER BY id" in statements[0]
        with pytest.raises(ValueError):
            list(stage.records(db, np.r_[ids, 9000]))
        with pytest.raises(ValueError, match="Missing pool"):
            list(stage.records(db, np.r_[9000, ids]))


def test_foldseek_resumes_first_batch(tmp_path, monkeypatch):
    calls = []

    def fake_run(config, tool, method, query, target, result, scratch, *args):
        calls.append(query)
        if len(calls) == 2:
            raise RuntimeError("preempted")
        result.write_text(f"s{1 if len(calls) == 1 else 2}_A s3_A 0.7 65 1e-4\n")

    monkeypatch.setattr(stage, "run", fake_run)
    monkeypatch.setattr(stage, "structures", lambda db, path, ids: path)
    args = (dict(structure_batch_size=1), None, tmp_path, np.array([1, 2]), np.array([3]))
    with pytest.raises(RuntimeError, match="preempted"):
        list(stage.search(*args, structural=True))
    assert (tmp_path / "batch_0000.tsv").exists()
    assert not (tmp_path / "batch_0001.tsv").exists()
    assert list(stage.search(*args, structural=True)) == [(1, 0.7, 1e-4), (2, 0.7, 1e-4)]
    assert len(calls) == 3


def test_structural_folds_span_quantiles_and_homolog_cap():
    parent = np.r_[0, np.repeat(np.arange(1, 25), np.arange(1, 25))]
    ids = np.arange(1, len(parent))
    rng = np.random.default_rng(5)
    folds, reserved = stage.stratified_folds(ids, parent, parent > 0, 4, rng)
    assert all(len(fold) == 4 for fold in folds)
    assert len(set(reserved)) == 12
    for fold in folds:
        assert set((parent[fold] - 1) // 6) == set(range(4))
    train, held = stage.split_homologs(ids, parent, np.arange(len(parent)), rng)
    h = np.concatenate(held)
    assert max(np.bincount(parent[h])) == 4
    assert len(np.unique(h)) == len(h)
    assert not set(h).intersection(train)
    assert all(stage.screen([(10, 29.0, 1e-5)], parent, mode="strict"))
    assert stage.screen([(1, 0.51, 1.0)], parent, mode="structure") == {1}


def test_pairwise_f_screens_before_splitting_and_refuses_too_few_components(tmp_path):
    ids = np.arange(1, 10)
    labels = np.arange(10)
    for mode, hits in (
        ("strict", "s1 s2 29 50 1e-3\ns3 s4 30 50 1\ns5 s6 29 50 0.1\n"),
        ("structure", "s2_A s3_A 0.5 50 1\ns4_A s5_A 0.49 50 1\n"),
    ):
        work = tmp_path / f"pairwise_{mode}"
        work.mkdir()
        (work / "batch_0000.tsv").write_text(hits)
    train, folds = stage.f_screen(dict(seed=1, fold_size=2), None, tmp_path, ids, labels, labels > 0, curated=False)
    assert not len(train) and (folds <= 4).sum() == 1
    with np.load(tmp_path / "04_f_screen.npz") as data:
        assert set(data["component_ids"].ravel()) == {1, 5, 6, 7, 8, 9}
    with pytest.raises(ValueError, match="Insufficient isolated"):
        stage.stratified_folds(ids, labels, labels > 0, 2, np.random.default_rng(3),
                               pairwise_edges=lambda rows: zip(rows, rows[1:]))
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    np.savez(legacy / "04_f_screen.npz", train=train, folds=folds)
    with pytest.raises(ValueError, match="Legacy F screen"):
        stage.f_screen(dict(seed=1, fold_size=2), None, legacy, ids, labels, labels > 0, curated=False)


def test_standalone_views_pair_folds_match_lengths_and_leave_grid_immutable(tmp_path):
    from src.infosd.capacity_scaling.data import load_dataset_bundle

    train, original = np.arange(1, 7), np.arange(7, 13).reshape(3, 2)
    labels = np.arange(31)
    lengths = np.where(labels % 2, 310, 320)
    lengths[original] = 170
    np.savez(tmp_path / "partition.npz", train=train, labels=labels, folds=original)
    prior = [tmp_path / f"holdout_F_set{i}.npz" for i in range(3)]
    with closing(sqlite3.connect(tmp_path / "01_ingest.sqlite")) as db:
        db.execute("CREATE TABLE pool(id INTEGER PRIMARY KEY, tokens BLOB, ca BLOB)")
        db.executemany("INSERT INTO pool VALUES (?, ?, ?)", (
            (i, bytes([i // 20, i % 20]) + bytes(lengths[i] - 2), b"ca") for i in range(1, 31)
        ))
        db.commit()
        stage.archive(tmp_path / "train.npz", db, train, labels, lengths)
        for path, ids in zip(prior, original):
            stage.archive(path, db, ids, labels, lengths)
    config = dict(data_root=str(tmp_path), seed=1, fold_size=2)
    with closing(sqlite3.connect(tmp_path / "01_ingest.sqlite")) as db:
        db.execute("UPDATE pool SET ca = NULL WHERE id = 1")
        db.commit()
        with pytest.raises(ValueError, match="Missing coordinates"):
            stage.stage_standalone_f_splits(config)
        assert not (tmp_path / "standalone_F/splits.json").exists()
        db.execute("UPDATE pool SET ca = ? WHERE id = 1", (b"ca",))
        db.commit()
    before = {p: sha256(p.read_bytes()).digest() for p in tmp_path.iterdir() if p.is_file()}
    output = tmp_path / "standalone_F"
    for name, hits in (
        ("train_to_f_strict", "s1 s13 30 50 1\n"),
        ("train_to_f_structure", "s2_A s14_A 0.5 50 1\n"),
        ("pairwise_strict", "s7 s9 35 50 1\n"),
        ("pairwise_structure", "s9_A s11_A 0.6 50 1\n"),
    ):
        work = output / name
        work.mkdir(parents=True)
        (work / "batch_0000.tsv").write_text(hits)
    meta = stage.stage_standalone_f_splits(config)
    assert meta == stage.stage_standalone_f_splits(config)
    assert meta["mean_lengths"]["F_len_matched"] == [315] * 3
    assert before == {p: sha256(p.read_bytes()).digest() for p in before}
    extras = {key: [output / f"holdout_{key}_set{i}.npz" for i in range(3)] for key in meta["tracks"]}
    bundle = load_dataset_bundle(tmp_path / "train.npz", holdout_F_paths=prior, extra_holdout_F_paths=extras,
                                 min_holdout_sequences=2, min_extra_holdout_sequences=2)
    for key, folds in bundle.extra_holdout_F.items():
        ids = set(np.concatenate([fold.seq_ids for fold in folds]).astype(int))
        assert ids.isdisjoint({13, 14}) and len(ids & {7, 9, 11}) <= 1
        if key == "F_len_matched":
            assert all(sorted(fold.lengths.tolist()) == [310, 320] for fold in folds)
    with pytest.raises(ValueError, match="length distribution"):
        stage.length_matched_folds(original.ravel(), lengths[train], 2, np.random.default_rng(), lengths=lengths)


@pytest.mark.parametrize(("study", "fingerprints"), [
    ("mmseqs_natural", (
        "ce199a730d96f4917a2f0df5d0526f6f6d3c1420a345813823223ec28519b76c",
        "c16fc468d923135a48cc814d7857c39e27e76447a9ade733743151afd219c76a",
        "a5759e1d602c84c654ce771321e3da0aefbdddcd90b362123feb99a3c51c9053",
    )),
    ("cath_pfam_benchmark", (
        "4636f102eab9b2f210705022d3c0ccb61e43ed248135bceec467d42f5ebf9ecd",
        "f9fd5e3a87eba679b862db43e23113fc58cfe66820a7b53dea44474e5933534c",
        "ee8b1b909d5f42254cde98be56d2765040c238cc201753da45a4cb5297b2a8a3",
    )),
])
def test_rectangular_grid_preserves_staged_draws(study, fingerprints):
    config = load_config(MMSEQS_CONFIG.with_name(f"{study}_study.json"))
    if "blind" in config:
        config["blind"]["D_cal"] = 4096
        config["blind"]["sequence_random_budgets"] = [16_000, 32_000, 64_000]
    cells = list(study_cells(config))
    grid = [c for c in cells if c["role"] == "calibration"]
    blind = [c for c in cells if c["role"] == "blind"]
    assert config["grid"]["depth_widths"] == [512, 1024, 2048]
    assert config["grid"]["staging_depth_widths"] == [64, 256]
    if study == "mmseqs_natural":
        assert len(grid) == 244 and len(blind) == 11
        triangle = [c for c in grid if c.get("shallow_wide")]
        assert len(triangle) == 19
        assert all(c["waves"] == c["breadth"] == ["shallow_wide_triangle"] and not c["depth"] for c in triangle)
        assert config["grid"]["staging_depths"] == [1, 4, 8, 16, 32, 64, 128, 256, 512]
        grid = [c for c in grid if c["M"] in (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
                and c["n"] in config["grid"]["staging_depths"]]
    assert len(grid) == 81
    # Reproduce the recorded eligibility cutoffs. Only 48 families qualify at n=1024,
    # so deleting the two deepest levels preserves the M=64 and M=256 anchors at 512 and 256.
    sizes = np.repeat([2048, 1024, 512, 256, 128, 32], np.diff([0, 9, 48, 238, 700, 2035, 2200]))
    families = dict(enumerate(np.split(np.arange(sizes.sum()), sizes.cumsum()[:-1])))
    lengths = np.full(sizes.sum(), 64)
    # Hash every available pre-expansion draw, including all 11 blind targets.
    if study == "cath_pfam_benchmark":
        grid = [c for c in grid if c["M"] in (64, 256) or c["n"] in (32, 128, 512)]
    for seed, expected in enumerate(fingerprints):
        existing = list(sampled_grid(config, grid, families, seed))
        existing.extend(stage.blind_draws(config, blind, families, lengths, seed))
        assert len(existing) == (84 if study == "mmseqs_natural" else 34)
        digest = sha256()
        for cell, ids in existing:
            digest.update(cell["name"].encode())
            digest.update(ids.astype("<i8", copy=False).tobytes())
        assert digest.hexdigest() == expected


def test_mmseqs_midpoint_does_not_move_reachable_family_prefix():
    config = load_config(MMSEQS_CONFIG)
    # Exactly 256 families reach 384, but the original M=256 cohort sampled all 512 at n=256.
    families = {k: np.arange(k * 512, k * 512 + (512 if k < 64 else 384 if k < 256 else 256))
                for k in range(512)}
    cells = [c for c in study_cells(config) if c.get("M") == 256 and c["n"] in (256, 384)]
    original, midpoint = [ids // 512 for _, ids in sampled_grid(config, cells, families, 0, unstageable_cells={})]
    assert set(original[:64 * 256]) == set(range(64))
    assert max(original) >= 256
    assert set(midpoint) == set(range(256))


def test_singletons_extend_only_n1_without_a_token_floor():
    config = load_config(MMSEQS_CONFIG)
    cells = list(study_cells(config))
    controls = [c for c in cells if c["role"] == SINGLETON_CONTROL]
    config.pop(SINGLETON_CONTROL)
    assert [c for c in cells if c["role"] != SINGLETON_CONTROL] == list(study_cells(config))
    assert SINGLETON_CONTROL in stage.WAVES
    assert controls == [
        dict(name=f"mmseqs_natural_M{m}_n1", M=m, n=1, breadth=[], depth=[], waves=[SINGLETON_CONTROL],
             role=SINGLETON_CONTROL, max_rung="p36p6m", selection_tier="F",
             extended_max_rung="p107m" if m >= 65536 else None)
        for m in (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)
    ]
    first = controls[0]
    inventory = {first["name"]: {"0": 850_000}}
    assert seed_count(first, 850_000) == seed_count(first, 850_000, turning=True) == 3
    assert stage.can_stage(first, inventory, 1_000_000)
    assert not stage.can_stage(first, {stage.UNSTAGEABLE: {first["name"]: {}}}, 1_000_000)
    assert seed_count(dict(first, role="calibration"), 850_000) == 0
    assert not stage.can_stage(dict(first, role="calibration"), inventory, 1_000_000)


@pytest.mark.parametrize(("widths", "extended"), [
    ([4096, 4096], []), ([0], []), ([True], []), ([4096.0], []), ([2048], []), ([4096], [8192]),
])
def test_invalid_singleton_widths(widths, extended):
    config = load_config(MMSEQS_CONFIG)
    config[SINGLETON_CONTROL] = dict(widths=widths, extended_widths=extended)
    with pytest.raises(ValueError, match="widths"):
        list(study_cells(config))


def test_singleton_cluster_and_sequence_prefixes_survive_skips_and_width_changes():
    config = load_config(MMSEQS_CONFIG)
    cells = [dict(name=f"M{m}", M=m) for m in (4, 8, 16, 32)]
    families = {k: np.arange(10 * k, 10 * k + k % 7 + 1) for k in reversed(range(20))}
    for seed in stage.SEED_INDICES:
        missing = {}
        draws = list(stage.singleton_draws(config, cells, families, seed, unstageable_cells=missing))
        assert missing == {"M32": {"available_families": 20, "required": 32}}
        assert [cell for cell, _ in draws] == cells[:-1]
        order = np.random.default_rng([config["seed"], seed, 67]).permutation(sorted(families))
        rng = np.random.default_rng([config["seed"], seed, 68])
        expected = np.array([rng.choice(families[k]) for k in order])
        for cell, ids in draws:
            np.testing.assert_array_equal(ids, expected[:cell["M"]])
            np.testing.assert_array_equal(ids // 10, order[:cell["M"]])
        changed = [cells[2], dict(name="M6", M=6), cells[0]]
        resumed = list(stage.singleton_draws(config, changed, families, seed, skip={"M4"}))
        assert [cell["M"] for cell, _ in resumed] == [16, 6]
        for cell, ids in resumed:
            np.testing.assert_array_equal(ids, expected[:cell["M"]])


def test_singleton_preflight_uses_unpaired_clusters_and_checks_all_seeds(tmp_path, monkeypatch):
    config = dict(load_config(MMSEQS_CONFIG), data_root=str(tmp_path))
    config.pop("singleton_ar_reference")
    config[SINGLETON_CONTROL] = dict(widths=[9, 10])
    controls = [c for c in study_cells(config) if c["role"] == SINGLETON_CONTROL]
    labels = np.r_[np.arange(10), np.tile(np.arange(8), 3)]
    held = np.arange(10, 34).reshape(3, 8)
    pool = (None, labels, None, None, None)

    def splits(config, db, root, pool, seed_idx):
        return np.arange(9 if seed_idx == 2 else 10), held, None

    monkeypatch.setattr(stage, "sequence_splits", splits)
    plans = stage.plan_grid(config, None, tmp_path, None, pool, controls, {}, 1_000_000)
    for draws in plans.values():
        (cell, ids), = draws
        assert cell == controls[0] and len(set(labels[ids])) == 9 and max(ids) < 10
    assert stage.staged_cells(config) == {
        stage.UNSTAGEABLE: {controls[1]["name"]: {"available_families": 9, "required": 10}},
    }


def test_cath_retired_depths_still_anchor_the_original_prefix():
    config = load_config(MMSEQS_CONFIG.with_name("cath_pfam_benchmark_study.json"))
    families = {k: np.arange(k * 2048, k * 2048 + (2048 if k < 64 else 1024)) for k in range(256)}
    cell = next(c for c in study_cells(config) if c["M"] == 64 and c["n"] == 32)
    _, ids = next(sampled_grid(config, [cell], families, 0, unstageable_cells={}))
    assert set(ids // 2048) == set(range(64))


def test_sequence_draws_use_individual_rows_and_close_exact_budgets():
    config = load_config(MMSEQS_CONFIG)
    cells = [c for c in study_cells(config) if c.get("mode") == "sequence_random"]
    assert [(c["name"], c["budget"]) for c in cells] == [
        (f"blind_natural_seq_{m}m", m * 1_000_000) for m in (16, 32, 64)
    ]
    families = {k: rows for k, rows in enumerate(np.arange(400_000).reshape(400, -1))}
    lengths = np.random.default_rng(1).integers(50, 385, 400_000, dtype=np.int32)
    order = np.random.default_rng([config["seed"], 0, 59]).permutation(len(lengths))
    draws = list(stage.blind_draws(config, cells, families, lengths, 0))
    assert [c for c, _ in draws] == cells
    for cell, ids in draws:
        assert cell["role"] == "blind" and cell["waves"] == ["blind"]
        assert seed_count(cell, cell["budget"]) == 3 and not completes_right_edge(cell)
        assert len(np.unique(ids)) == len(ids) and lengths[ids].sum() == cell["budget"]
        stop = np.searchsorted(lengths[order].cumsum(), cell["budget"] - 8192, side="right")
        np.testing.assert_array_equal(ids[:stop], order[:stop])
    with pytest.raises(ValueError, match="Insufficient sequence residues"):
        list(stage.blind_draws(config, cells, {0: families[0]}, lengths, 0))


def test_short_sequence_draw_preserves_shuffled_prefix_across_family_orders():
    cell = dict(name="short", mode="sequence_random", budget=16_384)
    lengths = np.full(2048, 16)
    families = {0: np.arange(1024), 1: np.arange(1024, 2048)}
    _, ids = next(stage.blind_draws(dict(seed=41), [cell], families, lengths, 2))
    _, reordered = next(stage.blind_draws(dict(seed=41), [cell], dict(reversed(families.items())), lengths, 2))
    np.testing.assert_array_equal(ids, reordered)
    order = np.random.default_rng([41, 2, 59]).permutation(len(lengths))
    np.testing.assert_array_equal(ids[:512], order[:512])
    assert lengths[ids].sum() == cell["budget"]


def test_seeded_grid_preserves_geometry_and_nested_depth():
    cfg = load_config()
    cfg["grid"].update(depth_widths=[2], depth={"coarse_anchor": [1, 4, 16], "fine_fill": [2, 3]},
                       breadth_depths=[2, 4], breadth={"coarse_anchor": [2, 10], "fine_fill": []})
    families = {k: np.arange(k * 10, k * 10 + 8) for k in range(10)}
    cells = [
        dict(name=f"cell_{n}", M=2, n=n, depth=["coarse_anchor"], breadth=[])
        for n in (2, 4)
    ]
    one = [rows for _, rows in sampled_grid(cfg, cells, families, 0)]
    two = [rows for _, rows in sampled_grid(cfg, cells, families, 1)]
    assert set(one[0]) < set(one[1])
    assert len(one[1]) == 8
    assert not np.array_equal(one[1], two[1])
    assert np.array_equal(one[0], next(iter(sampled_grid(cfg, cells, families, 0)))[1])
    with pytest.raises(ValueError, match="full sweep"):
        list(sampled_grid(cfg, cells, dict(list(families.items())[1:]), 0))
    with pytest.raises(ValueError, match="four eligible depth rungs"):
        list(sampled_grid(cfg, cells, {k: rows[:3] for k, rows in families.items()}, 0))
    unavailable = {}
    assert not list(sampled_grid(cfg, cells, {0: families[0]}, 0, unstageable_cells=unavailable))
    assert unavailable == {c["name"]: {"available_families": 1, "required": 2} for c in cells}


def test_deeper_narrow_cohort_stays_paired_when_wide_cell_is_unreachable():
    cfg = dict(seed=2, grid=dict(depth_widths=[2, 4], depth=dict(coarse_anchor=[1, 4, 8], fine_fill=[2, 3]),
                               breadth_depths=[4, 8], breadth=dict(coarse_anchor=[2, 4, 6], fine_fill=[])))
    families = {k: np.arange(10 * k, 10 * k + (8 if k < 2 else 4)) for k in range(6)}
    cells = [
        dict(name=f"M{m}_n{n}", M=m, n=n, breadth=True, depth=m != 6)
        for m, n in ((2, 4), (2, 8), (4, 8), (6, 4), (6, 8))
    ]
    excluded = {}
    draws = {cell["name"]: rows for cell, rows in
             sampled_grid(cfg, cells, families, 0, unstageable_cells=excluded)}
    assert set(draws["M2_n4"]) < set(draws["M2_n8"])
    assert len(draws["M6_n4"]) == 24
    assert excluded == {"M4_n8": {"available_families": 2, "required": 4},
                        "M6_n8": {"available_families": 2, "required": 6}}


def test_blind_residue_draws_are_exact_nested_and_use_whole_clusters():
    families = {k: np.arange(120 * k, 120 * k + (120 if k % 2 == 0 else 3)) for k in range(100)}
    lengths = np.full(12000, 64)
    cells = [
        dict(name="blind_small", budget=64 * 123),
        dict(name="blind_larger", budget=64 * 384),
        dict(name="blind_larger_capped64", budget=64 * 384, cap=64),
    ]
    draws = {cell["name"]: ids for cell, ids in stage.blind_draws(dict(seed=1), cells, families, lengths, 0)}
    assert set(draws["blind_small"]) < set(draws["blind_larger"])
    for cell in cells:
        ids = draws[cell["name"]]
        assert lengths[ids].sum() == cell["budget"]
        for k in np.unique(ids // 120):
            assert sum(ids // 120 == k) == min(len(families[k]), cell.get("cap", 120))
    with pytest.raises(ValueError, match="exact"):
        list(stage.blind_draws(dict(seed=1), [dict(cells[0], budget=7777)], families, lengths, 0))

def test_pruning_preserves_parent_membership_and_resume():
    families = {k: np.arange(k * 100, k * 100 + n) for k, n in enumerate([90, 10] * 10)}
    lengths = np.full(2000, 64)
    source = dict(name="source", budget=64 * 300)
    child = dict(name="pruned", pruned_from="source", prune_cap=64)
    cells = [child, source, dict(name="larger", budget=64 * 500)]

    def draw(skip=()):
        return {c["name"]: ids for c, ids in stage.blind_draws(dict(seed=41), cells, families, lengths, 0, skip=skip)}

    full = draw()
    pruned = full["pruned"]
    assert set(pruned) < set(full["source"])
    assert np.array_equal(np.bincount(pruned // 100), np.minimum(64, np.bincount(full["source"] // 100)))
    assert np.array_equal(draw(skip={"source"})["pruned"], pruned)
    with pytest.raises(ValueError, match="source"):
        list(stage.blind_draws(dict(seed=41), [child], families, lengths, 0))


def test_natural_floor_checks_all_seeds_before_publishing_and_remembers_exclusions(tmp_path, monkeypatch):
    config = dict(load_config(MMSEQS_CONFIG), data_root=str(tmp_path), fold_size=8)
    config.pop("blind")
    config.pop(SINGLETON_CONTROL)
    config.pop("shallow_wide_triangle")
    config["grid"] = dict(breadth_depths=[1], depth_widths=[8],
                          breadth=dict(coarse_anchor=[1, 8, 9], fine_fill=[]),
                          depth=dict(coarse_anchor=[1], fine_fill=[]))
    # M=1 cannot reach 408 tokens even at maximum length. M=8 fails only on the final seed.
    labels = np.tile(np.arange(8), 8)
    lengths = np.full(len(labels), 51)
    lengths[8:16] = 50
    held = np.arange(16, 40).reshape(3, 8)
    folds = np.arange(40, 64).reshape(3, 8)
    pool = (None, labels, None, folds, None)

    def splits(config, db, root, pool, seed_idx):
        return np.arange(8) + (8 if seed_idx == 2 else 0), held, folds

    monkeypatch.setattr(stage, "sequence_splits", splits)
    cells = list(study_cells(config))
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE pool (id INTEGER PRIMARY KEY, tokens BLOB)")
        db.executemany("INSERT INTO pool VALUES (?, ?)", ((i, bytes(int(n))) for i, n in enumerate(lengths)))
        inventory = stage.materialize(config, db, tmp_path, lengths, pool, cells, min_tokens=408)
        name = "mmseqs_natural_M8_n1"
        assert inventory == {
            stage.BELOW_FLOOR: {name: 400},
            stage.UNSTAGEABLE: {"mmseqs_natural_M9_n1": {"available_families": 8, "required": 9}},
        }
        assert not list(tmp_path.rglob("*.npz"))
        # No ingest or sequence splitting is needed to decide that the same wave is done.
        assert stage.stage(config, min_tokens=408) == inventory
        assert not (tmp_path / "01_ingest.sqlite").exists()
        inventory = stage.materialize(config, db, tmp_path, lengths, pool, cells, min_tokens=400)
    assert inventory[name] == {"0": 408, "1": 408, "2": 400}
    assert stage.BELOW_FLOOR not in inventory
    assert stage.stage(config, min_tokens=400) == inventory


def test_stage_writes_three_usable_seeded_grids(tmp_path, monkeypatch):
    from src.infosd.capacity_scaling.data import load_dataset_bundle

    config = load_config(MMSEQS_CONFIG)
    config.pop(SINGLETON_CONTROL)
    config.pop("shallow_wide_triangle")
    config.pop("singleton_ar_reference")
    config["blind"] = dict(D_cal=450, multipliers=[8])
    config.pop("chunk_source")
    for shield in ("strict_30", "homolog_50", "foldseek_shield"):
        config.pop(shield)
    config.update(seed=9213, fold_size=8, data_root=str(tmp_path / "staged"), threads=1)
    config["grid"] = dict(breadth_depths=[4], depth_widths=[8],
                          breadth=dict(coarse_anchor=[8], fine_fill=[]),
                          depth=dict(coarse_anchor=[1, 4, 8], fine_fill=[2, 3]))
    count = 400
    rows = np.zeros((count, 50), dtype=np.uint8)
    index = np.arange(count)
    rows[:, 0], rows[:, 1] = index % 20, index // 20
    source = tmp_path / "clean.npz"
    accessions = np.asarray([f"A{i}" for i in index])
    np.savez(source, source_tag="afdb", accessions=accessions, tokens_flat=rows.ravel(),
             offsets=np.arange(count + 1) * 50,
             ca_coords_flat=np.tile(np.arange(50)[:, None] * np.array([[3.8, 0, 0]]), (count, 1)),
             struct_3di_flat=np.zeros(count * 50, dtype=np.uint8))
    layer = tmp_path / "layer1.tsv"
    layer.write_text("".join(f"{a}\tPF:family_{i // 10}\n" for i, a in enumerate(accessions)))
    config.update(inputs=[str(source)], layer1=str(layer))
    calls = []

    def fake_run(config, tool, method, *args):
        calls.append((tool, method))
        if method in ("easy-cluster", "easy-linclust"):
            fasta, prefix, _, _, identity, *_ = args
            ids = [stage.identifier(h) for h, _ in stage.fasta_records(fasta)]
            lines = [f"s{i if identity != 0.3 else ((i - 1) // 10) * 10 + 1}\ts{i}\n" for i in ids]
            prefix.with_name("groups_cluster.tsv").write_text("".join(lines))
        else:
            args[2].write_text("")

    monkeypatch.setattr(stage, "run", fake_run)
    inventory = stage.stage(config)
    root = tmp_path / "staged"
    assert set(inventory) == {"blind_natural_8x"}
    assert not list(root.glob("seed_*/mmseqs_natural_*"))
    inventory = stage.stage(config, min_tokens=0)
    assert inventory["unstageable_cells"] == {"mmseqs_natural_M8_n8": {"available_families": 0, "required": 8}}
    assert inventory["mmseqs_natural_M8_n4"] == dict.fromkeys(("0", "1", "2"), 8 * 4 * 50)
    timestamps = {p: p.stat().st_mtime_ns for p in root.rglob("*.npz")}
    # Adding a sequence draw to an already published grid must leave all ready cells alone.
    inventory["unstageable_cells"]["mmseqs_natural_M64_n1024"] = {"available_families": 0, "required": 64}
    stage.write_json(root / stage.INDEX, inventory)
    config["blind"]["sequence_random_budgets"] = [4000]
    publish = stage.publish_cell
    published = []

    def record_publication(config, cell, seed, inventory, d):
        published.append((cell.get("mode"), seed, d))
        publish(config, cell, seed, inventory, d)

    monkeypatch.setattr(stage, "publish_cell", record_publication)
    inventory = stage.stage(config)
    assert published == [("sequence_random", i, 4000) for i in range(3)]
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in timestamps.items())
    assert set(inventory["unstageable_cells"]) == {"mmseqs_natural_M8_n8"}
    # Extend the same locked root. Preserve every old archive and checksum byte for byte.
    paths = [root / "staging_inputs.json", *root.rglob("*.npz"), *root.rglob("*.npz.sha256")]
    before = {p: (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest()) for p in paths}
    config[SINGLETON_CONTROL] = dict(widths=[12, 16, 17])
    published.clear()
    inventory = stage.stage(config, wave=SINGLETON_CONTROL)
    assert published == [(None, i, m * 50) for i in range(3) for m in (12, 16)]
    assert inventory[stage.UNSTAGEABLE]["mmseqs_natural_M17_n1"] == {"available_families": 16, "required": 17}
    assert before == {p: (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest()) for p in paths}
    for seed in range(3):
        folder = root / f"seed_{seed}"
        with (np.load(folder / "mmseqs_natural_M12_n1/train.npz") as small,
              np.load(folder / "mmseqs_natural_M16_n1/train.npz") as large):
            assert len(np.unique(large["cluster_ids"])) == 16
            np.testing.assert_array_equal(small["seq_ids"], large["seq_ids"][:12])
    config["shallow_wide_triangle"] = {"4": [12]}
    inventory = stage.stage(config, wave="shallow_wide_triangle", min_tokens=0)
    assert inventory["mmseqs_natural_M12_n4"] == dict.fromkeys(("0", "1", "2"), 12 * 4 * 50)
    assert before == {p: (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest()) for p in paths}
    for seed in range(3):
        folder = root / f"seed_{seed}"
        with (np.load(folder / "mmseqs_natural_M8_n4/train.npz") as anchor,
              np.load(folder / "mmseqs_natural_M12_n4/train.npz") as expanded):
            np.testing.assert_array_equal(anchor["seq_ids"], expanded["seq_ids"][:32])
    for name, sizes in inventory.items():
        if name == "unstageable_cells":
            continue
        assert set(sizes) == {"0", "1", "2"}
        seen = []
        for seed in range(3):
            folder = root / f"seed_{seed}" / name
            assert all((folder / f"holdout_F_set{i}.npz").samefile(folder.parent / f"holdout_F_set{i}.npz")
                       for i in range(3))
            bundle = load_dataset_bundle(folder / "train.npz",
                                         [folder / f"holdout_H_set{i}.npz" for i in range(3)],
                                         [folder / f"holdout_F_set{i}.npz" for i in range(3)],
                                         min_holdout_sequences=4, min_homolog_sequences=8)
            assert bundle.train.total_tokens == sizes[str(seed)]
            assert len(np.unique(np.concatenate([s.component_ids for s in bundle.holdout_F]))) == 24
            seen.append(tuple(bundle.train.seq_ids))
        assert len(set(seen)) == 3
    checkpoints = ("01_ingest.sqlite", "02_cluster90.tsv", "03_cluster30.tsv", "04_f_screen.npz",
                   "05_subcluster50.tsv", "06_splits_ready.json")
    assert all((root / name).is_file() for name in checkpoints)
    n_calls = len(calls)
    monkeypatch.setattr(stage, "pool_metadata", lambda db: pytest.fail("ready grid reopened"))
    assert stage.stage(config) == inventory
    assert len(calls) == n_calls

def test_linked_holdout_repairs_interrupted_sidecar_publish(tmp_path):
    from src.infosd.capacity_scaling.staging import linked_archive, write_archive
    from src.infosd.capacity_scaling.trainer import valid_receipt

    source = tmp_path / "parent.npz"
    target = tmp_path / "child.npz"
    write_archive(source, np.zeros(50, np.uint8), np.array([50]), np.array([1]))
    target.hardlink_to(source)
    assert not valid_receipt(target)
    linked_archive(source, target)
    assert valid_receipt(target)


def test_selected_rclone_chunks_and_scoped_proxy(tmp_path, monkeypatch):
    parser = argparse.ArgumentParser()
    stage.add_natural_arguments(parser)
    proxy = "http://example.invalid:1234"
    args = parser.parse_args(["--uniref90-chunks", "22:23", "--max-sequences", "25", "--proxy", proxy])
    calls = []

    def run(command, *, check, env):
        assert check
        calls.append((command[2], env))
        Path(command[-1]).write_bytes(b"downloaded")

    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.setattr(stage.subprocess, "run", run)
    config = dict(inputs=[], layer1="layer1_clean_acc_fam.tsv.gz", uniref90_chunks="chunk_{chunk:04d}.gz",
                  uniref90_chunk_indices=[26, 30])
    prepared = stage.prepare_inputs(stage.natural_options(config, args), tmp_path, "zos:chunks", proxy=args.proxy)
    assert [Path(p).name for p in prepared["inputs"]] == ["chunk_0022.gz", "chunk_0023.gz"]
    assert [location for location, _ in calls] == [
        "zos:chunks/chunk_0022.gz", "zos:chunks/chunk_0023.gz", "zos:chunks/layer1_clean_acc_fam.tsv.gz",
    ]
    assert all(env["HTTPS_PROXY"] == proxy for _, env in calls)
    assert "HTTPS_PROXY" not in stage.os.environ
    assert prepared["max_sequences"] == 25
    curated = stage.prepare_inputs(dict(config, inputs=["zos:curated.npz"]), tmp_path, "zos:chunks")
    assert Path(curated["inputs"][0]).name == "curated.npz"
    assert [location for location, _ in calls[3:]] == [
        "zos:curated.npz", "zos:chunks/chunk_0026.gz", "zos:chunks/chunk_0030.gz",
    ]
    assert all(env is None for _, env in calls[3:])


def test_ingest_streams_compressed_fasta_and_honors_cap(tmp_path, monkeypatch):
    decoder = MagicMock()
    decoder.__enter__.return_value = decoder
    decoder.stdout = StringIO(f">UniRef90_A\n{'A' * 50}\n>UniRef90_B\n{'C' * 50}\n")
    decoder.poll.return_value = None
    popen = MagicMock(return_value=decoder)
    monkeypatch.setattr(stage.shutil, "which", lambda _: "/tools/pigz")
    monkeypatch.setattr(stage.subprocess, "Popen", popen)
    fasta = tmp_path / "chunk.fa.gz"
    layer1 = tmp_path / "layer.tsv"
    layer1.write_text("A\tPF:first\nB\tPF:second\n")
    pool = tmp_path / "pool.sqlite"
    stage.ingest(dict(inputs=[str(fasta)], layer1=str(layer1), max_sequences=1), pool, curated=True)
    assert popen.call_args.args[0] == ["/tools/pigz", "-dc", "--", str(fasta)]
    decoder.terminate.assert_called_once()
    with closing(sqlite3.connect(pool)) as db:
        assert db.execute("SELECT family FROM pool").fetchall() == [("PF:first",)]

    decoder.stdout = StringIO(f">UniRef90_A\n{'A' * 50}\n")
    decoder.wait.return_value = decoder.returncode = 1
    failed = tmp_path / "failed.sqlite"
    with pytest.raises(subprocess.CalledProcessError):
        stage.ingest(dict(inputs=[str(fasta)], layer1=str(layer1), max_sequences=1), failed, curated=True)
    assert not failed.exists()


def test_ingest_skips_forbidden_subdirectories_and_preserves_structure(tmp_path, caplog, monkeypatch):
    root = tmp_path / "struct3d_shards"
    (root / "foldseek_bfmd").mkdir(parents=True)
    clean = root / "foldseek_cath50"
    clean.mkdir()
    coords = np.ones((50, 4, 3), dtype=np.float16)

    def read_shard(path):
        assert path == clean
        return SimpleNamespace(
            manifest={"source_tag": "cath"}, offsets=[0, 50], tokens=np.zeros(50, dtype=np.uint8),
            coords_ncaco=coords, coord_mask=np.ones(50), z1_3di=np.zeros(50, dtype=np.uint8),
        )

    monkeypatch.setattr(stage, "Struct3DMegacorpusShard", read_shard)
    layer = tmp_path / "layer.tsv"
    layer.write_text("A\tPF:one\n")
    fasta = tmp_path / "chunk.fa"
    fasta.write_text(f">UniRef90_A\n{'A' * 50}\n>UniRef90_A OMG:bad\n{'C' * 50}\n")
    pool = tmp_path / "pool.sqlite"
    stage.ingest(dict(inputs=[str(fasta), str(root)], layer1=str(layer)), pool, curated=False)
    assert "Skipped 1 forbidden shard directories" in caplog.text
    with closing(sqlite3.connect(pool)) as db:
        assert db.execute("SELECT family, length(ca) FROM pool").fetchall() == [(None, 300)]
