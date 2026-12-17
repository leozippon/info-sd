"""CPU fixtures for sequence ingestion, search boundaries and paired MLM slices."""

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from scripts.capacity_scaling import stage_mmseqs_natural_benchmark as stage
from scripts.capacity_scaling.build_p0_manifest import build_manifest, load_config
from src.infosd.capacity_scaling.data import load_archive, load_dataset_bundle
from src.infosd.core.io import write_json_with_sha256


def test_dedup_and_structure_upgrade(tmp_path, monkeypatch):
    rows = np.random.default_rng(10).integers(0, 20, (4, 60), dtype=np.uint8)
    rows[-1, 5] = 20
    source = tmp_path / "seq.npz"
    np.savez(source, tokens=rows)
    root = tmp_path / "struct3d_shards"
    (root / "chains").mkdir(parents=True)

    class Shard:
        tokens = rows[0]
        offsets = [0, 60]
        coords_ncaco = np.ones((60, 4, 3), np.float16)
        coord_mask = np.ones(60)
        z1_3di = np.full(60, 3, np.uint8)

    monkeypatch.setattr(stage, "Struct3DMegacorpusShard", lambda path: Shard())
    db = sqlite3.connect(":memory:")
    lengths, structured, audit = stage.ingest(db, [source, root])
    assert audit["exact_unique"] == 3 and np.flatnonzero(structured).tolist() == [1]
    ids = np.array([1, 2])
    stage.archive(tmp_path, "paired", db, ids, lengths, lengths, structured)
    with np.load(tmp_path / "paired.npz") as data:
        assert data["coord_mask_flat"].sum() == 60
        assert np.all(data["ca_coords_flat"][:60] == 1)
        assert np.all(data["struct_3di_flat"][:60] == 3)
        assert np.all(data["struct_3di_flat"][60:] == 20)


def test_structural_search_clamps_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "structures", lambda db, root, ids: root)

    def fake_run(config, tool, action, source, target, output, *args):
        assert tool == "foldseek" and action == "easy-search"
        output.write_text("s1_A s2_A 1.004 60 0.0\ns1_A s2_A -0.001 60 inf\n")

    monkeypatch.setattr(stage, "run", fake_run)
    assert list(stage.search({}, None, tmp_path, [1], [2], structural=True)) == [
        (1, 1.0, 60, 0.0),
        (1, 0.0, 60, float("inf")),
    ]


def test_partition_and_staging(tmp_path, monkeypatch):
    # Three singleton F parents, three leaking parents, then 32 eligible ones.
    config = load_config(stage.MMSEQS_CONFIG)
    config.update(
        fold_size=1, threads=2, data_root=str(tmp_path / "data"), output_root=str(tmp_path / "results")
    )
    config["natural"] = dict(breadth={"4": [4, 8, 40, 64]}, depth={"8": [1, 2, 4, 8, 64]}, large=[])
    width = 72
    first = 4 + 3 * width
    second = first + width
    tokens = np.random.default_rng(41).integers(0, 20, (3 + 35 * width + 1, 64), dtype=np.uint8)
    source = tmp_path / "pool.npz"
    np.savez(source, tokens_flat=tokens.ravel(), offsets=np.arange(len(tokens) + 1) * 64)
    db = sqlite3.connect(":memory:")
    lengths, structured, audit = stage.ingest(db, [source])
    structured[1:4] = True
    structured[4 + 2 * width] = True
    for i in np.flatnonzero(structured):
        db.execute(
            "UPDATE pool SET ca=?,z=? WHERE id=?", (np.ones((64, 3), np.float16).tobytes(), bytes(64), int(i))
        )

    cluster_thresholds = []

    def fake_run(config, tool, action, source, target, output, *args):
        if action == "easy-linclust":
            threshold = args[args.index("--min-seq-id") + 1]
            cluster_thresholds.append(threshold)
            assert args[-4:] == ("-c", 0.8, "--cov-mode", 0)
            ids = [int(line[2:]) for line in source.read_text().splitlines() if line.startswith(">")]
            with Path(f"{target}_cluster.tsv").open("w") as stream:
                for i in ids:
                    rep = i
                    if threshold == 0.9 and i == len(tokens):
                        rep = 1
                    if threshold == 0.3 and i > 3:
                        rep = i - (i - 4) % width
                    if threshold == 0.5 and (i - 4) % width == 1:
                        rep = i - 1
                    if threshold == 0.5 and i in (first + 3, first + 4):
                        rep = second
                    stream.write(f"s{rep}\ts{i}\n")
            return
        assert action == "easy-search"
        if tool == "foldseek":
            assert args[args.index("--alignment-type") + 1] == 1
            output.write_text(f"s{4 + 2 * width}_A s1_A 0.50 60 0.001\n")
        elif ">s1\n" in target.read_text():
            assert "-s" in args and 7.5 in args and 1000 in args
            output.write_text(f"s5 s1 30 55 0.01\ns{5 + width} s2 20 55 0.001\ns{first} s3 29.99 55 0.002\n")
        else:
            assert f">s{first}\n" in source.read_text()
            output.write_text(
                f"s{first} s{first + 2} 50 50 0.01\ns{first + 1} s{first + 2} 49.99 50 0.01\n"
            )

    split_homologs = stage.split_homologs

    def check_refinement(ids, labels, subclusters):
        np.testing.assert_array_equal(labels[subclusters[ids]], labels[ids])
        assert subclusters[[first + 3, first + 4, second, second + 1]].tolist() == [
            first + 3, first + 3, second, second
        ]
        return split_homologs(ids, labels, subclusters)

    monkeypatch.setattr(stage, "run", fake_run)
    monkeypatch.setattr(stage, "split_homologs", check_refinement)
    train, labels, folds, held = stage.partition(
        config, db, tmp_path, lengths, structured, audit, np.random.default_rng(22)
    )
    assert cluster_thresholds == [0.9, 0.3, 0.5]
    assert audit["crossed_parents"] == 1
    assert audit["purged_clusters"] == 3 and audit["nonredundant"] == len(tokens) - 1
    assert audit["F_sequence"]["max_retained"] < 30
    assert audit["H_sequence"]["max_retained"] < 50
    assert audit["H_sequence"]["purged"] == 1
    assert min(train) == first + 1 and set(np.concatenate(folds)) == {1, 2, 3}
    seen = set(train)
    for h in held:
        rows = {i for group in h.values() for i in group}
        assert seen.isdisjoint(rows)
        seen.update(rows)
    assert len(seen) == 32 * width - 1
    assert set(labels[train]) == set(held[0])
    config["fold_size"] = 1024
    monkeypatch.setattr(stage, "blind_slices", lambda *args: [])
    root = Path(config["data_root"])
    stage.materialize(config, db, root, train, labels, lengths, structured, folds, held, audit)
    write_json_with_sha256(root / stage.MMSEQS_AUDIT, audit)
    manifest = build_manifest(config)
    assert len(manifest["tasks"]) == 70 and audit["breadth_available"]["4"] == 32
    tasks = {t["dataset"]: t for t in manifest["tasks"]}
    narrow = tasks["mmseqs_n4_M4"]
    full = tasks["mmseqs_n4_M8"]
    shallow = tasks["mmseqs_n1_M8"]
    assert shallow["holdout_H_paths"] == full["holdout_H_paths"]
    assert load_archive(narrow["train_path"]).sequences() < load_archive(full["train_path"]).sequences()
    assert load_archive(shallow["train_path"]).sequences() < load_archive(full["train_path"]).sequences()
    bundle = load_dataset_bundle(
        full["train_path"], full["holdout_H_paths"], full["holdout_F_paths"], min_holdout_sequences=1
    )
    assert bundle.cluster_counts.tolist() == [4] * 8


def test_calibration_adapts_to_available_families():
    families = {i: np.arange(n) for i, n in enumerate([512] * 20 + [128] * 40 + [64] * 20)}
    natural = dict(depth={"64": [1, 4, 8, 16, 32, 64, 128, 256, 512]}, breadth={"128": [32, 64, 128]})
    audit = {}
    cells = list(stage.calibration_slices(natural, families, audit))
    coords = [cell for _, _, cell in cells]
    assert [cell["n"] for cell in coords if cell["M"] == 64] == [1, 4, 8, 16, 32, 64]
    assert all(cell["cohort"] == 64 for cell in coords if cell["M"] == 64)
    assert dict(M=20, n=512, cohort=512) in coords
    assert coords.count(dict(M=60, n=128, cohort=128)) == 1
    assert audit["depth_available"]["64"]["512"] == 20
    assert audit["breadth_available"] == {"128": 60}
    with pytest.raises(ValueError, match="reachable depths"):
        list(stage.calibration_slices(dict(natural, depth={"64": [1, 4, 8, 16, 32, 128]}), families, {}))
    with pytest.raises(ValueError, match="breadth"):
        list(stage.calibration_slices(dict(natural, breadth={"512": [32, 64]}), families, {}))


def test_blind_adapts_to_available_shallow_families():
    labels = np.repeat(np.arange(256), 80)
    lengths = np.full(len(labels), 100)
    train = np.arange(len(labels))
    families = dict(stage.groups(train, labels))
    blind = dict(stage.blind_slices(train, labels, lengths, families, full=(2000000,), contrast=1000000))
    assert len(np.unique(labels[blind["mmseqs_shallow_many_1m"]])) == 256
    assert len(np.unique(labels[blind["mmseqs_deep_few_1m"]])) == 128
    del families[255]
    with pytest.raises(ValueError, match="shallow contrast"):
        list(stage.blind_slices(train, labels, lengths, families))


def test_draw_widens_tail_and_uses_closest_sum():
    lengths = np.array([51] + [60] * 20)
    draw = stage.exact_draw(np.arange(len(lengths)), lengths, 1200)
    assert lengths[draw].sum() == 1200
    lengths = np.array([100, 100])
    for budget, expected in ((140, 100), (160, 200)):
        draw = stage.exact_draw(np.arange(len(lengths)), lengths, budget)
        assert lengths[draw].sum() == expected


def test_blind_matching_and_matrix(tmp_path):
    rng = np.random.default_rng(36)
    labels = np.repeat(np.arange(2048), np.where(np.arange(2048) < 128, 600, 128))
    lengths = rng.integers(140, 240, size=len(labels))
    train = rng.permutation(len(labels))
    families = dict(stage.groups(train, labels))
    blind = dict(stage.blind_slices(train, labels, lengths, families))
    assert len(blind) == 8
    for name, ids in blind.items():
        assert len(np.unique(ids)) == len(ids)
        if name.endswith("m"):
            assert lengths[ids].sum() == int(name.split("_")[-1][:-1]) * 1000000
    for cap in (32, 64):
        pruned = blind[f"mmseqs_pruned_ncap{cap}"]
        matched = blind[f"mmseqs_unpruned_matched_ncap{cap}"]
        assert np.bincount(labels[pruned]).max() == cap
        assert lengths[pruned].sum() == lengths[matched].sum()
    assert len(np.unique(labels[blind["mmseqs_deep_few_12m"]])) == 128
    assert len(np.unique(labels[blind["mmseqs_shallow_many_12m"]])) == 2048
    with pytest.raises(ValueError, match="Insufficient"):
        stage.exact_draw(train[:10], lengths, 10000)
    cfg = load_config(stage.MMSEQS_CONFIG)
    cfg["data_root"] = str(tmp_path)
    families = {i: np.arange(512) for i in range(1024)}
    cells = [
        dict(name=name, D=len(ids) * 180, role="calibration", homologs=name, **coords)
        for name, ids, coords in stage.calibration_slices(cfg["natural"], families, {})
    ]
    cells.extend(
        dict(name=name, D=int(lengths[ids].sum()), role="blind", homologs=name) for name, ids in blind.items()
    )
    write_json_with_sha256(tmp_path / stage.MMSEQS_AUDIT, dict(cells=cells))
    tasks = build_manifest(cfg)["tasks"]
    assert 340 <= len(tasks) <= 420
    assert all(
        t["dataset"].startswith("mmseqs_") and t["objective"] == "mlm_15" and t["arch"] == "dense_transformer"
        for t in tasks
    )

    # Exercise the same analyzer on every generated rung, including all eight
    # blind distributions, with known curve parameters and exact counts.
    from scripts.capacity_scaling.analyze_p0_2d_scaling import analyze
    from src.infosd.capacity_scaling.data import H_0

    cells_by_name = {cell["name"]: cell for cell in cells}
    receipts = []
    for task in tasks:
        item = cells_by_name[task["dataset"]]
        d = item["D"]
        if "M" in item:
            counts = [item["n"]] * item["M"]
        else:
            counts = np.unique(labels[blind[item["name"]]], return_counts=True)[1].tolist()
        t = (np.array(counts) - 1) ** 1.2
        mass = (t / (t + 15**1.2)).sum()
        demand = 1e5 + 50 * d**0.65 + 3e4 * mass**0.8
        ceiling = 0.5 + 0.03 * np.log(d) + 0.04 * np.log1p(mass) + 0.25 * mass / len(counts)
        p = 20000 * 2 ** int(task["rung"][1:])
        loss = H_0 - ceiling + 0.04 * np.logaddexp(0, np.log(demand / p) / 0.5)
        receipts.append(
            dict(
                dataset=item["name"],
                arch=task["arch"],
                objective=task["objective"],
                D=d,
                cluster_counts=counts,
                config=task,
                n_layers=4,
                calibration_status="ok",
                P_total=p,
                L_H_cal=loss,
                L_F_cal=4.0,
                SE_3=0.002,
            )
        )
    result = analyze(receipts, {}, cfg, bootstrap_draws=0)
    surfaces = result["fits"]["natural"]["continuous"]
    assert all(row["metrics"]["blind_targets"] == 8 for row in surfaces.values())
    assert surfaces["unified_shared_clustered"]["metrics"]["r2"] == pytest.approx(1)
    assert not result["missing_ladders"]
