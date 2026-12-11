"""What a sealed index fixes about an epoch plan, and what it must refuse to supply."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.panmodal_arena.xirang import read_epoch_plan_inputs_from_index as reader


def index_doc(**sources: tuple[str, int]) -> dict:
    """A track index carrying one composition entry per named source: tag -> (component, active tokens)."""
    tokens = sum(t for _, t in sources.values())
    return {
        "track_id": "track_a_zero_leakage",
        "track_a_base_residues_3d": 10_892_584,
        "total_residues_3d": 10_892_584,
        "total_structures_3d": 47_746,
        "total_sequences": 106_557_614,
        "total_sequence_tokens": tokens or 28_260_504_194,
        "source_clusters": {"omg_a": {}, "omg_b": {}},
        "composition": {
            "by_source_tag": {
                "sequences": {
                    tag: {"sampling_component": component, "total_tokens_active": count}
                    for tag, (component, count) in sources.items()
                }
            }
        },
    }


def write(tmp_path: Path, doc: dict) -> Path:
    path = tmp_path / "track_a_zero_leakage_index.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_staged_tokens_are_summed_per_component() -> None:
    doc = index_doc(
        uniref50=("cluster_less", 100),
        omg_one=("source_cluster", 30),
        omg_two=("source_cluster", 70),
        seed=("annotated_family", 5),
    )
    assert reader.staged_tokens_by_component(doc) == {
        "cluster_less": 100,
        "source_cluster": 100,
        "annotated_family": 5,
    }


def test_pools_are_reported_and_no_chosen_number_is_emitted_as_an_argument(tmp_path: Path, capsys) -> None:
    """A staged number must sit below its pool, so emitting a pool total as one would be refused at boot."""
    path = write(tmp_path, index_doc(
        uniref50=("cluster_less", 27_875_537_753),
        omg=("source_cluster", 120_000_000_000),
        seed=("annotated_family", 384_966_441),
    ))
    assert reader.main([str(path), "--index-dir", "s3_5_panmodal_megacorpus/indices_sealed"]) == 0
    out = capsys.readouterr().out
    assert "--index-dir s3_5_panmodal_megacorpus/indices_sealed" in out
    assert "27,875,537,753 active tokens" in out
    assert "10,892,584 residues" in out
    for chosen in (
        "--staged-source-cluster-tokens",
        "--staged-cluster-less-tokens",
        "--staged-structure-residues",
        "--epoch-annotated-family-tokens",
        "--max-per-source-cluster",
    ):
        assert chosen not in out, f"{chosen} is a choice and must not be emitted as a ready-made argument"


def test_revisit_counts_follow_the_samplers_own_mean_item_length() -> None:
    """Mean item length is `(1 - p) * mean_seq + p * mean_3d`, as `estimate_empirical_mean_item_tokens` has it."""
    doc = index_doc(uniref50=("cluster_less", 28_260_504_194))
    r = reader.modality_revisits(doc, 0.20, 25_000_000_000)
    mean_seq = 28_260_504_194 / 106_557_614
    mean_3d = 10_892_584 / 47_746
    expected_item = 0.8 * mean_seq + 0.2 * mean_3d
    assert r["mean_item_tokens"] == pytest.approx(expected_item)
    items = 25_000_000_000 / expected_item
    assert r["items_per_epoch"] == pytest.approx(items)
    assert r["structure_revisits"] == pytest.approx(items * 0.20 / 47_746)
    assert r["sequence_revisits"] == pytest.approx(items * 0.80 / 106_557_614)


def test_a_small_structure_pool_is_revisited_orders_of_harder_than_the_sequence_pool(tmp_path: Path, capsys) -> None:
    """The measured asymmetry at the flagship's ratio: hundreds of passes per chain, under one per sequence."""
    path = write(tmp_path, index_doc(uniref50=("cluster_less", 28_260_504_194)))
    assert reader.main([str(path), "--struct-batch-ratio", "0.20"]) == 0
    out = capsys.readouterr().out
    assert "each sequence is drawn     0.73 times per epoch" in out
    assert "each structure chain      406.2 times per epoch" in out
    assert "revisited far harder" in out


def test_a_lower_structure_ratio_reports_proportionally_fewer_passes(tmp_path: Path, capsys) -> None:
    """The capacity pilots ran 0.02, which is a tenth of the draws per chain, and is why they cannot speak to 0.20."""
    path = write(tmp_path, index_doc(uniref50=("cluster_less", 28_260_504_194)))
    assert reader.main([str(path), "--struct-batch-ratio", "0.02"]) == 0
    assert "each structure chain       39.6 times per epoch" in capsys.readouterr().out


def test_an_out_of_range_structure_ratio_is_refused() -> None:
    with pytest.raises(SystemExit, match=r"must lie in \[0, 1\]"):
        reader.modality_revisits(index_doc(uniref50=("cluster_less", 100)), 1.5, 25_000_000_000)


def test_an_empty_structure_pool_is_refused_rather_than_divided_by() -> None:
    doc = index_doc(uniref50=("cluster_less", 100))
    doc["total_structures_3d"] = 0
    with pytest.raises(SystemExit, match="empty sequence or structure pool"):
        reader.modality_revisits(doc, 0.20, 25_000_000_000)


def test_a_source_without_a_declared_component_is_refused() -> None:
    doc = index_doc(uniref50=("cluster_less", 100))
    doc["composition"]["by_source_tag"]["sequences"]["mystery"] = {"total_tokens_active": 7}
    with pytest.raises(SystemExit, match="declares no sampling_component"):
        reader.staged_tokens_by_component(doc)


def test_a_track_b_index_is_refused(tmp_path: Path) -> None:
    doc = index_doc(uniref50=("cluster_less", 100))
    doc["track_id"] = "track_b_open_comparable"
    with pytest.raises(SystemExit, match="not 'track_a_zero_leakage'"):
        reader.main([str(write(tmp_path, doc))])


def test_a_missing_index_document_is_named(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no such index document"):
        reader.main([str(tmp_path / "absent.json")])
