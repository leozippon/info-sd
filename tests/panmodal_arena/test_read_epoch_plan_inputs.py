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


def test_pools_are_reported_and_no_remaining_choice_is_emitted_as_an_argument(tmp_path: Path, capsys) -> None:
    """A staged number must sit below its pool, so emitting a pool total as one would be refused at boot.

    The three epoch budgets became derived rather than chosen when the repetition cap replaced the 35/25/40
    split, so they are emitted; the three staged numbers and the per-source-cluster cap remain choices.
    """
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
        "--max-per-source-cluster",
    ):
        assert chosen not in out, f"{chosen} is a choice and must not be emitted as a ready-made argument"
    for derived in ("--epoch-annotated-family-tokens", "--epoch-source-cluster-tokens", "--epoch-cluster-less-tokens"):
        assert derived in out, f"{derived} follows from the pools by the repetition cap and must be emitted"


def test_no_component_is_drawn_more_than_once_per_epoch() -> None:
    """The cap is the whole policy: a component drawn repeatedly is memorized at a rate the others are not."""
    doc = index_doc(
        uniref50=("cluster_less", 27_875_537_753),
        omg=("source_cluster", 120_000_000_000),
        seed=("annotated_family", 384_966_441),
    )
    pools = reader.staged_tokens_by_component(doc)
    budgets = reader.epoch_sequence_budgets(
        doc, struct_batch_ratio=0.20, epoch_tokens=25_000_000_000, annotated_share=0.35, source_cluster_share=0.25
    )
    for component, budget in budgets.items():
        assert budget <= pools.get(component, 0), f"{component} is drawn more than once per epoch"
    assert budgets["annotated_family"] == 384_966_441, "a small pool caps the nominal share at one pass"


def test_a_component_with_no_pool_is_given_no_budget() -> None:
    """No index on disk assigns a source to `source_cluster`; a share of an empty pool cannot be drawn."""
    doc = index_doc(
        uniref50=("cluster_less", 27_875_537_753),
        seed=("annotated_family", 384_966_441),
    )
    budgets = reader.epoch_sequence_budgets(
        doc, struct_batch_ratio=0.20, epoch_tokens=25_000_000_000, annotated_share=0.35, source_cluster_share=0.25
    )
    assert budgets["source_cluster"] == 0
    assert budgets["cluster_less"] == sum(budgets.values()) - budgets["annotated_family"]


def test_a_large_source_cluster_pool_does_not_swallow_the_remainder() -> None:
    """Reading the cap as "give it its pool" would hand one component everything and leave cluster_less at zero."""
    doc = index_doc(
        uniref50=("cluster_less", 27_875_537_753),
        omg=("source_cluster", 120_000_000_000),
        seed=("annotated_family", 384_966_441),
    )
    budgets = reader.epoch_sequence_budgets(
        doc, struct_batch_ratio=0.20, epoch_tokens=25_000_000_000, annotated_share=0.35, source_cluster_share=0.25
    )
    total = sum(budgets.values())
    assert budgets["source_cluster"] == pytest.approx(round(0.25 * total), rel=1e-6)
    assert budgets["cluster_less"] > budgets["source_cluster"]


def test_an_epoch_too_large_for_the_corpus_is_refused_rather_than_repeated(tmp_path: Path) -> None:
    """If even cluster_less cannot absorb the remainder, no allocation gives every component one pass."""
    doc = index_doc(
        uniref50=("cluster_less", 1_000_000_000),
        seed=("annotated_family", 384_966_441),
    )
    with pytest.raises(SystemExit, match="draws every component at most once"):
        reader.epoch_sequence_budgets(
            doc, struct_batch_ratio=0.20, epoch_tokens=25_000_000_000, annotated_share=0.35,
            source_cluster_share=0.25,
        )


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


def test_a_tiny_structure_pool_reports_hundreds_of_passes_per_chain(tmp_path: Path, capsys) -> None:
    """The provisional staging index's 47,746 chains, which is NOT the flagship's pool -- see the test below.

    Kept because reading this figure off the provisional index and reporting it as the flagship's was a real
    error: the sealed pool is a hundred times larger, and a ratio means nothing without the denominator it
    divides.
    """
    path = write(tmp_path, index_doc(uniref50=("cluster_less", 28_260_504_194)))
    assert reader.main([str(path), "--struct-batch-ratio", "0.20"]) == 0
    out = capsys.readouterr().out
    assert "each sequence is drawn     0.73 times per epoch" in out
    assert "each structure chain      406.2 times per epoch" in out


def test_the_sealed_scale_structure_pool_reports_single_digit_passes(tmp_path: Path, capsys) -> None:
    """At the sealed pool's scale -- about 4.8M chains and 1.28G residues -- 0.20 gives a few passes per chain.

    This is the case the flagship actually runs, and it is the one the removed ratio warning fired on.
    """
    doc = index_doc(uniref50=("cluster_less", 115_000_000_000))
    doc.update(
        total_sequences=500_000_000,
        total_sequence_tokens=115_000_000_000,
        total_structures_3d=4_800_000,
        total_residues_3d=1_280_000_000,
        track_a_base_residues_3d=1_280_000_000,
    )
    assert reader.main([str(write(tmp_path, doc)), "--struct-batch-ratio", "0.20"]) == 0
    out = capsys.readouterr().out
    assert "each structure chain        4.4 times per epoch" in out
    assert "each sequence is drawn     0.17 times per epoch" in out
    # No verdict is attached to either figure: see the module docstring on why the old ratio test was removed.
    assert "far harder" not in out
    assert "cannot be retuned once the run has taken its first step" in out


def test_a_lower_structure_ratio_reports_proportionally_fewer_passes(tmp_path: Path, capsys) -> None:
    """The capacity pilots ran 0.02, a tenth of the draws per chain, which is why they cannot speak to 0.20."""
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
