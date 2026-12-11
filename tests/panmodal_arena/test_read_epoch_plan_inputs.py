"""The epoch-plan inputs a sealed index determines, and the ones it must refuse to guess."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.panmodal_arena.xirang import read_epoch_plan_inputs_from_index as reader


def index_doc(**sources: tuple[str, int]) -> dict:
    """A track index carrying one composition entry per named source: tag -> (component, active tokens)."""
    return {
        "track_id": "track_a_zero_leakage",
        "track_a_base_residues_3d": 10_892_584,
        "source_clusters": {"omg_a": {}, "omg_b": {}},
        "composition": {
            "by_source_tag": {
                "sequences": {
                    tag: {"sampling_component": component, "total_tokens_active": tokens}
                    for tag, (component, tokens) in sources.items()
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


def test_the_derivable_arguments_are_printed_and_the_choices_are_not(tmp_path: Path, capsys) -> None:
    path = write(tmp_path, index_doc(
        uniref50=("cluster_less", 400_000_000_000),
        omg=("source_cluster", 120_000_000_000),
        seed=("annotated_family", 384_966_441),
    ))
    assert reader.main([str(path), "--index-dir", "s3_5_panmodal_megacorpus/indices_sealed"]) == 0
    out = capsys.readouterr().out
    # Only the arguments above the context header are meant to be copied onto the generator's command line.
    arguments, _, context = out.partition("Context for the four values")
    assert "--staged-source-cluster-tokens 120000000000" in arguments
    assert "--staged-cluster-less-tokens 400000000000" in arguments
    assert "--staged-structure-residues 10892584" in arguments
    assert "--index-dir s3_5_panmodal_megacorpus/indices_sealed" in arguments
    # The epoch budgets and the cluster cap are choices; emitting them as arguments would invite copying a guess.
    # They may be named in the context prose below, which is why this is asserted on the argument block alone.
    assert "--epoch-annotated-family-tokens" not in arguments
    assert "--max-per-source-cluster" not in arguments
    # `annotated_family` is staged whole and pinned null in the spec, so it carries no staged argument either.
    assert "--staged-annotated-family-tokens" not in arguments
    assert context, "the context block the choices need should still be printed"


def test_an_index_without_a_source_cluster_component_is_refused(tmp_path: Path) -> None:
    """The provisional index is exactly this case, and silently treating it as zero would starve the component."""
    path = write(tmp_path, index_doc(uniref50=("cluster_less", 100), seed=("annotated_family", 5)))
    with pytest.raises(SystemExit, match="stages no 'source_cluster' sequence component"):
        reader.main([str(path)])


def test_a_source_without_a_declared_component_is_refused(tmp_path: Path) -> None:
    doc = index_doc(uniref50=("cluster_less", 100))
    doc["composition"]["by_source_tag"]["sequences"]["mystery"] = {"total_tokens_active": 7}
    with pytest.raises(SystemExit, match="declares no sampling_component"):
        reader.staged_tokens_by_component(doc)


def test_a_track_b_index_is_refused(tmp_path: Path) -> None:
    doc = index_doc(uniref50=("cluster_less", 100), omg=("source_cluster", 1))
    doc["track_id"] = "track_b_open_comparable"
    with pytest.raises(SystemExit, match="not 'track_a_zero_leakage'"):
        reader.main([str(write(tmp_path, doc))])


def test_a_missing_index_document_is_named(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no such index document"):
        reader.main([str(tmp_path / "absent.json")])
