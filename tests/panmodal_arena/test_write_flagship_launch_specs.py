"""Tests that the flagship and its capacity control cannot disagree about anything they must share."""
from __future__ import annotations

import json

import pytest

from scripts.panmodal_arena.xirang import write_flagship_launch_specs as gen

SEAL = {
    "index_dir": "indices_sealed_uniref_pdb_cath",
    "staged_source_cluster_tokens": 120_000_000_000,
    "staged_cluster_less_tokens": 400_000_000_000,
    "staged_structure_residues": 3_000_000,
    "epoch_annotated_family_tokens": 6_000_000_000,
    "epoch_source_cluster_tokens": 7_000_000_000,
    "epoch_cluster_less_tokens": 12_000_000_000,
    "max_per_source_cluster": 32,
}


def specs() -> tuple[dict, dict]:
    template = json.loads(gen.TEMPLATE.read_text(encoding="utf-8"))
    flagship = gen.fill(template, SEAL)
    control = gen.derive_control(flagship)
    gen.check_only_intended_differences(flagship, control)
    return flagship, control


def test_the_seal_is_filled_once_and_reaches_both_specs() -> None:
    flagship, control = specs()
    assert "<" not in json.dumps(flagship), "no placeholder may survive into a launched spec"
    assert flagship["epoch_plan"] == control["epoch_plan"]
    assert (flagship["seed"], flagship["index_dir"]) == (control["seed"], control["index_dir"])
    assert flagship["epoch_plan"]["staged_tokens"]["source_cluster"] == SEAL["staged_source_cluster_tokens"]


def test_the_control_differs_only_in_nodes_directory_tier_and_run_id() -> None:
    flagship, control = specs()
    assert gen.differing_keys(flagship, control) == {"nnodes", "run_dir", "trainer_args"}
    assert (control["nnodes"], flagship["nnodes"]) == (1, 6)
    for args, tier, run_id in ((flagship["trainer_args"], "1000m_iso_active", "flagship_track_a_zero_leakage"),
                               (control["trainer_args"], "500m_iso_active", "capacity_control_half_scale")):
        assert args[args.index("--scale-tier") + 1] == tier
        assert args[args.index("--run-id") + 1] == run_id


def test_the_global_batch_is_shared_because_the_comparison_rests_on_it() -> None:
    """Matched data order needs an identical global batch; a divergence here would be invisible in the metrics."""
    flagship, control = specs()
    for flag in ("--global-batch-items", "--target-global-real-tokens", "--struct-batch-ratio", "--pack-max-tokens"):
        fa, ca = flagship["trainer_args"], control["trainer_args"]
        assert fa[fa.index(flag) + 1] == ca[ca.index(flag) + 1], flag


def test_staged_annotated_family_stays_null_rather_than_being_filled() -> None:
    """The annotated-family pool is staged whole; a number here would silently cap it."""
    flagship, _ = specs()
    assert flagship["epoch_plan"]["staged_tokens"]["annotated_family"] is None


def test_an_unsupplied_placeholder_is_refused_rather_than_written_through() -> None:
    with pytest.raises(KeyError):
        gen.fill({"index_dir": "<SEALED_INDEX_DIR>"}, {})


def test_an_unknown_placeholder_in_the_template_is_refused() -> None:
    with pytest.raises(SystemExit, match="unknown placeholder"):
        gen.fill({"x": "<NOT_A_PLACEHOLDER>"}, SEAL)


def test_a_control_that_diverges_elsewhere_is_refused() -> None:
    flagship, control = specs()
    control["seed"] = flagship["seed"] + 1
    with pytest.raises(SystemExit, match="diverges"):
        gen.check_only_intended_differences(flagship, control)


def test_a_control_whose_other_trainer_args_changed_is_refused() -> None:
    flagship, control = specs()
    args = list(control["trainer_args"])
    args[args.index("--global-batch-items") + 1] = "2240"
    control["trainer_args"] = args
    with pytest.raises(SystemExit, match="beyond the scale tier and run id"):
        gen.check_only_intended_differences(flagship, control)


def test_resident_is_how_the_structure_pool_is_kept_whole_and_becomes_null() -> None:
    """An epoch draws several passes over the whole structure pool, so rotating it cycles shards for no benefit.

    `epoch_shard_plan.py` spells residency as null and requires a staged number to sit strictly below its pool,
    so the pool total is not a legal value and residency cannot be expressed as one. Passing one less than the
    total to mean "all of it" would read as a mistake and nothing downstream could tell it from one.
    """
    assert gen.staged_pool_amount("resident") is None
    assert gen.staged_pool_amount("3000000") == 3_000_000
    seal = dict(SEAL, staged_structure_residues=gen.staged_pool_amount("resident"))
    flagship = gen.fill(json.loads(gen.TEMPLATE.read_text(encoding="utf-8")), seal)
    control = gen.derive_control(flagship)
    gen.check_only_intended_differences(flagship, control)
    assert flagship["epoch_plan"]["staged_tokens"]["structure"] is None
    assert control["epoch_plan"]["staged_tokens"]["structure"] is None


def test_a_nonpositive_staged_amount_is_refused() -> None:
    import argparse

    for bad in ("0", "-1"):
        with pytest.raises(argparse.ArgumentTypeError, match="positive or 'resident'"):
            gen.staged_pool_amount(bad)


def test_an_empty_sampling_component_is_staged_resident_with_a_zero_epoch_budget() -> None:
    """No index on disk assigns a source tag to `source_cluster`, so its pool can be empty at the seal.

    `plan_epoch_shards` checks `0 < staged < pool`, which no number satisfies against a pool of zero, so the
    only expressible staged value is null. The smoke test that booted and trained used exactly that, paired
    with an epoch budget of zero so the sampler draws nothing from a component that has nothing.
    """
    seal = dict(
        SEAL,
        staged_source_cluster_tokens=gen.staged_pool_amount("resident"),
        epoch_source_cluster_tokens=0,
    )
    flagship = gen.fill(json.loads(gen.TEMPLATE.read_text(encoding="utf-8")), seal)
    control = gen.derive_control(flagship)
    gen.check_only_intended_differences(flagship, control)
    for spec in (flagship, control):
        assert spec["epoch_plan"]["staged_tokens"]["source_cluster"] is None
        assert spec["epoch_plan"]["sequence_token_budgets"]["source_cluster"] == 0


def test_neither_spec_boots_an_ingestion_sidecar() -> None:
    """A sidecar fleet overran a GPU pod's /dev/shm training reserve by up to 24 GiB; see the launch document.

    Both specs say so explicitly rather than relying on the boot's default, so the uploaded launch record
    states what was run.
    """
    flagship, control = specs()
    assert flagship["ingest_sidecar"] is False
    assert control["ingest_sidecar"] is False


def test_flagship_launch_spec_48_rank_batch_divisibility() -> None:
    """Flagship 6-node (48-rank) launch spec global_batch_items must divide cleanly across 48 & 64 ranks; 4480 fails fast."""
    from src.infosd.panmodal_arena.flagship import (
        validate_flagship_launch_batch_divisibility,
        validate_flagship_launch_spec,
    )

    info = validate_flagship_launch_spec(gen.TEMPLATE, gpus_per_node=8)
    assert info["expected_world_size"] == 48
    assert info["global_batch_items"] == 4608
    assert info["items_per_rank"] == 96
    # 4608 also stripes evenly across 8-rank control (1 node) and 64-rank (8 nodes)
    validate_flagship_launch_batch_divisibility(8, 4608)
    validate_flagship_launch_batch_divisibility(64, 4608)

    # Legacy 4480 must fail fast on 48 ranks (4480 % 48 == 16 != 0)
    with pytest.raises(ValueError, match="does not divide evenly across expected_world_size=48"):
        validate_flagship_launch_batch_divisibility(48, 4480)
    bad_spec = json.loads(gen.TEMPLATE.read_text(encoding="utf-8"))
    args = list(bad_spec["trainer_args"])
    args[args.index("--global-batch-items") + 1] = "4480"
    bad_spec["trainer_args"] = args
    with pytest.raises(ValueError, match="does not divide evenly"):
        validate_flagship_launch_spec(bad_spec, gpus_per_node=8)
