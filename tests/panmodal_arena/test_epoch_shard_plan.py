"""The epoch shard plan: reproducible, resident components whole, rotating components consumed without early repeats."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.panmodal_arena.epoch_shard_plan import (  # noqa: E402
    EPOCH_SHARD_PLAN_SCHEMA,
    SAMPLING_COMPONENTS,
    plan_epoch_shards,
)


def _index() -> dict:
    def seq(i: int, tag: str, component: str | None, tokens: int) -> dict:
        entry = {"rel_path": f"seq_shards/s{i:02d}", "source_tag": tag, "manifest_sha256": f"{i:064x}", "total_tokens_active": tokens}
        return entry if component is None else {**entry, "sampling_component": component}

    seq_shards = [seq(i, "uniref", "annotated_family", 100) for i in range(3)]
    seq_shards += [seq(3 + i, "bfd", "source_cluster", 40 + 7 * i) for i in range(11)]
    seq_shards += [seq(14 + i, "mgnify", None, 30) for i in range(4)]
    struct = [
        {"rel_path": f"struct3d_shards/c{i}", "source_tag": "afdb", "manifest_sha256": f"{100 + i:064x}", "total_residues_active": 10 + i}
        for i in range(6)
    ]
    return {"seq_shards": seq_shards, "struct3d_shards": struct}


BUDGETS = {
    "staged_tokens": {"annotated_family": None, "source_cluster": 150, "cluster_less": None, "structure": 25},
    "source_tag_components": {"mgnify": "cluster_less"},
}


def test_plan_is_reproducible_and_rotation_uses_the_whole_pool_before_repeating() -> None:
    index = _index()
    plans = [plan_epoch_shards(index, "a" * 64, 7, epoch, BUDGETS) for epoch in range(9)]
    assert plans[4] == plan_epoch_shards(index, "a" * 64, 7, 4, BUDGETS)  # an epoch's plan does not depend on history
    assert len({p["plan_sha256"] for p in plans}) == len(plans)
    index_order = [e["rel_path"] for e in index["seq_shards"]]

    for plan in plans:
        assert plan["schema"] == EPOCH_SHARD_PLAN_SCHEMA and set(plan["components"]) == set(SAMPLING_COMPONENTS)
        comps = plan["components"]
        # Resident components are whole in every epoch
        assert comps["annotated_family"]["shards"] == index_order[:3] and comps["annotated_family"]["resident"]
        assert comps["cluster_less"]["shards"] == index_order[14:]
        # A rotating component stages at least its budget, never a shard twice, and less than its pool
        for name in ("source_cluster", "structure"):
            shards = comps[name]["shards"]
            assert len(set(shards)) == len(shards) < comps[name]["pool_shards"]
            assert BUDGETS["staged_tokens"][name] <= comps[name]["tokens"] < comps[name]["pool_tokens"]
        staged = [s for c in comps.values() for s in c["shards"]]
        assert plan["seq_shards"] == [r for r in index_order if r in staged]  # index order, the argument of the subset view
        assert sorted(plan["manifest_sha256"]) == sorted(staged)

    # Consumed in order: at any epoch no shard of a rotating pool has been used two times more than another
    for name in ("source_cluster", "structure"):
        used: Counter[str] = Counter()
        for plan in plans:
            used.update(plan["components"][name]["shards"])
            counts = [used[e["rel_path"]] for e in index["seq_shards" if name == "source_cluster" else "struct3d_shards"]
                      if name == "structure" or e["source_tag"] == "bfd"]
            assert max(counts) - min(counts) <= 1
        assert plans[-1]["components"][name]["pool_pass"] >= 1  # the pool was exhausted and restarted in a fresh order

    # The seed sets the order; the index digest only identifies the corpus
    other_seed = plan_epoch_shards(index, "a" * 64, 8, 0, BUDGETS)
    assert other_seed["components"]["source_cluster"]["shards"] != plans[0]["components"]["source_cluster"]["shards"]
    other_index = plan_epoch_shards(index, "b" * 64, 7, 0, BUDGETS)
    assert other_index["components"] == plans[0]["components"] and other_index["plan_sha256"] != plans[0]["plan_sha256"]


def test_plan_refuses_ambiguous_components_and_budgets() -> None:
    index = _index()
    with pytest.raises(ValueError, match="no valid sampling_component"):
        plan_epoch_shards(index, "a" * 64, 7, 0, {"staged_tokens": BUDGETS["staged_tokens"]})  # mgnify is unlabelled
    with pytest.raises(ValueError, match="needs exactly the components"):
        plan_epoch_shards(index, "a" * 64, 7, 0, {**BUDGETS, "staged_tokens": {"structure": None}})
    whole_pool = {**BUDGETS["staged_tokens"], "structure": sum(10 + i for i in range(6))}
    with pytest.raises(ValueError, match="use null to keep the whole component resident"):
        plan_epoch_shards(index, "a" * 64, 7, 0, {**BUDGETS, "staged_tokens": whole_pool})
    with pytest.raises(ValueError, match="unknown sequence components"):
        plan_epoch_shards(index, "a" * 64, 7, 0, {**BUDGETS, "source_tag_components": {"mgnify": "structure"}})
