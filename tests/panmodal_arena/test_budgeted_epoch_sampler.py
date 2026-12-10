"""Exposure counts of the budgeted epoch sampler: one traversal, caps per family and per cluster, token budgets."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.panmodal_arena.megacorpus import BudgetedEpochPanModalSampler  # noqa: E402

FAMILY_CAP, CLUSTER_CAP, BATCH = 3, 2, 24


class _MetadataDataset:
    """The shard metadata the sampler reads (family ids, source cluster ids, offsets); it never opens tokens."""

    def __init__(self) -> None:
        rng = np.random.Generator(np.random.PCG64(11))
        self.seq_shards = []
        for shard in range(5):
            n = 400
            family = np.zeros(n, dtype=np.uint32)
            cluster = np.zeros(n, dtype=np.uint64)
            kind = rng.integers(0, 3, size=n)
            # Families and clusters recur across shards, so the caps have to hold across them
            family[kind == 0] = rng.integers(1, 41, size=int((kind == 0).sum()))
            cluster[kind == 1] = rng.integers(1, 121, size=int((kind == 1).sum()))
            if shard == 0:
                cluster[:20] = 999  # a sequence with a family keeps its family even when it also has a cluster id
                family[:20] = 7
            lengths = rng.integers(30, 300, size=n)
            self.seq_shards.append(SimpleNamespace(
                n_sequences=n, family_ids=family, source_cluster_ids=cluster,
                offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
            ))
        self.n_seq_items = sum(sh.n_sequences for sh in self.seq_shards)
        self.total_seq_tokens = int(sum(sh.offsets[-1] for sh in self.seq_shards))
        self.struct3d_lengths = rng.integers(40, 200, size=17).astype(np.int32)
        self.n_3d_items = int(self.struct3d_lengths.size)

    def get_active_seq_shard_view(self, s_idx: int) -> tuple[int, None]:
        return 400 * int(s_idx), None

    def describe(self, item_id: int) -> tuple[str, int, int]:
        sh, local = self.seq_shards[item_id // 400], item_id % 400
        family, cluster = int(sh.family_ids[local]), int(sh.source_cluster_ids[local])
        length = min(int(sh.offsets[local + 1] - sh.offsets[local]), 256)
        if family:
            return "annotated_family", family, length
        return ("source_cluster", cluster, length) if cluster else ("cluster_less", 0, length)


def _sampler(dataset: _MetadataDataset, budgets: dict, *, rank: int = 0, replicas: int = 1) -> BudgetedEpochPanModalSampler:
    return BudgetedEpochPanModalSampler(
        dataset, sequence_token_budgets=budgets, max_per_source_cluster_per_epoch=CLUSTER_CAP,
        max_per_family_per_epoch=FAMILY_CAP, global_batch_size=BATCH, p_3d_batch_ratio=0.25, max_seq_len=256,
        num_replicas=replicas, rank=rank, length_bucket_window=4, seed=5,
    )


def test_epoch_is_one_traversal_within_caps_and_budgets() -> None:
    dataset = _MetadataDataset()
    budgets = {"annotated_family": None, "source_cluster": 20_000, "cluster_less": 30_000}
    sampler = _sampler(dataset, budgets)
    n_seq = sampler.n_seq_per_batch
    assert (sampler.n_3d_per_batch, n_seq) == (6, 18)

    seen_by_epoch = []
    for epoch in range(3):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        assert len(batches) == len(sampler) and all(len(b) == BATCH for b in batches)
        seq = [i for b in batches for i in b if i >= 0]
        assert len(seq) == len(set(seq)) == len(batches) * n_seq  # no sequence twice in an epoch
        assert sum(1 for b in batches for i in b if i < 0) == len(batches) * 6  # structure chains cycle at their share
        tokens: Counter[str] = Counter()
        per_key: Counter[tuple[str, int]] = Counter()
        for item in seq:
            component, key, length = dataset.describe(item)
            tokens[component] += length
            per_key[(component, key)] += 1
        assert max(n for (c, _), n in per_key.items() if c == "annotated_family") <= FAMILY_CAP
        assert max(n for (c, _), n in per_key.items() if c == "source_cluster") <= CLUSTER_CAP
        summary = sampler.epoch_pool_summary
        # A budget is filled to within one sequence, and at most one batch of the pool is left over at the end
        for name in ("source_cluster", "cluster_less"):
            assert budgets[name] <= summary[name]["tokens"] < budgets[name] + 256
            assert summary[name]["tokens"] - n_seq * 256 <= tokens[name] <= summary[name]["tokens"]
        # With no budget the family component takes every family up to the cap (family 7 has members in shard 0)
        assert summary["annotated_family"]["documents"] == summary["annotated_family"]["candidate_documents"]
        assert per_key[("annotated_family", 7)] == FAMILY_CAP
        assert sum(summary[name]["documents"] for name in budgets) // n_seq == len(batches)
        assert summary["structure"] == {"candidate_documents": 17, "documents": len(batches) * 6}  # chains repeat
        seen_by_epoch.append(set(seq))
    assert seen_by_epoch[0] != seen_by_epoch[1] != seen_by_epoch[2]  # a fresh pool every epoch

    # Every rank cuts the same global batches, and an epoch replays exactly
    ranks = [_sampler(dataset, budgets, rank=r, replicas=2) for r in range(2)]
    for r in ranks:
        r.set_epoch(1)
    merged = [sorted(a + b) for a, b in zip(ranks[0], ranks[1], strict=True)]
    sampler.set_epoch(1)
    assert merged == [sorted(b) for b in sampler]


def test_unfillable_budget_and_implicit_epoch_length_are_refused() -> None:
    dataset = _MetadataDataset()
    with pytest.raises(ValueError, match="component 'source_cluster' supplies .* short of its budget"):
        len(_sampler(dataset, {"annotated_family": 0, "source_cluster": 10**9, "cluster_less": 0}))
    family_only = _sampler(dataset, {"annotated_family": None, "source_cluster": 0, "cluster_less": 0})
    assert all(dataset.describe(i)[0] == "annotated_family" for b in family_only for i in b if i >= 0)
    with pytest.raises(ValueError, match="follow from sequence_token_budgets"):
        BudgetedEpochPanModalSampler(
            dataset, sequence_token_budgets={"annotated_family": None, "source_cluster": 0, "cluster_less": 0},
            max_per_source_cluster_per_epoch=1, global_batch_size=BATCH, steps_per_epoch=5,
        )
