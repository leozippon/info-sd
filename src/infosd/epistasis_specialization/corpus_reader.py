"""Specialization view of the sealed flagship corpus index.

The continuation trains on the same corpus as the flagship pretraining run, so it must see the same shards the
flagship's own data path sees. This module holds no index parsing, no shard enumeration and no corpus constants of
its own: it opens the sealed index with `DualTrackCorpusIndex.load`, names an epoch's shards with
`plan_epoch_shards`, narrows the index with `DualTrackCorpusIndex.select_shards` and reads rows through
`IndexedPanModalDataset`, which is the dataset class the flagship trainer itself drives.

`epoch_plan` is the launch spec's `epoch_plan` object, given unchanged to both sides (see
`panmodal_arena/epoch_shard_plan.py`). A plan whose `staged_tokens` are all `null` keeps every shard resident and so
expresses "the whole index", which is what a continuation over an unstaged corpus needs.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..panmodal_arena.dual_track_index import DualTrackCorpusIndex, IndexedPanModalDataset
from ..panmodal_arena.epoch_shard_plan import plan_epoch_shards


@dataclass(frozen=True)
class SpecializationCorpus:
    """One epoch's staged view of the sealed corpus: the shard plan and the dataset over exactly those shards."""

    dataset: IndexedPanModalDataset
    shard_plan: dict[str, Any]
    index_name: str

    @property
    def item_ids(self) -> list[int]:
        """Every readable item of the view in the dataset's own id space (3D chains carry encoded negative ids)."""
        ds = self.dataset
        return [*range(ds.n_seq_items), *(ds.encode_3d_item_id(i) for i in range(ds.n_3d_items))]

    def provenance(self) -> dict[str, Any]:
        """Compact receipt block identifying the corpus this continuation read."""
        return {
            "index_name": self.index_name,
            "index_sha256": str(self.shard_plan["index_sha256"]),
            "track_id": str(self.dataset.track_id),
            "plan_sha256": str(self.shard_plan["plan_sha256"]),
            "plan_seed": int(self.shard_plan["seed"]),
            "plan_epoch": int(self.shard_plan["epoch"]),
            "staged_tokens": dict(self.shard_plan["staged_tokens"]),
            "n_seq_shards": len(self.shard_plan["seq_shards"]),
            "n_struct3d_shards": len(self.shard_plan["struct3d_shards"]),
            "n_seq_items": int(self.dataset.n_seq_items),
            "n_struct3d_items": int(self.dataset.n_3d_items),
            "seq_tokens": int(self.dataset.total_seq_tokens),
            "struct3d_residues": int(self.dataset.total_3d_residues),
        }


def open_specialization_corpus(
    index_path: Path | str,
    *,
    megacorpus_root: Path | str,
    seed: int,
    epoch: int,
    epoch_plan: Mapping[str, Any],
) -> SpecializationCorpus:
    """Open the sealed corpus index and return the dataset over the shards `epoch` has staged.

    `index_path` is the sealed track index document (its `.sha256` sidecar is verified by the loader),
    `megacorpus_root` the root the shard `rel_path`s resolve against, and `(seed, epoch, epoch_plan)` the same
    arguments the flagship side passes to `plan_epoch_shards`, so both derive one plan from one index.
    """
    path = Path(index_path)
    if not isinstance(epoch_plan, Mapping):
        raise TypeError(f"epoch_plan must be the launch spec's epoch_plan mapping, got {type(epoch_plan).__name__}")
    index = DualTrackCorpusIndex.load(path, megacorpus_root=megacorpus_root)
    plan = plan_epoch_shards(index.payload, index.index_sha256, int(seed), int(epoch), epoch_plan)
    dataset = IndexedPanModalDataset(index.select_shards(plan["seq_shards"], plan["struct3d_shards"]))
    if len(dataset) == 0:
        raise RuntimeError(f"{path.name}: the staged shard plan of epoch {int(epoch)} holds no readable item")
    return SpecializationCorpus(dataset=dataset, shard_plan=plan, index_name=path.name)


__all__ = [
    "SpecializationCorpus",
    "open_specialization_corpus",
]
