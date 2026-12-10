"""Which shards of the corpus index a flagship epoch has in the pod.

The final Track-A index is several times larger than a training pod can hold, so an epoch trains on the shards
its plan names and nothing else: the staging step copies exactly those, the trainer opens exactly those, and both
derive the plan from the same call. This module depends on the standard library only.

Contract between the staging step and the trainer
-------------------------------------------------
Launch spec: one top-level ``"seed"``, which the launcher gives to the trainer as ``--seed`` and to the plan, and one
object, written to a file by the boot and given unchanged to both sides::

    "epoch_plan": {
        "staged_tokens": {<each of the four components>: <tokens staged per epoch, or null to keep it resident>},
        "sequence_token_budgets": {<each of the three sequence components>: <tokens drawn per epoch, or null>},
        "max_per_family": <int>, "max_per_source_cluster": <int>,
        "source_tag_components": {<source_tag>: <sequence component>}      (optional)
    }

`plan_epoch_shards` reads ``staged_tokens`` and ``source_tag_components``; the trainer's sampler
(`megacorpus.BudgetedEpochPanModalSampler`) reads the budgets and the two caps. An epoch is one traversal of the pool
the sampler draws within those budgets from the staged shards, with structure chains mixed in at the trainer's
``--struct-batch-ratio``; its length in tokens follows from these numbers and is set nowhere else.

Staging, for epoch ``E`` (``E`` is 0 on a fresh run; on a resume it is what `flagship.read_checkpoint_epoch` reads
from the hydrated ``ckpt_latest.pt`` without loading its tensors):

1. ``plan = plan_epoch_shards(index_payload, index_sha256, seed, E, epoch_plan)``.
2. Every shard directory under the staged corpus root that ``plan["manifest_sha256"]`` does not name is removed
   first; then the training files of every named shard that is not already present are copied and verified
   (manifest digest against ``plan["manifest_sha256"][rel_path]``, each file against its manifest entry).
3. The trainer is started with ``--seed <seed> --epoch-plan-json <the epoch_plan object as a file>``. It computes the
   same plan for the epoch of its data cursor, opens ``plan["seq_shards"]`` and ``plan["struct3d_shards"]`` only, and
   refuses to continue an epoch whose ``plan_sha256`` differs from the one its checkpoint recorded.

Epoch boundary: after an epoch's last step the trainer seals the permanent milestone checkpoint, which is also
``ckpt_latest.pt`` (data cursor at the next epoch, position 0), writes `EPOCH_BOUNDARY_FILENAME` in its output root
through ``write_json_with_sha256`` and exits 0 on every rank, whether or not the next epoch stages other shards
(torchrun exits 1 for any non-zero child, so the signal is this file, not an exit code)::

    {"schema": EPOCH_BOUNDARY_SCHEMA, "run_id": str, "track": str, "completed_epoch": E, "next_epoch": E + 1,
     "global_step": int, "realized_tokens_seen": int, "milestone_checkpoint": "<file name under checkpoints/<track>/>",
     "milestone_checkpoint_sha256": str, "written_utc": str}

After a trainer exit 0 the boot restages and restarts if and only if this file's ``completed_epoch`` equals the epoch
it has just run; any other exit 0 ends the job (an operator pause, also one that lands on an epoch's last step and
therefore leaves the cursor at the next epoch without a new boundary file, or the completed schedule), and a
non-zero exit is a failure. The file is overwritten at each boundary and never deleted.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import random
from typing import Any

EPOCH_SHARD_PLAN_SCHEMA: str = "panmodal_flagship_epoch_shard_plan"
EPOCH_BOUNDARY_SCHEMA: str = "panmodal_flagship_epoch_boundary"
EPOCH_BOUNDARY_FILENAME: str = "epoch_boundary.json"

STRUCTURE_COMPONENT: str = "structure"
SEQUENCE_COMPONENTS: tuple[str, ...] = ("annotated_family", "source_cluster", "cluster_less")
SAMPLING_COMPONENTS: tuple[str, ...] = (*SEQUENCE_COMPONENTS, STRUCTURE_COMPONENT)


def _rotation_order(rel_paths: list[str], seed: int, component: str, pool_pass: int) -> list[str]:
    order = sorted(rel_paths)
    random.Random(f"{int(seed)}:{component}:{int(pool_pass)}").shuffle(order)
    return order


def _rotating_shards(tokens: Mapping[str, int], staged_tokens: int, seed: int, component: str, epoch: int) -> tuple[list[str], int]:
    """Shards of `epoch` and the number of pool passes completed before its first shard.

    The pool is consumed in a seeded order, epoch after epoch; each further pass over it uses a fresh order. An
    epoch never holds a shard twice: one it already took from the end of a pass keeps its place in the next pass
    for the following epoch.
    """
    pool_pass, queue = 0, _rotation_order(list(tokens), seed, component, 0)
    taken: list[str] = []
    first_pass = 0
    for _ in range(int(epoch) + 1):
        taken, held, deferred, first_pass = [], set(), [], pool_pass if queue else pool_pass + 1
        got = 0
        while got < staged_tokens:
            if not queue:
                pool_pass += 1
                queue = _rotation_order(list(tokens), seed, component, pool_pass)
            rel = queue.pop(0)
            if rel in held:
                deferred.append(rel)
                continue
            taken.append(rel)
            held.add(rel)
            got += tokens[rel]
        queue = deferred + queue
    return taken, first_pass


def plan_epoch_shards(
    index_payload: Mapping[str, Any],
    index_sha256: str,
    seed: int,
    epoch: int,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    """The shards of one epoch, as a pure function of the index, the seed, the epoch number and the budgets.

    `index_payload` is the track index document and `index_sha256` its file digest. Every shard belongs to one
    sampling component: a structure shard to ``structure``, a sequence shard to the component its index entry names
    in ``sampling_component`` (``annotated_family``, ``source_cluster`` or ``cluster_less``).

    `settings` is the launch spec's ``epoch_plan`` object, of which this function reads:

    - ``staged_tokens``: for each of the four components either ``None``, which keeps every shard of the component
      in the pod for the whole run, or the number of active tokens (residues for structure) an epoch must have
      staged. A rotating component is consumed from a seeded order of its shards, epoch after epoch, taking shards
      until the number is reached (so an epoch stages at least that many), and no shard returns before the whole
      pool has been used. The number must be smaller than the component's pool.
    - ``source_tag_components`` (optional): ``{source_tag: component}``, which replaces the index entry's
      ``sampling_component`` for sequence shards of that source. An index without the field needs every source
      listed here.

    Returns a JSON-serializable plan: ``schema``, ``index_sha256``, ``seed``, ``epoch``, the two entries read, as
    given, ``components`` (per component: ``resident``, ``pool_shards``, ``pool_tokens``, ``pool_pass``, ``shards`` in
    consumption order, ``tokens``), ``seq_shards`` and ``struct3d_shards`` (the staged ``rel_path`` lists in index
    order), ``manifest_sha256`` (``{rel_path: digest}`` for every staged shard) and ``plan_sha256``, the digest of
    all of the above.
    """
    if int(epoch) < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    staged = settings["staged_tokens"]
    if set(staged) != set(SAMPLING_COMPONENTS):
        raise ValueError(f"staged_tokens needs exactly the components {list(SAMPLING_COMPONENTS)}, got {sorted(staged)}")
    overrides = dict(settings.get("source_tag_components") or {})
    unknown = sorted(set(overrides.values()) - set(SEQUENCE_COMPONENTS))
    if unknown:
        raise ValueError(f"source_tag_components names unknown sequence components {unknown}")

    pools: dict[str, dict[str, int]] = {name: {} for name in SAMPLING_COMPONENTS}
    manifest: dict[str, str] = {}
    for entry in index_payload["seq_shards"]:
        tag = str(entry["source_tag"])
        component = overrides[tag] if tag in overrides else entry.get("sampling_component")
        if component not in SEQUENCE_COMPONENTS:
            raise ValueError(
                f"sequence shard {entry['rel_path']} (source {tag!r}) has no valid sampling_component "
                f"({component!r}) and no source_tag_components entry"
            )
        pools[component][str(entry["rel_path"])] = int(entry["total_tokens_active"])
        manifest[str(entry["rel_path"])] = str(entry["manifest_sha256"])
    for entry in index_payload["struct3d_shards"]:
        pools[STRUCTURE_COMPONENT][str(entry["rel_path"])] = int(entry["total_residues_active"])
        manifest[str(entry["rel_path"])] = str(entry["manifest_sha256"])
    if len(manifest) != len(index_payload["seq_shards"]) + len(index_payload["struct3d_shards"]):
        raise ValueError("the index names a shard rel_path more than once")

    components: dict[str, dict[str, Any]] = {}
    for name in SAMPLING_COMPONENTS:
        pool, want = pools[name], staged[name]
        pool_tokens = sum(pool.values())
        if want is None:
            shards, pool_pass = sorted(pool), 0
        else:
            if not 0 < int(want) < pool_tokens:
                raise ValueError(
                    f"staged_tokens[{name!r}]={want} must be positive and below the component's pool of "
                    f"{pool_tokens} tokens in {len(pool)} shards; use null to keep the whole component resident"
                )
            shards, pool_pass = _rotating_shards(pool, int(want), int(seed), name, int(epoch))
        components[name] = {
            "resident": want is None,
            "pool_shards": len(pool),
            "pool_tokens": pool_tokens,
            "pool_pass": pool_pass,
            "shards": shards,
            "tokens": sum(pool[rel] for rel in shards),
        }

    chosen = {rel for comp in components.values() for rel in comp["shards"]}
    plan: dict[str, Any] = {
        "schema": EPOCH_SHARD_PLAN_SCHEMA,
        "index_sha256": str(index_sha256),
        "seed": int(seed),
        "epoch": int(epoch),
        "staged_tokens": {name: (None if staged[name] is None else int(staged[name])) for name in SAMPLING_COMPONENTS},
        "source_tag_components": overrides,
        "components": components,
        "seq_shards": [str(e["rel_path"]) for e in index_payload["seq_shards"] if str(e["rel_path"]) in chosen],
        "struct3d_shards": [str(e["rel_path"]) for e in index_payload["struct3d_shards"] if str(e["rel_path"]) in chosen],
        "manifest_sha256": {rel: manifest[rel] for rel in sorted(chosen)},
    }
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    plan["plan_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return plan


__all__ = [
    "EPOCH_BOUNDARY_FILENAME",
    "EPOCH_BOUNDARY_SCHEMA",
    "EPOCH_SHARD_PLAN_SCHEMA",
    "SAMPLING_COMPONENTS",
    "SEQUENCE_COMPONENTS",
    "STRUCTURE_COMPONENT",
    "plan_epoch_shards",
]
