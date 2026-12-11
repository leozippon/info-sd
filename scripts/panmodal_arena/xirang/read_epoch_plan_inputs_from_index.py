#!/usr/bin/env python3
"""Report the pool sizes a sealed corpus index fixes, as context for the epoch-plan numbers that are choices.

`write_flagship_launch_specs.py` takes eight values. `--index-dir` follows from the index, and the three epoch
budgets now follow from it too, by the repetition cap below. The remaining four are choices and this tool emits
none of them -- it prints what they have to be chosen against.

The repetition cap, which replaced an earlier 35/25/40 split of the sequence total. Each sequence component's
per-epoch budget is capped at its own pool, so no component is drawn more than once per epoch. A component drawn
seventeen times an epoch while the rest are drawn under once is memorized at a different rate from the rest of
the corpus, and that is what makes the tier readouts incomparable -- so over-weighting a component to protect its
tier defeats the measurement it was meant to protect. The held-out homolog sets the family-tier readouts use are
separate from training composition and are unaffected by the mix. `cluster_less` absorbs the remainder, being the
component with pool enough to; if it cannot, the epoch is larger than the corpus supports at one pass and that is
raised rather than rounded away.

Why none of them is a sum over the index. The three staged figures are not pool totals: `epoch_shard_plan.py`
requires a staged number to be **strictly smaller than its component's pool**, because a component with a number
rotates -- an epoch stages at least that many tokens from a seeded shard order and no shard returns until the
whole pool has been used. Passing a pool total would be refused at boot. Keeping a component resident for the
whole run is expressed as null, which the generator emits for the structure and source-cluster arguments. The
three per-component epoch budgets then set the epoch's length and its composition, which `epoch_shard_plan.py`
notes is fixed nowhere else, and the per-source-cluster cap bounds how much one cluster contributes.

The structure pool deserves its own look before `--struct-batch-ratio` is trusted, because the ratio is a
fraction of batch *items* and not of tokens: what it implies about repetition depends entirely on how large the
structure pool is relative to the sequence pool. The revisit figures are printed without a verdict attached. An
earlier version flagged a large *ratio* between the two revisit rates, which fires on any corpus whose pools
differ in size and so fired on the correct configuration; how many passes over an auxiliary corpus are too many
is a judgement for the reader, and a threshold this tool cannot justify is worse than no threshold.

Usage:
    read_epoch_plan_inputs_from_index.py <track_a_zero_leakage_index.json> [--index-dir <dir>]
        [--struct-batch-ratio 0.20] [--epoch-tokens 25000000000] [--annotated-share 0.35]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
import sys

TRACK_A = "track_a_zero_leakage"


def staged_tokens_by_component(payload: dict) -> dict[str, int]:
    """Active sequence tokens per sampling component, summed over the index's own per-source composition."""
    sequences = (((payload.get("composition") or {}).get("by_source_tag") or {}).get("sequences") or {})
    if not sequences:
        raise SystemExit("index has no composition.by_source_tag.sequences block to sum")
    totals: dict[str, int] = {}
    for tag, entry in sequences.items():
        component = entry.get("sampling_component")
        if not isinstance(component, str) or not component:
            raise SystemExit(f"source {tag!r} declares no sampling_component; the epoch plan cannot be derived")
        totals[component] = totals.get(component, 0) + int(entry["total_tokens_active"])
    return totals


def modality_revisits(payload: dict, struct_batch_ratio: float, epoch_tokens: int) -> dict[str, float]:
    """How often an epoch draws each sequence and each structure chain, at a batch-item structure ratio.

    Mean item length is the sampler's own `(1 - p) * mean_seq + p * mean_3d` from
    `megacorpus.estimate_empirical_mean_item_tokens`, so the item count follows from the epoch's token target.
    """
    sequences, tokens = int(payload["total_sequences"]), int(payload["total_sequence_tokens"])
    chains, residues = int(payload["total_structures_3d"]), int(payload["total_residues_3d"])
    if min(sequences, tokens, chains, residues) <= 0:
        raise SystemExit("index reports an empty sequence or structure pool; revisit counts are undefined")
    p = float(struct_batch_ratio)
    if not 0.0 <= p <= 1.0:
        raise SystemExit(f"--struct-batch-ratio must lie in [0, 1], got {p}")
    mean_seq, mean_3d = tokens / sequences, residues / chains
    mean_item = (1.0 - p) * mean_seq + p * mean_3d
    items = float(epoch_tokens) / mean_item
    return {
        "mean_item_tokens": mean_item,
        "items_per_epoch": items,
        "sequence_revisits": items * (1.0 - p) / sequences,
        "structure_revisits": items * p / chains,
    }


def epoch_sequence_budgets(
    payload: dict,
    *,
    struct_batch_ratio: float,
    epoch_tokens: int,
    annotated_share: float,
    source_cluster_share: float,
) -> dict[str, int]:
    """Per-component sequence token budgets for an epoch, each capped at one pass over its own pool.

    An epoch's realized tokens are sequence tokens plus structure tokens, and the structure share follows from
    the *item* ratio rather than being the ratio itself: `p * mean_3d / mean_item`. So the sequence budget to
    divide is `epoch_tokens * (1 - structure_share)`.

    How it is divided is the repetition cap: each component takes the smaller of its nominal share and its whole
    pool, and `cluster_less` absorbs the remainder. A component with no pool therefore gets nothing rather than a
    budget it cannot fill, and no component is drawn twice while others are drawn once.

    The nominal shares still bound the two capped components rather than only `annotated_family`, because "give
    `source_cluster` its pool" degenerates when that pool is large: it would hand the whole remainder to one
    component and leave `cluster_less` at nothing, which is not a repetition cap but a different composition
    chosen by accident. With an empty source-cluster pool, the common case, the two readings agree at zero.
    """
    pools = staged_tokens_by_component(payload)
    r = modality_revisits(payload, struct_batch_ratio, epoch_tokens)
    chains, residues = int(payload["total_structures_3d"]), int(payload["total_residues_3d"])
    structure_share = struct_batch_ratio * (residues / chains) / r["mean_item_tokens"]
    sequence_total = int(round(float(epoch_tokens) * (1.0 - structure_share)))

    annotated = min(int(round(annotated_share * sequence_total)), pools.get("annotated_family", 0))
    source_cluster = min(int(round(source_cluster_share * sequence_total)), pools.get("source_cluster", 0))
    cluster_less = sequence_total - annotated - source_cluster
    if cluster_less > pools.get("cluster_less", 0):
        raise SystemExit(
            f"cluster_less must absorb {cluster_less:,} tokens but its pool is {pools.get('cluster_less', 0):,}; "
            f"no allocation of a {epoch_tokens:,}-token epoch draws every component at most once"
        )
    return {"annotated_family": annotated, "source_cluster": source_cluster, "cluster_less": cluster_less}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("index_json", type=Path, help="A local copy of the sealed track index document")
    p.add_argument("--index-dir", default=None, help="Storage-relative index directory, printed as --index-dir")
    p.add_argument("--struct-batch-ratio", type=float, default=0.20)
    p.add_argument("--epoch-tokens", type=int, default=25_000_000_000)
    p.add_argument(
        "--annotated-share",
        type=float,
        default=0.35,
        help="Nominal share of the sequence total for annotated_family, taken only as far as its pool allows",
    )
    p.add_argument(
        "--source-cluster-share",
        type=float,
        default=0.25,
        help="Nominal share for source_cluster, taken only as far as its pool allows; zero when it has no pool",
    )
    args = p.parse_args(argv)

    if not args.index_json.is_file():
        raise SystemExit(f"no such index document: {args.index_json}")
    payload = json.loads(args.index_json.read_text(encoding="utf-8"))
    if payload.get("track_id") != TRACK_A:
        raise SystemExit(f"index is {payload.get('track_id')!r}, not {TRACK_A!r}; the flagship trains Track A")

    totals = staged_tokens_by_component(payload)
    residues = int(payload["track_a_base_residues_3d"])

    if args.index_dir:
        print(f"The one argument the index fixes:\n  --index-dir {args.index_dir}\n")
    print("Pools the seven chosen numbers must be chosen against (a staged number must be BELOW its pool):")
    for component in sorted(totals):
        print(f"  {component:17s} pool {totals[component]:>18,} active tokens")
    print(f"  {'structure':17s} pool {residues:>18,} residues")
    print(f"  {'source clusters':17s}      {len(payload.get('source_clusters') or {}):>18,}")

    r = modality_revisits(payload, args.struct_batch_ratio, args.epoch_tokens)
    print(f"\nAt --struct-batch-ratio {args.struct_batch_ratio} over a {args.epoch_tokens / 1e9:.0f}G-token epoch "
          f"({r['mean_item_tokens']:.1f} tokens per item, {r['items_per_epoch'] / 1e6:.1f}M items):")
    print(f"  each sequence is drawn {r['sequence_revisits']:>8.2f} times per epoch")
    print(f"  each structure chain   {r['structure_revisits']:>8.1f} times per epoch")
    print("  the ratio is inside the config digest: it cannot be retuned once the run has taken its first step")

    budgets = epoch_sequence_budgets(
        payload,
        struct_batch_ratio=args.struct_batch_ratio,
        epoch_tokens=args.epoch_tokens,
        annotated_share=args.annotated_share,
        source_cluster_share=args.source_cluster_share,
    )
    sequence_total = sum(budgets.values())
    print(f"\nEpoch sequence budgets, each capped at one pass over its own pool "
          f"({sequence_total:,} sequence tokens of the {args.epoch_tokens:,}-token epoch):")
    for component in ("annotated_family", "source_cluster", "cluster_less"):
        pool = totals.get(component, 0)
        budget = budgets[component]
        passes = (budget / pool) if pool else 0.0
        share = budget / sequence_total if sequence_total else 0.0
        print(f"  --epoch-{component.replace('_', '-')}-tokens {budget:<15,} "
              f"pool {pool:>18,}  {passes:4.2f} passes  {share:5.1%} of sequence tokens")
    annotated_share_real = budgets["annotated_family"] / sequence_total if sequence_total else 0.0
    if annotated_share_real < args.annotated_share - 1e-9:
        print(f"  annotated_family is pool-limited at {annotated_share_real:.1%} rather than the nominal "
              f"{args.annotated_share:.0%}: this epoch's sequence side is predominantly unannotated data. That is a "
              f"property of the corpus, not a shortfall to correct -- the family-tier readouts rest on held-out "
              f"homolog sets and do not depend on the training mix carrying our labels, so a family-level gain "
              f"measured here was acquired without family supervision. Do not raise the share to fix it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
