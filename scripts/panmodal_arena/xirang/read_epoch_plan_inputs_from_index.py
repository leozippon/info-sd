#!/usr/bin/env python3
"""Read the epoch-plan arguments that follow from a sealed corpus index, and report what the rest need.

`write_flagship_launch_specs.py` takes eight values. Three of them -- the staged token totals of the
`source_cluster` and `cluster_less` sequence components and the staged structure residues -- are sums over the
index's own composition block and need no judgement, so they are printed here in the generator's argument form
rather than added up by hand at the seal. The generator guarantees that the flagship and control specs agree with
each other; nothing checks that the eight numbers are right, which is why the derivable ones should not be typed.

The remaining values are choices and are not emitted. The three per-component epoch budgets set the epoch's
length and its composition -- `epoch_shard_plan.py` notes that an epoch's length in tokens follows from them and
is set nowhere else -- and the per-source-cluster cap bounds how much any one cluster contributes. The figures
those choices want are printed as context: the staged total per component, and how many source clusters there are.

Usage:
    read_epoch_plan_inputs_from_index.py <track_a_zero_leakage_index.json> [--index-dir <storage-relative dir>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# The sampling components an epoch plan budgets separately. `annotated_family` carries no staged argument: it is
# staged whole and the spec pins it to null deliberately, so a figure here would invite someone to fill it.
STAGED_ARGUMENTS: dict[str, str] = {
    "source_cluster": "--staged-source-cluster-tokens",
    "cluster_less": "--staged-cluster-less-tokens",
}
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("index_json", type=Path, help="A local copy of the sealed track index document")
    p.add_argument("--index-dir", default=None, help="Storage-relative index directory, printed as --index-dir")
    args = p.parse_args(argv)

    if not args.index_json.is_file():
        raise SystemExit(f"no such index document: {args.index_json}")
    payload = json.loads(args.index_json.read_text(encoding="utf-8"))
    if payload.get("track_id") != TRACK_A:
        raise SystemExit(f"index is {payload.get('track_id')!r}, not {TRACK_A!r}; the flagship trains Track A")

    totals = staged_tokens_by_component(payload)
    residues = int(payload["track_a_base_residues_3d"])

    print("Derivable arguments for write_flagship_launch_specs.py:")
    if args.index_dir:
        print(f"  --index-dir {args.index_dir}")
    for component, flag in STAGED_ARGUMENTS.items():
        if component not in totals:
            raise SystemExit(
                f"the index stages no {component!r} sequence component, so {flag} has no value; a sealed index "
                "the flagship trains on is expected to carry all three"
            )
        print(f"  {flag} {totals[component]}")
    print(f"  --staged-structure-residues {residues}")

    print("\nContext for the four values that are choices, not sums:")
    for component in sorted(totals):
        print(f"  staged {component:17s} {totals[component]:>15,} active tokens")
    print(f"  staged {'structure':17s} {residues:>15,} residues")
    print(f"  source clusters            {len(payload.get('source_clusters') or {}):>15,}")
    print("  the three --epoch-*-tokens budgets set the epoch's length and composition; "
          "--max-per-source-cluster bounds one cluster's share")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
