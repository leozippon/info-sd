#!/usr/bin/env python3
"""Fill the sealed index's numbers into the flagship launch spec and derive the capacity control from it.

The control exists to be compared with the flagship step for step, which holds only if the two runs share a seed,
an epoch plan, an index and a global batch exactly. Maintaining two spec files made that a property to re-check
after every edit; deriving the control from the flagship makes it a property of the construction. The only values
that can differ are the four in `CONTROL_OVERRIDES`, and the run is refused if any other key diverges.

Usage, after reading the numbers off the sealed index:

    write_flagship_launch_specs.py --index-dir <dir> --staged-source-cluster-tokens N \\
        --staged-cluster-less-tokens N --staged-structure-residues N --epoch-annotated-family-tokens N \\
        --epoch-source-cluster-tokens N --epoch-cluster-less-tokens N --max-per-source-cluster N \\
        --out-dir <dir>

Each number is substituted into both specs from one argument, so the flagship and the control cannot disagree
about it. `staged_tokens.annotated_family` stays null deliberately: the annotated-family pool is staged whole
rather than capped, and a null there is a decision rather than an unfilled placeholder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

TEMPLATE = Path(__file__).with_name("flagship_track_a_launch_spec.json")
FLAGSHIP_FILENAME = "flagship_track_a_launch_spec.json"
CONTROL_FILENAME = "flagship_track_a_half_scale_control_launch_spec.json"

# The whole of what the adjacent capacity control changes: half the parameters on one node, under its own run
# directory and run id. Everything else is the flagship's by construction.
CONTROL_OVERRIDES: dict[str, object] = {
    "nnodes": 1,
    "run_dir": "s3_5_panmodal_flagship/capacity_control_half_scale",
}
CONTROL_TRAINER_ARG_OVERRIDES: dict[str, str] = {
    "--scale-tier": "500m_iso_active",
    "--run-id": "capacity_control_half_scale",
}

# Placeholder in the template -> the argument that fills it. Only `<SEALED_INDEX_DIR>` follows from the sealed
# index; the rest are choices made against it, and the index's pools are what they must respect (see
# `read_epoch_plan_inputs_from_index.py`). Nothing else in either spec is left open.
PLACEHOLDERS: dict[str, str] = {
    "<SEALED_INDEX_DIR>": "index_dir",
    "<STAGED_SOURCE_CLUSTER_TOKENS>": "staged_source_cluster_tokens",
    "<STAGED_CLUSTER_LESS_TOKENS>": "staged_cluster_less_tokens",
    "<STAGED_STRUCTURE_RESIDUES>": "staged_structure_residues",
    "<EPOCH_ANNOTATED_FAMILY_TOKENS>": "epoch_annotated_family_tokens",
    "<EPOCH_SOURCE_CLUSTER_TOKENS>": "epoch_source_cluster_tokens",
    "<EPOCH_CLUSTER_LESS_TOKENS>": "epoch_cluster_less_tokens",
    "<MAX_PER_SOURCE_CLUSTER>": "max_per_source_cluster",
}


def staged_pool_amount(text: str) -> int | None:
    """`resident` for the whole pool in the pod (serialized as null), otherwise a positive amount.

    `epoch_shard_plan.py` reads null as "keep every shard of the component resident for the whole run" and a
    number as "stage at least this many each epoch, rotating through a seeded shard order". The number must be
    below the component's pool, so the pool total is not a legal value and residency cannot be spelled as one.
    The amount is tokens for a sequence component and residues for the structure one.

    A component with no shards is the case that forces this: the check is `0 < amount < pool`, so with a pool of
    zero no number is legal and only `resident` can be expressed. That is not hypothetical -- no index on disk
    assigns any source tag to `source_cluster`, and the smoke test that booted and trained paired a null staged
    value there with an epoch budget of zero.
    """
    if text == "resident":
        return None
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"a staged amount must be positive or 'resident', got {value}")
    return value


def fill(node: object, values: dict[str, object]) -> object:
    """Replace every placeholder string with its value, refusing any placeholder the caller did not supply."""
    if isinstance(node, dict):
        return {k: fill(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [fill(v, values) for v in node]
    if isinstance(node, str) and node.startswith("<") and node.endswith(">"):
        if node not in PLACEHOLDERS:
            raise SystemExit(f"template holds an unknown placeholder {node}")
        return values[PLACEHOLDERS[node]]
    return node


def override_trainer_args(args: list[str], overrides: dict[str, str]) -> list[str]:
    """Return `args` with each override's value replaced, requiring every flag to be present exactly once."""
    out = list(args)
    for flag, value in overrides.items():
        hits = [i for i, a in enumerate(out) if a == flag]
        if len(hits) != 1:
            raise SystemExit(f"expected exactly one {flag} in trainer_args, found {len(hits)}")
        out[hits[0] + 1] = value
    return out


def derive_control(flagship: dict) -> dict:
    """The control: the flagship's spec with the four intended differences and nothing else."""
    control = json.loads(json.dumps(flagship))
    control.update(CONTROL_OVERRIDES)
    control["trainer_args"] = override_trainer_args(control["trainer_args"], CONTROL_TRAINER_ARG_OVERRIDES)
    return control


def differing_keys(flagship: dict, control: dict) -> set[str]:
    """Top-level keys whose values differ, with `trainer_args` reported as one key."""
    return {k for k in set(flagship) | set(control) if flagship.get(k) != control.get(k)}


def check_only_intended_differences(flagship: dict, control: dict) -> None:
    """Refuse to write specs that disagree about anything but the four intended values.

    The trainer arguments are checked by reversing the overrides: undoing them must reproduce the flagship's list
    exactly, which catches a changed value, a reordering and an added or dropped argument alike.
    """
    expected = set(CONTROL_OVERRIDES) | {"trainer_args"}
    actual = differing_keys(flagship, control)
    if actual != expected:
        raise SystemExit(f"control diverges from the flagship in {sorted(actual)}, expected {sorted(expected)}")
    reversed_overrides = {
        flag: flagship["trainer_args"][flagship["trainer_args"].index(flag) + 1]
        for flag in CONTROL_TRAINER_ARG_OVERRIDES
    }
    if override_trainer_args(control["trainer_args"], reversed_overrides) != flagship["trainer_args"]:
        raise SystemExit("control trainer_args differ from the flagship's beyond the scale tier and run id")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index-dir", required=True, help="Sealed index directory, relative to the storage root")
    p.add_argument(
        "--staged-source-cluster-tokens",
        type=staged_pool_amount,
        required=True,
        help="Tokens an epoch stages from the source-cluster component, below its pool, or 'resident'. "
        "A component no source tag is assigned to has an empty pool, where 'resident' is the only legal "
        "value and its epoch budget must be 0.",
    )
    p.add_argument("--staged-cluster-less-tokens", type=int, required=True)
    p.add_argument(
        "--staged-structure-residues",
        type=staged_pool_amount,
        required=True,
        help="Residues an epoch stages, which must be below the pool, or 'resident' to keep the whole pool in "
             "the pod for the run. Residency is the right choice when an epoch draws several passes over the "
             "whole structure pool, since rotating it then cycles shards for no benefit.",
    )
    p.add_argument("--epoch-annotated-family-tokens", type=int, required=True)
    p.add_argument("--epoch-source-cluster-tokens", type=int, required=True)
    p.add_argument("--epoch-cluster-less-tokens", type=int, required=True)
    p.add_argument("--max-per-source-cluster", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True, help="Directory to write both specs into")
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    values = {k: v for k, v in vars(args).items() if k != "out_dir"}
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    flagship = fill(template, values)
    control = derive_control(flagship)
    check_only_intended_differences(flagship, control)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in ((FLAGSHIP_FILENAME, flagship), (CONTROL_FILENAME, control)):
        path = args.out_dir / name
        path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")
    print(f"shared values filled once from {len(PLACEHOLDERS)} arguments; "
          f"the specs differ only in {sorted(set(CONTROL_OVERRIDES) | {'trainer_args'})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
