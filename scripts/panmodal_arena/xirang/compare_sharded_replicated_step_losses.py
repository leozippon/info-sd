#!/usr/bin/env python3
"""Compare a sharded run's per-step losses against a replicated run's, and write the receipt the bring-up reads.

`bring_up_capacity_ladder.py` refuses to create the ladder without a receipt showing that memory sharding
reproduces the replicated path. This writes that receipt, from the trainer's own step logs, so the comparison
is of what the runs recorded rather than of what anyone remembered.

It needs three logs, not two. A difference between the sharded and replicated paths means nothing on its own:
reductions in a different order give different last bits, and the question is whether the sharded path differs
by more than the replicated path differs from *itself* when run again. So the floor is measured the same way as
the quantity it bounds -- two replicated runs at the same seed -- and both figures go in the receipt. The gate
compares one against the other, and a tolerance that has not been read against that floor means nothing either.

What it refuses rather than works around: step logs from different commits, scale tiers, world sizes or indices,
because then the runs differ in more than sharding; a scale tier no ladder rung uses; fewer shared steps than
asked for; and, unless told otherwise, a differing `config_sha256`. That last one is the interesting case. If
the sharding flags are training settings they enter the digest and the two runs differ by construction; if they
are operational they do not, and then a differing digest means something else changed. Which it is depends on
the implementation that lands, so the strict case is the default and relaxing it takes an explicit flag that
is recorded in the receipt.

The test cannot run at the largest rung: its replicated path does not fit one card, which is why sharding is
there. Run it where both fit.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.xirang.bring_up_capacity_ladder import (  # noqa: E402
    EQUALITY_RECEIPT_SCHEMA,
    EQUALITY_TEST_RUNGS,
    rung_for_scale_tier,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402

# Header fields that must agree for the comparison to be about sharding and nothing else.
MUST_MATCH = ("git_commit", "scale_tier", "world_size", "index_sha256")


def read_step_log(path: Path) -> tuple[dict, dict[int, float]]:
    """A step log's segment header and its per-step total loss by global step.

    A log may hold several segments, one per resume. The header is taken from the first and the losses from
    every step record, with a later record for the same step replacing an earlier one -- which is what a resume
    produces, and the later pass is the one that continued.
    """
    header: dict | None = None
    losses: dict[int, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("record") == "segment_header":
            if header is None:
                header = rec
            continue
        if "global_step" in rec and "loss_total" in rec:
            losses[int(rec["global_step"])] = float(rec["loss_total"])
    if header is None:
        raise ValueError(f"{path} carries no segment header, so nothing says what run produced it")
    if not losses:
        raise ValueError(f"{path} carries no step records")
    return header, losses


def comparability_refusal(headers: dict[str, dict], *, allow_digest_difference: bool) -> str | None:
    """Why these logs are not comparable, or None when they are."""
    names = list(headers)
    first = headers[names[0]]
    for field in MUST_MATCH:
        values = {name: headers[name].get(field) for name in names}
        if len(set(map(repr, values.values()))) > 1:
            return (
                f"the logs disagree on {field}, so they differ in more than sharding: "
                + ", ".join(f"{name}={values[name]!r}" for name in names)
            )
    digests = {name: headers[name].get("config_sha256") for name in names}
    if len(set(map(repr, digests.values()))) > 1 and not allow_digest_difference:
        return (
            "the logs disagree on config_sha256: "
            + ", ".join(f"{name}={str(digests[name])[:12]}" for name in names)
            + ". If the sharding flags are training settings this is expected and takes "
              "--sharding-is-inside-the-config-digest, which is recorded in the receipt; if they are not, "
              "something other than sharding changed and the comparison is void"
        )
    rung = rung_for_scale_tier(str(first.get("scale_tier")))
    if rung is None:
        return f"scale tier {first.get('scale_tier')!r} belongs to no ladder rung"
    if rung not in EQUALITY_TEST_RUNGS:
        return (
            f"these logs are from the {rung!r} rung, where the replicated path does not fit a single card and "
            f"so cannot be compared against; run the test at one of {sorted(EQUALITY_TEST_RUNGS)}"
        )
    return None


def max_abs_difference(left: dict[int, float], right: dict[int, float], steps: list[int]) -> tuple[float, int]:
    """The largest absolute loss difference over the given steps, and the step it occurred at."""
    worst_step = max(steps, key=lambda s: abs(left[s] - right[s]))
    return abs(left[worst_step] - right[worst_step]), worst_step


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sharded", type=Path, required=True, help="Step log of the run with sharding enabled")
    p.add_argument("--replicated", type=Path, required=True, help="Step log of the replicated run")
    p.add_argument("--replicated-repeat", type=Path, required=True,
                   help="Step log of a second replicated run at the same seed, which measures the floor the "
                        "hardware imposes and against which the sharded difference is judged")
    p.add_argument("--min-steps", type=int, default=20,
                   help="Fewest steps all three must share; divergence from a sharded reduction grows with "
                        "steps rather than appearing at the first")
    p.add_argument("--sharding-is-inside-the-config-digest", action="store_true",
                   help="Assert that the sharding flags enter config_sha256, so the runs' digests differ by "
                        "construction. Recorded in the receipt.")
    p.add_argument("--out", type=Path, required=True, help="Receipt path; a .sha256 sidecar is written beside it")
    args = p.parse_args()

    logs = {"sharded": args.sharded, "replicated": args.replicated, "replicated_repeat": args.replicated_repeat}
    headers: dict[str, dict] = {}
    losses: dict[str, dict[int, float]] = {}
    for name, path in logs.items():
        headers[name], losses[name] = read_step_log(path)
        print(f"  {name:19s} {len(losses[name])} steps, commit {str(headers[name].get('git_commit'))[:12]}, "
              f"tier {headers[name].get('scale_tier')}, world size {headers[name].get('world_size')}")

    refusal = comparability_refusal(headers, allow_digest_difference=args.sharding_is_inside_the_config_digest)
    if refusal is not None:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 1

    shared = sorted(set(losses["sharded"]) & set(losses["replicated"]) & set(losses["replicated_repeat"]))
    if len(shared) < args.min_steps:
        print(f"REFUSED: the three logs share {len(shared)} steps; at least {args.min_steps} are required",
              file=sys.stderr)
        return 1

    observed, observed_step = max_abs_difference(losses["sharded"], losses["replicated"], shared)
    floor, floor_step = max_abs_difference(losses["replicated"], losses["replicated_repeat"], shared)
    rung = rung_for_scale_tier(str(headers["sharded"]["scale_tier"]))
    print(f"\n  {len(shared)} shared steps, {shared[0]} to {shared[-1]}")
    print(f"  sharded against replicated   {observed:.6e} (worst at step {observed_step})")
    print(f"  replicated against itself    {floor:.6e} (worst at step {floor_step})")
    if floor > 0.0:
        print(f"  ratio {observed / floor:.2f}: read this rather than any tolerance")
    elif observed > 0.0:
        print("  the replicated path repeats exactly and the sharded path does not, so the floor is zero and "
              "any difference at all is the sharded path's own")

    digest = write_json_with_sha256(args.out, {
        "schema": EQUALITY_RECEIPT_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rung": rung,
        "scale_tier": headers["sharded"]["scale_tier"],
        "training_git_commit": headers["sharded"]["git_commit"],
        "world_size": headers["sharded"]["world_size"],
        "index_sha256": headers["sharded"]["index_sha256"],
        "config_sha256_by_log": {name: headers[name].get("config_sha256") for name in logs},
        "sharding_is_inside_the_config_digest": bool(args.sharding_is_inside_the_config_digest),
        "n_steps_compared": len(shared),
        "first_shared_global_step": shared[0],
        "last_shared_global_step": shared[-1],
        "max_abs_loss_difference_sharded_vs_replicated": observed,
        "worst_step_sharded_vs_replicated": observed_step,
        "max_abs_loss_difference_replicated_vs_replicated": floor,
        "worst_step_replicated_vs_replicated": floor_step,
    })
    print(f"\nwrote {args.out} ({digest[:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
