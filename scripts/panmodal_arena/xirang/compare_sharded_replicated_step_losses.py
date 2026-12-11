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

The sharding configuration sits inside `config_sha256`, so the sharded and replicated runs differ in digest by
construction and the digest cannot be what establishes they are otherwise the same run. That is deliberate:
sharded and replicated optimizer state are not interchangeable on disk, and the digest exists to make offering
one to the other impossible. It also means a blanket "the digests may differ" exemption would blind this check
to the entire class of change it was built to catch, so there is none. Instead the two runs' launch specs are
compared whole, and their trainer arguments must differ by exactly the sharding flags that were declared --
every other argument, the scale tier, the seed, the index and the schedule included, compared individually.

The two replicated runs are a different case and the digest is the complete check for them: equal digests mean
one configuration, which is what makes their difference a floor rather than a comparison of two things.

What it refuses rather than works around: step logs from different commits, scale tiers, world sizes or indices;
specs differing in anything but the declared sharding flags; two replicated runs whose digests differ, since
then the floor is measured between two configurations; a sharded run whose digest *equals* the replicated one,
since the sharding configuration is supposed to be inside it and a run that can be resumed from the wrong
optimizer state has lost the protection the digest exists to give; a scale tier no ladder rung uses; and fewer
shared steps than asked for.

The test cannot run at the largest rung: its replicated path does not fit one card, which is why sharding is
there. Run it where both fit.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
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
# Spec keys that identify a run rather than configure it, and so are expected to differ between two runs.
SPEC_KEYS_EXPECTED_TO_DIFFER = ("run_dir",)
TRAINER_ARG_PAIRS_EXPECTED_TO_DIFFER = ("--run-id",)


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


def trainer_arg_difference(sharded: Sequence[str], replicated: Sequence[str]) -> tuple[list[str], list[str]]:
    """The trainer argument tokens each run has that the other does not, as multisets.

    Token level rather than parsed flags, deliberately: the sharding flags are declared as the exact tokens
    passed, values included, so an exact multiset difference is checkable without this script needing to know
    which flags take arguments. Tokens that identify the run are dropped, with the value that follows them.
    """
    def strip_identifying(args: Sequence[str]) -> list[str]:
        out: list[str] = []
        skip = False
        for tok in args:
            if skip:
                skip = False
                continue
            if tok in TRAINER_ARG_PAIRS_EXPECTED_TO_DIFFER:
                skip = True
                continue
            out.append(tok)
        return out

    a, b = strip_identifying(sharded), strip_identifying(replicated)
    extra, missing = list(a), list(b)
    for tok in list(extra):
        if tok in missing:
            extra.remove(tok)
            missing.remove(tok)
    return extra, missing


def spec_refusal(sharded: dict, replicated: dict, sharding_flags: Sequence[str]) -> str | None:
    """Why the two specs are not one configuration plus sharding, or None when that is all they are."""
    for key in sorted(set(sharded) | set(replicated)):
        if key in SPEC_KEYS_EXPECTED_TO_DIFFER or key == "trainer_args":
            continue
        if sharded.get(key) != replicated.get(key):
            return (
                f"the specs disagree on {key!r}: {sharded.get(key)!r} against {replicated.get(key)!r}. The runs "
                f"may differ only in the sharding flags, so this is not a sharding comparison"
            )
    extra, missing = trainer_arg_difference(sharded.get("trainer_args", []), replicated.get("trainer_args", []))
    declared = list(sharding_flags)
    if missing:
        return f"the replicated run has trainer arguments the sharded run does not: {missing}"
    if sorted(extra) != sorted(declared):
        return (
            f"the sharded run's extra trainer arguments are {extra}, and the sharding flags declared are "
            f"{declared}; they have to be the same tokens, or something other than sharding differs"
        )
    if not declared:
        return "no sharding flags were declared, so there is nothing distinguishing the two runs"
    return None


def comparability_refusal(
    headers: dict[str, dict], specs: dict[str, dict], sharding_flags: Sequence[str]
) -> str | None:
    """Why these runs are not comparable, or None when they are."""
    names = list(headers)
    first = headers[names[0]]
    for field in MUST_MATCH:
        values = {name: headers[name].get(field) for name in names}
        if len(set(map(repr, values.values()))) > 1:
            return (
                f"the logs disagree on {field}, so they differ in more than sharding: "
                + ", ".join(f"{name}={values[name]!r}" for name in names)
            )
    digests = {name: str(headers[name].get("config_sha256")) for name in names}
    if digests["replicated"] != digests["replicated_repeat"]:
        return (
            f"the two replicated runs have different config_sha256 ({digests['replicated'][:12]} against "
            f"{digests['replicated_repeat'][:12]}), so their difference is a comparison of two configurations "
            f"rather than the floor one configuration repeats to"
        )
    if digests["sharded"] == digests["replicated"]:
        return (
            f"the sharded and replicated runs share config_sha256 {digests['sharded'][:12]}, but the sharding "
            f"configuration is supposed to sit inside that digest. Sharded and replicated optimizer state are "
            f"not interchangeable on disk, so an equal digest means each path can be resumed from the other's "
            f"checkpoint and be told it is fine -- fix that before measuring anything"
        )
    refusal = spec_refusal(specs["sharded"], specs["replicated"], sharding_flags)
    if refusal is not None:
        return refusal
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
    p.add_argument("--sharded-spec", type=Path, required=True, help="Launch spec of the sharded run")
    p.add_argument("--replicated-spec", type=Path, required=True, help="Launch spec of the replicated run")
    p.add_argument("--sharding-flags", required=True, metavar="'FLAGS'",
                   help="The trainer flags enabling sharding, as one shell-quoted string. The two specs' "
                        "trainer arguments must differ by exactly these tokens.")
    p.add_argument("--out", type=Path, required=True, help="Receipt path; a .sha256 sidecar is written beside it")
    args = p.parse_args()

    logs = {"sharded": args.sharded, "replicated": args.replicated, "replicated_repeat": args.replicated_repeat}
    headers: dict[str, dict] = {}
    losses: dict[str, dict[int, float]] = {}
    for name, path in logs.items():
        headers[name], losses[name] = read_step_log(path)
        print(f"  {name:19s} {len(losses[name])} steps, commit {str(headers[name].get('git_commit'))[:12]}, "
              f"tier {headers[name].get('scale_tier')}, world size {headers[name].get('world_size')}")

    specs = {
        "sharded": json.loads(args.sharded_spec.read_text(encoding="utf-8")),
        "replicated": json.loads(args.replicated_spec.read_text(encoding="utf-8")),
    }
    sharding_flags = shlex.split(args.sharding_flags)
    refusal = comparability_refusal(headers, specs, sharding_flags)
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
        "sharding_flags_declared": sharding_flags,
        "configurations_differ_only_in_sharding": True,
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
