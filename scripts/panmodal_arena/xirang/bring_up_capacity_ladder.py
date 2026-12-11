#!/usr/bin/env python3
"""Bring up the three capacity ladder rungs, with the gates that must not be skipped.

The ladder is one controlled comparison across three model sizes, and it is the evidence the flagship's size
decision rests on. Two things have to happen before its first real token and both are easy to leave out when
the GPUs are idle and the sharding has just landed, so they are steps of this script rather than lines in a
checklist: the sharded path is shown to reproduce the replicated one, and every rung gets a watcher reporting
shared-memory headroom. Skipping either means not using this command.

The gates, in order, each refusing rather than warning:

1. **The pool.** The quota is re-read here rather than taken from a number written earlier, because it moves
   continuously: another agent's jobs start and finish between a plan and its execution. The ladder needs the
   full three rungs' cores at once -- a rung that queues has its start time set by someone else's turnover.
2. **The equality receipt.** A sharded run can diverge from a replicated one and still look like training,
   and this model puts about an eighth of its parameters under Muon, whose update orthogonalizes each matrix
   and so is not elementwise. A gradient sharded by flat buffer slices cannot compute it. The receipt must
   come from the same commit as the bundle, because an artifact that tests a change has to have been built
   after it. It must also carry the replicated path's own run-to-run difference, so the tolerance is judged
   against that floor instead of against a number someone chose. And it must record that the two runs' whole
   configurations differed by exactly the sharding flags -- not that their digests differed, which they do by
   construction, since the sharding configuration sits inside `config_sha256` so that a sharded checkpoint can
   never be offered to a replicated run -- and by the same flags this bring-up is about to pass.
3. **The specs.** Rendered from the committed templates with the sharding flags substituted, then validated by
   the launcher's own checks, which refuse an unfilled placeholder.

Only then are the jobs created, and a watcher is started per run before the script reports success.

The equality test cannot run at the largest rung: a replicated model of that size does not fit one card, which
is why sharding exists here. It runs at a rung where both paths fit, and that is what the receipt records.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import shlex
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

EQUALITY_RECEIPT_SCHEMA = "infosd_sharded_replicated_step_loss_equality"
SHARDING_PLACEHOLDER = "<MEMORY_SHARDING_FLAGS>"
RUNGS: tuple[str, ...] = ("half", "unit", "double")
# The rung the equality test may run at: the largest whose replicated path fits a single card.
EQUALITY_TEST_RUNGS: frozenset[str] = frozenset({"half", "unit"})
CORES_PER_NODE = 96
# Ingestion's own measured saturation. Above this its extra cores buy it nothing while costing the ladder
# wall clock, so the ladder has priority and an overshoot is reported as the reason the pool is short.
INGESTION_CORE_CEILING = 180


@dataclass(frozen=True)
class Quota:
    gpu_used: int
    gpu_total: int
    cpu_used: int
    cpu_total: int

    @property
    def gpu_free(self) -> int:
        return self.gpu_total - self.gpu_used

    @property
    def cpu_free(self) -> int:
        return self.cpu_total - self.cpu_used


def parse_quota(text: str) -> Quota:
    """The queue's GPU and core use, from the status line that carries it.

    Raises when the line is absent rather than defaulting, because every gate below reads these numbers and a
    zero would read as an empty queue.
    """
    m = re.search(r"GPU=(\d+)/(\d+).*?CPU=(\d+)/(\d+)", text, re.S)
    if m is None:
        raise ValueError("the cluster status carries no 'GPU=u/t ... CPU=u/t' quota line")
    return Quota(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))


def capacity_refusal(quota: Quota, *, nodes_per_rung: int, rungs: int, ingestion_ceiling: int) -> str | None:
    """Why the pool cannot take the whole ladder at once, or None when it can."""
    need_gpu = rungs * nodes_per_rung * 8
    need_cpu = rungs * nodes_per_rung * CORES_PER_NODE
    if quota.gpu_free >= need_gpu and quota.cpu_free >= need_cpu:
        return None
    parts = []
    if quota.gpu_free < need_gpu:
        parts.append(f"{need_gpu} GPUs needed, {quota.gpu_free} free")
    if quota.cpu_free < need_cpu:
        parts.append(f"{need_cpu} cores needed, {quota.cpu_free} free")
    over = quota.cpu_used - ingestion_ceiling
    where = (
        f"other work holds {quota.cpu_used} cores, {over} above ingestion's {ingestion_ceiling}-core ceiling, "
        f"so ask for it to shed rather than reshaping the ladder"
        if over > 0
        else f"other work holds {quota.cpu_used} cores, at or below ingestion's {ingestion_ceiling}-core ceiling"
    )
    return f"the pool cannot take the ladder at once: {'; '.join(parts)}. {where}"


def equality_refusal(
    doc: object, *, bundle_commit: str, tolerance: float, min_steps: int, sharding_flags: Sequence[str]
) -> str | None:
    """Why the equality receipt does not license a sharded run, or None when it does."""
    if not isinstance(doc, dict):
        return "the equality receipt is not a JSON object"
    if doc.get("schema") != EQUALITY_RECEIPT_SCHEMA:
        return f"the equality receipt's schema is {doc.get('schema')!r}, not {EQUALITY_RECEIPT_SCHEMA!r}"
    rung = doc.get("rung")
    if rung not in EQUALITY_TEST_RUNGS:
        return (
            f"the equality test ran at rung {rung!r}; it has to run at one of {sorted(EQUALITY_TEST_RUNGS)}, "
            f"where the replicated path fits a single card and so can be compared against at all"
        )
    commit = str(doc.get("training_git_commit", ""))
    if commit != bundle_commit:
        return (
            f"the equality receipt was produced at commit {commit[:12] or '<none>'} and the bundle is "
            f"{bundle_commit[:12]}: an artifact that tests a change has to have been built after it"
        )
    if doc.get("configurations_differ_only_in_sharding") is not True:
        return (
            "the equality receipt does not record that the two runs' configurations differed only in the "
            "sharding flags. A receipt that only compared digests cannot say that, and a digest difference is "
            "expected here rather than informative"
        )
    tested = list(doc.get("sharding_flags_declared") or [])
    if sorted(tested) != sorted(sharding_flags):
        return (
            f"the equality test was run with sharding flags {tested} and this bring-up passes "
            f"{list(sharding_flags)}; the ladder would run a configuration that was never compared"
        )
    steps = int(doc.get("n_steps_compared", 0))
    if steps < min_steps:
        return f"the equality test compared {steps} steps; at least {min_steps} are required"
    floor = doc.get("max_abs_loss_difference_replicated_vs_replicated")
    if floor is None:
        return (
            "the equality receipt carries no replicated-against-replicated difference, so its tolerance "
            "cannot be judged against the floor the hardware already imposes"
        )
    observed = doc.get("max_abs_loss_difference_sharded_vs_replicated")
    if observed is None:
        return "the equality receipt carries no sharded-against-replicated difference"
    if float(observed) > tolerance:
        return (
            f"the sharded path's per-step loss differs from the replicated path by up to {float(observed):.3e}, "
            f"above the {tolerance:.3e} allowed (the replicated path's own run-to-run floor is {float(floor):.3e})"
        )
    return None


def render_spec(spec: dict, sharding_flags: Sequence[str]) -> dict:
    """The spec with the sharding placeholder replaced by the flags, refusing a template that has none."""
    args = list(spec["trainer_args"])
    if SHARDING_PLACEHOLDER not in args:
        raise ValueError(
            f"{spec.get('run_dir')!r} carries no {SHARDING_PLACEHOLDER} to fill: either it was already "
            f"rendered, in which case do not render it twice, or the template has drifted"
        )
    i = args.index(SHARDING_PLACEHOLDER)
    rendered = dict(spec)
    rendered["trainer_args"] = [*args[:i], *sharding_flags, *args[i + 1:]]
    return rendered


COMPUTE = str(Path.home() / "compute/bin/compute")
LAUNCHER = REPO_ROOT / "scripts/panmodal_arena/xirang/launch_flagship_job.py"
WATCHER = REPO_ROOT / "scripts/cluster_ops/watch_milestone_eval_requests.py"
SPEC_TEMPLATE = "scripts/panmodal_arena/xirang/capacity_ladder_{rung}_launch_spec.json"


def rung_for_scale_tier(tier: str) -> str | None:
    """The ladder rung a scale tier belongs to, read from the committed specs rather than a second table.

    The specs are where a rung's size is decided, so a mapping written here as well could disagree with them.
    Returns None for a tier no rung uses, which is how a step log from an unrelated run is caught.
    """
    for rung in RUNGS:
        args = json.loads((REPO_ROOT / SPEC_TEMPLATE.format(rung=rung)).read_text(encoding="utf-8"))["trainer_args"]
        if "--scale-tier" in args and args[args.index("--scale-tier") + 1] == tier:
            return rung
    return None


def read_quota() -> Quota:
    out = subprocess.run([COMPUTE, "xirang", "status"], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"compute xirang status failed (rc={out.returncode}): {out.stderr.strip()[-300:]}")
    quota = parse_quota(out.stdout)
    # The raw line beside the verdict, because a parsed number with no source cannot be checked afterwards.
    for line in out.stdout.splitlines():
        if "GPU=" in line and "CPU=" in line:
            print(f"  quota line: {line.strip()}")
    return quota


def start_headroom_watcher(
    *, rung: str, run_dir: str, bundle: str, shm_size_gib: float, log_dir: Path, python: str
) -> None:
    """Start one rung's watcher and prove it started, rather than assuming a spawned process is running.

    Discovery only: these rungs write no milestone checkpoints, because an epoch plan forces that cadence to
    zero, so there is nothing to evaluate. What is wanted is the headroom report, and a watcher that also
    submitted jobs would be submitting them against a run that cannot produce them.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"capacity_ladder_{rung}_headroom.log"
    stderr = log_dir / f"capacity_ladder_{rung}_headroom.stderr"
    cmd = [
        python, "-u", str(WATCHER),
        "--run-dir", run_dir,
        "--bundle", bundle,
        "--log", str(log),
        "--shm-size-gib", f"{shm_size_gib:g}",
        "--interval", "600",
        "--dry-run",
    ]
    with stderr.open("a", encoding="utf-8") as err:
        proc = subprocess.Popen(cmd, stdout=err, stderr=err, start_new_session=True, cwd=str(REPO_ROOT))
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"the {rung} watcher exited with rc={proc.returncode} before reporting; see {stderr}"
            )
        if log.exists() and "start pid=" in log.read_text(encoding="utf-8", errors="replace"):
            print(f"  {rung}: headroom watcher reporting to {log}")
            return
        time.sleep(2.0)
    proc.terminate()
    raise RuntimeError(
        f"the {rung} watcher wrote no start line to {log} within 60s; it is not reporting, so the rung would "
        f"run unobserved. See {stderr}"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sharding-flags", required=True, metavar="'FLAGS'",
                   help=f"The trainer flags enabling memory sharding, as one shell-quoted string, e.g. "
                        f"'--shard-optimizer-state --shard-degree 8'. One string rather than a repeated "
                        f"argument because a repeated one cannot carry a value that begins with a dash. "
                        f"Replaces {SHARDING_PLACEHOLDER} in every rung's spec.")
    p.add_argument("--equality-receipt", type=Path, required=True,
                   help="JSON receipt of the per-step loss comparison between the sharded and replicated "
                        "paths, as written by compare_sharded_replicated_step_losses.py")
    p.add_argument("--bundle", required=True, help="Code bundle, relative to the shared storage root")
    p.add_argument("--bundle-commit", required=True, help="Full commit the bundle was built from")
    p.add_argument("--nodes-per-rung", type=int, default=2, help="Nodes per rung; 8 GPUs and 96 cores each")
    p.add_argument("--shm-size-gib", type=float, default=480.0, help="Each node's /dev/shm, for the headroom report")
    p.add_argument("--loss-tolerance", type=float, default=1e-6,
                   help="Largest per-step loss difference accepted between the sharded and replicated paths. A "
                        "choice, not a derivation: judge it against the replicated path's own run-to-run floor, "
                        "which the receipt must carry and this script prints.")
    p.add_argument("--min-equality-steps", type=int, default=20,
                   help="Fewest steps the comparison must cover; divergence from a sharded reduction grows with "
                        "steps rather than appearing at the first")
    p.add_argument("--ingestion-core-ceiling", type=int, default=INGESTION_CORE_CEILING)
    p.add_argument("--render-dir", type=Path, default=Path.home() / "flagship_watch/ladder_specs",
                   help="Where rendered specs are written; outside the repository, as they are run inputs")
    p.add_argument("--watcher-log-dir", type=Path, default=Path.home() / "flagship_watch")
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()
    sharding_flags = shlex.split(args.sharding_flags)
    if not sharding_flags:
        print("REFUSED: --sharding-flags is empty, so the rungs would run unsharded under a sharded receipt",
              file=sys.stderr)
        return 1

    print("1. the pool")
    quota = read_quota()
    refusal = capacity_refusal(
        quota, nodes_per_rung=args.nodes_per_rung, rungs=len(RUNGS),
        ingestion_ceiling=args.ingestion_core_ceiling,
    )
    if refusal is not None:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 1
    print(f"  {quota.gpu_free} GPUs and {quota.cpu_free} cores free; the ladder needs "
          f"{len(RUNGS) * args.nodes_per_rung * 8} and {len(RUNGS) * args.nodes_per_rung * CORES_PER_NODE}")

    print("2. the equality receipt")
    doc = json.loads(args.equality_receipt.read_text(encoding="utf-8"))
    refusal = equality_refusal(
        doc, bundle_commit=args.bundle_commit, tolerance=args.loss_tolerance,
        min_steps=args.min_equality_steps, sharding_flags=sharding_flags,
    )
    if refusal is not None:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 1
    observed = float(doc["max_abs_loss_difference_sharded_vs_replicated"])
    floor = float(doc["max_abs_loss_difference_replicated_vs_replicated"])
    print(f"  rung {doc['rung']}, {doc['n_steps_compared']} steps: sharded against replicated {observed:.3e}, "
          f"replicated against itself {floor:.3e}, tolerance {args.loss_tolerance:.3e}")
    if observed > floor and floor > 0.0:
        print(f"  the sharded path differs {observed / floor:.1f} times more than the hardware's own floor; "
              f"read that ratio rather than the tolerance")

    print("3. the specs")
    args.render_dir.mkdir(parents=True, exist_ok=True)
    rendered_paths: dict[str, Path] = {}
    for rung in RUNGS:
        template = json.loads((REPO_ROOT / SPEC_TEMPLATE.format(rung=rung)).read_text(encoding="utf-8"))
        spec = render_spec(template, sharding_flags)
        if spec["nnodes"] != args.nodes_per_rung:
            # Said rather than done quietly: the committed template is the record of what was planned, and a
            # bring-up that reshapes it should leave the difference in the log it prints.
            print(f"  {rung}: the template says {spec['nnodes']} nodes and this bring-up was asked for "
                  f"{args.nodes_per_rung}; using {args.nodes_per_rung}")
            spec["nnodes"] = args.nodes_per_rung
        path = args.render_dir / f"capacity_ladder_{rung}_rendered.json"
        path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        rendered_paths[rung] = path
        print(f"  {rung}: {spec['nnodes']} nodes, {spec['nnodes'] * CORES_PER_NODE} cores -> {path}")

    print("4. the jobs")
    for rung, path in rendered_paths.items():
        out = subprocess.run(
            [args.python, str(LAUNCHER), "create",
             "--name", f"infosd-capacity-ladder-{rung}",
             "--nodes", str(args.nodes_per_rung),
             "--spec", str(path),
             "--bundle", args.bundle,
             "--description", f"InfoSD capacity ladder {rung} rung"],
            capture_output=True, text=True, check=False, cwd=str(REPO_ROOT),
        )
        if out.returncode != 0:
            print(f"REFUSED: creating the {rung} rung failed (rc={out.returncode}): "
                  f"{out.stderr.strip()[-500:]}", file=sys.stderr)
            return 1
        print(f"  {rung}: created")

    print("5. the headroom watchers")
    for rung, path in rendered_paths.items():
        spec = json.loads(path.read_text(encoding="utf-8"))
        start_headroom_watcher(
            rung=rung, run_dir=spec["run_dir"], bundle=args.bundle,
            shm_size_gib=args.shm_size_gib, log_dir=args.watcher_log_dir, python=args.python,
        )

    print(f"\nthe ladder is up: {len(RUNGS)} rungs, each with a headroom watcher reporting every 10 minutes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
