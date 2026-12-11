#!/usr/bin/env python
"""Summarize the capacity pilots' plateau readings from their milestone receipts.

Reports, per pilot, the marginal reusable gain per doubling of realized tokens fitted over the constant
learning-rate plateau, with two standard errors that bracket it: one from residual scatter about the fit, which
absorbs trend misspecification into the line, and one from second differences of the series, which counts
misspecification as noise. Neither is reliably the larger -- the ordering flips with the number of readouts -- so
the pair separations below are printed under both and the conservative figure is whichever gives the smaller
sigma. Also reports, for each pair, the gain difference at every realized-token count the two share on the
plateau.

The pairwise differences are printed as a range, not as a single margin, because a difference that swings by
several times the floor across a run's own plateau is a statement about each run's transient and not about
capacity. Read the per-run slopes for the capacity comparison and the range as the reason not to read a level.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.panmodal_arena.capacity_readout import (  # noqa: E402
    NESTED_WINDOW_REFUSAL,
    PLATEAU_LR_MULTIPLIER_MIN,
    fit_disjoint_log_windows,
    fit_marginal_gain,
    paired_plateau_differences,
    plateau_readouts,
    read_pilot_readouts,
)

SCHEMA = "capacity_pilot_plateau_readout"


def parse_run(spec: str) -> tuple[str, Path]:
    name, _, directory = spec.partition("=")
    if not name or not directory:
        raise SystemExit(f"--run wants name=directory, got {spec!r}")
    return name, Path(directory)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                   help="A pilot's name and its milestones directory; repeat once per pilot")
    p.add_argument("--out", type=Path, default=None, help="Write a JSON receipt with its sha256 sidecar")
    p.add_argument(
        "--windows",
        type=int,
        default=4,
        help="Disjoint equal-log2-width windows to fit each run within, over the token range every run shares. "
             "A whole-plateau fit says what a run's average slope was; these say whether a gap between two runs "
             "is moving, which a sequence of growing windows cannot. Below 2 the comparison is skipped.",
    )
    args = p.parse_args()

    runs = dict(parse_run(s) for s in args.run)
    readouts = {name: read_pilot_readouts(d) for name, d in runs.items()}

    fits: dict[str, dict[str, float | int]] = {}
    refused: dict[str, str] = {}
    print(f"Marginal reusable gain per doubling of realized tokens, fitted on readouts at "
          f"lr_multiplier >= {PLATEAU_LR_MULTIPLIER_MIN}:")
    for name, rs in readouts.items():
        try:
            fit = fit_marginal_gain(rs)
        except ValueError as exc:
            refused[name] = str(exc)
            print(f"  {name:20s} no fit: {exc}")
            continue
        fits[name] = {
            "marginal_gain_per_doubling": fit.slope_per_doubling,
            "stderr_residual": fit.stderr,
            "stderr_second_difference": fit.stderr_second_difference,
            "noise_sd_residual": fit.residual_rms,
            "noise_sd_second_difference": fit.noise_sd_second_difference,
            "n_plateau_readouts": fit.n_readouts,
            "n_readouts": len(rs),
        }
        print(f"  {name:20s} {fit.slope_per_doubling:+.4f} per doubling"
              f"   se {fit.stderr:.4f} (residual) to {fit.stderr_second_difference:.4f} (second difference)"
              f"   plateau {fit.n_readouts} of {len(rs)}")

    pairs_out: dict[str, dict[str, float | int]] = {}
    names = [n for n in readouts if n in fits]
    names_pairs = [n for n in readouts if n in fits]
    print("\nPair separations under both noise estimates; quote the smaller sigma:")
    for i, a in enumerate(names_pairs):
        for b in names_pairs[i + 1:]:
            gap = fits[a]["marginal_gain_per_doubling"] - fits[b]["marginal_gain_per_doubling"]
            sr = math.hypot(fits[a]["stderr_residual"], fits[b]["stderr_residual"])
            sd = math.hypot(fits[a]["stderr_second_difference"], fits[b]["stderr_second_difference"])
            r, d = abs(gap) / sr, abs(gap) / sd
            which = "residual" if r < d else "second difference"
            print(f"  {a:10s}-{b:12s} gap={gap:+.4f} per doubling   residual {r:5.1f}   "
                  f"second difference {d:5.1f}   quote {min(r, d):.1f} ({which})")

    print("\nPaired differences in reusable gain at shared plateau token counts:")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs = paired_plateau_differences(readouts[a], readouts[b])
            values = [v for _, v in pairs]
            key = f"{a}-{b}"
            pairs_out[key] = {
                "n_shared_plateau_readouts": len(pairs),
                "last_realized_tokens": pairs[-1][0],
                "last_difference": pairs[-1][1],
                "min_difference": min(values),
                "max_difference": max(values),
            }
            print(f"  {key:28s} last={pairs[-1][1]:+.6f} at {pairs[-1][0] / 1e9:.3f}G"
                  f"   range=[{min(values):+.6f}, {max(values):+.6f}] over {len(pairs)} readouts")

    windows_out: dict[str, object] = {}
    if len(names) >= 2 and args.windows >= 2:
        w = fit_disjoint_log_windows({n: readouts[n] for n in names}, args.windows)
        print(f"\nSlope within each of {w.n_windows} disjoint windows over the shared range "
              f"{w.edges[0] / 1e9:.2f}G to {w.edges[-1] / 1e9:.2f}G tokens ({w.doublings:.2f} doublings):")
        per_run: dict[str, list[float | None]] = {}
        for name in names:
            cells, slopes = [], []
            for fit in w.fits[name]:
                cells.append("     --     " if fit is None
                             else f"{fit.slope_per_doubling:+.4f}+-{fit.stderr:.4f}")
                slopes.append(None if fit is None else fit.slope_per_doubling)
            per_run[name] = slopes
            print(f"  {name:12s} " + "  ".join(cells))

        print("\nWhether each pair's gap moves from its first fitted window to its last, at the sigma that "
              "makes the move least significant:")
        changes: dict[str, dict[str, float | int]] = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                try:
                    ch = w.gap_change(a, b)
                except ValueError as exc:
                    print(f"  {a:10s}-{b:12s} no comparison: {exc}")
                    continue
                changes[f"{a}-{b}"] = {
                    "gap_first_window": ch.first,
                    "gap_last_window": ch.last,
                    "change": ch.change,
                    "sigma": ch.sigma,
                    "sigmas": ch.sigmas,
                    "detectable_at_3_sigma": ch.detectable_at_3_sigma,
                    "n_fitted_windows": ch.n_windows,
                }
                print(f"  {a:10s}-{b:12s} {ch.first:+.4f} -> {ch.last:+.4f}"
                      f"   change {ch.change:+.4f} +- {ch.sigma:.4f}   {ch.sigmas:.2f} sigma"
                      f"   (3 sigma would need {ch.detectable_at_3_sigma:.4f})")
        windows_out = {
            "n_windows": w.n_windows,
            "edges_realized_tokens": list(w.edges),
            "doublings": w.doublings,
            "slope_per_doubling_by_run": per_run,
            "gap_changes": changes,
            "nested_window_refusal": NESTED_WINDOW_REFUSAL,
        }

    if args.out is not None:
        digest = write_json_with_sha256(args.out, {
            "schema": SCHEMA,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "plateau_lr_multiplier_min": PLATEAU_LR_MULTIPLIER_MIN,
            "runs": {name: {"milestone_dir": str(runs[name]),
                            "n_plateau_readouts": len(plateau_readouts(readouts[name])),
                            **fits.get(name, {})} for name in readouts},
            "runs_without_a_fit": refused,
            "pairs": pairs_out,
            "disjoint_windows": windows_out,
        })
        print(f"\nwrote {args.out} ({digest[:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
