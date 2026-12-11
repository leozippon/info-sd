"""Capacity readings from flagship pilot milestone receipts, restricted to the constant-learning-rate plateau.

A pilot's in-loop readouts span a learning-rate warmup and then a plateau at the constant peak rate. Marginal
gain per token may only be compared across capacities on the plateau: during warmup every capacity follows the
same ramp, and the ramp dominates the trajectory. A fit over the whole trajectory of a run that is mostly
warmup returns the ramp's slope rather than the model's, and returns it nearly equal across capacities, so it
reports an absence of capacity effect that the window itself imposed. These helpers therefore restrict every
fit to the plateau and refuse to report one too short to carry an uncertainty.

Reusable gain follows the repository's convention, `delta_h_reuse = delta_h_shared_cal + delta_h_family`.
Because that sum equals `log2(20) - L_H_cal`, a fit to `L_H` carries the same information up to the calibration
error `Delta_cal` and is not independent evidence; `fit_marginal_gain` therefore reports the reusable gain only.

Two noise estimates are reported for every slope, because neither is clean and together they bracket the answer.
Residual scatter about the fitted line absorbs any trend misspecification into the fit; second differences of the
series -- the estimator `monitored_slope_noise` in `prequential_demand.py` applies to each gain component -- count
misspecification as noise, and equal spacing in tokens leaves a log-linear trend genuinely curved. Which of the two
is the larger is **not** a property of the estimators and must be read from the data every time: on four plateau
readouts the second-difference estimate was the larger, on six it was the smaller, and they converge from opposite
sides as readouts accumulate. Take the conservative figure as whichever gives the smaller significance.

One arithmetic trap, recorded because it nearly reached a report: do not combine the two gain components' separate
noise SDs in quadrature to reach the sum's. Both are read from one model at one evaluation and nothing establishes
that their noises are independent; apply the estimator to the summed series instead, which is what is fitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..core.notation import load_infosd_json

# A readout belongs to the plateau when the schedule's learning-rate multiplier has reached its constant peak.
# Compared against a tolerance rather than equality because the multiplier is written as a float.
PLATEAU_LR_MULTIPLIER_MIN: float = 0.999
# Fewest plateau readouts a slope may be fitted from. Two fit a line exactly and leave no residual; three leave
# one residual but no second difference. Four is the smallest that carries both estimates, and it is what
# `monitored_slope_noise` requires for the same reason.
MIN_PLATEAU_READOUTS: int = 4


@dataclass(frozen=True)
class Readout:
    """One in-loop readout of a pilot run."""

    realized_tokens: int
    delta_h_reuse: float
    l_h: float
    lr_multiplier: float


@dataclass(frozen=True)
class LineFit:
    """A straight-line fit of a readout series against log2 of realized tokens, with both noise estimates."""

    slope_per_doubling: float
    stderr: float
    residual_rms: float
    stderr_second_difference: float
    noise_sd_second_difference: float
    n_readouts: int


def read_pilot_readouts(milestone_dir: str | Path) -> tuple[Readout, ...]:
    """Read every milestone receipt in `milestone_dir`, ordered by realized tokens.

    Receipts are read through `load_infosd_json`, so legacy gain keys map to canonical ones. Raises when the
    directory holds no readouts, or when two receipts report the same realized-token count with different
    gains -- which would mean the directory mixes runs and no trajectory through it is a single run's.
    """
    d = Path(milestone_dir)
    by_tokens: dict[int, Readout] = {}
    for path in sorted(d.glob("*.json")):
        doc = load_infosd_json(path)
        milestone = doc.get("milestone") if isinstance(doc, dict) else None
        if not isinstance(milestone, dict):
            continue
        reuse = float(milestone["delta_h_shared_cal"]) + float(milestone["delta_h_family"])
        readout = Readout(
            realized_tokens=int(milestone["realized_tokens_seen"]),
            delta_h_reuse=reuse,
            l_h=float(milestone["L_H"]),
            lr_multiplier=float(milestone["lr_multiplier"]),
        )
        seen = by_tokens.get(readout.realized_tokens)
        if seen is not None and seen != readout:
            raise ValueError(
                f"{d} holds two different readouts at {readout.realized_tokens} realized tokens; "
                "a milestone directory must hold one run's trajectory"
            )
        by_tokens[readout.realized_tokens] = readout
    if not by_tokens:
        raise ValueError(f"{d} holds no milestone readouts")
    return tuple(by_tokens[t] for t in sorted(by_tokens))


def plateau_readouts(readouts: Sequence[Readout]) -> tuple[Readout, ...]:
    """The readouts taken at the constant peak learning rate."""
    return tuple(r for r in readouts if r.lr_multiplier >= PLATEAU_LR_MULTIPLIER_MIN)


def second_difference_noise_sd(values: Sequence[float]) -> float:
    """Noise SD from second differences, `var = 6 sigma^2` for independent noise; a straight trend cancels.

    The same estimator `monitored_slope_noise` applies per gain component in `prequential_demand.py`, applied
    here to the summed reusable gain instead, which is the series actually fitted. A test pins the two to the
    same value on one component so the formula cannot drift between them.
    """
    if len(values) < 4:
        raise ValueError(f"second differences need at least 4 values, got {len(values)}")
    seconds = [values[i] - 2.0 * values[i + 1] + values[i + 2] for i in range(len(values) - 2)]
    return math.sqrt(sum(s * s for s in seconds) / len(seconds) / 6.0)


def fit_marginal_gain(readouts: Sequence[Readout]) -> LineFit:
    """Fit reusable gain against log2 realized tokens over the plateau, in bits/res per doubling.

    Raises when the plateau holds fewer than `MIN_PLATEAU_READOUTS`, rather than returning a slope whose
    uncertainty cannot be estimated.
    """
    plateau = plateau_readouts(readouts)
    if len(plateau) < MIN_PLATEAU_READOUTS:
        raise ValueError(
            f"fitting a marginal gain needs at least {MIN_PLATEAU_READOUTS} readouts at the constant "
            f"learning rate; this run has {len(plateau)} of {len(readouts)}"
        )
    xs = [math.log2(r.realized_tokens) for r in plateau]
    ys = [r.delta_h_reuse for r in plateau]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        raise ValueError("every plateau readout is at the same token count; no slope is defined")
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    variance = sum(r * r for r in residuals) / (n - 2)
    spacing = [plateau[i + 1].realized_tokens - plateau[i].realized_tokens for i in range(n - 1)]
    if max(spacing) > 1.02 * min(spacing):
        raise ValueError(
            "plateau readouts are not equally spaced in realized tokens, which the second-difference noise "
            f"estimate requires; spacings range {min(spacing)} to {max(spacing)}"
        )
    noise_sd = second_difference_noise_sd(ys)
    return LineFit(
        slope_per_doubling=slope,
        stderr=math.sqrt(variance / sxx),
        residual_rms=math.sqrt(variance),
        stderr_second_difference=noise_sd / math.sqrt(sxx),
        noise_sd_second_difference=noise_sd,
        n_readouts=n,
    )


def paired_plateau_differences(
    left: Sequence[Readout], right: Sequence[Readout]
) -> tuple[tuple[int, float], ...]:
    """Reusable-gain differences `left - right` at the realized-token counts both runs have on the plateau.

    Pilots sharing a batch and token target land their readouts on the same token grid, so differencing them
    pointwise removes the trajectory they have in common. Raises when the two share no plateau readout.
    """
    by_tokens = {r.realized_tokens: r.delta_h_reuse for r in plateau_readouts(right)}
    pairs = tuple(
        (r.realized_tokens, r.delta_h_reuse - by_tokens[r.realized_tokens])
        for r in plateau_readouts(left)
        if r.realized_tokens in by_tokens
    )
    if not pairs:
        raise ValueError("the two runs share no plateau readout at a common realized-token count")
    return pairs
