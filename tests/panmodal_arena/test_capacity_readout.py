"""Plateau-restricted capacity readings: the window, the refusals, and the pairing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.infosd.panmodal_arena.capacity_readout import (
    MIN_PLATEAU_READOUTS,
    Readout,
    fit_marginal_gain,
    paired_plateau_differences,
    plateau_readouts,
    read_pilot_readouts,
)


def write_milestone(
    directory: Path, *, step: int, tokens: int, reuse: float, lr: float, l_h: float = 3.9
) -> Path:
    """Write one milestone receipt shaped like a pilot's, splitting `reuse` across its two canonical gains."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"run_step_{step:07d}.json"
    path.write_text(
        json.dumps(
            {
                "schema": "flagship_milestone_archive",
                "run_id": "run",
                "global_step": step,
                "milestone": {
                    "realized_tokens_seen": tokens,
                    "delta_h_shared_cal": reuse - 0.03,
                    "delta_h_family": 0.03,
                    "delta_h_individual": 0.0,
                    "L_H": l_h,
                    "Delta_cal": 0.0,
                    "lr_multiplier": lr,
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def line_on_plateau(slope: float, *, n: int = 4, first_tokens: int = 2_000_000_000) -> list[Readout]:
    """`n` plateau readouts whose reusable gain lies exactly on a line of `slope` per doubling."""
    out = []
    for i in range(n):
        tokens = first_tokens * 2**i
        out.append(Readout(tokens, 0.4 + slope * i, 3.9, 1.0))
    return out


def test_plateau_fit_recovers_an_exact_slope_with_no_residual() -> None:
    fit = fit_marginal_gain(line_on_plateau(0.13))
    assert fit.slope_per_doubling == pytest.approx(0.13)
    assert fit.residual_rms == pytest.approx(0.0, abs=1e-12)
    assert fit.n_readouts == 4


def test_the_warmup_is_excluded_so_its_slope_does_not_enter_the_fit() -> None:
    """The lesson this module exists for: a mostly-warmup trajectory reports the ramp, not the model.

    The warmup here descends far more steeply than the plateau, as a learning-rate ramp does. A fit over
    every readout would return something between the two; the plateau fit must return the plateau's slope.
    """
    warmup = [Readout(250_000_000 * (i + 1), 0.05 + 0.40 * i, 3.9, 0.25 * (i + 1)) for i in range(3)]
    plateau = line_on_plateau(0.13)
    trajectory = warmup + plateau

    assert len(plateau_readouts(trajectory)) == len(plateau)
    assert fit_marginal_gain(trajectory).slope_per_doubling == pytest.approx(0.13)

    all_points = [Readout(r.realized_tokens, r.delta_h_reuse, r.l_h, 1.0) for r in trajectory]
    assert fit_marginal_gain(all_points).slope_per_doubling != pytest.approx(0.13, abs=0.01)


def test_a_plateau_too_short_for_an_uncertainty_is_refused() -> None:
    short = line_on_plateau(0.13, n=MIN_PLATEAU_READOUTS - 1)
    with pytest.raises(ValueError, match="at least 3 readouts at the constant learning rate"):
        fit_marginal_gain(short)


def test_a_trajectory_still_in_warmup_is_refused_rather_than_fitted() -> None:
    warmup_only = [Readout(250_000_000 * (i + 1), 0.05 + 0.1 * i, 3.9, 0.25) for i in range(8)]
    with pytest.raises(ValueError, match="this run has 0 of 8"):
        fit_marginal_gain(warmup_only)


def test_reusable_gain_is_read_as_the_canonical_sum(tmp_path: Path) -> None:
    write_milestone(tmp_path, step=250, tokens=3_000_000_000, reuse=0.47, lr=1.0)
    (readout,) = read_pilot_readouts(tmp_path)
    assert readout.delta_h_reuse == pytest.approx(0.47)
    assert readout.realized_tokens == 3_000_000_000
    assert readout.lr_multiplier == pytest.approx(1.0)


def test_readouts_come_back_ordered_by_realized_tokens(tmp_path: Path) -> None:
    write_milestone(tmp_path, step=500, tokens=4_000_000_000, reuse=0.50, lr=1.0)
    write_milestone(tmp_path, step=250, tokens=3_000_000_000, reuse=0.47, lr=1.0)
    assert [r.realized_tokens for r in read_pilot_readouts(tmp_path)] == [3_000_000_000, 4_000_000_000]


def test_two_different_readouts_at_one_token_count_are_refused(tmp_path: Path) -> None:
    """A directory holding two runs has no single trajectory through it, so reading one would be a fiction."""
    write_milestone(tmp_path, step=250, tokens=3_000_000_000, reuse=0.47, lr=1.0)
    write_milestone(tmp_path, step=251, tokens=3_000_000_000, reuse=0.49, lr=1.0)
    with pytest.raises(ValueError, match="two different readouts at 3000000000 realized tokens"):
        read_pilot_readouts(tmp_path)


def test_a_directory_without_readouts_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="holds no milestone readouts"):
        read_pilot_readouts(tmp_path)


def test_pairing_differences_only_at_shared_plateau_token_counts() -> None:
    left = line_on_plateau(0.13, n=4)
    right = line_on_plateau(0.09, n=3)
    pairs = paired_plateau_differences(left, right)
    assert [t for t, _ in pairs] == [r.realized_tokens for r in right]
    assert pairs[-1][1] == pytest.approx((0.4 + 0.13 * 2) - (0.4 + 0.09 * 2))


def test_pairing_runs_that_share_no_plateau_readout_is_refused() -> None:
    left = line_on_plateau(0.13, n=3, first_tokens=2_000_000_000)
    right = line_on_plateau(0.09, n=3, first_tokens=3_000_000_000)
    with pytest.raises(ValueError, match="share no plateau readout"):
        paired_plateau_differences(left, right)
