"""Plateau-restricted capacity readings: the window, the two noise estimates, the refusals, and the pairing."""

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
    second_difference_noise_sd,
)
from src.infosd.panmodal_arena.prequential_demand import monitored_slope_noise

SPACING = 295_337_168  # the pilots' own readout spacing in realized tokens, 250 steps apart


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


def plateau_line(slope: float, *, n: int = 4, first_tokens: int = 2_658_034_512) -> list[Readout]:
    """`n` equally spaced plateau readouts lying exactly on a line of `slope` per doubling of tokens."""
    out = []
    for i in range(n):
        tokens = first_tokens + i * SPACING
        out.append(Readout(tokens, 0.40 + slope * math.log2(tokens / first_tokens), 3.9, 1.0))
    return out


def test_plateau_fit_recovers_an_exact_slope() -> None:
    fit = fit_marginal_gain(plateau_line(0.13))
    assert fit.slope_per_doubling == pytest.approx(0.13)
    assert fit.residual_rms == pytest.approx(0.0, abs=1e-12)
    assert fit.n_readouts == 4


def test_second_differences_overstate_the_noise_of_an_exactly_log_linear_trend() -> None:
    """The limitation the module documents: equal spacing in tokens leaves a log trend genuinely curved.

    The series here has no noise at all, so a faithful estimate would be zero. Residual scatter about the fit
    gives zero; second differences do not, because they count the trend's own curvature.
    """
    fit = fit_marginal_gain(plateau_line(0.13))
    assert fit.residual_rms == pytest.approx(0.0, abs=1e-12)
    assert fit.noise_sd_second_difference > 1e-5
    assert fit.stderr_second_difference > fit.stderr


def test_the_second_difference_estimator_matches_the_established_one() -> None:
    """Pinned against `monitored_slope_noise` so the shared formula cannot drift between the two callers."""
    series = [0.4410, 0.4565, 0.4676, 0.4809, 0.4918, 0.5006, 0.5128, 0.5199]
    milestones = [
        {
            "realized_tokens_seen": 2_658_034_512 + i * SPACING,
            "global_step": 250 * (i + 1),
            "delta_h_shared_cal": v,
            "delta_h_family": 0.0,
        }
        for i, v in enumerate(series)
    ]
    established = monitored_slope_noise(milestones)["gains"]["delta_h_shared_cal"]["noise_sd_bits_per_res"]
    assert second_difference_noise_sd(series) == pytest.approx(established, rel=1e-12)


def test_the_warmup_is_excluded_so_its_slope_does_not_enter_the_fit() -> None:
    """The lesson this module exists for: a mostly-warmup trajectory reports the ramp, not the model."""
    first = 2_658_034_512 - 8 * SPACING
    warmup = [
        Readout(first + i * SPACING, 0.05 + 0.12 * i, 3.9, 0.123 * (i + 1)) for i in range(8)
    ]
    plateau = plateau_line(0.13)
    trajectory = warmup + plateau

    assert len(plateau_readouts(trajectory)) == len(plateau)
    plateau_fit = fit_marginal_gain(trajectory)
    assert plateau_fit.slope_per_doubling == pytest.approx(0.13)
    assert plateau_fit.residual_rms == pytest.approx(0.0, abs=1e-12)

    # Had the whole trajectory been treated as one regime, one line would have been asked to describe two. Its
    # slope is a blend and may land near either regime's by coincidence -- which is why the residual, not the
    # slope, is what tells you the window was wrong. Here it is larger by three orders of magnitude.
    as_if_all_plateau = [Readout(r.realized_tokens, r.delta_h_reuse, r.l_h, 1.0) for r in trajectory]
    whole = fit_marginal_gain(as_if_all_plateau)
    assert whole.residual_rms > 1000 * max(plateau_fit.residual_rms, 1e-9)


def test_a_plateau_too_short_for_both_estimates_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 4 readouts at the constant learning rate"):
        fit_marginal_gain(plateau_line(0.13, n=MIN_PLATEAU_READOUTS - 1))


def test_a_trajectory_still_in_warmup_is_refused_rather_than_fitted() -> None:
    warmup_only = [Readout(2_000_000_000 + i * SPACING, 0.05 + 0.1 * i, 3.9, 0.25) for i in range(8)]
    with pytest.raises(ValueError, match="this run has 0 of 8"):
        fit_marginal_gain(warmup_only)


def test_unequally_spaced_plateau_readouts_are_refused() -> None:
    """Second differences assume equal spacing; without it the estimate is not the one it claims to be."""
    rs = plateau_line(0.13, n=4)
    uneven = list(rs[:3]) + [Readout(rs[2].realized_tokens + 3 * SPACING, rs[3].delta_h_reuse, 3.9, 1.0)]
    with pytest.raises(ValueError, match="not equally spaced in realized tokens"):
        fit_marginal_gain(uneven)


def test_reusable_gain_is_read_as_the_canonical_sum(tmp_path: Path) -> None:
    write_milestone(tmp_path, step=250, tokens=3_000_000_000, reuse=0.47, lr=1.0)
    (readout,) = read_pilot_readouts(tmp_path)
    assert readout.delta_h_reuse == pytest.approx(0.47)
    assert readout.realized_tokens == 3_000_000_000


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
    left = plateau_line(0.13, n=4)
    right = plateau_line(0.09, n=3)
    pairs = paired_plateau_differences(left, right)
    assert [t for t, _ in pairs] == [r.realized_tokens for r in right]
    assert pairs[-1][1] == pytest.approx(left[2].delta_h_reuse - right[2].delta_h_reuse)


def test_pairing_runs_that_share_no_plateau_readout_is_refused() -> None:
    left = plateau_line(0.13, n=4, first_tokens=2_000_000_000)
    right = plateau_line(0.09, n=4, first_tokens=3_000_000_000)
    with pytest.raises(ValueError, match="share no plateau readout"):
        paired_plateau_differences(left, right)
