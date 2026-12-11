"""Plateau-restricted capacity readings: the window, the two noise estimates, the refusals, and the pairing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.infosd.panmodal_arena import capacity_readout  # noqa: E402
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


def straight_run(slope: float, *, n: int = 40, start_g: int = 10, intercept: float = 0.5) -> list[Readout]:
    """Readouts equally spaced in tokens whose reusable gain is exactly linear in log2 tokens."""
    out = []
    for k in range(n):
        tokens = (start_g + k) * 1_000_000_000
        out.append(Readout(
            realized_tokens=tokens,
            delta_h_reuse=intercept + slope * math.log2(tokens),
            l_h=math.log2(20) - (intercept + slope * math.log2(tokens)),
            lr_multiplier=1.0,
        ))
    return out


def test_disjoint_windows_are_equal_in_log_width_and_shared_by_every_run() -> None:
    runs = {"big": straight_run(0.10), "small": straight_run(0.06)}
    w = capacity_readout.fit_disjoint_log_windows(runs, 3)
    assert w.n_windows == 3 and len(w.edges) == 4
    widths = [math.log2(w.edges[i + 1] / w.edges[i]) for i in range(3)]
    assert max(widths) - min(widths) < 1e-12
    assert w.doublings == pytest.approx(math.log2(w.edges[-1] / w.edges[0]))
    # Every run is fitted on one set of edges, which is what makes a gap in one window comparable to another.
    for fits in w.fits.values():
        assert len(fits) == 3 and all(f is not None for f in fits)
    # A straight line has the same slope in every window, and each run recovers its own.
    for name, slope in (("big", 0.10), ("small", 0.06)):
        for f in w.fits[name]:
            assert f.slope_per_doubling == pytest.approx(slope, abs=1e-9)


def test_the_common_plateau_range_is_the_intersection_and_refuses_an_empty_one() -> None:
    short = straight_run(0.1, n=10)           # 10G to 19G
    long = straight_run(0.1, n=40)            # 10G to 49G
    lo, hi = capacity_readout.common_plateau_range({"short": short, "long": long})
    assert (lo, hi) == (10_000_000_000, 19_000_000_000)

    later = straight_run(0.1, n=10, start_g=100)
    with pytest.raises(ValueError, match="share no plateau range"):
        capacity_readout.common_plateau_range({"short": short, "later": later})
    with pytest.raises(ValueError, match="at least two runs"):
        capacity_readout.common_plateau_range({"only": short})
    ramping = [
        Readout(realized_tokens=t, delta_h_reuse=0.3, l_h=4.0, lr_multiplier=0.5)
        for t in (1_000_000_000, 2_000_000_000)
    ]
    with pytest.raises(ValueError, match="no plateau readout at all"):
        capacity_readout.common_plateau_range({"short": short, "ramping": ramping})


def test_a_window_too_sparse_to_carry_an_uncertainty_is_reported_as_unfitted() -> None:
    # Equal spacing in tokens puts fewer readouts in the early geometric windows, so sparsity is the norm
    # rather than an edge case, and it must read as absent rather than as a slope with no error bar.
    runs = {"a": straight_run(0.1, n=40, start_g=1), "b": straight_run(0.08, n=40, start_g=1)}
    w = capacity_readout.fit_disjoint_log_windows(runs, 5)
    assert w.fits["a"][0] is None
    assert any(f is not None for f in w.fits["a"])
    assert w.gaps("a", "b")[0] is None


def test_the_reported_sigma_is_the_one_that_makes_a_gap_least_significant() -> None:
    """The conservative bracket is the larger sigma; taking the smaller inflates every count from it."""
    wide_residual = capacity_readout.LineFit(
        slope_per_doubling=0.10, stderr=0.004, residual_rms=0.01,
        stderr_second_difference=0.001, noise_sd_second_difference=0.002, n_readouts=8,
    )
    wide_second = capacity_readout.LineFit(
        slope_per_doubling=0.06, stderr=0.001, residual_rms=0.003,
        stderr_second_difference=0.004, noise_sd_second_difference=0.008, n_readouts=8,
    )
    sigma = capacity_readout._conservative_pair_sigma(wide_residual, wide_second)
    # hypot(0.004, 0.001) == hypot(0.001, 0.004), so both brackets coincide here by construction.
    assert sigma == pytest.approx(math.hypot(0.004, 0.001))
    # Make them differ and the larger must win, whichever estimator it came from.
    narrow_second = capacity_readout.LineFit(
        slope_per_doubling=0.06, stderr=0.001, residual_rms=0.003,
        stderr_second_difference=0.0001, noise_sd_second_difference=0.0002, n_readouts=8,
    )
    assert capacity_readout._conservative_pair_sigma(wide_residual, narrow_second) == pytest.approx(
        math.hypot(0.004, 0.001)
    )
    flipped = capacity_readout.LineFit(
        slope_per_doubling=0.10, stderr=0.0001, residual_rms=0.001,
        stderr_second_difference=0.020, noise_sd_second_difference=0.04, n_readouts=8,
    )
    assert capacity_readout._conservative_pair_sigma(flipped, narrow_second) == pytest.approx(
        math.hypot(0.020, 0.0001)
    )


def test_a_gap_that_does_not_move_is_reported_as_not_moving() -> None:
    runs = {"big": straight_run(0.10), "small": straight_run(0.06)}
    w = capacity_readout.fit_disjoint_log_windows(runs, 3)
    change = w.gap_change("big", "small")
    assert change.first == pytest.approx(0.04, abs=1e-9)
    assert change.last == pytest.approx(0.04, abs=1e-9)
    assert change.change == pytest.approx(0.0, abs=1e-9)
    assert change.n_windows == 3
    # A straight line has no residual, so the comparison resolves an arbitrarily small change -- which is a
    # statement about noiseless synthetic data, and the point of reporting the resolvable size beside it.
    assert change.detectable_at_3_sigma == pytest.approx(3.0 * change.sigma)

    # A change needs two points to be a change, so a plateau too short to fill two windows is refused
    # rather than reported from the one window that happened to be fitted.
    too_short = {"a": straight_run(0.1, n=8), "b": straight_run(0.08, n=8)}
    narrow = capacity_readout.fit_disjoint_log_windows(too_short, 5)
    assert sum(1 for g in narrow.gaps("a", "b") if g is not None) < 2
    with pytest.raises(ValueError, match="at least two of the"):
        narrow.gap_change("a", "b")


def test_a_growing_window_cannot_report_the_slope_a_disjoint_window_reports() -> None:
    """The reason these windows are disjoint, asserted rather than left in prose.

    On a decelerating curve the cumulative fit keeps the early steep region in every later fit, so it reports a
    blend of the whole trajectory while the last disjoint window reports the trajectory's current slope.
    """
    # A curve built to a stated property rather than to a threshold: its slope halves from the first readout
    # to the last. Integrating a slope that falls linearly from s0 to s0/2 gives this gain.
    s0, n = 0.12, 40
    x0 = math.log2(10 * 1_000_000_000)
    x1 = math.log2((10 + n - 1) * 1_000_000_000)
    decelerating = []
    for k in range(n):
        tokens = (10 + k) * 1_000_000_000
        u = math.log2(tokens) - x0
        gain = s0 * (u - 0.25 * u * u / (x1 - x0))
        decelerating.append(Readout(
            realized_tokens=tokens, delta_h_reuse=gain,
            l_h=math.log2(20) - gain, lr_multiplier=1.0,
        ))
    w = capacity_readout.fit_disjoint_log_windows({"a": decelerating, "b": decelerating}, 3)
    last_window = w.fits["a"][-1]
    assert last_window is not None
    cumulative = capacity_readout.fit_marginal_gain(decelerating)
    assert cumulative.slope_per_doubling > last_window.slope_per_doubling
    # The construction fixes the size of the error, so the margin is derived rather than chosen: the mean slope
    # over the whole range is 0.75 * s0 and the final third's is about 0.58 * s0, so the cumulative fit
    # overstates the current slope by roughly 30 per cent.
    assert last_window.slope_per_doubling == pytest.approx(0.58 * s0, rel=0.05)
    assert cumulative.slope_per_doubling == pytest.approx(0.75 * s0, rel=0.05)
    assert cumulative.slope_per_doubling / last_window.slope_per_doubling > 1.2

    clause = "nested cumulative fits cannot show that the gap"
    assert clause in capacity_readout.NESTED_WINDOW_REFUSAL
    assert "disjoint and equal in width in log2 realized tokens" in capacity_readout.NESTED_WINDOW_REFUSAL
