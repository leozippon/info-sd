"""CPU tests for the supply-side capacity gates: plateau recomputation, ladder comparability, P* refusal."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.closed_loop.alignment import (
    AlignmentRunConfig,
    compute_theoretical_p_star,
    run_alignment_experiment,
)
from src.infosd.closed_loop.backbone import (
    check_ladder_lr_comparability,
    compute_width_scaled_lr,
    width_law_lr_multiplier,
)
from src.infosd.closed_loop.data import ClosedLoopCorpus
from src.infosd.closed_loop.supply import (
    HEAD_DOMINATED_FRACTION,
    PLATEAU_ABS_TOL_BPP,
    PLATEAU_REL_TOL,
    SUPPLY_STATUS_SCHEMA,
    ZERO_RULE_HEADROOM_MIN,
    SupplyCalibrationConfig,
    evaluate_plateau,
    evaluate_supply_receipt,
    extract_budget_matched_c,
    require_comparable_supply_ladder,
    run_supply_calibration,
)


def make_supply_receipt(
    *,
    n_layers: int = 1,
    c_inf: float = 1.0,
    late_gain: float = 0.0,
    headroom: float = 20.0,
    lr_scaling_mode: str | None = "smooth_width",
    lr_mult: float = 1.0,
    non_core_fraction: float = 0.01,
    stored_converged: bool | None = None,
    trajectory: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a synthetic supply receipt with a prescribed last-doubling gain and zero-rule headroom."""
    p_total = 100_000
    peak_lr = compute_width_scaled_lr(32 * n_layers, "mlm_15", lr_mult=lr_mult)[0]
    if trajectory is None:
        trajectory = [
            {"epoch": 50, "c": c_inf * (1.0 - late_gain), "global_step": 50},
            {"epoch": 100, "c": c_inf, "global_step": 100},
        ]
    doc: dict[str, Any] = {
        "experiment": "supply_capacity_calibration",
        "objective": "mlm_15",
        "n_layers": n_layers,
        "P": p_total,
        "P_core": int(round(p_total * (1.0 - non_core_fraction))),
        "D": 1_000_000,
        "H_0": c_inf * headroom * float(p_total) / 1_000_000.0,
        "c_inf": c_inf,
        "peak_lr": peak_lr,
        "max_epochs_budget": 100,
        "trajectory": trajectory,
    }
    if lr_scaling_mode is not None:
        doc["lr_scaling_mode"] = lr_scaling_mode
    if stored_converged is not None:
        doc["converged_plateau"] = stored_converged
    return doc


def verified_supply_status(**kwargs: Any) -> dict[str, Any]:
    """Passing stamp for one synthetic plateaued, high-headroom receipt."""
    doc = make_supply_receipt(**kwargs)
    return require_comparable_supply_ladder(
        [evaluate_supply_receipt(doc, source="supply_synthetic.json")], ladder="supply_c_test"
    )


def test_stale_plateau_flag_is_recomputed_not_trusted() -> None:
    """Verify a receipt claiming convergence while still gaining over its last doubling is re-judged."""
    doc = make_supply_receipt(c_inf=4.0, late_gain=0.12, headroom=20.0, stored_converged=True)
    v = evaluate_supply_receipt(doc, source="supply_stale.json")
    assert v["stored_converged_plateau"] is True
    assert v["converged_plateau"] is False
    assert v["stale_converged_flag"] is True
    assert v["capacity_status"] == "budget_limited"
    assert v["late_c_rel_gain"] == pytest.approx(0.12, abs=1e-9)
    assert v["failed_conditions"] == ["converged_plateau"]

    # Stored tolerances, when present, are the ones the verdict is re-derived under.
    loose = dict(doc, plateau_rel_tol=0.20)
    assert evaluate_supply_receipt(loose, source="supply_loose.json")["converged_plateau"] is True


def test_unevaluable_trajectory_is_refused_rather_than_assumed_converged() -> None:
    """Verify a receipt whose trajectory spans no epoch doubling is refused even with the provisional opt-in."""
    short = make_supply_receipt(stored_converged=True, trajectory=[{"epoch": 100, "c": 1.0}])
    v = evaluate_supply_receipt(short, source="supply_short.json")
    assert v["capacity_status"] == "unevaluable"
    assert v["converged_plateau"] is False
    assert v["failed_conditions"] == ["evaluable_trajectory"]
    for allow in (False, True):
        with pytest.raises(ValueError, match="evaluable_trajectory"):
            require_comparable_supply_ladder([v], ladder="supply_c_short", allow_provisional_c=allow)

    assert evaluate_plateau([])["capacity_status"] == "unevaluable"
    with pytest.raises(ValueError, match="no c_inf"):
        evaluate_supply_receipt({"experiment": "supply_capacity_calibration"}, source="supply_empty.json")
    with pytest.raises(ValueError, match="expected 'supply_capacity_calibration'"):
        evaluate_supply_receipt({"experiment": "something_else", "c_inf": 1.0}, source="supply_wrong.json")


def test_budget_matched_c_never_extrapolates_from_a_stale_flag() -> None:
    """Verify c_eff_150ep is not filled from the final value of a run that only claims to have plateaued."""
    traj = [{"epoch": 10, "c": 0.5, "global_step": 250}, {"epoch": 20, "c": 0.9, "global_step": 500}]
    stale = make_supply_receipt(c_inf=0.9, stored_converged=True, trajectory=traj)
    stale["steps_per_epoch"] = 25
    stale["c_eff_150ep"] = 0.9
    assert extract_budget_matched_c(stale)["c_eff_150ep"] is None
    # The runner's own trajectory path still honours an explicitly passed verdict.
    assert extract_budget_matched_c(traj, steps_per_epoch=25, converged_plateau=True)["c_eff_150ep"] == pytest.approx(0.9)


def test_zero_rule_headroom_bar_refuses_a_half_memorized_pool() -> None:
    """Verify D*H_0/(c*P) below the bar is refused and waivable only through the explicit opt-in."""
    low = evaluate_supply_receipt(
        make_supply_receipt(c_inf=4.0, late_gain=0.0, headroom=2.2), source="supply_low_headroom.json"
    )
    assert low["converged_plateau"] is True
    assert low["zero_rule_headroom"] == pytest.approx(2.2, rel=1e-6)
    assert low["failed_conditions"] == ["zero_rule_headroom"]
    with pytest.raises(ValueError, match="zero_rule_headroom"):
        require_comparable_supply_ladder([low], ladder="supply_c_low")

    stamp = require_comparable_supply_ladder([low], ladder="supply_c_low", allow_provisional_c=True)
    assert stamp["provisional"] is True
    assert stamp["capacity_status"] == "provisional_budget_limited"
    assert len(stamp["waived_conditions"]) == 1

    ok = evaluate_supply_receipt(
        make_supply_receipt(c_inf=4.0, headroom=ZERO_RULE_HEADROOM_MIN + 1.0), source="supply_ok.json"
    )
    assert ok["failed_conditions"] == []
    assert require_comparable_supply_ladder([ok], ladder="supply_c_ok")["provisional"] is False


def test_ladder_refuses_mixed_lr_modes_and_rising_multipliers() -> None:
    """Verify one LR mode and one documented multiplier rule are required across a ladder's rungs."""
    assert width_law_lr_multiplier(compute_width_scaled_lr(256, "ar", lr_mult=0.5)[0], 8, "ar") == pytest.approx(0.5)

    def rung(n_layers: int, mode: str, mult: float) -> dict[str, Any]:
        return {"source": f"L{n_layers}", "n_layers": n_layers, "lr_scaling_mode": mode, "lr_mult_vs_width_law": mult}

    assert check_ladder_lr_comparability(
        [rung(2, "smooth_width", 1.0), rung(8, "smooth_width", 1.0)], ladder="ok"
    )["lr_multiplier_rule"] == "constant"

    with pytest.raises(ValueError, match="mixes LR scaling modes"):
        check_ladder_lr_comparability([rung(2, "smooth_width", 1.0), rung(8, "table", 1.0)], ladder="mixed")
    with pytest.raises(ValueError, match="not constant across rungs"):
        check_ladder_lr_comparability([rung(2, "table", 1.0), rung(8, "table", 0.5)], ladder="cut")
    # The AR supply ladder's realized pattern: width-law rungs at L2-L6, a table rung at half LR at L8.
    with pytest.raises(ValueError, match="mixes LR scaling modes"):
        check_ladder_lr_comparability(
            [rung(2, "smooth_width", 1.0), rung(6, "smooth_width", 1.0), rung(8, "table", 0.5)],
            ladder="supply_c_ar",
        )

    # A calibrated LR table may vary the multiplier with depth, but never upward.
    assert check_ladder_lr_comparability(
        [rung(1, "table", 1.5), rung(4, "table", 1.0), rung(8, "table", 0.5)],
        ladder="table",
        allow_monotone_multiplier=True,
    )["lr_multiplier_rule"] == "monotone_non_increasing"
    with pytest.raises(ValueError, match="rises with depth"):
        check_ladder_lr_comparability(
            [rung(4, "table", 0.5), rung(8, "table", 1.0)], ladder="table", allow_monotone_multiplier=True
        )
    with pytest.raises(ValueError, match="missing LR provenance"):
        check_ladder_lr_comparability(
            [evaluate_supply_receipt(make_supply_receipt(lr_scaling_mode=None), source="stale.json")],
            ladder="stale",
        )


def test_ladder_refuses_incomparable_parameter_accounting() -> None:
    """Verify a shrinking head fraction across rungs cannot be read as a capacity gain."""
    wide_head = [
        evaluate_supply_receipt(
            make_supply_receipt(n_layers=4, c_inf=1.0, non_core_fraction=0.38), source="vq_L4.json"
        ),
        evaluate_supply_receipt(
            make_supply_receipt(n_layers=4, c_inf=1.46, non_core_fraction=0.214), source="vq_L6.json"
        ),
    ]
    with pytest.raises(ValueError, match="non-core parameter fraction spans"):
        require_comparable_supply_ladder(wide_head, ladder="supply_c_vq")

    # The aa20 ladder's embedding-fraction drift (2.5% -> 0.1%) is well inside the limit.
    aa20 = [
        evaluate_supply_receipt(make_supply_receipt(n_layers=2, non_core_fraction=0.0245), source="aa20_L2.json"),
        evaluate_supply_receipt(make_supply_receipt(n_layers=2, non_core_fraction=0.0010), source="aa20_L10.json"),
    ]
    assert require_comparable_supply_ladder(aa20, ladder="supply_c_aa20")["non_core_fraction_spread"] < 0.05


def test_p_star_requires_a_verified_supply_status() -> None:
    """Verify P* and eta refuse an unverified c and carry the provisional stamp when one was waived."""
    with pytest.raises(ValueError, match=SUPPLY_STATUS_SCHEMA):
        compute_theoretical_p_star(k_reuse_bits=1.0e6, c_inf_bits_per_param=1.0, supply_status={})
    with pytest.raises(ValueError, match=SUPPLY_STATUS_SCHEMA):
        compute_theoretical_p_star(
            k_reuse_bits=1.0e6, c_inf_bits_per_param=1.0, supply_status={"provisional": False}
        )

    good = compute_theoretical_p_star(
        k_reuse_bits=1.0e6,
        c_inf_bits_per_param=1.0,
        supply_status=verified_supply_status(c_inf=1.0),
        p_model=2.0e6,
    )
    assert good["P_star"] == pytest.approx(1.0e6)
    assert good["eta"] == pytest.approx(2.0)
    assert good["c_inf_status"] == "converged_plateau"
    assert good["c_inf_provisional"] is False

    low = evaluate_supply_receipt(make_supply_receipt(c_inf=4.0, headroom=2.2), source="low.json")
    prov = compute_theoretical_p_star(
        k_reuse_bits=1.0e6,
        c_inf_bits_per_param=4.0,
        supply_status=require_comparable_supply_ladder(
            [low], ladder="supply_c_low", allow_provisional_c=True
        ),
    )
    assert prov["c_inf_provisional"] is True
    assert prov["c_inf_status"] == "provisional_budget_limited"


def test_alignment_refuses_p_star_without_supply_stamp() -> None:
    """Verify an alignment run will not size against a pre-registered P* that predates the supply gate."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(5))
    seqs = rng.integers(0, 20, size=(6, 24), dtype=np.uint8)
    corp = ClosedLoopCorpus.from_sequences(list(seqs), cluster_ids=[f"c_{i % 2}" for i in range(6)])
    cfg = AlignmentRunConfig(
        group_name="m64_ar",
        n_layers=1,
        precision="fp32",
        target_tokens_per_step=128,
        micro_batch_seqs=4,
        eval_batch_size=4,
        total_epochs=1,
        checkpoint_epochs=(1.0,),
        skip_probes=True,
    )
    with pytest.raises(ValueError, match=SUPPLY_STATUS_SCHEMA):
        run_alignment_experiment(
            cfg,
            train_corpus=corp,
            h_corpus=[corp],
            f_corpus=[corp],
            p_star_info={"K_reuse": 1.0e6, "c_inf": 1.0, "P_star": 1.0e6},
            device="cpu",
        )


def test_supply_receipt_records_its_own_criterion_and_accounting() -> None:
    """Verify a run writes the tolerances, realized budget, LR multiplier and parameter split it was judged by."""
    res = run_supply_calibration(
        SupplyCalibrationConfig(
            n_layers=1,
            objective="ar",
            precision="fp32",
            target_bits_per_param=7.20,
            seq_len=32,
            fixed_steps_per_epoch=2,
            steps_per_epoch=2,
            micro_batch_seqs=16,
            warmup_epochs=1,
            min_epochs_before_plateau=2,
            max_epochs=4,
            eval_max_seqs=12,
            seed=23,
        ),
        device="cpu",
    )
    assert res["plateau_rel_tol"] == pytest.approx(PLATEAU_REL_TOL)
    assert res["plateau_abs_tol_bpp"] == pytest.approx(PLATEAU_ABS_TOL_BPP)
    assert res["late_c_rel_gain"] is not None
    assert res["lr_mult_vs_width_law"] == pytest.approx(1.0)
    assert res["lr_scaling_mode"] == "smooth_width"
    assert res["measured_quantity"] == "c_budget_limited_lower_bound"
    assert res["capacity_status"] == "budget_limited"
    assert res["converged_plateau"] is False
    assert res["final_epoch"] == 4 and res["max_epochs_budget"] == 4
    assert res["P_output_head"] > 0 and res["P_frozen"] == 0
    assert res["head_fraction"] == pytest.approx(float(res["P_output_head"]) / float(res["P"]))
    assert res["non_core_fraction"] == pytest.approx(1.0 - float(res["P_core"]) / float(res["P"]))
    assert res["head_dominated"] is bool(res["head_fraction"] > HEAD_DOMINATED_FRACTION)
    assert res["capacity_denominator"] == "P_total"

    # The receipt is self-describing: the reader re-derives the same verdict from it alone.
    v = evaluate_supply_receipt(res, source="supply_fresh.json")
    assert v["converged_plateau"] is res["converged_plateau"]
    assert v["stale_converged_flag"] is False
    assert v["late_c_rel_gain"] == pytest.approx(float(res["late_c_rel_gain"]))


def test_frozen_head_capacity_is_reported_against_trainable_parameters() -> None:
    """Verify a frozen large-vocabulary head is marked head-dominated and reported on trainable parameters too."""
    res = run_supply_calibration(
        SupplyCalibrationConfig(
            n_layers=1,
            objective="mlm_15",
            precision="fp32",
            target_head="vq_4096_frozen",
            target_bits_per_param=2.0,
            seq_len=16,
            fixed_steps_per_epoch=2,
            micro_batch_seqs=16,
            max_epochs=2,
            eval_max_seqs=12,
            seed=17,
        ),
        device="cpu",
    )
    assert res["P_frozen"] > 0
    assert res["frozen_fraction"] == pytest.approx(float(res["P_frozen"]) / float(res["P"]))
    assert res["head_dominated"] is True
    assert res["c_inf_trainable"] >= res["c_inf"]
    assert res["c_inf_core"] >= res["c_inf"]
