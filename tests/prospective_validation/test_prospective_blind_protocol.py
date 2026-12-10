"""CPU tests for the pre-registered demand and supply freezes, blind gates, and blind evaluations."""
from __future__ import annotations

from collections.abc import Callable
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import pytest
import torch

from src.infosd.prospective_validation import demand_supply_matrix as dsm
from src.infosd.prospective_validation.demand_supply_matrix import (
    CONFIG_A_ID,
    CONFIG_B_ID,
    DEMAND_FREEZE_DIAGNOSTIC_SCHEMA,
    EXPERIMENT_SUPPLY_COLLAPSE,
    FROZEN_DEMAND_PREDICTION_SCHEMA,
    FROZEN_DEMAND_REL_PATH,
    FROZEN_SUPPLY_PREDICTION_SCHEMA,
    FROZEN_SUPPLY_REL_PATH,
    PHASE_BLIND,
    PROSPECTIVE_RUN_RECEIPT_SCHEMA,
    RANDOM_SUPPLY_CALIBRATION_SCHEMA,
    ProspectiveRunSpec,
    admissible_log_shift_range,
    assess_supply_ratio_acceptance,
    atomic_write_canonical_infosd_json,
    bootstrap_horizontal_log_shift,
    calibrate_pure_random_supply,
    classify_demand_verdict,
    classify_supply_verdict,
    enforce_prospective_phase_and_blind_gate,
    estimate_horizontal_log_shift,
    evaluate_demand_blind,
    evaluate_supply_collapse,
    fit_demand_models,
    freeze_demand_predictions,
    freeze_supply_predictions,
    isotonic_non_decreasing,
    load_published_demand_prior,
    queue_demand_blind_specs,
    queue_demand_calibration_specs,
    queue_supply_blind_specs,
    supply_trajectory_epoch_grid,
    threshold_capacity,
)

CAL_M = (512, 1024, 2048)
BLIND_M = (4096, 8192)
TIERS = (("4m", 4_000_000), ("8m", 8_000_000), ("20m", 20_000_000), ("50m", 50_000_000), ("125m", 125_000_000), ("300m", 300_000_000))
MULTI_SEED_TIERS = ("8m", "20m", "50m")
SEEDS = (20261209, 20261219, 20261229)
PRIOR = {"K_shared_bits": 1.0e6, "A_bits": 1.0e5, "alpha": 0.775}
KAPPA = 0.37


def _k_reuse(m_val: float) -> float:
    return PRIOR["K_shared_bits"] + PRIOR["A_bits"] * float(m_val) ** PRIOR["alpha"]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@infosd.local")
    _git(repo, "config", "user.name", "InfoSD Test")
    (repo / "README.md").write_text("temp\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "init")


def _commit(repo: Path, paths: list[Path]) -> None:
    _git(repo, "add", *[p.resolve().relative_to(repo.resolve()).as_posix() for p in paths])
    _git(repo, "commit", "-q", "-m", "freeze")


def _write_sizing_receipt(path: Path) -> Path:
    m_full = 57_285
    k_family = PRIOR["A_bits"] * m_full ** PRIOR["alpha"]
    atomic_write_canonical_infosd_json(
        path,
        {
            "schema": "synthetic_sizing_receipt",
            "superfamily_demand_extrapolation": {
                "K_shared_bits": PRIOR["K_shared_bits"],
                "alpha_hat": PRIOR["alpha"],
                "M_full": m_full,
                "K_spec_full_bits": k_family,
                "K_useful_full_bits": PRIOR["K_shared_bits"] + k_family,
            },
        },
    )
    return path


def _emit_receipt(
    runs_dir: Path,
    spec: dict[str, Any],
    *,
    scale_s: float,
    world_size: int = 8,
    global_step: int | None = None,
    p_total: int | None = None,
) -> None:
    """Receipt of queued `spec` on a planted saturating curve `y = 1 - exp(-P / s)` split 30/70 into
    shared/family gains, plus the worker's final `live/<run_id>/live.json` (realized world size, steps).
    `P` is the nominal tier size unless the built model's `p_total` is given."""
    run_id, scale_id, seed = spec["run_id"], spec["scale_id"], int(spec["seed"])
    jitter = 0.002 * (SEEDS.index(seed) - 1) if scale_id in MULTI_SEED_TIERS else 0.0
    p_total = int(spec["target_p_total"]) if p_total is None else int(p_total)
    y_val = 1.0 - math.exp(-float(p_total) / float(scale_s))
    tokens = int(spec["target_realized_tokens"])
    atomic_write_canonical_infosd_json(
        runs_dir / f"{run_id}.json",
        {
            "schema": PROSPECTIVE_RUN_RECEIPT_SCHEMA,
            "status": "complete",
            **{k: spec[k] for k in ("run_id", "experiment", "phase", "config_id", "scale_id", "seed")},
            **{k: spec[k] for k in ("m_superfamilies", "target_d_tokens", "target_realized_tokens")},
            "realized_tokens_seen": tokens,
            "realized_dataset_d_tokens": int(spec["target_d_tokens"]),
            "run_spec": dict(spec),
            "parameter_counts": {"n_params_total": p_total},
            "delta_h_shared_cal": 0.3 * y_val,
            "delta_h_family": 0.7 * y_val + jitter,
        },
    )
    steps = global_step if global_step is not None else 8834 * 8 // int(world_size)
    atomic_write_canonical_infosd_json(
        runs_dir.parent / "live" / run_id / "live.json",
        {"run_id": run_id, "world_size": int(world_size), "global_step": int(steps), "realized_tokens_seen": tokens},
    )


def _emit_specs(runs_dir: Path, specs: list[dict[str, Any]], scale_of_m: Callable[[int], float]) -> None:
    for sp in specs:
        _emit_receipt(runs_dir, sp, scale_s=scale_of_m(int(sp["m_superfamilies"])))


def _calibration_queues(work: Path) -> list[Path]:
    """Canonical calibration queue plus an in-flight legacy-named queue covering M = 512."""
    q_doc = queue_demand_calibration_specs(
        work / "demand_calibration_queue.json",
        calibration_m_tiers=CAL_M[1:],
        capacity_tiers=[t for t, _ in TIERS],
        multi_seed_tiers=MULTI_SEED_TIERS,
        seeds=SEEDS,
    )
    leg_doc = queue_demand_calibration_specs(
        work / "legacy_source_queue.json",
        calibration_m_tiers=CAL_M[:1],
        capacity_tiers=[t for t, _ in TIERS],
        multi_seed_tiers=MULTI_SEED_TIERS,
        seeds=SEEDS,
    )
    legacy_specs = [
        {**sp, "run_id": sp["run_id"].replace("demand_cal_", "exp1_s1_"), "experiment": "exp1_demand", "phase": "stage1_calibrate"}
        for sp in leg_doc["specs"]
    ]
    atomic_write_canonical_infosd_json(work / "exp1_stage1_queue.json", {**leg_doc, "specs": legacy_specs})
    assert q_doc["n_specs"] == 2 * (3 + 3 * 3)
    return [work / "demand_calibration_queue.json", work / "exp1_stage1_queue.json"]


def _all_calibration_specs(queues: list[Path]) -> list[dict[str, Any]]:
    return [sp for q in queues for sp in json.loads(q.read_text(encoding="utf-8"))["specs"]]


def _frozen_demand_repo(tmp_path: Path, scale_of_m: Callable[[int], float], name: str = "repo") -> dict[str, Any]:
    repo = tmp_path / name
    _init_repo(repo)
    work = tmp_path / f"{name}_work"
    work.mkdir()
    queues = _calibration_queues(work)
    runs = work / "calibration_runs"
    _emit_specs(runs, _all_calibration_specs(queues), scale_of_m)
    sizing = _write_sizing_receipt(work / "sizing.json")
    pred = repo / FROZEN_DEMAND_REL_PATH
    frozen = freeze_demand_predictions(
        runs, pred, queue_jsons=queues, sizing_receipt_json=sizing, n_bootstrap=200, bootstrap_seed=7
    )
    _commit(repo, [pred, Path(f"{pred}.sha256")])
    return {"repo": repo, "work": work, "queues": queues, "runs": runs, "sizing": sizing, "pred": pred, "frozen": frozen}


def _blind_runs(work: Path, name: str, q_doc: dict[str, Any], scale_of_m: Callable[[int], float]) -> Path:
    runs = work / name
    _emit_specs(runs, q_doc["specs"], scale_of_m)
    return runs


def test_threshold_capacity_isotonic_interpolation_and_unresolved() -> None:
    res = threshold_capacity([1.0, 10.0, 100.0], [0.1, 0.5, 1.0], 0.9)
    assert res["status"] == "resolved"
    assert math.isclose(res["P_theta"], 10.0**1.8, rel_tol=1e-12)

    np.testing.assert_allclose(isotonic_non_decreasing([0.2, 0.6, 0.5, 1.0]), [0.2, 0.55, 0.55, 1.0])
    res_iso = threshold_capacity([1.0, 10.0, 100.0, 1000.0], [0.2, 0.6, 0.5, 1.0], 0.9)
    assert math.isclose(res_iso["P_theta"], 10.0 ** (2.0 + (0.9 - 0.55) / 0.45), rel_tol=1e-12)
    # The top is the isotonic value at the largest tier, not the raw maximum
    res_dip = threshold_capacity([1.0, 10.0, 100.0], [0.1, 1.0, 0.8], 0.9)
    assert math.isclose(res_dip["y_top"], 0.9) and res_dip["status"] == "resolved"

    below = threshold_capacity([1.0, 10.0, 100.0], [0.95, 0.97, 1.0], 0.9)
    assert below["status"] == "unresolved" and below["reason"] == "crossing_at_or_below_smallest_tier"
    assert below["P_theta"] is None
    flat_neg = threshold_capacity([1.0, 10.0], [-0.2, -0.1], 0.9)
    assert flat_neg["status"] == "unresolved" and flat_neg["reason"] == "nonpositive_y_top"
    with pytest.raises(ValueError, match="strictly increasing"):
        threshold_capacity([10.0, 1.0], [0.1, 0.2], 0.9)


def test_demand_models_recover_planted_parameters_and_flag_bound_hits() -> None:
    m_cal = np.asarray(CAL_M, dtype=np.float64)
    design = [*CAL_M, *BLIND_M]

    def _fit(p_vals: np.ndarray) -> dict[str, dict[str, Any]]:
        return fit_demand_models(CAL_M, np.log(p_vals)[None, :], prior=PRIOR, m_design=design)

    def _pred(fits: dict[str, Any], mid: str) -> np.ndarray:
        return np.exp(fits[mid]["log_predict"](BLIND_M)[0])

    k_cal = np.asarray([_k_reuse(m) for m in CAL_M])
    k_bld = np.asarray([_k_reuse(m) for m in BLIND_M])
    fits = _fit(0.05 * k_cal)
    assert math.isclose(float(fits["infosd_prior"]["params"]["kappa"][0]), 0.05, rel_tol=1e-12)
    np.testing.assert_allclose(_pred(fits, "infosd_prior"), 0.05 * k_bld, rtol=1e-12)

    alpha = PRIOR["alpha"]
    fits = _fit(2.0e6 + 4.0e4 * m_cal**alpha)
    fa = fits["infosd_fixed_alpha"]
    assert math.isclose(float(fa["params"]["p_0"][0]), 2.0e6, rel_tol=2e-3)
    assert math.isclose(float(fa["params"]["a"][0]), 4.0e4, rel_tol=2e-3)
    assert not bool(fa["bound_hit"][0])

    fits = _fit(3.0e6 + 1.0e5 * m_cal**0.6)
    fr = fits["infosd_free"]
    assert fr["n_params"] == 3
    assert math.isclose(float(fr["params"]["exponent"][0]), 0.6, abs_tol=5e-3)
    np.testing.assert_allclose(_pred(fits, "infosd_free"), 3.0e6 + 1.0e5 * np.asarray(BLIND_M, float) ** 0.6, rtol=1e-2)
    assert not bool(fr["bound_hit"][0])
    # A decreasing calibration trend cannot be represented by p_0 + a M^beta (a, beta >= 0): flagged, never silent
    fits = _fit(5.0e7 * m_cal**-0.3)
    assert bool(fits["infosd_free"]["bound_hit"][0])
    assert bool(fits["infosd_fixed_alpha"]["bound_hit"][0])

    fits = _fit(np.full(3, 2.5e7))
    assert math.isclose(float(fits["fixed_d_constant"]["params"]["P_constant"][0]), 2.5e7, rel_tol=1e-12)

    fits = _fit(3.0e3 * m_cal**0.8)
    assert math.isclose(float(fits["power_law_m"]["params"]["exponent"][0]), 0.8, rel_tol=1e-9)
    np.testing.assert_allclose(_pred(fits, "power_law_m"), 3.0e3 * np.asarray(BLIND_M, float) ** 0.8, rtol=1e-9)

    fits = _fit(-1.0e7 + 4.0e6 * np.log(m_cal))
    ll = fits["log_linear_m"]
    assert math.isclose(float(ll["params"]["a"][0]), -1.0e7, rel_tol=1e-3)
    assert math.isclose(float(ll["params"]["b"][0]), 4.0e6, rel_tol=1e-3)


def test_demand_verdict_rule_on_planted_error_patterns() -> None:
    def verdict(errors: dict[str, float | None], ci: list[float], valid: float = 1.0) -> str:
        return classify_demand_verdict(errors, ci, valid, slope_ceiling=0.2556)["verdict"]

    base = {"infosd_prior": 0.1, "infosd_fixed_alpha": 0.3, "fixed_d_constant": 0.9, "power_law_m": 0.2, "log_linear_m": 0.4}
    assert verdict(base, [0.3, 0.9]) == "supported"
    # InfoSD beats the constant but misses by more than a factor 1.5
    assert verdict({**base, "infosd_prior": 0.5, "infosd_fixed_alpha": 0.6}, [0.3, 0.9]) == "inconclusive"
    # Slope CI touches zero
    assert verdict(base, [-0.05, 0.9]) == "inconclusive"
    # Too few valid bootstrap draws make the CI unusable
    assert verdict(base, [0.3, 0.9], 0.90) == "inconclusive"
    null_world = {"infosd_prior": 0.7, "infosd_fixed_alpha": 0.5, "fixed_d_constant": 0.05, "power_law_m": 0.05, "log_linear_m": 0.06}
    assert verdict(null_world, [-0.1, 0.25]) == "refuted_at_fixed_D"
    # The ceiling is the frozen half implied slope, not a literal
    assert verdict(null_world, [-0.1, 0.26]) == "inconclusive"
    assert verdict({**null_world, "power_law_m": 0.01}, [-0.1, 0.2]) == "inconclusive"
    assert verdict({**base, "power_law_m": None}, [0.3, 0.9]) == "inconclusive"


def test_published_prior_matches_sealed_sizing_receipt() -> None:
    if not (dsm.CODE_ROOT / dsm.PUBLISHED_SIZING_REL_PATH).is_file():
        pytest.skip("sealed sizing receipt is not staged in this checkout")
    prior = load_published_demand_prior()
    assert math.isclose(prior["K_shared_bits"] / 1e6, 28.53, abs_tol=0.01)
    assert math.isclose(prior["alpha"], 0.7754, abs_tol=1e-4)
    k_full = prior["K_shared_bits"] + prior["A_bits"] * prior["M_full"] ** prior["alpha"]
    assert math.isclose(k_full / 1e6, 804.7, abs_tol=0.1)
    assert prior["source_path"] == dsm.PUBLISHED_SIZING_REL_PATH and len(prior["source_sha256"]) == 64


def test_demand_freeze_gate_and_blind_evaluation_end_to_end(tmp_path: Path) -> None:
    def law(m_val: int) -> float:
        return KAPPA * _k_reuse(m_val)

    repo = tmp_path / "repo"
    _init_repo(repo)
    work = tmp_path / "work"
    work.mkdir()
    queues = _calibration_queues(work)
    specs = _all_calibration_specs(queues)
    runs = work / "calibration_runs"
    _emit_specs(runs, specs[:-1], law)
    sizing = _write_sizing_receipt(work / "sizing.json")
    pred = repo / FROZEN_DEMAND_REL_PATH
    kw: dict[str, Any] = {"queue_jsons": queues, "sizing_receipt_json": sizing, "n_bootstrap": 200, "bootstrap_seed": 7}

    # Completeness: the missing run id is listed and nothing is written
    with pytest.raises(RuntimeError, match=specs[-1]["run_id"]):
        freeze_demand_predictions(runs, pred, **kw)
    assert not pred.exists()

    # Diagnostic mode runs on the incomplete design, but only to an explicit non-frozen path
    with pytest.raises(ValueError, match="explicit output path"):
        freeze_demand_predictions(runs, diagnostic=True, sizing_receipt_json=sizing, n_bootstrap=20)
    diag = freeze_demand_predictions(runs, work / "diag.json", diagnostic=True, sizing_receipt_json=sizing, n_bootstrap=20)
    assert diag["schema"] == DEMAND_FREEZE_DIAGNOSTIC_SCHEMA and diag["diagnostic_incomplete_design"] is True

    _emit_specs(runs, specs[-1:], law)
    frozen = freeze_demand_predictions(runs, pred, **kw)
    assert frozen["schema"] == FROZEN_DEMAND_PREDICTION_SCHEMA
    assert frozen["analysis_tiers"] == [t for t, _ in TIERS]
    assert len(frozen["calibration_receipts"]) == len(specs)
    prim = frozen["statistics"]["reuse"]["0.90"]
    assert prim["status"] == "resolved"
    assert prim["models"]["infosd_free"]["exactly_determined"] is True
    assert set(prim["models"]) == set(dsm.DEMAND_MODEL_IDS)
    for mdl in prim["models"].values():
        for m_val in BLIND_M:
            lo, hi = mdl["predicted_P_theta_pi95"][str(m_val)]
            assert lo <= hi
    implied = frozen["decision_rule"]["implied_slope_published_prior"]
    assert math.isclose(
        implied, (math.log(_k_reuse(8192)) - math.log(_k_reuse(512))) / math.log(16.0), rel_tol=1e-12
    )
    assert frozen["decision_rule"]["half_implied_slope"] == 0.5 * implied
    assert "refutation_slope_ceiling" not in frozen["decision_rule"]
    assert frozen["realized_training"]["verified"] is True and frozen["excluded_runs"] == []
    with pytest.raises(RuntimeError, match="already exists"):
        freeze_demand_predictions(runs, pred, **kw)

    # Hub gate: refuse an uncommitted frozen file, then accept the committed one
    with pytest.raises(RuntimeError, match="NOT committed to Git HEAD"):
        queue_demand_blind_specs(work / "blind_queue.json", frozen_pred_json=pred)
    _commit(repo, [pred, Path(f"{pred}.sha256")])
    q_doc = queue_demand_blind_specs(work / "blind_queue.json", frozen_pred_json=pred)
    assert q_doc["frozen_prediction_sha256"] == dsm.sha256_file(pred)
    cal_alloc = sorted({(sp["scale_id"], sp["seed"]) for sp in specs})
    for m_val in BLIND_M:
        assert sorted((sp["scale_id"], sp["seed"]) for sp in q_doc["specs"] if sp["m_superfamilies"] == m_val) == cal_alloc
    assert all(sp["frozen_prediction_rel_path"] == FROZEN_DEMAND_REL_PATH for sp in q_doc["specs"])
    assert all(sp["run_id"].startswith("demand_blind_m") and sp["phase"] == PHASE_BLIND for sp in q_doc["specs"])

    # Worker gate: a Git-free code bundle shipping the frozen file passes only with the queue's SHA-256
    bundle = tmp_path / "code_bundle_without_git"
    (bundle / FROZEN_DEMAND_REL_PATH).parent.mkdir(parents=True)
    shutil.copy(pred, bundle / FROZEN_DEMAND_REL_PATH)
    blind_spec = ProspectiveRunSpec.from_dict(q_doc["specs"][0])
    sha = q_doc["frozen_prediction_sha256"]
    enforce_prospective_phase_and_blind_gate(blind_spec, allow_phase="blind", frozen_prediction_sha256=sha, code_root=bundle)
    with pytest.raises(RuntimeError, match="blind gate blocked"):
        enforce_prospective_phase_and_blind_gate(blind_spec, allow_phase="blind", frozen_prediction_sha256="0" * 64, code_root=bundle)
    with pytest.raises(RuntimeError, match="no valid frozen_prediction_sha256"):
        enforce_prospective_phase_and_blind_gate(blind_spec, allow_phase="blind", frozen_prediction_sha256=None, code_root=bundle)
    abs_spec = ProspectiveRunSpec.from_dict({**q_doc["specs"][0], "frozen_prediction_rel_path": str(pred)})
    with pytest.raises(RuntimeError, match="repository-relative"):
        enforce_prospective_phase_and_blind_gate(abs_spec, allow_phase="blind", frozen_prediction_sha256=sha, code_root=bundle)
    (bundle / FROZEN_DEMAND_REL_PATH).write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="blind gate blocked"):
        enforce_prospective_phase_and_blind_gate(blind_spec, allow_phase="blind", frozen_prediction_sha256=sha, code_root=bundle)
    # A non-A config labelled as calibration (a supply blind cell in disguise) never passes without a frozen file
    cal_b = ProspectiveRunSpec.from_dict({**specs[0], "config_id": CONFIG_B_ID, "m_superfamilies": 1024})
    with pytest.raises(RuntimeError, match=f"only '{CONFIG_A_ID}' may train on natural data in the calibration phase"):
        enforce_prospective_phase_and_blind_gate(cal_b, allow_phase="calibration")

    # Post-commit tampering is refused on the hub
    original = pred.read_bytes()
    pred.write_bytes(original.replace(b'"protocol"', b'"protocol_x"', 1))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch|uncommitted tampering"):
        queue_demand_blind_specs(work / "q_tampered.json", frozen_pred_json=pred)
    pred.write_bytes(original)

    # Evaluation refuses incomplete blind data, then applies the frozen rule
    supported_runs = work / "blind_supported"
    _emit_specs(supported_runs, q_doc["specs"][1:], law)
    with pytest.raises(RuntimeError, match="Incomplete design"):
        evaluate_demand_blind(supported_runs, work / "eval.json", frozen_pred_json=pred)
    _emit_specs(supported_runs, q_doc["specs"][:1], law)
    ev = evaluate_demand_blind(supported_runs, work / "eval_supported.json", frozen_pred_json=pred)
    assert ev["verdict"] == "supported", ev["primary"]
    assert ev["primary"]["slope_ci95"][0] > 0.0
    errs = ev["primary"]["mean_abs_log_error_by_model"]
    assert errs["infosd_prior"] < math.log(1.5) < errs["fixed_d_constant"]
    assert ev["collapse"]["reuse"]["rmsd_ratio_rescaled_over_unrescaled"] < 1.0

    inflated = _blind_runs(work, "blind_inflated", q_doc, lambda m: 1.8 * law(m))
    ev_inc = evaluate_demand_blind(inflated, work / "eval_inconclusive.json", frozen_pred_json=pred)
    assert ev_inc["verdict"] == "inconclusive"
    assert ev_inc["primary"]["mean_abs_log_error_by_model"]["infosd_prior"] > math.log(1.5)

    # Predictions edited and re-committed after unblinding are refused (a re-freeze needs a new path)
    atomic_write_canonical_infosd_json(pred, {**json.loads(pred.read_text(encoding="utf-8")), "frozen_at_utc": "edited"})
    _commit(repo, [pred, Path(f"{pred}.sha256")])
    with pytest.raises(RuntimeError, match="committed exactly once.*new path"):
        evaluate_demand_blind(supported_runs, work / "eval_edited.json", frozen_pred_json=pred)


def test_demand_refuted_world_and_unresolved_primary(tmp_path: Path) -> None:
    def flat(_m: int) -> float:
        return 8.0e6

    env = _frozen_demand_repo(tmp_path, flat)
    q_doc = queue_demand_blind_specs(env["work"] / "blind_queue.json", frozen_pred_json=env["pred"])
    ev = evaluate_demand_blind(_blind_runs(env["work"], "blind_flat", q_doc, flat), env["work"] / "eval.json", frozen_pred_json=env["pred"])
    assert ev["verdict"] == "refuted_at_fixed_D", ev["primary"]
    assert ev["primary"]["slope_ci95"][1] < env["frozen"]["decision_rule"]["half_implied_slope"]

    # Saturated already at the smallest tier: the primary statistic is unresolved and the freeze fails
    repo = tmp_path / "repo_saturated"
    _init_repo(repo)
    work = tmp_path / "work_saturated"
    work.mkdir()
    queues = _calibration_queues(work)
    sizing = _write_sizing_receipt(work / "s.json")
    _emit_specs(work / "runs", _all_calibration_specs(queues), lambda m: 2.0e5 if m == 1024 else KAPPA * _k_reuse(m))
    with pytest.raises(RuntimeError, match=r"Primary statistic \(reuse, theta=0.90\) is unresolved at calibration M \[1024\]"):
        freeze_demand_predictions(
            work / "runs", repo / FROZEN_DEMAND_REL_PATH, queue_jsons=queues, sizing_receipt_json=sizing, n_bootstrap=50
        )

    # Borderline: the point estimate resolves just above the smallest tier at M = 1024, but most seed-bootstrap
    # draws cross at or below it, so the primary statistic is too fragile to freeze
    def borderline(m_val: int) -> float:
        return 4.0e6 / math.log(1.0 / 0.101) if m_val == 1024 else KAPPA * _k_reuse(m_val)

    shutil.rmtree(work / "runs")
    _emit_specs(work / "runs", _all_calibration_specs(queues), borderline)
    with pytest.raises(RuntimeError, match=r"fewer than 95% of bootstrap draws at calibration M: \{'1024'"):
        freeze_demand_predictions(
            work / "runs", repo / FROZEN_DEMAND_REL_PATH, queue_jsons=queues, sizing_receipt_json=sizing, n_bootstrap=200
        )
    diag = freeze_demand_predictions(work / "runs", work / "diag.json", diagnostic=True, sizing_receipt_json=sizing, n_bootstrap=200)
    prim = diag["statistics"]["reuse"]["0.90"]
    assert prim["status"] == "resolved" and prim["valid_bootstrap_fraction_by_m"]["1024"] < 0.95
    assert min(prim["valid_bootstrap_fraction_by_m"][str(m)] for m in (512, 2048)) >= 0.95


def test_demand_freeze_rejects_noncanonical_training_and_records_exclusions(tmp_path: Path) -> None:
    def law(m_val: int) -> float:
        return KAPPA * _k_reuse(m_val)

    repo = tmp_path / "repo"
    _init_repo(repo)
    work = tmp_path / "work"
    work.mkdir()
    queues = _calibration_queues(work)
    specs = _all_calibration_specs(queues)
    runs = work / "calibration_runs"
    _emit_specs(runs, specs, law)
    pred = repo / FROZEN_DEMAND_REL_PATH
    kw: dict[str, Any] = {"queue_jsons": queues, "sizing_receipt_json": _write_sizing_receipt(work / "s.json"), "n_bootstrap": 50}
    bad = next(sp for sp in specs if sp["run_id"] == "exp1_s1_m512_50m_seed20261229")

    # A run trained with a training setting outside its design cell is rejected by name
    _emit_receipt(runs, {**bad, "batch_size": 32}, scale_s=law(512))
    with pytest.raises(RuntimeError, match=r"exp1_s1_m512_50m_seed20261229: \{'batch_size': \[32, 64\]\}"):
        freeze_demand_predictions(runs, pred, **kw)
    # A run trained on 4 GPUs (half global batch, twice the steps) is rejected by name
    _emit_receipt(runs, bad, scale_s=law(512), world_size=4)
    with pytest.raises(RuntimeError, match=r"exp1_s1_m512_50m_seed20261229: world size 4 != 8 \(global batch 256 != 512\)"):
        freeze_demand_predictions(runs, pred, **kw)
    # A run resumed under another world size shows a step count unlike its M peers
    _emit_receipt(runs, bad, scale_s=law(512), global_step=13_251)
    with pytest.raises(RuntimeError, match=r"M=512, global batch 512: optimizer step counts differ"):
        freeze_demand_predictions(runs, pred, **kw)

    # Excluding it (with a reason) leaves its cell missing until a replacement run id fills it
    excl = {bad["run_id"]: "trained on 4 GPUs (half global batch)"}
    with pytest.raises(ValueError, match="no reason"):
        freeze_demand_predictions(runs, pred, **kw, exclude_run_ids={bad["run_id"]: " "})
    with pytest.raises(RuntimeError, match=r"Incomplete design: excluded cells \[\[512, '50m', 20261229\]\]"):
        freeze_demand_predictions(runs, pred, **kw, exclude_run_ids=excl)
    rerun_q = work / "rerun_queue.json"
    rerun_doc = queue_demand_calibration_specs(
        rerun_q, calibration_m_tiers=[512], capacity_tiers=["50m"], multi_seed_tiers=["50m"], seeds=[20261229]
    )
    _emit_specs(runs, rerun_doc["specs"], law)
    # A completed receipt outside the queue files is recorded when excluded; an id with neither queue spec nor receipt fails
    extra = {**bad, "run_id": "supplementary_m512_50m_seed20261229"}
    _emit_receipt(runs, extra, scale_s=law(512))
    kw["queue_jsons"] = [*queues, rerun_q]
    with pytest.raises(ValueError, match=r"unknown \['never_run'\]"):
        freeze_demand_predictions(runs, pred, **kw, exclude_run_ids={**excl, "never_run": "typo"})
    excl[extra["run_id"]] = "outside the registered design"
    frozen = freeze_demand_predictions(runs, pred, **kw, exclude_run_ids=excl)
    assert frozen["excluded_runs"] == [
        {"run_id": rid, "reason": excl[rid], "cell": [512, "50m", 20261229]} for rid in (bad["run_id"], extra["run_id"])
    ]
    rids = {d["run_id"] for d in frozen["calibration_receipts"]}
    assert "demand_cal_m512_50m_seed20261229" in rids and bad["run_id"] not in rids
    assert {r["world_size"] for r in frozen["realized_training"]["runs"]} == {8}
    assert frozen["blind_design"]["canonical_world_size"] == 8


LOG2_20 = math.log2(20.0)
SUPPLY_TIERS = ("1m", "1.5m", "2m", "4m", "8m", "20m", "50m", "125m")
SUPPLY_E_MAX = dsm.SUPPLY_CALIBRATION_EPOCHS
# P_total of the registered design at M = 1024: Config A's receipts and Config B's constructor
P_TOTAL_A = (1_003_680, 1_500_736, 1_999_392, 3_993_152, 8_010_048, 20_003_520, 49_865_216, 124_839_936)
P_TOTAL_B = (999_166, 1_500_786, 1_999_296, 3_999_294, 8_000_118, 20_000_172, 49_996_684, 124_997_518)


def _shift(ref_means: list[float], means: list[float]) -> dict[str, Any]:
    return estimate_horizontal_log_shift(P_TOTAL_A, ref_means, P_TOTAL_B, means)


def test_horizontal_log_shift_recovers_planted_shifts_without_extrapolating() -> None:
    def log_linear(p_val: float) -> float:
        return 0.17 + 0.0167 * math.log(p_val)

    def knee(p_val: float) -> float:
        return 1.0 - math.exp(-p_val / 8.0e6)

    for curve, tol in ((log_linear, 1.0e-4), (knee, 0.05)):
        ref = [curve(p) for p in P_TOTAL_A]
        for delta in (math.log(3.0), -math.log(2.0)):
            res = _shift(ref, [curve(p * math.exp(delta)) for p in P_TOTAL_B])
            assert res["status"] == "resolved" and abs(res["delta_hat"] - delta) < tol, (curve.__name__, delta, res)
        # Shift ln 3 moves Config B's two largest tiers beyond Config A's range; the others carry the fit
        assert _shift(ref, [curve(3.0 * p) for p in P_TOTAL_B])["n_tiers"] == 6
        # Negative case: the same curve at the same parameter counts is no shift, whatever was predicted
        same = _shift(ref, [curve(p) for p in P_TOTAL_B])
        assert same["status"] == "resolved" and abs(same["delta_hat"]) < tol
        assert classify_supply_verdict(math.log(3.0), same["delta_hat"], [-0.01, 0.01], 1.0)["verdict"] == "refuted"

        # No extrapolation: a shift beyond the admissible range is unresolved, at either end
        for delta in (-math.log(6.0), math.log(12.0)):
            far = _shift(ref, [curve(p * math.exp(delta)) for p in P_TOTAL_B])
            assert far == {
                "status": "unresolved",
                "reason": "minimum_at_end_of_admissible_shifts",
                "delta_hat": None,
                "mean_squared_residual": None,
                "n_tiers": None,
            }

    # Admissible shifts keep five Config B tiers inside Config A's range: 4m must not fall below A's 1m tier
    lo, hi = admissible_log_shift_range(P_TOTAL_A, P_TOTAL_B)
    assert 0.0 <= lo - math.log(P_TOTAL_A[0] / P_TOTAL_B[3]) < dsm.SUPPLY_SHIFT_GRID_STEP
    assert hi == dsm.SUPPLY_SHIFT_SEARCH_LOG_RANGE == math.log(8.0)
    # Minimum-tier rule: four tiers can never locate a shift
    ref = [log_linear(p) for p in P_TOTAL_A]
    few = estimate_horizontal_log_shift(P_TOTAL_A, ref, P_TOTAL_B[2:6], [log_linear(p) for p in P_TOTAL_B[2:6]])
    assert few["status"] == "unresolved" and few["reason"] == "fewer_than_min_tiers_inside_reference_range"
    assert admissible_log_shift_range(P_TOTAL_A, P_TOTAL_B[2:6]) is None

    # The reference curve is the isotonic fit: a dip in Config A's means is pooled before interpolation
    dipped = [log_linear(p) for p in P_TOTAL_A]
    dipped[3], dipped[4] = dipped[4], dipped[3]
    pooled = isotonic_non_decreasing(dipped)
    assert pooled[3] == pooled[4]
    on_pooled = _shift(dipped, [float(np.interp(math.log(2.0 * p), np.log(P_TOTAL_A), pooled)) for p in P_TOTAL_B[:7]] + [0.0])
    assert abs(on_pooled["delta_hat"] - math.log(2.0)) < 1.0e-4 and on_pooled["mean_squared_residual"] < 1.0e-12

    cells = [{"P_total": float(p), "delta_h_shared_cal": [0.1, 0.1], "delta_h_family": [0.2, 0.21]} for p in P_TOTAL_A]
    single = [{**c, "delta_h_shared_cal": [0.1], "delta_h_family": [0.2]} for c in cells]
    with pytest.raises(RuntimeError, match=">= 2 seeds in every tier"):
        bootstrap_horizontal_log_shift(cells, single, n_draws=2, rng=np.random.default_rng(0))


def test_supply_verdict_classification_table() -> None:
    pred = math.log(3.0)
    table: list[tuple[float, float | None, list[float] | None, float, str]] = [
        (math.log(1.4), 0.3, [0.2, 0.4], 1.0, "non_diagnostic"),
        (-math.log(1.4), None, None, 0.0, "non_diagnostic"),
        (pred, pred - 0.3, [0.5, 1.1], 1.0, "supported"),
        (pred, pred + 0.4, [1.2, 1.8], 1.0, "supported"),
        (-pred, -pred + 0.2, [-1.2, -0.6], 1.0, "supported"),
        # Within ln 1.5 of the prediction and closer to it, but the interval reaches the null
        (pred, pred - 0.3, [-0.1, 1.1], 1.0, "inconclusive"),
        # Too few resolved bootstrap draws: the interval is unusable in either direction
        (pred, pred - 0.3, [0.5, 1.1], 0.94, "inconclusive"),
        (pred, 0.05, [-0.1, 0.2], 0.94, "inconclusive"),
        (pred, None, None, 0.0, "inconclusive"),
        (pred, 0.05, [-0.1, 0.2], 1.0, "refuted"),
        (pred, -0.4, [-0.6, -0.2], 1.0, "refuted"),
        # More than ln 1.5 from the prediction, yet still closer to it than to the null
        (pred, 0.6, [0.5, 0.7], 1.0, "inconclusive"),
        (pred, pred + 0.5, [1.4, 1.8], 1.0, "inconclusive"),
    ]
    for delta_pred, delta_hat, interval, valid, expected in table:
        got = classify_supply_verdict(delta_pred, delta_hat, interval, valid)
        assert got["verdict"] == expected, (delta_pred, delta_hat, interval, valid, got)
    assert math.isclose(classify_supply_verdict(pred, 0.6, [0.5, 0.7], 1.0)["log_error"], pred - 0.6)


def _supply_calibration(
    path: Path,
    c_by_config: dict[str, tuple[float, float, float]],
    *,
    p_total: dict[str, int],
    epochs: int = SUPPLY_E_MAX,
    record_overrides: dict[str, Any] | None = None,
) -> Path:
    """Calibration file (registered protocol unless overridden) whose `c_j` at `(E / 2, 0.9 E, E)` equal
    `c_by_config`; the common reference is the unigram entropy."""
    grid = [epochs // 2, (9 * epochs) // 10, epochs]
    d_rand = 6_400_000
    configs: dict[str, Any] = {}
    for cid, c_vals in c_by_config.items():
        configs[cid] = {
            "config_id": cid,
            "scale_id": "8m",
            "target_p_total": 8_000_000,
            "d_rand_tokens": d_rand,
            "heldout_reference_tokens": 1_048_576,
            "seq_len": 256,
            "seed": 20261209,
            "epochs": epochs,
            "memorization_reference": dsm.SUPPLY_REFERENCE_PROTOCOL,
            "training": {
                "world_size": 8,
                "micro_batch_size": 64,
                "grad_accum_steps": 1,
                "optimizer": "muon",
                "lr_schedule": "wsd",
                "peak_lr": 1.0e-3 if cid == CONFIG_A_ID else 2.0e-3,
                "weight_decay": 0.0,
                "precision": "bf16",
                "training_mask_rate": 0.15,
            },
            "readout": {"mask_rate": 0.15, "n_sequences": 4096, "n_draws": 8, "eval_seed": 20261764, "heldout_seed": 21261212},
            "trajectory_epoch_grid": grid,
            "trajectory": [
                {
                    "epoch": e,
                    "L_train": LOG2_20 - c_val * p_total[cid] / d_rand,
                    "L_objective_epoch_mean": LOG2_20 - 0.9 * c_val * p_total[cid] / d_rand,
                    "L_heldout_raw": LOG2_20 + 0.05,
                    "L_heldout_cal": LOG2_20 + 0.01,
                    "T_heldout": 1.2,
                    "H_unigram": LOG2_20,
                }
                for e, c_val in zip(grid, c_vals)
            ],
            "parameter_counts": {"n_params_total": p_total[cid]},
            **(record_overrides or {}),
        }
    atomic_write_canonical_infosd_json(
        path, {"schema": RANDOM_SUPPLY_CALIBRATION_SCHEMA, "calibration_scale_id": "8m", "epochs": epochs, "configs": configs}
    )
    return path


def test_supply_ratio_acceptance_conditions() -> None:
    def assess(c_a: tuple[float, float, float], c_b: tuple[float, float, float]) -> dict[str, Any]:
        grid = (SUPPLY_E_MAX // 2, (9 * SUPPLY_E_MAX) // 10, SUPPLY_E_MAX)
        configs = {
            cid: {"c_trajectory": [{"epoch": 1, "c_tot_t": 0.0}] + [{"epoch": e, "c_tot_t": v} for e, v in zip(grid, c)]}
            for cid, c in ((CONFIG_A_ID, c_a), (CONFIG_B_ID, c_b))
        }
        return assess_supply_ratio_acceptance({"configs": configs}, SUPPLY_E_MAX)

    ok = assess((0.30, 0.40, 0.45), (0.60, 0.84, 0.99))
    assert ok["accepted"] and ok["failed_conditions"] == []
    assert ok["epochs"] == {"half": 4000, "pre_cooldown": 7200, "final": 8000}
    assert math.isclose(ok["log_ratio_c_B_over_c_A"]["final"], math.log(2.2))
    assert math.isclose(ok["pre_cooldown_log_ratio_change"], math.log(2.1 / 2.0))
    # Each configuration's own pre-cooldown growth is recorded, never gated
    assert math.isclose(ok["pre_cooldown_log_change_of_c"][CONFIG_A_ID], math.log(0.40 / 0.30))
    assert math.isclose(ok["pre_cooldown_log_change_of_c"][CONFIG_B_ID], math.log(0.84 / 0.60))

    assert assess((0.30, 0.40, 0.0), (0.60, 0.84, 0.99))["failed_conditions"] == ["config_a_final_supply_positive"]
    assert assess((0.30, 0.40, 0.45), (0.60, 0.84, 0.0))["failed_conditions"] == ["config_b_final_supply_positive"]
    # The ratio moves by a factor 1.2 between E_max / 2 and 0.9 E_max; 1.09 passes, the tolerance is ln 1.1
    drift = assess((0.30, 0.40, 0.45), (0.60, 0.96, 0.99))
    assert drift["failed_conditions"] == ["ratio_stable_before_cooldown"] and not drift["accepted"]
    assert math.isclose(drift["pre_cooldown_log_ratio_change"], math.log(1.2))
    assert assess((0.30, 0.40, 0.45), (0.60, 0.872, 0.99))["accepted"]
    # A configuration that has not started memorizing at E_max / 2 leaves the ratio undefined there
    late = assess((0.0, 0.40, 0.45), (0.60, 0.84, 0.99))
    assert late["failed_conditions"] == ["ratio_stable_before_cooldown"]
    assert late["log_ratio_c_B_over_c_A"]["half"] is None and late["pre_cooldown_log_ratio_change"] is None
    with pytest.raises(RuntimeError, match="lacks the acceptance epochs"):
        assess_supply_ratio_acceptance(
            {"configs": {cid: {"c_trajectory": [{"epoch": SUPPLY_E_MAX, "c_tot_t": 0.5}]} for cid in (CONFIG_A_ID, CONFIG_B_ID)}},
            SUPPLY_E_MAX,
        )


def test_supply_reference_follows_train_savings_under_overfitting() -> None:
    def record(cid: str, l_train: list[float], l_cal: list[float], l_raw: list[float], h_uni: float = LOG2_20) -> dict[str, Any]:
        traj = [
            {"epoch": e, "L_train": lt, "L_objective_epoch_mean": lt + 0.02, "L_heldout_raw": lr, "L_heldout_cal": lc, "T_heldout": 1.0, "H_unigram": h_uni}
            for e, lt, lc, lr in zip((300, 600, 900, 1200), l_train, l_cal, l_raw)
        ]
        return {
            "config_id": cid,
            "memorization_reference": dsm.SUPPLY_REFERENCE_PROTOCOL,
            "d_rand_tokens": 1_000_000,
            "heldout_reference_tokens": 20_000,
            "epochs": 1200,
            "trajectory_epoch_grid": [300, 600, 900, 1200],
            "trajectory": traj,
            "parameter_counts": {"n_params_total": 1_000_000},
        }

    # Config A overfits: its raw held-out loss rises far above the unigram entropy while its calibrated
    # held-out loss dips just below it (the common reference) and its train loss keeps falling
    rec_a = record(CONFIG_A_ID, [4.20, 3.90, 3.81, 3.80], [4.320, 4.3195, 4.321, 4.3215], [4.33, 4.40, 4.45, 4.46])
    # Config B memorized nothing: train loss never drops below the reference
    rec_b = record(CONFIG_B_ID, [4.33, 4.325, 4.3222, 4.3221], [4.3219] * 4, [4.3219] * 4, h_uni=4.3225)
    sup = dsm.supply_constants_from_trajectories({CONFIG_A_ID: rec_a, CONFIG_B_ID: rec_b})
    assert sup["H_ref"] == 4.3195
    assert sup["H_ref_source"] == {"source": "heldout_calibrated", "config_id": CONFIG_A_ID, "epoch": 600}
    assert math.isclose(sup["per_config_min_reference_spread"], 4.3219 - 4.3195)
    assert math.isclose(sup["configs"][CONFIG_A_ID]["c_final"], 4.3195 - 3.80)
    assert [pt["c_tot_t"] for pt in sup["configs"][CONFIG_B_ID]["c_trajectory"]] == [0.0] * 4
    # Records without the full trajectory are unusable, never silently re-interpreted
    for field in ("T_heldout", "L_objective_epoch_mean"):
        with pytest.raises(RuntimeError, match="lacks fields"):
            dsm.supply_constants_from_trajectories({CONFIG_A_ID: {**rec_a, "trajectory": [{**rec_a["trajectory"][0], field: None}]}})
    with pytest.raises(RuntimeError, match="not the final epoch"):
        dsm.supply_constants_from_trajectories({CONFIG_A_ID: {**rec_a, "trajectory": rec_a["trajectory"][:3]}})


def _supply_repo(tmp_path: Path) -> dict[str, Any]:
    """Committed demand freeze of a design with three seeds in each registered tier (planted saturating
    curves), plus the parameter counts the registered calibration must report."""

    def law(m_val: int) -> float:
        return KAPPA * _k_reuse(m_val)

    repo, work = tmp_path / "repo", tmp_path / "work"
    _init_repo(repo)
    work.mkdir()
    queue = work / "demand_calibration_queue.json"
    doc = queue_demand_calibration_specs(
        queue, calibration_m_tiers=CAL_M, capacity_tiers=SUPPLY_TIERS, multi_seed_tiers=SUPPLY_TIERS, seeds=SEEDS
    )
    # The queue builder leaves the 1.5m tier single-seed; the registered design queue holds all three seeds
    top_up = [
        {**sp, "seed": sd, "run_id": sp["run_id"].replace(f"seed{SEEDS[0]}", f"seed{sd}")}
        for sp in doc["specs"]
        if sp["scale_id"] == "1.5m"
        for sd in SEEDS[1:]
    ]
    assert len(doc["specs"]) + len(top_up) == len(CAL_M) * len(SUPPLY_TIERS) * len(SEEDS)
    atomic_write_canonical_infosd_json(queue, {**doc, "n_specs": len(doc["specs"]) + len(top_up), "specs": doc["specs"] + top_up})
    runs = work / "calibration_runs"
    _emit_specs(runs, _all_calibration_specs([queue]), law)
    demand = repo / FROZEN_DEMAND_REL_PATH
    freeze_demand_predictions(
        runs, demand, queue_jsons=[queue], sizing_receipt_json=_write_sizing_receipt(work / "sizing.json"), n_bootstrap=50, bootstrap_seed=7
    )
    _commit(repo, [demand, Path(f"{demand}.sha256")])
    return {
        "repo": repo,
        "work": work,
        "runs": runs,
        "demand": demand,
        "curve_scale": law(1024),
        # Synthetic Config A receipts report their nominal size; Config B's comes from its constructor
        "p_total": {CONFIG_A_ID: 8_000_000, CONFIG_B_ID: P_TOTAL_B[4]},
    }


def test_supply_freeze_refuses_unregistered_or_unstable_calibrations(tmp_path: Path) -> None:
    env = _supply_repo(tmp_path)
    work, out = env["work"], env["repo"] / FROZEN_SUPPLY_REL_PATH
    kw: dict[str, Any] = {"frozen_demand_json": env["demand"], "n_bootstrap": 50}
    stable_a, stable_b = (0.30, 0.40, 0.45), (0.60, 0.84, 0.99)

    def calibration(name: str, c_a: tuple[float, float, float], c_b: tuple[float, float, float], **overrides: Any) -> Path:
        return _supply_calibration(work / f"{name}.json", {CONFIG_A_ID: c_a, CONFIG_B_ID: c_b}, p_total=env["p_total"], **overrides)

    # Acceptance: every failing condition refuses the freeze and is named; there is no override
    for name, c_a, c_b in (
        ("config_a_final_supply_positive", (0.30, 0.40, 0.0), stable_b),
        ("config_b_final_supply_positive", stable_a, (0.60, 0.84, 0.0)),
        ("ratio_stable_before_cooldown", stable_a, (0.60, 0.96, 0.99)),
    ):
        with pytest.raises(RuntimeError, match=rf"rejected, failed conditions \['{name}'\].*no override exists"):
            freeze_supply_predictions([calibration(name, c_a, c_b)], env["runs"], out, **kw)

    # Registered protocol: one scale, one epoch budget, one pool size, both configurations, equal settings
    with pytest.raises(RuntimeError, match=r"registered \{'scale_id': '8m', 'target_p_total': 8000000, 'epochs': 8000"):
        freeze_supply_predictions([calibration("short", stable_a, stable_b, epochs=1200)], env["runs"], out, **kw)
    adamw = {"training": {"world_size": 8, "micro_batch_size": 64, "grad_accum_steps": 1, "optimizer": "adamw", "lr_schedule": "wsd", "peak_lr": 1.0e-3, "weight_decay": 0.0, "precision": "bf16", "training_mask_rate": 0.15}}
    with pytest.raises(RuntimeError, match=r"training \{.*'optimizer': 'adamw'.*registered \{.*'optimizer': 'muon'"):
        freeze_supply_predictions([calibration("adamw", stable_a, stable_b, record_overrides=adamw)], env["runs"], out, **kw)
    with pytest.raises(RuntimeError, match="its natural-data 8m model"):
        wrong_p = {**env["p_total"], CONFIG_B_ID: 8_000_000}
        freeze_supply_predictions(
            [_supply_calibration(work / "wrong_p.json", {CONFIG_A_ID: stable_a, CONFIG_B_ID: stable_b}, p_total=wrong_p)], env["runs"], out, **kw
        )
    only_a = _supply_calibration(work / "only_a.json", {CONFIG_A_ID: stable_a}, p_total=env["p_total"])
    with pytest.raises(RuntimeError, match="must hold exactly"):
        freeze_supply_predictions([only_a], env["runs"], out, **kw)
    with pytest.raises(RuntimeError, match="calibrated in more than one file"):
        freeze_supply_predictions([only_a, calibration("both", stable_a, stable_b)], env["runs"], out, **kw)
    other_readout = _supply_calibration(
        work / "only_b_other_readout.json",
        {CONFIG_B_ID: stable_b},
        p_total=env["p_total"],
        record_overrides={"readout": {"mask_rate": 0.15, "n_sequences": 2048, "n_draws": 4, "eval_seed": 20261764, "heldout_seed": 21261212}},
    )
    with pytest.raises(RuntimeError, match="calibrated under different settings"):
        freeze_supply_predictions([only_a, other_readout], env["runs"], out, **kw)

    # Config A's curve must be the receipts the committed demand freeze hashed
    moved = work / "moved" / "calibration_runs"
    shutil.copytree(env["runs"], moved)
    shutil.copytree(env["runs"].parent / "live", moved.parent / "live")
    victim = moved / "demand_cal_m1024_8m_seed20261219.json"
    doc = json.loads(victim.read_text(encoding="utf-8"))
    atomic_write_canonical_infosd_json(victim, {**doc, "delta_h_family": doc["delta_h_family"] + 0.01})
    with pytest.raises(RuntimeError, match="differ from the digests in the committed demand freeze.*demand_cal_m1024_8m_seed20261219"):
        freeze_supply_predictions([calibration("stable", stable_a, stable_b)], moved, out, **kw)
    assert not out.exists()


def test_supply_freeze_queue_and_evaluation_end_to_end(tmp_path: Path) -> None:
    env = _supply_repo(tmp_path)
    repo, work = env["repo"], env["work"]
    ratio = 1.8
    c_a = (0.30, 0.40, 0.45)
    calibrations = [
        _supply_calibration(work / "calibration_a.json", {CONFIG_A_ID: c_a}, p_total=env["p_total"]),
        _supply_calibration(work / "calibration_b.json", {CONFIG_B_ID: tuple(1.02 * ratio * c for c in c_a[:2]) + (ratio * c_a[2],)}, p_total=env["p_total"]),
    ]
    out = repo / FROZEN_SUPPLY_REL_PATH
    frozen = freeze_supply_predictions(calibrations, env["runs"], out, frozen_demand_json=env["demand"], n_bootstrap=200, bootstrap_seed=11)
    assert frozen["schema"] == FROZEN_SUPPLY_PREDICTION_SCHEMA and frozen["protocol"] == dsm.FROZEN_SUPPLY_PROTOCOL
    assert frozen["m_superfamilies"] == 1024 and frozen["analysis_tiers"] == list(SUPPLY_TIERS)
    assert math.isclose(frozen["prediction"]["delta_pred"], math.log(ratio), rel_tol=1e-9)
    assert frozen["prediction"]["delta_null"] == 0.0 and frozen["prediction"]["verdict_at_freeze"] is None
    assert frozen["decision_rule"]["text"] == dsm.SUPPLY_DECISION_RULE_TEXT
    acc = frozen["supply"]["acceptance"]
    assert acc["accepted"] and math.isclose(acc["pre_cooldown_log_ratio_change"], 0.0, abs_tol=1e-9)
    assert frozen["supply"]["reference"]["H_ref"] == LOG2_20
    assert math.isclose(frozen["supply"]["c_by_config"][CONFIG_B_ID], ratio * c_a[2], rel_tol=1e-9)
    assert [s["configs"] for s in frozen["supply"]["sources"]] == [[CONFIG_A_ID], [CONFIG_B_ID]]
    # Config A's 24 receipts are recorded with the digests the demand freeze committed
    demand = json.loads(env["demand"].read_text(encoding="utf-8"))
    committed = {d["run_id"]: d["sha256"] for d in demand["calibration_receipts"]}
    assert len(frozen["reference"]["receipts"]) == 24
    assert all(committed[d["run_id"]] == d["sha256"] and "_m1024_" in d["run_id"] for d in frozen["reference"]["receipts"])
    design = frozen["blind_design"]
    assert design["global"]["config_id"] == CONFIG_B_ID and design["tier_templates"] == demand["blind_design"]["tier_templates"]
    assert design["seeds_by_tier"] == demand["blind_design"]["seeds_by_tier"]
    assert design["P_total_by_tier"] == dict(zip(SUPPLY_TIERS, P_TOTAL_B))
    lo, hi = frozen["shift_statistic"]["admissible_shift_range"]
    assert lo < -math.log(3.9) and hi == math.log(8.0)

    # Hub gate: the frozen file must be committed, exactly once, before anything is queued
    queue = work / "supply_blind_queue.json"
    with pytest.raises(RuntimeError, match="NOT committed to Git HEAD"):
        queue_supply_blind_specs(queue, frozen_pred_json=out)
    _commit(repo, [out, Path(f"{out}.sha256")])
    q_doc = queue_supply_blind_specs(queue, frozen_pred_json=out)
    assert q_doc["frozen_prediction_sha256"] == dsm.sha256_file(out) and q_doc["n_specs"] == 24
    assert sorted(sp["run_id"] for sp in q_doc["specs"]) == sorted(
        f"supply_blind_config_b_m1024_{tier.replace('.', 'p')}_seed{seed}" for tier in SUPPLY_TIERS for seed in SEEDS
    )
    a_spec = next(sp for sp in _all_calibration_specs([work / "demand_calibration_queue.json"]) if sp["run_id"] == "demand_cal_m1024_8m_seed20261219")
    b_spec = next(sp for sp in q_doc["specs"] if sp["run_id"] == "supply_blind_config_b_m1024_8m_seed20261219")
    differing = {k for k in a_spec if a_spec[k] != b_spec[k]}
    assert differing == {"run_id", "experiment", "phase", "config_id", "frozen_prediction_rel_path"}
    assert (b_spec["experiment"], b_spec["phase"], b_spec["config_id"]) == (EXPERIMENT_SUPPLY_COLLAPSE, PHASE_BLIND, CONFIG_B_ID)
    assert b_spec["frozen_prediction_rel_path"] == FROZEN_SUPPLY_REL_PATH

    # Worker gate: a Git-free code bundle runs a blind spec only with the frozen file the queue was built from
    bundle = tmp_path / "code_bundle_without_git"
    (bundle / FROZEN_SUPPLY_REL_PATH).parent.mkdir(parents=True)
    shutil.copy(out, bundle / FROZEN_SUPPLY_REL_PATH)
    blind_spec = ProspectiveRunSpec.from_dict(b_spec)
    enforce_prospective_phase_and_blind_gate(blind_spec, allow_phase="blind", frozen_prediction_sha256=q_doc["frozen_prediction_sha256"], code_root=bundle)
    with pytest.raises(RuntimeError, match="blind gate blocked"):
        enforce_prospective_phase_and_blind_gate(blind_spec, allow_phase="blind", frozen_prediction_sha256="0" * 64, code_root=bundle)

    def blind_runs(name: str, true_ratio: float, skip: int = 0) -> Path:
        """Config B receipts on Config A's planted curve read at `true_ratio * P_total`."""
        runs = work / name
        for sp in q_doc["specs"][skip:]:
            _emit_receipt(runs, sp, scale_s=env["curve_scale"] / true_ratio, p_total=design["P_total_by_tier"][sp["scale_id"]])
        return runs

    # Evaluation refuses incomplete blind data, then applies the frozen rule
    with pytest.raises(RuntimeError, match="Incomplete design"):
        evaluate_supply_collapse(blind_runs("blind_incomplete", ratio, skip=1), work / "eval_incomplete.json", frozen_pred_json=out)
    ev = evaluate_supply_collapse(blind_runs("blind_supported", ratio), work / "eval_supported.json", frozen_pred_json=out)
    prim = ev["primary"]
    assert ev["verdict"] == "supported", prim
    assert prim["status"] == "resolved" and abs(prim["delta_hat"] - math.log(ratio)) < 0.05
    assert prim["bootstrap_valid_fraction"] == 1.0 and prim["interval95"][0] > 0.0
    assert prim["interval95"][0] <= prim["delta_hat"] <= prim["interval95"][1]
    assert ev["decision_rule"] == dsm.SUPPLY_DECISION_RULE_TEXT and len(ev["blind_receipts"]) == 24
    collapse = ev["reported_only"]["collapse"]
    assert collapse["rmsd_against_c_j_P"] < 0.2 * collapse["rmsd_against_P"]
    assert set(ev["reported_only"]["P_theta"]) == {CONFIG_A_ID, CONFIG_B_ID}

    # Null world: Config B's curve is Config A's at equal parameter counts
    ev_null = evaluate_supply_collapse(blind_runs("blind_null", 1.0), work / "eval_null.json", frozen_pred_json=out)
    assert ev_null["verdict"] == "refuted", ev_null["primary"]
    assert abs(ev_null["primary"]["delta_hat"]) < 0.01 and ev_null["conditions"]["closer_to_null_than_prediction"]
    # A shift the tiers cannot bracket is never extrapolated into a verdict
    ev_far = evaluate_supply_collapse(blind_runs("blind_far", 0.1), work / "eval_far.json", frozen_pred_json=out)
    assert ev_far["verdict"] == "inconclusive" and ev_far["primary"]["status"] == "unresolved"
    assert ev_far["primary"]["bootstrap_valid_fraction"] == 0.0 and ev_far["primary"]["interval95"] is None
    # Config B on another corpus, or at parameter counts other than the frozen design's, is not evaluated
    other = blind_runs("blind_other_corpus", ratio)
    victim = other / f"{b_spec['run_id']}.json"
    doc = json.loads(victim.read_text(encoding="utf-8"))
    atomic_write_canonical_infosd_json(victim, {**doc, "realized_dataset_d_tokens": doc["realized_dataset_d_tokens"] + 16})
    with pytest.raises(RuntimeError, match="not trained on Config A's corpus"):
        evaluate_supply_collapse(other, work / "eval_other.json", frozen_pred_json=out)
    nominal = work / "blind_nominal_p"
    _emit_specs(nominal, q_doc["specs"], lambda m: env["curve_scale"])
    with pytest.raises(RuntimeError, match="differs from the frozen design"):
        evaluate_supply_collapse(nominal, work / "eval_nominal.json", frozen_pred_json=out)

    # A prediction too close to the null is declared non-diagnostic at freeze time and never queued
    weak = repo / "configs/prospective_validation/frozen_supply_predictions_weak.json"
    weak_b = _supply_calibration(work / "calibration_b_weak.json", {CONFIG_B_ID: tuple(1.2 * c for c in c_a)}, p_total=env["p_total"])
    frozen_weak = freeze_supply_predictions([calibrations[0], weak_b], env["runs"], weak, frozen_demand_json=env["demand"], n_bootstrap=50)
    assert frozen_weak["prediction"]["verdict_at_freeze"] == "non_diagnostic"
    _commit(repo, [weak, Path(f"{weak}.sha256")])
    with pytest.raises(RuntimeError, match="'non_diagnostic' at freeze time.*not queued"):
        queue_supply_blind_specs(work / "weak_queue.json", frozen_pred_json=weak)
    ev_weak = evaluate_supply_collapse(work / "no_runs", work / "eval_weak.json", frozen_pred_json=weak)
    assert ev_weak["verdict"] == "non_diagnostic" and "primary" not in ev_weak

    # A frozen file edited and re-committed is refused by the queue and the evaluation (a re-freeze needs a new path)
    atomic_write_canonical_infosd_json(out, {**frozen, "frozen_at_utc": "2099-01-01T00:00:00+00:00"})
    _commit(repo, [out, Path(f"{out}.sha256")])
    for refused in (
        lambda: evaluate_supply_collapse(work / "blind_supported", work / "eval_refrozen.json", frozen_pred_json=out),
        lambda: queue_supply_blind_specs(work / "requeue.json", frozen_pred_json=out),
    ):
        with pytest.raises(RuntimeError, match="committed exactly once.*new path"):
            refused()
    # The demand freeze is not a supply freeze
    with pytest.raises(RuntimeError, match="Schema mismatch"):
        queue_supply_blind_specs(work / "wrong_file_queue.json", frozen_pred_json=env["demand"])


def test_random_supply_trajectory_weights_and_exact_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registered = supply_trajectory_epoch_grid(dsm.SUPPLY_CALIBRATION_EPOCHS, 32)
    assert registered[:4] == [1, 2, 3, 4] and registered[-5:] == [4000, 4480, 5987, 7200, 8000] and len(registered) == 32
    assert supply_trajectory_epoch_grid(8000, 2) == [1, 4000, 7200, 8000]
    with pytest.raises(ValueError, match="multiple of 10"):
        supply_trajectory_epoch_grid(1205, 20)
    with pytest.raises(ValueError, match="distinct members"):
        calibrate_pure_random_supply(tmp_path / "config_c", configs=(dsm.CONFIG_C_MLM40_ID,), device="cpu")

    kw: dict[str, Any] = {
        "configs": (CONFIG_A_ID, CONFIG_B_ID),
        "calibration_scale_id": 90_000,
        "d_rand_master_tokens": 1_536,
        "scale_pool_with_p": False,
        "epochs": 20,
        "seq_len": 16,
        "batch_size": 32,
        "optimizer_name": "adamw",
        "peak_lr_override": 5.0e-3,
        "precision": "fp32",
        "eval_max_sequences": 24,
        "eval_draws": 1,
        "device": "cpu",
        "trajectory_points": 3,
    }
    grid = [1, 4, 10, 18, 20]
    ref_dir = tmp_path / "uninterrupted"
    ref = calibrate_pure_random_supply(ref_dir, checkpoint_interval_sec=1.0e9, **kw)

    class _Preempted(Exception):
        pass

    real_save = dsm.atomic_torch_save
    n_saves = {"n": 0}

    def _save_then_preempt(path: Path, payload: dict[str, Any]) -> None:
        real_save(path, payload)
        n_saves["n"] += 1
        # Config A, 3 optimizer steps per epoch, one checkpoint per step and one weight file at epoch 1:
        # the 12th save is the checkpoint after the second step of trajectory epoch 4
        if n_saves["n"] == 12:
            raise _Preempted

    monkeypatch.setattr(dsm, "atomic_torch_save", _save_then_preempt)
    resumed_dir = tmp_path / "preempted"
    with pytest.raises(_Preempted):
        calibrate_pure_random_supply(resumed_dir, checkpoint_interval_sec=0.0, **kw)
    monkeypatch.setattr(dsm, "atomic_torch_save", real_save)
    ckpts = list((resumed_dir / "checkpoints").glob("*.pt"))
    assert len(ckpts) == 1 and CONFIG_A_ID in ckpts[0].name
    ck = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    assert (ck["next_epoch"], ck["next_microstep"]) == (4, 2) and ck["epoch_objective_sums"][0][1] > 0.0
    with pytest.raises(RuntimeError, match="cannot be resumed exactly"):
        calibrate_pure_random_supply(resumed_dir, checkpoint_interval_sec=1.0e9, **{**kw, "peak_lr_override": 1.0e-3})
    resumed = calibrate_pure_random_supply(resumed_dir, checkpoint_interval_sec=1.0e9, **kw)

    sup = ref["supply"]
    assert resumed["supply"] == sup and ref["trajectory_epoch_grid"] == grid
    h_ref = sup["H_ref"]
    for cid in kw["configs"]:
        rec, rec_r = ref["configs"][cid], resumed["configs"][cid]
        assert rec["memorization_reference"] == dsm.SUPPLY_REFERENCE_PROTOCOL
        assert rec["trajectory_epoch_grid"] == grid and [p["epoch"] for p in rec["trajectory"]] == grid
        # Exact resume, including the training-loss mean of the epoch the preemption interrupted
        assert rec["trajectory"] == rec_r["trajectory"]
        assert rec["training"]["training_mask_rate"] == rec["readout"]["mask_rate"] == 0.15
        assert len({pt["H_unigram"] for pt in rec["trajectory"]}) == 1  # one fixed held-out readout sample
        for pt, c_pt in zip(rec["trajectory"], sup["configs"][cid]["c_trajectory"]):
            assert pt["L_heldout_cal"] <= pt["L_heldout_raw"] and pt["T_heldout"] > 0.0
            assert h_ref <= min(pt["H_unigram"], pt["L_heldout_cal"])
            assert 0.0 < pt["L_objective_epoch_mean"] and abs(pt["L_objective_epoch_mean"] - pt["L_train"]) < 1.0
            expect = rec["d_rand_tokens"] * max(0.0, h_ref - pt["L_train"]) / rec["parameter_counts"]["n_params_total"]
            assert math.isclose(c_pt["c_tot_t"], expect, rel_tol=1e-12, abs_tol=0.0)
        prov = rec["provisional_supply"]
        assert prov["H_ref"] >= h_ref and set(prov["configs"]) == {cid}

        # The weights of every trajectory epoch are kept, identical after the resume, and reproduce the readout
        for out_dir, record in ((ref_dir, rec), (resumed_dir, rec_r)):
            kept = sorted((out_dir / record["trajectory_weights_dir"]).glob("epoch_*.pt"))
            assert [p.name for p in kept] == [f"epoch_{e:02d}.pt" for e in grid]
        for e in grid:
            a, b = (torch.load(d / rec["trajectory_weights_dir"] / f"epoch_{e:02d}.pt", map_location="cpu", weights_only=False) for d in (ref_dir, resumed_dir))
            assert a["epoch"] == e and a["model_state_dict"].keys() == b["model_state_dict"].keys()
            assert all(torch.equal(v, b["model_state_dict"][k]) for k, v in a["model_state_dict"].items())
        # A kept weight file, loaded into the configuration's constructor, reproduces the recorded readout
        model, _, _ = dsm.build_prospective_config_model(
            cid, rec["scale_id"], target_p_total=rec["target_p_total"], max_seq_len=32, device=torch.device("cpu")
        )
        model.load_state_dict(a["model_state_dict"], strict=True)
        pool = dsm._build_or_load_frozen_random_aa_store(d_rand_tokens=1_536, seq_len=16, data_seed=rec["seed"], cache_dir=None)
        n_eval = rec["readout"]["n_sequences"]
        train_slice = dsm.PackedSequenceStore(
            tokens_flat=pool.tokens_flat[: pool.offsets[n_eval]], offsets=pool.offsets[: n_eval + 1], lengths=pool.lengths[:n_eval]
        )
        again = dsm._random_pool_readout(
            model, train_slice, forward_batch=32, precision="fp32", n_draws=1, eval_seed=rec["readout"]["eval_seed"], ctx=dsm.setup_distributed(device="cpu")
        )
        assert math.isclose(again["L"], rec["trajectory"][-1]["L_train"], rel_tol=1.0e-9)
    assert h_ref in {v for rec in ref["configs"].values() for pt in rec["trajectory"] for v in (pt["H_unigram"], pt["L_heldout_cal"])}
    assert not any((resumed_dir / "checkpoints").glob("*.pt"))

    # A finished config is reused from its sealed record; the other one is calibrated alone and merged at freeze
    only_b = calibrate_pure_random_supply(resumed_dir, checkpoint_interval_sec=1.0e9, **{**kw, "configs": (CONFIG_B_ID,)})
    assert only_b["configs"][CONFIG_B_ID]["trajectory"] == ref["configs"][CONFIG_B_ID]["trajectory"]
