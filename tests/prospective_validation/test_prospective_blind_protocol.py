"""CPU tests for the pre-registered demand freeze, blind gate and blind evaluation, and for the supply-collapse
measurement."""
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
    PHASE_BLIND,
    PHASE_MEASUREMENT,
    PROSPECTIVE_RUN_RECEIPT_SCHEMA,
    ProspectiveRunSpec,
    admissible_log_shift_range,
    atomic_write_canonical_infosd_json,
    bootstrap_horizontal_log_shift,
    calibrate_pure_random_supply,
    classify_demand_verdict,
    enforce_prospective_phase_and_blind_gate,
    estimate_horizontal_log_shift,
    evaluate_demand_blind,
    evaluate_supply_collapse,
    fit_demand_models,
    freeze_demand_predictions,
    isotonic_non_decreasing,
    load_published_demand_prior,
    queue_demand_blind_specs,
    queue_demand_calibration_specs,
    queue_supply_collapse_specs,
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
# P_total of the design at M = 1024: Config A's receipts and Config B's constructor
P_TOTAL_A = (1_003_680, 1_500_736, 1_999_392, 3_993_152, 8_010_048, 20_003_520, 49_865_216, 124_839_936)
P_TOTAL_B = (999_166, 1_500_786, 1_999_296, 3_999_294, 8_000_118, 20_000_172, 49_996_684, 124_997_518)


def _shift(ref_means: list[float], means: list[float]) -> dict[str, Any]:
    return estimate_horizontal_log_shift(
        P_TOTAL_A, ref_means, P_TOTAL_B, means, ref_n_seeds=[3] * len(P_TOTAL_A), n_seeds=[3] * len(P_TOTAL_B)
    )


def test_horizontal_log_shift_recovers_planted_shifts_with_every_tier_in_the_fit() -> None:
    def log_linear(p_val: float) -> float:
        return 0.17 + 0.0167 * math.log(p_val)

    def saturating(p_val: float) -> float:
        return 0.5 * (1.0 - math.exp(-((p_val / 2.0e7) ** 0.4)))

    unresolved = {"status": "unresolved", "delta_hat": None, "residual_mean_square": None, "n_tiers_inside_reference_range": None, "curve_slope_per_ln_P": None, "pinned_end": None}
    for curve, tol in ((log_linear, 2.0e-4), (saturating, 5.0e-3)):
        ref = [curve(p) for p in P_TOTAL_A]
        for delta in (math.log(3.0), math.log(1.8), -math.log(2.0)):
            res = _shift(ref, [curve(p * math.exp(delta)) for p in P_TOTAL_B])
            assert res["status"] == "resolved" and abs(res["delta_hat"] - delta) < tol, (curve.__name__, delta, res)
        # Shift ln 3 moves Config B's two largest tiers beyond Config A's range; they stay in the fit
        assert _shift(ref, [curve(3.0 * p) for p in P_TOTAL_B])["n_tiers_inside_reference_range"] == 6
        # Negative case: the same curve at the same parameter counts is no shift
        same = _shift(ref, [curve(p) for p in P_TOTAL_B])
        assert same["status"] == "resolved" and abs(same["delta_hat"]) < tol
        # A shift beyond the admissible range is reported as unresolved at either end, never as the bound,
        # and names the end it pinned at so a bootstrap draw can be censored there rather than dropped
        for delta, end in ((-math.log(6.0), "low"), (math.log(12.0), "high")):
            assert _shift(ref, [curve(p * math.exp(delta)) for p in P_TOTAL_B]) == {
                **unresolved,
                "reason": "minimum_at_end_of_admissible_shifts",
                "pinned_end": end,
            }
    assert math.isclose(_shift(ref, ref)["curve_slope_per_ln_P"], 0.0636, abs_tol=1.0e-3)  # mean slope of `saturating`

    # Limit of the smooth curve: a knee that is flat above 50M is not a cubic in ln P. The shift is then
    # underestimated, and the residual of the fit shows it
    def sharp_knee(p_val: float) -> float:
        return 1.0 - math.exp(-p_val / 8.0e6)

    sharp = _shift([sharp_knee(p) for p in P_TOTAL_A], [sharp_knee(1.8 * p) for p in P_TOTAL_B])
    assert 0.03 < math.log(1.8) - sharp["delta_hat"] < 0.1 and sharp["residual_mean_square"] > 1.0e-3

    # Admissible shifts keep five Config B tiers inside Config A's range: 4m must not fall below A's 1m tier
    lo, hi = admissible_log_shift_range(P_TOTAL_A, P_TOTAL_B)
    assert 0.0 <= lo - math.log(P_TOTAL_A[0] / P_TOTAL_B[3]) < dsm.SUPPLY_SHIFT_GRID_STEP
    assert hi == dsm.SUPPLY_SHIFT_SEARCH_LOG_RANGE == math.log(8.0)
    # Minimum-tier rule: four tiers can never locate a shift, and one reference tier is no curve
    ref = [log_linear(p) for p in P_TOTAL_A]
    few = estimate_horizontal_log_shift(
        P_TOTAL_A, ref, P_TOTAL_B[2:6], [log_linear(p) for p in P_TOTAL_B[2:6]], ref_n_seeds=[3] * 8, n_seeds=[3] * 4
    )
    assert few == {**unresolved, "reason": "fewer_than_min_tiers_inside_reference_range"}
    assert admissible_log_shift_range(P_TOTAL_A, P_TOTAL_B[2:6]) is None
    one_tier = estimate_horizontal_log_shift(P_TOTAL_A[:1], ref[:1], P_TOTAL_B, ref, ref_n_seeds=[3], n_seeds=[3] * 8)
    assert one_tier["reason"] == "fewer_than_two_reference_tiers"

    # Bootstrap: both curves are drawn from their own pooled seed noise; a curve without a replicated cell has none
    spread = (-0.004, 0.0, 0.004)

    def cells(p_tiers: tuple[int, ...], factor: float, outlier: float | None = None) -> list[dict[str, Any]]:
        """Three seeds per tier around `log_linear(factor * P)`; with `outlier`, the largest tier has one seed
        displaced by it."""
        seeds = [spread] * (len(p_tiers) - 1) + [spread if outlier is None else (outlier,)]
        return [
            {"P_total": float(p), "delta_h_shared_cal": [0.0] * len(s), "delta_h_family": [log_linear(factor * p) + e for e in s]}
            for p, s in zip(p_tiers, seeds)
        ]

    rng = np.random.default_rng(0)
    noisy = bootstrap_horizontal_log_shift(cells(P_TOTAL_A, 1.0), cells(P_TOTAL_B, 2.0), n_draws=40, rng=rng)
    assert np.isfinite(noisy).all() and noisy.std() > 0.0 and abs(float(np.median(noisy)) - math.log(2.0)) < 0.1
    single_seeds = [{**c, "delta_h_shared_cal": c["delta_h_shared_cal"][:1], "delta_h_family": c["delta_h_family"][1:2]} for c in cells(P_TOTAL_B, 2.0)]
    assert bootstrap_horizontal_log_shift(cells(P_TOTAL_A, 1.0), single_seeds, n_draws=3, rng=rng) is None
    # A single-seed tier takes the curve's pooled seed noise: its mean is sqrt(3) times as uncertain as a three-seed tier's
    mixed = [np.asarray([0.0]), *(np.asarray(spread) for _ in range(7))]
    assert dsm._curve_seed_sd(mixed) == {"sd": 0.004, "df": 14}
    sd_by_tier = dsm._tier_mean_draws(mixed, n_draws=20_000, rng=rng).std(axis=0)
    assert abs(sd_by_tier[0] / sd_by_tier[1:].mean() - math.sqrt(3.0)) < 0.05

    # One outlying end tier (a single seed 0.015 below its curve, on one tier grid shared by both curves) moves
    # the estimate by that run's weight in the fit and no further: nothing pins it, with or without a shift
    shared = P_TOTAL_A[:7]
    admissible = admissible_log_shift_range(shared, shared)
    for delta, displaced in ((0.0, 0.051), (math.log(1.8), 0.071)):
        for outlier, moved in ((None, 0.0), (-0.015, displaced)):
            ref_cells, shifted_cells = cells(shared, 1.0, outlier), cells(shared, math.exp(delta))
            (ref_p, ref_vals), (p, vals) = dsm._curve_of_cells(ref_cells), dsm._curve_of_cells(shifted_cells)
            point = estimate_horizontal_log_shift(
                ref_p, [v.mean() for v in ref_vals], p, [v.mean() for v in vals], ref_n_seeds=[v.size for v in ref_vals], n_seeds=[v.size for v in vals]
            )
            assert abs(point["delta_hat"] - delta - moved) < 5.0e-3, (delta, outlier, point)
            draws = bootstrap_horizontal_log_shift(ref_cells, shifted_cells, n_draws=400, rng=rng)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            assert admissible[0] < lo < delta < hi < admissible[1] and hi - lo > 0.25, (delta, outlier, lo, hi)
            assert np.mean(np.abs(draws - np.median(draws)) < 1.0e-3) < 0.05  # no atom in the draws


def test_pooled_seed_noise_bootstrap_covers_at_its_nominal_level_with_three_seeds() -> None:
    """Simulated coverage of the 95% intervals of the supply shift and of the common-core offsets and trends,
    for two eight-tier curves with three seeds per cell and a known shift.

    The same simulation with 4,000 replicates of 1,000 draws (shift: 1,000 replicates of 500 draws) gave, with
    equal Gaussian seed noise at every tier, 0.956 for a tier offset, 0.951 for the mean offset, 0.961 for the
    trend and 0.952 for the shift; resampling the three seeds of each cell, the method this one replaced, gave
    0.80, 0.88, 0.88 and 0.87. With the per-tier seed noise of the registered demand cells the pooled method
    gave 0.94, 0.95 and 0.94 for the mean offset, the trend and the shift (resampling: 0.86, 0.87, 0.86), and
    for the offset of one tier between 0.75 at the noisiest tier and 1.00 at the quietest. The shift estimate
    itself is unbiased there (mean error -0.002 at a standard deviation of 0.09).
    """
    slope, delta = 0.0172, 0.5
    log_p = np.log(np.asarray(P_TOTAL_A, dtype=np.float64))
    truth_a = 0.394 + slope * (log_p - math.log(1.0e6))
    truth_b = truth_a + slope * delta  # the same log-linear curve read at P e^delta
    trend_weights = (log_p - log_p.mean()) / float(((log_p - log_p.mean()) ** 2).sum())
    truths = np.r_[np.full(log_p.size, slope * delta), slope * delta, 0.0]  # tier offsets, mean offset, trend
    equal_sd = np.full(log_p.size, 0.005)
    # Seed SD of the reusable gain in the registered demand cells by capacity tier (bits/res, pooled over M)
    registered_sd = 1.0e-3 * np.asarray([2.31, 2.69, 5.23, 1.44, 3.15, 8.17, 9.24, 3.65])
    rng = np.random.default_rng(20261210)

    def curves(seed_sd: np.ndarray) -> tuple[np.ndarray, ...]:
        return tuple(truth[:, None] + seed_sd[:, None] * rng.standard_normal((log_p.size, 3)) for truth in (truth_a, truth_b))

    def offset_coverage(seed_sd: np.ndarray, n_replicates: int = 1500) -> dict[str, Any]:
        hits = np.zeros(truths.size)
        for _ in range(n_replicates):
            a, b = curves(seed_sd)
            offsets = dsm._tier_mean_draws(list(b), n_draws=400, rng=rng) - dsm._tier_mean_draws(list(a), n_draws=400, rng=rng)
            statistics = np.column_stack([offsets, offsets.mean(axis=1), offsets @ trend_weights])
            lo, hi = np.quantile(statistics, [0.025, 0.975], axis=0)
            hits += (lo <= truths) & (truths <= hi)
        rate = hits / n_replicates
        return {"tier_offset": rate[:-2], "mean_offset": float(rate[-2]), "trend": float(rate[-1])}

    equal = offset_coverage(equal_sd)
    assert 0.935 <= equal["tier_offset"].min() and equal["tier_offset"].max() <= 0.975, equal
    assert 0.935 <= equal["mean_offset"] <= 0.975 and 0.935 <= equal["trend"] <= 0.975, equal
    # Limitation of one seed SD per curve: unequal noise leaves the whole-curve intervals near their level and
    # makes the interval of one tier too narrow at the noisiest tier, too wide at the quietest
    unequal = offset_coverage(registered_sd)
    assert 0.925 <= unequal["mean_offset"] <= 0.975 and 0.925 <= unequal["trend"] <= 0.975, unequal
    assert unequal["tier_offset"][registered_sd.argmax()] < 0.85 and unequal["tier_offset"][registered_sd.argmin()] > 0.99, unequal

    def as_cells(values: np.ndarray) -> list[dict[str, Any]]:
        return [{"P_total": float(p), "delta_h_shared_cal": [0.0] * 3, "delta_h_family": v.tolist()} for p, v in zip(P_TOTAL_A, values)]

    n_replicates, hits, errors = 120, 0, []
    for _ in range(n_replicates):
        a, b = curves(equal_sd)
        estimate = estimate_horizontal_log_shift(
            P_TOTAL_A, a.mean(axis=1), P_TOTAL_A, b.mean(axis=1), ref_n_seeds=[3] * log_p.size, n_seeds=[3] * log_p.size
        )
        errors.append(estimate["delta_hat"] - delta)
        draws = bootstrap_horizontal_log_shift(as_cells(a), as_cells(b), n_draws=120, rng=rng)
        assert np.isfinite(draws).all()
        lo, hi = np.quantile(draws, [0.025, 0.975])
        hits += bool(lo <= delta <= hi)
    assert hits / n_replicates >= 0.92, hits / n_replicates
    assert abs(float(np.mean(errors))) < 0.03, np.mean(errors)  # three standard errors of the mean error


SUPPLY_GRID = supply_trajectory_epoch_grid(SUPPLY_E_MAX, 32)
SUPPLY_D_RAND = 6_400_000
SUPPLY_READOUT = {"mask_rate": 0.15, "n_sequences": 4096, "n_draws": 8, "eval_seed": 20261764, "heldout_seed": 21261212}
# P_total of the 8m calibration models, from the architecture solver of each configuration's one constructor
SUPPLY_P_CAL = {CONFIG_A_ID: P_TOTAL_A[4], CONFIG_B_ID: P_TOTAL_B[4]}


def _write_calibration(out_dir: Path, cid: str, c_of_epoch: Callable[[int], float], *, reached: int | None = None, **overrides: Any) -> None:
    """One config's `calibrate-random-supply` output with `c_j(E) = c_of_epoch(E)` against the unigram entropy:
    its sealed record, or, when only the epochs up to `reached` exist, the rolling checkpoint of a running job."""
    trajectory = [
        {
            "epoch": e,
            "L_train": LOG2_20 - c_of_epoch(e) * SUPPLY_P_CAL[cid] / SUPPLY_D_RAND,
            "L_objective_epoch_mean": LOG2_20 - 0.9 * c_of_epoch(e) * SUPPLY_P_CAL[cid] / SUPPLY_D_RAND,
            "L_heldout_raw": LOG2_20 + 0.05,
            "L_heldout_cal": LOG2_20 + 0.01,
            "T_heldout": 1.2,
            "H_unigram": LOG2_20,
        }
        for e in SUPPLY_GRID
        if reached is None or e <= reached
    ]
    tag = f"random_supply_{cid}_8m_d{SUPPLY_D_RAND}_ep{SUPPLY_E_MAX}_s20261209"
    if reached is None:
        atomic_write_canonical_infosd_json(
            out_dir / f"{tag}.json",
            {
                "config_id": cid,
                "d_rand_tokens": SUPPLY_D_RAND,
                "seed": 20261209,
                "epochs": SUPPLY_E_MAX,
                "memorization_reference": dsm.SUPPLY_REFERENCE_PROTOCOL,
                "readout": SUPPLY_READOUT,
                "trajectory_epoch_grid": SUPPLY_GRID,
                "trajectory": trajectory,
                "parameter_counts": {"n_params_total": SUPPLY_P_CAL[cid]},
                **overrides,
            },
        )
    else:
        (out_dir / "checkpoints").mkdir(parents=True)
        contract = {"readout": SUPPLY_READOUT, "trajectory_epoch_grid": SUPPLY_GRID, "trajectory_fields": list(dsm.SUPPLY_TRAJECTORY_FIELDS)}
        torch.save({"cfg_tag": tag, "resume_contract": contract, "trajectory": trajectory}, out_dir / "checkpoints" / f"{tag}.pt")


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
            "seed": 20261209,
            "epochs": 1200,
            "readout": SUPPLY_READOUT,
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
    # A trajectory that has not reached its final epoch yields c_j at the epochs it holds
    partial = dsm.supply_constants_from_trajectories({CONFIG_A_ID: {**rec_a, "trajectory": rec_a["trajectory"][:3]}})
    assert [pt["epoch"] for pt in partial["configs"][CONFIG_A_ID]["c_trajectory"]] == [300, 600, 900]
    assert math.isclose(partial["configs"][CONFIG_A_ID]["c_trajectory"][-1]["c_tot_t"], 4.3195 - 3.81)
    # Records without the full trajectory fields, or of two random-data specifications, are never re-interpreted
    for field in ("T_heldout", "L_objective_epoch_mean"):
        with pytest.raises(RuntimeError, match="lacks fields"):
            dsm.supply_constants_from_trajectories({CONFIG_A_ID: {**rec_a, "trajectory": [{**rec_a["trajectory"][0], field: None}]}})
    with pytest.raises(RuntimeError, match="differ in their random-data specification"):
        dsm.supply_constants_from_trajectories({CONFIG_A_ID: rec_a, CONFIG_B_ID: {**rec_b, "d_rand_tokens": 2_000_000}})


def _supply_repo(tmp_path: Path) -> dict[str, Any]:
    """Committed demand freeze of a design with three seeds in each tier (planted saturating curves)."""

    def law(m_val: int) -> float:
        return KAPPA * _k_reuse(m_val)

    repo, work = tmp_path / "repo", tmp_path / "work"
    _init_repo(repo)
    work.mkdir()
    queue = work / "demand_calibration_queue.json"
    doc = queue_demand_calibration_specs(
        queue, calibration_m_tiers=CAL_M, capacity_tiers=SUPPLY_TIERS, multi_seed_tiers=SUPPLY_TIERS, seeds=SEEDS
    )
    # The queue builder leaves the 1.5m tier single-seed; the committed design queue holds all three seeds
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
    return {"work": work, "queue": queue, "runs": runs, "demand": demand, "curve_scale": law(1024)}


def test_supply_collapse_queue_and_direct_measurement_end_to_end(tmp_path: Path) -> None:
    env = _supply_repo(tmp_path)
    work, demand = env["work"], env["demand"]
    ratio = 1.8

    # Queue: only the demand design is needed; one seed of every tier first, largest tier first
    q_doc = queue_supply_collapse_specs(work / "supply_collapse_queue.json", frozen_demand_json=demand)
    assert (q_doc["n_specs"], q_doc["phase"], q_doc["config_id"]) == (24, PHASE_MEASUREMENT, CONFIG_B_ID)
    assert "frozen_prediction_sha256" not in q_doc
    assert [(sp["scale_id"], sp["seed"]) for sp in q_doc["specs"][:9]] == [(t, SEEDS[0]) for t in reversed(SUPPLY_TIERS)] + [("125m", SEEDS[1])]
    assert sorted(sp["run_id"] for sp in q_doc["specs"]) == sorted(
        f"supply_collapse_config_b_m1024_{tier.replace('.', 'p')}_seed{seed}" for tier in SUPPLY_TIERS for seed in SEEDS
    )
    a_spec = next(sp for sp in _all_calibration_specs([env["queue"]]) if sp["run_id"] == "demand_cal_m1024_8m_seed20261219")
    b_spec = next(sp for sp in q_doc["specs"] if sp["run_id"] == "supply_collapse_config_b_m1024_8m_seed20261219")
    assert {k for k in a_spec if a_spec[k] != b_spec[k]} == {"run_id", "experiment", "phase", "config_id"}
    assert (b_spec["experiment"], b_spec["config_id"], b_spec["frozen_prediction_rel_path"]) == (EXPERIMENT_SUPPLY_COLLAPSE, CONFIG_B_ID, None)

    # Worker gate: an open measurement needs no frozen file, but cannot carry a blind demand tier or a demand run
    def gate(allow_phase: str, **changed: Any) -> None:
        enforce_prospective_phase_and_blind_gate(ProspectiveRunSpec.from_dict({**b_spec, **changed}), allow_phase=allow_phase, code_root=tmp_path / "code_bundle_without_frozen_files")

    gate("measurement")
    with pytest.raises(RuntimeError, match="Worker phase guard blocked"):
        gate("blind")
    with pytest.raises(RuntimeError, match="Measurement phase guard blocked"):
        gate("measurement", m_superfamilies=4096)
    with pytest.raises(RuntimeError, match="Measurement phase guard blocked"):
        gate("measurement", experiment=dsm.EXPERIMENT_DEMAND_MATRIX)
    with pytest.raises(RuntimeError, match="has blind runs"):
        gate("blind", phase="blind")

    def config_b_runs(name: str, true_ratio: float, specs: list[dict[str, Any]], *, own_p_total: bool = True) -> Path:
        """Config B receipts on Config A's planted curve read at `true_ratio * P_total`."""
        runs = work / name / "runs"
        for sp in specs:
            p_total = P_TOTAL_B[SUPPLY_TIERS.index(sp["scale_id"])] if own_p_total else None
            _emit_receipt(runs, sp, scale_s=env["curve_scale"] / true_ratio, p_total=p_total)
        return runs

    def measure(name: str, calibration_dirs: list[Path], runs: Path) -> dict[str, Any]:
        return evaluate_supply_collapse(
            calibration_dirs, env["runs"], runs, work / f"{name}.json", frozen_demand_json=demand, n_bootstrap=200, bootstrap_seed=11
        )

    def c_a(epoch: int) -> float:
        return max(0.0, 0.1 * math.log(epoch / 100.0))  # memorization starts after epoch 100

    # Interim reading: Config A's calibration is finished, Config B's has reached epoch 3353 with a ratio that
    # still drifts, and 10 of the 24 Config B runs exist
    cal_a, cal_b_running = work / "calibration_a", work / "calibration_b_running"
    _write_calibration(cal_a, CONFIG_A_ID, c_a)
    _write_calibration(cal_b_running, CONFIG_B_ID, lambda e: ratio * c_a(e) * (e / SUPPLY_E_MAX) ** 0.05, reached=3353)
    interim = measure("interim", [cal_a, cal_b_running], config_b_runs("interim", ratio, q_doc["specs"][:10]))
    pred, shift = interim["prediction"], interim["shift"]
    assert (pred["epoch"], pred["final"], pred["octave_start_epoch"]) == (3353, False, 1877)
    assert math.isclose(pred["delta_pred"], math.log(ratio) + 0.05 * math.log(3353 / SUPPLY_E_MAX), rel_tol=1e-9)
    assert math.isclose(pred["log_ratio_drift_last_octave"], 0.05 * math.log(3353 / 1877), rel_tol=1e-6)
    cal = interim["calibration"]
    assert cal["H_ref"] == LOG2_20 and cal["unusable"] == {} and cal["not_found"] == []
    assert {cid: (c["complete"], c["latest_epoch"], c["P_total"]) for cid, c in cal["configs"].items()} == {
        CONFIG_A_ID: (True, SUPPLY_E_MAX, P_TOTAL_A[4]),
        CONFIG_B_ID: (False, 3353, P_TOTAL_B[4]),
    }
    rows = {row["epoch"]: row for row in cal["trajectory"]}
    assert list(rows) == SUPPLY_GRID
    assert rows[58]["c_tot_t"] == {CONFIG_A_ID: 0.0, CONFIG_B_ID: 0.0} and rows[58]["log_ratio_c_B_over_c_A"] is None
    assert math.isclose(rows[3353]["c_tot_t"][CONFIG_A_ID], c_a(3353), rel_tol=1e-9)
    assert rows[SUPPLY_E_MAX]["c_tot_t"][CONFIG_B_ID] is None and rows[SUPPLY_E_MAX]["log_ratio_c_B_over_c_A"] is None
    runs_b = interim["natural_runs"][CONFIG_B_ID]
    assert (runs_b["n_present"], len(runs_b["missing"]), len(runs_b["receipts"])) == (10, 14, 10)
    assert runs_b["missing"][0] == {"scale_id": "20m", "seed": SEEDS[1], "run_id": f"supply_collapse_config_b_m1024_20m_seed{SEEDS[1]}"}
    assert interim["natural_runs"][CONFIG_A_ID]["n_present"] == 24 and interim["natural_runs"][CONFIG_A_ID]["missing"] == []
    # The planted curve is flat above 50M, which the cubic shared curve reads as a slightly smaller shift
    assert shift["status"] == "resolved" and -0.1 < shift["delta_hat"] - math.log(ratio) < 0.0
    # Interval: each curve's seed noise is pooled over its replicated cells (Config B: its two tiers with two seeds)
    boot = shift["bootstrap"]
    assert boot["method"] == dsm.POOLED_SCALE_BOOTSTRAP_NOTE and (boot["n_draws"], boot["n_unresolved_draws"]) == (200, 0)
    assert {cid: sd["df"] for cid, sd in boot["seed_sd_by_config"].items()} == {CONFIG_A_ID: 16, CONFIG_B_ID: 2}
    assert math.isclose(boot["seed_sd_by_config"][CONFIG_B_ID]["sd"], 0.001, rel_tol=1e-6)
    assert shift["interval95"][0] < shift["delta_hat"] < shift["interval95"][1] and shift["interval_covers"]["delta_null"] is False
    for phrase in (
        "at epoch 3353 (calibration not finished)",
        "14 of 24 Config B runs are missing",
        "seed noise pooled over 16 degrees of freedom for Config A and 2 for Config B",
    ):
        assert phrase in interim["reading"], interim["reading"]
    # With one seed in every Config B tier there is a point estimate and no interval
    first_seed = measure("first_seed", [cal_a, cal_b_running], config_b_runs("first_seed", ratio, q_doc["specs"][:8]))
    assert abs(first_seed["shift"]["delta_hat"] - math.log(ratio)) < 0.1 and first_seed["shift"]["interval95"] is None
    assert first_seed["shift"]["bootstrap"]["seed_sd_by_config"][CONFIG_B_ID] == {"sd": None, "df": 0}
    assert first_seed["shift"]["bootstrap"]["n_unresolved_draws"] is None
    assert first_seed["shift"]["interval_covers"] == {"delta_pred": None, "delta_null": None}
    assert "without an interval: no tier of Config B has two seeds yet." in first_seed["reading"]

    # Without a usable prediction the measurement still stands: a checkpoint written before the first trajectory epoch
    full = config_b_runs("full", ratio, q_doc["specs"])
    cal_b_empty = work / "calibration_b_empty"
    _write_calibration(cal_b_empty, CONFIG_B_ID, c_a, reached=0)
    bare = measure("no_prediction", [cal_a, cal_b_empty], full)
    assert bare["prediction"]["delta_pred"] is None and bare["delta_hat_minus_delta_pred"] is None
    assert list(bare["calibration"]["unusable"]) == [CONFIG_B_ID] and list(bare["calibration"]["configs"]) == [CONFIG_A_ID]
    assert bare["collapse"]["rmsd_against_c_j_P"] is None and bare["collapse"]["rmsd_against_P"] > 0.0
    assert bare["reading"].startswith("No prediction yet: no trajectory epoch is reached by both calibrations.")
    d_hat, (lo, hi) = bare["shift"]["delta_hat"], bare["shift"]["interval95"]
    assert lo <= d_hat <= hi and abs(d_hat - math.log(ratio)) < 0.1
    assert bare["delta_hat_minus_delta_null"] == {"value": d_hat, "interval95": [lo, hi]}
    assert bare["natural_runs"][CONFIG_B_ID]["missing"] == []

    # Final reading, prediction inside the interval: both calibrations finished
    def final_reading(name: str, log_ratio: float, runs: Path) -> dict[str, Any]:
        cal_b = work / f"calibration_b_{name}"
        _write_calibration(cal_b, CONFIG_B_ID, lambda e: math.exp(log_ratio) * c_a(e))
        return measure(name, [cal_a, cal_b], runs)

    held = final_reading("held", 0.5 * (lo + hi), full)
    assert (held["prediction"]["epoch"], held["prediction"]["final"], held["prediction"]["octave_start_epoch"]) == (SUPPLY_E_MAX, True, 4000)
    assert abs(held["prediction"]["log_ratio_drift_last_octave"]) < 1e-9
    assert held["shift"]["delta_hat"] == d_hat and held["shift"]["interval_covers"] == {"delta_pred": True, "delta_null": False}
    diff = held["delta_hat_minus_delta_pred"]
    assert math.isclose(diff["value"], d_hat - 0.5 * (lo + hi)) and diff["interval95"][0] < 0.0 < diff["interval95"][1]
    assert "The interval covers the prediction and excludes the null delta = 0." in held["reading"]
    assert held["collapse"]["c_epoch"] == SUPPLY_E_MAX and held["collapse"]["rmsd_against_c_j_P"] < 0.2 * held["collapse"]["rmsd_against_P"]
    offset = held["vertical_offset_equivalent"]
    assert held["shift"]["curve_slope_per_ln_P"] > 0.0 and offset["note"] == dsm.SUPPLY_OFFSET_ALIASING_NOTE
    assert math.isclose(offset["offset_bits_per_res"], held["shift"]["curve_slope_per_ln_P"] * d_hat)
    assert f"A uniform vertical offset of {offset['offset_bits_per_res']:+.4f} bits/res" in held["reading"]
    # The planted knee is not a cubic: the fit's residual is far above the seed variance, and the reading says so
    scatter = held["shift"]["residual_to_seed_variance"]
    assert scatter > 10.0 and held["shift"]["n_tiers_inside_reference_range"] == 7
    assert f"scatter about the fitted curve with {scatter:.1f} times the seed variance" in held["reading"]

    # A prediction the data contradict is stated, not gated: neither covered ...
    missed = final_reading("missed", hi + 0.5, full)
    assert missed["shift"]["interval_covers"] == {"delta_pred": False, "delta_null": False}
    assert "The interval excludes the prediction and the null delta = 0." in missed["reading"]
    # ... or, when Config B's curve is Config A's at equal parameter counts, the null covered instead
    null = measure("null", [cal_a, work / "calibration_b_missed"], config_b_runs("null", 1.0, q_doc["specs"], own_p_total=False))
    assert abs(null["shift"]["delta_hat"]) < 1e-3 and null["shift"]["interval_covers"] == {"delta_pred": False, "delta_null": True}
    assert "The interval covers the null delta = 0 and excludes the prediction." in null["reading"]

    # A shift the tiers cannot bracket stays unresolved in the estimate and pins in every draw. A pinned draw
    # is censored at its end rather than dropped, so none is unresolved; with every draw pinned the interval is
    # open at both ends, which is no interval at all, and the pinned fraction is where that is said
    far = measure("far", [cal_a, work / "calibration_b_held"], config_b_runs("far", 0.1, q_doc["specs"]))
    assert far["shift"]["status"] == "unresolved" and far["shift"]["interval95"] is None
    pinned = far["shift"]["bootstrap"]["pinned_fraction"]
    assert far["shift"]["bootstrap"]["n_unresolved_draws"] == 0 and far["delta_hat_minus_delta_null"] is None
    assert pinned["low"] + pinned["high"] == 1.0 and 1.0 in set(pinned.values())
    assert far["vertical_offset_equivalent"]["offset_bits_per_res"] is None
    assert "delta_hat is unresolved (minimum_at_end_of_admissible_shifts)." in far["reading"]

    # Inconsistent inputs are errors, not readings: another corpus, another random-data specification
    other = config_b_runs("other_corpus", ratio, q_doc["specs"][:8])
    victim = other / f"{q_doc['specs'][0]['run_id']}.json"
    doc = json.loads(victim.read_text(encoding="utf-8"))
    atomic_write_canonical_infosd_json(victim, {**doc, "realized_dataset_d_tokens": doc["realized_dataset_d_tokens"] + 16})
    with pytest.raises(RuntimeError, match="not trained on one corpus"):
        measure("other_corpus", [cal_a], other)
    cal_b_other = work / "calibration_b_other_pool"
    _write_calibration(cal_b_other, CONFIG_B_ID, c_a, d_rand_tokens=SUPPLY_D_RAND // 2)
    with pytest.raises(RuntimeError, match="differ in their random-data specification"):
        measure("other_pool", [cal_a, cal_b_other], full)
    with pytest.raises(RuntimeError, match="more than one calibration"):
        dsm.load_random_supply_records([cal_b_running, work / "calibration_b_empty"])
    # A calibration on a separately seeded pool (`_ds<seed>`) is read; the job's summary is not a record; a file
    # named like a record of a known config that does not parse is an error, not skipped
    seeded = work / "calibration_a_data_seed"
    seeded.mkdir()
    (seeded / "random_supply_calibration.json").write_text("{}", encoding="utf-8")
    for p in cal_a.glob("*.json"):
        if dsm._RANDOM_SUPPLY_TAG_RE.fullmatch(p.stem):
            shutil.copy(p, seeded / f"{p.stem}_ds7.json")
    found = dsm.load_random_supply_records([seeded])
    assert set(found) == {CONFIG_A_ID} and found[CONFIG_A_ID]["source"].endswith("_ds7.json")
    record = next(seeded.glob("*_ds7.json"))
    record.rename(seeded / record.name.replace("_ds7", "_pool7"))
    with pytest.raises(ValueError, match="named like a random-supply record"):
        dsm.load_random_supply_records([seeded])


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
    running = dsm.load_random_supply_records([resumed_dir])
    assert list(running) == [CONFIG_A_ID] and not running[CONFIG_A_ID]["complete"]
    with pytest.raises(RuntimeError, match="cannot be resumed exactly"):
        calibrate_pure_random_supply(resumed_dir, checkpoint_interval_sec=1.0e9, **{**kw, "peak_lr_override": 1.0e-3})
    resumed = calibrate_pure_random_supply(resumed_dir, checkpoint_interval_sec=1.0e9, **kw)

    sup = ref["supply"]
    assert resumed["supply"] == sup and ref["trajectory_epoch_grid"] == grid
    # The checkpoint of the running job held the first trajectory epoch and everything else c_j(E) needs
    finished = dsm.load_random_supply_records([resumed_dir])
    assert set(finished) == set(kw["configs"]) and all(rec["complete"] for rec in finished.values())
    for key in ("d_rand_tokens", "seed", "epochs", "readout", "trajectory_epoch_grid", "memorization_reference"):
        assert running[CONFIG_A_ID][key] == finished[CONFIG_A_ID][key], key
    assert running[CONFIG_A_ID]["trajectory"] == finished[CONFIG_A_ID]["trajectory"][:1]
    assert running[CONFIG_A_ID]["parameter_counts"]["n_params_total"] == finished[CONFIG_A_ID]["parameter_counts"]["n_params_total"]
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
