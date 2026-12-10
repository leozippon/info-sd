"""CPU tests for the pre-registered Exp-1 / Exp-2 freeze, blind gate, and blind evaluation protocol."""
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

from src.infosd.prospective_validation import demand_supply_matrix as dsm
from src.infosd.prospective_validation.demand_supply_matrix import (
    CONFIG_A_ID,
    CONFIG_B_ID,
    CONFIG_C_MLM40_ID,
    DEMAND_FREEZE_DIAGNOSTIC_SCHEMA,
    EXPERIMENT_DEMAND_MATRIX,
    EXPERIMENT_SUPPLY_COLLAPSE,
    FROZEN_DEMAND_PREDICTION_SCHEMA,
    FROZEN_DEMAND_REL_PATH,
    FROZEN_SUPPLY_PREDICTION_SCHEMA,
    FROZEN_SUPPLY_REL_PATH,
    PHASE_BLIND,
    PROSPECTIVE_RUN_RECEIPT_SCHEMA,
    RANDOM_SUPPLY_CALIBRATION_SCHEMA,
    ProspectiveRunSpec,
    assess_supply_convergence,
    atomic_write_canonical_infosd_json,
    calibrate_pure_random_supply,
    classify_demand_verdict,
    enforce_prospective_phase_and_blind_gate,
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
) -> None:
    """Receipt of queued `spec` on a planted saturating curve `y = 1 - exp(-P / s)` split 30/70 into
    shared/family gains, plus the worker's final `live/<run_id>/live.json` (realized world size, steps)."""
    run_id, scale_id, seed = spec["run_id"], spec["scale_id"], int(spec["seed"])
    jitter = 0.002 * (SEEDS.index(seed) - 1) if scale_id in MULTI_SEED_TIERS else 0.0
    y_val = 1.0 - math.exp(-float(spec["target_p_total"]) / float(scale_s))
    tokens = int(spec["target_realized_tokens"])
    atomic_write_canonical_infosd_json(
        runs_dir / f"{run_id}.json",
        {
            "schema": PROSPECTIVE_RUN_RECEIPT_SCHEMA,
            "status": "complete",
            **{k: spec[k] for k in ("run_id", "experiment", "phase", "config_id", "scale_id", "seed")},
            **{k: spec[k] for k in ("m_superfamilies", "target_d_tokens", "target_realized_tokens")},
            "realized_tokens_seen": tokens,
            "run_spec": dict(spec),
            "parameter_counts": {"n_params_total": int(spec["target_p_total"])},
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


def test_supply_convergence_rule() -> None:
    def traj(vals: list[float]) -> list[dict[str, float]]:
        return [{"epoch": e, "c_tot_t": v} for e, v in zip((25, 50, 75, 100), vals)]

    ok = assess_supply_convergence(traj([0.2, 0.5, 0.70, 0.72]), 100)
    assert ok["status"] == "converged" and ok["reference_epoch"] == 75
    assert math.isclose(ok["relative_change"], 0.02 / 0.72)
    slow = assess_supply_convergence(traj([0.2, 0.5, 0.60, 0.72]), 100)
    assert slow["status"] == "not_converged"
    dead = assess_supply_convergence(traj([0.0, 0.0, 0.0, 0.0]), 100)
    assert dead["status"] == "not_converged" and dead["reason"] == "nonpositive_final_supply"
    with pytest.raises(ValueError, match="final epoch"):
        assess_supply_convergence(traj([0.1, 0.2, 0.3, 0.4])[:3], 100)


LOG2_20 = math.log2(20.0)


def _supply_record(
    cid: str, l_train: list[float], *, l_cal: list[float], l_raw: list[float] | None = None, h_uni: float = LOG2_20
) -> dict[str, Any]:
    """Per-config random-supply record on the epoch grid (300, 600, 900, 1200) with D_rand = P = 1e6."""
    traj = [
        {
            "epoch": e,
            "L_train": lt,
            "L_heldout_raw": lr,
            "L_heldout_cal": lc,
            "T_heldout": 1.0,
            "H_unigram": h_uni,
        }
        for e, lt, lc, lr in zip((300, 600, 900, 1200), l_train, l_cal, l_raw or l_cal)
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
        "training_mask_rate": 0.40 if cid == CONFIG_C_MLM40_ID else 0.15,
        "bpe_vocab_size": 4096,
    }


def _random_supply_doc(path: Path, scale_id: str, c_vals: dict[str, float], *, converged: bool = True, legacy: bool = False) -> Path:
    """Scale calibration whose common reference is the unigram entropy and whose final c_j equals `c_vals`."""
    configs: dict[str, Any] = {}
    for cid, c_val in c_vals.items():
        shape = (0.5, 0.9, 1.0, 1.0) if converged or cid == CONFIG_A_ID else (0.2, 0.4, 0.6, 1.0)
        rec = _supply_record(cid, [LOG2_20 - f * c_val for f in shape], l_cal=[LOG2_20 + 0.01] * 4)
        if legacy:
            rec = {**rec, "memorization_reference": "heldout_random", "trajectory": [{"epoch": 1200, "L_train_pool": 4.0}]}
        configs[cid] = rec
    atomic_write_canonical_infosd_json(
        path,
        {"schema": RANDOM_SUPPLY_CALIBRATION_SCHEMA, "calibration_scale_id": scale_id, "epochs": 1200, "configs": configs},
    )
    return path


def test_supply_reference_follows_train_savings_under_overfitting() -> None:
    # Config A: calibrated held-out loss dips just below the unigram entropy (the common reference)
    rec_a = _supply_record(CONFIG_A_ID, [4.20, 3.90, 3.81, 3.80], l_cal=[4.320, 4.3195, 4.321, 4.3215], l_raw=[4.33, 4.40, 4.45, 4.46])
    # Overfitting Config C: raw held-out loss rises far above the unigram entropy while train loss falls
    rec_c = _supply_record(CONFIG_C_MLM40_ID, [4.17, 4.00, 3.92, 3.91], l_cal=[4.3219, 4.3219, 4.3219, 4.3219], l_raw=[4.74, 5.00, 5.20, 5.30])
    # Config B memorized nothing: train loss never drops below the reference
    rec_b = _supply_record(CONFIG_B_ID, [4.33, 4.325, 4.3222, 4.3221], l_cal=[4.3219] * 4, h_uni=4.3225)
    sup = dsm.supply_constants_from_trajectories({CONFIG_A_ID: rec_a, CONFIG_B_ID: rec_b, CONFIG_C_MLM40_ID: rec_c})
    assert sup["H_ref"] == 4.3195
    assert sup["H_ref_source"] == {"source": "heldout_calibrated", "config_id": CONFIG_A_ID, "epoch": 600}
    assert math.isclose(sup["per_config_min_reference_spread"], 4.3219 - 4.3195)
    c_fin = {cid: v["c_final"] for cid, v in sup["configs"].items()}
    assert math.isclose(c_fin[CONFIG_A_ID], 4.3195 - 3.80) and math.isclose(c_fin[CONFIG_C_MLM40_ID], 4.3195 - 3.91)
    assert c_fin[CONFIG_A_ID] > c_fin[CONFIG_C_MLM40_ID] > c_fin[CONFIG_B_ID] == 0.0
    assert sup["configs"][CONFIG_A_ID]["convergence"]["status"] == "converged"
    assert sup["configs"][CONFIG_B_ID]["c_infty"] is None
    # Records without the raw trajectory are unusable, never silently re-interpreted
    with pytest.raises(RuntimeError, match="lacks fields"):
        dsm.supply_constants_from_trajectories({CONFIG_A_ID: {**rec_a, "trajectory": [{**rec_a["trajectory"][0], "T_heldout": None}]}})


def test_supply_freeze_guards_and_reciprocity_end_to_end(tmp_path: Path) -> None:
    def law(m_val: int) -> float:
        return KAPPA * _k_reuse(m_val)

    env = _frozen_demand_repo(tmp_path, law)
    repo, work = env["repo"], env["work"]
    c_vals = {CONFIG_A_ID: 0.72, CONFIG_B_ID: 0.45, CONFIG_C_MLM40_ID: 0.24}
    rand_20m = _random_supply_doc(work / "rand_20m.json", "20m", c_vals)
    rand_50m = _random_supply_doc(work / "rand_50m.json", "50m", {k: v * (1.1 if k == CONFIG_A_ID else 1.0) for k, v in c_vals.items()})
    out = repo / FROZEN_SUPPLY_REL_PATH
    dem: dict[str, Any] = {"frozen_demand_json": env["pred"]}

    # Supply predictions never read a blind tier
    for bad_m in (4096, 777):
        with pytest.raises(ValueError, match=r"must be an Exp-1 calibration M \[512, 1024, 2048\]"):
            freeze_supply_predictions([rand_20m], out, reference_m=bad_m, **dem)
    with pytest.raises(RuntimeError, match=f"lacks the {dsm.SUPPLY_REFERENCE_PROTOCOL} trajectory"):
        freeze_supply_predictions([_random_supply_doc(work / "legacy.json", "20m", c_vals, legacy=True)], out, **dem)
    unconv = _random_supply_doc(work / "unconv.json", "20m", c_vals, converged=False)
    with pytest.raises(RuntimeError, match="c_infty not converged"):
        freeze_supply_predictions([unconv], out, **dem)
    allowed = freeze_supply_predictions([unconv], repo / "configs/prospective_validation/allowed_unconverged.json", allow_unconverged=True, n_bootstrap=50, **dem)
    assert allowed["supply"]["allow_unconverged"] is True
    drift = _random_supply_doc(work / "rand_drift.json", "125m", {k: v * (1.4 if k == CONFIG_A_ID else 1.0) for k, v in c_vals.items()})
    with pytest.raises(RuntimeError, match="more than 25% across scales"):
        freeze_supply_predictions([rand_20m, drift], out, supply_scale_id="20m", **dem)
    with pytest.raises(ValueError, match="choose one with --supply-scale"):
        freeze_supply_predictions([rand_20m, rand_50m], out, **dem)
    assert not out.exists()

    frozen = freeze_supply_predictions([rand_20m, rand_50m], out, supply_scale_id="20m", n_bootstrap=200, bootstrap_seed=11, **dem)
    assert frozen["schema"] == FROZEN_SUPPLY_PREDICTION_SCHEMA and frozen["reference_m"] == 1024
    assert frozen["supply"]["scale_robustness_checked"] is True
    ref_20m = frozen["supply"]["reference_by_scale"]["20m"]
    assert ref_20m["H_ref"] == LOG2_20 and ref_20m["H_ref_source"]["source"] == "unigram"
    for cid, c_val in c_vals.items():
        assert math.isclose(frozen["supply"]["c_by_config"][cid], c_val, rel_tol=1e-12)
    p_a = frozen["predictions"][CONFIG_B_ID]["reuse"]["0.90"]["P_theta_A"]
    assert p_a == env["frozen"]["calibration_profiles"]["1024"]["reuse"]["P_theta"]["0.90"]["P_theta"]
    for cid in (CONFIG_B_ID, CONFIG_C_MLM40_ID):
        pr = frozen["predictions"][cid]["reuse"]["0.90"]
        assert math.isclose(pr["reciprocity"]["P_hat"], c_vals[CONFIG_A_ID] / c_vals[cid] * p_a, rel_tol=1e-12)
        assert pr["parameter_count_only"]["P_hat"] == p_a

    with pytest.raises(RuntimeError, match="NOT committed to Git HEAD"):
        queue_supply_blind_specs(work / "supply_blind_queue.json", frozen_pred_json=out)
    _commit(repo, [out, Path(f"{out}.sha256")])
    q_doc = queue_supply_blind_specs(work / "supply_blind_queue.json", frozen_pred_json=out)
    cal_alloc = sorted({(sp["scale_id"], sp["seed"]) for sp in _all_calibration_specs(env["queues"])})
    for cid in (CONFIG_B_ID, CONFIG_C_MLM40_ID):
        mine = [sp for sp in q_doc["specs"] if sp["config_id"] == cid]
        assert sorted((sp["scale_id"], sp["seed"]) for sp in mine) == cal_alloc
        assert all(sp["m_superfamilies"] == 1024 and sp["experiment"] == EXPERIMENT_SUPPLY_COLLAPSE for sp in mine)
        assert all(sp["frozen_prediction_rel_path"] == FROZEN_SUPPLY_REL_PATH for sp in mine)
    assert {sp["training_mask_rate"] for sp in q_doc["specs"] if sp["config_id"] == CONFIG_C_MLM40_ID} == {0.40}

    blind = work / "supply_blind_runs"
    ratio = {cid: c_vals[CONFIG_A_ID] / c_vals[cid] for cid in c_vals}
    for sp in q_doc["specs"]:
        _emit_receipt(blind, sp, scale_s=ratio[sp["config_id"]] * law(1024))
    ev = evaluate_supply_collapse(blind, work / "supply_eval.json", frozen_pred_json=out)
    assert ev["verdict"] == "supported", ev["primary"]
    for cid in (CONFIG_B_ID, CONFIG_C_MLM40_ID):
        ent = ev["primary"]["per_config"][cid]
        assert ent["e_reciprocity"] < ent["e_null"] and ent["e_reciprocity"] <= math.log(1.5)
    assert ev["collapse"]["reuse"]["rmsd_ratio_rescaled_over_unrescaled"] < 1.0
    assert EXPERIMENT_DEMAND_MATRIX not in {sp["experiment"] for sp in q_doc["specs"]}


def test_random_supply_heldout_reference_and_exact_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kw: dict[str, Any] = {
        "configs": (CONFIG_A_ID, CONFIG_C_MLM40_ID),
        "calibration_scale_id": 27_000,
        "d_rand_master_tokens": 1_536,
        "scale_pool_with_p": False,
        "epochs": 12,
        "seq_len": 16,
        "bpe_vocab_size": 256,
        "batch_size": 32,
        "optimizer_name": "adamw",
        "peak_lr_override": 5.0e-3,
        "precision": "fp32",
        "eval_max_sequences": 24,
        "eval_draws": 1,
        "device": "cpu",
        "trajectory_points": 3,
    }
    ref = calibrate_pure_random_supply(tmp_path / "uninterrupted", checkpoint_interval_sec=1.0e9, **kw)

    class _Preempted(Exception):
        pass

    real_save = dsm.atomic_torch_save
    n_saves = {"n": 0}

    def _save_then_preempt(path: Path, payload: dict[str, Any]) -> None:
        real_save(path, payload)
        n_saves["n"] += 1
        if n_saves["n"] == 14:  # mid-epoch 5 of Config A (3 optimizer steps per epoch), after the first grid point
            raise _Preempted

    monkeypatch.setattr(dsm, "atomic_torch_save", _save_then_preempt)
    resumed_dir = tmp_path / "preempted"
    with pytest.raises(_Preempted):
        calibrate_pure_random_supply(resumed_dir, checkpoint_interval_sec=0.0, **kw)
    monkeypatch.setattr(dsm, "atomic_torch_save", real_save)
    ckpts = list((resumed_dir / "checkpoints").glob("*.pt"))
    assert len(ckpts) == 1 and CONFIG_A_ID in ckpts[0].name
    with pytest.raises(RuntimeError, match="cannot be resumed exactly"):
        calibrate_pure_random_supply(resumed_dir, checkpoint_interval_sec=1.0e9, **{**kw, "peak_lr_override": 1.0e-3})
    resumed = calibrate_pure_random_supply(resumed_dir, checkpoint_interval_sec=1.0e9, **kw)

    sup = ref["supply"]
    assert resumed["supply"] == sup
    h_ref = sup["H_ref"]
    for cid in kw["configs"]:
        rec, rec_r = ref["configs"][cid], resumed["configs"][cid]
        assert rec["memorization_reference"] == dsm.SUPPLY_REFERENCE_PROTOCOL
        assert rec["trajectory_epoch_grid"] == [4, 8, 12] and [p["epoch"] for p in rec["trajectory"]] == [4, 8, 12]
        assert rec["trajectory"] == rec_r["trajectory"]
        assert len({pt["H_unigram"] for pt in rec["trajectory"]}) == 1  # one fixed held-out readout sample
        for pt, c_pt in zip(rec["trajectory"], sup["configs"][cid]["c_trajectory"]):
            assert pt["L_heldout_cal"] <= pt["L_heldout_raw"] and pt["T_heldout"] > 0.0
            assert h_ref <= min(pt["H_unigram"], pt["L_heldout_cal"])
            expect = rec["d_rand_tokens"] * max(0.0, h_ref - pt["L_train"]) / rec["parameter_counts"]["n_params_total"]
            assert math.isclose(c_pt["c_tot_t"], expect, rel_tol=1e-12, abs_tol=0.0)
        prov = rec["provisional_supply"]
        assert prov["H_ref"] >= h_ref and set(prov["configs"]) == {cid}
    assert h_ref in {v for rec in ref["configs"].values() for pt in rec["trajectory"] for v in (pt["H_unigram"], pt["L_heldout_cal"])}
    assert not any((resumed_dir / "checkpoints").glob("*.pt"))
