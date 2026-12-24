"""CPU checks of causal priors, residual calibration and paired singleton comparisons."""

from contextlib import closing
import math
from pathlib import Path
import sqlite3

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
import torch
import torch.nn.functional as F

from scripts.capacity_scaling.stage_explicit_priors import stage
from src.infosd.capacity_scaling.backbones import build_backbone, count_backbone_parameters
from src.infosd.capacity_scaling.cross_domain_global import singleton_split, write_singleton_bundle
from src.infosd.capacity_scaling.data import BatchPlan, LN2, make_batch
from src.infosd.capacity_scaling.evaluator import (
    cache_split_logits, cross_fit_logits, score_at_frozen_temperature, solve_temperature_calibration,
)
from src.infosd.capacity_scaling.explicit_priors import (
    AA_PHYSICOCHEMICAL_5D, FrozenBasePrior, _context_counts, analyze_explicit_prior_conditioning,
    evaluate_frozen_base_prior, fit_local_biophysics_prior, fit_unigram_prior, load_frozen_base_prior,
    save_frozen_base_prior,
)
from src.infosd.capacity_scaling.scaling_law import saturation_curve
from src.infosd.capacity_scaling.staging import write_archive
from src.infosd.capacity_scaling.study import EXPLICIT_PRIORS_CONFIG, cell_directory, load_config
from src.infosd.capacity_scaling.trainer import run_capacity_scaling


@pytest.fixture(scope="module", autouse=True)
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _sequences(rows, tag="train"):
    return singleton_split(list(map(bytes, rows)), [f"{tag}_{i}" for i in range(len(rows))], 20)


def test_descriptors_and_shuffled_control():
    assert AA_PHYSICOCHEMICAL_5D.shape == (20, 5)
    np.testing.assert_allclose(AA_PHYSICOCHEMICAL_5D.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(AA_PHYSICOCHEMICAL_5D.std(0), 1)
    rng = np.random.default_rng(12)
    # Paired repeats with exactly the same composition in each sequence.
    rows = rng.permuted(np.tile(np.arange(20, dtype=np.uint8), (256, 2)), axis=1).repeat(2, axis=1)
    train, test = _sequences(rows[:192]), _sequences(rows[192:], "test")
    shuffled, actual = _context_counts(train, shuffle_context=True, seed=28)
    for axis in (0, 1):
        np.testing.assert_array_equal(shuffled.sum(axis), actual.sum(axis))
    assert not np.array_equal(actual, shuffled)
    real = fit_local_biophysics_prior(train)
    control = fit_local_biophysics_prior(train, shuffle_context=True, seed=28)
    assert real.meta["n_params"] == control.meta["n_params"] == 435
    assert real.meta["n_free_params"] == control.meta["n_free_params"] == 415
    baseline = evaluate_frozen_base_prior(fit_unigram_prior(train), test)
    assert evaluate_frozen_base_prior(real, test) < baseline - 0.5
    assert evaluate_frozen_base_prior(control, test) >= baseline - 0.05
    assert control.meta["train_nll_bits"] == pytest.approx(evaluate_frozen_base_prior(control, train))


@pytest.mark.parametrize("fit", [fit_unigram_prior, fit_local_biophysics_prior])
def test_sealed_prior_and_sequence_boundaries(tmp_path, fit):
    rows = [[0], [4, 3], [8, 8, 8, 5, 19], [10, 4, 7]]
    train = _sequences(rows)
    path = tmp_path / "prior.npz"
    fitted = fit(train)
    digest = save_frozen_base_prior(path, fitted)
    prior = load_frozen_base_prior(path, expected_sha256=digest)
    assert prior.meta == fitted.meta and not list(prior.parameters())
    legacy_kind = "h1_unigram" if fit == fit_unigram_prior else "h2_biophysics"
    legacy_path = tmp_path / "legacy_prior.npz"
    legacy_arrays = {name: tensor.cpu().numpy() for name, tensor in fitted.named_buffers()}
    legacy_digest = save_frozen_base_prior(legacy_path, FrozenBasePrior(dict(fitted.meta, kind=legacy_kind), **legacy_arrays))
    assert load_frozen_base_prior(legacy_path, expected_sha256=legacy_digest).meta == fitted.meta
    if fit == fit_unigram_prior:
        assert prior.meta["n_free_params"] == 19
        expected = (torch.bincount(train.tokens_flat, minlength=20) + 0.5) / (train.total_tokens + 10)
        torch.testing.assert_close(prior.log_pi.exp(), expected)
        expected = prior.log_pi.expand(train.total_tokens, 20)
    else:
        assert prior.log_q_table.shape == (9261, 20)
        torch.testing.assert_close(prior.weights, fitted.weights)
        ids = [sum((row[t - lag] if t >= lag else 20) * 21**(3 - lag) for lag in (1, 2, 3))
               for row in rows for t in range(len(row))]
        expected = prior.log_q_table[ids]
    expected_nll = -expected[torch.arange(train.total_tokens), train.tokens_flat.long()].mean() / LN2
    assert prior.meta["train_nll_bits"] == pytest.approx(expected_nll.item())
    plan = BatchPlan(torch.arange(len(rows)), 5, train.total_tokens, [])
    model = build_backbone("dense_transformer", "p0056k", "ar")
    counts = count_backbone_parameters(model)
    model.set_base_prior(prior)
    assert counts == count_backbone_parameters(model)
    for packed in (False, True):
        batch = make_batch(train, plan, "ar", packed=packed)
        args = batch.model_args()
        logits, base = model(batch.input_ids, **args, return_base_offset=True)
        torch.testing.assert_close(base, expected)
        torch.testing.assert_close(model(batch.input_ids, **args), logits + base)
        loss = model(batch.input_ids, targets=batch.targets, **args)
        torch.testing.assert_close(loss, F.cross_entropy(logits + base, train.tokens_flat.long()))
        loss.backward()
        assert model.lm_head.weight.grad.norm() > 0
    x, y, base = cache_split_logits(model, train, "ar")
    assert x.shape == base.shape
    assert F.cross_entropy(base, y).item() / LN2 == pytest.approx(expected_nll.item())
    mlm = build_backbone("dense_transformer", "p0056k")
    if fit == fit_unigram_prior:
        mlm.set_base_prior(prior)
        assert mlm.base_prior is prior
    else:
        with pytest.raises(ValueError, match="AR model"):
            mlm.set_base_prior(prior)
    with pytest.raises(ValueError, match="checksum"):
        load_frozen_base_prior(path, expected_sha256="incorrect")
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_frozen_base_prior(path)


def test_residual_temperature_and_cross_fit():
    g = torch.Generator().manual_seed(42)
    x = torch.randn(512, 20, generator=g)
    base = torch.randn(512, 20, generator=g).log_softmax(1)
    y = torch.multinomial((base + x / 3).softmax(1), 1, generator=g).flatten()

    def nll(inv):
        return F.cross_entropy(base.double() + x.double() * inv, y).item() / LN2

    optimum = minimize_scalar(nll, bounds=(math.exp(-5), math.exp(5)), method="bounded")
    result = solve_temperature_calibration(x, y, base_offset=base)
    assert result["L_raw"] == pytest.approx(nll(1))
    assert result["L_cal"] == pytest.approx(optimum.fun)
    assert result["tau_star"] == pytest.approx(1 / optimum.x, rel=1e-4)
    assert score_at_frozen_temperature(x, y, 3, base)["L_cal"] == pytest.approx(nll(1 / 3))
    flat = solve_temperature_calibration(torch.zeros_like(x), y, base_offset=base)
    assert flat["tau_star"] == 1 and flat["L_raw"] == flat["L_cal"] == pytest.approx(nll(0))
    caches = [(x, y, base)] * 2 + [(x, y, base * 2)]
    row = cross_fit_logits(caches, [], caches, step=1)["folds"][2]
    assert row["tau_F"] == pytest.approx(result["tau_star"])
    assert row["L_T_test"] == pytest.approx(F.cross_entropy(base * 2 + x, y).item() / LN2)
    assert row["L_F_test_cal"] == pytest.approx(score_at_frozen_temperature(x, y, row["tau_F"], base * 2)["L_cal"])


def test_train_with_prior(tmp_path):
    rng = np.random.default_rng(4)
    panels = [_sequences(rng.integers(0, 20, (n, 32), dtype=np.uint8).repeat(2, axis=1), str(i))
              for i, n in enumerate((64, 8, 8, 8))]
    write_singleton_bundle(tmp_path, panels[0], panels[1:])
    prior = fit_local_biophysics_prior(panels[0])
    path = tmp_path / "prior.npz"
    task = dict(dataset="local_biophysics", arch="dense_transformer", rung="p0056k", objective="ar", seed=8,
                train_path=tmp_path / "train.npz", output_path=tmp_path / "receipt.json",
                selection_tier="F", base_prior_path=path, base_prior_sha256=save_frozen_base_prior(path, prior),
                holdout_F_paths=[tmp_path / f"holdout_F_set{i}.npz" for i in range(3)],
                loader=dict(min_holdout_sequences=4), schedule=dict(s_max=24, n_milestones=4))
    receipt = run_capacity_scaling(task)
    assert receipt["base_prior_meta"] == prior.meta
    assert receipt["steps_completed"] == 24 and receipt["trajectory"]
    assert receipt["selection_tier"] == "F" and receipt["L_F_cal"] < math.log2(20)


def test_distinct_baselines_and_shift_signs():
    p = np.geomspace(50_000, 50_000_000, 14)

    def ladder(scale, floor):
        loss = saturation_curve(p, P_star=scale, w=0.4, L_0=4.2, L_inf=floor, P_min=p[0])
        return [dict(P_total=v, L_F_cal=y, L_F_cal_se=0.001) for v, y in zip(p, loss, strict=True)]

    report = analyze_explicit_prior_conditioning(dict(
        sequence_baseline=ladder(2e6, 3.7), unigram=ladder(1e6, 3.6),
        structure_baseline=ladder(4e6, 3.5), structural_3di=ladder(3e6, 3.3),
    ))
    for panel, arm, delta in (("sequence_priors", "unigram", 0.1), ("structure_priors", "structural_3di", 0.2)):
        result = report[panel]["comparisons"][arm]
        assert result["delta_L_F_cal"] == pytest.approx(delta, abs=0.002)
        assert result["delta_L_F_inf"] == pytest.approx(delta, abs=1e-4)
        assert result["delta_P_star_global"] == pytest.approx(1e6, rel=0.005)
        assert result["iso_loss_shifts"] and all(row["delta_P"] > 0 for row in result["iso_loss_shifts"])
    assert report["sequence_priors"]["comparisons"]["local_biophysics"]["delta_P_star_global"] is None


@pytest.mark.parametrize("field", ["train_path", "holdout_F_paths", "D"])
def test_mismatched_prior_panels(field):
    config = dict(train_path="train", holdout_F_paths=["a", "b", "c"], D=160)
    row = dict(seed_idx=2, P_total=1000, L_F_cal=4.1, L_F_cal_se=0.001, config=config)
    altered = dict(row, config=dict(config, **{field: 192 if field == "D" else "other"}))
    baseline, arm = ("structure_baseline", "structural_3di") if field == "D" else ("sequence_baseline", "local_biophysics")
    with pytest.raises(ValueError, match=f"Mismatched {field}"):
        analyze_explicit_prior_conditioning({baseline: [row], arm: [altered]})


def test_unmatched_baseline_rung_cannot_change_prior_shift():
    row = dict(rung="small", seed_idx=0, P_total=1000, L_F_cal=3.9)
    extra = dict(row, rung="large", P_total=2000, L_F_cal=3.8)
    panel = analyze_explicit_prior_conditioning({"sequence_baseline": [row, extra], "unigram": [row]})["sequence_priors"]
    assert panel["comparisons"]["unigram"]["delta_L_F_cal"] == 0.0
    assert panel["cells"]["sequence_baseline"]["n_rungs"] == 1
    assert panel["baseline_full_ladder"]["L_F_cal_min"] == 3.8


def test_structure_controls_match_eligible_seeds_before_fitting():
    p = np.geomspace(50_000, 50_000_000, 14)
    loss = saturation_curve(p, P_star=2e6, w=0.4, L_0=4.2, L_inf=3.7, P_min=p[0])
    rows = [dict(rung=str(j), seed_idx=0, P_total=v, L_F_cal=y, L_F_cal_se=0.001)
            for j, (v, y) in enumerate(zip(p, loss, strict=True))]
    extra = dict(rows[0], seed_idx=1, L_F_cal=3.0)
    panel = analyze_explicit_prior_conditioning({
        "structure_baseline": [*rows, extra], "structural_3di": [*rows, dict(extra, L_F_cal=3.3)],
        "structural_3di_shuffled": [*rows, dict(extra, calibration_status="failed")],
    })["structure_priors"]
    assert panel["w_shared"] == pytest.approx(0.4, abs=0.001)
    for comparison in panel["comparisons"].values():
        for key in ("delta_L_F_cal", "delta_L_F_inf", "delta_P_star_global"):
            assert comparison[key] == 0.0
        assert comparison["iso_loss_shifts"] and all(row["delta_P"] == 0 for row in comparison["iso_loss_shifts"])
    with pytest.raises(ValueError, match="No common eligible"):
        analyze_explicit_prior_conditioning({
            "structure_baseline": rows, "structural_3di": rows, "structural_3di_shuffled": [extra],
        })


@pytest.mark.parametrize("fault, message", [
    (None, None), ("raw_only", "F_pairwise_isolated"), ("no_components", "component_ids"),
    ("invalid_state", "3Di"), ("missing_state", "3Di"), ("short_state", "3Di"),
    ("component_leak", "component overlap"), ("cluster_leak", "cluster overlap"),
])
def test_staging_requires_isolated_structured_folds(tmp_path, fault, message):
    source = tmp_path / "natural"
    config = dict(load_config(EXPLICIT_PRIORS_CONFIG), source_M=3, seed_indices=[0], fold_size=1,
                  data_root=str(tmp_path / "priors"))
    name = "mmseqs_natural_M3_n1"
    for arm in config["arms"].values():
        if "base_prior" in arm:
            arm["dataset_source"] = name
    folder = source / cell_directory(name, 0)
    tokens, states = np.random.default_rng(8).integers(0, 20, size=(2, 11, 12), dtype=np.uint8)
    train = np.arange(1, 4)
    write_archive(folder / "train.npz", tokens[train].ravel(), np.full(3, 12), train, seq_ids=train)
    labels = np.arange(11)
    if fault == "cluster_leak":
        labels[4] = 8  # Outside the natural training sample, inside the structured pool.
    raw = np.arange(5, 8)
    np.savez(source / "partition.npz", train=np.arange(1, 5), labels=labels, folds=raw[:, None])
    for j, row in enumerate(raw):
        write_archive(folder / f"holdout_F_set{j}.npz", tokens[row], np.array([12]), [row], seq_ids=[row])
        if fault != "raw_only":
            component = 4 if fault == "component_leak" and j == 0 else row
            metadata = {} if fault == "no_components" and j == 0 else {"component_ids": [component]}
            write_archive(source / "standalone_F" / f"holdout_F_pairwise_isolated_set{j}.npz",
                          tokens[row + 3], np.array([12]), [row + 3], seq_ids=[row + 3], **metadata)
    with closing(sqlite3.connect(source / "01_ingest.sqlite")) as db:
        db.execute("CREATE TABLE pool(id INTEGER PRIMARY KEY, tokens BLOB, z BLOB)")
        for row in range(1, 11):
            z = states[row].tobytes()
            if row == 8:
                z = {"invalid_state": b"\x14" + z[1:], "missing_state": None, "short_state": z[1:]}.get(fault, z)
            db.execute("INSERT INTO pool VALUES (?, ?, ?)", (row, tokens[row].tobytes(), z))
        db.commit()
    if message:
        with pytest.raises(ValueError, match=message):
            stage(config, source)
        return
    stage(config, source)
    for arm in ("structure_baseline", "structural_3di", "structural_3di_shuffled"):
        directory = Path(config["data_root"]) / cell_directory(config["arms"][arm]["dataset_source"], 0)
        for j, row in enumerate(raw):
            with np.load(directory / f"holdout_F_set{j}.npz") as data:
                np.testing.assert_array_equal(data["seq_ids"], [row + 3])
                np.testing.assert_array_equal(data["component_ids"], [row])
                np.testing.assert_array_equal(data["tokens_flat"], tokens[row + 3])
                np.testing.assert_array_equal(np.sort(data["struct_3di_flat"]), np.sort(states[row + 3]))


def test_prior_summary_includes_optional_natural_baseline(tmp_path):
    from scripts.capacity_scaling.analyze_explicit_priors import main
    from src.infosd.capacity_scaling.study import read_sealed_json
    from src.infosd.core.io import write_json_with_sha256

    root = tmp_path / "explicit_priors"
    row = dict(arch="dense_transformer", objective="ar", seed_idx=0, rung="p0056k", P_total=56256,
               selection_tier="F", L_F_cal=4.1, L_F_cal_se=0.002)
    for arm in load_config(EXPLICIT_PRIORS_CONFIG)["arms"]:
        write_json_with_sha256(root / f"seed_0/{arm}/dense_transformer/ar/p0056k.json", dict(row, dataset=arm))
    args = ["--receipts", str(root)]
    main(args)
    summary = read_sealed_json(root / "summary.json")
    assert summary["n_receipts"] == 6 and summary["arm_counts"]["sequence_baseline"] == 0
    assert summary["sequence_priors"]["comparisons"]["unigram"]["delta_L_F_cal"] is None
    assert summary["structure_priors"]["comparisons"]["structural_3di"]["delta_L_F_cal"] == 0

    dataset = "mmseqs_natural_M131072_n1"
    source = tmp_path / "mmseqs_natural"
    path = source / f"seed_0/{dataset}/dense_transformer/ar/p0056k.json"
    write_json_with_sha256(path, dict(row, dataset=dataset, L_F_cal=4.2))
    main(args)
    summary = read_sealed_json(root / "summary.json")
    assert summary["benchmark"] == "explicit_priors" and summary["n_receipts"] == 7
    assert summary["sequence_priors"]["comparisons"]["unigram"]["delta_L_F_cal"] == pytest.approx(0.1)

    # Legacy sealed receipt dataset names map cleanly to canonical semantic arms in memory.
    legacy_root = tmp_path / "legacy_explicit_priors"
    for legacy_arm in ("H_1", "H_2", "H_2_shuffled", "H_0_struct", "H_3", "H_3_shuffled"):
        write_json_with_sha256(
            legacy_root / f"seed_0/{legacy_arm}/dense_transformer/ar/p0056k.json",
            dict(row, dataset=legacy_arm),
        )
    main(["--receipts", str(legacy_root), "--mmseqs-receipts", str(source)])
    legacy_summary = read_sealed_json(legacy_root / "summary.json")
    assert legacy_summary == summary

    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        main([*args, "--mmseqs-receipts", str(source)])
