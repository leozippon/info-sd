"""Raw-symbol singleton pilot. No corpus downloads or accelerator required."""

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from test_global_calibration import write_gate_ladders

from scripts.capacity_scaling.analyze_cross_domain_k_global import analyze
from scripts.capacity_scaling.analyze_global_calibration_gate import analyze as analyze_gate
from scripts.capacity_scaling.build_scaling_manifest import (
    build_joint_manifest, build_manifest, estimate_manifest_gpu_hours,
)
from scripts.capacity_scaling.stage_cross_domain_k_global import stage
from src.infosd.capacity_scaling.backbones import (
    LADDER_RUNGS, backbone_parameter_count, build_backbone, count_backbone_parameters,
)
from src.infosd.capacity_scaling.cross_domain_k_global import (
    analyze_cross_domain_singleton_ladder, anonymize_named_entities_bytes,
    apply_global_alphabet_permutation, apply_per_clade_codon_table_permutation,
    apply_per_cluster_alphabet_permutation, calibrate_global_bits, compute_prior_conditioning_subtraction,
    compute_two_panel_cancellation, encode_protein_biophysical_channel, encode_python_grammar_channel,
    encode_rna_chemistry_channel, estimate_threshold_crossing_scales, fit_differential_bit_ruler,
    generate_global_bit_dial_archive, shuffle_prior_channel_matched_rate, singleton_split, write_archive,
    write_global_bit_dial_bundle, write_singleton_bundle,
)
from src.infosd.capacity_scaling.data import BatchPlan, load_archive, load_dataset_bundle, make_batch
from src.infosd.capacity_scaling.evaluator import cache_split_logits, select_cross_fitted_trajectory_optimum
from src.infosd.capacity_scaling.global_calibration import validate_calibration_gate_verdict
from src.infosd.capacity_scaling.scaling_law import saturation_curve, singleton_acquisition
from src.infosd.capacity_scaling.study import (
    CONFIGS, CROSS_DOMAIN, CROSS_DOMAIN_CONFIG, GLOBAL_CALIBRATION, GLOBAL_CALIBRATION_CONFIG, INDEX, P0_STUDIES,
    load_config, study_cells, synthetic_pool_config,
)
from src.infosd.capacity_scaling.trainer import _empirical_entropy, run_capacity_scaling, valid_receipt
from src.infosd.core.io import sha256_file, write_json_with_sha256


@pytest.fixture(scope="module", autouse=True)
def small_cpu_batches():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("v", [4, 20, 256])
@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
@pytest.mark.parametrize("prior", [0, 3])
def test_raw_symbols_and_exact_parameter_counts(tmp_path, v, objective, prior):
    split = singleton_split([bytes([v - 1, 0, 1]), bytes([2, 3, 1, 0, 3])], ["a", "b"], v)
    if prior:
        split = replace(split, prior_vocab_size=prior, prior_channel_flat=split.tokens_flat % prior)
    path = tmp_path / "raw.npz"
    write_archive(path, split)
    split = load_archive(path)
    assert split.vocab_size == v
    with pytest.raises(ValueError, match="Conflicting"):
        load_archive(path, vocab_size=v - 1)
    model = build_backbone("dense_transformer", LADDER_RUNGS[0], objective, vocab_size=v, prior_vocab_size=prior)
    assert backbone_parameter_count(model.config) == count_backbone_parameters(model)["P_total"]
    plan = BatchPlan(torch.arange(2), 5, 8, [2, 2, 2, 1, 1, 0, 0])
    outputs = []
    for packed in [True, False]:
        batch = make_batch(split, plan, objective, mask_pass=0, packed=packed)
        logits = model(batch.input_ids, **batch.model_args())
        outputs.append(logits)
        assert logits.shape == (8 if objective == "ar" else 2, v)
        if not packed:
            assert (batch.input_ids[~batch.valid_mask] == v).all()
            if prior:
                assert (batch.prior_channel[~batch.valid_mask] == prior).all()
            if objective == "ar":
                assert batch.input_ids[:, 0].tolist() == [v + 1] * 2
                assert batch.input_ids[0, 1] == v - 1
        model(batch.input_ids, targets=batch.targets, **batch.model_args()).backward()
        if prior:
            assert model.prior_emb.weight.grad.abs().sum() > 0
    torch.testing.assert_close(*outputs)
    logits, targets = cache_split_logits(model, split, objective)
    assert sorted(targets.tolist()) == sorted(split.tokens_flat.tolist())
    assert logits.shape == (8, v)
    assert _empirical_entropy(torch.arange(v), v) == pytest.approx(math.log2(v))


@pytest.mark.parametrize("v", [4, 20, 256])
def test_bit_dial_and_real_ar_training(tmp_path, v):
    options = dict(vocab_size=v, B_bits=13, seq_len=32, seed=13)
    train, info = generate_global_bit_dial_archive(n_sequences=12, **options)
    assert (info["active_entries"] - 1) * info["precision"] + info["final_entry_bits"] == 13
    write_global_bit_dial_bundle(tmp_path, M=12, fold_size=4, **options)
    assert valid_receipt(tmp_path / "train.npz")
    assert train.sequences() == load_archive(tmp_path / "train.npz").sequences()
    folds = [load_archive(tmp_path / f"holdout_F_set{i}.npz") for i in range(3)]
    encoder = {4: encode_rna_chemistry_channel, 20: encode_protein_biophysical_channel,
               256: encode_python_grammar_channel}[v]
    train = encoder(train)
    folds = list(map(encoder, folds))
    write_singleton_bundle(tmp_path, train, folds, extra_holdout_F={"F_core": folds, "F_open": folds})
    task = dict(dataset="tiny", arch="dense_transformer", objective="ar", rung=LADDER_RUNGS[0],
                seed=11, vocab_size=v, prior_vocab_size=train.prior_vocab_size, selection_tier="F",
                train_path=tmp_path / "train.npz", output_path=tmp_path / "receipt.json",
                holdout_F_paths=[tmp_path / f"holdout_F_set{i}.npz" for i in range(3)],
                extra_holdout_F_paths={name: [tmp_path / f"holdout_{name}_set{i}.npz" for i in range(3)]
                                       for name in ("F_core", "F_open")},
                loader=dict(min_holdout_sequences=4, require_disjoint_F_clusters=True),
                schedule=dict(s_max=32, n_milestones=4))
    receipt = run_capacity_scaling(task)
    assert receipt["calibration_status"] == "ok"
    assert receipt["L_H"] is receipt["L_H_cal"] is receipt["delta_h_cluster"] is None
    assert receipt["delta_h_global"] == pytest.approx(math.log2(v) - receipt["L_F_cal"])
    assert receipt["L_T"] > 0 and receipt["SE_3"] == receipt["L_F_cal_se"]
    for name in ("F_core", "F_open"):
        for key in ("L_F_cal", "delta_cal_F", "delta_h_global"):
            assert receipt["extra_holdout_F"][name][key] == receipt[key]


def test_blind_f_selection_ignores_h_and_test_losses():
    points = []
    for step in range(3):
        folds = [dict(L_F_pool_cal=1 + abs(step - j) * 0.1, tau_F_at_bound=False,
                      L_H_pool_cal=100, tau_H_at_bound=True, L_F_test_cal=step + 1,
                      L_F_test=step + 1.1, delta_cal_F_test=0.1, L_T_test=1) for j in range(3)]
        points.append(dict(step=step, folds=folds))
    result = select_cross_fitted_trajectory_optimum(points, selection_tier="F", vocab_size=4)
    assert [r["step"] for r in result["selected_folds"]] == [0, 1, 2]
    assert result["L_F_cal"] == 2
    for point in points:
        point["folds"][2].update(L_F_pool_cal=2.06)
    assert select_cross_fitted_trajectory_optimum(points, selection_tier="F", vocab_size=4)["L_F_cal"] is None


@pytest.mark.parametrize("fault", ["train", "fold", "homolog", "train_cluster", "fold_cluster"])
def test_isolation_before_subsampling(tmp_path, fault):
    def make(i):
        return singleton_split([bytes([i, j]) for j in range(6)], [f"group_{i}_{j}" for j in range(6)], 20)

    train = make(0)
    h = [replace(make(i), cluster_ids=train.cluster_ids) for i in range(1, 4)]
    f = [make(i) for i in range(4, 7)]
    if fault.endswith("cluster"):
        f[2].cluster_ids[-1] = (train if fault == "train_cluster" else f[0]).cluster_ids[-1]
    else:
        f[2].tokens_flat[-2:] = {"train": train, "fold": f[0], "homolog": h[0]}[fault].tokens_flat[-2:]
    paths = [tmp_path / f"split_{i}.npz" for i in range(7)]
    for path, split in zip(paths, [train, *h, *f]):
        write_archive(path, split)
    with pytest.raises(ValueError, match="overlap"):
        load_dataset_bundle(paths[0], paths[1:4], paths[4:], min_holdout_sequences=1,
                            require_disjoint_F_clusters=True, max_eval_seqs_per_fold=1)


def test_relocation_and_matched_prior():
    split = singleton_split([bytes(range(20)), bytes(reversed(range(20)))], ["foo", "bar"], 20)
    result, permutation, bits = apply_global_alphabet_permutation(split, vocab_size=20, seed=7)
    assert bits == 0
    np.testing.assert_array_equal(np.argsort(permutation)[result.tokens_flat.numpy()], split.tokens_flat)
    result, maps, bits = apply_per_cluster_alphabet_permutation(split, vocab_size=20, seed=7)
    assert bits == pytest.approx(math.log2(math.factorial(20)))
    assert not np.array_equal(maps["foo"], maps["bar"])
    for i, key in enumerate(split.cluster_ids):
        restored = np.argsort(maps[key])[result.tokens_flat.numpy().reshape(2, 20)[i]]
        np.testing.assert_array_equal(restored, split.tokens_flat.reshape(2, 20)[i])
    codons = bytes(x for i in range(64) for x in (i // 16, i // 4 % 4, i % 4))
    rna = singleton_split([codons], ["rna"], 4)
    transformed, maps, bits = apply_per_clade_codon_table_permutation(rna, clade_ids=["clade"], seed=0)
    assert 0 < bits <= 281
    assert sorted(maps["clade"]) == list(range(64))
    assert maps["clade"][48] == 48  # UAA
    assert transformed.tokens_flat.shape == rna.tokens_flat.shape
    python = singleton_split([b"def add(a):\n    return a + 3\n"], ["repo"], 256)
    for prior in (encode_protein_biophysical_channel(split), encode_rna_chemistry_channel(rna),
                  encode_python_grammar_channel(python)):
        control = shuffle_prior_channel_matched_rate(prior, seed=42)
        assert not torch.equal(control.prior_channel_flat, prior.prior_channel_flat)
        for a, b in zip(prior.offsets[:-1], prior.offsets[1:]):
            assert sorted(control.prior_channel_flat[a:b].tolist()) == sorted(prior.prior_channel_flat[a:b].tolist())
    assert compute_prior_conditioning_subtraction(100, 65, 90) == dict(
        delta_K_prior=35, delta_K_prior_control=10, delta_K_prior_net=25)


def test_anonymization():
    text = "Ada Lovelace met Charles at Oxford University in 1843. See https://example.com or @ada."
    masked = anonymize_named_entities_bytes(text)
    assert masked == anonymize_named_entities_bytes(text.encode())
    assert masked == b"<ENT_PER> met <ENT_ENTITY> at <ENT_ORG> in <ENT_NUM>. See <ENT_ENTITY> or <ENT_ENTITY>."


@pytest.mark.parametrize("model,fn,params", [
    ("finite_plateau", lambda m: 1234, {"K_inf": 1234}),
    ("logarithmic", lambda m: 43 * math.log(m) + 9, {"a": 43, "b": 9}),
    ("power_law", lambda m: 27 * m**0.43, {"B": 27, "beta": 0.43}),
])
def test_floor_free_cancellation(model, fn, params):
    rows = [dict(M=m, D=5 * m, L_F=1e6 + fn(m) / (5 * m)) for m in (2**i for i in range(10))]
    result = compute_two_panel_cancellation(rows)
    assert result["best_model"] == model and len(result["pairs"]) == 9
    for key, target in params.items():
        assert result["fits"][model][key] == pytest.approx(target)
    for fit in result["fits"].values():
        assert all(math.isfinite(fit[k]) for k in ("sse", "aic", "bic"))
    rows[-1]["D"] += 1
    with pytest.raises(ValueError, match="D"):
        compute_two_panel_cancellation(rows)


@pytest.mark.parametrize("uncertainty", [{}, {"se_P": 3}, {"se_ln_p_sat": 0.01}])
def test_differential_ruler(uncertainty):
    rows = [dict(B_bits=b, P_star=37 + b / 2, **uncertainty) for b in [10, 80, 300, 500]]
    ruler = fit_differential_bit_ruler(rows)
    assert ruler["P_alg"] == pytest.approx(37)
    assert ruler["c_V_bits_per_param"] == pytest.approx(2)
    assert ruler["r2"] == pytest.approx(1)
    assert ruler["weighted"] == bool(uncertainty)
    assert calibrate_global_bits(137, ruler) == pytest.approx(dict(K_global_bits=200, K_global_raw_bits=274))
    assert calibrate_global_bits(30, ruler)["K_global_bits"] == 0
    with pytest.raises(ValueError):
        fit_differential_bit_ruler(rows[:1])


def test_thresholds_and_shared_hill():
    rows = [dict(P_total=p, L_F_cal=y) for p, y in [(1, 4), (4, 3), (9, 3.1), (16, 2)]]
    found, censored = estimate_threshold_crossing_scales(rows, epsilons=[1.5, 0.01])
    assert found["P_epsilon"] == pytest.approx(2)
    assert censored["censored"] and censored["P_lower_bound"] == 16
    assert estimate_threshold_crossing_scales(rows, L_inf=1.9)[0]["censored"]
    p = np.geomspace(5e4, 36e6, 11)
    items = []
    for m in (64, 128, 256, 512, 1024, 2048):
        knee = singleton_acquisition(m, 2e5, 3e6, 512, 2)
        y = saturation_curve(p, P_star=knee, P_min=p[0], w=0.5, L_0=7.8, L_inf=5.0)
        items.append(dict(M=m, vocab_size=256, rungs=[dict(P_total=float(x), L_F_cal=float(loss), SE_3=0.001)
                                                     for x, loss in zip(p, y)]))
    report = analyze_cross_domain_singleton_ladder(items, shared_width_grid=[0.35, 0.5, 0.8],
                                                   ruler=dict(c_V_bits_per_param=2, P_alg=10))
    json.dumps(report, allow_nan=False)
    assert report["w_shared"] == 0.5
    assert report["shared_hill"]["M_sat"] == pytest.approx(512, rel=0.01)
    assert report["hill"]["P_inf"] == pytest.approx(3e6, rel=0.02)
    assert report["cells"][0]["K_global_bits"] > 0
    assert report["cells"][0]["shared_width"]["tau_s"] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def gate_verdict(tmp_path_factory):
    root = tmp_path_factory.mktemp("calibration")
    config = load_config(GLOBAL_CALIBRATION_CONFIG)
    for objective in config["objectives"]:
        write_gate_ladders(root, config, objective)
    report = analyze_gate(config, receipts=root)
    digests = sorted(sha256_file(p) for p in root.rglob("*.json"))
    assert report["n_receipts"] == len(digests) > 0
    assert report["receipts_sha256"] == hashlib.sha256("".join(digests).encode()).hexdigest()
    validate_calibration_gate_verdict(report, config)
    return report


def test_standalone_gate_rejects_unbound_or_incomplete_verdicts(tmp_path, gate_verdict):
    config = load_config(CROSS_DOMAIN_CONFIG)
    path = tmp_path / GLOBAL_CALIBRATION / "summary.json"
    with pytest.raises(ValueError, match="Missing or invalid"):
        build_manifest(config, receipts=tmp_path, inventory={})
    track, *others = gate_verdict["tracks"]
    bad = [
        dict(benchmark=GLOBAL_CALIBRATION, gate_passed=True),
        dict(gate_verdict, config_sha256="0" * 64), dict(gate_verdict, n_receipts=0),
        dict(gate_verdict, receipts_sha256="z" * 64), dict(gate_verdict, required_tracks=[]),
        dict(gate_verdict, tracks=others), dict(gate_verdict, tracks=[dict(track, passed=False), *others]),
        dict(gate_verdict, tracks=[dict(track, checks=dict(complete=False)), *others]),
    ]
    for verdict in bad:
        write_json_with_sha256(path, verdict)
        with pytest.raises(ValueError, match="calibration"):
            build_manifest(config, receipts=tmp_path, inventory={})
    write_json_with_sha256(path, gate_verdict)
    assert build_manifest(config, receipts=tmp_path, inventory={})["tasks"] == []


def test_staging_to_english_receipt(tmp_path, gate_verdict):
    write_json_with_sha256(tmp_path / GLOBAL_CALIBRATION / "summary.json", gate_verdict)
    config = load_config(CROSS_DOMAIN_CONFIG)
    config.update(data_root=str(tmp_path / "data"), output_root=str(tmp_path / "receipts"),
                  checkpoint_root=str(tmp_path / "checkpoint"), fold_size=3, schedule=dict(s_max=16, n_milestones=3))
    spec = config["domains"]["english_text"]
    spec.update(M=[12], seq_len=64)
    source = tmp_path / "english.jsonl"
    rows = [dict(sequence=f"we read about Ada Lovelace in chapter {chr(97 + i)} and " + "we read " * 10,
                 topic_cluster=i, document_cluster=i) for i in range(21)]
    # The extra record shares a document with row zero and cannot enter the panel.
    rows.insert(1, dict(rows[0], sequence="ignored " * 10, topic_cluster=42))
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    stage(config, {"english_text": source}, domains=["english_text"])
    assert valid_receipt(Path(config["data_root"]) / INDEX)
    manifest = build_manifest(config)
    assert len(manifest["tasks"]) == 11
    task = manifest["tasks"][0]
    assert task["D"] == 12 * 64
    for key, paths in task["extra_holdout_F_paths"].items():
        assert all(valid_receipt(path) for path in paths)
        sequences = load_archive(paths[0]).sequences()
        assert all((b"Ada Lovelace" in row) == (key == "F_open") for row in sequences)
    receipt = run_capacity_scaling(task)
    assert receipt["calibration_status"] == "ok"
    assert receipt["extra_holdout_F"]["F_open"]["L_F_cal"] == receipt["L_F_cal"]
    assert receipt["extra_holdout_F"]["F_core"]["L_F_cal"] != receipt["L_F_cal"]
    report = analyze(config)
    assert set(report["domains"]["english_text"]["tracks"]) == {"baseline", "F_open", "F_core"}
    assert report["rulers"][256]["status"] == "refused_insufficient_data"
    write_json_with_sha256(tmp_path / "analysis.json", report)
    assert len(build_manifest(config)["tasks"]) == 10
    rows[0].pop("topic_cluster")
    source.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="isolation labels"):
        stage(config, {"english_text": source}, domains=["english_text"])


def _inventory(config):
    inventory = {}
    for cell in study_cells(config):
        if config["benchmark"] == CROSS_DOMAIN:
            d = cell["M"] * cell["seq_len"]
        elif "alpha" in cell:
            d = cell["M"] * cell["n"] * synthetic_pool_config(config, cell["alpha"]).seq_len
        elif cell["role"] == "blind":
            d = cell.get("budget", 42_000_000)
        else:
            d = cell["M"] * cell["n"] * 256
        inventory[cell["name"]] = {str(i): d for i in config.get("seed_indices", range(3))}
    return inventory


def test_optional_trailing_inventory_and_heavy_order(tmp_path, gate_verdict):
    opts = dict(output_root=tmp_path, checkpoint_root=tmp_path, inventory_root=tmp_path)
    for name in P0_STUDIES:
        inventory = _inventory(load_config(CONFIGS / f"{name}_study.json"))
        key = next(k for k, d in inventory.items() if d["0"] >= 1_000_000)
        write_json_with_sha256(tmp_path / name / INDEX, {key: inventory[key]})
    before = build_joint_manifest(**opts)["tasks"]
    assert {row["benchmark"] for row in before} == set(P0_STUDIES)
    assert before[-1]["rung"] == LADDER_RUNGS[-1]
    index = tmp_path / CROSS_DOMAIN / INDEX
    write_json_with_sha256(index, {})
    assert build_joint_manifest(**opts)["tasks"] == before
    index.write_text("")
    assert build_joint_manifest(**opts)["tasks"] == before
    config = load_config(CROSS_DOMAIN_CONFIG)
    key = next(iter(_inventory(config)))
    write_json_with_sha256(index, {key: {"0": 16384}})
    assert build_joint_manifest(**opts)["tasks"] == before
    verdict = tmp_path / GLOBAL_CALIBRATION / "summary.json"
    with pytest.raises(ValueError, match="Missing or invalid"):
        build_joint_manifest(include_cross_domain=True, **opts)
    write_json_with_sha256(verdict, dict(benchmark=GLOBAL_CALIBRATION, gate_passed=False))
    with pytest.raises(ValueError, match="passing"):
        build_joint_manifest(include_cross_domain=True, **opts)
    write_json_with_sha256(verdict, dict(benchmark=GLOBAL_CALIBRATION, gate_passed=True))
    with pytest.raises(ValueError, match="config_sha256"):
        build_joint_manifest(include_cross_domain=True, **opts)
    write_json_with_sha256(verdict, gate_verdict)
    assert build_joint_manifest(**opts)["tasks"] == before
    after = build_joint_manifest(include_cross_domain=True, **opts)["tasks"]
    assert after[:len(before)] == before
    assert len(after) == len(before) + 11
    assert {t["dataset"] for t in after[len(before):]} == {key}


def test_full_grid_budget_and_cap(tmp_path, gate_verdict):
    opts = dict(output_root=tmp_path, checkpoint_root=tmp_path, inventory_root=tmp_path, stage="base")
    for name in (*P0_STUDIES, CROSS_DOMAIN):
        config = load_config(CONFIGS / f"{name}_study.json")
        write_json_with_sha256(tmp_path / name / INDEX, _inventory(config))
    verdict = tmp_path / GLOBAL_CALIBRATION / "summary.json"
    write_json_with_sha256(verdict, gate_verdict)
    tasks = build_joint_manifest(include_cross_domain=True, **opts)["tasks"]
    main = [t for t in tasks if t["priority"] == 0]
    pilot = tasks[len(main):]
    assert {t["benchmark"] for t in main} == set(P0_STUDIES)
    assert len(pilot) == len(_inventory(config)) * 11
    assert {t["rung"] for t in pilot} == set(LADDER_RUNGS[:11])
    assert all(t["priority"] == 3 and t["objective"] == "ar" and t["selection_tier"] == "F"
               and t["gpus_per_task"] == 1 and not t["holdout_H_paths"] for t in pilot)
    full_hours, pilot_hours = map(estimate_manifest_gpu_hours, (main, pilot))
    print(f"Main {len(main)} tasks {full_hours:.6f} h, pilot {len(pilot)} tasks {pilot_hours:.6f} h, "
          f"ratio {100 * pilot_hours / full_hours:.6f}%")
    assert 0 < pilot_hours < 0.02 * full_hours
    with pytest.raises(ValueError, match="first eleven"):
        build_manifest(dict(config, rungs=LADDER_RUNGS), inventory={}, gate_verdict_path=verdict)


@pytest.mark.parametrize("v", [4, 20, 256])
def test_raw_ar_codelength_and_causality(v):
    from src.infosd.capacity_scaling.evaluator import score_at_frozen_temperature

    split = singleton_split([bytes([0, 1, 2, v - 1]), bytes([0, 1, 3, 0])], ["first", "second"], v)
    model = build_backbone("dense_transformer", LADDER_RUNGS[0], "ar", vocab_size=v)
    logits, targets = cache_split_logits(model, split, "ar")
    assert len(logits) == split.total_tokens
    torch.testing.assert_close(logits[:3], logits[4:7])
    score = score_at_frozen_temperature(logits, targets, 1.0)
    expected = -logits.double().softmax(-1)[torch.arange(len(targets)), targets].log2().mean()
    assert score["L_raw"] == pytest.approx(float(expected))
    assert score["L_cal"] == score["L_raw"]


def test_staged_control_pairs_and_invalid_prior(tmp_path, gate_verdict):
    write_json_with_sha256(tmp_path / GLOBAL_CALIBRATION / "summary.json", gate_verdict)
    config = load_config(CROSS_DOMAIN_CONFIG)
    config.update(data_root=str(tmp_path / "data"), output_root=str(tmp_path / "results"), fold_size=3)
    config["domains"]["rfam_rna"].update(M=[12], seq_len=24)
    config["bit_dial"].update(B_bits=[13], M=12, seq_len=32)
    source = tmp_path / "rna.jsonl"
    rng = np.random.default_rng(71)
    rows = [dict(sequence="".join(rng.choice(list("ACGU"), size=24)), rfam_family=i, covariance_cluster=i,
                 sequence_cluster=i) for i in range(21)]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    inventory = stage(config, {"rfam_rna": source}, domains=["rfam_rna", "bit_dial"])
    assert len(inventory) == 8
    tasks = build_manifest(config)["tasks"]
    assert len(tasks) == 8 * 11
    train = {t["dataset"]: load_archive(t["train_path"]) for t in tasks if t["rung"] == LADDER_RUNGS[0]}
    aligned = train["rfam_rna_prior_M12_n1"]
    control = train["rfam_rna_shuffled_M12_n1"]
    assert torch.equal(aligned.tokens_flat, control.tokens_flat)
    assert torch.equal(aligned.prior_channel_flat.reshape(12, -1).sum(1),
                       control.prior_channel_flat.reshape(12, -1).sum(1))
    invalid = replace(aligned, prior_channel_flat=aligned.prior_channel_flat[:-1])
    write_archive(tmp_path / "bad.npz", invalid)
    with pytest.raises(ValueError, match="prior channel"):
        load_archive(tmp_path / "bad.npz")
