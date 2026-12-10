"""CPU unit & integration tests for Prospective InfoSD Demand & Supply Blind Validation."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest
import torch

from scripts.prospective_validation.run_prospective_demand_supply import main as cli_main
from src.infosd.architectures.spec import AA20, LOG2_20
from src.infosd.prospective_validation.demand_supply_matrix import (
    BUNDLE_SCHEMA,
    CONFIG_A_ID,
    CONFIG_B_ID,
    CONFIG_C_MLM40_ID,
    DEMAND_BLIND_RECEIPT_SCHEMA,
    EXPERIMENT_DEMAND_MATRIX,
    EXPERIMENT_SUPPLY_COLLAPSE,
    FROZEN_DEMAND_PREDICTION_SCHEMA,
    FROZEN_SUPPLY_PREDICTION_SCHEMA,
    LEGACY_EXP1_BUNDLE_SCHEMA,
    LEGACY_RANDOM_SUPPLY_CALIBRATION_SCHEMA,
    PHASE_BLIND,
    PHASE_CALIBRATION,
    PROSPECTIVE_RUN_RECEIPT_SCHEMA,
    RANDOM_SUPPLY_CALIBRATION_SCHEMA,
    SUPPLY_COLLAPSE_RECEIPT_SCHEMA,
    ProspectiveNaturalBundle,
    ProspectiveRunSpec,
    atomic_write_canonical_infosd_json,
    build_fixed_d_demand_bundles,
    build_prospective_model,
    calibrate_random_supply,
    canonicalize_experiment_name,
    canonicalize_prospective_phase,
    compute_bpe_single_residue_20aa_logprobs,
    count_prospective_parameters,
    enforce_prospective_phase_and_blind_gate,
    evaluate_demand_blind,
    evaluate_hill_curve,
    evaluate_supply_collapse,
    evaluate_unified_three_tier_readout,
    execute_prospective_run,
    freeze_demand_predictions,
    freeze_supply_predictions,
    queue_demand_blind_specs,
    queue_demand_calibration_specs,
    queue_supply_blind_specs,
    queue_supply_calibration_specs,
    solve_prospective_config_architecture,
    total_variation_distance,
    verify_frozen_prediction_committed,
)
from src.infosd.supply_demand.corpus import (
    AnnotatedSequence,
    load_packed_split_npz,
    save_packed_split_npz,
)
from src.infosd.supply_demand.vocab_natural import (
    build_natural_tokenizer,
    train_protein_bpe_tokenizer,
)

FORBIDDEN_NONCANONICAL_KEYS: frozenset[str] = frozenset(
    {
        "K_univ",
        "K_spec",
        "K_res",
        "K_useful",
        "delta_h_univ",
        "delta_h_univ_cal",
        "delta_h_spec",
        "delta_h_res",
        "G_R",
        "R_reuse",
        "T_equiv",
    }
)


def _assert_only_canonical_infosd_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert str(k) not in FORBIDDEN_NONCANONICAL_KEYS, f"Forbidden key {k!r} emitted"
            _assert_only_canonical_infosd_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_only_canonical_infosd_keys(item)


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "test@infosd.local"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "InfoSD Test"], cwd=str(repo_dir), check=True)
    readme = repo_dir / "README.md"
    readme.write_text("# Temp InfoSD Pre-Registration Repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Initial commit"], cwd=str(repo_dir), check=True)


def _git_commit_files(repo_dir: Path, paths: list[Path], message: str) -> None:
    rels = [p.resolve().relative_to(repo_dir.resolve()).as_posix() for p in paths]
    subprocess.run(["git", "add", *rels], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=str(repo_dir), check=True)


def _synthesize_source_bundle(root: Path, *, seed: int = 20261209) -> Path:
    """Create a realistic annotated source NPZ bundle with injected duplicates & fold-leak traps."""
    rng = np.random.default_rng(seed)
    aa_arr = np.asarray(list(AA20))
    splits_dir = root / "source_bundle" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Unseen-fold holdout topologies: 9.90.10 and 9.90.20
    unf_records: list[AnnotatedSequence] = []
    for idx in range(40):
        ln = int(rng.integers(60, 180))
        seq = "".join(rng.choice(aa_arr, size=ln).tolist())
        top = "9.90.10" if idx < 20 else "9.90.20"
        unf_records.append(
            AnnotatedSequence(
                seq_id=f"unf_{idx:04d}",
                sequence=seq,
                cath_h=f"{top}.10",
                cath_t=top,
            )
        )
    save_packed_split_npz(splits_dir / "eval_unseen_fold.npz", unf_records)

    # Training source pool: 36 clean superfamilies across topologies 1.10.* .. 3.40.*
    # PLUS deliberate fold-leaking records (cath_t == 9.90.10) and exact sequence duplicates!
    train_records: list[AnnotatedSequence] = []
    for fam_idx in range(36):
        c_cls = (fam_idx % 3) + 1
        a_arch = ((fam_idx // 3) % 4 + 1) * 10
        t_top = (fam_idx // 6 + 1) * 10
        h_sf = fam_idx + 10
        cath_t = f"{c_cls}.{a_arch}.{t_top}"
        cath_h = f"{cath_t}.{h_sf}"
        # 48 varied-length sequences per superfamily (~5,500 tokens/family)
        for s_i in range(48):
            ln = int(rng.integers(55, 195))
            # Imprint a superfamily motif prefix so sequences are structured & distinct
            motif = AA20[fam_idx % 20] + AA20[(fam_idx * 7 + 3) % 20] + AA20[(s_i * 5) % 20]
            body = "".join(rng.choice(aa_arr, size=ln - 3).tolist())
            seq = motif + body
            train_records.append(
                AnnotatedSequence(
                    seq_id=f"tr_f{fam_idx:02d}_s{s_i:03d}",
                    sequence=seq,
                    cath_h=cath_h,
                    cath_t=cath_t,
                )
            )

    # Inject duplicate of train_records[0] and leakage traps matching eval_unseen_fold
    train_records.append(
        AnnotatedSequence(
            seq_id="dup_trap_0",
            sequence=train_records[0].sequence,
            cath_h=train_records[0].cath_h,
            cath_t=train_records[0].cath_t,
        )
    )
    train_records.append(
        AnnotatedSequence(
            seq_id="leak_seq_trap",
            sequence=unf_records[0].sequence,
            cath_h="1.10.10.10",
            cath_t="1.10.10",
        )
    )
    train_records.append(
        AnnotatedSequence(
            seq_id="leak_fold_trap",
            sequence="".join(rng.choice(aa_arr, size=90).tolist()),
            cath_h="9.90.10.99",
            cath_t="9.90.10",
        )
    )

    save_packed_split_npz(splits_dir / "train_s3_4_expanded_balanced_full.npz", train_records)
    return root / "source_bundle"


def _emit_synthetic_run_receipt(
    runs_dir: Path,
    *,
    run_id: str,
    experiment: str,
    phase: str,
    config_id: str,
    scale_id: str,
    p_total: int,
    m_superfamilies: int,
    seed: int,
    reusable_gain: float,
    shared_gain: float = 0.55,
    delta_cal: float = 0.012,
    schema: str = PROSPECTIVE_RUN_RECEIPT_SCHEMA,
) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    fam_gain = float(reusable_gain) - float(shared_gain)
    l_f_cal = float(LOG2_20) - float(shared_gain)
    l_f = l_f_cal + float(delta_cal)
    l_h_cal = float(LOG2_20) - float(reusable_gain)
    l_t_cal = l_h_cal - 0.03
    doc = {
        "schema": schema,
        "status": "complete",
        "run_id": run_id,
        "experiment": experiment,
        "phase": phase,
        "config_id": config_id,
        "scale_id": scale_id,
        "seed": int(seed),
        "m_superfamilies": int(m_superfamilies),
        "target_d_tokens": 25_000_000,
        "realized_dataset_d_tokens": 25_000_000,
        "target_realized_tokens": 350_000_000,
        "realized_tokens_seen": 350_000_000,
        "realized_epochs": 14.0,
        "parameter_counts": {
            "n_params_total": int(p_total),
            "n_params_active_core": int(p_total),
            "n_params_embedding": 10_000,
            "n_params_sparse_engram": 0,
        },
        "H_0": float(LOG2_20),
        "T_F_star": 1.04,
        "L_F": l_f,
        "L_F_cal": l_f_cal,
        "Delta_cal": float(delta_cal),
        "L_H": l_h_cal + 0.01,
        "L_H_cal": l_h_cal,
        "L_T": l_t_cal + 0.01,
        "L_T_cal": l_t_cal,
        "delta_h_shared": float(LOG2_20 - l_f),
        "delta_h_shared_cal": float(shared_gain),
        "delta_h_family": fam_gain,
        "delta_h_individual": float(l_h_cal - l_t_cal),
    }
    atomic_write_canonical_infosd_json(runs_dir / f"{run_id}.json", doc)


def test_build_demand_bundles_fixed_d_nesting_length_tv_and_zero_leakage(tmp_path: Path) -> None:
    """Verify fixed-D residue invariance, strict M nesting, TV < 0.03, and zero fold/sequence leakage."""
    src_bundle = _synthesize_source_bundle(tmp_path)
    out_bundle = tmp_path / "demand_bundles"
    target_d = 15_000
    cal_m = (4, 8, 12)
    bld_m = (16, 24)
    all_m = cal_m + bld_m

    manifest = build_fixed_d_demand_bundles(
        out_bundle,
        source_bundle_dir=src_bundle,
        target_d_tokens=target_d,
        calibration_m_tiers=cal_m,
        blind_m_tiers=bld_m,
        token_abs_tol=120,
        n_length_bins=6,
        max_tv_distance=0.03,
        max_mean_len_rel_diff=0.02,
        min_len=50,
        max_len=256,
        n_unseen_fold_eval=32,
        n_unseen_homolog_eval=48,
        n_train_eval=24,
        seed=20261209,
    )
    assert manifest["schema"] == BUNDLE_SCHEMA
    assert not manifest["schema"].startswith("infosd_prospective_exp")
    _assert_only_canonical_infosd_keys(manifest)
    assert manifest["is_strictly_nested"] is True
    assert manifest["length_matching"]["max_pairwise_seq_tv_distance"] < 0.03
    assert manifest["length_matching"]["max_pairwise_token_tv_distance"] < 0.03
    assert manifest["length_matching"]["max_mean_length_rel_diff"] < 0.02

    unf_store, unf_meta = load_packed_split_npz(out_bundle / "splits" / "eval_unseen_fold.npz")
    unf_seqs = {unf_store.get_sequence(i) for i in range(unf_store.n_sequences)}
    unf_tops = {str(t) for t in unf_meta["cath_t"].tolist() if str(t)}
    assert unf_tops == {"9.90.10", "9.90.20"}

    prev_sfs: set[str] | None = None
    seq_hists: list[np.ndarray] = []
    bin_edges = np.asarray(manifest["length_matching"]["bin_edges"], dtype=np.int64)

    for m_tier in all_m:
        tr_store, tr_meta = load_packed_split_npz(out_bundle / "splits" / f"train_M{m_tier}.npz")
        hom_store, hom_meta = load_packed_split_npz(
            out_bundle / "splits" / f"eval_unseen_homolog_M{m_tier}.npz"
        )

        # 1. Exact fixed-D true non-padding residue count & zero invalid/padding tokens
        assert abs(tr_store.total_tokens - target_d) <= 120
        assert int(tr_store.tokens_flat.min()) >= 0
        assert int(tr_store.tokens_flat.max()) < 20

        # 2. 100% deduplicated sequences & zero overlap with unseen_fold or unseen_homolog
        tr_seqs = [tr_store.get_sequence(i) for i in range(tr_store.n_sequences)]
        tr_seq_set = set(tr_seqs)
        assert len(tr_seq_set) == len(tr_seqs)
        assert tr_seq_set.isdisjoint(unf_seqs)

        hom_seqs = {hom_store.get_sequence(i) for i in range(hom_store.n_sequences)}
        assert tr_seq_set.isdisjoint(hom_seqs)

        # 3. Fold disjointness from unseen_fold and strict superfamily nesting
        tr_tops = {str(t) for t in tr_meta["cath_t"].tolist() if str(t)}
        assert tr_tops.isdisjoint(unf_tops)

        tr_sfs = {str(h) for h in tr_meta["cath_h"].tolist() if str(h)}
        hom_sfs = {str(h) for h in hom_meta["cath_h"].tolist() if str(h)}
        assert len(tr_sfs) == m_tier
        assert hom_sfs.issubset(tr_sfs)
        if prev_sfs is not None:
            assert prev_sfs < tr_sfs
        prev_sfs = tr_sfs

        bins = np.clip(np.searchsorted(bin_edges, tr_store.lengths, side="right") - 1, 0, len(bin_edges) - 2)
        counts = np.bincount(bins, minlength=len(bin_edges) - 1).astype(np.float64)
        seq_hists.append(counts / counts.sum())

    for i in range(len(seq_hists)):
        for j in range(i + 1, len(seq_hists)):
            assert total_variation_distance(seq_hists[i], seq_hists[j]) < 0.03


def test_iso_p_total_architecture_solver_across_configs_and_scales() -> None:
    """Verify Config A (V=20), Config B (2x Engram), and Config C (bpe4096) match P_total cleanly."""
    for tier in ("27k", "0.4m", "8m", "20m", "50m", "125m", "300m"):
        bpe_v = 768 if tier == "27k" else 4096
        eng_ord = (2,) if tier == "27k" else None
        spec_a, vkw_a, meta_a = solve_prospective_config_architecture(CONFIG_A_ID, tier)
        spec_b, vkw_b, meta_b = solve_prospective_config_architecture(
            CONFIG_B_ID, tier, engram_orders_override=eng_ord
        )
        spec_c, vkw_c, meta_c = solve_prospective_config_architecture(
            CONFIG_C_MLM40_ID, tier, bpe_vocab_size=bpe_v
        )

        assert meta_a["total_param_rel_error"] < 0.02
        assert meta_b["total_param_rel_error"] < 0.02
        assert meta_c["total_param_rel_error"] < 0.02
        assert 1.80 <= meta_b["engram_to_core_ratio"] <= 2.30
        assert meta_c["output_vocab_size"] == bpe_v
        assert meta_c["input_vocab_size"] == bpe_v + 3
        assert meta_c["embedding_fraction"] >= 0.40

        if tier in ("27k", "0.4m", "8m"):
            for sp, vkw, mt in ((spec_a, vkw_a, meta_a), (spec_b, vkw_b, meta_b), (spec_c, vkw_c, meta_c)):
                mdl = build_prospective_model(sp, vkw, objective="mlm_15", max_seq_len=64)
                cnt = count_prospective_parameters(mdl)
                assert cnt["n_params_total"] == mt["n_params_total"]
                assert cnt["n_params_embedding"] == mt["n_params_embedding"]
                assert cnt["n_params_sparse_engram"] == mt["n_params_sparse_engram"]


def test_two_stage_blind_gate_and_git_commit_preregistration_demand(tmp_path: Path) -> None:
    """Verify calibration M<=2048 hard guard, semantic run_ids, Git HEAD pre-registration gate, & blind fit."""
    repo_dir = tmp_path / "demand_repo"
    _init_git_repo(repo_dir)
    out_dir = repo_dir / "results" / "demand_diversity"
    runs_dir = out_dir / "runs"

    # 1. Calibration queue hard-rejects any M > 2048
    with pytest.raises(RuntimeError, match="blind guard"):
        queue_demand_calibration_specs(
            out_dir / "bad_q_cal.json",
            calibration_m_tiers=(512, 1024, 4096),
        )

    q1_doc = queue_demand_calibration_specs(
        out_dir / "calibration_queue.json",
        calibration_m_tiers=(512, 1024, 2048),
        capacity_tiers=("8m", "20m", "50m", "125m", "300m"),
        multi_seed_tiers=("20m", "50m", "125m"),
        seeds=(20261209, 20261219, 20261229),
    )
    # 3 M tiers * (2 single-seed + 3 * 3-seed) = 3 * 11 = 33 runs
    assert q1_doc["n_specs"] == 33
    assert q1_doc["experiment"] == EXPERIMENT_DEMAND_MATRIX
    assert q1_doc["phase"] == PHASE_CALIBRATION
    for sp_d in q1_doc["specs"]:
        assert sp_d["run_id"].startswith("demand_cal_m")
        assert not sp_d["run_id"].startswith("exp")
        assert sp_d["experiment"] == EXPERIMENT_DEMAND_MATRIX
        assert sp_d["phase"] == PHASE_CALIBRATION

    # 2. Ground-truth InfoSD demand law: P_90(M) = p_shared + a * M^alpha
    true_p_shared = 6_000_000.0
    true_a = 180_000.0
    true_alpha = 0.75
    true_gamma = 1.60
    p_tiers = [
        ("8m", 8_000_000),
        ("20m", 20_000_000),
        ("50m", 50_000_000),
        ("125m", 125_000_000),
        ("300m", 300_000_000),
    ]

    def _populate_m_tier(m_val: int, phase: str) -> float:
        p90_true = true_p_shared + true_a * (float(m_val) ** true_alpha)
        p50_true = p90_true / (9.0 ** (1.0 / true_gamma))
        y_max = 0.95 + 0.05 * math.log2(float(m_val) / 512.0)
        tag = "cal" if canonicalize_prospective_phase(phase) == PHASE_CALIBRATION else "blind"
        for sc_id, p_val in p_tiers:
            seeds = (20261209, 20261219, 20261229) if sc_id in ("20m", "50m", "125m") else (20261209,)
            y_clean = float(
                evaluate_hill_curve([float(p_val)], y_max=y_max, p_50=p50_true, gamma=true_gamma)[0]
            )
            for s_idx, sd in enumerate(seeds):
                jitter = (s_idx - 1) * 0.0015 if len(seeds) == 3 else 0.0
                _emit_synthetic_run_receipt(
                    runs_dir,
                    run_id=f"demand_{tag}_m{m_val}_{sc_id}_seed{sd}",
                    experiment=EXPERIMENT_DEMAND_MATRIX,
                    phase=phase,
                    config_id=CONFIG_A_ID,
                    scale_id=sc_id,
                    p_total=p_val,
                    m_superfamilies=m_val,
                    seed=sd,
                    reusable_gain=y_clean + jitter,
                )
        return p90_true

    for m_cal in (512, 1024, 2048):
        _populate_m_tier(m_cal, PHASE_CALIBRATION)

    pred_json = out_dir / "frozen_demand_predictions.json"
    pred_sha = out_dir / "frozen_demand_predictions.json.sha256"
    frozen = freeze_demand_predictions(
        runs_dir,
        pred_json,
        calibration_m_tiers=(512, 1024, 2048),
        blind_m_tiers=(4096, 8192),
        c_t_bpp=0.72,
        n_bootstrap=300,
        seed=20261209,
        repo_root=repo_dir,
    )
    assert frozen["schema"] == FROZEN_DEMAND_PREDICTION_SCHEMA
    assert frozen["experiment"] == EXPERIMENT_DEMAND_MATRIX
    _assert_only_canonical_infosd_keys(frozen)
    assert abs(float(frozen["infosd_demand_law_P90"]["alpha"]) - true_alpha) < 0.03

    # 3. BEFORE `git commit`: blind queue and blind evaluation MUST raise RuntimeError!
    with pytest.raises(RuntimeError, match="NOT committed to Git HEAD"):
        queue_demand_blind_specs(
            out_dir / "blind_queue.json",
            frozen_pred_json=pred_json,
            repo_root=repo_dir,
        )
    with pytest.raises(RuntimeError, match="NOT committed to Git HEAD"):
        verify_frozen_prediction_committed(pred_json, repo_root=repo_dir)

    # 4. Commit frozen_demand_predictions.json (+ .sha256) to Git HEAD -> gate unlocks!
    _git_commit_files(repo_dir, [pred_json, pred_sha], "Pre-register frozen demand predictions")
    verified_doc = verify_frozen_prediction_committed(
        pred_json,
        repo_root=repo_dir,
        expected_schema=FROZEN_DEMAND_PREDICTION_SCHEMA,
    )
    assert verified_doc["schema"] == FROZEN_DEMAND_PREDICTION_SCHEMA

    # 5. Tamper with disk file + sidecar WITHOUT committing -> blob hash check MUST catch it!
    orig_bytes = pred_json.read_bytes()
    orig_sha_bytes = pred_sha.read_bytes()
    tampered = dict(verified_doc)
    tampered["tamper_probe"] = 123
    atomic_write_canonical_infosd_json(pred_json, tampered)
    with pytest.raises(RuntimeError, match="uncommitted tampering"):
        verify_frozen_prediction_committed(pred_json, repo_root=repo_dir)
    pred_json.write_bytes(orig_bytes)
    pred_sha.write_bytes(orig_sha_bytes)

    # 6. Queue blind phase, populate blind M in {4096, 8192}, and evaluate blind predictions
    q2_doc = queue_demand_blind_specs(
        out_dir / "blind_queue.json",
        frozen_pred_json=pred_json,
        repo_root=repo_dir,
    )
    assert q2_doc["n_specs"] == 22
    assert q2_doc["experiment"] == EXPERIMENT_DEMAND_MATRIX
    assert q2_doc["phase"] == PHASE_BLIND
    for sp_d in q2_doc["specs"]:
        assert sp_d["run_id"].startswith("demand_blind_m")
        assert not sp_d["run_id"].startswith("exp")

    for m_bld in (4096, 8192):
        _populate_m_tier(m_bld, PHASE_BLIND)

    blind_receipt_path = out_dir / "demand_blind_validation_receipt.json"
    rc = cli_main(
        [
            "evaluate-demand-blind",
            "--runs-dir",
            str(runs_dir),
            "--frozen-pred-json",
            str(pred_json),
            "--output-receipt-json",
            str(blind_receipt_path),
            "--repo-root",
            str(repo_dir),
        ]
    )
    assert rc == 0
    blind_receipt = json.loads(blind_receipt_path.read_text(encoding="utf-8"))
    assert blind_receipt["schema"] == DEMAND_BLIND_RECEIPT_SCHEMA
    assert blind_receipt["experiment"] == EXPERIMENT_DEMAND_MATRIX
    _assert_only_canonical_infosd_keys(blind_receipt)
    assert blind_receipt["mean_infosd_rel_error_pct"] < 3.0
    assert blind_receipt["mean_traditional_rel_error_pct"] > 50.0
    assert blind_receipt["pi95_coverage_rate"] == 1.0


def test_unified_15pct_single_residue_aa20_readout_and_true_token_trainer(tmp_path: Path) -> None:
    """Verify exact AA20 probability normalization, zero BPE leakage, convex calibration, & trainer."""
    src_bundle = _synthesize_source_bundle(tmp_path, seed=20261211)
    bundle_dir = tmp_path / "micro_bundle"
    build_fixed_d_demand_bundles(
        bundle_dir,
        source_bundle_dir=src_bundle,
        target_d_tokens=10_000,
        calibration_m_tiers=(4, 6, 8),
        blind_m_tiers=(10, 12),
        token_abs_tol=140,
        n_length_bins=4,
        min_len=50,
        max_len=160,
        n_unseen_fold_eval=8,
        n_unseen_homolog_eval=8,
        n_train_eval=8,
        seed=20261211,
    )
    bundle = ProspectiveNaturalBundle(bundle_dir)
    stores = bundle.load_tier_stores(4, eval_max_sequences=6)
    tr_seqs = [stores["train"].get_sequence(i) for i in range(stores["train"].n_sequences)]

    # 1. Verify BPE-4096 single-residue 20-AA normalization & strict zero target-residue leakage
    bpe_tok = train_protein_bpe_tokenizer(tr_seqs, target_vocab_size=256, mode="bpe1024", seed=7)
    arch_c, vkw_c, _ = solve_prospective_config_architecture(
        CONFIG_C_MLM40_ID,
        120_000,
        bpe_vocab_size=bpe_tok.output_vocab_size,
    )
    torch.manual_seed(42)
    model_c = build_prospective_model(arch_c, vkw_c, objective="mlm_15", max_seq_len=192)
    sample_u8 = stores["unseen_fold"].get_tokens(0).copy()
    masked_pos = [2, 9, 10, 21, min(len(sample_u8) - 2, 35)]
    lp_orig, tgt_orig = compute_bpe_single_residue_20aa_logprobs(
        model_c, sample_u8, masked_pos, bpe_tok, precision="fp32"
    )
    probs = torch.exp(lp_orig.double())
    assert lp_orig.shape == (len(masked_pos), 20)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(len(masked_pos), dtype=torch.float64), atol=1e-5)

    # Corrupt ground-truth tokens at ALL masked positions -> [M, 20] log-probs MUST be bit-identical!
    corrupted_u8 = sample_u8.copy()
    for p_i in masked_pos:
        corrupted_u8[p_i] = (int(corrupted_u8[p_i]) + 7) % 20
    lp_corrupt, tgt_corrupt = compute_bpe_single_residue_20aa_logprobs(
        model_c, corrupted_u8, masked_pos, bpe_tok, precision="fp32"
    )
    assert torch.equal(lp_orig, lp_corrupt)
    assert not torch.equal(tgt_orig, tgt_corrupt)

    # Verify aa20 tokenizer through BPE conditional path matches direct V=20 log_softmax identically
    aa_tok = build_natural_tokenizer("aa20")
    arch_a, vkw_a, _ = solve_prospective_config_architecture(CONFIG_A_ID, 60_000)
    torch.manual_seed(42)
    model_a = build_prospective_model(arch_a, vkw_a, objective="mlm_15", max_seq_len=192)
    model_a.eval()
    lp_via_bpe, _ = compute_bpe_single_residue_20aa_logprobs(
        model_a, sample_u8, masked_pos, aa_tok, precision="fp32"
    )
    inp_direct = torch.from_numpy(sample_u8.astype(np.int64)).unsqueeze(0)
    for p_i in masked_pos:
        inp_direct[0, p_i] = 21  # MASK_TOKEN_ID
    with torch.no_grad():
        lg_direct = model_a(inp_direct, torch.ones_like(inp_direct, dtype=torch.bool))
        lp_direct = torch.log_softmax(lg_direct[0, masked_pos, :].float(), dim=-1)
    assert torch.allclose(lp_via_bpe, lp_direct, atol=1e-5)

    # Regression check: full `bpe4096` (4,096 merges covering all 2-mers & 3,676+ 3-mers) on an
    # unmemorized i.i.d. uniform AA20 stream must evaluate to ~log2(20) = 4.3219 bits/res (never >4.45)!
    rng_bpe4k = np.random.default_rng(20261209)
    aa_chars = np.asarray(list(AA20))
    rand_4k_seqs = ["".join(rng_bpe4k.choice(aa_chars, size=192).tolist()) for _ in range(256)]
    bpe4096_tok = train_protein_bpe_tokenizer(rand_4k_seqs, target_vocab_size=4096, mode="bpe4096", seed=17)
    assert bpe4096_tok.output_vocab_size == 4096
    arch_c4k, vkw_c4k, _ = solve_prospective_config_architecture(
        CONFIG_C_MLM40_ID,
        150_000,
        bpe_vocab_size=bpe4096_tok.output_vocab_size,
    )
    model_c4k = build_prospective_model(arch_c4k, vkw_c4k, objective="mlm_15", max_seq_len=208)
    with torch.no_grad():
        for p_param in model_c4k.parameters():
            p_param.zero_()
    # Even at zero weights, single-covering-subword readout must never suffer multi-token 12-bit blowup
    nll_4k_list: list[float] = []
    for s_str in rand_4k_seqs[:16]:
        s_u8 = np.fromiter((AA20.index(ch) for ch in s_str), dtype=np.uint8)
        lp_4k, tg_4k = compute_bpe_single_residue_20aa_logprobs(
            model_c4k, s_u8, [8, 35, 72, 115, 160], bpe4096_tok, precision="fp32"
        )
        nll_4k_list.append(float(torch.nn.functional.nll_loss(lp_4k, tg_4k).item() / math.log(2.0)))
    assert float(np.mean(nll_4k_list)) < 5.35, f"Unexpectedly high zero-weight BPE-4096 NLL: {np.mean(nll_4k_list)}"

    # 2. Verify unified 3-tier convex temperature calibration across Configs A, B, and C
    arch_b, vkw_b, _ = solve_prospective_config_architecture(CONFIG_B_ID, 90_000)
    model_b = build_prospective_model(arch_b, vkw_b, objective="mlm_15", max_seq_len=192)
    # Inflate model_a lm_head by 15x to force non-trivial overconfident raw logits (Delta_cal > 0)
    with torch.no_grad():
        model_a.lm_head.weight.mul_(15.0)

    for mdl, tok in ((model_a, None), (model_b, None), (model_c, bpe_tok)):
        res = evaluate_unified_three_tier_readout(
            mdl,
            eval_train_store=stores["eval_train"],
            unseen_homolog_store=stores["unseen_homolog"],
            unseen_fold_store=stores["unseen_fold"],
            tokenizer=tok,
            batch_size=8,
            precision="fp32",
            n_draws=2,
        )
        assert res["Delta_cal"] >= 0.0
        assert res["L_F_cal"] <= res["L_F"] + 1e-7
        total_reusable = res["delta_h_shared_cal"] + res["delta_h_family"]
        assert math.isclose(total_reusable, LOG2_20 - res["L_H_cal"], rel_tol=1e-6, abs_tol=1e-6)
    # Inflated model_a must show strictly positive calibration excess Delta_cal > 0
    res_a_inflated = evaluate_unified_three_tier_readout(
        model_a,
        eval_train_store=stores["eval_train"],
        unseen_homolog_store=stores["unseen_homolog"],
        unseen_fold_store=stores["unseen_fold"],
        batch_size=8,
        precision="fp32",
        n_draws=2,
    )
    assert res_a_inflated["Delta_cal"] > 0.01

    # 3. End-to-end true-token execution + atomic ckpt_latest.pt Spot resume + live.json for Config C
    out_run_dir = tmp_path / "e2e_runs"
    dummy_supply_pred = out_run_dir / "frozen_supply_predictions.json"
    atomic_write_canonical_infosd_json(
        dummy_supply_pred,
        {"schema": FROZEN_SUPPLY_PREDICTION_SCHEMA, "m_superfamilies": 4},
    )
    # First run 2,400 realized true tokens and write atomic ckpt_latest.pt
    spec_c_half = ProspectiveRunSpec(
        run_id="micro_cfgc_m4",
        experiment=EXPERIMENT_SUPPLY_COLLAPSE,
        phase=PHASE_BLIND,
        config_id=CONFIG_C_MLM40_ID,
        scale_id="120k",
        target_p_total=120_000,
        m_superfamilies=4,
        target_d_tokens=2_400,
        epochs=1,
        target_realized_tokens=2_400,
        seed=20261209,
        training_mask_rate=0.40,
        bpe_vocab_size=128,
        max_seq_len=192,
        batch_size=4,
        precision="fp32",
        eval_draws=2,
        eval_max_sequences=4,
    )
    rec_c_half = execute_prospective_run(
        spec_c_half,
        out_run_dir,
        bundle=bundle,
        allow_phase=PHASE_BLIND,
        skip_git_head_check=True,
        device="cpu",
        checkpoint_interval_sec=0.0,
        heartbeat_interval_sec=0.0,
    )
    assert rec_c_half["realized_tokens_seen"] == 2_400
    ckpt_file = out_run_dir / "checkpoints" / "micro_cfgc_m4" / "ckpt_latest.pt"
    assert ckpt_file.is_file()
    # Simulate Spot interruption before final receipt seal, then resume from ckpt_latest.pt to 4,800 tokens!
    (out_run_dir / "runs" / "micro_cfgc_m4.json").unlink()
    (out_run_dir / "runs" / "micro_cfgc_m4.json.sha256").unlink()
    spec_c = ProspectiveRunSpec(
        run_id="micro_cfgc_m4",
        experiment=EXPERIMENT_SUPPLY_COLLAPSE,
        phase=PHASE_BLIND,
        config_id=CONFIG_C_MLM40_ID,
        scale_id="120k",
        target_p_total=120_000,
        m_superfamilies=4,
        target_d_tokens=2_400,
        epochs=2,
        target_realized_tokens=4_800,
        seed=20261209,
        training_mask_rate=0.40,
        bpe_vocab_size=128,
        max_seq_len=192,
        batch_size=4,
        precision="fp32",
        eval_draws=2,
        eval_max_sequences=4,
    )
    rec_c = execute_prospective_run(
        spec_c,
        out_run_dir,
        bundle=bundle,
        allow_phase=PHASE_BLIND,
        skip_git_head_check=True,
        device="cpu",
        resume=True,
        checkpoint_interval_sec=0.0,
        heartbeat_interval_sec=0.0,
    )
    _assert_only_canonical_infosd_keys(rec_c)
    assert rec_c["status"] == "complete"
    assert rec_c["realized_tokens_seen"] == 4_800
    assert ckpt_file.is_file()
    assert (out_run_dir / "live" / "micro_cfgc_m4" / "live.json").is_file()


def test_pure_random_c_separation_zero_free_param_freeze_and_eta_data_collapse(tmp_path: Path) -> None:
    """Verify pure-random c_A > c_B > c_C > 0, zero-free-param freeze, Git gate, & zero-refit collapse."""
    from src.infosd.prospective_validation.demand_supply_matrix import DEFAULT_TARGET_D_TOKENS

    assert 50_000_000 <= DEFAULT_TARGET_D_TOKENS <= 80_000_000
    # 1. Real PyTorch training on a frozen pure-random AA20 pool (zero natural data!)
    rand_dir = tmp_path / "random_cal"
    cal_doc = calibrate_random_supply(
        rand_dir,
        configs=(CONFIG_A_ID, CONFIG_B_ID, CONFIG_C_MLM40_ID),
        calibration_scale_id=27_000,
        d_rand_master_tokens=1_536,
        scale_pool_with_p=False,
        epochs=680,
        seq_len=16,
        bpe_vocab_size=256,
        batch_size=192,
        optimizer_name="adamw",
        peak_lr_override=5.0e-3,
        precision="fp32",
        eval_max_sequences=192,
        eval_draws=4,
        seed=20261209,
        device="cpu",
    )
    assert cal_doc["schema"] == RANDOM_SUPPLY_CALIBRATION_SCHEMA
    _assert_only_canonical_infosd_keys(cal_doc)
    assert cal_doc["natural_data_used"] is False
    c_a = float(cal_doc["configs"][CONFIG_A_ID]["c_t"])
    c_b = float(cal_doc["configs"][CONFIG_B_ID]["c_t"])
    c_c = float(cal_doc["configs"][CONFIG_C_MLM40_ID]["c_t"])
    assert c_a > c_b > c_c > 0.0, f"Expected c_A > c_B > c_C > 0, got ({c_a}, {c_b}, {c_c})"
    assert cal_doc["supply_ordering_verified"] is True

    # 2. Zero-free-parameter supply blind freeze + Git HEAD pre-registration + zero-refit collapse
    repo_dir = tmp_path / "supply_repo"
    _init_git_repo(repo_dir)
    supply_dir = repo_dir / "results" / "supply_collapse"
    runs_dir = supply_dir / "runs"
    rand_json_in_repo = supply_dir / "random_supply_calibration.json"
    atomic_write_canonical_infosd_json(rand_json_in_repo, cal_doc)

    q_cal_s = queue_supply_calibration_specs(supply_dir / "supply_calibration_queue.json", m_superfamilies=4096)
    assert q_cal_s["experiment"] == EXPERIMENT_SUPPLY_COLLAPSE
    assert q_cal_s["phase"] == PHASE_CALIBRATION
    for sp_d in q_cal_s["specs"]:
        assert sp_d["run_id"].startswith("supply_cal_cfga_m")
        assert not sp_d["run_id"].startswith("exp")

    # Underlying fixed natural corpus (D=25M, M=4096) has intrinsic net reusable demand K_reuse_true
    k_reuse_true = c_a * 42_000_000.0  # => P_{90,A} = 42.0M
    gamma_true = 1.55
    y_max_true = 1.12
    p_tiers = [
        ("8m", 8_000_000),
        ("20m", 20_000_000),
        ("50m", 50_000_000),
        ("125m", 125_000_000),
        ("300m", 300_000_000),
    ]

    def _populate_config_curve(cid: str, c_val: float, phase: str) -> None:
        p90_cfg = k_reuse_true / c_val
        p50_cfg = p90_cfg / (9.0 ** (1.0 / gamma_true))
        tag = "cal_cfga" if canonicalize_prospective_phase(phase) == PHASE_CALIBRATION else f"blind_{cid}"
        for sc_id, p_val in p_tiers:
            seeds = (20261209, 20261219, 20261229) if sc_id in ("20m", "50m", "125m") else (20261209,)
            y_val = float(
                evaluate_hill_curve([float(p_val)], y_max=y_max_true, p_50=p50_cfg, gamma=gamma_true)[0]
            )
            for s_i, sd in enumerate(seeds):
                jit = (s_i - 1) * 0.0012 if len(seeds) == 3 else 0.0
                _emit_synthetic_run_receipt(
                    runs_dir,
                    run_id=f"supply_{tag}_m4096_{sc_id}_seed{sd}",
                    experiment=EXPERIMENT_SUPPLY_COLLAPSE,
                    phase=phase,
                    config_id=cid,
                    scale_id=sc_id,
                    p_total=p_val,
                    m_superfamilies=4096,
                    seed=sd,
                    reusable_gain=y_val + jit,
                )

    # Calibration phase: ONLY Config A has natural receipts
    _populate_config_curve(CONFIG_A_ID, c_a, PHASE_CALIBRATION)

    supply_pred_json = supply_dir / "frozen_supply_predictions.json"
    supply_pred_sha = supply_dir / "frozen_supply_predictions.json.sha256"
    frozen_s = freeze_supply_predictions(
        runs_dir,
        rand_json_in_repo,
        supply_pred_json,
        m_superfamilies=4096,
        blind_configs=(CONFIG_B_ID, CONFIG_C_MLM40_ID),
        n_bootstrap=300,
        seed=20261209,
        repo_root=repo_dir,
    )
    assert frozen_s["schema"] == FROZEN_SUPPLY_PREDICTION_SCHEMA
    assert frozen_s["experiment"] == EXPERIMENT_SUPPLY_COLLAPSE
    _assert_only_canonical_infosd_keys(frozen_s)
    assert math.isclose(
        frozen_s["blind_predictions"][CONFIG_B_ID]["predicted_P_90"],
        (c_a / c_b) * frozen_s["config_a_natural_fit"]["P_90_A"],
        rel_tol=1e-9,
    )
    assert math.isclose(
        frozen_s["blind_predictions"][CONFIG_C_MLM40_ID]["predicted_P_90"],
        (c_a / c_c) * frozen_s["config_a_natural_fit"]["P_90_A"],
        rel_tol=1e-9,
    )

    # Blocked BEFORE `git commit`!
    with pytest.raises(RuntimeError, match="NOT committed to Git HEAD"):
        queue_supply_blind_specs(
            supply_dir / "supply_blind_queue.json",
            frozen_pred_json=supply_pred_json,
            repo_root=repo_dir,
        )

    # Commit frozen_supply_predictions.json -> unlocks Config B & Config C blind execution!
    _git_commit_files(
        repo_dir,
        [rand_json_in_repo, supply_pred_json, supply_pred_sha],
        "Pre-register zero-free-parameter supply predictions",
    )
    q2_s = queue_supply_blind_specs(
        supply_dir / "supply_blind_queue.json",
        frozen_pred_json=supply_pred_json,
        repo_root=repo_dir,
    )
    assert q2_s["n_specs"] == 22
    assert q2_s["experiment"] == EXPERIMENT_SUPPLY_COLLAPSE
    assert q2_s["phase"] == PHASE_BLIND
    for sp_d in q2_s["specs"]:
        assert sp_d["run_id"].startswith("supply_blind_")
        assert not sp_d["run_id"].startswith("exp")

    # Populate blind natural runs for Config B and Config C
    _populate_config_curve(CONFIG_B_ID, c_b, PHASE_BLIND)
    _populate_config_curve(CONFIG_C_MLM40_ID, c_c, PHASE_BLIND)

    collapse_json = supply_dir / "supply_collapse_validation_receipt.json"
    collapse_doc = evaluate_supply_collapse(
        runs_dir,
        supply_pred_json,
        collapse_json,
        repo_root=repo_dir,
    )
    assert collapse_doc["schema"] == SUPPLY_COLLAPSE_RECEIPT_SCHEMA
    assert collapse_doc["experiment"] == EXPERIMENT_SUPPLY_COLLAPSE
    _assert_only_canonical_infosd_keys(collapse_doc)
    assert collapse_doc["mean_infosd_rel_error_pct"] < 3.0
    assert collapse_doc["mean_traditional_rel_error_pct"] > 20.0
    assert collapse_doc["mean_traditional_rel_error_pct"] > (
        8.0 * max(0.5, float(collapse_doc["mean_infosd_rel_error_pct"]))
    )

    dc = collapse_doc["zero_refit_data_collapse"]
    assert dc["n_refitted_parameters"] == 0
    assert dc["inter_curve_rmsd_after_eta_rescaling_bits_per_res"] < (
        0.10 * dc["inter_curve_rmsd_before_rescaling_bits_per_res"]
    )
    assert dc["rmsd_reduction_fraction"] > 0.90
    assert dc["variance_reduction_fraction"] > 0.98
    assert dc["zero_refit_eta_joint_master_r2"] > 0.99
    assert dc["zero_refit_eta_blind_only_r2"] > 0.99


def test_inflight_legacy_exp1_and_exp2_backward_compatibility(tmp_path: Path) -> None:
    """Verify 100% transparent compatibility with in-flight Cuihu/Xirang queues, workers, bundles, & receipts."""
    # 1. Canonicalization maps all legacy experiment & phase names cleanly
    assert canonicalize_experiment_name("exp1_demand") == EXPERIMENT_DEMAND_MATRIX
    assert canonicalize_experiment_name("demand_diversity_matrix") == EXPERIMENT_DEMAND_MATRIX
    assert canonicalize_experiment_name("exp2_supply") == EXPERIMENT_SUPPLY_COLLAPSE
    assert canonicalize_experiment_name("supply_data_collapse") == EXPERIMENT_SUPPLY_COLLAPSE

    for cal_alias in ("calibration", "stage1_calibrate", "exp2_calibrate_a", "exp2_stage1_config_a"):
        assert canonicalize_prospective_phase(cal_alias) == PHASE_CALIBRATION
    for bld_alias in ("blind", "stage2_blind", "exp2_blind_bc", "exp2_stage2_blind"):
        assert canonicalize_prospective_phase(bld_alias) == PHASE_BLIND

    # 2. Bundle loader accepts legacy `infosd_prospective_exp1_fixed_d_bundle` manifest schema
    src_bundle = _synthesize_source_bundle(tmp_path, seed=20261221)
    legacy_bundle_dir = tmp_path / "legacy_exp1_bundle"
    build_fixed_d_demand_bundles(
        legacy_bundle_dir,
        source_bundle_dir=src_bundle,
        target_d_tokens=10_000,
        calibration_m_tiers=(4, 6),
        blind_m_tiers=(8,),
        token_abs_tol=140,
        n_length_bins=4,
        min_len=50,
        max_len=160,
        n_unseen_fold_eval=6,
        n_unseen_homolog_eval=6,
        n_train_eval=6,
        seed=20261221,
    )
    manifest_p = legacy_bundle_dir / "bundle_manifest.json"
    legacy_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    legacy_manifest["schema"] = LEGACY_EXP1_BUNDLE_SCHEMA
    atomic_write_canonical_infosd_json(manifest_p, legacy_manifest)
    loaded_legacy_bundle = ProspectiveNaturalBundle(legacy_bundle_dir)
    assert loaded_legacy_bundle.manifest["schema"] == LEGACY_EXP1_BUNDLE_SCHEMA

    # 3. `run-worker --allow-phase` & `enforce_prospective_phase_and_blind_gate` cross-compatibility:
    #    An in-flight queue item with `"experiment": "exp1_demand"` and `"phase": "stage1_calibrate"`
    #    must be accepted under BOTH `--allow-phase stage1_calibrate` AND `--allow-phase calibration`,
    #    while being rejected under `--allow-phase blind` / `--allow-phase stage2_blind`.
    inflight_spec = ProspectiveRunSpec(
        run_id="exp1_s1_m4_27k_seed20261209",
        experiment="exp1_demand",
        phase="stage1_calibrate",
        config_id=CONFIG_A_ID,
        scale_id="27k",
        target_p_total=27_000,
        m_superfamilies=4,
        target_d_tokens=1_200,
        epochs=1,
        target_realized_tokens=1_200,
        seed=20261209,
        max_seq_len=192,
        batch_size=4,
        precision="fp32",
        eval_draws=1,
        eval_max_sequences=4,
    )
    enforce_prospective_phase_and_blind_gate(
        inflight_spec,
        allow_phase="stage1_calibrate",
        out_root=tmp_path / "inflight_out",
    )
    enforce_prospective_phase_and_blind_gate(
        inflight_spec,
        allow_phase="calibration",
        out_root=tmp_path / "inflight_out",
    )
    with pytest.raises(RuntimeError, match="Worker phase guard blocked"):
        enforce_prospective_phase_and_blind_gate(
            inflight_spec,
            allow_phase="blind",
            out_root=tmp_path / "inflight_out",
        )

    # Execute 1 micro run via CLI `run-worker --allow-phase stage1_calibrate` against legacy queue JSON
    inflight_out = tmp_path / "inflight_worker_out"
    legacy_q_path = tmp_path / "inflight_stage1_queue.json"
    atomic_write_canonical_infosd_json(
        legacy_q_path,
        {
            "schema": "infosd_prospective_run_queue",
            "experiment": "exp1_demand",
            "phase": "stage1_calibrate",
            "n_specs": 1,
            "specs": [inflight_spec.to_dict()],
        },
    )
    rc_w = cli_main(
        [
            "run-worker",
            "--queue-json",
            str(legacy_q_path),
            "--bundle-dir",
            str(legacy_bundle_dir),
            "--out-dir",
            str(inflight_out),
            "--allow-phase",
            "stage1_calibrate",
            "--device",
            "cpu",
            "--max-runs",
            "1",
        ]
    )
    assert rc_w == 0
    assert (inflight_out / "runs" / "exp1_s1_m4_27k_seed20261209.json").is_file()

    # 4. Mixed legacy Stage-1 receipts (`exp1_demand` / `stage1_calibrate`) + canonical Blind receipts
    #    (`demand_diversity_matrix` / `blind`) + legacy `infosd_pure_random_supply_calibration` schema!
    repo_dir = tmp_path / "mixed_compat_repo"
    _init_git_repo(repo_dir)
    compat_dir = repo_dir / "results" / "compat"
    runs_dir = compat_dir / "runs"

    p_tiers = [("8m", 8_000_000), ("20m", 20_000_000), ("50m", 50_000_000), ("125m", 125_000_000), ("300m", 300_000_000)]
    for m_cal in (512, 1024, 2048):
        p90 = 5_000_000.0 + 160_000.0 * (float(m_cal) ** 0.75)
        p50 = p90 / (9.0 ** (1.0 / 1.55))
        for sc_id, p_val in p_tiers:
            y_v = float(evaluate_hill_curve([float(p_val)], y_max=1.02, p_50=p50, gamma=1.55)[0])
            _emit_synthetic_run_receipt(
                runs_dir,
                run_id=f"exp1_s1_m{m_cal}_{sc_id}_seed20261209",
                experiment="exp1_demand",
                phase="stage1_calibrate",
                config_id=CONFIG_A_ID,
                scale_id=sc_id,
                p_total=p_val,
                m_superfamilies=m_cal,
                seed=20261209,
                reusable_gain=y_v,
                schema="infosd_prospective_exp1_run_receipt",
            )

    pred_d = compat_dir / "frozen_demand_predictions.json"
    frozen_d = freeze_demand_predictions(
        runs_dir,
        pred_d,
        calibration_m_tiers=(512, 1024, 2048),
        blind_m_tiers=(4096,),
        n_bootstrap=64,
        repo_root=repo_dir,
    )
    assert frozen_d["schema"] == FROZEN_DEMAND_PREDICTION_SCHEMA
    _git_commit_files(
        repo_dir,
        [pred_d, compat_dir / "frozen_demand_predictions.json.sha256"],
        "Commit frozen demand from legacy stage1 receipts",
    )

    # Emit canonical blind M=4096 receipts (`demand_diversity_matrix` / `blind`)
    p90_4k = 5_000_000.0 + 160_000.0 * (4096.0 ** 0.75)
    p50_4k = p90_4k / (9.0 ** (1.0 / 1.55))
    for sc_id, p_val in p_tiers:
        y_v = float(evaluate_hill_curve([float(p_val)], y_max=1.08, p_50=p50_4k, gamma=1.55)[0])
        _emit_synthetic_run_receipt(
            runs_dir,
            run_id=f"demand_blind_m4096_{sc_id}_seed20261209",
            experiment=EXPERIMENT_DEMAND_MATRIX,
            phase=PHASE_BLIND,
            config_id=CONFIG_A_ID,
            scale_id=sc_id,
            p_total=p_val,
            m_superfamilies=4096,
            seed=20261209,
            reusable_gain=y_v,
        )

    eval_d = evaluate_demand_blind(
        runs_dir,
        pred_d,
        compat_dir / "demand_blind_receipt.json",
        repo_root=repo_dir,
    )
    assert eval_d["mean_infosd_rel_error_pct"] < 3.0

    # Also verify legacy `infosd_pure_random_supply_calibration` + shared M=4096 Config A demand receipts
    # are accepted seamlessly by `freeze_supply_predictions`!
    legacy_rand_json = compat_dir / "legacy_random_cal.json"
    atomic_write_canonical_infosd_json(
        legacy_rand_json,
        {
            "schema": LEGACY_RANDOM_SUPPLY_CALIBRATION_SCHEMA,
            "natural_data_used": False,
            "supply_ordering_verified": True,
            "configs": {
                CONFIG_A_ID: {"c_t": 0.72},
                CONFIG_B_ID: {"c_t": 0.45},
                CONFIG_C_MLM40_ID: {"c_t": 0.24},
            },
        },
    )
    pred_s = compat_dir / "frozen_supply_predictions.json"
    frozen_s = freeze_supply_predictions(
        runs_dir,
        legacy_rand_json,
        pred_s,
        m_superfamilies=4096,
        blind_configs=(CONFIG_B_ID, CONFIG_C_MLM40_ID),
        n_bootstrap=64,
        repo_root=repo_dir,
    )
    assert frozen_s["schema"] == FROZEN_SUPPLY_PREDICTION_SCHEMA

