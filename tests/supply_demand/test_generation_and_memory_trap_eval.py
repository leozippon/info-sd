"""Unit and realistic end-to-end tests for Module 1 (generation_eval) and Module 2 (memory_trap_eval)."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest
import torch

from scripts.capability.supply_demand.run_controlled_generation_eval import main as gen_cli_main
from scripts.capability.supply_demand.run_memory_trap_eval import main as trap_cli_main
from src.capability.context.family_potts import save_family_model, load_family_model
from src.capability.supply_demand.corpus import AnnotatedSequence, save_packed_split_npz
from src.capability.supply_demand.evaluation import evaluate_split_native
from src.capability.supply_demand.generation_eval import (
    AF3RunnerConfig,
    build_af3_command,
    compute_max_train_seq_id,
    is_canonical_aa20,
    normalize_plddt_to_100,
    sample_target_lengths,
    sample_unconditional_ar,
    sample_unconditional_iterative_unmasking,
    score_sequences_native_likelihood,
    stage_af3_single_chain_inputs,
    summarize_train_similarity,
)
from src.capability.supply_demand.memory_trap_eval import (
    IDENTITY_STRATA_ORDER,
    FamilyStatisticalScorer,
    classify_homology_stratum,
    load_domain_gemme_matrix,
    load_gemme_combined_matrix_from_work_dir,
    partial_spearman_fwl,
)
from src.capability.supply_demand.model import VariableLengthProteinTransformer
from src.capability.supply_demand.objectives import PackedSequenceStore
from src.capability.supply_demand.spec import AA20, SCALE_SPECS, Stage2RunSpec
from src.capability.supply_demand.training import (
    CHECKPOINT_SCHEMA as TRAIN_CKPT_SCHEMA,
    RUN_RECEIPT_SCHEMA,
)


def _save_tiny_checkpoint(
    path: Path,
    *,
    run_id: str,
    arm_id: str,
    objective: str,
    epoch: int,
    seed: int = 1234,
) -> Path:
    torch.manual_seed(seed)
    spec = Stage2RunSpec(
        run_id=run_id,
        arm_id=arm_id,
        objective=objective,
        scale_id="0.5m",
        max_epochs=max(10, epoch),
    )
    model = VariableLengthProteinTransformer(SCALE_SPECS["0.5m"], objective)
    payload = {
        "schema": TRAIN_CKPT_SCHEMA,
        "run_spec": spec.to_dict(),
        "epoch": int(epoch),
        "step_in_epoch": 10,
        "eval_done": True,
        "global_step": int(epoch * 10),
        "tokens_seen": int(epoch * 5000),
        "model_state_dict": model.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def _write_mock_af3_prediction(
    af3_out_root: Path,
    job_name: str,
    sequence: str,
    *,
    plddt_val: float,
    ptm_val: float,
    scale_0_to_1: bool = False,
) -> None:
    jdir = af3_out_root / job_name
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / f"{job_name}_summary_confidences.json").write_text(
        json.dumps(
            {
                "ptm": ptm_val,
                "ranking_score": ptm_val,
                "fraction_disordered": 0.0,
                "has_clash": 0.0,
                "iptm": None,
            }
        ),
        encoding="utf-8",
    )
    raw_atom_plddt = (plddt_val / 100.0) if scale_0_to_1 else plddt_val
    (jdir / f"{job_name}_confidences.json").write_text(
        json.dumps(
            {
                "atom_plddts": [raw_atom_plddt] * (len(sequence) * 4),
                "token_res_ids": list(range(1, len(sequence) + 1)),
            }
        ),
        encoding="utf-8",
    )
    cif_lines = ["data_test"]
    for idx, aa in enumerate(sequence, start=1):
        x = float(idx) * 3.8
        cif_lines.append(
            f"ATOM {idx} C CA . ALA A 1 {idx} ? {x:.3f} 0.000 0.000 1.00 {plddt_val:.2f}"
        )
    (jdir / f"{job_name}_model.cif").write_text("\n".join(cif_lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 1. Module 1 Tests: Sampling, Native Likelihood Parity, Similarity & AF3
# --------------------------------------------------------------------------- #


def test_sampling_modes_eos_and_native_likelihood_parity() -> None:
    rng = np.random.default_rng(42)
    train_lens = rng.integers(50, 350, size=200, dtype=np.int32)
    drawn = sample_target_lengths(train_lens, n_samples=16, min_len=60, max_len=320, seed=7)
    assert drawn.shape == (16,)
    assert int(drawn.min()) >= 60 and int(drawn.max()) <= 320
    np.testing.assert_array_equal(
        drawn,
        sample_target_lengths(train_lens, n_samples=16, min_len=60, max_len=320, seed=7),
    )

    with pytest.raises(ValueError, match="No training sequence lengths"):
        sample_target_lengths([20, 30, 40], n_samples=4, min_len=60, max_len=320)

    # Test AR with standard 20-AA head AND with an <EOS> head (output_vocab_size=22, eos=20)
    ar_model = VariableLengthProteinTransformer("0.5m", "ar", max_seq_len=128)
    ar_samples = sample_unconditional_ar(ar_model, [64, 72, 80], batch_size=2, seed=99)
    assert [s["length"] for s in ar_samples] == [64, 72, 80]
    assert all(is_canonical_aa20(s["sequence"]) for s in ar_samples)

    ar_eos_model = VariableLengthProteinTransformer(
        "0.5m", "ar", max_seq_len=128, input_vocab_size=24, output_vocab_size=22
    )
    with torch.no_grad():
        ar_eos_model.lm_head.weight.zero_()
        # Strongly favor <EOS> (id=20) while token 21 must remain masked out (-inf)
        ar_eos_model.lm_head.weight[20].fill_(50.0)
        ar_eos_model.lm_head.weight[21].fill_(500.0)
    eos_samples = sample_unconditional_ar(
        ar_eos_model, [60, 64], eos_token_id=20, min_eos_len=5, seed=11
    )
    for rec in eos_samples:
        assert rec["stop_reason"] == "eos"
        assert 5 <= rec["length"] < 60
        assert is_canonical_aa20(rec["sequence"])

    # Test MDM & MLM-15% (+ 20-step Gibbs polish) and exact native likelihood parity vs evaluation.py
    for obj in ("ar", "mlm_15", "oa_uniform"):
        model = VariableLengthProteinTransformer("0.5m", obj, max_seq_len=128)
        if obj != "ar":
            s1 = sample_unconditional_iterative_unmasking(
                model,
                [60, 68, 75],
                objective=obj,
                n_steps=16,
                gibbs_steps=(20 if obj == "mlm_15" else 0),
                batch_size=2,
                seed=123,
            )
            assert [r["length"] for r in s1] == [60, 68, 75]
            assert all(is_canonical_aa20(r["sequence"]) for r in s1)

        test_seqs = [
            "".join(AA20[(i * 7 + k) % 20] for i in range(length))
            for k, length in enumerate((61, 73, 88, 64))
        ]
        per_seq = score_sequences_native_likelihood(
            model, test_seqs, objective=obj, batch_size=2, precision="fp32_strict", eval_seed=20261129
        )
        store = PackedSequenceStore.from_sequences(test_seqs)
        split_ev = evaluate_split_native(
            model, store, objective=obj, batch_size=2, precision="fp32_strict", eval_seed=20261129
        )
        lengths_f = np.asarray([len(s) for s in test_seqs], dtype=np.float64)
        nlls = np.asarray([r["native_nll_bits_per_res"] for r in per_seq], dtype=np.float64)
        weighted_bits = float(np.sum(nlls * lengths_f) / np.sum(lengths_f))
        assert abs(weighted_bits - float(split_ev["bits_per_res"])) < 1e-11


def test_max_train_seq_id_diamond_substring_and_sw_fallback(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    train_seqs = [
        "".join(AA20[int(x)] for x in rng.integers(0, 20, size=120))
        for _ in range(12)
    ]
    store = PackedSequenceStore.from_sequences(train_seqs)

    exact_copy = train_seqs[0]
    short_sub = train_seqs[1][20:65]  # 45-aa exact substring
    mutated_75 = list(train_seqs[2])
    for pos in range(0, 30):  # mutate 30/120 = 25% -> ~75% identity
        mutated_75[pos] = AA20[(AA20.index(mutated_75[pos]) + 1) % 20]
    homolog_seq = "".join(mutated_75)
    unrelated_seq = "".join(AA20[int(x)] for x in rng.integers(0, 20, size=90))

    queries = [exact_copy, short_sub, homolog_seq, unrelated_seq]

    # 1. Run with default DIAMOND resolution (+ SW/substring fallback)
    hits = compute_max_train_seq_id(queries, store, cache_dir=tmp_path / "dm_cache", threads=2)
    assert hits[0]["max_train_seq_id"] == pytest.approx(1.0, abs=1e-6)
    assert hits[1]["max_train_seq_id"] == pytest.approx(1.0, abs=1e-6)
    assert 0.65 <= hits[2]["max_train_seq_id"] <= 0.85
    assert hits[3]["max_train_seq_id"] == 0.0

    # 2. Pure substring + BLOSUM62 Smith-Waterman fallback (when diamond_bin is absent on compact test corpus)
    hits_sw = _check_pure_sw = compute_max_train_seq_id(
        queries,
        store,
        cache_dir=tmp_path / "sw_only",
        diamond_bin=None,
        short_seq_sw_max_len=200,
    )
    assert hits_sw[0]["max_train_seq_id"] == pytest.approx(1.0)
    assert hits_sw[3]["max_train_seq_id"] == 0.0

    summary = summarize_train_similarity([h["max_train_seq_id"] for h in hits])
    assert summary["n"] == 4
    assert summary["high_sim_ge_0p90_rate"] == pytest.approx(0.50)
    assert summary["high_sim_ge_0p50_rate"] == pytest.approx(0.75)
    assert summary["novelty_lt_0p20_rate"] == pytest.approx(0.25)


def test_af3_staging_normalization_and_end_to_end_generation_cli(tmp_path: Path) -> None:
    # Verify 0..1 vs 0..100 normalization and strict failure on invalid confidences
    np.testing.assert_allclose(normalize_plddt_to_100([0.82, 0.75]), [82.0, 75.0])
    np.testing.assert_allclose(normalize_plddt_to_100([82.0, 75.0]), [82.0, 75.0])
    with pytest.raises(ValueError):
        normalize_plddt_to_100([-5.0, 80.0])
    with pytest.raises(ValueError):
        normalize_plddt_to_100([float("nan")])

    # Build a synthetic Stage-2 bundle + 2 checkpoints (calibrated E=2 vs miscalibrated E=80)
    bundle_dir = tmp_path / "bundle"
    splits_dir = bundle_dir / "splits"
    rng = np.random.default_rng(77)
    train_records = [
        AnnotatedSequence(
            seq_id=f"tr_{i}",
            sequence="".join(AA20[int(x)] for x in rng.integers(0, 20, size=int(rng.integers(64, 96)))),
            cath_h=f"1.10.10.{i % 8 + 1}",
            cath_t="1.10.10",
        )
        for i in range(24)
    ]
    tr_info = save_packed_split_npz(splits_dir / "train_M64.npz", train_records)
    (bundle_dir / "bundle_manifest.json").write_text(
        json.dumps({"arms": {"M64": {"arm_id": "M64", "realized_families": 64, "train": tr_info}}}),
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "exp" / "checkpoints"
    runs_dir = tmp_path / "exp" / "runs"
    runs_dir.mkdir(parents=True)
    ck1 = _save_tiny_checkpoint(ckpt_dir / "run_ar_e2.pt", run_id="run_ar", arm_id="M64", objective="ar", epoch=2)
    ck2 = _save_tiny_checkpoint(
        ckpt_dir / "run_mlm_e80.pt", run_id="run_mlm", arm_id="M64", objective="mlm_15", epoch=80
    )

    for rid, ep, dcal in (("run_ar", 2, 0.05), ("run_mlm", 80, 0.85)):
        (runs_dir / f"{rid}.json").write_text(
            json.dumps(
                {
                    "schema": RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": rid,
                    "milestones": [{"epoch": ep, "three_tier_bits": {"native": {"Delta_cal": dcal}}}],
                }
            ),
            encoding="utf-8",
        )

    out_dir = tmp_path / "gen_out"
    rc = gen_cli_main(
        [
            "--checkpoint",
            str(ck1),
            "--checkpoint",
            str(ck2),
            "--bundle-dir",
            str(bundle_dir),
            "--out-dir",
            str(out_dir),
            "--stage",
            "sample_and_similarity",
            "--n-samples",
            "6",
            "--min-len",
            "64",
            "--max-len",
            "96",
            "--unmask-steps",
            "8",
            "--include-mlm-gibbs-diagnostic",
            "--gibbs-steps",
            "4",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    staged = sorted((out_dir / "af3" / "af3_inputs_rank00_of_01").glob("*.json"))
    assert len(staged) == 18  # 6 AR + 6 MLM primary + 6 MLM gibbs4
    # Verify XLA bucket/length sorting and AF3 JSON contract
    lengths_in_order = []
    staged_names: list[str] = []
    for jf in staged:
        jdoc = json.loads(jf.read_text(encoding="utf-8"))
        assert jdoc["dialect"] == "alphafold3" and jdoc["version"] == 1
        prot = jdoc["sequences"][0]["protein"]
        assert prot["unpairedMsa"] == "" and prot["pairedMsa"] == "" and prot["templates"] == []
        lengths_in_order.append(len(prot["sequence"]))
        staged_names.append(str(jdoc["name"]))
        is_cal = "run_ar" in jdoc["name"]
        _write_mock_af3_prediction(
            out_dir / "af3" / "af3_raw_outputs",
            jdoc["name"],
            prot["sequence"],
            plddt_val=(82.0 if is_cal else 52.0),
            ptm_val=(0.72 if is_cal else 0.31),
            scale_0_to_1=not is_cal,
        )
    assert lengths_in_order == sorted(lengths_in_order)

    # Aggregate harvested AF3 outputs and verify resume skips all 18 already-scored sequences
    rc_agg = gen_cli_main(["--out-dir", str(out_dir), "--stage", "aggregate", "--device", "cpu"])
    assert rc_agg == 0
    assert list((out_dir / "af3" / "af3_inputs_rank00_of_01").glob("*.json")) == []
    re_stage = stage_af3_single_chain_inputs(
        [{"seq_id": nm, "sequence": "ACDEFGHIKLMNPQRSTVWY" * 4} for nm in staged_names[:2]],
        staging_dir=tmp_path / "restage",
        af3_output_dir=out_dir / "af3" / "af3_raw_outputs",
    )
    assert re_stage["n_pending_global"] == 0

    summary = json.loads((out_dir / "generation_eval_summary.json").read_text(encoding="utf-8"))
    assert summary["n_primary_checkpoints"] == 2
    assert summary["n_checkpoint_modes"] == 3
    assert summary["by_calibration_regime"]["Delta_cal_le_0p25"]["structural_confidence_pass_rate"] == pytest.approx(1.0)
    assert summary["by_calibration_regime"]["Delta_cal_gt_0p25"]["structural_confidence_pass_rate"] == pytest.approx(0.0)

    cmd = build_af3_command(
        AF3RunnerConfig(jax_compilation_cache_dir="/tmp/xla_cache", num_diffusion_samples=1),
        input_dir=Path("/tmp/in"),
        output_dir=Path("/tmp/out"),
    )
    assert "--norun_data_pipeline" in cmd


# --------------------------------------------------------------------------- #
# 2. Module 2 Tests: GEMME <1e-12 Exactness, Refusals, FWL & Memory Trap CLI
# --------------------------------------------------------------------------- #


def _build_synthetic_family_assets(root: Path, domain: str = "DOM1") -> tuple[Path, Path, Path, str]:
    wt = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"  # L = 40
    length = len(wt)
    rng = np.random.default_rng(314)
    h = rng.normal(0.0, 0.5, size=(length, 20)).astype(np.float32)
    # Encourage WT residues in h and profile_freq
    for i, ch in enumerate(wt):
        h[i, AA20.index(ch)] += 2.0
    pairs = rng.normal(0.0, 0.1, size=(length * (length - 1) // 2, 20, 20)).astype(np.float32)
    freq = np.full((length, 20), 0.02, dtype=np.float32)
    for i, ch in enumerate(wt):
        freq[i, AA20.index(ch)] = 0.62
    weight = np.full(length, 50.0, dtype=np.float32)

    f_dir = root / "data/pairwise_assets/family_references_jointh_20261013"
    save_family_model(
        f_dir,
        domain,
        wildtype=wt,
        h=h,
        pairs=pairs,
        profile_freq=freq,
        profile_column_weight=weight,
        qualified=True,
        qualification_failures=[],
        extra={},
    )

    msa_dir = root / "data/pairwise_assets/same12_provenance_20260924/msa"
    msa_dir.mkdir(parents=True, exist_ok=True)
    homologs = [wt]
    for k in range(6):
        chars = list(wt)
        chars[k] = AA20[(AA20.index(chars[k]) + 1) % 20]
        chars[k + 10] = AA20[(AA20.index(chars[k + 10]) + 2) % 20]
        homologs.append("".join(chars))
    (msa_dir / f"{domain}.pdb.fasta").write_text(
        "".join(f">h{i}\n{s}\n" for i, s in enumerate(homologs)),
        encoding="utf-8",
    )

    # Synthetic GEMME work directory matching official GEMME files
    g_work = root / f"results/extensions/explicit_statistics_pairwise_20261109/gemme/{domain}.pdb/h1/attempt1/repeat1/work"
    g_work.mkdir(parents=True, exist_ok=True)
    (g_work / "focus.fasta").write_text(f">focus\n{wt}\n", encoding="utf-8")
    (g_work / "alignment.fasta").write_text(
        "".join(f">h{i}\n{s}\n" for i, s in enumerate(homologs)),
        encoding="utf-8",
    )
    jet_lines = ["AA pos chain pc tr freq trace"]
    for i in range(1, length + 1):
        jet_lines.append(f"ALA {i} A 0.5 0.5 1.0 0.50")
    (g_work / "focus_jet.res").write_text("\n".join(jet_lines) + "\n", encoding="utf-8")
    epi_lines = [" ".join(f'"V{i}"' for i in range(1, length + 1))]
    for ch in AA20.lower():
        vals = ["0" if wt[j].lower() == ch else "0.25" for j in range(length)]
        epi_lines.append(f'"{ch}" ' + " ".join(vals))
    (g_work / "focus_pred_evolEpi.txt").write_text("\n".join(epi_lines) + "\n", encoding="utf-8")

    return f_dir, msa_dir, g_work.parents[3], wt


def test_gemme_exact_reproduction_on_frozen_1e0l_if_present() -> None:
    real_gemme = Path(
        "/Data/lzp/plm-capability-boundaries/results/extensions/explicit_statistics_pairwise_20261109/gemme/1E0L.pdb"
    )
    if not real_gemme.is_dir():
        pytest.skip("Frozen 1E0L GEMME directory not mounted in this environment")
    rep1 = next(real_gemme.glob("*/attempt1/repeat1"))
    wt, mat = load_gemme_combined_matrix_from_work_dir(rep1 / "work")
    assert len(wt) == 37 and mat.shape == (37, 20)
    with (rep1 / "gemme_scores.tsv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            pred = sum(
                float(mat[int(tok[1:-1]) - 1, AA20.index(tok[-1].upper())])
                for tok in row["gemme_mutant"].split(",")
            )
            assert abs(pred - float(row["gemme_score"])) < 1e-12


def test_memory_trap_refusals_partial_spearman_and_end_to_end_cli(tmp_path: Path) -> None:
    assets_root = tmp_path / "repo_assets"
    f_dir, _m_dir, g_dir, wt = _build_synthetic_family_assets(assets_root, domain="DOM1")
    fmodel = load_family_model("DOM1", directory=f_dir)
    _, gmat, n_rep = load_domain_gemme_matrix(g_dir, expected_wt=wt)
    scorer = FamilyStatisticalScorer(
        domain="DOM1",
        family_model=fmodel,
        gemme_matrix=gmat,
        gemme_n_repeats=n_rep,
        msa_sequences=(wt,),
    )

    # Explicit negative-path refusal tests (NEVER silent zeros!)
    refused_len = scorer.score_sequence(wt[:-3])
    assert refused_len["aligned"] is False and refused_len["potts_score"] is None
    refused_char = scorer.score_sequence("X" + wt[1:])
    assert refused_char["aligned"] is False and refused_char["gemme_score"] is None

    wt_scored = scorer.score_sequence(wt)
    assert wt_scored["aligned"] is True
    assert wt_scored["gemme_score"] == pytest.approx(0.0, abs=1e-12)
    assert wt_scored["homology_stratum"] == "ge_0p70"
    assert classify_homology_stratum(0.70) == "ge_0p70"
    assert classify_homology_stratum(0.50) == "0p30_to_0p70"
    assert classify_homology_stratum(0.25) == "0p20_to_0p30"
    assert classify_homology_stratum(0.19) == "lt_0p20"

    # Verify FWL partial Spearman removes confounder cleanly
    rng = np.random.default_rng(99)
    z_conf = rng.normal(0.0, 1.0, size=80)
    x_conf = 2.0 * z_conf + rng.normal(0.0, 0.2, size=80)
    y_conf = 2.0 * z_conf + rng.normal(0.0, 0.2, size=80)
    fwl_null = partial_spearman_fwl(x_conf, y_conf, z_conf)
    assert fwl_null["status"] == "measured" and abs(float(fwl_null["rho"])) < 0.25

    # End-to-end CLI across AR and MDM controlled checkpoints populating all 4 homology strata
    ck_ar = _save_tiny_checkpoint(
        tmp_path / "ckpts" / "s2_ar_0p5m_e10.pt",
        run_id="s2_ar",
        arm_id="M64",
        objective="ar",
        epoch=10,
    )
    ck_mdm = _save_tiny_checkpoint(
        tmp_path / "ckpts" / "s2_mdm_0p5m_e10.pt",
        run_id="s2_mdm",
        arm_id="M64",
        objective="oa_uniform",
        epoch=10,
        seed=5678,
    )
    out_trap = tmp_path / "trap_out"
    rc = trap_cli_main(
        [
            "--assets-root",
            str(assets_root),
            "--out-dir",
            str(out_trap),
            "--checkpoint",
            str(ck_ar),
            "--checkpoint",
            str(ck_mdm),
            "--skip-exp42-pools",
            "--domains",
            "DOM1",
            "--n-per-stratum-target",
            "8",
            "--keep-fractions",
            "0.85,0.55,0.25,0.0",
            "--identity-reference",
            "wt",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    # Populate mock AF3 + ESMFold2 confidences and re-run pipeline on resume to test full three-way join
    cand_pre = out_trap / "candidates_pre_af3.jsonl"
    pre_rows = [json.loads(line) for line in cand_pre.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(pre_rows) >= 64
    updated_pre = []
    for idx_r, r in enumerate(pre_rows):
        plddt = 55.0 + 35.0 * float(r["wt_identity"]) + (idx_r % 5)
        ptm = min(0.95, 0.35 + 0.50 * float(r["wt_identity"]))
        r["esmfold2_plddt"] = plddt - 2.0
        r["esmfold2_ptm"] = max(0.1, ptm - 0.03)
        updated_pre.append(r)
        _write_mock_af3_prediction(
            out_trap / "af3" / "af3_raw_outputs",
            r["seq_id"].lower(),
            r["sequence"],
            plddt_val=plddt,
            ptm_val=ptm,
        )
    cand_pre.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in updated_pre), encoding="utf-8")

    rc2 = trap_cli_main(
        [
            "--assets-root",
            str(assets_root),
            "--out-dir",
            str(out_trap),
            "--skip-exp42-pools",
            "--domains",
            "DOM1",
            "--device",
            "cpu",
        ]
    )
    assert rc2 == 0

    summary = json.loads((out_trap / "memory_trap_summary.json").read_text(encoding="utf-8"))
    for s_key in IDENTITY_STRATA_ORDER:
        assert summary["stratum_counts"][s_key] > 0
        st_block = summary["strata"][s_key]
        assert st_block["n_with_af3"] == summary["stratum_counts"][s_key]
        assert "plm_vs_af3_plddt_given_potts_gemme_H_seq" in st_block["partial_spearman"]
        assert "af3_plddt" in st_block["top_1_over_k_selection"]
    conc = summary["overall_af3_vs_esmfold2_concordance"]
    assert conc["status"] == "measured"
    assert conc["plddt"]["spearman_rho"] > 0.95


@pytest.mark.parametrize(
    "script_rel",
    [
        "scripts/capability/supply_demand/run_controlled_generation_eval.py",
        "scripts/capability/supply_demand/run_memory_trap_eval.py",
    ],
)
def test_cli_help_exits_zero(script_rel: str) -> None:
    """Verify CLI --help runs cleanly via subprocess without argparse formatting errors."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_rel), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout
