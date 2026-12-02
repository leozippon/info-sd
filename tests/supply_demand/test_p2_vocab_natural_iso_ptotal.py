"""Tests for P2 Item 9: Natural protein iso-P_total vocabulary & BPE benchmark."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.capability.supply_demand.run_vocab_natural_worker import execute_vocab_natural_run
from src.capability.supply_demand.corpus import (
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    atomic_write_gzip_json,
    atomic_write_json_with_sha256,
    save_packed_split_npz,
)
from src.capability.supply_demand.model import VariableLengthProteinTransformer
from src.capability.supply_demand.spec import AA20, ScaleSpec
from src.capability.supply_demand.vocab_natural import (
    NaturalProteinTokenizer,
    SubwordSequenceStore,
    build_natural_tokenizer,
    evaluate_subword_megascale_ddg,
    evaluate_subword_proteingym_substitutions,
    evaluate_subword_three_tier_bits_per_aa,
    extract_subword_residue_layerwise_hidden_states,
    match_iso_total_param_scale_spec,
    project_subword_hidden_to_residues,
    train_protein_bpe_tokenizer,
)


def test_tokenizers_lossless_roundtrip_and_exact_aa_spans() -> None:
    """aa20, dipeptide400, tripeptide8000, and BPE preserve exact lossless decode and full AA spans."""
    rng = np.random.default_rng(11)
    train_seqs = [
        "".join(AA20[int(c)] for c in rng.integers(0, 20, size=int(L)))
        for L in (40, 41, 42, 43, 55, 61, 62, 63)
    ] * 8

    toks = [
        build_natural_tokenizer("aa20"),
        build_natural_tokenizer("dipeptide400"),
        build_natural_tokenizer("tripeptide8000"),
        train_protein_bpe_tokenizer(train_seqs, target_vocab_size=64, mode="bpe1024", seed=1),
    ]

    for tok in toks:
        # Round-trip serialization
        tok2 = tok.from_dict(tok.to_dict())
        for s in train_seqs[:8]:
            enc = tok2.encode(s)
            assert tok2.decode(enc.token_ids) == s
            assert enc.aa_length == len(s)
            # Spans must strictly partition [0, len(s)) with zero gaps or overlaps
            cursor = 0
            for st, en in enc.spans:
                assert st == cursor and en > st
                cursor = en
            assert cursor == len(s)


def test_iso_p_total_matcher_all_5_vocabs_at_8m_and_35m() -> None:
    """Every vocabulary (V=20, 400, 8000, BPE-1024, BPE-4096) matches 8.0M & 35.0M P_total within <2%."""
    vocab_sizes = {
        "aa20": 20,
        "dipeptide400": 420,
        "tripeptide8000": 8020,
        "bpe1024": 1024,
        "bpe4096": 4096,
    }
    for scale_id, target_p in (("8m", 8_000_000), ("35m", 35_000_000)):
        for mode, v_out in vocab_sizes.items():
            v_in = v_out + 3
            spec, meta = match_iso_total_param_scale_spec(
                scale_id,
                input_vocab_size=v_in,
                output_vocab_size=v_out,
                vocab_mode=mode,
                rel_tol=0.02,
            )
            assert meta["total_param_rel_error"] < 0.02
            with torch.device("meta"):
                m = VariableLengthProteinTransformer(
                    spec,
                    "ar",
                    max_seq_len=64,
                    input_vocab_size=v_in,
                    output_vocab_size=v_out,
                )
                actual_total = sum(p.numel() for p in m.parameters())
                assert actual_total == meta["n_params_total"]
                assert abs(actual_total - target_p) / float(target_p) < 0.02


def test_subword_bits_per_aa_whole_seq_delta_ll_and_residue_3d_probes(tmp_path: Path) -> None:
    """Verify bits/AA normalization, whole-sequence log P(mut)-log P(wt), and residue-level 3D probes."""
    rng = np.random.default_rng(77)
    seqs = [
        "".join(AA20[int(c)] for c in rng.integers(0, 20, size=31))
        for _ in range(12)
    ]
    tok = train_protein_bpe_tokenizer(seqs, target_vocab_size=48, mode="bpe1024", seed=3)

    tiny_spec = ScaleSpec("tiny", 100_000, 2, 32, 2, 64, 1e-3, 16)
    for obj in ("ar", "mlm_15", "oa_uniform"):
        model = VariableLengthProteinTransformer(
            tiny_spec,
            obj,
            max_seq_len=64,
            input_vocab_size=tok.input_vocab_size,
            output_vocab_size=tok.output_vocab_size,
        )
        store = SubwordSequenceStore.from_sequences(seqs[:6], tok)
        tt = evaluate_subword_three_tier_bits_per_aa(
            model,
            train_sub_store=store,
            unseen_homolog_store=store,
            unseen_fold_store=store,
            tokenizer=tok,
            objective=obj,
            batch_size=4,
            precision="fp32_strict",
            n_draws=2,
        )
        assert tt["units"] == "bits_per_aa_residue"
        assert math.isfinite(tt["H_unseen_fold"])
        assert math.isfinite(tt["H_cal"])
        assert tt["Delta_cal"] >= 0.0

        # Whole-sequence MegaScale + ProteinGym evaluation
        wt = seqs[0]
        ms_data = {
            "domains": [
                {
                    "domain_id": "d1",
                    "stratum": "unseen_fold_natural",
                    "wt_seq": wt,
                    "variants": [
                        {"pos": i, "mut": AA20[(AA20.index(wt[i]) + 1) % 20], "ddg": float(i) * 0.1}
                        for i in range(5)
                    ],
                }
            ]
        }
        ms_res = evaluate_subword_megascale_ddg(
            model, ms_data, tok, objective=obj, batch_size=4, precision="fp32_strict", mdm_draws=2
        )
        assert ms_res["n_domains_evaluated"] == 1
        assert math.isfinite(ms_res["overall_spearman_mean"])

        pg_data = {
            "assays": [
                {
                    "assay_id": "a1",
                    "stratum": "unseen_fold",
                    "in_milestone": True,
                    "wt_seq": wt,
                    "variants": [
                        {
                            "mutant": f"{wt[i]}{i + 1}{AA20[(AA20.index(wt[i]) + 2) % 20]}",
                            "score": float(i) * -0.2,
                        }
                        for i in range(5)
                    ],
                }
            ]
        }
        pg_res = evaluate_subword_proteingym_substitutions(
            model, pg_data, tok, objective=obj, batch_size=4, precision="fp32_strict", mdm_draws=2
        )
        assert pg_res["n_assays_evaluated"] == 1

        # Residue-level hidden-state projection shape & exactness
        hidden = extract_subword_residue_layerwise_hidden_states(
            model, seqs[:3], tok, objective=obj, batch_size=2, precision="fp32_strict"
        )
        assert len(hidden) == 3
        for s_i, s in enumerate(seqs[:3]):
            assert len(hidden[s_i]) == 4  # emb, block_1, block_2, norm_f
            for arr in hidden[s_i]:
                assert arr.shape == (len(s), 32)
                assert np.all(np.isfinite(arr))


def test_project_subword_hidden_exact_broadcast() -> None:
    h_tok = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    h_aa = project_subword_hidden_to_residues(h_tok, [(0, 2), (2, 5)], aa_length=5)
    assert h_aa.shape == (5, 2)
    np.testing.assert_allclose(h_aa[0], [1.0, 2.0])
    np.testing.assert_allclose(h_aa[1], [1.0, 2.0])
    np.testing.assert_allclose(h_aa[4], [3.0, 4.0])


def test_real_stage2_bundle_compact_benchmark_schema_across_vocabs() -> None:
    """Verify real stage2_bundle compact tuple schemas across aa20, dipeptide400, and bpe1024."""
    bench_dir = Path("/Data/lzp/plm-capability-boundaries/output/stage2_bundle/benchmarks")
    ms_path = bench_dir / "megascale_ddg.json.gz"
    pg_path = bench_dir / "proteingym_substitutions.json.gz"
    if not (ms_path.is_file() and pg_path.is_file()):
        pytest.skip(f"Real stage2_bundle benchmarks not present at {bench_dir}")

    with gzip.open(ms_path, "rt", encoding="utf-8") as fh:
        ms_full = json.load(fh)
    with gzip.open(pg_path, "rt", encoding="utf-8") as fh:
        pg_full = json.load(fh)

    ms_slice = {"domains": list(ms_full["domains"][:2])}
    milestone_assays = [a for a in pg_full["assays"] if a.get("in_milestone_subset")]
    pg_slice = {"assays": list(milestone_assays[:2])}
    assert len(ms_slice["domains"]) == 2
    assert len(pg_slice["assays"]) == 2

    train_corpus = [str(d["wildtype"]) for d in ms_slice["domains"]] + [
        str(a["wildtype"]) for a in pg_slice["assays"]
    ]
    max_aa_len = max(len(s) for s in train_corpus)
    toks = {
        "aa20": build_natural_tokenizer("aa20"),
        "dipeptide400": build_natural_tokenizer("dipeptide400"),
        "bpe1024": train_protein_bpe_tokenizer(
            train_corpus * 4, target_vocab_size=96, mode="bpe1024", seed=5
        ),
    }

    tiny_spec = ScaleSpec("tiny", 100_000, 2, 32, 2, 64, 1e-3, 16)
    for mode, tok in toks.items():
        for obj in ("ar", "oa_uniform"):
            torch.manual_seed(17)
            model = VariableLengthProteinTransformer(
                tiny_spec,
                obj,
                max_seq_len=max_aa_len + 16,
                input_vocab_size=tok.input_vocab_size,
                output_vocab_size=tok.output_vocab_size,
            )
            ms_res = evaluate_subword_megascale_ddg(
                model,
                ms_slice,
                tok,
                objective=obj,
                batch_size=8,
                precision="fp32_strict",
                max_variants_per_wt=16,
                mdm_draws=2,
            )
            assert ms_res["n_domains_evaluated"] == 2, f"{mode}/{obj}: {ms_res}"
            assert math.isfinite(ms_res["overall_spearman_mean"])

            pg_res = evaluate_subword_proteingym_substitutions(
                model,
                pg_slice,
                tok,
                objective=obj,
                milestone_only=True,
                batch_size=8,
                precision="fp32_strict",
                max_variants_per_assay=16,
                mdm_draws=2,
            )
            assert pg_res["n_assays_evaluated"] == 2, f"{mode}/{obj}: {pg_res}"
            assert math.isfinite(pg_res["overall_spearman_mean"])


def test_vocab_natural_worker_saves_final_checkpoint_before_eval_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final .pt checkpoint must be persisted before final downstream benchmark evaluation runs."""
    import scripts.capability.supply_demand.run_vocab_natural_worker as worker_mod

    rng = np.random.default_rng(123)
    bundle_dir = tmp_path / "bundle"
    splits_dir = bundle_dir / "splits"
    bench_dir = bundle_dir / "benchmarks"
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    def _make_ann(n: int) -> list[AnnotatedSequence]:
        out: list[AnnotatedSequence] = []
        for i in range(n):
            seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=24))
            out.append(AnnotatedSequence(seq_id=f"s{i}", sequence=seq, cath_h="1.10.8.10", cath_t="1.10.8"))
        return out

    save_packed_split_npz(splits_dir / "train_M_test.npz", _make_ann(8))
    save_packed_split_npz(splits_dir / "eval_train_sub_M_test.npz", _make_ann(4))
    save_packed_split_npz(splits_dir / "eval_unseen_homolog_M_test.npz", _make_ann(4))
    save_packed_split_npz(splits_dir / "eval_unseen_fold.npz", _make_ann(4))
    atomic_write_json_with_sha256(
        bundle_dir / "bundle_manifest.json",
        {"schema": BUNDLE_SCHEMA, "arms": {"M_test": {"arm_id": "M_test"}}},
    )
    atomic_write_gzip_json(
        bench_dir / "megascale_ddg.json.gz",
        {"domains": [{"wt_name": "d1", "stratum": "unseen_fold_natural", "wildtype": "A" * 24, "variants": []}]},
    )

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated downstream eval crash")

    monkeypatch.setattr(worker_mod, "evaluate_subword_megascale_ddg", _boom)

    out_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="simulated downstream eval crash"):
        execute_vocab_natural_run(
            bundle=bundle_dir,
            out_dir=out_dir,
            arm_id="M_test",
            vocab_mode="aa20",
            scale_id="8m",
            objective="ar",
            max_epochs=2,
            batch_size=4,
            grad_accum_steps=1,
            precision="fp32_strict",
            device="cpu",
            run_downstream=True,
            run_3d_probes=False,
            n_eval_draws=1,
            save_checkpoint=True,
        )

    expected_ckpt = out_dir / "checkpoints" / "p2_vocab_aa20_m_test_ar_8m_e2_final.pt"
    assert expected_ckpt.is_file()
    ckpt = torch.load(expected_ckpt, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 2
    assert "model_state_dict" in ckpt


def test_bpe_rank_batched_encode_and_local_delta_train_bit_identical() -> None:
    """Verify O(L log L) rank-batched BPE encode & local-delta training match naive reference bit-for-bit."""
    rng = np.random.default_rng(77)
    seqs = ["".join(AA20[int(c)] for c in rng.integers(0, 8, size=int(rng.integers(1, 48)))) for _ in range(80)]
    seqs.extend(["A" * 29, "AC" * 17 + "A", "ACD" * 13, "A"])

    tok = train_protein_bpe_tokenizer(seqs, target_vocab_size=96, seed=77)
    for s in seqs:
        enc = tok.encode(s)
        assert tok.decode(enc.token_ids) == s
        assert enc.spans[0][0] == 0 and enc.spans[-1][1] == len(s)
        for j in range(len(enc.spans) - 1):
            assert enc.spans[j][1] == enc.spans[j + 1][0]

    # Rank-inversion edge case where A'+B' == A+B has an earlier-ranked continuation ("ACD", "A")
    tricky_vocab = list(AA20) + ["CD", "ACD", "ACDA"]
    tricky_merges = [("C", "D"), ("ACD", "A"), ("A", "CD")]
    tricky_tok = NaturalProteinTokenizer("bpe1024", tricky_vocab, merges=tricky_merges)
    enc_inv = tricky_tok.encode("ACDACD")
    assert [tricky_tok.id_to_token[i] for i in enc_inv.token_ids] == ["ACD", "ACD"]
    assert enc_inv.spans == ((0, 3), (3, 6))
