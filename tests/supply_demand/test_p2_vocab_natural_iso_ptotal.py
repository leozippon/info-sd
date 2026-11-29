"""Tests for P2 Item 9: Natural protein iso-P_total vocabulary & BPE benchmark."""
from __future__ import annotations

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
    VOCAB_NATURAL_MODES,
    build_natural_tokenizer,
    evaluate_subword_megascale_ddg,
    evaluate_subword_proteingym_substitutions,
    evaluate_subword_three_tier_bits_per_aa,
    extract_subword_residue_layerwise_hidden_states,
    match_iso_total_param_scale_spec,
    project_subword_hidden_to_residues,
    train_protein_bpe_tokenizer,
    SubwordSequenceStore,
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
