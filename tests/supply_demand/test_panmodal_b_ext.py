"""Unit tests for Pan-Modal External Supply B_ext(Z) evaluator, panels, and CLI."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.open_model_audit.cohort import Paired3DRecord, seq_sha256  # noqa: E402
from src.capability.open_model_audit.metrics import AA20, H0_BITS  # noqa: E402
from src.capability.supply_demand.panmodal_b_ext import (  # noqa: E402
    PANMODAL_REPORT_SCHEMA,
    PANMODAL_SUMMARY_SCHEMA,
    PRIME_690M_ARCHITECTURAL_NOTE,
    GenericPrefixTagCausalBExtEvaluator,
    MSARecord,
    MSATransformerBExtEvaluator,
    MultiSeqCausalBExtEvaluator,
    TagConditionRecord,
    assign_neff_stratum,
    assign_thermal_regime,
    build_mismatched_msa_controls,
    build_prime_690m_architectural_row,
    build_shuffled_3d_panel,
    build_unified_panmodal_summary,
    compute_msa_neff,
    compute_panmodal_b_ext_contrast,
    evaluate_msa_b_ext_panel,
    evaluate_tag_b_ext_panel,
    extract_ec_tag_panel,
    load_tag_b_ext_evaluator,
    parse_a3m_or_fasta_msa,
    render_panmodal_markdown_table,
    subsample_msa_to_neff_bin,
    summarize_scored_sequences,
    write_panmodal_report,
)
from src.capability.supply_demand.spec import FORBIDDEN_INFRA_RE  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. Exact N_eff & MSA Parsing / Subsampling / Mismatched Control Tests
# --------------------------------------------------------------------------- #


def test_compute_msa_neff_exact_invariants() -> None:
    q = "ACDEFGHIKLMNPQRSTVWY"
    assert compute_msa_neff([q]) == pytest.approx(1.0)
    # 5 identical copies -> 5 * (1/5) = 1.0
    assert compute_msa_neff([q] * 5) == pytest.approx(1.0)

    # 3 orthogonal clusters: 3 copies of cluster A, 2 copies of cluster B, 1 copy of cluster C -> N_eff = 3.0
    c_a = "A" * 20
    c_b = "C" * 20
    c_c = "D" * 20
    rows = [c_a, c_a, c_a, c_b, c_b, c_c]
    assert compute_msa_neff(rows, identity_threshold=0.80) == pytest.approx(3.0)
    assert assign_neff_stratum(1.0) == "neff_1_query_only"
    assert assign_neff_stratum(1.5) == "neff_1_to_2"
    assert assign_neff_stratum(4.2) == "neff_2_to_8"
    assert assign_neff_stratum(16.0) == "neff_8_to_32"
    assert assign_neff_stratum(64.0) == "neff_32_to_128"
    assert assign_neff_stratum(200.0) == "neff_ge_128"


def test_parse_a3m_strips_lowercase_insertions(tmp_path: Path) -> None:
    a3m = tmp_path / "query.a3m"
    a3m.write_text(
        ">query\nACDEFGHIKL\n>hom1\nACdeDEF--IKL\n>hom2\nACDEFGHIKX\n",
        encoding="utf-8",
    )
    q, al, rw = parse_a3m_or_fasta_msa(a3m)
    assert q == "ACDEFGHIKL"
    assert len(al) == 2
    assert al[0] == "ACDEF--IKL"
    assert al[1] == "ACDEFGHIK-"
    assert all(len(r) == len(q) for r in al)
    assert rw[0] == "ACDEDEFIKL"
    assert rw[1] == "ACDEFGHIK"


def test_subsample_msa_neff_ladder_and_mismatched_controls() -> None:
    rng = np.random.default_rng(42)
    q = "".join(AA20[i] for i in rng.integers(0, 20, size=30))
    # Build 20 diverse homologs (<80% pairwise identity) so N_eff == 21.0
    homologs = ["".join(AA20[i] for i in rng.integers(0, 20, size=30)) for _ in range(20)]
    sub_2_8 = subsample_msa_to_neff_bin(q, homologs, homologs, target_lo=2.0, target_hi=8.0, seed=123)
    assert sub_2_8 is not None
    al_s, rw_s, neff_s = sub_2_8
    assert 2.0 <= neff_s < 8.0
    assert len(al_s) == len(rw_s)

    sub_8_32 = subsample_msa_to_neff_bin(q, homologs, homologs, target_lo=8.0, target_hi=32.0, seed=123)
    assert sub_8_32 is not None
    assert 8.0 <= sub_8_32[2] < 32.0

    # Too shallow for [32, 128) -> must return None (never fake!)
    assert subsample_msa_to_neff_bin(q, homologs, homologs, target_lo=32.0, target_hi=128.0, seed=123) is None

    rec1 = MSARecord("q1", q, tuple(homologs[:4]), tuple(homologs[:4]), 5.0, "neff_2_to_8", cath_t="1.10.10")
    q2 = "".join(AA20[i] for i in rng.integers(0, 20, size=40))
    h2 = ["".join(AA20[i] for i in rng.integers(0, 20, size=40)) for _ in range(5)]
    rec2 = MSARecord("q2", q2, tuple(h2), tuple(h2), 6.0, "neff_2_to_8", cath_t="2.40.50")

    controls = build_mismatched_msa_controls([rec1, rec2], seed=7)
    assert all(len(r) == len(rec1.sequence) for r in controls["q1"][0])
    assert all(len(r) == len(rec2.sequence) for r in controls["q2"][0])
    # Cross-family swap: q1 gets q2's raw homologs and vice versa
    assert controls["q1"][1] == list(rec2.homologs_raw)
    assert controls["q2"][1] == list(rec1.homologs_raw)


# --------------------------------------------------------------------------- #
# 2. Strict 20-AA Protocol, Eq. (3b) Calibration & Zero Proxy-Fill Invariants
# --------------------------------------------------------------------------- #


def test_b_ext_contrast_identity_and_null_calibration_preservation() -> None:
    # When calibration logits are omitted, calibrated metrics MUST remain None (never proxy-filled!).
    cond_uncal = summarize_scored_sequences([2.0, 2.4], [50, 50], logits_20=None, targets_20=None)
    emp_uncal = summarize_scored_sequences([3.5, 3.7], [50, 50], logits_20=None, targets_20=None)
    shuf_uncal = summarize_scored_sequences([3.2, 3.4], [50, 50], logits_20=None, targets_20=None)
    assert cond_uncal["calibrated_bits_per_res"] is None
    assert cond_uncal["delta_cal_bits"] is None

    c = compute_panmodal_b_ext_contrast(cond_uncal, empty=emp_uncal, shuffled=shuf_uncal)
    assert c["b_ext_vs_empty_raw_bits_per_res"] == pytest.approx(1.4)
    assert c["b_ext_vs_shuffled_raw_bits_per_res"] == pytest.approx(1.1)
    assert c["prior_shift_raw_bits_per_res"] == pytest.approx(0.3)
    assert c["b_ext_vs_empty_raw_bits_per_res"] == pytest.approx(
        c["b_ext_vs_shuffled_raw_bits_per_res"] + c["prior_shift_raw_bits_per_res"]
    )
    assert c["b_ext_vs_empty_cal_bits_per_res"] is None
    assert c["b_ext_vs_shuffled_cal_bits_per_res"] is None
    assert c["Delta_cal_cond_bits"] is None

    # Uniform 20-AA logits -> exact H0_BITS = log2(20) and Delta_cal == 0.0
    z_unif = np.zeros((100, 20), dtype=np.float32)
    y_unif = np.arange(100, dtype=np.int64) % 20
    s_unif = summarize_scored_sequences([H0_BITS, H0_BITS], [50, 50], logits_20=z_unif, targets_20=y_unif)
    assert s_unif["calibrated_bits_per_res"] == pytest.approx(H0_BITS, abs=1e-5)
    assert s_unif["delta_cal_bits"] == pytest.approx(0.0, abs=1e-5)


# --------------------------------------------------------------------------- #
# 3. Synthetic End-to-End MSA & Tag Evaluators (Verifying Conditioning Signal)
# --------------------------------------------------------------------------- #


class _TinyCausalModel(nn.Module):
    """Toy causal LM whose AA20 logits sharpen when context matches query tokens."""

    def __init__(self, vocab_size: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 8)
        self.proj = nn.Linear(8, vocab_size)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        del use_cache
        b, t = input_ids.shape
        # Produce deterministic logits biased by sequence length + token history, plus huge non-AA20 junk at idx 25
        logits = self.proj(self.emb(input_ids))
        logits[:, :, 25] = 50.0  # non-AA20 decoy that strict AA20 renormalization MUST ignore!
        return logits


class _TinyMsaAdapter:
    """Minimal adapter matching MsaTransformerAdapter interface for unit tests."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.dtype = "float32"
        self.backend = "synthetic_unit_test"
        self.cls_id = 0
        self.gap_id = 1
        self.mask_id = 2
        self.aa_to_id = {aa: idx + 4 for idx, aa in enumerate(AA20)}
        self.model = _TinyCausalModel(vocab_size=32)

    def _encode_msa(self, rows: list[str]) -> torch.Tensor:
        seq_len = len(rows[0])
        mat = np.full((len(rows), seq_len + 1), self.gap_id, dtype=np.int64)
        mat[:, 0] = self.cls_id
        for r_i, row in enumerate(rows):
            for c_i, ch in enumerate(row):
                mat[r_i, c_i + 1] = self.aa_to_id.get(ch, self.gap_id)
        return torch.as_tensor(mat, dtype=torch.long).unsqueeze(0)

    def _forward_msa_logits(self, tokens_3d: torch.Tensor) -> torch.Tensor:
        # Column-consensus logits from homolog rows 1..D-1 -> strictly lower CE when true homologs present!
        b, d, t = tokens_3d.shape
        logits = torch.zeros((b, d, t, 32), dtype=torch.float32)
        logits[:, :, :, 28] = 99.0  # huge non-AA20 junk token to verify AA20 renormalization!
        if d > 1:
            for pos in range(1, t):
                hom_toks = tokens_3d[:, 1:, pos]  # (B, D-1)
                for aa_id in self.aa_to_id.values():
                    frac = (hom_toks == aa_id).float().mean(dim=1)
                    logits[:, 0, pos, aa_id] = 3.0 * frac
        return logits


def test_msa_transformer_and_multiseq_causal_end_to_end() -> None:
    rng = np.random.default_rng(101)
    q1 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
    q2 = "WYVTSRQPNMLKIHGFEDCAWYVTSRQPNM"
    # Build diverse homologs with ~50% identity to query so N_eff >= 8 while strongly informative
    def _mutate(seq: str, keep_prob: float) -> str:
        chars = []
        for ch in seq:
            if rng.random() < keep_prob:
                chars.append(ch)
            else:
                chars.append(AA20[int(rng.integers(0, 20))])
        return "".join(chars)

    h1 = tuple(_mutate(q1, 0.55) for _ in range(12))
    h2 = tuple(_mutate(q2, 0.55) for _ in range(12))
    recs = [
        MSARecord("q1", q1, h1, h1, compute_msa_neff([q1, *h1]), assign_neff_stratum(compute_msa_neff([q1, *h1])), cath_t="1.1.1"),
        MSARecord("q2", q2, h2, h2, compute_msa_neff([q2, *h2]), assign_neff_stratum(compute_msa_neff([q2, *h2])), cath_t="2.2.2"),
    ]

    # 1. MSA Transformer evaluator
    msa_ev = MSATransformerBExtEvaluator(_TinyMsaAdapter(), n_mlm15_draws=4, max_msa_depth=16, batch_size=4)
    msa_rep = evaluate_msa_b_ext_panel(msa_ev, recs, eval_seed=20261129)
    nat_all = msa_rep["natural_neff_strata"]["overall_all"]
    # True homolog consensus lowers entropy relative to both empty (H0) and mismatched homologs!
    assert nat_all["H_empty_raw_bits_per_res"] == pytest.approx(H0_BITS, abs=1e-4)
    assert nat_all["b_ext_vs_empty_raw_bits_per_res"] > 0.2
    assert nat_all["b_ext_vs_shuffled_raw_bits_per_res"] > 0.2
    assert nat_all["b_ext_vs_empty_cal_bits_per_res"] is not None
    assert "neff_2_to_8" in msa_rep["controlled_neff_ladder"]
    assert msa_rep["controlled_neff_ladder"]["neff_2_to_8"]["n_sequences"] == 2

    # 2. Multi-seq causal evaluator
    toy = _TinyCausalModel(vocab_size=32)
    causal_ev = MultiSeqCausalBExtEvaluator(
        model_id="dayhoff-3b-msa",
        model=toy,
        aa20_ids=list(range(4, 24)),
        bos_prefix_ids=[1],
        separator_ids=[2],
        budget_tokens=256,
        device="cpu",
        dtype="float32",
    )
    causal_rep = evaluate_msa_b_ext_panel(causal_ev, recs, eval_seed=20261129)
    c_nat = causal_rep["natural_neff_strata"]["overall_all"]
    assert math.isfinite(c_nat["H_cond_raw_bits_per_res"])
    assert math.isfinite(c_nat["H_cond_cal_bits_per_res"])
    assert c_nat["Delta_cal_cond_bits"] >= 0.0
    # Strict AA20 renormalization must ignore decoy logit=50.0 at token 25, so H <= 20 bits (not ~72 bits!)
    assert c_nat["H_cond_raw_bits_per_res"] < 12.0


def test_tag_evaluator_and_prime_690m_architectural_guard(tmp_path: Path) -> None:
    # 1. Prime-690M must fail fast in load_tag_b_ext_evaluator with the explicit architectural note
    with pytest.raises(ValueError, match="regression output head"):
        load_tag_b_ext_evaluator("prime-690m")

    # 2. Thermal regime mapping & EC extraction
    assert assign_thermal_regime(12.0) == "psychrophilic"
    assert assign_thermal_regime(37.0) == "mesophilic"
    assert assign_thermal_regime(60.0) == "thermophilic"
    assert assign_thermal_regime(85.0) == "hyperthermophilic"

    ec_fa = tmp_path / "ec.fasta"
    seq_a = "ACDEFGHIKLMNPQRSTVWY" * 3
    seq_b = "WYVTSRQPNMLKIHGFEDCA" * 3
    ec_fa.write_text(f">P00001|1.1.1.1\n1.1.1.1<sep><start>{seq_a}<end>\n>P00002|2.7.1.1\n2.7.1.1<sep><start>{seq_b}<end>\n")
    ec_recs = extract_ec_tag_panel(ec_fa, min_len=50, max_len=100, seed=42)
    assert len(ec_recs) == 2
    assert {r.tag_shuffled_value for r in ec_recs} == {"1.1.1.1", "2.7.1.1"}
    assert all(r.tag_value != r.tag_shuffled_value for r in ec_recs)

    # 3. Synthetic prefix-tag causal evaluator
    toy = _TinyCausalModel(vocab_size=32)
    tag_ev = GenericPrefixTagCausalBExtEvaluator(
        model_id="instructprotein",
        modality_subtype="env_topt_tag",
        model=toy,
        tokenizer=None,
        aa20_ids=list(range(4, 24)),
        encode_prefix_fn=lambda rec, mode: [1] if mode == "empty" else ([1, 2] if mode == "true" else [1, 3]),
        max_positions=128,
        device="cpu",
        dtype="float32",
    )
    topt_recs = [
        TagConditionRecord("t1", seq_a, "env_topt_tag", "psychrophilic (10.0 C)", "psychrophilic", "hyperthermophilic (85.0 C)", t_opt_celsius=10.0),
        TagConditionRecord("t2", seq_b, "env_topt_tag", "hyperthermophilic (85.0 C)", "hyperthermophilic", "psychrophilic (10.0 C)", t_opt_celsius=85.0),
    ]
    res = evaluate_tag_b_ext_panel(tag_ev, topt_recs, eval_seed=20261129)
    assert "overall" in res
    assert set(res["by_stratum"].keys()) == {"psychrophilic", "hyperthermophilic"}
    assert res["overall"]["b_ext_vs_empty_cal_bits_per_res"] is not None
    assert res["overall"]["b_ext_vs_shuffled_cal_bits_per_res"] is not None


# --------------------------------------------------------------------------- #
# 4. 3D Shuffled Control, Unified Table Assembly, CLI --help & Infra Hygiene
# --------------------------------------------------------------------------- #


def test_shuffled_3d_panel_and_unified_summary_with_infra_guard(tmp_path: Path) -> None:
    seq1 = "ACDEFGHIKLMNPQRSTVWY" * 3
    seq2 = "WYVTSRQPNMLKIHGFEDCA" * 4
    t3_1 = "DVVVVVLLLLLLCCCCCCAAAAAAWWWWWWYYYYYYFFFFFFGGGGGGHHHHHHIIIIII"
    t3_2 = "V" * 40 + "L" * 40
    recs = [
        Paired3DRecord("p1", "natural_cath_s40", seq1, len(seq1), seq_sha256(seq1), t3_1, "c1", "cath"),
        Paired3DRecord("p2", "de_novo_zero_hit", seq2, len(seq2), seq_sha256(seq2), t3_2, "c2", "denovo"),
    ]
    coords = {
        "c1": np.arange(len(seq1) * 12, dtype=np.float32).reshape(len(seq1), 4, 3),
        "c2": np.arange(len(seq2) * 12, dtype=np.float32).reshape(len(seq2), 4, 3) + 1000.0,
    }
    shuf_recs, shuf_coords = build_shuffled_3d_panel(recs, coords, seed=99)
    assert len(shuf_recs) == 2
    assert sorted(shuf_recs[0].three_di_seq) == sorted(t3_1)
    assert shuf_recs[0].three_di_seq != t3_1
    assert shuf_coords[shuf_recs[0].coords_key].shape == (len(seq1), 4, 3)
    assert shuf_coords[shuf_recs[1].coords_key].shape == (len(seq2), 4, 3)
    # p1 got donor coords from p2 (>= 1000.0)
    assert float(shuf_coords[shuf_recs[0].coords_key].min()) >= 1000.0

    # Write a synthetic MSA report + Tag report and verify unified summary joins them + Prime-690M row
    msa_rep_path = tmp_path / "panmodal_msa_msa_transformer_100m.json"
    write_panmodal_report(
        msa_rep_path,
        {
            "schema_version": PANMODAL_REPORT_SCHEMA,
            "modality": "msa",
            "modality_subtype": "homologous_msa",
            "model": {"model_id": "msa-transformer-100m", "family_kind": "msa_mlm", "primary_readout": "mlm_15"},
            "panel_name": "unseen_homolog",
            "results": {
                "controlled_neff_ladder": {
                    "neff_8_to_32": {
                        "n_sequences": 10,
                        "n_residues": 1500,
                        "H_cond_raw_bits_per_res": 1.8,
                        "H_cond_cal_bits_per_res": 1.79,
                        "Delta_cal_cond_bits": 0.01,
                        "H_empty_raw_bits_per_res": 3.1,
                        "H_empty_cal_bits_per_res": 3.09,
                        "H_shuf_raw_bits_per_res": 3.05,
                        "H_shuf_cal_bits_per_res": 3.04,
                        "b_ext_vs_empty_raw_bits_per_res": 1.3,
                        "b_ext_vs_empty_cal_bits_per_res": 1.3,
                        "b_ext_vs_shuffled_raw_bits_per_res": 1.25,
                        "b_ext_vs_shuffled_cal_bits_per_res": 1.25,
                        "mean_realized_neff": 16.5,
                    }
                }
            },
        },
    )
    summary = build_unified_panmodal_summary(tmp_path)
    assert summary["schema_version"] == PANMODAL_SUMMARY_SCHEMA
    assert summary["architectural_notes"]["prime-690m"] == PRIME_690M_ARCHITECTURAL_NOTE
    prime_rows = [r for r in summary["rows"] if r["model_id"] == "prime-690m"]
    assert len(prime_rows) == 1
    assert prime_rows[0]["modality_role"] == "output_regression_head_only"
    assert prime_rows[0]["b_ext_vs_empty_raw"] == 0.0
    assert prime_rows[0]["Delta_cal_cond"] is None
    assert build_prime_690m_architectural_row()["modality_role"] == "output_regression_head_only"

    md = render_panmodal_markdown_table(summary)
    assert "msa-transformer-100m" in md
    assert "prime-690m" in md
    assert not FORBIDDEN_INFRA_RE.search(json.dumps(summary))
    assert not FORBIDDEN_INFRA_RE.search(md)


def test_cli_help_exits_cleanly() -> None:
    cli = REPO_ROOT / "scripts/capability/supply_demand/run_panmodal_b_ext_audit.py"
    proc = subprocess.run(
        [sys.executable, str(cli), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--msa-models" in proc.stdout
    assert "--tag-models" in proc.stdout
    assert "--struct3d-models" in proc.stdout
    assert "--esm3-non3d-tracks" in proc.stdout
