"""Unit tests for Section 2.4 Explicit Evolutionary Information Benchmark (Profile, Potts PLL, GEMME)."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from src.capability.evolutionary_benchmark.alignment import (
    AA20,
    compute_sequence_weights_torch,
    encode_aa_int8,
    extract_cb_contact_mask_from_pdb_gz,
)
from src.capability.evolutionary_benchmark.models import (
    compute_background_aa_probs,
    cross_validate_profile_alpha,
    evaluate_logits_bits_and_cal,
    evaluate_potts_pll_logits,
    fit_gemme_from_msa,
    fit_potts_pll_torch,
    fit_profile_from_msa,
    score_mutations_gemme,
    score_mutations_potts,
    score_mutations_profile,
)
from src.capability.supply_demand.spec import LOG2_20, VOCAB_AA


def _make_coupled_synthetic_msa(
    n_train: int = 240,
    n_test: int = 40,
    length: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Generate a synthetic MSA with strong planted pairwise couplings on pairs (0, 8), (1, 9), (2, 10)."""
    rng = np.random.default_rng(seed)
    contact_mask = np.zeros((length, length), dtype=bool)
    coupled_pairs = [(i, i + 8) for i in range(min(5, max(0, length - 8)))]
    for i, j in coupled_pairs:
        contact_mask[i, j] = True
        contact_mask[j, i] = True

    def _sample(n: int) -> np.ndarray:
        rows = rng.integers(0, VOCAB_AA, size=(n, length), dtype=np.int8)
        # Conserved independent sites 5..7
        for pos, pref in [(5, 0), (6, 3), (7, 9)]:
            keep = rng.random(n) < 0.85
            rows[keep, pos] = pref
        # Strong pairwise couplings: x_j == (x_i + 1) % 4 on coupled pairs (uniform marginals over 0..3!)
        for i, j in coupled_pairs:
            state = rng.integers(0, 4, size=n, dtype=np.int8)
            rows[:, i] = state
            noise = rng.random(n) < 0.05
            rows[:, j] = np.where(noise, rng.integers(0, 4, size=n, dtype=np.int8), (state + 1) % 4)
        return rows

    tr = _sample(n_train)
    te = _sample(n_test)
    te_seqs = ["".join(AA20[c] for c in r) for r in te]
    return tr, te_seqs, contact_mask


def test_profile_cv_and_calibration() -> None:
    tr, te_seqs, _ = _make_coupled_synthetic_msa(n_train=160, n_test=30, length=12, seed=7)
    bg = compute_background_aa_probs(["".join(AA20[c] for c in r) for r in tr])
    assert abs(float(bg.sum()) - 1.0) < 1e-12
    w, neff = compute_sequence_weights_torch(tr, device="cpu")
    assert neff > 0.0 and w.shape == (tr.shape[0],)

    best_alpha, curve = cross_validate_profile_alpha([(tr, w)], bg, seed=7)
    assert best_alpha > 0.0
    assert len(curve) > 0

    pf = fit_profile_from_msa(tr, w, bg, alpha=best_alpha)
    assert pf.n_params == 19 * 12
    assert pf.log_probs.shape == (12, 20)

    ev = evaluate_logits_bits_and_cal(
        [pf.log_probs for _ in te_seqs],
        [encode_aa_int8(s) for s in te_seqs],
    )
    assert ev["H_cal"] <= ev["H_raw"] + 1e-6
    assert ev["H_cal"] < LOG2_20 - 0.5
    assert ev["Delta_cal"] >= 0.0


def test_potts_recovers_planted_couplings_and_contact_sparsity() -> None:
    tr, te_seqs, cmask = _make_coupled_synthetic_msa(n_train=300, n_test=40, length=16, seed=11)
    bg = np.full(VOCAB_AA, 1.0 / VOCAB_AA, dtype=np.float64)
    w = np.ones(tr.shape[0], dtype=np.float64)

    pf = fit_profile_from_msa(tr, w, bg, alpha=0.5)
    potts_full = fit_potts_pll_torch(tr, w, bg, contact_mask=None, lambda_scale=0.05, max_iter=60, device="cpu")
    potts_sparse = fit_potts_pll_torch(tr, w, bg, contact_mask=cmask, lambda_scale=0.05, max_iter=60, device="cpu")

    # Exact parameter counts & contact sparsity mask
    assert potts_full.n_edges == 16 * 15 // 2
    assert potts_full.n_params == 19 * 16 + (16 * 15 // 2) * 361
    assert potts_sparse.n_edges == 5
    assert potts_sparse.n_params == 19 * 16 + 5 * 361
    assert np.allclose(potts_sparse.J[~cmask], 0.0)
    assert np.allclose(potts_full.J, np.transpose(potts_full.J, (1, 0, 3, 2)), atol=1e-6)
    for i in range(16):
        assert np.allclose(potts_full.J[i, i], 0.0)

    tg_list = [encode_aa_int8(s) for s in te_seqs]
    ev_prof = evaluate_logits_bits_and_cal([pf.log_probs for _ in te_seqs], tg_list)
    ev_full = evaluate_logits_bits_and_cal([evaluate_potts_pll_logits(potts_full, s) for s in te_seqs], tg_list)
    ev_sparse = evaluate_logits_bits_and_cal([evaluate_potts_pll_logits(potts_sparse, s) for s in te_seqs], tg_list)

    # Planted pairwise couplings must yield large positive Delta h_pair > 0.3 bits/res!
    dh_pair_full = ev_prof["H_cal"] - ev_full["H_cal"]
    dh_pair_sparse = ev_prof["H_cal"] - ev_sparse["H_cal"]
    assert dh_pair_full > 0.30, f"Expected strong pairwise gain, got {dh_pair_full}"
    assert dh_pair_sparse > 0.35, f"Expected strong contact-sparse gain, got {dh_pair_sparse}"

    # Verify multi-mutant scoring includes cross-coupling term (non-additive!)
    wt = te_seqs[0]
    m1 = f"{wt[0]}1{AA20[(AA20.index(wt[0]) + 1) % 4]}"
    m2 = f"{wt[8]}9{AA20[(AA20.index(wt[8]) + 1) % 4]}"
    s_single = score_mutations_potts(potts_sparse, wt, [m1, m2])
    s_double = score_mutations_potts(potts_sparse, wt, [f"{m1}:{m2}"])
    assert abs(s_double[0] - (s_single[0] + s_single[1])) > 0.1


def test_gemme_trace_simplex_and_mutation_scoring() -> None:
    tr, te_seqs, _ = _make_coupled_synthetic_msa(n_train=120, n_test=25, length=12, seed=19)
    bg = np.full(VOCAB_AA, 1.0 / VOCAB_AA, dtype=np.float64)
    w = np.ones(tr.shape[0], dtype=np.float64)

    gm = fit_gemme_from_msa(tr, w, bg, reference_seq=None)
    assert gm.combined_scores.shape == (12, 20)
    assert gm.trace.shape == (12,)
    assert gm.n_params == 20 * 12
    # Conserved positions 5, 6, 7 should have higher trace than random unconserved positions
    assert float(gm.trace[5:8].mean()) > float(gm.trace[0:3].mean()) * 0.8

    ev = evaluate_logits_bits_and_cal(
        [gm.calibrated_logits for _ in te_seqs],
        [encode_aa_int8(s) for s in te_seqs],
    )
    assert ev["H_cal"] < LOG2_20 - 0.3

    # Mutation away from consensus at conserved site 5 (AA='A') should score negatively
    wt = "AAAAAADAAALA"
    gm_wt = fit_gemme_from_msa(tr, w, bg, reference_seq=wt)
    pf = fit_profile_from_msa(tr, w, bg, alpha=1.0)
    scores_g = score_mutations_gemme(gm_wt, wt, ["A6W", "A6A"])
    scores_p = score_mutations_profile(pf, wt, ["A6W", "A6A"])
    assert scores_g[0] < scores_g[1]
    assert scores_p[0] < scores_p[1]


def test_extract_cb_contact_mask_from_pdb_gz(tmp_path: Path) -> None:
    # Build a synthetic 10-residue PDB where residue 1 (ALA) and residue 8 (ALA) are 5.0 A apart (|1-8|=7 >= 6)
    lines = []
    seq = "AAAAAAAAAA"
    coords = [
        (0.0, 0.0, 0.0),
        (3.8, 0.0, 0.0),
        (7.6, 0.0, 0.0),
        (11.4, 0.0, 0.0),
        (15.2, 0.0, 0.0),
        (15.2, 5.0, 0.0),
        (10.0, 5.0, 0.0),
        (4.0, 3.0, 0.0),  # distance to res 0 is sqrt(16+9) = 5.0 A!
        (20.0, 20.0, 0.0),
        (25.0, 25.0, 0.0),
    ]
    for i, (x, y, z) in enumerate(coords, start=1):
        lines.append(
            f"ATOM  {i:5d}  CB  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C\n"
        )
    pdb_gz = tmp_path / "test.pdb.gz"
    with gzip.open(pdb_gz, "wt", encoding="utf-8") as fh:
        fh.writelines(lines)

    res = extract_cb_contact_mask_from_pdb_gz(pdb_gz, seq, min_seq_sep=6, dist_cutoff_angstrom=8.0)
    assert res is not None
    mask, n_edges, cov = res
    assert cov == pytest.approx(1.0)
    assert mask[0, 7] and mask[7, 0]
    assert not mask[0, 1]  # sequence separation 1 < 6
    assert n_edges >= 1
