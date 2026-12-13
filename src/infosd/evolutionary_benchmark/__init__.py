"""Section 2.4 Explicit Evolutionary Information Benchmark (Profile, Potts PLL, GEMME).

Quantifies explicit per-family evolutionary information demand ``K_cluster`` (``bits/res``,
temperature-calibrated ``Delta h^cal``, ``Delta_cal``, net pairwise gain ``Delta h_pair``,
explicit parameter count ``P``, ``bits/param`` efficiency, and ``Gbit/Tbit`` scaling across ``M``)
on the exact Section 2.1 held-out protein families and zero-shot DMS/MegaScale benchmarks.
"""
from __future__ import annotations

from .alignment import (
    AA20,
    GAP_CODE,
    AlignedFamilyMSA,
    build_query_anchored_msas_diamond,
    compute_sequence_weights_torch,
    decode_packed_sequences,
    extract_cb_contact_mask_from_pdb_gz,
    map_pdb_contacts_to_query,
)
from .models import (
    GEMMEFitResult,
    PottsFitResult,
    ProfileFitResult,
    compute_background_aa_probs,
    cross_validate_profile_alpha,
    evaluate_logits_bits_and_cal,
    fit_gemme_from_msa,
    fit_potts_pll_torch,
    fit_profile_from_msa,
    score_mutations_gemme,
    score_mutations_potts,
    score_mutations_profile,
)

__all__ = [
    "AA20",
    "GAP_CODE",
    "AlignedFamilyMSA",
    "GEMMEFitResult",
    "PottsFitResult",
    "ProfileFitResult",
    "build_query_anchored_msas_diamond",
    "compute_background_aa_probs",
    "compute_sequence_weights_torch",
    "cross_validate_profile_alpha",
    "decode_packed_sequences",
    "evaluate_logits_bits_and_cal",
    "extract_cb_contact_mask_from_pdb_gz",
    "fit_gemme_from_msa",
    "fit_potts_pll_torch",
    "fit_profile_from_msa",
    "map_pdb_contacts_to_query",
    "score_mutations_gemme",
    "score_mutations_potts",
    "score_mutations_profile",
]
