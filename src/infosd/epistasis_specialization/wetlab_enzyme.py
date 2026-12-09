"""Wet-Lab Multi-Site Enzyme Activity Combinatorial Optimization & Closed-Loop Workflow.

Implements User Direction 3 — pragmatic wet-lab enzyme engineering specialization evaluation &
closed-loop Round-1 -> Higher-Order (`k = 3..8`) combinatorial design:

  1. Wet-Lab Enzyme Screening Metrics (`evaluate_wetlab_enzyme_screening_metrics`):
     - Strictly signed Spearman rank correlation (`signed_spearman_rho`, NEVER `abs(spearman)`).
     - Microplate screening precision `top_24_hit_rate` & `top_96_hit_rate` (reporting both
       `top10pct_hit_rate` and `beneficial_over_wt_hit_rate`, gracefully returning `None` for
       strict top-k when `N < k` alongside `effective_k = min(N, k)` plate summaries).
     - `ndcg_at_10pct` (`NDCG@10%` on shifted non-negative enzyme activity gains).
     - `compensatory_sign_epistasis_recall`: recall of compensatory / reciprocal sign-epistasis
       multi-mutants (`all(Delta y_i <= 0)` or `sum_i Delta y_i < 0`, yet `y_multi > y_WT` and
       `eps_epi > 0`) that greedy single-site directed evolution misses.

  2. Wet-Lab Round-1 -> Higher-Order Closed-Loop (`run_wetlab_enzyme_round1_to_high_order_workflow`):
     `WT 3D active pocket + homolog MSA (<99% identity) + Round-1 (24 or 96) single/double labels`
     -> Eq. (5) shared-order dual path integral zero-shot prior (`B_ext`)
     -> Eq. (6) monotonic 2-state Boltzmann link `g_theta` + epistatic GP posterior `(mu, sigma, UCB_beta)`
     -> Actionable Top-24 / Top-96 microplate rankings (`A01..D06`, `A01..H12`) with pocket geometry
        summaries and head-to-head evaluation against single-mutant additive baselines.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..panmodal_arena.evaluation import (
    is_near_identical_homolog_tokens,
    unwrap_arena_model,
)
from ..panmodal_arena.spec import (
    AA20,
    AA_TO_ID,
    PAD_AA_ID,
    VOCAB_AA,
    assert_no_forbidden_infra_strings,
)
from ..supply_demand.objectives import encode_aa_sequence
from ..synthetic_pool.evaluation import binary_auroc, spearman_corr
from .protocol import (
    _GH_PROBS,
    _GH_Z_NODES,
    FewShotBoltzmannEpistasisExtrapolator,
    FewShotExtrapolationPrediction,
    ParsedMutantSpec,
    eval_1d_boltzmann_monotonic,
    extract_mutant_hidden_diff_features,
    fit_1d_boltzmann_monotonic,
    parse_mutant_spec,
    score_multimutant_eq5,
    select_patch_ledger_sites,
)

WETLAB_ENZYME_ACTIVITY_PREFIXES: tuple[str, ...] = (
    "TRPB",
    "TRPC",
    "BLAT",
    "TEM1",
    "TEM-1",
    "HIS7",
    "HIS3",
    "PHOT",
    "GFP",
    "D7PM05",
    "Q6WV12",
    "Q8WTC7",
    "CAS9",
    "DHFR",
    "DYR",
    "KKA2",
    "AMIE",
    "BGLA",
    "NUD15",
    "PTEN",
    "MTH3",
    "VKOR1",
    "TPMT",
    "CYP",
    "EST",
    "CAT",
    "LAC",
    "XYL",
    "PETASE",
)


def is_wetlab_enzyme_activity_assay(assay: Mapping[str, Any]) -> bool:
    """Identify ProteinGym / wet-lab enzyme catalytic & functional activity DMS assays.

    Excludes pure proteolysis folding-stability assays (`Tsuboyama_2023`) unless explicitly tagged
    `is_enzyme_activity=True`, while matching `coarse_selection_type == 'Activity'` and canonical
    multi-mutant enzyme systems (`TrpB`, `TEM-1` / `BLAT`, `His3` / `HIS7`, `Phototropin`, etc.).
    """
    explicit = assay.get("is_enzyme_activity")
    if isinstance(explicit, bool):
        return explicit
    cat = str(assay.get("assay_category") or "").strip().lower()
    if cat in ("enzyme", "enzyme_activity", "catalytic_activity"):
        return True

    dms_id = str(assay.get("dms_id") or assay.get("DMS_id") or "").strip()
    dms_upper = dms_id.upper()
    if "TSUBOYAMA_2023" in dms_upper:
        return False

    sel_type = str(assay.get("coarse_selection_type") or "").strip().lower()
    if sel_type == "activity":
        return True

    uniprot_upper = str(assay.get("uniprot_id") or assay.get("UniProt_ID") or "").strip().upper()
    mol_upper = str(assay.get("molecule_name") or "").strip().upper()
    for pfx in WETLAB_ENZYME_ACTIVITY_PREFIXES:
        if dms_upper.startswith(pfx) or uniprot_upper.startswith(pfx):
            return True
    enzyme_keywords = (
        "SYNTHASE",
        "LACTAMASE",
        "DEHYDRATASE",
        "KINASE",
        "REDUCTASE",
        "TRANSFERASE",
        "HYDROLASE",
        "ESTERASE",
        "POLYMERASE",
        "ISOMERASE",
        "DEHYDROGENASE",
        "OXIDASE",
        "LIGASE",
        "PROTEASE",
        "PHOTOTROPIN",
    )
    return any(kw in mol_upper for kw in enzyme_keywords)


def format_canonical_mutant_string(parsed: ParsedMutantSpec) -> str:
    """Format 0-based `ParsedMutantSpec` into canonical 1-based colon-separated string (e.g. `'A12V:G25D'`)."""
    if not parsed.positions:
        return "WT"
    return ":".join(
        f"{AA20[int(w)]}{int(p) + 1}{AA20[int(m)]}"
        for p, w, m in zip(parsed.positions, parsed.wt_aa_ids, parsed.mut_aa_ids)
    )


def format_microplate_well(rank_1based: int, *, plate_size: int) -> str | None:
    """Map 1-based candidate rank onto standard 24-well (`4x6`, `A01..D06`) or 96-well (`8x12`, `A01..H12`) coordinates."""
    r = int(rank_1based)
    if r < 1 or r > int(plate_size):
        return None
    if int(plate_size) == 24:
        n_cols = 6
    elif int(plate_size) == 96:
        n_cols = 12
    else:
        raise ValueError(f"Unsupported plate_size {plate_size}; expected 24 or 96")
    idx0 = r - 1
    row_ch = chr(ord("A") + (idx0 // n_cols))
    col_num = (idx0 % n_cols) + 1
    return f"{row_ch}{col_num:02d}"


def compute_ndcg_at_10pct(
    scores: Sequence[float] | np.ndarray,
    true_activities: Sequence[float] | np.ndarray,
    *,
    frac: float = 0.10,
) -> float:
    """Compute strictly signed `NDCG@10%` on shifted non-negative enzyme activity gains (`y - min(y)`)."""
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)
    yt = np.asarray(true_activities, dtype=np.float64).reshape(-1)
    if sc.size != yt.size:
        raise ValueError(f"scores length {sc.size} != true_activities length {yt.size}")
    n = int(yt.size)
    if n < 2:
        return 0.0
    k = max(1, int(math.ceil(float(frac) * float(n))))
    gains = yt - float(np.min(yt))
    if float(np.max(gains)) <= 1.0e-12:
        return 0.0
    pred_ord = np.argsort(-sc, kind="mergesort")[:k]
    ideal_ord = np.argsort(-gains, kind="mergesort")[:k]
    discounts = np.log2(np.arange(2, k + 2, dtype=np.float64))
    dcg = float(np.sum(gains[pred_ord] / discounts))
    idcg = float(np.sum(gains[ideal_ord] / discounts))
    return float(dcg / idcg) if idcg > 1.0e-12 else 0.0


def _normalize_single_activity_lookup(
    single_mutant_activities: Mapping[Any, float] | None,
    wt_tokens: np.ndarray | None,
) -> dict[tuple[int, int], float]:
    """Normalize single-mutant lookup keys (`(pos0, mut_id)`, `(pos0, 'V')`, or `'A12V'`) into `(pos0, mut_aa_id)`."""
    out: dict[tuple[int, int], float] = {}
    if not single_mutant_activities:
        return out
    for raw_k, raw_y in single_mutant_activities.items():
        yv = float(raw_y)
        if not math.isfinite(yv):
            continue
        if isinstance(raw_k, tuple) and len(raw_k) == 2:
            p0 = int(raw_k[0])
            m_raw = raw_k[1]
            m_id = AA_TO_ID[m_raw.strip().upper()] if isinstance(m_raw, str) else int(m_raw)
            out[(p0, m_id)] = yv
        elif isinstance(raw_k, str) and wt_tokens is not None:
            pm = parse_mutant_spec(raw_k, wt_tokens, strip_unchanged_sites=True)
            if len(pm.positions) == 1:
                out[(pm.positions[0], pm.mut_aa_ids[0])] = yv
        elif wt_tokens is not None:
            pm = parse_mutant_spec(raw_k, wt_tokens, strip_unchanged_sites=True)
            if len(pm.positions) == 1:
                out[(pm.positions[0], pm.mut_aa_ids[0])] = yv
    return out


def _default_compensatory_recall_k(n_variants: int) -> int:
    """Choose a strict wet-lab plate top-K recall budget that never degenerates to `100%` of `N`."""
    n = int(n_variants)
    if n <= 0:
        return 0
    if n >= 240:
        return 96
    if n >= 48:
        return 24
    return max(1, int(math.ceil(0.20 * float(n))))


def evaluate_wetlab_enzyme_screening_metrics(
    scores: Sequence[float] | np.ndarray,
    true_activities: Sequence[float] | np.ndarray,
    *,
    y_wt: float | None = None,
    wt_sequence: str | Sequence[int] | np.ndarray | None = None,
    mutant_specs: Sequence[Any] | None = None,
    single_mutant_activities: Mapping[Any, float] | None = None,
    constituent_single_deltas: Sequence[Sequence[float] | None] | None = None,
    positive_score_threshold: float | None = None,
    recall_top_k: int | None = None,
    top_quantile_fraction: float = 0.10,
    beneficial_margin: float = 0.0,
    compensatory_epistasis_margin: float = 0.0,
) -> dict[str, Any]:
    """Compute wet-lab multi-site enzyme combinatorial screening metrics (strictly signed direction).

    Metrics:
      - `signed_spearman_rho`: strictly signed Spearman rank correlation (never `abs()`).
      - `top_24_hit_rate` / `top_96_hit_rate` (and `plate_24` / `plate_96`): precision among the
        model's top-24 and top-96 ranked multi-mutants for capturing true top-10% high-activity
        variants (`top10pct_hit_rate`) and `> y_WT` beneficial variants (`beneficial_over_wt_hit_rate`).
        When `N < k`, strict top-k fields return `None` while `plate_{k}` reports `effective_k = min(N, k)`
        and `effective_k_*_hit_rate`.
      - `ndcg_at_10pct`: `NDCG@10%` on shifted non-negative activity gains.
      - `compensatory_sign_epistasis_recall`: recall of true compensatory / reciprocal sign-epistasis
        double+higher-order mutants (`all(Delta y_i <= 0)` or `sum_i Delta y_i < 0`, yet
        `y_multi > y_WT` and `eps_epi > 0`).
    """
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)
    yt = np.asarray(true_activities, dtype=np.float64).reshape(-1)
    if sc.size != yt.size:
        raise ValueError(f"scores length {sc.size} != true_activities length {yt.size}")
    n = int(yt.size)
    if n == 0:
        raise ValueError("evaluate_wetlab_enzyme_screening_metrics requires >= 1 variant")
    if not (np.all(np.isfinite(sc)) and np.all(np.isfinite(yt))):
        raise ValueError("scores and true_activities must contain only finite values")

    signed_rho = float(spearman_corr(sc, yt)) if n >= 2 else 0.0
    ndcg10 = compute_ndcg_at_10pct(sc, yt, frac=top_quantile_fraction)

    # Descending ranking by signed predicted score (higher = higher predicted enzyme activity)
    pred_order = np.argsort(-sc, kind="mergesort")

    # 1. True high-activity sets: (a) top-10% true activity quantile, (b) beneficial > y_WT
    m_top_q = max(1, int(math.ceil(float(top_quantile_fraction) * float(n))))
    sorted_y_desc = np.sort(yt)[::-1]
    q_cutoff = float(sorted_y_desc[m_top_q - 1])
    if q_cutoff > float(np.min(yt)) + 1.0e-12:
        is_true_top10 = yt >= (q_cutoff - 1.0e-12)
    else:
        is_true_top10 = np.zeros(n, dtype=bool)
        is_true_top10[np.argsort(-yt, kind="mergesort")[:m_top_q]] = True

    is_beneficial_wt: np.ndarray | None = None
    if y_wt is not None:
        is_beneficial_wt = yt > (float(y_wt) + float(beneficial_margin))

    def _plate_metrics(k_plate: int) -> dict[str, Any]:
        eff_k = min(n, int(k_plate))
        top_eff_idx = pred_order[:eff_k]
        eff_top10_hr = float(np.mean(is_true_top10[top_eff_idx])) if eff_k > 0 else None
        eff_ben_hr = (
            float(np.mean(is_beneficial_wt[top_eff_idx]))
            if (eff_k > 0 and is_beneficial_wt is not None)
            else None
        )
        strict_ok = n >= int(k_plate)
        return {
            "requested_k": int(k_plate),
            "effective_k": int(eff_k),
            "is_truncated_below_k": bool(not strict_ok),
            "top10pct_hit_rate": (eff_top10_hr if strict_ok else None),
            "beneficial_over_wt_hit_rate": (eff_ben_hr if strict_ok else None),
            "effective_k_top10pct_hit_rate": eff_top10_hr,
            "effective_k_beneficial_over_wt_hit_rate": eff_ben_hr,
        }

    plate_24 = _plate_metrics(24)
    plate_96 = _plate_metrics(96)

    # 2. Compensatory / reciprocal sign-epistasis identification & recall across k >= 2 multi-mutants
    evaluable_mask = np.zeros(n, dtype=bool)
    comp_mask = np.zeros(n, dtype=bool)
    strict_recip_mask = np.zeros(n, dtype=bool)

    if y_wt is not None:
        yw = float(y_wt)
        per_var_deltas: list[list[float] | None] = [None] * n

        if constituent_single_deltas is not None:
            if len(constituent_single_deltas) != n:
                raise ValueError(
                    f"constituent_single_deltas length {len(constituent_single_deltas)} != n={n}"
                )
            for idx, d_seq in enumerate(constituent_single_deltas):
                if d_seq is not None and len(d_seq) >= 2:
                    per_var_deltas[idx] = [float(x) for x in d_seq]
        elif mutant_specs is not None and single_mutant_activities is not None:
            if len(mutant_specs) != n:
                raise ValueError(f"mutant_specs length {len(mutant_specs)} != n={n}")
            wt_tok: np.ndarray | None = None
            if wt_sequence is not None:
                wt_tok = (
                    encode_aa_sequence(wt_sequence.strip().upper()).astype(np.int64)
                    if isinstance(wt_sequence, str)
                    else np.asarray(wt_sequence, dtype=np.int64).reshape(-1)
                )
            s_lookup = _normalize_single_activity_lookup(single_mutant_activities, wt_tok)
            for idx, raw_m in enumerate(mutant_specs):
                if isinstance(raw_m, ParsedMutantSpec):
                    pm = raw_m
                elif wt_tok is not None:
                    pm = parse_mutant_spec(raw_m, wt_tok, strip_unchanged_sites=True)
                else:
                    continue
                if len(pm.positions) < 2:
                    continue
                if all((p, a) in s_lookup for p, a in zip(pm.positions, pm.mut_aa_ids)):
                    per_var_deltas[idx] = [
                        float(s_lookup[(p, a)] - yw)
                        for p, a in zip(pm.positions, pm.mut_aa_ids)
                    ]

        for idx, d_list in enumerate(per_var_deltas):
            if d_list is None or len(d_list) < 2:
                continue
            evaluable_mask[idx] = True
            sum_singles = float(sum(d_list))
            all_nonpos = all(dv <= 0.0 for dv in d_list)
            dy_multi = float(yt[idx] - yw)
            eps_epi = dy_multi - sum_singles
            is_boosted = yt[idx] > (yw + float(beneficial_margin))
            has_pos_epi = eps_epi > float(compensatory_epistasis_margin)
            if (all_nonpos or sum_singles < 0.0) and is_boosted and has_pos_epi:
                comp_mask[idx] = True
                if all_nonpos:
                    strict_recip_mask[idx] = True

    n_eval_comp = int(np.sum(evaluable_mask))
    n_true_comp = int(np.sum(comp_mask))
    n_strict_recip = int(np.sum(strict_recip_mask))

    eff_rec_k = (
        min(n, max(1, int(recall_top_k)))
        if recall_top_k is not None
        else _default_compensatory_recall_k(n)
    )

    comp_recall_primary: float | None = None
    comp_recall_24: float | None = None
    comp_recall_96: float | None = None
    comp_recall_pos: float | None = None
    comp_auroc: float | None = None

    if n_true_comp > 0:
        top_k_set = set(pred_order[:eff_rec_k].tolist())
        comp_indices = np.flatnonzero(comp_mask).tolist()
        comp_recall_primary = float(sum(1 for i in comp_indices if i in top_k_set)) / float(n_true_comp)
        if n >= 24:
            top24_set = set(pred_order[:24].tolist())
            comp_recall_24 = float(sum(1 for i in comp_indices if i in top24_set)) / float(n_true_comp)
        if n >= 96:
            top96_set = set(pred_order[:96].tolist())
            comp_recall_96 = float(sum(1 for i in comp_indices if i in top96_set)) / float(n_true_comp)
        if positive_score_threshold is not None:
            pos_pred = sc > float(positive_score_threshold)
            comp_recall_pos = float(np.sum(comp_mask & pos_pred)) / float(n_true_comp)
        if n_eval_comp > n_true_comp:
            comp_auroc = float(
                binary_auroc(sc[evaluable_mask], comp_mask[evaluable_mask].astype(np.int64))
            )

    return {
        "n_variants": n,
        "signed_spearman_rho": signed_rho,
        "ndcg_at_10pct": ndcg10,
        "top_24_effective_k": int(plate_24["effective_k"]),
        "top_96_effective_k": int(plate_96["effective_k"]),
        "top_24_hit_rate": plate_24["top10pct_hit_rate"],
        "top_96_hit_rate": plate_96["top10pct_hit_rate"],
        "top_24_top10pct_hit_rate": plate_24["top10pct_hit_rate"],
        "top_96_top10pct_hit_rate": plate_96["top10pct_hit_rate"],
        "top_24_beneficial_over_wt_hit_rate": plate_24["beneficial_over_wt_hit_rate"],
        "top_96_beneficial_over_wt_hit_rate": plate_96["beneficial_over_wt_hit_rate"],
        "plate_24": plate_24,
        "plate_96": plate_96,
        "n_true_top10pct": int(np.sum(is_true_top10)),
        "n_true_beneficial_over_wt": (
            int(np.sum(is_beneficial_wt)) if is_beneficial_wt is not None else None
        ),
        "n_evaluable_for_compensatory_epistasis": n_eval_comp,
        "n_true_compensatory_sign_epistasis": n_true_comp,
        "n_strict_reciprocal_all_singles_nonpositive": n_strict_recip,
        "compensatory_recall_effective_k": int(eff_rec_k),
        "compensatory_sign_epistasis_recall": comp_recall_primary,
        "compensatory_recall_top_24": comp_recall_24,
        "compensatory_recall_top_96": comp_recall_96,
        "compensatory_recall_positive_pred": comp_recall_pos,
        "compensatory_sign_epistasis_auroc": comp_auroc,
    }


def _parse_single_homolog_row(
    raw_hom: str | Sequence[int] | np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse an aligned MSA string (with `'-'` or lowercase A3M insertions) or token vector into `(aligned_L, ungapped)`."""
    if isinstance(raw_hom, str):
        # Strip whitespace and lowercase A3M insertion characters while keeping uppercase AA20 and '-' / '.' gaps
        cleaned_cols = [ch for ch in raw_hom.strip() if not ch.isspace() and not ch.islower()]
        aligned = np.full(seq_len, PAD_AA_ID, dtype=np.int64)
        ungapped_list: list[int] = []
        for idx, ch in enumerate(cleaned_cols):
            aa_id = AA_TO_ID.get(ch.upper())
            if aa_id is not None:
                ungapped_list.append(int(aa_id))
                if idx < seq_len:
                    aligned[idx] = int(aa_id)
        return aligned, np.asarray(ungapped_list, dtype=np.int64)

    arr = np.asarray(raw_hom, dtype=np.int64).reshape(-1)
    aligned = np.full(seq_len, PAD_AA_ID, dtype=np.int64)
    take = min(seq_len, int(arr.size))
    if take > 0:
        sl = arr[:take]
        valid = (sl >= 0) & (sl < VOCAB_AA)
        aligned[:take] = np.where(valid, sl, PAD_AA_ID)
    ungapped = arr[(arr >= 0) & (arr < VOCAB_AA)]
    return aligned, ungapped


def prepare_filtered_homolog_msa_context(
    wt_sequence: str | Sequence[int] | np.ndarray,
    homolog_msa_sequences: Sequence[str | Sequence[int] | np.ndarray] | None,
    *,
    max_homologs: int = 4,
    max_identity: float = 0.99,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
    """Filter homolog MSA strictly excluding query self-homologs `>= 99%` identity and pack `[1, K, L]` tensors.

    Checks BOTH aligned column identity (relative to query length `L` and covered columns) AND
    ungapped/gapped edit-distance near-identity (`is_near_identical_homolog_tokens`), guaranteeing
    zero leakage from WT self-copies or single/double test mutants inside an input MSA.
    """
    wt_tokens = (
        encode_aa_sequence(wt_sequence.strip().upper()).astype(np.int64)
        if isinstance(wt_sequence, str)
        else np.asarray(wt_sequence, dtype=np.int64).reshape(-1)
    )
    seq_len = int(wt_tokens.shape[0])
    dev = torch.device(device)

    if not homolog_msa_sequences or int(max_homologs) <= 0:
        return (
            None,
            None,
            {
                "n_input_homologs": 0,
                "n_excluded_self_or_ge_99pct_id": 0,
                "n_excluded_empty_or_duplicate": 0,
                "n_retained_homologs": 0,
                "max_identity_threshold": float(max_identity),
                "max_retained_identity": None,
            },
        )

    n_in = len(homolog_msa_sequences)
    n_excl_high_id = 0
    n_excl_dup_or_empty = 0
    candidates: list[tuple[float, float, np.ndarray]] = []
    seen_bytes: set[bytes] = set()

    for raw_h in homolog_msa_sequences:
        aligned, ungapped = _parse_single_homolog_row(raw_h, seq_len)
        valid_cols = (aligned >= 0) & (aligned < VOCAB_AA)
        n_cov = int(np.count_nonzero(valid_cols))
        if n_cov == 0 or ungapped.size == 0:
            n_excl_dup_or_empty += 1
            continue

        matches = int(np.count_nonzero(valid_cols & (aligned == wt_tokens)))
        id_over_query = float(matches) / float(max(1, seq_len))
        cov_frac = float(n_cov) / float(max(1, seq_len))
        id_over_cov = float(matches) / float(n_cov)

        leaks_query = (
            id_over_query >= float(max_identity) - 1.0e-12
            or (cov_frac >= 0.90 and id_over_cov >= float(max_identity) - 1.0e-12)
            or is_near_identical_homolog_tokens(
                wt_tokens,
                ungapped,
                max_identity=float(max_identity),
            )
        )
        if leaks_query:
            n_excl_high_id += 1
            continue

        fp = aligned.astype(np.int16).tobytes()
        if fp in seen_bytes:
            n_excl_dup_or_empty += 1
            continue
        seen_bytes.add(fp)
        eff_id = max(id_over_query, id_over_cov if cov_frac >= 0.90 else id_over_query)
        candidates.append((cov_frac, eff_id, aligned))

    if not candidates:
        return (
            None,
            None,
            {
                "n_input_homologs": n_in,
                "n_excluded_self_or_ge_99pct_id": n_excl_high_id,
                "n_excluded_empty_or_duplicate": n_excl_dup_or_empty,
                "n_retained_homologs": 0,
                "max_identity_threshold": float(max_identity),
                "max_retained_identity": None,
            },
        )

    # Prefer well-covered informative family homologs (< 99% identity)
    candidates.sort(key=lambda item: (-round(item[0], 4), -round(item[1], 4)))
    selected = candidates[: int(max_homologs)]
    max_ret_id = max(float(item[1]) for item in selected)
    if max_ret_id >= float(max_identity) - 1.0e-12:
        raise AssertionError(
            f"MSA self-homolog exclusion invariant violated: retained identity {max_ret_id:.6f} >= {max_identity}"
        )

    k_sel = len(selected)
    hom_np = np.stack([item[2] for item in selected], axis=0)[None, :, :]  # [1, K_sel, L]
    val_np = np.ones((1, k_sel), dtype=np.bool_)
    return (
        torch.from_numpy(hom_np).to(device=dev, dtype=torch.long),
        torch.from_numpy(val_np).to(device=dev, dtype=torch.bool),
        {
            "n_input_homologs": n_in,
            "n_excluded_self_or_ge_99pct_id": n_excl_high_id,
            "n_excluded_empty_or_duplicate": n_excl_dup_or_empty,
            "n_retained_homologs": k_sel,
            "max_identity_threshold": float(max_identity),
            "max_retained_identity": round(max_ret_id, 6),
        },
    )


def summarize_mutant_pocket_geometry(
    parsed: ParsedMutantSpec,
    ca_coords: np.ndarray | None,
    *,
    active_pocket_residues: Sequence[int] | None = None,
    active_pocket_center_xyz: np.ndarray | None = None,
    pocket_shell_cutoff_angstrom: float = 10.0,
) -> dict[str, float | int | None]:
    """Compute 3D active-pocket proximity and intra-mutant spatial coupling summary for a multi-mutant."""
    if ca_coords is None or len(parsed.positions) == 0:
        return {
            "min_dist_to_active_pocket_angstrom": None,
            "mean_dist_to_active_pocket_angstrom": None,
            "dist_to_pocket_center_angstrom": None,
            "intra_mutant_min_pair_dist_angstrom": None,
            "intra_mutant_max_pair_dist_angstrom": None,
            "n_mutations_in_active_pocket_shell": None,
        }

    mut_xyz = np.asarray(ca_coords[list(parsed.positions)], dtype=np.float64)
    mut_fin = mut_xyz[np.isfinite(mut_xyz).all(axis=-1)]
    if mut_fin.shape[0] == 0:
        return {
            "min_dist_to_active_pocket_angstrom": None,
            "mean_dist_to_active_pocket_angstrom": None,
            "dist_to_pocket_center_angstrom": None,
            "intra_mutant_min_pair_dist_angstrom": None,
            "intra_mutant_max_pair_dist_angstrom": None,
            "n_mutations_in_active_pocket_shell": None,
        }

    intra_min: float | None = None
    intra_max: float | None = None
    if mut_fin.shape[0] >= 2:
        dmat = np.linalg.norm(mut_fin[:, None, :] - mut_fin[None, :, :], axis=-1)
        iu, ju = np.triu_indices(int(mut_fin.shape[0]), k=1)
        p_dists = dmat[iu, ju]
        intra_min = round(float(np.min(p_dists)), 4)
        intra_max = round(float(np.max(p_dists)), 4)

    pkt_xyz: np.ndarray | None = None
    if active_pocket_residues:
        raw_p = np.asarray(ca_coords[list(active_pocket_residues)], dtype=np.float64)
        fin_p = raw_p[np.isfinite(raw_p).all(axis=-1)]
        if fin_p.shape[0] > 0:
            pkt_xyz = fin_p

    center_xyz: np.ndarray | None = None
    if active_pocket_center_xyz is not None:
        c_arr = np.asarray(active_pocket_center_xyz, dtype=np.float64).reshape(3)
        if np.isfinite(c_arr).all():
            center_xyz = c_arr
    elif pkt_xyz is not None:
        center_xyz = np.mean(pkt_xyz, axis=0)

    min_d_pkt: float | None = None
    mean_d_pkt: float | None = None
    n_in_shell: int | None = None
    if pkt_xyz is not None:
        d_to_pkt = np.linalg.norm(mut_fin[:, None, :] - pkt_xyz[None, :, :], axis=-1)  # [k, P]
        nearest_per_site = np.min(d_to_pkt, axis=1)
        min_d_pkt = round(float(np.min(nearest_per_site)), 4)
        mean_d_pkt = round(float(np.mean(nearest_per_site)), 4)
        n_in_shell = int(np.sum(nearest_per_site <= float(pocket_shell_cutoff_angstrom)))
    elif center_xyz is not None:
        d_c = np.linalg.norm(mut_fin - center_xyz[None, :], axis=-1)
        min_d_pkt = round(float(np.min(d_c)), 4)
        mean_d_pkt = round(float(np.mean(d_c)), 4)
        n_in_shell = int(np.sum(d_c <= float(pocket_shell_cutoff_angstrom)))

    dist_center = (
        round(float(np.mean(np.linalg.norm(mut_fin - center_xyz[None, :], axis=-1))), 4)
        if center_xyz is not None
        else None
    )
    return {
        "min_dist_to_active_pocket_angstrom": min_d_pkt,
        "mean_dist_to_active_pocket_angstrom": mean_d_pkt,
        "dist_to_pocket_center_angstrom": dist_center,
        "intra_mutant_min_pair_dist_angstrom": intra_min,
        "intra_mutant_max_pair_dist_angstrom": intra_max,
        "n_mutations_in_active_pocket_shell": n_in_shell,
    }


@dataclass(frozen=True)
class WetLabPlateCandidate:
    """Actionable wet-lab microplate design entry for a higher-order (`3..8` mutation) enzyme candidate."""

    rank: int
    plate_24_well: str | None
    plate_96_well: str | None
    mutant: str
    positions_0based: tuple[int, ...]
    mutation_order: int
    predicted_activity_mu: float
    epistemic_uncertainty_sigma: float
    total_predictive_std: float
    ucb_score: float
    zero_shot_delta_log_p_total: float
    zero_shot_delta_log_p_add: float
    zero_shot_delta_log_p_epi: float
    additive_baseline_activity: float
    pocket_distance_summary: dict[str, float | int | None]
    true_activity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "plate_24_well": self.plate_24_well,
            "plate_96_well": self.plate_96_well,
            "mutant": self.mutant,
            "positions_0based": [int(p) for p in self.positions_0based],
            "mutation_order": int(self.mutation_order),
            "predicted_activity_mu": float(self.predicted_activity_mu),
            "epistemic_uncertainty_sigma": float(self.epistemic_uncertainty_sigma),
            "total_predictive_std": float(self.total_predictive_std),
            "ucb_score": float(self.ucb_score),
            "zero_shot_delta_log_p_total": float(self.zero_shot_delta_log_p_total),
            "zero_shot_delta_log_p_add": float(self.zero_shot_delta_log_p_add),
            "zero_shot_delta_log_p_epi": float(self.zero_shot_delta_log_p_epi),
            "additive_baseline_activity": float(self.additive_baseline_activity),
            "pocket_distance_summary": dict(self.pocket_distance_summary),
            "true_activity": (float(self.true_activity) if self.true_activity is not None else None),
        }


@dataclass
class WetLabEnzymeWorkflowResult:
    """Complete output of `run_wetlab_enzyme_round1_to_high_order_workflow`."""

    track: str
    ucb_beta: float
    ranking_criterion: str
    n_round1_variants: int
    n_candidates: int
    y_wt: float | None
    active_pocket_residues_0based: tuple[int, ...]
    msa_context_summary: dict[str, Any]
    extrapolator_summary: dict[str, float]
    top_24_plate: list[dict[str, Any]]
    top_96_plate: list[dict[str, Any]]
    all_ranked_candidates: list[WetLabPlateCandidate]
    evaluation: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "track": self.track,
            "ucb_beta": float(self.ucb_beta),
            "ranking_criterion": self.ranking_criterion,
            "n_round1_variants": int(self.n_round1_variants),
            "n_candidates": int(self.n_candidates),
            "y_wt": (float(self.y_wt) if self.y_wt is not None else None),
            "active_pocket_residues_0based": [int(p) for p in self.active_pocket_residues_0based],
            "msa_context_summary": dict(self.msa_context_summary),
            "extrapolator_summary": dict(self.extrapolator_summary),
            "top_24_plate": list(self.top_24_plate),
            "top_96_plate": list(self.top_96_plate),
            "all_ranked_candidates": [c.to_dict() for c in self.all_ranked_candidates],
            "evaluation": self.evaluation,
        }
        assert_no_forbidden_infra_strings(payload, label="WetLabEnzymeWorkflowResult")
        return payload


def _build_decomposed_epistatic_gp_blocks(
    r1_parsed: Sequence[ParsedMutantSpec],
    cand_parsed: Sequence[ParsedMutantSpec],
    phi_plm_all: np.ndarray,
    ca_coords: np.ndarray | None,
    *,
    prepend_wt_anchor: bool,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Decompose multi-mutant features into 1-body allele, 2-body 3D-pocket pair ANOVA, and PLM hidden-diff blocks.

    Separating `K_1` (active on `k >= 1`) from `K_2` (strictly `0` on WT & `k == 1` singles, active on
    `k >= 2` pairs) enables exact Empirical-Bayes / Type-II Laplace marginal-likelihood separation of:
      - observation noise `sigma_obs^2` + 1-body main effects `sigma_1^2` (pinned by WT + singles),
      - 2-body compensatory/antagonistic epistatic couplings `sigma_2^2` (pinned by non-additive doubles
        and extrapolated extensively across `k = 3..8` combinations with calibrated untested-pair variance),
      - continuous `B_ext`-conditioned frozen PLM multi-site representation similarity `sigma_plm^2`.
    """
    r1_allele_set: set[tuple[int, int]] = set()
    r1_pair_set: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for pm in r1_parsed:
        alleles = [(int(p), int(a)) for p, a in zip(pm.positions, pm.mut_aa_ids)]
        for u in alleles:
            r1_allele_set.add(u)
        for i_idx in range(len(alleles)):
            for j_idx in range(i_idx + 1, len(alleles)):
                u, v = alleles[i_idx], alleles[j_idx]
                pair_key = (u, v) if u <= v else (v, u)
                r1_pair_set.add(pair_key)

    sorted_alleles = sorted(r1_allele_set)
    allele_to_col = {u: idx for idx, u in enumerate(sorted_alleles)}
    sorted_pairs = sorted(r1_pair_set)
    pair_to_col = {pk: idx for idx, pk in enumerate(sorted_pairs)}

    def _pair_3d_weight(pos_a: int, pos_b: int) -> tuple[float, float]:
        if ca_coords is None:
            return 1.0, 0.35
        xyz_a = ca_coords[int(pos_a)]
        xyz_b = ca_coords[int(pos_b)]
        if not (np.isfinite(xyz_a).all() and np.isfinite(xyz_b).all()):
            return 1.0, 0.35
        d_ab = float(np.linalg.norm(xyz_a.astype(np.float64) - xyz_b.astype(np.float64)))
        contact_decay = math.exp(-(d_ab * d_ab) / (2.0 * 64.0))
        # Tested Round-1 pairs retain full indicator weight (whether local pocket or distal allosteric);
        # untested higher-order cross-pairs decay smoothly with 3D separation so distant uncoupled pairs
        # do not inflate latent GP variance and dilute sigmoid predictions.
        return math.sqrt(1.0 + 0.75 * contact_decay), (0.12 + 0.55 * contact_decay)

    n_1 = len(sorted_alleles)
    n_1_ood = 16
    n_2 = len(sorted_pairs)
    n_2_ood = 32
    d_plm = int(phi_plm_all.shape[1])

    all_parsed = [*r1_parsed, *cand_parsed]
    n_tot = len(all_parsed)
    b1 = np.zeros((n_tot, n_1 + n_1_ood), dtype=np.float64)
    b2 = np.zeros((n_tot, n_2 + n_2_ood), dtype=np.float64)
    b_plm = np.zeros((n_tot, d_plm), dtype=np.float64)

    for r_i, pm in enumerate(all_parsed):
        alleles = [(int(p), int(a)) for p, a in zip(pm.positions, pm.mut_aa_ids)]
        k_m = len(alleles)
        for u in alleles:
            col_1 = allele_to_col.get(u)
            if col_1 is not None:
                b1[r_i, col_1] += 1.0
            else:
                h1 = (u[0] * 131 + u[1] * 17 + 7) % n_1_ood
                s1 = 1.0 if ((u[0] * 31 + u[1]) & 1) == 0 else -1.0
                b1[r_i, n_1 + h1] += s1 * 0.50

        ood_pair_scale = 1.0 / math.sqrt(float(max(1, k_m - 1)))
        for i_idx in range(k_m):
            for j_idx in range(i_idx + 1, k_m):
                u, v = alleles[i_idx], alleles[j_idx]
                pk = (u, v) if u <= v else (v, u)
                w3d_tested, w3d_untested = _pair_3d_weight(pk[0][0], pk[1][0])
                col_2 = pair_to_col.get(pk)
                if col_2 is not None:
                    b2[r_i, col_2] += w3d_tested
                else:
                    raw_h = pk[0][0] * 997 + pk[0][1] * 37 + pk[1][0] * 131 + pk[1][1] * 19
                    h2 = raw_h % n_2_ood
                    s2 = 1.0 if ((raw_h // n_2_ood) & 1) == 0 else -1.0
                    b2[r_i, n_2 + h2] += s2 * (w3d_untested * ood_pair_scale)

        if d_plm > 0 and k_m > 0:
            b_plm[r_i] = phi_plm_all[r_i]

    n_r1 = len(r1_parsed)
    tr_1, te_1 = b1[:n_r1], b1[n_r1:]
    tr_2, te_2 = b2[:n_r1], b2[n_r1:]
    tr_p, te_p = b_plm[:n_r1], b_plm[n_r1:]
    if prepend_wt_anchor:
        tr_1 = np.vstack([np.zeros((1, tr_1.shape[1]), dtype=np.float64), tr_1])
        tr_2 = np.vstack([np.zeros((1, tr_2.shape[1]), dtype=np.float64), tr_2])
        tr_p = np.vstack([np.zeros((1, tr_p.shape[1]), dtype=np.float64), tr_p])
    return (tr_1, tr_2, tr_p), (te_1, te_2, te_p)


def _plm_hybrid_kernel(phi_a: np.ndarray, phi_b: np.ndarray, lengthscale: float = 1.0) -> np.ndarray:
    if phi_a.shape[1] == 0:
        return np.zeros((phi_a.shape[0], phi_b.shape[0]), dtype=np.float64)
    nz_a = (np.sum(phi_a * phi_a, axis=-1, keepdims=True) > 1.0e-12).astype(np.float64)
    nz_b = (np.sum(phi_b * phi_b, axis=-1, keepdims=True) > 1.0e-12).astype(np.float64).T
    k_lin = phi_a @ phi_b.T
    sq_a = np.sum(phi_a * phi_a, axis=-1, keepdims=True)
    sq_b = np.sum(phi_b * phi_b, axis=-1, keepdims=True).T
    sq_d = np.maximum(0.0, sq_a + sq_b - 2.0 * k_lin)
    k_rbf = np.exp(-0.5 * sq_d / max(1.0e-6, float(lengthscale) ** 2)) * (nz_a * nz_b)
    return 0.50 * k_lin + 0.50 * k_rbf


def _solve_laplace_mode_and_marginal_ll(
    k_mat: np.ndarray,
    z_prior: np.ndarray,
    y_obs: np.ndarray,
    *,
    y_min: float,
    y_max: float,
    z0: float,
    sigma_obs: float,
    max_newton_steps: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Rasmussen & Williams Algorithm 3.1 exact Laplace GP mode + log marginal likelihood `log q(y | K, sigma_obs)`."""
    n = int(y_obs.shape[0])
    s2 = max(1.0e-8, float(sigma_obs) ** 2)
    alpha = np.zeros(n, dtype=np.float64)
    f = np.zeros(n, dtype=np.float64)

    def _psi_obj(f_vec: np.ndarray, alpha_vec: np.ndarray) -> float:
        g_v, _ = FewShotBoltzmannEpistasisExtrapolator._g_and_dg(z_prior + f_vec, y_min, y_max, z0)
        resid = y_obs - g_v
        return 0.5 * float(np.sum(resid * resid)) / s2 + 0.5 * float(np.dot(f_vec, alpha_vec))

    cur_psi = _psi_obj(f, alpha)
    w_sqrt = np.ones(n, dtype=np.float64) * 1.0e-4
    chol_b = np.eye(n, dtype=np.float64)

    for _ in range(max(1, int(max_newton_steps))):
        g_cur, dg_cur = FewShotBoltzmannEpistasisExtrapolator._g_and_dg(z_prior + f, y_min, y_max, z0)
        grad_ll = ((y_obs - g_cur) * dg_cur) / s2
        w_vec = np.maximum(1.0e-8, (dg_cur * dg_cur) / s2)
        w_sqrt = np.sqrt(w_vec)
        b_mat = np.eye(n, dtype=np.float64) + (w_sqrt[:, None] * k_mat) * w_sqrt[None, :]
        chol_b = np.linalg.cholesky(b_mat)

        b_rhs = w_vec * f + grad_ll
        wk_b = w_sqrt * (k_mat @ b_rhs)
        c_half = np.linalg.solve(chol_b, wk_b)
        c_full = np.linalg.solve(chol_b.T, c_half)
        alpha_cand = b_rhs - w_sqrt * c_full
        f_cand = k_mat @ alpha_cand

        accepted = False
        for step_eta in (1.0, 0.5, 0.25):
            a_try = (1.0 - step_eta) * alpha + step_eta * alpha_cand
            f_try = (1.0 - step_eta) * f + step_eta * f_cand
            psi_try = _psi_obj(f_try, a_try)
            if psi_try <= cur_psi + 1.0e-7:
                diff_f = float(np.max(np.abs(f_try - f)))
                alpha, f, cur_psi = a_try, f_try, psi_try
                accepted = True
                if diff_f < 1.0e-6:
                    break
                break
        if not accepted:
            break

    # Final curvature & Cholesky at converged mode f
    g_fin, dg_fin = FewShotBoltzmannEpistasisExtrapolator._g_and_dg(z_prior + f, y_min, y_max, z0)
    w_fin = np.maximum(1.0e-8, (dg_fin * dg_fin) / s2)
    w_sqrt = np.sqrt(w_fin)
    b_fin = np.eye(n, dtype=np.float64) + (w_sqrt[:, None] * k_mat) * w_sqrt[None, :]
    chol_b = np.linalg.cholesky(b_fin)

    log_det_half = float(np.sum(np.log(np.diag(chol_b))))
    data_term = -0.5 * float(np.sum((y_obs - g_fin) ** 2)) / s2
    prior_term = -0.5 * float(np.dot(f, alpha))
    norm_term = -0.5 * float(n) * math.log(2.0 * math.pi * s2)
    log_marg_ll = data_term + prior_term - log_det_half + norm_term
    return alpha, chol_b, w_sqrt, float(log_marg_ll)


def _fit_and_predict_wetlab_epistatic_boltzmann_gp(
    fit_add: np.ndarray,
    fit_epi: np.ndarray,
    fit_y: np.ndarray,
    tr_blocks: tuple[np.ndarray, np.ndarray, np.ndarray],
    cand_add: np.ndarray,
    cand_epi: np.ndarray,
    te_blocks: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    n_cv_folds: int = 5,
    seed: int = 20261208,
) -> tuple[FewShotExtrapolationPrediction, dict[str, float]]:
    """Fit Eq. (6) 2-state Boltzmann link `g_theta` + Empirical-Bayes ANOVA-1,2 + PLM Laplace GP."""
    n = int(fit_y.shape[0])
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    perm = rng.permutation(n)
    k_folds = min(max(2, int(n_cv_folds)), n)
    folds = [perm[f::k_folds] for f in range(k_folds)]

    reg_grid = (1.0e-3, 1.0e-2, 1.0e-1)
    best_reg = reg_grid[0]
    best_cv_mse = float("inf")
    for reg in reg_grid:
        oof = np.zeros(n, dtype=np.float64)
        for f_i in range(k_folds):
            va_idx = folds[f_i]
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[va_idx] = False
            tr_idx = np.flatnonzero(tr_mask)
            ymn, ymx, z0, a1, a2 = FewShotBoltzmannEpistasisExtrapolator._fit_parametric_boltzmann_torch(
                fit_add[tr_idx], fit_epi[tr_idx], fit_y[tr_idx], l2_reg=reg
            )
            g_va, _ = FewShotBoltzmannEpistasisExtrapolator._g_and_dg(
                a1 * fit_add[va_idx] + a2 * fit_epi[va_idx], ymn, ymx, z0
            )
            oof[va_idx] = g_va
        mse = float(np.mean((oof - fit_y) ** 2))
        if mse < best_cv_mse:
            best_cv_mse = mse
            best_reg = reg

    y_min, y_max, z0, alpha_1, alpha_2 = FewShotBoltzmannEpistasisExtrapolator._fit_parametric_boltzmann_torch(
        fit_add, fit_epi, fit_y, l2_reg=best_reg
    )
    if float(np.std(fit_epi)) <= 1.0e-8 and alpha_1 > 0.0:
        alpha_2 = float(alpha_1)

    z_prior_tr = alpha_1 * fit_add + alpha_2 * fit_epi
    z_prior_te = alpha_1 * cand_add + alpha_2 * cand_epi
    span_y = max(1.0e-3, float(y_max - y_min))

    tr_1, tr_2, tr_p = tr_blocks
    te_1, te_2, te_p = te_blocks
    k1_tr = tr_1 @ tr_1.T
    k2_tr = tr_2 @ tr_2.T
    kp_tr = _plm_hybrid_kernel(tr_p, tr_p, lengthscale=1.0)
    has_pairs = bool(np.max(np.abs(k2_tr)) > 1.0e-12)

    s1_grid = (0.25, 1.0, 2.5)
    s2_grid = (0.0, 0.5, 2.0, 6.0, 12.0) if has_pairs else (0.0,)
    sp_grid = (0.10, 0.50)
    obs_frac_grid = (0.02, 0.05, 0.12)

    best_mll = -float("inf")
    best_cfg = (1.0, 2.0 if has_pairs else 0.0, 0.25, 0.05 * span_y)
    best_sol: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    for s1_sq in s1_grid:
        for s2_sq in s2_grid:
            for sp_sq in sp_grid:
                k_comb = s1_sq * k1_tr + s2_sq * k2_tr + sp_sq * kp_tr
                for obs_frac in obs_frac_grid:
                    sig_obs = obs_frac * span_y
                    alpha_m, chol_m, w_sq_m, mll = _solve_laplace_mode_and_marginal_ll(
                        k_comb,
                        z_prior_tr,
                        fit_y,
                        y_min=y_min,
                        y_max=y_max,
                        z0=z0,
                        sigma_obs=sig_obs,
                        max_newton_steps=10,
                    )
                    if mll > best_mll:
                        best_mll = mll
                        best_cfg = (float(s1_sq), float(s2_sq), float(sp_sq), float(sig_obs))
                        best_sol = (alpha_m, chol_m, w_sq_m)

    assert best_sol is not None
    s1_opt, s2_opt, sp_opt, sig_obs_opt = best_cfg
    # Ensure non-zero untested-pair epistemic floor when extrapolating to higher order
    s2_pred = max(s2_opt, 0.15)
    alpha_opt, chol_opt, w_sqrt_opt = best_sol

    k_star = (
        s1_opt * (te_1 @ tr_1.T)
        + s2_opt * (te_2 @ tr_2.T)
        + sp_opt * _plm_hybrid_kernel(te_p, tr_p, lengthscale=1.0)
    )  # [N_q, N_tr]
    nz_te_p = (np.sum(te_p * te_p, axis=-1) > 1.0e-12).astype(np.float64)
    kp_diag_q = 0.50 * np.sum(te_p * te_p, axis=-1) + 0.50 * nz_te_p
    k_diag_q = (
        s1_opt * np.sum(te_1 * te_1, axis=-1)
        + s2_pred * np.sum(te_2 * te_2, axis=-1)
        + sp_opt * kp_diag_q
    )

    gp_mean = k_star @ alpha_opt
    wk_t = w_sqrt_opt[:, None] * k_star.T  # [N_tr, N_q]
    v_mat = np.linalg.solve(chol_opt, wk_t)
    gp_var = np.maximum(1.0e-10, k_diag_q - np.sum(v_mat * v_mat, axis=0))
    gp_std = np.sqrt(gp_var)

    latent_mean = z_prior_te + gp_mean
    z_quad = latent_mean[:, None] + gp_std[:, None] * _GH_Z_NODES[None, :]
    g_quad, _ = FewShotBoltzmannEpistasisExtrapolator._g_and_dg(z_quad, y_min, y_max, z0)
    pred_mean = np.sum(g_quad * _GH_PROBS[None, :], axis=-1)
    epistemic_var = np.maximum(
        0.0,
        np.sum(((g_quad - pred_mean[:, None]) ** 2) * _GH_PROBS[None, :], axis=-1),
    )
    epistemic_std = np.sqrt(epistemic_var)
    total_std = np.sqrt(epistemic_var + sig_obs_opt * sig_obs_opt)

    summary = {
        "y_min": float(y_min),
        "y_max": float(y_max),
        "z0": float(z0),
        "alpha_1": float(alpha_1),
        "alpha_2": float(alpha_2),
        "best_l2_reg": float(best_reg),
        "gp_sigma_1_sq": float(s1_opt),
        "gp_sigma_2_pair_sq": float(s2_opt),
        "gp_sigma_plm_sq": float(sp_opt),
        "sigma_obs": float(sig_obs_opt),
        "laplace_log_marginal_likelihood": float(best_mll),
    }
    return (
        FewShotExtrapolationPrediction(
            mean=pred_mean,
            std=total_std,
            epistemic_std=epistemic_std,
            latent_mean=latent_mean,
            latent_gp_mean=gp_mean,
            latent_gp_std=gp_std,
        ),
        summary,
    )


def _extract_ca_1d_coords(
    seq_len: int,
    *,
    coords_xyz: np.ndarray | torch.Tensor | None = None,
    coords_ncaco: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | None:
    if coords_ncaco is not None:
        arr = (
            coords_ncaco.detach().cpu().numpy()
            if isinstance(coords_ncaco, torch.Tensor)
            else np.asarray(coords_ncaco)
        )
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim != 3 or arr.shape[0] != seq_len or arr.shape[1] < 2 or arr.shape[2] != 3:
            raise ValueError(f"Expected coords_ncaco of shape [L={seq_len}, >=2, 3], got {arr.shape}")
        return arr[:, 1, :].astype(np.float32, copy=False)
    if coords_xyz is not None:
        arr = (
            coords_xyz.detach().cpu().numpy()
            if isinstance(coords_xyz, torch.Tensor)
            else np.asarray(coords_xyz)
        )
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[0] != seq_len or arr.shape[1] != 3:
            raise ValueError(f"Expected coords_xyz of shape [L={seq_len}, 3], got {arr.shape}")
        return arr.astype(np.float32, copy=False)
    return None


def run_wetlab_enzyme_round1_to_high_order_workflow(
    model: nn.Module,
    wt_sequence: str | Sequence[int] | np.ndarray,
    round1_variants: Sequence[tuple[Any, float] | Mapping[str, Any]],
    candidate_variants: Sequence[Any],
    *,
    y_wt: float | None = None,
    coords_xyz: np.ndarray | torch.Tensor | None = None,
    coords_ncaco: np.ndarray | torch.Tensor | None = None,
    active_pocket_residues: Sequence[int] | None = None,
    active_pocket_center_xyz: Sequence[float] | np.ndarray | None = None,
    homolog_msa_sequences: Sequence[str | Sequence[int] | np.ndarray] | None = None,
    max_homolog_identity: float = 0.99,
    max_homologs: int | None = None,
    track: str | None = None,
    candidate_true_activities: Sequence[float] | np.ndarray | None = None,
    supplemental_single_activities: Mapping[Any, float] | None = None,
    candidate_order_bounds: tuple[int, int] | None = (3, 8),
    ucb_beta: float = 1.0,
    ranking_criterion: str = "ucb",
    n_cv_folds: int = 5,
    batch_size: int = 64,
    precision: str = "bf16",
    seed: int = 20261208,
) -> WetLabEnzymeWorkflowResult:
    """Execute the wet-lab Round-1 (`24`/`96` single/double) -> Higher-Order (`3..8`) closed-loop workflow.

    Pipeline:
      1. Filter homolog MSA strictly excluding query self-homologs (`>= 99%` identity) and resolve
         `B_ext` conditioning (`joint_3d_homolog` when both 3D pocket coordinates and MSA homologs
         are available).
      2. Compute Eq. (5) shared-entropy-order dual path integral zero-shot decomposition
         `Delta E(S) = Delta E_add(S) + Delta E_epi(S)` across Round-1 and `3..8` candidates in one
         shared `PrefixContextTrieCache` pass, plus frozen mutated-site hidden-state difference
         features `phi(S)`.
      3. Fit Eq. (6) monotonic 2-state Boltzmann link `g_theta` + Laplace Gaussian Process posterior
         `(mu_post, sigma_post)` on Round-1 labels (anchoring WT if `y_wt` is provided, and tying
         `alpha_2 = alpha_1` if Round-1 contains only `k = 1` singles so Eq. 5 zero-shot epistasis is
         never L2-zeroed out).
      4. Rank `3..8` candidates by `UCB_beta = mu_post + beta * sigma_post` (or `mu_post`), emit
         Top-24 (`A01..D06`) and Top-96 (`A01..H12`) wet-lab design plates with 3D pocket distance
         summaries, and evaluate head-to-head against single-mutant additive baselines when ground-truth
         higher-order labels are supplied.
    """
    crit = str(ranking_criterion).strip().lower()
    if crit not in ("ucb", "posterior_mean"):
        raise ValueError(f"Unsupported ranking_criterion {ranking_criterion!r}; expected 'ucb' or 'posterior_mean'")
    if float(max_homolog_identity) > 0.99 + 1.0e-12:
        raise ValueError(
            f"max_homolog_identity must be <= 0.99 to prevent query self-homolog leakage, got {max_homolog_identity}"
        )

    raw_model = unwrap_arena_model(model)
    was_tr = raw_model.training
    raw_model.eval()
    dev = next(raw_model.parameters()).device

    wt_tokens = (
        encode_aa_sequence(wt_sequence.strip().upper()).astype(np.int64)
        if isinstance(wt_sequence, str)
        else np.asarray(wt_sequence, dtype=np.int64).reshape(-1)
    )
    seq_len = int(wt_tokens.shape[0])
    if seq_len == 0 or seq_len > int(raw_model.spec.max_seq_len):
        raise ValueError(
            f"WT sequence length {seq_len} invalid or exceeds model max_seq_len={raw_model.spec.max_seq_len}"
        )

    ca_coords = _extract_ca_1d_coords(seq_len, coords_xyz=coords_xyz, coords_ncaco=coords_ncaco)
    has_3d = ca_coords is not None and bool(np.isfinite(ca_coords).any())

    if active_pocket_residues is not None:
        pkt_res = tuple(sorted({int(p) for p in active_pocket_residues}))
        for p in pkt_res:
            if not (0 <= p < seq_len):
                raise ValueError(f"active_pocket_residues index {p} out of range [0, {seq_len})")
    elif has_3d and ca_coords is not None:
        detected = select_patch_ledger_sites(ca_coords)
        pkt_res = detected if detected is not None else ()
    else:
        pkt_res = ()

    pkt_center = (
        np.asarray(active_pocket_center_xyz, dtype=np.float64).reshape(3)
        if active_pocket_center_xyz is not None
        else None
    )

    eff_max_hom = (
        int(max_homologs)
        if max_homologs is not None
        else max(1, int(raw_model.spec.max_homologs))
    )
    hom_ids_t, hom_val_t, msa_meta = prepare_filtered_homolog_msa_context(
        wt_tokens,
        homolog_msa_sequences,
        max_homologs=eff_max_hom,
        max_identity=float(max_homolog_identity),
        device=dev,
    )
    has_hom = hom_ids_t is not None and int(msa_meta["n_retained_homologs"]) > 0

    if track is not None:
        eff_track = str(track).strip().lower()
    else:
        can_3d = has_3d and bool(raw_model.spec.supports_3d_conditioning)
        can_hom = has_hom and bool(raw_model.spec.supports_homolog_conditioning)
        if can_3d and can_hom:
            eff_track = "joint_3d_homolog"
        elif can_3d:
            eff_track = "3d_cond"
        elif can_hom:
            eff_track = "homolog_cond"
        else:
            eff_track = "pure_seq"

    # Parse Round-1 wet-lab variants (typically 24 or 96 single/double-mutant measurements)
    r1_parsed: list[ParsedMutantSpec] = []
    r1_y_list: list[float] = []
    eff_y_wt = float(y_wt) if y_wt is not None else None

    for item in round1_variants:
        if isinstance(item, Mapping):
            raw_m = item.get("mutant", item.get("spec"))
            raw_val = float(item["activity"] if "activity" in item else item["y"])
        else:
            raw_m, raw_val = item[0], float(item[1])
        if not math.isfinite(raw_val):
            raise ValueError(f"Non-finite Round-1 activity value for {raw_m!r}: {raw_val}")
        pm = parse_mutant_spec(raw_m, wt_tokens, strip_unchanged_sites=True)
        if len(pm.positions) == 0:
            if eff_y_wt is None:
                eff_y_wt = raw_val
            continue
        r1_parsed.append(pm)
        r1_y_list.append(raw_val)

    if len(r1_parsed) < 4:
        raise ValueError(
            f"run_wetlab_enzyme_round1_to_high_order_workflow requires >= 4 non-WT Round-1 variants, got {len(r1_parsed)}"
        )

    singles_lookup: dict[tuple[int, int], float] = _normalize_single_activity_lookup(
        supplemental_single_activities,
        wt_tokens,
    )
    for pm, yv in zip(r1_parsed, r1_y_list):
        if len(pm.positions) == 1:
            singles_lookup[(pm.positions[0], pm.mut_aa_ids[0])] = float(yv)

    # Parse higher-order candidate multi-mutants (default k in 3..8)
    if len(candidate_variants) == 0:
        raise ValueError("candidate_variants must be non-empty")

    cand_parsed: list[ParsedMutantSpec] = []
    for raw_c in candidate_variants:
        pm_c = parse_mutant_spec(raw_c, wt_tokens, strip_unchanged_sites=True)
        k_c = len(pm_c.positions)
        if candidate_order_bounds is not None:
            k_min, k_max = int(candidate_order_bounds[0]), int(candidate_order_bounds[1])
            if not (k_min <= k_c <= k_max):
                raise ValueError(
                    f"Candidate {format_canonical_mutant_string(pm_c)!r} has mutation_order={k_c}, "
                    f"outside required candidate_order_bounds=({k_min}, {k_max})"
                )
        cand_parsed.append(pm_c)

    cand_true_arr: np.ndarray | None = None
    if candidate_true_activities is not None:
        cand_true_arr = np.asarray(candidate_true_activities, dtype=np.float64).reshape(-1)
        if cand_true_arr.size != len(cand_parsed):
            raise ValueError(
                f"candidate_true_activities length {cand_true_arr.size} != candidate_variants length {len(cand_parsed)}"
            )

    try:
        n_r1 = len(r1_parsed)
        all_specs = [*r1_parsed, *cand_parsed]

        with torch.no_grad():
            # 1. Shared PrefixContextTrieCache Eq. (5) scoring across Round-1 + Higher-Order Candidates
            eq5_all = score_multimutant_eq5(
                raw_model,
                wt_tokens,
                all_specs,
                track=eff_track,
                coords_xyz=coords_xyz,
                coords_ncaco=coords_ncaco,
                homolog_ids=hom_ids_t,
                homolog_valid=hom_val_t,
                batch_size=batch_size,
                precision=precision,
                use_trie_cache=True,
            )

            # 2. Frozen mutated-site hidden-state difference features phi(S) under full B_ext context
            phi_all = extract_mutant_hidden_diff_features(
                raw_model,
                wt_tokens,
                all_specs,
                track=eff_track,
                coords_xyz=coords_xyz,
                coords_ncaco=coords_ncaco,
                homolog_ids=hom_ids_t,
                homolog_valid=hom_val_t,
                batch_size=batch_size,
                precision=precision,
                l2_normalize=True,
            )
    finally:
        if was_tr:
            raw_model.train()

    r1_add = eq5_all.delta_e_add[:n_r1]
    r1_epi = eq5_all.delta_e_epi[:n_r1]
    r1_y = np.asarray(r1_y_list, dtype=np.float64)

    cand_tot = eq5_all.delta_e_total[n_r1:]
    cand_add = eq5_all.delta_e_add[n_r1:]
    cand_epi = eq5_all.delta_e_epi[n_r1:]

    use_wt_anchor = eff_y_wt is not None
    tr_blocks, te_blocks = _build_decomposed_epistatic_gp_blocks(
        r1_parsed,
        cand_parsed,
        phi_all,
        ca_coords,
        prepend_wt_anchor=use_wt_anchor,
    )

    # Include WT anchor (dE_add=0, dE_epi=0, y=y_wt) when y_wt is known
    if use_wt_anchor:
        assert eff_y_wt is not None
        fit_add = np.concatenate([[0.0], r1_add])
        fit_epi = np.concatenate([[0.0], r1_epi])
        fit_y = np.concatenate([[float(eff_y_wt)], r1_y])
    else:
        fit_add = r1_add
        fit_epi = r1_epi
        fit_y = r1_y

    # 3. Fit Eq. (6) Monotonic 2-State Boltzmann Link g_theta + Empirical-Bayes ANOVA-1,2 + PLM Laplace GP
    post_cand, extrap_summary = _fit_and_predict_wetlab_epistatic_boltzmann_gp(
        fit_add,
        fit_epi,
        fit_y,
        tr_blocks,
        cand_add,
        cand_epi,
        te_blocks,
        n_cv_folds=n_cv_folds,
        seed=seed,
    )
    mu_post = post_cand.mean
    sigma_post = post_cand.epistemic_std
    total_std = post_cand.std
    ucb_scores = mu_post + float(ucb_beta) * sigma_post

    # 4. Internal Single-Mutant Additive Baseline: 1D monotonic Boltzmann g_1d(Delta E_add) + empirical single sum
    boltz_1d_params = fit_1d_boltzmann_monotonic(fit_add, fit_y)
    pred_add_boltz = eval_1d_boltzmann_monotonic(boltz_1d_params, cand_add)

    # Empirical single-mutant sum baseline (using linear regression on single-site dE_add for unmeasured singles)
    emp_single_scores = np.zeros(len(cand_parsed), dtype=np.float64)
    yw_ref = float(eff_y_wt) if eff_y_wt is not None else float(np.median(r1_y))
    r1_single_mask = np.array([len(pm.positions) == 1 for pm in r1_parsed], dtype=bool)
    if int(np.sum(r1_single_mask)) >= 2 and float(np.std(r1_add[r1_single_mask])) > 1.0e-8:
        s_x = r1_add[r1_single_mask]
        s_dy = r1_y[r1_single_mask] - yw_ref
        slope_1 = max(0.0, float(np.cov(s_x, s_dy, bias=True)[0, 1] / max(1.0e-12, float(np.var(s_x)))))
        intercept_1 = float(np.mean(s_dy) - slope_1 * float(np.mean(s_x)))
    else:
        slope_1, intercept_1 = 1.0, 0.0

    for c_idx, pm_c in enumerate(cand_parsed):
        s_sum = 0.0
        n_unobs = 0
        for p_i, a_i in zip(pm_c.positions, pm_c.mut_aa_ids):
            if (p_i, a_i) in singles_lookup:
                s_sum += float(singles_lookup[(p_i, a_i)] - yw_ref)
            else:
                n_unobs += 1
        if n_unobs > 0 and len(pm_c.positions) > 0:
            # Fallback proportional share of zero-shot single-site additive prior for unmeasured alleles
            frac_unobs = float(n_unobs) / float(len(pm_c.positions))
            s_sum += frac_unobs * (slope_1 * float(cand_add[c_idx]) + float(len(pm_c.positions)) * intercept_1)
        emp_single_scores[c_idx] = yw_ref + s_sum

    # 5. Assemble ranked wet-lab design plates (Top-24 & Top-96)
    primary_rank_scores = ucb_scores if crit == "ucb" else mu_post
    rank_order = np.argsort(-primary_rank_scores, kind="mergesort")

    ranked_candidates: list[WetLabPlateCandidate] = []
    for rk_pos, c_idx in enumerate(rank_order.tolist(), start=1):
        pm_c = cand_parsed[int(c_idx)]
        pkt_summary = summarize_mutant_pocket_geometry(
            pm_c,
            ca_coords,
            active_pocket_residues=pkt_res,
            active_pocket_center_xyz=pkt_center,
        )
        ranked_candidates.append(
            WetLabPlateCandidate(
                rank=rk_pos,
                plate_24_well=format_microplate_well(rk_pos, plate_size=24),
                plate_96_well=format_microplate_well(rk_pos, plate_size=96),
                mutant=format_canonical_mutant_string(pm_c),
                positions_0based=pm_c.positions,
                mutation_order=len(pm_c.positions),
                predicted_activity_mu=float(mu_post[c_idx]),
                epistemic_uncertainty_sigma=float(sigma_post[c_idx]),
                total_predictive_std=float(total_std[c_idx]),
                ucb_score=float(ucb_scores[c_idx]),
                zero_shot_delta_log_p_total=float(cand_tot[c_idx]),
                zero_shot_delta_log_p_add=float(cand_add[c_idx]),
                zero_shot_delta_log_p_epi=float(cand_epi[c_idx]),
                additive_baseline_activity=float(pred_add_boltz[c_idx]),
                pocket_distance_summary=pkt_summary,
                true_activity=(float(cand_true_arr[c_idx]) if cand_true_arr is not None else None),
            )
        )

    top_24_plate = [c.to_dict() for c in ranked_candidates[:24]]
    top_96_plate = [c.to_dict() for c in ranked_candidates[:96]]

    eval_report: dict[str, Any] | None = None
    if cand_true_arr is not None:
        pos_act_thresh = float(eff_y_wt) if eff_y_wt is not None else None
        eval_report = {
            "epistatic_gp_ucb": evaluate_wetlab_enzyme_screening_metrics(
                ucb_scores,
                cand_true_arr,
                y_wt=eff_y_wt,
                wt_sequence=wt_tokens,
                mutant_specs=cand_parsed,
                single_mutant_activities=singles_lookup,
                positive_score_threshold=pos_act_thresh,
            ),
            "epistatic_gp_mean": evaluate_wetlab_enzyme_screening_metrics(
                mu_post,
                cand_true_arr,
                y_wt=eff_y_wt,
                wt_sequence=wt_tokens,
                mutant_specs=cand_parsed,
                single_mutant_activities=singles_lookup,
                positive_score_threshold=pos_act_thresh,
            ),
            "zero_shot_eq5_prior": evaluate_wetlab_enzyme_screening_metrics(
                cand_tot,
                cand_true_arr,
                y_wt=eff_y_wt,
                wt_sequence=wt_tokens,
                mutant_specs=cand_parsed,
                single_mutant_activities=singles_lookup,
                positive_score_threshold=0.0,
            ),
            "single_mutant_additive_boltzmann": evaluate_wetlab_enzyme_screening_metrics(
                pred_add_boltz,
                cand_true_arr,
                y_wt=eff_y_wt,
                wt_sequence=wt_tokens,
                mutant_specs=cand_parsed,
                single_mutant_activities=singles_lookup,
                positive_score_threshold=pos_act_thresh,
            ),
            "empirical_single_additive_sum": evaluate_wetlab_enzyme_screening_metrics(
                emp_single_scores,
                cand_true_arr,
                y_wt=eff_y_wt,
                wt_sequence=wt_tokens,
                mutant_specs=cand_parsed,
                single_mutant_activities=singles_lookup,
                positive_score_threshold=pos_act_thresh,
            ),
        }

    return WetLabEnzymeWorkflowResult(
        track=eff_track,
        ucb_beta=float(ucb_beta),
        ranking_criterion=crit,
        n_round1_variants=n_r1,
        n_candidates=len(cand_parsed),
        y_wt=eff_y_wt,
        active_pocket_residues_0based=pkt_res,
        msa_context_summary=msa_meta,
        extrapolator_summary=extrap_summary,
        top_24_plate=top_24_plate,
        top_96_plate=top_96_plate,
        all_ranked_candidates=ranked_candidates,
        evaluation=eval_report,
    )


__all__ = [
    "WETLAB_ENZYME_ACTIVITY_PREFIXES",
    "WetLabEnzymeWorkflowResult",
    "WetLabPlateCandidate",
    "compute_ndcg_at_10pct",
    "evaluate_wetlab_enzyme_screening_metrics",
    "format_canonical_mutant_string",
    "format_microplate_well",
    "is_wetlab_enzyme_activity_assay",
    "prepare_filtered_homolog_msa_context",
    "run_wetlab_enzyme_round1_to_high_order_workflow",
    "summarize_mutant_pocket_geometry",
]
