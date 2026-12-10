"""Module 2: Three-Way Statistical vs PLM Likelihood vs AF3/ESMFold2 Benchmark (Evolutionary Memory Trap).

Evaluates family-assigned candidate pools (Experiment 4.2 E20 / ProGen3 / 22-PLM phase-space pools,
``statistical_ladder_20261106`` variants, and controlled ``35M / 150M / 650M`` ``{AR, MLM-15%, MDM}``
prefix-continuation & infilling pools on the 8 Potts/GEMME-equipped domains) across four disjoint
sequence-identity strata:
  - ``ge_0p70``     (``>= 70%``)
  - ``0p30_to_0p70`` (``30–70%``, ``[0.30, 0.70)``)
  - ``0p20_to_0p30`` (``20–30%``, ``[0.20, 0.30)``)
  - ``lt_0p20``     (``< 20%`` strictly novel low-identity stratum)

Joins for every candidate:
  1. Explicit family statistical scores: ``Potts`` Hamiltonian (``fields + couplings``),
     ``Profile`` independent-site log-likelihood, and official 3-repeat ``GEMME`` combined
     evolutionary effect (verified ``< 1e-12`` against 36,191 frozen official GEMME rows;
     transparently refusing unalignable sequences without silent zeros).
  2. ``PLM`` native log-likelihood (``bits/res``) + ``H_seq`` & ``distinct_5mer`` controls.
  3. ``AlphaFold 3`` (``pTM``, ``pLDDT``, optional WT ``TM-score``) side-by-side with stored
     ``ESMFold2`` (``pTM``, ``pLDDT``, ``TM-score``).

Computes within-stratum & cross-stratum Spearman ``rho(PLM, Potts/GEMME/Profile)``,
``rho(PLM, AF3)``, ``rho(Potts/GEMME/Profile, AF3)``, FWL partial Spearman
``rho(PLM, AF3 | Potts, GEMME, H_seq)``, top-``1/k`` selection curves, and
``AF3`` vs ``ESMFold2`` concordance.
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, rankdata

from ..evolutionary_benchmark.family_potts import FamilyModel, encode as encode_aa20, load_family_model
from ..core import pdb_utils as fr
from ..core import fold_geometry as fg
from ..probing.extractor import LoadedCheckpoint, load_natural_checkpoint
from .corpus import seq_sha256
from ..core.io import write_json_with_sha256
from .generation_eval import (
    CONFIDENT_MIN_PLDDT,
    CONFIDENT_MIN_PTM,
    DEFAULT_SAMPLING_TEMPERATURE,
    DEFAULT_UNMASK_STEPS,
    AF3RunnerConfig,
    _autocast_ctx,
    _deterministic_seed,
    _mask_sampling_logits,
    compute_sequence_regularity_metrics,
    is_canonical_aa20,
    parse_af3_cif_ca_trace,
    run_af3_single_sequence_batch,
    score_sequences_native_likelihood,
)
from .objectives import decode_aa_tokens, encode_aa_sequence
from .spec import (
    AA20,
    BOS_TOKEN_ID,
    LN2,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    VOCAB_AA,
    canonicalize_objective,
    slugify_token,
)

MEMORY_TRAP_SCHEMA = "three_way_memory_trap_eval_v1"
MEMORY_TRAP_CANDIDATE_SCHEMA = "memory_trap_candidate_v1"

SEALED_8_DOMAINS: tuple[str, ...] = (
    "1E0L",
    "1F0M",
    "1IFY",
    "1V1C",
    "2K1B",
    "2LGW",
    "2LVN",
    "3DKM",
)

IDENTITY_STRATA_ORDER: tuple[str, ...] = (
    "ge_0p70",
    "0p30_to_0p70",
    "0p20_to_0p30",
    "lt_0p20",
)

SELECTION_TOP_K_DENOMS: tuple[int, ...] = (2, 4, 10, 20)  # top 1/2 (50%), 1/4 (25%), 1/10 (10%), 1/20 (5%)
LZ_BL_7_CLASSES: tuple[str, ...] = ("IMVL", "FWY", "G", "P", "CAST", "NHQED", "RK")
AA20_INDEX: dict[str, int] = {aa: idx for idx, aa in enumerate(AA20)}

DEFAULT_FAMILY_REF_REL = Path("data/pairwise_assets/family_references_jointh_20261013")
DEFAULT_MSA_DIR_REL = Path("data/pairwise_assets/same12_provenance_20260924/msa")
DEFAULT_WT_REF_MANIFEST_REL = Path(
    "results/R6/e20_wild_type_references_20261013/freeze/wild_type_references.json"
)
DEFAULT_PAIRWISE_GEMME_REL = Path("results/extensions/explicit_statistics_pairwise_20261109/gemme")
DEFAULT_STAT_LADDER_REL = Path("results/extensions/statistical_ladder_20261106")
DEFAULT_E20_PER_SEQ_REL = Path(
    "results/R6/e20_confirmatory_20261013/e20conf_measure_cpu/per_sequence.jsonl"
)
DEFAULT_PG3RB_PER_SEQ_REL = Path(
    "results/R6/progen3_robustness_20261015/pg3rb_bfloat16_measure_cpu/per_sequence.jsonl"
)
DEFAULT_EXP42_FOLDED_REL = Path(
    "results/open_model_audit/representation_vs_head/unified_yardstick/exp4_2_phase_space/folded"
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def classify_homology_stratum(identity_frac: float) -> str:
    """Assign sequence identity in ``[0.0, 1.0]`` into one of the four disjoint strata."""
    if not math.isfinite(float(identity_frac)):
        raise ValueError(f"Non-finite sequence identity: {identity_frac!r}")
    val = float(identity_frac)
    if val >= 0.70:
        return "ge_0p70"
    if val >= 0.30:
        return "0p30_to_0p70"
    if val >= 0.20:
        return "0p20_to_0p30"
    return "lt_0p20"


# --------------------------------------------------------------------------- #
# 1. Exact GEMME Combined Matrix Loader + Potts & Profile Family Scorer
# --------------------------------------------------------------------------- #


def _read_fasta_sequences(path: Path) -> list[str]:
    seqs: list[str] = []
    cur: list[str] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur).upper())
            cur = []
        else:
            cur.append("".join(line.split()).upper())
    if cur:
        seqs.append("".join(cur).upper())
    return seqs


def load_gemme_combined_matrix_from_work_dir(work_dir: Path) -> tuple[str, np.ndarray]:
    """Reconstruct exact ``(L, 20)`` official GEMME combined effect matrix from ``work/``.

    Reproduces ``pred.R:normalizePredWithNbSeqsPC`` / ``normalizePredWithNbSeqsPCSelMult``
    (``alpha=0.6``, ``alphabet='lz-bl.7'``) to ``< 1e-12`` across all single & multi-mutants.
    Also supports direct ``*_normPred_evolCombi.txt`` ``20 x L`` matrix files when GEMME was
    invoked without ``-m``.
    """
    work_dir = Path(work_dir)
    focus_fa = work_dir / "focus.fasta"
    if not focus_fa.is_file():
        raise FileNotFoundError(f"Missing GEMME focus.fasta in {work_dir}")
    wt_seqs = _read_fasta_sequences(focus_fa)
    if not wt_seqs or not is_canonical_aa20(wt_seqs[0]):
        raise ValueError(f"Invalid WT sequence in {focus_fa}")
    wt = wt_seqs[0]
    length = len(wt)

    # Check if focus_normPred_evolCombi.txt is already a full 20 x L matrix (simple=TRUE run)
    combi_candidates = sorted(work_dir.glob("*_normPred_evolCombi.txt"))
    if len(combi_candidates) == 1:
        lines = [ln.strip().split() for ln in combi_candidates[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) == 21 and len(lines[0]) == length:
            mat_direct = np.zeros((length, VOCAB_AA), dtype=np.float64)
            valid_direct = True
            for row in lines[1:]:
                aa_tok = row[0].strip('"').upper()
                if aa_tok not in AA20_INDEX or len(row) != length + 1:
                    valid_direct = False
                    break
                ri = AA20_INDEX[aa_tok]
                for col_j in range(length):
                    cell = row[col_j + 1].strip('"')
                    mat_direct[col_j, ri] = 0.0 if cell == "NA" else float(cell)
            if valid_direct:
                for col_j, wt_ch in enumerate(wt):
                    mat_direct[col_j, AA20_INDEX[wt_ch]] = 0.0
                return wt, mat_direct

    jet_path = work_dir / "focus_jet.res"
    ali_path = work_dir / "alignment.fasta"
    epi_path = work_dir / "focus_pred_evolEpi.txt"
    for req in (jet_path, ali_path, epi_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing GEMME artifact {req.name} in {work_dir}")

    jet_lines = [ln.split() for ln in jet_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hdr = jet_lines[0]
    trace_col = hdr.index("traceMax") if "traceMax" in hdr else hdr.index("trace")
    trace = np.asarray([float(r[trace_col]) for r in jet_lines[1:]], dtype=np.float64)
    if trace.shape != (length,):
        raise ValueError(f"{jet_path}: trace length {trace.shape} != WT length {length}")

    ali_seqs = _read_fasta_sequences(ali_path)
    if not ali_seqs or len(ali_seqs[0]) != length:
        raise ValueError(f"{ali_path}: query length mismatch vs focus.fasta ({length})")

    nb_seqs = np.zeros((VOCAB_AA, length), dtype=np.float64)
    for seq in ali_seqs:
        if len(seq) < length:
            continue
        for j in range(length):
            idx = AA20_INDEX.get(seq[j])
            if idx is not None:
                nb_seqs[idx, j] += 1.0

    nbseqs_alph: dict[str, np.ndarray] = {}
    aa_to_cls: dict[str, str] = {}
    for cls in LZ_BL_7_CLASSES:
        rows = [AA20_INDEX[ch] for ch in cls]
        nbseqs_alph[cls] = nb_seqs[rows, :].sum(axis=0)
        for ch in cls:
            aa_to_cls[ch] = cls
    max_ref_val = float(sum(nbseqs_alph.values()).max())
    if max_ref_val <= 1.0:
        raise ValueError(f"{ali_path}: degenerate alignment depth maxRefVal={max_ref_val}")

    epi_lines = [ln.strip().split() for ln in epi_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    evol_dist = np.zeros((VOCAB_AA, length), dtype=np.float64)
    for row in epi_lines[1:]:
        aa_ch = row[0].strip('"').upper()
        ri = AA20_INDEX[aa_ch]
        if len(row) != length + 1:
            raise ValueError(f"{epi_path}: row {aa_ch} has {len(row) - 1} cols, expected {length}")
        evol_dist[ri, :] = [float(x) for x in row[1:]]

    # Exact pred.R findMinDist NA criterion: NA iff <= 1 sequence in ali carries residue a != wt[j]
    is_na = np.zeros((VOCAB_AA, length), dtype=bool)
    for j in range(length):
        wt_ch = wt[j]
        for ri, ch in enumerate(AA20):
            if ch != wt_ch and nb_seqs[ri, j] <= 1.0:
                is_na[ri, j] = True

    valid_ed = evol_dist[~is_na]
    max_ed = float(valid_ed.max()) if valid_ed.size > 0 and float(valid_ed.max()) > 0.0 else 1.0
    log_inv_ref = math.log(1.0 / max_ref_val)
    alpha = 0.6

    mat = np.zeros((length, VOCAB_AA), dtype=np.float64)
    for j in range(length):
        wt_ch = wt[j]
        cls_wt = aa_to_cls[wt_ch]
        for ri, ch in enumerate(AA20):
            if ch == wt_ch:
                mat[j, ri] = 0.0
                continue
            cls_mut = aa_to_cls[ch]
            ratio = math.log(max(1.0, float(nbseqs_alph[cls_mut][j])) / float(nbseqs_alph[cls_wt][j]))
            val = -log_inv_ref if is_na[ri, j] else (float(evol_dist[ri, j]) / max_ed) * log_inv_ref * (-1.0)
            mat[j, ri] = -(alpha * val - (1.0 - alpha) * ratio) * float(trace[j])
    return wt, mat


def load_domain_gemme_matrix(
    domain_dir: Path,
    *,
    expected_wt: str | None = None,
) -> tuple[str, np.ndarray, int]:
    """Load and average all official repeat GEMME ``(L, 20)`` matrices under ``<domain_dir>/``."""
    domain_dir = Path(domain_dir)
    if not domain_dir.is_dir():
        raise FileNotFoundError(f"GEMME domain directory not found: {domain_dir}")

    work_dirs = sorted(domain_dir.glob("**/repeat*/work"))
    if not work_dirs and (domain_dir / "work").is_dir():
        work_dirs = [domain_dir / "work"]
    if not work_dirs:
        raise FileNotFoundError(f"No GEMME repeat*/work directories found under {domain_dir}")

    matrices: list[np.ndarray] = []
    wt_ref: str | None = None
    for wd in work_dirs:
        wt, mat = load_gemme_combined_matrix_from_work_dir(wd)
        if wt_ref is None:
            wt_ref = wt
        elif wt != wt_ref:
            raise ValueError(f"WT mismatch across GEMME repeats in {domain_dir}: {wt!r} vs {wt_ref!r}")
        if expected_wt is not None and wt != expected_wt:
            raise ValueError(f"{domain_dir.name}: GEMME WT ({len(wt)} aa) != expected WT ({len(expected_wt)} aa)")
        matrices.append(mat)

    mean_mat = np.mean(np.stack(matrices, axis=0), axis=0)
    assert wt_ref is not None
    return wt_ref, mean_mat, len(matrices)


@dataclass(frozen=True)
class FamilyStatisticalScorer:
    """Unified explicit statistical scorer (Potts + Profile + GEMME + Homology) for one family."""

    domain: str
    family_model: FamilyModel
    gemme_matrix: np.ndarray | None  # shape (L, 20), 0.0 on WT diagonal; higher = more favourable
    gemme_n_repeats: int
    msa_sequences: tuple[str, ...] = ()
    wt_ca_trace: np.ndarray | None = None

    @property
    def length(self) -> int:
        return self.family_model.length

    @property
    def wildtype(self) -> str:
        return self.family_model.wildtype

    def score_sequence(
        self,
        sequence: str,
        *,
        identity_reference: str = "msa_max",
    ) -> dict[str, Any]:
        """Score one sequence on Potts, Profile, GEMME, and family homology; refuse unalignable inputs cleanly."""
        seq = str(sequence).strip().upper()
        if not is_canonical_aa20(seq):
            return {
                "aligned": False,
                "refusal_reason": "non_canonical_or_empty_sequence",
                "potts_score": None,
                "potts_fields": None,
                "potts_couplings": None,
                "profile_score": None,
                "gemme_score": None,
                "wt_identity": None,
                "msa_max_identity": None,
                "reference_identity": None,
                "homology_stratum": None,
            }
        if len(seq) != self.length:
            return {
                "aligned": False,
                "refusal_reason": f"length_mismatch:{len(seq)}!={self.length}",
                "potts_score": None,
                "potts_fields": None,
                "potts_couplings": None,
                "profile_score": None,
                "gemme_score": None,
                "wt_identity": None,
                "msa_max_identity": None,
                "reference_identity": None,
                "homology_stratum": None,
            }

        codes = encode_aa20(seq)
        wt_codes = encode_aa20(self.wildtype)
        idx = np.arange(self.length)

        fields = float(self.family_model.h[idx, codes].sum())
        pair = self.family_model.J[idx[:, None], idx[None, :], codes[:, None], codes[None, :]]
        couplings = float(np.triu(pair, k=1).sum())
        potts_full = float(fields + couplings)

        wt_fields = float(self.family_model.h[idx, wt_codes].sum())
        wt_pair = self.family_model.J[idx[:, None], idx[None, :], wt_codes[:, None], wt_codes[None, :]]
        wt_potts = float(wt_fields + float(np.triu(wt_pair, k=1).sum()))

        profile_ll = float(self.family_model.log_profile[idx, codes].sum())
        wt_profile_ll = float(self.family_model.log_profile[idx, wt_codes].sum())

        gemme_val: float | None = None
        if self.gemme_matrix is not None:
            gemme_val = float(self.gemme_matrix[idx, codes].sum())

        wt_id = float(np.mean(codes == wt_codes))
        if self.msa_sequences:
            msa_id = float(fr.max_msa_identity(seq, self.msa_sequences)) / 100.0
            msa_id = max(msa_id, wt_id)
        else:
            msa_id = wt_id

        if identity_reference == "wt":
            ref_id = wt_id
        elif identity_reference == "msa_max":
            ref_id = msa_id
        else:
            raise ValueError(f"Unsupported identity_reference {identity_reference!r}; expected 'msa_max' or 'wt'")

        return {
            "aligned": True,
            "refusal_reason": None,
            "potts_score": potts_full,
            "potts_delta_vs_wt": float(potts_full - wt_potts),
            "potts_fields": fields,
            "potts_couplings": couplings,
            "profile_score": profile_ll,
            "profile_delta_vs_wt": float(profile_ll - wt_profile_ll),
            "gemme_score": gemme_val,
            "wt_identity": wt_id,
            "msa_max_identity": msa_id,
            "reference_identity": ref_id,
            "homology_stratum": classify_homology_stratum(ref_id),
        }


def load_sealed8_family_scorers(
    *,
    repo_root: Path,
    domains: Sequence[str] = SEALED_8_DOMAINS,
    family_ref_dir: Path | None = None,
    msa_dir: Path | None = None,
    gemme_root_dir: Path | None = None,
    wt_manifest_path: Path | None = None,
    require_gemme: bool = True,
) -> dict[str, FamilyStatisticalScorer]:
    """Load Potts + Profile + 3-repeat GEMME + MSA + WT C-alpha scorers for the 8 sealed domains."""
    root = Path(repo_root)
    f_dir = Path(family_ref_dir) if family_ref_dir is not None else (root / DEFAULT_FAMILY_REF_REL)
    m_dir = Path(msa_dir) if msa_dir is not None else (root / DEFAULT_MSA_DIR_REL)
    g_dir = Path(gemme_root_dir) if gemme_root_dir is not None else (root / DEFAULT_PAIRWISE_GEMME_REL)
    w_man = Path(wt_manifest_path) if wt_manifest_path is not None else (root / DEFAULT_WT_REF_MANIFEST_REL)

    wt_traces: dict[str, np.ndarray] = {}
    if w_man.is_file():
        manifest = fr.load_reference_manifest(w_man)
        for dom in domains:
            entry = (manifest.get("domains") or {}).get(dom)
            if entry is not None:
                pdb_p = w_man.parent / entry["pdb"]
                if pdb_p.is_file():
                    wt_traces[dom] = fg.parse_ca_trace(pdb_p.read_text(encoding="utf-8"))

    scorers: dict[str, FamilyStatisticalScorer] = {}
    for dom in domains:
        fmodel = load_family_model(dom, directory=f_dir)
        msa_rows: tuple[str, ...] = ()
        msa_file = m_dir / f"{dom}.pdb.fasta"
        if msa_file.is_file():
            msa_rows = tuple(fr.load_msa(m_dir, dom, fmodel.length))
        else:
            alt = m_dir / f"{dom}.fasta"
            if alt.is_file():
                msa_rows = tuple(seq for _, seq in fr.read_fasta(alt))

        gemme_mat: np.ndarray | None = None
        n_rep = 0
        cand_g = g_dir / f"{dom}.pdb"
        if not cand_g.is_dir():
            cand_g = g_dir / dom
        if cand_g.is_dir():
            _, gemme_mat, n_rep = load_domain_gemme_matrix(cand_g, expected_wt=fmodel.wildtype)
        elif require_gemme:
            raise FileNotFoundError(f"Required GEMME directory missing for {dom}: {cand_g}")

        scorers[dom] = FamilyStatisticalScorer(
            domain=dom,
            family_model=fmodel,
            gemme_matrix=gemme_mat,
            gemme_n_repeats=n_rep,
            msa_sequences=msa_rows,
            wt_ca_trace=wt_traces.get(dom),
        )
    return scorers


# --------------------------------------------------------------------------- #
# 2. Controlled Checkpoint Prefix-Continuation & Infilling Family Sampler
# --------------------------------------------------------------------------- #


@torch.no_grad()
def sample_controlled_family_continuation_and_infilling(
    loaded: LoadedCheckpoint,
    scorers: Mapping[str, FamilyStatisticalScorer],
    *,
    n_per_stratum_target: int = 12,
    keep_fractions: Sequence[float] = (0.80, 0.50, 0.25, 0.05),
    temperature: float = DEFAULT_SAMPLING_TEMPERATURE,
    n_unmask_steps: int = DEFAULT_UNMASK_STEPS,
    batch_size: int = 64,
    precision: str = "bf16",
    seed: int = 20261129,
    identity_reference: str = "wt",
) -> list[dict[str, Any]]:
    """Generate length-exact prefix-continuation / infilling candidates across homology strata.

    - For ``AR``: conditions on the N-terminal prefix of length ``round(keep_frac * L)`` of the
      family template and ancestrally samples the remaining ``L - k`` C-terminal residues.
    - For ``MLM-15%`` & ``MDM`` (``oa_uniform``): generates both N-terminal prefix continuations
      and random-subset infillings holding ``round(keep_frac * L)`` template residues fixed while
      iteratively unmasking the remaining positions over ``n_unmask_steps`` steps.
    Spanning ``keep_fractions = (0.80, 0.50, 0.25, 0.05)`` populates all four identity strata
    (``>=70%``, ``30–70%``, ``20–30%``, and ``<20%``) while preserving exact family length ``L``.
    """
    canon_obj = canonicalize_objective(loaded.objective)
    was_training = loaded.model.training
    loaded.model.eval()
    device = next(loaded.model.parameters()).device
    autocast_ctx = _autocast_ctx(device, precision)

    raw_candidates: list[dict[str, Any]] = []
    try:
        for dom in sorted(scorers):
            scorer = scorers[dom]
            wt_seq = scorer.wildtype
            wt_tokens = encode_aa_sequence(wt_seq)
            length = scorer.length

            # Templates: WT + any ungapped canonical homologs of exact length L for natural diversity
            templates: list[np.ndarray] = [wt_tokens]
            for h_seq in scorer.msa_sequences[:32]:
                clean_h = h_seq.replace("-", "").replace(".", "").upper()
                if len(clean_h) == length and is_canonical_aa20(clean_h):
                    templates.append(encode_aa_sequence(clean_h))

            modes = ["prefix_continuation"] if canon_obj == "ar" else ["prefix_continuation", "random_infilling"]
            n_each = max(1, math.ceil(float(n_per_stratum_target) / float(len(modes))))

            for k_frac in keep_fractions:
                n_keep = min(length - 1, max(0, int(round(float(k_frac) * float(length)))))
                for cond_mode in modes:
                    cell_seed = _deterministic_seed(
                        seed, f"{loaded.checkpoint_id}|{dom}|{cond_mode}|{k_frac:.3f}"
                    )
                    rng = np.random.default_rng(cell_seed)
                    gen = torch.Generator(device=device)
                    gen.manual_seed(cell_seed + 13)

                    tmpl_picks = rng.integers(0, len(templates), size=n_each)
                    base_mat = np.stack([templates[int(ti)] for ti in tmpl_picks], axis=0)  # (B, L)
                    bsz = n_each

                    if canon_obj == "ar":
                        input_ids = torch.full((bsz, length), PAD_TOKEN_ID, dtype=torch.long, device=device)
                        input_ids[:, 0] = BOS_TOKEN_ID
                        emitted = torch.from_numpy(base_mat).to(device=device, dtype=torch.long)
                        if n_keep > 0 and length > 1:
                            end_pref = min(n_keep, length - 1)
                            input_ids[:, 1 : end_pref + 1] = emitted[:, :end_pref]
                            if n_keep < length:
                                input_ids[:, n_keep] = emitted[:, n_keep - 1]
                        for step in range(n_keep, length):
                            with autocast_ctx:
                                logits = loaded.model(input_ids[:, : step + 1], right_padded=True)
                            masked = _mask_sampling_logits(logits[:, -1, :], temperature=temperature)
                            probs = F.softmax(masked, dim=-1)
                            sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                            emitted[:, step] = sampled
                            if step + 1 < length:
                                input_ids[:, step + 1] = sampled
                        out_np = emitted.cpu().numpy()
                    else:
                        padded_len = ((length + 7) // 8) * 8
                        pos = torch.arange(padded_len, device=device, dtype=torch.long).unsqueeze(0)
                        valid = pos < length
                        tokens = torch.full((bsz, padded_len), PAD_TOKEN_ID, dtype=torch.long, device=device)
                        tokens[:, :length] = torch.from_numpy(base_mat).to(device=device, dtype=torch.long)

                        gen_mask = torch.zeros((bsz, padded_len), dtype=torch.bool, device=device)
                        if cond_mode == "prefix_continuation":
                            gen_mask[:, n_keep:length] = True
                        else:
                            n_gen = length - n_keep
                            m_noise = torch.rand(
                                (bsz, padded_len), device=device, generator=gen, dtype=torch.float32
                            )
                            m_prio = torch.where(valid, m_noise, torch.full_like(m_noise, 2.0))
                            m_ord = torch.argsort(m_prio, dim=-1)
                            gen_mask.scatter_(1, m_ord, (pos < n_gen).expand(bsz, padded_len))
                            gen_mask = gen_mask & valid

                        tokens = torch.where(gen_mask, MASK_TOKEN_ID, tokens)
                        n_to_unmask = gen_mask.sum(dim=-1)  # (B,)

                        # Uniform-random unmasking order strictly across masked positions
                        u_noise = torch.rand(
                            (bsz, padded_len), device=device, generator=gen, dtype=torch.float32
                        )
                        u_prio = torch.where(gen_mask, u_noise, torch.full_like(u_noise, 2.0))
                        u_ord = torch.argsort(u_prio, dim=-1)
                        u_rank = torch.zeros_like(u_ord)
                        u_rank.scatter_(1, u_ord, pos.expand(bsz, padded_len))

                        for s in range(int(n_unmask_steps)):
                            lo = torch.round(n_to_unmask.float() * (float(s) / float(n_unmask_steps))).long()
                            hi = (
                                n_to_unmask
                                if s == int(n_unmask_steps) - 1
                                else torch.round(
                                    n_to_unmask.float() * (float(s + 1) / float(n_unmask_steps))
                                ).long()
                            )
                            step_m = gen_mask & (u_rank >= lo.unsqueeze(1)) & (u_rank < hi.unsqueeze(1))
                            if not bool(step_m.any()):
                                continue
                            with autocast_ctx:
                                logits = loaded.model(tokens, valid)
                            masked = _mask_sampling_logits(logits, temperature=temperature)
                            probs = F.softmax(masked, dim=-1)
                            draws = torch.multinomial(
                                probs.reshape(-1, probs.shape[-1]),
                                num_samples=1,
                                generator=gen,
                            ).reshape(bsz, padded_len)
                            tokens = torch.where(step_m, draws, tokens)
                        out_np = tokens[:, :length].cpu().numpy()

                    for row_i in range(bsz):
                        seq = decode_aa_tokens(out_np[row_i])
                        cid = (
                            f"{dom}_{slugify_token(loaded.checkpoint_id)}_{cond_mode}"
                            f"_kf{int(round(k_frac * 100)):02d}_{row_i:03d}"
                        )
                        raw_candidates.append(
                            {
                                "seq_id": cid,
                                "domain": dom,
                                "model_id": loaded.checkpoint_id,
                                "objective": loaded.objective,
                                "paradigm_display": loaded.paradigm_display,
                                "scale_id": loaded.scale_id,
                                "epoch": int(loaded.epoch),
                                "source_pool": "controlled_family_conditioned",
                                "conditioning_mode": cond_mode,
                                "keep_fraction": float(k_frac),
                                "sequence": seq,
                            }
                        )
    finally:
        if was_training:
            loaded.model.train()

    return enrich_memory_trap_candidates(
        raw_candidates,
        scorers=scorers,
        plm_checkpoint=loaded,
        batch_size=batch_size,
        precision=precision,
        identity_reference=identity_reference,
    )


# --------------------------------------------------------------------------- #
# 3. Pool Loaders (Exp 4.2 E20 / Phase-Space Pools) & Three-Way Enrichment
# --------------------------------------------------------------------------- #


def load_phase_space_family_pool_records(
    *,
    repo_root: Path,
    models: Sequence[str] | None = None,
    arms: Sequence[str] = ("N", "Pr", "Pr_strong", "C"),
    domains: Sequence[str] = SEALED_8_DOMAINS,
    max_per_cell: int | None = None,
) -> list[dict[str, Any]]:
    """Load family-assigned candidates + stored ESMFold2 confidences from Experiment 4.2 artifacts."""
    root = Path(repo_root)
    dom_set = set(domains)
    arm_set = set(arms)
    model_filter = set(models) if models is not None else None
    records: list[dict[str, Any]] = []
    cell_counts: dict[tuple[str, str, str], int] = defaultdict(int)

    def _accept(model_name: str, dom_name: str, arm_name: str) -> bool:
        if dom_name not in dom_set or arm_name not in arm_set:
            return False
        if model_filter is not None and model_name not in model_filter:
            return False
        key = (model_name, dom_name, arm_name)
        if max_per_cell is not None and cell_counts[key] >= int(max_per_cell):
            return False
        cell_counts[key] += 1
        return True

    for rel_p, source_tag in (
        (DEFAULT_E20_PER_SEQ_REL, "e20_confirmatory_20261013"),
        (DEFAULT_PG3RB_PER_SEQ_REL, "progen3_robustness_20261015"),
    ):
        p = root / rel_p
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                m_name = str(r.get("model") or "")
                dom = str(r.get("domain") or "")
                arm = str(r.get("arm") or "")
                if not _accept(m_name, dom, arm):
                    continue
                seq = str(r.get("sequence") or "").strip().upper()
                raw_ll = r.get("native_loglik")
                ll_bpr = (
                    float(raw_ll) / (float(len(seq)) * LN2)
                    if raw_ll is not None and len(seq) > 0 and math.isfinite(float(raw_ll))
                    else None
                )
                records.append(
                    {
                        "seq_id": str(r["id"]),
                        "domain": dom,
                        "model_id": m_name,
                        "arm": arm,
                        "source_pool": source_tag,
                        "sequence": seq,
                        "plm_loglik_bits_per_res": ll_bpr,
                        "esmfold2_plddt": float(r["plddt_mean"]) if r.get("plddt_mean") is not None else None,
                        "esmfold2_ptm": float(r["ptm"]) if r.get("ptm") is not None else None,
                        "esmfold2_tm_score": float(r["tm_score"]) if r.get("tm_score") is not None else None,
                    }
                )

    folded_root = root / DEFAULT_EXP42_FOLDED_REL
    if folded_root.is_dir():
        for model_dir in sorted(folded_root.iterdir()):
            if not model_dir.is_dir():
                continue
            m_name = model_dir.name
            if model_filter is not None and m_name not in model_filter:
                continue
            for cell_jsonl in sorted(model_dir.glob("*__*.jsonl")):
                with cell_jsonl.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        dom = str(r.get("domain") or "")
                        arm = str(r.get("arm") or "")
                        if not _accept(m_name, dom, arm):
                            continue
                        records.append(
                            {
                                "seq_id": str(r["id"]),
                                "domain": dom,
                                "model_id": m_name,
                                "arm": arm,
                                "source_pool": "exp4_2_phase_space_folded",
                                "sequence": str(r.get("sequence") or "").strip().upper(),
                                "plm_loglik_bits_per_res": None,
                                "esmfold2_plddt": float(r["plddt_mean"]) if r.get("plddt_mean") is not None else None,
                                "esmfold2_ptm": float(r["ptm"]) if r.get("ptm") is not None else None,
                                "esmfold2_tm_score": float(r["tm_score"]) if r.get("tm_score") is not None else None,
                            }
                        )
    return records


def enrich_memory_trap_candidates(
    raw_records: Sequence[Mapping[str, Any]],
    *,
    scorers: Mapping[str, FamilyStatisticalScorer],
    plm_checkpoint: LoadedCheckpoint | None = None,
    batch_size: int = 64,
    precision: str = "bf16",
    identity_reference: str = "msa_max",
    af3_scores_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Join Statistical (Potts/Profile/GEMME) + PLM Likelihood + AF3 + ESMFold2 for every candidate."""
    if not raw_records:
        return []

    # Score PLM native likelihood in one batched GPU pass when a controlled checkpoint is supplied
    plm_ll_by_idx: dict[int, float] = {}
    if plm_checkpoint is not None:
        valid_indices = [
            i for i, r in enumerate(raw_records) if is_canonical_aa20(str(r.get("sequence") or "").strip().upper())
        ]
        valid_seqs = [str(raw_records[i]["sequence"]).strip().upper() for i in valid_indices]
        if valid_seqs:
            scored = score_sequences_native_likelihood(
                plm_checkpoint.model,
                valid_seqs,
                objective=plm_checkpoint.objective,
                batch_size=batch_size,
                precision=precision,
            )
            for idx_orig, lk in zip(valid_indices, scored):
                plm_ll_by_idx[idx_orig] = float(lk["native_loglik_bits_per_res"])

    enriched: list[dict[str, Any]] = []
    for idx_row, rec in enumerate(raw_records):
        dom = str(rec["domain"])
        if dom not in scorers:
            raise KeyError(f"Domain {dom!r} missing from scorers")
        scorer = scorers[dom]
        seq = str(rec.get("sequence") or "").strip().upper()
        sid = str(rec["seq_id"])

        stat = scorer.score_sequence(seq, identity_reference=identity_reference)
        reg = (
            compute_sequence_regularity_metrics(seq)
            if is_canonical_aa20(seq)
            else {
                "length": len(seq),
                "H_seq": None,
                "distinct_5mer": None,
                "homopolymer_frac": None,
                "is_regular_sequence": False,
            }
        )

        plm_ll = (
            plm_ll_by_idx[idx_row]
            if idx_row in plm_ll_by_idx
            else (
                float(rec["plm_loglik_bits_per_res"])
                if rec.get("plm_loglik_bits_per_res") is not None
                else None
            )
        )

        af3_rec = (af3_scores_by_id or {}).get(sid)
        af3_plddt = float(af3_rec["plddt"]) if af3_rec is not None and af3_rec.get("plddt") is not None else (
            float(rec["af3_plddt"]) if rec.get("af3_plddt") is not None else None
        )
        af3_ptm = float(af3_rec["ptm"]) if af3_rec is not None and af3_rec.get("ptm") is not None else (
            float(rec["af3_ptm"]) if rec.get("af3_ptm") is not None else None
        )
        af3_tm: float | None = (
            float(rec["af3_tm_score"]) if rec.get("af3_tm_score") is not None else None
        )
        if af3_tm is None and af3_rec is not None and af3_rec.get("cif_path") and scorer.wt_ca_trace is not None:
            cif_p = Path(str(af3_rec["cif_path"]))
            if cif_p.is_file():
                ca_mob, _ = parse_af3_cif_ca_trace(cif_p)
                if ca_mob.shape == scorer.wt_ca_trace.shape:
                    af3_tm = float(fg.tm_score(ca_mob, scorer.wt_ca_trace)["tm_score"])

        enriched.append(
            {
                "schema": MEMORY_TRAP_CANDIDATE_SCHEMA,
                "seq_id": sid,
                "domain": dom,
                "model_id": str(rec.get("model_id") or (plm_checkpoint.checkpoint_id if plm_checkpoint else "unknown")),
                "plm_scorer_id": (
                    plm_checkpoint.checkpoint_id if plm_checkpoint is not None else str(rec.get("model_id") or "native")
                ),
                "source_pool": str(rec.get("source_pool") or "external"),
                "arm": rec.get("arm"),
                "conditioning_mode": rec.get("conditioning_mode"),
                "keep_fraction": rec.get("keep_fraction"),
                "sequence": seq,
                "sequence_sha256": seq_sha256(seq) if seq else "",
                "length": int(reg["length"]),
                "H_seq": reg["H_seq"],
                "distinct_5mer": reg["distinct_5mer"],
                "homopolymer_frac": reg["homopolymer_frac"],
                "is_regular_sequence": bool(reg["is_regular_sequence"]),
                **stat,
                "plm_loglik_bits_per_res": plm_ll,
                "af3_plddt": af3_plddt,
                "af3_ptm": af3_ptm,
                "af3_tm_score": af3_tm,
                "esmfold2_plddt": (
                    float(rec["esmfold2_plddt"]) if rec.get("esmfold2_plddt") is not None else None
                ),
                "esmfold2_ptm": (
                    float(rec["esmfold2_ptm"]) if rec.get("esmfold2_ptm") is not None else None
                ),
                "esmfold2_tm_score": (
                    float(rec["esmfold2_tm_score"]) if rec.get("esmfold2_tm_score") is not None else None
                ),
            }
        )
    return enriched


# --------------------------------------------------------------------------- #
# 4. Within-Stratum Spearman, FWL Partial Spearman, Top-1/k & AF3 vs ESMFold2
# --------------------------------------------------------------------------- #


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return None
    xv = x[mask]
    yv = y[mask]
    if np.all(xv == xv[0]) or np.all(yv == yv[0]):
        return None
    rx = rankdata(xv, method="average")
    ry = rankdata(yv, method="average")
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 0.0:
        return None
    return float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))


def partial_spearman_fwl(
    x: np.ndarray,
    y: np.ndarray,
    controls: np.ndarray,
    *,
    domain_labels: Sequence[str] | None = None,
    min_residual_df: int = 2,
) -> dict[str, Any]:
    """Frisch-Waugh-Lovell partial Spearman ``rho(x, y | controls [+ domain fixed effects])``.

    Mid-rank transforms ``x``, ``y``, and continuous ``controls``, projects out the SVD column
    span of ``[1, rank(controls), domain_indicators]`` via ``np.linalg.lstsq(..., rcond=None)``,
    and returns Pearson correlation of the two residual vectors.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    c_arr = np.asarray(controls, dtype=np.float64)
    if c_arr.ndim == 1:
        c_arr = c_arr[:, None]

    valid = np.isfinite(x_arr) & np.isfinite(y_arr) & np.all(np.isfinite(c_arr), axis=1)
    n_eff = int(valid.sum())
    if n_eff < 4:
        return {"rho": None, "n": n_eff, "residual_df": 0, "status": "insufficient_samples"}

    rx = rankdata(x_arr[valid], method="average")
    ry = rankdata(y_arr[valid], method="average")
    rc = np.column_stack([rankdata(c_arr[valid, j], method="average") for j in range(c_arr.shape[1])])

    cols: list[np.ndarray] = [np.ones(n_eff, dtype=np.float64), rc]
    if domain_labels is not None:
        dom_sub = [str(domain_labels[i]) for i in np.flatnonzero(valid)]
        uniq_doms = sorted(set(dom_sub))
        if len(uniq_doms) > 1:
            # Drop first sorted domain as reference level
            ind = np.zeros((n_eff, len(uniq_doms) - 1), dtype=np.float64)
            for row_i, d_val in enumerate(dom_sub):
                if d_val != uniq_doms[0]:
                    ind[row_i, uniq_doms.index(d_val) - 1] = 1.0
            cols.append(ind)

    design = np.column_stack(cols)
    eff_rank = int(np.linalg.matrix_rank(design))
    res_df = n_eff - eff_rank
    if res_df < int(min_residual_df):
        return {"rho": None, "n": n_eff, "residual_df": res_df, "status": "saturated_design"}

    bx, *_ = np.linalg.lstsq(design, rx, rcond=None)
    by, *_ = np.linalg.lstsq(design, ry, rcond=None)
    ex = rx - design @ bx
    ey = ry - design @ by

    norm_x = float(np.linalg.norm(ex))
    norm_y = float(np.linalg.norm(ey))
    scale_x = float(np.linalg.norm(rx - rx.mean()))
    scale_y = float(np.linalg.norm(ry - ry.mean()))
    if norm_x <= 1e-10 * max(1.0, scale_x) or norm_y <= 1e-10 * max(1.0, scale_y):
        return {"rho": None, "n": n_eff, "residual_df": res_df, "status": "collinear_residual"}

    rho = float(np.clip(np.dot(ex, ey) / (norm_x * norm_y), -1.0, 1.0))
    return {
        "rho": rho,
        "n": n_eff,
        "design_rank": eff_rank,
        "residual_df": res_df,
        "status": "measured",
    }


def compute_top_1_over_k_selection_curves(
    selectors: Mapping[str, np.ndarray],
    endpoint: np.ndarray,
    *,
    k_denoms: Sequence[int] = SELECTION_TOP_K_DENOMS,
) -> dict[str, Any]:
    """Compute top-``1/k`` truncation selection yield curves across competing selectors vs oracle."""
    y_all = np.asarray(endpoint, dtype=np.float64)
    out: dict[str, Any] = {}

    for sel_name, s_raw in selectors.items():
        s_arr = np.asarray(s_raw, dtype=np.float64)
        mask = np.isfinite(s_arr) & np.isfinite(y_all)
        n_pool = int(mask.sum())
        if n_pool == 0:
            out[sel_name] = {"n_pool": 0, "budgets": {}}
            continue
        s = s_arr[mask]
        y = y_all[mask]
        pool_mean = float(np.mean(y))
        # Sort descending by selector (higher = preferred); stable tie-break
        order_sel = np.argsort(-s, kind="stable")
        order_oracle = np.argsort(-y, kind="stable")

        budgets: dict[str, Any] = {}
        for k_den in k_denoms:
            frac = 1.0 / float(k_den)
            n_pick = max(1, int(math.ceil(frac * float(n_pool))))
            sel_mean = float(np.mean(y[order_sel[:n_pick]]))
            ora_mean = float(np.mean(y[order_oracle[:n_pick]]))
            gain = sel_mean - pool_mean
            ora_gap = ora_mean - pool_mean
            budgets[f"top_1_over_{int(k_den)}"] = {
                "fraction": frac,
                "n_pool": n_pool,
                "n_selected": n_pick,
                "pool_mean": pool_mean,
                "selected_mean": sel_mean,
                "gain_over_random": float(gain),
                "oracle_bound": ora_mean,
                "oracle_headroom_share": float(gain / ora_gap) if ora_gap > 1e-12 else None,
            }
        # Also include exact top-1 pick
        top1_val = float(y[order_sel[0]])
        ora1_val = float(y[order_oracle[0]])
        budgets["top_1_candidate"] = {
            "n_pool": n_pool,
            "n_selected": 1,
            "pool_mean": pool_mean,
            "selected_value": top1_val,
            "gain_over_random": float(top1_val - pool_mean),
            "oracle_bound": ora1_val,
        }
        out[sel_name] = {"n_pool": n_pool, "budgets": budgets}
    return out


def compute_af3_vs_esmfold2_concordance(
    rows: Sequence[Mapping[str, Any]],
    *,
    min_plddt: float = CONFIDENT_MIN_PLDDT,
    min_ptm: float = CONFIDENT_MIN_PTM,
) -> dict[str, Any]:
    """Quantify side-by-side ``AF3`` vs ``ESMFold2`` agreement on ``pLDDT``, ``pTM``, and pass gates."""
    paired = [
        r
        for r in rows
        if r.get("af3_plddt") is not None
        and r.get("af3_ptm") is not None
        and r.get("esmfold2_plddt") is not None
        and r.get("esmfold2_ptm") is not None
    ]
    n = len(paired)
    if n == 0:
        return {"n_paired": 0, "status": "unavailable"}

    af3_pl = np.asarray([float(r["af3_plddt"]) for r in paired], dtype=np.float64)
    esm_pl = np.asarray([float(r["esmfold2_plddt"]) for r in paired], dtype=np.float64)
    af3_ptm = np.asarray([float(r["af3_ptm"]) for r in paired], dtype=np.float64)
    esm_ptm = np.asarray([float(r["esmfold2_ptm"]) for r in paired], dtype=np.float64)

    def _pair_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        sp = _spearman_1d(a, b)
        pr = (
            float(pearsonr(a, b)[0])
            if a.size >= 3 and float(np.std(a)) > 0.0 and float(np.std(b)) > 0.0
            else None
        )
        return {
            "af3_mean": float(np.mean(a)),
            "esmfold2_mean": float(np.mean(b)),
            "mean_signed_diff_af3_minus_esmfold2": float(np.mean(a - b)),
            "mae": float(np.mean(np.abs(a - b))),
            "rmsd": float(np.sqrt(np.mean((a - b) ** 2))),
            "spearman_rho": sp,
            "pearson_r": pr,
        }

    af3_pass = (af3_pl >= float(min_plddt)) & (af3_ptm >= float(min_ptm))
    esm_pass = (esm_pl >= float(min_plddt)) & (esm_ptm >= float(min_ptm))
    agree = float(np.mean(af3_pass == esm_pass))
    p_a = float(np.mean(af3_pass))
    p_e = float(np.mean(esm_pass))
    p_chance = p_a * p_e + (1.0 - p_a) * (1.0 - p_e)
    cohen_kappa = (
        float((agree - p_chance) / (1.0 - p_chance)) if (1.0 - p_chance) > 1e-12 else None
    )

    return {
        "n_paired": n,
        "status": "measured",
        "plddt": _pair_stats(af3_pl, esm_pl),
        "ptm": _pair_stats(af3_ptm, esm_ptm),
        "pass_gate_agreement": {
            "af3_pass_rate": p_a,
            "esmfold2_pass_rate": p_e,
            "concordant_fraction": agree,
            "cohen_kappa": cohen_kappa,
        },
    }


def _within_domain_zscore(vals: np.ndarray, doms: Sequence[str]) -> np.ndarray:
    """Standardize a family-scale score (Potts / Profile / GEMME / PLM) within each domain."""
    out = np.full_like(vals, np.nan, dtype=np.float64)
    by_dom: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(doms):
        if math.isfinite(float(vals[i])):
            by_dom[str(d)].append(i)
    for idxs in by_dom.values():
        arr = vals[idxs]
        sd = float(np.std(arr))
        if sd > 1e-12:
            out[idxs] = (arr - float(np.mean(arr))) / sd
        else:
            out[idxs] = arr - float(np.mean(arr))
    return out


def analyze_stratum_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute all three-way Spearman, FWL partial Spearman, selection, & concordance stats on ``rows``."""
    aligned_rows = [r for r in rows if r.get("aligned") is True]
    n_aligned = len(aligned_rows)
    n_refused = len(rows) - n_aligned
    if n_aligned == 0:
        return {
            "n_total": len(rows),
            "n_aligned": 0,
            "n_refused": n_refused,
            "status": "empty_stratum",
        }

    doms = [str(r["domain"]) for r in aligned_rows]
    uniq_doms = sorted(set(doms))

    def _vec(key: str) -> np.ndarray:
        return np.asarray(
            [float(r[key]) if r.get(key) is not None else np.nan for r in aligned_rows],
            dtype=np.float64,
        )

    plm = _vec("plm_loglik_bits_per_res")
    potts = _vec("potts_score")
    gemme = _vec("gemme_score")
    profile = _vec("profile_score")
    h_seq = _vec("H_seq")
    d5 = _vec("distinct_5mer")
    af3_plddt = _vec("af3_plddt")
    af3_ptm = _vec("af3_ptm")
    esm_plddt = _vec("esmfold2_plddt")
    esm_ptm = _vec("esmfold2_ptm")

    # Within-domain z-scored family energies when pooling across >1 domains of different lengths L
    potts_norm = _within_domain_zscore(potts, doms) if len(uniq_doms) > 1 else potts
    gemme_norm = _within_domain_zscore(gemme, doms) if len(uniq_doms) > 1 else gemme
    prof_norm = _within_domain_zscore(profile, doms) if len(uniq_doms) > 1 else profile
    plm_norm = _within_domain_zscore(plm, doms) if len(uniq_doms) > 1 else plm

    # Also compute unweighted mean of within-domain Spearmans so pooling never masks within-family signal
    def _domain_mean_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
        vals: list[float] = []
        for d in uniq_doms:
            idx = np.asarray([i for i, dm in enumerate(doms) if dm == d], dtype=np.int64)
            v = _spearman_1d(a[idx], b[idx])
            if v is not None:
                vals.append(v)
        return float(np.mean(vals)) if vals else None

    def _pair_block(a_raw: np.ndarray, a_norm: np.ndarray, b_raw: np.ndarray) -> dict[str, Any]:
        return {
            "pooled_rho": _spearman_1d(a_norm, b_raw),
            "within_domain_mean_rho": _domain_mean_spearman(a_raw, b_raw),
        }

    # Primary structural target: AF3 when available, plus ESMFold2 side-by-side
    spearman_matrix = {
        "plm_vs_potts": _pair_block(plm, plm_norm, potts_norm),
        "plm_vs_gemme": _pair_block(plm, plm_norm, gemme_norm),
        "plm_vs_profile": _pair_block(plm, plm_norm, prof_norm),
        "plm_vs_H_seq": _pair_block(plm, plm_norm, h_seq),
        "plm_vs_distinct_5mer": _pair_block(plm, plm_norm, d5),
        "plm_vs_af3_plddt": _pair_block(plm, plm_norm, af3_plddt),
        "plm_vs_af3_ptm": _pair_block(plm, plm_norm, af3_ptm),
        "potts_vs_af3_plddt": _pair_block(potts, potts_norm, af3_plddt),
        "potts_vs_af3_ptm": _pair_block(potts, potts_norm, af3_ptm),
        "gemme_vs_af3_plddt": _pair_block(gemme, gemme_norm, af3_plddt),
        "gemme_vs_af3_ptm": _pair_block(gemme, gemme_norm, af3_ptm),
        "profile_vs_af3_plddt": _pair_block(profile, prof_norm, af3_plddt),
        "profile_vs_af3_ptm": _pair_block(profile, prof_norm, af3_ptm),
        "plm_vs_esmfold2_plddt": _pair_block(plm, plm_norm, esm_plddt),
        "plm_vs_esmfold2_ptm": _pair_block(plm, plm_norm, esm_ptm),
        "potts_vs_esmfold2_plddt": _pair_block(potts, potts_norm, esm_plddt),
        "gemme_vs_esmfold2_plddt": _pair_block(gemme, gemme_norm, esm_plddt),
    }

    # Partial correlation: rho(PLM, AF3 | Potts, GEMME, H_seq [+ domain indicators])
    controls_pgh = np.column_stack([potts_norm, gemme_norm, h_seq])
    controls_full = np.column_stack([potts_norm, gemme_norm, prof_norm, h_seq, d5])
    partial_correlations = {
        "plm_vs_af3_plddt_given_potts_gemme_H_seq": partial_spearman_fwl(
            plm_norm, af3_plddt, controls_pgh, domain_labels=doms
        ),
        "plm_vs_af3_ptm_given_potts_gemme_H_seq": partial_spearman_fwl(
            plm_norm, af3_ptm, controls_pgh, domain_labels=doms
        ),
        "plm_vs_af3_plddt_given_potts_gemme_profile_H_d5": partial_spearman_fwl(
            plm_norm, af3_plddt, controls_full, domain_labels=doms
        ),
        "plm_vs_esmfold2_plddt_given_potts_gemme_H_seq": partial_spearman_fwl(
            plm_norm, esm_plddt, controls_pgh, domain_labels=doms
        ),
        "plm_vs_esmfold2_ptm_given_potts_gemme_H_seq": partial_spearman_fwl(
            plm_norm, esm_ptm, controls_pgh, domain_labels=doms
        ),
    }

    selectors = {
        "PLM_native_loglik": plm_norm,
        "Potts_Hamiltonian": potts_norm,
        "GEMME": gemme_norm,
        "Profile": prof_norm,
    }
    selection_curves: dict[str, Any] = {}
    if int(np.isfinite(af3_plddt).sum()) > 0:
        selection_curves["af3_plddt"] = compute_top_1_over_k_selection_curves(selectors, af3_plddt)
    if int(np.isfinite(af3_ptm).sum()) > 0:
        selection_curves["af3_ptm"] = compute_top_1_over_k_selection_curves(selectors, af3_ptm)
    if int(np.isfinite(esm_plddt).sum()) > 0:
        selection_curves["esmfold2_plddt"] = compute_top_1_over_k_selection_curves(
            selectors, esm_plddt
        )
    if int(np.isfinite(esm_ptm).sum()) > 0:
        selection_curves["esmfold2_ptm"] = compute_top_1_over_k_selection_curves(selectors, esm_ptm)

    return {
        "n_total": len(rows),
        "n_aligned": n_aligned,
        "n_refused": n_refused,
        "n_domains": len(uniq_doms),
        "n_with_plm_loglik": int(np.isfinite(plm).sum()),
        "n_with_af3": int(np.isfinite(af3_plddt).sum()),
        "n_with_esmfold2": int(np.isfinite(esm_plddt).sum()),
        "spearman": spearman_matrix,
        "partial_spearman": partial_correlations,
        "top_1_over_k_selection": selection_curves,
        "af3_vs_esmfold2_concordance": compute_af3_vs_esmfold2_concordance(aligned_rows),
    }


def summarize_memory_trap_benchmark(
    candidates: Sequence[Mapping[str, Any]],
    *,
    benchmark_label: str = "three_way_memory_trap",
) -> dict[str, Any]:
    """Summarize the three-way Statistical vs Likelihood vs Structural benchmark across all 4 strata."""
    by_stratum: dict[str, list[Mapping[str, Any]]] = {s: [] for s in IDENTITY_STRATA_ORDER}
    unaligned: list[Mapping[str, Any]] = []
    for r in candidates:
        st = r.get("homology_stratum")
        if r.get("aligned") is True and st in by_stratum:
            by_stratum[str(st)].append(r)
        else:
            unaligned.append(r)

    strata_results = {s: analyze_stratum_rows(by_stratum[s]) for s in IDENTITY_STRATA_ORDER}
    familiar_ge30 = [*by_stratum["ge_0p70"], *by_stratum["0p30_to_0p70"]]
    strata_results["familiar_ge_0p30"] = analyze_stratum_rows(familiar_ge30)
    strata_results["whole_pool"] = analyze_stratum_rows(candidates)

    return {
        "schema": MEMORY_TRAP_SCHEMA,
        "created_utc": _now_utc(),
        "benchmark_label": benchmark_label,
        "n_candidates_total": len(candidates),
        "n_candidates_aligned": len(candidates) - len(unaligned),
        "n_candidates_refused": len(unaligned),
        "stratum_counts": {s: len(by_stratum[s]) for s in IDENTITY_STRATA_ORDER},
        "strata": strata_results,
        "overall_af3_vs_esmfold2_concordance": compute_af3_vs_esmfold2_concordance(
            [r for r in candidates if r.get("aligned") is True]
        ),
    }


def load_statistical_ladder_20261106_records(
    *,
    repo_root: Path,
    ladder_dir: Path | None = None,
    max_per_wildtype: int | None = None,
) -> list[dict[str, Any]]:
    """Load precomputed Potts + Profile + 3-repeat GEMME records from ``statistical_ladder_20261106``."""
    root = Path(repo_root)
    ldir = Path(ladder_dir) if ladder_dir is not None else (root / DEFAULT_STAT_LADDER_REL)
    vt_path = ldir / "inputs" / "variant_table.json"
    sup_path = ldir / "inputs" / "support.json"
    potts_path = ldir / "accepted-scores" / "potts" / "scores.json"
    gemme_dir = ldir / "accepted-scores" / "gemme"
    if not (vt_path.is_file() and sup_path.is_file() and potts_path.is_file()):
        raise FileNotFoundError(f"statistical_ladder_20261106 inputs missing under {ldir}")

    vt_doc = json.loads(vt_path.read_text(encoding="utf-8"))
    sup_doc = json.loads(sup_path.read_text(encoding="utf-8"))
    potts_doc = json.loads(potts_path.read_text(encoding="utf-8"))
    potts_by_id = {
        str(s["sample_id"]): s for s in (potts_doc.get("samples") or []) if s.get("status") == "fitted"
    }

    wt_seqs: dict[str, str] = {}
    gemme_mats: dict[str, np.ndarray] = {}
    for wt_id, wt_entry in (sup_doc.get("wildtypes") or {}).items():
        msa_rel = wt_entry.get("msa")
        if msa_rel:
            msa_p = root / str(msa_rel)
            if msa_p.is_file():
                fa_seqs = _read_fasta_sequences(msa_p)
                if fa_seqs:
                    wt_seqs[str(wt_id)] = fa_seqs[0]
        g_wt_dir = gemme_dir / str(wt_id)
        if g_wt_dir.is_dir():
            wt_s, gmat, _ = load_domain_gemme_matrix(g_wt_dir, expected_wt=wt_seqs.get(str(wt_id)))
            wt_seqs.setdefault(str(wt_id), wt_s)
            gemme_mats[str(wt_id)] = gmat

    per_wt_counts: dict[str, int] = defaultdict(int)
    records: list[dict[str, Any]] = []
    for s in vt_doc.get("samples") or []:
        sid = str(s["sample_id"])
        wt_id = str(s["wildtype_id"])
        if sid not in potts_by_id or wt_id not in wt_seqs or wt_id not in gemme_mats:
            continue
        if max_per_wildtype is not None and per_wt_counts[wt_id] >= int(max_per_wildtype):
            continue
        per_wt_counts[wt_id] += 1

        wt = wt_seqs[wt_id]
        chars = list(wt)
        gmat = gemme_mats[wt_id]
        g_score = 0.0
        for wt_aa, pos_1b, mut_aa in s.get("substitutions") or []:
            idx0 = int(pos_1b) - 1
            if chars[idx0] != str(wt_aa).upper():
                raise ValueError(f"{sid}: WT mismatch at {pos_1b} ({chars[idx0]} != {wt_aa})")
            m_up = str(mut_aa).upper()
            chars[idx0] = m_up
            g_score += float(gmat[idx0, AA20_INDEX[m_up]])
        mut_seq = "".join(chars)
        reg = compute_sequence_regularity_metrics(mut_seq)
        wt_id_frac = 1.0 - float(int(s["n_substitutions"])) / float(len(wt))
        p_row = potts_by_id[sid]

        records.append(
            {
                "schema": MEMORY_TRAP_CANDIDATE_SCHEMA,
                "seq_id": f"{wt_id}_{sid[:16]}",
                "domain": wt_id,
                "model_id": "statistical_ladder_20261106",
                "plm_scorer_id": None,
                "source_pool": "statistical_ladder_20261106",
                "arm": str(s.get("assay") or ""),
                "conditioning_mode": "dms_variant",
                "keep_fraction": wt_id_frac,
                "sequence": mut_seq,
                "sequence_sha256": seq_sha256(mut_seq),
                "length": int(reg["length"]),
                "H_seq": float(reg["H_seq"]),
                "distinct_5mer": float(reg["distinct_5mer"]),
                "homopolymer_frac": float(reg["homopolymer_frac"]),
                "is_regular_sequence": bool(reg["is_regular_sequence"]),
                "aligned": True,
                "refusal_reason": None,
                "potts_score": float(p_row["potts_delta"]),
                "potts_delta_vs_wt": float(p_row["potts_delta"]),
                "potts_fields": None,
                "potts_couplings": None,
                "profile_score": float(s["profile_delta"]),
                "profile_delta_vs_wt": float(s["profile_delta"]),
                "gemme_score": float(g_score),
                "wt_identity": float(wt_id_frac),
                "msa_max_identity": float(wt_id_frac),
                "reference_identity": float(wt_id_frac),
                "homology_stratum": classify_homology_stratum(wt_id_frac),
                "plm_loglik_bits_per_res": None,
                "af3_plddt": None,
                "af3_ptm": None,
                "af3_tm_score": None,
                "esmfold2_plddt": None,
                "esmfold2_ptm": None,
                "esmfold2_tm_score": None,
            }
        )
    return records


def run_memory_trap_pipeline(
    *,
    repo_root: Path,
    out_dir: Path,
    controlled_checkpoints: Sequence[Path] = (),
    include_phase_space_pools: bool = True,
    phase_space_models: Sequence[str] | None = ("progen2-medium", "protgpt2", "progen3-112m-bfloat16", "progen3-3b-bfloat16"),
    phase_space_arms: Sequence[str] = ("N", "Pr", "Pr_strong", "C"),
    phase_space_max_per_cell: int | None = 50,
    domains: Sequence[str] = SEALED_8_DOMAINS,
    n_per_stratum_target: int = 12,
    keep_fractions: Sequence[float] = (0.80, 0.50, 0.25, 0.05),
    identity_reference: str = "msa_max",
    batch_size: int = 64,
    precision: str = "bf16",
    seed: int = 20261129,
    device: torch.device | str = "cpu",
    af3_config: AF3RunnerConfig | None = None,
    execute_af3: bool = False,
    worker_rank: int = 0,
    num_workers: int = 1,
    resume: bool = True,
) -> dict[str, Any]:
    """End-to-end resumable Module-2 pipeline joining Potts/Profile/GEMME + PLM + AF3/ESMFold2."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates_jsonl = out_dir / "candidates_pre_af3.jsonl"
    af3_work_dir = out_dir / "af3"

    scorers = load_sealed8_family_scorers(repo_root=repo_root, domains=domains)

    all_candidates: list[dict[str, Any]] | None = None
    if resume and candidates_jsonl.is_file():
        loaded_rows = [
            json.loads(line)
            for line in candidates_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if loaded_rows:
            all_candidates = loaded_rows

    if all_candidates is None:
        built: list[dict[str, Any]] = []
        if include_phase_space_pools:
            raw_phase_space = load_phase_space_family_pool_records(
                repo_root=repo_root,
                models=phase_space_models,
                arms=phase_space_arms,
                domains=domains,
                max_per_cell=phase_space_max_per_cell,
            )
            # If controlled checkpoints are provided and raw records lack PLM likelihood, score with first checkpoint
            first_ckpt = (
                load_natural_checkpoint(controlled_checkpoints[0], device=device)
                if controlled_checkpoints
                else None
            )
            need_score = [r for r in raw_phase_space if r.get("plm_loglik_bits_per_res") is None]
            has_score = [r for r in raw_phase_space if r.get("plm_loglik_bits_per_res") is not None]
            if has_score:
                built.extend(
                    enrich_memory_trap_candidates(
                        has_score,
                        scorers=scorers,
                        plm_checkpoint=None,
                        identity_reference=identity_reference,
                    )
                )
            if need_score:
                built.extend(
                    enrich_memory_trap_candidates(
                        need_score,
                        scorers=scorers,
                        plm_checkpoint=first_ckpt,
                        batch_size=batch_size,
                        precision=precision,
                        identity_reference=identity_reference,
                    )
                )

        for ckpt_path in controlled_checkpoints:
            loaded_ck = load_natural_checkpoint(ckpt_path, device=device)
            gen_cands = sample_controlled_family_continuation_and_infilling(
                loaded_ck,
                scorers,
                n_per_stratum_target=n_per_stratum_target,
                keep_fractions=keep_fractions,
                batch_size=batch_size,
                precision=precision,
                seed=seed,
                identity_reference=identity_reference,
            )
            built.extend(gen_cands)

        tmp_c = candidates_jsonl.with_name(f".{candidates_jsonl.name}.tmp-{os.getpid()}")
        tmp_c.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in built),
            encoding="utf-8",
        )
        os.replace(tmp_c, candidates_jsonl)
        all_candidates = built

    aligned_for_af3 = [
        {"seq_id": r["seq_id"], "sequence": r["sequence"]}
        for r in all_candidates
        if r.get("aligned") is True and is_canonical_aa20(str(r.get("sequence") or ""))
    ]
    af3_scores = run_af3_single_sequence_batch(
        aligned_for_af3,
        work_dir=af3_work_dir,
        config=af3_config,
        worker_rank=worker_rank,
        num_workers=num_workers,
        execute_af3=execute_af3,
    )

    joined: list[dict[str, Any]] = []
    for r in all_candidates:
        sid = str(r["seq_id"])
        af3_rec = af3_scores.get(sid)
        if af3_rec is not None:
            dom = str(r["domain"])
            wt_ca = scorers[dom].wt_ca_trace if dom in scorers else None
            af3_tm = r.get("af3_tm_score")
            if af3_tm is None and af3_rec.get("cif_path") and wt_ca is not None:
                cif_p = Path(str(af3_rec["cif_path"]))
                if cif_p.is_file():
                    ca_mob, _ = parse_af3_cif_ca_trace(cif_p)
                    if ca_mob.shape == wt_ca.shape:
                        af3_tm = float(fg.tm_score(ca_mob, wt_ca)["tm_score"])
            joined.append(
                {
                    **r,
                    "af3_plddt": float(af3_rec["plddt"]),
                    "af3_ptm": float(af3_rec["ptm"]),
                    "af3_tm_score": af3_tm,
                }
            )
        else:
            joined.append(dict(r))

    joined_jsonl = out_dir / "candidates_joined.jsonl"
    tmp_j = joined_jsonl.with_name(f".{joined_jsonl.name}.tmp-{os.getpid()}")
    tmp_j.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in joined),
        encoding="utf-8",
    )
    os.replace(tmp_j, joined_jsonl)

    # Overall summary + per-model breakdown
    overall = summarize_memory_trap_benchmark(joined, benchmark_label="overall_memory_trap")
    by_model: dict[str, Any] = {}
    models_seen = sorted({str(r.get("model_id") or "unknown") for r in joined})
    for m_id in models_seen:
        m_rows = [r for r in joined if str(r.get("model_id") or "unknown") == m_id]
        by_model[m_id] = summarize_memory_trap_benchmark(m_rows, benchmark_label=f"model:{m_id}")
    overall["by_model"] = by_model

    write_json_with_sha256(out_dir / "memory_trap_summary.json", overall)
    return overall

