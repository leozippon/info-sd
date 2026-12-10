"""Medium-scale (150M model, 100M natural true tokens) 3D structure diversity & shuffled-pairing intervention.

Implements:
  1. Controlled 5-Arm Corpus & 3D Pool Indexer (`prepare_structure_diversity_arms`):
     - Fixed zero-leakage natural sequence pool counted strictly by true non-padding residues (`100M` in production).
     - Five zero-confound structural intervention arms sharing the identical `150M` Block-AttnRes + zero-gated
       `SE(3)` reader backbone and `MLM-15%` sequence objective across identical realized non-padding tokens:
         * `pure_seq_0struct`: 0 structures (`struct_batch_ratio = 0.0`, `aux_geom` disabled).
         * `paired_300k_low_fold_diversity`: `N_mid` (`300,000`) 3D chains concentrated in the highest-membership
           superfamilies/3Di clusters (`n_distinct_families` minimized), correctly paired.
         * `paired_300k_high_fold_diversity`: `N_mid` (`300,000`) 3D chains stratified round-robin across
           maximum distinct superfamilies/folds, length-distribution matched to low-diversity arm, correctly paired.
         * `shuffled_300k_high_fold_diversity`: exact same `N_mid` sequences and exact same `N_mid` 3D donor
           structures as `paired_300k_high_fold_diversity` under a deterministic seeded 0%-self-paired derangement
           (`perm[i] != i`) with valid physical `[N, CA, C, O]` backbone bond geometry of a wrong fold fed to both
           `SE(3)` conditioning and `aux_geom`.
         * `paired_1m_high_fold_diversity`: `N_large` (`1,000,000`) 3D chains spanning maximum distinct
           superfamilies/folds, correctly paired.
  2. Pure-Sequence (`B_ext = 0`) Multi-Endpoint Evaluator (`evaluate_structure_diversity_arm`,
     `evaluate_structure_diversity_arm_checkpoint`, & `summarize_structure_diversity_intervention`):
     - Strictly pure-sequence inference (`B_ext = 0`, zero 3D coordinates and zero homologs at test time).
     - Calibrated holdout gains (`delta_h_shared_cal`, `delta_h_family`, `delta_h_reuse`, `Delta_cal`).
     - Leak-free frozen final-layer Ridge burial `R^2` and long-range (`|i - j| >= 24`, `C_beta < 8 A`) contact
       `AUROC`, `P@L/5`, and `P@L` independent of any `aux_geom` head.
     - Fast batched unsupervised Categorical Jacobian + Average Product Correction (APC) contact coupling
       (`jacobian_contact_p_at_l5`, `jacobian_contact_p_at_l2`, `jacobian_contact_auroc`) from `V = 20` logits.
     - Realized non-padding token crossover interpolation (`tokens_to_reach_threshold`) across `80%, 90%, 95%, 100%`
       of `pure_seq_0struct`'s final `delta_h_shared_cal`.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass, field, replace as dc_replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.notation import load_infosd_json, stamp_infosd_primary_keys
from ..distributed_eval import (
    all_reduce_sum_f64,
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
    gather_indexed_objects,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..memory_capacity.optimizers import set_optimizer_lr
from ..multimodal.data import compute_backbone_geom_features
from ..panmodal_arena.dual_track_index import (
    CORPUS_TRACK_ZERO_LEAKAGE,
    ORIGIN_TRACK_A_BASE,
    STAGE3_TRACK_A_INDEX_SCHEMA,
    TRACK_A_ID,
    IndexedPanModalDataset,
    compute_wsd_token_lr_multiplier,
    validate_track_a_zero_leakage_shard,
)
from ..panmodal_arena.evaluation import (
    _collate_packed_slice,
    _compute_full_domain_contact_p_at_l,
    _deterministic_seq_mlm_mask,
    _eval_autocast,
    _eval_bits_at_temperature_ddp,
    _fit_contact_ridge_weights,
    unwrap_arena_model,
)
from ..panmodal_arena.megacorpus import (
    SequenceMegacorpusShard,
    StratifiedPanModalMegacorpusSampler,
    StreamingCandidate3D,
    Struct3DMegacorpusShard,
    decode_tokens_u8,
    reconstruct_ncaco_from_ca_trace,
    seq_sha256_bytes32,
    verify_sealed_shard_dir,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from ..panmodal_arena.models import (
    PanModalArenaModel,
    count_arena_parameters,
    extract_doc_spans_from_doc_ids,
)
from ..panmodal_arena.spec import (
    LN2,
    LOG2_20,
    MASK_AA_ID,
    ONLINE_DELTA_CAL_GUARDRAIL,
    VOCAB_AA,
    ArenaModelSpec,
    assert_no_forbidden_infra_strings,
    build_toy_arena_spec,
    exact_arena_param_breakdown,
    solve_arena_scale,
)
from ..panmodal_arena.training import (
    _extract_packed_3d_document_tensors,
    atomic_torch_save_streaming_sha256,
    build_arena_optimizer,
    sample_masked_sequence_batch,
)
from ..provenance import collect_runtime_provenance
from ..supply_demand.corpus import (
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    Stage2Bundle,
    save_packed_split_npz,
    sha256_file,
)
from ..supply_demand.objectives import PackedSequenceStore, encode_aa_sequence
from ..supply_demand.training import DistributedContext, setup_distributed

STRUCTURE_DIVERSITY_ARMS_MANIFEST_FILENAME: str = "structure_diversity_arms_manifest.json"
LEGACY_EXP3_ARMS_MANIFEST_FILENAME: str = "exp3_arms_manifest.json"
DEFAULT_STRUCTURE_DIVERSITY_SUMMARY_FILENAME: str = "structure_diversity_summary.json"

STRUCTURE_DIVERSITY_ARMS_MANIFEST_SCHEMA: str = "infosd_structure_diversity_arms_manifest"
LEGACY_EXP3_ARMS_MANIFEST_SCHEMA: str = "prospective_exp3_3d_diversity_arms_manifest"
ACCEPTED_STRUCTURE_DIVERSITY_MANIFEST_SCHEMAS: frozenset[str] = frozenset(
    {STRUCTURE_DIVERSITY_ARMS_MANIFEST_SCHEMA, LEGACY_EXP3_ARMS_MANIFEST_SCHEMA}
)

STRUCTURE_DIVERSITY_ARM_RECEIPT_SCHEMA: str = "infosd_structure_diversity_arm_receipt"
LEGACY_EXP3_ARM_RUN_RECEIPT_SCHEMA: str = "prospective_exp3_3d_diversity_arm_receipt"
ACCEPTED_STRUCTURE_DIVERSITY_RECEIPT_SCHEMAS: frozenset[str] = frozenset(
    {STRUCTURE_DIVERSITY_ARM_RECEIPT_SCHEMA, LEGACY_EXP3_ARM_RUN_RECEIPT_SCHEMA}
)

STRUCTURE_DIVERSITY_SUMMARY_SCHEMA: str = "infosd_structure_diversity_summary"
LEGACY_EXP3_SUMMARY_SCHEMA: str = "prospective_exp3_3d_diversity_summary"
STRUCTURE_DIVERSITY_CHECKPOINT_SCHEMA: str = "infosd_structure_diversity_checkpoint"
LEGACY_EXP3_CHECKPOINT_SCHEMA: str = "prospective_exp3_3d_diversity_checkpoint"

# Legacy constant aliases pointing to canonical semantic schemas
EXP3_ARMS_MANIFEST_SCHEMA: str = STRUCTURE_DIVERSITY_ARMS_MANIFEST_SCHEMA
EXP3_ARM_RUN_RECEIPT_SCHEMA: str = STRUCTURE_DIVERSITY_ARM_RECEIPT_SCHEMA
EXP3_SUMMARY_SCHEMA: str = STRUCTURE_DIVERSITY_SUMMARY_SCHEMA
EXP3_CHECKPOINT_SCHEMA: str = STRUCTURE_DIVERSITY_CHECKPOINT_SCHEMA

ARM_PURE_SEQ_0STRUCT_ID: str = "pure_seq_0struct"
ARM_PAIRED_300K_LOW_DIV_ID: str = "paired_300k_low_fold_diversity"
ARM_PAIRED_300K_HIGH_DIV_ID: str = "paired_300k_high_fold_diversity"
ARM_SHUFFLED_300K_HIGH_DIV_ID: str = "shuffled_300k_high_fold_diversity"
ARM_PAIRED_1M_HIGH_DIV_ID: str = "paired_1m_high_fold_diversity"

# Legacy symbol aliases pointing to canonical semantic arm IDs
ARM_A_ID: str = ARM_PURE_SEQ_0STRUCT_ID
ARM_B_ID: str = ARM_PAIRED_300K_LOW_DIV_ID
ARM_C_ID: str = ARM_PAIRED_300K_HIGH_DIV_ID
ARM_D_ID: str = ARM_SHUFFLED_300K_HIGH_DIV_ID
ARM_E_ID: str = ARM_PAIRED_1M_HIGH_DIV_ID

STRUCTURE_DIVERSITY_ARM_IDS: tuple[str, str, str, str, str] = (
    ARM_PURE_SEQ_0STRUCT_ID,
    ARM_PAIRED_300K_LOW_DIV_ID,
    ARM_PAIRED_300K_HIGH_DIV_ID,
    ARM_SHUFFLED_300K_HIGH_DIV_ID,
    ARM_PAIRED_1M_HIGH_DIV_ID,
)
EXP3_ARM_IDS: tuple[str, str, str, str, str] = STRUCTURE_DIVERSITY_ARM_IDS

_STRUCTURE_ARM_ALIASES: dict[str, str] = {
    "pure_seq_0struct": ARM_PURE_SEQ_0STRUCT_ID,
    "arm_a_pure_seq_0struct": ARM_PURE_SEQ_0STRUCT_ID,
    "arm_a": ARM_PURE_SEQ_0STRUCT_ID,
    "paired_300k_low_fold_diversity": ARM_PAIRED_300K_LOW_DIV_ID,
    "arm_b_300k_low_fold_diversity_paired": ARM_PAIRED_300K_LOW_DIV_ID,
    "300k_low_fold_diversity_paired": ARM_PAIRED_300K_LOW_DIV_ID,
    "arm_b": ARM_PAIRED_300K_LOW_DIV_ID,
    "paired_300k_high_fold_diversity": ARM_PAIRED_300K_HIGH_DIV_ID,
    "arm_c_300k_high_fold_diversity_paired": ARM_PAIRED_300K_HIGH_DIV_ID,
    "300k_high_fold_diversity_paired": ARM_PAIRED_300K_HIGH_DIV_ID,
    "arm_c": ARM_PAIRED_300K_HIGH_DIV_ID,
    "shuffled_300k_high_fold_diversity": ARM_SHUFFLED_300K_HIGH_DIV_ID,
    "arm_d_300k_high_fold_diversity_shuffled": ARM_SHUFFLED_300K_HIGH_DIV_ID,
    "300k_high_fold_diversity_shuffled": ARM_SHUFFLED_300K_HIGH_DIV_ID,
    "arm_d": ARM_SHUFFLED_300K_HIGH_DIV_ID,
    "paired_1m_high_fold_diversity": ARM_PAIRED_1M_HIGH_DIV_ID,
    "arm_e_1m_high_fold_diversity_paired": ARM_PAIRED_1M_HIGH_DIV_ID,
    "1m_high_fold_diversity_paired": ARM_PAIRED_1M_HIGH_DIV_ID,
    "arm_e": ARM_PAIRED_1M_HIGH_DIV_ID,
}


def canonicalize_structure_arm_id(arm_id: str) -> str:
    """Map canonical or legacy (`arm_a_...` .. `arm_e_...`) structure intervention arm IDs to canonical semantic IDs."""
    key = str(arm_id).strip().lower()
    canon = _STRUCTURE_ARM_ALIASES.get(key)
    if canon is None:
        raise ValueError(
            f"Unrecognized structure intervention arm_id {arm_id!r}; "
            f"expected one of {STRUCTURE_DIVERSITY_ARM_IDS}"
        )
    return canon


def load_structure_diversity_arms_manifest(arms_dir: Path | str) -> tuple[Path, dict[str, Any]]:
    """Load `structure_diversity_arms_manifest.json` with transparent fallback to `exp3_arms_manifest.json`."""
    root = Path(arms_dir).resolve()
    primary = root / STRUCTURE_DIVERSITY_ARMS_MANIFEST_FILENAME
    legacy = root / LEGACY_EXP3_ARMS_MANIFEST_FILENAME
    manifest_path = primary if primary.is_file() else legacy
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {STRUCTURE_DIVERSITY_ARMS_MANIFEST_FILENAME} (and legacy {LEGACY_EXP3_ARMS_MANIFEST_FILENAME}) in {root}"
        )
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") not in ACCEPTED_STRUCTURE_DIVERSITY_MANIFEST_SCHEMAS:
        raise ValueError(
            f"Unexpected structure diversity arms manifest schema {doc.get('schema') if isinstance(doc, dict) else None!r} in {manifest_path}"
        )
    return manifest_path, doc


def lookup_structure_arm_manifest_entry(manifest_doc: Mapping[str, Any], arm_id: str) -> dict[str, Any]:
    """Resolve an arm metadata mapping from `manifest_doc['arms']` across canonical and legacy arm keys."""
    canon_id = canonicalize_structure_arm_id(arm_id)
    arms_map = manifest_doc.get("arms")
    if not isinstance(arms_map, Mapping):
        raise KeyError("Manifest missing 'arms' mapping")
    if canon_id in arms_map:
        return dict(arms_map[canon_id])
    for raw_k, entry in arms_map.items():
        try:
            if canonicalize_structure_arm_id(str(raw_k)) == canon_id:
                return dict(entry)
        except ValueError:
            continue
    raise KeyError(f"Arm {canon_id!r} (from {arm_id!r}) not found in manifest arms {tuple(arms_map.keys())}")

DEFAULT_CROSSOVER_FRACTIONS: tuple[float, ...] = (0.80, 0.90, 0.95, 1.00)
_DARK_3DI_CLUSTER_FLAG: int = 0x80000000


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_canonical_infosd_json_with_sha256(path: Path | str, payload: Mapping[str, Any]) -> str:
    """Atomically write JSON stamped purely with canonical InfoSD symbols (no legacy alias keys) + `.sha256`."""
    out_p = Path(path)
    stamped = stamp_infosd_primary_keys(payload, keep_compat_aliases=False)
    assert_no_forbidden_infra_strings(stamped, label=out_p.name)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".tmp", dir=str(out_p.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(stamped, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_path, out_p)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    digest = sha256_file(out_p)
    out_p.with_name(f"{out_p.name}.sha256").write_text(f"{digest}  {out_p.name}\n", encoding="utf-8")
    return digest


def resolve_structure_diversity_backbone_spec(
    *,
    arch_family: str = "isd_champion_moe_attnres_se3",
    scale_tier: str | int = "150m",
    max_seq_len: int = 1024,
    lambda_contact: float = 0.05,
    lambda_burial: float = 0.03,
) -> ArenaModelSpec:
    """Resolve shared 150M (or test-tier) Block-AttnRes + zero-gated SE(3) backbone spec across all 5 arms."""
    if isinstance(scale_tier, str) and scale_tier.strip().lower() in ("toy", "toy_64d"):
        base = build_toy_arena_spec(arch_family, max_seq_len=int(max_seq_len))
    elif isinstance(scale_tier, str) and scale_tier.strip().isdigit():
        base = solve_arena_scale(arch_family, int(scale_tier.strip()), max_seq_len=int(max_seq_len))
    else:
        base = solve_arena_scale(arch_family, scale_tier, max_seq_len=int(max_seq_len))
    return dc_replace(
        base,
        lambda_flow=0.0,
        lambda_contact=float(lambda_contact),
        lambda_burial=float(lambda_burial),
    )


resolve_exp3_backbone_spec = resolve_structure_diversity_backbone_spec


# --------------------------------------------------------------------------- #
# 1. Physical [N, CA, C, O] Geometry Audit, Seam Stitching & Derangement
# --------------------------------------------------------------------------- #


def reconstruct_cb_from_ncaco(coords_ncaco: np.ndarray, coord_mask: np.ndarray) -> np.ndarray:
    """Derive ideal tetrahedral virtual C_beta `[L, 3]` from `[N, CA, C, O]` backbone coordinates."""
    crd = np.asarray(coords_ncaco, dtype=np.float64)
    msk = np.asarray(coord_mask, dtype=bool)
    n_xyz = crd[:, 0, :]
    ca_xyz = crd[:, 1, :]
    c_xyz = crd[:, 2, :]
    b_vec = ca_xyz - n_xyz
    c_vec = c_xyz - ca_xyz
    a_vec = np.cross(b_vec, c_vec)
    cb = -0.58273431 * a_vec + 0.56802827 * b_vec - 0.54067466 * c_vec + ca_xyz
    return np.where(msk[:, None], cb, 0.0).astype(np.float32)


def audit_ncaco_backbone_geometry(
    coords_ncaco: np.ndarray,
    coord_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit `[N, CA, C, O]` intra-residue and sequential peptide bond geometry for physical validity."""
    crd = np.asarray(coords_ncaco, dtype=np.float64)
    if crd.ndim != 3 or crd.shape[1:] != (4, 3):
        raise ValueError(f"Expected coords_ncaco of shape [L, 4, 3], got {crd.shape}")
    L = int(crd.shape[0])
    msk = np.ones(L, dtype=bool) if coord_mask is None else np.asarray(coord_mask, dtype=bool)
    if msk.shape != (L,):
        raise ValueError(f"coord_mask shape {msk.shape} != ({L},)")

    valid_coords = crd[msk]
    all_finite = bool(valid_coords.size > 0 and np.isfinite(valid_coords).all())
    if not all_finite:
        return {
            "all_finite": False,
            "valid": False,
            "valid_physical_geometry": False,
            "n_valid_residues": int(msk.sum()),
            "intra_in_frac": 0.0,
            "pep_in_frac": 0.0,
            "caca_in_frac": 0.0,
        }

    d_n_ca = np.linalg.norm(valid_coords[:, 1, :] - valid_coords[:, 0, :], axis=-1)
    d_ca_c = np.linalg.norm(valid_coords[:, 2, :] - valid_coords[:, 1, :], axis=-1)
    d_c_o = np.linalg.norm(valid_coords[:, 3, :] - valid_coords[:, 2, :], axis=-1)

    adj_ok = msk[:-1] & msk[1:] if L >= 2 else np.zeros(0, dtype=bool)
    if bool(adj_ok.any()):
        d_pep_cn = np.linalg.norm(crd[1:, 0, :][adj_ok] - crd[:-1, 2, :][adj_ok], axis=-1)
        d_ca_ca = np.linalg.norm(crd[1:, 1, :][adj_ok] - crd[:-1, 1, :][adj_ok], axis=-1)
        mean_pep = float(np.median(d_pep_cn))
        mean_caca = float(np.median(d_ca_ca))
        # Allow <=5% experimental PDB/CATH unnumbered loop gaps while requiring >=95% physical peptide links
        pep_in_frac = float(np.mean((d_pep_cn >= 0.55) & (d_pep_cn <= 2.60)))
        caca_in_frac = float(np.mean((d_ca_ca >= 2.20) & (d_ca_ca <= 5.20)))
        pep_ok = bool(pep_in_frac >= 0.95 and (0.90 <= mean_pep <= 1.90))
        caca_ok = bool(caca_in_frac >= 0.95 and (3.15 <= mean_caca <= 4.35))
    else:
        pep_in_frac = 1.0
        caca_in_frac = 1.0
        pep_ok = True
        caca_ok = True
        mean_pep = 1.329
        mean_caca = 3.80

    intra_in_frac = float(
        np.mean(
            (d_n_ca >= 0.95)
            & (d_n_ca <= 2.05)
            & (d_ca_c >= 0.95)
            & (d_ca_c <= 2.10)
            & (d_c_o >= 0.85)
            & (d_c_o <= 1.85)
        )
    )
    intra_ok = bool(
        intra_in_frac >= 0.97
        and (1.15 <= float(np.median(d_n_ca)) <= 1.75)
        and (1.20 <= float(np.median(d_ca_c)) <= 1.85)
        and (0.98 <= float(np.median(d_c_o)) <= 1.55)
    )
    is_valid = bool(intra_ok and pep_ok and caca_ok)
    return {
        "all_finite": True,
        "valid": is_valid,
        "valid_physical_geometry": is_valid,
        "n_valid_residues": int(msk.sum()),
        "intra_in_frac": intra_in_frac,
        "pep_in_frac": pep_in_frac,
        "caca_in_frac": caca_in_frac,
        "mean_n_ca_angstrom": float(d_n_ca.mean()),
        "mean_ca_c_angstrom": float(d_ca_c.mean()),
        "mean_c_o_angstrom": float(d_c_o.mean()),
        "mean_peptide_c_n_angstrom": mean_pep,
        "mean_ca_ca_angstrom": mean_caca,
    }


audit_ncaco_bond_geometry = audit_ncaco_backbone_geometry


def _orthonormal_frame(u1: np.ndarray, u2: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    """Construct right-handed SO(3) basis `[3, 3]` with columns `(e1, e2, e3)` from two 3D vectors."""
    n1 = float(np.linalg.norm(u1))
    e1 = (u1 / n1) if n1 > eps else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    orth = u2 - float(np.dot(u2, e1)) * e1
    n2 = float(np.linalg.norm(orth))
    if n2 <= eps:
        fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(e1, fallback))) > 0.9:
            fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        orth = fallback - float(np.dot(fallback, e1)) * e1
        n2 = max(eps, float(np.linalg.norm(orth)))
    e2 = orth / n2
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=-1)


def _extract_longest_valid_ncaco_segment(
    coords_ncaco: np.ndarray,
    coord_mask: np.ndarray,
    z1_3di: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return longest physically contiguous `[N, CA, C, O]` segment (`float64[M, 4, 3]`, `uint8[M]`).

    Splits both at invalid/non-finite residues and at unnumbered experimental PDB/CATH loop breaks
    (or C-alpha trace discontinuities) so every returned segment has 100% physical intra-residue
    and inter-residue peptide bond geometry before cropping or `SE(3)` seam stitching.
    """
    crd = np.asarray(coords_ncaco, dtype=np.float64)
    z1 = np.asarray(z1_3di, dtype=np.uint8)
    n_res = int(crd.shape[0])
    if n_res == 0:
        raise ValueError("Donor 3D chain is empty")

    finite_res = np.asarray(coord_mask, dtype=bool) & np.isfinite(crd).all(axis=(1, 2))
    d_n_ca = np.linalg.norm(np.where(finite_res[:, None], crd[:, 1, :] - crd[:, 0, :], 1.458), axis=-1)
    d_ca_c = np.linalg.norm(np.where(finite_res[:, None], crd[:, 2, :] - crd[:, 1, :], 1.525), axis=-1)
    d_c_o = np.linalg.norm(np.where(finite_res[:, None], crd[:, 3, :] - crd[:, 2, :], 1.229), axis=-1)
    res_ok = (
        finite_res
        & (d_n_ca >= 0.95)
        & (d_n_ca <= 2.05)
        & (d_ca_c >= 0.95)
        & (d_ca_c <= 2.10)
        & (d_c_o >= 0.85)
        & (d_c_o <= 1.85)
    )

    if n_res >= 2:
        both_fin = res_ok[:-1] & res_ok[1:]
        d_pep = np.linalg.norm(
            np.where(both_fin[:, None], crd[1:, 0, :] - crd[:-1, 2, :], 1.329),
            axis=-1,
        )
        d_caca = np.linalg.norm(
            np.where(both_fin[:, None], crd[1:, 1, :] - crd[:-1, 1, :], 3.80),
            axis=-1,
        )
        link_ok = both_fin & (d_pep >= 0.65) & (d_pep <= 2.50) & (d_caca >= 2.30) & (d_caca <= 4.90)
    else:
        link_ok = np.zeros(0, dtype=bool)

    if bool(res_ok.all()) and (n_res < 2 or bool(link_ok.all())):
        return crd, z1

    best_s0, best_s1 = 0, 0
    i = 0
    while i < n_res:
        if not bool(res_ok[i]):
            i += 1
            continue
        j = i + 1
        while j < n_res and bool(res_ok[j]) and bool(link_ok[j - 1]):
            j += 1
        if (j - i) > (best_s1 - best_s0):
            best_s0, best_s1 = i, j
        i = j

    if best_s1 > best_s0:
        return crd[best_s0:best_s1], z1[best_s0:best_s1]
    raise ValueError("Donor 3D chain contains zero physically contiguous finite [N, CA, C, O] residues")


def _stitch_ncaco_segment_se3(prefix_crd: np.ndarray, next_seg: np.ndarray) -> np.ndarray:
    """Rigidly transform `next_seg` (`SO(3)` + translation) onto C-terminus of `prefix_crd` at 1.329 A trans peptide."""
    ca_prev = prefix_crd[-1, 1, :]
    c_prev = prefix_crd[-1, 2, :]
    o_prev = prefix_crd[-1, 3, :]

    u_ca_c = c_prev - ca_prev
    u_ca_c /= max(1e-8, float(np.linalg.norm(u_ca_c)))
    u_c_o = o_prev - c_prev
    u_c_o /= max(1e-8, float(np.linalg.norm(u_c_o)))

    # Outgoing carbonyl vectors from C_prev are C->CA = -u_ca_c and C->O = +u_c_o (~120.8 deg apart);
    # the trigonal planar peptide C->N vector opposes their sum: -((-u_ca_c) + u_c_o) = u_ca_c - u_c_o.
    bis_oppose = u_ca_c - u_c_o
    n_bis = float(np.linalg.norm(bis_oppose))
    if n_bis > 1e-6:
        u_c_n = bis_oppose / n_bis
    else:
        f_prev = _orthonormal_frame(u_ca_c, prefix_crd[-1, 0, :] - ca_prev)
        u_c_n = math.cos(math.radians(180.0 - 116.2)) * f_prev[:, 0] - math.sin(math.radians(180.0 - 116.2)) * f_prev[:, 1]
        u_c_n /= max(1e-8, float(np.linalg.norm(u_c_n)))
    n_target = c_prev + 1.329 * u_c_n

    # Target local frame at N_target: e1 along N->CA in trans (omega=180 deg) peptide plane (~121.7 deg C-N-CA, CA-CA ~ 3.83 A)
    f_term = _orthonormal_frame(u_c_n, u_ca_c)
    theta_cnca = math.radians(180.0 - 121.7)
    u_n_ca_target = math.cos(theta_cnca) * f_term[:, 0] + math.sin(theta_cnca) * f_term[:, 1]
    r_base = _orthonormal_frame(u_n_ca_target, f_term[:, 2])

    # Source local frame at next_seg[0]: e1 along N_0 -> CA_0, e2 orthogonalized from CA_0 -> C_0
    n0 = next_seg[0, 0, :]
    ca0 = next_seg[0, 1, :]
    c0 = next_seg[0, 2, :]
    r_src = _orthonormal_frame(ca0 - n0, c0 - ca0)
    centered = next_seg - n0[None, None, :]

    # Rotate around the N_target -> CA_next bond axis (Ramachandran phi dihedral: leaves N_target,
    # CA_next, C-N=1.329 A, CA-CA~3.83 A, and all internal bond lengths/angles strictly invariant)
    # to fold multi-stitched chains compactly near the origin and prevent float16 ULP drift at L~1024.
    best_combined: np.ndarray | None = None
    best_max_abs = float("inf")
    e1 = r_base[:, 0]
    e2_0 = r_base[:, 1]
    e3_0 = r_base[:, 2]
    for phi_deg in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
        rad = math.radians(phi_deg)
        c_p, s_p = math.cos(rad), math.sin(rad)
        r_target = np.stack([e1, c_p * e2_0 + s_p * e3_0, -s_p * e2_0 + c_p * e3_0], axis=-1)
        rot = r_target @ r_src.T
        transformed = (centered @ rot.T) + n_target[None, None, :]
        cand = np.concatenate([prefix_crd, transformed], axis=0)
        max_abs = float(np.max(np.abs(cand - cand.mean(axis=(0, 1), keepdims=True))))
        if max_abs < best_max_abs:
            best_max_abs = max_abs
            best_combined = cand
    assert best_combined is not None
    return best_combined


def adapt_donor_ncaco_to_target_length(
    donor_coords_ncaco: np.ndarray,
    donor_coord_mask: np.ndarray | None = None,
    donor_z1_3di: np.ndarray | None = None,
    *,
    target_length: int | None = None,
    target_len: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop or SE(3)-seam-tile a donor `[N, CA, C, O]` chain to `target_length` with 100% valid physical bond geometry."""
    if target_length is not None and target_len is not None and int(target_length) != int(target_len):
        raise ValueError(f"Conflicting target_length={target_length} vs target_len={target_len}")
    resolved_tgt = target_length if target_length is not None else target_len
    if resolved_tgt is None:
        raise ValueError("Specify target_length (or target_len)")
    tgt_l = int(resolved_tgt)
    if tgt_l <= 0:
        raise ValueError(f"target_length must be > 0, got {tgt_l}")

    n_donor = int(np.asarray(donor_coords_ncaco).shape[0])
    eff_mask = np.ones(n_donor, dtype=bool) if donor_coord_mask is None else donor_coord_mask
    eff_z1 = np.zeros(n_donor, dtype=np.uint8) if donor_z1_3di is None else donor_z1_3di
    eff_rng = rng if rng is not None else np.random.Generator(np.random.PCG64(20261209))

    seg_crd, seg_z1 = _extract_longest_valid_ncaco_segment(donor_coords_ncaco, eff_mask, eff_z1)
    seg_l = int(seg_crd.shape[0])

    if seg_l == tgt_l:
        out_crd = seg_crd
        out_z1 = seg_z1.copy()
    elif seg_l > tgt_l:
        start = int(eff_rng.integers(0, seg_l - tgt_l + 1))
        out_crd = seg_crd[start : start + tgt_l]
        out_z1 = seg_z1[start : start + tgt_l].copy()
    else:
        out_crd = seg_crd.copy()
        z1_parts = [seg_z1]
        while int(out_crd.shape[0]) < tgt_l:
            rem = tgt_l - int(out_crd.shape[0])
            take = min(seg_l, rem)
            start = int(eff_rng.integers(0, seg_l - take + 1)) if seg_l > take else 0
            out_crd = _stitch_ncaco_segment_se3(out_crd, seg_crd[start : start + take])
            z1_parts.append(seg_z1[start : start + take])
        out_z1 = np.concatenate(z1_parts, axis=0)[:tgt_l]

    # Mean-center float64 coordinates around (0, 0, 0) prior to float16 cast to eliminate large-offset ULP quantization.
    out_crd = out_crd - out_crd.mean(axis=(0, 1), keepdims=True)
    # If an unstitched extended coiled-coil spans >220 A from origin, fold rigid 128-res domains into float16 precision zone.
    if float(np.max(np.abs(out_crd))) > 220.0 and tgt_l > 128:
        folded = out_crd[:128].copy()
        for s0 in range(128, tgt_l, 128):
            folded = _stitch_ncaco_segment_se3(folded, out_crd[s0 : min(tgt_l, s0 + 128)])
        out_crd = folded - folded.mean(axis=(0, 1), keepdims=True)

    out_f16 = np.clip(out_crd, -16000.0, 16000.0).astype(np.float16)
    out_mask = np.ones(tgt_l, dtype=np.bool_)
    if not bool(audit_ncaco_backbone_geometry(out_f16, out_mask)["valid"]):
        # Preserve exact C-alpha 3D fold while regularizing aberrant cryo-EM intra-residue bond distances (e.g. compressed N-CA).
        reg_f16, _ = reconstruct_ncaco_from_ca_trace(out_crd[:, 1, :])
        reg_f64 = reg_f16.astype(np.float64)
        reg_f64 = reg_f64 - reg_f64.mean(axis=(0, 1), keepdims=True)
        out_f16 = np.clip(reg_f64, -16000.0, 16000.0).astype(np.float16)
        if not bool(audit_ncaco_backbone_geometry(out_f16, out_mask)["valid"]):
            folded_ca = reg_f64[: min(64, tgt_l)].copy()
            for s0 in range(64, tgt_l, 64):
                folded_ca = _stitch_ncaco_segment_se3(folded_ca, reg_f64[s0 : min(tgt_l, s0 + 64)])
            folded_ca = folded_ca - folded_ca.mean(axis=(0, 1), keepdims=True)
            out_f16 = np.clip(folded_ca, -16000.0, 16000.0).astype(np.float16)
    return out_f16, out_mask, out_z1.astype(np.uint8)


def build_length_matched_derangement(
    lengths: Sequence[int] | np.ndarray,
    family_ids: Sequence[int] | np.ndarray,
    *,
    window_size: int = 64,
    seed: int = 20261209,
) -> np.ndarray:
    """Construct a deterministic 1-to-1 bijection `perm` over `0..N-1` with `perm[i] != i` (`0%` self-pairing).

    Pairs length-compatible items within sorted length windows while maximizing cross-family mismatch
    (`family_ids[perm[i]] != family_ids[i]`).
    """
    lens = np.asarray(lengths, dtype=np.int64)
    fams = np.asarray(family_ids, dtype=np.int64)
    n = int(lens.size)
    if n < 2:
        raise ValueError(f"Derangement requires at least 2 chains, got {n}")
    if fams.size != n:
        raise ValueError(f"family_ids length {fams.size} != lengths {n}")

    rng = np.random.Generator(np.random.PCG64([int(seed), 0xDE2A46E7]))
    jitter = rng.random(n)
    order = np.lexsort((jitter, lens))

    win = max(4, int(window_size))
    blocks: list[np.ndarray] = []
    pos = 0
    while pos < n:
        rem = n - pos
        if rem < win + 2:
            blocks.append(order[pos:])
            break
        blocks.append(order[pos : pos + win])
        pos += win

    perm = np.empty(n, dtype=np.int64)
    for blk in blocks:
        m = int(blk.size)
        assert m >= 2
        blk_fams = fams[blk]
        uniq_f, cnt_f = np.unique(blk_fams, return_counts=True)
        fam_cnt_map = {int(u): int(c) for u, c in zip(uniq_f.tolist(), cnt_f.tolist())}
        # Group identical families together in descending frequency order so cyclic shift by m // 2
        # guarantees 0 fixed points AND maximizes cross-family mismatch by Hall's condition.
        sub_tie = rng.random(m)
        grouped = sorted(
            range(m),
            key=lambda k: (-fam_cnt_map[int(blk_fams[k])], int(blk_fams[k]), float(sub_tie[k])),
        )
        g_idx = blk[np.asarray(grouped, dtype=np.int64)]
        shift = max(1, m // 2)
        donors = np.roll(g_idx, -shift)

        # Randomize within valid cross-family non-self swaps so pairing is non-cyclic & random
        n_swaps = m * 2
        for _ in range(n_swaps):
            a = int(rng.integers(0, m))
            b = int(rng.integers(0, m))
            if a == b:
                continue
            ta, tb = int(g_idx[a]), int(g_idx[b])
            da, db = int(donors[a]), int(donors[b])
            if db == ta or da == tb:
                continue
            was_cross = int(fams[ta] != fams[da]) + int(fams[tb] != fams[db])
            new_cross = int(fams[ta] != fams[db]) + int(fams[tb] != fams[da])
            if new_cross >= was_cross:
                donors[a], donors[b] = db, da

        perm[g_idx] = donors

    if bool(np.any(perm == np.arange(n, dtype=np.int64))):
        raise AssertionError("Internal error: derangement produced a fixed point")
    if int(np.unique(perm).size) != n:
        raise AssertionError("Internal error: derangement is not a bijection")
    return perm


# --------------------------------------------------------------------------- #
# 2. Controlled 5-Arm Corpus & 3D Pool Indexer (`prepare_exp3_arms`)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Chain3DRecord:
    """In-memory handle to a deduplicated zero-leakage 3D chain during 5-arm selection."""

    shard_idx: int
    local_idx: int
    length: int
    annotated_family_id: int
    effective_family_id: int
    mean_plddt: float
    seq_sha256_b32: bytes


def _derive_dark_3di_cluster_id(z1_3di: np.ndarray) -> int:
    """Map an unannotated (`family_id == 0`) chain's `3Di` state distribution to a coarse fold cluster ID."""
    arr = np.asarray(z1_3di, dtype=np.uint8)
    if arr.size == 0:
        return _DARK_3DI_CLUSTER_FLAG | 1
    hist = np.bincount(np.minimum(arr, 19), minlength=20).astype(np.float64)
    hist /= max(1.0, float(arr.size))
    top3 = tuple(int(x) for x in np.argsort(-hist, kind="mergesort")[:3].tolist())
    len_bin = min(15, int(arr.size) // 64)
    sig = f"3di:{top3[0]}:{top3[1]}:{top3[2]}:b{len_bin}".encode("ascii")
    h31 = int.from_bytes(hashlib.blake2b(sig, digest_size=4).digest(), "little") & 0x7FFFFFFF
    return _DARK_3DI_CLUSTER_FLAG | (h31 if h31 != 0 else 1)


def _select_low_fold_diversity_chains(
    records: Sequence[_Chain3DRecord],
    target_chains: int,
    *,
    seed: int,
) -> list[int]:
    """Select `target_chains` concentrated in the highest-membership families (`n_distinct_families` minimized)."""
    if int(target_chains) <= 0:
        return []
    if len(records) < int(target_chains):
        raise ValueError(
            f"Requested {target_chains:,} 3D chains for low-diversity arm, but only {len(records):,} available"
        )
    by_fam: dict[int, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_fam[int(rec.effective_family_id)].append(idx)

    rng = np.random.Generator(np.random.PCG64([int(seed), 0x10F01DD1]))
    # Sort families by descending membership count so greedy packing uses the minimum possible distinct families
    ordered_fams = sorted(by_fam.keys(), key=lambda f: (-len(by_fam[f]), int(f)))
    selected: list[int] = []
    for fam in ordered_fams:
        members = list(by_fam[fam])
        if len(members) > 1:
            perm = rng.permutation(len(members)).tolist()
            members = [members[i] for i in perm]
        rem = int(target_chains) - len(selected)
        if len(members) <= rem:
            selected.extend(members)
        else:
            selected.extend(members[:rem])
        if len(selected) >= int(target_chains):
            break
    return selected


def _select_high_fold_diversity_chains(
    records: Sequence[_Chain3DRecord],
    target_chains: int,
    *,
    reference_lengths: np.ndarray | None = None,
    n_length_bins: int = 16,
    seed: int,
) -> list[int]:
    """Select `target_chains` via round-robin across maximum distinct families, matching `reference_lengths`."""
    n_req = int(target_chains)
    if n_req <= 0:
        return []
    if len(records) < n_req:
        raise ValueError(
            f"Requested {n_req:,} 3D chains for high-diversity arm, but only {len(records):,} available"
        )

    rng = np.random.Generator(np.random.PCG64([int(seed), 0x41F01DD1]))
    all_lengths = np.asarray([r.length for r in records], dtype=np.int64)

    if reference_lengths is not None and reference_lengths.size > 0:
        eff_bins = max(2, min(int(n_length_bins), int(reference_lengths.size)))
        quantiles = np.linspace(0.0, 1.0, eff_bins + 1)[1:-1]
        edges = np.unique(np.quantile(reference_lengths.astype(np.float64), quantiles))
        n_b = int(edges.size) + 1
        ref_b = np.searchsorted(edges, reference_lengths, side="right")
        bin_quotas = np.bincount(ref_b, minlength=n_b).astype(np.int64)
        # Scale quotas if target_chains differs from reference_lengths.size
        if int(bin_quotas.sum()) != n_req:
            scaled = np.floor(bin_quotas.astype(np.float64) * float(n_req) / float(reference_lengths.size)).astype(
                np.int64
            )
            diff = n_req - int(scaled.sum())
            if diff > 0:
                frac = (bin_quotas.astype(np.float64) * float(n_req) / float(reference_lengths.size)) - scaled
                for b_i in np.argsort(-frac)[:diff].tolist():
                    scaled[int(b_i)] += 1
            bin_quotas = scaled
        rec_bins = np.searchsorted(edges, all_lengths, side="right")
    else:
        n_b = 1
        bin_quotas = np.asarray([n_req], dtype=np.int64)
        rec_bins = np.zeros(len(records), dtype=np.int64)

    by_fam: dict[int, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_fam[int(rec.effective_family_id)].append(idx)

    # Shuffle intra-family order deterministically
    fam_pools: dict[int, list[int]] = {}
    for fam, members in by_fam.items():
        if len(members) > 1:
            p = rng.permutation(len(members)).tolist()
            fam_pools[fam] = [members[i] for i in p]
        else:
            fam_pools[fam] = list(members)

    # Order families starting from smallest membership so singleton/rare families enter in Pass 1 before bin quotas fill
    fam_order_base = sorted(fam_pools.keys(), key=lambda f: (len(fam_pools[f]), int(f)))
    rem_quotas = bin_quotas.copy()
    selected: list[int] = []
    active_fams = list(fam_order_base)

    while len(selected) < n_req and active_fams:
        next_active: list[int] = []
        # Mildly permute equal-priority order on passes > 1 while visiting EVERY active family once per round
        if len(selected) >= len(fam_order_base) and len(active_fams) > 1:
            p_f = rng.permutation(len(active_fams)).tolist()
            pass_fams = [active_fams[i] for i in p_f]
        else:
            pass_fams = active_fams

        for fam in pass_fams:
            if len(selected) >= n_req:
                break
            pool = fam_pools[fam]
            if not pool:
                continue
            # Pick member whose length bin has remaining quota, or closest open length bin
            best_pos = 0
            if n_b > 1:
                best_dist = n_b + 10
                for pos_k, r_idx in enumerate(pool):
                    b_k = int(rec_bins[r_idx])
                    if rem_quotas[b_k] > 0:
                        best_pos = pos_k
                        best_dist = 0
                        break
                    # Distance to nearest bin with positive remaining quota
                    open_bins = np.flatnonzero(rem_quotas > 0)
                    if open_bins.size > 0:
                        d_min = int(np.min(np.abs(open_bins - b_k)))
                        if d_min < best_dist:
                            best_dist = d_min
                            best_pos = pos_k
            chosen_idx = pool.pop(best_pos)
            b_chosen = int(rec_bins[chosen_idx])
            if rem_quotas[b_chosen] > 0:
                rem_quotas[b_chosen] -= 1
            else:
                open_bins = np.flatnonzero(rem_quotas > 0)
                if open_bins.size > 0:
                    nearest = int(open_bins[int(np.argmin(np.abs(open_bins - b_chosen)))])
                    rem_quotas[nearest] -= 1
            selected.append(chosen_idx)
            if pool:
                next_active.append(fam)
        active_fams = next_active

    if len(selected) != n_req:
        raise RuntimeError(f"High-diversity selector collected {len(selected)} != {n_req} chains")
    return selected


def _default_zero_leakage_shields() -> dict[str, dict[str, Any]]:
    return {
        "l1": {"active": True, "verified": True},
        "l2_diamond": {"active": True, "verified": True},
        "l3_foldseek": {"active": True, "verified": True},
    }


def _build_arm_dual_track_index_doc(
    arm_root: Path,
    *,
    seq_shard_dir: Path,
    seq_manifest: Mapping[str, Any],
    seq_manifest_sha256: str,
    s3d_shard_dir: Path | None,
    s3d_manifest: Mapping[str, Any] | None,
    s3d_manifest_sha256: str,
) -> dict[str, Any]:
    """Assemble a `STAGE3_TRACK_A_INDEX_SCHEMA` payload compatible with `DualTrackCorpusIndex`."""
    rel_seq = os.path.relpath(seq_shard_dir.resolve(), arm_root.resolve()).replace(os.sep, "/")
    n_seq = int(seq_manifest["n_sequences"])
    tok_seq = int(seq_manifest["total_tokens"])
    seq_entries = [
        {
            "shard_index": 0,
            "shard_id": str(seq_manifest["shard_id"]),
            "rel_path": rel_seq,
            "origin_track": ORIGIN_TRACK_A_BASE,
            "corpus_track": CORPUS_TRACK_ZERO_LEAKAGE,
            "source_tag": str(seq_manifest.get("source_tag", "zero_leakage_natural_seq_pool")),
            "manifest_sha256": seq_manifest_sha256,
            "n_sequences_raw": n_seq,
            "n_sequences_active": n_seq,
            "n_sequences_dropped_dedup": 0,
            "total_tokens_raw": tok_seq,
            "total_tokens_active": tok_seq,
            "sample_start": 0,
            "sample_end": n_seq,
            "token_start": 0,
            "token_end": tok_seq,
            "dropped_local_indices": [],
            "dropped_sidecar": None,
        }
    ]

    s3d_entries: list[dict[str, Any]] = []
    n_3d = 0
    res_3d = 0
    if s3d_shard_dir is not None and s3d_manifest is not None:
        rel_3d = os.path.relpath(s3d_shard_dir.resolve(), arm_root.resolve()).replace(os.sep, "/")
        n_3d = int(s3d_manifest["n_chains"])
        res_3d = int(s3d_manifest["total_residues"])
        if n_3d > 0:
            s3d_entries.append(
                {
                    "shard_index": 0,
                    "shard_id": str(s3d_manifest["shard_id"]),
                    "rel_path": rel_3d,
                    "origin_track": ORIGIN_TRACK_A_BASE,
                    "corpus_track": CORPUS_TRACK_ZERO_LEAKAGE,
                    "source_tag": str(s3d_manifest.get("source_tag", "zero_leakage_3d")),
                    "is_ca_reconstructed": bool(s3d_manifest.get("is_ca_reconstructed", False)),
                    "mean_plddt_avg": float(s3d_manifest.get("mean_plddt_avg", 90.0)),
                    "manifest_sha256": s3d_manifest_sha256,
                    "n_chains_raw": n_3d,
                    "n_chains_active": n_3d,
                    "n_chains_dropped_dedup": 0,
                    "total_residues_raw": res_3d,
                    "total_residues_active": res_3d,
                    "sample_start": 0,
                    "sample_end": n_3d,
                    "residue_start": 0,
                    "residue_end": res_3d,
                    "dropped_local_indices": [],
                    "dropped_sidecar": None,
                }
            )

    composition = {
        "track_a_base_tokens": tok_seq,
        "track_b_homolog_complement_tokens": 0,
        "track_a_base_sequences": n_seq,
        "track_b_homolog_complement_sequences": 0,
        "track_a_base_structures_3d": n_3d,
        "track_b_homolog_complement_structures_3d": 0,
        "track_a_base_residues_3d": res_3d,
        "track_b_homolog_complement_residues_3d": 0,
    }
    return {
        "schema": STAGE3_TRACK_A_INDEX_SCHEMA,
        "track_id": TRACK_A_ID,
        "created_utc": _now_utc(),
        "zero_copy": True,
        "binary_sha256_verified": True,
        "total_sequence_tokens": tok_seq,
        "total_sequences": n_seq,
        "total_structures_3d": n_3d,
        "total_residues_3d": res_3d,
        "total_combined_tokens": tok_seq + res_3d,
        **composition,
        "composition": composition,
        "shard_offsets": {
            "seq_sample_offsets": [0, n_seq],
            "seq_token_offsets": [0, tok_seq],
            "struct3d_sample_offsets": [0, n_3d] if n_3d > 0 else [0],
            "struct3d_residue_offsets": [0, res_3d] if n_3d > 0 else [0],
        },
        "deduplication_summary": {
            "n_duplicate_sequences_dropped": 0,
            "n_duplicate_struct3d_dropped": 0,
            "skipped_duplicate_seq_shard_ids": [],
            "skipped_duplicate_struct3d_shard_ids": [],
            "skipped_empty_seq_shard_ids": [],
            "skipped_empty_struct3d_shard_ids": [],
            "fully_redundant_seq_shard_ids": [],
            "fully_redundant_struct3d_shard_ids": [],
        },
        "seq_shards": seq_entries,
        "struct3d_shards": s3d_entries,
    }


def _synthesize_zero_leakage_eval_bundle(
    eval_bundle_out: Path,
    *,
    seq_shards: Sequence[SequenceMegacorpusShard],
    s3d_shards: Sequence[Struct3DMegacorpusShard],
    n_unseen_fold_domains: int,
    n_unseen_homolog_seqs: int,
    n_train_sub_seqs: int,
    seed: int,
) -> tuple[Path, set[int], set[bytes]]:
    """Carve a strictly zero-leakage fold-disjoint `Stage2Bundle` when an external bundle is not supplied.

    Returns `(eval_bundle_dir, forbidden_unseen_family_ids, holdout_seq_sha256_b32)`.
    """
    rng = np.random.Generator(np.random.PCG64([int(seed), 0xE7A1B04D]))

    # Group 3D chains by annotated family_id > 0 to pick unseen folds with valid 3D coordinates + contacts
    fam_to_3d: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for s_idx, sh3 in enumerate(s3d_shards):
        for loc_i in range(sh3.n_chains):
            fid = int(sh3.family_ids[loc_i])
            if fid > 0:
                fam_to_3d[fid].append((s_idx, loc_i))

    sorted_3d_fams = sorted(fam_to_3d.keys(), key=lambda f: (len(fam_to_3d[f]), int(f)))
    if len(sorted_3d_fams) < 4:
        raise ValueError(
            f"Need at least 4 distinct annotated families in struct3d_shards to carve unseen-fold holdouts, "
            f"got {len(sorted_3d_fams)}"
        )
    # Reserve up to 20% of smallest families (at least 2) strictly as unseen folds F
    n_uf_fams = max(2, min(max(2, len(sorted_3d_fams) // 5), int(n_unseen_fold_domains)))
    unseen_fold_fams: set[int] = set(sorted_3d_fams[:n_uf_fams])
    forbidden_seq_b32: set[bytes] = set()

    # Collect unseen-fold 3D probe/contact domains and unseen-fold sequence split F
    uf_seq_records: list[AnnotatedSequence] = []
    contact_meta_domains: list[dict[str, Any]] = []
    contact_npz_arrays: dict[str, np.ndarray] = {}

    uf_3d_candidates: list[tuple[int, int, int]] = []
    for fid in sorted(unseen_fold_fams):
        for s_idx, loc_i in fam_to_3d[fid]:
            uf_3d_candidates.append((fid, s_idx, loc_i))

    for d_k, (fid, s_idx, loc_i) in enumerate(uf_3d_candidates):
        sh3 = s3d_shards[s_idx]
        s0 = int(sh3.offsets[loc_i])
        s1 = int(sh3.offsets[loc_i + 1])
        toks = np.asarray(sh3.tokens[s0:s1], dtype=np.uint8)
        seq_str = decode_tokens_u8(toks)
        b32 = bytes(sh3.seq_sha256[loc_i])
        forbidden_seq_b32.add(b32)
        cath_t = f"1.10.{fid % 997 + 1}"
        cath_h = f"{cath_t}.10"
        uf_seq_records.append(
            AnnotatedSequence(
                seq_id=f"uf_3d_{d_k:05d}",
                sequence=seq_str,
                cath_h=cath_h,
                cath_t=cath_t,
            )
        )
        if len(contact_meta_domains) < int(n_unseen_fold_domains):
            crd = np.asarray(sh3.coords_ncaco[s0:s1], dtype=np.float32)
            msk = np.asarray(sh3.coord_mask[s0:s1], dtype=bool)
            cb = reconstruct_cb_from_ncaco(crd, msk)
            dom_id = f"ufdom_{d_k:05d}"
            contact_npz_arrays[f"cb_{dom_id}"] = cb
            contact_npz_arrays[f"mask_{dom_id}"] = msk
            contact_meta_domains.append(
                {
                    "domain_id": dom_id,
                    "sequence": seq_str,
                    "length": len(seq_str),
                    "cath_superfamily": cath_h,
                    "cath_topology": cath_t,
                    "mean_plddt": float(sh3.mean_plddt[loc_i]),
                }
            )

    # Also add any sequence-shard members belonging to `unseen_fold_fams` to F (and evict from training!)
    seen_seen_fams_seqs: list[tuple[int, str, bytes]] = []
    for sh in seq_shards:
        for loc_i in range(sh.n_sequences):
            fid = int(sh.family_ids[loc_i])
            s0 = int(sh.offsets[loc_i])
            s1 = int(sh.offsets[loc_i + 1])
            seq_str = decode_tokens_u8(np.asarray(sh.tokens[s0:s1], dtype=np.uint8))
            b32 = seq_sha256_bytes32(seq_str)
            if fid in unseen_fold_fams:
                if b32 not in forbidden_seq_b32:
                    forbidden_seq_b32.add(b32)
                    cath_t = f"1.10.{fid % 997 + 1}"
                    uf_seq_records.append(
                        AnnotatedSequence(
                            seq_id=f"uf_seq_{len(uf_seq_records):05d}",
                            sequence=seq_str,
                            cath_h=f"{cath_t}.10",
                            cath_t=cath_t,
                        )
                    )
            elif fid > 0 and b32 not in forbidden_seq_b32:
                seen_seen_fams_seqs.append((fid, seq_str, b32))

    if len(seen_seen_fams_seqs) < 4:
        raise ValueError("Insufficient seen-family sequences to carve unseen-homolog holdout split H")

    perm_seen = rng.permutation(len(seen_seen_fams_seqs)).tolist()
    n_uh = max(2, min(int(n_unseen_homolog_seqs), len(seen_seen_fams_seqs) // 5))
    uh_records: list[AnnotatedSequence] = []
    tr_sub_records: list[AnnotatedSequence] = []

    for rank_k, idx_s in enumerate(perm_seen):
        fid, seq_str, b32 = seen_seen_fams_seqs[idx_s]
        cath_t = f"2.20.{fid % 997 + 1}"
        cath_h = f"{cath_t}.10"
        if len(uh_records) < n_uh and b32 not in forbidden_seq_b32:
            forbidden_seq_b32.add(b32)
            uh_records.append(
                AnnotatedSequence(
                    seq_id=f"uh_{len(uh_records):05d}",
                    sequence=seq_str,
                    cath_h=cath_h,
                    cath_t=cath_t,
                )
            )
        elif len(tr_sub_records) < int(n_train_sub_seqs) and b32 not in forbidden_seq_b32:
            tr_sub_records.append(
                AnnotatedSequence(
                    seq_id=f"trsub_{rank_k:05d}",
                    sequence=seq_str,
                    cath_h=cath_h,
                    cath_t=cath_t,
                )
            )

    splits_dir = eval_bundle_out / "splits"
    bench_dir = eval_bundle_out / "benchmarks"
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    arm_key = "STRUCT_DIV"
    sp_tr = save_packed_split_npz(splits_dir / f"train_{arm_key}.npz", tr_sub_records)
    sp_tr_sub = save_packed_split_npz(splits_dir / f"eval_train_sub_{arm_key}.npz", tr_sub_records)
    sp_uh = save_packed_split_npz(splits_dir / f"eval_unseen_homolog_{arm_key}.npz", uh_records)
    sp_uf = save_packed_split_npz(splits_dir / "eval_unseen_fold.npz", uf_seq_records)

    np.savez_compressed(bench_dir / "unseen_fold_contacts.npz", **contact_npz_arrays)
    contacts_meta = {
        "schema": "stage2_unseen_fold_contacts",
        "n_domains": len(contact_meta_domains),
        "n_distinct_topologies": len({d["cath_topology"] for d in contact_meta_domains}),
        "npz_file": "unseen_fold_contacts.npz",
        "domains": contact_meta_domains,
    }
    write_canonical_infosd_json_with_sha256(bench_dir / "unseen_fold_contacts_meta.json", contacts_meta)

    bundle_manifest = {
        "schema": BUNDLE_SCHEMA,
        "created_utc": _now_utc(),
        "default_eval_arm_id": arm_key,
        "arms": {
            arm_key: {
                "train": sp_tr,
                "eval_train_sub": sp_tr_sub,
                "eval_unseen_homolog": sp_uh,
            }
        },
        "splits": {
            f"train_{arm_key}": sp_tr,
            f"eval_train_sub_{arm_key}": sp_tr_sub,
            f"eval_unseen_homolog_{arm_key}": sp_uh,
            "eval_unseen_fold": sp_uf,
        },
    }
    write_canonical_infosd_json_with_sha256(eval_bundle_out / "bundle_manifest.json", bundle_manifest)
    return eval_bundle_out, unseen_fold_fams, forbidden_seq_b32


def _collect_existing_bundle_holdout_filters(
    bundle: Stage2Bundle,
    *,
    eval_arm_id: str,
) -> tuple[set[bytes], set[str]]:
    """Collect exact SHA-256 digests of all evaluation holdout sequences ($H, F$, contacts) to block leakage."""
    holdout_b32: set[bytes] = set()
    unseen_topos: set[str] = set()

    arm_key = eval_arm_id if eval_arm_id in bundle.arm_ids else bundle.arm_ids[0]
    splits = bundle.load_arm_splits(arm_key)
    for sp_name in ("eval_unseen_homolog", "eval_unseen_fold"):
        st = splits[sp_name]
        for idx in range(st.n_sequences):
            s0 = int(st.offsets[idx])
            s1 = int(st.offsets[idx + 1])
            seq_str = decode_tokens_u8(np.asarray(st.tokens_flat[s0:s1], dtype=np.uint8))
            holdout_b32.add(seq_sha256_bytes32(seq_str))

    uf_name = f"eval_unseen_fold_{arm_key}" if (bundle.root / "splits" / f"eval_unseen_fold_{arm_key}.npz").is_file() else "eval_unseen_fold"
    _, uf_meta = bundle.load_split(uf_name)
    for t_str in uf_meta["cath_t"].tolist():
        if t_str:
            unseen_topos.add(str(t_str))

    for dom in bundle.load_contacts():
        holdout_b32.add(seq_sha256_bytes32(str(dom["sequence"]).strip().upper()))
        topo = str(dom.get("cath_topology", "")).strip()
        if topo:
            unseen_topos.add(topo)
    return holdout_b32, unseen_topos


def prepare_structure_diversity_arms(
    *,
    megacorpus_root: Path | str,
    output_dir: Path | str,
    eval_bundle_dir: Path | str | None = None,
    eval_arm_id: str = "M2000",
    target_seq_real_tokens: int = 100_000_000,
    medium_3d_chains: int = 300_000,
    large_3d_chains: int = 1_000_000,
    arch_family: str = "isd_champion_moe_attnres_se3",
    scale_tier: str | int = "150m",
    max_seq_len: int = 1024,
    struct_batch_ratio: float = 0.25,
    struct_dropout_prob: float = 0.50,
    lambda_contact: float = 0.05,
    lambda_burial: float = 0.03,
    total_realized_tokens: int = 1_400_000_000,
    milestone_every_realized_tokens: int = 100_000_000,
    derangement_window_size: int = 64,
    strict_shield_validation: bool = False,
    min_free_gib: float = 0.1,
    forbid_root_overlay: bool = False,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Build fixed `100M`-true-residue zero-leakage sequence pool + 5 controlled structural intervention arms."""
    if int(target_seq_real_tokens) <= 0:
        raise ValueError(f"target_seq_real_tokens must be > 0, got {target_seq_real_tokens}")
    if int(medium_3d_chains) < 2:
        raise ValueError(f"medium_3d_chains must be >= 2 (required for 0%-self-paired derangement), got {medium_3d_chains}")
    if int(large_3d_chains) < int(medium_3d_chains):
        raise ValueError(
            f"large_3d_chains ({large_3d_chains}) must be >= medium_3d_chains ({medium_3d_chains})"
        )
    if not (0.0 < float(struct_batch_ratio) < 1.0):
        raise ValueError(f"struct_batch_ratio for 3D arms must lie in (0.0, 1.0), got {struct_batch_ratio}")
    if not (0.0 <= float(struct_dropout_prob) < 1.0):
        raise ValueError(f"struct_dropout_prob must lie in [0.0, 1.0), got {struct_dropout_prob}")

    src_root = Path(megacorpus_root).resolve()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    seq_parent = src_root / "seq_shards"
    s3d_parent = src_root / "struct3d_shards"
    seq_dirs = sorted(d for d in seq_parent.iterdir() if d.is_dir() and not d.name.startswith(".")) if seq_parent.is_dir() else []
    s3d_dirs = sorted(d for d in s3d_parent.iterdir() if d.is_dir() and not d.name.startswith(".")) if s3d_parent.is_dir() else []

    if not seq_dirs:
        raise FileNotFoundError(f"No sequence shards found under {seq_parent}")
    if not s3d_dirs:
        raise FileNotFoundError(f"No 3D structure shards found under {s3d_parent}")

    if strict_shield_validation:
        for d in seq_dirs:
            validate_track_a_zero_leakage_shard(d, modality="sequence", verify_binary_sha256=True)
        for d in s3d_dirs:
            validate_track_a_zero_leakage_shard(d, modality="struct3d", verify_binary_sha256=True)

    seq_shards = [SequenceMegacorpusShard(d) for d in seq_dirs if verify_sealed_shard_dir(d) is not None]
    s3d_shards = [Struct3DMegacorpusShard(d) for d in s3d_dirs if verify_sealed_shard_dir(d) is not None]
    if not seq_shards or not s3d_shards:
        raise RuntimeError(f"Sealed sequence or 3D shards missing under {src_root}")

    # Resolve or carve zero-leakage evaluation bundle (F, H, T, and unseen-fold 3D contact/burial domains)
    forbidden_fams: set[int] = set()
    forbidden_b32: set[bytes] = set()
    if eval_bundle_dir is not None:
        resolved_eval_dir = Path(eval_bundle_dir).resolve()
        bundle = Stage2Bundle(resolved_eval_dir)
        eff_eval_arm_id = eval_arm_id if eval_arm_id in bundle.arm_ids else bundle.arm_ids[0]
        forbidden_b32, _ = _collect_existing_bundle_holdout_filters(bundle, eval_arm_id=eff_eval_arm_id)
    else:
        resolved_eval_dir, forbidden_fams, forbidden_b32 = _synthesize_zero_leakage_eval_bundle(
            out_root / "eval_bundle",
            seq_shards=seq_shards,
            s3d_shards=s3d_shards,
            n_unseen_fold_domains=32,
            n_unseen_homolog_seqs=64,
            n_train_sub_seqs=64,
            seed=int(seed),
        )
        eff_eval_arm_id = "STRUCT_DIV"

    forbidden_h64: set[int] = {int.from_bytes(b[:8], "little", signed=False) for b in forbidden_b32}

    # 1. Build fixed zero-leakage natural sequence pool reaching `target_seq_real_tokens` true non-padding residues
    rng_seq = np.random.Generator(np.random.PCG64([int(seed), 0x5E000100]))
    cand_seqs: list[tuple[int, int, int, int, int]] = []  # (shard_idx, loc_idx, length, fid, h64)
    seen_seq_h64: set[int] = set()
    for s_idx, sh in enumerate(seq_shards):
        offs = np.asarray(sh.offsets, dtype=np.int64)
        fids = np.asarray(sh.family_ids, dtype=np.uint32)
        h64s = np.asarray(sh.seq_hash64, dtype=np.uint64)
        for loc_i in range(sh.n_sequences):
            fid = int(fids[loc_i])
            if fid in forbidden_fams:
                continue
            hv = int(h64s[loc_i])
            if hv in seen_seq_h64:
                continue
            if hv in forbidden_h64:
                s0 = int(offs[loc_i])
                s1 = int(offs[loc_i + 1])
                seq_str = decode_tokens_u8(np.asarray(sh.tokens[s0:s1], dtype=np.uint8))
                if seq_sha256_bytes32(seq_str) in forbidden_b32:
                    continue
            ln = int(offs[loc_i + 1] - offs[loc_i])
            if ln <= 0:
                continue
            seen_seq_h64.add(hv)
            cand_seqs.append((s_idx, loc_i, ln, fid, hv))

    if not cand_seqs:
        raise RuntimeError("Zero eligible zero-leakage sequences available after holdout filtering")

    # Round-robin across families first so the fixed 100M sequence pool has clean natural superfamily coverage
    seq_by_fam: dict[int, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for item in cand_seqs:
        seq_by_fam[item[3]].append(item)
    for fam_k in seq_by_fam:
        grp = seq_by_fam[fam_k]
        if len(grp) > 1:
            p = rng_seq.permutation(len(grp)).tolist()
            seq_by_fam[fam_k] = [grp[i] for i in p]

    ordered_seq_fams = sorted(seq_by_fam.keys())
    rng_seq.shuffle(ordered_seq_fams)
    selected_seq_tuples: list[tuple[np.ndarray, int, int]] = []
    realized_seq_tokens = 0
    fam_ptrs = {f: 0 for f in ordered_seq_fams}
    progressed = True
    while realized_seq_tokens < int(target_seq_real_tokens) and progressed:
        progressed = False
        for fam_k in ordered_seq_fams:
            if realized_seq_tokens >= int(target_seq_real_tokens):
                break
            ptr = fam_ptrs[fam_k]
            grp = seq_by_fam[fam_k]
            if ptr < len(grp):
                s_idx, loc_i, ln, fid, hv = grp[ptr]
                fam_ptrs[fam_k] = ptr + 1
                progressed = True
                sh = seq_shards[s_idx]
                s0 = int(sh.offsets[loc_i])
                s1 = int(sh.offsets[loc_i + 1])
                toks_u8 = np.asarray(sh.tokens[s0:s1], dtype=np.uint8).copy()
                selected_seq_tuples.append((toks_u8, fid, hv))
                realized_seq_tokens += ln

    if realized_seq_tokens < int(target_seq_real_tokens):
        raise ValueError(
            f"Available zero-leakage sequences total {realized_seq_tokens:,} true tokens "
            f"< requested target_seq_real_tokens={int(target_seq_real_tokens):,}"
        )

    parent_seq_shields = dict(seq_shards[0].manifest.get("decontamination_shields") or _default_zero_leakage_shields())
    shared_seq_shard_dir = out_root / "shared_seq_shards" / "seq_pool_fixed"
    seq_manifest = write_sequence_megacorpus_shard(
        shared_seq_shard_dir,
        selected_seq_tuples,
        shard_id="fixed_natural_seq_pool",
        source_tag="zero_leakage_natural_seq_pool",
        decontamination_shields=parent_seq_shields,
        min_free_gib=min_free_gib,
        forbid_root_overlay=forbid_root_overlay,
    )
    seq_manifest_sha = sha256_file(shared_seq_shard_dir / "shard_manifest.json")
    seq_distinct_fams = len({int(r[1]) for r in selected_seq_tuples if int(r[1]) > 0})

    # 2. Scan deduplicated zero-leakage 3D pool with valid finite [N, CA, C, O] segments
    cand_3d: list[_Chain3DRecord] = []
    seen_3d_b32: set[bytes] = set()
    for s_idx, sh3 in enumerate(s3d_shards):
        offs = np.asarray(sh3.offsets, dtype=np.int64)
        fids = np.asarray(sh3.family_ids, dtype=np.uint32)
        plddts = np.asarray(sh3.mean_plddt, dtype=np.float32)
        for loc_i in range(sh3.n_chains):
            fid = int(fids[loc_i])
            if fid in forbidden_fams:
                continue
            b32 = bytes(sh3.seq_sha256[loc_i])
            if b32 in seen_3d_b32 or b32 in forbidden_b32:
                continue
            s0 = int(offs[loc_i])
            s1 = int(offs[loc_i + 1])
            ln = s1 - s0
            if ln < 8:
                continue
            msk = np.asarray(sh3.coord_mask[s0:s1], dtype=bool)
            crd = np.asarray(sh3.coords_ncaco[s0:s1], dtype=np.float32)
            ok = msk & np.isfinite(crd).all(axis=(1, 2))
            if int(ok.sum()) < max(8, int(0.80 * ln)):
                continue
            z1 = np.asarray(sh3.z1_3di[s0:s1], dtype=np.uint8)
            eff_fid = fid if fid > 0 else _derive_dark_3di_cluster_id(z1)
            seen_3d_b32.add(b32)
            cand_3d.append(
                _Chain3DRecord(
                    shard_idx=s_idx,
                    local_idx=loc_i,
                    length=ln,
                    annotated_family_id=fid,
                    effective_family_id=eff_fid,
                    mean_plddt=float(plddts[loc_i]),
                    seq_sha256_b32=b32,
                )
            )

    if len(cand_3d) < int(large_3d_chains):
        raise ValueError(
            f"Available deduplicated zero-leakage 3D chains ({len(cand_3d):,}) "
            f"< required large_3d_chains ({int(large_3d_chains):,})"
        )

    # Select indices for Arms B, C, E
    idx_b = _select_low_fold_diversity_chains(cand_3d, int(medium_3d_chains), seed=int(seed) + 11)
    lens_b = np.asarray([cand_3d[i].length for i in idx_b], dtype=np.int64)
    idx_c = _select_high_fold_diversity_chains(
        cand_3d,
        int(medium_3d_chains),
        reference_lengths=lens_b,
        seed=int(seed) + 22,
    )
    idx_e = _select_high_fold_diversity_chains(
        cand_3d,
        int(large_3d_chains),
        reference_lengths=None,
        seed=int(seed) + 33,
    )

    fams_b = {cand_3d[i].effective_family_id for i in idx_b}
    fams_c = {cand_3d[i].effective_family_id for i in idx_c}
    total_avail_fams = len({r.effective_family_id for r in cand_3d})
    if total_avail_fams > len(fams_b) and not (len(fams_b) < len(fams_c)):
        raise RuntimeError(
            f"Fold-diversity separation failed: Arm B distinct families ({len(fams_b)}) "
            f"not strictly less than Arm C ({len(fams_c)})"
        )

    def _materialize_paired_candidates(sel_indices: Sequence[int]) -> list[tuple[StreamingCandidate3D, np.ndarray]]:
        out_list: list[tuple[StreamingCandidate3D, np.ndarray]] = []
        for k_i, r_idx in enumerate(sel_indices):
            rec = cand_3d[r_idx]
            sh3 = s3d_shards[rec.shard_idx]
            s0 = int(sh3.offsets[rec.local_idx])
            s1 = int(sh3.offsets[rec.local_idx + 1])
            toks_u8 = np.asarray(sh3.tokens[s0:s1], dtype=np.uint8).copy()
            seq_str = decode_tokens_u8(toks_u8)
            crd_f16 = np.asarray(sh3.coords_ncaco[s0:s1], dtype=np.float16).copy()
            msk_b = np.asarray(sh3.coord_mask[s0:s1], dtype=np.bool_).copy()
            z1_u8 = np.asarray(sh3.z1_3di[s0:s1], dtype=np.uint8).copy()
            cand = StreamingCandidate3D(
                record_id=f"c3d_{k_i:07d}",
                sequence=seq_str,
                tokens_u8=toks_u8,
                coords_ncaco=crd_f16,
                coord_mask=msk_b,
                plddt=np.full(toks_u8.size, rec.mean_plddt, dtype=np.float32),
                mean_plddt=rec.mean_plddt,
                family_str=f"FAM:{rec.annotated_family_id}" if rec.annotated_family_id > 0 else "",
                family_id_u32=rec.annotated_family_id,
                seq_sha256_b32=rec.seq_sha256_b32,
                source_kind="paired_3d",
            )
            out_list.append((cand, z1_u8))
        return out_list

    chains_b = _materialize_paired_candidates(idx_b)
    chains_c = _materialize_paired_candidates(idx_c)
    chains_e = _materialize_paired_candidates(idx_e)

    # Construct Arm D: EXACT same sequences & EXACT same 3D donor structures as Arm C under 0%-self-paired derangement
    c_lengths = np.asarray([int(c.tokens_u8.size) for c, _ in chains_c], dtype=np.int64)
    c_eff_fams = np.asarray([cand_3d[i].effective_family_id for i in idx_c], dtype=np.int64)
    perm_d = build_length_matched_derangement(
        c_lengths,
        c_eff_fams,
        window_size=int(derangement_window_size),
        seed=int(seed) + 44,
    )

    rng_d = np.random.Generator(np.random.PCG64([int(seed), 0xD04003D0]))
    chains_d: list[tuple[StreamingCandidate3D, np.ndarray]] = []
    bond_audits_d: list[dict[str, Any]] = []
    n_cross_fam_d = 0
    for i_tgt in range(len(chains_c)):
        j_donor = int(perm_d[i_tgt])
        assert j_donor != i_tgt
        tgt_cand, _ = chains_c[i_tgt]
        donor_cand, donor_z1 = chains_c[j_donor]
        if c_eff_fams[i_tgt] != c_eff_fams[j_donor]:
            n_cross_fam_d += 1

        shuf_crd, shuf_msk, shuf_z1 = adapt_donor_ncaco_to_target_length(
            donor_cand.coords_ncaco,
            donor_cand.coord_mask,
            donor_z1,
            target_length=int(tgt_cand.tokens_u8.size),
            rng=rng_d,
        )
        audit = audit_ncaco_backbone_geometry(shuf_crd, shuf_msk)
        if not audit["all_finite"] or not audit["valid_physical_geometry"]:
            raise RuntimeError(f"Shuffled structure #{i_tgt} (donor #{j_donor}) failed bond geometry audit: {audit}")
        bond_audits_d.append(audit)

        cand_d = StreamingCandidate3D(
            record_id=f"c3d_shuf_{i_tgt:07d}",
            sequence=tgt_cand.sequence,
            tokens_u8=tgt_cand.tokens_u8.copy(),
            coords_ncaco=shuf_crd,
            coord_mask=shuf_msk,
            plddt=np.full(tgt_cand.tokens_u8.size, donor_cand.mean_plddt, dtype=np.float32),
            mean_plddt=donor_cand.mean_plddt,
            family_str=tgt_cand.family_str,
            family_id_u32=tgt_cand.family_id_u32,
            seq_sha256_b32=tgt_cand.seq_sha256_b32,
            source_kind="shuffled_derangement_3d",
        )
        chains_d.append((cand_d, shuf_z1))

    # Save exact derangement permutation & donor audit archive for shuffled_300k_high_fold_diversity
    derange_npz_path = out_root / "shuffled_300k_derangement_map.npz"
    np.savez_compressed(
        derange_npz_path,
        perm=perm_d,
        paired_high_div_source_indices=np.asarray(idx_c, dtype=np.int64),
        target_lengths=c_lengths,
        donor_lengths=c_lengths[perm_d],
        target_effective_family_ids=c_eff_fams,
        donor_effective_family_ids=c_eff_fams[perm_d],
        target_seq_sha256=np.stack([np.frombuffer(c.seq_sha256_b32, dtype=np.uint8) for c, _ in chains_c], axis=0),
        donor_struct_sha256=np.stack(
            [np.frombuffer(chains_c[int(j)][0].seq_sha256_b32, dtype=np.uint8) for j in perm_d.tolist()],
            axis=0,
        ),
    )

    parent_3d_shields = dict(s3d_shards[0].manifest.get("decontamination_shields") or _default_zero_leakage_shields())
    backbone_spec = resolve_structure_diversity_backbone_spec(
        arch_family=arch_family,
        scale_tier=scale_tier,
        max_seq_len=max_seq_len,
        lambda_contact=lambda_contact,
        lambda_burial=lambda_burial,
    )
    param_counts = exact_arena_param_breakdown(backbone_spec)

    arm_Specs_raw: list[tuple[str, str, list[tuple[StreamingCandidate3D, np.ndarray]] | None, list[int]]] = [
        (ARM_PURE_SEQ_0STRUCT_ID, "none", None, []),
        (ARM_PAIRED_300K_LOW_DIV_ID, "paired", chains_b, idx_b),
        (ARM_PAIRED_300K_HIGH_DIV_ID, "paired", chains_c, idx_c),
        (ARM_SHUFFLED_300K_HIGH_DIV_ID, "shuffled_derangement", chains_d, idx_c),
        (ARM_PAIRED_1M_HIGH_DIV_ID, "paired", chains_e, idx_e),
    ]

    arms_summary: dict[str, dict[str, Any]] = {}
    indices_dir = out_root / "indices"
    indices_dir.mkdir(parents=True, exist_ok=True)

    for arm_id, pairing_mode, arm_chains, src_3d_idxs in arm_Specs_raw:
        is_pure_seq = arm_id == ARM_PURE_SEQ_0STRUCT_ID
        s3d_dir: Path | None = None
        s3d_man: dict[str, Any] | None = None
        s3d_sha = ""
        if not is_pure_seq and arm_chains is not None:
            s3d_dir = out_root / "arm_struct3d_shards" / arm_id / "struct3d_0000"
            s3d_man = write_struct3d_megacorpus_shard(
                s3d_dir,
                arm_chains,
                shard_id=f"{arm_id}_struct3d",
                source_tag=f"structure_diversity_{pairing_mode}",
                decontamination_shields=parent_3d_shields,
                min_free_gib=min_free_gib,
                forbid_root_overlay=forbid_root_overlay,
            )
            s3d_sha = sha256_file(s3d_dir / "shard_manifest.json")

        idx_doc = _build_arm_dual_track_index_doc(
            out_root,
            seq_shard_dir=shared_seq_shard_dir,
            seq_manifest=seq_manifest,
            seq_manifest_sha256=seq_manifest_sha,
            s3d_shard_dir=s3d_dir,
            s3d_manifest=s3d_man,
            s3d_manifest_sha256=s3d_sha,
        )
        idx_path = indices_dir / f"{arm_id}_index.json"
        idx_sha = write_canonical_infosd_json_with_sha256(idx_path, idx_doc)

        if is_pure_seq or arm_chains is None:
            n_c = 0
            tot_res = 0
            n_dist_eff = 0
            n_dist_ann = 0
            mean_l = 0.0
            std_l = 0.0
            q_10_50_90 = [0.0, 0.0, 0.0]
        else:
            lens_arr = np.asarray([int(c.tokens_u8.size) for c, _ in arm_chains], dtype=np.float64)
            n_c = len(arm_chains)
            tot_res = int(lens_arr.sum())
            n_dist_eff = len({cand_3d[i].effective_family_id for i in src_3d_idxs})
            n_dist_ann = len({cand_3d[i].annotated_family_id for i in src_3d_idxs if cand_3d[i].annotated_family_id > 0})
            mean_l = float(lens_arr.mean())
            std_l = float(lens_arr.std(ddof=0))
            q_10_50_90 = [float(x) for x in np.quantile(lens_arr, [0.10, 0.50, 0.90]).tolist()]

        arm_entry: dict[str, Any] = {
            "arm_id": arm_id,
            "pairing_mode": pairing_mode,
            "index_relpath": os.path.relpath(idx_path, out_root).replace(os.sep, "/"),
            "index_sha256": idx_sha,
            "n_seq_pool_items": len(selected_seq_tuples),
            "realized_seq_pool_tokens": realized_seq_tokens,
            "n_3d_chains": n_c,
            "total_3d_residues": tot_res,
            "n_distinct_3d_families": n_dist_eff,
            "n_distinct_annotated_3d_families": n_dist_ann,
            "mean_3d_chain_length": mean_l,
            "std_3d_chain_length": std_l,
            "length_quantiles_p10_p50_p90": q_10_50_90,
            "struct_batch_ratio": 0.0 if is_pure_seq else float(struct_batch_ratio),
            "struct_dropout_prob": 0.0 if is_pure_seq else float(struct_dropout_prob),
            "aux_geom_enabled": not is_pure_seq,
            "lambda_contact": 0.0 if is_pure_seq else float(backbone_spec.lambda_contact),
            "lambda_burial": 0.0 if is_pure_seq else float(backbone_spec.lambda_burial),
            "lambda_final_burial": 0.0 if is_pure_seq else float(backbone_spec.lambda_final_burial),
        }
        if arm_id == ARM_SHUFFLED_300K_HIGH_DIV_ID:
            arm_entry["derangement_audit"] = {
                "derangement_map_relpath": derange_npz_path.name,
                "derangement_map_sha256": sha256_file(derange_npz_path),
                "derangement_verified": True,
                "n_fixed_points": 0,
                "self_pairing_rate": 0.0,
                "cross_family_mismatch_rate": float(n_cross_fam_d) / float(max(1, len(chains_d))),
                "same_sequences_as_paired_300k_high_fold_diversity": True,
                "same_donor_structures_as_paired_300k_high_fold_diversity": True,
                "all_coords_finite": True,
                "all_valid_physical_bond_geometry": True,
                "mean_n_ca_angstrom": float(np.mean([a["mean_n_ca_angstrom"] for a in bond_audits_d])),
                "mean_ca_c_angstrom": float(np.mean([a["mean_ca_c_angstrom"] for a in bond_audits_d])),
                "mean_c_o_angstrom": float(np.mean([a["mean_c_o_angstrom"] for a in bond_audits_d])),
                "mean_peptide_c_n_angstrom": float(np.mean([a["mean_peptide_c_n_angstrom"] for a in bond_audits_d])),
                "mean_ca_ca_angstrom": float(np.mean([a["mean_ca_ca_angstrom"] for a in bond_audits_d])),
            }
        arms_summary[arm_id] = arm_entry

    cfg_for_prov = {
        "target_seq_real_tokens": int(target_seq_real_tokens),
        "medium_3d_chains": int(medium_3d_chains),
        "large_3d_chains": int(large_3d_chains),
        "model_spec": backbone_spec.to_dict(),
        "struct_batch_ratio": float(struct_batch_ratio),
        "struct_dropout_prob": float(struct_dropout_prob),
        "total_realized_tokens": int(total_realized_tokens),
        "milestone_every_realized_tokens": int(milestone_every_realized_tokens),
        "seed": int(seed),
    }
    prov = collect_runtime_provenance(cfg_for_prov)
    manifest = {
        "schema": STRUCTURE_DIVERSITY_ARMS_MANIFEST_SCHEMA,
        "created_utc": _now_utc(),
        "git_commit": prov["git_commit"],
        "config_sha256": prov["config_sha256"],
        "provenance": prov,
        "accounting_unit": "realized_non_pad_tokens",
        "eval_bundle_dir_relpath": os.path.relpath(resolved_eval_dir, out_root).replace(os.sep, "/"),
        "eval_arm_id": eff_eval_arm_id,
        "target_seq_real_tokens": int(target_seq_real_tokens),
        "realized_seq_real_tokens": int(realized_seq_tokens),
        "n_seq_pool_items": len(selected_seq_tuples),
        "n_distinct_seq_families": int(seq_distinct_fams),
        "medium_3d_chains": int(medium_3d_chains),
        "large_3d_chains": int(large_3d_chains),
        "shared_backbone": {
            "arch_family": backbone_spec.arch_family,
            "scale_tier": backbone_spec.scale_tier,
            "objective": "mlm_15",
            "model_spec": backbone_spec.to_dict(),
            "parameter_counts": param_counts,
            "struct_batch_ratio_3d_arms": float(struct_batch_ratio),
            "struct_dropout_prob_3d_arms": float(struct_dropout_prob),
            "lambda_contact_3d_arms": float(backbone_spec.lambda_contact),
            "lambda_burial_3d_arms": float(backbone_spec.lambda_burial),
            "lambda_final_burial_3d_arms": float(backbone_spec.lambda_final_burial),
            "total_realized_tokens": int(total_realized_tokens),
            "milestone_every_realized_tokens": int(milestone_every_realized_tokens),
        },
        "arms": arms_summary,
    }
    write_canonical_infosd_json_with_sha256(
        out_root / STRUCTURE_DIVERSITY_ARMS_MANIFEST_FILENAME,
        manifest,
    )
    return manifest


prepare_exp3_arms = prepare_structure_diversity_arms


# --------------------------------------------------------------------------- #
# 3. Unsupervised Categorical Jacobian / APC Contact Coupling & Pure-Seq Eval
# --------------------------------------------------------------------------- #


def apply_average_product_correction(
    raw_coupling: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    eps: float = 1.0e-8,
) -> np.ndarray:
    """Apply symmetric off-diagonal Average Product Correction (APC) to an `[L, L]` coupling matrix."""
    mat = np.asarray(raw_coupling, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square [L, L] coupling matrix, got {mat.shape}")
    L = int(mat.shape[0])
    v = np.ones(L, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if v.shape != (L,):
        raise ValueError(f"valid_mask shape {v.shape} != ({L},)")

    sym = 0.5 * (mat + mat.T)
    pair_valid = v[:, None] & v[None, :]
    np.fill_diagonal(pair_valid, False)
    sym = np.where(pair_valid, sym, 0.0)

    n_valid = int(v.sum())
    if n_valid <= 2:
        return sym

    denom_row = float(max(1, n_valid - 1))
    row_mean = sym.sum(axis=1, keepdims=True) / denom_row
    col_mean = sym.sum(axis=0, keepdims=True) / denom_row
    tot_mean = float(sym.sum()) / float(max(1, n_valid * (n_valid - 1)))
    if abs(tot_mean) <= float(eps):
        return sym
    apc = sym - (row_mean @ col_mean) / tot_mean
    return np.where(pair_valid, apc, 0.0)


@torch.no_grad()
def compute_categorical_jacobian_apc_matrix(
    raw_model: PanModalArenaModel,
    seq_tokens: np.ndarray,
    *,
    valid_res: np.ndarray | None = None,
    mode: str = "masked",
    batch_size: int = 64,
    precision: str = "bf16",
) -> np.ndarray:
    """Compute unsupervised pure-sequence (`B_ext = 0`) Categorical Jacobian + APC contact matrix `[L, L]`.

    Perturbs each residue `i` individually (`mode='masked'` replaces `s_i` with `<MASK>`, `L + 1` sequences;
    `mode='mutated_20aa'` substitutes all 20 amino acids at `i`, `20 * L` sequences), gauge-centers the `V = 20`
    output logits across amino acids, computes `J_raw[i, j] = ||Delta z_j(i)||_2`, symmetrizes, and applies APC.
    Completely independent of any auxiliary geometry head.
    """
    if mode not in ("masked", "mutated_20aa"):
        raise ValueError(f"mode must be 'masked' or 'mutated_20aa', got {mode!r}")
    toks = np.asarray(seq_tokens, dtype=np.int64).reshape(-1)
    L = int(toks.size)
    if L == 0:
        return np.zeros((0, 0), dtype=np.float64)

    device = next(raw_model.parameters()).device
    ac_ctx = _eval_autocast(device, precision)
    bsz_chunk = max(1, int(batch_size))

    if mode == "masked":
        # Row 0: unmasked reference sequence; Row i+1: single-site mask at residue i
        all_inp = np.repeat(toks[None, :], L + 1, axis=0)
        ar = np.arange(L, dtype=np.int64)
        all_inp[ar + 1, ar] = MASK_AA_ID
        centered_logits = np.empty((L + 1, L, VOCAB_AA), dtype=np.float32)

        for s0 in range(0, L + 1, bsz_chunk):
            s1 = min(L + 1, s0 + bsz_chunk)
            inp_t = torch.from_numpy(all_inp[s0:s1]).to(device=device, dtype=torch.long)
            val_t = torch.ones_like(inp_t, dtype=torch.bool)
            with ac_ctx:
                out = raw_model(
                    inp_t,
                    val_t,
                    coords_xyz=None,
                    coords_ncaco=None,
                    struct_mask=None,
                    local_geom=None,
                    z1_ids=None,
                    homolog_ids=None,
                    homolog_valid=None,
                )
            lg = out.aa_logits[:, :, :VOCAB_AA].float()
            lg = lg - lg.mean(dim=-1, keepdim=True)
            centered_logits[s0:s1] = lg.detach().cpu().numpy()

        ref = centered_logits[0]  # [L, 20]
        pert = centered_logits[1:] - ref[None, :, :]  # [L_i, L_j, 20]
        raw_j = np.linalg.norm(pert.astype(np.float64), axis=-1)  # [L, L]
        return apply_average_product_correction(raw_j, valid_mask=valid_res)

    # Full 20-AA single-site categorical Jacobian: [L, 20, L, 20] evaluated site-chunk by site-chunk
    raw_j = np.zeros((L, L), dtype=np.float64)
    aa_grid = np.arange(VOCAB_AA, dtype=np.int64)
    sites_per_batch = max(1, bsz_chunk // VOCAB_AA)
    for i0 in range(0, L, sites_per_batch):
        i1 = min(L, i0 + sites_per_batch)
        n_s = i1 - i0
        inp_chunk = np.repeat(toks[None, :], n_s * VOCAB_AA, axis=0)
        for loc_s, site_i in enumerate(range(i0, i1)):
            r0 = loc_s * VOCAB_AA
            inp_chunk[r0 : r0 + VOCAB_AA, site_i] = aa_grid
        inp_t = torch.from_numpy(inp_chunk).to(device=device, dtype=torch.long)
        val_t = torch.ones_like(inp_t, dtype=torch.bool)
        with ac_ctx:
            out = raw_model(
                inp_t,
                val_t,
                coords_xyz=None,
                coords_ncaco=None,
                struct_mask=None,
                local_geom=None,
                z1_ids=None,
                homolog_ids=None,
                homolog_valid=None,
            )
        lg = out.aa_logits[:, :, :VOCAB_AA].float()
        lg = lg - lg.mean(dim=-1, keepdim=True)
        lg_np = lg.detach().cpu().numpy().reshape(n_s, VOCAB_AA, L, VOCAB_AA).astype(np.float64)
        lg_np = lg_np - lg_np.mean(axis=1, keepdims=True)
        raw_j[i0:i1] = np.sqrt(np.mean(np.sum(lg_np * lg_np, axis=-1), axis=1))
    return apply_average_product_correction(raw_j, valid_mask=valid_res)


def _compute_domain_contact_metrics_with_l2(
    score_mat: np.ndarray,
    true_cmap: np.ndarray,
    valid_res: np.ndarray | None = None,
    *,
    min_sep: int = 24,
) -> dict[str, float]:
    """Compute `(auroc, p_at_l, p_at_l2, p_at_l5)` over upper-triangular `|i - j| >= min_sep` pairs."""
    auroc, p_at_l, p_at_l5 = _compute_full_domain_contact_p_at_l(
        score_mat,
        true_cmap,
        valid_res=valid_res,
        min_sep=min_sep,
    )
    seq_len = int(true_cmap.shape[0])
    ii, jj = np.triu_indices(seq_len, k=int(min_sep))
    if valid_res is not None:
        v = np.asarray(valid_res, dtype=bool)
        ok = v[ii] & v[jj]
        ii, jj = ii[ok], jj[ok]
        eff_l = max(1, int(v.sum()))
    else:
        eff_l = seq_len
    if ii.size == 0:
        return {"auroc": 0.5, "p_at_l": 0.0, "p_at_l2": 0.0, "p_at_l5": 0.0}
    labels = (np.asarray(true_cmap[ii, jj]) > 0).astype(np.int64)
    if int(labels.sum()) == 0:
        return {"auroc": 0.5, "p_at_l": 0.0, "p_at_l2": 0.0, "p_at_l5": 0.0}
    scores = np.asarray(score_mat[ii, jj], dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")
    top_l2 = max(1, min(max(1, eff_l // 2), order.size))
    p_at_l2 = float(np.mean(labels[order[:top_l2]]))
    return {
        "auroc": float(auroc),
        "p_at_l": float(p_at_l),
        "p_at_l2": float(p_at_l2),
        "p_at_l5": float(p_at_l5),
    }


@torch.no_grad()
def _score_pure_sequence_split_ddp(
    raw_model: PanModalArenaModel,
    store: PackedSequenceStore,
    *,
    batch_size: int = 32,
    precision: str = "bf16",
    num_draws: int = 2,
    collect_logits: bool = True,
    eval_seed: int = 20261209,
) -> tuple[float, dict[str, float] | None, torch.Tensor | None, torch.Tensor | None]:
    """Evaluate a `PackedSequenceStore` split strictly in pure-sequence mode (`B_ext = 0`)."""
    device = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = _eval_autocast(device, precision)

    n_seq = int(store.n_sequences)
    order = np.argsort(-store.lengths, kind="mergesort")
    batches = build_canonical_batches(n_seq, batch_size, order_idx=order)
    my_batches = stripe_canonical_batches(batches, ctx.rank, ctx.world_size)

    local_nll = 0.0
    local_cnt = 0.0
    lg_list: list[torch.Tensor] = []
    tg_list: list[torch.Tensor] = []

    for cb in my_batches:
        idxs = cb.indices
        tok_np, val_np, lens = _collate_packed_slice(store, idxs, max_len=raw_model.spec.max_seq_len)
        tgt_t = torch.from_numpy(tok_np).to(device=device, dtype=torch.long)
        val_t = torch.from_numpy(val_np).to(device=device, dtype=torch.bool)

        for d_i in range(max(1, int(num_draws))):
            mask_np = np.zeros_like(val_np)
            for r_i, (s_idx, ln) in enumerate(zip(idxs.tolist(), lens)):
                mask_np[r_i, :ln] = _deterministic_seq_mlm_mask(
                    int(s_idx), ln, draw_idx=d_i, mask_rate=0.15, seed=eval_seed
                )
            mask_t = torch.from_numpy(mask_np).to(device=device, dtype=torch.bool)
            inp_t = torch.where(mask_t, torch.full_like(tgt_t, MASK_AA_ID), tgt_t)
            with ac_ctx:
                out = raw_model(
                    inp_t,
                    val_t,
                    coords_xyz=None,
                    coords_ncaco=None,
                    struct_mask=None,
                    local_geom=None,
                    z1_ids=None,
                    homolog_ids=None,
                    homolog_valid=None,
                )
            lg_m = out.aa_logits[mask_t].float()
            tg_m = tgt_t[mask_t]
            if tg_m.numel() > 0:
                local_nll += float(F.cross_entropy(lg_m, tg_m, reduction="none").to(torch.float64).sum().item())
                local_cnt += float(tg_m.numel())
                if collect_logits:
                    lg_list.append(lg_m.detach().cpu())
                    tg_list.append(tg_m.detach().cpu())

    red = all_reduce_sum_f64([local_nll, local_cnt], device=device)
    raw_bits = float((red[0] / max(1.0, red[1])) / LN2)
    if not collect_logits:
        return raw_bits, None, None, None
    loc_lg = torch.cat(lg_list, dim=0) if lg_list else torch.empty((0, VOCAB_AA), dtype=torch.float32)
    loc_tg = torch.cat(tg_list, dim=0) if tg_list else torch.empty((0,), dtype=torch.long)
    cal = compute_distributed_temperature_calibrated_bits(loc_lg, loc_tg, device=device)
    return raw_bits, cal, loc_lg, loc_tg


def _partition_domains_fold_disjoint(domains: Sequence[Mapping[str, Any]]) -> tuple[list[int], list[int]]:
    """Deterministically partition unseen-fold 3D domains 75/25 by fold topology (`cath_topology`) without leakage."""
    n_dom = len(domains)
    if n_dom < 2:
        raise ValueError(f"Leak-free frozen linear geometry probes require >= 2 unseen-fold domains, got {n_dom}")
    fold_keys = [
        str(d.get("cath_topology") or d.get("fold_id") or d.get("domain_id") or f"dom_{idx}")
        for idx, d in enumerate(domains)
    ]
    uniq_folds = sorted(set(fold_keys))
    if len(uniq_folds) >= 2:
        n_tr_folds = min(len(uniq_folds) - 1, max(1, int(round(0.75 * len(uniq_folds)))))
        tr_set = set(uniq_folds[:n_tr_folds])
        tr_idxs = [i for i, fk in enumerate(fold_keys) if fk in tr_set]
        te_idxs = [i for i, fk in enumerate(fold_keys) if fk not in tr_set]
        if tr_idxs and te_idxs:
            return tr_idxs, te_idxs
    n_tr = min(n_dom - 1, max(1, int(round(0.75 * n_dom))))
    return list(range(n_tr)), list(range(n_tr, n_dom))


@torch.no_grad()
def evaluate_structure_diversity_arm(
    model: nn.Module,
    *,
    bundle: Stage2Bundle | None = None,
    eval_arm_id: str = "M2000",
    eval_unseen_fold_store: PackedSequenceStore | None = None,
    eval_unseen_homolog_store: PackedSequenceStore | None = None,
    eval_train_sub_store: PackedSequenceStore | None = None,
    unseen_fold_3d_domains: Sequence[Mapping[str, Any]] | None = None,
    realized_tokens_seen: int = 0,
    batch_size: int = 32,
    jacobian_batch_size: int = 64,
    jacobian_mode: str = "masked",
    max_jacobian_domains: int | None = None,
    max_probe_pairs_per_train_domain: int = 512,
    mlm_num_draws: int = 2,
    precision: str = "bf16",
    eval_seed: int = 20261209,
) -> dict[str, Any]:
    """Evaluate a structure-diversity intervention model checkpoint strictly in pure-sequence mode (`B_ext = 0`).

    Computes:
      1. Calibrated unseen-fold & unseen-homolog gains (`delta_h_shared_cal`, `delta_h_family`,
         `delta_h_reuse = delta_h_shared_cal + delta_h_family`, `Delta_cal`, optional `delta_h_individual`).
      2. Leak-free frozen final-layer Ridge burial `R^2` and long-range (`|i - j| >= 24`, `C_beta < 8 A`)
         contact `AUROC`, `P@L/5`, and `P@L` independent of any `aux_geom` head.
      3. Unsupervised Categorical Jacobian + APC contact coupling (`jacobian_contact_p_at_l5`,
         `jacobian_contact_p_at_l2`, `jacobian_contact_auroc`) from `V = 20` language modeling logits.
    """
    t0 = time.perf_counter()
    raw_model = unwrap_arena_model(model)
    was_training = model.training
    raw_model.eval()
    device = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = _eval_autocast(device, precision)

    if bundle is not None:
        arm_key = eval_arm_id if eval_arm_id in bundle.arm_ids else bundle.arm_ids[0]
        splits = bundle.load_arm_splits(arm_key)
        uf_store = eval_unseen_fold_store or splits["eval_unseen_fold"]
        uh_store = eval_unseen_homolog_store or splits["eval_unseen_homolog"]
        tr_store = eval_train_sub_store or splits.get("eval_train_sub")
        domains = list(unseen_fold_3d_domains) if unseen_fold_3d_domains is not None else bundle.load_contacts()
    else:
        if eval_unseen_fold_store is None or eval_unseen_homolog_store is None:
            raise ValueError(
                "Either `bundle` or both `eval_unseen_fold_store` and `eval_unseen_homolog_store` must be provided"
            )
        uf_store = eval_unseen_fold_store
        uh_store = eval_unseen_homolog_store
        tr_store = eval_train_sub_store
        domains = list(unseen_fold_3d_domains or ())

    try:
        # 1. Pure-Sequence (B_ext = 0) Three-Tier Holdout Calibration
        l_t_raw: float | None = None
        if tr_store is not None and int(tr_store.n_sequences) > 0:
            l_t_raw, _, _, _ = _score_pure_sequence_split_ddp(
                raw_model,
                tr_store,
                batch_size=batch_size,
                precision=precision,
                num_draws=mlm_num_draws,
                collect_logits=False,
                eval_seed=eval_seed,
            )

        l_h_raw, _, hom_lg, hom_tg = _score_pure_sequence_split_ddp(
            raw_model,
            uh_store,
            batch_size=batch_size,
            precision=precision,
            num_draws=mlm_num_draws,
            collect_logits=True,
            eval_seed=eval_seed,
        )
        l_f_raw, uf_cal, _, _ = _score_pure_sequence_split_ddp(
            raw_model,
            uf_store,
            batch_size=batch_size,
            precision=precision,
            num_draws=mlm_num_draws,
            collect_logits=True,
            eval_seed=eval_seed,
        )
        assert uf_cal is not None
        h_f_cal = float(uf_cal["calibrated_bits_per_tok"])
        t_opt_f = float(uf_cal["optimal_temperature"])
        delta_cal = float(uf_cal["Delta_cal"])
        h_h_cal = _eval_bits_at_temperature_ddp(hom_lg, hom_tg, t_opt_f, device=device)

        delta_h_shared = float(LOG2_20 - l_f_raw)
        delta_h_shared_cal = float(LOG2_20 - h_f_cal)
        delta_h_family = float(h_f_cal - h_h_cal)
        delta_h_family_raw = float(l_f_raw - l_h_raw)
        delta_h_reuse = float(delta_h_shared_cal + delta_h_family)
        delta_h_individual = float(l_h_raw - l_t_raw) if l_t_raw is not None else None

        # 2. Pure-Sequence (B_ext = 0) Frozen Final-Layer Linear Probes + Unsupervised Categorical Jacobian / APC
        frozen_burial_r2 = 0.0
        burial_by_tap = {"stem": 0.0, "loop1": 0.0, "loop2": 0.0, "final": 0.0}
        frozen_contact_auroc = 0.5
        frozen_contact_p_at_l5 = 0.0
        frozen_contact_p_at_l = 0.0
        jac_auroc = 0.5
        jac_p_at_l5 = 0.0
        jac_p_at_l2 = 0.0
        jac_p_at_l = 0.0

        usable_domains = [
            d
            for d in domains
            if 25 <= len(str(d["sequence"]).strip()) <= int(raw_model.spec.max_seq_len)
        ]
        if usable_domains:
            n_dom = len(usable_domains)
            jac_cap = n_dom if max_jacobian_domains is None else min(n_dom, max(1, int(max_jacobian_domains)))
            dom_batches = build_canonical_batches(n_dom, 1)
            my_dom_batches = stripe_canonical_batches(dom_batches, ctx.rank, ctx.world_size)
            loc_dom_payloads: list[tuple[int, dict[str, Any]]] = []

            for cb in my_dom_batches:
                d_idx = int(cb.indices[0])
                dom = usable_domains[d_idx]
                seq_str = str(dom["sequence"]).strip().upper()
                seq_u8 = encode_aa_sequence(seq_str)
                ln = int(seq_u8.shape[0])
                cb_xyz = np.asarray(dom["cb_coords"], dtype=np.float32)[:ln]
                cb_mask = np.asarray(dom["cb_mask"], dtype=bool)[:ln]

                tgt_t = torch.from_numpy(seq_u8.astype(np.int64)).unsqueeze(0).to(device=device)
                val_t = torch.ones((1, ln), dtype=torch.bool, device=device)

                # Strictly Pure-Sequence Mode (B_ext = 0)
                with ac_ctx:
                    out_pure = raw_model(
                        tgt_t,
                        val_t,
                        coords_xyz=None,
                        coords_ncaco=None,
                        struct_mask=None,
                        local_geom=None,
                        z1_ids=None,
                        homolog_ids=None,
                        homolog_valid=None,
                        record_depth_taps=True,
                    )
                tap_map = {nm: t[0].detach().float().cpu().numpy() for nm, t in out_pure.depth_taps}
                h_fin = out_pure.h_final[0].detach().float().cpu().numpy()
                taps_4 = np.stack(
                    [
                        tap_map.get("stem", h_fin),
                        tap_map.get("loop1", h_fin),
                        tap_map.get("loop2", h_fin),
                        tap_map.get("final", h_fin),
                    ],
                    axis=0,
                ).astype(np.float16)

                dmat = np.linalg.norm(cb_xyz[:, None, :] - cb_xyz[None, :, :], axis=-1)
                ii_d, jj_d = np.indices((ln, ln))
                true_cmap = (dmat < 8.0) & (np.abs(ii_d - jj_d) >= 24) & cb_mask[:, None] & cb_mask[None, :]
                bur_true = compute_backbone_geom_features(cb_xyz, cb_mask)[:, 14].astype(np.float32)

                dom_payload: dict[str, Any] = {
                    "taps_4": taps_4,
                    "h_final": h_fin.astype(np.float32),
                    "bur_true": bur_true,
                    "cb_mask": cb_mask,
                    "true_cmap": true_cmap,
                }
                if d_idx < jac_cap:
                    jac_mat = compute_categorical_jacobian_apc_matrix(
                        raw_model,
                        seq_u8,
                        valid_res=cb_mask,
                        mode=jacobian_mode,
                        batch_size=jacobian_batch_size,
                        precision=precision,
                    )
                    dom_payload["jac_metrics"] = _compute_domain_contact_metrics_with_l2(
                        jac_mat,
                        true_cmap,
                        valid_res=cb_mask,
                        min_sep=24,
                    )
                loc_dom_payloads.append((d_idx, dom_payload))

            g_doms = [rec for _, rec in gather_indexed_objects(loc_dom_payloads)]

            # Aggregate unsupervised Categorical Jacobian + APC contact metrics
            jac_recs = [r["jac_metrics"] for r in g_doms if "jac_metrics" in r]
            if jac_recs:
                jac_auroc = float(np.mean([m["auroc"] for m in jac_recs]))
                jac_p_at_l5 = float(np.mean([m["p_at_l5"] for m in jac_recs]))
                jac_p_at_l2 = float(np.mean([m["p_at_l2"] for m in jac_recs]))
                jac_p_at_l = float(np.mean([m["p_at_l"] for m in jac_recs]))

            # Leak-free fold-disjoint frozen linear burial & long-range contact probes (when >= 2 domains)
            if len(g_doms) >= 2:
                tr_idxs, te_idxs = _partition_domains_fold_disjoint(usable_domains)
                tr_doms = [g_doms[i] for i in tr_idxs]
                te_doms = [g_doms[i] for i in te_idxs]

                # (a) Leak-free Ridge burial R^2 across depth taps & final layer
                tap_names = ("stem", "loop1", "loop2", "final")
                for t_i, t_nm in enumerate(tap_names):
                    x_tr_b = np.concatenate(
                        [r["taps_4"][t_i][r["cb_mask"]].astype(np.float64) for r in tr_doms if bool(r["cb_mask"].any())],
                        axis=0,
                    )
                    y_tr_b = np.concatenate(
                        [r["bur_true"][r["cb_mask"]].astype(np.float64) for r in tr_doms if bool(r["cb_mask"].any())],
                        axis=0,
                    )
                    x_te_b = np.concatenate(
                        [r["taps_4"][t_i][r["cb_mask"]].astype(np.float64) for r in te_doms if bool(r["cb_mask"].any())],
                        axis=0,
                    )
                    y_te_b = np.concatenate(
                        [r["bur_true"][r["cb_mask"]].astype(np.float64) for r in te_doms if bool(r["cb_mask"].any())],
                        axis=0,
                    )
                    if x_tr_b.shape[0] >= 2 and x_te_b.shape[0] >= 2:
                        w_b, _, _, b_b = _fit_contact_ridge_weights(x_tr_b, y_tr_b, l2_reg=25.0)
                        pred_b = x_te_b @ w_b + b_b
                        ss_r = float(np.sum((y_te_b - pred_b) ** 2))
                        ss_t = float(np.sum((y_te_b - y_te_b.mean()) ** 2)) + 1.0e-12
                        burial_by_tap[t_nm] = float(1.0 - ss_r / ss_t)
                frozen_burial_r2 = float(burial_by_tap["final"])

                # (b) Leak-free frozen final-layer long-range (|i - j| >= 24, C_beta < 8 A) contact Ridge probe
                rng_pr = np.random.Generator(np.random.PCG64([int(eval_seed), 0xC047AC70]))
                d_dim = int(g_doms[0]["h_final"].shape[-1])
                xc_chunks: list[np.ndarray] = []
                yc_chunks: list[np.ndarray] = []
                cap_pairs = max(32, int(max_probe_pairs_per_train_domain))
                for r in tr_doms:
                    hf = r["h_final"].astype(np.float64)
                    cm = r["true_cmap"]
                    vm = r["cb_mask"]
                    ln_d = int(hf.shape[0])
                    ii_u, jj_u = np.triu_indices(ln_d, k=24)
                    ok_u = vm[ii_u] & vm[jj_u]
                    ii_u, jj_u = ii_u[ok_u], jj_u[ok_u]
                    if ii_u.size == 0:
                        continue
                    y_u = cm[ii_u, jj_u].astype(np.float64)
                    pos_p = np.flatnonzero(y_u > 0.5)
                    neg_p = np.flatnonzero(y_u <= 0.5)
                    if pos_p.size > cap_pairs // 2:
                        pos_p = rng_pr.choice(pos_p, size=cap_pairs // 2, replace=False)
                    n_neg_take = min(int(neg_p.size), max(cap_pairs // 2, cap_pairs - int(pos_p.size)))
                    if n_neg_take > 0 and neg_p.size > n_neg_take:
                        neg_p = rng_pr.choice(neg_p, size=n_neg_take, replace=False)
                    sel_p = np.concatenate([pos_p, neg_p], axis=0)
                    if sel_p.size == 0:
                        continue
                    hi = hf[ii_u[sel_p]]
                    hj = hf[jj_u[sel_p]]
                    xc_chunks.append(np.concatenate([hi * hj, np.abs(hi - hj)], axis=-1))
                    yc_chunks.append(y_u[sel_p])

                if xc_chunks:
                    xc_tr = np.concatenate(xc_chunks, axis=0)
                    yc_tr = np.concatenate(yc_chunks, axis=0)
                    w_eff, _, _, b_eff = _fit_contact_ridge_weights(xc_tr, yc_tr, l2_reg=50.0)
                    w_prod = w_eff[:d_dim]
                    w_diff = w_eff[d_dim:]

                    lr_aurocs: list[float] = []
                    lr_p_l5s: list[float] = []
                    lr_p_ls: list[float] = []
                    for r in te_doms:
                        hf = r["h_final"].astype(np.float64)
                        ln_d = int(hf.shape[0])
                        ii_u, jj_u = np.triu_indices(ln_d, k=24)
                        if ii_u.size == 0:
                            continue
                        prod_mat = (hf * w_prod[None, :]) @ hf.T + b_eff
                        diff_sc = np.abs(hf[ii_u] - hf[jj_u]) @ w_diff
                        score_mat = prod_mat.copy()
                        score_mat[ii_u, jj_u] = prod_mat[ii_u, jj_u] + diff_sc
                        auc_c, pl_c, pl5_c = _compute_full_domain_contact_p_at_l(
                            score_mat,
                            r["true_cmap"],
                            valid_res=r["cb_mask"],
                            min_sep=24,
                        )
                        lr_aurocs.append(auc_c)
                        lr_p_l5s.append(pl5_c)
                        lr_p_ls.append(pl_c)
                    if lr_aurocs:
                        frozen_contact_auroc = float(np.mean(lr_aurocs))
                        frozen_contact_p_at_l5 = float(np.mean(lr_p_l5s))
                        frozen_contact_p_at_l = float(np.mean(lr_p_ls))
    finally:
        if was_training:
            raw_model.train()

    peak_burial = max(burial_by_tap.values())
    out_metrics: dict[str, Any] = {
        "realized_tokens_seen": int(realized_tokens_seen),
        "B_ext": 0.0,
        "pure_sequence_eval_mode": True,
        "L_T": l_t_raw,
        "H_t": l_t_raw,
        "L_H": l_h_raw,
        "H_h": l_h_raw,
        "H_h_cal": h_h_cal,
        "L_F": l_f_raw,
        "H_f": l_f_raw,
        "H_f_cal": h_f_cal,
        "optimal_temperature": t_opt_f,
        "Delta_cal": delta_cal,
        "guardrail_violated": bool(delta_cal > ONLINE_DELTA_CAL_GUARDRAIL),
        "delta_h_shared": delta_h_shared,
        "delta_h_shared_cal": delta_h_shared_cal,
        "delta_h_family": delta_h_family,
        "delta_h_family_raw": delta_h_family_raw,
        "delta_h_reuse": delta_h_reuse,
        "delta_h_individual": delta_h_individual,
        "frozen_linear_burial_r2": frozen_burial_r2,
        "burial_r2_by_tap": burial_by_tap,
        "peak_burial_r2": float(peak_burial),
        "final_burial_r2": frozen_burial_r2,
        "erasure_drop": float(max(0.0, peak_burial - frozen_burial_r2)),
        "frozen_linear_contact_auroc": frozen_contact_auroc,
        "frozen_linear_contact_p_at_l5": frozen_contact_p_at_l5,
        "frozen_linear_contact_p_at_l": frozen_contact_p_at_l,
        "jacobian_contact_auroc": jac_auroc,
        "jacobian_contact_p_at_l5": jac_p_at_l5,
        "jacobian_contact_p_at_l2": jac_p_at_l2,
        "jacobian_contact_p_at_l": jac_p_at_l,
        "jacobian_mode": jacobian_mode,
        "n_unseen_fold_3d_domains_evaluated": len(usable_domains),
        "eval_wall_sec": round(time.perf_counter() - t0, 3),
    }
    return out_metrics


evaluate_exp3_arm = evaluate_structure_diversity_arm


@torch.no_grad()
def evaluate_structure_diversity_arm_checkpoint(
    checkpoint_path: Path | str,
    *,
    eval_bundle_dir: Path | str,
    output_json: Path | str | None = None,
    eval_arm_id: str = "M2000",
    arch_family: str = "isd_champion_moe_attnres_se3",
    scale_tier: str | int = "150m",
    max_seq_len: int = 1024,
    eval_batch_size: int = 32,
    jacobian_batch_size: int = 64,
    jacobian_mode: str = "masked",
    max_jacobian_domains: int | None = None,
    precision: str = "bf16",
    device: torch.device | str = "cpu",
    eval_seed: int = 20261209,
) -> dict[str, Any]:
    """Load a saved `.pt` checkpoint and evaluate strictly in pure-sequence mode (`B_ext = 0`)."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model_spec"), dict):
        mspec = ArenaModelSpec.from_dict(ckpt["model_spec"])
    elif isinstance(ckpt, dict) and isinstance(ckpt.get("run_spec"), dict) and isinstance(ckpt["run_spec"].get("model_spec"), dict):
        mspec = ArenaModelSpec.from_dict(ckpt["run_spec"]["model_spec"])
    else:
        mspec = resolve_structure_diversity_backbone_spec(
            arch_family=arch_family,
            scale_tier=scale_tier,
            max_seq_len=int(max_seq_len),
        )
    dev = torch.device(device)
    model = PanModalArenaModel(mspec).to(device=dev)
    state_dict = ckpt["model_state_dict"] if (isinstance(ckpt, dict) and "model_state_dict" in ckpt) else ckpt
    model.load_state_dict(state_dict)
    tok_seen = int(ckpt.get("realized_tokens_seen", 0)) if isinstance(ckpt, dict) else 0
    bundle = Stage2Bundle(Path(eval_bundle_dir))
    res = evaluate_structure_diversity_arm(
        model,
        bundle=bundle,
        eval_arm_id=eval_arm_id,
        realized_tokens_seen=tok_seen,
        batch_size=int(eval_batch_size),
        jacobian_batch_size=int(jacobian_batch_size),
        jacobian_mode=str(jacobian_mode),
        max_jacobian_domains=max_jacobian_domains,
        precision=str(precision),
        eval_seed=int(eval_seed),
    )
    if output_json is not None:
        write_canonical_infosd_json_with_sha256(output_json, res)
    return res


# --------------------------------------------------------------------------- #
# 4. Token-Efficiency Crossover Trajectory & Multi-Arm Hypothesis Summary
# --------------------------------------------------------------------------- #


def interpolate_tokens_to_reach_thresholds(
    arm_milestones: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    reference_arm_id: str = ARM_PURE_SEQ_0STRUCT_ID,
    metric_key: str = "delta_h_shared_cal",
    threshold_fractions: Sequence[float] = DEFAULT_CROSSOVER_FRACTIONS,
    delta_cal_max: float = ONLINE_DELTA_CAL_GUARDRAIL,
) -> dict[str, Any]:
    """Interpolate realized non-padding training tokens required by each arm to reach matched milestone thresholds."""
    resolved_ref = reference_arm_id
    if resolved_ref not in arm_milestones:
        try:
            canon_ref = canonicalize_structure_arm_id(reference_arm_id)
            for k in arm_milestones:
                try:
                    if canonicalize_structure_arm_id(str(k)) == canon_ref:
                        resolved_ref = str(k)
                        break
                except ValueError:
                    continue
        except ValueError:
            pass
    if resolved_ref not in arm_milestones:
        raise KeyError(f"Reference arm {reference_arm_id!r} missing from arm_milestones: {tuple(arm_milestones)}")
    reference_arm_id = resolved_ref

    def _extract_curve(ms_list: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = [(0.0, 0.0)]
        valid_rows: list[tuple[float, float]] = []
        for m in ms_list:
            dcal = float(m.get("Delta_cal") or 0.0)
            if dcal > float(delta_cal_max) + 1.0e-12:
                continue
            tok = m.get("realized_tokens_seen")
            val = m.get(metric_key)
            if tok is not None and val is not None and float(tok) > 0.0 and math.isfinite(float(val)):
                valid_rows.append((float(tok), float(val)))
        valid_rows.sort(key=lambda pair: pair[0])
        for t_v, y_v in valid_rows:
            if t_v <= pts[-1][0] + 1.0e-9:
                pts[-1] = (t_v, y_v)
            else:
                pts.append((t_v, y_v))
        return pts

    curves = {arm_id: _extract_curve(ms) for arm_id, ms in arm_milestones.items()}
    ref_curve = curves[reference_arm_id]
    if len(ref_curve) < 2:
        raise ValueError(f"Reference arm {reference_arm_id!r} has zero calibrated positive-token milestones")
    ref_final_val = float(ref_curve[-1][1])

    thresholds: list[tuple[str, float, float]] = []
    for frac in threshold_fractions:
        f_val = float(frac)
        lbl = f"{int(round(f_val * 100.0))}pct"
        thresholds.append((lbl, f_val, f_val * ref_final_val))

    by_arm: dict[str, dict[str, Any]] = {}
    for arm_id, pts in curves.items():
        arm_crossings: dict[str, dict[str, Any]] = {}
        for lbl, f_val, thr_val in thresholds:
            if thr_val <= 0.0:
                arm_crossings[lbl] = {
                    "threshold_fraction": f_val,
                    "target_value": thr_val,
                    "reached": True,
                    "tokens_to_reach_threshold": 0.0,
                }
                continue
            crossed_tok: float | None = None
            for idx in range(1, len(pts)):
                t0, y0 = pts[idx - 1]
                t1, y1 = pts[idx]
                if y1 >= thr_val - 1.0e-12:
                    if y0 >= thr_val - 1.0e-12:
                        crossed_tok = t0
                    else:
                        alpha = (thr_val - y0) / max(1.0e-12, y1 - y0)
                        alpha = min(1.0, max(0.0, alpha))
                        crossed_tok = t0 + alpha * (t1 - t0)
                    break
            arm_crossings[lbl] = {
                "threshold_fraction": f_val,
                "target_value": thr_val,
                "reached": crossed_tok is not None,
                "tokens_to_reach_threshold": crossed_tok,
            }
        by_arm[arm_id] = {
            "final_realized_tokens_seen": float(pts[-1][0]),
            f"final_{metric_key}": float(pts[-1][1]),
            f"peak_{metric_key}": float(max(y for _, y in pts)),
            "milestones": arm_crossings,
        }

    # Populate speedup ratios relative to reference_arm_id where both reached threshold
    ref_cross = by_arm[reference_arm_id]["milestones"]
    for arm_id, arm_rec in by_arm.items():
        for lbl, entry in arm_rec["milestones"].items():
            ref_tok = ref_cross[lbl]["tokens_to_reach_threshold"]
            arm_tok = entry["tokens_to_reach_threshold"]
            if ref_tok is not None and arm_tok is not None and arm_tok > 0.0:
                entry["token_speedup_vs_reference"] = float(ref_tok) / float(arm_tok)
            else:
                entry["token_speedup_vs_reference"] = None

    return {
        "metric_key": metric_key,
        "reference_arm_id": reference_arm_id,
        f"reference_final_{metric_key}": ref_final_val,
        "threshold_fractions": [float(f) for f in threshold_fractions],
        "arms": by_arm,
    }


def summarize_structure_diversity_intervention(
    arm_receipts: Sequence[Mapping[str, Any]],
    *,
    threshold_fractions: Sequence[float] = DEFAULT_CROSSOVER_FRACTIONS,
) -> dict[str, Any]:
    """Aggregate pure-sequence (`B_ext = 0`) multi-endpoint trajectories and falsification tests across structure arms."""
    norm_recs: dict[str, dict[str, Any]] = {}
    for r in arm_receipts:
        raw_id = str(r["arm_id"])
        try:
            canon_id = canonicalize_structure_arm_id(raw_id)
        except ValueError:
            canon_id = raw_id
        norm_recs[canon_id] = load_infosd_json_obj(r)
    if not norm_recs:
        raise ValueError("arm_receipts must be non-empty")

    milestones_by_arm = {arm_id: list(rec.get("milestones") or []) for arm_id, rec in norm_recs.items()}
    ref_arm = (
        ARM_PURE_SEQ_0STRUCT_ID
        if ARM_PURE_SEQ_0STRUCT_ID in milestones_by_arm
        else sorted(milestones_by_arm.keys())[0]
    )
    crossover_shared = interpolate_tokens_to_reach_thresholds(
        milestones_by_arm,
        reference_arm_id=ref_arm,
        metric_key="delta_h_shared_cal",
        threshold_fractions=threshold_fractions,
    )

    final_endpoints: dict[str, dict[str, Any]] = {}
    for arm_id, rec in sorted(norm_recs.items()):
        ms = milestones_by_arm[arm_id]
        fin = dict(rec.get("final_milestone") or (ms[-1] if ms else {}))
        final_endpoints[arm_id] = {
            "arm_id": arm_id,
            "realized_tokens_seen": int(fin.get("realized_tokens_seen", 0)),
            "B_ext": 0.0,
            "delta_h_shared_cal": fin.get("delta_h_shared_cal"),
            "delta_h_family": fin.get("delta_h_family"),
            "delta_h_reuse": fin.get("delta_h_reuse"),
            "Delta_cal": fin.get("Delta_cal"),
            "guardrail_violated": bool(fin.get("guardrail_violated", False)),
            "frozen_linear_burial_r2": fin.get("frozen_linear_burial_r2"),
            "frozen_linear_contact_auroc": fin.get("frozen_linear_contact_auroc"),
            "frozen_linear_contact_p_at_l5": fin.get("frozen_linear_contact_p_at_l5"),
            "jacobian_contact_auroc": fin.get("jacobian_contact_auroc"),
            "jacobian_contact_p_at_l5": fin.get("jacobian_contact_p_at_l5"),
            "jacobian_contact_p_at_l2": fin.get("jacobian_contact_p_at_l2"),
        }

    def _pair_diff(hi_id: str, lo_id: str) -> dict[str, float | None] | None:
        if hi_id not in final_endpoints or lo_id not in final_endpoints:
            return None
        hi = final_endpoints[hi_id]
        lo = final_endpoints[lo_id]
        keys = (
            "delta_h_shared_cal",
            "delta_h_family",
            "delta_h_reuse",
            "frozen_linear_burial_r2",
            "frozen_linear_contact_p_at_l5",
            "jacobian_contact_p_at_l5",
        )
        return {
            f"diff_{k}": (
                float(hi[k]) - float(lo[k])
                if (hi.get(k) is not None and lo.get(k) is not None)
                else None
            )
            for k in keys
        }

    return {
        "schema": STRUCTURE_DIVERSITY_SUMMARY_SCHEMA,
        "created_utc": _now_utc(),
        "accounting_unit": "realized_non_pad_tokens",
        "pure_sequence_eval_b_ext": 0.0,
        "n_arms_summarized": len(final_endpoints),
        "final_pure_sequence_endpoints": final_endpoints,
        "token_efficiency_crossover_delta_h_shared_cal": crossover_shared,
        "controlled_contrasts": {
            "fold_diversity_300k_high_minus_low": _pair_diff(
                ARM_PAIRED_300K_HIGH_DIV_ID,
                ARM_PAIRED_300K_LOW_DIV_ID,
            ),
            "true_pairing_vs_shuffled_300k_paired_minus_shuffled": _pair_diff(
                ARM_PAIRED_300K_HIGH_DIV_ID,
                ARM_SHUFFLED_300K_HIGH_DIV_ID,
            ),
            "shuffled_3d_vs_pure_seq_shuffled_minus_pure_seq": _pair_diff(
                ARM_SHUFFLED_300K_HIGH_DIV_ID,
                ARM_PURE_SEQ_0STRUCT_ID,
            ),
            "high_diversity_scale_1m_minus_300k": _pair_diff(
                ARM_PAIRED_1M_HIGH_DIV_ID,
                ARM_PAIRED_300K_HIGH_DIV_ID,
            ),
        },
    }


summarize_exp3_intervention = summarize_structure_diversity_intervention


def load_infosd_json_obj(obj_or_path: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    """Normalize an in-memory receipt mapping or JSON file path onto canonical InfoSD keys only."""
    if isinstance(obj_or_path, (Path, str)):
        res = load_infosd_json(obj_or_path, include_legacy_aliases=False)
    else:
        res = stamp_infosd_primary_keys(obj_or_path, keep_compat_aliases=False)
    if not isinstance(res, dict):
        raise TypeError(f"Expected JSON object mapping, got {type(res)!r}")
    return res


# --------------------------------------------------------------------------- #
# 5. Controlled Realized-Token Arm Trainer (`run_structure_diversity_arm`)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StructureDiversityArmTrainConfig:
    """Controlled training configuration for one structural diversity intervention arm."""

    arm_id: str
    model_spec: ArenaModelSpec
    total_realized_tokens: int = 1_400_000_000
    milestone_every_realized_tokens: int = 100_000_000
    target_global_real_tokens: int = 131_072
    micro_batch_size: int = 8
    use_sequence_packing: bool = True
    pack_max_tokens: int = 2048
    struct_batch_ratio: float = 0.25
    struct_dropout_prob: float = 0.50
    aux_geom_enabled: bool = True
    objective: str = "mlm_15"
    optimizer: str = "muon"
    muon_lr: float = 0.02
    weight_decay: float = 0.01
    warmup_fraction: float = 0.02
    cooldown_fraction: float = 0.20
    min_lr_ratio: float = 0.05
    precision: str = "bf16"
    eval_batch_size: int = 32
    jacobian_batch_size: int = 64
    jacobian_mode: str = "masked"
    max_jacobian_domains: int | None = None
    checkpoint_every_steps: int = 500
    seed: int = 20261209
    extra_tags: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        canon_arm = canonicalize_structure_arm_id(self.arm_id)
        object.__setattr__(self, "arm_id", canon_arm)
        if int(self.total_realized_tokens) <= 0:
            raise ValueError(f"total_realized_tokens must be > 0, got {self.total_realized_tokens}")
        if int(self.milestone_every_realized_tokens) <= 0:
            raise ValueError("milestone_every_realized_tokens must be > 0")
        if int(self.target_global_real_tokens) <= 0:
            raise ValueError("target_global_real_tokens must be > 0")
        if self.arm_id == ARM_PURE_SEQ_0STRUCT_ID:
            object.__setattr__(self, "struct_batch_ratio", 0.0)
            object.__setattr__(self, "struct_dropout_prob", 0.0)
            object.__setattr__(self, "aux_geom_enabled", False)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "arm_id": self.arm_id,
            "model_spec": self.model_spec.to_dict(),
            "total_realized_tokens": int(self.total_realized_tokens),
            "milestone_every_realized_tokens": int(self.milestone_every_realized_tokens),
            "target_global_real_tokens": int(self.target_global_real_tokens),
            "micro_batch_size": int(self.micro_batch_size),
            "use_sequence_packing": bool(self.use_sequence_packing),
            "pack_max_tokens": int(self.pack_max_tokens),
            "struct_batch_ratio": float(self.struct_batch_ratio),
            "struct_dropout_prob": float(self.struct_dropout_prob),
            "aux_geom_enabled": bool(self.aux_geom_enabled),
            "objective": self.objective,
            "optimizer": self.optimizer,
            "muon_lr": float(self.muon_lr),
            "weight_decay": float(self.weight_decay),
            "warmup_fraction": float(self.warmup_fraction),
            "cooldown_fraction": float(self.cooldown_fraction),
            "min_lr_ratio": float(self.min_lr_ratio),
            "precision": self.precision,
            "eval_batch_size": int(self.eval_batch_size),
            "jacobian_batch_size": int(self.jacobian_batch_size),
            "jacobian_mode": self.jacobian_mode,
            "max_jacobian_domains": (
                None if self.max_jacobian_domains is None else int(self.max_jacobian_domains)
            ),
            "checkpoint_every_steps": int(self.checkpoint_every_steps),
            "seed": int(self.seed),
            "extra_tags": dict(self.extra_tags),
        }
        assert_no_forbidden_infra_strings(payload, label="StructureDiversityArmTrainConfig")
        return payload


Exp3ArmTrainConfig = StructureDiversityArmTrainConfig


def _sample_explicit_struct_dropout_mask(
    valid_mask: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None,
    struct_dropout_prob: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample explicit per-document/per-chain structure keep mask (`P(drop all 3D) == struct_dropout_prob`)."""
    bsz, seq_len = valid_mask.shape
    dev = valid_mask.device
    p_drop = float(struct_dropout_prob)
    if p_drop >= 1.0:
        return torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
    if doc_ids is not None:
        n_docs = int(doc_ids.max().item()) + 1 if bool((doc_ids >= 0).any().item()) else 0
        if n_docs <= 0:
            return torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
        u_d = torch.rand((n_docs,), device=dev, generator=generator)
        keep_full = (u_d >= p_drop) & (u_d < p_drop + 0.40 * (1.0 - p_drop))
        keep_part = u_d >= (p_drop + 0.40 * (1.0 - p_drop))
        part_rate = 0.25 + 0.60 * torch.rand((n_docs,), device=dev, generator=generator)
        d_c = doc_ids.clamp(min=0)
        d_ok = doc_ids >= 0
        part_tok = torch.rand((bsz, seq_len), device=dev, generator=generator) < part_rate[d_c]
        return d_ok & (keep_full[d_c] | (keep_part[d_c] & part_tok))

    u_b = torch.rand((bsz, 1), device=dev, generator=generator)
    keep_full_b = (u_b >= p_drop) & (u_b < p_drop + 0.40 * (1.0 - p_drop))
    keep_part_b = u_b >= (p_drop + 0.40 * (1.0 - p_drop))
    part_rate_b = 0.25 + 0.60 * torch.rand((bsz, 1), device=dev, generator=generator)
    part_tok_b = torch.rand((bsz, seq_len), device=dev, generator=generator) < part_rate_b
    return valid_mask.to(dtype=torch.bool) & (keep_full_b | (keep_part_b & part_tok_b))


def compute_structure_diversity_arm_step_loss(
    model: nn.Module,
    batch: Mapping[str, Any],
    *,
    aux_geom_enabled: bool,
    struct_dropout_prob: float,
    lr_scale: float,
    in_cooldown: bool,
    precision: str,
    generator: torch.Generator,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute MLM-15% + controlled SE(3)/aux_geom step loss for a structure-diversity intervention arm."""
    raw = unwrap_arena_model(model)
    spec = raw.spec
    targets_aa = batch["targets_aa"]
    valid_mask = batch["valid_mask"]
    dev = targets_aa.device
    doc_ids = batch.get("doc_ids")
    pos_ids = batch.get("pos_ids")
    doc_spans = batch.get("doc_spans")

    eff_doc_ids = doc_ids.to(device=dev, dtype=torch.long) if doc_ids is not None else None
    v_mask = (valid_mask.to(dtype=torch.bool) & (eff_doc_ids >= 0)) if eff_doc_ids is not None else valid_mask.to(dtype=torch.bool)
    eff_spans = (
        [(int(b_r), int(s0), int(s1)) for (b_r, s0, s1) in doc_spans]
        if doc_spans is not None
        else (extract_doc_spans_from_doc_ids(eff_doc_ids) if eff_doc_ids is not None else None)
    )

    inp_aa, seq_loss_mask, _ = sample_masked_sequence_batch(
        targets_aa,
        v_mask,
        phase="mlm_15",
        generator=generator,
        doc_ids=eff_doc_ids,
    )

    if aux_geom_enabled and batch.get("coords_ncaco") is not None:
        coords_ncaco = batch["coords_ncaco"]
        coords_xyz = batch.get("coords_xyz")
        struct_mask = _sample_explicit_struct_dropout_mask(
            v_mask,
            doc_ids=eff_doc_ids,
            struct_dropout_prob=struct_dropout_prob,
            generator=generator,
        )
    else:
        coords_ncaco = None
        coords_xyz = None
        struct_mask = None

    ac_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (precision == "bf16" and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    fwd_kwargs: dict[str, Any] = {}
    if eff_doc_ids is not None or pos_ids is not None or eff_spans is not None:
        fwd_kwargs = {"doc_ids": eff_doc_ids, "pos_ids": pos_ids, "doc_spans": eff_spans}

    with ac_ctx:
        out = model(
            inp_aa,
            v_mask,
            coords_xyz=coords_xyz,
            coords_ncaco=coords_ncaco,
            struct_mask=struct_mask,
            homolog_ids=None,
            homolog_valid=None,
            **fwd_kwargs,
        )

    amp_dev = "cuda" if dev.type == "cuda" else "cpu"
    with torch.amp.autocast(amp_dev, enabled=False):
        loss_seq = F.cross_entropy(
            out.aa_logits[seq_loss_mask].float(),
            targets_aa[seq_loss_mask],
            reduction="mean",
        )
        total_loss = loss_seq
        loss_moe = 0.0
        if out.moe_aux_loss is not None:
            total_loss = total_loss + out.moe_aux_loss.float()
            loss_moe = float(out.moe_aux_loss.detach().item())

        c_val = 0.0
        b_val = 0.0
        bf_val = 0.0
        if (
            aux_geom_enabled
            and coords_ncaco is not None
            and raw.aux_head is not None
            and out.has_gt_3d is not None
            and out.active_3d_input is not None
        ):
            ca_for_targets = coords_ncaco[:, :, 1, :]
            if eff_spans is not None:
                aux_h_mid, aux_h_final, aux_ca, aux_has_gt_3d, aux_act_3d = _extract_packed_3d_document_tensors(
                    eff_spans,
                    h_final=out.h_final,
                    h_mid=out.h_mid,
                    ca_coords=ca_for_targets,
                    has_gt_3d=out.has_gt_3d,
                    active_3d_input=out.active_3d_input,
                )
            else:
                aux_h_mid = out.h_mid
                aux_h_final = out.h_final
                aux_ca = ca_for_targets
                aux_has_gt_3d = out.has_gt_3d
                aux_act_3d = out.active_3d_input

            if (
                aux_ca is not None
                and aux_h_final is not None
                and aux_has_gt_3d is not None
                and aux_act_3d is None
            ):
                pass
            elif (
                aux_ca is not None
                and aux_h_final is not None
                and aux_has_gt_3d is not None
                and aux_act_3d is not None
            ):
                aux_scale = (float(lr_scale) ** 2) if (in_cooldown and float(lr_scale) < 0.999) else 1.0
                if aux_h_mid is not None and raw.final_burial_head is not None:
                    c_loss, b_loss, bf_loss, aux_m = raw.aux_head.compute_bifurcated_loss(
                        aux_h_mid,
                        aux_h_final,
                        raw.final_burial_head,
                        aux_ca,
                        aux_has_gt_3d,
                        supervise_res_mask=(~aux_act_3d),
                        long_range_emphasis=True,
                    )
                else:
                    c_loss, b_loss, aux_m = raw.aux_head.compute_loss(
                        aux_h_final,
                        aux_ca,
                        aux_has_gt_3d,
                        supervise_res_mask=(~aux_act_3d),
                        long_range_emphasis=True,
                    )
                    bf_loss = total_loss * 0.0
                total_loss = (
                    total_loss
                    + (float(spec.lambda_contact) * aux_scale) * c_loss
                    + (float(spec.lambda_burial) * aux_scale) * b_loss
                    + float(spec.lambda_final_burial) * bf_loss
                )
                c_val = float(aux_m["contact_bce"])
                b_val = float(aux_m["burial_l1"])
                bf_val = float(aux_m.get("final_burial_l1", 0.0))

    return total_loss, {
        "loss_total": float(total_loss.detach().item()),
        "loss_seq_ce": float(loss_seq.detach().item()),
        "seq_bits_per_res": float(loss_seq.detach().item() / LN2),
        "loss_moe_aux": loss_moe,
        "loss_contact": c_val,
        "loss_burial": b_val,
        "loss_final_burial": bf_val,
    }


compute_exp3_arm_step_loss = compute_structure_diversity_arm_step_loss


def run_structure_diversity_arm(
    config: StructureDiversityArmTrainConfig,
    *,
    arms_dir: Path | str,
    output_dir: Path | str,
    eval_bundle_dir: Path | str | None = None,
    eval_arm_id: str | None = None,
    ctx: DistributedContext | None = None,
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Train one structural diversity intervention arm strictly by realized non-padding tokens."""
    eff_ctx = ctx if ctx is not None else setup_distributed()
    device = eff_ctx.device
    arms_root = Path(arms_dir).resolve()
    out_root = Path(output_dir).resolve()
    runs_dir = out_root / "runs"
    ckpt_dir = out_root / "checkpoints" / config.arm_id
    if eff_ctx.rank == 0:
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    _, manifest_doc = load_structure_diversity_arms_manifest(arms_root)
    arm_meta = lookup_structure_arm_manifest_entry(manifest_doc, config.arm_id)
    idx_path = arms_root / str(arm_meta["index_relpath"])

    resolved_eval_dir = (
        Path(eval_bundle_dir).resolve()
        if eval_bundle_dir is not None
        else (arms_root / str(manifest_doc["eval_bundle_dir_relpath"])).resolve()
    )
    eff_eval_arm_id = eval_arm_id or str(manifest_doc.get("eval_arm_id", "M2000"))
    bundle = Stage2Bundle(resolved_eval_dir)

    dataset = IndexedPanModalDataset.from_index_file(idx_path, megacorpus_root=arms_root)
    sampler = StratifiedPanModalMegacorpusSampler(
        dataset,
        target_global_real_tokens=config.target_global_real_tokens,
        max_seq_len=config.model_spec.max_seq_len,
        p_3d_batch_ratio=config.struct_batch_ratio,
        num_replicas=eff_ctx.world_size,
        rank=eff_ctx.rank,
        seed=config.seed,
    )

    torch.manual_seed(int(config.seed))
    model = PanModalArenaModel(config.model_spec).to(device=device)
    param_counts = count_arena_parameters(model)
    peak_lr = float(config.model_spec.base_lr)
    opt, opt_summary = build_arena_optimizer(
        model,
        optimizer_name=config.optimizer,
        peak_lr=peak_lr,
        muon_lr=float(config.muon_lr),
        weight_decay=float(config.weight_decay),
        device=device,
    )

    warmup_tokens = int(round(float(config.warmup_fraction) * float(config.total_realized_tokens)))
    cooldown_tokens = int(round(float(config.cooldown_fraction) * float(config.total_realized_tokens)))
    latest_ckpt_p = ckpt_dir / "ckpt_latest.pt"

    global_step = 0
    realized_tokens_seen = 0
    sampler_epoch = 0
    next_milestone_tokens = int(config.milestone_every_realized_tokens)
    milestones: list[dict[str, Any]] = []

    if latest_ckpt_p.is_file():
        ckpt = torch.load(latest_ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        opt.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt["global_step"])
        realized_tokens_seen = int(ckpt["realized_tokens_seen"])
        sampler_epoch = int(ckpt.get("sampler_epoch", 0))
        milestones = list(ckpt.get("milestones") or [])
        next_milestone_tokens = (
            (realized_tokens_seen // int(config.milestone_every_realized_tokens)) + 1
        ) * int(config.milestone_every_realized_tokens)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(config.seed) + 1009 * (eff_ctx.rank + 1) + global_step)

    sampler.set_epoch(sampler_epoch)
    batch_iter = iter(sampler)
    steps_this_call = 0
    last_step_metrics: dict[str, float] = {}

    while realized_tokens_seen < int(config.total_realized_tokens):
        if stop_after_steps is not None and steps_this_call >= int(stop_after_steps):
            break
        try:
            rank_item_ids = next(batch_iter)
        except StopIteration:
            sampler_epoch += 1
            sampler.set_epoch(sampler_epoch)
            batch_iter = iter(sampler)
            rank_item_ids = next(batch_iter)

        global_step += 1
        steps_this_call += 1
        lr_mult, in_cd = compute_wsd_token_lr_multiplier(
            realized_tokens_seen,
            total_tokens=config.total_realized_tokens,
            warmup_tokens=warmup_tokens,
            cooldown_tokens=cooldown_tokens,
            min_lr_ratio=config.min_lr_ratio,
        )
        set_optimizer_lr(opt, lr_mult * peak_lr, peak_lr=peak_lr)
        opt.zero_grad(set_to_none=True)

        # Split rank_item_ids across micro-batches for bounded memory
        mb_sz = max(1, int(config.micro_batch_size))
        sub_slices = [rank_item_ids[s : s + mb_sz] for s in range(0, len(rank_item_ids), mb_sz)]
        n_acc = max(1, len(sub_slices))
        local_real_tokens = 0

        for sub_ids in sub_slices:
            if config.use_sequence_packing:
                batch = dataset.collate_packed_batch(
                    sub_ids,
                    pack_max_tokens=config.pack_max_tokens,
                    max_seq_len=config.model_spec.max_seq_len,
                    align_multiple=16,
                    device=device,
                )
            else:
                batch = dataset.collate_batch(
                    sub_ids,
                    max_len=config.model_spec.max_seq_len,
                    device=device,
                )
            local_real_tokens += int(batch["valid_mask"].sum().item())
            loss, step_m = compute_structure_diversity_arm_step_loss(
                model,
                batch,
                aux_geom_enabled=config.aux_geom_enabled,
                struct_dropout_prob=config.struct_dropout_prob,
                lr_scale=lr_mult,
                in_cooldown=in_cd,
                precision=config.precision,
                generator=gen,
            )
            (loss / float(n_acc)).backward()
            last_step_metrics = step_m

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        step_real_tokens = int(round(float(all_reduce_sum_f64([float(local_real_tokens)], device=device)[0])))
        realized_tokens_seen += step_real_tokens

        is_final = realized_tokens_seen >= int(config.total_realized_tokens)
        if realized_tokens_seen >= next_milestone_tokens or is_final:
            ev = evaluate_structure_diversity_arm(
                model,
                bundle=bundle,
                eval_arm_id=eff_eval_arm_id,
                realized_tokens_seen=realized_tokens_seen,
                batch_size=config.eval_batch_size,
                jacobian_batch_size=config.jacobian_batch_size,
                jacobian_mode=config.jacobian_mode,
                max_jacobian_domains=config.max_jacobian_domains,
                precision=config.precision,
                eval_seed=config.seed,
            )
            ev["global_step"] = global_step
            ev["lr_multiplier"] = float(lr_mult)
            ev["train_step_metrics"] = dict(last_step_metrics)
            milestones.append(ev)
            while next_milestone_tokens <= realized_tokens_seen:
                next_milestone_tokens += int(config.milestone_every_realized_tokens)

        if eff_ctx.rank == 0 and (global_step % max(1, int(config.checkpoint_every_steps)) == 0 or is_final):
            atomic_torch_save_streaming_sha256(
                latest_ckpt_p,
                {
                    "schema": STRUCTURE_DIVERSITY_CHECKPOINT_SCHEMA,
                    "arm_id": config.arm_id,
                    "global_step": global_step,
                    "realized_tokens_seen": realized_tokens_seen,
                    "sampler_epoch": sampler_epoch,
                    "milestones": milestones,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                },
            )

    status = "complete" if realized_tokens_seen >= int(config.total_realized_tokens) else "partial"
    max_dcal = max((float(m.get("Delta_cal") or 0.0) for m in milestones), default=0.0)
    prov = collect_runtime_provenance(config.to_dict())
    receipt = {
        "schema": STRUCTURE_DIVERSITY_ARM_RECEIPT_SCHEMA,
        "created_utc": _now_utc(),
        "status": status,
        "arm_id": config.arm_id,
        "git_commit": prov["git_commit"],
        "config_sha256": prov["config_sha256"],
        "provenance": prov,
        "run_spec": config.to_dict(),
        "arm_corpus_metadata": dict(arm_meta),
        "parameter_counts": param_counts,
        "optimizer_summary": opt_summary,
        "realized_tokens_seen": realized_tokens_seen,
        "final_global_step": global_step,
        "online_guardrail": {
            "guardrail_threshold": ONLINE_DELTA_CAL_GUARDRAIL,
            "max_delta_cal_observed": max_dcal,
            "guardrail_violated": bool(max_dcal > ONLINE_DELTA_CAL_GUARDRAIL),
        },
        "milestones": milestones,
        "final_milestone": milestones[-1] if milestones else None,
    }
    if eff_ctx.rank == 0:
        write_canonical_infosd_json_with_sha256(runs_dir / f"{config.arm_id}.json", receipt)
    return receipt


run_structure_diversity_arm_training = run_structure_diversity_arm
run_exp3_arm_training = run_structure_diversity_arm


__all__ = [
    "ACCEPTED_STRUCTURE_DIVERSITY_MANIFEST_SCHEMAS",
    "ACCEPTED_STRUCTURE_DIVERSITY_RECEIPT_SCHEMAS",
    "ARM_A_ID",
    "ARM_B_ID",
    "ARM_C_ID",
    "ARM_D_ID",
    "ARM_E_ID",
    "ARM_PAIRED_1M_HIGH_DIV_ID",
    "ARM_PAIRED_300K_HIGH_DIV_ID",
    "ARM_PAIRED_300K_LOW_DIV_ID",
    "ARM_PURE_SEQ_0STRUCT_ID",
    "ARM_SHUFFLED_300K_HIGH_DIV_ID",
    "DEFAULT_CROSSOVER_FRACTIONS",
    "DEFAULT_STRUCTURE_DIVERSITY_SUMMARY_FILENAME",
    "EXP3_ARMS_MANIFEST_SCHEMA",
    "EXP3_ARM_IDS",
    "EXP3_ARM_RUN_RECEIPT_SCHEMA",
    "EXP3_CHECKPOINT_SCHEMA",
    "EXP3_SUMMARY_SCHEMA",
    "Exp3ArmTrainConfig",
    "LEGACY_EXP3_ARMS_MANIFEST_FILENAME",
    "LEGACY_EXP3_ARMS_MANIFEST_SCHEMA",
    "LEGACY_EXP3_ARM_RUN_RECEIPT_SCHEMA",
    "LEGACY_EXP3_CHECKPOINT_SCHEMA",
    "LEGACY_EXP3_SUMMARY_SCHEMA",
    "STRUCTURE_DIVERSITY_ARMS_MANIFEST_FILENAME",
    "STRUCTURE_DIVERSITY_ARMS_MANIFEST_SCHEMA",
    "STRUCTURE_DIVERSITY_ARM_IDS",
    "STRUCTURE_DIVERSITY_ARM_RECEIPT_SCHEMA",
    "STRUCTURE_DIVERSITY_CHECKPOINT_SCHEMA",
    "STRUCTURE_DIVERSITY_SUMMARY_SCHEMA",
    "StructureDiversityArmTrainConfig",
    "adapt_donor_ncaco_to_target_length",
    "apply_average_product_correction",
    "audit_ncaco_backbone_geometry",
    "audit_ncaco_bond_geometry",
    "build_length_matched_derangement",
    "canonicalize_structure_arm_id",
    "compute_categorical_jacobian_apc_matrix",
    "compute_exp3_arm_step_loss",
    "compute_structure_diversity_arm_step_loss",
    "evaluate_exp3_arm",
    "evaluate_structure_diversity_arm",
    "evaluate_structure_diversity_arm_checkpoint",
    "interpolate_tokens_to_reach_thresholds",
    "load_infosd_json_obj",
    "load_structure_diversity_arms_manifest",
    "lookup_structure_arm_manifest_entry",
    "prepare_exp3_arms",
    "prepare_structure_diversity_arms",
    "reconstruct_cb_from_ncaco",
    "resolve_exp3_backbone_spec",
    "resolve_structure_diversity_backbone_spec",
    "run_exp3_arm_training",
    "run_structure_diversity_arm",
    "run_structure_diversity_arm_training",
    "summarize_exp3_intervention",
    "summarize_structure_diversity_intervention",
    "write_canonical_infosd_json_with_sha256",
]
