#!/usr/bin/env python3
"""Natural M=2000 Top-3 Finalists 3-Seed Queue Builder & Independent Held-Out Split DDP Evaluator.

Modes:
  1. Generate canonical 3-seed Natural `M=2000` (`35m_iso_active`) training queue JSON (+ `.sha256`)
     compatible with `scripts/panmodal_arena/run_panmodal_arena.py --queue-json ...`:
       python scripts/panmodal_arena/eval_m2000_multiseed_independent.py \
         --build-3seed-queue-json output/arena/natural_m2000_top3_3seed_queue.json

  2. All-rank DDP evaluation across 4 strictly selection-disjoint held-out panels + 3-seed summary. Every checkpoint
     must be final; `--natural-bundle-dir` must be the bundle the finalists were trained on:
       torchrun --standalone --nproc_per_node=8 \
         scripts/panmodal_arena/eval_m2000_multiseed_independent.py \
         --eval-independent-and-summarize \
         --runs-dir output/arena/runs \
         --checkpoints-dir output/arena/checkpoints \
         --natural-bundle-dir <step2_natural_bundle> \
         --open-audit-dir results/open_model_audit/uniref50_bit_absorption/open_audit_bundle \
         --unseen-fold-panel-meta <multimodal_3d_bundle>/benchmarks/unseen_fold_contacts_meta.json \
         --cache-dir output/arena/eval_natural_m2000_3seed.cache \
         --out-json results/flagship_sizing_and_pretraining/panmodal_flagship/natural_m2000_multiseed_independent/natural_m2000_multiseed_independent_summary.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json as _raw_json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.notation import normalize_infosd_record  # noqa: E402
class _InfoSDJsonLoader:
    @staticmethod
    def loads(s, *a, **kw):
        return normalize_infosd_record(_raw_json.loads(s, *a, **kw))
    @staticmethod
    def load(fp, *a, **kw):
        return normalize_infosd_record(_raw_json.load(fp, *a, **kw))
    @staticmethod
    def dumps(obj, *a, **kw):
        return _raw_json.dumps(obj, *a, **kw)
    @staticmethod
    def dump(obj, fp, *a, **kw):
        return _raw_json.dump(obj, fp, *a, **kw)
json = _InfoSDJsonLoader()
from src.infosd.architectures.spec import AA20, AA_TO_ID, LOG2_20, VOCAB_AA, slugify_token  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.distributed_eval import (  # noqa: E402
    EvalDistContext,
    broadcast_object_from_rank0,
    cleanup_standalone_eval_dist,
    compute_distributed_temperature_calibrated_bits,
    gather_indexed_objects,
    init_standalone_eval_dist,
    lpt_partition_indices,
    maybe_autospawn_torchrun,
)
from src.infosd.multimodal.data import (  # noqa: E402
    THREEDI_ALPHABET,
    discretize_local_3di_fallback,
    encode_3di_sequence,
)
from src.infosd.panmodal_arena.evaluation import (  # noqa: E402
    _apc_cosine_contact_matrix,
    _compute_full_domain_contact_p_at_l,
    _deterministic_seq_mlm_mask,
    _eval_autocast,
    _eval_bits_at_temperature_ddp,
    _score_natural_split_ddp,
)
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    reconstruct_ncaco_from_ca_trace,
)
from src.infosd.panmodal_arena.models import (  # noqa: E402
    PanModalArenaModel,
    count_arena_parameters,
)
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ARENA_QUEUE_SCHEMA,
    ARENA_RUN_RECEIPT_SCHEMA,
    ArenaModelSpec,
    ArenaRunSpec,
    MASK_AA_ID,
    PAD_AA_ID,
    canonicalize_arena_family,
    exact_arena_param_breakdown,
    solve_arena_scale,
)
from src.infosd.panmodal_arena.training import (  # noqa: E402
    arena_receipt_total_steps,
    read_arena_checkpoint_global_step,
)
from src.infosd.provenance import (  # noqa: E402
    canonical_config_snapshot_and_sha256,
    collect_runtime_provenance,
)
from src.infosd.supply_demand.corpus import (  # noqa: E402
    atomic_write_json_with_sha256,
    load_packed_split_npz,
    seq_sha256,
    sha256_file,
    virtual_cb_from_ncaco,
)
from src.infosd.supply_demand.objectives import (  # noqa: E402
    PackedSequenceStore,
    encode_aa_sequence,
)
from src.infosd.synthetic_pool.evaluation import spearman_corr  # noqa: E402

SUMMARY_SCHEMA: str = "infosd_natural_m2000_top3_multiseed_independent_summary"
LEGACY_SUMMARY_SCHEMA: str = "s3_5_step2_m2000_top3_multiseed_independent_summary"
CHECKPOINT_EVAL_CACHE_SCHEMA: str = "infosd_natural_m2000_independent_ckpt_eval_cache"
LEGACY_CHECKPOINT_EVAL_CACHE_SCHEMA: str = "s3_5_step2_m2000_independent_ckpt_eval_cache"
ACCEPTED_CHECKPOINT_EVAL_CACHE_SCHEMAS: frozenset[str] = frozenset(
    {CHECKPOINT_EVAL_CACHE_SCHEMA, LEGACY_CHECKPOINT_EVAL_CACHE_SCHEMA}
)
DEFAULT_SUMMARY_OUT_JSON: Path = Path(
    "results/flagship_sizing_and_pretraining/panmodal_flagship/natural_m2000_multiseed_independent/"
    "natural_m2000_multiseed_independent_summary.json"
)
CANONICAL_SEED1: int = 20261207
DEFAULT_SEEDS: tuple[int, ...] = (20261207, 20261217, 20261227)
FINALIST_SCALE_TIER: str = "35m_iso_active"
# Seed of the Step-2 arena runs on which the three finalist architectures were selected.
FINALIST_SELECTION_SEED: int = CANONICAL_SEED1
MIN_UNSEEN_FOLD_PANEL_CHAINS: int = 30
# `decontamination_audit_receipt.json` source name under which the unseen-fold panel domains were DIAMOND targets.
UNSEEN_FOLD_PANEL_DECONTAM_SOURCE: str = "cath_contacts_mm"
SECONDARY_SELECTION_UF_CAVEAT: str = (
    "This panel is the Step-2 selection split eval_unseen_fold. The finalist architectures were selected on it "
    f"using seed-{FINALIST_SELECTION_SEED} runs, so it is scored only for seeds that took no part in that selection: "
    "their values carry no seed-level selection bias, but the architecture choice itself was made on this split."
)
_CATH_TOPOLOGY_RE = re.compile(r"^\d+\.\d+\.\d+$")

_AA20_ASCII_LUT = np.frombuffer(AA20.encode("ascii"), dtype=np.uint8)
_AA20_SET: frozenset[str] = frozenset(AA20)
_THREEDI_SET: frozenset[str] = frozenset(THREEDI_ALPHABET)
_SINGLE_MUT_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


@dataclass(frozen=True)
class FinalistSpec:
    """Canonical descriptor for one of the 3 Natural M=2000 `35m_iso_active` finalists."""

    arch_family: str
    arch_label: str
    base_run_id: str
    cohort: str
    legacy_base_run_ids: tuple[str, ...] = ()


NATURAL_M2000_TOP3_FINALISTS: tuple[FinalistSpec, ...] = (
    FinalistSpec(
        arch_family="isd_champion_moe_attnres_se3",
        arch_label="isd_champion_moe_attnres_se3_iso_active",
        base_run_id="nat_m2000_35m_iso_active_isd_champion_moe_attnres_se3_mlm_15",
        cohort="isd_candidate",
        legacy_base_run_ids=(
            "step2_nat_m2000_35m_iso_active_isd_champion_moe_attnres_se3_mlm_15",
            "s2_m2000_ms3_isd_champion_moe_attnres_se3",
            "s2_m2000_ms3_isd_champion_moe_attnres_se3_iso_active",
            "s2_m2000_ms3_isd_champion_moe_attnres_se3_mlm_15",
        ),
    ),
    FinalistSpec(
        arch_family="isd_champion_moe_engram_attnres_se3",
        arch_label="isd_champion_moe_engram_attnres_se3_iso_active",
        base_run_id="nat_m2000_35m_iso_active_isd_champion_moe_engram_attnres_se3_mlm_15",
        cohort="isd_candidate",
        legacy_base_run_ids=(
            "step2_nat_m2000_35m_iso_active_isd_champion_moe_engram_attnres_se3_mlm_15",
            "s2_m2000_ms3_isd_champion_moe_engram_attnres_se3",
            "s2_m2000_ms3_isd_champion_moe_engram_attnres_se3_iso_active",
            "s2_m2000_ms3_isd_champion_moe_engram_attnres_se3_mlm_15",
        ),
    ),
    FinalistSpec(
        arch_family="sota_aido_moe",
        arch_label="sota_aido_moe_iso_active",
        base_run_id="nat_m2000_35m_iso_active_sota_aido_moe_iso_active_mlm_15",
        cohort="sota_gatekeeper",
        legacy_base_run_ids=(
            "step2_nat_m2000_35m_iso_active_sota_aido_moe_iso_active_mlm_15",
            "s2_m2000_ms3_sota_aido_moe",
            "s2_m2000_ms3_sota_aido_moe_iso_active",
            "s2_m2000_ms3_sota_aido_moe_iso_active_mlm_15",
        ),
    ),
)

STEP2_M2000_TOP3_FINALISTS: tuple[FinalistSpec, ...] = NATURAL_M2000_TOP3_FINALISTS
FINALIST_BY_FAMILY: dict[str, FinalistSpec] = {f.arch_family: f for f in NATURAL_M2000_TOP3_FINALISTS}

SELECTION_SUMMARY_METRICS: tuple[str, ...] = (
    "delta_h_univ_cal",
    "delta_h_spec_cal",
    "delta_h_res",
    "H_unseen_fold_cal",
    "H_unseen_fold",
    "H_unseen_homolog",
    "H_unseen_homolog_at_T_uf",
    "H_train",
    "Delta_cal",
    "optimal_temperature",
    "lr_contact_p_at_l",
    "lr_contact_auroc",
    "final_burial_r2",
    "peak_burial_r2",
    "erasure_drop",
    "ddg_unseen_spearman",
    "ddg_seen_spearman",
    "ddg_de_novo_spearman",
    "ddg_ood_unseen_and_de_novo_spearman",
    "ddg_overall_spearman",
    "b_ext_3d_cal",
    "b_ext_homolog_cal",
    "E_gen_epochs",
    "wall_sec",
)

INDEPENDENT_SUMMARY_METRICS: tuple[str, ...] = (
    "H_ind_unseen_fold_raw",
    "H_ind_unseen_fold_cal",
    "T_ind_uf_opt",
    "Delta_cal_ind",
    "delta_h_univ_cal_ind",
    "delta_h_univ_raw_ind",
    "H_ind_homolog_raw",
    "H_ind_homolog_at_T_uf",
    "delta_h_spec_cal_ind",
    "delta_h_spec_raw_ind",
    "lr_contact_auroc_ind",
    "lr_contact_p_at_l_ind",
    "lr_contact_p_at_l5_ind",
    "H_ind_3d_panel_pure_seq_cal",
    "H_ind_3d_panel_3d_cond_cal",
    "b_ext_3d_cal_ind",
    "proteingym_overall_spearman_ind",
    "proteingym_unseen_fold_spearman_ind",
    "proteingym_seen_homolog_spearman_ind",
    "proteingym_unannotated_spearman_ind",
    "proteingym_cluster_mean_spearman_ind",
)

SECONDARY_SUMMARY_METRICS: tuple[str, ...] = (
    "H_secondary_selection_uf_raw",
    "H_secondary_selection_uf_cal",
    "delta_h_shared_cal_secondary_selection_uf",
)


def metric_better_direction(metric_key: str) -> int | None:
    """Return `-1` (lower is better), `+1` (higher is better), or None where the metric has no quality direction."""
    if metric_key == "H_train":
        return None
    if metric_key.startswith(("H_", "L_", "Delta_cal")):
        return -1
    if metric_key.startswith(("delta_h_univ", "delta_h_shared", "lr_contact_", "proteingym_", "ddg_")) or (
        metric_key.endswith("burial_r2")
    ):
        return 1
    return None


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def parse_seeds_arg(seeds_raw: str | Sequence[int]) -> tuple[int, ...]:
    """Parse comma-separated or sequence of integer seeds, rejecting empty or duplicate lists."""
    if isinstance(seeds_raw, str):
        parts = [tok.strip() for tok in seeds_raw.split(",") if tok.strip()]
        if not parts:
            raise ValueError("--seeds must contain at least one integer seed")
        seeds = tuple(int(tok) for tok in parts)
    else:
        seeds = tuple(int(x) for x in seeds_raw)
        if not seeds:
            raise ValueError("seeds must contain at least one integer seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate training seeds are not allowed: {seeds}")
    return seeds


def _flatten_path_args(raw_paths: Sequence[Any] | None) -> list[Path]:
    if not raw_paths:
        return []
    out: list[Path] = []
    for entry in raw_paths:
        items = entry if isinstance(entry, (list, tuple)) else [entry]
        for item in items:
            if isinstance(item, Path):
                s = str(item)
            else:
                s = str(item).strip()
            for part in s.split(","):
                clean = part.strip()
                if clean:
                    out.append(Path(clean))
    return out


def resolve_finalist_run_id(arch_family: str, seed: int) -> str:
    """Resolve canonical Natural M=2000 `35m_iso_active` `run_id` for `(arch_family, seed)`."""
    fam = canonicalize_arena_family(arch_family)
    if fam not in FINALIST_BY_FAMILY:
        raise ValueError(
            f"Unsupported M=2000 finalist {arch_family!r}; expected one of {tuple(FINALIST_BY_FAMILY)}"
        )
    base_rid = FINALIST_BY_FAMILY[fam].base_run_id
    s = int(seed)
    return base_rid if s == CANONICAL_SEED1 else f"{base_rid}_seed{s}"


def candidate_finalist_run_ids(arch_family: str, seed: int) -> tuple[str, ...]:
    """Return canonical + legacy (`step2_nat_m2000_*`, `s2_m2000_ms3_*`) candidate `run_id`s in priority order."""
    fam = canonicalize_arena_family(arch_family)
    if fam not in FINALIST_BY_FAMILY:
        raise ValueError(
            f"Unsupported M=2000 finalist {arch_family!r}; expected one of {tuple(FINALIST_BY_FAMILY)}"
        )
    fin = FINALIST_BY_FAMILY[fam]
    s = int(seed)
    out: list[str] = []
    for base in (fin.base_run_id, *fin.legacy_base_run_ids):
        if s == CANONICAL_SEED1:
            for cand in (base, f"{base}_seed{s}", f"{base}_s{s}"):
                if cand not in out:
                    out.append(cand)
        else:
            for cand in (f"{base}_seed{s}", f"{base}_s{s}"):
                if cand not in out:
                    out.append(cand)
    return tuple(out)


# --------------------------------------------------------------------------- #
# Mode 1: 3-Seed Natural M=2000 Finalists Queue Builder
# --------------------------------------------------------------------------- #


def build_natural_m2000_top3_multiseed_queue_specs(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> list[ArenaRunSpec]:
    """Build locked `35m_iso_active` `M=2000` `ArenaRunSpec` entries across all 3 finalists x seeds."""
    seed_tup = parse_seeds_arg(seeds)
    specs: list[ArenaRunSpec] = []
    solved_by_fam = {
        fin.arch_family: solve_arena_scale(fin.arch_family, FINALIST_SCALE_TIER)
        for fin in NATURAL_M2000_TOP3_FINALISTS
    }
    for s in seed_tup:
        for fin in NATURAL_M2000_TOP3_FINALISTS:
            rid = resolve_finalist_run_id(fin.arch_family, s)
            specs.append(
                ArenaRunSpec(
                    run_id=rid,
                    pool_type="natural",
                    model_spec=solved_by_fam[fin.arch_family],
                    objective="mlm_15",
                    epochs=24,
                    milestone_epochs=(4, 8, 12, 16, 20, 24),
                    global_batch_size=128,
                    micro_batch_size=32,
                    optimizer="muon",
                    muon_lr=0.02,
                    weight_decay=0.01,
                    lr_schedule="wsd",
                    precision="bf16",
                    max_eval_sequences=512,
                    natural_arm_id="M2000",
                    seed=int(s),
                    extra_tags={
                        "arena_track": "natural_panmodal_subsets",
                        "arch_label": fin.arch_label,
                    },
                )
            )
    return specs


build_step2_m2000_top3_multiseed_queue_specs = build_natural_m2000_top3_multiseed_queue_specs


def write_natural_m2000_3seed_queue_json(
    out_path: Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Write `ARENA_QUEUE_SCHEMA` JSON + `.sha256` sidecar for the 3 finalists across `seeds`."""
    specs = build_natural_m2000_top3_multiseed_queue_specs(seeds=seeds)
    entries: list[dict[str, Any]] = []
    for sp in specs:
        brk = exact_arena_param_breakdown(sp.model_spec)
        _, cfg_sha = canonical_config_snapshot_and_sha256(sp)
        item = sp.to_dict()
        item["expected_parameter_counts"] = brk
        item["config_sha256"] = cfg_sha
        entries.append(item)
    payload = {
        "schema": ARENA_QUEUE_SCHEMA,
        "description": (
            f"Natural M=2000 Top-3 Finalists (35m_iso_active) {len(parse_seeds_arg(seeds))}-Seed Queue"
        ),
        "created_utc": _now_utc(),
        "n_runs": len(entries),
        "runs": entries,
    }
    assert_no_forbidden_infra_strings(payload, label="natural_m2000_3seed_queue_json")
    atomic_write_json_with_sha256(out_path, payload)
    return payload


write_step2_m2000_3seed_queue_json = write_natural_m2000_3seed_queue_json


# --------------------------------------------------------------------------- #
# Strict Disjointness Construction & 4 Independent Held-Out Panels
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Independent3DDomain:
    """Normalized strictly independent 3D domain record for Panel 3 evaluation."""

    record_id: str
    coords_key: str
    domain_group: str
    sequence: str
    seq_sha256: str
    coords_ncaco: np.ndarray  # float32[L, 4, 3]
    cb_xyz: np.ndarray        # float32[L, 3] (NaN at invalid residues)
    cb_mask: np.ndarray       # bool[L]
    z1_ids: np.ndarray        # int64[L] in [0, 19]
    reconstructed_from_ca: bool


@dataclass(frozen=True)
class IndependentDMSAssay:
    """Normalized strictly independent ProteinGym DMS substitution assay for Panel 4."""

    dms_id: str
    cluster_id: str
    fold_stratum: str
    raw_fold_stratum: str
    coarse_selection_type: str
    wt_sequence: str
    wt_sha256: str
    variants: tuple[tuple[tuple[tuple[int, int, int], ...], float], ...]


@dataclass(frozen=True)
class IndependentHoldoutPanels:
    """Container holding `forbidden_selection_shas`, the 4 independent panels, the secondary panel, and audit counts."""

    forbidden_selection_shas: frozenset[str]
    panel1_unseen_fold_store: PackedSequenceStore
    panel1_shas: tuple[str, ...]
    panel2_homolog_global_store: PackedSequenceStore
    panel2_shas: tuple[str, ...]
    panel3_domains: tuple[Independent3DDomain, ...]
    panel4_assays: tuple[IndependentDMSAssay, ...]
    secondary_selection_uf_store: PackedSequenceStore
    secondary_selection_uf_shas: tuple[str, ...]
    disjointness_audit: dict[str, Any]
    panel_fingerprint_sha256: str


def _packed_store_sequences_and_shas(npz_path: Path) -> tuple[list[str], list[str]]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"Required split NPZ not found: {npz_path}")
    store, _ = load_packed_split_npz(npz_path)
    ascii_bytes = _AA20_ASCII_LUT[store.tokens_flat].tobytes()
    offs = store.offsets.tolist()
    seqs: list[str] = []
    shas: list[str] = []
    for idx in range(store.n_sequences):
        chunk = ascii_bytes[offs[idx] : offs[idx + 1]]
        seqs.append(chunk.decode("ascii"))
        shas.append(hashlib.sha256(chunk).hexdigest())
    return seqs, shas


def build_forbidden_selection_shas(
    natural_bundle_dir: Path,
) -> tuple[frozenset[str], dict[str, int], dict[str, frozenset[str]]]:
    """Build exact SHA-256 union of all sequences used in Step-2 M=2000 training or model selection.

    Returns `(forbidden_union, counts, per_source_shas)`.
    """
    broot = Path(natural_bundle_dir)
    splits_dir = broot / "splits"
    bench_dir = broot / "benchmarks"

    _, train_shas = _packed_store_sequences_and_shas(splits_dir / "train_M2000.npz")
    _, uf_shas = _packed_store_sequences_and_shas(splits_dir / "eval_unseen_fold.npz")
    uf_arm_p = splits_dir / "eval_unseen_fold_M2000.npz"
    if uf_arm_p.is_file():
        _, uf_arm_shas = _packed_store_sequences_and_shas(uf_arm_p)
        uf_shas = list(uf_shas) + list(uf_arm_shas)
    _, hom_shas = _packed_store_sequences_and_shas(splits_dir / "eval_unseen_homolog_M2000.npz")

    ms_path = bench_dir / "megascale_ddg.json.gz"
    if not ms_path.is_file():
        raise FileNotFoundError(f"Required MegaScale benchmark not found: {ms_path}")
    with gzip.open(ms_path, "rt", encoding="utf-8") as fh:
        ms_doc = json.load(fh)
    ms_records = list(ms_doc.get("domains") or []) + list(ms_doc.get("targets") or [])
    ms_shas: set[str] = set()
    for rec in ms_records:
        if not isinstance(rec, Mapping):
            continue
        wt = str(rec.get("wildtype") or rec.get("wt_sequence") or rec.get("sequence") or "").strip().upper()
        if wt:
            ms_shas.add(seq_sha256(wt))

    contacts_meta_path = bench_dir / "unseen_fold_contacts_meta.json"
    if not contacts_meta_path.is_file():
        raise FileNotFoundError(f"Required unseen-fold contacts metadata not found: {contacts_meta_path}")
    contacts_meta = json.loads(contacts_meta_path.read_text(encoding="utf-8"))
    contact_shas: set[str] = set()
    for rec in contacts_meta.get("domains") or []:
        if not isinstance(rec, Mapping):
            continue
        sq = str(rec.get("sequence") or "").strip().upper()
        if sq:
            contact_shas.add(seq_sha256(sq))

    sources = {
        "train_m2000": frozenset(train_shas),
        "eval_unseen_fold": frozenset(uf_shas),
        "eval_unseen_homolog_m2000": frozenset(hom_shas),
        "megascale_wt": frozenset(ms_shas),
        "unseen_fold_contacts": frozenset(contact_shas),
    }
    forbidden = frozenset().union(*sources.values())
    counts = {f"n_{name}_unique_shas": len(shas) for name, shas in sources.items()}
    counts["n_forbidden_selection_shas_total"] = len(forbidden)
    return forbidden, counts, sources


def build_unseen_fold_panel(
    panel_meta_path: Path,
    natural_bundle_dir: Path,
    selection_source_shas: Mapping[str, frozenset[str]],
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Build Panel 1 from held-out-topology domains that are disjoint from the M=2000 training and selection data.

    `panel_meta_path` lists domains with `sequence` and `cath_topology` (the unseen-fold contact set of the
    multimodal 3D bundle). A domain is kept only if its sequence matches no training or selection source, its CATH
    topology is one of the corpus's held-out topologies, and that topology appears neither in `train_M2000` labels nor
    in the selection split's unseen-fold sequences or contact domains. Fails fast below `MIN_UNSEEN_FOLD_PANEL_CHAINS`.
    """
    meta_path = Path(panel_meta_path)
    meta_sha = _verify_file_sha256_if_sidecar_present(meta_path)
    domains = list(json.loads(meta_path.read_text(encoding="utf-8")).get("domains") or [])

    nat_root = Path(natural_bundle_dir)
    manifest_path = nat_root / "bundle_manifest.json"
    held_out_topologies = frozenset(
        str(t) for t in json.loads(manifest_path.read_text(encoding="utf-8")).get("unseen_fold_topologies") or []
    )
    if not held_out_topologies:
        raise RuntimeError(f"{manifest_path} lists no unseen_fold_topologies; cannot certify a held-out-fold panel")
    _, train_meta = load_packed_split_npz(nat_root / "splits" / "train_M2000.npz")
    _, sel_uf_meta = load_packed_split_npz(nat_root / "splits" / "eval_unseen_fold.npz")
    sel_contacts = json.loads(
        (nat_root / "benchmarks" / "unseen_fold_contacts_meta.json").read_text(encoding="utf-8")
    ).get("domains") or []
    excluded_topologies = {
        "train_m2000_cath_topologies": {str(t) for t in train_meta["cath_t"] if _CATH_TOPOLOGY_RE.match(str(t))},
        "selection_eval_unseen_fold_topologies": {str(t) for t in sel_uf_meta["cath_t"] if str(t)},
        "selection_unseen_fold_contact_topologies": {
            str(d.get("cath_topology") or "") for d in sel_contacts if d.get("cath_topology")
        },
    }

    seqs: list[str] = []
    shas: list[str] = []
    topologies: list[str] = []
    superfamilies: list[str] = []
    seen: set[str] = set()
    n_invalid = 0
    n_dedup = 0
    sha_overlap_by_source = {name: 0 for name in selection_source_shas}
    n_evicted_sha = 0
    evicted_by_topology = {"not_in_corpus_held_out_topologies": 0, **{name: 0 for name in excluded_topologies}}
    for dom in domains:
        sq = str(dom.get("sequence") or "").strip().upper()
        if not sq or not set(sq).issubset(_AA20_SET):
            n_invalid += 1
            continue
        sh = seq_sha256(sq)
        hit_sources = [name for name, src in selection_source_shas.items() if sh in src]
        if hit_sources:
            n_evicted_sha += 1
            for name in hit_sources:
                sha_overlap_by_source[name] += 1
            continue
        topo = str(dom.get("cath_topology") or "")
        if topo not in held_out_topologies:
            evicted_by_topology["not_in_corpus_held_out_topologies"] += 1
            continue
        hit_topo = next((name for name, tset in excluded_topologies.items() if topo in tset), None)
        if hit_topo is not None:
            evicted_by_topology[hit_topo] += 1
            continue
        if sh in seen:
            n_dedup += 1
            continue
        seen.add(sh)
        seqs.append(sq)
        shas.append(sh)
        topologies.append(topo)
        superfamilies.append(str(dom.get("cath_superfamily") or ""))

    if len(seqs) < MIN_UNSEEN_FOLD_PANEL_CHAINS:
        raise RuntimeError(
            f"Panel 1 (independent unseen-fold) has {len(seqs)} chains after filtering, fewer than the required "
            f"{MIN_UNSEEN_FOLD_PANEL_CHAINS}; refusing to report a degenerate panel"
        )

    decontam_path = nat_root / "decontamination_audit_receipt.json"
    decontam = json.loads(decontam_path.read_text(encoding="utf-8"))
    layer1 = decontam["layer1_annotation_shield"]
    layer2 = decontam["layer2_diamond_ultra_sensitive_shield"]
    layer3 = decontam["layer3_foldseek_structural_shield"]
    n_diamond_targets = int((layer2.get("strict_lt30_targets_by_source") or {}).get(UNSEEN_FOLD_PANEL_DECONTAM_SOURCE, 0))
    if n_diamond_targets != len(domains):
        raise RuntimeError(
            f"{decontam_path.name} lists {n_diamond_targets} strict <30% DIAMOND targets for source "
            f"{UNSEEN_FOLD_PANEL_DECONTAM_SOURCE!r}, but the panel metadata holds {len(domains)} domains"
        )

    audit = {
        "source": f"{meta_path.parent.parent.name}/{meta_path.parent.name}/{meta_path.name}",
        "source_sha256": meta_sha,
        "n_pre_filter": len(domains),
        "n_invalid_dropped": n_invalid,
        "n_evicted_selection_overlap": n_evicted_sha,
        "sha_overlap_by_selection_source": sha_overlap_by_source,
        "n_evicted_by_topology": evicted_by_topology,
        "n_dedup_dropped": n_dedup,
        "n_post_filter": len(seqs),
        "total_residues_post_filter": int(sum(len(s) for s in seqs)),
        "n_distinct_cath_topologies_post_filter": len(set(topologies)),
        "n_distinct_cath_superfamilies_post_filter": len(set(superfamilies) - {""}),
        "min_chains_required": MIN_UNSEEN_FOLD_PANEL_CHAINS,
        "corpus_leakage_filters_passed": {
            "decontamination_receipt_sha256": sha256_file(decontam_path),
            "layer1_cath_annotation_holdout": {
                "held_out_cath_t_topologies": layer1.get("held_out_cath_t_topologies"),
                "held_out_cath_h_superfamilies": layer1.get("held_out_cath_h_superfamilies"),
                "all_panel_topologies_held_out": True,
            },
            "layer2_diamond_strict_lt30": {
                "mode": layer2.get("mode"),
                "target_source": UNSEEN_FOLD_PANEL_DECONTAM_SOURCE,
                "n_targets_in_source": n_diamond_targets,
                "max_kept_corpus_pident_vs_strict_targets": layer2.get("max_kept_pident_vs_strict_30"),
            },
            "layer3_foldseek_structural": {
                "unseen_fold_3d_structures_screened": layer3.get("unseen_fold_3d_structures_screened"),
                "tm_threshold": layer3.get("tm_threshold"),
                "lddt_threshold": layer3.get("lddt_threshold"),
            },
            "note": (
                "The receipt records its filters by source count, not per sequence: layer 2 lists this source with "
                "as many strict <30% identity targets as the panel metadata holds domains, and layer 3 screened the "
                "training structures against the unseen-fold structure set."
            ),
        },
    }
    return seqs, shas, audit


def normalize_proteingym_stratum(raw_stratum: str) -> str:
    """Normalize ProteinGym `fold_stratum` onto `unseen_fold`, `seen_homolog`, or `unannotated`."""
    s = str(raw_stratum or "").strip().lower()
    if s in ("unseen_fold", "unseen_fold_natural", "unseen", "unseen_family"):
        return "unseen_fold"
    if s in ("seen_homolog", "seen_fold", "seen_pool_natural", "seen", "seen_family", "seen_pool"):
        return "seen_homolog"
    if s in ("unannotated", "unknown", ""):
        return "unannotated"
    return s


def _parse_proteingym_assay_variants(
    wt_seq: str,
    raw_variants: Sequence[Any],
) -> list[tuple[tuple[tuple[int, int, int], ...], float]]:
    """Parse single- or multi-site substitution entries into `(((pos0, wt_id, mut_id), ...), dms_score)`."""
    ln_w = len(wt_seq)
    parsed_out: list[tuple[tuple[tuple[int, int, int], ...], float]] = []
    for item in raw_variants:
        mut_spec: str | None = None
        raw_y: Any = None
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            mut_spec = str(item[0]).strip().upper()
            raw_y = item[1]
        elif isinstance(item, Mapping):
            if "mutant" in item:
                mut_spec = str(item["mutant"]).strip().upper()
                raw_y = item.get("dms_score", item.get("DMS_score", item.get("score")))
            else:
                pos0 = int(item["pos0"]) if "pos0" in item else (int(item.get("pos", item.get("position", 0))) - 1)
                w_ch = str(item.get("wt_aa") or (wt_seq[pos0] if 0 <= pos0 < ln_w else "")).strip().upper()
                m_ch = str(item.get("mut_aa") or "").strip().upper()
                raw_y = item.get("dms_score", item.get("DMS_score", item.get("score")))
                if (
                    raw_y is not None
                    and 0 <= pos0 < ln_w
                    and w_ch in AA_TO_ID
                    and m_ch in AA_TO_ID
                    and wt_seq[pos0] == w_ch
                ):
                    y_f = float(raw_y)
                    if math.isfinite(y_f):
                        parsed_out.append((((pos0, AA_TO_ID[w_ch], AA_TO_ID[m_ch]),), y_f))
                continue
        if not mut_spec or raw_y is None:
            continue
        try:
            y_val = float(raw_y)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(y_val):
            continue

        edits: list[tuple[int, int, int]] = []
        valid_mut = True
        for tok in mut_spec.split(":"):
            tok_c = tok.strip().upper()
            if not tok_c:
                continue
            m = _SINGLE_MUT_RE.match(tok_c)
            if m is None:
                valid_mut = False
                break
            w_aa, pos1_s, m_aa = m.groups()
            p0 = int(pos1_s) - 1
            if not (0 <= p0 < ln_w) or wt_seq[p0] != w_aa:
                valid_mut = False
                break
            edits.append((p0, AA_TO_ID[w_aa], AA_TO_ID[m_aa]))
        if valid_mut and edits:
            parsed_out.append((tuple(edits), y_val))
    return parsed_out


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required audit split JSONL not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def build_independent_holdout_panels(
    natural_bundle_dir: Path,
    open_audit_dir: Path,
    unseen_fold_panel_meta: Path,
) -> IndependentHoldoutPanels:
    """Construct the 4 selection-disjoint held-out panels plus the secondary selection-split panel, with counts.

    `natural_bundle_dir` must be the bundle the finalists were trained on: its `train_M2000` and selection splits
    define the forbidden set.
    """
    nat_root = Path(natural_bundle_dir)
    oab_root = Path(open_audit_dir)
    forbidden_shas, forbidden_counts, source_shas = build_forbidden_selection_shas(nat_root)

    # 1. Panel 1: Independent Unseen-Fold Panel (held-out-topology domains, see `build_unseen_fold_panel`)
    p1_seqs, p1_shas, p1_audit = build_unseen_fold_panel(unseen_fold_panel_meta, nat_root, source_shas)
    p1_store = PackedSequenceStore.from_sequences(p1_seqs)

    # Secondary panel: the full selection split `eval_unseen_fold` (scored only for non-selection seeds)
    sec_seqs, sec_shas = _packed_store_sequences_and_shas(nat_root / "splits" / "eval_unseen_fold.npz")
    sec_store = PackedSequenceStore.from_sequences(sec_seqs)

    # 2. Panel 2: Independent Unseen-Homolog / Global Natural Panel
    uh_rows = _read_jsonl_rows(oab_root / "splits" / "unseen_homolog.jsonl")
    glob_seqs, glob_shas = _packed_store_sequences_and_shas(nat_root / "splits" / "eval_global_natural.npz")

    p2_seqs: list[str] = []
    p2_shas: list[str] = []
    p2_seen: set[str] = set()
    p2_evicted_uh = 0
    p2_evicted_glob = 0
    p2_dedup = 0
    p2_invalid = 0

    for row in uh_rows:
        sq = str(row.get("sequence") or "").strip().upper()
        if not sq or not set(sq).issubset(_AA20_SET):
            p2_invalid += 1
            continue
        sh = seq_sha256(sq)
        rec_sh = str(row.get("seq_sha256") or "").strip().lower()
        if sh in forbidden_shas or (rec_sh and rec_sh in forbidden_shas):
            p2_evicted_uh += 1
            continue
        if sh in p2_seen:
            p2_dedup += 1
            continue
        p2_seen.add(sh)
        p2_seqs.append(sq)
        p2_shas.append(sh)

    for sq, sh in zip(glob_seqs, glob_shas):
        if sh in forbidden_shas:
            p2_evicted_glob += 1
            continue
        if sh in p2_seen:
            p2_dedup += 1
            continue
        p2_seen.add(sh)
        p2_seqs.append(sq)
        p2_shas.append(sh)

    if not p2_seqs:
        raise RuntimeError(
            "Panel 2 (Independent Unseen-Homolog / Global Natural) has 0 sequences after eviction."
        )
    p2_store = PackedSequenceStore.from_sequences(p2_seqs)

    # 3. Panel 3: Independent Paired-3D & Pure-Sequence Long-Range Contact Panel
    p3_rows = _read_jsonl_rows(oab_root / "splits" / "paired_3d_panel.jsonl")
    coords_npz_path = oab_root / "splits" / "panel_3d_coords.npz"
    if not coords_npz_path.is_file():
        raise FileNotFoundError(f"Required 3D coordinates NPZ not found: {coords_npz_path}")

    p3_domains: list[Independent3DDomain] = []
    p3_seen: set[str] = set()
    p3_evicted = 0
    p3_dedup = 0
    p3_invalid = 0
    n_reconstructed_ca = 0
    n_native_ncaco = 0

    with np.load(coords_npz_path, allow_pickle=False) as coords_z:
        avail_keys = set(coords_z.files)
        for idx, row in enumerate(p3_rows):
            sq = str(row.get("sequence") or "").strip().upper()
            if not sq or not set(sq).issubset(_AA20_SET):
                p3_invalid += 1
                continue
            sh = seq_sha256(sq)
            rec_sh = str(row.get("seq_sha256") or "").strip().lower()
            if sh in forbidden_shas or (rec_sh and rec_sh in forbidden_shas):
                p3_evicted += 1
                continue
            if sh in p3_seen:
                p3_dedup += 1
                continue
            ckey = str(row.get("coords_key") or row.get("record_id") or "")
            if not ckey or ckey not in avail_keys:
                raise KeyError(f"coords_key {ckey!r} from paired_3d_panel.jsonl missing in {coords_npz_path.name}")
            raw_arr = np.asarray(coords_z[ckey], dtype=np.float32)
            if raw_arr.shape[0] != len(sq):
                raise ValueError(
                    f"Length mismatch for {ckey!r}: sequence len {len(sq)} vs coords shape {raw_arr.shape}"
                )

            if raw_arr.ndim == 2 and raw_arr.shape[1] == 3:
                ncaco_f16, valid_ca = reconstruct_ncaco_from_ca_trace(raw_arr)
                ncaco_f32 = np.where(valid_ca[:, None, None], ncaco_f16.astype(np.float32), np.float32(np.nan))
                cb_xyz, cb_mask = virtual_cb_from_ncaco(ncaco_f32, sq)
                cb_mask = cb_mask & valid_ca
                cb_xyz = np.where(cb_mask[:, None], cb_xyz, np.float32(np.nan))
                was_reconstructed = True
                n_reconstructed_ca += 1
            elif raw_arr.ndim == 3 and raw_arr.shape[1] >= 4 and raw_arr.shape[2] == 3:
                ncaco_f32 = raw_arr[:, :4, :].astype(np.float32)
                valid_ca = np.isfinite(ncaco_f32[:, 1, :]).all(axis=-1)
                cb_xyz, cb_mask = virtual_cb_from_ncaco(ncaco_f32, sq)
                cb_mask = cb_mask & valid_ca
                cb_xyz = np.where(cb_mask[:, None], cb_xyz, np.float32(np.nan))
                was_reconstructed = False
                n_native_ncaco += 1
            else:
                raise ValueError(
                    f"Unsupported coordinate shape {raw_arr.shape} for {ckey!r}; expected [L, 3] or [L, 4, 3]"
                )

            if int(cb_mask.sum()) < 4:
                p3_invalid += 1
                continue

            raw_3di = str(row.get("three_di_seq") or "").strip().upper()
            if len(raw_3di) == len(sq) and set(raw_3di).issubset(_THREEDI_SET):
                z1_ids = encode_3di_sequence(raw_3di).astype(np.int64)
            else:
                safe_cb = np.where(cb_mask[:, None], cb_xyz, np.float32(0.0))
                z1_str = discretize_local_3di_fallback(safe_cb, cb_mask)
                z1_ids = encode_3di_sequence(z1_str).astype(np.int64)

            p3_seen.add(sh)
            p3_domains.append(
                Independent3DDomain(
                    record_id=str(row.get("record_id") or f"paired3d_{idx:04d}"),
                    coords_key=ckey,
                    domain_group=str(row.get("domain_group") or "unknown"),
                    sequence=sq,
                    seq_sha256=sh,
                    coords_ncaco=ncaco_f32,
                    cb_xyz=cb_xyz,
                    cb_mask=cb_mask,
                    z1_ids=z1_ids,
                    reconstructed_from_ca=was_reconstructed,
                )
            )

    if not p3_domains:
        raise RuntimeError("Panel 3 (Independent Paired-3D) has 0 domains after selection-overlap eviction.")

    # 4. Panel 4: Independent Functional DMS Benchmark (`proteingym_substitutions.json.gz`)
    pg_path = nat_root / "benchmarks" / "proteingym_substitutions.json.gz"
    if not pg_path.is_file():
        raise FileNotFoundError(f"Required ProteinGym benchmark not found: {pg_path}")
    with gzip.open(pg_path, "rt", encoding="utf-8") as fh:
        pg_doc = json.load(fh)

    raw_assays = list(pg_doc.get("assays") or [])
    p4_assays: list[IndependentDMSAssay] = []
    p4_evicted = 0
    p4_dropped_variants = 0
    p4_invalid = 0
    for idx, assay in enumerate(raw_assays):
        if not isinstance(assay, Mapping):
            p4_invalid += 1
            continue
        wt_sq = str(
            assay.get("wildtype") or assay.get("wt_sequence") or assay.get("target_seq") or ""
        ).strip().upper()
        if not wt_sq or not set(wt_sq).issubset(_AA20_SET):
            p4_invalid += 1
            continue
        wt_sh = seq_sha256(wt_sq)
        if wt_sh in forbidden_shas:
            p4_evicted += 1
            continue
        parsed_vars = _parse_proteingym_assay_variants(wt_sq, assay.get("variants") or [])
        if len(parsed_vars) < 3:
            p4_dropped_variants += 1
            continue
        dms_id = str(assay.get("dms_id") or assay.get("DMS_id") or f"dms_{idx:04d}")
        raw_st = str(assay.get("fold_stratum") or assay.get("stratum") or "unannotated")
        norm_st = normalize_proteingym_stratum(raw_st)
        p4_assays.append(
            IndependentDMSAssay(
                dms_id=dms_id,
                cluster_id=str(assay.get("cluster_id") or assay.get("uniprot_id") or dms_id),
                fold_stratum=norm_st,
                raw_fold_stratum=raw_st,
                coarse_selection_type=str(assay.get("coarse_selection_type") or "Unknown"),
                wt_sequence=wt_sq,
                wt_sha256=wt_sh,
                variants=tuple(parsed_vars),
            )
        )

    if not p4_assays:
        raise RuntimeError(
            "Panel 4 (Independent ProteinGym DMS) has 0 assays after selection-overlap eviction."
        )

    # Hard runtime invariant assertions: strictly ZERO overlap with forbidden_selection_shas
    assert not (set(p1_shas) & forbidden_shas)
    assert not (set(p2_shas) & forbidden_shas)
    assert not ({d.seq_sha256 for d in p3_domains} & forbidden_shas)
    assert not ({a.wt_sha256 for a in p4_assays} & forbidden_shas)

    p4_stratum_counts = Counter(a.fold_stratum for a in p4_assays)
    p4_raw_stratum_counts = Counter(a.raw_fold_stratum for a in p4_assays)

    audit: dict[str, Any] = {
        "natural_bundle_manifest_sha256": sha256_file(nat_root / "bundle_manifest.json"),
        "selection_exclusion_sources": forbidden_counts,
        "zero_selection_overlap_verified": True,
        "panel1_independent_unseen_fold": p1_audit,
        "panel2_independent_unseen_homolog_and_global_natural": {
            "n_pre_unseen_homolog_jsonl": len(uh_rows),
            "n_pre_eval_global_natural_npz": len(glob_seqs),
            "n_pre_filter": len(uh_rows) + len(glob_seqs),
            "n_evicted_unseen_homolog_overlap": p2_evicted_uh,
            "n_evicted_eval_global_natural_overlap": p2_evicted_glob,
            "n_evicted_selection_overlap": p2_evicted_uh + p2_evicted_glob,
            "n_dedup_dropped": p2_dedup,
            "n_invalid_dropped": p2_invalid,
            "n_post_filter": int(p2_store.n_sequences),
            "total_residues_post_filter": int(p2_store.total_tokens),
        },
        "panel3_independent_paired_3d_and_contacts": {
            "n_pre_filter": len(p3_rows),
            "n_evicted_selection_overlap": p3_evicted,
            "n_dedup_dropped": p3_dedup,
            "n_invalid_dropped": p3_invalid,
            "n_post_filter": len(p3_domains),
            "n_native_ncaco_4atom": n_native_ncaco,
            "n_reconstructed_from_ca_trace": n_reconstructed_ca,
            "total_residues_post_filter": int(sum(len(d.sequence) for d in p3_domains)),
        },
        "panel4_independent_proteingym_dms": {
            "n_pre_filter": len(raw_assays),
            "n_evicted_selection_overlap": p4_evicted,
            "n_too_few_variants_dropped": p4_dropped_variants,
            "n_invalid_dropped": p4_invalid,
            "n_post_filter": len(p4_assays),
            "total_variants_post_filter": int(sum(len(a.variants) for a in p4_assays)),
            "post_filter_by_stratum": dict(sorted(p4_stratum_counts.items())),
            "post_filter_by_raw_fold_stratum": dict(sorted(p4_raw_stratum_counts.items())),
        },
        "secondary_selection_split_unseen_fold": {
            "source": "natural bundle splits/eval_unseen_fold.npz",
            "n_sequences": int(sec_store.n_sequences),
            "total_residues": int(sec_store.total_tokens),
            "finalist_selection_seed": FINALIST_SELECTION_SEED,
            "scored_for": "seeds other than finalist_selection_seed",
            "caveat": SECONDARY_SELECTION_UF_CAVEAT,
        },
    }

    _, panel_fp = canonical_config_snapshot_and_sha256(
        {
            "p1_shas": p1_shas,
            "p2_shas": p2_shas,
            "p3_items": [(d.seq_sha256, d.coords_key, d.reconstructed_from_ca) for d in p3_domains],
            "p4_items": [(a.dms_id, a.wt_sha256, a.fold_stratum, len(a.variants)) for a in p4_assays],
            "secondary_shas": sec_shas,
        }
    )
    return IndependentHoldoutPanels(
        forbidden_selection_shas=forbidden_shas,
        panel1_unseen_fold_store=p1_store,
        panel1_shas=tuple(p1_shas),
        panel2_homolog_global_store=p2_store,
        panel2_shas=tuple(p2_shas),
        panel3_domains=tuple(p3_domains),
        panel4_assays=tuple(p4_assays),
        secondary_selection_uf_store=sec_store,
        secondary_selection_uf_shas=tuple(sec_shas),
        disjointness_audit=audit,
        panel_fingerprint_sha256=panel_fp,
    )


# --------------------------------------------------------------------------- #
# Panel 3 & Panel 4 DDP Evaluators
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_panel3_contacts_and_3d_ddp(
    raw_model: PanModalArenaModel,
    domains: Sequence[Independent3DDomain],
    *,
    ctx: EvalDistContext,
    num_mlm_draws: int = 8,
    precision: str = "bf16",
    eval_seed: int = 20261209,
) -> dict[str, Any]:
    """Evaluate Panel 3 pure-sequence (`B_ext = 0`) long-range contacts and `b_ext_3d_cal_ind`."""
    device = next(raw_model.parameters()).device
    ac_ctx = _eval_autocast(device, precision)
    max_len = int(raw_model.spec.max_seq_len)
    n_d = max(1, int(num_mlm_draws))

    costs = [float(min(max_len, len(d.sequence)) ** 2) for d in domains]
    my_indices = lpt_partition_indices(costs, rank=ctx.rank, world_size=ctx.world_size)

    loc_contact_rows: list[tuple[int, dict[str, Any]]] = []
    loc_pure_lg: list[torch.Tensor] = []
    loc_3d_lg: list[torch.Tensor] = []
    loc_dom_tg: list[torch.Tensor] = []

    for d_idx in my_indices:
        dom = domains[d_idx]
        ln = min(max_len, len(dom.sequence))
        seq_u8 = encode_aa_sequence(dom.sequence[:ln])
        cb_xyz = dom.cb_xyz[:ln]
        cb_mask = dom.cb_mask[:ln]
        z1_arr = dom.z1_ids[:ln]

        tgt_t = torch.from_numpy(seq_u8.astype(np.int64)).unsqueeze(0).to(device=device)
        val_t = torch.ones((1, ln), dtype=torch.bool, device=device)

        # 1. Strictly Pure-Sequence (`B_ext = 0`) Long-Range Contact Readout (exact evaluation.py readout!)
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
                record_depth_taps=False,
            )
        if raw_model.aux_head is not None:
            h_aux_dom = raw_model.get_aux_conditioning(out_pure).detach()
            zs_c = raw_model.aux_head.predict_contact_logits(h_aux_dom)[0].detach().float().cpu().numpy()
        else:
            h_fin = out_pure.h_final[0].detach().float().cpu().numpy()
            zs_c = _apc_cosine_contact_matrix(h_fin)

        safe_cb = np.where(cb_mask[:, None], cb_xyz, np.float32(0.0))
        dmat = np.linalg.norm(safe_cb[:, None, :] - safe_cb[None, :, :], axis=-1)
        ii_d, jj_d = np.indices((ln, ln))
        true_cmap = (dmat < 8.0) & (np.abs(ii_d - jj_d) >= 24) & cb_mask[:, None] & cb_mask[None, :]
        n_pos_lr = int(np.triu(true_cmap, k=24).sum())
        auc_d, pl_d, pl5_d = _compute_full_domain_contact_p_at_l(
            zs_c, true_cmap, valid_res=cb_mask, min_sep=24
        )
        loc_contact_rows.append(
            (
                d_idx,
                {
                    "n_pos_lr": n_pos_lr,
                    "auroc": float(auc_d),
                    "p_at_l": float(pl_d),
                    "p_at_l5": float(pl5_d),
                },
            )
        )

        # 2. Multi-draw MLM-15% pure-sequence vs 3D-conditioned (`b_ext_3d_cal_ind`)
        masks_np = np.stack(
            [
                _deterministic_seq_mlm_mask(d_idx, ln, draw_idx=d_i, mask_rate=0.15, seed=eval_seed)
                for d_i in range(n_d)
            ],
            axis=0,
        )
        mask_t = torch.from_numpy(masks_np).to(device=device, dtype=torch.bool)
        tgt_d = tgt_t.expand(n_d, ln)
        val_d = val_t.expand(n_d, ln)
        inp_m = torch.where(mask_t, torch.full_like(tgt_d, MASK_AA_ID), tgt_d)

        with ac_ctx:
            o_p = raw_model(
                inp_m,
                val_d,
                coords_xyz=None,
                coords_ncaco=None,
                struct_mask=None,
                local_geom=None,
                z1_ids=None,
                homolog_ids=None,
                homolog_valid=None,
            )
        loc_pure_lg.append(o_p.aa_logits[mask_t].float().detach().cpu())
        loc_dom_tg.append(tgt_d[mask_t].detach().cpu())

        if raw_model.spec.supports_3d_conditioning:
            xyz_t = torch.from_numpy(cb_xyz).unsqueeze(0).expand(n_d, ln, 3).to(device=device, dtype=torch.float32)
            z1_t = torch.from_numpy(z1_arr).unsqueeze(0).expand(n_d, ln).to(device=device, dtype=torch.long)
            sm_t = torch.from_numpy(cb_mask).unsqueeze(0).expand(n_d, ln).to(device=device, dtype=torch.bool)
            with ac_ctx:
                o_3 = raw_model(
                    inp_m,
                    val_d,
                    coords_xyz=xyz_t,
                    z1_ids=z1_t,
                    struct_mask=sm_t,
                    homolog_ids=None,
                    homolog_valid=None,
                )
            loc_3d_lg.append(o_3.aa_logits[mask_t].float().detach().cpu())

    p_lg = torch.cat(loc_pure_lg, dim=0) if loc_pure_lg else torch.empty((0, VOCAB_AA), dtype=torch.float32)
    d_tg = torch.cat(loc_dom_tg, dim=0) if loc_dom_tg else torch.empty((0,), dtype=torch.long)
    cal_p = compute_distributed_temperature_calibrated_bits(p_lg, d_tg, device=device)
    h_pure_cal = float(cal_p["calibrated_bits_per_tok"])

    h_3d_cal: float | None = None
    b_ext_3d_cal: float | None = None
    if raw_model.spec.supports_3d_conditioning:
        c_lg = torch.cat(loc_3d_lg, dim=0) if loc_3d_lg else torch.empty((0, VOCAB_AA), dtype=torch.float32)
        cal_c = compute_distributed_temperature_calibrated_bits(c_lg, d_tg, device=device)
        h_3d_cal = float(cal_c["calibrated_bits_per_tok"])
        b_ext_3d_cal = float(h_pure_cal - h_3d_cal)

    g_contacts = [rec for _, rec in gather_indexed_objects(loc_contact_rows)]
    eligible = [r for r in g_contacts if int(r["n_pos_lr"]) > 0]
    active_rows = eligible if eligible else g_contacts

    return {
        "n_domains_total_ind": len(g_contacts),
        "n_domains_with_lr_contacts_ind": len(eligible),
        "contact_readout_mode": "aux_head_contact_factor" if raw_model.aux_head is not None else "apc_cosine_h_final",
        "contact_conditioning_mode": "pure_sequence_b_ext_0",
        "lr_contact_auroc_ind": float(np.mean([r["auroc"] for r in active_rows])),
        "lr_contact_p_at_l_ind": float(np.mean([r["p_at_l"] for r in active_rows])),
        "lr_contact_p_at_l5_ind": float(np.mean([r["p_at_l5"] for r in active_rows])),
        "H_ind_3d_panel_pure_seq_cal": h_pure_cal,
        "H_ind_3d_panel_3d_cond_cal": h_3d_cal,
        "b_ext_3d_cal_ind": b_ext_3d_cal,
    }


@torch.no_grad()
def evaluate_panel4_proteingym_ddp(
    raw_model: PanModalArenaModel,
    assays: Sequence[IndependentDMSAssay],
    *,
    ctx: EvalDistContext,
    batch_size: int = 32,
    precision: str = "bf16",
) -> dict[str, Any]:
    """Evaluate Panel 4 independent ProteinGym DMS assays via signed masked-marginal Spearman (zero `abs()`!)."""
    device = next(raw_model.parameters()).device
    ac_ctx = _eval_autocast(device, precision)
    max_win = int(raw_model.spec.max_seq_len)
    bsz_step = max(1, int(batch_size))

    costs: list[float] = []
    for assay in assays:
        win_l = min(max_win, len(assay.wt_sequence))
        n_uniq_pos = len({p0 for edits, _ in assay.variants for p0, _, _ in edits})
        costs.append(float(max(1, n_uniq_pos) * win_l * win_l))
    my_indices = lpt_partition_indices(costs, rank=ctx.rank, world_size=ctx.world_size)

    local_rows: list[tuple[int, dict[str, Any]]] = []
    for a_idx in my_indices:
        assay = assays[a_idx]
        wt_enc = encode_aa_sequence(assay.wt_sequence).astype(np.int64)
        seq_len = int(wt_enc.shape[0])
        win_len = min(seq_len, max_win)
        pad_l = ((win_len + 15) // 16) * 16

        uniq_pos = sorted({p0 for edits, _ in assay.variants for p0, _, _ in edits})
        pos_logprobs: dict[int, np.ndarray] = {}

        for s0 in range(0, len(uniq_pos), bsz_step):
            p_chunk = uniq_pos[s0 : s0 + bsz_step]
            c_n = len(p_chunk)
            inp_np = np.full((c_n, pad_l), PAD_AA_ID, dtype=np.int64)
            val_np = np.zeros((c_n, pad_l), dtype=np.bool_)
            loc_positions: list[int] = []

            for r_i, p0 in enumerate(p_chunk):
                if seq_len <= max_win:
                    w_start = 0
                else:
                    w_start = min(max(0, int(p0) - max_win // 2), seq_len - max_win)
                sub = wt_enc[w_start : w_start + win_len].copy()
                loc_p = int(p0) - w_start
                sub[loc_p] = MASK_AA_ID
                inp_np[r_i, :win_len] = sub
                val_np[r_i, :win_len] = True
                loc_positions.append(loc_p)

            inp_t = torch.from_numpy(inp_np).to(device=device, dtype=torch.long)
            val_t = torch.from_numpy(val_np).to(device=device, dtype=torch.bool)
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
            ar_t = torch.arange(c_n, device=device)
            lp_pos_t = torch.tensor(loc_positions, device=device, dtype=torch.long)
            chunk_lp = F.log_softmax(out.aa_logits[ar_t, lp_pos_t].float(), dim=-1).detach().cpu().numpy()
            for r_i, p0 in enumerate(p_chunk):
                pos_logprobs[int(p0)] = chunk_lp[r_i]

        preds = np.empty(len(assay.variants), dtype=np.float64)
        targets = np.empty(len(assay.variants), dtype=np.float64)
        for v_i, (edits, y_dms) in enumerate(assay.variants):
            score_mm = 0.0
            for p0, wt_id, mut_id in edits:
                lp_vec = pos_logprobs[int(p0)]
                score_mm += float(lp_vec[int(mut_id)] - lp_vec[int(wt_id)])
            preds[v_i] = score_mm
            targets[v_i] = float(y_dms)

        # Strictly signed Spearman rho (log P(mut) - log P(wt) vs DMS fitness, ZERO abs()!)
        rho = float(spearman_corr(preds, targets))
        local_rows.append(
            (
                a_idx,
                {
                    "dms_id": assay.dms_id,
                    "cluster_id": assay.cluster_id,
                    "fold_stratum": assay.fold_stratum,
                    "n_variants": len(assay.variants),
                    "windowed": bool(seq_len > max_win),
                    "spearman_rho": rho,
                },
            )
        )

    all_assay_rows = [rec for _, rec in gather_indexed_objects(local_rows)]
    all_rhos: list[float] = []
    by_stratum_vals: dict[str, list[float]] = defaultdict(list)
    by_cluster_vals: dict[str, list[float]] = defaultdict(list)

    for row in all_assay_rows:
        r_val = float(row["spearman_rho"])
        if not math.isfinite(r_val):
            continue
        all_rhos.append(r_val)
        by_stratum_vals[str(row["fold_stratum"])].append(r_val)
        by_cluster_vals[str(row["cluster_id"])].append(r_val)

    cluster_means = [float(np.mean(v)) for v in by_cluster_vals.values() if v]
    by_stratum_summary = {
        st: {
            "n_assays": len(vals),
            "spearman_mean": float(np.mean(vals)),
        }
        for st, vals in sorted(by_stratum_vals.items())
        if vals
    }
    uf_vals = by_stratum_vals.get("unseen_fold", [])
    sh_vals = by_stratum_vals.get("seen_homolog", [])
    un_vals = by_stratum_vals.get("unannotated", [])

    return {
        "proteingym_n_assays_ind": len(all_rhos),
        "proteingym_n_clusters_ind": len(cluster_means),
        "proteingym_overall_spearman_ind": float(np.mean(all_rhos)) if all_rhos else None,
        "proteingym_unseen_fold_spearman_ind": float(np.mean(uf_vals)) if uf_vals else None,
        "proteingym_seen_homolog_spearman_ind": float(np.mean(sh_vals)) if sh_vals else None,
        "proteingym_unannotated_spearman_ind": float(np.mean(un_vals)) if un_vals else None,
        "proteingym_cluster_mean_spearman_ind": float(np.mean(cluster_means)) if cluster_means else None,
        "proteingym_by_stratum_ind": by_stratum_summary,
        "proteingym_per_assay_ind": all_assay_rows,
    }


# --------------------------------------------------------------------------- #
# Checkpoint Verification, Caching, and Single-Checkpoint Orchestrator
# --------------------------------------------------------------------------- #


def _verify_file_sha256_if_sidecar_present(path: Path) -> str:
    """Compute `sha256_file(path)` and fail fast if `<path>.sha256` exists with a mismatching digest."""
    if not path.is_file():
        raise FileNotFoundError(f"Expected artifact not found: {path}")
    actual_sha = sha256_file(path)
    sidecar = path.with_name(f"{path.name}.sha256")
    if sidecar.is_file():
        parts = sidecar.read_text(encoding="utf-8").strip().split()
        if not parts:
            raise RuntimeError(f"Empty SHA-256 sidecar file: {sidecar}")
        expected_sha = parts[0].strip().lower()
        if expected_sha != actual_sha.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {path.name}: sidecar records {expected_sha}, actual file is {actual_sha}"
            )
    return actual_sha


def _load_verified_cache_doc(cache_path: Path, expected_cache_key: str) -> dict[str, Any] | None:
    sidecar = cache_path.with_name(f"{cache_path.name}.sha256")
    if not (cache_path.is_file() and sidecar.is_file()):
        return None
    try:
        actual = sha256_file(cache_path)
        parts = sidecar.read_text(encoding="utf-8").strip().split()
        if not parts or parts[0].strip().lower() != actual.lower():
            return None
        doc = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        isinstance(doc, dict)
        and doc.get("schema") in ACCEPTED_CHECKPOINT_EVAL_CACHE_SCHEMAS
        and doc.get("status") == "complete"
        and doc.get("cache_key") == expected_cache_key
        and isinstance(doc.get("metrics"), dict)
    ):
        return doc
    return None


def _find_checkpoint_path(checkpoints_dirs: Sequence[Path], run_ids: str | Sequence[str]) -> Path:
    cand_rids = (run_ids,) if isinstance(run_ids, str) else tuple(dict.fromkeys(str(r) for r in run_ids))
    for rid in cand_rids:
        found: list[Path] = []
        for cdir in checkpoints_dirs:
            cand = Path(cdir) / f"{rid}.ckpt.pt"
            if cand.is_file():
                found.append(cand)
        if found:
            if len(found) > 1:
                shas = {_verify_file_sha256_if_sidecar_present(p) for p in found}
                if len(shas) > 1:
                    raise RuntimeError(f"Conflicting checkpoint binaries found across --checkpoints-dir for {rid!r}")
            return found[0]
    primary = cand_rids[0] if cand_rids else "<empty>"
    raise FileNotFoundError(
        f"Checkpoint '{primary}.ckpt.pt' (or aliases {cand_rids[1:]}) not found in any --checkpoints-dir "
        f"({len(checkpoints_dirs)} scanned)"
    )


def verify_final_checkpoint(run_id: str, ckpt_path: Path, receipt: Mapping[str, Any]) -> tuple[int, int]:
    """Fail fast unless `ckpt_path` records `global_step` equal to the sealed receipt's `total_steps`."""
    total_steps = arena_receipt_total_steps(receipt)
    global_step = read_arena_checkpoint_global_step(ckpt_path)
    if global_step != total_steps:
        raise RuntimeError(
            f"Non-final checkpoint for {run_id}: {ckpt_path.name} records global_step={global_step}, "
            f"expected total_steps={total_steps} from the sealed receipt; resume the run to completion first"
        )
    return global_step, total_steps


def _resolve_model_spec_from_ckpt_or_receipt(
    ckpt_obj: Mapping[str, Any],
    receipt_obj: Mapping[str, Any] | None,
    expected_arch_family: str,
) -> ArenaModelSpec:
    raw_mspec: Mapping[str, Any] | None = None
    if isinstance(ckpt_obj.get("run_spec"), Mapping) and isinstance(ckpt_obj["run_spec"].get("model_spec"), Mapping):
        raw_mspec = ckpt_obj["run_spec"]["model_spec"]
    elif isinstance(ckpt_obj.get("model_spec"), Mapping):
        raw_mspec = ckpt_obj["model_spec"]
    elif (
        receipt_obj is not None
        and isinstance(receipt_obj.get("run_spec"), Mapping)
        and isinstance(receipt_obj["run_spec"].get("model_spec"), Mapping)
    ):
        raw_mspec = receipt_obj["run_spec"]["model_spec"]

    mspec = (
        ArenaModelSpec.from_dict(raw_mspec)
        if raw_mspec is not None
        else solve_arena_scale(expected_arch_family, FINALIST_SCALE_TIER)
    )
    exp_fam = canonicalize_arena_family(expected_arch_family)
    if mspec.arch_family != exp_fam:
        raise ValueError(
            f"Checkpoint model_spec arch_family {mspec.arch_family!r} != expected finalist {exp_fam!r}"
        )
    return mspec


@torch.no_grad()
def evaluate_single_checkpoint_independent_ddp(
    *,
    run_id: str,
    arch_family: str,
    seed: int,
    ckpt_path: Path,
    receipt_obj: Mapping[str, Any] | None,
    panels: IndependentHoldoutPanels,
    ctx: EvalDistContext,
    device: torch.device,
    cache_dir: Path | None,
    num_mlm_draws: int = 8,
    batch_size: int = 32,
    precision: str = "bf16",
    eval_seed: int = 20261209,
    score_secondary: bool = False,
) -> dict[str, Any]:
    """Evaluate one `(arch_family, seed)` checkpoint across the 4 independent panels with disk caching.

    With `score_secondary`, also scores the secondary selection-split unseen-fold panel.
    """
    ckpt_sha = _verify_file_sha256_if_sidecar_present(ckpt_path) if ctx.is_rank0 else ""
    ckpt_sha = str(broadcast_object_from_rank0(ckpt_sha, is_distributed=ctx.is_distributed))

    _, eval_cfg_sha = canonical_config_snapshot_and_sha256(
        {
            "panel_fingerprint_sha256": panels.panel_fingerprint_sha256,
            "num_mlm_draws": int(num_mlm_draws),
            "precision": str(precision),
            "eval_seed": int(eval_seed),
            "score_secondary": bool(score_secondary),
        }
    )
    cache_key = f"{ckpt_sha}:{eval_cfg_sha}"
    cache_file = (
        Path(cache_dir) / f"{slugify_token(run_id)}_{ckpt_sha[:12]}.eval.json"
        if cache_dir is not None
        else None
    )

    cached_metrics: dict[str, Any] | None = None
    if cache_file is not None and ctx.is_rank0:
        c_doc = _load_verified_cache_doc(cache_file, cache_key)
        if c_doc is not None:
            cached_metrics = dict(c_doc["metrics"])
    cached_metrics = broadcast_object_from_rank0(cached_metrics, is_distributed=ctx.is_distributed)
    if cached_metrics is not None:
        if ctx.is_rank0:
            print(f"[m2000-ind-eval] CACHE-HIT {run_id} (sha256={ckpt_sha[:12]}...)", flush=True)
        return cached_metrics

    t0 = time.perf_counter()
    ckpt_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt_raw, Mapping):
        raise RuntimeError(f"Unsupported checkpoint payload type {type(ckpt_raw).__name__} in {ckpt_path.name}")
    mspec = _resolve_model_spec_from_ckpt_or_receipt(ckpt_raw, receipt_obj, arch_family)

    raw_sd = ckpt_raw.get("model_state_dict") or ckpt_raw.get("state_dict") or ckpt_raw
    if not isinstance(raw_sd, Mapping):
        raise RuntimeError(f"Checkpoint {ckpt_path.name} has no valid state_dict mapping")
    cleaned_sd: dict[str, Any] = {}
    for k, v in raw_sd.items():
        ck = str(k)
        for pfx in ("module.", "_orig_mod."):
            if ck.startswith(pfx):
                ck = ck[len(pfx) :]
        cleaned_sd[ck] = v

    raw_model = PanModalArenaModel(mspec).to(device)
    raw_model.load_state_dict(cleaned_sd, strict=True)
    raw_model.eval()
    pcounts = count_arena_parameters(raw_model)

    # Panel 1: Independent Unseen-Fold Panel (`B_ext = 0` pure sequence)
    h_uf_raw, uf_cal, _, _ = _score_natural_split_ddp(
        raw_model,
        panels.panel1_unseen_fold_store,
        batch_size=batch_size,
        precision=precision,
        homolog_bank=None,
        split_cath_h=None,
        num_draws=num_mlm_draws,
        collect_logits=True,
        eval_seed=eval_seed,
    )
    assert uf_cal is not None
    h_uf_cal = float(uf_cal["calibrated_bits_per_tok"])
    t_ind_uf_opt = float(uf_cal["optimal_temperature"])
    delta_cal_ind = float(uf_cal["Delta_cal"])
    delta_h_univ_cal_ind = float(LOG2_20 - h_uf_cal)
    delta_h_univ_raw_ind = float(LOG2_20 - h_uf_raw)

    # Panel 2: Independent Unseen-Homolog / Global Natural Panel (`B_ext = 0` pure sequence)
    h_hom_raw, _, hom_lg, hom_tg = _score_natural_split_ddp(
        raw_model,
        panels.panel2_homolog_global_store,
        batch_size=batch_size,
        precision=precision,
        homolog_bank=None,
        split_cath_h=None,
        num_draws=num_mlm_draws,
        collect_logits=True,
        eval_seed=eval_seed,
    )
    h_hom_at_t_uf = _eval_bits_at_temperature_ddp(hom_lg, hom_tg, t_ind_uf_opt, device=device)
    delta_h_spec_cal_ind = float(h_uf_cal - h_hom_at_t_uf)
    delta_h_spec_raw_ind = float(h_uf_raw - h_hom_raw)

    # Panel 3: Independent Paired-3D & Pure-Sequence Long-Range Contact Panel
    p3_res = evaluate_panel3_contacts_and_3d_ddp(
        raw_model,
        panels.panel3_domains,
        ctx=ctx,
        num_mlm_draws=num_mlm_draws,
        precision=precision,
        eval_seed=eval_seed,
    )

    # Panel 4: Independent Functional DMS Benchmark (`proteingym_substitutions.json.gz`)
    p4_res = evaluate_panel4_proteingym_ddp(
        raw_model,
        panels.panel4_assays,
        ctx=ctx,
        batch_size=batch_size,
        precision=precision,
    )

    secondary_res: dict[str, float] = {}
    if score_secondary:
        h_sec_raw, sec_cal, _, _ = _score_natural_split_ddp(
            raw_model,
            panels.secondary_selection_uf_store,
            batch_size=batch_size,
            precision=precision,
            homolog_bank=None,
            split_cath_h=None,
            num_draws=num_mlm_draws,
            collect_logits=True,
            eval_seed=eval_seed,
        )
        assert sec_cal is not None
        h_sec_cal = float(sec_cal["calibrated_bits_per_tok"])
        secondary_res = {
            "H_secondary_selection_uf_raw": float(h_sec_raw),
            "H_secondary_selection_uf_cal": h_sec_cal,
            "delta_h_shared_cal_secondary_selection_uf": float(LOG2_20 - h_sec_cal),
        }

    del raw_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    metrics_out: dict[str, Any] = {
        "run_id": run_id,
        "arch_family": mspec.arch_family,
        "scale_tier": mspec.scale_tier,
        "seed": int(seed),
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "parameter_counts": pcounts,
        # Panel 1
        "H_ind_unseen_fold_raw": float(h_uf_raw),
        "H_ind_unseen_fold_cal": h_uf_cal,
        "T_ind_uf_opt": t_ind_uf_opt,
        "Delta_cal_ind": delta_cal_ind,
        "delta_h_univ_cal_ind": delta_h_univ_cal_ind,
        "delta_h_univ_raw_ind": delta_h_univ_raw_ind,
        # Panel 2
        "H_ind_homolog_raw": float(h_hom_raw),
        "H_ind_homolog_at_T_uf": float(h_hom_at_t_uf),
        "delta_h_spec_cal_ind": delta_h_spec_cal_ind,
        "delta_h_spec_raw_ind": delta_h_spec_raw_ind,
        # Panel 3 & Panel 4
        **p3_res,
        **p4_res,
        **secondary_res,
        "eval_wall_sec": round(time.perf_counter() - t0, 3),
    }

    if cache_file is not None and ctx.is_rank0:
        cache_payload = {
            "schema": CHECKPOINT_EVAL_CACHE_SCHEMA,
            "status": "complete",
            "cache_key": cache_key,
            "created_utc": _now_utc(),
            "metrics": metrics_out,
        }
        atomic_write_json_with_sha256(cache_file, cache_payload)
    if ctx.is_distributed:
        dist.barrier()

    if ctx.is_rank0:
        print(
            f"[m2000-ind-eval] DONE {run_id} in {metrics_out['eval_wall_sec']:.2f}s | "
            f"dh_univ_ind={delta_h_univ_cal_ind:.4f} | P@L_ind={metrics_out['lr_contact_p_at_l_ind']:.4f} | "
            f"PG_rho_ind={metrics_out['proteingym_overall_spearman_ind']:.4f}",
            flush=True,
        )
    return metrics_out


# --------------------------------------------------------------------------- #
# Selection Receipt Scanning & 3-Seed Statistical Aggregators
# --------------------------------------------------------------------------- #


def _receipt_matches_finalist_and_seed(doc: Mapping[str, Any], arch_family: str, seed: int) -> bool:
    """Verify whether a completed `ARENA_RUN_RECEIPT_SCHEMA` payload matches `(arch_family, M2000, 35m_iso_active, seed)`."""
    if doc.get("schema") != ARENA_RUN_RECEIPT_SCHEMA or doc.get("status") != "complete":
        return False
    rspec = doc.get("run_spec")
    if not isinstance(rspec, Mapping):
        return False
    if str(rspec.get("natural_arm_id") or "") != "M2000":
        return False
    try:
        if int(rspec.get("seed", -1)) != int(seed):
            return False
    except (TypeError, ValueError):
        return False
    mspec = rspec.get("model_spec")
    if not isinstance(mspec, Mapping):
        return False
    if str(mspec.get("scale_tier") or "") != FINALIST_SCALE_TIER:
        return False
    try:
        rec_fam = canonicalize_arena_family(str(mspec.get("arch_family") or ""))
    except ValueError:
        return False
    return rec_fam == arch_family


def load_verified_finalist_receipts(
    runs_dirs: Sequence[Path],
    seeds: Sequence[int],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Scan one or more `--runs-dir` paths for verified Natural M=2000 finalist receipts (canonical or legacy IDs)."""
    seed_tup = parse_seeds_arg(seeds)
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for fin in NATURAL_M2000_TOP3_FINALISTS:
        for s in seed_tup:
            cand_rids = candidate_finalist_run_ids(fin.arch_family, s)
            candidates: list[Path] = []
            matched_rid: str | None = None
            for cand_rid in cand_rids:
                hits_for_rid: list[Path] = []
                for rdir in runs_dirs:
                    p = Path(rdir) / f"{cand_rid}.json"
                    if p.is_file():
                        hits_for_rid.append(p)
                if hits_for_rid:
                    candidates = hits_for_rid
                    matched_rid = cand_rid
                    break

            if not candidates:
                # Fallback metadata scan across *.json in runs_dirs (e.g. s2_m2000_ms3_* custom run_ids)
                for rdir in runs_dirs:
                    rpath = Path(rdir)
                    if not rpath.is_dir():
                        continue
                    for jp in sorted(rpath.glob("*.json")):
                        try:
                            raw_doc = json.loads(jp.read_text(encoding="utf-8"))
                        except Exception:
                            continue
                        if isinstance(raw_doc, dict) and _receipt_matches_finalist_and_seed(
                            raw_doc, fin.arch_family, int(s)
                        ):
                            candidates.append(jp)
                            if matched_rid is None:
                                matched_rid = str(raw_doc.get("run_id") or jp.stem)

            if not candidates:
                primary_rid = cand_rids[0]
                raise FileNotFoundError(
                    f"Selection receipt '{primary_rid}.json' (or legacy aliases {cand_rids[1:]}) "
                    f"not found in any --runs-dir ({len(runs_dirs)} scanned)"
                )

            chosen_doc: dict[str, Any] | None = None
            chosen_cfg_sha: str | None = None
            for p in candidates:
                _verify_file_sha256_if_sidecar_present(p)
                doc = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(doc, dict) or doc.get("schema") != ARENA_RUN_RECEIPT_SCHEMA:
                    raise RuntimeError(f"Invalid arena run receipt schema in {p.name}")
                if doc.get("status") != "complete":
                    raise RuntimeError(f"Receipt {p.name} has status={doc.get('status')!r}, expected 'complete'")
                c_sha = str(doc.get("config_sha256") or "")
                if chosen_doc is None:
                    chosen_doc = doc
                    chosen_cfg_sha = c_sha
                elif chosen_cfg_sha and c_sha and chosen_cfg_sha != c_sha:
                    raise RuntimeError(
                        f"Conflicting config_sha256 across --runs-dir for {matched_rid!r}: {chosen_cfg_sha} vs {c_sha}"
                    )
            assert chosen_doc is not None
            out[(fin.arch_family, int(s))] = chosen_doc
    return out


def extract_selection_metrics_from_receipt(rec: Mapping[str, Any]) -> dict[str, float | None]:
    """Extract canonical `final_milestone` & window metrics from a completed training receipt."""
    ms_list = list(rec.get("milestones") or [])
    fin = rec.get("final_milestone") or (ms_list[-1] if ms_list else {})
    win = rec.get("generalization_window_fit") or {}
    row: dict[str, float | None] = {}
    for k in SELECTION_SUMMARY_METRICS:
        if k == "E_gen_epochs":
            row[k] = _opt_float(win.get("E_gen_epochs"))
        elif k == "wall_sec":
            row[k] = _opt_float(rec.get("wall_sec"))
        else:
            row[k] = _opt_float(fin.get(k))
    return row


def summarize_seed_values(
    seed_to_val: Mapping[int, float | None],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Compute `mean`, `std` (sample `ddof=1`), `pop_std` (`ddof=0`), `sem`, `min`, `max`, and `per_seed`."""
    per_seed = {str(int(s)): _opt_float(seed_to_val.get(int(s))) for s in seeds}
    vals = [v for v in (per_seed[str(int(s))] for s in seeds) if v is not None]
    if not vals:
        return {
            "n_seeds": 0,
            "mean": None,
            "std": None,
            "sample_std": None,
            "pop_std": None,
            "sem": None,
            "min": None,
            "max": None,
            "per_seed": per_seed,
        }
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    sample_std = float(np.std(arr, ddof=1)) if n >= 2 else 0.0
    pop_std = float(np.std(arr, ddof=0))
    sem = float(sample_std / math.sqrt(float(n))) if n >= 2 else 0.0
    return {
        "n_seeds": n,
        "mean": float(np.mean(arr)),
        "std": sample_std,
        "sample_std": sample_std,
        "pop_std": pop_std,
        "sem": sem,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_seed": per_seed,
    }


def summarize_paired_seed_differences(
    model_a_by_seed: Mapping[int, Mapping[str, Any]],
    model_b_by_seed: Mapping[int, Mapping[str, Any]],
    metric_keys: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """Compute paired seed-by-seed differences `model_a(seed) - model_b(seed)` across `metric_keys`.

    Besides the difference statistics, each entry records `n_seeds_first_better` along the metric's quality direction
    (None where the metric has none) and, as a noise reference, each model's own sample sd across seeds.
    """
    out: dict[str, dict[str, Any]] = {}
    for m_key in metric_keys:
        diff_by_seed: dict[int, float | None] = {}
        a_vals: dict[int, float | None] = {}
        b_vals: dict[int, float | None] = {}
        for s in seeds:
            va = _opt_float((model_a_by_seed.get(int(s)) or {}).get(m_key))
            vb = _opt_float((model_b_by_seed.get(int(s)) or {}).get(m_key))
            a_vals[int(s)] = va
            b_vals[int(s)] = vb
            diff_by_seed[int(s)] = (va - vb) if (va is not None and vb is not None) else None
        stats = summarize_seed_values(diff_by_seed, seeds)
        valid_diffs = [v for v in diff_by_seed.values() if v is not None]
        stats["n_seeds_positive"] = int(sum(1 for d in valid_diffs if d > 0.0)) if valid_diffs else 0
        stats["all_seeds_positive"] = bool(valid_diffs) and all(d > 0.0 for d in valid_diffs)
        direction = metric_better_direction(m_key)
        stats["better_direction"] = None if direction is None else ("higher" if direction > 0 else "lower")
        stats["n_seeds_first_better"] = (
            None if direction is None else int(sum(1 for d in valid_diffs if direction * d > 0.0))
        )
        for field, vals in (("first_model_seed_sd", a_vals), ("second_model_seed_sd", b_vals)):
            model_stats = summarize_seed_values(vals, seeds)
            stats[field] = model_stats["sample_std"] if model_stats["n_seeds"] >= 2 else None
        out[m_key] = stats
    return out


def build_3seed_comparison_table(
    rows_by_model_and_seed: Mapping[str, Mapping[int, Mapping[str, Any]]],
    metric_keys: Sequence[str],
    seeds: Sequence[int],
    *,
    resolved_run_ids: Mapping[tuple[str, int], str] | None = None,
) -> dict[str, Any]:
    """Assemble per-model 3-seed statistics + paired seed-wise differences vs `sota_aido_moe` and `engram - no_engram`."""
    sota_by_seed = rows_by_model_and_seed["sota_aido_moe"]
    champ_no_eng = rows_by_model_and_seed["isd_champion_moe_attnres_se3"]
    champ_eng = rows_by_model_and_seed["isd_champion_moe_engram_attnres_se3"]

    by_model: dict[str, Any] = {}
    for fin in NATURAL_M2000_TOP3_FINALISTS:
        fam = fin.arch_family
        m_seed_rows = rows_by_model_and_seed[fam]
        metrics_agg: dict[str, Any] = {}
        for m_key in metric_keys:
            metrics_agg[m_key] = summarize_seed_values(
                {int(s): _opt_float(m_seed_rows[int(s)].get(m_key)) for s in seeds},
                seeds,
            )
        run_ids_map: dict[str, str] = {}
        for s in seeds:
            si = int(s)
            if resolved_run_ids is not None and (fam, si) in resolved_run_ids:
                run_ids_map[str(si)] = str(resolved_run_ids[(fam, si)])
            elif m_seed_rows.get(si, {}).get("run_id"):
                run_ids_map[str(si)] = str(m_seed_rows[si]["run_id"])
            else:
                run_ids_map[str(si)] = resolve_finalist_run_id(fam, si)

        by_model[fam] = {
            "arch_family": fam,
            "arch_label": fin.arch_label,
            "cohort": fin.cohort,
            "run_ids_by_seed": run_ids_map,
            "metrics": metrics_agg,
            "delta_vs_sota_aido_moe": summarize_paired_seed_differences(
                m_seed_rows, sota_by_seed, metric_keys, seeds
            ),
        }

    paired_contrasts = {
        "isd_champion_moe_attnres_se3_minus_sota_aido_moe": summarize_paired_seed_differences(
            champ_no_eng, sota_by_seed, metric_keys, seeds
        ),
        "isd_champion_moe_engram_attnres_se3_minus_sota_aido_moe": summarize_paired_seed_differences(
            champ_eng, sota_by_seed, metric_keys, seeds
        ),
        "engram_minus_no_engram": summarize_paired_seed_differences(
            champ_eng, champ_no_eng, metric_keys, seeds
        ),
    }
    return {
        "seeds": [int(s) for s in seeds],
        "n_seeds": len(seeds),
        "by_model": by_model,
        "paired_seed_differences": paired_contrasts,
    }


def run_independent_eval_and_summarize(
    *,
    runs_dirs: Sequence[Path],
    checkpoints_dirs: Sequence[Path],
    natural_bundle_dir: Path,
    open_audit_dir: Path,
    unseen_fold_panel_meta: Path,
    out_json: Path,
    cache_dir: Path | None = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    num_mlm_draws: int = 8,
    batch_size: int = 32,
    precision: str = "bf16",
    eval_seed: int = 20261209,
    preferred_device: str | None = None,
) -> dict[str, Any]:
    """Execute DDP-parallel independent held-out evaluation across all 3 models x seeds and write summary JSON.

    Every checkpoint must be final (`global_step` equal to its sealed receipt's `total_steps`); this is verified for
    all checkpoints before any is scored.
    """
    seed_tup = parse_seeds_arg(seeds)
    eff_cache_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(out_json).with_name(f"{Path(out_json).stem}.cache")
    )

    ctx, device, owns_pg = init_standalone_eval_dist(
        preferred_device=preferred_device,
        timeout_minutes=20,
    )
    try:
        t_start = time.perf_counter()
        if ctx.is_rank0:
            eff_cache_dir.mkdir(parents=True, exist_ok=True)
        if ctx.is_distributed:
            dist.barrier()

        receipts_map = load_verified_finalist_receipts(runs_dirs, seed_tup)

        # Resolve and verify every checkpoint as final before any panel is built or scored.
        eval_plan: list[tuple[FinalistSpec, int, dict[str, Any], str, Path, int, int]] = []
        for fin in NATURAL_M2000_TOP3_FINALISTS:
            for s in seed_tup:
                rec = receipts_map[(fin.arch_family, int(s))]
                actual_rid = str(rec.get("run_id") or resolve_finalist_run_id(fin.arch_family, s))
                ckpt_cands = (actual_rid, *candidate_finalist_run_ids(fin.arch_family, s))
                ckpt_path = _find_checkpoint_path(checkpoints_dirs, ckpt_cands)
                ckpt_step, total_steps = verify_final_checkpoint(actual_rid, ckpt_path, rec)
                eval_plan.append((fin, int(s), rec, actual_rid, ckpt_path, ckpt_step, total_steps))

        panels = build_independent_holdout_panels(natural_bundle_dir, open_audit_dir, unseen_fold_panel_meta)

        if ctx.is_rank0:
            p1_n = panels.disjointness_audit["panel1_independent_unseen_fold"]["n_post_filter"]
            p2_n = panels.disjointness_audit["panel2_independent_unseen_homolog_and_global_natural"]["n_post_filter"]
            p3_n = panels.disjointness_audit["panel3_independent_paired_3d_and_contacts"]["n_post_filter"]
            p4_n = panels.disjointness_audit["panel4_independent_proteingym_dms"]["n_post_filter"]
            n_sec = panels.disjointness_audit["secondary_selection_split_unseen_fold"]["n_sequences"]
            n_forb = panels.disjointness_audit["selection_exclusion_sources"]["n_forbidden_selection_shas_total"]
            print(
                f"[m2000-ind-eval] Built strictly disjoint independent panels "
                f"(forbidden_selection_shas={n_forb}, panel1_uf={p1_n}, panel2_hom_glob={p2_n}, "
                f"panel3_3d={p3_n}, panel4_pg_assays={p4_n}, secondary_selection_uf={n_sec}; "
                f"world_size={ctx.world_size})",
                flush=True,
            )

        selection_rows: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        independent_rows: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        resolved_rids: dict[tuple[str, int], str] = {}
        per_checkpoint_records: list[dict[str, Any]] = []

        for fin, s, rec, actual_rid, ckpt_path, ckpt_step, total_steps in eval_plan:
            resolved_rids[(fin.arch_family, s)] = actual_rid
            selection_rows[fin.arch_family][s] = extract_selection_metrics_from_receipt(rec)
            ind_res = evaluate_single_checkpoint_independent_ddp(
                run_id=actual_rid,
                arch_family=fin.arch_family,
                seed=s,
                ckpt_path=ckpt_path,
                receipt_obj=rec,
                panels=panels,
                ctx=ctx,
                device=device,
                cache_dir=eff_cache_dir,
                num_mlm_draws=num_mlm_draws,
                batch_size=batch_size,
                precision=precision,
                eval_seed=eval_seed,
                score_secondary=s != FINALIST_SELECTION_SEED,
            )
            ind_res = {**ind_res, "checkpoint_global_step": ckpt_step, "checkpoint_total_steps": total_steps}
            independent_rows[fin.arch_family][s] = ind_res
            per_checkpoint_records.append(ind_res)

        secondary_seeds = tuple(s for s in seed_tup if s != FINALIST_SELECTION_SEED)

        selection_table = build_3seed_comparison_table(
            selection_rows,
            SELECTION_SUMMARY_METRICS,
            seed_tup,
            resolved_run_ids=resolved_rids,
        )
        independent_table = build_3seed_comparison_table(
            independent_rows,
            INDEPENDENT_SUMMARY_METRICS,
            seed_tup,
            resolved_run_ids=resolved_rids,
        )
        secondary_table: dict[str, Any] | None = None
        if secondary_seeds:
            secondary_table = {
                **build_3seed_comparison_table(
                    independent_rows,
                    SECONDARY_SUMMARY_METRICS,
                    secondary_seeds,
                    resolved_run_ids=resolved_rids,
                ),
                "caveat": SECONDARY_SELECTION_UF_CAVEAT,
            }

        cfg_snapshot = {
            "finalists": [f.arch_family for f in NATURAL_M2000_TOP3_FINALISTS],
            "scale_tier": FINALIST_SCALE_TIER,
            "natural_arm_id": "M2000",
            "seeds": [int(s) for s in seed_tup],
            "finalist_selection_seed": FINALIST_SELECTION_SEED,
            "min_unseen_fold_panel_chains": MIN_UNSEEN_FOLD_PANEL_CHAINS,
            "num_mlm_draws": int(num_mlm_draws),
            "batch_size": int(batch_size),
            "precision": str(precision),
            "eval_seed": int(eval_seed),
            "panel_fingerprint_sha256": panels.panel_fingerprint_sha256,
        }
        prov = collect_runtime_provenance(cfg_snapshot, repo_root=REPO_ROOT)

        summary_payload: dict[str, Any] = {
            "schema": SUMMARY_SCHEMA,
            "status": "complete",
            "generated_utc": _now_utc(),
            "git_commit": prov["git_commit"],
            "config_sha256": prov["config_sha256"],
            "provenance": prov,
            "eval_config": cfg_snapshot,
            "disjointness_audit": panels.disjointness_audit,
            "selection_split_3seed_summary": selection_table,
            "independent_holdout_3seed_summary": independent_table,
            "secondary_selection_split_unseen_fold_summary": secondary_table,
            "per_checkpoint_independent_evaluations": per_checkpoint_records,
            "total_eval_wall_sec": round(time.perf_counter() - t_start, 3),
        }
        assert_no_forbidden_infra_strings(summary_payload, label="natural_m2000_top3_multiseed_independent_summary")

        if ctx.is_rank0:
            atomic_write_json_with_sha256(Path(out_json), summary_payload)
            print(
                f"[m2000-ind-eval] Wrote verified 3-seed summary receipt to {out_json}",
                flush=True,
            )
        if ctx.is_distributed:
            dist.barrier()
        return summary_payload
    finally:
        cleanup_standalone_eval_dist(owns_pg)


# --------------------------------------------------------------------------- #
# CLI Entrypoint
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Natural M=2000 Top-3 Finalists 3-Seed Queue Builder & Independent Held-Out DDP Evaluator"
    )
    p.add_argument(
        "--build-3seed-queue-json",
        type=Path,
        default=None,
        help="Write canonical 3-seed Natural M=2000 (35m_iso_active) queue JSON (+ .sha256) and exit",
    )
    p.add_argument(
        "--eval-independent-and-summarize",
        action="store_true",
        help="Run DDP-parallel strictly independent held-out evaluation and write 3-seed summary JSON",
    )
    p.add_argument(
        "--runs-dir",
        type=Path,
        action="append",
        nargs="+",
        default=None,
        help="Directory (or multiple directories) containing Natural M=2000 training receipts (<run_id>.json)",
    )
    p.add_argument(
        "--checkpoints-dir",
        type=Path,
        action="append",
        nargs="+",
        default=None,
        help="Directory (or multiple directories) containing <run_id>.ckpt.pt checkpoints",
    )
    p.add_argument(
        "--natural-bundle-dir",
        type=Path,
        default=None,
        help="Natural bundle the finalists were trained on (splits/, benchmarks/, bundle_manifest.json, "
        "decontamination_audit_receipt.json)",
    )
    p.add_argument(
        "--open-audit-dir",
        type=Path,
        default=None,
        help="OpenAuditBundle directory (splits/{unseen_homolog.jsonl,paired_3d_panel.jsonl,panel_3d_coords.npz})",
    )
    p.add_argument(
        "--unseen-fold-panel-meta",
        type=Path,
        default=None,
        help="Panel-1 domain metadata JSON with `domains[].{sequence,cath_topology}` "
        "(the multimodal 3D bundle's benchmarks/unseen_fold_contacts_meta.json)",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Incremental per-checkpoint SHA-256 disk cache directory",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_SUMMARY_OUT_JSON,
        help=f"Output summary JSON path (+ .sha256 sidecar; default: {DEFAULT_SUMMARY_OUT_JSON})",
    )
    p.add_argument(
        "--seeds",
        type=str,
        default="20261207,20261217,20261227",
        help="Comma-separated training seeds (default: 20261207,20261217,20261227)",
    )
    p.add_argument("--num-mlm-draws", type=int, default=8, help="Deterministic MLM-15%% draws per sequence (default: 8)")
    p.add_argument("--batch-size", type=int, default=32, help="Per-rank evaluation batch size (default: 32)")
    p.add_argument("--precision", type=str, default="bf16", choices=("bf16", "fp32"))
    p.add_argument("--eval-seed", type=int, default=20261209, help="Deterministic evaluation mask seed")
    p.add_argument("--device", type=str, default=None, help="Optional explicit device override (e.g. cpu, cuda:0)")
    p.add_argument("--gpus", type=str, default=None, help="Optional comma-separated GPU IDs for torchrun autospawn")
    p.add_argument("--single-gpu", action="store_true", help="Disable automatic multi-GPU torchrun spawn")
    p.add_argument("--no-multi-gpu", action="store_true", help="Alias for --single-gpu")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    seeds = parse_seeds_arg(args.seeds)

    if args.build_3seed_queue_json is not None:
        doc = write_natural_m2000_3seed_queue_json(args.build_3seed_queue_json, seeds=seeds)
        print(
            f"[m2000-ind-eval] Wrote {doc['n_runs']} Natural M=2000 3-seed queue runs to {args.build_3seed_queue_json}",
            flush=True,
        )
        if not args.eval_independent_and_summarize:
            return 0

    if not args.eval_independent_and_summarize:
        raise ValueError("Specify --build-3seed-queue-json and/or --eval-independent-and-summarize")

    runs_dirs = _flatten_path_args(args.runs_dir)
    ckpt_dirs = _flatten_path_args(args.checkpoints_dir)
    if not runs_dirs:
        raise ValueError("--runs-dir is required for --eval-independent-and-summarize")
    if not ckpt_dirs:
        raise ValueError("--checkpoints-dir is required for --eval-independent-and-summarize")
    if args.natural_bundle_dir is None:
        raise ValueError("--natural-bundle-dir is required for --eval-independent-and-summarize")
    if args.open_audit_dir is None:
        raise ValueError("--open-audit-dir is required for --eval-independent-and-summarize")
    if args.unseen_fold_panel_meta is None:
        raise ValueError("--unseen-fold-panel-meta is required for --eval-independent-and-summarize")
    if args.out_json is None:
        raise ValueError("--out-json is required for --eval-independent-and-summarize")

    rc_spawn = maybe_autospawn_torchrun(raw_argv, script_path=Path(__file__).resolve())
    if rc_spawn is not None:
        return int(rc_spawn)

    run_independent_eval_and_summarize(
        runs_dirs=runs_dirs,
        checkpoints_dirs=ckpt_dirs,
        natural_bundle_dir=Path(args.natural_bundle_dir),
        open_audit_dir=Path(args.open_audit_dir),
        unseen_fold_panel_meta=Path(args.unseen_fold_panel_meta),
        out_json=Path(args.out_json),
        cache_dir=args.cache_dir,
        seeds=seeds,
        num_mlm_draws=int(args.num_mlm_draws),
        batch_size=int(args.batch_size),
        precision=str(args.precision),
        eval_seed=int(args.eval_seed),
        preferred_device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
