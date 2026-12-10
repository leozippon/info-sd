#!/usr/bin/env python3
"""Section 3.2 Main-Study Full AlphaFold 3 Re-Evaluation: Inventory, Deduplicate & Stage Shards.

Strictly read-only on ``manuscript/`` and ``results/``! Extracts every valid canonical 20-AA
generated protein sequence across all original 84-model main-study pools (R1–R3 & R5–R6:
unconditional generation, 8-domain conditioned generation, local infilling / homologous
continuation, post-training SFT/DPO/RL, and R3 generated mutation pairs), preserves full
provenance (``rung``, ``task``, ``pool_id``, ``model_id``, ``domain_or_condition``,
``sample_id``, and legacy ``ESMFold2`` ``pLDDT/pTM/TM-score``), deduplicates by exact
canonical AA20 ``sequence_sha256`` against all already-completed AF3 score caches, and writes
XLA-bucket + O(L^2)-balanced shards ready for H100 sweeping with ``run_af3_batch.py``.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import write_json_with_sha256
from src.infosd.supply_demand.generation_eval import (
    assign_af3_length_bucket,
    is_canonical_aa20,
    sequence_shannon_entropy_bits,
)

MAIN_STUDY_AF3_MANIFEST_SCHEMA = "s3_2_main_study_af3_manifest_v1"
DEFAULT_BUCKETS: tuple[int, ...] = (128, 256, 384, 512, 768, 1024)
MIN_VALID_LEN: int = 16
MAX_VALID_LEN: int = 1024


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("ascii")).hexdigest()


def _safe_float(val: Any) -> float | None:
    if val is None or val == "" or val == "NA" or val == "nan":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _norm_plddt(val: Any) -> float | None:
    f = _safe_float(val)
    if f is None:
        return None
    if 0.0 < f <= 1.0:
        f *= 100.0
    if 0.0 <= f <= 100.0 + 1e-4:
        return min(100.0, max(0.0, f))
    return None


def _extract_legacy_scores(doc: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    plddt = None
    for k in ("mean_ca_plddt", "plddt_mean", "plddt", "esmfold2_plddt", "mean_plddt", "mean_ca_plddt_0_100"):
        if k in doc and doc[k] is not None:
            plddt = _norm_plddt(doc[k])
            if plddt is not None:
                break
    ptm = None
    for k in ("ptm", "esmfold2_ptm", "ptm_0_1"):
        if k in doc and doc[k] is not None:
            ptm = _safe_float(doc[k])
            if ptm is not None:
                break
    tm = None
    for k in ("tm_score", "tm_score_to_target_wt", "tm_score_to_parent", "backbone_sc_tm", "esmfold2_tm_score"):
        if k in doc and doc[k] is not None:
            tm = _safe_float(doc[k])
            if tm is not None:
                break
    return plddt, ptm, tm


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except json.JSONDecodeError:
                continue


def load_existing_af3_caches(
    cache_roots: Sequence[Path],
    extra_jsonl_paths: Sequence[Path] = (),
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load all already-completed AF3 confidence receipts keyed strictly by ``sequence_sha256``."""
    jsonl_files: list[Path] = []
    seen_p: set[Path] = set()
    for root in cache_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("af3_scores*.jsonl")):
            rp = p.resolve()
            if rp not in seen_p and rp.is_file():
                seen_p.add(rp)
                jsonl_files.append(rp)
    for ep in extra_jsonl_paths:
        rp = ep.resolve()
        if rp not in seen_p and rp.is_file():
            seen_p.add(rp)
            jsonl_files.append(rp)

    by_sha: dict[str, dict[str, Any]] = {}
    file_stats: list[dict[str, Any]] = []
    for fp in jsonl_files:
        n_ok = 0
        n_new = 0
        for rec in _iter_jsonl(fp):
            plddt = _norm_plddt(rec.get("plddt") if rec.get("plddt") is not None else rec.get("mean_atom_plddt"))
            ptm = _safe_float(rec.get("ptm"))
            if plddt is None or ptm is None:
                continue
            sha = str(rec.get("sequence_sha256") or "").strip().lower()
            if not sha and isinstance(rec.get("sequence"), str) and rec["sequence"].strip():
                sha = canonical_seq_sha256(rec["sequence"])
            if len(sha) != 64:
                continue
            n_ok += 1
            if sha not in by_sha:
                n_new += 1
                by_sha[sha] = {
                    "sequence_sha256": sha,
                    "seq_id": str(rec.get("seq_id") or ""),
                    "af3_job_name": str(rec.get("af3_job_name") or ""),
                    "length": int(rec.get("length") or rec.get("n_ca_residues") or 0),
                    "plddt": float(plddt),
                    "mean_atom_plddt": float(_norm_plddt(rec.get("mean_atom_plddt")) or plddt),
                    "mean_ca_plddt": _norm_plddt(rec.get("mean_ca_plddt")),
                    "ptm": float(ptm),
                    "ranking_score": _safe_float(rec.get("ranking_score")),
                    "fraction_disordered": _safe_float(rec.get("fraction_disordered")),
                    "has_clash": rec.get("has_clash"),
                    "source_af3_cache": str(fp),
                }
        file_stats.append({"file": str(fp), "n_valid_rows": n_ok, "n_new_unique_sha": n_new})
    return by_sha, file_stats


def _load_tsv_structure_map(tsv_path: Path) -> dict[str, tuple[float | None, float | None]]:
    """Load ``sequence_sha256 -> (plddt, ptm)`` from objective_tuned TSV tables."""
    out: dict[str, tuple[float | None, float | None]] = {}
    if not tsv_path.is_file():
        return out
    with tsv_path.open("r", encoding="utf-8", errors="replace") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    if not lines:
        return out
    reader = csv.DictReader(lines, delimiter="\t")
    for row in reader:
        sha = str(row.get("sequence_sha256") or "").strip().lower()
        if len(sha) != 64:
            continue
        plddt = _norm_plddt(row.get("mean_ca_plddt_0_100") or row.get("mean_ca_plddt") or row.get("plddt"))
        ptm = _safe_float(row.get("ptm_0_1") or row.get("ptm"))
        if sha not in out or (out[sha][0] is None and plddt is not None):
            out[sha] = (plddt, ptm)
    return out


def _load_folded_index_by_id_and_sha(
    folded_dir: Path,
) -> tuple[dict[str, tuple[float | None, float | None, float | None]], dict[str, tuple[float | None, float | None, float | None]]]:
    by_id: dict[str, tuple[float | None, float | None, float | None]] = {}
    by_sha: dict[str, tuple[float | None, float | None, float | None]] = {}
    if not folded_dir.is_dir():
        return by_id, by_sha
    for fp in sorted(folded_dir.rglob("*.jsonl")):
        for doc in _iter_jsonl(fp):
            scores = _extract_legacy_scores(doc)
            if scores[0] is None and scores[1] is None:
                continue
            sid = str(doc.get("attempt_id") or doc.get("seq_id") or doc.get("id") or "").strip()
            sha = str(doc.get("sequence_sha256") or "").strip().lower()
            if sid and sid not in by_id:
                by_id[sid] = scores
            if len(sha) == 64 and sha not in by_sha:
                by_sha[sha] = scores
    return by_id, by_sha


def extract_all_main_study_sequences(
    repo_root: Path,
    *,
    min_len: int = MIN_VALID_LEN,
    max_len: int = MAX_VALID_LEN,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]:
    """Scan all R1–R3 & R5–R6 main-study generation pools (strictly read-only).

    Returns ``(provenance_records, unique_seq_by_sha, skip_counts)``.
    """
    records: list[dict[str, Any]] = []
    unique_seq_by_sha: dict[str, str] = {}
    skip_counts: Counter[str] = Counter()

    def _add(
        *,
        seq_raw: Any,
        rung: str,
        task: str,
        pool_id: str,
        model_id: str,
        domain_or_condition: str,
        sample_id: str,
        legacy_plddt: float | None,
        legacy_ptm: float | None,
        legacy_tm: float | None,
        source_file: Path,
    ) -> None:
        if not isinstance(seq_raw, str):
            skip_counts["non_string_sequence"] += 1
            return
        seq = seq_raw.strip().upper()
        if not seq:
            skip_counts["empty_sequence"] += 1
            return
        if not is_canonical_aa20(seq):
            skip_counts["non_canonical_aa"] += 1
            return
        if len(seq) < int(min_len):
            skip_counts["too_short"] += 1
            return
        if len(seq) > int(max_len):
            skip_counts["too_long"] += 1
            return
        sha = canonical_seq_sha256(seq)
        unique_seq_by_sha.setdefault(sha, seq)
        try:
            rel_src = str(source_file.relative_to(repo_root))
        except ValueError:
            rel_src = str(source_file)
        records.append(
            {
                "rung": rung,
                "task": task,
                "pool_id": pool_id,
                "model_id": model_id,
                "domain_or_condition": domain_or_condition,
                "sample_id": sample_id,
                "sequence_sha256": sha,
                "length": len(seq),
                "H_seq": round(sequence_shannon_entropy_bits(seq), 5),
                "legacy_esmfold_plddt": legacy_plddt,
                "legacy_esmfold_ptm": legacy_ptm,
                "legacy_tm_score": legacy_tm,
                "source_file": rel_src,
            }
        )

    uy = repo_root / "results/extensions/unified_yardstick_20261124"

    # ------------------------------------------------------------------ #
    # 1. R5 / Exp 4.1 Unconditional Generation (84-model main study)
    # ------------------------------------------------------------------ #
    # 1a. Original 17 main-study arms (results/R6/generation_evidence_20260905)
    gen_ev_dir = repo_root / "results/R6/generation_evidence_20260905/analysis/esmfold2_20260920012718"
    if gen_ev_dir.is_dir():
        for fp in sorted(gen_ev_dir.glob("*/grouped_annotated_attempts.jsonl")):
            arm_dir = fp.parent.name
            for doc in _iter_jsonl(fp):
                plddt, ptm, tm = _extract_legacy_scores(doc)
                cond = str(doc.get("condition") or "unconditioned")
                _add(
                    seq_raw=doc.get("sequence"),
                    rung="R5",
                    task="unconditional_generation" if cond == "unconditioned" else "conditioned_generation_legacy",
                    pool_id="r5_exp4_1_gen_evidence_20260905",
                    model_id=str(doc.get("arm") or arm_dir),
                    domain_or_condition=f"{cond}|{doc.get('class_key') or ''}".strip("|"),
                    sample_id=str(doc.get("id") or ""),
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )

    # 1b. ProGen3-3B (results/R6/progen3_generation_20260905)
    pg3_fp = repo_root / "results/R6/progen3_generation_20260905/analysis/20260904232436_00129607e3c7/annotated_attempts.jsonl"
    if pg3_fp.is_file():
        for doc in _iter_jsonl(pg3_fp):
            plddt, ptm, tm = _extract_legacy_scores(doc)
            cond = str(doc.get("condition") or "unconditioned")
            _add(
                seq_raw=doc.get("sequence"),
                rung="R5",
                task="unconditional_generation" if cond == "unconditioned" else "conditioned_generation_legacy",
                pool_id="r5_exp4_1_progen3_3b_20260905",
                model_id=str(doc.get("arm") or "progen3-3b"),
                domain_or_condition=f"{cond}|{doc.get('class_key') or ''}".strip("|"),
                sample_id=str(doc.get("id") or ""),
                legacy_plddt=plddt,
                legacy_ptm=ptm,
                legacy_tm=tm,
                source_file=pg3_fp,
            )

    # 1c. Unified Exp 4.1 pools (progen3-219m/339m/762m/1b, markov_order4, natural_fragments)
    generation_evidence_pools_dir = uy / "exp4_1_pools"
    if generation_evidence_pools_dir.is_dir():
        fold_by_sha_41: dict[str, tuple[float | None, float | None, float | None]] = {}
        for fp in sorted(generation_evidence_pools_dir.glob("*_esmfold2_*.jsonl")):
            for doc in _iter_jsonl(fp):
                seq = str(doc.get("sequence") or "").strip().upper()
                if seq and is_canonical_aa20(seq):
                    fold_by_sha_41[canonical_seq_sha256(seq)] = _extract_legacy_scores(doc)
        for fp in sorted(generation_evidence_pools_dir.glob("*_pool_*.jsonl")):
            model_guess = fp.stem.replace("_pool_800", "")
            for doc in _iter_jsonl(fp):
                seq = str(doc.get("sequence") or "").strip().upper()
                sha = canonical_seq_sha256(seq) if seq and is_canonical_aa20(seq) else ""
                plddt, ptm, tm = fold_by_sha_41.get(sha, (None, None, None))
                _add(
                    seq_raw=seq,
                    rung="R5",
                    task="unconditional_generation",
                    pool_id="r5_exp4_1_unified_pools",
                    model_id=str(doc.get("arm") or model_guess),
                    domain_or_condition="unconditioned",
                    sample_id=str(doc.get("seq_id") or doc.get("id") or ""),
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )

    # 1d. Shared external_baseline R5 folded records & draws (dayhoff-170m, dplm-150m/650m/3b, esm3-1.4b, esm2-* infill, protgpt3-112m/10b)
    sb_dir = repo_root / "results/shared/external_baseline"
    if sb_dir.is_dir():
        # Prefer r5_folded_records.jsonl first (carries legacy ESMFold2 pLDDT/pTM/TM-score!)
        for fp in sorted(sb_dir.rglob("r5_folded_records.jsonl")):
            parent_tag = fp.parent.name
            for doc in _iter_jsonl(fp):
                plddt, ptm, tm = _extract_legacy_scores(doc)
                cond = str(doc.get("condition") or doc.get("category") or "unconditioned")
                rung_tag = str(doc.get("rung") or "")
                is_infill = ("infill" in cond.lower()) or ("infill" in parent_tag.lower()) or bool(rung_tag)
                task = "local_infilling" if is_infill else "unconditional_generation"
                dom_cond = f"{cond}|{rung_tag}|{doc.get('backbone_id') or ''}".strip("|")
                _add(
                    seq_raw=doc.get("sequence"),
                    rung="R5",
                    task=task,
                    pool_id=f"r5_shared_{parent_tag}",
                    model_id=str(doc.get("arm") or parent_tag),
                    domain_or_condition=dom_cond,
                    sample_id=str(doc.get("record_id") or doc.get("id") or ""),
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )
        # Also sweep raw r5_draws_*.jsonl and esm3_1_4b_r5_all/*.jsonl so un-folded draws are captured too
        for fp in sorted(list(sb_dir.rglob("r5_draws_*.jsonl")) + list(sb_dir.rglob("esm3_1_4b_r5_all/*.jsonl"))):
            parent_tag = fp.parent.name
            for doc in _iter_jsonl(fp):
                plddt, ptm, tm = _extract_legacy_scores(doc)
                cond = str(doc.get("condition") or doc.get("category") or fp.stem)
                is_infill = ("infill" in cond.lower()) or ("ladder" in fp.stem.lower()) or bool(doc.get("rung"))
                task = "local_infilling" if is_infill else "unconditional_generation"
                _add(
                    seq_raw=doc.get("sequence"),
                    rung="R5",
                    task=task,
                    pool_id=f"r5_shared_draws_{parent_tag}",
                    model_id=str(doc.get("arm") or doc.get("model") or parent_tag),
                    domain_or_condition=f"{cond}|{doc.get('rung') or ''}".strip("|"),
                    sample_id=str(doc.get("record_id") or doc.get("seq_id") or doc.get("id") or ""),
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )

    # 1e. DPLM-2 / ProteinMPNN / DiMA Exp 4.1 pools (dplm2_mpnn_generation_pools/exp4_1)
    dplm2_generation_evidence_root = uy / "dplm2_mpnn_generation_pools/exp4_1"
    if dplm2_generation_evidence_root.is_dir():
        dplm2_generation_evidence_by_id, dplm2_generation_evidence_by_sha = _load_folded_index_by_id_and_sha(dplm2_generation_evidence_root / "folded")
        for fp in sorted((dplm2_generation_evidence_root / "generated").glob("*.jsonl")):
            for doc in _iter_jsonl(fp):
                sid = str(doc.get("seq_id") or doc.get("id") or "")
                sha = str(doc.get("sequence_sha256") or "").strip().lower()
                plddt, ptm, tm = dplm2_generation_evidence_by_id.get(sid) or dplm2_generation_evidence_by_sha.get(sha) or _extract_legacy_scores(doc)
                regime = str(doc.get("conditioning_regime") or doc.get("diffusion_mode") or "unconditioned")
                _add(
                    seq_raw=doc.get("sequence"),
                    rung="R5",
                    task="unconditional_generation",
                    pool_id="r5_exp4_1_dplm2_mpnn_dima",
                    model_id=str(doc.get("entry_key") or doc.get("arm_id") or fp.stem),
                    domain_or_condition=regime,
                    sample_id=sid,
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )

    # ------------------------------------------------------------------ #
    # 2. R5–R6 / Exp 4.2 8-Domain Conditioned Generation
    # ------------------------------------------------------------------ #
    # 2a. 22 core PLMs x 8 domains x 5 guidance arms (exp4_2_phase_space/folded)
    phase_space_folded_dir = uy / "exp4_2_phase_space/folded"
    if phase_space_folded_dir.is_dir():
        for fp in sorted(phase_space_folded_dir.rglob("*.jsonl")):
            model_dir = fp.parent.name
            for doc in _iter_jsonl(fp):
                plddt, ptm, tm = _extract_legacy_scores(doc)
                dom = str(doc.get("domain") or "")
                arm = str(doc.get("arm") or doc.get("guidance_arm") or "")
                _add(
                    seq_raw=doc.get("sequence"),
                    rung="R6",
                    task="8domain_conditioned_generation",
                    pool_id="r6_exp4_2_phase_space_22plm",
                    model_id=str(doc.get("model") or model_dir),
                    domain_or_condition=f"{dom}|{arm}".strip("|"),
                    sample_id=str(doc.get("id") or ""),
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )

    # 2b. DPLM-2 / ProteinMPNN / DiMA Exp 4.2 pools (dplm2_mpnn_generation_pools/exp4_2/folded)
    dplm2_phase_space_dir = uy / "dplm2_mpnn_generation_pools/exp4_2/folded"
    if dplm2_phase_space_dir.is_dir():
        for fp in sorted(dplm2_phase_space_dir.glob("*.jsonl")):
            for doc in _iter_jsonl(fp):
                plddt, ptm, tm = _extract_legacy_scores(doc)
                dom = str(doc.get("domain") or "")
                arm = str(doc.get("arm") or doc.get("guidance_arm") or "")
                _add(
                    seq_raw=doc.get("sequence"),
                    rung="R6",
                    task="8domain_conditioned_generation",
                    pool_id="r6_exp4_2_dplm2_mpnn_dima",
                    model_id=str(doc.get("entry_key") or doc.get("model") or doc.get("arm_id") or fp.stem),
                    domain_or_condition=f"{dom}|{arm}".strip("|"),
                    sample_id=str(doc.get("id") or ""),
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )

    # 2c. Historical E20 confirmatory, ProGen3 robustness, and E20 development (results/R6)
    for pool_id, rel_fp in [
        ("r6_exp4_2_e20_confirmatory_20261013", "results/R6/e20_confirmatory_20261013/e20conf_measure_cpu/per_sequence.jsonl"),
        ("r6_exp4_2_progen3_robustness_20261015", "results/R6/progen3_robustness_20261015/pg3rb_bfloat16_measure_cpu/per_sequence.jsonl"),
        ("r6_exp4_2_e20_development_20261013", "results/R6/e20_development_20261013/e20devc_measure_cpu/per_sequence.jsonl"),
    ]:
        fp = repo_root / rel_fp
        if fp.is_file():
            for doc in _iter_jsonl(fp):
                plddt, ptm, tm = _extract_legacy_scores(doc)
                dom = str(doc.get("domain") or "")
                arm = str(doc.get("arm") or "")
                _add(
                    seq_raw=doc.get("sequence"),
                    rung="R6",
                    task="8domain_conditioned_generation",
                    pool_id=pool_id,
                    model_id=str(doc.get("model") or "unknown"),
                    domain_or_condition=f"{dom}|{arm}".strip("|"),
                    sample_id=str(doc.get("id") or ""),
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )

    # ------------------------------------------------------------------ #
    # 3. R4 / R5a Local Infilling & Homologous Continuation
    # ------------------------------------------------------------------ #
    # 3a. Unified R4 continuation (35 core models)
    r4c_root = uy / "r4_continuation_pools"
    if (r4c_root / "generated").is_dir():
        r4c_id_sc, r4c_sha_sc = _load_folded_index_by_id_and_sha(r4c_root / "folded")
        for fp in sorted((r4c_root / "generated").glob("*.jsonl")):
            for doc in _iter_jsonl(fp):
                sid = str(doc.get("attempt_id") or doc.get("id") or "")
                sha = str(doc.get("sequence_sha256") or "").strip().lower()
                plddt, ptm, tm = r4c_id_sc.get(sid) or r4c_sha_sc.get(sha) or (None, None, None)
                cond = str(doc.get("condition") or doc.get("declared_condition") or "")
                tgt = str(doc.get("target_id") or "")
                _add(
                    seq_raw=doc.get("sequence"),
                    rung="R5",
                    task="homologous_continuation",
                    pool_id="r5_homologous_continuation_core35",
                    model_id=str(doc.get("model") or fp.stem),
                    domain_or_condition=f"{cond}|{tgt}".strip("|"),
                    sample_id=sid,
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )

    # 3b. Expanded DPLM-2 / ProteinMPNN / DiMA R4 continuation & R5a local infilling
    for sub, task_name, pool_tag in [
        ("r4_cont", "homologous_continuation", "r5_homologous_continuation_dplm2_mpnn"),
        ("r5a", "local_infilling", "r5a_local_infilling_dplm2_mpnn"),
    ]:
        sub_root = uy / "dplm2_mpnn_generation_pools" / sub
        if (sub_root / "generated").is_dir():
            s_id_sc, s_sha_sc = _load_folded_index_by_id_and_sha(sub_root / "folded")
            for fp in sorted((sub_root / "generated").glob("*.jsonl")):
                for doc in _iter_jsonl(fp):
                    sid = str(doc.get("attempt_id") or doc.get("seq_id") or doc.get("id") or "")
                    sha = str(doc.get("sequence_sha256") or "").strip().lower()
                    plddt, ptm, tm = s_id_sc.get(sid) or s_sha_sc.get(sha) or (None, None, None)
                    cond = str(doc.get("condition") or doc.get("rung") or doc.get("mode") or "")
                    tgt = str(doc.get("target_id") or doc.get("backbone_id") or "")
                    _add(
                        seq_raw=doc.get("sequence"),
                        rung="R5",
                        task=task_name,
                        pool_id=pool_tag,
                        model_id=str(doc.get("entry_key") or doc.get("model") or doc.get("arm_id") or fp.stem),
                        domain_or_condition=f"{cond}|{tgt}".strip("|"),
                        sample_id=sid,
                        legacy_plddt=plddt,
                        legacy_ptm=ptm,
                        legacy_tm=tm,
                        source_file=fp,
                    )

    # ------------------------------------------------------------------ #
    # 4. R6 Post-Training (SFT / DPO / RL / Objective-Tuned / Stage-Pair)
    # ------------------------------------------------------------------ #
    ot_tsv_68 = _load_tsv_structure_map(uy / "r6_objective_tuned_full_cache/checkpoint_structures_68of68.tsv")
    ot_tsv_lc = _load_tsv_structure_map(uy / "r6_objective_tuned_full_cache/long_cap_structures_2000of2000.tsv")

    # 4a. Full 68-shard objective-tuned campaign (ProtGPT3 & ProGen2 base vs SFT/DPO/RL)
    ot_dir = repo_root / "results/external_baseline/20261110013345_599d8983b45a"
    if ot_dir.is_dir():
        for fp in sorted(ot_dir.glob("ot_*/attempts.jsonl")):
            for doc in _iter_jsonl(fp):
                seq = str(doc.get("sequence") or "").strip().upper()
                sha = canonical_seq_sha256(seq) if seq and is_canonical_aa20(seq) else ""
                plddt, ptm = ot_tsv_68.get(sha, (None, None))
                _add(
                    seq_raw=seq,
                    rung="R6",
                    task="post_training_sft_dpo_rl",
                    pool_id="r6_objective_tuned_68of68",
                    model_id=str(doc.get("arm") or fp.parent.name),
                    domain_or_condition=f"{doc.get('condition') or 'unconditioned'}|{doc.get('stratum') or ''}".strip("|"),
                    sample_id=str(doc.get("id") or ""),
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=None,
                    source_file=fp,
                )

    # 4b. 768-residue companion long-cap termination cohort (2,000 sequences)
    lc_fp = uy / "r6_objective_tuned_full_cache/long_cap_all_2000.jsonl"
    if lc_fp.is_file():
        for doc in _iter_jsonl(lc_fp):
            seq = str(doc.get("sequence") or "").strip().upper()
            sha = canonical_seq_sha256(seq) if seq and is_canonical_aa20(seq) else ""
            plddt, ptm = ot_tsv_lc.get(sha, (None, None))
            _add(
                seq_raw=seq,
                rung="R6",
                task="post_training_sft_dpo_rl",
                pool_id="r6_long_cap_768_companion",
                model_id=str(doc.get("arm") or doc.get("arm_tag") or "unknown"),
                domain_or_condition=str(doc.get("population") or "long_cap_768"),
                sample_id=f"{doc.get('arm_tag')}_{doc.get('attempt_index')}",
                legacy_plddt=plddt,
                legacy_ptm=ptm,
                legacy_tm=None,
                source_file=lc_fp,
            )

    # 4c. ProLLaMA stage-pair, within-arm novelty, RL provenance base cohort, and R6 evaluation cohort
    for pool_id, rung, task, rel_fp in [
        ("r6_prollama_stage_pair_20261008", "R6", "post_training_sft_dpo_rl", "results/R6/stage_pair_20261008/stage_pair_sequences.jsonl"),
        ("r6_objective_tuned_within_arm_20261110", "R6", "post_training_sft_dpo_rl", "results/R6/objective_tuned_within_arm_cohort_20261110/within_arm_cohort.jsonl"),
        ("r6_rl_env_provenance_base_20261114", "R6", "post_training_sft_dpo_rl", "results/extensions/rl_environment_provenance_20261114/pools/base_fold_cohort.jsonl"),
        ("r5_generation_evaluation_20261008", "R5", "unconditional_generation", "results/R6/generation_evaluation_20261008/evaluation_cohort.jsonl"),
    ]:
        fp = repo_root / rel_fp
        if fp.is_file():
            for doc in _iter_jsonl(fp):
                plddt, ptm, tm = _extract_legacy_scores(doc)
                seq = str(doc.get("sequence") or "").strip().upper()
                sha = canonical_seq_sha256(seq) if seq and is_canonical_aa20(seq) else ""
                if plddt is None and sha in ot_tsv_68:
                    plddt, ptm = ot_tsv_68[sha]
                _add(
                    seq_raw=seq,
                    rung=rung,
                    task=task,
                    pool_id=pool_id,
                    model_id=str(doc.get("arm") or doc.get("pool") or "unknown"),
                    domain_or_condition=str(doc.get("stage") or doc.get("role") or doc.get("condition") or "default"),
                    sample_id=str(doc.get("id") or ""),
                    legacy_plddt=plddt,
                    legacy_ptm=ptm,
                    legacy_tm=tm,
                    source_file=fp,
                )

    # ------------------------------------------------------------------ #
    # 5. R3 Generated Mutation Landscape Cohort (if present)
    # ------------------------------------------------------------------ #
    gm_fp = repo_root / "results/external_baseline/20261008043726_42641c4b48f0/genmut_build_pairs_cpu/mutation_landscape_cohort.json"
    if gm_fp.is_file():
        try:
            gm_doc = json.loads(gm_fp.read_text(encoding="utf-8"))
            items = gm_doc if isinstance(gm_doc, list) else (gm_doc.get("backgrounds") or gm_doc.get("sequences") or gm_doc.get("items") or [])
            if isinstance(items, list):
                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        continue
                    seq = item.get("sequence") or item.get("wildtype") or item.get("wt_sequence")
                    if seq:
                        plddt, ptm, tm = _extract_legacy_scores(item)
                        _add(
                            seq_raw=seq,
                            rung="R3",
                            task="r3_generated_mutation_backgrounds",
                            pool_id="r3_generated_mutation_landscape_20261008",
                            model_id=str(item.get("arm") or item.get("model") or "generated_background"),
                            domain_or_condition=str(item.get("stratum") or item.get("role") or "generated_background"),
                            sample_id=str(item.get("id") or item.get("background_id") or f"gm_{idx:05d}"),
                            legacy_plddt=plddt,
                            legacy_ptm=ptm,
                            legacy_tm=tm,
                            source_file=gm_fp,
                        )
        except Exception:
            pass

    return records, unique_seq_by_sha, dict(skip_counts)


def build_balanced_af3_shards(
    pending_items: Sequence[dict[str, Any]],
    *,
    num_shards: int = 64,
    buckets: Sequence[int] = DEFAULT_BUCKETS,
) -> list[list[dict[str, Any]]]:
    """Partition pending unique sequences into ``num_shards`` XLA-bucket-contiguous O(L^2)-balanced shards."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    enriched: list[dict[str, Any]] = []
    for item in pending_items:
        L = int(item["length"])
        bkt = assign_af3_length_bucket(L, buckets=buckets)
        enriched.append({**item, "xla_bucket": bkt, "compute_weight": float(bkt * bkt)})

    # Sort globally by (xla_bucket, length, sequence_sha256) so each contiguous shard sees minimal XLA buckets!
    enriched.sort(key=lambda r: (int(r["xla_bucket"]), int(r["length"]), str(r["sequence_sha256"])))
    if not enriched:
        return [[] for _ in range(num_shards)]

    total_weight = sum(r["compute_weight"] for r in enriched)
    shards: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cum_w = 0.0
    n_total = len(enriched)

    for idx, rec in enumerate(enriched):
        cur.append(rec)
        cum_w += rec["compute_weight"]
        shards_left = num_shards - len(shards)
        items_left = n_total - (idx + 1)
        target_cum = total_weight * float(len(shards) + 1) / float(num_shards)
        if shards_left > 1 and (cum_w >= target_cum or items_left < shards_left):
            shards.append(cur)
            cur = []
    if cur:
        shards.append(cur)
    while len(shards) < num_shards:
        shards.append([])
    return shards


def prepare_main_study_af3(
    *,
    repo_root: Path,
    out_dir: Path,
    num_shards: int = 64,
    buckets: Sequence[int] = DEFAULT_BUCKETS,
    extra_af3_caches: Sequence[Path] = (),
    min_len: int = MIN_VALID_LEN,
    max_len: int = MAX_VALID_LEN,
) -> dict[str, Any]:
    """Execute full Section 3.2 extraction, AF3 cache deduplication, and shard staging."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load ALL already-completed AF3 JSONLs across output/
    default_cache_roots = [
        repo_root / "output/memory_trap_eval",
        repo_root / "output/controlled_generation_eval",
        repo_root / "output/controlled_generation_eval_t0p7",
    ]
    af3_cache_by_sha, cache_file_stats = load_existing_af3_caches(
        default_cache_roots, extra_jsonl_paths=extra_af3_caches
    )

    # 2. Extract every valid generated AA20 sequence across R1–R3 & R5–R6
    records, unique_seq_by_sha, skip_counts = extract_all_main_study_sequences(
        repo_root, min_len=min_len, max_len=max_len
    )

    # Aggregate metadata per unique sequence_sha256
    sha_rungs: dict[str, set[str]] = defaultdict(set)
    sha_tasks: dict[str, set[str]] = defaultdict(set)
    sha_pools: dict[str, set[str]] = defaultdict(set)
    sha_models: dict[str, set[str]] = defaultdict(set)
    sha_is_tier1: set[str] = set()
    sha_occ: Counter[str] = Counter()
    tier1_primary_pools = {
        "r5_exp4_1_gen_evidence_20260905",
        "r5_exp4_1_progen3_3b_20260905",
        "r6_prollama_stage_pair_20261008",
    }
    by_rung_task: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n_records": 0, "shas": set(), "models": set(), "n_with_legacy_esmfold": 0}
    )
    by_pool: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"rung": "", "task": "", "n_records": 0, "shas": set(), "models": set(), "n_with_legacy_esmfold": 0}
    )

    for rec in records:
        sha = rec["sequence_sha256"]
        sha_occ[sha] += 1
        sha_rungs[sha].add(rec["rung"])
        sha_tasks[sha].add(rec["task"])
        sha_pools[sha].add(rec["pool_id"])
        sha_models[sha].add(rec["model_id"])
        if rec["legacy_esmfold_plddt"] is not None or rec["pool_id"] in tier1_primary_pools:
            sha_is_tier1.add(sha)

        rt_key = f"{rec['rung']}__{rec['task']}"
        rt = by_rung_task[rt_key]
        rt["n_records"] += 1
        rt["shas"].add(sha)
        rt["models"].add(rec["model_id"])
        if rec["legacy_esmfold_plddt"] is not None:
            rt["n_with_legacy_esmfold"] += 1

        pl = by_pool[rec["pool_id"]]
        pl["rung"] = rec["rung"]
        pl["task"] = rec["task"]
        pl["n_records"] += 1
        pl["shas"].add(sha)
        pl["models"].add(rec["model_id"])
        if rec["legacy_esmfold_plddt"] is not None:
            pl["n_with_legacy_esmfold"] += 1

    # 3. Partition unique sequences into already_scored vs pending
    already_scored_rows: list[dict[str, Any]] = []
    pending_rows: list[dict[str, Any]] = []
    for sha, seq in sorted(unique_seq_by_sha.items()):
        if sha in af3_cache_by_sha:
            already_scored_rows.append(
                {
                    **af3_cache_by_sha[sha],
                    "n_occurrences": int(sha_occ[sha]),
                    "rungs": sorted(sha_rungs[sha]),
                    "tasks": sorted(sha_tasks[sha]),
                }
            )
        else:
            job_id = f"s32_{sha[:20]}"
            pending_rows.append(
                {
                    "seq_id": job_id,
                    "af3_job_name": job_id,
                    "sequence_sha256": sha,
                    "sequence": seq,
                    "length": len(seq),
                    "n_occurrences": int(sha_occ[sha]),
                    "rungs": sorted(sha_rungs[sha]),
                    "tasks": sorted(sha_tasks[sha]),
                    "pools": sorted(sha_pools[sha])[:5],
                    "n_models": len(sha_models[sha]),
                    "priority_tier": "tier1_esmfold_paired" if sha in sha_is_tier1 else "tier2_extra_draws",
                }
            )

    # 4. Write provenance_index.jsonl.gz, already_scored_af3_cache.jsonl, pending_unique_sequences.jsonl
    prov_path = out_dir / "provenance_index.jsonl.gz"
    with gzip.open(prov_path, "wt", encoding="utf-8", compresslevel=6) as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":"), sort_keys=True) + "\n")

    cached_path = out_dir / "already_scored_af3_cache.jsonl"
    with cached_path.open("w", encoding="utf-8") as fh:
        for row in already_scored_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    pending_path = out_dir / "pending_unique_sequences.jsonl"
    with pending_path.open("w", encoding="utf-8") as fh:
        for row in pending_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    # 5. Build & write balanced shards (full 64-shard queue + disjoint Tier-1 & Tier-2 queues)
    def _emit_shard_set(target_dir: Path, rows: Sequence[dict[str, Any]], n_sh: int, prefix_rel: str) -> list[dict[str, Any]]:
        target_dir.mkdir(parents=True, exist_ok=True)
        for old_f in target_dir.glob("shard_*.jsonl"):
            old_f.unlink()
        built = build_balanced_af3_shards(rows, num_shards=n_sh, buckets=buckets)
        summaries: list[dict[str, Any]] = []
        for s_idx, s_items in enumerate(built):
            sp = target_dir / f"shard_{s_idx:02d}.jsonl"
            with sp.open("w", encoding="utf-8") as fh:
                for item in s_items:
                    fh.write(json.dumps(item, sort_keys=True) + "\n")
            lens = [int(x["length"]) for x in s_items]
            bkts = sorted({int(x["xla_bucket"]) for x in s_items})
            summaries.append(
                {
                    "shard_index": s_idx,
                    "file": f"{prefix_rel}/{sp.name}",
                    "n_sequences": len(s_items),
                    "min_len": min(lens) if lens else 0,
                    "max_len": max(lens) if lens else 0,
                    "xla_buckets": bkts,
                    "compute_weight_m": round(sum(float(x["compute_weight"]) for x in s_items) / 1e6, 3),
                }
            )
        return summaries

    shard_summaries = _emit_shard_set(shards_dir, pending_rows, num_shards, "shards")
    tier1_pending = [r for r in pending_rows if r["priority_tier"] == "tier1_esmfold_paired"]
    tier2_pending = [r for r in pending_rows if r["priority_tier"] == "tier2_extra_draws"]
    tier1_n_shards = max(1, min(32, num_shards))
    tier2_n_shards = max(1, min(16, num_shards))
    tier1_summaries = _emit_shard_set(
        out_dir / "shards_tier1_esmfold_paired", tier1_pending, tier1_n_shards, "shards_tier1_esmfold_paired"
    )
    tier2_summaries = _emit_shard_set(
        out_dir / "shards_tier2_extra_draws", tier2_pending, tier2_n_shards, "shards_tier2_extra_draws"
    )
    bucket_counts: Counter[int] = Counter()
    for r in pending_rows:
        bucket_counts[assign_af3_length_bucket(int(r["length"]), buckets=buckets)] += 1

    # 6. Emit ready-to-run H100 worker launch script for im-dddb5m5apzxbpuw2
    launch_sh = out_dir / "launch_main_study_af3_worker.sh"
    launch_sh.write_text(
        """#!/usr/bin/env bash
# Ready-to-run single-sequence AlphaFold 3 shard worker for Section 3.2 Main-Study Re-Evaluation.
# Runs inside BeijingJ-02 AF3 image: im-dddb5m5apzxbpuw2
# Usage: bash launch_main_study_af3_worker.sh <SHARD_START:SHARD_END> [GPUS] [BUNDLE_ROOT] [SHARD_SUBDIR]
# Example (8x H100 node processing Tier-1 shards 0..7):
#   bash launch_main_study_af3_worker.sh 0:7 0,1,2,3,4,5,6,7 /mnt/c20250608/liuzipeng/results/s3_2_main_study_af3 shards_tier1_esmfold_paired
set -euo pipefail

SHARD_RANGE="${1:?Specify shard range e.g. 0:7}"
GPUS="${2:-0,1,2,3,4,5,6,7}"
BUNDLE_ROOT="${3:-/mnt/c20250608/liuzipeng/results/s3_2_main_study_af3}"
SHARD_SUBDIR="${4:-shards_tier1_esmfold_paired}"
REPO_ROOT="${REPO_ROOT:-/mnt/c20250608/liuzipeng/repo}"
JAX_CACHE="${JAX_CACHE:-${BUNDLE_ROOT}/jax_cache}"
mkdir -p "${JAX_CACHE}"

export PYTHONPATH="${REPO_ROOT}"
/alphafold3_venv/bin/python3 "${REPO_ROOT}/scripts/af3_audit/run_af3_batch.py" \\
  --shard-dir "${BUNDLE_ROOT}/${SHARD_SUBDIR}" \\
  --shard-range "${SHARD_RANGE}" \\
  --out-dir "${BUNDLE_ROOT}" \\
  --gpus "${GPUS}" \\
  --af3-python /alphafold3_venv/bin/python3 \\
  --af3-script /app/alphafold/run_alphafold.py \\
  --af3-model-dir /app/alphafold/models \\
  --af3-jax-cache-dir "${JAX_CACHE}" \\
  --af3-num-diffusion-samples 1 \\
  --af3-buckets 128,256,384,512,768,1024
""",
        encoding="utf-8",
    )
    launch_sh.chmod(0o755)

    # Finalize breakdown tables
    rt_summary = {}
    for k, v in sorted(by_rung_task.items()):
        n_uniq = len(v["shas"])
        n_cached = sum(1 for s in v["shas"] if s in af3_cache_by_sha)
        rt_summary[k] = {
            "n_records": int(v["n_records"]),
            "n_unique_sequences": n_uniq,
            "n_already_af3_scored": n_cached,
            "n_pending_af3": n_uniq - n_cached,
            "n_distinct_models": len(v["models"]),
            "n_records_with_legacy_esmfold": int(v["n_with_legacy_esmfold"]),
        }

    pool_summary = {}
    for k, v in sorted(by_pool.items()):
        n_uniq = len(v["shas"])
        n_cached = sum(1 for s in v["shas"] if s in af3_cache_by_sha)
        pool_summary[k] = {
            "rung": v["rung"],
            "task": v["task"],
            "n_records": int(v["n_records"]),
            "n_unique_sequences": n_uniq,
            "n_already_af3_scored": n_cached,
            "n_pending_af3": n_uniq - n_cached,
            "n_distinct_models": len(v["models"]),
            "n_records_with_legacy_esmfold": int(v["n_with_legacy_esmfold"]),
        }

    manifest = {
        "schema": MAIN_STUDY_AF3_MANIFEST_SCHEMA,
        "generated_utc": _now_utc(),
        "counts": {
            "n_total_provenance_records": len(records),
            "n_unique_canonical_sequences": len(unique_seq_by_sha),
            "n_global_existing_af3_cache_unique": len(af3_cache_by_sha),
            "n_main_study_already_af3_scored": len(already_scored_rows),
            "n_main_study_pending_af3": len(pending_rows),
            "n_tier1_esmfold_paired_pending_af3": len(tier1_pending),
            "n_tier2_extra_draws_pending_af3": len(tier2_pending),
            "dedup_savings_records_to_unique": len(records) - len(unique_seq_by_sha),
            "dedup_savings_existing_af3_hits": len(already_scored_rows),
            "num_shards": int(num_shards),
            "n_non_empty_shards": sum(1 for s in shard_summaries if s["n_sequences"] > 0),
            "tier1_num_shards": int(tier1_n_shards),
            "tier2_num_shards": int(tier2_n_shards),
            "n_distinct_models_total": len({r["model_id"] for r in records}),
            "n_pools": len(pool_summary),
        },
        "skip_counts": skip_counts,
        "pending_xla_bucket_counts": {str(k): int(v) for k, v in sorted(bucket_counts.items())},
        "by_rung_and_task": rt_summary,
        "by_pool": pool_summary,
        "existing_af3_cache_sources": cache_file_stats,
        "shards": shard_summaries,
        "shards_tier1_esmfold_paired": tier1_summaries,
        "shards_tier2_extra_draws": tier2_summaries,
        "files": {
            "provenance_index": "provenance_index.jsonl.gz",
            "already_scored_af3_cache": "already_scored_af3_cache.jsonl",
            "pending_unique_sequences": "pending_unique_sequences.jsonl",
            "launch_script": "launch_main_study_af3_worker.sh",
        },
        "wall_sec": round(time.perf_counter() - t0, 2),
    }

    digest = write_json_with_sha256(out_dir / "manifest.json", manifest)
    print(
        f"[prepare_main_study_af3] Done in {manifest['wall_sec']:.1f}s: "
        f"records={manifest['counts']['n_total_provenance_records']:,}, "
        f"unique={manifest['counts']['n_unique_canonical_sequences']:,}, "
        f"already_af3={manifest['counts']['n_main_study_already_af3_scored']:,}, "
        f"pending_af3={manifest['counts']['n_main_study_pending_af3']:,} "
        f"across {manifest['counts']['n_non_empty_shards']}/{num_shards} shards (sha256={digest[:16]}...)",
        flush=True,
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inventory, deduplicate, and shard all R1-R3 & R5-R6 main-study sequences for AF3."
    )
    p.add_argument("--repo-root", type=Path, default=Path("/Data/lzp/plm-capability-boundaries"))
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Data/lzp/plm-capability-boundaries/results/open_model_audit/af3_circularity_audit"),
    )
    p.add_argument("--num-shards", type=int, default=64)
    p.add_argument("--min-len", type=int, default=MIN_VALID_LEN)
    p.add_argument("--max-len", type=int, default=MAX_VALID_LEN)
    p.add_argument("--extra-af3-cache", type=Path, action="append", default=[])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prepare_main_study_af3(
        repo_root=args.repo_root,
        out_dir=args.out_dir,
        num_shards=args.num_shards,
        extra_af3_caches=args.extra_af3_cache,
        min_len=args.min_len,
        max_len=args.max_len,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
