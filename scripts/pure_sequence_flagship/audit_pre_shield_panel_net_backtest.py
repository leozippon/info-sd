#!/usr/bin/env python3
"""Zero-Retrain Pre-Shield Panel Overlap Audit & Net Pure-Sequence Flagship Backtest (`M500`, `M1000`, `M2000`, `D_full`).

Audits `train_s3_4_expanded_balanced_full.npz` against all five holdout splits in
`s3_4_expanded_bundle` (`eval_unseen_fold`, `eval_unseen_homolog_s3_4_expanded_balanced_full`,
`eval_unseen_homolog_M2000`, `eval_unseen_homolog_M1000`, `eval_unseen_homolog_M500`) for:
  1. Exact sequence SHA-256 overlap, and
  2. Sequence identity `>= 50%` overlap (`>= 30%` on `eval_unseen_fold`) via `DIAMOND blastp`.

Evaluates the verified pure-sequence flagship checkpoint (`eq4b_977m`, `B_ext(Z) = 0`) under the exact
16-draw deterministic MLM-15% protocol and unseen-fold optimal temperature `T_uf^*` from
`evaluate_three_tier_bits`, reporting both unfiltered ("all records") and strict zero-overlap
("net") cross-entropy (`bits/res`), calibrated `delta_h_spec_cal`, and `net - raw` deltas without
modifying frozen historical `.npz` split artifacts.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pure_sequence_flagship.evaluate_pure_sequence_flagship import (  # noqa: E402
    load_flagship_backbone,
)
from src.infosd.distributed_eval import (  # noqa: E402
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
)
from src.infosd.provenance import collect_runtime_provenance  # noqa: E402
from src.infosd.pure_sequence_flagship import (  # noqa: E402
    AA20,
    LN2,
    LOG2_20,
    MASK_TOKEN_ID,
    compute_active_compute_equivalent_params,
    count_architecture_parameters,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.corpus import load_packed_split_npz, sha256_file  # noqa: E402
from src.infosd.supply_demand.evaluation import (  # noqa: E402
    NUM_EVAL_STRATA,
    _deterministic_valid_mask,
)
from src.infosd.supply_demand.objectives import PackedSequenceStore  # noqa: E402
from src.infosd.core.notation import load_infosd_json  # noqa: E402

BACKTEST_SCHEMA = "s3_4_legacy_panel_net_backtest"
AA_BYTES_LUT = np.frombuffer("".join(AA20).encode("ascii"), dtype=np.uint8)

SHIELDED_HOMOLOG_HOLDOUT_SPLITS: tuple[str, ...] = (
    "eval_unseen_homolog_M500",
    "eval_unseen_homolog_M1000",
    "eval_unseen_homolog_M2000",
    "eval_unseen_homolog_s3_4_expanded_balanced_full",
)

AUDITED_HOLDOUT_SPLITS: tuple[str, ...] = (
    "eval_unseen_fold",
    "eval_unseen_homolog_s3_4_expanded_balanced_full",
    "eval_unseen_homolog_M2000",
    "eval_unseen_homolog_M1000",
    "eval_unseen_homolog_M500",
)

PURE_SEQ_BASE_EVAL_SEED: int = 20261129
PURE_SEQ_TRAIN_EVAL_SEED: int = PURE_SEQ_BASE_EVAL_SEED + 0 * 101  # 20261129
PURE_SEQ_HOMOLOG_EVAL_SEED: int = PURE_SEQ_BASE_EVAL_SEED + 1 * 101  # 20261230
PURE_SEQ_UNSEEN_FOLD_EVAL_SEED: int = PURE_SEQ_BASE_EVAL_SEED + 2 * 101  # 20261331


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def verify_sha256_sidecar(target_path: Path, sidecar_path: Path | None = None) -> str:
    """Verify `<target_path>.sha256` against the on-disk file and return the verified hex digest."""
    resolved = Path(target_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing target file for SHA-256 verification: {resolved}")
    sc = Path(sidecar_path).resolve() if sidecar_path is not None else Path(f"{resolved}.sha256")
    if not sc.is_file():
        raise FileNotFoundError(f"Missing mandatory .sha256 sidecar: {sc}")
    raw_text = sc.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Empty .sha256 sidecar: {sc}")
    expected = raw_text.split()[0].strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(f"Malformed SHA-256 digest {expected!r} in sidecar: {sc}")
    actual = sha256_file(resolved).lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {resolved.name}: expected {expected}, got {actual}"
        )
    return actual


def resolve_diamond_binary(explicit: Path | None = None) -> Path | None:
    """Resolve an executable `diamond` binary from explicit path, repo tools, data cache, or PATH."""
    if explicit is not None:
        p = Path(explicit).resolve()
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise FileNotFoundError(f"Explicit DIAMOND binary is missing or not executable: {p}")
        return p
    candidates = [
        REPO_ROOT / "external/tools/diamond/diamond",
        REPO_ROOT / "data/omg_prot50_20261010/diamond/diamond",
    ]
    which_dm = shutil.which("diamond")
    if which_dm:
        candidates.append(Path(which_dm))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    return None


def decode_store_sequences_fast(store: PackedSequenceStore) -> list[str]:
    """Vectorized C-level token-to-ASCII sequence decoder for a `PackedSequenceStore`."""
    if store.n_sequences == 0:
        return []
    ascii_flat = AA_BYTES_LUT[np.asarray(store.tokens_flat, dtype=np.uint8)]
    mv = memoryview(ascii_flat)
    offs = store.offsets
    return [bytes(mv[int(offs[i]) : int(offs[i + 1])]).decode("ascii") for i in range(store.n_sequences)]


def load_split_with_decoded_sequences(
    npz_path: Path,
) -> tuple[PackedSequenceStore, list[str], list[str], list[str]]:
    """Load `(store, seq_ids, sequences, cath_hs)` from a packed split `.npz` without mutating it."""
    store, meta = load_packed_split_npz(npz_path)
    seq_ids = [str(x) for x in meta["ids"].tolist()]
    cath_hs = [str(x) for x in meta["cath_h"].tolist()]
    sequences = decode_store_sequences_fast(store)
    return store, seq_ids, sequences, cath_hs


def detect_exact_and_diamond_overlaps(
    train_store: PackedSequenceStore,
    train_ids: Sequence[str],
    holdout_panels: Mapping[str, Mapping[str, Any]],
    *,
    diamond_bin: Path | None = None,
    work_dir: Path | None = None,
    homolog_min_pident: float = 50.0,
    unseen_fold_min_pident: float = 30.0,
    diamond_sensitivity: str = "ultra-sensitive",
    diamond_threads: int = 16,
) -> dict[str, Any]:
    """Audit exact SHA-256 and `>= 50%` (`>= 30%` unseen-fold) DIAMOND overlaps vs `train_store`.

    `holdout_panels` maps `split_name -> {"seq_ids": [...], "sequences": [...], "cath_hs": [...]}`.
    Streams `train_store` in O(1) extra memory for exact SHA-256 matching and cleans up temporary
    DIAMOND scratch files unconditionally.
    """
    t0 = time.perf_counter()

    # Map 32-byte SHA-256 digest -> list of (split_name, split_idx) across all holdout panels
    holdout_sha_to_refs: dict[bytes, list[tuple[str, int]]] = {}
    holdout_lengths: set[int] = set()
    total_holdout_seqs = 0
    for split_name, pdata in holdout_panels.items():
        seqs = pdata["sequences"]
        total_holdout_seqs += len(seqs)
        for idx, sq in enumerate(seqs):
            b_sq = sq.strip().upper().encode("ascii")
            holdout_lengths.add(len(b_sq))
            d32 = hashlib.sha256(b_sq).digest()
            holdout_sha_to_refs.setdefault(d32, []).append((split_name, idx))

    # Single-pass C-vectorized scan over `train_store` for exact SHA-256 overlaps
    exact_match_train_id_by_digest: dict[bytes, str] = {}
    exact_match_train_count_by_digest: dict[bytes, int] = {}
    ascii_train = AA_BYTES_LUT[np.asarray(train_store.tokens_flat, dtype=np.uint8)]
    mv_train = memoryview(ascii_train)
    t_offs = train_store.offsets
    t_lens = train_store.lengths

    if holdout_sha_to_refs:
        for t_idx in range(train_store.n_sequences):
            if int(t_lens[t_idx]) not in holdout_lengths:
                continue
            s0 = int(t_offs[t_idx])
            s1 = int(t_offs[t_idx + 1])
            d32 = hashlib.sha256(mv_train[s0:s1]).digest()
            if d32 in holdout_sha_to_refs:
                exact_match_train_count_by_digest[d32] = exact_match_train_count_by_digest.get(d32, 0) + 1
                if d32 not in exact_match_train_id_by_digest:
                    exact_match_train_id_by_digest[d32] = str(train_ids[t_idx])

    # Optional Layer-2 DIAMOND homology scan (`holdouts` as queries vs `train_store` DB)
    best_diamond_hit: dict[tuple[str, int], dict[str, Any]] = {}
    diamond_meta: dict[str, Any] = {
        "executed": False,
        "sensitivity": None,
        "homolog_min_pident": float(homolog_min_pident),
        "unseen_fold_min_pident": float(unseen_fold_min_pident),
        "n_raw_alignment_rows": 0,
    }

    if diamond_bin is not None and total_holdout_seqs > 0 and train_store.n_sequences > 0:
        sens_flag = (
            f"--{diamond_sensitivity.lstrip('-')}"
            if diamond_sensitivity and diamond_sensitivity != "default"
            else "--sensitive"
        )
        base_tmp = Path(work_dir) if work_dir is not None else Path(tempfile.gettempdir())
        base_tmp.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix="pre_shield_overlap_audit_", dir=str(base_tmp)))
        try:
            train_faa = tmp_dir / "train_target.fasta"
            query_faa = tmp_dir / "holdouts_query.fasta"
            db_prefix = tmp_dir / "train_target_db"
            hits_tsv = tmp_dir / "holdouts_vs_train_hits.tsv"

            with train_faa.open("wb", buffering=1 << 22) as fh_t:
                buf_parts: list[bytes] = []
                buf_bytes = 0
                for t_idx in range(train_store.n_sequences):
                    s0 = int(t_offs[t_idx])
                    s1 = int(t_offs[t_idx + 1])
                    rec_b = b">t_" + str(t_idx).encode("ascii") + b"\n" + bytes(mv_train[s0:s1]) + b"\n"
                    buf_parts.append(rec_b)
                    buf_bytes += len(rec_b)
                    if buf_bytes >= (1 << 22):
                        fh_t.write(b"".join(buf_parts))
                        buf_parts.clear()
                        buf_bytes = 0
                if buf_parts:
                    fh_t.write(b"".join(buf_parts))
                    buf_parts.clear()

            qkey_to_ref: dict[str, tuple[str, int]] = {}
            with query_faa.open("w", encoding="utf-8", buffering=1 << 20) as fh_q:
                q_counter = 0
                for split_name, pdata in holdout_panels.items():
                    for idx, sq in enumerate(pdata["sequences"]):
                        qkey = f"q_{q_counter}"
                        qkey_to_ref[qkey] = (split_name, idx)
                        fh_q.write(f">{qkey}\n{sq.strip().upper()}\n")
                        q_counter += 1

            subprocess.run(
                [
                    str(diamond_bin),
                    "makedb",
                    "--in",
                    str(train_faa),
                    "-d",
                    str(db_prefix),
                    "--tmpdir",
                    str(tmp_dir),
                    "--quiet",
                ],
                check=True,
            )
            train_faa.unlink(missing_ok=True)

            eff_threads = max(1, int(diamond_threads))
            cmd = [
                str(diamond_bin),
                "blastp",
                sens_flag,
                "--masking",
                "0",
                "-p",
                str(eff_threads),
                "-q",
                str(query_faa),
                "-d",
                f"{db_prefix}.dmnd",
                "-o",
                str(hits_tsv),
                "--tmpdir",
                str(tmp_dir),
                "--outfmt",
                "6",
                "qseqid",
                "sseqid",
                "pident",
                "evalue",
                "qcovhsp",
                "scovhsp",
                "--max-target-seqs",
                "25",
                "--quiet",
            ]
            subprocess.run(cmd, check=True)

            n_rows = 0
            if hits_tsv.is_file():
                with hits_tsv.open("r", encoding="utf-8", buffering=1 << 20) as fh_h:
                    for line in fh_h:
                        n_rows += 1
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 6:
                            continue
                        ref = qkey_to_ref.get(parts[0])
                        if ref is None:
                            continue
                        subj_tok = parts[1]
                        t_idx_hit = int(subj_tok[2:]) if subj_tok.startswith("t_") and subj_tok[2:].isdigit() else -1
                        t_sid = str(train_ids[t_idx_hit]) if 0 <= t_idx_hit < len(train_ids) else subj_tok
                        pident = float(parts[2])
                        evalue = float(parts[3])
                        qcov = float(parts[4])
                        scov = float(parts[5])
                        prev = best_diamond_hit.get(ref)
                        if prev is None or pident > float(prev["pident"]) or (
                            pident == float(prev["pident"]) and evalue < float(prev["evalue"])
                        ):
                            best_diamond_hit[ref] = {
                                "pident": pident,
                                "evalue": evalue,
                                "qcovhsp": qcov,
                                "scovhsp": scov,
                                "matched_train_index": t_idx_hit,
                                "matched_train_seq_id": t_sid,
                            }
            diamond_meta.update(
                {
                    "executed": True,
                    "sensitivity": f"{sens_flag} --masking 0",
                    "n_raw_alignment_rows": int(n_rows),
                }
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    del ascii_train

    per_split_results: dict[str, Any] = {}
    for split_name, pdata in holdout_panels.items():
        sids = list(pdata["seq_ids"])
        seqs = list(pdata["sequences"])
        cath_hs = list(pdata.get("cath_hs") or [""] * len(seqs))
        is_unseen_fold = split_name == "eval_unseen_fold"
        threshold_pident = float(unseen_fold_min_pident if is_unseen_fold else homolog_min_pident)

        exact_indices: set[int] = set()
        dm_ge50_indices: set[int] = set()
        dm_ge30_indices: set[int] = set()
        dm_threshold_indices: set[int] = set()
        overlapping_records: list[dict[str, Any]] = []
        max_pident_all = 0.0
        max_pident_clean = 0.0

        for idx, (sid, sq, ch) in enumerate(zip(sids, seqs, cath_hs)):
            b_sq = sq.strip().upper().encode("ascii")
            d32 = hashlib.sha256(b_sq).digest()
            is_exact = d32 in exact_match_train_id_by_digest
            if is_exact:
                exact_indices.add(idx)

            hit = best_diamond_hit.get((split_name, idx))
            pident = float(hit["pident"]) if hit is not None else (100.0 if is_exact else 0.0)
            if pident > max_pident_all:
                max_pident_all = pident

            if diamond_meta["executed"]:
                if pident >= 50.0:
                    dm_ge50_indices.add(idx)
                if pident >= 30.0:
                    dm_ge30_indices.add(idx)
                if pident >= threshold_pident:
                    dm_threshold_indices.add(idx)
                elif is_unseen_fold and hit is not None:
                    if float(hit["evalue"]) < 1e-3 and (
                        float(hit["qcovhsp"]) >= 40.0 or float(hit["scovhsp"]) >= 40.0
                    ):
                        dm_threshold_indices.add(idx)

            is_excluded = is_exact or (idx in dm_threshold_indices)
            if not is_excluded and pident > max_pident_clean:
                max_pident_clean = pident

            if is_excluded:
                matched_tid = (
                    exact_match_train_id_by_digest.get(d32)
                    or (str(hit["matched_train_seq_id"]) if hit is not None else None)
                )
                overlapping_records.append(
                    {
                        "split_index": int(idx),
                        "seq_id": str(sid),
                        "cath_h": str(ch),
                        "length": int(len(b_sq)),
                        "sequence_sha256": d32.hex(),
                        "exact_sha256_match": bool(is_exact),
                        "exact_train_occurrences": int(exact_match_train_count_by_digest.get(d32, 0)),
                        "max_diamond_pident": round(pident, 4) if diamond_meta["executed"] else None,
                        "diamond_evalue": float(hit["evalue"]) if hit is not None else None,
                        "matched_train_seq_id": matched_tid,
                    }
                )

        union_indices = sorted(exact_indices | dm_threshold_indices)
        non_exact_dm50 = sorted(dm_ge50_indices - exact_indices)
        per_split_results[split_name] = {
            "n_sequences": len(seqs),
            "total_residues": int(sum(len(s) for s in seqs)),
            "applied_pident_threshold": threshold_pident,
            "n_exact_sha256_overlap": len(exact_indices),
            "n_diamond_ge_50pct_overlap": len(dm_ge50_indices) if diamond_meta["executed"] else None,
            "n_diamond_ge_50pct_non_exact": len(non_exact_dm50) if diamond_meta["executed"] else None,
            "n_diamond_ge_30pct_overlap": len(dm_ge30_indices) if diamond_meta["executed"] else None,
            "n_excluded_union": len(union_indices),
            "n_clean_after_exclusion": len(seqs) - len(union_indices),
            "max_diamond_pident_all": round(max_pident_all, 4) if diamond_meta["executed"] else None,
            "max_diamond_pident_clean": round(max_pident_clean, 4) if diamond_meta["executed"] else None,
            "excluded_exact_indices": sorted(exact_indices),
            "excluded_diamond_50pct_indices": sorted(dm_ge50_indices),
            "excluded_union_indices": union_indices,
            "overlapping_exact_seq_ids": [sids[i] for i in sorted(exact_indices)],
            "overlapping_diamond_50pct_seq_ids": (
                [sids[i] for i in sorted(dm_ge50_indices)] if diamond_meta["executed"] else []
            ),
            "overlapping_union_seq_ids": [sids[i] for i in union_indices],
            "overlapping_records": overlapping_records,
        }

    return {
        "n_train_sequences": int(train_store.n_sequences),
        "n_train_total_tokens": int(train_store.total_tokens),
        "diamond": diamond_meta,
        "splits": per_split_results,
        "audit_wall_sec": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def evaluate_split_per_sequence_mlm15(
    model: torch.nn.Module,
    store: PackedSequenceStore,
    *,
    eval_seed: int,
    batch_size: int = 128,
    precision: str = "bf16",
    n_draws: int = NUM_EVAL_STRATA,
    mask_rate: float = 0.15,
    compute_temperature_calibration: bool = False,
) -> dict[str, Any]:
    """Run the exact 16-draw deterministic MLM-15% protocol of `evaluate_split_native`, retaining per-sequence logits.

    Each sequence `orig_i` receives its canonical deterministic 16-draw mask determined solely by
    `(orig_i, length_i, draw_idx, eval_seed)`, matching `evaluate_three_tier_bits` in
    `s3_4_flagship_summary.json` while enabling zero-jitter subset filtering.
    """
    if store.n_sequences == 0:
        raise ValueError("Cannot evaluate empty PackedSequenceStore")

    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    ac_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (precision == "bf16" and device.type == "cuda")
        else contextlib.nullcontext()
    )

    n_seq = int(store.n_sequences)
    order_idx = np.argsort(store.lengths, kind="mergesort")
    all_batches = build_canonical_batches(n_seq, batch_size, order_idx=order_idx)

    per_seq_logits_draws: list[list[torch.Tensor]] = [[] for _ in range(n_seq)]
    per_seq_targets_draws: list[list[torch.Tensor]] = [[] for _ in range(n_seq)]
    per_seq_lengths = [int(x) for x in store.lengths.tolist()]
    per_seq_k_mask = [0] * n_seq
    stratum_sums = np.zeros(int(n_draws), dtype=np.float64)

    cal_logits_chunks: list[torch.Tensor] = []
    cal_targets_chunks: list[torch.Tensor] = []
    cal_weights_chunks: list[torch.Tensor] = []

    try:
        for cb in all_batches:
            batch_global_np = cb.indices
            tokens, lengths = store.collate_indices(batch_global_np, device=device, pad_to_multiple=8)
            bsz, max_len = tokens.shape
            global_idx_t = torch.from_numpy(batch_global_np).to(device=device, dtype=torch.int64)
            pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < lengths.unsqueeze(1)

            k_mask = torch.clamp(
                torch.round(lengths.to(dtype=torch.float32) * float(mask_rate)).to(dtype=torch.int64),
                min=1,
            )
            k_mask = torch.minimum(k_mask, lengths.to(dtype=torch.int64))
            for r_i, g_i in enumerate(batch_global_np.tolist()):
                per_seq_k_mask[int(g_i)] = int(k_mask[r_i].item())

            safe_targets = torch.where(valid, tokens, torch.zeros_like(tokens))

            for d in range(int(n_draws)):
                mask = _deterministic_valid_mask(
                    global_idx_t,
                    lengths,
                    k_mask,
                    max_len,
                    draw_idx=d,
                    eval_seed=eval_seed,
                )
                inp = torch.where(mask, MASK_TOKEN_ID, tokens)
                with ac_ctx:
                    logits = model(inp, valid)
                logits_f32 = logits.float()
                tok_bits = (
                    F.cross_entropy(
                        logits_f32.transpose(1, 2), safe_targets, reduction="none"
                    ).to(torch.float64)
                    / LN2
                )
                masked_bits = torch.where(mask, tok_bits, torch.zeros_like(tok_bits))
                h_d = masked_bits.sum(dim=-1) / k_mask.to(dtype=torch.float64)
                stratum_sums[d] += float(h_d.sum().item())

                for r_i, g_i in enumerate(batch_global_np.tolist()):
                    m_row = mask[r_i]
                    per_seq_logits_draws[int(g_i)].append(logits_f32[r_i][m_row].detach().cpu())
                    per_seq_targets_draws[int(g_i)].append(safe_targets[r_i][m_row].detach().cpu())

                if compute_temperature_calibration:
                    w_row = (
                        lengths.to(dtype=torch.float32)
                        / (k_mask.to(dtype=torch.float32) * float(n_draws))
                    ).unsqueeze(1).expand_as(safe_targets)
                    cal_logits_chunks.append(logits[mask].detach().to(device="cpu", dtype=torch.float16))
                    cal_targets_chunks.append(safe_targets[mask].detach().to(device="cpu", dtype=torch.uint8))
                    cal_weights_chunks.append(w_row[mask].detach().to(device="cpu", dtype=torch.float32))
    finally:
        if was_training:
            model.train()

    per_seq_logits = [torch.cat(chunks, dim=0) for chunks in per_seq_logits_draws]
    per_seq_targets = [torch.cat(chunks, dim=0) for chunks in per_seq_targets_draws]

    temp_cal: dict[str, Any] | None = None
    if compute_temperature_calibration and cal_logits_chunks:
        all_cal_lg = torch.cat(cal_logits_chunks, dim=0)
        all_cal_tg = torch.cat(cal_targets_chunks, dim=0)
        all_cal_wt = torch.cat(cal_weights_chunks, dim=0)
        temp_cal = compute_distributed_temperature_calibrated_bits(
            all_cal_lg,
            all_cal_tg,
            weights=all_cal_wt,
            is_distributed=False,
        )
        temp_cal["n_tokens_calibrated"] = int(all_cal_tg.numel())

    return {
        "per_seq_logits": per_seq_logits,
        "per_seq_targets": per_seq_targets,
        "per_seq_lengths": per_seq_lengths,
        "per_seq_k_mask": per_seq_k_mask,
        "draw_bits_per_res": [float(x / float(n_seq)) for x in stratum_sums.tolist()],
        "temperature_calibration": temp_cal,
        "eval_wall_sec": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def _compute_subset_ce_metrics(
    per_seq_logits: Sequence[torch.Tensor | np.ndarray],
    per_seq_targets: Sequence[torch.Tensor | np.ndarray],
    per_seq_lengths: Sequence[int],
    keep_indices: Sequence[int],
    *,
    optimal_temperature_uf: float,
) -> dict[str, Any]:
    """Compute residue-weighted and sequence-mean raw (`T = 1`) & calibrated (`T = T_uf^*`) bits/res on `keep_indices`."""
    if not (math.isfinite(float(optimal_temperature_uf)) and float(optimal_temperature_uf) > 0.0):
        raise ValueError(f"optimal_temperature_uf must be finite and > 0, got {optimal_temperature_uf}")

    if not keep_indices:
        return {
            "n_sequences": 0,
            "total_residues": 0,
            "raw_bits_per_res": None,
            "calibrated_bits_per_res": None,
            "seq_mean_raw_bits_per_res": None,
            "seq_mean_calibrated_bits_per_res": None,
            "token_accuracy": None,
        }

    inv_t = 1.0 / float(optimal_temperature_uf)
    weighted_raw_bits = 0.0
    weighted_cal_bits = 0.0
    seq_raw_sum = 0.0
    seq_cal_sum = 0.0
    total_residues = 0
    total_correct = 0
    total_scored = 0

    for idx in keep_indices:
        z_raw = per_seq_logits[idx]
        y_raw = per_seq_targets[idx]
        z = (
            z_raw.detach().float()
            if isinstance(z_raw, torch.Tensor)
            else torch.as_tensor(z_raw, dtype=torch.float32)
        )
        y = (
            y_raw.detach().long()
            if isinstance(y_raw, torch.Tensor)
            else torch.as_tensor(y_raw, dtype=torch.long)
        )
        L_i = int(per_seq_lengths[idx])
        if int(y.numel()) == 0 or L_i <= 0:
            continue

        ce_raw_bits = F.cross_entropy(z, y, reduction="none").to(torch.float64) / LN2
        if abs(float(optimal_temperature_uf) - 1.0) <= 1e-15:
            ce_cal_bits = ce_raw_bits
        else:
            ce_cal_bits = F.cross_entropy(z * inv_t, y, reduction="none").to(torch.float64) / LN2

        h_raw_i = float(ce_raw_bits.mean().item())
        h_cal_i = float(ce_cal_bits.mean().item())

        weighted_raw_bits += float(L_i) * h_raw_i
        weighted_cal_bits += float(L_i) * h_cal_i
        seq_raw_sum += h_raw_i
        seq_cal_sum += h_cal_i
        total_residues += L_i
        total_correct += int((z.argmax(dim=-1) == y).sum().item())
        total_scored += int(y.numel())

    n_kept = len(keep_indices)
    return {
        "n_sequences": int(n_kept),
        "total_residues": int(total_residues),
        "raw_bits_per_res": float(weighted_raw_bits / float(max(1, total_residues))),
        "calibrated_bits_per_res": float(weighted_cal_bits / float(max(1, total_residues))),
        "seq_mean_raw_bits_per_res": float(seq_raw_sum / float(max(1, n_kept))),
        "seq_mean_calibrated_bits_per_res": float(seq_cal_sum / float(max(1, n_kept))),
        "token_accuracy": float(total_correct / float(max(1, total_scored))),
    }


def summarize_filtered_panel_bits(
    per_seq_logits: Sequence[torch.Tensor | np.ndarray],
    per_seq_targets: Sequence[torch.Tensor | np.ndarray],
    per_seq_lengths: Sequence[int],
    *,
    excluded_exact_indices: Sequence[int] | set[int],
    excluded_diamond_50pct_indices: Sequence[int] | set[int],
    optimal_temperature_uf: float,
    h_unseen_fold_raw: float,
    h_unseen_fold_cal: float,
    h_train_raw: float | None = None,
    h_train_cal: float | None = None,
) -> dict[str, Any]:
    """Summarize unfiltered vs strict net zero-overlap homolog-panel cross-entropy and `delta_h_spec_cal`."""
    n_total = len(per_seq_lengths)
    if len(per_seq_logits) != n_total or len(per_seq_targets) != n_total:
        raise ValueError("Mismatched per-sequence logits/targets/lengths lengths")

    ex_exact = {int(i) for i in excluded_exact_indices}
    ex_dm50 = {int(i) for i in excluded_diamond_50pct_indices}
    ex_union = ex_exact | ex_dm50

    all_idx = list(range(n_total))
    clean_idx = [i for i in all_idx if i not in ex_union]
    clean_exact_only_idx = [i for i in all_idx if i not in ex_exact]
    excl_idx = sorted(ex_union)

    all_m = _compute_subset_ce_metrics(
        per_seq_logits,
        per_seq_targets,
        per_seq_lengths,
        all_idx,
        optimal_temperature_uf=optimal_temperature_uf,
    )
    clean_m = _compute_subset_ce_metrics(
        per_seq_logits,
        per_seq_targets,
        per_seq_lengths,
        clean_idx,
        optimal_temperature_uf=optimal_temperature_uf,
    )
    clean_exact_m = _compute_subset_ce_metrics(
        per_seq_logits,
        per_seq_targets,
        per_seq_lengths,
        clean_exact_only_idx,
        optimal_temperature_uf=optimal_temperature_uf,
    )
    excl_m = (
        _compute_subset_ce_metrics(
            per_seq_logits,
            per_seq_targets,
            per_seq_lengths,
            excl_idx,
            optimal_temperature_uf=optimal_temperature_uf,
        )
        if excl_idx
        else None
    )

    def _enrich_three_tier(block: dict[str, Any]) -> dict[str, Any]:
        out = dict(block)
        if out["raw_bits_per_res"] is None or out["calibrated_bits_per_res"] is None:
            out["delta_h_spec_raw"] = None
            out["delta_h_spec_cal"] = None
            out["delta_h_res_raw"] = None
            out["delta_h_res_cal"] = None
            return out
        h_hom_r = float(out["raw_bits_per_res"])
        h_hom_c = float(out["calibrated_bits_per_res"])
        out["delta_h_spec_raw"] = float(h_unseen_fold_raw - h_hom_r)
        out["delta_h_spec_cal"] = float(h_unseen_fold_cal - h_hom_c)
        out["delta_h_res_raw"] = float(h_hom_r - float(h_train_raw)) if h_train_raw is not None else None
        out["delta_h_res_cal"] = float(h_hom_c - float(h_train_cal)) if h_train_cal is not None else None
        return out

    all_enriched = _enrich_three_tier(all_m)
    clean_base = _enrich_three_tier(clean_m)
    clean_exact_base = _enrich_three_tier(clean_exact_m)

    net_block = {
        "n_sequences_clean": int(clean_base["n_sequences"]),
        "n_excluded_exact": len(ex_exact),
        "n_excluded_diamond_50pct": len(ex_dm50),
        "n_excluded_diamond_50pct_non_exact": len(ex_dm50 - ex_exact),
        "n_excluded_total": len(ex_union),
        "total_residues_clean": int(clean_base["total_residues"]),
        "raw_bits_per_res": clean_base["raw_bits_per_res"],
        "calibrated_bits_per_res": clean_base["calibrated_bits_per_res"],
        "seq_mean_raw_bits_per_res": clean_base["seq_mean_raw_bits_per_res"],
        "seq_mean_calibrated_bits_per_res": clean_base["seq_mean_calibrated_bits_per_res"],
        "token_accuracy": clean_base["token_accuracy"],
        "delta_h_spec_raw": clean_base["delta_h_spec_raw"],
        "delta_h_spec_cal": clean_base["delta_h_spec_cal"],
        "delta_h_res_raw": clean_base["delta_h_res_raw"],
        "delta_h_res_cal": clean_base["delta_h_res_cal"],
    }

    has_exact_both = (
        all_enriched["raw_bits_per_res"] is not None
        and clean_exact_base["raw_bits_per_res"] is not None
        and all_enriched["calibrated_bits_per_res"] is not None
        and clean_exact_base["calibrated_bits_per_res"] is not None
    )
    net_exact_only_block = {
        "n_sequences_clean": int(clean_exact_base["n_sequences"]),
        "n_excluded_exact": len(ex_exact),
        "total_residues_clean": int(clean_exact_base["total_residues"]),
        "raw_bits_per_res": clean_exact_base["raw_bits_per_res"],
        "calibrated_bits_per_res": clean_exact_base["calibrated_bits_per_res"],
        "seq_mean_raw_bits_per_res": clean_exact_base["seq_mean_raw_bits_per_res"],
        "seq_mean_calibrated_bits_per_res": clean_exact_base["seq_mean_calibrated_bits_per_res"],
        "token_accuracy": clean_exact_base["token_accuracy"],
        "delta_h_spec_raw": clean_exact_base["delta_h_spec_raw"],
        "delta_h_spec_cal": clean_exact_base["delta_h_spec_cal"],
        "delta_h_res_raw": clean_exact_base["delta_h_res_raw"],
        "delta_h_res_cal": clean_exact_base["delta_h_res_cal"],
        "net_minus_all_delta": (
            {
                "H_unseen_homolog_raw_net_minus_all_bits_per_res": float(
                    clean_exact_base["raw_bits_per_res"] - all_enriched["raw_bits_per_res"]
                ),
                "H_unseen_homolog_cal_net_minus_all_bits_per_res": float(
                    clean_exact_base["calibrated_bits_per_res"] - all_enriched["calibrated_bits_per_res"]
                ),
                "delta_h_spec_raw_net_minus_all_bits_per_res": float(
                    clean_exact_base["delta_h_spec_raw"] - all_enriched["delta_h_spec_raw"]
                ),
                "delta_h_spec_cal_net_minus_all_bits_per_res": float(
                    clean_exact_base["delta_h_spec_cal"] - all_enriched["delta_h_spec_cal"]
                ),
            }
            if has_exact_both
            else None
        ),
    }

    has_both = (
        all_enriched["raw_bits_per_res"] is not None
        and net_block["raw_bits_per_res"] is not None
        and all_enriched["calibrated_bits_per_res"] is not None
        and net_block["calibrated_bits_per_res"] is not None
    )
    deltas = (
        {
            "H_unseen_homolog_raw_net_minus_all_bits_per_res": float(
                net_block["raw_bits_per_res"] - all_enriched["raw_bits_per_res"]
            ),
            "H_unseen_homolog_cal_net_minus_all_bits_per_res": float(
                net_block["calibrated_bits_per_res"] - all_enriched["calibrated_bits_per_res"]
            ),
            "delta_h_spec_raw_net_minus_all_bits_per_res": float(
                net_block["delta_h_spec_raw"] - all_enriched["delta_h_spec_raw"]
            ),
            "delta_h_spec_cal_net_minus_all_bits_per_res": float(
                net_block["delta_h_spec_cal"] - all_enriched["delta_h_spec_cal"]
            ),
        }
        if has_both
        else None
    )

    return {
        "all_records": all_enriched,
        "net_excluding_exact_only": net_exact_only_block,
        "net_zero_overlap": net_block,
        "excluded_only": excl_m,
        "net_minus_all_delta": deltas,
    }


def audit_track_a_shield_status(
    holdout_panels: Mapping[str, Mapping[str, Any]],
    *,
    track_a_index_json: Path | None = None,
    megacorpus_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit S3.5 Track-A `seq_shards` / shield status and verify code-level shield split coverage."""
    enrich_script = REPO_ROOT / "scripts/pure_sequence_flagship/enrich_full_pure_sequence_corpus.py"
    streamer_script = REPO_ROOT / "scripts/panmodal_arena/stream_xirang_panmodal_megacorpus.py"

    enrich_src = enrich_script.read_text(encoding="utf-8") if enrich_script.is_file() else ""
    streamer_src = streamer_script.read_text(encoding="utf-8") if streamer_script.is_file() else ""

    enrich_covers_all_4 = all(sp in enrich_src for sp in SHIELDED_HOMOLOG_HOLDOUT_SPLITS)
    streamer_covers_all_4 = all(sp in streamer_src for sp in SHIELDED_HOMOLOG_HOLDOUT_SPLITS)

    out: dict[str, Any] = {
        "shield_patch_verified": {
            "required_homolog_holdout_splits": list(SHIELDED_HOMOLOG_HOLDOUT_SPLITS),
            "enrich_s3_4_full_corpus_patched": bool(enrich_covers_all_4),
            "stream_xirang_panmodal_megacorpus_patched": bool(streamer_covers_all_4),
        },
        "track_a_index_inspected": False,
        "local_seq_shards_scanned": False,
        "local_shield_holdout_bin_scanned": False,
    }

    if track_a_index_json is not None and Path(track_a_index_json).is_file():
        idx_p = Path(track_a_index_json).resolve()
        idx_sha = verify_sha256_sidecar(idx_p) if Path(f"{idx_p}.sha256").is_file() else sha256_file(idx_p)
        idx_doc = json.loads(idx_p.read_text(encoding="utf-8"))
        seq_shards = list(idx_doc.get("seq_shards") or [])
        pure_seq_seed_shards = [s for s in seq_shards if str(s.get("source_tag", "")) == "s3_4_expanded_seed"]
        out.update(
            {
                "track_a_index_inspected": True,
                "track_a_index_sha256": idx_sha,
                "track_a_total_sequences": int(idx_doc.get("total_sequences", 0)),
                "track_a_total_sequence_tokens": int(idx_doc.get("total_sequence_tokens", 0)),
                "track_a_n_seq_shards": len(seq_shards),
                "track_a_n_s3_4_seed_shards": len(pure_seq_seed_shards),
                "track_a_s3_4_seed_sequences_active": int(
                    sum(int(s.get("n_sequences_active", 0)) for s in pure_seq_seed_shards)
                ),
            }
        )

    # If a local/mounted megacorpus root with `shield/holdout_sha256.bin` or `seq_shards/` exists, scan exact SHA-256s
    if megacorpus_dir is not None and Path(megacorpus_dir).is_dir():
        m_root = Path(megacorpus_dir).resolve()
        holdout_bin = m_root / "shield/holdout_sha256.bin"
        if holdout_bin.is_file():
            raw_b = holdout_bin.read_bytes()
            shield_shas = {raw_b[o : o + 32] for o in range(0, len(raw_b) - (len(raw_b) % 32), 32)}
            covered_by_split: dict[str, int] = {}
            for sp_name, pdata in holdout_panels.items():
                covered_by_split[sp_name] = sum(
                    1
                    for sq in pdata["sequences"]
                    if hashlib.sha256(sq.strip().upper().encode("ascii")).digest() in shield_shas
                )
            out["local_shield_holdout_bin_scanned"] = True
            out["shield_holdout_bin_covered_counts"] = covered_by_split

        seq_shards_dir = m_root / "seq_shards"
        if seq_shards_dir.is_dir():
            panel_sha_map: dict[bytes, list[tuple[str, str]]] = {}
            for sp_name, pdata in holdout_panels.items():
                for sid, sq in zip(pdata["seq_ids"], pdata["sequences"]):
                    d32 = hashlib.sha256(sq.strip().upper().encode("ascii")).digest()
                    panel_sha_map.setdefault(d32, []).append((sp_name, str(sid)))
            shard_hits_by_split: dict[str, set[str]] = {sp: set() for sp in holdout_panels}
            n_scanned_shards = 0
            for sd in sorted(seq_shards_dir.iterdir()):
                sha_bin = sd / "seq_sha256.bin"
                if sd.is_dir() and sha_bin.is_file():
                    n_scanned_shards += 1
                    raw_s = sha_bin.read_bytes()
                    for o in range(0, len(raw_s) - (len(raw_s) % 32), 32):
                        refs = panel_sha_map.get(raw_s[o : o + 32])
                        if refs:
                            for sp_n, s_id in refs:
                                shard_hits_by_split[sp_n].add(s_id)
            if n_scanned_shards > 0:
                out["local_seq_shards_scanned"] = True
                out["n_local_seq_shards_scanned"] = n_scanned_shards
                out["seq_shards_exact_overlap_counts"] = {
                    sp: len(sids) for sp, sids in shard_hits_by_split.items()
                }

    out["operational_note"] = (
        "S3.5 canonical evaluation uses eval_unseen_fold and eval_unseen_homolog_s3_4_expanded_balanced_full "
        "(0 overlaps). Track-A seq_shards seeded from pre-patch s3_4_expanded_seed inherit the 6 (M500) and "
        "24 (M1000) legacy CATH homolog records unless filtered at evaluation time; both enrich_full_pure_sequence_corpus.py "
        "and prepare_consolidated_3layer_shield now include eval_unseen_homolog_M500 and eval_unseen_homolog_M1000 "
        "automatically for all future shield builds."
    )
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle",
    )
    p.add_argument(
        "--ckpt-path",
        type=Path,
        default=REPO_ROOT
        / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage3_flagship/checkpoints/"
        "s3_4_flagship_pure_seq_nextgen_engram_2x_eq4b_977m_mlm_15_muon_e14_final.pt",
    )
    p.add_argument(
        "--flagship-summary-json",
        type=Path,
        default=REPO_ROOT
        / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage3_flagship/s3_4_flagship_summary.json",
    )
    p.add_argument(
        "--track-a-index-json",
        type=Path,
        default=REPO_ROOT
        / "results/flagship_sizing_and_pretraining/panmodal_flagship/megacorpus_indices/track_a_zero_leakage_index.json",
    )
    p.add_argument("--megacorpus-dir", type=Path, default=None)
    p.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT
        / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage3_flagship/s3_4_legacy_panel_net_backtest.json",
    )
    p.add_argument("--diamond-bin", type=Path, default=None)
    p.add_argument("--diamond-sensitivity", type=str, default="ultra-sensitive")
    p.add_argument("--diamond-threads", type=int, default=16)
    p.add_argument("--work-dir", type=Path, default=Path("/tmp"))
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-draws", type=int, default=16)
    p.add_argument("--git-commit", type=str, default=None)
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()

    bundle_dir = args.bundle_dir.resolve()
    splits_dir = bundle_dir / "splits"
    manifest_path = bundle_dir / "bundle_manifest.json"
    bundle_manifest_sha256 = verify_sha256_sidecar(manifest_path)

    ckpt_path = args.ckpt_path.resolve()
    ckpt_sha256 = verify_sha256_sidecar(ckpt_path)
    print(
        f"[pre-shield-net-backtest] Verified SHA-256 seals:\n"
        f"  bundle_manifest: {bundle_manifest_sha256}\n"
        f"  checkpoint:      {ckpt_sha256}",
        flush=True,
    )

    # 1. Load frozen splits (read-only) and run exact SHA-256 + DIAMOND >=50% overlap audit
    train_npz = splits_dir / "train_s3_4_expanded_balanced_full.npz"
    train_store, train_meta = load_packed_split_npz(train_npz)
    train_ids = [str(x) for x in train_meta["ids"].tolist()]

    holdout_stores: dict[str, PackedSequenceStore] = {}
    holdout_panels: dict[str, dict[str, Any]] = {}
    for sp_name in AUDITED_HOLDOUT_SPLITS:
        st, sids, seqs, chs = load_split_with_decoded_sequences(splits_dir / f"{sp_name}.npz")
        holdout_stores[sp_name] = st
        holdout_panels[sp_name] = {
            "seq_ids": sids,
            "sequences": seqs,
            "cath_hs": chs,
        }

    train_sub_store, _ = load_packed_split_npz(
        splits_dir / "eval_train_sub_s3_4_expanded_balanced_full.npz"
    )

    diamond_bin = resolve_diamond_binary(args.diamond_bin)
    print(
        f"[pre-shield-net-backtest] Auditing 5 holdout splits against train_s3_4_expanded_balanced_full "
        f"({train_store.n_sequences:,} seqs; diamond={'enabled' if diamond_bin else 'unavailable'})...",
        flush=True,
    )
    overlap_audit = detect_exact_and_diamond_overlaps(
        train_store,
        train_ids,
        holdout_panels,
        diamond_bin=diamond_bin,
        work_dir=args.work_dir,
        homolog_min_pident=50.0,
        unseen_fold_min_pident=30.0,
        diamond_sensitivity=args.diamond_sensitivity,
        diamond_threads=args.diamond_threads,
    )
    del train_store, train_meta, train_ids

    for sp_name in AUDITED_HOLDOUT_SPLITS:
        sp_a = overlap_audit["splits"][sp_name]
        print(
            f"  - {sp_name}: exact={sp_a['n_exact_sha256_overlap']}, "
            f"diamond_ge50={sp_a['n_diamond_ge_50pct_overlap']}, "
            f"union_excluded={sp_a['n_excluded_union']}/{sp_a['n_sequences']} "
            f"(max_pident_clean={sp_a['max_diamond_pident_clean']}%)",
            flush=True,
        )

    track_a_shield_audit = audit_track_a_shield_status(
        holdout_panels,
        track_a_index_json=args.track_a_index_json,
        megacorpus_dir=args.megacorpus_dir,
    )

    # 2. Load pure-sequence flagship checkpoint onto 1 GPU and run 16-draw deterministic MLM-15% backtest
    dev = torch.device(args.device)
    use_bf16 = args.dtype in ("bf16", "bfloat16") and dev.type == "cuda"
    torch_dt = torch.bfloat16 if use_bf16 else torch.float32
    precision_str = "bf16" if use_bf16 else "fp32"

    print(
        f"[pre-shield-net-backtest] Loading pure-sequence flagship backbone on {dev} ({precision_str})...",
        flush=True,
    )
    backbone, r_spec, ckpt_meta = load_flagship_backbone(
        ckpt_path,
        device=dev,
        dtype=torch_dt,
    )
    param_counts = count_architecture_parameters(backbone)
    param_counts["n_params_active_compute_equiv"] = compute_active_compute_equivalent_params(
        r_spec.architecture
    )

    # Evaluate `eval_train_sub_s3_4_expanded_balanced_full` (`eval_seed = 20261129`)
    train_sub_eval = evaluate_split_per_sequence_mlm15(
        backbone,
        train_sub_store,
        eval_seed=PURE_SEQ_TRAIN_EVAL_SEED,
        batch_size=args.batch_size,
        precision=precision_str,
        n_draws=args.n_draws,
        compute_temperature_calibration=False,
    )

    # Evaluate `eval_unseen_fold` (`eval_seed = 20261331`) + exact golden-section T_uf^* calibration
    uf_eval = evaluate_split_per_sequence_mlm15(
        backbone,
        holdout_stores["eval_unseen_fold"],
        eval_seed=PURE_SEQ_UNSEEN_FOLD_EVAL_SEED,
        batch_size=args.batch_size,
        precision=precision_str,
        n_draws=args.n_draws,
        compute_temperature_calibration=True,
    )
    uf_temp_cal = uf_eval["temperature_calibration"]
    assert uf_temp_cal is not None
    t_opt_uf = float(uf_temp_cal["optimal_temperature"])
    h_uf_cal_buf = float(uf_temp_cal["calibrated_bits_per_tok"])
    delta_cal_uf = float(uf_temp_cal["Delta_cal"])

    uf_metrics = _compute_subset_ce_metrics(
        uf_eval["per_seq_logits"],
        uf_eval["per_seq_targets"],
        uf_eval["per_seq_lengths"],
        list(range(holdout_stores["eval_unseen_fold"].n_sequences)),
        optimal_temperature_uf=t_opt_uf,
    )
    h_uf_raw = float(uf_metrics["raw_bits_per_res"])
    h_uf_cal = h_uf_cal_buf

    train_sub_metrics = _compute_subset_ce_metrics(
        train_sub_eval["per_seq_logits"],
        train_sub_eval["per_seq_targets"],
        train_sub_eval["per_seq_lengths"],
        list(range(train_sub_store.n_sequences)),
        optimal_temperature_uf=t_opt_uf,
    )
    h_train_raw = float(train_sub_metrics["raw_bits_per_res"])
    h_train_cal = float(train_sub_metrics["calibrated_bits_per_res"])

    # Cross-check reproduction against `s3_4_flagship_summary.json` if present
    summary_repro_check: dict[str, Any] = {"reference_available": False}
    if args.flagship_summary_json is not None and args.flagship_summary_json.is_file():
        ref_doc = load_infosd_json(args.flagship_summary_json)
        ref_nat = (
            (ref_doc.get("pillar_1_three_tier_and_open_sota_panel") or {}).get(
                "native_per_split_calibrated"
            )
            or {}
        )
        ref_h_uf = ref_nat.get("H_unseen_fold")
        ref_h_uf_cal = ref_nat.get("H_unseen_fold_cal")
        ref_t_opt = ref_nat.get("optimal_temperature")
        if ref_h_uf is not None and ref_h_uf_cal is not None and ref_t_opt is not None:
            summary_repro_check = {
                "reference_available": True,
                "reference_H_unseen_fold": float(ref_h_uf),
                "reproduced_H_unseen_fold": h_uf_raw,
                "abs_diff_H_unseen_fold": abs(h_uf_raw - float(ref_h_uf)),
                "reference_H_unseen_fold_cal": float(ref_h_uf_cal),
                "reproduced_H_unseen_fold_cal": h_uf_cal,
                "abs_diff_H_unseen_fold_cal": abs(h_uf_cal - float(ref_h_uf_cal)),
                "reference_optimal_temperature": float(ref_t_opt),
                "reproduced_optimal_temperature": t_opt_uf,
                "abs_diff_optimal_temperature": abs(t_opt_uf - float(ref_t_opt)),
            }

    print(
        f"[pre-shield-net-backtest] eval_unseen_fold: H_raw={h_uf_raw:.6f}, "
        f"H_cal={h_uf_cal:.6f}, T_uf*={t_opt_uf:.6f}, Delta_cal={delta_cal_uf:.6e}",
        flush=True,
    )

    # Evaluate all 4 homolog holdout panels under identical `eval_seed = 20261230` (`16` MLM-15% draws)
    homolog_panels_backtest: dict[str, Any] = {}
    for h_split in SHIELDED_HOMOLOG_HOLDOUT_SPLITS:
        h_eval = evaluate_split_per_sequence_mlm15(
            backbone,
            holdout_stores[h_split],
            eval_seed=PURE_SEQ_HOMOLOG_EVAL_SEED,
            batch_size=args.batch_size,
            precision=precision_str,
            n_draws=args.n_draws,
            compute_temperature_calibration=False,
        )
        ov_sp = overlap_audit["splits"][h_split]
        panel_summary = summarize_filtered_panel_bits(
            h_eval["per_seq_logits"],
            h_eval["per_seq_targets"],
            h_eval["per_seq_lengths"],
            excluded_exact_indices=ov_sp["excluded_exact_indices"],
            excluded_diamond_50pct_indices=ov_sp["excluded_diamond_50pct_indices"],
            optimal_temperature_uf=t_opt_uf,
            h_unseen_fold_raw=h_uf_raw,
            h_unseen_fold_cal=h_uf_cal,
            h_train_raw=h_train_raw,
            h_train_cal=h_train_cal,
        )
        panel_summary["eval_wall_sec"] = h_eval["eval_wall_sec"]
        homolog_panels_backtest[h_split] = panel_summary

        all_b = panel_summary["all_records"]
        net_b = panel_summary["net_zero_overlap"]
        dlt_b = panel_summary["net_minus_all_delta"] or {}
        print(
            f"  - {h_split}: "
            f"all H_cal={all_b['calibrated_bits_per_res']:.6f} (dh_spec_cal={all_b['delta_h_spec_cal']:.6f}) | "
            f"net H_cal={net_b['calibrated_bits_per_res']:.6f} (dh_spec_cal={net_b['delta_h_spec_cal']:.6f}) | "
            f"d(H_cal)={dlt_b.get('H_unseen_homolog_cal_net_minus_all_bits_per_res', 0.0):+.6f}, "
            f"d(dh_spec_cal)={dlt_b.get('delta_h_spec_cal_net_minus_all_bits_per_res', 0.0):+.6f} "
            f"[clean={net_b['n_sequences_clean']}/{all_b['n_sequences']}]",
            flush=True,
        )

    prov = collect_runtime_provenance(
        r_spec,
        repo_root=REPO_ROOT,
        git_commit_override=args.git_commit,
    )
    git_commit = str(prov["git_commit"])

    payload: dict[str, Any] = {
        "schema": BACKTEST_SCHEMA,
        "created_utc": _now_utc(),
        "run_id": r_spec.run_id,
        "objective": r_spec.objective,
        "corpus_arm_id": "s3_4_expanded_balanced_full",
        "git_commit": git_commit,
        "config_sha256": prov["config_sha256"],
        "provenance": prov,
        "checkpoint_sha256": ckpt_sha256,
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "B_ext_inference_bits": 0.0,
        "checkpoint_meta": ckpt_meta,
        "parameter_counts": param_counts,
        "protocol": {
            "readout": "mlm_15",
            "mask_rate": 0.15,
            "n_draws": int(args.n_draws),
            "precision": precision_str,
            "batch_size": int(args.batch_size),
            "train_eval_seed": PURE_SEQ_TRAIN_EVAL_SEED,
            "homolog_eval_seed": PURE_SEQ_HOMOLOG_EVAL_SEED,
            "unseen_fold_eval_seed": PURE_SEQ_UNSEEN_FOLD_EVAL_SEED,
            "H0_bits_aa20": float(LOG2_20),
            "calibration_transfer_rule": (
                "Scalar temperature T_uf^* fit via 32-step golden-section search on eval_unseen_fold "
                "(Eq. 3b) and applied identically across homolog holdout panels so "
                "delta_h_spec_cal = H_unseen_fold_cal(T_uf^*) - H_unseen_homolog(T_uf^*)."
            ),
            "zero_jitter_filtering_rule": (
                "Each holdout record retains its canonical split index orig_i for deterministic "
                "16-draw MLM-15% mask generation; net metrics filter sequence contributions over "
                "surviving zero-overlap indices without mask-reindexing jitter."
            ),
        },
        "anchor_splits": {
            "eval_train_sub_s3_4_expanded_balanced_full": {
                **train_sub_metrics,
                "eval_wall_sec": train_sub_eval["eval_wall_sec"],
            },
            "eval_unseen_fold": {
                **uf_metrics,
                "H_unseen_fold_raw": h_uf_raw,
                "H_unseen_fold_cal": h_uf_cal,
                "optimal_temperature_uf": t_opt_uf,
                "Delta_cal": delta_cal_uf,
                "delta_h_univ_raw": float(LOG2_20 - h_uf_raw),
                "delta_h_univ_cal": float(LOG2_20 - h_uf_cal),
                "temperature_calibration": uf_temp_cal,
                "eval_wall_sec": uf_eval["eval_wall_sec"],
            },
            "flagship_summary_reproduction_check": summary_repro_check,
        },
        "overlap_audit_vs_train_s3_4_expanded_balanced_full": overlap_audit,
        "s3_5_track_a_and_shield_audit": track_a_shield_audit,
        "homolog_panels_zero_retrain_backtest": homolog_panels_backtest,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    assert_no_forbidden_infra_strings(payload, label="s3_4_legacy_panel_net_backtest.json")
    out_path = args.out_json.resolve()
    out_sha = write_json_with_sha256(out_path, payload)
    print(
        f"[pre-shield-net-backtest] Atomically wrote {out_path} (+ .sha256: {out_sha}) "
        f"in {payload['total_wall_sec']:.2f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
