#!/usr/bin/env python3
"""Head-to-Head DDP Evaluator for Multi-Mutant Epistasis Specialization vs Main MLM-15% (Step 1b & Step 2).

Hardened for Spot multi-GPU clusters:
  - Per-model, per-track Eq. (3) ledger & per-assay Eq. (5) incremental SHA-256 disk checkpoint cache
    (`<out_json>.cache/<label>_<ckpt_sha12>/`) so Spot preemptions never lose completed benchmarks.
  - Real-time unbuffered per-track and per-assay progress telemetry (`flush=True`).
  - Cost-sorted (`L * max_k` descending) round-robin DDP assay striping across ranks so heavy high-order
    combinatorial DMS assays distribute evenly across GPUs.
  - Non-blocking exception teardown (never calls `dist.destroy_process_group()` while unwinding an
    exception, eliminating 4-hour NCCL `ALLGATHER` deadlocks when a worker fails fast).
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from src.infosd.distributed_eval import (  # noqa: E402
    build_canonical_batches,
    gather_indexed_objects,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from src.infosd.epistasis_specialization import (  # noqa: E402
    EpistasisObjectiveConfig,
    evaluate_double_mutant_cycles,
    evaluate_epistasis_ledger_ddp,
    evaluate_hetero_epistasis_milestone,
    evaluate_wetlab_enzyme_screening_metrics,
    is_wetlab_enzyme_activity_assay,
    load_wsd_fork_weights,
    parse_mutant_spec,
    score_multimutant_eq5,
)
from src.infosd.panmodal_arena.evaluation import FamilyHomologBank  # noqa: E402
from src.infosd.panmodal_arena.models import (  # noqa: E402
    PanModalArenaModel,
    count_arena_parameters,
)
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    build_toy_arena_spec,
    slugify_token,
    solve_arena_scale,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.provenance import collect_runtime_provenance  # noqa: E402
from src.infosd.supply_demand.corpus import (  # noqa: E402
    Stage2Bundle,
    atomic_write_json_with_sha256,
    sha256_file,
)
from src.infosd.supply_demand.objectives import (  # noqa: E402
    PackedSequenceStore,
    encode_aa_sequence,
)
from src.infosd.supply_demand.training import setup_distributed  # noqa: E402
from src.infosd.synthetic_pool.evaluation import spearman_corr  # noqa: E402
from src.infosd.synthetic_pool.hetero_benchmark import (  # noqa: E402
    HeteroSyntheticBenchmarkStore,
    HeteroSyntheticEvalSuite,
)

HEAD_TO_HEAD_SCHEMA = "epistasis_l0_head_to_head_eval_receipt"


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log_progress(msg: str, *, rank: int | None = None, rank0_only: bool = False) -> None:
    if rank0_only and rank not in (None, 0):
        return
    rk_tag = f"[rank={rank}] " if rank is not None else ""
    print(f"[{_now_utc_iso()}] [epistasis-eval] {rk_tag}{msg}", flush=True)


def _load_verified_cached_json(path: Path) -> dict[str, Any] | None:
    sha_p = path.with_name(f"{path.name}.sha256")
    if not (path.is_file() and sha_p.is_file()):
        return None
    try:
        parts = sha_p.read_text(encoding="utf-8").strip().split()
        if not parts or parts[0] != sha256_file(path):
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def is_head_to_head_eval_verified(eval_json_path: Path | str) -> bool:
    """Return True iff `eval_json_path` exists, matches `.sha256`, has `status == 'complete'`, and non-empty `models`."""
    doc = _load_verified_cached_json(Path(eval_json_path))
    if doc is None:
        return False
    if doc.get("status") != "complete":
        return False
    if doc.get("schema") not in (HEAD_TO_HEAD_SCHEMA, "epistasis_head_to_head_eval"):
        return False
    models = doc.get("models")
    if not isinstance(models, Mapping) or len(models) == 0:
        return False
    if not all(isinstance(v, Mapping) and len(v) > 0 for v in models.values()):
        return False
    eval_cfg = doc.get("eval_config")
    if isinstance(eval_cfg, Mapping) and eval_cfg.get("mlm15_checkpoint_name") is not None and len(models) < 2:
        return False
    return True


def _ndcg_at_frac(scores: np.ndarray, labels: np.ndarray, frac: float = 0.10) -> float:
    n = int(labels.size)
    if n < 2:
        return 0.0
    k = max(1, int(math.ceil(float(frac) * float(n))))
    rel = labels - float(np.min(labels))
    if float(np.max(rel)) <= 1e-12:
        return 0.0
    pred_ord = np.argsort(-scores, kind="mergesort")[:k]
    ideal_ord = np.argsort(-rel, kind="mergesort")[:k]
    discounts = np.log2(np.arange(2, k + 2, dtype=np.float64))
    dcg = float(np.sum(rel[pred_ord] / discounts))
    idcg = float(np.sum(rel[ideal_ord] / discounts))
    return float(dcg / idcg) if idcg > 1e-12 else 0.0


def _top_frac_enrichment(scores: np.ndarray, labels: np.ndarray, frac: float = 0.01) -> float:
    n = int(labels.size)
    if n < 20:
        return 1.0
    k = max(1, int(math.ceil(float(frac) * float(n))))
    true_top = set(np.argsort(-labels, kind="mergesort")[:k].tolist())
    pred_top = np.argsort(-scores, kind="mergesort")[:k].tolist()
    hits = sum(1 for i in pred_top if i in true_top)
    expected = float(k * k) / float(n)
    return float(hits) / max(1e-9, expected)


@torch.no_grad()
def _evaluate_hetero_panel_eq5_vs_add_ddp(
    raw_model: PanModalArenaModel,
    suite: HeteroSyntheticEvalSuite,
    *,
    stratum: str,
    track: str,
    batch_size: int = 64,
    precision: str = "bf16",
) -> dict[str, Any]:
    panel = suite.get_mutational_panel(stratum)
    wt_seqs = panel["wt_sequences"]
    wt_fids = panel["wt_family_ids"]
    mut_wt_idx = panel["mut_wt_index"]
    is_dbl = panel["mut_is_double"]
    pos_i = panel["mut_pos_i"]
    pos_j = panel["mut_pos_j"]
    wt_i = panel["mut_wt_aa_i"]
    wt_j = panel["mut_wt_aa_j"]
    aa_i = panel["mut_aa_i"]
    aa_j = panel["mut_aa_j"]

    ensemble = suite.store.load_ensemble()
    n_wts = int(wt_seqs.shape[0])
    ctx = resolve_eval_dist_context()
    wt_batches = build_canonical_batches(n_wts, 1)
    my_wt_batches = stripe_canonical_batches(wt_batches, ctx.rank, ctx.world_size)

    local_tot: list[tuple[int, float]] = []
    local_add: list[tuple[int, float]] = []

    for cb in my_wt_batches:
        w_i = int(cb.indices[0])
        sel = np.flatnonzero(mut_wt_idx == w_i)
        if sel.size == 0:
            continue
        wt_str = str(wt_seqs[w_i])
        fam = ensemble.get_family(int(wt_fids[w_i]))
        _, morph = fam.morph_for_length(len(wt_str))

        mut_list: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
        for k_idx in sel.tolist():
            if int(is_dbl[k_idx]) == 1:
                mut_list.append(
                    (
                        (int(pos_i[k_idx]), int(pos_j[k_idx])),
                        (int(wt_i[k_idx]), int(wt_j[k_idx])),
                        (int(aa_i[k_idx]), int(aa_j[k_idx])),
                    )
                )
            else:
                mut_list.append(((int(pos_i[k_idx]),), (int(wt_i[k_idx]),), (int(aa_i[k_idx]),)))

        res = score_multimutant_eq5(
            raw_model,
            wt_str,
            mut_list,
            track=track,
            coords_ncaco=morph.coords_ncaco,
            z1_ids=morph.z1_3di.astype(np.int64),
            batch_size=batch_size,
            precision=precision,
            use_trie_cache=True,
        )
        for loc_m, g_idx in enumerate(sel.tolist()):
            local_tot.append((int(g_idx), float(-res.delta_e_total[loc_m])))
            local_add.append((int(g_idx), float(-res.delta_e_add[loc_m])))

    g_tot = np.asarray([sc for _, sc in gather_indexed_objects(local_tot)], dtype=np.float64)
    g_add = np.asarray([sc for _, sc in gather_indexed_objects(local_add)], dtype=np.float64)

    dbl_mask = np.asarray(is_dbl, dtype=np.int64) == 1
    pred_epi_dbl = (g_tot - g_add)[dbl_mask]
    gt_epi_candidates = [k for k in ("epistasis_total", "ddg_epistasis", "delta_e_epistasis") if k in panel]
    nonadd_rho = None
    if gt_epi_candidates and int(np.sum(dbl_mask)) >= 3:
        gt_epi = np.asarray(panel[gt_epi_candidates[0]], dtype=np.float64)[dbl_mask]
        nonadd_rho = float(spearman_corr(pred_epi_dbl, gt_epi))

    return {
        "eq5_path_integral": suite.evaluate_mutational_predictions(g_tot, stratum=stratum),
        "marginal_additive": suite.evaluate_mutational_predictions(g_add, stratum=stratum),
        "double_mutant_nonadd_epistasis_spearman": nonadd_rho,
    }


def _estimate_assay_work_weight(assay: Mapping[str, Any]) -> int:
    wt = str(assay.get("wildtype") or "")
    seq_len = max(1, len(wt))
    vars_raw = assay.get("variants") or []
    sample_step = max(1, len(vars_raw) // 512)
    max_colons = 1
    for idx in range(0, len(vars_raw), sample_step):
        v0 = vars_raw[idx][0]
        if isinstance(v0, str) and ":" in v0:
            c = v0.count(":") + 1
            if c > max_colons:
                max_colons = c
    return seq_len * seq_len * max_colons


@torch.no_grad()
def _evaluate_natural_multimutant_assays_ddp(
    raw_model: PanModalArenaModel,
    bundle: Stage2Bundle,
    *,
    model_label: str,
    cache_dir: Path | None = None,
    expected_cache_key: str = "",
    max_multimutants_per_assay: int = 1024,
    batch_size: int = 64,
    precision: str = "bf16",
    eval_seed: int = 20261208,
) -> dict[str, Any]:
    pg_doc = bundle.load_proteingym() or {}
    assays = pg_doc.get("assays") or []
    indexed_multi_assays: list[tuple[int, dict[str, Any], int]] = []
    orig_idx = 0
    for a in assays:
        wt = str(a.get("wildtype") or "")
        if not wt or len(wt) > int(raw_model.spec.max_seq_len):
            continue
        vars_raw = a.get("variants") or []
        if any(isinstance(v[0], str) and ":" in v[0] for v in vars_raw):
            indexed_multi_assays.append((orig_idx, a, _estimate_assay_work_weight(a)))
            orig_idx += 1

    # Sort descending by estimated O(L^2 * k) forward work so round-robin rank striping balances all GPUs
    cost_sorted = sorted(indexed_multi_assays, key=lambda item: (-item[2], item[0]))

    ctx = resolve_eval_dist_context()
    my_assigned = cost_sorted[ctx.rank :: ctx.world_size]
    assay_cache_dir = (cache_dir / "assays") if cache_dir is not None else None
    if assay_cache_dir is not None:
        assay_cache_dir.mkdir(parents=True, exist_ok=True)

    _log_progress(
        f"[{model_label}] Starting ProteinGym multi-mutant Eq.(5) evaluation across "
        f"{len(indexed_multi_assays)} assays (world_size={ctx.world_size}, local_assays={len(my_assigned)})...",
        rank=ctx.rank,
        rank0_only=True,
    )

    local_records: list[tuple[int, dict[str, Any]]] = []
    for loc_pos, (a_idx, assay, _) in enumerate(my_assigned, start=1):
        t_assay = time.perf_counter()
        dms_id = str(assay.get("dms_id") or f"assay_{a_idx}")
        cache_file = (
            assay_cache_dir / f"assay_{a_idx:03d}_{slugify_token(dms_id)[:48]}.json"
            if assay_cache_dir is not None
            else None
        )
        if cache_file is not None:
            cached_doc = _load_verified_cached_json(cache_file)
            if cached_doc is not None and cached_doc.get("cache_key") == expected_cache_key:
                rec_cached = cached_doc.get("record")
                if isinstance(rec_cached, dict) and "wetlab_screening" in rec_cached:
                    local_records.append((a_idx, rec_cached))
                    _log_progress(
                        f"[{model_label}] [{loc_pos}/{len(my_assigned)}] CACHE-HIT {dms_id}",
                        rank=ctx.rank,
                    )
                    continue

        wt_str = str(assay["wildtype"])
        wt_tok = encode_aa_sequence(wt_str).astype(np.int64)
        stratum = str(assay.get("fold_stratum") or "unknown")

        raw_singles: list[tuple[str, float]] = []
        raw_multis: list[tuple[str, float]] = []
        for raw_v in assay.get("variants") or []:
            m_str = str(raw_v[0]).strip()
            y_val = float(raw_v[1])
            if not math.isfinite(y_val) or not m_str:
                continue
            if ":" in m_str:
                raw_multis.append((m_str, y_val))
            else:
                raw_singles.append((m_str, y_val))

        singles_map: dict[tuple[int, int], tuple[str, float]] = {}
        for m_str, y_val in raw_singles:
            try:
                pm = parse_mutant_spec(m_str, wt_tok, strip_unchanged_sites=True)
            except Exception:
                continue
            if len(pm.positions) == 1:
                singles_map[(pm.positions[0], pm.mut_aa_ids[0])] = (m_str, y_val)

        # Avoid parsing 500k unused multi-mutant strings on huge combinatorial libraries
        cap_m = int(max_multimutants_per_assay)
        multi_entries: list[tuple[str, float, tuple[int, ...], tuple[int, ...]]] = []
        if len(raw_multis) > cap_m * 4:
            rng = np.random.Generator(np.random.PCG64([int(eval_seed), int(a_idx), 0x6A09E667]))
            perm_m = rng.permutation(len(raw_multis))
            chosen_idx_pairs: list[tuple[int, tuple[str, float, tuple[int, ...], tuple[int, ...]]]] = []
            for r_i in perm_m.tolist():
                m_str, y_val = raw_multis[int(r_i)]
                try:
                    pm = parse_mutant_spec(m_str, wt_tok, strip_unchanged_sites=True)
                except Exception:
                    continue
                if len(pm.positions) >= 2:
                    chosen_idx_pairs.append((int(r_i), (m_str, y_val, pm.positions, pm.mut_aa_ids)))
                    if len(chosen_idx_pairs) >= cap_m:
                        break
            chosen_idx_pairs.sort(key=lambda it: it[0])
            multi_entries = [it[1] for it in chosen_idx_pairs]
        else:
            for m_str, y_val in raw_multis:
                try:
                    pm = parse_mutant_spec(m_str, wt_tok, strip_unchanged_sites=True)
                except Exception:
                    continue
                k = len(pm.positions)
                if k == 1:
                    singles_map[(pm.positions[0], pm.mut_aa_ids[0])] = (m_str, y_val)
                elif k >= 2:
                    multi_entries.append((m_str, y_val, pm.positions, pm.mut_aa_ids))
            if len(multi_entries) > cap_m:
                rng = np.random.Generator(np.random.PCG64([int(eval_seed), int(a_idx), 0x6A09E667]))
                pick = np.sort(rng.choice(len(multi_entries), size=cap_m, replace=False))
                multi_entries = [multi_entries[int(i)] for i in pick.tolist()]

        if len(multi_entries) < 5:
            continue

        needed_singles: dict[tuple[int, int], tuple[str, float]] = {}
        for _, _, pos_t, mut_t in multi_entries:
            if len(pos_t) == 2:
                k_a = (pos_t[0], mut_t[0])
                k_b = (pos_t[1], mut_t[1])
                if k_a in singles_map and k_b in singles_map:
                    needed_singles[k_a] = singles_map[k_a]
                    needed_singles[k_b] = singles_map[k_b]

        ordered_single_keys = sorted(needed_singles.keys())
        all_specs: list[str] = [needed_singles[k][0] for k in ordered_single_keys] + [m[0] for m in multi_entries]
        score_res = score_multimutant_eq5(
            raw_model,
            wt_str,
            all_specs,
            track="pure_seq",
            batch_size=batch_size,
            precision=precision,
            use_trie_cache=True,
        )

        n_s = len(ordered_single_keys)
        single_pred_map = {k: float(score_res.delta_e_total[i]) for i, k in enumerate(ordered_single_keys)}
        m_tot = score_res.delta_e_total[n_s:]
        m_add = score_res.delta_e_add[n_s:]
        m_ord = score_res.mutation_orders[n_s:]
        m_y = np.asarray([m[1] for m in multi_entries], dtype=np.float64)

        by_order: dict[str, dict[str, float | int]] = {}
        for bucket_label, mask_b in (
            ("all_k_ge_2", m_ord >= 2),
            ("k_2", m_ord == 2),
            ("k_3", m_ord == 3),
            ("k_4", m_ord == 4),
            ("k_ge_5", m_ord >= 5),
        ):
            cnt = int(np.sum(mask_b))
            if cnt >= 5:
                yb = m_y[mask_b]
                tb = m_tot[mask_b]
                ab = m_add[mask_b]
                by_order[bucket_label] = {
                    "n_variants": cnt,
                    "spearman_eq5": float(spearman_corr(tb, yb)),
                    "spearman_add": float(spearman_corr(ab, yb)),
                    "ndcg10_eq5": _ndcg_at_frac(tb, yb, 0.10),
                    "ndcg10_add": _ndcg_at_frac(ab, yb, 0.10),
                    "top1pct_enrich_eq5": _top_frac_enrichment(tb, yb, 0.01),
                    "top1pct_enrich_add": _top_frac_enrichment(ab, yb, 0.01),
                }

        ya_l, yb_l, yab_l, ea_l, eb_l, eab_l = [], [], [], [], [], []
        for loc_i, (_, y_ab, pos_t, mut_t) in enumerate(multi_entries):
            if len(pos_t) != 2:
                continue
            ka = (pos_t[0], mut_t[0])
            kb = (pos_t[1], mut_t[1])
            if ka in single_pred_map and kb in single_pred_map:
                ya_l.append(needed_singles[ka][1])
                yb_l.append(needed_singles[kb][1])
                yab_l.append(y_ab)
                ea_l.append(single_pred_map[ka])
                eb_l.append(single_pred_map[kb])
                eab_l.append(float(m_tot[loc_i]))

        cycle_metrics: dict[str, Any] | None = None
        is_tsubo = "Tsuboyama_2023" in dms_id
        y_wt_assay_est: float | None = (
            float(assay["y_wt"]) if assay.get("y_wt") is not None else None
        )
        if y_wt_assay_est is None and singles_map:
            all_single_y_for_wt = np.asarray([v[1] for v in singles_map.values()], dtype=np.float64)
            y_wt_assay_est = (
                float(np.percentile(all_single_y_for_wt, 90.0))
                if is_tsubo
                else float(np.median(all_single_y_for_wt))
            )

        if len(yab_l) >= 10:
            all_single_y = np.asarray([v[1] for v in singles_map.values()], dtype=np.float64)
            y_wt_est = float(y_wt_assay_est) if y_wt_assay_est is not None else float(np.median(all_single_y))
            dead_fl = float(np.percentile(all_single_y, 10.0))
            tau_est = max(0.15, 0.25 * float(np.std(all_single_y)))
            cycle_metrics = evaluate_double_mutant_cycles(
                y_wt=y_wt_est,
                y_single_a=ya_l,
                y_single_b=yb_l,
                y_double_ab=yab_l,
                delta_e_single_a=ea_l,
                delta_e_single_b=eb_l,
                delta_e_double_total=eab_l,
                dead_floor=dead_fl,
                sign_epistasis_tau=tau_est,
            )

        single_y_lookup = {k: float(v[1]) for k, v in singles_map.items()}
        multi_spec_strs = [m[0] for m in multi_entries]
        wetlab_screening = {
            "eq5_path_integral": evaluate_wetlab_enzyme_screening_metrics(
                m_tot,
                m_y,
                y_wt=y_wt_assay_est,
                wt_sequence=wt_tok,
                mutant_specs=multi_spec_strs,
                single_mutant_activities=single_y_lookup,
                positive_score_threshold=0.0,
            ),
            "marginal_additive": evaluate_wetlab_enzyme_screening_metrics(
                m_add,
                m_y,
                y_wt=y_wt_assay_est,
                wt_sequence=wt_tok,
                mutant_specs=multi_spec_strs,
                single_mutant_activities=single_y_lookup,
                positive_score_threshold=0.0,
            ),
        }

        rec_out = {
            "dms_id": dms_id,
            "fold_stratum": stratum,
            "coarse_selection_type": str(assay.get("coarse_selection_type") or "Unknown"),
            "is_wetlab_enzyme_activity": bool(is_wetlab_enzyme_activity_assay(assay)),
            "is_tsuboyama_megascale_ddg_cycle": bool(is_tsubo),
            "n_unique_contexts_evaluated": int(score_res.n_unique_contexts_evaluated),
            "by_order": by_order,
            "wetlab_screening": wetlab_screening,
            "double_mutant_cycles": cycle_metrics,
        }
        if cache_file is not None:
            atomic_write_json_with_sha256(
                cache_file,
                {"cache_key": expected_cache_key, "a_idx": int(a_idx), "record": rec_out},
            )
        local_records.append((a_idx, rec_out))
        rho_eq5 = by_order.get("all_k_ge_2", {}).get("spearman_eq5", float("nan"))
        rho_add = by_order.get("all_k_ge_2", {}).get("spearman_add", float("nan"))
        _log_progress(
            f"[{model_label}] [{loc_pos}/{len(my_assigned)}] {dms_id} "
            f"(L={len(wt_str)}, n_multi={len(multi_entries)}, ctx={score_res.n_unique_contexts_evaluated}) "
            f"done in {time.perf_counter() - t_assay:.2f}s | rho_eq5={rho_eq5:.4f} rho_add={rho_add:.4f}",
            rank=ctx.rank,
        )

    gathered = [rec for _, rec in gather_indexed_objects(local_records)]

    def _agg_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        order_summary: dict[str, Any] = {}
        for bucket in ("all_k_ge_2", "k_2", "k_3", "k_4", "k_ge_5"):
            rows = [r["by_order"][bucket] for r in sub if bucket in r["by_order"]]
            if rows:
                order_summary[bucket] = {
                    "n_assays": len(rows),
                    "total_variants": int(sum(int(x["n_variants"]) for x in rows)),
                    "mean_spearman_eq5": float(np.mean([float(x["spearman_eq5"]) for x in rows])),
                    "mean_spearman_add": float(np.mean([float(x["spearman_add"]) for x in rows])),
                    "delta_spearman_eq5_minus_add": float(
                        np.mean([float(x["spearman_eq5"]) - float(x["spearman_add"]) for x in rows])
                    ),
                    "mean_ndcg10_eq5": float(np.mean([float(x["ndcg10_eq5"]) for x in rows])),
                    "mean_ndcg10_add": float(np.mean([float(x["ndcg10_add"]) for x in rows])),
                }
        cyc_rows = [r["double_mutant_cycles"] for r in sub if r["double_mutant_cycles"] is not None]
        tsubo_rows = [
            r["double_mutant_cycles"]
            for r in sub
            if r["is_tsuboyama_megascale_ddg_cycle"] and r["double_mutant_cycles"] is not None
        ]

        def _agg_cycles(crows: list[dict[str, Any]]) -> dict[str, Any] | None:
            if not crows:
                return None
            return {
                "n_assays": len(crows),
                "total_cycles": int(sum(int(c["n_cycles_total"]) for c in crows)),
                "total_cycles_after_dead_floor": int(
                    sum(int(c["n_cycles_after_dead_floor_filter"]) for c in crows)
                ),
                "mean_double_spearman_eq5_total": float(
                    np.mean([float(c["double_fitness_spearman_eq5_total"]) for c in crows])
                ),
                "mean_double_spearman_linear_add": float(
                    np.mean([float(c["double_fitness_spearman_linear_add"]) for c in crows])
                ),
                "mean_nonadd_residual_spearman_eq5_epi": float(
                    np.mean([float(c["nonadd_residual_spearman_eq5_epi"]) for c in crows])
                ),
                "mean_nonadd_residual_spearman_boltzmann_eq5_total": float(
                    np.mean([float(c["nonadd_residual_spearman_boltzmann_eq5_total"]) for c in crows])
                ),
                "mean_nonadd_residual_spearman_boltzmann_1d_add": float(
                    np.mean([float(c["nonadd_residual_spearman_boltzmann_1d_add"]) for c in crows])
                ),
                "mean_sign_epistasis_auroc_delta_e_epi": float(
                    np.mean(
                        [
                            float(c["sign_epistasis_auroc_delta_e_epi"])
                            for c in crows
                            if int(c["n_compensatory_sign_epistasis"]) > 0
                        ]
                        or [0.5]
                    )
                ),
            }

        wl_rows = [r["wetlab_screening"] for r in sub if isinstance(r.get("wetlab_screening"), Mapping)]

        def _mean_non_none(vals: list[float | None]) -> float | None:
            clean = [float(v) for v in vals if v is not None]
            return float(np.mean(clean)) if clean else None

        wetlab_summary: dict[str, Any] | None = None
        if wl_rows:
            eq5_wl = [w["eq5_path_integral"] for w in wl_rows]
            add_wl = [w["marginal_additive"] for w in wl_rows]
            wetlab_summary = {
                "n_assays": len(wl_rows),
                "mean_signed_spearman_eq5": float(np.mean([float(x["signed_spearman_rho"]) for x in eq5_wl])),
                "mean_signed_spearman_add": float(np.mean([float(x["signed_spearman_rho"]) for x in add_wl])),
                "mean_ndcg_at_10pct_eq5": float(np.mean([float(x["ndcg_at_10pct"]) for x in eq5_wl])),
                "mean_ndcg_at_10pct_add": float(np.mean([float(x["ndcg_at_10pct"]) for x in add_wl])),
                "mean_top_24_hit_rate_eq5": _mean_non_none([x.get("top_24_hit_rate") for x in eq5_wl]),
                "mean_top_24_hit_rate_add": _mean_non_none([x.get("top_24_hit_rate") for x in add_wl]),
                "mean_top_96_hit_rate_eq5": _mean_non_none([x.get("top_96_hit_rate") for x in eq5_wl]),
                "mean_top_96_hit_rate_add": _mean_non_none([x.get("top_96_hit_rate") for x in add_wl]),
                "mean_top_24_beneficial_over_wt_hit_rate_eq5": _mean_non_none(
                    [x.get("top_24_beneficial_over_wt_hit_rate") for x in eq5_wl]
                ),
                "mean_top_24_beneficial_over_wt_hit_rate_add": _mean_non_none(
                    [x.get("top_24_beneficial_over_wt_hit_rate") for x in add_wl]
                ),
                "mean_top_96_beneficial_over_wt_hit_rate_eq5": _mean_non_none(
                    [x.get("top_96_beneficial_over_wt_hit_rate") for x in eq5_wl]
                ),
                "mean_top_96_beneficial_over_wt_hit_rate_add": _mean_non_none(
                    [x.get("top_96_beneficial_over_wt_hit_rate") for x in add_wl]
                ),
                "mean_compensatory_sign_epistasis_recall_eq5": _mean_non_none(
                    [x.get("compensatory_sign_epistasis_recall") for x in eq5_wl]
                ),
                "mean_compensatory_sign_epistasis_recall_add": _mean_non_none(
                    [x.get("compensatory_sign_epistasis_recall") for x in add_wl]
                ),
            }

        return {
            "n_multi_assays": len(sub),
            "by_mutation_order": order_summary,
            "wetlab_screening_summary": wetlab_summary,
            "all_double_mutant_cycles": _agg_cycles(cyc_rows),
            "tsuboyama_megascale_ddg_cycles": _agg_cycles(tsubo_rows),
        }

    return {
        "overall": _agg_subset(gathered),
        "wetlab_enzyme_activity": _agg_subset([r for r in gathered if r.get("is_wetlab_enzyme_activity")]),
        "unseen_fold": _agg_subset([r for r in gathered if r["fold_stratum"] == "unseen_fold"]),
        "seen_family": _agg_subset([r for r in gathered if r["fold_stratum"] != "unseen_fold"]),
        "per_assay": gathered,
    }


def _evaluate_one_checkpoint(
    ckpt_path: Path,
    *,
    label: str,
    model_spec: Any,
    pool_type: str,
    hetero_bundle_dir: Path | None,
    natural_bundle_dir: Path | None,
    natural_arm_id: str,
    max_eval_sequences: int,
    max_multimutants_per_assay: int,
    precision: str,
    device: torch.device,
    seed: int,
    cache_root: Path | None = None,
    config_sha256: str = "",
) -> dict[str, Any]:
    ctx = resolve_eval_dist_context()
    t0 = time.perf_counter()
    raw_model = PanModalArenaModel(model_spec).to(device)
    ckpt_meta = load_wsd_fork_weights(raw_model, ckpt_path, device=device)
    raw_model.eval()
    obj_cfg = EpistasisObjectiveConfig(level="L0")

    ckpt_sha = str(ckpt_meta["fork_checkpoint_sha256"])
    cache_key = f"{ckpt_sha}:{config_sha256}"
    model_cache_dir: Path | None = None
    if cache_root is not None:
        model_cache_dir = cache_root / f"{slugify_token(label)}_{ckpt_sha[:12]}"
        model_cache_dir.mkdir(parents=True, exist_ok=True)
        full_model_cache = model_cache_dir / "model_eval_complete.json"
        cached_full = _load_verified_cached_json(full_model_cache)
        if cached_full is not None and cached_full.get("cache_key") == cache_key:
            _log_progress(
                f"[{label}] Loaded complete cached checkpoint evaluation ({ckpt_path.name})",
                rank=ctx.rank,
                rank0_only=True,
            )
            return dict(cached_full["result"])

    _log_progress(
        f"[{label}] Loaded checkpoint {ckpt_path.name} (sha256={ckpt_sha[:12]}...) for pool={pool_type}",
        rank=ctx.rank,
        rank0_only=True,
    )

    if pool_type == "hetero_synthetic":
        assert hetero_bundle_dir is not None
        store = HeteroSyntheticBenchmarkStore(hetero_bundle_dir)
        suite = HeteroSyntheticEvalSuite(hetero_bundle_dir)
        tr_ds = store.get_split("train")
        tr_packed = PackedSequenceStore(
            tokens_flat=tr_ds.tokens_flat,
            offsets=tr_ds.offsets,
            lengths=tr_ds.lengths,
        )
        hom_bank = FamilyHomologBank(
            tr_packed,
            tr_ds.family_codes.tolist(),
            max_homologs=model_spec.max_homologs,
        )
        by_track: dict[str, Any] = {}
        for trk in ("pure_seq", "3d_cond", "joint_3d_homolog"):
            t_trk = time.perf_counter()
            ms_rec = evaluate_hetero_epistasis_milestone(
                raw_model,
                store,
                suite,
                epoch=ckpt_meta["source_epoch"],
                objective_cfg=obj_cfg,
                track=trk,
                homolog_bank=hom_bank,
                max_eval_sequences=max_eval_sequences,
                batch_size=32,
                precision=precision,
                eval_seed=seed,
            )
            ms_rec["panel_eq5_vs_additive"] = {
                "seen_family": _evaluate_hetero_panel_eq5_vs_add_ddp(
                    raw_model, suite, stratum="seen_family", track=trk, batch_size=64, precision=precision
                ),
                "unseen_fold": _evaluate_hetero_panel_eq5_vs_add_ddp(
                    raw_model, suite, stratum="unseen_fold", track=trk, batch_size=64, precision=precision
                ),
            }
            by_track[trk] = ms_rec
            _log_progress(
                f"[{label}] Hetero track={trk} done in {time.perf_counter() - t_trk:.2f}s "
                f"(patch_epi={ms_rec.get('delta_h_epi_patch', 0.0):.5f}, "
                f"null_epi={ms_rec.get('delta_h_epi_null_control', 0.0):.5f})",
                rank=ctx.rank,
                rank0_only=True,
            )
        result_het = {
            "label": label,
            "checkpoint": ckpt_meta,
            "param_counts": count_arena_parameters(raw_model),
            "tracks": by_track,
            "wall_sec": round(time.perf_counter() - t0, 3),
        }
        if model_cache_dir is not None and ctx.rank == 0:
            atomic_write_json_with_sha256(
                model_cache_dir / "model_eval_complete.json",
                {"cache_key": cache_key, "result": result_het},
            )
        if ctx.is_distributed:
            dist.barrier()
        return result_het

    assert natural_bundle_dir is not None
    nat_bundle = Stage2Bundle(natural_bundle_dir)
    nat_train_store, tr_meta = nat_bundle.load_split(f"train_{natural_arm_id}")
    hom_bank_nat = FamilyHomologBank(
        nat_train_store,
        tr_meta["cath_h"].tolist(),
        max_homologs=model_spec.max_homologs,
    )
    ledgers_by_track: dict[str, Any] = {}
    for trk in ("pure_seq", "3d_cond", "joint_3d_homolog"):
        trk_cache = (model_cache_dir / f"eq3_ledger_{trk}.json") if model_cache_dir is not None else None
        cached_trk = _load_verified_cached_json(trk_cache) if trk_cache is not None else None
        if cached_trk is not None and cached_trk.get("cache_key") == cache_key:
            ledgers_by_track[trk] = cached_trk["ledger"]
            _log_progress(
                f"[{label}] CACHE-HIT Eq.(3) ledger track={trk}",
                rank=ctx.rank,
                rank0_only=True,
            )
            continue

        t_trk = time.perf_counter()
        l_res = evaluate_epistasis_ledger_ddp(
            raw_model,
            natural_bundle=nat_bundle,
            track=trk,
            homolog_bank=hom_bank_nat,
            max_proteins=min(64, int(max_eval_sequences)),
            batch_size=32,
            precision=precision,
            evaluate_nonadditive_couplings=False,
            eval_seed=seed,
        )
        ledgers_by_track[trk] = l_res
        if trk_cache is not None and ctx.rank == 0:
            atomic_write_json_with_sha256(trk_cache, {"cache_key": cache_key, "ledger": l_res})
        if ctx.is_distributed:
            dist.barrier()
        p_epi = l_res.get("ledgers", {}).get("patch", {}).get("delta_h_epi", 0.0)
        d_epi = l_res.get("ledgers", {}).get("distal", {}).get("delta_h_epi", 0.0)
        _log_progress(
            f"[{label}] Eq.(3) ledger track={trk} done in {time.perf_counter() - t_trk:.2f}s "
            f"(patch_epi={p_epi:.5f}, distal_epi={d_epi:.5f})",
            rank=ctx.rank,
            rank0_only=True,
        )

    t_dms = time.perf_counter()
    multimutant_dms = _evaluate_natural_multimutant_assays_ddp(
        raw_model,
        nat_bundle,
        model_label=label,
        cache_dir=model_cache_dir,
        expected_cache_key=cache_key,
        max_multimutants_per_assay=max_multimutants_per_assay,
        batch_size=64,
        precision=precision,
        eval_seed=seed,
    )
    ov_k2 = multimutant_dms.get("overall", {}).get("by_mutation_order", {}).get("all_k_ge_2", {})
    _log_progress(
        f"[{label}] All ProteinGym multi-mutant assays done in {time.perf_counter() - t_dms:.2f}s "
        f"(n_assays={ov_k2.get('n_assays', 0)}, mean_rho_eq5={ov_k2.get('mean_spearman_eq5', 0.0):.4f}, "
        f"mean_rho_add={ov_k2.get('mean_spearman_add', 0.0):.4f})",
        rank=ctx.rank,
        rank0_only=True,
    )

    result_nat = {
        "label": label,
        "natural_arm_id": natural_arm_id,
        "checkpoint": ckpt_meta,
        "param_counts": count_arena_parameters(raw_model),
        "eq3_ledgers_by_track": ledgers_by_track,
        "eq5_multimutant_benchmarks": multimutant_dms,
        "wall_sec": round(time.perf_counter() - t0, 3),
    }
    if model_cache_dir is not None and ctx.rank == 0:
        atomic_write_json_with_sha256(
            model_cache_dir / "model_eval_complete.json",
            {"cache_key": cache_key, "result": result_nat},
        )
    if ctx.is_distributed:
        dist.barrier()
    return result_nat


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Head-to-Head Epistasis vs Main MLM-15% DDP Evaluator")
    p.add_argument("--eval-id", type=str, required=True)
    p.add_argument("--pool-type", type=str, choices=("hetero_synthetic", "natural"), required=True)
    p.add_argument("--arch-family", type=str, default="isd_champion_moe_attnres_se3")
    p.add_argument("--scale-tier", type=str, default="35m_iso_active")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--l0-checkpoint", type=Path, required=True)
    p.add_argument("--l0-label", type=str, default="l0_epistasis")
    p.add_argument("--mlm15-checkpoint", type=Path, default=None)
    p.add_argument("--mlm15-label", type=str, default="main_mlm_15")
    p.add_argument("--hetero-bundle-dir", type=Path, default=None)
    p.add_argument("--natural-bundle-dir", type=Path, default=None)
    p.add_argument("--natural-arm-id", type=str, default="M500")
    p.add_argument("--max-eval-sequences", type=int, default=64)
    p.add_argument("--max-multimutants-per-assay", type=int, default=1024)
    p.add_argument("--precision", type=str, choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out-json", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    was_dist_initialized = dist.is_available() and dist.is_initialized()
    ctx = setup_distributed(device=args.device)
    owns_pg = (
        (not was_dist_initialized)
        and dist.is_available()
        and dist.is_initialized()
        and int(os.environ.get("WORLD_SIZE", "1")) > 1
    )
    clean_completion = False

    try:
        tier_low = str(args.scale_tier).strip().lower()
        if tier_low in ("toy", "toy_64d"):
            model_spec = build_toy_arena_spec(args.arch_family, max_seq_len=int(args.max_seq_len))
        else:
            model_spec = solve_arena_scale(args.arch_family, args.scale_tier, max_seq_len=int(args.max_seq_len))
        cfg_snapshot = {
            "eval_id": args.eval_id,
            "pool_type": args.pool_type,
            "model_spec": model_spec.to_dict(),
            "l0_checkpoint_name": args.l0_checkpoint.name,
            "mlm15_checkpoint_name": (args.mlm15_checkpoint.name if args.mlm15_checkpoint is not None else None),
            "natural_arm_id": args.natural_arm_id,
            "max_eval_sequences": int(args.max_eval_sequences),
            "max_multimutants_per_assay": int(args.max_multimutants_per_assay),
            "precision": args.precision,
            "seed": int(args.seed),
        }
        prov = collect_runtime_provenance(cfg_snapshot)
        eff_cache_dir = (
            Path(args.cache_dir)
            if args.cache_dir is not None
            else args.out_json.with_name(f"{args.out_json.stem}.cache")
        )

        models_out: dict[str, Any] = {}
        if args.mlm15_checkpoint is not None:
            models_out[args.mlm15_label] = _evaluate_one_checkpoint(
                args.mlm15_checkpoint,
                label=args.mlm15_label,
                model_spec=model_spec,
                pool_type=args.pool_type,
                hetero_bundle_dir=args.hetero_bundle_dir,
                natural_bundle_dir=args.natural_bundle_dir,
                natural_arm_id=args.natural_arm_id,
                max_eval_sequences=int(args.max_eval_sequences),
                max_multimutants_per_assay=int(args.max_multimutants_per_assay),
                precision=args.precision,
                device=ctx.device,
                seed=int(args.seed),
                cache_root=eff_cache_dir,
                config_sha256=str(prov["config_sha256"]),
            )

        models_out[args.l0_label] = _evaluate_one_checkpoint(
            args.l0_checkpoint,
            label=args.l0_label,
            model_spec=model_spec,
            pool_type=args.pool_type,
            hetero_bundle_dir=args.hetero_bundle_dir,
            natural_bundle_dir=args.natural_bundle_dir,
            natural_arm_id=args.natural_arm_id,
            max_eval_sequences=int(args.max_eval_sequences),
            max_multimutants_per_assay=int(args.max_multimutants_per_assay),
            precision=args.precision,
            device=ctx.device,
            seed=int(args.seed),
            cache_root=eff_cache_dir,
            config_sha256=str(prov["config_sha256"]),
        )

        payload = {
            "schema": HEAD_TO_HEAD_SCHEMA,
            "status": "complete",
            "eval_id": args.eval_id,
            "pool_type": args.pool_type,
            "config_sha256": prov["config_sha256"],
            "provenance": prov,
            "eval_config": cfg_snapshot,
            "models": models_out,
            "completed_utc": _now_utc_iso(),
        }
        if ctx.rank == 0:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            assert_no_forbidden_infra_strings(payload, label="head_to_head_eval_receipt")
            atomic_write_json_with_sha256(args.out_json, payload)
            _log_progress(f"Wrote verified receipt {args.out_json}", rank=0, rank0_only=True)
        if ctx.is_distributed:
            dist.barrier()
        clean_completion = True
        return 0
    finally:
        # NEVER call `destroy_process_group()` while unwinding an exception: peer ranks may be
        # inside `ALLGATHER`, causing a 4-hour NCCL collective timeout before torchrun sees the exit.
        if clean_completion and owns_pg and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
