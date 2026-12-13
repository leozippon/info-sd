"""Synchronous checkpoint probes for Chapter 6.3: mutation ranking, 5-fold geometric Ridge CV, T=0.5 generation."""
from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .backbone import (
    PAD_TOKEN_ID,
    SPECIAL_TOKEN_ID,
    VOCAB_AA,
    canonicalize_objective,
)
from .data import (
    AA20,
    AA_TO_ID,
    ClosedLoopCorpus,
    _autocast_ctx,
    decode_aa_tokens,
    encode_aa_sequence,
)

_MUT_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xa) & np.isfinite(ya)
    if int(m.sum()) < 3 or float(np.std(xa[m])) == 0.0 or float(np.std(ya[m])) == 0.0:
        return 0.0
    val = float(spearmanr(xa[m], ya[m]).statistic)
    return val if math.isfinite(val) else 0.0


def _fast_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    lbl = np.asarray(labels, dtype=np.bool_)
    n_pos = int(lbl.sum())
    n_neg = int(lbl.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(np.asarray(scores, dtype=np.float64), method="average")
    return float((ranks[lbl].sum() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _parse_mut_string(mut_str: str) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for part in str(mut_str).replace(":", ";").split(";"):
        m = _MUT_RE.match(part.strip().upper())
        if m is None:
            raise ValueError(f"Cannot parse mutation token {part!r}")
        wt_c, pos1, mut_c = m.groups()
        out.append((int(pos1) - 1, AA_TO_ID[wt_c], AA_TO_ID[mut_c]))
    return out


@torch.no_grad()
def _score_ar_nll_sum(
    model: nn.Module,
    seqs_uint8: np.ndarray,
    *,
    batch_size: int,
    precision: str,
) -> np.ndarray:
    device = next(model.parameters()).device
    ac_ctx = _autocast_ctx(device, precision)
    n_seq, seq_len = seqs_uint8.shape
    out = np.empty(n_seq, dtype=np.float64)
    toks_all = torch.from_numpy(seqs_uint8.astype(np.int64, copy=False))
    for s in range(0, n_seq, max(1, int(batch_size))):
        e = min(n_seq, s + int(batch_size))
        tgt = toks_all[s:e].to(device=device)
        bsz = tgt.shape[0]
        inp = torch.empty_like(tgt)
        inp[:, 0] = SPECIAL_TOKEN_ID
        if seq_len > 1:
            inp[:, 1:] = tgt[:, :-1]
        attn = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        with ac_ctx:
            logits = model(inp, attn)
        ce = F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none")
        out[s:e] = ce.sum(dim=-1).cpu().numpy()
    return out


@torch.no_grad()
def _score_mlm_site_logprobs(
    model: nn.Module,
    wt_enc: np.ndarray,
    positions: Sequence[int] | np.ndarray,
    *,
    batch_size: int,
    precision: str,
) -> np.ndarray:
    device = next(model.parameters()).device
    ac_ctx = _autocast_ctx(device, precision)
    seq_len = int(wt_enc.size)
    wt_t = torch.from_numpy(wt_enc.astype(np.int64, copy=False)).to(device=device)
    pos_arr = np.asarray(positions, dtype=np.int64)
    n_pos = int(pos_arr.size)
    masked_lp = np.empty((n_pos, VOCAB_AA), dtype=np.float32)

    for s in range(0, n_pos, max(1, int(batch_size))):
        p_chunk = pos_arr[s : s + int(batch_size)]
        cur = int(p_chunk.size)
        inp = wt_t.unsqueeze(0).expand(cur, -1).clone()
        row_ar = torch.arange(cur, device=device, dtype=torch.long)
        pos_t = torch.from_numpy(p_chunk).to(device=device, dtype=torch.long)
        inp[row_ar, pos_t] = SPECIAL_TOKEN_ID
        attn = torch.ones((cur, seq_len), dtype=torch.bool, device=device)
        with ac_ctx:
            logits = model(inp, attn)
        site_logits = logits[row_ar, pos_t].float()
        masked_lp[s : s + cur] = F.log_softmax(site_logits, dim=-1).cpu().numpy()
    return masked_lp


@torch.no_grad()
def evaluate_mutation_ranking_probes(
    model: nn.Module,
    *,
    objective: str,
    megascale_payload: Mapping[str, Any] | None = None,
    proteingym_payload: Mapping[str, Any] | None = None,
    max_megascale_domains: int | None = 40,
    max_proteingym_assays: int | None = 24,
    max_variants_per_domain: int | None = 256,
    milestone_only: bool = True,
    batch_size: int = 128,
    precision: str = "bf16",
) -> dict[str, Any]:
    """Fast DDP-parallel batched zero-shot mutation ranking on MegaScale ddG and ProteinGym."""
    canon = canonicalize_objective(objective)
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1
    out: dict[str, Any] = {}

    try:
        if megascale_payload is not None:
            domains = list(megascale_payload.get("domains", []))
            if max_megascale_domains is not None and len(domains) > int(max_megascale_domains):
                step = max(1, len(domains) // int(max_megascale_domains))
                domains = domains[::step][: int(max_megascale_domains)]

            local_ms: list[tuple[int, str, float]] = []
            for d_idx in range(rank, len(domains), world):
                dom = domains[d_idx]
                wt_seq = str(dom["wildtype"])
                wt_enc = encode_aa_sequence(wt_seq)
                variants = dom["variants"]
                if max_variants_per_domain is not None and len(variants) > int(max_variants_per_domain):
                    step_v = max(1, len(variants) // int(max_variants_per_domain))
                    variants = variants[::step_v][: int(max_variants_per_domain)]
                if len(variants) < 3:
                    continue
                pos_arr = np.asarray([int(v[0]) for v in variants], dtype=np.int64)
                wt_ids = np.asarray([AA_TO_ID[str(v[1])] for v in variants], dtype=np.int64)
                mut_ids = np.asarray([AA_TO_ID[str(v[2])] for v in variants], dtype=np.int64)
                targets = np.asarray([float(v[3]) for v in variants], dtype=np.float64)
                stratum = str(dom.get("stratum", "unknown"))

                if canon == "ar":
                    n_var = len(variants)
                    seqs = np.repeat(wt_enc[None, :], n_var + 1, axis=0)
                    seqs[1:, :][np.arange(n_var), pos_arr] = mut_ids.astype(np.uint8)
                    nlls = _score_ar_nll_sum(raw_model, seqs, batch_size=batch_size, precision=precision)
                    scores = nlls[0] - nlls[1:]
                else:
                    uniq_pos = np.unique(pos_arr)
                    p2i = {int(p): i for i, p in enumerate(uniq_pos)}
                    masked_lp = _score_mlm_site_logprobs(
                        raw_model, wt_enc, uniq_pos, batch_size=batch_size, precision=precision
                    )
                    mapped = np.asarray([p2i[int(p)] for p in pos_arr], dtype=np.int64)
                    scores = masked_lp[mapped, mut_ids] - masked_lp[mapped, wt_ids]
                local_ms.append((d_idx, stratum, _safe_spearman(scores, targets)))

            if is_dist:
                gathered_ms: list[Any] = [None] * world
                dist.all_gather_object(gathered_ms, local_ms)
                all_ms = sorted([x for sub in gathered_ms for x in sub], key=lambda t: t[0])
            else:
                all_ms = local_ms

            rhos = [r for _, _, r in all_ms]
            by_stratum_ms: dict[str, list[float]] = defaultdict(list)
            for _, st, r in all_ms:
                by_stratum_ms[st].append(r)
            out["megascale_n_domains"] = len(rhos)
            out["megascale_spearman"] = float(np.mean(rhos)) if rhos else float("nan")
            out["megascale_by_stratum"] = {
                st: {"n_domains": len(vals), "spearman_mean": float(np.mean(vals))}
                for st, vals in sorted(by_stratum_ms.items())
            }

        if proteingym_payload is not None:
            raw_assays = list(proteingym_payload.get("assays", []))
            if milestone_only and any("in_milestone_subset" in a for a in raw_assays):
                assays = [a for a in raw_assays if a.get("in_milestone_subset", False)]
            else:
                assays = raw_assays
            if max_proteingym_assays is not None and len(assays) > int(max_proteingym_assays):
                step = max(1, len(assays) // int(max_proteingym_assays))
                assays = assays[::step][: int(max_proteingym_assays)]

            local_pg: list[tuple[int, str, str, float]] = []
            for a_idx in range(rank, len(assays), world):
                assay = assays[a_idx]
                wt_seq = str(assay["wildtype"])
                if len(wt_seq) > 384:
                    continue
                wt_enc = encode_aa_sequence(wt_seq)
                all_vars = assay["variants"]
                if milestone_only and "milestone_variant_indices" in assay:
                    variants = [all_vars[i] for i in assay["milestone_variant_indices"]]
                else:
                    variants = all_vars
                if max_variants_per_domain is not None and len(variants) > int(max_variants_per_domain):
                    step_v = max(1, len(variants) // int(max_variants_per_domain))
                    variants = variants[::step_v][: int(max_variants_per_domain)]
                if len(variants) < 3:
                    continue
                parsed = [_parse_mut_string(str(v[0])) for v in variants]
                targets = np.asarray([float(v[1]) for v in variants], dtype=np.float64)
                cluster = str(assay.get("cluster_id", assay.get("dms_id", "c0")))
                stratum = str(assay.get("fold_stratum", "unannotated"))

                if canon == "ar":
                    n_var = len(parsed)
                    seqs = np.repeat(wt_enc[None, :], n_var + 1, axis=0)
                    for idx, mlist in enumerate(parsed):
                        for p0, _w, m_id in mlist:
                            if 0 <= p0 < wt_enc.size:
                                seqs[idx + 1, p0] = m_id
                    nlls = _score_ar_nll_sum(raw_model, seqs, batch_size=batch_size, precision=precision)
                    scores = nlls[0] - nlls[1:]
                else:
                    uniq_pos = sorted({p0 for mlist in parsed for (p0, _, _) in mlist if 0 <= p0 < wt_enc.size})
                    p2i = {p: i for i, p in enumerate(uniq_pos)}
                    masked_lp = _score_mlm_site_logprobs(
                        raw_model, wt_enc, uniq_pos, batch_size=batch_size, precision=precision
                    )
                    scores = np.empty(len(parsed), dtype=np.float64)
                    for idx, mlist in enumerate(parsed):
                        s_val = 0.0
                        for p0, w_id, m_id in mlist:
                            if p0 in p2i:
                                pi = p2i[p0]
                                s_val += float(masked_lp[pi, m_id] - masked_lp[pi, w_id])
                        scores[idx] = s_val
                local_pg.append((a_idx, cluster, stratum, _safe_spearman(scores, targets)))

            if is_dist:
                gathered_pg: list[Any] = [None] * world
                dist.all_gather_object(gathered_pg, local_pg)
                all_pg = sorted([x for sub in gathered_pg for x in sub], key=lambda t: t[0])
            else:
                all_pg = local_pg

            a_rhos: list[float] = []
            c_rhos: dict[str, list[float]] = defaultdict(list)
            st_rhos: dict[str, list[float]] = defaultdict(list)
            for _, cl, st, rho in all_pg:
                a_rhos.append(rho)
                c_rhos[cl].append(rho)
                st_rhos[st].append(rho)
            c_means = [float(np.mean(v)) for v in c_rhos.values() if v]
            out["proteingym_n_assays"] = len(a_rhos)
            out["proteingym_assay_spearman"] = float(np.mean(a_rhos)) if a_rhos else float("nan")
            out["proteingym_cluster_spearman"] = float(np.mean(c_means)) if c_means else float("nan")
            out["proteingym_by_stratum"] = {
                st: {"n_assays": len(vals), "spearman_mean": float(np.mean(vals))}
                for st, vals in sorted(st_rhos.items())
            }
    finally:
        if was_training:
            raw_model.train()
    return out


@torch.no_grad()
def _extract_final_representations(
    model: nn.Module,
    corpus: ClosedLoopCorpus,
    *,
    objective: str,
    batch_size: int = 32,
    precision: str = "bf16",
    active_3d: bool = False,
) -> list[np.ndarray]:
    """Extract frozen final-layer hidden states [L_i, d] per sequence (handling AR shift cleanly)."""
    canon = canonicalize_objective(objective)
    device = next(model.parameters()).device
    ac_ctx = _autocast_ctx(device, precision)
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    reps: list[np.ndarray] = []
    try:
        for s in range(0, corpus.n_sequences, batch_size):
            e = min(corpus.n_sequences, s + batch_size)
            idx_arr = np.arange(s, e, dtype=np.int64)
            toks, lens, ca, cm, s3di = corpus.collate_batch_with_3di(idx_arr, device=device)
            bsz, max_len = toks.shape
            has_struct = (ca is not None) or (s3di is not None)
            act_t = torch.full((bsz,), bool(active_3d), dtype=torch.bool, device=device) if has_struct else None

            if canon == "ar":
                inp = torch.full((bsz, max_len + 1), PAD_TOKEN_ID, dtype=torch.long, device=device)
                inp[:, 0] = SPECIAL_TOKEN_ID
                pos = torch.arange(max_len, device=device).unsqueeze(0)
                valid_tok = pos < lens.unsqueeze(1)
                inp[:, 1:] = torch.where(valid_tok, toks, PAD_TOKEN_ID)
                pos_ext = torch.arange(max_len + 1, device=device).unsqueeze(0)
                attn = pos_ext < (lens + 1).unsqueeze(1)
                ca_ext = None
                cm_ext = None
                s3di_ext = None
                if ca is not None and cm is not None:
                    ca_ext = F.pad(ca, (0, 0, 1, 0), value=0.0)
                    cm_ext = F.pad(cm, (1, 0), value=False)
                if s3di is not None:
                    from .backbone import STRUCT_3DI_PAD_ID
                    s3di_ext = F.pad(s3di, (1, 0), value=STRUCT_3DI_PAD_ID)
                with ac_ctx:
                    h = raw_model.forward_hidden(
                        inp,
                        attn,
                        ca_coords=ca_ext,
                        coord_mask=cm_ext,
                        struct_3di=s3di_ext,
                        active_3d=act_t,
                    )
                h = h[:, 1 : max_len + 1, :]
            else:
                pos = torch.arange(max_len, device=device).unsqueeze(0)
                attn = pos < lens.unsqueeze(1)
                inp = torch.where(attn, toks, PAD_TOKEN_ID)
                with ac_ctx:
                    h = raw_model.forward_hidden(
                        inp,
                        attn,
                        ca_coords=ca,
                        coord_mask=cm,
                        struct_3di=s3di,
                        active_3d=act_t,
                    )

            h_np = h.float().cpu().numpy()
            for r_i, l_val in enumerate(lens.cpu().numpy()):
                reps.append(h_np[r_i, : int(l_val)].copy())
    finally:
        if was_training:
            raw_model.train()
    return reps


def _fit_ridge_closed_form(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Fit Ridge regression with intercept using standardized features."""
    x_mean = x.mean(axis=0, keepdims=True)
    y_mean = float(y.mean())
    xc = x - x_mean
    yc = y - y_mean
    d = xc.shape[1]
    gram = xc.T @ xc + float(lam) * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(gram, xc.T @ yc)
    b = y_mean - float(np.asarray(x_mean @ w).item())
    return w, b


def evaluate_geometric_linear_probes(
    model: nn.Module,
    unseen_fold_corpus: ClosedLoopCorpus,
    *,
    objective: str,
    max_domains: int = 256,
    n_folds: int = 5,
    ridge_lambdas: tuple[float, ...] = (1.0, 10.0, 100.0),
    active_3d: bool = False,
    precision: str = "bf16",
    seed: int = 20261213,
) -> dict[str, float]:
    """5-fold fold-disjoint Ridge CV for solvent burial R^2 and long-range contact P@L/5 & AUROC."""
    if not unseen_fold_corpus.has_3d:
        return {"burial_r2": float("nan"), "contact_p_at_l5": float("nan"), "contact_auroc": float("nan")}

    rng = np.random.Generator(np.random.PCG64(seed))
    n_dom = min(int(max_domains), unseen_fold_corpus.n_sequences)
    sel_idx = np.sort(rng.permutation(unseen_fold_corpus.n_sequences)[:n_dom])
    sub = unseen_fold_corpus.subset(sel_idx)
    reps = _extract_final_representations(
        model, sub, objective=objective, batch_size=32, precision=precision, active_3d=active_3d
    )

    # Compute 3D burial & long-range contact targets per domain
    burial_y_list: list[np.ndarray] = []
    valid_dom_indices: list[int] = []
    pair_x_pos_neg: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for i in range(sub.n_sequences):
        s, e = int(sub.offsets[i]), int(sub.offsets[i + 1])
        ca = sub.ca_coords_flat[s:e]
        cm = sub.coord_mask_flat[s:e]
        l_i = ca.shape[0]
        if int(cm.sum()) < 30:
            continue
        diff = ca[:, None, :] - ca[None, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=-1))
        idx = np.arange(l_i)
        sep = np.abs(idx[:, None] - idx[None, :])
        cm_pair = cm[:, None] & cm[None, :]

        # Smooth burial coordination proxy in [0, 1]
        bur_mask = cm_pair & (sep >= 6)
        coord_num = np.where(bur_mask, 1.0 / (1.0 + np.exp((dmat - 10.5) * 0.75)), 0.0).sum(axis=-1)
        c_valid = coord_num[cm]
        z_bur = (coord_num - c_valid.mean()) / (c_valid.std() + 1e-6)
        burial_y = 1.0 / (1.0 + np.exp(-1.35 * z_bur))
        burial_y_list.append(burial_y.astype(np.float64))
        valid_dom_indices.append(i)

        # Long-range contact pairs |i - j| >= 24, d_CA < 8.5 A
        ii, jj = np.triu_indices(l_i, k=24)
        valid_p = cm[ii] & cm[jj]
        ii, jj = ii[valid_p], jj[valid_p]
        if ii.size == 0:
            pair_x_pos_neg.append((np.zeros((0, 2 * reps[i].shape[1])), np.zeros((0,)), ii, jj))
            continue
        labels = (dmat[ii, jj] < 8.5).astype(np.float64)
        h = reps[i].astype(np.float64)
        feats_all = np.concatenate([h[ii] + h[jj], h[ii] * h[jj]], axis=-1)
        pair_x_pos_neg.append((feats_all, labels, ii, jj))

    if len(valid_dom_indices) < n_folds:
        return {"burial_r2": float("nan"), "contact_p_at_l5": float("nan"), "contact_auroc": float("nan")}

    # Group domains by fold_id into 5 fold-disjoint CV splits
    fold_groups: dict[str, list[int]] = defaultdict(list)
    for local_i, dom_i in enumerate(valid_dom_indices):
        fold_groups[str(sub.fold_ids[dom_i])].append(local_i)
    sorted_folds = sorted(fold_groups.keys())
    rng.shuffle(sorted_folds)
    cv_bins: list[list[int]] = [[] for _ in range(n_folds)]
    for f_idx, f_key in enumerate(sorted_folds):
        cv_bins[f_idx % n_folds].extend(fold_groups[f_key])

    # 1) Burial 5-fold CV R^2 (picking best ridge_lambda via CV mean)
    best_bur_r2 = -1e9
    for lam in ridge_lambdas:
        preds_all: list[np.ndarray] = []
        trues_all: list[np.ndarray] = []
        for f_k in range(n_folds):
            val_ids = set(cv_bins[f_k])
            tr_ids = [j for j in range(len(valid_dom_indices)) if j not in val_ids]
            if not val_ids or not tr_ids:
                continue
            x_tr = np.vstack([reps[valid_dom_indices[j]][sub.coord_mask_flat[sub.offsets[valid_dom_indices[j]] : sub.offsets[valid_dom_indices[j] + 1]]] for j in tr_ids]).astype(np.float64)
            y_tr = np.concatenate([burial_y_list[j][sub.coord_mask_flat[sub.offsets[valid_dom_indices[j]] : sub.offsets[valid_dom_indices[j] + 1]]] for j in tr_ids])
            w, b = _fit_ridge_closed_form(x_tr, y_tr, lam)
            for j in val_ids:
                dom_i = valid_dom_indices[j]
                cm = sub.coord_mask_flat[sub.offsets[dom_i] : sub.offsets[dom_i + 1]]
                x_v = reps[dom_i][cm].astype(np.float64)
                y_v = burial_y_list[j][cm]
                preds_all.append(x_v @ w + b)
                trues_all.append(y_v)
        if preds_all:
            yp = np.concatenate(preds_all)
            yt = np.concatenate(trues_all)
            ss_res = float(np.sum((yt - yp) ** 2))
            ss_tot = float(np.sum((yt - yt.mean()) ** 2))
            r2 = 1.0 - ss_res / max(1e-12, ss_tot)
            best_bur_r2 = max(best_bur_r2, r2)

    # 2) Long-range contact 5-fold CV P@L/5 and AUROC
    best_p_l5 = float("nan")
    best_auroc = float("nan")
    best_score_sum = -1e9
    for lam in ridge_lambdas:
        dom_p_l5: list[float] = []
        dom_auroc: list[float] = []
        for f_k in range(n_folds):
            val_ids = set(cv_bins[f_k])
            tr_ids = [j for j in range(len(valid_dom_indices)) if j not in val_ids]
            if not val_ids or not tr_ids:
                continue
            x_tr_list: list[np.ndarray] = []
            y_tr_list: list[np.ndarray] = []
            for j in tr_ids:
                feats, lbls, _, _ = pair_x_pos_neg[j]
                if lbls.size == 0:
                    continue
                pos_idx = np.flatnonzero(lbls > 0.5)
                neg_idx = np.flatnonzero(lbls < 0.5)
                if pos_idx.size == 0 or neg_idx.size == 0:
                    continue
                take_p = pos_idx[rng.permutation(pos_idx.size)[: min(32, pos_idx.size)]]
                take_n = neg_idx[rng.permutation(neg_idx.size)[: min(32, neg_idx.size)]]
                sel = np.concatenate([take_p, take_n])
                x_tr_list.append(feats[sel])
                y_tr_list.append(lbls[sel])
            if not x_tr_list:
                continue
            w, b = _fit_ridge_closed_form(np.vstack(x_tr_list), np.concatenate(y_tr_list), lam)
            for j in val_ids:
                feats, lbls, _, _ = pair_x_pos_neg[j]
                if lbls.size == 0 or lbls.sum() == 0 or lbls.sum() == lbls.size:
                    continue
                scores = feats @ w + b
                l_dom = int(sub.lengths[valid_dom_indices[j]])
                top_k = max(1, l_dom // 5)
                top_idx = np.argsort(scores)[::-1][:top_k]
                dom_p_l5.append(float(lbls[top_idx].mean()))
                auc = _fast_auroc(scores, lbls)
                if math.isfinite(auc):
                    dom_auroc.append(auc)
        if dom_p_l5:
            p_mean = float(np.mean(dom_p_l5))
            a_mean = float(np.mean(dom_auroc)) if dom_auroc else float("nan")
            if p_mean > best_score_sum:
                best_score_sum = p_mean
                best_p_l5 = p_mean
                best_auroc = a_mean

    return {
        "burial_r2": float(best_bur_r2) if best_bur_r2 > -1e8 else float("nan"),
        "contact_p_at_l5": float(best_p_l5),
        "contact_auroc": float(best_auroc),
    }


def build_kmer_train_index(train_corpus: ClosedLoopCorpus, k: int = 5) -> dict[str, Any]:
    """Build compact 5-mer inverted index over training sequences for fast similarity lookup."""
    kmer_to_seqs: dict[int, list[int]] = defaultdict(list)
    seqs_str: list[str] = []
    pow_20 = np.array([20 ** (k - 1 - j) for j in range(k)], dtype=np.int64)
    for i in range(train_corpus.n_sequences):
        toks = train_corpus.get_tokens(i)
        seqs_str.append(decode_aa_tokens(toks))
        if toks.size < k:
            continue
        # Rolling base-20 k-mer hashes (subsampled stride 1, unique per sequence)
        seen: set[int] = set()
        for p in range(toks.size - k + 1):
            code = int(np.dot(toks[p : p + k].astype(np.int64), pow_20))
            if code not in seen:
                seen.add(code)
                kmer_to_seqs[code].append(i)
    # Convert lists to compact arrays
    packed = {code: np.asarray(lst, dtype=np.int32) for code, lst in kmer_to_seqs.items()}
    return {"k": k, "pow_20": pow_20, "index": packed, "train_seqs": seqs_str, "lengths": train_corpus.lengths}


def _banded_sw_identity(seq_a: str, seq_b: str, *, band: int = 32) -> float:
    """Compute global/overlap sequence identity = matches / max(len_a, len_b) via vectorized anti-diagonal DP."""
    la, lb = len(seq_a), len(seq_b)
    if la == 0 or lb == 0:
        return 0.0
    best_matches = 0
    best_shift = 0
    arr_a = np.frombuffer(seq_a.encode("ascii"), dtype=np.uint8)
    arr_b = np.frombuffer(seq_b.encode("ascii"), dtype=np.uint8)
    for shift in range(-(la - 1), lb):
        a0 = max(0, -shift)
        b0 = max(0, shift)
        ov = min(la - a0, lb - b0)
        if ov <= best_matches:
            continue
        m = int(np.sum(arr_a[a0 : a0 + ov] == arr_b[b0 : b0 + ov]))
        if m > best_matches:
            best_matches = m
            best_shift = shift

    # Vectorized anti-diagonal Smith-Waterman (match=+2, mismatch=-1, gap=-1) inside band around best_shift
    h_mat = np.zeros((la + 1, lb + 1), dtype=np.int32)
    best_score = 0
    for d in range(2, la + lb + 1):
        i_lo = max(1, d - lb, (d - best_shift - band + 1) // 2)
        i_hi = min(la, d - 1, (d - best_shift + band) // 2)
        if i_lo > i_hi:
            continue
        ii = np.arange(i_lo, i_hi + 1, dtype=np.int64)
        jj = d - ii
        sub = np.where(arr_a[ii - 1] == arr_b[jj - 1], 2, -1)
        vals = np.maximum(
            0,
            np.maximum(
                h_mat[ii - 1, jj - 1] + sub,
                np.maximum(h_mat[ii - 1, jj] - 1, h_mat[ii, jj - 1] - 1),
            ),
        )
        h_mat[ii, jj] = vals
        d_max = int(vals.max())
        if d_max > best_score:
            best_score = d_max

    est_matches = max(best_matches, min(la, lb, (best_score + 1) // 2))
    return float(est_matches) / float(max(la, lb))


@torch.no_grad()
def evaluate_low_temp_generation(
    model: nn.Module,
    *,
    objective: str,
    train_index: dict[str, Any],
    n_samples: int = 64,
    temperature: float = 0.5,
    min_len: int = 128,
    max_len: int = 256,
    unmask_steps: int = 32,
    precision: str = "bf16",
    seed: int = 20261213,
) -> dict[str, Any]:
    """Sample T=0.5 sequences and compute max sequence identity against training corpus T."""
    canon = canonicalize_objective(objective)
    device = next(model.parameters()).device
    ac_ctx = _autocast_ctx(device, precision)
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    rng = np.random.Generator(np.random.PCG64(seed))
    tr_lens = np.clip(train_index["lengths"], min_len, max_len)
    target_lens = rng.choice(tr_lens, size=int(n_samples), replace=True).astype(np.int64)
    l_max = int(target_lens.max())
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    generated_toks: list[np.ndarray] = []
    try:
        if canon == "ar":
            seqs = torch.full((n_samples, l_max), PAD_TOKEN_ID, dtype=torch.long, device=device)
            cur_in = torch.full((n_samples, 1), SPECIAL_TOKEN_ID, dtype=torch.long, device=device)
            for t in range(l_max):
                with ac_ctx:
                    logits = raw_model(cur_in)
                step_logits = logits[:, -1, :].float() / float(temperature)
                probs = torch.softmax(step_logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)  # [B, 1]
                seqs[:, t] = nxt.squeeze(-1)
                cur_in = torch.cat([cur_in, nxt], dim=1)
            seqs_np = seqs.cpu().numpy()
            for i, l_i in enumerate(target_lens):
                generated_toks.append(seqs_np[i, : int(l_i)].astype(np.uint8))
        else:
            # 32-step cosine-schedule low-temperature iterative unmasking
            lens_t = torch.from_numpy(target_lens).to(device=device, dtype=torch.long)
            pos = torch.arange(l_max, device=device).unsqueeze(0)
            valid = pos < lens_t.unsqueeze(1)
            state = torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID)
            is_masked = valid.clone()

            for step_t in range(1, int(unmask_steps) + 1):
                if not bool(is_masked.any()):
                    break
                with ac_ctx:
                    logits = raw_model(state, valid)
                scaled = logits.float() / float(temperature)
                probs = torch.softmax(scaled, dim=-1)
                sampled = torch.multinomial(probs.reshape(-1, VOCAB_AA), 1, generator=gen).reshape(n_samples, l_max)
                conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
                conf = torch.where(is_masked, conf, torch.full_like(conf, -1.0))

                frac_rem = math.cos(0.5 * math.pi * float(step_t) / float(unmask_steps))
                target_rem = torch.round(lens_t.float() * frac_rem).long()
                if step_t == unmask_steps:
                    target_rem.zero_()
                cur_rem = is_masked.sum(dim=-1)
                n_unmask = torch.clamp(cur_rem - target_rem, min=0)
                order = torch.argsort(conf, dim=-1, descending=True)
                pos_r = torch.arange(l_max, device=device).unsqueeze(0)
                pick = torch.zeros_like(is_masked)
                pick.scatter_(1, order, pos_r < n_unmask.unsqueeze(1))
                pick &= is_masked
                state = torch.where(pick, sampled, state)
                is_masked &= ~pick

            seqs_np = state.cpu().numpy()
            for i, l_i in enumerate(target_lens):
                generated_toks.append(seqs_np[i, : int(l_i)].astype(np.uint8))
    finally:
        if was_training:
            raw_model.train()

    # Score k-mer prefiltered max sequence identity against training set T + sequence Shannon entropy
    k = int(train_index["k"])
    pow_20 = train_index["pow_20"]
    inv_idx = train_index["index"]
    tr_strs = train_index["train_seqs"]
    n_train = len(tr_strs)

    max_ids: list[float] = []
    entropies: list[float] = []
    for g_tok in generated_toks:
        counts = np.bincount(g_tok, minlength=VOCAB_AA).astype(np.float64)
        p = counts[counts > 0] / float(g_tok.size)
        entropies.append(float(-np.sum(p * np.log2(p))))

        g_str = decode_aa_tokens(g_tok)
        hit_counts: dict[int, int] = defaultdict(int)
        for p_i in range(max(0, g_tok.size - k + 1)):
            code = int(np.dot(g_tok[p_i : p_i + k].astype(np.int64), pow_20))
            arr = inv_idx.get(code)
            if arr is not None:
                # Cap per-kmer list scan to keep worst-case O(1)
                for tid in arr[:256]:
                    hit_counts[int(tid)] += 1
        if hit_counts:
            top_cands = [tid for tid, _ in sorted(hit_counts.items(), key=lambda kv: -kv[1])[:24]]
        else:
            top_cands = rng.integers(0, n_train, size=min(8, n_train)).tolist()

        best_ungapped: list[tuple[float, int]] = []
        for tid in top_cands:
            t_str = tr_strs[int(tid)]
            la, lb = len(g_str), len(t_str)
            arr_a = np.frombuffer(g_str.encode("ascii"), dtype=np.uint8)
            arr_b = np.frombuffer(t_str.encode("ascii"), dtype=np.uint8)
            bm = 0
            for shift in range(-(la - 1), lb):
                a0 = max(0, -shift)
                b0 = max(0, shift)
                ov = min(la - a0, lb - b0)
                if ov <= bm:
                    continue
                m = int(np.sum(arr_a[a0 : a0 + ov] == arr_b[b0 : b0 + ov]))
                if m > bm:
                    bm = m
            best_ungapped.append((float(bm) / float(max(1, max(la, lb))), int(tid)))
        best_ungapped.sort(key=lambda x: -x[0])
        best_id = best_ungapped[0][0] if best_ungapped else 0.0
        # Refine top-3 candidates with gapped alignment
        for _, tid in best_ungapped[:3]:
            sim = _banded_sw_identity(g_str, tr_strs[tid])
            if sim > best_id:
                best_id = sim
        max_ids.append(best_id)

    arr_id = np.asarray(max_ids, dtype=np.float64)
    return {
        "n_generated": int(n_samples),
        "temperature": float(temperature),
        "mean_max_train_identity": float(arr_id.mean()),
        "repro_rate_ge_0p80": float(np.mean(arr_id >= 0.80)),
        "repro_rate_ge_0p90": float(np.mean(arr_id >= 0.90)),
        "mean_seq_entropy_bits": float(np.mean(entropies)),
    }
