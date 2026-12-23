"""Wet-lab likelihood ranking for singleton and clustered backbones.

All sequence scores are nats. MegaScale ddG_ML is -ddG_folding, so higher
values indicate more stable mutants and positive Spearman is favorable.
"""

from __future__ import annotations

from collections import defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch
import torch.distributed as dist

from ..core.amino_acids import AA20
from ..distributed_eval import lpt_partition_indices
from .backbones import count_backbone_parameters
from .data import PAD_TOKEN_ID, SPECIAL_TOKEN_ID, load_archive
from .staging import publish_path, seal
from .study import read_sealed_json
from .trainer import valid_receipt


def load_benchmarks(megascale_path, proteingym_path, *, milestone_only=False):
    records = []
    seen = set()
    for benchmark, path, key in (("megascale", megascale_path, "domains"), ("proteingym", proteingym_path, "assays")):
        with gzip.open(path, "rt") as stream:
            rows = json.load(stream)[key]
        for row in rows:
            variants = row["variants"]
            if benchmark == "megascale":
                name, stratum = row["wt_name"], row["stratum"]
            else:
                name, stratum = row["dms_id"], row["fold_stratum"]
                if milestone_only:
                    if not row.get("in_milestone_subset"):
                        continue
                    if "milestone_variant_indices" in row:
                        variants = [variants[i] for i in row["milestone_variant_indices"]]
            wt = row["wildtype"]
            if (not wt or set(wt) - set(AA20) or row.get("length", len(wt)) != len(wt)
                    or (benchmark, name) in seen):
                raise ValueError(f"Invalid or duplicate wild type: {name}")
            seen.add((benchmark, name))
            records.append(dict(benchmark=benchmark, id=name, stratum=stratum, wildtype=wt,
                                cluster_id=row.get("cluster_id", name), variants=variants))
    if not records:
        raise ValueError("Empty benchmark panel")
    return records


def _mutations(row):
    """Sparse substitutions indexed by variant, with index zero reserved for WT."""
    wt = row["wildtype"]
    names, targets, changes = ["WT"], [0.0], []
    for i, variant in enumerate(row["variants"], 1):
        if row["benchmark"] == "megascale":
            pos, aa, mut, value = variant
            name = f"{aa}{pos + 1}{mut}"
        else:
            name, value = variant
        seen = set()
        for token in name.split(":"):
            token = token.strip()
            if len(token) < 3 or not token[1:-1].isdigit():
                raise ValueError(f"Invalid substitution: {name}")
            pos = int(token[1:-1]) - 1
            if not 0 <= pos < len(wt) or pos in seen or wt[pos] != token[0] or token[-1] not in AA20:
                raise ValueError(f"Invalid substitution for {row['id']}: {name}")
            seen.add(pos)
            changes.append((i, pos, AA20.index(token[-1])))
        names.append(name)
        targets.append(float(value))
    if not np.isfinite(targets).all():
        raise ValueError("Nonfinite assay measurement")
    return np.asarray(names, dtype="S"), np.asarray(targets), np.asarray(changes, dtype=np.int64).reshape(-1, 3).T


def _score_record(model, row, log_pi, temperature, batch_tokens, exact_variant_pll):
    names, targets, (variant, pos, mut) = _mutations(row)
    wt = np.array([AA20.index(aa) for aa in row["wildtype"]])
    length, n = len(wt), len(names)
    batch = max(1, batch_tokens // length)
    device = next(model.parameters()).device
    ar = model.config.objective == "ar"
    temperatures = {"raw": 1.0}
    if temperature is not None:
        temperatures["cal"] = temperature

    def forward(inputs, sites=None):
        args = dict(valid_mask=inputs != PAD_TOKEN_ID, has_pad=False, loss_indices=sites)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if model.base_prior is None:
                logits, base = model(inputs, **args), 0.0
            else:
                logits, base = model(inputs, return_base_offset=True, **args)
        return [(base + logits.float() / tau).log_softmax(-1) for tau in temperatures.values()]

    def masked_marginals(labels):
        # Flatten (sequence, site) in sequence order and mask one site per forward row.
        parts = []
        for start in range(0, labels.numel(), batch):
            indices = torch.arange(start, min(start + batch, labels.numel()), device=device)
            inputs = labels.index_select(0, indices // length)
            sites = torch.arange(len(indices), device=device) * length + indices % length
            inputs.view(-1)[sites] = SPECIAL_TOKEN_ID
            parts.append(torch.stack(forward(inputs, sites)))
        return torch.cat(parts, dim=1).view(len(temperatures), len(labels), length, -1)

    def additive_delta(site_logp):
        native = site_logp[np.arange(length), wt]
        return np.bincount(variant, site_logp[pos, mut] - native[pos], minlength=n)

    # A full PLL needs length masked inputs per sequence, even for a single substitution.
    count = n if ar or exact_variant_pll else 1
    step = batch if ar else max(1, batch // length)
    pieces = []
    for start in range(0, count, step):
        end = min(start + step, count)
        seqs = np.tile(wt, (end - start, 1))
        lo, hi = variant.searchsorted([start, end])
        seqs[variant[lo:hi] - start, pos[lo:hi]] = mut[lo:hi]
        labels = torch.as_tensor(seqs, device=device)
        if ar:
            logp = forward(torch.nn.functional.pad(labels[:, :-1], (1, 0), value=SPECIAL_TOKEN_ID))
        else:
            logp = masked_marginals(labels)
            if start == 0:
                wt_marginals = logp[:, 0].double().cpu().numpy()
        pieces.append(torch.stack([lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum(-1, dtype=torch.float64)
                                   for lp in logp]))

    unigram = log_pi[wt].sum() + additive_delta(np.broadcast_to(log_pi, (length, len(AA20))))
    result = dict(mutation=names, target=targets, logp_unigram=unigram)
    for i, (key, scores) in enumerate(zip(temperatures, torch.cat(pieces, dim=1).cpu().numpy())):
        # MLM ranking always uses Lambda_add, independent of the variant gauge.
        delta = scores - scores[0] if ar else additive_delta(wt_marginals[i])
        result[f"logp_{key}"] = scores if ar or exact_variant_pll else scores[0] + delta
        result[f"delta_logp_{key}"] = delta
    if any(not np.isfinite(v).all() for k, v in result.items() if "logp" in k):
        raise ValueError(f"Nonfinite likelihood for {row['id']}")
    return result


@torch.no_grad()
def score_denovo_showdown(model, megascale_path, proteingym_path, *, temperature=1.0, train_unigram_logp=None,
                          batch_tokens=16384, milestone_only=False, dataset="", seed_idx=0, winning_step=None,
                          train_sha256=None, calibration_status=None, exact_variant_pll: bool = False):
    """Score WT then variants in archive order. Optionally compute each MLM variant's own PLL."""
    cfg = model.config
    if cfg.vocab_size != len(AA20) or cfg.use_input_3di or cfg.prior_vocab_size:
        raise ValueError("Expected an AA20 model with sequence inputs")
    if batch_tokens < 1 or (temperature is not None and (not math.isfinite(temperature) or temperature <= 0)):
        raise ValueError("Invalid batch budget or temperature")
    uniform = train_unigram_logp is None
    if isinstance(train_unigram_logp, torch.Tensor):
        train_unigram_logp = train_unigram_logp.detach().cpu().numpy()
    log_pi = np.full(len(AA20), -math.log(len(AA20))) if uniform else np.asarray(train_unigram_logp, dtype=float)
    if log_pi.shape != (len(AA20),) or not np.isclose(np.exp(log_pi).sum(), 1.0):
        raise ValueError("Invalid unigram distribution")
    rows = load_benchmarks(megascale_path, proteingym_path, milestone_only=milestone_only)
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    ar = cfg.objective == "ar"
    mode = "exact" if ar else ("exact_pll" if exact_variant_pll else "additive_masked_marginal_approx")
    costs = [len(r["wildtype"]) ** (1 if ar else 2) * (1 + len(r["variants"]) if ar or exact_variant_pll else 1)
             for r in rows]
    training = model.training
    model.eval()
    try:
        local = {i: _score_record(model, rows[i], log_pi, temperature, batch_tokens, exact_variant_pll)
                 for i in lpt_partition_indices(costs, rank, world)}
    finally:
        model.train(training)
    if world > 1:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(local, gathered)
        if rank:
            return None
        local = {i: result for part in gathered for i, result in part.items()}
    offset = 0
    for row in rows:
        size = 1 + len(row.pop("variants"))
        row.update(start=offset, end=offset + size)
        offset += size
    arrays = {key: np.concatenate([local[i][key] for i in range(len(rows))]) for key in local[0]}
    return dict(dataset=dataset, seed_idx=seed_idx, objective=cfg.objective, rung=cfg.rung, arch=cfg.arch,
                train_sha256=train_sha256, calibration_status=calibration_status, variant_logp_mode=mode,
                P_total=count_backbone_parameters(model)["P_total"], winning_step=winning_step,
                temperature=temperature, unigram_source="uniform" if uniform else "train", records=rows, **arrays)


def save_showdown_sidecar(path, payload):
    if not payload.get("dataset") or payload.get("seed_idx") is None or not payload.get("train_sha256"):
        raise ValueError("Expected dataset, seed_idx and train_sha256 for showdown sidecar")
    path = Path(path)
    arrays = {k: v for k, v in payload.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in payload.items() if k not in arrays}
    with publish_path(path) as partial, partial.open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(meta, allow_nan=False), **arrays)
    seal(path)


def load_showdown_sidecar(path):
    if not valid_receipt(path):
        raise ValueError(f"Missing or invalid showdown sidecar: {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(json.loads(data["metadata"].item()), **{k: data[k] for k in data if k != "metadata"})


def _training_sequences(paths):
    """Deduplicate each training regime across widths, budgets and seeds on the CPU."""
    decode = bytes.maketrans(bytes(range(len(AA20))), AA20.encode())
    targets = set()
    for path in paths:
        split = load_archive(path, vocab_size=len(AA20))
        tokens = memoryview(split.tokens_flat.numpy())
        offsets = split.offsets.numpy()
        targets.update(bytes(tokens[a:b]).translate(decode).decode() for a, b in zip(offsets, offsets[1:]))
    if not targets:
        raise ValueError("Missing training targets for the homology audit")
    return targets


def _exact_overlaps(queries, targets):
    """Check containment in either direction, keeping sequence boundaries intact."""
    # Search a single delimited buffer instead of a Python loop over every WT/target pair.
    joined = "\n".join(targets)
    overlaps = {q for q in queries if q in joined}
    # Only training sequences whose prefix occurs in a WT can be contained in it.
    k = min(8, min(map(len, targets)))
    prefixes = {}
    for q in queries:
        for i in range(len(q) - k + 1):
            prefixes.setdefault(q[i:i + k], set()).add(q)
    for target in targets:
        overlaps.update(q for q in prefixes.get(target[:k], ()) if target in q)
    return overlaps


def domain_sequence_hit(pident, evalue, qcov, tcov):
    """Flag domain-level sequence homology without short ungapped fragment noise."""
    return evalue <= 1e-3 or (pident >= 30.0 and max(qcov, tcov) >= 0.50 and evalue <= 1e-2)


def audit_zero_homology(benchmarks, archives, *, sequence_search, structure_search):
    """Screen distinct WT sequences once per regime, then restore every domain and assay.

    Both callbacks receive WT strings and a set of training strings. Sequence hits are
    (WT, pident, E-value, qcov, tcov). Structure search returns checked WTs, 3Di-only WTs,
    target count and (WT, query TM, target TM, alignment TM) hits. TM requires coordinates.
    """
    queries = tuple(dict.fromkeys(row["wildtype"] for row in benchmarks))
    if not queries or not all(queries):
        raise ValueError("Expected nonempty WT sequences")
    scores = {q: {} for q in queries}
    coverage = {}
    provenance = {}
    for regime in ("singleton", "clustered"):
        manifest = provenance[f"{regime}_archives"] = {}
        for (dataset, seed), (_, digest) in archives[regime].items():
            manifest.setdefault(dataset, {})[str(seed)] = digest
        targets = _training_sequences(path for path, _ in archives[regime].values())
        exact = _exact_overlaps(queries, targets)
        clean = set(queries) - exact
        identity = dict.fromkeys(exact, 100.0)
        evalues, qcovs, tcovs, tm, qtm, ttm, alntm = {}, {}, {}, {}, {}, {}, {}
        for q, pident, evalue, qcov, tcov in sequence_search(queries, targets):
            if (q not in scores or not 0 <= pident <= 100 or not 0 <= evalue < math.inf
                    or not 0 <= qcov <= 1 or not 0 <= tcov <= 1):
                raise ValueError("Invalid sequence search hit")
            identity[q] = max(identity.get(q, 0.0), pident)
            evalues[q] = min(evalues.get(q, math.inf), evalue)
            qcovs[q] = max(qcovs.get(q, 0.0), qcov)
            tcovs[q] = max(tcovs.get(q, 0.0), tcov)
            if domain_sequence_hit(pident, evalue, qcov, tcov):
                clean.discard(q)
        checked, only_3di, n_structured, hits = structure_search(queries, targets)
        if (not 0 <= n_structured <= len(targets) or (checked and not n_structured)
                or checked & only_3di or not (checked | only_3di) <= scores.keys()):
            raise ValueError("Invalid structure search coverage")
        for q, query_tm, target_tm, aligned_tm in hits:
            if q not in checked or not all(0 <= x <= 1 for x in (query_tm, target_tm, aligned_tm)):
                raise ValueError("Invalid structure search hit")
            tm[q] = max(tm.get(q, 0.0), query_tm, target_tm)
            qtm[q] = max(qtm.get(q, 0.0), query_tm)
            ttm[q] = max(ttm.get(q, 0.0), target_tm)
            alntm[q] = max(alntm.get(q, 0.0), aligned_tm)
        coverage[regime] = dict(n_archives=len(archives[regime]), n_targets=len(targets),
                                n_structured_targets=n_structured, n_checked_wildtypes=len(checked))
        for q, row in scores.items():
            row[f"max_pident_{regime}"] = identity.get(q)
            row[f"min_evalue_{regime}"] = evalues.get(q)
            row[f"max_qcov_{regime}"] = qcovs.get(q)
            row[f"max_tcov_{regime}"] = tcovs.get(q)
            row[f"exact_overlap_{regime}"] = q in exact
            row[f"max_tm_{regime}"] = tm.get(q, 0.0) if q in checked else None
            row[f"max_qtmscore_{regime}"] = qtm.get(q, 0.0) if q in checked else None
            row[f"max_ttmscore_{regime}"] = ttm.get(q, 0.0) if q in checked else None
            row[f"max_alntmscore_{regime}"] = alntm.get(q, 0.0) if q in checked else None
            row[f"clean_seq_vs_{regime}"] = q in clean
            row["structure_checked"] = row.get("structure_checked", True) and q in checked
            row["structure_3di_only"] = row.get("structure_3di_only", False) or q in only_3di
        del targets

    records, summary = [], {}
    flags = (
        "clean_seq_vs_singleton", "clean_seq_vs_clustered", "clean_seq_joint", "structure_checked",
        "clean_struct_vs_singleton", "clean_struct_vs_clustered", "clean_struct_joint",
        "clean_vs_singleton", "clean_vs_clustered", "clean_joint",
        "strictly_clean_struct_verified", "clean_seq_and_no_known_fold_hit",
    )
    for domain in benchmarks:
        row = {key: domain[key] for key in ("benchmark", "id", "stratum", "wildtype")}
        row.update(scores[row["wildtype"]])
        for regime in ("singleton", "clustered"):
            structural = bool(row["structure_checked"] and row[f"max_tm_{regime}"] < 0.50)
            row[f"clean_struct_vs_{regime}"] = structural
            row[f"clean_vs_{regime}"] = structural and row[f"clean_seq_vs_{regime}"]
        row["clean_seq_joint"] = row["clean_seq_vs_singleton"] and row["clean_seq_vs_clustered"]
        row["clean_struct_joint"] = row["clean_struct_vs_singleton"] and row["clean_struct_vs_clustered"]
        row["clean_joint"] = row["clean_vs_singleton"] and row["clean_vs_clustered"]
        row["strictly_clean_struct_verified"] = bool(
            row["clean_seq_joint"] and row["structure_checked"] and row["clean_struct_joint"]
        )
        row["clean_seq_and_no_known_fold_hit"] = bool(
            row["clean_seq_joint"] and (row["clean_struct_joint"] if row["structure_checked"] else True)
        )
        records.append(row)
        benchmark, stratum = row["benchmark"], row["stratum"]
        counts = summary.setdefault((benchmark, stratum), dict(
            benchmark=benchmark, stratum=stratum, n_total=0, **{f"n_{flag}": 0 for flag in flags}))
        counts["n_total"] += 1
        for flag in flags:
            counts[f"n_{flag}"] += row[flag]
    return dict(records=records, summary=list(summary.values()), coverage=coverage, **provenance)


def _rho(x, y):
    if len(x) < 2 or not np.ptp(x) or not np.ptp(y):
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def _means(records, fields):
    result = dict(n_total=len(records))
    for key in fields:
        clusters = defaultdict(list)
        for row in records:
            if row[key] is not None:
                clusters[row["cluster_id"]].append(row[key])
        values = [v for group in clusters.values() for v in group]
        result[key] = dict(n=len(values), assay_mean=float(np.mean(values)) if values else None,
                           cluster_mean=float(np.mean([np.mean(v) for v in clusters.values()])) if clusters else None)
    return result


def _groups(records, key):
    groups = defaultdict(list)
    for row in records:
        groups[row[key]].append(row)
    return groups


def _audit_subsets(records, audit, summary):
    if isinstance(audit, (str, Path)):
        audit = read_sealed_json(audit)
    index = {(r["benchmark"], r["id"]): r for r in audit["records"]}
    if len(index) != len(audit["records"]):
        raise ValueError("Duplicate homology audit records")
    sequence, no_known_fold, strict = [], [], []
    for row in records:
        hit = index.get((row["benchmark"], row["id"]))
        if (hit is None or hit.get("wildtype", row["wildtype"]) != row["wildtype"]
                or hit.get("stratum", row["stratum"]) != row["stratum"]):
            raise ValueError(f"Missing or mismatched homology audit for {row['id']}")
        seq = hit.get("clean_seq_vs_singleton") and hit.get("clean_seq_vs_clustered")
        joint = hit["clean_vs_singleton"] and hit["clean_vs_clustered"]
        checked = bool(hit.get("structure_checked"))
        no_fold = bool(seq and (joint if checked else True))
        if (seq is None or hit.get("clean_seq_joint") != seq or hit["clean_joint"] != joint
                or (joint and not (seq and checked))
                or ("strictly_clean_struct_verified" in hit and hit["strictly_clean_struct_verified"] != joint)
                or ("clean_seq_and_no_known_fold_hit" in hit and hit["clean_seq_and_no_known_fold_hit"] != no_fold)):
            raise ValueError("Inconsistent joint homology audit flags")
        if seq:
            sequence.append(row)
        if no_fold:
            no_known_fold.append(row)
        if joint:
            strict.append(row)
    return dict(seq_clean_subset=summary(sequence),
                clean_seq_and_no_known_fold_hit_subset=summary(no_known_fold),
                strictly_clean_subset=summary(strict))


def summarize_showdown(payload, audit=None):
    """Average within-domain or within-assay mutation rank correlations."""
    kinds = ("raw", "cal") if payload["temperature"] is not None else ("raw",)
    records = []
    for row in payload["records"]:
        variants = slice(row["start"] + 1, row["end"])
        rho = {f"rho_{kind}": _rho(payload[f"delta_logp_{kind}"][variants], payload["target"][variants])
               for kind in kinds}
        records.append(dict(row, **rho))

    def summary(rows):
        def grouped(key):
            fields = tuple(f"rho_{kind}" for kind in kinds)
            return {k: _means(v, fields) for k, v in _groups(rows, key).items()}
        return dict(overall=grouped("benchmark"), by_stratum=grouped("stratum"))

    result = dict(summary(records), variant_logp_mode=payload["variant_logp_mode"])
    if audit is not None:
        result.update(_audit_subsets(records, audit, summary))
    return result


def evaluate_showdown(model, task, options, **frozen):
    options = options.copy()
    sidecar = options.pop("sidecar_path")
    audit = options.pop("zero_homology_audit_path", None)
    payload = score_denovo_showdown(model, dataset=task["dataset"], seed_idx=task.get("seed_idx", 0),
                                    **options, **frozen)
    if payload is None:
        return None
    summary = summarize_showdown(payload, audit)
    save_showdown_sidecar(sidecar, payload)
    return dict(summary, sidecar_path=str(sidecar), **{k: payload[k] for k in (
        "objective", "rung", "P_total", "dataset", "seed_idx", "train_sha256", "calibration_status",
        "winning_step", "temperature", "unigram_source")})


def _auc(scores, positive):
    """Trapezoidal ROC and PR areas at all distinct thresholds, with ties entering together."""
    n = sum(positive)
    if not n or n == len(scores):
        return dict(roc_auc=None, pr_auc=None, average_precision=None)
    order = np.argsort(-np.asarray(scores))
    ends = np.r_[np.where(np.diff(np.asarray(scores)[order]))[0], len(order) - 1]
    tp = np.asarray(positive)[order].cumsum()[ends]
    fp = ends + 1 - tp
    recall = np.r_[0, tp / n]
    fpr = np.r_[0, fp / (len(scores) - n)]
    precision = np.r_[1, tp / (ends + 1)]
    return dict(roc_auc=float(np.dot(np.diff(fpr), recall[:-1] + recall[1:]) / 2),
                pr_auc=float(np.dot(np.diff(recall), precision[:-1] + precision[1:]) / 2),
                average_precision=float(np.dot(np.diff(recall), precision[1:])))


def _distribution(values):
    if not len(values):
        return dict(mean=None, std=None, median=None)
    return dict(mean=float(np.mean(values)), std=float(np.std(values)), median=float(np.median(values)))


def showdown_scores(global_model, full_model, *, use_calibrated=True):
    """Return aligned WT and variant gauges. The unigram comes from the singleton training split."""
    if global_model["variant_logp_mode"] != full_model["variant_logp_mode"]:
        raise ValueError("Showdown variant_logp_mode differs between sidecars")
    if (global_model["records"] != full_model["records"]
            or not all(np.array_equal(global_model[k], full_model[k]) for k in ("mutation", "target"))):
        raise ValueError("Showdown panels or variant ordering differ")
    key = "logp_cal" if use_calibrated else "logp_raw"
    lengths = np.repeat([len(r["wildtype"]) for r in global_model["records"]],
                        [r["end"] - r["start"] for r in global_model["records"]])
    global_sum = global_model[key] - global_model["logp_unigram"]
    cluster_sum = full_model[key] - global_model[key]
    return dict(score_global_sum=global_sum, score_global_per_res=global_sum / lengths,
                score_cluster_sum=cluster_sum, score_cluster_per_res=cluster_sum / lengths)


def _paired_summary(global_model, full_model, use_calibrated, audit):
    gauges = showdown_scores(global_model, full_model, use_calibrated=use_calibrated)
    delta = "delta_logp_cal" if use_calibrated else "delta_logp_raw"
    records = []
    for row in global_model["records"]:
        start, end = row["start"], row["end"]
        variants = slice(start + 1, end)
        target = global_model["target"]
        stats = dict(row, **{k: float(v[start]) for k, v in gauges.items()})
        for name, model in (("global", global_model), ("full", full_model)):
            stats[f"rho_{name}"] = _rho(model[delta][variants], target[variants])
        if row["benchmark"] == "megascale":
            # WT is the zero-ddG reference. Report the variant-only estimate separately.
            score = gauges["score_global_sum"]
            stats["rho_score_global"] = _rho(score[variants], target[variants])
            stats["rho_score_global_with_wt"] = _rho(score[start:end], target[start:end])
        records.append(stats)

    ms_strata = sorted({r["stratum"] for r in records if r["benchmark"] == "megascale"})
    pg_strata = sorted({r["stratum"] for r in records if r["benchmark"] == "proteingym"})

    def summary(subset):
        ms = [r for r in subset if r["benchmark"] == "megascale"]
        pg = [r for r in subset if r["benchmark"] == "proteingym"]
        fields = ("rho_global", "rho_full")
        strata = {}
        ms_groups, pg_groups = _groups(ms, "stratum"), _groups(pg, "stratum")
        for name in ms_strata:
            rows = ms_groups[name]
            stats = _means(rows, (*fields, "rho_score_global", "rho_score_global_with_wt"))
            stats.update({k: _distribution([r[k] for r in rows]) for k in gauges})
            stats["variants"] = dict(variant_logp_mode=global_model["variant_logp_mode"])
            for key, values in gauges.items():
                variants = [values[r["start"] + 1:r["end"]] for r in rows]
                stats["variants"][key] = _distribution(np.concatenate(variants) if variants else [])
            strata[name] = stats
        auc = {}
        for name in ("seen_pool_natural", "design_with_uniref_hit", "natural_or_hit"):
            rows = [r for r in ms if name == "natural_or_hit" or r["stratum"] in (name, "de_novo_design")]
            positive = [r["stratum"] != "de_novo_design" for r in rows]
            auc[name] = {k: _auc([r[k] for r in rows], positive)
                         for k in ("score_cluster_per_res", "score_cluster_sum")}
        return dict(megascale=strata, cluster_detection=auc,
                    proteingym=dict(overall=_means(pg, fields),
                                    by_stratum={k: _means(pg_groups[k], fields) for k in pg_strata}))

    result = dict(all_stratum=summary(records), variant_logp_mode=global_model["variant_logp_mode"])
    if audit is not None:
        result.update(_audit_subsets(records, audit, summary))
    return result


def _index_sidecars(sidecars, regime, audit, use_calibrated):
    """Index metadata only so complete ladders need memory for just one pair of score arrays."""
    index = defaultdict(dict)
    if isinstance(sidecars, dict):
        sidecars = [sidecars] if "records" in sidecars else sidecars.values()
    for source in sidecars:
        if isinstance(source, dict):
            meta = source
        else:
            with np.load(source, allow_pickle=False) as archive:
                meta = json.loads(archive["metadata"].item())
        if use_calibrated and (meta.get("calibration_status") != "ok" or meta.get("winning_step") is None
                               or meta.get("temperature") is None):
            raise ValueError("Calibrated analysis requires calibration_status=ok, winning_step and temperature")
        if audit is not None:
            archives = audit.get(f"{regime}_archives", {})
            digest = archives.get(meta.get("dataset"), {}).get(str(meta.get("seed_idx")))
            if not digest or digest != meta.get("train_sha256"):
                raise ValueError(f"Missing or mismatched {regime} archive in homology audit for "
                                 f"{meta.get('dataset')}, seed {meta.get('seed_idx')}")
        key = tuple(meta[k] for k in ("objective", "arch", "seed_idx", "P_total", "rung"))
        if meta["dataset"] in index[key]:
            raise ValueError(f"Duplicate sidecar for {meta['dataset']} {key}")
        index[key][meta["dataset"]] = source
    return index


def analyze_denovo_showdown(global_sidecars, full_sidecars, *, audit=None, use_calibrated=True):
    """Compare matched seeds and parameter counts, keeping AR and MLM-15 separate."""
    def load(source):
        return source if isinstance(source, dict) else load_showdown_sidecar(source)

    if isinstance(audit, (str, Path)):
        audit = read_sealed_json(audit)
    left = _index_sidecars(global_sidecars, "singleton", audit, use_calibrated)
    right = _index_sidecars(full_sidecars, "clustered", audit, use_calibrated)
    if not left.keys() & right.keys():
        raise ValueError("No paired showdown rungs")
    pairs = []
    for key in sorted(left.keys() & right.keys()):
        objective, arch, seed, p, rung = key
        for name, source in left[key].items():
            singleton = load(source)
            for other, clustered in right[key].items():
                result = _paired_summary(singleton, load(clustered), use_calibrated, audit)
                pairs.append(dict(objective=objective, arch=arch, seed_idx=seed, P_total=p, rung=rung,
                                  global_dataset=name, full_dataset=other, **result))
    return dict(use_calibrated=use_calibrated, pairs=pairs,
                unmatched_global=sorted(left.keys() - right.keys()), unmatched_full=sorted(right.keys() - left.keys()))
