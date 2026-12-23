"""Paired domain statistics for the fixed MegaScale likelihood panel."""

from collections import defaultdict
import gzip
import json

import numpy as np
import torch
import torch.nn.functional as F

from ..capacity_scaling.denovo_showdown import _mutations, _rho
from ..core.amino_acids import AA20


def _mean(values):
    finite = [v for v in values if v is not None]
    return float(np.mean(finite)) if finite else None


def _site_statistics(sites, target, total):
    # Sort within sites and assign tied midranks in one pass, including
    # incomplete substitution panels. Each informative site has equal weight.
    _, group, n = np.unique(sites, return_inverse=True, return_counts=True)

    def aggregate(v):
        return np.bincount(group, weights=v)

    def centered_ranks(values):
        order = np.lexsort((values, group))
        boundaries = (np.diff(group[order]) != 0) | (np.diff(values[order]) != 0)
        starts = np.r_[0, np.flatnonzero(boundaries) + 1, len(values)]
        ranks = np.empty(len(values))
        ranks[order] = np.repeat((starts[:-1] + starts[1:] - 1) / 2, np.diff(starts))
        return ranks - (aggregate(ranks) / n)[group]

    x, y = centered_ranks(target), centered_ranks(total)
    denom = np.sqrt(aggregate(x * x) * aggregate(y * y))
    valid = denom > 0
    within = float(np.mean(aggregate(x * y)[valid] / denom[valid])) if valid.any() else None
    return _rho(aggregate(target) / n, aggregate(total) / n), within


def _summary(target, sites, parts):
    total = parts.sum(0)
    pos, sub = _site_statistics(sites, target, total)
    row = dict(rho=_rho(target, total), rho_pos=pos, rho_sub=sub)
    var = np.var(total)
    for name, term in zip(("site", "local", "remote"), parts):
        row["rho_" + name] = _rho(target, term)
        # Covariance allocation includes the cross terms and sums to one.
        row["variance_share_" + name] = (
            float(np.mean((term - term.mean()) * (total - total.mean())) / var) if var else None
        )
    return row


def _interval(values, rng, draws):
    v = np.array([x for x in values if x is not None])
    if not len(v) or not draws:
        return None
    return np.quantile(rng.choice(v, (draws, len(v))).mean(1), [0.025, 0.975]).tolist()


@torch.no_grad()
def score_panel(path, device, scorers, *, mlm=False, bootstrap_draws=2000, batch_tokens=32768):
    with gzip.open(path, "rt") as stream:
        domains = json.load(stream)["domains"]
    records = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in domains:
        stratum = row["stratum"]
        if stratum not in ("de_novo_design", "seen_pool_natural"):
            continue
        if row["wt_name"] in seen:
            raise ValueError("Duplicate domain")
        seen.add(row["wt_name"])
        _, target, (_, sites, aa) = _mutations(dict(row, benchmark="megascale", id=row["wt_name"]))
        if not len(sites):
            raise ValueError("Empty domain variant panel")
        wt = torch.tensor([AA20.index(a) for a in row["wildtype"]], device=device)
        pos = torch.as_tensor(sites, device=device)
        alt = torch.as_tensor(aa, device=device)
        length = len(wt)
        batch = max(1, batch_tokens // length)
        sequence = torch.arange(length, device=device)
        for name, score in scorers.items():
            if mlm:
                logits = []
                for idx in sequence.split(batch):
                    x = wt.repeat(len(idx), 1)
                    rows = torch.arange(len(idx), device=device)
                    x[rows, idx] = 21
                    logits.append(score(x)[rows, idx])
                z = torch.cat(logits).double()
                parts = (z[pos, alt] - z[pos, wt[pos]])[None]
            else:

                def logp(labels):
                    x = F.pad(labels[:, :-1], (1, 0), value=21)
                    return score(x).double().log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1)

                baseline = logp(wt[None])
                chunks = []
                for idx in torch.arange(len(pos), device=device).split(batch):
                    labels = wt.repeat(len(idx), 1)
                    labels[torch.arange(len(idx), device=device), pos[idx]] = alt[idx]
                    delta = logp(labels) - baseline
                    distance = sequence - pos[idx, None]
                    chunks.append(
                        torch.stack(
                            [
                                (delta * m).sum(-1)
                                for m in (distance == 0, (distance >= 1) & (distance <= 3), distance >= 4)
                            ]
                        )
                    )
                parts = torch.cat(chunks, 1)
            records[stratum][name].append(_summary(target[1:], sites, parts.cpu().numpy()))
    if not records:
        raise ValueError("No eligible domains")
    rng = np.random.default_rng(0)
    result = {}
    for stratum, arms in records.items():
        clean = arms["clean"]

        def summarize(rows):
            agg = {k: _mean([r[k] for r in rows]) for k in rows[0]}
            scores = [r["rho"] for r in rows]
            paired = [
                r["rho"] - c["rho"] for r, c in zip(rows, clean, strict=True) if None not in (r["rho"], c["rho"])
            ]
            return dict(
                agg,
                n_domains=len(rows),
                rho_ci=_interval(scores, rng, bootstrap_draws),
                delta_rho=_mean(paired),
                delta_rho_ci=_interval(paired, rng, bootstrap_draws),
            )

        result[stratum] = dict(
            summarize(clean), interventions={name: summarize(rows) for name, rows in arms.items()}
        )
    return result
