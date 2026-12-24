"""One-sided tests with whole clusters as the independent sampling units."""

import math

import numpy as np


def _adjust(pvalues, method):
    p = np.asarray(pvalues, float)
    if p.ndim != 1 or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Expected a vector of probabilities")
    order = p.argsort()
    n = len(order)
    rank = np.arange(1, n + 1)
    if method == "holm":
        adjusted = np.maximum.accumulate(p[order] * (n - rank + 1))
    else:
        factor = (1 / rank).sum() if method == "by" else 1
        adjusted = np.minimum.accumulate((p[order] * n * factor / rank)[::-1])[::-1]
    return np.minimum(1, adjusted)[order.argsort()]


def holm_bonferroni(pvalues):
    return _adjust(pvalues, "holm")


def benjamini_hochberg(pvalues):
    return _adjust(pvalues, "bh")


def benjamini_yekutieli(pvalues):
    return _adjust(pvalues, "by")


def partial_conjunction_pvalue(pvalues):
    p = np.asarray(pvalues, float)
    if p.shape != (3,) or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Expected three seed p-values, using one for unmatched replicas")
    return min(1.0, 2 * float(np.median(p)))


def _samples(values, draws, seed, flip=False):
    rng = np.random.default_rng(seed)
    n = len(values)
    if not n or draws < 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite cluster observations and positive draws")
    chunk = max(1, min(4096, 500_000 // n))
    for start in range(0, draws, chunk):
        size = (min(chunk, draws - start), n)
        if flip:
            yield (rng.integers(2, size=size, dtype=np.int8) * 2 - 1) @ values
        else:
            yield values[rng.integers(n, size=size)].sum(1)


def paired_cluster_sign_flip(differences, *, draws=99_999, seed=0, two_sided=False):
    """Exact through fourteen independent clusters. Positive differences favor the alternative."""
    d = np.asarray(differences, float)
    if d.ndim != 1 or not d.size or not np.isfinite(d).all():
        raise ValueError("Expected finite paired cluster differences")
    statistic = np.abs if two_sided else lambda x: x
    # Keep ties in the tail even when BLAS and NumPy choose different reduction trees.
    threshold = statistic(d.sum()) - 8 * np.finfo(float).eps * np.abs(d).sum()
    if len(d) <= 14:
        signs = 2 * ((np.arange(1 << len(d))[:, None] >> np.arange(len(d))) & 1) - 1
        return float(np.mean(statistic(signs @ d) >= threshold))
    count = sum(np.count_nonzero(statistic(x) >= threshold) for x in _samples(d, draws, seed, True))
    return (count + 1) / (draws + 1)


def tost_equivalence(differences, epsilon, *, draws=99_999, seed=0):
    if not 0 < epsilon < math.inf:
        raise ValueError("Expected positive equivalence margin")
    d = np.asarray(differences, float)
    return max(paired_cluster_sign_flip(epsilon + sign * d, draws=draws, seed=seed) for sign in (-1, 1))


def _tail(observed, bootstrap, null):
    if not np.isfinite(observed):
        return 1.0
    exceed = (bootstrap - observed >= observed - null) | ~np.isfinite(bootstrap)
    return (1 + int(exceed.sum())) / (len(exceed) + 1)


def cluster_bootstrap_pvalue(values, null=0.0, *, counts=None, draws=99_999, seed=0):
    """Test a mean from cluster sums and optional denominators."""
    x = np.asarray(values, float)
    n = np.ones_like(x) if counts is None else np.asarray(counts, float)
    if n.shape != x.shape or n.ndim != 1 or (n <= 0).any() or not len(x):
        raise ValueError("Invalid cluster counts")
    if len(x) < 2:
        return 1.0
    totals = np.concatenate(list(_samples(np.column_stack([x, n]), draws, seed)))
    return _tail(x.sum() / n.sum(), totals[:, 0] / totals[:, 1], null)


def _metrics(totals):
    n, y, yy, error, tp, fp, fn, tn, a, b = totals.T
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1 - error / (yy - y * y / n)
        f1 = 2 * tp / (2 * tp + fp + fn)
        mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return np.column_stack((r2, f1, mcc, b / n, 0.5 * b - a, 1 - a / b))


def adjudicate_committed_circuit(
    measurement,
    *,
    edit_predictions=None,
    sigma_y=None,
    event_threshold=None,
    event_center=0.0,
    seed_pvalues=None,
    compiled_gain=None,
    train_tokens=None,
    n_circuits=1,
    draws=99_999,
    seed=0,
):
    """Intersect skill, ablation harm, fidelity and all frozen edit tests. No edits means no claim."""
    y, pred, clean, abl, repl = (
        np.asarray(measurement[k], float) for k in ("y", "pred", "clean", "abl_mean", "repl")
    )
    ids, group = np.unique(measurement["cluster_ids"], return_inverse=True)
    if not len(ids) or any(
        v.shape != group.shape or not np.isfinite(v).all() for v in (y, pred, clean, abl, repl)
    ):
        raise ValueError("Invalid paired measurements")

    def aggregate(values):
        return np.bincount(group, weights=values)

    counts = np.bincount(group)
    sparse = event_threshold is not None and event_threshold > 1e-12
    true, guess = [np.abs(v - event_center) >= (event_threshold or 0) for v in (y, pred)]
    centered = y - y.mean()
    stats = np.column_stack(
        [counts]
        + [
            aggregate(x)
            for x in (
                centered,
                centered * centered,
                (pred - y) ** 2,
                true & guess,
                ~true & guess,
                true & ~guess,
                ~true & ~guess,
                repl - clean,
                abl - clean,
            )
        ]
    )
    point = _metrics(stats.sum(0, keepdims=True))[0]
    boot = np.concatenate([_metrics(batch) for batch in _samples(stats, draws, seed)])

    def p(i, null):
        return _tail(point[i], boot[:, i], null) if len(ids) > 1 else 1.0

    skill = np.min(point[1:3]) if sparse else point[0]
    if sparse and not np.isfinite(skill):
        skill = 0.0
    skill_p = max(p(1, 0.5), p(2, 0.5)) if sparse else p(0, 0.5)
    fid = point[5]
    interval = boot[np.isfinite(boot[:, 5]), 5]
    ci = np.quantile(interval, [0.025, 0.975]).tolist() if len(interval) else None
    if np.ptp(pred) == 0 or np.ptp(y) == 0:
        skill_p = 1.0
        fid, ci = 0.0, [0.0, 0.0]
    edit_tests = {}
    for name, sign in (edit_predictions or {}).items():
        observed, predicted = measurement["edits"][name]
        edit_groups, edit_counts = group, counts
        if name in measurement.get("edit_cluster_ids", {}):
            _, edit_groups, edit_counts = np.unique(
                measurement["edit_cluster_ids"][name], return_inverse=True, return_counts=True
            )
        obs, expected = (np.bincount(edit_groups, weights=v) / edit_counts for v in (observed, predicted))
        if sign == 0:
            epsilon = 0.05 * sigma_y
            value = max(tost_equivalence(d, epsilon, draws=draws, seed=seed) for d in (obs, expected))
        elif sign in (-1, 1) and sign * expected.mean() > 0:
            value = paired_cluster_sign_flip(sign * obs, draws=draws, seed=seed)
        else:
            value = 1.0
        edit_tests[name] = dict(
            p=value,
            observed=float(obs.mean()),
            predicted=float(expected.mean()),
            n_sites=len(observed),
            n_clusters=len(edit_counts),
        )
    tests = dict(
        p_skill=skill_p,
        p_abl=p(3, 1e-5),
        p_fid=p(4, 0) if fid and fid > 0 else 1.0,
        p_edit=max((v["p"] for v in edit_tests.values()), default=1.0),
    )
    if seed_pvalues is not None:
        tests["p_replication"] = partial_conjunction_pvalue(seed_pvalues)
    report = dict(
        **tests,
        p_mech=max(tests.values()),
        n_clusters=len(ids),
        n_sites=len(y),
        skill=float(skill) if np.isfinite(skill) else None,
        fidelity_mean=float(fid) if np.isfinite(fid) else None,
        fidelity_ci=ci,
        strong=bool(skill >= 0.8 and fid >= 0.8 and ci and ci[0] >= 0.5),
        ablation_harm=float(point[3]),
        edits=edit_tests,
    )
    if "abl_zero" in measurement:
        report["zero_ablation_harm"] = float(np.mean(measurement["abl_zero"] - clean))
    if compiled_gain is not None:
        report["compiler"] = compiler_test(
            compiled_gain, measurement["cluster_ids"], train_tokens, n_circuits, draws=draws, seed=seed
        )
    return report


def compiler_test(gain, cluster_ids, train_tokens, n_circuits, *, draws=99_999, seed=0):
    margin = 20 * n_circuits * math.log2(train_tokens) / (2 * train_tokens)
    _, groups = np.unique(cluster_ids, return_inverse=True)
    deltas = np.bincount(groups, weights=np.asarray(gain) - margin)
    return dict(
        delta_L=float(np.mean(gain)),
        bic_margin=margin,
        delta_L_bic=float(np.mean(gain) - margin),
        p_bic=paired_cluster_sign_flip(deltas, draws=draws, seed=seed),
    )
