"""Train-only unit summaries, calibrated predictions and sealed single-winner selection."""

import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re

import numpy as np

from ..capacity_scaling.explicit_priors import AA_PHYSICOCHEMICAL_5D
from ..core.io import _atomic_write, assert_no_forbidden_infra_strings
from .circuit_dsl import (
    CalibratedLink,
    ObservableContext,
    compile_predicate,
    dsl_prompt,
    dsl_schema_sha256,
    fit_link_candidates,
    select_calibrated_link,
    iter_observable_tokens,
)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(obj):
    return hashlib.sha256(_canonical(obj)).hexdigest()


def extract_json_payload(text):
    """Ignore private reasoning and decode the first complete object, fenced or bare."""
    detail = ""
    if isinstance(text, str):
        text = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", text, flags=re.I | re.S)
        decoder = json.JSONDecoder()
        for start in re.finditer(r"\{", text):
            try:
                result, _ = decoder.raw_decode(text, start.start())
                _canonical(result)  # Reject nonfinite numbers accepted by Python's JSON decoder.
                return result
            except (ValueError, RecursionError) as exc:
                if not detail:
                    detail = f" ({exc})"
    raise ValueError(f"Expected a valid JSON object{detail}")


def partition_train_clusters(split, seed=0):
    """Keep the original sequence order within each deterministic cluster partition."""
    clusters = sorted(np.unique(split.cluster_ids), key=lambda c: _digest([int(seed), str(c)]))
    n = len(clusters)
    if n < 4:
        raise ValueError("Need at least four independent clusters")
    parts = [0]
    for i, frac in enumerate((0.20, 0.70, 0.85)):
        parts.append(min(n - 3 + i, max(parts[-1] + 1, round(n * frac))))
    parts.append(n)
    return tuple(
        split.subset(np.flatnonzero(np.isin(split.cluster_ids, clusters[a:b])))
        for a, b in zip(parts, parts[1:])
    )


def _fields(keys):
    return dict.fromkeys(keys.split())


_CELL = _fields("o aa z n")
_PAIR_CELL = _fields("a1 a2 res n")
_PAIR = dict(
    _fields("o1 o2 support"), sv=4, u=(4, 20), v=(4, 20), top_pos=[8, _PAIR_CELL], top_neg=[8, _PAIR_CELL]
)
_SCHEMA = dict(
    unit=_fields("objective_id unit_kind_id layer index n_layers d_model"),
    activation=dict(
        _fields("mean std skew kurtosis prevalence rms_write energy_top_decile energy_top_five"), quantiles=9
    ),
    effects=_fields("relp_bits direct_bits dL_total dL_direct dL_gain dark_space_frac dark_dim"),
    quadrants=dict.fromkeys("prevalence energy_share dL_total dL_direct dL_gain".split(), 4)
    | {"double_negative_leak_share": None},
    j_lens=dict(readout_20=20, pursuit_ids=8, pursuit_share=4, pursuit_control=4),
    lag_profile=dict(
        offsets=(64,), support=(64,), corr_phys=(64, 5), top_activating=[8, _CELL], top_inhibiting=[8, _CELL]
    ),
    aa_enrichment=dict(top_offsets=(6,), cond_mean_z=(6, 20), pair_summaries=[2, _PAIR]),
    two_body=dict(
        top_phys_products=[12, _fields("o1 j1 o2 j2 partial_r")],
        salt_pairs=[6, _fields("o1 o2 r")],
        helix_phase=dict(cos=5, sin=5, mom=5),
        strand_phase=5,
        nc_contrast=5,
        terminal_corr=4,
    ),
    uncertainty=dict(
        _fields("corr_nmask corr_prior_ent corr_pos corr_cdist"), corr_ent=3, corr_wvar=5, corr_nobs=3
    ),
    attention=dict(
        _fields("bos_mass self_mass mask_mass nterm_mass cterm_mass attn_entropy_bits axis_energy_share"),
        amp_by_freq=32,
        dft_power=4,
        lag_band_mass_past=5,
        lag_band_mass_future=5,
        ov_singular_values=10,
        copy_diag_excess=20,
    ),
)


def _checked(value, spec, key=""):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(spec, dict):
        if not isinstance(value, dict) or value.keys() - spec.keys():
            raise ValueError(f"Unknown dossier field at {key}")
        if ("n" in spec or "support" in spec and "o1" in spec) and value.keys() != spec.keys():
            raise ValueError("Incomplete dossier cell")
        return {k: _checked(v, spec[k], k) for k, v in value.items()}
    if spec is not None:
        if isinstance(spec, int):
            limit, item = spec, None
        elif isinstance(spec, tuple):
            limit, item = spec[0], spec[1] if len(spec) == 2 else None
        else:
            limit, item = spec
        if (
            not isinstance(value, (list, tuple))
            or len(value) > limit
            or isinstance(spec, int)
            and len(value) != limit
        ):
            raise ValueError(f"Invalid shape at {key}")
        return [_checked(v, item, key) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite dossier number at {key}")
    if key in ("unit_kind_id", "objective_id") and (type(value) is not int or value not in (0, 1)):
        raise ValueError("Invalid dossier enum")
    if key in ("aa", "a1", "a2", "pursuit_ids") and (type(value) is not int or not 0 <= value < 20):
        raise ValueError("Invalid dossier amino acid index")
    if key in ("n", "support") and (type(value) is not int or value < 32):
        raise ValueError("Insufficient support")
    return value if type(value) is int else float(format(value, ".5g"))


class QuarantinedDossier(dict):
    """Schema-validated numeric aggregates. Revalidate at the relay boundary after serialization."""

    def __init__(self, data):
        super().__init__(_checked(data, _SCHEMA))
        for section, fields in (
            ("lag_profile", ("offsets", "support", "corr_phys")),
            ("aa_enrichment", ("top_offsets", "cond_mean_z")),
        ):
            if section in self and len({len(self[section].get(key, [])) for key in fields}) > 1:
                raise ValueError("Inconsistent dossier array lengths")
        if len(_canonical(self)) > 16384:
            raise ValueError("Dossier exceeds 16 KiB")


def _context(bundle, objective, *, need_probs=False):
    ids = np.asarray(bundle["input_ids"])
    mask = np.asarray(bundle["scored_mask"], dtype=bool)
    if objective == "mlm_15" and (ids[mask] != 21).any():
        raise ValueError("MLM calibration targets must be masked")
    probs = bundle.get("prior_probs")
    entropy = bundle.get("prior_ent")
    if probs is not None and probs.shape == (int(mask.sum()), 20):
        # A compressed calibration bundle stores no prior rows for unscored sites.
        if need_probs:
            full = np.zeros((*ids.shape, 20), dtype=probs.dtype)
            full[mask] = probs
            probs = full
        else:
            entropy = np.zeros(ids.shape, dtype=float)
            entropy[mask] = -sum(
                p * np.log2(np.where(p > 0, p, 1.0)) for p in probs.astype(float, copy=False).T
            )
            probs = None
    return ObservableContext.from_input_ids(ids, objective, mask, prior_probs=probs, prior_ent=entropy)


def _sites(bundle, ctx, key="y"):
    values = np.asarray(bundle[key])
    if (
        key == "cluster_ids"
        and values.shape == (len(ctx.input_ids),)
        and len(values) != int(ctx.scored_mask.sum())
    ):
        values = values[np.nonzero(ctx.scored_mask)[0]]
    if values.shape == ctx.scored_mask.shape:
        values = values[ctx.scored_mask]
    if values.shape != (int(ctx.scored_mask.sum()),) or not len(values):
        raise ValueError(f"Expected a {key} value per scored site")
    return values


def _lagged(ctx):
    for offset, tokens in iter_observable_tokens(ctx):
        tok = tokens[ctx.scored_mask].astype(int)
        if (tok < 20).sum() >= 32:
            yield offset, tok


def _corr(x, y):
    a, b = x - np.mean(x, axis=0), y - y.mean()
    return np.sum(a * b.reshape((-1,) + (1,) * (a.ndim - 1)), axis=0) / np.maximum(
        np.sqrt(np.sum(a * a, axis=0) * (b * b).sum()), 1e-24
    )


def _probes(ctx):
    def probe(src):
        return compile_predicate(src, ctx.objective).eval_numpy(ctx)[ctx.scored_mask]

    return probe


def _extremes(cells, key, n=8):
    return sorted(cells, key=lambda row: row[key], reverse=True)[:n], sorted(cells, key=lambda row: row[key])[
        :n
    ]


def _pair_summary(first, second, tokens, z):
    a, b = tokens[first], tokens[second]
    keep = (a < 20) & (b < 20)
    idx = 20 * a[keep] + b[keep]
    counts = np.bincount(idx, minlength=400).reshape(20, 20)
    sums = np.bincount(idx, weights=z[keep], minlength=400).reshape(20, 20)
    rows, cols = np.nonzero(counts >= 32)
    if not len(rows):
        return None
    residual = sums / np.maximum(counts, 1) + z[keep].mean()
    for axis in (0, 1):
        residual -= sums.sum(axis, keepdims=True) / np.maximum(counts.sum(axis, keepdims=True), 1)
    residual *= np.where(counts >= 32, counts / (counts + 32), 0)
    u, s, v = np.linalg.svd(residual, full_matrices=False)
    cells = [dict(a1=i, a2=j, res=residual[i, j], n=counts[i, j]) for i, j in zip(rows, cols, strict=True)]
    pos, neg = _extremes(cells, "res")
    return dict(
        o1=first,
        o2=second,
        support=int(keep.sum()),
        sv=s[:4],
        u=u[:, :4].T,
        v=v[:4],
        top_pos=pos,
        top_neg=neg,
    )


def _interaction_summary(tokens, top, y, corr, mlm):
    products, salts = [], []
    total_energy = float(np.sum(y * y))
    table = np.pad(AA_PHYSICOCHEMICAL_5D, ((0, 2), (0, 0)))
    for a, b in combinations(top, 2):
        if abs(a - b) in (3, 4):
            salts.append(dict(o1=a, o2=b, r=corr(f"salt({a},{b})")))
        # Solve the partial correlations from the joint histogram. The product and
        # both main effects are constant inside each cell, unlike the response.
        ids = 22 * tokens[a] + tokens[b]
        n = np.bincount(ids, minlength=22**2)
        sums = np.bincount(ids, weights=y, minlength=22**2)
        x, w = (table[i] for i in np.divmod(np.arange(len(n)), 22))
        for j in range(5):
            for k in range(5):
                design = np.column_stack((np.ones_like(n), x[:, j], w[:, k]))
                pair = x[:, j] * w[:, k]
                gram = design.T @ (design * n[:, None])
                rhs = design.T @ np.column_stack((pair * n, sums))
                correction = rhs.T @ np.linalg.lstsq(gram, rhs, rcond=None)[0]
                p2 = max((pair * pair) @ n - correction[0, 0], 0.0)
                r2 = max(total_energy - correction[1, 1], 0.0)
                partial = (
                    (pair @ sums - correction[0, 1]) / math.sqrt(p2 * r2)
                    if min(p2, r2) > 1e-12 * len(y)
                    else 0.0
                )
                products.append(dict(o1=a, j1=j, o2=b, j2=k, partial_r=partial))

    def physical(pattern):
        return [corr(pattern.format(j)) for j in range(5)]

    return dict(
        top_phys_products=sorted(products, key=lambda t: -abs(t["partial_r"]))[:12],
        salt_pairs=sorted(salts, key=lambda t: -abs(t["r"]))[:6],
        helix_phase=dict(
            cos=physical("hcos({},-1,12)"), sin=physical("hsin({},-1,12)"), mom=physical("hmom({},-12,-1)")
        ),
        strand_phase=physical("scos({},-1,12)"),
        terminal_corr=[corr(f"n_ramp({r})") for r in (4, 8, 16, 32)],
        **(dict(nc_contrast=physical("contrast({},8)")) if mlm else {}),
    )


def build_circuit_dossier(bundle, *, objective="ar", unit=None, attention=None, effects=None, j_lens=None):
    """Summarize a canonical unit on dossier clusters only. No free text reaches the prompt."""
    ctx = _context(bundle, objective)
    y = _sites(bundle, ctx).astype(float)
    if len(y) < 32 or not np.isfinite(y).all():
        raise ValueError("Need at least 32 finite observations")
    z = (y - y.mean()) / max(y.std(), 1e-24)
    energy = np.sort((y - np.median(y)) ** 2)

    def share(fraction):
        return energy[-math.ceil(fraction * len(y)) :].sum() / max(energy.sum(), 1e-24)

    activation = dict(
        mean=y.mean(),
        std=y.std(),
        skew=(z**3).mean(),
        kurtosis=(z**4).mean(),
        quantiles=np.quantile(y, np.arange(1, 10) / 10),
        prevalence=(y > 0).mean(),
        rms_write=np.sqrt((y * y).mean()),
        energy_top_decile=share(0.1),
        energy_top_five=share(0.05),
    )
    cells, lags, means = [], {}, {}
    tokens = dict(_lagged(ctx))
    for o, tok in tokens.items():
        obs = tok < 20
        n = np.bincount(tok, minlength=22)[:20]
        sums = np.bincount(tok, weights=z, minlength=22)[:20]
        means[o] = np.divide(sums, n, out=np.zeros(20), where=n >= 32)
        cells.extend(dict(o=o, aa=a, z=means[o][a], n=n[a]) for a in np.flatnonzero(n >= 32))
        lags[o] = _corr(AA_PHYSICOCHEMICAL_5D[tok[obs]], z[obs])
    top = sorted(tokens, key=lambda o: -max(abs(lags[o]).max(), abs(means[o]).max()))[:6]
    pos, neg = _extremes(cells, "z")
    pairs = []
    for first, second in combinations(top, 2):
        pair = _pair_summary(first, second, tokens, z)
        if pair:
            pairs.append(pair)
    pairs = sorted(pairs, key=lambda row: -row["sv"][0])[:2]
    probe = _probes(ctx)

    def corr(src):
        return _corr(probe(src), z)

    uncertainty = dict(
        corr_ent=[corr(f"ent(-{w},-1)") for w in (4, 8, 16)],
        corr_nobs=[corr(f"nobs(-{w},-1)") for w in (4, 8, 16)],
        corr_wvar=[corr(f"wvar({j},-8,-1)") for j in range(5)],
        corr_pos=corr("pos"),
    )
    mlm = objective == "mlm_15"
    if mlm:
        uncertainty.update(corr_nmask=corr("nmask(-8,-1)"), corr_cdist=corr("cdist"))
    if ctx.prior_probs is not None or ctx.prior_ent is not None:
        uncertainty.update(corr_prior_ent=corr("prior_ent()"))
    data = dict(
        unit=dict(unit or {}, objective_id=int(mlm)),
        activation=activation,
        lag_profile=dict(
            offsets=list(tokens),
            support=[int((t < 20).sum()) for t in tokens.values()],
            corr_phys=list(lags.values()),
            top_activating=pos,
            top_inhibiting=neg,
        ),
        aa_enrichment=dict(top_offsets=top, cond_mean_z=[means[o] for o in top], pair_summaries=pairs),
        two_body=_interaction_summary(tokens, top, z, corr, mlm),
        uncertainty=uncertainty,
    )
    if "quadrant" in bundle:
        q = _sites(bundle, ctx, "quadrant").astype(int)
        shares = np.bincount(q, weights=y * y, minlength=4) / max((y * y).sum(), 1e-24)
        data["quadrants"] = dict(
            prevalence=np.bincount(q, minlength=4) / len(q),
            energy_share=shares,
            double_negative_leak_share=shares[3],
        )
    for name, values in (("attention", attention), ("effects", effects), ("j_lens", j_lens)):
        if values is not None:
            data[name] = values
    data = _checked(data, _SCHEMA)
    # Prefer preserving both rank-four summaries to retaining weak marginal lags.
    profile = data["lag_profile"]
    while len(_canonical(data)) > 16384 and len(profile["offsets"]) > 6:
        weakest = min(
            (i for i, o in enumerate(profile["offsets"]) if o not in top),
            key=lambda i: max(map(abs, profile["corr_phys"][i])),
        )
        for key in ("offsets", "support", "corr_phys"):
            profile[key].pop(weakest)
    return QuarantinedDossier(data)


def _surrogate_loss(bundle, pred):
    """Local quadratic interpolation on the measured five-point loss curve at each site."""
    losses = np.asarray(bundle["loss_values"], float)
    grid = np.broadcast_to(np.asarray(bundle["loss_grid"], float), losses.shape)
    if losses.shape != (len(pred), 5) or not np.isfinite(losses).all() or not (np.diff(grid) > 0).all():
        raise ValueError("Expected five ordered calibration points per scored site")
    z = np.clip(pred, grid[:, 0], grid[:, -1])
    mid = abs(grid - z[:, None]).argmin(axis=1).clip(1, 3)
    idx = mid[:, None] + np.array([-1, 0, 1])
    x = np.take_along_axis(grid, idx, axis=1)
    values = np.take_along_axis(losses, idx, axis=1)
    result = np.zeros_like(z)
    for i, j, k in ((0, 1, 2), (1, 0, 2), (2, 0, 1)):
        result += values[:, i] * (z - x[:, j]) * (z - x[:, k]) / ((x[:, i] - x[:, j]) * (x[:, i] - x[:, k]))
    return result


def _fidelity(bundle, pred, mu):
    if "measure" in bundle:
        record = bundle["measure"](pred, mu)
        clean, abl, repl = [np.asarray(record[k], float) for k in ("clean", "abl_mean", "repl")]
    elif "loss_values" in bundle:
        clean = np.asarray(bundle["clean_loss"], float)
        abl = _surrogate_loss(bundle, np.full_like(pred, mu))
        repl = _surrogate_loss(bundle, pred)
    else:
        # Fit residual summaries need no causal curves. Missing evidence can never pass selection.
        return 0.0, 0.0
    if not all(np.isfinite(x).all() for x in (clean, abl, repl)):
        raise ValueError("Nonfinite causal losses")
    harm = float((abl - clean).mean())
    return (1 - float((repl - clean).mean()) / harm if harm > 1e-12 and np.ptp(pred) else 0.0), harm


def _r2(y, pred):
    return float(1 - np.mean((pred - y) ** 2) / y.var()) if y.var() > 0 else 0.0


def event_rule(y, sparse):
    """Freeze the event definition on the fit sample only."""
    low, high = float(y.min()), float(y.max())
    if np.all((y - low <= 1e-9) | (high - y <= 1e-9)):
        threshold = 0.5 * (high - low)
        prevalence = float(np.mean(y - low >= threshold))
        return low, threshold, sparse and threshold > 1e-12 and prevalence <= 0.30
    center = float(np.median(y))
    threshold = float(np.quantile(abs(y - center), 0.95))
    return center, threshold, sparse and threshold > 1e-12


def _metrics(bundle, y, pred, mu, threshold, center, sparse):
    true, guess = (np.abs(v - center) >= threshold for v in (y, pred))
    tp, tn, fp, fn = (float(v.sum()) for v in (true & guess, ~true & ~guess, ~true & guess, true & ~guess))
    f1 = 2 * tp / max(1, 2 * tp + fp + fn) if threshold > 1e-12 and np.ptp(pred) else 0.0
    mcc = (tp * tn - fp * fn) / max(1, math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    fidelity, harm = _fidelity(bundle, pred, mu)
    r2 = _r2(y, pred)
    return dict(
        r=float(_corr(y, pred)),
        r2=r2,
        f1=f1,
        mcc=mcc,
        fidelity_mean=fidelity,
        ablation_harm=harm,
        skill=min(f1, mcc) if sparse else r2,
    )


_PROBES = (
    "hcos(0,-1,12)",
    "hsin(0,-1,12)",
    "scos(0,-1,12)",
    "salt(-1,-4)",
    "salt(-1,-5)",
    "n_ramp(8)",
    "ent(-8,-1)",
    "wvar(1,-8,-1)",
    "contrast(1,8)",
    "c_ramp(8)",
    "nmask(-8,-1)",
    "prior_ent()",
)


class RoundFeedback(dict):
    """Constructed solely from fit residuals and numeric fit/validation metrics."""


def build_round_feedback(fit, pred, metrics, *, objective="ar"):
    ctx = _context(fit, objective)
    y = _sites(fit, ctx)
    e = y - pred
    low, high = np.quantile(e, [0.1, 0.9])
    scale = max(e.std(), 1e-24)
    fp, fn, aa = [], [], []
    table = np.pad(AA_PHYSICOCHEMICAL_5D, ((0, 2), (0, 0)))
    tails = ((fp, e <= low), (fn, e >= high))
    target_scale = max(y.std(), 1e-24)
    for o, tok in _lagged(ctx):
        for rows, mask in tails:
            if mask.sum() >= 32:
                values = (table[tok[mask]] * e[mask, None]).mean(axis=0) / scale
                rows.extend([o, j, v] for j, v in enumerate(values))
        n = np.bincount(tok, minlength=22)
        sums = np.bincount(tok, weights=e, minlength=22)
        aa.extend([o, int(a), sums[a] / n[a] / target_scale] for a in np.flatnonzero(n[:20] >= 32))

    def ranked(rows, n):
        return sorted(rows, key=lambda row: -abs(row[-1]))[:n]

    probe, probes = _probes(ctx), []
    design = np.column_stack((np.ones(len(y)), pred))
    for i, src in enumerate(_PROBES):
        if (
            i in (8, 9, 10)
            and objective == "ar"
            or i == 11
            and ctx.prior_probs is None
            and ctx.prior_ent is None
        ):
            continue
        values = np.column_stack((probe(src), e))
        residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
        probes.append([i, _corr(*residual.T)])
    quadrants = []
    if "quadrant" in fit:
        labels = _sites(fit, ctx, "quadrant")
        for q in range(4):
            eq = e[labels == q]
            quadrants.append(
                [
                    len(eq) / len(e),
                    eq.mean(),
                    np.sqrt((eq * eq).mean()),
                    (eq * eq).sum() / max((e * e).sum(), 1e-24),
                ]
                if len(eq) >= 32
                else [0, 0, 0, 0]
            )
    feedback = RoundFeedback(
        metrics=metrics,
        worst_fp_phys=ranked(fp, 8),
        worst_fn_phys=ranked(fn, 8),
        worst_aa_resid=ranked(aa, 12),
        probe_bank_resid=ranked(probes, 12),
        quadrant_resid=quadrants,
    )

    def numeric(obj):
        if isinstance(obj, dict):
            return {k: numeric(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [numeric(v) for v in obj]
        return _checked(obj, None)

    return RoundFeedback(numeric(feedback))


def _data(predicate, bundle):
    ctx = _context(bundle, predicate.objective, need_probs="prior_p(" in predicate.canonical_src)
    y = _sites(bundle, ctx).astype(float)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite calibration targets")
    diagnostics = {}
    x = predicate.eval_numpy(ctx, diagnostics=diagnostics, training=True)[ctx.scored_mask]
    return y, x, diagnostics


def evaluate_candidate_on_calibration(predicate_src, fit, val, *, objective="ar", sparse=False):
    """Fit links once, using validation solely for the prespecified hinge decision."""
    predicate = compile_predicate(predicate_src, objective)
    y, x, fit_flags = _data(predicate, fit)
    yv, xv, val_flags = _data(predicate, val)
    clusters = _sites(fit, _context(fit, objective), "cluster_ids")
    affine, hinge = fit_link_candidates(x, y, clusters)
    link = select_calibrated_link(affine, hinge, xv, yv)
    center, threshold, sparse = event_rule(y, sparse)
    mu, sigma = float(y.mean()), float(y.std())
    if not sigma:
        raise ValueError("No target variation")
    metrics = []
    for bundle, values, feature, flags in ((fit, y, x, fit_flags), (val, yv, xv, val_flags)):
        row = _metrics(bundle, values, link.predict(feature), mu, threshold, center, sparse)
        row.update(
            r2_aff=_r2(values, affine.predict(feature)),
            r2_hinge=_r2(values, hinge.predict(feature)) if hinge else 0.0,
            n_ast_nodes=predicate.node_count,
            num_flags=round(sum(flags.values()) * len(values)),
            **flags,
        )
        metrics.append(row)
    return dict(
        predicate_src=predicate.canonical_src,
        canonical_ast_sha256=predicate.ast_sha256,
        frozen_link_params=link.to_dict(),
        link_type=link.link_type,
        n_ast_nodes=predicate.node_count,
        ablation_mean_hex=mu.hex(),
        sigma_y_hex=sigma.hex(),
        event_center_hex=center.hex(),
        event_threshold_hex=threshold.hex(),
        unit_regime="sparse" if sparse else "dense",
        fit_metrics=metrics[0],
        val_metrics=metrics[1],
        feedback=build_round_feedback(fit, link.predict(x), metrics, objective=objective),
    )


def _propose(client, messages):
    request = messages
    for _ in range(3):
        response = client.chat_completion(request)
        try:
            options = extract_json_payload(response).get("candidates")
            if not isinstance(options, list) or not 1 <= len(options) <= 2:
                raise ValueError("Expected a candidates array with one or two objects")
            return options, None
        except ValueError as exc:
            error = str(exc)
            request = [*request, dict(role="user", content=f"Format error: {error}. Return corrected JSON.")]
    return [], error


EDIT_NAMES = ("shuffle", "relabel", "repeat_disrupt", "phase_disrupt", "charge_swap", "mirror")


def _system_prompt(objective, edits):
    masked = objective == "mlm_15"
    mlm_fields = (
        "nc_contrast[j] uses contrast(j,8). corr_nmask uses nmask(-8,-1), corr_cdist uses cdist. "
        if masked else ""
    )
    mlm_edits = (
        "mask_past and mask_future mask observed residues within 8 positions before or after t respectively. "
        if masked else ""
    )
    probes = ", ".join(f"{i}={src}" for i, src in enumerate(_PROBES) if masked or i not in (8, 9, 10))
    return (
        dsl_prompt(objective)
        + "\nPredict activation y up to a signed affine link. The dossier gives train-only aggregates. "
        "unit_kind_id 0 is a neuron, 1 a projected head. activation gives moments, deciles, positive "
        "prevalence and top 10%/5% shares of squared deviation from the median. z is standardized y. "
        "Correlations are Pearson with y. lag_profile aligns offsets, observed support and corr_phys "
        "by descriptor. Top activating/inhibiting cells show mean z by offset and residue, with count n. "
        "aa_enrichment.cond_mean_z gives these means in AA20 order at top_offsets (n<32 set to zero). "
        "pair_summaries give observed pair counts and rank-four SVD (sv,u,v) of mean z minus row and "
        "column means plus grand mean, shrunk by n/(n+32), zero for n<32. top_pos/top_neg list extremes.\n"
        "two_body.top_phys_products gives descriptor product correlations controlling for both main effects. "
        "salt_pairs uses salt(o1,o2). helix_phase cos/sin/mom by j use hcos(j,-1,12), hsin(j,-1,12), "
        "hmom(j,-12,-1). strand_phase uses scos(j,-1,12). terminal_corr uses n_ramp at 4,8,16,32. "
        "uncertainty correlates ent and nobs over the past 4,8,16 positions, wvar by j over the past 8, "
        f"pos and available prior_ent. {mlm_fields}"
        "quadrants give prevalence and y^2 shares by gate/up sign (++,+-,-+,--), leak is -- share. "
        "attention gives mean past/future observed mass by distance 1-3,4-7,8-15,16-31,32+, "
        "BOS/self/mask/terminal masses, entropy in bits and leading axis variance share. "
        "Optional amp_by_freq, ov_singular_values, copy_diag_excess give RoPE amplitudes, "
        "OV spectrum and AA20 copy diagonal. effects gives bit attributions and ablation loss changes "
        "(total, direct, RMS gain). j_lens gives AA20 readout and greedy pursuit IDs and shares at 1,2,4,8.\n"
        "Edits act on observed context only (AR prefix, MLM both sides). shuffle permutes, mirror reverses, "
        "phase_disrupt swaps consecutive disjoint pairs, relabel permutes AA identities within each group, "
        "repeat_disrupt increments the AA20 index modulo 20 at immediate repeats, charge_swap swaps K/D and R/E. "
        f"{mlm_edits}Return a JSON object with candidates, an array of one or two objects. "
        "Each has predicate_src (one expression) and edit_predictions (map each edit to the predicted "
        f"sign -1,0,1 of mean edited minus original y). Predict all edits: {', '.join(sorted(edits))}. "
        "Feedback is in candidate order. Metrics are fit then validation. Physical rows give offset, "
        f"descriptor and residual statistic. Probe indices: {probes}."
    )


def _single_unit(spec, client):
    dossier = QuarantinedDossier(spec["dossier"])
    objective = spec["objective"]
    sparse = dossier["activation"]["energy_top_five"] >= 0.5
    fit, val = spec["fit"], spec["val"]
    if dossier["unit"]["objective_id"] != int(objective == "mlm_15"):
        raise ValueError("Dossier objective mismatch")
    fit_ids, val_ids = (set(np.asarray(b["cluster_ids"]).ravel()) for b in (fit, val))
    if fit_ids & val_ids:
        raise ValueError("Overlapping fit and validation clusters")
    edits = set(EDIT_NAMES)
    if objective == "mlm_15":
        edits.update(["mask_past", "mask_future"])
    system = _system_prompt(objective, edits)
    messages = [dict(role="system", content=system), dict(role="user", content=_canonical(dossier).decode())]
    trace, valid, seen = [], [], set()
    best = -math.inf
    for iteration in range(3):
        feedback = []
        before = best
        history, error = _propose(client, messages)
        turn = dict(model=getattr(client, "last_model", None), candidates=history, feedback=feedback)
        trace.append(turn)
        if error:
            turn["error"] = error
            break
        for candidate in history:
            try:
                if not isinstance(candidate, dict) or not isinstance(candidate.get("predicate_src"), str):
                    raise ValueError("Expected a predicate_src string")
                src = candidate["predicate_src"]
                signs = candidate.get("edit_predictions")
                if (
                    not isinstance(signs, dict)
                    or signs.keys() != edits
                    or any(type(v) is not int or v not in (-1, 0, 1) for v in signs.values())
                ):
                    raise ValueError("Expected edit_predictions with every edit and integer signs -1,0,1")
                predicate = compile_predicate(src, objective)
                if predicate.ast_sha256 in seen:
                    raise ValueError("Duplicate candidate")
                seen.add(predicate.ast_sha256)
                result = evaluate_candidate_on_calibration(src, fit, val, objective=objective, sparse=sparse)
            except ValueError as exc:
                feedback.append(dict(invalid=1, error=str(exc)))
                continue
            feedback.append(result.pop("feedback"))
            result["edit_predictions"] = {
                k: v
                for k, v in signs.items()
                if v == 0
                or abs(val.get("edit_effects", {}).get(k, 0)) >= 0.2 * float.fromhex(result["sigma_y_hex"])
            }
            best = max(best, result["val_metrics"]["skill"])
            valid.append(result)
        if any(
            r["val_metrics"]["skill"] >= 0.92 and r["val_metrics"]["fidelity_mean"] >= 0.90 for r in valid
        ):
            break
        if iteration and best - before < 0.005:
            break
        messages.extend(
            [
                dict(role="assistant", content=_canonical(dict(candidates=history)).decode()),
                dict(role="user", content=_canonical(dict(feedback=feedback)).decode()),
            ]
        )
    record = {k: v for k, v in spec.items() if k not in ("fit", "val", "select", "dossier")}
    record.update(
        dossier_sha256=_digest(dossier),
        dsl_schema_sha256=dsl_schema_sha256(),
        transcript_sha256=_digest(trace),
        trace=trace,
        eligible=False,
        site_set="scored",
    )
    # No generation call can occur after this point. Each frozen link is evaluated once.
    if not valid:
        return record
    tested = []
    select = spec["select"]
    if callable(select):
        select = select()
    if (fit_ids | val_ids).intersection(np.asarray(select["cluster_ids"]).ravel()):
        raise ValueError("Overlapping selection clusters")
    for result in valid:
        try:
            actual, feature, flags = _data(compile_predicate(result["predicate_src"], objective), select)
        except ValueError:
            continue
        pred = CalibratedLink.from_dict(result["frozen_link_params"]).predict(feature)
        metrics = _metrics(
            select,
            actual,
            pred,
            float.fromhex(result["ablation_mean_hex"]),
            float.fromhex(result["event_threshold_hex"]),
            float.fromhex(result["event_center_hex"]),
            result["unit_regime"] == "sparse",
        )
        metrics.update(flags)
        effects = select.get("edit_effects", {})
        signs = result["edit_predictions"]
        tol = 0.05 * float.fromhex(result["sigma_y_hex"])
        hits = [
            abs(effects[k]) <= tol if v == 0 else v * effects[k] > 0 for k, v in signs.items() if k in effects
        ]
        metrics["edit_score"] = float(sum(hits) / max(1, len(signs)))
        result["select_metrics"] = metrics
        result["J"] = float(
            0.55 * metrics["skill"]
            + 0.35 * np.clip(metrics["fidelity_mean"], -1, 1)
            + 0.10 * metrics["edit_score"]
            - 0.0005 * result["n_ast_nodes"]
        )
        tested.append(result)
    if tested:
        cutoff = max(t["J"] for t in tested) - 0.005
        winner = min(
            (t for t in tested if t["J"] >= cutoff),
            key=lambda t: (t["n_ast_nodes"], t["link_type"] != "affine", t["predicate_src"]),
        )
        row = winner["select_metrics"]
        record.update(
            winner,
            eligible=bool(
                row["skill"] >= 0.50 and row["fidelity_mean"] >= 0.40 and row["ablation_harm"] > 1e-5
            ),
        )
    return record


def run_three_round_refinement(unit_specs, client):
    return [_single_unit(spec, client) for spec in unit_specs]


def _hex_values(obj, *, decode=False, key=""):
    if decode and (key.endswith("_hex") or key == "frozen_link_params"):
        return obj
    if isinstance(obj, dict):
        return {k: _hex_values(v, decode=decode, key=k) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_hex_values(v, decode=decode) for v in obj]
    if not decode and isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("Nonfinite manifest")
        return obj.hex()
    if decode and isinstance(obj, str) and re.fullmatch(r"-?0x[01]\.[a-f0-9]+p[+-]\d+", obj):
        return float.fromhex(obj)
    return obj


def seal_precommitment_manifest(manifest, path):
    """Use the exact canonical bytes as the source of the externally pinned study root."""
    path = Path(path)
    assert_no_forbidden_infra_strings(manifest)
    data = _canonical(_hex_values(manifest))
    digest = hashlib.sha256(data).hexdigest()
    _atomic_write(path, data)
    _atomic_write(path.with_name(path.name + ".sha256"), f"{digest}  {path.name}\n".encode())
    return digest


def verify_precommitment_manifest(path, expected_sha256):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Invalid precommitment manifest SHA-256")
    result = json.loads(data)
    if not isinstance(result, dict) or _canonical(result) != data:
        raise ValueError("Noncanonical precommitment manifest")
    return _hex_values(result, decode=True)
