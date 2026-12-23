"""Frozen AR log probabilities from training sequences and fixed amino acid descriptors."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from ..core.amino_acids import AA20
from ..core.io import sha256_file
from .data import LN2

_V = len(AA20)
_RADIX = _V + 1
_N_CONTEXTS = _RADIX**3

PRIOR_KIND_ALIASES = {
    "h1_unigram": "unigram",
    "h2_biophysics": "local_biophysics",
    "h2_shuffled": "local_biophysics_shuffled",
}
ARM_ALIASES = {
    "H_0": "sequence_baseline",
    "H_1": "unigram",
    "H_2": "local_biophysics",
    "H_2_shuffled": "local_biophysics_shuffled",
    "H_0_struct": "structure_baseline",
    "H_3": "structural_3di",
    "H_3_shuffled": "structural_3di_shuffled",
}


def canonical_prior_kind(kind):
    return PRIOR_KIND_ALIASES.get(kind, kind)


def canonical_prior_arm(arm):
    return ARM_ALIASES.get(arm, arm)


def _descriptors():
    # IMGT tables of Zamyatnin volumes, Kyte-Doolittle hydropathy and side-chain pK:
    # https://www.imgt.org/IMGTeducation/Aide-memoire/_UK/aminoacids/abbreviation.html
    # https://www.imgt.org/IMGTeducation/Aide-memoire/_UK/aminoacids/charge/
    # Grantham polarity GRAR740102 and Chou-Fasman turn propensity CHOP780203:
    # https://www.genome.jp/ftp/db/community/aaindex/aaindex1
    order = "ARNDCQEGHILKMFPSTWYV"
    hydro = [1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5, 3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2]
    volume = [88.6, 173.4, 114.1, 111.1, 108.5, 143.8, 138.4, 60.1, 153.2, 166.7,
              166.7, 168.6, 162.9, 189.9, 112.7, 89.0, 116.1, 227.8, 193.6, 140.0]
    polarity = [8.1, 10.5, 11.6, 13.0, 5.5, 10.5, 12.3, 9.0, 10.4, 5.2, 4.9, 11.3, 5.7, 5.2, 8.0, 9.2, 8.6, 5.4, 6.2, 5.9]
    turn = [.74, 1.01, 1.46, 1.52, .96, .96, .95, 1.56, .95, .47, .50, 1.19, .60, .66, 1.56, 1.43, .98, .60, 1.14, .59]
    # Henderson-Hasselbalch fractional charge at pH 7 for IMGT's five charged side chains.
    charge = np.zeros(_V)
    for aa, pk in dict(D=3.9, E=4.2, K=10.5, R=12.5, H=6.0).items():
        sign = -1 if aa in "DE" else 1
        charge[order.index(aa)] = sign / (1 + 10 ** (sign * (7 - pk)))
    raw = np.column_stack((hydro, charge, volume, polarity, turn))[[order.index(a) for a in AA20]]
    return (raw - raw.mean(0)) / raw.std(0)


AA_PHYSICOCHEMICAL_5D = _descriptors()


class FrozenBasePrior(nn.Module):
    """The sealed artifact owns all prior state, independently of model snapshots."""

    def __init__(self, meta, **arrays):
        super().__init__()
        self.meta = meta
        for name, value in arrays.items():
            self.register_buffer(name, torch.from_numpy(value), persistent=False)

    def forward(self, input_ids, *, packed=None, loss_indices=None):
        if canonical_prior_kind(self.meta["kind"]) == "unigram":
            shape = input_ids.shape if loss_indices is None else loss_indices.shape
            return self.log_pi.expand(*shape, _V)
        # AR inputs are already shifted. Suppress the previous sequence even in a packed batch.
        pos = torch.arange(input_ids.size(-1), device=input_ids.device) if packed is None else packed.positions
        ids = input_ids.long().clamp_max(_V)
        x1 = ids.masked_fill(pos == 0, _V)
        x2 = ids.roll(1, -1).masked_fill(pos <= 1, _V)
        x3 = ids.roll(2, -1).masked_fill(pos <= 2, _V)
        index = (x1 * _RADIX + x2) * _RADIX + x3
        if loss_indices is not None:
            index = index.flatten().index_select(0, loss_indices)
        return self.log_q_table[index]


def _tokens(split):
    tokens = split.tokens_flat.cpu().numpy()
    if split.vocab_size != _V or not tokens.size or tokens.min() < 0 or tokens.max() >= _V:
        raise ValueError("Expected nonempty AA20 sequences")
    return tokens


def _context_counts(split, *, shuffle_context=False, seed=0):
    """Count (three preceding residues, target) in one pass with bounded work space."""
    tokens = _tokens(split)
    offsets = split.offsets.cpu().numpy()
    rng = np.random.default_rng(seed)
    counts = np.zeros(_N_CONTEXTS * _V, dtype=np.int64)
    causal_counts = np.zeros_like(counts) if shuffle_context else counts
    for i in range(0, split.n_sequences, 8192):
        rows = offsets[i:i + 8193]
        targets = tokens[rows[0]:rows[-1]]
        starts = rows[:-1] - rows[0]
        lengths = np.diff(rows)
        context = np.zeros(len(targets), dtype=np.int32)
        for lag in (1, 2, 3):
            previous = np.roll(targets, lag)
            for j in range(lag):
                previous[starts[lengths > j] + j] = _V
            context *= _RADIX
            context += previous
        if shuffle_context:
            causal_counts += np.bincount(context * _V + targets, minlength=counts.size)
            # Move whole contexts, including boundary indicators, independently within each row.
            if np.all(lengths == lengths[0]):
                context = rng.permuted(context.reshape(len(starts), -1), axis=1).ravel()
            else:
                for start, size in zip(starts, lengths, strict=True):
                    rng.shuffle(context[start:start + size])
        counts += np.bincount(context * _V + targets, minlength=counts.size)
    return counts.reshape(_N_CONTEXTS, _V), causal_counts.reshape(_N_CONTEXTS, _V)


def _nll_bits(counts, log_probs):
    return -float(np.sum(counts * log_probs)) / (counts.sum().item() * LN2)


def evaluate_frozen_base_prior(prior, split):
    """Return uncalibrated bits per residue on the original, causal sequence contexts."""
    if canonical_prior_kind(prior.meta["kind"]) == "unigram":
        return _nll_bits(np.bincount(_tokens(split), minlength=_V), prior.log_pi.cpu().numpy())
    return _nll_bits(_context_counts(split)[0], prior.log_q_table.cpu().numpy())


def fit_unigram_prior(train, *, alpha=0.5):
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Expected positive finite smoothing")
    counts = np.bincount(_tokens(train), minlength=_V)
    log_pi = log_softmax(np.log(counts + alpha)).astype(np.float32)
    meta = dict(kind="unigram", alpha=alpha, n_params=_V, n_free_params=_V - 1,
                train_nll_bits=_nll_bits(counts, log_pi))
    return FrozenBasePrior(meta, log_pi=log_pi)


def _features(indices):
    x1, x2, x3 = np.unravel_index(indices, (_RADIX,) * 3)
    phi = np.vstack((AA_PHYSICOCHEMICAL_5D, np.zeros(5)))
    a, b, c = phi[x1], phi[x2], phi[x3]
    # On valid histories the first missing residue determines t=0, 1, 2 respectively.
    linear = np.column_stack((np.ones(len(indices)), x1 == _V, (x1 != _V) & (x2 == _V),
                              (x2 != _V) & (x3 == _V), a, b, c))
    pairs = np.column_stack((a * b, a * c))
    # Only five nonzero candidate entries per context at most.
    repeats = []
    for lag, valid in ((x1, x1 != _V), (x2, x2 != _V), (x3, x3 != _V),
                       (x1, (x1 == x2) & (x1 != _V)), (x2, (x1 != x2) & (x2 != _V))):
        repeats.append((np.flatnonzero(valid), lag[valid]))
    return linear, pairs, repeats


def _scores(weights, features):
    linear, pairs, repeats = features
    logits = linear @ weights[:380].reshape(19, _V)
    logits += pairs @ (weights[380:430].reshape(10, 5) @ AA_PHYSICOCHEMICAL_5D.T)
    for match, bonus in zip(repeats, weights[430:], strict=True):
        logits[match] += bonus
    return logits


def fit_local_biophysics_prior(train, *, shuffle_context=False, seed=0, l2=1e-4):
    """Minimize mean multinomial NLL in nats plus l2/2 times squared coefficient norm."""
    if not math.isfinite(l2) or l2 <= 0:
        raise ValueError("Expected positive finite regularization")
    counts, causal_counts = _context_counts(train, shuffle_context=shuffle_context, seed=seed)
    active = np.flatnonzero(counts.sum(1))
    freq = counts[active] / counts.sum()
    mass = freq.sum(axis=1, keepdims=True)
    features = _features(active)
    linear, pairs, repeats = features

    def objective(weights):
        log_q = log_softmax(_scores(weights, features), axis=1)
        error = mass * np.exp(log_q) - freq
        gradient = np.concatenate((
            (linear.T @ error).ravel(),
            ((pairs.T @ error) @ AA_PHYSICOCHEMICAL_5D).ravel(),
            [error[match].sum() for match in repeats],
        ))
        return -np.sum(freq * log_q) + l2 * (weights @ weights) / 2, gradient + l2 * weights

    with threadpool_limits(limits=1, user_api="blas"):
        initial = np.zeros(435)
        initial[:_V] = np.log(counts.sum(0) + 0.5)
        initial[:_V] -= initial[:_V].mean()
        fit = minimize(objective, initial, jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"Local biophysics prior fit failed: {fit.message}")
        logits = _scores(fit.x, _features(np.arange(_N_CONTEXTS)))
        table = log_softmax(logits, axis=1).astype(np.float32)
    # Each of the 19 linear rows has a softmax gauge. The second lag match is
    # also the sum of the triple match and alternating match.
    meta = dict(kind="local_biophysics_shuffled" if shuffle_context else "local_biophysics", l2=l2,
                n_params=fit.x.size, n_free_params=fit.x.size - 19 - 1,
                train_nll_bits=_nll_bits(causal_counts, table))
    if shuffle_context:
        meta.update(seed=seed, fit_nll_bits=_nll_bits(counts, table))
    return FrozenBasePrior(meta, weights=fit.x, log_q_table=table)


def save_frozen_base_prior(path, prior):
    from .staging import seal, write_npz

    path = Path(path)
    arrays = {name: tensor.cpu().numpy() for name, tensor in prior.named_buffers()}
    write_npz(path, meta=json.dumps(prior.meta, sort_keys=True, allow_nan=False), **arrays)
    seal(path)
    return sha256_file(path)


def load_frozen_base_prior(path, *, expected_sha256=None):
    from .trainer import valid_receipt

    path = Path(path)
    if not valid_receipt(path) or (expected_sha256 is not None and sha256_file(path) != expected_sha256):
        raise ValueError(f"Invalid frozen base prior checksum for {path.name}")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        kind = canonical_prior_kind(meta.get("kind"))
        if kind == "unigram":
            shape, name, params = (_V,), "log_pi", {}
        elif kind in ("local_biophysics", "local_biophysics_shuffled"):
            shape, name, params = (_N_CONTEXTS, _V), "log_q_table", {"weights": data["weights"]}
            if params["weights"].shape != (435,) or not np.isfinite(params["weights"]).all():
                raise ValueError("Invalid local biophysics coefficients")
        else:
            raise ValueError("Unknown frozen prior")
        meta["kind"] = kind
        log_q = data[name]
        if (log_q.shape != shape or log_q.dtype != np.float32 or not np.isfinite(log_q).all()
                or not np.allclose(np.exp(log_q).sum(-1), 1.0)):
            raise ValueError("Invalid frozen log probabilities")
        return FrozenBasePrior(meta, **params, **{name: log_q})


def analyze_explicit_prior_conditioning(arm_receipts, *, bootstrap_draws=0):
    """Compare F-selected ladders within each paired panel. Every shift is baseline minus arm."""
    from .evaluator import recover_upper_bound_miscalibrated_receipt, rescore_singleton_receipt_on_F
    from .scaling_law import _eligible, _iso_loss_contours, _singleton_cells

    groups = {
        "sequence_priors": ("sequence_baseline", "unigram", "local_biophysics", "local_biophysics_shuffled"),
        "structure_priors": ("structure_baseline", "structural_3di", "structural_3di_shuffled"),
    }
    normalized = {}
    for raw_arm, rows in arm_receipts.items():
        arm = canonical_prior_arm(raw_arm)
        if arm in normalized:
            raise ValueError(f"Duplicate explicit prior arm {arm}")
        normalized[arm] = list(rows)
    if set(normalized).difference(*groups.values()):
        raise ValueError("Unknown explicit prior arm")

    def difference(a, b):
        return None if a is None or b is None else a - b

    report = {}
    for name, (baseline, *arms) in groups.items():
        runs = {}
        sizes = set()
        paired = {}
        fields = ("D", "train_path", "holdout_F_paths") if name == "sequence_priors" else ("D",)
        for arm in (baseline, *arms):
            rows = normalized.get(arm, [])
            runs[arm] = {}
            for receipt in rows:
                row = (recover_upper_bound_miscalibrated_receipt(receipt) if receipt.get("selection_tier") == "F"
                       else rescore_singleton_receipt_on_F(receipt))
                if row.get("objective", "ar") != "ar":
                    raise ValueError("Expected AR prior receipts")
                if not _eligible([row], loss_key="L_F_cal"):
                    continue
                config = row.get("config", {})
                seed = row.get("seed_idx", config.get("seed_idx", row.get("seed", config.get("seed", 0))))
                key = (row.get("rung", config.get("rung", row["P_total"])), seed)
                if key in runs[arm]:
                    raise ValueError(f"Duplicate rung and seed in {arm}")
                runs[arm][key] = dict(row, seed=seed)
                for key in fields:
                    value = row.get(key, config.get(key))
                    if value is not None and paired.setdefault((seed, key), value) != value:
                        raise ValueError(f"Mismatched {key} in {name} for seed {seed}")
                counts = row.get("cluster_counts")
                if counts is not None:
                    if isinstance(counts, dict) and set(counts) == {"1"}:
                        sizes.add(counts["1"])
                    elif isinstance(counts, list) and set(counts) == {1}:
                        sizes.add(len(counts))
                    else:
                        raise ValueError("Expected singleton clusters")
                elif row.get("M") is not None:
                    sizes.add(row["M"])
        if len(sizes) > 1:
            raise ValueError("Mismatched singleton pool sizes within a paired panel")
        # Match before seed aggregation so even the seed offsets use only paired observations.
        # While the baseline is absent, retain the arm fits and leave all baseline shifts undefined.
        measured = [set(runs[arm]) for arm in runs if normalized.get(arm)]
        common = set.intersection(*measured) if measured else set()
        if not common and measured:
            raise ValueError(f"No common eligible rung and seed in {name}")

        def ladder(arm, keys):
            rows = [row for key, row in runs[arm].items() if key in keys]
            return dict(dataset=arm, M=next(iter(sizes), None)), _eligible(rows, loss_key="L_F_cal")

        ladders = [ladder(arm, common) for arm in runs]
        width, fits, curves = _singleton_cells(ladders, 8, bootstrap_draws)
        _, (full_baseline,), _ = _singleton_cells([ladder(baseline, runs[baseline])], 8, bootstrap_draws)
        cells = {cell["dataset"]: cell for cell in fits}
        reference = cells[baseline]
        contours = _iso_loss_contours(curves)
        comparisons = {}
        for arm in arms:
            fit = cells[arm]
            shifts = []
            for contour in contours:
                p = {row["dataset"]: row["P"] for row in contour["points"]}
                shifts.append(dict(ell=contour["ell"], delta_P=difference(p.get(baseline), p.get(arm))))
            comparisons[arm] = dict(
                delta_L_F_cal=difference(reference["L_F_cal_min"], fit["L_F_cal_min"]),
                delta_L_F_inf=difference(reference["L_F_cal_inf"], fit["L_F_cal_inf"]),
                delta_P_star_global=difference(reference["P_star_global"], fit["P_star_global"]),
                iso_loss_shifts=shifts,
            )
        report[name] = dict(baseline=baseline, baseline_full_ladder=full_baseline, w_shared=width,
                            cells=cells, comparisons=comparisons, iso_loss_contours=contours)
    return report
