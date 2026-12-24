"""Train-only frozen sequence priors and residual absorption experiments."""

import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
from scipy.linalg import helmert, qr
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

from ..capacity_scaling import trainer
from ..capacity_scaling.backbones import build_backbone
from ..capacity_scaling.data import (
    DatasetBundle,
    DISJOINT_PASSES,
    LN2,
    make_batch,
    plan_batches,
    train_eval_sets,
    train_unigram_logp,
)
from ..capacity_scaling.evaluator import (
    cache_split_logits,
    score_at_frozen_temperature,
    solve_temperature_calibration,
)
from ..capacity_scaling.explicit_priors import (
    AA_PHYSICOCHEMICAL_5D,
    FrozenBasePrior,
    _context_counts,
    fit_local_biophysics_prior,
    fit_unigram_prior,
    save_frozen_base_prior,
)
from ..core.io import sha256_file
from ..core.optimizers import build_infosd_optimizer, compute_width_scaled_lr, set_optimizer_lr
from ._benchmark import score_panel
from .backbone_dissection import _prior_digest
from . import circuit_dsl as dsl

_FAMILIES = {
    "unigram": (),
    "local_biophysics": (),
    "saturated_local_markov": ("sat",),
    "fourgram_backoff": (),
    "dirichlet": ("dm",),
    "multiscale_composition": ("dm", "composition"),
    "terminal_boundary": ("terminal",),
    "nonlocal_biophysical_couplings": ("nonlocal",),
    "compositional_only": ("dm", "composition", "terminal"),
    "structural_nonlocal_only": ("nonlocal",),
    "distilled_biophysics": ("dm", "composition", "terminal", "nonlocal"),
    "saturated_distilled_biophysics": ("sat", "dm", "composition", "terminal", "nonlocal"),
}
_LOCAL = {"local_biophysics", "compositional_only", "structural_nonlocal_only", "distilled_biophysics"}
_L2 = 1e-4
_SATURATED = "saturated_distilled_biophysics"
_AR = _SATURATED + "_ar"
_MLM = _SATURATED + "_mlm"
_COMPILED = "compiled_circuit_prior"
_OBJECTIVES = {_AR: "ar", _MLM: "mlm_15"}
_CPU_CACHE_BYTES = 512 * 1024**2


class CircuitFitError(ValueError):
    """A valid frozen circuit could not be estimated on the supplied data."""


def _train_digest(split):
    h = hashlib.sha256(split.tokens_flat.cpu().numpy().tobytes())
    h.update(split.offsets.cpu().numpy().tobytes())
    return h.hexdigest()


def _metadata_bytes(prior):
    schema = {
        name: {"shape": list(buf.shape), "dtype": str(buf.dtype)}
        for name, buf in prior.named_buffers()
        if name != "_meta_bytes"
    }
    payload = json.dumps(
        dict(meta=prior.meta, buffers=schema),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    )
    return torch.from_numpy(np.frombuffer(payload.encode("utf-8"), dtype=np.uint8).copy())


def _seal_metadata(prior):
    prior.register_buffer("_meta_bytes", _metadata_bytes(prior), persistent=False)
    return prior


def _context(ids):
    history = F.pad(ids.clamp_max(20), (2, 0), value=20)
    a, b, c = history[:, 2:], history[:, 1:-1], history[:, :-2]
    return a, b, c, ((a * 21 + b) * 21 + c)


def _prefix(ids):
    return F.one_hot(ids.clamp_max(20), 21)[..., :20].double().cumsum(1)


def dirichlet_mutation_delta(counts, a, b, kappa, pi):
    """Exact exchangeable sequence log-likelihood change in nats."""
    counts = torch.as_tensor(counts, dtype=torch.double)
    mass = counts + kappa * torch.as_tensor(pi, device=counts.device, dtype=torch.double)
    return mass[..., b].log() - (mass[..., a] - 1).log() if a != b else mass[..., a] * 0


def _moments(lag, kind, *, windows=((4, 7), (8, 15), (16, 31), (32, 48))):
    t = lag.clamp_min(1)
    if kind == "composition":
        return torch.stack([(lag >= 1) * torch.exp(-t / tau) for tau in (8, 32, math.inf)])
    bands = []
    for lo, hi in windows:
        band = ((lag >= lo) & (lag <= hi)) * torch.sin(math.pi * (lag - lo + 1) / (hi - lo + 2))
        bands.append(band / band.sum(-1, keepdim=True).clamp_min(1))
    periodic = []
    for degree in (100, 180):
        for scale in (4, 12):
            phase = t * math.radians(degree)
            decay = (lag >= 1) * torch.exp(-t / scale)
            periodic.append(decay * phase.cos())
            # sin(pi * integer) vanishes identically.
            if degree != 180:
                periodic.append(decay * phase.sin())
    return torch.stack(bands + periodic)


def _observed_counts(ids):
    aa = F.one_hot(ids.clamp_max(20), 21)[..., :20].double()
    return aa.sum(1, keepdim=True) - aa


def _extent(ids):
    """Last occupied coordinate plus one. Interior unobserved symbols do not shift positions."""
    pos = torch.arange(ids.size(1), device=ids.device)
    return ((ids != 20) * (pos + 1)).amax(1, keepdim=True)


def _mlm_features(ids, pi, loss_indices=None):
    """Two disjoint directional designs. All kernels have an exactly zero diagonal."""

    def select(values):
        return values if loss_indices is None else values.flatten(0, 1).index_select(0, loss_indices)

    phi = pi.new_tensor(AA_PHYSICOCHEMICAL_5D)
    table = F.pad(phi, (0, 0, 0, 1))
    aa = F.one_hot(ids.clamp_max(20), 21)[..., :20].double()
    pos = torch.arange(ids.size(1), device=ids.device, dtype=pi.dtype)
    pad = F.pad(ids.clamp_max(20), (3, 3), value=20)
    linear, pairs, bonus, near = [], [], [], []
    # Factor the sequence contractions before expanding the design. During
    # random-mask training only the scored sites need the 845 feature columns.
    for sign in (-1, 1):
        t = pos.expand_as(ids) if sign < 0 else (_extent(ids) - 1 - pos).clamp_min(0)
        t = select(t)
        linear.extend([(t == i)[..., None] for i in range(3)])
        linear.append(torch.stack(((-t / 4).exp(), t.log1p()), -1))
        neighbors = [pad[:, k : k + ids.size(1)] for k in (3 + sign * j for j in (1, 2, 3))]
        a, b, c = map(select, neighbors)
        near.append(a)
        for x in (a, b, c):
            hot = F.one_hot(x, 21)
            linear.extend((hot[..., :19], hot[..., 20:]))
        pairs.extend((table[a] * table[b], table[a] * table[c]))
        bonus.append((a == b)[..., None] * F.one_hot(a, 21)[..., :20])

        lag = sign * (pos - pos[:, None])
        kernels = torch.cat(
            (
                _moments(lag, "composition"),
                _moments(lag, "nonlocal", windows=((4, 7), (8, 15), (16, 23), (24, 32))),
            )
        )
        history = select(torch.einsum("kts,bsa->btka", kernels, aa))
        # Normalize over observed support. A masked column still contributes physical distance.
        freq = history[..., :7, :]
        freq = freq / freq.sum(-1, keepdim=True).clamp_min(1e-20)
        centered = freq[..., :3, :] - freq[..., :3, :].sum(-1, keepdim=True) * pi
        bonus.extend(centered.unbind(-2))
        pairs.append((centered @ phi).flatten(-2))
        # For each potential continuation j on this flank, compare the suffix of
        # length 1, 2, or 3 strictly farther out than j with the one at the query.
        match = lag > 0
        for token in neighbors:
            match = match & (token[:, :, None] == token[:, None, :]) & (token[:, :, None] < 20)
            bonus.append(select(match.double() @ aa))
        bonus.extend(freq[..., 3:7, :].unbind(-2))
        physical = torch.cat((freq[..., 3:7, :], history[..., 7:, :]), -2) @ phi
        pairs.extend((physical.flatten(-2), (physical * table[a][..., None, :]).flatten(-2)))

    left, right = near
    pairs.append(table[left] * table[right])
    bonus.append((left == right)[..., None] * F.one_hot(left, 21)[..., :20])
    return torch.cat(linear, -1).double(), torch.cat(pairs, -1), torch.stack(bonus, -1).double()


def _features(ids, kind, pi):
    """Factor logits into free AA contrasts, descriptor interactions and scalar bonuses."""
    if kind == _MLM:
        return _mlm_features(ids, pi)
    if kind == _AR:
        kind = _SATURATED
    families = _FAMILIES[kind]
    phi = pi.new_tensor(AA_PHYSICOCHEMICAL_5D)
    table = F.pad(phi, (0, 0, 0, 1))
    a, b, c, index = _context(ids)
    pos = torch.arange(ids.size(1), device=ids.device, dtype=pi.dtype)
    t = pos.expand_as(ids)
    linear, pairs, bonus = [], [], []
    if "sat" in families:
        linear.extend([(t == i).to(pi.dtype)[..., None] for i in range(3)])
        for x in (a, b, c):
            linear.append(F.one_hot(x, 21)[..., :19].to(pi.dtype))
        pairs.extend([table[a] * table[b], table[a] * table[c]])
        bonus.append((a == b)[..., None] * F.one_hot(a, 21)[..., :20])
    if "terminal" in families:
        if kind == "terminal_boundary":
            linear.extend([(t == i).to(pi.dtype)[..., None] for i in range(3)])
        linear.append(torch.stack(((-t / 4).exp(), t.log1p()), -1))
    if "composition" in families or "nonlocal" in families:
        # AR inputs at column s hold residue s-1.
        lag = pos[:, None] - pos + 1
        aa = F.one_hot(a, 21)[..., :20].to(pi.dtype)

        def history(name):
            kernels = _moments(lag, name)
            return torch.einsum("kts,bsa->btka", kernels, aa)

        if "composition" in families:
            if kind == "multiscale_composition":
                bonus.append(aa)  # The local and saturated bases already include self-copy.
            scales = history("composition")
            freq = scales / scales.sum(-1, keepdim=True).clamp_min(1e-20)
            centered = freq - freq.sum(-1, keepdim=True) * pi
            bonus.extend(centered.unbind(-2))
            pairs.append((centered @ phi).flatten(-2))
            # Count earlier continuations of the current suffix. A continuation
            # at input s is observable exactly when s <= t.
            for suffix in (1, 2, 3):
                code = (a, a * 21 + b, index)[suffix - 1]
                match = (code[:, :, None] == code.roll(1, 1)[:, None, :]) & (lag >= 1) & (pos > suffix)
                bonus.append(match.to(pi.dtype) @ aa)
        if "nonlocal" in families:
            moments = history("nonlocal")
            bonus.extend(moments[:, :, :4].unbind(-2))
            physical = moments @ phi
            pairs.extend([physical.flatten(-2), (physical * table[a][..., None, :]).flatten(-2)])

    def cat(parts):
        return torch.cat(parts, -1).to(pi.dtype) if parts else pi.new_empty(*ids.shape, 0)

    return (
        cat(linear),
        cat(pairs),
        torch.stack(bonus, -1).to(pi.dtype) if bonus else pi.new_empty(*ids.shape, 20, 0),
    )


def _sizes(features):
    x, p, b = features
    return x.size(-1) * 19, p.size(-1) * 5, b.size(-1)


def _scores(weights, features, phi):
    x, p, b = features
    linear, pairs, bonus = weights.split(_sizes(features))
    out = F.pad(x @ linear.view(-1, 19), (0, 1))
    if pairs.numel():
        out = out + (p @ pairs.view(-1, 5)) @ phi.T
    if bonus.numel():
        out = out + b @ bonus
    return out


class SymbolicBasePrior(FrozenBasePrior):
    """Frozen log probabilities on shifted AR or masked, unshifted MLM inputs."""

    def forward(self, input_ids, *, packed=None, loss_indices=None):
        if packed is not None:
            flat = torch.arange(input_ids.numel(), device=input_ids.device)
            row = torch.searchsorted(packed.cu_seqlens[1:], flat, right=True)
            width = packed.max_seqlen
            idx = row * width + packed.positions
            padded = input_ids.new_full(((len(packed.cu_seqlens) - 1) * width,), 20)
            padded.index_copy_(0, idx, input_ids)
            return self.forward(
                padded.view(-1, width), loss_indices=idx if loss_indices is None else idx[loss_indices]
            )
        if input_ids.ndim != 2:
            raise ValueError("Expected a padded batch or a packed layout")
        with torch.no_grad(), torch.autocast(input_ids.device.type, enabled=False):
            return self._padded(input_ids.long(), loss_indices)

    def _padded(self, ids, loss_indices):
        kind = self.meta["kind"]
        if kind == _AR:
            kind = _SATURATED
        if kind == _MLM:
            base = (_observed_counts(ids) + self.kappa * self.pi).log()
            if loss_indices is not None:
                base = base.flatten(0, 1)[loss_indices]
            if hasattr(self, "coeff"):
                features = _mlm_features(ids, self.pi, loss_indices)
                base = base + _scores(self.coeff, features, self.phi)
            return base.log_softmax(-1)
        families = _FAMILIES[kind]
        if kind in ("local_biophysics", "unigram"):
            return super().forward(ids, loss_indices=loss_indices)
        if hasattr(self, "log_q_table"):
            base = self.log_q_table[_context(ids)[-1]].to(self.pi.dtype)
        else:
            base = self.pi.log().expand(*ids.shape, 20)
        if "dm" in families:
            base = base + (_prefix(ids).to(self.pi.dtype) + self.kappa * self.pi).log() - self.pi.log()
        if hasattr(self, "coeff"):
            base = base + _scores(self.coeff, _features(ids, kind, self.pi), self.phi)
        logp = base.log_softmax(-1)
        return logp if loss_indices is None else logp.flatten(0, 1)[loss_indices]

    def mutation_delta(self, counts, a, b):
        if self.meta["kind"] != "dirichlet":
            raise ValueError("Closed-form mutation deltas require the exchangeable Dirichlet prior")
        return dirichlet_mutation_delta(counts, a, b, self.kappa, self.pi)


def _compile_records(base, circuits):
    if not isinstance(base, SymbolicBasePrior) or base.meta["kind"] not in _OBJECTIVES:
        raise ValueError("Compiled circuits require an objective-native saturated prior")
    objective = base.meta["objective"]
    records = []
    for item in circuits:
        link = expected = None
        if isinstance(item, dict):
            if item.get("objective", objective) != objective:
                raise ValueError("Circuit objective mismatch")
            if item.get("dsl_schema_sha256", base.meta["dsl_schema_sha256"]) != base.meta["dsl_schema_sha256"]:
                raise ValueError("Circuit schema mismatch")
            expected = item.get("canonical_ast_sha256")
            link = item.get("frozen_link_params", item.get("link"))
            item = item["predicate_src"]
        elif isinstance(item, tuple):
            item, link = item
        if isinstance(link, dict):
            link = dsl.CalibratedLink.from_dict(link)
        if link is not None and not isinstance(link, dsl.CalibratedLink):
            raise ValueError("Invalid circuit link")
        if isinstance(item, dsl.CompiledPredicate):
            if item.objective != objective:
                raise ValueError("Circuit objective mismatch")
            item = item.canonical_src
        predicate = dsl.compile_predicate(item, objective)
        if expected is not None and expected != predicate.ast_sha256:
            raise ValueError("Circuit AST digest mismatch")
        records.append((predicate, link))
    if not records:
        raise ValueError("Expected at least one circuit")
    return records


def _circuit_features(records, ids, base, scored, rates=None, *, length=None):
    pos = torch.arange(ids.size(1), device=ids.device)
    if length is None:
        length = _extent(ids)
    valid = pos < length
    probs = base.exp()
    ctx = dsl.ObservableContext(
        ids, valid, scored, pos, length, records[0][0].objective, -(probs * base).sum(-1) / LN2, probs
    )
    columns = []
    for i, (predicate, link) in enumerate(records):
        stats = {} if rates is not None else None
        feature = predicate.eval_torch(ctx, diagnostics=stats)
        if rates is not None:
            rates[i] += np.array([stats["saturation_frac"], stats["small_denom_frac"]]) * int(scored.sum())
        columns.append(feature if link is None else link.predict(feature))
    return torch.stack(columns, -1)


def _extension(base, design, weights, q):
    aa = design @ (weights[:, :19] @ q.T)
    gain = design @ weights[:, 19:]
    return (base + aa + gain * (base - base.mean(-1, keepdim=True))).log_softmax(-1)


class CompiledCircuitPrior(SymbolicBasePrior):
    """Closed-loop log probabilities with 19 AA contrasts and one gain per circuit."""

    def __init__(self, base_prior, records, mean, scale, weights, train_sha256):
        k = len(records)
        bound = 1 / (8 * k)
        if (
            mean.shape != (k,)
            or scale.shape != (k,)
            or weights.shape != (k, 20)
            or any(x.dtype != torch.double or not x.isfinite().all() for x in (mean, scale, weights))
            or (scale <= 0).any()
            or (weights[:, -1].abs() > bound).any()
        ):
            raise ValueError("Invalid compiled prior coefficients")
        circuits = [
            dict(
                predicate_src=pred.canonical_src,
                canonical_ast_sha256=pred.ast_sha256,
                frozen_link_params=link.to_dict() if link is not None else None,
            )
            for pred, link in records
        ]
        super().__init__(
            dict(
                kind=_COMPILED,
                objective=base_prior.meta["objective"],
                n_free_params=20 * k,
                train_sha256=train_sha256,
                parent_prior_sha256=_prior_digest(base_prior),
                dsl_schema_sha256=dsl.dsl_schema_sha256(),
                l2=_L2,
                circuits=circuits,
                base_meta=base_prior.meta,
            )
        )
        self.base_prior = base_prior
        self.records = tuple(records)
        for key, value in dict(
            mean=mean, scale=scale, weights=weights, Q=weights.new_tensor(helmert(20).T)
        ).items():
            self.register_buffer(key, value, persistent=False)
        _seal_metadata(self)
        self.to(weights.device)

    @property
    def gamma(self):
        return self.weights[:, -1]

    def _padded(self, ids, loss_indices):
        base = self.base_prior(ids)
        length = _extent(ids)
        features = _circuit_features(self.records, ids, base, ids != 20, length=length)
        if self.meta["objective"] == "mlm_15" and (length < ids.size(1)).any():
            # The first PAD may itself be a self-blindness probe of the final
            # residue. Evaluate that site as present without extending any
            # other query's context or changing its terminal coordinates.
            rows = (length[:, 0] < ids.size(1)).nonzero().flatten()
            cols = length[rows, 0]
            extra = _circuit_features(
                self.records, ids[rows], base[rows], ids[rows] != 20, length=length[rows] + 1
            )
            features[rows, cols] = extra[torch.arange(len(rows), device=ids.device), cols]
        if loss_indices is not None:
            features = features.flatten(0, 1)[loss_indices]
            base = base.flatten(0, 1)[loss_indices]
        design = ((features - self.mean) / self.scale).clamp(-8, 8)
        return _extension(base, design, self.weights, self.Q)


@torch.no_grad()
def _design(base_prior, records, split, device, budget):
    base_prior = base_prior.to(device)
    rates = np.zeros((len(records), 2))
    rows = []
    for ids, mask, y in _data(split.to(device), budget, base_prior.meta["objective"]):
        base = base_prior(ids)
        features = _circuit_features(records, ids, base, mask, rates)
        rows.append((features[mask], base[mask], y))
    if (rates / split.total_tokens > 1e-3).any():
        raise CircuitFitError("Circuit exceeds saturation or small-denominator threshold")
    return tuple(torch.cat(column) for column in zip(*rows, strict=True))


def _standardize(features):
    scale, mean = torch.std_mean(features, dim=0, correction=0)
    if (scale <= 1e-8 * mean.abs().clamp_min(1)).any():
        raise CircuitFitError("Degenerate calibrated circuit")
    return ((features - mean) / scale).clamp(-8, 8), mean, scale


def _independent_columns(design):
    # Reduce on the accelerator before pivoting. Only a K x K matrix crosses to the CPU.
    reduced = torch.linalg.qr(design, mode="r").R.cpu().numpy()
    _, r, idx = qr(reduced, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    rank = int(np.sum(diagonal > diagonal.max() * max(design.shape) * np.finfo(float).eps))
    return sorted(idx[:rank].tolist())


def _fit_extension(design, base, y):
    n, k = design.shape
    q = base.new_tensor(helmert(20).T)
    bound = 1 / (8 * k)
    bounds = ([(None, None)] * 19 + [(-bound, bound)]) * k

    def objective(params):
        weights = base.new_tensor(params).view(k, 20)
        logp = _extension(base, design, weights, q)
        loss = -logp.gather(1, y[:, None]).mean()
        error = logp.exp()
        error.scatter_add_(1, y[:, None], -torch.ones_like(error[:, :1]))
        contrast = (design.T @ error) @ q
        gain = design.T @ (error * (base - base.mean(-1, keepdim=True))).sum(-1, keepdim=True)
        grad = torch.cat((contrast, gain), 1).flatten() / n
        return float(loss) + _L2 * (params @ params) / 2, grad.cpu().numpy() + _L2 * params

    weights = _fit(objective, k * 20, bounds=bounds, gtol=1e-6, ftol=1e-12, error_type=CircuitFitError)
    gradient = objective(weights)[1]
    step = weights - gradient
    step[19::20] = step[19::20].clip(-bound, bound)
    if np.max(np.abs(step - weights)) > 1e-6:
        raise CircuitFitError("Compiled prior projected gradient did not converge")
    return base.new_tensor(weights).view(k, 20)


def fit_compiled_circuit_prior(
    base_prior, circuits, train_split, *, device="cpu", batch_tokens=32768, train_sha256=None
):
    """Refit all independent frozen predictors jointly using only train_split."""
    records = _compile_records(base_prior, circuits)
    features, base, y = _design(base_prior, records, train_split, device, batch_tokens)
    design, mean, scale = _standardize(features)
    keep = _independent_columns(design)
    weights = _fit_extension(design[:, keep], base, y)
    return CompiledCircuitPrior(
        base_prior,
        [records[i] for i in keep],
        mean[keep],
        scale[keep],
        weights,
        train_sha256 or _train_digest(train_split),
    )


def select_and_fit_compiled_circuit_portfolio(
    base_prior,
    candidate_circuits,
    train_fit_split,
    train_select_split,
    full_train_split,
    *,
    max_circuits=32,
    device="cpu",
    batch_tokens=32768,
    train_sha256=None,
):
    """Greedy out-of-sample BIC selection. Return None when no extension improves on the base."""
    if not 1 <= max_circuits <= 32:
        raise ValueError("Expected max_circuits in 1..32")
    if np.intersect1d(train_fit_split.cluster_ids, train_select_split.cluster_ids).size:
        raise ValueError("Fit and selection clusters must be disjoint")
    if not candidate_circuits:
        return None
    records = _compile_records(base_prior, candidate_circuits)
    features, base, y = _design(base_prior, records, train_fit_split, device, batch_tokens)
    design, mean, scale = _standardize(features)
    remaining = _independent_columns(design)
    selected = []
    test, offset, labels = _design(base_prior, records, train_select_split, device, batch_tokens)
    test = ((test - mean) / scale).clamp(-8, 8)
    n = full_train_split.total_tokens
    charge = 20 * math.log2(n) / (2 * n)
    q = offset.new_tensor(helmert(20).T)

    def loss(logp):
        return float(-logp.gather(1, labels[:, None]).mean() / LN2)

    best = loss(offset)
    while remaining and len(selected) < max_circuits:
        winner = None
        for i in remaining:
            cols = [*selected, i]
            weights = _fit_extension(design[:, cols], base, y)
            score = loss(_extension(offset, test[:, cols], weights, q)) + charge * len(cols)
            if score < best:
                best, winner = score, i
        if winner is None:
            break
        selected.append(winner)
        remaining.remove(winner)
    if not selected:
        return None
    return fit_compiled_circuit_prior(
        base_prior,
        [records[i] for i in selected],
        full_train_split,
        device=device,
        batch_tokens=batch_tokens,
        train_sha256=train_sha256,
    )


def save_symbolic_prior(path, prior):
    return save_frozen_base_prior(path, prior)


def _restore_prior(meta, arrays):
    kind = meta["kind"]
    if kind == _COMPILED:
        parent = _restore_prior(
            meta["base_meta"],
            {k.removeprefix("base_prior."): a for k, a in arrays.items() if k.startswith("base_prior.")},
        )
        records = _compile_records(parent, meta["circuits"])
        prior = CompiledCircuitPrior(
            parent,
            records,
            *(torch.from_numpy(arrays[key]) for key in ("mean", "scale", "weights")),
            meta["train_sha256"],
        )
        if prior.meta != meta or not np.array_equal(prior.Q.numpy(), arrays["Q"]):
            raise ValueError("Compiled prior metadata, basis or parent digest mismatch")
    elif kind in _OBJECTIVES:
        if meta["objective"] != _OBJECTIVES[kind] or meta["dsl_schema_sha256"] != dsl.dsl_schema_sha256():
            raise ValueError("Symbolic prior objective or schema mismatch")
        if set(arrays) != {"pi", "kappa", "phi", "coeff", "_meta_bytes"}:
            raise ValueError("Incomplete saturated prior")
        prior = SymbolicBasePrior(meta, **arrays)
        if (
            prior.pi.shape != (20,)
            or prior.kappa.ndim
            or prior.kappa <= 0
            or (prior.pi <= 0).any()
            or not torch.isclose(prior.pi.sum(), prior.pi.new_tensor(1.0))
            or not np.array_equal(prior.phi.numpy(), AA_PHYSICOCHEMICAL_5D)
            or prior.coeff.shape != (meta["n_free_params"] - 20,)
        ):
            raise ValueError("Invalid saturated prior buffers")
    elif kind in _FAMILIES and meta.get("objective", "ar") == "ar":
        return SymbolicBasePrior(meta, **arrays)
    else:
        raise ValueError("Unknown symbolic prior")
    packed = arrays["_meta_bytes"]
    if (
        packed.dtype != np.uint8
        or not np.array_equal(_metadata_bytes(prior).numpy(), packed)
        or set(arrays) != set(dict(prior.named_buffers()))
    ):
        raise ValueError("Invalid symbolic metadata seal")
    return prior


def load_symbolic_prior(path, expected_sha256=None):
    if not trainer.valid_receipt(path) or (expected_sha256 and expected_sha256 != sha256_file(path)):
        raise ValueError("Invalid symbolic prior checksum")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        arrays = {k: data[k] for k in data.files if k != "meta"}
    try:
        if any(not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Nonfinite symbolic prior")
        prior = _restore_prior(meta, arrays)
        ids = torch.arange(64)[None] % 20
        mlm = meta.get("objective") == "mlm_15"
        t = 31 if mlm else 48
        if mlm:
            ids[:, [3, t, 58]] = 21
        else:
            ids[:, 0] = 21
        probe = prior(ids)
        if (
            probe.shape != (*ids.shape, 20)
            or not probe.isfinite().all()
            or not torch.allclose(probe.exp().sum(-1), torch.ones_like(probe[..., 0]))
        ):
            raise ValueError("Invalid symbolic probabilities")
        if mlm:
            ids[:, t] = 9
            sites = slice(t, t + 1)
        else:
            ids[:, t + 1 :] = 4
            sites = slice(None, t + 1)
        if not torch.equal(probe[:, sites], prior(ids)[:, sites]):
            raise ValueError("Symbolic prior failed objective leakage probe")
    except (KeyError, TypeError, RuntimeError, IndexError) as exc:
        raise ValueError("Invalid symbolic prior") from exc
    return prior


def _fit(objective, n, *, initial=None, gtol=1e-5, ftol=2.22e-9, bounds=None, error_type=RuntimeError):
    x0 = np.zeros(n) if initial is None else np.asarray(initial, dtype=np.float64)
    fit = minimize(
        objective,
        x0,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 5000, "maxls": 40, "maxcor": 25, "ftol": ftol, "gtol": gtol},
    )
    if not fit.success:
        raise error_type(f"Symbolic fit failed: {fit.message}")
    return fit.x


def _batches(split, budget, objective):
    for plan in plan_batches(split, budget):
        for k in range(DISJOINT_PASSES) if objective == "mlm_15" else (None,):
            batch = make_batch(split, plan, objective, mask_pass=k)
            if batch.loss_indices.numel():
                yield plan, batch


def _data(split, budget, objective="ar"):
    for _, batch in _batches(split, budget, objective):
        mask = batch.valid_mask if objective == "ar" else batch.input_ids == 21
        yield batch.input_ids, mask, batch.targets[mask]


def _fit_kappa(train, pi, objective="ar"):
    terms = []
    for ids, mask, y in _data(train, 32768, objective):
        counts = (_prefix(ids) if objective == "ar" else _observed_counts(ids))[mask]
        count = counts.gather(1, y[:, None]).squeeze(1)
        terms.append(torch.stack((count, counts.sum(-1), pi[y])))
    count, pos, freq = torch.cat(terms, 1)

    def objective(x):
        k = math.exp(x[0])
        n, d = count + k * freq, pos + k
        return float((d.log() - n.log()).mean()) + _L2 * x[0] ** 2 / 2, np.array(
            [float((k / d - k * freq / n).mean()) + _L2 * x[0]]
        )

    return math.exp(_fit(objective, 1)[0])


def _objective(weights, blocks, phi, total, l2=_L2):
    """Differentiate the three factored feature families without expanding their design matrix."""
    w = phi.new_tensor(weights)
    value = phi.new_zeros(())
    gradient = torch.zeros_like(w)
    for features, base, y in blocks:
        x, p, bonus = (f.to(device=phi.device, dtype=phi.dtype) for f in features)
        base = base.to(device=phi.device, dtype=phi.dtype)
        y = y.to(device=phi.device)
        batch_features = (x, p, bonus)
        logp = (base + _scores(w, batch_features, phi)).log_softmax(-1)
        value -= logp.gather(1, y[:, None]).sum()
        error = logp.exp()
        error.scatter_add_(1, y[:, None], -torch.ones_like(logp[:, :1]))
        linear, pairs, scalar = gradient.split(_sizes(batch_features))
        if linear.numel():
            linear += (x.T @ error[:, :19]).flatten()
        if pairs.numel():
            pairs += ((p.T @ error) @ phi).flatten()
        if scalar.numel():
            scalar += bonus.flatten(0, 1).T @ error.flatten()
    return float(value / total) + l2 * (weights @ weights) / 2, (
        gradient / total
    ).cpu().numpy() + l2 * weights


def _backoff(train, pi):
    counts = _context_counts(train)[0].reshape(21, 21, 21, 20)
    base = pi
    free = 19
    for level in (counts.sum((1, 2)), counts.sum(2), counts):
        if level.ndim > 2:
            base = base[..., None, :]
        mass = level.sum(-1, keepdims=True)
        base = (level + 20 * base) / (mass + 20)
        free += 19 * np.count_nonzero(mass)
    return np.log(base.reshape(-1, 20)), int(free)


def fit_symbolic_prior(
    train_split, kind="distilled_biophysics", *, device="cpu", local_prior=None, kappa=None, train_sha256=None
):
    if kind not in _FAMILIES and kind not in _OBJECTIVES:
        raise ValueError("Unknown prior family")
    requested = kind
    objective = _OBJECTIVES.get(kind, "ar")
    if kind == _AR:
        kind = _SATURATED
    families = _FAMILIES[_SATURATED if kind == _MLM else kind]
    arrays = {}
    if kind in _LOCAL or kind == "unigram":
        frozen = (
            fit_unigram_prior(train_split)
            if kind == "unigram"
            else (local_prior if local_prior is not None else fit_local_biophysics_prior(train_split))
        )
        arrays = {k: v.cpu().numpy() for k, v in frozen.named_buffers()}
        if not families:
            meta = dict(frozen.meta)
            if train_sha256 is not None:
                meta["train_sha256"] = train_sha256
            return SymbolicBasePrior(meta, **arrays).to(device)
    train = train_split.to(device)
    pi = torch.bincount(train.tokens_flat.long(), minlength=20).double() + 0.5
    pi /= pi.sum()
    phi = pi.new_tensor(AA_PHYSICOCHEMICAL_5D)
    arrays["pi"] = pi.cpu().numpy()
    free = 415 if kind in _LOCAL else 19
    if kind == "fourgram_backoff":
        arrays["log_q_table"], free = _backoff(train_split, arrays["pi"])
    if "dm" in families:
        kappa = _fit_kappa(train, pi, objective) if kappa is None else kappa
        arrays["kappa"] = np.asarray(kappa)
        free += 1
        if kind in _LOCAL:
            free += 19
    if set(families) - {"dm"}:
        arrays["phi"] = phi.cpu().numpy()
        offset = SymbolicBasePrior(dict(kind=kind), **arrays).to(device)
        n = sum(_sizes(_features(torch.tensor([[21]], device=device), kind, pi)))

        def blocks(pool=train):
            for ids, mask, y in _data(pool, 32768, objective):
                if kind == _MLM:
                    idx = mask.flatten().nonzero().flatten()
                    yield _mlm_features(ids, pi, idx), offset(ids, loss_indices=idx), y
                else:
                    features = tuple(f[mask] for f in _features(ids, kind, pi))
                    yield features, offset(ids)[mask], y

        # Cache FP64 blocks when they fit in device memory. For very large pools,
        # warm-start from a GPU-resident FP64 prefix and polish to the exact full-pool optimum.
        budget = (
            int(torch.cuda.mem_get_info(device)[0] * 0.60) if train.device.type == "cuda" else _CPU_CACHE_BYTES
        )
        sample = _features(torch.tensor([[21]], device=device), kind, pi)
        bytes_per_tok = 8 * (22 + sum(f.numel() for f in sample))
        memory_fp64 = train.total_tokens * bytes_per_tok
        logging.getLogger(__name__).info(
            "%s fit uses %s FP64 blocks on %s (estimated %d bytes, budget %d bytes)",
            requested, "cached" if memory_fp64 < budget else "streaming", train.device.type, memory_fp64, budget,
        )
        if memory_fp64 < budget:
            cached = list(blocks())
            arrays["coeff"] = _fit(lambda w: _objective(w, cached, phi, train.total_tokens), n)
        else:
            initial = None
            if train.device.type == "cuda" and train.n_sequences > 4096:
                warm_n = max(
                    4096, min(train.n_sequences // 2, int(budget * 0.65 // max(1, bytes_per_tok * 256)))
                )
                warm = train.prefix(min(warm_n, train.n_sequences))
                warm_blocks = list(blocks(warm))
                initial = _fit(lambda w: _objective(w, warm_blocks, phi, warm.total_tokens), n, gtol=1e-4)
                del warm_blocks
            arrays["coeff"] = _fit(
                lambda w: _objective(w, blocks(), phi, train.total_tokens),
                n,
                initial=initial,
                gtol=5e-5,
            )
        free += n
    meta = dict(kind=requested, n_free_params=free, l2=_L2)
    if requested in _OBJECTIVES:
        meta.update(
            objective=objective,
            train_sha256=train_sha256 or _train_digest(train_split),
            dsl_schema_sha256=dsl.dsl_schema_sha256(),
        )
        return _seal_metadata(SymbolicBasePrior(meta, **arrays)).to(device)
    return SymbolicBasePrior(meta, **arrays).to(device)


@torch.no_grad()
def _evaluate(prior, split, device, batch_tokens, bidirectional):
    prior = prior.to(device)
    total = torch.zeros((), dtype=torch.double, device=device)
    for ids, mask, y in _data(split.to(device), batch_tokens):
        z = prior(ids).double()
        if bidirectional:
            # Each context excludes the target. Reverse within the true lengths.
            length = mask.sum(-1, keepdim=True)
            pos = torch.arange(ids.size(1), device=device)
            reverse_idx = (length - 1 - pos).clamp_min(0)
            labels = ids.new_full(ids.shape, 20)
            labels[mask] = y
            rev = labels.gather(1, reverse_idx).masked_fill(~mask, 20)
            shifted = F.pad(rev[:, :-1], (1, 0), value=21).masked_fill(~mask, 20)
            right = prior(shifted).gather(1, reverse_idx[..., None].expand_as(z))
            z = (z + right) / 2
        total += F.cross_entropy(z[mask], y, reduction="sum")
    return dict(L_bits=float(total / (split.total_tokens * LN2)), D=split.total_tokens)


def evaluate_symbolic_prior_ar(prior, split, *, device="cpu", batch_tokens=32768):
    if prior.meta.get("objective", "ar") != "ar":
        raise ValueError("AR evaluation requires an AR prior")
    return _evaluate(prior, split, device, batch_tokens, False)


@torch.no_grad()
def evaluate_symbolic_prior_sites(prior, split, *, device="cpu", batch_tokens=32768):
    """Return per-residue NLL in bits in the original flat sequence order."""
    prior = prior.to(device)
    split = split.to(device)
    losses = torch.full((split.total_tokens,), torch.nan, dtype=torch.double, device=device)
    for plan, batch in _batches(split, batch_tokens, prior.meta.get("objective", "ar")):
        idx = batch.loss_indices
        width = batch.input_ids.size(1)
        flat = split.offsets[plan.indices[idx // width]] + idx % width
        logp = prior(batch.input_ids, loss_indices=idx)
        y = batch.targets.flatten()[idx]
        losses[flat] = -logp.double().gather(1, y[:, None]).flatten() / LN2
    if not losses.numel() or not losses.isfinite().all():
        raise ValueError("Nonfinite or incomplete symbolic evaluation")
    return losses.cpu().numpy()


def evaluate_symbolic_prior_mlm_masked(prior, split, *, device="cpu", batch_tokens=32768):
    if prior.meta.get("objective") != "mlm_15":
        raise ValueError("Disjoint masked evaluation requires an MLM prior")
    sites = evaluate_symbolic_prior_sites(prior, split, device=device, batch_tokens=batch_tokens)
    return dict(L_bits=float(sites.mean()), D=len(sites))


def evaluate_symbolic_prior_mlm(prior, split, *, device="cpu", batch_tokens=32768):
    if prior.meta.get("objective") == "mlm_15":
        return evaluate_symbolic_prior_mlm_masked(prior, split, device=device, batch_tokens=batch_tokens)
    return _evaluate(prior, split, device, batch_tokens, True)


def score_symbolic_prior_megascale(
    prior,
    megascale_path,
    *,
    device="cpu",
    bootstrap_draws=2000,
    component_sensitivity=True,
    return_per_domain=False,
    domain_metadata=None,
):
    return score_panel(
        megascale_path,
        device,
        {"clean": prior.to(device)},
        bootstrap_draws=bootstrap_draws,
        mlm=prior.meta.get("objective") == "mlm_15",
        component_sensitivity=component_sensitivity,
        return_per_domain=return_per_domain,
        domain_metadata=domain_metadata,
    )


def fit_symbolic_distillation_ladder(
    train_split,
    eval_splits,
    *,
    megascale_path=None,
    neural_refs=None,
    device="cpu",
    artifact_path=None,
    progress=None,
):
    local = fit_local_biophysics_prior(train_split)
    rows = {}
    kappa = None
    for kind in _FAMILIES:
        if progress:
            progress(kind)
        prior = fit_symbolic_prior(train_split, kind, device=device, local_prior=local, kappa=kappa)
        if hasattr(prior, "kappa"):
            kappa = float(prior.kappa)
        k = prior.meta["n_free_params"]
        d = train_split.total_tokens
        row = dict(n_free_params=k, bic_bits=k * math.log2(d) / (2 * d), eval={})
        for name, split in eval_splits.items():
            ar = evaluate_symbolic_prior_ar(prior, split, device=device)["L_bits"]
            mlm = evaluate_symbolic_prior_mlm(prior, split, device=device)["L_bits"]
            scores = dict(L_bits=ar, L_mlm_bits=mlm)
            for rung, value in (neural_refs or {}).get(name, {}).items():
                suffix = str(int(rung[1:-1]))
                ref = ar if kind == "unigram" else rows["unigram"]["eval"][name]["L_bits"]
                scores["c_" + suffix] = (ref - ar) / (ref - value) if ref != value else None
                if "local_biophysics" in rows:
                    ref_local = rows["local_biophysics"]["eval"][name]["L_bits"]
                    scores["c_local_" + suffix] = (
                        (ref_local - ar) / (ref_local - value) if ref_local != value else None
                    )
                elif kind == "local_biophysics":
                    scores["c_local_" + suffix] = 0.0
                else:
                    scores["c_local_" + suffix] = None
            row["eval"][name] = scores
        if megascale_path:
            row["megascale"] = score_symbolic_prior_megascale(prior, megascale_path, device=device)
        if kind == "distilled_biophysics" and artifact_path:
            row["sha256"] = save_symbolic_prior(artifact_path, prior)
        rows[kind] = row
    return rows


def _pilot_split(split, seed):
    """Draw one whole calibration cluster per stratum of similar token mass."""
    _, groups = np.unique(split.cluster_ids, return_inverse=True)
    mass = np.bincount(groups, weights=split.lengths.cpu().numpy())
    if len(mass) < 2:
        raise ValueError("Train-only pilot requires at least two clusters")
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(mass)), mass))
    strata = np.array_split(order, max(1, round(len(mass) / 10)))
    chosen = np.isin(groups, [rng.choice(s) for s in strata])
    return split.subset(np.flatnonzero(~chosen)), split.subset(np.flatnonzero(chosen))


def train_residual_backbone(
    train_split,
    holdout_F_splits=None,
    *,
    rung,
    objective="ar",
    seed=0,
    base_prior=None,
    extra_holdout_F=None,
    device="cuda",
    early_stop=True,
    max_steps=None,
    save_path=None,
    train_sha256=None,
    selection_tier="F",
):
    """Select by cross-fitted F or by an internal, cluster-disjoint calibration pilot."""
    device = torch.device(device)

    def move(folds):
        return [s.to(device) for s in folds]

    if selection_tier == "T_pilot":
        train, pilot = move(_pilot_split(train_split, seed))
    elif selection_tier == "F":
        if (
            holdout_F_splits is None
            or len(holdout_F_splits) != 3
            or any(len(v) != 3 for v in (extra_holdout_F or {}).values())
        ):
            raise ValueError("Expected three holdout folds per track")
        train = train_split.to(device)
        bundle = DatasetBundle(
            train,
            train_eval_sets(train, 1024, seed),
            [],
            move(holdout_F_splits),
            np.unique(train.cluster_ids, return_counts=True)[1],
            {},
            {k: move(v) for k, v in (extra_holdout_F or {}).items()},
        )
    else:
        raise ValueError("Expected selection_tier F or T_pilot")
    cfg = dict(
        arch="dense_transformer", rung=rung, objective=objective, seed=seed, selection_tier=selection_tier
    )
    torch.manual_seed(seed)
    model = build_backbone(cfg["arch"], rung, objective).to(device)
    if base_prior is not None:
        model.set_base_prior(base_prior)
        cfg["base_prior_kind"] = base_prior.meta["kind"]
        cfg["prior_buffer_sha256"] = _prior_digest(base_prior)
    # The pilot changes data access, while the original pool still sets the
    # matched token budget and step schedule for the comparison.
    schedule = trainer.compute_adaptive_schedule(train_split.total_tokens, s_max=max_steps)
    total, budget = schedule["S_total"], schedule["B_tok"]
    micro = trainer._micro_batch_tokens(budget, 1, model.config.d_model)
    limit = trainer._micro_batch_tokens(budget, 1, model.config.d_model, device)
    peak, _ = compute_width_scaled_lr(model.config.d_model, lr_mult=schedule["lr_scale"])
    optimizer = build_infosd_optimizer(
        model,
        device=device,
        optimizer_name="muon",
        d_model=model.config.d_model,
        lr_mult=schedule["lr_scale"],
        weight_decay=0.01,
    )
    trajectory, snapshots = [], {}
    torch.manual_seed(seed)

    def groups():
        epoch = 0
        while True:
            yield from trainer._updates(train, budget, 1, seed + epoch, max_micro_tokens=micro)
            epoch += 1

    updates = groups()

    def evaluate(step, **opts):
        return trainer.evaluate_milestone_three_tier(
            model, bundle, step=step, batch_tokens=micro * trainer._batch_scale(device), **opts
        )

    for step in range(1, total + 1):
        group = next(updates)
        denominator = sum(plan.training_sites(objective) for plan in group)
        set_optimizer_lr(optimizer, peak * trainer.cosine_multiplier(step, total), peak_lr=peak)
        optimizer.zero_grad(set_to_none=True)
        for batch, _ in trainer._training_batches(
            train, group, objective, packed=device.type == "cuda", merge_limit=limit if limit > micro else 0
        ):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(batch.input_ids, targets=batch.targets, **batch.model_args())
                loss = loss * (len(batch.loss_indices) / denominator)
            loss.backward()
        optimizer.step()
        if step in schedule["milestones"]:
            if selection_tier == "T_pilot":
                model.eval()
                x, y, *offset = cache_split_logits(model, pilot, objective, batch_tokens=micro)
                base = offset[0] if offset else None
                fit = solve_temperature_calibration(x, y, base_offset=base)
                # Deployment uses a finite residual temperature. Rank that
                # exact arm even at the upper calibration bound.
                if fit["use_prior_only"]:
                    fit.update(score_at_frozen_temperature(x, y, fit["tau_star"], base))
                model.train()
                if not trajectory or fit["L_cal"] < trajectory[0]["L_cal"]:
                    trajectory = [dict(step=step, **fit)]
                    snapshots = {step: {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}}
                continue
            trajectory.append(evaluate(step, mask_passes=(0,)))
            trainer._retain_candidates(model, trajectory, snapshots, selection_tier="F")
            if early_stop and trainer._regime_stop(trajectory, total, selection_tier="F"):
                break
    if selection_tier == "T_pilot":
        winner = trajectory[0]
        step, tau = winner["step"], winner["tau_star"]
        metrics = dict(
            L_T_pilot=winner["L_raw"],
            L_T_pilot_cal=winner["L_cal"],
            pilot_sequences=pilot.n_sequences,
            pilot_sha256=_train_digest(pilot),
            train_sequences=train.n_sequences,
            tau_at_upper_bound=winner["tau_at_upper_bound"],
        )
    else:
        if objective == "mlm_15":
            winners = trainer.select_cross_fitted_trajectory_optimum(trajectory, selection_tier="F")[
                "selected_folds"
            ]
            trajectory = []
            for step in sorted({w["step"] for w in winners}):
                model.load_state_dict(snapshots[step])
                trajectory.append(evaluate(step))
        metrics = trainer.select_cross_fitted_trajectory_optimum(trajectory, selection_tier="F")
        step, tau = trainer._winning_snapshot(metrics, trajectory, "F")
        metrics.pop("selected_folds")
    if step is None:
        raise RuntimeError("No calibrated winning snapshot")
    model.load_state_dict(snapshots[step])
    if train_sha256 is None:
        train_sha256 = _train_digest(train_split)
        cfg["digest_source"] = "tokens_and_offsets"
    meta = dict(
        config=cfg,
        metrics=metrics,
        temperature=tau,
        selection_tier=selection_tier,
        winning_step=step,
        calibration_status="ok",
        train_sha256=train_sha256,
        train_unigram_logp=train_unigram_logp(train),
    )
    if save_path is not None:
        trainer._atomic_torch_save(Path(save_path), dict(model=model.state_dict(), **meta))
    return model.eval(), meta
