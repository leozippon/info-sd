"""Train-only frozen sequence priors and residual absorption experiments."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

from ..capacity_scaling import trainer
from ..capacity_scaling.backbones import build_backbone
from ..capacity_scaling.data import (
    DatasetBundle,
    LN2,
    make_batch,
    plan_batches,
    train_eval_sets,
    train_unigram_logp,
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


def _moments(lag, kind):
    t = lag.clamp_min(1)
    if kind == "composition":
        return torch.stack([(lag >= 1) * torch.exp(-t / tau) for tau in (8, 32, math.inf)])
    bands = []
    for lo, hi in ((4, 7), (8, 15), (16, 31), (32, 48)):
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


def _features(ids, kind, pi):
    """Factor logits into free AA contrasts, descriptor interactions and scalar bonuses."""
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
    """Causal log probabilities on shifted AR inputs. Buffers live in a separate sealed artifact."""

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
        kind = self.meta["kind"]
        families = _FAMILIES[kind]
        if kind in ("local_biophysics", "unigram"):
            return super().forward(input_ids, loss_indices=loss_indices)
        if input_ids.ndim != 2:
            raise ValueError("Expected shifted padded AR inputs")
        ids = input_ids.long()
        with torch.no_grad(), torch.autocast(ids.device.type, enabled=False):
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


def save_symbolic_prior(path, prior):
    return save_frozen_base_prior(path, prior)


def load_symbolic_prior(path, expected_sha256=None):
    if not trainer.valid_receipt(path) or (expected_sha256 and expected_sha256 != sha256_file(path)):
        raise ValueError("Invalid symbolic prior checksum")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        arrays = {k: data[k] for k in data.files if k != "meta"}
    if meta["kind"] not in _FAMILIES or any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Invalid symbolic prior")
    prior = SymbolicBasePrior(meta, **arrays)
    probe = prior(torch.tensor([[21, 1, 2, 3]]))
    if probe.shape != (1, 4, 20) or not torch.allclose(probe.exp().sum(-1), torch.ones_like(probe[..., 0])):
        raise ValueError("Invalid symbolic probabilities")
    return prior


def _fit(objective, n, *, initial=None, gtol=1e-5, ftol=2.22e-9):
    x0 = np.zeros(n) if initial is None else np.asarray(initial, dtype=np.float64)
    fit = minimize(
        objective,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 5000, "maxls": 40, "maxcor": 25, "ftol": ftol, "gtol": gtol},
    )
    if not fit.success:
        raise RuntimeError(f"Symbolic fit failed: {fit.message}")
    return fit.x


def _data(split, budget):
    for plan in plan_batches(split, budget):
        batch = make_batch(split, plan, "ar")
        yield batch.input_ids, batch.valid_mask, batch.targets[batch.valid_mask]


def _fit_kappa(train, pi):
    terms = []
    for ids, mask, y in _data(train, 32768):
        count = _prefix(ids)[mask].gather(1, y[:, None]).squeeze(1)
        terms.append(torch.stack((count, mask.nonzero()[:, 1], pi[y])))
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
    return float(value / total) + l2 * (weights @ weights) / 2, (gradient / total).cpu().numpy() + l2 * weights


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


def fit_symbolic_prior(train_split, kind="distilled_biophysics", *, device="cpu", local_prior=None, kappa=None):
    if kind not in _FAMILIES:
        raise ValueError("Unknown prior family")
    families = _FAMILIES[kind]
    arrays = {}
    if kind in _LOCAL or kind == "unigram":
        frozen = (
            fit_unigram_prior(train_split)
            if kind == "unigram"
            else (local_prior if local_prior is not None else fit_local_biophysics_prior(train_split))
        )
        arrays = {k: v.cpu().numpy() for k, v in frozen.named_buffers()}
        if not families:
            return SymbolicBasePrior(frozen.meta, **arrays).to(device)
    train = train_split.to(device)
    pi = torch.bincount(train.tokens_flat.long(), minlength=20).double() + 0.5
    pi /= pi.sum()
    phi = pi.new_tensor(AA_PHYSICOCHEMICAL_5D)
    arrays["pi"] = pi.cpu().numpy()
    free = 415 if kind in _LOCAL else 19
    if kind == "fourgram_backoff":
        arrays["log_q_table"], free = _backoff(train_split, arrays["pi"])
    if "dm" in families:
        kappa = _fit_kappa(train, pi) if kappa is None else kappa
        arrays["kappa"] = np.asarray(kappa)
        free += 1
        if kind in _LOCAL:
            free += 19
    if set(families) - {"dm"}:
        arrays["phi"] = phi.cpu().numpy()
        offset = SymbolicBasePrior(dict(kind=kind), **arrays).to(device)
        n = sum(_sizes(_features(torch.tensor([[21]], device=device), kind, pi)))

        def blocks():
            for ids, mask, y in _data(train, 32768):
                features = tuple(f[mask] for f in _features(ids, kind, pi))
                yield features, offset(ids)[mask], y

        # Cache FP64 blocks when they fit in device memory. For very large pools,
        # warm-start from a GPU-resident FP64 prefix and polish to the exact full-pool optimum.
        budget = int(torch.cuda.mem_get_info(device)[0] * 0.60) if train.device.type == "cuda" else 512 * 1024**2
        sample = _features(torch.tensor([[21]], device=device), kind, pi)
        bytes_per_tok = 8 * (22 + sum(f.numel() for f in sample))
        memory_fp64 = train.total_tokens * bytes_per_tok
        if memory_fp64 < budget:
            cached = list(blocks())
            arrays["coeff"] = _fit(lambda w: _objective(w, cached, phi, train.total_tokens), n)
        else:
            initial = None
            if train.device.type == "cuda" and train.n_sequences > 4096:
                warm_n = max(4096, min(train.n_sequences // 2, int(budget * 0.65 // max(1, bytes_per_tok * 256))))
                warm = train.prefix(min(warm_n, train.n_sequences))
                warm_blocks = [
                    (tuple(f[mask] for f in _features(ids, kind, pi)), offset(ids)[mask], y)
                    for ids, mask, y in _data(warm, 32768)
                ]
                initial = _fit(lambda w: _objective(w, warm_blocks, phi, warm.total_tokens), n, gtol=1e-4)
                del warm_blocks
            arrays["coeff"] = _fit(
                lambda w: _objective(w, blocks(), phi, train.total_tokens),
                n,
                initial=initial,
                gtol=5e-5,
            )
        free += n
    meta = dict(kind=kind, n_free_params=free, l2=_L2)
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
    return _evaluate(prior, split, device, batch_tokens, False)


def evaluate_symbolic_prior_mlm(prior, split, *, device="cpu", batch_tokens=32768):
    return _evaluate(prior, split, device, batch_tokens, True)


def score_symbolic_prior_megascale(prior, megascale_path, *, device="cpu", bootstrap_draws=2000):
    return score_panel(megascale_path, device, {"clean": prior.to(device)}, bootstrap_draws=bootstrap_draws)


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


def train_residual_backbone(
    train_split,
    holdout_F_splits,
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
):
    """Single-rank F selection, with the trainer's screened MLM winners and BF16 snapshots."""
    if len(holdout_F_splits) != 3 or any(len(v) != 3 for v in (extra_holdout_F or {}).values()):
        raise ValueError("Expected three holdout folds per track")
    device = torch.device(device)
    train = train_split.to(device)

    def move(folds):
        return [s.to(device) for s in folds]

    bundle = DatasetBundle(
        train,
        train_eval_sets(train, 1024, seed),
        [],
        move(holdout_F_splits),
        np.unique(train.cluster_ids, return_counts=True)[1],
        {},
        {k: move(v) for k, v in (extra_holdout_F or {}).items()},
    )
    cfg = dict(arch="dense_transformer", rung=rung, objective=objective, seed=seed, selection_tier="F")
    torch.manual_seed(seed)
    model = build_backbone(cfg["arch"], rung, objective).to(device)
    if base_prior is not None:
        model.set_base_prior(base_prior)
        cfg["base_prior_kind"] = base_prior.meta["kind"]
        cfg["prior_buffer_sha256"] = _prior_digest(base_prior)
    schedule = trainer.compute_adaptive_schedule(train.total_tokens, s_max=max_steps)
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
            trajectory.append(evaluate(step, mask_passes=(0,)))
            trainer._retain_candidates(model, trajectory, snapshots, selection_tier="F")
            if early_stop and trainer._regime_stop(trajectory, total, selection_tier="F"):
                break
    if objective == "mlm_15":
        winners = trainer.select_cross_fitted_trajectory_optimum(trajectory, selection_tier="F")["selected_folds"]
        trajectory = []
        for step in sorted({w["step"] for w in winners}):
            model.load_state_dict(snapshots[step])
            trajectory.append(evaluate(step))
    metrics = trainer.select_cross_fitted_trajectory_optimum(trajectory, selection_tier="F")
    step, tau = trainer._winning_snapshot(metrics, trajectory, "F")
    if step is None:
        raise RuntimeError("No calibrated winning snapshot")
    model.load_state_dict(snapshots[step])
    if train_sha256 is None:
        digest = hashlib.sha256(train.tokens_flat.cpu().numpy().tobytes())
        digest.update(train.offsets.cpu().numpy().tobytes())
        train_sha256 = digest.hexdigest()
        cfg["digest_source"] = "tokens_and_offsets"
    metrics.pop("selected_folds")
    meta = dict(
        config=cfg,
        metrics=metrics,
        temperature=tau,
        selection_tier="F",
        winning_step=step,
        calibration_status="ok",
        train_sha256=train_sha256,
        train_unigram_logp=train_unigram_logp(train),
    )
    if save_path is not None:
        trainer._atomic_torch_save(Path(save_path), dict(model=model.state_dict(), **meta))
    return model.eval(), meta
