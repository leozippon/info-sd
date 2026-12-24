"""Dense AA20 transformer measurements. Information contributions are in bits/res."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import gzip
import json
import math
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from ..capacity_scaling.backbones import Backbone, BackboneConfig, build_backbone
from ..capacity_scaling.data import (
    DISJOINT_PASSES,
    LN2,
    PAD_TOKEN_ID,
    SPECIAL_TOKEN_ID,
    SequenceSplit,
    make_batch,
    plan_batches,
)
from ..capacity_scaling.denovo_showdown import _rho
from ..core.amino_acids import AA20

_FINAL = set(
    "model config metrics temperature selection_tier winning_step calibration_status train_sha256 train_unigram_logp".split()
)


def _prior_digest(prior):
    h = hashlib.sha256()
    for name, tensor in sorted(prior.named_buffers()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_final_checkpoint(path, *, base_prior=None, device="cpu", allow_prior_override=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if set(state) != _FINAL:
        raise ValueError("Expected the nine-field final checkpoint")
    cfg = state["config"]
    if "n_layers" in cfg:
        model = Backbone(BackboneConfig(**cfg))
    else:
        model = build_backbone(cfg["arch"], cfg["rung"], cfg["objective"], **cfg.get("model", {}))
    has_prior = bool(cfg.get("base_prior_path") or cfg.get("base_prior_kind"))
    if has_prior:
        if (
            base_prior is None
            or cfg.get("base_prior_kind", base_prior.meta["kind"]) != base_prior.meta["kind"]
        ):
            raise ValueError("Checkpoint requires its matching frozen prior")
    elif base_prior is not None and not allow_prior_override:
        raise ValueError("Unconditioned checkpoint does not accept an external base prior")
    if cfg.get("prior_buffer_sha256") and _prior_digest(base_prior) != cfg["prior_buffer_sha256"]:
        raise ValueError("Frozen prior contents differ from the training prior")
    model.load_state_dict(state.pop("model"))
    model.to(device).eval()
    model.set_base_prior(base_prior)
    return model, state


def _device(model):
    return model.tok_emb.weight.device


def _batches(model, split, limit=None, budget=16384):
    if limit is not None:
        split = split.prefix(min(limit, split.n_sequences))
    if not split.total_tokens:
        raise ValueError("Empty evaluation split")
    split = split.to(_device(model))
    objective = model.config.objective
    for plan in plan_batches(split, budget):
        for mask in range(DISJOINT_PASSES) if objective == "mlm_15" else [None]:
            batch = make_batch(split, plan, objective, mask_pass=mask)
            if batch.loss_indices.numel():
                scored = torch.zeros_like(batch.valid_mask)
                scored.view(-1)[batch.loss_indices] = True
                yield batch.input_ids, scored, batch.targets[scored]


def _norm(x, layer, fp64, frozen=None):
    r = frozen
    if r is None:
        r = torch.rsqrt((x.double() if fp64 else x.float()).square().mean(-1, keepdim=True) + 1e-5)
    return x * r.to(x.dtype) * layer.weight.to(x.dtype), r.to(x.dtype)


def _linear(x, layer):
    return F.linear(x, layer.weight.to(x.dtype))


def _qkv(x, mix, fp64, frozen=None):
    q, k, v = _linear(x, mix.qkv).view(*x.shape[:-1], 3, -1, 64).unbind(-3)
    q, rq = _norm(q, mix.q_norm, fp64, frozen.rms_q if frozen else None)
    k, rk = _norm(k, mix.k_norm, fp64, frozen.rms_k if frozen else None)
    return q, k, v, rq, rk


def _freq(device, dtype):
    return 10000.0 ** (-torch.arange(0, 64, 2, device=device, dtype=dtype) / 64)


def _allowed(lag, valid, causal, band, residue_distance=False):
    allowed = valid[:, None, :] & ((lag >= 0) if causal else True)
    if band is None:
        return allowed.expand(-1, lag.size(0), -1)
    if band in ("bos", "drop_bos"):
        allowed[:, :, 0] = False
        return allowed
    if len(band) == 2:
        mode, (lo, hi) = "drop", band
    elif isinstance(band[0], str):
        mode, lo, hi = band
    else:
        lo, hi, mode = band
    if mode not in ("keep", "drop") or lo < 0 or (hi is not None and hi < lo):
        raise ValueError("Invalid lag band")
    if causal and residue_distance:
        lag = lag + 1
    inside = lag.abs() >= lo
    if hi is not None:
        inside &= lag.abs() <= hi
    selected = inside if mode == "keep" else ~inside
    if causal and residue_distance:
        selected[:, 0] = True  # BOS has no residue coordinate.
    return allowed & selected


def _head_bands(spec, cfg):
    by_layer = {}
    for key, value in spec.items():
        if isinstance(key, tuple) and len(key) == 2:
            layer, head = key
            value = {head: value}
        else:
            layer = key
        if layer not in range(cfg.n_layers) or not isinstance(value, dict):
            raise ValueError("Expected a layer and head mask")
        for head, band in value.items():
            if head not in range(cfg.d_model // 64) or head in by_layer.setdefault(layer, {}):
                raise ValueError("Invalid or duplicate head mask")
            by_layer[layer][head] = band
    return by_layer


def _random_removal(weights, removed, eligible, seed):
    """Remove exactly the same attention mass in random order, splitting the last key."""
    gen = torch.Generator(device=weights.device).manual_seed(seed)
    order = (
        torch.rand((1, *weights.shape[1:]), device=weights.device, generator=gen)
        .argsort(-1)
        .expand_as(weights)
    )
    w = (weights * eligible).gather(-1, order)
    mass = (weights * removed).sum(-1, keepdim=True)
    taken = torch.minimum(w, (mass - (w.cumsum(-1) - w)).clamp_min(0))
    kept = (weights - torch.zeros_like(weights).scatter_(-1, order, taken)).clamp_min(0)
    return kept / kept.sum(-1, keepdim=True).clamp_min(1e-15)


def _attention(
    model,
    x,
    mix,
    valid,
    fp64,
    planes,
    uniform,
    band,
    heads,
    *,
    alphabet_qk=None,
    residue_distance=False,
    frozen=None,
    random_seed=None,
    observed=None,
):
    if alphabet_qk is None:
        q, k, v, rq, rk = _qkv(x, mix, fp64, frozen)
    else:
        q, k = alphabet_qk
    if planes is not None:
        indices = list(planes)
        if any(f not in range(32) for f in indices):
            raise ValueError("RoPE plane outside 0..31")
        keep = x.new_ones(32)
        keep[indices] = 0
        q, k = q * keep.repeat(2), k * keep.repeat(2)
    length = x.size(1)
    pos = torch.arange(length, device=x.device)
    if fp64:
        phase = pos[:, None, None] * _freq(x.device, x.dtype)
        cos, sin = phase.cos(), phase.sin()
    else:
        if length > model.rope_cos.size(0):
            model._set_rope(length, x.device)
        cos, sin = model.rope_cos[:length, None], model.rope_sin[:length, None]

    def rotate(t):
        a, b = t.chunk(2, -1)
        return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(x.dtype).transpose(1, 2)

    qr, kr = rotate(q), rotate(k)
    lag = pos[:, None] - pos

    def allowed(spec):
        return _allowed(lag, valid, mix.causal, spec, residue_distance)

    if isinstance(band, dict):
        mask = torch.stack([allowed(band.get(h)) for h in range(qr.size(1))], 1)
    else:
        mask = allowed(band)[:, None]
    if residue_distance and not mix.causal and observed is not None and band is not None:
        mask = mask | (valid & ~observed)[:, None, None, :]
    if random_seed is not None:
        full = allowed(None)[:, None]
        removed, mask = full & ~mask, full
    logits = qr @ kr.transpose(-1, -2) / 8
    if uniform:
        logits = torch.zeros_like(logits)
    logits = logits.masked_fill(~mask, -torch.inf)
    # When an intervention removes every key, the entire attention write vanishes.
    weights = logits.masked_fill(~mask.any(-1, keepdim=True), 0).softmax(-1) * mask * valid[:, None, :, None]
    if random_seed is not None:
        eligible = mask.clone()
        if mix.causal:
            eligible[..., 0] = False
        elif observed is not None:
            eligible = eligible & observed[:, None, None, :] & (lag != 0)
        weights = _random_removal(weights, removed, eligible, random_seed)
    if alphabet_qk is not None:
        return weights
    if uniform or band is not None or fp64:
        y = weights @ v.transpose(1, 2)
    else:
        bias = None if mix.causal else (~valid[:, None, None, :]).to(x.dtype) * -1e4
        y = F.scaled_dot_product_attention(qr, kr, v.transpose(1, 2), attn_mask=bias, is_causal=mix.causal)
        y = y * valid[:, None, :, None]
    if heads:
        y[:, list(heads)] = 0
    raw = y.transpose(1, 2).reshape_as(x)
    return SimpleNamespace(
        rms_q=rq,
        rms_k=rk,
        q_pre_rope=q,
        k_pre_rope=k,
        v=v,
        head_values=y,
        attn_weights=weights,
        attn_logits=logits,
        attn_out=_linear(raw, mix.out_proj),
    )


def _base(model, ids, x):
    return torch.zeros_like(x) if model.base_prior is None else model.base_prior(ids)


@torch.no_grad()
def instrumented_forward(
    model,
    input_ids,
    *,
    valid_mask=None,
    fp64_rms=False,
    rope_zero_planes=None,
    uniform_attn_layers=None,
    lag_band_mask=None,
    residue_distance=False,
    mass_matched_seed=None,
    frozen_rms=None,
    stop_at_layer=None,
    base_offset=None,
    neuron_ablate=None,
    head_ablate=None,
    neuron_replace=None,
    head_replace=None,
):
    """Trace padded inference. Layer-indexed interventions use zero-based indices."""
    cfg = model.config
    if (
        cfg.arch != "dense_transformer"
        or cfg.vocab_size != 20
        or cfg.use_input_3di
        or cfg.prior_vocab_size
        or (model.training and cfg.dropout)
    ):
        raise ValueError("Expected a dense AA20 sequence backbone in inference mode")
    valid = input_ids != PAD_TOKEN_ID if valid_mask is None else valid_mask
    x = model.tok_emb(input_ids) * valid[..., None]
    if fp64_rms:
        x = x.double()
    cache = SimpleNamespace(x_emb=x, layers=[])
    masks = _head_bands(lag_band_mask, cfg) if isinstance(lag_band_mask, dict) else None
    for i, block in enumerate(model.layers):
        frozen = frozen_rms.layers[i] if frozen_rms else None
        mix_in, r = _norm(x, block.mix_norm, fp64_rms, frozen.rms_mix if frozen else None)
        planes = rope_zero_planes.get(i) if isinstance(rope_zero_planes, dict) else rope_zero_planes
        c = _attention(
            model,
            mix_in,
            block.mixer,
            valid,
            fp64_rms,
            planes,
            i in (uniform_attn_layers or ()),
            lag_band_mask if masks is None else masks.get(i),
            (head_ablate or {}).get(i),
            residue_distance=residue_distance,
            frozen=frozen,
            random_seed=None if mass_matched_seed is None else mass_matched_seed + i,
            observed=input_ids < 20,
        )
        if head_replace and i in head_replace:
            for h, replacement in head_replace[i].items():
                c.head_values[:, h] = replacement
            c.attn_out = _linear(c.head_values.transpose(1, 2).reshape_as(x), block.mixer.out_proj)
        c.x_in, c.rms_mix = x, r
        c.x_mid = (x + c.attn_out) * valid[..., None]
        c.ff_in, c.rms_ff = _norm(c.x_mid, block.ff_norm, fp64_rms, frozen.rms_ff if frozen else None)
        c.gate, c.up = _linear(c.ff_in, block.ff.w_gate_up).chunk(2, -1)
        c.act = F.silu(c.gate) * c.up
        if neuron_ablate and i in neuron_ablate:
            c.act[..., neuron_ablate[i]] = 0
        for n, replacement in (neuron_replace or {}).get(i, {}).items():
            c.act[..., n] = replacement
        c.ff_out = _linear(c.act, block.ff.w_down)
        c.x_out = x = (c.x_mid + c.ff_out) * valid[..., None]
        cache.layers.append(c)
        if i == stop_at_layer:
            return cache
    cache.x_final = x
    h, cache.rms_final = _norm(x, model.norm, fp64_rms, frozen_rms.rms_final if frozen_rms else None)
    cache.logits_nn = _linear(h, model.lm_head)
    cache.base_offset = _base(model, input_ids, cache.logits_nn) if base_offset is None else base_offset
    cache.logits = cache.logits_nn + cache.base_offset
    return cache


@torch.no_grad()
def instrumented_earlier_layer_gain_ablation(
    model, split, layer, neuron_indices, *, temperature=1.0, max_seqs=128
):
    """Zero one write at a time, holding all downstream normalization scales at clean values."""
    indices = list(neuron_indices)
    if (
        layer not in range(len(model.layers) - 1)
        or not indices
        or any(n not in range(model.config.d_ff) for n in indices)
        or not 0 < temperature < math.inf
    ):
        raise ValueError("Expected earlier-layer neurons and a positive temperature")
    totals = torch.zeros(2, len(indices), device=_device(model), dtype=torch.double)
    count = 0
    for ids, mask, y in _batches(model, split, max_seqs):

        def loss(trace):
            return _loss(trace.base_offset[mask] + trace.logits_nn[mask] / temperature, y).sum()

        clean = instrumented_forward(model, ids, fp64_rms=True)
        baseline = loss(clean)
        count += len(y)
        for j, n in enumerate(indices):
            for arm, frozen in enumerate((None, clean)):
                changed = instrumented_forward(
                    model, ids, fp64_rms=True, neuron_ablate={layer: [n]}, frozen_rms=frozen
                )
                totals[arm, j] += loss(changed) - baseline
    total, fixed = totals / count
    return dict(dL_total=total, dL_frozen_rms=fixed, dL_downstream_rms_mediated=total - fixed)


def _center(x):
    return x - x.mean(-1, keepdim=True)


def _readout(model):
    w = model.lm_head.weight.double()
    return (w - w.mean(0)) * model.norm.weight.double()


@dataclass
class RopeKernel:
    C: torch.Tensor
    D: torch.Tensor
    theta: torch.Tensor
    v_write: torch.Tensor
    O_bc: torch.Tensor

    def score_table(self, lags):
        """Return [head, lag, query, key] for signed query-minus-key lags."""
        angle = torch.as_tensor(lags, device=self.theta.device).reshape(-1, 1) * self.theta
        return (
            torch.einsum("habf,lf->hlab", self.C, angle.cos()) / 8
            + torch.einsum("habf,lf->hlab", self.D, angle.sin()) / 8
        )

    @property
    def gain_bound(self):
        return torch.hypot(self.C, self.D).sum(-1) / 8

    @property
    def amp_by_freq(self):
        return torch.hypot(self.C, self.D).mean((1, 2)) / 8

    def match_excess(self, lags):
        return _center(self.score_table(lags)[..., :20, :20]).diagonal(dim1=-2, dim2=-1)

    @property
    def copy_diag_excess(self):
        return self.O_bc[:, :20].diagonal(dim1=-2, dim2=-1)

    @property
    def ov_singular_values(self):
        return torch.linalg.svdvals(self.O_bc)


def _alphabet(model, fp64):
    ids = torch.arange(22, device=_device(model))
    x = model.tok_emb(ids[ids != PAD_TOKEN_ID])
    if fp64:
        x = x.double()
    block = model.layers[0]
    q, k, v, _, _ = _qkv(_norm(x, block.mix_norm, fp64)[0], block.mixer, fp64)
    out = block.mixer.out_proj.weight.to(x.dtype).reshape(x.size(1), -1, 64)
    return x, q.transpose(0, 1), k.transpose(0, 1), torch.einsum("bhi,dhi->hbd", v, out)


@torch.no_grad()
def extract_layer0_rope_kernel(model):
    x, q, k, w = _alphabet(model, True)
    a, b = q[:, :, None].chunk(2, -1)
    c, d = k[:, None].chunk(2, -1)
    return RopeKernel(a * c + b * d, a * d - b * c, _freq(x.device, x.dtype), w, w @ _readout(model).T)


def _finish(model, y, fp64):
    block = model.layers[0]
    gate, up = _linear(_norm(y, block.ff_norm, fp64)[0], block.ff.w_gate_up).chunk(2, -1)
    x = y + _linear(F.silu(gate) * up, block.ff.w_down)
    return _linear(_norm(x, model.norm, fp64)[0], model.lm_head)


@torch.no_grad()
def reduced_single_layer_forward(model, input_ids, *, valid_mask=None, fp64_rms=False):
    if len(model.layers) != 1 or model.config.d_model != 64:
        raise ValueError("Reduction requires one layer and one head")
    valid = input_ids != 20 if valid_mask is None else valid_mask
    ids = input_ids.clamp_max(20)
    x, q, k, writes = _alphabet(model, fp64_rms)
    block = model.layers[0]
    tables = (q[0, ids, None, :], k[0, ids, None, :])
    attn = _attention(
        model, x[ids], block.mixer, valid, fp64_rms, None, False, None, None, alphabet_qk=tables
    )
    pi = attn[:, 0] @ F.one_hot(ids, 21).to(x.dtype)
    logits = _finish(model, (x[ids] + pi @ writes[0]) * valid[..., None], fp64_rms)
    return logits + _base(model, input_ids, logits), pi


def _loss(z, y):
    return -z.double().log_softmax(-1).gather(-1, y[..., None]).squeeze(-1) / LN2


def compute_p0056k_taylor_ladder(model, split, *, temperature=1.0, max_seqs=256, batch_tokens=16384):
    rows = []
    for ids, mask, y in _batches(model, split, max_seqs, batch_tokens):
        z, p = reduced_single_layer_forward(model, ids)
        rows.append((ids[mask].clamp_max(20), p[mask].double(), y, _base(model, ids, z)[mask], z[mask]))
    a, p, y, base, z = (torch.cat(t) for t in zip(*rows, strict=True))
    bar = p.new_zeros(21, 21).index_add_(0, a, p) / a.bincount(minlength=21).clamp_min(1)[:, None]
    x, _, _, w = _alphabet(model, True)

    def read(e, hist):
        return _finish(model, e + hist @ w[0], True)

    with torch.enable_grad():
        jac = torch.func.vmap(torch.func.jacrev(read, argnums=1))(x, bar).detach()
    zero = read(x, bar).detach()[a]
    one = zero + torch.einsum("nab,nb->na", jac[a], p - bar[a])
    losses = [float(_loss(base + t / temperature, y).mean()) for t in (0, zero, one, z - base)]
    gain = losses[0] - losses[-1]
    return dict(
        zip(("L_base", "L_order0", "L_order1", "L_full"), losses, strict=True),
        shares={
            k: (s - t) / gain if gain else None
            for k, s, t in zip(("order0", "order1", "nonlinear"), losses[:-1], losses[1:], strict=True)
        },
    )


@lru_cache
def _quad(n):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return (nodes + 1) / 2, weights / 2


def gauss_legendre_bit_root(logits_nn, targets, *, temperature=1.0, base_offset=None, n_quad=16):
    """Integrate d log2(p_y)/d logits_nn along the straight residual path."""
    if not 0 < temperature < math.inf:
        raise ValueError("Invalid temperature")
    z = logits_nn.double()
    b = torch.zeros_like(z) if base_offset is None else torch.broadcast_to(base_offset.double(), z.shape)
    u, w = (z.new_tensor(a) for a in _quad(n_quad))
    point = z.unsqueeze(-2) * (u[:, None] / temperature) + b.unsqueeze(-2)
    prob = (point.softmax(-1) * w[:, None]).sum(-2)
    d = (F.one_hot(targets.long(), z.size(-1)) - prob) / (temperature * LN2)
    # A finite quadrature is approximate. Enforce its known endpoint integral
    # by the minimum-norm correction orthogonal to the softmax gauge.
    residual = _loss(b, targets) - _loss(b + z / temperature, targets) - (d * z).sum(-1)
    direction = _center(z)
    return d + direction * (residual / direction.square().sum(-1).clamp_min(1e-30))[..., None]


def _quadrant(g, u):
    return (g < 0).long() * 2 + (u < 0).long()


def _quad_sum(values, q):
    return values.new_zeros(4, values.size(-1)).scatter_add_(0, q, values).T


@torch.no_grad()
def bit_rooted_relp_attribution(
    model, split, *, temperature=1.0, max_seqs=None, batch_tokens=16384, fp64_rms=True
):
    """Frozen-routing RelP with equal SwiGLU shares. Only complete residual cuts telescope."""
    cfg = model.config
    layers, heads, width = cfg.n_layers, cfg.d_model // 64, cfg.d_ff

    def zeros(*shape):
        return torch.zeros(*shape, dtype=torch.double, device=_device(model))

    cuts = zeros(layers + 1)
    mid = zeros(layers)
    head = zeros(2, layers, heads)
    neurons = zeros(2, layers, width, 4)
    act_sum = zeros(layers, width)
    emb, base, cal = zeros(3).unbind()
    count = 0
    for ids, mask, y in _batches(model, split, max_seqs, batch_tokens):
        cache = instrumented_forward(model, ids, fp64_rms=fp64_rms)
        z, b = cache.logits_nn[mask].double(), cache.base_offset[mask].double()
        count += len(y)
        base.add_(_loss(b, y).sum())
        cal.add_(_loss(b + z / temperature, y).sum())
        d = gauss_legendre_bit_root(z, y, temperature=temperature, base_offset=b)
        direct = zeros(*ids.shape, cfg.d_model)
        direct[mask] = (
            (d @ model.lm_head.weight.double()) * model.norm.weight.double() * cache.rms_final[mask].double()
        )
        emb.add_((direct * cache.x_emb).sum())
        r = direct
        cuts[-1] += (r * cache.x_final).sum()
        for i in reversed(range(layers)):
            c, block = cache.layers[i], model.layers[i]
            ff, mix = block.ff, block.mixer
            g, u = c.gate.double(), c.up.double()
            act_sum[i] += c.act[mask].double().sum(0)
            q = _quadrant(g, u).flatten(0, 1)
            down = ff.w_down.weight.double()
            for j, read in enumerate((direct, r)):
                ra = read @ down
                neurons[j, i] += _quad_sum((ra * c.act).flatten(0, 1), q)
            half = 0.5 * g.sigmoid() * ra
            ff_r = torch.cat((half * u, half * g), -1) @ ff.w_gate_up.weight.double()
            r = r + ff_r * block.ff_norm.weight.double() * c.rms_ff
            mid[i] += (r * c.x_mid).sum()
            for j, read in enumerate((direct, r)):
                ry = (read @ mix.out_proj.weight.double()).view(*ids.shape, heads, 64).transpose(1, 2)
                head[j, i] += (ry * c.head_values).sum((0, 2, 3))
            rv = (c.attn_weights.double().transpose(-1, -2) @ ry).transpose(1, 2).reshape_as(r)
            r = r + (rv @ mix.qkv.weight.double().chunk(3)[2]) * block.mix_norm.weight.double() * c.rms_mix
            cuts[i] += (r * c.x_in).sum()
    sign = torch.where(act_sum < 0, -1.0, 1.0)
    neurons = torch.where(sign[None, ..., None] < 0, neurons[..., [1, 0, 3, 2]], neurons)
    gain = float((base - cal) / count)
    head /= count
    neurons /= count
    cuts /= count
    mid /= count
    totals = dict(
        output_direct_cut=float(emb / count + head[0].sum() + neurons[0].sum()),
        input_emb_cut=float(cuts[0]),
        **{f"mid_{i}": float(v) for i, v in enumerate(mid)},
        **{f"layer_{i}": float(v) for i, v in enumerate(cuts[1:])},
    )
    errors = {key: abs(v - gain) for key, v in totals.items()}
    return dict(
        L_base=float(base / count),
        L_cal=float(cal / count),
        total_bit_gain=gain,
        max_conservation_error=max(errors.values()),
        conservation_errors_by_cut=errors,
        output_direct_cut=totals["output_direct_cut"],
        input_emb_cut=totals["input_emb_cut"],
        per_layer_cuts=cuts[1:],
        post_attention_cuts=mid,
        emb_direct_bits=float(emb / count),
        head_direct_bits=head[0],
        head_relp_bits=head[1],
        neuron_direct_bits=neurons[0].sum(-1),
        neuron_relp_bits=neurons[1].sum(-1),
        neuron_quadrant_direct_bits=neurons[0],
        neuron_quadrant_relp_bits=neurons[1],
    )


@torch.no_grad()
def analyze_rope_harmonics_and_ablations(model, split, *, temperature=1.0, max_seqs=128, max_lag=64):
    """DFT of mean attention mass per scored site, averaged over heads and layers."""

    def profile(**options):
        acc = torch.zeros(32 + max_lag, device=_device(model), dtype=torch.double)
        loss, counts, bos, entropy, hist = acc.split([1, 10, 10, 10, max_lag + 1])
        for ids, mask, y in _batches(model, split, max_seqs):
            c = instrumented_forward(model, ids, **options)
            loss += _loss(c.base_offset[mask] + c.logits_nn[mask] / temperature, y).sum()
            pos = torch.arange(ids.size(1), device=ids.device)
            dec = (pos * 10 // (ids != 20).sum(1, keepdim=True))[mask]
            counts.scatter_add_(0, dec, torch.ones_like(dec, dtype=torch.double))
            lag = (pos[:, None] - pos).abs().clamp_max(max_lag + 1)
            for layer in c.layers:
                a = layer.attn_weights.double()
                mass = a.mean(1) / len(c.layers)
                bos.scatter_add_(0, dec, mass[:, :, 0][mask])
                entropy.scatter_add_(
                    0, dec, (-torch.special.xlogy(a, a).sum(-1).mean(1)[mask] / (LN2 * len(c.layers)))
                )
                summed = (mass * mask[..., None]).sum(0)
                hist += acc.new_zeros(max_lag + 2).scatter_add_(0, lag.flatten(), summed.flatten())[:-1]
        n = counts.sum()
        values = (hist / n).cpu().numpy()
        power = {
            str(deg): float(abs(values @ np.exp(-1j * np.deg2rad(deg) * np.arange(len(values)))) ** 2)
            for deg in (100, 115, 172, 180)
        }
        return dict(
            L_bits=float(loss / n),
            attention_profile=values,
            dft_power=power,
            bos_by_decile=bos / counts.clamp_min(1),
            entropy_by_decile=entropy / counts.clamp_min(1),
            counts_by_decile=counts,
        )

    clean = profile()
    variants = {
        name: dict(rope_zero_planes=planes)
        for name, planes in {
            "f0": [0],
            "f1": [1],
            "f0_f1": [0, 1],
            "f0_to_7": range(8),
            "f8_to_15": range(8, 16),
            "f16_to_31": range(16, 32),
        }.items()
    }
    variants.update(
        {
            name: dict(lag_band_mask=band)
            for name, band in {
                "drop_0_to_2": (0, 2),
                "drop_3_to_7": (3, 7),
                "drop_8_to_31": (8, 31),
                "drop_32_plus": (32, None),
                "drop_bos": "bos",
            }.items()
        }
    )
    variants["uniform_attn"] = dict(uniform_attn_layers=range(len(model.layers)))
    clean["ablations"] = {}
    for name, opts in variants.items():
        row = profile(**opts)
        changes = {
            deg: row["dft_power"][deg] / p - 1 if p else None
            for deg, p in clean["dft_power"].items()
            if deg in ("100", "180")
        }
        clean["ablations"][name] = dict(
            delta_L_bits=row["L_bits"] - clean["L_bits"], fractional_power_change=changes
        )
    return clean


def _pursuit(w, readout):
    """Nonnegative matching pursuit with a unit dictionary and residual energy scores."""
    basis = F.normalize(readout)
    residual = w.clone()
    scores = []
    choices = []
    for step in range(1, 9):
        value, index = (residual @ basis.T).max(-1)
        residual -= value.clamp_min(0)[..., None] * basis[index]
        choices.append(index)
        if step in (1, 2, 4, 8):
            scores.append(1 - residual.square().sum(-1))
    return torch.stack(scores, -1), torch.stack(choices, -1)


def _cached_ablation(model, c, mask, y, tau, q):
    """One loss evaluation per token and neuron suffices for all four disjoint quadrants."""
    x = c.x_final[mask].double()
    a = c.layers[-1].act[mask].double()
    w = model.layers[-1].ff.w_down.weight.double().T
    read = model.lm_head.weight.double() * model.norm.weight.double()
    base = c.base_offset[mask].double()
    r = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
    z = x @ read.T
    clean = _loss(base + r * z / tau, y)
    pieces = []
    for subset in torch.arange(len(w), device=x.device).split(32):
        amp = a[:, subset]
        new = z[:, None, :] - amp[..., None] * (w[subset] @ read.T)
        sq = x.square().sum(-1, keepdim=True) + amp * (
            amp * w[subset].square().sum(-1) - 2 * (x @ w[subset].T)
        )
        # Recompute the norm without materializing [tokens, neurons, residual width].
        changed = torch.rsqrt(sq.clamp_min(0) / x.size(-1) + 1e-5)
        diffs = []
        for scale in (changed, r):
            dz = (new * scale[..., None] - z[:, None, :] * r[:, None, :]) / tau
            loss = _loss((base + r * z / tau)[:, None, :] + dz, y[:, None].expand_as(amp))
            diffs.append(_quad_sum(loss - clean[:, None], q[:, subset]))
        pieces.append(torch.stack(diffs))
    return torch.cat(pieces, 1)


@torch.no_grad()
def dissect_swiglu_neurons(
    model, split, *, temperature=1.0, max_seqs=256, batch_tokens=16384, seed=0, relp=None
):
    cfg = model.config
    read = _readout(model)
    w = torch.stack([b.ff.w_down.weight.T.double() for b in model.layers])
    norm = w.norm(dim=-1)
    stats = w.new_zeros(3, cfg.n_layers, cfg.d_ff, 4)
    ff_sum = w.new_zeros(cfg.n_layers, cfg.d_model)
    ablation = w.new_zeros(2, cfg.d_ff, 4)
    comp = w.new_zeros(2, 20)
    cross = w.new_zeros(cfg.n_layers, cfg.d_ff, 20)
    count = 0
    for ids, mask, y in _batches(model, split, max_seqs, batch_tokens):
        c = instrumented_forward(model, ids)
        prefix = F.one_hot(ids.clamp_max(20), 21)[..., :20].double().cumsum(1)[mask]
        frac = prefix / prefix.sum(-1, keepdim=True).clamp_min(1)
        comp[0] += frac.sum(0)
        comp[1] += frac.square().sum(0)
        count += len(y)
        for i, layer in enumerate(c.layers):
            ff_sum[i] += layer.ff_in[mask].sum(0)
            q = _quadrant(layer.gate[mask], layer.up[mask])
            act = layer.act[mask] * norm[i]
            cross[i] += act.T @ frac
            for total, values in zip(stats, (torch.ones_like(act), act, act.square()), strict=True):
                total[i] += _quad_sum(values, q)
        ablation += _cached_ablation(model, c, mask, y, temperature, q)
    mean_act = stats[1].sum(-1)
    cov = cross - mean_act[..., None] * comp[0] / count
    var = (stats[2].sum(-1) - mean_act.square() / count)[..., None] * (comp[1] - comp[0].square() / count)
    composition = (cov.abs() / var.clamp_min(1e-24).sqrt()).amax(-1)
    fallback = w.gather(-1, w.abs().argmax(-1, keepdim=True)).squeeze(-1)
    sign = torch.where(torch.where(mean_act == 0, fallback, mean_act) < 0, -1.0, 1.0)
    unit = F.normalize(w, dim=-1) * sign[..., None]

    # Flipping the up row interchanges the two up signs within each gate sign.
    def canonical(v, s):
        return torch.where(s[..., None] < 0, v[..., [1, 0, 3, 2]], v)

    freq, first, second = canonical(stats, sign)
    gate, up = torch.stack([b.ff.w_gate_up.weight.double() for b in model.layers]).chunk(2, 1)
    mean = ff_sum[:, None] / count
    beta = (up * mean).sum(-1) * sign * norm
    theta = -(gate * mean).sum(-1)
    _, s, vh = torch.linalg.svd(read, full_matrices=False)
    basis = vh[s > s.max() * max(read.shape) * torch.finfo(s.dtype).eps]
    dark = (1 - (unit @ basis.T).square().sum(-1)).clamp(0, 1)
    gen = torch.Generator(device=w.device).manual_seed(seed)
    controls = F.normalize(torch.randn(w.shape, device=w.device, dtype=w.dtype, generator=gen), dim=-1)
    share, lens = _pursuit(unit, read)
    control, _ = _pursuit(controls, read)
    total, direct = canonical(ablation / count, sign[-1])
    if relp is None:
        relp = bit_rooted_relp_attribution(
            model, split, temperature=temperature, max_seqs=max_seqs, batch_tokens=batch_tokens
        )
    corr = _rho(relp["neuron_relp_bits"][-1].cpu().numpy(), total.sum(-1).cpu().numpy())
    return dict(
        composition_correlation=composition,
        write=unit,
        up_scale=sign * norm,
        theta=theta,
        beta=beta,
        dark_space_frac=dark,
        dark_dim=w.size(-1) - len(basis),
        prevalence=freq / count,
        mean_activation=first * sign[..., None] / freq.clamp_min(1),
        rms_write=(second / freq.clamp_min(1)).sqrt(),
        double_negative_leak_share=second[..., 3] / second.sum(-1).clamp_min(1e-30),
        j_lens=lens,
        j_share=share,
        j_control=control,
        j_k=[1, 2, 4, 8],
        dL_total=total.sum(-1),
        dL_direct=direct.sum(-1),
        dL_gain=(total - direct).sum(-1),
        quadrant_dL_total=total,
        quadrant_dL_direct=direct,
        quadrant_dL_gain=total - direct,
        spearman_relp_ablation=corr,
    )


@torch.no_grad()
def _evaluate(model, split, temperature, max_seqs, batch_tokens=16384, **opts):
    values = []
    for ids, mask, y in _batches(model, split, max_seqs, batch_tokens):
        if opts:
            c = instrumented_forward(model, ids, **opts)
            logits = c.base_offset[mask] + c.logits_nn[mask] / temperature
        elif model.base_prior is None:
            logits = model(ids)[mask] / temperature
        else:
            raw, offset = model(ids, return_base_offset=True)
            logits = offset[mask] + raw[mask] / temperature
        values.append(_loss(logits, y))
    return float(torch.cat(values).mean())


def ablate_heads_and_top_neurons(model, split, *, temperature=1.0, max_seqs=256, top_k=8, relp=None):
    if relp is None:
        relp = bit_rooted_relp_attribution(model, split, temperature=temperature, max_seqs=max_seqs)

    def score(**opts):
        return _evaluate(model, split, temperature, max_seqs, **opts)

    clean = score()
    heads, neurons = {}, {}
    for i, values in enumerate(relp["neuron_relp_bits"]):
        for h in range(model.config.d_model // 64):
            heads[f"{i}.{h}"] = score(head_ablate={i: [h]}) - clean
        for n in values.abs().argsort(descending=True)[:top_k].tolist():
            neurons[f"{i}.{n}"] = score(neuron_ablate={i: [n]}) - clean
    return dict(L_clean=clean, head_delta_L=heads, neuron_delta_L=neurons)


def _encode(seq, device):
    if isinstance(seq, str):
        seq = [AA20.index(a) for a in seq]
    return torch.as_tensor(seq, dtype=torch.long, device=device)


def _sequences(sequences, limit=None):
    if isinstance(sequences, SequenceSplit):
        end = min(limit or sequences.n_sequences, sequences.n_sequences)
        offsets = sequences.offsets[: end + 1].tolist()
        return [sequences.tokens_flat[a:b] for a, b in zip(offsets, offsets[1:])]
    if isinstance(sequences, str) or (isinstance(sequences, torch.Tensor) and sequences.ndim == 1):
        return [sequences]
    return sequences[:limit]


def _split(rows):
    rows = [_encode(row, "cpu") for row in rows]
    lengths = torch.tensor(list(map(len, rows)), dtype=torch.int32)
    ids = np.arange(len(rows))
    return SequenceSplit(torch.cat(rows).byte(), F.pad(lengths.cumsum(0), (1, 0)), lengths, ids, ids)


@torch.no_grad()
def _fingerprints(model, anchors):
    read = _readout(model)
    neuron, heads = [], []
    for ids, mask, _ in _batches(model, anchors):
        c = instrumented_forward(model, ids)
        neuron.append(torch.stack([layer.act[mask].double().T for layer in c.layers]))
        heads.append(
            torch.stack(
                [
                    layer.attn_weights.transpose(1, 2)[mask].double().transpose(0, 1).flatten(1)
                    for layer in c.layers
                ]
            )
        )
    ov, write = [], []
    for block in model.layers:
        v = block.mixer.qkv.weight.double().chunk(3)[2].reshape(-1, 64, read.size(1))
        out = block.mixer.out_proj.weight.double().T.reshape(-1, 64, read.size(1))
        ov.append((v.transpose(1, 2) @ out @ read.T).flatten(1))
        write.append(block.ff.w_down.weight.double().T @ read.T)
    return [
        (F.normalize(torch.cat(parts, -1), dim=-1), F.normalize(torch.stack(direction), dim=-1))
        for parts, direction in ((heads, ov), (neuron, write))
    ]


@torch.no_grad()
def _sequence_fingerprints(model, anchors):
    """Use equal-width sequence blocks so the matching null permutes entire anchors."""
    from .circuit_intervention import scored_batches

    read = _readout(model)
    device = read.device
    _, _, vh = torch.linalg.svd(read, full_matrices=False)
    basis = vh[:19]
    neurons, heads, gain = [], [], []
    # A separate sequence index lets repeated clusters retain independent measurement rows.
    from dataclasses import replace

    indexed = replace(anchors, cluster_ids=np.arange(anchors.n_sequences))
    shape = (anchors.n_sequences, 16)
    counts = read.new_zeros(shape).flatten()
    for block in model.layers:
        neurons.append(read.new_zeros(counts.numel(), model.config.d_ff))
        gain.append(torch.zeros_like(neurons[-1]))
        heads.append(read.new_zeros(anchors.n_sequences, model.config.d_model // 64, 8))
    for ids, mask, _, rows in scored_batches(model, indexed):
        trace = instrumented_forward(model, ids, fp64_rms=True)
        row = torch.as_tensor(rows, device=device)
        r, t = mask.nonzero(as_tuple=True)
        bins = 16 * row + 16 * t // (ids != 20).sum(1)[r]
        counts.index_add_(0, bins, torch.ones_like(t, dtype=read.dtype))
        distance = (
            t[:, None] - torch.arange(ids.size(1), device=device) + int(model.config.objective == "ar")
        ).abs()
        lag = torch.bucketize(distance, t.new_tensor([0, 1, 2, 3, 7, 15, 31]))
        for i, state in enumerate(trace.layers):
            act = state.act[mask]
            neurons[i].index_add_(0, bins, act)
            w = model.layers[i].ff.w_down.weight.double()
            # Exact change of squared residual norm after removing this neuron.
            gain[i].index_add_(0, bins, act * (act * w.square().sum(0) - 2 * (state.x_out[mask] @ w)))
            weights = state.attn_weights.transpose(1, 2)[mask]
            profile = weights.new_zeros(*weights.shape[:2], 8).scatter_add_(
                -1, lag[:, None].expand_as(weights), weights
            )
            heads[i].index_add_(0, row, profile)

    def standard(parts):
        value = torch.stack(parts).transpose(1, 2) / counts.clamp_min(1)
        return F.normalize(_center(value), dim=-1)

    responses = standard(neurons)
    gains = standard(gain)
    profiles = torch.stack(heads).transpose(1, 2)
    profiles = profiles / profiles.sum(-1, keepdim=True).clamp_min(1)
    ov, writes = [], []
    for block in model.layers:
        x = _norm(model.tok_emb.weight[:20].double(), block.mix_norm, True)[0]
        v = _linear(x, block.mixer.qkv).chunk(3, -1)[2].reshape(20, -1, 64).transpose(0, 1)
        out = block.mixer.out_proj.weight.double().T.reshape(-1, 64, read.size(1))
        ov.append((v @ out @ read.T).flatten(1))
        writes.append(block.ff.w_down.weight.double().T)
    w = torch.stack(writes)
    dark = (F.normalize(w, dim=-1) @ basis.T).square().sum(-1) <= 0.1
    directions = F.normalize(w @ read.T, dim=-1)
    return [
        (F.normalize(_center(profiles.flatten(2)), dim=-1), F.normalize(torch.stack(ov), dim=-1), None, None),
        (responses, directions, gains, dark),
    ]


def match_seeds_hungarian(
    models, anchor_sequences, *, bit_masses=None, seed=0, null_draws=128, sequence_null=False
):
    """Compare each seed to the first. The null permutes the anchor observations."""
    if not isinstance(models, dict):
        models = {f"seed_{i}": m for i, m in enumerate(models)}
    anchors = anchor_sequences if isinstance(anchor_sequences, SequenceSplit) else _split(anchor_sequences)
    first, *rest = models

    def fingerprints(model):
        if sequence_null:
            return _sequence_fingerprints(model, anchors)
        return [(a, b, None, None) for a, b in _fingerprints(model, anchors)]

    ref = fingerprints(models[first])
    if bit_masses is None:
        bit_masses = {key: bit_rooted_relp_attribution(m, anchors) for key, m in models.items()}
    gen = torch.Generator(device=_device(models[first])).manual_seed(seed)
    result = {}
    for key in rest:
        other = fingerprints(models[key])
        result[key] = {}
        for kind, (a, b, gain, dark), (x, y, other_gain, other_dark) in zip(
            ("head", "neuron"), ref, other, strict=True
        ):
            layers = []
            for i in range(len(a)):
                direction = b[i] @ y[i].T

                def similarity(indices):
                    activation = a[i] @ x[i, :, indices].T
                    score = activation * direction
                    if dark is not None:
                        mediated = activation.abs() * (gain[i] @ other_gain[i, :, indices].T)
                        score = torch.where(dark[i, :, None] & other_dark[i, None, :], mediated, score)
                    return score

                sim = similarity(slice(None))
                rows, cols = linear_sum_assignment(-sim.cpu().numpy())
                score = sim[rows, cols]
                null = []
                for _ in range(null_draws):
                    blocks = anchors.n_sequences if sequence_null else x.size(-1)
                    order = torch.randperm(blocks, device=x.device, generator=gen)
                    indices = torch.arange(x.size(-1), device=x.device).view(blocks, -1)[order].flatten()
                    null.append(similarity(indices).amax(-1))
                threshold = torch.quantile(torch.cat(null), 0.99)
                replicated = score > threshold
                mass = bit_masses[first][kind + "_relp_bits"][i].abs()
                other_mass = bit_masses[key][kind + "_relp_bits"][i, cols].abs()
                layers.append(
                    dict(
                        indices=cols,
                        similarity=score,
                        threshold=float(threshold),
                        matched=replicated,
                        matched_fraction=float(replicated.double().mean()),
                        bit_mass_replication=float(
                            (torch.minimum(mass, other_mass) * replicated).sum() / mass.sum()
                        )
                        if mass.sum()
                        else None,
                    )
                )
            result[key][kind] = layers
    return result


@torch.no_grad()
def compute_categorical_jacobian(
    model, sequences, *, max_sep=64, max_len=128, batch_size=64, retain_matrices=True
):
    """Finite differences in residue coordinates. Unmeasured pairs outside the band are zero."""
    ar = model.config.objective == "ar"
    device = _device(model)
    sums = torch.zeros(3, max_sep, dtype=torch.double, device=device)
    counts = torch.zeros(max_sep, dtype=torch.double, device=device)
    energy = torch.zeros(2, dtype=torch.double, device=device)
    matrices = []
    for seq in _sequences(sequences):
        row = _encode(seq, device)[:max_len]
        length = len(row)
        pos = torch.arange(length, device=device)
        delta = pos[:, None] - pos
        valid = ((delta > 0) if ar else (delta != 0)) & (delta.abs() <= max_sep)
        i, j = valid.nonzero(as_tuple=True)
        jac = sums.new_zeros(length, length, 20, 20)
        if ar:
            inputs = F.pad(row[:-1], (1, 0), value=21)
            original = model(inputs[None])[0].double()
            for idx in torch.arange((length - 1) * 20, device=device).split(batch_size):
                if not len(idx):
                    continue
                variants = inputs.repeat(len(idx), 1)
                variants[torch.arange(len(idx), device=device), idx // 20 + 1] = idx % 20
                diff = model(variants).double() - original
                jac[:, idx // 20, :, idx % 20] = diff
            jac[~valid] = 0
        else:
            masked = row.repeat(length, 1)
            masked[pos, pos] = SPECIAL_TOKEN_ID
            original = torch.cat(
                [
                    model(masked[idx])[torch.arange(len(idx), device=device), idx]
                    for idx in pos.split(batch_size)
                ]
            ).double()
            for idx in torch.arange(len(i) * 20, device=device).split(batch_size):
                if not len(idx):
                    continue
                u, v = i[idx // 20], j[idx // 20]
                variants = masked[u]
                ix = torch.arange(len(idx), device=device)
                variants[ix, v] = idx % 20
                jac[u, v, :, idx % 20] = model(variants)[ix, u].double() - original[u]
        jac = _center(_center(jac).transpose(-1, -2)).transpose(-1, -2)
        lag = delta[i, j].abs() - 1
        counts.scatter_add_(0, lag, torch.ones_like(lag, dtype=torch.double))
        parts = {"J": jac}
        if not ar:
            rev = jac.permute(1, 0, 3, 2)
            parts.update(J_plus=(jac + rev) / 2, J_minus=(jac - rev) / 2)
            energy += torch.stack([t.square().sum() for t in (parts["J_plus"], parts["J_minus"])])
        for k, t in enumerate(parts.values()):
            sums[k].scatter_add_(0, lag, t[i, j].flatten(1).norm(dim=1))
        if retain_matrices:
            matrices.append({k: v.cpu() for k, v in parts.items()})
    profile = sums / counts.clamp_min(1)
    result = dict(matrices=matrices, frobenius_profile=profile[0], counts=counts)
    if not ar:
        result.update(
            symmetric_profile=profile[1],
            antisymmetric_profile=profile[2],
            asymmetry_ratio=float(energy[1].sqrt() / energy.sqrt().sum()) if energy.sum() else None,
        )
    return result


_GROUPS = ("AILMV", "FWY", "STNQC", "DEKRH", "GP")


def _permutation(rng, within):
    mapping = np.arange(20)
    for group in _GROUPS if within else (AA20,):
        idx = [AA20.index(a) for a in group]
        mapping[idx] = rng.permutation(idx)
    return mapping


def _synthetic(degrees, rng, length=72):
    # Insert at equivalent phase boundaries one half-chain apart. Both flanks
    # have the same two residues, preserving the complete trigram multiset.
    hydrophobic = AA20.index("L")
    polar = AA20.index("E")
    body = np.where(np.cos(np.arange(length + 2) * np.deg2rad(degrees) + 0.1) > 0, hydrophobic, polar)
    aligned = np.insert(body, length, polar)
    shifted = np.insert(body, length // 2, polar)
    return dict(periodic=aligned, phase_shift=shifted, composition_control=rng.permutation(aligned))


def run_counterfactual_sequence_probes(
    model, split, *, temperature=1.0, seed=0, max_seqs=128, n_group_draws=32
):
    rng = np.random.default_rng(seed)
    rows = [r.cpu().numpy() for r in _sequences(split, max_seqs)]

    def loss(data):
        return _evaluate(model, _split(data), temperature, None)

    clean = loss(rows)
    reversed_rows = [r[::-1].copy() for r in rows]
    reverse = loss(reversed_rows)
    shuffled = [rng.permutation(r) for r in rows]
    draws = []
    for _ in range(n_group_draws):
        perm, cls = _permutation(rng, False), _permutation(rng, True)
        draws.append([loss([p[r] for r in data]) for p, data in ((perm, rows), (cls, rows), (cls, shuffled))])
    full, within, cross = np.mean(draws, axis=0)
    synthetic = {}
    for deg in (100, 180):
        probes = [_synthetic(deg, rng) for _ in range(n_group_draws)]
        synthetic[str(deg)] = {k: loss([p[k] for p in probes]) for k in probes[0]}

    @torch.no_grad()
    def cap(data):
        values = []
        for ids, mask, y in _batches(model, _split(data)):
            c = instrumented_forward(model, ids)
            bits = _loss(c.base_offset[mask] + c.logits_nn[mask] / temperature, y)
            values.append(bits[y == AA20.index("P")])
        v = torch.cat(values)
        return float(v.mean()) if len(v) else None

    pro, rev = cap(rows), cap(reversed_rows)
    return dict(
        L_forward=clean,
        L_reversed=reverse,
        delta_L_reversal=reverse - clean,
        proline_asymmetry=None if pro is None else rev - pro,
        factorial=dict(clean=clean, shuffle=loss(shuffled), relabel=within, both=cross),
        L_S20=full,
        L_class=within,
        bits_copy=math.log2(20) - full,
        bits_class=full - within,
        bits_residue=within - clean,
        synthetic=synthetic,
    )


def evaluate_megascale_decomposition(
    model,
    megascale_path,
    *,
    temperature=1.0,
    bootstrap_draws=2000,
    compositional_neurons=None,
    dark_neurons=None,
    batch_tokens=32768,
):
    """AR likelihood decomposition or MLM masked-marginal ranking."""
    from ._benchmark import score_panel

    if dark_neurons is None:
        read = _readout(model).detach()
        proj = torch.linalg.pinv(read) @ read
        dark_neurons = {}
        for i, block in enumerate(model.layers):
            w = F.normalize(block.ff.w_down.weight.T.double())
            dark_neurons[i] = ((w @ proj).square().sum(-1) < 0.1).nonzero().flatten().tolist()
    arms = dict(
        clean={},
        uniform_attn=dict(uniform_attn_layers=range(len(model.layers))),
        lags_1_to_3_only=dict(lag_band_mask=("keep", 1, 3)),
        drop_lags_1_to_3=dict(lag_band_mask=(1, 3)),
        drop_dark_neurons=dict(neuron_ablate=dark_neurons),
    )
    if compositional_neurons is None:
        # Select on unlabeled wild types, without consulting any variant outcomes.
        with gzip.open(megascale_path, "rt") as stream:
            rows = json.load(stream)["domains"]
        anchors = _split([r["wildtype"] for r in rows[:128]])
        correlations = dissect_swiglu_neurons(model, anchors, temperature=temperature)[
            "composition_correlation"
        ]
        compositional_neurons = {i: r.topk(8).indices.tolist() for i, r in enumerate(correlations)}
    arms["drop_top_compositional_neurons"] = dict(neuron_ablate=compositional_neurons)

    def scorer(opts):
        def score(ids):
            c = instrumented_forward(model, ids, **opts)
            return c.base_offset + c.logits_nn / temperature

        return score

    return score_panel(
        megascale_path,
        _device(model),
        {k: scorer(v) for k, v in arms.items()},
        mlm=model.config.objective == "mlm_15",
        bootstrap_draws=bootstrap_draws,
        batch_tokens=batch_tokens,
    )
