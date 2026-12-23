"""Cross-domain singleton AR ladders. All raw losses are bits per symbol, including byte symbols.

Rule budgets describe the ensemble conditional on its public construction. They
are not claims that a particular finite sample reveals every randomized bit.
Prior-conditioned losses assume the aligned side information is available to
the decoder. They exclude the cost of transmitting that information.
"""

from dataclasses import replace
import hashlib
import io
import keyword
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tokenize

import numpy as np
from scipy.optimize import least_squares
import torch

from ..core.amino_acids import AA20
from ..core.io import _atomic_write, sha256_file
from .data import SequenceSplit, load_dataset_bundle
from .scaling_law import aggregate_multiseed_rungs, estimate_saturation_scale, singleton_acquisition

EPSILONS = (0.02, 0.01, 0.005)


def singleton_split(sequences, cluster_ids, vocab_size):
    """Build one CPU row per independent cluster from already encoded byte strings."""
    lengths = np.array(list(map(len, sequences)), dtype=np.int32)
    ids = np.asarray(cluster_ids, dtype=str)
    if (len(ids) != len(lengths) or not len(ids) or min(lengths) < 1
            or len(set(ids)) != len(ids) or len(set(sequences)) != len(ids)):
        raise ValueError("Expected distinct nonempty sequences and singleton clusters")
    tokens = np.frombuffer(b"".join(sequences), dtype=np.uint8).copy()
    if tokens.max() >= vocab_size:
        raise ValueError("Token outside vocabulary")
    return SequenceSplit(torch.from_numpy(tokens), torch.from_numpy(np.r_[0, lengths.cumsum()]),
                         torch.from_numpy(lengths), ids, ids.copy(), vocab_size=vocab_size)


def write_archive(path, split, **metadata):
    """Publish a pickle-free archive and sha256sum sidecar."""
    path = Path(path)
    fields = dict(tokens_flat=split.tokens_flat.numpy(), offsets=split.offsets.numpy(),
                  lengths=split.lengths.numpy(), cluster_ids=split.cluster_ids.astype(str),
                  seq_ids=split.seq_ids.astype(str), vocab_size=split.vocab_size, **metadata)
    if split.component_ids is not None:
        fields["component_ids"] = split.component_ids
    if split.prior_channel_flat is not None:
        fields.update(prior_channel_flat=split.prior_channel_flat.numpy(), prior_vocab_size=split.prior_vocab_size)
    stream = io.BytesIO()
    np.savez(stream, **fields)
    _atomic_write(path, stream.getvalue())
    _atomic_write(Path(str(path) + ".sha256"), f"{sha256_file(path)}  {path.name}\n".encode())


def write_singleton_bundle(directory, train, folds, *, extra_holdout_F=None, **metadata):
    """Audit sealed files before the caller publishes their measured token count."""
    target = Path(directory)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        root = Path(staging)
        _audit_bundle(root, train, folds, extra_holdout_F, metadata)
        target.mkdir(exist_ok=True)
        for path in root.iterdir():
            path.replace(target / path.name)
    return train.total_tokens


def _audit_bundle(root, train, folds, extra_holdout_F, metadata):
    write_archive(root / "train.npz", train, **metadata)
    paths = {}
    for key, splits in {"F": folds, **(extra_holdout_F or {})}.items():
        paths[key] = []
        for i, split in enumerate(splits):
            path = root / f"holdout_{key}_set{i}.npz"
            write_archive(path, split, **metadata)
            paths[key].append(path)
    bundle = load_dataset_bundle(root / "train.npz", holdout_F_paths=paths.pop("F"), selection_tier="F",
                                 require_disjoint_F_clusters=True, min_holdout_sequences=1,
                                 extra_holdout_F_paths=paths, min_extra_holdout_sequences=1)
    if not np.all(bundle.cluster_counts == 1) or len(train.sequences()) != train.n_sequences:
        raise ValueError("Expected singleton training data")


def generate_global_bit_dial_archive(*, vocab_size, B_bits, n_sequences, seq_len, seed=0,
                                     split_index=0, precision=None, context_width=None):
    """Return a singleton split and public table metadata.

    A block is a uniform base-V context followed by its table symbol. Every
    context index modulo N selects one of N independent entries. Each has
    floor(log2 V) random bits by default, with a partial final entry. This is
    injective in the table, giving exactly 2**B_bits possible conditional laws.
    The seed replays one PRNG draw. Sample streams vary by split, the table never does.
    """
    if vocab_size not in (4, 20, 256) or type(B_bits) is not int or B_bits < 0:
        raise ValueError("Invalid bit dial")
    depth = math.floor(math.log2(vocab_size)) if precision is None else precision
    if not 1 <= depth <= math.floor(math.log2(vocab_size)) or n_sequences < 1:
        raise ValueError("Invalid symbol precision or sample size")
    n = max(1, (B_bits + depth - 1) // depth)
    width = context_width or max(1, math.ceil(math.log(n, vocab_size)))
    if width < 1 or vocab_size**width < n or seq_len <= width:
        raise ValueError("Context does not fit the table or sequence")
    rule_rng = np.random.default_rng([seed, 0])
    rng = np.random.default_rng([seed, 1, split_index])
    table = rule_rng.integers(2**depth, size=n, dtype=np.uint8)
    tail = B_bits - (n - 1) * depth
    table[-1] = int(table[-1]) % (2**tail)
    tokens = rng.integers(vocab_size, size=(n_sequences, seq_len), dtype=np.uint8)
    blocks = seq_len // (width + 1)
    view = tokens[:, :blocks * (width + 1)].reshape(n_sequences, blocks, width + 1)
    keys = np.zeros((n_sequences, blocks), dtype=np.int64)
    for digit in range(width):
        keys = (keys * vocab_size + view[:, :, digit]) % n
    view[:, :, -1] = table[keys]
    ids = np.array([f"panel_{split_index}_{i}" for i in range(n_sequences)])
    split = singleton_split([row.tobytes() for row in tokens], ids, vocab_size)
    return split, dict(B_bits=B_bits, active_entries=n if B_bits else 0, precision=depth,
                       final_entry_bits=tail, context_width=width, rule_seed=seed)


def write_global_bit_dial_bundle(directory, *, M, fold_size, **options):
    train, metadata = generate_global_bit_dial_archive(n_sequences=M, **options)
    folds = [generate_global_bit_dial_archive(n_sequences=fold_size, split_index=i + 1, **options)[0]
             for i in range(3)]
    return write_singleton_bundle(directory, train, folds, **metadata)


def fit_differential_bit_ruler(measurements):
    """Fit P* = P_alg + B/c_V. Supplied standard errors are absolute."""
    rows = list(measurements)
    b = np.array([r["B_bits"] for r in rows], float)
    p = np.array([r.get("P_star", r.get("P_star_global", r.get("P_sat"))) for r in rows], float)
    if (len(rows) < 2 or not np.ptp(b) or not np.isfinite(b + p).all() or min(b) < 0 or min(p) <= 0
            or len({r.get("vocab_size") for r in rows}) > 1):
        raise ValueError("Expected distinct bit budgets and positive measured scales for one vocabulary")
    errors = [r.get("se_P") if r.get("se_P") is not None else
              (None if r.get("se_ln_p_sat") is None else value * r["se_ln_p_sat"])
              for value, r in zip(p, rows)]
    weighted = any(e is not None for e in errors)
    sigma = np.array(errors, float) if weighted else np.ones(len(rows))
    if not np.isfinite(sigma).all() or min(sigma) <= 0:
        raise ValueError("Require positive uncertainties on all weighted points")
    design = np.column_stack((np.ones(len(b)), b)) / sigma[:, None]
    intercept, slope = np.linalg.lstsq(design, p / sigma, rcond=None)[0].tolist()
    if slope <= 0 or np.ptp(p) == 0:
        raise ValueError("Nonpositive differential slope")
    residual = (p - intercept - b * slope) / sigma
    sse = float(residual @ residual)
    total = np.sum(((p - np.average(p, weights=sigma**-2)) / sigma)**2)
    scale = 1 if weighted else sse / (len(p) - 2) if len(p) > 2 else None
    se_alg = se_c = None
    if scale is not None:
        se_alg, se_slope = np.sqrt(np.diag(np.linalg.inv(design.T @ design)) * scale).tolist()
        se_c = se_slope / slope**2
    return dict(c_V_bits_per_param=1 / slope, c_V_se=se_c, P_alg=intercept, P_alg_se=se_alg,
                r2=float(1 - sse / total), weighted=weighted, n=len(p))


def calibrate_global_bits(p_star, ruler):
    c = ruler["c_V_bits_per_param"]
    return dict(K_global_bits=c * max(0.0, p_star - ruler["P_alg"]), K_global_raw_bits=c * p_star)


def log2_factorial(v):
    return math.log2(math.factorial(v))


def _group_rng(seed, group):
    digest = hashlib.sha256(str(group).encode()).digest()
    return np.random.default_rng([seed, int.from_bytes(digest[:8], "little")])


def _substitute(tokens, permutation):
    if not np.array_equal(np.sort(permutation), np.arange(len(permutation))):
        raise ValueError("Non-bijective substitution")
    return torch.as_tensor(permutation, device=tokens.device, dtype=torch.uint8)[tokens.long()]


def apply_global_alphabet_permutation(split, *, vocab_size, seed):
    permutation = np.random.default_rng(seed).permutation(vocab_size)
    return replace(split, tokens_flat=_substitute(split.tokens_flat, permutation)), permutation, 0.0


def apply_per_cluster_alphabet_permutation(split, *, vocab_size, seed):
    """Return transformed data, exact maps, and log2(V!) bits per independent map."""
    maps = {}
    result = split.tokens_flat.clone()
    for key, a, b in zip(split.cluster_ids, split.offsets[:-1], split.offsets[1:], strict=True):
        if key not in maps:
            maps[key] = _group_rng(seed, key).permutation(vocab_size)
        result[a:b] = _substitute(split.tokens_flat[a:b], maps[key])
    return replace(split, tokens_flat=result), maps, log2_factorial(vocab_size)


def apply_per_clade_codon_table_permutation(nucleotide_split, *, clade_ids, seed):
    """Permute within synonymous sense blocks, holding stops and trailing bases fixed.

    RNA symbols A,C,G,U have IDs 0,1,2,3. Rows start in frame zero. The code
    string is in U,C,A,G order. Report log2(product of block factorials) per clade.
    """
    code = "FFLLSSSSYY**CC*W" "LLLLPPPPHHQQRRRR" "IIIMTTTTNNKKSSRR" "VVVVAAAADDEEGGGG"
    blocks = {aa: [] for aa in AA20}
    for i, aa in enumerate(code):
        if aa != "*":
            a, b, c = ((3, 1, 0, 2)[(i // power) % 4] for power in (16, 4, 1))
            blocks[aa].append(16 * a + 4 * b + c)
    split = nucleotide_split
    maps = {}
    result = split.tokens_flat.clone()
    if int(result.max()) >= 4:
        raise ValueError("Expected nucleotide IDs")
    for key, a, b in zip(clade_ids, split.offsets[:-1], split.offsets[1:], strict=True):
        if key not in maps:
            rng = _group_rng(seed, key)
            maps[key] = np.arange(64)
            for group in blocks.values():
                maps[key][group] = rng.permutation(group)
        triplets = result[a:b][:int(b - a) // 3 * 3].view(-1, 3)
        v = _substitute(16 * triplets[:, 0] + 4 * triplets[:, 1] + triplets[:, 2], maps[key])
        triplets[:] = torch.stack([v // 16, v // 4 % 4, v % 4], 1)
    return replace(split, tokens_flat=result), maps, sum(log2_factorial(len(g)) for g in blocks.values())


def _encode_groups(split, groups, alphabet):
    lookup = np.array([next(i for i, group in enumerate(groups) if aa in group) for aa in alphabet])
    classes = torch.as_tensor(lookup, dtype=torch.uint8, device=split.device)
    return replace(split, prior_channel_flat=classes[split.tokens_flat.long()], prior_vocab_size=len(groups))


def encode_protein_biophysical_channel(split):
    return _encode_groups(split, ("AVILMFWY", "STNQC", "DE", "HKR", "GP"), AA20)


def encode_rna_chemistry_channel(split):
    return _encode_groups(split, ("AG", "CU"), "ACGU")


def encode_python_grammar_channel(split):
    """Byte-aligned Python lexical categories. Unfinished suffixes remain unclassified."""
    channel = torch.zeros_like(split.tokens_flat)
    classes = {tokenize.NAME: 1, tokenize.NUMBER: 2, tokenize.STRING: 3, tokenize.OP: 4, tokenize.COMMENT: 5}
    for a, b in zip(split.offsets[:-1].tolist(), split.offsets[1:].tolist()):
        text = bytes(split.tokens_flat[a:b].tolist()).decode("utf8", "surrogateescape")
        lines = text.split("\n")
        offsets = np.r_[a, a + np.cumsum([len(line.encode("utf8", "surrogateescape")) + 1 for line in lines])]

        def position(pair):
            row, col = pair
            return offsets[row - 1] + len(lines[row - 1][:col].encode("utf8", "surrogateescape"))

        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type in classes:
                    label = 6 if keyword.iskeyword(token.string) else classes[token.type]
                    channel[position(token.start):position(token.end)] = label
        except (tokenize.TokenError, IndentationError):
            # Raw byte windows can end in the middle of a Python statement.
            pass
    return replace(split, prior_channel_flat=channel, prior_vocab_size=7)


def shuffle_prior_channel_matched_rate(split, *, seed):
    if split.prior_channel_flat is None:
        raise ValueError("Missing prior channel")
    result = split.prior_channel_flat.clone()
    for key, a, b in zip(split.seq_ids, split.offsets[:-1], split.offsets[1:], strict=True):
        result[a:b] = result[a:b][_group_rng(seed, key).permutation(int(b - a))]
    return replace(split, prior_channel_flat=result)


def compute_prior_conditioning_subtraction(k_uncond, k_cond, k_shuffled=None):
    return dict(delta_K_prior=k_uncond - k_cond,
                delta_K_prior_control=None if k_shuffled is None else k_uncond - k_shuffled,
                delta_K_prior_net=None if k_shuffled is None else k_shuffled - k_cond)


_ENTITY = re.compile(
    r"(?P<link>(?:https?://|www\.)[^\s<>]+|@[\w.]+)"
    r"|(?P<number>\b\d+(?:[./,:-]\d+)*\b)"
    r"|(?P<name>\b[A-Z][\w'-]*(?:[ \t]+[A-Z][\w'-]*)*\b)"
)
_ORGANIZATION = re.compile(r"\b(?:University|Bank|Institute|Company|Corp|Inc|Ltd|Group|Foundation|Council|Agency|Lab|Labs)\b")
_FUNCTION_WORDS = set("The A An I In On At Of To From For And But Or As By With It He She They We This That When".split())


def anonymize_named_entities_bytes(text_or_bytes):
    """Deterministic English entity ablation, not a guarantee of de-identification."""
    text = text_or_bytes if isinstance(text_or_bytes, str) else text_or_bytes.decode("utf8", "surrogateescape")

    def substitute(match):
        phrase = match.group()
        if match.lastgroup == "number":
            return "<ENT_NUM>"
        if match.lastgroup == "link":
            return "<ENT_ENTITY>" + phrase[len(phrase.rstrip(".,!?:;)")):]
        start = text[:match.start()].rstrip()
        words = phrase.split()
        prefix = ""
        if words[0] in _FUNCTION_WORDS:
            if len(words) == 1:
                return phrase
            prefix = phrase[:phrase.index(words[1], len(words[0]))]
            words = words[1:]
        if _ORGANIZATION.search(phrase) or words[-1].isupper():
            return prefix + "<ENT_ORG>"
        if len(words) > 1:
            return prefix + "<ENT_PER>"
        if prefix or (start and start[-1] not in ".!?"):
            return prefix + "<ENT_ENTITY>"
        return phrase

    return _ENTITY.sub(substitute, text).encode("utf8", "surrogateescape")


def anonymize_holdout(split):
    if split.vocab_size != 256:
        raise ValueError("Expected raw English bytes")
    rows = [anonymize_named_entities_bytes(split.tokens_flat[a:b].numpy().tobytes())
            for a, b in zip(split.offsets[:-1], split.offsets[1:])]
    return replace(singleton_split(rows, split.cluster_ids, 256), seq_ids=split.seq_ids)


def compute_two_panel_cancellation(panel_rows):
    """Compare models directly on J. Tuple inputs denote (M, total bits).

    For per-unit L_F or L_F_cal supply D when a panel has more than M units.
    Non-dyadic gaps are left out. Unequal exposure in a pair invalidates cancellation.
    """
    panels = {}
    for row in panel_rows:
        if not isinstance(row, dict):
            row = dict(M=row[0], F=row[1])
        m = row["M"]
        d = row.get("D", m)
        total = row.get("F")
        if total is None:
            total = d * row.get("L_F", row.get("L_F_cal"))
        if m in panels or m <= 0 or d <= 0 or not math.isfinite(total):
            raise ValueError("Expected unique positive panel sizes and finite codelengths")
        panels[m] = (d, float(total))
    pairs = []
    for m, (d, total) in sorted(panels.items()):
        if 2 * m in panels:
            d2, total2 = panels[2 * m]
            if d2 != 2 * d:
                raise ValueError("Cancellation requires D(2M) = 2 D(M)")
            pairs.append(dict(M=m, D=d, F=total, F_2M=total2, J=2 * total - total2))
    n = len(pairs)
    if n < 3:
        return dict(pairs=pairs, fits={}, best_model=None, status="refused_insufficient_pairs")
    x = np.log([p["M"] for p in pairs])
    y = np.array([p["J"] for p in pairs])
    # Roundoff from subtracting long, nearly equal messages is not model evidence.
    resolution = max(math.ulp(t) for _, t in panels.values()) * 4
    fits = {}

    def score(name, predicted, k, **parameters):
        sse = float(np.sum((y - predicted)**2))
        deviance = n * math.log(max(sse / n, resolution**2, np.finfo(float).tiny))
        fits[name] = dict(**parameters, sse=sse, aic=deviance + 2 * k, bic=deviance + math.log(n) * k)

    level = float(y.mean())
    score("finite_plateau", level, 1, K_inf=level)
    a, b = np.polyfit(x, y, 1).tolist()
    score("logarithmic", a * x + b, 2, a=a, b_J=b, b=b + a * math.log(2))
    # Profile the amplitude in the original J coordinates, including noisy nonpositive observations.
    def amplitude(beta):
        basis = np.exp(beta * x)
        return max(0.0, float(y @ basis / (basis @ basis)))

    def residual(theta):
        return amplitude(theta[0]) * np.exp(theta[0] * x) - y

    fit = least_squares(residual, [0.5], bounds=(1e-9, 1 - 1e-9), gtol=1e-14, xtol=1e-14)
    beta = float(fit.x[0])
    amp = amplitude(beta)
    score("power_law", y + fit.fun, 2, A_J=amp, beta=beta, B=amp / (2 - 2**beta))
    return dict(pairs=pairs, fits=fits, best_model=min(fits, key=lambda k: fits[k]["bic"]), status="ok")


def estimate_threshold_crossing_scales(rungs, *, epsilons=EPSILONS, loss_key="L_F_cal", L_inf=None):
    """Interpolate first crossings of the running minimum in log P.

    An empirical minimum reached only at the last rung cannot by itself
    confirm a crossing. An external floor can resolve that final interval.
    """
    rows = sorted((r for r in rungs if r.get(loss_key) is not None and r.get("calibration_status", "ok") == "ok"),
                  key=lambda r: r["P_total"])
    if not rows:
        return []
    p = np.array([r["P_total"] for r in rows], float)
    loss = np.minimum.accumulate([r[loss_key] for r in rows])
    if p[0] <= 0 or np.any(np.diff(p) <= 0) or not np.isfinite(p + loss).all():
        raise ValueError("Expected positive distinct parameter scales with finite losses")
    if L_inf is None:
        L_inf = rows[-1].get("L_inf")
    if L_inf is not None and not math.isfinite(L_inf):
        raise ValueError("Expected a finite floor")
    result = []
    for epsilon in epsilons:
        if epsilon <= 0:
            raise ValueError("Expected positive epsilon")
        target = (loss[-1] if L_inf is None else L_inf) + epsilon
        i = int(np.searchsorted(-loss, -target))
        censored = (i == len(p) or (L_inf is None and i == len(p) - 1)
                    or (L_inf is not None and L_inf > loss[-1] + epsilon))
        scale = None
        if not censored:
            scale = float(p[0]) if not i else math.exp(np.interp(-target, -loss[i-1:i+1], np.log(p[i-1:i+1])))
        result.append(dict(epsilon=epsilon, P_epsilon=scale, censored=bool(censored),
                           P_lower_bound=float(p[-1]) if censored else None))
    return result


def _fit_hill(cells, key):
    resolved = [(c["M"], c[key]["P_sat"]) for c in cells if c[key]["status"] == "ok"]
    if len(resolved) < 4:
        return dict(status="refused_insufficient_data")
    m, p = np.asarray(resolved, float).T
    if np.ptp(p) == 0:
        return dict(status="refused_unidentified")

    def unpack(theta):
        lo, gap, mid, gamma = np.exp(theta).tolist()
        return lo, lo + gap, mid, gamma

    def residual(theta):
        return np.log(singleton_acquisition(m, *unpack(theta))) - np.log(p)

    fits = [least_squares(residual, np.log([min(p), np.ptp(p), mid, gamma]),
                         bounds=(np.log([1e-6, 1e-6, min(m), 0.01]), np.log([max(p), 100 * max(p), max(m), 50])))
            for mid in np.quantile(m, [0.3, 0.7]) for gamma in [1, 4]]
    fit = min(fits, key=lambda f: f.cost)
    if not fit.success or fit.active_mask.any() or np.linalg.matrix_rank(fit.jac) < 4:
        return dict(status="refused_unidentified")
    lo, hi, mid, gamma = unpack(fit.x)
    return dict(status="ok", P_0=lo, P_inf=hi, M_sat=mid, gamma=gamma, log_sse=2 * fit.cost)


def analyze_cross_domain_singleton_ladder(items, *, shared_width_grid=None, epsilons=EPSILONS,
                                          ruler=None, bootstrap_draws=0):
    """Infer knees from F only, profiling one common transition width over the ladders."""
    cells, panels, ladders = [], [], []
    items = list(items)
    if len({r.get("vocab_size", 20) for r in items}) > 1:
        raise ValueError("Fit each vocabulary independently")
    for item in sorted(items, key=lambda r: r["M"]):
        if item.get("n", 1) != 1:
            raise ValueError("Expected singleton ladders")
        rows = aggregate_multiseed_rungs(item["rungs"], loss_key="L_F_cal")
        options = dict(loss_key="L_F_cal", vocab_size=item.get("vocab_size", 20))
        free = estimate_saturation_scale(rows, bootstrap_draws=bootstrap_draws, **options)
        ladders.append((rows, options))
        m = item["M"]
        cell = dict(M=m, free_width=free, P_star_global=free["P_sat"],
                    thresholds=estimate_threshold_crossing_scales(rows, epsilons=epsilons, L_inf=free["L_inf"]))
        if ruler and free["P_sat"] is not None:
            cell.update(calibrate_global_bits(free["P_sat"], ruler))
        if rows:
            d = item.get("D", rows[0].get("D", m))
            panels.append(dict(M=m, D=d, L_F=min(r["L_F_cal"] for r in rows)))
        cells.append(cell)
    grid = np.geomspace(0.12, 1.5, 12) if shared_width_grid is None else shared_width_grid
    candidates = []
    for w in grid:
        fits = [estimate_saturation_scale(rows, fixed_width=float(w), bootstrap_draws=0, **options)
                for rows, options in ladders]
        scored = [f for f in fits if f["status"] == "ok"]
        if scored:
            candidates.append(((-len(scored), sum(f["n_rungs"] * f["rmse"]**2 for f in scored)), float(w), fits))
    width = None
    if candidates:
        _, width, fits = min(candidates, key=lambda c: c[0])
        for cell, fit, (rows, options) in zip(cells, fits, ladders, strict=True):
            if bootstrap_draws:
                fit = estimate_saturation_scale(rows, fixed_width=width, bootstrap_draws=bootstrap_draws, **options)
            cell["shared_width"] = fit
            if ruler and fit["P_sat"] is not None:
                fit.update(calibrate_global_bits(fit["P_sat"], ruler))
    return dict(cells=cells, w_shared=width, hill=_fit_hill(cells, "free_width"),
                shared_hill=_fit_hill(cells, "shared_width") if candidates else None,
                cancellation=compute_two_panel_cancellation(panels))
