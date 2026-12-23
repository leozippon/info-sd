"""Singleton experiments with known global rule budgets and causal protein recoding.

Bit budgets refer to independent uniform rule ensembles. The seed replays one draw.
"""

from dataclasses import replace
import hashlib
import json
import math
import re

import numpy as np
import torch

from ..synthetic_pool.hamiltonian import RULEBOOK_LENGTH, VOCAB_AA
from .cross_domain_k_global import _group_rng, log2_factorial
from .data import H_0
from .scaling_law import analyze_singleton_global_track
from .study import GLOBAL_CALIBRATION, SINGLETON_CONTROL

SYNTHETIC = "synthetic_global_bit_dial"
PROTEIN = "protein_neighbor_perm"
PRIVATE = "per_seq_random"
PRIVATE_KEYS = 12800
PERMUTATION_BITS = log2_factorial(VOCAB_AA)
# A fixed public permutation mixes all four base-21 digits before reduction modulo G.
_CONTEXT_HASH = np.random.default_rng(0).permutation((VOCAB_AA + 1) ** 4)


def calibration_gate_config_sha256(config):
    """Bind the verdict to the complete study configuration in canonical key order."""
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def required_calibration_tracks(config):
    return [[domain, objective] for objective in config["objectives"] for domain in (SYNTHETIC, PROTEIN)]


def validate_calibration_gate_verdict(verdict, config):
    """Require a sealed summary's provenance and all configured domain/objective outcomes."""
    if verdict.get("benchmark") != GLOBAL_CALIBRATION or verdict.get("gate_passed") is not True:
        raise ValueError("Cross-domain work requires a passing global calibration gate")
    if verdict.get("config_sha256") != calibration_gate_config_sha256(config):
        raise ValueError("Missing or stale calibration gate config_sha256")
    count, digest = verdict.get("n_receipts"), verdict.get("receipts_sha256")
    if (type(count) is not int or count <= 0 or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)):
        raise ValueError("Invalid calibration gate receipt count or digest")
    required = required_calibration_tracks(config)
    tracks = verdict.get("tracks")
    if (verdict.get("required_tracks") != required or not isinstance(tracks, list)
            or len(tracks) != len(required)):
        raise ValueError("Missing or inconsistent required calibration tracks")
    for domain, objective in required:
        if not any(isinstance(t, dict) and t.get("domain") == domain and t.get("objective") == objective
                   and t.get("passed") is True and isinstance(t.get("checks"), dict)
                   and t["checks"].get("complete") is True for t in tracks):
            raise ValueError(f"Missing, incomplete or failed calibration track {domain}/{objective}")


def calibration_cells(config):
    """Training archives are shared between the two objective ladders."""
    common = dict(role=SINGLETON_CONTROL, waves=[SINGLETON_CONTROL], n=1,
                  selection_tier="F", vocab_size=VOCAB_AA, prior_vocab_size=0, max_rung=config["max_rung"])
    for domain, field, tag in ((SYNTHETIC, "B_bits", "B"), (PROTEIN, "G", "G")):
        spec = config[domain]
        for level in spec[field]:
            yield dict(**common, M=spec["M"], domain=domain, **{field: level},
                       name=f"{domain}_{tag}{level}_M{spec['M']}_n1",
                       extra_holdout_F=["F_len_matched"] if domain == PROTEIN else [],
                       **({"seq_len": RULEBOOK_LENGTH} if domain == SYNTHETIC else {}))


def neighbor_permutation_bits(G):
    """Entropy of the shared key ensemble. A private table contributes zero."""
    if G == PRIVATE:
        return 0.0
    if type(G) is not int or not 0 <= G <= PRIVATE_KEYS:
        raise ValueError("Invalid number of permutation keys")
    return G * PERMUTATION_BITS


def _keys(row, count):
    # Index locally so that the preceding sequence never supplies boundary context.
    odd = np.pad(row[1::2].astype(np.int32), (4, 0), constant_values=VOCAB_AA)
    windows = np.lib.stride_tricks.sliding_window_view(odd, 4)[:(len(row) + 1) // 2]
    return _CONTEXT_HASH[windows @ np.array([21**3, 21**2, 21, 1])] % count


def _permutations(rng, count, inverse):
    table = rng.permuted(np.broadcast_to(np.arange(VOCAB_AA, dtype=np.uint8), (count, VOCAB_AA)), axis=1)
    return table.argsort(axis=1) if inverse else table


def _recode(split, G, seed, inverse, observed=None):
    neighbor_permutation_bits(G)
    if split.vocab_size != VOCAB_AA or split.prior_vocab_size:
        raise ValueError("Expected unconditioned 20-symbol protein sequences")
    if G == 0:
        return split
    if G != PRIVATE:
        table = _permutations(np.random.default_rng(seed), G, inverse)
    tokens = split.tokens_flat.cpu().numpy().copy()
    offsets = split.offsets.cpu().tolist()
    for name, start, stop in zip(split.seq_ids, offsets[:-1], offsets[1:], strict=True):
        row = tokens[start:stop]
        keys = _keys(row, PRIVATE_KEYS if G == PRIVATE else G)
        if G == PRIVATE:
            # Draw private rows in first-visit order so future contexts cannot change the prefix.
            _, first, ids = np.unique(keys, return_index=True, return_inverse=True)
            keys = first.argsort().argsort()[ids]
            table = _permutations(_group_rng(seed, name), len(first), inverse)
        if observed is not None:
            observed[keys, row[::2]] = True
        row[::2] = table[keys, row[::2]]
    return replace(split, tokens_flat=torch.from_numpy(tokens).to(split.device))


def apply_neighbor_keyed_permutation(split, G, *, seed=0):
    """Recode even sites using only four preceding, unchanged odd residues."""
    return _recode(split, G, seed, False)


def invert_neighbor_keyed_permutation(split, G, *, seed=0):
    """Recover the original protein using the same seed and sequence identifiers."""
    return _recode(split, G, seed, True)


def recode_protein_training(split, G, *, seed):
    """Measure exact key information conditional on the original training sequences.

    If a row maps r distinct residues, exactly (20-r)! maps remain compatible.
    This conditional information upper-bounds information from recoded data alone.
    """
    bits = neighbor_permutation_bits(G)
    observed = np.zeros((G, VOCAB_AA), dtype=bool) if bits else None
    encoded = _recode(split, G, seed, False, observed)
    acquired = 0.0
    if bits:
        remaining = [log2_factorial(i) for i in range(VOCAB_AA + 1)]
        acquired = math.fsum(PERMUTATION_BITS - remaining[VOCAB_AA - r] for r in observed.sum(axis=1))
    return encoded, dict(G=G, K_global_true_bits=bits, K_global_acquired_given_source_bits=acquired)


def differential_shifts(scales, bits):
    """Compare like-for-like horizontal shifts against the lowest informative level."""
    if not scales:
        return dict(shifts=[], status="missing_reference")
    shifts = []
    for scale, value in zip(scales[1:], bits[1:], strict=True):
        delta = None if scale is None or scales[0] is None else scale - scales[0]
        demand = None if value is None or bits[0] is None else value - bits[0]
        shifts.append(dict(delta_P=delta, delta_K_global_acquired_bits=demand,
                           bits_per_param=demand / delta if delta and delta > 0 and demand is not None else None))
    if len(shifts) < 3 or any(row["bits_per_param"] is None for row in shifts):
        return dict(shifts=shifts, status="unresolved_or_nonpositive_shift")
    x = np.asarray([row["delta_K_global_acquired_bits"] for row in shifts])
    y = np.asarray([row["delta_P"] for row in shifts])
    if np.any(np.diff(np.r_[0, x]) <= 0) or np.any(np.diff(y) <= 0):
        return dict(shifts=shifts, status="nonmonotone_shift")
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    residual = np.log(y) - intercept - slope * np.log(x)
    return dict(shifts=shifts, status="ok", slope=float(slope),
                r2_log=float(1 - residual @ residual / (len(y) * np.var(np.log(y)))),
                bits_per_param=float((x @ x) / (x @ y)))


def evaluate_calibration_track(domain, items, policy, *, bootstrap_draws=0):
    """Fit one objective in one domain. Keep the negative control out of the shared width."""
    synthetic = domain == SYNTHETIC
    field, negative = ("B_bits", 0) if synthetic else ("G", PRIVATE)
    active = sorted((r for r in items if r[field] != negative), key=lambda r: r[field])
    controls = [r for r in items if r[field] == negative]
    bits = [r["acquired_bits"] for r in active]
    track = analyze_singleton_global_track(active, bootstrap_draws=bootstrap_draws)
    scales = [c["P_star_global"] for c in track["cells"]]
    primary = differential_shifts(scales, bits)
    contours = []
    for level in track["iso_loss_contours"]:
        points = {p["dataset"]: p["P"] for p in level["points"]}
        result = differential_shifts([points.get(r["dataset"]) for r in active], bits)
        contours.append(dict(ell=level["ell"], **result))
    resolved = [c for c in contours if all(s["delta_P"] is not None for s in c["shifts"])]
    control = analyze_singleton_global_track(controls, bootstrap_draws=bootstrap_draws)["cells"]
    control_passed = False
    if control and control[0]["n_rungs"] >= 8:
        point = control[0]
        if synthetic:
            point["gain_bits_per_res"] = H_0 - point["L_F_cal_min"]
            control_passed = abs(point["gain_bits_per_res"]) <= policy["max_control_gain_bits_per_res"]
        elif primary["status"] == "ok" and point["P_star_global"] is not None:
            point["delta_P"] = point["P_star_global"] - scales[0]
            control_passed = abs(point["delta_P"]) <= policy["max_control_shift_fraction"] * (scales[-1] - scales[0])
    checks = dict(
        complete=bool(items) and all(r["complete"] for r in items),
        acquired=all(v is not None for v in bits) and (
            not synthetic or all(r["truth"]["acquired_fraction"] > 0.98 for r in active)),
        shared_width=track["w_shared"] is not None,
        linear=primary["status"] == "ok" and abs(primary["slope"] - 1) <= policy["slope_tolerance"]
               and primary["r2_log"] >= policy["min_r2"],
        iso_loss=sum(c["status"] == "ok" for c in resolved) > len(resolved) / 2,
        negative_control=control_passed,
    )
    return dict(
        passed=all(checks.values()), checks=checks, w_shared=track["w_shared"],
        levels=[r[field] for r in active], cells=track["cells"], negative_control=control[0] if control else None,
        truth={r["dataset"]: r["truth"] for r in items},
        acquisition="I(Theta; D_M)" if synthetic else "I(Theta; recoded T | original T), upper bound on marginal MI",
        delta_P_star_global=primary, iso_loss_shifts=contours,
        **{("c_syn_global" if synthetic else "c_nat_global"): primary.get("bits_per_param")},
    )
