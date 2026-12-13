"""Structural comparison of a variant fold to its parent, at a known correspondence.

Why this is not a structural alignment problem
==============================================

Every window rung of the ladder preserves length exactly, so residue *i* of the
variant is residue *i* of the parent by construction. The residue correspondence
is therefore **known**, not inferred, and the comparison needs no sequence or
structure alignment and no external aligner. That is a real simplification and
it is also what makes the local measure meaningful: "the window moved" is only a
statement if we know which residues the window is.

Nothing here folds anything. The coordinates come from the project's one
structure instrument, ESMFold2 run through
``scripts/generation/run_structure_evidence.py``, which persists per
folded sequence the selected diffusion sample's CA pLDDT, the full
predicted-aligned-error matrix, pTM and an all-atom PDB. This module reads those
objects and derives three things from them.

The three readouts
==================

``tm_score`` is the TM-score at the identity correspondence: the standard
length-normalised superposition score, maximised over rigid-body superpositions
by the standard iterative-extension heuristic. It is the global similarity and
it carries the main claim.

``window_lddt`` is the local distance difference test restricted to the modified
window: superposition-free, so a window that is locally correct but globally
displaced is not punished twice.

``window_rmsd_flank_superposed`` superimposes on the *unmodified* flanks alone
and reports the window's own RMSD. It is the one readout that asks "given that
the rest of the protein is where it was, did this window stay put".

A confidence number is never a stability number and never a function number.
These three are geometric comparisons of two predicted structures.

``superposed_ca_rmsd`` is the plain whole-chain companion of those three and the
module's one rigid-body superposition exposed on its own. It serves any caller
that holds two equal-length CA traces at a known correspondence, the
structure-diversity intervention's target-versus-donor audit included.
"""

from __future__ import annotations

import os
from pathlib import Path
import tarfile
from typing import Any, Sequence

import numpy as np

SCHEMA_VERSION = "fold_geometry"

THREEDI_ALPHABET: str = "ACDEFGHIKLMNPQRSTVWY"
VOCAB_3DI: int = 20
THREEDI_TO_ID: dict[str, int] = {ch: idx for idx, ch in enumerate(THREEDI_ALPHABET)}
GEOM_FEAT_DIM: int = 18

#: Inclusion radius of the local distance difference test, in angstrom, and its
#: four tolerance thresholds. The published lDDT definition; declared here rather
#: than passed in, because a local score computed at a different radius is a
#: different quantity and would silently become comparable to this one.
LDDT_INCLUSION_RADIUS = 15.0
LDDT_THRESHOLDS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)

#: Pairs closer than this in sequence are excluded from lDDT, as in the published
#: definition: adjacent CA distances are fixed by the backbone geometry and would
#: inflate every score by the same constant.
LDDT_MIN_SEQUENCE_SEPARATION = 1

#: Seed fragment lengths of the TM-score superposition search, as fractions of
#: the chain. The standard heuristic sweeps L, L/2, L/4, ... with every start;
#: the stride below subsamples the starts, which is a cost choice and is declared
#: because it makes the search a lower bound on the true maximum rather than the
#: maximum itself. On a parent and a k-residue variant of it the identity
#: superposition is already near-optimal, so the search refines rather than finds.
TM_SEED_DIVISORS: tuple[int, ...] = (1, 2, 4, 8, 16)
TM_MIN_SEED = 4
TM_MAX_REFINEMENTS = 20


def parse_ca_trace(pdb_text: str) -> np.ndarray:
    """Residue-ordered CA coordinates of the first chain of one PDB.

    Only ATOM records are read, in residue order, and a residue without a CA is
    refused: a missing coordinate would silently drop a row and a column from
    every distance matrix built on it, which is exactly the failure that turns a
    structural comparison into a comparison of two different residue sets.
    """

    order: list[int] = []
    coordinates: dict[int, tuple[float, float, float]] = {}
    chain: str | None = None
    seen: set[int] = set()
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        this_chain = line[21]
        if chain is None:
            chain = this_chain
        if this_chain != chain:
            continue
        number = int(line[22:26])
        if number not in seen:
            seen.add(number)
            order.append(number)
        if line[12:16].strip() != "CA":
            continue
        if number in coordinates:
            continue
        coordinates[number] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    if not order:
        raise ValueError("the PDB carries no ATOM record")
    missing = [number for number in order if number not in coordinates]
    if missing:
        raise ValueError(f"{len(missing)} residues of this PDB carry no CA atom: {missing[:5]}")
    return np.asarray([coordinates[number] for number in order], dtype=np.float64)


def _superpose(mobile: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and translation that take ``mobile`` onto ``reference``.

    Kabsch, with the reflection correction. Returned rather than applied so one
    superposition can be scored on a different residue set than it was fitted on,
    which is what the flank-superposed window RMSD needs.
    """

    if mobile.shape != reference.shape or mobile.ndim != 2 or mobile.shape[1] != 3:
        raise ValueError("superposition needs two equally shaped (n, 3) coordinate sets")
    if mobile.shape[0] < 3:
        raise ValueError("a rigid-body superposition needs at least three points")
    mobile_centre = mobile.mean(axis=0)
    reference_centre = reference.mean(axis=0)
    covariance = (mobile - mobile_centre).T @ (reference - reference_centre)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, sign if sign != 0 else 1.0])
    rotation = vt.T @ correction @ u.T
    translation = reference_centre - rotation @ mobile_centre
    return rotation, translation


def _apply(rotation: np.ndarray, translation: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ rotation.T + translation


def superposed_ca_rmsd(mobile: np.ndarray, reference: np.ndarray) -> float:
    """CA RMSD in angstrom after the optimal rigid-body superposition of the two traces.

    Superposed rather than raw, because a structure's stored frame is arbitrary:
    two copies of one fold in different frames are far apart as coordinate arrays
    and identical as structures. Any reader that is invariant to rigid motion --
    the arena's SE(3) structure reader among them -- sees the superposed number,
    so that is the one that says whether two backbones are different folds.
    """

    mobile = np.asarray(mobile, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if mobile.shape != reference.shape:
        raise ValueError(
            f"a known-correspondence CA RMSD needs two traces of one length; got "
            f"{mobile.shape} and {reference.shape}"
        )
    rotation, translation = _superpose(mobile, reference)
    moved = _apply(rotation, translation, mobile)
    return float(np.sqrt(np.mean(np.sum((moved - reference) ** 2, axis=1))))


def tm_d0(length: int) -> float:
    """The TM-score length-normalising distance, in angstrom.

    The published form, with the small-chain floor the reference implementation
    applies. Below 16 residues the cube root is not defined for this formula at
    all, so the floor is not a tolerance but the definition's own boundary.
    """

    length = int(length)
    if length < 1:
        raise ValueError("d0 needs a positive length")
    if length <= 15:
        return 0.5
    return max(0.5, 1.24 * (length - 15.0) ** (1.0 / 3.0) - 1.8)


def _tm_from_superposition(
    mobile: np.ndarray, reference: np.ndarray, subset: np.ndarray, d0: float
) -> tuple[float, np.ndarray]:
    rotation, translation = _superpose(mobile[subset], reference[subset])
    distances = np.linalg.norm(_apply(rotation, translation, mobile) - reference, axis=1)
    score = float(np.mean(1.0 / (1.0 + (distances / d0) ** 2)))
    return score, distances


def tm_score(mobile: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    """TM-score at the identity residue correspondence.

    ``identity_superposition_tm_score`` is the score of the single superposition
    fitted on every residue; ``tm_score`` is the best the iterative-extension
    search found. Both are returned because the gap between them says how much
    of the comparison rests on the search heuristic rather than on the data.
    """

    mobile = np.asarray(mobile, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if mobile.shape != reference.shape:
        raise ValueError(
            f"a known-correspondence TM-score needs two traces of one length; got "
            f"{mobile.shape[0]} and {reference.shape[0]}"
        )
    length = mobile.shape[0]
    if length < 3:
        raise ValueError("a TM-score needs at least three residues")
    d0 = tm_d0(length)
    everything = np.arange(length)
    best, _ = _tm_from_superposition(mobile, reference, everything, d0)
    identity = best
    seeds: list[np.ndarray] = []
    for divisor in TM_SEED_DIVISORS:
        fragment = max(TM_MIN_SEED, length // divisor)
        if fragment > length:
            continue
        stride = max(1, fragment // 2)
        for start in range(0, length - fragment + 1, stride):
            seeds.append(np.arange(start, start + fragment))
    for seed in seeds:
        subset = seed
        for _ in range(TM_MAX_REFINEMENTS):
            score, distances = _tm_from_superposition(mobile, reference, subset, d0)
            best = max(best, score)
            cutoff = max(d0, 3.0)
            grown = np.flatnonzero(distances < cutoff)
            while grown.size < 3:
                cutoff += 0.5
                grown = np.flatnonzero(distances < cutoff)
            if grown.size == subset.size and np.array_equal(grown, subset):
                break
            subset = grown
    return {
        "tm_score": float(min(1.0, best)),
        "identity_superposition_tm_score": float(min(1.0, identity)),
        "d0_angstrom": float(d0),
        "n_residues": int(length),
        "correspondence": "identity; the window rungs preserve length exactly",
    }


def lddt(
    mobile: np.ndarray,
    reference: np.ndarray,
    *,
    positions: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Local distance difference test over ``positions`` (all residues by default).

    Superposition-free: only distances enter it, so a correct local geometry that
    has been displaced as a rigid body still scores well. The reference structure
    supplies the inclusion set, which is why the parent and not the variant is
    the second argument.
    """

    mobile = np.asarray(mobile, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if mobile.shape != reference.shape:
        raise ValueError("lDDT needs two traces of one length")
    length = mobile.shape[0]
    chosen = np.arange(length) if positions is None else np.asarray(sorted(set(int(p) for p in positions)))
    if chosen.size == 0:
        raise ValueError("lDDT needs at least one position")
    if chosen.min() < 0 or chosen.max() >= length:
        raise ValueError("an lDDT position lies outside the trace")
    reference_distance = np.linalg.norm(reference[:, None, :] - reference[None, :, :], axis=-1)
    mobile_distance = np.linalg.norm(mobile[:, None, :] - mobile[None, :, :], axis=-1)
    separation = np.abs(np.arange(length)[:, None] - np.arange(length)[None, :])
    included = (reference_distance < LDDT_INCLUSION_RADIUS) & (
        separation > LDDT_MIN_SEQUENCE_SEPARATION
    )
    rows = included[chosen]
    n_pairs = int(rows.sum())
    if n_pairs == 0:
        raise ValueError(
            "no residue pair falls inside the lDDT inclusion radius for these "
            "positions; a local score over an empty pair set is refused"
        )
    deviation = np.abs(mobile_distance[chosen] - reference_distance[chosen])[rows]
    preserved = [float(np.mean(deviation <= threshold)) for threshold in LDDT_THRESHOLDS]
    return {
        "lddt": float(np.mean(preserved)),
        "per_threshold": {str(t): value for t, value in zip(LDDT_THRESHOLDS, preserved)},
        "n_positions": int(chosen.size),
        "n_pairs": n_pairs,
        "inclusion_radius_angstrom": LDDT_INCLUSION_RADIUS,
    }


def window_rmsd_flank_superposed(
    mobile: np.ndarray, reference: np.ndarray, *, start: int, stop: int
) -> dict[str, Any]:
    """The window's RMSD after superposing on the unmodified flanks alone.

    The flanks are what the two structures genuinely share, so fitting on them
    and measuring the window is the one readout that separates "the window moved"
    from "the whole chain is in a different frame". Reported in angstrom beside
    the flank RMSD itself, because a window displacement read against a flank fit
    that did not converge is not a window displacement.
    """

    mobile = np.asarray(mobile, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if mobile.shape != reference.shape:
        raise ValueError("a flank-superposed window RMSD needs two traces of one length")
    length = mobile.shape[0]
    start, stop = int(start), int(stop)
    if not 0 <= start < stop <= length:
        raise ValueError(f"window [{start}, {stop}) is not inside a {length}-residue trace")
    flank = np.concatenate([np.arange(0, start), np.arange(stop, length)])
    if flank.size < 3:
        raise ValueError("the flanks carry fewer than three residues to superpose on")
    rotation, translation = _superpose(mobile[flank], reference[flank])
    moved = _apply(rotation, translation, mobile)
    window = np.arange(start, stop)
    return {
        "window_rmsd_flank_superposed_angstrom": float(
            np.sqrt(np.mean(np.sum((moved[window] - reference[window]) ** 2, axis=1)))
        ),
        "flank_rmsd_angstrom": float(
            np.sqrt(np.mean(np.sum((moved[flank] - reference[flank]) ** 2, axis=1)))
        ),
        "n_flank_residues": int(flank.size),
        "n_window_residues": int(window.size),
    }


def encode_3di_sequence(three_di: str) -> np.ndarray:
    """Encode a 20-letter Foldseek 3Di string into uint8 indices in [0, 19]."""
    s = three_di.strip().upper()
    if not s:
        raise ValueError("Cannot encode empty 3Di sequence")
    out = np.empty(len(s), dtype=np.uint8)
    for idx, ch in enumerate(s):
        out[idx] = THREEDI_TO_ID.get(ch, 0)
    return out


def compute_virtual_cb(coords_ncaco: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute ideal virtual C_beta coordinates from (L, >=3, 3) [N, CA, C, ...] backbone coordinates."""
    arr = np.asarray(coords_ncaco, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] < 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected coords of shape (L, >=3, 3), got {arr.shape}")
    n_xyz = arr[:, 0, :]
    ca_xyz = arr[:, 1, :]
    c_xyz = arr[:, 2, :]
    valid = np.isfinite(n_xyz).all(axis=1) & np.isfinite(ca_xyz).all(axis=1) & np.isfinite(c_xyz).all(axis=1)
    cb = np.zeros_like(ca_xyz, dtype=np.float32)
    if np.any(valid):
        b = ca_xyz[valid] - n_xyz[valid]
        c = c_xyz[valid] - ca_xyz[valid]
        a = np.cross(b, c)
        cb[valid] = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca_xyz[valid]
    return cb, valid.astype(np.bool_)


def _dihedral_angles(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Vectorized dihedral angle (radians) for batches of 4 points (N, 3)."""
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1, axis=-1, keepdims=True)
    b1_u = b1 / np.maximum(b1_norm, 1e-8)
    v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_u, v) * w, axis=-1)
    return np.arctan2(y, x)


def compute_backbone_geom_features(
    cb_coords: np.ndarray,
    cb_mask: np.ndarray,
    coords_ncaco: np.ndarray | None = None,
) -> np.ndarray:
    """Compute rotation/translation-invariant (L, GEOM_FEAT_DIM=18) float32 residue features."""
    cb = np.asarray(cb_coords, dtype=np.float32)
    mask = np.asarray(cb_mask, dtype=np.bool_)
    seq_len = int(cb.shape[0])
    feats = np.zeros((seq_len, GEOM_FEAT_DIM), dtype=np.float32)
    if seq_len == 0:
        return feats

    safe_cb = np.where(mask[:, None], cb, 0.0)
    offsets = (-4, -3, -2, -1, 1, 2, 3, 4)
    for col, k in enumerate(offsets):
        if abs(k) >= seq_len:
            continue
        if k > 0:
            pair_ok = mask[:-k] & mask[k:]
            dist = np.linalg.norm(safe_cb[:-k] - safe_cb[k:], axis=-1)
            feats[:-k, col] = np.where(pair_ok, 1.0 / (1.0 + dist / 8.0), 0.0)
        else:
            s = -k
            pair_ok = mask[s:] & mask[:-s]
            dist = np.linalg.norm(safe_cb[s:] - safe_cb[:-s], axis=-1)
            feats[s:, col] = np.where(pair_ok, 1.0 / (1.0 + dist / 8.0), 0.0)

    if coords_ncaco is not None and coords_ncaco.shape[0] == seq_len and coords_ncaco.shape[1] >= 3 and seq_len >= 2:
        n_xyz = np.asarray(coords_ncaco[:, 0, :], dtype=np.float64)
        ca_xyz = np.asarray(coords_ncaco[:, 1, :], dtype=np.float64)
        c_xyz = np.asarray(coords_ncaco[:, 2, :], dtype=np.float64)
        ncac_ok = (
            np.isfinite(n_xyz).all(axis=1)
            & np.isfinite(ca_xyz).all(axis=1)
            & np.isfinite(c_xyz).all(axis=1)
        )
        phi_ok = ncac_ok[:-1] & ncac_ok[1:]
        if np.any(phi_ok):
            phi = _dihedral_angles(c_xyz[:-1][phi_ok], n_xyz[1:][phi_ok], ca_xyz[1:][phi_ok], c_xyz[1:][phi_ok])
            idx = np.flatnonzero(phi_ok) + 1
            feats[idx, 8] = np.sin(phi).astype(np.float32)
            feats[idx, 9] = np.cos(phi).astype(np.float32)
        psi_ok = ncac_ok[:-1] & ncac_ok[1:]
        if np.any(psi_ok):
            psi = _dihedral_angles(n_xyz[:-1][psi_ok], ca_xyz[:-1][psi_ok], c_xyz[:-1][psi_ok], n_xyz[1:][psi_ok])
            idx = np.flatnonzero(psi_ok)
            feats[idx, 10] = np.sin(psi).astype(np.float32)
            feats[idx, 11] = np.cos(psi).astype(np.float32)
        if np.any(phi_ok):
            omega = _dihedral_angles(ca_xyz[:-1][phi_ok], c_xyz[:-1][phi_ok], n_xyz[1:][phi_ok], ca_xyz[1:][phi_ok])
            idx = np.flatnonzero(phi_ok) + 1
            feats[idx, 12] = np.sin(omega).astype(np.float32)
            feats[idx, 13] = np.cos(omega).astype(np.float32)

    if seq_len >= 7 and int(mask.sum()) >= 2:
        diff = safe_cb[:, None, :] - safe_cb[None, :, :]
        dmat = np.linalg.norm(diff, axis=-1)
        ii, jj = np.indices((seq_len, seq_len))
        nonlocal_valid = (np.abs(ii - jj) >= 6) & mask[:, None] & mask[None, :]
        for c_idx, cutoff in enumerate((8.0, 12.0, 16.0)):
            cnt = ((dmat < cutoff) & nonlocal_valid).sum(axis=-1).astype(np.float32)
            feats[:, 14 + c_idx] = np.clip(cnt / 16.0, 0.0, 2.0)

    feats[:, 17] = mask.astype(np.float32)
    return feats


def discretize_local_3di_fallback(
    cb_coords: np.ndarray,
    cb_mask: np.ndarray,
) -> str:
    """Deterministic 20-state geometric fallback tokenizer when Foldseek binary is not used."""
    feats = compute_backbone_geom_features(cb_coords, cb_mask, coords_ncaco=None)
    score = (
        4.0 * feats[:, 5]
        + 6.0 * feats[:, 6]
        + 5.0 * feats[:, 7]
        + 5.0 * feats[:, 14]
    )
    bins = np.clip(np.floor(score * 2.0).astype(np.int64), 0, VOCAB_3DI - 1)
    return "".join(THREEDI_ALPHABET[int(b)] for b in bins)


def ensure_foldseek_binary(
    tarball_path: Path,
    scratch_dir: Path = Path("/tmp/foldseek_tool"),
) -> Path:
    """Extract Foldseek binary from tarball into scratch_dir if not already extracted."""
    binary = scratch_dir / "foldseek/bin/foldseek"
    if binary.is_file() and os.access(binary, os.X_OK):
        return binary
    if not tarball_path.is_file():
        raise FileNotFoundError(f"Foldseek tarball not found: {tarball_path}")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball_path, "r:gz") as tf:
        tf.extractall(scratch_dir)
    if not binary.is_file():
        raise FileNotFoundError(f"Expected Foldseek binary at {binary} after extracting {tarball_path}")
    return binary


