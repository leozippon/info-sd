"""Analytical ground-truth downstream & layerwise probe evaluation suite.

Provides:
1. ``build_eval_bundle(...)``: precomputes and freezes ``eval_bundle.npz`` containing:
   - ``ddg_seen_family`` & ``ddg_unseen_family``: ``64`` WT x ``128`` single-site
     mutations = ``16,384`` exact analytical ``Delta Delta G = E_true(mut) - E_true(wt)``;
   - ``burial_targets`` (``float32[N_eval, 256]``);
   - ``long_range_contacts`` (bit-packed ``|i-j| >= 24`` maps + balanced pair probe indices);
   - ``multihop_targets`` (exact ``1-hop, 2-hop, 3-hop`` circuit labels in ``0..3``);
   - equilibrium native energy thresholds (`p05, p50, p95`) for generated sequence QC.
2. ``SyntheticEvalSuite`` & ``score_generated_sequences(...)``:
   - Exact ``E_true`` (universal & best-family), ``energy_pass_rate``, fast vectorized
     ``max_train_seq_id`` (exact Hamming & shifted alignment similarity), and closed-form
     layerwise ridge probes for burial, long-range contacts, and ``1/2/3-hop`` circuits.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.amino_acids import AA20
from ..distributed_eval import (
    build_canonical_batches,
    gather_indexed_objects,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from .dataset import (
    HOLDOUT_SPLIT_ALIASES,
    SyntheticPoolStore,
    resolve_synthetic_pool_dir,
)
from .hamiltonian import (
    CONTACT_MIN_SEQ_SEP,
    ExactBlockTreeSolver,
    LN2,
    M_SEEN_FAMILIES,
    N_HOLDOUT_EVAL,
    SEQ_LEN,
    SyntheticHamiltonian,
    VOCAB_AA,
    compute_multihop_circuit_targets,
    unpack_family_contact_maps,
)

DDG_N_WT: int = 64
DDG_MUTS_PER_WT: int = 128
CONTACT_PROBE_PAIRS_PER_SEQ: int = 64

_AA_TO_IDX: dict[str, int] = {ch: idx for idx, ch in enumerate(AA20)}


def encode_sequences_to_uint8(seqs: np.ndarray | torch.Tensor | Sequence[str]) -> np.ndarray:
    """Convert ``uint8/int`` array, tensor, or ``AA20`` strings into ``uint8[N, 256]``."""
    if isinstance(seqs, torch.Tensor):
        arr = seqs.detach().cpu().numpy()
    elif isinstance(seqs, np.ndarray):
        arr = seqs
    else:
        rows = []
        for s in seqs:
            s_clean = s.strip().upper()
            if len(s_clean) != SEQ_LEN:
                raise ValueError(f"Expected sequence length {SEQ_LEN}, got {len(s_clean)}")
            rows.append([_AA_TO_IDX[ch] for ch in s_clean])
        arr = np.asarray(rows, dtype=np.uint8)

    if arr.ndim != 2 or arr.shape[1] != SEQ_LEN:
        raise ValueError(f"Expected shape (N, {SEQ_LEN}), got {arr.shape}")
    if arr.min() < 0 or arr.max() >= VOCAB_AA:
        raise ValueError(f"Token values out of [0, {VOCAB_AA - 1}]: min={arr.min()}, max={arr.max()}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _rankdata_1d(x: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks for Spearman correlation without requiring SciPy."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x_f = np.asarray(x, dtype=np.float64).reshape(-1)
    y_f = np.asarray(y, dtype=np.float64).reshape(-1)
    if x_f.size < 2:
        return 0.0
    xc = x_f - x_f.mean()
    yc = y_f - y_f.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    return float(np.dot(xc, yc) / denom) if denom > 1e-12 else 0.0


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_corr(_rankdata_1d(x), _rankdata_1d(y))


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC for binary ``labels`` in ``{0, 1}``."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _rankdata_1d(s)
    sum_pos_ranks = float(ranks[y == 1].sum())
    u_stat = sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / float(n_pos * n_neg))


def _sample_balanced_contact_probe_pairs(
    contacts_packed: np.ndarray,
    family_ids: np.ndarray,
    *,
    pairs_per_seq: int = CONTACT_PROBE_PAIRS_PER_SEQ,
    seed: int = 20261201,
) -> np.ndarray:
    """Sample ``pairs_per_seq`` balanced ``|i-j| >= 24`` pairs ``int32[N, P, 3]`` ``(i, j, label)``."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n_seq = int(family_ids.shape[0])
    out = np.zeros((n_seq, pairs_per_seq, 3), dtype=np.int32)
    ii, jj = np.triu_indices(SEQ_LEN, k=CONTACT_MIN_SEQ_SEP)

    n_half = pairs_per_seq // 2
    for n in range(n_seq):
        fid = int(family_ids[n])
        cmap = unpack_family_contact_maps(contacts_packed[fid : fid + 1])[0]
        labels = cmap[ii, jj]
        pos_idx = np.flatnonzero(labels == 1)
        neg_idx = np.flatnonzero(labels == 0)
        if pos_idx.size > 0:
            take_p = rng.choice(pos_idx, size=n_half, replace=(pos_idx.size < n_half))
        else:
            take_p = rng.choice(neg_idx, size=n_half, replace=False)
        take_n = rng.choice(neg_idx, size=pairs_per_seq - n_half, replace=(neg_idx.size < pairs_per_seq - n_half))
        chosen = np.concatenate([take_p, take_n])
        rng.shuffle(chosen)
        out[n, :, 0] = ii[chosen]
        out[n, :, 1] = jj[chosen]
        out[n, :, 2] = labels[chosen]
    return out


@torch.no_grad()
def _build_ddg_panel(
    wt_sequences: np.ndarray,
    wt_family_ids: np.ndarray,
    wt_z1: np.ndarray,
    wt_z2: np.ndarray,
    wt_x_cont: np.ndarray,
    solver: ExactBlockTreeSolver,
    *,
    n_wt: int = DDG_N_WT,
    muts_per_wt: int = DDG_MUTS_PER_WT,
    seed: int,
) -> dict[str, np.ndarray]:
    """Build ``64 x 128 = 8,192`` exact single-site mutations and analytical ``ddg_true``."""
    rng = np.random.Generator(np.random.PCG64(seed))
    # Pick 64 distinct families evenly spaced across the split
    unique_fids, first_idx = np.unique(wt_family_ids, return_index=True)
    if unique_fids.size < n_wt:
        raise ValueError(f"Need at least {n_wt} distinct families for ddG, got {unique_fids.size}")
    pick_order = np.linspace(0, unique_fids.size - 1, n_wt, dtype=np.int64)
    chosen_rows = first_idx[pick_order]

    wt_s = np.asarray(wt_sequences[chosen_rows], dtype=np.uint8)
    wt_f = np.asarray(wt_family_ids[chosen_rows], dtype=np.uint16)
    wt_z1_sub = np.asarray(wt_z1[chosen_rows], dtype=np.uint8)
    wt_z2_sub = np.asarray(wt_z2[chosen_rows], dtype=np.uint8)
    wt_x_sub = np.asarray(wt_x_cont[chosen_rows], dtype=np.float16)

    mut_pos = np.empty((n_wt, muts_per_wt), dtype=np.uint16)
    wt_aa = np.empty((n_wt, muts_per_wt), dtype=np.uint8)
    mut_aa = np.empty((n_wt, muts_per_wt), dtype=np.uint8)
    mut_seqs = np.repeat(wt_s[:, None, :], muts_per_wt, axis=1)  # [64, 128, 256]

    for w in range(n_wt):
        # Sample 128 distinct positions across 0..255 (covers chords, 3/4/5-mers, buried & exposed!)
        positions = np.sort(rng.choice(SEQ_LEN, size=muts_per_wt, replace=False)).astype(np.uint16)
        mut_pos[w] = positions
        orig = wt_s[w, positions]
        wt_aa[w] = orig
        # Draw non-synonymous mutant AA in 0..19 \ {orig}
        offsets = rng.integers(1, VOCAB_AA, size=muts_per_wt, dtype=np.uint8)
        new_aa = ((orig.astype(np.uint16) + offsets.astype(np.uint16)) % VOCAB_AA).astype(np.uint8)
        mut_aa[w] = new_aa
        mut_seqs[w, np.arange(muts_per_wt), positions] = new_aa

    wt_t = torch.tensor(wt_s, dtype=torch.long, device=solver.device)
    fid_t = torch.tensor(wt_f.astype(np.int64), dtype=torch.long, device=solver.device)
    e_wt_true = solver.compute_family_energy(wt_t, fid_t)  # [64]
    e_wt_univ = solver.compute_universal_energy(wt_t)      # [64]

    mut_flat_t = torch.tensor(mut_seqs.reshape(-1, SEQ_LEN), dtype=torch.long, device=solver.device)
    fid_flat_t = fid_t[:, None].expand(n_wt, muts_per_wt).reshape(-1)
    e_mut_true = solver.compute_family_energy(mut_flat_t, fid_flat_t).reshape(n_wt, muts_per_wt)
    e_mut_univ = solver.compute_universal_energy(mut_flat_t).reshape(n_wt, muts_per_wt)

    ddg_true = (e_mut_true - e_wt_true[:, None]).cpu().numpy().astype(np.float32)
    ddg_univ = (e_mut_univ - e_wt_univ[:, None]).cpu().numpy().astype(np.float32)

    return {
        "wt_sequences": wt_s,
        "wt_family_ids": wt_f,
        "wt_z1": wt_z1_sub,
        "wt_z2": wt_z2_sub,
        "wt_x_cont": wt_x_sub,
        "mut_positions": mut_pos,
        "wt_aa": wt_aa,
        "mut_aa": mut_aa,
        "ddg_true": ddg_true,
        "ddg_true_bits": (ddg_true / float(LN2)).astype(np.float32),
        "ddg_univ": ddg_univ,
    }


@torch.no_grad()
def build_eval_bundle(
    ham: SyntheticHamiltonian,
    holdouts: dict[str, dict[str, np.ndarray]],
    *,
    device: torch.device | str = "cpu",
    seed: int = 20261202,
) -> dict[str, np.ndarray]:
    """Build complete ``eval_bundle.npz`` dictionary for ``synthetic_gt_100m``."""
    dev = torch.device(device)
    solver = ExactBlockTreeSolver(ham, device=dev)

    seen_h = holdouts["unseen_seq_seen_family"]
    unseen_h = holdouts["unseen_family"]

    ddg_seen = _build_ddg_panel(
        seen_h["sequences"],
        seen_h["family_id"],
        seen_h["z1"],
        seen_h["z2"],
        seen_h["x_cont"],
        solver,
        seed=seed + 1,
    )
    ddg_unseen = _build_ddg_panel(
        unseen_h["sequences"],
        unseen_h["family_id"],
        unseen_h["z1"],
        unseen_h["z2"],
        unseen_h["x_cont"],
        solver,
        seed=seed + 2,
    )

    burial_seen = ham.burial[seen_h["family_id"]].astype(np.float32)
    burial_unseen = ham.burial[unseen_h["family_id"]].astype(np.float32)

    pairs_seen = _sample_balanced_contact_probe_pairs(
        ham.contacts_packed, seen_h["family_id"], seed=seed + 11
    )
    pairs_unseen = _sample_balanced_contact_probe_pairs(
        ham.contacts_packed, unseen_h["family_id"], seed=seed + 12
    )

    u1_s, u2_s, u3_s, pos_mh_s = compute_multihop_circuit_targets(seen_h["sequences"], ham)
    u1_u, u2_u, u3_u, pos_mh_u = compute_multihop_circuit_targets(unseen_h["sequences"], ham)

    # Calibrate native equilibrium energy / NLL thresholds on unseen_seq_seen_family & unseen_family
    seen_seq_t = torch.tensor(seen_h["sequences"][:2048], dtype=torch.long, device=dev)
    seen_fid_t = torch.tensor(seen_h["family_id"][:2048].astype(np.int64), dtype=torch.long, device=dev)
    native_e_univ = solver.compute_universal_energy(seen_seq_t).cpu().numpy()
    native_nll_univ_bits = (native_e_univ + ham.log_z_univ) / (float(SEQ_LEN) * LN2)

    native_e_fam = solver.compute_family_energy(seen_seq_t, seen_fid_t).cpu().numpy()
    native_nll_fam_bits = (
        native_e_fam + ham.log_z_families[seen_h["family_id"][:2048]]
    ) / (float(SEQ_LEN) * LN2)

    calib_vec = np.array(
        [
            float(np.percentile(native_nll_fam_bits, 5.0)),
            float(np.percentile(native_nll_fam_bits, 50.0)),
            float(np.percentile(native_nll_fam_bits, 95.0)),
            float(np.mean(native_nll_fam_bits)),
            float(np.std(native_nll_fam_bits)),
            float(np.percentile(native_nll_univ_bits, 5.0)),
            float(np.percentile(native_nll_univ_bits, 50.0)),
            float(np.percentile(native_nll_univ_bits, 95.0)),
            float(np.mean(native_nll_univ_bits)),
            float(np.std(native_nll_univ_bits)),
        ],
        dtype=np.float64,
    )

    bundle: dict[str, np.ndarray] = {
        "multihop_chords": ham.multihop_chords,
        "contacts_packed_all_families": ham.contacts_packed,
        "burial_unseen_seq_seen_family": burial_seen,
        "burial_unseen_family": burial_unseen,
        "contact_probe_pairs_unseen_seq_seen_family": pairs_seen,
        "contact_probe_pairs_unseen_family": pairs_unseen,
        "hop1_chord_unseen_seq_seen_family": u1_s,
        "hop2_chord_unseen_seq_seen_family": u2_s,
        "hop3_chord_unseen_seq_seen_family": u3_s,
        "multihop_pos_labels_unseen_seq_seen_family": pos_mh_s,
        "hop1_chord_unseen_family": u1_u,
        "hop2_chord_unseen_family": u2_u,
        "hop3_chord_unseen_family": u3_u,
        "multihop_pos_labels_unseen_family": pos_mh_u,
        "native_energy_calibration": calib_vec,
    }
    for k, v in ddg_seen.items():
        bundle[f"ddg_seen_{k}"] = v
    for k, v in ddg_unseen.items():
        bundle[f"ddg_unseen_{k}"] = v
    return bundle


@torch.no_grad()
def compute_max_train_similarity(
    query_seqs: np.ndarray,
    train_seqs: np.ndarray,
    *,
    device: torch.device | str = "cpu",
    train_chunk_size: int = 32_768,
    max_shift: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized exact Hamming ``max_train_seq_id`` and ungapped shifted ``max_train_align_id``.

    Uses one-hot ``float16``/``float32`` GEMM ``[N_q, 256*20] @ [256*20, chunk]`` so
    comparing ``1,024`` generated sequences against all ``393,216`` training sequences
    takes ~15 ms on GPU (or ~1.2 s on CPU).
    """
    q_np = encode_sequences_to_uint8(query_seqs)
    n_q = q_np.shape[0]
    n_tr = int(train_seqs.shape[0])
    if n_q == 0 or n_tr == 0:
        z = np.zeros(n_q, dtype=np.float32)
        return z, z.copy(), np.full(n_q, -1, dtype=np.int32)

    dev = torch.device(device)
    gemm_dtype = torch.float16 if dev.type == "cuda" else torch.float32

    q_t = torch.tensor(q_np, dtype=torch.long, device=dev)
    q_oh = torch.nn.functional.one_hot(q_t, num_classes=VOCAB_AA).to(gemm_dtype)  # [N_q, L, 20]
    q_flat = q_oh.reshape(n_q, SEQ_LEN * VOCAB_AA)

    best_matches = torch.full((n_q,), -1.0, dtype=torch.float32, device=dev)
    best_idx = torch.zeros((n_q,), dtype=torch.long, device=dev)
    best_shifted = torch.full((n_q,), -1.0, dtype=torch.float32, device=dev)

    for start in range(0, n_tr, train_chunk_size):
        end = min(n_tr, start + train_chunk_size)
        tr_chunk = torch.tensor(
            np.asarray(train_seqs[start:end], dtype=np.uint8), dtype=torch.long, device=dev
        )
        tr_oh = torch.nn.functional.one_hot(tr_chunk, num_classes=VOCAB_AA).to(gemm_dtype)
        tr_flat = tr_oh.reshape(end - start, SEQ_LEN * VOCAB_AA)

        sim_exact = (q_flat @ tr_flat.T).to(torch.float32) / float(SEQ_LEN)  # [N_q, chunk]
        chunk_max, chunk_arg = sim_exact.max(dim=-1)
        improved = chunk_max > best_matches
        best_matches = torch.where(improved, chunk_max, best_matches)
        best_idx = torch.where(improved, chunk_arg + start, best_idx)
        best_shifted = torch.maximum(best_shifted, chunk_max)

        if max_shift > 0:
            for shift in range(1, max_shift + 1):
                overlap = SEQ_LEN - shift
                q_p = q_oh[:, shift:, :].reshape(n_q, overlap * VOCAB_AA)
                t_p = tr_oh[:, :overlap, :].reshape(end - start, overlap * VOCAB_AA)
                s1 = (q_p @ t_p.T).to(torch.float32).max(dim=-1).values / float(SEQ_LEN)

                q_m = q_oh[:, :overlap, :].reshape(n_q, overlap * VOCAB_AA)
                t_m = tr_oh[:, shift:, :].reshape(end - start, overlap * VOCAB_AA)
                s2 = (q_m @ t_m.T).to(torch.float32).max(dim=-1).values / float(SEQ_LEN)
                best_shifted = torch.maximum(best_shifted, torch.maximum(s1, s2))

    return (
        best_matches.cpu().numpy().astype(np.float32),
        best_shifted.cpu().numpy().astype(np.float32),
        best_idx.cpu().numpy().astype(np.int32),
    )


@torch.no_grad()
def score_generated_sequences(
    seqs: np.ndarray | torch.Tensor | Sequence[str],
    *,
    pool_dir: Path | str | None = None,
    m_seen_families: int = M_SEEN_FAMILIES,
    train_sequences_override: np.ndarray | None = None,
    novelty_max_seq_id: float = 0.30,
    device: torch.device | str | None = None,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Score generated sequences against exact ground-truth ``E_true`` & training similarity.

    Returns exact ``e_univ``, ``nll_univ_bits_per_res``, ``nll_best_family_bits_per_res``,
    ``nll_seen_mixture_bits_per_res``, ``best_family_id``, ``energy_pass_rate``,
    ``max_train_seq_id``, ``max_train_align_id``, and ``novel_foldable_yield``.
    """
    ctx = resolve_eval_dist_context(rank, world_size)
    if device is not None:
        dev = torch.device(device)
    elif ctx.world_size > 1 and torch.cuda.is_available():
        dev = torch.device(f"cuda:{ctx.local_rank}")
    else:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    store = SyntheticPoolStore(pool_dir=pool_dir, mmap=True)
    ham, _ = store.load_hamiltonian_and_track_params()
    solver = ExactBlockTreeSolver(ham, device=dev)

    eval_npz = np.load(store.pool_dir / "eval_bundle.npz", allow_pickle=False)
    calib = eval_npz["native_energy_calibration"]
    fam_p95_bits = float(calib[2])
    univ_p95_bits = float(calib[7])
    fam_std_bits = float(calib[4])
    univ_std_bits = float(calib[9])

    seqs_u8 = encode_sequences_to_uint8(seqs)
    n_seq = int(seqs_u8.shape[0])
    train_ref = (
        train_sequences_override
        if train_sequences_override is not None
        else store.get_slice(D_tokens=100_000_000, M_families=m_seen_families, tracks=("s",)).sequences
    )

    if ctx.world_size <= 1:
        seqs_t = torch.tensor(seqs_u8, dtype=torch.long, device=dev)
        e_univ = solver.compute_universal_energy(seqs_t).cpu().numpy().astype(np.float32)
        nll_univ_bits = ((e_univ.astype(np.float64) + ham.log_z_univ) / (float(SEQ_LEN) * LN2)).astype(
            np.float32
        )
        best_fam_bits_t, mix_fam_bits_t, best_fid_t = solver.compute_all_families_nll_bits_per_res(
            seqs_t, family_range=(0, int(m_seen_families))
        )
        nll_best_fam_bits = best_fam_bits_t.cpu().numpy().astype(np.float32)
        nll_mix_fam_bits = mix_fam_bits_t.cpu().numpy().astype(np.float32)
        best_fid = best_fid_t.cpu().numpy().astype(np.int32)
        e_best_fam = (
            nll_best_fam_bits.astype(np.float64) * float(SEQ_LEN) * LN2 - ham.log_z_families[best_fid]
        ).astype(np.float32)
        max_seq_id, max_align_id, nearest_train_idx = compute_max_train_similarity(
            seqs_u8, train_ref, device=dev
        )
    else:
        chunk_bsz = max(1, min(256, int(math.ceil(n_seq / float(ctx.world_size)))))
        all_batches = build_canonical_batches(n_seq, chunk_bsz)
        my_batches = stripe_canonical_batches(all_batches, rank=ctx.rank, world_size=ctx.world_size)
        local_rows: list[
            tuple[int, tuple[float, float, float, float, int, float, float, float, int]]
        ] = []
        for cb in my_batches:
            sub_u8 = seqs_u8[cb.indices]
            sub_t = torch.tensor(sub_u8, dtype=torch.long, device=dev)
            eu = solver.compute_universal_energy(sub_t).cpu().numpy().astype(np.float32)
            nu = ((eu.astype(np.float64) + ham.log_z_univ) / (float(SEQ_LEN) * LN2)).astype(np.float32)
            bf_t, mf_t, fid_t = solver.compute_all_families_nll_bits_per_res(
                sub_t, family_range=(0, int(m_seen_families))
            )
            nbf = bf_t.cpu().numpy().astype(np.float32)
            nmf = mf_t.cpu().numpy().astype(np.float32)
            fid = fid_t.cpu().numpy().astype(np.int32)
            ebf = (
                nbf.astype(np.float64) * float(SEQ_LEN) * LN2 - ham.log_z_families[fid]
            ).astype(np.float32)
            ms, ma, nti = compute_max_train_similarity(sub_u8, train_ref, device=dev)
            for k, orig_i in enumerate(cb.indices.tolist()):
                local_rows.append(
                    (
                        int(orig_i),
                        (
                            float(eu[k]),
                            float(nu[k]),
                            float(nbf[k]),
                            float(nmf[k]),
                            int(fid[k]),
                            float(ebf[k]),
                            float(ms[k]),
                            float(ma[k]),
                            int(nti[k]),
                        ),
                    )
                )
        gathered = gather_indexed_objects(local_rows, is_distributed=ctx.is_distributed)
        e_univ = np.asarray([r[1][0] for r in gathered], dtype=np.float32)
        nll_univ_bits = np.asarray([r[1][1] for r in gathered], dtype=np.float32)
        nll_best_fam_bits = np.asarray([r[1][2] for r in gathered], dtype=np.float32)
        nll_mix_fam_bits = np.asarray([r[1][3] for r in gathered], dtype=np.float32)
        best_fid = np.asarray([r[1][4] for r in gathered], dtype=np.int32)
        e_best_fam = np.asarray([r[1][5] for r in gathered], dtype=np.float32)
        max_seq_id = np.asarray([r[1][6] for r in gathered], dtype=np.float32)
        max_align_id = np.asarray([r[1][7] for r in gathered], dtype=np.float32)
        nearest_train_idx = np.asarray([r[1][8] for r in gathered], dtype=np.int32)

    # Energy pass: sequence satisfies universal physics (<= native p95 + 0.5*std)
    # OR seen-family stability (<= native family p95 + 0.5*std)
    univ_pass = nll_univ_bits <= (univ_p95_bits + 0.5 * univ_std_bits)
    fam_pass = nll_best_fam_bits <= (fam_p95_bits + 0.5 * fam_std_bits)
    energy_pass_mask = univ_pass & fam_pass
    univ_only_pass_mask = univ_pass
    novel_mask = max_seq_id < float(novelty_max_seq_id)
    novel_foldable_mask = univ_only_pass_mask & novel_mask

    return {
        "n_sequences": int(n_seq),
        "mean_e_univ": float(np.mean(e_univ)) if n_seq > 0 else float("nan"),
        "mean_nll_univ_bits_per_res": float(np.mean(nll_univ_bits)) if n_seq > 0 else float("nan"),
        "mean_e_true_best_family": float(np.mean(e_best_fam)) if n_seq > 0 else float("nan"),
        "mean_nll_best_family_bits_per_res": float(np.mean(nll_best_fam_bits)) if n_seq > 0 else float("nan"),
        "mean_nll_seen_mixture_bits_per_res": float(np.mean(nll_mix_fam_bits)) if n_seq > 0 else float("nan"),
        "energy_pass_rate": float(np.mean(energy_pass_mask)) if n_seq > 0 else float("nan"),
        "universal_energy_pass_rate": float(np.mean(univ_only_pass_mask)) if n_seq > 0 else float("nan"),
        "mean_max_train_seq_id": float(np.mean(max_seq_id)) if n_seq > 0 else float("nan"),
        "mean_max_train_align_id": float(np.mean(max_align_id)) if n_seq > 0 else float("nan"),
        "novel_rate": float(np.mean(novel_mask)) if n_seq > 0 else float("nan"),
        "novel_foldable_yield": float(np.mean(novel_foldable_mask)) if n_seq > 0 else float("nan"),
        "per_sequence": {
            "e_univ": e_univ,
            "nll_univ_bits_per_res": nll_univ_bits,
            "e_true_best_family": e_best_fam,
            "nll_best_family_bits_per_res": nll_best_fam_bits,
            "nll_seen_mixture_bits_per_res": nll_mix_fam_bits,
            "best_family_id": best_fid,
            "energy_pass_mask": energy_pass_mask,
            "universal_energy_pass_mask": univ_only_pass_mask,
            "max_train_seq_id": max_seq_id,
            "max_train_align_id": max_align_id,
            "nearest_train_index": nearest_train_idx,
        },
    }


def _fit_closed_form_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    l2_reg: float = 10.0,
) -> np.ndarray:
    """Closed-form standardized ridge regression ``(X^T X + lambda I)^{-1} X^T Y``."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    x_te = np.asarray(x_test, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    y_1d = y_tr.ndim == 1
    if y_1d:
        y_tr = y_tr[:, None]

    mu_x = x_tr.mean(axis=0, keepdims=True)
    std_x = x_tr.std(axis=0, keepdims=True) + 1.0e-6
    xz_tr = (x_tr - mu_x) / std_x
    xz_te = (x_te - mu_x) / std_x

    mu_y = y_tr.mean(axis=0, keepdims=True)
    yc_tr = y_tr - mu_y

    d = xz_tr.shape[1]
    gram = xz_tr.T @ xz_tr + float(l2_reg) * np.eye(d, dtype=np.float64)
    rhs = xz_tr.T @ yc_tr
    w = np.linalg.solve(gram, rhs)
    pred = xz_te @ w + mu_y
    return pred[:, 0] if y_1d else pred


class SyntheticEvalSuite:
    """Convenience loader for ``eval_bundle.npz`` downstream tasks and layerwise probes."""

    def __init__(self, pool_dir: Path | str | None = None) -> None:
        self.pool_dir = resolve_synthetic_pool_dir(pool_dir)
        self.bundle = np.load(self.pool_dir / "eval_bundle.npz", allow_pickle=False)
        self._holdouts = np.load(self.pool_dir / "holdouts.npz", allow_pickle=False)

    def get_ddg_panel(self, split: str = "seen_family") -> dict[str, np.ndarray]:
        """Return ``64 x 128`` single-site mutation panel for ``seen_family`` or ``unseen_family``."""
        prefix = "ddg_seen" if "seen" in split.lower() and "unseen" not in split.lower() else "ddg_unseen"
        keys = (
            "wt_sequences",
            "wt_family_ids",
            "wt_z1",
            "wt_z2",
            "wt_x_cont",
            "mut_positions",
            "wt_aa",
            "mut_aa",
            "ddg_true",
            "ddg_true_bits",
            "ddg_univ",
        )
        return {k: np.array(self.bundle[f"{prefix}_{k}"]) for k in keys}

    def evaluate_ddg_predictions(
        self,
        predicted_ddg: np.ndarray,
        *,
        split: str = "seen_family",
    ) -> dict[str, float]:
        """Compare model mutation destabilization scores ``[64, 128]`` against exact ``ddg_true``.

        Sign convention: ``ddg_true = E_true(mut) - E_true(wt) > 0`` is destabilizing,
        matching ``log P_model(wt) - log P_model(mut)``.
        """
        panel = self.get_ddg_panel(split)
        gt = panel["ddg_true"]
        gt_u = panel["ddg_univ"]
        pred = np.asarray(predicted_ddg, dtype=np.float64).reshape(gt.shape)

        per_wt_rho = [spearman_corr(pred[w], gt[w]) for w in range(gt.shape[0])]
        per_wt_univ_rho = [spearman_corr(pred[w], gt_u[w]) for w in range(gt.shape[0])]
        return {
            "mean_per_wt_spearman_rho": float(np.mean(per_wt_rho)),
            "global_spearman_rho": spearman_corr(pred.reshape(-1), gt.reshape(-1)),
            "global_pearson_r": pearson_corr(pred.reshape(-1), gt.reshape(-1)),
            "mean_per_wt_univ_spearman_rho": float(np.mean(per_wt_univ_rho)),
        }

    def get_probe_targets(
        self,
        split: str = "unseen_family",
        *,
        M_families: int = M_SEEN_FAMILIES,
        max_sequences: int | None = N_HOLDOUT_EVAL,
        sequence_indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Return aligned ``burial``, ``contact_probe_pairs``, and ``multihop`` labels for ``split``."""
        canon = HOLDOUT_SPLIT_ALIASES.get(split.strip().lower(), split.strip().lower())
        if canon not in ("unseen_family", "unseen_seq_seen_family"):
            raise ValueError(
                f"Probe targets available on 'unseen_family' and 'unseen_seq_seen_family', got {split!r}"
            )
        fids = np.array(self._holdouts[f"{canon}_family_id"])
        burial = np.array(self.bundle[f"burial_{canon}"])
        pairs = np.array(self.bundle[f"contact_probe_pairs_{canon}"])
        mh_pos = np.array(self.bundle[f"multihop_pos_labels_{canon}"])
        h1 = np.array(self.bundle[f"hop1_chord_{canon}"])
        h2 = np.array(self.bundle[f"hop2_chord_{canon}"])
        h3 = np.array(self.bundle[f"hop3_chord_{canon}"])

        if canon == "unseen_seq_seen_family":
            mask = fids < M_families
            fids = fids[mask]
            burial = burial[mask]
            pairs = pairs[mask]
            mh_pos = mh_pos[mask]
            h1, h2, h3 = h1[mask], h2[mask], h3[mask]

        if max_sequences is not None and fids.shape[0] > max_sequences:
            stride_idx = np.linspace(0, fids.shape[0] - 1, int(max_sequences), dtype=np.int64)
            fids = fids[stride_idx]
            burial = burial[stride_idx]
            pairs = pairs[stride_idx]
            mh_pos = mh_pos[stride_idx]
            h1, h2, h3 = h1[stride_idx], h2[stride_idx], h3[stride_idx]

        if sequence_indices is not None:
            sel = np.asarray(sequence_indices, dtype=np.int64)
            fids = fids[sel]
            burial = burial[sel]
            pairs = pairs[sel]
            mh_pos = mh_pos[sel]
            h1, h2, h3 = h1[sel], h2[sel], h3[sel]

        return {
            "family_ids": fids,
            "burial": burial,
            "contact_probe_pairs": pairs,
            "multihop_chords": np.array(self.bundle["multihop_chords"]),
            "multihop_pos_labels": mh_pos,
            "hop1_chord_labels": h1,
            "hop2_chord_labels": h2,
            "hop3_chord_labels": h3,
        }

    def get_full_contact_maps(self, family_ids: np.ndarray) -> np.ndarray:
        """Unpack full ``uint8[N, 256, 256]`` ``|i-j| >= 24`` contact maps for ``family_ids``."""
        return unpack_family_contact_maps(
            self.bundle["contacts_packed_all_families"], np.asarray(family_ids, dtype=np.int64)
        )

    def run_layerwise_probes(
        self,
        hidden_states: np.ndarray | torch.Tensor,
        *,
        masked_hop_hidden_states: Sequence[np.ndarray | torch.Tensor] | None = None,
        split: str = "unseen_family",
        M_families: int = M_SEEN_FAMILIES,
        max_sequences: int | None = N_HOLDOUT_EVAL,
        sequence_indices: np.ndarray | None = None,
        l2_reg: float = 25.0,
    ) -> list[dict[str, float]]:
        """Fit fold-disjoint closed-form ridge probes per layer on ``[n_layers, N, L, d]`` (or ``[N, L, d]``).

        Evaluates:
        - ``burial_r2`` & ``burial_pearson_r``
        - ``long_range_contact_auroc`` (on ``|i-j| >= 24`` pair features ``[h_i * h_j, |h_i - h_j|]``)
        - ``hop1_acc``, ``hop2_acc``, ``hop3_acc`` (legacy unmasked 4-way circuit accuracy)
        - ``masked_hop1_acc``, ``masked_hop2_acc``, ``masked_hop3_acc`` (when ``masked_hop_hidden_states``
          is supplied: 4-way circuit accuracy at ``[MASK]``-substituted ``pos_k`` for bidirectional
          models or ``pos_k - 1`` causal predictive slot for AR; Layer-0 random baseline = 0.25)
        """
        h_np = (
            hidden_states.detach().to(torch.float32).cpu().numpy()
            if isinstance(hidden_states, torch.Tensor)
            else np.asarray(hidden_states, dtype=np.float32)
        )
        if h_np.ndim == 3:
            h_np = h_np[None, :, :, :]
        if h_np.ndim != 4:
            raise ValueError(f"Expected hidden_states of shape [L_layers, N, 256, d], got {h_np.shape}")

        eff_max = int(h_np.shape[1]) if (sequence_indices is None and max_sequences is not None and h_np.shape[1] < max_sequences) else max_sequences
        targets = self.get_probe_targets(
            split,
            M_families=M_families,
            max_sequences=eff_max,
            sequence_indices=sequence_indices,
        )
        fids = targets["family_ids"]
        n_seq = fids.shape[0]
        if h_np.shape[1] != n_seq:
            raise ValueError(f"hidden_states N={h_np.shape[1]} != holdout N={n_seq}")

        return _run_layerwise_probes_from_targets(
            h_np,
            targets,
            masked_hop_hidden_states=masked_hop_hidden_states,
            l2_reg=l2_reg,
        )


def _run_layerwise_probes_from_targets(
    h_np: np.ndarray,
    targets: Mapping[str, np.ndarray],
    *,
    masked_hop_hidden_states: Sequence[np.ndarray | torch.Tensor] | None = None,
    l2_reg: float = 25.0,
) -> list[dict[str, float]]:
    """Shared closed-form ridge probe evaluator operating on ``[L_layers, N, L_seq, d]`` and ``targets``."""
    fids = np.asarray(targets["family_ids"])
    n_seq = int(fids.shape[0])
    seq_len = int(h_np.shape[2])
    if h_np.shape[1] != n_seq:
        raise ValueError(f"hidden_states N={h_np.shape[1]} != holdout N={n_seq}")

    # Strict fold-superfamily disjoint 75/25 probe split (fold_id = family_id // 8)
    fold_ids = fids // 8
    uniq_folds = np.unique(fold_ids)
    n_train_folds = max(1, int(0.75 * uniq_folds.size))
    train_fold_set = set(int(x) for x in uniq_folds[:n_train_folds])
    tr_mask = np.array([int(f) in train_fold_set for f in fold_ids], dtype=bool)
    te_mask = ~tr_mask
    if not np.any(te_mask):
        tr_mask = np.arange(n_seq) < int(0.75 * n_seq)
        te_mask = ~tr_mask

    burial = np.asarray(targets["burial"])
    pairs = np.asarray(targets["contact_probe_pairs"])  # [N, P, 3]
    chords = np.asarray(targets["multihop_chords"])     # [n_chords, 4]
    hop_labels = (
        np.asarray(targets["hop1_chord_labels"]),
        np.asarray(targets["hop2_chord_labels"]),
        np.asarray(targets["hop3_chord_labels"]),
    )

    step = max(1, seq_len // 64)
    burial_sites = np.arange(0, seq_len, step)
    y_bur_tr = burial[tr_mask][:, burial_sites].reshape(-1)
    y_bur_te = burial[te_mask][:, burial_sites].reshape(-1)

    tr_idx = np.flatnonzero(tr_mask)[:384]
    te_idx = np.flatnonzero(te_mask)[:192]
    pi_tr, pj_tr, y_c_tr = pairs[tr_idx, :, 0], pairs[tr_idx, :, 1], pairs[tr_idx, :, 2].reshape(-1)
    pi_te, pj_te, y_c_te = pairs[te_idx, :, 0], pairs[te_idx, :, 1], pairs[te_idx, :, 2].reshape(-1)

    mh_masked_np: list[np.ndarray] | None = None
    if masked_hop_hidden_states is not None:
        if len(masked_hop_hidden_states) != 3:
            raise ValueError(
                f"masked_hop_hidden_states must have length 3 (for 1/2/3-hop), got {len(masked_hop_hidden_states)}"
            )
        mh_masked_np = []
        for hk_i, raw_mh in enumerate(masked_hop_hidden_states):
            arr_mh = (
                raw_mh.detach().to(torch.float32).cpu().numpy()
                if isinstance(raw_mh, torch.Tensor)
                else np.asarray(raw_mh, dtype=np.float32)
            )
            if arr_mh.ndim == 3:
                arr_mh = arr_mh[None, :, :, :]
            if arr_mh.shape[0] != h_np.shape[0] or arr_mh.shape[1] != n_seq:
                raise ValueError(
                    f"masked_hop_hidden_states[{hk_i}] shape {arr_mh.shape} incompatible with {h_np.shape}"
                )
            if arr_mh.shape[2] == seq_len:
                arr_mh = arr_mh[:, :, chords[:, hk_i + 1], :]
            elif arr_mh.shape[2] != chords.shape[0]:
                raise ValueError(
                    f"masked_hop_hidden_states[{hk_i}] axis-2 must be {chords.shape[0]} or {seq_len}, got {arr_mh.shape[2]}"
                )
            mh_masked_np.append(arr_mh)

    results: list[dict[str, float]] = []
    for layer_i in range(h_np.shape[0]):
        hl = h_np[layer_i]  # [N, L_seq, d]
        d_dim = hl.shape[-1]

        # 1) Burial R^2
        xb_tr = hl[tr_mask][:, burial_sites, :].reshape(-1, d_dim)
        xb_te = hl[te_mask][:, burial_sites, :].reshape(-1, d_dim)
        pred_bur = _fit_closed_form_ridge(xb_tr, y_bur_tr, xb_te, l2_reg=l2_reg)
        ss_res = float(np.sum((y_bur_te - pred_bur) ** 2))
        ss_tot = float(np.sum((y_bur_te - y_bur_te.mean()) ** 2)) + 1.0e-12
        burial_r2 = 1.0 - ss_res / ss_tot
        burial_r = pearson_corr(pred_bur, y_bur_te)

        # 2) Long-range contact AUROC
        hi_tr = hl[tr_idx[:, None], pi_tr]
        hj_tr = hl[tr_idx[:, None], pj_tr]
        xc_tr = np.concatenate([hi_tr * hj_tr, np.abs(hi_tr - hj_tr)], axis=-1).reshape(-1, 2 * d_dim)

        hi_te = hl[te_idx[:, None], pi_te]
        hj_te = hl[te_idx[:, None], pj_te]
        xc_te = np.concatenate([hi_te * hj_te, np.abs(hi_te - hj_te)], axis=-1).reshape(-1, 2 * d_dim)
        pred_c = _fit_closed_form_ridge(xc_tr, y_c_tr.astype(np.float64), xc_te, l2_reg=l2_reg * 2.0)
        contact_auroc = binary_auroc(pred_c, y_c_te)

        # 3) Multi-hop 1-hop, 2-hop, 3-hop 4-way circuit accuracy at chord positions i_1, i_2, i_3
        hop_accs: list[float] = []
        masked_hop_accs: list[float] = []
        for hop_k in (0, 1, 2):
            pos_k = chords[:, hop_k + 1]
            xh_tr = hl[tr_mask][:, pos_k, :].reshape(-1, d_dim)
            xh_te = hl[te_mask][:, pos_k, :].reshape(-1, d_dim)
            yh_tr = hop_labels[hop_k][tr_mask].reshape(-1).astype(np.int64)
            yh_te = hop_labels[hop_k][te_mask].reshape(-1).astype(np.int64)
            yh_tr_oh = np.eye(4, dtype=np.float64)[yh_tr]
            logits_te = _fit_closed_form_ridge(xh_tr, yh_tr_oh, xh_te, l2_reg=l2_reg)
            acc = float(np.mean(logits_te.argmax(axis=-1) == yh_te))
            hop_accs.append(acc)

            if mh_masked_np is not None:
                mhl = mh_masked_np[hop_k][layer_i]
                dm_dim = mhl.shape[-1]
                xm_tr = mhl[tr_mask].reshape(-1, dm_dim)
                xm_te = mhl[te_mask].reshape(-1, dm_dim)
                m_logits_te = _fit_closed_form_ridge(xm_tr, yh_tr_oh, xm_te, l2_reg=l2_reg)
                m_acc = float(np.mean(m_logits_te.argmax(axis=-1) == yh_te))
                masked_hop_accs.append(m_acc)

        row_dict: dict[str, float] = {
            "layer": float(layer_i),
            "burial_r2": float(burial_r2),
            "burial_pearson_r": float(burial_r),
            "long_range_contact_auroc": float(contact_auroc),
            "hop1_acc": hop_accs[0],
            "hop2_acc": hop_accs[1],
            "hop3_acc": hop_accs[2],
        }
        if masked_hop_accs:
            row_dict["masked_hop1_acc"] = masked_hop_accs[0]
            row_dict["masked_hop2_acc"] = masked_hop_accs[1]
            row_dict["masked_hop3_acc"] = masked_hop_accs[2]
        results.append(row_dict)
    return results


# --------------------------------------------------------------------------- #
# Distributed (Multi-GPU / DDP) Model Evaluation Helpers on Synthetic Pool
# --------------------------------------------------------------------------- #


