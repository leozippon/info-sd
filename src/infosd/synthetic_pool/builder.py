"""End-to-end builder & SHA-256 freezer for ``synthetic_gt_100m`` and ``pure_random_multitrack``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ..supply_demand.spec import SCALE_ORDER
from .dataset import (
    CANONICAL_LOCAL_FROZEN_ROOT,
    PURE_RANDOM_CAPACITY_RATIOS,
    compute_row_hashes_uint64,
    resolve_pure_random_n_sequences,
    verify_and_deduplicate_sequences,
)
from .evaluation import build_eval_bundle
from .hamiltonian import (
    ExactBlockTreeSolver,
    H0_BITS,
    HamiltonianConfig,
    LN2,
    M_SEEN_FAMILIES,
    M_UNSEEN_FAMILIES,
    N_HOLDOUT_EVAL,
    N_TRAIN_SEQUENCES,
    SEQ_LEN,
    SEQS_PER_SEEN_FAMILY,
    SEQS_PER_UNSEEN_FAMILY,
    SyntheticHamiltonian,
    VALID_D_TIERS,
    VALID_M_TIERS,
    VOCAB_AA,
    build_synthetic_hamiltonian,
)
from .multimodal_tracks import (
    MultimodalTrackConfig,
    X_CONT_DIM,
    Z_VOCAB_SIZE,
    build_multimodal_track_params,
    build_pure_random_coupled_channel,
    compute_exact_multimodal_information_metrics,
    sample_multimodal_tracks,
)

SYNTHETIC_POOL_SCHEMA = "synthetic_gt_100m_canonical"
PURE_RANDOM_POOL_SCHEMA = "pure_random_multitrack_canonical"
PURE_RANDOM_FROZEN_N = N_TRAIN_SEQUENCES  # 393,216 (100M tokens)
PURE_RANDOM_X_ANCHOR_N = 65_536


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def write_directory_sha256_manifest(target_dir: Path, manifest_doc: dict[str, Any]) -> dict[str, str]:
    """Write ``manifest.json``, ``manifest.json.sha256``, and ``SHA256SUMS``."""
    file_hashes: dict[str, str] = {}
    for p in sorted(target_dir.iterdir()):
        if p.is_file() and p.name not in ("manifest.json", "manifest.json.sha256", "SHA256SUMS"):
            file_hashes[p.name] = _sha256_file(p)

    manifest_doc = dict(manifest_doc)
    manifest_doc["files_sha256"] = file_hashes
    manifest_path = target_dir / "manifest.json"
    manifest_bytes = (json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    (target_dir / "manifest.json.sha256").write_text(
        f"{manifest_sha}  manifest.json\n", encoding="utf-8"
    )

    all_hashes = dict(file_hashes)
    all_hashes["manifest.json"] = manifest_sha
    sums_lines = [f"{digest}  {fname}" for fname, digest in sorted(all_hashes.items())]
    (target_dir / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    return all_hashes


def _ensure_disjoint_from_reference(
    candidate_seqs: np.ndarray,
    candidate_fids: np.ndarray,
    ref_hashes_set: set[int],
    solver: ExactBlockTreeSolver,
    *,
    seed: int,
) -> np.ndarray:
    """Ensure zero exact sequence collisions against ``ref_hashes_set`` AND internal uniqueness."""
    out = candidate_seqs.copy()
    for attempt in range(32):
        cand_h = compute_row_hashes_uint64(out)
        seen_local: set[int] = set()
        bad_rows: list[int] = []
        for idx, h_val in enumerate(cand_h):
            hi = int(h_val)
            if hi in ref_hashes_set or hi in seen_local:
                bad_rows.append(idx)
            else:
                seen_local.add(hi)
        if not bad_rows:
            return out
        bad_arr = np.asarray(bad_rows, dtype=np.int64)
        out[bad_arr] = solver.sample_equilibrium_sequences(
            candidate_fids[bad_arr], seed=seed + 997 * (attempt + 1)
        )
    raise RuntimeError("Failed to resolve accidental sequence hash collisions after 32 attempts")


@torch.no_grad()
def compute_ground_truth_entropy_decomposition(
    ham: SyntheticHamiltonian,
    unseen_homolog_seqs: np.ndarray,
    unseen_homolog_fids: np.ndarray,
    unseen_fold_seqs: np.ndarray,
    unseen_fold_fids: np.ndarray,
    *,
    n_seen_families: int = M_SEEN_FAMILIES,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Compute exact ground-truth ``delta_h_global_star``, ``delta_h_cluster_star``, ``delta_h_reuse_star``, ``L_H_star`` in ``bits/res``."""
    dev = torch.device(device)
    solver = ExactBlockTreeSolver(ham, device=dev)
    denom = float(SEQ_LEN) * LN2

    # 1) Exact cluster conditional entropy L_H^* = E_{m, S~P^(m)}[(E_true^(m)(S) + log Z^(m)) / (L ln 2)]
    uh_s_t = torch.tensor(unseen_homolog_seqs, dtype=torch.long, device=dev)
    uh_f_t = torch.tensor(unseen_homolog_fids.astype(np.int64), dtype=torch.long, device=dev)
    e_uh = solver.compute_family_energy(uh_s_t, uh_f_t).cpu().numpy()
    l_h_seen_clusters = float(np.mean((e_uh + ham.log_z_families[unseen_homolog_fids]) / denom))

    uf_s_t = torch.tensor(unseen_fold_seqs, dtype=torch.long, device=dev)
    uf_f_t = torch.tensor(unseen_fold_fids.astype(np.int64), dtype=torch.long, device=dev)
    e_uf = solver.compute_family_energy(uf_s_t, uf_f_t).cpu().numpy()
    l_h_unseen_clusters = float(np.mean((e_uf + ham.log_z_families[unseen_fold_fids]) / denom))

    # Also compute exact finite-M mixture entropies: -1/L log2(1/M sum_m P^(m)(S))
    _, mix_seen_on_homolog_t, _ = solver.compute_all_families_nll_bits_per_res(
        uh_s_t[:2048], family_range=(0, int(n_seen_families))
    )
    l_h_mixture_seen = float(mix_seen_on_homolog_t.mean().item())

    n_total_families = int(ham.scaffolds_xyz.shape[0])
    _, mix_unseen_fams_t, _ = solver.compute_all_families_nll_bits_per_res(
        uf_s_t, family_range=(int(n_seen_families), n_total_families)
    )
    l_f_unseen_mixture = float(mix_unseen_fams_t.mean().item())

    # 2) Global cross-entropy on unseen_fold (F):
    e_univ_on_uf = solver.compute_universal_energy(uf_s_t).cpu().numpy()
    l_f_global_potential = float(np.mean((e_univ_on_uf + ham.log_z_univ) / denom))

    _, mix_seen_on_unseen_fold_t, _ = solver.compute_all_families_nll_bits_per_res(
        uf_s_t, family_range=(0, int(n_seen_families))
    )
    l_f_bayes_marginal = float(mix_seen_on_unseen_fold_t.mean().item())

    l_f_star = min(l_f_global_potential, l_f_bayes_marginal)
    delta_h_global_star = H0_BITS - l_f_star
    l_h_star = 0.5 * (l_h_seen_clusters + l_h_unseen_clusters)
    delta_h_cluster_star = l_f_star - l_h_star
    delta_h_reuse_star = H0_BITS - l_h_star
    delta_h_cluster_mixture = l_f_star - l_h_mixture_seen

    return {
        "H_0": H0_BITS,
        "L_F_star": l_f_star,
        "L_F_global_potential": l_f_global_potential,
        "L_F_bayes_marginal": l_f_bayes_marginal,
        "L_H_star": l_h_star,
        "L_H_seen_clusters": l_h_seen_clusters,
        "L_H_unseen_clusters": l_h_unseen_clusters,
        "L_H_mixture_seen": l_h_mixture_seen,
        "L_F_unseen_mixture": l_f_unseen_mixture,
        "I_S_cluster_unseen": l_f_unseen_mixture - l_h_unseen_clusters,
        "delta_h_global_star": delta_h_global_star,
        "delta_h_cluster_star": delta_h_cluster_star,
        "delta_h_reuse_star": delta_h_reuse_star,
        "delta_h_cluster_mixture_seen": delta_h_cluster_mixture,
    }


def build_and_freeze_synthetic_gt_100m(
    output_dir: Path | str | None = None,
    *,
    ham_config: HamiltonianConfig | None = None,
    mm_config: MultimodalTrackConfig | None = None,
    device: torch.device | str = "cuda:0",
    n_seen_families: int = M_SEEN_FAMILIES,
    n_unseen_families: int = M_UNSEEN_FAMILIES,
    seqs_per_seen_family: int = SEQS_PER_SEEN_FAMILY,
    seqs_per_unseen_family: int = SEQS_PER_UNSEEN_FAMILY,
) -> dict[str, Any]:
    """Build, verify, and freeze ``synthetic_gt_100m`` to disk."""
    t0 = time.time()
    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else (CANONICAL_LOCAL_FROZEN_ROOT / "synthetic_gt_100m")
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu")

    h_cfg = ham_config or HamiltonianConfig()
    m_cfg = mm_config or MultimodalTrackConfig()
    n_total_fams = n_seen_families + n_unseen_families

    ham = build_synthetic_hamiltonian(
        h_cfg,
        n_families=n_total_fams,
        n_seen_families=n_seen_families,
        device=dev,
    )
    mm_params = build_multimodal_track_params(m_cfg, n_families=n_total_fams)
    solver = ExactBlockTreeSolver(ham, device=dev)

    # 1) Sample training pool in round-robin order: row = rep * n_seen_families + family_id
    n_train = n_seen_families * seqs_per_seen_family
    train_fids = np.tile(np.arange(n_seen_families, dtype=np.uint16), seqs_per_seen_family)
    train_seqs = solver.sample_equilibrium_sequences(
        train_fids, seed=h_cfg.master_seed + 1001, batch_size=2048
    )
    # Verify internal uniqueness of training sequences; resample any ultra-rare duplicate from true family
    train_hashes = compute_row_hashes_uint64(train_seqs)
    if np.unique(train_hashes).size < n_train:
        train_seqs = _ensure_disjoint_from_reference(
            train_seqs, train_fids, set(), solver, seed=h_cfg.master_seed + 1500
        )
        train_hashes = compute_row_hashes_uint64(train_seqs)
    train_hash_set = set(int(x) for x in train_hashes)

    train_x_cont, train_z1, train_z2 = sample_multimodal_tracks(
        train_seqs,
        train_fids,
        ham,
        mm_params,
        seed=m_cfg.seed + 2001,
        device=dev,
        batch_size=8192,
    )

    # 2) Sample 3-tier holdouts:
    # (a) train_eval: rep_idx = 0 rows (0 .. n_seen_families - 1), guaranteed inside all D >= 5M slices!
    train_eval_seqs = train_seqs[:n_seen_families].copy()
    train_eval_fids = train_fids[:n_seen_families].copy()
    train_eval_z1 = train_z1[:n_seen_families].copy()
    train_eval_z2 = train_z2[:n_seen_families].copy()
    train_eval_x = train_x_cont[:n_seen_families].copy()

    # (b) unseen_seq_seen_family: 3 mutually non-overlapping sets of 1 independent sample per seen family
    uh_fids = np.arange(n_seen_families, dtype=np.uint16)
    used_hashes = set(train_hash_set)
    uh_sets: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for s_idx in range(3):
        uh_s = solver.sample_equilibrium_sequences(
            uh_fids, seed=h_cfg.master_seed + 3001 + 1000 * s_idx, batch_size=2048
        )
        uh_s = _ensure_disjoint_from_reference(
            uh_s, uh_fids, used_hashes, solver, seed=h_cfg.master_seed + 3500 + 1000 * s_idx
        )
        used_hashes.update(int(x) for x in compute_row_hashes_uint64(uh_s))
        uh_xc, uh_z1c, uh_z2c = sample_multimodal_tracks(
            uh_s, uh_fids, ham, mm_params, seed=m_cfg.seed + 3002 + 1000 * s_idx, device=dev, batch_size=4096
        )
        uh_sets.append((uh_s, uh_xc, uh_z1c, uh_z2c))
    uh_seqs, uh_x, uh_z1, uh_z2 = uh_sets[0]

    # (c) unseen_family: n_unseen_families * seqs_per_unseen_family (512 * 4 = 2,048) in round-robin order
    uf_fids = np.tile(
        np.arange(n_seen_families, n_total_fams, dtype=np.uint16), seqs_per_unseen_family
    )
    uf_seqs = solver.sample_equilibrium_sequences(
        uf_fids, seed=h_cfg.master_seed + 4001, batch_size=2048
    )
    uf_seqs = _ensure_disjoint_from_reference(
        uf_seqs, uf_fids, used_hashes, solver, seed=h_cfg.master_seed + 4500
    )
    uf_x, uf_z1, uf_z2 = sample_multimodal_tracks(
        uf_seqs, uf_fids, ham, mm_params, seed=m_cfg.seed + 4002, device=dev, batch_size=4096
    )
    # Partition unseen-fold clusters into 3 mutually disjoint unseen-cluster holdout sets F^(0), F^(1), F^(2)
    uf_cluster_mod = (uf_fids.astype(np.int64) - int(n_seen_families)) % 3
    uf_sets: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for s_idx in range(3):
        m_s = uf_cluster_mod == s_idx
        uf_sets.append((uf_seqs[m_s], uf_fids[m_s], uf_x[m_s], uf_z1[m_s], uf_z2[m_s]))

    # 3) Compute exact entropy decomposition & multimodal mutual informations
    ent_metrics = compute_ground_truth_entropy_decomposition(
        ham, uh_seqs, uh_fids, uf_seqs, uf_fids, n_seen_families=n_seen_families, device=dev
    )
    mm_metrics = compute_exact_multimodal_information_metrics(
        uf_seqs,
        uf_fids,
        uf_x,
        uf_z1,
        uf_z2,
        ham,
        mm_params,
        h_unseen_fold_bits=ent_metrics["L_F_star"],
        family_pool_range=(n_seen_families, n_total_fams),
        device=dev,
    )

    # 4) Save training memmap-ready .npy files
    np.save(target_dir / "train_sequences.npy", train_seqs)
    np.save(target_dir / "train_family_id.npy", train_fids)
    np.save(target_dir / "train_z1.npy", train_z1)
    np.save(target_dir / "train_z2.npy", train_z2)
    np.save(target_dir / "train_x_cont.npy", train_x_cont)

    # 5) Save holdouts.npz & hamiltonian_params.npz & eval_bundle.npz
    holdouts_dict = {
        "train_eval": {
            "sequences": train_eval_seqs,
            "family_id": train_eval_fids,
            "z1": train_eval_z1,
            "z2": train_eval_z2,
            "x_cont": train_eval_x,
        },
        "unseen_seq_seen_family": {
            "sequences": uh_seqs,
            "family_id": uh_fids,
            "z1": uh_z1,
            "z2": uh_z2,
            "x_cont": uh_x,
        },
        "unseen_family": {
            "sequences": uf_seqs,
            "family_id": uf_fids,
            "z1": uf_z1,
            "z2": uf_z2,
            "x_cont": uf_x,
        },
    }
    for s_idx in range(3):
        uh_s, uh_xc, uh_z1c, uh_z2c = uh_sets[s_idx]
        holdouts_dict[f"unseen_homolog_set{s_idx}"] = {
            "sequences": uh_s,
            "family_id": uh_fids,
            "z1": uh_z1c,
            "z2": uh_z2c,
            "x_cont": uh_xc,
        }
        uf_s, uf_f, uf_xc, uf_z1c, uf_z2c = uf_sets[s_idx]
        holdouts_dict[f"unseen_fold_set{s_idx}"] = {
            "sequences": uf_s,
            "family_id": uf_f,
            "z1": uf_z1c,
            "z2": uf_z2c,
            "x_cont": uf_xc,
        }
    flat_holdouts: dict[str, np.ndarray] = {}
    for split_name, sub in holdouts_dict.items():
        for k, arr in sub.items():
            flat_holdouts[f"{split_name}_{k}"] = arr
    np.savez(target_dir / "holdouts.npz", **flat_holdouts)

    ham_npz = ham.to_npz_dict()
    ham_npz.update(mm_params.to_npz_dict())
    np.savez(target_dir / "hamiltonian_params.npz", **ham_npz)

    eval_bundle = build_eval_bundle(
        ham, holdouts_dict, device=dev, seed=h_cfg.master_seed + 5001
    )
    np.savez(target_dir / "eval_bundle.npz", **eval_bundle)

    # Verify bond-step accuracy & contact counts
    bond_diffs = np.linalg.norm(ham.scaffolds_xyz[:, 1:, :] - ham.scaffolds_xyz[:, :-1, :], axis=-1)
    max_bond_err = float(np.max(np.abs(bond_diffs - 3.80)))
    active_contacts_per_fam = np.sum(ham.contact_edges[:, :, 0] >= 0, axis=-1)

    elapsed = time.time() - t0
    manifest_doc: dict[str, Any] = {
        "schema": SYNTHETIC_POOL_SCHEMA,
        "seq_len": SEQ_LEN,
        "vocab_size": VOCAB_AA,
        "n_seen_families": n_seen_families,
        "n_unseen_families": n_unseen_families,
        "seqs_per_seen_family": seqs_per_seen_family,
        "n_train_sequences": n_train,
        "n_train_residues": int(n_train * SEQ_LEN),
        "supported_m_tiers": list(VALID_M_TIERS),
        "supported_d_tiers": list(VALID_D_TIERS),
        "holdout_counts": {
            "n_holdout_sets": 3,
            "train_eval_total": int(train_eval_seqs.shape[0]),
            "train_eval_default_slice": min(N_HOLDOUT_EVAL, int(train_eval_seqs.shape[0])),
            "unseen_seq_seen_family_total": int(uh_seqs.shape[0]),
            "unseen_seq_seen_family_default_slice": min(N_HOLDOUT_EVAL, int(uh_seqs.shape[0])),
            "unseen_family_total": int(uf_seqs.shape[0]),
            "unseen_homolog_sets": [int(uh_sets[s_i][0].shape[0]) for s_i in range(3)],
            "unseen_fold_sets": [int(uf_sets[s_i][0].shape[0]) for s_i in range(3)],
        },
        "motif_sharing_alpha": float(h_cfg.motif_sharing_alpha),
        "distinct_motif_table_counts": {
            str(k): v for k, v in ham.compute_distinct_motif_counts().items()
        },
        "hamiltonian_config": h_cfg.__dict__,
        "multimodal_track_config": m_cfg.__dict__,
        "ground_truth_entropies": ent_metrics,
        "ground_truth_multimodal_mi": mm_metrics,
        "scaffold_geometry_qc": {
            "ca_bond_step_target_angstrom": 3.80,
            "ca_bond_step_max_abs_err_angstrom": max_bond_err,
            "mean_coupled_long_range_contacts_per_family": float(np.mean(active_contacts_per_fam)),
            "min_chord_hop_separation": int(
                np.min(ham.multihop_chords[:, 1:] - ham.multihop_chords[:, :-1])
            ),
        },
        "downstream_eval_counts": {
            "ddg_seen_mutations": int(eval_bundle["ddg_seen_ddg_true"].size),
            "ddg_unseen_mutations": int(eval_bundle["ddg_unseen_ddg_true"].size),
            "ddg_total_mutations": int(
                eval_bundle["ddg_seen_ddg_true"].size + eval_bundle["ddg_unseen_ddg_true"].size
            ),
        },
        "build_elapsed_seconds": round(elapsed, 3),
    }
    write_directory_sha256_manifest(target_dir, manifest_doc)
    return manifest_doc


def build_and_freeze_pure_random_multitrack(
    output_dir: Path | str | None = None,
    *,
    seed: int = 20261131,
    n_frozen: int = PURE_RANDOM_FROZEN_N,
    n_x_anchor: int = PURE_RANDOM_X_ANCHOR_N,
) -> dict[str, Any]:
    """Build and freeze ``pure_random_multitrack`` companion benchmark pool."""
    t0 = time.time()
    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else (CANONICAL_LOCAL_FROZEN_ROOT / "pure_random_multitrack")
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    ch = build_pure_random_coupled_channel(seed=seed)
    aa_emb_6d = ch["aa_emb_6d"]
    edges4 = ch["edges4"]
    edges5 = ch["edges5"]
    alpha_cont = float(ch["alpha_cont"])
    sigma_cont = float(ch["sigma_cont"])

    # Fast vectorized generation of frozen 393,216 (100M-residue) arrays + uniqueness check on S
    rng_s = np.random.Generator(np.random.PCG64([seed, 0, 0x5A17]))
    seq_s = rng_s.integers(0, VOCAB_AA, size=(n_frozen, SEQ_LEN), dtype=np.uint8)
    seq_s, n_resamp = verify_and_deduplicate_sequences(seq_s, data_seed=seed, vocab_size=VOCAB_AA)

    rng_zi = np.random.Generator(np.random.PCG64([seed, 1, 0x5A17]))
    z_indep = rng_zi.integers(0, Z_VOCAB_SIZE, size=(n_frozen, SEQ_LEN), dtype=np.uint8)

    # Generate coupled X_rand & quantized Z_coupled in chunks so peak RAM stays tiny
    z_coupled = np.empty((n_frozen, SEQ_LEN), dtype=np.uint8)
    n_anchor = min(n_x_anchor, n_frozen)
    x_coup_anchor = np.empty((n_anchor, SEQ_LEN, X_CONT_DIM), dtype=np.float16)

    rng_xc = np.random.Generator(np.random.PCG64([seed, 3, 0x5A17]))
    chunk = 32_768
    for start in range(0, n_frozen, chunk):
        end = min(n_frozen, start + chunk)
        eps = rng_xc.standard_normal((end - start, SEQ_LEN, X_CONT_DIM)).astype(np.float32)
        xc_fp16 = (alpha_cont * aa_emb_6d[seq_s[start:end]] + sigma_cont * eps).astype(np.float16)
        if start < n_anchor:
            take = min(end, n_anchor) - start
            x_coup_anchor[start : start + take] = xc_fp16[:take]
        xf = xc_fp16.astype(np.float32)
        b4 = np.digitize(xf[:, :, 0], edges4[1:-1]).astype(np.uint8)
        b5 = np.digitize(xf[:, :, 1], edges5[1:-1]).astype(np.uint8)
        z_coupled[start:end] = (b4 * np.uint8(5) + b5).astype(np.uint8)

    np.save(target_dir / "seq_s.npy", seq_s)
    np.save(target_dir / "track_z_indep.npy", z_indep)
    np.save(target_dir / "track_z_coupled.npy", z_coupled)
    np.save(target_dir / "x_rand_coupled_anchor.npy", x_coup_anchor)
    np.savez(
        target_dir / "channel_params.npz",
        aa_emb_6d=aa_emb_6d,
        edges4=edges4,
        edges5=edges5,
        p_z_given_s=ch["p_z_given_s"],
        alpha_sigma=np.array([alpha_cont, sigma_cont], dtype=np.float64),
        metrics=np.array(
            [
                ch["I_S_Z_coupled_bits_per_res"],
                ch["I_S_X_rand_coupled_bits_per_res"],
                ch["H_Z_coupled_given_S_bits_per_res"],
                ch["H_Z_coupled_marginal_bits_per_res"],
            ],
            dtype=np.float64,
        ),
    )

    # Precompute reference sequence count grid across 0.25x..16x and scales 0.5m..150m
    ratio_grid: dict[str, dict[str, int]] = {}
    for sc_id in SCALE_ORDER:
        ratio_grid[sc_id] = {
            f"{r:g}x": resolve_pure_random_n_sequences(scale_id=sc_id, capacity_ratio=r)
            for r in PURE_RANDOM_CAPACITY_RATIOS
        }

    elapsed = time.time() - t0
    manifest_doc: dict[str, Any] = {
        "schema": PURE_RANDOM_POOL_SCHEMA,
        "seed": seed,
        "seq_len": SEQ_LEN,
        "vocab_size": VOCAB_AA,
        "n_frozen_sequences": n_frozen,
        "n_x_coupled_anchor_sequences": n_anchor,
        "dedup_resampled_rows": int(n_resamp),
        "capacity_ratios": list(PURE_RANDOM_CAPACITY_RATIOS),
        "scale_sequence_counts": ratio_grid,
        "channel_information_bits_per_res": {
            "H_S": H0_BITS,
            "I_S_Z_indep": 0.0,
            "I_S_Z_coupled": ch["I_S_Z_coupled_bits_per_res"],
            "H_Z_coupled_given_S": ch["H_Z_coupled_given_S_bits_per_res"],
            "H_Z_coupled_marginal": ch["H_Z_coupled_marginal_bits_per_res"],
            "I_S_X_rand_indep": 0.0,
            "I_S_X_rand_coupled": ch["I_S_X_rand_coupled_bits_per_res"],
        },
        "build_elapsed_seconds": round(elapsed, 3),
    }
    write_directory_sha256_manifest(target_dir, manifest_doc)
    return manifest_doc
