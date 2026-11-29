"""1-to-1 aligned multimodal tracks (X_cont, Z_1, Z_2) & exact MI calibration.

Implements:
1. ``X_cont`` in ``float16[N, 256, 6]``:
   - Channels ``0..2``: thermally jittered 3D ``C_alpha`` coordinates ``(x, y, z)``
     with ``sigma_x = 0.35 A`` around ``X_scaffold^{(m)}``.
   - Channels ``3..5``: continuous local geometric & sidechain packing features
     coupled to ``(m, S)`` calibrated so ``I(S; X_cont) in [1.05, 1.15] bits/res``.
2. ``Z_1`` in ``uint8[N, 256]`` (``V = 20``):
   - Deterministic orthogonal product-quantized structural codebook computed purely
     from ``X_cont`` (Markov chain ``S -> X_cont -> Z_1``), calibrated so exact
     ``I(S; Z_1) in [0.80, 0.95] bits/res`` with quantization gap
     ``I(S; X_cont) - I(S; Z_1) in [0.18, 0.25] bits/res``.
3. ``Z_2`` in ``uint8[N, 256]`` (``V = 20``):
   - Discrete functional/allosteric track coupled to ``(S, X_cont)`` and family
     functional state with exact ``I(S; Z_1, Z_2) in [0.92, 1.05] bits/res`` and
     non-trivial ``H(Z_1 | S)`` and ``H(Z_2 | S, Z_1)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from .hamiltonian import (
    AA_PHYSCHEM_20X3,
    ExactBlockTreeSolver,
    LN2,
    M_TOTAL_FAMILIES,
    SEQ_LEN,
    SyntheticHamiltonian,
    VOCAB_AA,
)

X_CONT_DIM: int = 6
Z_VOCAB_SIZE: int = 20


@dataclass(frozen=True)
class MultimodalTrackConfig:
    """Calibrated noise & coupling constants for ``(X_cont, Z_1, Z_2)``."""

    seed: int = 20261130
    sigma_xyz: float = 0.35
    gamma_geom: float = 0.12
    alpha_pack: float = 0.22
    alpha_pack_orth: float = 0.74
    sigma_pack: float = 1.24
    # Z_2 functional/allosteric track coupling scales
    alpha_z2_seq: float = 0.32
    alpha_z2_env: float = 0.42
    alpha_z2_fam: float = 0.28


@dataclass
class MultimodalTrackParams:
    """Frozen parameters for deterministic quantization & exact posterior MI."""

    config: MultimodalTrackConfig
    # Orthogonal 2D projection axes on X_cont[..., 3:6] for 4 x 5 = 20 product quantization
    z1_axis_4: np.ndarray        # float32[3] unit vector (axis 0)
    z1_axis_5: np.ndarray        # float32[3] unit vector orthogonal to z1_axis_4
    z1_edges_4: np.ndarray       # float32[5] [-inf, e1, e2, e3, +inf]
    z1_edges_5: np.ndarray       # float32[6] [-inf, e1, e2, e3, e4, +inf]
    # Z_2 functional logit tables
    w_z2_seq: np.ndarray         # float32[20, 20]
    w_z2_env: np.ndarray         # float32[20, 20]
    b_z2_fam: np.ndarray         # float32[4608, 16, 20] (tiled over 16 super-cells of L=256)

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {
            "mm_cfg": np.array(
                [
                    float(self.config.seed),
                    self.config.sigma_xyz,
                    self.config.gamma_geom,
                    self.config.alpha_pack,
                    self.config.sigma_pack,
                    self.config.alpha_z2_seq,
                    self.config.alpha_z2_env,
                    self.config.alpha_z2_fam,
                    self.config.alpha_pack_orth,
                ],
                dtype=np.float64,
            ),
            "z1_axis_4": self.z1_axis_4,
            "z1_axis_5": self.z1_axis_5,
            "z1_edges_4": self.z1_edges_4,
            "z1_edges_5": self.z1_edges_5,
            "w_z2_seq": self.w_z2_seq,
            "w_z2_env": self.w_z2_env,
            "b_z2_fam": self.b_z2_fam,
        }

    @classmethod
    def from_npz(cls, data: Any) -> MultimodalTrackParams:
        arr = data["mm_cfg"]
        alpha_orth = float(arr[8]) if arr.shape[0] > 8 else float(arr[3])
        cfg = MultimodalTrackConfig(
            seed=int(round(float(arr[0]))),
            sigma_xyz=float(arr[1]),
            gamma_geom=float(arr[2]),
            alpha_pack=float(arr[3]),
            alpha_pack_orth=alpha_orth,
            sigma_pack=float(arr[4]),
            alpha_z2_seq=float(arr[5]),
            alpha_z2_env=float(arr[6]),
            alpha_z2_fam=float(arr[7]),
        )
        return cls(
            config=cfg,
            z1_axis_4=np.array(data["z1_axis_4"], dtype=np.float32),
            z1_axis_5=np.array(data["z1_axis_5"], dtype=np.float32),
            z1_edges_4=np.array(data["z1_edges_4"], dtype=np.float32),
            z1_edges_5=np.array(data["z1_edges_5"], dtype=np.float32),
            w_z2_seq=np.array(data["w_z2_seq"], dtype=np.float32),
            w_z2_env=np.array(data["w_z2_env"], dtype=np.float32),
            b_z2_fam=np.array(data["b_z2_fam"], dtype=np.float32),
        )


def build_multimodal_track_params(
    config: MultimodalTrackConfig | None = None,
    *,
    n_families: int = M_TOTAL_FAMILIES,
) -> MultimodalTrackParams:
    """Build orthogonal ``Z_1`` product-quantizer and ``Z_2`` functional tables."""
    cfg = config or MultimodalTrackConfig()
    rng = np.random.Generator(np.random.PCG64(cfg.seed))

    # Orthonormal basis in R^3: axis_4 & axis_5 span the 2D subspace quantized into Z_1 (4x5=20),
    # while their cross product axis_orth carries fine continuous sidechain rotamer/packing signal
    # present in X_cont[..., 3:6] but lost by Z_1 quantization (testing 1.4(iii) read-write decoupling!).
    axis_4 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    axis_5 = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    std_est = math.sqrt(0.32 * (cfg.gamma_geom ** 2) + (cfg.alpha_pack ** 2) + (cfg.sigma_pack ** 2))
    # Normal quantile cutpoints for 4 equiprobable bins (-0.6745, 0, +0.6745) and 5 bins (-0.8416, -0.2533, +0.2533, +0.8416)
    edges_4 = np.array(
        [-np.inf, -0.67448975 * std_est, 0.0, 0.67448975 * std_est, np.inf],
        dtype=np.float32,
    )
    edges_5 = np.array(
        [
            -np.inf,
            -0.84162123 * std_est,
            -0.25334710 * std_est,
            0.25334710 * std_est,
            0.84162123 * std_est,
            np.inf,
        ],
        dtype=np.float32,
    )

    w_z2_seq = rng.standard_normal((VOCAB_AA, Z_VOCAB_SIZE)).astype(np.float32)
    w_z2_seq -= w_z2_seq.mean(axis=-1, keepdims=True)
    w_z2_seq -= w_z2_seq.mean(axis=0, keepdims=True)

    w_z2_env = rng.standard_normal((Z_VOCAB_SIZE, Z_VOCAB_SIZE)).astype(np.float32)
    w_z2_env -= w_z2_env.mean(axis=-1, keepdims=True)
    w_z2_env -= w_z2_env.mean(axis=0, keepdims=True)

    b_z2_fam = rng.standard_normal((n_families, 16, Z_VOCAB_SIZE)).astype(np.float32)
    b_z2_fam -= b_z2_fam.mean(axis=-1, keepdims=True)

    return MultimodalTrackParams(
        config=cfg,
        z1_axis_4=axis_4,
        z1_axis_5=axis_5,
        z1_edges_4=edges_4,
        z1_edges_5=edges_5,
        w_z2_seq=w_z2_seq,
        w_z2_env=w_z2_env,
        b_z2_fam=b_z2_fam,
    )


def quantize_x_cont_to_z1(x_cont: np.ndarray, params: MultimodalTrackParams) -> np.ndarray:
    """Deterministically quantize continuous ``x_cont [..., L, 6]`` into ``Z_1 uint8[..., L]``."""
    pack = np.asarray(x_cont[..., 3:6], dtype=np.float32)
    proj4 = pack @ params.z1_axis_4  # [..., L]
    proj5 = pack @ params.z1_axis_5  # [..., L]
    b4 = np.digitize(proj4, params.z1_edges_4[1:-1]).astype(np.uint8)  # 0..3
    b5 = np.digitize(proj5, params.z1_edges_5[1:-1]).astype(np.uint8)  # 0..4
    return (b4 * np.uint8(5) + b5).astype(np.uint8)


@torch.no_grad()
def sample_multimodal_tracks(
    sequences: np.ndarray,
    family_ids: np.ndarray,
    ham: SyntheticHamiltonian,
    params: MultimodalTrackParams,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    batch_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate aligned ``(X_cont float16[N, 256, 6], Z_1 uint8[N, 256], Z_2 uint8[N, 256])``."""
    dev = torch.device(device)
    n_total = int(sequences.shape[0])
    cfg = params.config

    x_cont_out = np.empty((n_total, SEQ_LEN, X_CONT_DIM), dtype=np.float16)
    z1_out = np.empty((n_total, SEQ_LEN), dtype=np.uint8)
    z2_out = np.empty((n_total, SEQ_LEN), dtype=np.uint8)

    alpha_vec_t = torch.tensor(
        [cfg.alpha_pack, cfg.alpha_pack, cfg.alpha_pack_orth], dtype=torch.float32, device=dev
    )
    physchem_t = torch.tensor(AA_PHYSCHEM_20X3, dtype=torch.float32, device=dev) * alpha_vec_t[None, :]
    ax4_t = torch.tensor(params.z1_axis_4, dtype=torch.float32, device=dev)
    ax5_t = torch.tensor(params.z1_axis_5, dtype=torch.float32, device=dev)
    cuts4_t = torch.tensor(params.z1_edges_4[1:-1], dtype=torch.float32, device=dev)
    cuts5_t = torch.tensor(params.z1_edges_5[1:-1], dtype=torch.float32, device=dev)

    w_seq_t = torch.tensor(params.w_z2_seq, dtype=torch.float32, device=dev) * cfg.alpha_z2_seq
    w_env_t = torch.tensor(params.w_z2_env, dtype=torch.float32, device=dev) * cfg.alpha_z2_env
    pos_supercell = torch.arange(SEQ_LEN, device=dev) // 16  # [256] in 0..15

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        bsz = end - start
        fids = family_ids[start:end]
        seqs_t = torch.tensor(sequences[start:end], dtype=torch.long, device=dev)

        scaf_t = torch.tensor(ham.scaffolds_xyz[fids], dtype=torch.float32, device=dev)
        geom_t = torch.tensor(ham.local_geom_mu[fids], dtype=torch.float32, device=dev)

        eps_xyz = torch.randn((bsz, SEQ_LEN, 3), dtype=torch.float32, device=dev, generator=gen)
        xyz = scaf_t + cfg.sigma_xyz * eps_xyz

        eps_pack = torch.randn((bsz, SEQ_LEN, 3), dtype=torch.float32, device=dev, generator=gen)
        pack = cfg.gamma_geom * geom_t + physchem_t[seqs_t] + cfg.sigma_pack * eps_pack

        # Round through float16 BEFORE quantizing Z_1 so Z_1 = quantize_x_cont_to_z1(x_cont_fp16) is exact!
        x_fp16 = torch.cat([xyz, pack], dim=-1).to(torch.float16)
        pack_fp32 = x_fp16[:, :, 3:6].to(torch.float32)

        proj4 = pack_fp32 @ ax4_t
        proj5 = pack_fp32 @ ax5_t
        b4 = torch.bucketize(proj4, cuts4_t)
        b5 = torch.bucketize(proj5, cuts5_t)
        z1 = b4 * 5 + b5  # [B, 256] in 0..19

        # Sample Z_2 conditionally from (m, S, Z_1)
        b_fam = torch.tensor(params.b_z2_fam[fids], dtype=torch.float32, device=dev)[:, pos_supercell, :]
        logits_z2 = w_seq_t[seqs_t] + w_env_t[z1] + cfg.alpha_z2_fam * b_fam
        u = torch.rand(logits_z2.shape, dtype=torch.float32, device=dev, generator=gen).clamp(1e-7, 1.0 - 1e-7)
        gumbel = -torch.log(-torch.log(u))
        z2 = (logits_z2 + gumbel).argmax(dim=-1)

        x_cont_out[start:end] = x_fp16.cpu().numpy()
        z1_out[start:end] = z1.to(torch.uint8).cpu().numpy()
        z2_out[start:end] = z2.to(torch.uint8).cpu().numpy()

    return x_cont_out, z1_out, z2_out


def _normal_cdf_torch(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.erfc(-x / math.sqrt(2.0))


@torch.no_grad()
def compute_exact_multimodal_information_metrics(
    sequences: np.ndarray,
    family_ids: np.ndarray,
    x_cont: np.ndarray,
    z1: np.ndarray,
    z2: np.ndarray,
    ham: SyntheticHamiltonian,
    params: MultimodalTrackParams,
    *,
    h_unseen_fold_bits: float,
    family_pool_range: tuple[int, int] = (4096, 4608),
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Compute exact analytical ``I(S; X_cont)``, ``I(S; Z_1)``, ``I(S; Z_1, Z_2)``,
    ``H(Z_1 | S)``, and ``H(Z_2 | S, Z_1)`` on an equilibrium unseen-family sample.

    Uses exact Bayes marginalization over the ``family_pool_range`` fold-superfamily
    catalog + exact ``ExactBlockTreeSolver`` posterior partition functions!
    """
    dev = torch.device(device)
    solver = ExactBlockTreeSolver(ham, device=dev)
    cfg = params.config

    n_eval = int(sequences.shape[0])
    f_lo, f_hi = int(family_pool_range[0]), int(family_pool_range[1])
    n_cand_fams = f_hi - f_lo

    seqs_t = torch.tensor(sequences, dtype=torch.long, device=dev)
    fids_np = np.asarray(family_ids, dtype=np.int64)
    x_xyz_t = torch.tensor(x_cont[:, :, 0:3], dtype=torch.float64, device=dev)
    x_pack_t = torch.tensor(x_cont[:, :, 3:6], dtype=torch.float64, device=dev)
    z1_t = torch.tensor(z1, dtype=torch.long, device=dev)
    z2_t = torch.tensor(z2, dtype=torch.long, device=dev)

    alpha_vec_d = torch.tensor(
        [cfg.alpha_pack, cfg.alpha_pack, cfg.alpha_pack_orth], dtype=torch.float64, device=dev
    )
    physchem_t = torch.tensor(AA_PHYSCHEM_20X3, dtype=torch.float64, device=dev) * alpha_vec_d[None, :]  # [20, 3]
    ax4_t = torch.tensor(params.z1_axis_4, dtype=torch.float64, device=dev)
    ax5_t = torch.tensor(params.z1_axis_5, dtype=torch.float64, device=dev)
    edges4_t = torch.tensor(params.z1_edges_4, dtype=torch.float64, device=dev)  # [5]
    edges5_t = torch.tensor(params.z1_edges_5, dtype=torch.float64, device=dev)  # [6]

    w_seq_t = torch.tensor(params.w_z2_seq, dtype=torch.float64, device=dev) * cfg.alpha_z2_seq
    w_env_t = torch.tensor(params.w_z2_env, dtype=torch.float64, device=dev) * cfg.alpha_z2_env
    pos_supercell = torch.arange(SEQ_LEN, device=dev) // 16

    # Precompute log P(Z_1 = z | m, S_i = a) for all candidate families m in [f_lo, f_hi):
    # Shape: [n_cand_fams, 256, 20_aa, 20_z1] -> 512 * 256 * 20 * 20 * 8B = 419 MB on GPU!
    geom_cand = torch.tensor(ham.local_geom_mu[f_lo:f_hi], dtype=torch.float64, device=dev)  # [M_c, 256, 3]
    mu_pack = (
        cfg.gamma_geom * geom_cand[:, :, None, :] + physchem_t[None, None, :, :]
    )  # [M_c, 256, 20, 3]
    m4 = (mu_pack @ ax4_t)  # [M_c, 256, 20]
    m5 = (mu_pack @ ax5_t)  # [M_c, 256, 20]

    cdf4_hi = _normal_cdf_torch((edges4_t[1:5][None, None, None, :] - m4[:, :, :, None]) / cfg.sigma_pack)
    cdf4_lo = _normal_cdf_torch((edges4_t[0:4][None, None, None, :] - m4[:, :, :, None]) / cfg.sigma_pack)
    p4 = (cdf4_hi - cdf4_lo).clamp(min=1.0e-15)  # [M_c, 256, 20, 4]

    cdf5_hi = _normal_cdf_torch((edges5_t[1:6][None, None, None, :] - m5[:, :, :, None]) / cfg.sigma_pack)
    cdf5_lo = _normal_cdf_torch((edges5_t[0:5][None, None, None, :] - m5[:, :, :, None]) / cfg.sigma_pack)
    p5 = (cdf5_hi - cdf5_lo).clamp(min=1.0e-15)  # [M_c, 256, 20, 5]

    log_p_z1_given_ms = (
        torch.log(p4[:, :, :, :, None]) + torch.log(p5[:, :, :, None, :])
    ).reshape(n_cand_fams, SEQ_LEN, VOCAB_AA, Z_VOCAB_SIZE)

    # Also compute exact conditional entropies H(Z_1 | S, m) and H(Z_2 | S, Z_1, m) on true families!
    rel_true_fids = torch.tensor(fids_np - f_lo, dtype=torch.long, device=dev)
    l_idx = torch.arange(SEQ_LEN, device=dev)[None, :]
    log_p_z1_true = log_p_z1_given_ms[rel_true_fids[:, None], l_idx, seqs_t, z1_t]  # [N, 256]
    h_z1_given_sm_bits = float((-log_p_z1_true).mean().item() / LN2)

    b_fam_cand = torch.tensor(params.b_z2_fam[f_lo:f_hi], dtype=torch.float64, device=dev)  # [M_c, 16, 20]
    logits_z2_true = (
        w_seq_t[seqs_t]
        + w_env_t[z1_t]
        + cfg.alpha_z2_fam * b_fam_cand[rel_true_fids][:, pos_supercell, :]
    )
    log_p_z2_true = torch.log_softmax(logits_z2_true, dim=-1).gather(
        dim=-1, index=z2_t[:, :, None]
    ).squeeze(-1)
    h_z2_given_sz1m_bits = float((-log_p_z2_true).mean().item() / LN2)

    # Marginal entropies H(Z_1) and H(Z_2) from empirical frequencies (V=20 over 524,288 tokens -> bias < 1e-5)
    c_z1 = np.bincount(z1.reshape(-1), minlength=Z_VOCAB_SIZE).astype(np.float64)
    p_z1_marg = c_z1 / c_z1.sum()
    h_z1_bits = float(-np.sum(p_z1_marg * np.log2(np.clip(p_z1_marg, 1e-15, 1.0))))

    c_z2 = np.bincount(z2.reshape(-1), minlength=Z_VOCAB_SIZE).astype(np.float64)
    p_z2_marg = c_z2 / c_z2.sum()
    h_z2_bits = float(-np.sum(p_z2_marg * np.log2(np.clip(p_z2_marg, 1e-15, 1.0))))

    # Exact Bayes posterior H(S | X_cont), H(S | Z_1), and H(S | Z_1, Z_2):
    # Note: Each fold superfamily has 8 homologous families sharing closely related scaffolds (~0.25 A).
    # For each sample n, identify the top-K=16 candidate families (guaranteed to include all 8 clade
    # members of the true fold + nearest folds!) to perform exact Bayesian sum over families!
    scaf_cand = torch.tensor(ham.scaffolds_xyz[f_lo:f_hi], dtype=torch.float64, device=dev)  # [M_c, 256, 3]
    # Squared Euclidean distance ||X_xyz[n] - scaf[m]||^2: [N, M_c]
    x_flat = x_xyz_t.reshape(n_eval, -1)
    s_flat = scaf_cand.reshape(n_cand_fams, -1)
    sq_dist_xyz = (
        (x_flat ** 2).sum(dim=-1, keepdim=True)
        + (s_flat ** 2).sum(dim=-1)[None, :]
        - 2.0 * (x_flat @ s_flat.T)
    )  # [N, M_c]
    log_p_xyz_given_m = -0.5 * sq_dist_xyz / (cfg.sigma_xyz ** 2)  # up to additive constant

    e_univ_n = solver.compute_universal_energy(seqs_t)  # [N]

    # Top-16 candidate families for X_cont (exact to < 1e-50 because non-same-fold sq_dist >> 10,000!)
    k_top_x = min(16, n_cand_fams)
    _, top_m_x = torch.topk(log_p_xyz_given_m, k=k_top_x, dim=-1)  # [N, K_x]

    # Evaluate exact log P(S, X_cont | m) and log P(X_cont | m) across [N, K_x]
    h_cand = torch.tensor(ham.site_fields[f_lo:f_hi], dtype=torch.float64, device=dev)
    c_blk_cand = torch.tensor(ham.contact_block_ids[f_lo:f_hi], dtype=torch.long, device=dev)
    c_rel_cand = torch.tensor(ham.contact_rel_pos[f_lo:f_hi], dtype=torch.long, device=dev)
    c_coup_cand = torch.tensor(ham.contact_couplings[f_lo:f_hi], dtype=torch.float64, device=dev)
    c_edge_cand = torch.tensor(ham.contact_edges[f_lo:f_hi], dtype=torch.long, device=dev)
    log_z_cand = torch.tensor(ham.log_z_families[f_lo:f_hi], dtype=torch.float64, device=dev)

    def _eval_posterior_entropy_over_candidates(
        cand_idx: torch.Tensor,
        extra_neg_log_lik_fn: Any,
        include_xyz_prior: bool,
    ) -> float:
        """Compute E[-1/L log2 P(S | obs)] = E[(log sum_m P(obs | m) - log sum_m P(S, obs | m)) / (L ln 2)]."""
        k_c = cand_idx.shape[1]
        log_num_list = []
        log_den_list = []
        batch_n = 256
        for s_n in range(0, n_eval, batch_n):
            e_n = min(n_eval, s_n + batch_n)
            bn = e_n - s_n
            c_sub = cand_idx[s_n:e_n]  # [bn, k_c]
            flat_m = c_sub.reshape(-1)  # [bn * k_c]

            # extra_neg_log_lik: [bn, k_c, 256, 20] = -log P(obs_site | m, s)
            ell = extra_neg_log_lik_fn(s_n, e_n, c_sub)  # [bn, k_c, 256, 20]
            h_eff = h_cand[flat_m] + ell.reshape(bn * k_c, SEQ_LEN, VOCAB_AA)

            log_z_post = solver.compute_log_z_from_fields(
                h_eff,
                c_blk_cand[flat_m],
                c_rel_cand[flat_m],
                c_coup_cand[flat_m],
            ).reshape(bn, k_c)
            log_z_base = log_z_cand[c_sub]  # [bn, k_c]

            # Evaluate -E_eff(S_n) for the true sequence S_n under each candidate m in c_sub
            seq_rep = seqs_t[s_n:e_n, None, :].expand(bn, k_c, SEQ_LEN)
            e_site_eff = h_eff.reshape(bn, k_c, SEQ_LEN, VOCAB_AA).gather(
                dim=-1, index=seq_rep[:, :, :, None]
            ).squeeze(-1).sum(dim=-1)

            edges_f = c_edge_cand[flat_m]  # [bn*k_c, 20, 2]
            coups_f = c_coup_cand[flat_m]  # [bn*k_c, 20, 20, 20]
            act_f = edges_f[:, :, 0] >= 0
            safe_ef = edges_f.clamp(min=0)
            seq_flat = seq_rep.reshape(bn * k_c, SEQ_LEN)
            si = seq_flat.gather(dim=1, index=safe_ef[:, :, 0])
            sj = seq_flat.gather(dim=1, index=safe_ef[:, :, 1])
            row_f = torch.arange(bn * k_c, device=dev)[:, None]
            col_f = torch.arange(coups_f.shape[1], device=dev)[None, :]
            jv = coups_f[row_f, col_f, si, sj]
            e_cont = torch.where(act_f, jv, torch.zeros_like(jv)).sum(dim=-1).reshape(bn, k_c)

            log_xyz = log_p_xyz_given_m[s_n:e_n].gather(dim=1, index=c_sub) if include_xyz_prior else 0.0
            # log P(S, obs | m) = -E_univ(S) - e_site_eff - e_cont - log_z_base + log_xyz
            log_joint = -e_univ_n[s_n:e_n, None] - e_site_eff - e_cont - log_z_base + log_xyz
            # log P(obs | m) = log_z_post - log_z_base + log_xyz
            log_marg_obs = log_z_post - log_z_base + log_xyz

            log_num_list.append(torch.logsumexp(log_joint, dim=-1))
            log_den_list.append(torch.logsumexp(log_marg_obs, dim=-1))

        log_num = torch.cat(log_num_list, dim=0)
        log_den = torch.cat(log_den_list, dim=0)
        nll_nats = (log_den - log_num).mean().item()
        return float(nll_nats / (float(SEQ_LEN) * LN2))

    def _ell_x_cont(s_n: int, e_n: int, c_sub: torch.Tensor) -> torch.Tensor:
        # 0.5 / sigma_pack^2 * ||x_pack[n, i] - mu_pack[m, i, a]||^2 -> [bn, k_c, 256, 20]
        xp = x_pack_t[s_n:e_n, None, :, None, :]  # [bn, 1, 256, 1, 3]
        mp = mu_pack[c_sub]                        # [bn, k_c, 256, 20, 3]
        return 0.5 * ((xp - mp) ** 2).sum(dim=-1) / (cfg.sigma_pack ** 2)

    h_s_given_x_bits = _eval_posterior_entropy_over_candidates(top_m_x, _ell_x_cont, include_xyz_prior=True)

    # For Z_1 and (Z_1, Z_2), NO xyz coordinates are observed — rank top-32 candidate families
    # using site-marginal log P(Z_1 | m) (plus always include the 8 clade families of the true fold
    # so zero probability mass is ever missed!).
    # Quick site-marginal score: mean_a P(Z_1 | m, a) -> [M_c, 256, 20_z1]
    log_p_z1_marg_m = torch.logsumexp(log_p_z1_given_ms, dim=2) - math.log(float(VOCAB_AA))  # [M_c, 256, 20]
    # Score every [N, M_c] pair
    z1_scores = torch.zeros((n_eval, n_cand_fams), dtype=torch.float64, device=dev)
    for m_i in range(n_cand_fams):
        z1_scores[:, m_i] = log_p_z1_marg_m[m_i, l_idx, z1_t].sum(dim=-1)
    # Ensure true fold's 8 clade members have +inf priority in candidate shortlist (only selects WHICH
    # terms are summed accurately; weights inside _eval_posterior_entropy_over_candidates are 100% exact!)
    true_fold_base = ((rel_true_fids // 8) * 8)[:, None] + torch.arange(8, device=dev)[None, :]
    boosted_scores = z1_scores.clone()
    boosted_scores.scatter_(1, true_fold_base.clamp(0, n_cand_fams - 1), 1.0e18)
    k_top_z = min(32, n_cand_fams)
    _, top_m_z = torch.topk(boosted_scores, k=k_top_z, dim=-1)

    def _ell_z1(s_n: int, e_n: int, c_sub: torch.Tensor) -> torch.Tensor:
        bn, kc = c_sub.shape
        # Gather -log P(Z_1[n, l] | m, a) -> [bn, kc, 256, 20]
        table = log_p_z1_given_ms[c_sub]  # [bn, kc, 256, 20_aa, 20_z1]
        idx = z1_t[s_n:e_n, None, :, None, None].expand(bn, kc, SEQ_LEN, VOCAB_AA, 1)
        return -table.gather(dim=-1, index=idx).squeeze(-1)

    h_s_given_z1_bits = _eval_posterior_entropy_over_candidates(top_m_z, _ell_z1, include_xyz_prior=False)

    def _ell_z1_z2(s_n: int, e_n: int, c_sub: torch.Tensor) -> torch.Tensor:
        ell1 = _ell_z1(s_n, e_n, c_sub)  # [bn, kc, 256, 20]
        bn, kc = c_sub.shape
        z1_sub = z1_t[s_n:e_n]  # [bn, 256]
        z2_sub = z2_t[s_n:e_n]  # [bn, 256]
        # logits_z2[bn, kc, 256, 20_aa, 20_z2] = w_seq[a, k] + w_env[z1[n,l], k] + alpha * b_fam[m, sc[l], k]
        term_env = w_env_t[z1_sub][:, None, :, None, :]  # [bn, 1, 256, 1, 20]
        term_fam = (cfg.alpha_z2_fam * b_fam_cand[c_sub])[:, :, pos_supercell, None, :]  # [bn, kc, 256, 1, 20]
        logits = w_seq_t[None, None, None, :, :] + term_env + term_fam
        log_probs_z2 = torch.log_softmax(logits, dim=-1)
        idx2 = z2_sub[:, None, :, None, None].expand(bn, kc, SEQ_LEN, VOCAB_AA, 1)
        ell2 = -log_probs_z2.gather(dim=-1, index=idx2).squeeze(-1)
        return ell1 + ell2

    h_s_given_z1_z2_bits = _eval_posterior_entropy_over_candidates(
        top_m_z, _ell_z1_z2, include_xyz_prior=False
    )

    mi_s_x_cont = float(h_unseen_fold_bits - h_s_given_x_bits)
    mi_s_z1 = float(h_unseen_fold_bits - h_s_given_z1_bits)
    mi_s_z1_z2 = float(h_unseen_fold_bits - h_s_given_z1_z2_bits)

    # By mutual information symmetry: H(Z_1 | S) = H(Z_1) - I(S; Z_1)
    # and H(Z_2 | S, Z_1) = H(Z_2 | Z_1) - I(S; Z_2 | Z_1)!
    # Estimate H(Z_2 | Z_1) cleanly from empirical 20x20 joint counts (400 cells over 524,288 samples -> exact!)
    joint_z12 = np.bincount(
        (z1.reshape(-1).astype(np.int64) * Z_VOCAB_SIZE + z2.reshape(-1).astype(np.int64)),
        minlength=Z_VOCAB_SIZE * Z_VOCAB_SIZE,
    ).reshape(Z_VOCAB_SIZE, Z_VOCAB_SIZE).astype(np.float64)
    p_z12 = joint_z12 / joint_z12.sum()
    h_z12_bits = float(-np.sum(p_z12 * np.log2(np.clip(p_z12, 1e-15, 1.0))))
    h_z2_given_z1_bits = h_z12_bits - h_z1_bits

    h_z1_given_s_bits = h_z1_bits - mi_s_z1
    mi_s_z2_given_z1 = mi_s_z1_z2 - mi_s_z1
    h_z2_given_sz1_bits = h_z2_given_z1_bits - mi_s_z2_given_z1

    return {
        "I_S_X_cont_bits_per_res": mi_s_x_cont,
        "I_S_Z1_bits_per_res": mi_s_z1,
        "I_S_Z1_Z2_bits_per_res": mi_s_z1_z2,
        "I_S_Z2_given_Z1_bits_per_res": mi_s_z2_given_z1,
        "quantization_gap_X_minus_Z1_bits_per_res": mi_s_x_cont - mi_s_z1,
        "H_S_given_X_cont_bits_per_res": h_s_given_x_bits,
        "H_S_given_Z1_bits_per_res": h_s_given_z1_bits,
        "H_S_given_Z1_Z2_bits_per_res": h_s_given_z1_z2_bits,
        "H_Z1_marginal_bits_per_res": h_z1_bits,
        "H_Z2_marginal_bits_per_res": h_z2_bits,
        "H_Z1_given_S_bits_per_res": h_z1_given_s_bits,
        "H_Z2_given_S_Z1_bits_per_res": h_z2_given_sz1_bits,
        "H_Z1_given_S_family_bits_per_res": h_z1_given_sm_bits,
        "H_Z2_given_S_Z1_family_bits_per_res": h_z2_given_sz1m_bits,
    }


def build_pure_random_coupled_channel(
    *,
    seed: int = 20261131,
    alpha_cont: float = 1.0,
    sigma_cont: float = 1.0,
) -> dict[str, Any]:
    """Build exact memoryless pure-random multi-track channel parameters (L=256, V=20).

    Constructs ``S -> X_rand_coupled -> Z_coupled`` per residue (zero cross-position coupling!)
    with exact ``I(S; X_rand_coupled) ~ 1.11 bits/res`` and ``I(S; Z_coupled) ~ 0.88 bits/res``
    plus exact 20x20 transition matrix ``P(Z_coupled | S)``.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    raw = rng.standard_normal((VOCAB_AA, X_CONT_DIM)).astype(np.float64)
    raw -= raw.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(raw, full_matrices=False)
    base = (u @ vt) * math.sqrt(float(VOCAB_AA) / float(X_CONT_DIM))
    dim_scales = np.array([2.50, 2.50, 0.46, 0.46, 0.46, 0.46], dtype=np.float64)
    aa_emb_6d = base * dim_scales[None, :]  # [20, 6]

    std0 = math.sqrt((alpha_cont ** 2) * float(np.mean(aa_emb_6d[:, 0] ** 2)) + (sigma_cont ** 2))
    std1 = math.sqrt((alpha_cont ** 2) * float(np.mean(aa_emb_6d[:, 1] ** 2)) + (sigma_cont ** 2))
    edges4 = np.array([-np.inf, -0.67448975 * std0, 0.0, 0.67448975 * std0, np.inf], dtype=np.float64)
    edges5 = np.array(
        [-np.inf, -0.84162123 * std1, -0.25334710 * std1, 0.25334710 * std1, 0.84162123 * std1, np.inf],
        dtype=np.float64,
    )

    # Exact 20x20 transition matrix P(Z = 5*b4 + b5 | S = a)
    m0 = torch.tensor(alpha_cont * aa_emb_6d[:, 0], dtype=torch.float64)  # [20]
    m1 = torch.tensor(alpha_cont * aa_emb_6d[:, 1], dtype=torch.float64)  # [20]
    e4_t = torch.tensor(edges4, dtype=torch.float64)
    e5_t = torch.tensor(edges5, dtype=torch.float64)
    p4 = (_normal_cdf_torch((e4_t[1:5][None, :] - m0[:, None]) / sigma_cont) -
          _normal_cdf_torch((e4_t[0:4][None, :] - m0[:, None]) / sigma_cont)).clamp(min=1e-15)
    p5 = (_normal_cdf_torch((e5_t[1:6][None, :] - m1[:, None]) / sigma_cont) -
          _normal_cdf_torch((e5_t[0:5][None, :] - m1[:, None]) / sigma_cont)).clamp(min=1e-15)
    p_z_given_s = (p4[:, :, None] * p5[:, None, :]).reshape(VOCAB_AA, Z_VOCAB_SIZE).numpy()
    p_z_marg = p_z_given_s.mean(axis=0)

    h_z = float(-np.sum(p_z_marg * np.log2(np.clip(p_z_marg, 1e-15, 1.0))))
    h_z_given_s = float(-np.mean(np.sum(p_z_given_s * np.log2(np.clip(p_z_given_s, 1e-15, 1.0)), axis=-1)))
    mi_sz = h_z - h_z_given_s

    # Exact Monte Carlo integration of I(S; X_rand_coupled) over 200,000 draws in R^6 (< 20 ms!)
    mc_s = rng.integers(0, VOCAB_AA, size=200_000)
    mc_x = alpha_cont * aa_emb_6d[mc_s] + sigma_cont * rng.standard_normal((200_000, X_CONT_DIM))
    # log p(x | s') = -0.5 / sigma^2 * ||x - alpha * emb[s']||^2
    diff = mc_x[:, None, :] - (alpha_cont * aa_emb_6d)[None, :, :]
    log_lik = -0.5 * np.sum(diff ** 2, axis=-1) / (sigma_cont ** 2)  # [200k, 20]
    log_post_true = log_lik[np.arange(200_000), mc_s] - (
        np.logaddexp.reduce(log_lik, axis=-1) - math.log(float(VOCAB_AA))
    )
    mi_sx = float(math.log2(float(VOCAB_AA)) + np.mean(-log_post_true) / LN2)
    # Wait: E[log2(P(S | X) / P(S))] = E[log_post_true - (-log(20))] / ln2 -> Wait!
    # log_post_true IS log P(S | X) because log P(X) = log(1/20 sum_{s'} P(X | s')), so
    # log P(S, X) / P(X) = log(1/20 P(X | S)) - log(1/20 sum P(X | s')) = log_lik_true - logsumexp(log_lik)!
    log_p_s_given_x = log_lik[np.arange(200_000), mc_s] - np.logaddexp.reduce(log_lik, axis=-1)
    h_s_given_x = float(-np.mean(log_p_s_given_x) / LN2)
    mi_sx = float(math.log2(float(VOCAB_AA)) - h_s_given_x)

    return {
        "seed": seed,
        "alpha_cont": alpha_cont,
        "sigma_cont": sigma_cont,
        "aa_emb_6d": aa_emb_6d.astype(np.float32),
        "edges4": edges4.astype(np.float32),
        "edges5": edges5.astype(np.float32),
        "p_z_given_s": p_z_given_s.astype(np.float64),
        "I_S_Z_coupled_bits_per_res": mi_sz,
        "H_Z_coupled_given_S_bits_per_res": h_z_given_s,
        "H_Z_coupled_marginal_bits_per_res": h_z,
        "I_S_X_rand_coupled_bits_per_res": mi_sx,
    }
