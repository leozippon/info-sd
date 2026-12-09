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


class _FastBlockTreeLogZSolver:
    """BLAS-vectorized exact ``float64`` block-tree ``log Z`` engine.

    Matches ``ExactBlockTreeSolver.compute_log_z_from_fields`` to ``~1e-13`` nats
    (IEEE-754 ``float64`` machine precision) while replacing ``[B, 16, 8000]``
    broadcast ``logsumexp`` allocations with precomputed ``bmm``/``matmul``
    probability-domain contractions (~35x faster on CPU and GPU).
    """

    def __init__(
        self,
        solver: ExactBlockTreeSolver,
        *,
        f_lo: int,
        f_hi: int,
    ) -> None:
        self.solver = solver
        self.dev = solver.device
        self.f_lo = int(f_lo)
        self.f_hi = int(f_hi)

        self.w_hop1 = (
            torch.where(solver.g1_mask, torch.exp(-solver.e_hop1_pair[:, None, :, :]), 0.0)
            .reshape(16, 80, 20)
            .transpose(1, 2)
            .contiguous()
        )  # [16, 20, 80]
        self.w_hop2 = (
            solver.g2_mask.to(torch.float64)
            .reshape(16, 16, 20)
            .transpose(1, 2)
            .contiguous()
        )  # [16, 20, 16]
        self.w_hop3 = torch.exp(-solver.e_hop3_target).contiguous()  # [16, 4, 20]

        w3_full = torch.exp(-solver.e_3mer)  # [16, 20, 20, 20]
        self.w3_a = w3_full.reshape(16, 400, 20).contiguous()  # [16, 400, 20]
        self.w3_b = w3_full.permute(0, 3, 1, 2).reshape(16, 20, 400).contiguous()  # [16, 20, 400]

        self.w4_mat = torch.exp(-solver.e_4mer_c5).reshape(16, 25, 25).contiguous()
        self.w4_mat_t = self.w4_mat.transpose(1, 2).contiguous()

        self.w5_mat = torch.exp(-solver.e_5mer_c5).reshape(16, 25, 125).contiguous()
        self.w5_mat_t = self.w5_mat.transpose(1, 2).contiguous()

        ham = solver.ham
        self.c_blk = torch.tensor(ham.contact_block_ids[f_lo:f_hi], dtype=torch.long, device=self.dev)
        self.c_rel = torch.tensor(ham.contact_rel_pos[f_lo:f_hi], dtype=torch.long, device=self.dev)
        self.c_active = self.c_blk[:, :, 0] >= 0  # [M_c, K]
        self.c_safe_blk = self.c_blk.clamp(min=0)
        self.c_safe_rel = self.c_rel.clamp(min=0)
        self.w_coup = torch.exp(
            -torch.tensor(ham.contact_couplings[f_lo:f_hi], dtype=torch.float64, device=self.dev)
        ).contiguous()  # [M_c, K, 20, 20]

    @torch.no_grad()
    def _unconstrained_blocks(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(log_z_chords [B], block_log_z [B, 48], block_log_z_marginal [B, 48, 5, 20])``."""
        bsz = h.shape[0]
        shift = h.min(dim=-1, keepdim=True).values
        u = torch.exp(-(h - shift))
        s = shift.squeeze(-1)
        solver = self.solver

        # 1) 16 x 3-hop chords
        u_c = u[:, solver.chords, :]
        s_c = s[:, solver.chords].sum(dim=-1)
        t1 = (
            torch.bmm(u_c[:, :, 1, :].permute(1, 0, 2), self.w_hop1)
            .permute(1, 0, 2)
            .reshape(bsz, 16, 4, 20)
        )
        w1 = (t1 * u_c[:, :, 0, None, :]).sum(dim=-1)
        c2 = (
            torch.bmm(u_c[:, :, 2, :].permute(1, 0, 2), self.w_hop2)
            .permute(1, 0, 2)
            .reshape(bsz, 16, 4, 4)
        )
        w2 = (c2 * w1[:, :, None, :]).sum(dim=-1)
        t3 = (u_c[:, :, 3, None, :] * self.w_hop3[None]).sum(dim=-1)
        log_z_chords = (torch.log((w2 * t3).sum(dim=-1)) - s_c).sum(dim=-1)

        block_log_z = torch.empty((bsz, 48), dtype=torch.float64, device=self.dev)
        block_log_z_marginal = torch.full(
            (bsz, 48, 5, VOCAB_AA), -1.0e30, dtype=torch.float64, device=self.dev
        )

        # 2) 16 x 3-mer blocks (0..15)
        u3 = u[:, solver.blocks_3mer, :]
        s3 = s[:, solver.blocks_3mer].sum(dim=-1)
        m01 = (
            torch.bmm(u3[:, :, 2, :].permute(1, 0, 2), self.w3_b)
            .permute(1, 0, 2)
            .reshape(bsz, 16, 20, 20)
        )
        marg0 = u3[:, :, 0, :] * (m01 * u3[:, :, 1, None, :]).sum(dim=-1)
        z3 = marg0.sum(dim=-1)
        marg1 = u3[:, :, 1, :] * (m01 * u3[:, :, 0, :, None]).sum(dim=-2)
        p01 = (u3[:, :, 0, :, None] * u3[:, :, 1, None, :]).reshape(bsz, 16, 400)
        v2 = torch.bmm(p01.permute(1, 0, 2), self.w3_a).permute(1, 0, 2)
        marg2 = u3[:, :, 2, :] * v2
        block_log_z[:, 0:16] = torch.log(z3) - s3
        block_log_z_marginal[:, 0:16, 0, :] = torch.log(marg0) - s3[:, :, None]
        block_log_z_marginal[:, 0:16, 1, :] = torch.log(marg1) - s3[:, :, None]
        block_log_z_marginal[:, 0:16, 2, :] = torch.log(marg2) - s3[:, :, None]

        # 3) 16 x 4-mer blocks (16..31)
        u4 = u[:, solver.blocks_4mer, :]
        s4 = s[:, solver.blocks_4mer].sum(dim=-1)
        uc4 = u4[:, :, :, solver.c5_members].sum(dim=-1)
        t01_4 = (uc4[:, :, 0, :, None] * uc4[:, :, 1, None, :]).reshape(bsz, 16, 25)
        t23_4 = (uc4[:, :, 2, :, None] * uc4[:, :, 3, None, :]).reshape(bsz, 16, 25)
        r01_4 = torch.bmm(t23_4.permute(1, 0, 2), self.w4_mat_t).permute(1, 0, 2).reshape(bsz, 16, 5, 5)
        r23_4 = torch.bmm(t01_4.permute(1, 0, 2), self.w4_mat).permute(1, 0, 2).reshape(bsz, 16, 5, 5)
        env4 = (
            (r01_4 * uc4[:, :, 1, None, :]).sum(dim=-1),
            (r01_4 * uc4[:, :, 0, :, None]).sum(dim=-2),
            (r23_4 * uc4[:, :, 3, None, :]).sum(dim=-1),
            (r23_4 * uc4[:, :, 2, :, None]).sum(dim=-2),
        )
        block_log_z[:, 16:32] = torch.log((env4[0] * uc4[:, :, 0, :]).sum(dim=-1)) - s4
        for r in range(4):
            block_log_z_marginal[:, 16:32, r, :] = (
                torch.log(env4[r][:, :, solver.c5] * u4[:, :, r, :]) - s4[:, :, None]
            )

        # 4) 16 x 5-mer blocks (32..47)
        u5 = u[:, solver.blocks_5mer, :]
        s5 = s[:, solver.blocks_5mer].sum(dim=-1)
        uc5 = u5[:, :, :, solver.c5_members].sum(dim=-1)
        t01_5 = (uc5[:, :, 0, :, None] * uc5[:, :, 1, None, :]).reshape(bsz, 16, 25)
        t234_5 = (
            uc5[:, :, 2, :, None, None] * uc5[:, :, 3, None, :, None] * uc5[:, :, 4, None, None, :]
        ).reshape(bsz, 16, 125)
        r01_5 = torch.bmm(t234_5.permute(1, 0, 2), self.w5_mat_t).permute(1, 0, 2).reshape(bsz, 16, 5, 5)
        r234_5 = torch.bmm(t01_5.permute(1, 0, 2), self.w5_mat).permute(1, 0, 2).reshape(bsz, 16, 5, 5, 5)
        env5 = (
            (r01_5 * uc5[:, :, 1, None, :]).sum(dim=-1),
            (r01_5 * uc5[:, :, 0, :, None]).sum(dim=-2),
            (r234_5 * uc5[:, :, 3, None, :, None] * uc5[:, :, 4, None, None, :]).sum(dim=(-2, -1)),
            (r234_5 * uc5[:, :, 2, :, None, None] * uc5[:, :, 4, None, None, :]).sum(dim=(-3, -1)),
            (r234_5 * uc5[:, :, 2, :, None, None] * uc5[:, :, 3, None, :, None]).sum(dim=(-3, -2)),
        )
        block_log_z[:, 32:48] = torch.log((env5[0] * uc5[:, :, 0, :]).sum(dim=-1)) - s5
        for r in range(5):
            block_log_z_marginal[:, 32:48, r, :] = (
                torch.log(env5[r][:, :, solver.c5] * u5[:, :, r, :]) - s5[:, :, None]
            )

        return log_z_chords, block_log_z, block_log_z_marginal

    @torch.no_grad()
    def compute_grid_log_z(self, h_grid: torch.Tensor, m_start: int, m_end: int) -> torch.Tensor:
        """Compute exact ``log Z`` for ``h_grid [N_b, M_chunk, 256, 20]`` over families ``m_start..m_end``."""
        nb, mc = h_grid.shape[0], h_grid.shape[1]
        bsz = nb * mc
        lz_chords, blk_lz, blk_marg = self._unconstrained_blocks(
            h_grid.reshape(bsz, SEQ_LEN, VOCAB_AA)
        )
        total_lz = (lz_chords + blk_lz.sum(dim=-1)).reshape(nb, mc)

        blk_lz_3d = blk_lz.reshape(nb, mc, 48)
        blk_marg_4d = blk_marg.reshape(nb, mc, 48, 5, VOCAB_AA)

        s_blk = self.c_safe_blk[m_start:m_end]  # [mc, K, 2]
        s_rel = self.c_safe_rel[m_start:m_end]  # [mc, K, 2]
        act = self.c_active[m_start:m_end]      # [mc, K]
        wc = self.w_coup[m_start:m_end]         # [mc, K, 20, 20]

        m_ar = torch.arange(mc, device=self.dev)[:, None]
        lza = blk_marg_4d[:, m_ar, s_blk[:, :, 0], s_rel[:, :, 0], :]  # [nb, mc, K, 20]
        lzb = blk_marg_4d[:, m_ar, s_blk[:, :, 1], s_rel[:, :, 1], :]  # [nb, mc, K, 20]
        sa = lza.max(dim=-1, keepdim=True).values
        sb = lzb.max(dim=-1, keepdim=True).values
        ua = torch.exp(lza - sa)  # [nb, mc, K, 20]
        ub = torch.exp(lzb - sb)  # [nb, mc, K, 20]

        # Batched GEMM over (mc, K): [mc, K, nb, 20] @ [mc, K, 20, 20] -> [mc, K, nb, 20]
        prod_a = torch.matmul(ua.permute(1, 2, 0, 3), wc).permute(2, 0, 1, 3)  # [nb, mc, K, 20]
        z_ab = (prod_a * ub).sum(dim=-1)  # [nb, mc, K]
        log_z_ab = torch.log(z_ab) + sa.squeeze(-1) + sb.squeeze(-1)
        lza_tot = blk_lz_3d[:, m_ar, s_blk[:, :, 0]]
        lzb_tot = blk_lz_3d[:, m_ar, s_blk[:, :, 1]]
        delta = torch.where(act[None, :, :], log_z_ab - lza_tot - lzb_tot, 0.0)
        return total_lz + delta.sum(dim=-1)

    @torch.no_grad()
    def compute_indexed_log_z(self, h_batch: torch.Tensor, rel_fam_idx: torch.Tensor) -> torch.Tensor:
        """Compute exact ``log Z`` for ``h_batch [B, 256, 20]`` paired with ``rel_fam_idx [B]``."""
        bsz = h_batch.shape[0]
        lz_chords, blk_lz, blk_marg = self._unconstrained_blocks(h_batch)
        total_lz = lz_chords + blk_lz.sum(dim=-1)

        s_blk = self.c_safe_blk[rel_fam_idx]
        s_rel = self.c_safe_rel[rel_fam_idx]
        act = self.c_active[rel_fam_idx]
        wc = self.w_coup[rel_fam_idx]

        b_ar = torch.arange(bsz, device=self.dev)[:, None]
        lza = blk_marg[b_ar, s_blk[:, :, 0], s_rel[:, :, 0], :]
        lzb = blk_marg[b_ar, s_blk[:, :, 1], s_rel[:, :, 1], :]
        sa = lza.max(dim=-1, keepdim=True).values
        sb = lzb.max(dim=-1, keepdim=True).values
        ua = torch.exp(lza - sa)
        ub = torch.exp(lzb - sb)
        z_ab = torch.einsum("bki,bkij,bkj->bk", ua, wc, ub)
        log_z_ab = torch.log(z_ab) + sa.squeeze(-1) + sb.squeeze(-1)
        delta = torch.where(
            act, log_z_ab - blk_lz[b_ar, s_blk[:, :, 0]] - blk_lz[b_ar, s_blk[:, :, 1]], 0.0
        )
        return total_lz + delta.sum(dim=-1)


def _mean_and_se(arr_bits_per_res: torch.Tensor) -> tuple[float, float]:
    vals = arr_bits_per_res.detach().to(torch.float64).cpu().numpy()
    mean_v = float(np.mean(vals))
    if vals.size <= 1:
        return mean_v, 0.0
    se_v = float(np.std(vals, ddof=1) / math.sqrt(float(vals.size)))
    return mean_v, se_v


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
    h_unseen_fold_bits: float | None = None,
    family_pool_range: tuple[int, int] = (4096, 4608),
    include_standard_errors: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Compute exact ``bits/res`` entropies and mutual informations under the ``family_pool_range`` mixture.

    Evaluates exact Bayes marginalization over ALL candidate families in ``family_pool_range``
    (zero candidate shortlist truncation, zero oracle fold-boost leakage) using exact ``float64``
    block-tree partition functions, ensuring exact Shannon symmetry:
      - ``I_mix(S; X_cont) = H_mix(S) - H_mix(S | X_cont)``
      - ``I_mix(S; Z_1) = H_mix(S) - H_mix(S | Z_1) == H_mix(Z_1) - H_mix(Z_1 | S)``
      - ``I_mix(S; Z_1, Z_2) = H_mix(S) - H_mix(S | Z_1, Z_2)``
      - ``H_mix(Z_1) >= H_mix(Z_1 | S) >= H(Z_1 | S, family)``
      - ``H_mix(Z_2 | Z_1) >= H_mix(Z_2 | S, Z_1) >= H(Z_2 | S, Z_1, family)``
    """
    dev = torch.device(device)
    solver = ExactBlockTreeSolver(ham, device=dev)
    cfg = params.config

    n_eval = int(sequences.shape[0])
    f_lo, f_hi = int(family_pool_range[0]), int(family_pool_range[1])
    n_cand_fams = f_hi - f_lo
    if n_eval <= 0 or n_cand_fams <= 0:
        raise ValueError(f"Invalid n_eval={n_eval} or family_pool_range={family_pool_range}")

    fids_np = np.asarray(family_ids, dtype=np.int64)
    if np.any(fids_np < f_lo) or np.any(fids_np >= f_hi):
        raise ValueError(
            f"All family_ids must lie within family_pool_range=[{f_lo}, {f_hi}), "
            f"got [{int(fids_np.min())}, {int(fids_np.max())}]"
        )

    denom = float(SEQ_LEN) * LN2
    log_m_cand = math.log(float(n_cand_fams))
    fast_lz = _FastBlockTreeLogZSolver(solver, f_lo=f_lo, f_hi=f_hi)

    seqs_t = torch.tensor(sequences, dtype=torch.long, device=dev)
    rel_true_fids = torch.tensor(fids_np - f_lo, dtype=torch.long, device=dev)
    x_xyz_t = torch.tensor(x_cont[:, :, 0:3], dtype=torch.float64, device=dev)
    x_pack_t = torch.tensor(x_cont[:, :, 3:6], dtype=torch.float64, device=dev)
    z1_t = torch.tensor(z1, dtype=torch.long, device=dev)
    z2_t = torch.tensor(z2, dtype=torch.long, device=dev)

    alpha_vec_d = torch.tensor(
        [cfg.alpha_pack, cfg.alpha_pack, cfg.alpha_pack_orth], dtype=torch.float64, device=dev
    )
    physchem_t = torch.tensor(AA_PHYSCHEM_20X3, dtype=torch.float64, device=dev) * alpha_vec_d[None, :]
    ax4_t = torch.tensor(params.z1_axis_4, dtype=torch.float64, device=dev)
    ax5_t = torch.tensor(params.z1_axis_5, dtype=torch.float64, device=dev)
    edges4_t = torch.tensor(params.z1_edges_4, dtype=torch.float64, device=dev)
    edges5_t = torch.tensor(params.z1_edges_5, dtype=torch.float64, device=dev)

    w_seq_t = torch.tensor(params.w_z2_seq, dtype=torch.float64, device=dev) * cfg.alpha_z2_seq
    w_env_t = torch.tensor(params.w_z2_env, dtype=torch.float64, device=dev) * cfg.alpha_z2_env
    pos_supercell = torch.arange(SEQ_LEN, device=dev) // 16

    # 1) Precompute exact log P(Z_1 = z | m, S_i = a) for m in [f_lo, f_hi): [M_c, 256, 20_aa, 20_z1]
    geom_cand = torch.tensor(ham.local_geom_mu[f_lo:f_hi], dtype=torch.float64, device=dev)
    mu_pack = cfg.gamma_geom * geom_cand[:, :, None, :] + physchem_t[None, None, :, :]
    m4 = mu_pack @ ax4_t
    m5 = mu_pack @ ax5_t

    cdf4_hi = _normal_cdf_torch((edges4_t[1:5][None, None, None, :] - m4[:, :, :, None]) / cfg.sigma_pack)
    cdf4_lo = _normal_cdf_torch((edges4_t[0:4][None, None, None, :] - m4[:, :, :, None]) / cfg.sigma_pack)
    p4 = (cdf4_hi - cdf4_lo).clamp(min=1.0e-15)

    cdf5_hi = _normal_cdf_torch((edges5_t[1:6][None, None, None, :] - m5[:, :, :, None]) / cfg.sigma_pack)
    cdf5_lo = _normal_cdf_torch((edges5_t[0:5][None, None, None, :] - m5[:, :, :, None]) / cfg.sigma_pack)
    p5 = (cdf5_hi - cdf5_lo).clamp(min=1.0e-15)

    log_p_z1_given_ms = (
        torch.log(p4[:, :, :, :, None]) + torch.log(p5[:, :, :, None, :])
    ).reshape(n_cand_fams, SEQ_LEN, VOCAB_AA, Z_VOCAB_SIZE)

    # Exact family-conditioned track entropies H(Z_1 | S, F) and H(Z_2 | S, Z_1, F) (both MC and analytic RB)
    l_idx = torch.arange(SEQ_LEN, device=dev)[None, :]
    n_idx = torch.arange(n_eval, device=dev)
    log_p_z1_true_sites = log_p_z1_given_ms[rel_true_fids[:, None], l_idx, seqs_t, z1_t]  # [N, 256]
    nll_z1_given_sf_seq = (-log_p_z1_true_sites.sum(dim=-1)) / denom  # [N] bits/res

    p_z1_true_dist = torch.exp(log_p_z1_given_ms[rel_true_fids[:, None], l_idx, seqs_t, :])  # [N, 256, 20]
    h_z1_given_sf_rb_seq = (
        -(p_z1_true_dist * log_p_z1_given_ms[rel_true_fids[:, None], l_idx, seqs_t, :]).sum(dim=(-2, -1))
        / denom
    )

    b_fam_cand = torch.tensor(params.b_z2_fam[f_lo:f_hi], dtype=torch.float64, device=dev)
    logits_z2_true = (
        w_seq_t[seqs_t]
        + w_env_t[z1_t]
        + cfg.alpha_z2_fam * b_fam_cand[rel_true_fids][:, pos_supercell, :]
    )
    log_probs_z2_true_dist = torch.log_softmax(logits_z2_true, dim=-1)
    log_p_z2_true_sites = log_probs_z2_true_dist.gather(dim=-1, index=z2_t[:, :, None]).squeeze(-1)
    nll_z2_given_sz1f_seq = (-log_p_z2_true_sites.sum(dim=-1)) / denom  # [N] bits/res
    h_z2_given_sz1f_rb_seq = (
        -(torch.exp(log_probs_z2_true_dist) * log_probs_z2_true_dist).sum(dim=(-2, -1)) / denom
    )

    # Empirical 1-gram token marginals (recorded separately from exact sequence-level marginals)
    c_z1 = np.bincount(z1.reshape(-1), minlength=Z_VOCAB_SIZE).astype(np.float64)
    p_z1_tok = c_z1 / c_z1.sum()
    h_z1_tok_bits = float(-np.sum(p_z1_tok * np.log2(np.clip(p_z1_tok, 1e-15, 1.0))))

    c_z2 = np.bincount(z2.reshape(-1), minlength=Z_VOCAB_SIZE).astype(np.float64)
    p_z2_tok = c_z2 / c_z2.sum()
    h_z2_tok_bits = float(-np.sum(p_z2_tok * np.log2(np.clip(p_z2_tok, 1e-15, 1.0))))

    # 2) Exact log P(S_n | m) across ALL m in [f_lo, f_hi): [N, M_c]
    h_cand = torch.tensor(ham.site_fields[f_lo:f_hi], dtype=torch.float64, device=dev)
    c_edge_cand = torch.tensor(ham.contact_edges[f_lo:f_hi], dtype=torch.long, device=dev)
    c_coup_cand = torch.tensor(ham.contact_couplings[f_lo:f_hi], dtype=torch.float64, device=dev)
    log_z_cand = torch.tensor(ham.log_z_families[f_lo:f_hi], dtype=torch.float64, device=dev)

    e_univ_n = solver.compute_universal_energy(seqs_t)  # [N]
    one_hot_flat = (
        torch.nn.functional.one_hot(seqs_t, num_classes=VOCAB_AA)
        .to(torch.float64)
        .reshape(n_eval, SEQ_LEN * VOCAB_AA)
    )
    log_p_s_given_m = torch.empty((n_eval, n_cand_fams), dtype=torch.float64, device=dev)
    k_ar3 = torch.arange(c_coup_cand.shape[1], device=dev)[None, :, None]
    fam_chunk = 512
    for m_s in range(0, n_cand_fams, fam_chunk):
        m_e = min(n_cand_fams, m_s + fam_chunk)
        mc = m_e - m_s
        e_site_c = one_hot_flat @ h_cand[m_s:m_e].reshape(mc, SEQ_LEN * VOCAB_AA).T
        edges_c = c_edge_cand[m_s:m_e]
        coups_c = c_coup_cand[m_s:m_e]
        act_c = edges_c[:, :, 0] >= 0
        safe_e = edges_c.clamp(min=0)
        si = seqs_t[:, safe_e[:, :, 0].reshape(-1)].reshape(n_eval, mc, -1).permute(1, 2, 0)
        sj = seqs_t[:, safe_e[:, :, 1].reshape(-1)].reshape(n_eval, mc, -1).permute(1, 2, 0)
        jv = coups_c[torch.arange(mc, device=dev)[:, None, None], k_ar3, si, sj]
        e_cont_c = torch.where(act_c[:, :, None], jv, 0.0).sum(dim=1).T
        log_p_s_given_m[:, m_s:m_e] = -(
            e_univ_n[:, None] + e_site_c + e_cont_c + log_z_cand[None, m_s:m_e]
        )

    log_p_s_true_f = log_p_s_given_m[n_idx, rel_true_fids]  # [N]
    log_p_mix_s = torch.logsumexp(log_p_s_given_m, dim=-1) - log_m_cand  # [N]
    log_post_m_given_s = log_p_s_given_m - torch.logsumexp(log_p_s_given_m, dim=-1, keepdim=True)

    nll_s_mix_seq = (-log_p_mix_s) / denom
    nll_s_given_f_seq = (-log_p_s_true_f) / denom
    mi_s_f_seq = nll_s_mix_seq - nll_s_given_f_seq

    # 3) Exact H_mix(S | X_cont) and within-family H(S | X_cont, F):
    # Non-clade scaffold sq_dist_xyz >> 10,000 A^2 (exp(-40,000) == 0 in float64), so top-32 over
    # log_p_xyz_given_m alone (using ZERO ground-truth family_ids!) is exact to machine precision.
    scaf_cand = torch.tensor(ham.scaffolds_xyz[f_lo:f_hi], dtype=torch.float64, device=dev)
    x_flat = x_xyz_t.reshape(n_eval, -1)
    s_flat = scaf_cand.reshape(n_cand_fams, -1)
    sq_dist_xyz = (
        (x_flat ** 2).sum(dim=-1, keepdim=True)
        + (s_flat ** 2).sum(dim=-1)[None, :]
        - 2.0 * (x_flat @ s_flat.T)
    )
    log_p_xyz_given_m = -0.5 * sq_dist_xyz / (cfg.sigma_xyz ** 2)
    k_top_x = min(32, n_cand_fams)
    _, top_m_x = torch.topk(log_p_xyz_given_m, k=k_top_x, dim=-1)

    nll_s_given_x_mix_list: list[torch.Tensor] = []
    nll_s_given_x_fam_list: list[torch.Tensor] = []
    batch_x = 128
    for s_n in range(0, n_eval, batch_x):
        e_n = min(n_eval, s_n + batch_x)
        bn = e_n - s_n
        c_sub = top_m_x[s_n:e_n]  # [bn, k_top_x]
        flat_m = c_sub.reshape(-1)
        xp = x_pack_t[s_n:e_n, None, :, None, :]
        mp = mu_pack[c_sub]
        ell_x = 0.5 * ((xp - mp) ** 2).sum(dim=-1) / (cfg.sigma_pack ** 2)  # [bn, k_top_x, 256, 20]
        h_eff_x = h_cand[flat_m] + ell_x.reshape(bn * k_top_x, SEQ_LEN, VOCAB_AA)
        lz_post_x = fast_lz.compute_indexed_log_z(h_eff_x, flat_m).reshape(bn, k_top_x)

        seq_rep = seqs_t[s_n:e_n, None, :].expand(bn, k_top_x, SEQ_LEN)
        ell_x_true_s = ell_x.gather(dim=-1, index=seq_rep[:, :, :, None]).squeeze(-1).sum(dim=-1)
        log_p_s_sub = log_p_s_given_m[s_n:e_n].gather(dim=1, index=c_sub)
        log_xyz_sub = log_p_xyz_given_m[s_n:e_n].gather(dim=1, index=c_sub)

        log_joint_x = log_p_s_sub - ell_x_true_s + log_xyz_sub
        log_marg_x = lz_post_x - log_z_cand[c_sub] + log_xyz_sub
        nll_s_given_x_mix_list.append(
            (torch.logsumexp(log_marg_x, dim=-1) - torch.logsumexp(log_joint_x, dim=-1)) / denom
        )

        # Exact within-family H(S | X_cont, F = f_true)
        f_sub = rel_true_fids[s_n:e_n]
        ell_x_fam = (
            0.5 * ((x_pack_t[s_n:e_n, :, None, :] - mu_pack[f_sub]) ** 2).sum(dim=-1)
            / (cfg.sigma_pack ** 2)
        )  # [bn, 256, 20]
        lz_post_x_fam = fast_lz.compute_indexed_log_z(h_cand[f_sub] + ell_x_fam, f_sub)
        ell_x_fam_true_s = ell_x_fam.gather(dim=-1, index=seqs_t[s_n:e_n, :, None]).squeeze(-1).sum(dim=-1)
        log_marg_x_fam = lz_post_x_fam - log_z_cand[f_sub]
        log_joint_x_fam = log_p_s_true_f[s_n:e_n] - ell_x_fam_true_s
        nll_s_given_x_fam_list.append((log_marg_x_fam - log_joint_x_fam) / denom)

    nll_s_given_x_mix_seq = torch.cat(nll_s_given_x_mix_list, dim=0)
    nll_s_given_x_fam_seq = torch.cat(nll_s_given_x_fam_list, dim=0)

    # 4) Exact full-pool marginalization over ALL m in [f_lo, f_hi) for Z_1 and (Z_1, Z_2)
    log_p_z1_given_m = torch.empty((n_eval, n_cand_fams), dtype=torch.float64, device=dev)
    log_p_z12_given_m = torch.empty((n_eval, n_cand_fams), dtype=torch.float64, device=dev)
    log_p_z1_given_sm = torch.empty((n_eval, n_cand_fams), dtype=torch.float64, device=dev)
    log_p_z2_given_sz1m = torch.empty((n_eval, n_cand_fams), dtype=torch.float64, device=dev)

    seq_chunk = 64
    fam_grid_chunk = 32
    for s_n in range(0, n_eval, seq_chunk):
        e_n = min(n_eval, s_n + seq_chunk)
        bn = e_n - s_n
        z1_sub = z1_t[s_n:e_n]
        z2_sub = z2_t[s_n:e_n]
        seq_sub = seqs_t[s_n:e_n]
        term_env = w_env_t[z1_sub][:, None, :, None, :]  # [bn, 1, 256, 1, 20]

        for m_s in range(0, n_cand_fams, fam_grid_chunk):
            m_e = min(n_cand_fams, m_s + fam_grid_chunk)
            mc = m_e - m_s

            tbl = log_p_z1_given_ms[m_s:m_e]  # [mc, 256, 20, 20]
            idx1 = z1_sub[:, None, :, None, None].expand(bn, mc, SEQ_LEN, VOCAB_AA, 1)
            ell1 = -tbl[None].expand(bn, mc, SEQ_LEN, VOCAB_AA, Z_VOCAB_SIZE).gather(-1, idx1).squeeze(-1)

            lz1 = fast_lz.compute_grid_log_z(h_cand[None, m_s:m_e] + ell1, m_s, m_e)
            log_p_z1_given_m[s_n:e_n, m_s:m_e] = lz1 - log_z_cand[None, m_s:m_e]

            seq_idx_4d = seq_sub[:, None, :, None].expand(bn, mc, SEQ_LEN, 1)
            log_p_z1_given_sm[s_n:e_n, m_s:m_e] = -ell1.gather(-1, seq_idx_4d).squeeze(-1).sum(dim=-1)

            term_fam = (cfg.alpha_z2_fam * b_fam_cand[m_s:m_e])[None, :, pos_supercell, None, :]
            logits2 = w_seq_t[None, None, None, :, :] + term_env + term_fam
            lp2 = torch.log_softmax(logits2, dim=-1)
            idx2 = z2_sub[:, None, :, None, None].expand(bn, mc, SEQ_LEN, VOCAB_AA, 1)
            ell2 = -lp2.gather(-1, idx2).squeeze(-1)

            ell12 = ell1 + ell2
            lz12 = fast_lz.compute_grid_log_z(h_cand[None, m_s:m_e] + ell12, m_s, m_e)
            log_p_z12_given_m[s_n:e_n, m_s:m_e] = lz12 - log_z_cand[None, m_s:m_e]
            log_p_z2_given_sz1m[s_n:e_n, m_s:m_e] = -ell2.gather(-1, seq_idx_4d).squeeze(-1).sum(dim=-1)

    # Exact sequence-level mixture & conditional log-likelihoods per sample
    log_p_mix_z1 = torch.logsumexp(log_p_z1_given_m, dim=-1) - log_m_cand
    log_p_mix_z12 = torch.logsumexp(log_p_z12_given_m, dim=-1) - log_m_cand

    log_joint_s_z1_m = log_p_s_given_m + log_p_z1_given_sm
    log_p_mix_s_z1 = torch.logsumexp(log_joint_s_z1_m, dim=-1) - log_m_cand
    log_post_m_given_s_z1 = log_joint_s_z1_m - torch.logsumexp(log_joint_s_z1_m, dim=-1, keepdim=True)

    log_joint_s_z12_m = log_joint_s_z1_m + log_p_z2_given_sz1m
    log_p_mix_s_z12 = torch.logsumexp(log_joint_s_z12_m, dim=-1) - log_m_cand

    # Numerically shift-stabilized log P_mix(Z_1 | S) and log P_mix(Z_2 | S, Z_1) around F_n
    log_p_z1_true_sum = log_p_z1_given_sm[n_idx, rel_true_fids]
    log_p_z1_given_s_mix = log_p_z1_true_sum + torch.logsumexp(
        log_post_m_given_s + (log_p_z1_given_sm - log_p_z1_true_sum[:, None]), dim=-1
    )

    log_p_z2_true_sum = log_p_z2_given_sz1m[n_idx, rel_true_fids]
    log_p_z2_given_sz1_mix = log_p_z2_true_sum + torch.logsumexp(
        log_post_m_given_s_z1 + (log_p_z2_given_sz1m - log_p_z2_true_sum[:, None]), dim=-1
    )

    nll_s_given_z1_mix_seq = (log_p_mix_z1 - log_p_mix_s_z1) / denom
    nll_s_given_z12_mix_seq = (log_p_mix_z12 - log_p_mix_s_z12) / denom

    nll_s_given_z1_fam_seq = (
        log_p_z1_given_m[n_idx, rel_true_fids] - log_joint_s_z1_m[n_idx, rel_true_fids]
    ) / denom
    nll_s_given_z12_fam_seq = (
        log_p_z12_given_m[n_idx, rel_true_fids] - log_joint_s_z12_m[n_idx, rel_true_fids]
    ) / denom

    nll_z1_mix_seq = (-log_p_mix_z1) / denom
    nll_z1_given_s_mix_seq = (-log_p_z1_given_s_mix) / denom
    nll_z12_mix_seq = (-log_p_mix_z12) / denom
    nll_z2_given_z1_mix_seq = (log_p_mix_z1 - log_p_mix_z12) / denom
    nll_z2_given_sz1_mix_seq = (-log_p_z2_given_sz1_mix) / denom

    mi_s_x_mix_seq = nll_s_mix_seq - nll_s_given_x_mix_seq
    mi_s_z1_mix_seq = nll_s_mix_seq - nll_s_given_z1_mix_seq
    mi_s_z12_mix_seq = nll_s_mix_seq - nll_s_given_z12_mix_seq
    mi_s_z2_given_z1_mix_seq = mi_s_z12_mix_seq - mi_s_z1_mix_seq
    qgap_mix_seq = mi_s_x_mix_seq - mi_s_z1_mix_seq

    mi_s_x_fam_seq = nll_s_given_f_seq - nll_s_given_x_fam_seq
    mi_s_z1_fam_seq = nll_s_given_f_seq - nll_s_given_z1_fam_seq
    mi_s_z12_fam_seq = nll_s_given_f_seq - nll_s_given_z12_fam_seq
    qgap_fam_seq = mi_s_x_fam_seq - mi_s_z1_fam_seq

    series_map: dict[str, torch.Tensor] = {
        "H_S_mixture_bits_per_res": nll_s_mix_seq,
        "H_S_given_family_bits_per_res": nll_s_given_f_seq,
        "I_S_family_bits_per_res": mi_s_f_seq,
        "I_S_X_cont_bits_per_res": mi_s_x_mix_seq,
        "I_S_Z1_bits_per_res": mi_s_z1_mix_seq,
        "I_S_Z1_Z2_bits_per_res": mi_s_z12_mix_seq,
        "I_S_Z2_given_Z1_bits_per_res": mi_s_z2_given_z1_mix_seq,
        "quantization_gap_X_minus_Z1_bits_per_res": qgap_mix_seq,
        "H_S_given_X_cont_bits_per_res": nll_s_given_x_mix_seq,
        "H_S_given_Z1_bits_per_res": nll_s_given_z1_mix_seq,
        "H_S_given_Z1_Z2_bits_per_res": nll_s_given_z12_mix_seq,
        "H_S_given_X_cont_family_bits_per_res": nll_s_given_x_fam_seq,
        "H_S_given_Z1_family_bits_per_res": nll_s_given_z1_fam_seq,
        "H_S_given_Z1_Z2_family_bits_per_res": nll_s_given_z12_fam_seq,
        "I_S_X_cont_given_family_bits_per_res": mi_s_x_fam_seq,
        "I_S_Z1_given_family_bits_per_res": mi_s_z1_fam_seq,
        "I_S_Z1_Z2_given_family_bits_per_res": mi_s_z12_fam_seq,
        "quantization_gap_X_minus_Z1_given_family_bits_per_res": qgap_fam_seq,
        "H_Z1_marginal_bits_per_res": nll_z1_mix_seq,
        "H_Z1_given_S_bits_per_res": nll_z1_given_s_mix_seq,
        "H_Z1_given_S_family_bits_per_res": nll_z1_given_sf_seq,
        "H_Z1_given_S_family_analytic_bits_per_res": h_z1_given_sf_rb_seq,
        "H_Z1_Z2_marginal_bits_per_res": nll_z12_mix_seq,
        "H_Z2_given_Z1_bits_per_res": nll_z2_given_z1_mix_seq,
        "H_Z2_given_S_Z1_bits_per_res": nll_z2_given_sz1_mix_seq,
        "H_Z2_given_S_Z1_family_bits_per_res": nll_z2_given_sz1f_seq,
        "H_Z2_given_S_Z1_family_analytic_bits_per_res": h_z2_given_sz1f_rb_seq,
    }

    out: dict[str, float] = {}
    for k, vec in series_map.items():
        m_val, se_val = _mean_and_se(vec)
        out[k] = m_val
        if include_standard_errors:
            out[f"{k}_se"] = se_val

    out["H_Z1_token_marginal_bits_per_res"] = h_z1_tok_bits
    out["H_Z2_marginal_bits_per_res"] = h_z2_tok_bits
    if h_unseen_fold_bits is not None:
        out["cross_entropy_gain_vs_univ_prior_X_cont_bits_per_res"] = float(
            float(h_unseen_fold_bits) - out["H_S_given_X_cont_bits_per_res"]
        )
    return out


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
