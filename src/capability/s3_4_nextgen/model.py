"""Pure Single-Sequence Next-Gen Backbone & Training-Only Vertical Auxiliary Geometry/Contact Head (3.4)."""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from ..architectures.backbone import (
    ArchitectureTransformer,
    ModularTransformerBlock,
    RMSNorm,
    count_architecture_parameters,
)
from ..architectures.residual_routing import attnres_depth_aggregate, attnres_key_rmsnorm
from .spec import (
    AuxGeomConfig,
    DEFAULT_MAX_SEQ_LEN,
    INPUT_VOCAB_SIZE,
    MASK_TOKEN_ID,
    NEXTGEN_DEFAULT_OBJECTIVE,
    NextGenArchitectureSpec,
    VOCAB_AA,
    build_nextgen_architecture_spec,
)

LOCAL_DIST_OFFSETS: tuple[int, ...] = (-4, -3, -2, -1, 1, 2, 3, 4)


def nextgen_attnres_depth_aggregate(
    query: torch.Tensor,
    sources_fp32: Sequence[torch.Tensor],
    normed_keys: Sequence[torch.Tensor],
    *,
    out_dtype: torch.dtype | None = None,
    scale_by_width_anchor: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy FP32 depth-attention aggregation with width-invariant `min(1.0, 512 / d_model)` logit scaling.

    Preserves the exact `d_ref = 512` (`35M`) selective skip-routing gain across wider models
    (`768 -> 1024 -> 1664`) under elementwise AdamW updates without collapsing at wide `d_model`
    or freezing to uniform averaging.
    """
    if not sources_fp32 or len(sources_fp32) != len(normed_keys):
        raise ValueError("nextgen_attnres_depth_aggregate requires matching non-empty sources and normed_keys")
    target_dtype = out_dtype if out_dtype is not None else sources_fp32[0].dtype
    with torch.autocast(query.device.type, enabled=False):
        d = max(1, int(query.shape[-1]))
        scale = min(1.0, 512.0 / float(d)) if scale_by_width_anchor else 1.0
        q_f = query.float() * scale
        if len(sources_fp32) == 1:
            logits = torch.matmul(normed_keys[0], q_f).unsqueeze(0)
            alpha = F.softmax(logits, dim=0)
            out_f = alpha.squeeze(0).unsqueeze(-1) * sources_fp32[0]
        else:
            logits = torch.stack([torch.matmul(k, q_f) for k in normed_keys], dim=0)
            alpha = F.softmax(logits, dim=0)
            out_f = alpha[0].unsqueeze(-1) * sources_fp32[0]
            for s_idx in range(1, len(sources_fp32)):
                out_f = out_f + alpha[s_idx].unsqueeze(-1) * sources_fp32[s_idx]
    return out_f.to(dtype=target_dtype), alpha


def _dihedral_sin_cos_torch(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    valid: torch.Tensor,
    *,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(sin(theta), cos(theta))` of 4-point torsion angles in float32 without NaNs."""
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_u = b1 / torch.linalg.norm(b1, dim=-1, keepdim=True).clamp(min=eps)
    v = b0 - (b0 * b1_u).sum(dim=-1, keepdim=True) * b1_u
    w = b2 - (b2 * b1_u).sum(dim=-1, keepdim=True) * b1_u
    x = (v * w).sum(dim=-1)
    y = (torch.cross(b1_u, v, dim=-1) * w).sum(dim=-1)
    r = torch.sqrt((x * x + y * y).clamp(min=eps * eps))
    sin_t = torch.where(valid, y / r, torch.zeros_like(y))
    cos_t = torch.where(valid, x / r, torch.zeros_like(x))
    return sin_t, cos_t


@torch.no_grad()
def extract_training_geom_targets_torch(
    coords_xyz: torch.Tensor,
    valid_residue_mask: torch.Tensor,
    *,
    coords_ncaco: torch.Tensor | None = None,
    contact_cutoff: float = 8.5,
    contact_min_sep: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract SE(3)-invariant continuous residue targets `(B, L, 16)` + pairwise contact targets `(B, L, L)`.

    Channels of `geom_targets` (`D_geom = 16`):
      - `0..7`: sequential C_alpha/C_beta inverse distances `1 / (1 + d(i, i+k) / 8.0)` for `k in (-4..+4)`
      - `8..13`: `sin/cos(phi, psi, omega)` when 4-atom `[N, CA, C, O]` is provided, else virtual
                 C_alpha torsions `sin/cos(tau_{i-1}, tau_i)` + C_alpha bond-angle `sin/cos(kappa_i)`
      - `14..15`: non-local (`|i - j| >= 6`) burial coordination densities within `8.5 A` and `12.0 A`
                  (scaled by `1 / 16.0`, clipped to `[0, 2]`)

    Returns `(geom_targets, contact_labels, pair_valid_mask)`.
    """
    ca = coords_xyz.float()
    bsz, seq_len, _ = ca.shape
    dev = ca.device
    finite_ca = torch.isfinite(ca).all(dim=-1)
    mask = valid_residue_mask.to(dtype=torch.bool) & finite_ca
    ca_safe = torch.where(mask.unsqueeze(-1), ca, torch.zeros_like(ca))

    channels: list[torch.Tensor] = []

    # 0..7: sequential inverse distances
    for off in LOCAL_DIST_OFFSETS:
        if abs(off) >= seq_len:
            channels.append(torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev))
            continue
        if off > 0:
            sh = torch.cat([ca_safe[:, off:], torch.zeros((bsz, off, 3), device=dev)], dim=1)
            m_sh = torch.cat([mask[:, off:], torch.zeros((bsz, off), dtype=torch.bool, device=dev)], dim=1)
        else:
            k = -off
            sh = torch.cat([torch.zeros((bsz, k, 3), device=dev), ca_safe[:, :-k]], dim=1)
            m_sh = torch.cat([torch.zeros((bsz, k), dtype=torch.bool, device=dev), mask[:, :-k]], dim=1)
        p_ok = mask & m_sh
        dist = torch.linalg.norm(sh - ca_safe, dim=-1)
        inv_d = torch.where(p_ok, 1.0 / (1.0 + dist / 8.0), torch.zeros_like(dist))
        channels.append(inv_d)

    # 8..13: backbone dihedrals sin/cos(phi, psi, omega) or virtual C_alpha torsion/angle sin/cos
    if coords_ncaco is not None and coords_ncaco.shape[2] >= 3:
        ncaco = coords_ncaco.float()
        n_xyz = ncaco[:, :, 0, :]
        ca_full = ncaco[:, :, 1, :]
        c_xyz = ncaco[:, :, 2, :]
        ok_n = mask & torch.isfinite(n_xyz).all(dim=-1) & torch.isfinite(ca_full).all(dim=-1) & torch.isfinite(c_xyz).all(dim=-1)
        n_s = torch.where(ok_n.unsqueeze(-1), n_xyz, torch.zeros_like(n_xyz))
        ca_s = torch.where(ok_n.unsqueeze(-1), ca_full, torch.zeros_like(ca_full))
        c_s = torch.where(ok_n.unsqueeze(-1), c_xyz, torch.zeros_like(c_xyz))

        phi_sin = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        phi_cos = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        psi_sin = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        psi_cos = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        omg_sin = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        omg_cos = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)

        if seq_len >= 2:
            v_prev = ok_n[:, :-1] & ok_n[:, 1:]
            s_phi, c_phi = _dihedral_sin_cos_torch(c_s[:, :-1], n_s[:, 1:], ca_s[:, 1:], c_s[:, 1:], v_prev)
            phi_sin[:, 1:] = s_phi
            phi_cos[:, 1:] = c_phi

            s_psi, c_psi = _dihedral_sin_cos_torch(n_s[:, :-1], ca_s[:, :-1], c_s[:, :-1], n_s[:, 1:], v_prev)
            psi_sin[:, :-1] = s_psi
            psi_cos[:, :-1] = c_psi

            s_omg, c_omg = _dihedral_sin_cos_torch(ca_s[:, :-1], c_s[:, :-1], n_s[:, 1:], ca_s[:, 1:], v_prev)
            omg_sin[:, 1:] = s_omg
            omg_cos[:, 1:] = c_omg

        channels.extend([phi_sin, phi_cos, psi_sin, psi_cos, omg_sin, omg_cos])
    else:
        t1_sin = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        t1_cos = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        t2_sin = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        t2_cos = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        ang_sin = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
        ang_cos = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)

        if seq_len >= 4:
            v4 = mask[:, :-3] & mask[:, 1:-2] & mask[:, 2:-1] & mask[:, 3:]
            st, ct = _dihedral_sin_cos_torch(
                ca_safe[:, :-3], ca_safe[:, 1:-2], ca_safe[:, 2:-1], ca_safe[:, 3:], v4
            )
            t1_sin[:, 1:-2] = st
            t1_cos[:, 1:-2] = ct
            t2_sin[:, 2:-1] = st
            t2_cos[:, 2:-1] = ct
        if seq_len >= 3:
            v3 = mask[:, :-2] & mask[:, 1:-1] & mask[:, 2:]
            u_prev = ca_safe[:, :-2] - ca_safe[:, 1:-1]
            u_next = ca_safe[:, 2:] - ca_safe[:, 1:-1]
            u_prev = u_prev / torch.linalg.norm(u_prev, dim=-1, keepdim=True).clamp(min=1e-7)
            u_next = u_next / torch.linalg.norm(u_next, dim=-1, keepdim=True).clamp(min=1e-7)
            c_ang = (u_prev * u_next).sum(dim=-1).clamp(-1.0, 1.0)
            s_ang = torch.sqrt((1.0 - c_ang * c_ang).clamp(min=0.0))
            ang_sin[:, 1:-1] = torch.where(v3, s_ang, torch.zeros_like(s_ang))
            ang_cos[:, 1:-1] = torch.where(v3, c_ang, torch.zeros_like(c_ang))

        channels.extend([t1_sin, t1_cos, t2_sin, t2_cos, ang_sin, ang_cos])

    # Pairwise distance matrix & non-local burial/contacts
    diff = ca_safe.unsqueeze(2) - ca_safe.unsqueeze(1)
    dists = torch.sqrt((diff * diff).sum(dim=-1).clamp(min=1e-12))
    idx_ar = torch.arange(seq_len, device=dev)
    sep_ge = (idx_ar.unsqueeze(1) - idx_ar.unsqueeze(0)).abs() >= int(contact_min_sep)
    pair_valid = mask.unsqueeze(2) & mask.unsqueeze(1) & sep_ge.unsqueeze(0)

    c_8 = ((dists < float(contact_cutoff)) & pair_valid).to(dtype=torch.float32)
    c_12 = ((dists < 12.0) & pair_valid).to(dtype=torch.float32)
    bur_8 = (c_8.sum(dim=-1) / 16.0).clamp(0.0, 2.0)
    bur_12 = (c_12.sum(dim=-1) / 16.0).clamp(0.0, 2.0)
    channels.extend([bur_8, bur_12])

    geom_targets = torch.stack(channels, dim=-1)
    geom_targets = torch.where(mask.unsqueeze(-1), geom_targets, torch.zeros_like(geom_targets))
    return geom_targets, c_8, pair_valid


class TrainingOnlyAuxGeomHead(nn.Module):
    """Lightweight training-only vertical geometry + pairwise contact head (Primer Eq. 6.1).

    Lives strictly outside `PureSeqNextGenModel` so inference checkpoints and evaluation passes
    carry `0` auxiliary parameters and `0` auxiliary FLOPs while widening training gradients
    beyond `rank(W_seq) <= 19`.
    """

    def __init__(self, d_model: int, config: AuxGeomConfig) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.config = config
        hid_dim = max(64, self.d_model // 2)

        self.geom_norm = RMSNorm(self.d_model)
        self.geom_mlp = nn.Sequential(
            nn.Linear(self.d_model, hid_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hid_dim, int(config.geom_dim), bias=True),
        )

        p_dim = int(config.pair_proj_dim)
        self.pair_q = nn.Linear(self.d_model, p_dim, bias=False)
        self.pair_k = nn.Linear(self.d_model, p_dim, bias=False)
        self.pair_bias = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

        if config.use_z1_head:
            self.z1_head: nn.Linear | None = nn.Linear(
                self.d_model, int(config.z1_vocab_size), bias=False
            )
        else:
            self.z1_head = None

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02 / math.sqrt(float(self.d_model))
        for mod in self.geom_mlp:
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.normal_(self.pair_q.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pair_k.weight, mean=0.0, std=0.02)
        if self.z1_head is not None:
            nn.init.normal_(self.z1_head.weight, mean=0.0, std=std)

    def _zero_touch(self, h_final: torch.Tensor) -> torch.Tensor:
        z = h_final.float().sum() * 0.0
        for p in self.parameters():
            z = z + p.float().sum() * 0.0
        return z

    def forward(
        self,
        h_final: torch.Tensor,
        *,
        valid_residue_mask: torch.Tensor,
        has_struct_mask: torch.Tensor,
        coords_xyz: torch.Tensor | None = None,
        coords_ncaco: torch.Tensor | None = None,
        precomputed_geom: torch.Tensor | None = None,
        z1_targets: torch.Tensor | None = None,
        has_z1_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute combined weighted auxiliary loss (`geom MSE + contact BCE + optional Z1 CE`)."""
        amp_dev = "cuda" if h_final.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            h_norm = self.geom_norm(h_final).float()
            bsz, seq_len, _ = h_norm.shape
            struct_ok = has_struct_mask.to(dtype=torch.bool)
            res_ok = valid_residue_mask.to(dtype=torch.bool) & struct_ok.unsqueeze(1)

            total_aux = self._zero_touch(h_norm)
            metrics: dict[str, float] = {
                "aux_loss_total": 0.0,
                "aux_geom_mse": 0.0,
                "aux_geom_r2": 0.0,
                "aux_contact_bce": 0.0,
                "aux_z1_ce": 0.0,
                "n_struct_chains": float(struct_ok.sum().item()),
            }

            if bool(res_ok.any().item()) and (coords_xyz is not None or precomputed_geom is not None):
                if coords_xyz is not None:
                    geom_tgt, contact_lbl, pair_ok = extract_training_geom_targets_torch(
                        coords_xyz,
                        res_ok,
                        coords_ncaco=coords_ncaco,
                        contact_cutoff=self.config.contact_cutoff_angstrom,
                        contact_min_sep=self.config.contact_min_seq_sep,
                    )
                else:
                    assert precomputed_geom is not None
                    geom_tgt = precomputed_geom[..., : self.config.geom_dim].float()
                    contact_lbl = None
                    pair_ok = None

                pred_geom = self.geom_mlp(h_norm)
                diff_sq = (pred_geom - geom_tgt) ** 2
                n_res_active = res_ok.sum().to(dtype=torch.float32).clamp(min=1.0)
                geom_mse = (
                    torch.where(res_ok.unsqueeze(-1), diff_sq, torch.zeros_like(diff_sq)).sum()
                    / (n_res_active * float(self.config.geom_dim))
                )
                total_aux = total_aux + float(self.config.lambda_geom) * geom_mse

                with torch.no_grad():
                    y_act = geom_tgt[res_ok]
                    p_act = pred_geom.detach()[res_ok]
                    var_tot = ((y_act - y_act.mean(dim=0, keepdim=True)) ** 2).mean().item()
                    mse_val = ((p_act - y_act) ** 2).mean().item()
                    r2_val = 1.0 - (mse_val / max(var_tot, 1e-8)) if var_tot > 1e-8 else 0.0
                metrics["aux_geom_mse"] = float(geom_mse.detach().item())
                metrics["aux_geom_r2"] = float(max(-1.0, min(1.0, r2_val)))

                if contact_lbl is not None and pair_ok is not None and bool(pair_ok.any().item()):
                    q_p = self.pair_q(h_norm)
                    k_p = self.pair_k(h_norm)
                    scale = 1.0 / math.sqrt(float(self.config.pair_proj_dim))
                    raw_pair = 0.5 * (
                        torch.matmul(q_p, k_p.transpose(1, 2))
                        + torch.matmul(k_p, q_p.transpose(1, 2))
                    ) * scale + self.pair_bias
                    # Mild positive class upweighting (~5x) since long/medium-range contacts are sparse
                    pos_w = torch.tensor(5.0, dtype=torch.float32, device=h_norm.device)
                    bce_elem = F.binary_cross_entropy_with_logits(
                        raw_pair, contact_lbl, pos_weight=pos_w, reduction="none"
                    )
                    n_pairs = pair_ok.sum().to(dtype=torch.float32).clamp(min=1.0)
                    contact_bce = torch.where(pair_ok, bce_elem, torch.zeros_like(bce_elem)).sum() / n_pairs
                    total_aux = total_aux + float(self.config.lambda_contact) * contact_bce
                    metrics["aux_contact_bce"] = float(contact_bce.detach().item())

            if (
                self.z1_head is not None
                and z1_targets is not None
                and float(self.config.lambda_z1) > 0.0
            ):
                z1_chain_ok = (
                    has_z1_mask.to(dtype=torch.bool) if has_z1_mask is not None else struct_ok
                )
                z1_tok_ok = (
                    valid_residue_mask.to(dtype=torch.bool)
                    & z1_chain_ok.unsqueeze(1)
                    & (z1_targets >= 0)
                    & (z1_targets < int(self.config.z1_vocab_size))
                )
                if bool(z1_tok_ok.any().item()):
                    z1_logits = self.z1_head(h_norm)
                    safe_z1 = torch.where(z1_tok_ok, z1_targets.long(), torch.zeros_like(z1_targets.long()))
                    ce_z1_all = F.cross_entropy(
                        z1_logits.view(bsz * seq_len, -1),
                        safe_z1.view(bsz * seq_len),
                        reduction="none",
                    ).view(bsz, seq_len)
                    z1_ce = (
                        torch.where(z1_tok_ok, ce_z1_all, torch.zeros_like(ce_z1_all)).sum()
                        / z1_tok_ok.sum().to(dtype=torch.float32).clamp(min=1.0)
                    )
                    total_aux = total_aux + float(self.config.lambda_z1) * z1_ce
                    metrics["aux_z1_ce"] = float(z1_ce.detach().item())

            metrics["aux_loss_total"] = float(total_aux.detach().item())
            return total_aux, metrics


class PureSeqNextGenModel(ArchitectureTransformer):
    """100% Pure Single-Sequence Next-Gen PLM (`B_ext(Z) = 0`, zero inference auxiliary overhead).

    Combines:
      - `MLM-15%` (`mlm_15`, default) or `MDM` (`oa_uniform`) over single-residue `V = 20`
      - `Block AttnRes` with forced `FP32` depth reduction
      - `Looped` middle-core recurrence (`k = 2`, step embeddings + gated residual updates)
      - Contextual `3-5-mer Engram` sparse lookup (`k >= 7` strictly forbidden; optional training dropout)
    """

    def __init__(
        self,
        arch_spec: NextGenArchitectureSpec | str = "pure_seq_nextgen",
        objective: str = NEXTGEN_DEFAULT_OBJECTIVE,
        *,
        scale_id: str = "35m",
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        input_vocab_size: int = INPUT_VOCAB_SIZE,
        output_vocab_size: int = VOCAB_AA,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
        gradient_checkpointing: bool = False,
    ) -> None:
        if isinstance(arch_spec, str):
            arch_spec = build_nextgen_architecture_spec(arch_spec, scale_id=scale_id)
        super().__init__(
            arch_spec,
            objective,
            scale_id=arch_spec.scale_id,
            max_seq_len=max_seq_len,
            input_vocab_size=input_vocab_size,
            output_vocab_size=output_vocab_size,
            rope_base=rope_base,
            norm_eps=norm_eps,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.stabilized_routing: bool = bool(getattr(arch_spec, "stabilized_routing", False))
        self._stage_aligned_seal_sublayers: frozenset[int] = frozenset()
        self._stage_aligned_n_blocks: int = 0
        if self.stabilized_routing and self.use_attnres and not self.use_mhc:
            seals, n_blks = self._compute_stage_aligned_block_seals()
            self._stage_aligned_seal_sublayers = seals
            self._stage_aligned_n_blocks = n_blks
            if self._attnres_eval_accum is not None and self.arch_spec.routing.attnres.mode == "block":
                self._attnres_eval_accum.n_blocks = n_blks

        engram_drop = float(getattr(arch_spec, "engram_dropout", 0.0))
        ctx_mask_p = float(getattr(arch_spec, "engram_context_mask_prob", 0.0))
        if engram_drop > 0.0 or ctx_mask_p > 0.0:
            self._install_engram_regularization(engram_drop, ctx_mask_p)

    def _compute_stage_aligned_block_seals(self) -> tuple[frozenset[int], int]:
        """Compute residual-norm-balanced, stage-aligned `Block AttnRes` seal sublayer indices.

        Guarantees:
          1. `stem`, each `loop_s`, and `readout` never straddle across a shared residual block.
          2. Because `loop_s` sublayers carry `step_gate ~ 1 / k_loop` (`0.5` for `k_loop=2`) while
             `stem` and `readout` sublayers carry `1.0x` amplitude, sealing every `u` layers in
             `stem`/`readout` (`u * 1.0 = u` norm units) and every `k_loop * u` layers in `loop_s`
             (`(k_loop * u) * (1 / k_loop) = u` norm units, with `u = 1` for `<24L` and `u = 2` for
             `>=24L`) equalizes residual block norms across all stages WITHOUT inflating loop gain.
        """
        stages = self._build_attnres_execution_stages()
        attnres_cfg = self.arch_spec.routing.attnres
        if attnres_cfg.mode == "full":
            n_exec = sum(
                (3 if blk.engram is not None else 2)
                for _, _, stage_blks, _ in stages
                for blk in stage_blks
            )
            return frozenset(range(n_exec)), n_exec

        seals: set[int] = set()
        sub_idx = 0

        if self.loop_controller is None:
            n_l = len(stages)
            n_b = min(max(1, n_l), attnres_cfg.resolved_n_blocks(self.spec.n_layers))
            for l_i, (_, _, stage_blks, _) in enumerate(stages):
                for blk in stage_blks:
                    sub_idx += 3 if blk.engram is not None else 2
                if l_i == n_l - 1 or (((l_i + 1) * n_b) // n_l != (l_i * n_b) // n_l):
                    seals.add(sub_idx - 1)
            return frozenset(seals), len(seals)

        k_loop = max(1, int(self.loop_controller.k_loop))
        unit_layers = 4 if int(self.spec.n_layers) >= 30 else (2 if int(self.spec.n_layers) >= 24 else 1)
        core_layers_per_blk = max(1, k_loop * unit_layers)

        stem_seen = 0
        readout_seen = 0
        n_stem_blks = max(1, int(round(float(self.stem_layers) / float(unit_layers))))
        n_read_blks = max(1, int(round(float(self.readout_layers) / float(unit_layers))))

        for tap_name, _, stage_blks, step_idx in stages:
            if step_idx is None:
                for blk in stage_blks:
                    sub_idx += 3 if blk.engram is not None else 2
                if tap_name.startswith("stem_"):
                    s_i = stem_seen
                    stem_seen += 1
                    if s_i == self.stem_layers - 1 or (
                        ((s_i + 1) * n_stem_blks) // self.stem_layers
                        != (s_i * n_stem_blks) // self.stem_layers
                    ):
                        seals.add(sub_idx - 1)
                elif tap_name.startswith("readout_"):
                    r_i = readout_seen
                    readout_seen += 1
                    if r_i == self.readout_layers - 1 or (
                        ((r_i + 1) * n_read_blks) // self.readout_layers
                        != (r_i * n_read_blks) // self.readout_layers
                    ):
                        seals.add(sub_idx - 1)
            else:
                c_len = len(stage_blks)
                n_c_blk = max(1, int(round(float(c_len) / float(core_layers_per_blk))))
                for b_off, blk in enumerate(stage_blks):
                    sub_idx += 3 if blk.engram is not None else 2
                    if b_off == c_len - 1 or (((b_off + 1) * n_c_blk) // c_len != (b_off * n_c_blk) // c_len):
                        seals.add(sub_idx - 1)

        if sub_idx > 0:
            seals.add(sub_idx - 1)
        return frozenset(seals), len(seals)

    def _build_sdpa_mask(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor | None,
        *,
        right_padded: bool,
    ) -> torch.Tensor | None:
        """FlashAttention-2 / Cutlass MemEfficient-friendly SDPA mask (avoids unfused FP32 MATH fallback)."""
        if self.is_causal:
            return super()._build_sdpa_mask(input_ids, valid_mask, right_padded=right_padded)
        if valid_mask is None:
            return None
        # Fast path: when all sequences in the length-bucketed batch fill T, pass None -> pure FlashAttention-2!
        if input_ids.is_cuda and bool(valid_mask.all()):
            return None
        # On CUDA with bf16 autocast and 16-aligned T, additive bf16 mask dispatches Cutlass MemEfficient kernel
        if input_ids.is_cuda and torch.is_autocast_enabled() and (input_ids.shape[1] % 16 == 0):
            ac_dt = torch.get_autocast_gpu_dtype()
            bias = torch.zeros(
                (input_ids.shape[0], 1, 1, input_ids.shape[1]),
                dtype=ac_dt,
                device=input_ids.device,
            )
            bias.masked_fill_(~valid_mask[:, None, None, :], -1.0e4)
            return bias
        return valid_mask[:, None, None, :]

    def _install_engram_regularization(self, p_drop: float, p_ctx_mask: float) -> None:
        drop_mod = nn.Dropout(p=p_drop) if p_drop > 0.0 else None
        mask_tok = MASK_TOKEN_ID if self.input_vocab_size > MASK_TOKEN_ID else 20
        for blk in self.blocks:
            if isinstance(blk, ModularTransformerBlock) and blk.engram is not None:
                orig_fn = blk.engram.forward

                def _wrapped_engram(
                    h: torch.Tensor,
                    inp: torch.Tensor,
                    attention_mask: torch.Tensor | None = None,
                    _orig: Any = orig_fn,
                    _drop: nn.Dropout | None = drop_mod,
                    _pmask: float = p_ctx_mask,
                    _mtok: int = mask_tok,
                ) -> torch.Tensor:
                    eff_inp = inp
                    if self.training and _pmask > 0.0:
                        aa_mask = (inp >= 0) & (inp < VOCAB_AA)
                        drop_ctx = (torch.rand_like(inp, dtype=torch.float32) < _pmask) & aa_mask
                        eff_inp = torch.where(drop_ctx, torch.full_like(inp, _mtok), inp)
                    out = _orig(h, eff_inp, attention_mask=attention_mask)
                    if self.training and _drop is not None:
                        out = _drop(out)
                    return out

                blk.engram.forward = _wrapped_engram  # type: ignore[method-assign]

    def _forward_attnres_with_layer_taps(
        self,
        input_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid_mask: torch.Tensor | None,
        sdpa_mask: torch.Tensor | None,
        *,
        record_taps: bool,
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        """Stabilized `Block AttnRes (FP32)` + `Looped` forward with site-level checkpointing.

        When `self.stabilized_routing` is enabled (default for S3.4 Next-Gen specs):
          - Uses identical `1 / sqrt(d_model)` depth-logit scaling, stage-aligned non-straddling
            `Block AttnRes` partitions, single-entry `step_emb`, and unit-centered `2 * sigmoid(g)`
            residual scaling in BOTH training (checkpointed or uncheckpointed) and evaluation/probing.
          - When `stabilized_routing` is `False` (legacy receipts) or `use_mhc` is `True`, preserves
            exact legacy `ArchitectureTransformer` behavior.
        """
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        record_stats = (
            self._attnres_eval_accum is not None
            and self._attnres_eval_accum.can_record(self.training)
        )

        if self.use_mhc or not self.stabilized_routing:
            if (not use_ckpt) or record_taps or record_stats or self.use_mhc:
                return super()._forward_attnres_with_layer_taps(
                    input_ids,
                    cos,
                    sin,
                    valid_mask,
                    sdpa_mask,
                    record_taps=record_taps,
                )
            return self._forward_legacy_ckpt_attnres(input_ids, cos, sin, valid_mask, sdpa_mask)

        attnres_cfg = self.arch_spec.routing.attnres
        eps = float(attnres_cfg.norm_eps)
        is_full = attnres_cfg.mode == "full"
        seal_set = self._stage_aligned_seal_sublayers
        ckpt_sites = use_ckpt and (not record_taps) and (not record_stats)

        emb = self.tok_emb(input_ids)
        emb_dtype = emb.dtype
        emb_f32 = emb.float()
        taps: list[tuple[str, torch.Tensor]] = []
        if record_taps:
            taps.append(("emb", emb))

        stages = self._build_attnres_execution_stages()
        bank_srcs_f32: list[torch.Tensor] = [emb_f32]
        bank_keys: list[torch.Tensor] = [attnres_key_rmsnorm(emb_f32, eps=eps)]
        partial: torch.Tensor | None = None
        v0: torch.Tensor | None = None
        sublayer_idx = 0
        site_idx = 0
        pending_tap_name: str | None = None

        for tap_name, _, stage_blks, step_idx in stages:
            if step_idx is not None:
                assert self.loop_controller is not None
                raw_step_emb, raw_step_gate = self.loop_controller.step_embedding_and_gate(
                    step_idx,
                    dtype=emb_dtype,
                    device=emb.device,
                )
                # Preserve Euler 1/k_loop step gate (sigmoid(0) = 0.5 for k_loop=2) while block sizes equalize norms
                eff_step_gate: torch.Tensor | None = raw_step_gate * (2.0 / float(max(1, self.loop_controller.k_loop)))
            else:
                raw_step_emb = None
                eff_step_gate = None

            for b_off, block in enumerate(stage_blks):
                kinds: list[str] = []
                if block.engram is not None:
                    kinds.append("engram")
                kinds.extend(["attn", "ffn"])

                for k_off, kind in enumerate(kinds):
                    q_vec = block.get_attnres_query(kind, step_idx=step_idx, device=emb.device)
                    # Apply loop step embedding strictly once at the entry sublayer of each loop pass
                    s_emb_here = (
                        raw_step_emb if (step_idx is not None and b_off == 0 and k_off == 0) else None
                    )
                    s_gate_here = eff_step_gate

                    if ckpt_sites:
                        n_b = len(bank_srcs_f32)
                        has_part = (not is_full) and (partial is not None)

                        def _site_step(
                            q_t: torch.Tensor,
                            part_t: torch.Tensor | None,
                            s_emb_t: torch.Tensor | None,
                            s_gate_t: torch.Tensor | None,
                            v0_t: torch.Tensor | None,
                            *bk_flat: torch.Tensor,
                            _blk: ModularTransformerBlock = block,
                            _kind: str = kind,
                            _nb: int = n_b,
                            _hp: bool = has_part,
                        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
                            b_s = list(bk_flat[:_nb])
                            b_k = list(bk_flat[_nb:])
                            if _hp and part_t is not None:
                                part_f = part_t.float()
                                srcs = b_s + [part_f]
                                keys = b_k + [attnres_key_rmsnorm(part_f, eps=eps)]
                            else:
                                srcs = b_s
                                keys = b_k
                            h_agg, _ = nextgen_attnres_depth_aggregate(
                                q_t, srcs, keys, out_dtype=emb_dtype, scale_by_width_anchor=True
                            )
                            h_in = (h_agg + s_emb_t) if s_emb_t is not None else h_agg
                            if _kind == "engram":
                                b_out = _blk.run_engram_sublayer(h_in, input_ids, valid_mask)
                                if s_gate_t is not None:
                                    b_out = s_gate_t * b_out
                                return b_out
                            if _kind == "attn":
                                b_out, v0_next = _blk.run_attn_sublayer(h_in, cos, sin, sdpa_mask, v0_t)
                                if s_gate_t is not None:
                                    b_out = s_gate_t * b_out
                                return b_out, v0_next
                            b_out = _blk.run_ffn_sublayer(h_in, valid_mask)
                            if s_gate_t is not None:
                                b_out = s_gate_t * b_out
                            return b_out

                        ckpt_out = activation_checkpoint(
                            _site_step,
                            q_vec,
                            partial,
                            s_emb_here,
                            s_gate_here,
                            v0,
                            *bank_srcs_f32,
                            *bank_keys,
                            use_reentrant=False,
                        )
                        if kind == "attn":
                            assert isinstance(ckpt_out, tuple)
                            branch_out, v0 = ckpt_out
                        else:
                            assert isinstance(ckpt_out, torch.Tensor)
                            branch_out = ckpt_out
                    else:
                        if (not is_full) and (partial is not None):
                            part_f = partial.float()
                            srcs = bank_srcs_f32 + [part_f]
                            keys = bank_keys + [attnres_key_rmsnorm(part_f, eps=eps)]
                        else:
                            srcs = bank_srcs_f32
                            keys = bank_keys
                        h_agg, alpha = nextgen_attnres_depth_aggregate(
                            q_vec, srcs, keys, out_dtype=emb_dtype, scale_by_width_anchor=True
                        )
                        if record_stats and self._attnres_eval_accum is not None:
                            self._attnres_eval_accum.record_site(
                                site_idx, alpha, valid_token_mask=valid_mask
                            )
                        if record_taps and pending_tap_name is not None:
                            taps.append((pending_tap_name, h_agg))
                            pending_tap_name = None

                        h_in = (h_agg + s_emb_here) if s_emb_here is not None else h_agg
                        if kind == "engram":
                            branch_out = block.run_engram_sublayer(h_in, input_ids, valid_mask)
                        elif kind == "attn":
                            branch_out, v0 = block.run_attn_sublayer(h_in, cos, sin, sdpa_mask, v0)
                        else:
                            branch_out = block.run_ffn_sublayer(h_in, valid_mask)
                        if s_gate_here is not None:
                            branch_out = s_gate_here * branch_out

                    site_idx += 1
                    if is_full:
                        b_f32 = branch_out.float()
                        bank_srcs_f32.append(b_f32)
                        bank_keys.append(attnres_key_rmsnorm(b_f32, eps=eps))
                    else:
                        partial = branch_out if partial is None else (partial + branch_out)
                        if sublayer_idx in seal_set:
                            p_f32 = partial.float()
                            bank_srcs_f32.append(p_f32)
                            bank_keys.append(attnres_key_rmsnorm(p_f32, eps=eps))
                            partial = None
                    sublayer_idx += 1

            if record_taps:
                pending_tap_name = tap_name

        assert self.attnres_readout_query is not None
        if (not is_full) and (partial is not None):
            p_f32 = partial.float()
            final_srcs = bank_srcs_f32 + [p_f32]
            final_keys = bank_keys + [attnres_key_rmsnorm(p_f32, eps=eps)]
        else:
            final_srcs = bank_srcs_f32
            final_keys = bank_keys
        pooled, alpha_ro = nextgen_attnres_depth_aggregate(
            self.attnres_readout_query, final_srcs, final_keys, out_dtype=emb_dtype, scale_by_width_anchor=True
        )
        if record_stats and self._attnres_eval_accum is not None:
            self._attnres_eval_accum.record_site(site_idx, alpha_ro, valid_token_mask=valid_mask)
            self._attnres_eval_accum.finish_batch()
        if record_taps and pending_tap_name is not None:
            taps.append((pending_tap_name, pooled))
            pending_tap_name = None

        h_final = self.norm_f(pooled)
        if record_taps:
            taps.append(("norm_f", h_final))
        amp_device = "cuda" if h_final.is_cuda else "cpu"
        with torch.amp.autocast(amp_device, enabled=False):
            logits = F.linear(h_final.float(), self.lm_head.weight.float())
        return logits, taps

    def _forward_legacy_ckpt_attnres(
        self,
        input_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid_mask: torch.Tensor | None,
        sdpa_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        attnres_cfg = self.arch_spec.routing.attnres
        eps = float(attnres_cfg.norm_eps)
        is_full = attnres_cfg.mode == "full"

        emb = self.tok_emb(input_ids)
        stages = self._build_attnres_execution_stages()
        n_exec = sum(
            (3 if blk.engram is not None else 2)
            for _, _, stage_blks, _ in stages
            for blk in stage_blks
        )
        n_blocks = (
            min(n_exec, attnres_cfg.resolved_n_blocks(self.spec.n_layers))
            if attnres_cfg.mode == "block"
            else n_exec
        )

        bank_srcs: list[torch.Tensor] = [emb]
        bank_keys: list[torch.Tensor] = [attnres_key_rmsnorm(emb, eps=eps)]
        partial: torch.Tensor | None = None
        v0: torch.Tensor | None = None
        sublayer_idx = 0

        for _, _, stage_blks, step_idx in stages:
            if step_idx is not None:
                assert self.loop_controller is not None
                step_emb, step_gate = self.loop_controller.step_embedding_and_gate(
                    step_idx,
                    dtype=emb.dtype,
                    device=emb.device,
                )
            else:
                step_emb = None
                step_gate = None

            for block in stage_blks:
                kinds: list[str] = []
                if block.engram is not None:
                    kinds.append("engram")
                kinds.extend(["attn", "ffn"])

                for kind in kinds:
                    q_vec = block.get_attnres_query(kind, step_idx=step_idx, device=emb.device)
                    n_b = len(bank_srcs)
                    has_part = (not is_full) and (partial is not None)

                    def _site_step(
                        q_t: torch.Tensor,
                        part_t: torch.Tensor | None,
                        s_emb_t: torch.Tensor | None,
                        s_gate_t: torch.Tensor | None,
                        v0_t: torch.Tensor | None,
                        *bk_flat: torch.Tensor,
                        _blk: ModularTransformerBlock = block,
                        _kind: str = kind,
                        _nb: int = n_b,
                        _hp: bool = has_part,
                    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
                        b_s = list(bk_flat[:_nb])
                        b_k = list(bk_flat[_nb:])
                        if _hp and part_t is not None:
                            srcs = b_s + [part_t]
                            keys = b_k + [attnres_key_rmsnorm(part_t, eps=eps)]
                        else:
                            srcs = b_s
                            keys = b_k
                        h_agg, _ = attnres_depth_aggregate(q_t, srcs, keys)
                        h_in = (h_agg + s_emb_t) if s_emb_t is not None else h_agg
                        if _kind == "engram":
                            b_out = _blk.run_engram_sublayer(h_in, input_ids, valid_mask)
                            if s_gate_t is not None:
                                b_out = s_gate_t * b_out
                            return b_out
                        if _kind == "attn":
                            b_out, v0_next = _blk.run_attn_sublayer(h_in, cos, sin, sdpa_mask, v0_t)
                            if s_gate_t is not None:
                                b_out = s_gate_t * b_out
                            return b_out, v0_next
                        b_out = _blk.run_ffn_sublayer(h_in, valid_mask)
                        if s_gate_t is not None:
                            b_out = s_gate_t * b_out
                        return b_out

                    ckpt_out = activation_checkpoint(
                        _site_step,
                        q_vec,
                        partial,
                        step_emb,
                        step_gate,
                        v0,
                        *bank_srcs,
                        *bank_keys,
                        use_reentrant=False,
                    )
                    if kind == "attn":
                        assert isinstance(ckpt_out, tuple)
                        branch_out, v0 = ckpt_out
                    else:
                        assert isinstance(ckpt_out, torch.Tensor)
                        branch_out = ckpt_out

                    cur_blk_id = (sublayer_idx * n_blocks) // n_exec
                    seal_block = (sublayer_idx == n_exec - 1) or (
                        ((sublayer_idx + 1) * n_blocks) // n_exec != cur_blk_id
                    )
                    if is_full:
                        bank_srcs.append(branch_out)
                        bank_keys.append(attnres_key_rmsnorm(branch_out, eps=eps))
                    else:
                        partial = branch_out if partial is None else (partial + branch_out)
                        if seal_block:
                            bank_srcs.append(partial)
                            bank_keys.append(attnres_key_rmsnorm(partial, eps=eps))
                            partial = None
                    sublayer_idx += 1

        assert self.attnres_readout_query is not None
        if (not is_full) and (partial is not None):
            final_srcs = bank_srcs + [partial]
            final_keys = bank_keys + [attnres_key_rmsnorm(partial, eps=eps)]
        else:
            final_srcs = bank_srcs
            final_keys = bank_keys
        pooled, _ = attnres_depth_aggregate(self.attnres_readout_query, final_srcs, final_keys)
        h_final = self.norm_f(pooled)
        amp_device = "cuda" if h_final.is_cuda else "cpu"
        with torch.amp.autocast(amp_device, enabled=False):
            logits = F.linear(h_final.float(), self.lm_head.weight.float())
        return logits, []

    def forward_with_readout(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        right_padded: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run pure-sequence forward pass returning `(logits_fp32, h_final_normed)` without storing layer taps."""
        captured: list[torch.Tensor] = []

        def _hook(_mod: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            captured.append(output)

        handle = self.norm_f.register_forward_hook(_hook)
        try:
            logits = self.forward(
                input_ids,
                attention_mask=attention_mask,
                right_padded=right_padded,
            )
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError("Failed to capture norm_f readout hidden state")
        return logits, captured[-1]


class NextGenTrainingWrapper(nn.Module):
    """DDP-ready training wrapper coupling `PureSeqNextGenModel` + optional `TrainingOnlyAuxGeomHead`."""

    def __init__(
        self,
        backbone: PureSeqNextGenModel,
        aux_head: TrainingOnlyAuxGeomHead | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.aux_head = aux_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        right_padded: bool = True,
        return_readout: bool = False,
        struct_batch: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        if self.aux_head is not None and struct_batch is not None:
            logits, h_final = self.backbone.forward_with_readout(
                input_ids,
                attention_mask=attention_mask,
                right_padded=right_padded,
            )
            valid_mask = (
                attention_mask.to(dtype=torch.bool)
                if attention_mask is not None
                else torch.ones_like(input_ids, dtype=torch.bool)
            )
            aux_loss, aux_metrics = self.aux_head(
                h_final,
                valid_residue_mask=valid_mask,
                has_struct_mask=struct_batch["has_struct_mask"],
                coords_xyz=struct_batch.get("coords_xyz"),
                coords_ncaco=struct_batch.get("coords_ncaco"),
                precomputed_geom=struct_batch.get("precomputed_geom"),
                z1_targets=struct_batch.get("z1_targets"),
                has_z1_mask=struct_batch.get("has_z1_mask"),
            )
            return logits, aux_loss, aux_metrics
        if return_readout:
            logits, h_final = self.backbone.forward_with_readout(
                input_ids,
                attention_mask=attention_mask,
                right_padded=right_padded,
            )
            if self.aux_head is not None:
                logits = logits + self.aux_head._zero_touch(h_final)
            return logits, h_final
        logits = self.backbone(
            input_ids,
            attention_mask=attention_mask,
            right_padded=right_padded,
        )
        if self.aux_head is not None:
            logits = logits + self.aux_head._zero_touch(logits)
        return logits


def compute_output_gradient_rank(
    backbone: PureSeqNextGenModel,
    aux_head: TrainingOnlyAuxGeomHead | None,
    input_ids: torch.Tensor,
    target_aa: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    coords_xyz: torch.Tensor | None = None,
    z1_targets: torch.Tensor | None = None,
    svd_rtol: float = 1e-5,
) -> dict[str, Any]:
    """Measure numerical rank of output-head gradient `dL / dh_final` (`rank <= 19` vs `> 19` with aux head)."""
    was_training = backbone.training
    backbone.eval()
    if aux_head is not None:
        aux_head.eval()
    try:
        valid = torch.ones_like(input_ids, dtype=torch.bool)
        _, h_det = backbone.forward_with_readout(input_ids, valid, right_padded=True)
        h_leaf = h_det.detach().float().clone().requires_grad_(True)
        logits = F.linear(h_leaf, backbone.lm_head.weight.float())
        bsz, seq_len, vocab = logits.shape
        ce_all = F.cross_entropy(
            logits.view(bsz * seq_len, vocab),
            target_aa.long().view(bsz * seq_len),
            reduction="none",
        ).view(bsz, seq_len)
        m_f = loss_mask.to(dtype=torch.bool)
        loss_seq = torch.where(m_f, ce_all, torch.zeros_like(ce_all)).sum() / m_f.sum().clamp(min=1)

        if aux_head is not None and (coords_xyz is not None or z1_targets is not None):
            has_s = torch.ones(bsz, dtype=torch.bool, device=input_ids.device)
            loss_aux, _ = aux_head(
                h_leaf,
                valid_residue_mask=valid,
                has_struct_mask=has_s,
                coords_xyz=coords_xyz,
                z1_targets=z1_targets,
            )
            total_loss = loss_seq + loss_aux
        else:
            total_loss = loss_seq

        (grad_h,) = torch.autograd.grad(total_loss, h_leaf)
        g_mat = grad_h.reshape(bsz * seq_len, -1).detach().cpu().to(torch.float64)
        svals = torch.linalg.svdvals(g_mat)
        thresh = float(svals[0].item()) * float(svd_rtol) if svals.numel() > 0 else 0.0
        eff_rank = int((svals > thresh).sum().item())
        top20_energy = (
            float((svals[:20].pow(2).sum() / svals.pow(2).sum().clamp(min=1e-30)).item())
            if svals.numel() > 0
            else 1.0
        )
        return {
            "numerical_rank": eff_rank,
            "top19_energy_fraction": float(
                (svals[:19].pow(2).sum() / svals.pow(2).sum().clamp(min=1e-30)).item()
            )
            if svals.numel() > 0
            else 1.0,
            "top20_energy_fraction": top20_energy,
            "max_singular_value": float(svals[0].item()) if svals.numel() > 0 else 0.0,
            "sv_20": float(svals[19].item()) if svals.numel() >= 20 else 0.0,
            "sv_21": float(svals[20].item()) if svals.numel() >= 21 else 0.0,
        }
    finally:
        if was_training:
            backbone.train()
            if aux_head is not None:
                aux_head.train()


__all__ = [
    "LOCAL_DIST_OFFSETS",
    "NextGenTrainingWrapper",
    "PureSeqNextGenModel",
    "TrainingOnlyAuxGeomHead",
    "compute_output_gradient_rank",
    "count_architecture_parameters",
    "extract_training_geom_targets_torch",
]
