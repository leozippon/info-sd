"""Read-Write Decoupled Multimodal Protein Transformer (Section 6.1 item 1.4(iii) & Section 6.2 item 2.2).

Compares:
  1. ``unified_discrete_codebook``: quantized discrete Z_1 token embedding in + quantized Z_1 CE head out.
  2. ``read_cont_write_disc``: unquantized SE(3)-invariant continuous encoder in + discrete Z_1 CE head out.
  3. ``read_disc_write_both``: discrete Z_1 token embedding in + decoupled discrete Z_1 CE AND continuous flow head out.
  4. ``read_write_decoupled``: unquantized SE(3)-invariant continuous encoder (pairwise distance RBFs +
     local orthonormal frame MLP, zero quantization loss) + decoupled discrete Z_1 CE head AND continuous
     optimal-transport conditional flow-matching velocity head on SE(3)-invariant local coordinates!
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from ..multimodal.model import MultiTrackTransformerBlock
from ..supply_demand.model import RMSNorm, precompute_rope_cos_sin
from .spec import (
    DECOUPLED_ARCH_ARMS,
    DEFAULT_MAX_SEQ_LEN,
    PAD_TOKEN_ID,
    SCALE_SPECS,
    ScaleSpec,
    TRACK_ABSENT_ID,
    TRACK_INPUT_VOCAB_SIZE,
    TRACK_PAD_ID,
    VOCAB_AA,
    VOCAB_Z_TRACK,
    canonicalize_objective,
)

# Local neighbor offsets projected into each residue's proper SO(3) local frame
LOCAL_FRAME_OFFSETS: tuple[int, ...] = (-4, -3, -2, -1, 1, 2, 3, 4)


def build_so3_local_frames(
    ca_xyz: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    n_xyz: torch.Tensor | None = None,
    c_xyz: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct per-residue proper SO(3) orthonormal local frames ``R_i in R^{B x L x 3 x 3}``.

    - When 4-atom backbone ``(n_xyz, ca_xyz, c_xyz)`` is given, uses exact Gram-Schmidt on
      ``u1 = C_i - CA_i`` and ``u2 = N_i - CA_i`` (strictly proper ``det(R_i) = +1``).
    - When single-trace 3D coordinates ``ca_xyz`` are given (synthetic ``X_cont[..., :3]``),
      uses local forward/backward bond vectors ``u1 = x_{i+1} - x_i`` and ``u2 = x_{i-1} - x_i``.
    """
    ca = ca_xyz.float()
    bsz, seq_len, _ = ca.shape
    mask = valid_mask.to(dtype=torch.bool)

    if n_xyz is not None and c_xyz is not None:
        u1 = c_xyz.float() - ca
        u2 = n_xyz.float() - ca
        frame_ok = mask & torch.isfinite(u1).all(dim=-1) & torch.isfinite(u2).all(dim=-1)
    else:
        if seq_len < 3:
            eye = torch.eye(3, dtype=torch.float32, device=ca.device).view(1, 1, 3, 3).expand(bsz, seq_len, 3, 3)
            return eye, torch.zeros((bsz, seq_len), dtype=torch.bool, device=ca.device)
        # Interior i in [1, L-2]: u1 = x_{i+1} - x_i, u2 = x_{i-1} - x_i
        # Boundary i = 0: u1 = x_1 - x_0, u2 = x_2 - x_0; Boundary i = L-1: u1 = x_{L-1} - x_{L-2}, u2 = x_{L-3} - x_{L-1}
        ca_next = torch.cat([ca[:, 1:, :], ca[:, -1:, :]], dim=1)
        ca_prev = torch.cat([ca[:, 2:3, :], ca[:, :-1, :]], dim=1)
        u1 = ca_next - ca
        u1[:, -1, :] = ca[:, -1, :] - ca[:, -2, :]
        u2 = ca_prev - ca
        u2[:, -1, :] = ca[:, -3, :] - ca[:, -1, :]

        m_next = torch.cat([mask[:, 1:], mask[:, -2:-1]], dim=1)
        m_prev = torch.cat([mask[:, 2:3], mask[:, :-1]], dim=1)
        m_prev[:, -1] = mask[:, -3]
        frame_ok = mask & m_next & m_prev

    e1 = u1 / torch.linalg.norm(u1, dim=-1, keepdim=True).clamp(min=eps)
    proj = (u2 * e1).sum(dim=-1, keepdim=True) * e1
    orth = u2 - proj
    orth_norm = torch.linalg.norm(orth, dim=-1, keepdim=True)
    non_collinear = orth_norm.squeeze(-1) > 1e-4
    frame_ok = frame_ok & non_collinear
    e2 = orth / orth_norm.clamp(min=eps)
    e3 = torch.cross(e1, e2, dim=-1)

    # Stack columns [e1, e2, e3] -> R_i of shape (B, L, 3, 3)
    R = torch.stack([e1, e2, e3], dim=-1)
    eye = torch.eye(3, dtype=torch.float32, device=ca.device).view(1, 1, 3, 3)
    R = torch.where(frame_ok.view(bsz, seq_len, 1, 1), R, eye)
    return R, frame_ok


def extract_se3_invariant_local_features(
    coords_xyz: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    extra_scalars: torch.Tensor | None = None,
    coords_ncaco: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute SE(3)-invariant local-frame features AND standardized continuous flow targets.

    Returns ``(node_features, flow_targets)``:
      - ``node_features``: ``(B, L, D_feat)`` SE(3)-invariant local-frame vectors + inverse distances + scalars
      - ``flow_targets``: ``(B, L, D_flow)`` SE(3)-invariant local-frame displacement & scalar targets
        for continuous conditional flow matching / coordinate denoising!
    """
    bsz, seq_len, _ = coords_xyz.shape
    mask = valid_mask.to(dtype=torch.bool)
    n_xyz = coords_ncaco[:, :, 0, :] if coords_ncaco is not None else None
    ca_xyz = coords_ncaco[:, :, 1, :] if coords_ncaco is not None else coords_xyz
    c_xyz = coords_ncaco[:, :, 2, :] if coords_ncaco is not None else None
    o_xyz = coords_ncaco[:, :, 3, :] if (coords_ncaco is not None and coords_ncaco.shape[2] >= 4) else None

    ca = torch.where(mask.unsqueeze(-1), ca_xyz.float(), torch.zeros_like(ca_xyz.float()))
    R, frame_ok = build_so3_local_frames(ca, mask, n_xyz=n_xyz, c_xyz=c_xyz)
    # R^T @ delta_x: einsum('blij,bli->blj') since R[..., :, j] is basis vector e_j
    feat_parts: list[torch.Tensor] = []
    flow_parts: list[torch.Tensor] = []

    for off in LOCAL_FRAME_OFFSETS:
        if abs(off) >= seq_len:
            feat_parts.append(torch.zeros((bsz, seq_len, 4), dtype=torch.float32, device=ca.device))
            if off in (1, 2, -1):
                flow_parts.append(torch.zeros((bsz, seq_len, 3), dtype=torch.float32, device=ca.device))
            continue
        if off > 0:
            shifted = torch.cat([ca[:, off:, :], torch.zeros((bsz, off, 3), dtype=torch.float32, device=ca.device)], dim=1)
            m_sh = torch.cat([mask[:, off:], torch.zeros((bsz, off), dtype=torch.bool, device=ca.device)], dim=1)
        else:
            k = -off
            shifted = torch.cat([torch.zeros((bsz, k, 3), dtype=torch.float32, device=ca.device), ca[:, :-k, :]], dim=1)
            m_sh = torch.cat([torch.zeros((bsz, k), dtype=torch.bool, device=ca.device), mask[:, :-k]], dim=1)

        pair_ok = frame_ok & m_sh
        delta_world = shifted - ca
        # Project into local frame: v_local = R^T delta_world, scaled by 1/4.0 A for unit variance
        v_local = torch.einsum("blij,bli->blj", R, delta_world) * 0.25
        dist = torch.linalg.norm(delta_world, dim=-1, keepdim=True)
        inv_d = 1.0 / (1.0 + dist * 0.25)
        vec4 = torch.cat([v_local, inv_d], dim=-1)
        vec4 = torch.where(pair_ok.unsqueeze(-1), vec4, torch.zeros_like(vec4))
        feat_parts.append(vec4)
        if off in (1, 2, -1):
            v_f = torch.where(pair_ok.unsqueeze(-1), v_local, torch.zeros_like(v_local))
            flow_parts.append(v_f)

    if o_xyz is not None:
        o_safe = torch.where(mask.unsqueeze(-1) & torch.isfinite(o_xyz), o_xyz.float(), ca)
        o_local = torch.einsum("blij,bli->blj", R, o_safe - ca) * 0.5
        o_local = torch.where(frame_ok.unsqueeze(-1), o_local, torch.zeros_like(o_local))
        feat_parts.append(o_local)
        flow_parts.append(o_local)

    if extra_scalars is not None and extra_scalars.shape[-1] > 0:
        sc = extra_scalars.float()
        sc = torch.where(mask.unsqueeze(-1) & torch.isfinite(sc), sc, torch.zeros_like(sc))
        feat_parts.append(sc)
        flow_parts.append(sc)

    feat_parts.append(frame_ok.to(dtype=torch.float32).unsqueeze(-1))
    node_feats = torch.cat(feat_parts, dim=-1)
    flow_targets = torch.cat(flow_parts, dim=-1)
    return node_feats, flow_targets


class SE3InvariantContinuousEncoder(nn.Module):
    """Unquantized continuous 3D geometry encoder (pairwise Gaussian RBF bias + SO(3) local-frame MLP).

    Strictly invariant to global rotations R in SO(3) and translations t in R^3, and strictly
    zero-gated whenever ``geom_present == False`` so Z = empty leaks zero bits.
    """

    rbf_centers: torch.Tensor
    rbf_gamma: torch.Tensor

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        extra_scalar_dim: int = 3,
        has_4atom_backbone: bool = False,
        n_rbf: int = 16,
        rbf_min: float = 2.0,
        rbf_max: float = 24.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.extra_scalar_dim = int(extra_scalar_dim)
        self.has_4atom_backbone = bool(has_4atom_backbone)
        self.n_rbf = int(n_rbf)

        # Node feature dimension: 8 offsets * 4 + (3 if 4-atom O else 0) + extra_scalar_dim + 1 validity
        node_in_dim = (
            len(LOCAL_FRAME_OFFSETS) * 4
            + (3 if self.has_4atom_backbone else 0)
            + self.extra_scalar_dim
            + 1
        )
        self.flow_target_dim = (
            3 * 3
            + (3 if self.has_4atom_backbone else 0)
            + self.extra_scalar_dim
        )

        centers = torch.linspace(float(rbf_min), float(rbf_max), self.n_rbf, dtype=torch.float32)
        step = (float(rbf_max) - float(rbf_min)) / float(max(1, self.n_rbf - 1))
        gamma = torch.tensor(1.0 / max(1e-4, 2.0 * (step ** 2)), dtype=torch.float32)
        self.register_buffer("rbf_centers", centers, persistent=False)
        self.register_buffer("rbf_gamma", gamma, persistent=False)

        self.node_mlp = nn.Sequential(
            nn.Linear(node_in_dim, self.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model, bias=False),
        )
        self.node_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.pair_rbf_proj = nn.Linear(self.n_rbf, self.n_heads, bias=False)

        for m in self.node_mlp:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.pair_rbf_proj.weight)

    def forward(
        self,
        coords_xyz: torch.Tensor,
        valid_mask: torch.Tensor,
        geom_present: torch.Tensor,
        *,
        extra_scalars: torch.Tensor | None = None,
        coords_ncaco: torch.Tensor | None = None,
        target_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(node_emb, pair_attn_bias, flow_targets)``."""
        bsz, seq_len, _ = coords_xyz.shape
        mask = valid_mask.to(dtype=torch.bool)
        present = geom_present.to(dtype=torch.bool)

        node_feats, flow_targets = extract_se3_invariant_local_features(
            coords_xyz,
            mask,
            extra_scalars=extra_scalars,
            coords_ncaco=coords_ncaco if self.has_4atom_backbone else None,
        )
        active_node = mask & present.unsqueeze(1)
        h_geom = self.node_norm(self.node_mlp(node_feats.to(dtype=target_dtype)))
        h_geom = torch.where(active_node.unsqueeze(-1), h_geom, torch.zeros_like(h_geom))

        # Pairwise Euclidean distance RBFs on CA / primary 3D coordinates
        ca = coords_ncaco[:, :, 1, :].float() if (self.has_4atom_backbone and coords_ncaco is not None) else coords_xyz.float()
        ca = torch.where(mask.unsqueeze(-1) & torch.isfinite(ca), ca, torch.zeros_like(ca))
        diff = ca.unsqueeze(2) - ca.unsqueeze(1)
        dists = torch.sqrt((diff * diff).sum(dim=-1).clamp(min=1e-12))
        rbf = torch.exp(-self.rbf_gamma * ((dists.unsqueeze(-1) - self.rbf_centers.view(1, 1, 1, -1)) ** 2))
        pair_valid = mask.unsqueeze(2) & mask.unsqueeze(1) & present.view(bsz, 1, 1)
        bias = self.pair_rbf_proj(rbf.to(dtype=target_dtype)).permute(0, 3, 1, 2)
        bias = torch.where(pair_valid.unsqueeze(1), bias, torch.zeros_like(bias))

        return h_geom, bias, flow_targets


class ContinuousFlowVelocityHead(nn.Module):
    """Optimal-Transport Conditional Flow Matching velocity head ``v_theta(h, z_tau, tau)``.

    Models continuous SE(3)-invariant local-frame geometry without discrete quantization loss.
    """

    freq_bands: torch.Tensor

    def __init__(self, d_model: int, target_dim: int, *, time_dim: int = 64) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.target_dim = int(target_dim)
        self.time_dim = int(time_dim)
        half = self.time_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / float(max(1, half - 1)))
        self.register_buffer("freq_bands", freqs, persistent=False)

        in_dim = self.d_model + self.target_dim + self.time_dim
        hid_dim = max(128, self.d_model)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hid_dim, self.target_dim, bias=True),
        )
        nn.init.normal_(self.net[0].weight, mean=0.0, std=0.02)
        nn.init.normal_(self.net[2].weight, mean=0.0, std=0.02 / math.sqrt(float(hid_dim)))
        nn.init.zeros_(self.net[2].bias)

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        angles = tau.float().unsqueeze(-1) * self.freq_bands.view(*([1] * tau.ndim), -1) * (2.0 * math.pi)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, h: torch.Tensor, z_tau: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        t_emb = self._time_embed(tau)
        if t_emb.ndim == 2:
            t_emb = t_emb.unsqueeze(1).expand(-1, h.shape[1], -1)
        inp = torch.cat([h.float(), z_tau.float(), t_emb], dim=-1)
        return self.net(inp)

    def compute_flow_matching_loss(
        self,
        h: torch.Tensor,
        target_z1: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = target_z1.shape
        dev = target_z1.device
        z0 = torch.randn((bsz, seq_len, dim), dtype=torch.float32, device=dev, generator=generator)
        tau = torch.rand((bsz, seq_len), dtype=torch.float32, device=dev, generator=generator)
        tau_u = tau.unsqueeze(-1)
        z1 = target_z1.float()
        z_tau = (1.0 - tau_u) * z0 + tau_u * z1
        v_target = z1 - z0
        v_pred = self.forward(h, z_tau, tau)
        sq_err = ((v_pred - v_target) ** 2).mean(dim=-1)
        sq_err = torch.where(loss_mask, sq_err, torch.zeros_like(sq_err))
        return sq_err.sum() / loss_mask.sum().to(dtype=torch.float32).clamp(min=1.0)

    @torch.no_grad()
    def sample_euler(self, h: torch.Tensor, *, n_steps: int = 16, seed: int = 20261129) -> torch.Tensor:
        """Deterministic Euler ODE integration from tau=0 (zeros/standard normal) to tau=1."""
        bsz, seq_len, _ = h.shape
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z = torch.randn((bsz, seq_len, self.target_dim), generator=gen, dtype=torch.float32).to(h.device)
        dt = 1.0 / float(max(1, int(n_steps)))
        for s in range(int(n_steps)):
            tau = torch.full((bsz, seq_len), (s + 0.5) * dt, dtype=torch.float32, device=h.device)
            v = self.forward(h, z, tau)
            z = z + dt * v
        return z


@dataclass
class DecoupledForwardOutput:
    """Structured outputs from DecoupledMultimodalTransformer."""

    aa_logits: torch.Tensor
    z1_logits: torch.Tensor | None
    flow_targets: torch.Tensor | None
    hidden_last: torch.Tensor
    hidden_states: list[torch.Tensor] | None = None


class DecoupledMultimodalTransformer(nn.Module):
    """Matched-trunk Transformer comparing discrete codebook vs Read-Write Decoupled architecture."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(
        self,
        spec: ScaleSpec | str,
        *,
        arm: str = "read_write_decoupled",
        objective: str = "oa_uniform",
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        extra_scalar_dim: int = 3,
        has_4atom_backbone: bool = False,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if isinstance(spec, str):
            spec = SCALE_SPECS[spec]
        if arm not in DECOUPLED_ARCH_ARMS:
            raise ValueError(f"Unsupported decoupled_arm {arm!r}; expected {DECOUPLED_ARCH_ARMS}")
        self.spec = spec
        self.arm = str(arm)
        self.objective = canonicalize_objective(objective)
        self.is_causal = self.objective == "ar"
        self.max_seq_len = int(max_seq_len)
        self.rope_base = float(rope_base)

        self.reads_continuous = self.arm in ("read_cont_write_disc", "read_write_decoupled")
        self.reads_discrete = self.arm in ("unified_discrete_codebook", "read_disc_write_both")
        self.writes_discrete = True
        self.writes_continuous = self.arm in ("read_disc_write_both", "read_write_decoupled")

        self.tok_emb = nn.Embedding(23, spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, VOCAB_AA, bias=False)
        self.blocks = nn.ModuleList(
            [
                MultiTrackTransformerBlock(
                    d_model=spec.d_model,
                    n_heads=spec.n_heads,
                    d_ff=spec.d_ff,
                    is_causal=self.is_causal,
                    norm_eps=norm_eps,
                )
                for _ in range(spec.n_layers)
            ]
        )
        self.norm_f = RMSNorm(spec.d_model, eps=norm_eps)

        self.z1_emb = nn.Embedding(TRACK_INPUT_VOCAB_SIZE, spec.d_model) if self.reads_discrete else None
        self.cont_encoder = SE3InvariantContinuousEncoder(
            d_model=spec.d_model,
            n_heads=spec.n_heads,
            extra_scalar_dim=extra_scalar_dim,
            has_4atom_backbone=has_4atom_backbone,
            norm_eps=norm_eps,
        )
        self.z1_head = nn.Linear(spec.d_model, VOCAB_Z_TRACK, bias=False) if self.writes_discrete else None
        self.flow_head = (
            ContinuousFlowVelocityHead(spec.d_model, self.cont_encoder.flow_target_dim)
            if self.writes_continuous
            else None
        )

        cos, sin = precompute_rope_cos_sin(self.max_seq_len, spec.head_dim, base=self.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        base_std = 0.02
        res_std = base_std / math.sqrt(2.0 * float(self.spec.n_layers))
        out_std = base_std / math.sqrt(float(self.spec.d_model))
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=base_std)
        for blk in self.blocks:
            assert isinstance(blk, MultiTrackTransformerBlock)
            nn.init.normal_(blk.attn.W_qkv.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.attn.W_o.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn.W_gate_up.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.ffn.W_down.weight, mean=0.0, std=res_std)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=out_std)
        if self.z1_emb is not None:
            nn.init.normal_(self.z1_emb.weight, mean=0.0, std=base_std)
            with torch.no_grad():
                self.z1_emb.weight[TRACK_PAD_ID].zero_()
                self.z1_emb.weight[TRACK_ABSENT_ID].zero_()
        if self.z1_head is not None:
            nn.init.normal_(self.z1_head.weight, mean=0.0, std=out_std)

    def parameter_breakdown(self) -> dict[str, int]:
        p_core = sum(p.numel() for p in self.blocks.parameters()) + sum(
            p.numel() for p in self.norm_f.parameters()
        )
        p_total = sum(p.numel() for p in self.parameters())
        return {
            "n_params_core": int(p_core),
            "n_params_adapters_and_heads": int(p_total - p_core),
            "n_params_total": int(p_total),
        }

    def _build_sdpa_mask(
        self,
        valid: torch.Tensor,
        pair_bias: torch.Tensor | None,
        *,
        right_padded: bool,
        target_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        cur_len = valid.shape[1]
        dev = valid.device
        if pair_bias is None:
            if self.is_causal:
                if right_padded:
                    return None
                tril = torch.ones((cur_len, cur_len), dtype=torch.bool, device=dev).tril()
                diag = torch.eye(cur_len, dtype=torch.bool, device=dev).unsqueeze(0).unsqueeze(1)
                return (tril.unsqueeze(0).unsqueeze(1) & valid[:, None, None, :]) | diag
            return valid[:, None, None, :]

        if self.is_causal:
            tril = torch.ones((cur_len, cur_len), dtype=torch.bool, device=dev).tril()
            diag = torch.eye(cur_len, dtype=torch.bool, device=dev).unsqueeze(0).unsqueeze(1)
            allow = (tril.unsqueeze(0).unsqueeze(1) & valid[:, None, None, :]) | diag
        else:
            diag = torch.eye(cur_len, dtype=torch.bool, device=dev).unsqueeze(0).unsqueeze(1)
            allow = valid[:, None, None, :] | diag

        neg_inf = torch.finfo(target_dtype).min * 0.5
        mask = torch.zeros_like(pair_bias, dtype=target_dtype)
        mask = torch.where(allow, pair_bias.to(dtype=target_dtype), torch.full_like(mask, neg_inf))
        return mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        z1_tokens: torch.Tensor | None = None,
        x_cont: torch.Tensor | None = None,
        coords_ncaco: torch.Tensor | None = None,
        coord_mask: torch.Tensor | None = None,
        cond_present: torch.Tensor | None = None,
        right_padded: bool = False,
        return_hidden_states: bool = False,
    ) -> DecoupledForwardOutput:
        bsz, seq_len = input_ids.shape
        dev = input_ids.device
        valid = (
            (input_ids != PAD_TOKEN_ID)
            if attention_mask is None
            else attention_mask.to(dtype=torch.bool)
        )
        present = (
            torch.zeros((bsz,), dtype=torch.bool, device=dev)
            if cond_present is None
            else cond_present.to(dtype=torch.bool)
        )

        h = self.tok_emb(input_ids)
        pair_bias: torch.Tensor | None = None
        flow_targets: torch.Tensor | None = None

        if self.reads_discrete and self.z1_emb is not None and z1_tokens is not None:
            z_in = torch.where(present.unsqueeze(1), z1_tokens, TRACK_ABSENT_ID)
            z_emb = self.z1_emb(z_in)
            z_emb = torch.where(present.view(bsz, 1, 1) & valid.unsqueeze(-1), z_emb, torch.zeros_like(z_emb))
            h = h + z_emb

        if x_cont is not None or coords_ncaco is not None:
            c_mask = valid if coord_mask is None else (coord_mask.to(dtype=torch.bool) & valid)
            if coords_ncaco is not None:
                xyz = coords_ncaco[:, :, 1, :]
                extra_sc = x_cont if (x_cont is not None and x_cont.shape[-1] > 0) else None
            else:
                assert x_cont is not None
                xyz = x_cont[:, :, :3]
                extra_sc = x_cont[:, :, 3:] if x_cont.shape[-1] > 3 else None

            if self.reads_continuous:
                node_geom, pair_bias, flow_targets = self.cont_encoder(
                    xyz,
                    c_mask,
                    present,
                    extra_scalars=extra_sc,
                    coords_ncaco=coords_ncaco,
                    target_dtype=h.dtype,
                )
                h = h + node_geom
            elif self.writes_continuous:
                _, flow_targets = extract_se3_invariant_local_features(
                    xyz,
                    c_mask,
                    extra_scalars=extra_sc,
                    coords_ncaco=coords_ncaco if self.cont_encoder.has_4atom_backbone else None,
                )

        if seq_len <= self.rope_cos.shape[2]:
            cos, sin = self.rope_cos[:, :, :seq_len, :], self.rope_sin[:, :, :seq_len, :]
        else:
            cos, sin = precompute_rope_cos_sin(seq_len, self.spec.head_dim, base=self.rope_base, device=dev)

        sdpa_mask = self._build_sdpa_mask(valid, pair_bias, right_padded=right_padded, target_dtype=h.dtype)
        h_list: list[torch.Tensor] | None = [h.detach()] if return_hidden_states else None
        for blk in self.blocks:
            h = blk(h, cos, sin, sdpa_mask=sdpa_mask)
            if h_list is not None:
                h_list.append(h.detach())

        h_norm = self.norm_f(h)
        if h_list is not None:
            h_list[-1] = h_norm.detach()

        aa_logits = self.lm_head(h_norm).float()
        z1_logits = self.z1_head(h_norm).float() if self.z1_head is not None else None
        return DecoupledForwardOutput(
            aa_logits=aa_logits,
            z1_logits=z1_logits,
            flow_targets=flow_targets,
            hidden_last=h_norm,
            hidden_states=h_list,
        )


__all__ = [
    "ContinuousFlowVelocityHead",
    "DecoupledForwardOutput",
    "DecoupledMultimodalTransformer",
    "LOCAL_FRAME_OFFSETS",
    "SE3InvariantContinuousEncoder",
    "build_so3_local_frames",
    "extract_se3_invariant_local_features",
]
