"""Input x Output Star Orthogonal Matrix Transformer (Section 6.1 item 1.4(i-ii) & Section 6.2 item 2.2).

Supports both:
  1. Synthetic Multi-Track Star Matrix (``S, Z_1, Z_2, X_cont``):
     - Input axis: ``{none, z1, z2, z1_z2, x_cont}`` -> exact ``b_ext(Z)`` (vs_null & vs_shuf)
     - Output axis: ``{s, s_z1, s_z1_z2}`` -> exact chain rule ``Delta h(S) + Delta h(Z_1 | S) + Delta h(Z_2 | S, Z_1)``
  2. Real-Protein Pan-Modal Star Matrix & Decoupled Validation (``S, 3D, MSA, Env``):
     - Input axis: ``{none, 3d_disc, 3d_cont, msa, env, 3d_cont_msa, 3d_cont_env, msa_env, 3d_cont_msa_env}``
     - Output axis: ``{s, s_3d, s_msa, s_env, s_3d_msa_env, s_3d_decoupled_flow}``
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from ..multimodal.model import MultiTrackTransformerBlock
from ..supply_demand.model import RMSNorm, precompute_rope_cos_sin
from .decoupled_model import (
    ContinuousFlowVelocityHead,
    SE3InvariantContinuousEncoder,
)
from .spec import (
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

MSA_FEATURE_DIM: int = 22  # 20 AA homolog freqs + log1p(N_eff)/5 + site Shannon entropy / log2(20)
ENV_NUM_SLOTS: int = 4     # [thermal_bin, fold_class_bin, ec_class_bin, pI_charge_regime_bin]
ENV_VOCAB_PER_SLOT: int = 16


class ConditionalChainHead(nn.Module):
    """Per-residue conditional readout head modeling ``p(Y_k | h_trunk, previous_chain_tokens)``.

    Enables exact evaluation of conditional chain-rule entropy drops:
      - ``Delta h(Z_1 | S) = H_0(Z_1) - H_theta(Z_1 | S)``
      - ``Delta h(Z_2 | S, Z_1) = H_0(Z_2) - H_theta(Z_2 | S, Z_1)``
    while propagating multi-track auxiliary gradients straight into ``h_trunk``.
    """

    def __init__(
        self,
        d_model: int,
        out_vocab: int = VOCAB_Z_TRACK,
        *,
        n_cond_tracks: int = 1,
        cond_vocab: int = 23,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.out_vocab = int(out_vocab)
        self.n_cond_tracks = int(n_cond_tracks)
        self.cond_embs = nn.ModuleList(
            [nn.Embedding(cond_vocab, self.d_model // 2) for _ in range(self.n_cond_tracks)]
        )
        in_dim = self.d_model + self.n_cond_tracks * (self.d_model // 2)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, self.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(self.d_model, self.out_vocab, bias=False),
        )
        for emb in self.cond_embs:
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                if cond_vocab > TRACK_ABSENT_ID:
                    emb.weight[TRACK_PAD_ID].zero_()
                    emb.weight[TRACK_ABSENT_ID].zero_()
        nn.init.normal_(self.mlp[0].weight, mean=0.0, std=0.02)
        nn.init.normal_(self.mlp[2].weight, mean=0.0, std=0.02 / math.sqrt(float(self.d_model)))

    def forward(self, h: torch.Tensor, cond_tokens: list[torch.Tensor]) -> torch.Tensor:
        parts = [h.float()]
        for idx, emb_layer in enumerate(self.cond_embs):
            tok = cond_tokens[idx]
            parts.append(emb_layer(tok).float())
        return self.mlp(torch.cat(parts, dim=-1))


@dataclass
class StarForwardOutput:
    """Unified outputs for both Synthetic Star (1.4) and Real-Protein Pan-Modal Star (2.2)."""

    aa_logits: torch.Tensor
    z1_logits: torch.Tensor | None = None
    z2_logits: torch.Tensor | None = None
    msa_logits: torch.Tensor | None = None
    env_logits: torch.Tensor | None = None     # (B, ENV_NUM_SLOTS, ENV_VOCAB_PER_SLOT)
    flow_targets: torch.Tensor | None = None
    hidden_last: torch.Tensor | None = None
    hidden_states: list[torch.Tensor] | None = None


class MultimodalStarTransformer(nn.Module):
    """Matched-trunk Multi-Modal Star Transformer with zero-leakage modality gating."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(
        self,
        spec: ScaleSpec | str,
        *,
        objective: str = "oa_uniform",
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        # Enabled input modalities
        use_z1_in: bool = False,
        use_z2_in: bool = False,
        use_x_cont_in: bool = False,
        use_msa_in: bool = False,
        use_env_in: bool = False,
        has_4atom_backbone: bool = False,
        extra_scalar_dim: int = 3,
        # Enabled output modalities
        use_z1_out: bool = False,
        use_z2_out: bool = False,
        use_msa_out: bool = False,
        use_env_out: bool = False,
        use_flow_out: bool = False,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if isinstance(spec, str):
            spec = SCALE_SPECS[spec]
        self.spec = spec
        self.objective = canonicalize_objective(objective)
        self.is_causal = self.objective == "ar"
        self.max_seq_len = int(max_seq_len)
        self.rope_base = float(rope_base)

        self.use_z1_in = bool(use_z1_in)
        self.use_z2_in = bool(use_z2_in)
        self.use_x_cont_in = bool(use_x_cont_in)
        self.use_msa_in = bool(use_msa_in)
        self.use_env_in = bool(use_env_in)
        self.has_4atom_backbone = bool(has_4atom_backbone)

        self.use_z1_out = bool(use_z1_out)
        self.use_z2_out = bool(use_z2_out)
        self.use_msa_out = bool(use_msa_out)
        self.use_env_out = bool(use_env_out)
        self.use_flow_out = bool(use_flow_out)

        # Matched Transformer trunk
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

        # Input modality encoders (outside trunk, strictly zero-gated when absent!)
        self.z1_in_emb = nn.Embedding(TRACK_INPUT_VOCAB_SIZE, spec.d_model) if self.use_z1_in else None
        self.z2_in_emb = nn.Embedding(TRACK_INPUT_VOCAB_SIZE, spec.d_model) if self.use_z2_in else None
        self.cont_encoder = (
            SE3InvariantContinuousEncoder(
                d_model=spec.d_model,
                n_heads=spec.n_heads,
                extra_scalar_dim=extra_scalar_dim,
                has_4atom_backbone=self.has_4atom_backbone,
                norm_eps=norm_eps,
            )
            if (self.use_x_cont_in or self.use_flow_out)
            else None
        )
        if self.use_msa_in:
            self.msa_in_mlp = nn.Sequential(
                nn.Linear(MSA_FEATURE_DIM, spec.d_model, bias=False),
                nn.SiLU(),
                nn.Linear(spec.d_model, spec.d_model, bias=False),
            )
        else:
            self.msa_in_mlp = None

        if self.use_env_in:
            self.env_in_embs = nn.ModuleList(
                [nn.Embedding(ENV_VOCAB_PER_SLOT + 1, spec.d_model) for _ in range(ENV_NUM_SLOTS)]
            )
        else:
            self.env_in_embs = None

        # Output chain-rule & auxiliary heads
        self.z1_out_head = (
            ConditionalChainHead(spec.d_model, VOCAB_Z_TRACK, n_cond_tracks=1, cond_vocab=23)
            if self.use_z1_out
            else None
        )
        self.z2_out_head = (
            ConditionalChainHead(spec.d_model, VOCAB_Z_TRACK, n_cond_tracks=2, cond_vocab=23)
            if self.use_z2_out
            else None
        )
        self.msa_out_head = (
            ConditionalChainHead(spec.d_model, VOCAB_AA, n_cond_tracks=1, cond_vocab=23)
            if self.use_msa_out
            else None
        )
        self.env_out_head = (
            nn.Linear(spec.d_model, ENV_NUM_SLOTS * ENV_VOCAB_PER_SLOT, bias=False)
            if self.use_env_out
            else None
        )
        self.flow_out_head = (
            ContinuousFlowVelocityHead(spec.d_model, self.cont_encoder.flow_target_dim)
            if (self.use_flow_out and self.cont_encoder is not None)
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

        for emb in (self.z1_in_emb, self.z2_in_emb):
            if emb is not None:
                nn.init.normal_(emb.weight, mean=0.0, std=base_std)
                with torch.no_grad():
                    emb.weight[TRACK_PAD_ID].zero_()
                    emb.weight[TRACK_ABSENT_ID].zero_()
        if self.msa_in_mlp is not None:
            nn.init.normal_(self.msa_in_mlp[0].weight, mean=0.0, std=base_std)
            nn.init.normal_(self.msa_in_mlp[2].weight, mean=0.0, std=out_std)
        if self.env_in_embs is not None:
            for e_emb in self.env_in_embs:
                nn.init.normal_(e_emb.weight, mean=0.0, std=base_std)
                with torch.no_grad():
                    e_emb.weight[ENV_VOCAB_PER_SLOT].zero_()  # absent slot
        if self.env_out_head is not None:
            nn.init.normal_(self.env_out_head.weight, mean=0.0, std=out_std)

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
        return torch.where(allow, pair_bias.to(dtype=target_dtype), torch.full_like(mask, neg_inf))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        # External input tracks
        z1_in: torch.Tensor | None = None,
        z1_present: torch.Tensor | None = None,
        z2_in: torch.Tensor | None = None,
        z2_present: torch.Tensor | None = None,
        x_cont_in: torch.Tensor | None = None,
        coords_ncaco: torch.Tensor | None = None,
        coord_mask: torch.Tensor | None = None,
        x_present: torch.Tensor | None = None,
        msa_feats_in: torch.Tensor | None = None,
        msa_present: torch.Tensor | None = None,
        env_tags_in: torch.Tensor | None = None,  # (B, ENV_NUM_SLOTS) int64
        env_present: torch.Tensor | None = None,
        # Conditioning tokens for exact chain-rule output heads
        chain_s_tokens: torch.Tensor | None = None,
        chain_z1_tokens: torch.Tensor | None = None,
        right_padded: bool = False,
        return_hidden_states: bool = False,
    ) -> StarForwardOutput:
        bsz, seq_len = input_ids.shape
        dev = input_ids.device
        valid = (
            (input_ids != PAD_TOKEN_ID)
            if attention_mask is None
            else attention_mask.to(dtype=torch.bool)
        )

        h = self.tok_emb(input_ids)
        pair_bias: torch.Tensor | None = None
        flow_targets: torch.Tensor | None = None

        if self.use_z1_in and self.z1_in_emb is not None and z1_in is not None:
            p_z1 = torch.ones((bsz,), dtype=torch.bool, device=dev) if z1_present is None else z1_present.bool()
            tok = torch.where(p_z1.unsqueeze(1), z1_in, TRACK_ABSENT_ID)
            emb = self.z1_in_emb(tok)
            h = h + torch.where(p_z1.view(bsz, 1, 1) & valid.unsqueeze(-1), emb, torch.zeros_like(emb))

        if self.use_z2_in and self.z2_in_emb is not None and z2_in is not None:
            p_z2 = torch.ones((bsz,), dtype=torch.bool, device=dev) if z2_present is None else z2_present.bool()
            tok = torch.where(p_z2.unsqueeze(1), z2_in, TRACK_ABSENT_ID)
            emb = self.z2_in_emb(tok)
            h = h + torch.where(p_z2.view(bsz, 1, 1) & valid.unsqueeze(-1), emb, torch.zeros_like(emb))

        if self.cont_encoder is not None and (x_cont_in is not None or coords_ncaco is not None):
            p_x = torch.zeros((bsz,), dtype=torch.bool, device=dev) if x_present is None else x_present.bool()
            c_mask = valid if coord_mask is None else (coord_mask.bool() & valid)
            if coords_ncaco is not None:
                xyz = coords_ncaco[:, :, 1, :]
                extra_sc = x_cont_in if (x_cont_in is not None and x_cont_in.shape[-1] > 0) else None
            else:
                assert x_cont_in is not None
                xyz = x_cont_in[:, :, :3]
                extra_sc = x_cont_in[:, :, 3:] if x_cont_in.shape[-1] > 3 else None

            node_geom, p_bias, flow_targets = self.cont_encoder(
                xyz,
                c_mask,
                p_x if self.use_x_cont_in else torch.zeros_like(p_x),
                extra_scalars=extra_sc,
                coords_ncaco=coords_ncaco,
                target_dtype=h.dtype,
            )
            if self.use_x_cont_in:
                h = h + node_geom
                pair_bias = p_bias

        if self.use_msa_in and self.msa_in_mlp is not None and msa_feats_in is not None:
            p_m = torch.ones((bsz,), dtype=torch.bool, device=dev) if msa_present is None else msa_present.bool()
            m_emb = self.msa_in_mlp(msa_feats_in.to(dtype=h.dtype))
            h = h + torch.where(p_m.view(bsz, 1, 1) & valid.unsqueeze(-1), m_emb, torch.zeros_like(m_emb))

        if self.use_env_in and self.env_in_embs is not None and env_tags_in is not None:
            p_e = torch.ones((bsz,), dtype=torch.bool, device=dev) if env_present is None else env_present.bool()
            env_sum = torch.zeros((bsz, spec_d := self.spec.d_model), dtype=h.dtype, device=dev)
            for s_idx, emb_slot in enumerate(self.env_in_embs):
                slot_tok = torch.where(p_e, env_tags_in[:, s_idx].clamp(0, ENV_VOCAB_PER_SLOT), ENV_VOCAB_PER_SLOT)
                env_sum = env_sum + emb_slot(slot_tok).to(dtype=h.dtype)
            env_b = env_sum.view(bsz, 1, spec_d)
            h = h + torch.where(p_e.view(bsz, 1, 1) & valid.unsqueeze(-1), env_b, torch.zeros_like(h))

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

        eff_s = (
            torch.full((bsz, seq_len), TRACK_ABSENT_ID, dtype=torch.long, device=dev)
            if chain_s_tokens is None
            else chain_s_tokens.clamp(0, 22)
        )
        eff_z1 = (
            torch.full((bsz, seq_len), TRACK_ABSENT_ID, dtype=torch.long, device=dev)
            if chain_z1_tokens is None
            else chain_z1_tokens.clamp(0, 22)
        )

        z1_logits = self.z1_out_head(h_norm, [eff_s]) if self.z1_out_head is not None else None
        z2_logits = self.z2_out_head(h_norm, [eff_s, eff_z1]) if self.z2_out_head is not None else None
        msa_logits = self.msa_out_head(h_norm, [eff_s]) if self.msa_out_head is not None else None

        env_logits: torch.Tensor | None = None
        if self.env_out_head is not None:
            w = valid.to(dtype=h_norm.dtype).unsqueeze(-1)
            pooled = (h_norm * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
            env_logits = self.env_out_head(pooled).float().view(bsz, ENV_NUM_SLOTS, ENV_VOCAB_PER_SLOT)

        return StarForwardOutput(
            aa_logits=aa_logits,
            z1_logits=z1_logits,
            z2_logits=z2_logits,
            msa_logits=msa_logits,
            env_logits=env_logits,
            flow_targets=flow_targets,
            hidden_last=h_norm,
            hidden_states=h_list,
        )


def configure_synthetic_star_flags(star_input: str, star_output: str) -> dict[str, bool]:
    """Map (star_input, star_output) strings to MultimodalStarTransformer boolean constructor flags."""
    return {
        "use_z1_in": star_input in ("z1", "z1_z2"),
        "use_z2_in": star_input in ("z2", "z1_z2"),
        "use_x_cont_in": star_input == "x_cont",
        "use_msa_in": False,
        "use_env_in": False,
        "has_4atom_backbone": False,
        "use_z1_out": star_output in ("s_z1", "s_z1_z2"),
        "use_z2_out": star_output == "s_z1_z2",
        "use_msa_out": False,
        "use_env_out": False,
        "use_flow_out": False,
    }


def configure_panmodal_star_flags(panmodal_input: str, panmodal_output: str) -> dict[str, bool]:
    """Map (panmodal_input, panmodal_output) strings to MultimodalStarTransformer flags for 2.2."""
    return {
        "use_z1_in": panmodal_input == "3d_disc",
        "use_z2_in": False,
        "use_x_cont_in": "3d_cont" in panmodal_input,
        "use_msa_in": "msa" in panmodal_input,
        "use_env_in": "env" in panmodal_input,
        "has_4atom_backbone": True,
        "use_z1_out": panmodal_output in ("s_3d", "s_3d_msa_env", "s_3d_decoupled_flow"),
        "use_z2_out": False,
        "use_msa_out": panmodal_output in ("s_msa", "s_3d_msa_env"),
        "use_env_out": panmodal_output in ("s_env", "s_3d_msa_env"),
        "use_flow_out": panmodal_output == "s_3d_decoupled_flow",
    }


__all__ = [
    "ConditionalChainHead",
    "ENV_NUM_SLOTS",
    "ENV_VOCAB_PER_SLOT",
    "MSA_FEATURE_DIM",
    "MultimodalStarTransformer",
    "StarForwardOutput",
    "configure_panmodal_star_flags",
    "configure_synthetic_star_flags",
]
