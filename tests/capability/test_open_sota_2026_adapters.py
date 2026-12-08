"""CPU unit tests for 2025-2026 Open-SOTA PLM adapters, quantizers, and Xirang stager/evaluator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn

from scripts.capability.panmodal_arena.stage_and_eval_open_sota_xirang import (
    enforce_weights_storage_guardrails,
    main as stage_eval_cli_main,
    verify_staged_checkpoint_dir,
)
from src.capability.open_model_audit.cohort import (
    OPEN_SOTA_2026_PRIORITY_ORDER,
    OPEN_SOTA_2026_SPECS,
    AuditSequenceRecord,
    Paired3DRecord,
    expand_open_sota_model_list,
    resolve_open_sota_spec,
    seq_sha256,
)
from src.capability.open_model_audit.evaluators import (
    AIDO_FM4BIO_VOCAB,
    AIDOProteinOpenEvaluator,
    HyPLMFlashForMaskedLM,
    ProfluentE1ForMaskedLM,
    ProfluentE1OpenEvaluator,
    ProSSTOpenEvaluator,
    ProSSTStructureQuantizer,
    VenusREMOpenEvaluator,
    _ProSSTAutoGraphEncoder,
    _PurePyTorchESMC,
    _SimpleMaskedLMOutput,
    compute_venusrem_homolog_profile_log_probs,
    encode_e1_single_sequence,
    extract_open_evaluator_hidden_taps,
    fuse_venusrem_aa20_logits,
    load_open_audit_evaluator,
    prepare_e1_multiseq_batch,
    score_open_evaluator_mutations_log_odds,
)
from src.capability.supply_demand.spec import assert_no_forbidden_infra_strings


def _sample_audit_records() -> list[AuditSequenceRecord]:
    seqs = [
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEV",
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQ",
        "NVKAAWGKVGAHAGEYGAEALERMFLSFPTTK",
    ]
    return [
        AuditSequenceRecord(
            record_id=f"rec_{i}",
            split="unseen_fold",
            sub_stratum="unseen_fold_af3_length_matched",
            sequence=s,
            seq_len=len(s),
            seq_sha256=seq_sha256(s),
            cath_h="1.10.10.10",
            cath_t="1.10.10",
        )
        for i, s in enumerate(seqs)
    ]


def _make_helical_ncaco_coords(length: int, radius: float = 2.3) -> np.ndarray:
    coords = np.zeros((length, 4, 3), dtype=np.float32)
    for i in range(length):
        theta = i * 1.745
        z = i * 1.5
        ca = np.array([radius * np.cos(theta), radius * np.sin(theta), z], dtype=np.float32)
        coords[i, 1] = ca
        coords[i, 0] = ca + np.array([-0.9, -0.5, -0.8], dtype=np.float32)
        coords[i, 2] = ca + np.array([0.9, 0.5, 0.8], dtype=np.float32)
        coords[i, 3] = coords[i, 2] + np.array([0.0, 1.1, 0.4], dtype=np.float32)
    return coords


def test_open_sota_2026_roster_specs_and_hygiene() -> None:
    mandatory_2026 = {
        "hyplm-flash-650m",
        "profluent-e1-150m",
        "profluent-e1-300m",
        "profluent-e1-600m",
        "aido-protein-16b",
        "aido-protein-rag-16b",
        "prosst-2048",
        "prosst-foldseek",
        "venusrem",
        "venusplm-300m",
        "amplify-350m",
        "ankh-base",
    }
    baselines = {
        "esm2-650m",
        "esm2-3b",
        "esm2-15b",
        "esmc-300m",
        "esmc-600m",
        "esmc-6b",
        "esm3-sm-open-v1",
        "saprot-650m",
        "saprot-1.3b",
        "dplm-650m",
        "dplm2-650m",
        "dplm2-3b",
        "dplm2-struct-tokenizer",
        "proteinmpnn",
    }
    assert mandatory_2026.issubset(OPEN_SOTA_2026_SPECS.keys())
    assert baselines.issubset(OPEN_SOTA_2026_SPECS.keys())
    assert set(OPEN_SOTA_2026_PRIORITY_ORDER) == set(OPEN_SOTA_2026_SPECS.keys())

    assert resolve_open_sota_spec("e1-600m").model_id == "profluent-e1-600m"
    assert resolve_open_sota_spec("hyplm-flash").model_id == "hyplm-flash-650m"
    assert resolve_open_sota_spec("AIDO.Protein-16B").model_id == "aido-protein-16b"
    prio = expand_open_sota_model_list("priority_2026")
    assert mandatory_2026 == set(prio)

    serialized = {k: sp.to_dict() for k, sp in OPEN_SOTA_2026_SPECS.items()}
    assert_no_forbidden_infra_strings(serialized)


def test_hyplm_flash_offline_load_readouts_taps_and_ddg(tmp_path: Path) -> None:
    torch.manual_seed(7)
    ckpt_dir = tmp_path / "hyplm-flash-650m"
    ckpt_dir.mkdir(parents=True)
    cfg = {
        "architectures": ["HyPLMEngine"],
        "vocab_size": 33,
        "num_layers": 2,
        "hidden_size": 32,
        "num_heads": 4,
        "head_dim": 8,
        "intermediate_size": 64,
        "rope_theta": 10000.0,
        "norm_eps": 1e-6,
        "mlm_norm_eps": 1e-5,
        "max_seq_len": 256,
        "tokenizer": "ESM2Tokenizer",
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tiny = HyPLMFlashForMaskedLM.from_config_dict(cfg).eval()
    save_file(tiny.state_dict(), str(ckpt_dir / "model.safetensors"))

    ev = load_open_audit_evaluator("hyplm-flash-650m", model_root=tmp_path, device="cpu", dtype="float32")
    recs = _sample_audit_records()
    res = ev.evaluate_sequence_split(recs, batch_size=2, n_mlm15_draws=2, n_loo_probes=4, n_mdm_strata=4)
    for key in ("mlm_15", "loo", "mdm_16"):
        assert np.isfinite(res[key]["bits_per_res"])
        assert np.isfinite(res[key]["calibrated_bits_per_res"])
        assert res[key]["delta_cal_bits"] >= -1e-6

    taps_out = extract_open_evaluator_hidden_taps(ev, recs[0].sequence)
    assert taps_out["seq_len"] == len(recs[0].sequence)
    for t_name in ("stem", "mid1", "mid2", "final"):
        assert taps_out["taps"][t_name].shape == (len(recs[0].sequence), 32)

    ddg_scores = score_open_evaluator_mutations_log_odds(
        ev, recs[0].sequence, [(0, recs[0].sequence[0], "W"), (3, recs[0].sequence[3], "A")]
    )
    assert len(ddg_scores) == 2 and all(np.isfinite(ddg_scores))


def test_profluent_e1_block_causal_mask_and_homolog_context_mode(tmp_path: Path) -> None:
    torch.manual_seed(11)
    ckpt_dir = tmp_path / "profluent-e1-150m"
    ckpt_dir.mkdir(parents=True)
    cfg = {
        "architectures": ["E1ForMaskedLM"],
        "model_type": "e1",
        "vocab_size": 34,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "pad_token_id": 0,
        "max_num_sequences": 32,
        "global_attention_every_n_layers": 3,
        "rope_theta_within_seq": 10000.0,
        "rope_theta_global": 500000.0,
        "rms_norm_eps": 1e-5,
        "clip_qkv": 8.0,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    e1_model = ProfluentE1ForMaskedLM.from_config_dict(cfg).eval()
    save_file(e1_model.state_dict(), str(ckpt_dir / "model.safetensors"))

    ev = load_open_audit_evaluator("profluent-e1-150m", model_root=tmp_path, device="cpu", dtype="float32")
    assert isinstance(ev, ProfluentE1OpenEvaluator)

    # 1. Verify strict block-causal global attention:
    #    - mutating query tokens NEVER leaks backward into homolog representations/logits!
    #    - mutating homolog tokens DOES update query logits via layer-2 global attention!
    h1 = encode_e1_single_sequence("ACDEFGHIKL")
    h2 = encode_e1_single_sequence("MNPQRSTVWY")
    q_a = encode_e1_single_sequence("ACDE?GHIKL")
    q_b = encode_e1_single_sequence("WWWW?YYYYY")
    inp_a, wp_a, gp_a, sid_a, qoff_a = prepare_e1_multiseq_batch([[h1, h2, q_a]])
    inp_b, wp_b, gp_b, sid_b, _ = prepare_e1_multiseq_batch([[h1, h2, q_b]])
    out_a = ev.model(inp_a, wp_a, gp_a, sid_a).logits
    out_b = ev.model(inp_b, wp_b, gp_b, sid_b).logits
    hom_len = len(h1) + len(h2)
    assert torch.max(torch.abs(out_a[:, :hom_len, :] - out_b[:, :hom_len, :])).item() == 0.0

    h1_alt = encode_e1_single_sequence("YYYYYYYYYY")
    inp_c, wp_c, gp_c, sid_c, _ = prepare_e1_multiseq_batch([[h1_alt, h2, q_a]])
    out_c = ev.model(inp_c, wp_c, gp_c, sid_c).logits
    assert torch.max(torch.abs(out_a[:, qoff_a[0] :, :] - out_c[:, qoff_a[0] :, :])).item() > 1e-4

    # 2. Pure-Sequence Mode (0 homologs) & Homolog-Context Mode (K=4 homologs)
    recs = _sample_audit_records()
    pure_res = ev.evaluate_sequence_split(recs, batch_size=2, n_mlm15_draws=2, n_loo_probes=4, n_mdm_strata=4)
    assert np.isfinite(pure_res["mlm_15"]["bits_per_res"])

    homologs_k4 = [
        [r.sequence, r.sequence[::-1], "ACDEFGHIKLMNPQRSTVWY", "MKTAYIAKQRQISFVKSHFS"] for r in recs
    ]
    hom_res = ev.evaluate_homolog_records(
        recs,
        homologs_k4,
        k_homologs=4,
        batch_size=2,
        n_mlm15_draws=2,
        n_loo_probes=4,
        n_mdm_strata=4,
    )
    assert hom_res["k_homologs"] == 4
    assert np.isfinite(hom_res["b_ext_vs_empty"]["mlm_15"]["b_ext_bits_per_res"])
    assert np.isfinite(hom_res["b_ext_vs_shuffled"]["mlm_15"]["b_ext_bits_per_res"])

    taps_h = extract_open_evaluator_hidden_taps(ev, recs[0].sequence, homologs=homologs_k4[0], k_homologs=4)
    assert taps_h["taps"]["final"].shape == (len(recs[0].sequence), 32)


class _MiniProSSTModel(nn.Module):
    """Minimal ProSSTForMaskedLM-compatible module enforcing explicit token_type_ids & ss_input_ids."""

    def __init__(self, vocab_size: int = 25, ss_vocab_size: int = 35, hidden_size: int = 24) -> None:
        super().__init__()
        self.seq_emb = nn.Embedding(vocab_size, hidden_size)
        self.ss_emb = nn.Embedding(ss_vocab_size, hidden_size)
        self.enc1 = nn.TransformerEncoderLayer(hidden_size, nhead=4, dim_feedforward=48, batch_first=True)
        self.enc2 = nn.TransformerEncoderLayer(hidden_size, nhead=4, dim_feedforward=48, batch_first=True)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ss_input_ids: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ) -> _SimpleMaskedLMOutput:
        del output_attentions
        # Mimic upstream ProSSTEmbeddings bug if token_type_ids is omitted
        if token_type_ids is None:
            raise AttributeError("ProSSTEmbeddings missing position_ids when token_type_ids is None")
        pad_mask = attention_mask == 0
        h0 = self.seq_emb(input_ids) + self.ss_emb(ss_input_ids)
        h1 = self.enc1(h0, src_key_padding_mask=pad_mask)
        h2 = self.enc2(h1, src_key_padding_mask=pad_mask)
        logits = self.head(h2)
        return _SimpleMaskedLMOutput(
            logits=logits,
            hidden_states=(h0, h1, h2) if output_hidden_states else None,
        )


def test_prosst_gvp_quantizer_3d_panel_and_venusrem_fusion(tmp_path: Path) -> None:
    torch.manual_seed(19)
    # 1. Pure-PyTorch GVP AutoGraphEncoder + K-centroids quantizer round-trip & SE(3) invariance
    ae = _ProSSTAutoGraphEncoder(
        item_in_dim=(20, 3), item_h_dim=(16, 4), edge_in_dim=(32, 1), edge_h_dim=(8, 2), num_layers=2
    ).eval()
    ae_path = tmp_path / "AE.pt"
    cent_path = tmp_path / "2048_centroids.npy"
    torch.save(ae.state_dict(), str(ae_path))
    rng = np.random.default_rng(23)
    raw_c = rng.normal(size=(32, 16)).astype(np.float32)
    raw_c /= np.linalg.norm(raw_c, axis=-1, keepdims=True)
    np.save(cent_path, raw_c)

    quantizer = ProSSTStructureQuantizer.from_files(ae_path, cent_path, device="cpu")
    coords_a = _make_helical_ncaco_coords(24, radius=2.3)
    codes_a = quantizer.quantize_coords(coords_a)
    assert len(codes_a) == 24
    assert all(0 <= c < 32 for c in codes_a)

    # Rigid translation + 90-deg Z rotation preserves SE(3)-invariant GVP codes!
    rot_z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    coords_rigid = coords_a @ rot_z.T + np.array([15.0, -7.0, 4.0], dtype=np.float32)
    assert quantizer.quantize_coords(coords_rigid) == codes_a

    # 2. ProSSTOpenEvaluator Pure-Seq vs 3D-Conditioned b_ext_3d
    mini_prosst = _MiniProSSTModel(vocab_size=25, ss_vocab_size=35, hidden_size=24).eval()
    prosst_ev = ProSSTOpenEvaluator(
        model_id="prosst-2048",
        model=mini_prosst,
        structure_mode="gvp_2048",
        quantizer=quantizer,
        ss_vocab_size=35,
        device="cpu",
    )
    seq_recs = _sample_audit_records()[:2]
    seq_res = prosst_ev.evaluate_sequence_split(
        seq_recs, batch_size=2, n_mlm15_draws=2, n_loo_probes=4, n_mdm_strata=4
    )
    assert np.isfinite(seq_res["mlm_15"]["bits_per_res"])

    p3d_recs = [
        Paired3DRecord(
            record_id=f"p3d_{i}",
            domain_group="natural_cath_s40" if i == 0 else "de_novo_zero_hit",
            sequence=r.sequence[:24],
            seq_len=24,
            seq_sha256=seq_sha256(r.sequence[:24]),
            three_di_seq="A" * 24,
            coords_key=f"k_{i}",
            source_kind="af3_single_seq_cath_s40",
        )
        for i, r in enumerate(seq_recs)
    ]
    coords_map = {"k_0": coords_a, "k_1": _make_helical_ncaco_coords(24, radius=3.4)}
    p3d_out = prosst_ev.evaluate_3d_panel(
        p3d_recs, coords_map, batch_size=2, n_mlm15_draws=2, n_loo_probes=4, n_mdm_strata=4
    )
    assert np.isfinite(p3d_out["overall"]["b_ext"]["mlm_15"]["b_ext_bits_per_res"])
    assert np.isfinite(p3d_out["overall"]["b_ext_vs_shuffled"]["mlm_15"]["b_ext_bits_per_res"])

    # 3. VenusREMOpenEvaluator AA20 simplex normalization & positive b_ext_homolog on exact homologs
    z_raw = torch.randn(10, 20)
    lp_hom = torch.as_tensor(compute_venusrem_homolog_profile_log_probs("ACDEFGHIKL", ["ACDEFGHIKL"] * 4))
    fused_lp = fuse_venusrem_aa20_logits(z_raw, lp_hom, alpha=0.8)
    probs_sum = torch.exp(fused_lp).sum(dim=-1)
    assert torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-5)

    vrem_ev = VenusREMOpenEvaluator(prosst_ev, model_id="venusrem", alpha=0.8)
    vrem_hom = vrem_ev.evaluate_homolog_records(
        seq_recs,
        [[r.sequence] * 4 for r in seq_recs],
        k_homologs=4,
        batch_size=2,
        n_mlm15_draws=2,
        n_loo_probes=4,
        n_mdm_strata=4,
    )
    assert vrem_hom["b_ext_vs_empty"]["mlm_15"]["b_ext_bits_per_res"] > 0.5
    assert vrem_hom["b_ext_vs_shuffled"]["mlm_15"]["b_ext_bits_per_res"] > 0.5


class _MiniFM4BioMoE(nn.Module):
    def __init__(self, *, has_mlm_head: bool, is_rag: bool) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            moe=True,
            num_experts=8,
            experts_per_token=2,
            position_embedding_type="rope_2d" if is_rag else "rope",
            hidden_size=24,
        )
        self.embeddings = nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(36, 24)
        self.embeddings.str_embeddings = nn.Embedding(64, 24)
        self.experts = nn.ModuleList([nn.Linear(24, 24, bias=False) for _ in range(8)])
        self.ln = nn.LayerNorm(24)
        self.output_embed = nn.Linear(24, 36, bias=False) if has_mlm_head else None
        self.last_position_ids_shape: tuple[int, ...] | None = None
        self.last_first_token_id: int | None = None
        self.last_final_token_id: int | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_str_embeds: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> Any:
        del attention_mask
        if position_ids is not None:
            self.last_position_ids_shape = tuple(position_ids.shape)
        self.last_first_token_id = int(input_ids[0, 0].item())
        self.last_final_token_id = int(input_ids[0, -1].item())
        h0 = self.embeddings.word_embeddings(input_ids)
        if inputs_str_embeds is not None:
            h0 = h0 + inputs_str_embeds
        h1 = h0 + 0.5 * (self.experts[0](h0) + self.experts[1](h0))
        h2 = self.ln(h1)
        hs = (h0, h1, h2) if output_hidden_states else None
        if self.output_embed is not None:
            return _SimpleMaskedLMOutput(logits=self.output_embed(h2), hidden_states=hs)
        return SimpleNamespace(last_hidden_state=h2, hidden_states=hs)


def test_aido_protein_offset0_moe_accounting_and_rag_fail_fast() -> None:
    torch.manual_seed(31)
    # 1. AIDO.Protein-16B MLM mode: offset=0 (no [CLS], trailing [SEP]=34) + 8-expert top-2 active accounting
    mlm_mod = _MiniFM4BioMoE(has_mlm_head=True, is_rag=False).eval()
    ev_mlm = AIDOProteinOpenEvaluator(
        model_id="aido-protein-16b", model=mlm_mod, vocab=AIDO_FM4BIO_VOCAB, has_mlm_head=True
    )
    assert ev_mlm.n_non_embedding_params_active < ev_mlm.n_non_embedding_params_total
    recs = _sample_audit_records()[:2]
    res = ev_mlm.evaluate_sequence_split(recs, batch_size=2, n_mlm15_draws=1, n_loo_probes=2, n_mdm_strata=2)
    assert np.isfinite(res["mlm_15"]["bits_per_res"])
    assert mlm_mod.last_final_token_id == 34  # [SEP]
    assert mlm_mod.last_first_token_id != 33  # Never prepends [CLS]!

    # 2. AIDO.Protein-RAG-16B encoder-only negative path + 2D-RoPE homolog representation probing
    rag_mod = _MiniFM4BioMoE(has_mlm_head=False, is_rag=True).eval()
    ev_rag = AIDOProteinOpenEvaluator(
        model_id="aido-protein-rag-16b", model=rag_mod, vocab=AIDO_FM4BIO_VOCAB, has_mlm_head=False
    )
    assert not ev_rag.supports_sequence_splits
    with pytest.raises(RuntimeError, match="output_embed.weight"):
        ev_rag.evaluate_sequence_split(recs)

    taps = extract_open_evaluator_hidden_taps(
        ev_rag, recs[0].sequence, homologs=[recs[1].sequence, recs[0].sequence]
    )
    assert rag_mod.last_position_ids_shape == (1, 2, (len(recs[0].sequence) + 1) * 3)
    assert taps["taps"]["final"].shape == (len(recs[0].sequence), 24)


def test_pure_pytorch_esmc_fallback_and_stager_guardrails(tmp_path: Path) -> None:
    torch.manual_seed(41)
    # 1. Raw SDK-layout ESMC loads cleanly via _PurePyTorchESMC fallback without transformers>=5 or esm SDK
    esmc_dir = tmp_path / "esmc-300m"
    esmc_dir.mkdir(parents=True)
    pure_esmc = _PurePyTorchESMC(
        vocab_size=64, d_model=32, n_heads=4, n_layers=2, intermediate_size=64, norm_bias=False
    ).eval()
    torch.save(pure_esmc.state_dict(), str(esmc_dir / "esmc_tiny.pth"))
    ev_esmc = load_open_audit_evaluator("esmc-300m", model_root=tmp_path, device="cpu")
    assert ev_esmc.metadata().get("esmc_backend") in ("pure_pytorch_sdpa", "hf_converted_from_sdk", "esm_sdk")
    res_e = ev_esmc.evaluate_sequence_split(
        _sample_audit_records()[:2], batch_size=2, n_mlm15_draws=1, n_loo_probes=2, n_mdm_strata=2
    )
    assert np.isfinite(res_e["mlm_15"]["bits_per_res"])

    # 2. Storage guardrail blocks small (<100 GiB) filesystems unless allow_small_fs=True
    small_stat = SimpleNamespace(f_frsize=4096, f_blocks=10 * (1024**3) // 4096, f_bavail=5 * (1024**3) // 4096)
    with patch("os.statvfs", return_value=small_stat):
        with pytest.raises(RuntimeError, match="Refusing to stage weights"):
            enforce_weights_storage_guardrails(tmp_path / "blocked_root", allow_small_fs=False)

    # 3. Safetensors binary header verifier catches truncated shards immediately
    bad_dir = tmp_path / "corrupt_e1"
    bad_dir.mkdir(parents=True)
    (bad_dir / "config.json").write_text('{"model_type": "e1"}', encoding="utf-8")
    good_st = tmp_path / "good.safetensors"
    save_file({"w": torch.randn(8, 8)}, str(good_st))
    raw_bytes = good_st.read_bytes()
    (bad_dir / "model.safetensors").write_bytes(raw_bytes[:-5])
    with pytest.raises(ValueError, match="safetensors payload size mismatch"):
        verify_staged_checkpoint_dir(bad_dir, resolve_open_sota_spec("profluent-e1-150m"))

    # 4. End-to-end --mode stage dry-run / mocked HTTP staging writes infra-clean inventory + .sha256
    stage_root = tmp_path / "staged_weights"
    inv_out = tmp_path / "open_sota_inventory.json"
    cfg_bytes = json.dumps(
        {
            "model_type": "e1",
            "vocab_size": 34,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
        }
    ).encode("utf-8")
    tiny_e1 = ProfluentE1ForMaskedLM(
        vocab_size=34, hidden_size=16, intermediate_size=32, num_hidden_layers=3, num_attention_heads=2
    ).eval()
    st_tmp = tmp_path / "e1_mock.safetensors"
    save_file(tiny_e1.state_dict(), str(st_tmp))
    st_bytes = st_tmp.read_bytes()
    st_sha = hashlib.sha256(st_bytes).hexdigest()
    tok_bytes = json.dumps({"model": {"vocab": {"<pad>": 0, "<bos>": 1, "<eos>": 2, "?": 5, "1": 6, "2": 7}}}).encode(
        "utf-8"
    )

    class _FakeResp:
        def __init__(self, data: bytes, status: int = 200) -> None:
            self._data = data
            self._pos = 0
            self.status = status

        def read(self, n: int = -1) -> bytes:
            if n < 0:
                out = self._data[self._pos :]
                self._pos = len(self._data)
                return out
            out = self._data[self._pos : self._pos + n]
            self._pos += len(out)
            return out

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:  # noqa: ARG001
        url = req.full_url
        if "/api/models/Profluent-Bio/E1-150m" in url:
            meta = {
                "siblings": [
                    {"rfilename": "config.json", "size": len(cfg_bytes), "lfs": None},
                    {
                        "rfilename": "model.safetensors",
                        "size": len(st_bytes),
                        "lfs": {"sha256": st_sha, "size": len(st_bytes)},
                    },
                ]
            }
            return _FakeResp(json.dumps(meta).encode("utf-8"))
        if url.endswith("/config.json"):
            return _FakeResp(cfg_bytes)
        if url.endswith("/model.safetensors"):
            return _FakeResp(st_bytes)
        if url.endswith("/tokenizer.json"):
            return _FakeResp(tok_bytes)
        raise AssertionError(f"Unexpected URL in mocked stage test: {url}")

    import urllib.request

    with (
        patch("urllib.request.urlopen", side_effect=_fake_urlopen),
        patch.dict(OPEN_SOTA_2026_SPECS, {"profluent-e1-150m": resolve_open_sota_spec("profluent-e1-150m")}),
    ):
        rc = stage_eval_cli_main(
            [
                "--mode",
                "stage",
                "--weights-root",
                str(stage_root),
                "--models",
                "profluent-e1-150m",
                "--inventory-out",
                str(inv_out),
                "--allow-small-fs",
                "--fail-fast",
                "--strict-all",
            ]
        )
    assert rc == 0
    assert inv_out.is_file()
    assert inv_out.with_name("open_sota_inventory.json.sha256").is_file()
    inv_doc = json.loads(inv_out.read_text(encoding="utf-8"))
    assert_no_forbidden_infra_strings(inv_doc)
    assert inv_doc["models"]["profluent-e1-150m"]["status"] == "staged_verified"
    assert inv_doc["models"]["profluent-e1-150m"]["primary_weight_sha256"] == st_sha


def test_stage_and_eval_cli_3track_7pillar_stage2_bundle(tmp_path: Path) -> None:
    import gzip
    from src.capability.supply_demand.corpus import AnnotatedSequence, BUNDLE_SCHEMA, save_packed_split_npz

    torch.manual_seed(53)
    # 1. Stage tiny Profluent E1 checkpoint under weights_root/profluent-e1-150m
    weights_root = tmp_path / "weights"
    e1_dir = weights_root / "profluent-e1-150m"
    e1_dir.mkdir(parents=True)
    cfg = {
        "model_type": "e1",
        "vocab_size": 34,
        "hidden_size": 24,
        "intermediate_size": 48,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
    }
    (e1_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(ProfluentE1ForMaskedLM.from_config_dict(cfg).eval().state_dict(), str(e1_dir / "model.safetensors"))

    # 2. Build a minimal Stage2Bundle with splits + unseen_fold_contacts + megascale_ddg
    b_dir = tmp_path / "mini_stage2_bundle"
    (b_dir / "splits").mkdir(parents=True)
    (b_dir / "benchmarks").mkdir(parents=True)
    (b_dir / "bundle_manifest.json").write_text(
        json.dumps({"schema": BUNDLE_SCHEMA, "arms": {"M500": {"m_families": 500}}}),
        encoding="utf-8",
    )

    def _mk_seqs(tag: str, cath_h: str) -> list[AnnotatedSequence]:
        base = [
            "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN",
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEV",
            "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQ",
        ]
        return [
            AnnotatedSequence(seq_id=f"{tag}_{i}", sequence=s, cath_h=cath_h, cath_t=".".join(cath_h.split(".")[:3]))
            for i, s in enumerate(base)
        ]

    save_packed_split_npz(b_dir / "splits" / "train_M500.npz", _mk_seqs("tr", "1.10.10.10"))
    save_packed_split_npz(b_dir / "splits" / "eval_train_sub_M500.npz", _mk_seqs("trs", "1.10.10.10"))
    save_packed_split_npz(b_dir / "splits" / "eval_unseen_homolog_M500.npz", _mk_seqs("hom", "1.10.10.10"))
    save_packed_split_npz(b_dir / "splits" / "eval_unseen_fold.npz", _mk_seqs("uf", "2.40.50.10"))

    # 4 unseen-fold 3D contact/burial domains (L=36 so |i-j|>=24 has valid pairs)
    dom_meta = []
    npz_payload: dict[str, np.ndarray] = {}
    for d_i in range(4):
        did = f"d{d_i}"
        seq36 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS"
        cb = _make_helical_ncaco_coords(36, radius=2.2 + 0.2 * d_i)[:, 1, :]
        # Fold residue 30 close to residue 2 so |i-j| >= 24 has positive contacts (<8A) and non-contacts (>=8A)
        cb[30] = cb[2] + np.array([4.5, 0.0, 0.0], dtype=np.float32)
        dom_meta.append({"domain_id": did, "sequence": seq36, "cath_h": "1.10.10.10"})
        npz_payload[f"cb_{did}"] = cb
        npz_payload[f"mask_{did}"] = np.ones(36, dtype=np.bool_)
    (b_dir / "benchmarks" / "unseen_fold_contacts_meta.json").write_text(
        json.dumps({"domains": dom_meta}), encoding="utf-8"
    )
    np.savez_compressed(b_dir / "benchmarks" / "unseen_fold_contacts.npz", **npz_payload)

    ms_payload = {
        "targets": [
            {
                "wt_sequence": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN",
                "category": "unseen_fold",
                "cath_h": "1.10.10.10",
                "mutations": [
                    {"pos": 1, "mut_aa": "W", "ddg": 1.2},
                    {"pos": 3, "mut_aa": "A", "ddg": -0.5},
                    {"pos": 5, "mut_aa": "G", "ddg": 2.1},
                    {"pos": 8, "mut_aa": "V", "ddg": 0.4},
                ],
            }
        ]
    }
    with gzip.open(b_dir / "benchmarks" / "megascale_ddg.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(ms_payload, gz)

    out_json = tmp_path / "arena_eval_out.json"
    rc = stage_eval_cli_main(
        [
            "--mode",
            "eval",
            "--weights-root",
            str(weights_root),
            "--models",
            "profluent-e1-150m",
            "--stage2-bundle",
            str(b_dir),
            "--output-json",
            str(out_json),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--n-mlm15-draws",
            "1",
            "--n-loo-probes",
            "2",
            "--n-mdm-strata",
            "2",
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert_no_forbidden_infra_strings(rep)
    m_rep = rep["models"]["profluent-e1-150m"]
    assert set(m_rep["evaluated_modes"]) == {"pure_seq", "homolog_cond"}
    pure_tr = m_rep["tracks"]["pure_seq"]
    assert np.isfinite(pure_tr["H_unseen_fold_cal"])
    assert np.isfinite(pure_tr["H_unseen_fold_mdm_cal"])
    assert np.isfinite(pure_tr["ddg_unseen_spearman"])
    assert np.isfinite(pure_tr["lr_contact_auroc"])
    assert np.isfinite(pure_tr["peak_burial_r2"])
    hom_tr = m_rep["tracks"]["homolog_cond"]
    assert np.isfinite(hom_tr["b_ext_homolog_cal"])


def test_prosst_relative_position_negative_max_position_embeddings_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Official HF ProSST-2048 config sets max_position_embeddings=-1 with max_relative_positions=1024."""
    from transformers import AutoModelForMaskedLM

    from src.capability.open_model_audit import evaluators as ev_mod

    ckpt_dir = tmp_path / "prosst-2048"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "position_embedding_type": "relative",
                "max_position_embeddings": -1,
                "max_relative_positions": 1024,
                "ss_vocab_size": 25,
            }
        ),
        encoding="utf-8",
    )

    class _DummyProSST(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor, ss_input_ids: torch.Tensor | None = None, **kwargs: object):
            b, t = input_ids.shape
            logits = torch.zeros((b, t, 25), dtype=torch.float32, device=input_ids.device)
            hs = tuple(torch.zeros((b, t, 16), dtype=torch.float32, device=input_ids.device) for _ in range(5))
            return type("Out", (), {"logits": logits, "hidden_states": hs})()

    monkeypatch.setattr(AutoModelForMaskedLM, "from_pretrained", lambda *a, **kw: _DummyProSST())
    out = ev_mod._load_prosst_evaluator("prosst-foldseek", ckpt_dir, device="cpu", dtype="float32")
    assert out.max_residues == 1022
    res = out.evaluate_sequence_split(
        _sample_audit_records(),
        batch_size=2,
        n_mlm15_draws=1,
        n_loo_probes=2,
        n_mdm_strata=2,
    )
    assert np.isfinite(res["mlm_15"]["bits_per_res"])


def test_dplm2_hidden_taps_and_mutations_without_adapter_pad_id() -> None:
    """Verify DPLM2OpenEvaluator hidden taps & mutation scoring work without DPLM2Adapter.pad_id."""
    from transformers import EsmConfig

    from src.capability.open_model_audit.evaluators import DPLM2OpenEvaluator
    from src.capability.unified.dplm2_adapter import (
        AA_CLS_ID,
        AA_EOS_ID,
        AA_MASK_ID,
        DPLM2_AA20_IDS,
        EsmForDPLM2,
        PAD_ID,
        STRUCT_CLS_ID,
        STRUCT_EOS_ID,
        STRUCT_MASK_ID,
        STRUCT_VOCAB_OFFSET,
        DPLM2Spec,
    )

    torch.manual_seed(101)
    cfg = EsmConfig(
        vocab_size=8230,
        hidden_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=48,
        pad_token_id=PAD_ID,
        position_embedding_type="rotary",
    )
    dplm2_net = EsmForDPLM2(cfg).eval()

    class _MiniDPLM2Adapter:
        """Matches real DPLM2Adapter attributes (intentionally NO `.pad_id` attribute!)."""

        def __init__(self, mode: str, *, include_forward_paired: bool = True) -> None:
            self.arm = "dplm2-650m"
            self.mode = mode
            self.device = "cpu"
            self.dtype = "float32"
            self.spec = DPLM2Spec("dplm2-650m", "dplm2-650m", False, 4, 24, "float32")
            self.model = dplm2_net
            self.aa20_ids = list(DPLM2_AA20_IDS)
            self.aa20_ids_t = torch.as_tensor(self.aa20_ids, dtype=torch.long)
            self.mask_id = AA_MASK_ID
            self.max_residues = 1022
            if include_forward_paired:
                self._forward_paired = self._impl_forward_paired  # type: ignore[assignment]

        def _resolve_struct_ids(self, length: int, *, coords: np.ndarray | None = None, **_kw: Any) -> tuple[list[int], bool]:
            if self.mode == "seq_only" or coords is None:
                return [STRUCT_MASK_ID] * length, True
            codes = [STRUCT_VOCAB_OFFSET + ((i * 7 + int(abs(coords[i, 1, 0]) * 10)) % 64) for i in range(length)]
            return codes, False

        def _build_paired_ids(
            self,
            aa_ids_list: list[list[int]],
            struct_ids_list: list[list[int]],
        ) -> tuple[torch.Tensor, int]:
            max_len = max(len(a) for a in aa_ids_list)
            half = max_len + 2
            out = torch.full((len(aa_ids_list), 2 * half), PAD_ID, dtype=torch.long)
            for i, (a_ids, s_ids) in enumerate(zip(aa_ids_list, struct_ids_list)):
                L = len(a_ids)
                out[i, 0] = STRUCT_CLS_ID
                out[i, 1 : 1 + L] = torch.as_tensor(s_ids, dtype=torch.long)
                out[i, 1 + L] = STRUCT_EOS_ID
                out[i, half] = AA_CLS_ID
                out[i, half + 1 : half + 1 + L] = torch.as_tensor(a_ids, dtype=torch.long)
                out[i, half + 1 + L] = AA_EOS_ID
            return out, half

        def _impl_forward_paired(
            self,
            input_ids: torch.Tensor,
            *,
            single_modality: bool = False,
            output_hidden_states: bool = False,
        ) -> dict[str, Any]:
            half = input_ids.shape[1] // 2
            input_mask = input_ids.ne(PAD_ID)
            mtype = ((input_ids < 33) & input_mask).int()
            mtype[~input_mask] = 2
            attn_bias = self.model.esm._make_extended_attention_mask(input_mask, input_ids.shape).repeat(
                1, self.model.config.num_attention_heads, input_ids.shape[1], 1
            )
            if single_modality:
                sb, ab = attn_bias.chunk(2, dim=-2)
                sb = sb.clone()
                ab = ab.clone()
                sb[:, :, :, half:] = float("-inf")
                ab[:, :, :, :half] = float("-inf")
                attn_bias = torch.cat([sb, ab], dim=-2)
            embeds = self.model.esm.embeddings(input_ids, attention_mask=input_mask)
            return self.model(
                input_ids=input_ids,
                inputs_embeds=embeds,
                attention_mask=attn_bias,
                type_ids=mtype,
                output_hidden_states=output_hidden_states,
            )

        def _extract_aa_logits(self, out: dict[str, Any], half: int) -> torch.Tensor:
            return out["logits"][:, half:, :]

    ad_seq = _MiniDPLM2Adapter("seq_only", include_forward_paired=True)
    ad_struct = _MiniDPLM2Adapter("struct_conditioned", include_forward_paired=True)
    assert not hasattr(ad_seq, "pad_id")
    ev = DPLM2OpenEvaluator(ad_seq, ad_struct)

    seq = "ACDEFGHIKLMNPQRSTVWY"
    coords = _make_helical_ncaco_coords(len(seq))
    taps_pure = extract_open_evaluator_hidden_taps(ev, seq)
    taps_3d = extract_open_evaluator_hidden_taps(ev, seq, coords=coords)
    assert taps_pure["seq_len"] == len(seq)
    for k in ("stem", "mid1", "mid2", "final"):
        assert taps_pure["taps"][k].shape == (len(seq), 24)
        assert taps_3d["taps"][k].shape == (len(seq), 24)
    assert not torch.allclose(taps_pure["taps"]["final"], taps_3d["taps"]["final"])

    # Also verify esm_core fallback branch when `_forward_paired` is absent and `pad_id` is absent
    ad_fallback = _MiniDPLM2Adapter("seq_only", include_forward_paired=False)
    assert not hasattr(ad_fallback, "pad_id")
    taps_fb = extract_open_evaluator_hidden_taps(DPLM2OpenEvaluator(ad_fallback, None), seq)
    assert taps_fb["taps"]["final"].shape == (len(seq), 24)

    ddg = score_open_evaluator_mutations_log_odds(ev, seq, [(0, "A", "W"), (4, "F", "G")], coords=coords)
    assert len(ddg) == 2 and all(np.isfinite(ddg))


def test_saprot_open_evaluator_taps_and_mutations_pure_seq_and_3d_cond() -> None:
    """Verify SaProtOpenEvaluator hidden taps & mutation log-odds across pure_seq (#) and 3d_cond (3Di)."""
    from transformers import EsmConfig, EsmForMaskedLM

    from src.capability.general_plm.adapters import SaProtAdapter
    from src.capability.general_plm.registry import GENERAL_PLM_REGISTRY, GeneralPLMSpec
    from src.capability.open_model_audit.evaluators import SaProtOpenEvaluator

    torch.manual_seed(109)
    foldseek_3di_chars = "acdefghiklmnpqrstvwy"
    vocab: dict[str, int] = {"<cls>": 0, "<pad>": 1, "<eos>": 2, "<unk>": 3, "<mask>": 4}
    nxt = 5
    for aa in "ACDEFGHIKLMNPQRSTVWY":
        vocab[f"{aa}#"] = nxt
        nxt += 1
        for sc in foldseek_3di_chars:
            vocab[f"{aa}{sc}"] = nxt
            nxt += 1
    for sc in foldseek_3di_chars:
        vocab[f"#{sc}"] = nxt
        nxt += 1

    class _MiniSaProtTokenizer:
        pad_token_id = 1
        mask_token_id = 4

        def get_vocab(self) -> dict[str, int]:
            return dict(vocab)

        def __call__(self, combined: str) -> dict[str, list[int]]:
            toks = [0]
            for i in range(0, len(combined), 2):
                toks.append(vocab[combined[i : i + 2]])
            toks.append(2)
            return {"input_ids": toks}

    cfg = EsmConfig(
        vocab_size=nxt,
        hidden_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=48,
        pad_token_id=1,
        mask_token_id=4,
    )
    sp_model = EsmForMaskedLM(cfg).eval()
    seq = "ACDEFGHIKLMNPQRSTVWY"
    s3 = "acdefghiklmnpqrstvwy"

    for arm_name in ("saprot-650m", "saprot-1.3b"):
        spec = GENERAL_PLM_REGISTRY.get(arm_name) or GeneralPLMSpec(
            arm=arm_name,
            family="saprot",
            paradigm="structure_aware_mlm",
            loader_kind="saprot_mlm",
            candidate_dirs=(arm_name,),
            hf_repo=arm_name,
            max_residues=1024,
        )
        ad = SaProtAdapter(
            spec=spec,
            checkpoint_dir=Path("/tmp") / arm_name,
            device="cpu",
            dtype="float32",
            model=sp_model,
            tokenizer=_MiniSaProtTokenizer(),
            saprot_mode="foldseek_3di",
        )
        ev = SaProtOpenEvaluator(ad)
        taps_pure = extract_open_evaluator_hidden_taps(ev, seq, three_di_seq=None)
        taps_3d = extract_open_evaluator_hidden_taps(ev, seq, three_di_seq=s3)
        assert taps_pure["seq_len"] == len(seq)
        assert taps_pure["taps"]["final"].shape == (len(seq), 24)
        assert taps_3d["taps"]["final"].shape == (len(seq), 24)
        assert not torch.allclose(taps_pure["taps"]["final"], taps_3d["taps"]["final"])

        muts = [(0, "A", "W"), (5, "G", "V"), (10, "M", "L")]
        scores_pure = score_open_evaluator_mutations_log_odds(ev, seq, muts, three_di_seq=None, batch_size=2)
        scores_3d = score_open_evaluator_mutations_log_odds(ev, seq, muts, three_di_seq=s3, batch_size=2)
        assert len(scores_pure) == 3 and all(np.isfinite(scores_pure))
        assert len(scores_3d) == 3 and all(np.isfinite(scores_3d))
        assert not np.allclose(scores_pure, scores_3d)


def test_venusplm_tensor_hidden_states_3d_and_4d_in_masked_lm_and_aido() -> None:
    """Verify Tensor out.hidden_states (3D single-layer & 4D stacked) never triggers Tensor.__bool__."""
    from src.capability.open_model_audit.evaluators import MaskedLMOpenEvaluator

    torch.manual_seed(127)
    aa20_ids = list(range(4, 24))

    class _TensorHiddenVenusModel(nn.Module):
        def __init__(self, *, stacked_4d: bool) -> None:
            super().__init__()
            self.stacked_4d = stacked_4d
            self.emb = nn.Embedding(32, 20)
            self.blocks = nn.ModuleList([nn.Linear(20, 20) for _ in range(4)])
            self.head = nn.Linear(20, 32)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_hidden_states: bool = False,
        ) -> Any:
            del attention_mask
            h = self.emb(input_ids)
            states = [h]
            for blk in self.blocks:
                h = torch.tanh(blk(h))
                states.append(h)
            hs_tensor = (torch.stack(states, dim=0) if self.stacked_4d else h) if output_hidden_states else None
            return SimpleNamespace(logits=self.head(h), hidden_states=hs_tensor)

    seq = "ACDEFGHIKLMNPQRSTV"
    for stacked in (False, True):
        ev = MaskedLMOpenEvaluator(
            model_id="venusplm-300m",
            model=_TensorHiddenVenusModel(stacked_4d=stacked).eval(),
            aa20_ids=aa20_ids,
            mask_id=25,
            pad_id=0,
            cls_id=1,
            eos_id=2,
            device="cpu",
            dtype="float32",
        )
        taps = extract_open_evaluator_hidden_taps(ev, seq)
        assert taps["seq_len"] == len(seq)
        for nm in ("stem", "mid1", "mid2", "final"):
            assert taps["taps"][nm].shape == (len(seq), 20)
        if stacked:
            assert not torch.allclose(taps["taps"]["stem"], taps["taps"]["final"])

    # Also verify AIDOProteinOpenEvaluator.extract_representations with Tensor hidden_states
    class _TensorHiddenAIDOModel(_MiniFM4BioMoE):
        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
            out = super().forward(input_ids, **kwargs)
            if getattr(out, "hidden_states", None) is not None:
                out.hidden_states = torch.stack(list(out.hidden_states), dim=0)
            return out

    ev_aido = AIDOProteinOpenEvaluator(
        model_id="aido-protein-16b",
        model=_TensorHiddenAIDOModel(has_mlm_head=True, is_rag=False).eval(),
        vocab=AIDO_FM4BIO_VOCAB,
        has_mlm_head=True,
    )
    aido_taps = extract_open_evaluator_hidden_taps(ev_aido, seq)
    assert aido_taps["taps"]["final"].shape == (len(seq), 24)


def test_aido_sdpa_bias_dtype_safety_and_rag_sibling_dynamic_module_loading(tmp_path: Path) -> None:
    """Verify AIDO SDPA padded/unpadded bias dtype alignment + offline sibling code_dir loading for RAG-16B."""
    from transformers import PreTrainedModel, PretrainedConfig

    torch.manual_seed(139)

    # 1. Reproduce modeling_fm4bio.py:364 PreTrainedModel.get_extended_attention_mask + F.scaled_dot_product_attention
    #    with mixed parameter dtypes (float32 norm first + bfloat16 QKV projections) AND under active autocast!
    class _FM4BioSDPAConfig(PretrainedConfig):
        model_type = "fm4bio"

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.hidden_size = 24
            self.num_experts = 4
            self.experts_per_token = 2
            self.moe = True
            self.is_decoder = False

    class _FM4BioSDPAModel(PreTrainedModel):
        config_class = _FM4BioSDPAConfig

        def __init__(self, config: _FM4BioSDPAConfig) -> None:
            super().__init__(config)
            # Deliberately put a float32 parameter FIRST while QKV projections are bfloat16
            self.first_norm_fp32 = nn.LayerNorm(24, dtype=torch.float32)
            self.word_embeddings = nn.Embedding(36, 24, dtype=torch.bfloat16)
            self.q_proj = nn.Linear(24, 24, bias=False, dtype=torch.bfloat16)
            self.k_proj = nn.Linear(24, 24, bias=False, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(24, 24, bias=False, dtype=torch.bfloat16)
            self.output_embed = nn.Linear(24, 36, bias=False, dtype=torch.bfloat16)
            self.seen_attn_masks: list[torch.Tensor | None] = []

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_hidden_states: bool = False,
        ) -> Any:
            self.seen_attn_masks.append(attention_mask)
            ext_mask = (
                self.get_extended_attention_mask(attention_mask, input_ids.shape)
                if attention_mask is not None
                else None
            )
            x = self.first_norm_fp32(self.word_embeddings(input_ids))
            bsz, seqlen, _ = x.shape
            q = self.q_proj(x).view(bsz, seqlen, 4, 6).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seqlen, 4, 6).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seqlen, 4, 6).transpose(1, 2)
            attn_out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=ext_mask)
            h = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, 24)
            return _SimpleMaskedLMOutput(
                logits=self.output_embed(h),
                hidden_states=(x, h) if output_hidden_states else None,
            )

    sdpa_mod = _FM4BioSDPAModel(_FM4BioSDPAConfig()).eval()
    ev_sdpa = AIDOProteinOpenEvaluator(
        model_id="aido-protein-16b",
        model=sdpa_mod,
        vocab=AIDO_FM4BIO_VOCAB,
        has_mlm_head=True,
        device="cpu",
        dtype="bfloat16",
    )
    # Mixed lengths (20 vs 34) force padded attention_mask in batch_size=2, while single-seq calls are unpadded (None)!
    var_recs = [
        AuditSequenceRecord(
            record_id="short_0",
            split="unseen_fold",
            sub_stratum="s",
            sequence="ACDEFGHIKLMNPQRSTVWY",
            seq_len=20,
            seq_sha256=seq_sha256("ACDEFGHIKLMNPQRSTVWY"),
            cath_h="1.10.10.10",
            cath_t="1.10.10",
        ),
        AuditSequenceRecord(
            record_id="long_1",
            split="unseen_fold",
            sub_stratum="s",
            sequence="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQL",
            seq_len=34,
            seq_sha256=seq_sha256("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQL"),
            cath_h="1.10.10.10",
            cath_t="1.10.10",
        ),
    ]
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        res_var = ev_sdpa.evaluate_sequence_split(
            var_recs, batch_size=2, n_mlm15_draws=1, n_loo_probes=2, n_mdm_strata=2
        )
        taps_var = extract_open_evaluator_hidden_taps(ev_sdpa, var_recs[0].sequence)
    assert np.isfinite(res_var["mlm_15"]["bits_per_res"])
    assert taps_var["taps"]["final"].shape == (20, 24)
    assert any(m is None for m in sdpa_mod.seen_attn_masks)  # unpadded calls pass attention_mask=None
    assert any(m is not None for m in sdpa_mod.seen_attn_masks)  # padded batch passes 2D mask cleanly

    # 2. Offline sibling dynamic-module resolution for `aido-protein-rag-16b` (no `.py` files in RAG dir!)
    aido_mlm_dir = tmp_path / "aido-protein-16b"
    aido_rag_dir = tmp_path / "aido-protein-rag-16b"
    aido_mlm_dir.mkdir(parents=True)
    aido_rag_dir.mkdir(parents=True)

    (aido_mlm_dir / "configuration_fm4bio.py").write_text(
        "from transformers import PretrainedConfig\n"
        "class FM4BioConfig(PretrainedConfig):\n"
        "    model_type = 'fm4bio'\n"
        "    def __init__(self, vocab_size=36, hidden_size=24, num_experts=4, experts_per_token=2,\n"
        "                 moe=True, position_embedding_type='rope', **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.vocab_size = vocab_size\n"
        "        self.hidden_size = hidden_size\n"
        "        self.num_experts = num_experts\n"
        "        self.experts_per_token = experts_per_token\n"
        "        self.moe = moe\n"
        "        self.position_embedding_type = position_embedding_type\n",
        encoding="utf-8",
    )
    (aido_mlm_dir / "modeling_fm4bio.py").write_text(
        "from types import SimpleNamespace\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "from transformers import PreTrainedModel\n"
        "from .configuration_fm4bio import FM4BioConfig\n"
        "class FM4BioModel(PreTrainedModel):\n"
        "    config_class = FM4BioConfig\n"
        "    def __init__(self, config):\n"
        "        super().__init__(config)\n"
        "        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)\n"
        "        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)\n"
        "    def forward(self, input_ids, attention_mask=None, position_ids=None, output_hidden_states=False, **kw):\n"
        "        h0 = self.word_embeddings(input_ids)\n"
        "        h1 = torch.tanh(self.proj(h0))\n"
        "        return SimpleNamespace(last_hidden_state=h1, hidden_states=(h0, h1) if output_hidden_states else None)\n"
        "class FM4BioForMaskedLM(FM4BioModel):\n"
        "    def __init__(self, config):\n"
        "        super().__init__(config)\n"
        "        self.output_embed = nn.Linear(config.hidden_size, config.vocab_size, bias=False)\n"
        "    def forward(self, input_ids, attention_mask=None, position_ids=None, output_hidden_states=False, **kw):\n"
        "        base = super().forward(input_ids, attention_mask=attention_mask, position_ids=position_ids,\n"
        "                               output_hidden_states=output_hidden_states, **kw)\n"
        "        return SimpleNamespace(logits=self.output_embed(base.last_hidden_state),\n"
        "                               hidden_states=base.hidden_states)\n",
        encoding="utf-8",
    )

    rag_cfg = {
        "model_type": "fm4bio",
        "architectures": ["FM4BioModel"],
        "vocab_size": 36,
        "hidden_size": 24,
        "num_experts": 4,
        "experts_per_token": 2,
        "moe": True,
        "position_embedding_type": "rope_2d",
    }
    (aido_rag_dir / "config.json").write_text(json.dumps(rag_cfg), encoding="utf-8")
    save_file(
        {
            "word_embeddings.weight": torch.randn(36, 24),
            "proj.weight": torch.randn(24, 24),
        },
        str(aido_rag_dir / "model.safetensors"),
    )
    rag_files_before = sorted(p.name for p in aido_rag_dir.iterdir())
    assert rag_files_before == ["config.json", "model.safetensors"]

    ev_rag_loaded = load_open_audit_evaluator(
        str(aido_rag_dir), model_root=tmp_path, device="cpu", dtype="float32"
    )
    assert isinstance(ev_rag_loaded, AIDOProteinOpenEvaluator)
    assert not ev_rag_loaded.has_mlm_head
    rag_taps = extract_open_evaluator_hidden_taps(
        ev_rag_loaded, "ACDEFGHIKLMNPQRSTVWY", homologs=["MKTAYIAKQRQISFVKSHFS"]
    )
    assert rag_taps["taps"]["final"].shape == (20, 24)
    # Confirm immutable RAG weight directory was NEVER modified
    assert sorted(p.name for p in aido_rag_dir.iterdir()) == rag_files_before



