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
    ev = ev_mod._load_prosst_evaluator("prosst-foldseek", ckpt_dir, device="cpu", dtype="float32")
    assert ev.max_residues == 1022
    res = ev.evaluate_sequence_split(
        _sample_audit_records(),
        batch_size=2,
        n_mlm15_draws=1,
        n_loo_probes=2,
        n_mdm_strata=2,
    )
    assert np.isfinite(res["mlm_15"]["bits_per_res"])


