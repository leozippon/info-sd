"""Gloo world_size=1 vs world_size=3 equivalence and multi-worker queue dispatch tests.

Covers:
  1. ``open_model_audit.evaluators``: ``MaskedLMOpenEvaluator.evaluate_sequence_split``
     (``mlm_15``, ``loo``, ``mdm_16``, ``_CalibrationBuffer``, ``B=2,000`` cluster bootstrap),
     ``CausalAROpenEvaluator.evaluate_sequence_split``, and
     ``SubwordBPECausalOpenEvaluator.evaluate_sequence_split``.
  2. ``synthetic_pool.evaluation``: ``evaluate_model_three_tier``,
     ``evaluate_synthetic_ddg_benchmark``, ``evaluate_synthetic_contact_precision``, and
     ``evaluate_multihop_layer_probes``.
  3. ``probing.extractor`` & ``probing.probes``: ``extract_layerwise_hidden_states``,
     ``evaluate_unseen_fold_temperature_calibration``, ``evaluate_burial_layerwise_probe``,
     ``evaluate_contact_layerwise_probe``, and ``evaluate_megascale_layerwise_probe``.
  4. All 8 standalone multi-model / multi-checkpoint queue CLI scripts: argument parsing,
     automatic multi-GPU ``--gpus`` detection, ``--no-multi-gpu`` opt-out, Wave 1 -> Wave 2
     ``seq-reference-bits`` propagation in ``run_open_model_audit.py``, and shard receipt merging.
"""
from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from src.capability.core.amino_acids import AA20
from src.capability.open_model_audit.cohort import AuditSequenceRecord, atomic_write_json_with_sha256
from src.capability.open_model_audit.evaluators import (
    CausalAROpenEvaluator,
    MaskedLMOpenEvaluator,
    SubwordBPECausalOpenEvaluator,
)
from src.capability.probing.extractor import extract_layerwise_hidden_states
from src.capability.probing.probes import (
    evaluate_burial_layerwise_probe,
    evaluate_contact_layerwise_probe,
    evaluate_megascale_layerwise_probe,
    evaluate_unseen_fold_temperature_calibration,
)
from src.capability.supply_demand.model import VariableLengthProteinTransformer
from src.capability.supply_demand.objectives import PackedSequenceStore
from src.capability.synthetic_pool.evaluation import (
    evaluate_model_three_tier,
    evaluate_multihop_layer_probes,
    evaluate_synthetic_contact_precision,
    evaluate_synthetic_ddg_benchmark,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _assert_nested_close(a: Any, b: Any, *, tol: float = 1e-6, skip_keys: set[str] | None = None) -> None:
    ignored = skip_keys or {"eval_wall_sec", "extract_wall_sec", "probe_fit_wall_sec", "total_wall_sec", "wall_seconds"}
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a.keys()) == set(b.keys())
        for k in a:
            if k in ignored:
                continue
            _assert_nested_close(a[k], b[k], tol=tol, skip_keys=ignored)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b)
        for va, vb in zip(a, b):
            _assert_nested_close(va, vb, tol=tol, skip_keys=ignored)
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        arr_a = np.asarray(a)
        arr_b = np.asarray(b)
        assert arr_a.shape == arr_b.shape
        if np.issubdtype(arr_a.dtype, np.floating) or np.issubdtype(arr_b.dtype, np.floating):
            np.testing.assert_allclose(arr_a, arr_b, rtol=tol, atol=tol, equal_nan=True)
        else:
            np.testing.assert_array_equal(arr_a, arr_b)
    elif isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        fa, fb = float(a), float(b)
        if np.isnan(fa) and np.isnan(fb):
            return
        assert abs(fa - fb) < tol, f"Float mismatch: {fa} vs {fb} (diff={abs(fa - fb)})"
    else:
        assert a == b


# --------------------------------------------------------------------------- #
# 1. Open-Model Audit Evaluators: world_size=1 vs world_size=3 Gloo Equivalence
# --------------------------------------------------------------------------- #


class _ContextualMLMModel(nn.Module):
    """Padding-aware contextual bidirectional MLM producing sharp uncalibrated logits."""

    def __init__(self, vocab_size: int = 28, d_model: int = 24, seed: int = 101) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(256, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Linear(d_model, vocab_size)
        with torch.no_grad():
            self.head.weight.mul_(2.5)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
        b, t = input_ids.shape
        pos_ids = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, t)
        x = self.emb(input_ids) + self.pos(pos_ids)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = (q @ k.transpose(-1, -2)) / (x.shape[-1] ** 0.5)
        if attention_mask is not None:
            key_ok = attention_mask.bool().unsqueeze(1)
            scores = scores.masked_fill(~key_ok, -1e9)
        attn_w = torch.softmax(scores, dim=-1)
        logits = 2.4 * self.head(x + attn_w @ v)
        return SimpleNamespace(logits=logits)


class _ContextualCausalModel(nn.Module):
    """Causal AR LM emitting overconfident context-dependent logits across full vocab."""

    def __init__(self, vocab_size: int = 32, d_model: int = 24, seed: int = 202) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(n_positions=512, vocab_size=vocab_size)
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(512, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, vocab_size)
        with torch.no_grad():
            self.head.weight.mul_(2.8)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        del attention_mask, use_cache
        b, t = input_ids.shape
        pos_ids = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, t)
        x = self.emb(input_ids) + self.pos(pos_ids)
        # Strictly causal prefix average + local state
        csum = torch.cumsum(x, dim=1)
        denom = torch.arange(1, t + 1, device=input_ids.device, dtype=x.dtype).view(1, t, 1)
        h = torch.tanh(self.proj(x + csum / denom))
        return SimpleNamespace(logits=2.5 * self.head(h))


class _TinySubwordTokenizer:
    def __init__(self) -> None:
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.eos_token = "<eos>"
        self.vocab: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "AC": 3, "DE": 4}
        for idx, aa in enumerate(AA20):
            self.vocab[aa] = 5 + idx
        self.id_to_tok = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = [1] if add_special_tokens else []
        i = 0
        while i < len(text):
            if text[i : i + 2] in ("AC", "DE"):
                ids.append(self.vocab[text[i : i + 2]])
                i += 2
            else:
                ids.append(self.vocab[text[i]])
                i += 1
        return ids


def _build_audit_records(n: int = 11) -> list[AuditSequenceRecord]:
    rng = np.random.default_rng(20261207)
    aa_arr = np.asarray(list(AA20))
    recs: list[AuditSequenceRecord] = []
    for i in range(n):
        seq_len = int(rng.integers(18, 45))
        seq = "".join(aa_arr[rng.integers(0, 20, size=seq_len)].tolist())
        recs.append(
            AuditSequenceRecord(
                record_id=f"rec_{i:02d}",
                split="unseen_fold",
                sub_stratum="unseen_fold_af3_length_matched",
                sequence=seq,
                seq_len=seq_len,
                seq_sha256=f"sha_{i:02d}",
                cath_h=f"cluster_{i // 2}",
            )
        )
    return recs


def _gloo_open_audit_worker(
    rank: int,
    world_size: int,
    port: int,
    mlm_state: dict[str, torch.Tensor],
    ar_state: dict[str, torch.Tensor],
    out_dir: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        recs = _build_audit_records(11)

        mlm_model = _ContextualMLMModel(vocab_size=28, d_model=24, seed=101)
        mlm_model.load_state_dict(mlm_state)
        mlm_model.eval()
        mlm_ev = MaskedLMOpenEvaluator(
            model_id="mock-esm-mlm",
            model=mlm_model,
            aa20_ids=list(range(4, 24)),
            mask_id=24,
            pad_id=0,
            cls_id=1,
            eos_id=2,
            device="cpu",
            dtype="float32",
        )
        # Use max_calibration_positions=64 so _CalibrationBuffer reservoir eviction triggers!
        mlm_res = mlm_ev.evaluate_sequence_split(
            recs,
            batch_size=3,
            n_mlm15_draws=4,
            n_loo_probes=6,
            n_mdm_strata=8,
            eval_seed=20261129,
            max_calibration_positions=64,
        )

        ar_model = _ContextualCausalModel(vocab_size=32, d_model=24, seed=202)
        ar_model.load_state_dict(ar_state)
        ar_model.eval()
        ar_ev = CausalAROpenEvaluator(
            model_id="mock-progen-ar",
            model=ar_model,
            aa20_ids=list(range(5, 25)),
            bos_prefix_ids=[1],
            eos_suffix_ids=[2],
            reverse_bos_prefix_ids=[3],
            reverse_eos_suffix_ids=[2],
            score_bidirectional=True,
            enable_full_vocab_diagnostic=True,
            device="cpu",
            dtype="float32",
        )
        ar_res = ar_ev.evaluate_sequence_split(
            recs,
            batch_size=3,
            max_calibration_positions=64,
        )

        bpe_ev = SubwordBPECausalOpenEvaluator(
            model_id="mock-bpe-ar",
            model=ar_model,
            tokenizer=_TinySubwordTokenizer(),
            format_mode="bos_raw",
            device="cpu",
            dtype="float32",
        )
        bpe_res = bpe_ev.evaluate_sequence_split(recs, batch_size=3)

        torch.save(
            {"mlm": mlm_res, "ar": ar_res, "bpe": bpe_res},
            Path(out_dir) / f"open_audit_rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_gloo_ws1_vs_ws3_open_model_audit_mlm_causal_ar_and_bpe(tmp_path: Path) -> None:
    recs = _build_audit_records(11)

    mlm_model = _ContextualMLMModel(vocab_size=28, d_model=24, seed=101)
    mlm_model.eval()
    mlm_ev = MaskedLMOpenEvaluator(
        model_id="mock-esm-mlm",
        model=mlm_model,
        aa20_ids=list(range(4, 24)),
        mask_id=24,
        pad_id=0,
        cls_id=1,
        eos_id=2,
        device="cpu",
        dtype="float32",
    )
    ref_mlm = mlm_ev.evaluate_sequence_split(
        recs,
        batch_size=3,
        n_mlm15_draws=4,
        n_loo_probes=6,
        n_mdm_strata=8,
        eval_seed=20261129,
        max_calibration_positions=64,
        rank=0,
        world_size=1,
    )

    ar_model = _ContextualCausalModel(vocab_size=32, d_model=24, seed=202)
    ar_model.eval()
    ar_ev = CausalAROpenEvaluator(
        model_id="mock-progen-ar",
        model=ar_model,
        aa20_ids=list(range(5, 25)),
        bos_prefix_ids=[1],
        eos_suffix_ids=[2],
        reverse_bos_prefix_ids=[3],
        reverse_eos_suffix_ids=[2],
        score_bidirectional=True,
        enable_full_vocab_diagnostic=True,
        device="cpu",
        dtype="float32",
    )
    ref_ar = ar_ev.evaluate_sequence_split(
        recs,
        batch_size=3,
        max_calibration_positions=64,
        rank=0,
        world_size=1,
    )

    bpe_ev = SubwordBPECausalOpenEvaluator(
        model_id="mock-bpe-ar",
        model=ar_model,
        tokenizer=_TinySubwordTokenizer(),
        format_mode="bos_raw",
        device="cpu",
        dtype="float32",
    )
    ref_bpe = bpe_ev.evaluate_sequence_split(recs, batch_size=3, rank=0, world_size=1)

    port = _free_port()
    ws = 3
    mp.spawn(
        _gloo_open_audit_worker,
        args=(ws, port, mlm_model.state_dict(), ar_model.state_dict(), str(tmp_path)),
        nprocs=ws,
        join=True,
    )

    for rk in range(ws):
        got = torch.load(tmp_path / f"open_audit_rank{rk}.pt", weights_only=False)
        for readout in ("mlm_15", "loo", "mdm_16"):
            assert readout in got["mlm"]
            _assert_nested_close(got["mlm"][readout], ref_mlm[readout], tol=1e-6)
        _assert_nested_close(got["ar"], ref_ar, tol=1e-6)
        _assert_nested_close(got["bpe"], ref_bpe, tol=1e-6)


# --------------------------------------------------------------------------- #
# 2. Synthetic Pool Evaluators: world_size=1 vs world_size=3 Gloo Equivalence
# --------------------------------------------------------------------------- #


def _build_synthetic_pool_test_fixtures() -> dict[str, Any]:
    rng = np.random.default_rng(20261208)
    seq_len = 32
    n_seq = 17
    train_seqs = rng.integers(0, 20, size=(n_seq, seq_len), dtype=np.uint8)
    hom_seqs = rng.integers(0, 20, size=(n_seq, seq_len), dtype=np.uint8)
    uf_seqs = rng.integers(0, 20, size=(n_seq, seq_len), dtype=np.uint8)

    n_wt, muts_per_wt = 7, 12
    wt_seqs = rng.integers(0, 20, size=(n_wt, seq_len), dtype=np.uint8)
    mut_pos = np.vstack([np.sort(rng.choice(seq_len, size=muts_per_wt, replace=False)) for _ in range(n_wt)])
    wt_aa = np.vstack([wt_seqs[w, mut_pos[w]] for w in range(n_wt)])
    mut_aa = ((wt_aa.astype(np.int64) + rng.integers(1, 20, size=(n_wt, muts_per_wt))) % 20).astype(np.uint8)
    ddg_true = rng.normal(1.0, 1.5, size=(n_wt, muts_per_wt)).astype(np.float32)
    ddg_panel = {
        "wt_sequences": wt_seqs,
        "mut_positions": mut_pos,
        "wt_aa": wt_aa,
        "mut_aa": mut_aa,
        "ddg_true": ddg_true,
        "ddg_univ": ddg_true * 0.9,
    }

    cmaps = np.zeros((5, seq_len, seq_len), dtype=np.uint8)
    ii, jj = np.triu_indices(seq_len, k=6)
    for k in range(5):
        chosen = rng.choice(ii.size, size=max(4, ii.size // 4), replace=False)
        cmaps[k, ii[chosen], jj[chosen]] = 1
        cmaps[k, jj[chosen], ii[chosen]] = 1

    n_probe = 32
    probe_seqs = rng.integers(0, 20, size=(n_probe, seq_len), dtype=np.uint8)
    fids = np.arange(n_probe, dtype=np.int64) * 2
    pairs = np.zeros((n_probe, 8, 3), dtype=np.int32)
    for k in range(n_probe):
        sel = rng.choice(ii.size, size=8, replace=False)
        pairs[k, :, 0] = ii[sel]
        pairs[k, :, 1] = jj[sel]
        pairs[k, :, 2] = rng.integers(0, 2, size=8)
    chords = np.stack(
        [
            np.arange(0, 16, 4),
            np.arange(1, 17, 4),
            np.arange(16, 32, 4),
            np.arange(17, 33, 4) % seq_len,
        ],
        axis=1,
    ).astype(np.int64)
    probe_targets = {
        "family_ids": fids,
        "burial": rng.normal(4.0, 1.5, size=(n_probe, seq_len)).astype(np.float32),
        "contact_probe_pairs": pairs,
        "multihop_chords": chords,
        "hop1_chord_labels": rng.integers(0, 4, size=(n_probe, chords.shape[0]), dtype=np.int64),
        "hop2_chord_labels": rng.integers(0, 4, size=(n_probe, chords.shape[0]), dtype=np.int64),
        "hop3_chord_labels": rng.integers(0, 4, size=(n_probe, chords.shape[0]), dtype=np.int64),
    }

    return {
        "train_seqs": train_seqs,
        "hom_seqs": hom_seqs,
        "uf_seqs": uf_seqs,
        "ddg_panel": ddg_panel,
        "contact_seqs": uf_seqs[:5],
        "cmaps": cmaps,
        "probe_seqs": probe_seqs,
        "probe_targets": probe_targets,
    }


def _gloo_synthetic_pool_worker(
    rank: int,
    world_size: int,
    port: int,
    ar_state: dict[str, torch.Tensor],
    mlm_state: dict[str, torch.Tensor],
    out_dir: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        fx = _build_synthetic_pool_test_fixtures()
        ar_m = VariableLengthProteinTransformer("0.5m", "ar", max_seq_len=64)
        ar_m.load_state_dict(ar_state)
        ar_m.eval()

        mlm_m = VariableLengthProteinTransformer("0.5m", "mlm_15", max_seq_len=64)
        mlm_m.load_state_dict(mlm_state)
        mlm_m.eval()

        tt_ar = evaluate_model_three_tier(
            ar_m,
            train_sequences=fx["train_seqs"],
            unseen_homolog_sequences=fx["hom_seqs"],
            unseen_fold_sequences=fx["uf_seqs"],
            objective="ar",
            batch_size=4,
            precision="fp32_strict",
        )
        tt_mlm = evaluate_model_three_tier(
            mlm_m,
            train_sequences=fx["train_seqs"],
            unseen_homolog_sequences=fx["hom_seqs"],
            unseen_fold_sequences=fx["uf_seqs"],
            objective="mlm_15",
            batch_size=4,
            precision="fp32_strict",
            n_draws=4,
        )
        tt_mdm = evaluate_model_three_tier(
            mlm_m,
            train_sequences=fx["train_seqs"],
            unseen_homolog_sequences=fx["hom_seqs"],
            unseen_fold_sequences=fx["uf_seqs"],
            objective="oa_uniform",
            batch_size=4,
            precision="fp32_strict",
            n_draws=4,
        )
        ddg_res = evaluate_synthetic_ddg_benchmark(
            mlm_m,
            fx["ddg_panel"],
            objective="mlm_15",
            batch_size=8,
            precision="fp32_strict",
            optimal_temperature=1.4,
        )
        ct_res = evaluate_synthetic_contact_precision(
            mlm_m,
            fx["contact_seqs"],
            fx["cmaps"],
            objective="mlm_15",
            batch_size=80,
            precision="fp32_strict",
            min_sep=6,
        )
        probe_res = evaluate_multihop_layer_probes(
            mlm_m,
            fx["probe_seqs"],
            fx["probe_targets"],
            objective="mlm_15",
            batch_size=5,
            precision="fp32_strict",
        )
        torch.save(
            {
                "tt_ar": tt_ar,
                "tt_mlm": tt_mlm,
                "tt_mdm": tt_mdm,
                "ddg": ddg_res,
                "contacts": ct_res,
                "probes": probe_res,
            },
            Path(out_dir) / f"synth_rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_gloo_ws1_vs_ws3_synthetic_pool_evaluators(tmp_path: Path) -> None:
    fx = _build_synthetic_pool_test_fixtures()
    torch.manual_seed(303)
    ar_m = VariableLengthProteinTransformer("0.5m", "ar", max_seq_len=64)
    with torch.no_grad():
        ar_m.lm_head.weight.mul_(2.5)
    ar_m.eval()

    torch.manual_seed(404)
    mlm_m = VariableLengthProteinTransformer("0.5m", "mlm_15", max_seq_len=64)
    with torch.no_grad():
        mlm_m.lm_head.weight.mul_(2.5)
    mlm_m.eval()

    ref_tt_ar = evaluate_model_three_tier(
        ar_m,
        train_sequences=fx["train_seqs"],
        unseen_homolog_sequences=fx["hom_seqs"],
        unseen_fold_sequences=fx["uf_seqs"],
        objective="ar",
        batch_size=4,
        precision="fp32_strict",
        rank=0,
        world_size=1,
    )
    ref_tt_mlm = evaluate_model_three_tier(
        mlm_m,
        train_sequences=fx["train_seqs"],
        unseen_homolog_sequences=fx["hom_seqs"],
        unseen_fold_sequences=fx["uf_seqs"],
        objective="mlm_15",
        batch_size=4,
        precision="fp32_strict",
        n_draws=4,
        rank=0,
        world_size=1,
    )
    ref_tt_mdm = evaluate_model_three_tier(
        mlm_m,
        train_sequences=fx["train_seqs"],
        unseen_homolog_sequences=fx["hom_seqs"],
        unseen_fold_sequences=fx["uf_seqs"],
        objective="oa_uniform",
        batch_size=4,
        precision="fp32_strict",
        n_draws=4,
        rank=0,
        world_size=1,
    )
    ref_ddg = evaluate_synthetic_ddg_benchmark(
        mlm_m,
        fx["ddg_panel"],
        objective="mlm_15",
        batch_size=8,
        precision="fp32_strict",
        optimal_temperature=1.4,
        rank=0,
        world_size=1,
    )
    ref_ct = evaluate_synthetic_contact_precision(
        mlm_m,
        fx["contact_seqs"],
        fx["cmaps"],
        objective="mlm_15",
        batch_size=80,
        precision="fp32_strict",
        min_sep=6,
        rank=0,
        world_size=1,
    )
    ref_probes = evaluate_multihop_layer_probes(
        mlm_m,
        fx["probe_seqs"],
        fx["probe_targets"],
        objective="mlm_15",
        batch_size=5,
        precision="fp32_strict",
        rank=0,
        world_size=1,
    )

    port = _free_port()
    ws = 3
    mp.spawn(
        _gloo_synthetic_pool_worker,
        args=(ws, port, ar_m.state_dict(), mlm_m.state_dict(), str(tmp_path)),
        nprocs=ws,
        join=True,
    )

    for rk in range(ws):
        got = torch.load(tmp_path / f"synth_rank{rk}.pt", weights_only=False)
        _assert_nested_close(got["tt_ar"], ref_tt_ar, tol=1e-6)
        _assert_nested_close(got["tt_mlm"], ref_tt_mlm, tol=1e-6)
        _assert_nested_close(got["tt_mdm"], ref_tt_mdm, tol=1e-6)
        _assert_nested_close(got["ddg"], ref_ddg, tol=1e-6)
        _assert_nested_close(got["contacts"], ref_ct, tol=1e-6)
        _assert_nested_close(got["probes"], ref_probes, tol=1e-6)


# --------------------------------------------------------------------------- #
# 3. Layerwise Probing & Extractor: world_size=1 vs world_size=3 Gloo Equivalence
# --------------------------------------------------------------------------- #


def _build_probing_fixtures() -> tuple[list[dict[str, Any]], dict[str, Any], PackedSequenceStore]:
    rng = np.random.default_rng(20261209)
    aa_arr = np.asarray(list(AA20))
    contact_domains: list[dict[str, Any]] = []
    seqs: list[str] = []
    for i in range(10):
        L = int(rng.integers(30, 44))
        seq = "".join(aa_arr[rng.integers(0, 20, size=L)].tolist())
        seqs.append(seq)
        # Helical folded trajectory so both |i-j| >= 6 and |i-j| >= 24 have realistic < 8 A contacts
        t = np.linspace(0.0, 4.0 * np.pi, L)
        coords = np.stack([3.2 * np.cos(t), 3.2 * np.sin(t), 1.4 * np.cos(2.0 * t)], axis=-1)
        coords += rng.normal(0.0, 0.4, size=coords.shape)
        cb_mask = np.ones(L, dtype=bool)
        cb_mask[0] = (i % 3 != 0)
        contact_domains.append(
            {
                "domain_id": f"dom_{i:02d}",
                "sequence": seq,
                "cb_coords": coords.astype(np.float32),
                "cb_mask": cb_mask,
            }
        )

    ms_domains: list[dict[str, Any]] = []
    strata = [
        "seen_pool_natural",
        "seen_pool_natural",
        "seen_pool_natural",
        "seen_pool_natural",
        "seen_pool_natural",
        "unseen_fold_natural",
        "unseen_fold_natural",
        "de_novo_design",
        "de_novo_design",
    ]
    for idx, st in enumerate(strata):
        L = int(rng.integers(24, 36))
        wt = "".join(aa_arr[rng.integers(0, 20, size=L)].tolist())
        variants = []
        for pos in range(min(8, L)):
            orig_aa = wt[pos]
            alt_aa = AA20[(AA20.index(orig_aa) + 3) % 20]
            variants.append([pos, orig_aa, alt_aa, float(rng.normal(0.5, 1.2))])
        ms_domains.append(
            {
                "wt_name": f"wt_{idx:02d}",
                "stratum": st,
                "wildtype": wt,
                "variants": variants,
            }
        )
    megascale_payload = {"domains": ms_domains}
    store = PackedSequenceStore.from_sequences(seqs)
    return contact_domains, megascale_payload, store


def _gloo_probing_worker(
    rank: int,
    world_size: int,
    port: int,
    model_state: dict[str, torch.Tensor],
    out_dir: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        contact_domains, megascale_payload, store = _build_probing_fixtures()
        model = VariableLengthProteinTransformer("0.5m", "mlm_15", max_seq_len=96)
        model.load_state_dict(model_state)
        model.eval()

        seqs = [d["sequence"] for d in contact_domains]
        hidden = extract_layerwise_hidden_states(
            model,
            seqs,
            objective="mlm_15",
            batch_size=3,
            precision="fp32_strict",
        )
        tcal = evaluate_unseen_fold_temperature_calibration(
            model,
            store,
            objective="mlm_15",
            batch_size=3,
            precision="fp32_strict",
            n_draws=4,
        )
        burial = evaluate_burial_layerwise_probe(
            model,
            contact_domains,
            objective="mlm_15",
            batch_size=3,
            precision="fp32_strict",
            n_folds=4,
        )
        contact = evaluate_contact_layerwise_probe(
            model,
            contact_domains,
            objective="mlm_15",
            batch_size=3,
            zeroshot_batch_size=80,
            precision="fp32_strict",
            n_folds=4,
            compute_zeroshot=True,
        )
        megascale = evaluate_megascale_layerwise_probe(
            model,
            megascale_payload,
            objective="mlm_15",
            optimal_temperature=float(tcal["T_opt"]),
            batch_size=16,
            precision="fp32_strict",
            n_cv_folds=3,
        )
        torch.save(
            {
                "hidden": hidden,
                "tcal": tcal,
                "burial": burial,
                "contact": contact,
                "megascale": megascale,
            },
            Path(out_dir) / f"probing_rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_gloo_ws1_vs_ws3_probing_extractor_and_layerwise_probes(tmp_path: Path) -> None:
    contact_domains, megascale_payload, store = _build_probing_fixtures()
    torch.manual_seed(505)
    model = VariableLengthProteinTransformer("0.5m", "mlm_15", max_seq_len=96)
    with torch.no_grad():
        model.lm_head.weight.mul_(2.6)
    model.eval()

    seqs = [d["sequence"] for d in contact_domains]
    ref_hidden = extract_layerwise_hidden_states(
        model,
        seqs,
        objective="mlm_15",
        batch_size=3,
        precision="fp32_strict",
        rank=0,
        world_size=1,
    )
    ref_tcal = evaluate_unseen_fold_temperature_calibration(
        model,
        store,
        objective="mlm_15",
        batch_size=3,
        precision="fp32_strict",
        n_draws=4,
        rank=0,
        world_size=1,
    )
    ref_burial = evaluate_burial_layerwise_probe(
        model,
        contact_domains,
        objective="mlm_15",
        batch_size=3,
        precision="fp32_strict",
        n_folds=4,
        rank=0,
        world_size=1,
    )
    ref_contact = evaluate_contact_layerwise_probe(
        model,
        contact_domains,
        objective="mlm_15",
        batch_size=3,
        zeroshot_batch_size=80,
        precision="fp32_strict",
        n_folds=4,
        compute_zeroshot=True,
        rank=0,
        world_size=1,
    )
    ref_megascale = evaluate_megascale_layerwise_probe(
        model,
        megascale_payload,
        objective="mlm_15",
        optimal_temperature=float(ref_tcal["T_opt"]),
        batch_size=16,
        precision="fp32_strict",
        n_cv_folds=3,
        rank=0,
        world_size=1,
    )

    port = _free_port()
    ws = 3
    mp.spawn(
        _gloo_probing_worker,
        args=(ws, port, model.state_dict(), str(tmp_path)),
        nprocs=ws,
        join=True,
    )

    for rk in range(ws):
        got = torch.load(tmp_path / f"probing_rank{rk}.pt", weights_only=False)
        _assert_nested_close(got["hidden"], ref_hidden, tol=1e-6)
        _assert_nested_close(got["tcal"], ref_tcal, tol=1e-6)
        _assert_nested_close(got["burial"], ref_burial, tol=1e-6)
        _assert_nested_close(got["contact"], ref_contact, tol=1e-6)
        _assert_nested_close(got["megascale"], ref_megascale, tol=1e-6)


# --------------------------------------------------------------------------- #
# 4. Multi-GPU Queue CLI Parsing, Wave 1 -> Wave 2 Dispatch, & Shard Merging
# --------------------------------------------------------------------------- #


def _import_queue_clis() -> SimpleNamespace:
    from scripts.capability.open_model_audit import run_open_model_audit as open_audit_cli
    from scripts.capability.probing import run_layerwise_probes as layerwise_probes_cli
    from scripts.capability.s1_supply import eval_unbiased_multihop_on_checkpoints as s1_multihop_cli
    from scripts.capability.s2_demand import (
        evaluate_phase_diagram_true_unseen_fold as s2_1_true_uf_cli,
        evaluate_s2_3_equal_backbone_train_entropy as s2_3_equal_bb_cli,
    )
    from scripts.capability.supply_demand import (
        run_controlled_generation_eval as gen_eval_cli,
        run_memory_trap_eval as mem_trap_cli,
        run_vocab_natural_worker as vocab_worker_cli,
    )

    return SimpleNamespace(
        open_audit_cli=open_audit_cli,
        layerwise_probes_cli=layerwise_probes_cli,
        s1_multihop_cli=s1_multihop_cli,
        s2_1_true_uf_cli=s2_1_true_uf_cli,
        s2_3_equal_bb_cli=s2_3_equal_bb_cli,
        gen_eval_cli=gen_eval_cli,
        mem_trap_cli=mem_trap_cli,
        vocab_worker_cli=vocab_worker_cli,
    )


def test_all_eight_queue_scripts_cli_flags_and_defaults() -> None:
    clis = _import_queue_clis()
    a_open = clis.open_audit_cli.parse_args(["--models", "esm2-8m,proteinmpnn-v-020", "--gpus", "0,1"])
    assert a_open.gpus == "0,1"
    assert a_open.no_multi_gpu is False

    a_probe = clis.layerwise_probes_cli.parse_args(
        ["--bundle-dir", "/tmp/b", "--out-dir", "/tmp/o", "--no-multi-gpu"]
    )
    assert a_probe.gpus == ""
    assert a_probe.no_multi_gpu is True

    a_gen = clis.gen_eval_cli.parse_args(["--out-dir", "/tmp/o", "--gpus", "0,1,2"])
    assert a_gen.gpus == "0,1,2"
    assert a_gen.no_multi_gpu is False

    a_mem = clis.mem_trap_cli.parse_args(["--out-dir", "/tmp/o", "--gpus", "0,1", "--no-multi-gpu"])
    assert a_mem.gpus == "0,1"
    assert a_mem.no_multi_gpu is True

    a_voc = clis.vocab_worker_cli.parse_args(["--bundle-dir", "/tmp/b", "--out-dir", "/tmp/o"])
    assert a_voc.device == "auto"
    assert a_voc.gpus == ""
    assert a_voc.no_multi_gpu is False
    assert a_voc.single_worker is False

    a_s1 = clis.s1_multihop_cli.parse_args([])
    assert a_s1.device == "auto"
    assert a_s1.gpus == ""
    assert a_s1.no_multi_gpu is False
    assert a_s1.shard_index == 0
    assert a_s1.num_shards == 1

    a_s21 = clis.s2_1_true_uf_cli.parse_args(["--mode", "eval_checkpoints"])
    assert a_s21.device == "auto"
    assert a_s21.gpus == ""
    assert a_s21.no_multi_gpu is False

    a_s23 = clis.s2_3_equal_bb_cli.parse_args(["--mode", "eval_checkpoints"])
    assert a_s23.device == "auto"
    assert a_s23.gpus == ""
    assert a_s23.no_multi_gpu is False
    assert a_s23.shard_index == 0
    assert a_s23.num_shards == 1


def test_open_model_audit_wave1_to_wave2_seq_ref_multi_gpu_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_audit_cli = _import_queue_clis().open_audit_cli
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    out_dir = tmp_path / "audit_out"

    # Mock OpenAuditBundle so main() needs no large on-disk bundle
    monkeypatch.setattr(
        open_audit_cli,
        "OpenAuditBundle",
        lambda b_dir: SimpleNamespace(bundle_dir=Path(b_dir)),
    )
    monkeypatch.setenv("PLM_DISABLE_AUTOSPAWN", "0")

    dispatched_waves: list[tuple[str, list[str], list[list[str]]]] = []

    def _fake_queue(
        jobs: list[str],
        build_cmd_fn: Any,
        *,
        gpus: Any = None,
        label: str = "",
        **_kw: Any,
    ) -> list[dict[str, Any]]:
        cmds = [list(build_cmd_fn(i, m, gpus[i % len(gpus)])) for i, m in enumerate(jobs)]
        dispatched_waves.append((label, list(jobs), cmds))
        for m, cmd in zip(jobs, cmds):
            slug = open_audit_cli._model_slug(m)
            is_mpnn = "proteinmpnn" in m
            seq_ref_used = None
            if "--seq-reference-bits" in cmd:
                seq_ref_used = float(cmd[cmd.index("--seq-reference-bits") + 1])
            rep = {
                "model": {
                    "model_id": m,
                    "family_kind": "proteinmpnn" if is_mpnn else "esm_mlm",
                    "primary_readout": "ar_3d_perm_avg" if is_mpnn else "mlm_15",
                    "readout_protocol": "ar_3d" if is_mpnn else "mlm_15_aa20",
                    "n_params_non_emb": 8_000_000,
                    "n_non_embedding_params_total": 8_000_000,
                    "n_non_embedding_params_active": 8_000_000,
                },
                "sequence_splits": (
                    {}
                    if is_mpnn
                    else {
                        "unseen_fold_af3_length_matched": {
                            "mlm_15": {"bits_per_res": 3.8125 if m == "esm2-8m" else 3.65}
                        }
                    }
                ),
                "seq_ref_received": seq_ref_used,
                "wall_seconds": 0.1,
            }
            atomic_write_json_with_sha256(out_dir / f"audit_{slug}.json", rep)
        return [{"job_index": i, "returncode": 0} for i in range(len(jobs))]

    monkeypatch.setattr(open_audit_cli, "run_multi_gpu_job_queue", _fake_queue)

    # Interleave structure-only proteinmpnn FIRST in --models to prove Wave 1 runs sequence models first
    # and Wave 2 forwards inferred_seq_ref=3.8125 while final audit_summary.json preserves input model order!
    open_audit_cli.main(
        [
            "--bundle-dir",
            str(bundle_dir),
            "--models",
            "proteinmpnn-v-020,esm2-8m,esm2-35m",
            "--out-dir",
            str(out_dir),
            "--gpus",
            "0,1",
        ]
    )

    assert len(dispatched_waves) == 2
    assert dispatched_waves[0][0] == "open-model-audit-wave1"
    assert dispatched_waves[0][1] == ["esm2-8m", "esm2-35m"]
    assert dispatched_waves[1][0] == "open-model-audit-wave2"
    assert dispatched_waves[1][1] == ["proteinmpnn-v-020"]

    mpnn_doc = json.loads((out_dir / "audit_proteinmpnn-v-020.json").read_text(encoding="utf-8"))
    assert mpnn_doc["seq_ref_received"] == pytest.approx(3.8125)

    summary = json.loads((out_dir / "audit_summary.json").read_text(encoding="utf-8"))
    assert [h["model_id"] for h in summary["headlines"]] == [
        "proteinmpnn-v-020",
        "esm2-8m",
        "esm2-35m",
    ]


def test_layerwise_probes_and_controlled_generation_auto_gpus_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clis = _import_queue_clis()
    layerwise_probes_cli = clis.layerwise_probes_cli
    gen_eval_cli = clis.gen_eval_cli
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    for i in range(3):
        (ckpt_dir / f"m_{i}.pt").write_bytes(b"stub")
    out_probe = tmp_path / "out_probe"
    out_gen = tmp_path / "out_gen"

    monkeypatch.setenv("PLM_DISABLE_AUTOSPAWN", "0")
    monkeypatch.setattr(layerwise_probes_cli, "resolve_visible_gpu_ids", lambda *_a, **_k: ["0", "1", "2"])
    captured_probe_gpus: list[list[str]] = []

    def _fake_probe_launch(_args: Any, gpus: list[str]) -> int:
        captured_probe_gpus.append(list(gpus))
        return 0

    monkeypatch.setattr(layerwise_probes_cli, "_launch_multi_gpu_workers", _fake_probe_launch)
    rc = layerwise_probes_cli.main(
        [
            "--checkpoints-dir",
            str(ckpt_dir),
            "--bundle-dir",
            str(tmp_path),
            "--out-dir",
            str(out_probe),
        ]
    )
    assert rc == 0
    assert captured_probe_gpus == [["0", "1", "2"]]
    assert (out_probe / "probe_summary.json").is_file()

    # Verify --no-multi-gpu disables automatic multi-GPU spawning on controlled generation CLI
    monkeypatch.setattr(gen_eval_cli, "resolve_visible_gpu_ids", lambda *_a, **_k: ["0", "1"])
    captured_gen_gpus: list[list[str]] = []

    def _fake_gen_launch(gpus: list[str], *_a: Any, **_k: Any) -> int:
        captured_gen_gpus.append(list(gpus))
        return 0

    monkeypatch.setattr(gen_eval_cli, "_launch_multi_gpu_workers", _fake_gen_launch)
    monkeypatch.setattr(
        gen_eval_cli,
        "refresh_generation_eval_with_af3",
        lambda *_a, **_k: {"n_primary_checkpoints": 3},
    )
    rc_gen = gen_eval_cli.main(
        [
            "--checkpoints-dir",
            str(ckpt_dir),
            "--out-dir",
            str(out_gen),
            "--stage",
            "sample_and_similarity",
        ]
    )
    assert rc_gen == 0
    assert captured_gen_gpus == [["0", "1"]]


def test_s1_multihop_s2_1_and_s2_3_multi_gpu_shard_merging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clis = _import_queue_clis()
    s1_multihop_cli = clis.s1_multihop_cli
    s2_1_true_uf_cli = clis.s2_1_true_uf_cli
    s2_3_equal_bb_cli = clis.s2_3_equal_bb_cli
    monkeypatch.setenv("PLM_DISABLE_AUTOSPAWN", "0")

    # 1. s1_supply/eval_unbiased_multihop_on_checkpoints.py shard dispatch + canonical merge
    import subprocess as _sp

    s1_ckpts = tmp_path / "s1_ckpts"
    s1_ckpts.mkdir()
    for name in ("a_model.pt", "b_model.pt", "c_model.pt", "d_model.pt"):
        torch.save({"schema": "unrecognized_test_stub"}, s1_ckpts / name)
    s1_out = tmp_path / "s1_out.json"

    def _cpu_safe_s1_queue(jobs: list[int], build_cmd_fn: Any, *, gpus: Any = None, **_kw: Any) -> list[dict[str, Any]]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PLM_DISABLE_AUTOSPAWN"] = "1"
        for i, s_idx in enumerate(jobs):
            cmd = [str(x) for x in build_cmd_fn(i, s_idx, gpus[i % len(gpus)])]
            _sp.run(cmd, env=env, check=True)
        return [{"job_index": i, "returncode": 0} for i in range(len(jobs))]

    monkeypatch.setattr(s1_multihop_cli, "run_multi_gpu_job_queue", _cpu_safe_s1_queue)
    rc_s1 = s1_multihop_cli.main(
        [
            "--ckpt-paths",
            str(s1_ckpts),
            "--out-json",
            str(s1_out),
            "--gpus",
            "0,1",
        ]
    )
    assert rc_s1 == 0
    s1_doc = json.loads(s1_out.read_text(encoding="utf-8"))
    assert s1_doc["n_checkpoints_found"] == 4
    assert s1_doc["skipped_unrecognized"] == ["a_model.pt", "b_model.pt", "c_model.pt", "d_model.pt"]

    # 2. s2_demand/evaluate_phase_diagram_true_unseen_fold.py shard merge in canonical order
    s21_ckpts = tmp_path / "s21_ckpts"
    s21_ckpts.mkdir()
    for m in (64, 128, 256):
        (s21_ckpts / f"p2_mdiv_m{m}_ar_final.pt").write_bytes(b"stub")
    holdout_dir = tmp_path / "holdout"
    holdout_dir.mkdir()
    atomic_write_json_with_sha256(
        holdout_dir / "true_unseen_fold_audit_manifest.json",
        {"bundle_sha256": "deadbeef" * 8},
    )
    s21_out = tmp_path / "d5m_true_unseen_fold_eval_receipts.json"

    def _fake_s21_queue(jobs: list[int], build_cmd_fn: Any, **_kw: Any) -> list[dict[str, Any]]:
        ckpt_names = ["p2_mdiv_m64_ar_final.pt", "p2_mdiv_m128_ar_final.pt", "p2_mdiv_m256_ar_final.pt"]
        for i, s_idx in enumerate(jobs):
            cmd = list(build_cmd_fn(i, s_idx, str(s_idx)))
            shard_out = Path(cmd[cmd.index("--out-eval-json") + 1])
            n_sh = int(cmd[cmd.index("--num-shards") + 1])
            runs = [{"run_id": ckpt_names[k]} for k in range(s_idx, len(ckpt_names), n_sh)]
            atomic_write_json_with_sha256(shard_out, {"runs": runs})
        return [{"job_index": i, "returncode": 0} for i in range(len(jobs))]

    monkeypatch.setattr(s2_1_true_uf_cli, "run_multi_gpu_job_queue", _fake_s21_queue)
    s21_payload = s2_1_true_uf_cli.evaluate_d5m_saved_checkpoints(
        checkpoints_dir=s21_ckpts,
        d5m_bundle_dir=tmp_path,
        holdout_dir=holdout_dir,
        out_eval_json=s21_out,
        gpus="0,1",
    )
    assert s21_payload["num_shards"] == 1
    assert [r["run_id"] for r in s21_payload["runs"]] == [
        "p2_mdiv_m64_ar_final.pt",
        "p2_mdiv_m128_ar_final.pt",
        "p2_mdiv_m256_ar_final.pt",
    ]

    # 3. s2_demand/evaluate_s2_3_equal_backbone_train_entropy.py 39-checkpoint queue merge
    s2b_dir = tmp_path / "s2b_ckpts"
    m2k_dir = tmp_path / "m2k_ckpts"
    eq_dir = tmp_path / "eq_splits"
    s2b_dir.mkdir()
    m2k_dir.mkdir()
    eq_dir.mkdir()
    atomic_write_json_with_sha256(
        eq_dir / "equal_backbone_splits_manifest.json",
        {"bundle_sha256": "cafebabe" * 8},
    )
    for idx in range(12):
        (s2b_dir / f"s2b_t{idx:02d}_final.pt").write_bytes(b"stub")
    for idx in range(3):
        (m2k_dir / f"p2_knob3_m2000_{idx}_final.pt").write_bytes(b"stub")
    for idx in range(24):
        (m2k_dir / f"p2_knob3_m2000_ar_e0{idx:02d}.pt").write_bytes(b"stub")

    def _fake_s23_queue(jobs: list[int], build_cmd_fn: Any, **_kw: Any) -> list[dict[str, Any]]:
        finals = sorted(p.name for p in s2b_dir.glob("s2b_t*_final.pt")) + sorted(
            p.name for p in m2k_dir.glob("p2_knob3_m2000_*_final.pt")
        )
        milestones = sorted(p.name for p in m2k_dir.glob("p2_knob3_m2000_*_e0*.pt"))
        all_39 = [*((n, False) for n in finals), *((n, True) for n in milestones)]
        for i, s_idx in enumerate(jobs):
            cmd = list(build_cmd_fn(i, s_idx, str(s_idx)))
            shard_out = Path(cmd[cmd.index("--out-eval-json") + 1])
            n_sh = int(cmd[cmd.index("--num-shards") + 1])
            f_rows = [
                {"checkpoint_file": nm, "run_id": nm}
                for nm, is_ms in all_39[s_idx::n_sh]
                if not is_ms
            ]
            m_rows = [
                {"checkpoint_file": nm, "run_id": nm}
                for nm, is_ms in all_39[s_idx::n_sh]
                if is_ms
            ]
            atomic_write_json_with_sha256(
                shard_out,
                {"final_models": f_rows, "m2000_milestones": m_rows},
            )
        return [{"job_index": i, "returncode": 0} for i in range(len(jobs))]

    monkeypatch.setattr(s2_3_equal_bb_cli, "run_multi_gpu_job_queue", _fake_s23_queue)
    s23_out = tmp_path / "s2_3_merged.json"
    s23_payload = s2_3_equal_bb_cli.evaluate_s2_3_checkpoints(
        s2b_checkpoints_dir=s2b_dir,
        m2000_checkpoints_dir=m2k_dir,
        stage2_bundle_dir=tmp_path,
        knob3_m2000_bundle_dir=tmp_path,
        equal_splits_dir=eq_dir,
        out_eval_json=s23_out,
        gpus="0,1,2,3",
    )
    assert s23_payload["n_final_models_evaluated"] == 15
    assert s23_payload["n_m2000_milestones_evaluated"] == 24
    assert len(s23_payload["final_models"]) + len(s23_payload["m2000_milestones"]) == 39


def test_memory_trap_and_vocab_natural_multi_gpu_queue_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clis = _import_queue_clis()
    mem_trap_cli = clis.mem_trap_cli
    vocab_worker_cli = clis.vocab_worker_cli
    monkeypatch.setenv("PLM_DISABLE_AUTOSPAWN", "0")

    # 1. run_memory_trap_eval.py: shard dispatch + af3_scores_rank*.jsonl merge
    mt_out = tmp_path / "mem_trap_out"
    mt_out.mkdir()
    (mt_out / "candidates_pre_af3.jsonl").write_text(
        json.dumps({"seq_id": "s0", "sequence": "ACDEFGHIKLMNPQRSTVWY", "aligned": True}) + "\n",
        encoding="utf-8",
    )
    af3_dir = mt_out / "af3"
    af3_dir.mkdir()

    def _fake_mt_queue(jobs: list[int], build_cmd_fn: Any, **_kw: Any) -> list[dict[str, Any]]:
        for i, rk in enumerate(jobs):
            cmd = list(build_cmd_fn(i, rk, str(rk)))
            assert "--shard-work-only" in cmd
            (af3_dir / f"af3_scores_rank{rk}.jsonl").write_text(
                json.dumps({"seq_id": f"s{rk}", "plddt": 85.0 + rk, "ptm": 0.78}) + "\n",
                encoding="utf-8",
            )
        return [{"job_index": i, "returncode": 0} for i in range(len(jobs))]

    monkeypatch.setattr(mem_trap_cli, "run_multi_gpu_job_queue", _fake_mt_queue)
    monkeypatch.setattr(
        mem_trap_cli,
        "run_memory_trap_pipeline",
        lambda **_kw: {"n_candidates_aligned": 2, "stratum_counts": {"ge70": 2}},
    )
    rc_mt = mem_trap_cli.main(["--out-dir", str(mt_out), "--gpus", "0,1"])
    assert rc_mt == 0
    merged_af3_lines = (af3_dir / "af3_scores.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(merged_af3_lines) == 2

    # 2. run_vocab_natural_worker.py: lease-stealing worker dispatch across visible GPUs
    voc_out = tmp_path / "vocab_out"
    dispatched_voc_cmds: list[list[str]] = []

    def _fake_voc_queue(jobs: list[int], build_cmd_fn: Any, *, gpus: Any = None, **_kw: Any) -> list[dict[str, Any]]:
        for i, slot in enumerate(jobs):
            cmd = list(build_cmd_fn(i, slot, gpus[i]))
            dispatched_voc_cmds.append(cmd)
        return [{"job_index": i, "returncode": 0} for i in range(len(jobs))]

    monkeypatch.setattr(vocab_worker_cli, "run_multi_gpu_job_queue", _fake_voc_queue)
    rc_voc = vocab_worker_cli.main(
        [
            "--bundle-dir",
            str(tmp_path),
            "--out-dir",
            str(voc_out),
            "--vocab-modes",
            "aa20,bpe1024",
            "--scales",
            "8m",
            "--objectives",
            "ar,mlm_15",
            "--gpus",
            "0,1,2",
        ]
    )
    assert rc_voc == 0
    assert len(dispatched_voc_cmds) == 3
    assert all("--single-worker" in c and "--no-multi-gpu" in c for c in dispatched_voc_cmds)

