"""Multi-process Gloo DDP equivalence tests (`world_size=1` vs `world_size=3`) across
multimodal, multimodal_design, track_bits, and panmodal_b_ext evaluators.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import socket
import sys
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.capability.multimodal import (  # noqa: E402
    eval_multimodal_output_track_bits,
    rescore_multimodal_checkpoints,
)
from scripts.capability.supply_demand import run_panmodal_b_ext_audit  # noqa: E402
from src.capability.multimodal import (  # noqa: E402
    MULTIMODAL_BUNDLE_SCHEMA,
    MultiTrackProteinTransformer,
    Multimodal3DBundle,
    MultimodalDomainRecord,
    MultimodalRunSpec,
    PackedMultimodalStore,
    build_fold_disjoint_multimodal_splits,
    compute_backbone_geom_features,
    discretize_local_3di_fallback,
    encode_3di_sequence,
    evaluate_multimodal_megascale,
    evaluate_multimodal_split_native,
    evaluate_sequence_to_structure_readout,
    execute_multimodal_run,
    save_packed_multimodal_npz,
)
from src.capability.multimodal.track_bits import evaluate_joint_to_seq_structure_track  # noqa: E402
from src.capability.multimodal_design.evaluation import (  # noqa: E402
    MultiTrackSplitData,
    build_mini_synthetic_gt_bundle_in_memory,
    evaluate_aa20_split_generic,
    evaluate_cross_mask_ood_suite,
    evaluate_layerwise_ridge_probes,
    evaluate_star_output_chain_rule,
    evaluate_subword_vocab_arm_split,
    evaluate_synthetic_ddg_zero_shot,
)
from src.capability.multimodal_design.spec import S1MultimodalRunSpec  # noqa: E402
from src.capability.multimodal_design.star_matrix import (  # noqa: E402
    ENV_NUM_SLOTS,
    ENV_VOCAB_PER_SLOT,
    MSA_FEATURE_DIM,
    MultimodalStarTransformer,
)
from src.capability.multimodal_design.training import execute_s1_multimodal_run  # noqa: E402
from src.capability.multimodal_design.vocab_fusion import VocabFusionTransformer  # noqa: E402
from src.capability.supply_demand.corpus import (  # noqa: E402
    atomic_write_gzip_json,
    atomic_write_json_with_sha256,
)
from src.capability.supply_demand.panmodal_b_ext import (  # noqa: E402
    GenericPrefixTagCausalBExtEvaluator,
    MSARecord,
    MSATransformerBExtEvaluator,
    MultiSeqCausalBExtEvaluator,
    TagConditionRecord,
    assign_neff_stratum,
    compute_msa_neff,
    evaluate_msa_b_ext_panel,
    evaluate_tag_b_ext_panel,
)
from src.capability.supply_demand.spec import AA20  # noqa: E402

SKIP_VOLATILE_KEYS = {
    "wall_sec",
    "eval_wall_sec",
    "rescore_wall_sec",
    "wall_seconds",
    "created_utc",
}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _assert_nested_close(a: Any, b: Any, *, tol: float = 1e-6, path: str = "root") -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        keys_a = {k for k in a if k not in SKIP_VOLATILE_KEYS}
        keys_b = {k for k in b if k not in SKIP_VOLATILE_KEYS}
        assert keys_a == keys_b, f"Key mismatch at {path}: {keys_a} != {keys_b}"
        for k in sorted(keys_a):
            _assert_nested_close(a[k], b[k], tol=tol, path=f"{path}.{k}")
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"Length mismatch at {path}: {len(a)} != {len(b)}"
        for idx, (va, vb) in enumerate(zip(a, b)):
            _assert_nested_close(va, vb, tol=tol, path=f"{path}[{idx}]")
        return
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return
        assert abs(fa - fb) < tol, f"Float mismatch at {path}: {fa!r} vs {fb!r} (diff={abs(fa - fb):.3e})"
        return
    assert a == b, f"Value mismatch at {path}: {a!r} != {b!r}"


# --------------------------------------------------------------------------- #
# 1. Multimodal Design Evaluators (`evaluate_aa20_split_generic`, Star Chain Rule, OOD, ddG, Probes)
# --------------------------------------------------------------------------- #


class _ConditionSensitiveLogitModel(nn.Module):
    """Deterministic model sensitive to `z1_tokens`, `x_cont`, `msa_feats`, and `env_tags` (rolled in shuf)."""

    def __init__(self, vocab_in: int = 24) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_in, 16)
        self.z1_emb = nn.Embedding(24, 16)
        self.x_proj = nn.Linear(6, 16)
        self.msa_proj = nn.Linear(MSA_FEATURE_DIM, 16)
        self.env_emb = nn.Embedding(ENV_VOCAB_PER_SLOT, 16)
        self.head = nn.Linear(16, 20)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        del attention_mask
        h = self.tok_emb(input_ids.clamp(0, 23))
        bsz, seq_len, _ = h.shape
        active = batch["condition_active"].view(bsz, 1, 1).to(dtype=h.dtype)
        cond = torch.zeros_like(h)
        if "z1_tokens" in batch:
            z1 = batch["z1_tokens"][:, :seq_len].clamp(0, 23)
            cond = cond + self.z1_emb(z1)
        if "x_cont" in batch:
            xc = batch["x_cont"][:, :seq_len, :]
            cond = cond + self.x_proj(xc)
        if "msa_feats" in batch:
            mf = batch["msa_feats"][:, :seq_len, :]
            cond = cond + self.msa_proj(mf)
        if "env_tags" in batch:
            env = self.env_emb(batch["env_tags"].clamp(0, ENV_VOCAB_PER_SLOT - 1)).mean(dim=1, keepdim=True)
            cond = cond + env
        # Scale by 2.4 so temperature calibration has an interior T_opt != 1.0 and non-zero Delta_cal
        return 2.4 * self.head(h + active * cond)


def _make_rich_multitrack_split(n_seq: int = 17, max_len: int = 24, seed: int = 101) -> MultiTrackSplitData:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(14, max_len + 1, size=n_seq).astype(np.int32)
    aa = rng.integers(0, 20, size=(n_seq, max_len), dtype=np.uint8)
    z1 = rng.integers(0, 20, size=(n_seq, max_len), dtype=np.uint8)
    z2 = rng.integers(0, 20, size=(n_seq, max_len), dtype=np.uint8)
    x_cont = rng.normal(0.0, 1.5, size=(n_seq, max_len, 6)).astype(np.float32)
    msa = rng.uniform(0.01, 1.0, size=(n_seq, max_len, MSA_FEATURE_DIM)).astype(np.float32)
    env_tags = rng.integers(0, ENV_VOCAB_PER_SLOT, size=(n_seq, ENV_NUM_SLOTS), dtype=np.uint8)
    msa_pres = np.ones((n_seq,), dtype=np.bool_)
    env_pres = np.ones((n_seq,), dtype=np.bool_)
    return MultiTrackSplitData(
        aa_tokens=aa,
        lengths=lengths,
        z1_tokens=z1,
        z2_tokens=z2,
        x_cont=x_cont,
        msa_feats=msa,
        msa_present=msa_pres,
        env_tags=env_tags,
        env_present=env_pres,
    )


def _run_multimodal_design_suite(
    cond_state: dict[str, torch.Tensor],
    star_state: dict[str, torch.Tensor],
    vf_state: dict[str, torch.Tensor],
) -> dict[str, Any]:
    dev = torch.device("cpu")
    split = _make_rich_multitrack_split(n_seq=17, max_len=24, seed=101)

    cond_model = _ConditionSensitiveLogitModel().eval()
    cond_model.load_state_dict(cond_state)

    # Test AR, MLM-15, and OA-Uniform with condition_mode="shuf" + temperature calibration + cal_max_tokens cap
    aa20_ar_shuf = evaluate_aa20_split_generic(
        cond_model,
        split,
        objective="ar",
        condition_mode="shuf",
        batch_size=4,  # 17 / 4 -> 5 batches across world_size=3 (asymmetric!)
        precision="fp32_strict",
        n_draws=4,
        eval_seed=20261129,
        eval_temperature_calibration=True,
        cal_max_tokens=130,
        device=dev,
    )
    aa20_mlm_shuf = evaluate_aa20_split_generic(
        cond_model,
        split,
        objective="mlm_15",
        condition_mode="shuf",
        batch_size=4,
        precision="fp32_strict",
        n_draws=4,
        eval_seed=20261129,
        eval_temperature_calibration=True,
        cal_max_tokens=110,
        device=dev,
    )
    aa20_oa_shuf = evaluate_aa20_split_generic(
        cond_model,
        split,
        objective="oa_uniform",
        condition_mode="shuf",
        batch_size=4,
        precision="fp32_strict",
        n_draws=4,
        eval_seed=20261129,
        eval_temperature_calibration=True,
        device=dev,
    )
    ood_suite = evaluate_cross_mask_ood_suite(
        cond_model,
        split,
        objective="oa_uniform",
        condition_mode="shuf",
        mask_rates=(0.15, 0.50, 0.85),
        batch_size=4,
        precision="fp32_strict",
        n_draws=3,
        device=dev,
    )

    star_model = MultimodalStarTransformer(
        "0.5m",
        objective="oa_uniform",
        max_seq_len=32,
        use_z1_out=True,
        use_z2_out=True,
        use_msa_out=True,
        use_env_out=True,
        use_flow_out=True,
        extra_scalar_dim=3,
    ).eval()
    star_model.load_state_dict(star_state)
    star_chain = evaluate_star_output_chain_rule(
        star_model,
        split,
        base_s_eval=aa20_oa_shuf,
        batch_size=4,
        precision="fp32_strict",
        device=dev,
    )

    vf_model = VocabFusionTransformer(
        arm="dual_cartesian_400",
        target_scale_id="8m",
        objective="oa_uniform",
        max_seq_len=32,
    ).eval()
    vf_model.load_state_dict(vf_state)
    subword_res = evaluate_subword_vocab_arm_split(
        vf_model,
        split,
        objective="oa_uniform",
        batch_size=4,
        precision="fp32_strict",
        n_draws=3,
        device=dev,
    )

    mini_bundle = build_mini_synthetic_gt_bundle_in_memory(
        n_train=20, n_eval=14, seq_len=24, m_families=6, seed=77
    )
    ddg_res = evaluate_synthetic_ddg_zero_shot(
        cond_model,
        mini_bundle.ddg_unseen,
        objective="mlm_15",
        precision="fp32_strict",
        device=dev,
    )
    probe_res = evaluate_layerwise_ridge_probes(
        lambda ids, val: star_model(ids, val, right_padded=True, return_hidden_states=True).hidden_states or [],
        mini_bundle.eval_unseen_fold,
        objective="oa_uniform",
        max_probe_seqs=14,
        batch_size=4,
        precision="fp32_strict",
        device=dev,
    )

    return {
        "aa20_ar_shuf": aa20_ar_shuf,
        "aa20_mlm_shuf": aa20_mlm_shuf,
        "aa20_oa_shuf": aa20_oa_shuf,
        "ood_suite": ood_suite,
        "star_chain": star_chain,
        "subword_res": subword_res,
        "ddg_res": ddg_res,
        "probe_res": probe_res,
    }


def _gloo_multimodal_design_worker(
    rank: int,
    world_size: int,
    port: int,
    weights_path: str,
    out_dir: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        res = _run_multimodal_design_suite(payload["cond"], payload["star"], payload["vf"])
        (Path(out_dir) / f"rank_{rank}.json").write_text(json.dumps(res), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_ddp_gloo_equivalence_multimodal_design_evaluators(tmp_path: Path) -> None:
    torch.manual_seed(20261207)
    cond_state = {k: v.cpu() for k, v in _ConditionSensitiveLogitModel().state_dict().items()}
    star_state = {
        k: v.cpu()
        for k, v in MultimodalStarTransformer(
            "0.5m",
            objective="oa_uniform",
            max_seq_len=32,
            use_z1_out=True,
            use_z2_out=True,
            use_msa_out=True,
            use_env_out=True,
            use_flow_out=True,
            extra_scalar_dim=3,
        )
        .state_dict()
        .items()
    }
    vf_state = {
        k: v.cpu()
        for k, v in VocabFusionTransformer(
            arm="dual_cartesian_400",
            target_scale_id="8m",
            objective="oa_uniform",
            max_seq_len=32,
        )
        .state_dict()
        .items()
    }

    ref = _run_multimodal_design_suite(cond_state, star_state, vf_state)
    assert ref["aa20_ar_shuf"]["Delta_cal"] > 0.0
    assert "flow_geometry_recon_r2" in ref["star_chain"]

    weights_path = tmp_path / "design_weights.pt"
    torch.save({"cond": cond_state, "star": star_state, "vf": vf_state}, weights_path)

    port = _free_port()
    ws = 3
    mp.spawn(
        _gloo_multimodal_design_worker,
        args=(ws, port, str(weights_path), str(tmp_path)),
        nprocs=ws,
        join=True,
    )
    for rk in range(ws):
        rk_res = json.loads((tmp_path / f"rank_{rk}.json").read_text(encoding="utf-8"))
        _assert_nested_close(rk_res, ref, tol=1e-6, path=f"rank_{rk}")


# --------------------------------------------------------------------------- #
# 2. Controlled Multimodal 3D + Track-Bits + Pan-Modal B_ext Evaluators
# --------------------------------------------------------------------------- #


def _make_hairpin_cb(length: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    half = length // 2
    cb = np.zeros((length, 3), dtype=np.float32)
    for i in range(length):
        if i < half:
            cb[i] = [float(i) * 3.8, 0.0, float(rng.normal(0.0, 0.25))]
        else:
            cb[i] = [float(length - 1 - i) * 3.8, 5.4, float(rng.normal(0.0, 0.25))]
    return cb, np.ones(length, dtype=np.bool_)


def _make_packed_multimodal_store(n_doms: int = 19, seed: int = 33) -> PackedMultimodalStore:
    rng = np.random.default_rng(seed)
    recs: list[MultimodalDomainRecord] = []
    for i in range(n_doms):
        L = int(rng.integers(26, 40))
        seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=L))
        cb, cbm = _make_hairpin_cb(L, rng)
        tdi = discretize_local_3di_fallback(cb, cbm)
        geom = compute_backbone_geom_features(cb, cbm)
        recs.append(
            MultimodalDomainRecord(
                domain_id=f"d_{i}",
                sequence=seq,
                three_di=tdi,
                cb_coords=cb,
                cb_mask=cbm,
                geom_feats=geom,
                cath_h=f"1.10.{10 + (i % 4)}.10",
                cath_t=f"1.10.{10 + (i % 4)}",
            )
        )
    return PackedMultimodalStore.from_records(recs)


def _make_synthetic_megascale_payload(n_doms: int = 7, seed: int = 55) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    domains = []
    strata = ("de_novo_design", "unseen_fold_natural")
    for i in range(n_doms):
        L = int(rng.integers(24, 34))
        wt = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=L))
        cb, cbm = _make_hairpin_cb(L, rng)
        tdi = discretize_local_3di_fallback(cb, cbm)
        variants = [
            [p, wt[p], AA20[(AA20.index(wt[p]) + 3) % 20], float(rng.normal())]
            for p in range(0, min(14, L), 2)
        ]
        domains.append(
            {
                "wt_name": f"WT_{i}",
                "wildtype": wt,
                "length": L,
                "stratum": strata[i % 2],
                "three_di": tdi,
                "cb_coords": cb.tolist(),
                "cb_mask": cbm.tolist(),
                "variants": variants,
            }
        )
    return {"schema": "stage2_megascale_ddg", "domains": domains}


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 12)
        self.proj = nn.Linear(12, vocab_size)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        del use_cache
        logits = 2.2 * self.proj(self.emb(input_ids))
        logits[:, :, 29] = 40.0
        return logits


class _ToyMsaAdapter:
    def __init__(self, model: _ToyCausalLM) -> None:
        self.device = "cpu"
        self.dtype = "float32"
        self.backend = "synthetic_gloo_test"
        self.cls_id = 0
        self.gap_id = 1
        self.mask_id = 2
        self.aa_to_id = {aa: idx + 4 for idx, aa in enumerate(AA20)}
        self.model = model

    def _encode_msa(self, rows: list[str]) -> torch.Tensor:
        seq_len = len(rows[0])
        mat = np.full((len(rows), seq_len + 1), self.gap_id, dtype=np.int64)
        mat[:, 0] = self.cls_id
        for r_i, row in enumerate(rows):
            for c_i, ch in enumerate(row):
                mat[r_i, c_i + 1] = self.aa_to_id.get(ch, self.gap_id)
        return torch.as_tensor(mat, dtype=torch.long).unsqueeze(0)

    def _forward_msa_logits(self, tokens_3d: torch.Tensor) -> torch.Tensor:
        b, d, t = tokens_3d.shape
        row0 = self.model(tokens_3d[:, 0, :])  # (B, T, V)
        logits = row0.unsqueeze(1).repeat(1, d, 1, 1)
        if d > 1:
            for pos in range(1, t):
                hom_toks = tokens_3d[:, 1:, pos]
                for aa_id in self.aa_to_id.values():
                    frac = (hom_toks == aa_id).float().mean(dim=1)
                    logits[:, 0, pos, aa_id] += 2.5 * frac
        return logits


def _run_multimodal_and_panmodal_suite(
    ar_state: dict[str, torch.Tensor],
    mdm_state: dict[str, torch.Tensor],
    toy_state: dict[str, torch.Tensor],
) -> dict[str, Any]:
    store_uf = _make_packed_multimodal_store(n_doms=13, seed=33)
    store_uh = _make_packed_multimodal_store(n_doms=8, seed=44)
    store_tr = _make_packed_multimodal_store(n_doms=11, seed=55)
    ms_payload = _make_synthetic_megascale_payload(n_doms=7, seed=66)

    m_ar = MultiTrackProteinTransformer("0.5m", mode="joint_to_seq", objective="ar", max_seq_len=64).eval()
    m_ar.load_state_dict(ar_state)
    m_mdm = MultiTrackProteinTransformer("0.5m", mode="joint_to_seq", objective="mdm", max_seq_len=64).eval()
    m_mdm.load_state_dict(mdm_state)

    native_ar_shuf = evaluate_multimodal_split_native(
        m_ar,
        store_uf,
        objective="ar",
        use_structure=True,
        shuffle_structure=True,
        batch_size=4,  # 13 / 4 -> 4 batches across world_size=3
        precision="fp32_strict",
        n_draws=4,
        eval_seed=20261129,
        eval_temperature_calibration=True,
        cal_max_tokens=140,
    )
    native_mdm_shuf = evaluate_multimodal_split_native(
        m_mdm,
        store_uf,
        objective="mdm",
        use_structure=True,
        shuffle_structure=True,
        batch_size=4,
        precision="fp32_strict",
        n_draws=4,
        eval_seed=20261129,
        eval_temperature_calibration=True,
        cal_max_tokens=160,
    )
    seq2struct = evaluate_sequence_to_structure_readout(
        m_mdm,
        store_uf,
        batch_size=4,
        precision="fp32_strict",
    )
    megascale_sc = evaluate_multimodal_megascale(
        m_mdm,
        ms_payload,
        mode="struct_cond",
        objective="mdm",
        batch_size=4,
        precision="fp32_strict",
    )
    # Exercise reservoir subsampling (max_calibration_positions=128 < total tokens) across DDP ranks
    track_bits_mdm = evaluate_joint_to_seq_structure_track(
        m_mdm,
        unseen_fold_store=store_uf,
        unseen_homolog_store=store_uh,
        train_store=store_tr,
        max_train_domains=9,
        batch_size=4,
        precision="fp32_strict",
        eval_temperature_calibration=True,
        max_calibration_positions=128,
        eval_seed=20261129,
    )

    # Pan-modal MSA & Tag evaluators (7 records across 3 ranks -> LPT shard sizes [3, 2, 2])
    rng = np.random.default_rng(909)
    msa_recs: list[MSARecord] = []
    tag_recs: list[TagConditionRecord] = []
    regimes = ("psychrophilic", "mesophilic", "thermophilic", "hyperthermophilic")
    for idx in range(7):
        L = 22 + 3 * idx
        q = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=L))
        homs = tuple(
            "".join(
                ch if rng.random() < 0.55 else AA20[int(rng.integers(0, 20))]
                for ch in q
            )
            for _ in range(6)
        )
        neff = compute_msa_neff([q, *homs])
        msa_recs.append(
            MSARecord(
                record_id=f"msa_{idx}",
                sequence=q,
                homologs_aligned=homs,
                homologs_raw=homs,
                neff_full=neff,
                natural_stratum=assign_neff_stratum(neff),
                cath_t=f"1.20.{idx}",
            )
        )
        reg = regimes[idx % len(regimes)]
        shuf_reg = regimes[(idx + 2) % len(regimes)]
        tag_recs.append(
            TagConditionRecord(
                record_id=f"tag_{idx}",
                sequence=q,
                tag_modality="env_topt_tag",
                tag_value=f"{reg} ({15.0 + 20.0 * (idx % 4):.1f} C)",
                tag_stratum=reg,
                tag_shuffled_value=f"{shuf_reg} (85.0 C)",
            )
        )

    toy = _ToyCausalLM(vocab_size=32).eval()
    toy.load_state_dict(toy_state)
    msa_tr_ev = MSATransformerBExtEvaluator(_ToyMsaAdapter(toy), n_mlm15_draws=3, max_msa_depth=8, batch_size=2)
    msa_tr_res = evaluate_msa_b_ext_panel(
        msa_tr_ev, msa_recs, eval_seed=20261129, max_calibration_positions=1024
    )

    msa_causal_ev = MultiSeqCausalBExtEvaluator(
        model_id="dayhoff-3b-msa",
        model=toy,
        aa20_ids=list(range(4, 24)),
        bos_prefix_ids=[1],
        separator_ids=[2],
        budget_tokens=256,
        device="cpu",
        dtype="float32",
    )
    msa_causal_res = evaluate_msa_b_ext_panel(
        msa_causal_ev, msa_recs, eval_seed=20261129, max_calibration_positions=1024
    )

    tag_ev = GenericPrefixTagCausalBExtEvaluator(
        model_id="instructprotein",
        modality_subtype="env_topt_tag",
        model=toy,
        tokenizer=None,
        aa20_ids=list(range(4, 24)),
        encode_prefix_fn=lambda rec, mode: [1] if mode == "empty" else ([1, 2] if mode == "true" else [1, 3]),
        max_positions=128,
        device="cpu",
        dtype="float32",
    )
    tag_res = evaluate_tag_b_ext_panel(
        tag_ev, tag_recs, eval_seed=20261129, max_calibration_positions=1024
    )

    return {
        "native_ar_shuf": native_ar_shuf,
        "native_mdm_shuf": native_mdm_shuf,
        "seq2struct": seq2struct,
        "megascale_sc": megascale_sc,
        "track_bits_mdm": track_bits_mdm,
        "msa_tr_res": msa_tr_res,
        "msa_causal_res": msa_causal_res,
        "tag_res": tag_res,
    }


def _gloo_multimodal_and_panmodal_worker(
    rank: int,
    world_size: int,
    port: int,
    weights_path: str,
    out_dir: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        res = _run_multimodal_and_panmodal_suite(payload["ar"], payload["mdm"], payload["toy"])
        (Path(out_dir) / f"mm_rank_{rank}.json").write_text(json.dumps(res), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_ddp_gloo_equivalence_multimodal_track_bits_and_panmodal(tmp_path: Path) -> None:
    torch.manual_seed(20261208)
    ar_model = MultiTrackProteinTransformer("0.5m", mode="joint_to_seq", objective="ar", max_seq_len=64)
    mdm_model = MultiTrackProteinTransformer("0.5m", mode="joint_to_seq", objective="mdm", max_seq_len=64)
    # Sharpen heads slightly so temperature calibration exercises non-trivial T_opt != 1.0
    with torch.no_grad():
        ar_model.lm_head.weight.mul_(2.2)
        mdm_model.lm_head.weight.mul_(2.2)
        assert mdm_model.struct_3di_head is not None
        mdm_model.struct_3di_head.weight.mul_(2.4)
    ar_state = {k: v.cpu() for k, v in ar_model.state_dict().items()}
    mdm_state = {k: v.cpu() for k, v in mdm_model.state_dict().items()}
    toy_state = {k: v.cpu() for k, v in _ToyCausalLM(vocab_size=32).state_dict().items()}

    ref = _run_multimodal_and_panmodal_suite(ar_state, mdm_state, toy_state)
    assert ref["seq2struct"]["contact_head_sep_ge_6"]["n_domains"] > 0
    assert ref["track_bits_mdm"]["splits"]["unseen_fold"]["temperature_calibration"]["coverage_fraction"] < 1.0

    weights_path = tmp_path / "mm_weights.pt"
    torch.save({"ar": ar_state, "mdm": mdm_state, "toy": toy_state}, weights_path)

    port = _free_port()
    ws = 3
    mp.spawn(
        _gloo_multimodal_and_panmodal_worker,
        args=(ws, port, str(weights_path), str(tmp_path)),
        nprocs=ws,
        join=True,
    )
    for rk in range(ws):
        rk_res = json.loads((tmp_path / f"mm_rank_{rk}.json").read_text(encoding="utf-8"))
        _assert_nested_close(rk_res, ref, tol=1e-6, path=f"mm_rank_{rk}")


# --------------------------------------------------------------------------- #
# 3. Standalone Multi-Worker CLI Queue Dispatch Equivalence (CPU-only `-1,-1`)
# --------------------------------------------------------------------------- #


def test_standalone_track_bits_multi_worker_queue_equivalence(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    records: list[MultimodalDomainRecord] = []
    for t_i in range(5):
        topo = f"1.10.{200 + t_i}"
        for d_i in range(4):
            L = 28
            seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=L))
            cb, cbm = _make_hairpin_cb(L, rng)
            tdi = discretize_local_3di_fallback(cb, cbm)
            geom = compute_backbone_geom_features(cb, cbm)
            records.append(
                MultimodalDomainRecord(
                    domain_id=f"b_{t_i}_{d_i}",
                    sequence=seq,
                    three_di=tdi,
                    cb_coords=cb,
                    cb_mask=cbm,
                    geom_feats=geom,
                    cath_h=f"{topo}.10",
                    cath_t=topo,
                )
            )
    splits = build_fold_disjoint_multimodal_splits(records, unseen_fold_frac=0.2, unseen_homolog_frac=0.2, seed=77)
    bundle_dir = tmp_path / "mm_bundle"
    for s_name in ("train", "eval_train_sub", "eval_unseen_homolog", "eval_unseen_fold"):
        save_packed_multimodal_npz(bundle_dir / "splits" / f"{s_name}.npz", splits[s_name])
    atomic_write_json_with_sha256(
        bundle_dir / "bundle_manifest.json",
        {"schema": MULTIMODAL_BUNDLE_SCHEMA, "fold_disjointness_verified": True},
    )

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    for obj in ("ar", "mdm"):
        spec = MultimodalRunSpec(
            run_id=f"mm_joint_to_seq_{obj}_0p5m",
            mode="joint_to_seq",
            objective=obj,
            scale_id="0.5m",
            max_epochs=2,
            max_seq_len=64,
        )
        m = MultiTrackProteinTransformer("0.5m", mode="joint_to_seq", objective=obj, max_seq_len=64)
        torch.save(
            {"run_spec": spec.to_dict(), "model_state_dict": m.state_dict(), "epoch": 2},
            ckpt_dir / f"{spec.run_id}_final.pt",
        )

    out_serial = tmp_path / "out_serial"
    out_parallel = tmp_path / "out_parallel"
    common_args = [
        "--family",
        "joint_to_seq",
        "--multimodal-bundle",
        str(bundle_dir),
        "--checkpoints-dir",
        str(ckpt_dir),
        "--device",
        "cpu",
        "--precision",
        "fp32_strict",
        "--batch-size",
        "4",
        "--max-train-domains",
        "8",
    ]
    assert eval_multimodal_output_track_bits.main([*common_args, "--out-dir", str(out_serial), "--no-multi-gpu"]) == 0
    assert (
        eval_multimodal_output_track_bits.main([*common_args, "--out-dir", str(out_parallel), "--gpus=-1,-1"]) == 0
    )

    sum_s = json.loads((out_serial / "track_bits_summary_joint_to_seq.json").read_text(encoding="utf-8"))
    sum_p = json.loads((out_parallel / "track_bits_summary_joint_to_seq.json").read_text(encoding="utf-8"))
    _assert_nested_close(sum_p, sum_s, tol=1e-6, path="summary")


def _make_full_tiny_mm_bundle(bundle_dir: Path, *, seed: int = 88) -> Multimodal3DBundle:
    rng = np.random.default_rng(seed)
    records: list[MultimodalDomainRecord] = []
    for t_i in range(5):
        topo = f"1.10.{300 + t_i}"
        for d_i in range(4):
            L = 28
            seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=L))
            cb, cbm = _make_hairpin_cb(L, rng)
            tdi = discretize_local_3di_fallback(cb, cbm)
            geom = compute_backbone_geom_features(cb, cbm)
            records.append(
                MultimodalDomainRecord(
                    domain_id=f"dom_{t_i}_{d_i}",
                    sequence=seq,
                    three_di=tdi,
                    cb_coords=cb,
                    cb_mask=cbm,
                    geom_feats=geom,
                    cath_h=f"{topo}.10",
                    cath_t=topo,
                )
            )
    splits = build_fold_disjoint_multimodal_splits(records, unseen_fold_frac=0.2, unseen_homolog_frac=0.2, seed=seed)
    for s_name in ("train", "eval_train_sub", "eval_unseen_homolog", "eval_unseen_fold"):
        save_packed_multimodal_npz(bundle_dir / "splits" / f"{s_name}.npz", splits[s_name])

    bench_dir = bundle_dir / "benchmarks"
    ms_payload = _make_synthetic_megascale_payload(n_doms=3, seed=seed + 1)
    ms_payload["decontamination"] = {"policy": "strict_test", "verified_zero_overlap": True, "n_post_filter": 3}
    atomic_write_gzip_json(bench_dir / "megascale_ddg.json.gz", ms_payload)

    wt_pg = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=28))
    pg_vars = [[f"{wt_pg[p]}{p + 1}{AA20[(AA20.index(wt_pg[p]) + 2) % 20]}", float(rng.normal())] for p in range(6)]
    atomic_write_gzip_json(
        bench_dir / "proteingym_substitutions.json.gz",
        {
            "schema": "stage2_proteingym_substitutions",
            "decontamination": {"policy": "strict_test", "verified_zero_overlap": True, "n_post_filter": 1},
            "assays": [
                {
                    "dms_id": "PG_0",
                    "cluster_id": "C0",
                    "wildtype": wt_pg,
                    "length": 28,
                    "fold_stratum": "unseen_fold",
                    "in_milestone_subset": True,
                    "variants": pg_vars,
                }
            ],
        },
    )
    ct_rec = splits["eval_unseen_fold"][0]
    np.savez_compressed(
        bench_dir / "unseen_fold_contacts.npz",
        **{
            f"cb_{ct_rec.domain_id}": ct_rec.cb_coords,
            f"mask_{ct_rec.domain_id}": ct_rec.cb_mask,
            f"three_di_{ct_rec.domain_id}": encode_3di_sequence(ct_rec.three_di),
        },
    )
    atomic_write_json_with_sha256(
        bench_dir / "unseen_fold_contacts_meta.json",
        {
            "schema": "multimodal_unseen_fold_contacts_v1",
            "n_domains": 1,
            "domains": [
                {
                    "domain_id": ct_rec.domain_id,
                    "sequence": ct_rec.sequence,
                    "length": ct_rec.length,
                    "cath_superfamily": ct_rec.cath_h,
                    "cath_topology": ct_rec.cath_t,
                }
            ],
        },
    )
    atomic_write_json_with_sha256(
        bundle_dir / "bundle_manifest.json",
        {"schema": MULTIMODAL_BUNDLE_SCHEMA, "fold_disjointness_verified": True},
    )
    return Multimodal3DBundle(bundle_dir)


def _gloo_ddp_train_eval_worker(rank: int, world_size: int, port: int, bundle_dir_str: str, out_dir_str: str) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        out_root = Path(out_dir_str)
        mm_spec = MultimodalRunSpec(
            run_id="ddp_mm_joint_oa_0p5m",
            mode="joint_to_seq",
            objective="mdm",
            scale_id="0.5m",
            max_epochs=1,
            eval_epochs=(1,),
            batch_size=4,
            max_seq_len=64,
            precision="fp32_strict",
        )
        execute_multimodal_run(
            mm_spec,
            Path(bundle_dir_str),
            out_root / "mm_ddp",
            device="cpu",
            run_init_eval=True,
            eval_batch_size=4,
            n_eval_draws=2,
            loo_probes=2,
            install_signal_handlers=False,
        )

        mini_s1 = build_mini_synthetic_gt_bundle_in_memory(
            n_train=18, n_eval=10, seq_len=24, m_families=6, seed=91
        )
        s1_spec = S1MultimodalRunSpec(
            run_id="ddp_s1_4_decoupled",
            suite="s1_4_decoupled",
            pool_kind="synthetic_gt_100m",
            objective="oa_uniform",
            scale_id="0.5m",
            max_epochs=1,
            eval_epochs=(1,),
            decoupled_arm="read_write_decoupled",
            batch_size=4,
            precision="fp32_strict",
        )
        execute_s1_multimodal_run(
            s1_spec,
            mini_s1,
            out_root / "s1_ddp",
            device="cpu",
            eval_draws=2,
            install_signal_handlers=False,
        )
    finally:
        dist.destroy_process_group()


def test_ddp_gloo_trainers_and_rescore_panmodal_clis(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "full_mm_bundle"
    _make_full_tiny_mm_bundle(bundle_dir)

    port = _free_port()
    ws = 3
    mp.spawn(
        _gloo_ddp_train_eval_worker,
        args=(ws, port, str(bundle_dir), str(tmp_path)),
        nprocs=ws,
        join=True,
    )

    mm_receipt = json.loads((tmp_path / "mm_ddp/runs/ddp_mm_joint_oa_0p5m.json").read_text(encoding="utf-8"))
    assert mm_receipt["status"] == "complete"
    assert "seq_to_struct_readout" in mm_receipt["final_eval"]
    assert "proteingym_milestone" in mm_receipt["final_eval"]
    assert "megascale" in mm_receipt["final_eval"]
    assert "contacts" in mm_receipt["final_eval"]

    s1_receipt = json.loads((tmp_path / "s1_ddp/runs/ddp_s1_4_decoupled.json").read_text(encoding="utf-8"))
    assert s1_receipt["status"] == "complete"
    assert "flow_recon_rmse" in s1_receipt["final_eval"]["decoupled_write"]

    # Add a second checkpoint so rescore_multimodal_checkpoints exercises 2-worker queue dispatch
    ckpt_dir = tmp_path / "mm_ddp/checkpoints"
    spec2 = MultimodalRunSpec(
        run_id="ddp_mm_struct_cond_ar_0p5m",
        mode="struct_cond",
        objective="ar",
        scale_id="0.5m",
        max_epochs=1,
        max_seq_len=64,
    )
    m2 = MultiTrackProteinTransformer("0.5m", mode="struct_cond", objective="ar", max_seq_len=64)
    torch.save(
        {"run_spec": spec2.to_dict(), "model_state_dict": m2.state_dict(), "epoch": 1},
        ckpt_dir / f"{spec2.run_id}_final.pt",
    )

    rescore_s = tmp_path / "rescore_serial"
    rescore_p = tmp_path / "rescore_parallel"
    r_args = [
        "--bundle-dir",
        str(bundle_dir),
        "--checkpoints-dir",
        str(ckpt_dir),
        "--device",
        "cpu",
        "--precision",
        "fp32_strict",
        "--batch-size",
        "4",
        "--n-eval-draws",
        "2",
        "--loo-probes",
        "2",
        "--max-train-domains",
        "8",
    ]
    assert rescore_multimodal_checkpoints.main([*r_args, "--out-dir", str(rescore_s), "--no-multi-gpu"]) == 0
    assert rescore_multimodal_checkpoints.main([*r_args, "--out-dir", str(rescore_p), "--gpus=-1,-1"]) == 0
    r_sum_s = json.loads((rescore_s / "rescore_summary.json").read_text(encoding="utf-8"))
    r_sum_p = json.loads((rescore_p / "rescore_summary.json").read_text(encoding="utf-8"))
    assert r_sum_p["n_checkpoints_scored"] == 2
    for row_p, row_s in zip(r_sum_p["runs"], r_sum_s["runs"]):
        _assert_nested_close(row_p, row_s, tol=1e-6, path=f"rescore.{row_s['run_id']}")

    # Verify run_panmodal_b_ext_audit CLI accepts --gpus / --no-multi-gpu and summarizes cleanly
    pan_out = tmp_path / "panmodal_out"
    run_panmodal_b_ext_audit.main(["--out-dir", str(pan_out), "--summarize-only", "--no-multi-gpu"])
    assert (pan_out / "panmodal_b_ext_summary.json").is_file()

