"""Multi-process Gloo equivalence tests (`world_size=1` vs `world_size=3`) for core DDP evaluators."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import socket
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.capability.s3_4_nextgen.evaluate_open_sota_panel import _wrap_nextgen_ckpt_as_evaluator
from scripts.capability.s3_4_nextgen.evaluate_stage3_flagship_endgame import (
    _evaluate_nextgen_open_audit_split_ddp,
    evaluate_domainome_pillar,
    evaluate_full_217_proteingym,
    evaluate_megascale_cross_family_ridge,
    load_domainome_domains,
)
from src.capability.architectures.evaluation import evaluate_pure_random_capacity
from src.capability.open_model_audit.cohort import AuditSequenceRecord
from src.capability.open_model_audit.evaluators import (
    _extract_calibration_context,
    _strip_private_arrays,
)
from src.capability.s3_4_nextgen import (
    NextGenRunSpec,
    PureSeqNextGenModel,
    build_nextgen_architecture_spec,
)
from src.capability.supply_demand.evaluation import (
    evaluate_megascale_ddg,
    evaluate_split_loo,
    evaluate_split_native,
    evaluate_unseen_fold_contacts,
)
from src.capability.supply_demand.objectives import PackedSequenceStore

AA20_STR = "ACDEFGHIKLMNPQRSTVWY"


def _free_port() -> int:
    rng = np.random.default_rng()
    for _ in range(50):
        cand = int(rng.integers(20000, 48000))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", cand))
                return cand
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_variable_store(seed: int = 123, n_seq: int = 17) -> PackedSequenceStore:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(18, 53, size=n_seq, dtype=np.int32)
    chunks = [rng.integers(0, 20, size=int(ln), dtype=np.uint8) for ln in lengths]
    offsets = np.zeros(n_seq + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    return PackedSequenceStore(
        tokens_flat=np.concatenate(chunks, axis=0),
        offsets=offsets,
        lengths=lengths,
    )


def _assert_nested_close(a: Any, b: Any, *, tol: float = 1e-6, path: str = "root") -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        skip_keys = {"eval_wall_sec", "wall_sec"}
        assert set(a.keys()) - skip_keys == set(b.keys()) - skip_keys, f"Key mismatch at {path}: {a.keys()} vs {b.keys()}"
        for k in sorted(set(a.keys()) - skip_keys):
            _assert_nested_close(a[k], b[k], tol=tol, path=f"{path}.{k}")
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"Length mismatch at {path}: {len(a)} vs {len(b)}"
        for i, (va, vb) in enumerate(zip(a, b)):
            _assert_nested_close(va, vb, tol=tol, path=f"{path}[{i}]")
        return
    if isinstance(a, (float, int, np.floating, np.integer)) and isinstance(b, (float, int, np.floating, np.integer)):
        if isinstance(a, bool) or isinstance(b, bool):
            assert bool(a) is bool(b), f"Bool mismatch at {path}: {a} vs {b}"
            return
        fa, fb = float(a), float(b)
        if np.isnan(fa) and np.isnan(fb):
            return
        assert abs(fa - fb) < tol, f"Numeric mismatch at {path}: {fa} vs {fb} (diff={abs(fa - fb)})"
        return
    assert a == b, f"Value mismatch at {path}: {a!r} vs {b!r}"


def _build_fixtures(root: Path) -> dict[str, Any]:
    torch.manual_seed(20261207)
    arch = build_nextgen_architecture_spec("pure_seq_nextgen_engram_2x", "0.5m", engram_multiplier=0.1)
    spec = NextGenRunSpec(
        run_id="s3_4_ddp_test_mlm_15",
        stage="stage1_synthetic",
        pool_type="pure_random",
        architecture=arch,
        objective="mlm_15",
        max_epochs=2,
        batch_size=8,
        grad_accum_steps=1,
        max_seq_len=512,
    )
    model = PureSeqNextGenModel(arch, objective="mlm_15", max_seq_len=512, gradient_checkpointing=False)
    ckpt_path = root / "model_mlm.pt"
    torch.save(
        {
            "schema": "s3_4_nextgen_ckpt",
            "run_id": spec.run_id,
            "run_spec": spec.to_dict(),
            "epoch": 2,
            "global_step": 10,
            "tokens_seen": 1000,
            "wall_sec": 1.0,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    # MegaScale payload with skewed lengths/variant counts across 3 strata (7 domains total -> uneven on ws=3)
    rng = np.random.default_rng(77)
    ms_domains: list[dict[str, Any]] = []
    for s_idx, s_tag in enumerate(("seen_pool_natural", "unseen_fold_natural", "de_novo_design")):
        n_d = 3 if s_idx == 0 else 2
        for j in range(n_d):
            ln = 34 + 7 * j + 3 * s_idx
            wt = "".join(AA20_STR[int(x)] for x in rng.integers(0, 20, size=ln))
            n_v = 6 + 3 * j
            variants = []
            for k in range(n_v):
                pos0 = (k * 3 + j) % ln
                orig_ch = wt[pos0]
                mut_ch = AA20_STR[(AA20_STR.index(orig_ch) + 1 + (k % 5)) % 20]
                variants.append([pos0, orig_ch, mut_ch, float(-0.25 * (k + 1) + 0.1 * j)])
            ms_domains.append(
                {
                    "name": f"{s_tag}_{j}",
                    "stratum": s_tag,
                    "wildtype": wt,
                    "variants": variants,
                }
            )
    ms_path = root / "megascale.json"
    ms_path.write_text(json.dumps({"domains": ms_domains}), encoding="utf-8")

    # 5 variable-length contact domains (`L in 36..48`, guaranteed sep>=24 contacts)
    ct_domains: list[dict[str, Any]] = []
    for c_i in range(5):
        ln = 36 + 3 * c_i
        seq = "".join(AA20_STR[int(x)] for x in rng.integers(0, 20, size=ln))
        cb = rng.normal(0.0, 7.5, size=(ln, 3)).astype(np.float32)
        cb[28 + c_i] = cb[2] + np.array([4.2, 0.0, 0.0], dtype=np.float32)
        cb[30 + c_i] = cb[4] + np.array([5.1, 0.0, 0.0], dtype=np.float32)
        mask = np.ones(ln, dtype=np.bool_)
        mask[0] = False
        ct_domains.append(
            {
                "domain_id": f"ct_{c_i}",
                "sequence": seq,
                "cath_h": f"1.10.{c_i + 1}.10",
                "cb_coords": cb.tolist(),
                "cb_mask": mask.tolist(),
            }
        )
    ct_path = root / "contacts.json"
    ct_path.write_text(json.dumps(ct_domains), encoding="utf-8")

    # Domainome cohort: 4 family groups, 7 domains (skewed across ws=3)
    dm_doms = []
    for d_i in range(7):
        ln = 32 + 4 * d_i
        wt_d = "".join(AA20_STR[int(x)] for x in rng.integers(0, 20, size=ln))
        v_list = []
        for k in range(7 + (d_i % 3)):
            pos1 = (k * 2) % ln + 1
            orig_ch = wt_d[pos1 - 1]
            m_ch = AA20_STR[(AA20_STR.index(orig_ch) + 3) % 20]
            v_list.append({"position": pos1, "mutant": m_ch, "target": float(-0.18 * (k + 1) + 0.05 * d_i)})
        dm_doms.append(
            {
                "name": f"DOM_{d_i}",
                "group": f"grp_{d_i % 4}",
                "wildtype": wt_d,
                "variants": v_list,
            }
        )
    dm_path = root / "domainome.json"
    dm_path.write_text(json.dumps({"domains": dm_doms}), encoding="utf-8")

    # Full ProteinGym CSV fixture: 4 assays (3 UniProt clusters, including 1 long >512 AA + multi-mutants)
    pg_dir = root / "pg_dms"
    pg_dir.mkdir(parents=True, exist_ok=True)
    ref_csv = root / "DMS_substitutions.csv"
    assay_specs = [
        ("ASSAY_A1", "UP_1", 56, "Stability", "Low"),
        ("ASSAY_A2", "UP_1", 72, "Binding", "Medium"),
        ("ASSAY_B1", "UP_2", 64, "Activity", "High"),
        ("ASSAY_LONG", "UP_3", 560, "OrganismalFitness", "Medium"),
    ]
    with ref_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["DMS_id", "DMS_filename", "UniProt_ID", "target_seq", "coarse_selection_type", "MSA_Neff_L_category"])
        for aid, uid, ln, ctype, msa_cat in assay_specs:
            wt_s = "".join(AA20_STR[(i + len(aid)) % 20] for i in range(ln))
            w.writerow([aid, f"{aid}.csv", uid, wt_s, ctype, msa_cat])
            with (pg_dir / f"{aid}.csv").open("w", encoding="utf-8", newline="") as afh:
                aw = csv.writer(afh)
                aw.writerow(["mutant", "DMS_score"])
                for k in range(7):
                    pos1 = max(1, ln - 14 + k * 2)
                    oc = wt_s[pos1 - 1]
                    mc = "W" if oc != "W" else "A"
                    aw.writerow([f"{oc}{pos1}{mc}", f"{-0.22 * (k + 1):.4f}"])
                p1, p2 = 3, ln - 2
                m1 = "Y" if wt_s[p1 - 1] != "Y" else "G"
                m2 = "F" if wt_s[p2 - 1] != "F" else "V"
                aw.writerow([f"{wt_s[p1 - 1]}{p1}{m1}:{wt_s[p2 - 1]}{p2}{m2}", "-1.4200"])

    # Pure random sequences (`N=19`, `L=24` -> 5 canonical batches at batch_size=4, uneven across ws=3)
    pr_seqs = rng.integers(0, 20, size=(19, 24), dtype=np.uint8)
    np.save(root / "pure_random.npy", pr_seqs)

    # Audit records for Pillar 1 (`seen` + `unseen_fold`)
    audit_seen = []
    audit_uf = []
    for idx in range(11):
        ln_s = 22 + (idx * 3) % 19
        seq_s = "".join(AA20_STR[int(x)] for x in rng.integers(0, 20, size=ln_s))
        audit_seen.append(
            {
                "record_id": f"seen_{idx}",
                "sequence": seq_s,
                "cath_h": f"1.10.{idx % 4}.10",
                "cath_t": f"1.10.{idx % 4}",
            }
        )
        ln_u = 24 + (idx * 5) % 21
        seq_u = "".join(AA20_STR[int(x)] for x in rng.integers(0, 20, size=ln_u))
        audit_uf.append(
            {
                "record_id": f"uf_{idx}",
                "sequence": seq_u,
                "cath_h": f"2.40.{idx % 4}.10",
                "cath_t": f"2.40.{idx % 4}",
            }
        )
    (root / "audit_records.json").write_text(
        json.dumps({"seen": audit_seen, "uf": audit_uf}),
        encoding="utf-8",
    )

    return {
        "ckpt_path": str(ckpt_path),
        "ms_path": str(ms_path),
        "ct_path": str(ct_path),
        "dm_path": str(dm_path),
        "pg_ref_csv": str(ref_csv),
        "pg_dir": str(pg_dir),
        "pr_path": str(root / "pure_random.npy"),
        "audit_path": str(root / "audit_records.json"),
    }


def _load_audit_recs(raw_list: list[dict[str, str]], split_tag: str) -> list[AuditSequenceRecord]:
    return [
        AuditSequenceRecord(
            record_id=r["record_id"],
            accession=r["record_id"],
            sequence=r["sequence"],
            seq_len=len(r["sequence"]),
            seq_sha256="",
            split=split_tag,
            sub_stratum=split_tag,
            source_db="test",
            cath_h=r["cath_h"],
            cath_t=r["cath_t"],
            cluster_size=None,
            depth_bucket=None,
            created_date="",
        )
        for r in raw_list
    ]


def _run_all_core_evaluators(paths: dict[str, str]) -> dict[str, Any]:
    ckpt = torch.load(paths["ckpt_path"], map_location="cpu", weights_only=False)
    r_spec = NextGenRunSpec.from_dict(ckpt["run_spec"])
    model = PureSeqNextGenModel(
        r_spec.architecture,
        r_spec.objective,
        max_seq_len=512,
        gradient_checkpointing=False,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    store = _make_variable_store(seed=123, n_seq=17)
    ms_payload = json.loads(Path(paths["ms_path"]).read_text(encoding="utf-8"))
    ct_raw = json.loads(Path(paths["ct_path"]).read_text(encoding="utf-8"))
    ct_domains = [
        {
            **d,
            "cb_coords": np.asarray(d["cb_coords"], dtype=np.float32),
            "cb_mask": np.asarray(d["cb_mask"], dtype=np.bool_),
        }
        for d in ct_raw
    ]
    dm_domains = load_domainome_domains(Path(paths["dm_path"]))
    pr_seqs = np.load(paths["pr_path"])
    audit_doc = json.loads(Path(paths["audit_path"]).read_text(encoding="utf-8"))
    seen_recs = _load_audit_recs(audit_doc["seen"], "seen_train_sub")
    uf_recs = _load_audit_recs(audit_doc["uf"], "unseen_fold")

    split_native = evaluate_split_native(
        model,
        store,
        objective="mlm_15",
        batch_size=4,
        precision="fp32",
        n_draws=3,
        eval_temperature_calibration=True,
        cal_max_tokens=96,
    )
    split_loo = evaluate_split_loo(
        model,
        store,
        objective="mlm_15",
        batch_size=4,
        precision="fp32",
        n_probes=5,
    )
    ms_ddg = evaluate_megascale_ddg(
        model,
        ms_payload,
        objective="mlm_15",
        batch_size=8,
        precision="fp32",
    )
    ms_ridge = evaluate_megascale_cross_family_ridge(
        model,
        ms_payload,
        device=torch.device("cpu"),
        dtype=torch.float32,
        batch_size=8,
    )
    uf_contacts = evaluate_unseen_fold_contacts(
        model,
        ct_domains,
        objective="mlm_15",
        batch_size=16,
        precision="fp32",
    )
    pure_rand = evaluate_pure_random_capacity(
        model,
        pr_seqs,
        objective="mlm_15",
        batch_size=4,
        precision="fp32",
    )
    attnres_diag = model.architecture_diagnostics().get("attnres_eval")
    domainome = evaluate_domainome_pillar(
        model,
        dm_domains,
        device=torch.device("cpu"),
        dtype=torch.float32,
        batch_size=8,
        eval_ridge_probe=True,
    )
    pg_217 = evaluate_full_217_proteingym(
        model,
        dms_ref_csv=Path(paths["pg_ref_csv"]),
        dms_dir=Path(paths["pg_dir"]),
        bundle_pg=None,
        device=torch.device("cpu"),
        dtype=torch.float32,
        batch_size=6,
    )
    p1_seen = _evaluate_nextgen_open_audit_split_ddp(
        model,
        r_spec.run_id,
        seen_recs,
        device=torch.device("cpu"),
        dtype=torch.float32,
        batch_size=4,
        n_mlm15_draws=3,
        n_loo_probes=4,
        eval_seed=20261203,
        calibration_context=None,
    )
    cal_ctx = _extract_calibration_context(p1_seen)
    p1_uf = _evaluate_nextgen_open_audit_split_ddp(
        model,
        r_spec.run_id,
        uf_recs,
        device=torch.device("cpu"),
        dtype=torch.float32,
        batch_size=4,
        n_mlm15_draws=3,
        n_loo_probes=4,
        eval_seed=20261207,
        calibration_context=cal_ctx,
    )

    return _strip_private_arrays(
        {
            "split_native": split_native,
            "split_loo": split_loo,
            "ms_ddg": ms_ddg,
            "ms_ridge": ms_ridge,
            "uf_contacts": uf_contacts,
            "pure_rand": pure_rand,
            "attnres_diag": attnres_diag,
            "domainome": domainome,
            "pg_217": pg_217,
            "p1_seen": p1_seen,
            "p1_uf": p1_uf,
        }
    )


def _gloo_eval_worker(rank: int, world_size: int, port: int, paths: dict[str, str], out_json: str) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        res = _run_all_core_evaluators(paths)
        # Verify every rank received identical broadcasted/reduced dictionaries
        gathered = [None] * world_size
        dist.all_gather_object(gathered, res)
        if rank == 0:
            Path(out_json).write_text(json.dumps({"ranks": gathered}), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_core_evaluators_world_size_1_vs_3_gloo_equivalence(tmp_path: Path) -> None:
    paths = _build_fixtures(tmp_path)

    # 1. Single-process reference (`world_size=1`)
    ref_ws1 = _run_all_core_evaluators(paths)

    # Also cross-check Pillar 1 DDP helper against `MaskedLMOpenEvaluator.evaluate_sequence_split`
    audit_doc = json.loads(Path(paths["audit_path"]).read_text(encoding="utf-8"))
    seen_recs = _load_audit_recs(audit_doc["seen"], "seen_train_sub")
    uf_recs = _load_audit_recs(audit_doc["uf"], "unseen_fold")
    ev_open = _wrap_nextgen_ckpt_as_evaluator(Path(paths["ckpt_path"]), device="cpu", dtype="float32")
    open_seen = ev_open.evaluate_sequence_split(
        seen_recs,
        batch_size=4,
        n_mlm15_draws=3,
        n_loo_probes=4,
        n_mdm_strata=0,
        eval_seed=20261203,
        calibration_context=None,
    )
    open_uf = ev_open.evaluate_sequence_split(
        uf_recs,
        batch_size=4,
        n_mlm15_draws=3,
        n_loo_probes=4,
        n_mdm_strata=0,
        eval_seed=20261207,
        calibration_context=_extract_calibration_context(open_seen),
    )
    for k_readout in ("mlm_15", "loo"):
        _assert_nested_close(
            ref_ws1["p1_seen"][k_readout],
            _strip_private_arrays(open_seen[k_readout]),
            tol=1e-6,
            path=f"open_seen.{k_readout}",
        )
        _assert_nested_close(
            ref_ws1["p1_uf"][k_readout],
            _strip_private_arrays(open_uf[k_readout]),
            tol=1e-6,
            path=f"open_uf.{k_readout}",
        )

    # 2. 3-rank Gloo distributed execution (`world_size=3`)
    port = _free_port()
    out_json = tmp_path / "ws3_out.json"
    ws = 3
    mp.spawn(
        _gloo_eval_worker,
        args=(ws, port, paths, str(out_json)),
        nprocs=ws,
        join=True,
    )
    ws3_ranks = json.loads(out_json.read_text(encoding="utf-8"))["ranks"]
    assert len(ws3_ranks) == ws
    for rk in range(ws):
        _assert_nested_close(ref_ws1, ws3_ranks[rk], tol=1e-6, path=f"ws1_vs_ws3_rank{rk}")


def _run_subword_and_gen_evaluators(sub_paths: dict[str, str], *, is_ws3: bool = False) -> dict[str, Any]:
    from scripts.capability.s3_4_nextgen.evaluate_stage3_flagship_endgame import (
        sample_entropy_guided_cosine_mlm,
    )
    from src.capability.supply_demand.generation_eval import (
        sample_unconditional_iterative_unmasking,
        score_sequences_native_likelihood,
    )
    from src.capability.supply_demand.model import VariableLengthProteinTransformer
    from src.capability.supply_demand.spec import ScaleSpec
    from src.capability.supply_demand.vocab_natural import (
        NaturalProteinTokenizer,
        SubwordSequenceStore,
        evaluate_subword_megascale_ddg,
        evaluate_subword_three_tier_bits_per_aa,
        extract_subword_residue_layerwise_hidden_states,
        score_whole_sequence_log_likelihood,
    )

    payload = json.loads(Path(sub_paths["payload_json"]).read_text(encoding="utf-8"))
    tok = NaturalProteinTokenizer.from_dict(payload["tokenizer"])
    seqs: list[str] = payload["seqs"]
    ms_data = payload["ms_data"]

    tiny_spec = ScaleSpec("tiny", 100_000, 2, 32, 2, 64, 1e-3, 16)
    sub_model = VariableLengthProteinTransformer(
        tiny_spec,
        "mlm_15",
        max_seq_len=64,
        input_vocab_size=tok.input_vocab_size,
        output_vocab_size=tok.output_vocab_size,
    )
    sub_model.load_state_dict(torch.load(sub_paths["sub_ckpt"], map_location="cpu", weights_only=False))
    sub_model.eval()

    store = SubwordSequenceStore.from_sequences(seqs, tok)
    tt = evaluate_subword_three_tier_bits_per_aa(
        sub_model,
        train_sub_store=store,
        unseen_homolog_store=store,
        unseen_fold_store=store,
        tokenizer=tok,
        objective="mlm_15",
        batch_size=3,
        precision="fp32_strict",
        n_draws=2,
    )
    ll_vec = score_whole_sequence_log_likelihood(
        sub_model,
        seqs[:7],
        tok,
        objective="mlm_15",
        batch_size=3,
        precision="fp32_strict",
        mdm_draws=2,
    ).tolist()
    sub_ms = evaluate_subword_megascale_ddg(
        sub_model,
        ms_data,
        tok,
        objective="mlm_15",
        batch_size=3,
        precision="fp32_strict",
        mdm_draws=2,
    )
    sub_h = extract_subword_residue_layerwise_hidden_states(
        sub_model,
        seqs[:5],
        tok,
        objective="mlm_15",
        batch_size=2,
        precision="fp32_strict",
    )
    sub_h_checksums = [float(np.sum(arr, dtype=np.float64)) for seq_taps in sub_h for arr in seq_taps]

    ckpt_ng = torch.load(sub_paths["ng_ckpt"], map_location="cpu", weights_only=False)
    r_spec = NextGenRunSpec.from_dict(ckpt_ng["run_spec"])
    ng_model = PureSeqNextGenModel(
        r_spec.architecture,
        r_spec.objective,
        max_seq_len=128,
        gradient_checkpointing=False,
    )
    ng_model.load_state_dict(ckpt_ng["model_state_dict"], strict=True)
    ng_model.eval()

    native_liks = score_sequences_native_likelihood(
        ng_model,
        seqs[:9],
        objective="mlm_15",
        batch_size=4,
        precision="fp32",
        n_draws=3,
        eval_seed=20261207,
    )
    out: dict[str, Any] = {
        "subword_three_tier": tt,
        "subword_ll_vec": ll_vec,
        "subword_ms": sub_ms,
        "subword_h_checksums": sub_h_checksums,
        "native_liks": native_liks,
    }
    if is_ws3:
        gen_unmask = sample_unconditional_iterative_unmasking(
            ng_model,
            [20, 22, 24, 21, 23, 19, 25],
            objective="mlm_15",
            n_steps=3,
            gibbs_steps=1,
            batch_size=2,
            precision="fp32",
            seed=999,
        )
        gen_cos = sample_entropy_guided_cosine_mlm(
            ng_model,
            [20, 22, 24, 21, 23, 19, 25],
            n_unmask_steps=3,
            gibbs_steps=1,
            batch_size=2,
            dtype=torch.float32,
            seed=999,
        )
        out["gen_unmask_seqs"] = [r["sequence"] for r in gen_unmask]
        out["gen_cos_seqs"] = [r["sequence"] for r in gen_cos]
    return out


def _gloo_subword_worker(rank: int, world_size: int, port: int, sub_paths: dict[str, str], out_json: str) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        res = _run_subword_and_gen_evaluators(sub_paths, is_ws3=True)
        gathered = [None] * world_size
        dist.all_gather_object(gathered, res)
        if rank == 0:
            Path(out_json).write_text(json.dumps({"ranks": gathered}), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_subword_and_generation_world_size_1_vs_3_gloo_equivalence(tmp_path: Path) -> None:
    from src.capability.supply_demand.model import VariableLengthProteinTransformer
    from src.capability.supply_demand.spec import ScaleSpec
    from src.capability.supply_demand.vocab_natural import train_protein_bpe_tokenizer

    rng = np.random.default_rng(314)
    seqs = [
        "".join(AA20_STR[int(c)] for c in rng.integers(0, 20, size=24 + (i % 11)))
        for i in range(11)
    ]
    tok = train_protein_bpe_tokenizer(seqs * 3, target_vocab_size=48, mode="bpe1024", seed=5)
    tiny_spec = ScaleSpec("tiny", 100_000, 2, 32, 2, 64, 1e-3, 16)
    torch.manual_seed(42)
    sub_model = VariableLengthProteinTransformer(
        tiny_spec,
        "mlm_15",
        max_seq_len=64,
        input_vocab_size=tok.input_vocab_size,
        output_vocab_size=tok.output_vocab_size,
    )
    sub_ckpt = tmp_path / "sub_model.pt"
    torch.save(sub_model.state_dict(), sub_ckpt)

    ms_data = {
        "domains": [
            {
                "domain_id": f"d_{d_i}",
                "stratum": "unseen_fold_natural" if d_i % 2 == 0 else "seen_pool_natural",
                "wt_seq": seqs[d_i],
                "variants": [
                    {
                        "pos": k,
                        "mut": AA20_STR[(AA20_STR.index(seqs[d_i][k]) + 2) % 20],
                        "ddg": float(-0.15 * (k + 1) + 0.05 * d_i),
                    }
                    for k in range(5)
                ],
            }
            for d_i in range(4)
        ]
    }
    payload_json = tmp_path / "sub_payload.json"
    payload_json.write_text(
        json.dumps({"tokenizer": tok.to_dict(), "seqs": seqs, "ms_data": ms_data}),
        encoding="utf-8",
    )

    arch = build_nextgen_architecture_spec("pure_seq_nextgen_engram_2x", "0.5m", engram_multiplier=0.1)
    spec = NextGenRunSpec(
        run_id="s3_4_gen_ddp_test",
        stage="stage1_synthetic",
        pool_type="pure_random",
        architecture=arch,
        objective="mlm_15",
        max_epochs=1,
        batch_size=4,
        grad_accum_steps=1,
        max_seq_len=128,
    )
    ng_model = PureSeqNextGenModel(arch, objective="mlm_15", max_seq_len=128, gradient_checkpointing=False)
    ng_ckpt = tmp_path / "ng_model.pt"
    torch.save({"run_spec": spec.to_dict(), "model_state_dict": ng_model.state_dict()}, ng_ckpt)

    sub_paths = {
        "payload_json": str(payload_json),
        "sub_ckpt": str(sub_ckpt),
        "ng_ckpt": str(ng_ckpt),
    }
    ref_ws1 = _run_subword_and_gen_evaluators(sub_paths, is_ws3=False)

    port = _free_port()
    out_json = tmp_path / "sub_ws3.json"
    ws = 3
    mp.spawn(
        _gloo_subword_worker,
        args=(ws, port, sub_paths, str(out_json)),
        nprocs=ws,
        join=True,
    )
    ws3_ranks = json.loads(out_json.read_text(encoding="utf-8"))["ranks"]
    assert len(ws3_ranks) == ws
    for rk in range(ws):
        assert len(ws3_ranks[rk]["gen_unmask_seqs"]) == 7
        assert len(ws3_ranks[rk]["gen_cos_seqs"]) == 7
        assert ws3_ranks[rk]["gen_unmask_seqs"] == ws3_ranks[0]["gen_unmask_seqs"]
        assert ws3_ranks[rk]["gen_cos_seqs"] == ws3_ranks[0]["gen_cos_seqs"]
        trimmed = {k: v for k, v in ws3_ranks[rk].items() if not k.startswith("gen_")}
        _assert_nested_close(ref_ws1, trimmed, tol=1e-6, path=f"subword_ws1_vs_ws3_rank{rk}")


def _gloo_nextgen_trainer_worker(
    rank: int,
    world_size: int,
    port: int,
    pool_dir: str,
    out_dir: str,
) -> None:
    from src.capability.s3_4_nextgen import AuxGeomConfig, execute_nextgen_run

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        arch = build_nextgen_architecture_spec(
            "pure_seq_nextgen",
            "0.5m",
            engram_multiplier=0.25,
            engram_dropout=0.0,
            engram_context_mask_prob=0.0,
        )
        spec = NextGenRunSpec(
            run_id="test_ddp_s3_4_parallel_eval_e1",
            stage="stage1",
            pool_type="synthetic_gt",
            architecture=arch,
            objective="mlm_15",
            aux_geom=AuxGeomConfig(enabled=False),
            max_epochs=1,
            eval_epochs=(1,),
            d_tokens=16 * 32,
            m_families=8,
            optimizer="muon",
            batch_size=4,
            max_seq_len=32,
            save_final_checkpoint=False,
            eval_downstream_at_milestones=True,
            eval_layerwise_probes_at_final=True,
        )
        execute_nextgen_run(spec, Path(out_dir), synthetic_pool_dir=Path(pool_dir), device="cpu")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_ddp_nextgen_trainer_all_ranks_parallel_milestone_eval(tmp_path: Path) -> None:
    from src.capability.architectures.evaluation import build_mini_synthetic_fixture
    from src.capability.s3_4_nextgen import is_nextgen_run_completed

    pool_dir = tmp_path / "mini_synth"
    build_mini_synthetic_fixture(
        pool_dir,
        n_families=8,
        seqs_per_family=2,
        seq_len=32,
    )
    out_dir = tmp_path / "ddp_out"
    port = _free_port()
    ws = 2
    mp.spawn(
        _gloo_nextgen_trainer_worker,
        args=(ws, port, str(pool_dir), str(out_dir)),
        nprocs=ws,
        join=True,
    )
    run_id = "test_ddp_s3_4_parallel_eval_e1"
    assert is_nextgen_run_completed(out_dir / "runs", run_id)
    rec = json.loads((out_dir / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))
    assert rec["status"] == "complete"
    fe = rec["final_eval"]
    assert math.isfinite(float(fe["H_unseen_fold_cal"]))
    assert "layerwise_probes" in fe and "masked_multihop" in fe["layerwise_probes"]


