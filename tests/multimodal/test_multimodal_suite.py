"""Tests for the ESM-3-style controlled multimodal suite (pure_seq, struct_cond, joint_to_seq)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.multimodal import (
    MULTIMODAL_BUNDLE_SCHEMA,
    MULTIMODAL_MODES,
    MultiTrackProteinTransformer,
    Multimodal3DBundle,
    MultimodalDomainRecord,
    MultimodalRunSpec,
    build_fold_disjoint_multimodal_splits,
    compute_backbone_geom_features,
    count_multimodal_parameters,
    discretize_local_3di_fallback,
    encode_3di_sequence,
    execute_multimodal_run,
    save_packed_multimodal_npz,
    summarize_multimodal_campaign,
)
from src.capability.supply_demand.corpus import (
    atomic_write_gzip_json,
    atomic_write_json_with_sha256,
)
from src.capability.supply_demand.spec import AA20, SCALE_SPECS


def _make_hairpin_coords(length: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    half = length // 2
    cb = np.zeros((length, 3), dtype=np.float32)
    for i in range(length):
        if i < half:
            cb[i] = [float(i) * 3.8, 0.0, float(rng.normal(0.0, 0.3))]
        else:
            cb[i] = [float(length - 1 - i) * 3.8, 5.2, float(rng.normal(0.0, 0.3))]
    return cb, np.ones(length, dtype=np.bool_)


def _make_tiny_multimodal_bundle(bundle_dir: Path, *, seed: int = 19) -> Multimodal3DBundle:
    rng = np.random.default_rng(seed)
    records: list[MultimodalDomainRecord] = []
    # 6 distinct topologies, 6 domains per topology -> strict fold-disjoint split
    for t_i in range(6):
        topo = f"1.10.{100 + t_i}"
        sf = f"{topo}.10"
        for d_i in range(6):
            L = int(rng.integers(28, 40))
            seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=L))
            cb, cbm = _make_hairpin_coords(L, rng)
            tdi = discretize_local_3di_fallback(cb, cbm)
            geom = compute_backbone_geom_features(cb, cbm)
            records.append(
                MultimodalDomainRecord(
                    domain_id=f"dom_t{t_i}_d{d_i}",
                    sequence=seq,
                    three_di=tdi,
                    cb_coords=cb,
                    cb_mask=cbm,
                    geom_feats=geom,
                    cath_h=sf,
                    cath_t=topo,
                )
            )

    splits = build_fold_disjoint_multimodal_splits(
        records, unseen_fold_frac=0.20, unseen_homolog_frac=0.20, seed=seed
    )
    splits_dir = bundle_dir / "splits"
    for name in ("train", "eval_train_sub", "eval_unseen_homolog", "eval_unseen_fold"):
        save_packed_multimodal_npz(splits_dir / f"{name}.npz", splits[name])

    bench_dir = bundle_dir / "benchmarks"
    # Synthetic MegaScale with attached WT 3D structure (three_di, cb_coords, cb_mask)
    ms_domains = []
    for i, stratum in enumerate(("de_novo_design", "unseen_fold_natural")):
        wt = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=30))
        cb, cbm = _make_hairpin_coords(30, rng)
        tdi = discretize_local_3di_fallback(cb, cbm)
        variants = []
        for pos in range(0, 16, 2):
            w = wt[pos]
            m = AA20[(AA20.index(w) + 1) % 20]
            variants.append([pos, w, m, float(rng.normal())])
        ms_domains.append(
            {
                "wt_name": f"MS_{i}",
                "wildtype": wt,
                "length": 30,
                "stratum": stratum,
                "three_di": tdi,
                "cb_coords": cb.tolist(),
                "cb_mask": cbm.tolist(),
                "variants": variants,
            }
        )
    atomic_write_gzip_json(
        bench_dir / "megascale_ddg.json.gz",
        {"schema": "stage2_megascale_ddg", "domains": ms_domains},
    )

    # Synthetic ProteinGym
    wt_pg = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=30))
    pg_vars = [[f"{wt_pg[p]}{p + 1}{AA20[(AA20.index(wt_pg[p]) + 2) % 20]}", float(rng.normal())] for p in range(8)]
    atomic_write_gzip_json(
        bench_dir / "proteingym_substitutions.json.gz",
        {
            "schema": "stage2_proteingym_substitutions",
            "assays": [
                {
                    "dms_id": "PG_0",
                    "cluster_id": "C0",
                    "wildtype": wt_pg,
                    "length": 30,
                    "fold_stratum": "unseen_fold",
                    "in_milestone_subset": True,
                    "variants": pg_vars,
                }
            ],
        },
    )

    # Unseen-fold 3D contacts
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


def test_multimodal_trunk_param_parity_and_rigid_motion_invariance() -> None:
    """All 3 modes share bit-identical transformer trunk n_params_non_embedding across scales 0.5m..150m."""
    for scale_id in ("0.5m", "2m", "8m", "35m", "150m"):
        expected = SCALE_SPECS[scale_id].exact_non_embedding_params
        for mode in MULTIMODAL_MODES:
            with torch.device("meta"):
                model = MultiTrackProteinTransformer(scale_id, mode=mode, objective="mdm", max_seq_len=64)
                counts = count_multimodal_parameters(model)
                assert counts["n_params_non_embedding"] == expected
                assert counts["n_params_trunk"] == expected

    # Rotation + translation invariance of backbone geometric features
    rng = np.random.default_rng(11)
    cb, cbm = _make_hairpin_coords(32, rng)
    f1 = compute_backbone_geom_features(cb, cbm)
    # Random proper orthogonal matrix R (det=+1) + translation t
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    cb_rot = (cb @ q.T + np.array([15.0, -23.0, 42.0], dtype=np.float32)).astype(np.float32)
    f2 = compute_backbone_geom_features(cb_rot, cbm)
    assert np.allclose(f1, f2, atol=1e-4)


@pytest.mark.parametrize("mode", ["struct_cond", "joint_to_seq"])
def test_multimodal_strict_zero_leakage_when_structure_absent(mode: str) -> None:
    """When struct_present=False (Z = empty), adversarial garbage in struct/geom/coords MUST NOT affect AA logits."""
    torch.manual_seed(55)
    model = MultiTrackProteinTransformer("0.5m", mode=mode, objective="mdm", max_seq_len=64).eval()
    aa = torch.randint(0, 20, (2, 24))
    valid = torch.ones((2, 24), dtype=torch.bool)
    absent = torch.zeros((2,), dtype=torch.bool)

    logits_none = model(aa, valid, struct_present=absent)
    logits_garbage = model(
        aa,
        valid,
        struct_tokens=torch.randint(0, 20, (2, 24)),
        geom_feats=torch.randn(2, 24, 18) * 100.0,
        cb_coords=torch.randn(2, 24, 3) * 50.0,
        cb_mask=torch.ones((2, 24), dtype=torch.bool),
        struct_present=absent,
    )
    assert torch.allclose(logits_none, logits_garbage, atol=1e-6)


def test_multimodal_all_three_modes_e2e_analysis_and_spot_worker(tmp_path: Path) -> None:
    """End-to-end training & evaluation across pure_seq, struct_cond, and joint_to_seq + campaign analysis."""
    bundle_dir = tmp_path / "mm_bundle"
    bundle = _make_tiny_multimodal_bundle(bundle_dir)
    out_dir = tmp_path / "mm_runs"

    for mode in MULTIMODAL_MODES:
        spec = MultimodalRunSpec(
            run_id=f"mm3d_{mode}_mdm_0p5m_e2",
            mode=mode,
            objective="mdm",
            scale_id="0.5m",
            max_epochs=2,
            eval_epochs=(1, 2),
            batch_size=8,
            precision="fp32_strict",
            optimizer="muon" if mode == "joint_to_seq" else "adamw",
            eval_downstream_at_milestones=True,
            eval_contacts_at_milestones=True,
            eval_temperature_calibration=True,
        )
        res = execute_multimodal_run(
            spec,
            bundle,
            out_dir,
            device="cpu",
            n_eval_draws=4,
            loo_probes=2,
            install_signal_handlers=False,
        )
        assert res["status"] == "complete"
        assert res["paradigm_display"] == "MDM"
        final = res["final_eval"]
        tt = final["three_tier_bits"]
        assert tt["native"]["conservation_error"] < 1e-12
        assert "H_unseen_fold_cal" in tt["native"] and "Delta_cal" in tt["native"]
        assert final["megascale"]["n_domains"] == 2
        if mode == "struct_cond":
            assert tt["b_ext_diagnostics"]["B_ext_active_at_eval"] is True
            assert math.isfinite(tt["b_ext_diagnostics"]["b_ext_vs_shuffled_bits_per_res"])
            assert final["megascale"]["eval_condition"] == "Z_WT_conditioned"
            assert final["megascale"]["n_domains_with_wt_structure"] == 2
        elif mode == "joint_to_seq":
            assert tt["b_ext_diagnostics"]["B_ext_active_at_eval"] is False
            assert final["megascale"]["eval_condition"] == "Z_empty"
            s2s = final["seq_to_struct_readout"]
            assert s2s["available"] is True
            assert s2s["eval_condition"] == "Z_empty_pure_sequence"
            assert 0.0 <= s2s["three_di_accuracy"] <= 1.0
            assert 0.0 <= s2s["contact_head_long_range_sep_ge_24"]["auroc"] <= 1.0
            assert final["proteingym_milestone"]["n_assays"] == 1
            assert final["contacts"]["sep_ge_6"]["n_domains"] == 1

    # Unified-notation multimodal campaign analysis
    summary = summarize_multimodal_campaign(out_dir / "runs")
    assert summary["n_runs_analyzed"] == 3
    assert summary["n_runs_complete"] == 3
    assert len(summary["paired_vs_pure_seq_contrasts"]) == 2
    for row in summary["runs"]:
        assert row["paradigm_display"] == "MDM"
        assert "E_gen" in row and "E_mem" in row and "W_window" in row and "Delta_cal" in row

    # Spot worker CLI smoke test on 1 AR run
    worker_out = tmp_path / "worker_out"
    worker_cli = REPO_ROOT / "scripts/capability/multimodal/run_multimodal_spot_worker.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(worker_cli),
            "--bundle-dir",
            str(bundle_dir),
            "--out-dir",
            str(worker_out),
            "--modes",
            "pure_seq",
            "--objectives",
            "ar",
            "--scales",
            "0.5m",
            "--max-epochs",
            "1",
            "--batch-size",
            "8",
            "--precision",
            "fp32_strict",
            "--device",
            "cpu",
            "--no-downstream-milestones",
            "--no-contacts-milestones",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[mm3d-worker] Completed" in proc.stdout
    assert (worker_out / "runs" / "mm3d_pure_seq_ar_0p5m_e1.json").is_file()


def test_ddp_sync_materializes_zero_grads_and_ar_readout_bos_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for (1) _sync_ddp_grads None-grad safety and (2) AR <BOS>-shifted seq-to-struct readout."""
    import contextlib
    from src.capability.multimodal.evaluation import evaluate_sequence_to_structure_readout
    from src.capability.multimodal.training import _sync_ddp_grads, compute_multimodal_batch_loss
    from src.capability.supply_demand.objectives import prepare_ar_batch

    bundle = _make_tiny_multimodal_bundle(tmp_path / "mm_reg_bundle")
    store = bundle.load_splits()["eval_unseen_fold"]

    # (1) _sync_ddp_grads must all_reduce EVERY requires_grad param even when struct_drop_prob=1.0 skips geom/pair branches
    torch.manual_seed(11)
    model_joint = MultiTrackProteinTransformer("0.5m", mode="joint_to_seq", objective="mdm", max_seq_len=64)
    spec_drop = MultimodalRunSpec(
        run_id="reg_drop_all",
        mode="joint_to_seq",
        objective="mdm",
        scale_id="0.5m",
        max_epochs=1,
        struct_drop_prob=1.0,
        precision="fp32_strict",
        batch_size=4,
    )
    batch = store.collate_indices(np.arange(min(4, store.n_sequences)), pad_to_multiple=8)
    loss, _ = compute_multimodal_batch_loss(
        model_joint,
        batch,
        run_spec=spec_drop,
        autocast_ctx=contextlib.nullcontext(),
        generator=torch.Generator().manual_seed(3),
    )
    loss.backward()
    # Confirm some structure-conditioning branch parameters indeed have grad=None before sync
    assert any(p.requires_grad and p.grad is None for p in model_joint.parameters())

    seen_shapes: list[tuple[int, ...]] = []

    def _fake_all_reduce(tensor: torch.Tensor, op: object = None) -> None:
        seen_shapes.append(tuple(tensor.shape))
        tensor.mul_(2.0)

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
    _sync_ddp_grads(model_joint, world_size=2)
    req_params = [p for p in model_joint.parameters() if p.requires_grad]
    assert len(seen_shapes) == len(req_params)
    assert all(p.grad is not None for p in req_params)

    # (2) AR seq-to-struct readout must use <BOS>-shifted prepare_ar_batch input (matching AR training)
    torch.manual_seed(19)
    model_ar = MultiTrackProteinTransformer("0.5m", mode="joint_to_seq", objective="ar", max_seq_len=64)
    model_ar.eval()
    readout = evaluate_sequence_to_structure_readout(
        model_ar, store, batch_size=8, precision="fp32_strict"
    )
    # Compute exact reference using <BOS>-shifted prepare_ar_batch
    all_idx = np.arange(store.n_sequences, dtype=np.int64)
    full_b = store.collate_indices(all_idx, pad_to_multiple=8)
    prep = prepare_ar_batch(full_b["aa_tokens"], full_b["lengths"])
    with torch.no_grad():
        out_bos = model_ar.forward_multimodal(
            prep.input_ids,
            prep.attention_mask,
            struct_tokens=None,
            geom_feats=None,
            cb_coords=None,
            cb_mask=None,
            struct_present=torch.zeros((store.n_sequences,), dtype=torch.bool),
            right_padded=True,
            return_struct_heads=True,
        )
        out_unshifted = model_ar.forward_multimodal(
            full_b["aa_tokens"],
            prep.attention_mask,
            struct_tokens=None,
            geom_feats=None,
            cb_coords=None,
            cb_mask=None,
            struct_present=torch.zeros((store.n_sequences,), dtype=torch.bool),
            right_padded=True,
            return_struct_heads=True,
        )
    valid = prep.attention_mask
    s_tgt = torch.where(valid, full_b["struct_tokens"], torch.zeros_like(full_b["struct_tokens"]))
    ce_bos = torch.nn.functional.cross_entropy(
        out_bos.struct_3di_logits.float().transpose(1, 2), s_tgt, reduction="none"
    ) / math.log(2.0)
    ce_unshifted = torch.nn.functional.cross_entropy(
        out_unshifted.struct_3di_logits.float().transpose(1, 2), s_tgt, reduction="none"
    ) / math.log(2.0)
    ref_bos_bits = float(torch.where(valid, ce_bos, torch.zeros_like(ce_bos)).sum().item() / valid.sum().item())
    ref_unshifted_bits = float(
        torch.where(valid, ce_unshifted, torch.zeros_like(ce_unshifted)).sum().item() / valid.sum().item()
    )
    assert readout["three_di_xent_bits_per_res"] == pytest.approx(ref_bos_bits, abs=1e-5)
    assert abs(ref_bos_bits - ref_unshifted_bits) > 1e-4


def test_struct_cond_dropout_rates_ddp_safety_and_p2_manifests_rescore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify configurable struct_drop_prob in struct_cond (0/30/50%), DDP safety, P2 manifests, & rescore CLI."""
    import contextlib
    from src.capability.multimodal.training import _sync_ddp_grads, compute_multimodal_batch_loss

    # 1. Spec default & serialization parity
    sp_sc_def = MultimodalRunSpec(
        run_id="sc_def", mode="struct_cond", objective="mdm", scale_id="8m", max_epochs=200
    )
    sp_js_def = MultimodalRunSpec(
        run_id="js_def", mode="joint_to_seq", objective="mdm", scale_id="8m", max_epochs=200
    )
    assert sp_sc_def.struct_drop_prob == 0.0
    assert sp_js_def.struct_drop_prob == 0.50
    for p in (0.0, 0.30, 0.50):
        sp = MultimodalRunSpec(
            run_id=f"sc_{int(p * 100)}",
            mode="struct_cond",
            objective="ar",
            scale_id="0.5m",
            max_epochs=2,
            struct_drop_prob=p,
        )
        assert MultimodalRunSpec.from_dict(sp.to_dict()).struct_drop_prob == pytest.approx(p, abs=1e-12)

    # 2. struct_cond respects struct_drop_prob=0.0, 0.50, 1.0 & DDP _sync_ddp_grads handles all-dropped batch
    bundle_dir = tmp_path / "p2_bundle"
    bundle = _make_tiny_multimodal_bundle(bundle_dir, seed=31)
    train_store = bundle.load_splits()["train"]
    batch = train_store.collate_indices(np.arange(min(16, train_store.n_sequences)), pad_to_multiple=8)

    torch.manual_seed(7)
    model_sc = MultiTrackProteinTransformer("0.5m", mode="struct_cond", objective="mdm", max_seq_len=64)

    sp0 = MultimodalRunSpec(
        run_id="sc_p0", mode="struct_cond", objective="mdm", scale_id="0.5m", max_epochs=1, struct_drop_prob=0.0
    )
    _, parts0 = compute_multimodal_batch_loss(
        model_sc, batch, run_spec=sp0, generator=torch.Generator().manual_seed(1), autocast_ctx=contextlib.nullcontext()
    )
    assert parts0["struct_present_fraction"] == 1.0

    sp50 = MultimodalRunSpec(
        run_id="sc_p50", mode="struct_cond", objective="mdm", scale_id="0.5m", max_epochs=1, struct_drop_prob=0.50
    )
    _, parts50 = compute_multimodal_batch_loss(
        model_sc, batch, run_spec=sp50, generator=torch.Generator().manual_seed(1), autocast_ctx=contextlib.nullcontext()
    )
    assert 0.0 < parts50["struct_present_fraction"] < 1.0

    sp100 = MultimodalRunSpec(
        run_id="sc_p100", mode="struct_cond", objective="mdm", scale_id="0.5m", max_epochs=1, struct_drop_prob=1.0
    )
    model_sc.zero_grad(set_to_none=True)
    loss100, parts100 = compute_multimodal_batch_loss(
        model_sc, batch, run_spec=sp100, generator=torch.Generator().manual_seed(1), autocast_ctx=contextlib.nullcontext()
    )
    assert parts100["struct_present_fraction"] == 0.0
    loss100.backward()
    assert any(p.requires_grad and p.grad is None for p in model_sc.parameters())
    seen: list[tuple[int, ...]] = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda t, op=None: seen.append(tuple(t.shape)))
    _sync_ddp_grads(model_sc, world_size=2)
    req_p = [p for p in model_sc.parameters() if p.requires_grad]
    assert len(seen) == len(req_p)
    assert all(p.grad is not None for p in req_p)

    # 3. P2 manifest builder CLI
    man_dir = tmp_path / "manifests"
    build_cli = REPO_ROOT / "scripts/capability/multimodal/build_p2_multimodal_manifests.py"
    subprocess.run(
        [sys.executable, str(build_cli), "--out-dir", str(man_dir)],
        cwd=str(REPO_ROOT),
        check=True,
    )
    comp = json.loads((man_dir / "p2_mm_completion_manifest.json").read_text(encoding="utf-8"))
    sdrop = json.loads((man_dir / "p2_mm_struct_dropout_manifest.json").read_text(encoding="utf-8"))
    assert comp["n_runs"] == 18  # 9 x 35m e200 + 9 x 150m e60 when no completed runs exist
    assert all(r["struct_drop_prob"] == 0.0 for r in comp["runs"] if r["mode"] == "struct_cond")
    assert sdrop["n_runs"] == 9
    assert sorted({r["struct_drop_prob"] for r in sdrop["runs"]}) == [0.0, 0.3, 0.5]
    assert len({r["run_id"] for r in sdrop["runs"]}) == 9

    # 4. Clean checkpoint re-scorer CLI: fail-fast on unfiltered bundle, then succeed on verified decontaminated bundle
    runs_out = tmp_path / "mm_run_out"
    for mode in ("struct_cond", "joint_to_seq"):
        sp = MultimodalRunSpec(
            run_id=f"mm_{mode}_mdm_0p5m_e1",
            mode=mode,
            objective="mdm",
            scale_id="0.5m",
            max_epochs=1,
            eval_epochs=(1,),
            batch_size=8,
            precision="fp32_strict",
            struct_drop_prob=0.30 if mode == "struct_cond" else 0.50,
        )
        execute_multimodal_run(
            sp, bundle, runs_out, device="cpu", n_eval_draws=2, loo_probes=2, install_signal_handlers=False
        )

    rescore_cli = REPO_ROOT / "scripts/capability/multimodal/rescore_multimodal_checkpoints.py"
    # Fail-fast without decontamination metadata
    bad = subprocess.run(
        [
            sys.executable,
            str(rescore_cli),
            "--bundle-dir",
            str(bundle_dir),
            "--checkpoints-dir",
            str(runs_out / "checkpoints"),
            "--out-dir",
            str(tmp_path / "rescore_fail"),
            "--device",
            "cpu",
            "--precision",
            "fp32_strict",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "verified_zero_overlap" in bad.stderr

    # Add verified_zero_overlap decontamination metadata and re-score end-to-end
    for bname in ("megascale_ddg.json.gz", "proteingym_substitutions.json.gz"):
        bp = bundle_dir / "benchmarks" / bname
        import gzip
        with gzip.open(bp, "rt", encoding="utf-8") as fh:
            bdoc = json.load(fh)
        bdoc["decontamination"] = {
            "policy": "exact+substring+diamond_lt_30pct+foldseek_zero_overlap",
            "verified_zero_overlap": True,
            "n_pre_filter": 2,
            "n_post_filter": 2,
            "n_excluded": 0,
        }
        atomic_write_gzip_json(bp, bdoc)

    rescore_out = tmp_path / "rescore_ok"
    subprocess.run(
        [
            sys.executable,
            str(rescore_cli),
            "--bundle-dir",
            str(bundle_dir),
            "--checkpoints-dir",
            str(runs_out / "checkpoints"),
            "--out-dir",
            str(rescore_out),
            "--device",
            "cpu",
            "--precision",
            "fp32_strict",
            "--batch-size",
            "8",
            "--n-eval-draws",
            "2",
            "--loo-probes",
            "2",
            "--max-train-domains",
            "16",
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    rs_sum = json.loads((rescore_out / "rescore_summary.json").read_text(encoding="utf-8"))
    assert rs_sum["n_checkpoints_scored"] == 2
    by_mode = {r["mode"]: r for r in rs_sum["runs"]}
    assert by_mode["struct_cond"]["b_ext_vs_shuffled_cal"] is not None
    assert by_mode["struct_cond"]["megascale_scope"] == "external_downstream_filtered"
    assert by_mode["joint_to_seq"]["delta_h_univ_X_given_S"] is not None
    assert by_mode["joint_to_seq"]["delta_h_S_X_joint_unseen_fold"] is not None
    assert by_mode["joint_to_seq"]["proteingym_scope"] == "external_downstream_filtered"
