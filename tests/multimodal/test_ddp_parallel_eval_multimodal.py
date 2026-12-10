"""Multi-worker track-bits queue equivalence and world_size=3 Gloo DDP multimodal trainers with rescore CLIs."""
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.multimodal import (  # noqa: E402
    eval_multimodal_output_track_bits,
    rescore_multimodal_checkpoints,
)
from scripts.demand_phase_diagram import run_panmodal_b_ext_audit  # noqa: E402
from src.infosd.multimodal import (  # noqa: E402
    MULTIMODAL_BUNDLE_SCHEMA,
    MultiTrackProteinTransformer,
    Multimodal3DBundle,
    MultimodalDomainRecord,
    MultimodalRunSpec,
    build_fold_disjoint_multimodal_splits,
    compute_backbone_geom_features,
    discretize_local_3di_fallback,
    encode_3di_sequence,
    execute_multimodal_run,
    save_packed_multimodal_npz,
)
from src.infosd.multimodal_design.evaluation import (  # noqa: E402
    build_mini_synthetic_gt_bundle_in_memory,
)
from src.infosd.multimodal_design.spec import MultimodalSupplyRunSpec  # noqa: E402
from src.infosd.multimodal_design.training import execute_multimodal_supply_run  # noqa: E402
from src.infosd.supply_demand.corpus import atomic_write_gzip_json  # noqa: E402
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.spec import AA20  # noqa: E402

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
    write_json_with_sha256(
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
    write_json_with_sha256(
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
    write_json_with_sha256(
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
        s1_spec = MultimodalSupplyRunSpec(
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
        execute_multimodal_supply_run(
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

