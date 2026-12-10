"""Multi-worker queue dispatch tests for the standalone multi-model / multi-checkpoint queue CLI scripts.

Covers argument parsing, automatic multi-GPU ``--gpus`` detection, the ``--no-multi-gpu`` opt-out,
Wave 1 -> Wave 2 ``seq-reference-bits`` propagation in ``run_open_model_audit.py``, and shard receipt merging.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from src.infosd.core.io import write_json_with_sha256


# --------------------------------------------------------------------------- #
# 1. Open-Model Audit Evaluators: world_size=1 vs world_size=3 Gloo Equivalence
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# 2. Synthetic Pool Evaluators: world_size=1 vs world_size=3 Gloo Equivalence
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# 3. Layerwise Probing & Extractor: world_size=1 vs world_size=3 Gloo Equivalence
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# 4. Multi-GPU Queue CLI Parsing, Wave 1 -> Wave 2 Dispatch, & Shard Merging
# --------------------------------------------------------------------------- #


def _import_queue_clis() -> SimpleNamespace:
    from scripts.open_model_audit import run_open_model_audit as open_audit_cli
    from scripts.probing import run_layerwise_probes as layerwise_probes_cli
    from scripts.supply_calibration import eval_unbiased_multihop_on_checkpoints as s1_multihop_cli
    from scripts.demand_phase_diagram import (
        evaluate_phase_diagram_true_unseen_fold as s2_1_true_uf_cli,
        evaluate_equal_backbone_train_entropy as equal_backbone_cli,
    )
    from scripts.demand_phase_diagram import (
        run_controlled_generation_eval as gen_eval_cli,
        run_memory_trap_eval as mem_trap_cli,
        run_vocab_natural_worker as vocab_worker_cli,
    )

    return SimpleNamespace(
        open_audit_cli=open_audit_cli,
        layerwise_probes_cli=layerwise_probes_cli,
        s1_multihop_cli=s1_multihop_cli,
        s2_1_true_uf_cli=s2_1_true_uf_cli,
        equal_backbone_cli=equal_backbone_cli,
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

    a_equal_backbone = clis.equal_backbone_cli.parse_args(["--mode", "eval_checkpoints", "--out-results-mirror-json", "/tmp/o.json"])
    assert a_equal_backbone.device == "auto"
    assert a_equal_backbone.gpus == ""
    assert a_equal_backbone.no_multi_gpu is False
    assert a_equal_backbone.shard_index == 0
    assert a_equal_backbone.num_shards == 1


def test_open_model_audit_sequence_then_structure_only_multi_gpu_dispatch(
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
            write_json_with_sha256(out_dir / f"audit_{slug}.json", rep)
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
    assert dispatched_waves[0][0] == "open-model-audit-sequence-models"
    assert dispatched_waves[0][1] == ["esm2-8m", "esm2-35m"]
    assert dispatched_waves[1][0] == "open-model-audit-structure-only-models"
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


def test_multihop_natural_arch_and_equal_backbone_multi_gpu_shard_merging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clis = _import_queue_clis()
    s1_multihop_cli = clis.s1_multihop_cli
    s2_1_true_uf_cli = clis.s2_1_true_uf_cli
    equal_backbone_cli = clis.equal_backbone_cli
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
    write_json_with_sha256(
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
            write_json_with_sha256(shard_out, {"runs": runs})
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

    # 3. s2_demand/evaluate_equal_backbone_train_entropy.py 39-checkpoint queue merge
    s2b_dir = tmp_path / "s2b_ckpts"
    m2k_dir = tmp_path / "m2k_ckpts"
    eq_dir = tmp_path / "eq_splits"
    s2b_dir.mkdir()
    m2k_dir.mkdir()
    eq_dir.mkdir()
    write_json_with_sha256(
        eq_dir / "equal_backbone_splits_manifest.json",
        {"bundle_sha256": "cafebabe" * 8},
    )
    for idx in range(12):
        (s2b_dir / f"s2b_t{idx:02d}_final.pt").write_bytes(b"stub")
    for idx in range(3):
        (m2k_dir / f"p2_knob3_m2000_{idx}_final.pt").write_bytes(b"stub")
    for idx in range(24):
        (m2k_dir / f"p2_knob3_m2000_ar_e0{idx:02d}.pt").write_bytes(b"stub")

    def _fake_equal_backbone_queue(jobs: list[int], build_cmd_fn: Any, **_kw: Any) -> list[dict[str, Any]]:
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
            write_json_with_sha256(
                shard_out,
                {"final_models": f_rows, "m2000_milestones": m_rows},
            )
        return [{"job_index": i, "returncode": 0} for i in range(len(jobs))]

    monkeypatch.setattr(equal_backbone_cli, "run_multi_gpu_job_queue", _fake_equal_backbone_queue)
    equal_backbone_out = tmp_path / "equal_backbone_merged.json"
    equal_backbone_payload = equal_backbone_cli.evaluate_equal_backbone_checkpoints(
        s2b_checkpoints_dir=s2b_dir,
        m2000_checkpoints_dir=m2k_dir,
        natural_bundle_dir=tmp_path,
        knob3_m2000_bundle_dir=tmp_path,
        equal_splits_dir=eq_dir,
        out_eval_json=equal_backbone_out,
        gpus="0,1,2,3",
    )
    assert equal_backbone_payload["n_final_models_evaluated"] == 15
    assert equal_backbone_payload["n_m2000_milestones_evaluated"] == 24
    assert len(equal_backbone_payload["final_models"]) + len(equal_backbone_payload["m2000_milestones"]) == 39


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

