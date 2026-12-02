#!/usr/bin/env python3
"""Supply-Side Calibration & Multimodal Design Runner & Queue Builder (Section 6.1 items 1.1, 1.2, 1.3, 1.4).

Capabilities:
  1. ``--generate-queues``: Writes all canonical execution queue manifests (+ ``.sha256``) under
     ``output/canonical/{s1_1_training_paradigms, s1_2_optimizer_details, s1_3_vocab_fusion, s1_4_multimodal_design}/``.
  2. ``--queue-json``: Spot-safe shared-lease multi-GPU DDP worker draining any ``S1MultimodalRunSpec`` queue
     with automatic ``_latest.pt`` preemption recovery and SHA-256 receipt verification.
  3. ``--summarize``: Aggregates completed per-run JSON receipts into canonical summary JSONs (+ ``.sha256``).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.multimodal_design.evaluation import (  # noqa: E402
    DualPoolBenchmarkBundle,
    build_mini_synthetic_gt_bundle_in_memory,
    build_pure_random_multitrack_bundle,
    load_synthetic_gt_pool_bundle,
)
from src.capability.multimodal_design.spec import (  # noqa: E402
    DECOUPLED_ARCH_ARMS,
    S1MultimodalRunSpec,
    SCALE_SPECS,
    STAR_INPUT_AXES,
    STAR_OUTPUT_AXES,
    VOCAB_FUSION_ARMS,
    assert_no_forbidden_infra_strings,
    choose_milestone_epochs,
    slugify_token,
)
from src.capability.multimodal_design.training import (  # noqa: E402
    S1_RECEIPT_SCHEMA,
    execute_s1_multimodal_run,
    is_design_run_completed,
)
from src.capability.supply_demand.corpus import atomic_write_json_with_sha256  # noqa: E402
from src.capability.supply_demand.training import (  # noqa: E402
    PREEMPT_EXIT_CODE,
    SharedLeaseManager,
    setup_distributed,
)

QUEUE_SCHEMA = "s1_multimodal_design_queue"
SUMMARY_SCHEMA = "s1_multimodal_design_summary"


def _default_data_root() -> Path:
    cand = Path("/Data/lzp/plm-capability-boundaries")
    return cand if cand.is_dir() else REPO_ROOT


def _default_synthetic_pool_dir(data_root: Path) -> Path:
    env_root = os.environ.get("PLM_FROZEN_POOLS_ROOT")
    if env_root:
        return Path(env_root) / "synthetic_gt_100m"
    for cand in (
        data_root / "output/canonical/s1_0_frozen_pools/synthetic_gt_100m",
        Path("/mnt/c20250608/liuzipeng/plm-capability-boundaries/data/s1_0_frozen_pools/synthetic_gt_100m"),
        Path("/mnt/c20250608/liuzipeng/data/s1_0_frozen_pools/synthetic_gt_100m"),
    ):
        if cand.exists():
            return cand
    return data_root / "output/canonical/s1_0_frozen_pools/synthetic_gt_100m"


def _batch_config_for_scale(scale_id: str) -> tuple[int, int]:
    if scale_id == "150m":
        return 64, 2
    if scale_id == "35m":
        return 128, 1
    return 128, 1


def build_s1_1_paradigms_queue(*, seed: int = 20261129) -> list[S1MultimodalRunSpec]:
    """1.1 Synthetic-Pool Calibration Curves: 6 paradigms x 5 scales on D=25M + D in {5M, 100M} slices."""
    runs: list[S1MultimodalRunSpec] = []
    objectives_all = ("ar", "mlm_15", "mlm_30", "mlm_50", "oa_uniform", "mdm_cosine")
    scales_all = ("0.5m", "2m", "8m", "35m", "150m")

    # Standard D=25M (M=4096) full 6 x 5 grid (30 runs)
    for sc in scales_all:
        max_ep = 40 if sc == "150m" else 80
        bs, ga = _batch_config_for_scale(sc)
        for obj in objectives_all:
            obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
            run_id = f"s1_1_synth_d25m_{obj_slug}_{slugify_token(sc)}_e{max_ep}"
            runs.append(
                S1MultimodalRunSpec(
                    run_id=run_id,
                    suite="s1_1_paradigms",
                    pool_kind="synthetic_gt_100m",
                    objective=obj,
                    scale_id=sc,
                    max_epochs=max_ep,
                    eval_epochs=choose_milestone_epochs(max_ep),
                    d_tokens=25_000_000,
                    m_families=4096,
                    batch_size=bs,
                    grad_accum_steps=ga,
                    seed=seed,
                )
            )

    # Data-scaling slices D=5M (E=150) & D=100M (E=30) across {AR, MLM-15%, MDM} x 5 scales (30 runs)
    for d_tok, d_tag, ep_map in (
        (5_000_000, "d5m", {"150m": 80}),
        (100_000_000, "d100m", {"150m": 20}),
    ):
        base_ep = 150 if d_tok == 5_000_000 else 30
        for sc in scales_all:
            max_ep = ep_map.get(sc, base_ep)
            bs, ga = _batch_config_for_scale(sc)
            for obj in ("ar", "mlm_15", "oa_uniform"):
                obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
                run_id = f"s1_1_synth_{d_tag}_{obj_slug}_{slugify_token(sc)}_e{max_ep}"
                runs.append(
                    S1MultimodalRunSpec(
                        run_id=run_id,
                        suite="s1_1_paradigms",
                        pool_kind="synthetic_gt_100m",
                        objective=obj,
                        scale_id=sc,
                        max_epochs=max_ep,
                        eval_epochs=choose_milestone_epochs(max_ep),
                        d_tokens=d_tok,
                        m_families=4096,
                        batch_size=bs,
                        grad_accum_steps=ga,
                        seed=seed,
                    )
                )
    return runs


def build_s1_2_optimizer_queue(*, seed: int = 20261129) -> list[S1MultimodalRunSpec]:
    """1.2 Optimizer & Details: Muon vs AdamW, FP32 vs BF16, WD in {0.0, 0.01, 0.1} across 0.5M-35M."""
    runs: list[S1MultimodalRunSpec] = []
    scales = ("0.5m", "2m", "8m", "35m")
    objs = ("ar", "mlm_15", "oa_uniform")
    max_ep = 80

    for sc in scales:
        bs, ga = _batch_config_for_scale(sc)
        for obj in objs:
            obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
            # (a) Muon vs AdamW (bf16, wd=0.01)
            runs.append(
                S1MultimodalRunSpec(
                    run_id=f"s1_2_synth_muon_{obj_slug}_{slugify_token(sc)}_e{max_ep}",
                    suite="s1_2_optimizer",
                    pool_kind="synthetic_gt_100m",
                    objective=obj,
                    scale_id=sc,
                    max_epochs=max_ep,
                    d_tokens=25_000_000,
                    optimizer="muon",
                    precision="bf16",
                    weight_decay=0.01,
                    batch_size=bs,
                    grad_accum_steps=ga,
                    seed=seed,
                    eval_cross_mask_ood=False,
                    eval_layerwise_probes=(sc in ("8m", "35m")),
                )
            )
            # (b) Strict IEEE FP32 vs BF16 (AdamW, wd=0.01)
            runs.append(
                S1MultimodalRunSpec(
                    run_id=f"s1_2_synth_fp32_{obj_slug}_{slugify_token(sc)}_e{max_ep}",
                    suite="s1_2_optimizer",
                    pool_kind="synthetic_gt_100m",
                    objective=obj,
                    scale_id=sc,
                    max_epochs=max_ep,
                    d_tokens=25_000_000,
                    optimizer="adamw",
                    precision="fp32_strict",
                    weight_decay=0.01,
                    batch_size=bs,
                    grad_accum_steps=ga,
                    seed=seed,
                    eval_cross_mask_ood=False,
                    eval_layerwise_probes=False,
                )
            )
            # (c) Weight decay {0.0, 0.1} complementing baseline wd=0.01
            for wd, wd_tag in ((0.0, "wd0p0"), (0.1, "wd0p1")):
                runs.append(
                    S1MultimodalRunSpec(
                        run_id=f"s1_2_synth_{wd_tag}_{obj_slug}_{slugify_token(sc)}_e{max_ep}",
                        suite="s1_2_optimizer",
                        pool_kind="synthetic_gt_100m",
                        objective=obj,
                        scale_id=sc,
                        max_epochs=max_ep,
                        d_tokens=25_000_000,
                        optimizer="adamw",
                        precision="bf16",
                        weight_decay=wd,
                        batch_size=bs,
                        grad_accum_steps=ga,
                        seed=seed,
                        eval_cross_mask_ood=False,
                        eval_layerwise_probes=False,
                    )
                )
    return runs


def build_s1_3_vocab_fusion_queue(*, seed: int = 20261129) -> list[S1MultimodalRunSpec]:
    """1.3 Strict Iso-P_total (<1%) Vocabulary & Multimodal Fusion across 8M & 35M."""
    runs: list[S1MultimodalRunSpec] = []
    # 1. Synthetic Pool (D=25M, single-track S & dual-track (S, Z_1)): all 10 arms x {8m, 35m} x {ar, mlm_15, mdm}
    for sc in ("8m", "35m"):
        bs, ga = _batch_config_for_scale(sc)
        for obj in ("ar", "mlm_15", "oa_uniform"):
            obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
            for arm in VOCAB_FUSION_ARMS:
                opt = "muon" if arm in ("recommended_iso_ptotal", "recommended_iso_pcore") else "adamw"
                runs.append(
                    S1MultimodalRunSpec(
                        run_id=f"s1_3_synth_{slugify_token(arm)}_{obj_slug}_{slugify_token(sc)}_e80",
                        suite="s1_3_vocab_fusion",
                        pool_kind="synthetic_gt_100m",
                        objective=obj,
                        scale_id=sc,
                        max_epochs=80,
                        d_tokens=25_000_000,
                        optimizer=opt,
                        vocab_fusion_arm=arm,
                        batch_size=bs if arm != "dual_concat_2l" else max(32, bs // 2),
                        grad_accum_steps=ga if arm != "dual_concat_2l" else ga * 2,
                        seed=seed,
                    )
                )

    # 2. Pure-Random Dual-Track (independent & coupled): dual & recommended arms x {8m, 35m} x {ar, mdm}
    dual_random_arms = (
        "v20_baseline",
        "dual_cartesian_400",
        "dual_sum_esm3",
        "dual_concat_2l",
        "recommended_iso_ptotal",
        "recommended_iso_pcore",
    )
    for p_kind, p_tag in (
        ("pure_random_dual_indep", "rand_indep"),
        ("pure_random_dual_coupled", "rand_coupled"),
    ):
        for sc in ("8m", "35m"):
            bs, ga = _batch_config_for_scale(sc)
            for obj in ("ar", "oa_uniform"):
                obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
                max_ep = 300 if obj == "ar" else 600
                for arm in dual_random_arms:
                    opt = "muon" if arm in ("recommended_iso_ptotal", "recommended_iso_pcore") else "adamw"
                    runs.append(
                        S1MultimodalRunSpec(
                            run_id=f"s1_3_{p_tag}_{slugify_token(arm)}_{obj_slug}_{slugify_token(sc)}_e{max_ep}",
                            suite="s1_3_vocab_fusion",
                            pool_kind=p_kind,
                            objective=obj,
                            scale_id=sc,
                            max_epochs=max_ep,
                            capacity_multiplier=1.0,
                            optimizer=opt,
                            vocab_fusion_arm=arm,
                            batch_size=bs if arm != "dual_concat_2l" else max(32, bs // 2),
                            grad_accum_steps=ga if arm != "dual_concat_2l" else ga * 2,
                            seed=seed,
                            eval_cross_mask_ood=False,
                            eval_downstream=False,
                            eval_layerwise_probes=False,
                        )
                    )
    return runs


def build_s1_4_multimodal_design_queues(
    *, seed: int = 20261129
) -> dict[str, list[S1MultimodalRunSpec]]:
    """1.4 Multimodal Design: (i) condition dropout, (ii) star matrix, (iii) read-write decoupled."""
    q_drop: list[S1MultimodalRunSpec] = []
    q_star: list[S1MultimodalRunSpec] = []
    q_dec: list[S1MultimodalRunSpec] = []

    # (i) Conditioning & condition dropout (0%, 30%, 50% on Z_1 and X_cont across 8M/35M/150M)
    for sc in ("8m", "35m", "150m"):
        max_ep = 40 if sc == "150m" else 80
        bs, ga = _batch_config_for_scale(sc)
        for obj in ("ar", "mlm_15", "oa_uniform"):
            obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
            for mod in ("z1", "x_cont"):
                for drop_p in (0.0, 0.30, 0.50):
                    d_tag = f"drop{int(round(drop_p * 100)):02d}"
                    q_drop.append(
                        S1MultimodalRunSpec(
                            run_id=f"s1_4_cdrop_synth_{mod}_{d_tag}_{obj_slug}_{slugify_token(sc)}_e{max_ep}",
                            suite="s1_4_cond_dropout",
                            pool_kind="synthetic_gt_100m",
                            objective=obj,
                            scale_id=sc,
                            max_epochs=max_ep,
                            d_tokens=25_000_000,
                            cond_modality=mod,
                            cond_drop_prob=drop_p,
                            batch_size=bs,
                            grad_accum_steps=ga,
                            seed=seed,
                        )
                    )

    for obj in ("ar", "mlm_15", "oa_uniform"):
        obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
        for mod in ("z1", "x_cont"):
            for drop_p in (0.0, 0.30, 0.50):
                d_tag = f"drop{int(round(drop_p * 100)):02d}"
                q_drop.append(
                    S1MultimodalRunSpec(
                        run_id=f"s1_4_cdrop_rand_{mod}_{d_tag}_{obj_slug}_8m_e200",
                        suite="s1_4_cond_dropout",
                        pool_kind="pure_random_multitrack",
                        objective=obj,
                        scale_id="8m",
                        max_epochs=200,
                        capacity_multiplier=1.0,
                        cond_modality=mod,
                        cond_drop_prob=drop_p,
                        seed=seed,
                        eval_cross_mask_ood=False,
                        eval_downstream=False,
                        eval_layerwise_probes=False,
                    )
                )

    # (ii) Input x Output Star Orthogonal Matrix
    # Full 5 x 3 matrix at 8M + orthogonal star spokes at 35M & 150M + 8M pure-random multitrack
    for sc in ("8m", "35m", "150m"):
        max_ep = 40 if sc == "150m" else 80
        bs, ga = _batch_config_for_scale(sc)
        for obj in ("ar", "mlm_15", "oa_uniform"):
            obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
            for s_in in STAR_INPUT_AXES:
                for s_out in STAR_OUTPUT_AXES:
                    if sc == "35m" and not (s_out == "s" or s_in in ("none", "x_cont")):
                        continue
                    if sc == "150m" and (s_in, s_out) not in (
                        ("none", "s"),
                        ("z1", "s"),
                        ("z1_z2", "s"),
                        ("x_cont", "s"),
                        ("none", "s_z1_z2"),
                        ("x_cont", "s_z1_z2"),
                    ):
                        continue
                    drop_p = 0.30 if s_in != "none" else 0.0
                    q_star.append(
                        S1MultimodalRunSpec(
                            run_id=f"s1_4_star_synth_in_{s_in}_out_{s_out}_{obj_slug}_{slugify_token(sc)}_e{max_ep}",
                            suite="s1_4_star_matrix",
                            pool_kind="synthetic_gt_100m",
                            objective=obj,
                            scale_id=sc,
                            max_epochs=max_ep,
                            d_tokens=25_000_000,
                            cond_drop_prob=drop_p,
                            star_input=s_in,
                            star_output=s_out,
                            batch_size=bs,
                            grad_accum_steps=ga,
                            seed=seed,
                        )
                    )

    for obj in ("ar", "oa_uniform"):
        obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
        for s_in, s_out in (
            ("none", "s"),
            ("z1", "s"),
            ("z1_z2", "s"),
            ("x_cont", "s"),
            ("none", "s_z1"),
            ("none", "s_z1_z2"),
            ("x_cont", "s_z1_z2"),
        ):
            q_star.append(
                S1MultimodalRunSpec(
                    run_id=f"s1_4_star_rand_in_{s_in}_out_{s_out}_{obj_slug}_8m_e200",
                    suite="s1_4_star_matrix",
                    pool_kind="pure_random_multitrack",
                    objective=obj,
                    scale_id="8m",
                    max_epochs=200,
                    capacity_multiplier=1.0,
                    cond_drop_prob=0.30 if s_in != "none" else 0.0,
                    star_input=s_in,
                    star_output=s_out,
                    seed=seed,
                    eval_cross_mask_ood=False,
                    eval_downstream=False,
                    eval_layerwise_probes=False,
                )
            )

    # (iii) Read-Write Decoupled Multimodal Architecture (8M / 35M / 150M on Synthetic + 8M Pure-Random)
    for sc in ("8m", "35m", "150m"):
        max_ep = 40 if sc == "150m" else 80
        bs, ga = _batch_config_for_scale(sc)
        for obj in ("ar", "mlm_15", "oa_uniform"):
            obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
            for d_arm in DECOUPLED_ARCH_ARMS:
                q_dec.append(
                    S1MultimodalRunSpec(
                        run_id=f"s1_4_dec_synth_{slugify_token(d_arm)}_{obj_slug}_{slugify_token(sc)}_e{max_ep}",
                        suite="s1_4_decoupled",
                        pool_kind="synthetic_gt_100m",
                        objective=obj,
                        scale_id=sc,
                        max_epochs=max_ep,
                        d_tokens=25_000_000,
                        cond_drop_prob=0.30,
                        decoupled_arm=d_arm,
                        batch_size=bs,
                        grad_accum_steps=ga,
                        seed=seed,
                    )
                )

    for obj in ("ar", "oa_uniform"):
        obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
        for d_arm in DECOUPLED_ARCH_ARMS:
            q_dec.append(
                S1MultimodalRunSpec(
                    run_id=f"s1_4_dec_rand_{slugify_token(d_arm)}_{obj_slug}_8m_e200",
                    suite="s1_4_decoupled",
                    pool_kind="pure_random_multitrack",
                    objective=obj,
                    scale_id="8m",
                    max_epochs=200,
                    capacity_multiplier=1.0,
                    cond_drop_prob=0.30,
                    decoupled_arm=d_arm,
                    seed=seed,
                    eval_cross_mask_ood=False,
                    eval_downstream=False,
                    eval_layerwise_probes=False,
                )
            )

    return {
        "s1_4a_cond_dropout": q_drop,
        "s1_4b_star_matrix": q_star,
        "s1_4c_read_write_decoupled": q_dec,
        "s1_4_multimodal_design": q_drop + q_star + q_dec,
    }


def write_queue_manifest(path: Path, suite_id: str, specs: list[S1MultimodalRunSpec]) -> str:
    seen_ids: set[str] = set()
    for sp in specs:
        if sp.run_id in seen_ids:
            raise ValueError(f"Duplicate run_id {sp.run_id!r} in {suite_id}")
        seen_ids.add(sp.run_id)
    payload = {
        "schema": QUEUE_SCHEMA,
        "suite_id": suite_id,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_runs": len(specs),
        "runs": [s.to_dict() for s in specs],
    }
    assert_no_forbidden_infra_strings(payload, label=path.name)
    return atomic_write_json_with_sha256(path, payload)


def generate_all_s1_queues(canonical_root: Path, *, seed: int = 20261129) -> dict[str, Any]:
    """Write all S1.1, S1.2, S1.3, and S1.4 canonical queue JSONs (+ .sha256)."""
    q11 = build_s1_1_paradigms_queue(seed=seed)
    q12 = build_s1_2_optimizer_queue(seed=seed)
    q13 = build_s1_3_vocab_fusion_queue(seed=seed)
    q14_map = build_s1_4_multimodal_design_queues(seed=seed)

    p11 = canonical_root / "s1_1_training_paradigms/s1_1_synthetic_paradigms_queue.json"
    p12 = canonical_root / "s1_2_optimizer_details/s1_2_synthetic_optimizer_queue.json"
    p13 = canonical_root / "s1_3_vocab_fusion/s1_3_vocab_fusion_queue.json"
    s14_dir = canonical_root / "s1_4_multimodal_design"

    summary = {
        "s1_1": {"path": str(p11), "n_runs": len(q11), "sha256": write_queue_manifest(p11, "s1_1_paradigms", q11)},
        "s1_2": {"path": str(p12), "n_runs": len(q12), "sha256": write_queue_manifest(p12, "s1_2_optimizer", q12)},
        "s1_3": {"path": str(p13), "n_runs": len(q13), "sha256": write_queue_manifest(p13, "s1_3_vocab_fusion", q13)},
    }
    for sub_id, sub_runs in q14_map.items():
        p_sub = s14_dir / f"{sub_id}_queue.json"
        summary[sub_id] = {
            "path": str(p_sub),
            "n_runs": len(sub_runs),
            "sha256": write_queue_manifest(p_sub, sub_id, sub_runs),
        }
    return summary


def summarize_s1_runs_dir(runs_dir: Path, out_json: Path) -> dict[str, Any]:
    """Aggregate completed S1 receipts into a clean summary JSON + SHA-256."""
    rows: list[dict[str, Any]] = []
    for jp in sorted(runs_dir.glob("*.json")):
        if jp.name.endswith(".sha256"):
            continue
        doc = json.loads(jp.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != S1_RECEIPT_SCHEMA:
            continue
        fe = doc.get("final_eval") or {}
        rows.append(
            {
                "run_id": doc["run_id"],
                "suite": doc["suite"],
                "pool_kind": doc["pool_kind"],
                "objective": doc["run_spec"]["objective"],
                "scale_id": doc["run_spec"]["scale_id"],
                "parameter_breakdown": doc.get("parameter_breakdown"),
                "write_dynamics": doc.get("write_dynamics"),
                "three_tier": fe.get("three_tier"),
                "b_ext": fe.get("b_ext"),
                "output_chain_rule": fe.get("output_chain_rule"),
                "decoupled_write": fe.get("decoupled_write"),
                "cross_mask_ood": fe.get("cross_mask_ood"),
                "downstream_ddg": fe.get("downstream_ddg"),
                "wall_sec": doc.get("wall_sec"),
            }
        )
    payload = {
        "schema": SUMMARY_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_completed_runs": len(rows),
        "runs": rows,
    }
    atomic_write_json_with_sha256(out_json, payload)
    return payload


def _resolve_bundle_for_spec(
    spec: S1MultimodalRunSpec,
    *,
    synthetic_pool_dir: Path,
    cache: dict[tuple[Any, ...], DualPoolBenchmarkBundle],
    use_mini_synthetic_fallback: bool = False,
) -> DualPoolBenchmarkBundle:
    if spec.pool_kind == "synthetic_gt_100m":
        key = ("synth", int(spec.d_tokens), int(spec.m_families), bool(use_mini_synthetic_fallback))
        if key not in cache:
            if use_mini_synthetic_fallback and not synthetic_pool_dir.exists():
                cache[key] = build_mini_synthetic_gt_bundle_in_memory(seed=spec.seed)
            else:
                cache[key] = load_synthetic_gt_pool_bundle(
                    synthetic_pool_dir,
                    d_tokens=spec.d_tokens,
                    m_families=spec.m_families,
                )
        return cache[key]

    nom_p = SCALE_SPECS[spec.scale_id].nominal_params
    key_r = (spec.pool_kind, nom_p, float(spec.capacity_multiplier), float(spec.random_coupling_bits), int(spec.seed))
    if key_r not in cache:
        cache[key_r] = build_pure_random_multitrack_bundle(
            pool_kind=spec.pool_kind,
            nominal_params=nom_p,
            capacity_multiplier=spec.capacity_multiplier,
            coupling_bits=spec.random_coupling_bits,
            seed=spec.seed,
        )
    return cache[key_r]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    data_root = _default_data_root()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--generate-queues",
        action="store_true",
        help="Generate all canonical S1.1, S1.2, S1.3, and S1.4 queue JSON manifests.",
    )
    p.add_argument(
        "--canonical-root",
        type=Path,
        default=data_root / "output/canonical",
    )
    p.add_argument(
        "--synthetic-pool-dir",
        type=Path,
        default=_default_synthetic_pool_dir(data_root),
    )
    p.add_argument("--queue-json", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--max-runs", type=int, default=0)
    p.add_argument("--eval-draws", type=int, default=8)
    p.add_argument("--stale-lease-sec", type=float, default=900.0)
    p.add_argument("--mini-synthetic-smoke", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--seed", type=int, default=20261129)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.generate_queues:
        info = generate_all_s1_queues(args.canonical_root.resolve(), seed=int(args.seed))
        print(json.dumps(info, indent=2), flush=True)
        if args.queue_json is None and not args.summarize:
            return 0

    if args.summarize:
        if args.out_dir is None:
            raise SystemExit("--summarize requires --out-dir")
        out_root = args.out_dir.resolve()
        summary = summarize_s1_runs_dir(out_root / "runs", out_root / "s1_multimodal_summary.json")
        print(f"[s1-summary] Aggregated {summary['n_completed_runs']} runs -> {out_root / 's1_multimodal_summary.json'}", flush=True)
        if args.queue_json is None:
            return 0

    if args.queue_json is None or args.out_dir is None:
        raise SystemExit("Worker execution requires both --queue-json and --out-dir")

    is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    ctx = setup_distributed(device=None if is_ddp else args.device)
    out_dir = args.out_dir.resolve()
    runs_dir = out_dir / "runs"
    leases_dir = out_dir / "leases"
    if ctx.rank == 0:
        runs_dir.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    raw_q = json.loads(args.queue_json.read_text(encoding="utf-8"))
    items = raw_q["runs"] if isinstance(raw_q, dict) and "runs" in raw_q else raw_q
    specs = [S1MultimodalRunSpec.from_dict(it) for it in items]

    lease_mgr = SharedLeaseManager(leases_dir, stale_after_sec=float(args.stale_lease_sec)) if ctx.rank == 0 else None
    bundle_cache: dict[tuple[Any, ...], DualPoolBenchmarkBundle] = {}
    completed = 0

    try:
        for spec in specs:
            if args.max_runs > 0 and completed >= int(args.max_runs):
                break
            lease = None
            should_run = False
            if ctx.rank == 0:
                if not is_design_run_completed(runs_dir, spec.run_id, expected_schema=S1_RECEIPT_SCHEMA):
                    assert lease_mgr is not None
                    lease = lease_mgr.try_claim(spec.run_id)
                    should_run = lease is not None
            if ctx.is_distributed:
                flag = torch.tensor([1 if should_run else 0], dtype=torch.int64, device=ctx.device)
                dist.broadcast(flag, src=0)
                should_run = bool(flag.item() > 0)
            if not should_run:
                continue

            bundle = _resolve_bundle_for_spec(
                spec,
                synthetic_pool_dir=args.synthetic_pool_dir.resolve(),
                cache=bundle_cache,
                use_mini_synthetic_fallback=bool(args.mini_synthetic_smoke),
            )
            if ctx.rank == 0:
                print(
                    f"[s1-worker] Claimed {spec.run_id} (suite={spec.suite}, pool={spec.pool_kind}, "
                    f"obj={spec.objective}, scale={spec.scale_id})",
                    flush=True,
                )
            try:
                res = execute_s1_multimodal_run(
                    spec,
                    bundle,
                    out_dir,
                    device=ctx.device,
                    resume=True,
                    eval_draws=int(args.eval_draws),
                    lease_manager=lease_mgr,
                    active_lease=lease,
                )
            finally:
                if ctx.rank == 0 and lease_mgr is not None and lease is not None:
                    lease_mgr.release(lease)

            if res.get("status") == "preempted":
                return PREEMPT_EXIT_CODE
            if res.get("status") == "aborted_lost_lease":
                if ctx.rank == 0:
                    print(
                        f"[s1-worker] Aborted publish on {spec.run_id}: lease ownership lost.",
                        flush=True,
                    )
                continue
            completed += 1
            if ctx.rank == 0:
                tt = (res.get("final_eval") or {}).get("three_tier") or {}
                print(
                    f"[s1-worker] Completed {spec.run_id}: dh_univ_cal={tt.get('delta_h_univ_cal')}, "
                    f"Delta_cal={tt.get('Delta_cal')}",
                    flush=True,
                )
        return 0
    finally:
        if ctx.is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
