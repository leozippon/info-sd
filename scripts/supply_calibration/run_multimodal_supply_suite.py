#!/usr/bin/env python3
"""Supply-Side Calibration & Multimodal Design Runner & Queue Builder (Section 6.1 items 1.1, 1.2, 1.3, 1.4).

Capabilities:
  1. ``--generate-queues``: Writes all canonical execution queue manifests (+ ``.sha256``) under
     ``output/canonical/{s1_1_training_paradigms, s1_2_optimizer_details, s1_3_vocab_fusion, s1_4_multimodal_design}/``.
  2. ``--queue-json``: Spot-safe shared-lease multi-GPU DDP worker draining any ``MultimodalSupplyRunSpec`` queue
     with automatic ``_latest.pt`` preemption recovery and SHA-256 receipt verification.
  3. ``--summarize``: Aggregates completed per-run JSON receipts into canonical summary JSONs (+ ``.sha256``).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.multimodal_design.evaluation import (  # noqa: E402
    DualPoolBenchmarkBundle,
    build_mini_synthetic_gt_bundle_in_memory,
    build_pure_random_multitrack_bundle,
    load_synthetic_gt_pool_bundle,
)
from src.infosd.multimodal_design.spec import (  # noqa: E402
    DECOUPLED_ARCH_ARMS,
    MultimodalSupplyRunSpec,
    SCALE_SPECS,
    STAR_INPUT_AXES,
    STAR_OUTPUT_AXES,
    VOCAB_FUSION_ARMS,
    choose_milestone_epochs,
    slugify_token,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.multimodal_design.training import (  # noqa: E402
    S1_RECEIPT_SCHEMA,
    execute_multimodal_supply_run,
    is_design_run_completed,
)
from src.infosd.core.notation import normalize_infosd_record  # noqa: E402
from src.infosd.supply_demand.training import (  # noqa: E402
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


def build_training_paradigms_queue(*, seed: int = 20261129) -> list[MultimodalSupplyRunSpec]:
    """1.1 Synthetic-Pool Calibration Curves: 6 paradigms x 5 scales on D=25M + D in {5M, 100M} slices."""
    runs: list[MultimodalSupplyRunSpec] = []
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
                MultimodalSupplyRunSpec(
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
                    MultimodalSupplyRunSpec(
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


def build_optimizer_details_queue(*, seed: int = 20261129) -> list[MultimodalSupplyRunSpec]:
    """1.2 Optimizer & Details: Muon vs AdamW, FP32 vs BF16, WD in {0.0, 0.01, 0.1} across 0.5M-35M."""
    runs: list[MultimodalSupplyRunSpec] = []
    scales = ("0.5m", "2m", "8m", "35m")
    objs = ("ar", "mlm_15", "oa_uniform")
    max_ep = 80

    for sc in scales:
        bs, ga = _batch_config_for_scale(sc)
        for obj in objs:
            obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
            # (a) Muon vs AdamW (bf16, wd=0.01)
            runs.append(
                MultimodalSupplyRunSpec(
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
                MultimodalSupplyRunSpec(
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
                    MultimodalSupplyRunSpec(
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


def build_vocab_fusion_queue(*, seed: int = 20261129) -> list[MultimodalSupplyRunSpec]:
    """1.3 Strict Iso-P_total (<1%) Vocabulary & Multimodal Fusion across 8M & 35M."""
    runs: list[MultimodalSupplyRunSpec] = []
    # 1. Synthetic Pool (D=25M, single-track S & dual-track (S, Z_1)): all 10 arms x {8m, 35m} x {ar, mlm_15, mdm}
    for sc in ("8m", "35m"):
        bs, ga = _batch_config_for_scale(sc)
        for obj in ("ar", "mlm_15", "oa_uniform"):
            obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
            for arm in VOCAB_FUSION_ARMS:
                opt = "muon" if arm in ("recommended_iso_ptotal", "recommended_iso_pcore") else "adamw"
                runs.append(
                    MultimodalSupplyRunSpec(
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
                        MultimodalSupplyRunSpec(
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


def build_multimodal_design_queues(
    *, seed: int = 20261129
) -> dict[str, list[MultimodalSupplyRunSpec]]:
    """1.4 Multimodal Design: (i) condition dropout, (ii) star matrix, (iii) read-write decoupled."""
    q_drop: list[MultimodalSupplyRunSpec] = []
    q_star: list[MultimodalSupplyRunSpec] = []
    q_dec: list[MultimodalSupplyRunSpec] = []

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
                        MultimodalSupplyRunSpec(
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
                    MultimodalSupplyRunSpec(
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
                        MultimodalSupplyRunSpec(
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
                MultimodalSupplyRunSpec(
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
                    MultimodalSupplyRunSpec(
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
                MultimodalSupplyRunSpec(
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


def write_queue_manifest(path: Path, suite_id: str, specs: list[MultimodalSupplyRunSpec]) -> str:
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
    return write_json_with_sha256(path, payload)


def generate_all_s1_queues(canonical_root: Path, *, seed: int = 20261129) -> dict[str, Any]:
    """Write all S1.1, S1.2, S1.3, and S1.4 canonical queue JSONs (+ .sha256)."""
    q11 = build_training_paradigms_queue(seed=seed)
    q12 = build_optimizer_details_queue(seed=seed)
    q13 = build_vocab_fusion_queue(seed=seed)
    q14_map = build_multimodal_design_queues(seed=seed)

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


def _resolve_git_commit(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "unknown"


def _log_interp_threshold_epoch(
    epochs: np.ndarray,
    vals: np.ndarray,
    threshold: float,
) -> tuple[float | None, bool]:
    """Return ``(epoch_crossing, is_lower_bound)`` via log-epoch interpolation."""
    if epochs.size == 0:
        return None, False
    for i, val in enumerate(vals):
        if float(val) >= threshold:
            if i == 0:
                return round(float(epochs[0]), 4), False
            denom = max(1e-9, float(vals[i] - vals[i - 1]))
            frac = min(max((threshold - float(vals[i - 1])) / denom, 0.0), 1.0)
            ep_c = math.exp(math.log(max(1e-6, float(epochs[i - 1]))) + frac * (math.log(max(1e-6, float(epochs[i]))) - math.log(max(1e-6, float(epochs[i - 1])))))
            return round(float(ep_c), 4), False
    return round(float(epochs[-1]), 4), True


def _compute_deduplicated_write_dynamics(doc: dict[str, Any]) -> dict[str, Any]:
    """Separate pure-random 5%-asymptote ``E_mem``/``W`` from fixed-threshold ``E_takeoff_abs005``/``W_abs005``."""
    wd_raw = dict(doc.get("write_dynamics") or {})
    pool_kind = str(doc.get("pool_kind") or "")
    traj = [pt for pt in (doc.get("trajectory") or []) if isinstance(pt, dict) and isinstance(pt.get("three_tier"), dict)]
    traj.sort(key=lambda p: float(p.get("epoch", 0.0)))

    epochs = np.asarray([float(p["epoch"]) for p in traj], dtype=np.float64)
    cs = doc.get("corpus_stats") or {}
    pb = doc.get("parameter_breakdown") or {}
    n_train_tokens = float(cs.get("n_train_tokens", (doc.get("run_spec") or {}).get("d_tokens", 0)) or 0.0)
    n_params_core = max(1, int(pb.get("n_params_core", pb.get("n_params_non_embedding", 1)) or 1))

    out: dict[str, Any] = {
        k: v
        for k, v in wd_raw.items()
        if k not in ("E_mem", "E_mem_is_lower_bound", "W")
    }

    if pool_kind.startswith("pure_random"):
        tot_abs = np.asarray(
            [max(0.0, float(p["three_tier"].get("total_absorbed_bits_per_res", 0.0) or 0.0)) for p in traj],
            dtype=np.float64,
        )
        bpp_curve = tot_abs * n_train_tokens / float(n_params_core) if epochs.size > 0 else np.zeros(0, dtype=np.float64)
        e_abs005, lb_abs005 = _log_interp_threshold_epoch(epochs, bpp_curve, 0.05)
        peak_bpp = float(np.max(bpp_curve)) if bpp_curve.size > 0 else float(wd_raw.get("peak_c_eff_core_bits_per_param") or 0.0)
        if peak_bpp > 0.10 and bpp_curve.size > 0:
            e_mem_rel, lb_rel = _log_interp_threshold_epoch(epochs, bpp_curve, 0.05 * peak_bpp)
        else:
            e_mem_rel, lb_rel = None, False
        out["E_gen"] = None
        out["E_mem"] = e_mem_rel
        out["E_mem_is_lower_bound"] = lb_rel
        out["W"] = None
        out["E_takeoff_abs005"] = e_abs005
        out["E_takeoff_abs005_is_lower_bound"] = lb_abs005
        out["W_abs005"] = None
        return out

    # Structured / synthetic / natural pools: E_mem & W (5%-of-pure-random-asymptote) are undefined;
    # fixed absolute residual takeoff (0.05 bits/res) is reported strictly as E_takeoff_abs005 & W_abs005.
    e_gen = wd_raw.get("E_gen")
    r_vals = np.asarray([float(p["three_tier"].get("delta_h_res", 0.0) or 0.0) for p in traj], dtype=np.float64)
    if epochs.size > 0:
        e_abs005, lb_abs005 = _log_interp_threshold_epoch(epochs, r_vals, 0.05)
    else:
        e_abs005, lb_abs005 = None, False
    w_abs005 = (
        round(float(e_abs005) / max(1e-6, float(e_gen)), 4)
        if (e_abs005 is not None and e_gen is not None and float(e_gen) > 0.0)
        else None
    )
    out["E_gen"] = e_gen
    out["E_mem"] = None
    out["W"] = None
    out["E_takeoff_abs005"] = e_abs005
    out["E_takeoff_abs005_is_lower_bound"] = lb_abs005
    out["W_abs005"] = w_abs005
    if wd_raw.get("E_mem") is not None:
        out["E_takeoff_abs010"] = wd_raw.get("E_mem")
        out["E_takeoff_abs010_is_lower_bound"] = wd_raw.get("E_mem_is_lower_bound")
        out["W_abs010"] = wd_raw.get("W")
    return out


def _extract_terminal_endpoint_metrics(doc: dict[str, Any]) -> dict[str, float | None]:
    """Extract strictly the single terminal ``final_eval`` metrics of one independent run."""
    fe = doc.get("final_eval") or {}
    tt = fe.get("three_tier") or {}
    wd = doc.get("write_dynamics") or {}
    ddg = fe.get("downstream_ddg") or {}
    seen_ddg = (ddg.get("seen_family") or {}).get("mean_spearman_rho")
    unseen_ddg = (ddg.get("unseen_family") or {}).get("mean_spearman_rho")

    def _f(v: Any) -> float | None:
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            return float(v)
        return None

    return {
        "delta_h_univ_cal": _f(tt.get("delta_h_univ_cal")),
        "delta_h_univ": _f(tt.get("delta_h_univ")),
        "Delta_cal": _f(tt.get("Delta_cal")),
        "delta_h_spec": _f(tt.get("delta_h_spec")),
        "delta_h_res": _f(tt.get("delta_h_res")),
        "c_eff_core_bits_per_param": _f(wd.get("final_c_eff_core_bits_per_param")),
        "seen_ddg_spearman": _f(seen_ddg),
        "unseen_ddg_spearman": _f(unseen_ddg),
    }


def _paired_endpoint_bootstrap_ci(
    diffs: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Non-parametric paired bootstrap 95% CI & exact sign-flip p-value over independent model pairs."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n_pairs": 0, "mean_diff": None, "ci95_low": None, "ci95_high": None}
    mean_d = float(np.mean(arr))
    med_d = float(np.median(arr))
    if n == 1:
        return {
            "n_pairs": 1,
            "mean_diff": round(mean_d, 6),
            "median_diff": round(med_d, 6),
            "bootstrap_se": 0.0,
            "ci95_low": round(mean_d, 6),
            "ci95_high": round(mean_d, 6),
            "exact_sign_flip_p_two_sided": 1.0,
        }
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(arr[idx], axis=1)
    se = float(np.std(boot_means, ddof=1))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])

    # Exact Rademacher sign-flip two-sided test when n <= 16, else Monte Carlo sign-flip
    if n <= 16:
        signs = np.asarray(
            [[1.0 if ((mask >> j) & 1) == 0 else -1.0 for j in range(n)] for mask in range(1 << n)],
            dtype=np.float64,
        )
        null_means = np.abs(signs @ arr) / float(n)
        p_val = float(np.mean(null_means >= abs(mean_d) - 1e-15))
    else:
        flips = rng.choice(np.asarray([-1.0, 1.0]), size=(10000, n))
        null_means = np.abs(np.mean(flips * arr[None, :], axis=1))
        p_val = float((1 + np.sum(null_means >= abs(mean_d) - 1e-15)) / 10001.0)

    return {
        "n_pairs": n,
        "mean_diff": round(mean_d, 6),
        "median_diff": round(med_d, 6),
        "bootstrap_se": round(se, 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
        "exact_sign_flip_p_two_sided": round(p_val, 6),
    }


def compute_optimizer_endpoint_paired_contrasts(
    docs: list[dict[str, Any]],
    *,
    baseline_docs: list[dict[str, Any]] | None = None,
    n_boot: int = 2000,
    seed: int = 20261203,
) -> dict[str, Any] | None:
    """Compute S1.2 precision, optimizer, and weight-decay paired CIs strictly on terminal ``final_eval`` endpoints."""
    s12_docs = [d for d in docs if str(d.get("suite")) == "s1_2_optimizer"]
    if not s12_docs:
        return None

    all_pool = list(s12_docs) + list(baseline_docs or [])
    by_cond: dict[tuple[str, str, str, float, int, int], dict[tuple[str, str], dict[str, Any]]] = {}
    for d in all_pool:
        rs = d.get("run_spec") or {}
        if rs.get("vocab_fusion_arm", "v20_baseline") != "v20_baseline":
            continue
        if float(rs.get("cond_drop_prob", 0.0) or 0.0) != 0.0 or rs.get("cond_modality", "none") != "none":
            continue
        cond_key = (
            str(d.get("pool_kind")),
            str(rs.get("optimizer")),
            str(rs.get("precision")),
            round(float(rs.get("weight_decay", 0.01)), 6),
            int(rs.get("d_tokens", 0) or 0),
            int(rs.get("max_epochs", 0) or 0),
        )
        pair_key = (str(rs.get("objective")), str(rs.get("scale_id")))
        bucket = by_cond.setdefault(cond_key, {})
        # Prefer explicit s1_2 receipt if duplicate exists, otherwise s1_1 matched baseline
        if pair_key not in bucket or str(d.get("suite")) == "s1_2_optimizer":
            bucket[pair_key] = d

    contrast_defs = [
        (
            "precision_fp32_strict_vs_bf16",
            ("synthetic_gt_100m", "adamw", "fp32_strict", 0.01, 25_000_000, 80),
            ("synthetic_gt_100m", "adamw", "bf16", 0.01, 25_000_000, 80),
        ),
        (
            "optimizer_muon_vs_adamw",
            ("synthetic_gt_100m", "muon", "bf16", 0.01, 25_000_000, 80),
            ("synthetic_gt_100m", "adamw", "bf16", 0.01, 25_000_000, 80),
        ),
        (
            "weight_decay_0p0_vs_0p01",
            ("synthetic_gt_100m", "adamw", "bf16", 0.0, 25_000_000, 80),
            ("synthetic_gt_100m", "adamw", "bf16", 0.01, 25_000_000, 80),
        ),
        (
            "weight_decay_0p1_vs_0p01",
            ("synthetic_gt_100m", "adamw", "bf16", 0.1, 25_000_000, 80),
            ("synthetic_gt_100m", "adamw", "bf16", 0.01, 25_000_000, 80),
        ),
        (
            "weight_decay_0p1_vs_0p0",
            ("synthetic_gt_100m", "adamw", "bf16", 0.1, 25_000_000, 80),
            ("synthetic_gt_100m", "adamw", "bf16", 0.0, 25_000_000, 80),
        ),
    ]

    metrics_list = (
        "delta_h_univ_cal",
        "delta_h_univ",
        "Delta_cal",
        "delta_h_spec",
        "delta_h_res",
        "c_eff_core_bits_per_param",
        "seen_ddg_spearman",
        "unseen_ddg_spearman",
    )

    contrasts_out: dict[str, Any] = {}
    for cname, treat_ck, base_ck in contrast_defs:
        treat_map = by_cond.get(treat_ck) or {}
        base_map = by_cond.get(base_ck) or {}
        shared_keys = sorted(set(treat_map.keys()) & set(base_map.keys()))
        if not shared_keys:
            continue

        pairs_detail: list[dict[str, Any]] = []
        diffs_by_metric: dict[str, list[float]] = {m: [] for m in metrics_list}
        diffs_by_obj: dict[str, dict[str, list[float]]] = {}

        for obj, sc in shared_keys:
            t_doc = treat_map[(obj, sc)]
            b_doc = base_map[(obj, sc)]
            t_m = _extract_terminal_endpoint_metrics(t_doc)
            b_m = _extract_terminal_endpoint_metrics(b_doc)
            row_diff: dict[str, float | None] = {}
            for m in metrics_list:
                tv, bv = t_m.get(m), b_m.get(m)
                if tv is not None and bv is not None:
                    dv = float(tv - bv)
                    row_diff[m] = round(dv, 6)
                    diffs_by_metric[m].append(dv)
                    diffs_by_obj.setdefault(obj, {}).setdefault(m, []).append(dv)
                else:
                    row_diff[m] = None
            pairs_detail.append(
                {
                    "objective": obj,
                    "scale_id": sc,
                    "treatment_run_id": t_doc["run_id"],
                    "baseline_run_id": b_doc["run_id"],
                    "diff_treatment_minus_baseline": row_diff,
                }
            )

        contrasts_out[cname] = {
            "n_independent_model_pairs": len(shared_keys),
            "unit_of_analysis": "run_terminal_final_eval_only",
            "milestone_pooling_used": False,
            "bootstrap_draws": int(n_boot),
            "metrics": {
                m: _paired_endpoint_bootstrap_ci(diffs_by_metric[m], n_boot=n_boot, seed=seed + idx_m)
                for idx_m, m in enumerate(metrics_list)
                if diffs_by_metric[m]
            },
            "by_objective": {
                obj: {
                    m: _paired_endpoint_bootstrap_ci(vals, n_boot=n_boot, seed=seed + 100 + idx_m)
                    for idx_m, (m, vals) in enumerate(sorted(m_map.items()))
                    if vals
                }
                for obj, m_map in sorted(diffs_by_obj.items())
            },
            "pairs": pairs_detail,
        }

    if not contrasts_out:
        return None
    return {
        "methodology": (
            "Model-level paired non-parametric bootstrap (95% percentile CI + exact 2^n Rademacher sign-flip p-value) "
            "evaluated strictly on the single terminal final_eval point of each independent (objective, scale_id) run pair; "
            "intermediate milestone epochs are never pooled."
        ),
        "contrasts": contrasts_out,
    }


def summarize_s1_runs_dir(
    runs_dir: Path,
    out_json: Path,
    *,
    baseline_runs_dir: Path | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Aggregate completed S1 receipts into a clean summary JSON + SHA-256."""
    rows: list[dict[str, Any]] = []
    docs: list[dict[str, Any]] = []
    h_bundle = hashlib.sha256()
    for jp in sorted(runs_dir.glob("*.json")):
        if jp.name.endswith(".sha256"):
            continue
        raw_bytes = jp.read_bytes()
        doc = normalize_infosd_record(json.loads(raw_bytes.decode("utf-8")))
        if not isinstance(doc, dict) or doc.get("schema") != S1_RECEIPT_SCHEMA:
            continue
        h_bundle.update(jp.name.encode("utf-8"))
        h_bundle.update(hashlib.sha256(raw_bytes).digest())
        docs.append(doc)
        fe = doc.get("final_eval") or {}
        dedup_wd = _compute_deduplicated_write_dynamics(doc)
        rs = doc.get("run_spec") or {}
        rows.append(
            {
                "run_id": doc["run_id"],
                "suite": doc["suite"],
                "pool_kind": doc["pool_kind"],
                "objective": rs.get("objective"),
                "scale_id": rs.get("scale_id"),
                "optimizer": rs.get("optimizer"),
                "precision": rs.get("precision"),
                "weight_decay": rs.get("weight_decay"),
                "E_gen": dedup_wd.get("E_gen"),
                "E_mem": dedup_wd.get("E_mem"),
                "W": dedup_wd.get("W"),
                "E_takeoff_abs005": dedup_wd.get("E_takeoff_abs005"),
                "W_abs005": dedup_wd.get("W_abs005"),
                "parameter_breakdown": doc.get("parameter_breakdown"),
                "write_dynamics": dedup_wd,
                "three_tier": fe.get("three_tier"),
                "b_ext": fe.get("b_ext"),
                "output_chain_rule": fe.get("output_chain_rule"),
                "decoupled_write": fe.get("decoupled_write"),
                "cross_mask_ood": fe.get("cross_mask_ood"),
                "downstream_ddg": fe.get("downstream_ddg"),
                "wall_sec": doc.get("wall_sec"),
            }
        )

    eff_base_dir = baseline_runs_dir
    if eff_base_dir is None:
        cand_s11 = runs_dir.parent.parent / "s1_1_training_paradigms" / "runs"
        if cand_s11.is_dir() and cand_s11.resolve() != runs_dir.resolve():
            eff_base_dir = cand_s11

    base_docs: list[dict[str, Any]] = []
    if eff_base_dir is not None and eff_base_dir.is_dir():
        for bp in sorted(eff_base_dir.glob("*.json")):
            if bp.name.endswith(".sha256"):
                continue
            bdoc = json.loads(bp.read_text(encoding="utf-8"))
            if isinstance(bdoc, dict) and bdoc.get("schema") == S1_RECEIPT_SCHEMA:
                base_docs.append(bdoc)

    paired_s12 = compute_optimizer_endpoint_paired_contrasts(docs, baseline_docs=base_docs)

    payload: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _resolve_git_commit(git_commit),
        "bundle_sha256": h_bundle.hexdigest(),
        "n_completed_runs": len(rows),
    }
    if paired_s12 is not None:
        payload["paired_endpoint_contrasts"] = paired_s12
    payload["runs"] = rows
    assert_no_forbidden_infra_strings(payload, label=out_json.name)
    write_json_with_sha256(out_json, payload)
    return payload


def _resolve_bundle_for_spec(
    spec: MultimodalSupplyRunSpec,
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
    p.add_argument("--git-commit", type=str, default=None)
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
        summary = summarize_s1_runs_dir(
            out_root / "runs",
            out_root / "s1_multimodal_summary.json",
            git_commit=args.git_commit,
        )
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
    specs = [MultimodalSupplyRunSpec.from_dict(it) for it in items]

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
                res = execute_multimodal_supply_run(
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
