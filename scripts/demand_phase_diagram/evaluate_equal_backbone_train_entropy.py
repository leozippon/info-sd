#!/usr/bin/env python3
"""Re-evaluate Section 6.2.3 (`s2_3_semisynthetic_temp`) training entropy on equal-weight backbones.

Audits and resolves the legacy `eval_train_sub` backbone-composition mismatch in the ProteinMPNN
semi-synthetic temperature sweep (`M = 256`, `T in {0.1, 0.3, 0.7, 1.2}` x `{AR, MLM-15%, MDM}`,
12 models; plus wide-backbone control `M = 2,000`, `T = 0.1` x `{AR, MLM-15%, MDM}`, 3 models +
24 trajectory milestones):
  1. Verifies that legacy `eval_train_sub_T*.npz` (`train_recs[:1024]`) covered only the first
     `16 / 256` training backbones (`64` seqs/backbone, mean length `164.25` AA) rather than
     equal-weight sampling across all `256 / 256` training backbones (`4` seqs/backbone = `1,024`
     sequences, mean length `184.64` AA, matching `eval_unseen_homolog_T*.npz` identically).
  2. Deterministically constructs equal-weight training evaluation splits:
       - `M = 256` (`T0p1, T0p3, T0p7, T1p2`): `4` sequences x `256` backbones = `1,024` sequences
         covering `256 / 256` backbones with exact `1/256` backbone weights matching `unseen_homolog`.
       - `M = 2,000` (`T0p1_M2000`): `2` sequences x `2,000` backbones = `4,000` sequences covering
         `2,000 / 2,000` backbones with exact `1/2,000` weights, plus a `1,024`-sequence split
         matching the exact `1,024` backbones of `eval_unseen_homolog_T0p1_M2000.npz`.
  3. Evaluates `H_train` (legacy, equal-backbone, and full-population `16,384` / `37,802` sequences,
     both native & LOO and scalar-temperature calibrated) alongside `H_unseen_homolog` and
     `H_unseen_fold` on all 15 final checkpoints (and `M = 2,000` milestones), recomputing
     `memorization_gap = H_unseen_homolog - H_train_equal` (`delta_h_res`) and Eq. (4) `delta_h_spec`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.distributed_eval import (  # noqa: E402
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.infosd.supply_demand.corpus import (  # noqa: E402
    AnnotatedSequence,
    atomic_write_json_with_sha256,
    load_packed_split_npz,
    save_packed_split_npz,
    sha256_file,
)
from src.infosd.supply_demand.evaluation import (  # noqa: E402
    DEFAULT_LOO_PROBES,
    NUM_EVAL_STRATA,
    compute_three_tier_decomposition,
    evaluate_split_loo,
    evaluate_split_native,
)
from src.infosd.supply_demand.model import VariableLengthProteinTransformer  # noqa: E402
from src.infosd.supply_demand.objectives import PackedSequenceStore  # noqa: E402
from src.infosd.supply_demand.spec import (  # noqa: E402
    AA20,
    LOG2_20,
    Stage2RunSpec,
    canonicalize_objective,
    objective_display_name,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.core.notation import load_infosd_json  # noqa: E402

SPLITS_MANIFEST_SCHEMA = "s2_3_equal_backbone_eval_splits_manifest"
EVAL_RECEIPTS_SCHEMA = "s2_3_equal_backbone_eval_receipts"
SUMMARY_SCHEMA = "s2_3_equal_256backbone_train_eval_summary"

M256_ARMS: tuple[str, ...] = ("T0p1", "T0p3", "T0p7", "T1p2")
M2000_ARM = "T0p1_M2000"
OBJ_ORDER_3WAY: tuple[str, ...] = ("ar", "mlm_15", "mdm")


def resolve_git_commit(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def compute_combined_sha256(mapping: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(mapping.keys()):
        h.update(f"{k}:{mapping[k]}\n".encode("utf-8"))
    return h.hexdigest()


def extract_knob3_backbone_id(seq_id: str) -> str:
    """Parse backbone identifier from `{arm_id}_{tr|hm|uf}_{backbone_id}_{sample_idx}`."""
    parts = str(seq_id).strip().split("_")
    for idx, tok in enumerate(parts):
        if tok in ("tr", "hm", "uf") and idx + 2 <= len(parts):
            return "_".join(parts[idx + 1 : -1])
    return str(seq_id)


def decode_store_to_records(
    store: PackedSequenceStore,
    meta: Mapping[str, np.ndarray],
) -> list[AnnotatedSequence]:
    aa_arr = np.asarray(list(AA20), dtype="<U1")
    flat = store.tokens_flat
    offs = store.offsets
    ids = meta["ids"].tolist()
    chs = meta["cath_h"].tolist()
    cts = meta["cath_t"].tolist()
    out: list[AnnotatedSequence] = []
    for i in range(store.n_sequences):
        s0, s1 = int(offs[i]), int(offs[i + 1])
        sq = "".join(aa_arr[flat[s0:s1]].tolist())
        out.append(
            AnnotatedSequence(
                seq_id=str(ids[i]),
                sequence=sq,
                cath_h=str(chs[i]),
                cath_t=str(cts[i]),
            )
        )
    return out


def build_equal_weight_backbone_split(
    train_records: Sequence[AnnotatedSequence],
    *,
    seqs_per_backbone: int,
    backbone_order: Sequence[str] | None = None,
    seed: int = 20261128,
) -> tuple[list[AnnotatedSequence], dict[str, Any]]:
    """Deterministically sample exact `seqs_per_backbone` sequences from every training backbone."""
    by_bb: dict[str, list[AnnotatedSequence]] = defaultdict(list)
    seen_order: list[str] = []
    for rec in train_records:
        bb = extract_knob3_backbone_id(rec.seq_id)
        if bb not in by_bb:
            seen_order.append(bb)
        by_bb[bb].append(rec)

    ordered_bbs = list(backbone_order) if backbone_order is not None else seen_order
    k = int(seqs_per_backbone)
    if k <= 0:
        raise ValueError(f"seqs_per_backbone must be >= 1, got {k}")

    selected: list[AnnotatedSequence] = []
    for bb_idx, bb in enumerate(ordered_bbs):
        pool = by_bb.get(bb, [])
        if len(pool) < k:
            raise ValueError(
                f"Backbone {bb!r} has only {len(pool)} sequences in train split, need {k}"
            )
        # Sort deterministically by seq_id then draw k without replacement using per-backbone RNG
        pool_sorted = sorted(pool, key=lambda r: r.seq_id)
        rng = np.random.default_rng(int(seed) + bb_idx * 1009)
        chosen_idx = sorted(int(x) for x in rng.choice(len(pool_sorted), size=k, replace=False))
        for i in chosen_idx:
            selected.append(pool_sorted[i])

    bb_counts = Counter(extract_knob3_backbone_id(r.seq_id) for r in selected)
    stats = {
        "n_sequences": len(selected),
        "n_distinct_backbones": len(bb_counts),
        "seqs_per_backbone_min": min(bb_counts.values()) if bb_counts else 0,
        "seqs_per_backbone_max": max(bb_counts.values()) if bb_counts else 0,
        "is_exact_equal_weight": bool(
            len(bb_counts) == len(ordered_bbs)
            and all(c == k for c in bb_counts.values())
        ),
        "mean_length": (
            float(sum(r.length for r in selected)) / float(len(selected)) if selected else 0.0
        ),
        "total_tokens": int(sum(r.length for r in selected)),
    }
    return selected, stats


def audit_split_backbone_coverage(
    records: Sequence[AnnotatedSequence],
) -> dict[str, Any]:
    counts = Counter(extract_knob3_backbone_id(r.seq_id) for r in records)
    return {
        "n_sequences": len(records),
        "n_distinct_backbones": len(counts),
        "seqs_per_backbone_min": min(counts.values()) if counts else 0,
        "seqs_per_backbone_max": max(counts.values()) if counts else 0,
        "mean_length": (
            round(float(sum(r.length for r in records)) / float(len(records)), 5)
            if records
            else 0.0
        ),
        "total_tokens": int(sum(r.length for r in records)),
    }


def build_s2_3_equal_backbone_splits(
    *,
    stage2_bundle_dir: Path,
    knob3_m2000_bundle_dir: Path,
    splits_out_dir: Path,
    seed: int = 20261128,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Construct equal-weight `eval_train` splits across all 256 (`M=256`) and 2,000 (`M=2000`) backbones."""
    t0 = time.perf_counter()
    commit = resolve_git_commit(git_commit)
    stage2_bundle_dir = stage2_bundle_dir.resolve()
    knob3_m2000_bundle_dir = knob3_m2000_bundle_dir.resolve()
    splits_out_dir = splits_out_dir.resolve()
    splits_out_dir.mkdir(parents=True, exist_ok=True)

    s2_manifest = json.loads((stage2_bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    m2k_manifest = json.loads(
        (knob3_m2000_bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    bundle_shas = {
        "stage2_bundle": sha256_file(stage2_bundle_dir / "bundle_manifest.json"),
        "knob3_m2000_bundle": sha256_file(knob3_m2000_bundle_dir / "bundle_manifest.json"),
    }
    combined_sha = compute_combined_sha256(bundle_shas)

    arms_info: dict[str, Any] = {}

    # 1. M=256 arms (T0p1, T0p3, T0p7, T1p2): 4 seqs x 256 backbones = 1,024 seqs
    for arm_id in M256_ARMS:
        tr_store, tr_meta = load_packed_split_npz(stage2_bundle_dir / f"splits/train_{arm_id}.npz")
        sub_store, sub_meta = load_packed_split_npz(
            stage2_bundle_dir / f"splits/eval_train_sub_{arm_id}.npz"
        )
        hm_store, hm_meta = load_packed_split_npz(
            stage2_bundle_dir / f"splits/eval_unseen_homolog_{arm_id}.npz"
        )
        uf_store, uf_meta = load_packed_split_npz(
            stage2_bundle_dir / f"splits/eval_unseen_fold_{arm_id}.npz"
        )

        tr_recs = decode_store_to_records(tr_store, tr_meta)
        sub_recs = decode_store_to_records(sub_store, sub_meta)
        hm_recs = decode_store_to_records(hm_store, hm_meta)
        uf_recs = decode_store_to_records(uf_store, uf_meta)

        hm_bb_order = list(dict.fromkeys(extract_knob3_backbone_id(r.seq_id) for r in hm_recs))
        eq_recs, eq_stats = build_equal_weight_backbone_split(
            tr_recs,
            seqs_per_backbone=4,
            backbone_order=hm_bb_order,
            seed=seed,
        )
        out_npz = splits_out_dir / f"eval_train_equal256_{arm_id}.npz"
        saved_meta = save_packed_split_npz(out_npz, eq_recs)
        saved_meta["sha256"] = sha256_file(out_npz)

        arm_m = s2_manifest["arms"][arm_id]
        arms_info[arm_id] = {
            "arm_id": arm_id,
            "M_backbones": 256,
            "temperature": float(arm_m["temperature"]),
            "H_mpnn_bits_per_res": float(arm_m["H_mpnn_bits_per_res"]),
            "H_mpnn_homolog_bits_per_res": float(arm_m["H_mpnn_homolog_bits_per_res"]),
            "H_mpnn_unseen_fold_bits_per_res": float(arm_m["H_mpnn_unseen_fold_bits_per_res"]),
            "train_full_coverage": audit_split_backbone_coverage(tr_recs),
            "legacy_eval_train_sub_coverage": audit_split_backbone_coverage(sub_recs),
            "equal_backbone_eval_train_coverage": {
                **eq_stats,
                "file": out_npz.name,
                "sha256": saved_meta["sha256"],
            },
            "eval_unseen_homolog_coverage": audit_split_backbone_coverage(hm_recs),
            "eval_unseen_fold_coverage": audit_split_backbone_coverage(uf_recs),
        }

    # 2. M=2000 wide-backbone control (`T0p1_M2000`):
    #    (a) `2` seqs x `2,000` backbones = `4,000` seqs (all 2,000 backbones equal weight)
    #    (b) `1` seq x `1,024` homolog backbones = `1,024` seqs (1-to-1 matched to unseen_homolog)
    tr_m2k_s, tr_m2k_m = load_packed_split_npz(
        knob3_m2000_bundle_dir / f"splits/train_{M2000_ARM}.npz"
    )
    sub_m2k_s, sub_m2k_m = load_packed_split_npz(
        knob3_m2000_bundle_dir / f"splits/eval_train_sub_{M2000_ARM}.npz"
    )
    hm_m2k_s, hm_m2k_m = load_packed_split_npz(
        knob3_m2000_bundle_dir / f"splits/eval_unseen_homolog_{M2000_ARM}.npz"
    )
    uf_m2k_s, uf_m2k_m = load_packed_split_npz(
        knob3_m2000_bundle_dir / f"splits/eval_unseen_fold_{M2000_ARM}.npz"
    )

    tr_m2k_recs = decode_store_to_records(tr_m2k_s, tr_m2k_m)
    sub_m2k_recs = decode_store_to_records(sub_m2k_s, sub_m2k_m)
    hm_m2k_recs = decode_store_to_records(hm_m2k_s, hm_m2k_m)
    uf_m2k_recs = decode_store_to_records(uf_m2k_s, uf_m2k_m)

    all_2000_bbs = sorted({extract_knob3_backbone_id(r.seq_id) for r in tr_m2k_recs})
    eq2k_recs, eq2k_stats = build_equal_weight_backbone_split(
        tr_m2k_recs,
        seqs_per_backbone=2,
        backbone_order=all_2000_bbs,
        seed=seed,
    )
    out_eq2k = splits_out_dir / f"eval_train_equal2000_{M2000_ARM}.npz"
    meta_eq2k = save_packed_split_npz(out_eq2k, eq2k_recs)
    meta_eq2k["sha256"] = sha256_file(out_eq2k)

    hm_1024_bbs = list(dict.fromkeys(extract_knob3_backbone_id(r.seq_id) for r in hm_m2k_recs))
    match1k_recs, match1k_stats = build_equal_weight_backbone_split(
        tr_m2k_recs,
        seqs_per_backbone=1,
        backbone_order=hm_1024_bbs,
        seed=seed,
    )
    out_match1k = splits_out_dir / f"eval_train_matched1024_{M2000_ARM}.npz"
    meta_match1k = save_packed_split_npz(out_match1k, match1k_recs)
    meta_match1k["sha256"] = sha256_file(out_match1k)

    arm_m2k = m2k_manifest["arms"][M2000_ARM]
    arms_info[M2000_ARM] = {
        "arm_id": M2000_ARM,
        "M_backbones": 2000,
        "temperature": float(arm_m2k["temperature"]),
        "H_mpnn_bits_per_res": float(arm_m2k["H_mpnn_bits_per_res"]),
        "H_mpnn_homolog_bits_per_res": float(arm_m2k["H_mpnn_homolog_bits_per_res"]),
        "H_mpnn_unseen_fold_bits_per_res": float(arm_m2k["H_mpnn_unseen_fold_bits_per_res"]),
        "train_full_coverage": audit_split_backbone_coverage(tr_m2k_recs),
        "legacy_eval_train_sub_coverage": audit_split_backbone_coverage(sub_m2k_recs),
        "equal_backbone_eval_train_coverage": {
            **eq2k_stats,
            "file": out_eq2k.name,
            "sha256": meta_eq2k["sha256"],
        },
        "homolog_matched_1024_eval_train_coverage": {
            **match1k_stats,
            "file": out_match1k.name,
            "sha256": meta_match1k["sha256"],
        },
        "eval_unseen_homolog_coverage": audit_split_backbone_coverage(hm_m2k_recs),
        "eval_unseen_fold_coverage": audit_split_backbone_coverage(uf_m2k_recs),
    }

    manifest = {
        "schema": SPLITS_MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "bundle_sha256": combined_sha,
        "source_bundle_sha256s": bundle_shas,
        "seed": int(seed),
        "arms": arms_info,
        "build_wall_sec": round(time.perf_counter() - t0, 2),
    }
    assert_no_forbidden_infra_strings(manifest, label=SPLITS_MANIFEST_SCHEMA)
    atomic_write_json_with_sha256(
        splits_out_dir / "equal_backbone_splits_manifest.json", manifest
    )
    return manifest


def _eval_single_split_full(
    model: torch.nn.Module,
    store: PackedSequenceStore,
    *,
    objective: str,
    batch_size: int,
    precision: str,
    n_draws: int,
    loo_probes: int,
    native_seed: int,
    loo_seed: int,
) -> dict[str, Any]:
    nat = evaluate_split_native(
        model,
        store,
        objective=objective,
        batch_size=batch_size,
        precision=precision,
        n_draws=n_draws,
        eval_seed=native_seed,
        eval_temperature_calibration=True,
    )
    canon_obj = canonicalize_objective(objective)
    if canon_obj == "ar":
        loo_bits = float(nat["bits_per_res"])
    else:
        loo_res = evaluate_split_loo(
            model,
            store,
            objective=canon_obj,
            batch_size=batch_size,
            precision=precision,
            n_probes=loo_probes,
            eval_seed=loo_seed,
        )
        loo_bits = float(loo_res["bits_per_res"])
    tcal = nat.get("temperature_calibration") or {}
    return {
        "n_sequences": int(nat["n_sequences"]),
        "total_residues": int(nat["total_residues"]),
        "bits_per_res": float(nat["bits_per_res"]),
        "seq_mean_bits_per_res": float(nat["seq_mean_bits_per_res"]),
        "calibrated_bits_per_res": float(tcal["calibrated_bits_per_tok"]),
        "Delta_cal": float(tcal["Delta_cal"]),
        "optimal_temperature": float(tcal["optimal_temperature"]),
        "token_accuracy": float(nat["token_accuracy"]),
        "loo_bits_per_res": loo_bits,
    }


@torch.no_grad()
def evaluate_s2_3_checkpoints(
    *,
    s2b_checkpoints_dir: Path,
    m2000_checkpoints_dir: Path,
    stage2_bundle_dir: Path,
    knob3_m2000_bundle_dir: Path,
    equal_splits_dir: Path,
    out_eval_json: Path,
    include_m2000_milestones: bool = True,
    device: str = "auto",
    gpus: str = "",
    no_multi_gpu: bool = False,
    shard_index: int = 0,
    num_shards: int = 1,
    batch_size: int = 256,
    n_draws: int = NUM_EVAL_STRATA,
    loo_probes: int = DEFAULT_LOO_PROBES,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Forward-evaluate all 12 M=256 + 3 M=2000 final checkpoints (plus M=2000 milestones)."""
    t0 = time.perf_counter()

    splits_manifest = json.loads(
        (equal_splits_dir / "equal_backbone_splits_manifest.json").read_text(encoding="utf-8")
    )

    s2b_ckpts = sorted(s2b_checkpoints_dir.glob("s2b_t*_final.pt"))
    m2k_final_ckpts = sorted(m2000_checkpoints_dir.glob("p2_knob3_m2000_*_final.pt"))
    if len(s2b_ckpts) != 12:
        raise FileNotFoundError(
            f"Expected 12 s2b_t*_final.pt checkpoints in {s2b_checkpoints_dir}, found {len(s2b_ckpts)}"
        )
    if len(m2k_final_ckpts) != 3:
        raise FileNotFoundError(
            f"Expected 3 p2_knob3_m2000_*_final.pt checkpoints in {m2000_checkpoints_dir}, found {len(m2k_final_ckpts)}"
        )
    ms_ckpts = (
        sorted(m2000_checkpoints_dir.glob("p2_knob3_m2000_*_e0*.pt"))
        if include_m2000_milestones
        else []
    )
    final_list = list(s2b_ckpts) + list(m2k_final_ckpts)
    all_work_items: list[tuple[Path, bool]] = [
        *((p, False) for p in final_list),
        *((p, True) for p in ms_ckpts),
    ]

    gpu_ids = resolve_visible_gpu_ids(gpus or None)
    if (
        int(num_shards) == 1
        and not no_multi_gpu
        and os.environ.get("PLM_DISABLE_AUTOSPAWN", "0") != "1"
        and str(device).strip().lower() in ("", "auto")
        and len(gpu_ids) >= 2
        and len(all_work_items) >= 2
    ):
        n_shards = min(len(gpu_ids), len(all_work_items))
        out_eval_json = out_eval_json.resolve()
        out_eval_json.parent.mkdir(parents=True, exist_ok=True)
        script_path = str(Path(__file__).resolve())
        shard_paths = [
            out_eval_json.with_name(f".{out_eval_json.stem}.shard_{s}_of_{n_shards}.json")
            for s in range(n_shards)
        ]

        def _build_shard_cmd(_idx: int, s_idx: int, _gpu_tok: str) -> list[str]:
            cmd = [
                sys.executable,
                script_path,
                "--mode",
                "eval_checkpoints",
                "--stage2-bundle-dir",
                str(stage2_bundle_dir),
                "--knob3-m2000-bundle-dir",
                str(knob3_m2000_bundle_dir),
                "--equal-splits-dir",
                str(equal_splits_dir),
                "--s2b-checkpoints-dir",
                str(s2b_checkpoints_dir),
                "--m2000-checkpoints-dir",
                str(m2000_checkpoints_dir),
                "--out-eval-json",
                str(shard_paths[s_idx]),
                "--device",
                "auto",
                "--batch-size",
                str(batch_size),
                "--n-draws",
                str(n_draws),
                "--loo-probes",
                str(loo_probes),
                "--shard-index",
                str(s_idx),
                "--num-shards",
                str(n_shards),
                "--no-multi-gpu",
            ]
            if not include_m2000_milestones:
                cmd.append("--skip-m2000-milestones")
            if git_commit:
                cmd.extend(["--git-commit", str(git_commit)])
            return cmd

        try:
            run_multi_gpu_job_queue(
                list(range(n_shards)),
                _build_shard_cmd,
                gpus=gpu_ids[:n_shards],
                label="s2-3-equal-backbone-eval",
            )
            shard_docs = [json.loads(sp.read_text(encoding="utf-8")) for sp in shard_paths]
        finally:
            for sp in shard_paths:
                sp.unlink(missing_ok=True)
                sp.with_name(f"{sp.name}.sha256").unlink(missing_ok=True)

        final_order = {p.name: idx for idx, p in enumerate(final_list)}
        ms_order = {p.name: idx for idx, p in enumerate(ms_ckpts)}
        merged_finals: list[dict[str, Any]] = []
        merged_milestones: list[dict[str, Any]] = []
        for doc in shard_docs:
            merged_finals.extend(doc.get("final_models", []))
            merged_milestones.extend(doc.get("m2000_milestones", []))

        merged_finals.sort(
            key=lambda r: final_order.get(str(r.get("checkpoint_file", "")), 0)
        )
        merged_milestones.sort(
            key=lambda r: ms_order.get(str(r.get("checkpoint_file", "")), 0)
        )

        payload = {
            "schema": EVAL_RECEIPTS_SCHEMA,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_commit": git_commit or "staged_remote",
            "bundle_sha256": splits_manifest["bundle_sha256"],
            "shard_index": 0,
            "num_shards": 1,
            "n_final_models_evaluated": len(merged_finals),
            "n_m2000_milestones_evaluated": len(merged_milestones),
            "final_models": merged_finals,
            "m2000_milestones": merged_milestones,
            "total_wall_sec": round(time.perf_counter() - t0, 2),
        }
        assert_no_forbidden_infra_strings(payload, label=EVAL_RECEIPTS_SCHEMA)
        atomic_write_json_with_sha256(out_eval_json, payload)
        return payload

    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if str(device).strip().lower() in ("", "auto")
        else torch.device(device)
    )
    if dev.type == "cuda" and dev.index is not None:
        torch.cuda.set_device(dev.index)

    # Preload stores by arm_id
    stores_by_arm: dict[str, dict[str, PackedSequenceStore]] = {}
    for arm_id in M256_ARMS:
        stores_by_arm[arm_id] = {
            "legacy_sub": load_packed_split_npz(
                stage2_bundle_dir / f"splits/eval_train_sub_{arm_id}.npz"
            )[0],
            "equal_bb": load_packed_split_npz(
                equal_splits_dir / f"eval_train_equal256_{arm_id}.npz"
            )[0],
            "train_full": load_packed_split_npz(
                stage2_bundle_dir / f"splits/train_{arm_id}.npz"
            )[0],
            "unseen_homolog": load_packed_split_npz(
                stage2_bundle_dir / f"splits/eval_unseen_homolog_{arm_id}.npz"
            )[0],
            "unseen_fold": load_packed_split_npz(
                stage2_bundle_dir / f"splits/eval_unseen_fold_{arm_id}.npz"
            )[0],
        }

    stores_by_arm[M2000_ARM] = {
        "legacy_sub": load_packed_split_npz(
            knob3_m2000_bundle_dir / f"splits/eval_train_sub_{M2000_ARM}.npz"
        )[0],
        "equal_bb": load_packed_split_npz(
            equal_splits_dir / f"eval_train_equal2000_{M2000_ARM}.npz"
        )[0],
        "matched1024_bb": load_packed_split_npz(
            equal_splits_dir / f"eval_train_matched1024_{M2000_ARM}.npz"
        )[0],
        "train_full": load_packed_split_npz(
            knob3_m2000_bundle_dir / f"splits/train_{M2000_ARM}.npz"
        )[0],
        "unseen_homolog": load_packed_split_npz(
            knob3_m2000_bundle_dir / f"splits/eval_unseen_homolog_{M2000_ARM}.npz"
        )[0],
        "unseen_fold": load_packed_split_npz(
            knob3_m2000_bundle_dir / f"splits/eval_unseen_fold_{M2000_ARM}.npz"
        )[0],
    }

    def _eval_ckpt(ckpt_path: Path, *, is_milestone: bool = False) -> dict[str, Any]:
        t_c = time.perf_counter()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        run_spec = Stage2RunSpec(**ckpt["run_spec"])
        arm_id = run_spec.arm_id
        arm_stores = stores_by_arm[arm_id]

        model = VariableLengthProteinTransformer(
            run_spec.scale_id,
            run_spec.objective,
            max_seq_len=run_spec.max_seq_len,
        ).to(dev)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        base_seed = int(run_spec.seed) + 7919
        # Note: in Stage2Bundle training, `s2b_t*` passed `global_natural_store` (4 splits: train=0, homolog=1, fold=2)
        # so train uses `base_seed + 0`, unseen_homolog uses `base_seed + 101`, unseen_fold uses `base_seed + 202`.
        # Evaluate equal_bb with `base_seed + 101` (identical seed to `unseen_homolog`) AND `base_seed + 0`.
        res_legacy = _eval_single_split_full(
            model,
            arm_stores["legacy_sub"],
            objective=run_spec.objective,
            batch_size=batch_size,
            precision=run_spec.precision,
            n_draws=n_draws,
            loo_probes=loo_probes,
            native_seed=base_seed,
            loo_seed=base_seed + 10_000,
        )
        res_equal = _eval_single_split_full(
            model,
            arm_stores["equal_bb"],
            objective=run_spec.objective,
            batch_size=batch_size,
            precision=run_spec.precision,
            n_draws=n_draws,
            loo_probes=loo_probes,
            native_seed=base_seed + 101,
            loo_seed=base_seed + 10_000 + 101,
        )
        res_homolog = _eval_single_split_full(
            model,
            arm_stores["unseen_homolog"],
            objective=run_spec.objective,
            batch_size=batch_size,
            precision=run_spec.precision,
            n_draws=n_draws,
            loo_probes=loo_probes,
            native_seed=base_seed + 101,
            loo_seed=base_seed + 10_000 + 101,
        )
        res_fold = _eval_single_split_full(
            model,
            arm_stores["unseen_fold"],
            objective=run_spec.objective,
            batch_size=batch_size,
            precision=run_spec.precision,
            n_draws=n_draws,
            loo_probes=loo_probes,
            native_seed=base_seed + 202,
            loo_seed=base_seed + 10_000 + 202,
        )

        res_full: dict[str, Any] | None = None
        res_matched1024: dict[str, Any] | None = None
        if not is_milestone:
            res_full = _eval_single_split_full(
                model,
                arm_stores["train_full"],
                objective=run_spec.objective,
                batch_size=batch_size,
                precision=run_spec.precision,
                n_draws=n_draws,
                loo_probes=loo_probes,
                native_seed=base_seed + 101,
                loo_seed=base_seed + 10_000 + 101,
            )
            if "matched1024_bb" in arm_stores:
                res_matched1024 = _eval_single_split_full(
                    model,
                    arm_stores["matched1024_bb"],
                    objective=run_spec.objective,
                    batch_size=batch_size,
                    precision=run_spec.precision,
                    n_draws=n_draws,
                    loo_probes=loo_probes,
                    native_seed=base_seed + 101,
                    loo_seed=base_seed + 10_000 + 101,
                )

        orig_ckpt_sha = str(ckpt.get("original_checkpoint_sha256") or sha256_file(ckpt_path))
        epoch_num = int(ckpt.get("epoch", run_spec.max_epochs))
        del model, ckpt
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "run_id": run_spec.run_id,
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": orig_ckpt_sha,
            "arm_id": arm_id,
            "M_backbones": 2000 if arm_id == M2000_ARM else 256,
            "objective": canonicalize_objective(run_spec.objective),
            "objective_raw": run_spec.objective,
            "paradigm_display": objective_display_name(run_spec.objective),
            "scale_id": run_spec.scale_id,
            "epoch": epoch_num,
            "splits": {
                "train_legacy_sub": res_legacy,
                "train_equal_backbones": res_equal,
                "train_full_population": res_full,
                "train_homolog_matched_1024": res_matched1024,
                "unseen_homolog": res_homolog,
                "unseen_fold": res_fold,
            },
            "eval_wall_sec": round(time.perf_counter() - t_c, 2),
        }

    eff_num_shards = max(1, int(num_shards))
    eff_shard_idx = int(shard_index)
    if not (0 <= eff_shard_idx < eff_num_shards):
        raise ValueError(f"shard_index={eff_shard_idx} out of range [0, {eff_num_shards})")

    selected_items = all_work_items[eff_shard_idx::eff_num_shards]
    final_evals: list[dict[str, Any]] = []
    milestone_evals: list[dict[str, Any]] = []
    for ckpt_p, is_ms in selected_items:
        row = _eval_ckpt(ckpt_p, is_milestone=is_ms)
        if is_ms:
            milestone_evals.append(row)
        else:
            final_evals.append(row)
            print(
                f"[s2.3-eval] {row['run_id']} (E={row['epoch']}): "
                f"H_train_legacy={row['splits']['train_legacy_sub']['bits_per_res']:.4f} -> "
                f"H_train_equal={row['splits']['train_equal_backbones']['bits_per_res']:.4f}, "
                f"H_hom={row['splits']['unseen_homolog']['bits_per_res']:.4f} ({row['eval_wall_sec']}s)",
                flush=True,
            )

    payload = {
        "schema": EVAL_RECEIPTS_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit or "staged_remote",
        "bundle_sha256": splits_manifest["bundle_sha256"],
        "shard_index": eff_shard_idx,
        "num_shards": eff_num_shards,
        "n_final_models_evaluated": len(final_evals),
        "n_m2000_milestones_evaluated": len(milestone_evals),
        "final_models": final_evals,
        "m2000_milestones": milestone_evals,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    assert_no_forbidden_infra_strings(payload, label=EVAL_RECEIPTS_SCHEMA)
    atomic_write_json_with_sha256(out_eval_json, payload)
    return payload


def _r5(val: float | None) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), 5)


def _norm_obj_3(raw: str) -> str:
    c = canonicalize_objective(raw)
    return "mdm" if c == "oa_uniform" else c


def summarize_s2_3_equal_backbone_eval(
    *,
    equal_splits_dir: Path,
    eval_receipts_json: Path,
    s2b_runs_dir: Path,
    m2000_runs_dir: Path,
    out_canonical_json: Path,
    out_results_mirror_json: Path | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Generate canonical SHA-256 summary comparing legacy vs equal-backbone H_train across all 15 models."""
    commit = resolve_git_commit(git_commit)
    splits_manifest = json.loads(
        (equal_splits_dir / "equal_backbone_splits_manifest.json").read_text(encoding="utf-8")
    )
    eval_doc = json.loads(eval_receipts_json.read_text(encoding="utf-8"))

    # Load original run receipts to verify exact reproducibility of legacy H_train / H_unseen_homolog
    orig_by_run_id: dict[str, dict[str, Any]] = {}
    for rdir in (s2b_runs_dir, m2000_runs_dir):
        for p in sorted(rdir.glob("*.json")):
            if not p.name.endswith(".sha256"):
                rec = load_infosd_json(p)
                if rec.get("run_id"):
                    orig_by_run_id[str(rec["run_id"])] = rec

    models_out: list[dict[str, Any]] = []
    for row in eval_doc.get("final_models", []):
        rid = str(row["run_id"])
        arm_id = str(row["arm_id"])
        arm_meta = splits_manifest["arms"][arm_id]
        obj_3 = _norm_obj_3(str(row["objective"]))
        sp = row["splits"]

        leg = sp["train_legacy_sub"]
        eq = sp["train_equal_backbones"]
        full_tr = sp.get("train_full_population")
        m1k = sp.get("train_homolog_matched_1024")
        hom = sp["unseen_homolog"]
        uf = sp["unseen_fold"]

        eq4_legacy = compute_three_tier_decomposition(
            h_train=float(leg["bits_per_res"]),
            h_unseen_homolog=float(hom["bits_per_res"]),
            h_unseen_fold=float(uf["bits_per_res"]),
            h0=LOG2_20,
        )
        eq4_equal = compute_three_tier_decomposition(
            h_train=float(eq["bits_per_res"]),
            h_unseen_homolog=float(hom["bits_per_res"]),
            h_unseen_fold=float(uf["bits_per_res"]),
            h0=LOG2_20,
        )

        orig_rec = orig_by_run_id.get(rid, {})
        orig_nat = (
            ((orig_rec.get("final_eval") or {}).get("three_tier_bits") or {}).get("native")
        ) or {}
        orig_h_train = orig_nat.get("H_train")

        models_out.append(
            {
                "run_id": rid,
                "suite": "knob3_m2000_wide_backbone" if arm_id == M2000_ARM else "knob3_m256_temp_sweep",
                "arm_id": arm_id,
                "M_backbones": int(row["M_backbones"]),
                "temperature": float(arm_meta["temperature"]),
                "objective": obj_3,
                "objective_raw": row["objective_raw"],
                "paradigm_display": {"ar": "AR", "mlm_15": "MLM-15%", "mdm": "MDM"}[obj_3],
                "scale_id": row["scale_id"],
                "epoch": int(row["epoch"]),
                "checkpoint_sha256": row["checkpoint_sha256"],
                "H_mpnn_ground_truth_bits_per_res": _r5(arm_meta["H_mpnn_bits_per_res"]),
                "H_mpnn_homolog_bits_per_res": _r5(arm_meta["H_mpnn_homolog_bits_per_res"]),
                "H_mpnn_unseen_fold_bits_per_res": _r5(arm_meta["H_mpnn_unseen_fold_bits_per_res"]),
                "H_train_legacy_sub": _r5(leg["bits_per_res"]),
                "H_train_legacy_receipt_recheck_abs_diff": (
                    _r5(abs(float(leg["bits_per_res"]) - float(orig_h_train)))
                    if orig_h_train is not None
                    else None
                ),
                "H_train_equal_backbones": _r5(eq["bits_per_res"]),
                "H_train_equal_backbones_cal": _r5(eq["calibrated_bits_per_res"]),
                "H_train_equal_backbones_loo": _r5(eq["loo_bits_per_res"]),
                "H_train_full_population": (
                    _r5(full_tr["bits_per_res"]) if full_tr is not None else None
                ),
                "H_train_homolog_matched_1024": (
                    _r5(m1k["bits_per_res"]) if m1k is not None else None
                ),
                "delta_H_train_equal_minus_legacy": _r5(
                    float(eq["bits_per_res"]) - float(leg["bits_per_res"])
                ),
                "delta_H_train_equal_minus_full_population": (
                    _r5(float(eq["bits_per_res"]) - float(full_tr["bits_per_res"]))
                    if full_tr is not None
                    else None
                ),
                "H_unseen_homolog": _r5(hom["bits_per_res"]),
                "H_unseen_homolog_cal": _r5(hom["calibrated_bits_per_res"]),
                "H_unseen_homolog_loo": _r5(hom["loo_bits_per_res"]),
                "H_unseen_fold": _r5(uf["bits_per_res"]),
                "H_unseen_fold_cal": _r5(uf["calibrated_bits_per_res"]),
                "Delta_cal_unseen_fold": _r5(uf["Delta_cal"]),
                "H_unseen_fold_loo": _r5(uf["loo_bits_per_res"]),
                "memorization_gap_legacy_delta_h_res": _r5(eq4_legacy["delta_h_res"]),
                "memorization_gap_equal_backbones_delta_h_res": _r5(eq4_equal["delta_h_res"]),
                "memorization_gap_equal_backbones_cal": _r5(
                    float(hom["calibrated_bits_per_res"]) - float(eq["calibrated_bits_per_res"])
                ),
                "memorization_gap_equal_backbones_loo": _r5(
                    float(hom["loo_bits_per_res"]) - float(eq["loo_bits_per_res"])
                ),
                "memorization_gap_full_population_delta_h_res": (
                    _r5(float(hom["bits_per_res"]) - float(full_tr["bits_per_res"]))
                    if full_tr is not None
                    else None
                ),
                "delta_h_spec": _r5(eq4_equal["delta_h_spec"]),
                "delta_h_spec_cal": _r5(
                    float(uf["calibrated_bits_per_res"]) - float(hom["calibrated_bits_per_res"])
                ),
                "H_unseen_homolog_minus_H_unseen_fold": _r5(
                    float(hom["bits_per_res"]) - float(uf["bits_per_res"])
                ),
                "delta_h_univ": _r5(eq4_equal["delta_h_univ"]),
                "delta_h_univ_cal": _r5(LOG2_20 - float(uf["calibrated_bits_per_res"])),
                "delta_h_total_equal_backbones": _r5(eq4_equal["delta_h_total"]),
                "conservation_error": _r5(eq4_equal["conservation_error"]),
            }
        )

    models_out.sort(
        key=lambda r: (
            r["M_backbones"],
            r["temperature"],
            OBJ_ORDER_3WAY.index(r["objective"]),
        )
    )

    # Milestone trajectories for M=2000 (T=0.1)
    m2000_trajectories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ms_row in eval_doc.get("m2000_milestones", []):
        obj_3 = _norm_obj_3(str(ms_row["objective"]))
        sp = ms_row["splits"]
        leg_b = float(sp["train_legacy_sub"]["bits_per_res"])
        eq_b = float(sp["train_equal_backbones"]["bits_per_res"])
        hom_b = float(sp["unseen_homolog"]["bits_per_res"])
        uf_b = float(sp["unseen_fold"]["bits_per_res"])
        uf_cal_b = float(sp["unseen_fold"]["calibrated_bits_per_res"])
        m2000_trajectories[obj_3].append(
            {
                "epoch": int(ms_row["epoch"]),
                "H_train_legacy_sub": _r5(leg_b),
                "H_train_equal2000": _r5(eq_b),
                "H_unseen_homolog": _r5(hom_b),
                "H_unseen_fold": _r5(uf_b),
                "H_unseen_fold_cal": _r5(uf_cal_b),
                "Delta_cal": _r5(sp["unseen_fold"]["Delta_cal"]),
                "memorization_gap_equal2000": _r5(hom_b - eq_b),
                "delta_h_spec": _r5(uf_b - hom_b),
            }
        )
    for obj_k in m2000_trajectories:
        m2000_trajectories[obj_k].sort(key=lambda x: x["epoch"])

    # Aggregate M=256 temperature sweep table & M=256 vs M=2000 T=0.1 comparison
    m256_rows = [m for m in models_out if m["M_backbones"] == 256]
    m2000_rows = [m for m in models_out if m["M_backbones"] == 2000]
    t0p1_m256_by_obj = {
        m["objective"]: m for m in m256_rows if abs(m["temperature"] - 0.1) < 1e-6
    }
    t0p1_m2000_by_obj = {m["objective"]: m for m in m2000_rows}

    t0p1_width_shift: dict[str, Any] = {}
    for obj_3 in OBJ_ORDER_3WAY:
        r256 = t0p1_m256_by_obj.get(obj_3)
        r2k = t0p1_m2000_by_obj.get(obj_3)
        if r256 and r2k:
            t0p1_width_shift[obj_3] = {
                "M256_H_train_legacy16": r256["H_train_legacy_sub"],
                "M256_H_train_equal256": r256["H_train_equal_backbones"],
                "M256_memorization_gap_equal256": r256["memorization_gap_equal_backbones_delta_h_res"],
                "M2000_H_train_legacy803": r2k["H_train_legacy_sub"],
                "M2000_H_train_equal2000": r2k["H_train_equal_backbones"],
                "M2000_memorization_gap_equal2000": r2k["memorization_gap_equal_backbones_delta_h_res"],
                "memorization_gap_reduction_M256_to_M2000": _r5(
                    r256["memorization_gap_equal_backbones_delta_h_res"]
                    - r2k["memorization_gap_equal_backbones_delta_h_res"]
                ),
            }

    max_abs_shift_m256 = max(
        abs(m["delta_H_train_equal_minus_legacy"]) for m in m256_rows
    )
    all_positive_mem_gap_m256 = all(
        m["memorization_gap_equal_backbones_delta_h_res"] > 0.0 for m in m256_rows
    )

    summary = {
        "schema": SUMMARY_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "bundle_sha256": splits_manifest["bundle_sha256"],
        "source_bundle_sha256s": splits_manifest["source_bundle_sha256s"],
        "legacy_bug_audit": {
            "description": (
                "build_semisynthetic_depth_pool.py sliced train_recs[:1024] where 64 sequences per "
                "backbone were appended contiguously across 256 backbones, so legacy eval_train_sub "
                "covered only 16/256 backbones (mean L=164.25 AA) whereas eval_unseen_homolog "
                "sampled 4 sequences from each of all 256/256 backbones (mean L=184.64 AA)."
            ),
            "m256_legacy_backbones_covered": 16,
            "m256_equal_weight_backbones_covered": 256,
            "m256_equal_weight_seqs_per_backbone": 4,
            "m2000_legacy_backbones_covered": splits_manifest["arms"][M2000_ARM][
                "legacy_eval_train_sub_coverage"
            ]["n_distinct_backbones"],
            "m2000_equal_weight_backbones_covered": 2000,
            "m2000_equal_weight_seqs_per_backbone": 2,
            "arms_backbone_coverage": splits_manifest["arms"],
        },
        "counts": {
            "n_models_total": len(models_out),
            "n_m256_models": len(m256_rows),
            "n_m2000_models": len(m2000_rows),
            "n_m2000_milestone_evals": sum(len(v) for v in m2000_trajectories.values()),
        },
        "key_findings": {
            "m256_max_abs_H_train_shift_equal256_vs_legacy16_bits": _r5(max_abs_shift_m256),
            "m256_mean_abs_H_train_shift_equal256_vs_legacy16_bits": _r5(
                float(np.mean([abs(m["delta_H_train_equal_minus_legacy"]) for m in m256_rows]))
            ),
            "m256_max_abs_H_train_diff_equal256_vs_full16384_bits": _r5(
                max(abs(m["delta_H_train_equal_minus_full_population"]) for m in m256_rows)
            ),
            "all_m256_memorization_gaps_strictly_positive_after_fix": bool(
                all_positive_mem_gap_m256
            ),
            "t0p1_m256_to_m2000_width_shift": t0p1_width_shift,
        },
        "models": models_out,
        "m2000_milestone_trajectories": dict(sorted(m2000_trajectories.items())),
    }
    assert_no_forbidden_infra_strings(summary, label=SUMMARY_SCHEMA)
    atomic_write_json_with_sha256(out_canonical_json, summary)
    if out_results_mirror_json is not None:
        atomic_write_json_with_sha256(out_results_mirror_json, summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=("build_splits", "eval_checkpoints", "summarize", "all"),
        required=True,
    )
    p.add_argument("--stage2-bundle-dir", type=Path, default=REPO_ROOT / "output/stage2_bundle")
    p.add_argument("--knob3-m2000-bundle-dir", type=Path, required=False, default=None)
    p.add_argument(
        "--equal-splits-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/s2_3_semisynthetic_temp/equal_backbone_eval_splits",
    )
    p.add_argument("--s2b-checkpoints-dir", type=Path, default=None)
    p.add_argument("--m2000-checkpoints-dir", type=Path, default=None)
    p.add_argument(
        "--s2b-runs-dir",
        type=Path,
        default=REPO_ROOT / "output/stage2_inversion/runs",
    )
    p.add_argument(
        "--m2000-runs-dir",
        type=Path,
        default=REPO_ROOT / "output/knob3_m2000/runs",
    )
    p.add_argument(
        "--out-eval-json",
        type=Path,
        default=REPO_ROOT
        / "output/canonical/s2_3_semisynthetic_temp/equal_backbone_eval_splits/s2_3_eval_receipts.json",
    )
    p.add_argument(
        "--out-canonical-json",
        type=Path,
        default=REPO_ROOT
        / "output/canonical/s2_3_semisynthetic_temp/s2_3_equal_256backbone_train_eval_summary.json",
    )
    p.add_argument(
        "--out-results-mirror-json",
        type=Path,
        default=REPO_ROOT
        / "results/extensions/supply_demand_phase2_20261128/s2_3_equal_256backbone_train_eval_summary.json",
    )
    p.add_argument("--skip-m2000-milestones", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument(
        "--gpus",
        type=str,
        default="",
        help="Comma-separated GPU IDs for automatic multi-GPU checkpoint sharding.",
    )
    p.add_argument(
        "--no-multi-gpu",
        action="store_true",
        help="Disable automatic multi-GPU checkpoint sharding when >=2 GPUs are visible.",
    )
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-draws", type=int, default=NUM_EVAL_STRATA)
    p.add_argument("--loo-probes", type=int, default=DEFAULT_LOO_PROBES)
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--git-commit", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode in ("build_splits", "all"):
        if args.knob3_m2000_bundle_dir is None:
            raise SystemExit("--knob3-m2000-bundle-dir is required for --mode build_splits")
        build_s2_3_equal_backbone_splits(
            stage2_bundle_dir=args.stage2_bundle_dir,
            knob3_m2000_bundle_dir=args.knob3_m2000_bundle_dir,
            splits_out_dir=args.equal_splits_dir,
            seed=args.seed,
            git_commit=args.git_commit,
        )
    if args.mode in ("eval_checkpoints", "all"):
        if (
            args.knob3_m2000_bundle_dir is None
            or args.s2b_checkpoints_dir is None
            or args.m2000_checkpoints_dir is None
        ):
            raise SystemExit(
                "--knob3-m2000-bundle-dir, --s2b-checkpoints-dir, and --m2000-checkpoints-dir "
                "are required for --mode eval_checkpoints"
            )
        evaluate_s2_3_checkpoints(
            s2b_checkpoints_dir=args.s2b_checkpoints_dir,
            m2000_checkpoints_dir=args.m2000_checkpoints_dir,
            stage2_bundle_dir=args.stage2_bundle_dir,
            knob3_m2000_bundle_dir=args.knob3_m2000_bundle_dir,
            equal_splits_dir=args.equal_splits_dir,
            out_eval_json=args.out_eval_json,
            include_m2000_milestones=not args.skip_m2000_milestones,
            device=args.device,
            gpus=args.gpus,
            no_multi_gpu=args.no_multi_gpu,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            batch_size=args.batch_size,
            n_draws=args.n_draws,
            loo_probes=args.loo_probes,
            git_commit=args.git_commit,
        )
    if args.mode in ("summarize", "all"):
        summarize_s2_3_equal_backbone_eval(
            equal_splits_dir=args.equal_splits_dir,
            eval_receipts_json=args.out_eval_json,
            s2b_runs_dir=args.s2b_runs_dir,
            m2000_runs_dir=args.m2000_runs_dir,
            out_canonical_json=args.out_canonical_json,
            out_results_mirror_json=args.out_results_mirror_json,
            git_commit=args.git_commit,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
