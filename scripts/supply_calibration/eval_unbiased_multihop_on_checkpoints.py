#!/usr/bin/env python3
"""Evaluate zero-marginal-leakage multi-hop layerwise probes on saved S1 architecture checkpoints."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.distributed_eval import (  # noqa: E402
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.infosd.architectures import (  # noqa: E402
    ARCH_CHECKPOINT_SCHEMA,
    INPUT_VOCAB_SIZE,
    VOCAB_AA,
    ArchitectureRunSpec,
    ArchitectureTransformer,
    SyntheticPoolSlice,
    evaluate_synthetic_layerwise_probes,
    load_synthetic_pool_slice,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.multimodal_design.evaluation import (  # noqa: E402
    DualPoolBenchmarkBundle,
    evaluate_layerwise_ridge_probes,
    load_synthetic_gt_pool_bundle,
)
from src.infosd.multimodal_design.spec import (  # noqa: E402
    BOS_TOKEN_ID,
    MASK_TOKEN_ID,
    MultimodalSupplyRunSpec,
)
from src.infosd.multimodal_design.training import (  # noqa: E402
    S1_CKPT_SCHEMA,
    _build_multimodal_supply_model,
)
from src.infosd.multimodal_design.vocab_fusion import (  # noqa: E402
    VocabFusionTransformer,
    map_aa_tokens_to_murphy10,
)
from src.infosd.supply_demand.corpus import sha256_file  # noqa: E402

CKPT_EVAL_SCHEMA = "s1_unbiased_multihop_checkpoint_eval"
DEFAULT_CANONICAL_ROOT = Path("/Data/lzp/plm-capability-boundaries/output/canonical")
CAMPAIGN_SUBDIRS: tuple[str, ...] = (
    "s1_1_paradigms",
    "s1_2_optimizer",
    "s1_3_vocab_fusion",
    "s1_4_multimodal",
    "s1_5_engram",
    "s1_6_looped",
    "s1_7_residual_routing",
)


def discover_checkpoint_paths(
    canonical_root: Path,
    ckpt_paths: Sequence[Path] | None = None,
) -> list[Path]:
    """Discover `.pt` checkpoints from explicit paths/directories or canonical S1.5-S1.7 dirs."""
    found: list[Path] = []
    if ckpt_paths:
        for raw_p in ckpt_paths:
            p = Path(raw_p).resolve()
            if p.is_dir():
                found.extend(sorted(p.glob("*.pt")))
            elif p.is_file() and p.suffix == ".pt":
                found.append(p)
    else:
        root = canonical_root.resolve()
        for sub in CAMPAIGN_SUBDIRS:
            ckpt_dir = root / sub / "checkpoints"
            if ckpt_dir.is_dir():
                found.extend(sorted(ckpt_dir.glob("*.pt")))

    deduped: list[Path] = []
    seen: set[Path] = set()
    for p in found:
        if p not in seen:
            seen.add(p)
            deduped.append(p)
    return deduped


def evaluate_checkpoints(
    ckpt_paths: Sequence[Path],
    *,
    synthetic_pool_dir: Path | None = None,
    device: str = "auto",
    batch_size: int = 32,
    max_probe_seqs: int = 256,
) -> dict[str, Any]:
    """Run `evaluate_synthetic_layerwise_probes` across saved synthetic-pool `.pt` checkpoints."""
    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if str(device).strip().lower() in ("", "auto")
        else torch.device(device)
    )
    slice_cache: dict[tuple[int, int], SyntheticPoolSlice] = {}
    supply_bundle_cache: dict[tuple[int, int], DualPoolBenchmarkBundle] = {}
    evaluations: list[dict[str, Any]] = []
    skipped_non_synthetic: list[str] = []
    skipped_unrecognized: list[str] = []

    for ckpt_path in ckpt_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            skipped_unrecognized.append(ckpt_path.name)
            continue

        if ckpt.get("schema") == S1_CKPT_SCHEMA and isinstance(ckpt.get("run_spec"), dict):
            supply_spec = MultimodalSupplyRunSpec.from_dict(ckpt["run_spec"])
            if supply_spec.pool_kind != "synthetic_gt_100m":
                skipped_non_synthetic.append(ckpt_path.name)
                continue
            b_key = (int(getattr(supply_spec, "d_tokens", 25_000_000) or 25_000_000), int(getattr(supply_spec, "m_families", 4096) or 4096))
            if b_key not in supply_bundle_cache:
                pool_dir = (
                    Path(synthetic_pool_dir)
                    if synthetic_pool_dir is not None
                    else (DEFAULT_CANONICAL_ROOT / "s1_0_frozen_pools" / "synthetic_gt_100m")
                )
                supply_bundle_cache[b_key] = load_synthetic_gt_pool_bundle(
                    pool_dir,
                    d_tokens=b_key[0],
                    m_families=b_key[1],
                )
            supply_bundle = supply_bundle_cache[b_key]
            supply_model, _, _ = _build_multimodal_supply_model(supply_spec, supply_bundle)
            if isinstance(supply_model, VocabFusionTransformer) and (
                supply_model.tokenizer is not None or supply_model.arm == "dual_cartesian_400"
            ):
                skipped_unrecognized.append(ckpt_path.name)
                continue
            supply_model = supply_model.to(device=dev)
            supply_model.load_state_dict(ckpt["model_state_dict"])
            supply_model.eval()
            eff_prec = "fp32" if dev.type == "cpu" else supply_spec.precision

            def _supply_hs(inp: torch.Tensor, val: torch.Tensor, _m: torch.nn.Module = supply_model) -> list[torch.Tensor]:
                if isinstance(_m, VocabFusionTransformer) and _m.arm == "v10_reduced":
                    c_in = map_aa_tokens_to_murphy10(inp.clamp(0, 19))
                    c_in = torch.where(inp == BOS_TOKEN_ID, torch.full_like(c_in, 10), c_in)
                    c_in = torch.where(inp == MASK_TOKEN_ID, torch.full_like(c_in, 11), c_in)
                    c_in = torch.where(val, c_in, torch.full_like(c_in, 12))
                    hs = _m(c_in, val, right_padded=True, return_hidden_states=True).hidden_states
                else:
                    hs = _m(inp, val, right_padded=True, return_hidden_states=True).hidden_states
                assert hs is not None
                return hs

            supply_probes = evaluate_layerwise_ridge_probes(
                _supply_hs,
                supply_bundle.eval_unseen_fold,
                objective=supply_spec.objective,
                eval_suite=supply_bundle.eval_suite,
                max_probe_seqs=int(max_probe_seqs),
                batch_size=int(batch_size),
                precision=eff_prec,
                device=dev,
            )
            per_l = supply_probes.get("per_layer") or []
            evaluations.append(
                {
                    "run_id": supply_spec.run_id,
                    "checkpoint_file": ckpt_path.name,
                    "checkpoint_sha256": sha256_file(ckpt_path),
                    "family": supply_spec.suite,
                    "arch_id": supply_spec.vocab_fusion_arm or supply_spec.decoupled_arm or "star_transformer",
                    "scale_id": supply_spec.scale_id,
                    "objective": supply_spec.objective,
                    "optimizer": supply_spec.optimizer,
                    "epoch": int(ckpt.get("epoch_done", 0)),
                    "global_step": int(ckpt.get("global_step", 0)),
                    "layer_names": ["emb"] + [f"layer_{i}" for i in range(1, len(per_l))],
                    "hop3_legacy": {
                        "accuracy_by_layer": [float(r["hop3_acc"]) for r in per_l],
                        "emb": float(per_l[0]["hop3_acc"]) if per_l else None,
                        "peak": supply_probes.get("best_hop3_acc"),
                        "final": supply_probes.get("last_hop3_acc"),
                    } if per_l else None,
                    "masked_multihop": supply_probes.get("masked_multihop"),
                    "masked_hop3": (supply_probes.get("masked_multihop") or {}).get("3_hop"),
                }
            )
            continue

        if ckpt.get("schema") != ARCH_CHECKPOINT_SCHEMA:
            skipped_unrecognized.append(ckpt_path.name)
            continue
        raw_spec = ckpt.get("run_spec")
        if not isinstance(raw_spec, dict):
            skipped_unrecognized.append(ckpt_path.name)
            continue

        spec = ArchitectureRunSpec.from_dict(raw_spec)
        if spec.pool_type != "synthetic_gt":
            skipped_non_synthetic.append(ckpt_path.name)
            continue

        key = (int(spec.d_tokens), int(spec.m_families))
        if key not in slice_cache:
            slice_cache[key] = load_synthetic_pool_slice(
                synthetic_pool_dir,
                d_tokens=spec.d_tokens,
                m_families=spec.m_families,
            )
        pool_slice = slice_cache[key]
        seq_len = int(pool_slice.unseen_family_sequences.shape[1])

        model = ArchitectureTransformer(
            spec.architecture,
            spec.objective,
            max_seq_len=max(int(spec.max_seq_len), seq_len),
            input_vocab_size=INPUT_VOCAB_SIZE,
            output_vocab_size=VOCAB_AA,
            gradient_checkpointing=False,
        ).to(device=dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        eff_precision = "fp32_strict" if dev.type == "cpu" else spec.precision
        probes = evaluate_synthetic_layerwise_probes(
            model,
            pool_slice,
            objective=spec.objective,
            batch_size=int(batch_size),
            precision=eff_precision,
            max_probe_seqs=int(max_probe_seqs),
        )
        mh = probes.get("multihop") or {}
        mmh = probes.get("masked_multihop") or {}
        evaluations.append(
            {
                "run_id": spec.run_id,
                "checkpoint_file": ckpt_path.name,
                "checkpoint_sha256": sha256_file(ckpt_path),
                "family": spec.architecture.family,
                "arch_id": spec.architecture.arch_id,
                "scale_id": spec.architecture.scale_id,
                "objective": spec.objective,
                "optimizer": spec.optimizer,
                "epoch": int(ckpt.get("epoch", 0)),
                "global_step": int(ckpt.get("global_step", 0)),
                "layer_names": probes.get("layer_names", []),
                "hop3_legacy": mh.get("3_hop"),
                "masked_multihop": mmh,
                "masked_hop3": mmh.get("3_hop"),
                "hop3_unbiased": mh.get("3_hop_unbiased"),
                "hop3_unbiased_xor": mh.get("3_hop_unbiased_xor"),
                "burial": probes.get("burial"),
                "long_range_contacts": probes.get("long_range_contacts"),
            }
        )

    payload: dict[str, Any] = {
        "schema": CKPT_EVAL_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(dev),
        "max_probe_seqs": int(max_probe_seqs),
        "n_checkpoints_found": len(ckpt_paths),
        "n_synthetic_evaluated": len(evaluations),
        "skipped_non_synthetic": skipped_non_synthetic,
        "skipped_unrecognized": skipped_unrecognized,
        "evaluations": evaluations,
    }
    assert_no_forbidden_infra_strings(payload, label="unbiased_multihop_checkpoint_eval")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical-root", type=Path, default=DEFAULT_CANONICAL_ROOT)
    p.add_argument(
        "--ckpt-paths",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit .pt checkpoint files or directories to evaluate.",
    )
    p.add_argument("--synthetic-pool-dir", type=Path, default=None)
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output JSON path (+ .sha256). Defaults to <canonical-root>/s1_7_residual_routing/unbiased_multihop_checkpoint_eval.json.",
    )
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
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-probe-seqs", type=int, default=256)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    ckpts = discover_checkpoint_paths(args.canonical_root, args.ckpt_paths)
    out_path = (
        args.out_json.resolve()
        if args.out_json is not None
        else (
            args.canonical_root.resolve()
            / "s1_7_residual_routing"
            / "unbiased_multihop_checkpoint_eval.json"
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_shards = max(1, int(args.num_shards))
    shard_index = int(args.shard_index)
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard-index={shard_index} out of range [0, {num_shards})")

    gpu_ids = resolve_visible_gpu_ids(args.gpus or None)
    if (
        num_shards == 1
        and not args.no_multi_gpu
        and os.environ.get("PLM_DISABLE_AUTOSPAWN", "0") != "1"
        and args.device.strip().lower() in ("", "auto")
        and len(gpu_ids) >= 2
        and len(ckpts) >= 2
    ):
        n_shards = min(len(gpu_ids), len(ckpts))
        script_path = str(Path(__file__).resolve())
        shard_paths = [
            out_path.with_name(f".{out_path.stem}.shard_{s}_of_{n_shards}.json")
            for s in range(n_shards)
        ]

        def _build_shard_cmd(_idx: int, s_idx: int, _gpu_tok: str) -> list[str]:
            cmd = [
                sys.executable,
                script_path,
                "--canonical-root",
                str(args.canonical_root),
                "--out-json",
                str(shard_paths[s_idx]),
                "--device",
                "auto",
                "--batch-size",
                str(args.batch_size),
                "--max-probe-seqs",
                str(args.max_probe_seqs),
                "--shard-index",
                str(s_idx),
                "--num-shards",
                str(n_shards),
                "--no-multi-gpu",
            ]
            if args.synthetic_pool_dir is not None:
                cmd.extend(["--synthetic-pool-dir", str(args.synthetic_pool_dir)])
            if args.ckpt_paths:
                cmd.extend(["--ckpt-paths", *[str(p) for p in args.ckpt_paths]])
            return cmd

        try:
            run_multi_gpu_job_queue(
                list(range(n_shards)),
                _build_shard_cmd,
                gpus=gpu_ids[:n_shards],
                label="unbiased-multihop-eval",
            )
            shard_docs = [json.loads(sp.read_text(encoding="utf-8")) for sp in shard_paths]
        finally:
            for sp in shard_paths:
                sp.unlink(missing_ok=True)
                sp.with_name(f"{sp.name}.sha256").unlink(missing_ok=True)

        name_order = {p.name: idx for idx, p in enumerate(ckpts)}
        merged_evals: list[dict[str, Any]] = []
        merged_non_synth: list[str] = []
        merged_unrec: list[str] = []
        for doc in shard_docs:
            merged_evals.extend(doc.get("evaluations", []))
            merged_non_synth.extend(doc.get("skipped_non_synthetic", []))
            merged_unrec.extend(doc.get("skipped_unrecognized", []))

        merged_evals.sort(key=lambda e: name_order.get(str(e.get("checkpoint_file", "")), 0))
        merged_non_synth.sort(key=lambda n: name_order.get(str(n), 0))
        merged_unrec.sort(key=lambda n: name_order.get(str(n), 0))

        report = {
            "schema": CKPT_EVAL_SCHEMA,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "device": str(shard_docs[0].get("device", "cuda:0")) if shard_docs else "cuda:0",
            "max_probe_seqs": int(args.max_probe_seqs),
            "n_checkpoints_found": len(ckpts),
            "n_synthetic_evaluated": len(merged_evals),
            "skipped_non_synthetic": merged_non_synth,
            "skipped_unrecognized": merged_unrec,
            "evaluations": merged_evals,
        }
        assert_no_forbidden_infra_strings(report, label="unbiased_multihop_checkpoint_eval")
        write_json_with_sha256(out_path, report)
        print(
            f"[unbiased-multihop-eval] Scanned {report['n_checkpoints_found']} checkpoints across "
            f"{n_shards} shard workers, evaluated {report['n_synthetic_evaluated']} synthetic checkpoints -> {out_path}",
            flush=True,
        )
        return 0

    selected_ckpts = ckpts[shard_index::num_shards] if num_shards > 1 else ckpts
    report = evaluate_checkpoints(
        selected_ckpts,
        synthetic_pool_dir=args.synthetic_pool_dir,
        device=args.device,
        batch_size=int(args.batch_size),
        max_probe_seqs=int(args.max_probe_seqs),
    )
    write_json_with_sha256(out_path, report)
    print(
        f"[unbiased-multihop-eval] Scanned {report['n_checkpoints_found']} checkpoints, "
        f"evaluated {report['n_synthetic_evaluated']} synthetic checkpoints -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
