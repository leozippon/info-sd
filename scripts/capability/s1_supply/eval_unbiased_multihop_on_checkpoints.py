#!/usr/bin/env python3
"""Evaluate zero-marginal-leakage multi-hop layerwise probes on saved S1 architecture checkpoints."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.architectures import (  # noqa: E402
    ARCH_CHECKPOINT_SCHEMA,
    INPUT_VOCAB_SIZE,
    VOCAB_AA,
    ArchitectureRunSpec,
    ArchitectureTransformer,
    SyntheticPoolSlice,
    assert_no_forbidden_infra_strings,
    evaluate_synthetic_layerwise_probes,
    load_synthetic_pool_slice,
)
from src.capability.multimodal_design.data import (  # noqa: E402
    DualPoolBenchmarkBundle,
    load_synthetic_gt_multitrack_bundle,
)
from src.capability.multimodal_design.evaluation import (  # noqa: E402
    evaluate_layerwise_ridge_probes,
)
from src.capability.multimodal_design.spec import (  # noqa: E402
    BOS_TOKEN_ID,
    MASK_TOKEN_ID,
    S1MultimodalRunSpec,
)
from src.capability.multimodal_design.training import (  # noqa: E402
    S1_CKPT_SCHEMA,
    _build_s1_model,
)
from src.capability.multimodal_design.vocab_fusion import (  # noqa: E402
    VocabFusionTransformer,
    map_aa_tokens_to_murphy10,
)
from src.capability.supply_demand.corpus import (  # noqa: E402
    atomic_write_json_with_sha256,
    sha256_file,
)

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
    device: str = "cpu",
    batch_size: int = 32,
    max_probe_seqs: int = 256,
) -> dict[str, Any]:
    """Run `evaluate_synthetic_layerwise_probes` across saved synthetic-pool `.pt` checkpoints."""
    dev = torch.device(device)
    slice_cache: dict[tuple[int, int], SyntheticPoolSlice] = {}
    s1_bundle_cache: dict[tuple[int, int], DualPoolBenchmarkBundle] = {}
    evaluations: list[dict[str, Any]] = []
    skipped_non_synthetic: list[str] = []
    skipped_unrecognized: list[str] = []

    for ckpt_path in ckpt_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            skipped_unrecognized.append(ckpt_path.name)
            continue

        if ckpt.get("schema") == S1_CKPT_SCHEMA and isinstance(ckpt.get("run_spec"), dict):
            s1_spec = S1MultimodalRunSpec.from_dict(ckpt["run_spec"])
            if s1_spec.pool_kind != "synthetic_gt_100m":
                skipped_non_synthetic.append(ckpt_path.name)
                continue
            b_key = (int(s1_spec.n_train_sequences or 390625), int(s1_spec.m_families or 256))
            if b_key not in s1_bundle_cache:
                pool_dir = (
                    Path(synthetic_pool_dir)
                    if synthetic_pool_dir is not None
                    else (DEFAULT_CANONICAL_ROOT / "s1_0_frozen_pools" / "synthetic_gt_100m")
                )
                s1_bundle_cache[b_key] = load_synthetic_gt_multitrack_bundle(
                    pool_dir,
                    n_train_sequences=s1_spec.n_train_sequences,
                    m_families=s1_spec.m_families,
                )
            s1_bundle = s1_bundle_cache[b_key]
            s1_model, _, _ = _build_s1_model(s1_spec, s1_bundle)
            if isinstance(s1_model, VocabFusionTransformer) and (
                s1_model.tokenizer is not None or s1_model.arm == "dual_cartesian_400"
            ):
                skipped_unrecognized.append(ckpt_path.name)
                continue
            s1_model = s1_model.to(device=dev)
            s1_model.load_state_dict(ckpt["model_state_dict"])
            s1_model.eval()
            eff_prec = "fp32" if dev.type == "cpu" else s1_spec.precision

            def _s1_hs(inp: torch.Tensor, val: torch.Tensor, _m: torch.nn.Module = s1_model) -> list[torch.Tensor]:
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

            s1_probes = evaluate_layerwise_ridge_probes(
                _s1_hs,
                s1_bundle.eval_unseen_fold,
                objective=s1_spec.objective,
                eval_suite=s1_bundle.eval_suite,
                max_probe_seqs=int(max_probe_seqs),
                batch_size=int(batch_size),
                precision=eff_prec,
                device=dev,
            )
            per_l = s1_probes.get("per_layer") or []
            evaluations.append(
                {
                    "run_id": s1_spec.run_id,
                    "checkpoint_file": ckpt_path.name,
                    "checkpoint_sha256": sha256_file(ckpt_path),
                    "family": s1_spec.suite,
                    "arch_id": s1_spec.vocab_fusion_arm or s1_spec.decoupled_arm or "star_transformer",
                    "scale_id": s1_spec.scale_id,
                    "objective": s1_spec.objective,
                    "optimizer": s1_spec.optimizer,
                    "epoch": int(ckpt.get("epoch_done", 0)),
                    "global_step": int(ckpt.get("global_step", 0)),
                    "layer_names": ["emb"] + [f"layer_{i}" for i in range(1, len(per_l))],
                    "hop3_legacy": {
                        "accuracy_by_layer": [float(r["hop3_acc"]) for r in per_l],
                        "emb": float(per_l[0]["hop3_acc"]) if per_l else None,
                        "peak": s1_probes.get("best_hop3_acc"),
                        "final": s1_probes.get("last_hop3_acc"),
                    } if per_l else None,
                    "masked_multihop": s1_probes.get("masked_multihop"),
                    "masked_hop3": (s1_probes.get("masked_multihop") or {}).get("3_hop"),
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
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-probe-seqs", type=int, default=256)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    ckpts = discover_checkpoint_paths(args.canonical_root, args.ckpt_paths)
    report = evaluate_checkpoints(
        ckpts,
        synthetic_pool_dir=args.synthetic_pool_dir,
        device=args.device,
        batch_size=int(args.batch_size),
        max_probe_seqs=int(args.max_probe_seqs),
    )
    out_path = (
        args.out_json.resolve()
        if args.out_json is not None
        else (
            args.canonical_root.resolve()
            / "s1_7_residual_routing"
            / "unbiased_multihop_checkpoint_eval.json"
        )
    )
    atomic_write_json_with_sha256(out_path, report)
    print(
        f"[unbiased-multihop-eval] Scanned {report['n_checkpoints_found']} checkpoints, "
        f"evaluated {report['n_synthetic_evaluated']} synthetic checkpoints -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
