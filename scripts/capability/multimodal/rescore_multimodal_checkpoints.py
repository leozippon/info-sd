#!/usr/bin/env python3
"""Fast (<5m) clean re-scorer for existing multimodal 0.5M-35M .pt checkpoints.

Re-evaluates saved ``MultiTrackProteinTransformer`` checkpoints strictly on the P0.1-decontaminated
``multimodal_3d_bundle``:
  1. Clean ``external_downstream_filtered`` MegaScale (207 domains) + ProteinGym (20 assays).
  2. Calibrated Eq. (3a)-(3b) three-tier bits + ``b_ext_vs_shuffled`` & ``b_ext_vs_empty``
     (both raw and scalar-temperature-calibrated) on ``internal_foldseek_unseen_fold``.
  3. Full conditional structure output-track bits Delta h(X | S) + Delta_cal(X | S) + joint
     Delta h(S, X) = Delta h(S) + Delta h(X | S) for ``joint_to_seq`` checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.multimodal.data import Multimodal3DBundle  # noqa: E402
from src.capability.multimodal.evaluation import (  # noqa: E402
    evaluate_multimodal_megascale,
    evaluate_multimodal_three_tier,
    evaluate_sequence_to_structure_readout,
)
from src.capability.multimodal.model import MultiTrackProteinTransformer, count_multimodal_parameters  # noqa: E402
from src.capability.multimodal.spec import (  # noqa: E402
    LOG2_20,
    MultimodalRunSpec,
    assert_no_forbidden_infra_strings,
    canonicalize_mode,
    canonicalize_objective,
)
from src.capability.multimodal.track_bits import evaluate_joint_to_seq_structure_track  # noqa: E402
from src.capability.supply_demand.corpus import atomic_write_json_with_sha256  # noqa: E402
from src.capability.supply_demand.evaluation import (  # noqa: E402
    evaluate_proteingym_substitutions,
    evaluate_unseen_fold_contacts,
)

RESCORE_SCHEMA = "multimodal_3d_clean_rescore_v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bundle-dir",
        type=Path,
        required=True,
        help="Path to the P0.1-decontaminated multimodal_3d_bundle directory.",
    )
    p.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="Directory holding saved multimodal *_final.pt / *_latest.pt checkpoints.",
    )
    p.add_argument(
        "--checkpoints",
        type=str,
        default="",
        help="Optional comma-separated explicit checkpoint paths.",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for clean re-score JSONs + summary.")
    p.add_argument("--scales", type=str, default="", help="Optional comma-separated scale filter (e.g. '0.5m,2m,8m,35m').")
    p.add_argument("--modes", type=str, default="", help="Optional comma-separated mode filter.")
    p.add_argument("--objectives", type=str, default="", help="Optional comma-separated objective filter.")
    p.add_argument("--run-ids", type=str, default="", help="Optional comma-separated run_id filter.")
    p.add_argument("--include-latest", action="store_true", help="Also include *_latest.pt when *_final.pt is absent.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp32_strict"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-eval-draws", type=int, default=16)
    p.add_argument("--loo-probes", type=int, default=16)
    p.add_argument("--max-train-domains", type=int, default=2048, help="Max train domains for joint_to_seq Delta h(X|S).")
    p.add_argument("--skip-three-tier", action="store_true", help="Skip 3-tier sequence/b_ext re-scoring.")
    p.add_argument("--skip-contacts", action="store_true", help="Skip unseen-fold contact evaluation.")
    p.add_argument("--proteingym-milestone-only", action="store_true", help="Score only milestone_only ProteinGym subset.")
    p.add_argument(
        "--allow-unfiltered-bundle",
        action="store_true",
        help="Permit scoring on a bundle without verified_zero_overlap decontamination metadata (testing only).",
    )
    p.add_argument("--seed", type=int, default=20261129)
    return p.parse_args(argv)


def _sanitize_for_strict_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    return obj


def _verify_decontaminated_benchmark(payload: Mapping[str, Any] | None, name: str, *, allow_unfiltered: bool) -> dict[str, Any]:
    if payload is None:
        raise FileNotFoundError(f"Required external benchmark {name!r} missing from bundle")
    decont = payload.get("decontamination")
    verified = isinstance(decont, Mapping) and bool(decont.get("verified_zero_overlap", False))
    if not verified and not allow_unfiltered:
        raise ValueError(
            f"External benchmark {name!r} lacks verified_zero_overlap decontamination metadata! "
            "Rebuild bundle with P0.1 decontamination or pass --allow-unfiltered-bundle for synthetic tests."
        )
    if verified:
        assert isinstance(decont, Mapping)
        return {
            "benchmark_scope": "external_downstream_filtered",
            "decontamination": {
                "policy": decont.get("policy"),
                "verified_zero_overlap": True,
                "n_pre_filter": decont.get("n_pre_filter"),
                "n_post_filter": decont.get("n_post_filter"),
                "n_excluded": decont.get("n_excluded"),
            },
        }
    return {
        "benchmark_scope": "external_downstream_legacy_unfiltered",
        "decontamination": {"verified_zero_overlap": False},
    }


def _discover_checkpoints(args: argparse.Namespace) -> list[Path]:
    if args.checkpoints.strip():
        out = [Path(p.strip()) for p in args.checkpoints.split(",") if p.strip()]
        for p in out:
            if not p.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
        return out
    if args.checkpoints_dir is None:
        raise ValueError("Provide either --checkpoints-dir or --checkpoints")
    cdir = args.checkpoints_dir
    if not cdir.is_dir():
        raise FileNotFoundError(f"Checkpoints directory not found: {cdir}")
    finals = sorted(cdir.glob("*_final.pt"))
    seen_runs = {p.name.removesuffix("_final.pt") for p in finals}
    paths = list(finals)
    if args.include_latest:
        for lp in sorted(cdir.glob("*_latest.pt")):
            rid = lp.name.removesuffix("_latest.pt")
            if rid not in seen_runs:
                paths.append(lp)
    return paths


def _seq_delta_h_from_three_tier(tt: Mapping[str, Any] | None) -> dict[str, dict[str, float | None]] | None:
    if not isinstance(tt, Mapping):
        return None
    nat = tt.get("native")
    if not isinstance(nat, Mapping):
        return None
    out: dict[str, dict[str, float | None]] = {}
    if nat.get("H_unseen_fold") is not None:
        h_cal = nat.get("H_unseen_fold_cal")
        out["unseen_fold"] = {
            "delta_h_S_bits": float(LOG2_20 - float(nat["H_unseen_fold"])),
            "delta_h_S_cal_bits": None if h_cal is None else float(LOG2_20 - float(h_cal)),
        }
    if nat.get("H_unseen_homolog") is not None:
        out["unseen_homolog"] = {
            "delta_h_S_bits": float(LOG2_20 - float(nat["H_unseen_homolog"])),
            "delta_h_S_cal_bits": None,
        }
    if nat.get("H_train") is not None:
        out["train"] = {
            "delta_h_S_bits": float(LOG2_20 - float(nat["H_train"])),
            "delta_h_S_cal_bits": None,
        }
    return out or None


def rescore_single_checkpoint(
    ckpt_path: Path,
    *,
    splits: Mapping[str, Any],
    megascale_data: Mapping[str, Any],
    proteingym_data: Mapping[str, Any],
    pg_scope_meta: Mapping[str, Any],
    contact_domains: list[dict[str, Any]],
    device: torch.device,
    precision: str,
    batch_size: int,
    n_eval_draws: int,
    loo_probes: int,
    max_train_domains: int | None,
    skip_three_tier: bool,
    skip_contacts: bool,
    proteingym_milestone_only: bool,
    eval_seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    spec = MultimodalRunSpec.from_dict(ckpt["run_spec"])

    model = MultiTrackProteinTransformer(
        spec.scale_id,
        mode=spec.mode,
        objective=spec.objective,
        max_seq_len=spec.max_seq_len,
        use_pair_geom=spec.use_pair_geom,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    pcounts = count_multimodal_parameters(model)

    rec: dict[str, Any] = {
        "schema": RESCORE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": spec.run_id,
        "mode": spec.mode,
        "objective": spec.objective,
        "paradigm_display": spec.paradigm_display,
        "scale_id": spec.scale_id,
        "struct_drop_prob": float(spec.struct_drop_prob),
        "epoch": int(ckpt.get("epoch", 0)),
        "global_step": int(ckpt.get("global_step", 0)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "checkpoint_name": ckpt_path.name,
        "parameter_counts": pcounts,
        "run_spec": spec.to_dict(),
    }

    tt_res: dict[str, Any] | None = None
    if not skip_three_tier:
        tt_res = evaluate_multimodal_three_tier(
            model,
            train_sub_store=splits["eval_train_sub"],
            unseen_homolog_store=splits["eval_unseen_homolog"],
            unseen_fold_store=splits["eval_unseen_fold"],
            mode=spec.mode,
            objective=spec.objective,
            batch_size=batch_size,
            precision=precision,
            n_draws=n_eval_draws,
            loo_probes=loo_probes,
            eval_seed=eval_seed,
            mask_rate=spec.effective_mask_rate,
            eval_temperature_calibration=True,
        )
        rec["three_tier_bits"] = tt_res

    rec["megascale"] = evaluate_multimodal_megascale(
        model,
        megascale_data,
        mode=spec.mode,
        objective=spec.objective,
        batch_size=batch_size,
        precision=precision,
    )

    if spec.mode != "struct_cond":
        pg_res = evaluate_proteingym_substitutions(
            model,
            proteingym_data,
            objective=spec.objective,
            milestone_only=bool(proteingym_milestone_only),
            batch_size=batch_size,
            precision=precision,
        )
        pg_res.update(dict(pg_scope_meta))
        rec["proteingym"] = pg_res
        if not skip_contacts and contact_domains:
            rec["contacts"] = evaluate_unseen_fold_contacts(
                model,
                contact_domains,
                objective=spec.objective,
                batch_size=batch_size,
                precision=precision,
            )

    if spec.mode == "joint_to_seq":
        rec["seq_to_struct_readout"] = evaluate_sequence_to_structure_readout(
            model,
            splits["eval_unseen_fold"],
            batch_size=min(batch_size, 32),
            precision=precision,
        )
        rec["output_track_bits"] = evaluate_joint_to_seq_structure_track(
            model,
            unseen_fold_store=splits["eval_unseen_fold"],
            unseen_homolog_store=splits["eval_unseen_homolog"],
            train_store=splits["train"],
            max_train_domains=max_train_domains,
            batch_size=batch_size,
            precision=precision,
            eval_temperature_calibration=True,
            eval_seed=eval_seed,
            sequence_delta_h_by_split=_seq_delta_h_from_three_tier(tt_res),
        )

    rec["rescore_wall_sec"] = float(time.perf_counter() - t0)
    del model, ckpt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _sanitize_for_strict_json(rec)


def _compact_row(rec: Mapping[str, Any]) -> dict[str, Any]:
    tt_all = rec.get("three_tier_bits") or {}
    tt = tt_all.get("native") or {}
    bext = tt_all.get("b_ext_diagnostics") or {}
    ms = rec.get("megascale") or {}
    pg = rec.get("proteingym") or {}
    otb = rec.get("output_track_bits") or {}
    otb_dec = otb.get("decomposition") or {}
    otb_joint_uf = ((otb.get("joint_bits") or {}).get("unseen_fold")) or {}
    return {
        "run_id": rec["run_id"],
        "mode": rec["mode"],
        "objective": rec["objective"],
        "scale_id": rec["scale_id"],
        "struct_drop_prob": rec.get("struct_drop_prob"),
        "epoch": rec["epoch"],
        "H_unseen_fold": tt.get("H_unseen_fold"),
        "H_unseen_fold_cal": tt.get("H_unseen_fold_cal"),
        "Delta_cal": tt.get("Delta_cal"),
        "b_ext_vs_shuffled_raw": bext.get("b_ext_vs_shuffled_bits_per_res"),
        "b_ext_vs_shuffled_cal": bext.get("b_ext_vs_shuffled_cal_bits_per_res"),
        "b_ext_vs_empty_raw": bext.get("b_ext_vs_empty_bits_per_res"),
        "b_ext_vs_empty_cal": bext.get("b_ext_vs_empty_cal_bits_per_res"),
        "megascale_n_domains": ms.get("n_domains"),
        "megascale_overall": ms.get("overall_spearman_mean"),
        "megascale_scope": ms.get("benchmark_scope"),
        "proteingym_n_assays": pg.get("n_assays"),
        "proteingym_assay": pg.get("assay_mean_spearman"),
        "proteingym_scope": pg.get("benchmark_scope"),
        "delta_h_univ_X_given_S": otb_dec.get("delta_h_univ_X_given_S"),
        "delta_h_res_X_given_S": otb_dec.get("delta_h_res_X_given_S"),
        "Delta_cal_unseen_fold_X_given_S": otb_dec.get("Delta_cal_unseen_fold_X_given_S"),
        "delta_h_S_X_joint_unseen_fold": otb_joint_uf.get("delta_h_S_X_joint_bits"),
        "rescore_wall_sec": rec.get("rescore_wall_sec"),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_all = time.perf_counter()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = Multimodal3DBundle(args.bundle_dir)
    splits = bundle.load_splits()
    megascale_data = bundle.load_megascale()
    proteingym_data = bundle.load_proteingym()
    contact_domains = bundle.load_contacts()

    _verify_decontaminated_benchmark(
        megascale_data, "megascale_ddg", allow_unfiltered=bool(args.allow_unfiltered_bundle)
    )
    pg_scope_meta = _verify_decontaminated_benchmark(
        proteingym_data, "proteingym_substitutions", allow_unfiltered=bool(args.allow_unfiltered_bundle)
    )
    assert megascale_data is not None and proteingym_data is not None

    scale_filter = {s.strip() for s in args.scales.split(",") if s.strip()}
    mode_filter = {canonicalize_mode(m.strip()) for m in args.modes.split(",") if m.strip()}
    obj_filter = {canonicalize_objective(o.strip()) for o in args.objectives.split(",") if o.strip()}
    rid_filter = {r.strip() for r in args.run_ids.split(",") if r.strip()}

    ckpt_paths = _discover_checkpoints(args)
    if not ckpt_paths:
        raise FileNotFoundError("No checkpoints matched discovery criteria")

    dev = torch.device(args.device)
    max_tr = None if int(args.max_train_domains) <= 0 else int(args.max_train_domains)
    rows: list[dict[str, Any]] = []

    for cp in ckpt_paths:
        # Lightweight header peek for filtering before GPU load
        meta = torch.load(cp, map_location="cpu", weights_only=False)
        spec = MultimodalRunSpec.from_dict(meta["run_spec"])
        del meta
        if scale_filter and spec.scale_id not in scale_filter:
            continue
        if mode_filter and spec.mode not in mode_filter:
            continue
        if obj_filter and spec.objective not in obj_filter:
            continue
        if rid_filter and spec.run_id not in rid_filter:
            continue

        print(
            f"[rescore] Scoring {spec.run_id} (mode={spec.mode}, obj={spec.objective}, scale={spec.scale_id}) ...",
            flush=True,
        )
        rec = rescore_single_checkpoint(
            cp,
            splits=splits,
            megascale_data=megascale_data,
            proteingym_data=proteingym_data,
            pg_scope_meta=pg_scope_meta,
            contact_domains=contact_domains,
            device=dev,
            precision=args.precision,
            batch_size=int(args.batch_size),
            n_eval_draws=int(args.n_eval_draws),
            loo_probes=int(args.loo_probes),
            max_train_domains=max_tr,
            skip_three_tier=bool(args.skip_three_tier),
            skip_contacts=bool(args.skip_contacts),
            proteingym_milestone_only=bool(args.proteingym_milestone_only),
            eval_seed=int(args.seed),
        )
        assert_no_forbidden_infra_strings(rec, label=f"rescore_{spec.run_id}")
        atomic_write_json_with_sha256(out_dir / f"rescore_{spec.run_id}.json", rec)
        row = _compact_row(rec)
        rows.append(row)
        print(
            f"[rescore] Done {spec.run_id} ({rec['rescore_wall_sec']:.1f}s): "
            f"MS={row['megascale_overall']}, PG={row['proteingym_assay']}, "
            f"b_ext_shuf_cal={row['b_ext_vs_shuffled_cal']}, dh_X|S={row['delta_h_univ_X_given_S']}",
            flush=True,
        )

    summary = _sanitize_for_strict_json(
        {
            "schema": RESCORE_SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "n_checkpoints_scored": len(rows),
            "total_wall_sec": float(time.perf_counter() - t_all),
            "runs": rows,
        }
    )
    assert_no_forbidden_infra_strings(summary, label="rescore_summary")
    atomic_write_json_with_sha256(out_dir / "rescore_summary.json", summary)
    print(f"[rescore] Completed {len(rows)} checkpoints in {summary['total_wall_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
