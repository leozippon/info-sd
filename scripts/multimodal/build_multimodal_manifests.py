#!/usr/bin/env python3
"""Build P2 Item 10c manifests for multimodal completion (35M e200 + 150M e60) & structure dropout sweep.

Outputs two validated JSON manifests (+ ``.sha256`` sidecars) directly consumable by
``scripts/multimodal/run_multimodal_spot_worker.py --queue-json ...``:
  1. ``p2_mm_completion_manifest.json``:
       - All incomplete ``35m`` (``ep=200``) runs (plus any incomplete ``0.5m/2m/8m`` runs when
         ``--include-incomplete-small`` is enabled), preserving exact legacy ``run_id`` and
         ``struct_drop_prob=0.0`` for ``struct_cond`` so spot-resumed runs continue seamlessly.
       - All 9 ``150m`` (``ep=60``) runs across ``{pure_seq, struct_cond, joint_to_seq} x {ar, mlm_15, mdm}``
         on the P0.1-decontaminated ``multimodal_3d_bundle``.
  2. ``p2_mm_struct_dropout_manifest.json``:
       - All 9 ``8m`` (``ep=200``) ``struct_cond`` runs across ``{ar, mlm_15, mdm} x struct_drop_prob
         in {0.0, 0.30, 0.50}``, testing closed-loop suppression of the unmasked-Z lookup-key
         ``Delta_cal`` divergence.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.multimodal.spec import (  # noqa: E402
    MultimodalRunSpec,
    choose_milestone_epochs,
    default_struct_drop_prob_for_mode,
    format_multimodal_run_id,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.multimodal.training import is_multimodal_run_completed  # noqa: E402
from src.infosd.supply_demand.corpus import atomic_write_json_with_sha256  # noqa: E402

P2_MANIFEST_SCHEMA = "multimodal_3d_p2_manifest_v1"
CANONICAL_MODES: tuple[str, ...] = ("pure_seq", "struct_cond", "joint_to_seq")
CANONICAL_OBJECTIVES: tuple[str, ...] = ("ar", "mlm_15", "mdm")
DROPOUT_SWEEP_RATES: tuple[float, ...] = (0.0, 0.30, 0.50)

# Exact 200-epoch milestone cadence matching multimodal_manifest.json
E200_MILESTONES: tuple[int, ...] = (1, 2, 5, 10, 20, 40, 80, 120, 200)
E60_MILESTONES: tuple[int, ...] = (1, 2, 5, 10, 20, 40, 60)

DEFAULT_BATCH_BY_SCALE: dict[str, tuple[int, int]] = {
    "0.5m": (64, 1),
    "2m": (64, 1),
    "8m": (64, 1),
    "35m": (32, 2),
    "150m": (16, 4),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory where p2_mm_completion_manifest.json & p2_mm_struct_dropout_manifest.json are written.",
    )
    p.add_argument(
        "--existing-runs-dir",
        type=Path,
        default=None,
        help="Optional existing multimodal_3d/runs directory to filter already-completed 0.5m..35m runs.",
    )
    p.add_argument(
        "--legacy-manifest",
        type=Path,
        default=None,
        help="Optional legacy multimodal_manifest.json to preserve exact run_ids/hyperparameters for resumed runs.",
    )
    p.add_argument(
        "--include-incomplete-small",
        action="store_true",
        default=True,
        help="Include any incomplete 0.5m/2m/8m e200 runs (default: True).",
    )
    p.add_argument(
        "--no-include-incomplete-small",
        dest="include_incomplete_small",
        action="store_false",
    )
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--checkpoint-interval-sec", type=float, default=300.0)
    return p.parse_args(argv)


def _is_run_already_complete(runs_dir: Path | None, run_id: str) -> bool:
    if runs_dir is None or not runs_dir.is_dir():
        return False
    if is_multimodal_run_completed(runs_dir, run_id):
        return True
    # Also respect receipt JSON status == "complete" when sidecars weren't synced locally
    jp = runs_dir / f"{run_id}.json"
    if not jp.is_file():
        return False
    try:
        doc = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(doc, Mapping) and doc.get("status") == "complete"


def _make_run_spec(
    *,
    mode: str,
    objective: str,
    scale_id: str,
    max_epochs: int,
    struct_drop_prob: float | None = None,
    include_sdrop_tag: bool = False,
    seed: int = 20261128,
    checkpoint_interval_sec: float = 300.0,
    eval_epochs: tuple[int, ...] | None = None,
    run_id_override: str | None = None,
) -> MultimodalRunSpec:
    eff_sdrop = (
        default_struct_drop_prob_for_mode(mode)
        if struct_drop_prob is None
        else float(struct_drop_prob)
    )
    run_id = run_id_override or format_multimodal_run_id(
        mode,
        objective,
        scale_id,
        max_epochs,
        struct_drop_prob=eff_sdrop,
        include_sdrop_tag=include_sdrop_tag,
        prefix="mm",
    )
    bs, ga = DEFAULT_BATCH_BY_SCALE[scale_id]
    if eval_epochs is None:
        if max_epochs == 200:
            eval_epochs = E200_MILESTONES
        elif max_epochs == 60:
            eval_epochs = E60_MILESTONES
        else:
            eval_epochs = choose_milestone_epochs(max_epochs)
    return MultimodalRunSpec(
        run_id=run_id,
        mode=mode,
        objective=objective,
        scale_id=scale_id,
        max_epochs=int(max_epochs),
        eval_epochs=eval_epochs,
        lambda_struct=1.0,
        lambda_contact=0.25,
        struct_drop_prob=eff_sdrop,
        struct_mask_prob=0.50,
        use_pair_geom=True,
        lr_schedule="wsd",
        weight_decay=0.01,
        precision="bf16",
        optimizer="adamw",
        batch_size=bs,
        grad_accum_steps=ga,
        seed=int(seed),
        checkpoint_interval_sec=float(checkpoint_interval_sec),
        save_final_checkpoint=True,
        eval_downstream_at_milestones=True,
        eval_contacts_at_milestones=True,
        eval_temperature_calibration=True,
    )


def build_p2_completion_manifest(
    *,
    existing_runs_dir: Path | None = None,
    legacy_manifest_path: Path | None = None,
    include_incomplete_small: bool = True,
    seed: int = 20261128,
    checkpoint_interval_sec: float = 300.0,
) -> dict[str, Any]:
    """Build manifest finishing all incomplete 35M (e200) + 150M (e60) runs (and any incomplete smaller runs)."""
    legacy_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    if legacy_manifest_path is not None and legacy_manifest_path.is_file():
        raw_leg = json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
        for it in raw_leg.get("runs", []):
            sp = MultimodalRunSpec.from_dict(it)
            legacy_by_key[(sp.scale_id, sp.objective, sp.mode)] = it

    specs: list[MultimodalRunSpec] = []

    # 1. Any incomplete smaller scale (0.5m, 2m, 8m) runs if existing_runs_dir is inspected
    if include_incomplete_small and existing_runs_dir is not None and existing_runs_dir.is_dir():
        for sc in ("0.5m", "2m", "8m"):
            for obj in CANONICAL_OBJECTIVES:
                for mode in CANONICAL_MODES:
                    cand_id = format_multimodal_run_id(mode, obj, sc, 200, prefix="mm")
                    if not _is_run_already_complete(existing_runs_dir, cand_id):
                        leg = legacy_by_key.get((sc, obj, mode))
                        leg_eval = tuple(int(e) for e in leg["eval_epochs"]) if (leg and leg.get("eval_epochs")) else None
                        specs.append(
                            _make_run_spec(
                                mode=mode,
                                objective=obj,
                                scale_id=sc,
                                max_epochs=200,
                                struct_drop_prob=default_struct_drop_prob_for_mode(mode),
                                seed=seed,
                                checkpoint_interval_sec=checkpoint_interval_sec,
                                eval_epochs=leg_eval,
                                run_id_override=cand_id,
                            )
                        )

    # 2. All incomplete 35m (ep=200) runs
    for obj in CANONICAL_OBJECTIVES:
        for mode in CANONICAL_MODES:
            cand_id = format_multimodal_run_id(mode, obj, "35m", 200, prefix="mm")
            if _is_run_already_complete(existing_runs_dir, cand_id):
                continue
            leg = legacy_by_key.get(("35m", obj, mode))
            leg_eval = tuple(int(e) for e in leg["eval_epochs"]) if (leg and leg.get("eval_epochs")) else None
            specs.append(
                _make_run_spec(
                    mode=mode,
                    objective=obj,
                    scale_id="35m",
                    max_epochs=200,
                    struct_drop_prob=default_struct_drop_prob_for_mode(mode),
                    seed=seed,
                    checkpoint_interval_sec=checkpoint_interval_sec,
                    eval_epochs=leg_eval,
                    run_id_override=cand_id,
                )
            )

    # 3. All 9 150m (ep=60) runs across {pure_seq, struct_cond, joint_to_seq} x {ar, mlm_15, mdm}
    for obj in CANONICAL_OBJECTIVES:
        for mode in CANONICAL_MODES:
            cand_id = format_multimodal_run_id(mode, obj, "150m", 60, prefix="mm")
            if _is_run_already_complete(existing_runs_dir, cand_id):
                continue
            specs.append(
                _make_run_spec(
                    mode=mode,
                    objective=obj,
                    scale_id="150m",
                    max_epochs=60,
                    struct_drop_prob=default_struct_drop_prob_for_mode(mode),
                    seed=seed,
                    checkpoint_interval_sec=checkpoint_interval_sec,
                    run_id_override=cand_id,
                )
            )

    manifest = {
        "schema": P2_MANIFEST_SCHEMA,
        "manifest_kind": "p2_mm_completion",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "P2 Item 10c completion queue: finishes incomplete 35M (ep=200) and 150M (ep=60) "
            "runs across {pure_seq, struct_cond, joint_to_seq} x {ar, mlm_15, mdm} on the "
            "P0.1-decontaminated multimodal_3d_bundle."
        ),
        "n_runs": len(specs),
        "n_runs_by_scale": {
            sc: sum(1 for s in specs if s.scale_id == sc)
            for sc in sorted({s.scale_id for s in specs})
        },
        "runs": [s.to_dict() for s in specs],
    }
    assert_no_forbidden_infra_strings(manifest, label="p2_mm_completion_manifest")
    return manifest


def build_p2_struct_dropout_manifest(
    *,
    seed: int = 20261128,
    checkpoint_interval_sec: float = 300.0,
) -> dict[str, Any]:
    """Build 9-run 8M (ep=200) struct_cond structure dropout sweep: {ar, mlm_15, mdm} x {0.0, 0.30, 0.50}."""
    specs: list[MultimodalRunSpec] = []
    for obj in CANONICAL_OBJECTIVES:
        for drop_p in DROPOUT_SWEEP_RATES:
            specs.append(
                _make_run_spec(
                    mode="struct_cond",
                    objective=obj,
                    scale_id="8m",
                    max_epochs=200,
                    struct_drop_prob=drop_p,
                    include_sdrop_tag=True,
                    seed=seed,
                    checkpoint_interval_sec=checkpoint_interval_sec,
                )
            )

    manifest = {
        "schema": P2_MANIFEST_SCHEMA,
        "manifest_kind": "p2_mm_struct_dropout",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "P2 Item 10c structure dropout sweep: 8M (ep=200) struct_cond across "
            "{ar, mlm_15, mdm} x struct_drop_prob in {0.0, 0.30, 0.50} testing closed-loop "
            "suppression of the unmasked-Z lookup-key Delta_cal blowup."
        ),
        "scale_id": "8m",
        "max_epochs": 200,
        "struct_drop_probs": list(DROPOUT_SWEEP_RATES),
        "n_runs": len(specs),
        "runs": [s.to_dict() for s in specs],
    }
    assert_no_forbidden_infra_strings(manifest, label="p2_mm_struct_dropout_manifest")
    return manifest


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    comp = build_p2_completion_manifest(
        existing_runs_dir=args.existing_runs_dir,
        legacy_manifest_path=args.legacy_manifest,
        include_incomplete_small=bool(args.include_incomplete_small),
        seed=int(args.seed),
        checkpoint_interval_sec=float(args.checkpoint_interval_sec),
    )
    sdrop = build_p2_struct_dropout_manifest(
        seed=int(args.seed),
        checkpoint_interval_sec=float(args.checkpoint_interval_sec),
    )

    p_comp = out_dir / "p2_mm_completion_manifest.json"
    p_sdrop = out_dir / "p2_mm_struct_dropout_manifest.json"
    atomic_write_json_with_sha256(p_comp, comp)
    atomic_write_json_with_sha256(p_sdrop, sdrop)
    print(
        f"[p2-manifests] Wrote {p_comp.name} ({comp['n_runs']} runs: {comp['n_runs_by_scale']}) "
        f"and {p_sdrop.name} ({sdrop['n_runs']} runs)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
