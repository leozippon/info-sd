#!/usr/bin/env python3
"""Generate the P2 Items 7 & 10a completion + milestone-snapshot + 150M/650M Muon manifest.

Produces ``p2_s2lg_completion_and_muon_manifest.json`` (+ ``.sha256``) compatible with
``scripts/demand_phase_diagram/run_demand_phase_spot_worker.py`` (including ``torchrun`` DDP
with ``WORLD_SIZE=8``) and resume-compatible with existing ``stage2_large_25m`` checkpoints:
  1. Completion of 150M MLM-15% & MDM to ep=80 (with milestone checkpoints e0001..e0020)
  2. Completion of 650M MLM-15% & MDM to ep=25 (with milestone checkpoints e0001,e0005,e0010,e0020)
  3. Completion of 650M AR from ep=10 -> ep=20 + fast 650M AR ep=1,5 snapshot pass
  4. 150M {AR, MLM-15%, MDM} Muon (ep=40) and 650M {AR, MDM} Muon (ep=20)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.supply_demand.corpus import atomic_write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.spec import Stage2RunSpec  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402

S2LG_P2_MANIFEST_SCHEMA = "stage2_p2_s2lg_completion_and_muon_manifest_v1"
DEFAULT_BUNDLE_DIR = Path("/Data/lzp/plm-capability-boundaries/output/stage2_large_25m")
DEFAULT_ARM_ID = "M2372_all_cath"


def build_p2_s2lg_completion_and_muon_runs(
    *,
    arm_id: str = DEFAULT_ARM_ID,
    seed: int = 20261128,
    muon_lr: float = 0.02,
    milestone_epochs: tuple[int, ...] = (1, 5, 10, 20),
) -> list[Stage2RunSpec]:
    """Construct the 11 P2 Items 7 & 10a Stage-2 large-scale completion and Muon runs."""
    runs: list[Stage2RunSpec] = [
        # 1. Resume/complete 150M MLM-15% & MDM to ep=80 (exact run_id/bs/ga for checkpoint resume)
        Stage2RunSpec(
            run_id="s2lg_m2372_all_cath_mlm_15_150m_e80",
            arm_id=arm_id,
            objective="mlm_15",
            scale_id="150m",
            max_epochs=80,
            eval_epochs=(1, 2, 5, 10, 20, 40, 60, 80),
            batch_size=64,
            grad_accum_steps=2,
            seed=int(seed),
            gradient_checkpointing=False,
            save_final_checkpoint=True,
            save_milestone_epochs=milestone_epochs,
        ),
        Stage2RunSpec(
            run_id="s2lg_m2372_all_cath_mdm_150m_e80",
            arm_id=arm_id,
            objective="oa_uniform",
            scale_id="150m",
            max_epochs=80,
            eval_epochs=(1, 2, 5, 10, 20, 40, 60, 80),
            batch_size=64,
            grad_accum_steps=2,
            seed=int(seed),
            gradient_checkpointing=False,
            save_final_checkpoint=True,
            save_milestone_epochs=milestone_epochs,
        ),
        # 2. Resume/complete 650M MLM-15% & MDM to ep=25
        Stage2RunSpec(
            run_id="s2lg_m2372_all_cath_mlm_15_650m_e80",
            arm_id=arm_id,
            objective="mlm_15",
            scale_id="650m",
            max_epochs=25,
            eval_epochs=(1, 2, 5, 10, 15, 20, 25),
            batch_size=32,
            grad_accum_steps=4,
            seed=int(seed),
            gradient_checkpointing=True,
            save_final_checkpoint=True,
            save_milestone_epochs=milestone_epochs,
        ),
        Stage2RunSpec(
            run_id="s2lg_m2372_all_cath_mdm_650m_e80",
            arm_id=arm_id,
            objective="oa_uniform",
            scale_id="650m",
            max_epochs=25,
            eval_epochs=(1, 2, 5, 10, 15, 20, 25),
            batch_size=32,
            grad_accum_steps=4,
            seed=int(seed),
            gradient_checkpointing=True,
            save_final_checkpoint=True,
            save_milestone_epochs=milestone_epochs,
        ),
        # 3. Complete 650M AR ep=10 -> ep=20 + fast 650M AR ep=1,5 milestone snapshot pass
        Stage2RunSpec(
            run_id="s2lg_m2372_all_cath_ar_650m_e80",
            arm_id=arm_id,
            objective="ar",
            scale_id="650m",
            max_epochs=20,
            eval_epochs=(1, 2, 5, 10, 15, 20),
            batch_size=32,
            grad_accum_steps=4,
            seed=int(seed),
            gradient_checkpointing=True,
            save_final_checkpoint=True,
            save_milestone_epochs=milestone_epochs,
        ),
        Stage2RunSpec(
            run_id="s2lg_m2372_all_cath_ar_650m_snap_e5",
            arm_id=arm_id,
            objective="ar",
            scale_id="650m",
            max_epochs=5,
            eval_epochs=(1, 2, 5),
            batch_size=32,
            grad_accum_steps=4,
            seed=int(seed),
            gradient_checkpointing=True,
            save_final_checkpoint=True,
            save_milestone_epochs=(1, 5),
        ),
    ]

    # 4. 150M {AR, MLM-15%, MDM} Muon (DDP-compatible)
    for obj_slug, obj in (("ar", "ar"), ("mlm_15", "mlm_15"), ("mdm", "oa_uniform")):
        runs.append(
            Stage2RunSpec(
                run_id=f"s2lg_m2372_all_cath_{obj_slug}_150m_muon_e40",
                arm_id=arm_id,
                objective=obj,
                scale_id="150m",
                max_epochs=40,
                eval_epochs=(1, 2, 5, 10, 20, 40),
                batch_size=64,
                grad_accum_steps=2,
                seed=int(seed),
                optimizer="muon",
                muon_lr=float(muon_lr),
                gradient_checkpointing=False,
                save_final_checkpoint=True,
                save_milestone_epochs=milestone_epochs,
            )
        )

    # 5. 650M {AR, MDM} Muon (DDP-compatible)
    for obj_slug, obj in (("ar", "ar"), ("mdm", "oa_uniform")):
        runs.append(
            Stage2RunSpec(
                run_id=f"s2lg_m2372_all_cath_{obj_slug}_650m_muon_e20",
                arm_id=arm_id,
                objective=obj,
                scale_id="650m",
                max_epochs=20,
                eval_epochs=(1, 2, 5, 10, 20),
                batch_size=32,
                grad_accum_steps=4,
                seed=int(seed),
                optimizer="muon",
                muon_lr=float(muon_lr),
                gradient_checkpointing=True,
                save_final_checkpoint=True,
                save_milestone_epochs=milestone_epochs,
            )
        )

    seen: set[str] = set()
    for r in runs:
        if r.run_id in seen:
            raise ValueError(f"Duplicate run_id in P2 s2lg manifest: {r.run_id!r}")
        seen.add(r.run_id)
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination path (e.g. .../p2_s2lg_completion_and_muon_manifest.json)",
    )
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--arm-id", type=str, default=DEFAULT_ARM_ID)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    args = parser.parse_args(argv)

    runs = build_p2_s2lg_completion_and_muon_runs(
        arm_id=args.arm_id,
        seed=int(args.seed),
        muon_lr=float(args.muon_lr),
    )
    payload: dict[str, Any] = {
        "schema": S2LG_P2_MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bundle_dir": str(args.bundle_dir),
        "arm_id": args.arm_id,
        "n_runs": len(runs),
        "n_muon_runs": sum(1 for r in runs if r.optimizer == "muon"),
        "n_adamw_completion_runs": sum(1 for r in runs if r.optimizer == "adamw"),
        "runs": [r.to_dict() for r in runs],
    }
    assert_no_forbidden_infra_strings(payload, label=args.out.name)
    json.dumps(payload, sort_keys=True, allow_nan=False)
    digest = atomic_write_json_with_sha256(args.out, payload)
    print(
        f"[p2-s2lg-manifest] Wrote {len(runs)} runs "
        f"(completion={payload['n_adamw_completion_runs']}, muon={payload['n_muon_runs']}) "
        f"-> {args.out} (sha256={digest[:16]}...)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
