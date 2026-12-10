#!/usr/bin/env python3
"""CLI Entry Point for Wet-Lab Round-1 -> Higher-Order (3-8 Mutations) Enzyme Design Workflow.

Executes `run_wetlab_enzyme_round1_to_high_order_workflow`:
  `WT 3D active pocket + homolog MSA (<99% identity) + Round-1 (24/96) single/double labels`
  -> Eq. (5) zero-shot dual path integral prior (`B_ext`)
  -> Eq. (6) monotonic 2-state Boltzmann link `g_theta` + epistatic GP posterior `(mu, sigma, UCB_beta)`
  -> SHA-256-verified Top-24 (`A01..D06`) & Top-96 (`A01..H12`) wet-lab microplate design receipt.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.infosd.epistasis_specialization import (  # noqa: E402
    load_wsd_fork_weights,
    run_wetlab_enzyme_round1_to_high_order_workflow,
)
from src.infosd.panmodal_arena.models import PanModalArenaModel  # noqa: E402
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ArenaModelSpec,
    build_toy_arena_spec,
    solve_arena_scale,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.provenance import collect_runtime_provenance  # noqa: E402
from src.infosd.supply_demand.corpus import (  # noqa: E402
    atomic_write_json_with_sha256,
    parse_pdb_cb_coords,
)

WETLAB_WORKFLOW_RECEIPT_SCHEMA = "wetlab_enzyme_round1_to_high_order_receipt"


def _load_fasta_or_a3m_sequences(msa_path: Path) -> list[str]:
    seqs: list[str] = []
    cur: list[str] = []
    for raw_line in msa_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Wet-Lab Multi-Site Enzyme Round-1 -> Higher-Order (3-8) Closed-Loop Designer"
    )
    p.add_argument("--checkpoint", type=Path, required=True, help="Specialized epistasis checkpoint path.")
    p.add_argument("--arch-family", type=str, default="isd_champion_moe_attnres_se3")
    p.add_argument("--scale-tier", type=str, default="35m_iso_active")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument(
        "--input-json",
        type=Path,
        required=True,
        help="JSON payload with `wt_sequence`, `round1_variants`, `candidate_variants`, optional `y_wt`, `coords_xyz`, `active_pocket_residues`, `homolog_msa_sequences`, `candidate_true_activities`.",
    )
    p.add_argument("--pdb-file", type=Path, default=None, help="Optional WT PDB/PDB.gz file for 3D coordinates.")
    p.add_argument("--msa-file", type=Path, default=None, help="Optional FASTA/A3M homolog MSA file.")
    p.add_argument("--ucb-beta", type=float, default=1.0)
    p.add_argument("--ranking-criterion", type=str, choices=("ucb", "posterior_mean"), default="ucb")
    p.add_argument("--min-order", type=int, default=3)
    p.add_argument("--max-order", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--precision", type=str, choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dev = torch.device(args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    tier_low = str(args.scale_tier).strip().lower()
    raw_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(raw_ckpt, dict) and isinstance(raw_ckpt.get("model_spec"), dict):
        model_spec = ArenaModelSpec.from_dict(raw_ckpt["model_spec"])
    elif tier_low in ("toy", "toy_64d"):
        model_spec = build_toy_arena_spec(args.arch_family, max_seq_len=int(args.max_seq_len))
    else:
        model_spec = solve_arena_scale(args.arch_family, args.scale_tier, max_seq_len=int(args.max_seq_len))
    del raw_ckpt

    model = PanModalArenaModel(model_spec).to(dev)
    ckpt_meta = load_wsd_fork_weights(model, args.checkpoint, device=dev)
    model.eval()

    inp_doc: dict[str, Any] = json.loads(args.input_json.read_text(encoding="utf-8"))
    wt_seq = str(inp_doc["wt_sequence"]).strip().upper()

    coords_xyz: np.ndarray | None = None
    if args.pdb_file is not None:
        pdb_seq, cb_coords, cb_mask = parse_pdb_cb_coords(args.pdb_file)
        if pdb_seq != wt_seq:
            raise ValueError(f"PDB sequence length/content mismatch with wt_sequence (len {len(pdb_seq)} vs {len(wt_seq)})")
        coords_xyz = np.where(cb_mask[:, None], cb_coords, np.float32(np.nan))
    elif inp_doc.get("coords_xyz") is not None:
        coords_xyz = np.asarray(inp_doc["coords_xyz"], dtype=np.float32)

    msa_seqs: list[str] | None = None
    if args.msa_file is not None:
        msa_seqs = _load_fasta_or_a3m_sequences(args.msa_file)
    elif inp_doc.get("homolog_msa_sequences") is not None:
        msa_seqs = [str(s) for s in inp_doc["homolog_msa_sequences"]]

    wf_res = run_wetlab_enzyme_round1_to_high_order_workflow(
        model,
        wt_seq,
        inp_doc["round1_variants"],
        inp_doc["candidate_variants"],
        y_wt=(float(inp_doc["y_wt"]) if inp_doc.get("y_wt") is not None else None),
        coords_xyz=coords_xyz,
        active_pocket_residues=inp_doc.get("active_pocket_residues"),
        active_pocket_center_xyz=inp_doc.get("active_pocket_center_xyz"),
        homolog_msa_sequences=msa_seqs,
        candidate_true_activities=inp_doc.get("candidate_true_activities"),
        supplemental_single_activities=inp_doc.get("supplemental_single_activities"),
        candidate_order_bounds=(int(args.min_order), int(args.max_order)),
        ucb_beta=float(args.ucb_beta),
        ranking_criterion=args.ranking_criterion,
        batch_size=int(args.batch_size),
        precision=args.precision,
        seed=int(args.seed),
    )

    cfg_snap = {
        "checkpoint_name": args.checkpoint.name,
        "arch_family": args.arch_family,
        "scale_tier": args.scale_tier,
        "ucb_beta": float(args.ucb_beta),
        "ranking_criterion": args.ranking_criterion,
        "candidate_order_bounds": [int(args.min_order), int(args.max_order)],
        "seed": int(args.seed),
    }
    prov = collect_runtime_provenance(cfg_snap)
    payload = {
        "schema": WETLAB_WORKFLOW_RECEIPT_SCHEMA,
        "status": "complete",
        "config_sha256": prov["config_sha256"],
        "provenance": prov,
        "checkpoint": ckpt_meta,
        "workflow": wf_res.to_dict(),
        "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    assert_no_forbidden_infra_strings(payload, label="wetlab_workflow_receipt")
    atomic_write_json_with_sha256(args.out_json, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
