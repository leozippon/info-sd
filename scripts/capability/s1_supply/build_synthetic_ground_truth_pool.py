#!/usr/bin/env python3
"""Build and freeze the Unified Dual Supply-Side Benchmark Pools (Section 6.1).

Generates and SHA-256 freezes:
  1. ``synthetic_gt_100m`` (100,663,296-residue multimodal ground-truth pool + eval suite)
  2. ``pure_random_multitrack`` (deterministic multi-track companion across 0.25x..16x)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.synthetic_pool import (
    CANONICAL_LOCAL_FROZEN_ROOT,
    HamiltonianConfig,
    MultimodalTrackConfig,
    build_and_freeze_pure_random_multitrack,
    build_and_freeze_synthetic_gt_100m,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output-root",
        type=Path,
        default=CANONICAL_LOCAL_FROZEN_ROOT,
        help="Target frozen pools directory (default: %(default)s)",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Torch device for vectorized scaffold & ancestral sampling (default: cuda:0)",
    )
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--beta-3mer", type=float, default=2.36)
    p.add_argument("--beta-4mer", type=float, default=2.26)
    p.add_argument("--beta-5mer", type=float, default=2.21)
    p.add_argument("--beta-hop1", type=float, default=1.67)
    p.add_argument("--beta-hop3", type=float, default=4.24)
    p.add_argument("--beta-burial", type=float, default=1.16)
    p.add_argument("--beta-secondary", type=float, default=0.58)
    p.add_argument("--beta-site-sparse", type=float, default=2.15)
    p.add_argument("--beta-contact", type=float, default=1.38)
    p.add_argument("--gamma-geom", type=float, default=0.12)
    p.add_argument("--alpha-pack", type=float, default=0.22)
    p.add_argument("--alpha-pack-orth", type=float, default=0.74)
    p.add_argument("--sigma-pack", type=float, default=1.24)
    p.add_argument("--alpha-z2-seq", type=float, default=0.32)
    p.add_argument("--alpha-z2-env", type=float, default=0.42)
    p.add_argument("--alpha-z2-fam", type=float, default=0.28)
    p.add_argument("--skip-pure-random", action="store_true")
    p.add_argument("--skip-synthetic", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root: Path = args.output_root
    out_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {}
    if not args.skip_synthetic:
        h_cfg = HamiltonianConfig(
            master_seed=args.seed,
            beta_3mer=args.beta_3mer,
            beta_4mer=args.beta_4mer,
            beta_5mer=args.beta_5mer,
            beta_hop1_pair=args.beta_hop1,
            beta_hop3_target=args.beta_hop3,
            beta_burial=args.beta_burial,
            beta_secondary=args.beta_secondary,
            beta_site_sparse=args.beta_site_sparse,
            beta_contact=args.beta_contact,
        )
        m_cfg = MultimodalTrackConfig(
            seed=args.seed + 1,
            gamma_geom=args.gamma_geom,
            alpha_pack=args.alpha_pack,
            alpha_pack_orth=args.alpha_pack_orth,
            sigma_pack=args.sigma_pack,
            alpha_z2_seq=args.alpha_z2_seq,
            alpha_z2_env=args.alpha_z2_env,
            alpha_z2_fam=args.alpha_z2_fam,
        )
        synth_manifest = build_and_freeze_synthetic_gt_100m(
            out_root / "synthetic_gt_100m",
            ham_config=h_cfg,
            mm_config=m_cfg,
            device=args.device,
        )
        summary["synthetic_gt_100m"] = {
            "entropies": synth_manifest["ground_truth_entropies"],
            "multimodal_mi": synth_manifest["ground_truth_multimodal_mi"],
            "scaffold_qc": synth_manifest["scaffold_geometry_qc"],
            "elapsed_s": synth_manifest["build_elapsed_seconds"],
        }

    if not args.skip_pure_random:
        pr_manifest = build_and_freeze_pure_random_multitrack(
            out_root / "pure_random_multitrack",
            seed=args.seed + 2,
        )
        summary["pure_random_multitrack"] = {
            "channel_mi": pr_manifest["channel_information_bits_per_res"],
            "elapsed_s": pr_manifest["build_elapsed_seconds"],
        }

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
