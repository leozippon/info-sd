"""CLI calculator for exact finite-sample Shannon MI and Bayes prequential ground truth of synthetic pools."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.closed_loop.data import sanitize_json
from src.infosd.core.io import write_json_with_sha256
from src.infosd.synthetic_pool.hamiltonian import SyntheticHamiltonian
from src.infosd.synthetic_pool.multimodal_tracks import MultimodalTrackParams
from src.infosd.synthetic_pool.true_demand import (
    DEFAULT_EPS_RES_CUTOFF,
    DEFAULT_M_GRID,
    DEFAULT_N_GRID,
    audit_synthetic_pool_zero_leakage,
    compute_paired_sx_true_demand,
    compute_synthetic_true_demand,
    run_synthetic_statistical_prequential_baselines,
)


def _alpha_tag(alpha: float) -> str:
    return f"alpha_{alpha:.2f}".replace(".", "p").rstrip("0").rstrip("p")


def _discover_pool_dirs(pools_root: Path, alphas: list[float] | None) -> list[tuple[str, Path]]:
    if (pools_root / "hamiltonian_params.npz").is_file():
        return [(pools_root.name.replace("synthetic_gt_", ""), pools_root)]
    out: list[tuple[str, Path]] = []
    if alphas:
        for a in alphas:
            tag = _alpha_tag(float(a))
            pdir = pools_root / f"synthetic_gt_{tag}"
            if not (pdir / "hamiltonian_params.npz").is_file():
                raise FileNotFoundError(f"Missing hamiltonian_params.npz in {pdir}")
            out.append((tag, pdir))
    else:
        for pdir in sorted(pools_root.glob("synthetic_gt_*")):
            if (pdir / "hamiltonian_params.npz").is_file():
                tag = pdir.name[len("synthetic_gt_") :]
                out.append((tag, pdir))
    if not out:
        raise FileNotFoundError(f"No synthetic pool directories with hamiltonian_params.npz found under {pools_root}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pools-root",
        type=Path,
        required=True,
        help="Directory containing synthetic_gt_alpha_* pool subdirectories (or a single pool directory).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Summary JSON path to write/update (default: <pools-root>/synthetic_pools_ground_truth_summary.json).",
    )
    parser.add_argument("--alphas", type=float, nargs="+", default=None)
    parser.add_argument("--m-grid", type=int, nargs="+", default=list(DEFAULT_M_GRID))
    parser.add_argument("--n-grid", type=int, nargs="+", default=list(DEFAULT_N_GRID))
    parser.add_argument("--eps-res-cutoff", type=float, default=DEFAULT_EPS_RES_CUTOFF)
    parser.add_argument("--audit-leakage", action="store_true")
    parser.add_argument("--run-statistical-baselines", action="store_true")
    parser.add_argument("--baseline-m", type=int, default=64)
    parser.add_argument("--paired-sx", action="store_true")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)

    out_path = args.output_json or (args.pools_root / "synthetic_pools_ground_truth_summary.json")
    if out_path.is_file():
        summary: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        summary.setdefault("experiment", "synthetic_pools_ground_truth_summary")
        summary.setdefault("pools", {})
    else:
        summary = {"experiment": "synthetic_pools_ground_truth_summary", "pools": {}}

    pool_entries = _discover_pool_dirs(args.pools_root, args.alphas)
    for tag, pdir in pool_entries:
        ham = SyntheticHamiltonian.from_npz(pdir / "hamiltonian_params.npz")
        true_demand = compute_synthetic_true_demand(
            ham,
            m_grid=args.m_grid,
            n_grid=args.n_grid,
            eps_res_cutoff=args.eps_res_cutoff,
            device=args.device,
            batch_size=args.batch_size,
        )
        pool_rec = summary["pools"].setdefault(tag, {})
        pool_rec["alpha"] = float(ham.config.motif_sharing_alpha)
        manifest_path = pdir / "manifest.json"
        if manifest_path.is_file():
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            if "ground_truth_entropies" in mf:
                pool_rec["ground_truth_entropies"] = mf["ground_truth_entropies"]
            if "distinct_motif_table_counts" in mf:
                pool_rec["distinct_motif_table_counts"] = mf["distinct_motif_table_counts"]
            if "holdout_counts" in mf:
                pool_rec["holdout_counts"] = mf["holdout_counts"]
        pool_rec["true_demand"] = true_demand
        if args.paired_sx:
            import numpy as np

            mm_p: MultimodalTrackParams | None = None
            if (pdir / "multimodal_params.npz").is_file():
                with np.load(pdir / "multimodal_params.npz", allow_pickle=False) as mm_npz:
                    mm_p = MultimodalTrackParams.from_npz(mm_npz)
            else:
                with np.load(pdir / "hamiltonian_params.npz", allow_pickle=False) as ham_npz:
                    if "z1_axis_4" in ham_npz.files:
                        mm_p = MultimodalTrackParams.from_npz(ham_npz)
            if mm_p is not None:
                pool_rec["paired_sx_true_demand"] = compute_paired_sx_true_demand(
                    ham,
                    mm_p,
                    m_grid=args.m_grid,
                    n_grid=args.n_grid,
                    eps_res_cutoff=args.eps_res_cutoff,
                    device=args.device,
                    batch_size=args.batch_size,
                )
        if args.audit_leakage and (pdir / "manifest.json").is_file():
            pool_rec["zero_leakage_audit"] = audit_synthetic_pool_zero_leakage(pdir)
        if args.run_statistical_baselines and (pdir / "manifest.json").is_file():
            from src.infosd.synthetic_pool.dataset import SyntheticPoolStore

            store = SyntheticPoolStore(pdir)
            m_b = min(int(args.baseline_m), max(true_demand["m_grid"]))
            uh0 = store.get_holdout_sets("unseen_homolog", M_families=m_b)[0]
            uf0 = store.get_holdout_sets("unseen_fold", M_families=m_b)[0]
            pool_rec["statistical_prequential_baselines"] = run_synthetic_statistical_prequential_baselines(
                ham,
                store.train_sequences,
                store.train_family_ids,
                uh0.sequences,
                uf0.sequences,
                m_clusters=m_b,
                eps_res_cutoff=args.eps_res_cutoff,
            )

        # Compact headline log
        m_hi = max(true_demand["m_grid"])
        n_hi = max(true_demand["n_grid"])
        cell = true_demand["grid"][f"M{m_hi}"][f"n{n_hi}"]
        fit_n = true_demand["power_law_fits"].get("n96") or true_demand["power_law_fits"].get("n64") or {}
        print(
            f"[true_demand] {tag} (alpha={pool_rec['alpha']:.2f}, eps_res={args.eps_res_cutoff}): "
            f"M={m_hi}, n={n_hi} -> "
            f"K_global={cell['K_global_true_Mbit']:.4f} Mbit (untr={cell['K_global_untruncated_Mbit']:.4f}), "
            f"K_cluster={cell['K_cluster_true_Mbit']:.4f} Mbit (untr={cell['K_cluster_untruncated_Mbit']:.4f}), "
            f"K_reuse={cell['K_reuse_true_Mbit']:.4f} Mbit | "
            f"I_reuse={cell['I_reuse_true_Mbit']:.4f} Mbit | "
            f"alpha_true_fit={fit_n.get('alpha_true_fit', float('nan')):.4f}",
            flush=True,
        )

    write_json_with_sha256(out_path, sanitize_json(summary))
    print(f"[true_demand] Wrote {out_path} (+ .sha256)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
