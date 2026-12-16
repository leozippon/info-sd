"""CLI runner for prequential MDL demand estimation, scaling fits, and conditional demand reduction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import write_json_with_sha256
from src.infosd.closed_loop.backbone import VOCAB_AA
from src.infosd.closed_loop.data import (
    ClosedLoopCorpus,
    init_closed_loop_distributed,
    load_holdout_sets,
    sanitize_json,
)
from src.infosd.closed_loop.demand_fit import (
    compute_conditional_demand_reduction,
    evaluate_distribution_pruning,
    fit_cluster_free_power_law,
    fit_inter_cluster_power_law,
    fit_separated_cluster_power_law,
    solve_intra_cluster_saturation,
)
from src.infosd.closed_loop.prequential import (
    PrequentialConfig,
    VALID_DERANGED_MODES,
    VALID_TARGET_MODES,
    recommend_probe_layers,
    run_block_step_ladder,
    run_disjoint_mask_7pass,
    run_single_pass_online,
)


def _auto_try_holdout_sets(candidates: Sequence[Path]) -> list[ClosedLoopCorpus] | None:
    for cand in candidates:
        try:
            return load_holdout_sets(cand)
        except FileNotFoundError:
            continue
    return None


def _synthetic_slice_to_corpora(
    store: Any,
    *,
    m_clusters: int,
    n_per_cluster: int,
    mode_3d: str,
) -> tuple[ClosedLoopCorpus, list[ClosedLoopCorpus], list[ClosedLoopCorpus]]:
    """Load synthetic train slice, 3 unseen-homolog reserved sets, and 3 unseen-fold F sets."""
    d_tokens = int(m_clusters) * int(n_per_cluster) * 256
    sl = store.get_slice(D_tokens=d_tokens, M_families=int(m_clusters))
    uh_views = store.get_holdout_sets("unseen_homolog", M_families=int(m_clusters))
    uf_views = store.get_holdout_sets("unseen_fold", M_families=int(m_clusters))

    need_3d = mode_3d != "seq_only"
    ham = store.load_hamiltonian_and_track_params()[0] if need_3d else None

    def _to_corpus(view: Any) -> ClosedLoopCorpus:
        ca_list = (
            [ham.scaffolds_xyz[int(fid)] for fid in view.family_ids]
            if (need_3d and ham is not None)
            else None
        )
        s3di_list = (
            list(np.asarray(view.z1, dtype=np.uint8))
            if (need_3d and getattr(view, "z1", None) is not None)
            else None
        )
        return ClosedLoopCorpus.from_sequences(
            list(view.sequences),
            cluster_ids=[f"syn_{int(f)}" for f in view.family_ids],
            fold_ids=[f"syn_f_{int(f) // 8}" for f in view.family_ids],
            ca_coords_list=ca_list,
            struct_3di_list=s3di_list,
        )

    return _to_corpus(sl), [_to_corpus(v) for v in uh_views], [_to_corpus(v) for v in uf_views]


def _auto_find_unseen_fold_sets(anchor: Path | None) -> list[ClosedLoopCorpus] | None:
    if anchor is None:
        return None
    base = anchor if anchor.is_dir() else anchor.parent
    candidates = [
        base / "holdout_F_set0.npz",
        base.parent / "supply_demand_alignment" / "holdout_F_set0.npz",
        base.parent.parent / "supply_demand_alignment" / "holdout_F_set0.npz",
        base / "holdout_F_1024.npz",
    ]
    return _auto_try_holdout_sets(candidates)


def _load_single_corpus(
    args: argparse.Namespace,
    *,
    need_3d_any: bool = False,
) -> tuple[
    ClosedLoopCorpus | None,
    list[ClosedLoopCorpus] | None,
    list[ClosedLoopCorpus] | None,
    dict[str, Any],
]:
    """Load primary corpus, optional 1..3 reserved corpora, optional F holdout sets, and metadata."""
    meta: dict[str, Any] = {"corpus_kind": args.corpus_kind}
    res_sets: list[ClosedLoopCorpus] | None = (
        load_holdout_sets(args.reserved_path) if args.reserved_path is not None else None
    )

    if args.corpus_kind == "random":
        if args.corpus_path is not None and Path(args.corpus_path).is_file():
            corp = ClosedLoopCorpus.from_npz(args.corpus_path)
            if res_sets is None:
                p = Path(args.corpus_path)
                res_sets = _auto_try_holdout_sets(
                    [
                        p.with_name("random_natural_freq_reserved_set0.npz"),
                        p.with_name("random_natural_freq_reserved.npz"),
                    ]
                )
            return corp, res_sets, None, meta
        rng = np.random.Generator(np.random.PCG64(args.seed + 17))
        n_seqs = max(64, int(round(float(args.random_tokens) / 256.0)))
        seqs = rng.integers(0, VOCAB_AA, size=(n_seqs, 256), dtype=np.uint8)
        corp = ClosedLoopCorpus.from_sequences(
            list(seqs),
            cluster_ids=[f"rand_{i}" for i in range(n_seqs)],
            fold_ids=[f"rand_f_{i}" for i in range(n_seqs)],
        )
        if res_sets is None:
            n_res_each = max(16, min(1024, n_seqs // 4))
            res_sets = []
            for s_idx in range(3):
                r_seqs = rng.integers(0, VOCAB_AA, size=(n_res_each, 256), dtype=np.uint8)
                res_sets.append(
                    ClosedLoopCorpus.from_sequences(
                        list(r_seqs),
                        cluster_ids=[f"rand_res_{s_idx}_{i}" for i in range(n_res_each)],
                        fold_ids=[f"rand_res_f_{s_idx}_{i}" for i in range(n_res_each)],
                    )
                )
        return corp, res_sets, None, meta

    if args.corpus_kind == "synthetic":
        from src.infosd.synthetic_pool import SyntheticPoolStore

        store = SyntheticPoolStore(args.corpus_path)
        ent = store.manifest.get("ground_truth_entropies", {})
        meta.update(
            {
                "alpha": float(store.manifest.get("motif_sharing_alpha", 1.0)),
                "delta_h_global_star": ent.get("delta_h_global_star"),
                "delta_h_reuse_star": ent.get("delta_h_reuse_star"),
            }
        )
        if args.sweep_m or args.sweep_n:
            return None, res_sets, None, meta
        n_per = args.fixed_n_per_cluster or max(1, int(round(float(args.synthetic_d_tokens) / float(args.synthetic_m * 256))))
        meta["M_clusters"] = int(args.synthetic_m)
        meta["n_per_cluster"] = int(n_per)
        eff_mode = "se3_jitter" if need_3d_any else args.mode_3d
        tr_c, uh_sets, uf_sets = _synthetic_slice_to_corpora(
            store, m_clusters=int(args.synthetic_m), n_per_cluster=n_per, mode_3d=eff_mode
        )
        return tr_c, (res_sets or uh_sets), uf_sets, meta

    # natural
    f_sets: list[ClosedLoopCorpus] | None = (
        load_holdout_sets(args.unseen_fold_path)
        if getattr(args, "unseen_fold_path", None) is not None
        else _auto_find_unseen_fold_sets(args.corpus_path)
    )
    if args.corpus_path is not None and Path(args.corpus_path).is_dir():
        return None, res_sets, f_sets, meta
    corp = ClosedLoopCorpus.from_npz(args.corpus_path)
    if res_sets is None and args.corpus_path is not None:
        p = Path(args.corpus_path)
        res_sets = _auto_try_holdout_sets(
            [
                p.parent / "holdout_H_set0.npz",
                p.parent.parent / "supply_demand_alignment" / "holdout_H_set0.npz",
                p.parent / "holdout_H_1024.npz",
            ]
        )
    return corp, res_sets, f_sets, meta


def _slice_fixed_m_n(
    corpus: ClosedLoopCorpus,
    *,
    m_clusters: int | None,
    n_per_cluster: int | None,
    seed: int,
) -> ClosedLoopCorpus:
    if m_clusters is None and n_per_cluster is None:
        return corpus
    rng = np.random.Generator(np.random.PCG64(seed))
    uniq, counts = np.unique(corpus.cluster_ids, return_counts=True)
    elig = uniq[counts >= int(n_per_cluster)] if n_per_cluster is not None else uniq
    if elig.size == 0:
        elig = uniq
    order = rng.permutation(elig.size)
    sel_clusters = elig[order[: int(m_clusters)]] if m_clusters is not None else elig
    selected_idx: list[int] = []
    for cid in sel_clusters:
        rows = np.flatnonzero(corpus.cluster_ids == cid)
        if n_per_cluster is not None and rows.size > int(n_per_cluster):
            rows = rows[rng.permutation(rows.size)[: int(n_per_cluster)]]
        selected_idx.extend(rows.tolist())
    return corpus.subset(np.asarray(selected_idx, dtype=np.int64))


def _run_estimator(
    corpus: ClosedLoopCorpus,
    cfg: PrequentialConfig,
    estimator: str,
    dev: torch.device,
    *,
    reserved_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    f_holdout_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    auto_tier_layers: bool = False,
) -> dict[str, Any]:
    eff_cfg = (
        PrequentialConfig(**{**cfg.__dict__, "n_layers": recommend_probe_layers(corpus.total_tokens)})
        if auto_tier_layers
        else cfg
    )
    if estimator == "block_step_ladder":
        return run_block_step_ladder(
            corpus,
            eff_cfg,
            reserved_corpus=reserved_corpus,
            f_holdout_corpus=f_holdout_corpus,
            device=dev,
        )
    if estimator == "disjoint_mask_7pass":
        return run_disjoint_mask_7pass(
            corpus,
            eff_cfg,
            reserved_corpus=reserved_corpus,
            f_holdout_corpus=f_holdout_corpus,
            device=dev,
        )
    if estimator == "single_pass_online":
        return run_single_pass_online(
            corpus, eff_cfg, reserved_corpus=reserved_corpus, device=dev
        )
    raise ValueError(f"Unknown estimator {estimator!r}")


DEFAULT_M_VALUES: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-path", type=Path, default=None)
    parser.add_argument("--reserved-path", type=str, default=None)
    parser.add_argument("--unseen-fold-path", "--f-holdout-path", dest="unseen_fold_path", type=str, default=None)
    parser.add_argument("--corpus-kind", choices=["natural", "synthetic", "random"], default="natural")
    parser.add_argument("--random-tokens", type=int, default=2_010_000)
    parser.add_argument("--synthetic-d-tokens", type=int, default=5_000_000)
    parser.add_argument("--synthetic-m", type=int, default=64)
    parser.add_argument(
        "--estimator",
        choices=["block_step_ladder", "disjoint_mask_7pass", "single_pass_online"],
        default="disjoint_mask_7pass",
    )
    parser.add_argument(
        "--mode-3d",
        choices=["seq_only", "discrete_3di", "deranged_3di", "se3_jitter", "deranged_se3", "real_3d", "deranged_3d"],
        default="seq_only",
    )
    parser.add_argument("--target-mode", choices=list(VALID_TARGET_MODES), default="seq")
    parser.add_argument(
        "--condition-mode",
        choices=["none", "seq", "discrete_3di", "deranged_3di", "se3_jitter", "deranged_se3"],
        default=None,
    )
    parser.add_argument("--deranged-mode", choices=list(VALID_DERANGED_MODES), default="static_epoch")
    parser.add_argument("--tolerance-eps", type=float, nargs="+", default=[0.15])
    parser.add_argument("--se3-dropout-prob", type=float, default=0.0)
    parser.add_argument("--allow-synthetic-3di-fallback", action="store_true")
    parser.add_argument("--objective", default="mlm_15")
    parser.add_argument("--n-layers", type=int, default=13)
    parser.add_argument("--auto-tier-layers", action="store_true")
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--optimizer", default="muon")
    parser.add_argument("--peak-lr", type=float, default=None)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--lr-table", type=Path, default=None)
    parser.add_argument("--lr-mult", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--cooldown-fraction", type=float, default=0.50)
    parser.add_argument("--plateau-consecutive", type=int, default=3)
    parser.add_argument("--batch-tokens", type=int, default=None)
    parser.add_argument("--micro-batch-seqs", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--n-chunks", type=int, default=16)
    parser.add_argument("--n-rungs", type=int, default=8)
    parser.add_argument("--rung-epochs", type=int, default=300)
    parser.add_argument("--rung-min-steps", type=int, default=800)
    parser.add_argument("--rung-max-steps", type=int, default=30000)
    parser.add_argument("--rung-eval-every", type=int, default=200)
    parser.add_argument("--chunk-new-epochs", type=int, default=80)
    parser.add_argument("--chunk-prefix-epochs", type=int, default=40)
    parser.add_argument("--chunk-min-steps", type=int, default=400)
    parser.add_argument("--chunk-max-steps", type=int, default=10000)
    parser.add_argument("--chunk-eval-every", type=int, default=200)
    parser.add_argument("--final-replay-epochs", type=int, default=None)
    parser.add_argument("--final-replay-max-steps", type=int, default=None)
    parser.add_argument(
        "--chunk-plateau-tol",
        "--plateau-tol",
        dest="chunk_plateau_tol",
        type=float,
        default=0.0004,
    )
    parser.add_argument("--delta-cal-limit", type=float, default=0.05)
    parser.add_argument("--delta-cal-hard-cap", type=float, default=0.05)
    parser.add_argument("--cal-overfit-tol", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--sweep-m", type=int, nargs="*", default=None)
    parser.add_argument("--m-values", type=int, nargs="+", default=list(DEFAULT_M_VALUES))
    parser.add_argument("--fixed-n-per-cluster", type=int, default=64)
    parser.add_argument("--sweep-n", type=int, nargs="*", default=None)
    parser.add_argument("--fixed-m", type=int, default=64)
    parser.add_argument("--inter-fit-json", type=Path, default=None)
    parser.add_argument("--k-global-fixed", type=float, default=None)
    parser.add_argument("--alpha-fixed", type=float, default=None)
    parser.add_argument("--sweep-cluster-free", action="store_true")
    parser.add_argument("--sweep-pruned-caps", type=int, nargs="*", default=None)
    parser.add_argument("--unpruned-receipt-json", type=Path, default=None)
    parser.add_argument("--intra-fit-json", type=Path, default=None)
    parser.add_argument("--cluster-free-fit-json", type=Path, default=None)
    parser.add_argument("--conditional-contrast", action="store_true")
    parser.add_argument(
        "--condition-modes",
        nargs="*",
        default=None,
        help="Structure conditioning modes for --conditional-contrast (default: seq_only discrete_3di deranged_3di se3_jitter deranged_se3)",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    dev, is_dist, rank = init_closed_loop_distributed(timeout_minutes=30)
    try:
        need_3d_any = (
            bool(args.conditional_contrast)
            or args.mode_3d != "seq_only"
            or args.target_mode in ("struct_3di", "joint_seq_3di", "burial", "ca_dist_profile")
            or (args.condition_mode not in (None, "none", "seq"))
        )
        corpus, default_res, default_f, meta = _load_single_corpus(args, need_3d_any=need_3d_any)
        base_cfg = PrequentialConfig(
            n_layers=args.n_layers,
            objective=args.objective,
            mode_3d=args.mode_3d,
            target_mode=args.target_mode,
            condition_mode=args.condition_mode,
            deranged_mode=args.deranged_mode,
            tolerance_eps=tuple(float(e) for e in args.tolerance_eps),
            se3_dropout_prob=args.se3_dropout_prob,
            allow_synthetic_ca_quantization=bool(
                args.allow_synthetic_3di_fallback or args.corpus_kind == "synthetic"
            ),
            precision=args.precision,
            optimizer=args.optimizer,
            peak_lr=args.peak_lr,
            muon_lr=args.muon_lr,
            lr_table_path=args.lr_table,
            lr_mult=args.lr_mult,
            weight_decay=args.weight_decay,
            batch_tokens=args.batch_tokens,
            micro_batch_seqs=args.micro_batch_seqs,
            eval_batch_size=args.eval_batch_size,
            delta_cal_limit=args.delta_cal_limit,
            delta_cal_hard_cap=args.delta_cal_hard_cap,
            cal_overfit_tol=args.cal_overfit_tol,
            n_chunks=args.n_chunks,
            n_rungs=args.n_rungs,
            rung_epochs=args.rung_epochs,
            rung_min_steps=args.rung_min_steps,
            rung_max_steps=args.rung_max_steps,
            rung_eval_every=args.rung_eval_every,
            chunk_new_epochs=args.chunk_new_epochs,
            chunk_prefix_epochs=args.chunk_prefix_epochs,
            chunk_min_steps=args.chunk_min_steps,
            chunk_max_steps=args.chunk_max_steps,
            chunk_eval_every=args.chunk_eval_every,
            final_replay_epochs=args.final_replay_epochs,
            final_replay_max_steps=args.final_replay_max_steps,
            chunk_plateau_tol=args.chunk_plateau_tol,
            cooldown_fraction=args.cooldown_fraction,
            plateau_consecutive=args.plateau_consecutive,
            seed=args.seed,
            checkpoint_path=args.checkpoint_path,
        )
        created_ckpts: list[Path] = []
        if args.checkpoint_path is not None:
            created_ckpts.append(args.checkpoint_path)

        def _sub_cfg(tag: str, **overrides: Any) -> PrequentialConfig:
            d = {**base_cfg.__dict__, **overrides}
            if args.checkpoint_path is not None:
                sub_p = args.checkpoint_path.with_name(f"{args.checkpoint_path.stem}_{tag}{args.checkpoint_path.suffix}")
                d["checkpoint_path"] = sub_p
                created_ckpts.append(sub_p)
            return PrequentialConfig(**d)

        m_sweep_list: list[int] | None = None
        if args.sweep_m is not None:
            m_sweep_list = list(args.sweep_m) if len(args.sweep_m) > 0 else list(args.m_values)
        elif any(tok == "--m-values" or tok.startswith("--m-values=") for tok in raw_argv):
            m_sweep_list = list(args.m_values)

        payload: dict[str, Any]
        if args.conditional_contrast:
            assert corpus is not None
            modes = list(
                args.condition_modes
                if args.condition_modes
                else ["seq_only", "discrete_3di", "deranged_3di", "se3_jitter", "deranged_se3"]
            )
            mode_results: dict[str, dict[str, Any]] = {}
            for m_key in modes:
                mode_results[m_key] = _run_estimator(
                    corpus,
                    _sub_cfg(f"cond_{m_key}", mode_3d=m_key, condition_mode=None),
                    args.estimator,
                    dev,
                    reserved_corpus=default_res,
                    f_holdout_corpus=default_f,
                    auto_tier_layers=bool(args.auto_tier_layers),
                )

            k_seq = float(mode_results["seq_only"]["K_reuse"]) if "seq_only" in mode_results else 0.0
            by_mode: dict[str, dict[str, Any]] = {}
            for real_key, der_key in (("discrete_3di", "deranged_3di"), ("se3_jitter", "deranged_se3"), ("real_3d", "deranged_3d")):
                if real_key in mode_results:
                    k_real = float(mode_results[real_key]["K_reuse"])
                    k_der = float(mode_results[der_key]["K_reuse"]) if der_key in mode_results else None
                    entry = compute_conditional_demand_reduction(k_seq, k_real, k_der)
                    d_cal = mode_results[real_key].get("delta_cal_final")
                    entry["L_D"] = float(mode_results[real_key]["L_D"])
                    entry["delta_cal_final"] = float(d_cal) if d_cal is not None else None
                    entry["delta_cal_stable"] = bool(d_cal is None or float(d_cal) <= 0.05)
                    by_mode[real_key] = entry

            rec_mode = None
            if by_mode:
                stable_cands = [k for k, v in by_mode.items() if v["delta_cal_stable"]]
                pool_cands = stable_cands if stable_cands else list(by_mode.keys())
                rec_mode = max(pool_cands, key=lambda k: float(by_mode[k]["delta_K_cond"]))

            primary_cond = (
                by_mode[rec_mode] if rec_mode is not None else compute_conditional_demand_reduction(k_seq, k_seq, None)
            )
            conditional_summary = {**primary_cond, "by_mode": by_mode, "recommended_struct_mode": rec_mode}
            payload = {
                "experiment": "demand_conditional_reduction",
                **meta,
                **mode_results,
                "conditional_demand_summary": conditional_summary,
            }
        elif args.sweep_cluster_free:
            assert args.corpus_path is not None and Path(args.corpus_path).is_dir()
            cf_dir = Path(args.corpus_path)
            rung_files = sorted(cf_dir.glob("train_D*.npz"), key=lambda p: p.stat().st_size)
            if not rung_files:
                raise FileNotFoundError(f"No train_D*.npz files found under {cf_dir}")
            res_cf = default_res or _auto_try_holdout_sets([cf_dir / "reserved_set0.npz", cf_dir / "reserved.npz"])
            runs_cf: list[dict[str, Any]] = []
            for rf in rung_files:
                sub = ClosedLoopCorpus.from_npz(rf)
                r = _run_estimator(
                    sub,
                    _sub_cfg(rf.stem),
                    args.estimator,
                    dev,
                    reserved_corpus=res_cf,
                    f_holdout_corpus=default_f,
                    auto_tier_layers=bool(args.auto_tier_layers),
                )
                r["rung_label"] = rf.stem.replace("train_", "")
                runs_cf.append(r)
            runs_cf.sort(key=lambda r: int(r["D_tokens"]))
            cf_fit = (
                fit_cluster_free_power_law(
                    [int(r["D_tokens"]) for r in runs_cf],
                    [float(r["K_reuse"]) for r in runs_cf],
                )
                if len(runs_cf) >= 3
                else None
            )
            payload = {
                "experiment": "demand_cluster_free_power_law",
                **meta,
                "runs": runs_cf,
                "cluster_free_fit": cf_fit,
            }
        elif args.sweep_pruned_caps is not None:
            assert args.corpus_path is not None and Path(args.corpus_path).is_dir()
            dp_dir = Path(args.corpus_path)
            caps = list(args.sweep_pruned_caps) if len(args.sweep_pruned_caps) > 0 else [16, 32, 64]
            counts_doc = (
                json.loads((dp_dir / "pruning_cluster_counts.json").read_text(encoding="utf-8"))
                if (dp_dir / "pruning_cluster_counts.json").is_file()
                else {}
            )
            # Evaluate BOTH pruned and matched-unpruned controls on the EXACT same external full-distribution holdouts
            ext_res_dp = default_res or _auto_try_holdout_sets(
                [
                    dp_dir.parent / "cath25m_full" / "reserved_25m_set0.npz",
                    dp_dir.parent / "cath25m_full" / "reserved_25m.npz",
                    dp_dir / "reserved_full_set0.npz",
                ]
            )
            runs_dp: list[dict[str, Any]] = []
            runs_unpruned_matched: list[dict[str, Any]] = []
            matched_by_cap: dict[int, dict[str, Any]] = {}
            for cap in caps:
                cap_i = int(cap)
                sub = ClosedLoopCorpus.from_npz(dp_dir / f"train_pruned_ncap{cap_i}.npz")
                res_dp = ext_res_dp or _auto_try_holdout_sets(
                    [dp_dir / f"reserved_pruned_ncap{cap_i}_set0.npz", dp_dir / f"reserved_pruned_ncap{cap_i}.npz"]
                )
                r = _run_estimator(
                    sub,
                    _sub_cfg(f"pruned_ncap{cap_i}"),
                    args.estimator,
                    dev,
                    reserved_corpus=res_dp,
                    f_holdout_corpus=default_f,
                    auto_tier_layers=bool(args.auto_tier_layers),
                )
                r["n_cap"] = cap_i
                r["subset_kind"] = "pruned"
                r["external_full_distribution_holdout"] = bool(ext_res_dp is not None)
                _, c_cnts = np.unique(sub.cluster_ids, return_counts=True)
                r["cluster_counts_summary"] = {
                    "n_clusters": int(c_cnts.size),
                    "max_cluster_size": int(c_cnts.max()) if c_cnts.size else 0,
                }

                matched_npz = dp_dir / f"train_unpruned_matched_ncap{cap_i}.npz"
                if matched_npz.is_file():
                    sub_u = ClosedLoopCorpus.from_npz(matched_npz)
                    r_u = _run_estimator(
                        sub_u,
                        _sub_cfg(f"unpruned_matched_ncap{cap_i}"),
                        args.estimator,
                        dev,
                        reserved_corpus=res_dp,
                        f_holdout_corpus=default_f,
                        auto_tier_layers=bool(args.auto_tier_layers),
                    )
                    r_u["n_cap"] = cap_i
                    r_u["subset_kind"] = "unpruned_matched"
                    r_u["external_full_distribution_holdout"] = bool(ext_res_dp is not None)
                    _, cu_cnts = np.unique(sub_u.cluster_ids, return_counts=True)
                    r_u["cluster_counts_summary"] = {
                        "n_clusters": int(cu_cnts.size),
                        "max_cluster_size": int(cu_cnts.max()) if cu_cnts.size else 0,
                    }
                    r["unpruned_matched_control"] = {
                        "D_tokens": int(r_u["D_tokens"]),
                        "K_reuse": float(r_u["K_reuse"]),
                        "K_reuse_se_3set": float(r_u.get("K_reuse_se_3set", 0.0)),
                        "L_D": float(r_u["L_D"]),
                        "L_D_cal": r_u.get("L_D_cal"),
                        "L_F_cal": r_u.get("L_F_cal"),
                        "K_global": r_u.get("K_global"),
                        "K_cluster": r_u.get("K_cluster"),
                    }
                    runs_unpruned_matched.append(r_u)
                    matched_by_cap[cap_i] = r_u
                runs_dp.append(r)

            pruning_eval: list[dict[str, Any]] = []
            u_doc = (
                json.loads(Path(args.unpruned_receipt_json).read_text(encoding="utf-8"))
                if (args.unpruned_receipt_json is not None and Path(args.unpruned_receipt_json).is_file())
                else None
            )
            if (
                args.inter_fit_json is not None
                and args.intra_fit_json is not None
                and args.cluster_free_fit_json is not None
                and Path(args.inter_fit_json).is_file()
                and Path(args.intra_fit_json).is_file()
                and Path(args.cluster_free_fit_json).is_file()
            ):
                inter_d = json.loads(Path(args.inter_fit_json).read_text(encoding="utf-8"))
                intra_d = json.loads(Path(args.intra_fit_json).read_text(encoding="utf-8"))
                cf_d = json.loads(Path(args.cluster_free_fit_json).read_text(encoding="utf-8"))
                pfit = inter_d.get("power_law_fit") or inter_d
                sfit = intra_d.get("saturation_fit") or intra_d
                cfit = cf_d.get("cluster_free_fit") or cf_d
                cl_params = {
                    "K_global": float(pfit["K_global"]),
                    "alpha": float(pfit["alpha"]),
                    "A_asymptotic_bits_per_cluster": float(sfit["A_asymptotic_bits_per_cluster"]),
                    "kappa_log_saturation": float(sfit["kappa_log_saturation"]),
                }
                for r in runs_dp:
                    cap_i = int(r["n_cap"])
                    cap_k = str(cap_i)
                    cap_counts_map = ((counts_doc.get("caps") or {}).get(cap_k) or {}).get("cluster_counts")
                    if cap_counts_map:
                        cnt_list = list(cap_counts_map.values())
                    else:
                        sub_tmp = ClosedLoopCorpus.from_npz(dp_dir / f"train_pruned_ncap{cap_i}.npz")
                        _, c_cnts = np.unique(sub_tmp.cluster_ids, return_counts=True)
                        cnt_list = c_cnts.tolist()
                    r_um = matched_by_cap.get(cap_i)
                    ev_p = evaluate_distribution_pruning(
                        cnt_list,
                        float(r["D_tokens"]),
                        float(r["K_reuse"]),
                        cluster_fit_params=cl_params,
                        cluster_free_fit_params=cfit,
                        unpruned_d_tokens=float(u_doc["D_tokens"]) if u_doc is not None else None,
                        unpruned_k_reuse_bits=float(u_doc["K_reuse"]) if u_doc is not None else None,
                        unpruned_matched_d_tokens=float(r_um["D_tokens"]) if r_um is not None else None,
                        unpruned_matched_k_reuse_bits=float(r_um["K_reuse"]) if r_um is not None else None,
                    )
                    ev_p["n_cap"] = cap_i
                    pruning_eval.append(ev_p)
            payload = {
                "experiment": "demand_distribution_pruning",
                **meta,
                "external_full_distribution_holdout": bool(ext_res_dp is not None),
                "runs": runs_dp,
                "runs_unpruned_matched": runs_unpruned_matched,
                "pruning_evaluation": pruning_eval,
            }
        elif m_sweep_list:
            runs_m: list[dict[str, Any]] = []
            syn_store = None
            if args.corpus_kind == "synthetic":
                from src.infosd.synthetic_pool import SyntheticPoolStore

                syn_store = SyntheticPoolStore(args.corpus_path)

            for m_val in m_sweep_list:
                res_c = default_res
                f_c = default_f
                if args.corpus_kind == "synthetic":
                    assert syn_store is not None
                    sub, res_c, f_c = _synthetic_slice_to_corpora(
                        syn_store,
                        m_clusters=int(m_val),
                        n_per_cluster=int(args.fixed_n_per_cluster),
                        mode_3d=("se3_jitter" if need_3d_any else args.mode_3d),
                    )
                elif args.corpus_kind == "natural" and args.corpus_path is not None and Path(args.corpus_path).is_dir():
                    cdir = Path(args.corpus_path)
                    m_npz = cdir / f"train_M{int(m_val)}.npz"
                    sub = ClosedLoopCorpus.from_npz(m_npz)
                    if res_c is None:
                        res_c = _auto_try_holdout_sets(
                            [cdir / f"reserved_M{int(m_val)}_set0.npz", cdir / f"reserved_M{int(m_val)}.npz"]
                        )
                else:
                    assert corpus is not None
                    sub = _slice_fixed_m_n(
                        corpus,
                        m_clusters=int(m_val),
                        n_per_cluster=args.fixed_n_per_cluster,
                        seed=args.seed + 1000 + int(m_val),
                    )
                r = _run_estimator(
                    sub,
                    _sub_cfg(f"M{int(m_val)}"),
                    args.estimator,
                    dev,
                    reserved_corpus=res_c,
                    f_holdout_corpus=f_c,
                    auto_tier_layers=bool(args.auto_tier_layers),
                )
                r["M_clusters"] = int(m_val)
                r["n_per_cluster"] = int(args.fixed_n_per_cluster)
                runs_m.append(r)
            ms_all_r = [int(r["M_clusters"]) for r in runs_m]
            has_hi_win = sum(1 for m in ms_all_r if 64 <= m <= 512) >= 3
            f_min = 64 if has_hi_win else 1
            f_max = 512 if has_hi_win else 64
            extrap_targets = (1024, 2048, 4096) if has_hi_win else (128, 256, 512, 1024)
            fit_m = (
                fit_inter_cluster_power_law(
                    ms_all_r,
                    [r["K_reuse"] for r in runs_m],
                    fit_min_m=f_min,
                    fit_max_m=f_max,
                    extrapolate_m=extrap_targets,
                )
                if sum(1 for m in ms_all_r if f_min <= m <= f_max) >= 3
                else None
            )
            fit_cl = (
                fit_separated_cluster_power_law(
                    ms_all_r,
                    [r["K_cluster"] for r in runs_m],
                    fit_min_m=f_min,
                    fit_max_m=f_max,
                    extrapolate_m=extrap_targets,
                )
                if sum(1 for m in ms_all_r if f_min <= m <= f_max) >= 2
                and all(r.get("K_cluster") is not None for r in runs_m)
                else None
            )
            fit_cl_r001 = (
                fit_separated_cluster_power_law(
                    ms_all_r,
                    [r["K_cluster_res001"] for r in runs_m],
                    fit_min_m=f_min,
                    fit_max_m=f_max,
                    extrapolate_m=extrap_targets,
                )
                if sum(1 for m in ms_all_r if f_min <= m <= f_max) >= 2
                and all(r.get("K_cluster_res001") is not None for r in runs_m)
                else None
            )
            payload = {
                "experiment": "demand_inter_cluster_power_law",
                **meta,
                "runs": runs_m,
                "power_law_fit": fit_m,
                "cluster_power_law_fit": fit_cl,
                "cluster_power_law_fit_res001": fit_cl_r001,
            }
        elif args.sweep_n:
            runs_n: list[dict[str, Any]] = []
            syn_store = None
            if args.corpus_kind == "synthetic":
                from src.infosd.synthetic_pool import SyntheticPoolStore

                syn_store = SyntheticPoolStore(args.corpus_path)

            for n_val in args.sweep_n:
                res_c = default_res
                f_c = default_f
                if args.corpus_kind == "synthetic":
                    assert syn_store is not None
                    sub, res_c, f_c = _synthetic_slice_to_corpora(
                        syn_store,
                        m_clusters=int(args.fixed_m),
                        n_per_cluster=int(n_val),
                        mode_3d=("se3_jitter" if need_3d_any else args.mode_3d),
                    )
                elif args.corpus_kind == "natural" and args.corpus_path is not None and Path(args.corpus_path).is_dir():
                    cdir = Path(args.corpus_path)
                    n_npz = cdir / f"train_n{int(n_val)}.npz"
                    sub = ClosedLoopCorpus.from_npz(n_npz)
                    if res_c is None:
                        res_c = _auto_try_holdout_sets(
                            [
                                cdir / "holdout_H_set0.npz",
                                cdir / f"reserved_M{int(args.fixed_m)}_set0.npz",
                                cdir.parent / "inter_cluster_n64" / f"reserved_M{int(args.fixed_m)}_set0.npz",
                                cdir.parent.parent / "supply_demand_alignment" / "holdout_H_set0.npz",
                                cdir / "holdout_H_1024.npz",
                                cdir / f"reserved_M{int(args.fixed_m)}.npz",
                            ]
                        )
                else:
                    assert corpus is not None
                    sub = _slice_fixed_m_n(
                        corpus,
                        m_clusters=int(args.fixed_m),
                        n_per_cluster=int(n_val),
                        seed=args.seed + 2000 + int(n_val),
                    )
                r = _run_estimator(
                    sub,
                    _sub_cfg(f"n{int(n_val)}"),
                    args.estimator,
                    dev,
                    reserved_corpus=res_c,
                    f_holdout_corpus=f_c,
                    auto_tier_layers=bool(args.auto_tier_layers),
                )
                r["M_clusters"] = int(args.fixed_m)
                r["n_per_cluster"] = int(n_val)
                runs_n.append(r)

            k_g_val: float | None = float(args.k_global_fixed) if args.k_global_fixed is not None else None
            al_val: float | None = float(args.alpha_fixed) if args.alpha_fixed is not None else None
            if args.inter_fit_json is not None:
                inter_doc = json.loads(Path(args.inter_fit_json).read_text(encoding="utf-8"))
                pfit = inter_doc.get("power_law_fit") or inter_doc
                if k_g_val is None and pfit.get("K_global") is not None:
                    k_g_val = float(pfit["K_global"])
                if al_val is None and pfit.get("alpha") is not None:
                    al_val = float(pfit["alpha"])
            if k_g_val is None or al_val is None:
                raise ValueError(
                    "Intra-cluster saturation (--sweep-n) requires calibrated (K_global, alpha) via "
                    "--inter-fit-json or explicit --k-global-fixed and --alpha-fixed; refusing silent defaults."
                )
            k_cl_direct = (
                [float(r["K_cluster"]) for r in runs_n]
                if all(r.get("K_cluster") is not None for r in runs_n)
                else None
            )
            sat_fit = solve_intra_cluster_saturation(
                [r["n_per_cluster"] for r in runs_n],
                [r["K_reuse"] for r in runs_n],
                fixed_m=int(args.fixed_m),
                k_global=k_g_val,
                alpha=al_val,
                k_cluster_direct_bits=k_cl_direct,
            )
            payload = {
                "experiment": "demand_intra_cluster_saturation",
                **meta,
                "runs": runs_n,
                "saturation_fit": sat_fit,
            }
        else:
            assert corpus is not None
            res = _run_estimator(
                corpus,
                base_cfg,
                args.estimator,
                dev,
                reserved_corpus=default_res,
                f_holdout_corpus=default_f,
                auto_tier_layers=bool(args.auto_tier_layers),
            )
            payload = {**meta, **res}

        if rank == 0:
            write_json_with_sha256(args.output_json, sanitize_json(payload))
            for ck_p in created_ckpts:
                if ck_p.exists():
                    ck_p.unlink()
        if is_dist:
            dist.barrier()
    finally:
        if is_dist:
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
