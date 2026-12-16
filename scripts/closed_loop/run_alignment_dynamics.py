"""CLI runner for supply-demand alignment and training dynamics across groups and proportional scales."""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import write_json_with_sha256
from src.infosd.closed_loop.alignment import (
    ALIGNMENT_GROUPS,
    AlignmentRunConfig,
    compute_theoretical_p_star,
    default_cooldown_start_epoch,
    resolve_prefix_node_budget,
    run_alignment_experiment,
    scale_alignment_checkpoint_epochs,
    scale_prefix_ladder_checkpoint_epochs,
)
from src.infosd.closed_loop.backbone import PROPORTIONAL_LAYERS_ALIGNMENT, ProportionalConfig, canonicalize_struct_mode
from src.infosd.closed_loop.data import (
    ClosedLoopCorpus,
    init_closed_loop_distributed,
    load_holdout_sets,
    sanitize_json,
    slice_geometric_prefix_corpus,
    synthetic_slice_to_corpora,
)
from src.infosd.closed_loop.demand_fit import predict_corpus_k_reuse
from src.infosd.closed_loop.supply import (
    ALIGNMENT_MATCHED_STEPS,
    evaluate_supply_receipt,
    extract_budget_matched_c,
    require_comparable_supply_ladder,
)


def _load_json_auto(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def _cluster_counts_from_npz(npz_path: Path | None) -> np.ndarray | None:
    if npz_path is None or not npz_path.is_file():
        return None
    corp = ClosedLoopCorpus.from_npz(npz_path)
    _, counts = np.unique(corp.cluster_ids, return_counts=True)
    return counts


def compute_all_preregistered_p_star(
    demand_dir: Path,
    supply_dir: Path,
    *,
    bundle_dir: Path | None = None,
    struct_mode: str = "se3_jitter",
    allow_provisional_c: bool = False,
) -> dict[str, Any]:
    """Compute pre-registered Eq. (2) P* = K_reuse / c (and K_reuse(S | X) / c for conditioned groups).

    The mainline supply receipts of one objective form a c ladder, and the mean across its rungs is
    only meaningful if every rung plateaued, satisfies the zero-rule precondition, and was trained
    under one learning-rate rule. require_comparable_supply_ladder enforces that and refuses
    otherwise; allow_provisional_c is the explicit opt-in that proceeds on a known-unconverged or
    low-headroom c and stamps the P* receipt provisional.
    """
    k_m64: float | None = None
    k_m64_cond: float | None = None
    delta_k_cond_fallback: float | None = None
    k_m1024: float | None = None
    k_global_fit: float | None = None
    alpha_fit: float | None = None
    a_asymp_fit: float | None = None
    kappa_fit: float | None = None

    for p in sorted(demand_dir.glob("*.json")):
        if p.name.endswith(".sha256"):
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        exp = str(doc.get("experiment", ""))
        if exp == "demand_inter_cluster_power_law":
            pfit = doc.get("power_law_fit") or {}
            if pfit.get("K_global") is not None and pfit.get("alpha") is not None:
                k_global_fit = float(pfit["K_global"])
                alpha_fit = float(pfit["alpha"])
            continue
        if exp == "demand_intra_cluster_saturation":
            sfit = doc.get("saturation_fit") or {}
            if sfit.get("A_asymptotic_bits_per_cluster") is not None and sfit.get("kappa_log_saturation") is not None:
                a_asymp_fit = float(sfit["A_asymptotic_bits_per_cluster"])
                kappa_fit = float(sfit["kappa_log_saturation"])
            continue
        if exp == "demand_conditional_reduction":
            summary = doc.get("conditional_demand_summary") or {}
            mode_table = summary.get("by_mode") or {}
            if struct_mode in mode_table and mode_table[struct_mode].get("K_reuse_cond_bits") is not None:
                k_m64_cond = float(mode_table[struct_mode]["K_reuse_cond_bits"])
            elif summary.get("K_reuse_cond_bits") is not None:
                k_m64_cond = float(summary["K_reuse_cond_bits"])
            elif struct_mode in mode_table and mode_table[struct_mode].get("delta_K_cond") is not None:
                delta_k_cond_fallback = float(mode_table[struct_mode]["delta_K_cond"])
            elif summary.get("delta_K_cond") is not None:
                delta_k_cond_fallback = float(summary["delta_K_cond"])
            seq_doc = doc.get("seq_only") or {}
            if k_m64 is None and int(seq_doc.get("D_tokens", 0)) >= 15_000_000 and seq_doc.get("K_reuse") is not None:
                k_m64 = float(seq_doc["K_reuse"])
            continue
        # Direct 16M-token alignment corpus prequential receipt (never match n=1/n=64, non-seq, or deranged controls)
        d_toks = int(doc.get("D_tokens", 0))
        if d_toks >= 15_000_000 and "K_reuse" in doc:
            target_mode = str(doc.get("target_mode", "seq")).strip().lower()
            if target_mode != "seq":
                continue
            mode_3d_val = str(doc.get("mode_3d", "seq_only")).strip().lower()
            cond_mode_val = str(doc.get("condition_mode") or ("none" if mode_3d_val == "seq_only" else mode_3d_val)).strip().lower()
            stem_l = p.stem.lower()
            if "deranged" in mode_3d_val or "deranged" in cond_mode_val or "deranged" in stem_l:
                continue
            n_cl = int(doc.get("M_clusters", 0))
            s_mode = str(doc.get("struct_mode", "none"))
            if (n_cl == 64 or "m64" in stem_l) and s_mode == struct_mode and cond_mode_val == struct_mode:
                k_m64_cond = float(doc["K_reuse"])
            elif (n_cl == 64 or "m64" in stem_l) and s_mode == "none" and cond_mode_val in ("none", "seq_only"):
                k_m64 = float(doc["K_reuse"])
            elif (n_cl == 1024 or "m1024" in stem_l) and s_mode == "none" and cond_mode_val in ("none", "seq_only"):
                k_m1024 = float(doc["K_reuse"])

    c_by_obj: dict[str, list[float]] = {"ar": [], "mlm_15": [], "oa_uniform": []}
    c150_by_obj: dict[str, list[float]] = {"ar": [], "mlm_15": [], "oa_uniform": []}
    cep150_by_obj: dict[str, list[float]] = {"ar": [], "mlm_15": [], "oa_uniform": []}
    verdicts_by_obj: dict[str, list[dict[str, Any]]] = {"ar": [], "mlm_15": [], "oa_uniform": []}
    for p in sorted(supply_dir.glob("*.json")):
        if p.name.endswith(".sha256"):
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("experiment") == "supply_capacity_calibration":
            is_mainline = (
                str(doc.get("optimizer", "muon")) == "muon"
                and str(doc.get("precision", "bf16")) == "bf16"
                and abs(float(doc.get("weight_decay", 0.0))) < 1e-12
                and str(doc.get("target_head", "aa20")) == "aa20"
            )
            obj = str(doc["objective"])
            if is_mainline and obj in c_by_obj:
                verdicts_by_obj[obj].append(evaluate_supply_receipt(doc, source=p.name))
                c_by_obj[obj].append(float(doc["c_inf"]))
                mc = extract_budget_matched_c(doc)
                if mc["c_eff_150ep"] is not None:
                    c150_by_obj[obj].append(float(mc["c_eff_150ep"]))
                if mc["c_at_epoch_150"] is not None:
                    cep150_by_obj[obj].append(float(mc["c_at_epoch_150"]))

    # Closed-form Eq. (1) + Eq. (5) evaluation on actual 16M corpus cluster histograms (n_1, ..., n_M)
    if (k_m64 is None or k_m1024 is None) and all(
        v is not None for v in (k_global_fit, alpha_fit, a_asymp_fit, kappa_fit)
    ) and bundle_dir is not None:
        al_sub = bundle_dir / "supply_demand_alignment" if (bundle_dir / "supply_demand_alignment").is_dir() else bundle_dir
        if k_m64 is None:
            cnt64 = _cluster_counts_from_npz(al_sub / "train_m64_16m.npz")
            if cnt64 is not None:
                k_m64 = predict_corpus_k_reuse(
                    cnt64,
                    k_global=float(k_global_fit),  # type: ignore[arg-type]
                    a_asymp=float(a_asymp_fit),  # type: ignore[arg-type]
                    alpha=float(alpha_fit),  # type: ignore[arg-type]
                    kappa=float(kappa_fit),  # type: ignore[arg-type]
                )["K_reuse"]
        if k_m1024 is None:
            cnt1024 = _cluster_counts_from_npz(al_sub / "train_m1024_16m.npz")
            if cnt1024 is not None:
                k_m1024 = predict_corpus_k_reuse(
                    cnt1024,
                    k_global=float(k_global_fit),  # type: ignore[arg-type]
                    a_asymp=float(a_asymp_fit),  # type: ignore[arg-type]
                    alpha=float(alpha_fit),  # type: ignore[arg-type]
                    kappa=float(kappa_fit),  # type: ignore[arg-type]
                )["K_reuse"]

    if k_m64_cond is None and k_m64 is not None and delta_k_cond_fallback is not None:
        k_m64_cond = max(0.0, float(k_m64) - float(delta_k_cond_fallback))

    c_inf_mean = {
        obj: (float(sum(vals) / len(vals)) if vals else None)
        for obj, vals in c_by_obj.items()
    }
    c_150_mean = {
        obj: (float(sum(vals) / len(vals)) if vals else None)
        for obj, vals in c150_by_obj.items()
    }
    c_ep150_mean = {
        obj: (float(sum(vals) / len(vals)) if vals else None)
        for obj, vals in cep150_by_obj.items()
    }
    missing: list[str] = []
    if k_m64 is None:
        missing.append("K_reuse(M=64, 16M)")
    if k_m1024 is None:
        missing.append("K_reuse(M=1024, 16M)")
    if k_m64_cond is None:
        missing.append(f"K_reuse(M=64, 16M | {struct_mode})")
    for obj, cv in c_inf_mean.items():
        if cv is None:
            missing.append(f"c_inf({obj})")
    if missing:
        raise ValueError(
            f"Cannot pre-register P* across all 6 alignment groups; missing calibrated measurements: {missing}"
        )

    supply_status_by_obj = {
        obj: require_comparable_supply_ladder(
            verdicts_by_obj[obj],
            ladder=f"supply_c_{obj}",
            allow_provisional_c=allow_provisional_c,
        )
        for obj in c_inf_mean
    }

    eff_k_m64_cond = float(k_m64_cond)  # type: ignore[arg-type]
    delta_k_cond = max(0.0, float(k_m64) - eff_k_m64_cond)  # type: ignore[arg-type]

    groups_out: dict[str, Any] = {}
    for g_name, g_spec in ALIGNMENT_GROUPS.items():
        obj = str(g_spec["objective"])
        m_cl = int(g_spec["m_clusters"])
        use_se3 = bool(g_spec["use_se3"])
        eff_struct_mode = canonicalize_struct_mode(struct_mode) if use_se3 else "none"
        k_val = eff_k_m64_cond if use_se3 else float(k_m64 if m_cl == 64 else k_m1024)  # type: ignore[arg-type]
        c_val = float(c_inf_mean[obj])  # type: ignore[arg-type]
        c150_val = c_150_mean.get(obj)
        cep150_val = c_ep150_mean.get(obj)
        entry = compute_theoretical_p_star(
            k_reuse_bits=k_val,
            c_inf_bits_per_param=c_val,
            supply_status=supply_status_by_obj[obj],
            c_eff_150ep_bits_per_param=c150_val,
            c_at_epoch_150_bits_per_param=cep150_val,
        )
        entry["struct_mode"] = eff_struct_mode
        eta_c_inf_by_l: dict[str, float] = {}
        eta_c_150_by_l: dict[str, float | None] = {}
        for l_val in PROPORTIONAL_LAYERS_ALIGNMENT:
            p_l = float(
                ProportionalConfig(l_val, obj, struct_mode=eff_struct_mode, use_se3=(eff_struct_mode == "se3_jitter")).exact_total_params
            )
            denom = max(1e-9, float(entry["K_reuse"]))
            eta_c_inf_by_l[str(l_val)] = float(c_val * p_l / denom)
            eta_c_150_by_l[str(l_val)] = float(c150_val * p_l / denom) if c150_val is not None else None
        entry["eta_by_L"] = eta_c_inf_by_l
        entry["eta_c_inf_by_L"] = eta_c_inf_by_l
        entry["eta_c_150_by_L"] = eta_c_150_by_l
        groups_out[g_name] = entry

    return {
        "alignment_matched_steps": ALIGNMENT_MATCHED_STEPS,
        "c_inf_by_objective": c_inf_mean,
        "c_measured_quantity": (
            "c_budget_limited_lower_bound"
            if any(s["provisional"] for s in supply_status_by_obj.values())
            else "c_inf_plateau_estimate"
        ),
        "supply_status_by_objective": supply_status_by_obj,
        "c_eff_150ep_by_objective": c_150_mean,
        "c_at_epoch_150_by_objective": c_ep150_mean,
        "K_reuse_m64": k_m64,
        "K_reuse_m64_cond": eff_k_m64_cond,
        "delta_K_cond": delta_k_cond,
        "K_reuse_m1024": k_m1024,
        "struct_mode": struct_mode,
        "groups": groups_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--train-npz", type=Path, default=None)
    parser.add_argument("--homolog-npz", type=Path, default=None)
    parser.add_argument("--unseen-fold-npz", type=Path, default=None)
    parser.add_argument("--megascale-json", type=Path, default=None)
    parser.add_argument("--proteingym-json", type=Path, default=None)
    parser.add_argument("--demand-dir", type=Path, default=Path("results/demand_measurement"))
    parser.add_argument("--supply-dir", type=Path, default=Path("results/supply_measurement"))
    parser.add_argument("--p-star-json", type=Path, default=None)
    parser.add_argument("--compute-p-star-only", action="store_true")
    parser.add_argument("--overwrite-p-star", action="store_true")
    parser.add_argument(
        "--allow-provisional-c",
        action="store_true",
        help=(
            "Explicit opt-in to size P*/eta against a known-unconverged or low-headroom per-parameter "
            "capacity; stamps the P* receipt provisional. Cannot waive an unevaluable receipt, mixed "
            "LR modes, or incomparable parameter accounting."
        ),
    )
    parser.add_argument("--group", choices=list(ALIGNMENT_GROUPS.keys()), default="m64_mlm15")
    parser.add_argument("--dataset-tag", type=str, default=None, help="Custom dataset/group tag overriding --group")
    parser.add_argument("--objective", choices=["mlm_15", "ar", "oa_uniform"], default=None)
    parser.add_argument("--synthetic-dir", type=Path, default=None, help="Frozen synthetic pool directory")
    parser.add_argument("--synthetic-m", type=int, default=64)
    parser.add_argument("--fixed-n-per-cluster", type=int, default=96)
    parser.add_argument("--struct-mode", choices=["none", "discrete_3di", "se3_jitter"], default=None)
    parser.add_argument("--se3-dropout-prob", type=float, default=0.0)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--peak-lr", type=float, default=None)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--lr-table", type=Path, default=None)
    parser.add_argument("--lr-mult", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--target-tokens-per-step", type=int, default=65536)
    parser.add_argument("--micro-batch-seqs", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--total-epochs", type=int, default=150)
    parser.add_argument("--cooldown-start-epoch", type=float, default=None)
    parser.add_argument("--use-compile", action="store_true")
    parser.add_argument("--early-stop-post-emem", action="store_true")
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--prefix-index", type=int, default=None, help="1-indexed geometric prefix node k in 1..num-prefixes")
    parser.add_argument("--num-prefixes", type=int, default=10, help="Total geometric prefix nodes K for block_step_ladder")
    parser.add_argument("--prefix-min-tokens", type=int, default=4096, help="Minimum token budget u_1 for prefix k=1")
    parser.add_argument("--prefix-shuffle-seed", type=int, default=20261213, help="Deterministic PCG64 permutation seed for nested prefixes")
    parser.add_argument("--min-total-steps", type=int, default=None, help="Minimum optimizer steps floor under --auto-scale-prefix-budget (default 2400)")
    parser.add_argument("--auto-scale-prefix-budget", action="store_true", help="Auto-scale batch, LR factor, and epoch floor on small prefixes")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    args = parser.parse_args(argv)

    dev, is_dist, rank = init_closed_loop_distributed(timeout_minutes=30)
    try:
        if args.compute_p_star_only:
            if args.output_json.exists() and not bool(args.overwrite_p_star):
                raise FileExistsError(
                    f"Refusing to overwrite frozen pre-registered P* receipt {args.output_json}; "
                    f"pass --overwrite-p-star explicitly to regenerate."
                )
            p_doc = compute_all_preregistered_p_star(
                args.demand_dir,
                args.supply_dir,
                bundle_dir=args.bundle_dir,
                struct_mode=args.struct_mode or "se3_jitter",
                allow_provisional_c=bool(args.allow_provisional_c),
            )
            if rank == 0:
                write_json_with_sha256(args.output_json, sanitize_json(p_doc))
            return 0

        eff_group = str(args.dataset_tag).strip() if args.dataset_tag else str(args.group)
        ms_path = args.megascale_json
        pg_path = args.proteingym_json

        if args.synthetic_dir is not None:
            from src.infosd.synthetic_pool import SyntheticPoolStore

            store = SyntheticPoolStore(args.synthetic_dir)
            eff_mode_3d = args.struct_mode if (args.struct_mode and args.struct_mode != "none") else "seq_only"
            train_corpus, h_sets, f_sets = synthetic_slice_to_corpora(
                store,
                m_clusters=int(args.synthetic_m),
                n_per_cluster=int(args.fixed_n_per_cluster),
                mode_3d=eff_mode_3d,
            )
            if not args.dataset_tag:
                eff_group = f"syn_m{int(args.synthetic_m)}_n{int(args.fixed_n_per_cluster)}"
        else:
            m_cl = int(ALIGNMENT_GROUPS[eff_group]["m_clusters"]) if eff_group in ALIGNMENT_GROUPS else 64
            if args.bundle_dir is not None:
                bdir = args.bundle_dir
                al_sub = bdir / "supply_demand_alignment" if (bdir / "supply_demand_alignment").is_dir() else bdir
                bn_sub = bdir / "benchmarks" if (bdir / "benchmarks").is_dir() else bdir
                train_path = args.train_npz or (al_sub / f"train_m{m_cl}_16m.npz")
                if not train_path.exists():
                    train_path = al_sub / f"train_m{m_cl}.npz"
                if not train_path.exists():
                    train_path = al_sub / "train.npz"
                hom_path = args.homolog_npz or (al_sub / "holdout_H_set0.npz")
                if not hom_path.exists():
                    hom_path = al_sub / "holdout_H_1024.npz"
                if not hom_path.exists():
                    hom_path = al_sub / "unseen_homolog.npz"
                uf_path = args.unseen_fold_npz or (al_sub / "holdout_F_set0.npz")
                if not uf_path.exists():
                    uf_path = al_sub / "holdout_F_1024.npz"
                if not uf_path.exists():
                    uf_path = al_sub / "unseen_fold.npz"
                ms_path = args.megascale_json or (bn_sub / "megascale_ddg.json.gz")
                pg_path = args.proteingym_json or (bn_sub / "proteingym_substitutions.json.gz")
            else:
                train_path = args.train_npz
                hom_path = args.homolog_npz
                uf_path = args.unseen_fold_npz

            assert train_path is not None and hom_path is not None and uf_path is not None
            train_corpus = ClosedLoopCorpus.from_npz(train_path)
            h_sets = load_holdout_sets(hom_path)
            f_sets = load_holdout_sets(uf_path)

        p_star_info = None
        if args.p_star_json is not None and args.p_star_json.exists():
            p_all = json.loads(args.p_star_json.read_text(encoding="utf-8"))
            p_star_info = (p_all.get("groups") or {}).get(eff_group)

        eff_tps = int(args.target_tokens_per_step)
        eff_lr_mult = float(args.lr_mult)
        eff_total_epochs = int(args.total_epochs)
        prefix_meta: dict[str, Any] | None = None
        if args.prefix_index is not None:
            train_corpus, prefix_meta = slice_geometric_prefix_corpus(
                train_corpus,
                int(args.prefix_index),
                num_prefixes=int(args.num_prefixes),
                min_tokens=int(args.prefix_min_tokens),
                shuffle_seed=int(args.prefix_shuffle_seed),
            )
            eff_min_steps = int(args.min_total_steps) if args.min_total_steps is not None else 2400
            if args.auto_scale_prefix_budget:
                b_info = resolve_prefix_node_budget(
                    train_corpus.total_tokens,
                    base_tokens_per_step=eff_tps,
                    base_epochs=eff_total_epochs,
                    min_total_steps=eff_min_steps,
                    base_lr_mult=eff_lr_mult,
                )
                eff_tps = int(b_info["target_tokens_per_step"])
                eff_lr_mult = float(b_info["lr_mult"])
                eff_total_epochs = int(b_info["total_epochs"])
                prefix_meta = {
                    **prefix_meta,
                    "auto_scale_prefix_budget": True,
                    "target_tokens_per_step": eff_tps,
                    "lr_mult": eff_lr_mult,
                    "lr_scale_factor": float(b_info["lr_scale_factor"]),
                    "total_epochs": eff_total_epochs,
                    "min_total_steps": eff_min_steps,
                    "est_steps_per_epoch": float(b_info["est_steps_per_epoch"]),
                    "est_total_steps": int(b_info["est_total_steps"]),
                }
            else:
                prefix_meta = {
                    **prefix_meta,
                    "auto_scale_prefix_budget": False,
                    "target_tokens_per_step": eff_tps,
                    "lr_mult": eff_lr_mult,
                    "total_epochs": eff_total_epochs,
                }
            resume_default = args.output_json.parent / f"ckpt_resume_{args.output_json.stem}.pt"
            eff_ckpts = scale_prefix_ladder_checkpoint_epochs(eff_total_epochs)
        else:
            resume_default = args.output_json.parent / f"ckpt_resume_{eff_group}_L{args.n_layers}.pt"
            eff_ckpts = scale_alignment_checkpoint_epochs(eff_total_epochs)

        resume_path = args.resume_ckpt or resume_default
        eff_cd_start = (
            float(args.cooldown_start_epoch)
            if args.cooldown_start_epoch is not None
            else default_cooldown_start_epoch(eff_total_epochs)
        )
        cfg = AlignmentRunConfig(
            group_name=eff_group,
            n_layers=args.n_layers,
            objective_override=args.objective,
            precision=args.precision,
            optimizer=args.optimizer,
            peak_lr=args.peak_lr,
            muon_lr=args.muon_lr,
            lr_table_path=args.lr_table,
            lr_mult=eff_lr_mult,
            weight_decay=args.weight_decay,
            struct_mode_override=args.struct_mode,
            se3_dropout_prob=args.se3_dropout_prob,
            allow_synthetic_ca_quantization=bool(args.synthetic_dir is not None),
            target_tokens_per_step=eff_tps,
            micro_batch_seqs=args.micro_batch_seqs,
            eval_batch_size=args.eval_batch_size,
            total_epochs=eff_total_epochs,
            cooldown_start_epoch=eff_cd_start,
            checkpoint_epochs=eff_ckpts,
            skip_probes=args.skip_probes,
            use_compile=bool(args.use_compile),
            early_stop_post_emem=bool(args.early_stop_post_emem),
            prefix_ladder_meta=prefix_meta,
            seed=args.seed,
        )
        run_alignment_experiment(
            cfg,
            train_corpus=train_corpus,
            h_corpus=h_sets,
            f_corpus=f_sets,
            p_star_info=p_star_info,
            megascale_payload=_load_json_auto(ms_path),
            proteingym_payload=_load_json_auto(pg_path),
            output_json=args.output_json,
            resume_ckpt_path=resume_path,
            device=dev,
        )
    finally:
        if is_dist:
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
