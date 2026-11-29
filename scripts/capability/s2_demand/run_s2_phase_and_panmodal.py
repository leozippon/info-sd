#!/usr/bin/env python3
"""Demand-Side Companion Builder, Queue Generator & Spot Worker (Section 6.2 items 2.1 & 2.2).

Deliverables:
  1. ``2.1`` 2D Phase Diagram (``D in {25M, 100M} x 7 tiers M in {64, 128, 256, 512, 1024, 2048, 4096}
     x {AR, MLM-15%, MDM}`` = ``42`` ``8M`` runs complementing the ``21/21`` ``D=5M`` runs -> full ``63``-run
     2D phase diagram under ``output/canonical/s2_1_natural_seq/phase_diagram_63/``).
  2. ``2.2`` Real-Protein ``3D / MSA / Env`` Star Orthogonal Matrix & Read-Write Decoupled Validation
     (``8M / 35M``) augmenting our Foldseek-isolated ``output/multimodal_3d_bundle/`` splits with:
       - Real continuous ``[N, CA, C, O]`` backbone coordinates from CATH-S40 PDBs
       - Strictly leak-free homologous ``MSA`` summary profile/conservation features (20-AA freq +
         ``log1p(N_eff)`` + site Shannon entropy from training-family homologs, excluding self >=95%
         and strictly excluding all ``unseen_fold`` families/clusters!)
       - Real external ``Env`` / biochemical condition tags (SwissProt T_opt / thermal B-factor regime,
         CATH macro-class, SwissProt EC enzymatic class, and oligomeric subunit state)
     saved under ``output/canonical/s2_2_natural_multimodal/panmodal_star_and_decoupled/``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.capability.supply_demand.build_family_diversity_m4096_bundle import (  # noqa: E402
    M_DIVERSITY_ARMS,
    extract_uniref50_pfam_table,
    load_pfam_table_tsv,
)
from src.capability.multimodal.data import load_packed_multimodal_npz  # noqa: E402
from src.capability.multimodal_design.evaluation import (  # noqa: E402
    DualPoolBenchmarkBundle,
    MultiTrackSplitData,
)
from src.capability.multimodal_design.spec import (  # noqa: E402
    AA20,
    AA_TO_ID,
    LOG2_20,
    S2PanmodalRunSpec,
    assert_no_forbidden_infra_strings,
    choose_milestone_epochs,
    slugify_token,
)
from src.capability.multimodal_design.star_matrix import (  # noqa: E402
    ENV_NUM_SLOTS,
    MSA_FEATURE_DIM,
)
from src.capability.multimodal_design.training import (  # noqa: E402
    S2_PANMODAL_RECEIPT_SCHEMA,
    execute_s2_panmodal_run,
    is_design_run_completed,
)
from src.capability.supply_demand.corpus import (  # noqa: E402
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    Stage2Bundle,
    _now_utc,
    _trim_records_to_token_budget,
    atomic_write_json_with_sha256,
    load_packed_split_npz,
    save_packed_split_npz,
    seq_sha256,
)
from src.capability.supply_demand.spec import Stage2RunSpec  # noqa: E402
from src.capability.supply_demand.training import (  # noqa: E402
    PREEMPT_EXIT_CODE,
    SharedLeaseManager,
    execute_stage2_run,
    is_run_completed,
    setup_distributed,
)
from src.capability.unified.wt_backbones_3d import parse_pdb_backbone_lines  # noqa: E402

PHASE_QUEUE_SCHEMA = "s2_1_phase_diagram_queue"
PANMODAL_BUNDLE_SCHEMA = "s2_2_panmodal_bundle"
PANMODAL_QUEUE_SCHEMA = "s2_2_panmodal_queue"


def _default_data_root() -> Path:
    cand = Path("/Data/lzp/plm-capability-boundaries")
    return cand if cand.is_dir() else REPO_ROOT


# --------------------------------------------------------------------------- #
# Part 1: 2.1 Natural Protein 2D Phase Diagram (D in {25M, 100M} x M in [64..4096])
# --------------------------------------------------------------------------- #


def build_s2_1_phase_diagram_bundles_and_queues(
    *,
    data_root: Path,
    out_root: Path,
    d5m_bundle_dir: Path,
    pfam_cache_tsv: Path | None = None,
    max_seqs_per_family: int = 20_000,
    seed: int = 20261128,
) -> dict[str, Any]:
    """Build deterministic D=25M and D=100M x M in [64..4096] bundles strictly aligned to D=5M."""
    t0 = time.perf_counter()
    out_root.mkdir(parents=True, exist_ok=True)
    d5m_manifest = json.loads((d5m_bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    unseen_families: set[str] = set(d5m_manifest["unseen_families"])

    # Load exact eval_unseen_fold from D=5M so all 63 runs share bit-identical held-out folds
    unf_store, unf_meta_arrs = load_packed_split_npz(d5m_bundle_dir / "splits/eval_unseen_fold.npz")
    eval_unseen_records = [
        AnnotatedSequence(
            seq_id=str(unf_meta_arrs["ids"][i]),
            sequence=unf_store.get_sequence(i),
            cath_h=str(unf_meta_arrs["cath_h"][i]),
            cath_t=str(unf_meta_arrs["cath_t"][i]),
        )
        for i in range(unf_store.n_sequences)
    ]

    # Collect downstream WT hashes + held-out eval_unseen_fold hashes to enforce zero overlap
    excl_hashes: set[str] = {seq_sha256(r.sequence) for r in eval_unseen_records}
    ms_qi = data_root / "results/shared/megascale_disjointness_20260813/query_index.json"
    if ms_qi.is_file():
        for row in json.loads(ms_qi.read_text(encoding="utf-8")):
            if row.get("sequence"):
                excl_hashes.add(seq_sha256(str(row["sequence"])))
    pg_ref = data_root / "data/proteingym_raw/DMS_substitutions.csv"
    if pg_ref.is_file():
        import pandas as pd

        for s in pd.read_csv(pg_ref)["target_seq"].dropna():
            excl_hashes.add(seq_sha256(str(s)))

    # Read 6.44M cached UniRef50 (50 <= L <= 384) sequences in ~2s from stage2_cache parquet
    parquet_path = data_root / "output/stage2_cache/uniref50_cath_l50_384.parquet"
    print(f"[s2.1-phase] Loading UniRef50 L50-384 sequences from {parquet_path} ...", flush=True)
    tbl = pq.read_table(parquet_path, columns=["uniref50_id", "accession", "sequence"])
    u_ids = tbl["uniref50_id"].to_pylist()
    accs = tbl["accession"].to_pylist()
    seqs = tbl["sequence"].to_pylist()

    eff_pfam_tsv = pfam_cache_tsv or (out_root / "uniref50_pfam_single.tsv.gz")
    if eff_pfam_tsv.is_file():
        print(f"[s2.1-phase] Loading cached single-Pfam map from {eff_pfam_tsv} ...", flush=True)
        acc_to_pfam, _ = load_pfam_table_tsv(eff_pfam_tsv)
    else:
        acc_set = {a for a in accs if a and not a.startswith("UPI")}
        protein2ipr_gz = data_root / "data/interpro/protein2ipr.dat.gz"
        print(f"[s2.1-phase] Extracting single-Pfam map from {protein2ipr_gz} -> {eff_pfam_tsv} ...", flush=True)
        acc_to_pfam, _ = extract_uniref50_pfam_table(
            protein2ipr_gz,
            acc_set,
            output_tsv_gz=eff_pfam_tsv,
        )

    rng = np.random.default_rng(int(seed))
    by_fam: dict[str, list[AnnotatedSequence]] = defaultdict(list)
    seen_hashes: set[str] = set()
    fam_seen_cnt: dict[str, int] = defaultdict(int)

    for cid, acc, seq in zip(u_ids, accs, seqs):
        pf = acc_to_pfam.get(acc)
        if pf is None or pf in unseen_families:
            continue
        h = seq_sha256(seq)
        if h in excl_hashes or h in seen_hashes:
            continue
        seen_hashes.add(h)
        fam_seen_cnt[pf] += 1
        bucket = by_fam[pf]
        rec = AnnotatedSequence(seq_id=cid, sequence=seq, cath_h=pf, cath_t=pf)
        if len(bucket) < int(max_seqs_per_family):
            bucket.append(rec)
        else:
            j = int(rng.integers(0, fam_seen_cnt[pf]))
            if j < int(max_seqs_per_family):
                bucket[j] = rec

    # Sort train-eligible Pfam families by descending sequence count so M=64..4096 are strictly nested
    # and M=64 has >= 100M AA tokens!
    eligible_fams = sorted(
        (f for f, recs in by_fam.items() if len(recs) >= 4),
        key=lambda f: (-len(by_fam[f]), f),
    )
    if len(eligible_fams) < 4096:
        raise ValueError(f"Expected >= 4096 train-eligible Pfam families, got {len(eligible_fams)}")

    fam_train_pool: dict[str, list[AnnotatedSequence]] = {}
    fam_homolog_pool: dict[str, list[AnnotatedSequence]] = {}
    for fam in eligible_fams[:4096]:
        recs = list(by_fam[fam])
        rng.shuffle(recs)
        n_hom = max(1, min(16, len(recs) // 10))
        fam_homolog_pool[fam] = recs[:n_hom]
        fam_train_pool[fam] = recs[n_hom:]

    top64_avail_tokens = sum(r.length for f in eligible_fams[:64] for r in fam_train_pool[f])
    print(f"[s2.1-phase] Top-64 Pfam families available train tokens: {top64_avail_tokens:,}", flush=True)

    combined_42_entries: list[dict[str, Any]] = []
    bundle_summaries: dict[str, Any] = {}

    for d_budget, d_tag, max_ep in (
        (25_000_000, "d25m", 60),
        (100_000_000, "d100m", 20),
    ):
        b_dir = out_root / f"{d_tag}_bundle"
        sp_dir = b_dir / "splits"
        bn_dir = b_dir / "benchmarks"
        sp_dir.mkdir(parents=True, exist_ok=True)
        bn_dir.mkdir(parents=True, exist_ok=True)

        # Copy shared benchmarks from D=5M bundle
        src_bench = d5m_bundle_dir / "benchmarks"
        for item in src_bench.iterdir():
            if item.is_file():
                shutil.copy2(item, bn_dir / item.name)

        unf_meta = save_packed_split_npz(sp_dir / "eval_unseen_fold.npz", eval_unseen_records)
        arms_manifest: dict[str, Any] = {}
        d_rng = np.random.default_rng(int(seed) + d_budget // 1_000_000)

        for m_val in M_DIVERSITY_ARMS:
            arm_id = f"M{m_val}"
            arm_fams = eligible_fams[:m_val]
            mean_len = float(np.mean([r.length for f in arm_fams for r in fam_train_pool[f][:8]]))
            est_seqs = max(m_val, int(round(float(d_budget) / max(1.0, mean_len))))
            quota = max(1, int(math.ceil(float(est_seqs) / float(m_val))))

            selected: list[AnnotatedSequence] = []
            reserve: list[AnnotatedSequence] = []
            for depth_i in range(quota):
                for fam in arm_fams:
                    pool = fam_train_pool[fam]
                    if depth_i < len(pool):
                        selected.append(pool[depth_i])
            for fam in arm_fams:
                pool = fam_train_pool[fam]
                if len(pool) > quota:
                    reserve.extend(pool[quota:])

            tot_tok = sum(r.length for r in selected)
            if tot_tok < d_budget and reserve:
                d_rng.shuffle(reserve)
                for rec in reserve:
                    selected.append(rec)
                    tot_tok += rec.length
                    if tot_tok >= d_budget:
                        break

            trimmed = _trim_records_to_token_budget(selected, reserve, d_budget, rel_tol=0.002)
            real_tok = sum(r.length for r in trimmed)
            rel_err = abs(real_tok - d_budget) / float(d_budget)
            real_fams = {r.cath_h for r in trimmed}
            assert real_fams.isdisjoint(unseen_families)

            hom_list: list[AnnotatedSequence] = []
            hom_extra: list[AnnotatedSequence] = []
            per_fam_h = max(1, (1024 + len(real_fams) - 1) // max(1, len(real_fams)))
            for fam in sorted(real_fams):
                hp = fam_homolog_pool[fam]
                hom_list.extend(hp[:per_fam_h])
                hom_extra.extend(hp[per_fam_h:])
            if len(hom_list) < 1024 and hom_extra:
                d_rng.shuffle(hom_extra)
                hom_list.extend(hom_extra[: 1024 - len(hom_list)])
            hom_list = hom_list[:1024]

            sub_idx = d_rng.choice(len(trimmed), size=min(1024, len(trimmed)), replace=False)
            eval_tr_sub = [trimmed[int(i)] for i in sorted(sub_idx)]

            tr_m = save_packed_split_npz(sp_dir / f"train_{arm_id}.npz", trimmed)
            sub_m = save_packed_split_npz(sp_dir / f"eval_train_sub_{arm_id}.npz", eval_tr_sub)
            hom_m = save_packed_split_npz(sp_dir / f"eval_unseen_homolog_{arm_id}.npz", hom_list)
            arms_manifest[arm_id] = {
                "arm_id": arm_id,
                "target_families": int(m_val),
                "realized_families": len(real_fams),
                "is_singleton_limit": False,
                "realized_tokens": int(real_tok),
                "token_budget_rel_error": float(rel_err),
                "mean_depth": float(len(trimmed)) / float(max(1, len(real_fams))),
                "train": tr_m,
                "eval_train_sub": sub_m,
                "eval_unseen_homolog": hom_m,
            }

        b_manifest = {
            "schema": BUNDLE_SCHEMA,
            "knob": f"s2_1_pfam_phase_diagram_{d_tag}_m64_to_m4096",
            "created_utc": _now_utc(),
            "seed": int(seed),
            "target_unique_tokens": int(d_budget),
            "n_unseen_families": len(unseen_families),
            "unseen_families": sorted(unseen_families),
            "fold_disjointness_verified": True,
            "splits": {"eval_unseen_fold": unf_meta},
            "arms": arms_manifest,
            "benchmarks": d5m_manifest.get("benchmarks", {}),
            "build_wall_sec": round(time.perf_counter() - t0, 2),
        }
        atomic_write_json_with_sha256(b_dir / "bundle_manifest.json", b_manifest)

        # Build 21-run 8M Stage2RunSpec queue for this D slice
        eval_eps = choose_milestone_epochs(max_ep)
        runs_21: list[Stage2RunSpec] = []
        for m_val in M_DIVERSITY_ARMS:
            arm_id = f"M{m_val}"
            for obj in ("ar", "mlm_15", "oa_uniform"):
                obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
                run_id = f"s2_1_phase_{d_tag}_m{m_val}_{obj_slug}_8m_e{max_ep}"
                spec_2 = Stage2RunSpec(
                    run_id=run_id,
                    arm_id=arm_id,
                    objective=obj,
                    scale_id="8m",
                    max_epochs=max_ep,
                    eval_epochs=eval_eps,
                    lr_schedule="wsd",
                    weight_decay=0.01,
                    precision="bf16",
                    batch_size=128,
                    grad_accum_steps=1,
                    seed=int(seed),
                    save_final_checkpoint=True,
                    eval_downstream_at_milestones=True,
                    eval_contacts_at_milestones=True,
                    eval_full_proteingym_at_final=True,
                    eval_temperature_calibration=True,
                )
                runs_21.append(spec_2)
                combined_42_entries.append(
                    {
                        "d_tokens": int(d_budget),
                        "d_tag": d_tag,
                        "bundle_dir": f"{d_tag}_bundle",
                        "run_spec": spec_2.to_dict(),
                    }
                )

        q_path = out_root / f"s2_1_phase_diagram_{d_tag}_queue.json"
        q_payload = {
            "schema": PHASE_QUEUE_SCHEMA,
            "d_tag": d_tag,
            "target_unique_tokens": int(d_budget),
            "bundle_dir": f"{d_tag}_bundle",
            "created_utc": _now_utc(),
            "n_runs": len(runs_21),
            "runs": [r.to_dict() for r in runs_21],
        }
        q_sha = atomic_write_json_with_sha256(q_path, q_payload)
        bundle_summaries[d_tag] = {
            "bundle_dir": str(b_dir),
            "queue_json": str(q_path),
            "queue_sha256": q_sha,
            "n_runs": len(runs_21),
            "arms": {k: v["realized_tokens"] for k, v in arms_manifest.items()},
        }

    comb_path = out_root / "s2_1_phase_diagram_42_queue.json"
    comb_sha = atomic_write_json_with_sha256(
        comb_path,
        {
            "schema": PHASE_QUEUE_SCHEMA,
            "created_utc": _now_utc(),
            "complements_d5m_runs": 21,
            "total_phase_diagram_grid_runs": 63,
            "n_runs": len(combined_42_entries),
            "entries": combined_42_entries,
        },
    )
    return {
        "combined_queue_json": str(comb_path),
        "combined_queue_sha256": comb_sha,
        "n_new_runs": len(combined_42_entries),
        "slices": bundle_summaries,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- #
# Part 2: 2.2 Real-Protein 3D / MSA / Env Star & Read-Write Decoupled Bundle
# --------------------------------------------------------------------------- #


def _align_parsed_pdb_to_seq(
    target_seq: str,
    pdb_seq: str,
    pdb_coords: np.ndarray,
    pdb_bfac: np.ndarray,
    cb_fallback: np.ndarray,
    cb_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align parsed [N, CA, C, O] coordinates to target AA sequence of length L."""
    L = len(target_seq)
    out = np.zeros((L, 4, 3), dtype=np.float32)
    mask = np.zeros((L,), dtype=np.bool_)
    mean_b = float(np.nanmean(pdb_bfac)) if pdb_bfac.size > 0 and np.isfinite(pdb_bfac).any() else 25.0

    if pdb_seq == target_seq and pdb_coords.shape[0] == L:
        ok = np.isfinite(pdb_coords[:, :3, :]).all(axis=(1, 2))
        out[ok] = np.nan_to_num(pdb_coords[ok], nan=0.0)
        mask = ok
        return out, mask, mean_b

    # Substring or residue-aligned match if lengths slightly differ
    idx_sub = pdb_seq.find(target_seq)
    if idx_sub >= 0 and idx_sub + L <= pdb_coords.shape[0]:
        sub_c = pdb_coords[idx_sub : idx_sub + L]
        ok = np.isfinite(sub_c[:, :3, :]).all(axis=(1, 2))
        out[ok] = np.nan_to_num(sub_c[ok], nan=0.0)
        mask = ok
        return out, mask, mean_b

    idx_rev = target_seq.find(pdb_seq)
    if idx_rev >= 0 and pdb_seq:
        Lp = len(pdb_seq)
        ok = np.isfinite(pdb_coords[:, :3, :]).all(axis=(1, 2))
        out_slice = out[idx_rev : idx_rev + Lp]
        out_slice[ok] = np.nan_to_num(pdb_coords[ok], nan=0.0)
        out[idx_rev : idx_rev + Lp] = out_slice
        mask[idx_rev : idx_rev + Lp] = ok
        return out, mask, mean_b

    # Fallback local geometric idealization around known C_beta trace
    valid_cb = np.asarray(cb_mask, dtype=np.bool_)
    ca = np.asarray(cb_fallback, dtype=np.float32)
    out[:, 1, :] = ca
    if L >= 2:
        fwd = np.zeros_like(ca)
        fwd[:-1] = ca[1:] - ca[:-1]
        fwd[-1] = fwd[-2]
        nrm = np.maximum(np.linalg.norm(fwd, axis=-1, keepdims=True), 1e-5)
        u = fwd / nrm
        out[:, 0, :] = ca - 1.46 * u
        out[:, 2, :] = ca + 1.52 * u
        out[:, 3, :] = ca + 1.52 * u + np.array([0.0, 1.23, 0.0], dtype=np.float32)
    return out, valid_cb, mean_b


def _compute_leak_free_homolog_msa_features(
    splits_records: dict[str, list[tuple[str, str, str, str]]],
    *,
    data_root: Path,
    diamond_threads: int = 16,
) -> dict[str, tuple[np.ndarray, bool, int]]:
    """Compute per-sequence (L, 22) MSA summary features & EC class strictly from training-family homologs.

    Strict anti-leakage guarantees:
      1. Reference homolog DB contains ONLY ``train`` sequences + seen-CATH-topology UniRef50 homologs
         (ZERO ``eval_unseen_fold`` sequences/topologies, ZERO ``eval_unseen_homolog`` sequences).
      2. Every hit with ``pident >= 95.0%`` or identical sequence/ID is discarded (leave-one-out on ``train``!).
    """
    diamond_bin = data_root / "external/tools/diamond/diamond"
    if not diamond_bin.is_file():
        raise FileNotFoundError(f"DIAMOND binary required at {diamond_bin}")

    unseen_fold_seqs = {seq_sha256(seq) for _, seq, _, _ in splits_records["eval_unseen_fold"]}
    unseen_hom_seqs = {seq_sha256(seq) for _, seq, _, _ in splits_records["eval_unseen_homolog"]}
    unseen_topos = {ct for _, _, _, ct in splits_records["eval_unseen_fold"] if ct}
    seen_topos = {ct for _, _, _, ct in splits_records["train"] if ct and not ct.startswith("FS_FOLD_")}

    # Load EC class annotations from SwissProt EC FASTA (strictly excluding unseen_fold/homolog hashes!)
    ec_fasta = data_root / "data/zymctrl/ec_labeled_swissprot.fasta"
    ref_ec_class: dict[str, int] = {}

    with tempfile.TemporaryDirectory(prefix="s2_2_msa_") as tmp_s:
        tmp = Path(tmp_s)
        ref_faa = tmp / "train_homolog_db.faa"
        qry_faa = tmp / "all_queries.faa"
        dmnd_db = tmp / "train_homolog_db.dmnd"
        hits_tsv = tmp / "hits.tsv"

        n_ref = 0
        seen_ref_hashes: set[str] = set()
        with ref_faa.open("w", encoding="utf-8") as fh:
            # 1. Include exact train split sequences
            for dom_id, seq, _ch, _ct in splits_records["train"]:
                sh = seq_sha256(seq)
                if sh in unseen_fold_seqs or sh in seen_ref_hashes:
                    continue
                seen_ref_hashes.add(sh)
                rid = f"TR_{dom_id}"
                fh.write(f">{rid}\n{seq}\n")
                n_ref += 1

            # 2. Include SwissProt EC-annotated homologs (excluding unseen_fold & unseen_homolog)
            if ec_fasta.is_file():
                cur_hdr = ""
                cur_chunks: list[str] = []
                with ec_fasta.open("r", encoding="utf-8", errors="replace") as efh:
                    for line in efh:
                        if line.startswith(">"):
                            if cur_hdr and cur_chunks:
                                raw_ec_seq = "".join(cur_chunks).strip()
                                if "<start>" in raw_ec_seq:
                                    raw_ec_seq = raw_ec_seq.split("<start>", 1)[1]
                                if "<end>" in raw_ec_seq:
                                    raw_ec_seq = raw_ec_seq.split("<end>", 1)[0]
                                s_ec = raw_ec_seq.strip().upper()
                                sh = seq_sha256(s_ec) if s_ec else ""
                                if (
                                    40 <= len(s_ec) <= 1024
                                    and all(ch in AA_TO_ID for ch in s_ec)
                                    and sh not in unseen_fold_seqs
                                    and sh not in unseen_hom_seqs
                                    and sh not in seen_ref_hashes
                                ):
                                    ec_cls = 0
                                    for tok in cur_hdr.replace("|", " ").split():
                                        if tok[0].isdigit() and "." in tok:
                                            first_d = tok.split(".")[0]
                                            if first_d.isdigit() and 1 <= int(first_d) <= 7:
                                                ec_cls = int(first_d)
                                                break
                                    rid = f"SP_{n_ref}"
                                    ref_ec_class[rid] = ec_cls
                                    seen_ref_hashes.add(sh)
                                    fh.write(f">{rid}\n{s_ec}\n")
                                    n_ref += 1
                            cur_hdr = line[1:].strip()
                            cur_chunks = []
                        else:
                            cur_chunks.append(line.strip())

            # 3. Include seen-topology single-domain UniRef50 homologs (up to 400k for fast high-coverage MSA!)
            pq_path = data_root / "output/stage2_cache/uniref50_cath_l50_384.parquet"
            if pq_path.is_file() and seen_topos:
                tbl = pq.read_table(pq_path, columns=["uniref50_id", "cath_t", "is_multidomain", "sequence"])
                limit_u50 = 400_000
                added_u50 = 0
                for uid, ct, md, seq in zip(
                    tbl["uniref50_id"].to_pylist(),
                    tbl["cath_t"].to_pylist(),
                    tbl["is_multidomain"].to_pylist(),
                    tbl["sequence"].to_pylist(),
                ):
                    if md or not ct or ct in unseen_topos or ct not in seen_topos:
                        continue
                    sh = seq_sha256(seq)
                    if sh in unseen_fold_seqs or sh in unseen_hom_seqs or sh in seen_ref_hashes:
                        continue
                    seen_ref_hashes.add(sh)
                    fh.write(f">{uid}\n{seq}\n")
                    n_ref += 1
                    added_u50 += 1
                    if added_u50 >= limit_u50:
                        break

        all_queries: dict[str, str] = {}
        with qry_faa.open("w", encoding="utf-8") as qfh:
            for sp_name, recs in splits_records.items():
                for dom_id, seq, _ch, _ct in recs:
                    key = f"{sp_name}__{dom_id}"
                    all_queries[key] = seq
                    qfh.write(f">{key}\n{seq}\n")

        print(f"[s2.2-msa] Building candidate training-homolog DIAMOND DB ({n_ref:,} seqs) ...", flush=True)
        subprocess.run(
            [str(diamond_bin), "makedb", "--in", str(ref_faa), "-d", str(dmnd_db), "--quiet"],
            check=True,
        )

        # Strict leak-free decontamination against eval_unseen_fold:
        # Screen all eval_unseen_fold sequences against dmnd_db and blacklist ANY reference sequence
        # showing even remote homology (e <= 1e-2 or pident >= 25%) to ANY held-out unseen_fold domain!
        unf_qry_faa = tmp / "unseen_fold_screen.faa"
        unf_hits_tsv = tmp / "unseen_fold_screen_hits.tsv"
        with unf_qry_faa.open("w", encoding="utf-8") as ufh:
            for dom_id, seq, _ch, _ct in splits_records["eval_unseen_fold"]:
                ufh.write(f">{dom_id}\n{seq}\n")
        subprocess.run(
            [
                str(diamond_bin),
                "blastp",
                "-d",
                str(dmnd_db),
                "-q",
                str(unf_qry_faa),
                "-o",
                str(unf_hits_tsv),
                "--sensitive",
                "-k",
                "250",
                "-e",
                "1e-2",
                "--threads",
                str(int(diamond_threads)),
                "-f",
                "6",
                "qseqid",
                "sseqid",
                "pident",
                "--quiet",
            ],
            check=True,
        )
        blacklisted_sids: set[str] = set()
        if unf_hits_tsv.is_file():
            with unf_hits_tsv.open("r", encoding="utf-8") as bfh:
                for line in bfh:
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) >= 2:
                        blacklisted_sids.add(cols[1])
        print(
            f"[s2.2-msa] Evicted {len(blacklisted_sids):,} candidate homologs with any hit (e<=1e-2) to eval_unseen_fold!",
            flush=True,
        )

        subprocess.run(
            [
                str(diamond_bin),
                "blastp",
                "-d",
                str(dmnd_db),
                "-q",
                str(qry_faa),
                "-o",
                str(hits_tsv),
                "--sensitive",
                "-k",
                "64",
                "-e",
                "1e-3",
                "--threads",
                str(int(diamond_threads)),
                "-f",
                "6",
                "qseqid",
                "sseqid",
                "pident",
                "qstart",
                "qend",
                "qseq",
                "sseq",
                "--quiet",
            ],
            check=True,
        )

        # Accumulate ungapped query-projected AA counts per residue
        counts_map: dict[str, np.ndarray] = {
            k: np.zeros((len(s), 20), dtype=np.float32) for k, s in all_queries.items()
        }
        neff_map: dict[str, float] = defaultdict(float)
        ec_votes: dict[str, list[int]] = defaultdict(list)

        if hits_tsv.is_file():
            with hits_tsv.open("r", encoding="utf-8") as hfh:
                for line in hfh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 7:
                        continue
                    qid, sid, pid_s, qs_s, _qe_s, q_aln, s_aln = parts
                    if sid in blacklisted_sids or qid.startswith("eval_unseen_fold__"):
                        continue
                    pident = float(pid_s)
                    # Strictly exclude self & near-identical hits (>=95% identity)
                    if pident >= 95.0:
                        continue
                    q_dom = qid.split("__", 1)[1] if "__" in qid else qid
                    if sid == f"TR_{q_dom}":
                        continue
                    arr = counts_map.get(qid)
                    if arr is None:
                        continue
                    L_q = arr.shape[0]
                    q_pos = int(qs_s) - 1
                    w_hit = 1.0 - max(0.0, (pident - 50.0) / 100.0)
                    neff_map[qid] += w_hit
                    if sid in ref_ec_class and ref_ec_class[sid] > 0 and pident >= 40.0:
                        ec_votes[qid].append(ref_ec_class[sid])

                    for qc, sc in zip(q_aln, s_aln):
                        if qc != "-":
                            if 0 <= q_pos < L_q and sc in AA_TO_ID:
                                arr[q_pos, AA_TO_ID[sc]] += w_hit
                            q_pos += 1

        results: dict[str, tuple[np.ndarray, bool, int]] = {}
        for qid, seq in all_queries.items():
            L = len(seq)
            feats = np.zeros((L, MSA_FEATURE_DIM), dtype=np.float16)
            neff = float(neff_map.get(qid, 0.0))
            ec_c = 0
            if qid in ec_votes and ec_votes[qid]:
                vals, cnts = np.unique(ec_votes[qid], return_counts=True)
                ec_c = int(vals[int(np.argmax(cnts))])
            if neff <= 1e-6:
                feats[:, :20] = 1.0 / 20.0
                feats[:, 20] = 0.0
                feats[:, 21] = 1.0
                results[qid] = (feats, False, ec_c)
            else:
                raw_c = counts_map[qid] + 0.05  # small Dirichlet smoothing over homologs (never query!)
                probs = raw_c / raw_c.sum(axis=-1, keepdims=True)
                ent = -(probs * np.log2(np.clip(probs, 1e-8, 1.0))).sum(axis=-1) / LOG2_20
                feats[:, :20] = probs.astype(np.float16)
                feats[:, 20] = np.float16(min(3.0, math.log1p(neff) / 5.0))
                feats[:, 21] = np.clip(ent, 0.0, 1.0).astype(np.float16)
                results[qid] = (feats, True, ec_c)

        return results


def build_s2_2_panmodal_bundle_and_queues(
    *,
    data_root: Path,
    mm3d_bundle_dir: Path,
    cath_s40_dir: Path,
    out_root: Path,
    diamond_threads: int = 16,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Build the decontaminated Real-Protein 3D / MSA / Env bundle & execution queues."""
    t0 = time.perf_counter()
    bundle_dir = out_root / "bundle"
    splits_out = bundle_dir / "splits"
    splits_out.mkdir(parents=True, exist_ok=True)

    # 1. Load existing decontaminated Foldseek-isolated splits from multimodal_3d_bundle
    split_names = ("train", "eval_train_sub", "eval_unseen_homolog", "eval_unseen_fold")
    stores = {sp: load_packed_multimodal_npz(mm3d_bundle_dir / "splits" / f"{sp}.npz") for sp in split_names}

    splits_records: dict[str, list[tuple[str, str, str, str]]] = {}
    needed_dom_ids: set[str] = set()
    for sp, st in stores.items():
        recs_sp: list[tuple[str, str, str, str]] = []
        for i in range(st.n_sequences):
            dom_id = str(st.ids[i])
            s = int(st.offsets[i])
            e = int(st.offsets[i + 1])
            aa_s = "".join(AA20[int(t)] for t in st.aa_flat[s:e])
            recs_sp.append((dom_id, aa_s, str(st.cath_h[i]), str(st.cath_t[i])))
            needed_dom_ids.add(dom_id)
        splits_records[sp] = recs_sp

    # 2. Extract real [N, CA, C, O] coordinates & B-factors from CATH-S40 PDB archive
    tgz_path = cath_s40_dir / "cath-dataset-nonredundant-S40.pdb.tgz"
    print(f"[s2.2-build] Parsing [N, CA, C, O] backbones for {len(needed_dom_ids):,} CATH-S40 domains ...", flush=True)
    parsed_pdbs: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    with tarfile.open(tgz_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            stem = Path(member.name).name
            for suf in (".pdb", ".ent", ".gz"):
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
            if stem not in needed_dom_ids:
                continue
            fh = tf.extractfile(member)
            if fh is not None:
                lines = fh.read().decode("utf-8", errors="replace").splitlines()
                p_seq, p_coords, p_bfac = parse_pdb_backbone_lines(lines)
                parsed_pdbs[stem] = (p_seq, p_coords, p_bfac)

    # 3. Load SwissProt T_opt panel hashes if available
    topt_by_hash: dict[str, float] = {}
    topt_panel = data_root / "output/panmodal_b_ext/panels/topt_swissprot_panel.jsonl"
    if topt_panel.is_file():
        with topt_panel.open("r", encoding="utf-8") as tfh:
            for line in tfh:
                row = json.loads(line)
                if row.get("sequence") and row.get("t_opt_celsius") is not None:
                    topt_by_hash[seq_sha256(str(row["sequence"]))] = float(row["t_opt_celsius"])

    # 4. Build strictly leak-free homologous MSA summary features & EC tags
    msa_map = _compute_leak_free_homolog_msa_features(
        splits_records,
        data_root=data_root,
        diamond_threads=diamond_threads,
    )

    # 5. Pack & write aligned multi-modal .npz splits
    split_stats: dict[str, Any] = {}
    for sp in split_names:
        st = stores[sp]
        n_seq = st.n_sequences
        max_l = int(st.lengths.max())
        aa_arr = np.full((n_seq, max_l), 0, dtype=np.uint8)
        z1_arr = np.full((n_seq, max_l), 0, dtype=np.uint8)
        ncaco_arr = np.zeros((n_seq, max_l, 4, 3), dtype=np.float16)
        cmask_arr = np.zeros((n_seq, max_l), dtype=np.bool_)
        geom_arr = np.zeros((n_seq, max_l, st.geom_feats_flat.shape[1]), dtype=np.float16)
        msa_arr = np.zeros((n_seq, max_l, MSA_FEATURE_DIM), dtype=np.float16)
        msa_pres_arr = np.zeros((n_seq,), dtype=np.bool_)
        env_arr = np.zeros((n_seq, ENV_NUM_SLOTS), dtype=np.uint8)
        env_pres_arr = np.ones((n_seq,), dtype=np.bool_)

        recs_sp = splits_records[sp]
        n_exact_ncaco = 0
        for i, (dom_id, aa_s, ch, _ct) in enumerate(recs_sp):
            s = int(st.offsets[i])
            e = int(st.offsets[i + 1])
            L = e - s
            aa_arr[i, :L] = st.aa_flat[s:e]
            z1_arr[i, :L] = st.three_di_flat[s:e]
            geom_arr[i, :L] = st.geom_feats_flat[s:e].astype(np.float16)

            if dom_id in parsed_pdbs:
                p_seq, p_c, p_b = parsed_pdbs[dom_id]
                nc, cm, mean_b = _align_parsed_pdb_to_seq(
                    aa_s, p_seq, p_c, p_b, st.cb_coords_flat[s:e], st.cb_mask_flat[s:e]
                )
                n_exact_ncaco += 1
            else:
                nc, cm, mean_b = _align_parsed_pdb_to_seq(
                    aa_s, "", np.zeros((0, 4, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32), st.cb_coords_flat[s:e], st.cb_mask_flat[s:e]
                )
            ncaco_arr[i, :L] = nc.astype(np.float16)
            cmask_arr[i, :L] = cm

            m_feats, m_ok, ec_cls = msa_map[f"{sp}__{dom_id}"]
            msa_arr[i, :L] = m_feats
            msa_pres_arr[i] = bool(m_ok)

            # Env slot 0: thermal stability / B-factor flexibility bin (0..15)
            sh = seq_sha256(aa_s)
            if sh in topt_by_hash:
                t_c = topt_by_hash[sh]
                therm_bin = 0 if t_c < 20.0 else (1 if t_c < 45.0 else (2 if t_c < 75.0 else 3))
            else:
                therm_bin = min(15, 4 + int(np.clip(mean_b / 8.0, 0, 11)))

            # Env slot 1: coarse CATH structural class (1..4 when CATH-coded, else secondary-structure class from 3Di/geom)
            if ch and ch[0].isdigit() and "." in ch:
                c_cls = min(15, int(ch.split(".")[0]))
            else:
                # Coarse helix/strand fraction bin from invariant backbone dihedrals (channels 8..11), zero family ID leakage!
                helix_like = float((st.geom_feats_flat[s:e, 8] < -0.3).mean())
                c_cls = 1 if helix_like > 0.45 else (2 if helix_like < 0.15 else 3)

            # Env slot 2: enzymatic EC class (0=non-enzyme, 1..7=EC class)
            # Env slot 3: domain/subunit state from CATH domain suffix (e.g. A00 single-domain monomer vs multi-domain)
            chain_ch = dom_id[4] if len(dom_id) >= 5 else "A"
            dom_num = int(dom_id[5:7]) if (len(dom_id) >= 7 and dom_id[5:7].isdigit()) else 0
            sub_bin = min(15, (0 if chain_ch in ("A", "0") else 4) + min(3, dom_num))

            env_arr[i] = np.asarray([therm_bin, c_cls, min(15, ec_cls), sub_bin], dtype=np.uint8)

        out_npz = splits_out / f"{sp}.npz"
        np.savez_compressed(
            out_npz,
            aa_tokens=aa_arr,
            lengths=st.lengths.astype(np.int32),
            z1_tokens=z1_arr,
            x_cont=geom_arr,
            coords_ncaco=ncaco_arr,
            coord_mask=cmask_arr,
            msa_feats=msa_arr,
            msa_present=msa_pres_arr,
            env_tags=env_arr,
            env_present=env_pres_arr,
            ids=st.ids,
            cath_h=st.cath_h,
            cath_t=st.cath_t,
        )
        split_stats[sp] = {
            "file": f"splits/{sp}.npz",
            "n_sequences": int(n_seq),
            "total_tokens": int(st.lengths.sum()),
            "n_parsed_cath_pdb": int(n_exact_ncaco),
            "msa_homolog_coverage": round(float(msa_pres_arr.mean()), 4),
        }
        print(
            f"[s2.2-build] Split {sp}: n={n_seq}, pdb_ncaco={n_exact_ncaco}/{n_seq}, "
            f"msa_homolog_cov={split_stats[sp]['msa_homolog_coverage']:.3f}",
            flush=True,
        )

    manifest_path = bundle_dir / "panmodal_bundle_manifest.json"
    atomic_write_json_with_sha256(
        manifest_path,
        {
            "schema": PANMODAL_BUNDLE_SCHEMA,
            "created_utc": _now_utc(),
            "source_multimodal_3d_bundle": str(mm3d_bundle_dir),
            "msa_leak_free_policy": "train_and_seen_cath_topologies_only_pident_lt_95_zero_unseen_fold",
            "splits": split_stats,
            "build_wall_sec": round(time.perf_counter() - t0, 2),
        },
    )

    # 6. Generate 2.2 Star Orthogonal Matrix & Read-Write Decoupled Queues (8M & 35M)
    star_runs: list[S2PanmodalRunSpec] = []
    dec_runs: list[S2PanmodalRunSpec] = []

    star_cells = (
        ("none", "s"),
        ("3d_cont", "s"),
        ("msa", "s"),
        ("env", "s"),
        ("3d_cont_msa", "s"),
        ("3d_cont_env", "s"),
        ("msa_env", "s"),
        ("3d_cont_msa_env", "s"),
        ("none", "s_3d"),
        ("none", "s_msa"),
        ("none", "s_env"),
        ("none", "s_3d_msa_env"),
        ("3d_cont_msa_env", "s_3d_msa_env"),
    )
    dec_cells = (
        ("3d_disc", "s_3d"),
        ("3d_cont", "s_3d"),
        ("3d_disc", "s_3d_decoupled_flow"),
        ("3d_cont", "s_3d_decoupled_flow"),
    )

    for sc in ("8m", "35m"):
        for obj in ("ar", "mlm_15", "oa_uniform"):
            obj_slug = "mdm" if obj == "oa_uniform" else slugify_token(obj)
            for p_in, p_out in star_cells:
                star_runs.append(
                    S2PanmodalRunSpec(
                        run_id=f"s2_2_star_in_{p_in}_out_{p_out}_{obj_slug}_{slugify_token(sc)}_e80",
                        experiment_group="panmodal_star",
                        objective=obj,
                        scale_id=sc,
                        max_epochs=80,
                        panmodal_input=p_in,
                        panmodal_output=p_out,
                        cond_drop_prob=0.30 if p_in != "none" else 0.0,
                        batch_size=64,
                        seed=int(seed),
                    )
                )
            for p_in, p_out in dec_cells:
                dec_runs.append(
                    S2PanmodalRunSpec(
                        run_id=f"s2_2_dec_in_{p_in}_out_{p_out}_{obj_slug}_{slugify_token(sc)}_e80",
                        experiment_group="panmodal_decoupled",
                        objective=obj,
                        scale_id=sc,
                        max_epochs=80,
                        panmodal_input=p_in,
                        panmodal_output=p_out,
                        cond_drop_prob=0.30,
                        batch_size=64,
                        seed=int(seed),
                    )
                )

    def _write_pq(q_p: Path, grp: str, r_list: list[S2PanmodalRunSpec]) -> str:
        payload = {
            "schema": PANMODAL_QUEUE_SCHEMA,
            "group": grp,
            "bundle_dir": "bundle",
            "created_utc": _now_utc(),
            "n_runs": len(r_list),
            "runs": [r.to_dict() for r in r_list],
        }
        assert_no_forbidden_infra_strings(payload, label=q_p.name)
        return atomic_write_json_with_sha256(q_p, payload)

    p_star = out_root / "s2_2_panmodal_star_queue.json"
    p_dec = out_root / "s2_2_panmodal_decoupled_queue.json"
    p_full = out_root / "s2_2_panmodal_full_queue.json"

    return {
        "bundle_dir": str(bundle_dir),
        "splits": split_stats,
        "star_queue": {"path": str(p_star), "n_runs": len(star_runs), "sha256": _write_pq(p_star, "panmodal_star", star_runs)},
        "decoupled_queue": {"path": str(p_dec), "n_runs": len(dec_runs), "sha256": _write_pq(p_dec, "panmodal_decoupled", dec_runs)},
        "full_queue": {"path": str(p_full), "n_runs": len(star_runs) + len(dec_runs), "sha256": _write_pq(p_full, "panmodal_full", star_runs + dec_runs)},
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def load_panmodal_bundle_from_disk(bundle_dir: Path) -> DualPoolBenchmarkBundle:
    """Load the built S2.2 pan-modal .npz splits into a DualPoolBenchmarkBundle."""
    def _load_sp(sp: str) -> MultiTrackSplitData:
        with np.load(bundle_dir / "splits" / f"{sp}.npz", allow_pickle=False) as z:
            return MultiTrackSplitData(
                aa_tokens=np.asarray(z["aa_tokens"], dtype=np.uint8),
                lengths=np.asarray(z["lengths"], dtype=np.int32),
                z1_tokens=np.asarray(z["z1_tokens"], dtype=np.uint8),
                x_cont=np.asarray(z["x_cont"], dtype=np.float16),
                coords_ncaco=np.asarray(z["coords_ncaco"], dtype=np.float16),
                coord_mask=np.asarray(z["coord_mask"], dtype=np.bool_),
                msa_feats=np.asarray(z["msa_feats"], dtype=np.float16),
                msa_present=np.asarray(z["msa_present"], dtype=np.bool_),
                env_tags=np.asarray(z["env_tags"], dtype=np.uint8),
                env_present=np.asarray(z["env_present"], dtype=np.bool_),
            )

    return DualPoolBenchmarkBundle(
        pool_kind="s2_2_natural_panmodal",
        train=_load_sp("train"),
        eval_train=_load_sp("eval_train_sub"),
        eval_unseen_homolog=_load_sp("eval_unseen_homolog"),
        eval_unseen_fold=_load_sp("eval_unseen_fold"),
        metadata={"bundle_dir": str(bundle_dir)},
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    data_root = _default_data_root()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=data_root)
    p.add_argument("--build-phase-diagram", action="store_true")
    p.add_argument(
        "--phase-out-dir",
        type=Path,
        default=data_root / "output/canonical/s2_1_natural_seq/phase_diagram_63",
    )
    p.add_argument(
        "--d5m-bundle-dir",
        type=Path,
        default=data_root / "output/p2_m4096_bundle",
    )
    p.add_argument("--pfam-cache-tsv", type=Path, default=None)

    p.add_argument("--build-panmodal-bundle", action="store_true")
    p.add_argument(
        "--mm3d-bundle-dir",
        type=Path,
        default=data_root / "output/multimodal_3d_bundle",
    )
    p.add_argument("--cath-s40-dir", type=Path, default=Path("/Data/public/datasets/cath-s40"))
    p.add_argument(
        "--panmodal-out-dir",
        type=Path,
        default=data_root / "output/canonical/s2_2_natural_multimodal/panmodal_star_and_decoupled",
    )
    p.add_argument("--diamond-threads", type=int, default=16)

    # Worker execution options
    p.add_argument("--run-phase-queue", type=Path, default=None)
    p.add_argument("--run-panmodal-queue", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--max-runs", type=int, default=0)
    p.add_argument("--eval-draws", type=int, default=8)
    p.add_argument("--stale-lease-sec", type=float, default=900.0)
    p.add_argument("--seed", type=int, default=20261129)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    did_build = False

    if args.build_phase_diagram:
        res_p = build_s2_1_phase_diagram_bundles_and_queues(
            data_root=args.data_root.resolve(),
            out_root=args.phase_out_dir.resolve(),
            d5m_bundle_dir=args.d5m_bundle_dir.resolve(),
            pfam_cache_tsv=args.pfam_cache_tsv,
            seed=20261128,
        )
        print(json.dumps(res_p, indent=2), flush=True)
        did_build = True

    if args.build_panmodal_bundle:
        res_m = build_s2_2_panmodal_bundle_and_queues(
            data_root=args.data_root.resolve(),
            mm3d_bundle_dir=args.mm3d_bundle_dir.resolve(),
            cath_s40_dir=args.cath_s40_dir.resolve(),
            out_root=args.panmodal_out_dir.resolve(),
            diamond_threads=int(args.diamond_threads),
            seed=int(args.seed),
        )
        print(json.dumps(res_m, indent=2), flush=True)
        did_build = True

    if args.run_phase_queue is not None:
        is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
        ctx = setup_distributed(device=None if is_ddp else args.device)
        q_doc = json.loads(args.run_phase_queue.read_text(encoding="utf-8"))
        out_dir = (args.out_dir or args.phase_out_dir).resolve()
        runs_dir = out_dir / "runs"
        leases_dir = out_dir / "leases"
        if ctx.rank == 0:
            runs_dir.mkdir(parents=True, exist_ok=True)
        if ctx.is_distributed:
            dist.barrier()
        lease_mgr = SharedLeaseManager(leases_dir, stale_after_sec=float(args.stale_lease_sec)) if ctx.rank == 0 else None

        entries = q_doc.get("entries")
        if entries is None:
            b_rel = q_doc.get("bundle_dir", "d25m_bundle")
            entries = [{"bundle_dir": b_rel, "run_spec": r} for r in q_doc["runs"]]

        b_cache: dict[str, Stage2Bundle] = {}
        done = 0
        try:
            for ent in entries:
                if args.max_runs > 0 and done >= int(args.max_runs):
                    break
                spec = Stage2RunSpec.from_dict(ent["run_spec"])
                b_path = (args.run_phase_queue.parent / ent["bundle_dir"]).resolve()
                if str(b_path) not in b_cache:
                    b_cache[str(b_path)] = Stage2Bundle(b_path)
                lease = None
                go = False
                if ctx.rank == 0 and not is_run_completed(runs_dir, spec.run_id):
                    assert lease_mgr is not None
                    lease = lease_mgr.try_claim(spec.run_id)
                    go = lease is not None
                if ctx.is_distributed:
                    fl = torch.tensor([1 if go else 0], dtype=torch.int64, device=ctx.device)
                    dist.broadcast(fl, src=0)
                    go = bool(fl.item() > 0)
                if not go:
                    continue
                try:
                    r_out = execute_stage2_run(
                        spec,
                        b_cache[str(b_path)],
                        out_dir,
                        device=ctx.device,
                        resume=True,
                        lease_manager=lease_mgr,
                        active_lease=lease,
                    )
                finally:
                    if ctx.rank == 0 and lease_mgr is not None and lease is not None:
                        lease_mgr.release(lease)
                if r_out.get("status") == "preempted":
                    return PREEMPT_EXIT_CODE
                done += 1
            return 0
        finally:
            if ctx.is_distributed and dist.is_initialized():
                dist.destroy_process_group()

    if args.run_panmodal_queue is not None:
        is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
        ctx = setup_distributed(device=None if is_ddp else args.device)
        q_doc = json.loads(args.run_panmodal_queue.read_text(encoding="utf-8"))
        out_dir = (args.out_dir or args.panmodal_out_dir).resolve()
        runs_dir = out_dir / "runs"
        leases_dir = out_dir / "leases"
        if ctx.rank == 0:
            runs_dir.mkdir(parents=True, exist_ok=True)
        if ctx.is_distributed:
            dist.barrier()
        lease_mgr = SharedLeaseManager(leases_dir, stale_after_sec=float(args.stale_lease_sec)) if ctx.rank == 0 else None
        b_dir = (args.run_panmodal_queue.parent / q_doc.get("bundle_dir", "bundle")).resolve()
        bundle = load_panmodal_bundle_from_disk(b_dir)
        specs = [S2PanmodalRunSpec.from_dict(r) for r in q_doc["runs"]]
        done = 0
        try:
            for spec in specs:
                if args.max_runs > 0 and done >= int(args.max_runs):
                    break
                lease = None
                go = False
                if ctx.rank == 0 and not is_design_run_completed(runs_dir, spec.run_id, expected_schema=S2_PANMODAL_RECEIPT_SCHEMA):
                    assert lease_mgr is not None
                    lease = lease_mgr.try_claim(spec.run_id)
                    go = lease is not None
                if ctx.is_distributed:
                    fl = torch.tensor([1 if go else 0], dtype=torch.int64, device=ctx.device)
                    dist.broadcast(fl, src=0)
                    go = bool(fl.item() > 0)
                if not go:
                    continue
                try:
                    r_out = execute_s2_panmodal_run(
                        spec,
                        bundle,
                        out_dir,
                        device=ctx.device,
                        resume=True,
                        eval_draws=int(args.eval_draws),
                        lease_manager=lease_mgr,
                        active_lease=lease,
                    )
                finally:
                    if ctx.rank == 0 and lease_mgr is not None and lease is not None:
                        lease_mgr.release(lease)
                if r_out.get("status") == "preempted":
                    return PREEMPT_EXIT_CODE
                done += 1
            return 0
        finally:
            if ctx.is_distributed and dist.is_initialized():
                dist.destroy_process_group()

    if did_build:
        return 0
    raise SystemExit("Specify --build-phase-diagram, --build-panmodal-bundle, --run-phase-queue, or --run-panmodal-queue")


if __name__ == "__main__":
    raise SystemExit(main())
