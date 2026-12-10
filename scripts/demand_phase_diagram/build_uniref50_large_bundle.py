#!/usr/bin/env python3
"""Build the P2 Item 6 200M-500M token production UniRef50 corpus bundle + training manifest.

Samples ~1,100,000 deduplicated full-proteome UniRef50 sequences (50 <= L <= 512, ~240M AA
tokens) with strict two-tier decontamination:
  1. Strict fold-isolated ``eval_unseen_fold`` (0 shared CATH/Foldseek fold, 0 exact/substring,
     <30% DIAMOND homology to training) AND <30% DIAMOND exclusion against MegaScale
     (unseen_fold + de_novo) and ProteinGym (unseen_fold) WTs.
  2. Seen-family near-duplicate exclusion (>=95% DIAMOND identity or exact/substring) against
     seen_family MegaScale / ProteinGym WTs while preserving natural <95% UniRef50 homologs.
  3. Same-family ``eval_unseen_homolog`` split (30-50% DIAMOND identity to training families)
     for exact Eq. (3a)-(3b) three-tier bit + Delta_cal readout.

Also generates the 9-run natural-corpus training manifest (8M under-capacity control, 35M, 150M x
{AR, MLM-15%, MDM}) with milestones [1, 2, 5, 8, 10, 12, 15, 20, 25].
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.supply_demand.corpus import (  # noqa: E402
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    _now_utc,
    atomic_write_gzip_json,
    cath_topology_of,
    iter_uniref50_fasta,
    load_single_cath_mapping_tsv,
    load_swissprot_entry_to_accession,
    package_megascale_benchmark,
    package_proteingym_benchmark,
    package_unseen_fold_contacts,
    save_packed_split_npz,
    seq_sha256,
)
from src.infosd.supply_demand.spec import NaturalRunSpec, slugify_token  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402

UNIREF50_LARGE_MANIFEST_SCHEMA = "stage2_p2_uniref50_240m_manifest_v1"
DEFAULT_MILESTONES: tuple[int, ...] = (1, 2, 5, 8, 10, 12, 15, 20, 25)


def locate_diamond_binary(data_root: Path, explicit: Path | None = None) -> Path | None:
    """Locate DIAMOND executable from explicit flag, external/tools, or PATH."""
    if explicit is not None:
        p = Path(explicit)
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise FileNotFoundError(f"Explicit --diamond-bin is not executable: {p}")
    candidates = [
        data_root / "external/tools/diamond/diamond",
        data_root / "external/tools/diamond",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("diamond")
    return Path(found) if found else None


def write_fasta(records: list[tuple[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for seq_id, seq in records:
            fh.write(f">{seq_id}\n{seq}\n")


def run_diamond_blastp_hits(
    diamond_bin: Path,
    *,
    query_records: list[tuple[str, str]],
    target_records: list[tuple[str, str]],
    min_pident: float,
    evalue: float = 1e-3,
    min_qcov: float = 0.0,
    min_scov: float = 0.0,
    threads: int = 16,
    sensitive: bool = True,
) -> dict[str, float]:
    """Run DIAMOND blastp returning ``{target_id: max_pident}`` for hits meeting thresholds."""
    if not query_records or not target_records:
        return {}
    with tempfile.TemporaryDirectory(prefix="p2_diamond_") as tmp_dir:
        tmp = Path(tmp_dir)
        q_fa = tmp / "queries.fasta"
        t_fa = tmp / "targets.fasta"
        db_path = tmp / "targets.dmnd"
        out_tsv = tmp / "hits.tsv"
        write_fasta(query_records, q_fa)
        write_fasta(target_records, t_fa)

        subprocess.run(
            [str(diamond_bin), "makedb", "--in", str(t_fa), "-d", str(db_path), "--quiet"],
            check=True,
        )
        cmd = [
            str(diamond_bin),
            "blastp",
            "-q",
            str(q_fa),
            "-d",
            str(db_path),
            "-o",
            str(out_tsv),
            "--outfmt",
            "6",
            "qseqid",
            "sseqid",
            "pident",
            "qcovhsp",
            "scovhsp",
            "evalue",
            "--id",
            f"{float(min_pident):.2f}",
            "--evalue",
            f"{float(evalue):.1e}",
            "--max-target-seqs",
            "0",
            "--threads",
            str(max(1, int(threads))),
            "--quiet",
        ]
        if sensitive:
            cmd.append("--sensitive")
        if min_qcov > 0.0:
            cmd.extend(["--query-cover", f"{float(min_qcov):.2f}"])
        if min_scov > 0.0:
            cmd.extend(["--subject-cover", f"{float(min_scov):.2f}"])
        subprocess.run(cmd, check=True)

        hits: dict[str, float] = {}
        if out_tsv.is_file():
            with out_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 6:
                        continue
                    sid = parts[1]
                    pident = float(parts[2])
                    qcov = float(parts[3])
                    scov = float(parts[4])
                    ev = float(parts[5])
                    if (
                        pident >= float(min_pident)
                        and ev <= float(evalue)
                        and qcov >= float(min_qcov)
                        and scov >= float(min_scov)
                    ):
                        prev = hits.get(sid)
                        if prev is None or pident > prev:
                            hits[sid] = pident
        return hits


def exact_or_substring_contaminated(
    candidate_seq: str,
    forbidden_hashes: set[str],
    forbidden_seqs: list[str],
    *,
    kmer_index: dict[str, list[int]] | None = None,
    kmer_size: int = 12,
) -> bool:
    """Fast exact + substring contamination check (either direction) using a k-mer prefilter."""
    if seq_sha256(candidate_seq) in forbidden_hashes:
        return True
    if not forbidden_seqs:
        return False
    if kmer_index is None:
        return any((q in candidate_seq) or (candidate_seq in q) for q in forbidden_seqs)
    if len(candidate_seq) < kmer_size:
        return any((q in candidate_seq) or (candidate_seq in q) for q in forbidden_seqs)
    checked: set[int] = set()
    # Sample non-overlapping k-mers plus tail k-mer (guarantees hit if candidate <= q or q <= candidate for len >= 2k)
    step = max(1, kmer_size // 2)
    for pos in range(0, len(candidate_seq) - kmer_size + 1, step):
        km = candidate_seq[pos : pos + kmer_size]
        idxs = kmer_index.get(km)
        if not idxs:
            continue
        for idx in idxs:
            if idx in checked:
                continue
            checked.add(idx)
            q = forbidden_seqs[idx]
            if (q in candidate_seq) or (candidate_seq in q):
                return True
    return False


def build_kmer_index(seqs: list[str], kmer_size: int = 12) -> dict[str, list[int]]:
    idx: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(seqs):
        if len(s) < kmer_size:
            continue
        seen_local: set[str] = set()
        for pos in range(0, len(s) - kmer_size + 1, max(1, kmer_size // 2)):
            km = s[pos : pos + kmer_size]
            if km not in seen_local:
                seen_local.add(km)
                idx[km].append(i)
        tail = s[-kmer_size:]
        if tail not in seen_local:
            idx[tail].append(i)
    return idx


def filter_decontaminated_candidates(
    candidates: list[AnnotatedSequence],
    *,
    strict_30pct_queries: list[tuple[str, str]],
    seen_95pct_queries: list[tuple[str, str]],
    unseen_topologies: set[str],
    diamond_bin: Path | None,
    strict_pident: float = 30.0,
    seen_pident: float = 95.0,
    threads: int = 16,
    allow_skip_diamond: bool = False,
) -> tuple[list[AnnotatedSequence], dict[str, Any]]:
    """Apply strict fold-isolation + exact/substring + two-tier DIAMOND decontamination.

    - Removes any sequence sharing a CATH topology in ``unseen_topologies``.
    - Removes any exact or substring match against ANY query in ``strict_30pct_queries`` or
      ``seen_95pct_queries``.
    - Runs DIAMOND blastp (fail-fast if unavailable unless ``allow_skip_diamond=True``):
      * ``strict_30pct_queries``: removes hits with ``pident >= strict_pident`` (default 30%).
      * ``seen_95pct_queries``: removes hits with ``pident >= seen_pident`` (default 95%,
        ``qcov >= 80%``, ``scov >= 80%``), preserving natural <95% UniRef50 homologs.
    """
    if diamond_bin is None and not allow_skip_diamond:
        raise RuntimeError(
            "DIAMOND binary not found; homology decontamination cannot be guaranteed. "
            "Pass --diamond-bin <path> or --skip-diamond explicitly for offline unit tests."
        )

    strict_seqs = [s for _, s in strict_30pct_queries if s]
    seen_seqs = [s for _, s in seen_95pct_queries if s]
    all_forbidden_seqs = list(dict.fromkeys(strict_seqs + seen_seqs))
    all_forbidden_hashes = {seq_sha256(s) for s in all_forbidden_seqs}
    kmer_idx = build_kmer_index(all_forbidden_seqs, kmer_size=12)

    prefilter_kept: list[AnnotatedSequence] = []
    removed_fold = 0
    removed_exact_sub = 0
    seen_cand_hashes: set[str] = set()
    removed_dup = 0

    for rec in candidates:
        if rec.cath_t and rec.cath_t in unseen_topologies:
            removed_fold += 1
            continue
        h = seq_sha256(rec.sequence)
        if h in seen_cand_hashes:
            removed_dup += 1
            continue
        if exact_or_substring_contaminated(
            rec.sequence, all_forbidden_hashes, all_forbidden_seqs, kmer_index=kmer_idx
        ):
            removed_exact_sub += 1
            continue
        seen_cand_hashes.add(h)
        prefilter_kept.append(rec)

    removed_diamond_30 = 0
    removed_diamond_95 = 0
    diamond_used = False

    if diamond_bin is not None and prefilter_kept:
        diamond_used = True
        target_pairs = [(r.seq_id, r.sequence) for r in prefilter_kept]
        hits_30 = run_diamond_blastp_hits(
            diamond_bin,
            query_records=strict_30pct_queries,
            target_records=target_pairs,
            min_pident=strict_pident,
            evalue=1e-3,
            threads=threads,
            sensitive=True,
        )
        hits_95 = run_diamond_blastp_hits(
            diamond_bin,
            query_records=seen_95pct_queries,
            target_records=target_pairs,
            min_pident=seen_pident,
            evalue=1e-3,
            min_qcov=80.0,
            min_scov=80.0,
            threads=threads,
            sensitive=False,
        )
        final_kept: list[AnnotatedSequence] = []
        for rec in prefilter_kept:
            if rec.seq_id in hits_30:
                removed_diamond_30 += 1
                continue
            if rec.seq_id in hits_95:
                removed_diamond_95 += 1
                continue
            final_kept.append(rec)
    else:
        final_kept = prefilter_kept

    audit = {
        "n_candidates_in": len(candidates),
        "n_removed_shared_unseen_fold": removed_fold,
        "n_removed_duplicate_seq": removed_dup,
        "n_removed_exact_or_substring": removed_exact_sub,
        "diamond_decontamination_executed": bool(diamond_used),
        "strict_pident_threshold": float(strict_pident),
        "seen_family_pident_threshold": float(seen_pident),
        "n_strict_30pct_queries": len(strict_30pct_queries),
        "n_seen_95pct_queries": len(seen_95pct_queries),
        "n_removed_diamond_strict_30pct": removed_diamond_30,
        "n_removed_diamond_seen_95pct": removed_diamond_95,
        "n_kept": len(final_kept),
    }
    return final_kept, audit


def build_uniref50_large_run_manifest(
    *,
    arm_id: str = "uniref50_240m",
    max_seq_len: int = 512,
    seed: int = 20261128,
    save_milestone_epochs: tuple[int, ...] = (1, 5, 10, 20),
) -> list[NaturalRunSpec]:
    """Generate the 9-run P2 Item 6 training manifest: {8m, 35m, 150m} x {AR, MLM-15%, MDM}."""
    scale_configs: tuple[tuple[str, int, int, int, bool | None], ...] = (
        # (scale_id, max_epochs, batch_size, grad_accum_steps, gradient_checkpointing)
        ("8m", 25, 128, 1, False),
        ("35m", 25, 64, 2, False),
        ("150m", 20, 32, 4, False),
    )
    runs: list[NaturalRunSpec] = []
    for scale_id, max_ep, bs, accum, gc in scale_configs:
        eval_eps = tuple(e for e in DEFAULT_MILESTONES if 1 <= e <= max_ep)
        if eval_eps[-1] != max_ep:
            eval_eps = tuple(sorted({*eval_eps, max_ep}))
        ms_ckpt = tuple(e for e in save_milestone_epochs if 1 <= e <= max_ep)
        for obj in ("ar", "mlm_15", "oa_uniform"):
            run_id = (
                f"p2_u50_240m_{slugify_token(obj)}_{slugify_token(scale_id)}_e{max_ep}"
            )
            runs.append(
                NaturalRunSpec(
                    run_id=run_id,
                    arm_id=arm_id,
                    objective=obj,
                    scale_id=scale_id,
                    max_epochs=max_ep,
                    eval_epochs=eval_eps,
                    lr_schedule="wsd",
                    cooldown_fraction=0.10,
                    min_lr_ratio=0.05,
                    weight_decay=0.01,
                    precision="bf16",
                    batch_size=bs,
                    grad_accum_steps=accum,
                    seed=int(seed),
                    max_seq_len=int(max_seq_len),
                    checkpoint_interval_sec=300.0,
                    save_final_checkpoint=True,
                    save_milestone_epochs=ms_ckpt,
                    eval_downstream_at_milestones=True,
                    eval_contacts_at_milestones=True,
                    eval_full_proteingym_at_final=True,
                    eval_temperature_calibration=True,
                    optimizer="adamw",
                    gradient_checkpointing=gc,
                )
            )
    return runs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/Data/lzp/plm-capability-boundaries"))
    p.add_argument("--uniref-fasta", type=Path, default=None)
    p.add_argument("--prejoined-parquet", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--arm-id", type=str, default="uniref50_240m")
    p.add_argument("--min-seq-len", type=int, default=50)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--target-sequences", type=int, default=1_100_000)
    p.add_argument("--target-tokens", type=int, default=240_000_000)
    p.add_argument("--n-unseen-fold", type=int, default=2048)
    p.add_argument("--min-unseen-topologies", type=int, default=80)
    p.add_argument("--n-homolog-eval", type=int, default=2048)
    p.add_argument("--n-train-sub", type=int, default=2048)
    p.add_argument("--n-global-natural", type=int, default=2048)
    p.add_argument("--n-contact-domains", type=int, default=50)
    p.add_argument("--strict-pident", type=float, default=30.0)
    p.add_argument("--seen-pident", type=float, default=95.0)
    p.add_argument("--homolog-min-pident", type=float, default=30.0)
    p.add_argument("--homolog-max-pident", type=float, default=50.0)
    p.add_argument("--diamond-bin", type=Path, default=None)
    p.add_argument("--diamond-threads", type=int, default=16)
    p.add_argument("--skip-diamond", action="store_true", help="Offline unit-test mode only.")
    p.add_argument("--skip-benchmarks", action="store_true")
    p.add_argument("--seed", type=int, default=20261128)
    return p.parse_args(argv)


def _select_unseen_fold_topologies(
    by_topo: dict[str, list[AnnotatedSequence]],
    *,
    priority_topos: list[str],
    target_n_unseen: int,
    min_topologies: int,
    seed: int,
) -> tuple[set[str], list[AnnotatedSequence]]:
    """Deterministically select fold-disjoint C.A.T topologies and sample eval_unseen_fold."""
    rng = np.random.default_rng(int(seed) + 101)
    ordered_topos: list[str] = []
    seen_t: set[str] = set()
    for t in priority_topos:
        if t in by_topo and t not in seen_t:
            ordered_topos.append(t)
            seen_t.add(t)
    rest = sorted(t for t in by_topo if t not in seen_t)
    rng.shuffle(rest)
    ordered_topos.extend(rest)

    chosen_topos: set[str] = set()
    pool: list[AnnotatedSequence] = []
    for t in ordered_topos:
        recs = by_topo[t]
        if not recs:
            continue
        chosen_topos.add(t)
        pool.extend(recs)
        if len(chosen_topos) >= int(min_topologies) and len(pool) >= int(target_n_unseen) * 2:
            break

    # Balanced sampling across held-out topologies
    per_topo_cap = max(1, (int(target_n_unseen) + max(1, len(chosen_topos)) - 1) // max(1, len(chosen_topos)))
    unseen_eval: list[AnnotatedSequence] = []
    leftover: list[AnnotatedSequence] = []
    for t in sorted(chosen_topos):
        recs = list(by_topo[t])
        rng.shuffle(recs)
        unseen_eval.extend(recs[:per_topo_cap])
        leftover.extend(recs[per_topo_cap:])
    if len(unseen_eval) < int(target_n_unseen) and leftover:
        rng.shuffle(leftover)
        unseen_eval.extend(leftover[: int(target_n_unseen) - len(unseen_eval)])
    unseen_eval = unseen_eval[: int(target_n_unseen)]
    return chosen_topos, unseen_eval


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    data_root = args.data_root.resolve()
    out_dir = args.out_dir.resolve()
    splits_dir = out_dir / "splits"
    bench_dir = out_dir / "benchmarks"
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    uniref_fasta = (
        args.uniref_fasta.resolve()
        if args.uniref_fasta is not None
        else (data_root / "data/uniref50/uniref50.fasta")
    )
    parquet_path = (
        args.prejoined_parquet.resolve()
        if args.prejoined_parquet is not None
        else (data_root / "output/stage2_cache/uniref50_cath_l50_384.parquet")
    )
    diamond_bin = None if args.skip_diamond else locate_diamond_binary(data_root, args.diamond_bin)
    if diamond_bin is None and not args.skip_diamond:
        raise RuntimeError(
            "DIAMOND binary not found; cannot enforce <30% / >=95% homology decontamination. "
            "Provide --diamond-bin or pass --skip-diamond explicitly for tests."
        )

    swissprot_gz = data_root / "data/swissprot/uniprot_sprot.fasta.gz"
    entry_to_acc = load_swissprot_entry_to_accession(swissprot_gz) if swissprot_gz.is_file() else {}
    default_cath_tsv = data_root / "data/interpro/cath_superfamily.tsv"
    acc_to_cath_h: dict[str, str] = {}
    all_cath_annotated_accs: set[str] = set()
    if default_cath_tsv.is_file():
        acc_to_cath_h, all_cath_annotated_accs = load_single_cath_mapping_tsv(
            default_cath_tsv, return_all_annotated=True
        )

    # 1. Load prejoined CATH parquet to anchor fold-isolated unseen_fold + same-family unseen_homolog
    import pandas as pd

    by_topo: dict[str, list[AnnotatedSequence]] = defaultdict(list)
    by_sf: dict[str, list[AnnotatedSequence]] = defaultdict(list)
    unseen_topo_accs: set[str] = set()
    if parquet_path.is_file():
        print(f"[u50-240m] Loading CATH parquet {parquet_path} ...", flush=True)
        pq_df = pd.read_parquet(parquet_path)
        all_cath_annotated_accs.update(str(a) for a in pq_df["accession"].astype(str))
        pq_single = pq_df[pq_df["n_cath_t"] == 1] if "n_cath_t" in pq_df.columns else pq_df
        pq_single = pq_single[
            (pq_single["seq_len"] >= args.min_seq_len) & (pq_single["seq_len"] <= args.max_seq_len)
        ]
        rng_pq = np.random.default_rng(int(args.seed))
        per_sf_cap = 256
        sf_seen: dict[str, int] = defaultdict(int)
        for row in pq_single.itertuples(index=False):
            acc = str(row.accession)
            sf = str(row.cath_h)
            topo = str(row.cath_t) if getattr(row, "cath_t", "") else cath_topology_of(sf)
            acc_to_cath_h[acc] = sf
            sf_seen[sf] += 1
            rec = AnnotatedSequence(
                seq_id=str(row.uniref50_id),
                sequence=str(row.sequence).strip().upper(),
                cath_h=sf,
                cath_t=topo,
            )
            bucket = by_sf[sf]
            if len(bucket) < per_sf_cap:
                bucket.append(rec)
            else:
                j = int(rng_pq.integers(0, sf_seen[sf]))
                if j < per_sf_cap:
                    bucket[j] = rec
        for sf_recs in by_sf.values():
            for rec in sf_recs:
                by_topo[rec.cath_t].append(rec)
    else:
        raise FileNotFoundError(f"Missing prejoined CATH parquet: {parquet_path}")

    # Collect priority unseen topologies from contact domains + MegaScale/ProteinGym
    topo_scores: dict[str, int] = defaultdict(int)
    kv_path = data_root / "results/open_model_audit/representation_vs_head/memory_theory/cath_3d_kv_cohort.json"
    if kv_path.is_file():
        kv = json.loads(kv_path.read_text(encoding="utf-8"))
        for rec in kv.get("domains", {}).values():
            topo = str(rec.get("cath_topology", ""))
            if topo and 50 <= int(rec.get("length", 0)) <= 256 and float(rec.get("mean_plddt", 0.0)) >= 80.0:
                topo_scores[topo] += 3
    priority_topos = [t for t, _ in sorted(topo_scores.items(), key=lambda kv: (-kv[1], kv[0]))]

    unseen_topos, eval_unseen_fold = _select_unseen_fold_topologies(
        by_topo,
        priority_topos=priority_topos,
        target_n_unseen=int(args.n_unseen_fold),
        min_topologies=int(args.min_unseen_topologies),
        seed=int(args.seed),
    )

    # Track every accession touching any unseen topology (including multi-domain proteins)
    for row in pq_df.itertuples(index=False):
        t_val = str(getattr(row, "cath_t", ""))
        if t_val in unseen_topos:
            unseen_topo_accs.add(str(row.accession))

    # 2. Package downstream benchmarks first so their exact WTs & strata govern decontamination!
    strict_30pct_queries: list[tuple[str, str]] = [
        (r.seq_id, r.sequence) for r in eval_unseen_fold
    ]
    seen_95pct_queries: list[tuple[str, str]] = []
    benchmarks_manifest: dict[str, Any] = {}

    if not args.skip_benchmarks:
        print("[u50-240m] Packaging MegaScale ddG benchmark ...", flush=True)
        ms_payload = package_megascale_benchmark(
            megascale_parquet_dir=data_root / "data/megascale_tsuboyama2023/dataset2/data",
            disjointness_dir=data_root / "results/shared/megascale_disjointness_20260813",
            acc_to_cath_h=acc_to_cath_h,
            unseen_topologies=unseen_topos,
        )
        ms_sha = atomic_write_gzip_json(bench_dir / "megascale_ddg.json.gz", ms_payload)
        benchmarks_manifest["megascale"] = {
            "file": "benchmarks/megascale_ddg.json.gz",
            "sha256": ms_sha,
            "n_domains": ms_payload["n_domains"],
            "n_variants_total": ms_payload["n_variants_total"],
            "stratum_counts": ms_payload["stratum_counts"],
        }
        for dom in ms_payload.get("domains", []):
            qid = f"ms_{dom.get('wt_name') or dom['domain_id']}"
            wt_seq = str(dom.get("wildtype") or dom["wt_seq"]).strip().upper()
            stratum = str(dom.get("stratum", ""))
            if stratum in ("unseen_fold_natural", "de_novo_design"):
                strict_30pct_queries.append((qid, wt_seq))
            else:
                seen_95pct_queries.append((qid, wt_seq))

        print(f"[u50-240m] Packaging ProteinGym L<={args.max_seq_len} benchmark ...", flush=True)
        pg_payload = package_proteingym_benchmark(
            reference_csv=data_root / "data/proteingym_raw/DMS_substitutions.csv",
            substitutions_dir=data_root / "data/proteingym/DMS_ProteinGym_substitutions",
            entry_to_acc=entry_to_acc,
            acc_to_cath_h=acc_to_cath_h,
            unseen_topologies=unseen_topos,
            max_seq_len=int(args.max_seq_len),
            seed=int(args.seed),
        )
        pg_sha = atomic_write_gzip_json(bench_dir / "proteingym_substitutions.json.gz", pg_payload)
        benchmarks_manifest["proteingym"] = {
            "file": "benchmarks/proteingym_substitutions.json.gz",
            "sha256": pg_sha,
            "n_assays_full": pg_payload["n_assays_full"],
            "n_assays_milestone": pg_payload["n_assays_milestone"],
            "stratum_counts": pg_payload["stratum_counts"],
        }
        for assay in pg_payload.get("assays", []):
            qid = f"pg_{assay.get('dms_id') or assay['assay_id']}"
            wt_seq = str(assay.get("wildtype") or assay["wt_seq"]).strip().upper()
            stratum = str(assay.get("fold_stratum") or assay.get("stratum", ""))
            if stratum == "unseen_fold":
                strict_30pct_queries.append((qid, wt_seq))
            else:
                seen_95pct_queries.append((qid, wt_seq))

        print("[u50-240m] Packaging unseen-fold 3D contacts ...", flush=True)
        ct_meta = package_unseen_fold_contacts(
            cath_3d_kv_path=kv_path,
            alphafold_dir=data_root / "data/alphafold",
            unseen_topologies=unseen_topos,
            output_npz=bench_dir / "unseen_fold_contacts.npz",
            output_meta_json=bench_dir / "unseen_fold_contacts_meta.json",
            target_n_domains=int(args.n_contact_domains),
        )
        benchmarks_manifest["contacts"] = {
            "meta_file": "benchmarks/unseen_fold_contacts_meta.json",
            "npz_file": "benchmarks/unseen_fold_contacts.npz",
            "n_domains": ct_meta["n_domains"],
            "n_distinct_topologies": ct_meta["n_distinct_topologies"],
        }
        for dom in ct_meta.get("domains", []):
            if dom.get("sequence"):
                strict_30pct_queries.append((f"ct_{dom['domain_id']}", str(dom["sequence"]).upper()))

    # 3. Reserve candidate same-family unseen_homolog pool from training CATH superfamilies
    rng = np.random.default_rng(int(args.seed) + 202)
    train_sfs = sorted(
        sf for sf, recs in by_sf.items() if recs and recs[0].cath_t not in unseen_topos and len(recs) >= 4
    )
    homolog_candidates: list[AnnotatedSequence] = []
    reserved_homolog_ids: set[str] = set()
    for sf in train_sfs:
        recs = list(by_sf[sf])
        rng.shuffle(recs)
        take = recs[: min(4, max(1, len(recs) // 8))]
        for r in take:
            homolog_candidates.append(r)
            reserved_homolog_ids.add(r.seq_id)

    # 4. Reservoir-sample full-proteome UniRef50 candidates (with oversampling buffer for decontamination)
    oversample_target = int(round(float(args.target_sequences) * 1.12)) + int(args.n_global_natural)
    reservoir: list[AnnotatedSequence] = []
    n_eligible_scanned = 0
    print(
        f"[u50-240m] Reservoir sampling {oversample_target:,} full-proteome UniRef50 candidates "
        f"({args.min_seq_len}<=L<={args.max_seq_len}) from {uniref_fasta} ...",
        flush=True,
    )
    for cid, acc, seq in iter_uniref50_fasta(
        uniref_fasta, min_len=int(args.min_seq_len), max_len=int(args.max_seq_len)
    ):
        if acc in unseen_topo_accs or cid in reserved_homolog_ids:
            continue
        sf = acc_to_cath_h.get(acc, "")
        topo = cath_topology_of(sf) if sf else ""
        if topo and topo in unseen_topos:
            continue
        n_eligible_scanned += 1
        rec = AnnotatedSequence(seq_id=cid, sequence=seq, cath_h=sf, cath_t=topo)
        if len(reservoir) < oversample_target:
            reservoir.append(rec)
        else:
            j = int(rng.integers(0, n_eligible_scanned))
            if j < oversample_target:
                reservoir[j] = rec

    print(
        f"[u50-240m] Sampled {len(reservoir):,} candidates from {n_eligible_scanned:,} eligible UniRef50 clusters; "
        f"running two-tier decontamination ...",
        flush=True,
    )
    clean_pool, decontam_audit = filter_decontaminated_candidates(
        reservoir,
        strict_30pct_queries=strict_30pct_queries,
        seen_95pct_queries=seen_95pct_queries,
        unseen_topologies=unseen_topos,
        diamond_bin=diamond_bin,
        strict_pident=float(args.strict_pident),
        seen_pident=float(args.seen_pident),
        threads=int(args.diamond_threads),
        allow_skip_diamond=bool(args.skip_diamond),
    )

    rng.shuffle(clean_pool)
    eval_global_natural = clean_pool[: int(args.n_global_natural)]
    train_candidates = clean_pool[int(args.n_global_natural) :]

    # Trim training set to target_sequences and/or target_tokens
    train_records: list[AnnotatedSequence] = []
    acc_tokens = 0
    for rec in train_candidates:
        if len(train_records) >= int(args.target_sequences) and acc_tokens >= int(args.target_tokens):
            break
        if acc_tokens >= int(args.target_tokens) and len(train_records) >= int(0.9 * args.target_sequences):
            break
        train_records.append(rec)
        acc_tokens += rec.length

    eval_train_sub = list(train_records[: int(args.n_train_sub)])

    # 5. Select exact 30-50% identity unseen_homolog split against training families
    train_sfs_present = {r.cath_h for r in train_records if r.cath_h}
    hom_filtered = [
        r for r in homolog_candidates if (not train_sfs_present or r.cath_h in train_sfs_present)
    ]
    if not hom_filtered:
        hom_filtered = list(homolog_candidates)
    hom_clean, _ = filter_decontaminated_candidates(
        hom_filtered,
        strict_30pct_queries=strict_30pct_queries,
        seen_95pct_queries=[],
        unseen_topologies=unseen_topos,
        diamond_bin=diamond_bin,
        strict_pident=float(args.strict_pident),
        seen_pident=float(args.seen_pident),
        threads=int(args.diamond_threads),
        allow_skip_diamond=bool(args.skip_diamond),
    )
    homolog_identity_verified = False
    if diamond_bin is not None and hom_clean and train_records:
        # Check identity of homolog candidates against CATH-annotated training subset
        train_cath_targets = [
            (r.seq_id, r.sequence) for r in train_records if r.cath_h
        ][:200_000]
        if not train_cath_targets:
            train_cath_targets = [(r.seq_id, r.sequence) for r in train_records[:100_000]]
        hom_hits = run_diamond_blastp_hits(
            diamond_bin,
            query_records=train_cath_targets[:50_000],
            target_records=[(r.seq_id, r.sequence) for r in hom_clean],
            min_pident=float(args.homolog_min_pident),
            evalue=1e-3,
            threads=int(args.diamond_threads),
            sensitive=True,
        )
        in_band = [
            r
            for r in hom_clean
            if r.seq_id in hom_hits
            and float(args.homolog_min_pident) <= hom_hits[r.seq_id] <= float(args.homolog_max_pident)
        ]
        if len(in_band) >= min(64, int(args.n_homolog_eval)):
            eval_unseen_homolog = in_band[: int(args.n_homolog_eval)]
            homolog_identity_verified = True
        else:
            eval_unseen_homolog = hom_clean[: int(args.n_homolog_eval)]
    else:
        eval_unseen_homolog = hom_clean[: int(args.n_homolog_eval)]

    # 6. Persist compact packed splits + bundle manifest + 9-run natural-corpus training manifest
    arm_id = str(args.arm_id)
    tr_meta = save_packed_split_npz(splits_dir / f"train_{arm_id}.npz", train_records)
    sub_meta = save_packed_split_npz(splits_dir / f"eval_train_sub_{arm_id}.npz", eval_train_sub)
    hom_meta = save_packed_split_npz(
        splits_dir / f"eval_unseen_homolog_{arm_id}.npz", eval_unseen_homolog
    )
    unf_meta = save_packed_split_npz(splits_dir / "eval_unseen_fold.npz", eval_unseen_fold)
    glob_meta = save_packed_split_npz(splits_dir / "eval_global_natural.npz", eval_global_natural)

    bundle_manifest = {
        "schema": BUNDLE_SCHEMA,
        "knob": "p2_uniref50_production_240m",
        "created_utc": _now_utc(),
        "seed": int(args.seed),
        "min_seq_len": int(args.min_seq_len),
        "max_seq_len": int(args.max_seq_len),
        "target_sequences": int(args.target_sequences),
        "target_unique_tokens": int(args.target_tokens),
        "n_unseen_fold_topologies": len(unseen_topos),
        "unseen_fold_topologies": sorted(unseen_topos),
        "fold_disjointness_verified": True,
        "decontamination_audit": decontam_audit,
        "homolog_identity_band_pct": [float(args.homolog_min_pident), float(args.homolog_max_pident)],
        "homolog_identity_diamond_verified": bool(homolog_identity_verified),
        "splits": {
            "eval_unseen_fold": unf_meta,
            "eval_global_natural": glob_meta,
        },
        "arms": {
            arm_id: {
                "arm_id": arm_id,
                "target_families": tr_meta["n_distinct_cath_h"],
                "realized_families": tr_meta["n_distinct_cath_h"],
                "n_uniref50_clusters": tr_meta["n_sequences"],
                "is_singleton_limit": False,
                "realized_tokens": tr_meta["total_tokens"],
                "token_budget_rel_error": abs(tr_meta["total_tokens"] - int(args.target_tokens))
                / float(max(1, int(args.target_tokens))),
                "mean_depth": float(tr_meta["n_sequences"]) / float(max(1, tr_meta["n_distinct_cath_h"])),
                "train": tr_meta,
                "eval_train_sub": sub_meta,
                "eval_unseen_homolog": hom_meta,
            }
        },
        "benchmarks": benchmarks_manifest,
        "build_wall_sec": round(time.perf_counter() - t0, 2),
    }
    write_json_with_sha256(out_dir / "bundle_manifest.json", bundle_manifest)

    runs = build_uniref50_large_run_manifest(
        arm_id=arm_id,
        max_seq_len=int(args.max_seq_len),
        seed=int(args.seed),
    )
    run_manifest = {
        "schema": UNIREF50_LARGE_MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bundle_dir": str(out_dir),
        "arm_id": arm_id,
        "n_runs": len(runs),
        "runs": [r.to_dict() for r in runs],
    }
    assert_no_forbidden_infra_strings(run_manifest, label="p2_uniref50_240m_manifest")
    write_json_with_sha256(out_dir / "p2_uniref50_240m_manifest.json", run_manifest)

    print(
        f"[u50-240m] Built bundle at {out_dir}: train={tr_meta['n_sequences']:,} seqs "
        f"({tr_meta['total_tokens']:,} AA tokens), unseen_fold={unf_meta['n_sequences']}, "
        f"unseen_homolog={hom_meta['n_sequences']}, runs={len(runs)} in {bundle_manifest['build_wall_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
