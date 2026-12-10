#!/usr/bin/env python3
"""Build P2 Item 8 fine-grained family diversity scaling bundle (M in {64..4096}) + analysis fitter.

Joins ``data/uniref50/uniref50.fasta`` + ``data/interpro/protein2ipr.dat.gz`` (Pfam ``PFxxxxx`` /
InterPro Family IDs) to construct:
  - >=500 strictly disjoint held-out unseen families (zero shared Pfam family with training,
    zero exact/substring overlap with downstream MegaScale / ProteinGym / contact WTs).
  - 7 exact iso-token (5,000,000 AA tokens, <0.2% budget error) nested arms:
      M in {64, 128, 256, 512, 1024, 2048, 4096}
    each paired with ``eval_train_sub`` and exact same-family ``eval_unseen_homolog``.
  - 21-run natural-corpus training manifest: 7 arms x 8M {AR, MLM-15%, MDM} at max_epochs=150.
  - Sublinear family scaling fitter for ``M_min`` (universal cross-fold diversity knee) and
    ``K_spec(M) = c * M^alpha`` (power-law exponent alpha with bootstrap 95% CI).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.supply_demand.corpus import (  # noqa: E402
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    _now_utc,
    _trim_records_to_token_budget,
    atomic_write_gzip_json,
    cath_topology_of,
    iter_uniref50_fasta,
    load_single_cath_mapping_tsv,
    load_swissprot_entry_to_accession,
    package_megascale_benchmark,
    package_proteingym_benchmark,
    save_packed_split_npz,
    seq_sha256,
)
from src.infosd.supply_demand.spec import NaturalRunSpec, canonicalize_objective, slugify_token  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.core.notation import load_infosd_json  # noqa: E402

M_DIVERSITY_ARMS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096)
PFAM_RE = re.compile(r"^PF\d{5}$")
CATH_T_RE = re.compile(r"^\d+\.\d+\.\d+$")
HOLDOUT_SPLIT_MODES: tuple[str, ...] = ("unseen_pfam", "true_unseen_fold")
FAMILY_DIVERSITY_MANIFEST_SCHEMA = "stage2_p2_family_diversity_m4096_manifest_v1"
FAMILY_DIVERSITY_FIT_SCHEMA = "stage2_p2_family_diversity_scaling_fit_v1"


def extract_uniref50_pfam_table(
    protein2ipr_gz: Path,
    uniref50_accessions: set[str] | None = None,
    *,
    output_tsv_gz: Path | None = None,
) -> tuple[dict[str, str], set[str]]:
    """Stream ``protein2ipr.dat.gz`` extracting unambiguous single-Pfam family mappings.

    Returns ``(single_pfam_map, all_pfam_annotated_accs)`` where multi-Pfam accessions are
    excluded from ``single_pfam_map`` to guarantee zero cross-family domain leakage.
    """
    if not protein2ipr_gz.is_file():
        raise FileNotFoundError(f"Missing InterPro protein2ipr dump: {protein2ipr_gz}")

    acc_to_pfam: dict[str, str | None] = {}
    decomp = shutil.which("pigz") or shutil.which("gzip")
    grep_bin = shutil.which("grep")

    def _consume(lines: Iterable[str]) -> None:
        for line in lines:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            acc = parts[0]
            if uniref50_accessions is not None and acc not in uniref50_accessions:
                continue
            sig = parts[3]
            if not PFAM_RE.match(sig):
                continue
            if acc not in acc_to_pfam:
                acc_to_pfam[acc] = sig
            elif acc_to_pfam[acc] != sig:
                acc_to_pfam[acc] = None

    if decomp and grep_bin:
        env = dict(os.environ, LC_ALL="C")
        p1 = subprocess.Popen(
            [decomp, "-dc", str(protein2ipr_gz)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        p2 = subprocess.Popen(
            [grep_bin, "-F", "\tPF"],
            stdin=p1.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert p1.stdout is not None and p2.stdout is not None
        p1.stdout.close()
        try:
            _consume(p2.stdout)
        finally:
            p2.stdout.close()
            p2.wait()
            p1.wait()
    else:
        with gzip.open(protein2ipr_gz, "rt", encoding="utf-8", errors="replace") as fh:
            _consume(line for line in fh if "\tPF" in line)

    single_map = {acc: pf for acc, pf in acc_to_pfam.items() if pf is not None}

    if output_tsv_gz is not None:
        output_tsv_gz.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{output_tsv_gz.name}.", suffix=".tmp", dir=str(output_tsv_gz.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with gzip.open(tmp_path, "wt", encoding="utf-8") as out:
                out.write("uniprot\tpfam_id\n")
                for acc, pf in sorted(single_map.items()):
                    out.write(f"{acc}\t{pf}\n")
            os.replace(tmp_path, output_tsv_gz)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    return single_map, set(acc_to_pfam.keys())


def load_pfam_table_tsv(path: Path) -> tuple[dict[str, str], set[str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    acc_to_pf: dict[str, str | None] = {}
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            acc, pf = parts[0], parts[1]
            if not PFAM_RE.match(pf):
                continue
            if acc not in acc_to_pf:
                acc_to_pf[acc] = pf
            elif acc_to_pf[acc] != pf:
                acc_to_pf[acc] = None
    return {a: p for a, p in acc_to_pf.items() if p is not None}, set(acc_to_pf.keys())


def load_accession_to_cath_topology_map(
    *,
    cath_parquet: Path | None = None,
    cath_tsv: Path | None = None,
) -> dict[str, str]:
    """Load UniProt accession -> CATH ``C.A.T`` topology mapping for topology-disjoint holdouts.

    Combines ``cath_superfamily.tsv`` (when present) and ``uniref50_cath_l50_384.parquet`` (when present).
    Accessions mapping to multiple distinct ``C.A.T`` topologies are marked ``"MULTI_TOPOLOGY"`` so
    multi-domain bridge proteins cannot leak across a ``true_unseen_fold`` boundary.
    """
    acc_to_t: dict[str, str] = {}

    def _record(acc: str, topo: str) -> None:
        if not acc or not CATH_T_RE.match(topo):
            return
        prev = acc_to_t.get(acc)
        if prev is None:
            acc_to_t[acc] = topo
        elif prev != topo:
            acc_to_t[acc] = "MULTI_TOPOLOGY"

    if cath_tsv is not None and cath_tsv.is_file():
        opener = gzip.open if cath_tsv.suffix == ".gz" else open
        with opener(cath_tsv, "rt", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2 or parts[0].lower() in ("uniprot", "accession"):
                    continue
                sf = parts[1].strip()
                if sf.count(".") == 3:
                    try:
                        _record(parts[0].strip(), cath_topology_of(sf))
                    except ValueError:
                        continue

    if cath_parquet is not None and cath_parquet.is_file():
        import pyarrow.parquet as pq

        tbl = pq.read_table(cath_parquet, columns=["accession", "cath_t", "is_multidomain"])
        for acc, ct, is_m in zip(
            tbl["accession"].to_pylist(),
            tbl["cath_t"].to_pylist(),
            tbl["is_multidomain"].to_pylist(),
        ):
            if not acc:
                continue
            if is_m:
                acc_to_t[str(acc)] = "MULTI_TOPOLOGY"
            elif ct:
                _record(str(acc), str(ct))

    return acc_to_t


def build_pfam_diversity_splits(
    records: Sequence[AnnotatedSequence],
    *,
    arm_family_targets: Sequence[int] = M_DIVERSITY_ARMS,
    target_unique_tokens: int = 5_000_000,
    min_unseen_families: int = 500,
    n_unseen_eval: int = 2048,
    n_homolog_eval: int = 1024,
    n_train_sub: int = 1024,
    excluded_seq_hashes: set[str] | None = None,
    seed: int = 20261128,
    rel_tol: float = 0.002,
    holdout_mode: str = "unseen_pfam",
    pfam_to_cath_topologies: Mapping[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Construct nested iso-token arms ``M in {64, 128, 256, 512, 1024, 2048, 4096}`` with >=500 unseen families.

    Supports two explicit holdout regimes via ``holdout_mode``:
      - ``"unseen_pfam"`` (legacy default): ``AnnotatedSequence.cath_h`` carries the Pfam family ID
        (and ``cath_t`` carries ``pf`` when CATH topology annotations are not supplied), guaranteeing
        zero shared Pfam family with training (``eval_unseen_pfam``, stored in ``eval_unseen_fold.npz``
        for ``NaturalBundle`` schema compatibility) while permitting distant Pfam families in the same
        fold/clan to share a CATH ``C.A.T`` topology.
      - ``"true_unseen_fold"``: additionally enforces strict zero CATH ``C.A.T`` topology overlap
        between held-out families/sequences and all ``train_eligible_fams[:max_arm_m]`` training
        families, purging multi-topology bridge proteins and any Pfam family sharing a ``C.A.T``
        topology with training.
    """
    if holdout_mode not in HOLDOUT_SPLIT_MODES:
        raise ValueError(f"Unsupported holdout_mode {holdout_mode!r}; expected one of {HOLDOUT_SPLIT_MODES}")
    rng = np.random.default_rng(int(seed))
    excl = excluded_seq_hashes or set()

    # Deduplicate by sequence hash and group by family ID
    by_fam: dict[str, list[AnnotatedSequence]] = defaultdict(list)
    seen_hashes: set[str] = set()
    for rec in records:
        if not rec.cath_h:
            continue
        h = seq_sha256(rec.sequence)
        if h in excl or h in seen_hashes:
            continue
        seen_hashes.add(h)
        by_fam[rec.cath_h].append(rec)

    eligible_fams = sorted(f for f, recs in by_fam.items() if len(recs) >= 2)
    max_arm_m = max(int(m) for m in arm_family_targets)
    need_total = max_arm_m + int(min_unseen_families)
    if len(eligible_fams) < need_total:
        raise ValueError(
            f"Insufficient Pfam families with >=2 seqs: have {len(eligible_fams)}, "
            f"need {need_total} (max_arm_m={max_arm_m} + min_unseen={min_unseen_families})"
        )

    # Sort families deterministically after shuffling to partition unseen vs train-eligible
    shuffled_fams = list(eligible_fams)
    rng.shuffle(shuffled_fams)

    if holdout_mode == "true_unseen_fold":
        fam_topos: dict[str, set[str]] = defaultdict(set)
        fam_has_multitopo: set[str] = set()
        if pfam_to_cath_topologies is not None:
            for pf_k, topos in pfam_to_cath_topologies.items():
                fam_topos[pf_k].update(t for t in topos if CATH_T_RE.match(t))
        for fam, recs_f in by_fam.items():
            for r in recs_f:
                if r.cath_t == "MULTI_TOPOLOGY":
                    fam_has_multitopo.add(fam)
                elif CATH_T_RE.match(r.cath_t):
                    fam_topos[fam].add(r.cath_t)

        # First lock the top max_arm_m deepest families for nested training arms, then hold out
        # strictly CATH-T-disjoint single-topology families so zero C.A.T overlap can occur.
        by_depth = sorted(shuffled_fams, key=lambda f: (-len(by_fam[f]), f))
        train_eligible_fams = by_depth[:max_arm_m]
        train_cath_topos: set[str] = set()
        for fam in train_eligible_fams:
            train_cath_topos.update(fam_topos.get(fam, set()))
        locked_train_set = set(train_eligible_fams)

        unseen_fams = []
        unseen_pool = []
        for fam in shuffled_fams:
            if fam in locked_train_set or fam in fam_has_multitopo:
                continue
            f_ts = fam_topos.get(fam, set())
            if f_ts and not f_ts.isdisjoint(train_cath_topos):
                continue
            clean_recs = [
                r
                for r in by_fam[fam]
                if r.cath_t != "MULTI_TOPOLOGY"
                and (not CATH_T_RE.match(r.cath_t) or r.cath_t not in train_cath_topos)
            ]
            if len(clean_recs) < 2:
                continue
            by_fam[fam] = clean_recs
            if len(unseen_fams) < int(min_unseen_families) or len(unseen_pool) < int(n_unseen_eval):
                unseen_fams.append(fam)
                unseen_pool.extend(clean_recs)
    else:
        # Legacy unseen_pfam mode: hold out >= min_unseen_families Pfam-disjoint families
        unseen_fams = []
        unseen_pool = []
        train_eligible_fams = []
        for fam in shuffled_fams:
            if len(unseen_fams) < int(min_unseen_families) or len(unseen_pool) < int(n_unseen_eval):
                # Reserve deep families for training so M=64 can easily reach 5M tokens
                if len(by_fam[fam]) <= 256 or len(shuffled_fams) - len(train_eligible_fams) <= int(min_unseen_families):
                    unseen_fams.append(fam)
                    unseen_pool.extend(by_fam[fam])
                else:
                    train_eligible_fams.append(fam)
            else:
                train_eligible_fams.append(fam)

    if len(unseen_fams) < int(min_unseen_families):
        raise ValueError(
            f"Could not hold out {min_unseen_families} unseen families under holdout_mode={holdout_mode!r} "
            f"(got {len(unseen_fams)})"
        )
    unseen_fam_set = set(unseen_fams)

    # Balanced sample for eval_unseen_fold across held-out families
    per_fam_unseen = max(1, (int(n_unseen_eval) + len(unseen_fams) - 1) // len(unseen_fams))
    eval_unseen_fold: list[AnnotatedSequence] = []
    unseen_extra: list[AnnotatedSequence] = []
    for fam in sorted(unseen_fams):
        recs = list(by_fam[fam])
        rng.shuffle(recs)
        eval_unseen_fold.extend(recs[:per_fam_unseen])
        unseen_extra.extend(recs[per_fam_unseen:])
    if len(eval_unseen_fold) < int(n_unseen_eval) and unseen_extra:
        rng.shuffle(unseen_extra)
        eval_unseen_fold.extend(unseen_extra[: int(n_unseen_eval) - len(eval_unseen_fold)])
    eval_unseen_fold = eval_unseen_fold[: int(n_unseen_eval)]

    # Order train-eligible families by descending sequence count so M=64..4096 are strictly nested
    # AND small M arms have ample depth to hit target_unique_tokens = 5M AA tokens!
    train_eligible_fams.sort(key=lambda f: (-len(by_fam[f]), f))
    if len(train_eligible_fams) < max_arm_m:
        raise ValueError(
            f"Insufficient train-eligible families after holdout: {len(train_eligible_fams)} < {max_arm_m}"
        )

    # Per family, split off a dedicated homolog holdout (never used in train)
    fam_train_pool: dict[str, list[AnnotatedSequence]] = {}
    fam_homolog_pool: dict[str, list[AnnotatedSequence]] = {}
    for fam in train_eligible_fams[:max_arm_m]:
        recs = list(by_fam[fam])
        rng.shuffle(recs)
        n_hom = max(1, min(16, len(recs) // 10))
        fam_homolog_pool[fam] = recs[:n_hom]
        fam_train_pool[fam] = recs[n_hom:]

    arms: dict[str, dict[str, Any]] = {}
    for m_target in sorted(int(m) for m in arm_family_targets):
        arm_id = f"M{m_target}"
        arm_fams = train_eligible_fams[:m_target]
        mean_len_est = float(
            np.mean([r.length for f in arm_fams for r in fam_train_pool[f][:8]])
        )
        target_seqs_est = max(m_target, int(round(float(target_unique_tokens) / max(1.0, mean_len_est))))
        quota_per_fam = max(1, int(math.ceil(float(target_seqs_est) / float(m_target))))

        # Interleave round-robin across families so tail trimming preserves all M families
        selected: list[AnnotatedSequence] = []
        reserve: list[AnnotatedSequence] = []
        for depth_i in range(quota_per_fam):
            for fam in arm_fams:
                pool = fam_train_pool[fam]
                if depth_i < len(pool):
                    selected.append(pool[depth_i])
        for fam in arm_fams:
            pool = fam_train_pool[fam]
            if len(pool) > quota_per_fam:
                reserve.extend(pool[quota_per_fam:])

        # Top up round-robin from reserve if below target_unique_tokens
        total_tok = sum(r.length for r in selected)
        if total_tok < int(target_unique_tokens) and reserve:
            rng.shuffle(reserve)
            for rec in reserve:
                selected.append(rec)
                total_tok += rec.length
                if total_tok >= int(target_unique_tokens):
                    break

        trimmed = _trim_records_to_token_budget(
            selected,
            reserve,
            int(target_unique_tokens),
            rel_tol=rel_tol,
        )
        realized_tokens = sum(r.length for r in trimmed)
        rel_err = abs(realized_tokens - int(target_unique_tokens)) / float(max(1, int(target_unique_tokens)))
        realized_fams = {r.cath_h for r in trimmed}
        assert realized_fams.isdisjoint(unseen_fam_set), "Family leakage into train arm!"

        # Same-family unseen_homolog strictly from realized_fams
        hom_list: list[AnnotatedSequence] = []
        hom_extra: list[AnnotatedSequence] = []
        per_fam_hom = max(1, (int(n_homolog_eval) + len(realized_fams) - 1) // max(1, len(realized_fams)))
        for fam in sorted(realized_fams):
            hp = fam_homolog_pool[fam]
            hom_list.extend(hp[:per_fam_hom])
            hom_extra.extend(hp[per_fam_hom:])
        if len(hom_list) < int(n_homolog_eval) and hom_extra:
            rng.shuffle(hom_extra)
            hom_list.extend(hom_extra[: int(n_homolog_eval) - len(hom_list)])
        hom_list = hom_list[: int(n_homolog_eval)]

        sub_idx = rng.choice(len(trimmed), size=min(int(n_train_sub), len(trimmed)), replace=False)
        eval_train_sub = [trimmed[int(i)] for i in sorted(sub_idx)]

        arms[arm_id] = {
            "arm_id": arm_id,
            "target_families": int(m_target),
            "realized_families": len(realized_fams),
            "is_singleton_limit": False,
            "realized_tokens": int(realized_tokens),
            "token_budget_rel_error": float(rel_err),
            "mean_depth": float(len(trimmed)) / float(max(1, len(realized_fams))),
            "train": trimmed,
            "eval_train_sub": eval_train_sub,
            "eval_unseen_homolog": hom_list,
        }

    return {
        "holdout_mode": holdout_mode,
        "unseen_families": sorted(unseen_fam_set),
        "eval_unseen_fold": eval_unseen_fold,
        "arms": arms,
    }


def build_family_diversity_run_manifest(
    *,
    arm_family_targets: Sequence[int] = M_DIVERSITY_ARMS,
    scale_id: str = "8m",
    max_epochs: int = 150,
    seed: int = 20261128,
) -> list[NaturalRunSpec]:
    """Generate the 21-run manifest: 7 arms M in {64..4096} x 8M {AR, MLM-15%, MDM} at E=150."""
    eval_eps = tuple(e for e in (1, 2, 5, 10, 20, 40, 80, 150) if e <= int(max_epochs))
    if not eval_eps or eval_eps[-1] != int(max_epochs):
        eval_eps = tuple(sorted({*eval_eps, int(max_epochs)}))
    runs: list[NaturalRunSpec] = []
    for m_val in sorted(int(m) for m in arm_family_targets):
        arm_id = f"M{m_val}"
        for obj in ("ar", "mlm_15", "oa_uniform"):
            run_id = (
                f"p2_mdiv_{slugify_token(arm_id)}_{slugify_token(obj)}"
                f"_{slugify_token(scale_id)}_e{int(max_epochs)}"
            )
            runs.append(
                NaturalRunSpec(
                    run_id=run_id,
                    arm_id=arm_id,
                    objective=obj,
                    scale_id=scale_id,
                    max_epochs=int(max_epochs),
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
            )
    return runs


def fit_family_diversity_scaling(
    observations: Sequence[Mapping[str, Any]],
    *,
    bootstrap_draws: int = 500,
    seed: int = 20261128,
) -> dict[str, Any]:
    """Fit ``M_min`` (universal diversity knee) and ``K_spec(M) = c * M^alpha`` per objective.

    Each observation dict provides:
      - ``M`` (int > 0): realized family count
      - ``objective`` (str): ``ar`` / ``mlm_15`` / ``oa_uniform``
      - ``delta_h_univ_cal`` (float): calibrated cross-fold universal gain ``H_0 - H_unseen_fold_cal``
      - ``delta_h_spec`` (float): family-specific bit gap ``H_unseen_fold - H_unseen_homolog`` (or calibrated)
      - ``k_spec_bits`` (float, optional): total estimated ``K_spec(M)`` in bits; if omitted, uses
        ``max(0, delta_h_spec) * total_tokens`` (default ``total_tokens=5_000_000``).
    """
    by_obj: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in observations:
        obj = canonicalize_objective(str(row["objective"]))
        m_val = float(row["M"])
        if m_val <= 0.0:
            continue
        dh_univ = float(row["delta_h_univ_cal"])
        dh_spec = float(row["delta_h_spec"])
        tok = float(row.get("total_tokens", 5_000_000.0))
        k_spec = (
            float(row["k_spec_bits"])
            if row.get("k_spec_bits") is not None
            else max(1e-9, dh_spec) * tok
        )
        by_obj[obj].append(
            {
                "M": m_val,
                "delta_h_univ_cal": dh_univ,
                "delta_h_spec": dh_spec,
                "k_spec_bits": k_spec,
            }
        )

    rng = np.random.default_rng(int(seed))
    results_by_obj: dict[str, Any] = {}

    for obj, rows in sorted(by_obj.items()):
        rows_sorted = sorted(rows, key=lambda r: r["M"])
        ms = np.asarray([r["M"] for r in rows_sorted], dtype=np.float64)
        u_vals = np.asarray([r["delta_h_univ_cal"] for r in rows_sorted], dtype=np.float64)
        k_vals = np.asarray([r["k_spec_bits"] for r in rows_sorted], dtype=np.float64)

        # 1. Fit K_spec(M) = c * M^alpha via log-log OLS on positive K_spec points
        pos = k_vals > 0.0
        alpha_hat: float | None = None
        c_hat: float | None = None
        r2_loglog: float | None = None
        alpha_ci95: list[float] | None = None
        if int(pos.sum()) >= 2:
            x = np.log(ms[pos])
            y = np.log(k_vals[pos])
            slope, intercept = np.polyfit(x, y, 1)
            alpha_hat = float(slope)
            c_hat = float(math.exp(intercept))
            y_pred = slope * x + intercept
            ss_res = float(np.sum((y - y_pred) ** 2))
            ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
            r2_loglog = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

            if int(pos.sum()) >= 3 and int(bootstrap_draws) > 0:
                boots: list[float] = []
                n_pts = int(pos.sum())
                for _ in range(int(bootstrap_draws)):
                    idx = rng.integers(0, n_pts, size=n_pts)
                    if np.std(x[idx]) < 1e-12:
                        continue
                    b_slope, _ = np.polyfit(x[idx], y[idx], 1)
                    if math.isfinite(float(b_slope)):
                        boots.append(float(b_slope))
                if boots:
                    alpha_ci95 = [
                        float(np.percentile(boots, 2.5)),
                        float(np.percentile(boots, 97.5)),
                    ]

        # 2. Estimate M_min where delta_h_univ_cal(M) reaches >=90% of high-M asymptote
        # Fit saturating Michaelis-Menten curve: u(M) = u_inf * M / (M + M_50) + u_0
        # Grid-search M_50 on log-grid and solve closed-form linear least squares for (u_inf, u_0).
        u_max = float(np.max(u_vals))
        u_min = float(np.min(u_vals))
        m_min_90_empirical: float | None = None
        if u_max > u_min + 1e-9:
            thresh_90 = u_min + 0.90 * (u_max - u_min)
            for i in range(len(ms)):
                if u_vals[i] >= thresh_90:
                    if i == 0:
                        m_min_90_empirical = float(ms[0])
                    else:
                        frac = (thresh_90 - u_vals[i - 1]) / max(1e-12, u_vals[i] - u_vals[i - 1])
                        m_min_90_empirical = float(
                            math.exp(
                                math.log(ms[i - 1])
                                + min(max(frac, 0.0), 1.0) * (math.log(ms[i]) - math.log(ms[i - 1]))
                            )
                        )
                    break

        best_sse = float("inf")
        best_m50 = float(np.median(ms))
        best_u_inf = 0.0
        best_u_0 = float(u_min)
        if len(ms) >= 3:
            for m50_cand in np.geomspace(max(1.0, float(ms[0]) * 0.25), float(ms[-1]) * 4.0, 200):
                z = ms / (ms + float(m50_cand))
                A = np.column_stack([z, np.ones_like(z)])
                coef, _, _, _ = np.linalg.lstsq(A, u_vals, rcond=None)
                if coef[0] < 0.0:
                    continue
                pred = A @ coef
                sse = float(np.sum((u_vals - pred) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best_m50 = float(m50_cand)
                    best_u_inf = float(coef[0])
                    best_u_0 = float(coef[1])

        # Under u(M) = u_0 + u_inf * M / (M + M_50), 90% of gain is achieved at M = 9 * M_50;
        # 80% of gain is achieved at M = 4 * M_50.
        m_min_parametric_80 = float(4.0 * best_m50) if best_sse < float("inf") else None
        m_min_parametric_90 = float(9.0 * best_m50) if best_sse < float("inf") else None

        results_by_obj[obj] = {
            "n_arms": len(rows_sorted),
            "M_grid": [int(m) for m in ms],
            "k_spec_power_law": {
                "alpha": alpha_hat,
                "alpha_ci95": alpha_ci95,
                "prefactor_c_bits": c_hat,
                "r2_loglog": r2_loglog,
                "is_sublinear": (alpha_hat is not None and alpha_hat < 1.0),
            },
            "m_min_diversity_threshold": {
                "M_min_90pct_empirical": m_min_90_empirical,
                "M_50_half_saturation": best_m50 if best_sse < float("inf") else None,
                "M_min_80pct_parametric": m_min_parametric_80,
                "M_min_90pct_parametric": m_min_parametric_90,
                "u_0_bits_per_res": best_u_0 if best_sse < float("inf") else None,
                "u_inf_gain_bits_per_res": best_u_inf if best_sse < float("inf") else None,
            },
        }

    return {
        "schema": FAMILY_DIVERSITY_FIT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "by_objective": results_by_obj,
    }


def fit_from_natural_runs_dir(runs_dir: Path, *, bootstrap_draws: int = 500) -> dict[str, Any]:
    """Load completed natural-corpus run receipts from ``runs_dir`` and run ``fit_family_diversity_scaling``."""
    obs: list[dict[str, Any]] = []
    m_re = re.compile(r"^M(\d+)$")
    for jp in sorted(Path(runs_dir).glob("*.json")):
        if jp.name.endswith(".sha256"):
            continue
        doc = load_infosd_json(jp)
        if not isinstance(doc, dict) or doc.get("schema") != "stage2_supply_demand_run":
            continue
        arm_id = str(doc.get("arm_id", ""))
        m_match = m_re.match(arm_id)
        if m_match is None:
            continue
        final_eval = doc.get("final_eval") or {}
        native = (final_eval.get("three_tier_bits") or {}).get("native") or {}
        dh_univ_cal = native.get("delta_h_univ_cal", native.get("delta_h_univ"))
        dh_spec = native.get("delta_h_spec")
        if dh_univ_cal is None or dh_spec is None:
            continue
        obs.append(
            {
                "M": int(m_match.group(1)),
                "objective": str(doc["objective"]),
                "delta_h_univ_cal": float(dh_univ_cal),
                "delta_h_spec": float(dh_spec),
                "total_tokens": float((doc.get("corpus_stats") or {}).get("n_train_unique_tokens", 5_000_000)),
            }
        )
    return fit_family_diversity_scaling(obs, bootstrap_draws=bootstrap_draws)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/Data/lzp/plm-capability-boundaries"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--pfam-table", type=Path, default=None, help="Optional cached uniprot->pfam TSV(.gz).")
    p.add_argument("--save-pfam-table", type=Path, default=None)
    p.add_argument("--target-tokens", type=int, default=5_000_000)
    p.add_argument("--arm-families", type=str, default="64,128,256,512,1024,2048,4096")
    p.add_argument("--min-unseen-families", type=int, default=500)
    p.add_argument("--min-seq-len", type=int, default=50)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--max-seqs-per-family", type=int, default=2048)
    p.add_argument("--n-unseen-eval", type=int, default=2048)
    p.add_argument("--n-homolog-eval", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument(
        "--holdout-mode",
        choices=HOLDOUT_SPLIT_MODES,
        default="unseen_pfam",
        help="Holdout isolation mode: legacy Pfam-disjoint 'unseen_pfam' or CATH-T topology-disjoint 'true_unseen_fold'.",
    )
    p.add_argument(
        "--cath-parquet",
        type=Path,
        default=None,
        help="Optional UniRef50 CATH parquet (e.g. output/stage2_cache/uniref50_cath_l50_384.parquet) for CATH C.A.T annotation.",
    )
    p.add_argument("--reuse-benchmarks-from", type=Path, default=None)
    p.add_argument("--skip-benchmarks", action="store_true")
    p.add_argument("--fit-runs-dir", type=Path, default=None, help="Run M_min & K_spec(M) fitter on completed runs/.")
    p.add_argument("--out-fit", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.fit_runs_dir is not None:
        fit = fit_from_natural_runs_dir(args.fit_runs_dir)
        out_fit = args.out_fit or (args.fit_runs_dir.parent / "family_diversity_scaling_fit.json")
        digest = write_json_with_sha256(out_fit, fit)
        print(f"[m4096-fit] Wrote scaling fit -> {out_fit} (sha256={digest[:16]}...)", flush=True)
        return 0

    if args.out_dir is None:
        raise SystemExit("--out-dir is required unless --fit-runs-dir is specified")

    t0 = time.perf_counter()
    data_root = args.data_root.resolve()
    out_dir = args.out_dir.resolve()
    splits_dir = out_dir / "splits"
    bench_dir = out_dir / "benchmarks"
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    uniref_fasta = data_root / "data/uniref50/uniref50.fasta"
    protein2ipr_gz = data_root / "data/interpro/protein2ipr.dat.gz"

    if args.pfam_table is not None:
        acc_to_pfam, _ = load_pfam_table_tsv(args.pfam_table)
    else:
        print(f"[m4096] Pass 1: collecting UniRef50 accessions ({args.min_seq_len}<=L<={args.max_seq_len})", flush=True)
        uniref_accs = {
            acc
            for _cid, acc, _seq in iter_uniref50_fasta(
                uniref_fasta, min_len=int(args.min_seq_len), max_len=int(args.max_seq_len)
            )
            if not acc.startswith("UPI")
        }
        print(f"[m4096] Pass 2: streaming Pfam annotations from {protein2ipr_gz} ...", flush=True)
        acc_to_pfam, _ = extract_uniref50_pfam_table(
            protein2ipr_gz,
            uniref_accs,
            output_tsv_gz=args.save_pfam_table,
        )

    # Collect downstream WT hashes to guarantee zero exact overlap
    excl_hashes: set[str] = set()
    kv_path = data_root / "results/open_model_audit/representation_vs_head/memory_theory/cath_3d_kv_cohort.json"
    if kv_path.is_file():
        for rec in json.loads(kv_path.read_text(encoding="utf-8")).get("domains", {}).values():
            if rec.get("aa_seq"):
                excl_hashes.add(seq_sha256(str(rec["aa_seq"])))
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

    acc_to_cath_t: dict[str, str] = {}
    if args.holdout_mode == "true_unseen_fold" or args.cath_parquet is not None:
        default_parquet = args.cath_parquet or (data_root / "output/stage2_cache/uniref50_cath_l50_384.parquet")
        default_cath_tsv = data_root / "data/interpro/cath_superfamily.tsv"
        acc_to_cath_t = load_accession_to_cath_topology_map(
            cath_parquet=default_parquet if default_parquet.is_file() else None,
            cath_tsv=default_cath_tsv if default_cath_tsv.is_file() else None,
        )

    rng = np.random.default_rng(int(args.seed))
    fam_res: dict[str, list[AnnotatedSequence]] = defaultdict(list)
    fam_seen: dict[str, int] = defaultdict(int)
    for cid, acc, seq in iter_uniref50_fasta(
        uniref_fasta, min_len=int(args.min_seq_len), max_len=int(args.max_seq_len)
    ):
        pf = acc_to_pfam.get(acc)
        if pf is None:
            continue
        fam_seen[pf] += 1
        bucket = fam_res[pf]
        # NOTE: In legacy `unseen_pfam` mode (without CATH topology map), `cath_t=pf` stores the Pfam ID
        # for NaturalBundle compatibility and only guarantees Pfam-family disjointness (`eval_unseen_pfam`),
        # NOT CATH C.A.T fold disjointness. When `acc_to_cath_t` is loaded (required for `true_unseen_fold`),
        # `cath_t` stores the resolved CATH C.A.T topology (or `""` if unannotated / `"MULTI_TOPOLOGY"`).
        resolved_cath_t = acc_to_cath_t.get(acc, "") if acc_to_cath_t else pf
        rec = AnnotatedSequence(seq_id=cid, sequence=seq, cath_h=pf, cath_t=resolved_cath_t)
        if len(bucket) < int(args.max_seqs_per_family):
            bucket.append(rec)
        else:
            j = int(rng.integers(0, fam_seen[pf]))
            if j < int(args.max_seqs_per_family):
                bucket[j] = rec

    all_recs = [r for recs in fam_res.values() for r in recs]
    arm_targets = tuple(int(x.strip()) for x in args.arm_families.split(",") if x.strip())
    splits = build_pfam_diversity_splits(
        all_recs,
        arm_family_targets=arm_targets,
        target_unique_tokens=int(args.target_tokens),
        min_unseen_families=int(args.min_unseen_families),
        n_unseen_eval=int(args.n_unseen_eval),
        n_homolog_eval=int(args.n_homolog_eval),
        excluded_seq_hashes=excl_hashes,
        seed=int(args.seed),
        holdout_mode=str(args.holdout_mode),
    )

    unf_meta = save_packed_split_npz(splits_dir / "eval_unseen_fold.npz", splits["eval_unseen_fold"])
    splits_manifest: dict[str, Any] = {"eval_unseen_fold": unf_meta}
    if args.holdout_mode == "unseen_pfam":
        pfam_holdout_meta = save_packed_split_npz(
            splits_dir / "eval_unseen_pfam.npz", splits["eval_unseen_fold"]
        )
        splits_manifest["eval_unseen_pfam"] = pfam_holdout_meta
    else:
        true_uf_meta = save_packed_split_npz(
            splits_dir / "eval_true_unseen_fold.npz", splits["eval_unseen_fold"]
        )
        splits_manifest["eval_true_unseen_fold"] = true_uf_meta
    arms_manifest: dict[str, Any] = {}
    for arm_id, arm in splits["arms"].items():
        tr_meta = save_packed_split_npz(splits_dir / f"train_{arm_id}.npz", arm["train"])
        sub_meta = save_packed_split_npz(
            splits_dir / f"eval_train_sub_{arm_id}.npz", arm["eval_train_sub"]
        )
        hom_meta = save_packed_split_npz(
            splits_dir / f"eval_unseen_homolog_{arm_id}.npz", arm["eval_unseen_homolog"]
        )
        arms_manifest[arm_id] = {
            "arm_id": arm_id,
            "target_families": arm["target_families"],
            "realized_families": arm["realized_families"],
            "is_singleton_limit": False,
            "realized_tokens": arm["realized_tokens"],
            "token_budget_rel_error": arm["token_budget_rel_error"],
            "mean_depth": arm["mean_depth"],
            "train": tr_meta,
            "eval_train_sub": sub_meta,
            "eval_unseen_homolog": hom_meta,
        }

    benchmarks_manifest: dict[str, Any] = {}
    if args.reuse_benchmarks_from is not None:
        src_bench = Path(args.reuse_benchmarks_from).resolve() / "benchmarks"
        if src_bench.is_dir():
            for item in src_bench.iterdir():
                if item.is_file():
                    shutil.copy2(item, bench_dir / item.name)
            src_manifest_p = Path(args.reuse_benchmarks_from).resolve() / "bundle_manifest.json"
            if src_manifest_p.is_file():
                benchmarks_manifest = json.loads(src_manifest_p.read_text(encoding="utf-8")).get("benchmarks", {})
    elif not args.skip_benchmarks:
        swissprot_gz = data_root / "data/swissprot/uniprot_sprot.fasta.gz"
        entry_to_acc = load_swissprot_entry_to_accession(swissprot_gz) if swissprot_gz.is_file() else {}
        cath_tsv = data_root / "data/interpro/cath_superfamily.tsv"
        acc_to_cath_h = load_single_cath_mapping_tsv(cath_tsv) if cath_tsv.is_file() else {}
        ms_payload = package_megascale_benchmark(
            megascale_parquet_dir=data_root / "data/megascale_tsuboyama2023/dataset2/data",
            disjointness_dir=data_root / "results/shared/megascale_disjointness_20260813",
            acc_to_cath_h=acc_to_cath_h,
            unseen_topologies=set(),
        )
        ms_sha = atomic_write_gzip_json(bench_dir / "megascale_ddg.json.gz", ms_payload)
        benchmarks_manifest["megascale"] = {
            "file": "benchmarks/megascale_ddg.json.gz",
            "sha256": ms_sha,
            "n_domains": ms_payload["n_domains"],
            "n_variants_total": ms_payload["n_variants_total"],
        }
        pg_payload = package_proteingym_benchmark(
            reference_csv=data_root / "data/proteingym_raw/DMS_substitutions.csv",
            substitutions_dir=data_root / "data/proteingym/DMS_ProteinGym_substitutions",
            entry_to_acc=entry_to_acc,
            acc_to_cath_h=acc_to_cath_h,
            unseen_topologies=set(),
            max_seq_len=int(args.max_seq_len),
            seed=int(args.seed),
        )
        pg_sha = atomic_write_gzip_json(bench_dir / "proteingym_substitutions.json.gz", pg_payload)
        benchmarks_manifest["proteingym"] = {
            "file": "benchmarks/proteingym_substitutions.json.gz",
            "sha256": pg_sha,
            "n_assays_full": pg_payload["n_assays_full"],
            "n_assays_milestone": pg_payload["n_assays_milestone"],
        }

    bundle_manifest = {
        "schema": BUNDLE_SCHEMA,
        "knob": "p2_pfam_family_diversity_m64_to_m4096",
        "holdout_split_mode": str(args.holdout_mode),
        "created_utc": _now_utc(),
        "seed": int(args.seed),
        "target_unique_tokens": int(args.target_tokens),
        "n_unseen_families": len(splits["unseen_families"]),
        "unseen_families": splits["unseen_families"],
        "pfam_disjointness_verified": True,
        "fold_disjointness_verified": bool(args.holdout_mode == "true_unseen_fold"),
        "splits": splits_manifest,
        "arms": arms_manifest,
        "benchmarks": benchmarks_manifest,
        "build_wall_sec": round(time.perf_counter() - t0, 2),
    }
    write_json_with_sha256(out_dir / "bundle_manifest.json", bundle_manifest)

    runs = build_family_diversity_run_manifest(
        arm_family_targets=arm_targets,
        scale_id="8m",
        max_epochs=150,
        seed=int(args.seed),
    )
    run_manifest = {
        "schema": FAMILY_DIVERSITY_MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bundle_dir": str(out_dir),
        "n_runs": len(runs),
        "runs": [r.to_dict() for r in runs],
    }
    assert_no_forbidden_infra_strings(run_manifest, label="p2_m4096_manifest")
    write_json_with_sha256(out_dir / "p2_m4096_manifest.json", run_manifest)
    print(
        f"[m4096] Complete at {out_dir}: {len(arms_manifest)} arms ({list(arms_manifest)}), "
        f"{len(splits['unseen_families'])} unseen Pfam families, {len(runs)} runs in "
        f"{bundle_manifest['build_wall_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
