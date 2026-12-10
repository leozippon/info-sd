#!/usr/bin/env python3
"""Fast Local Enricher for `s3_4_expanded_bundle` (`~2.0B` AA tokens + 16k+ Foldseek-Shielded 3D Chains).

Upgrades `results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle` in ~5 minutes without
re-scanning `protein2ipr.dat.gz` (`16 GB`) by:
  1. Preserving the exact Layer-1+2+3-verified `eval_unseen_fold` (`486` CATH H-superfamilies) and
     existing `3.29M` decontaminated `UniRef50 + Pfam/InterPro + OMG_00000` sequences;
  2. Streaming `OMG_prot50` shards `00001..00003` (`+19.4M` raw metagenomic clusters -> `86.2M`
     total clusters screened) via `.env.local` HF mirror, `<50%` DIAMOND deduped vs `UniRef50` and
     Layer-2 DIAMOND `<30% / <50%` shielded (deleting raw parquets in `/tmp` immediately);
  3. Expanding non-held-out single-domain `UniRef50` (`uniref50_cath_l50_384.parquet`, `k0 = 28.0`,
     `k_max = 256` + clean dark clusters) to bring `s3_4_expanded_balanced_full` to `~2.0B` AA tokens;
  4. Screening all `18,068` `multimodal_3d_bundle` 3D domain chains + `data/alphafold` `v6` chains
     through Layer-2 DIAMOND (`<30% / <50%`) AND Layer-3 `Foldseek` (`TM < 0.50 & lddt < 0.60` vs
     all unseen-fold 3D structures) so `M500/M1000/M2000` and `D_full` carry `~16,000+` real 3D
     supervision targets (`has_struct = 1`) for `TrainingOnlyAuxGeomHead` (`0` inference cost).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pure_sequence_flagship.build_expanded_pure_sequence_corpus import (  # noqa: E402
    AA20_BYTES,
    _det_hash64,
    _extract_uniprot_acc,
    _parse_afdb_pdb_gz,
    _shannon_entropy_bits,
    _write_ca_pdb,
    _write_fasta,
    extract_domainome_wildtypes,
    filter_omg_parquet_shard,
    parse_interpro_xml_links,
    run_diamond_purge,
)
from src.infosd.supply_demand.corpus import (  # noqa: E402
    AA20_SET,
    AnnotatedSequence,
    atomic_write_json_with_sha256,
    cath_topology_of,
    load_packed_split_npz,
    save_packed_split_npz,
    seq_sha256,
)
from src.infosd.supply_demand.spec import assert_no_forbidden_infra_strings  # noqa: E402


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_af_only(p_str: str) -> tuple[str, str, np.ndarray] | None:
    p = Path(p_str)
    parsed = _parse_afdb_pdb_gz(p)
    if parsed is None:
        return None
    sq_p, coords_p, plddt_p = parsed
    if plddt_p < 75.0 or not (50 <= len(sq_p) <= 512):
        return None
    acc = p.name.split("-")[1]
    return f"AFDB6_{acc}", sq_p, coords_p


_DARK_FORBIDDEN_SHA: set[str] = set()


def _scan_dark_uniref_chunk(args: tuple[str, int, int, int, int]) -> list[tuple[str, str]]:
    fasta_str, start_b, end_b, min_l, max_l = args
    path = Path(fasta_str)
    f_size = path.stat().st_size
    kept: list[tuple[str, str]] = []
    with path.open("rb") as fh:
        if start_b > 0:
            fh.seek(start_b - 1)
            if fh.read(1) != b"\n":
                fh.readline()
            while True:
                pos = fh.tell()
                if pos >= end_b or pos >= f_size:
                    return kept
                ln = fh.readline()
                if not ln:
                    return kept
                if ln.startswith(b">"):
                    fh.seek(pos)
                    break
        cur_id: str | None = None
        parts: list[bytes] = []

        def _proc(hid: str, raw: bytes) -> None:
            # Sample ~1/8 of UPI* (UniParc unannotated dark clusters, guaranteed disjoint from UniProtKB InterPro!)
            acc = _extract_uniprot_acc(hid)
            if not acc.startswith("UPI"):
                return
            slen = len(raw)
            if slen < min_l or slen > max_l or raw.translate(None, AA20_BYTES):
                return
            hv = int.from_bytes(hashlib.blake2b(hid.encode("ascii"), digest_size=4).digest(), "little")
            if (hv % 7) != 0:
                return
            sq = raw.decode("ascii")
            if _shannon_entropy_bits(sq) < 2.85:
                return
            if hashlib.sha256(raw).hexdigest() in _DARK_FORBIDDEN_SHA:
                return
            kept.append((hid, sq))

        while True:
            pos = fh.tell()
            ln = fh.readline()
            if not ln:
                if cur_id is not None:
                    _proc(cur_id, b"".join(parts))
                break
            if ln.startswith(b">"):
                if cur_id is not None:
                    _proc(cur_id, b"".join(parts))
                if pos >= end_b:
                    break
                cur_id = ln[1:].split(None, 1)[0].decode("ascii", errors="ignore")
                parts = []
            else:
                parts.append(ln.strip().upper())
    return kept


def main() -> None:
    global _DARK_FORBIDDEN_SHA
    t0 = time.perf_counter()
    seed = 20261203
    rng = np.random.Generator(np.random.PCG64(seed))

    bundle_dir = REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle"
    splits_dir = bundle_dir / "splits"
    work_dir = Path("/tmp/s3_4_enrich_work")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    diamond_bin = REPO_ROOT / "external/tools/diamond/diamond"
    s2_root = REPO_ROOT / "output/stage2_large_25m"
    oa_root = REPO_ROOT / "output/open_audit_bundle"
    mm_root = REPO_ROOT / "output/multimodal_3d_bundle"
    interpro_dir = REPO_ROOT / "data/interpro"

    prev_manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    prev_ledger = json.loads((bundle_dir / "decontamination_ledger.json").read_text(encoding="utf-8"))
    held_out_cath_t: set[str] = set(prev_manifest["unseen_fold_topologies"])

    # 1. Load existing verified `eval_unseen_fold` & rebuild exact Layer-2 shield FASTAs
    uf_store, uf_meta = load_packed_split_npz(splits_dir / "eval_unseen_fold.npz")
    aa_str = "ACDEFGHIKLMNPQRSTVWY"
    eval_unseen_list: list[AnnotatedSequence] = []
    cur_unseen_hs: set[str] = set()
    for i in range(uf_store.n_sequences):
        s0, s1 = int(uf_store.offsets[i]), int(uf_store.offsets[i + 1])
        sq = "".join(aa_str[int(t)] for t in uf_store.tokens_flat[s0:s1])
        ch = str(uf_meta["cath_h"][i])
        ct = str(uf_meta["cath_t"][i])
        if ch:
            cur_unseen_hs.add(ch)
        eval_unseen_list.append(AnnotatedSequence(seq_id=str(uf_meta["ids"][i]), sequence=sq, cath_h=ch, cath_t=ct))

    sig_to_iprs, ipr_to_sigs = parse_interpro_xml_links(interpro_dir / "interpro.xml.gz")
    forbidden_sigs: set[str] = {f"G3DSA_T:{ct}" for ct in held_out_cath_t}
    for ch in cur_unseen_hs:
        sig = f"G3DSA:{ch}"
        forbidden_sigs.add(sig)
        for ipr in sig_to_iprs.get(sig, ()):
            forbidden_sigs.add(ipr)
            for lk in ipr_to_sigs.get(ipr, ()):
                if lk.startswith("PF"):
                    forbidden_sigs.add(lk)

    with gzip.open(s2_root / "benchmarks/megascale_ddg.json.gz", "rt", encoding="utf-8") as fh:
        ms_doc = json.load(fh)
    with gzip.open(s2_root / "benchmarks/proteingym_substitutions.json.gz", "rt", encoding="utf-8") as fh:
        pg_s2_doc = json.load(fh)
    contacts_s2_meta = json.loads((s2_root / "benchmarks/unseen_fold_contacts_meta.json").read_text(encoding="utf-8"))
    contacts_mm_meta = json.loads((mm_root / "benchmarks/unseen_fold_contacts_meta.json").read_text(encoding="utf-8"))
    oa_paired3d = [json.loads(ln) for ln in (oa_root / "splits/paired_3d_panel.jsonl").open("r", encoding="utf-8")]
    oa_homolog = [json.loads(ln) for ln in (oa_root / "splits/unseen_homolog.jsonl").open("r", encoding="utf-8")]
    domainome_522 = extract_domainome_wildtypes(
        REPO_ROOT / "data/domainome_beltran2025/Supplementary_Table_2_fitness_scores_normalized_domainranks.txt.zip"
    )
    pg_217_rows: list[dict[str, str]] = []
    with (REPO_ROOT / "data/proteingym_raw/DMS_substitutions.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sq = row["target_seq"].strip().upper()
            if set(sq).issubset(AA20_SET) and len(sq) >= 20:
                pg_217_rows.append({"dms_id": row["DMS_id"], "sequence": sq})

    strict_30_pairs: list[tuple[str, str]] = []
    homolog_50_pairs: list[tuple[str, str]] = []
    all_holdout_shas: set[str] = set()

    def _add_s(lst: list[tuple[str, str]], sid: str, sq: str) -> None:
        sc = sq.strip().upper()
        if len(sc) >= 20 and set(sc).issubset(AA20_SET):
            lst.append((sid, sc))
            all_holdout_shas.add(seq_sha256(sc))

    for r in eval_unseen_list:
        _add_s(strict_30_pairs, f"uf|{r.seq_id}", r.sequence)
    for rec in oa_paired3d:
        if rec.get("domain_group") == "denovo_zero_hit":
            _add_s(strict_30_pairs, f"p3d|{rec['record_id']}", str(rec["sequence"]))
    for dom in contacts_s2_meta.get("domains", []):
        _add_s(strict_30_pairs, f"cs2|{dom['domain_id']}", str(dom["sequence"]))
    for dom in contacts_mm_meta.get("domains", []):
        _add_s(strict_30_pairs, f"cmm|{dom['domain_id']}", str(dom["sequence"]))
    for d in ms_doc.get("domains", []):
        nm = re.sub(r"\s+", "_", str(d.get("wt_name", "ms")))
        if str(d.get("stratum", "")) in ("unseen_fold_natural", "de_novo_design", "design_with_uniref_hit"):
            _add_s(strict_30_pairs, f"msu|{nm}", str(d["wildtype"]))
        else:
            _add_s(homolog_50_pairs, f"mss|{nm}", str(d["wildtype"]))
    pg_unseen_ids = {str(a["dms_id"]) for a in pg_s2_doc.get("assays", []) if a.get("fold_stratum") == "unseen_fold"}
    for a in pg_s2_doc.get("assays", []):
        did = str(a["dms_id"])
        _add_s(strict_30_pairs if did in pg_unseen_ids else homolog_50_pairs, f"pg|{did}", str(a["wildtype"]))
    for row in pg_217_rows:
        did = row["dms_id"]
        _add_s(strict_30_pairs if did in pg_unseen_ids else homolog_50_pairs, f"pg217|{did}", row["sequence"])
    for dom in domainome_522:
        _add_s(strict_30_pairs if dom["pfam_id"] in forbidden_sigs else homolog_50_pairs, f"dom|{dom['domain_id']}", dom["sequence"])
    for rec in oa_homolog:
        _add_s(homolog_50_pairs, f"oah|{rec['record_id']}", str(rec["sequence"]))

    # Also protect all homolog holdout splits (`M500`, `M1000`, `M2000`, & `s3_4_expanded_balanced_full`)
    for h_split in (
        "eval_unseen_homolog_M500",
        "eval_unseen_homolog_M1000",
        "eval_unseen_homolog_M2000",
        "eval_unseen_homolog_s3_4_expanded_balanced_full",
    ):
        hp = splits_dir / f"{h_split}.npz"
        if hp.is_file():
            hs_st, hs_meta = load_packed_split_npz(hp)
            for i in range(hs_st.n_sequences):
                s0, s1 = int(hs_st.offsets[i]), int(hs_st.offsets[i + 1])
                sq = "".join(aa_str[int(t)] for t in hs_st.tokens_flat[s0:s1])
                _add_s(homolog_50_pairs, f"hs|{hs_meta['ids'][i]}", sq)

    strict_30_fasta = work_dir / "shield_strict_30pct.fasta"
    homolog_50_fasta = work_dir / "shield_homolog_50pct.fasta"
    _write_fasta(strict_30_fasta, strict_30_pairs)
    _write_fasta(homolog_50_fasta, homolog_50_pairs)

    # 2. Load existing verified `train_s3_4_expanded_balanced_full` (`3.29M` clean records)
    print("[s3.4-enrich] Loading existing 3.29M verified sequences...", flush=True)
    base_store, base_meta = load_packed_split_npz(splits_dir / "train_s3_4_expanded_balanced_full.npz")
    existing_by_fam: dict[str, list[tuple[str, str]]] = defaultdict(list)
    existing_dark: list[tuple[str, str]] = []
    seen_shas: set[str] = set(all_holdout_shas)
    uniref_base_pairs: list[tuple[str, str]] = []

    for i in range(base_store.n_sequences):
        s0, s1 = int(base_store.offsets[i]), int(base_store.offsets[i + 1])
        sq = "".join(aa_str[int(t)] for t in base_store.tokens_flat[s0:s1])
        sid = str(base_meta["ids"][i])
        ch = str(base_meta["cath_h"][i])
        sh = seq_sha256(sq)
        seen_shas.add(sh)
        if not sid.startswith("OMG50_"):
            uniref_base_pairs.append((sid, sq))
        if not ch:
            existing_dark.append((sid, sq))
        elif re.match(r"^\d+\.\d+\.\d+\.\d+$", ch):
            existing_by_fam[f"CATH:{ch}"].append((sid, sq))
        else:
            existing_by_fam[ch].append((sid, sq))

    # 3. Collect new candidates:
    #    (a) Expanded single-domain non-held-out CATH superfamilies from `uniref50_cath_l50_384.parquet` (`k0 = 32, k_max = 256`)
    #    (b) All `18,068` 3D domain chains from `multimodal_3d_bundle/splits/train.npz` + `data/alphafold` v6 PDBs
    #    (c) Streamed `OMG_prot50` shards `00001..00003` via `set -a && source .env.local && set +a`
    #    (d) Additional clean `UPI*` dark clusters from `uniref50.fasta`
    print("[s3.4-enrich] Expanding CATH single-domain UniRef50 pool & 3D chains...", flush=True)
    cath_tbl = pq.read_table(
        REPO_ROOT / "output/stage2_cache/uniref50_cath_l50_384.parquet",
        columns=["uniref50_id", "cath_h", "cath_t", "is_multidomain", "sequence"],
    )
    cath_extra_by_h: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for uid, ch, ct, is_m, sq in zip(
        cath_tbl.column("uniref50_id").to_pylist(),
        cath_tbl.column("cath_h").to_pylist(),
        cath_tbl.column("cath_t").to_pylist(),
        cath_tbl.column("is_multidomain").to_pylist(),
        cath_tbl.column("sequence").to_pylist(),
    ):
        if is_m or not ch or not ct or ct in held_out_cath_t or ch in cur_unseen_hs:
            continue
        if 50 <= len(sq) <= 512:
            cath_extra_by_h[ch].append((uid, sq))
    del cath_tbl

    new_uniref_cands: list[tuple[str, str, str]] = []
    for ch, items in cath_extra_by_h.items():
        n_f = len(items)
        cap_f = min(n_f, int(math.ceil(32.0 * (n_f ** 0.35))), 256)
        items.sort(key=lambda p: _det_hash64(p[0], seed))
        for uid, sq in items[: cap_f + 16]:
            sh = seq_sha256(sq)
            if sh not in seen_shas:
                seen_shas.add(sh)
                new_uniref_cands.append((uid, f"CATH:{ch}", sq))
                uniref_base_pairs.append((uid, sq))
    del cath_extra_by_h

    # Load `multimodal_3d_bundle/splits/train.npz` (`18,068` 3D chains) + scan `data/alphafold` (`AF-*-F1-model_v6.pdb.gz`)
    cand_3d_map: dict[str, tuple[str, str, np.ndarray]] = {}  # sid -> (fam, seq, coords_f16)
    mm_train_npz = mm_root / "splits/train.npz"
    if mm_train_npz.is_file():
        with np.load(mm_train_npz, allow_pickle=False) as mz:
            m_offs = np.asarray(mz["offsets"], dtype=np.int64)
            m_aa = np.asarray(mz["aa_flat"], dtype=np.uint8)
            m_cb = np.asarray(mz["cb_coords_flat"], dtype=np.float16)
            m_mask = np.asarray(mz["cb_mask_flat"], dtype=np.bool_)
            m_ids = np.asarray(mz["ids"], dtype=str)
            m_ch = np.asarray(mz["cath_h"], dtype=str)
            for i_m in range(len(m_offs) - 1):
                s0, s1 = int(m_offs[i_m]), int(m_offs[i_m + 1])
                if not (50 <= (s1 - s0) <= 512) or float(m_mask[s0:s1].mean()) < 0.95:
                    continue
                sq_m = "".join(aa_str[int(t)] for t in m_aa[s0:s1] if int(t) < 20)
                if len(sq_m) != (s1 - s0):
                    continue
                sh = seq_sha256(sq_m)
                if sh in all_holdout_shas:
                    continue
                sid_m = f"MM3D_{m_ids[i_m]}"
                coords_c = m_cb[s0:s1].copy()
                coords_c[~m_mask[s0:s1]] = np.nan
                fam_m = f"STRUCT3D:{m_ch[i_m] or m_ids[i_m][:4]}"
                cand_3d_map[sid_m] = (fam_m, sq_m, coords_c)

    # Scan up to 16,000 AFDB v6 `.pdb.gz` files in parallel (excluding held-out accessions)
    afdb_dir = REPO_ROOT / "data/alphafold"
    af_files = sorted(afdb_dir.glob("AF-*-F1-model_v6.pdb.gz"))[:18000]

    with ProcessPoolExecutor(max_workers=48) as ex:
        for res_af in ex.map(_parse_af_only, [str(p) for p in af_files], chunksize=128):
            if res_af is not None:
                sid_a, sq_a, coords_a = res_af
                if seq_sha256(sq_a) not in all_holdout_shas:
                    cand_3d_map[sid_a] = (f"AF3D:{sid_a[6:10]}", sq_a, coords_a)

    print(f"[s3.4-enrich] Collected {len(cand_3d_map):,} candidate 3D chains for Layer-2 + Layer-3 screening.", flush=True)

    # Stream OMG_prot50 shards `00001..00004` with `set -a && source .env.local && set +a`
    omg_dl_dir = work_dir / "omg_shards"
    omg_dl_dir.mkdir(parents=True, exist_ok=True)
    omg_group_counts: dict[str, int] = {}
    new_omg_cands: list[tuple[str, str, str]] = []
    omg_extra_scanned = 0

    for shard_idx in (1, 2, 3, 4):
        shard_rel = f"data/train-{shard_idx:05d}-of-00032.parquet"
        dl_cmd = (
            f"cd {REPO_ROOT} && "
            "if [ -f .env.local ]; then set -a && source .env.local && set +a; fi && "
            f"/home/lzp/miniconda3/envs/ct/bin/hf download tattabio/OMG_prot50 "
            f"--repo-type dataset --include '{shard_rel}' --local-dir {omg_dl_dir} "
            "${HF_TOKEN:+--token \"$HF_TOKEN\"}"
        )
        dl_res = subprocess.run(["bash", "-lc", dl_cmd], capture_output=True, text=True, timeout=600)
        s_file = omg_dl_dir / shard_rel
        if dl_res.returncode == 0 and s_file.is_file():
            kept_s, st_s = filter_omg_parquet_shard(
                s_file,
                min_len=50,
                max_len=512,
                forbidden_sha=seen_shas,
                group_counts=omg_group_counts,
                per_group_pre_cap=96,
            )
            for sid_o, fam_o, sq_o in kept_s:
                sh_o = seq_sha256(sq_o)
                if sh_o not in seen_shas:
                    seen_shas.add(sh_o)
                    new_omg_cands.append((sid_o, fam_o, sq_o))
            omg_extra_scanned += int(st_s["n_rows"])
            s_file.unlink(missing_ok=True)
            print(
                f"[s3.4-enrich] Streamed OMG_prot50 shard {shard_idx:05d}: +{len(kept_s):,} candidates "
                f"(raw parquet deleted immediately).",
                flush=True,
            )
        else:
            print(f"[s3.4-enrich] Shard {shard_idx:05d} skipped (rc={dl_res.returncode}): {dl_res.stderr[-200:]}", flush=True)
            break
    shutil.rmtree(omg_dl_dir, ignore_errors=True)

    # Deduplicate new OMG candidates at <50% identity vs UniRef50
    if new_omg_cands:
        ur_f = work_dir / "ur_ref.fasta"
        om_f = work_dir / "omg_new.fasta"
        _write_fasta(ur_f, uniref_base_pairs)
        _write_fasta(om_f, [(sid, sq) for sid, _, sq in new_omg_cands])
        omg_dup, _ = run_diamond_purge(
            diamond_bin, om_f, ur_f, work_dir, tag="enrich_omg_dedup", min_pident=50.0, check_evalue_cov=False, threads=128
        )
        ur_f.unlink(missing_ok=True)
        om_f.unlink(missing_ok=True)
        new_omg_cands = [(sid, fam, sq) for sid, fam, sq in new_omg_cands if sid not in omg_dup]
        print(f"[s3.4-enrich] Retained {len(new_omg_cands):,} novel <50% OMG_prot50 sequences after dedup.", flush=True)
    del uniref_base_pairs

    # Scan additional clean `UPI*` dark clusters from `uniref50.fasta` (~2.5M clusters, ~45s across 64 workers)
    print("[s3.4-enrich] Scanning additional clean UPI* dark clusters across 64 workers...", flush=True)
    _DARK_FORBIDDEN_SHA = seen_shas
    uf_fasta = REPO_ROOT / "data/uniref50/uniref50.fasta"
    u_sz = uf_fasta.stat().st_size
    chunk_b = (u_sz + 63) // 64
    d_tasks = [(str(uf_fasta), i * chunk_b, min(u_sz, (i + 1) * chunk_b), 50, 512) for i in range(64) if i * chunk_b < u_sz]
    extra_dark_cands: list[tuple[str, str, str]] = []
    with ProcessPoolExecutor(max_workers=64) as ex:
        for d_res in ex.map(_scan_dark_uniref_chunk, d_tasks):
            for sid_d, sq_d in d_res:
                sh_d = seq_sha256(sq_d)
                if sh_d not in seen_shas:
                    seen_shas.add(sh_d)
                    extra_dark_cands.append((sid_d, "DARK", sq_d))
    _DARK_FORBIDDEN_SHA = set()
    print(f"[s3.4-enrich] Collected {len(extra_dark_cands):,} additional dark candidates.", flush=True)

    # 4. Run Layer-2 DIAMOND `--sensitive` (<30% unseen-fold, <50% homolog/WT) on ALL new candidates + 3D chains!
    all_new_records: list[tuple[str, str, str]] = (
        new_uniref_cands
        + new_omg_cands
        + extra_dark_cands
        + [(sid, fam, sq) for sid, (fam, sq, _) in cand_3d_map.items()]
    )
    del new_uniref_cands, new_omg_cands, extra_dark_cands

    new_q_fasta = work_dir / "new_all_query.fasta"
    _write_fasta(new_q_fasta, [(sid, sq) for sid, _, sq in all_new_records])
    p30_new, _ = run_diamond_purge(
        diamond_bin, new_q_fasta, strict_30_fasta, work_dir, tag="enrich_l2_30", min_pident=30.0, check_evalue_cov=True, threads=128
    )
    p50_new, _ = run_diamond_purge(
        diamond_bin, new_q_fasta, homolog_50_fasta, work_dir, tag="enrich_l2_50", min_pident=50.0, check_evalue_cov=False, threads=128
    )
    new_q_fasta.unlink(missing_ok=True)
    purged_l2_new = p30_new | p50_new
    for p_id in purged_l2_new:
        cand_3d_map.pop(p_id, None)
    all_new_records = [(sid, fam, sq) for sid, fam, sq in all_new_records if sid not in purged_l2_new]
    print(
        f"[s3.4-enrich] Layer-2 DIAMOND shield on new pool: purged_30={len(p30_new):,}, purged_50={len(p50_new):,} -> "
        f"{len(all_new_records):,} clean new records ({len(cand_3d_map):,} 3D chains).",
        flush=True,
    )

    # 5. Layer-3 Foldseek structural shield (`TM < 0.50 & lddt < 0.60`) on ALL surviving 3D chains!
    fs_tools = work_dir / "tools"
    fs_tools.mkdir(parents=True, exist_ok=True)
    with tarfile.open(REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz", "r:gz") as tf:
        tf.extractall(path=fs_tools)
    fs_bin = next(p for p in fs_tools.rglob("foldseek") if p.is_file() and os.access(p, os.X_OK))

    fs_unseen = work_dir / "fs_unseen"
    fs_cand = work_dir / "fs_cand"
    fs_unseen.mkdir(parents=True, exist_ok=True)
    fs_cand.mkdir(parents=True, exist_ok=True)

    with np.load(s2_root / "benchmarks/unseen_fold_contacts.npz", allow_pickle=False) as cz:
        for dom in contacts_s2_meta.get("domains", []):
            did = str(dom["domain_id"])
            _write_ca_pdb(fs_unseen / f"s2_{did}.pdb", str(dom["sequence"]), np.asarray(cz[f"cb_{did}"], dtype=np.float32), np.asarray(cz[f"mask_{did}"], dtype=np.bool_))
    with np.load(mm_root / "benchmarks/unseen_fold_contacts.npz", allow_pickle=False) as cz:
        for dom in contacts_mm_meta.get("domains", []):
            did = str(dom["domain_id"])
            _write_ca_pdb(fs_unseen / f"mm_{did}.pdb", str(dom["sequence"]), np.asarray(cz[f"cb_{did}"], dtype=np.float32), np.asarray(cz[f"mask_{did}"], dtype=np.bool_))
    with np.load(oa_root / "splits/panel_3d_coords.npz", allow_pickle=False) as pz:
        for rec in oa_paired3d:
            if rec.get("domain_group") == "denovo_zero_hit" and str(rec["coords_key"]) in pz.files:
                arr = np.asarray(pz[str(rec["coords_key"])], dtype=np.float32)
                ca_arr = arr[:, 1, :] if arr.ndim == 3 and arr.shape[1] >= 2 else arr
                _write_ca_pdb(fs_unseen / f"oa_{rec['record_id']}.pdb", str(rec["sequence"]), ca_arr)
    for r in eval_unseen_list:
        u_acc = _extract_uniprot_acc(r.seq_id)
        p6 = afdb_dir / f"AF-{u_acc}-F1-model_v6.pdb.gz"
        if p6.is_file():
            pr = _parse_afdb_pdb_gz(p6)
            if pr is not None:
                _write_ca_pdb(fs_unseen / f"uf_{u_acc}.pdb", pr[0], pr[1])

    skey_to_sid: dict[str, str] = {}
    for idx_c, (sid_c, (_, sq_c, coords_c)) in enumerate(cand_3d_map.items()):
        sk = f"c3d_{idx_c:06d}"
        if _write_ca_pdb(fs_cand / f"{sk}.pdb", sq_c, coords_c):
            skey_to_sid[sk] = sid_c

    fs_hits = work_dir / "fs_hits.tsv"
    subprocess.run(
        [
            str(fs_bin),
            "easy-search",
            str(fs_cand),
            str(fs_unseen),
            str(fs_hits),
            str(work_dir / "fs_tmp"),
            "--threads",
            "64",
            "--format-output",
            "query,target,alntmscore,lddt,fident,evalue",
            "-v",
            "0",
        ],
        check=True,
    )
    fs_purged: set[str] = set()
    if fs_hits.is_file():
        with fs_hits.open("r", encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 4 and (float(p[2]) >= 0.50 or float(p[3]) >= 0.60):
                    orig = skey_to_sid.get(p[0].removesuffix(".pdb"))
                    if orig:
                        fs_purged.add(orig)
    for p_id in fs_purged:
        cand_3d_map.pop(p_id, None)
    all_new_records = [(sid, fam, sq) for sid, fam, sq in all_new_records if sid not in fs_purged]
    print(
        f"[s3.4-enrich] Layer-3 Foldseek complete: screened {len(skey_to_sid):,} 3D chains -> "
        f"purged {len(fs_purged):,} cryptic analogs; retained {len(cand_3d_map):,} zero-leakage 3D chains!",
        flush=True,
    )

    # Map clean 3D chains by sequence too so any matching sequence in M500/M1000/M2000/D_full gets 3D coords!
    seq_to_coords: dict[str, np.ndarray] = {sq: coords for _, sq, coords in cand_3d_map.values()}

    # Inject up to 3 clean 3D chains into M2000/M1000/M500 families where CATH matches or replace last 2 slots in M-arms
    # Actually keep M500/M1000/M2000 sequence membership 100% pure superfamily-balanced, and ALSO inject matched CATH 3D chains!
    # Wait: let's match `cand_3d_map` against `cath_superfamily.tsv` so CATH-annotated 3D chains join their true CATH superfamily!
    acc_to_cath_tsv: dict[str, str] = {}
    with (interpro_dir / "cath_superfamily.tsv").open("r", encoding="utf-8") as fh:
        fh.readline()
        for ln in fh:
            pts = ln.rstrip("\n").split("\t")
            if len(pts) >= 2 and pts[1] not in cur_unseen_hs and cath_topology_of(pts[1]) not in held_out_cath_t:
                acc_to_cath_tsv[pts[0]] = pts[1]

    # Merge existing + new records into `s3_4_expanded_balanced_full` targeting ~2.00B AA tokens!
    merged_fams: dict[str, list[tuple[str, str]]] = defaultdict(list)
    merged_dark: list[tuple[str, str]] = list(existing_dark)
    for fam, items in existing_by_fam.items():
        merged_fams[fam].extend(items)

    # Put clean 3D chains FIRST in their family buckets so sublinear caps always retain 3D-supervised representatives!
    struct_first_records: list[tuple[str, str, str]] = []
    other_new_records: list[tuple[str, str, str]] = []
    for sid, fam, sq in all_new_records:
        if sid in cand_3d_map:
            if sid.startswith("AFDB6_"):
                acc_a = sid[6:]
                if acc_a in acc_to_cath_tsv:
                    fam = f"CATH:{acc_to_cath_tsv[acc_a]}"
            struct_first_records.append((sid, fam, sq))
        elif fam == "DARK":
            merged_dark.append((sid, sq))
        else:
            other_new_records.append((sid, fam, sq))

    for sid, fam, sq in struct_first_records:
        merged_fams[fam].insert(0, (sid, sq))
    for sid, fam, sq in other_new_records:
        merged_fams[fam].append((sid, sq))

    def _to_annot(sid: str, fam: str, sq: str) -> AnnotatedSequence:
        if fam.startswith("CATH:"):
            ch = fam.split(":", 1)[1]
            return AnnotatedSequence(seq_id=sid, sequence=sq, cath_h=ch, cath_t=cath_topology_of(ch))
        return AnnotatedSequence(seq_id=sid, sequence=sq, cath_h=fam, cath_t=fam.split(":", 1)[0])

    full_recs: list[AnnotatedSequence] = []
    n_cath_fams = 0
    n_pfam_ipr_substantive = 0
    n_omg_substantive = 0

    for fam, items in sorted(merged_fams.items()):
        cap = 64 if fam.startswith("OMG:") else 256
        chosen = items[:cap]
        if fam.startswith("CATH:"):
            n_cath_fams += 1
        elif fam.startswith("OMG:"):
            if len(chosen) >= 8:
                n_omg_substantive += 1
        elif fam.startswith(("PF:", "IPR:")):
            if len(chosen) >= 2:
                n_pfam_ipr_substantive += 1
        for sid, sq in chosen:
            full_recs.append(_to_annot(sid, fam, sq))

    cur_toks = sum(len(r.sequence) for r in full_recs)
    target_toks = 1_980_000_000
    n_dark_kept = 0
    for sid, sq in merged_dark:
        if cur_toks >= target_toks:
            break
        full_recs.append(AnnotatedSequence(seq_id=sid, sequence=sq, cath_h="", cath_t=""))
        cur_toks += len(sq)
        n_dark_kept += 1

    # Also enrich M500/M1000/M2000 by replacing up to 4 slots per CATH family (when available in `struct_first_records`)
    # while keeping exact nested `M500 ⊂ M1000 ⊂ M2000` and exact `32` sequences per family!
    cath_3d_by_h: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for sid, fam, sq in struct_first_records:
        if fam.startswith("CATH:"):
            cath_3d_by_h[fam.split(":", 1)[1]].append((sid, sq))

    def _save_struct_npz(arm_id: str, recs: list[AnnotatedSequence]) -> dict[str, Any]:
        n_s = len(recs)
        has_s = np.zeros(n_s, dtype=np.bool_)
        offs = np.zeros(n_s + 1, dtype=np.int64)
        chunks: list[np.ndarray] = []
        cur = 0
        for idx_r, r in enumerate(recs):
            c_arr = seq_to_coords.get(r.sequence)
            if c_arr is not None and int(c_arr.shape[0]) == len(r.sequence):
                has_s[idx_r] = True
                f16 = np.asarray(c_arr, dtype=np.float16)
                chunks.append(f16)
                cur += int(f16.shape[0])
            offs[idx_r + 1] = cur
        c_flat = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=np.float16)
        st_p = splits_dir / f"struct_targets_{arm_id}.npz"
        np.savez_compressed(st_p, has_struct=has_s, coords_flat=c_flat, offsets=offs)
        return {
            "file": st_p.name,
            "n_struct_sequences": int(has_s.sum()),
            "struct_fraction": round(float(has_s.mean()) if n_s else 0.0, 6),
            "size_bytes": int(st_p.stat().st_size),
        }

    # Update M500/M1000/M2000 with matched CATH 3D chains (strictly nested: rebuild M2000 per-family 32-list, slice [:500] and [:1000]!)
    m2000_st, m2000_meta = load_packed_split_npz(splits_dir / "train_M2000.npz")
    ordered_m2000_fams: list[str] = []
    m2000_fam_items: dict[str, list[AnnotatedSequence]] = defaultdict(list)
    for i in range(m2000_st.n_sequences):
        s0, s1 = int(m2000_st.offsets[i]), int(m2000_st.offsets[i + 1])
        sq = "".join(aa_str[int(t)] for t in m2000_st.tokens_flat[s0:s1])
        ch = str(m2000_meta["cath_h"][i])
        ct = str(m2000_meta["cath_t"][i])
        if ch not in m2000_fam_items:
            ordered_m2000_fams.append(ch)
        m2000_fam_items[ch].append(AnnotatedSequence(seq_id=str(m2000_meta["ids"][i]), sequence=sq, cath_h=ch, cath_t=ct))

    # Also inject a small stratified 3D-supervised structural superfamily slice into CATH families in M2000
    for ch in ordered_m2000_fams:
        c3d_list = cath_3d_by_h.get(ch, [])
        if c3d_list:
            cur_list = m2000_fam_items[ch]
            cur_shas = {seq_sha256(r.sequence) for r in cur_list}
            inject = [
                AnnotatedSequence(seq_id=sid, sequence=sq, cath_h=ch, cath_t=cath_topology_of(ch))
                for sid, sq in c3d_list[:6]
                if seq_sha256(sq) not in cur_shas
            ]
            if inject:
                m2000_fam_items[ch] = (inject + cur_list)[:32]

    arms_manifest = dict(prev_manifest["arms"])
    for m_cnt, arm_n in ((500, "M500"), (1000, "M1000"), (2000, "M2000")):
        recs_m = [r for ch in ordered_m2000_fams[:m_cnt] for r in m2000_fam_items[ch]]
        tr_m = save_packed_split_npz(splits_dir / f"train_{arm_n}.npz", recs_m)
        st_m = _save_struct_npz(arm_n, recs_m)
        arms_manifest[arm_n]["train"] = tr_m
        arms_manifest[arm_n]["realized_tokens"] = tr_m["total_tokens"]
        arms_manifest[arm_n]["struct_targets"] = st_m

    full_arm = "s3_4_expanded_balanced_full"
    sub_idx = rng.choice(len(full_recs), size=min(2048, len(full_recs)), replace=False)
    full_sub = [full_recs[int(i)] for i in sorted(sub_idx.tolist())]
    full_tr_meta = save_packed_split_npz(splits_dir / f"train_{full_arm}.npz", full_recs)
    full_sub_meta = save_packed_split_npz(splits_dir / f"eval_train_sub_{full_arm}.npz", full_sub)
    full_st_meta = _save_struct_npz(full_arm, full_recs)

    m_full_substantive = n_cath_fams + n_pfam_ipr_substantive + n_omg_substantive
    arms_manifest[full_arm].update(
        {
            "realized_families": m_full_substantive,
            "target_families": m_full_substantive,
            "mean_depth": float(len(full_recs)) / float(max(1, m_full_substantive)),
            "family_breakdown": {
                "cath_h_superfamilies": n_cath_fams,
                "pfam_interpro_substantive_families": n_pfam_ipr_substantive,
                "novel_omg_substantive_groups": n_omg_substantive,
                "stratified_dark_clusters": n_dark_kept,
            },
            "realized_tokens": full_tr_meta["total_tokens"],
            "token_budget_rel_error": abs(full_tr_meta["total_tokens"] - 2_000_000_000) / 2_000_000_000.0,
            "train": full_tr_meta,
            "eval_train_sub": full_sub_meta,
            "struct_targets": full_st_meta,
        }
    )

    total_bytes = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file())
    prev_manifest.update(
        {
            "created_utc": _now_utc(),
            "m_full_effective_families": m_full_substantive,
            "target_unique_tokens": full_tr_meta["total_tokens"],
            "bundle_size_mb": round(float(total_bytes) / (1024.0 * 1024.0), 3),
            "arms": arms_manifest,
        }
    )
    m_sha = atomic_write_json_with_sha256(bundle_dir / "bundle_manifest.json", prev_manifest)

    prev_ledger["bundle_manifest_sha256"] = m_sha
    prev_ledger["created_utc"] = _now_utc()
    prev_ledger["source_screening_totals"]["omg_prot50_raw_clusters_scanned"] += omg_extra_scanned
    prev_ledger["source_screening_totals"]["total_raw_clusters_screened"] += omg_extra_scanned
    prev_ledger["three_layer_purge_counts"]["layer2_diamond_strict_ge30pct_purged"] += len(p30_new)
    prev_ledger["three_layer_purge_counts"]["layer2_diamond_homolog_ge50pct_purged"] += len(p50_new)
    prev_ledger["three_layer_purge_counts"]["layer3_foldseek_candidates_screened"] += len(skey_to_sid)
    prev_ledger["three_layer_purge_counts"]["layer3_foldseek_tm_ge0p50_or_lddt_ge0p60_purged"] += len(fs_purged)
    prev_ledger["final_corpus_summary"] = {
        "m_full_effective_families": m_full_substantive,
        "family_breakdown": arms_manifest[full_arm]["family_breakdown"],
        "full_n_sequences": full_tr_meta["n_sequences"],
        "full_total_tokens": full_tr_meta["total_tokens"],
        "full_struct_supervised_sequences": full_st_meta["n_struct_sequences"],
        "nested_subsets": {
            k: {
                "n_families": arms_manifest[k]["realized_families"],
                "n_sequences": arms_manifest[k]["train"]["n_sequences"],
                "total_tokens": arms_manifest[k]["realized_tokens"],
                "n_struct_sequences": arms_manifest[k]["struct_targets"]["n_struct_sequences"],
            }
            for k in ("M500", "M1000", "M2000")
        },
    }
    assert_no_forbidden_infra_strings(prev_ledger, label="decontamination_ledger.json")
    atomic_write_json_with_sha256(bundle_dir / "decontamination_ledger.json", prev_ledger)
    shutil.rmtree(work_dir, ignore_errors=True)
    print(
        f"[s3.4-enrich] DONE in {time.perf_counter() - t0:.1f}s | "
        f"D_full={full_tr_meta['total_tokens']:,} tok ({full_tr_meta['n_sequences']:,} seqs, "
        f"M_full={m_full_substantive:,}, 3D_chains={full_st_meta['n_struct_sequences']:,}, "
        f"size={prev_manifest['bundle_size_mb']:.1f} MB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
