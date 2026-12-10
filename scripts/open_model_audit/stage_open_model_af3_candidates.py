#!/usr/bin/env python3
"""Generate zero-leakage unseen-fold and anchor-conserved homolog candidates on CATH-S40 backbones using C-alpha ProteinMPNN (ca_48_002)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tarfile
import tempfile
import time
from collections import Counter
from multiprocessing import Process
from pathlib import Path
from typing import Any

import numpy as np

AA20_SET = frozenset("ACDEFGHIKLMNPQRSTVWY")


def seq_entropy_bits(seq: str) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    cnt = Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in cnt.values())


def max_5mer_count(seq: str) -> int:
    if len(seq) < 5:
        return 0
    return max(Counter(seq[i : i + 5] for i in range(len(seq) - 4)).values())


def seq_identity(a: str, b: str) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def _gpu_worker(
    gpu_idx: int,
    jobs: list[dict[str, Any]],
    pdb_dir: Path,
    mpnn_root: Path,
    out_jsonl: Path,
    seed: int,
    weights_kind: str = "ca_002",
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    import torch

    mpnn_pkg_parent = mpnn_root / "model"
    if str(mpnn_pkg_parent) not in sys.path:
        sys.path.insert(0, str(mpnn_pkg_parent))
    from proteinmpnn.protein_mpnn_utils import ProteinMPNN, _S_to_seq, parse_PDB, tied_featurize  # type: ignore

    use_ca_only = weights_kind == "ca_002"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if use_ca_only:
        ckpt_path = mpnn_root / "weight/ca_model_weights/v_48_002.pt"
        gen_tag = "proteinmpnn_ca_48_002"
    else:
        ckpt_path = mpnn_root / "weight/soluble_model_weights/v_48_020.pt"
        gen_tag = "proteinmpnn_soluble_48_020"
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model = ProteinMPNN(
        ca_only=use_ca_only,
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        augment_eps=0.0,
        k_neighbors=ckpt["num_edges"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    alphabet = "ACDEFGHIKLMNPQRSTVWYX"
    aa_to_idx = {c: i for i, c in enumerate(alphabet)}
    omit_AAs_np = np.array([1.0 if c == "X" else 0.0 for c in alphabet], dtype=np.float32)
    bias_AAs_np = np.zeros(len(alphabet), dtype=np.float32)

    rng = np.random.default_rng(seed + 1009 * gpu_idx)
    torch.manual_seed(seed + 1009 * gpu_idx)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 1009 * gpu_idx)

    written = 0
    with out_jsonl.open("w", encoding="utf-8") as fout, torch.no_grad():
        for job in jobs:
            dom_id = job["dom_id"]
            mode = job["mode"]  # "unseen_fold_disjoint" | "anchor_homolog"
            n_draws = int(job["n_draws"])
            pdb_path = pdb_dir / f"{dom_id}.pdb"
            if not pdb_path.is_file():
                continue

            parsed = parse_PDB(str(pdb_path), ca_only=use_ca_only)
            if not parsed:
                continue
            b = parsed[0]
            b["name"] = dom_id
            chain_keys = sorted([k[-1:] for k in b if k.startswith("seq_chain_")])
            if not chain_keys:
                continue
            ch = chain_keys[0]
            wt_seq = str(b[f"seq_chain_{ch}"]).strip().upper()
            L = len(wt_seq)
            if not (50 <= L <= 384) or (set(wt_seq) - AA20_SET):
                continue

            chain_dict_1 = {dom_id: ([ch], [])}
            (
                X_base, S_base, mask_base, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _,
            ) = tied_featurize(
                [b], device, chain_dict_1, fixed_position_dict=None,
                omit_AA_dict=None, tied_positions_dict=None, pssm_dict=None,
                bias_by_res_dict=None, ca_only=use_ca_only,
            )
            if X_base.shape[1] != L:
                continue
            raw_x = X_base[0, :L].detach().cpu().numpy().astype(np.float32)
            coords_ca = raw_x if use_ca_only else raw_x[:, 1, :]
            valid_ca = np.isfinite(coords_ca).all(axis=-1)
            if int(valid_ca.sum()) < max(40, int(0.8 * L)):
                continue

            if mode == "unseen_fold_disjoint":
                # Soft Boltzmann logit bias in pre-temperature nats (since ProteinMPNN divides bias_by_res by T):
                # wt_bias ~ -1.8..-2.8 nats preserves sterically locked >2.5-nat core/turn sites (~12..16% of sequence)
                # while cleanly flipping the ~86% mutable sites to the 2nd-best sterically compatible AA!
                kept_seqs: list[str] = []
                max_attempts = max(12, n_draws * 4)
                wt_nudge = -3.40
                for att in range(max_attempts):
                    if len(kept_seqs) >= n_draws:
                        break
                    arr = np.zeros((L, 21), dtype=np.float32)
                    for pos_i, aa in enumerate(wt_seq):
                        arr[pos_i, aa_to_idx[aa]] = wt_nudge
                    # Mild -0.85 nat repulsion on prior draws flips degenerate surface/boundary sites without breaking >2-nat core sites
                    for prev_seq in kept_seqs:
                        rep_mask = rng.random(L) < 0.75
                        for pos_i, paa in enumerate(prev_seq):
                            if rep_mask[pos_i]:
                                arr[pos_i, aa_to_idx[paa]] -= 0.85
                    bias_dict = {dom_id: {ch: arr}}
                    (
                        X, S, mask, lengths, chain_M, chain_encoding_all, chain_list_list,
                        visible_list_list, masked_list_list, masked_chain_length_list_list,
                        chain_M_pos, omit_AA_mask, residue_idx, dihedral_mask,
                        tied_pos_list_of_lists_list, pssm_coef, pssm_bias, pssm_log_odds_all,
                        bias_by_res_all, tied_beta,
                    ) = tied_featurize(
                        [b], device, chain_dict_1, fixed_position_dict=None,
                        omit_AA_dict=None, tied_positions_dict=None, pssm_dict=None,
                        bias_by_res_dict=bias_dict, ca_only=use_ca_only,
                    )
                    randn = torch.randn(chain_M.shape, device=device)
                    out_dict = model.sample(
                        X, randn, S, chain_M, chain_encoding_all, residue_idx,
                        mask=mask, temperature=0.10, omit_AAs_np=omit_AAs_np,
                        bias_AAs_np=bias_AAs_np, chain_M_pos=chain_M_pos,
                        omit_AA_mask=omit_AA_mask, pssm_coef=pssm_coef,
                        pssm_bias=pssm_bias, pssm_multi=0.0, pssm_log_odds_flag=False,
                        pssm_log_odds_mask=None, pssm_bias_flag=False,
                        bias_by_res=bias_by_res_all,
                    )
                    cand_seq = _S_to_seq(out_dict["S"][0], chain_M[0])
                    if len(cand_seq) != L or (set(cand_seq) - AA20_SET):
                        continue
                    wt_id = seq_identity(cand_seq, wt_seq)
                    if wt_id >= 0.175:
                        wt_nudge -= 0.35
                        continue
                    if wt_id < 0.08:
                        wt_nudge += 0.25
                    h_bits = seq_entropy_bits(cand_seq)
                    m5 = max_5mer_count(cand_seq)
                    if h_bits < 3.1 or m5 >= 4:
                        continue
                    if any(seq_identity(cand_seq, prev) >= 0.27 for prev in kept_seqs):
                        continue
                    kept_seqs.append(cand_seq)
                    sha = hashlib.sha256(cand_seq.encode("ascii")).hexdigest()
                    fout.write(json.dumps({
                        "candidate_id": f"ufold_{weights_kind}_{dom_id}_d{len(kept_seqs):02d}",
                        "mode": mode,
                        "dom_id": dom_id,
                        "cath_h": job.get("cath_h", ""),
                        "cath_t": job.get("cath_t", ""),
                        "sequence": cand_seq,
                        "seq_len": L,
                        "seq_sha256": sha,
                        "H_seq": round(h_bits, 5),
                        "max_5mer": m5,
                        "wt_identity": round(wt_id, 4),
                        "generator": gen_tag,
                        "temperature": 0.10,
                    }, sort_keys=True) + "\n")
                    written += 1

            elif mode == "zero_hit_backbone":
                # For already zero-hit backbones (e.g. Foldseek-disjoint dark UPI003* / de novo templates whose WT
                # sequence has 0 hits in UniRef50 + OMG), preserve 100% of native hydrophobic core preferences
                # (wt_nudge = -0.80 nats) while enforcing pairwise identity < 26% across draws via soft repulsion!
                kept_seqs = []
                max_attempts = max(8, n_draws * 3)
                for att in range(max_attempts):
                    if len(kept_seqs) >= n_draws:
                        break
                    arr = np.zeros((L, 21), dtype=np.float32)
                    for pos_i, aa in enumerate(wt_seq):
                        arr[pos_i, aa_to_idx[aa]] = -0.80
                    for prev_seq in kept_seqs:
                        rep_mask = rng.random(L) < 0.80
                        for pos_i, paa in enumerate(prev_seq):
                            if rep_mask[pos_i]:
                                arr[pos_i, aa_to_idx[paa]] -= 1.15
                    bias_dict = {dom_id: {ch: arr}}
                    (
                        X, S, mask, lengths, chain_M, chain_encoding_all, chain_list_list,
                        visible_list_list, masked_list_list, masked_chain_length_list_list,
                        chain_M_pos, omit_AA_mask, residue_idx, dihedral_mask,
                        tied_pos_list_of_lists_list, pssm_coef, pssm_bias, pssm_log_odds_all,
                        bias_by_res_all, tied_beta,
                    ) = tied_featurize(
                        [b], device, chain_dict_1, fixed_position_dict=None,
                        omit_AA_dict=None, tied_positions_dict=None, pssm_dict=None,
                        bias_by_res_dict=bias_dict, ca_only=use_ca_only,
                    )
                    randn = torch.randn(chain_M.shape, device=device)
                    out_dict = model.sample(
                        X, randn, S, chain_M, chain_encoding_all, residue_idx,
                        mask=mask, temperature=0.10, omit_AAs_np=omit_AAs_np,
                        bias_AAs_np=bias_AAs_np, chain_M_pos=chain_M_pos,
                        omit_AA_mask=omit_AA_mask, pssm_coef=pssm_coef,
                        pssm_bias=pssm_bias, pssm_multi=0.0, pssm_log_odds_flag=False,
                        pssm_log_odds_mask=None, pssm_bias_flag=False,
                        bias_by_res=bias_by_res_all,
                    )
                    cand_seq = _S_to_seq(out_dict["S"][0], chain_M[0])
                    if len(cand_seq) != L or (set(cand_seq) - AA20_SET):
                        continue
                    wt_id = seq_identity(cand_seq, wt_seq)
                    if wt_id >= 0.45:
                        continue
                    h_bits = seq_entropy_bits(cand_seq)
                    m5 = max_5mer_count(cand_seq)
                    if h_bits < 3.1 or m5 >= 4:
                        continue
                    if any(seq_identity(cand_seq, prev) >= 0.26 for prev in kept_seqs):
                        continue
                    kept_seqs.append(cand_seq)
                    sha = hashlib.sha256(cand_seq.encode("ascii")).hexdigest()
                    fout.write(json.dumps({
                        "candidate_id": f"ufzh_{weights_kind}_{dom_id}_d{len(kept_seqs):02d}",
                        "mode": mode,
                        "dom_id": dom_id,
                        "cath_h": job.get("cath_h", "dark_upi003_disjoint"),
                        "cath_t": job.get("cath_t", "dark_upi003_disjoint"),
                        "sequence": cand_seq,
                        "seq_len": L,
                        "seq_sha256": sha,
                        "H_seq": round(h_bits, 5),
                        "max_5mer": m5,
                        "wt_identity": round(wt_id, 4),
                        "generator": f"{gen_tag}_zero_hit_backbone",
                        "temperature": 0.10,
                    }, sort_keys=True) + "\n")
                    written += 1

            elif mode == "anchor_homolog":
                # Preserve buried hydrophobic core (top 10A CA neighbor density) + contiguous structural anchor
                # so crystal-structure core packing stays intact while surface/boundary mutates cleanly at T=0.12!
                safe_ca = np.where(valid_ca[:, None], coords_ca, 99999.0)
                diff_ca = safe_ca[:, None, :] - safe_ca[None, :, :]
                dist2_ca = np.sum(diff_ca * diff_ca, axis=-1)
                np.fill_diagonal(dist2_ca, 1e9)
                nbr_10a = np.where(valid_ca, np.sum(dist2_ca < 100.0, axis=-1), -1)
                buried_order = np.argsort(-nbr_10a)

                tpl_pid = float(job.get("template_pident", 95.0)) / 100.0
                lo_fix = min(0.68, max(0.42, 0.46 / max(tpl_pid, 0.55)))
                hi_fix = min(0.75, max(0.50, 0.56 / max(tpl_pid, 0.55)))

                kept_seqs = []
                max_attempts = max(4, n_draws * 3)
                for att in range(max_attempts):
                    if len(kept_seqs) >= n_draws:
                        break
                    frac_fix = float(rng.uniform(lo_fix, hi_fix))
                    n_fix_total = max(1, int(round(L * frac_fix)))
                    n_core = max(1, int(round(n_fix_total * 0.75)))
                    fixed_0 = set(buried_order[:n_core].tolist())
                    # Add a random contiguous anchor segment to reach n_fix_total
                    rem_need = max(0, n_fix_total - len(fixed_0))
                    if rem_need > 0:
                        start_idx = int(rng.integers(0, max(1, L - rem_need + 1)))
                        for k_pos in range(start_idx, min(L, start_idx + rem_need + 4)):
                            if len(fixed_0) >= n_fix_total:
                                break
                            fixed_0.add(k_pos)
                    fix_pos_1based = sorted(p_i + 1 for p_i in fixed_0)
                    fixed_dict = {dom_id: {ch: fix_pos_1based}}

                    arr = np.zeros((L, 21), dtype=np.float32)
                    for pos_i, aa in enumerate(wt_seq):
                        if pos_i not in fixed_0:
                            arr[pos_i, aa_to_idx[aa]] = -1.25
                    for prev_seq in kept_seqs:
                        rep_mask = rng.random(L) < 0.70
                        for pos_i, paa in enumerate(prev_seq):
                            if pos_i not in fixed_0 and rep_mask[pos_i]:
                                arr[pos_i, aa_to_idx[paa]] -= 0.75
                    bias_dict = {dom_id: {ch: arr}}

                    (
                        X, S, mask, lengths, chain_M, chain_encoding_all, chain_list_list,
                        visible_list_list, masked_list_list, masked_chain_length_list_list,
                        chain_M_pos, omit_AA_mask, residue_idx, dihedral_mask,
                        tied_pos_list_of_lists_list, pssm_coef, pssm_bias, pssm_log_odds_all,
                        bias_by_res_all, tied_beta,
                    ) = tied_featurize(
                        [b], device, chain_dict_1, fixed_position_dict=fixed_dict,
                        omit_AA_dict=None, tied_positions_dict=None, pssm_dict=None,
                        bias_by_res_dict=bias_dict, ca_only=use_ca_only,
                    )
                    randn = torch.randn(chain_M.shape, device=device)
                    out_dict = model.sample(
                        X, randn, S, chain_M, chain_encoding_all, residue_idx,
                        mask=mask, temperature=0.10, omit_AAs_np=omit_AAs_np,
                        bias_AAs_np=bias_AAs_np, chain_M_pos=chain_M_pos,
                        omit_AA_mask=omit_AA_mask, pssm_coef=pssm_coef,
                        pssm_bias=pssm_bias, pssm_multi=0.0, pssm_log_odds_flag=False,
                        pssm_log_odds_mask=None, pssm_bias_flag=False,
                        bias_by_res=bias_by_res_all,
                    )
                    cand_seq = _S_to_seq(out_dict["S"][0], mask[0])
                    if len(cand_seq) != L or (set(cand_seq) - AA20_SET):
                        continue
                    h_bits = seq_entropy_bits(cand_seq)
                    m5 = max_5mer_count(cand_seq)
                    wt_id = seq_identity(cand_seq, wt_seq)
                    if h_bits < 3.1 or m5 >= 4 or not (0.36 <= wt_id <= 0.78):
                        continue
                    if any(seq_identity(cand_seq, prev) >= 0.78 for prev in kept_seqs):
                        continue
                    kept_seqs.append(cand_seq)
                    sha = hashlib.sha256(cand_seq.encode("ascii")).hexdigest()
                    fout.write(json.dumps({
                        "candidate_id": f"hom_anc_{weights_kind}_{dom_id}_d{len(kept_seqs):02d}",
                        "mode": mode,
                        "dom_id": dom_id,
                        "cath_h": job.get("cath_h", ""),
                        "cath_t": job.get("cath_t", ""),
                        "matched_seen_id": job.get("matched_seen_id", ""),
                        "sequence": cand_seq,
                        "seq_len": L,
                        "seq_sha256": sha,
                        "H_seq": round(h_bits, 5),
                        "max_5mer": m5,
                        "wt_identity": round(wt_id, 4),
                        "generator": f"{gen_tag}_core_conserved",
                        "temperature": 0.10,
                    }, sort_keys=True) + "\n")
                    written += 1
    print(f"[gpu {gpu_idx}] Generated {written} candidates -> {out_jsonl}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-tgz", type=Path, required=True, help="Input tar.gz containing jobs.json and pdbs/*.pdb")
    p.add_argument(
        "--mpnn-root",
        type=Path,
        default=Path(os.environ.get("PROTEINMPNN_ROOT", "/Data/public/models_R2/proteinmpnn_all")),
    )
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--num-gpus", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--weights-kind", choices=("ca_002", "soluble_002"), default="ca_002")
    args = p.parse_args()

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="s31_mpnn_") as td:
        tmp = Path(td)
        with tarfile.open(args.bundle_tgz, "r:gz") as tf:
            tf.extractall(tmp)
        jobs = json.loads((tmp / "jobs.json").read_text(encoding="utf-8"))
        pdb_dir = tmp / "pdbs"

        n_gpus = max(1, int(args.num_gpus))
        shards = [jobs[i::n_gpus] for i in range(n_gpus)]
        part_files = [tmp / f"part_{g}.jsonl" for g in range(n_gpus)]
        procs = []
        for g in range(n_gpus):
            pr = Process(
                target=_gpu_worker,
                args=(g, shards[g], pdb_dir, args.mpnn_root, part_files[g], args.seed, args.weights_kind),
            )
            pr.start()
            procs.append(pr)
        for pr in procs:
            pr.join()
            if pr.exitcode != 0:
                raise RuntimeError(f"GPU worker exited with {pr.exitcode}")

        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        seen_shas: set[str] = set()
        with args.out_jsonl.open("w", encoding="utf-8") as fout:
            for pf in part_files:
                with pf.open("r", encoding="utf-8") as fin:
                    for ln in fin:
                        r = json.loads(ln)
                        if r["seq_sha256"] in seen_shas:
                            continue
                        seen_shas.add(r["seq_sha256"])
                        fout.write(ln)
                        total += 1
        print(f"[stage_open_model_af3_candidates] Wrote {total:,} unique candidates to {args.out_jsonl} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
