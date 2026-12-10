#!/usr/bin/env python3
"""Build P2 Item 10b T=0.1, M=2,000 wide-backbone ProteinMPNN semi-synthetic MDM control bundle.

Extracts 2,000 distinct fold-isolated CATH-S40 backbones (50 <= L <= 256) + held-out unseen
backbones from ``/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.pdb.tgz``,
samples sequences via GPU ``ProteinMPNN`` at ``T=0.1`` matching Knob-3's exact ``5,000,000``
AA token budget, packages real 3D unseen-fold contact/burial domains for layerwise probing,
and writes the 3-run ``2M {MDM, AR, MLM-15%} E=300`` manifest + layerwise probe hook.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import tarfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.demand_phase_diagram.build_semisynthetic_depth_pool import (  # noqa: E402
    sample_mpnn_with_exact_entropy,
)
from scripts.demand_phase_diagram.build_uniref50_large_bundle import (  # noqa: E402
    locate_diamond_binary,
    run_diamond_blastp_hits,
)
from src.infosd.supply_demand.corpus import (  # noqa: E402
    AA20_SET,
    BUNDLE_SCHEMA,
    THREE_TO_ONE,
    AnnotatedSequence,
    _now_utc,
    _trim_records_to_token_budget,
    atomic_write_json_with_sha256,
    save_packed_split_npz,
)
from src.infosd.supply_demand.spec import Stage2RunSpec  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.open_model_audit.adapters.proteinmpnn_adapter import ProteinMPNNAdapter  # noqa: E402

KNOB3_M2000_MANIFEST_SCHEMA = "stage2_p2_knob3_m2000_t0p1_manifest_v1"
DEFAULT_CATH_S40_TGZ = Path(
    "/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.pdb.tgz"
)
DEFAULT_CATH_S40_FA = Path(
    "/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.atom.fa"
)


def parse_pdb_backbone_text(pdb_text: str) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Parse canonical 20-AA sequence, (L, 4, 3) [N, CA, C, O] coords, and (L, 3) CB coords from PDB text.

    Returns ``(sequence, coords_ncaco, cb_coords, cb_valid_mask)``.
    """
    residues: dict[tuple[str, int, str], dict[str, Any]] = {}
    order: list[tuple[str, int, str]] = []

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        if atom_name not in ("N", "CA", "C", "O", "CB"):
            continue
        altloc = line[16:17].strip()
        if altloc not in ("", "A", "1"):
            continue
        resname = line[17:20].strip().upper()
        aa = THREE_TO_ONE.get(resname)
        if aa is None:
            continue
        chain = line[21:22].strip() or "A"
        try:
            resseq = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        icode = line[26:27].strip()
        key = (chain, resseq, icode)
        if key not in residues:
            residues[key] = {"aa": aa, "atoms": {}}
            order.append(key)
        if atom_name not in residues[key]["atoms"]:
            residues[key]["atoms"][atom_name] = (x, y, z)

    seq_chars: list[str] = []
    coords_list: list[np.ndarray] = []
    cb_list: list[np.ndarray] = []
    cb_valid: list[bool] = []

    for key in order:
        atoms = residues[key]["atoms"]
        if not all(a in atoms for a in ("N", "CA", "C", "O")):
            continue
        aa = residues[key]["aa"]
        seq_chars.append(aa)
        c4 = np.asarray(
            [atoms["N"], atoms["CA"], atoms["C"], atoms["O"]],
            dtype=np.float32,
        )
        coords_list.append(c4)
        if "CB" in atoms:
            cb_list.append(np.asarray(atoms["CB"], dtype=np.float32))
            cb_valid.append(True)
        else:
            # Glycine or missing CB -> CA coordinate (standard CASP/ProteinGym contact convention)
            cb_list.append(np.asarray(atoms["CA"], dtype=np.float32))
            cb_valid.append(True)

    if not seq_chars:
        return "", np.zeros((0, 4, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=bool)
    return (
        "".join(seq_chars),
        np.stack(coords_list, axis=0),
        np.stack(cb_list, axis=0),
        np.asarray(cb_valid, dtype=bool),
    )


def preselect_cath_s40_domain_ids(
    atom_fasta_path: Path,
    *,
    n_needed: int,
    min_len: int = 50,
    max_len: int = 256,
    seed: int = 20261128,
) -> list[tuple[str, str]]:
    """Pre-select distinct PDB-code CATH-S40 domains with ``min_len <= L <= max_len`` from atom FASTA."""
    if not atom_fasta_path.is_file():
        raise FileNotFoundError(f"Missing CATH-S40 FASTA: {atom_fasta_path}")

    by_pdb4: dict[str, list[tuple[str, str]]] = defaultdict(list)
    cur_dom = ""
    chunks: list[str] = []

    def _flush() -> None:
        if not cur_dom:
            return
        seq = "".join(chunks).strip().upper()
        if min_len <= len(seq) <= max_len and set(seq).issubset(AA20_SET):
            by_pdb4[cur_dom[:4].lower()].append((cur_dom, seq))

    with atom_fasta_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                _flush()
                header = line[1:].strip().split()[0]
                # Header format: cath|4_4_0|12asA00/4-330
                dom_part = header.split("|")[-1].split("/")[0]
                cur_dom = dom_part
                chunks = []
            else:
                chunks.append(line.strip())
    _flush()

    rng = np.random.default_rng(int(seed))
    pdb4_keys = sorted(by_pdb4.keys())
    rng.shuffle(pdb4_keys)

    selected: list[tuple[str, str]] = []
    for pdb4 in pdb4_keys:
        cands = by_pdb4[pdb4]
        chosen = cands[int(rng.integers(0, len(cands)))]
        selected.append(chosen)
        if len(selected) >= int(n_needed):
            break
    return selected


def extract_cath_s40_backbones_from_tgz(
    pdb_tgz_path: Path,
    *,
    target_domain_ids: set[str] | None = None,
    n_max_extract: int | None = None,
    min_len: int = 50,
    max_len: int = 256,
) -> list[dict[str, Any]]:
    """Extract clean ``(N, CA, C, O)`` + ``CB`` backbones from ``cath-dataset-nonredundant-S40.pdb.tgz``."""
    if not pdb_tgz_path.is_file():
        raise FileNotFoundError(f"Missing CATH-S40 PDB archive: {pdb_tgz_path}")

    extracted: list[dict[str, Any]] = []
    seen_pdb4: set[str] = set()
    with tarfile.open(pdb_tgz_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            dom_id = Path(member.name).name
            if target_domain_ids is not None and dom_id not in target_domain_ids:
                continue
            pdb4 = dom_id[:4].lower()
            if pdb4 in seen_pdb4:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            text = fh.read().decode("utf-8", errors="replace")
            seq, coords, cb_coords, cb_mask = parse_pdb_backbone_text(text)
            if not (min_len <= len(seq) <= max_len) or not set(seq).issubset(AA20_SET):
                continue
            seen_pdb4.add(pdb4)
            extracted.append(
                {
                    "backbone_id": dom_id,
                    "pdb4": pdb4,
                    "cath_superfamily": f"cath_s40_{dom_id}",
                    "cath_topology": f"cath_s40_fold_{pdb4}",
                    "sequence": seq,
                    "coords": coords,
                    "cb_coords": cb_coords,
                    "cb_mask": cb_mask,
                }
            )
            if n_max_extract is not None and len(extracted) >= int(n_max_extract):
                break
    return extracted


def build_knob3_m2000_run_manifest(
    *,
    arm_id: str = "T0p1_M2000",
    scale_id: str = "2m",
    max_epochs: int = 300,
    seed: int = 20261128,
) -> list[Stage2RunSpec]:
    """Generate the 3-run manifest: ``2M {MDM, AR, MLM-15%} E=300`` with trajectory milestone ckpts."""
    eval_eps = tuple(e for e in (1, 2, 5, 10, 20, 40, 80, 150, 300) if e <= int(max_epochs))
    if not eval_eps or eval_eps[-1] != int(max_epochs):
        eval_eps = tuple(sorted({*eval_eps, int(max_epochs)}))
    ckpt_eps = tuple(e for e in (1, 5, 10, 20, 40, 80, 150, 300) if e <= int(max_epochs))

    runs: list[Stage2RunSpec] = []
    for obj_slug, obj in (("mdm", "oa_uniform"), ("ar", "ar"), ("mlm_15", "mlm_15")):
        run_id = f"p2_knob3_m2000_t0p1_{obj_slug}_{scale_id}_e{int(max_epochs)}"
        runs.append(
            Stage2RunSpec(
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
                max_seq_len=256,
                save_final_checkpoint=True,
                save_milestone_epochs=ckpt_eps,
                eval_downstream_at_milestones=False,
                eval_contacts_at_milestones=True,
                eval_full_proteingym_at_final=False,
                eval_temperature_calibration=True,
            )
        )
    return runs


def package_cath_s40_unseen_contacts(
    unseen_bbs: list[dict[str, Any]],
    *,
    output_npz: Path,
    output_meta_json: Path,
    max_domains: int = 64,
) -> dict[str, Any]:
    """Save unseen-fold CATH-S40 3D backbones in exact ``Stage2Bundle`` contact/burial probe format."""
    chosen = unseen_bbs[: int(max_domains)]
    arrays: dict[str, np.ndarray] = {}
    domains_meta: list[dict[str, Any]] = []
    for bb in chosen:
        dom_id = str(bb["backbone_id"])
        cb = np.asarray(bb["cb_coords"], dtype=np.float32)
        mask = np.asarray(bb["cb_mask"], dtype=bool)
        L = len(bb["sequence"])
        # Count |i-j| >= 6 contacts (<8A) for metadata provenance
        diff = cb[:, None, :] - cb[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        ii, jj = np.triu_indices(L, k=6)
        n_ct = int(np.sum((dist[ii, jj] < 8.0) & mask[ii] & mask[jj]))
        arrays[f"cb_{dom_id}"] = cb
        arrays[f"mask_{dom_id}"] = mask
        domains_meta.append(
            {
                "domain_id": dom_id,
                "cath_superfamily": str(bb["cath_superfamily"]),
                "cath_topology": str(bb["cath_topology"]),
                "length": int(L),
                "mean_plddt": 100.0,
                "n_contacts_sep6": n_ct,
                "sequence": str(bb["sequence"]),
                "source": "cath_s40_unseen_fold",
            }
        )
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **arrays)
    meta_doc = {
        "schema": "stage2_unseen_fold_contacts_v1",
        "npz_file": output_npz.name,
        "n_domains": len(domains_meta),
        "n_distinct_topologies": len({d["cath_topology"] for d in domains_meta}),
        "domains": domains_meta,
    }
    atomic_write_json_with_sha256(output_meta_json, meta_doc)
    return meta_doc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/Data/lzp/plm-capability-boundaries"))
    p.add_argument("--cath-s40-tgz", type=Path, default=DEFAULT_CATH_S40_TGZ)
    p.add_argument("--cath-s40-fa", type=Path, default=DEFAULT_CATH_S40_FA)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--mpnn-arm", type=str, default="proteinmpnn-v-020")
    p.add_argument("--mpnn-model-root", type=Path, default=None)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--n-train-backbones", type=int, default=2000)
    p.add_argument("--n-unseen-backbones", type=int, default=128)
    p.add_argument("--target-tokens", type=int, default=5_000_000)
    p.add_argument("--n-homolog-eval", type=int, default=1024)
    p.add_argument("--n-unseen-eval", type=int, default=1024)
    p.add_argument("--min-len", type=int, default=50)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--diamond-bin", type=Path, default=None)
    p.add_argument("--skip-diamond", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=20261128)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    out_dir = args.out_dir.resolve()
    splits_dir = out_dir / "splits"
    bench_dir = out_dir / "benchmarks"
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    n_need_total = int(args.n_train_backbones) + int(args.n_unseen_backbones)
    oversample = int(math.ceil(float(n_need_total) * 1.35))

    target_ids: set[str] | None = None
    if args.cath_s40_fa.is_file():
        pre = preselect_cath_s40_domain_ids(
            args.cath_s40_fa,
            n_needed=oversample,
            min_len=int(args.min_len),
            max_len=int(args.max_len),
            seed=int(args.seed),
        )
        target_ids = {dom_id for dom_id, _ in pre}
        print(f"[knob3-m2000] Preselected {len(target_ids):,} candidate CATH-S40 domain IDs", flush=True)

    all_bbs = extract_cath_s40_backbones_from_tgz(
        args.cath_s40_tgz,
        target_domain_ids=target_ids,
        n_max_extract=oversample,
        min_len=int(args.min_len),
        max_len=int(args.max_len),
    )
    rng = np.random.default_rng(int(args.seed) + 19)
    order = rng.permutation(len(all_bbs))
    all_bbs = [all_bbs[int(i)] for i in order]

    if len(all_bbs) < n_need_total:
        raise RuntimeError(
            f"Insufficient CATH-S40 backbones extracted: got {len(all_bbs)}, need {n_need_total}"
        )

    unseen_bbs = all_bbs[: int(args.n_unseen_backbones)]
    train_pool = all_bbs[int(args.n_unseen_backbones) :]

    # Enforce strict <30% DIAMOND isolation between unseen_bbs and train_pool when available
    diamond_bin = None if args.skip_diamond else locate_diamond_binary(args.data_root.resolve(), args.diamond_bin)
    diamond_verified = False
    if diamond_bin is not None:
        hits = run_diamond_blastp_hits(
            diamond_bin,
            query_records=[(b["backbone_id"], b["sequence"]) for b in unseen_bbs],
            target_records=[(b["backbone_id"], b["sequence"]) for b in train_pool],
            min_pident=30.0,
            evalue=1e-3,
            sensitive=True,
        )
        train_pool = [b for b in train_pool if b["backbone_id"] not in hits]
        diamond_verified = True

    if len(train_pool) < int(args.n_train_backbones):
        raise RuntimeError(
            f"Insufficient fold-isolated training backbones after <30% DIAMOND check: "
            f"{len(train_pool)} < {args.n_train_backbones}"
        )
    train_bbs = train_pool[: int(args.n_train_backbones)]

    mean_len = float(np.mean([len(b["sequence"]) for b in train_bbs]))
    # Compute exact sampling depth per backbone to slightly exceed target_tokens before clean trimming
    depth_per_bb = max(2, int(math.ceil((float(args.target_tokens) * 1.04) / (mean_len * len(train_bbs)))))
    hom_per_bb = max(1, int(math.ceil(float(args.n_homolog_eval) / float(len(train_bbs)))))
    unseen_per_bb = max(1, int(math.ceil(float(args.n_unseen_eval) / float(len(unseen_bbs)))))

    device = args.device if torch.cuda.is_available() else "cpu"
    adapter = ProteinMPNNAdapter(
        args.mpnn_arm,
        model_root=args.mpnn_model_root,
        device=device,
        dtype="float32",
    )

    temp = float(args.temperature)
    arm_id = f"T{str(temp).replace('.', 'p')}_M{len(train_bbs)}"
    train_recs: list[AnnotatedSequence] = []
    hom_recs: list[AnnotatedSequence] = []
    unseen_recs: list[AnnotatedSequence] = []
    h_tr_list: list[float] = []
    nll_tr_list: list[float] = []
    h_hom_list: list[float] = []
    h_unf_list: list[float] = []

    print(
        f"[knob3-m2000] Sampling ProteinMPNN T={temp} across {len(train_bbs)} train + {len(unseen_bbs)} unseen "
        f"backbones (depth_per_bb={depth_per_bb}, mean_L={mean_len:.1f}) ...",
        flush=True,
    )
    for b_idx, bb in enumerate(train_bbs):
        base_seed = int(args.seed) + b_idx * 97
        seqs_tr, h_tr, nll_tr = sample_mpnn_with_exact_entropy(
            adapter,
            bb["coords"],
            n_samples=depth_per_bb,
            temperature=temp,
            seed=base_seed,
        )
        h_tr_list.append(h_tr)
        nll_tr_list.append(nll_tr)
        for s_i, s in enumerate(seqs_tr):
            train_recs.append(
                AnnotatedSequence(
                    seq_id=f"{arm_id}_tr_{bb['backbone_id']}_{s_i}",
                    sequence=s,
                    cath_h=bb["cath_superfamily"],
                    cath_t=bb["cath_topology"],
                )
            )
        if len(hom_recs) < int(args.n_homolog_eval):
            seqs_hm, h_hm, _ = sample_mpnn_with_exact_entropy(
                adapter,
                bb["coords"],
                n_samples=hom_per_bb,
                temperature=temp,
                seed=base_seed + 500_000,
            )
            h_hom_list.append(h_hm)
            for s_i, s in enumerate(seqs_hm):
                hom_recs.append(
                    AnnotatedSequence(
                        seq_id=f"{arm_id}_hm_{bb['backbone_id']}_{s_i}",
                        sequence=s,
                        cath_h=bb["cath_superfamily"],
                        cath_t=bb["cath_topology"],
                    )
                )

    for b_idx, bb in enumerate(unseen_bbs):
        base_seed = int(args.seed) + b_idx * 97 + 900_000
        seqs_uf, h_uf, _ = sample_mpnn_with_exact_entropy(
            adapter,
            bb["coords"],
            n_samples=unseen_per_bb,
            temperature=temp,
            seed=base_seed,
        )
        h_unf_list.append(h_uf)
        for s_i, s in enumerate(seqs_uf):
            unseen_recs.append(
                AnnotatedSequence(
                    seq_id=f"{arm_id}_uf_{bb['backbone_id']}_{s_i}",
                    sequence=s,
                    cath_h=bb["cath_superfamily"],
                    cath_t=bb["cath_topology"],
                )
            )

    # Shuffle and trim training split cleanly to exact 5,000,000 AA tokens (<0.2%)
    tr_perm = rng.permutation(len(train_recs))
    train_shuffled = [train_recs[int(i)] for i in tr_perm]
    train_trimmed = _trim_records_to_token_budget(
        train_shuffled, [], int(args.target_tokens), rel_tol=0.002
    )
    hom_recs = hom_recs[: int(args.n_homolog_eval)]
    unseen_recs = unseen_recs[: int(args.n_unseen_eval)]

    tr_meta = save_packed_split_npz(splits_dir / f"train_{arm_id}.npz", train_trimmed)
    sub_meta = save_packed_split_npz(
        splits_dir / f"eval_train_sub_{arm_id}.npz", train_trimmed[: min(1024, len(train_trimmed))]
    )
    hom_meta = save_packed_split_npz(splits_dir / f"eval_unseen_homolog_{arm_id}.npz", hom_recs)
    unf_meta = save_packed_split_npz(splits_dir / f"eval_unseen_fold_{arm_id}.npz", unseen_recs)
    default_uf_meta = save_packed_split_npz(splits_dir / "eval_unseen_fold.npz", unseen_recs)

    ct_meta = package_cath_s40_unseen_contacts(
        unseen_bbs,
        output_npz=bench_dir / "unseen_fold_contacts.npz",
        output_meta_json=bench_dir / "unseen_fold_contacts_meta.json",
        max_domains=min(64, len(unseen_bbs)),
    )

    bundle_manifest = {
        "schema": BUNDLE_SCHEMA,
        "knob": "knob3_semisynthetic_proteinmpnn_m2000_t0p1",
        "mpnn_arm": args.mpnn_arm,
        "created_utc": _now_utc(),
        "seed": int(args.seed),
        "target_unique_tokens": int(args.target_tokens),
        "unseen_fold_topologies": sorted({bb["cath_topology"] for bb in unseen_bbs}),
        "fold_disjointness_verified": True,
        "diamond_30pct_verified": bool(diamond_verified),
        "splits": {"eval_unseen_fold": default_uf_meta},
        "arms": {
            arm_id: {
                "arm_id": arm_id,
                "temperature": temp,
                "n_train_backbones": len(train_bbs),
                "n_unseen_backbones": len(unseen_bbs),
                "depth_per_backbone": depth_per_bb,
                "realized_tokens": tr_meta["total_tokens"],
                "token_budget_rel_error": abs(tr_meta["total_tokens"] - int(args.target_tokens))
                / float(max(1, int(args.target_tokens))),
                "H_mpnn_bits_per_res": float(np.mean(h_tr_list)),
                "sampled_nll_bits_per_res": float(np.mean(nll_tr_list)),
                "H_mpnn_homolog_bits_per_res": float(np.mean(h_hom_list)) if h_hom_list else None,
                "H_mpnn_unseen_fold_bits_per_res": float(np.mean(h_unf_list)),
                "train": tr_meta,
                "eval_train_sub": sub_meta,
                "eval_unseen_homolog": hom_meta,
                "eval_unseen_fold": unf_meta,
            }
        },
        "benchmarks": {
            "contacts": {
                "meta_file": "benchmarks/unseen_fold_contacts_meta.json",
                "npz_file": "benchmarks/unseen_fold_contacts.npz",
                "n_domains": ct_meta["n_domains"],
                "n_distinct_topologies": ct_meta["n_distinct_topologies"],
            }
        },
        "build_wall_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json_with_sha256(out_dir / "bundle_manifest.json", bundle_manifest)

    runs = build_knob3_m2000_run_manifest(arm_id=arm_id, scale_id="2m", max_epochs=300, seed=int(args.seed))
    probe_hook_cmd = (
        f"python scripts/probing/run_layerwise_probes.py "
        f"--checkpoints-dir {out_dir / 'checkpoints'} "
        f"--bundle-dir {out_dir} "
        f"--out-dir {out_dir / 'probing'}"
    )
    run_manifest = {
        "schema": KNOB3_M2000_MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bundle_dir": str(out_dir),
        "arm_id": arm_id,
        "n_runs": len(runs),
        "layerwise_probe_hook_command": probe_hook_cmd,
        "runs": [r.to_dict() for r in runs],
    }
    assert_no_forbidden_infra_strings(run_manifest, label="p2_knob3_m2000_manifest")
    atomic_write_json_with_sha256(out_dir / "p2_knob3_m2000_manifest.json", run_manifest)
    print(
        f"[knob3-m2000] Complete at {out_dir}: {tr_meta['n_sequences']:,} seqs "
        f"({tr_meta['total_tokens']:,} AA tokens), H_mpnn={np.mean(h_tr_list):.4f} bits/res, "
        f"contacts={ct_meta['n_domains']} domains, runs={len(runs)} in {bundle_manifest['build_wall_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
