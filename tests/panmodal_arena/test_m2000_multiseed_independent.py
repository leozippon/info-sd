"""Unit tests for Step-2 M=2000 Top-3 Finalists 3-Seed Queue Builder & Independent Held-Out DDP Evaluator."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import socket
from typing import Any

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from scripts.panmodal_arena.eval_m2000_multiseed_independent import (
    CANONICAL_SEED1,
    CHECKPOINT_EVAL_CACHE_SCHEMA,
    DEFAULT_SEEDS,
    DEFAULT_SUMMARY_OUT_JSON,
    FINALIST_SELECTION_SEED,
    LEGACY_CHECKPOINT_EVAL_CACHE_SCHEMA,
    MIN_UNSEEN_FOLD_PANEL_CHAINS,
    NATURAL_M2000_TOP3_FINALISTS,
    STEP2_M2000_TOP3_FINALISTS,
    SUMMARY_SCHEMA,
    build_independent_holdout_panels,
    candidate_finalist_run_ids,
    main,
    resolve_finalist_run_id,
)
from scripts.panmodal_arena.run_panmodal_arena import load_arena_queue_json
from src.infosd.architectures.spec import AA20, LOG2_20
from src.infosd.core.io import assert_no_forbidden_infra_strings
from src.infosd.panmodal_arena.models import PanModalArenaModel
from src.infosd.panmodal_arena.spec import (
    ARENA_CHECKPOINT_SCHEMA,
    ARENA_QUEUE_SCHEMA,
    ARENA_RUN_RECEIPT_SCHEMA,
    ArenaRunSpec,
    MASK_AA_ID,
    build_toy_arena_spec,
)
from src.infosd.panmodal_arena.training import atomic_torch_save_streaming_sha256
from src.infosd.provenance import canonical_config_snapshot_and_sha256, verify_run_id_config_integrity
from src.infosd.supply_demand.corpus import (
    AnnotatedSequence,
    atomic_write_gzip_json,
    atomic_write_json_with_sha256,
    save_packed_split_npz,
    seq_sha256,
    sha256_file,
)
from src.infosd.supply_demand.objectives import encode_aa_sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_STEP2_RUNS_DIR = REPO_ROOT / "results/flagship_sizing_and_pretraining/panmodal_flagship/step2_natural_subsets/runs"
N_PANEL1_CLEAN = MIN_UNSEEN_FOLD_PANEL_CHAINS
TOY_TOTAL_STEPS = 1200


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ddp_gloo_eval_worker(rank: int, world_size: int, port: int, cli_args: list[str]) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    rc = main(cli_args)
    assert rc == 0


def _make_seq(seed_idx: int, length: int = 44) -> str:
    rng = np.random.default_rng(10_000 + int(seed_idx))
    idxs = rng.integers(0, len(AA20), size=int(length))
    return "".join(AA20[int(i)] for i in idxs)


def _make_folded_ca_trace(length: int, seed_idx: int) -> np.ndarray:
    """Build a compact hairpin C_alpha trace with guaranteed |i - j| >= 24 contacts (< 8.0 A)."""
    coords = np.zeros((length, 3), dtype=np.float32)
    half = length // 2
    for i in range(length):
        if i < half:
            coords[i] = [float(i) * 1.45, 0.4 * np.sin(float(i)), 0.4 * np.cos(float(i))]
        else:
            rev = (length - 1) - i
            coords[i] = [float(rev) * 1.45, 4.8 + 0.4 * np.sin(float(i)), 0.4 * np.cos(float(i))]
    rng = np.random.default_rng(50_000 + int(seed_idx))
    coords += rng.normal(0.0, 0.08, size=coords.shape).astype(np.float32)
    return coords


def _make_folded_ncaco(length: int, seed_idx: int) -> np.ndarray:
    """Build a synthetic (L, 4, 3) [N, CA, C, O] hairpin coordinate tensor with |i - j| >= 24 contacts."""
    ca = _make_folded_ca_trace(length, seed_idx)
    n_atom = ca + np.array([-0.9, -0.5, 0.2], dtype=np.float32)
    c_atom = ca + np.array([0.9, 0.5, -0.2], dtype=np.float32)
    o_atom = c_atom + np.array([0.0, 0.9, 0.6], dtype=np.float32)
    return np.stack([n_atom, ca, c_atom, o_atom], axis=1).astype(np.float32)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")


def _build_synthetic_bundles(
    base_dir: Path,
    *,
    anti_corr_model: PanModalArenaModel | None = None,
) -> dict[str, Any]:
    """Create synthetic `step2_natural_bundle` and `open_audit_bundle` with known overlaps & clean items."""
    nat_dir = base_dir / "step2_natural_bundle"
    oab_dir = base_dir / "open_audit_bundle"
    (nat_dir / "splits").mkdir(parents=True, exist_ok=True)
    (nat_dir / "benchmarks").mkdir(parents=True, exist_ok=True)
    (oab_dir / "splits").mkdir(parents=True, exist_ok=True)

    # 5 selection-used sequence sources (must ALL enter forbidden_selection_shas)
    seq_train_0 = _make_seq(1, 40)
    seq_train_1 = _make_seq(2, 42)
    seq_sel_uf = _make_seq(3, 44)
    seq_sel_hom = _make_seq(4, 46)
    seq_ms_wt = _make_seq(5, 48)
    seq_contact_dom = _make_seq(6, 50)

    save_packed_split_npz(
        nat_dir / "splits" / "train_M2000.npz",
        [
            AnnotatedSequence("tr0", seq_train_0, "1.10.10.10", "1.10.10"),
            AnnotatedSequence("tr1", seq_train_1, "1.10.10.10", "1.10.10"),
        ],
    )
    save_packed_split_npz(
        nat_dir / "splits" / "eval_unseen_fold.npz",
        [AnnotatedSequence("uf0", seq_sel_uf, "2.40.50.10", "2.40.50")],
    )
    save_packed_split_npz(
        nat_dir / "splits" / "eval_unseen_homolog_M2000.npz",
        [AnnotatedSequence("hm0", seq_sel_hom, "1.10.10.10", "1.10.10")],
    )

    # Independent sequences for Panels 2, 3, 4
    ind_hom_0 = _make_seq(201, 44)
    ind_hom_shared_dup = _make_seq(202, 46)  # Appears in BOTH unseen_homolog.jsonl & eval_global_natural.npz
    ind_glob_only = _make_seq(203, 50)

    # eval_global_natural.npz includes: 1 overlapping train_M2000 seq + 1 cross-source dup + 1 unique clean seq
    save_packed_split_npz(
        nat_dir / "splits" / "eval_global_natural.npz",
        [
            AnnotatedSequence("gl_leak", seq_train_0, "1.10.10.10", "1.10.10"),
            AnnotatedSequence("gl_dup", ind_hom_shared_dup, "1.10.10.10", "1.10.10"),
            AnnotatedSequence("gl_clean", ind_glob_only, "3.20.20.10", "3.20.20"),
        ],
    )

    atomic_write_gzip_json(
        nat_dir / "benchmarks" / "megascale_ddg.json.gz",
        {
            "schema": "stage2_megascale_ddg",
            "domains": [
                {
                    "wt_name": "ms_wt_0",
                    "wildtype": seq_ms_wt,
                    "stratum": "unseen_fold_natural",
                    "variants": [[0, seq_ms_wt[0], "A" if seq_ms_wt[0] != "A" else "G", 0.5]],
                }
            ],
        },
    )
    atomic_write_json_with_sha256(
        nat_dir / "benchmarks" / "unseen_fold_contacts_meta.json",
        {
            "schema": "stage2_unseen_fold_contacts",
            "n_domains": 1,
            "domains": [
                {
                    "domain_id": "dom_sel_0",
                    "sequence": seq_contact_dom,
                    "length": len(seq_contact_dom),
                    "cath_topology": "2.60.40",
                }
            ],
        },
    )

    # Panel 1 (held-out-topology domain metadata): 2 SHA leaks (eval_unseen_fold + megascale), 3 topology evictions
    # (not held out / selection unseen-fold topology / selection contact topology), 1 duplicate, N_PANEL1_CLEAN clean
    clean_topologies = ("3.30.70", "3.40.50", "3.10.20")
    panel1_domains = [
        {"domain_id": "p1_leak_sel", "sequence": seq_sel_uf, "cath_topology": "3.30.70"},
        {"domain_id": "p1_leak_ms", "sequence": seq_ms_wt, "cath_topology": "3.30.70"},
        {"domain_id": "p1_not_held_out", "sequence": _make_seq(150, 44), "cath_topology": "1.20.5"},
        {"domain_id": "p1_sel_uf_topology", "sequence": _make_seq(151, 44), "cath_topology": "2.40.50"},
        {"domain_id": "p1_sel_contact_topology", "sequence": _make_seq(152, 44), "cath_topology": "2.60.40"},
        {"domain_id": "p1_dup", "sequence": _make_seq(100, 40), "cath_topology": clean_topologies[0]},
    ]
    panel1_domains += [
        {
            "domain_id": f"p1_clean_{i}",
            "sequence": _make_seq(100 + i, 40 + i % 8),
            "cath_topology": clean_topologies[i % len(clean_topologies)],
            "cath_superfamily": f"{clean_topologies[i % len(clean_topologies)]}.{10 + i % 2}",
        }
        for i in range(N_PANEL1_CLEAN)
    ]
    panel1_meta = base_dir / "multimodal_3d_bundle" / "benchmarks" / "unseen_fold_contacts_meta.json"
    atomic_write_json_with_sha256(
        panel1_meta,
        {"schema": "multimodal_unseen_fold_contacts", "n_domains": len(panel1_domains), "domains": panel1_domains},
    )
    atomic_write_json_with_sha256(
        nat_dir / "bundle_manifest.json",
        {"unseen_fold_topologies": ["2.40.50", "2.60.40", *clean_topologies]},
    )
    atomic_write_json_with_sha256(
        nat_dir / "decontamination_audit_receipt.json",
        {
            "layer1_annotation_shield": {"held_out_cath_t_topologies": 5, "held_out_cath_h_superfamilies": 9},
            "layer2_diamond_ultra_sensitive_shield": {
                "mode": "diamond blastp --ultra-sensitive --masking 0",
                "strict_lt30_targets_by_source": {"cath_contacts_mm": len(panel1_domains)},
                "max_kept_pident_vs_strict_30": 29.9,
            },
            "layer3_foldseek_structural_shield": {
                "unseen_fold_3d_structures_screened": len(panel1_domains),
                "tm_threshold": 0.5,
                "lddt_threshold": 0.6,
            },
        },
    )

    # Panel 2 (`unseen_homolog.jsonl`): 1 leaked (eval_unseen_homolog_M2000) + 2 clean
    _write_jsonl(
        oab_dir / "splits" / "unseen_homolog.jsonl",
        [
            {"record_id": "uh_leak", "sequence": seq_sel_hom, "seq_sha256": seq_sha256(seq_sel_hom)},
            {"record_id": "uh_ind_0", "sequence": ind_hom_0, "seq_sha256": seq_sha256(ind_hom_0)},
            {"record_id": "uh_ind_dup", "sequence": ind_hom_shared_dup, "seq_sha256": seq_sha256(ind_hom_shared_dup)},
        ],
    )

    # Panel 3 (`paired_3d_panel.jsonl` + `panel_3d_coords.npz`):
    #   - 1 leaked (unseen_fold_contacts_meta.json sequence)
    #   - 1 clean [L, 3] CA-only trace (exercises reconstruct_ncaco_from_ca_trace & 3Di fallback)
    #   - 1 clean [L, 4, 3] native [N, CA, C, O] tensor
    ind_3d_ca_seq = _make_seq(301, 56)
    ind_3d_ncaco_seq = _make_seq(302, 60)
    coords_dict = {
        "k_leak_contact": _make_folded_ncaco(len(seq_contact_dom), 1),
        "k_ind_ca_only": _make_folded_ca_trace(len(ind_3d_ca_seq), 2),
        "k_ind_ncaco": _make_folded_ncaco(len(ind_3d_ncaco_seq), 3),
    }
    np.savez_compressed(oab_dir / "splits" / "panel_3d_coords.npz", **coords_dict)
    _write_jsonl(
        oab_dir / "splits" / "paired_3d_panel.jsonl",
        [
            {
                "record_id": "p3_leak",
                "coords_key": "k_leak_contact",
                "domain_group": "natural_cath_s40",
                "sequence": seq_contact_dom,
                "seq_sha256": seq_sha256(seq_contact_dom),
                "three_di_seq": "",
            },
            {
                "record_id": "p3_ca_only",
                "coords_key": "k_ind_ca_only",
                "domain_group": "de_novo_zero_hit",
                "sequence": ind_3d_ca_seq,
                "seq_sha256": seq_sha256(ind_3d_ca_seq),
                "three_di_seq": "",
            },
            {
                "record_id": "p3_ncaco",
                "coords_key": "k_ind_ncaco",
                "domain_group": "natural_cath_s40",
                "sequence": ind_3d_ncaco_seq,
                "seq_sha256": seq_sha256(ind_3d_ncaco_seq),
                "three_di_seq": "",
            },
        ],
    )

    # Panel 4 (`proteingym_substitutions.json.gz`):
    #   - Assay 0: leaked WT (matches MegaScale seq_ms_wt) -> must be evicted!
    #   - Assay 1: leaked WT (matches train_M2000 seq_train_1) -> must be evicted!
    #   - Assay 2 (`unseen_fold`, L=48): DMS scores deliberately ANTI-correlated with `anti_corr_model`
    #              masked-marginal log-odds so signed Spearman rho is strictly NEGATIVE (~ -1.0) when abs() is absent!
    #   - Assay 3 (`seen_fold` -> normalized to `seen_homolog`, L=92 > toy max_seq_len=64):
    #              exercises centered `max_seq_len` windowing across N-term, middle, and C-term mutations!
    pg_uf_wt = _make_seq(401, 48)
    pg_sh_long_wt = _make_seq(402, 92)

    def _build_variants(wt: str, positions: list[int], *, invert_for_model: PanModalArenaModel | None = None) -> list[list[Any]]:
        wt_enc = encode_aa_sequence(wt).astype(np.int64)
        out_vars: list[list[Any]] = []
        for idx_p, p0 in enumerate(positions):
            wt_ch = wt[p0]
            alt_candidates = [ch for ch in "ACDEFGHIKLMNPQRSTVWY" if ch != wt_ch]
            mut_ch = alt_candidates[(idx_p * 3) % len(alt_candidates)]
            if invert_for_model is not None:
                inp = wt_enc.copy()
                inp[p0] = MASK_AA_ID
                with torch.no_grad():
                    inp_t = torch.from_numpy(inp[None, :]).long()
                    val_t = torch.ones_like(inp_t, dtype=torch.bool)
                    lp = F.log_softmax(invert_for_model(inp_t, val_t).aa_logits[0, p0].float(), dim=-1)
                    mm = float(lp[AA20.index(mut_ch)].item() - lp[AA20.index(wt_ch)].item())
                score = -mm - 1e-4 * float(idx_p)
            else:
                score = float(idx_p) * 0.25 - 0.5
            out_vars.append([f"{wt_ch}{p0 + 1}{mut_ch}", round(score, 6)])
        return out_vars

    pg_payload = {
        "schema": "stage2_proteingym_substitutions",
        "assays": [
            {
                "dms_id": "LEAK_MS_ASSAY",
                "cluster_id": "CL_LEAK_0",
                "fold_stratum": "unseen_fold",
                "wildtype": seq_ms_wt,
                "variants": _build_variants(seq_ms_wt, [1, 3, 5, 7, 9]),
            },
            {
                "dms_id": "LEAK_TRAIN_ASSAY",
                "cluster_id": "CL_LEAK_1",
                "fold_stratum": "seen_fold",
                "wildtype": seq_train_1,
                "variants": _build_variants(seq_train_1, [2, 4, 6, 8, 10]),
            },
            {
                "dms_id": "IND_UF_ANTICORR",
                "cluster_id": "CL_IND_UF",
                "fold_stratum": "unseen_fold",
                "wildtype": pg_uf_wt,
                "variants": _build_variants(
                    pg_uf_wt, [2, 6, 10, 14, 18, 22, 26, 30], invert_for_model=anti_corr_model
                ),
            },
            {
                "dms_id": "IND_SH_WINDOWED_LONG",
                "cluster_id": "CL_IND_SH",
                "fold_stratum": "seen_fold",
                "wildtype": pg_sh_long_wt,
                "variants": _build_variants(pg_sh_long_wt, [2, 15, 45, 72, 89]),
            },
        ],
    }
    atomic_write_gzip_json(nat_dir / "benchmarks" / "proteingym_substitutions.json.gz", pg_payload)

    return {
        "natural_bundle_dir": nat_dir,
        "open_audit_dir": oab_dir,
        "unseen_fold_panel_meta": panel1_meta,
        "leaked_shas": {
            seq_sha256(seq_train_0),
            seq_sha256(seq_train_1),
            seq_sha256(seq_sel_uf),
            seq_sha256(seq_sel_hom),
            seq_sha256(seq_ms_wt),
            seq_sha256(seq_contact_dom),
        },
    }


def test_build_3seed_queue_json_canonical_ids_and_config_hashes(tmp_path: Path) -> None:
    """Verify `--build-3seed-queue-json` emits 9 semantic `ArenaRunSpec` entries matching sealed seed-1 configs."""
    assert SUMMARY_SCHEMA == "infosd_natural_m2000_top3_multiseed_independent_summary"
    assert CHECKPOINT_EVAL_CACHE_SCHEMA == "infosd_natural_m2000_independent_ckpt_eval_cache"
    assert DEFAULT_SUMMARY_OUT_JSON == Path(
        "results/flagship_sizing_and_pretraining/panmodal_flagship/natural_m2000_multiseed_independent/"
        "natural_m2000_multiseed_independent_summary.json"
    )
    assert NATURAL_M2000_TOP3_FINALISTS == STEP2_M2000_TOP3_FINALISTS

    q_path = tmp_path / "natural_m2000_top3_3seed_queue.json"
    rc = main(["--build-3seed-queue-json", str(q_path)])
    assert rc == 0
    assert q_path.is_file()
    sha_sidecar = q_path.with_name(f"{q_path.name}.sha256")
    assert sha_sidecar.is_file()
    assert sha_sidecar.read_text(encoding="utf-8").split()[0] == sha256_file(q_path)

    raw_doc = json.loads(q_path.read_text(encoding="utf-8"))
    assert raw_doc["schema"] == ARENA_QUEUE_SCHEMA
    assert raw_doc["n_runs"] == 9
    assert_no_forbidden_infra_strings(raw_doc, label="test_queue_json")

    specs = load_arena_queue_json(q_path)
    assert len(specs) == 9

    seen_run_ids: set[str] = set()
    cfg_shas_by_fam: dict[str, set[str]] = {f.arch_family: set() for f in NATURAL_M2000_TOP3_FINALISTS}

    for sp in specs:
        assert sp.pool_type == "natural"
        assert sp.natural_arm_id == "M2000"
        assert sp.model_spec.scale_tier == "35m_iso_active"
        assert sp.objective == "mlm_15"
        assert sp.epochs == 24
        assert sp.milestone_epochs == (4, 8, 12, 16, 20, 24)
        assert sp.global_batch_size == 128
        assert sp.micro_batch_size == 32
        assert sp.optimizer == "muon"
        assert sp.muon_lr == pytest.approx(0.02)
        assert sp.weight_decay == pytest.approx(0.01)
        assert sp.lr_schedule == "wsd"
        assert sp.precision == "bf16"
        assert sp.max_eval_sequences == 512
        assert sp.seed in DEFAULT_SEEDS
        assert sp.run_id == resolve_finalist_run_id(sp.model_spec.arch_family, sp.seed)
        assert not sp.run_id.startswith("step2_")
        assert not sp.run_id.startswith("s3_5_")

        seen_run_ids.add(sp.run_id)
        _, cfg_sha = canonical_config_snapshot_and_sha256(sp)
        cfg_shas_by_fam[sp.model_spec.arch_family].add(cfg_sha)

        if sp.seed == CANONICAL_SEED1 and CANONICAL_STEP2_RUNS_DIR.is_dir():
            legacy_rid = f"step2_{sp.run_id}"
            rec_path = CANONICAL_STEP2_RUNS_DIR / f"{legacy_rid}.json"
            if rec_path.is_file():
                _, legacy_cfg_sha = canonical_config_snapshot_and_sha256(replace(sp, run_id=legacy_rid))
                verify_run_id_config_integrity(
                    run_id=legacy_rid,
                    expected_config_sha256=legacy_cfg_sha,
                    receipt_paths=[rec_path],
                )

    assert len(seen_run_ids) == 9
    assert "nat_m2000_35m_iso_active_isd_champion_moe_attnres_se3_mlm_15" in seen_run_ids
    assert "nat_m2000_35m_iso_active_isd_champion_moe_engram_attnres_se3_mlm_15" in seen_run_ids
    assert "nat_m2000_35m_iso_active_sota_aido_moe_iso_active_mlm_15" in seen_run_ids
    assert "nat_m2000_35m_iso_active_sota_aido_moe_iso_active_mlm_15_seed20261217" in seen_run_ids
    assert "nat_m2000_35m_iso_active_isd_champion_moe_attnres_se3_mlm_15_seed20261227" in seen_run_ids

    for fam, shas in cfg_shas_by_fam.items():
        assert len(shas) == 3, f"Expected 3 distinct config_sha256 values across seeds for {fam}"


def test_forbidden_selection_shas_strict_eviction_across_all_4_panels(tmp_path: Path) -> None:
    """Verify `forbidden_selection_shas` strictly evicts all 5 selection sources across all 4 panels."""
    fx = _build_synthetic_bundles(tmp_path)
    panels = build_independent_holdout_panels(
        fx["natural_bundle_dir"], fx["open_audit_dir"], fx["unseen_fold_panel_meta"]
    )

    assert fx["leaked_shas"].issubset(panels.forbidden_selection_shas)
    assert len(panels.forbidden_selection_shas) == 6

    audit = panels.disjointness_audit
    assert audit["zero_selection_overlap_verified"] is True

    # Panel 1: 36 raw -> 2 SHA evictions, 3 topology evictions, 1 internal dup -> 30 retained
    p1_aud = audit["panel1_independent_unseen_fold"]
    assert p1_aud["n_pre_filter"] == N_PANEL1_CLEAN + 6
    assert p1_aud["n_evicted_selection_overlap"] == 2
    assert p1_aud["sha_overlap_by_selection_source"] == {
        "train_m2000": 0,
        "eval_unseen_fold": 1,
        "eval_unseen_homolog_m2000": 0,
        "megascale_wt": 1,
        "unseen_fold_contacts": 0,
    }
    assert p1_aud["n_evicted_by_topology"] == {
        "not_in_corpus_held_out_topologies": 1,
        "train_m2000_cath_topologies": 0,
        "selection_eval_unseen_fold_topologies": 1,
        "selection_unseen_fold_contact_topologies": 1,
    }
    assert p1_aud["n_dedup_dropped"] == 1
    assert p1_aud["n_post_filter"] == N_PANEL1_CLEAN
    assert p1_aud["n_distinct_cath_topologies_post_filter"] == 3
    assert p1_aud["corpus_leakage_filters_passed"]["layer2_diamond_strict_lt30"]["n_targets_in_source"] == 36
    assert not (set(panels.panel1_shas) & fx["leaked_shas"])
    assert audit["secondary_selection_split_unseen_fold"]["n_sequences"] == 1
    assert audit["secondary_selection_split_unseen_fold"]["finalist_selection_seed"] == FINALIST_SELECTION_SEED

    # Panel 1 fails fast once filtering leaves fewer than MIN_UNSEEN_FOLD_PANEL_CHAINS domains
    meta_doc = json.loads(fx["unseen_fold_panel_meta"].read_text(encoding="utf-8"))
    meta_doc["domains"] = meta_doc["domains"][:-2]
    atomic_write_json_with_sha256(fx["unseen_fold_panel_meta"], meta_doc)
    with pytest.raises(RuntimeError, match=f"fewer than the required {MIN_UNSEEN_FOLD_PANEL_CHAINS}"):
        build_independent_holdout_panels(fx["natural_bundle_dir"], fx["open_audit_dir"], fx["unseen_fold_panel_meta"])

    # Panel 2: 3 unseen_homolog + 3 eval_global_natural = 6 raw -> 2 evicted + 1 cross-source dup -> 3 retained
    p2_aud = audit["panel2_independent_unseen_homolog_and_global_natural"]
    assert p2_aud["n_pre_filter"] == 6
    assert p2_aud["n_evicted_selection_overlap"] == 2
    assert p2_aud["n_dedup_dropped"] == 1
    assert p2_aud["n_post_filter"] == 3
    assert not (set(panels.panel2_shas) & fx["leaked_shas"])

    # Panel 3: 3 raw -> 1 evicted (unseen_fold_contacts_meta) -> 2 retained (1 CA-reconstructed + 1 native 4-atom)
    p3_aud = audit["panel3_independent_paired_3d_and_contacts"]
    assert p3_aud["n_pre_filter"] == 3
    assert p3_aud["n_evicted_selection_overlap"] == 1
    assert p3_aud["n_post_filter"] == 2
    assert p3_aud["n_reconstructed_from_ca_trace"] == 1
    assert p3_aud["n_native_ncaco_4atom"] == 1
    for dom in panels.panel3_domains:
        assert dom.seq_sha256 not in fx["leaked_shas"]
        assert dom.coords_ncaco.shape == (len(dom.sequence), 4, 3)
        assert dom.cb_xyz.shape == (len(dom.sequence), 3)
        assert dom.z1_ids.shape == (len(dom.sequence),)

    # Panel 4: 4 raw assays -> 2 evicted (megascale WT + train_M2000 WT) -> 2 retained
    p4_aud = audit["panel4_independent_proteingym_dms"]
    assert p4_aud["n_pre_filter"] == 4
    assert p4_aud["n_evicted_selection_overlap"] == 2
    assert p4_aud["n_post_filter"] == 2
    assert p4_aud["post_filter_by_stratum"] == {"seen_homolog": 1, "unseen_fold": 1}
    assert {a.dms_id for a in panels.panel4_assays} == {"IND_UF_ANTICORR", "IND_SH_WINDOWED_LONG"}


def test_end_to_end_multiseed_independent_eval_signed_spearman_b_ext_0_and_caching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all 3 finalists across 2 seeds, signed Spearman (no abs), B_ext=0 contacts, stats, and cache."""
    seeds = (20261207, 20261217)
    runs_dir_seed1 = tmp_path / "runs_seed1"
    runs_dir_extra = tmp_path / "runs_extra"
    ckpt_dir = tmp_path / "checkpoints"
    cache_dir = tmp_path / "eval_cache"
    out_json = tmp_path / "summary" / "natural_m2000_multiseed_independent_summary.json"
    runs_dir_seed1.mkdir(parents=True)
    runs_dir_extra.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)

    # Instantiate deterministic toy models (max_seq_len=64 so L=92 assay exercises centered windowing)
    models_by_key: dict[tuple[str, int], PanModalArenaModel] = {}
    sel_univ_expected: dict[tuple[str, int], float] = {}

    for f_i, fin in enumerate(STEP2_M2000_TOP3_FINALISTS):
        mspec = build_toy_arena_spec(fin.arch_family, max_seq_len=64)
        for s_i, s in enumerate(seeds):
            torch.manual_seed(int(s) + 31 * f_i)
            model = PanModalArenaModel(mspec)
            model.eval()
            models_by_key[(fin.arch_family, s)] = model

            rid = resolve_finalist_run_id(fin.arch_family, s)
            rspec = ArenaRunSpec(
                run_id=rid,
                pool_type="natural",
                model_spec=mspec,
                objective="mlm_15",
                epochs=24,
                milestone_epochs=(4, 8, 12, 16, 20, 24),
                global_batch_size=128,
                micro_batch_size=32,
                natural_arm_id="M2000",
                seed=s,
                extra_tags={"arena_track": "natural_panmodal_subsets", "arch_label": fin.arch_label},
            )
            _, cfg_sha = canonical_config_snapshot_and_sha256(rspec)
            dh_val = 0.30 + 0.02 * float(2 - f_i) + 0.005 * float(s_i)
            sel_univ_expected[(fin.arch_family, s)] = dh_val

            receipt_doc = {
                "schema": ARENA_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": rid,
                "pool_type": "natural",
                "config_sha256": cfg_sha,
                "run_spec": rspec.to_dict(),
                "training_geometry": {"total_steps": TOY_TOTAL_STEPS},
                "wall_sec": 100.0 + 10.0 * f_i + s_i,
                "generalization_window_fit": {"E_gen_epochs": 16.0 + f_i, "W_window": None},
                "final_milestone": {
                    "epoch": 24,
                    "arm_id": "M2000",
                    "H_train": 3.90,
                    "H_unseen_homolog": 3.94,
                    "H_unseen_homolog_at_T_uf": 3.94,
                    "H_unseen_fold": float(LOG2_20 - dh_val + 0.0002),
                    "H_unseen_fold_cal": float(LOG2_20 - dh_val),
                    "Delta_cal": 0.0002,
                    "optimal_temperature": 1.02,
                    "delta_h_univ_cal": dh_val,
                    "delta_h_spec_cal": 0.055,
                    "delta_h_res": 0.040,
                    "lr_contact_p_at_l": 0.08 - 0.02 * f_i,
                    "lr_contact_auroc": 0.71 - 0.05 * f_i,
                    "final_burial_r2": 0.24 - 0.04 * f_i,
                    "peak_burial_r2": 0.25 - 0.02 * f_i,
                    "erasure_drop": 0.01 + 0.02 * f_i,
                    "ddg_unseen_spearman": 0.15,
                    "ddg_seen_spearman": 0.10,
                    "ddg_de_novo_spearman": 0.05,
                    "ddg_ood_unseen_and_de_novo_spearman": 0.08,
                    "ddg_overall_spearman": 0.09,
                    "b_ext_3d_cal": None if fin.arch_family == "sota_aido_moe" else (0.26 + 0.01 * s_i),
                    "b_ext_homolog_cal": None if fin.arch_family == "sota_aido_moe" else 0.02,
                },
            }
            target_rdir = runs_dir_seed1 if s == CANONICAL_SEED1 else runs_dir_extra
            atomic_write_json_with_sha256(target_rdir / f"{rid}.json", receipt_doc)

            ckpt_payload = {
                "schema": ARENA_CHECKPOINT_SCHEMA,
                "run_id": rid,
                "config_sha256": cfg_sha,
                "run_spec": rspec.to_dict(),
                "completed_epoch": 24,
                "global_step": TOY_TOTAL_STEPS,
                "model_state_dict": model.state_dict(),
            }
            atomic_torch_save_streaming_sha256(ckpt_dir / f"{rid}.ckpt.pt", ckpt_payload)

    # Anti-correlate IND_UF_ANTICORR specifically against seed-1 `isd_champion_moe_attnres_se3`
    fx = _build_synthetic_bundles(
        tmp_path,
        anti_corr_model=models_by_key[("isd_champion_moe_attnres_se3", CANONICAL_SEED1)],
    )

    # Wrap PanModalArenaModel.forward to verify unmasked contact forward passes NEVER receive B_ext > 0 inputs
    orig_forward = PanModalArenaModel.forward
    unmasked_contact_b_ext_leaks: list[str] = []
    forward_call_count = 0

    def _checked_forward(self: PanModalArenaModel, input_ids: torch.Tensor, *f_args: Any, **f_kwargs: Any) -> Any:
        nonlocal forward_call_count
        forward_call_count += 1
        has_mask_tok = bool((input_ids == MASK_AA_ID).any().item())
        if not has_mask_tok:
            # Every unmasked forward pass in Mode 2 is a Panel 3 pure-sequence contact readout -> must have B_ext = 0
            if (
                f_kwargs.get("coords_xyz") is not None
                or f_kwargs.get("coords_ncaco") is not None
                or f_kwargs.get("z1_ids") is not None
                or f_kwargs.get("homolog_ids") is not None
            ):
                unmasked_contact_b_ext_leaks.append(self.spec.arch_family)
        return orig_forward(self, input_ids, *f_args, **f_kwargs)

    monkeypatch.setattr(PanModalArenaModel, "forward", _checked_forward)

    cli_args = [
        "--eval-independent-and-summarize",
        "--runs-dir",
        str(runs_dir_seed1),
        "--runs-dir",
        str(runs_dir_extra),
        "--checkpoints-dir",
        str(ckpt_dir),
        "--natural-bundle-dir",
        str(fx["natural_bundle_dir"]),
        "--open-audit-dir",
        str(fx["open_audit_dir"]),
        "--unseen-fold-panel-meta",
        str(fx["unseen_fold_panel_meta"]),
        "--cache-dir",
        str(cache_dir),
        "--out-json",
        str(out_json),
        "--seeds",
        "20261207,20261217",
        "--num-mlm-draws",
        "2",
        "--batch-size",
        "8",
        "--precision",
        "fp32",
        "--device",
        "cpu",
        "--single-gpu",
    ]
    rc = main(cli_args)
    assert rc == 0
    assert not unmasked_contact_b_ext_leaks, f"Detected non-zero B_ext during contact eval: {unmasked_contact_b_ext_leaks}"
    assert forward_call_count > 0

    assert out_json.is_file()
    out_sha_p = out_json.with_name(f"{out_json.name}.sha256")
    assert out_sha_p.is_file()
    assert out_sha_p.read_text(encoding="utf-8").split()[0] == sha256_file(out_json)

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["schema"] == SUMMARY_SCHEMA
    assert summary["status"] == "complete"
    assert_no_forbidden_infra_strings(summary, label="summary_receipt")

    # 1. Selection split 3-seed summary exact mean, sample_std (ddof=1), pop_std (ddof=0), and paired diffs
    sel_tbl = summary["selection_split_3seed_summary"]
    c_vals = np.array(
        [sel_univ_expected[("isd_champion_moe_attnres_se3", s)] for s in seeds],
        dtype=np.float64,
    )
    a_vals = np.array(
        [sel_univ_expected[("sota_aido_moe", s)] for s in seeds],
        dtype=np.float64,
    )
    c_stat = sel_tbl["by_model"]["isd_champion_moe_attnres_se3"]["metrics"]["delta_h_shared_cal"]
    assert c_stat["mean"] == pytest.approx(float(np.mean(c_vals)))
    assert c_stat["sample_std"] == pytest.approx(float(np.std(c_vals, ddof=1)))
    assert c_stat["pop_std"] == pytest.approx(float(np.std(c_vals, ddof=0)))
    assert c_stat["min"] == pytest.approx(float(np.min(c_vals)))
    assert c_stat["max"] == pytest.approx(float(np.max(c_vals)))

    paired_sel = sel_tbl["paired_seed_differences"]["isd_champion_moe_attnres_se3_minus_sota_aido_moe"][
        "delta_h_shared_cal"
    ]
    assert paired_sel["mean"] == pytest.approx(float(np.mean(c_vals - a_vals)))
    assert paired_sel["all_seeds_positive"] is True
    assert paired_sel["better_direction"] == "higher"
    assert paired_sel["n_seeds_first_better"] == 2
    assert paired_sel["first_model_seed_sd"] == pytest.approx(float(np.std(c_vals, ddof=1)))
    assert paired_sel["second_model_seed_sd"] == pytest.approx(float(np.std(a_vals, ddof=1)))
    assert "verdict" not in json.dumps(summary)

    # 2. Independent holdout summary across all 3 models & all 4 panels
    ind_tbl = summary["independent_holdout_3seed_summary"]
    assert set(ind_tbl["by_model"].keys()) == {
        "isd_champion_moe_attnres_se3",
        "isd_champion_moe_engram_attnres_se3",
        "sota_aido_moe",
    }
    assert set(ind_tbl["paired_seed_differences"].keys()) == {
        "isd_champion_moe_attnres_se3_minus_sota_aido_moe",
        "isd_champion_moe_engram_attnres_se3_minus_sota_aido_moe",
        "engram_minus_no_engram",
    }

    # Verify 3D external conditioning gain is populated for ISD champions and None for pure-seq sota_aido_moe
    assert ind_tbl["by_model"]["isd_champion_moe_attnres_se3"]["metrics"]["b_ext_3d_cal_ind"]["mean"] is not None
    assert (
        ind_tbl["by_model"]["isd_champion_moe_engram_attnres_se3"]["metrics"]["b_ext_3d_cal_ind"]["mean"] is not None
    )
    assert ind_tbl["by_model"]["sota_aido_moe"]["metrics"]["b_ext_3d_cal_ind"]["mean"] is None

    # Verify delta_h_univ_cal_ind == LOG2_20 - H_ind_unseen_fold_cal and signed negative Spearman preserved!
    champ_seed1_uf_rho = ind_tbl["by_model"]["isd_champion_moe_attnres_se3"]["metrics"][
        "proteingym_unseen_fold_spearman_ind"
    ]["per_seed"][str(CANONICAL_SEED1)]
    assert champ_seed1_uf_rho is not None and champ_seed1_uf_rho < -0.95

    # Secondary selection-split panel: scored only for seeds outside the finalist selection, with its caveat
    sec_tbl = summary["secondary_selection_split_unseen_fold_summary"]
    assert sec_tbl["seeds"] == [20261217]
    assert "selected" in sec_tbl["caveat"]
    sec_champ = sec_tbl["by_model"]["isd_champion_moe_attnres_se3"]["metrics"]["H_secondary_selection_uf_cal"]
    assert sec_champ["n_seeds"] == 1

    for rec in summary["per_checkpoint_independent_evaluations"]:
        assert rec["checkpoint_global_step"] == rec["checkpoint_total_steps"] == TOY_TOTAL_STEPS
        assert ("H_secondary_selection_uf_cal" in rec) == (rec["seed"] != FINALIST_SELECTION_SEED)
        assert rec["delta_h_shared_cal_ind"] == pytest.approx(LOG2_20 - rec["H_ind_unseen_fold_cal"])
        assert rec["delta_h_family_cal_ind"] == pytest.approx(
            rec["H_ind_unseen_fold_cal"] - rec["H_ind_homolog_at_T_uf"]
        )
        assert rec["contact_conditioning_mode"] == "pure_sequence_b_ext_0"
        assert 0.0 <= rec["lr_contact_auroc_ind"] <= 1.0
        assert 0.0 <= rec["lr_contact_p_at_l_ind"] <= 1.0
        assert rec["proteingym_seen_homolog_spearman_ind"] is not None
        assert any(a["windowed"] is True for a in rec["proteingym_per_assay_ind"])

    # 3. Re-running with populated --cache-dir must hit disk cache with ZERO model forward passes!
    calls_before_cache_run = forward_call_count
    rc_cached = main(cli_args)
    assert rc_cached == 0
    assert forward_call_count == calls_before_cache_run


@pytest.mark.parametrize("defect", ["corrupt_sidecar", "partial_checkpoint"])
def test_defective_checkpoint_fails_fast(tmp_path: Path, defect: str) -> None:
    """A corrupt `.ckpt.pt.sha256` sidecar or a non-final checkpoint raises before any summary is written."""
    seeds = (20261207,)
    runs_dir = tmp_path / "runs"
    ckpt_dir = tmp_path / "checkpoints"
    runs_dir.mkdir()
    ckpt_dir.mkdir()
    bad_rid = resolve_finalist_run_id(STEP2_M2000_TOP3_FINALISTS[-1].arch_family, CANONICAL_SEED1)

    fx = _build_synthetic_bundles(tmp_path)
    for fin in STEP2_M2000_TOP3_FINALISTS:
        mspec = build_toy_arena_spec(fin.arch_family, max_seq_len=64)
        model = PanModalArenaModel(mspec)
        rid = resolve_finalist_run_id(fin.arch_family, CANONICAL_SEED1)
        rspec = ArenaRunSpec(run_id=rid, pool_type="natural", model_spec=mspec, natural_arm_id="M2000", seed=seeds[0])
        _, cfg_sha = canonical_config_snapshot_and_sha256(rspec)
        atomic_write_json_with_sha256(
            runs_dir / f"{rid}.json",
            {
                "schema": ARENA_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": rid,
                "pool_type": "natural",
                "config_sha256": cfg_sha,
                "run_spec": rspec.to_dict(),
                "training_geometry": {"total_steps": TOY_TOTAL_STEPS},
                "final_milestone": {"epoch": 24, "delta_h_univ_cal": 0.31},
            },
        )
        partial = defect == "partial_checkpoint" and rid == bad_rid
        atomic_torch_save_streaming_sha256(
            ckpt_dir / f"{rid}.ckpt.pt",
            {
                "schema": ARENA_CHECKPOINT_SCHEMA,
                "run_id": rid,
                "run_spec": rspec.to_dict(),
                "global_step": 992 if partial else TOY_TOTAL_STEPS,
                "model_state_dict": model.state_dict(),
            },
        )

    if defect == "corrupt_sidecar":
        bad_sidecar = ckpt_dir / f"{bad_rid}.ckpt.pt.sha256"
        bad_sidecar.write_text(f"{hashlib.sha256(b'corrupted').hexdigest()}  {bad_rid}.ckpt.pt\n", encoding="utf-8")
        expected_error = "SHA-256 mismatch"
    else:
        expected_error = f"Non-final checkpoint for {bad_rid}: .*global_step=992, expected total_steps={TOY_TOTAL_STEPS}"

    out_json = tmp_path / "out.json"
    with pytest.raises(RuntimeError, match=expected_error):
        main(
            [
                "--eval-independent-and-summarize",
                "--runs-dir",
                str(runs_dir),
                "--checkpoints-dir",
                str(ckpt_dir),
                "--natural-bundle-dir",
                str(fx["natural_bundle_dir"]),
                "--open-audit-dir",
                str(fx["open_audit_dir"]),
                "--unseen-fold-panel-meta",
                str(fx["unseen_fold_panel_meta"]),
                "--out-json",
                str(out_json),
                "--seeds",
                "20261207",
                "--num-mlm-draws",
                "1",
                "--precision",
                "fp32",
                "--device",
                "cpu",
                "--single-gpu",
            ]
        )
    assert not out_json.exists()


def test_two_rank_gloo_ddp_3seed_equivalence_with_single_rank(tmp_path: Path) -> None:
    """Verify 2-rank Gloo DDP across all 9 checkpoints (3 models x 3 seeds) matches 1-rank execution."""
    runs_dir = tmp_path / "runs_3seed"
    ckpt_dir = tmp_path / "checkpoints_3seed"
    runs_dir.mkdir()
    ckpt_dir.mkdir()

    fx = _build_synthetic_bundles(tmp_path)
    for f_i, fin in enumerate(STEP2_M2000_TOP3_FINALISTS):
        mspec = build_toy_arena_spec(fin.arch_family, max_seq_len=64)
        for s_i, s in enumerate(DEFAULT_SEEDS):
            torch.manual_seed(int(s) + 17 * f_i)
            model = PanModalArenaModel(mspec)
            rid = resolve_finalist_run_id(fin.arch_family, s)
            rspec = ArenaRunSpec(run_id=rid, pool_type="natural", model_spec=mspec, natural_arm_id="M2000", seed=s)
            _, cfg_sha = canonical_config_snapshot_and_sha256(rspec)
            atomic_write_json_with_sha256(
                runs_dir / f"{rid}.json",
                {
                    "schema": ARENA_RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": rid,
                    "pool_type": "natural",
                    "config_sha256": cfg_sha,
                    "run_spec": rspec.to_dict(),
                    "training_geometry": {"total_steps": TOY_TOTAL_STEPS},
                    "final_milestone": {"epoch": 24, "delta_h_univ_cal": 0.30 + 0.01 * s_i - 0.005 * f_i},
                },
            )
            atomic_torch_save_streaming_sha256(
                ckpt_dir / f"{rid}.ckpt.pt",
                {
                    "schema": ARENA_CHECKPOINT_SCHEMA,
                    "run_id": rid,
                    "run_spec": rspec.to_dict(),
                    "global_step": TOY_TOTAL_STEPS,
                    "model_state_dict": model.state_dict(),
                },
            )

    out_1 = tmp_path / "out_ws1.json"
    out_2 = tmp_path / "out_ws2.json"
    common_args = [
        "--eval-independent-and-summarize",
        "--runs-dir",
        str(runs_dir),
        "--checkpoints-dir",
        str(ckpt_dir),
        "--natural-bundle-dir",
        str(fx["natural_bundle_dir"]),
        "--open-audit-dir",
        str(fx["open_audit_dir"]),
        "--unseen-fold-panel-meta",
        str(fx["unseen_fold_panel_meta"]),
        "--num-mlm-draws",
        "2",
        "--batch-size",
        "2",
        "--precision",
        "fp32",
        "--device",
        "cpu",
        "--single-gpu",
    ]
    assert main([*common_args, "--cache-dir", str(tmp_path / "cache_ws1"), "--out-json", str(out_1)]) == 0

    port = _free_port()
    mp.spawn(
        _ddp_gloo_eval_worker,
        args=(2, port, [*common_args, "--cache-dir", str(tmp_path / "cache_ws2"), "--out-json", str(out_2)]),
        nprocs=2,
        join=True,
    )

    doc_1 = json.loads(out_1.read_text(encoding="utf-8"))
    doc_2 = json.loads(out_2.read_text(encoding="utf-8"))
    assert len(doc_2["per_checkpoint_independent_evaluations"]) == 9

    for fam in ("isd_champion_moe_attnres_se3", "isd_champion_moe_engram_attnres_se3", "sota_aido_moe"):
        m1 = doc_1["independent_holdout_3seed_summary"]["by_model"][fam]["metrics"]
        m2 = doc_2["independent_holdout_3seed_summary"]["by_model"][fam]["metrics"]
        for key in (
            "delta_h_shared_cal_ind",
            "delta_h_family_cal_ind",
            "lr_contact_auroc_ind",
            "lr_contact_p_at_l_ind",
            "proteingym_overall_spearman_ind",
            "b_ext_3d_cal_ind",
        ):
            v1 = m1[key]["mean"]
            v2 = m2[key]["mean"]
            if v1 is None:
                assert v2 is None
            else:
                assert v2 == pytest.approx(v1, abs=1e-5)


def test_legacy_inflight_step2_and_s2_m2000_ms3_receipt_and_checkpoint_loading(tmp_path: Path) -> None:
    """Verify backward-read compatibility with in-flight Cuihu `step2_nat_m2000_*` and `s2_m2000_ms3_*` runs."""
    seeds = (20261207, 20261217)
    runs_dir = tmp_path / "inflight_runs"
    ckpt_dir = tmp_path / "inflight_ckpts"
    cache_dir = tmp_path / "inflight_cache"
    out_json = tmp_path / "natural_m2000_multiseed_independent_summary.json"
    runs_dir.mkdir()
    ckpt_dir.mkdir()

    fx = _build_synthetic_bundles(tmp_path)

    # Mix `step2_nat_m2000_*` (seed 20261207) and `s2_m2000_ms3_*` (seed 20261217) IDs across all 3 finalists!
    for f_i, fin in enumerate(NATURAL_M2000_TOP3_FINALISTS):
        cands_s1 = candidate_finalist_run_ids(fin.arch_family, seeds[0])
        cands_s2 = candidate_finalist_run_ids(fin.arch_family, seeds[1])
        assert f"step2_{fin.base_run_id}" in cands_s1
        assert any(c.startswith("s2_m2000_ms3_") for c in cands_s2)

        mspec = build_toy_arena_spec(fin.arch_family, max_seq_len=64)
        for s_i, s in enumerate(seeds):
            torch.manual_seed(int(s) + 19 * f_i)
            model = PanModalArenaModel(mspec)
            if s == seeds[0]:
                legacy_rid = f"step2_{fin.base_run_id}"
            else:
                legacy_rid = f"s2_m2000_ms3_{fin.arch_family}_seed{s}"

            rspec = ArenaRunSpec(
                run_id=legacy_rid,
                pool_type="natural",
                model_spec=mspec,
                natural_arm_id="M2000",
                seed=s,
            )
            _, cfg_sha = canonical_config_snapshot_and_sha256(rspec)
            atomic_write_json_with_sha256(
                runs_dir / f"{legacy_rid}.json",
                {
                    "schema": ARENA_RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": legacy_rid,
                    "pool_type": "natural",
                    "config_sha256": cfg_sha,
                    "run_spec": rspec.to_dict(),
                    "training_geometry": {"total_steps": TOY_TOTAL_STEPS},
                    "final_milestone": {
                        "epoch": 24,
                        "arm_id": "M2000",
                        "delta_h_univ_cal": 0.31 + 0.01 * s_i - 0.005 * f_i,
                    },
                },
            )
            atomic_torch_save_streaming_sha256(
                ckpt_dir / f"{legacy_rid}.ckpt.pt",
                {
                    "schema": ARENA_CHECKPOINT_SCHEMA,
                    "run_id": legacy_rid,
                    "run_spec": rspec.to_dict(),
                    "global_step": TOY_TOTAL_STEPS,
                    "model_state_dict": model.state_dict(),
                },
            )

    cli_args = [
        "--eval-independent-and-summarize",
        "--runs-dir",
        str(runs_dir),
        "--checkpoints-dir",
        str(ckpt_dir),
        "--natural-bundle-dir",
        str(fx["natural_bundle_dir"]),
        "--open-audit-dir",
        str(fx["open_audit_dir"]),
        "--unseen-fold-panel-meta",
        str(fx["unseen_fold_panel_meta"]),
        "--cache-dir",
        str(cache_dir),
        "--out-json",
        str(out_json),
        "--seeds",
        "20261207,20261217",
        "--num-mlm-draws",
        "1",
        "--batch-size",
        "4",
        "--precision",
        "fp32",
        "--device",
        "cpu",
        "--single-gpu",
    ]
    assert main(cli_args) == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["schema"] == SUMMARY_SCHEMA
    assert len(doc["per_checkpoint_independent_evaluations"]) == 6

    # Downgrade one cache file to LEGACY_CHECKPOINT_EVAL_CACHE_SCHEMA and verify re-run accepts it
    cache_files = sorted(cache_dir.glob("*.eval.json"))
    assert len(cache_files) == 6
    c0_doc = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert c0_doc["schema"] == CHECKPOINT_EVAL_CACHE_SCHEMA
    c0_doc["schema"] = LEGACY_CHECKPOINT_EVAL_CACHE_SCHEMA
    atomic_write_json_with_sha256(cache_files[0], c0_doc)
    assert main(cli_args) == 0


