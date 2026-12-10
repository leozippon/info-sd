"""Unit tests for Pan-Modal Arena & S3.4 NextGen audit hardening fixes (Bugs 2a–2d, provenance, Spot resume, & causal AR)."""
from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.multimodal.rescore_multimodal_checkpoints import (  # noqa: E402
    _rescore_output_filename,
)
from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import (  # noqa: E402
    _make_synthetic_helical_pdb_text,
    save_fast_packed_split_npz,
)
from scripts.panmodal_arena.stage_and_eval_open_sota_xirang import (  # noqa: E402
    _evaluate_model_3tracks_7pillars,
)
from scripts.panmodal_arena.stream_xirang_panmodal_megacorpus import (  # noqa: E402
    _verify_tar_archive_integrity,
    download_url_parallel_ranges,
    prepare_consolidated_3layer_shield,
)
import scripts.panmodal_arena.summarize_panmodal_arena as arena_summarizer  # noqa: E402
from scripts.pure_sequence_flagship.evaluate_pure_sequence_flagship import (  # noqa: E402
    _evaluate_nextgen_open_audit_split_ddp,
    attach_and_summarize_af3_by_temperature,
    evaluate_denovo_generation_pillar,
    evaluate_domainome_pillar,
    evaluate_full_217_proteingym,
    evaluate_megascale_cross_family_ridge,
    should_reuse_cached_final_eval,
)
from src.infosd.architectures.evaluation import build_mini_synthetic_fixture  # noqa: E402
from src.infosd.distributed_eval import (  # noqa: E402
    cleanup_standalone_eval_dist,
    gather_indexed_objects_to_rank0,
    resolve_eval_dist_context,
)
from src.infosd.open_model_audit.cohort import (  # noqa: E402
    AuditSequenceRecord,
    resolve_open_sota_spec,
    seq_sha256,
)
from src.infosd.panmodal_arena.evaluation import (  # noqa: E402
    FamilyHomologBank,
    aggregate_megascale_spearman_rows,
    is_near_identical_homolog_sequence,
    parse_megascale_wt_entries,
)
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    collect_decontamination_shield_fingerprints,
    encode_aa20_bytes,
    family_str_to_uint32,
    parse_ncaco_pdb_bytes,
    run_diamond_against_prebuilt_dmnd,
    screen_batch_layer2_diamond,
    screen_batch_layer3_foldseek_and_3di,
    seq_hash64,
    validate_diamond_shield_db,
    validate_foldseek_shield_targets,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ACTIVE_ISD_CANDIDATE_FAMILIES,
    ARENA_RUN_RECEIPT_SCHEMA,
)
from src.infosd.provenance import (  # noqa: E402
    collect_runtime_provenance,
    verify_run_id_config_integrity,
    write_git_provenance_file,
)
from src.infosd.pure_sequence_flagship import (  # noqa: E402
    AuxGeomConfig,
    BOS_TOKEN_ID,
    NEXTGEN_CKPT_SCHEMA,
    NextGenRunSpec,
    PureSeqNextGenModel,
    build_nextgen_architecture_spec,
    execute_nextgen_run,
)
from src.infosd.supply_demand.corpus import (  # noqa: E402
    AnnotatedSequence,
    BUNDLE_SCHEMA,
    NaturalBundle,
    save_packed_split_npz,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.objectives import encode_aa_sequence  # noqa: E402
from src.infosd.supply_demand.spec import AA20  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. Bug 2a: MegaScale Schema (`"domains"`), Signed Spearman, & No Imputation
# --------------------------------------------------------------------------- #


def test_bug2a_megascale_schema_signed_spearman_and_no_missing_stratum_imputation(
    tmp_path: Path,
) -> None:
    wt_a = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS"
    wt_b = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPN"
    prod_doc = {
        "domains": [
            {
                "name": "dom_unseen_1",
                "wildtype": wt_a,
                "stratum": "unseen_fold_natural",
                "variants": [
                    [0, "A", "C", -1.5],
                    [2, "D", "E", -0.4],
                    [4, "F", "Y", 0.6],
                    [7, "I", "V", 1.8],
                    [10, "M", "L", 2.5],
                ],
            },
            {
                "name": "dom_denovo_1",
                "wildtype": wt_b,
                "stratum": "de_novo_design",
                "variants": [
                    [1, "K", "R", -2.0],
                    [3, "A", "G", -0.8],
                    [6, "A", "V", 0.3],
                    [9, "R", "K", 1.1],
                ],
            },
        ]
    }
    entries = parse_megascale_wt_entries(prod_doc)
    assert len(entries) == 2
    assert {e["stratum"] for e in entries} == {"unseen_fold_natural", "de_novo_design"}

    # Build a minimal NaturalBundle with production `"domains"` MegaScale schema (0 `seen` domains!)
    b_dir = tmp_path / "ms_bundle"
    (b_dir / "splits").mkdir(parents=True)
    (b_dir / "benchmarks").mkdir(parents=True)
    for sp in ("train_M500", "eval_train_sub_M500", "eval_unseen_homolog_M500", "eval_unseen_fold"):
        save_packed_split_npz(
            b_dir / f"splits/{sp}.npz",
            [AnnotatedSequence(seq_id=f"{sp}_0", sequence=wt_a, cath_h="1.10.10.10", cath_t="1.10.10")],
        )
    (b_dir / "bundle_manifest.json").write_text(
        json.dumps({"schema": BUNDLE_SCHEMA, "arms": {"M500": {"m_families": 1}}}),
        encoding="utf-8",
    )
    with gzip.open(b_dir / "benchmarks/megascale_ddg.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(prod_doc, gz)

    fake_ev = SimpleNamespace(
        model_id="hyplm-flash-650m",
        supports_sequence_splits=False,
        supports_3d_panel=False,
        supports_msa_panel=False,
        metadata=lambda: {"model_id": "hyplm-flash-650m"},
    )
    sota_spec = resolve_open_sota_spec("hyplm-flash-650m")

    ctx_single = resolve_eval_dist_context(0, 1)

    # 1) Anti-correlated predictions MUST produce negative Spearman (never abs()!)
    #    and missing `seen` stratum MUST remain `None` (never imputed with `all_rhos`!)
    with patch(
        "src.infosd.open_model_audit.evaluators.score_open_evaluator_mutations_log_odds",
        side_effect=lambda _ev, _wt, muts, **_kw: [-float(idx) for idx, _ in enumerate(muts)],
    ):
        neg_rep = _evaluate_model_3tracks_7pillars(
            sota_spec,
            fake_ev,
            natural_bundle=NaturalBundle(b_dir),
            natural_arm_id="M500",
            open_audit_bundle=None,
            eval_modes=("pure_seq",),
            batch_size=8,
            n_mlm15_draws=1,
            n_loo_probes=2,
            n_mdm_strata=2,
            max_seqs_per_split=0,
            k_homologs=4,
            eval_seed=42,
            ctx=ctx_single,
        )
    neg_res = neg_rep["tracks"]["pure_seq"]
    assert neg_res["ddg_unseen_spearman"] is not None
    assert neg_res["ddg_unseen_spearman"] < -0.95
    assert neg_res["ddg_seen_spearman"] is None
    assert neg_res["n_wt_targets"] == 2
    assert "seen_pool_natural" not in neg_res["ddg_by_stratum"]

    # 2) Positively aligned predictions (`log P(mut) - log P(wt)` positively correlated with stability target)
    with patch(
        "src.infosd.open_model_audit.evaluators.score_open_evaluator_mutations_log_odds",
        side_effect=lambda _ev, _wt, muts, **_kw: [float(idx) for idx, _ in enumerate(muts)],
    ):
        pos_rep = _evaluate_model_3tracks_7pillars(
            sota_spec,
            fake_ev,
            natural_bundle=NaturalBundle(b_dir),
            natural_arm_id="M500",
            open_audit_bundle=None,
            eval_modes=("pure_seq",),
            batch_size=8,
            n_mlm15_draws=1,
            n_loo_probes=2,
            n_mdm_strata=2,
            max_seqs_per_split=0,
            k_homologs=4,
            eval_seed=42,
            ctx=ctx_single,
        )
    pos_res = pos_rep["tracks"]["pure_seq"]
    assert pos_res["ddg_unseen_spearman"] is not None
    assert pos_res["ddg_unseen_spearman"] > 0.95
    assert pos_res["ddg_seen_spearman"] is None

    # 3) Symmetric check: only `seen_pool_natural` present -> `ddg_unseen_spearman` is `None`
    agg_seen_only = aggregate_megascale_spearman_rows([("seen_pool_natural", -0.42)])
    assert agg_seen_only["ddg_seen_spearman"] == pytest.approx(-0.42)
    assert agg_seen_only["ddg_unseen_spearman"] is None

    # 4) Non-empty MegaScale payload yielding 0 valid WTs MUST fail fast with `RuntimeError`
    with pytest.raises(RuntimeError, match="no non-empty 'domains'"):
        parse_megascale_wt_entries({"schema": "megascale_v1", "domains": []})
    with pytest.raises(RuntimeError, match="0 valid WT entries"):
        parse_megascale_wt_entries({"domains": [{"wildtype": "INVALID123", "variants": []}]})

    # 5) Verify real production 412-WT `megascale_ddg.json.gz` parses cleanly when available locally
    real_ms = (
        REPO_ROOT
        / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle/benchmarks/megascale_ddg.json.gz"
    )
    if real_ms.is_file():
        with gzip.open(real_ms, "rt", encoding="utf-8") as fh:
            real_entries = parse_megascale_wt_entries(json.load(fh))
        assert len(real_entries) == 412
        assert sum(1 for e in real_entries if e["stratum"] == "seen_pool_natural") == 226
        assert sum(1 for e in real_entries if e["stratum"] in ("unseen_fold_natural", "de_novo_design")) == 170


# --------------------------------------------------------------------------- #
# 2. Bug 2b: Decontamination Fail-Fast, Shard Shield Stamping, & Archive EOF
# --------------------------------------------------------------------------- #


def test_bug2b_decontamination_fail_fast_manifest_stamping_and_truncated_targz_guard(
    tmp_path: Path,
) -> None:
    diamond_bin = REPO_ROOT / "external/tools/diamond/diamond"

    # 1) Missing or 0-byte `.dmnd` MUST raise `RuntimeError` (never return empty set!)
    q_fa = tmp_path / "q.fasta"
    q_fa.write_text(">q0\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS\n", encoding="utf-8")
    missing_dmnd = tmp_path / "missing.dmnd"
    with pytest.raises(RuntimeError, match="missing"):
        validate_diamond_shield_db(diamond_bin, missing_dmnd)
    with pytest.raises(RuntimeError, match="missing"):
        run_diamond_against_prebuilt_dmnd(
            diamond_bin,
            q_fa,
            missing_dmnd,
            tmp_path / "w_miss",
            tag="t0",
            min_pident=30.0,
            check_twilight_evalue=False,
        )

    empty_dmnd = tmp_path / "empty.dmnd"
    empty_dmnd.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty"):
        screen_batch_layer2_diamond(
            diamond_bin,
            [("q0", "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS")],
            empty_dmnd,
            empty_dmnd,
            tmp_path / "w_empty",
        )

    # 2) Missing/empty Foldseek target DB or empty `target_is_unseen_map` MUST raise `RuntimeError`
    cand_3d = parse_ncaco_pdb_bytes(
        _make_synthetic_helical_pdb_text("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN", bfactor=90.0).encode(
            "utf-8"
        ),
        record_id="AFDB6_P00001",
    )
    assert cand_3d is not None
    fake_exec = tmp_path / "fake_foldseek"
    fake_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_exec.chmod(0o755)
    with pytest.raises(RuntimeError, match="target_is_unseen_map"):
        validate_foldseek_shield_targets(fake_exec, tmp_path / "no_fs_db", {})
    with pytest.raises(RuntimeError):
        screen_batch_layer3_foldseek_and_3di(
            fake_exec,
            [cand_3d],
            tmp_path / "no_fs_db",
            {"t0": True},
            tmp_path / "w_fs",
        )

    # 3) Build a real valid minimal 3-layer shield once, then verify:
    #    (a) `prepare_consolidated_3layer_shield` raises `RuntimeError` if `homolog_50_pairs` is empty;
    #    (b) `collect_decontamination_shield_fingerprints` rejects fake `.dmnd` stubs (`RuntimeError`)
    #        and succeeds with real SHA-256 + byte sizes on the genuine 3-layer shield!
    from tests.panmodal_arena.test_xirang_megacorpus_streamer import _build_minimal_test_shield

    valid_shield = _build_minimal_test_shield(tmp_path / "real_shield_env")
    extracted_foldseek_bin = valid_shield / "bin/foldseek"

    incomplete_pure_seq = tmp_path / "incomplete_pure_seq"
    (incomplete_pure_seq / "splits").mkdir(parents=True)
    save_fast_packed_split_npz(
        incomplete_pure_seq / "splits/eval_unseen_fold.npz",
        [
            AnnotatedSequence(
                seq_id="U1",
                sequence="ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN",
                cath_h="9.90.90.10",
                cath_t="9.90.90",
            )
        ],
    )
    write_json_with_sha256(
        incomplete_pure_seq / "bundle_manifest.json",
        {"schema": BUNDLE_SCHEMA, "unseen_fold_topologies": ["9.90.90"], "benchmarks": {}},
    )
    with pytest.raises(RuntimeError, match="homolog_50_pairs is empty"):
        prepare_consolidated_3layer_shield(
            shield_dir=tmp_path / "bad_shield",
            work_dir=tmp_path / "bad_shield_work",
            s3_4_bundle_dir=incomplete_pure_seq,
            diamond_bin=diamond_bin,
            foldseek_tarball_or_bin=extracted_foldseek_bin,
            threads=2,
            min_free_gib=0.1,
            forbid_root_overlay=False,
        )

    # 4) Shard manifests stamp `decontamination_shields`, `screened_count`, and `evicted_counts`
    shield_stub = tmp_path / "shield_stub"
    shield_stub.mkdir()
    (shield_stub / "holdout_sha256.bin").write_bytes(b"\x01" * 32)
    (shield_stub / "strict_30.dmnd").write_bytes(b"DMND_STUB_30")
    (shield_stub / "homolog_50.dmnd").write_bytes(b"DMND_STUB_50")
    with pytest.raises(RuntimeError):
        collect_decontamination_shield_fingerprints(shield_stub)

    shields_fp = collect_decontamination_shield_fingerprints(valid_shield, require_layer3=True)
    assert "strict_30.dmnd" in shields_fp
    assert shields_fp["strict_30.dmnd"]["size_bytes"] > 0
    assert len(shields_fp["foldseek_target_unseen_map.json"]["sha256"]) == 64

    toks = encode_aa20_bytes("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN")
    assert toks is not None
    seq_manifest = write_sequence_megacorpus_shard(
        tmp_path / "seq_shard_0",
        [(toks, family_str_to_uint32("CATH:1.10.10.10"), seq_hash64("ACDEF"))],
        shard_id="seq_shard_0",
        decontamination_shields=shields_fp,
        screened_count=10,
        evicted_counts={"l1_exact": 1, "l1_annotation": 2, "l2_diamond": 3, "l3_foldseek": 0},
        min_free_gib=0.1,
        forbid_root_overlay=False,
    )
    assert seq_manifest["screened_count"] == 10
    assert seq_manifest["evicted_counts"] == {
        "l1_exact": 1,
        "l1_annotation": 2,
        "l2_diamond": 3,
        "l3_foldseek": 0,
        "kept_count": 1,
    }
    assert seq_manifest["decontamination_shields"]["homolog_50.dmnd"]["sha256"]

    s3d_manifest = write_struct3d_megacorpus_shard(
        tmp_path / "s3d_shard_0",
        [(cand_3d, np.zeros(len(cand_3d.sequence), dtype=np.uint8))],
        shard_id="s3d_shard_0",
        decontamination_shields=shields_fp,
        screened_count=5,
        evicted_counts={"l1_exact": 0, "l1_annotation": 1, "l2_diamond": 1, "l3_foldseek": 2},
        min_free_gib=0.1,
        forbid_root_overlay=False,
    )
    assert s3d_manifest["screened_count"] == 5
    assert s3d_manifest["evicted_counts"]["l3_foldseek"] == 2
    assert s3d_manifest["evicted_counts"]["kept_count"] == 1

    # 5) Truncated `.tar.gz` stream MUST fail fast in `_verify_tar_archive_integrity`
    tgz_buf = io.BytesIO()
    with tarfile.open(fileobj=tgz_buf, mode="w:gz") as tf:
        payload = b"ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n" * 20
        ti = tarfile.TarInfo(name="member1.pdb")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
    valid_tgz = tmp_path / "valid.tar.gz"
    valid_tgz.write_bytes(tgz_buf.getvalue())
    _verify_tar_archive_integrity(valid_tgz)

    trunc_tgz = tmp_path / "truncated.tar.gz"
    trunc_tgz.write_bytes(tgz_buf.getvalue()[:-12])
    with pytest.raises((tarfile.ReadError, RuntimeError)):
        _verify_tar_archive_integrity(trunc_tgz)

    # 6) Truncated HTTP response (`Content-Length` mismatch) MUST raise `RuntimeError`
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    class _ShortBodyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"short_body")
            self.wfile.flush()
            self.close_connection = True

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ShortBodyHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(RuntimeError):
            download_url_parallel_ranges(
                f"http://127.0.0.1:{port}/trunc.bin",
                tmp_path / "dl_out.bin",
                num_connections=1,
                max_retries=1,
            )
        assert not (tmp_path / "dl_out.bin").exists()
    finally:
        srv.shutdown()
        srv.server_close()


# --------------------------------------------------------------------------- #
# 3. Bug 2c: Pure-Seq Geometric Probes, >=99% Homolog Filter, & Track Tables
# --------------------------------------------------------------------------- #


def test_bug2c_pure_seq_geometric_probes_homolog_near_identity_exclusion_and_per_track_summary(
    tmp_path: Path,
) -> None:
    # 1) Geometric probes in `evaluate_open_sota_model_on_arena` run ONLY in `pure_seq` with `B_ext = 0`
    #    (never passing coords, three_di_seq, or homologs, even when `3d_cond` & `homolog_cond` are active!)
    seq36 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS"
    b_dir = tmp_path / "geom_bundle"
    (b_dir / "splits").mkdir(parents=True)
    (b_dir / "benchmarks").mkdir(parents=True)
    for sp in ("train_M500", "eval_train_sub_M500", "eval_unseen_homolog_M500", "eval_unseen_fold"):
        save_packed_split_npz(
            b_dir / f"splits/{sp}.npz",
            [AnnotatedSequence(seq_id=f"{sp}_0", sequence=seq36, cath_h="1.10.10.10", cath_t="1.10.10")],
        )
    (b_dir / "bundle_manifest.json").write_text(
        json.dumps({"schema": BUNDLE_SCHEMA, "arms": {"M500": {"m_families": 1}}}),
        encoding="utf-8",
    )
    dom_meta = []
    npz_payload: dict[str, np.ndarray] = {}
    for d_i in range(4):
        did = f"d{d_i}"
        cb = np.zeros((36, 3), dtype=np.float32)
        for idx in range(36):
            cb[idx] = [float(idx) * 1.5, 0.0, 0.0]
        cb[30] = cb[2] + np.array([4.0, 0.0, 0.0], dtype=np.float32)
        dom_meta.append({"domain_id": did, "sequence": seq36, "cath_h": "1.10.10.10"})
        npz_payload[f"cb_{did}"] = cb
        npz_payload[f"mask_{did}"] = np.ones(36, dtype=np.bool_)
    (b_dir / "benchmarks/unseen_fold_contacts_meta.json").write_text(
        json.dumps({"domains": dom_meta}),
        encoding="utf-8",
    )
    np.savez_compressed(b_dir / "benchmarks/unseen_fold_contacts.npz", **npz_payload)

    seen_calls: list[dict[str, Any]] = []

    def _spy_extract(_ev: Any, seq: str, **kwargs: Any) -> dict[str, Any]:
        seen_calls.append(dict(kwargs))
        rng = np.random.default_rng(len(seen_calls))
        h = torch.from_numpy(rng.normal(size=(len(seq), 8)).astype(np.float32))
        return {"seq_len": len(seq), "taps": {"stem": h, "mid1": h, "mid2": h, "final": h}}

    fake_ev = SimpleNamespace(
        model_id="venusrem",
        supports_sequence_splits=False,
        supports_3d_panel=False,
        supports_msa_panel=False,
        metadata=lambda: {"model_id": "venusrem"},
    )
    venus_spec = resolve_open_sota_spec("venusrem")
    with patch(
        "src.infosd.open_model_audit.evaluators.extract_open_evaluator_hidden_taps",
        side_effect=_spy_extract,
    ):
        rep_geom = _evaluate_model_3tracks_7pillars(
            venus_spec,
            fake_ev,
            natural_bundle=NaturalBundle(b_dir),
            natural_arm_id="M500",
            open_audit_bundle=None,
            eval_modes=("pure_seq", "3d_cond", "homolog_cond"),
            batch_size=8,
            n_mlm15_draws=1,
            n_loo_probes=2,
            n_mdm_strata=2,
            max_seqs_per_split=0,
            k_homologs=4,
            eval_seed=42,
            ctx=resolve_eval_dist_context(0, 1),
        )
    # Exactly 4 tap-extraction calls (for the 4 domains in `pure_seq` ONLY; 0 calls in `3d_cond` or `homolog_cond`!)
    assert len(seen_calls) == 4
    for kw in seen_calls:
        assert kw["coords"] is None
        assert kw["three_di_seq"] is None
        assert kw["homologs"] is None
        assert kw["k_homologs"] == 0
    assert "lr_contact_auroc" in rep_geom["tracks"]["pure_seq"]
    assert "lr_contact_auroc" not in rep_geom["tracks"].get("3d_cond", {})
    assert "lr_contact_auroc" not in rep_geom["tracks"].get("homolog_cond", {})

    # 2) Homolog retrieval strictly excludes exact self, >=0.98 substring, and >=99% substitution/indel
    rng = np.random.default_rng(123)
    aa_arr = np.array(list(AA20))
    q_seq = "".join(aa_arr[rng.integers(0, 20, size=100)].tolist())
    sub_99_prefix = q_seq[:99]  # substring containment with length ratio 0.99 >= 0.98
    mut_99_same_len = ("W" if q_seq[50] != "W" else "A").join([q_seq[:50], q_seq[51:]])  # 99/100 = 99% identity
    indel_99 = q_seq[:40] + q_seq[41:]  # 1 deletion -> 99% gapped identity
    distant_65 = list(q_seq)
    for p_i in range(0, 100, 3):
        distant_65[p_i] = "W" if distant_65[p_i] != "W" else "Y"
    distant_hom = "".join(distant_65)

    assert is_near_identical_homolog_sequence(q_seq, q_seq)
    assert is_near_identical_homolog_sequence(q_seq, sub_99_prefix)
    assert is_near_identical_homolog_sequence(q_seq, mut_99_same_len)
    assert is_near_identical_homolog_sequence(q_seq, indel_99)
    assert not is_near_identical_homolog_sequence(q_seq, distant_hom)

    # Test `FamilyHomologBank` on BOTH variable-length `PackedSequenceStore` (incl. 99-aa substring/indel)
    # and fixed-length `np.ndarray`
    packed_p = tmp_path / "hom_bank_packed.npz"
    save_packed_split_npz(
        packed_p,
        [
            AnnotatedSequence(seq_id=f"h_{idx}", sequence=s, cath_h="1.10.10.10", cath_t="1.10.10")
            for idx, s in enumerate((q_seq, sub_99_prefix, mut_99_same_len, indel_99, distant_hom))
        ],
    )
    from src.infosd.supply_demand.corpus import load_packed_split_npz

    packed_store, _ = load_packed_split_npz(packed_p)
    fbank_packed = FamilyHomologBank(packed_store, ["1.10.10.10"] * 5, max_homologs=4)
    h_ids_p, h_val_p = fbank_packed.retrieve_batch(
        ["1.10.10.10"],
        padded_len=100,
        device=torch.device("cpu"),
        exclude_sequences=[encode_aa_sequence(q_seq).astype(np.int64)],
        k_homologs=4,
        seed=7,
    )
    assert int(h_val_p.sum().item()) == 1
    assert np.array_equal(h_ids_p[0, 0].numpy(), encode_aa_sequence(distant_hom))

    bank_seqs = np.stack(
        [encode_aa_sequence(s) for s in (q_seq, mut_99_same_len, distant_hom)],
        axis=0,
    )
    fbank_arr = FamilyHomologBank(bank_seqs, [10, 10, 10], max_homologs=4)
    h_ids_a, h_val_a = fbank_arr.retrieve_batch(
        [10],
        padded_len=100,
        device=torch.device("cpu"),
        exclude_sequences=encode_aa_sequence(q_seq)[None, :],
        k_homologs=4,
        seed=7,
    )
    assert int(h_val_a.sum().item()) == 1
    assert np.array_equal(h_ids_a[0, 0].numpy(), encode_aa_sequence(distant_hom))

    # The shuffled branch is the family-reuse contrast's negative condition, so its donors must leave the query's
    # family entirely: `alt_rank` is never the query's own rank. Read against the same bank under the real
    # condition, which must stay inside that family.
    other_fam = "".join(aa_arr[np.random.default_rng(321).integers(0, 20, size=100)].tolist())
    two_fam_seqs = np.stack([encode_aa_sequence(s) for s in (q_seq, distant_hom, other_fam)], axis=0)
    fbank_two = FamilyHomologBank(two_fam_seqs, [10, 10, 77], max_homologs=4)
    retrieve_kwargs: dict[str, Any] = {
        "padded_len": 100,
        "device": torch.device("cpu"),
        "k_homologs": 4,
        "seed": 7,
    }
    h_ids_s, h_val_s = fbank_two.retrieve_batch([10], shuffled=True, **retrieve_kwargs)
    assert int(h_val_s.sum().item()) == 1
    assert np.array_equal(h_ids_s[0, 0].numpy(), encode_aa_sequence(other_fam))
    h_ids_o, h_val_o = fbank_two.retrieve_batch([10], **retrieve_kwargs)
    own_family = {tuple(encode_aa_sequence(s).tolist()) for s in (q_seq, distant_hom)}
    assert int(h_val_o.sum().item()) == 2
    assert {tuple(h_ids_o[0, j].tolist()) for j in range(2)} == own_family

    # 3) `summarize_panmodal_arena.py`: zero `_composite_arena_score`, strict `sat3600` check, 5 track tables
    assert not hasattr(arena_summarizer, "_composite_arena_score")

    def _mk_pr_rec(run_id: str, fam: str, epochs: int, c_bpp: float) -> dict[str, Any]:
        return {
            "schema": ARENA_RUN_RECEIPT_SCHEMA,
            "status": "complete",
            "run_id": run_id,
            "pool_type": "pure_random",
            "parameter_counts": {"P_total": 2_000_000, "P_active": 2_000_000},
            "run_spec": {"epochs": epochs, "model_spec": {"arch_family": fam, "scale_tier": "2m"}},
            "milestones": [
                {"epoch": int(epochs * frac), "c_total_bpp": c_bpp * frac}
                for frac in (0.25, 0.50, 0.75, 1.0)
            ],
        }

    def _mk_syn_rec(run_id: str, fam: str, dh: float, patl: float, bur: float, ddg: float) -> dict[str, Any]:
        fin = {
            "epoch": 20,
            "delta_h_univ_cal": dh,
            "Delta_cal": 0.04,
            "lr_contact_p_at_l": patl,
            "lr_contact_auroc": 0.80,
            "final_burial_r2": bur,
            "peak_burial_r2": bur + 0.02,
            "erasure_drop": 0.02,
            "ddg_unseen_spearman": ddg,
            "ddg_seen_spearman": ddg + 0.05,
            "b_ext_3d_cal": 0.25,
            "b_ext_homolog_cal": 0.15,
            "flow_pairwise_dist_r2": 0.70,
            "flow_kabsch_rmsd_angstrom": 3.5,
        }
        return {
            "schema": ARENA_RUN_RECEIPT_SCHEMA,
            "status": "complete",
            "run_id": run_id,
            "pool_type": "synthetic",
            "wall_sec": 100.0,
            "training_geometry": {"total_steps": 200, "effective_global_batch": 16},
            "parameter_counts": {"P_total": 35_000_000, "P_active": 35_000_000},
            "online_guardrail": {"max_delta_cal_observed": 0.04, "guardrail_violated": False},
            "run_spec": {"objective": "mlm_15", "model_spec": {"arch_family": fam, "scale_tier": "35m"}},
            "milestones": [fin],
            "final_milestone": fin,
        }

    # Case A: short 120-epoch pure-random run -> `sat3600_missing=True`, `c_inf_per_p_total=None`
    active_isd_fam = ACTIVE_ISD_CANDIDATE_FAMILIES[-1]
    sum_short = arena_summarizer.summarize_arena_receipts(
        [
            _mk_pr_rec("pr_sota_short", "sota_hyplm_esmc", 120, 0.65),
            _mk_syn_rec("syn_sota", "sota_hyplm_esmc", 0.30, 0.35, 0.40, 0.42),
            _mk_syn_rec("syn_isd", active_isd_fam, 0.36, 0.45, 0.48, 0.51),
        ]
    )
    assert sum_short["pure_random_supply_calibration"]["sota_hyplm_esmc"]["sat3600_missing"] is True
    assert sum_short["pure_random_supply_calibration"]["sota_hyplm_esmc"]["c_inf_per_p_total"] is None
    assert "composite_score" not in json.dumps(sum_short)
    assert set(sum_short["per_track_tables"].keys()) == {
        "track_a_pure_sequence_universal_understanding",
        "track_b_pure_sequence_geometric_probes",
        "track_c_signed_zero_shot_stability",
        "track_d_multimodal_conditioning_and_3d_generation",
        "track_e_throughput",
    }
    by_lbl = {r["arch_label"]: r for r in sum_short["overall_leaderboard"]}
    assert by_lbl[active_isd_fam]["beats_all_sota_gatekeepers_on_core_tracks"] is True
    assert by_lbl["sota_hyplm_esmc"]["beats_all_sota_gatekeepers_on_core_tracks"] is False

    # Case B: 3,600-epoch `sat3600` pure-random run -> `sat3600_missing=False`, finite `c_inf_per_p_total`
    sum_sat = arena_summarizer.summarize_arena_receipts(
        [_mk_pr_rec("pr_sota_sat3600", "sota_hyplm_esmc", 3600, 0.82)]
    )
    cal_sat = sum_sat["pure_random_supply_calibration"]["sota_hyplm_esmc"]
    assert cal_sat["sat3600_missing"] is False
    assert cal_sat["c_inf_per_p_total"] is not None and cal_sat["c_inf_per_p_total"] > 0.5


# --------------------------------------------------------------------------- #
# 4. Bug 2d: Multi-GPU Collisions, Rank-0 Gather, No Barrier, & AF3 / SHA Guard
# --------------------------------------------------------------------------- #


def test_bug2d_rescore_worker_filenames_rank0_gather_no_cleanup_barrier_and_endgame_guards(
    tmp_path: Path,
) -> None:
    # 1) `_rescore_output_filename` produces collision-free names across checkpoints sharing `run_id`
    ck_a = tmp_path / "run_same/epoch_002.pt"
    ck_b = tmp_path / "run_same/epoch_004.pt"
    ck_c = tmp_path / "run_other/epoch_002.pt"
    names = {_rescore_output_filename(ck_a), _rescore_output_filename(ck_b), _rescore_output_filename(ck_c)}
    assert len(names) == 3

    # 2) `gather_indexed_objects_to_rank0` gathers exclusively to `dst=0` (rank > 0 receives `[]`)
    assert gather_indexed_objects_to_rank0([(2, "b"), (0, "a")], is_distributed=False) == [(0, "a"), (2, "b")]

    def _fake_gather_r0(obj: Any, object_gather_list: list[Any] | None = None, dst: int = 0) -> None:
        assert dst == 0
        assert object_gather_list is not None
        object_gather_list[0] = obj
        object_gather_list[1] = [(1, "from_r1")]

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.gather_object", side_effect=_fake_gather_r0),
    ):
        got_r0 = gather_indexed_objects_to_rank0([(0, "from_r0")], is_distributed=True)
    assert got_r0 == [(0, "from_r0"), (1, "from_r1")]

    def _fake_gather_r1(_obj: Any, object_gather_list: list[Any] | None = None, dst: int = 0) -> None:
        assert dst == 0
        assert object_gather_list is None

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=1),
        patch("torch.distributed.gather_object", side_effect=_fake_gather_r1),
    ):
        got_r1 = gather_indexed_objects_to_rank0([(1, "from_r1")], is_distributed=True)
    assert got_r1 == []

    # 3) `cleanup_standalone_eval_dist` destroys process group WITHOUT calling `dist.barrier()`
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.barrier", side_effect=AssertionError("barrier forbidden in cleanup")),
        patch("torch.distributed.destroy_process_group") as mock_destroy,
    ):
        cleanup_standalone_eval_dist(True)
    mock_destroy.assert_called_once()

    # 4) `should_reuse_cached_final_eval` enforces `checkpoint_sha256` match
    assert not should_reuse_cached_final_eval({"final_eval": {"ok": 1}}, checkpoint_sha256="abc123")
    assert not should_reuse_cached_final_eval(
        {"final_eval": {"ok": 1}, "checkpoint_sha256": "stale_sha"},
        checkpoint_sha256="abc123",
    )
    assert should_reuse_cached_final_eval(
        {"final_eval": {"ok": 1}, "checkpoint_sha256": "abc123"},
        checkpoint_sha256="abc123",
    )

    # 5) AF3 `plddt` & `mean_ca_plddt` reader attaches non-null stats
    sample_list = [
        {
            "seq_id": "s_0",
            "temperature": 0.7,
            "decoding_mode": "test_T0.7",
            "length": 120,
            "H_seq": 3.5,
            "distinct_5mer": 1.0,
            "no_repeated_5mer": True,
            "passes_strict_pre_af3_gate": True,
            "native_nll_bits_per_res": 2.5,
            "native_loglik_bits_per_res": -2.5,
            "max_train_seq_id": 0.12,
        }
    ]
    af3_by_t = attach_and_summarize_af3_by_temperature(
        sample_list,
        {"s_0": {"plddt": 74.5, "mean_ca_plddt": 78.0, "ptm": 0.62}},
        temperatures=(0.7,),
        checkpoint_meta={"checkpoint_id": "ck0", "run_id": "r0"},
    )
    t07 = af3_by_t["T=0.7"]
    assert t07["gated_af3_scored_n"] == 1
    assert t07["gated_af3_mean_plddt"] == pytest.approx(74.5)
    assert t07["gated_af3_mean_ca_plddt"] == pytest.approx(78.0)
    assert t07["gated_af3_dual_pass_count"] == 1
    assert t07["unconditional_strict_novel_af3_dual_yield"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# 5. Provenance, `run_id` Config Collision Fail-Fast, & S3.4 Spot Auto-Resume
# --------------------------------------------------------------------------- #


def test_provenance_stamping_run_id_collision_guard_and_pure_seq_spot_autoresume(tmp_path: Path) -> None:
    # 1) Live repo + cluster staged `.git_provenance.json` fallback
    prov_live = collect_runtime_provenance({"lr": 1e-3, "epochs": 14}, repo_root=REPO_ROOT)
    assert len(prov_live["git_commit"]) >= 7 and prov_live["git_commit"] != "unknown"
    assert len(prov_live["config_sha256"]) == 64

    staged_dir = tmp_path / "staged_no_git"
    staged_dir.mkdir()
    write_git_provenance_file(dest_path=staged_dir / ".git_provenance.json", repo_root=REPO_ROOT)
    prov_staged = collect_runtime_provenance({"lr": 1e-3, "epochs": 14}, repo_root=staged_dir)
    assert prov_staged["git_commit"] == prov_live["git_commit"]
    assert prov_staged["config_sha256"] == prov_live["config_sha256"]

    # 2) `verify_run_id_config_integrity` fails fast when `run_id` is reused with different config
    rec_p = tmp_path / "runs/same_run.json"
    write_json_with_sha256(
        rec_p,
        {"run_id": "same_run", "config_sha256": prov_live["config_sha256"]},
    )
    verify_run_id_config_integrity(
        run_id="same_run",
        expected_config_sha256=prov_live["config_sha256"],
        receipt_paths=[rec_p],
    )
    prov_diff = collect_runtime_provenance({"lr": 5e-4, "epochs": 14}, repo_root=REPO_ROOT)
    with pytest.raises(RuntimeError, match="run_id collision detected"):
        verify_run_id_config_integrity(
            run_id="same_run",
            expected_config_sha256=prov_diff["config_sha256"],
            receipt_paths=[rec_p],
        )

    # 3) S3.4 NextGen per-epoch (odd & even!) atomic checkpointing + 0-step final-eval Spot resume
    pool_dir = build_mini_synthetic_fixture(
        tmp_path / "spot_synth",
        n_families=4,
        seqs_per_family=2,
        seq_len=32,
    )
    arch = build_nextgen_architecture_spec("pure_seq_nextgen", "0.5m", engram_multiplier=0.25)
    spec_e3 = NextGenRunSpec(
        run_id="test_spot_resume_e3",
        stage="stage1",
        pool_type="synthetic_gt",
        architecture=arch,
        objective="mlm_15",
        aux_geom=AuxGeomConfig(enabled=False),
        max_epochs=3,
        eval_epochs=(2,),  # Epoch 1 is an ODD non-milestone epoch!
        d_tokens=8 * 32,
        m_families=4,
        optimizer="adamw",
        batch_size=8,
        max_seq_len=32,
        save_final_checkpoint=True,
        eval_downstream_at_milestones=False,
        eval_layerwise_probes_at_final=False,
    )
    out_spot = tmp_path / "spot_out"
    saved_ckpts: list[tuple[int, int]] = []
    orig_torch_save = torch.save

    def _spy_torch_save(obj: Any, f: Any, *args: Any, **kwargs: Any) -> None:
        if isinstance(obj, dict) and obj.get("schema") == NEXTGEN_CKPT_SCHEMA:
            p_str = str(f)
            if "_latest.pt" in p_str:
                saved_ckpts.append((int(obj["epoch"]), int(obj["step_in_epoch"])))
        orig_torch_save(obj, f, *args, **kwargs)

    with patch("torch.save", side_effect=_spy_torch_save):
        receipt_1 = execute_nextgen_run(spec_e3, out_spot, synthetic_pool_dir=pool_dir, device="cpu")
    assert receipt_1["status"] == "complete"
    assert receipt_1["config_sha256"]
    # Verify:
    # - Epoch 1 (odd non-eval epoch!) checkpointed `(2, 0)`
    # - Epoch 2 checkpointed `(3, 0)`
    # - Epoch 3 saved pre-final-eval `(3, steps_per_epoch)` (>=1) right before final eval!
    assert (2, 0) in saved_ckpts
    assert (3, 0) in saved_ckpts
    assert any(ep == 3 and st >= 1 for ep, st in saved_ckpts)

    # Reusing `spec_e3.run_id` with modified learning rate MUST fail fast with `RuntimeError`!
    spec_collision = NextGenRunSpec.from_dict({**spec_e3.to_dict(), "peak_lr_override": 9.9e-4})
    with pytest.raises(RuntimeError, match="run_id collision detected"):
        execute_nextgen_run(spec_collision, out_spot, synthetic_pool_dir=pool_dir, device="cpu")

    # Simulate Spot preemption right after pre-final-eval `_latest.pt` was saved (receipt not yet written):
    # copy `_final.pt` -> `_latest.pt` with `epoch=3, step_in_epoch=1` (== steps_per_epoch), remove receipt,
    # and assert resuming runs ZERO training steps (`model.train` step loop skipped) and writes complete receipt!
    ckpt_dir = out_spot / "checkpoints"
    final_pt = ckpt_dir / f"{spec_e3.run_id}_final.pt"
    latest_pt = ckpt_dir / f"{spec_e3.run_id}_latest.pt"
    ck_payload = torch.load(final_pt, map_location="cpu", weights_only=False)
    ck_payload["epoch"] = 3
    ck_payload["step_in_epoch"] = 1  # steps_per_epoch == 8 // 8 == 1
    torch.save(ck_payload, latest_pt)
    final_pt.unlink()
    for rp in (out_spot / "runs").glob(f"{spec_e3.run_id}.json*"):
        rp.unlink()

    with patch(
        "src.infosd.pure_sequence_flagship.training.prepare_objective_batch",
        side_effect=AssertionError("Pre-final-eval resume must execute 0 training steps!"),
    ):
        resumed_receipt = execute_nextgen_run(spec_e3, out_spot, synthetic_pool_dir=pool_dir, device="cpu")
    assert resumed_receipt["status"] == "complete"
    assert "final_eval" in resumed_receipt


# --------------------------------------------------------------------------- #
# 6. Causal AR (`objective="ar"`, `is_causal=True`) Across All 5 Endgame Pillars
# --------------------------------------------------------------------------- #


def test_pure_seq_endgame_causal_ar_all_five_pillars_cpu_smoke(tmp_path: Path) -> None:
    torch.manual_seed(20261207)
    arch = build_nextgen_architecture_spec("pure_seq_nextgen", "0.5m", engram_multiplier=0.25)
    r_spec = NextGenRunSpec(
        run_id="test_causal_ar_endgame_0p5m",
        stage="stage2",
        pool_type="natural",
        arm_id="M_AR",
        architecture=arch,
        objective="ar",
        aux_geom=AuxGeomConfig(enabled=False),
        max_epochs=2,
        batch_size=8,
        max_seq_len=48,
    )
    ar_model = PureSeqNextGenModel(
        arch,
        "ar",
        max_seq_len=48,
        gradient_checkpointing=False,
    ).eval()
    assert ar_model.is_causal is True
    assert BOS_TOKEN_ID == 20
    dev = torch.device("cpu")

    # --- Pillar 1: `_evaluate_nextgen_open_audit_split_ddp` (`ar_exact` / `ar_aa20`) ---
    seqs = [
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEV",
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQ",
        "NVKAAWGKVGAHAGEYGAEALERMFLSFPTTK",
    ]
    audit_recs = [
        AuditSequenceRecord(
            record_id=f"ar_rec_{i}",
            split="unseen_fold",
            sub_stratum="unseen_fold",
            sequence=s,
            seq_len=len(s),
            seq_sha256=seq_sha256(s),
            cath_h=f"1.10.10.{10 + i}",
            cath_t="1.10.10",
        )
        for i, s in enumerate(seqs)
    ]
    p1_out = _evaluate_nextgen_open_audit_split_ddp(
        ar_model,
        r_spec.run_id,
        audit_recs,
        device=dev,
        dtype=torch.float32,
        batch_size=2,
    )
    assert set(p1_out.keys()) == {"ar_exact"}
    assert p1_out["ar_exact"]["readout_protocol"] == "ar_aa20"
    assert np.isfinite(p1_out["ar_exact"]["bits_per_res"])
    assert np.isfinite(p1_out["ar_exact"]["calibrated_bits_per_res"])
    assert np.isfinite(p1_out["ar_exact"]["delta_cal_bits"])

    # --- Pillar 2B: `evaluate_megascale_cross_family_ridge` (BOS-prepended causal hidden states) ---
    ms_payload = {
        "domains": [
            {
                "name": f"ms_dom_{idx}",
                "wildtype": seqs[idx % len(seqs)],
                "stratum": stratum,
                "variants": [
                    [0, seqs[idx % len(seqs)][0], "W", -1.2 + 0.1 * idx],
                    [3, seqs[idx % len(seqs)][3], "A", -0.3 + 0.1 * idx],
                    [6, seqs[idx % len(seqs)][6], "G", 0.5 + 0.1 * idx],
                    [9, seqs[idx % len(seqs)][9], "V", 1.4 + 0.1 * idx],
                    [12, seqs[idx % len(seqs)][12], "L", 2.0 + 0.1 * idx],
                ],
            }
            for idx, stratum in enumerate(
                ("seen_pool_natural", "seen_pool_natural", "seen_pool_natural", "unseen_fold_natural", "de_novo_design")
            )
        ]
    }
    p2b_out = evaluate_megascale_cross_family_ridge(
        ar_model,
        ms_payload,
        device=dev,
        dtype=torch.float32,
        batch_size=8,
    )
    assert p2b_out["readout_type"] == "frozen_representation_ridge_R"
    assert np.isfinite(p2b_out["by_test_stratum"]["unseen_fold_natural"]["mean_spearman"])
    assert np.isfinite(p2b_out["by_test_stratum"]["de_novo_design"]["mean_spearman"])

    # --- Pillar 3A & 3B: `evaluate_domainome_pillar` (exact causal NLL diff + BOS-prepended 5-fold Ridge) ---
    dm_domains = [
        {
            "name": f"dm_{g}",
            "group": f"PF000{g}",
            "wildtype": seqs[g],
            "variants": [
                (1, "W" if seqs[g][1] != "W" else "A", -1.0 + 0.2 * g),
                (4, "G" if seqs[g][4] != "G" else "V", -0.2 + 0.2 * g),
                (8, "L" if seqs[g][8] != "L" else "I", 0.7 + 0.2 * g),
                (11, "Y" if seqs[g][11] != "Y" else "F", 1.5 + 0.2 * g),
            ],
        }
        for g in range(4)
    ]
    p3_out = evaluate_domainome_pillar(
        ar_model,
        dm_domains,
        device=dev,
        dtype=torch.float32,
        batch_size=8,
        eval_ridge_probe=True,
    )
    zs_3a = p3_out["zero_shot_likelihood_ranking"]
    rg_3b = p3_out["frozen_representation_cross_family_ridge"]
    assert zs_3a["readout_type"] == "zero_shot_exact_delta_logp_M"
    assert np.isfinite(zs_3a["group_mean_spearman"])
    assert rg_3b is not None
    assert rg_3b["readout_type"] == "frozen_representation_oof_family_ridge_R"
    assert np.isfinite(rg_3b["group_mean_spearman"])

    # --- Pillar 4: `evaluate_full_217_proteingym` (centered <=max_seq_len causal windows, incl. L > max_seq_len) ---
    pg_dir = tmp_path / "pg_dms"
    pg_dir.mkdir()
    long_wt = (seqs[0] + seqs[1])[:64]  # L = 64 > max_seq_len = 48!
    assay_csv = pg_dir / "ASSAY1.csv"
    with assay_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mutant", "DMS_score"])
        for pos0, score in ((2, -1.5), (10, -0.4), (25, 0.3), (40, 0.9), (58, 1.8)):
            wt_ch = long_wt[pos0]
            mut_ch = "W" if wt_ch != "W" else "A"
            w.writerow([f"{wt_ch}{pos0 + 1}{mut_ch}", f"{score}"])
        # Include a multi-mutant inside one window and a wide multi-mutant (>48 span)
        c5, c20, c60 = long_wt[5], long_wt[20], long_wt[60]
        m5 = "Y" if c5 != "Y" else "A"
        m20 = "V" if c20 != "V" else "G"
        m60 = "L" if c60 != "L" else "I"
        w.writerow([f"{c5}6{m5}:{c20}21{m20}", "0.55"])
        w.writerow([f"{c5}6{m5}:{c60}61{m60}", "-0.75"])

    ref_csv = tmp_path / "DMS_substitutions.csv"
    with ref_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["DMS_id", "DMS_filename", "UniProt_ID", "target_seq", "coarse_selection_type", "MSA_Neff_L_category"])
        w.writerow(["ASSAY1", "ASSAY1.csv", "P00001", long_wt, "Stability", "Medium"])

    p4_out = evaluate_full_217_proteingym(
        ar_model,
        dms_ref_csv=ref_csv,
        dms_dir=pg_dir,
        bundle_pg=None,
        device=dev,
        objective=r_spec.objective,
        dtype=torch.float32,
        batch_size=8,
    )
    assert p4_out["n_assays_scored"] == 1
    assert np.isfinite(p4_out["assay_mean_spearman"])

    # --- Pillar 7: `evaluate_denovo_generation_pillar` (`sample_unconditional_ar` ancestral AR generation) ---
    b_dir = tmp_path / "ar_bundle"
    (b_dir / "splits").mkdir(parents=True)
    for sp_name in ("train_M_AR", "eval_train_sub_M_AR", "eval_unseen_homolog_M_AR", "eval_unseen_fold"):
        save_packed_split_npz(
            b_dir / f"splits/{sp_name}.npz",
            [
                AnnotatedSequence(seq_id=f"{sp_name}_{i}", sequence=s, cath_h="1.10.10.10", cath_t="1.10.10")
                for i, s in enumerate(seqs)
            ],
        )
    (b_dir / "bundle_manifest.json").write_text(
        json.dumps({"schema": BUNDLE_SCHEMA, "arms": {"M_AR": {"m_families": 1}}}),
        encoding="utf-8",
    )
    p7_out = evaluate_denovo_generation_pillar(
        ar_model,
        r_spec,
        NaturalBundle(b_dir),
        arm_id="M_AR",
        af3_work_dir=tmp_path / "af3_ar",
        diamond_cache_dir=tmp_path / "dmnd_ar",
        diamond_bin=REPO_ROOT / "external/tools/diamond/diamond",
        temperatures=(1.0,),
        n_samples_per_temp=4,
        min_len=24,
        max_len=32,
        batch_size=4,
        dtype=torch.float32,
        diamond_threads=2,
        execute_af3=False,
        delta_cal_bits=0.02,
    )
    assert p7_out["n_total_candidates"] == 4
    t1_sum = p7_out["by_temperature"]["T=1"]
    assert t1_sum["decoding_mode"] == "ancestral_ar"
    assert t1_sum["objective"] == "ar"
    assert np.isfinite(t1_sum["sequence_metrics"]["mean_native_nll_bits_per_res"])
