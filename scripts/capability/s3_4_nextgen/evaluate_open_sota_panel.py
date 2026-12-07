#!/usr/bin/env python3
"""Evaluate S3.4 Next-Gen Checkpoints & Open Pure-Sequence SOTAs on Identical Zero-Leakage Holdouts.

Evaluates both `PureSeqNextGenModel` checkpoints and open pure-sequence foundation models
(`esmc-300m`, `esmc-600m`, `esmc-6b`, `esm2-35m`, `esm2-150m`, `esm2-15b`, `amplify-120m`,
`amplify-350m`, `dplm-150m`) on the exact same `s3_4_expanded_bundle` splits (`eval_train_sub`,
`eval_unseen_homolog`, `eval_unseen_fold`) under identical `AA20`-renormalized `MLM-15%` (`16` draws)
and `LOO` (`32` probes) temperature-calibrated readouts (`B = 2,000` cluster bootstrap).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.distributed_eval import (  # noqa: E402
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.capability.open_model_audit.cohort import AuditSequenceRecord  # noqa: E402
from src.capability.open_model_audit.evaluators import (  # noqa: E402
    MaskedLMOpenEvaluator,
    _extract_calibration_context,
    _strip_private_arrays,
    load_open_audit_evaluator,
)
from src.capability.open_model_audit.metrics import (  # noqa: E402
    AA20,
    H0_BITS,
    compute_three_tier_decomposition,
)
from src.capability.s3_4_nextgen import (  # noqa: E402
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    NextGenRunSpec,
    PureSeqNextGenModel,
)
from src.capability.supply_demand.corpus import (  # noqa: E402
    Stage2Bundle,
    atomic_write_json_with_sha256,
)


def _split_to_audit_records(
    bundle: Stage2Bundle,
    split_name: str,
    *,
    split_tag: str,
    limit: int = 0,
) -> list[AuditSequenceRecord]:
    store, meta = bundle.load_split(split_name)
    ids = meta["ids"]
    cath_h = meta["cath_h"]
    cath_t = meta["cath_t"]
    aa_str = "".join(AA20)
    out: list[AuditSequenceRecord] = []
    n = store.n_sequences if limit <= 0 else min(int(limit), store.n_sequences)
    for i in range(n):
        s0 = int(store.offsets[i])
        s1 = int(store.offsets[i + 1])
        seq = "".join(aa_str[int(t)] for t in store.tokens_flat[s0:s1])
        out.append(
            AuditSequenceRecord(
                record_id=str(ids[i]),
                accession=str(ids[i]),
                sequence=seq,
                seq_len=len(seq),
                seq_sha256="",
                split=split_tag,
                sub_stratum=split_tag,
                source_db="s3_4_expanded_bundle",
                cath_h=str(cath_h[i]),
                cath_t=str(cath_t[i]),
                cluster_size=None,
                depth_bucket=None,
                created_date="",
            )
        )
    return out


def _wrap_nextgen_ckpt_as_evaluator(
    ckpt_path: Path,
    *,
    device: str,
    dtype: str,
) -> MaskedLMOpenEvaluator:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    r_spec = NextGenRunSpec.from_dict(ckpt["run_spec"])
    backbone = PureSeqNextGenModel(
        r_spec.architecture,
        r_spec.objective,
        max_seq_len=max(512, int(r_spec.max_seq_len)),
        gradient_checkpointing=False,
    )
    backbone.load_state_dict(ckpt["model_state_dict"], strict=True)
    torch_dt = torch.bfloat16 if dtype in ("bf16", "bfloat16") else torch.float32
    backbone.eval().to(device=device)
    backbone.requires_grad_(False)

    def _fwd(inp_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        valid = attn_mask.to(dtype=torch.bool)
        if str(device).startswith("cuda") and torch_dt == torch.bfloat16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return backbone(inp_ids, valid, right_padded=True).float()
        return backbone(inp_ids, valid, right_padded=True).float()

    return MaskedLMOpenEvaluator(
        model_id=r_spec.run_id,
        model=backbone,
        aa20_ids=list(range(20)),
        mask_id=MASK_TOKEN_ID,
        pad_id=PAD_TOKEN_ID,
        cls_id=None,
        eos_id=None,
        family_kind="mlm",
        primary_readout="mlm_15",
        max_residues=max(512, int(r_spec.max_seq_len)),
        device=device,
        dtype="bfloat16" if torch_dt == torch.bfloat16 else "float32",
        forward_fn=_fwd,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--arm-id", type=str, default="M2000")
    p.add_argument(
        "--open-models",
        type=str,
        nargs="*",
        default=["esm2-35m", "esm2-150m", "amplify-120m", "amplify-350m", "esmc-300m", "esmc-600m", "dplm-150m"],
    )
    p.add_argument("--nextgen-ckpts", type=Path, nargs="*", default=[])
    p.add_argument("--model-root", type=Path, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--gpus", type=str, default=None)
    p.add_argument("--no-multi-gpu", action="store_true")
    p.add_argument("--single-job-json", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-mlm15-draws", type=int, default=16)
    p.add_argument("--n-loo-probes", type=int, default=32)
    p.add_argument("--max-seqs-per-split", type=int, default=512)
    p.add_argument("--out-json", type=Path, required=True)
    return p.parse_args()


def _sanitize_panel_models(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for m_row in rows:
        meta_d = m_row.get("metadata")
        if isinstance(meta_d, dict) and isinstance(meta_d.get("extra"), dict):
            meta_d["extra"].pop("checkpoint_dir", None)
    return rows


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()

    all_jobs: list[tuple[str, str]] = [
        ("nextgen", str(p.resolve())) for p in args.nextgen_ckpts
    ] + [
        ("open", str(m)) for m in args.open_models
    ]

    allow_auto_mgpu = (
        args.single_job_json is None
        and not args.no_multi_gpu
        and (
            args.device in ("auto", "")
            or os.environ.get("PLM_FORCE_MULTI_GPU", "0") == "1"
        )
    )
    vis_gpus = resolve_visible_gpu_ids(args.gpus) if allow_auto_mgpu else []
    if allow_auto_mgpu and len(vis_gpus) >= 2 and len(all_jobs) >= 2:
        script_p = str(Path(__file__).resolve())
        with tempfile.TemporaryDirectory(prefix="sota_panel_jobs_") as tmp_d:
            tmp_root = Path(tmp_d)

            def _build_worker_cmd(job_idx: int, job_item: tuple[str, str], gpu_tok: str) -> list[str]:
                kind, spec_val = job_item
                w_json = tmp_root / f"job_{job_idx:04d}.json"
                w_dev = "cuda:0" if gpu_tok != "" else "cpu"
                cmd = [
                    sys.executable,
                    script_p,
                    "--bundle-dir",
                    str(args.bundle_dir.resolve()),
                    "--arm-id",
                    str(args.arm_id),
                    "--device",
                    w_dev,
                    "--no-multi-gpu",
                    "--dtype",
                    str(args.dtype),
                    "--batch-size",
                    str(args.batch_size),
                    "--n-mlm15-draws",
                    str(args.n_mlm15_draws),
                    "--n-loo-probes",
                    str(args.n_loo_probes),
                    "--max-seqs-per-split",
                    str(args.max_seqs_per_split),
                    "--out-json",
                    str(w_json),
                    "--single-job-json",
                    str(w_json),
                ]
                if args.model_root is not None:
                    cmd.extend(["--model-root", str(args.model_root.resolve())])
                if kind == "nextgen":
                    cmd.extend(["--nextgen-ckpts", spec_val, "--open-models"])
                else:
                    cmd.extend(["--open-models", spec_val])
                return cmd

            run_multi_gpu_job_queue(
                all_jobs,
                _build_worker_cmd,
                gpus=vis_gpus,
                label="s3.4-sota-panel",
            )
            results_mgpu: list[dict[str, Any]] = []
            for j_idx in range(len(all_jobs)):
                w_json = tmp_root / f"job_{j_idx:04d}.json"
                if w_json.is_file():
                    w_doc = json.loads(w_json.read_text(encoding="utf-8"))
                    if not w_doc.get("skipped") and isinstance(w_doc.get("row"), dict):
                        results_mgpu.append(w_doc["row"])

        _sanitize_panel_models(results_mgpu)
        payload = {
            "schema": "s3_4_open_sota_panel_benchmark",
            "arm_id": args.arm_id,
            "H0_bits_aa20": H0_BITS,
            "n_mlm15_draws": int(args.n_mlm15_draws),
            "n_loo_probes": int(args.n_loo_probes),
            "max_seqs_per_split": int(args.max_seqs_per_split),
            "n_models_evaluated": len(results_mgpu),
            "models": results_mgpu,
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
        atomic_write_json_with_sha256(args.out_json.resolve(), payload)
        print(
            f"[s3.4-sota] Wrote {args.out_json} ({len(results_mgpu)} models across {len(vis_gpus)} GPUs).",
            flush=True,
        )
        return

    eff_device = (
        ("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.device in ("auto", "")
        else str(args.device)
    )
    bundle = Stage2Bundle(args.bundle_dir.resolve())

    seen_recs = _split_to_audit_records(
        bundle, f"eval_train_sub_{args.arm_id}", split_tag="seen_train_sub", limit=args.max_seqs_per_split
    )
    hom_recs = _split_to_audit_records(
        bundle, f"eval_unseen_homolog_{args.arm_id}", split_tag="unseen_homolog", limit=args.max_seqs_per_split
    )
    uf_recs = _split_to_audit_records(
        bundle, "eval_unseen_fold", split_tag="unseen_fold", limit=args.max_seqs_per_split
    )

    results: list[dict[str, Any]] = []

    def _eval_one(ev: Any, label: str) -> None:
        t_m = time.perf_counter()
        seen_res = ev.evaluate_sequence_split(
            seen_recs,
            batch_size=args.batch_size,
            n_mlm15_draws=args.n_mlm15_draws,
            n_loo_probes=args.n_loo_probes,
            n_mdm_strata=0,
            eval_seed=20261203,
            calibration_context=None,
        )
        cal_ctx = _extract_calibration_context(seen_res)
        hom_res = ev.evaluate_sequence_split(
            hom_recs,
            batch_size=args.batch_size,
            n_mlm15_draws=args.n_mlm15_draws,
            n_loo_probes=args.n_loo_probes,
            n_mdm_strata=0,
            eval_seed=20261205,
            calibration_context=cal_ctx,
        )
        uf_res = ev.evaluate_sequence_split(
            uf_recs,
            batch_size=args.batch_size,
            n_mlm15_draws=args.n_mlm15_draws,
            n_loo_probes=args.n_loo_probes,
            n_mdm_strata=0,
            eval_seed=20261207,
            calibration_context=cal_ctx,
        )
        three_tier: dict[str, Any] = {}
        for r_name in ("mlm_15", "loo"):
            if r_name in seen_res and r_name in hom_res and r_name in uf_res:
                s_st, h_st, u_st = seen_res[r_name], hom_res[r_name], uf_res[r_name]
                three_tier[r_name] = compute_three_tier_decomposition(
                    float(s_st["bits_per_res"]),
                    float(h_st["bits_per_res"]),
                    float(u_st["bits_per_res"]),
                    h_seen_cal=s_st.get("calibrated_bits_per_res"),
                    h_unseen_homolog_cal=h_st.get("calibrated_bits_per_res"),
                    h_unseen_fold_cal=u_st.get("calibrated_bits_per_res"),
                )
        row = _strip_private_arrays(
            {
                "model_label": label,
                "metadata": ev.metadata(),
                "splits": {
                    "eval_train_sub": seen_res,
                    "eval_unseen_homolog": hom_res,
                    "eval_unseen_fold": uf_res,
                },
                "three_tier": three_tier,
                "wall_sec": round(time.perf_counter() - t_m, 2),
            }
        )
        results.append(row)
        mlm_3t = three_tier.get("mlm_15", {})
        print(
            f"[s3.4-sota] {label}: dh_univ_cal={mlm_3t.get('delta_h_univ_cal')}, "
            f"dh_spec_cal={mlm_3t.get('delta_h_spec_cal')}, "
            f"Delta_cal_uf={(uf_res.get('mlm_15') or {}).get('Delta_cal')} ({row['wall_sec']}s)",
            flush=True,
        )

    for ckpt_p in args.nextgen_ckpts:
        ev_ng = _wrap_nextgen_ckpt_as_evaluator(ckpt_p.resolve(), device=eff_device, dtype=args.dtype)
        _eval_one(ev_ng, f"nextgen:{ckpt_p.stem}")
        del ev_ng
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for m_spec in args.open_models:
        try:
            ev_op = load_open_audit_evaluator(
                m_spec,
                device=eff_device,
                dtype=args.dtype,
                model_root=args.model_root,
            )
        except Exception as exc:
            print(f"[s3.4-sota] Skipping unavailable open model {m_spec}: {exc}", flush=True)
            continue
        _eval_one(ev_op, m_spec)
        del ev_op
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _sanitize_panel_models(results)

    if args.single_job_json is not None:
        args.single_job_json.parent.mkdir(parents=True, exist_ok=True)
        w_payload = (
            {"skipped": False, "row": results[0]}
            if results
            else {"skipped": True}
        )
        args.single_job_json.write_text(
            json.dumps(w_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return

    payload = {
        "schema": "s3_4_open_sota_panel_benchmark",
        "arm_id": args.arm_id,
        "H0_bits_aa20": H0_BITS,
        "n_mlm15_draws": int(args.n_mlm15_draws),
        "n_loo_probes": int(args.n_loo_probes),
        "max_seqs_per_split": int(args.max_seqs_per_split),
        "n_models_evaluated": len(results),
        "models": results,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json_with_sha256(args.out_json.resolve(), payload)
    print(f"[s3.4-sota] Wrote {args.out_json} ({len(results)} models).", flush=True)


if __name__ == "__main__":
    main()
