"""Milestone evaluation harness for `PanModalArenaModel` checkpoints: stage receipts, checkpoint loading, adapter.

One milestone checkpoint (a flagship `ckpt_tok_*.pt` or a natural-subset arena `<run_id>.ckpt.pt`) is evaluated in
independent stages. Each stage writes `<output_dir>/<stage>.json` (+ `.sha256`) once it completes on every rank, and a
rerun skips a stage whose verified receipt matches the checkpoint digest and the stage configuration digest.
`milestone_summary.json` lists every stage as `complete`, `failed`, `pending` or `not_requested`; a stage that raised
on any rank never gets a receipt, so no partial number is ever presented as complete. Under `benchmarks_not_run` it
also names the planned benchmarks that have no stage (`BENCHMARKS_NOT_RUN`), so their absence is not read as a result.

`PanModalSequenceAdapter` exposes the pure-sequence (`B_ext = 0`) interface the sequence-model evaluators in
`src/infosd/architectures/evaluation.py` and this module call, so those evaluators run unchanged.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import time
import traceback
from typing import Any
import zipfile

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from ..architectures.backbone import ArchitectureTransformer
from ..architectures.spec import AA20, BOS_TOKEN_ID, INPUT_VOCAB_SIZE, MASK_TOKEN_ID, PAD_TOKEN_ID, VOCAB_AA
from ..core.io import write_json_with_sha256
from ..distributed_eval import (
    EvalDistContext,
    broadcast_object_from_rank0,
    build_canonical_batches,
    gather_indexed_objects,
    gather_indexed_objects_to_rank0,
    lpt_partition_indices,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..probing.probes import (
    DEFAULT_RIDGE_LAMBDAS,
    _safe_mean,
    _safe_r2,
    _safe_spearman,
    fit_ridge_svd_cv,
)
from ..provenance import canonical_config_snapshot_and_sha256
from ..supply_demand.corpus import NaturalBundle, sha256_file
from ..supply_demand.evaluation import _score_ar_sequences_nll_sum, evaluate_proteingym_substitutions
from ..supply_demand.objectives import encode_aa_sequence
from .evaluation import FamilyHomologBank, evaluate_natural_panmodal_milestone
from .models import ArenaForwardOutput, PanModalArenaModel
from .spec import ARENA_CHECKPOINT_SCHEMA, ArenaModelSpec

AA_TO_IDX: dict[str, int] = {ch: idx for idx, ch in enumerate(AA20)}

FLAGSHIP_CHECKPOINT_SCHEMA: str = "panmodal_flagship_checkpoint"  # written by the flagship trainer
STAGE_RECEIPT_SCHEMA: str = "infosd_milestone_stage_receipt"
SUMMARY_SCHEMA: str = "infosd_milestone_eval_summary"
SUMMARY_FILENAME: str = "milestone_summary.json"

STAGE_ORDER: tuple[str, ...] = (
    "tiers",
    "probes",
    "megascale",
    "domainome",
    "proteingym217",
    "cath42",
)
PRESETS: dict[str, tuple[str, ...]] = {"standard": STAGE_ORDER[:5], "key": STAGE_ORDER}
# Benchmarks the evaluation plan names that no stage here runs, with the reason; every summary carries them
BENCHMARKS_NOT_RUN: dict[str, str] = {"pfmbench_core": "no evaluator exists in this repository"}

# Conditioning-track labels attached to every reported number.
PURE_SEQUENCE: str = "pure_sequence_b_ext_0"
STRUCTURE_3D: str = "structure_3d_conditioned"
HOMOLOG: str = "homolog_conditioned"

# In-loop keys (`evaluate_natural_panmodal_milestone`) -> canonical InfoSD receipt keys of the `tiers` stage.
TIER_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("L_T", "L_T"),
    ("L_H", "L_H"),
    ("L_F", "L_F"),
    ("L_F_cal", "L_F_cal"),
    ("H_h_at_T_f", "H_unseen_homolog_at_T_uf"),
    ("T_opt_f", "optimal_temperature"),
    ("Delta_cal", "Delta_cal"),
    ("delta_h_global", "delta_h_global"),
    ("delta_h_global_cal", "delta_h_global_cal"),
    ("delta_h_cluster", "delta_h_cluster"),
    ("delta_h_cluster_cal", "delta_h_cluster_cal"),
    ("delta_h_instance", "delta_h_instance"),
)
B_EXT_KEYS: tuple[tuple[str, str], ...] = (("b_ext_3d_cal", STRUCTURE_3D), ("b_ext_homolog_cal", HOMOLOG))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_stages(preset: str | None, stages: Sequence[str] | None) -> tuple[str, ...]:
    """Return the requested stages in canonical order; exactly one of `preset` / `stages` must be given."""
    if (preset is None) == (not stages):
        raise ValueError("Pass exactly one of --preset or --stages")
    if preset is not None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
        return PRESETS[preset]
    unknown = sorted(set(stages or ()) - set(STAGE_ORDER))
    if unknown:
        raise ValueError(f"Unknown stages {unknown}; expected a subset of {list(STAGE_ORDER)}")
    return tuple(s for s in STAGE_ORDER if s in set(stages or ()))


# --------------------------------------------------------------------------- #
# Checkpoint identity and model loading
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MilestoneCheckpoint:
    """Identity and evaluation settings recorded in one milestone checkpoint."""

    name: str
    sha256: str
    kind: str  # "flagship" | "arena_run"
    run_id: str
    track: str
    global_step: int
    realized_tokens_seen: int | None
    model_spec: ArenaModelSpec
    eval_arm_id: str
    eval_seed: int
    training_git_commit: str | None
    training_config_sha256: str | None
    in_loop_record: dict[str, Any] | None

    def identity(self) -> dict[str, Any]:
        return {
            "checkpoint_name": self.name,
            "checkpoint_sha256": self.sha256,
            "checkpoint_kind": self.kind,
            "run_id": self.run_id,
            "track": self.track,
            "global_step": self.global_step,
            "realized_tokens_seen": self.realized_tokens_seen,
            "arch_family": self.model_spec.arch_family,
            "scale_tier": self.model_spec.scale_tier,
            "training_git_commit": self.training_git_commit,
            "training_config_sha256": self.training_config_sha256,
        }


def verified_file_sha256(path: Path) -> str:
    """Hash `path` and fail fast when a `<path>.sha256` sidecar records a different digest."""
    digest = sha256_file(path)
    sidecar = path.with_name(f"{path.name}.sha256")
    if sidecar.is_file():
        parts = sidecar.read_text(encoding="utf-8").split()
        if not parts or parts[0].lower() != digest:
            raise RuntimeError(f"SHA-256 mismatch for {path.name}: sidecar {parts[:1]}, file {digest}")
    return digest


def parse_milestone_checkpoint(payload: Mapping[str, Any], *, name: str, sha256: str) -> MilestoneCheckpoint:
    """Read the evaluation identity from a flagship or arena checkpoint payload; fail fast on any other schema."""
    schema = payload.get("schema")
    step = int(payload["global_step"])
    prov = payload.get("provenance") if isinstance(payload.get("provenance"), Mapping) else {}
    if schema == FLAGSHIP_CHECKPOINT_SCHEMA:
        cfg = payload["flagship_config"]
        spec = ArenaModelSpec.from_dict(cfg["model_spec"])
        kind, track = "flagship", str(payload["track"])
        arm_id, seed = str(cfg.get("eval_arm_id", "M2000")), int(cfg["seed"])
        tokens: int | None = int(payload["realized_tokens_seen"])
    elif schema == ARENA_CHECKPOINT_SCHEMA:
        run_spec = payload["run_spec"]
        if run_spec.get("pool_type") != "natural":
            raise ValueError(f"{name}: milestone evaluation needs a natural-pool arena run, got {run_spec.get('pool_type')!r}")
        spec = ArenaModelSpec.from_dict(run_spec["model_spec"])
        kind = "arena_run"
        track = str((run_spec.get("extra_tags") or {}).get("arena_track") or "natural_panmodal_arena")
        arm_id, seed, tokens = str(run_spec["natural_arm_id"]), int(run_spec["seed"]), None
    else:
        raise ValueError(f"{name}: unsupported checkpoint schema {schema!r}")
    in_loop = next(
        (dict(m) for m in reversed(list(payload.get("milestones") or [])) if int(m.get("global_step", -1)) == step),
        None,
    )
    return MilestoneCheckpoint(
        name=name,
        sha256=sha256,
        kind=kind,
        run_id=str(payload["run_id"]),
        track=track,
        global_step=step,
        realized_tokens_seen=tokens,
        model_spec=spec,
        eval_arm_id=arm_id,
        eval_seed=seed,
        training_git_commit=prov.get("git_commit"),
        training_config_sha256=payload.get("config_sha256") or prov.get("config_sha256"),
        in_loop_record=in_loop,
    )


def load_milestone_model(
    ckpt_path: Path,
    *,
    ctx: EvalDistContext,
    device: torch.device,
) -> tuple[PanModalArenaModel, MilestoneCheckpoint]:
    """Verify the checkpoint digest on rank 0, then memory-map it on every rank and build the eval-mode model."""
    path = Path(ckpt_path).resolve()
    digest = str(broadcast_object_from_rank0(verified_file_sha256(path) if ctx.is_rank0 else "", is_distributed=ctx.is_distributed))
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"{path.name} does not hold a checkpoint mapping")
    meta = parse_milestone_checkpoint(payload, name=path.name, sha256=digest)
    state = {}
    for key, val in payload["model_state_dict"].items():
        clean = str(key)
        for prefix in ("module.", "_orig_mod."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        state[clean] = val
    model = PanModalArenaModel(meta.model_spec).to(device)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    del payload, state
    return model, meta


class PanModalSequenceAdapter(ArchitectureTransformer):
    """Pure-sequence (`B_ext = 0`) view of a `PanModalArenaModel` for the sequence-model evaluators.

    Those evaluators call `model(ids, valid, right_padded=True)`, `forward_with_readout` and `forward_with_layer_taps`,
    and `architectures.evaluation._unwrap_arch_model` admits only `ArchitectureTransformer` instances. This subclass
    therefore skips that class's constructor and forwards the three calls to the wrapped arena model with no structure
    or homolog input. Token ids agree without remapping: the sequence-model `MASK_TOKEN_ID = 21` is the arena
    `ALT_MASK_AA_ID` (normalized to `MASK_AA_ID` inside the arena forward) and `PAD_TOKEN_ID = PAD_AA_ID = 22`.
    Layer taps are the arena depth taps (`stem`, `loop1`, `loop2`, `final`).
    """

    is_causal = False
    input_vocab_size = INPUT_VOCAB_SIZE

    def __init__(self, arena_model: PanModalArenaModel) -> None:
        nn.Module.__init__(self)
        self.arena = arena_model
        self.spec = arena_model.spec
        self.max_seq_len = int(arena_model.spec.max_seq_len)

    def _pure_sequence_forward(
        self, input_ids: torch.Tensor, valid_mask: torch.Tensor | None, *, taps: bool = False
    ) -> ArenaForwardOutput:
        return self.arena(input_ids, valid_mask, record_depth_taps=taps)

    def forward(  # type: ignore[override]
        self, input_ids: torch.Tensor, valid_mask: torch.Tensor | None = None, *, right_padded: bool = True
    ) -> torch.Tensor:
        return self._pure_sequence_forward(input_ids, valid_mask).aa_logits

    def forward_with_readout(
        self, input_ids: torch.Tensor, valid_mask: torch.Tensor | None = None, *, right_padded: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self._pure_sequence_forward(input_ids, valid_mask)
        return out.aa_logits, out.h_final

    def forward_with_layer_taps(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        right_padded: bool = True,
        record_taps: bool = True,
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        out = self._pure_sequence_forward(input_ids, valid_mask, taps=True)
        return out.aa_logits, list(out.depth_taps)


# --------------------------------------------------------------------------- #
# Receipts and stage orchestration
# --------------------------------------------------------------------------- #


def json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays to JSON types and non-finite floats to None."""
    if isinstance(obj, Mapping):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        return json_safe(obj.tolist())
    if isinstance(obj, float):
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None
    return obj


def load_complete_receipt(path: Path) -> dict[str, Any] | None:
    """Return a stage receipt whose `.sha256` sidecar verifies and whose status is complete, else None."""
    sidecar = path.with_name(f"{path.name}.sha256")
    if not (path.is_file() and sidecar.is_file()):
        return None
    parts = sidecar.read_text(encoding="utf-8").split()
    if not parts or parts[0] != sha256_file(path):
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != STAGE_RECEIPT_SCHEMA or doc.get("status") != "complete":
        return None
    return doc


@dataclass(frozen=True)
class StagePlan:
    """One stage: its configuration (settings and asset digests, hashed into the receipt) and its runner.

    `run` executes on every rank and returns the stage metrics (rank 0's copy is recorded).
    """

    name: str
    config: Mapping[str, Any]
    run: Callable[[], Mapping[str, Any]]


def _agree_all_ok(ok: bool, ctx: EvalDistContext, device: torch.device) -> bool:
    if not ctx.is_distributed:
        return ok
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(int(flag.item()))


def run_stage_plans(
    plans: Sequence[StagePlan],
    *,
    output_dir: Path,
    checkpoint: MilestoneCheckpoint,
    eval_context: Mapping[str, Any],
    ctx: EvalDistContext,
    device: torch.device,
) -> dict[str, Any]:
    """Run `plans` in order with per-stage skip/resume and write `milestone_summary.json` after every stage.

    A stage counts as complete only when it returned on every rank; rank 0 then writes its receipt. A receipt for the
    same stage made from a different checkpoint or configuration is a hard error, never silently reused or replaced.
    Returns the summary (on every rank).
    """
    out_dir = Path(output_dir)
    requested = [p.name for p in plans]
    outcomes: dict[str, dict[str, Any]] = {}

    def _write_summary() -> dict[str, Any]:
        stages: dict[str, Any] = {}
        for name in STAGE_ORDER:
            if name in outcomes:
                stages[name] = outcomes[name]
                continue
            prior = load_complete_receipt(out_dir / f"{name}.json")
            if prior is not None and prior["checkpoint"]["checkpoint_sha256"] == checkpoint.sha256:
                stages[name] = {"status": "complete", "receipt": f"{name}.json", "reused": True}
            else:
                stages[name] = {"status": "pending" if name in requested else "not_requested"}
        all_done = all(stages[n]["status"] == "complete" for n in requested)
        summary = {
            "schema": SUMMARY_SCHEMA,
            "status": "complete" if all_done else "incomplete",
            "requested_stages": requested,
            "stages": stages,
            "benchmarks_not_run": dict(BENCHMARKS_NOT_RUN),
            "checkpoint": checkpoint.identity(),
            "eval_context": dict(eval_context),
            "updated_utc": utc_now(),
        }
        if ctx.is_rank0:
            write_json_with_sha256(out_dir / SUMMARY_FILENAME, summary)
        return summary

    summary = _write_summary()
    for plan in plans:
        receipt_path = out_dir / f"{plan.name}.json"
        _, cfg_sha = canonical_config_snapshot_and_sha256(json_safe(plan.config))
        decision = "run"
        if ctx.is_rank0:
            prior = load_complete_receipt(receipt_path)
            if prior is not None:
                same = (
                    prior["checkpoint"]["checkpoint_sha256"] == checkpoint.sha256
                    and prior["stage_config_sha256"] == cfg_sha
                )
                decision = "reuse" if same else "conflict"
        decision = str(broadcast_object_from_rank0(decision, is_distributed=ctx.is_distributed))
        if decision == "conflict":
            raise RuntimeError(
                f"{receipt_path} holds a complete receipt for a different checkpoint or stage configuration; "
                "use a fresh --output-dir instead of overwriting it"
            )
        if decision == "reuse":
            outcomes[plan.name] = {"status": "complete", "receipt": receipt_path.name, "reused": True}
            if ctx.is_rank0:
                print(f"[milestone-eval] {plan.name}: verified receipt present, skipping", flush=True)
            continue

        t0 = time.perf_counter()
        error = ""
        metrics: Mapping[str, Any] = {}
        try:
            metrics = plan.run()
            ok = True
        except Exception as err:  # recorded as a failed stage; the remaining stages still run
            ok = False
            error = f"{type(err).__name__}: {err}"[-2000:]
            print(f"[milestone-eval] rank {ctx.rank} stage {plan.name} failed:\n{traceback.format_exc()}", flush=True)
        all_ok = _agree_all_ok(ok, ctx, device)
        wall = round(time.perf_counter() - t0, 2)
        if all_ok:
            if ctx.is_rank0:
                receipt = {
                    "schema": STAGE_RECEIPT_SCHEMA,
                    "status": "complete",
                    "stage": plan.name,
                    "checkpoint": checkpoint.identity(),
                    "stage_config": json_safe(plan.config),
                    "stage_config_sha256": cfg_sha,
                    "eval_context": dict(eval_context),
                    "metrics": json_safe(metrics),
                    "wall_sec": wall,
                    "created_utc": utc_now(),
                }
                digest = write_json_with_sha256(receipt_path, receipt)
                print(f"[milestone-eval] {plan.name}: complete in {wall:.1f}s -> {receipt_path.name}", flush=True)
            else:
                digest = ""
            outcomes[plan.name] = {
                "status": "complete",
                "receipt": receipt_path.name,
                "receipt_sha256": str(broadcast_object_from_rank0(digest, is_distributed=ctx.is_distributed)),
                "reused": False,
                "wall_sec": wall,
            }
        else:
            outcomes[plan.name] = {
                "status": "failed",
                "error": error or "failed on another rank",
                "wall_sec": wall,
            }
        summary = _write_summary()
    return summary


# --------------------------------------------------------------------------- #
# Stage: three-tier gains, Delta_cal and b_ext (the trainer's in-loop protocol)
# --------------------------------------------------------------------------- #


def build_tier_homolog_bank(bundle: NaturalBundle, arm_id: str, spec: ArenaModelSpec) -> FamilyHomologBank | None:
    """The training-arm superfamily bank, built exactly as the arena and flagship trainers build it."""
    if not spec.supports_homolog_conditioning:
        return None
    train_store, train_meta = bundle.load_split(f"train_{arm_id}")
    return FamilyHomologBank(train_store, train_meta["cath_h"].tolist(), max_homologs=spec.max_homologs)


def summarize_tier_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Split an `evaluate_natural_panmodal_milestone` record into canonical tier, b_ext and in-loop readout blocks."""
    tiers = {can: record[raw] for can, raw in TIER_KEY_MAP}
    tiers["guardrail_violated"] = bool(record["guardrail_violated"])
    tiers["conditioning"] = PURE_SEQUENCE
    b_ext = {key: {"value": record.get(key), "conditioning": cond} for key, cond in B_EXT_KEYS}
    consumed = {raw for _, raw in TIER_KEY_MAP} | {k for k, _ in B_EXT_KEYS}
    consumed |= {"guardrail_violated", "b_ext_primary_cal", "epoch", "arm_id", "eval_wall_sec"}
    readouts = {k: v for k, v in record.items() if k not in consumed}
    return {
        "three_tier": tiers,
        "b_ext": b_ext,
        "trainer_online_readouts": {
            "note": (
                "Remaining outputs of the trainer's in-loop evaluator from the same call (pure-sequence MegaScale "
                "zero-shot ddG, 75/25 burial ridge by tap, contact-head AUROC/P@L); kept to cross-check the "
                "trainer's milestone records. The probes and megascale stages are the authoritative readouts."
            ),
            "conditioning": PURE_SEQUENCE,
            **readouts,
        },
    }


def tier_in_loop_deltas(summary: Mapping[str, Any], in_loop: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Recomputed-minus-recorded differences against the checkpoint's own in-loop milestone record."""
    if in_loop is None:
        return None
    out: dict[str, Any] = {}
    for can, raw in TIER_KEY_MAP:
        if raw in in_loop and in_loop[raw] is not None:
            out[can] = float(summary["three_tier"][can]) - float(in_loop[raw])
    for key, _ in B_EXT_KEYS:
        new, old = summary["b_ext"][key]["value"], in_loop.get(key)
        if new is not None and old is not None:
            out[key] = float(new) - float(old)
    return out


def run_tiers_stage(
    model: PanModalArenaModel,
    checkpoint: MilestoneCheckpoint,
    *,
    bundle_dir: Path,
    batch_size: int,
    precision: str,
) -> dict[str, Any]:
    bundle = NaturalBundle(bundle_dir)
    bank = build_tier_homolog_bank(bundle, checkpoint.eval_arm_id, checkpoint.model_spec)
    record = evaluate_natural_panmodal_milestone(
        model,
        bundle,
        arm_id=checkpoint.eval_arm_id,
        epoch=0,
        batch_size=batch_size,
        precision=precision,
        train_homolog_bank=bank,
        eval_seed=checkpoint.eval_seed,
    )
    summary = summarize_tier_record(record)
    summary["panel"] = {"arm_id": checkpoint.eval_arm_id, "eval_seed": checkpoint.eval_seed, "mlm_draws": 2}
    summary["recomputed_minus_in_loop_record"] = tier_in_loop_deltas(summary, checkpoint.in_loop_record)
    return summary


# --------------------------------------------------------------------------- #
# Pure-sequence MegaScale cross-family Ridge, Domainome, and ProteinGym-217
# --------------------------------------------------------------------------- #


def _autocast_ctx(device: torch.device, dtype: torch.dtype) -> Any:
    if device.type == "cuda" and dtype == torch.bfloat16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _group_bootstrap_ci(
    values_by_group: Mapping[str, Sequence[float] | float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Compute equal-group-weighted mean and cluster-bootstrap 95% CI."""
    group_means = np.asarray(
        [
            float(np.mean(v)) if isinstance(v, Sequence) and not isinstance(v, (str, bytes)) else float(v)
            for _, v in sorted(values_by_group.items())
        ],
        dtype=np.float64,
    )
    group_means = group_means[np.isfinite(group_means)]
    n_g = int(group_means.size)
    if n_g == 0:
        return {"n_groups": 0, "group_mean": None, "ci95": [None, None]}
    pt = float(np.mean(group_means))
    if n_g == 1 or n_bootstrap <= 0:
        return {"n_groups": n_g, "group_mean": pt, "ci95": [pt, pt]}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_g, size=(int(n_bootstrap), n_g))
    draws = group_means[idx].mean(axis=1)
    return {
        "n_groups": n_g,
        "group_mean": pt,
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
    }


def _site_crossfit_calibrated_mse(
    pred: np.ndarray,
    target: np.ndarray,
    domains: Sequence[str],
    sites: Sequence[int],
    *,
    n_site_folds: int = 5,
) -> float:
    """Within-domain 5-fold site-crossfitted affine calibration MSE (strictly disjoint mutated sites)."""
    p_all = np.asarray(pred, dtype=np.float64)
    y_all = np.asarray(target, dtype=np.float64)
    dom_arr = np.asarray(domains)
    site_arr = np.asarray(sites, dtype=np.int64)
    sq_errs: list[np.ndarray] = []

    for dom_name in sorted(set(dom_arr.tolist())):
        m_d = dom_arr == dom_name
        p_d = p_all[m_d]
        y_d = y_all[m_d]
        s_d = site_arr[m_d]
        uniq_s = np.unique(s_d)
        if uniq_s.size < 2 or p_d.size < 4:
            sq_errs.append((p_d - y_d) ** 2)
            continue
        k_f = min(int(n_site_folds), int(uniq_s.size))
        site_to_fold = {int(s_val): idx % k_f for idx, s_val in enumerate(uniq_s.tolist())}
        f_assign = np.asarray([site_to_fold[int(sv)] for sv in s_d.tolist()], dtype=np.int64)
        cal_pred = np.empty_like(p_d)
        for f_i in range(k_f):
            te = f_assign == f_i
            tr = ~te
            if int(tr.sum()) < 2:
                cal_pred[te] = p_d[te]
                continue
            x_tr = p_d[tr]
            y_tr = y_d[tr]
            vx = float(np.var(x_tr))
            if vx <= 1e-12:
                slope = 0.0
                intercept = float(np.mean(y_tr))
            else:
                slope = float(np.cov(x_tr, y_tr, bias=True)[0, 1] / vx)
                intercept = float(np.mean(y_tr) - slope * np.mean(x_tr))
            cal_pred[te] = slope * p_d[te] + intercept
        sq_errs.append((cal_pred - y_d) ** 2)

    if not sq_errs:
        return float("nan")
    return float(np.mean(np.concatenate(sq_errs, axis=0)))


@torch.no_grad()
def evaluate_megascale_cross_family_ridge(
    model: ArchitectureTransformer,
    ms_payload: Mapping[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 128,
    max_variants_per_domain: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Cross-family frozen-representation SVD-Ridge probe on MegaScale folding stability."""
    ctx = resolve_eval_dist_context(rank, world_size)
    t0 = time.perf_counter()
    domains = list(ms_payload.get("domains") or [])
    if not domains:
        return {"status": "unavailable"}

    ac_ctx = _autocast_ctx(device, dtype)

    def _extract_readout_batch(seq_arrs: Sequence[np.ndarray]) -> list[np.ndarray]:
        out_h: list[np.ndarray] = [None] * len(seq_arrs)  # type: ignore[list-item]
        order = sorted(range(len(seq_arrs)), key=lambda i: int(seq_arrs[i].size))
        for s0 in range(0, len(order), max(1, int(batch_size))):
            idxs = order[s0 : s0 + int(batch_size)]
            lens = [int(seq_arrs[i].size) for i in idxs]
            max_l = max(lens)
            if model.is_causal:
                pad_l = ((max_l + 1 + 15) // 16) * 16
                inp = torch.full((len(idxs), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                val = torch.zeros((len(idxs), pad_l), dtype=torch.bool, device=device)
                for r_i, orig_i in enumerate(idxs):
                    arr = seq_arrs[orig_i]
                    ln = int(arr.size)
                    inp[r_i, 0] = BOS_TOKEN_ID
                    inp[r_i, 1 : 1 + ln] = torch.from_numpy(arr).to(device=device, dtype=torch.long)
                    val[r_i, : 1 + ln] = True
                with ac_ctx:
                    _, h_f = model.forward_with_readout(inp, val, right_padded=True)
                h_np = h_f.float().cpu().numpy()
                for r_i, orig_i in enumerate(idxs):
                    out_h[orig_i] = h_np[r_i, 1 : 1 + lens[r_i]]
            else:
                pad_l = ((max_l + 15) // 16) * 16
                inp = torch.full((len(idxs), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                val = torch.zeros((len(idxs), pad_l), dtype=torch.bool, device=device)
                for r_i, orig_i in enumerate(idxs):
                    arr = seq_arrs[orig_i]
                    ln = int(arr.size)
                    inp[r_i, :ln] = torch.from_numpy(arr).to(device=device, dtype=torch.long)
                    val[r_i, :ln] = True
                with ac_ctx:
                    _, h_f = model.forward_with_readout(inp, val, right_padded=True)
                h_np = h_f.float().cpu().numpy()
                for r_i, orig_i in enumerate(idxs):
                    out_h[orig_i] = h_np[r_i, : lens[r_i]]
        return out_h

    def _collect_stratum(stratum_names: tuple[str, ...]) -> dict[str, Any]:
        sel_doms = [d for d in domains if str(d.get("stratum")) in stratum_names]
        costs = [float(len(d.get("variants") or []) * len(str(d.get("wildtype") or ""))) for d in sel_doms]
        my_dom_ids = lpt_partition_indices(costs, ctx.rank, ctx.world_size)
        local_rows: list[tuple[int, tuple[np.ndarray, np.ndarray, str, np.ndarray, np.ndarray]]] = []

        for d_idx in my_dom_ids:
            dom = sel_doms[d_idx]
            wt_str = str(dom["wildtype"]).strip().upper()
            if not wt_str or any(ch not in AA_TO_IDX for ch in wt_str) or len(wt_str) > model.max_seq_len:
                continue
            wt_enc = encode_aa_sequence(wt_str)
            vars_raw = list(dom.get("variants") or [])
            if max_variants_per_domain > 0 and len(vars_raw) > max_variants_per_domain:
                stride = max(1, len(vars_raw) // int(max_variants_per_domain))
                vars_raw = vars_raw[::stride][: int(max_variants_per_domain)]
            if len(vars_raw) < 4:
                continue

            mut_seqs: list[np.ndarray] = []
            pos_l: list[int] = []
            y_l: list[float] = []
            for v in vars_raw:
                p_i = int(v[0])
                m_ch = str(v[2])
                if 0 <= p_i < len(wt_enc) and m_ch in AA_TO_IDX:
                    mc = wt_enc.copy()
                    mc[p_i] = AA_TO_IDX[m_ch]
                    mut_seqs.append(mc)
                    pos_l.append(p_i)
                    y_l.append(float(v[3]))
            if len(mut_seqs) < 4:
                continue

            all_h = _extract_readout_batch([wt_enc] + mut_seqs)
            wt_h = all_h[0]
            delta_mat = np.stack([all_h[k + 1][pos_l[k]] - wt_h[pos_l[k]] for k in range(len(mut_seqs))], axis=0)
            d_name = str(dom.get("name", f"ms_{d_idx}"))
            local_rows.append(
                (
                    int(d_idx),
                    (
                        delta_mat,
                        np.asarray(y_l, dtype=np.float64),
                        d_name,
                        np.full(len(mut_seqs), d_idx, dtype=np.int64),
                        np.asarray(pos_l, dtype=np.int64),
                    ),
                )
            )

        merged = gather_indexed_objects_to_rank0(local_rows, is_distributed=ctx.is_distributed)
        if not merged:
            return {"n_domains": 0}
        feats = [p[0] for _, p in merged]
        ys = [p[1] for _, p in merged]
        dom_ids: list[str] = []
        for _, p in merged:
            dom_ids.extend([p[2]] * int(p[1].size))
        dom_int = [p[3] for _, p in merged]
        sites = [p[4] for _, p in merged]
        return {
            "n_domains": len(feats),
            "X": np.concatenate(feats, axis=0),
            "y": np.concatenate(ys, axis=0),
            "dom_names": dom_ids,
            "groups": np.concatenate(dom_int, axis=0),
            "sites": np.concatenate(sites, axis=0),
        }

    tr_pack = _collect_stratum(("seen_pool_natural",))
    has_enough_seen = bool(
        broadcast_object_from_rank0(
            tr_pack.get("n_domains", 0) >= 2 if ctx.is_rank0 else False,
            is_distributed=ctx.is_distributed,
        )
    )
    if not has_enough_seen:
        return {"status": "insufficient_seen_domains"}

    te_packs = {s_tag: _collect_stratum((s_tag,)) for s_tag in ("unseen_fold_natural", "de_novo_design")}

    out_res: dict[str, Any] | None = None
    if ctx.is_rank0:
        n_cv = min(5, int(len(set(tr_pack["groups"].tolist()))))
        fit = fit_ridge_svd_cv(
            tr_pack["X"],
            tr_pack["y"],
            tr_pack["groups"],
            lambdas=DEFAULT_RIDGE_LAMBDAS,
            n_cv_folds=max(2, n_cv),
            device=device,
        )
        w_vec = fit["weights"]
        b_val = float(fit["intercept"])

        out_strata: dict[str, Any] = {}
        for s_tag in ("unseen_fold_natural", "de_novo_design"):
            te_pack = te_packs[s_tag]
            if te_pack.get("n_domains", 0) == 0:
                continue
            preds = te_pack["X"].astype(np.float64) @ w_vec + b_val
            y_te = te_pack["y"]
            d_names = np.asarray(te_pack["dom_names"])
            per_dom_rho: dict[str, float] = {}
            for dn in sorted(set(d_names.tolist())):
                m_dn = d_names == dn
                if int(m_dn.sum()) >= 4:
                    per_dom_rho[dn] = _safe_spearman(preds[m_dn], y_te[m_dn])
            boot = _group_bootstrap_ci(per_dom_rho, n_bootstrap=2000)
            trans_mse = float(np.mean((preds - y_te) ** 2))
            cal_mse = _site_crossfit_calibrated_mse(preds, y_te, te_pack["dom_names"], te_pack["sites"])
            out_strata[s_tag] = {
                "n_domains": int(te_pack["n_domains"]),
                "n_variants": int(y_te.size),
                "mean_spearman": boot["group_mean"],
                "spearman_ci95": boot["ci95"],
                "transfer_mse": trans_mse,
                "transfer_r2": _safe_r2(y_te, preds),
                "calibrated_mse": cal_mse,
            }

        out_res = {
            "readout_type": "frozen_representation_ridge_R",
            "train_stratum": "seen_pool_natural",
            "n_train_domains": int(tr_pack["n_domains"]),
            "n_train_variants": int(tr_pack["y"].size),
            "selected_lambda": float(fit.get("best_lambda", 1.0)),
            "by_test_stratum": out_strata,
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
    return broadcast_object_from_rank0(out_res, is_distributed=ctx.is_distributed)


def load_domainome_domains(
    cohort_json: Path | None = None,
    raw_zip: Path | None = None,
    *,
    max_domains: int = 0,
    max_variants_per_domain: int = 0,
) -> list[dict[str, Any]]:
    """Load Domainome domains from canonical 96-group `cohort.json` or raw Zenodo `.txt.zip`."""
    domains: list[dict[str, Any]] = []
    if cohort_json is not None and cohort_json.is_file():
        doc = json.loads(cohort_json.read_text(encoding="utf-8"))
        for dom in doc.get("domains", []):
            wt = str(dom["wildtype"]).strip().upper()
            if not wt or any(ch not in AA_TO_IDX for ch in wt):
                continue
            vars_clean: list[tuple[int, str, float]] = []
            for v in dom.get("variants", []):
                pos0 = int(v["position"]) - 1
                mut_aa = str(v["mutant"]).strip().upper()
                tgt = float(v["target"])
                if 0 <= pos0 < len(wt) and mut_aa in AA_TO_IDX and mut_aa != wt[pos0] and math.isfinite(tgt):
                    vars_clean.append((pos0, mut_aa, tgt))
            if max_variants_per_domain > 0 and len(vars_clean) > max_variants_per_domain:
                stride = max(1, len(vars_clean) // int(max_variants_per_domain))
                vars_clean = vars_clean[::stride][: int(max_variants_per_domain)]
            if len(vars_clean) >= 4:
                domains.append(
                    {
                        "name": str(dom["name"]),
                        "group": str(dom.get("group") or dom.get("pfam") or dom["name"]),
                        "wildtype": wt,
                        "variants": vars_clean,
                    }
                )
    elif raw_zip is not None and raw_zip.is_file():
        by_dom: dict[str, dict[str, Any]] = {}
        with zipfile.ZipFile(raw_zip, "r") as zf:
            member = zf.namelist()[0]
            with zf.open(member, "r") as raw_fh:
                reader = csv.DictReader(io.TextIOWrapper(raw_fh, encoding="utf-8"), delimiter="\t")
                for row in reader:
                    if str(row.get("STOP", "")).strip().upper() in ("TRUE", "1", "T"):
                        continue
                    dom_id = str(row["domain_ID"]).strip()
                    mut_aa = str(row["mut_aa"]).strip().upper()
                    wt_aa = str(row["wt_aa"]).strip().upper()
                    if mut_aa not in AA_TO_IDX or wt_aa not in AA_TO_IDX or mut_aa == wt_aa:
                        continue
                    try:
                        nf = float(row["normalized_fitness"])
                        pos_parent = int(float(row["position"]))
                        dom_start = int(dom_id.rsplit("_", 1)[-1])
                    except Exception:
                        continue
                    if not math.isfinite(nf):
                        continue
                    pos0 = pos_parent - dom_start
                    seq_mut = str(row["aa_seq"]).strip().upper()
                    if not (0 <= pos0 < len(seq_mut)) or any(ch not in AA_TO_IDX for ch in seq_mut):
                        continue
                    wt_seq = seq_mut[:pos0] + wt_aa + seq_mut[pos0 + 1 :]
                    ent = by_dom.get(dom_id)
                    if ent is None:
                        parts = dom_id.split("_")
                        pfam_grp = parts[1] if len(parts) >= 3 else str(row.get("uniprot_ID") or dom_id)
                        ent = {"name": dom_id, "group": pfam_grp, "wildtype": wt_seq, "variants": []}
                        by_dom[dom_id] = ent
                    if ent["wildtype"] == wt_seq:
                        ent["variants"].append((pos0, mut_aa, nf))
        for dom_id in sorted(by_dom):
            ent = by_dom[dom_id]
            vs = ent["variants"]
            if max_variants_per_domain > 0 and len(vs) > max_variants_per_domain:
                stride = max(1, len(vs) // int(max_variants_per_domain))
                vs = vs[::stride][: int(max_variants_per_domain)]
            if len(vs) >= 4:
                ent["variants"] = vs
                domains.append(ent)

    if max_domains > 0:
        domains = domains[: int(max_domains)]
    return domains


@torch.no_grad()
def evaluate_domainome_pillar(
    model: ArchitectureTransformer,
    domains: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 256,
    eval_ridge_probe: bool = True,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot masked-marginal (`M`) and 5-fold cross-family Ridge (`R`) on Domainome."""
    ctx = resolve_eval_dist_context(rank, world_size)
    t0 = time.perf_counter()
    valid_doms = [d for d in domains if len(str(d["wildtype"])) <= model.max_seq_len]
    if not valid_doms:
        return {"status": "unavailable", "n_domains": 0}

    ac_ctx = _autocast_ctx(device, dtype)
    zs_scores_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    dom_names_all: list[str] = []
    group_names_all: list[str] = []
    sites_all: list[np.ndarray] = []
    zs_rho_by_dom: dict[str, float] = {}
    zs_rhos_by_group: dict[str, list[float]] = {}

    if model.is_causal:
        zs_readout_type = "zero_shot_exact_delta_logp_M"
        prec = "bf16" if dtype == torch.bfloat16 else "fp32"
        costs_zs = [float((1 + len(d["variants"])) * len(str(d["wildtype"]))) for d in valid_doms]
        my_zs_ids = lpt_partition_indices(costs_zs, ctx.rank, ctx.world_size)
        local_zs_pairs: list[tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        for d_i in my_zs_ids:
            dom = valid_doms[d_i]
            wt_enc = encode_aa_sequence(str(dom["wildtype"]))
            vars_d = dom["variants"]
            n_var = len(vars_d)
            all_seqs = np.repeat(wt_enc[None, :], n_var + 1, axis=0)
            y_d = np.empty(n_var, dtype=np.float64)
            s_d = np.empty(n_var, dtype=np.int64)
            for v_k, (p0, mut_ch, tgt) in enumerate(vars_d):
                p_int = int(p0)
                all_seqs[1 + v_k, p_int] = AA_TO_IDX[str(mut_ch)]
                y_d[v_k] = float(tgt)
                s_d[v_k] = p_int
            nlls = _score_ar_sequences_nll_sum(model, all_seqs, batch_size=batch_size, precision=prec)
            zs_d = (nlls[0] - nlls[1:]).astype(np.float64, copy=False)
            local_zs_pairs.append((int(d_i), (zs_d, y_d, s_d)))

        for d_i, (zs_d, y_d, s_d) in gather_indexed_objects(local_zs_pairs, is_distributed=ctx.is_distributed):
            dom = valid_doms[d_i]
            d_name = str(dom["name"])
            g_name = str(dom["group"])
            rho_d = _safe_spearman(zs_d, y_d)
            zs_rho_by_dom[d_name] = rho_d
            zs_rhos_by_group.setdefault(g_name, []).append(rho_d)
            zs_scores_all.append(zs_d)
            targets_all.append(y_d)
            sites_all.append(s_d)
            dom_names_all.extend([d_name] * len(y_d))
            group_names_all.extend([g_name] * len(y_d))
    else:
        zs_readout_type = "zero_shot_masked_marginal_M"
        site_jobs: list[tuple[int, int, np.ndarray]] = []
        for d_i, dom in enumerate(valid_doms):
            wt_enc = encode_aa_sequence(str(dom["wildtype"]))
            uniq_pos = sorted({int(v[0]) for v in dom["variants"]})
            for p0 in uniq_pos:
                masked = wt_enc.copy()
                masked[p0] = MASK_TOKEN_ID
                site_jobs.append((d_i, p0, masked))

        order_sj = sorted(range(len(site_jobs)), key=lambda i: int(site_jobs[i][2].size))
        all_sj_batches = build_canonical_batches(len(order_sj), batch_size, order_idx=order_sj)
        my_sj_batches = stripe_canonical_batches(all_sj_batches, ctx.rank, ctx.world_size)
        local_sj_pairs: list[tuple[int, np.ndarray]] = []
        for cb in my_sj_batches:
            b_idx = cb.indices.tolist()
            lens = [int(site_jobs[i][2].size) for i in b_idx]
            pad_l = ((max(lens) + 15) // 16) * 16
            inp = torch.full((len(b_idx), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
            val = torch.zeros((len(b_idx), pad_l), dtype=torch.bool, device=device)
            for r_i, j_i in enumerate(b_idx):
                arr = site_jobs[j_i][2]
                ln = int(arr.size)
                inp[r_i, :ln] = torch.from_numpy(arr).to(device=device, dtype=torch.long)
                val[r_i, :ln] = True
            with ac_ctx:
                logits = model(inp, val, right_padded=True)
            lp_batch = F.log_softmax(logits.float()[..., :VOCAB_AA], dim=-1).cpu().numpy()
            for r_i, j_i in enumerate(b_idx):
                _d_i, p0, _ = site_jobs[j_i]
                local_sj_pairs.append((int(j_i), lp_batch[r_i, p0]))

        site_logprobs: dict[tuple[int, int], np.ndarray] = {}
        for j_i, lp_vec in gather_indexed_objects(local_sj_pairs, is_distributed=ctx.is_distributed):
            d_i, p0, _ = site_jobs[j_i]
            site_logprobs[(d_i, p0)] = lp_vec

        for d_i, dom in enumerate(valid_doms):
            wt_str = str(dom["wildtype"])
            d_name = str(dom["name"])
            g_name = str(dom["group"])
            zs_d = np.empty(len(dom["variants"]), dtype=np.float64)
            y_d = np.empty(len(dom["variants"]), dtype=np.float64)
            s_d = np.empty(len(dom["variants"]), dtype=np.int64)
            for v_k, (p0, mut_ch, tgt) in enumerate(dom["variants"]):
                lp_vec = site_logprobs[(d_i, int(p0))]
                wt_idx = AA_TO_IDX[wt_str[int(p0)]]
                mut_idx = AA_TO_IDX[str(mut_ch)]
                zs_d[v_k] = float(lp_vec[mut_idx] - lp_vec[wt_idx])
                y_d[v_k] = float(tgt)
                s_d[v_k] = int(p0)
            rho_d = _safe_spearman(zs_d, y_d)
            zs_rho_by_dom[d_name] = rho_d
            zs_rhos_by_group.setdefault(g_name, []).append(rho_d)
            zs_scores_all.append(zs_d)
            targets_all.append(y_d)
            sites_all.append(s_d)
            dom_names_all.extend([d_name] * len(y_d))
            group_names_all.extend([g_name] * len(y_d))

    n_uniq_groups = len({g for g, vals in zs_rhos_by_group.items() if any(math.isfinite(x) for x in vals)})

    oof_pred: np.ndarray | None = None
    n_outer = 0
    if eval_ridge_probe and n_uniq_groups >= 3:
        costs_dom = [float((1 + len(d["variants"])) * len(str(d["wildtype"]))) for d in valid_doms]
        my_dom_ids = lpt_partition_indices(costs_dom, ctx.rank, ctx.world_size)
        local_delta_pairs: list[tuple[int, np.ndarray]] = []
        for d_i in my_dom_ids:
            dom = valid_doms[d_i]
            wt_enc = encode_aa_sequence(str(dom["wildtype"]))
            seqs_dom: list[np.ndarray] = [wt_enc]
            pos_dom: list[int] = []
            for p0, mut_ch, _ in dom["variants"]:
                mc = wt_enc.copy()
                mc[int(p0)] = AA_TO_IDX[str(mut_ch)]
                seqs_dom.append(mc)
                pos_dom.append(int(p0))

            ln = int(wt_enc.size)
            h_list: list[np.ndarray] = []
            if model.is_causal:
                pad_l = ((ln + 1 + 15) // 16) * 16
                for b0 in range(0, len(seqs_dom), max(1, int(batch_size))):
                    chunk = seqs_dom[b0 : b0 + int(batch_size)]
                    inp = torch.full((len(chunk), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                    val = torch.zeros((len(chunk), pad_l), dtype=torch.bool, device=device)
                    val[:, : 1 + ln] = True
                    mat_np = np.stack(chunk, axis=0)
                    inp[:, 0] = BOS_TOKEN_ID
                    inp[:, 1 : 1 + ln] = torch.from_numpy(mat_np).to(device=device, dtype=torch.long)
                    with ac_ctx:
                        _, h_f = model.forward_with_readout(inp, val, right_padded=True)
                    h_list.append(h_f[:, 1 : 1 + ln, :].float().cpu().numpy())
            else:
                pad_l = ((ln + 15) // 16) * 16
                for b0 in range(0, len(seqs_dom), max(1, int(batch_size))):
                    chunk = seqs_dom[b0 : b0 + int(batch_size)]
                    inp = torch.full((len(chunk), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                    val = torch.zeros((len(chunk), pad_l), dtype=torch.bool, device=device)
                    val[:, :ln] = True
                    mat_np = np.stack(chunk, axis=0)
                    inp[:, :ln] = torch.from_numpy(mat_np).to(device=device, dtype=torch.long)
                    with ac_ctx:
                        _, h_f = model.forward_with_readout(inp, val, right_padded=True)
                    h_list.append(h_f[:, :ln, :].float().cpu().numpy())
            h_all = np.concatenate(h_list, axis=0)
            wt_h = h_all[0]
            mut_h = h_all[1:]
            idx_v = np.arange(len(pos_dom))
            pos_arr = np.asarray(pos_dom, dtype=np.int64)
            local_delta_pairs.append((int(d_i), mut_h[idx_v, pos_arr, :] - wt_h[pos_arr, :]))

        delta_blocks = [blk for _, blk in gather_indexed_objects(local_delta_pairs, is_distributed=ctx.is_distributed)]
        x_mat = np.concatenate(delta_blocks, axis=0)
        y_vec = np.concatenate(targets_all, axis=0)
        uniq_groups = sorted(set(group_names_all))
        n_outer = min(5, len(uniq_groups))
        grp_to_fold = {g: i % n_outer for i, g in enumerate(uniq_groups)}
        outer_fold = np.asarray([grp_to_fold[g] for g in group_names_all], dtype=np.int64)
        grp_idx_map = {g: idx for idx, g in enumerate(uniq_groups)}
        grp_int = np.asarray([grp_idx_map[g] for g in group_names_all], dtype=np.int64)

        local_fold_preds: list[tuple[int, np.ndarray]] = []
        for f_i in range(n_outer):
            if f_i % ctx.world_size != ctx.rank:
                continue
            te = outer_fold == f_i
            tr = ~te
            n_inner = min(5, len(set(grp_int[tr].tolist())))
            fit = fit_ridge_svd_cv(
                x_mat[tr],
                y_vec[tr],
                grp_int[tr],
                lambdas=DEFAULT_RIDGE_LAMBDAS,
                n_cv_folds=max(2, n_inner),
                device=device,
            )
            local_fold_preds.append((f_i, x_mat[te].astype(np.float64) @ fit["weights"] + float(fit["intercept"])))
        oof_pred = np.empty_like(y_vec)
        for f_i, pred_te in gather_indexed_objects(local_fold_preds, is_distributed=ctx.is_distributed):
            oof_pred[outer_fold == f_i] = pred_te

    out_dm: dict[str, Any] | None = None
    if ctx.is_rank0:
        zs_group_boot = _group_bootstrap_ci(zs_rhos_by_group, n_bootstrap=2000)
        zs_summary = {
            "readout_type": zs_readout_type,
            "n_domains": len(valid_doms),
            "n_family_groups": zs_group_boot["n_groups"],
            "n_variants": int(sum(len(y) for y in targets_all)),
            "domain_mean_spearman": _safe_mean(list(zs_rho_by_dom.values())),
            "group_mean_spearman": zs_group_boot["group_mean"],
            "group_spearman_ci95": zs_group_boot["ci95"],
        }

        ridge_summary: dict[str, Any] | None = None
        if oof_pred is not None:
            y_vec_r = np.concatenate(targets_all, axis=0)
            s_vec_r = np.concatenate(sites_all, axis=0)
            dom_arr = np.asarray(dom_names_all)
            grp_of_dom = {str(d["name"]): str(d["group"]) for d in valid_doms}
            r_rho_by_dom: dict[str, float] = {}
            r_rhos_by_group: dict[str, list[float]] = {}
            for dn in sorted(set(dom_names_all)):
                m_dn = dom_arr == dn
                rho_r = _safe_spearman(oof_pred[m_dn], y_vec_r[m_dn])
                r_rho_by_dom[dn] = rho_r
                r_rhos_by_group.setdefault(grp_of_dom[dn], []).append(rho_r)

            r_boot = _group_bootstrap_ci(r_rhos_by_group, n_bootstrap=2000)
            trans_mse = float(np.mean((oof_pred - y_vec_r) ** 2))
            cal_mse = _site_crossfit_calibrated_mse(oof_pred, y_vec_r, dom_names_all, s_vec_r)
            ridge_summary = {
                "readout_type": "frozen_representation_oof_family_ridge_R",
                "n_outer_family_folds": n_outer,
                "n_domains": len(valid_doms),
                "n_family_groups": r_boot["n_groups"],
                "n_variants": int(y_vec_r.size),
                "domain_mean_spearman": _safe_mean(list(r_rho_by_dom.values())),
                "group_mean_spearman": r_boot["group_mean"],
                "group_spearman_ci95": r_boot["ci95"],
                "transfer_mse": trans_mse,
                "transfer_r2": _safe_r2(y_vec_r, oof_pred),
                "calibrated_mse": cal_mse,
            }

        out_dm = {
            "endpoint": "Beltran & Lehner 2025 Human Domainome 1.0 cellular abundance (aPCA normalized_fitness)",
            "zero_shot_likelihood_ranking": zs_summary,
            "frozen_representation_cross_family_ridge": ridge_summary,
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
    return broadcast_object_from_rank0(out_dm, is_distributed=ctx.is_distributed)


@torch.no_grad()
def evaluate_full_217_proteingym(
    model: ArchitectureTransformer,
    *,
    dms_ref_csv: Path | None,
    dms_dir: Path | None,
    bundle_pg: Mapping[str, Any] | None,
    device: torch.device,
    objective: str = "mlm_15",
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 128,
    max_assays: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate all 217 ProteinGym DMS substitution assays using centered context windows."""
    ctx = resolve_eval_dist_context(rank, world_size)
    t0 = time.perf_counter()
    eff_obj = "ar" if model.is_causal else str(objective)
    if dms_ref_csv is None or dms_dir is None or (not dms_ref_csv.is_file()) or (not dms_dir.is_dir()):
        if bundle_pg is not None:
            res = evaluate_proteingym_substitutions(
                model,
                bundle_pg,
                objective=eff_obj,
                milestone_only=False,
                batch_size=batch_size,
                precision="bf16" if dtype == torch.bfloat16 else "fp32",
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            return {"mode": "bundle_proteingym", **res, "wall_sec": round(time.perf_counter() - t0, 2)}
        return {"status": "unavailable"}

    ac_ctx = _autocast_ctx(device, dtype)
    max_win = int(model.max_seq_len)
    with dms_ref_csv.open("r", encoding="utf-8") as ref_fh:
        ref_rows = list(csv.DictReader(ref_fh))
    if max_assays > 0:
        ref_rows = ref_rows[: int(max_assays)]

    bundle_strata: dict[str, str] = {}
    if isinstance(bundle_pg, Mapping):
        for a_row in bundle_pg.get("assays", []):
            aid = str(a_row.get("assay_id") or a_row.get("DMS_id") or "")
            if aid and a_row.get("stratum"):
                bundle_strata[aid] = str(a_row["stratum"])

    costs: list[float] = []
    for row in ref_rows:
        fname = str(row["DMS_filename"]).strip()
        wt_seq = str(row["target_seq"]).strip().upper()
        csv_p = dms_dir / fname
        if not csv_p.is_file() or not wt_seq:
            costs.append(0.0)
        else:
            win_len = min(len(wt_seq), max_win)
            est_pos = min(len(wt_seq), max(16, int(csv_p.stat().st_size // 24)))
            costs.append(float(est_pos) * float(win_len * win_len))

    my_row_indices = lpt_partition_indices(costs, ctx.rank, ctx.world_size)
    local_assays: list[tuple[int, tuple[dict[str, Any], str, str, str, str, float]]] = []

    for row_idx in my_row_indices:
        row = ref_rows[row_idx]
        dms_id = str(row["DMS_id"]).strip()
        fname = str(row["DMS_filename"]).strip()
        wt_seq = str(row["target_seq"]).strip().upper()
        csv_p = dms_dir / fname
        if not csv_p.is_file() or not wt_seq or any(ch not in AA_TO_IDX for ch in wt_seq):
            continue

        parsed_muts: list[tuple[list[tuple[int, int, int]], float]] = []
        needed_positions: set[int] = set()
        seq_len = len(wt_seq)

        with csv_p.open("r", encoding="utf-8") as fh:
            for m_row in csv.DictReader(fh):
                m_str = str(m_row.get("mutant", "")).strip()
                sc_str = str(m_row.get("DMS_score", "")).strip()
                if not m_str or not sc_str:
                    continue
                try:
                    y_val = float(sc_str)
                except ValueError:
                    continue
                if not math.isfinite(y_val):
                    continue
                edits: list[tuple[int, int, int]] = []
                ok = True
                for part in m_str.split(":"):
                    part = part.strip()
                    if len(part) < 3:
                        ok = False
                        break
                    wt_ch, mut_ch = part[0].upper(), part[-1].upper()
                    try:
                        pos0 = int(part[1:-1]) - 1
                    except ValueError:
                        ok = False
                        break
                    if not (0 <= pos0 < seq_len) or wt_seq[pos0] != wt_ch or mut_ch not in AA_TO_IDX:
                        ok = False
                        break
                    edits.append((pos0, AA_TO_IDX[wt_ch], AA_TO_IDX[mut_ch]))
                if ok and edits:
                    for p0, _, _ in edits:
                        needed_positions.add(p0)
                    parsed_muts.append((edits, y_val))

        if len(parsed_muts) < 5 or not needed_positions:
            continue

        wt_enc = encode_aa_sequence(wt_seq)
        win_len = min(seq_len, max_win)

        if model.is_causal:
            prec = "bf16" if dtype == torch.bfloat16 else "fp32"
            preds = np.zeros(len(parsed_muts), dtype=np.float64)
            ys = np.empty(len(parsed_muts), dtype=np.float64)
            by_w_start: dict[int, list[tuple[int, list[tuple[int, int, int]]]]] = {}
            for idx_m, (edits, y_val) in enumerate(parsed_muts):
                ys[idx_m] = y_val
                if seq_len <= max_win:
                    by_w_start.setdefault(0, []).append((idx_m, edits))
                else:
                    p_min = min(p0 for p0, _, _ in edits)
                    p_max = max(p0 for p0, _, _ in edits)
                    if (p_max - p_min) < win_len:
                        center_p = (p_min + p_max) // 2
                        lo_w = max(0, p_max - win_len + 1)
                        hi_w = min(p_min, seq_len - win_len)
                        w_start = min(max(center_p - win_len // 2, lo_w), hi_w)
                        by_w_start.setdefault(w_start, []).append((idx_m, edits))
                    else:
                        for e_one in edits:
                            p0 = e_one[0]
                            w_start = min(max(0, p0 - max_win // 2), seq_len - max_win)
                            by_w_start.setdefault(w_start, []).append((idx_m, [e_one]))

            for w_start, group_items in sorted(by_w_start.items()):
                wt_win = wt_enc[w_start : w_start + win_len]
                batch_seqs = np.repeat(wt_win[None, :], 1 + len(group_items), axis=0)
                for k_i, (_idx_m, loc_edits) in enumerate(group_items):
                    for p0, _wt_i, mut_i in loc_edits:
                        batch_seqs[1 + k_i, p0 - w_start] = mut_i
                nlls = _score_ar_sequences_nll_sum(model, batch_seqs, batch_size=batch_size, precision=prec)
                wt_nll = float(nlls[0])
                for k_i, (idx_m, _loc_edits) in enumerate(group_items):
                    preds[idx_m] += wt_nll - float(nlls[1 + k_i])
        else:
            sorted_pos = sorted(needed_positions)
            pad_l = ((win_len + 15) // 16) * 16
            pos_logprobs: dict[int, np.ndarray] = {}
            for s0 in range(0, len(sorted_pos), max(1, int(batch_size))):
                p_chunk = sorted_pos[s0 : s0 + int(batch_size)]
                inp = torch.full((len(p_chunk), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                val = torch.zeros((len(p_chunk), pad_l), dtype=torch.bool, device=device)
                local_offsets: list[int] = []
                for r_i, p0 in enumerate(p_chunk):
                    w_start = 0 if seq_len <= max_win else min(max(0, p0 - max_win // 2), seq_len - max_win)
                    sub = wt_enc[w_start : w_start + win_len].copy()
                    loc_p = p0 - w_start
                    sub[loc_p] = MASK_TOKEN_ID
                    inp[r_i, :win_len] = torch.from_numpy(sub).to(device=device, dtype=torch.long)
                    val[r_i, :win_len] = True
                    local_offsets.append(loc_p)
                with ac_ctx:
                    logits = model(inp, val, right_padded=True)
                lp_np = F.log_softmax(logits.float()[..., :VOCAB_AA], dim=-1).cpu().numpy()
                for r_i, p0 in enumerate(p_chunk):
                    pos_logprobs[p0] = lp_np[r_i, local_offsets[r_i]]

            preds = np.empty(len(parsed_muts), dtype=np.float64)
            ys = np.empty(len(parsed_muts), dtype=np.float64)
            for idx_m, (edits, y_val) in enumerate(parsed_muts):
                s_sum = 0.0
                for p0, wt_i, mut_i in edits:
                    lp = pos_logprobs[p0]
                    s_sum += float(lp[mut_i] - lp[wt_i])
                preds[idx_m] = s_sum
                ys[idx_m] = y_val

        rho = _safe_spearman(preds, ys)
        u_id = str(row.get("UniProt_ID") or dms_id).strip()
        c_type = str(row.get("coarse_selection_type") or "Other").strip()
        neff_cat = str(row.get("MSA_Neff_L_category") or "Unknown").strip()
        l_strat = bundle_strata.get(dms_id, "shielded_lt30_or_lt50")
        assay_rec = {
            "DMS_id": dms_id,
            "UniProt_ID": u_id,
            "seq_len": seq_len,
            "n_mutants_scored": len(parsed_muts),
            "coarse_selection_type": c_type,
            "MSA_Neff_L_category": neff_cat,
            "spearman": rho,
        }
        local_assays.append((int(row_idx), (assay_rec, u_id, c_type, neff_cat, l_strat, rho)))

    merged_assays = gather_indexed_objects(local_assays, is_distributed=ctx.is_distributed)
    out_pg: dict[str, Any] | None = None
    if ctx.is_rank0:
        assay_results: list[dict[str, Any]] = []
        by_uniprot: dict[str, list[float]] = {}
        by_coarse_type: dict[str, list[float]] = {}
        by_msa_depth: dict[str, list[float]] = {}
        by_leakage_stratum: dict[str, list[float]] = {}
        for _row_idx, (assay_rec, u_id, c_type, neff_cat, l_strat, rho) in merged_assays:
            by_uniprot.setdefault(u_id, []).append(rho)
            by_coarse_type.setdefault(c_type, []).append(rho)
            by_msa_depth.setdefault(neff_cat, []).append(rho)
            by_leakage_stratum.setdefault(l_strat, []).append(rho)
            assay_results.append(assay_rec)

        cluster_boot = _group_bootstrap_ci(by_uniprot, n_bootstrap=2000)
        out_pg = {
            "mode": "full_217_proteingym_centered_512",
            "n_assays_scored": len(assay_results),
            "n_uniprot_clusters": cluster_boot["n_groups"],
            "assay_mean_spearman": _safe_mean([a["spearman"] for a in assay_results]),
            "cluster_mean_spearman": cluster_boot["group_mean"],
            "cluster_spearman_ci95": cluster_boot["ci95"],
            "by_coarse_selection_type": {
                k: {"n_assays": len(v), "mean_spearman": _safe_mean(v)}
                for k, v in sorted(by_coarse_type.items())
            },
            "by_msa_neff_category": {
                k: {"n_assays": len(v), "mean_spearman": _safe_mean(v)}
                for k, v in sorted(by_msa_depth.items())
            },
            "by_leakage_stratum": {
                k: {"n_assays": len(v), "mean_spearman": _safe_mean(v)}
                for k, v in sorted(by_leakage_stratum.items())
            },
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
    return broadcast_object_from_rank0(out_pg, is_distributed=ctx.is_distributed)


__all__ = [
    "BENCHMARKS_NOT_RUN",
    "B_EXT_KEYS",
    "HOMOLOG",
    "MilestoneCheckpoint",
    "PRESETS",
    "PURE_SEQUENCE",
    "PanModalSequenceAdapter",
    "FLAGSHIP_CHECKPOINT_SCHEMA",
    "STAGE_ORDER",
    "STAGE_RECEIPT_SCHEMA",
    "STRUCTURE_3D",
    "SUMMARY_FILENAME",
    "SUMMARY_SCHEMA",
    "StagePlan",
    "TIER_KEY_MAP",
    "build_tier_homolog_bank",
    "evaluate_domainome_pillar",
    "evaluate_full_217_proteingym",
    "evaluate_megascale_cross_family_ridge",
    "json_safe",
    "load_complete_receipt",
    "load_domainome_domains",
    "load_milestone_model",
    "parse_milestone_checkpoint",
    "resolve_stages",
    "run_stage_plans",
    "run_tiers_stage",
    "summarize_tier_record",
    "tier_in_loop_deltas",
    "verified_file_sha256",
]
