"""Milestone evaluation harness for `PanModalArenaModel` checkpoints: stage receipts, checkpoint loading, adapter.

One milestone checkpoint (a Stage-3 flagship `ckpt_tok_*.pt` or a Step-2 arena `<run_id>.ckpt.pt`) is evaluated in
independent stages. Each stage writes `<output_dir>/<stage>.json` (+ `.sha256`) once it completes on every rank, and a
rerun skips a stage whose verified receipt matches the checkpoint digest and the stage configuration digest.
`milestone_summary.json` lists every stage as `complete`, `failed`, `pending` or `not_requested`; a stage that raised
on any rank never gets a receipt, so no partial number is ever presented as complete.

`PanModalSequenceAdapter` exposes the pure-sequence (`B_ext = 0`) interface the sequence-model evaluators of
`scripts/pure_sequence_flagship/` and `src/infosd/architectures/evaluation.py` call, so those evaluators run unchanged.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
import traceback
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from ..architectures.backbone import ArchitectureTransformer
from ..architectures.spec import INPUT_VOCAB_SIZE
from ..core.io import assert_no_forbidden_infra_strings
from ..distributed_eval import EvalDistContext, broadcast_object_from_rank0
from ..provenance import canonical_config_snapshot_and_sha256
from ..supply_demand.corpus import Stage2Bundle, sha256_file
from .evaluation import FamilyHomologBank, evaluate_natural_panmodal_milestone
from .models import ArenaForwardOutput, PanModalArenaModel
from .spec import ARENA_CHECKPOINT_SCHEMA, ArenaModelSpec

STAGE3_FLAGSHIP_CHECKPOINT_SCHEMA: str = "panmodal_stage3_flagship_checkpoint"  # mirrors flagship.py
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
    "pfmbench_core",
)
PRESETS: dict[str, tuple[str, ...]] = {"standard": STAGE_ORDER[:5], "key": STAGE_ORDER}

# Conditioning-track labels attached to every reported number.
PURE_SEQUENCE: str = "pure_sequence_b_ext_0"
STRUCTURE_3D: str = "structure_3d_conditioned"
HOMOLOG: str = "homolog_conditioned"

# In-loop keys (`evaluate_natural_panmodal_milestone`) -> canonical InfoSD receipt keys of the `tiers` stage.
TIER_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("L_T", "H_train"),
    ("L_H", "H_unseen_homolog"),
    ("L_F", "H_unseen_fold"),
    ("H_f_cal", "H_unseen_fold_cal"),
    ("H_h_at_T_f", "H_unseen_homolog_at_T_uf"),
    ("T_opt_f", "optimal_temperature"),
    ("Delta_cal", "Delta_cal"),
    ("delta_h_shared", "delta_h_univ"),
    ("delta_h_shared_cal", "delta_h_univ_cal"),
    ("delta_h_family", "delta_h_spec"),
    ("delta_h_family_cal", "delta_h_spec_cal"),
    ("delta_h_individual", "delta_h_res"),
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
    kind: str  # "stage3_flagship" | "arena_run"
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
    if schema == STAGE3_FLAGSHIP_CHECKPOINT_SCHEMA:
        cfg = payload["flagship_config"]
        spec = ArenaModelSpec.from_dict(cfg["model_spec"])
        kind, track = "stage3_flagship", str(payload["track"])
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


def write_json_with_sha256(path: Path, payload: Mapping[str, Any]) -> str:
    """Atomically write `payload` exactly as given (canonical keys, no legacy aliases) plus a `.sha256` sidecar.

    `supply_demand.corpus.atomic_write_json_with_sha256` re-adds legacy alias keys, which new emitters must not do.
    """
    assert_no_forbidden_infra_strings(payload, label=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    digest = sha256_file(path)
    path.with_name(f"{path.name}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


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


def build_tier_homolog_bank(bundle: Stage2Bundle, arm_id: str, spec: ArenaModelSpec) -> FamilyHomologBank | None:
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
                "zero-shot ddG, 75/25 burial ridge by tap, contact-head AUROC/P@L, flow); kept to cross-check the "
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
    bundle = Stage2Bundle(bundle_dir)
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


__all__ = [
    "B_EXT_KEYS",
    "HOMOLOG",
    "MilestoneCheckpoint",
    "PRESETS",
    "PURE_SEQUENCE",
    "PanModalSequenceAdapter",
    "STAGE3_FLAGSHIP_CHECKPOINT_SCHEMA",
    "STAGE_ORDER",
    "STAGE_RECEIPT_SCHEMA",
    "STRUCTURE_3D",
    "SUMMARY_FILENAME",
    "SUMMARY_SCHEMA",
    "StagePlan",
    "TIER_KEY_MAP",
    "build_tier_homolog_bank",
    "json_safe",
    "load_complete_receipt",
    "load_milestone_model",
    "parse_milestone_checkpoint",
    "resolve_stages",
    "run_stage_plans",
    "run_tiers_stage",
    "summarize_tier_record",
    "tier_in_loop_deltas",
    "verified_file_sha256",
    "write_json_with_sha256",
]
