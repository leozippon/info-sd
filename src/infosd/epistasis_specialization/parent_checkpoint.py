"""Reconstruction of the parent model a specialization continuation forks from.

A continuation is configured by one thing only: the path of the checkpoint the flagship wrote. `load_parent_model`
delegates to `panmodal_arena.milestone_eval.load_milestone_model`, which verifies the file digest, reads
`flagship_config.model_spec` and loads the weights strictly, so no spec is rebuilt and no size is re-solved here.
`read_parent_checkpoint` answers the same questions (spec, identity, realized tokens) without materializing the
weights, for the entry point that has to build its run contract before it builds a model.

A checkpoint that is not a flagship checkpoint, or that carries no realized token count, is rejected: the
continuation's length is a fraction of the parent's realized tokens, which cannot be defaulted.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch

from ..distributed_eval import EvalDistContext, resolve_eval_dist_context
from ..panmodal_arena.milestone_eval import (
    FLAGSHIP_CHECKPOINT_SCHEMA,
    MilestoneCheckpoint,
    load_milestone_model,
    parse_milestone_checkpoint,
    verified_file_sha256,
)
from ..panmodal_arena.models import PanModalArenaModel

PARENT_CHECKPOINT_KIND: str = "flagship"


def _existing_checkpoint_path(ckpt_path: Path | str) -> Path:
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Parent checkpoint not found at {path}")
    return path


def _assert_continuable(meta: MilestoneCheckpoint) -> MilestoneCheckpoint:
    """Reject a parent a continuation cannot be defined against, naming what the checkpoint must carry."""
    if meta.kind != PARENT_CHECKPOINT_KIND:
        raise ValueError(
            f"{meta.name}: a specialization continuation needs a flagship checkpoint "
            f"(schema {FLAGSHIP_CHECKPOINT_SCHEMA!r}, with `flagship_config.model_spec` and "
            f"`realized_tokens_seen`), got checkpoint kind {meta.kind!r}"
        )
    if meta.realized_tokens_seen is None or int(meta.realized_tokens_seen) <= 0:
        raise ValueError(
            f"{meta.name}: `realized_tokens_seen` is {meta.realized_tokens_seen!r}; the fork point of a "
            "continuation is expressed in the parent's realized non-pad tokens and has no default"
        )
    return meta


def read_parent_checkpoint(ckpt_path: Path | str) -> MilestoneCheckpoint:
    """Parent identity, model spec and realized token count, read without building the model."""
    path = _existing_checkpoint_path(ckpt_path)
    digest = verified_file_sha256(path)
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"{path.name} does not hold a checkpoint mapping")
    meta = parse_milestone_checkpoint(payload, name=path.name, sha256=digest)
    del payload
    return _assert_continuable(meta)


def load_parent_model(
    ckpt_path: Path | str,
    *,
    device: torch.device | str | None = None,
    ctx: EvalDistContext | None = None,
) -> tuple[PanModalArenaModel, MilestoneCheckpoint]:
    """Rebuild the parent model from `ckpt_path` alone and hand it back ready to keep training.

    `load_milestone_model` returns an evaluation-mode model with gradients disabled; a continuation needs the
    opposite, so train mode and gradients are restored here.
    """
    path = _existing_checkpoint_path(ckpt_path)
    eff_ctx = ctx if ctx is not None else resolve_eval_dist_context()
    model, meta = load_milestone_model(
        path,
        ctx=eff_ctx,
        device=torch.device(device) if device is not None else torch.device("cpu"),
    )
    _assert_continuable(meta)
    model.requires_grad_(True)
    model.train()
    return model, meta


def parent_fork_provenance(meta: MilestoneCheckpoint) -> dict[str, object]:
    """Receipt block naming the parent and the fork point the continuation started from."""
    return {
        "parent_checkpoint_name": meta.name,
        "parent_checkpoint_sha256": meta.sha256,
        "parent_run_id": meta.run_id,
        "parent_track": meta.track,
        "parent_global_step": int(meta.global_step),
        "parent_realized_tokens_seen": int(meta.realized_tokens_seen or 0),
        "parent_training_git_commit": meta.training_git_commit,
        "parent_training_config_sha256": meta.training_config_sha256,
    }


__all__ = [
    "PARENT_CHECKPOINT_KIND",
    "load_parent_model",
    "parent_fork_provenance",
    "read_parent_checkpoint",
]
