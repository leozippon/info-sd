"""Helper that writes a flagship-schema parent checkpoint, as the flagship trainer seals it."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.panmodal_arena.milestone_eval import FLAGSHIP_CHECKPOINT_SCHEMA  # noqa: E402
from src.infosd.panmodal_arena.models import PanModalArenaModel  # noqa: E402
from src.infosd.panmodal_arena.spec import ArenaModelSpec  # noqa: E402
from src.infosd.supply_demand.corpus import sha256_file  # noqa: E402


def write_flagship_parent_checkpoint(
    path: Path,
    model_spec: ArenaModelSpec,
    *,
    realized_tokens_seen: int,
    run_id: str = "flagship_parent",
    track: str = "track_a_zero_leakage",
    global_step: int = 32,
    seed: int = 20261208,
    write_sidecar: bool = True,
    drop_keys: tuple[str, ...] = (),
) -> tuple[PanModalArenaModel, str]:
    """Seal a parent checkpoint for `model_spec` and return the source model and the file digest."""
    torch.manual_seed(int(seed))
    model = PanModalArenaModel(model_spec)
    payload: dict[str, Any] = {
        "schema": FLAGSHIP_CHECKPOINT_SCHEMA,
        "checkpoint_kind": "wsd_bifurcation_fork",
        "run_id": run_id,
        "track": track,
        "config_sha256": "0" * 64,
        "provenance": {"git_commit": "a" * 40, "config_sha256": "0" * 64},
        "flagship_config": {"model_spec": model_spec.to_dict(), "seed": int(seed), "eval_arm_id": "M2000"},
        "global_step": int(global_step),
        "realized_tokens_seen": int(realized_tokens_seen),
        "model_state_dict": model.state_dict(),
        "milestones": [],
    }
    for key in drop_keys:
        payload.pop(key, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    digest = sha256_file(path)
    if write_sidecar:
        path.with_name(f"{path.name}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return model, digest


__all__ = ["write_flagship_parent_checkpoint"]
