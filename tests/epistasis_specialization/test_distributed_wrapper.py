"""The continuation's DDP settings must not drift from the flagship trainer's."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import ModuleType

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.infosd.epistasis_specialization.trainer as specialization_trainer  # noqa: E402
import src.infosd.panmodal_arena.flagship as flagship_trainer  # noqa: E402
from src.infosd.supply_demand.training import DistributedContext  # noqa: E402

SETTING: str = "gradient_as_bucket_view"


def _ddp_settings(module: ModuleType) -> list[object]:
    """Every value `module` passes as `gradient_as_bucket_view` in a dict literal, resolved through its globals."""
    tree = ast.parse(Path(str(module.__file__)).read_text(encoding="utf-8"))
    found: list[object] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == SETTING:
                if isinstance(value, ast.Name):
                    found.append(getattr(module, value.id))
                else:
                    found.append(ast.literal_eval(value))
    return found


def test_continuation_sets_bucket_view_gradients_exactly_as_the_flagship() -> None:
    """One setting on each side, and the same one; a flagship that stopped passing it fails this test."""
    flagship_settings = _ddp_settings(flagship_trainer)
    assert flagship_settings == [True], f"flagship {SETTING} settings: {flagship_settings}"
    assert _ddp_settings(specialization_trainer) == flagship_settings
    assert specialization_trainer.DDP_GRADIENT_AS_BUCKET_VIEW is True


def test_wrapper_kwargs_carry_the_setting_for_cpu_and_cuda_contexts() -> None:
    """The settings the wrapper is actually built with, on the two device kinds a replica runs on."""
    cpu_ctx = DistributedContext(
        rank=0, world_size=2, local_rank=0, device=torch.device("cpu"), is_distributed=True
    )
    cuda_ctx = DistributedContext(
        rank=1, world_size=2, local_rank=1, device=torch.device("cuda", 1), is_distributed=True
    )
    cpu_kwargs = specialization_trainer.build_ddp_kwargs(cpu_ctx)
    cuda_kwargs = specialization_trainer.build_ddp_kwargs(cuda_ctx)
    assert cpu_kwargs == {"find_unused_parameters": False, SETTING: True}
    assert cuda_kwargs[SETTING] is True
    assert cuda_kwargs["device_ids"] == [1] and cuda_kwargs["output_device"] == 1
