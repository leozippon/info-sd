"""DDP + Intra-Node NVSwitch ZeRO-1 Muon/AdamW Trainer & Multi-Pool Executor for Section 3.4."""
from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..architectures.evaluation import (
    SyntheticPoolSlice,
    evaluate_natural_pool,
    evaluate_pure_random_capacity,
    evaluate_synthetic_pool,
    load_synthetic_pool_slice,
)
from ..architectures.training import (
    ARCH_RUN_RECEIPT_SCHEMA,
    is_excluded_from_muon_arch,
)
from ..memory_capacity.data import generate_iid_aa_dataset
from ..memory_capacity.optimizers import (
    DEFAULT_MUON_MOMENTUM,
    DEFAULT_MUON_NS_STEPS,
    MuonWithAdamW,
    set_optimizer_lr,
)
from ..provenance import (
    collect_runtime_provenance,
    extract_recorded_config_sha256,
    verify_run_id_config_integrity,
)
from ..supply_demand.corpus import Stage2Bundle, atomic_write_json_with_sha256, sha256_file
from ..supply_demand.objectives import (
    PackedSequenceStore,
    compute_objective_loss,
    prepare_objective_batch,
)
from ..supply_demand.training import (
    PREEMPT_EXIT_CODE,
    ActiveLease,
    DistributedContext,
    SharedLeaseManager,
    atomic_torch_save,
    compute_lr,
    compute_peak_lr,
    compute_warmup_steps,
    setup_distributed,
)
from .model import (
    NextGenTrainingWrapper,
    PureSeqNextGenModel,
    TrainingOnlyAuxGeomHead,
    count_architecture_parameters,
)
from .spec import (
    INPUT_VOCAB_SIZE,
    LN2,
    NextGenRunSpec,
    VOCAB_AA,
    compute_active_compute_equivalent_params,
    objective_display_name,
)
from ..core.io import assert_no_forbidden_infra_strings
from ..core.notation import load_infosd_json

NEXTGEN_RUN_RECEIPT_SCHEMA: str = "s3_4_nextgen_run_receipt"
NEXTGEN_CKPT_SCHEMA: str = "s3_4_nextgen_ckpt"

logger = logging.getLogger(__name__)


def is_nextgen_run_completed(
    runs_dir: Path,
    run_id: str,
    *,
    expected_config_sha256: str | None = None,
) -> bool:
    """Verify completed S3.4 run receipt JSON, its .sha256 sidecar, and optional `config_sha256`."""
    json_path = runs_dir / f"{run_id}.json"
    sha_path = json_path.with_name(json_path.name + ".sha256")
    if not (json_path.is_file() and sha_path.is_file()):
        return False
    parts = sha_path.read_text(encoding="utf-8").strip().split()
    if not parts or parts[0] != sha256_file(json_path):
        return False
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(doc, dict):
        return False
    if expected_config_sha256 is not None:
        rec_sha = extract_recorded_config_sha256(doc)
        if rec_sha is not None and rec_sha != expected_config_sha256:
            raise RuntimeError(
                f"run_id collision detected for {run_id!r}: existing receipt {json_path} records "
                f"config_sha256={rec_sha} != current config_sha256={expected_config_sha256}."
            )
    return (
        doc.get("schema") in (NEXTGEN_RUN_RECEIPT_SCHEMA, ARCH_RUN_RECEIPT_SCHEMA)
        and doc.get("status") == "complete"
    )


_BLOCK_IDX_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


def _is_shared_loop_core_param(name: str, core_layer_range: tuple[int, int], k_loop: int) -> bool:
    if int(k_loop) <= 1:
        return False
    m = _BLOCK_IDX_RE.search(name)
    if m is None:
        return False
    idx = int(m.group(1))
    return int(core_layer_range[0]) <= idx < int(core_layer_range[1])


def build_nextgen_optimizer(
    named_params: list[tuple[str, nn.Parameter]],
    *,
    optimizer_name: str,
    peak_lr: float,
    weight_decay: float,
    engram_weight_decay: float,
    attnres_weight_decay: float,
    device: torch.device,
    muon_lr: float,
    muon_lr_scale: float | None,
    d_model: int,
    k_loop: int,
    core_layer_range: tuple[int, int],
    scale_muon_by_width_and_loop: bool,
) -> tuple[torch.optim.Optimizer, dict[str, Any]]:
    """Build S3.4 heterogeneous `Muon + AdamW` optimizer with width/loop-scaled Muon & AttnRes decay."""
    opt_key = str(optimizer_name).strip().lower()
    width_factor = (
        min(1.0, math.sqrt(512.0 / float(max(1, int(d_model)))))
        if scale_muon_by_width_and_loop
        else 1.0
    )
    eff_muon_lr = (
        float(peak_lr) * float(muon_lr_scale)
        if muon_lr_scale is not None
        else float(muon_lr) * width_factor
    )
    loop_factor = (
        (1.0 / math.sqrt(float(k_loop)))
        if (scale_muon_by_width_and_loop and int(k_loop) > 1)
        else 1.0
    )
    eff_muon_core_lr = eff_muon_lr * loop_factor

    muon_stem_params: list[nn.Parameter] = []
    muon_core_params: list[nn.Parameter] = []
    engram_params: list[nn.Parameter] = []
    attnres_params: list[nn.Parameter] = []
    adamw_decay_params: list[nn.Parameter] = []
    adamw_no_decay_params: list[nn.Parameter] = []

    for name, p in named_params:
        if not p.requires_grad:
            continue
        lname = name.lower()
        if "engram_embed" in lname:
            engram_params.append(p)
        elif "attnres_" in lname:
            attnres_params.append(p)
        elif opt_key == "muon" and not is_excluded_from_muon_arch(name, p) and "aux_head" not in lname:
            if _is_shared_loop_core_param(name, core_layer_range, k_loop):
                muon_core_params.append(p)
            else:
                muon_stem_params.append(p)
        elif p.ndim >= 2 and not any(
            tok in lname for tok in ("mhc_", "loop_step", "loop_gate", "w_router", "router", "attnres_")
        ):
            adamw_decay_params.append(p)
        else:
            adamw_no_decay_params.append(p)

    meta = {
        "eff_muon_lr": round(eff_muon_lr, 7),
        "eff_muon_core_lr": round(eff_muon_core_lr, 7),
        "attnres_weight_decay": float(attnres_weight_decay),
    }

    if opt_key == "adamw":
        groups: list[dict[str, Any]] = []
        if adamw_decay_params:
            groups.append(
                {"params": adamw_decay_params, "weight_decay": float(weight_decay), "peak_lr": float(peak_lr)}
            )
        if engram_params:
            groups.append(
                {"params": engram_params, "weight_decay": float(engram_weight_decay), "peak_lr": float(peak_lr)}
            )
        if attnres_params:
            groups.append(
                {"params": attnres_params, "weight_decay": float(attnres_weight_decay), "peak_lr": float(peak_lr)}
            )
        if adamw_no_decay_params:
            groups.append(
                {"params": adamw_no_decay_params, "weight_decay": 0.0, "peak_lr": float(peak_lr)}
            )
        return (
            torch.optim.AdamW(
                groups,
                lr=float(peak_lr),
                betas=(0.9, 0.95),
                eps=1e-8,
                fused=(device.type == "cuda"),
            ),
            meta,
        )

    groups = []
    if muon_stem_params:
        groups.append(
            {
                "params": muon_stem_params,
                "use_muon": True,
                "lr": eff_muon_lr,
                "peak_lr": eff_muon_lr,
                "momentum": DEFAULT_MUON_MOMENTUM,
                "nesterov": True,
                "ns_steps": DEFAULT_MUON_NS_STEPS,
                "weight_decay": float(weight_decay),
            }
        )
    if muon_core_params:
        groups.append(
            {
                "params": muon_core_params,
                "use_muon": True,
                "lr": eff_muon_core_lr,
                "peak_lr": eff_muon_core_lr,
                "momentum": DEFAULT_MUON_MOMENTUM,
                "nesterov": True,
                "ns_steps": DEFAULT_MUON_NS_STEPS,
                "weight_decay": float(weight_decay),
            }
        )
    if engram_params:
        groups.append(
            {
                "params": engram_params,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": float(engram_weight_decay),
            }
        )
    if attnres_params:
        groups.append(
            {
                "params": attnres_params,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": float(attnres_weight_decay),
            }
        )
    if adamw_decay_params:
        groups.append(
            {
                "params": adamw_decay_params,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": float(weight_decay),
            }
        )
    if adamw_no_decay_params:
        groups.append(
            {
                "params": adamw_no_decay_params,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": 0.0,
            }
        )
    opt = MuonWithAdamW(
        groups,
        lr=float(peak_lr),
        muon_lr=eff_muon_lr,
        weight_decay=float(weight_decay),
    )
    return opt, meta


class IntraNodeShardedOptimizer:
    """Intra-node NVSwitch ZeRO-1 wrapper over heterogeneous `MuonWithAdamW` (+ optional BF16 weights).

    Why intra-node sharding (`shard_size = local_world_size`, up to 8 GPUs on NVSwitch):
      1. `DDP` already all-reduces gradients globally across all `64` GPUs (`8` hosts x `8` GPUs), so
         every node's local rank `l in 0..7` receives identical reduced gradients.
      2. Partitioning optimizer states (`Muon` momentum + `AdamW` moments + `FP32` master weights when
         `bf16` model weights are enabled for `>= 600M` models) across the `8` intra-node GPUs cuts
         static optimizer + master-weight VRAM by `8x` (`~4.1 GB/GPU` at `3.1B` total params!) and
         accelerates 5-step Newton-Schulz orthogonalization by `8x`, while keeping post-step parameter
         broadcasts 100% inside each node's `600 GB/s` NVSwitch (`0` cross-node IB bytes!).
    """

    def __init__(
        self,
        named_params: list[tuple[str, nn.Parameter]],
        *,
        optimizer_name: str,
        peak_lr: float,
        weight_decay: float,
        engram_weight_decay: float,
        attnres_weight_decay: float = 0.0,
        device: torch.device,
        muon_lr: float,
        muon_lr_scale: float | None,
        d_model: int = 512,
        k_loop: int = 1,
        core_layer_range: tuple[int, int] = (0, 0),
        scale_muon_by_width_and_loop: bool = False,
        ctx: DistributedContext,
        enable_sharding: bool = True,
    ) -> None:
        self.ctx = ctx
        self.device = device
        self.peak_lr = float(peak_lr)

        # Build intra-node process group when distributed across >= 2 GPUs
        self.shard_group: Any = None
        self.inter_node_peer_group: Any = None
        self.inter_node_src_rank: int = ctx.rank
        self.shard_size: int = 1
        self.shard_rank: int = 0
        self.group_global_ranks: list[int] = [ctx.rank]

        if enable_sharding and ctx.is_distributed and ctx.world_size > 1:
            import os

            lws_env = int(os.environ.get("LOCAL_WORLD_SIZE", str(min(8, ctx.world_size))))
            local_ws = max(1, min(ctx.world_size, lws_env))
            if ctx.world_size % local_ws == 0 and local_ws > 1:
                n_nodes = ctx.world_size // local_ws
                my_node = ctx.rank // local_ws
                for node_i in range(n_nodes):
                    ranks_i = list(range(node_i * local_ws, (node_i + 1) * local_ws))
                    grp = dist.new_group(ranks=ranks_i)
                    if node_i == my_node:
                        self.shard_group = grp
                        self.group_global_ranks = ranks_i
                self.shard_size = local_ws
                self.shard_rank = ctx.rank % local_ws
                if n_nodes > 1:
                    for s_i in range(local_ws):
                        peer_ranks = [node_i * local_ws + s_i for node_i in range(n_nodes)]
                        p_grp = dist.new_group(ranks=peer_ranks)
                        if s_i == self.shard_rank:
                            self.inter_node_peer_group = p_grp
                            self.inter_node_src_rank = s_i

        # Greedy load-balanced parameter assignment across `shard_size` buckets by numel()
        trainable = [(n, p) for n, p in named_params if p.requires_grad]
        bucket_loads = [0 for _ in range(self.shard_size)]
        self.param_owners: list[int] = []
        order = sorted(range(len(trainable)), key=lambda i: trainable[i][1].numel(), reverse=True)
        owner_by_idx = [0 for _ in range(len(trainable))]
        for idx in order:
            best_r = min(range(self.shard_size), key=lambda r: (bucket_loads[r], r))
            owner_by_idx[idx] = best_r
            bucket_loads[best_r] += int(trainable[idx][1].numel())
        self.param_owners = owner_by_idx
        self.trainable = trainable

        # For owned parameters that live in bf16 on GPU, allocate FP32 master copies for exact updates
        self.owned_indices: list[int] = [
            i for i, r in enumerate(self.param_owners) if r == self.shard_rank
        ]
        self.master_map: dict[int, nn.Parameter] = {}
        local_named: list[tuple[str, nn.Parameter]] = []

        for idx in self.owned_indices:
            orig_name, orig_p = self.trainable[idx]
            if orig_p.dtype != torch.float32:
                master_p = nn.Parameter(orig_p.detach().float().clone())
                self.master_map[idx] = master_p
                local_named.append((orig_name, master_p))
            else:
                local_named.append((orig_name, orig_p))

        # Build global split summary across ALL trainable parameters (for receipt reporting)
        global_split: dict[str, Any] = {
            "n_params_muon": 0,
            "n_params_muon_shared_core": 0,
            "n_params_adamw_engram": 0,
            "n_params_adamw_attnres": 0,
            "n_params_adamw_decay": 0,
            "n_params_adamw_no_decay": 0,
        }
        for name, p in self.trainable:
            lname = name.lower()
            if "engram_embed" in lname:
                global_split["n_params_adamw_engram"] += int(p.numel())
            elif "attnres_" in lname:
                global_split["n_params_adamw_attnres"] += int(p.numel())
            elif optimizer_name == "muon" and not is_excluded_from_muon_arch(name, p) and "aux_head" not in lname:
                global_split["n_params_muon"] += int(p.numel())
                if _is_shared_loop_core_param(name, core_layer_range, k_loop):
                    global_split["n_params_muon_shared_core"] += int(p.numel())
            elif p.ndim >= 2 and not any(
                tok in lname for tok in ("mhc_", "loop_step", "loop_gate", "w_router", "router", "attnres_")
            ):
                global_split["n_params_adamw_decay"] += int(p.numel())
            else:
                global_split["n_params_adamw_no_decay"] += int(p.numel())
        self.local_owned_numel = int(bucket_loads[self.shard_rank])

        self._local_holder = _FlatNamedParamHolder(local_named)
        if local_named:
            self.inner_opt: torch.optim.Optimizer | None
            self.inner_opt, opt_meta = build_nextgen_optimizer(
                local_named,
                optimizer_name=optimizer_name,
                peak_lr=peak_lr,
                weight_decay=weight_decay,
                engram_weight_decay=engram_weight_decay,
                attnres_weight_decay=attnres_weight_decay,
                device=device,
                muon_lr=muon_lr,
                muon_lr_scale=muon_lr_scale,
                d_model=d_model,
                k_loop=k_loop,
                core_layer_range=core_layer_range,
                scale_muon_by_width_and_loop=scale_muon_by_width_and_loop,
            )
            global_split.update(opt_meta)
        else:
            self.inner_opt = None
        self.split_summary = global_split

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.inner_opt.param_groups if self.inner_opt is not None else []

    def set_lr(self, cur_lr: float) -> None:
        if self.inner_opt is not None:
            set_optimizer_lr(self.inner_opt, cur_lr, peak_lr=self.peak_lr)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.trainable:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        if self.inner_opt is not None:
            self.inner_opt.zero_grad(set_to_none=set_to_none)

    def clip_and_step(self, max_norm: float = 1.0) -> float:
        """Compute exact global L2 grad norm across all parameters, clip, step owned shard, & broadcast."""
        # Compute exact global norm across ALL model parameters (identical on all DDP ranks)
        sq_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        for _, p in self.trainable:
            if p.grad is not None:
                g_f = p.grad.detach().float()
                sq_sum = sq_sum + (g_f * g_f).sum()
        total_norm = torch.sqrt(sq_sum.clamp(min=0.0))
        clip_coef = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)

        # Copy clipped gradients to master FP32 params (or scale FP32 grads in-place) for owned shard
        for idx in self.owned_indices:
            _, orig_p = self.trainable[idx]
            if orig_p.grad is None:
                continue
            if idx in self.master_map:
                master_p = self.master_map[idx]
                master_p.grad = orig_p.grad.detach().float() * clip_coef
            else:
                if float(clip_coef.item()) < 1.0:
                    orig_p.grad.mul_(clip_coef.to(dtype=orig_p.grad.dtype))

        if self.inner_opt is not None:
            self.inner_opt.step()

        # Copy updated FP32 master params back into BF16 model weights on owner rank
        with torch.no_grad():
            for idx, master_p in self.master_map.items():
                _, orig_p = self.trainable[idx]
                orig_p.copy_(master_p.to(dtype=orig_p.dtype))

            # Coalesced broadcast of updated parameters across intra-node NVSwitch shard group
            if self.shard_size > 1 and self.shard_group is not None:
                by_owner_dtype: dict[tuple[int, torch.dtype], list[torch.Tensor]] = {}
                for idx, (_, orig_p) in enumerate(self.trainable):
                    key = (self.param_owners[idx], orig_p.data.dtype)
                    by_owner_dtype.setdefault(key, []).append(orig_p.data)
                for (owner_r, _), t_list in sorted(by_owner_dtype.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
                    src_global = self.group_global_ranks[owner_r]
                    if len(t_list) == 1:
                        dist.broadcast(t_list[0], src=src_global, group=self.shard_group)
                    else:
                        flat = torch._utils._flatten_dense_tensors(t_list)
                        dist.broadcast(flat, src=src_global, group=self.shard_group)
                        for dst_t, unflat_t in zip(
                            t_list, torch._utils._unflatten_dense_tensors(flat, t_list)
                        ):
                            dst_t.copy_(unflat_t)

        return float(total_norm.detach().item())

    def local_state_dict(self) -> dict[str, Any]:
        return {
            "shard_size": self.shard_size,
            "shard_rank": self.shard_rank,
            "inner_opt": self.inner_opt.state_dict() if self.inner_opt is not None else None,
            "master_params": {
                str(idx): mp.detach().cpu() for idx, mp in self.master_map.items()
            },
        }

    def load_local_state_dict(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        if (
            int(state.get("shard_size", -1)) == self.shard_size
            and int(state.get("shard_rank", -1)) == self.shard_rank
        ):
            if self.inner_opt is not None and state.get("inner_opt") is not None:
                self.inner_opt.load_state_dict(state["inner_opt"])
            mp_dict = state.get("master_params") or {}
            with torch.no_grad():
                for k_str, tensor_cpu in mp_dict.items():
                    idx = int(k_str)
                    if idx in self.master_map:
                        self.master_map[idx].copy_(tensor_cpu.to(device=self.device, dtype=torch.float32))
        elif self.shard_size == 1 and self.inner_opt is not None and "state" in state and "param_groups" in state:
            # Seamless fallback when resuming an unsharded ARCH_CHECKPOINT_SCHEMA optimizer dict on 1 rank
            try:
                self.inner_opt.load_state_dict(state)
            except Exception:
                logger.warning("Skipped incompatible legacy optimizer state dict during resume.")

    def broadcast_state_from_node0_peer(self) -> None:
        """Broadcast `master_map` and `inner_opt` state from node 0 (`src = shard_rank`) across IB peers."""
        if self.inter_node_peer_group is None or self.inner_opt is None:
            return
        src_rk = self.inter_node_src_rank
        grp = self.inter_node_peer_group
        is_src = self.ctx.rank == src_rk

        with torch.no_grad():
            for idx in sorted(self.master_map.keys()):
                dist.broadcast(self.master_map[idx], src=src_rk, group=grp)

        if is_src:
            raw_sd = self.inner_opt.state_dict()
            tensor_specs: list[tuple[Any, str, tuple[int, ...], str, bool]] = []
            tensors_src: list[torch.Tensor] = []
            stripped_state: dict[Any, dict[str, Any]] = {}
            for pid, pstate in raw_sd.get("state", {}).items():
                s_entry: dict[str, Any] = {}
                for k_s, v_s in pstate.items():
                    if torch.is_tensor(v_s):
                        dt_name = str(v_s.dtype).replace("torch.", "")
                        tensor_specs.append((pid, k_s, tuple(v_s.shape), dt_name, v_s.device.type == "cpu"))
                        tensors_src.append(v_s)
                    else:
                        s_entry[k_s] = v_s
                stripped_state[pid] = s_entry
            meta_obj: Any = {
                "param_groups": raw_sd.get("param_groups"),
                "stripped_state": stripped_state,
                "tensor_specs": tensor_specs,
            }
        else:
            meta_obj = None
            tensors_src = []

        obj_list = [meta_obj]
        dist.broadcast_object_list(obj_list, src=src_rk, group=grp, device=self.device)
        meta = obj_list[0]
        assert isinstance(meta, dict)
        specs_recv: list[tuple[Any, str, tuple[int, ...], str, bool]] = meta["tensor_specs"]

        rebuilt_state: dict[Any, dict[str, Any]] = {
            pid: dict(s_e) for pid, s_e in meta["stripped_state"].items()
        }
        with torch.no_grad():
            for t_i, (pid, k_s, shape, dt_name, was_cpu) in enumerate(specs_recv):
                dt = getattr(torch, dt_name)
                if is_src:
                    buf = tensors_src[t_i].to(device=self.device, dtype=dt).contiguous()
                else:
                    buf = torch.empty(shape, dtype=dt, device=self.device)
                dist.broadcast(buf, src=src_rk, group=grp)
                if not is_src:
                    rebuilt_state.setdefault(pid, {})[k_s] = buf.cpu() if was_cpu else buf
                del buf

        if not is_src:
            self.inner_opt.load_state_dict(
                {"param_groups": meta["param_groups"], "state": rebuilt_state}
            )


class _FlatNamedParamHolder(nn.Module):
    """Preserves original parameter names (with `.` escaped) for `build_architecture_optimizer`."""

    def __init__(self, items: list[tuple[str, nn.Parameter]]) -> None:
        super().__init__()
        self._orig_items = items
        for idx, (_, p) in enumerate(items):
            self.register_parameter(f"p_{idx}", p)

    def named_parameters(self, prefix: str = "", recurse: bool = True):  # type: ignore[override]
        for orig_name, p in self._orig_items:
            full = f"{prefix}.{orig_name}" if prefix else orig_name
            yield full, p


@dataclass
class StructTargetStore:
    """Optional per-sequence training-only 3D structure/Z1 supervision aligned to `train_store`."""

    has_struct: np.ndarray  # bool[N]
    coords_xyz: np.ndarray | None = None  # fixed (N, L, 3) float16/float32 OR flat (TotalTok, 3)
    offsets: np.ndarray | None = None  # int64[N+1] when variable-length packed
    z1_tokens: np.ndarray | None = None  # fixed (N, L) uint8 OR flat (TotalTok,) uint8
    has_z1: np.ndarray | None = None  # bool[N]

    @classmethod
    def from_synthetic_pool(
        cls,
        pool_dir: Path,
        *,
        d_tokens: int,
        m_families: int,
        n_expected: int,
        train_sequences: np.ndarray | None = None,
    ) -> StructTargetStore | None:
        x_path = pool_dir / "train_x_cont.npy"
        z1_path = pool_dir / "train_z1.npy"
        fid_path = pool_dir / "train_family_id.npy"
        if not (x_path.is_file() or z1_path.is_file()):
            return None

        # 1) Canonical SyntheticPoolStore path: guarantees bit-for-bit identical row slice as load_synthetic_pool_slice
        try:
            from src.infosd.synthetic_pool import SyntheticPoolStore  # type: ignore[import-not-found]

            try:
                store = SyntheticPoolStore(pool_dir)
            except TypeError:
                store = SyntheticPoolStore(pool_dir=pool_dir)
            req_tracks = ["s"]
            if x_path.is_file():
                req_tracks.append("x_cont")
            if z1_path.is_file():
                req_tracks.append("z1")
            view = store.get_slice(
                D_tokens=int(d_tokens),
                M_families=int(m_families),
                tracks=tuple(req_tracks),
            )
            if int(view.sequences.shape[0]) == int(n_expected):
                if train_sequences is not None and not np.array_equal(view.sequences, train_sequences):
                    raise RuntimeError(
                        f"SyntheticPoolStore sequence mismatch between train_store and struct_store "
                        f"for D_tokens={d_tokens}, M_families={m_families}."
                    )
                coords = (
                    np.ascontiguousarray(view.x_cont[:, :, :3], dtype=np.float16)
                    if view.x_cont is not None
                    else None
                )
                z1 = (
                    np.ascontiguousarray(view.z1, dtype=np.uint8)
                    if view.z1 is not None
                    else None
                )
                has_s = np.ones(int(n_expected), dtype=np.bool_)
                return cls(
                    has_struct=has_s,
                    coords_xyz=coords,
                    offsets=None,
                    z1_tokens=z1,
                    has_z1=has_s if z1 is not None else None,
                )
        except RuntimeError:
            raise
        except Exception:
            pass

        # 2) Direct on-disk fallback for lightweight unit-test fixtures (matches load_synthetic_pool_slice)
        raw_x = np.load(x_path, mmap_mode="r") if x_path.is_file() else None
        raw_z1 = np.load(z1_path, mmap_mode="r") if z1_path.is_file() else None
        total_n = int(raw_x.shape[0] if raw_x is not None else raw_z1.shape[0])  # type: ignore[union-attr]

        if int(n_expected) == total_n:
            chosen = np.arange(total_n, dtype=np.int64)
        elif fid_path.is_file():
            fids = np.asarray(np.load(fid_path, mmap_mode="r"), dtype=np.int64)
            filtered_idx = np.flatnonzero(fids < int(m_families))
            if filtered_idx.size > int(n_expected):
                fam_buckets: dict[int, list[int]] = {}
                for idx_val in filtered_idx.tolist():
                    fam_buckets.setdefault(int(fids[idx_val]), []).append(idx_val)
                selected: list[int] = []
                round_idx = 0
                sorted_fams = sorted(fam_buckets.keys())
                while len(selected) < int(n_expected):
                    added = False
                    for fam in sorted_fams:
                        b_list = fam_buckets[fam]
                        if round_idx < len(b_list):
                            selected.append(b_list[round_idx])
                            added = True
                            if len(selected) >= int(n_expected):
                                break
                    if not added:
                        break
                    round_idx += 1
                chosen = np.asarray(selected[: int(n_expected)], dtype=np.int64)
            else:
                chosen = filtered_idx[: int(n_expected)]
        else:
            chosen = np.arange(min(total_n, int(n_expected)), dtype=np.int64)

        if chosen.size != int(n_expected):
            return None

        if train_sequences is not None:
            for s_cand in ("train_S.npy", "train_sequences.npy", "S_train.npy", "sequences.npy"):
                s_path = pool_dir / s_cand
                if s_path.is_file():
                    raw_s = np.load(s_path, mmap_mode="r")
                    if not np.array_equal(np.asarray(raw_s[chosen], dtype=np.uint8), train_sequences):
                        raise RuntimeError(
                            f"Fallback synthetic struct_store row mismatch against train_sequences in {pool_dir}."
                        )
                    break

        coords = np.ascontiguousarray(raw_x[chosen, :, :3], dtype=np.float16) if raw_x is not None else None
        z1 = np.ascontiguousarray(raw_z1[chosen], dtype=np.uint8) if raw_z1 is not None else None
        has_s = np.ones(int(n_expected), dtype=np.bool_)
        return cls(
            has_struct=has_s,
            coords_xyz=coords,
            offsets=None,
            z1_tokens=z1,
            has_z1=has_s if z1 is not None else None,
        )

    @classmethod
    def from_natural_bundle(cls, bundle_dir: Path, arm_id: str, n_expected: int) -> StructTargetStore | None:
        cand = bundle_dir / "splits" / f"struct_targets_{arm_id}.npz"
        if not cand.is_file():
            return None
        with np.load(cand, allow_pickle=False) as zf:
            has_s = np.asarray(zf["has_struct"], dtype=np.bool_)
            if has_s.shape[0] != n_expected:
                return None
            coords = np.asarray(zf["coords_flat"], dtype=np.float16) if "coords_flat" in zf.files else None
            offsets = np.asarray(zf["offsets"], dtype=np.int64) if "offsets" in zf.files else None
            z1 = np.asarray(zf["z1_flat"], dtype=np.uint8) if "z1_flat" in zf.files else None
            has_z1 = np.asarray(zf["has_z1"], dtype=np.bool_) if "has_z1" in zf.files else None
        return cls(
            has_struct=has_s,
            coords_xyz=coords,
            offsets=offsets,
            z1_tokens=z1,
            has_z1=has_z1,
        )

    def collate_batch(
        self,
        batch_indices: np.ndarray,
        padded_len: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        bsz = int(batch_indices.shape[0])
        has_s = torch.from_numpy(self.has_struct[batch_indices]).to(device=device, dtype=torch.bool)
        out: dict[str, torch.Tensor] = {"has_struct_mask": has_s}

        if self.coords_xyz is not None:
            buf_c = np.full((bsz, padded_len, 3), np.nan, dtype=np.float32)
            if self.offsets is None:
                sub = self.coords_xyz[batch_indices]
                l_fix = min(padded_len, int(sub.shape[1]))
                buf_c[:, :l_fix, :] = sub[:, :l_fix, :].astype(np.float32)
            else:
                for row_i, seq_i in enumerate(batch_indices.tolist()):
                    if not self.has_struct[seq_i]:
                        continue
                    s0 = int(self.offsets[seq_i])
                    s1 = int(self.offsets[seq_i + 1])
                    ln = min(padded_len, max(0, s1 - s0))
                    if ln > 0:
                        buf_c[row_i, :ln, :] = self.coords_xyz[s0 : s0 + ln].astype(np.float32)
            out["coords_xyz"] = torch.from_numpy(buf_c).to(device=device, dtype=torch.float32)

        if self.z1_tokens is not None:
            buf_z = np.full((bsz, padded_len), -1, dtype=np.int64)
            if self.offsets is None:
                sub_z = self.z1_tokens[batch_indices]
                l_fix = min(padded_len, int(sub_z.shape[1]))
                buf_z[:, :l_fix] = sub_z[:, :l_fix].astype(np.int64)
            else:
                for row_i, seq_i in enumerate(batch_indices.tolist()):
                    s0 = int(self.offsets[seq_i])
                    s1 = int(self.offsets[seq_i + 1])
                    ln = min(padded_len, max(0, s1 - s0))
                    if ln > 0:
                        buf_z[row_i, :ln] = self.z1_tokens[s0 : s0 + ln].astype(np.int64)
            out["z1_targets"] = torch.from_numpy(buf_z).to(device=device, dtype=torch.long)
            if self.has_z1 is not None:
                out["has_z1_mask"] = torch.from_numpy(self.has_z1[batch_indices]).to(
                    device=device, dtype=torch.bool
                )

        return out


def _cast_large_2d_weights_to_bf16(model: nn.Module) -> int:
    """Cast 2D Linear/Embedding weights to bfloat16 while preserving FP32 1D norms/AttnRes/Looped gates."""
    n_cast = 0
    for name, p in model.named_parameters():
        lname = name.lower()
        if p.ndim == 2 and not any(tok in lname for tok in ("attnres_", "loop_step", "loop_gate", "mhc_")):
            p.data = p.data.to(dtype=torch.bfloat16)
            n_cast += int(p.numel())
    return n_cast


def _fixed_sequences_to_store(seqs: np.ndarray) -> PackedSequenceStore:
    u8 = np.ascontiguousarray(seqs, dtype=np.uint8)
    n_seq, seq_len = u8.shape
    lengths = np.full(n_seq, seq_len, dtype=np.int32)
    offsets = np.arange(0, (n_seq + 1) * seq_len, seq_len, dtype=np.int64)
    return PackedSequenceStore(tokens_flat=u8.reshape(-1), offsets=offsets, lengths=lengths)


def _select_vram_safe_micro_batch(
    p_core: int,
    total_vram_bytes: int | None,
    requested_bs: int,
    max_seq_len: int,
    is_looped: bool,
) -> int:
    """Select VRAM-safe per-GPU micro-batch size tuned accurately for 80GB A100 GPUs."""
    req = max(1, int(requested_bs))
    if total_vram_bytes is None or total_vram_bytes <= 0:
        return req
    gb = float(total_vram_bytes) / float(1024 ** 3)
    if gb < 32.0:
        if p_core >= 500_000_000:
            return min(req, 4)
        if p_core >= 120_000_000:
            return min(req, 16)
        return min(req, 32)
    # 80GB A100 / H100 class (>= 70 GiB)
    if p_core >= 1_100_000_000:
        cap = 48 if max_seq_len <= 512 else 32
        return min(req, cap)
    if p_core >= 600_000_000:
        cap = 64 if max_seq_len <= 512 else 48
        return min(req, cap)
    if p_core >= 250_000_000:
        return min(req, 64 if is_looped else 96)
    if p_core >= 100_000_000:
        return min(req, 96 if is_looped else 128)
    return req


def execute_nextgen_run(
    run_spec: NextGenRunSpec,
    out_dir: Path | str,
    *,
    synthetic_pool_dir: Path | str | None = None,
    natural_bundle: Stage2Bundle | None = None,
    data_cache_dir: Path | str | None = None,
    device: torch.device | str | None = None,
    resume: bool = True,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    install_signal_handlers: bool = False,
    max_steps_override: int | None = None,
) -> dict[str, Any]:
    """Execute one complete or resumed Section 3.4 run across 1-64 GPUs (`DDP + NVSwitch ZeRO-1`)."""
    ctx: DistributedContext = setup_distributed(device=device)
    out_root = Path(out_dir).resolve()
    runs_dir = out_root / "runs"
    ckpt_dir = out_root / "checkpoints"
    if ctx.rank == 0:
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    prov = collect_runtime_provenance(run_spec)
    receipt_json_path = runs_dir / f"{run_spec.run_id}.json"
    latest_ckpt_path = ckpt_dir / f"{run_spec.run_id}_latest.pt"
    final_ckpt_path = ckpt_dir / f"{run_spec.run_id}_final.pt"
    if max_steps_override is None:
        verify_run_id_config_integrity(
            run_id=run_spec.run_id,
            expected_config_sha256=prov["config_sha256"],
            receipt_paths=[receipt_json_path],
            checkpoint_paths=[latest_ckpt_path, final_ckpt_path] if ctx.rank == 0 else (),
        )
    if max_steps_override is None and is_nextgen_run_completed(
        runs_dir, run_spec.run_id, expected_config_sha256=prov["config_sha256"]
    ):
        return load_infosd_json(receipt_json_path)

    # 1. Load pool data & optional training-only 3D supervision
    pure_random_seqs: np.ndarray | None = None
    synth_slice: SyntheticPoolSlice | None = None
    struct_store: StructTargetStore | None = None
    train_store: PackedSequenceStore

    if run_spec.pool_type == "pure_random":
        n_seq = run_spec.resolved_pure_random_n_sequences()
        try:
            from src.infosd.synthetic_pool import PureRandomPoolStore  # type: ignore[import-not-found]

            if run_spec.architecture.scale_id in ("0.5m", "2m", "8m", "35m", "150m") and run_spec.n_sequences_override is None:
                pr_ds = PureRandomPoolStore().get_dataset(
                    scale_id=run_spec.architecture.scale_id,
                    capacity_ratio=run_spec.capacity_ratio,
                    mode="single",
                )
                if hasattr(pr_ds, "sequences"):
                    pure_random_seqs = np.ascontiguousarray(pr_ds.sequences, dtype=np.uint8)
        except Exception:
            pure_random_seqs = None
        if pure_random_seqs is None:
            pure_random_seqs = generate_iid_aa_dataset(
                n_seq,
                seq_len=run_spec.max_seq_len,
                vocab_size=VOCAB_AA,
                data_seed=run_spec.data_seed,
                data_cache_dir=data_cache_dir,
                verify_unique=True,
            )
        train_store = _fixed_sequences_to_store(pure_random_seqs)
    elif run_spec.pool_type == "synthetic_gt":
        synth_slice = load_synthetic_pool_slice(
            synthetic_pool_dir,
            d_tokens=run_spec.d_tokens,
            m_families=run_spec.m_families,
        )
        train_store = _fixed_sequences_to_store(synth_slice.train_sequences)
        if run_spec.aux_geom.enabled:
            struct_store = StructTargetStore.from_synthetic_pool(
                synth_slice.pool_dir,
                d_tokens=run_spec.d_tokens,
                m_families=run_spec.m_families,
                n_expected=train_store.n_sequences,
                train_sequences=synth_slice.train_sequences,
            )
    elif run_spec.pool_type == "natural":
        if natural_bundle is None:
            raise ValueError("natural_bundle is required when pool_type == 'natural'")
        train_store = natural_bundle.load_arm_splits(run_spec.arm_id)["train"]
        if run_spec.aux_geom.enabled:
            nat_root = Path(getattr(natural_bundle, "root", getattr(natural_bundle, "bundle_dir", "")))
            struct_store = StructTargetStore.from_natural_bundle(
                nat_root,
                run_spec.arm_id,
                train_store.n_sequences,
            )
    else:
        raise ValueError(f"Unsupported pool_type {run_spec.pool_type!r}")

    # Fail-fast Level 1: never silently fall back to sequence-only loss when aux_geom is requested!
    if run_spec.aux_geom.enabled:
        n_sup = int(struct_store.has_struct.sum()) if struct_store is not None else 0
        if struct_store is None or n_sup <= 0:
            raise RuntimeError(
                f"Fail-fast: aux_geom.enabled=True for run {run_spec.run_id!r} "
                f"(pool_type={run_spec.pool_type!r}, n_sequences={train_store.n_sequences}), "
                f"but struct_store resolved to {'None' if struct_store is None else f'{n_sup} supervised chains'}."
            )

    # 2. Construct PureSeqNextGenModel + optional TrainingOnlyAuxGeomHead
    torch.manual_seed(int(run_spec.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(run_spec.seed))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    total_vram = (
        int(torch.cuda.get_device_properties(ctx.device).total_memory)
        if ctx.device.type == "cuda"
        else None
    )
    p_core_est = int(run_spec.architecture.scale.exact_non_embedding_params)
    eff_max_seq_len = max(int(run_spec.max_seq_len), int(train_store.lengths.max()))
    use_grad_ckpt = (
        bool(run_spec.gradient_checkpointing)
        if run_spec.gradient_checkpointing is not None
        else (
            (
                p_core_est >= 300_000_000
                or (
                    p_core_est >= 120_000_000
                    and run_spec.architecture.looped.enabled
                    and (
                        eff_max_seq_len > 256
                        or not bool(getattr(run_spec.architecture, "stabilized_routing", False))
                    )
                )
            )
            and ctx.device.type == "cuda"
        )
    )

    backbone = PureSeqNextGenModel(
        run_spec.architecture,
        run_spec.objective,
        max_seq_len=max(int(run_spec.max_seq_len), int(train_store.lengths.max())),
        input_vocab_size=INPUT_VOCAB_SIZE,
        output_vocab_size=VOCAB_AA,
        gradient_checkpointing=use_grad_ckpt,
    ).to(device=ctx.device)

    # Exact inference parameter breakdown BEFORE any training-only wrapper
    param_counts = count_architecture_parameters(backbone)
    param_counts["n_params_active_compute_equiv"] = compute_active_compute_equivalent_params(
        run_spec.architecture
    )

    aux_head: TrainingOnlyAuxGeomHead | None = None
    if run_spec.aux_geom.enabled:
        aux_head = TrainingOnlyAuxGeomHead(backbone.spec.d_model, run_spec.aux_geom).to(device=ctx.device)
        param_counts["n_params_training_only_aux_head"] = int(
            sum(p.numel() for p in aux_head.parameters())
        )
    else:
        param_counts["n_params_training_only_aux_head"] = 0

    # For >= 500M core models on CUDA under bf16, store large 2D weights in bf16 + FP32 master shards in ZeRO-1!
    use_bf16_weights = (
        ctx.device.type == "cuda"
        and run_spec.precision == "bf16"
        and p_core_est >= 500_000_000
    )
    if use_bf16_weights:
        _cast_large_2d_weights_to_bf16(backbone)

    wrapper = NextGenTrainingWrapper(backbone=backbone, aux_head=aux_head)

    micro_bs = _select_vram_safe_micro_batch(
        p_core_est,
        total_vram,
        int(run_spec.batch_size),
        max(int(run_spec.max_seq_len), int(train_store.lengths.max())),
        run_spec.architecture.looped.enabled,
    )
    grad_accum = max(1, int(run_spec.grad_accum_steps))
    eff_bs = micro_bs * grad_accum * ctx.world_size
    steps_per_epoch = max(1, train_store.n_sequences // max(1, eff_bs))
    total_steps = steps_per_epoch * int(run_spec.max_epochs)

    peak_lr = compute_peak_lr(
        backbone.spec.base_lr,
        eff_bs,
        override=run_spec.peak_lr_override,
    )
    warmup_steps = compute_warmup_steps(total_steps, override=run_spec.warmup_steps_override)

    k_loop_eff = int(run_spec.architecture.looped.k_loop) if run_spec.architecture.looped.enabled else 1
    core_range = (
        (int(backbone.stem_layers), int(backbone.stem_layers + backbone.core_layers))
        if run_spec.architecture.looped.enabled
        else (0, 0)
    )
    sharded_opt = IntraNodeShardedOptimizer(
        list(wrapper.named_parameters()),
        optimizer_name=run_spec.optimizer,
        peak_lr=peak_lr,
        weight_decay=run_spec.weight_decay,
        engram_weight_decay=run_spec.architecture.engram.weight_decay,
        attnres_weight_decay=float(getattr(run_spec.architecture, "attnres_weight_decay", 0.0)),
        device=ctx.device,
        muon_lr=run_spec.muon_lr,
        muon_lr_scale=run_spec.muon_lr_scale,
        d_model=int(backbone.spec.d_model),
        k_loop=k_loop_eff,
        core_layer_range=core_range,
        scale_muon_by_width_and_loop=bool(getattr(run_spec, "scale_muon_by_width_and_loop", False)),
        ctx=ctx,
        enable_sharding=bool(run_spec.zero1_shard_optimizer),
    )

    # 3. Resume from rolling `_latest.pt` BEFORE DDP construction so rank 0 broadcasts weights to all nodes
    start_epoch = 1
    start_step_in_epoch = 0
    global_step = 0
    tokens_seen = 0
    elapsed_prev_sec = 0.0
    milestones: list[dict[str, Any]] = []
    resumed_train_loss_bits = 0.0
    resumed_aux_summary: dict[str, float] = {}
    has_resumed = 0

    if resume and ctx.rank == 0 and latest_ckpt_path.is_file():
        ckpt = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
        backbone.load_state_dict(ckpt["model_state_dict"], strict=True)
        if use_bf16_weights:
            _cast_large_2d_weights_to_bf16(backbone)
        if aux_head is not None and ckpt.get("aux_head_state_dict") is not None:
            aux_head.load_state_dict(ckpt["aux_head_state_dict"], strict=True)
        start_epoch = int(ckpt.get("epoch", 1))
        start_step_in_epoch = int(ckpt.get("step_in_epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        elapsed_prev_sec = float(ckpt.get("wall_sec", 0.0))
        milestones = list(ckpt.get("milestones", []))
        resumed_train_loss_bits = float(ckpt.get("last_epoch_train_loss_bits", 0.0))
        resumed_aux_summary = {
            str(k): float(v) for k, v in dict(ckpt.get("last_epoch_aux_summary") or {}).items()
        }
        if start_epoch > 1 and global_step > start_step_in_epoch:
            prev_steps_per_ep = max(1, (global_step - start_step_in_epoch) // (start_epoch - 1))
            if prev_steps_per_ep != steps_per_epoch:
                start_step_in_epoch = min(
                    steps_per_epoch,
                    int(round(float(start_step_in_epoch) * float(steps_per_epoch) / float(prev_steps_per_ep))),
                )
                global_step = (start_epoch - 1) * steps_per_epoch + start_step_in_epoch
        evaluated_so_far = {int(m["epoch"]) for m in milestones if "epoch" in m}
        if start_step_in_epoch >= steps_per_epoch:
            if start_epoch < int(run_spec.max_epochs) or start_epoch in evaluated_so_far:
                start_epoch += 1
                start_step_in_epoch = 0
            else:
                # Preempted during final-epoch evaluation: enter final epoch with 0 remaining steps
                start_step_in_epoch = steps_per_epoch
        has_resumed = 1
        if sharded_opt.shard_size == 1 and ckpt.get("optimizer_state_dict") is not None:
            sharded_opt.load_local_state_dict(ckpt["optimizer_state_dict"])

    if ctx.is_distributed:
        res_vec = torch.tensor(
            [
                has_resumed,
                start_epoch,
                start_step_in_epoch,
                global_step,
                tokens_seen,
                int(round(elapsed_prev_sec * 1000.0)),
            ],
            dtype=torch.int64,
            device=ctx.device,
        )
        dist.broadcast(res_vec, src=0)
        has_resumed = int(res_vec[0].item())
        start_epoch = int(res_vec[1].item())
        start_step_in_epoch = int(res_vec[2].item())
        global_step = int(res_vec[3].item())
        tokens_seen = int(res_vec[4].item())
        elapsed_prev_sec = float(res_vec[5].item()) / 1000.0

    train_ddp: nn.Module = wrapper
    if ctx.is_distributed:
        ddp_kwargs: dict[str, Any] = (
            {
                "device_ids": [ctx.local_rank],
                "output_device": ctx.local_rank,
                "gradient_as_bucket_view": True,
            }
            if ctx.device.type == "cuda"
            else {}
        )
        train_ddp = DDP(wrapper, **ddp_kwargs)
        if ctx.world_size > 8 and ctx.device.type == "cuda" and run_spec.precision == "bf16":
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks

            train_ddp.register_comm_hook(state=None, hook=ddp_hooks.bf16_compress_hook)

    if has_resumed > 0:
        with torch.no_grad():
            for idx, mp in sharded_opt.master_map.items():
                mp.copy_(sharded_opt.trainable[idx][1].detach().float())
        local_opt_path = ckpt_dir / f"{run_spec.run_id}_opt_shard{sharded_opt.shard_rank}.pt"
        loaded_opt_shard = 0
        if sharded_opt.shard_size > 1 and local_opt_path.is_file():
            sharded_opt.load_local_state_dict(
                torch.load(local_opt_path, map_location="cpu", weights_only=False)
            )
            loaded_opt_shard = 1
        elif sharded_opt.shard_size == 1:
            loaded_opt_shard = 1
        if ctx.is_distributed and sharded_opt.shard_size > 1:
            shard_sum = torch.tensor([loaded_opt_shard], dtype=torch.int64, device=ctx.device)
            dist.all_reduce(shard_sum, op=dist.ReduceOp.SUM)
            n_loaded = int(shard_sum.item())
            if n_loaded == 0:
                raise RuntimeError(
                    f"Missing optimizer shards for {run_spec.run_id}: 0/{ctx.world_size} ranks found {local_opt_path.name}"
                )
            if n_loaded < ctx.world_size:
                # Verify node-0 owns all `shard_size` shards, then broadcast directly over IB HDR!
                node0_ok = 1 if (ctx.rank >= sharded_opt.shard_size or loaded_opt_shard == 1) else 0
                n0_min = torch.tensor([node0_ok], dtype=torch.int64, device=ctx.device)
                dist.all_reduce(n0_min, op=dist.ReduceOp.MIN)
                if int(n0_min.item()) != 1:
                    raise RuntimeError(
                        f"Node-0 missing optimizer shard(s) for {run_spec.run_id} ({n_loaded}/{ctx.world_size} loaded)"
                    )
                sharded_opt.broadcast_state_from_node0_peer()
                loaded_opt_shard = 1
        if ctx.rank == 0:
            print(
                f"[s3.4-resume] Resumed {run_spec.run_id} at ep={start_epoch}/{run_spec.max_epochs} "
                f"step={start_step_in_epoch}/{steps_per_epoch} (g={global_step}/{total_steps}) | "
                f"tokens_seen={tokens_seen:,} | world_size={ctx.world_size} | opt_shard_loaded={loaded_opt_shard}",
                flush=True,
            )

    preempt_requested = False
    prev_sigterm: Any = None
    prev_sigint: Any = None

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal preempt_requested
        preempt_requested = True

    if install_signal_handlers:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
        prev_sigint = signal.signal(signal.SIGINT, _on_signal)

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if run_spec.precision == "bf16" and ctx.device.type == "cuda"
        else contextlib.nullcontext()
    )

    if ctx.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(ctx.device)

    t_run_start = time.perf_counter()
    start_tokens_seen = int(tokens_seen)
    last_ckpt_time = t_run_start
    last_heartbeat_time = t_run_start

    def _write_live_json(cur_ep: int, cur_step_in_ep: int, last_loss_b: float | None = None) -> None:
        if ctx.rank != 0:
            return
        live_dir = Path(out_dir) / "live"
        live_dir.mkdir(parents=True, exist_ok=True)
        ep_done = int(milestones[-1]["epoch"]) if milestones else max(0, int(cur_ep) - 1)
        payload_live: dict[str, Any] = {
            "run_id": run_spec.run_id,
            "epoch_done": ep_done,
            "current_epoch": int(cur_ep),
            "step_in_epoch": int(cur_step_in_ep),
            "steps_per_epoch": int(steps_per_epoch),
            "global_step": int(global_step),
            "total_steps": int(total_steps),
            "max_epochs": int(run_spec.max_epochs),
            "tokens_seen": int(tokens_seen),
            "wall_sec": float(elapsed_prev_sec + (time.perf_counter() - t_run_start)),
            "world_size": int(ctx.world_size),
            "parameter_counts": param_counts,
            "milestones": milestones,
        }
        if last_loss_b is not None:
            payload_live["last_train_loss_bits"] = round(float(last_loss_b), 5)
        atomic_write_json_with_sha256(live_dir / f"{run_spec.run_id}_live.json", payload_live)

    def _save_ckpt(
        path: Path,
        ep: int,
        step_ep: int,
        *,
        save_opt_shards: bool = True,
        last_train_loss_bits: float | None = None,
        last_aux_summary: dict[str, float] | None = None,
    ) -> None:
        # Save rank-0 model checkpoint (`PureSeqNextGenModel` cleanly separated from `aux_head`)
        if ctx.rank == 0:
            # Export full fp32 state_dict if bf16 weights are active so downstream eval is precision-clean
            export_sd = {k: v.detach().cpu() for k, v in backbone.state_dict().items()}
            payload: dict[str, Any] = {
                "schema": NEXTGEN_CKPT_SCHEMA,
                "run_id": run_spec.run_id,
                "git_commit": prov["git_commit"],
                "config_sha256": prov["config_sha256"],
                "provenance": prov,
                "run_spec": run_spec.to_dict(),
                "epoch": int(ep),
                "step_in_epoch": int(step_ep),
                "global_step": int(global_step),
                "tokens_seen": int(tokens_seen),
                "wall_sec": float(elapsed_prev_sec + (time.perf_counter() - t_run_start)),
                "milestones": milestones,
                "last_epoch_train_loss_bits": float(last_train_loss_bits) if last_train_loss_bits is not None else 0.0,
                "last_epoch_aux_summary": dict(last_aux_summary or {}),
                "model_state_dict": export_sd,
                "aux_head_state_dict": (
                    {k: v.detach().cpu() for k, v in aux_head.state_dict().items()}
                    if aux_head is not None
                    else None
                ),
                "optimizer_state_dict": (
                    sharded_opt.local_state_dict() if sharded_opt.shard_size == 1 else None
                ),
            }
            atomic_torch_save(path, payload)
        if save_opt_shards and sharded_opt.shard_size > 1:
            shard_p = ckpt_dir / f"{run_spec.run_id}_opt_shard{sharded_opt.shard_rank}.pt"
            atomic_torch_save(shard_p, sharded_opt.local_state_dict())

    def _cleanup_rolling_ckpts() -> None:
        latest_ckpt_path.unlink(missing_ok=True)
        (ckpt_dir / f"{run_spec.run_id}_opt_shard{sharded_opt.shard_rank}.pt").unlink(missing_ok=True)
        if ctx.rank == 0:
            for s_i in range(max(1, sharded_opt.shard_size)):
                (ckpt_dir / f"{run_spec.run_id}_opt_shard{s_i}.pt").unlink(missing_ok=True)

    def _run_evaluation(
        epoch_num: int,
        *,
        is_final: bool,
        train_loss_bits: float,
        aux_summary: dict[str, float],
    ) -> dict[str, Any]:
        eval_probes = bool(is_final and run_spec.eval_layerwise_probes_at_final)
        eval_ds = True if is_final else bool(run_spec.eval_downstream_at_milestones)

        if run_spec.pool_type == "pure_random":
            assert pure_random_seqs is not None
            ev = evaluate_pure_random_capacity(
                backbone,
                pure_random_seqs,
                objective=run_spec.objective,
                batch_size=micro_bs,
                precision=run_spec.precision,
                mask_rate=run_spec.mask_rate,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        elif run_spec.pool_type == "synthetic_gt":
            assert synth_slice is not None
            ev = evaluate_synthetic_pool(
                backbone,
                synth_slice,
                objective=run_spec.objective,
                batch_size=micro_bs,
                precision=run_spec.precision,
                mask_rate=run_spec.mask_rate,
                eval_temperature_calibration=run_spec.eval_temperature_calibration,
                eval_ddg=eval_ds,
                eval_layerwise_probes=eval_probes,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        else:
            assert natural_bundle is not None
            ev = evaluate_natural_pool(
                backbone,
                natural_bundle,
                run_spec.arm_id,
                objective=run_spec.objective,
                batch_size=micro_bs,
                precision=run_spec.precision,
                mask_rate=run_spec.mask_rate,
                eval_temperature_calibration=run_spec.eval_temperature_calibration,
                eval_downstream=eval_ds,
                eval_proteingym_full=is_final,
                eval_layerwise_probes=eval_probes,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        return {
            "epoch": int(epoch_num),
            "global_step": int(global_step),
            "tokens_seen": int(tokens_seen),
            "train_loss_bits_per_tok": float(train_loss_bits),
            "aux_train_metrics": aux_summary,
            "wall_sec": float(elapsed_prev_sec + (time.perf_counter() - t_run_start)),
            "arch_diagnostics": backbone.architecture_diagnostics(),
            **ev,
        }

    eval_epoch_set = set(run_spec.eval_epochs)
    save_milestone_set = set(run_spec.save_milestone_epochs)
    evaluated_epochs = {int(m["epoch"]) for m in milestones if "epoch" in m}
    if ctx.is_distributed:
        ep_box = [sorted(evaluated_epochs) if ctx.rank == 0 else None]
        dist.broadcast_object_list(ep_box, src=0)
        evaluated_epochs = {int(x) for x in (ep_box[0] or [])}
    verified_first_aux_step = False

    try:
        for epoch in range(start_epoch, int(run_spec.max_epochs) + 1):
            train_ddp.train()
            rng_ep = np.random.Generator(np.random.PCG64([int(run_spec.seed), int(epoch), 0x9E3779B9]))
            raw_perm = rng_ep.permutation(train_store.n_sequences)
            if int(train_store.lengths.min()) < int(train_store.lengths.max()) and train_store.n_sequences >= ctx.world_size * micro_bs * 4:
                # Length-matched microstep chunking across all DDP ranks: eliminates 64% padding waste & rank skew
                # while keeping every optimizer step an unbiased average over randomly-drawn length buckets!
                micro_world = ctx.world_size * micro_bs
                n_usable = (train_store.n_sequences // micro_world) * micro_world
                head_perm = raw_perm[:n_usable]
                tail_perm = raw_perm[n_usable:]
                win_sz = micro_world * min(64, max(4, n_usable // micro_world))
                chunks: list[np.ndarray] = []
                for w0 in range(0, n_usable, win_sz):
                    w_slice = head_perm[w0 : min(n_usable, w0 + win_sz)]
                    w_sorted = w_slice[np.argsort(train_store.lengths[w_slice], kind="mergesort")]
                    for c0 in range(0, len(w_sorted), micro_world):
                        ch = w_sorted[c0 : c0 + micro_world]
                        if len(ch) == micro_world:
                            chunks.append(rng_ep.permutation(ch))
                        else:
                            tail_perm = np.concatenate([ch, tail_perm], axis=0)
                chunk_order = rng_ep.permutation(len(chunks))
                perm = np.concatenate([chunks[int(ci)] for ci in chunk_order] + ([tail_perm] if len(tail_perm) > 0 else []), axis=0)
            else:
                perm = raw_perm

            first_step = start_step_in_epoch if epoch == start_epoch else 0
            epoch_loss_sum = 0.0
            epoch_loss_steps = 0
            aux_accum: dict[str, float] = {
                "aux_loss_total": 0.0,
                "aux_geom_mse": 0.0,
                "aux_geom_r2": 0.0,
                "aux_contact_bce": 0.0,
                "aux_z1_ce": 0.0,
            }

            for step_in_ep in range(first_step, steps_per_epoch):
                if max_steps_override is not None and global_step >= int(max_steps_override):
                    peak_mem_gb = (
                        float(torch.cuda.max_memory_allocated(ctx.device)) / float(1024 ** 3)
                        if ctx.device.type == "cuda"
                        else 0.0
                    )
                    el = max(1e-6, time.perf_counter() - t_run_start)
                    return {
                        "schema": NEXTGEN_RUN_RECEIPT_SCHEMA,
                        "run_id": run_spec.run_id,
                        "status": "canary_complete",
                        "git_commit": prov["git_commit"],
                        "config_sha256": prov["config_sha256"],
                        "provenance": prov,
                        "steps_executed": int(global_step),
                        "tokens_seen": int(tokens_seen),
                        "wall_sec": float(el),
                        "tokens_per_sec_cluster": float(tokens_seen / el),
                        "tokens_per_hour_cluster": float((tokens_seen / el) * 3600.0),
                        "peak_vram_gb_rank0": round(peak_mem_gb, 3),
                        "parameter_counts": param_counts,
                        "zero1_shard_size": sharded_opt.shard_size,
                        "zero1_owned_params_per_gpu": sharded_opt.local_owned_numel,
                    }

                global_step += 1
                cur_lr = compute_lr(
                    global_step,
                    total_steps=total_steps,
                    peak_lr=peak_lr,
                    warmup_steps=warmup_steps,
                    schedule=run_spec.lr_schedule,
                    cooldown_fraction=run_spec.cooldown_fraction,
                    min_lr_ratio=run_spec.min_lr_ratio,
                )
                sharded_opt.set_lr(cur_lr)
                sharded_opt.zero_grad(set_to_none=True)

                step_base = step_in_ep * eff_bs
                step_seq_loss_accum = 0.0
                step_tokens_local = 0

                for accum_idx in range(grad_accum):
                    rank_slot = accum_idx * ctx.world_size + ctx.rank
                    idx_start = step_base + rank_slot * micro_bs
                    idx_end = min(train_store.n_sequences, idx_start + micro_bs)
                    if idx_end - idx_start < micro_bs:
                        wrap_need = micro_bs - max(0, idx_end - idx_start)
                        batch_indices = np.concatenate(
                            [perm[idx_start:idx_end], perm[:wrap_need]], axis=0
                        )
                    else:
                        batch_indices = perm[idx_start:idx_end]

                    batch_tokens, lengths = train_store.collate_indices(
                        batch_indices,
                        device=ctx.device,
                        pad_to_multiple=16,
                    )
                    gen = torch.Generator(device=ctx.device)
                    gen.manual_seed(
                        (int(run_spec.seed) * 1_000_003 + global_step * 97 + accum_idx * 13 + ctx.rank)
                        & 0x7FFFFFFFFFFFFFFF
                    )
                    prepared = prepare_objective_batch(
                        run_spec.objective,
                        batch_tokens,
                        lengths,
                        mask_fraction=run_spec.mask_rate,
                        generator=gen,
                    )

                    sync_ctx = (
                        train_ddp.no_sync()  # type: ignore[attr-defined]
                        if (ctx.is_distributed and accum_idx < grad_accum - 1)
                        else contextlib.nullcontext()
                    )
                    with sync_ctx:
                        with autocast_ctx:
                            if aux_head is not None and struct_store is not None:
                                st_batch = struct_store.collate_batch(
                                    batch_indices,
                                    int(prepared.input_ids.shape[1]),
                                    ctx.device,
                                )
                                logits, aux_loss, aux_m = train_ddp(
                                    prepared.input_ids,
                                    prepared.attention_mask,
                                    right_padded=True,
                                    struct_batch=st_batch,
                                )
                                if (not verified_first_aux_step) and bool(st_batch["has_struct_mask"].any().item()):
                                    aux_val = float(aux_loss.detach().item())
                                    if (not math.isfinite(aux_val)) or aux_val <= 0.0:
                                        raise RuntimeError(
                                            f"Fail-fast: aux_geom.enabled=True on supervised batch at step {global_step} "
                                            f"of {run_spec.run_id!r}, but aux_loss={aux_val} <= 0.0 (metrics={aux_m})."
                                        )
                                    if (
                                        float(run_spec.aux_geom.lambda_contact) > 0.0
                                        and st_batch.get("coords_xyz") is not None
                                        and float(aux_m.get("aux_contact_bce", 0.0)) <= 0.0
                                    ):
                                        raise RuntimeError(
                                            f"Fail-fast: lambda_contact={run_spec.aux_geom.lambda_contact} > 0 with coords_xyz "
                                            f"on supervised batch at step {global_step} of {run_spec.run_id!r}, "
                                            f"but aux_contact_bce={aux_m.get('aux_contact_bce')} <= 0.0."
                                        )
                                    verified_first_aux_step = True
                                seq_loss_nats = compute_objective_loss(logits, prepared)
                                total_loss = seq_loss_nats + aux_loss
                                for k_a in aux_accum:
                                    aux_accum[k_a] += float(aux_m.get(k_a, 0.0)) / float(grad_accum)
                            else:
                                logits = train_ddp(
                                    prepared.input_ids,
                                    prepared.attention_mask,
                                    right_padded=True,
                                    return_readout=False,
                                )
                                seq_loss_nats = compute_objective_loss(logits, prepared)
                                total_loss = seq_loss_nats
                        (total_loss / float(grad_accum)).backward()

                    step_seq_loss_accum += float(seq_loss_nats.detach().item()) / float(grad_accum)
                    step_tokens_local += int(lengths.sum().item())

                sharded_opt.clip_and_step(max_norm=1.0)
                backbone.step_moe_router_biases(sync_ddp=ctx.is_distributed)

                if ctx.is_distributed:
                    tok_t = torch.tensor([step_tokens_local], device=ctx.device, dtype=torch.int64)
                    dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
                    tokens_seen += int(tok_t.item())
                else:
                    tokens_seen += step_tokens_local

                epoch_loss_sum += step_seq_loss_accum / LN2
                epoch_loss_steps += 1

                now = time.perf_counter()
                step_loss_b = step_seq_loss_accum / LN2
                if ctx.rank == 0 and (
                    global_step in (1, 5, 20)
                    or epoch_loss_steps in (1, 5, 20)
                    or global_step % 25 == 0
                ):
                    el_s = max(1e-6, now - t_run_start)
                    peak_gb = (
                        float(torch.cuda.max_memory_allocated(ctx.device)) / float(1024 ** 3)
                        if ctx.device.type == "cuda"
                        else 0.0
                    )
                    tok_per_s = float(max(0, tokens_seen - start_tokens_seen)) / el_s
                    print(
                        f"[s3.4-step] {run_spec.run_id} ep={epoch}/{run_spec.max_epochs} "
                        f"step={step_in_ep + 1}/{steps_per_epoch} (g={global_step}/{total_steps}) | "
                        f"loss={step_loss_b:.4f}b | lr={cur_lr:.2e} | "
                        f"tok/s={tok_per_s:,.0f} ({tok_per_s * 3.6e-6:.2f}B tok/h) | "
                        f"vram={peak_gb:.2f}GiB | aux_verified={int(verified_first_aux_step)}",
                        flush=True,
                    )
                    _write_live_json(epoch, step_in_ep + 1, step_loss_b)
                if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
                    if (now - last_heartbeat_time) >= 30.0:
                        lease_manager.heartbeat(active_lease)
                        last_heartbeat_time = now

                if global_step % 100 == 0:
                    want_ckpt = (
                        1
                        if (ctx.rank == 0 and (now - last_ckpt_time) >= float(run_spec.checkpoint_interval_sec))
                        else 0
                    )
                    if ctx.is_distributed:
                        ck_t = torch.tensor([want_ckpt], device=ctx.device, dtype=torch.int64)
                        dist.broadcast(ck_t, src=0)
                        want_ckpt = int(ck_t.item())
                    if want_ckpt > 0:
                        _save_ckpt(latest_ckpt_path, epoch, step_in_ep + 1)
                        if ctx.is_distributed:
                            dist.barrier()
                        last_ckpt_time = time.perf_counter()

                if ctx.is_distributed:
                    p_flag = torch.tensor(
                        [1 if preempt_requested else 0], device=ctx.device, dtype=torch.int64
                    )
                    dist.all_reduce(p_flag, op=dist.ReduceOp.MAX)
                    preempt_requested = bool(p_flag.item() > 0)

                if preempt_requested:
                    _save_ckpt(latest_ckpt_path, epoch, step_in_ep + 1)
                    if ctx.is_distributed:
                        dist.barrier()
                    return {
                        "schema": NEXTGEN_RUN_RECEIPT_SCHEMA,
                        "run_id": run_spec.run_id,
                        "status": "preempted",
                        "git_commit": prov["git_commit"],
                        "config_sha256": prov["config_sha256"],
                        "provenance": prov,
                        "epoch_done": epoch,
                        "step_in_epoch": step_in_ep + 1,
                        "global_step": global_step,
                    }

            if epoch_loss_steps > 0:
                denom_steps = float(epoch_loss_steps)
                mean_ep_loss_bits = epoch_loss_sum / denom_steps
                aux_ep_summary = {k_a: v_a / denom_steps for k_a, v_a in aux_accum.items()}
            else:
                mean_ep_loss_bits = resumed_train_loss_bits
                aux_ep_summary = {
                    k_a: float(resumed_aux_summary.get(k_a, 0.0)) for k_a in aux_accum
                }
            is_final_ep = epoch == int(run_spec.max_epochs)

            if epoch in save_milestone_set:
                _save_ckpt(
                    ckpt_dir / f"{run_spec.run_id}_e{epoch:04d}.pt",
                    epoch + 1,
                    0,
                    save_opt_shards=False,
                    last_train_loss_bits=mean_ep_loss_bits,
                    last_aux_summary=aux_ep_summary,
                )

            if is_final_ep and run_spec.save_final_checkpoint:
                _save_ckpt(
                    ckpt_dir / f"{run_spec.run_id}_final.pt",
                    int(run_spec.max_epochs) + 1,
                    0,
                    save_opt_shards=False,
                    last_train_loss_bits=mean_ep_loss_bits,
                    last_aux_summary=aux_ep_summary,
                )

            # Save atomic pre-eval checkpoint on final epoch so Spot preemption during final eval
            # resumes at (epoch, steps_per_epoch) with 0 re-training steps.
            if is_final_ep and epoch not in evaluated_epochs and first_step < steps_per_epoch:
                _save_ckpt(
                    latest_ckpt_path,
                    epoch,
                    steps_per_epoch,
                    last_train_loss_bits=mean_ep_loss_bits,
                    last_aux_summary=aux_ep_summary,
                )
                if ctx.is_distributed:
                    dist.barrier()
                last_ckpt_time = time.perf_counter()

            if (epoch in eval_epoch_set or is_final_ep) and epoch not in evaluated_epochs:
                if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
                    lease_manager.heartbeat(active_lease)
                    last_heartbeat_time = time.perf_counter()
                ms_entry = _run_evaluation(
                    epoch,
                    is_final=is_final_ep,
                    train_loss_bits=mean_ep_loss_bits,
                    aux_summary=aux_ep_summary,
                )
                if ctx.rank == 0:
                    milestones.append(ms_entry)
                    _write_live_json(epoch, steps_per_epoch, mean_ep_loss_bits)
                    if lease_manager is not None and active_lease is not None:
                        lease_manager.heartbeat(active_lease)
                        last_heartbeat_time = time.perf_counter()
                    print(
                        f"[s3.4-eval] {run_spec.run_id} ep={epoch}/{run_spec.max_epochs} | "
                        f"dh_univ_cal={ms_entry.get('delta_h_univ_cal')} | "
                        f"dh_spec={ms_entry.get('delta_h_spec')} | "
                        f"Delta_cal={ms_entry.get('Delta_cal')} | "
                        f"wall={ms_entry.get('wall_sec', 0.0):.1f}s",
                        flush=True,
                    )
                evaluated_epochs.add(epoch)
                if ctx.is_distributed:
                    dist.barrier()

            # Unconditional atomic per-epoch `_latest.pt` save on EVERY non-final epoch (even & odd!)
            if not is_final_ep:
                _save_ckpt(
                    latest_ckpt_path,
                    epoch + 1,
                    0,
                    last_train_loss_bits=mean_ep_loss_bits,
                    last_aux_summary=aux_ep_summary,
                )
                if ctx.is_distributed:
                    dist.barrier()
                last_ckpt_time = time.perf_counter()

        peak_vram_gb = (
            float(torch.cuda.max_memory_allocated(ctx.device)) / float(1024 ** 3)
            if ctx.device.type == "cuda"
            else 0.0
        )
        total_wall_sec = float(elapsed_prev_sec + (time.perf_counter() - t_run_start))
        receipt: dict[str, Any] = {}
        if ctx.rank == 0:
            final_eval = milestones[-1] if milestones else {}
            final_ckpt_file = ckpt_dir / f"{run_spec.run_id}_final.pt"
            final_ckpt_sha = (
                sha256_file(final_ckpt_file)
                if (run_spec.save_final_checkpoint and final_ckpt_file.is_file())
                else None
            )
            receipt = {
                "schema": NEXTGEN_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": run_spec.run_id,
                "git_commit": prov["git_commit"],
                "config_sha256": prov["config_sha256"],
                "provenance": prov,
                "checkpoint_sha256": final_ckpt_sha,
                "stage": run_spec.stage,
                "pool_type": run_spec.pool_type,
                "objective": run_spec.objective,
                "paradigm_display": objective_display_name(run_spec.objective),
                "architecture": run_spec.architecture.to_dict(),
                "aux_geom": run_spec.aux_geom.to_dict(),
                "run_spec": run_spec.to_dict(),
                "parameter_counts": param_counts,
                "optimizer_split": sharded_opt.split_summary,
                "training_geometry": {
                    "world_size": ctx.world_size,
                    "zero1_shard_size": sharded_opt.shard_size,
                    "zero1_owned_params_per_gpu": sharded_opt.local_owned_numel,
                    "bf16_weights_with_fp32_master": bool(use_bf16_weights),
                    "gradient_checkpointing": bool(use_grad_ckpt),
                    "micro_batch_size": micro_bs,
                    "grad_accum_steps": grad_accum,
                    "effective_batch_size": eff_bs,
                    "steps_per_epoch": steps_per_epoch,
                    "total_steps": total_steps,
                    "peak_lr": peak_lr,
                    "warmup_steps": warmup_steps,
                    "n_train_sequences": int(train_store.n_sequences),
                    "total_train_residues": int(train_store.total_tokens),
                    "n_struct_supervised_sequences": (
                        int(struct_store.has_struct.sum()) if struct_store is not None else 0
                    ),
                    "peak_vram_gb_rank0": round(peak_vram_gb, 3),
                },
                "epochs_completed": int(run_spec.max_epochs),
                "global_step": int(global_step),
                "tokens_seen": int(tokens_seen),
                "wall_sec": total_wall_sec,
                "tokens_per_hour": (
                    float(tokens_seen) / max(1e-6, total_wall_sec) * 3600.0
                ),
                "milestones": milestones,
                "final_eval": final_eval,
            }
            assert_no_forbidden_infra_strings(receipt, label=run_spec.run_id)
            atomic_write_json_with_sha256(runs_dir / f"{run_spec.run_id}.json", receipt)
            _cleanup_rolling_ckpts()

        if ctx.is_distributed:
            obj_list: list[Any] = [
                {
                    "schema": NEXTGEN_RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": run_spec.run_id,
                    "wall_sec": receipt.get("wall_sec", total_wall_sec) if ctx.rank == 0 else total_wall_sec,
                    "final_eval": {
                        k: (receipt.get("final_eval") or {}).get(k)
                        for k in ("c_eff_core", "delta_h_univ_cal", "delta_h_spec", "Delta_cal")
                    }
                    if ctx.rank == 0
                    else {},
                }
            ]
            dist.broadcast_object_list(obj_list, src=0)
            if ctx.rank != 0:
                receipt = obj_list[0]
        return receipt
    finally:
        if install_signal_handlers:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)


__all__ = [
    "IntraNodeShardedOptimizer",
    "NEXTGEN_CKPT_SCHEMA",
    "NEXTGEN_RUN_RECEIPT_SCHEMA",
    "PREEMPT_EXIT_CODE",
    "SharedLeaseManager",
    "StructTargetStore",
    "execute_nextgen_run",
    "is_nextgen_run_completed",
    "setup_distributed",
]
