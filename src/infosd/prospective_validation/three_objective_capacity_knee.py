"""Three-objective capacity knee: AR, MLM-15% and MDM on one compact natural corpus.

A direct measurement, with no freeze file, gate or verdict. One dense backbone family (the demand matrix's
reference configuration) is trained with three objectives on a compact zero-leakage corpus (a seeded
subsample of an existing fixed-D demand bundle that keeps every superfamily and every held-out set) at a
constant learning rate, and read out at fixed trajectory epochs of one run.

Likelihood readouts (`bits/res`), each objective scored by its own training objective:
  - `ar`: exact per-residue negative log-likelihood (chain rule, one causal pass). A joint code length.
  - `mlm_15`: masked-token loss on 16 deterministic 15% masks, the demand matrix's readout unchanged. A
    conditional loss given 85% of the sequence, not a joint code length.
  - `mdm`: absorbing-state masked-diffusion ELBO, `E_{m ~ U{1..L}} [(1/m) sum_{j masked} CE_j]`, estimated on
    a fixed stratified grid of mask rates (one draw per stratum and sequence). An upper bound on the joint
    code length of the model's any-order factorization.
For every objective, with `L_F`, `L_H`, `L_T` its loss on the unseen-fold, unseen-homolog and train tiers and
`T_F*` the scalar temperature fitted on the unseen-fold tier only:
  `Delta_cal = L_F - L_F_cal`, `delta_h_shared_cal = log2(20) - L_F_cal`, `delta_h_family = L_F_cal - L_H_cal`,
  `delta_h_reuse = delta_h_shared_cal + delta_h_family = log2(20) - L_H_cal`,
  `delta_h_individual = L_H_cal - L_T_cal`.
A run on a larger M tier of the bundle is also read out on the smallest tier's unseen homologs
(`common_holdout`: tiers are nested, so that set is held out for every tier), one test set for every corpus.
Levels are comparable between `ar` and `mdm` as achieved code lengths (`mdm` being a bound); `mlm_15` levels
are conditional and are not comparable with either. Across objectives only positions along `log P` (knees,
elbows, their ratios) and the frozen-representation probes are compared.

Supply comparison (`supply_configuration_b`): the demand matrix's Config B, two thirds of whose parameters
are sparse Engram tables, runs the `mlm_15` sweep of the reference configuration (same corpus, capacities in
total parameters, seeds, schedule and readouts; the model constructor is the only difference) and its
random-pool runs. The analysis compares where the two gain curves bend: at each readout epoch, at each run's
calibrated peak over its trajectory and at equal `delta_h_individual`, beside the supply ratio at the same
horizon and the asymptotic one (`_supply_configuration_b`).

Frozen-representation probes (never mixed with the likelihood readouts): fold-disjoint ridge probes of
burial and long-range contacts on final-layer states of an unseen-fold 3D panel, when the bundle holds one.
`ar` states are causal (each residue sees its left context only), which handicaps it on both probes.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
import functools
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import f as f_distribution
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from ..architectures.spec import BOS_TOKEN_ID, DEFAULT_MAX_SEQ_LEN, LN2, LOG2_20, MASK_TOKEN_ID
from ..core.io import sha256_file
from ..core.notation import load_infosd_json
from ..distributed_eval import (
    all_reduce_sum_f64,
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..memory_capacity.optimizers import set_optimizer_lr
from ..multimodal.data import compute_backbone_geom_features
from ..panmodal_arena.evaluation import _compute_full_domain_contact_p_at_l, _fit_contact_ridge_weights
from ..provenance import collect_runtime_provenance
from ..pure_sequence_flagship.training import build_nextgen_optimizer
from ..supply_demand.corpus import load_packed_split_npz
from ..supply_demand.evaluation import _deterministic_valid_mask
from ..supply_demand.objectives import (
    PackedSequenceStore,
    PreparedBatch,
    compute_objective_loss,
    encode_aa_sequence,
    prepare_ar_batch,
    prepare_objective_batch,
)
from ..supply_demand.training import (
    PREEMPT_EXIT_CODE,
    ActiveLease,
    DistributedContext,
    SharedLeaseManager,
    atomic_torch_save,
    compute_peak_lr,
    setup_distributed,
)
from .demand_supply_matrix import (
    BUNDLE_SCHEMA,
    CODE_ROOT,
    CONFIG_A_ID,
    CONFIG_B_ID,
    DEFAULT_EVAL_DRAWS,
    DEFAULT_UNIFIED_MASK_RATE,
    DROPOUT_SEED_OFFSET,
    POOLED_SCALE_BOOTSTRAP_NOTE,
    PUBLISHED_SIZING_REL_PATH,
    ProspectiveNaturalBundle,
    _RANDOM_SUPPLY_TAG_RE,
    _build_epoch_length_sorted_microbatches,
    _build_or_load_frozen_random_aa_store,
    _curve_seed_sd,
    _derive_fold_topology,
    _eval_autocast_ctx,
    _slice_store_to_npz,
    _tier_mean_draws,
    build_prospective_model,
    collect_aa20_split_masked_logits,
    count_prospective_parameters,
    evaluate_logits_at_fixed_temperature,
    load_published_demand_prior,
    load_random_supply_records,
    parse_nominal_params,
    solve_prospective_config_architecture,
    supply_constants_from_trajectories,
)

# The receipt writer of this branch (canonical keys, infra guard, atomic, `.sha256` sidecar). On `main` the
# same writer is `core.io.write_json_with_sha256`; this import is the one line to change at the merge.
from .demand_supply_matrix import atomic_write_canonical_infosd_json as write_json_with_sha256

EXPERIMENT: str = "three_objective_capacity_knee"
DESIGN_SCHEMA: str = "infosd_three_objective_capacity_knee_design"
QUEUE_SCHEMA: str = "infosd_three_objective_capacity_knee_queue"
RUN_RECEIPT_SCHEMA: str = "infosd_three_objective_capacity_knee_run"
CKPT_SCHEMA: str = "infosd_three_objective_capacity_knee_ckpt"
ANALYSIS_SCHEMA: str = "infosd_three_objective_capacity_knee_analysis"
DESIGN_REL_PATH: str = "configs/prospective_validation/three_objective_capacity_knee.json"

OBJECTIVES: tuple[str, ...] = ("ar", "mlm_15", "mdm")
# Objective id of `supply_demand.objectives` and of the backbone (`ar` selects causal attention).
TRAINING_OBJECTIVE: dict[str, str] = {"ar": "ar", "mlm_15": "mlm_15", "mdm": "oa_uniform"}
CORPUS_NATURAL: str = "natural"
CORPUS_RANDOM_POOL: str = "random_pool"
WAVES: tuple[str, ...] = (
    "core",
    "refinement",
    "random_pool",
    "deferred_seed",
    "second_corpus",
    "replication",
    "supply_configuration_b",
    "nested_corpus",
    "low_capacity",
    "nested_long_horizon",
    "source_corpus",
    "supply_at_knee_capacity",
    "batch_size_clock",
    "depth_matched_corpus",
)
# The supply comparison: the reference configuration against the demand matrix's Config B (two thirds of its
# parameters in sparse Engram tables), both under the one objective Config B is built for.
SUPPLY_COMPARISON_OBJECTIVE: str = "mlm_15"
CONFIG_RUN_ID_TAGS: dict[str, str] = {CONFIG_A_ID: "", CONFIG_B_ID: "_engram2x"}

# The demand matrix's readout seed and per-tier offsets, so `mlm_15` reproduces its three-tier readout.
EVAL_SEED: int = 20261209
TIER_SEED_OFFSETS: dict[str, int] = {"unseen_fold": 0, "unseen_homolog": 101, "train": 202}
MDM_ELBO_STRATA: int = 16
READOUT_LOSS: dict[str, str] = {
    "ar": "exact_causal_nll",
    "mlm_15": "masked_token_loss_15pct",
    "mdm": "elbo_stratified_mask_rates",
}
RANDOM_POOL_SEQ_LEN: int = 256

# Memory of a training pass. The activations kept for the backward pass grow with the token positions of the
# pass times `n_layers * (4 d_model + d_ff)` (CPU measurements of the 1M to 70M tiers agree within 10%), not
# with the parameter count. One 80 GiB GPU holds the 512-sequence step of the 2M and 4M tiers, 7,552 per
# position, and not that of the 8M tier, 13,440. With gradient checkpointing a pass keeps one sublayer's
# activations at a time: measured, the 150M tier at 64 sequences then holds a fifth of that 512-sequence step.
SINGLE_PASS_MAX_FOOTPRINT: int = 512 * 7_552
GRADIENT_CHECKPOINTING_MIN_ACTIVE_CORE: int = 100_000_000
RANDOM_POOL_READOUT_SEQUENCES: int = 4096

# Trajectory-epoch estimators, with the repository's existing definitions: `E_gen` is the first epoch at
# which `delta_h_shared_cal` reaches 90% of its run peak (pure-sequence flagship calibration), `E_mem` the
# first epoch at which `delta_h_individual` crosses 0.10 bits/res (multimodal write-dynamics fit).
E_GEN_PEAK_FRACTION: float = 0.90
E_MEM_INDIVIDUAL_BITS: float = 0.10
DEFAULT_BOOTSTRAP_DRAWS: int = 2000
DEFAULT_BOOTSTRAP_SEED: int = 20261210

# Frozen linear probes: the structure-diversity arm's definitions (`geom_intervention`).
PROBE_PANEL_META: str = "unseen_fold_contacts_meta.json"
PROBE_PANEL_NPZ: str = "unseen_fold_contacts.npz"
PROBE_CONTACT_MIN_SEP: int = 24
PROBE_CONTACT_CUTOFF_A: float = 8.0
PROBE_BURIAL_L2: float = 25.0
PROBE_CONTACT_L2: float = 50.0
PROBE_PAIRS_PER_TRAIN_DOMAIN: int = 512
PROBE_MIN_LENGTH: int = 25
PROBE_BURIAL_CHANNEL: int = 14  # non-local (|i - j| >= 6) contact density within 8 A


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _scale_slug(scale_id: str) -> str:
    return str(scale_id).strip().lower().replace(".", "p")


def _corpus_key(m_superfamilies: int, other_d_tokens: int = 0) -> str:
    """Name of a natural corpus in run ids and in the analysis: its M and, for another size of the compact
    corpus (its nested subsample, or the source corpus it is cut from), that corpus's target D."""
    return f"m{int(m_superfamilies)}" + (f"_d{int(other_d_tokens) / 1.0e6:g}m" if other_d_tokens else "")


def nested_corpus_dir(bundle_dir: Path | str, nested_d_tokens: int) -> Path:
    """Where the compact bundle keeps its nested subsample of `nested_d_tokens` residues, a bundle of its own."""
    return Path(bundle_dir) / f"nested_d{int(nested_d_tokens)}"


def load_source_bundle(bundle: ProspectiveNaturalBundle, source_bundle_dir: Path | str) -> ProspectiveNaturalBundle:
    """A corpus of another size the compact bundle's held-out sets also cover, verified against the compact bundle.

    Two bundles qualify: the fixed-D bundle the compact corpus was cut from, whose manifest is the one the
    compact corpus was subsampled under, so the compact training set is nested in its training set; and any
    other cut of that same bundle, such as the depth-matched corpus, which is a sibling of the compact corpus
    rather than its parent. Either way its unseen-homolog and unseen-fold files are byte for byte the compact
    bundle's, which is what puts every corpus of the sweep on one test set, and that is checked here for the
    compact bundle's every tier -- including the smallest, the common holdout a larger tier is also read on.
    """
    source = ProspectiveNaturalBundle(source_bundle_dir)
    cut_from = bundle.manifest["derived_from"]["source_bundle_manifest_sha256"]
    own = sha256_file(source.root / "bundle_manifest.json")
    sibling_cut_from = source.manifest.get("derived_from", {}).get("source_bundle_manifest_sha256")
    if own != cut_from and sibling_cut_from != cut_from:
        raise RuntimeError(f"{source.root} is neither the bundle that {bundle.root} was cut from nor another cut of it")
    if int(source.manifest["target_d_tokens"]) == int(bundle.manifest["target_d_tokens"]):
        raise RuntimeError(f"{source.root} holds D = {source.manifest['target_d_tokens']}, the compact corpus's own, not another size")
    held_out = {bundle.manifest["eval_unseen_fold"]["file"]: bundle.manifest["eval_unseen_fold"]["sha256"]}
    held_out.update({t["eval_unseen_homolog"]["file"]: t["eval_unseen_homolog"]["sha256"] for t in bundle.manifest["tiers"].values()})
    for name, digest in held_out.items():
        if sha256_file(source.splits_dir / name) != digest:
            raise RuntimeError(f"{source.root}: {name} is not the held-out set of {bundle.root}")
    return source


# --------------------------------------------------------------------------- #
# 1. Design, run specs and queue
# --------------------------------------------------------------------------- #


def random_pool_tokens(design: Mapping[str, Any], scale_id: str) -> int:
    """Tokens of the random pool of one capacity: `tokens_per_param` per target parameter, in whole sequences."""
    n_sequences = round(float(design["random_pool"]["tokens_per_param"]) * parse_nominal_params(scale_id)[1] / RANDOM_POOL_SEQ_LEN)
    return max(1, int(n_sequences)) * RANDOM_POOL_SEQ_LEN


def load_knee_design(design_json: Path | str | None = None) -> dict[str, Any]:
    """Load the sweep design (the one source of grids, seeds, horizons and cited supply receipts)."""
    path = Path(design_json) if design_json is not None else CODE_ROOT / DESIGN_REL_PATH
    design = json.loads(path.read_text(encoding="utf-8"))
    if design.get("schema") != DESIGN_SCHEMA:
        raise ValueError(f"{path}: expected schema {DESIGN_SCHEMA!r}, got {design.get('schema')!r}")
    unknown = sorted(set(design["objectives"]) - set(OBJECTIVES))
    if unknown:
        raise ValueError(f"{path}: unsupported objectives {unknown}; expected a subset of {OBJECTIVES}")
    corpora = {int(design["corpus"][key]) for key in ("m_superfamilies", "second_corpus_m_superfamilies")}
    for entry in design["replication"]:
        if int(entry["m_superfamilies"]) not in corpora or not set(entry["scales"]) <= set(design["objectives"]):
            raise ValueError(f"{path}: replication entry {entry} names a corpus or an objective outside the design")
    order = [str(w) for w in design["wave_order"]]
    if sorted(order) != sorted(WAVES):
        raise ValueError(f"{path}: wave_order {order} must name each of {WAVES} once")
    if design["supply_clock"]["reference_set"] not in design["prior_supply_receipts"]["sets"]:
        raise ValueError(f"{path}: supply_clock reference_set {design['supply_clock']['reference_set']!r} is not a cited set")
    at_knee = design["random_pool"]["at_knee_capacities"]
    clock_batch = design["random_pool"]["batch_size_clock"]
    if str(clock_batch["objective"]) not in design["objectives"]:
        raise ValueError(f"{path}: batch_size_clock objective {clock_batch['objective']!r} is outside the design")
    if str(clock_batch["scale"]) not in [str(s) for s in design["random_pool"]["scales"]]:
        raise ValueError(f"{path}: batch_size_clock scale {clock_batch['scale']!r} has no random-pool run to be read against")
    # The pinned leg exists to hold the learning rate at the rate of the run the triple is read against, so the
    # batch it is pinned to has to be that run's batch, and the other legs have to differ from it.
    if int(clock_batch["pin_learning_rate_to_batch_size"]) != int(design["training"]["global_batch_size"]):
        raise ValueError(f"{path}: batch_size_clock pins the learning rate to a batch no random-pool run used")
    if int(design["training"]["global_batch_size"]) in [int(b) for b in clock_batch["global_batch_sizes"]]:
        raise ValueError(f"{path}: batch_size_clock repeats the sweep's own batch, which the random_pool wave already runs")
    depth = design["depth_matched_corpus"]
    corpus = design["corpus"]
    if int(depth["m_superfamilies"]) not in corpora:
        raise ValueError(
            f"{path}: depth_matched_corpus M={depth['m_superfamilies']} is not a corpus of the design, so the compact "
            f"bundle's held-out sets do not cover it"
        )
    # This corpus exists to vary the family count with residues per superfamily held, so that a family-count
    # offset read at fixed corpus size, where four times the families is a quarter of the depth, has a
    # comparison that separates the two. Checked exactly, in integers: a drift here would leave the wave
    # running and no longer answering the question it was queued for.
    if int(depth["target_d_tokens"]) * int(corpus["m_superfamilies"]) != int(corpus["target_d_tokens"]) * int(depth["m_superfamilies"]):
        raise ValueError(
            f"{path}: depth_matched_corpus holds {int(depth['target_d_tokens']) / int(depth['m_superfamilies']):g} residues per "
            f"superfamily, not the compact corpus's {int(corpus['target_d_tokens']) / int(corpus['m_superfamilies']):g}"
        )
    # Every family count the queue runs must have its composition on record, accounting for every unit. A
    # composition stated as a matter of record is worth nothing if it can drift from the corpora it describes.
    pre_stated = int(design["pre_stated_horizon"]["epochs"])
    if pre_stated not in [int(e) for e in design["trajectory_epochs"]]:
        raise ValueError(
            f"{path}: pre_stated_horizon epoch {pre_stated} is not one of the queue's readout epochs, so no "
            f"receipt of this sweep reads it"
        )
    composition = design["nominal_diversity_composition"]["by_m_superfamilies"]
    for m_tier in sorted(corpora):
        counted = composition.get(str(m_tier))
        if counted is None:
            raise ValueError(f"{path}: nominal_diversity_composition records no composition for M = {m_tier}")
        total = sum(int(counted[kind]) for kind in NOMINAL_UNIT_KINDS)
        if total != m_tier:
            raise ValueError(
                f"{path}: nominal_diversity_composition for M = {m_tier} accounts for {total} units, not {m_tier}"
            )
    repeated = sorted({int(s) for s in design.get("low_capacity_extra_seeds", [])} & {int(s) for s in design["seeds"]})
    if repeated:
        raise ValueError(f"{path}: low_capacity_extra_seeds repeats the design's own seeds {repeated}")
    for name, scales in (
        ("source_corpus", design["source_corpus"]["scales"]),
        ("depth_matched_corpus", depth["scales"]),
        ("at_knee_capacities", at_knee["scales"]),
    ):
        outside = sorted(set(scales) - set(design["objectives"]))
        if outside:
            raise ValueError(f"{path}: {name} names objectives outside the design: {outside}")
    # One pool serves every at-knee capacity, so the pool has to hold enough residues for the largest of them:
    # sized for a smaller capacity it would cap supply per parameter at the pool's own entropy per parameter
    # and read out as a knee in capacity that is a property of the pool.
    pool_of_scale = str(at_knee["pool_of_scale"])
    if pool_of_scale not in [str(s) for s in design["random_pool"]["scales"]]:
        raise ValueError(f"{path}: at_knee_capacities pool_of_scale {pool_of_scale!r} is not one of the design's random-pool scales")
    oversized = sorted({str(s) for scales in at_knee["scales"].values() for s in scales if parse_nominal_params(str(s))[1] > parse_nominal_params(pool_of_scale)[1]})
    if oversized:
        raise ValueError(
            f"{path}: at_knee_capacities {oversized} hold more parameters than the {pool_of_scale} pool is sized for, so its "
            f"{design['random_pool']['tokens_per_param']} tokens per parameter cannot reveal their supply"
        )
    return design


@dataclass(frozen=True)
class KneeRunSpec:
    """One run: a corpus, an objective, a capacity, a seed and its own horizon."""

    run_id: str
    wave: str
    corpus: str
    objective: str
    scale_id: str
    target_p_total: int
    seed: int
    epochs: int
    trajectory_epochs: tuple[int, ...]
    world_size: int
    global_batch_size: int
    warmup_steps: int
    m_superfamilies: int = 0
    random_pool_tokens: int = 0
    optimizer: str = "muon"
    muon_lr: float = 0.02
    weight_decay: float = 0.01
    precision: str = "bf16"
    eval_draws: int = DEFAULT_EVAL_DRAWS
    config_id: str = CONFIG_A_ID
    nested_d_tokens: int = 0
    source_d_tokens: int = 0
    # The batch size whose learning rate this run takes, when that is not its own: `compute_peak_lr` scales the
    # peak rate with the batch, so a run that changes the batch alone would change the rate with it.
    peak_lr_from_batch_size: int = 0

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES:
            raise ValueError(f"{self.run_id}: unsupported objective {self.objective!r}")
        if self.config_id not in CONFIG_RUN_ID_TAGS or (
            self.config_id != CONFIG_A_ID and self.objective != SUPPLY_COMPARISON_OBJECTIVE
        ):
            raise ValueError(f"{self.run_id}: unsupported configuration {self.config_id!r} for objective {self.objective!r}")
        if self.wave not in WAVES:
            raise ValueError(f"{self.run_id}: unsupported wave {self.wave!r}")
        if self.peak_lr_from_batch_size and int(self.peak_lr_from_batch_size) < 1:
            raise ValueError(f"{self.run_id}: peak_lr_from_batch_size must be a batch size, got {self.peak_lr_from_batch_size}")
        if self.corpus == CORPUS_NATURAL:
            if int(self.m_superfamilies) < 2 or int(self.random_pool_tokens) != 0:
                raise ValueError(f"{self.run_id}: a natural run needs m_superfamilies and no random pool")
            if self.nested_d_tokens and self.source_d_tokens:
                raise ValueError(f"{self.run_id}: a run trains on the nested subsample or on the source corpus, not both")
        elif self.corpus == CORPUS_RANDOM_POOL:
            if int(self.random_pool_tokens) < RANDOM_POOL_SEQ_LEN or self.m_superfamilies or self.nested_d_tokens or self.source_d_tokens:
                raise ValueError(f"{self.run_id}: a random-pool run needs random_pool_tokens and no natural corpus")
        else:
            raise ValueError(f"{self.run_id}: unsupported corpus {self.corpus!r}")
        traj = tuple(int(e) for e in self.trajectory_epochs)
        if not traj or list(traj) != sorted(set(traj)) or traj[0] < 1 or traj[-1] != int(self.epochs):
            raise ValueError(
                f"{self.run_id}: trajectory_epochs must be increasing, positive and end at epochs={self.epochs}, got {traj}"
            )
        if int(self.world_size) < 1 or int(self.global_batch_size) % int(self.world_size) != 0:
            raise ValueError(f"{self.run_id}: global_batch_size must be a multiple of world_size")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["trajectory_epochs"] = [int(e) for e in self.trajectory_epochs]
        # The reference configuration and the compact corpus itself are not written: their specs, and the
        # config hash a run resumes under, are those of the runs made before the sweep held anything else.
        if self.config_id == CONFIG_A_ID:
            del out["config_id"]
        for optional in ("nested_d_tokens", "source_d_tokens", "peak_lr_from_batch_size"):
            if not out[optional]:
                del out[optional]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KneeRunSpec:
        return cls(**{**data, "trajectory_epochs": tuple(int(e) for e in data["trajectory_epochs"])})


def _horizon(base: Mapping[str, Any], objective: str, target_params: int) -> tuple[int, tuple[int, ...]]:
    """`(epochs, trajectory_epochs)` of one objective and capacity on a corpus, from the design or the section of
    it that gives the corpus its horizon: the default one, or the extended one given to the objective up to a capacity."""
    epochs = int(base["epochs"])
    trajectory = [int(e) for e in base["trajectory_epochs"]]
    for ext in base.get("extended_horizons", []):
        if ext["objective"] == objective and int(target_params) <= int(ext["max_target_params"]):
            epochs = int(ext["epochs"])
            trajectory = sorted(set(trajectory) | {int(e) for e in ext["extra_trajectory_epochs"]} | {epochs})
    return epochs, tuple(e for e in trajectory if e <= epochs)


def build_knee_queue(
    design: Mapping[str, Any],
    *,
    m_superfamilies: int,
    second_corpus_m: int | None = None,
) -> list[KneeRunSpec]:
    """All run specs in queue order.

    Waves, queued in the design's `wave_order`: the core grid, the refinement half-steps (first seed), the
    random-pool memorization runs, the deferred second seed of the most expensive tiers, optionally the core
    grid (first seed) on a second corpus, the design's `replication` entries (seeds and, per objective,
    tiers on one corpus of this queue; a run another wave already queues is not repeated), and
    `supply_configuration_b`: Config B under `SUPPLY_COMPARISON_OBJECTIVE` wherever the reference configuration
    runs that objective on the first corpus (random pool; core grid at every seed; half-steps at the first);
    `low_capacity`: the design's `low_capacity_scales`, capacities under the core grid for an objective whose
    knee fell below it, at every seed on every corpus of this queue; and the first corpus's nested subsample,
    at the capacities and the horizons the design gives it, at every seed where a run takes one GPU and at the
    first seed otherwise: `nested_corpus` for the objectives on its default horizon and `nested_long_horizon`
    for those it gives an extended one. The random-pool wave holds the design's scales in the order it lists
    them (first seed, the first corpus's horizons) and, for `nested_horizon_scales`, a pair of runs at the last
    seed on the nested corpus's horizons that differ only in the warmup: the sweep's own and
    `warmup_control_steps`. `source_corpus`: the design's capacities on the corpus the first one is cut from
    (`KneeRunSpec.source_d_tokens`), on that corpus's own horizon, seeds as on the nested corpus.
    `low_capacity`: the capacities below the core grid, on both corpora, at `seeds` and
    `low_capacity_extra_seeds`. `depth_matched_corpus`: the design's capacities at its own M on a cut of the
    source corpus whose residues per superfamily are the compact corpus's (`KneeRunSpec.source_d_tokens`, its
    own horizon), the extra seeds at the low capacities alone. Read against the compact corpus at matched
    capacity it varies family count with depth held, where `low_capacity` and `second_corpus` vary family count
    with the corpus size held and so also quarter the depth.
    `supply_at_knee_capacity`: random-pool runs at the capacities where knees appear, all on the pool of one
    scale (`at_knee_capacities.pool_of_scale`, first seed: the pool that scale's own run memorizes), so that
    supply per parameter is read against capacity on one pool and one clock. `batch_size_clock`: the same
    objective, capacity, pool and seed as that capacity's own `random_pool` run at every other
    `batch_size_clock.global_batch_sizes`, twice -- once at the peak learning rate its own batch earns and once
    at the rate pinned to `pin_learning_rate_to_batch_size`, the `random_pool` run's batch. Read against that
    run, the triple separates passes over the pool from tokens per optimizer step, the learning rate held.
    Within a natural wave: first seed
    before second, small capacities first, objectives interleaved, so that every objective's curve fills from
    the small end. A worker leases only specs of its own world size, so single-GPU and 8-GPU workers drain
    disjoint parts of one queue.
    """
    objectives = [str(o) for o in design["objectives"]]
    seeds = [int(s) for s in design["seeds"]]
    training = design["training"]
    single_gpu_max = int(design["single_gpu_max_params"])
    deferred = {str(s) for s in design.get("deferred_second_seed_scales", [])}
    extra_low = {str(k): [str(s) for s in v] for k, v in design.get("extra_low_scales", {}).items()}
    low = {str(o): [str(s) for s in scales] for o, scales in design.get("low_capacity_scales", {}).items()}
    # The capacities the family-count offset is read at carry more seeds than the rest of the sweep: two is a
    # count of run pairings and not a test, and these runs are minutes each.
    low_seeds = [*seeds, *(int(s) for s in design.get("low_capacity_extra_seeds", []))]

    def _spec(
        wave: str,
        corpus: str,
        objective: str,
        scale_id: str,
        seed: int,
        m: int,
        pool_tokens: int,
        config_id: str,
        *,
        nested_d: int = 0,
        source_d: int = 0,
        nested_horizon: bool = False,
        warmup_control_steps: int | None = None,
        pool_of_scale: str | None = None,
        global_batch_size: int | None = None,
        peak_lr_from_batch_size: int = 0,
        horizon: Mapping[str, Any] | None = None,
    ) -> KneeRunSpec:
        _, target = parse_nominal_params(scale_id)
        base = (
            horizon
            if horizon is not None
            else design["source_corpus"] if source_d else design["nested_corpus"] if nested_d or nested_horizon else design
        )
        epochs, trajectory = _horizon(base, objective, target)
        where = _corpus_key(m, nested_d or source_d) if corpus == CORPUS_NATURAL else CORPUS_RANDOM_POOL
        tag = "" if warmup_control_steps is None else f"_warmup{int(warmup_control_steps)}"
        tag += "" if pool_of_scale is None else f"_on_{_scale_slug(pool_of_scale)}_pool"
        tag += "" if global_batch_size is None else f"_batch{int(global_batch_size)}"
        tag += "" if not peak_lr_from_batch_size else f"_lr_at_batch{int(peak_lr_from_batch_size)}"
        return KneeRunSpec(
            run_id=f"knee_{where}_{objective}{CONFIG_RUN_ID_TAGS[config_id]}_{_scale_slug(scale_id)}{tag}_seed{seed}",
            wave=wave,
            corpus=corpus,
            objective=objective,
            scale_id=str(scale_id),
            target_p_total=int(target),
            seed=int(seed),
            epochs=epochs,
            trajectory_epochs=trajectory,
            world_size=1 if target <= single_gpu_max else int(training["multi_gpu_world_size"]),
            global_batch_size=int(training["global_batch_size"] if global_batch_size is None else global_batch_size),
            warmup_steps=int(training["warmup_steps"] if warmup_control_steps is None else warmup_control_steps),
            m_superfamilies=int(m),
            random_pool_tokens=int(pool_tokens),
            optimizer=str(training["optimizer"]),
            muon_lr=float(training["muon_lr"]),
            weight_decay=float(training["weight_decay"]),
            precision=str(training["precision"]),
            eval_draws=int(training["eval_draws"]),
            config_id=config_id,
            nested_d_tokens=int(nested_d),
            source_d_tokens=int(source_d),
            peak_lr_from_batch_size=int(peak_lr_from_batch_size),
        )

    def _second_seed_on_one_gpu(scale_id: str, seed_idx: int) -> bool:
        return seed_idx == 0 or parse_nominal_params(scale_id)[1] <= single_gpu_max

    def _natural(
        wave: str,
        scales: Mapping[str, Sequence[str]],
        wave_seeds: Sequence[int],
        m: int,
        keep: Callable[[str, int], bool] = lambda s, i: True,
        config_id: str = CONFIG_A_ID,
        nested_d: int = 0,
        source_d: int = 0,
        horizon: Mapping[str, Any] | None = None,
    ) -> list[KneeRunSpec]:
        cells = []
        for seed_idx, seed in enumerate(wave_seeds):
            for obj_idx, objective in enumerate(objectives):
                for scale_id in scales.get(objective, []):
                    if keep(scale_id, seed_idx):
                        spec = _spec(
                            wave, CORPUS_NATURAL, objective, str(scale_id), seed, m, 0, config_id,
                            nested_d=nested_d, source_d=source_d, horizon=horizon,
                        )  # fmt: skip
                        cells.append(((seed_idx, spec.target_p_total, obj_idx), spec))
        return [spec for _, spec in sorted(cells, key=lambda c: c[0])]

    pool = design["random_pool"]

    def _random_pool(
        wave: str,
        pool_objectives: Sequence[str],
        config_id: str = CONFIG_A_ID,
        *,
        scales: Sequence[str] = pool["scales"],
        seed: int = seeds[0],
        nested_horizon: bool = False,
        warmup_control_steps: int | None = None,
    ) -> list[KneeRunSpec]:
        return [
            _spec(
                wave, CORPUS_RANDOM_POOL, objective, str(scale_id), seed, 0, random_pool_tokens(design, scale_id), config_id,
                nested_horizon=nested_horizon, warmup_control_steps=warmup_control_steps,
            )
            for scale_id in scales
            for objective in pool_objectives
        ]

    m = int(m_superfamilies)
    core = {o: [str(s) for s in design["core_scales"]] + extra_low.get(o, []) for o in objectives}
    waves: dict[str, list[KneeRunSpec]] = {
        "core": _natural("core", core, seeds, m, lambda s, i: not (i > 0 and s in deferred)),
        "refinement": _natural("refinement", dict.fromkeys(objectives, design["refinement_scales"]), seeds[:1], m),
    }
    at_nested_horizon = {"scales": pool["nested_horizon_scales"], "seed": seeds[-1], "nested_horizon": True}
    waves["random_pool"] = [
        *_random_pool("random_pool", objectives),
        *_random_pool("random_pool", objectives, **at_nested_horizon),
        *_random_pool("random_pool", objectives, **at_nested_horizon, warmup_control_steps=int(pool["warmup_control_steps"])),
    ]
    waves["deferred_seed"] = _natural("deferred_seed", core, seeds, m, lambda s, i: i > 0 and s in deferred)
    compared = [o for o in objectives if o == SUPPLY_COMPARISON_OBJECTIVE]
    waves["supply_configuration_b"] = [
        *_random_pool("supply_configuration_b", compared, config_id=CONFIG_B_ID),
        *_natural(
            "supply_configuration_b",
            {o: [*core[o], *(str(s) for s in design["refinement_scales"])] for o in compared},
            seeds,
            m,
            lambda s, i: i == 0 or s in core[SUPPLY_COMPARISON_OBJECTIVE],
            config_id=CONFIG_B_ID,
        ),
    ]
    nested = design["nested_corpus"]
    long_horizon = {str(ext["objective"]) for ext in nested.get("extended_horizons", [])}
    for wave, members in (
        ("nested_corpus", [o for o in objectives if o not in long_horizon]),
        ("nested_long_horizon", [o for o in objectives if o in long_horizon]),
    ):
        waves[wave] = _natural(
            wave,
            {o: [*nested["scales"], *nested.get("extra_scales", {}).get(o, [])] for o in members},
            seeds,
            m,
            _second_seed_on_one_gpu,
            nested_d=int(nested["target_d_tokens"]),
        )
    source = design["source_corpus"]
    waves["source_corpus"] = _natural(
        "source_corpus", source["scales"], seeds, m, _second_seed_on_one_gpu, source_d=int(source["target_d_tokens"])
    )
    clock_batch = pool["batch_size_clock"]
    waves["batch_size_clock"] = [
        _spec(
            "batch_size_clock", CORPUS_RANDOM_POOL, str(clock_batch["objective"]), str(clock_batch["scale"]), seeds[0], 0,
            random_pool_tokens(design, str(clock_batch["scale"])), CONFIG_A_ID, global_batch_size=int(batch_size),
            peak_lr_from_batch_size=int(pinned),
        )
        for batch_size in clock_batch["global_batch_sizes"]
        for pinned in (0, int(clock_batch["pin_learning_rate_to_batch_size"]))
    ]  # fmt: skip
    at_knee = pool["at_knee_capacities"]
    waves["supply_at_knee_capacity"] = sorted(
        (
            _spec(
                "supply_at_knee_capacity", CORPUS_RANDOM_POOL, objective, str(scale_id), seeds[0], 0,
                random_pool_tokens(design, at_knee["pool_of_scale"]), CONFIG_A_ID, pool_of_scale=str(at_knee["pool_of_scale"]),
            )
            for objective in objectives
            for scale_id in at_knee["scales"].get(objective, [])
        ),
        key=lambda spec: (spec.target_p_total, objectives.index(spec.objective)),
    )  # fmt: skip
    if second_corpus_m is not None:
        waves["second_corpus"] = _natural("second_corpus", core, seeds[:1], int(second_corpus_m))
    waves["low_capacity"] = [
        spec
        for corpus_m in (m, second_corpus_m)
        if corpus_m is not None
        for spec in _natural("low_capacity", low, low_seeds, int(corpus_m))
    ]
    depth = design["depth_matched_corpus"]
    at_low_capacity = {s for scales in low.values() for s in scales}
    if int(depth["m_superfamilies"]) in {m, second_corpus_m}:  # its family count has to be one this queue runs
        waves["depth_matched_corpus"] = _natural(
            "depth_matched_corpus",
            depth["scales"],
            low_seeds,
            int(depth["m_superfamilies"]),
            lambda s, i: i < len(seeds) or s in at_low_capacity,
            source_d=int(depth["target_d_tokens"]),
            horizon=depth,
        )
    run_ids = [spec.run_id for wave in waves.values() for spec in wave]
    queued = set(run_ids)
    if len(queued) != len(run_ids):
        raise RuntimeError("Duplicate run ids in the queue")
    waves["replication"] = []
    for entry in design["replication"]:
        entry_m = int(entry["m_superfamilies"])
        if entry_m not in (m, second_corpus_m):
            continue  # the second corpus is not part of this queue
        for spec in _natural("replication", entry["scales"], [int(s) for s in entry["seeds"]], entry_m):
            if spec.run_id not in queued:
                queued.add(spec.run_id)
                waves["replication"].append(spec)
    return [spec for wave in design["wave_order"] for spec in waves.get(wave, [])]


def write_knee_queue(
    specs: Sequence[KneeRunSpec], queue_json: Path | str, *, design: Mapping[str, Any], drop_specs: bool = False
) -> dict[str, Any]:
    """Write the queue; over an existing queue, without disturbing the runs of its output directory.

    A run is found by its run id and resumes only under an identical spec, so a rebuild may add and reorder
    specs and never alters one. It drops queued specs only with `drop_specs`: a dropped spec
    (`dropped_run_ids`) is no longer started or resumed, and what it has written (a finished or a running
    receipt) stays as data for the analysis.
    """
    path = Path(queue_json)
    dropped: list[str] = []
    if path.is_file():
        rebuilt = {spec.run_id: spec.to_dict() for spec in specs}
        previous = json.loads(path.read_text(encoding="utf-8"))["specs"]
        altered = sorted(item["run_id"] for item in previous if rebuilt.get(item["run_id"], item) != item)
        if altered:
            raise RuntimeError(f"{path}: this design alters {len(altered)} queued specs, for example {altered[:3]}")
        dropped = [item["run_id"] for item in previous if item["run_id"] not in rebuilt]
        if dropped and not drop_specs:
            raise RuntimeError(f"{path}: this design drops {len(dropped)} queued specs, for example {dropped[:3]}")
    by_wave: dict[str, int] = defaultdict(int)
    for spec in specs:
        by_wave[f"{spec.wave}_world_size_{spec.world_size}"] += 1
    doc = {
        "schema": QUEUE_SCHEMA,
        "experiment": EXPERIMENT,
        "created_at_utc": _now_utc(),
        "design": dict(design),
        "n_specs": len(specs),
        "n_specs_by_wave_and_world_size": dict(sorted(by_wave.items())),
        "dropped_run_ids": dropped,
        "specs": [spec.to_dict() for spec in specs],
    }
    write_json_with_sha256(path, doc)
    return doc


# --------------------------------------------------------------------------- #
# 2. Compact corpus: a seeded subsample of a fixed-D demand bundle
# --------------------------------------------------------------------------- #


def _sequence_digests(store: PackedSequenceStore) -> set[bytes]:
    view = memoryview(store.tokens_flat)
    off = store.offsets
    return {
        hashlib.blake2b(view[int(off[i]) : int(off[i + 1])], digest_size=16).digest()
        for i in range(store.n_sequences)
    }


def _topologies(meta: Mapping[str, np.ndarray]) -> set[str]:
    return {_derive_fold_topology(str(h), str(t)) for h, t in zip(meta["cath_h"], meta["cath_t"])} - {""}


def _copy_identical(src: Path, dst: Path) -> str:
    """Copy a held-out file byte for byte and return the digest both copies share."""
    shutil.copyfile(src, dst)
    digest = sha256_file(dst)
    if digest != sha256_file(src):
        raise RuntimeError(f"Copy of {src} to {dst} is not byte-identical")
    return digest


def proportional_superfamily_subsample(
    lengths: np.ndarray,
    superfamilies: Sequence[str],
    target_tokens: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sorted indices of a subsample that keeps every superfamily at the corpus-wide token fraction.

    Each superfamily keeps a seeded random prefix of its sequences whose residue count is nearest to its
    quota (its residues times `target_tokens / total`, plus the remainder carried from the previous
    superfamily), and never fewer than one sequence, so the total lands within one sequence of the target.
    """
    total = int(np.asarray(lengths, dtype=np.int64).sum())
    if not 0 < int(target_tokens) < total:
        raise ValueError(f"target_tokens must lie in (0, {total}), got {target_tokens}")
    fraction = float(target_tokens) / float(total)
    members: dict[str, list[int]] = defaultdict(list)
    for idx, fam in enumerate(superfamilies):
        members[str(fam)].append(idx)
    selected: list[int] = []
    carry = 0.0
    for fam in sorted(members):
        idx = np.asarray(members[fam], dtype=np.int64)
        order = idx[rng.permutation(idx.size)]
        cum = np.cumsum(np.asarray(lengths, dtype=np.int64)[order])
        quota = fraction * float(cum[-1]) + carry
        keep = int(np.argmin(np.abs(cum.astype(np.float64) - quota))) + 1
        selected.extend(int(i) for i in order[:keep])
        carry = quota - float(cum[keep - 1])
    return np.sort(np.asarray(selected, dtype=np.int64))


def load_probe_panel(panel_dir: Path | str) -> list[dict[str, Any]]:
    """Unseen-fold 3D domains (`sequence`, `cath_topology`, `cb_coords`, `cb_mask`) of a contact panel directory."""
    root = Path(panel_dir)
    meta = json.loads((root / PROBE_PANEL_META).read_text(encoding="utf-8"))
    with np.load(root / PROBE_PANEL_NPZ, allow_pickle=False) as data:
        return [
            {
                **entry,
                "cb_coords": np.asarray(data[f"cb_{entry['domain_id']}"], dtype=np.float32),
                "cb_mask": np.asarray(data[f"mask_{entry['domain_id']}"], dtype=np.bool_),
            }
            for entry in meta["domains"]
        ]


def _write_leak_filtered_probe_panel(
    panel_dir: Path,
    out_dir: Path,
    *,
    train_superfamilies: set[str],
    train_topologies: set[str],
    train_digests: set[bytes],
) -> dict[str, Any]:
    """Keep the panel domains that are unseen folds for this training set; write them under `out_dir`."""
    kept: list[dict[str, Any]] = []
    dropped: dict[str, int] = defaultdict(int)
    domains = load_probe_panel(panel_dir)
    for dom in domains:
        superfamily = str(dom.get("cath_superfamily", "")).strip()
        topology = _derive_fold_topology(superfamily, str(dom.get("cath_topology", "")))
        try:
            tokens = encode_aa_sequence(str(dom["sequence"]))
        except ValueError:
            dropped["non_canonical_residue"] += 1
            continue
        if not topology:
            dropped["no_topology_annotation"] += 1
        elif topology in train_topologies:
            dropped["topology_in_training_set"] += 1
        elif superfamily in train_superfamilies:
            dropped["superfamily_in_training_set"] += 1
        elif hashlib.blake2b(tokens.tobytes(), digest_size=16).digest() in train_digests:
            dropped["sequence_in_training_set"] += 1
        elif int(tokens.size) < PROBE_MIN_LENGTH:
            dropped["shorter_than_probe_minimum"] += 1
        else:
            kept.append({**dom, "cath_topology": topology})
    n_topologies = len({d["cath_topology"] for d in kept})
    if n_topologies < 2:
        raise RuntimeError(
            f"{panel_dir}: {len(kept)} of {len(domains)} probe domains in {n_topologies} topologies remain after "
            f"the leak filter (dropped: {dict(dropped)}); fold-disjoint probes need two unseen topologies"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for dom in kept:
        arrays[f"cb_{dom['domain_id']}"] = dom["cb_coords"]
        arrays[f"mask_{dom['domain_id']}"] = dom["cb_mask"]
    np.savez_compressed(out_dir / PROBE_PANEL_NPZ, **arrays)
    entries = [{k: v for k, v in dom.items() if k not in ("cb_coords", "cb_mask")} for dom in kept]
    meta_sha = write_json_with_sha256(
        out_dir / PROBE_PANEL_META,
        {"schema": "stage2_unseen_fold_contacts", "n_domains": len(entries), "npz_file": PROBE_PANEL_NPZ, "domains": entries},
    )
    return {
        "leak_filter": "CATH topology, CATH superfamily and exact sequence absent from every training tier of this bundle",
        "source_meta_sha256": sha256_file(panel_dir / PROBE_PANEL_META),
        "source_npz_sha256": sha256_file(panel_dir / PROBE_PANEL_NPZ),
        "n_source_domains": len(domains),
        "n_domains": len(kept),
        "n_distinct_topologies": n_topologies,
        "dropped": dict(sorted(dropped.items())),
        "meta_sha256": meta_sha,
        "npz_sha256": sha256_file(out_dir / PROBE_PANEL_NPZ),
    }


def subsample_demand_bundle(
    source_bundle_dir: Path | str,
    output_bundle_dir: Path | str,
    *,
    m_tiers: Sequence[int],
    target_d_tokens: int,
    seed: int,
    n_train_eval: int = 1024,
    probe_panel_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Cut a fixed-D demand bundle down to `target_d_tokens` training residues per M tier.

    Per tier the training set is subsampled proportionally within every superfamily
    (`proportional_superfamily_subsample`) and the train-tier evaluation set is redrawn from the subsample.
    The unseen-homolog and unseen-fold sets are copied byte for byte. The subsample is a subset of the
    source training set, so the source's zero leakage carries over; exact-sequence and fold-topology
    disjointness from the held-out sets is verified again and any violation raises. An optional
    unseen-fold 3D panel is leak-filtered against the largest tier's training set and stored under `probes/`.
    """
    source = ProspectiveNaturalBundle(source_bundle_dir)
    out_dir = Path(output_bundle_dir).resolve()
    if out_dir == source.root:
        raise ValueError("output_bundle_dir must differ from source_bundle_dir")
    splits = out_dir / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    tiers_sorted = sorted({int(m) for m in m_tiers})

    fold_file = "eval_unseen_fold.npz"
    fold_sha = _copy_identical(source.splits_dir / fold_file, splits / fold_file)
    fold_store, fold_meta = load_packed_split_npz(splits / fold_file)
    fold_digests = _sequence_digests(fold_store)
    fold_topologies = _topologies(fold_meta)

    tiers: dict[str, Any] = {}
    train_superfamilies: set[str] = set()
    train_topologies: set[str] = set()
    train_digests: set[bytes] = set()
    for m in tiers_sorted:
        src_store, src_meta = load_packed_split_npz(source.splits_dir / f"train_M{m}.npz")
        rng = np.random.default_rng([int(seed), int(m)])
        keep = proportional_superfamily_subsample(src_store.lengths, src_meta["cath_h"], int(target_d_tokens), rng)
        train_summary = _slice_store_to_npz(splits / f"train_M{m}.npz", src_store, src_meta, keep)
        eval_pick = keep if keep.size <= int(n_train_eval) else np.sort(rng.choice(keep, size=int(n_train_eval), replace=False))
        eval_summary = _slice_store_to_npz(splits / f"eval_train_M{m}.npz", src_store, src_meta, eval_pick)
        hom_file = f"eval_unseen_homolog_M{m}.npz"
        hom_sha = _copy_identical(source.splits_dir / hom_file, splits / hom_file)

        sub_store, sub_meta = load_packed_split_npz(splits / f"train_M{m}.npz")
        hom_store, _ = load_packed_split_npz(splits / hom_file)
        digests = _sequence_digests(sub_store)
        topologies = _topologies(sub_meta)
        leakage = {
            "train_sequences_in_unseen_homolog": len(digests & _sequence_digests(hom_store)),
            "train_sequences_in_unseen_fold": len(digests & fold_digests),
            "train_topologies_in_unseen_fold": len(topologies & fold_topologies),
        }
        if any(leakage.values()):
            raise RuntimeError(f"M={m}: the subsample overlaps the held-out tiers: {leakage}")

        src_fams = np.asarray(src_meta["cath_h"], dtype=str)
        per_family: dict[str, dict[str, int]] = {}
        for fam in sorted(set(src_fams.tolist())):
            in_src = src_fams == fam
            in_sub = in_src[keep]
            per_family[fam] = {
                "n_sequences": int(in_sub.sum()),
                "residues": int(src_store.lengths[keep][in_sub].sum()),
                "source_n_sequences": int(in_src.sum()),
                "source_residues": int(src_store.lengths[in_src].sum()),
            }
        if min(v["n_sequences"] for v in per_family.values()) < 1:
            raise RuntimeError(f"M={m}: a superfamily lost all its sequences")
        train_superfamilies |= set(per_family)
        train_topologies |= topologies
        train_digests |= digests
        tiers[str(m)] = {
            "m_superfamilies": int(m),
            "n_superfamilies": len(per_family),
            "target_d_tokens": int(target_d_tokens),
            "realized_d_tokens": int(train_summary["total_tokens"]),
            "source_realized_d_tokens": int(src_store.total_tokens),
            "train": train_summary,
            "eval_train": eval_summary,
            "eval_unseen_homolog": {"file": hom_file, "sha256": hom_sha, "identical_to_source": True},
            "leakage_audit": leakage,
            "per_superfamily": per_family,
        }

    manifest = {
        "schema": BUNDLE_SCHEMA,
        "created_at_utc": _now_utc(),
        "experiment": EXPERIMENT,
        "derived_from": {
            "source_bundle_manifest_sha256": sha256_file(source.root / "bundle_manifest.json"),
            "source_seed": source.manifest.get("seed"),
            "source_target_d_tokens": source.manifest.get("target_d_tokens"),
            "rule": (
                "proportional within-superfamily subsample of the source training set; unseen-homolog and "
                "unseen-fold sets byte-identical to the source; train-tier evaluation set redrawn from the subsample"
            ),
        },
        "seed": int(seed),
        "target_d_tokens": int(target_d_tokens),
        "all_m_tiers": tiers_sorted,
        "eval_unseen_fold": {"file": fold_file, "sha256": fold_sha, "identical_to_source": True},
        "tiers": tiers,
        "probe_panel": (
            _write_leak_filtered_probe_panel(
                Path(probe_panel_dir),
                out_dir / "probes",
                train_superfamilies=train_superfamilies,
                train_topologies=train_topologies,
                train_digests=train_digests,
            )
            if probe_panel_dir is not None
            else None
        ),
    }
    write_json_with_sha256(out_dir / "bundle_manifest.json", manifest)
    return manifest


def subsample_nested_corpus(bundle_dir: Path | str, design: Mapping[str, Any]) -> dict[str, Any]:
    """Cut the design's nested corpus out of the compact bundle, as a bundle of its own inside it.

    The compact bundle's first tier is the source of `subsample_demand_bundle`, so the nested training set is a
    per-superfamily subsample of the compact one and the held-out sets are the compact bundle's, audited
    again. The probe panel is the compact bundle's too: filtered against a training set, it stays whole
    against a subset. Being the only tier of its bundle, the nested corpus is read out on the unseen homologs
    it shares with the corpus it is nested in.
    """
    nested, root = design["nested_corpus"], Path(bundle_dir)
    return subsample_demand_bundle(
        root,
        nested_corpus_dir(root, nested["target_d_tokens"]),
        m_tiers=[int(design["corpus"]["m_superfamilies"])],
        target_d_tokens=int(nested["target_d_tokens"]),
        seed=int(nested["subsample_seed"]),
        n_train_eval=int(design["corpus"]["n_train_eval"]),
        probe_panel_dir=root / "probes" if (root / "probes" / PROBE_PANEL_META).is_file() else None,
    )


# --------------------------------------------------------------------------- #
# 3. Likelihood readouts (each objective's own loss) and frozen-representation probes
# --------------------------------------------------------------------------- #


@torch.no_grad()
def collect_objective_logits(
    model: nn.Module,
    store: PackedSequenceStore,
    *,
    objective: str,
    batch_size: int,
    precision: str,
    eval_seed: int,
    n_draws: int = DEFAULT_EVAL_DRAWS,
    rank: int | None = None,
    world_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Local `(log_probs [N, 20], targets [N], weights [N], meta)` of one tier under the objective's own loss.

    The weighted mean cross-entropy of the rows is the tier loss in nats/res: `ar` scores every residue once
    (weight 1); `mlm_15` is the demand matrix's collector unchanged; `mdm` scores `MDM_ELBO_STRATA` masks per
    sequence, stratum `s` masking `m = floor(u L) + 1` residues with `u` in `[s / S, (s + 1) / S)`, each
    masked residue weighted `L / (m S)`, which is the stratified estimate of the ELBO.
    """
    if objective == "mlm_15":
        return collect_aa20_split_masked_logits(
            model,
            store,
            batch_size=batch_size,
            precision=precision,
            n_draws=n_draws,
            eval_seed=eval_seed,
            mask_rate=DEFAULT_UNIFIED_MASK_RATE,
            rank=rank,
            world_size=world_size,
        )
    if objective not in ("ar", "mdm"):
        raise ValueError(f"Unsupported objective {objective!r}")
    if store.n_sequences == 0:
        raise ValueError("Cannot evaluate an empty store")
    ctx = resolve_eval_dist_context(rank, world_size)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    autocast = _eval_autocast_ctx(device, precision)
    order = np.argsort(store.lengths, kind="mergesort")
    batches = stripe_canonical_batches(
        build_canonical_batches(store.n_sequences, batch_size, order_idx=order), ctx.rank, ctx.world_size
    )
    rows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    local = [0.0, 0.0, 0.0]  # residues, correct, scored

    def _emit(logits: torch.Tensor, tokens: torch.Tensor, scored: torch.Tensor, row_weight: torch.Tensor) -> None:
        log_probs = F.log_softmax(logits[scored].float(), dim=-1)
        targets = tokens[scored].long()
        weights = row_weight.to(dtype=torch.float32).unsqueeze(1).expand_as(tokens)[scored]
        local[1] += float((log_probs.argmax(dim=-1) == targets).sum().item())
        local[2] += float(targets.numel())
        rows.append((log_probs.cpu(), targets.cpu(), weights.cpu()))

    try:
        for cb in batches:
            tokens, lengths = store.collate_indices(cb.indices, device=device, pad_to_multiple=8)
            local[0] += float(lengths.sum().item())
            if objective == "ar":
                prep = prepare_ar_batch(tokens, lengths)
                with autocast:
                    logits = model(prep.input_ids, prep.attention_mask, right_padded=True)
                _emit(logits, tokens, prep.loss_mask, torch.ones_like(lengths))
                continue
            max_len = int(tokens.shape[1])
            g_idx = torch.from_numpy(cb.indices).to(device=device, dtype=torch.int64)
            valid = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
            n_strata = MDM_ELBO_STRATA
            for s in range(n_strata):
                offset = torch.remainder(g_idx + 7 * s, n_strata).to(dtype=torch.float64)
                u = (float(s) + (offset + 0.5) / float(n_strata)) / float(n_strata)
                n_mask = torch.floor(u * lengths.to(dtype=torch.float64)).to(dtype=torch.int64) + 1
                n_mask = torch.minimum(n_mask, lengths.to(dtype=torch.int64))
                mask = _deterministic_valid_mask(g_idx, lengths, n_mask, max_len, draw_idx=s, eval_seed=int(eval_seed))
                with autocast:
                    logits = model(torch.where(mask, MASK_TOKEN_ID, tokens), valid, right_padded=True)
                _emit(logits, tokens, mask, lengths.to(dtype=torch.float32) / (n_mask.to(dtype=torch.float32) * n_strata))
    finally:
        if was_training:
            model.train()

    red = all_reduce_sum_f64(local, device=device, is_distributed=ctx.is_distributed)
    meta = {
        "n_sequences": int(store.n_sequences),
        "total_residues": int(round(float(red[0]))),
        "token_accuracy": float(red[1]) / max(1.0, float(red[2])),
        "n_positions_scored": int(round(float(red[2]))),
    }
    if not rows:
        return torch.empty((0, 20)), torch.empty((0,), dtype=torch.long), torch.empty((0,)), meta
    return (
        torch.cat([r[0] for r in rows], dim=0),
        torch.cat([r[1] for r in rows], dim=0),
        torch.cat([r[2] for r in rows], dim=0),
        meta,
    )


@torch.no_grad()
def evaluate_three_tier_objective_readout(
    model: nn.Module,
    *,
    objective: str,
    eval_train_store: PackedSequenceStore,
    unseen_homolog_store: PackedSequenceStore,
    unseen_fold_store: PackedSequenceStore,
    batch_size: int,
    precision: str,
    n_draws: int = DEFAULT_EVAL_DRAWS,
    rank: int | None = None,
    world_size: int | None = None,
    common_homolog_store: PackedSequenceStore | None = None,
) -> dict[str, Any]:
    """Three-tier readout of the objective's own loss (`bits/res`); the module docstring defines every gain.

    The temperature `T_F*` is fitted on the unseen-fold tier only and applied to the other two tiers, as in
    the demand matrix's readout, which this reproduces exactly for `mlm_15`. With `common_homolog_store`
    (the unseen homologs of another M tier's superfamilies) the homolog tier is read out a second time on that
    set under the same masks and the same `T_F*` (`common_holdout`), so that corpora of different M are
    compared on one test set.
    """
    ctx = resolve_eval_dist_context(rank, world_size)
    device = next(model.parameters()).device
    dist_kw: dict[str, Any] = {"device": device, "is_distributed": ctx.is_distributed}

    def _collect(store: PackedSequenceStore, tier: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        return collect_objective_logits(
            model,
            store,
            objective=objective,
            batch_size=batch_size,
            precision=precision,
            eval_seed=EVAL_SEED + TIER_SEED_OFFSETS[tier],
            n_draws=n_draws,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )

    lg, tg, wt, meta_f = _collect(unseen_fold_store, "unseen_fold")
    cal = compute_distributed_temperature_calibrated_bits(lg, tg, weights=wt, **dist_kw)
    l_f, l_f_cal, t_star = float(cal["raw_bits_per_tok"]), float(cal["calibrated_bits_per_tok"]), float(cal["optimal_temperature"])
    del lg, tg, wt
    raw: dict[str, float] = {}
    calibrated: dict[str, float] = {}
    metas: dict[str, Any] = {"unseen_fold": meta_f}
    for tier, store in (("unseen_homolog", unseen_homolog_store), ("train", eval_train_store)):
        lg, tg, wt, metas[tier] = _collect(store, tier)
        raw[tier] = evaluate_logits_at_fixed_temperature(lg, tg, wt, temperature=1.0, **dist_kw)
        calibrated[tier] = evaluate_logits_at_fixed_temperature(lg, tg, wt, temperature=t_star, **dist_kw)
        del lg, tg, wt
    common: dict[str, Any] = {}
    if common_homolog_store is not None:
        lg, tg, wt, meta_c = _collect(common_homolog_store, "unseen_homolog")
        l_h_cal = evaluate_logits_at_fixed_temperature(lg, tg, wt, temperature=t_star, **dist_kw)
        common["common_holdout"] = {
            "L_H": evaluate_logits_at_fixed_temperature(lg, tg, wt, temperature=1.0, **dist_kw),
            "L_H_cal": l_h_cal,
            "delta_h_family": float(l_f_cal - l_h_cal),
            "delta_h_reuse": float(LOG2_20 - l_h_cal),
            "split": meta_c,
        }
        del lg, tg, wt
    return {
        **common,
        "readout_loss": READOUT_LOSS[objective],
        "H_0": float(LOG2_20),
        "T_F_star": t_star,
        "L_F": l_f,
        "L_F_cal": l_f_cal,
        "Delta_cal": float(max(0.0, l_f - l_f_cal)),
        "L_H": raw["unseen_homolog"],
        "L_H_cal": calibrated["unseen_homolog"],
        "L_T": raw["train"],
        "L_T_cal": calibrated["train"],
        "delta_h_shared_cal": float(LOG2_20 - l_f_cal),
        "delta_h_family": float(l_f_cal - calibrated["unseen_homolog"]),
        "delta_h_reuse": float(LOG2_20 - calibrated["unseen_homolog"]),
        "delta_h_individual": float(calibrated["unseen_homolog"] - calibrated["train"]),
        "splits": metas,
    }


@torch.no_grad()
def evaluate_random_pool_readout(
    model: nn.Module,
    *,
    objective: str,
    pool_store: PackedSequenceStore,
    parameter_counts: Mapping[str, int],
    batch_size: int,
    precision: str,
    n_draws: int = DEFAULT_EVAL_DRAWS,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Bits memorized about an i.i.d. uniform pool: `c(t) = D_rand [log2(20) - L_T(t)]_+ / P`.

    `L_T` is the eval-mode loss of the objective on the first `RANDOM_POOL_READOUT_SEQUENCES` pool sequences
    (an i.i.d. pool, so a prefix is representative). The reference is the pool's entropy rate, `log2(20)`,
    which no predictor beats on fresh draws.
    """
    k = min(int(pool_store.n_sequences), RANDOM_POOL_READOUT_SEQUENCES)
    prefix = PackedSequenceStore(
        tokens_flat=pool_store.tokens_flat[: int(pool_store.offsets[k])],
        offsets=pool_store.offsets[: k + 1],
        lengths=pool_store.lengths[:k],
    )
    ctx = resolve_eval_dist_context(rank, world_size)
    lg, tg, wt, meta = collect_objective_logits(
        model,
        prefix,
        objective=objective,
        batch_size=batch_size,
        precision=precision,
        eval_seed=EVAL_SEED + TIER_SEED_OFFSETS["train"],
        n_draws=n_draws,
        rank=ctx.rank,
        world_size=ctx.world_size,
    )
    l_t = evaluate_logits_at_fixed_temperature(
        lg, tg, wt, temperature=1.0, device=next(model.parameters()).device, is_distributed=ctx.is_distributed
    )
    memorized = float(pool_store.total_tokens) * max(0.0, float(LOG2_20) - l_t)
    # The letters this readout actually scored. An argmax accuracy has to beat the most frequent letter of the
    # positions it was read on, not 1/20: on a finite uniform pool those differ by about the size of the
    # effects looked for here. Counted from the targets the collector returns, so no collector changes and
    # every objective is counted the same way.
    counts = torch.bincount(tg.to(dtype=torch.int64).reshape(-1), minlength=20).to(dtype=torch.float64).cpu().numpy()
    scored_counts = all_reduce_sum_f64(
        counts, device=next(model.parameters()).device, is_distributed=ctx.is_distributed
    )
    return {
        "L_T": l_t,
        "H_ref": float(LOG2_20),
        "memorized_bits": memorized,
        "c_tot_t": memorized / float(parameter_counts["n_params_total"]),
        "c_core_t": memorized / float(parameter_counts["n_params_core"]),
        "splits": {"train": {**meta, "scored_token_counts": [int(round(float(v))) for v in scored_counts]}},
    }


@torch.no_grad()
def evaluate_frozen_probes(
    model: nn.Module,
    domains: Sequence[Mapping[str, Any]],
    *,
    objective: str,
    precision: str,
) -> dict[str, Any]:
    """Fold-disjoint ridge probes of burial and long-range contacts on frozen final-layer states.

    The structure-diversity arm's probes with its constants: the folds of the panel are split 75/25 by sorted
    topology, a ridge probe is fitted on the first part and scored on the second. Burial is the non-local
    8 A contact density of a residue (`R^2`); contacts are `C_beta < 8 A` at `|i - j| >= 24` from the pair
    features `[h_i h_j, |h_i - h_j|]` (`AUROC`, `P@L`, `P@L/5`, mean over held-out domains). `mlm_15` and
    `mdm` read the unmasked sequence; `ar` reads `[BOS, sequence]` and residue `i` is the state that has just
    consumed it, so its states carry left context only. Every objective is probed on the same domains
    (those of `PROBE_MIN_LENGTH` to `max_seq_len - 1` residues).
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    causal = objective == "ar"
    max_len = int(model.max_seq_len) - 1  # room for the BOS of `ar`
    records: list[dict[str, Any]] = []
    try:
        for dom in domains:
            tokens = encode_aa_sequence(str(dom["sequence"]))
            n = int(tokens.size)
            if not PROBE_MIN_LENGTH <= n <= max_len:
                continue
            ids = torch.from_numpy(tokens.astype(np.int64)).unsqueeze(0).to(device=device)
            if causal:
                ids = torch.cat([torch.full((1, 1), BOS_TOKEN_ID, dtype=torch.long, device=device), ids], dim=1)
            with _eval_autocast_ctx(device, precision):
                _, hidden = model.forward_with_readout(ids, torch.ones_like(ids, dtype=torch.bool), right_padded=True)
            states = hidden[0].float().cpu().numpy().astype(np.float64)[(1 if causal else 0) :]
            cb = np.asarray(dom["cb_coords"], dtype=np.float32)[:n]
            resolved = np.asarray(dom["cb_mask"], dtype=bool)[:n]
            pos = np.arange(n)
            with np.errstate(invalid="ignore"):
                close = np.linalg.norm(cb[:, None, :] - cb[None, :, :], axis=-1) < PROBE_CONTACT_CUTOFF_A
            long_range = np.abs(pos[:, None] - pos[None, :]) >= PROBE_CONTACT_MIN_SEP
            records.append(
                {
                    "states": states,
                    "resolved": resolved,
                    "contacts": close & long_range & resolved[:, None] & resolved[None, :],
                    "burial": compute_backbone_geom_features(cb, resolved)[:, PROBE_BURIAL_CHANNEL].astype(np.float64),
                    "topology": str(dom["cath_topology"]),
                }
            )
    finally:
        if was_training:
            model.train()

    out: dict[str, Any] = {
        "representation_context": "causal_left_context" if causal else "bidirectional",
        "n_domains_used": len(records),
        "burial_r2": None,
        "contact_auroc": None,
        "contact_p_at_l": None,
        "contact_p_at_l5": None,
    }
    folds = sorted({r["topology"] for r in records})
    if len(folds) < 2:
        return out
    fit_folds = set(folds[: min(len(folds) - 1, max(1, int(round(0.75 * len(folds)))))])
    fit = [r for r in records if r["topology"] in fit_folds]
    held = [r for r in records if r["topology"] not in fit_folds]
    out["n_fit_domains"], out["n_heldout_domains"] = len(fit), len(held)

    def _stack(group: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
        return np.concatenate([r[key][r["resolved"]] for r in group], axis=0)

    x_fit, y_fit, x_held, y_held = _stack(fit, "states"), _stack(fit, "burial"), _stack(held, "states"), _stack(held, "burial")
    if x_fit.shape[0] >= 2 and x_held.shape[0] >= 2:
        w, _, _, b = _fit_contact_ridge_weights(x_fit, y_fit, l2_reg=PROBE_BURIAL_L2)
        resid = y_held - (x_held @ w + b)
        out["burial_r2"] = float(1.0 - float(np.sum(resid**2)) / (float(np.sum((y_held - y_held.mean()) ** 2)) + 1.0e-12))

    rng = np.random.Generator(np.random.PCG64([EVAL_SEED, 0xC047AC70]))
    half = PROBE_PAIRS_PER_TRAIN_DOMAIN // 2
    x_pairs: list[np.ndarray] = []
    y_pairs: list[np.ndarray] = []
    for r in fit:
        ii, jj = np.triu_indices(r["states"].shape[0], k=PROBE_CONTACT_MIN_SEP)
        ok = r["resolved"][ii] & r["resolved"][jj]
        ii, jj = ii[ok], jj[ok]
        labels = r["contacts"][ii, jj]
        pos_idx, neg_idx = np.flatnonzero(labels), np.flatnonzero(~labels)
        if pos_idx.size > half:
            pos_idx = rng.choice(pos_idx, size=half, replace=False)
        n_neg = min(int(neg_idx.size), PROBE_PAIRS_PER_TRAIN_DOMAIN - int(pos_idx.size))
        if neg_idx.size > n_neg:
            neg_idx = rng.choice(neg_idx, size=n_neg, replace=False)
        sel = np.concatenate([pos_idx, neg_idx])
        if sel.size == 0:
            continue
        h_i, h_j = r["states"][ii[sel]], r["states"][jj[sel]]
        x_pairs.append(np.concatenate([h_i * h_j, np.abs(h_i - h_j)], axis=-1))
        y_pairs.append(labels[sel].astype(np.float64))
    if x_pairs:
        w, _, _, b = _fit_contact_ridge_weights(np.concatenate(x_pairs), np.concatenate(y_pairs), l2_reg=PROBE_CONTACT_L2)
        d_model = int(fit[0]["states"].shape[1])
        scores: list[tuple[float, float, float]] = []
        for r in held:
            h = r["states"]
            ii, jj = np.triu_indices(h.shape[0], k=PROBE_CONTACT_MIN_SEP)
            if ii.size == 0:
                continue
            score = (h * w[None, :d_model]) @ h.T + b
            score[ii, jj] += np.abs(h[ii] - h[jj]) @ w[d_model:]
            scores.append(
                _compute_full_domain_contact_p_at_l(score, r["contacts"], valid_res=r["resolved"], min_sep=PROBE_CONTACT_MIN_SEP)
            )
        if scores:
            auroc, p_at_l, p_at_l5 = (float(np.mean([s[k] for s in scores])) for k in range(3))
            out.update({"contact_auroc": auroc, "contact_p_at_l": p_at_l, "contact_p_at_l5": p_at_l5})
    return out


# --------------------------------------------------------------------------- #
# 4. Trainer (constant learning rate, trajectory readouts, exact resume) and queue worker
# --------------------------------------------------------------------------- #


def is_knee_run_completed(runs_dir: Path, run_id: str) -> bool:
    """A completed run has a receipt under `runs/` whose `.sha256` sidecar matches."""
    path = runs_dir / f"{run_id}.json"
    sidecar = path.with_name(f"{path.name}.sha256")
    if not (path.is_file() and sidecar.is_file()):
        return False
    recorded = sidecar.read_text(encoding="utf-8").split()
    return bool(recorded) and recorded[0] == sha256_file(path)


def forward_micro_batch_size(step_batch_size: int, scale: Any, *, gradient_checkpointing: bool) -> int:
    """Sequences per forward and backward pass of the `step_batch_size` sequences one GPU takes in a step.

    A step within `SINGLE_PASS_MAX_FOOTPRINT`, or of a gradient-checkpointed model, is one pass. A larger one
    is split into the fewest equal micro-batches that each stay within half of it, whose gradients accumulate
    into the same full-batch update.
    """
    footprint = int(step_batch_size) * int(scale.n_layers) * (4 * int(scale.d_model) + int(scale.d_ff))
    if gradient_checkpointing or footprint <= SINGLE_PASS_MAX_FOOTPRINT:
        return int(step_batch_size)
    return math.ceil(step_batch_size / math.ceil(2.0 * footprint / SINGLE_PASS_MAX_FOOTPRINT))


def split_prepared_batch(prep: PreparedBatch, micro_batch_size: int) -> list[tuple[PreparedBatch, float]]:
    """`prep` in micro-batches of at most `micro_batch_size` sequences, each with its share of the batch loss.

    The batch loss of `compute_objective_loss` is a ratio of sums over sequences, of supervised positions for
    `ar` and `mlm_15` and of sequence lengths for the masked-diffusion objective. A micro-batch's loss times its
    share of that denominator therefore sums to the batch loss, and the gradients to the batch gradient. The
    masks and the padding are the batch's own, and a batch that fits is returned whole with share 1.
    """
    n_sequences = int(prep.lengths.shape[0])
    if micro_batch_size >= n_sequences:
        return [(prep, 1.0)]
    weights = (prep.lengths if prep.objective == TRAINING_OBJECTIVE["mdm"] else prep.loss_mask.sum(dim=1)).to(dtype=torch.float64)
    total = float(weights.sum().item())
    parts = []
    for start in range(0, n_sequences, int(micro_batch_size)):
        rows = slice(start, start + int(micro_batch_size))
        part = replace(prep, **{f.name: getattr(prep, f.name)[rows] for f in fields(prep) if f.name != "objective"})
        parts.append((part, float(weights[rows].sum().item()) / total))
    return parts


def build_knee_model(
    objective: str,
    scale_id: str,
    *,
    target_p_total: int,
    max_seq_len: int,
    device: torch.device,
    config_id: str = CONFIG_A_ID,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """A demand-matrix configuration at one capacity; the objective only selects causal attention.

    For `mlm_15` this is `build_prospective_config_model`, the constructor of the demand matrix's own runs.
    """
    arch_spec, vocab_kwargs, arch_meta = solve_prospective_config_architecture(
        config_id, scale_id, target_p_total=int(target_p_total)
    )
    checkpointing = device.type == "cuda" and int(arch_meta["n_params_active_core"]) >= GRADIENT_CHECKPOINTING_MIN_ACTIVE_CORE
    model = build_prospective_model(
        arch_spec,
        vocab_kwargs,
        objective=TRAINING_OBJECTIVE[objective],
        max_seq_len=int(max_seq_len),
        gradient_checkpointing=checkpointing,
    ).to(device=device)
    return model, arch_spec, {**arch_meta, "gradient_checkpointing": checkpointing}


def execute_knee_run(
    spec: KneeRunSpec,
    out_dir: Path | str,
    *,
    bundle: ProspectiveNaturalBundle | None = None,
    source_bundle: ProspectiveNaturalBundle | None = None,
    device: torch.device | str | None = None,
    resume: bool = True,
    checkpoint_interval_sec: float = 300.0,
    heartbeat_interval_sec: float = 30.0,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    install_signal_handlers: bool = False,
    stop_after_optimizer_steps: int | None = None,
) -> dict[str, Any]:
    """Train one spec for its own horizon and read it out at every trajectory epoch.

    Linear warmup over `warmup_steps`, then a constant learning rate with no cooldown, so every trajectory epoch
    is a snapshot of one run and a longer horizon extends a shorter one unchanged. Where a GPU's share of a
    step is too large for one pass (`forward_micro_batch_size`), the gradients of its micro-batches accumulate
    into the same full-batch update; the ranks of a distributed run then take the same number of passes and
    synchronize on the last. The data order, the
    masks, Config B's dropout and the learning rate are functions of `(seed, epoch, step)` only; with the model, the optimizer
    and the trajectory in one rolling checkpoint, a resumed run continues the interrupted one exactly.
    Every trajectory epoch rewrites a `running` receipt under `partial_runs/`; the `complete` receipt goes to
    `runs/`, where a file means a finished run as in the demand matrix, and replaces the partial one.
    `stop_after_optimizer_steps` checkpoints and returns as a preemption does (resume tests).

    `bundle` is the compact bundle for every natural spec. A nested spec trains on the subsample kept inside it;
    a spec on a corpus of another size trains on `source_bundle` (`load_source_bundle`), which has to be the
    corpus of its own `source_d_tokens` and whose held-out sets are the compact bundle's. Such a run takes no
    frozen probes: the probe panel is filtered against the compact training set, which is a subset of the
    source corpus's training set but not of the depth-matched corpus's.
    """
    out_root = Path(out_dir).resolve()
    ctx: DistributedContext = setup_distributed(device=device)
    if int(ctx.world_size) != int(spec.world_size):
        raise RuntimeError(f"{spec.run_id}: spec.world_size={spec.world_size} but this worker runs {ctx.world_size} ranks")
    runs_dir = out_root / "runs"
    ckpt_path = out_root / "checkpoints" / spec.run_id / "ckpt_latest.pt"
    live_path = out_root / "live" / f"{spec.run_id}.json"
    receipt_path = runs_dir / f"{spec.run_id}.json"
    partial_path = out_root / "partial_runs" / f"{spec.run_id}.json"
    if ctx.rank == 0:
        for folder in (runs_dir, ckpt_path.parent, live_path.parent, partial_path.parent):
            folder.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()
    if is_knee_run_completed(runs_dir, spec.run_id):
        return json.loads(receipt_path.read_text(encoding="utf-8"))

    prov = collect_runtime_provenance(spec)
    natural = spec.corpus == CORPUS_NATURAL
    probe_domains: list[dict[str, Any]] | None = None
    common_homolog_store: PackedSequenceStore | None = None
    if natural:
        if bundle is None:
            raise ValueError(f"{spec.run_id}: a natural run needs the corpus bundle")
        # Tiers are nested, so the unseen homologs of the compact bundle's smallest tier are held out for every
        # tier: a run on a larger tier is also read out on them, which puts every corpus of the sweep on one test set.
        common_m = min(int(m) for m in bundle.manifest["all_m_tiers"])
        if spec.nested_d_tokens:
            bundle = ProspectiveNaturalBundle(nested_corpus_dir(bundle.root, spec.nested_d_tokens))
        elif spec.source_d_tokens:
            if source_bundle is None or int(source_bundle.manifest["target_d_tokens"]) != int(spec.source_d_tokens):
                raise ValueError(f"{spec.run_id}: a run on another corpus size needs the bundle of D = {spec.source_d_tokens}")
            bundle = source_bundle
        stores = bundle.load_tier_stores(spec.m_superfamilies)
        train_store = stores["train"]
        corpus_meta: dict[str, Any] = {
            "kind": CORPUS_NATURAL,
            "m_superfamilies": int(spec.m_superfamilies),
            "bundle_manifest_sha256": sha256_file(bundle.root / "bundle_manifest.json"),
            **({"nested_d_tokens": int(spec.nested_d_tokens)} if spec.nested_d_tokens else {}),
            **({"source_d_tokens": int(spec.source_d_tokens)} if spec.source_d_tokens else {}),
        }
        if common_m != int(spec.m_superfamilies):
            common_homolog_store = bundle.load_tier_stores(common_m)["unseen_homolog"]
            if _sequence_digests(train_store) & _sequence_digests(common_homolog_store):
                raise RuntimeError(f"{spec.run_id}: the M={common_m} unseen homologs overlap the M={spec.m_superfamilies} training set")
            corpus_meta["common_holdout_m_superfamilies"] = common_m
        if ctx.rank == 0 and not spec.source_d_tokens and (bundle.root / "probes" / PROBE_PANEL_META).is_file():
            probe_domains = load_probe_panel(bundle.root / "probes")
    else:
        train_store = _build_or_load_frozen_random_aa_store(
            d_rand_tokens=int(spec.random_pool_tokens),
            seq_len=RANDOM_POOL_SEQ_LEN,
            data_seed=int(spec.seed),
        )
        corpus_meta = {"kind": CORPUS_RANDOM_POOL, "pool": "iid_uniform_aa20", "seq_len": RANDOM_POOL_SEQ_LEN}
    corpus_meta.update({"realized_d_tokens": int(train_store.total_tokens), "n_sequences": int(train_store.n_sequences)})

    torch.manual_seed(int(spec.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(spec.seed))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    backbone, arch_spec, arch_meta = build_knee_model(
        spec.objective,
        spec.scale_id,
        target_p_total=spec.target_p_total,
        max_seq_len=max(int(DEFAULT_MAX_SEQ_LEN), int(train_store.lengths.max()) + 16),
        device=ctx.device,
        config_id=spec.config_id,
    )
    param_counts = count_prospective_parameters(backbone)
    # Config B drops Engram outputs in training, from the global generator: seeded per step, it resumes exactly.
    seeds_dropout = float(arch_spec.engram_dropout) > 0.0

    rank_batch = int(spec.global_batch_size) // int(ctx.world_size)
    pass_batch = forward_micro_batch_size(rank_batch, backbone.spec, gradient_checkpointing=arch_meta["gradient_checkpointing"])
    passes_per_step = math.ceil(rank_batch / pass_batch)
    lengths_np = train_store.lengths

    def _epoch_steps(epoch: int) -> list[list[np.ndarray]]:
        return _build_epoch_length_sorted_microbatches(
            lengths_np, micro_batch_size=rank_batch, world_size=ctx.world_size, seed=int(spec.seed), epoch_1based=epoch
        )

    steps_per_epoch = len(_epoch_steps(1))
    warmup_steps = max(1, int(spec.warmup_steps))
    peak_lr = compute_peak_lr(backbone.spec.base_lr, int(spec.peak_lr_from_batch_size or spec.global_batch_size))
    d_model = int(backbone.spec.d_model)
    optimizer, opt_meta = build_nextgen_optimizer(
        list(backbone.named_parameters()),
        optimizer_name=spec.optimizer,
        peak_lr=peak_lr,
        weight_decay=spec.weight_decay,
        engram_weight_decay=arch_spec.engram.weight_decay,
        attnres_weight_decay=arch_spec.attnres_weight_decay,
        device=ctx.device,
        muon_lr=float(spec.muon_lr) * (math.sqrt(d_model / 512.0) if d_model < 512 else 1.0),
        muon_lr_scale=None,
        d_model=d_model,
        k_loop=1,
        core_layer_range=(0, 0),
        scale_muon_by_width_and_loop=True,
    )
    schedule_meta = {
        "schedule": "linear_warmup_then_constant",
        "peak_lr": float(peak_lr),
        "warmup_steps": int(warmup_steps),
        "steps_per_epoch": int(steps_per_epoch),
        "forward_micro_batch_size": int(pass_batch),
    }

    epoch, microstep, global_step, elapsed_prev = 1, 0, 0, 0.0
    trajectory: list[dict[str, Any]] = []
    has_ckpt = bool(resume and ckpt_path.is_file())
    if ctx.is_distributed:
        flag = torch.tensor([int(has_ckpt)], dtype=torch.int64, device=ctx.device)
        dist.broadcast(flag, src=0)
        has_ckpt = bool(flag.item())
    if has_ckpt:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt.get("schema") != CKPT_SCHEMA or ckpt.get("config_sha256") != prov["config_sha256"]:
            raise RuntimeError(f"{ckpt_path} was not written by this run spec ({spec.run_id})")
        backbone.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        epoch, microstep, global_step = int(ckpt["epoch"]), int(ckpt["microstep_in_epoch"]), int(ckpt["global_step"])
        elapsed_prev = float(ckpt["wall_sec"])
        trajectory = list(ckpt["trajectory"])

    train_model: nn.Module = backbone
    if ctx.is_distributed:
        ddp_kw = {"device_ids": [ctx.local_rank], "output_device": ctx.local_rank} if ctx.device.type == "cuda" else {}
        train_model = DDP(backbone, **ddp_kw)

    preempt_requested = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal preempt_requested
        preempt_requested = True

    previous_handlers = (
        {sig: signal.signal(sig, _on_signal) for sig in (signal.SIGTERM, signal.SIGINT)} if install_signal_handlers else {}
    )
    autocast = _eval_autocast_ctx(ctx.device, spec.precision)
    t_start = time.perf_counter()
    last_ckpt_t = last_hb_t = t_start
    last_loss_bits = float("nan")
    eval_batch = max(8, rank_batch)  # one pass: an evaluation keeps no activations for a backward pass

    def _wall() -> float:
        return float(elapsed_prev + (time.perf_counter() - t_start))

    def _save_ckpt() -> None:
        if ctx.rank == 0:
            atomic_torch_save(
                ckpt_path,
                {
                    "schema": CKPT_SCHEMA,
                    "run_id": spec.run_id,
                    "config_sha256": prov["config_sha256"],
                    "epoch": int(epoch),
                    "microstep_in_epoch": int(microstep),
                    "global_step": int(global_step),
                    "wall_sec": _wall(),
                    "trajectory": trajectory,
                    "model_state_dict": {k: v.detach().cpu() for k, v in backbone.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                },
            )
        if ctx.is_distributed:
            dist.barrier()

    def _heartbeat() -> None:
        if ctx.rank != 0:
            return
        write_json_with_sha256(
            live_path,
            {
                "run_id": spec.run_id,
                "epoch": int(epoch),
                "epochs": int(spec.epochs),
                "microstep_in_epoch": int(microstep),
                "global_step": int(global_step),
                "last_train_loss_bits": None if math.isnan(last_loss_bits) else round(last_loss_bits, 6),
                "wall_sec": round(_wall(), 3),
                "updated_at_utc": _now_utc(),
            },
        )
        if lease_manager is not None and active_lease is not None:
            lease_manager.heartbeat(active_lease)

    def _write_receipt(status: str) -> dict[str, Any]:
        receipt = {
            "schema": RUN_RECEIPT_SCHEMA,
            "experiment": EXPERIMENT,
            "status": status,
            "updated_at_utc": _now_utc(),
            "run_id": spec.run_id,
            "run_spec": spec.to_dict(),
            "corpus": corpus_meta,
            "parameter_counts": param_counts,
            "architecture_meta": arch_meta,
            "optimizer_meta": {**opt_meta, **schedule_meta},
            "frozen_probe_panel": (
                {"n_domains": len(probe_domains), "source": "bundle probes/ (leak-filtered unseen-fold 3D panel)"}
                if probe_domains is not None
                else None
            ),
            "stability_probe": {"status": "not_run", "reason": "no stability assay assets in the bundle or on the training cluster"},
            "trajectory": trajectory,
            "wall_sec": round(_wall(), 3),
            "provenance": prov,
        }
        if ctx.rank != 0:
            return receipt
        if status != "complete":
            write_json_with_sha256(partial_path, receipt)
            return receipt
        if lease_manager is not None and active_lease is not None and not lease_manager.verify_ownership(active_lease):
            raise RuntimeError(f"Lost lease ownership before publishing {spec.run_id}")
        write_json_with_sha256(receipt_path, receipt)
        for stale in (partial_path, partial_path.with_name(f"{partial_path.name}.sha256")):
            stale.unlink(missing_ok=True)
        return receipt

    def _readout() -> dict[str, Any]:
        point: dict[str, Any] = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "tokens_seen": int(epoch) * int(train_store.total_tokens),
        }
        common: dict[str, Any] = {
            "objective": spec.objective,
            "batch_size": eval_batch,
            "precision": spec.precision,
            "n_draws": int(spec.eval_draws),
            "rank": ctx.rank,
            "world_size": ctx.world_size,
        }
        if natural:
            point.update(
                evaluate_three_tier_objective_readout(
                    backbone,
                    eval_train_store=stores["eval_train"],
                    unseen_homolog_store=stores["unseen_homolog"],
                    unseen_fold_store=stores["unseen_fold"],
                    common_homolog_store=common_homolog_store,
                    **common,
                )
            )
            point["frozen_probes"] = (
                evaluate_frozen_probes(backbone, probe_domains, objective=spec.objective, precision=spec.precision)
                if probe_domains is not None
                else None
            )
        else:
            point.update(evaluate_random_pool_readout(backbone, pool_store=train_store, parameter_counts=param_counts, **common))
        point["wall_sec"] = round(_wall(), 3)
        return point

    def _preempted() -> dict[str, Any]:
        _save_ckpt()
        _heartbeat()
        return {
            "schema": RUN_RECEIPT_SCHEMA,
            "status": "preempted",
            "exit_code": PREEMPT_EXIT_CODE,
            "run_id": spec.run_id,
            "epoch": int(epoch),
            "global_step": int(global_step),
        }

    steps_this_call = 0
    optimizer.zero_grad(set_to_none=True)
    try:
        while epoch <= int(spec.epochs):
            epoch_steps = _epoch_steps(epoch)
            while microstep < len(epoch_steps):
                rank_slices = epoch_steps[microstep]
                my_indices = rank_slices[ctx.rank]
                generator = torch.Generator(device=ctx.device)
                generator.manual_seed(int(spec.seed) + 1_000_003 * epoch + 97 * microstep + ctx.rank)
                if seeds_dropout:
                    torch.manual_seed(int(spec.seed) + DROPOUT_SEED_OFFSET + 1_000_003 * epoch + 97 * microstep + ctx.rank)
                parts: list[tuple[PreparedBatch, float]] = []
                if my_indices.size > 0:
                    tokens, lengths = train_store.collate_indices(my_indices, device=ctx.device, pad_to_multiple=8)
                    prep = prepare_objective_batch(TRAINING_OBJECTIVE[spec.objective], tokens, lengths, generator=generator)
                    parts = split_prepared_batch(prep, pass_batch)
                    rank_weight = float(ctx.world_size) / float(sum(1 for s in rank_slices if s.size > 0))
                    step_loss = 0.0
                # Every rank of a distributed run takes the same number of passes, at zero weight where it has no
                # sequences left (the last step of an epoch), and the gradients are synchronized on the last pass.
                n_passes = passes_per_step if ctx.is_distributed else len(parts)
                for i in range(n_passes):
                    with train_model.no_sync() if ctx.is_distributed and i < n_passes - 1 else contextlib.nullcontext():
                        if i < len(parts):
                            part, share = parts[i]
                            with autocast:
                                logits = train_model(part.input_ids, part.attention_mask, right_padded=True)
                            part_loss = compute_objective_loss(logits, part) * share
                            step_loss += float(part_loss.detach().item())
                            (part_loss * rank_weight).backward()
                        else:
                            tokens, lengths = train_store.collate_indices(np.zeros(1, dtype=np.int64), device=ctx.device, pad_to_multiple=8)
                            valid = torch.arange(tokens.shape[1], device=ctx.device).unsqueeze(0) < lengths.unsqueeze(1)
                            with autocast:
                                zero = train_model(tokens, valid, right_padded=True).float().sum() * 0.0
                            zero.backward()
                if parts:
                    last_loss_bits = step_loss / LN2
                global_step += 1
                microstep += 1
                steps_this_call += 1
                set_optimizer_lr(optimizer, peak_lr * min(1.0, float(global_step) / float(warmup_steps)), peak_lr=peak_lr)
                torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                now = time.perf_counter()
                if now - last_hb_t >= float(heartbeat_interval_sec):
                    _heartbeat()
                    last_hb_t = now
                if now - last_ckpt_t >= float(checkpoint_interval_sec):
                    _save_ckpt()
                    last_ckpt_t = time.perf_counter()
                stop = preempt_requested or (
                    stop_after_optimizer_steps is not None and steps_this_call >= int(stop_after_optimizer_steps)
                )
                if ctx.is_distributed:
                    stop_t = torch.tensor([int(stop)], dtype=torch.int64, device=ctx.device)
                    dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
                    stop = bool(stop_t.item())
                if stop:
                    return _preempted()

            point = _readout() if epoch in spec.trajectory_epochs and epoch not in {int(p["epoch"]) for p in trajectory} else None
            if point is not None:
                trajectory.append(point)
            epoch, microstep = epoch + 1, 0
            if point is not None:
                _save_ckpt()
                last_ckpt_t = time.perf_counter()
                if epoch <= int(spec.epochs):
                    _write_receipt("running")
                _heartbeat()
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    receipt = _write_receipt("complete")
    if ctx.is_distributed:
        dist.barrier()
    return receipt


def run_knee_worker(
    queue_json: Path | str,
    out_dir: Path | str,
    *,
    bundle_dir: Path | str,
    source_bundle_dirs: Sequence[Path | str] = (),
    max_runs: int | None = None,
    device: torch.device | str | None = None,
    resume: bool = True,
    checkpoint_interval_sec: float = 300.0,
    heartbeat_interval_sec: float = 30.0,
    install_signal_handlers: bool = True,
) -> dict[str, Any]:
    """Lease and run, in queue order, the pending specs whose `world_size` is this worker's.

    Single-GPU workers (eight per node, one per GPU) and 8-GPU `torchrun` workers share one queue and one
    output directory on shared storage and never compete for a spec. A spec on a corpus of another size (the
    source corpus, the depth-matched corpus) needs that corpus's bundle in `source_bundle_dirs`, each verified
    against the compact bundle by `load_source_bundle` and matched to a spec by its own target D; a worker
    given none of them, or not the one a spec names, leaves that spec to the workers that have it and lists it
    under `not_leased_without_source_bundle`.
    """
    specs = [KneeRunSpec.from_dict(item) for item in json.loads(Path(queue_json).read_text(encoding="utf-8"))["specs"]]
    ctx = setup_distributed(device=device)
    out_root = Path(out_dir).resolve()
    runs_dir = out_root / "runs"
    lease_mgr = SharedLeaseManager(out_root / "leases") if ctx.rank == 0 else None
    bundle = ProspectiveNaturalBundle(bundle_dir)
    source_bundles: dict[int, ProspectiveNaturalBundle] = {}
    for source_dir in source_bundle_dirs:
        source = load_source_bundle(bundle, source_dir)
        d_tokens = int(source.manifest["target_d_tokens"])
        if d_tokens in source_bundles:
            raise ValueError(f"{source.root} and {source_bundles[d_tokens].root} are both corpora of D = {d_tokens}")
        source_bundles[d_tokens] = source
    completed: list[str] = []
    already_complete: list[str] = []
    without_source: list[str] = []
    for spec in specs:
        if int(spec.world_size) != int(ctx.world_size):
            continue
        if max_runs is not None and len(completed) >= int(max_runs):
            break
        if is_knee_run_completed(runs_dir, spec.run_id):
            already_complete.append(spec.run_id)
            continue
        if spec.source_d_tokens and int(spec.source_d_tokens) not in source_bundles:
            without_source.append(spec.run_id)
            continue
        lease = lease_mgr.try_claim(spec.run_id) if lease_mgr is not None else None
        claimed = lease is not None
        if ctx.is_distributed:
            claim_t = torch.tensor([int(claimed)], dtype=torch.int64, device=ctx.device)
            dist.broadcast(claim_t, src=0)
            claimed = bool(claim_t.item())
        if not claimed:
            continue
        try:
            receipt = execute_knee_run(
                spec,
                out_root,
                bundle=bundle,
                source_bundle=source_bundles.get(int(spec.source_d_tokens)),
                device=ctx.device,
                resume=resume,
                checkpoint_interval_sec=checkpoint_interval_sec,
                heartbeat_interval_sec=heartbeat_interval_sec,
                lease_manager=lease_mgr,
                active_lease=lease,
                install_signal_handlers=install_signal_handlers,
            )
        finally:
            if lease is not None and lease.path.is_file():
                with contextlib.suppress(OSError):
                    lease.path.unlink()
        if receipt.get("status") == "preempted":
            return {"status": "preempted", "exit_code": PREEMPT_EXIT_CODE, "preempted_run_id": spec.run_id, "completed_run_ids": completed}
        completed.append(spec.run_id)
    return {
        "status": "ok",
        "world_size": int(ctx.world_size),
        "completed_run_ids": completed,
        "already_complete_run_ids": already_complete,
        "not_leased_without_source_bundle": without_source,
    }


# --------------------------------------------------------------------------- #
# 5. Analysis: gain curves, knees, regimes, supply constants and their alignment
# --------------------------------------------------------------------------- #

# A maximum counts as a turnover (over capacities or along a trajectory) when the gain afterwards falls more
# than this below it: about two seed standard deviations of `delta_h_reuse` in the finished demand calibration.
TURNOVER_MIN_DROP_BITS: float = 0.01
ELBOW_GRID_POINTS: int = 200
# Smooth-hinge fits, per curve and with a shape shared between objectives: transition centres scanned across the
# grid and widths from a kink (0.05 e-folds of `P`) to twice the grid's span (constant curvature across the
# grid, as on a parabola), then polished.
SMOOTH_HINGE_MIN_CAPACITIES: int = 6
# Two random pools are read at the same optimizer step when their step counts agree within this log ratio.
STEP_MATCH_TOLERANCE: float = 0.05
# What one pass scores, per objective: every residue under the exact causal NLL, the masking rate under
# fixed-rate masking, and the mean mask rate of the ratio distribution under all-ratio diffusion. Passes and
# optimizer steps both count update opportunities and neither counts what the objective scores, which is the
# first reason a clock built from either predicts storage for one objective and not another. This much is
# closed form on any corpus, and `_scored_fraction` checks it against what the readouts actually scored. What
# a pass can *address* is a further and different quantity: the fractions that isolate it are properties of
# the keyed-payload geometry that measures them, not of a natural corpus, so none of them appears here.
SCORED_FRACTION_PER_PASS: dict[str, float] = {"ar": 1.0, "mlm_15": 0.15, "mdm": 0.5}

# Draws used to find the accuracy a one-letter prediction reaches on a finite uniform pool. The quantity is
# an expectation over the pool's own sampling, so it is simulated once per sample size and cached.
MARGINAL_BASELINE_DRAWS: int = 20_000
MARGINAL_BASELINE_SEED: int = 20261210

# What a nominal diversity unit of these corpora can be. The corpora are near-pure metagenome assembly
# groups, so a count of units is not a count of protein families; every reading of a unit count says so.
NOMINAL_UNIT_KINDS: tuple[str, ...] = ("assembly_groups", "curated_families", "unattributed")

# Every field the storage-against-scored-fraction comparison reads from a pool run's last readout.
POOL_READOUT_FIELDS: tuple[str, ...] = ("epoch", "global_step", "c_tot_t", "memorized_bits", "H_ref", "H_t")
# Two corpora count as one size, or one depth in residues per superfamily, when they agree within this log
# ratio: a subsample lands within a sequence of its target, so an exact test on realized residues never fires.
DEPTH_MATCH_TOLERANCE: float = 0.01
SMOOTH_HINGE_CENTERS: int = 80
SMOOTH_HINGE_WIDTHS: int = 16
SMOOTH_HINGE_MIN_WIDTH: float = 0.05
SMOOTH_HINGE_MAX_WIDTH_SPANS: float = 2.0
# A bend centre is read when the grid extends this many fitted widths to each side of it.
BEND_RESOLVED_MIN_WIDTHS: float = 1.5
# The half-slope capacity refers to the hinge's maximum slope, which the grid must show to within this
# fraction at its smallest capacity.
HALF_SLOPE_OBSERVED_FRACTION: float = 0.9
# Shared-shape fit: scanned shares of the rise that the bend removes (1 is a plateau, above 1 a turnover) as
# `(smallest, largest, count)`; locations scanned to this fraction of the grid's span beyond each end, so that a
# bend outside the grid is fitted as such; bootstrap shapes scanned within `(factor, count)` of the fitted shape,
# this many draws at a time; and the level of the test of the shapes.
SHARED_SHAPE_BEND_SHARES: tuple[float, float, int] = (0.2, 10.0, 18)
SHARED_SHAPE_LOCATION_MARGIN_SPANS: float = 0.5
SHARED_SHAPE_BOOTSTRAP_SHAPES: tuple[float, int] = (3.0, 15)
SHARED_SHAPE_DRAW_CHUNK: int = 200
SHAPES_DIFFER_LEVEL: float = 0.05
CURVE_METRICS: tuple[str, ...] = (
    "L_T", "L_H", "L_F", "L_T_cal", "L_H_cal", "L_F_cal", "Delta_cal", "T_F_star",
    "delta_h_shared_cal", "delta_h_family", "delta_h_reuse", "delta_h_individual",
)  # fmt: skip
PROBE_METRICS: tuple[str, ...] = ("burial_r2", "contact_auroc", "contact_p_at_l", "contact_p_at_l5")
PARAMETER_COUNT_KEYS: tuple[str, ...] = ("n_params_total", "n_params_core", "n_params_active_core")
# Knees are aligned across objectives one estimator at a time, the bend centre first: on one curve the
# estimators differ (a maximum lies above the half-slope capacity by `w ln(2 + 1/r)` e-folds for a transition
# of width `w` and a fall `r` times as steep as the rise), so mixing them across objectives would bias the ratios.
KNEE_ESTIMATORS: tuple[str, ...] = ("bend_center", "interior_maximum", "half_slope", "elbow")
# The knees a demand `K = c(t) P*` is read at: the over-capacity maximum and the bend centre.
DEMAND_KNEE_ESTIMATORS: tuple[str, ...] = ("interior_maximum", "bend_center")
# (slower, faster) objectives: InfoSD predicts `P*_slower / P*_faster = c_faster / c_slower`.
KNEE_PAIRS: tuple[tuple[str, str], ...] = (("mlm_15", "ar"), ("mdm", "ar"), ("mdm", "mlm_15"))
# The supply comparison. Each parameter axis has its supply constant: bits per total parameter, and bits per
# active-core parameter (dense: without the embeddings and Config B's sparse tables).
SUPPLY_CONFIGURATIONS: dict[str, str] = {"configuration_a": CONFIG_A_ID, "configuration_b": CONFIG_B_ID}
SUPPLY_COMPARISON_PAIR: tuple[str, str] = ("configuration_b", "configuration_a")
SUPPLY_AXES: dict[str, str] = {"n_params_total": "c_tot", "n_params_active_core": "c_core"}
# The calibration guardrail of docs/foundational-plm-theory.md, and the values the calibrated peaks are also
# read at (None: every readout) to show how far they depend on it.
DELTA_CAL_MAX_BITS: float = 0.25
DELTA_CAL_MAX_SENSITIVITY: tuple[float | None, ...] = (0.02, 0.05, 0.1, DELTA_CAL_MAX_BITS, 0.5, None)
INDIVIDUAL_GAIN_SLICES_BITS: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2)


def interior_maximum(log_p: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Where a gain curve over capacities peaks, and the over-capacity turnover when it has one.

    `position` is `interior` when the maximum lies inside the grid and the gain at the largest capacity is
    more than `TURNOVER_MIN_DROP_BITS` below it; `p` is then the vertex of the parabola in `log P` through
    the maximum and its two neighbours. `below_smallest_capacity` means the curve only falls;
    `none_up_to_largest_capacity` means it rises or plateaus to the end of the grid. `p` is None for both.
    """
    x, v = np.asarray(log_p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    i = int(np.argmax(v))
    out: dict[str, Any] = {
        "position": "none_up_to_largest_capacity",
        "p": None,
        "value": float(v[i]),
        "grid_p": float(math.exp(x[i])),
        "drop_to_largest_capacity": float(v[i] - v[-1]),
    }
    if out["drop_to_largest_capacity"] <= TURNOVER_MIN_DROP_BITS:
        return out
    if i == 0:
        return {**out, "position": "below_smallest_capacity"}
    h_lo, h_hi = x[i - 1] - x[i], x[i + 1] - x[i]
    curvature = ((v[i + 1] - v[i]) / h_hi - (v[i - 1] - v[i]) / h_lo) / (h_hi - h_lo)
    slope = (v[i + 1] - v[i]) / h_hi - curvature * h_hi
    return {
        **out,
        "position": "interior",
        "p": float(math.exp(x[i] - slope / (2.0 * curvature))),
        "value": float(v[i] - slope * slope / (4.0 * curvature)),
    }


def _elbow_design(log_p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Breakpoint candidates between the second and second-last capacity, with the least-squares solver and
    the residual maker of `y = level + slope_below min(x - x0, 0) + slope_above max(x - x0, 0)` at each."""
    grid = np.linspace(log_p[1], log_p[-2], ELBOW_GRID_POINTS)
    d = log_p[None, :] - grid[:, None]
    design = np.stack([np.ones_like(d), np.minimum(d, 0.0), np.maximum(d, 0.0)], axis=-1)
    solver = np.linalg.pinv(design)
    return grid, solver, np.eye(log_p.size)[None] - design @ solver


def two_segment_elbow(log_p: Sequence[float], y: Sequence[float]) -> dict[str, Any] | None:
    """Elbow of the continuous two-segment least-squares fit in `log P`; None below four capacities.

    Slopes are in bits/res per decade of `P`. `rss_reduction` is the share of a straight line's residual sum
    of squares that the elbow removes. On a log-linear curve the two slopes agree, the elbow position is
    arbitrary and `rss_reduction` is None when the line already fits exactly.

    The elbow locates a kink, not smooth curvature: on an exact parabola in `log P` the best breakpoint is
    the centre of the grid wherever the vertex lies. `smooth_curvature` (a parabola, with one parameter
    fewer, fits at least as well) marks elbows whose position therefore says little about the knee.
    """
    x, v = np.asarray(log_p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < 4:
        return None
    grid, solver, residual_maker = _elbow_design(x)
    rss = np.einsum("n,gnm,m->g", v, residual_maker, v)
    k = int(np.argmin(rss))
    level, slope_below, slope_above = (float(c) for c in solver[k] @ v)
    rss_line, rss_parabola = (float(np.sum((v - np.polyval(np.polyfit(x, v, deg), x)) ** 2)) for deg in (1, 2))
    return {
        "p": float(math.exp(grid[k])),
        "value": level,
        "slope_below_per_decade": slope_below * math.log(10.0),
        "slope_above_per_decade": slope_above * math.log(10.0),
        "rss": float(max(0.0, rss[k])),
        "rss_line": rss_line,
        "rss_reduction": float(1.0 - max(0.0, rss[k]) / rss_line) if rss_line > 1.0e-12 else None,
        "rss_parabola": rss_parabola,
        "smooth_curvature": bool(rss_line > 1.0e-12 and rss_parabola <= max(0.0, rss[k])),
    }


def _smooth_hinge_basis(log_p: np.ndarray, center: Any, width: Any) -> np.ndarray:
    """Columns `[1, x - x0, w softplus((x - x0) / w)]` of `y = level + slope_max (x - x0) + bend w softplus(.)`:
    the slope falls from `slope_max` (small `P`) to `slope_max + bend` through a logistic of width `w` at `x0`."""
    d = log_p - center
    return np.stack([np.ones_like(d), d, width * np.logaddexp(0.0, d / width)], axis=-1)


def _smooth_hinge_scan(log_p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scanned `(centers, widths)` with the least-squares solver and the residual maker at each."""
    widths = np.geomspace(SMOOTH_HINGE_MIN_WIDTH, SMOOTH_HINGE_MAX_WIDTH_SPANS * (log_p[-1] - log_p[0]), SMOOTH_HINGE_WIDTHS)
    centers, widths = (a.ravel() for a in np.meshgrid(np.linspace(log_p[0], log_p[-1], SMOOTH_HINGE_CENTERS), widths))
    design = _smooth_hinge_basis(log_p[None, :], centers[:, None], widths[:, None])
    solver = np.linalg.pinv(design)
    return centers, widths, solver, np.eye(log_p.size)[None] - design @ solver


def _smooth_hinge_readings(log_p: np.ndarray, center: float, width: float, coef: Sequence[float]) -> dict[str, Any]:
    """Shape of one fitted smooth hinge with its two knees: each has `p`, or `position` says why it has none."""
    _, slope_max, bend = (float(c) for c in coef)
    margin = min(center - float(log_p[0]), float(log_p[-1]) - center) / width
    fit = {
        "transition_width_efolds": float(width),
        "rise_slope_per_decade": slope_max * math.log(10.0),
        "end_slope_per_decade": (slope_max + bend) * math.log(10.0),
        "end_to_rise_slope_ratio": 1.0 + bend / slope_max if slope_max > 0.0 else None,
    }
    centre: dict[str, Any] = {"position": "resolved", "p": None, "grid_margin_widths": float(margin)}
    half: dict[str, Any] = {"position": "inside_grid", "p": None, "max_slope_observed_fraction": None}
    out = {"fit": fit, "bend_center": centre, "half_slope": half}
    if slope_max <= 0.0 or bend >= 0.0:  # never rising, or the slope is largest at the grid's upper edge
        centre["position"], half["position"] = "no_bend_after_a_rise", "no_slope_maximum"
        return out
    if margin >= BEND_RESOLVED_MIN_WIDTHS:
        centre["p"] = float(math.exp(center))
    else:  # the grid shows one side of the bend only, or constant curvature as on a parabola
        centre["position"] = "bend_not_resolved"
    observed = 1.0 + (bend / slope_max) * float(expit((float(log_p[0]) - center) / width))
    half["max_slope_observed_fraction"] = observed
    if observed < HALF_SLOPE_OBSERVED_FRACTION:  # the slope is still rising towards small P, as on a parabola
        half["position"] = "max_slope_not_observed"
    elif fit["end_to_rise_slope_ratio"] >= 0.5:
        half["position"] = "slope_never_halves"
    else:
        share = slope_max / (-2.0 * bend)  # share of the transition after which the slope is half its maximum
        log_half = center + width * math.log(share / (1.0 - share))
        if log_half > log_p[-1]:
            half["position"] = "above_largest_capacity"
        elif log_half < log_p[0]:
            half["position"] = "below_smallest_capacity"
        else:
            half["p"] = float(math.exp(log_half))
    return out


def smooth_hinge_knees(log_p: Sequence[float], y: Sequence[float]) -> dict[str, Any] | None:
    """Bend centre and half-slope capacity of a smooth-hinge fit of one curve; None below six capacities.

    The fit is `y = level + slope_max (x - x0) + bend w softplus((x - x0) / w)` in `x = log P`: a rise at
    `slope_max`, then a logistic transition of width `w` (e-folds of `P`) at `x0` to a free end slope
    (a plateau, a turnover, or a slower rise); `w -> 0` is the two-segment fit. Both knees depend on the
    curve only, so they move one-for-one with a horizontal shift and are unchanged by rescaling the gain.

    `bend_center` is `x0`, where the slope is midway between its two asymptotes: the breakpoint of a kink, the
    half-slope capacity of a plateau and the maximum of a symmetric rise and fall. It is read only when the
    grid extends `BEND_RESOLVED_MIN_WIDTHS` fitted widths to each side of it (`bend_not_resolved` otherwise:
    with one side of the bend, or with constant curvature as on a parabola, the fitted centre follows the grid).

    `half_slope` is where the slope equals `slope_max / 2`; on a curve that turns over it lies below the bend
    centre and the maximum. It is read only when the fitted slope has a maximum to halve (`no_slope_maximum`
    otherwise), the grid's smallest capacity shows at least `HALF_SLOPE_OBSERVED_FRACTION` of `slope_max`
    (`max_slope_not_observed`), the slope does halve and the knee falls inside the grid.
    """
    x, v = np.asarray(log_p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < SMOOTH_HINGE_MIN_CAPACITIES:
        return None
    centers, widths, _, residual_maker = _smooth_hinge_scan(x)
    k = int(np.argmin(np.einsum("n,gnm,m->g", v, residual_maker, v)))

    def _fit(theta: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        basis = _smooth_hinge_basis(x, float(theta[0]), math.exp(float(theta[1])))
        coef = np.linalg.lstsq(basis, v, rcond=None)[0]
        return coef, v - basis @ coef

    polished = least_squares(
        lambda theta: _fit(theta)[1],
        [centers[k], math.log(widths[k])],
        bounds=([x[0], math.log(0.1 * SMOOTH_HINGE_MIN_WIDTH)], [x[-1], math.log(widths.max())]),
        xtol=1.0e-15,
        ftol=1.0e-15,
        gtol=1.0e-15,
    ).x
    coef, residual = _fit(polished)
    out = _smooth_hinge_readings(x, float(polished[0]), math.exp(float(polished[1])), coef)
    out["fit"]["rss"] = float(residual @ residual)
    return out


def bootstrap_knees(
    log_p: Sequence[float],
    seed_values: Sequence[Sequence[float]],
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """95% intervals of the knees from the demand matrix's parametric bootstrap (`POOLED_SCALE_BOOTSTRAP_NOTE`).

    Every capacity mean is drawn with the curve's pooled seed standard deviation (`seed_sd`), so a single-seed
    capacity is as uncertain as its seed count says; a curve without a replicated capacity gives no interval.
    Smooth-hinge draws use the scan without the final polish, which resolves `P` to about a tenth.
    """
    x = np.asarray(log_p, dtype=np.float64)
    cells = [np.asarray(v, dtype=np.float64) for v in seed_values]
    out: dict[str, Any] = {
        "n_draws": int(n_draws),
        "seed_sd": _curve_seed_sd(cells),
        "interior_maximum": None,
        "elbow": None,
        "bend_center": None,
        "half_slope": None,
    }
    curves = _tier_mean_draws(cells, n_draws=n_draws, rng=rng)
    if curves is None:
        return out

    def _interval(ps: Sequence[float]) -> list[float] | None:
        return [float(q) for q in np.exp(np.percentile(np.log(ps), [2.5, 97.5]))] if len(ps) else None

    def _located(ps: Sequence[float | None]) -> dict[str, Any]:
        found = [p for p in ps if p is not None]
        return {"fraction_of_draws": len(found) / float(n_draws), "p_interval_95": _interval(found)}

    out["interior_maximum"] = _located([interior_maximum(x, row)["p"] for row in curves])
    if x.size >= 4:
        grid, _, residual_maker = _elbow_design(x)
        best = np.argmin(np.einsum("dn,gnm,dm->dg", curves, residual_maker, curves), axis=1)
        out["elbow"] = {"p_interval_95": _interval(np.exp(grid[best]))}
    if x.size >= SMOOTH_HINGE_MIN_CAPACITIES:
        centers, widths, solver, residual_maker = _smooth_hinge_scan(x)
        best = np.argmin(np.einsum("dn,gnm,dm->dg", curves, residual_maker, curves), axis=1)
        draws = [_smooth_hinge_readings(x, centers[k], widths[k], solver[k] @ row) for k, row in zip(best, curves)]
        out["bend_center"] = _located([d["bend_center"]["p"] for d in draws])
        out["half_slope"] = _located([d["half_slope"]["p"] for d in draws])
    return out


def _shared_shape_curve(u: Any, width: Any, bend_share: Any) -> Any:
    """Unit-rise smooth hinge `u - q w softplus(u / w)`: slope 1 at small `P` and `1 - q` at large `P`."""
    return u - bend_share * width * np.logaddexp(0.0, u / width)


def _shared_shape_scan(
    log_ps: Sequence[np.ndarray], widths: np.ndarray, shares: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, ...]]]:
    """Every scanned shape `(width, bend share)` and, per objective, its scanned locations with the centred
    unit-rise curve, that curve's sum of squares and its mean at every `(shape, location)`."""
    widths, shares = (a.ravel() for a in np.meshgrid(widths, shares))
    per_objective = []
    for x in log_ps:
        margin = SHARED_SHAPE_LOCATION_MARGIN_SPANS * (x[-1] - x[0])
        locations = np.linspace(x[0] - margin, x[-1] + margin, SMOOTH_HINGE_CENTERS)
        g = _shared_shape_curve(x[None, None, :] - locations[None, :, None], widths[:, None, None], shares[:, None, None])
        mean = g.mean(axis=-1)
        g = g - mean[..., None]
        per_objective.append((locations, g, np.sum(g * g, axis=-1), mean))
    return widths, shares, per_objective


def _shared_shape_scan_fit(
    scan: tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, ...]]], curves: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per draw the best scanned shape and every objective's location, rise and level under it.

    `curves` holds one `(n_draws, n_capacities)` array per objective. Given a shape the objectives decouple:
    each takes its own best location (refined between scan points by a parabola through the explained sum of
    squares), with its level and rise solved linearly; a falling fit counts as flat (rise 0).
    """
    widths, _, per_objective = scan
    n_draws = curves[0].shape[0]
    rows = np.arange(n_draws)
    total = np.zeros((n_draws, widths.size))
    picks = []
    for (locations, g, sgg, g_mean), y in zip(per_objective, curves):
        y_mean = y.mean(axis=1)
        yc = y - y_mean[:, None]
        sgy = np.tensordot(yc, g, axes=([1], [2]))  # (draw, shape, location)
        explained = np.zeros_like(sgy)
        np.divide(sgy * sgy, sgg[None], out=explained, where=(sgy > 0.0) & (sgg[None] > 1.0e-12))
        index = np.argmax(explained, axis=2)
        total += np.sum(yc * yc, axis=1)[:, None] - np.take_along_axis(explained, index[..., None], axis=2)[..., 0]
        picks.append((locations, explained, index, sgg, g_mean, y_mean))
    shape = np.argmin(total, axis=1)
    where, rises, levels = [], [], []
    for locations, explained, index, sgg, g_mean, y_mean in picks:
        k = index[rows, shape]
        inner = np.clip(k, 1, locations.size - 2)
        below, here, above = (explained[rows, shape, inner + step] for step in (-1, 0, 1))
        curvature = below - 2.0 * here + above
        shift = np.zeros(n_draws)
        np.divide(0.5 * (below - above), curvature, out=shift, where=(curvature < 0.0) & (k == inner))
        where.append(locations[k] + np.clip(shift, -0.5, 0.5) * (locations[1] - locations[0]))
        rise = np.zeros(n_draws)
        np.divide(explained[rows, shape, k], sgg[shape, k], out=rise, where=explained[rows, shape, k] > 0.0)
        rises.append(np.sqrt(rise))
        levels.append(y_mean - rises[-1] * g_mean[shape, k])
    return shape, np.stack(where, axis=1), np.stack(rises, axis=1), np.stack(levels, axis=1)


def shared_shape_fit(
    log_ps: Mapping[str, Sequence[float]],
    seed_values: Mapping[str, Sequence[Sequence[float]]],
    *,
    n_draws: int,
    rng: np.random.Generator,
    pairs: Sequence[tuple[str, str]] = KNEE_PAIRS,
    level_ratios: bool = False,
) -> dict[str, Any] | None:
    """Knee ratios between curves from one joint fit with a shared shape; None below two curves with six capacities.

    `y_j = level_j + rise_j f(x - location_j; w, q)` in `x = log P`, where `f` is the unit-rise smooth hinge of
    `smooth_hinge_knees`: the width `w` and the end-to-rise slope ratio `1 - q` are shared, the location
    (bend centre), rise and level are per curve (per objective, or per corpus of one objective).
    `log_knee_ratio[a/b] = location_a - location_b` for `pairs` is then one fitted quantity rather than a
    quotient of separately located knees, and a curve that shows only part of its bend is located through the
    shape the others resolve. `level_j` is where the two asymptotes of curve `j` meet (its plateau when the end
    slope is zero): the gain at the knee if the bend were sharp. With `level_ratios`, where the curves' levels
    are in one unit, `log_level_ratio[a/b] = ln(level_a / level_b)`. Intervals are the parametric bootstrap of
    `bootstrap_knees` (none unless every curve has a replicated capacity), each draw scanned over shapes near
    the fitted one without a final polish.

    A ratio is read only when both curves rise, both locations lie inside their grids, and at least one
    curve resolves the bend (`shape.bend_resolved_by`, as for a separate bend centre); with none the shape,
    and with it every location, is undetermined.

    `collapse` is the test of the shared shape itself: the excess of this fit's residual sum of squares over the
    separate smooth-hinge fits (two more shape parameters per further curve), as a mean square per
    constraint over the seed variance of a capacity mean pooled from replicate seeds. It is about 1 when the
    curves are shifted copies of one shape and `shapes_differ` when it exceeds the `SHAPES_DIFFER_LEVEL`
    critical value of the F distribution; the ratios then describe no common curve.
    """
    names = [o for o in log_ps if len(log_ps[o]) >= SMOOTH_HINGE_MIN_CAPACITIES]
    if len(names) < 2:
        return None
    xs = [np.asarray(log_ps[o], dtype=np.float64) for o in names]
    cells = [[np.asarray(v, dtype=np.float64) for v in seed_values[o]] for o in names]
    vs = [np.asarray([v.mean() for v in curve], dtype=np.float64) for curve in cells]
    lows, highs = np.asarray([x[0] for x in xs]), np.asarray([x[-1] for x in xs])
    width_bounds = (0.1 * SMOOTH_HINGE_MIN_WIDTH, SMOOTH_HINGE_MAX_WIDTH_SPANS * float(np.min(highs - lows)))
    share_bounds = (0.1 * SHARED_SHAPE_BEND_SHARES[0], 10.0 * SHARED_SHAPE_BEND_SHARES[1])
    index_pairs = [(f"{a}/{b}", names.index(a), names.index(b)) for a, b in pairs if a in names and b in names]

    def _fit(theta: Sequence[float]) -> tuple[np.ndarray, list[np.ndarray]]:
        coefs, residuals = [], []
        for x, v, location in zip(xs, vs, theta[2:]):
            curve = _shared_shape_curve(x - float(location), math.exp(float(theta[0])), math.exp(float(theta[1])))
            basis = np.stack([np.ones_like(x), curve], axis=-1)
            coefs.append(np.linalg.lstsq(basis, v, rcond=None)[0])
            residuals.append(v - basis @ coefs[-1])
        return np.asarray(coefs), residuals

    def _ratios(width: np.ndarray, location: np.ndarray, rise: np.ndarray, level: np.ndarray) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
        """Per draw the log ratios of `index_pairs` (NaN where one is not read) and the bend-resolving curves."""
        margin = np.minimum(location - lows, highs - location)
        located = (rise > 0.0) & (margin >= 0.0)
        resolving = located & (margin >= BEND_RESOLVED_MIN_WIDTHS * width[:, None])
        out: dict[str, dict[str, np.ndarray]] = {"log_knee_ratio": {}, "log_level_ratio": {}}
        for pair, i, j in index_pairs:
            read = located[:, i] & located[:, j] & resolving.any(axis=1)
            out["log_knee_ratio"][pair] = np.where(read, location[:, i] - location[:, j], np.nan)
            positive = read & (level[:, i] > 0.0) & (level[:, j] > 0.0)
            out["log_level_ratio"][pair] = np.full(read.shape, np.nan)
            np.log(level[:, i] / level[:, j], out=out["log_level_ratio"][pair], where=positive)
        return out, resolving

    scan = _shared_shape_scan(
        xs,
        np.geomspace(SMOOTH_HINGE_MIN_WIDTH, width_bounds[1], SMOOTH_HINGE_WIDTHS),
        np.geomspace(*SHARED_SHAPE_BEND_SHARES),
    )
    shape, start, _, _ = _shared_shape_scan_fit(scan, [v[None] for v in vs])
    margins = SHARED_SHAPE_LOCATION_MARGIN_SPANS * (highs - lows)
    polished = least_squares(
        lambda theta: np.concatenate(_fit(theta)[1]),
        [math.log(scan[0][shape[0]]), math.log(scan[1][shape[0]]), *start[0]],
        bounds=(
            [math.log(width_bounds[0]), math.log(share_bounds[0]), *(lows - margins)],
            [math.log(width_bounds[1]), math.log(share_bounds[1]), *(highs + margins)],
        ),
        xtol=1.0e-15,
        ftol=1.0e-15,
        gtol=1.0e-15,
    ).x
    width, share, location = math.exp(float(polished[0])), math.exp(float(polished[1])), np.asarray(polished[2:])
    coefs, residuals = _fit(polished)
    point, resolving = _ratios(np.asarray([width]), location[None], coefs[None, :, 1], coefs[None, :, 0])

    factor, count = SHARED_SHAPE_BOOTSTRAP_SHAPES
    nearby = np.geomspace(1.0 / factor, factor, count)
    scan = _shared_shape_scan(xs, np.clip(width * nearby, *width_bounds), np.clip(share * nearby, *share_bounds))
    drawn = [_tier_mean_draws(curve, n_draws=n_draws, rng=rng) for curve in cells]
    n_drawn = int(n_draws) if all(curves is not None for curves in drawn) else 0
    draws: dict[str, dict[str, list[np.ndarray]]] = {kind: {pair: [] for pair in values} for kind, values in point.items()}
    for first in range(0, n_drawn, SHARED_SHAPE_DRAW_CHUNK):
        best, where, rise, level = _shared_shape_scan_fit(scan, [curves[first : first + SHARED_SHAPE_DRAW_CHUNK] for curves in drawn])
        for kind, values in _ratios(scan[0][best], where, rise, level)[0].items():
            for pair, value in values.items():
                draws[kind][pair].append(value)

    def _reported(kind: str) -> dict[str, Any]:
        out = {}
        for pair, value in point[kind].items():
            found = np.concatenate(draws[kind][pair]) if draws[kind][pair] else np.empty(0)
            found = found[np.isfinite(found)]
            read = bool(np.isfinite(value[0]))
            out[pair] = {
                "value": float(value[0]) if read else None,
                "interval_95": [float(q) for q in np.percentile(found, [2.5, 97.5])] if read and found.size else None,
                "fraction_of_draws": found.size / float(n_drawn) if n_drawn else None,
            }
        return out

    def _position(i: int) -> str:
        if coefs[i, 1] <= 0.0:
            return "no_rise"
        if location[i] > highs[i]:
            return "above_largest_capacity"
        return "below_smallest_capacity" if location[i] < lows[i] else "inside_grid"

    separate = {o: smooth_hinge_knees(x, v)["fit"] for o, x, v in zip(names, xs, vs)}
    rss_shared, rss_separate = sum(float(r @ r) for r in residuals), sum(fit["rss"] for fit in separate.values())
    constraints = 2 * (len(names) - 1)
    pooled = _curve_seed_sd([v for curve in cells for v in curve])
    variance_of_mean = (pooled["sd"] or 0.0) ** 2 * _mean([1.0 / v.size for curve in cells for v in curve])
    judged = variance_of_mean > 0.0
    excess_over_noise = (rss_shared - rss_separate) / constraints / variance_of_mean if judged else None
    critical = float(f_distribution.ppf(1.0 - SHAPES_DIFFER_LEVEL, constraints, pooled["df"])) if judged else None
    return {
        "curves": names,
        "n_points": int(sum(x.size for x in xs)),
        "n_parameters": {"shared_shape": 2 + 3 * len(names), "separate_shapes": 5 * len(names)},
        "shape": {
            "transition_width_efolds": width,
            "end_to_rise_slope_ratio": 1.0 - share,
            "bend_resolved_by": [o for o, yes in zip(names, resolving[0]) if yes],
        },
        "locations": {
            o: {
                "position": _position(i),
                "p": float(math.exp(location[i])),
                "rise_slope_per_decade": float(coefs[i, 1]) * math.log(10.0),
                "level": float(coefs[i, 0]),
                "rss": float(residuals[i] @ residuals[i]),
            }
            for i, o in enumerate(names)
        },
        "log_knee_ratio": _reported("log_knee_ratio"),
        **({"log_level_ratio": _reported("log_level_ratio")} if level_ratios else {}),
        "collapse": {
            "rss_shared_shape": rss_shared,
            "rss_separate_shapes": rss_separate,
            "n_shape_constraints": constraints,
            "separate_shapes": {
                o: {k: fit[k] for k in ("transition_width_efolds", "end_to_rise_slope_ratio", "rss")} for o, fit in separate.items()
            },
            "seed_variance_of_a_capacity_mean": variance_of_mean if judged else None,
            "seed_degrees_of_freedom": pooled["df"],
            "excess_mean_square_over_seed_variance": excess_over_noise,
            "critical_value": critical,
            "shapes_differ": bool(excess_over_noise > critical) if judged else None,
        },
    }


def _first_crossing(epochs: Sequence[int], values: Sequence[float], level: float) -> float | None:
    """First epoch at which `values` reaches `level`, interpolated in log epoch between readouts."""
    for i, value in enumerate(values):
        if value >= level:
            if i == 0:
                return float(epochs[0])
            frac = (level - values[i - 1]) / (value - values[i - 1])
            return float(math.exp(math.log(epochs[i - 1]) + frac * (math.log(epochs[i]) - math.log(epochs[i - 1]))))
    return None


def trajectory_epoch_summary(
    epochs: Sequence[int],
    *,
    shared: Sequence[float],
    reuse: Sequence[float],
    individual: Sequence[float],
) -> dict[str, Any]:
    """`E_gen`, `E_mem`, `W` and the turnover of held-out gain along one capacity's trajectory.

    `E_gen`: first epoch at which `delta_h_shared_cal` reaches `E_GEN_PEAK_FRACTION` of its peak (an upper
    bound when that is the first readout). `E_mem`: first epoch at which `delta_h_individual` reaches
    `E_MEM_INDIVIDUAL_BITS`. `reuse_turned_over`: `delta_h_reuse` ends more than `TURNOVER_MIN_DROP_BITS`
    below its trajectory peak, which sits at `epoch_of_peak_reuse`. `W = E_mem / E_gen` when both exist.
    """
    peak_shared = max(shared)
    e_gen = _first_crossing(epochs, shared, E_GEN_PEAK_FRACTION * peak_shared) if peak_shared > 0.0 else None
    e_mem = _first_crossing(epochs, individual, E_MEM_INDIVIDUAL_BITS)
    i_peak = int(np.argmax(reuse))
    return {
        "epochs": [int(e) for e in epochs],
        "E_gen": e_gen,
        "E_gen_at_first_readout": e_gen is not None and e_gen == float(epochs[0]),
        "E_mem": e_mem,
        "max_delta_h_individual": float(max(individual)),
        "W": e_mem / e_gen if e_mem is not None and e_gen is not None else None,
        "epoch_of_peak_reuse": int(epochs[i_peak]),
        "reuse_drop_after_peak": float(reuse[i_peak] - reuse[-1]),
        "reuse_turned_over": bool(reuse[i_peak] - reuse[-1] > TURNOVER_MIN_DROP_BITS),
    }


def load_knee_receipts(out_dir: Path | str) -> list[dict[str, Any]]:
    """Every run's latest receipt: the complete one under `runs/`, else the running one under `partial_runs/`."""
    by_run: dict[str, dict[str, Any]] = {}
    for folder in ("partial_runs", "runs"):
        for path in sorted((Path(out_dir) / folder).glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc.get("schema") == RUN_RECEIPT_SCHEMA and doc["trajectory"]:
                by_run[doc["run_id"]] = doc
    return [by_run[k] for k in sorted(by_run)]


def load_prior_supply_receipts(design: Mapping[str, Any], receipts_root: Path | str) -> dict[str, dict[str, Any]]:
    """Source (i): the earlier study's random-pool receipts cited by the design, read as they are.

    Per set and objective: file, optimizer, schedule (with its warmup, batch, optimizer steps per epoch and
    the epoch its cooldown starts, where recorded), size, final `c_tot` / `c_core` (bits per total /
    non-embedding parameter) and `c_tot` at every epoch the receipt evaluated. A missing file is reported
    as `available: false`.
    """
    block = design["prior_supply_receipts"]
    out: dict[str, dict[str, Any]] = {}
    for set_name, by_objective in block["sets"].items():
        out[set_name] = {}
        for objective, rel in by_objective.items():
            rel_path = f"{block['root']}/{rel}"
            path = Path(receipts_root) / rel_path
            entry: dict[str, Any] = {"path": rel_path, "available": path.is_file()}
            if entry["available"]:
                doc = json.loads(path.read_text(encoding="utf-8"))
                last = doc["evaluations"][-1]
                entry.update(
                    {
                        "sha256": sha256_file(path),
                        "optimizer": doc.get("optimizer", block["optimizer_when_unrecorded"]),
                        "optimizer_recorded_in_receipt": "optimizer" in doc,
                        "lr_schedule": doc.get("lr_schedule"),
                        "warmup_steps": doc.get("warmup_steps"),
                        "batch_size_global": doc.get("batch_size_global"),
                        "cooldown_trigger_epoch": doc.get("cooldown_trigger_epoch"),
                        "steps_per_epoch": (
                            float(last["global_step"]) / float(last["epoch"]) if "global_step" in last else None
                        ),
                        "n_params_total": int(doc["n_params_total"]),
                        "pool_multiplier": doc.get("multiplier"),
                        "epochs": int(doc["epoch_done"]),
                        "takeoff_epoch": doc.get("e_takeoff"),
                        "c_tot_final": float(doc["final_eval"]["bits_per_total_param"]),
                        "c_core_final": float(doc["final_eval"]["bits_per_non_emb_param"]),
                        "c_tot_by_epoch": {
                            str(int(e["epoch"])): max(0.0, float(e["bits_per_total_param"])) for e in doc["evaluations"]
                        },
                    }
                )
            out[set_name][objective] = entry
    return out


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _curve_rows(cell: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Seed-mean row per capacity of one objective and epoch, sorted by realized total parameters."""
    rows: list[dict[str, Any]] = []
    for scale_id, points in cell.items():
        row: dict[str, Any] = {"scale_id": scale_id, "n_seeds": len(points)}
        row.update({key: _mean([p[key] for p in points]) for key in PARAMETER_COUNT_KEYS + CURVE_METRICS})
        for key in PROBE_METRICS:
            values = [p["frozen_probes"][key] for p in points if p.get("frozen_probes") and p["frozen_probes"][key] is not None]
            row[key] = _mean(values) if values else None
        d_tokens = float(points[0]["d_tokens"])
        row["saved_traffic_bits_per_param"] = d_tokens * max(0.0, float(LOG2_20) - row["L_T"]) / row["n_params_total"]
        row["individual_bits_per_param"] = d_tokens * max(0.0, row["L_H_cal"] - row["L_T"]) / row["n_params_total"]
        row["delta_h_reuse_by_seed"] = [float(p["delta_h_reuse"]) for p in points]
        row["common_holdout_delta_h_reuse_by_seed"] = [
            float(p["common_holdout"]["delta_h_reuse"]) for p in points if p.get("common_holdout")
        ]
        rows.append(row)
    return sorted(rows, key=lambda r: r["n_params_total"])


def _plateau(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The flat top of the reusable-gain curve, read against seed spread rather than against a fit.

    `seed_spread_bits_per_res` is the spread of `delta_h_reuse` over a cell's seeds, the only error bar the
    sweep measures, and it is far smaller on the plateau than in the over-capacity regime: a step between
    neighbouring capacities counts as `resolved` only against the larger of the two spreads it joins.
    `share_at_smallest_capacity` is how much of the best gain the smallest capacity already reaches. A flat top
    with a resolved lower edge and no resolved step inside it is a plateau and not a peak, however well an
    interpolated maximum is placed within it, and this reads it without any supply constant.
    """
    spread = {
        r["scale_id"]: (max(r["delta_h_reuse_by_seed"]) - min(r["delta_h_reuse_by_seed"]) if len(r["delta_h_reuse_by_seed"]) > 1 else None)
        for r in rows
    }
    best = max(rows, key=lambda r: r["delta_h_reuse"])
    steps = []
    for lo, hi in zip(rows, rows[1:]):
        bars = [spread[r["scale_id"]] for r in (lo, hi) if spread[r["scale_id"]] is not None]
        step = hi["delta_h_reuse"] - lo["delta_h_reuse"]
        steps.append(
            {"from": lo["scale_id"], "to": hi["scale_id"], "step_bits_per_res": step, "resolved": abs(step) > max(bars) if bars else None}
        )
    return {
        "seed_spread_bits_per_res": spread,
        "best_capacity": best["scale_id"],
        "share_at_smallest_capacity": rows[0]["delta_h_reuse"] / best["delta_h_reuse"] if best["delta_h_reuse"] > 0.0 else None,
        "n_params_at_smallest_capacity": int(rows[0]["n_params_total"]),
        "steps": steps,
    }


def _calibration_by_capacity(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What temperature scaling does to the reusable gain at each capacity: how over-capacity failure happens.

    The gain is read after calibration, `delta_h_reuse = H_0 - L_H_cal`. `correction_bits_per_res = L_H -
    L_H_cal` is the work calibration did on the very set the gain is read on and `uncalibrated_bits_per_res =
    H_0 - L_H` is the gain before it. Above the knee the uncalibrated gain goes negative -- the model spends
    more per held-out residue than a uniform code -- and what is reported is what survives flattening the
    predictive distribution by `fold_temperature`. Over-capacity failure is therefore calibration collapse and
    not a gentle loss of generalization; the two differ in what they imply about a model's usable likelihoods.
    Across the plateau the correction is a thousandth of a bit, so the stretch of curve that carries the knee
    is read essentially uncalibrated.
    """
    out = {}
    for row in rows:
        correction = row["L_H"] - row["L_H_cal"]
        out[row["scale_id"]] = {
            "correction_bits_per_res": correction,
            "uncalibrated_bits_per_res": float(LOG2_20) - row["L_H"],
            "fold_temperature": row["T_F_star"],
            "correction_over_gain": correction / row["delta_h_reuse"] if row["delta_h_reuse"] > 0.0 else None,
        }
    return out


def _tier_offset(objectives: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The bias in the memorization gap, measured in-sweep from the cells that stored nothing.

    `delta_h_individual = L_H_cal - L_T_cal` is a difference between two fixed evaluation sets, so it carries
    whatever difference in difficulty they have, the same at every capacity; in `delta_h_reuse` the same bias
    is a constant offset that moves no knee. Individual storage cannot be negative, so a cell whose seed-mean
    gap is negative stored nothing and its gap is that bias alone. The estimate is the mean over those cells,
    and demand at the knee is reported both with it and without it, which is the one place it matters.
    """
    cells = [
        (objective, row["scale_id"], int(epoch), row["delta_h_individual"])
        for objective, block in objectives.items()
        for epoch, rows in block["curves"].items()
        for row in rows
        if row["delta_h_individual"] < 0.0
    ]
    return {
        "bits_per_res": _mean([gap for *_, gap in cells]) if cells else None,
        "n_cells": len(cells),
        "from_cells": sorted({f"{objective}/{scale_id}" for objective, scale_id, _, _ in cells}),
    }


def _apply_tier_offset(objectives: Mapping[str, Mapping[str, Any]], offset: Mapping[str, Any], d_tokens: int) -> None:
    """Write the tier-offset-corrected in-sweep supply beside the uncorrected one, at the same capacity."""
    bias = offset["bits_per_res"]
    for block in objectives.values():
        for epoch, entry in block["in_sweep_supply"].items():
            row = next(r for r in block["curves"][epoch] if r["scale_id"] == entry["individual_bits_per_param_max_at"])
            entry["individual_bits_per_param_max_tier_offset_corrected"] = (
                None if bias is None else d_tokens * max(0.0, row["delta_h_individual"] - bias) / row["n_params_total"]
            )


def _supply_against_capacity(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Individual storage per parameter against capacity at one epoch, and what bounds it.

    `S(t) = c(t) P` presumes a parameter holds the same number of bits however many parameters there are, so
    the spread of `individual_bits_per_param` over the capacities of one epoch confronts the product form
    itself. `log_slope` is the slope of stored bits against `P` between neighbouring capacities: near 1 the
    stored bits track the parameters, the measurement is bounded by capacity and reads as a supply; near 0 the
    corpus and the horizon are the bound, and the measurement is of what this corpus asked of those parameters
    rather than of what a parameter can hold.
    """
    per_capacity = {r["scale_id"]: r["individual_bits_per_param"] for r in rows}
    positive = [v for v in per_capacity.values() if v > 0.0]
    return {
        "bits_per_param": per_capacity,
        "fold_range": float(max(positive) / min(positive)) if len(positive) >= 2 else None,
        "log_slope": [
            {
                "from": lo["scale_id"],
                "to": hi["scale_id"],
                "value": float(
                    math.log(hi["individual_bits_per_param"] * hi["n_params_total"] / (lo["individual_bits_per_param"] * lo["n_params_total"]))
                    / math.log(hi["n_params_total"] / lo["n_params_total"])
                ),
            }
            for lo, hi in zip(rows, rows[1:])
            if lo["individual_bits_per_param"] > 0.0 and hi["individual_bits_per_param"] > 0.0 and hi["n_params_total"] != lo["n_params_total"]
        ],
    }


def _knees(rows: Sequence[Mapping[str, Any]], *, n_draws: int, rng: np.random.Generator) -> dict[str, Any]:
    log_p = np.log([r["n_params_total"] for r in rows])
    gain = [r["delta_h_reuse"] for r in rows]
    enough = len(rows) >= 3
    hinge = smooth_hinge_knees(log_p, gain) or {"fit": None, "bend_center": None, "half_slope": None}
    return {
        "n_capacities": len(rows),
        "bend_center": hinge["bend_center"],
        "interior_maximum": interior_maximum(log_p, gain) if enough else None,
        "half_slope": hinge["half_slope"],
        "elbow": two_segment_elbow(log_p, gain),
        "smooth_hinge_fit": hinge["fit"],
        "bootstrap": bootstrap_knees(log_p, [r["delta_h_reuse_by_seed"] for r in rows], n_draws=n_draws, rng=rng) if enough else None,
    }


def _objective_block(
    receipts: Sequence[Mapping[str, Any]], objective: str, *, n_draws: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Curves, knees, regimes, per-capacity trajectory epochs and in-sweep supply of one objective on one corpus."""
    cells: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for receipt in sorted(receipts, key=lambda r: int(r["run_spec"]["seed"])):
        if receipt["run_spec"]["objective"] == objective:
            for point in receipt["trajectory"]:
                cells[int(point["epoch"])][receipt["run_spec"]["scale_id"]].append(
                    {**point, **receipt["parameter_counts"], "d_tokens": receipt["corpus"]["realized_d_tokens"]}
                )
    curves = {epoch: _curve_rows(cells[epoch]) for epoch in sorted(cells)}
    knees = {epoch: _knees(rows, n_draws=n_draws, rng=rng) for epoch, rows in curves.items()}

    def _has_turnover(epoch: int) -> bool:
        found = knees[epoch]["interior_maximum"]
        return found is not None and found["position"] == "interior"

    first_turnover = next((epoch for epoch in knees if _has_turnover(epoch)), None)
    capacities: dict[str, Any] = {}
    for scale_id in sorted({r["scale_id"] for rows in curves.values() for r in rows}, key=lambda s: parse_nominal_params(s)[1]):
        series = [(epoch, row) for epoch, rows in curves.items() for row in rows if row["scale_id"] == scale_id]
        capacities[scale_id] = trajectory_epoch_summary(
            [epoch for epoch, _ in series],
            shared=[row["delta_h_shared_cal"] for _, row in series],
            reuse=[row["delta_h_reuse"] for _, row in series],
            individual=[row["delta_h_individual"] for _, row in series],
        )
    in_sweep: dict[str, Any] = {}
    for epoch, rows in curves.items():
        top = max(rows, key=lambda r: r["individual_bits_per_param"])
        in_sweep[str(epoch)] = {
            "individual_bits_per_param_max": top["individual_bits_per_param"],
            "individual_bits_per_param_max_at": top["scale_id"],
            "saved_traffic_bits_per_param_at_smallest_capacity": rows[0]["saved_traffic_bits_per_param"],
            "smallest_capacity": rows[0]["scale_id"],
            "against_capacity": _supply_against_capacity(rows),
        }
    return {
        "curves": {str(epoch): rows for epoch, rows in curves.items()},
        "knees": {str(epoch): knee for epoch, knee in knees.items()},
        "regimes": {
            "first_epoch_with_interior_maximum": first_turnover,
            "capacity_limited_elbow_p": {
                str(e): k["elbow"]["p"] for e, k in knees.items() if k["elbow"] and (first_turnover is None or e < first_turnover)
            },
            "over_capacity_maximum_p": {str(e): k["interior_maximum"]["p"] for e, k in knees.items() if _has_turnover(e)},
        },
        "capacities": capacities,
        "plateau": {str(epoch): _plateau(rows) for epoch, rows in curves.items()},
        "calibration": {str(epoch): _calibration_by_capacity(rows) for epoch, rows in curves.items()},
        "in_sweep_supply": in_sweep,
    }


def _random_pool_supply(receipts: Sequence[Mapping[str, Any]], *, warmup_steps: int) -> dict[str, dict[str, Any]]:
    """Source (iii): this trainer's random-pool memorization, `objective -> scale -> c(t)` by epoch.

    The runs under `warmup_steps`, the sweep's own warmup (the warmup control is read by `_supply_clock`); a
    scale with several of them is their mean at each epoch, over the `n_runs_by_epoch` that reached it.
    """
    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for receipt in receipts:
        spec = receipt["run_spec"]
        if int(spec["warmup_steps"]) == int(warmup_steps):
            grouped[spec["objective"]][spec["scale_id"]].append(receipt)
    out: dict[str, dict[str, Any]] = {}
    for objective, by_scale in grouped.items():
        out[objective] = {}
        for scale_id, runs in by_scale.items():
            points: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
            for run in runs:
                for point in run["trajectory"]:
                    points[int(point["epoch"])].append(point)
            out[objective][scale_id] = {
                "n_params_total": int(runs[0]["parameter_counts"]["n_params_total"]),
                "pool_tokens": int(runs[0]["corpus"]["realized_d_tokens"]),
                "n_runs_by_epoch": {str(e): len(points[e]) for e in sorted(points)},
                **{
                    name: {str(e): _mean([float(p[key]) for p in points[e]]) for e in sorted(points)}
                    for name, key in (("c_tot_by_epoch", "c_tot_t"), ("c_core_by_epoch", "c_core_t"), ("L_T_by_epoch", "L_T"))
                },
            }
    return out


def _supply_sources(
    epoch: int,
    *,
    prior: Mapping[str, Mapping[str, Any]],
    pool: Mapping[str, Mapping[str, Any]],
    objectives: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    """`source -> objective -> c_tot` (bits/param) at one epoch, for every source with a value."""
    key = str(epoch)
    sources: dict[str, dict[str, float]] = {}
    for set_name, by_objective in prior.items():
        ready = {o: e for o, e in by_objective.items() if e["available"]}
        sources[f"prior_receipts/{set_name}/final"] = {o: e["c_tot_final"] for o, e in ready.items()}
        sources[f"prior_receipts/{set_name}/epoch_{key}"] = {
            o: e["c_tot_by_epoch"][key] for o, e in ready.items() if key in e["c_tot_by_epoch"]
        }
    sources["in_sweep/individual_bits_per_param_max"] = {
        o: block["in_sweep_supply"][key]["individual_bits_per_param_max"]
        for o, block in objectives.items()
        if key in block["in_sweep_supply"]
    }
    sources["in_sweep/individual_bits_per_param_max_tier_offset_corrected"] = {
        o: block["in_sweep_supply"][key]["individual_bits_per_param_max_tier_offset_corrected"]
        for o, block in objectives.items()
        if key in block["in_sweep_supply"] and block["in_sweep_supply"][key].get("individual_bits_per_param_max_tier_offset_corrected") is not None
    }
    for scale_id in sorted({s for by_scale in pool.values() for s in by_scale}):
        sources[f"random_pool/{scale_id}/epoch_{key}"] = {
            o: by_scale[scale_id]["c_tot_by_epoch"][key]
            for o, by_scale in pool.items()
            if scale_id in by_scale and key in by_scale[scale_id]["c_tot_by_epoch"]
        }
    return {name: values for name, values in sources.items() if values}


def _reference_supply_at(entry: Mapping[str, Any], epoch: float) -> float | None:
    """An earlier receipt's `c_tot` at an epoch of its own, whole or not: linear in log epoch between its readouts
    up to its cooldown, proportional to the epoch before the first, and None past the last (not extrapolated)."""
    cooldown = entry["cooldown_trigger_epoch"]
    points = sorted((int(e), c) for e, c in entry["c_tot_by_epoch"].items() if cooldown is None or int(e) <= int(cooldown))
    epochs, values = [e for e, _ in points], [c for _, c in points]
    if epoch > epochs[-1]:
        return None
    if epoch <= epochs[0]:
        return float(values[0] * epoch / epochs[0])
    return float(np.interp(math.log(epoch), np.log(epochs), values))


def _marginal_only_baseline(train: Mapping[str, Any]) -> dict[str, Any]:
    """The baseline an argmax accuracy has to beat, measured where the counts were recorded and expected otherwise.

    A run that recorded the letter counts of the positions it scored gives the baseline exactly. One that did
    not gives it in expectation from the number of residues evaluated, which is a property of the pool and
    needs nothing from the run -- so every receipt already on disk is read against a baseline rather than
    against an assumed `1 / 20`.
    """
    counts = train.get("scored_token_counts")
    if counts:
        total = sum(int(c) for c in counts)
        return {
            "marginal_only_accuracy": max(int(c) for c in counts) / float(total),
            "marginal_only_basis": "measured: the letter counts of the positions this run scored",
        }
    if "total_residues" not in train:
        return {"marginal_only_accuracy": None, "marginal_only_basis": None}
    return {
        "marginal_only_accuracy": _marginal_only_accuracy(int(train["total_residues"])),
        "marginal_only_basis": (
            f"expected over {int(train['total_residues'])} residues of a uniform pool; this run recorded no "
            f"letter counts"
        ),
    }


@functools.lru_cache(maxsize=64)
def _marginal_only_accuracy(n_residues: int, n_bins: int = 20) -> float:
    """The accuracy reached by predicting one letter, knowing only the pool's realized composition.

    A pool of independent uniform draws has a most frequent letter above `1 / n_bins` by sampling alone, so a
    model that learned the letter marginal and nothing about any individual residue still beats `1 / n_bins`.
    Measuring an argmax accuracy against `1 / n_bins` credits that sampling excess as stored content, and at
    the sizes evaluated here the excess is the size of the effects being looked for.

    Read over the distinct residues evaluated, not the scored predictions: re-masking one residue across draws
    does not add an independent letter, so the scored count would understate the excess.
    """
    if n_residues <= 0:
        raise ValueError("A marginal-only baseline needs at least one residue")
    rng = np.random.default_rng(MARGINAL_BASELINE_SEED)
    draws = rng.multinomial(int(n_residues), [1.0 / n_bins] * n_bins, size=MARGINAL_BASELINE_DRAWS)
    return float((draws.max(axis=1) / float(n_residues)).mean())


def _scored_fraction(receipts: Sequence[Mapping[str, Any]], objectives: Sequence[str]) -> dict[str, Any]:
    """`SCORED_FRACTION_PER_PASS` beside the fraction the receipts' own readouts scored, and the passes that
    equalizing scored residues puts to one autoregressive pass.

    The exact causal NLL scores every position of one pass; the masked readouts average `eval_draws` draws, so
    their scored positions are that many passes' worth. Measuring it keeps the closed form honest: a readout
    that scored a different fraction than the objective claims would show up here.
    """
    out: dict[str, Any] = {}
    for objective in objectives:
        measured = []
        for receipt in (r for r in receipts if str(r["run_spec"]["objective"]) == objective):
            for point in receipt["trajectory"]:
                train = point.get("splits", {}).get("train", {})
                scored = train.get("n_positions_scored") or train.get("n_masked_positions_evaluated")
                if not scored or not train.get("total_residues"):
                    continue
                # Read the draw count only where a readout needs interpreting: a receipt that never scored its
                # training set, which is every natural-corpus run, then needs none.
                draws = 1 if objective == "ar" else int(receipt["run_spec"]["eval_draws"])
                measured.append(float(scored) / draws / float(train["total_residues"]))
        closed = SCORED_FRACTION_PER_PASS.get(objective)
        out[objective] = {
            "closed_form": closed,
            "measured_at_readout": _mean(measured) if measured else None,
            "n_readouts": len(measured),
            "passes_per_ar_pass": SCORED_FRACTION_PER_PASS["ar"] / closed if closed else None,
        }
    return out


def _storage_against_scored_fraction(
    receipts: Sequence[Mapping[str, Any]], scale_id: str, scored: Mapping[str, Mapping[str, Any]], *, warmup_steps: int
) -> dict[str, Any]:
    """Per objective on one pool: what a pass scores against what the run has stored at its last readout.

    `train_token_accuracy` is an argmax accuracy on the pool the run trained on, so unlike `bits_per_param` it
    does not depend on the loss the objective is read with -- for all-ratio diffusion that readout is a bound
    on the loss and not the loss. `inversions` lists the ordered pairs where the objective that scores the
    larger fraction of every pass has stored the smaller amount after at least as many optimizer steps: no
    correction by scored residues can account for one, because it predicts the opposite order. The step
    condition is what keeps a shorter horizon from reading as an inversion.
    """
    chosen: dict[str, Mapping[str, Any]] = {}
    for receipt in receipts:
        spec = receipt["run_spec"]
        # One run per objective: the sweep's own warmup, not the control pair's, and of those the longest horizon.
        if str(spec["scale_id"]) != str(scale_id) or int(spec.get("warmup_steps", warmup_steps)) != int(warmup_steps):
            continue
        objective = str(spec["objective"])
        if objective not in chosen or int(receipt["trajectory"][-1]["epoch"]) > int(chosen[objective]["trajectory"][-1]["epoch"]):
            chosen[objective] = receipt
    by_objective: dict[str, Any] = {}
    for objective, receipt in chosen.items():
        point = _pool_readout(receipt)
        train = point.get("splits", {}).get("train", {})
        by_objective[objective] = {
            "scored_fraction": scored.get(objective, {}).get("closed_form"),
            "epoch": int(point["epoch"]),
            "optimizer_steps": int(point["global_step"]),
            "bits_per_param": float(point["c_tot_t"]),
            "memorized_bits": float(point["memorized_bits"]),
            "readout_bits_per_res_below_uniform": float(point["H_ref"]) - float(point["H_t"]),
            "train_token_accuracy": float(train["token_accuracy"]) if "token_accuracy" in train else None,
            "chance_token_accuracy": 2.0 ** -float(point["H_ref"]),
            **_marginal_only_baseline(train),
        }
    inversions = [
        [more, less]
        for more, a in by_objective.items()
        for less, b in by_objective.items()
        if more != less and a["scored_fraction"] and b["scored_fraction"]
        and a["scored_fraction"] > b["scored_fraction"] and a["bits_per_param"] < b["bits_per_param"]
        and a["optimizer_steps"] >= b["optimizer_steps"]
    ]
    return {"scale_id": str(scale_id), "by_objective": by_objective, "inversions": inversions}


def _pool_readout(receipt: Mapping[str, Any]) -> Mapping[str, Any]:
    """A pool run's last readout, with every field the storage comparison reads present.

    The comparison reports that one objective stored less after at least as many updates, so each of these is
    load-bearing: a missing step count would have to be read as zero and would let any pair qualify, and a
    missing storage figure would read as nothing stored. Fail naming the run and every field it lacks.
    """
    point = receipt["trajectory"][-1]
    missing = [field for field in POOL_READOUT_FIELDS if point.get(field) is None]
    if missing:
        spec = receipt["run_spec"]
        raise ValueError(
            f"{spec['objective']} at {spec['scale_id']}, epoch {point.get('epoch')}: a pool readout carries no "
            f"{', '.join(missing)}, and the storage comparison reads each of them"
        )
    return point


def _nearer_clock(measured: float, by_clock: Mapping[str, float | None]) -> str | None:
    """The clock whose value lies nearer the measured one in bits/param; None without both or on a tie."""
    if None in by_clock.values() or len(set(by_clock.values())) < 2:
        return None
    return min(by_clock, key=lambda clock: abs(measured - by_clock[clock]))


def _supply_clock(
    design: Mapping[str, Any],
    prior: Mapping[str, Mapping[str, Any]],
    pool: Mapping[str, Mapping[str, Any]],
    pool_receipts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Whether random-pool supply follows passes over the pool or optimizer steps, with both predictions stated.

    The earlier receipts all ran 25 to 51 optimizer steps per epoch, so they cannot tell a supply that grows
    with passes from one that grows with steps. The design's clock pool (`supply_clock.scale`) takes more steps
    per epoch on a pool of the reference receipts' size. Per objective and readout epoch `e` of that pool:

    - `predicted`: the reference receipt's `c_tot` at its epoch `e` (`passes`) and at the optimizer step the
      pool has reached, its epoch `e * steps_per_epoch / reference steps_per_epoch` (`steps`); available with
      the reference receipts alone, before any run of this sweep. `separating_epoch` is the first readout at
      which the two differ by `separation_bits_per_param`.
    - `measured`: the pool's `c_tot` (`_random_pool_supply`) and the clock it lies nearer.
    - `against_step_matched_pool`: the same test inside this sweep, free of the reference receipts' schedule.
      The step-matched pool is smaller at the same tokens per parameter, batch and warmup steps, so it takes
      fewer steps per epoch; the clock pool at epoch `e` is set beside it at epoch `e` (`passes`) and at the
      readout within `STEP_MATCH_TOLERANCE` of the same optimizer step (`steps`).
    - `warmup_control`: the pair of runs that differ only in their warmup, the sweep's against the reference
      receipts', with the first readout at which each, and the reference receipt, reaches
      `separation_bits_per_param` (`onset_epoch`).

    `stated_before_the_pool_ran` is the design's text, written before any pool receipt existed.
    """
    clock = design["supply_clock"]
    scale, matched_scale = str(clock["scale"]), str(clock["step_matched_scale"])
    margin = float(clock["separation_bits_per_param"])
    batch, sweep_warmup = int(design["training"]["global_batch_size"]), int(design["training"]["warmup_steps"])
    steps = {s: math.ceil(random_pool_tokens(design, s) / RANDOM_POOL_SEQ_LEN / batch) for s in (scale, matched_scale)}
    reference = prior[str(clock["reference_set"])]
    scored = _scored_fraction(pool_receipts, [str(o) for o in design["objectives"]])
    control_warmup = int(design["random_pool"]["warmup_control_steps"])
    runs = {
        (r["run_spec"]["objective"], r["run_spec"]["scale_id"], int(r["run_spec"]["seed"]), int(r["run_spec"]["warmup_steps"])): r
        for r in pool_receipts
    }

    def _onset(curve: Mapping[str, float]) -> int | None:
        return next((e for e in sorted(int(x) for x in curve) if curve[str(e)] >= margin), None)

    objectives: dict[str, Any] = {}
    for objective in (str(o) for o in design["objectives"]):
        ref = reference.get(objective, {"available": False})
        timed = ref["available"] and ref["steps_per_epoch"] is not None
        predicted = {
            str(e): {
                "passes": _reference_supply_at(ref, e),
                "steps": _reference_supply_at(ref, e * steps[scale] / ref["steps_per_epoch"]),
            }
            for e in (_horizon(design, objective, parse_nominal_params(scale)[1])[1] if timed else ())
        }
        by_scale = pool.get(objective, {})
        measured = by_scale.get(scale, {}).get("c_tot_by_epoch", {})
        matched = by_scale.get(matched_scale, {}).get("c_tot_by_epoch", {})
        in_sweep: dict[str, Any] = {}
        for e, c in measured.items():
            same_step = min(matched, key=lambda x: abs(math.log(int(x) * steps[matched_scale] / (int(e) * steps[scale]))), default=None)
            if same_step is not None and abs(math.log(int(same_step) * steps[matched_scale] / (int(e) * steps[scale]))) > STEP_MATCH_TOLERANCE:
                same_step = None
            by_clock = {"passes": matched.get(e), "steps": matched[same_step] if same_step is not None else None}
            if any(v is not None for v in by_clock.values()):
                in_sweep[e] = {
                    "measured": c,
                    **by_clock,
                    "steps_at_epoch": int(same_step) if same_step is not None else None,
                    "nearer": _nearer_clock(c, by_clock),
                }
        control = next(
            (
                {"scale_id": s, "seed": seed, "c_tot_by_epoch": {str(w): {str(p["epoch"]): float(p["c_tot_t"]) for p in runs[o, s, seed, w]["trajectory"]} for w in (sweep_warmup, control_warmup)}}
                for (o, s, seed, w) in runs
                if o == objective and w == control_warmup and (o, s, seed, sweep_warmup) in runs
            ),
            None,
        )
        if control is not None:
            control["onset_epoch"] = {
                **{w: _onset(curve) for w, curve in control["c_tot_by_epoch"].items()},
                "reference": _onset(ref["c_tot_by_epoch"]) if ref["available"] else None,
            }
        objectives[objective] = {
            "onset_epoch_by_pool": {s: _onset(by_scale[s]["c_tot_by_epoch"]) for s in sorted(by_scale)},
            "last_epoch_by_pool": {s: max((int(e) for e in by_scale[s]["c_tot_by_epoch"]), default=None) for s in sorted(by_scale)},
            "reference": (
                {k: ref[k] for k in ("path", "steps_per_epoch", "warmup_steps", "batch_size_global", "n_params_total")} if ref["available"] else None
            ),
            "predicted": predicted,
            "separating_epoch": next(
                (int(e) for e, p in predicted.items() if None not in p.values() and abs(p["steps"] - p["passes"]) >= margin), None
            ),
            "measured": {e: {"c_tot": c, "nearer": _nearer_clock(c, predicted[e]) if e in predicted else None} for e, c in measured.items()},
            "against_step_matched_pool": in_sweep,
            "warmup_control": control,
        }
    return {
        "scale_id": scale,
        "step_matched_scale_id": matched_scale,
        "steps_per_epoch": steps,
        "global_batch_size": batch,
        "warmup_steps": sweep_warmup,
        "warmup_control_steps": control_warmup,
        "reference_set": str(clock["reference_set"]),
        "separation_bits_per_param": margin,
        "stated_before_the_pool_ran": dict(clock["stated_before_the_pool_ran"]),
        "scored_fraction_per_pass": scored,
        "storage_against_scored_fraction": _storage_against_scored_fraction(
            pool_receipts, matched_scale, scored, warmup_steps=sweep_warmup
        ),
        "objectives": objectives,
    }


def _supply_clock_reading(block: Mapping[str, Any]) -> list[str]:
    stated, scale, matched_scale = block["stated_before_the_pool_ran"], block["scale_id"], block["step_matched_scale_id"]
    lines = [
        f"Supply clock: does random-pool supply follow passes over the pool or optimizer steps? Stated on {stated['date']}, "
        f"before the pool ran. {stated['evidence']}",
        f"  If it follows steps: {stated['if_steps']}",
        f"  If it follows passes: {stated['if_passes']}",
        f"  Warmup control: {stated['warmup_control']}",
    ]
    scored = block["scored_fraction_per_pass"]
    closed = {o: e for o, e in scored.items() if e["closed_form"] is not None}
    held = block["storage_against_scored_fraction"]
    if closed:
        shown = ", ".join(
            f"{o} {e['closed_form']:.3f}"
            + ("" if e["measured_at_readout"] is None else f" (the readouts scored {e['measured_at_readout']:.3f} over {e['n_readouts']})")
            for o, e in closed.items()
        )
        equalized = ", ".join(f"{e['passes_per_ar_pass']:.1f} {o}" for o, e in closed.items() if o != "ar")
        lines.append(
            "  Passes and optimizer steps both count update opportunities and neither counts what the objective scores. "
            f"Scored fraction of a pass's residues, in closed form: {shown}. Equalizing scored residues puts {equalized} "
            "passes to one ar pass. That is the correction a natural corpus admits in closed form; what a pass can "
            "address is a further and different quantity, and the fractions that isolate it are properties of the "
            "keyed-payload geometry they are measured on, so none of them is used here."
        )
    if held["by_objective"]:
        each = "; ".join(
            f"{o} scores {e['scored_fraction']:.3f} and holds {e['bits_per_param']:.4f} bits/param"
            + (
                f" at training-set token accuracy {e['train_token_accuracy']:.4f} against "
                f"{e['chance_token_accuracy']:.4f} by chance and {e['marginal_only_accuracy']:.4f} by predicting "
                f"one letter ({e['marginal_only_basis']}), so it is "
                + (
                    f"{e['train_token_accuracy'] - e['marginal_only_accuracy']:+.6f} over the latter"
                    if e["marginal_only_accuracy"] is not None
                    else "unreadable without a baseline"
                )
                if e["train_token_accuracy"] is not None and e["marginal_only_accuracy"] is not None
                else f" at training-set token accuracy {e['train_token_accuracy']:.4f} against {e['chance_token_accuracy']:.4f} by chance"
                if e["train_token_accuracy"] is not None
                else ""
            )
            + f", its readout {e['readout_bits_per_res_below_uniform']:.6f} bits/res below the uniform entropy "
            f"({e['memorized_bits']:.0f} bits in all) at epoch {e['epoch']}, {e['optimizer_steps']} steps"
            for o, e in held["by_objective"].items()
        )
        lines.append(f"  What each objective scores against what it has stored, {held['scale_id']} pool at its last readout: {each}.")
        base = block["objectives"].get("ar", {}).get("onset_epoch_by_pool", {}).get(matched_scale)
        margin = block["separation_bits_per_param"]
        onsets, ratios = [], []
        for o, entry in block["objectives"].items():
            if matched_scale not in entry["onset_epoch_by_pool"]:
                continue
            got, last = entry["onset_epoch_by_pool"][matched_scale], entry["last_epoch_by_pool"][matched_scale]
            onsets.append(f"{o} " + (f"epoch {got}" if got is not None else f"nothing within {last}"))
            if o != "ar" and base and o in closed:
                measured = (got / base) if got is not None else (last / base)
                ratios.append(
                    f"{o} " + ("" if got is not None else "at least ") + f"x{measured:.1f} against the "
                    f"x{closed[o]['passes_per_ar_pass']:.1f} it predicts"
                )
        if base and ratios:
            lines.append(
                f"  First readout to reach {margin} bits/param on the {held['scale_id']} pool: {', '.join(onsets)}. "
                f"Against ar, equalizing scored residues predicts the lag {', '.join(ratios)}."
            )
        for more, less in held["inversions"]:
            lines.append(
                f"  {more} scores a larger fraction of every pass than {less} and has stored less after at least as many "
                "optimizer steps, which is the opposite "
                "order from the one equalizing scored residues predicts, so no correction by scored residues accounts for "
                f"it. Two readings stay open and nothing measured here chooses between them: {more} may not write this "
                "content to its weights at all, or its readout may not see what it wrote. Training-set token accuracy is "
                "an argmax measurement that does not depend on that readout, and it is at chance."
            )
    for objective, entry in block["objectives"].items():
        if entry["predicted"]:
            ref = entry["reference"]
            table = ", ".join(
                f"{e}: " + " / ".join("beyond the receipt" if p[clock] is None else f"{p[clock]:.3f}" for clock in ("passes", "steps"))
                for e, p in entry["predicted"].items()
            )
            separating = entry["separating_epoch"]
            lines.append(
                f"  {objective}, {scale} pool at {block['steps_per_epoch'][scale]} steps per epoch against {block['reference_set']} at "
                f"{ref['steps_per_epoch']:.0f} (batch {ref['batch_size_global']}, {ref['warmup_steps']} warmup steps): predicted bits/param "
                f"by epoch, passes / steps: {table}; "
                + (
                    f"they differ by {block['separation_bits_per_param']} bits/param from epoch {separating}."
                    if separating is not None
                    else f"they never differ by {block['separation_bits_per_param']} bits/param."
                )
            )
        read = {e: m for e, m in entry["measured"].items() if m["nearer"] is not None and entry["separating_epoch"] is not None and int(e) >= entry["separating_epoch"]}
        if entry["measured"]:
            shown = ", ".join(f"{e}: {m['c_tot']:.3f}" + (f" ({m['nearer']})" if e in read else "") for e, m in entry["measured"].items())
            count = {clock: sum(m["nearer"] == clock for m in read.values()) for clock in ("passes", "steps")}
            lines.append(
                f"  {objective}, measured: {shown}"
                + (f"; nearer steps at {count['steps']} and nearer passes at {count['passes']} of the {len(read)} readouts since the clocks separate." if read else ".")
            )
        for e, row in entry["against_step_matched_pool"].items():
            if row["nearer"] is not None:
                lines.append(
                    f"  {objective}, {scale} pool at epoch {e}: {row['measured']:.3f} against the {matched_scale} pool's {row['passes']:.3f} at the "
                    f"same epoch and {row['steps']:.3f} at the same optimizer step (its epoch {row['steps_at_epoch']}): nearer {row['nearer']}."
                )
        if entry["against_step_matched_pool"] and closed:
            lines.append(
                f"  {objective}, {scale} pool against {matched_scale}: one objective on both sides at the same tokens per "
                "parameter, batch and warmup steps, so the scored fraction and what a pass can address are identical "
                "across the comparison and neither of them can explain the gap between the two capacities."
            )
        control = entry["warmup_control"]
        if control is not None:
            onset = {k: (f"epoch {e}" if e is not None else "not yet") for k, e in control["onset_epoch"].items()}
            own, other = (str(block[k]) for k in ("warmup_steps", "warmup_control_steps"))
            lines.append(
                f"  {objective}, {control['scale_id']} pool, a warmup of {own} against {other} steps: reaches "
                f"{block['separation_bits_per_param']} bits/param at {onset[own]} against {onset[other]}; the reference receipt at {onset['reference']}."
            )
    return lines


def _alignment(
    knee_p: Mapping[str, float],
    sources: Mapping[str, Mapping[str, float]],
    *,
    b_corpus_bits: Mapping[str, float],
    k_reuse_published_bits: float | None,
) -> dict[str, Any]:
    """Knee ratios against supply ratios, and the knees' spread in raw `P` against their spread in `c(t) P`.

    `predicted_knee_ratio[a/b] = c_b / c_a` is what InfoSD predicts for `knee_ratio[a/b] = P*_a / P*_b`.
    `c_times_knee_p_bits` is the demand measured at the knee, `K = c(t) P*`. `B_corpus_bits` is
    `D delta_h_reuse`, the corpus's cumulative saved traffic and no demand: a stored bit is paid out again on
    every residue that reuses it, so `B_corpus` exceeds `K` by `reuse_factor = B_corpus / K`. `eta_published`
    is `K` over the published `K_reuse(M)`.
    A source with zero supply for an objective predicts no finite knee for it and gives None.
    """
    def _spread(values: Sequence[float]) -> float | None:
        return max(values) / min(values) if len(values) >= 2 and min(values) > 0.0 else None

    by_source: dict[str, Any] = {}
    for name, c in sources.items():
        supplied = {o: c[o] * p for o, p in knee_p.items() if o in c}
        by_source[name] = {
            "c_tot": dict(c),
            "predicted_knee_ratio": {
                f"{a}/{b}": (c[b] / c[a] if c[a] > 0.0 else None) for a, b in KNEE_PAIRS if a in c and b in c
            },
            "c_times_knee_p_bits": supplied,
            "spread_c_times_knee_p": _spread(list(supplied.values())),
            "eta_published": (
                {o: v / k_reuse_published_bits for o, v in supplied.items()} if k_reuse_published_bits else None
            ),
            "reuse_factor": {o: b_corpus_bits[o] / v for o, v in supplied.items() if v > 0.0},
        }
    return {
        "knee_p": dict(knee_p),
        "B_corpus_bits": dict(b_corpus_bits),
        "knee_ratio": {f"{a}/{b}": knee_p[a] / knee_p[b] for a, b in KNEE_PAIRS if a in knee_p and b in knee_p},
        "spread_raw_p": _spread(list(knee_p.values())),
        "by_supply_source": by_source,
    }


def _log_knee_ratio_against_supply(
    log_knee_ratio: Mapping[str, Mapping[str, Any]],
    sources: Mapping[str, Mapping[str, float]],
    *,
    b_corpus_bits: Mapping[str, float],
) -> dict[str, Any]:
    """Shared-shape log knee ratios beside each source's prediction, and on the `eta` axis where it predicts zero.

    For `a/b` InfoSD predicts `ln(P*_a / P*_b) = ln(c_b / c_a)`. `log_eta_ratio` is measured minus predicted:
    the knees' log ratio in `eta = c(t) P / K_reuse` with one demand for every objective, which cancels; it is
    also the log ratio of the demands measured at the two knees. `log_reuse_factor_ratio` is the log ratio of
    the objectives' reuse factors `B_corpus / (c(t) P*)`, each with its own `B_corpus = D delta_h_reuse`.
    The supply constants enter as given, so the intervals carry the knees' seed scatter only. A source with
    zero supply for an objective predicts no finite knee and gives None.
    """
    by_source: dict[str, Any] = {}
    for name, c in sources.items():
        by_source[name] = {}
        for pair, measured in log_knee_ratio.items():
            a, b = pair.split("/")
            if a not in c or b not in c:
                continue
            predicted = math.log(c[b] / c[a]) if c[a] > 0.0 and c[b] > 0.0 else None
            read = predicted is not None and measured["value"] is not None
            saved = read and b_corpus_bits[a] > 0.0 and b_corpus_bits[b] > 0.0
            by_source[name][pair] = {
                "predicted_log_knee_ratio": predicted,
                "log_eta_ratio": measured["value"] - predicted if read else None,
                "log_eta_ratio_interval_95": (
                    [q - predicted for q in measured["interval_95"]] if read and measured["interval_95"] else None
                ),
                "log_reuse_factor_ratio": (
                    math.log(b_corpus_bits[a] / b_corpus_bits[b]) - (measured["value"] - predicted) if saved else None
                ),
            }
    return by_source


def _measured_demand(objectives: Mapping[str, Mapping[str, Any]], alignment: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Demand measured at the knee, `K = c(t) P*`, per objective, epoch and estimator, beside `B_corpus`.

    For each of `DEMAND_KNEE_ESTIMATORS`, `relation` says what the estimator gives. `equal`: a located knee
    `p`, with its bootstrap interval and the fraction of draws that locate one. For the over-capacity maximum
    also `below`, where the gain is highest at the smallest capacity (`p` is that capacity, `K_bits` an upper
    bound and `reuse_factor` a lower one), and `above`, where it has not turned over up to the largest
    capacity (`p` is that capacity and the bounds are the other way round). Per supply source with a value for
    the objective at that epoch: `c_tot`, `K_bits = c_tot p` and `reuse_factor = B_corpus / K_bits`.
    """
    out: dict[str, Any] = {}
    for objective, block in objectives.items():
        out[objective] = {}
        for epoch, knee in block["knees"].items():
            curve, entries = block["curves"][epoch], {}
            for estimator in DEMAND_KNEE_ESTIMATORS:
                found = knee[estimator]
                if found is None:
                    continue
                if found["p"] is not None:
                    relation, p = "equal", found["p"]
                elif estimator == "interior_maximum":
                    below = found["position"] == "below_smallest_capacity"
                    relation, p = ("below", curve[0]["n_params_total"]) if below else ("above", curve[-1]["n_params_total"])
                else:
                    continue
                table = alignment[epoch][estimator]
                saved = table["B_corpus_bits"][objective]
                boot = knee["bootstrap"][estimator] if relation == "equal" else None
                entries[estimator] = {
                    "relation": relation,
                    "p": float(p),
                    "p_interval_95": boot["p_interval_95"] if boot else None,
                    "fraction_of_draws": boot["fraction_of_draws"] if boot else None,
                    "B_corpus_bits": saved,
                    "by_supply_source": {
                        source: {
                            "c_tot": entry["c_tot"][objective],
                            "K_bits": entry["c_tot"][objective] * p,
                            "reuse_factor": saved / (entry["c_tot"][objective] * p) if entry["c_tot"][objective] > 0.0 else None,
                        }
                        for source, entry in table["by_supply_source"].items()
                        if objective in entry["c_tot"]
                    },
                }
            if entries:
                out[objective][epoch] = entries
    return out


def _measured_demand_reading(corpus_key: str, corpus: Mapping[str, Any]) -> list[str]:
    """The over-capacity maximum's reading of `_measured_demand`: every epoch that locates it, and the latest
    epoch when that one only bounds it; supply sources at that epoch (an asymptote is no `c(t)`)."""
    demand = corpus["demand"]
    if not demand["B_corpus_bits"]:
        return []
    law = demand["K_reuse_published_bits"]
    saved = ", ".join(f"{o} {b / 1.0e6:.2f}" for o, b in demand["B_corpus_bits"].items())
    lines = [
        f"{corpus_key}: K at the knee, K = c(t) P*, is realized individual storage and not a predicted requirement. Read "
        "with the in-sweep estimate it is identically D * delta_h_individual(P*), the bits the model did store, so it "
        "measures and does not forecast; individual storage per parameter against capacity says where that estimate is "
        "capacity-bound enough to read as a supply at all. B_corpus = D * delta_h_reuse is the corpus's cumulative "
        "saved traffic and no demand: a stored bit is paid out again on every residue that reuses it, and B_corpus / K is that "
        f"reuse factor. B_corpus in Mbit: {saved}"
        + (f"; the published K_reuse(M) is {law / 1.0e6:.1f} Mbit." if law is not None else ".")
    ]
    sign = {"equal": ("=", "="), "below": ("<", ">"), "above": (">", "<")}
    for objective, by_epoch in demand["measured"].items():
        read = {e: entries["interior_maximum"] for e, entries in by_epoch.items() if "interior_maximum" in entries}
        for epoch, entry in read.items():
            if entry["relation"] != "equal" and epoch != list(read)[-1]:
                continue
            k_sign, reuse_sign = sign[entry["relation"]]
            where = f"P* {k_sign} {_format_p(entry['p'])}"
            if entry["p_interval_95"] is not None:
                low, high = entry["p_interval_95"]
                where += f" (95% interval {_format_p(low)} to {_format_p(high)}; a maximum inside the grid in {entry['fraction_of_draws']:.0%} of draws)"
            by_source = "; ".join(
                (
                    f"K {k_sign} {_format_mbit(s['K_bits'])} and reuse factor {reuse_sign} {s['reuse_factor']:.3g}"
                    if s["reuse_factor"] is not None
                    else "no demand read (zero supply measured)"
                )
                + f" by {source}"
                for source, s in entry["by_supply_source"].items()
                if not source.endswith("/final")
            )
            lines.append(f"  {corpus_key} {objective}, epoch {epoch}, over-capacity maximum: {where}; {by_source or 'no supply source at this epoch'}.")
    return lines


def _rising_side_offset(
    larger: Sequence[Mapping[str, Any]],
    smaller: Sequence[Mapping[str, Any]],
    *,
    column: str,
    law_log_ratio: float | None,
) -> dict[str, Any]:
    """The two corpora set side by side at matched capacity below both knees, which is where the curve is resolved.

    The plateau top is flat to within seed spread, so comparing peak positions keeps the unresolved part of the
    curve and throws the resolved part away. Below both knees the curves rise with a slope that seed spread
    does tell from zero, and there a knee shifted toward larger capacity by `exp(law_log_ratio)` reads *lower*
    at matched capacity by `rise_slope_per_decade * log10(ratio)`: a signed prediction, and so a two-sided
    test. `offset_bits_per_res` is the measured difference, larger corpus minus smaller, at every capacity both
    corpora run below the smaller one's best.

    With two seeds a side no distributional interval is worth quoting -- a normal multiplier would understate
    it several-fold and a t multiplier on one degree of freedom says almost nothing -- so the spread reported
    is exact and assumption-free: `offset_range` is the smallest and largest difference over every pairing of
    one run of each corpus, and `n_pairings_against_law` counts the pairings whose sign contradicts the law.
    Capacities are separate runs, so the agreement of their signs is the evidence, not any one interval.

    `seed_spread` is each corpus's own range over its seeds at that capacity, and `inside_seed_spread` says
    whether the offset is smaller than the larger of the two. An offset inside it is no measurement at all,
    whichever way it points, and without the spread beside it such an offset reads as a result.
    """
    best = max(smaller, key=lambda r: r["delta_h_reuse"])
    by_scale = {r["scale_id"]: r for r in larger}
    points: dict[str, Any] = {}
    for row in smaller:
        other = by_scale.get(row["scale_id"])
        if other is None or not other[column] or row["n_params_total"] > best["n_params_total"]:
            continue
        ours, theirs = list(row["delta_h_reuse_by_seed"]), list(other[column])
        pairings = [theirs_one - ours_one for theirs_one in theirs for ours_one in ours]
        law_sign_negative = None if law_log_ratio is None else law_log_ratio > 0.0
        spread = {"larger": max(theirs) - min(theirs), "smaller": max(ours) - min(ours)}
        offset = _mean(theirs) - _mean(ours)
        points[row["scale_id"]] = {
            "n_seeds": {"larger": len(theirs), "smaller": len(ours)},
            "seed_spread": spread,
            "inside_seed_spread": abs(offset) < max(spread.values()),
            "offset_bits_per_res": offset,
            "offset_range": [min(pairings), max(pairings)],
            "n_pairings": len(pairings),
            "n_pairings_against_law": (
                None if law_sign_negative is None else sum(1 for d in pairings if (d < 0.0) != law_sign_negative)
            ),
        }
    return {"at_or_below": best["scale_id"], "by_capacity": points}


def _corpus_pairs(corpora: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, str, str]]:
    """`(larger, smaller, kind)` for every comparison two of this sweep's corpora support.

    `superfamilies`: one corpus size at two family counts, where four times the families is also a quarter of
    the sequences per superfamily. `depth_matched`: one depth, residues per superfamily, at two family counts,
    which varies the family count alone at four times the corpus size. The published law reads demand from the
    family count with no depth term, so it predicts one ratio for both kinds; read together they say whether a
    null at one corpus size is no dependence on family count or one cancelled by the shallower sampling.
    `corpus_size`: one family count at two sizes, the smaller corpus's training set nested in the larger's.
    """

    def _near(a: float, b: float) -> bool:
        return abs(math.log(a / b)) <= DEPTH_MATCH_TOLERANCE

    pairs: list[tuple[str, str, str]] = []
    for larger in sorted(corpora):
        for smaller in sorted(corpora):
            a, b = corpora[larger], corpora[smaller]
            m_larger, m_smaller = int(a["m_superfamilies"]), int(b["m_superfamilies"])
            d_larger, d_smaller = float(a["d_tokens"]), float(b["d_tokens"])
            if m_larger == m_smaller and d_larger > d_smaller and not _near(d_larger, d_smaller):
                pairs.append((larger, smaller, "corpus_size"))
            elif m_larger > m_smaller and _near(d_larger, d_smaller):
                pairs.append((larger, smaller, "superfamilies"))
            elif m_larger > m_smaller and _near(d_larger / m_larger, d_smaller / m_smaller):
                pairs.append((larger, smaller, "depth_matched"))
    return pairs


def _cross_corpus(
    corpora: Mapping[str, Mapping[str, Any]],
    runs: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Every comparison of two corpora that `_corpus_pairs` finds.

    A pair of one family count at two sizes is read by `_corpus_size_pair` (`kind: corpus_size`). A pair of two
    family counts is compared per objective and epoch, as follows, at one corpus size (`kind: superfamilies`)
    or at one depth (`kind: depth_matched`), where the two corpora differ in size and the epochs compared are
    the ones within `STEP_MATCH_TOLERANCE` of equal training residues seen, which is also equal optimizer steps.

    One `shared_shape_fit` of the two corpora's curves of one objective gives the knee ratio and the level
    ratio (larger M over smaller) with intervals. Two predictions stand beside both: the published sizing law,
    `K_reuse(M_larger) / K_reuse(M_smaller)` for the knee and, as gain per residue at the knee, for the level;
    and a demand proportional to `B_corpus`, which the two corpora share, 1 for both. The law's own levels `K_reuse / D` are listed with the
    `log2(20)` bits/res a residue can yield at all, because at a small `D` they exceed it.

    The law's level ratio presumes a gain proportional to `P` below the knee. Where the gain instead rises
    with `log P` and the corpora share that rise, a knee higher by the law's ratio raises the level only by
    `rise * ln(ratio)`: `sizing_law_log_level_ratio_along_one_rise`, from the smaller corpus's fitted rise and
    level, is the level ratio the law's knee ratio then implies, and a level ratio near 1 does not by itself
    contradict a shifted knee.

    `common_holdout` reads the larger corpus on the smaller one's unseen homologs (runs record it under
    `common_holdout`), one test set for both; `own_holdouts` reads each corpus on its own unseen homologs,
    where the levels also carry the difference between the two test sets. A basis is present once six
    capacities of the larger corpus have it.
    """
    out: dict[str, Any] = {}
    for key, reference_key, kind in _corpus_pairs(corpora):
        if kind == "corpus_size":
            out[f"{key}_against_{reference_key}"] = _corpus_size_pair((key, reference_key), corpora, runs, n_draws=n_draws, rng=rng)
            continue
        reference, other = corpora[reference_key], corpora[key]
        pair = {reference_key: reference, key: other}
        law = {k: c["demand"]["K_reuse_published_bits"] for k, c in pair.items()}
        caps = {k: c["demand"]["B_corpus_bits"] for k, c in pair.items()}
        law_log_ratio = math.log(law[key] / law[reference_key]) if all(law.values()) else None
        d_tokens = {k: float(c["d_tokens"]) for k, c in pair.items()}
        size_log_ratio = math.log(d_tokens[key] / d_tokens[reference_key])
        objectives: dict[str, Any] = {}
        for objective, block in other["objectives"].items():
            ref_curves = reference["objectives"].get(objective, {}).get("curves", {})
            by_epoch: dict[str, Any] = {}
            for epoch, curve in block["curves"].items():
                # Equal residues seen, which at one batch is equal optimizer steps: the same epoch where the
                # corpora are the same size, and the nearest readout to `epoch * D_larger / D_smaller` otherwise.
                ref_epoch = min(
                    ref_curves,
                    key=lambda e: abs(math.log(int(e) * d_tokens[reference_key] / (int(epoch) * d_tokens[key]))),
                    default=None,
                )
                if ref_epoch is not None and abs(math.log(int(ref_epoch) * d_tokens[reference_key] / (int(epoch) * d_tokens[key]))) > STEP_MATCH_TOLERANCE:
                    ref_epoch = None
                ref_curve = ref_curves.get(ref_epoch, []) if ref_epoch is not None else []
                fits: dict[str, Any] = {"read_at_epoch": {key: int(epoch), reference_key: int(ref_epoch) if ref_epoch is not None else None}}
                for basis, column in (("common_holdout", "common_holdout_delta_h_reuse_by_seed"), ("own_holdouts", "delta_h_reuse_by_seed")):
                    rows = [r for r in curve if r[column]]
                    fit = shared_shape_fit(
                        {key: np.log([r["n_params_total"] for r in rows]), reference_key: np.log([r["n_params_total"] for r in ref_curve])},
                        {key: [r[column] for r in rows], reference_key: [r["delta_h_reuse_by_seed"] for r in ref_curve]},
                        pairs=((key, reference_key),),
                        level_ratios=True,
                        n_draws=n_draws,
                        rng=rng,
                    )
                    # The offset is read from matched capacities alone, so it stands where the shared-shape
                    # fit, which needs six capacities a side, cannot be had at all.
                    entry: dict[str, Any] = {
                        "rising_side_offset": _rising_side_offset(rows, ref_curve, column=column, law_log_ratio=law_log_ratio)
                        if ref_curve
                        else {"at_or_below": None, "by_capacity": {}},
                        "shared_shape_fit": fit,
                    }
                    if fit is not None:
                        at = fit["locations"][reference_key]
                        rise_per_efold = at["rise_slope_per_decade"] / math.log(10.0)
                        fit["sizing_law_log_level_ratio_along_one_rise"] = (
                            math.log1p(rise_per_efold * law_log_ratio / at["level"])
                            if law_log_ratio is not None and at["level"] > 0.0 and rise_per_efold > 0.0
                            else None
                        )
                    if fit is not None or entry["rising_side_offset"]["by_capacity"]:
                        fits[basis] = entry
                if len(fits) > 1:
                    by_epoch[epoch] = fits
            if by_epoch:
                objectives[objective] = by_epoch
        out[f"{key}_against_{reference_key}" + ("_at_matched_depth" if kind == "depth_matched" else "")] = {
            "pair": f"{key}/{reference_key}",
            "kind": kind,
            "predictions": {
                "sizing_law_log_ratio": law_log_ratio,
                "b_corpus_proportional_log_ratio": size_log_ratio,
                "d_tokens": d_tokens,
                "residues_per_superfamily": {k: float(c["d_tokens"]) / int(c["m_superfamilies"]) for k, c in pair.items()},
                "K_reuse_published_bits": law,
                "K_reuse_published_over_d_bits_per_res": {k: (law[k] / c["d_tokens"] if law[k] else None) for k, c in pair.items()},
                "available_bits_per_res": float(LOG2_20),
                "largest_measured_delta_h_reuse_bits_per_res": {
                    k: (max(caps[k].values()) / c["d_tokens"] if caps[k] else None) for k, c in pair.items()
                },
            },
            "objectives": objectives,
        }
    return out


def _objective_knee_ratios_across_corpora(corpora: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Per epoch and objective pair, the shared-shape log knee ratio of every corpus, their mean and their differences.

    For `a/b` InfoSD predicts `ln(c_b / c_a)` on every corpus: the demand cancels. The mean presumes that one
    ratio; `difference` (each further corpus over the first, a difference of log ratios) tests it, and
    `corpora_agree` says whether every difference's interval covers zero. The corpora are separate runs, so
    the intervals of the mean and of a difference combine the corpora's bootstrap intervals as independent
    normal errors, each with its half-width over 1.96 as standard error; None where a corpus has no interval.
    `predicted_log_knee_ratio` is each supply source's prediction averaged the same way, for the sources that
    predict a ratio on every corpus. Only corpora of the first one's size are averaged: at one epoch a corpus
    of another size has taken a different number of optimizer steps, so its ratio is that of another horizon.
    """
    first = next(iter(corpora.values()), None)
    keys = [
        k
        for k, c in corpora.items()
        if first is not None and abs(math.log(float(c["d_tokens"]) / float(first["d_tokens"]))) <= DEPTH_MATCH_TOLERANCE
    ]
    fits = {k: corpora[k]["shared_shape_fit"] for k in keys}

    def _combined(value: float, intervals: Sequence[Sequence[float] | None], scale: float = 1.0) -> dict[str, Any]:
        if any(interval is None for interval in intervals):
            return {"value": value, "interval_95": None}
        half = scale * math.sqrt(sum(((high - low) / 2.0) ** 2 for low, high in intervals))
        return {"value": value, "interval_95": [value - half, value + half]}

    by_epoch: dict[str, Any] = {}
    for epoch in sorted(set.intersection(*(set(fit) for fit in fits.values())), key=int) if len(keys) > 1 else []:
        joint = {k: fits[k][epoch] for k in keys}
        pairs: dict[str, Any] = {}
        for pair in joint[keys[0]]["log_knee_ratio"]:
            read = {k: j["log_knee_ratio"].get(pair) for k, j in joint.items()}
            if any(entry is None or entry["value"] is None for entry in read.values()):
                continue
            intervals = {k: entry["interval_95"] for k, entry in read.items()}
            difference = {
                f"{k}/{keys[0]}": _combined(read[k]["value"] - read[keys[0]]["value"], [intervals[k], intervals[keys[0]]])
                for k in keys[1:]
            }
            predicted = {
                source: [j["by_supply_source"].get(source, {}).get(pair, {}).get("predicted_log_knee_ratio") for j in joint.values()]
                for source in joint[keys[0]]["by_supply_source"]
            }
            pairs[pair] = {
                "by_corpus": {k: {"value": entry["value"], "interval_95": entry["interval_95"]} for k, entry in read.items()},
                "mean": _combined(_mean([entry["value"] for entry in read.values()]), list(intervals.values()), 1.0 / len(keys)),
                "difference": difference,
                "corpora_agree": (
                    None
                    if any(d["interval_95"] is None for d in difference.values())
                    else all(d["interval_95"][0] <= 0.0 <= d["interval_95"][1] for d in difference.values())
                ),
                "predicted_log_knee_ratio": {
                    source: _mean(values) for source, values in predicted.items() if all(v is not None for v in values)
                },
            }
        if pairs:
            by_epoch[epoch] = pairs
    return {"corpora": keys, "by_epoch": by_epoch}


def calibrated_peak(points: Sequence[Mapping[str, Any]], delta_cal_max: float | None) -> dict[str, Any] | None:
    """Largest `delta_h_reuse` of one run over its readouts with `Delta_cal <= delta_cal_max` (None: all of them).

    `at_last_readout`: the peak is the run's last readout, so the gain may still be rising there and the peak
    is a value at the horizon rather than a maximum the run has passed.
    """
    allowed = [p for p in points if delta_cal_max is None or float(p["Delta_cal"]) <= delta_cal_max]
    if not allowed:
        return None
    top = max(allowed, key=lambda p: float(p["delta_h_reuse"]))
    return {"value": float(top["delta_h_reuse"]), "epoch": int(top["epoch"]), "at_last_readout": top is points[-1]}


def reuse_at_individual_gain(points: Sequence[Mapping[str, Any]], level: float) -> dict[str, Any] | None:
    """`delta_h_reuse` of one run where its `delta_h_individual` first reaches `level`.

    Interpolated between the two readouts that bracket the level, linearly in `delta_h_individual`; None when
    the run is already above the level at its first readout or never reaches it.
    """
    if not points or float(points[0]["delta_h_individual"]) >= level:
        return None
    for before, after in zip(points, points[1:]):
        low, high = float(before["delta_h_individual"]), float(after["delta_h_individual"])
        if high >= level:
            share = (level - low) / (high - low)
            reuse = float(before["delta_h_reuse"]) + share * (float(after["delta_h_reuse"]) - float(before["delta_h_reuse"]))
            return {"value": reuse, "epoch": int(after["epoch"])}
    return None


def load_asymptotic_supply(calibration_dirs: Sequence[Path | str]) -> dict[str, Any] | None:
    """Long-horizon random-pool supply of the two configurations, from the demand matrix's calibration.

    Reads `calibrate-random-supply` output directories, finished or still running
    (`load_random_supply_records`), under their common memorization reference
    (`supply_constants_from_trajectories`). The supply of a configuration is its memorized bits over each
    parameter count of `SUPPLY_AXES`, at the last trajectory epoch both configurations have reached;
    `asymptotic` says whether both calibrations are finished. None without a directory.
    """
    if not calibration_dirs:
        return None
    records = load_random_supply_records(calibration_dirs)
    constants = supply_constants_from_trajectories(records)
    configurations: dict[str, Any] = {}
    for name, config_id in SUPPLY_CONFIGURATIONS.items():
        if config_id not in records:
            continue
        record = records[config_id]
        # A calibration drawn on a separately seeded pool is named with a trailing `_ds<seed>`, and a record
        # drawn on a different pool is a different measurement, so the seed is carried to the reading rather
        # than tolerated. `groupdict` keeps this working whether or not the shared pattern exposes the group.
        stem = Path(record["source"]).stem
        parsed = _RANDOM_SUPPLY_TAG_RE.fullmatch(stem)
        if parsed is None:
            raise ValueError(
                f"{stem}: this reader cannot parse the random-supply artifact name, so neither its capacity "
                f"nor the pool it was drawn on can be read; a calibration on a separately seeded pool carries "
                f"a trailing _ds<seed>"
            )
        scale_id = parsed["scale_id"]
        data_seed = parsed.groupdict().get("data_seed")
        counts = solve_prospective_config_architecture(config_id, scale_id, target_p_total=parse_nominal_params(scale_id)[1])[2]
        p_total = float(record["parameter_counts"]["n_params_total"])
        configurations[name] = {
            "source": record["source"],
            "complete": bool(record["complete"]),
            "scale_id": scale_id,
            "data_seed": int(data_seed) if data_seed else None,
            "pool_tokens": int(record["d_rand_tokens"]),
            "epochs": int(record["epochs"]),
            **{axis: int(counts[axis]) for axis in SUPPLY_AXES},
            "memorized_bits_by_epoch": {
                str(pt["epoch"]): float(pt["c_tot_t"]) * p_total for pt in constants["configs"][config_id]["c_trajectory"]
            },
        }
    reached = [set(c["memorized_bits_by_epoch"]) for c in configurations.values()]
    common = sorted(set.intersection(*reached), key=int) if len(reached) == len(SUPPLY_CONFIGURATIONS) else []
    supply = {
        axis: _supply_ratio({name: c["memorized_bits_by_epoch"][common[-1]] / c[axis] for name, c in configurations.items()})
        for axis in SUPPLY_AXES
        if common
    }
    separately_seeded = {name: c["data_seed"] for name, c in configurations.items() if c["data_seed"] is not None}
    return {
        "H_ref": constants["H_ref"],
        "configurations": configurations,
        "epoch": int(common[-1]) if common else None,
        "asymptotic": bool(common) and all(c["complete"] for c in configurations.values()),
        "supply": supply,
        "separately_seeded_pools": separately_seeded,
    }


def _supply_ratio(c: Mapping[str, float]) -> dict[str, Any]:
    """Supply of the two configurations and the location difference it predicts, `ln(P*_b / P*_a) = ln(c_a / c_b)`."""
    b, a = (c.get(name) for name in SUPPLY_COMPARISON_PAIR)
    return {**c, "predicted_log_knee_ratio": math.log(a / b) if a and b and a > 0.0 and b > 0.0 else None}


def _run_reading_curves(
    runs: Mapping[str, Sequence[Mapping[str, Any]]], reading: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any] | None]
) -> dict[str, list[dict[str, Any]]]:
    """Per curve name, one row per capacity holding what `reading` takes from the trajectory of every seed's run.

    `reading` is `calibrated_peak` or `reuse_at_individual_gain` at one setting; a run it reads nothing from
    is absent, and so is a capacity none of whose runs is read.
    """
    curves: dict[str, list[dict[str, Any]]] = {}
    for name, receipts in runs.items():
        cells: dict[str, list[tuple[Mapping[str, Any], dict[str, Any]]]] = defaultdict(list)
        for receipt in sorted(receipts, key=lambda r: int(r["run_spec"]["seed"])):
            read = reading(receipt["trajectory"])
            if read is not None:
                cells[receipt["run_spec"]["scale_id"]].append((receipt["parameter_counts"], read))
        rows = [
            {
                "scale_id": scale_id,
                **{axis: _mean([counts[axis] for counts, _ in cell]) for axis in SUPPLY_AXES},
                "values_by_seed": [read["value"] for _, read in cell],
                "epoch_by_seed": [read["epoch"] for _, read in cell],
                "n_at_last_readout": sum(bool(read.get("at_last_readout")) for _, read in cell),
            }
            for scale_id, cell in cells.items()
        ]
        curves[name] = sorted(rows, key=lambda r: r["n_params_total"])
    return curves


def _location_difference(
    curves: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_draws: int,
    rng: np.random.Generator,
    pair: tuple[str, str] = SUPPLY_COMPARISON_PAIR,
    axes: Sequence[str] = tuple(SUPPLY_AXES),
    level_ratios: bool = False,
) -> dict[str, Any]:
    """`shared_shape_fit` of the two curves of `pair` on each parameter axis (None where a curve is short)."""
    return {
        axis: shared_shape_fit(
            {name: np.log([r[axis] for r in rows]) for name, rows in curves.items()},
            {name: [r["values_by_seed"] for r in rows] for name, rows in curves.items()},
            pairs=(pair,),
            level_ratios=level_ratios,
            n_draws=n_draws,
            rng=rng,
        )
        for axis in axes
    }


def _corpus_size_pair(
    names: tuple[str, str],
    corpora: Mapping[str, Mapping[str, Any]],
    runs: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """A corpus against its nested subsample (`names`: larger, smaller): the same superfamilies and held-out
    sets at two corpus sizes, per objective where the gain curve bends and how high it reaches.

    Every comparison is one `shared_shape_fit` of the two corpora's curves; `log_knee_ratio` and
    `log_level_ratio` are larger over smaller. A demand proportional to `B_corpus = D delta_h_reuse` (one reuse
    factor for both corpora) puts the knee at `K / c` and so predicts `ln(D_larger / D_smaller)`, plus the log
    ratio of the plateau gains, minus the log ratio of the supplies; a knee set by M alone predicts zero.
    `b_corpus_proportional` lists those terms
    with what is measured for them: the plateau gain as the fit's level ratio, the supply as the in-sweep
    `individual_bits_per_param_max` of each corpus at its epoch (a lower bound on `c(t)`, the only supply
    measured per corpus), and `corrected_log_ratio` their sum where both are read.

    Four views, because the two corpora do not share a clock. `matched_epochs`: one readout epoch, the same
    number of passes over each corpus, where the smaller corpus has taken fewer optimizer steps in proportion
    to its size; if supply grows with steps the `B_corpus`-proportional ratio at equal epochs falls below
    `ln(D_larger / D_smaller)`, to zero for a supply proportional to steps. `matched_training_tokens`: the
    readout epochs at which the two corpora have seen the same number of residues (within 2%), keyed
    `<epoch of larger>/<epoch of smaller>`: equal steps, unequal passes. `calibrated_peaks`: per run the
    largest gain over its trajectory with `Delta_cal <= DELTA_CAL_MAX_BITS` (`calibrated_peak`), which needs
    no common clock once the runs have passed their peaks. `matched_individual_gain`: per run the gain where
    `delta_h_individual` reaches a level (`reuse_at_individual_gain`), an equal stage of memorization, which
    is an equal epoch where memorization follows the passes. The last two carry no supply term.
    """
    larger, smaller = names
    d_tokens = {name: float(corpora[name]["d_tokens"]) for name in names}
    log_d_ratio = math.log(d_tokens[larger] / d_tokens[smaller])

    def _b_corpus_proportional(fit: Mapping[str, Any] | None, supply: Mapping[str, float] | None) -> dict[str, Any]:
        level = fit["log_level_ratio"]["/".join(names)]["value"] if fit is not None else None
        log_supply = (
            math.log(supply[larger] / supply[smaller]) if supply is not None and min(supply.values()) > 0.0 else None
        )
        return {
            "log_d_ratio": log_d_ratio,
            "log_plateau_gain_ratio": level,
            "log_supply_ratio_in_sweep": log_supply,
            "corrected_log_ratio": (
                log_d_ratio + level - (log_supply or 0.0) if level is not None and (supply is None or log_supply is not None) else None
            ),
        }

    def _fit(curves: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any] | None:
        return _location_difference(curves, pair=names, axes=("n_params_total",), level_ratios=True, n_draws=n_draws, rng=rng)["n_params_total"]

    objectives: dict[str, Any] = {}
    for objective in corpora[larger]["objectives"]:
        if objective not in corpora[smaller]["objectives"]:
            continue
        blocks = {name: corpora[name]["objectives"][objective] for name in names}

        def _at_epochs(epoch_of: Mapping[str, str], blocks: Mapping[str, Mapping[str, Any]] = blocks) -> dict[str, Any]:
            fit = _fit(
                {
                    name: [{"n_params_total": r["n_params_total"], "values_by_seed": r["delta_h_reuse_by_seed"]} for r in blocks[name]["curves"][epoch_of[name]]]
                    for name in names
                }
            )
            supply = {name: blocks[name]["in_sweep_supply"][epoch_of[name]]["individual_bits_per_param_max"] for name in names}
            return {"fit": fit, "b_corpus_proportional": _b_corpus_proportional(fit, supply)}

        def _over_trajectory(
            reading: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any] | None], objective: str = objective
        ) -> dict[str, Any]:
            curves = _run_reading_curves({name: [r for r in runs[name] if r["run_spec"]["objective"] == objective] for name in names}, reading)
            fit = _fit(curves)
            return {"curves": curves, "fit": fit, "b_corpus_proportional": _b_corpus_proportional(fit, None)}

        epochs = {name: sorted(blocks[name]["curves"], key=int) for name in names}
        same_tokens = [
            (e_large, e_small)
            for e_large in epochs[larger]
            for e_small in epochs[smaller]
            if abs(math.log(int(e_large) * d_tokens[larger] / (int(e_small) * d_tokens[smaller]))) < 0.02
        ]
        objectives[objective] = {
            "matched_epochs": {e: _at_epochs({larger: e, smaller: e}) for e in epochs[larger] if e in epochs[smaller]},
            "matched_training_tokens": {f"{e_l}/{e_s}": _at_epochs({larger: e_l, smaller: e_s}) for e_l, e_s in same_tokens},
            "calibrated_peaks": _over_trajectory(lambda points: calibrated_peak(points, DELTA_CAL_MAX_BITS)),
            "matched_individual_gain": {
                f"{level:g}": _over_trajectory(lambda points, level=level: reuse_at_individual_gain(points, level))
                for level in INDIVIDUAL_GAIN_SLICES_BITS
            },
        }
    return {
        "pair": "/".join(names),
        "kind": "corpus_size",
        "predictions": {"b_corpus_proportional_log_ratio": log_d_ratio, "m_alone_log_ratio": 0.0, "d_tokens": d_tokens},
        "objectives": objectives,
    }


def _supply_configuration_b(
    runs: Mapping[str, Sequence[Mapping[str, Any]]],
    blocks: Mapping[str, Mapping[str, Any]],
    pools: Mapping[str, Mapping[str, Any]],
    asymptotic: Mapping[str, Any] | None,
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Config B against the reference configuration on one corpus and objective: where the gain curve bends.

    `runs` are each configuration's natural receipts, `blocks` their `_objective_block`, `pools` their
    random-pool supply by size. Every comparison is one `shared_shape_fit` of the two configurations' curves
    of `delta_h_reuse` against `log P`, on each axis of `SUPPLY_AXES`; its `log_knee_ratio` is the location
    difference `ln(P*_b / P*_a)`, which a supply ratio predicts as `ln(c_a / c_b)`. Three views:

    `calibrated_peaks`: per run `G(P) = max_E delta_h_reuse(P, E)` over the readouts with `Delta_cal` within
    a limit (`calibrated_peak`), at `DELTA_CAL_MAX_BITS` and at every limit of `DELTA_CAL_MAX_SENSITIVITY`.
    Beside it stand `asymptotic` (the long random-pool calibration: the prediction that does not depend on a
    horizon) and, per matched-horizon source, the supply of each configuration at its own peak epoch
    (`supply_at_peak_epochs`; the epoch is that of the capacity nearest its fitted location).
    `matched_individual_gain`: per run `delta_h_reuse` where `delta_h_individual` reaches a level of
    `INDIVIDUAL_GAIN_SLICES_BITS` (`reuse_at_individual_gain`); a capacity that never reaches it is absent.
    `matched_horizon`: the curves at one readout epoch, beside `supply.matched_horizon` at that epoch.

    Matched-horizon supply, per source, epoch and axis: this trainer's random-pool run of each size
    (`random_pool/<size>`), and in-sweep the largest `D [L_H_cal - L_T]_+ / P` over capacities.

    A larger asymptotic supply (capacity expansion) moves the calibrated peaks by the asymptotic ratio. A
    faster write at an equal asymptote moves the matched-horizon curves by the matched-horizon ratio and
    leaves the calibrated peaks where they are.
    """
    def _view(reading: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any] | None]) -> dict[str, Any]:
        curves = _run_reading_curves(runs, reading)
        return {"curves": curves, "fit": _location_difference(curves, n_draws=n_draws, rng=rng)}

    epochs = sorted(set.intersection(*(set(block["curves"]) for block in blocks.values())), key=int)
    matched_supply: dict[str, dict[str, Any]] = defaultdict(dict)
    for epoch in sorted(set.union(*(set(block["curves"]) for block in blocks.values())), key=int):
        in_sweep = {
            axis: _supply_ratio(
                {
                    name: max(r["individual_bits_per_param"] * r["n_params_total"] / r[axis] for r in block["curves"][epoch])
                    for name, block in blocks.items()
                    if epoch in block["curves"]
                }
            )
            for axis in SUPPLY_AXES
        }
        matched_supply["in_sweep/individual_bits_per_param_max"][epoch] = in_sweep
        for scale_id in sorted({s for pool in pools.values() for s in pool}, key=lambda s: parse_nominal_params(s)[1]):
            measured = {
                axis: {
                    name: pool[scale_id][f"{c}_by_epoch"][epoch]
                    for name, pool in pools.items()
                    if scale_id in pool and epoch in pool[scale_id][f"{c}_by_epoch"]
                }
                for axis, c in SUPPLY_AXES.items()
            }
            if any(measured.values()):
                matched_supply[f"random_pool/{scale_id}"][epoch] = {axis: _supply_ratio(c) for axis, c in measured.items()}

    peaks = {
        "unconstrained" if limit is None else f"{limit:g}": _view(lambda points, limit=limit: calibrated_peak(points, limit))
        for limit in DELTA_CAL_MAX_SENSITIVITY
    }
    guarded = peaks[f"{DELTA_CAL_MAX_BITS:g}"]
    # Each configuration's supply at its own peak epoch: that of the capacity nearest its fitted location.
    at_peak: dict[str, Any] = {}
    located = guarded["fit"]["n_params_total"]
    if located is not None:
        peak_epoch: dict[str, str] = {}
        for name, rows in guarded["curves"].items():
            nearest = min(rows, key=lambda r: abs(math.log(r["n_params_total"] / located["locations"][name]["p"])))
            peak_epoch[name] = str(sorted(nearest["epoch_by_seed"])[(len(nearest["epoch_by_seed"]) - 1) // 2])
        at_peak["peak_epoch"] = {name: int(epoch) for name, epoch in peak_epoch.items()}
        at_peak["by_source"] = {
            source: {
                axis: _supply_ratio(
                    {name: by_epoch[epoch][axis][name] for name, epoch in peak_epoch.items() if name in by_epoch.get(epoch, {}).get(axis, {})}
                )
                for axis in SUPPLY_AXES
            }
            for source, by_epoch in matched_supply.items()
        }
    return {
        "objective": SUPPLY_COMPARISON_OBJECTIVE,
        "pair": "/".join(SUPPLY_COMPARISON_PAIR),
        "n_runs": {name: len(receipts) for name, receipts in runs.items()},
        "supply": {"asymptotic": asymptotic, "matched_horizon": dict(matched_supply)},
        "calibrated_peaks": {"delta_cal_max_bits": DELTA_CAL_MAX_BITS, "supply_at_peak_epochs": at_peak, "by_delta_cal_max_bits": peaks},
        "matched_individual_gain": {
            f"{level:g}": _view(lambda points, level=level: reuse_at_individual_gain(points, level))
            for level in INDIVIDUAL_GAIN_SLICES_BITS
        },
        "matched_horizon": {
            epoch: {
                "fit": _location_difference(
                    {
                        name: [{**{axis: r[axis] for axis in SUPPLY_AXES}, "values_by_seed": r["delta_h_reuse_by_seed"]} for r in blocks[name]["curves"][epoch]]
                        for name in SUPPLY_COMPARISON_PAIR
                    },
                    n_draws=n_draws,
                    rng=rng,
                )
            }
            for epoch in epochs
        },
    }


def _mlm_reference_curve(runs_dir: Path, m_superfamilies: int) -> list[dict[str, Any]]:
    """Seed-mean `mlm_15` curve of the finished demand calibration on the same superfamilies and held-out sets."""
    by_scale: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for path in sorted(runs_dir.glob("*.json")):
        doc = load_infosd_json(path, include_legacy_aliases=False)
        if doc.get("m_superfamilies") == m_superfamilies and doc.get("config_id") == CONFIG_A_ID and doc.get("status") == "complete":
            by_scale[doc["scale_id"]].append(doc)
    rows = [
        {
            "scale_id": scale_id,
            "n_seeds": len(docs),
            "n_params_total": _mean([d["parameter_counts"]["n_params_total"] for d in docs]),
            "d_tokens": int(docs[0]["realized_dataset_d_tokens"]),
            "epochs": int(docs[0]["run_spec"]["epochs"]),
            "delta_h_reuse": _mean([d["H_0"] - d["L_H_cal"] for d in docs]),
            "delta_h_individual": _mean([d["delta_h_individual"] for d in docs]),
            "Delta_cal": _mean([d["Delta_cal"] for d in docs]),
        }
        for scale_id, docs in by_scale.items()
    ]
    return sorted(rows, key=lambda r: r["n_params_total"])


def _format_p(p: float) -> str:
    return f"{p / 1.0e6:.3g}M"


def _format_mbit(bits: float) -> str:
    mbit = bits / 1.0e6
    return f"{mbit:.3g} Mbit" if mbit < 1000.0 else f"{mbit:.0f} Mbit"


def _format_factor(log_ratio: float) -> str:
    return f"x{math.exp(log_ratio):.3g}"


def _format_p_interval(entry: Mapping[str, Any] | None) -> str:
    """A knee's interval with the share of bootstrap draws the estimator resolved in.

    The interval is conditional on those draws, so the share belongs beside it everywhere it is printed:
    without it a conditional interval reads as a measurement of a knee the grid may not contain.
    """
    interval = entry and entry["p_interval_95"]
    return (
        f" (95% interval {_format_p(interval[0])} to {_format_p(interval[1])}; resolved in "
        f"{entry['fraction_of_draws']:.0%} of draws)"
        if interval
        else ""
    )


def _format_measured_ratio(entry: Mapping[str, Any], predictions: Sequence[tuple[str, float | None]]) -> str:
    """A fitted log ratio with its interval and the predictions (label, log ratio) the interval covers."""
    if entry["value"] is None:
        return "not read"
    text = _format_factor(entry["value"])
    if entry["interval_95"] is None:
        return f"{text} (no interval: a curve has no capacity with two seeds)"
    low, high = entry["interval_95"]
    covered = [label for label, value in predictions if value is not None and low <= value <= high]
    return f"{text} (95% interval {_format_factor(low)} to {_format_factor(high)}; covers {' and '.join(covered) or 'neither prediction'})"


def _shared_shape_reading(label: str, joint: Mapping[str, Any]) -> list[str]:
    shape, collapse = joint["shape"], joint["collapse"]
    ratios = "; ".join(
        f"{pair} {_format_factor(r['value'])}"
        + (f" (95% interval {_format_factor(r['interval_95'][0])} to {_format_factor(r['interval_95'][1])})" if r["interval_95"] else "")
        for pair, r in joint["log_knee_ratio"].items()
        if r["value"] is not None
    )
    lines = [
        f"{label}, shared-shape fit of {', '.join(joint['curves'])} (width {shape['transition_width_efolds']:.2g} e-folds, "
        f"end-to-rise slope ratio {shape['end_to_rise_slope_ratio']:+.2f}, bend resolved by "
        f"{', '.join(shape['bend_resolved_by']) or 'no objective'}): " + (f"knee ratios {ratios}." if ratios else "no knee ratio is read.")
    ]
    for source, pairs in joint["by_supply_source"].items():
        shown = [
            f"{pair} predicted {_format_factor(e['predicted_log_knee_ratio'])}, measured over predicted {_format_factor(e['log_eta_ratio'])}"
            + (
                f" ({_format_factor(e['log_eta_ratio_interval_95'][0])} to {_format_factor(e['log_eta_ratio_interval_95'][1])})"
                if e["log_eta_ratio_interval_95"]
                else ""
            )
            for pair, e in pairs.items()
            if e["log_eta_ratio"] is not None
        ]
        if shown:
            lines.append(f"  {source}: " + "; ".join(shown) + ".")
    separate = ", ".join(
        f"{o} width {fit['transition_width_efolds']:.2g}"
        + (f" slope ratio {fit['end_to_rise_slope_ratio']:+.2f}" if fit["end_to_rise_slope_ratio"] is not None else " without a rise")
        for o, fit in collapse["separate_shapes"].items()
    )
    if collapse["shapes_differ"] is None:
        lines.append(
            f"  Shapes: no replicate seeds to judge the shared shape against (residual sum of squares "
            f"{collapse['rss_shared_shape']:.3g} against {collapse['rss_separate_shapes']:.3g} for separate shapes: {separate})."
        )
    else:
        measure = (
            f"an excess mean square of {collapse['excess_mean_square_over_seed_variance']:.1f} times the seed variance of a "
            f"capacity mean (5% critical value {collapse['critical_value']:.1f})"
        )
        lines.append(
            f"  The shapes differ: the shared shape costs {measure}; separate shapes are {separate}. The curves are "
            "not shifted copies of one shape, so read the separate bend centres."
            if collapse["shapes_differ"]
            else f"  The shapes agree within seed noise: the shared shape costs {measure}."
        )
    return lines


def _objective_ratio_reading(pooled: Mapping[str, Any]) -> list[str]:
    if not pooled["by_epoch"]:
        return []
    epoch = list(pooled["by_epoch"])[-1]
    lines = [
        f"Objective knee ratios over {' and '.join(pooled['corpora'])}, epoch {epoch}: InfoSD predicts one ratio on every corpus "
        "(the demand cancels); the mean presumes it and the ratio between corpora, predicted x1, tests it."
    ]
    for pair, entry in pooled["by_epoch"][epoch].items():
        predictions = [(f"{source} {_format_factor(value)}", value) for source, value in entry["predicted_log_knee_ratio"].items()]
        between = "; ".join(f"{name} {_format_measured_ratio(d, (('x1', 0.0),))}" for name, d in entry["difference"].items())
        verdict = {None: "no interval to judge whether the corpora agree", True: "the corpora agree", False: "the corpora differ, so the mean describes neither"}
        each = ", ".join(f"{k} {_format_factor(e['value'])}" for k, e in entry["by_corpus"].items())
        lines.append(
            f"  {pair}: {each}; mean {_format_measured_ratio(entry['mean'], predictions)}; {between}: {verdict[entry['corpora_agree']]}."
        )
    return lines


def _corpus_size_reading(name: str, block: Mapping[str, Any]) -> list[str]:
    pair = block["pair"]
    larger, smaller = pair.split("/")
    d_tokens, proportional = block["predictions"]["d_tokens"], block["predictions"]["b_corpus_proportional_log_ratio"]
    lines = [
        f"{name}: the same superfamilies and held-out sets at D = {d_tokens[larger] / 1.0e6:.3g}M and "
        f"{d_tokens[smaller] / 1.0e6:.3g}M residues; every ratio is {larger} over {smaller}. A demand proportional to B_corpus predicts "
        f"the knee {_format_factor(proportional)} higher, before the measured plateau gain and supply are taken in; a knee set by M "
        "alone predicts x1. At equal epochs the smaller corpus has taken fewer optimizer steps in proportion to its size: if "
        "supply grows with steps the B_corpus-proportional ratio at equal epochs falls below that, to x1 for a supply proportional to "
        "steps. Equal training tokens put the two corpora at equal steps; the calibrated peaks need no common clock once the "
        "runs have passed them; equal delta_h_individual is an equal stage of memorization, on whichever clock memorization runs."
    ]

    def _view(label: str, view: Mapping[str, Any]) -> str:
        fit, terms = view["fit"], view["b_corpus_proportional"]
        if fit is None:
            return f"  {label}: not read (a corpus has fewer than six capacities)."
        corrected = terms["corrected_log_ratio"]
        predictions = (
            ("x1", 0.0),
            (f"the B_corpus-proportional {_format_factor(proportional)}", proportional),
            (f"the corrected {_format_factor(corrected)}" if corrected is not None else "", corrected),
        )
        level, supply = fit["log_level_ratio"][pair]["value"], terms["log_supply_ratio_in_sweep"]
        return (
            f"  {label}: knee ratio {_format_measured_ratio(fit['log_knee_ratio'][pair], predictions)}"
            + (f"; plateau gain ratio {_format_factor(level)}" if level is not None else "")
            + (f"; in-sweep supply ratio {_format_factor(supply)}" if supply is not None else "")
            + (f"; B_corpus-proportional prediction with those {_format_factor(corrected)}" if corrected is not None else "")
            + "."
            + (" The two curves differ in shape, so these ratios describe no common curve." if fit["collapse"]["shapes_differ"] else "")
        )

    for objective, views in block["objectives"].items():
        for kind, text in (("matched_epochs", "equal epochs, epoch {}"), ("matched_training_tokens", "equal training tokens, epochs {}")):
            if views[kind]:
                key = list(views[kind])[-1]
                lines.append(_view(f"{objective}, {text.format(key)}", views[kind][key]))
        peaks = views["calibrated_peaks"]
        at_horizon = " and ".join(
            f"{sum(r['n_at_last_readout'] > 0 for r in rows)} of {len(rows)} capacities of {corpus}" for corpus, rows in peaks["curves"].items()
        )
        lines.append(
            _view(f"{objective}, calibrated peaks (Delta_cal <= {DELTA_CAL_MAX_BITS:g} bits/res)", peaks)
            + f" The peak is the last readout, a value at the horizon and not a maximum the run has passed, for {at_horizon}."
        )
        read = {level: view for level, view in views["matched_individual_gain"].items() if view["fit"] is not None}
        lines.extend(_view(f"{objective}, equal delta_h_individual = {level} bits/res", view) for level, view in read.items())
        if not read:
            lines.append(
                f"  {objective}, equal delta_h_individual: no level of {', '.join(views['matched_individual_gain'])} bits/res is "
                "reached between two readouts by six capacities of both corpora."
            )
    return lines


def _offset_across_horizons(
    name: str, objective: str, by_epoch: Mapping[str, Any], larger: str, smaller: str, pre_stated_epoch: int | None
) -> list[str]:
    """What the family-count offset does across every horizon, and what that licenses saying.

    One horizon's reading, however unanimous across its capacities, is a reading of a quantity whose sign is
    not stable across horizons. This states that over all of them, so the conclusion does not have to be
    inferred from a table whose headline row happens to be unanimous. The law's prediction enters only by its
    sign: it puts the larger family count's knee further right, so on the rising side it predicts the larger
    corpus to gain less at matched capacity, a negative offset.
    """
    per_epoch: list[tuple[int, list[float], list[bool]]] = []
    for epoch in sorted(by_epoch, key=int):
        rising = by_epoch[epoch].get("common_holdout", {}).get("rising_side_offset")
        if not rising or not rising["by_capacity"]:
            continue
        cells = list(rising["by_capacity"].values())
        per_epoch.append(
            (
                int(epoch),
                [c["offset_bits_per_res"] for c in cells],
                [not c["inside_seed_spread"] for c in cells],
            )
        )
    if len(per_epoch) < 3:
        return []
    law_sign = sum(1 for _, offs, _ in per_epoch for o in offs if o < 0)
    opposite = sum(1 for _, offs, _ in per_epoch for o in offs if o > 0)
    signs = {e: "-" if max(offs) < 0 else "+" if min(offs) > 0 else "0" for e, offs, _ in per_epoch}
    ordered = [signs[e] for e, _, _ in per_epoch]
    flips = sum(1 for a, b in zip(ordered, ordered[1:]) if a != b and "0" not in (a, b))
    outside = sum(1 for _, _, outs in per_epoch for o in outs if o)
    n_pre = next((len(offs) for e, offs, _ in per_epoch if e == pre_stated_epoch), 0)
    cells_total = law_sign + opposite
    at_pre = {"+": "unanimously opposite to the law's sign", "-": "unanimously the law's sign", "0": "mixed across capacities"}
    # A sign reversal between neighbouring horizons at comparable magnitude is evidence that the within-horizon
    # seed spread understates the quantity's variation, which is the limitation here -- not a magnitude lost in
    # noise. The two are different claims and only this one survives the measured spreads.
    flat = [o for _, offs, _ in per_epoch for o in offs]
    reach = f"{max(flat):+.4f} and {min(flat):+.4f}"
    stability = (
        f"Its sign reverses {flips} times between neighbouring horizons, reaching {reach} bits/res, so the "
        f"spread within one horizon understates how much it moves and no horizon resolves a stable direction"
        if flips
        else "Its sign does not reverse between horizons"
    )
    # A direction only if no horizon reads unanimously the other way. A majority of cells is not a direction:
    # the cells of one objective are horizons and capacities of the same runs on the same pair of corpora, so
    # they are not independent and no count over them is a test. What distinguishes the objectives here is
    # whether the sign reverses at all, not how the cells divide.
    direction = "-" if "+" not in ordered else "+" if "-" not in ordered else None
    if direction == "-":
        verdict = (
            f"No horizon reads unanimously the other way, so this objective does carry a direction: {larger} "
            f"gains less at matched capacity than {smaller}, which is the sign a demand rising with the unit "
            f"count predicts. What that supports is that per-sequence demand rises with the number of labelled "
            f"units in a population that is almost entirely metagenome assembly groups and holds no curated "
            f"protein family -- not that it rises with a count of protein families, which these corpora cannot "
            f"address."
        )
    elif direction == "+":
        verdict = (
            f"No horizon reads unanimously the other way, so this objective does carry a direction, and it is "
            f"the opposite of the law's: {larger} gains more at matched capacity. In this population, of "
            f"labelled units that are almost entirely metagenome assembly groups, that is evidence against "
            f"demand rising with the unit count; it is not a test of the law in the law's own population."
        )
    else:
        verdict = (
            f"The sign reverses between horizons, so these cells carry no direction either way and the "
            f"{max(law_sign, opposite)} of {cells_total} majority is not evidence: the cells are horizons and "
            f"capacities of the same runs on one pair of corpora, not independent draws."
        )
    # Why a reading over all nine horizons is admissible at all, given that it was looked at after the fact.
    superset = (
        f"The {len(per_epoch)} horizons are the queue's own readout epochs, fixed before any receipt of this "
        f"sweep existed, so this reading is a superset containing the pre-stated horizon rather than a slice "
        f"chosen after seeing it; the pre-stated reading did not replicate at the other horizons and does not "
        f"stand as a result on its own."
    )
    return [
        f"{name}, {objective}, across all {len(per_epoch)} horizons, common holdout: the sign of {larger} minus "
        f"{smaller} on the rising side runs "
        + " ".join(f"{e}{signs[e]}" for e, _, _ in per_epoch)
        + f" (- the law's predicted sign, + the opposite, 0 mixed within the horizon). Of {cells_total} "
        f"capacity-horizon cells, {law_sign} carry the law's sign and {opposite} the opposite.",
        f"{name}, {objective}: the offset exceeds the seed spread at its own capacity in {outside} of "
        f"{cells_total} cells, so some horizons do resolve it against seeds. {stability}."
        + (
            f" At the pre-stated horizon, epoch {pre_stated_epoch}, the reading is "
            f"{at_pre[signs[pre_stated_epoch]]}"
            + (
                f", a one-sided sign test over its {n_pre} rising-side capacities at p = {0.5 ** n_pre:.3f}"
                if signs[pre_stated_epoch] in "+-"
                else ""
            )
            + "."
            if pre_stated_epoch in signs
            else ""
        )
        + f" {verdict} {superset} The curated-family corpora are the test of whether demand grows with "
        "protein-family count; these corpora vary a count of nominal units.",
    ]


def _composition_reading(pair: tuple[str, str], composition: Mapping[str, Any], record: Mapping[str, Any]) -> list[str]:
    """What each corpus's units are, and what a count of them therefore supports.

    Printed wherever a family-count ratio is read. These corpora vary the number of nominal labelled units in
    a near-pure metagenome-assembly population, which is neither a count of protein families nor the
    population the published law was calibrated on.
    """
    counted = {key: composition.get(key) for key in pair}
    if any(c is None for c in counted.values()):
        return ["Composition of the two corpora is not recorded, so what their unit count counts is unknown."]
    totals = {key: sum(int(c[kind]) for kind in NOMINAL_UNIT_KINDS) for key, c in counted.items()}
    shown = "; ".join(
        f"{key} {c['assembly_groups']} metagenome assembly groups, {c['curated_families']} curated protein "
        f"families, {c['unattributed']} unattributed, of {totals[key]}"
        for key, c in counted.items()
    )
    shares = {key: counted[key]["assembly_groups"] / float(totals[key]) for key in pair}
    shared, fold = record["shared_holdout"], record["unseen_fold_holdout"]
    return [
        f"Composition of the two corpora, as a matter of record: {shown}. Every unit draws the same token quota, "
        "so these are shares of training residues too.",
        f"So this pair varies the number of nominal labelled units in a population that is {shares[pair[0]]:.1%} and "
        f"{shares[pair[1]]:.1%} metagenome assembly groups and holds no curated protein family at all. Assembly "
        "groups are still distinct sequence populations, so if unit count carried demand, more of them should have "
        "raised it. It is not a test of the published law in the law's own composition: those calibration arms are "
        "about half curated families and come from a different source pool, and that population difference limits "
        "the inference rather than qualifying it.",
        f"The two corpora are composition-matched to {abs(shares[pair[0]] - shares[pair[1]]):.2%}, so composition "
        "cannot account for the offset in either direction.",
        f"Both coordinates sit in that population: the offset is read on {shared['name']}, which holds held-out "
        f"sequences of the training units themselves and is {shared['assembly_groups']:,} of {shared['n_sequences']:,} "
        f"assembly groups. The unseen-fold set is the design's only curated-labelled evaluation set, "
        f"{fold['n_from_cath']:,} sequences across {fold['cath_superfamilies']} real superfamilies, so the shared-tier "
        "gain and the fold probes rest on curated data where this offset does not.",
    ]


def _cross_corpus_reading(
    name: str,
    block: Mapping[str, Any],
    composition: Mapping[str, Any],
    record: Mapping[str, Any],
    pre_stated_epoch: int | None = None,
) -> list[str]:
    if block["kind"] == "corpus_size":
        return _corpus_size_reading(name, block)
    larger, smaller = block["pair"].split("/")
    predictions = block["predictions"]
    law = predictions["sizing_law_log_ratio"]
    lines = []
    if law is not None:
        k, levels = predictions["K_reuse_published_bits"], predictions["K_reuse_published_over_d_bits_per_res"]
        measured = [v for v in predictions["largest_measured_delta_h_reuse_bits_per_res"].values() if v is not None]
        lines.append(
            f"{name}: the published law gives K_reuse {k[larger] / 1.0e6:.1f} against {k[smaller] / 1.0e6:.1f} Mbit and so "
            f"predicts the knee and, for a gain proportional to P below it, the level {_format_factor(law)} higher for {larger}; "
            f"a demand proportional to B_corpus, which the two corpora share, predicts x1 for "
            f"both. At this D the law's own levels K_reuse / D would be {levels[larger]:.2f} and {levels[smaller]:.2f} bits/res "
            f"against {predictions['available_bits_per_res']:.2f} bits/res available in a residue at all"
            + (f" and at most {max(measured):.2f} bits/res measured" if measured else "")
            + ", so only the law's ratio can be confronted with the data, not its levels."
        )
    depth = predictions["residues_per_superfamily"]
    size = predictions["b_corpus_proportional_log_ratio"]
    if block["kind"] == "superfamilies":
        lines.append(
            f"  What the pair varies: the two corpora hold the same residues, so {larger} has as many times the "
            f"nominal units as it has a fraction of the sequences per unit ({depth[larger]:.0f} residues per "
            f"unit against {depth[smaller]:.0f}). The published law reads K_reuse from M alone and carries no "
            "term for how deeply each family is sampled, so on its own terms this is its comparison; if demand depends "
            "on that depth too, the pair moves both at once and cannot separate them, and a knee ratio near 1 is then "
            "equally consistent with no family-count dependence and with one cancelled by the shallower sampling. "
            "Separating them needs a corpus at the larger M and the larger D, which keeps the sequences per "
            "superfamily of the smaller one; where this analysis holds one, its pair is reported at matched depth."
        )
    else:
        lines.append(
            f"  What the pair varies: the two corpora hold the same {depth[larger]:.0f} residues per superfamily, so "
            f"{larger} has as many times the nominal units as it has times the residues and the unit count is the "
            "only thing that moves. The published law carries no depth term, so this is its comparison on its own "
            "terms as much as the fixed-size pair is; what differs is that here nothing else moves with the family "
            f"count. A demand proportional to the corpus size predicts the knee {_format_factor(size)} higher for "
            f"{larger}, a prediction the fixed-size pair cannot make at all."
        )

    lines.extend(f"  {line}" for line in _composition_reading((larger, smaller), composition, record))

    def _ratio(entry: Mapping[str, Any]) -> str:
        return _format_measured_ratio(entry, (("x1", 0.0), (_format_factor(law) if law is not None else "", law)))

    for objective, by_epoch in block["objectives"].items():
        lines.extend(_offset_across_horizons(name, objective, by_epoch, larger, smaller, pre_stated_epoch))
        epoch = list(by_epoch)[-1]
        read_at = by_epoch[epoch]["read_at_epoch"]
        at = f"epoch {epoch}" if read_at[larger] == read_at[smaller] else f"epochs {read_at[larger]} and {read_at[smaller]}, equal residues seen"
        for basis, entry in by_epoch[epoch].items():
            if basis == "read_at_epoch":
                continue
            own = (
                " Each corpus is read on its own unseen homologs here, so a difference this small also carries the difference "
                "between the two test sets; the common-holdout reading, on the one test set both corpora share, is the one to go by."
                if basis == "own_holdouts"
                else ""
            )
            rising = entry["rising_side_offset"]
            if rising["by_capacity"]:
                shown = ", ".join(
                    f"{scale} {point['offset_bits_per_res']:+.4f} (every pairing of "
                    f"{point['n_seeds']['larger']} and {point['n_seeds']['smaller']} runs from "
                    f"{point['offset_range'][0]:+.4f} to {point['offset_range'][1]:+.4f}; seed spread "
                    f"{max(point['seed_spread'].values()):.4f}"
                    + (", which the offset is inside" if point["inside_seed_spread"] else "")
                    + ")"
                    for scale, point in rising["by_capacity"].items()
                )
                against = [point["n_pairings_against_law"] for point in rising["by_capacity"].values() if point["n_pairings_against_law"] is not None]
                total = [point["n_pairings"] for point in rising["by_capacity"].values() if point["n_pairings_against_law"] is not None]
                lines.append(
                    f"{name}, {objective}, {at}, {basis}: on the rising side, at or below {rising['at_or_below']}, "
                    f"{larger} minus {smaller} at matched capacity, bits/res: {shown}."
                    + (
                        f" The law puts the {larger} knee {_format_factor(law)} higher, so on a rising curve it predicts an offset of "
                        f"the opposite sign there; {sum(against)} of {sum(total)} run pairings contradict it. Two seeds a side carry no "
                        "interval worth quoting, so this is a count of pairings and not a test."
                        + (
                            " Every capacity's offset is inside the seed spread at that capacity, so this reading says nothing "
                            "either way yet."
                            if all(point["inside_seed_spread"] for point in rising["by_capacity"].values())
                            else ""
                        )
                        if against
                        else ""
                    )
                    + own
                )
            fit = entry["shared_shape_fit"]
            if fit is None:
                if not rising["by_capacity"]:
                    lines.append(f"{name}, {objective}, {at}, {basis}: neither a knee ratio nor a matched capacity yet.")
                continue
            lines.append(
                f"{name}, {objective}, {at}, {basis}: knee ratio {_ratio(fit['log_knee_ratio'][block['pair']])}; level "
                f"ratio {_ratio(fit['log_level_ratio'][block['pair']])}."
                + (
                    f" Along the {smaller} rise in log P a knee {_format_factor(law)} higher raises the level by "
                    f"{_format_factor(fit['sizing_law_log_level_ratio_along_one_rise'])}, so the level separates the predictions only that far."
                    if fit["sizing_law_log_level_ratio_along_one_rise"] is not None
                    else ""
                )
                + (" The two curves differ in shape, so these ratios describe no common curve." if fit["collapse"]["shapes_differ"] else "")
                + own
            )
    return lines


def _supply_configuration_reading(name: str, block: Mapping[str, Any]) -> list[str]:
    pair = block["pair"]
    asymptotic, matched = block["supply"]["asymptotic"], block["supply"]["matched_horizon"]
    peaks = block["calibrated_peaks"]
    limit = f"{peaks['delta_cal_max_bits']:g}"
    lines = [
        f"{name}, {block['objective']}: Config B against Config A, {block['n_runs']['configuration_b']} and "
        f"{block['n_runs']['configuration_a']} runs. Every ratio is P*_B / P*_A, where the gain curve bends, from one "
        "shared-shape fit; a supply ratio c_A / c_B predicts it. A larger asymptotic supply (capacity expansion) moves "
        "the calibrated peaks by the asymptotic ratio; a faster write at an equal asymptote moves the matched-horizon "
        "curves by the matched-horizon ratio and leaves the calibrated peaks in place (x1)."
    ]

    def _predicted(entry: Mapping[str, Any] | None) -> float | None:
        return entry["predicted_log_knee_ratio"] if entry else None

    def _supplies(entry: Mapping[str, Any]) -> str:
        return " and ".join(f"c_{label} = {entry[key]:.3g}" for label, key in (("A", "configuration_a"), ("B", "configuration_b")) if key in entry)

    long_run = {axis: _predicted(asymptotic["supply"].get(axis)) for axis in SUPPLY_AXES} if asymptotic else dict.fromkeys(SUPPLY_AXES)
    if asymptotic is None:
        lines.append("  Asymptotic supply: no random-supply calibration was given, so the horizon-free prediction is absent.")
    elif not asymptotic["supply"]:
        lines.append("  Asymptotic supply: the calibration holds no epoch both configurations have reached.")
    else:
        total = asymptotic["supply"]["n_params_total"]
        state = "both calibrations finished" if asymptotic["asymptotic"] else "a calibration still running, so not yet an asymptote"
        # A pool drawn on its own seed is a different pool, so the comparison is between two measurements and
        # not two settings of one. Named here rather than left in the receipt.
        seeded = asymptotic.get("separately_seeded_pools") or {}
        if seeded:
            state += "; " + ", ".join(f"{name} drawn on its own pool, data seed {s}" for name, s in sorted(seeded.items()))
        lines.append(
            f"  Asymptotic supply at epoch {asymptotic['epoch']} ({state}): {_supplies(total)} bits per total parameter"
            + (
                f", predicting {_format_factor(long_run['n_params_total'])} on total parameters and "
                f"{_format_factor(long_run['n_params_active_core'])} on the active core."
                if long_run["n_params_total"] is not None
                else "; a configuration has memorized nothing, so it predicts no finite ratio."
            )
        )

    def _measured(fit: Mapping[str, Any] | None, predictions: Sequence[tuple[str, float | None]]) -> str:
        if fit is None:
            return "not read (a configuration has fewer than six capacities)"
        return _format_measured_ratio(fit["log_knee_ratio"][pair], predictions) + (
            "; the two curves differ in shape" if fit["collapse"]["shapes_differ"] else ""
        )

    def _against(axis: str) -> tuple[tuple[str, float | None], ...]:
        value = long_run[axis]
        return (("x1", 0.0), (f"the asymptotic {_format_factor(value)}" if value is not None else "", value))

    guarded = peaks["by_delta_cal_max_bits"][limit]
    at_horizon = {
        config: f"{sum(r['n_at_last_readout'] > 0 for r in rows)} of {len(rows)}" for config, rows in guarded["curves"].items()
    }
    lines.append(
        f"  Calibrated peaks (Delta_cal <= {limit} bits/res): {_measured(guarded['fit']['n_params_total'], _against('n_params_total'))} "
        f"on total parameters, {_measured(guarded['fit']['n_params_active_core'], _against('n_params_active_core'))} on the active "
        f"core. The peak is the last readout, a value at the horizon and not a maximum the run has passed, for "
        f"{at_horizon['configuration_a']} capacities of Config A and {at_horizon['configuration_b']} of Config B."
    )
    at_peak = peaks["supply_at_peak_epochs"]
    if at_peak:
        shown = [
            f"{source} {_format_factor(_predicted(by_axis['n_params_total']))} ({_supplies(by_axis['n_params_total'])})"
            if _predicted(by_axis["n_params_total"]) is not None
            else f"{source} no finite ratio ({_supplies(by_axis['n_params_total']) or 'not measured'})"
            for source, by_axis in at_peak["by_source"].items()
        ]
        lines.append(
            f"    Supply at the peak epochs of the capacities nearest the bend (Config A epoch {at_peak['peak_epoch']['configuration_a']}, "
            f"Config B epoch {at_peak['peak_epoch']['configuration_b']}), bits per total parameter, predicts: " + "; ".join(shown) + "."
        )
    sensitivity = "; ".join(
        f"{key} {_format_factor(view['fit']['n_params_total']['log_knee_ratio'][pair]['value'])}"
        if view["fit"]["n_params_total"] is not None and view["fit"]["n_params_total"]["log_knee_ratio"][pair]["value"] is not None
        else f"{key} not read"
        for key, view in peaks["by_delta_cal_max_bits"].items()
    )
    lines.append(f"    By the limit on Delta_cal (bits/res), on total parameters: {sensitivity}.")
    for level, view in block["matched_individual_gain"].items():
        counts = ", ".join(f"{len(view['curves'][config])} of Config {label}" for label, config in (("A", "configuration_a"), ("B", "configuration_b")))
        lines.append(
            f"  Equal delta_h_individual = {level} bits/res ({counts} capacities reach it between two readouts): "
            f"{_measured(view['fit']['n_params_total'], _against('n_params_total'))} on total parameters."
        )
    for epoch, view in block["matched_horizon"].items():
        predictions = [
            (source, _predicted(by_epoch[epoch]["n_params_total"])) for source, by_epoch in matched.items() if epoch in by_epoch
        ]
        shown = "; ".join(f"{source} predicts {_format_factor(value) if value is not None else 'no finite ratio'}" for source, value in predictions)
        lines.append(
            f"  Matched horizon, epoch {epoch}, on total parameters: {_measured(view['fit']['n_params_total'], (('x1', 0.0), *predictions))}"
            + (f"; {shown}." if shown else ".")
        )
    return lines


def _is_at_or_below(scale_id: str, other: str) -> bool:
    return parse_nominal_params(scale_id)[1] <= parse_nominal_params(other)[1]


def _plateau_reading(result: Mapping[str, Any]) -> list[str]:
    """The flat top and the march of the maximum: the knee read without any supply constant."""
    lines: list[str] = []
    for corpus_key, corpus in result["corpora"].items():
        for objective, block in corpus["objectives"].items():
            usable = [e for e, flat in block["plateau"].items() if len(flat["seed_spread_bits_per_res"]) >= 3]
            if not usable:
                continue
            flat = block["plateau"][usable[-1]]
            steps = ", ".join(
                f"{step['from']} to {step['to']} {step['step_bits_per_res']:+.4f}"
                + ("" if step["resolved"] is None else " resolved" if step["resolved"] else " inside the noise")
                for step in flat["steps"]
            )
            spread = ", ".join(
                f"{scale} {'one seed' if value is None else format(value, '.4f')}"
                for scale, value in flat["seed_spread_bits_per_res"].items()
            )
            march = block["regimes"]["over_capacity_maximum_p"]
            line = (
                f"{corpus_key} {objective}, epoch {usable[-1]}: {flat['n_params_at_smallest_capacity']} parameters already reach "
                + (f"{flat['share_at_smallest_capacity']:.1%}" if flat["share_at_smallest_capacity"] is not None else "an unread share")
                + f" of the best reusable gain, which is at {flat['best_capacity']}. Steps between neighbouring capacities, bits/res: "
                f"{steps}. Seed spread by capacity, the sweep's only error bar: {spread}."
            )
            if march:
                line += " Interpolated maximum by epoch: " + ", ".join(f"{e} {_format_p(p)}" for e, p in march.items()) + "."
            # The verdict follows the steps on the rising side and nothing else: a flat top needs a resolved
            # lower edge and at least one step inside it that the seed spread cannot tell from zero.
            rising = [step for step in flat["steps"] if step["resolved"] is not None and _is_at_or_below(step["to"], flat["best_capacity"])]
            if flat["best_capacity"] == next(iter(flat["seed_spread_bits_per_res"])):
                line += " The best gain is at the smallest capacity, so the grid holds no lower edge for it yet."
            elif not rising:
                line += " No step on the rising side has two seeds at both ends, so whether the top is flat is unread."
            elif all(step["resolved"] for step in rising):
                line += " Every step up to the best capacity is resolved, so this top is a peak and not a plateau."
            else:
                line += (
                    f" {sum(1 for step in rising if not step['resolved'])} of {len(rising)} steps up to the best capacity are inside "
                    "the noise while the lowest is resolved, so this top is a plateau and not a peak."
                )
            lines.append(line)
    return lines


def _calibration_collapse_reading(result: Mapping[str, Any]) -> list[str]:
    """How over-capacity failure happens, and how little calibration does where the knee is."""
    lines: list[str] = []
    for corpus_key, corpus in result["corpora"].items():
        for objective, block in corpus["objectives"].items():
            usable = [e for e, by_scale in block["calibration"].items() if len(by_scale) >= 3]
            if not usable:
                continue
            epoch = usable[-1]
            by_scale, flat = block["calibration"][epoch], block["plateau"][epoch]
            table = ", ".join(
                f"{scale} {entry['correction_bits_per_res']:+.4f} / {entry['uncalibrated_bits_per_res']:+.4f} / {entry['fold_temperature']:.2f}"
                for scale, entry in by_scale.items()
            )
            scales = list(by_scale)
            plateau_scales = scales[: scales.index(flat["best_capacity"]) + 1]
            on_plateau = max(abs(by_scale[scale]["correction_bits_per_res"]) for scale in plateau_scales)
            largest = by_scale[scales[-1]]
            line = (
                f"{corpus_key} {objective}, epoch {epoch}: over-capacity failure is calibration collapse, not a gentle loss of "
                f"generalization. By capacity, calibration's work on the homolog set L_H - L_H_cal / the uncalibrated gain "
                f"H_0 - L_H / the fold temperature: {table}."
            )
            if largest["uncalibrated_bits_per_res"] < 0.0:
                line += (
                    f" At {scales[-1]} the uncalibrated gain is {largest['uncalibrated_bits_per_res']:.3f} bits/res, so the model "
                    f"spends more per held-out residue than a uniform code, and the reported gain is what survives flattening the "
                    f"predictive distribution {largest['fold_temperature']:.1f}-fold"
                    + (f", a correction {largest['correction_over_gain']:.0f}x the gain it leaves." if largest["correction_over_gain"] else ".")
                )
            line += (
                f" Up to the best capacity the correction is at most {on_plateau:.4f} bits/res, so the stretch of curve that carries "
                "the knee is read essentially uncalibrated."
            )
            lines.append(line)
    return lines


def _supply_against_capacity_reading(result: Mapping[str, Any]) -> list[str]:
    """Whether a parameter's bits depend on how many parameters there are. The product form presumes they do not."""
    lines: list[str] = []
    for corpus_key, corpus in result["corpora"].items():
        for objective, block in corpus["objectives"].items():
            usable = [e for e, entry in block["in_sweep_supply"].items() if len(entry["against_capacity"]["bits_per_param"]) >= 3]
            if not usable:
                continue
            against = block["in_sweep_supply"][usable[-1]]["against_capacity"]
            levels = ", ".join(f"{scale} {value:.3g}" for scale, value in against["bits_per_param"].items())
            slopes = ", ".join(f"{step['from']} to {step['to']} {step['value']:+.2f}" for step in against["log_slope"])
            line = f"{corpus_key} {objective}, epoch {usable[-1]}: individual storage per parameter against capacity, bits/param: {levels}."
            if against["fold_range"] is not None:
                line += (
                    f" It spans {against['fold_range']:.1f}x across the grid, so a parameter's bits depend on how many "
                    "parameters there are and S(t) = c(t) P is not a constant times a parameter count."
                )
            if slopes:
                line += (
                    f" Slope of stored bits against P: {slopes}. The estimate reads as a supply only where that slope is "
                    "near 1, and as what this corpus asked of those parameters where it is near 0."
                )
            lines.append(line)
    return lines


def _reading(result: Mapping[str, Any]) -> list[str]:
    """Plain-language reading of the numbers above; it describes and concludes nothing beyond them.

    Ordered so that what no supply measurement can touch comes first: the demand-side knee ratios, in which
    supply per parameter cancels, and the plateau, which is read against seed spread alone; then the two
    findings that bound every supply reading, individual storage per parameter against capacity, which
    confronts the product form `S(t) = c(t) P`, and the calibration collapse above the knee; then the supply
    clock; then the knees, the demand at them and the configuration comparison, each of which reads a supply
    constant somewhere.
    """
    lines = [
        ("SYNTHETIC FIXTURE RECEIPTS, NOT MEASUREMENTS. " if result["inputs"]["synthetic"] else "")
        + f"{result['inputs']['n_receipts_complete']} complete and {result['inputs']['n_receipts_running']} running "
        "receipts; a knee is read from an epoch once three capacities (interior maximum), four (elbow) or six "
        "(bend centre, half slope, shared-shape fit) exist. Measured over predicted is the knee ratio on the eta "
        "axis, where InfoSD predicts x1."
    ]
    composition = {key: corpus.get("composition") for key, corpus in result["corpora"].items()}
    record = result["nominal_diversity_composition"]
    pre_stated = result["pre_stated_horizon"]
    demand_ratios = [
        line
        for name, block in result["cross_corpus"].items()
        for line in _cross_corpus_reading(name, block, composition, record, pre_stated)
    ]
    if demand_ratios:
        lines.append(
            "Demand-side ratio tests first, because they need no supply measurement: at one objective and one horizon a "
            "ratio of knees cancels supply per parameter, whatever it is and however it varies with capacity, so these "
            "confront the demand law on their own. The family-count pair confronts K_reuse(M) = K_shared + A M^alpha and "
            "the corpus-size pair confronts demand against D, on the one test set every corpus of the sweep shares. "
            "Everything below them that reads a supply constant is bounded by the two readings that come next."
        )
        lines.extend(demand_ratios)
    lines.extend(_plateau_reading(result))
    lines.extend(_supply_against_capacity_reading(result))
    lines.extend(_calibration_collapse_reading(result))
    lines.extend(_supply_clock_reading(result["supply_clock"]))
    for corpus_key, corpus in result["corpora"].items():
        for objective, block in corpus["objectives"].items():
            usable = [e for e, k in block["knees"].items() if k["interior_maximum"] is not None]
            if not usable:
                lines.append(f"{corpus_key} {objective}: fewer than three capacities so far.")
                continue
            epoch = usable[-1]
            knee = block["knees"][epoch]
            boot, centre, top, half, elbow = (knee[k] for k in ("bootstrap", "bend_center", "interior_maximum", "half_slope", "elbow"))
            head = f"{corpus_key} {objective}, epoch {epoch}, {knee['n_capacities']} capacities: held-out reusable gain "
            if centre is None:
                head += "has too few capacities for a smooth fit."
            elif centre["p"] is None:
                head += f"has no bend centre ({centre['position']})."
            else:
                fit = knee["smooth_hinge_fit"]
                head += (
                    f"bends at P = {_format_p(centre['p'])}{_format_p_interval(boot['bend_center'])} over "
                    f"{fit['transition_width_efolds']:.2g} e-folds, slope {fit['rise_slope_per_decade']:+.3f} then "
                    f"{fit['end_slope_per_decade']:+.3f} bits/res per decade."
                )
            if top["position"] == "interior":
                head += (
                    f" It peaks at P = {_format_p(top['p'])}{_format_p_interval(boot['interior_maximum'])} and is "
                    f"{top['drop_to_largest_capacity']:.3f} bits/res lower at the largest capacity."
                )
            elif top["position"] == "below_smallest_capacity":
                head += " It is highest at the smallest capacity: the turnover lies below the grid."
            else:
                head += " No over-capacity turnover up to the largest capacity."
            if half is not None:
                head += (
                    f" Half-slope capacity P = {_format_p(half['p'])}{_format_p_interval(boot['half_slope'])}."
                    if half["p"] is not None
                    else f" No half-slope capacity ({half['position']})."
                )
            if elbow is not None:
                head += (
                    f" Two-segment elbow at P = {_format_p(elbow['p'])}, slope {elbow['slope_below_per_decade']:+.3f} then "
                    f"{elbow['slope_above_per_decade']:+.3f} bits/res per decade"
                    + (" (smooth curvature: the elbow follows the grid centre, not the knee)." if elbow["smooth_curvature"] else ".")
                )
            first = block["regimes"]["first_epoch_with_interior_maximum"]
            head += f" First epoch with an interior maximum: {first if first is not None else 'none yet'}."
            lines.append(head)
        for epoch in reversed(list(corpus["alignment"])):
            tables, joint = corpus["alignment"][epoch], corpus["shared_shape_fit"].get(epoch)
            if joint is None and all(table["spread_raw_p"] is None for table in tables.values()):
                continue
            label = f"{corpus_key}, epoch {epoch}"
            for estimator in KNEE_ESTIMATORS:
                table = tables[estimator]
                knees = ", ".join(f"{o} {_format_p(p)}" for o, p in table["knee_p"].items())
                if estimator == "bend_center":
                    none = ", ".join(
                        f"{o} {block['knees'][epoch][estimator]['position'] if block['knees'][epoch][estimator] else 'too few capacities'}"
                        for o, block in corpus["objectives"].items()
                        if epoch in block["knees"] and o not in table["knee_p"]
                    )
                    knees = "; ".join(part for part in (knees, f"none for {none}" if none else "") if part)
                elif table["spread_raw_p"] is None:
                    continue
                smooth = estimator == "elbow" and any(
                    corpus["objectives"][o]["knees"][epoch]["elbow"]["smooth_curvature"] for o in table["knee_p"]
                )
                lines.append(
                    f"{label}, {estimator}: knees ({knees})"
                    + (f" span {table['spread_raw_p']:.1f}x in raw P" if table["spread_raw_p"] is not None else "")
                    + (" (smooth curvature: these elbows follow the grid centre)." if smooth else ".")
                )
                if estimator != "bend_center":
                    continue
                for source, entry in table["by_supply_source"].items():
                    if len(entry["c_times_knee_p_bits"]) < 2:
                        continue
                    spread = entry["spread_c_times_knee_p"]
                    lines.append(
                        f"  {source}: "
                        + (
                            f"{spread:.1f}x in c(t) P."
                            if spread is not None
                            else "zero supply measured for an objective, so no finite spread."
                        )
                    )
                if joint is not None:
                    lines.extend(_shared_shape_reading(label, joint))
            break
        lines.extend(_measured_demand_reading(corpus_key, corpus))
    lines.extend(_objective_ratio_reading(result["objective_knee_ratios_across_corpora"]))
    for name, block in result["supply_configuration_b"].items():
        lines.extend(_supply_configuration_reading(name, block))
    return lines


def analyze_knee_sweep(
    out_dir: Path | str,
    *,
    design: Mapping[str, Any],
    receipts_root: Path | str = CODE_ROOT,
    random_supply_dirs: Sequence[Path | str] = (),
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Analyse whatever receipts exist under `out_dir` (complete and running); nothing here refuses.

    Per corpus and objective: seed-mean curves against `P` at every trajectory epoch; the knee of
    `delta_h_reuse` in `log P` by `smooth_hinge_knees` (bend centre, half-slope capacity), `interior_maximum`
    and `two_segment_elbow` with 95% intervals (`bootstrap_knees`);
    the two regimes (elbows before the first epoch with an interior maximum, maxima from then on);
    `E_gen`, `E_mem`, `W` and the trajectory turnover per capacity. Supply constants from three sources:
    (i) the earlier random-pool receipts under `receipts_root`, (ii) in-sweep, (iii) this trainer's
    random-pool runs, which `supply_clock` also reads against (i) under two clocks (`_supply_clock`). In-sweep, `D [H_ref - L_T]_+ / P` is reported for two references. With
    `H_ref = log2(20)` (`saved_traffic_bits_per_param`) it is not a supply constant: a reusable bit is cashed
    in on many residues, so it grows without bound as `P` shrinks. With `H_ref = L_H_cal`
    (`individual_bits_per_param`; `L_T` is the uncalibrated loss the model achieves on its training set,
    `L_H_cal` what those residues cost without memorizing them) it counts only bits that do not transfer to
    held-out homologs, a lower bound on `c(t)`; its maximum over capacities enters the alignment, and
    `against_capacity` keeps it per capacity with the slope of stored bits against `P`, which confronts the
    product form `S(t) = c(t) P` and says where the estimate is bounded by capacity rather than by the corpus
    (`_supply_against_capacity`). Knees are
    aligned per epoch across objectives against every source, one estimator at a time (`alignment`), and the
    knee ratios are measured directly by `shared_shape_fit` and set beside every source's prediction. The
    demand is measured at the knee, `K = c(t) P*`, beside the corpus's saved traffic `B_corpus = D delta_h_reuse`
    and their ratio, the reuse factor (`demand.measured`, `_measured_demand`). With a
    Per objective and epoch a corpus also carries `plateau` (seed spread per capacity, the share of the best
    gain the smallest capacity reaches, and which steps between neighbouring capacities are resolved against
    that spread) and `calibration` (what temperature scaling does to the gain at each capacity); the corpus
    carries `demand.tier_offset`, the bias in the memorization gap measured from the cells that stored nothing,
    which enters the in-sweep supply as a second, corrected source and nothing else. With a
    second corpus, `cross_corpus` compares the two M per objective and epoch and
    `objective_knee_ratios_across_corpora` averages the objective ratios over them; with the nested corpus,
    `cross_corpus` also compares the two D (`_cross_corpus`). All of that is
    the reference configuration; with Config B runs, `supply_configuration_b` compares the two configurations
    on each corpus both ran (`_supply_configuration_b`), with the asymptotic supply of `random_supply_dirs`.
    """
    receipts = load_knee_receipts(out_dir)
    rng = np.random.default_rng(int(bootstrap_seed))
    root = Path(receipts_root)
    prior = load_prior_supply_receipts(design, root)
    by_configuration = {
        name: [r for r in receipts if r["run_spec"].get("config_id", CONFIG_A_ID) == config_id]
        for name, config_id in SUPPLY_CONFIGURATIONS.items()
    }
    receipts = by_configuration["configuration_a"]
    warmup_steps = int(design["training"]["warmup_steps"])
    pool_receipts = [r for r in receipts if r["corpus"]["kind"] == CORPUS_RANDOM_POOL]
    pool = _random_pool_supply(pool_receipts, warmup_steps=warmup_steps)
    sizing_json = root / PUBLISHED_SIZING_REL_PATH
    published = load_published_demand_prior(sizing_json) if sizing_json.is_file() else None
    reference_dir = root / str(design["mlm_reference_runs_dir"])

    def _natural_by_corpus(found: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
        """Natural receipts by corpus name, each M's own corpus first and then its other sizes, largest first.

        A corpus is one family count at one size, so a run on the nested subsample, on the bundle the compact
        corpus was cut from, or on another cut of that bundle is a corpus of its own. Grouping any of them with
        the compact corpus would average a different corpus's gain into its curve as if it were a further seed.
        """
        grouped: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
        for receipt in found:
            if receipt["corpus"]["kind"] == CORPUS_NATURAL:
                corpus = receipt["corpus"]
                other_d = int(corpus.get("nested_d_tokens", 0) or corpus.get("source_d_tokens", 0))
                grouped[(int(corpus["m_superfamilies"]), other_d)].append(receipt)
        return {_corpus_key(*where): grouped[where] for where in sorted(grouped, key=lambda w: (w[0], w[1] != 0, -w[1]))}

    composition_record = design["nominal_diversity_composition"]
    pre_stated_horizon = int(design["pre_stated_horizon"]["epochs"])
    corpora: dict[str, Any] = {}
    natural = _natural_by_corpus(receipts)
    for corpus_key, runs in natural.items():
        m = int(runs[0]["corpus"]["m_superfamilies"])
        d_tokens = int(runs[0]["corpus"]["realized_d_tokens"])
        objectives = {
            o: _objective_block(runs, o, n_draws=int(bootstrap_draws), rng=rng)
            for o in OBJECTIVES
            if any(r["run_spec"]["objective"] == o for r in runs)
        }
        tier_offset = _tier_offset(objectives)
        _apply_tier_offset(objectives, tier_offset, d_tokens)
        k_reuse = (
            float(published["K_shared_bits"] + published["A_bits"] * float(m) ** published["alpha"]) if published else None
        )
        alignment: dict[str, Any] = {}
        shared_shape: dict[str, Any] = {}
        caps_latest: dict[str, float] = {}
        for epoch in sorted({int(e) for block in objectives.values() for e in block["knees"]}):
            key = str(epoch)
            caps = {
                o: d_tokens * max(row["delta_h_reuse"] for row in block["curves"][key])
                for o, block in objectives.items()
                if key in block["curves"]
            }
            caps_latest.update(caps)
            sources = _supply_sources(epoch, prior=prior, pool=pool, objectives=objectives)
            alignment[key] = {}
            for estimator in KNEE_ESTIMATORS:
                knee_p = {
                    o: block["knees"][key][estimator]["p"]
                    for o, block in objectives.items()
                    if key in block["knees"] and block["knees"][key][estimator] and block["knees"][key][estimator]["p"] is not None
                }
                alignment[key][estimator] = _alignment(knee_p, sources, b_corpus_bits=caps, k_reuse_published_bits=k_reuse)
            rows = {o: block["curves"][key] for o, block in objectives.items() if key in block["curves"]}
            joint = shared_shape_fit(
                {o: np.log([r["n_params_total"] for r in curve]) for o, curve in rows.items()},
                {o: [r["delta_h_reuse_by_seed"] for r in curve] for o, curve in rows.items()},
                n_draws=int(bootstrap_draws),
                rng=rng,
            )
            if joint is not None:
                joint["by_supply_source"] = _log_knee_ratio_against_supply(joint["log_knee_ratio"], sources, b_corpus_bits=caps)
                shared_shape[key] = joint

        contrast = None
        reference = _mlm_reference_curve(reference_dir, m) if reference_dir.is_dir() else []
        ours = objectives.get("mlm_15", {}).get("curves", {}).get(str(reference[0]["epochs"])) if reference else None
        if ours:
            def _side(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
                log_p, gain = np.log([r["n_params_total"] for r in rows]), [r["delta_h_reuse"] for r in rows]
                columns = ("scale_id", "n_seeds", "n_params_total", "delta_h_reuse", "delta_h_individual", "Delta_cal")
                return {
                    "curve": [{k: r[k] for k in columns} for r in rows],
                    "interior_maximum": interior_maximum(log_p, gain) if len(rows) >= 3 else None,
                    "elbow": two_segment_elbow(log_p, gain),
                }

            contrast = {
                "epoch": int(reference[0]["epochs"]),
                "reference": {"d_tokens": reference[0]["d_tokens"], **_side(reference)},
                "this_sweep": {"d_tokens": d_tokens, **_side(ours)},
            }
        corpora[corpus_key] = {
            "m_superfamilies": m,
            "d_tokens": d_tokens,
            "composition": composition_record["by_m_superfamilies"].get(str(m)),
            "demand": {
                "K_reuse_published_bits": k_reuse,
                "B_corpus_bits": caps_latest,
                "B_corpus_definition": (
                    "cumulative saved traffic: D times the largest delta_h_reuse over capacities at the objective's latest "
                    "epoch, in its own loss"
                ),
                "tier_offset": tier_offset,
                "measured": _measured_demand(objectives, alignment),
            },
            "objectives": objectives,
            "alignment": alignment,
            "shared_shape_fit": shared_shape,
            "mlm_15_contrast_with_demand_calibration": contrast,
        }

    compared = by_configuration["configuration_b"]
    asymptotic = load_asymptotic_supply(random_supply_dirs)
    supply_comparison: dict[str, Any] = {}
    for corpus_key, compared_runs in _natural_by_corpus(compared).items():
        reference_block = corpora.get(corpus_key, {}).get("objectives", {}).get(SUPPLY_COMPARISON_OBJECTIVE)
        if reference_block is None:
            continue
        runs = {
            name: [r for r in found if r["run_spec"]["objective"] == SUPPLY_COMPARISON_OBJECTIVE]
            for name, found in (("configuration_a", natural[corpus_key]), ("configuration_b", compared_runs))
        }
        blocks = {
            "configuration_a": reference_block,
            "configuration_b": _objective_block(runs["configuration_b"], SUPPLY_COMPARISON_OBJECTIVE, n_draws=int(bootstrap_draws), rng=rng),
        }
        pools = {
            "configuration_a": pool.get(SUPPLY_COMPARISON_OBJECTIVE, {}),
            "configuration_b": _random_pool_supply(
                [r for r in compared if r["corpus"]["kind"] == CORPUS_RANDOM_POOL], warmup_steps=warmup_steps
            ).get(SUPPLY_COMPARISON_OBJECTIVE, {}),
        }
        supply_comparison[corpus_key] = {
            **_supply_configuration_b(runs, blocks, pools, asymptotic, n_draws=int(bootstrap_draws), rng=rng),
            "configuration_b": blocks["configuration_b"],
        }

    receipts = [*receipts, *compared]
    synthetic = sum(bool(r.get("synthetic")) for r in receipts)
    if receipts and synthetic not in (0, len(receipts)):
        raise ValueError(
            f"{synthetic} of {len(receipts)} receipts are synthetic: a reading is over measurements or over "
            f"fixtures, never a mix of the two"
        )
    result: dict[str, Any] = {
        "schema": ANALYSIS_SCHEMA,
        "experiment": EXPERIMENT,
        "created_at_utc": _now_utc(),
        "inputs": {
            "n_receipts_complete": sum(r["status"] == "complete" for r in receipts),
            "n_receipts_running": sum(r["status"] != "complete" for r in receipts),
            "synthetic": bool(synthetic),
            "bootstrap_draws": int(bootstrap_draws),
            "bootstrap_seed": int(bootstrap_seed),
            "published_demand_law": published,
        },
        "definitions": {
            "knee_axis": "n_params_total; knees are read from delta_h_reuse = log2(20) - L_H_cal",
            "turnover_min_drop_bits": TURNOVER_MIN_DROP_BITS,
            "intervals": POOLED_SCALE_BOOTSTRAP_NOTE,
            "bend_center": (
                "centre of the bend of a smooth-hinge fit in log P, where the slope is midway between its rise and its "
                f"end slope; read when the grid extends {BEND_RESOLVED_MIN_WIDTHS} fitted widths to each side of it"
            ),
            "half_slope": (
                "capacity at which the slope of the smooth-hinge fit has fallen to half its maximum; read when the "
                f"smallest capacity shows at least {HALF_SLOPE_OBSERVED_FRACTION} of that maximum"
            ),
            "shared_shape_fit": (
                "one fit of all objectives' curves with a shared width and end-to-rise slope ratio and a location, rise "
                "and level per objective; log_knee_ratio[a/b] = ln(P_a / P_b) of the locations, natural logarithm"
            ),
            "demand": (
                "measured at the knee, K = c(t) P*, per supply source; B_corpus = D delta_h_reuse is the corpus's cumulative "
                "saved traffic, which exceeds K by the reuse factor B_corpus / K because a stored bit is paid out again on "
                "every residue that reuses it"
            ),
            "supply_clock": (
                "the clock pool's c_tot per readout epoch beside an earlier receipt's value at the same epoch (passes) and "
                "at the same optimizer step (steps); the same against the step-matched pool of this sweep; and the pair "
                "of runs that differ only in their warmup"
            ),
            "cross_corpus": (
                "per objective and epoch, one shared-shape fit of a larger-M corpus's curve with the smallest-M corpus's: "
                "log_knee_ratio and log_level_ratio, larger over smaller; common_holdout reads the larger corpus on the "
                "smaller one's unseen homologs, own_holdouts each corpus on its own. For a corpus and its nested "
                "subsample (kind corpus_size; one test set for both) the same fit at equal epochs, at equal training "
                "tokens, on the calibrated peaks and at equal delta_h_individual"
            ),
            "objective_knee_ratios_across_corpora": (
                "per epoch and objective pair, the shared-shape log knee ratio of each corpus that is no nested subsample, "
                "their mean, and each further corpus over the first; intervals combine the corpora's bootstrap intervals "
                "as independent normal errors"
            ),
            "supply_configuration_b": (
                f"{CONFIG_B_ID} against {CONFIG_A_ID} under {SUPPLY_COMPARISON_OBJECTIVE}; log_knee_ratio "
                "configuration_b/configuration_a = ln(P*_b / P*_a) from one shared-shape fit per view, on n_params_total "
                "and on n_params_active_core (dense: without embeddings and sparse tables); a supply ratio predicts "
                "ln(c_a / c_b), with c in bits per parameter of the same axis"
            ),
            "delta_cal_max_bits": DELTA_CAL_MAX_BITS,
            "individual_gain_slices_bits": list(INDIVIDUAL_GAIN_SLICES_BITS),
            "E_gen_peak_fraction": E_GEN_PEAK_FRACTION,
            "E_mem_individual_bits": E_MEM_INDIVIDUAL_BITS,
            "level_comparability": (
                "ar and mdm levels are code lengths (mdm a bound); mlm_15 levels are conditional losses; "
                "only positions along log P are compared across objectives"
            ),
        },
        "supply": {"prior_receipts": prior, "random_pool": pool},
        "supply_clock": _supply_clock(design, prior, pool, pool_receipts),
        "corpora": corpora,
        "nominal_diversity_composition": composition_record,
        "pre_stated_horizon": pre_stated_horizon,
        "objective_knee_ratios_across_corpora": _objective_knee_ratios_across_corpora(corpora),
        "cross_corpus": _cross_corpus(corpora, natural, n_draws=int(bootstrap_draws), rng=rng),
        "supply_configuration_b": supply_comparison,
    }
    result["reading"] = _reading(result)
    return result
