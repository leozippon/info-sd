"""Prequential demand estimators beside the single pass, with the corpora that validate them.

The single pass of `prequential_demand_probe` codes 15% of the residues with a few hundred updates, so its learner
ends far above its converged loss and the estimate holds only what is learned fast. A prequential code may train
on past data for as long as it likes; only the coding of a sequence must precede its use. Three estimators are
run on one stream, a corpus's training sequences in a seeded random order whose end is reserved and never trained
on:

- online, single pass: the baseline, on a prefix of the stream;
- online, one pass per disjoint mask group: every sequence's residues are split into `PROBE_MASK_GROUPS` groups
  and pass `g` hides and codes group `g`, so every residue is coded once with that many times the updates. A
  sequence coded in pass `g` was an input in the earlier passes; the run measures what that saves;
- block: a ladder of prefixes of ratio 2, each trained from scratch over a horizon and scored on the reserved
  block with the weights of its lowest unseen-homolog loss, which gives the data-scaling learning curve that
  `prequential_demand.estimate_block_prequential_demand` integrates. Coded sequences are always unseen, so
  memorizing a prefix earns nothing.

The corpora are a natural tier of the fixed-D bundle, a random pool with that tier's lengths and residue
frequencies (nothing to learn beyond the frequencies), and planted families of independent position-specific
profiles (a known amount to learn). A measurement: no frozen file, no gate, no verdict.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, replace
from functools import partial
import hashlib
import itertools
import json
import math
from pathlib import Path
import signal
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import betaln, digamma, gammaln

from ..architectures.spec import LN2
from ..core.io import write_json_with_sha256
from ..distributed_eval import all_reduce_sum_f64
from ..panmodal_arena import prequential_demand
from ..panmodal_arena.spec import ONLINE_DELTA_CAL_GUARDRAIL
from .three_objective_capacity_knee import OBJECTIVES, TRAINING_OBJECTIVE
from ..provenance import collect_runtime_provenance
from ..supply_demand.corpus import sha256_file
from ..supply_demand.objectives import PackedSequenceStore, PreparedBatch, prepare_ar_batch
from ..supply_demand.spec import MASK_TOKEN_ID, PAD_TOKEN_ID, VOCAB_AA, canonicalize_objective
from ..supply_demand.training import PREEMPT_EXIT_CODE, ActiveLease, DistributedContext, SharedLeaseManager, atomic_torch_save
from .demand_supply_matrix import (
    CODE_ROOT,
    COMMON_CORE_M,
    EXPERIMENT_PREQUENTIAL_PROBE,
    FROZEN_DEMAND_PREDICTION_SCHEMA,
    FROZEN_DEMAND_REL_PATH,
    PHASE_MEASUREMENT,
    ProspectiveNaturalBundle,
    ProspectiveRunSpec,
    _cell_training_fields,
    _eval_autocast_ctx,
    _now_utc,
    _registered_run_readout,
    _require_schema,
    resolve_git_head_commit,
)
from .prequential_demand_probe import (
    PROBE_EVALUATION_KEYS,
    PROBE_LR_SCHEDULE,
    _build_learner,
    _demand_law_fits,
    _epoch_batches,
    _heartbeat,
    _Learner,
    _learner_record,
    _pass_step,
    _publish,
    _queue_and_context,
    _random_mask_batch,
    _require_probe_spec,
    _run_online_stream,
    _train_steps,
    _work_through,
    probe_evaluation_steps,
    probe_receipt_path,
    probe_step_log_dir,
)

PREQUENTIAL_SUITE_QUEUE_SCHEMA: str = "infosd_prequential_estimator_suite_queue"
PREQUENTIAL_SUITE_RUN_SCHEMA: str = "infosd_prequential_estimator_suite_run"
BLOCK_CHECKPOINT_SCHEMA: str = "infosd_prequential_estimator_suite_block_ckpt"
# A block rung's rolling checkpoint is rewritten this often, so an eviction costs at most this much training
BLOCK_CHECKPOINT_INTERVAL_SEC: float = 300.0
ESTIMATOR_ONLINE: str = "online"
ESTIMATOR_BLOCK: str = "block"
CORPUS_NATURAL: str = "natural"
CORPUS_RANDOM_UNIGRAM: str = "random_unigram"
CORPUS_PLANTED_FAMILIES: str = "planted_families"

# Streams: the seed of a corpus's order, the residues reserved at its end, and the smallest prefix of a ladder
PROBE_CORPUS_SEED: int = 20261209
PROBE_RESERVED_RESIDUES: int = 2_000_000
PROBE_LADDER_MIN_RESIDUES: int = 16_000
# Planted profiles are draws from a symmetric Dirichlet of this concentration: the commonest residue of a position
# then has about half the mass, which lets a model recognize a family from the residues it sees
PROBE_PLANTED_CONCENTRATION: float = 0.1

# Every residue of a sequence is hidden in exactly one of this many forward passes. `mask_group_ids`
# partitions each sequence's residues by `permutation(n_res) % PROBE_MASK_GROUPS`, so the groups are exactly
# disjoint and exactly exhaustive at any count: the per-pass rate is 1 / this, not the objective's own 15%,
# and no residue is ever left unmasked. Changing this changes how fine the partition is, nothing else.
PROBE_MASK_GROUPS: int = 7
PROBE_MASK_SEED: int = 20261209
# Readouts taken while training use this many masking draws; a run's train split is the head of its prefix
PROBE_SELECTION_EVAL_DRAWS: int = 2
PROBE_TRAIN_SAMPLE_SEQUENCES: int = 1024
# Disjoint-mask passes are evaluated after these shares of every pass, before the pass's last eighth and at its end
PROBE_LEAK_PASS_FRACTIONS: tuple[float, ...] = (0.125, 0.25, 0.5)

# Block rungs: constant learning rate after this warm-up; a readout every epoch, at least every
# PROBE_BLOCK_MIN_EVAL_STEPS steps, and at the powers of two before the first of those
PROBE_BLOCK_WARMUP_STEPS: int = 30
PROBE_BLOCK_MIN_EVAL_STEPS: int = 50
# A rung trains for this many epochs of its prefix, at least PROBE_BLOCK_MIN_HORIZON_STEPS steps. Training never
# stops early: a loss that sits on a plateau before it falls would end a rung too soon
PROBE_BLOCK_HORIZON_EPOCHS: int = 30
PROBE_BLOCK_MIN_HORIZON_STEPS: int = 3000
# A rung has bottomed out when, by the end of its training, its unseen-homolog loss had not fallen by
# PROBE_BLOCK_MIN_IMPROVEMENT bits per residue for this many evaluations (at least PROBE_BLOCK_MIN_PATIENCE_STEPS steps)
PROBE_BLOCK_PATIENCE_EVALUATIONS: int = 4
PROBE_BLOCK_MIN_PATIENCE_STEPS: int = 300
PROBE_BLOCK_MIN_IMPROVEMENT: float = 0.001

# Queues. The pilot tier's ladder runs first and its foot is the natural control
PROBE_PILOT_M: int = 1024
# The two control stages. `controls` runs under the design's world size on GPUs and compares learners on the first
# residues of the pilot tier; `cpu_controls` runs in one process on corpora small enough for a CPU, where the
# middle planted corpus takes the natural control's place and lends the random pool its lengths and frequencies.
# A CPU step costs about half a second at any batch size (the optimizer's orthogonalization), so that stage keeps
# its steps few: closer model sizes, a larger online batch and a shorter random pool.
# Per stage: the two model sizes, the per-rank batch of block runs (None for the design's) and of the online
# controls, the smallest rung, the planted corpora, and the residues of the random pool and the natural control
PROBE_CONTROL_SCALES: dict[str, dict[str, Any]] = {
    "controls": {
        "world_size": None,
        "sizes": ("8m", "50m"),
        "batch_size": None,
        "online_batch": 4,
        "ladder_min_residues": PROBE_LADDER_MIN_RESIDUES,
        "planted_m": (16, 64, 256),
        "planted": {"sequences_per_family": 256, "length": 64, "reserved_sequences": 2048, "held_out_sequences": 2048, "unseen_fold_families": 64},
        "pool_residues": 2_048_000,
        "pool_reserved_residues": PROBE_RESERVED_RESIDUES,
        "natural_control": True,
    },
    "cpu_controls": {
        "world_size": 1,
        "sizes": ("1m", "2m"),
        "batch_size": 16,
        "online_batch": 16,
        "ladder_min_residues": 1024,
        "planted_m": (4, 16, 64),
        "planted": {"sequences_per_family": 128, "length": 32, "reserved_sequences": 2048, "held_out_sequences": 512, "unseen_fold_families": 16},
        "pool_residues": 16_384,
        "pool_reserved_residues": 65_536,
        "natural_control": False,
    },
}
PROBE_CONTROL_LR_SCALES: tuple[float, ...] = (0.5, 2.0)
# Per-rank batch sizes of the single pass across which its estimate is compared
PROBE_CONTROL_BATCHES: tuple[int, ...] = (64, 16, 4, 1)
# The random pool's rungs train this long, to show what a reading of the training loss returns
PROBE_CONTROL_OVERTRAINED_EPOCHS: int = 100
# Application: model sizes of a rung by its prefix size (upper bounds in residues), the size added on the top two
# rungs of chosen tiers, and the size of the disjoint-mask passes over a whole stream
PROBE_LADDER_SIZES: tuple[tuple[float, tuple[str, ...]], ...] = (
    (2_048_000, ("8m",)),
    (8_192_000, ("8m", "50m")),
    (math.inf, ("50m",)),
)
PROBE_LARGE_SIZE: str = "125m"
PROBE_STREAM_SIZE: str = "50m"
# The exact code of a planted position is tabulated at these profile concentrations and sequences per family
PLANTED_CODE_TABLE_SCHEMA: str = "infosd_planted_code_length_table"
PLANTED_CODE_TABLE_CONCENTRATIONS: tuple[float, ...] = (0.03, 0.1, 0.3, 0.5, 1.0, 3.0)
PLANTED_CODE_TABLE_SEQUENCES: tuple[int, ...] = tuple(2**k for k in range(14))

# Keyed payloads: a planted family whose profile is a point mass, so its sequences are one payload addressed by
# the family's key. The concentration below which the exact code is within a thousandth of the deterministic
# limit K L log2 A, which is also the content the map holds
KEYED_PAYLOAD_TABLE_SCHEMA: str = "infosd_keyed_payload_supply_table"
KEYED_PAYLOAD_CONCENTRATION: float = 1.0e-6
# A key is `key_digits` residues, so A^key_digits keys can be told apart, written `key_copies` times in the
# sequence: a masked objective reaches the payload when any one copy survives its masking
KEYED_PAYLOAD_KEY_DIGITS: int = 4
KEYED_PAYLOAD_KEY_COPIES: int = 4
# A supply slope this close to 1 means stored bits track parameters, so the measurement is capacity-bound
KEYED_PAYLOAD_CAPACITY_SLOPE_TOLERANCE: float = 0.15
# Above this share of the content stored, a capacity has taken what the corpus holds and bounds nothing
KEYED_PAYLOAD_CONTENT_BOUND_SHARE: float = 0.9
# Sequences per forward pass of a readout, and the orders a payload is coded under
KEYED_PAYLOAD_READOUT_BATCH: int = 256
# The filler readout draws residues that must carry no key information. It therefore must not share a seed with
# any corpus: a payload table is itself the first uniform draw of its corpus's stream, so the same seed hands the
# filler the very payload it is meant to replace and the control silently reads nil for every model.
KEYED_PAYLOAD_FILLER_SEED: int = 20261231
# Controls are read before results. A corpus with nothing shared by construction establishes what the
# instrument reads when there is nothing to read, and a corpus with a known exact code establishes that its
# exponent is right, and both of those have to be in front of a reader before any natural-corpus number is.
SUITE_CORPUS_READING_ORDER: tuple[str, ...] = ("random_unigram", "planted_families", "natural")
TRAINING_LOSS_IS_NOT_A_CODE_LENGTH_NOTE: str = (
    "The negative control is the measurement, not a formality. On a pool carrying the lengths and residue "
    "frequencies of a natural corpus but nothing shared between sequences, the estimator reads essentially "
    "nothing above the unigram, while the converged training loss of the same weights on the same residues "
    "reads orders of magnitude more. The smaller number is the correct one, because there is nothing there to "
    "describe. A converged training loss is therefore not a code length, measured rather than argued, and that "
    "conversion is the one the published demand law depends on."
)
SUITE_EXPONENT_BIAS_NOTE: str = (
    "The block estimator reads several times the exact sequential code of a learner told the families, and the "
    "factor grows with M, so its exponent in M is biased upward by the drift of that factor. The bias has a "
    "sign: a measured exponent should be read as high by about the drift, not merely as uncertain by it.\n"
    "Two thresholds follow and they are different numbers, which is worth keeping apart. Sub-linearity of the "
    "true exponent survives any reading below one plus the drift, because that is where the corrected value "
    "reaches one; the bias cannot explain sub-linearity away below it. Separately, a reading at the published "
    "exponent plus the drift is the reading that would correspond to the published value being correct, so a "
    "reading below that says the true exponent is smaller than published, not larger."
)
# How a planted stream is ordered. `shuffled` permutes the whole corpus at once, so a family's count in a
# prefix scatters around the nominal depth; `family_balanced` lays the stream out as rounds of a freshly shuffled
# family order, so every prefix of k M sequences holds each family exactly k times and a cell's depth is exact.
PLANTED_ORDER_SHUFFLED: str = "shuffled"
PLANTED_ORDER_FAMILY_BALANCED: str = "family_balanced"

PLANTED_SLOPE_REFERENCE_NOTE: str = (
    "An estimator's slope in log2 depth is judged against the exact code's own local slope between the same two "
    "prefixes, reported beside it, and never against the planted `VOCAB_AA - 1` parameters per position. At the "
    "sparsity these corpora are planted at, the optimal code itself implies far fewer parameters than were planted, "
    "because a sparse profile behaves as though it had fewer until depth is very large, so an estimator that "
    "recovered the planted value would be wrong rather than right. The same caution applies to any parameter count "
    "read off real families."
)

FINAL_PASS_LEAK_IS_UNEXPLAINED_NOTE: str = (
    "The per-pass leak measured on the reserved block departs from zero only in the last disjoint-mask pass; "
    "the earlier passes average about zero with no ordering among them. The mechanism is not known, and two "
    "candidates are refuted rather than merely untested, which is recorded here because both are the first "
    "thing a reader reaches for.\n"
    "Cumulative exposure of the context to earlier passes predicts a leak growing monotonically with the pass "
    "index. The measured values do not grow; they sit at about zero and then depart once. Over-subscription of "
    "the schedule predicts an overflow that must land in the final pass, which fits the shape, but it is false "
    "of this implementation: the mask groups come from a permutation of each sequence's residues taken modulo "
    "the group count, so they are exactly disjoint and exactly exhaustive at any count, the per-pass rate is "
    "one over the group count rather than the objective's own masking rate, and no residue is left unmasked. "
    "The passes cannot ask for more than the corpus, so nothing overflows.\n"
    "What remains is a shape with no mechanism. The leading untested candidate is the leak estimator rather "
    "than the learner: the correction uses an offset between two samples measured in the first pass, so it is "
    "extrapolated furthest at the last, and a single departure at the end with no trend before it is as "
    "consistent with a correction losing accuracy as with information reaching the model. Until that is "
    "separated, the leak-corrected figure is an estimate with an unexplained term in it, and the uncorrected "
    "and corrected values are both reported so neither is taken as the measurement.\n"
    "Re-measuring that offset in the last pass would not separate it, which is worth stating because it is "
    "the obvious thing to try. The offset is only clean in the first pass, where the not-yet-coded sample is "
    "still unseen; by the last pass that sample has been trained on, so the same difference mixes the sample "
    "offset with the effect being measured. What is measurable in every pass is a floor: two halves of the "
    "reserved block, neither of which any pass trains on, scored on the group the pass codes. Their "
    "difference carries no training effect at any pass, so it says how large a per-group difference between "
    "two samples of that size is at that point in training, and a leak below the floor of its own pass is "
    "not a measurement. That floor is recorded per pass beside the leak."
)
UNCONVERGED_WHOLE_STREAM_NOTE: str = (
    "A whole-stream estimate whose top rung adds a large fraction of the total is not an estimate: the top "
    "rung's level multiplies the whole stream, so the figure reports where that rung happened to stop rather "
    "than a code length. It must not be quoted, and the cost of that reaches past the one number. "
    "Extrapolating to a corpus orders of magnitude larger was the purpose of this probe, and an unconverged "
    "estimate cannot support an extrapolation in either direction; the limit is stated here rather than left "
    "to be discovered when an independent reading of the full corpus disagrees."
)
# Why the keyed-payload components below are unit-tested but have never been run on a cluster.
#
# They were built to separate two explanations of why masked objectives store less than autoregressive ones:
# that they reach less of the content, or that they have less capacity for it. A keyed payload makes the
# content's code length exact in closed form and its addressable share exact per objective, so the two come
# apart. `keyed_payload_code_lengths`, `keyed_payload_reachability`, `supply_slope`, the point-mass corpus in
# `load_probe_corpus` and `read_keyed_payload_codes` are complete and tested, including against an oracle that
# has stored the map and against a model that answers only from the prefix it was shown.
#
# They were not run because a more direct test of the same question became available on infrastructure that
# already exists. Autoregressive training conditions on a deterministic path, so memorizing is a lookup on one
# fixed key; a masked objective resamples the visible context every pass, so storing the same content needs a
# function robust to an enormous family of keys. Freezing the mask per sequence across all passes tests that
# directly, in minutes on one GPU, and needs no new corpus type, queue or executor. Building a second executor
# to measure what a running queue can measure would have put two sources behind one quantity.
#
# They are kept rather than deleted: the closed-form reference and the reachability weights are the only exact
# ones available here, and the readout is the only instrument that scores all three objectives under a single
# order. If the frozen-mask result needs a storage ceiling to be read against, this is it, already validated.
# One confound remains designed and unimplemented: autoregressive scoring also conditions on the payload
# prefix, which is vacuous once the key is read but a real shortcut before it, and `filler_prefix` measures
# only the prefix's contribution at readout, not during training.
KEYED_PAYLOAD_READOUT_NOTE: str = (
    "Stored bits are `content_bits` less the code length of the payload given its key, read on fresh sequences of "
    "keys the run trained on. The code is a joint one: the chain rule over payload positions, each conditioned on "
    "the key and the payload residues already coded. Per-position conditionals given the rest of the payload are "
    "not used, because a pseudo-likelihood does not sum to a code length and `content` less its total is not bits "
    "of anything. `left_to_right` is the common reading: it is the one order all three objectives can express, "
    "since causal attention fixes `ar` to it, so the three are compared under one code and no order difference "
    "enters. `random_order` is a second reading for the masked objectives only, which can condition on any subset. "
    "A caveat the common order does not remove: scoring left to right sweeps the masked share of the payload from "
    "1 down to 1/L, which is where `mdm` was trained and far from where `mlm_15` was, so a large `mlm_15` code is "
    "partly its readout channel rather than its storage. `filler_prefix` replaces the payload residues the model is "
    "shown with uniform draws, which carry no key information: `prefix_information_bits` is how much the true "
    "prefix bought beyond the key, and it is nil when the key alone addresses the payload, as it should be once "
    "the map is stored."
)


# --------------------------------------------------------------------------- #
# Corpora: a stream in a seeded order and a reserved block that no run trains on
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ProbeCorpus:
    """One corpus as the estimators use it. `stream` holds training-distribution sequences in the corpus's seeded
    order, so a prefix is its first sequences; `reserved` is the end of that order and is never trained on, which
    makes it exchangeable with every sequence a prefix has not reached."""

    stream: PackedSequenceStore
    reserved: PackedSequenceStore
    unseen_homolog: PackedSequenceStore
    unseen_fold: PackedSequenceStore
    unigram_entropy_bits: float
    # Planted corpora: the family of every stream and reserved sequence, and the profiles they were drawn from
    stream_family: np.ndarray | None = None
    reserved_family: np.ndarray | None = None
    profiles: np.ndarray | None = None


def _take(store: PackedSequenceStore, indices: np.ndarray) -> PackedSequenceStore:
    lengths = store.lengths[indices].astype(np.int32)
    offsets = np.zeros(indices.size + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    flat = np.empty(int(offsets[-1]), dtype=np.uint8)
    for row, idx in enumerate(indices.tolist()):
        flat[offsets[row] : offsets[row + 1]] = store.tokens_flat[store.offsets[idx] : store.offsets[idx + 1]]
    return PackedSequenceStore(tokens_flat=flat, offsets=offsets, lengths=lengths)


def _head(store: PackedSequenceStore, n_sequences: int) -> PackedSequenceStore:
    n_seq = min(int(n_sequences), store.n_sequences)
    return PackedSequenceStore(
        tokens_flat=store.tokens_flat[: store.offsets[n_seq]], offsets=store.offsets[: n_seq + 1], lengths=store.lengths[:n_seq]
    )


def stream_prefix(stream: PackedSequenceStore, residues: int | None) -> PackedSequenceStore:
    """The first sequences of a stream that fit in `residues` (at least one); the whole stream for `None`."""
    if residues is None:
        return stream
    return _head(stream, max(1, int(np.searchsorted(stream.offsets[1:], int(residues), side="right"))))


def probe_ladder(top_residues: int, smallest: int = PROBE_LADDER_MIN_RESIDUES) -> list[int]:
    """Prefix sizes of a ladder in residues: `smallest` doubled while the next rung stays at least half again
    below the top, then the top. The lower rungs are the same sizes on every stream."""
    rungs = [int(smallest)]
    while rungs[-1] * 2 * 1.5 <= int(top_residues):
        rungs.append(rungs[-1] * 2)
    if rungs[-1] * 1.5 > int(top_residues):
        raise ValueError(f"A ladder from {smallest} residues needs a top of at least {int(smallest * 1.5)}, got {top_residues}")
    return [*rungs, int(top_residues)]


def _unigram_entropy_bits(store: PackedSequenceStore) -> float:
    p = np.bincount(store.tokens_flat, minlength=VOCAB_AA).astype(np.float64)
    p = p[p > 0.0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def _key_block(family: np.ndarray, key_digits: int, key_copies: int) -> np.ndarray:
    """The key of each sequence: its family index in `key_digits` base-A digits, written `key_copies` times.

    Repetition is what makes a key survive masking: a masked objective reaches the payload whenever all the
    digits of any one copy are still visible (`keyed_payload_reachability`).
    """
    digits, copies = int(key_digits), int(key_copies)
    powers = VOCAB_AA ** np.arange(digits - 1, -1, -1, dtype=np.int64)
    block = (np.asarray(family, dtype=np.int64)[:, None] // powers) % VOCAB_AA
    return np.tile(block, (1, copies)).astype(np.uint8)


def _point_mass_profiles(rng: np.random.Generator, keys: int, length: int) -> np.ndarray:
    """Profiles that put all their mass on one residue per position: one uniform payload per key, so the
    payload is incompressible across keys and deterministic given its own key."""
    payload = rng.integers(0, VOCAB_AA, size=(int(keys), int(length)))
    profiles = np.zeros((int(keys), int(length), VOCAB_AA), dtype=np.float64)
    np.put_along_axis(profiles, payload[:, :, None], 1.0, axis=-1)
    return profiles


def _pack_rows(tokens: np.ndarray) -> PackedSequenceStore:
    n_seq, length = tokens.shape
    return PackedSequenceStore(
        tokens_flat=np.ascontiguousarray(tokens, dtype=np.uint8).reshape(-1),
        offsets=np.arange(n_seq + 1, dtype=np.int64) * length,
        lengths=np.full(n_seq, length, dtype=np.int32),
    )


def _sample_profiles(rng: np.random.Generator, profiles: np.ndarray, family: np.ndarray) -> np.ndarray:
    """One sequence per entry of `family`, every position drawn independently from its family's profile."""
    cdf = np.cumsum(profiles, axis=-1)
    out = np.empty((family.size, profiles.shape[1]), dtype=np.uint8)
    for start in range(0, family.size, 4096):
        fam = family[start : start + 4096]
        draws = rng.random((fam.size, profiles.shape[1], 1))
        out[start : start + 4096] = np.minimum((draws > cdf[fam]).sum(axis=-1), VOCAB_AA - 1)
    return out


def load_probe_corpus(corpus: Mapping[str, Any], bundle: ProspectiveNaturalBundle | None) -> ProbeCorpus:
    """Build a corpus from its descriptor; the same descriptor gives the same corpus everywhere.

    `natural`: tier `m_superfamilies` of the bundle, its training sequences in a seeded random order, the last
    `reserved_residues` of it reserved. `planted_families`: `m_superfamilies` families of one length, each an
    independent profile per position drawn from a symmetric Dirichlet; unseen homologs are new sequences of those
    families, unseen folds new families. `stream_order` is `shuffled`, which permutes the whole corpus at once and
    leaves a prefix's depth scattered around its nominal value, or `family_balanced`, which orders the stream as
    rounds of a freshly shuffled family order so that every prefix of k M sequences holds each family exactly k
    times; the reserved block is balanced over families either way under the latter. With `key_digits` and `key_copies` the same corpus becomes a keyed
    payload: each profile is a point mass, so a family is one uniform payload, and every sequence carries its
    family index in front as `key_digits` base-A digits written `key_copies` times. The payload is then
    incompressible across keys and addressable from any position that can still see one copy of a key, which a
    Dirichlet profile is not: unseen homologs become fresh sequences of trained keys, whose payload a model may
    have stored, and unseen folds sequences of keys it never saw, whose payload it cannot know. `random_unigram`: sequences with the lengths of the stream of the corpus
    `like`, whose residues are independent draws from that stream's residue frequencies, so nothing beyond the
    frequencies can be learned.
    """
    kind = str(corpus["kind"])
    rng = np.random.default_rng(int(corpus["seed"]))
    if kind == CORPUS_PLANTED_FAMILIES:
        m_val, length, n_reserved = int(corpus["m_superfamilies"]), int(corpus["length"]), int(corpus["reserved_sequences"])
        key_digits, key_copies = int(corpus.get("key_digits", 0)), int(corpus.get("key_copies", 0))
        if bool(key_digits) != bool(key_copies):
            raise ValueError(f"A keyed payload needs both key_digits and key_copies, got {key_digits} and {key_copies}")
        if key_digits and m_val > VOCAB_AA**key_digits:
            raise ValueError(f"{m_val} keys cannot be told apart by {key_digits} base-{VOCAB_AA} digits")
        concentration = np.full(VOCAB_AA, float(corpus["concentration"]))
        # A keyed payload is this corpus with a point mass for a profile: one payload per key, addressed by a
        # key the sequence carries, so every objective can reach it instead of inferring the family
        profiles = _point_mass_profiles(rng, m_val, length) if key_digits else rng.dirichlet(concentration, size=(m_val, length))
        order = str(corpus.get("stream_order", PLANTED_ORDER_SHUFFLED))
        if order == PLANTED_ORDER_SHUFFLED:
            family = rng.permutation(np.arange(m_val * int(corpus["sequences_per_family"]) + n_reserved) % m_val)
        elif order == PLANTED_ORDER_FAMILY_BALANCED:
            family = np.concatenate(
                [rng.permutation(m_val) for _ in range(int(corpus["sequences_per_family"]))]
                + [rng.permutation(np.arange(n_reserved) % m_val)]
            )
        else:
            raise ValueError(f"Unknown planted stream order {order!r}")
        n_folds = int(corpus["unseen_fold_families"])
        fold_profiles = _point_mass_profiles(rng, n_folds, length) if key_digits else rng.dirichlet(concentration, size=(n_folds, length))
        held_out = np.arange(int(corpus["held_out_sequences"]))

        def _rows(which: np.ndarray, from_profiles: np.ndarray, *, fold: bool = False) -> np.ndarray:
            """Sequences of the given families; keyed, each carries the key of its family in front."""
            payload = _sample_profiles(rng, from_profiles, which)
            if not key_digits:
                return payload
            # An unseen key is one no training sequence carried, so its digits continue past the trained keys
            return np.concatenate([_key_block(which + (m_val if fold else 0), key_digits, key_copies), payload], axis=1)

        if key_digits and n_folds and m_val + n_folds > VOCAB_AA**key_digits:
            raise ValueError(f"{m_val} keys and {n_folds} unseen keys do not fit {key_digits} base-{VOCAB_AA} digits")
        tokens = _rows(family, profiles)
        stream = _pack_rows(tokens[:-n_reserved])
        return ProbeCorpus(
            stream=stream,
            reserved=_pack_rows(tokens[-n_reserved:]),
            unseen_homolog=_pack_rows(_rows(held_out % m_val, profiles)),
            unseen_fold=_pack_rows(_rows(held_out % fold_profiles.shape[0], fold_profiles, fold=True)),
            unigram_entropy_bits=_unigram_entropy_bits(stream),
            stream_family=family[:-n_reserved],
            reserved_family=family[-n_reserved:],
            profiles=profiles,
        )
    if kind == CORPUS_NATURAL:
        if bundle is None:
            raise ValueError("A natural corpus needs the natural bundle")
        m_val = int(corpus["m_superfamilies"])
        stores = bundle.load_tier_stores(m_val)
        base = stores["train"]
        order = rng.permutation(base.n_sequences)
        from_end = np.cumsum(base.lengths[order][::-1].astype(np.int64))
        n_reserved = int(np.searchsorted(from_end, int(corpus["reserved_residues"]), side="left")) + 1
        if n_reserved >= base.n_sequences:
            raise ValueError(f"Reserving {corpus['reserved_residues']} residues leaves no stream in tier {m_val}")
        stream = _take(base, order[:-n_reserved])
        return ProbeCorpus(
            stream=stream,
            reserved=_take(base, order[-n_reserved:]),
            unseen_homolog=stores["unseen_homolog"],
            unseen_fold=stores["unseen_fold"],
            unigram_entropy_bits=_unigram_entropy_bits(stream),
        )
    if kind == CORPUS_RANDOM_UNIGRAM:
        base = load_probe_corpus(corpus["like"], bundle).stream
        frequencies = np.bincount(base.tokens_flat, minlength=VOCAB_AA).astype(np.float64)
        frequencies /= frequencies.sum()
        mean_length = float(base.lengths.mean())

        def pool(n_sequences: int) -> PackedSequenceStore:
            lengths = rng.choice(base.lengths, size=n_sequences).astype(np.int32)
            offsets = np.zeros(n_sequences + 1, dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            flat = rng.choice(VOCAB_AA, size=int(offsets[-1]), p=frequencies).astype(np.uint8)
            return PackedSequenceStore(tokens_flat=flat, offsets=offsets, lengths=lengths)

        stream = pool(int(math.ceil(int(corpus["stream_residues"]) / mean_length)))
        return ProbeCorpus(
            stream=stream,
            reserved=pool(int(math.ceil(int(corpus["reserved_residues"]) / mean_length))),
            unseen_homolog=pool(int(corpus["held_out_sequences"])),
            unseen_fold=pool(int(corpus["held_out_sequences"])),
            unigram_entropy_bits=_unigram_entropy_bits(stream),
        )
    raise ValueError(f"Unknown corpus kind {kind!r}")


# --------------------------------------------------------------------------- #
# Disjoint mask groups
# --------------------------------------------------------------------------- #

ALL_MASK_GROUPS: tuple[int, ...] = tuple(range(PROBE_MASK_GROUPS))


def mask_group_ids(lengths: np.ndarray, indices: np.ndarray, padded_len: int) -> np.ndarray:
    """Mask group of every residue of the given sequences of a store, `[B, padded_len]` with -1 as padding: a
    random partition into `PROBE_MASK_GROUPS` groups of equal size up to one residue, fixed by the sequence's
    index in its store (a prefix of a stream therefore has the stream's partition)."""
    out = np.full((len(indices), int(padded_len)), -1, dtype=np.int64)
    for row, (idx, n_res) in enumerate(zip(np.asarray(indices).tolist(), np.asarray(lengths).tolist())):
        out[row, :n_res] = np.random.default_rng((PROBE_MASK_SEED, int(idx))).permutation(int(n_res)) % PROBE_MASK_GROUPS
    return out


def _group_mask_batch(tokens: torch.Tensor, lengths: torch.Tensor, group_ids: torch.Tensor, group: int) -> PreparedBatch:
    """The masked-objective batch that hides one mask group of every sequence."""
    valid = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0) < lengths.unsqueeze(1)
    loss_mask = group_ids == int(group)
    targets = torch.where(valid, tokens, PAD_TOKEN_ID)
    return PreparedBatch(
        objective="mlm_15",
        input_ids=torch.where(loss_mask, MASK_TOKEN_ID, targets),
        attention_mask=valid,
        targets=targets,
        loss_mask=loss_mask,
        n_loss_per_seq=loss_mask.sum(dim=1),
        lengths=lengths,
    )


@torch.no_grad()
def score_mask_groups(
    model: nn.Module,
    store: PackedSequenceStore,
    ctx: DistributedContext,
    *,
    groups: Sequence[int] = ALL_MASK_GROUPS,
    indices: np.ndarray | None = None,
    batch_size: int,
    precision: str,
) -> dict[str, Any]:
    """Code length in bits of the residues in `groups` of a store's sequences (all, or `indices`) under the model
    as it stands, each group hidden in its own forward pass; summed over ranks. With every group, every residue
    is coded exactly once."""
    chosen = np.arange(store.n_sequences, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    order = chosen[np.argsort(store.lengths[chosen], kind="mergesort")]
    bsz = max(8, int(batch_size))
    batches = [order[start : start + bsz] for start in range(0, order.size, bsz)][ctx.rank :: ctx.world_size]
    device = next(model.parameters()).device
    ac_ctx = _eval_autocast_ctx(device, precision)
    was_training = model.training
    model.eval()
    local = np.zeros(2, dtype=np.float64)
    try:
        for batch_indices in batches:
            tokens, lengths = store.collate_indices(batch_indices, device=device, pad_to_multiple=8)
            group_ids = torch.from_numpy(mask_group_ids(store.lengths[batch_indices], batch_indices, tokens.shape[1])).to(device)
            for group in groups:
                batch = _group_mask_batch(tokens, lengths, group_ids, group)
                with ac_ctx:
                    logits = model(batch.input_ids, batch.attention_mask, right_padded=True)
                nats = F.cross_entropy(logits[batch.loss_mask].double(), tokens[batch.loss_mask], reduction="sum")
                local += (float(nats.item()) / LN2, float(batch.loss_mask.sum().item()))
    finally:
        if was_training:
            model.train()
    bits, residues = all_reduce_sum_f64(local, device=device, is_distributed=ctx.is_distributed).tolist()
    return {"bits": float(bits), "residues": int(round(residues)), "bits_per_residue": float(bits) / float(residues)}


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PrequentialRun:
    """One run of the suite. `run_spec` gives the model, optimizer, batch, seed and readout settings as a
    natural-data run of that size has them; the rest says what is trained on and under which estimator."""

    estimator: str
    corpus: Mapping[str, Any]
    run_spec: ProspectiveRunSpec
    # Residues of the corpus's stream to train on, from its start; None for the whole stream
    prefix_residues: int | None = None
    # Online: 1 for one pass with the objective's random masks, PROBE_MASK_GROUPS for one pass per mask group
    mask_passes: int = 1
    # Block: the constant learning rate as a multiple of the peak rate, and the training in epochs of the prefix
    lr_scale: float = 1.0
    horizon_epochs: int | None = None

    def __post_init__(self) -> None:
        block = self.estimator == ESTIMATOR_BLOCK
        if self.estimator not in (ESTIMATOR_ONLINE, ESTIMATOR_BLOCK):
            raise ValueError(f"Unknown estimator {self.estimator!r}")
        if self.corpus.get("kind") not in (CORPUS_NATURAL, CORPUS_RANDOM_UNIGRAM, CORPUS_PLANTED_FAMILIES):
            raise ValueError(f"Unknown corpus {dict(self.corpus)!r}")
        if self.mask_passes not in ((1,) if block else (1, PROBE_MASK_GROUPS)):
            raise ValueError(f"mask_passes must be 1, or {PROBE_MASK_GROUPS} for an online run, got {self.mask_passes}")
        # A schedule that asks for more than the corpus holds is not a schedule. Refused here rather than left
        # to saturate: coverage would read 1.00, which looks like complete coverage instead of over-subscription.
        if block != (self.horizon_epochs is not None) or (not block and self.lr_scale != 1.0):
            raise ValueError("horizon_epochs and lr_scale belong to block runs and only to them")

    @property
    def run_id(self) -> str:
        return self.run_spec.run_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator,
            "corpus": dict(self.corpus),
            "prefix_residues": self.prefix_residues,
            "mask_passes": int(self.mask_passes),
            "lr_scale": float(self.lr_scale),
            "horizon_epochs": self.horizon_epochs,
            "run_spec": self.run_spec.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrequentialRun:
        return cls(**{**data, "run_spec": ProspectiveRunSpec.from_dict(data["run_spec"])})


def _selection_stores(corpus: ProbeCorpus, train: PackedSequenceStore) -> dict[str, PackedSequenceStore]:
    """The splits of the registered readout for a run on a prefix: the head of the prefix as its train split."""
    return {
        "eval_train": _head(train, PROBE_TRAIN_SAMPLE_SEQUENCES),
        "unseen_homolog": corpus.unseen_homolog,
        "unseen_fold": corpus.unseen_fold,
    }


def _receipt_head(run: PrequentialRun, corpus: ProbeCorpus, train: PackedSequenceStore) -> dict[str, Any]:
    return {
        "schema": PREQUENTIAL_SUITE_RUN_SCHEMA,
        "status": "complete",
        "completed_at_utc": _now_utc(),
        "run_id": run.run_id,
        "experiment": EXPERIMENT_PREQUENTIAL_PROBE,
        "run": run.to_dict(),
        "scale_id": run.run_spec.scale_id,
        "seed": int(run.run_spec.seed),
        "prefix": {
            "residues": int(train.total_tokens),
            "sequences": int(train.n_sequences),
            "stream_residues": int(corpus.stream.total_tokens),
            "reserved_residues": int(corpus.reserved.total_tokens),
        },
        "unigram_entropy_bits": corpus.unigram_entropy_bits,
    }


def execute_online_run(
    run: PrequentialRun,
    out_dir: Path | str,
    *,
    corpus: ProbeCorpus,
    ctx: DistributedContext,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    heartbeat_interval_sec: float = 30.0,
) -> dict[str, Any]:
    """Code a prefix of a corpus's stream online, in one pass or in one pass per disjoint mask group.

    Along the stream the run records the registered readout, and at the end the level of the reserved block on
    every mask group. With several passes a sequence coded in pass `g` was already an input in the earlier
    passes, so the run measures what that exposure saves. At every evaluation it scores the pass's mask group on
    the reserved block, which it never trains on, on the unseen homologs, and on the sequences of the order's last
    eighth while the pass has not reached them: these have been through the earlier passes like the sequences
    being coded, and at the last evaluation before them as long ago. In the first pass they are unseen too, and
    there every group is scored on both samples, which gives the offset between the samples group by group. The
    reserved level minus theirs, less that offset, is the leak.
    """
    spec = run.run_spec
    _require_probe_spec(spec)
    out_root = Path(out_dir).resolve()
    train = stream_prefix(corpus.stream, run.prefix_residues)
    stores = _selection_stores(corpus, train)
    readout_spec = replace(spec, eval_draws=PROBE_SELECTION_EVAL_DRAWS)
    score_kw: dict[str, Any] = {"batch_size": int(spec.batch_size), "precision": spec.precision}
    n_passes = int(run.mask_passes)
    several = n_passes > 1
    # The order every pass codes in, as `_run_online_stream` takes it
    order = _epoch_batches(spec, train, ctx, 1)
    if several and len(order) < 8:
        raise ValueError(f"{run.run_id!r}: disjoint-mask passes need at least 8 steps per pass, got {len(order)}")
    tail_from = len(order) - max(1, len(order) // 8)
    tail = np.concatenate([idx for rank_slices in order[tail_from:] for idx in rank_slices])[: corpus.reserved.n_sequences]

    def evaluation_steps(steps_per_pass: int) -> list[int]:
        if not several:
            return probe_evaluation_steps(steps_per_pass)
        within = {_pass_step(steps_per_pass, f) for f in PROBE_LEAK_PASS_FRACTIONS} | {tail_from, steps_per_pass}
        return [p * steps_per_pass + s for p in range(n_passes) for s in sorted(within)]

    def prepare(tokens: torch.Tensor, lengths: torch.Tensor, indices: np.ndarray, pass_index: int, _gen: torch.Generator) -> PreparedBatch:
        group_ids = torch.from_numpy(mask_group_ids(train.lengths[indices], indices, tokens.shape[1])).to(tokens.device)
        return _group_mask_batch(tokens, lengths, group_ids, pass_index)

    def evaluate(learner: _Learner, st: Mapping[str, Any]) -> dict[str, Any]:
        readout = _registered_run_readout(readout_spec, learner.backbone, stores, tokenizer=None, ctx=ctx)

        def level(store: PackedSequenceStore, indices: np.ndarray | None, group: int) -> float:
            return score_mask_groups(learner.backbone, store, ctx, groups=(group,), indices=indices, **score_kw)["bits_per_residue"]

        record: dict[str, Any] = {
            "pass": int(st["pass"]),
            "step_in_pass": int(st["step_in_pass"]),
            "n_draws": PROBE_SELECTION_EVAL_DRAWS,
            **{key: float(readout[key]) for key in PROBE_EVALUATION_KEYS},
        }
        if several:
            group, unreached = int(st["pass"]), st["step_in_pass"] <= tail_from
            record["reserved_level_bits"] = level(corpus.reserved, None, group)
            record["unseen_homolog_level_bits"] = level(corpus.unseen_homolog, None, group)
            record["not_yet_coded_level_bits"] = level(train, tail, group) if unreached else None
            if group == 0 and st["step_in_pass"] == tail_from:
                record["sample_offset_bits_by_group"] = [
                    level(corpus.reserved, None, g) - level(train, tail, g) for g in ALL_MASK_GROUPS
                ]
            if st["step_in_pass"] == tail_from:
                # Two halves of the reserved block, on the group this pass codes, at the step the leak is taken.
                # No pass trains on either, so their difference carries no training effect at any pass: it is the
                # noise floor of a per-group level difference between two samples of this size, measured in the
                # pass the leak is measured in. The offset the leak subtracts can only be measured in the first
                # pass, where the not-yet-coded sample is still unseen, and is extrapolated to every later pass;
                # this floor is not, so it says how much of a late departure is the instrument.
                half = int(corpus.reserved.n_sequences) // 2
                record["reserved_half_level_bits"] = [
                    level(corpus.reserved, np.arange(0, half), group),
                    level(corpus.reserved, np.arange(half, int(corpus.reserved.n_sequences)), group),
                ]
        if st["final"]:
            record["reserved_block"] = score_mask_groups(learner.backbone, corpus.reserved, ctx, **score_kw)
        return record

    descriptor = json.dumps({"corpus": dict(run.corpus), "prefix_residues": run.prefix_residues}, sort_keys=True)
    parts = _run_online_stream(
        spec,
        out_root,
        ctx,
        train,
        index=(descriptor, hashlib.sha256(descriptor.encode("utf-8")).hexdigest()),
        n_passes=n_passes,
        prepare=prepare if several else _random_mask_batch(spec),
        evaluation_steps=evaluation_steps,
        evaluate=evaluate,
        lease_manager=lease_manager,
        active_lease=active_lease,
        heartbeat_interval_sec=heartbeat_interval_sec,
    )
    if ctx.rank != 0:
        return {"run_id": run.run_id, "status": "complete"}
    stream = {**parts.pop("stream"), "n_passes": n_passes, "steps_per_pass": len(order), "not_yet_coded_from_step_in_pass": tail_from + 1}
    receipt = {**_receipt_head(run, corpus, train), "stream": stream, **parts}
    _publish(probe_receipt_path(out_root, run.run_id), receipt, lease_manager, active_lease)
    return receipt


def block_checkpoint_path(out_dir: Path | str, run_id: str) -> Path:
    return Path(out_dir).resolve() / "checkpoints" / run_id / "ckpt_latest.pt"


def execute_block_rung(
    run: PrequentialRun,
    out_dir: Path | str,
    *,
    corpus: ProbeCorpus,
    ctx: DistributedContext,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    heartbeat_interval_sec: float = 30.0,
    resume: bool = True,
    checkpoint_interval_sec: float = BLOCK_CHECKPOINT_INTERVAL_SEC,
    install_signal_handlers: bool = False,
    stop_after_optimizer_steps: int | None = None,
) -> dict[str, Any]:
    """One rung of the block estimator: train from scratch on a prefix over its horizon, then score sequences it
    has not seen with the weights of the calibrated optimum.

    Training runs epoch after epoch under the training objective, at a constant learning rate after a warm-up,
    with the registered readout taken along the way. The optimum is the evaluation of lowest unseen-homolog loss,
    on a natural corpus among those within the calibration guardrail; `bottomed_out` says whether that loss had
    stopped falling by the end of the horizon. A synthetic corpus has no guardrail: its unseen folds share
    nothing with its families, so a model that has learned the families is overconfident on them and every
    evaluation after learning starts would be rejected. The optimum's weights then code every residue once, under the disjoint mask groups, of the reserved block, of the stream's next
    sequences after the prefix (as many residues as the prefix or the reserved block holds, whichever is fewer:
    the literal next block), of the head of the prefix, of the unseen folds and of the unseen homologs. The head
    of the prefix is also scored with the last weights, which is the reading an estimate from training loss would
    use.

    The model, the optimizer, the trajectory and the selected weights are kept in one rolling checkpoint under
    `checkpoints/<run id>/`, rewritten every `checkpoint_interval_sec` and on SIGTERM or SIGINT when
    `install_signal_handlers` is set; the rung then returns `"status": "preempted"`. The data order and the masks
    are functions of the seed and the step's position, so a resumed rung continues the interrupted one; it resumes
    only under the same run and world size, and its receipt lists the steps it resumed at. The checkpoint is
    removed once the receipt is written. `stop_after_optimizer_steps` stops as a preemption does (resume tests).
    """
    spec = run.run_spec
    _require_probe_spec(spec)
    out_root = Path(out_dir).resolve()
    train = stream_prefix(corpus.stream, run.prefix_residues)
    stores = _selection_stores(corpus, train)
    readout_spec = replace(spec, eval_draws=PROBE_SELECTION_EVAL_DRAWS)
    prov = collect_runtime_provenance(spec)
    learner = _build_learner(spec, train, ctx)
    steps_per_epoch = len(_epoch_batches(spec, train, ctx, 1))
    eval_every = max(steps_per_epoch, PROBE_BLOCK_MIN_EVAL_STEPS)
    patience_steps = max(PROBE_BLOCK_PATIENCE_EVALUATIONS * eval_every, PROBE_BLOCK_MIN_PATIENCE_STEPS)
    horizon = max(PROBE_BLOCK_MIN_HORIZON_STEPS, int(run.horizon_epochs) * steps_per_epoch)
    guardrail = ONLINE_DELTA_CAL_GUARDRAIL if run.corpus["kind"] == CORPUS_NATURAL else None

    ckpt_path = block_checkpoint_path(out_root, run.run_id)
    identity = hashlib.sha256(
        json.dumps({"run": run.to_dict(), "world_size": int(ctx.world_size)}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    tokens_seen, step, elapsed_prev = 0, 0, 0.0
    trajectory: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selected_state: dict[str, torch.Tensor] = {}
    improved_level, improved_step = math.inf, 0
    resumed_at_steps: list[int] = []
    has_ckpt = bool(resume and ckpt_path.is_file())
    if ctx.is_distributed:
        flag = torch.tensor([int(has_ckpt)], dtype=torch.int64, device=ctx.device)
        dist.broadcast(flag, src=0)
        has_ckpt = bool(flag.item())
    if has_ckpt:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck.get("schema") != BLOCK_CHECKPOINT_SCHEMA or ck.get("identity_sha256") != identity:
            raise RuntimeError(f"{ckpt_path} was not written by {run.run_id!r} at world size {ctx.world_size}")
        learner.backbone.load_state_dict(ck["model_state_dict"], strict=True)
        learner.optimizer.load_state_dict(ck["optimizer_state_dict"])
        step, tokens_seen, elapsed_prev = int(ck["global_step"]), int(ck["tokens_seen"]), float(ck["wall_sec"])
        trajectory, selected = list(ck["trajectory"]), ck["selected"]
        selected_state = {name: value.to(ctx.device) for name, value in ck["selected_state"].items()}
        improved_level, improved_step = float(ck["improved_level"]), int(ck["improved_step"])
        resumed_at_steps = [*ck["resumed_at_steps"], step]

    t_start = time.perf_counter()
    last_heartbeat = last_checkpoint = t_start

    def save_checkpoint() -> None:
        if ctx.rank == 0:
            atomic_torch_save(
                ckpt_path,
                {
                    "schema": BLOCK_CHECKPOINT_SCHEMA,
                    "run_id": run.run_id,
                    "identity_sha256": identity,
                    "global_step": step,
                    "tokens_seen": tokens_seen,
                    "wall_sec": elapsed_prev + time.perf_counter() - t_start,
                    "trajectory": trajectory,
                    "selected": selected,
                    "selected_state": {name: value.detach().cpu() for name, value in selected_state.items()},
                    "improved_level": improved_level,
                    "improved_step": improved_step,
                    "resumed_at_steps": resumed_at_steps,
                    "model_state_dict": {name: value.detach().cpu() for name, value in learner.backbone.state_dict().items()},
                    "optimizer_state_dict": learner.optimizer.state_dict(),
                },
            )
        if ctx.is_distributed:
            dist.barrier()

    preempt_requested = False

    def on_signal(_signum: int, _frame: Any) -> None:
        nonlocal preempt_requested
        preempt_requested = True

    previous_handlers = (
        {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)} if install_signal_handlers else {}
    )
    steps_this_call = 0
    try:
        for st in _train_steps(
            spec,
            learner,
            train,
            ctx,
            passes=(_epoch_batches(spec, train, ctx, epoch) for epoch in itertools.count(1)),
            prepare=_random_mask_batch(spec),
            warmup_steps=PROBE_BLOCK_WARMUP_STEPS,
            lr_scale=run.lr_scale,
            start_step=step,
        ):
            step = int(st["global_step"])
            steps_this_call += 1
            tokens_seen += st["step_tokens"]
            if step % eval_every == 0 or step >= horizon or (8 <= step < eval_every and step & (step - 1) == 0):
                readout = _registered_run_readout(readout_spec, learner.backbone, stores, tokenizer=None, ctx=ctx)
                # Rank 0's reading decides for every rank, so the ranks select and stop together
                decisive = torch.tensor([float(readout["L_H"]), float(readout["Delta_cal"])], dtype=torch.float64, device=ctx.device)
                if ctx.is_distributed:
                    dist.broadcast(decisive, src=0)
                l_h, delta_cal = (float(v) for v in decisive.tolist())
                point = {
                    "global_step": step,
                    "epochs": tokens_seen / float(train.total_tokens),
                    **{key: float(readout[key]) for key in PROBE_EVALUATION_KEYS},
                }
                trajectory.append(point)
                if (guardrail is None or delta_cal <= guardrail) and (selected is None or l_h < float(selected["L_H"])):
                    selected = {**point, "L_H": l_h, "Delta_cal": delta_cal}
                    selected_state = {name: value.detach().clone() for name, value in learner.backbone.state_dict().items()}
                    if l_h < improved_level - PROBE_BLOCK_MIN_IMPROVEMENT:
                        improved_level, improved_step = l_h, step
                if ctx.rank == 0:
                    _heartbeat(lease_manager, active_lease)
                    last_heartbeat = time.perf_counter()
                if step >= horizon:
                    break
            elif ctx.rank == 0 and time.perf_counter() - last_heartbeat >= float(heartbeat_interval_sec):
                _heartbeat(lease_manager, active_lease)
                last_heartbeat = time.perf_counter()
            # Every rank takes the same decision: checkpoint when the interval has passed on any rank, stop on a signal
            due = time.perf_counter() - last_checkpoint >= float(checkpoint_interval_sec)
            stop = preempt_requested or (stop_after_optimizer_steps is not None and steps_this_call >= int(stop_after_optimizer_steps))
            if ctx.is_distributed:
                flags = torch.tensor([int(due), int(stop)], dtype=torch.int64, device=ctx.device)
                dist.all_reduce(flags, op=dist.ReduceOp.MAX)
                due, stop = (bool(v) for v in flags.tolist())
            if due or stop:
                save_checkpoint()
                last_checkpoint = time.perf_counter()
            if stop:
                if ctx.rank == 0:
                    _heartbeat(lease_manager, active_lease)
                return {"run_id": run.run_id, "status": "preempted", "exit_code": PREEMPT_EXIT_CODE, "global_step": step}
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    if selected is None:
        raise RuntimeError(f"No evaluation of {run.run_id!r} is within the calibration guardrail {guardrail}")

    score_kw: dict[str, Any] = {"batch_size": int(spec.batch_size), "precision": spec.precision}
    last_train = score_mask_groups(learner.backbone, stores["eval_train"], ctx, **score_kw)
    learner.backbone.load_state_dict(selected_state)
    scores: dict[str, Any] = {
        "reserved": score_mask_groups(learner.backbone, corpus.reserved, ctx, **score_kw),
        "train_sample": score_mask_groups(learner.backbone, stores["eval_train"], ctx, **score_kw),
        "unseen_fold": score_mask_groups(learner.backbone, corpus.unseen_fold, ctx, **score_kw),
        "unseen_homolog": score_mask_groups(learner.backbone, corpus.unseen_homolog, ctx, **score_kw),
        "next_block": None,
    }
    if train.n_sequences < corpus.stream.n_sequences:
        start = int(corpus.stream.offsets[train.n_sequences])
        wanted = min(int(train.total_tokens), int(corpus.reserved.total_tokens))
        end = max(train.n_sequences + 1, int(np.searchsorted(corpus.stream.offsets, start + wanted, side="right")) - 1)
        scores["next_block"] = score_mask_groups(
            learner.backbone, corpus.stream, ctx, indices=np.arange(train.n_sequences, end, dtype=np.int64), **score_kw
        )
    if ctx.rank != 0:
        return {"run_id": run.run_id, "status": "complete"}
    receipt: dict[str, Any] = {
        **_receipt_head(run, corpus, train),
        "horizon": {
            "horizon_steps": horizon,
            "steps_per_epoch": steps_per_epoch,
            "evaluation_every_steps": eval_every,
            "patience_steps": patience_steps,
            "steps_trained": step,
            "epochs_trained": tokens_seen / float(train.total_tokens),
            "last_improvement_step": improved_step,
            "bottomed_out": bool(step - improved_step >= patience_steps),
        },
        "selected": selected,
        "calibration_guardrail_bits": guardrail,
        "scores_at_selected": scores,
        "train_sample_bits_per_residue_at_last_step": last_train["bits_per_residue"],
        "trajectory": trajectory,
        "learner": _learner_record(
            spec,
            learner,
            ctx,
            lr_schedule="linear warm-up over warmup_steps, then constant at lr_scale times the peak rate",
            warmup_steps=PROBE_BLOCK_WARMUP_STEPS,
            lr_scale=float(run.lr_scale),
        ),
        "parameter_counts": learner.parameter_counts,
        "architecture_meta": learner.architecture_meta,
        "provenance": prov,
        "resumed_at_steps": resumed_at_steps,
        "wall_sec": round(elapsed_prev + time.perf_counter() - t_start, 3),
    }
    _publish(probe_receipt_path(out_root, run.run_id), receipt, lease_manager, active_lease)
    ckpt_path.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        ckpt_path.parent.rmdir()
    return receipt


def run_prequential_suite_worker(
    queue_json: Path | str,
    out_dir: Path | str,
    *,
    bundle_dir: Path | str | None = None,
    max_runs: int | None = None,
    device: torch.device | str | None = None,
    heartbeat_interval_sec: float = 30.0,
) -> dict[str, Any]:
    """Claim and execute the pending runs of a suite queue (`build_prequential_suite_queue`). The bundle is needed
    for natural corpora and for a random pool modelled on one. A block rung resumes from its checkpoint and, on
    SIGTERM or SIGINT, checkpoints and ends the pass with `"status": "preempted"`; an online run keeps no
    checkpoint and restarts from its first step."""
    queue, ctx = _queue_and_context(queue_json, PREQUENTIAL_SUITE_QUEUE_SCHEMA, device)
    out_root = Path(out_dir).resolve()
    bundle = ProspectiveNaturalBundle(bundle_dir) if bundle_dir is not None else None
    loaded: dict[str, ProbeCorpus] = {}

    def corpus_of(run: PrequentialRun) -> ProbeCorpus:
        key = json.dumps(dict(run.corpus), sort_keys=True)
        if key not in loaded:  # consecutive runs share a corpus; only the latest is kept
            loaded.clear()
            loaded[key] = load_probe_corpus(run.corpus, bundle)
        return loaded[key]

    def task(run: PrequentialRun) -> Callable[[SharedLeaseManager | None, ActiveLease | None], Any]:
        block = run.estimator == ESTIMATOR_BLOCK
        execute = partial(execute_block_rung, install_signal_handlers=True) if block else execute_online_run
        return lambda lease_mgr, lease: execute(
            run,
            out_root,
            corpus=corpus_of(run),
            ctx=ctx,
            lease_manager=lease_mgr,
            active_lease=lease,
            heartbeat_interval_sec=heartbeat_interval_sec,
        )

    runs = [PrequentialRun.from_dict(item) for item in queue["runs"]]
    return _work_through([(run.run_id, task(run)) for run in runs], out_root, ctx, max_runs)


# --------------------------------------------------------------------------- #
# Queues
# --------------------------------------------------------------------------- #


def _natural_corpus(m_superfamilies: int) -> dict[str, Any]:
    return {"kind": CORPUS_NATURAL, "m_superfamilies": int(m_superfamilies), "reserved_residues": PROBE_RESERVED_RESIDUES, "seed": PROBE_CORPUS_SEED}


def _corpus_m(corpus: Mapping[str, Any]) -> int:
    """Superfamilies of a corpus; of the corpus it is modelled on for a random pool."""
    return int((corpus["like"] if corpus["kind"] == CORPUS_RANDOM_UNIGRAM else corpus)["m_superfamilies"])


def _corpus_tag(corpus: Mapping[str, Any]) -> str:
    if corpus["kind"] == CORPUS_RANDOM_UNIGRAM:
        return f"random_like_{_corpus_tag(corpus['like'])}"
    tag = f"{'m' if corpus['kind'] == CORPUS_NATURAL else 'planted_m'}{_corpus_m(corpus)}"
    return f"{tag}_{PLANTED_ORDER_FAMILY_BALANCED}" if corpus.get("stream_order") == PLANTED_ORDER_FAMILY_BALANCED else tag


def _suite_run(
    design: Mapping[str, Any],
    estimator: str,
    corpus: Mapping[str, Any],
    scale: str,
    *,
    prefix_residues: int | None,
    mask_passes: int = 1,
    batch_size: int | None = None,
    lr_scale: float = 1.0,
    horizon_epochs: int | None = None,
    seed_index: int = 0,
) -> PrequentialRun:
    """A suite run with the demand design's training settings of `scale` and its seed of rank `seed_index`. The
    run id names the estimator, the corpus, the prefix, the size and every departure from the default learner."""
    fields = {
        **_cell_training_fields(design, scale),
        "epochs": 1,
        "target_realized_tokens": int(design["global"]["target_d_tokens"]),
        "lr_schedule": PROBE_LR_SCHEDULE,
    }
    if batch_size is not None:
        fields["batch_size"] = int(batch_size)
    seed = sorted(int(seed) for seed in design["seeds_by_tier"][scale])[seed_index]
    parts = [
        "prequential",
        estimator if mask_passes == 1 else f"{estimator}_{mask_passes}pass",
        _corpus_tag(corpus),
        "all" if prefix_residues is None else f"n{int(prefix_residues)}",
        scale,
        *([f"batch{int(batch_size)}"] if batch_size is not None else []),
        *([f"lr{lr_scale:g}".replace(".", "p")] if lr_scale != 1.0 else []),
        *([f"horizon{int(horizon_epochs)}"] if horizon_epochs not in (None, PROBE_BLOCK_HORIZON_EPOCHS) else []),
        f"seed{seed}",
    ]
    return PrequentialRun(
        estimator=estimator,
        corpus=dict(corpus),
        prefix_residues=prefix_residues,
        mask_passes=mask_passes,
        lr_scale=lr_scale,
        horizon_epochs=horizon_epochs,
        run_spec=ProspectiveRunSpec(
            run_id="_".join(parts),
            experiment=EXPERIMENT_PREQUENTIAL_PROBE,
            phase=PHASE_MEASUREMENT,
            m_superfamilies=_corpus_m(corpus),
            seed=seed,
            **fields,
        ),
    )


def build_prequential_suite_queue(
    queue_json: Path | str,
    *,
    stage: str,
    frozen_demand_json: Path | str | None = None,
    m_tiers: Sequence[int] | None = None,
    large_size_m_tiers: Sequence[int] = (PROBE_PILOT_M,),
    horizon_epochs: int = PROBE_BLOCK_HORIZON_EPOCHS,
    n_seeds: int = 1,
) -> dict[str, Any]:
    """Queue one stage of the suite, with the demand design's training settings and seeds (the committed demand
    predictions are read, not modified).

    `controls` and `cpu_controls` (`PROBE_CONTROL_SCALES`), with the stage's first model size unless said:
    - a random pool: the block ladder over a long horizon, the single pass and the disjoint-mask passes;
    - planted families at three family counts: the block ladder, the single pass, the disjoint-mask passes;
    - learners compared on one corpus, the first residues of the pilot tier or the middle planted corpus: the
      block ladder with both model sizes and at the learning rates of `PROBE_CONTROL_LR_SCALES`, the single pass
      at the batch sizes of `PROBE_CONTROL_BATCHES`, and the disjoint-mask passes at two batch sizes.
    `application`: the block ladder on the M tiers of the demand design (all, or `m_tiers`) up to the whole
    stream, with the model sizes of `PROBE_LADDER_SIZES` per rung and `PROBE_LARGE_SIZE` added on the top two
    rungs of `large_size_m_tiers`, then the disjoint-mask passes over every whole stream. The pilot tier comes
    first; its lower rungs are the natural control's, so a shared output directory runs them once.

    The block ladders of the default learner run at the design's first `n_seeds` seeds, the replicates after
    everything else; every other run uses the first seed. Rungs whose horizon proved too short are queued again
    with a larger `horizon_epochs`, under their own run ids.
    """
    demand_path = Path(frozen_demand_json) if frozen_demand_json is not None else CODE_ROOT / FROZEN_DEMAND_REL_PATH
    demand = _require_schema(json.loads(demand_path.read_text(encoding="utf-8")), demand_path, FROZEN_DEMAND_PREDICTION_SCHEMA)
    design = demand["blind_design"]
    available = min(len(seeds) for seeds in design["seeds_by_tier"].values())
    if not 1 <= int(n_seeds) <= available:
        raise ValueError(f"n_seeds must be between 1 and the design's {available} seeds, got {n_seeds}")
    first: dict[str, PrequentialRun] = {}
    replicates: dict[str, PrequentialRun] = {}
    world_size = int(design["canonical_world_size"])

    def add(run: PrequentialRun, replicate: bool = False) -> None:
        # A control that is also part of another control is queued once
        if (replicates if replicate else first).setdefault(run.run_id, run).to_dict() != run.to_dict():
            raise RuntimeError(f"Two different suite runs share the id {run.run_id!r}")

    def ladder(
        corpus: Mapping[str, Any],
        top: int,
        sizes: Callable[[int], Sequence[str]],
        *,
        top_is_stream: bool,
        smallest: int = PROBE_LADDER_MIN_RESIDUES,
        every_seed: bool = False,
        **learner: Any,
    ) -> None:
        rungs = probe_ladder(top, smallest)
        for seed_index in range(int(n_seeds) if every_seed else 1):
            for n_res in rungs:
                prefix = None if top_is_stream and n_res == rungs[-1] else n_res
                for scale in sizes(n_res):
                    fields = {"horizon_epochs": int(horizon_epochs), **learner, "seed_index": seed_index}
                    add(_suite_run(design, ESTIMATOR_BLOCK, corpus, scale, prefix_residues=prefix, **fields), replicate=seed_index > 0)

    def online(corpus: Mapping[str, Any], scale: str, prefix: int | None, **kw: Any) -> None:
        add(_suite_run(design, ESTIMATOR_ONLINE, corpus, scale, prefix_residues=prefix, **kw))

    if m_tiers is not None and stage != "application":
        raise ValueError("m_tiers selects tiers of the application; the control stages have fixed corpora")
    if stage in PROBE_CONTROL_SCALES:
        preset = PROBE_CONTROL_SCALES[stage]
        world_size = int(preset["world_size"] or world_size)
        small, second = preset["sizes"]
        block: dict[str, Any] = {"smallest": preset["ladder_min_residues"], "batch_size": preset["batch_size"]}
        planted = [
            {"kind": CORPUS_PLANTED_FAMILIES, "m_superfamilies": m_syn, **preset["planted"], "concentration": PROBE_PLANTED_CONCENTRATION, "seed": PROBE_CORPUS_SEED}
            for m_syn in preset["planted_m"]
        ]
        residues = {c["m_superfamilies"]: c["m_superfamilies"] * c["sequences_per_family"] * c["length"] for c in planted}
        middle = planted[len(planted) // 2]
        # The corpus the learners are compared on, the residues of it they see, and whether that is all of it
        subject, subject_top, whole = (
            (_natural_corpus(PROBE_PILOT_M), preset["pool_residues"], False)
            if preset["natural_control"]
            else (middle, residues[middle["m_superfamilies"]], True)
        )
        pool = {
            "kind": CORPUS_RANDOM_UNIGRAM,
            "like": _natural_corpus(COMMON_CORE_M) if preset["natural_control"] else middle,
            "stream_residues": preset["pool_residues"],
            "reserved_residues": preset["pool_reserved_residues"],
            "held_out_sequences": preset["planted"]["held_out_sequences"],
            "seed": PROBE_CORPUS_SEED,
        }
        overtrained = {**block, "horizon_epochs": PROBE_CONTROL_OVERTRAINED_EPOCHS}
        ladder(pool, preset["pool_residues"], lambda _n: (small,), top_is_stream=False, every_seed=True, **overtrained)
        for passes in (1, PROBE_MASK_GROUPS):
            online(pool, small, preset["pool_residues"], mask_passes=passes, batch_size=preset["online_batch"])
        for corpus in planted:
            ladder(corpus, residues[corpus["m_superfamilies"]], lambda _n: (small,), top_is_stream=True, every_seed=True, **block)
            for passes in (1, PROBE_MASK_GROUPS):
                online(corpus, small, None, mask_passes=passes, batch_size=preset["online_batch"])
        subject_prefix = None if whole else subject_top
        ladder(subject, subject_top, lambda _n: (small,), top_is_stream=whole, every_seed=True, **block)
        ladder(subject, subject_top, lambda _n: (second,), top_is_stream=whole, **block)
        for lr_scale in PROBE_CONTROL_LR_SCALES:
            ladder(subject, subject_top, lambda _n: (small,), top_is_stream=whole, lr_scale=lr_scale, **block)
        for batch in PROBE_CONTROL_BATCHES:
            online(subject, small, subject_prefix, batch_size=batch)
        for batch in (PROBE_CONTROL_BATCHES[0], preset["online_batch"]):
            online(subject, small, subject_prefix, mask_passes=PROBE_MASK_GROUPS, batch_size=batch)
    elif stage == "application":
        design_m = sorted({int(m) for m in (*demand["calibration_m_tiers"], *design["m_tiers"])}, key=lambda m: (m != PROBE_PILOT_M, m))
        chosen = design_m if m_tiers is None else [m for m in design_m if m in {int(m) for m in m_tiers}]
        if m_tiers is not None and len(chosen) != len({int(m) for m in m_tiers}):
            raise ValueError(f"m_tiers {sorted(int(m) for m in m_tiers)} are not all tiers of the design {sorted(design_m)}")
        stream_residues = int(design["global"]["target_d_tokens"]) - PROBE_RESERVED_RESIDUES
        top_two = set(probe_ladder(stream_residues)[-2:])
        for m_val in chosen:
            corpus = _natural_corpus(m_val)
            ladder(corpus, stream_residues, lambda n: next(sizes for limit, sizes in PROBE_LADDER_SIZES if n <= limit), top_is_stream=True, every_seed=True)
            if m_val in {int(m) for m in large_size_m_tiers}:
                ladder(corpus, stream_residues, lambda n: (PROBE_LARGE_SIZE,) if n in top_two else (), top_is_stream=True)
        for m_val in chosen:
            online(_natural_corpus(m_val), PROBE_STREAM_SIZE, None, mask_passes=PROBE_MASK_GROUPS)
    else:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {[*PROBE_CONTROL_SCALES, 'application']}")
    runs = [*first.values(), *replicates.values()]
    payload = {
        "schema": PREQUENTIAL_SUITE_QUEUE_SCHEMA,
        "experiment": EXPERIMENT_PREQUENTIAL_PROBE,
        "stage": stage,
        "created_at_utc": _now_utc(),
        "world_size": world_size,
        "n_runs": len(runs),
        "runs": [run.to_dict() for run in runs],
    }
    write_json_with_sha256(Path(queue_json).resolve(), payload)
    return payload


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #

PREQUENTIAL_SUITE_ANALYSIS_SCHEMA: str = "infosd_prequential_estimator_suite_analysis"
SUITE_ESTIMATORS: dict[str, str] = {
    "online": (
        "one pass with the objective's random masks: code length of the hidden residues, each scored before the "
        "update that learns from it, above the level at the end of the pass"
    ),
    "online_disjoint_mask_passes": (
        f"{PROBE_MASK_GROUPS} passes in one order, pass g hiding mask group g, so every residue is coded once; from "
        "the second pass on a coded sequence has already been an input, which the leak measures"
    ),
    "block": (
        "prefixes of ratio 2, each trained from scratch to its calibrated optimum and scored on a reserved block "
        "no rung trains on; `estimate_block_prequential_demand` integrates the level above the one reached"
    ),
}
SUITE_MEASUREMENT_NOTE: str = (
    "`K_reuse_bits` integrates the level above the one reached with the level taken as linear in ln n between "
    "rungs, which is what a learner retrained after every residue would pay; `K_reuse_bits_left_sum` charges each "
    "block at the level of its start, the code a decoder can run, and reads about 1.4 times as much while the level "
    "falls like ln n. A spread is the standard deviation of the whole estimate over the seeds of a ladder; with one "
    "seed there is no interval, and the top rung's level multiplies the whole stream. A rung that had not bottomed "
    "out at its horizon has too high a level. At fixed D the data per superfamily falls as 1/M, so K_hat(M) at the "
    "whole stream mixes the number of superfamilies with how far each one's learning got; "
    "`at_fixed_residues_per_superfamily` holds the latter fixed."
)
# The estimates of a ladder row that are compared across seeds, learners and M
BLOCK_QUANTITIES: tuple[str, ...] = ("K_reuse_bits", "K_reuse_bits_left_sum", "K_shared_bits", "K_family_bits")


def _variant(run: Mapping[str, Any]) -> str:
    """The learner of a block run beyond its corpus and prefix: size and every departure from the default."""
    parts = [str(run["run_spec"]["scale_id"])]
    if float(run["lr_scale"]) != 1.0:
        parts.append(f"lr x{float(run['lr_scale']):g}")
    if int(run["horizon_epochs"]) != PROBE_BLOCK_HORIZON_EPOCHS:
        parts.append(f"horizon {int(run['horizon_epochs'])}")
    return ", ".join(parts)


def _block_ladder(rungs: Sequence[Mapping[str, Any]], h_ref: float) -> list[dict[str, Any]]:
    """The block estimate at every rung of a ladder (one receipt per rung, ascending): the reusable part from the
    reserved block, the fold-transferable part from the unseen folds and their difference, each with the level
    interpolated in ln n between rungs; the reusable part as a left sum, and that sum with every block charged at
    the level of the stream's literal next sequences; what the selected learner saves on its own prefix, and the
    reading that the last weights' loss on the prefix would give."""
    n = np.asarray([float(r["prefix"]["residues"]) for r in rungs])
    level = {
        key: np.asarray([float(r["scores_at_selected"][key]["bits_per_residue"]) for r in rungs])
        for key in ("reserved", "unseen_fold", "unseen_homolog", "train_sample")
    }
    reuse = prequential_demand.estimate_block_prequential_demand(n, level["reserved"], reference_level=h_ref)["curve"]
    shared = prequential_demand.estimate_block_prequential_demand(n, level["unseen_fold"], reference_level=h_ref)["curve"]
    next_block = np.asarray([float(r["scores_at_selected"]["next_block"]["bits_per_residue"]) for r in rungs[:-1]])
    literal_minus_reserved = np.concatenate([[0.0], np.cumsum(np.diff(n) * (next_block - level["reserved"][:-1]))])
    rows = []
    for j, rec in enumerate(rungs):
        last_train = float(rec["train_sample_bits_per_residue_at_last_step"])
        rows.append({
            "run_id": rec["run_id"],
            "learner": _variant(rec["run"]),
            "seed": _seed_of(rec),
            "prefix_residues": int(n[j]),
            "prefix_sequences": int(rec["prefix"]["sequences"]),
            "selected_step": int(rec["selected"]["global_step"]),
            "selected_epochs": float(rec["selected"]["epochs"]),
            "epochs_trained": float(rec["horizon"]["epochs_trained"]),
            "bottomed_out": bool(rec["horizon"]["bottomed_out"]),
            "selected_L_H": float(rec["selected"]["L_H"]),
            "selected_Delta_cal": float(rec["selected"]["Delta_cal"]),
            "level_bits_per_residue": {
                **{key: float(values[j]) for key, values in level.items()},
                "next_block": float(next_block[j]) if j < next_block.size else None,
                "train_sample_at_last_step": last_train,
            },
            "K_reuse_bits": reuse[j]["K_hat_bits_log_interpolated"],
            "K_reuse_bits_per_residue": reuse[j]["K_hat_bits_log_interpolated"] / n[j],
            "K_reuse_bits_left_sum": reuse[j]["K_hat_bits"],
            "K_reuse_bits_next_block_code": reuse[j]["K_hat_bits"] + float(literal_minus_reserved[j]),
            "K_shared_bits": shared[j]["K_hat_bits_log_interpolated"],
            "K_family_bits": reuse[j]["K_hat_bits_log_interpolated"] - shared[j]["K_hat_bits_log_interpolated"],
            "K_individual_bits": float(n[j] * (level["reserved"][j] - level["train_sample"][j])),
            "training_loss_reading_bits": float(n[j] * (h_ref - last_train)),
        })
    return rows


def _seed_of(rec: Mapping[str, Any]) -> int:
    return int(rec["run"]["run_spec"]["seed"])


def _best_rungs(block: Sequence[Mapping[str, Any]], learners: set[str] | None = None) -> list[Mapping[str, Any]]:
    """Per prefix, the run of lowest selected unseen-homolog loss among the given learners (all by default): the
    best calibrated learner of every rung, ascending."""
    best: dict[int, Mapping[str, Any]] = {}
    for rec in block:
        size = int(rec["prefix"]["residues"])
        if (learners is None or _variant(rec["run"]) in learners) and (
            size not in best or float(rec["selected"]["L_H"]) < float(best[size]["selected"]["L_H"])
        ):
            best[size] = rec
    return [best[size] for size in sorted(best)]


def _ladder_group(block: Sequence[Mapping[str, Any]], h_ref: float, learners: set[str], smallest: int | None) -> dict[str, Any] | None:
    """The ladder of the best calibrated of `learners` per rung, for every seed that has one from the smallest
    rung; across those seeds, the mean and standard deviation of the estimate at every rung up to which their
    ladders have the same prefixes (None with one seed). None when no seed has a ladder."""
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for seed in sorted({_seed_of(r) for r in block}):
        rungs = _best_rungs([r for r in block if _seed_of(r) == seed], learners)
        if len(rungs) >= 2 and int(rungs[0]["prefix"]["residues"]) == smallest:
            by_seed[seed] = _block_ladder(rungs, h_ref)
    if not by_seed:
        return None
    across = None
    if len(by_seed) >= 2:
        across = []
        for rows in zip(*by_seed.values()):
            if len({row["prefix_residues"] for row in rows}) != 1:
                break
            values = {name: np.asarray([row[name] for row in rows]) for name in BLOCK_QUANTITIES}
            values["reserved_level_bits_per_residue"] = np.asarray([row["level_bits_per_residue"]["reserved"] for row in rows])
            across.append({
                "prefix_residues": rows[0]["prefix_residues"],
                "n_seeds": len(rows),
                **{name: {"mean": float(v.mean()), "sd": float(v.std(ddof=1))} for name, v in values.items()},
            })
    return {"seeds": sorted(by_seed), "by_seed": {str(seed): rows for seed, rows in by_seed.items()}, "across_seeds": across}


def _first_ladder(group: Mapping[str, Any]) -> list[dict[str, Any]]:
    return group["by_seed"][str(group["seeds"][0])]


def _estimate(group: Mapping[str, Any], prefix_residues: int, name: str = "K_reuse_bits") -> tuple[float, float | None, int]:
    """A quantity of a ladder group at a rung: its mean over the seeds, their standard deviation and their number
    where the seeds' ladders agree up to that rung, else the first seed's value alone."""
    across = next((row for row in group["across_seeds"] or [] if row["prefix_residues"] == prefix_residues), None)
    if across is not None:
        return across[name]["mean"], across[name]["sd"], across["n_seeds"]
    return float(next(row[name] for row in _first_ladder(group) if row["prefix_residues"] == prefix_residues)), None, 1


def _with_spread(mean: float, sd: float | None, n_seeds: int) -> str:
    return f"{mean:.4g}" + ("" if sd is None else f" ± {sd:.2g} over {n_seeds} seeds")


def _leak_noise_floor(rec: Mapping[str, Any], leak: np.ndarray) -> dict[str, Any]:
    """Per-pass noise floor of the leak, from two halves of the reserved block scored on the group of the pass.

    Neither half is ever trained on, so their difference is free of the training effect the leak is trying to
    see, and it is measured in the same pass rather than extrapolated from the first. A leak smaller than the
    floor of its own pass is not a measurement of anything. Receipts written before the floor existed are read
    without it rather than refused, so the runs that diagnosed the schedule stay readable.
    """
    halves = {
        int(e["pass"]): e["reserved_half_level_bits"]
        for e in rec["evaluations"]
        if e.get("reserved_half_level_bits") is not None
    }
    if len(halves) < len(leak):
        return {
            "noise_floor_bits_per_residue_by_pass": None,
            "noise_floor_unavailable_because": (
                f"the receipt carries a reserved-half level for {len(halves)} of {len(leak)} passes; it was "
                "written before the floor was recorded, so the leak has no same-pass reference here"
            ),
            "leak_clears_its_own_pass_floor": None,
        }
    floor = [abs(float(halves[i][0]) - float(halves[i][1])) for i in range(len(leak))]
    return {
        "noise_floor_bits_per_residue_by_pass": floor,
        "noise_floor_definition": (
            "absolute difference between two halves of the reserved block on the group the pass codes, at the "
            "step the leak is taken; no pass trains on either half"
        ),
        "leak_clears_its_own_pass_floor": [bool(abs(float(v)) > f) for v, f in zip(leak, floor)],
    }


def _online_reading(rec: Mapping[str, Any], step_log_dir: Path) -> dict[str, Any]:
    """`K_hat` of one online run per coded residue: above its own level over the last sixteenth of a pass (the
    flagship's `estimate_prequential_demand`), above the reserved block's level at the end, and, for disjoint-mask
    passes, the latter with every pass's code raised by its leak."""
    run_id, stream = str(rec["run_id"]), rec["stream"]
    n_steps, steps_per_pass, n_passes = int(stream["n_steps"]), int(stream["steps_per_pass"]), int(stream["n_passes"])
    if sha256_file(step_log_dir / str(rec["step_log"]["file"])) != rec["step_log"]["sha256"]:
        raise RuntimeError(f"The step log of {run_id!r} is not the one its receipt records")
    log = prequential_demand.read_step_log(step_log_dir, run_id)
    if log.n_steps != n_steps:
        raise RuntimeError(f"The step log of {run_id!r} holds {log.n_steps} steps, its receipt {n_steps}")
    window = max(1, steps_per_pass // 16)
    end = prequential_demand.estimate_prequential_demand(
        log, rec["evaluations"], first_pass_steps=n_steps, window_steps=(window,), reference_window_steps=window, grid_every_steps=n_steps
    )["curve"][-1]
    coded = float(end["seq_doc_coded_tokens_cum"])
    final = rec["evaluations"][-1]
    reserved_level = float(final["reserved_block"]["bits_per_residue"])
    passes = log.steps["sampler_epoch"].astype(np.int64)
    coded_by_pass = np.bincount(passes, weights=log.steps["seq_doc_coded_tokens"].astype(np.float64), minlength=n_passes)
    bits_by_pass = np.bincount(passes, weights=log.steps["seq_doc_code_bits"].astype(np.float64), minlength=n_passes)
    out: dict[str, Any] = {
        "run_id": run_id,
        "scale_id": str(rec["scale_id"]),
        "n_passes": n_passes,
        "global_batch_sequences": int(rec["learner"]["global_batch_sequences"]),
        "seed": int(rec["seed"]),
        "steps_per_pass": steps_per_pass,
        "prefix_residues": int(rec["prefix"]["residues"]),
        "prefix_sequences": int(rec["prefix"]["sequences"]),
        "coded_residues": int(coded),
        # Per-residue figures here are per *coded* residue, and this is the share of the prefix that is.
        # A full set of disjoint-mask passes partitions the stream, so it reads one; a single masked pass codes
        # only the objective's masked fraction, so it reads about that. Multiplying a per-residue figure by
        # `prefix_residues` charges the uncoded remainder at the coded rate, which is not measured.
        "coded_residue_coverage_of_prefix": (
            float(coded) / float(rec["prefix"]["residues"]) if int(rec["prefix"]["residues"]) else None
        ),
        "uncoded_residue_share_of_prefix": (
            1.0 - float(coded) / float(rec["prefix"]["residues"]) if int(rec["prefix"]["residues"]) else None
        ),
        "mean_bits_per_coded_residue": float(end["mean_bits_per_coded_token"]),
        "mean_bits_per_coded_residue_by_pass": [float(b / c) for b, c in zip(bits_by_pass, coded_by_pass)],
        "level_window_steps": window,
        "online_level_bits": float(end["online_level_bits_per_coded_token"][str(window)]),
        "reserved_level_bits": reserved_level,
        "K_hat_bits_per_coded_residue": {
            "above_online_level": float(end["K_hat_bits"][str(window)]) / coded,
            "above_reserved_level": float(end["mean_bits_per_coded_token"]) - reserved_level,
        },
        "delta_h_individual_along_stream": [
            {"pass": int(e["pass"]), "step_in_pass": int(e["step_in_pass"]), "delta_h_individual": float(e["delta_h_individual"])}
            for e in rec["evaluations"]
        ],
    }
    if n_passes > 1:
        # Reserved minus not-yet-coded level of each pass's mask group, less the offset between the two samples on
        # that group, which the first pass measures while both are unseen
        offset = next(e["sample_offset_bits_by_group"] for e in rec["evaluations"] if "sample_offset_bits_by_group" in e)
        gaps = [
            {
                "pass": int(e["pass"]),
                "step_in_pass": int(e["step_in_pass"]),
                "bits_per_residue": float(e["reserved_level_bits"]) - float(e["not_yet_coded_level_bits"]) - float(offset[int(e["pass"])]),
            }
            for e in rec["evaluations"]
            if e["not_yet_coded_level_bits"] is not None
        ]
        last = max(g["step_in_pass"] for g in gaps)  # the last evaluation before the pass reaches those sequences
        leak = np.asarray([g["bits_per_residue"] for g in gaps if g["step_in_pass"] == last])
        out["leak"] = {
            "definition": (
                "reserved minus not-yet-coded level of the pass's mask group at the last evaluation before the pass "
                "reaches the not-yet-coded sequences, less the same difference on that group in the first pass"
            ),
            "at_step_in_pass": last,
            "bits_per_residue_by_pass": [float(v) for v in leak],
            "along_passes": gaps,
            "sample_offset_bits_by_group": [float(v) for v in offset],
            "sample_offset_measured_in_pass": 0,
            "sample_offset_extrapolated_to_later_passes": True,
            **_leak_noise_floor(rec, leak),
            "unseen_homolog_minus_reserved_level_bits": float(np.mean([
                float(e["unseen_homolog_level_bits"]) - float(e["reserved_level_bits"]) for e in rec["evaluations"]
            ])),
        }
        out["K_hat_bits_per_coded_residue"]["above_reserved_level_leak_corrected"] = (
            float(end["mean_bits_per_coded_token"]) + float((leak * coded_by_pass).sum() / coded) - reserved_level
        )
    return out


def _series_label(run: Mapping[str, Any]) -> str:
    passes = "1 pass" if int(run["n_passes"]) == 1 else f"{int(run['n_passes'])} disjoint-mask passes"
    return f"{ESTIMATOR_ONLINE} {run['scale_id']}, {passes}, batch {int(run['global_batch_sequences'])}, seed {int(run['seed'])}"


def _planted_exact_curve(corpus: Mapping[str, Any], prefix_sequences: Sequence[int]) -> dict[str, Any]:
    """What a learner that is told every sequence's family and predicts with the exact posterior of its profiles
    pays on the planted corpus, at every prefix any estimator coded: the level it then reaches on the reserved
    block, and its exact sequence-by-sequence code, above that level and in full. One walk of the stream in the
    seeded order serves every prefix, so every estimator is read against the same learner at its own prefix."""
    data = load_probe_corpus(corpus, None)
    m_val, length, alpha = int(corpus["m_superfamilies"]), int(corpus["length"]), float(corpus["concentration"])
    stream = data.stream.tokens_flat.reshape(-1, length)
    reserved = data.reserved.tokens_flat.reshape(-1, length)
    positions = np.arange(length)

    def level(counts: np.ndarray) -> float:
        p = (counts + alpha) / (counts.sum(axis=-1, keepdims=True) + VOCAB_AA * alpha)
        return float(-np.log2(p[data.reserved_family[:, None], positions[None, :], reserved]).mean())

    wanted = sorted({int(n) for n in prefix_sequences if int(n) > 0})
    held = int(data.stream.n_sequences)
    if wanted and wanted[-1] > held:
        raise RuntimeError(f"A prefix of {wanted[-1]} sequences was asked of a planted stream that holds {held}")
    counts = np.zeros((m_val, length, VOCAB_AA))
    seen = np.zeros(m_val)
    sequential_bits, rows, done = 0.0, [], 0
    for n_seq in wanted:
        for i in range(done, n_seq):
            fam = int(data.stream_family[i])
            sequential_bits -= float(np.log2((counts[fam, positions, stream[i]] + alpha) / (seen[fam] + VOCAB_AA * alpha)).sum())
            counts[fam, positions, stream[i]] += 1.0
            seen[fam] += 1.0
        done = n_seq
        lvl = level(counts)
        rows.append(
            {
                "prefix_sequences": n_seq,
                "prefix_residues": n_seq * length,
                "sequences_per_family": n_seq / m_val,
                "level_bits_per_residue": lvl,
                "code_bits_sequential": sequential_bits,
                "K_bits_sequential": sequential_bits - n_seq * length * lvl,
                "parameter_count_value_bits": m_val * length * (VOCAB_AA - 1) / 2.0 * math.log2(max(n_seq / m_val, 1.0)),
            }
        )
    return {
        "learner": "posterior predictive of every family's profiles, given the family of every sequence",
        "entropy_floor_bits_per_residue": float(
            -np.log2(data.profiles[data.reserved_family[:, None], positions[None, :], reserved]).mean()
        ),
        "unigram_entropy_bits": float(data.unigram_entropy_bits),
        "residues_per_family_unit": float(m_val * length),
        "rows": rows,
    }


def _slope_pairs(
    points: Sequence[tuple[int, float]], exact: Mapping[int, float], residues_per_family_unit: float
) -> list[dict[str, Any]]:
    """Between each adjacent pair of prefixes one estimator reached, its secant slope in log2 sequences per family
    and the exact code's over the same two prefixes, with the parameters per position each slope implies through
    `(M L (V - 1) / 2) log2 n`. Both slopes span the same two prefixes, so neither is read at a depth it was not
    measured at."""
    rows = []
    for (n_lo, k_lo), (n_hi, k_hi) in zip(points, points[1:]):
        span = math.log2(n_hi) - math.log2(n_lo)
        if span <= 0.0:
            raise RuntimeError(f"A series repeats or reverses the prefix {n_lo} -> {n_hi}, so its slope is undefined")
        own, ref = (k_hi - k_lo) / span, (exact[n_hi] - exact[n_lo]) / span
        rows.append(
            {
                "from_prefix_sequences": n_lo,
                "to_prefix_sequences": n_hi,
                "bits_per_log2_depth": own,
                "exact_bits_per_log2_depth": ref,
                "slope_fraction_of_exact": own / ref if ref != 0.0 else None,
                "implied_parameters_per_position": 2.0 * own / residues_per_family_unit,
                "exact_implied_parameters_per_position": 2.0 * ref / residues_per_family_unit,
            }
        )
    return rows


def _planted_reference(
    corpus: Mapping[str, Any], block_group: Mapping[str, Any] | None, online: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The exact code of a learner told every family, and what every estimator on this corpus returns against it
    at its own prefix: the block ladder's rungs with the block estimate of that learner's own levels, each online
    run as a fraction of the exact code, and, for each series that reached more than one prefix, how its slope in
    log2 depth compares with the exact code's between the same two prefixes.

    An online run's total is taken over the residues it actually coded. The exact code describes the whole prefix,
    while a masked pass codes only the residues it hides, conditioned on the rest; that difference in coverage is
    one named route by which a masked pass falls short of it, and the coverage is reported beside every ratio.
    Dividing it out would charge the uncoded remainder at the coded rate, which is not measured.
    """
    seeds = [int(s) for s in block_group["seeds"]] if block_group is not None else []
    ladders = [block_group["by_seed"][str(seed)] for seed in seeds] if block_group is not None else []
    curve = _planted_exact_curve(
        corpus,
        [row["prefix_sequences"] for ladder in ladders for row in ladder] + [o["prefix_sequences"] for o in online],
    )
    exact = {int(row["prefix_sequences"]): row for row in curve["rows"]}
    k_exact = {n: float(row["K_bits_sequential"]) for n, row in exact.items()}
    unit = float(curve["residues_per_family_unit"])

    rungs: list[dict[str, Any]] = []
    if ladders:
        rungs = [dict(exact[int(row["prefix_sequences"])]) for row in ladders[0]]
        estimate = prequential_demand.estimate_block_prequential_demand(
            [float(r["prefix_residues"]) for r in rungs],
            [r["level_bits_per_residue"] for r in rungs],
            reference_level=curve["unigram_entropy_bits"],
        )["curve"]
        for row, point in zip(rungs, estimate):
            row["K_bits"] = point["K_hat_bits_log_interpolated"]
            row["K_bits_left_sum"] = point["K_hat_bits"]

    runs: list[dict[str, Any]] = []
    for run in sorted(online, key=lambda o: (o["prefix_sequences"], o["n_passes"], o["seed"])):
        row = exact[int(run["prefix_sequences"])]
        ref_bits = float(row["K_bits_sequential"])
        totals = {name: float(k) * float(run["coded_residues"]) for name, k in run["K_hat_bits_per_coded_residue"].items()}
        runs.append(
            {
                "run_id": run["run_id"],
                "label": _series_label(run),
                "prefix_sequences": int(run["prefix_sequences"]),
                "sequences_per_family": row["sequences_per_family"],
                "coded_residues": int(run["coded_residues"]),
                "coded_residue_coverage_of_prefix": run["coded_residue_coverage_of_prefix"],
                "exact_level_bits_per_residue": row["level_bits_per_residue"],
                "exact_K_bits_sequential": ref_bits,
                "K_hat_bits_on_coded_residues": totals,
                "fraction_of_exact_code": (
                    {name: value / ref_bits for name, value in totals.items()} if ref_bits > 0.0 else None
                ),
                "parameter_count_value_bits": row["parameter_count_value_bits"],
            }
        )

    series: list[dict[str, Any]] = []
    for seed, ladder in zip(seeds, ladders):
        points = sorted((int(row["prefix_sequences"]), float(row["K_reuse_bits"])) for row in ladder)
        if len(points) > 1:
            series.append(
                {
                    "estimator": ESTIMATOR_BLOCK,
                    "label": f"{ESTIMATOR_BLOCK} ladder, seed {seed}",
                    "reading": "K_reuse_bits",
                    "slopes": _slope_pairs(points, k_exact, unit),
                }
            )
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for run in online:
        groups.setdefault(
            (int(run["n_passes"]), str(run["scale_id"]), int(run["global_batch_sequences"]), int(run["seed"])), []
        ).append(run)
    for key in sorted(groups):
        members = groups[key]
        points = sorted(
            (int(r["prefix_sequences"]), float(r["K_hat_bits_per_coded_residue"]["above_reserved_level"]) * float(r["coded_residues"]))
            for r in members
        )
        if len(points) > 1:
            series.append(
                {
                    "estimator": ESTIMATOR_ONLINE,
                    "label": _series_label(members[0]),
                    "reading": "above_reserved_level over the residues it coded",
                    "slopes": _slope_pairs(points, k_exact, unit),
                }
            )

    return {
        "learner": curve["learner"],
        "entropy_floor_bits_per_residue": curve["entropy_floor_bits_per_residue"],
        "slope_reference_note": PLANTED_SLOPE_REFERENCE_NOTE,
        "rungs": rungs,
        "online_runs": runs,
        "local_slopes_by_series": series,
    }


def planted_code_lengths(concentration: float, sequences_per_family: int) -> dict[str, float]:
    """Expected code lengths in bits, per position of one planted family, of the learner that is told the family
    and predicts with the posterior of its profile, after `sequences_per_family` sequences: the level it then pays
    per residue, the code of those sequences, that code above the profile's entropy (the information the sequences
    hold about the profile), the code above the level reached (what a prequential estimate returns), and the
    parameter count `(19 / 2) log2 n`. Exact: the count of one residue at a position is beta-binomial."""
    a, n = float(concentration), int(sequences_per_family)
    if a <= 0.0 or n < 1:
        raise ValueError(f"Need a positive concentration and at least one sequence, got {concentration} and {sequences_per_family}")
    counts = np.arange(n + 1, dtype=np.float64)
    rest = (VOCAB_AA - 1) * a
    weight = np.exp(gammaln(n + 1) - gammaln(counts + 1) - gammaln(n - counts + 1) + betaln(counts + a, n - counts + rest) - betaln(a, rest))
    predictive = (counts + a) / (n + VOCAB_AA * a)
    level = float(-VOCAB_AA * np.sum(weight * predictive * np.log2(predictive)))
    code = float((gammaln(n + VOCAB_AA * a) - gammaln(VOCAB_AA * a) - VOCAB_AA * np.sum(weight * (gammaln(counts + a) - gammaln(a)))) / LN2)
    floor = float((digamma(VOCAB_AA * a + 1.0) - digamma(a + 1.0)) / LN2)
    return {
        "level_bits_per_residue": level,
        "entropy_floor_bits_per_residue": floor,
        "code_bits": code,
        "redundancy_bits": code - n * floor,
        "prequential_bits": code - n * level,
        "parameter_count_value_bits": (VOCAB_AA - 1) / 2.0 * math.log2(n),
    }


def tabulate_planted_code_lengths(
    output_json: Path | str,
    *,
    concentrations: Sequence[float] = PLANTED_CODE_TABLE_CONCENTRATIONS,
    sequences_per_family: Sequence[int] = PLANTED_CODE_TABLE_SEQUENCES,
) -> dict[str, Any]:
    """`planted_code_lengths` over a grid, with what it implies against M. Families are independent, so at equal
    sequences per family every quantity is proportional to M. At fixed total data the sequences per family fall as
    1/M, and between two grid sizes n_low < n_high the demand then grows from M to M n_high / n_low with the
    exponent `1 + ln(K(n_low) / K(n_high)) / ln(n_high / n_low)`, recorded against the next smaller grid size."""
    sizes = sorted({int(n) for n in sequences_per_family})
    names = ("prequential_bits", "redundancy_bits", "parameter_count_value_bits")
    table: dict[str, list[dict[str, Any]]] = {}
    for a in concentrations:
        rows: list[dict[str, Any]] = []
        for n in sizes:
            row: dict[str, Any] = {"sequences_per_family": n, **planted_code_lengths(a, n)}
            count = row["parameter_count_value_bits"]
            row["prequential_over_parameter_count"] = row["prequential_bits"] / count if count > 0.0 else None
            row["redundancy_over_parameter_count"] = row["redundancy_bits"] / count if count > 0.0 else None
            if rows:
                low = rows[-1]
                row["exponent_in_m_at_fixed_total_data"] = {
                    name: 1.0 + math.log(low[name] / row[name]) / math.log(n / low["sequences_per_family"]) if low[name] > 0.0 else None
                    for name in names
                }
            rows.append(row)
        table[f"{float(a):g}"] = rows
    payload = {
        "schema": PLANTED_CODE_TABLE_SCHEMA,
        "computed_at_utc": _now_utc(),
        "computed_at_git_commit": resolve_git_head_commit(CODE_ROOT),
        "alphabet": VOCAB_AA,
        "unit": "bits per position of one family; multiply by M and by the family length for a corpus",
        "by_concentration": table,
    }
    write_json_with_sha256(Path(output_json).resolve(), payload)
    return payload


def _fixed_width_rows(store: PackedSequenceStore) -> np.ndarray:
    """The store as `(n_sequences, width)`; a keyed-payload store packs one width, and a readout needs it."""
    widths = np.unique(np.asarray(store.lengths))
    if widths.size != 1:
        raise ValueError(f"A keyed-payload readout needs one sequence width, got {widths.tolist()}")
    return np.asarray(store.tokens_flat, dtype=np.int64).reshape(-1, int(widths[0]))


def _position_bits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Bits to code each target under the logits at its own position."""
    return F.cross_entropy(logits.float(), targets, reduction="none") / LN2


def read_keyed_payload_codes(
    model: nn.Module,
    store: PackedSequenceStore,
    *,
    key_residues: int,
    objective: str,
    device: torch.device,
    batch_sequences: int = KEYED_PAYLOAD_READOUT_BATCH,
    filler_seed: int = KEYED_PAYLOAD_FILLER_SEED,
    random_order_seed: int = PROBE_MASK_SEED,
) -> dict[str, Any]:
    """`KEYED_PAYLOAD_READOUT_NOTE`: the joint code of each payload given its key, under each order the
    objective can express, and under a prefix that carries no key information.

    `ar` is coded in one forward pass, because causal attention already hides every position after the one
    being coded; a masked objective needs one pass per payload position, to hide them itself.
    """
    canon = canonicalize_objective(objective)
    rows = _fixed_width_rows(store)
    key, width = int(key_residues), rows.shape[1]
    payload = width - key
    if payload < 1 or key < 1:
        raise ValueError(f"A keyed payload needs a key and a payload, got {key} key residues of {width}")
    filler_rng = np.random.default_rng(int(filler_seed))
    order_rng = np.random.default_rng(int(random_order_seed))
    readings: dict[str, list[np.ndarray]] = {"left_to_right": [], "filler_prefix": [], "random_order": []}
    model.eval()
    with torch.no_grad():
        for start in range(0, rows.shape[0], int(batch_sequences)):
            block = rows[start : start + int(batch_sequences)]
            truth = torch.as_tensor(block, dtype=torch.long, device=device)
            filler = truth.clone()
            filler[:, key:] = torch.as_tensor(
                filler_rng.integers(0, VOCAB_AA, size=(block.shape[0], payload)), dtype=torch.long, device=device
            )
            if bool((filler[:, key:] == truth[:, key:]).all(dim=1).any()):
                raise RuntimeError(
                    f"The filler payload of seed {int(filler_seed)} reproduces a payload of this corpus, so it "
                    "carries the key information the control exists to withhold; give the readout a seed no corpus uses"
                )
            if canon == "ar":
                for name, shown in (("left_to_right", truth), ("filler_prefix", filler)):
                    lengths = torch.full((block.shape[0],), width, dtype=torch.long, device=device)
                    prepared = prepare_ar_batch(shown, lengths)
                    logits = model(prepared.input_ids, prepared.attention_mask, right_padded=True)
                    bits = _position_bits(logits[:, key:width].transpose(1, 2), truth[:, key:width])
                    readings[name].append(bits.sum(dim=-1).double().cpu().numpy())
                continue
            valid = torch.ones_like(truth, dtype=torch.bool)
            for name, shown in (("left_to_right", truth), ("filler_prefix", filler)):
                total = torch.zeros(block.shape[0], dtype=torch.float64, device=device)
                for j in range(payload):
                    inp = shown.clone()
                    inp[:, key + j :] = MASK_TOKEN_ID
                    logits = model(inp, valid, right_padded=True)
                    total += _position_bits(logits[:, key + j], truth[:, key + j]).double()
                readings[name].append(total.cpu().numpy())
            # Any order the objective can condition on: reveal a random permutation of the payload one at a time
            order = torch.as_tensor(
                np.argsort(order_rng.random((block.shape[0], payload)), axis=1) + key, dtype=torch.long, device=device
            )
            total = torch.zeros(block.shape[0], dtype=torch.float64, device=device)
            revealed = torch.zeros_like(truth, dtype=torch.bool)
            revealed[:, :key] = True
            for k in range(payload):
                inp = torch.where(revealed, truth, torch.full_like(truth, MASK_TOKEN_ID))
                logits = model(inp, valid, right_padded=True)
                at = order[:, k]
                picked = logits[torch.arange(block.shape[0], device=device), at]
                target = truth[torch.arange(block.shape[0], device=device), at]
                total += _position_bits(picked, target).double()
                revealed[torch.arange(block.shape[0], device=device), at] = True
            readings["random_order"].append(total.cpu().numpy())

    out: dict[str, Any] = {
        "note": KEYED_PAYLOAD_READOUT_NOTE,
        "objective": canon,
        "sequences": int(rows.shape[0]),
        "key_residues": key,
        "payload_residues": payload,
        "payload_residues_total": int(rows.shape[0]) * payload,
    }
    for name, parts in readings.items():
        if not parts:
            out[name] = None
            continue
        per_sequence = np.concatenate(parts)
        out[name] = {
            "code_bits": float(per_sequence.sum()),
            "bits_per_payload_residue": float(per_sequence.sum() / (per_sequence.size * payload)),
        }
    out["prefix_information_bits"] = (
        out["filler_prefix"]["code_bits"] - out["left_to_right"]["code_bits"]
        if out["left_to_right"] is not None and out["filler_prefix"] is not None
        else None
    )
    return out


def keyed_payload_code_lengths(
    keys: int,
    payload_residues: int,
    sequences_per_key: int,
    *,
    concentration: float = KEYED_PAYLOAD_CONCENTRATION,
) -> dict[str, float]:
    """Exact code lengths in bits of a keyed-payload corpus: `keys` payloads of `payload_residues` residues,
    each drawn uniformly over the alphabet and addressed by its own key, each written `sequences_per_key` times.

    The payload is deterministic given the key, so the count at a position is always the whole run of
    observations and no expectation over counts is needed: the learner that is told the key is the address and
    predicts with a symmetric Dirichlet posterior of concentration `concentration` pays exactly
    `sum_{j<r} log2((j + A b) / (j + b))` per position of per key. The first observation of each costs log2 A and
    the rest tend to nothing, so the code tends to `content_bits = keys * payload_residues * log2 A` from above as
    the concentration falls. That content is the reference a measured estimate is judged against, and the ceiling
    on what any model can store from this corpus; `code_over_content` is how far the exact code sits above it.
    """
    a, n, k_val, length = float(concentration), int(sequences_per_key), int(keys), int(payload_residues)
    if a <= 0.0 or n < 1 or k_val < 1 or length < 1:
        raise ValueError(f"Need a positive concentration and positive keys, payload and sequences, got {concentration}, {keys}, {payload_residues} and {sequences_per_key}")
    positions = float(k_val) * float(length)
    per_position = float(gammaln(n + VOCAB_AA * a) - gammaln(VOCAB_AA * a) - gammaln(n + a) + gammaln(a)) / LN2
    content = positions * math.log2(VOCAB_AA)
    # The level the learner reaches once it has seen the payload n times: the posterior puts (n + a) / (n + A a)
    # on the payload residue and a / (n + A a) on each of the others
    hit, miss = (n + a) / (n + VOCAB_AA * a), a / (n + VOCAB_AA * a)
    level = float(-(hit * math.log2(hit) + (VOCAB_AA - 1) * miss * math.log2(miss)))
    code = positions * per_position
    return {
        "content_bits": content,
        "code_bits": code,
        "code_over_content": code / content,
        "first_observation_bits_per_residue": math.log2(VOCAB_AA),
        "level_bits_per_residue": level,
        "prequential_bits": code - positions * float(n) * level,
        "key_code_bits": float(k_val) * float(n) * math.log2(float(k_val)),
        "payload_residues_in_corpus": positions * float(n),
    }


def keyed_payload_reachability(
    key_digits: int = KEYED_PAYLOAD_KEY_DIGITS, key_copies: int = KEYED_PAYLOAD_KEY_COPIES
) -> dict[str, dict[str, float]]:
    """Per objective, the share of a payload's positions one forward pass both scores and can address.

    A key is readable when all `key_digits` residues of at least one of its `key_copies` copies are visible, so
    at an independent mask ratio r a key is readable with probability `1 - (1 - (1 - r)^digits)^copies` and a
    payload position is both scored and addressable with probability `r` times that. `ar` scores every position
    and masks nothing, so its key is always in the prefix and its share is 1. `mlm_15` takes r = 0.15. `mdm`
    draws r uniformly on (0, 1], which integrates in closed form to
    `sum_j (-1)^(j+1) C(copies, j) / ((digits j + 1)(digits j + 2))`.

    `passes_to_match_ar` is how many passes an objective needs to score as many addressable payload residues as
    one `ar` pass: equalize that, not steps or residues, or a comparison of stored bits per parameter is a
    comparison of how much supervision each objective happened to get.
    """
    digits, copies = int(key_digits), int(key_copies)
    if digits < 1 or copies < 1:
        raise ValueError(f"A key needs at least one digit and one copy, got {key_digits} and {key_copies}")

    def readable(ratio: float) -> float:
        return 1.0 - (1.0 - (1.0 - ratio) ** digits) ** copies

    mlm_ratio = 0.15
    all_ratio = math.fsum(
        (-1.0) ** (j + 1) * math.comb(copies, j) / ((digits * j + 1) * (digits * j + 2)) for j in range(1, copies + 1)
    )
    shares = {
        "ar": {"mask_ratio": 0.0, "key_readable": 1.0, "scored_addressable_share": 1.0},
        "mlm_15": {"mask_ratio": mlm_ratio, "key_readable": readable(mlm_ratio), "scored_addressable_share": mlm_ratio * readable(mlm_ratio)},
        "mdm": {"mask_ratio": 0.5, "key_readable": None, "scored_addressable_share": all_ratio},
    }
    if sorted(shares) != sorted(OBJECTIVES):
        raise RuntimeError(f"The reachability weights cover {sorted(shares)}, the project's objectives are {sorted(OBJECTIVES)}")
    for name, row in shares.items():
        row["passes_to_match_ar"] = shares["ar"]["scored_addressable_share"] / row["scored_addressable_share"]
        row["training_objective"] = TRAINING_OBJECTIVE[name]
    return shares


def supply_slope(
    parameters: Sequence[float],
    stored_bits: Sequence[float],
    content_bits: float,
    *,
    capacity_bound_tolerance: float = KEYED_PAYLOAD_CAPACITY_SLOPE_TOLERANCE,
) -> dict[str, Any]:
    """The slope of stored bits against parameters, in logs, over a ladder of capacities, and what binds it.

    Supply per parameter is not a constant, so a probe reports the slope rather than one number. A slope near 1
    means stored bits track parameters and the measurement is capacity-bound, which is the only regime in which
    `stored_bits / parameters` is a supply. A slope well below 1 means the capacities are not what binds: either
    the corpus has been taken whole (`content_bound`, above `KEYED_PAYLOAD_CONTENT_BOUND_SHARE` of the content
    stored at some capacity) or the data and the horizon offer less than the parameters could hold.
    """
    p_vals = np.asarray([float(x) for x in parameters], dtype=np.float64)
    bits = np.asarray([float(x) for x in stored_bits], dtype=np.float64)
    if p_vals.size != bits.size or p_vals.size < 2:
        raise ValueError(f"A slope needs at least two capacities and one reading each, got {p_vals.size} and {bits.size}")
    if not (np.all(p_vals > 0.0) and np.all(bits > 0.0) and float(content_bits) > 0.0):
        raise ValueError("A slope in logs needs positive capacities, stored bits and content")
    slope, intercept = np.polyfit(np.log(p_vals), np.log(bits), 1)
    shares = bits / float(content_bits)
    if float(shares.max()) > KEYED_PAYLOAD_CONTENT_BOUND_SHARE:
        verdict = "content_bound"
    elif abs(float(slope) - 1.0) <= float(capacity_bound_tolerance):
        verdict = "capacity_bound"
    else:
        verdict = "horizon_or_data_bound"
    return {
        "slope": float(slope),
        "intercept_ln_bits": float(intercept),
        "verdict": verdict,
        "content_bits": float(content_bits),
        "by_parameters": {
            f"{int(p)}": {
                "stored_bits": float(b),
                "bits_per_parameter": float(b / p),
                "share_of_content": float(s),
            }
            for p, b, s in zip(p_vals, bits, shares)
        },
        "bits_per_parameter_range": [float((bits / p_vals).min()), float((bits / p_vals).max())],
    }


def _corpus_label(corpus: Mapping[str, Any]) -> str:
    if corpus["kind"] == CORPUS_RANDOM_UNIGRAM:
        return f"random pool with the lengths and residue frequencies of ({_corpus_label(corpus['like'])})"
    if corpus["kind"] == CORPUS_NATURAL:
        return f"natural, M = {_corpus_m(corpus)}"
    balanced = ", every prefix at an exact depth" if corpus.get("stream_order") == PLANTED_ORDER_FAMILY_BALANCED else ""
    return f"{_corpus_m(corpus)} planted families{balanced}"


def _log_slope(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Least-squares slope of ln y on ln x; `None` without two positive points."""
    pairs = [(math.log(a), math.log(b)) for a, b in zip(x, y) if a > 0.0 and b > 0.0]
    if len(pairs) < 2 or len(pairs) != len(x):
        return None
    return float(np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)[0])


def _suite_exponent_bias(
    across_planted_m: Sequence[Mapping[str, Any]], published_alpha: float | None = None
) -> dict[str, Any] | None:
    """`SUITE_EXPONENT_BIAS_NOTE`: how far the block estimator's exponent in M sits above the exact one.

    Planted families are independent by construction, so the exact sequential code of a learner told the
    families grows linearly in M and its exponent is the reference. The estimator reads a multiple of that
    code, the multiple grows with M, and the drift of the multiple is the excess in the exponent. The drift
    has a sign, so a measured exponent is high by it rather than uncertain by it.
    """
    usable = [
        row
        for row in across_planted_m
        if row.get("exponent_in_m", {}).get("K_reuse_bits") is not None
        and row["exponent_in_m"].get("reference_K_bits_sequential") is not None
    ]
    if not usable:
        return None
    row = usable[0]["exponent_in_m"]
    measured, exact = float(row["K_reuse_bits"]), float(row["reference_K_bits_sequential"])
    drift = measured - exact
    ratios = {
        str(m_val): float(cell["K_reuse_bits"]) / float(cell["reference_K_bits_sequential"])
        for m_val, cell in sorted(usable[0]["at_whole_stream"].items(), key=lambda kv: int(kv[0]))
        if cell.get("reference_K_bits_sequential")
    }
    matching = None if published_alpha is None else float(published_alpha) + drift
    reading = (
        f"Bias of the estimator's exponent, from the planted families it is exact on: it reads {measured:+.4f} "
        f"in M where the exact sequential code reads {exact:+.4f} and independent families oblige 1, so it is "
        f"high by {drift:+.4f}. Its estimate is "
        + ", ".join(f"{v:.2f} of the exact code at M={k}" for k, v in ratios.items())
        + f". A measured exponent is therefore high by about {drift:.3f}: sub-linearity of the true exponent "
        f"survives any reading below {1.0 + drift:.3f}, which the bias cannot reach past"
        + (
            f", and a reading of about {matching:.3f} would be the one corresponding to the published "
            f"{float(published_alpha):.4f} being correct, so a reading below that says the true exponent is "
            "smaller than published rather than larger."
            if matching is not None
            else "."
        )
    )
    return {
        "note": SUITE_EXPONENT_BIAS_NOTE,
        "measured_exponent_in_m": measured,
        "exact_sequential_exponent_in_m": exact,
        "exponent_is_high_by": drift,
        "estimate_over_exact_code_by_m": ratios,
        "sub_linearity_survives_readings_below": 1.0 + drift,
        "reading_matching_published_exponent": matching,
        "reading": reading,
    }


def analyze_prequential_suite(
    suite_dir: Path | str,
    output_json: Path | str,
    *,
    frozen_demand_json: Path | str | None = None,
    m_full: Sequence[float] = (),
) -> dict[str, Any]:
    """Read the suite from whatever finished runs `suite_dir` holds (`runs/`, `step_logs/`).

    Per corpus: the block ladder of every learner run from the smallest rung, the ladder of the best calibrated
    learner per rung among the learners run at every seed, each per seed and across seeds, and every online run.
    Then the controls where their corpora are present: the random pool, the planted families against the learner
    that is told the families and against M, the learners of one corpus side by side. For natural corpora with a
    whole-stream rung, the estimate against M at the first seed every tier has: `K_hat` at the top, how much the
    last doubling of the data added, the demand laws of the single-pass analysis fitted on the calibration tiers
    with their predictions at the check tiers and at each `m_full`, and the estimate at equal data per
    superfamily. Across M every rung uses the learners run on all of those tiers. A measurement without a
    verdict; the demand predictions are read for the tier roles and the published exponent only.
    """
    demand_path = Path(frozen_demand_json) if frozen_demand_json is not None else CODE_ROOT / FROZEN_DEMAND_REL_PATH
    demand = _require_schema(json.loads(demand_path.read_text(encoding="utf-8")), demand_path, FROZEN_DEMAND_PREDICTION_SCHEMA)
    fit_m = [int(m) for m in demand["calibration_m_tiers"]]
    check_m = [int(m) for m in demand["blind_design"]["m_tiers"]]
    published_alpha = float(demand["published_prior"]["alpha"])

    root = Path(suite_dir).resolve()
    receipts = [
        _require_schema(json.loads(path.read_text(encoding="utf-8")), path, PREQUENTIAL_SUITE_RUN_SCHEMA)
        for path in sorted((root / "runs").glob("*.json"))
    ]
    if not receipts:
        raise RuntimeError(f"No suite receipts in {root / 'runs'}")
    by_corpus: dict[str, list[dict[str, Any]]] = {}
    for rec in receipts:
        by_corpus.setdefault(json.dumps(rec["run"]["corpus"], sort_keys=True), []).append(rec)

    corpora: list[dict[str, Any]] = []
    reading: list[str] = []
    natural: dict[int, list[dict[str, Any]]] = {}
    def _reading_rank(raw: str) -> tuple[int, float]:
        """`SUITE_CORPUS_READING_ORDER`: controls first, so a reader meets them before any natural number."""
        corpus = json.loads(raw)
        kind = str(corpus["kind"])
        if kind not in SUITE_CORPUS_READING_ORDER:
            raise RuntimeError(f"Corpus kind {kind!r} has no place in the reading order; add one deliberately")
        return SUITE_CORPUS_READING_ORDER.index(kind), _corpus_m(corpus) or 0.0

    for key in sorted(by_corpus, key=_reading_rank):
        corpus, runs = json.loads(key), by_corpus[key]
        h_ref = float(runs[0]["unigram_entropy_bits"])
        block = [r for r in runs if r["run"]["estimator"] == ESTIMATOR_BLOCK]
        online = [_online_reading(r, probe_step_log_dir(root)) for r in runs if r["run"]["estimator"] == ESTIMATOR_ONLINE]
        smallest = min((int(r["prefix"]["residues"]) for r in block), default=None)
        ladders = {
            learner: group
            for learner in sorted({_variant(r["run"]) for r in block})
            if (group := _ladder_group(block, h_ref, {learner}, smallest)) is not None
        }
        # The best calibrated learner per rung is chosen among the learners every seed has, so seeds compare like with like
        at_every_seed = set.intersection(*({_variant(r["run"]) for r in block if _seed_of(r) == seed} for seed in {_seed_of(r) for r in block})) if block else set()
        best = _ladder_group(block, h_ref, at_every_seed, smallest)
        entry: dict[str, Any] = {
            "corpus": corpus,
            "label": _corpus_label(corpus),
            "reference_level_bits_per_residue": h_ref,
            "stream_residues": int(runs[0]["prefix"]["stream_residues"]),
            "reserved_residues": int(runs[0]["prefix"]["reserved_residues"]),
            "block": {"best_calibrated": None if best is None else {"learners": sorted(at_every_seed), **best}, "by_learner": ladders},
            "block_runs": sorted(
                (
                    {
                        "run_id": r["run_id"],
                        "learner": _variant(r["run"]),
                        "seed": _seed_of(r),
                        "prefix_residues": int(r["prefix"]["residues"]),
                        "selected_L_H": float(r["selected"]["L_H"]),
                        "reserved_level_bits": float(r["scores_at_selected"]["reserved"]["bits_per_residue"]),
                        "bottomed_out": bool(r["horizon"]["bottomed_out"]),
                    }
                    for r in block
                ),
                key=lambda row: (row["prefix_residues"], row["learner"], row["seed"]),
            ),
            "online": sorted(online, key=lambda o: (o["prefix_residues"], o["n_passes"], -o["global_batch_sequences"])),
        }
        if corpus["kind"] == CORPUS_PLANTED_FAMILIES and (best is not None or online):
            entry["reference_learner"] = _planted_reference(corpus, best, online)
        if corpus["kind"] == CORPUS_NATURAL:
            natural[int(corpus["m_superfamilies"])] = block
        corpora.append(entry)

        if best is not None:
            rows = _first_ladder(best)
            top = rows[-1]
            mean, sd, n_seeds = _estimate(best, top["prefix_residues"])
            line = (
                f"{entry['label']}: block estimate at {top['prefix_residues']:,} residues K_reuse = {top['K_reuse_bits']:.4g} bits "
                f"({top['K_reuse_bits_per_residue']:.4f} per residue; {top['K_reuse_bits_left_sum']:.4g} as a left sum, "
                f"{top['K_reuse_bits_next_block_code']:.4g} with the literal next blocks), K_shared = {top['K_shared_bits']:.4g}, "
                f"K_family = {top['K_family_bits']:.4g}, K_individual = {top['K_individual_bits']:.4g}; the last weights' training "
                f"loss would read {top['training_loss_reading_bits']:.4g} bits."
            )
            if sd is not None:
                line += f" K_reuse = {_with_spread(mean, sd, n_seeds)}."
            if not all(row["bottomed_out"] for row in rows):
                line += f" {sum(not row['bottomed_out'] for row in rows)} of {len(rows)} rungs had not bottomed out at their horizon."
            reading.append(line)
            if "reference_learner" in entry and entry["reference_learner"]["rungs"]:
                ref = entry["reference_learner"]["rungs"][-1]
                count = ref["parameter_count_value_bits"]
                reading.append(
                    f"{entry['label']}: a learner told every family codes the same prefix in {ref['K_bits_sequential']:.4g} bits above "
                    f"its final level sequence by sequence ({ref['K_bits']:.4g} by the ladder's integral, {ref['K_bits_left_sum']:.4g} as "
                    f"a left sum). The model's estimate is {mean / ref['K_bits_sequential']:.2f} of that exact code. The parameter "
                    f"count (M L 19/2) log2(sequences per family) gives {count:.4g}"
                    + (f", {mean / count:.2f} of the estimate," if count > 0.0 else "")
                    + " and is not the reference for it: the exact code's own local slope is."
                )
        reference = entry.get("reference_learner")
        if reference is not None:
            for run in reference["online_runs"]:
                fraction = run["fraction_of_exact_code"]
                if fraction is None:
                    continue
                reading.append(
                    f"{entry['label']}: {run['label']} at {run['sequences_per_family']:.4g} sequences per family returns "
                    f"{run['K_hat_bits_on_coded_residues']['above_reserved_level']:.4g} bits over the {run['coded_residues']:,} "
                    f"residues it coded, {fraction['above_reserved_level']:.3f} of the exact code's "
                    f"{run['exact_K_bits_sequential']:.4g}, having coded {run['coded_residue_coverage_of_prefix']:.3f} of the prefix."
                )
            for group in reference["local_slopes_by_series"]:
                for pair in group["slopes"]:
                    share = pair["slope_fraction_of_exact"]
                    reading.append(
                        f"{entry['label']}: {group['label']} from {pair['from_prefix_sequences']:,} to "
                        f"{pair['to_prefix_sequences']:,} sequences slopes {pair['bits_per_log2_depth']:.4g} bits per log2 depth "
                        f"against the exact code's {pair['exact_bits_per_log2_depth']:.4g}"
                        + (f" ({share:.3f} of it)" if share is not None else "")
                        + f", implying {pair['implied_parameters_per_position']:.2f} parameters per position against the exact "
                        f"code's {pair['exact_implied_parameters_per_position']:.2f}."
                    )
        if len(ladders) > 1:
            shared_top = max(set.intersection(*({row["prefix_residues"] for row in _first_ladder(group)} for group in ladders.values())))
            reading.append(
                f"{entry['label']}: K_reuse by learner at {shared_top:,} residues: "
                + "; ".join(f"{learner}: {_with_spread(*_estimate(group, shared_top))}" for learner, group in ladders.items())
                + " bits."
            )
        for o in entry["online"]:
            k = o["K_hat_bits_per_coded_residue"]
            line = (
                f"{entry['label']}: online, {o['n_passes']} pass(es) at a global batch of {o['global_batch_sequences']} over "
                f"{o['prefix_residues']:,} residues ({o['steps_per_pass']} steps per pass): {k['above_online_level']:.4f} bits per "
                f"coded residue above its own final level, {k['above_reserved_level']:.4f} above the reserved level"
            )
            if "leak" in o:
                line += (
                    f", {k['above_reserved_level_leak_corrected']:.4f} with the leak added (leak per pass "
                    + ", ".join(f"{v:+.4f}" for v in o["leak"]["bits_per_residue_by_pass"][1:])
                    + " bits per residue)"
                )
            reading.append(line + ".")

    # Planted families against M: corpora of one design, each read at its whole stream, where every family has
    # the same number of sequences
    planted_tops: dict[str, dict[int, dict[str, Any]]] = {}
    for entry in corpora:
        corpus, best = entry["corpus"], entry["block"]["best_calibrated"]
        if corpus["kind"] != CORPUS_PLANTED_FAMILIES or best is None or _first_ladder(best)[-1]["prefix_residues"] != entry["stream_residues"]:
            continue
        mean, sd, n_seeds = _estimate(best, entry["stream_residues"])
        ref = entry["reference_learner"]["rungs"][-1]
        design_key = json.dumps({name: corpus[name] for name in ("sequences_per_family", "length", "concentration")}, sort_keys=True)
        planted_tops.setdefault(design_key, {})[int(corpus["m_superfamilies"])] = {
            "K_reuse_bits": mean,
            "K_reuse_bits_sd": sd,
            "n_seeds": n_seeds,
            "reference_K_bits_sequential": ref["K_bits_sequential"],
            "reference_K_bits": ref["K_bits"],
            "parameter_count_value_bits": ref["parameter_count_value_bits"],
        }
    across_planted_m = []
    for design_key, tops in planted_tops.items():
        if len(tops) < 2:
            continue
        ms = sorted(tops)
        compared = ("K_reuse_bits", "reference_K_bits_sequential", "reference_K_bits", "parameter_count_value_bits")
        exponents = {name: _log_slope(ms, [tops[m][name] for m in ms]) for name in compared}
        across_planted_m.append({**json.loads(design_key), "m_tiers": ms, "at_whole_stream": {str(m): tops[m] for m in ms}, "exponent_in_m": exponents})
        model = exponents["K_reuse_bits"]
        reading.append(
            f"Planted families at {json.loads(design_key)['sequences_per_family']} sequences each: K_reuse = "
            + ", ".join(f"{_with_spread(tops[m]['K_reuse_bits'], tops[m]['K_reuse_bits_sd'], tops[m]['n_seeds'])} (M={m})" for m in ms)
            + " bits against "
            + ", ".join(f"{tops[m]['reference_K_bits_sequential']:.4g}" for m in ms)
            + " for the learner told every family; exponent in M "
            + ("undefined (a non-positive estimate)" if model is None else f"{model:+.2f}")
            + f" against {exponents['reference_K_bits_sequential']:+.2f}, and 1 for independent families."
        )

    # Against M: natural corpora with a rung on the whole stream at one seed, every rung from the learners run on all of them
    whole = {m: block for m, block in natural.items() if any(r["run"]["prefix_residues"] is None for r in block)}
    seeds = set.intersection(*({_seed_of(r) for r in block if r["run"]["prefix_residues"] is None} for block in whole.values())) if whole else set()
    across_m = None
    if seeds:
        seed = min(seeds)
        whole = {m: [r for r in block if _seed_of(r) == seed] for m, block in whole.items()}
        m_tiers = sorted(whole)
        common = set.intersection(*(
            {(r["run"]["prefix_residues"], _variant(r["run"])) for r in block} for block in whole.values()
        ))
        ladder_by_m = {}
        for m in m_tiers:
            rungs = [r for r in whole[m] if (r["run"]["prefix_residues"], _variant(r["run"])) in common]
            h_ref = float(rungs[0]["unigram_entropy_bits"])
            ladder_by_m[m] = _block_ladder(_best_rungs(rungs), h_ref)
        tops = {m: ladder_by_m[m][-1] for m in m_tiers}
        fits = {
            name: _demand_law_fits(
                m_tiers, np.asarray([tops[m][name] for m in m_tiers]), None, fit_m=fit_m, check_m=check_m, m_full=m_full, published_alpha=published_alpha
            )
            for name in BLOCK_QUANTITIES
        }
        # Equal data per superfamily: the most data per superfamily at which every tier has a rung
        diagonal: dict[int, dict[str, Any]] = {}
        per_family = None
        for candidate in sorted({row["prefix_residues"] / m_tiers[-1] for row in ladder_by_m[m_tiers[-1]]}, reverse=True):
            rows = {m: next((r for r in ladder_by_m[m] if math.isclose(r["prefix_residues"] / m, candidate, rel_tol=0.02)), None) for m in m_tiers}
            if len(m_tiers) >= 2 and all(row is not None for row in rows.values()):
                diagonal, per_family = rows, float(candidate)
                break
        on_diagonal = sorted(diagonal)
        across_m = {
            "m_tiers": m_tiers,
            "seed": seed,
            "learners_common_to_every_tier": sorted({learner for _, learner in common}),
            "at_whole_stream": {
                str(m): {
                    **{name: tops[m][name] for name in (*BLOCK_QUANTITIES, "K_reuse_bits_per_residue", "K_individual_bits", "prefix_residues", "bottomed_out")},
                    "reserved_level_bits_per_residue": tops[m]["level_bits_per_residue"]["reserved"],
                    "growth_over_last_rung": ladder_by_m[m][-1]["K_reuse_bits"] / ladder_by_m[m][-2]["K_reuse_bits"] - 1.0,
                    "data_ratio_of_last_rung": ladder_by_m[m][-1]["prefix_residues"] / ladder_by_m[m][-2]["prefix_residues"],
                    "K_reuse_bits_by_prefix_residues": {str(r["prefix_residues"]): r["K_reuse_bits"] for r in ladder_by_m[m]},
                }
                for m in m_tiers
            },
            "exponent_in_m_at_whole_stream": {name: _log_slope(m_tiers, [tops[m][name] for m in m_tiers]) for name in BLOCK_QUANTITIES},
            "fit_m_tiers": fit_m,
            "check_m_tiers": check_m,
            "published_alpha": published_alpha,
            "fits": fits,
            "at_fixed_residues_per_superfamily": {
                "residues_per_superfamily": per_family,
                "by_m": {str(m): {name: diagonal[m][name] for name in (*BLOCK_QUANTITIES, "prefix_residues", "K_reuse_bits_per_residue")} for m in on_diagonal},
                "exponent_in_m": {name: _log_slope(on_diagonal, [diagonal[m][name] for m in on_diagonal]) for name in BLOCK_QUANTITIES},
                "exponent_in_m_reads": "0 for a demand that does not depend on M, 1 for independent families, the published alpha for the law's family term",
            } if diagonal else None,
        }
        reading.append(
            "Against M at the whole stream, K_reuse = "
            + ", ".join(f"{tops[m]['K_reuse_bits']:.4g} (M={m}, last rung added {across_m['at_whole_stream'][str(m)]['growth_over_last_rung']:+.0%})" for m in m_tiers)
            + " bits. There the data per superfamily falls as 1/M."
        )
        if diagonal:
            fixed = across_m["at_fixed_residues_per_superfamily"]
            low, high = on_diagonal[0], on_diagonal[-1]

            def over_m(name: str) -> str:
                slope = fixed["exponent_in_m"][name]
                ratio = diagonal[high][name] / diagonal[low][name]
                return f"{ratio:.3g} times ({'no exponent: a non-positive value' if slope is None else f'exponent {slope:+.2f}'})"

            reading.append(
                f"At equal data per superfamily ({per_family:,.0f} residues each), from M = {low} to M = {high} K_family changes "
                f"{over_m('K_family_bits')} and K_reuse {over_m('K_reuse_bits')}. The law's family term A M^alpha with the published "
                f"alpha = {published_alpha:.3f} would grow {(high / low) ** published_alpha:.3g} times, independent families "
                f"{high / low:.3g} times, and a demand that does not depend on M would not change. One seed, so no interval."
            )
        exact = fits["K_reuse_bits"]["three_parameter"] if fits["K_reuse_bits"] is not None else None
        if exact is not None and exact["alpha"] is not None:
            reading.append(
                f"K_shared + A M^alpha through M = {fit_m}: alpha = {exact['alpha']:.3f} (published {published_alpha:.3f}), "
                f"K_shared = {exact['K_shared_bits']:.4g}, A = {exact['A_bits']:.4g}; "
                + "; ".join(
                    f"M={m}: predicted {row['predicted_bits']:.4g}" + (f", measured {row['measured_bits']:.4g}" if "measured_bits" in row else "")
                    for m, row in exact["check"].items()
                )
                + "".join(f"; M={m}: {row['predicted_bits']:.4g}" for m, row in exact["at_m_full"].items())
                + ". One seed: the law has no degree of freedom left and no interval."
            )
    reading.append(UNCONVERGED_WHOLE_STREAM_NOTE)
    reading.append(FINAL_PASS_LEAK_IS_UNEXPLAINED_NOTE)
    reading.append(SUITE_MEASUREMENT_NOTE)
    # The controls go in front of everything, including the per-corpus lines, because what the instrument
    # reads on nothing and what it reads on a known answer govern how every other line may be read.
    bias = _suite_exponent_bias(across_planted_m, published_alpha)
    reading[:0] = [TRAINING_LOSS_IS_NOT_A_CODE_LENGTH_NOTE, SUITE_EXPONENT_BIAS_NOTE] + (
        [bias["reading"]] if bias is not None else []
    )

    payload: dict[str, Any] = {
        "schema": PREQUENTIAL_SUITE_ANALYSIS_SCHEMA,
        "analyzed_at_utc": _now_utc(),
        "analyzed_at_git_commit": resolve_git_head_commit(CODE_ROOT),
        "estimators": SUITE_ESTIMATORS,
        "block_estimator": "infosd.panmodal_arena.prequential_demand.estimate_block_prequential_demand",
        "online_estimator": "infosd.panmodal_arena.prequential_demand.estimate_prequential_demand",
        "calibration_guardrail_bits_on_natural_corpora": ONLINE_DELTA_CAL_GUARDRAIL,
        "n_runs": len(receipts),
        "corpora": corpora,
        "across_planted_m": across_planted_m,
        "exponent_bias": bias,
        "corpus_reading_order": list(SUITE_CORPUS_READING_ORDER),
        "across_m": across_m,
        "reading": reading,
    }
    write_json_with_sha256(Path(output_json).resolve(), payload)
    return payload


__all__ = [
    "ALL_MASK_GROUPS",
    "CORPUS_NATURAL",
    "CORPUS_PLANTED_FAMILIES",
    "CORPUS_RANDOM_UNIGRAM",
    "ESTIMATOR_BLOCK",
    "ESTIMATOR_ONLINE",
    "KEYED_PAYLOAD_CONCENTRATION",
    "KEYED_PAYLOAD_FILLER_SEED",
    "KEYED_PAYLOAD_READOUT_NOTE",
    "KEYED_PAYLOAD_TABLE_SCHEMA",
    "PLANTED_CODE_TABLE_CONCENTRATIONS",
    "PLANTED_CODE_TABLE_SCHEMA",
    "PLANTED_CODE_TABLE_SEQUENCES",
    "PREQUENTIAL_SUITE_ANALYSIS_SCHEMA",
    "PREQUENTIAL_SUITE_QUEUE_SCHEMA",
    "PREQUENTIAL_SUITE_RUN_SCHEMA",
    "PROBE_BLOCK_HORIZON_EPOCHS",
    "PROBE_CONTROL_SCALES",
    "PROBE_MASK_GROUPS",
    "PROBE_PILOT_M",
    "PrequentialRun",
    "ProbeCorpus",
    "analyze_prequential_suite",
    "build_prequential_suite_queue",
    "execute_block_rung",
    "execute_online_run",
    "load_probe_corpus",
    "mask_group_ids",
    "keyed_payload_code_lengths",
    "keyed_payload_reachability",
    "read_keyed_payload_codes",
    "planted_code_lengths",
    "probe_ladder",
    "run_prequential_suite_worker",
    "score_mask_groups",
    "stream_prefix",
    "supply_slope",
    "tabulate_planted_code_lengths",
]
