"""Audited flat sequence archives and device-side likelihood batches."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

VOCAB_SIZE = 20
PAD_TOKEN_ID = 20
SPECIAL_TOKEN_ID = 21
INPUT_VOCAB_SIZE = 22
STRUCT_3DI_PAD_ID = 20
STRUCT_3DI_VOCAB = 21
H_0 = math.log2(20.0)
LN2 = math.log(2.0)
DISJOINT_PASSES = 7
MAX_TRAIN_EVAL_SEQS = 1024
MIN_EXTRA_HOLDOUT_SEQUENCES = 32


def train_unigram_logp(split):
    """Empirical T marginal in nats. Give unseen symbols half a count for finite scores."""
    counts = torch.bincount(split.tokens_flat, minlength=split.vocab_size).double().clamp_min_(0.5)
    return (counts / counts.sum()).log().cpu()


def coarse_targets(tokens):
    return (tokens.long() // 4).masked_fill(tokens >= VOCAB_SIZE, -100)


@dataclass
class SequenceSplit:
    tokens_flat: torch.Tensor
    offsets: torch.Tensor
    lengths: torch.Tensor
    cluster_ids: np.ndarray
    seq_ids: np.ndarray
    struct_3di_flat: torch.Tensor | None = None
    named_clusters: np.ndarray | None = None
    vocab_size: int = VOCAB_SIZE
    prior_channel_flat: torch.Tensor | None = None
    prior_vocab_size: int = 0
    component_ids: np.ndarray | None = None

    @property
    def n_sequences(self):
        return len(self.lengths)

    @property
    def total_tokens(self):
        return self.tokens_flat.numel()

    @property
    def device(self):
        return self.tokens_flat.device

    def subset(self, indices):
        idx = torch.as_tensor(indices, device=self.device)
        lengths = self.lengths[idx]
        offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
        shift = (self.offsets[idx] - offsets[:-1]).repeat_interleave(lengths)
        flat = shift + torch.arange(len(shift), device=self.device)
        struct = self.struct_3di_flat
        return SequenceSplit(
            self.tokens_flat[flat],
            offsets,
            lengths,
            self.cluster_ids[indices],
            self.seq_ids[indices],
            None if struct is None else struct[flat],
            None if self.named_clusters is None else self.named_clusters[indices],
            self.vocab_size,
            None if self.prior_channel_flat is None else self.prior_channel_flat[flat],
            self.prior_vocab_size,
            None if self.component_ids is None else self.component_ids[indices],
        )

    def prefix(self, n):
        end = int(self.offsets[n])
        return SequenceSplit(
            self.tokens_flat[:end],
            self.offsets[: n + 1],
            self.lengths[:n],
            self.cluster_ids[:n],
            self.seq_ids[:n],
            None if self.struct_3di_flat is None else self.struct_3di_flat[:end],
            None if self.named_clusters is None else self.named_clusters[:n],
            self.vocab_size,
            None if self.prior_channel_flat is None else self.prior_channel_flat[:end],
            self.prior_vocab_size,
            None if self.component_ids is None else self.component_ids[:n],
        )

    def to(self, device):
        struct = self.struct_3di_flat
        return SequenceSplit(
            self.tokens_flat.to(device),
            self.offsets.to(device),
            self.lengths.to(device),
            self.cluster_ids,
            self.seq_ids,
            None if struct is None else struct.to(device),
            self.named_clusters,
            self.vocab_size,
            None if self.prior_channel_flat is None else self.prior_channel_flat.to(device),
            self.prior_vocab_size,
            self.component_ids,
        )

    def parent_clusters(self):
        # Negative IDs in a name-indexed archive are local singleton placeholders.
        return set(self.cluster_ids if self.named_clusters is None else self.cluster_ids[self.named_clusters])

    def counts(self):
        return dict(
            sequences=self.n_sequences, tokens=self.total_tokens, clusters=len(np.unique(self.cluster_ids))
        )

    def sequences(self):
        # Only used during CPU ingestion. Bytes equality resolves hash collisions.
        data = memoryview(self.tokens_flat.numpy())
        offsets = self.offsets.numpy()
        return {bytes(data[a:b]) for a, b in zip(offsets, offsets[1:])}


def load_archive(path: str | Path, device="cpu", *, vocab_size=None, prior_vocab_size=None) -> SequenceSplit:
    with np.load(path, allow_pickle=False) as archive:
        tokens, offsets, lengths, ids = (
            archive[k] for k in ("tokens_flat", "offsets", "lengths", "cluster_ids")
        )
        def size(key, requested, default):
            stored = archive[key].item() if key in archive else None
            if requested is not None and stored is not None and requested != stored:
                raise ValueError(f"Conflicting {key} in {path}")
            value = stored if stored is not None else default if requested is None else requested
            if type(value) is not int:
                raise ValueError(f"Expected integer {key}")
            return value

        vocab_size = size("vocab_size", vocab_size, VOCAB_SIZE)
        prior_vocab_size = size("prior_vocab_size", prior_vocab_size, 0)
        prior = archive.get("prior_channel_flat")
        if not 2 <= vocab_size <= 256 or prior_vocab_size < 0:
            raise ValueError("Invalid vocabulary size")
        if (prior is None) != (prior_vocab_size == 0) or (prior is not None and (
            prior.shape != tokens.shape or prior.dtype != np.uint8 or np.any(prior > prior_vocab_size)
        )):
            raise ValueError(f"Invalid prior channel in {path}")
        struct_keys = ("struct_3di_flat", "tokens_3di_flat", "three_di_flat")
        struct = next((archive[key] for key in struct_keys if key in archive), None)
        n = len(lengths)
        seq_ids = archive.get("seq_ids", np.arange(n)).astype(str)
        components = archive.get("component_ids")
        if components is not None and (components.shape != (n,) or components.dtype.kind not in "iuSU"):
            raise ValueError(f"Invalid component_ids in {path}")
        if offsets.shape == (n,):
            offsets = np.append(offsets, tokens.size)
        if (
            tokens.ndim != 1
            or lengths.shape != (n,)
            or not n
            or np.any(lengths <= 0)
            or offsets.shape != (n + 1,)
            or offsets[0] != 0
            or offsets[-1] != tokens.size
            or not np.array_equal(np.diff(offsets), lengths)
            or ids.shape != (n,)
            or seq_ids.shape != (n,)
            or tokens.dtype != np.uint8
            or tokens.max() >= vocab_size
        ):
            raise ValueError(f"Invalid sequence archive: {path}")
        if struct is not None and (
            struct.shape != tokens.shape or struct.dtype != np.uint8 or struct.max() > STRUCT_3DI_PAD_ID
        ):
            raise ValueError(f"Invalid 3Di archive: {path}")
        positive = None
        if "cluster_names" in archive and ids.dtype.kind in "iu":
            names = archive["cluster_names"].astype(str)
            positive = ids >= 0
            if np.any(ids[positive] >= len(names)):
                raise ValueError("Invalid cluster name index")
            clusters = np.empty(n, dtype=object)
            clusters[positive] = names[ids[positive]]
            clusters[~positive] = np.char.add("singleton_", np.flatnonzero(~positive).astype(str))
            ids = clusters
        return SequenceSplit(
            torch.from_numpy(tokens),
            torch.as_tensor(offsets, dtype=torch.long),
            torch.as_tensor(lengths, dtype=torch.int32),
            ids.astype(str),
            seq_ids,
            None if struct is None else torch.from_numpy(struct),
            positive,
            vocab_size,
            None if prior is None else torch.from_numpy(prior),
            prior_vocab_size,
            components,
        ).to(device)


@dataclass
class DatasetBundle:
    train: SequenceSplit
    train_eval_sets: list[SequenceSplit]
    holdout_H: list[SequenceSplit]
    holdout_F: list[SequenceSplit]
    cluster_counts: np.ndarray
    audit: dict
    extra_holdout_F: dict[str, list[SequenceSplit]] = field(default_factory=dict)


def load_dataset_bundle(
    train_path,
    holdout_H_paths=(),
    holdout_F_paths=(),
    *,
    device="cpu",
    is_random_pool=False,
    vocab_size=None,
    prior_vocab_size=None,
    selection_tier="H",
    allow_empty_H=False,
    extra_holdout_F_paths=None,
    require_disjoint_F_clusters=False,
    min_holdout_sequences=32,
    min_extra_holdout_sequences=MIN_EXTRA_HOLDOUT_SEQUENCES,
    min_homolog_sequences=None,
    max_train_eval_seqs=MAX_TRAIN_EVAL_SEQS,
    max_eval_seqs_per_fold=MAX_TRAIN_EVAL_SEQS,
    seed=0,
) -> DatasetBundle:
    if max_eval_seqs_per_fold < 1:
        raise ValueError("Expected a positive evaluation fold cap")
    if min_extra_holdout_sequences < 1:
        raise ValueError("min_extra_holdout_sequences must be at least 1")
    if selection_tier not in ("H", "F"):
        raise ValueError("Expected selection_tier H or F")
    train = load_archive(train_path, vocab_size=vocab_size, prior_vocab_size=prior_vocab_size)
    _, counts = np.unique(train.cluster_ids, return_counts=True)
    seen_cluster_names = train.parent_clusters()
    eff_min_h = min(min_holdout_sequences, max(8, 2 * len(seen_cluster_names)))
    if min_homolog_sequences is not None:
        eff_min_h = min_homolog_sequences
    audit = {"train": train.counts()}
    tracks = extra_holdout_F_paths or {}

    def check_size(tier, label, count):
        if tier in tracks:
            minimum, option = min_extra_holdout_sequences, "min_extra_holdout_sequences"
        elif not is_random_pool:
            minimum, option = (eff_min_h if tier == "H" else min_holdout_sequences), "min_holdout_sequences"
        else:
            return
        if count < minimum:
            raise ValueError(f"{label} below {option} ({minimum})")

    train_sequences = train.sequences() if holdout_H_paths or holdout_F_paths or tracks else set()
    if tracks.keys() & {"H", "F"}:
        raise ValueError("Reserved holdout track name")
    splits = {}
    homologs = set()
    homolog_clusters = set()
    seen_components = set() if train.component_ids is None else set(train.component_ids.astype(str))
    # Paired F views may share a sequence or cluster only within the same fold.
    fold_sequences = [set() for _ in range(3)]
    fold_clusters = [set() for _ in range(3)]
    fold_components = [set() for _ in range(3)]
    f_views = {}
    for tier, paths in (("H", holdout_H_paths), ("F", holdout_F_paths), *tracks.items()):
        optional = is_random_pool or (tier == "H" and (allow_empty_H or selection_tier == "F" or np.all(counts == 1)))
        if len(paths) != 3 and not (optional and not paths):
            raise ValueError(f"Expected three {tier} splits")
        if tier != "H" and paths:
            source = f_views.setdefault(tuple(map(Path, paths)), tier)
            if source != tier:
                splits[tier] = splits[source]
                for i in range(3):
                    label = f"holdout_{tier}_set{i}"
                    audit[label] = audit[f"holdout_{source}_set{i}"]
                    check_size(tier, label, audit[label]["post_filter"]["sequences"])
                continue
        splits[tier] = []
        for i, path in enumerate(paths):
            label = f"holdout_{tier}_set{i}"
            split = load_archive(path, vocab_size=train.vocab_size, prior_vocab_size=train.prior_vocab_size)
            before = split.counts()
            sequences = split.sequences()
            if not train_sequences.isdisjoint(sequences):
                raise ValueError(f"Exact train sequence overlap in {label}")
            if tier == "H":
                if not homologs.isdisjoint(sequences):
                    raise ValueError(f"Sequence overlap between H splits in {label}")
                homologs.update(sequences)
                homolog_clusters.update(split.parent_clusters())
                if split.component_ids is not None:
                    seen_components.update(split.component_ids.astype(str))
                if not is_random_pool:
                    keep = np.isin(split.cluster_ids, list(seen_cluster_names))
                    if split.named_clusters is not None:
                        keep &= split.named_clusters
                    split = split.subset(np.flatnonzero(keep))
            else:
                if not homologs.isdisjoint(sequences):
                    raise ValueError(f"Sequence overlap between H and {label}")
                if any(not other.isdisjoint(sequences) for j, other in enumerate(fold_sequences) if j != i):
                    raise ValueError(f"Sequence overlap between F splits in {label}")
                fold_sequences[i].update(sequences)
                fold_clusters[i].update(split.parent_clusters())
                if i and (split.component_ids is None) != (splits[tier][0].component_ids is None):
                    raise ValueError(f"Incomplete component_ids in {tier} folds")
                if split.component_ids is not None:
                    components = set(split.component_ids.astype(str))
                    if not seen_components.isdisjoint(components) or any(
                        not other.isdisjoint(components) for j, other in enumerate(fold_components) if j != i
                    ):
                        raise ValueError(f"F component overlap in {label}")
                    fold_components[i].update(components)
            check_size(tier, label, split.n_sequences)
            audit[label] = dict(pre_filter=before, post_filter=split.counts())
            if split.n_sequences > max_eval_seqs_per_fold:
                # Audit the complete split before systematic sampling in cluster order.
                rng = np.random.default_rng([seed, i, int(tier != "H")])
                order = np.lexsort((rng.random(split.n_sequences), split.cluster_ids))
                positions = (np.arange(max_eval_seqs_per_fold) + rng.random()) * (
                    split.n_sequences / max_eval_seqs_per_fold
                )
                split = split.subset(order[positions.astype(int)])
                audit[label]["evaluated"] = split.counts()
            splits[tier].append(split.to(device))
    if require_disjoint_F_clusters or tracks or any(fold_components):
        for i, clusters in enumerate(fold_clusters):
            if (not seen_cluster_names.isdisjoint(clusters) or not homolog_clusters.isdisjoint(clusters)
                    or any(not other.isdisjoint(clusters) for other in fold_clusters[:i])):
                raise ValueError(f"F cluster overlap in fold {i}")
    train = train.to(device)
    return DatasetBundle(
        train,
        train_eval_sets(train, min(max_train_eval_seqs, max_eval_seqs_per_fold), seed),
        splits["H"],
        splits["F"],
        counts.astype(np.int64),
        audit,
        {name: splits[name] for name in tracks},
    )


def train_eval_sets(train, max_train_eval_seqs, seed):
    size = min(max_train_eval_seqs, train.n_sequences // 3)
    if size < 1:
        raise ValueError("Three disjoint train evaluation sets require at least three sequences")
    folds = np.random.default_rng(seed).permutation(train.n_sequences)[: 3 * size].reshape(3, size)
    return [train.subset(idx) for idx in folds]


@dataclass
class BatchPlan:
    indices: torch.Tensor
    width: int
    tokens: int
    pass_counts: list[int]

    def training_sites(self, objective):
        return self.tokens if objective == "ar" else max(1, round(0.15 * self.tokens))

    @property
    def has_pad(self):
        return self.tokens != self.width * len(self.indices)

    @property
    def padded_width(self):
        # A padded SDPA bias needs an aligned stride.
        return ((self.width + 7) // 8) * 8 if self.has_pad else self.width


def plan_batches(split, batch_tokens, *, seed=None, rank=0, world_size=1):
    """One host transfer per epoch for shapes. Keep each bucket below 2% waste."""
    if batch_tokens <= 0:
        raise ValueError("batch_tokens must be positive")
    lengths = split.lengths
    key = lengths.float()
    if seed is not None:
        gen = torch.Generator(device=split.device).manual_seed(seed)
        jitter = torch.rand(key.shape, device=split.device, generator=gen)
        key = key + jitter * (key * 0.005).clamp_min(1)
    order = key.argsort()[rank::world_size]
    sizes = lengths[order].cpu().numpy().astype(np.int64)
    # Finer powers of two for short proteins, multiples of 16 for long ones.
    step = np.minimum(16, 2 ** np.maximum(0, np.floor(np.log2(sizes)).astype(int) - 6))
    widths = (sizes + step - 1) // step * step
    prefix = np.r_[0, np.cumsum(sizes)]
    plans = []
    start = 0
    while start < len(sizes):
        end = min(len(sizes), start + max(1, batch_tokens // int(sizes[start])))
        while True:
            total = int(prefix[end] - prefix[start])
            longest = int(sizes[start:end].max())
            width = longest if total == longest * (end - start) else int(widths[start:end].max())
            if end == start + 1 or (total <= batch_tokens and total > 0.98 * width * (end - start)):
                break
            end = start + max(
                1,
                min(
                    end - start - 1,
                    batch_tokens // width,
                    (end - start) // 2 if total <= batch_tokens else end - start,
                ),
            )
        # Each row contributes length // 7 sites to all passes and one
        # extra site to each of the first length % 7 passes.
        quotient, remainder = np.divmod(sizes[start:end], DISJOINT_PASSES)
        counts = quotient.sum() + (remainder[:, None] > np.arange(DISJOINT_PASSES)).sum(0)
        plans.append(BatchPlan(order[start:end], width, total, counts.tolist()))
        start = end
    if seed is not None:
        np.random.default_rng(seed).shuffle(plans)
    return plans


class PackedLayout(NamedTuple):
    cu_seqlens: torch.Tensor
    positions: torch.Tensor
    max_seqlen: int


def use_packed_batches(device, arch):
    return device.type == "cuda" and arch in ("dense_transformer", "sparse_moe")


@dataclass
class Batch:
    input_ids: torch.Tensor
    targets: torch.Tensor
    valid_mask: torch.Tensor | None
    loss_indices: torch.Tensor
    struct_3di: torch.Tensor | None
    has_pad: bool
    packed: PackedLayout | None = None
    prior_channel: torch.Tensor | None = None

    def model_args(self):
        args = dict(
            valid_mask=self.valid_mask,
            has_pad=self.has_pad,
            loss_indices=self.loss_indices,
            struct_3di=self.struct_3di,
        )
        if self.prior_channel is not None:
            args["prior_channel"] = self.prior_channel
        if self.packed is not None:
            args["packed"] = self.packed
        return args


def merge_batches(left, right):
    """Combine two microbatches without redrawing masks or changing scored sites."""
    packed = None
    if left.packed is not None:
        a, b = left.packed, right.packed
        packed = PackedLayout(
            torch.cat((a.cu_seqlens, b.cu_seqlens[1:] + left.input_ids.numel())),
            torch.cat((a.positions, b.positions)),
            max(a.max_seqlen, b.max_seqlen),
        )
    return Batch(
        torch.cat((left.input_ids, right.input_ids)),
        torch.cat((left.targets, right.targets)),
        None if packed else torch.cat((left.valid_mask, right.valid_mask)),
        torch.cat((left.loss_indices, right.loss_indices + left.input_ids.numel())),
        None if left.struct_3di is None else torch.cat((left.struct_3di, right.struct_3di)),
        left.has_pad or right.has_pad,
        packed,
        None if left.prior_channel is None else torch.cat((left.prior_channel, right.prior_channel)),
    )


def make_batch(split, plan, objective, *, mask_pass=None, packed=False, vocab_size=None,
               prior_vocab_size=None):
    pad_id = split.vocab_size if vocab_size is None else vocab_size
    special_id = pad_id + 1
    prior_pad = split.prior_vocab_size if prior_vocab_size is None else prior_vocab_size
    rows = plan.indices
    width = plan.padded_width
    has_pad = plan.has_pad
    pos = torch.arange(width, device=split.device)
    lengths = split.lengths[rows].long()
    valid = pos < lengths[:, None]
    if objective == "mlm_15":
        # Draw and rank in the original coordinates so packing preserves RNG
        # consumption, the exact supervised sites and their reduction order.
        if mask_pass is None:
            k = plan.training_sites(objective)
            keys = torch.rand(valid.shape, device=split.device)
            if has_pad:
                keys.masked_fill_(~valid, -1)
            selected = keys.flatten().topk(k, sorted=False).indices
        else:
            n = plan.pass_counts[mask_pass]
            # SplitMix64 on (sequence, position). Mask signed shifts to zero-fill.
            z = (rows[:, None].long() << 32) | pos[None, :].long()
            z = z - 7046029254386353131
            z = (z ^ ((z >> 30) & ((1 << 34) - 1))) * -4658895280553007687
            z = (z ^ ((z >> 27) & ((1 << 37) - 1))) * -7723592293110705685
            z = z ^ ((z >> 31) & ((1 << 33) - 1))
            sentinel = torch.iinfo(torch.int64).max
            keys = (z & sentinel).clamp_max_(sentinel - 1).masked_fill_(~valid, sentinel)
            ranks = keys.argsort(dim=-1).argsort(dim=-1)
            masked = valid & ((ranks % DISJOINT_PASSES) == mask_pass)
            selected = masked.view(-1).to(torch.int8).topk(n, sorted=False).indices
    elif objective != "ar":
        raise ValueError(f"Unknown objective {objective}")

    layout = None
    if packed or objective == "ar":
        indices = (torch.nonzero_static(valid.flatten(), size=plan.tokens).flatten()
                   if has_pad else torch.arange(plan.tokens, device=split.device))
    if packed:
        cu = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        positions = indices % width
        layout = PackedLayout(cu, positions, plan.width)
        flat = split.offsets[rows][indices // width] + positions
        if objective == "ar":
            selected = torch.arange(plan.tokens, device=split.device) if has_pad else indices
        elif has_pad:
            selected = cu[selected // width] + selected % width
    else:
        flat = (split.offsets[rows, None] + pos).masked_fill(~valid, 0)
        if objective == "ar":
            selected = indices

    def gather(values, pad_id):
        result = values[flat].long()
        return result if packed else result.masked_fill_(~valid, pad_id)

    prior = None if split.prior_channel_flat is None else gather(split.prior_channel_flat, prior_pad)
    targets = gather(split.tokens_flat, pad_id)
    struct = None if split.struct_3di_flat is None else gather(split.struct_3di_flat, STRUCT_3DI_PAD_ID)
    if objective == "mlm_15":
        inputs = targets.clone()
        inputs.view(-1).index_fill_(0, selected, special_id)
    elif packed:
        inputs = targets.roll(1).masked_fill_(positions == 0, special_id)
    else:
        inputs = torch.nn.functional.pad(targets[:, :-1], (1, 0), value=special_id)
        inputs.masked_fill_(~valid, pad_id)
    return Batch(inputs, targets, None if packed else valid, selected, struct, has_pad and not packed, layout, prior)
