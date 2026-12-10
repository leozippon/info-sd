"""CATH 4.2 (Ingraham et al. 2019 split) structure-conditioned sequence recovery and perplexity for arena models.

Protocol for a masked model with a continuous SE(3) backbone reader (`coords_ncaco` = N, CA, C, O; `coords_xyz` = CA):

* Test set: the `test` names of `chain_set_splits.json` (1120 chains) read from `chain_set.jsonl`; subsets `short`
  (94 chains) and `single_chain` (103 chains) are the `test` names of the authors' `test_split_L100.json` and
  `test_split_sc.json` (distributed under `graph-protein-design/data/SPIN2/`). Length or `num_chains` filters do not
  reproduce them (185 and 143 chains).
* Scored residues: canonical amino acids whose four backbone atoms are finite. Non-canonical residues enter the
  sequence context as the mask token and are never scored.
* `all_masked_one_shot`: every residue masked, one forward pass, argmax / log-likelihood of the native residue at every
  scored position (the inverse-folding readout).
* `mlm15_conditional`: deterministic 15% masks (`MLM15_DRAWS` draws), the native sequence elsewhere; scored at masked
  positions only.
* Each mode runs structure-conditioned and pure-sequence (`B_ext = 0`, no coordinates); `b_ext_*_bits` is the
  pure-sequence minus structure-conditioned cross-entropy in bits/res. Perplexity is `exp` of the mean per-residue
  negative log-likelihood (nats) over all scored residues of a set; recovery is reported as the median over chains of
  per-chain recovery and as the residue-pooled mean. No temperature calibration is applied.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..distributed_eval import gather_indexed_objects, lpt_partition_indices, resolve_eval_dist_context
from ..supply_demand.corpus import sha256_file
from .evaluation import _deterministic_seq_mlm_mask, _eval_autocast
from .models import PanModalArenaModel
from .spec import AA_TO_ID, MASK_AA_ID

CHAIN_SET_FILENAME: str = "chain_set.jsonl"
SPLITS_FILENAME: str = "chain_set_splits.json"
SUBSET_FILENAMES: dict[str, str] = {"short": "test_split_L100.json", "single_chain": "test_split_sc.json"}
PUBLISHED_TEST_COUNTS: dict[str, int] = {"all": 1120, "short": 94, "single_chain": 103}
MLM15_DRAWS: int = 4
MLM15_RATE: float = 0.15
EVAL_SEED: int = 20261210
CATH42_SHIELD_KEY_TOKENS: tuple[str, ...] = ("cath42", "cath_4_2")
MODES: tuple[str, ...] = ("all_masked_one_shot", "mlm15_conditional")
CONDITIONINGS: tuple[str, ...] = ("structure_3d_conditioned", "pure_sequence_b_ext_0")
LN2: float = math.log(2.0)


def stage_config(cath_dir: Path | None, shield_manifest: Path | None) -> dict[str, Any]:
    """Asset digests and protocol constants hashed into the `cath42` stage receipt (fails fast on missing files)."""
    files = (CHAIN_SET_FILENAME, SPLITS_FILENAME, *SUBSET_FILENAMES.values())
    if cath_dir is None:
        raise FileNotFoundError(f"cath42 needs --cath42-dir holding {', '.join(files)}")
    root = Path(cath_dir)
    for name in files:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing CATH 4.2 file {root / name}")
    return {
        "assets": {
            **{f"{name}_sha256": sha256_file(root / name) for name in files},
            "shield_manifest_sha256": sha256_file(Path(shield_manifest)) if shield_manifest is not None else None,
        },
        "protocol": {"modes": list(MODES), "mlm15_draws": MLM15_DRAWS, "eval_seed": EVAL_SEED},
    }


def load_cath42_test_chains(cath_dir: Path) -> list[dict[str, Any]]:
    """Return the test chains in split order as `{name, sequence, ncaco [L,4,3]}`; fail on any gap."""
    root = Path(cath_dir)
    test_names = list(json.loads((root / SPLITS_FILENAME).read_text(encoding="utf-8"))["test"])
    wanted = set(test_names)
    found: dict[str, dict[str, Any]] = {}
    with (root / CHAIN_SET_FILENAME).open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            name = str(rec["name"])
            if name not in wanted:
                continue
            seq = str(rec["seq"]).upper()
            coords = rec["coords"]
            ncaco = np.stack(
                [np.asarray(coords[atom], dtype=np.float32).reshape(len(seq), 3) for atom in ("N", "CA", "C", "O")],
                axis=1,
            )
            found[name] = {"name": name, "sequence": seq, "ncaco": ncaco}
    missing = [n for n in test_names if n not in found]
    if missing:
        raise RuntimeError(f"{len(missing)} CATH 4.2 test chains absent from {CHAIN_SET_FILENAME}: {missing[:3]}")
    return [found[n] for n in test_names]


def load_cath42_subset_indices(cath_dir: Path, chains: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    """Positions in `chains` of each published subset; every subset name must be a test chain."""
    pos = {str(c["name"]): i for i, c in enumerate(chains)}
    out: dict[str, list[int]] = {}
    for subset, filename in SUBSET_FILENAMES.items():
        names = list(json.loads((Path(cath_dir) / filename).read_text(encoding="utf-8"))["test"])
        missing = [n for n in names if n not in pos]
        if missing:
            raise RuntimeError(f"{filename} names {len(missing)} chains outside the CATH 4.2 test split: {missing[:3]}")
        out[subset] = sorted(pos[n] for n in names)
    return out


def leakage_certification(track: str, shield_manifest: Path | None) -> dict[str, Any]:
    """Whether CATH 4.2 chains are in the shield the evaluated track's training index was filtered with.

    The link between the given manifest and the checkpoint is asserted by the operator (`--leakage-shield-manifest`);
    without a manifest the status is `unknown`.
    """
    if shield_manifest is None:
        return {"track": track, "status": "unknown", "basis": "no leakage-shield manifest supplied for this checkpoint"}
    doc = json.loads(Path(shield_manifest).read_text(encoding="utf-8"))
    layer2 = doc.get("layer2") or {}
    hits = {
        layer: sorted(k for k in (layer2.get(layer) or {}) if any(t in k.lower() for t in CATH42_SHIELD_KEY_TOKENS))
        for layer in ("strict_30_by_source", "homolog_50_by_source")
    }
    return {
        "track": track,
        "status": "certified" if hits["strict_30_by_source"] else "not_certified",
        "basis": "CATH 4.2 source keys in the operator-supplied shield manifest's strict <30% identity layer",
        "shield_manifest_sha256": sha256_file(Path(shield_manifest)),
        "cath42_shield_sources": hits,
    }


def _encode_context(seq: str) -> tuple[np.ndarray, np.ndarray]:
    """Token ids (non-canonical -> mask) and the canonical-residue mask."""
    ids = np.full(len(seq), MASK_AA_ID, dtype=np.int64)
    canon = np.zeros(len(seq), dtype=bool)
    for i, ch in enumerate(seq):
        if ch in AA_TO_ID:
            ids[i] = AA_TO_ID[ch]
            canon[i] = True
    return ids, canon


@torch.no_grad()
def _score_chain(
    model: PanModalArenaModel,
    chain: Mapping[str, Any],
    chain_idx: int,
    *,
    precision: str,
) -> dict[str, list[float]]:
    """Per (mode, conditioning): `[nll_nats_sum, n_scored, n_correct]` for one chain."""
    device = next(model.parameters()).device
    ac = _eval_autocast(device, precision)
    ids, canon = _encode_context(str(chain["sequence"]))
    ncaco = np.asarray(chain["ncaco"], dtype=np.float32)
    has_bb = np.isfinite(ncaco).all(axis=(1, 2))
    scorable = canon & has_bb
    ln = int(ids.shape[0])
    if ln > int(model.spec.max_seq_len):
        raise ValueError(f"CATH 4.2 chain {chain['name']} length {ln} exceeds max_seq_len {model.spec.max_seq_len}")

    masks = {
        "all_masked_one_shot": np.ones((1, ln), dtype=bool),
        "mlm15_conditional": np.stack(
            [
                _deterministic_seq_mlm_mask(chain_idx, ln, draw_idx=d, mask_rate=MLM15_RATE, seed=EVAL_SEED)
                for d in range(MLM15_DRAWS)
            ],
            axis=0,
        ),
    }
    tgt = torch.from_numpy(ids).to(device)
    score_t = torch.from_numpy(scorable).to(device)
    ncaco_t = torch.from_numpy(np.where(has_bb[:, None, None], ncaco, np.nan).astype(np.float32)).to(device)
    struct_t = torch.from_numpy(has_bb).to(device)
    out: dict[str, list[float]] = {}
    for mode, mask_np in masks.items():
        n_rows = int(mask_np.shape[0])
        mask_t = torch.from_numpy(mask_np).to(device)
        inp = torch.where(mask_t, torch.full_like(mask_t, MASK_AA_ID, dtype=torch.long), tgt.expand(n_rows, ln))
        valid = torch.ones((n_rows, ln), dtype=torch.bool, device=device)
        sel = mask_t & score_t.unsqueeze(0)
        tg_sel = tgt.expand(n_rows, ln)[sel]
        for cond in CONDITIONINGS:
            kwargs: dict[str, Any] = {}
            if cond == "structure_3d_conditioned":
                kwargs = {
                    "coords_ncaco": ncaco_t.unsqueeze(0).expand(n_rows, ln, 4, 3),
                    "coords_xyz": ncaco_t[:, 1, :].unsqueeze(0).expand(n_rows, ln, 3),
                    "struct_mask": struct_t.unsqueeze(0).expand(n_rows, ln),
                }
            with ac:
                logits = model(inp, valid, **kwargs).aa_logits
            lg = logits[sel].float()
            nll = F.cross_entropy(lg, tg_sel, reduction="sum") if tg_sel.numel() else torch.zeros((), device=device)
            correct = (lg.argmax(dim=-1) == tg_sel).sum() if tg_sel.numel() else torch.zeros((), device=device)
            out[f"{mode}/{cond}"] = [float(nll.item()), float(tg_sel.numel()), float(correct.item())]
    return out


def _aggregate(rows: Sequence[Mapping[str, list[float]]]) -> dict[str, Any]:
    """Set-level perplexity, bits/res and recovery per (mode, conditioning), plus b_ext per mode."""
    res: dict[str, Any] = {}
    for mode in MODES:
        block: dict[str, Any] = {}
        for cond in CONDITIONINGS:
            key = f"{mode}/{cond}"
            stats = np.asarray([r[key] for r in rows if r[key][1] > 0], dtype=np.float64)
            nll_sum, n_tok, n_ok = stats.sum(axis=0)
            mean_nll = nll_sum / n_tok
            block[cond] = {
                "n_chains_scored": int(stats.shape[0]),
                "n_residues_scored": int(n_tok),
                "perplexity": float(math.exp(mean_nll)),
                "cross_entropy_bits_per_res": float(mean_nll / LN2),
                "recovery_median_over_chains": float(np.median(stats[:, 2] / stats[:, 1])),
                "recovery_residue_pooled": float(n_ok / n_tok),
            }
        block["b_ext_3d_bits"] = (
            block["pure_sequence_b_ext_0"]["cross_entropy_bits_per_res"]
            - block["structure_3d_conditioned"]["cross_entropy_bits_per_res"]
        )
        res[mode] = block
    return res


def evaluate_cath42(
    model: PanModalArenaModel,
    cath_dir: Path | None,
    *,
    track: str,
    shield_manifest: Path | None,
    batch_size: int = 32,
    precision: str = "bf16",
) -> dict[str, Any]:
    """All-rank evaluation of the CATH 4.2 test set and its short / single-chain subsets."""
    del batch_size  # one chain per forward (MLM draws batched), independent of the CLI batch size
    if cath_dir is None:
        raise FileNotFoundError("cath42 needs --cath42-dir")
    if not model.spec.supports_3d_conditioning:
        raise ValueError(f"{model.spec.arch_family} has no 3D reader; CATH 4.2 structure conditioning is undefined")
    if model.spec.arch_family in ("sota_prosst_saprot", "sota_dplm2_esm3"):
        raise ValueError("cath42 protocol is defined for continuous SE(3) readers, not discrete 3Di-token inputs")
    ctx = resolve_eval_dist_context()
    chains = load_cath42_test_chains(Path(cath_dir))
    subsets = {"all": list(range(len(chains))), **load_cath42_subset_indices(Path(cath_dir), chains)}
    was_training = model.training
    model.eval()
    try:
        mine = lpt_partition_indices([float(len(c["sequence"])) ** 2 for c in chains], ctx.rank, ctx.world_size)
        local = [(i, _score_chain(model, chains[i], i, precision=precision)) for i in mine]
    finally:
        if was_training:
            model.train()
    rows = [r for _, r in gather_indexed_objects(local, is_distributed=ctx.is_distributed)]
    return {
        "benchmark": "CATH 4.2 (Ingraham et al. 2019 chain_set_splits.json test split)",
        "protocol": __doc__,
        "leakage_certification": leakage_certification(track, shield_manifest),
        "subset_counts": {k: len(v) for k, v in subsets.items()},
        "published_subset_counts": dict(PUBLISHED_TEST_COUNTS),
        "by_subset": {name: _aggregate([rows[i] for i in idx]) for name, idx in subsets.items()},
    }


__all__ = [
    "PUBLISHED_TEST_COUNTS",
    "evaluate_cath42",
    "leakage_certification",
    "load_cath42_subset_indices",
    "load_cath42_test_chains",
    "stage_config",
]
