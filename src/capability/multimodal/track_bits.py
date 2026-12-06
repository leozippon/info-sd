"""Multimodal conditional output-track information Delta h(X | S) = H_0(X) - H_theta(X | S).

Implements the exact chain-rule decomposition from ``docs/foundational-plm-theory.md``
(Lines 54-61 & Sections VI.2.4 / VI.3):
    K(S, X, F) = K(S) + K(X | S) + K(F | S, X)
where S = AA sequence and X = discrete 3D structure track.

Crucial statistical invariants enforced throughout:
  1. H_0(X) is STRICTLY the empirical marginal token entropy
         H_0(X) = -sum_{v in V_X} p_ref(v) log_2 p_ref(v)
     measured on natural reference structures in that model's discrete structure codebook.
     The uniform upper bound log_2(|V_X|) is reported separately ONLY as
     ``H_uniform_codebook_bits`` and is NEVER substituted for H_0(X).
  2. Conditioning is strictly on the unmasked ground-truth AA sequence S so shared mutual
     information I(S; X) is never double-counted with sequence-side Delta h(S).
  3. Eq. (3b) scalar temperature scaling decomposes
         H_theta(X | S) = H_cal(X | S) + Delta_cal(X | S),   Delta_cal >= 0
     across arbitrary discrete codebook sizes (V = 20, 4096, 8192) as well as factorized
     binary LFQ heads (dplm2-bit-650m: 13 x 2 bits). If calibration is skipped,
     ``Delta_cal_X_given_S_bits`` stays strictly ``None`` (zero proxy fallbacks).
"""
from __future__ import annotations

import contextlib
import json
import math
import tarfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..open_model_audit.cohort import Paired3DRecord, atomic_write_json_with_sha256
from ..open_model_audit.metrics import (
    DEFAULT_LOO_PROBES,
    DEFAULT_MDM_STRATA,
    DEFAULT_MLM15_DRAWS,
    deterministic_fixed_rate_mask,
    deterministic_loo_positions,
    deterministic_mdm_stratum_mask,
)
from ..supply_demand.objectives import prepare_ar_batch
from ..supply_demand.spec import assert_no_forbidden_infra_strings
from .data import PackedMultimodalStore
from .model import MultiTrackProteinTransformer
from .spec import LN2, VOCAB_3DI

MULTIMODAL_TRACK_BITS_SCHEMA = "multimodal_output_track_bits_v1"
CODEBOOK_HISTOGRAM_SCHEMA = "multimodal_structure_codebook_histogram_v1"
ESM3_STRUCT_CODEBOOK_SIZE = 4096
ESM3_STRUCT_MASK_TOKEN_ID = 4096
DPLM2_STRUCT_CODEBOOK_SIZE = 8192


# --------------------------------------------------------------------------- #
# 1. Empirical Marginal Codebook Entropy H_0(X) (NEVER uniform log_2 |V_X|)
# --------------------------------------------------------------------------- #


def compute_empirical_codebook_entropy_from_counts(
    counts: np.ndarray | Sequence[int],
    *,
    reference_source: str,
    n_ref_domains: int | None = None,
) -> dict[str, Any]:
    """Compute exact empirical marginal token entropy H_0(X) from codebook frequency counts.

    Reports ``H_uniform_codebook_bits = log_2(|V_X|)`` separately ONLY; ``H0_empirical_bits``
    is strictly the empirical marginal entropy ``-sum_v p_hat(v) log_2 p_hat(v)``.
    """
    cnt = np.asarray(counts, dtype=np.int64).reshape(-1)
    codebook_size = int(cnt.size)
    if codebook_size < 2:
        raise ValueError(f"codebook_size must be >= 2, got {codebook_size}")
    if bool((cnt < 0).any()):
        raise ValueError("Codebook counts must be non-negative")
    n_total = int(cnt.sum())
    if n_total <= 0:
        raise ValueError("Cannot compute empirical H_0(X) from zero reference tokens")

    nonzero = cnt[cnt > 0].astype(np.float64)
    probs = nonzero / float(n_total)
    h0_emp = float(-(probs * np.log2(probs)).sum())
    h_unif = float(math.log2(float(codebook_size)))
    n_active = int(nonzero.size)
    # Miller-Madow first-order finite-sample bias estimate: (K - 1) / (2 * N * ln 2)
    mm_corr = float(max(0, n_active - 1)) / (2.0 * float(n_total) * LN2)
    h0_mm = float(min(h_unif, h0_emp + mm_corr))

    return {
        "schema": CODEBOOK_HISTOGRAM_SCHEMA,
        "codebook_size": codebook_size,
        "reference_source": str(reference_source),
        "n_ref_domains": None if n_ref_domains is None else int(n_ref_domains),
        "n_ref_tokens": n_total,
        "n_active_codes": n_active,
        "codebook_utilization": float(n_active / float(codebook_size)),
        "H0_empirical_bits": h0_emp,
        "H0_miller_madow_bits": h0_mm,
        "miller_madow_correction_bits": mm_corr,
        "H_uniform_codebook_bits": h_unif,
        "codebook_nonuniformity_bits": float(max(0.0, h_unif - h0_emp)),
    }


def compute_empirical_codebook_entropy(
    token_ids: np.ndarray | Sequence[int],
    codebook_size: int,
    *,
    reference_source: str,
    n_ref_domains: int | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Validate discrete structure token IDs in ``[0, codebook_size)`` and compute H_0(X)."""
    v_size = int(codebook_size)
    if v_size < 2:
        raise ValueError(f"codebook_size must be >= 2, got {codebook_size}")
    arr = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Cannot compute empirical H_0(X) from empty token_ids")
    min_id = int(arr.min())
    max_id = int(arr.max())
    if min_id < 0 or max_id >= v_size:
        raise ValueError(
            f"Structure token IDs out of codebook bounds [0, {v_size}): min={min_id}, max={max_id}"
        )
    counts = np.bincount(arr, minlength=v_size).astype(np.int64)
    stats = compute_empirical_codebook_entropy_from_counts(
        counts,
        reference_source=reference_source,
        n_ref_domains=n_ref_domains,
    )
    return stats, counts


def save_codebook_histogram(
    path: Path | str,
    h0_stats: Mapping[str, Any],
    counts: np.ndarray | Sequence[int],
    *,
    tokenizer_id: str,
) -> Path:
    """Persist empirical codebook counts + H_0(X) metadata with SHA-256 sidecar."""
    cnt_list = [int(x) for x in np.asarray(counts, dtype=np.int64).reshape(-1).tolist()]
    payload = {
        **dict(h0_stats),
        "tokenizer_id": str(tokenizer_id),
        "counts": cnt_list,
    }
    assert_no_forbidden_infra_strings(payload, label="codebook_histogram")
    out_path = Path(path)
    atomic_write_json_with_sha256(out_path, payload)
    return out_path


def load_codebook_histogram(
    path: Path | str,
    *,
    expected_codebook_size: int | None = None,
) -> dict[str, Any]:
    """Load persisted codebook histogram JSON and recompute exact H_0(X) stats."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "counts" not in raw:
        raise ValueError(f"Invalid codebook histogram file: {path}")
    counts = np.asarray(raw["counts"], dtype=np.int64).reshape(-1)
    if expected_codebook_size is not None and int(counts.size) != int(expected_codebook_size):
        raise ValueError(
            f"Codebook histogram size mismatch in {path}: got {counts.size}, expected {expected_codebook_size}"
        )
    stats = compute_empirical_codebook_entropy_from_counts(
        counts,
        reference_source=str(raw.get("reference_source", f"histogram:{Path(path).name}")),
        n_ref_domains=raw.get("n_ref_domains"),
    )
    if "tokenizer_id" in raw:
        stats["tokenizer_id"] = str(raw["tokenizer_id"])
    return stats


# --------------------------------------------------------------------------- #
# 2. General Eq. (3b) Temperature Scaling (Arbitrary V & Factorized LFQ Bits)
# --------------------------------------------------------------------------- #


def _code_indices_to_bits_01(code_indices: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Convert integer code indices ``0..(2^n_bits - 1)`` -> big-endian ``{0, 1}`` bits ``(..., n_bits)``."""
    safe = code_indices.to(dtype=torch.long)
    if bool(((safe < 0) | (safe >= (1 << n_bits))).any().item()):
        raise ValueError(f"Code indices out of [0, {1 << n_bits}) range for {n_bits}-bit LFQ")
    shifts = torch.arange(n_bits - 1, -1, -1, device=safe.device, dtype=torch.long)
    return ((safe.unsqueeze(-1) >> shifts) & 1).to(dtype=torch.long)


@torch.no_grad()
def compute_general_temperature_calibrated_bits(
    logits: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    weights: torch.Tensor | np.ndarray | None = None,
    *,
    log_t_bounds: tuple[float, float] = (-4.0, 6.0),
    n_iter: int = 40,
    chunk_size: int = 2048,
    factorized_bits: bool = False,
    eval_device: torch.device | str | None = None,
) -> dict[str, float]:
    """Eq. (3b) scalar temperature scaling on structure head logits in ``bits/res``.

    Supports:
      - Standard discrete codebook heads: ``logits`` shape ``(N, V)`` with ``targets`` ``(N,)`` in ``[0, V)``.
      - Factorized binary LFQ heads (``factorized_bits=True``, e.g. ``dplm2-bit-650m``):
        ``logits`` shape ``(N, B, 2)`` and ``targets`` shape ``(N, B)`` in ``{0, 1}`` (or ``(N,)`` code
        indices in ``[0, 2^B)``). Because scaling each bit logit by ``1/T`` yields
        ``sum_b log Z_b(T) = log sum_c exp(sum_b z_{b, c_b} / T)``, this is mathematically
        identical to scaling the induced ``2^B``-class factorized logits by ``1/T``.
    """
    z_in = (
        logits.detach()
        if isinstance(logits, torch.Tensor)
        else torch.as_tensor(logits)
    )
    y_in = (
        targets.detach().long()
        if isinstance(targets, torch.Tensor)
        else torch.as_tensor(targets, dtype=torch.long)
    )

    if factorized_bits:
        if z_in.ndim != 3 or z_in.shape[-1] != 2:
            raise ValueError(f"factorized_bits=True requires logits shape (N, B, 2), got {tuple(z_in.shape)}")
        n_pos, n_bits, _ = z_in.shape
        if y_in.ndim == 1:
            if y_in.shape[0] != n_pos:
                raise ValueError(f"targets len {y_in.shape[0]} != logits rows {n_pos}")
            y_bits = _code_indices_to_bits_01(y_in, n_bits)
        elif y_in.ndim == 2 and y_in.shape == (n_pos, n_bits):
            if bool(((y_in < 0) | (y_in > 1)).any().item()):
                raise ValueError("Binary bit targets must be strictly in {0, 1}")
            y_bits = y_in
        else:
            raise ValueError(f"Unexpected targets shape {tuple(y_in.shape)} for logits {tuple(z_in.shape)}")
    else:
        if z_in.ndim != 2:
            raise ValueError(f"Expected logits shape (N, V), got {tuple(z_in.shape)}")
        n_pos, vocab_size = z_in.shape
        y_flat = y_in.reshape(-1)
        if y_flat.shape[0] != n_pos:
            raise ValueError(f"targets len {y_flat.shape[0]} != logits rows {n_pos}")
        if n_pos > 0 and bool(((y_flat < 0) | (y_flat >= vocab_size)).any().item()):
            raise ValueError(f"targets out of range [0, {vocab_size})")

    if n_pos == 0:
        raise ValueError("Cannot run Eq. (3b) temperature calibration on zero positions")

    if weights is not None:
        w = (
            weights.detach().to(dtype=torch.float64)
            if isinstance(weights, torch.Tensor)
            else torch.as_tensor(weights, dtype=torch.float64)
        ).reshape(-1)
        if w.shape[0] != n_pos:
            raise ValueError(f"weights len {w.shape[0]} != n_pos {n_pos}")
        if bool((w < 0).any().item()):
            raise ValueError("weights must be non-negative")
        w_sum = float(w.sum().item())
        if w_sum <= 0.0 or not math.isfinite(w_sum):
            raise ValueError(f"Sum of weights must be finite and positive, got {w_sum}")
        w_norm = w / w_sum
    else:
        w_norm = None

    eff_dev = torch.device(eval_device) if eval_device is not None else z_in.device
    if w_norm is not None:
        w_norm = w_norm.to(device=eff_dev)
    step = max(1, int(chunk_size))

    def _bits_at_log_t(log_t: float) -> float:
        inv_t = math.exp(-float(log_t))
        acc = 0.0
        for start in range(0, n_pos, step):
            stop = min(n_pos, start + step)
            zc = z_in[start:stop].to(device=eff_dev, dtype=torch.float32)
            if not bool(torch.isfinite(zc).all().item()):
                raise ValueError("Non-finite logits encountered during Eq. (3b) temperature scaling")
            # Per-row shift invariance for numerical stability across extreme temperatures
            zc = zc - zc.max(dim=-1, keepdim=True).values
            if factorized_bits:
                yb = y_bits[start:stop].to(device=eff_dev)
                # Sum CE across all B bits per residue -> exact bits per residue
                ce_b = F.cross_entropy(
                    (zc * inv_t).reshape(-1, 2),
                    yb.reshape(-1),
                    reduction="none",
                ).reshape(stop - start, -1).to(torch.float64).sum(dim=-1)
            else:
                yt = y_flat[start:stop].to(device=eff_dev)
                ce_b = F.cross_entropy(zc * inv_t, yt, reduction="none").to(torch.float64)
            if w_norm is not None:
                acc += float((ce_b * w_norm[start:stop]).sum().item())
            else:
                acc += float(ce_b.sum().item()) / float(n_pos)
        return float(acc / LN2)

    raw_bits = _bits_at_log_t(0.0)
    a, b = float(log_t_bounds[0]), float(log_t_bounds[1])
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc = _bits_at_log_t(c)
    fd = _bits_at_log_t(d)
    for _ in range(int(n_iter)):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = _bits_at_log_t(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = _bits_at_log_t(d)

    best_log_t = 0.5 * (a + b)
    cand_bits = _bits_at_log_t(best_log_t)
    if cand_bits < raw_bits:
        cal_bits = cand_bits
        opt_t = math.exp(best_log_t)
    else:
        cal_bits = raw_bits
        opt_t = 1.0

    return {
        "raw_bits_per_res": float(raw_bits),
        "calibrated_bits_per_res": float(cal_bits),
        "optimal_temperature": float(opt_t),
        "Delta_cal_bits": float(max(0.0, raw_bits - cal_bits)),
        "n_scored_positions": int(n_pos),
    }


class _ReservoirCalibrationBuffer:
    """Memory-bounded deterministic reservoir sampler for arbitrary-V structure logits."""

    def __init__(
        self,
        max_positions: int | None,
        *,
        seed: int = 20261129,
        logits_dtype: torch.dtype = torch.float16,
    ) -> None:
        self.max_positions = None if max_positions is None else max(1, int(max_positions))
        self.rng = np.random.default_rng(int(seed))
        self.logits_dtype = logits_dtype
        self._logits: torch.Tensor | None = None
        self._targets: torch.Tensor | None = None
        self._weights: torch.Tensor | None = None
        self._filled = 0
        self.total_seen = 0
        self._chunks_z: list[torch.Tensor] = []
        self._chunks_y: list[torch.Tensor] = []
        self._chunks_w: list[torch.Tensor] = []

    def add(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        n = int(targets.shape[0])
        if n == 0:
            return
        z_cpu = logits.detach().to(device="cpu", dtype=self.logits_dtype)
        y_cpu = targets.detach().to(device="cpu", dtype=torch.long)
        w_cpu = weights.detach().to(device="cpu", dtype=torch.float64)

        if self.max_positions is None:
            self._chunks_z.append(z_cpu)
            self._chunks_y.append(y_cpu)
            self._chunks_w.append(w_cpu)
            self.total_seen += n
            self._filled += n
            return

        if self._logits is None:
            self._logits = torch.empty((self.max_positions, *z_cpu.shape[1:]), dtype=self.logits_dtype)
            self._targets = torch.empty((self.max_positions, *y_cpu.shape[1:]), dtype=torch.long)
            self._weights = torch.empty((self.max_positions,), dtype=torch.float64)

        assert self._targets is not None and self._weights is not None
        for i in range(n):
            self.total_seen += 1
            if self._filled < self.max_positions:
                slot = self._filled
                self._filled += 1
            else:
                j = int(self.rng.integers(0, self.total_seen))
                if j >= self.max_positions:
                    continue
                slot = j
            self._logits[slot] = z_cpu[i]
            self._targets[slot] = y_cpu[i]
            self._weights[slot] = w_cpu[i]

    def finalize(self) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, float]:
        if self.total_seen == 0:
            return None, None, None, 0.0
        if self.max_positions is None:
            return (
                torch.cat(self._chunks_z, dim=0),
                torch.cat(self._chunks_y, dim=0),
                torch.cat(self._chunks_w, dim=0),
                1.0,
            )
        assert self._logits is not None and self._targets is not None and self._weights is not None
        cov = float(self._filled) / float(self.total_seen)
        return (
            self._logits[: self._filled],
            self._targets[: self._filled],
            self._weights[: self._filled],
            cov,
        )


# --------------------------------------------------------------------------- #
# 3. Chain-Rule Aggregation Helpers (No Double-Counting, Zero Proxy Fallbacks)
# --------------------------------------------------------------------------- #


def build_conditional_track_metrics(
    *,
    h_theta_bits: float,
    h0_stats: Mapping[str, Any],
    cal_res: Mapping[str, float] | None = None,
    cal_coverage_fraction: float | None = None,
    token_accuracy: float | None = None,
    n_sequences: int | None = None,
    total_residues: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble standardized conditional structure output-track metrics Delta h(X | S)."""
    h0_emp = float(h0_stats["H0_empirical_bits"])
    h_unif = float(h0_stats["H_uniform_codebook_bits"])
    h_raw = float(h_theta_bits)
    dh_raw = float(h0_emp - h_raw)

    if cal_res is not None:
        d_cal = float(cal_res["Delta_cal_bits"])
        cov = 1.0 if cal_coverage_fraction is None else float(cal_coverage_fraction)
        # Preserve exact Eq. (3b) conservation H_theta = H_cal + Delta_cal (immune to fp16 logit quantization or subsampling)
        h_cal = float(h_raw - d_cal)
        dh_cal = float(h0_emp - h_cal)
        opt_t: float | None = float(cal_res["optimal_temperature"])
        cal_meta: dict[str, Any] | None = {
            "raw_sample_bits_per_res": float(cal_res["raw_bits_per_res"]),
            "calibrated_sample_bits_per_res": float(cal_res["calibrated_bits_per_res"]),
            "optimal_temperature": opt_t,
            "Delta_cal_bits": d_cal,
            "n_scored_positions": int(cal_res["n_scored_positions"]),
            "coverage_fraction": cov,
        }
    else:
        # Strictly NEVER proxy missing Delta_cal!
        d_cal = None
        h_cal = None
        dh_cal = None
        opt_t = None
        cal_meta = None

    out: dict[str, Any] = {
        "H0_empirical_bits": h0_emp,
        "H0_miller_madow_bits": float(h0_stats["H0_miller_madow_bits"]),
        "H_uniform_codebook_bits": h_unif,
        "H_theta_X_given_S_bits": h_raw,
        "H_theta_X_given_S_cal_bits": h_cal,
        "Delta_cal_X_given_S_bits": d_cal,
        "optimal_temperature": opt_t,
        "delta_h_X_given_S_bits": dh_raw,
        "delta_h_X_given_S_cal_bits": dh_cal,
        "delta_h_X_given_S_miller_madow_bits": float(float(h0_stats["H0_miller_madow_bits"]) - h_raw),
        "token_accuracy": None if token_accuracy is None else float(token_accuracy),
        "n_sequences": None if n_sequences is None else int(n_sequences),
        "total_residues": None if total_residues is None else int(total_residues),
        "temperature_calibration": cal_meta,
    }
    if extra:
        out.update(dict(extra))
    return out


def compute_joint_track_bits(
    delta_h_S: float | None,
    delta_h_X_given_S: float | None,
    *,
    delta_h_S_cal: float | None = None,
    delta_h_X_given_S_cal: float | None = None,
) -> dict[str, float | None]:
    """Compute exact chain-rule joint bits Delta h(S, X) = Delta h(S) + Delta h(X | S)."""
    dh_joint = (
        float(delta_h_S) + float(delta_h_X_given_S)
        if (delta_h_S is not None and delta_h_X_given_S is not None)
        else None
    )
    dh_joint_cal = (
        float(delta_h_S_cal) + float(delta_h_X_given_S_cal)
        if (delta_h_S_cal is not None and delta_h_X_given_S_cal is not None)
        else None
    )
    return {
        "delta_h_S_bits": None if delta_h_S is None else float(delta_h_S),
        "delta_h_X_given_S_bits": None if delta_h_X_given_S is None else float(delta_h_X_given_S),
        "delta_h_S_X_joint_bits": dh_joint,
        "delta_h_S_cal_bits": None if delta_h_S_cal is None else float(delta_h_S_cal),
        "delta_h_X_given_S_cal_bits": (
            None if delta_h_X_given_S_cal is None else float(delta_h_X_given_S_cal)
        ),
        "delta_h_S_X_joint_cal_bits": dh_joint_cal,
    }


# --------------------------------------------------------------------------- #
# 4. Reference Natural Backbone Loader (Optional CATH-S40 Tarball)
# --------------------------------------------------------------------------- #


def sample_cath_s40_reference_backbones(
    cath_pdb_tgz: Path | str,
    *,
    max_domains: int = 1000,
    min_len: int = 50,
    max_len: int = 384,
    seed: int = 20261128,
) -> list[tuple[str, str, np.ndarray]]:
    """Deterministically sample natural CATH-S40 ``(domain_id, sequence, coords_ncaco)`` backbones."""
    from ..unified.wt_backbones_3d import parse_pdb_backbone_lines

    tgz_path = Path(cath_pdb_tgz)
    if not tgz_path.is_file():
        raise FileNotFoundError(f"CATH-S40 PDB tarball not found: {tgz_path}")

    target = int(max_domains)
    rng = np.random.default_rng(int(seed))
    out: list[tuple[str, str, np.ndarray]] = []
    if target > 0:
        with tarfile.open(tgz_path, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            members.sort(key=lambda m: m.name)
            order = rng.permutation(len(members))
            cursor = 0
            batch_size = max(target * 2, 1)
            while len(out) < target and cursor < len(order):
                needed = target - len(out)
                take = min(len(order) - cursor, max(batch_size, needed * 2))
                # Sort the chosen TarInfo entries in ascending archive offset order so
                # tf.extractfile() only seeks forward instead of rewinding the gzip
                # stream from byte 0 on every out-of-order member.
                batch_items = sorted(
                    ((rank, members[int(order[rank])]) for rank in range(cursor, cursor + take)),
                    key=lambda item: (item[1].offset_data, item[1].offset),
                )
                cursor += take

                parsed_batch: list[tuple[int, str, str, np.ndarray]] = []
                for rank, m in batch_items:
                    fh = tf.extractfile(m)
                    if fh is None:
                        continue
                    lines = fh.read().decode("utf-8", errors="ignore").splitlines()
                    parsed = parse_pdb_backbone_lines(lines)
                    if parsed is None:
                        continue
                    seq, coords = parsed[0], parsed[1]
                    L = len(seq)
                    if L == 0 or not (int(min_len) <= L <= int(max_len)):
                        continue
                    if not bool(np.isfinite(coords).all()):
                        continue
                    dom_id = Path(m.name).stem
                    if dom_id.endswith(".pdb"):
                        dom_id = dom_id[:-4]
                    parsed_batch.append((rank, dom_id, seq, coords.astype(np.float32, copy=False)))

                parsed_batch.sort(key=lambda item: item[0])
                for _rank, dom_id, seq, coords in parsed_batch[:needed]:
                    out.append((dom_id, seq, coords))
                batch_size = max(batch_size * 2, needed * 2)
    if not out:
        raise RuntimeError(f"No valid natural backbones parsed from {tgz_path}")
    return out


# --------------------------------------------------------------------------- #
# 5. Family 1: Controlled joint_to_seq Checkpoints (20-token Foldseek 3Di)
# --------------------------------------------------------------------------- #


def _eval_autocast(device: torch.device, precision: str) -> Any:
    if precision == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def _eval_joint_to_seq_split_3di(
    model: MultiTrackProteinTransformer,
    store: PackedMultimodalStore,
    *,
    h0_stats: Mapping[str, Any],
    indices: np.ndarray | None = None,
    batch_size: int = 64,
    precision: str = "bf16",
    eval_temperature_calibration: bool = True,
    max_calibration_positions: int | None = 65_536,
    eval_seed: int = 20261129,
) -> dict[str, Any]:
    """Evaluate Foldseek 3Di ``struct_3di_head`` conditioned strictly on unmasked AA sequence S."""
    if not model.has_struct_heads or model.struct_3di_head is None:
        raise ValueError("Model must have struct_3di_head (mode='joint_to_seq')")
    if store.n_sequences == 0:
        raise ValueError("Cannot evaluate empty PackedMultimodalStore")

    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    autocast_ctx = _eval_autocast(device, precision)

    if indices is None:
        idx_all = np.arange(store.n_sequences, dtype=np.int64)
    else:
        idx_all = np.asarray(indices, dtype=np.int64).reshape(-1)
    # Sort by length for tight padding
    idx_sorted = idx_all[np.argsort(store.lengths[idx_all], kind="mergesort")]

    total_bits = 0.0
    total_correct = 0.0
    total_tokens = 0
    cal_buf = (
        _ReservoirCalibrationBuffer(
            max_positions=max_calibration_positions,
            seed=eval_seed,
            logits_dtype=torch.float16,
        )
        if eval_temperature_calibration
        else None
    )

    try:
        for start in range(0, idx_sorted.size, max(1, int(batch_size))):
            batch_idx = idx_sorted[start : start + int(batch_size)]
            batch = store.collate_indices(batch_idx, device=device, pad_to_multiple=8)
            tokens = batch["aa_tokens"]
            lengths = batch["lengths"]
            s_targets = batch["struct_tokens"]
            bsz, max_len = tokens.shape
            pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < lengths.unsqueeze(1)
            struct_absent = torch.zeros((bsz,), dtype=torch.bool, device=device)

            if model.is_causal:
                prep = prepare_ar_batch(tokens, lengths)
                inp_ids = prep.input_ids
                inp_mask = prep.attention_mask
            else:
                inp_ids = tokens
                inp_mask = valid

            with autocast_ctx:
                out = model.forward_multimodal(
                    inp_ids,
                    inp_mask,
                    struct_tokens=None,
                    geom_feats=None,
                    cb_coords=None,
                    cb_mask=None,
                    struct_present=struct_absent,
                    right_padded=True,
                    return_struct_heads=True,
                )
            assert out.struct_3di_logits is not None
            logits_3di = out.struct_3di_logits.float()
            safe_s = torch.where(valid, s_targets, torch.zeros_like(s_targets))
            ce_bits = F.cross_entropy(logits_3di.transpose(1, 2), safe_s, reduction="none").to(torch.float64) / LN2
            total_bits += float(torch.where(valid, ce_bits, torch.zeros_like(ce_bits)).sum().item())
            preds = logits_3di.argmax(dim=-1)
            total_correct += float(((preds == safe_s) & valid).sum().item())
            total_tokens += int(valid.sum().item())

            if cal_buf is not None:
                sel_z = logits_3di[valid]
                sel_y = safe_s[valid]
                sel_w = torch.ones((sel_y.numel(),), dtype=torch.float64, device=device)
                cal_buf.add(sel_z, sel_y, sel_w)
    finally:
        if was_training:
            model.train()

    h_theta = float(total_bits / float(max(1, total_tokens)))
    acc = float(total_correct / float(max(1, total_tokens)))

    cal_res: dict[str, float] | None = None
    cal_cov: float | None = None
    if cal_buf is not None:
        z_cal, y_cal, w_cal, cal_cov = cal_buf.finalize()
        if z_cal is not None and y_cal is not None and w_cal is not None:
            cal_res = compute_general_temperature_calibrated_bits(
                z_cal, y_cal, weights=w_cal, eval_device=device
            )

    return build_conditional_track_metrics(
        h_theta_bits=h_theta,
        h0_stats=h0_stats,
        cal_res=cal_res,
        cal_coverage_fraction=cal_cov,
        token_accuracy=acc,
        n_sequences=int(idx_sorted.size),
        total_residues=total_tokens,
        extra={
            "conditioning": "unmasked_sequence_AR_bos_shifted" if model.is_causal else "unmasked_sequence_bidirectional",
            "eval_wall_sec": float(time.perf_counter() - t0),
        },
    )


@torch.no_grad()
def evaluate_joint_to_seq_structure_track(
    model: MultiTrackProteinTransformer,
    *,
    unseen_fold_store: PackedMultimodalStore,
    train_store: PackedMultimodalStore,
    unseen_homolog_store: PackedMultimodalStore | None = None,
    ref_h0_store: PackedMultimodalStore | None = None,
    max_train_domains: int | None = 2048,
    batch_size: int = 64,
    precision: str = "bf16",
    eval_temperature_calibration: bool = True,
    max_calibration_positions: int | None = 65_536,
    eval_seed: int = 20261129,
    sequence_delta_h_by_split: Mapping[str, Mapping[str, float | None]] | None = None,
) -> dict[str, Any]:
    """Full 2-tier/3-tier Delta h(X | S) + Delta_cal(X | S) + joint Delta h(S, X) for ``joint_to_seq``."""
    t0 = time.perf_counter()
    h0_src = ref_h0_store if ref_h0_store is not None else train_store
    h0_stats, _ = compute_empirical_codebook_entropy(
        h0_src.three_di_flat,
        VOCAB_3DI,
        reference_source="multimodal_3d_train_foldseek_3di" if ref_h0_store is None else "custom_ref_foldseek_3di",
        n_ref_domains=h0_src.n_sequences,
    )

    # Deterministic train subset if capped
    if max_train_domains is not None and int(max_train_domains) > 0 and train_store.n_sequences > int(max_train_domains):
        rng = np.random.default_rng(int(eval_seed) + 41)
        train_idx = np.sort(rng.choice(train_store.n_sequences, size=int(max_train_domains), replace=False))
    else:
        train_idx = None

    splits_out: dict[str, dict[str, Any]] = {
        "unseen_fold": _eval_joint_to_seq_split_3di(
            model,
            unseen_fold_store,
            h0_stats=h0_stats,
            batch_size=batch_size,
            precision=precision,
            eval_temperature_calibration=eval_temperature_calibration,
            max_calibration_positions=max_calibration_positions,
            eval_seed=eval_seed + 1,
        ),
        "train": _eval_joint_to_seq_split_3di(
            model,
            train_store,
            h0_stats=h0_stats,
            indices=train_idx,
            batch_size=batch_size,
            precision=precision,
            eval_temperature_calibration=eval_temperature_calibration,
            max_calibration_positions=max_calibration_positions,
            eval_seed=eval_seed + 2,
        ),
    }
    if unseen_homolog_store is not None:
        splits_out["unseen_homolog"] = _eval_joint_to_seq_split_3di(
            model,
            unseen_homolog_store,
            h0_stats=h0_stats,
            batch_size=batch_size,
            precision=precision,
            eval_temperature_calibration=eval_temperature_calibration,
            max_calibration_positions=max_calibration_positions,
            eval_seed=eval_seed + 3,
        )

    h0_emp = float(h0_stats["H0_empirical_bits"])
    h_uf = float(splits_out["unseen_fold"]["H_theta_X_given_S_bits"])
    h_tr = float(splits_out["train"]["H_theta_X_given_S_bits"])
    dh_univ = float(h0_emp - h_uf)
    dh_total = float(h0_emp - h_tr)
    dh_res_2tier = float(h_uf - h_tr)

    decomp: dict[str, Any] = {
        "H0_empirical_bits": h0_emp,
        "H_uniform_codebook_bits": float(h0_stats["H_uniform_codebook_bits"]),
        "H_unseen_fold_X_given_S": h_uf,
        "H_train_X_given_S": h_tr,
        "delta_h_univ_X_given_S": dh_univ,
        "delta_h_univ_X_given_S_cal": splits_out["unseen_fold"]["delta_h_X_given_S_cal_bits"],
        "Delta_cal_unseen_fold_X_given_S": splits_out["unseen_fold"]["Delta_cal_X_given_S_bits"],
        "Delta_cal_train_X_given_S": splits_out["train"]["Delta_cal_X_given_S_bits"],
        "delta_h_res_2tier_X_given_S": dh_res_2tier,
        "delta_h_total_train_X_given_S": dh_total,
    }
    if "unseen_homolog" in splits_out:
        h_uh = float(splits_out["unseen_homolog"]["H_theta_X_given_S_bits"])
        dh_spec = float(h_uf - h_uh)
        dh_res = float(h_uh - h_tr)
        decomp.update(
            {
                "tier_mode": "3_tier",
                "H_unseen_homolog_X_given_S": h_uh,
                "Delta_cal_unseen_homolog_X_given_S": splits_out["unseen_homolog"]["Delta_cal_X_given_S_bits"],
                "delta_h_spec_X_given_S": dh_spec,
                "delta_h_res_X_given_S": dh_res,
                "conservation_error": float(abs((dh_univ + dh_spec + dh_res) - dh_total)),
            }
        )
    else:
        decomp.update(
            {
                "tier_mode": "2_tier",
                "delta_h_spec_X_given_S": None,
                "delta_h_res_X_given_S": dh_res_2tier,
                "conservation_error": float(abs((dh_univ + dh_res_2tier) - dh_total)),
            }
        )

    joint_bits: dict[str, dict[str, float | None]] = {}
    if sequence_delta_h_by_split:
        for split_name, sp_res in splits_out.items():
            seq_info = sequence_delta_h_by_split.get(split_name)
            if isinstance(seq_info, Mapping):
                joint_bits[split_name] = compute_joint_track_bits(
                    seq_info.get("delta_h_S_bits"),
                    sp_res["delta_h_X_given_S_bits"],
                    delta_h_S_cal=seq_info.get("delta_h_S_cal_bits"),
                    delta_h_X_given_S_cal=sp_res["delta_h_X_given_S_cal_bits"],
                )

    return {
        "schema": MULTIMODAL_TRACK_BITS_SCHEMA,
        "model_family": "controlled_joint_to_seq",
        "codebook_name": "foldseek_3di",
        "codebook_size": VOCAB_3DI,
        "h0_codebook": h0_stats,
        "splits": splits_out,
        "decomposition": decomp,
        "joint_bits": joint_bits if joint_bits else None,
        "eval_wall_sec": float(time.perf_counter() - t0),
    }


# --------------------------------------------------------------------------- #
# 6. Family 2: Open DPLM-2 Scaling Ladder (8,192 LFQ Codebook + Bit Variant)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_dplm2_structure_track(
    adapter: Any,
    records: Sequence[Paired3DRecord],
    coords_by_key: Mapping[str, np.ndarray],
    *,
    h0_stats: Mapping[str, Any] | None = None,
    ref_coords_list: Sequence[np.ndarray] | None = None,
    ref_source_label: str | None = None,
    n_mdm_strata: int = DEFAULT_MDM_STRATA,
    n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
    n_loo_probes: int = DEFAULT_LOO_PROBES,
    loo_batch_size: int = 8,
    include_all_mask: bool = True,
    eval_temperature_calibration: bool = True,
    max_calibration_positions: int | None = 16_384,
    eval_seed: int = 20261129,
) -> dict[str, Any]:
    """Evaluate DPLM-2 / DPLM-2-Bit structure output track conditioned on unmasked AA sequence S.

    Supports all 4 official checkpoints: ``dplm2-150m``, ``dplm2-650m``, ``dplm2-bit-650m``, ``dplm2-3b``.
    """
    from ..unified.dplm2_adapter import (
        STRUCT_CODEBOOK_SIZE,
        STRUCT_MASK_ID,
        STRUCT_VOCAB_OFFSET,
        _encode_aa_to_ids,
    )

    if not records:
        raise ValueError("Cannot evaluate DPLM-2 structure track on empty records")

    t0 = time.perf_counter()
    is_bit = bool(adapter.spec.is_bit)
    n_bits = int(getattr(adapter.model, "codebook_embed_dim", 13)) if is_bit else 0

    # 1. Encode all target paired 3D structures with DPLM-2 StructTokenizer (0..8191 code indices)
    encoded_items: list[tuple[Paired3DRecord, list[int], list[int], np.ndarray]] = []
    for rec in records:
        coords = coords_by_key[rec.coords_key]
        aa_ids = _encode_aa_to_ids(rec.sequence)
        s_vocab_ids = [int(x) for x in adapter.encode_backbone(coords).tolist()]
        if len(s_vocab_ids) != len(rec.sequence):
            raise ValueError(
                f"DPLM-2 tokenizer length mismatch for {rec.record_id}: {len(s_vocab_ids)} vs {len(rec.sequence)}"
            )
        code_idx = np.asarray([tid - STRUCT_VOCAB_OFFSET for tid in s_vocab_ids], dtype=np.int64)
        if bool(((code_idx < 0) | (code_idx >= STRUCT_CODEBOOK_SIZE)).any()):
            raise ValueError(f"Invalid DPLM-2 struct code index for {rec.record_id}")
        encoded_items.append((rec, aa_ids, s_vocab_ids, code_idx))

    # 2. Compute empirical marginal codebook entropy H_0(X) on natural reference structures
    ref_counts: np.ndarray | None = None
    if h0_stats is None:
        if ref_coords_list is not None and len(ref_coords_list) > 0:
            ref_toks = [
                np.asarray(adapter.encode_backbone(c), dtype=np.int64) - STRUCT_VOCAB_OFFSET
                for c in ref_coords_list
            ]
            h0_resolved, ref_counts = compute_empirical_codebook_entropy(
                np.concatenate(ref_toks, axis=0),
                STRUCT_CODEBOOK_SIZE,
                reference_source=ref_source_label or "cath_s40_natural_reference",
                n_ref_domains=len(ref_toks),
            )
        else:
            nat_items = [item for item in encoded_items if item[0].domain_group == "natural_cath_s40"]
            if nat_items:
                src_items = nat_items
                src_label = ref_source_label or "paired_3d_panel_natural_cath_s40"
            else:
                src_items = encoded_items
                src_label = ref_source_label or "paired_3d_panel_all"
            h0_resolved, ref_counts = compute_empirical_codebook_entropy(
                np.concatenate([it[3] for it in src_items], axis=0),
                STRUCT_CODEBOOK_SIZE,
                reference_source=src_label,
                n_ref_domains=len(src_items),
            )
    else:
        h0_resolved = dict(h0_stats)

    def _eval_subset(sub_items: Sequence[tuple[Paired3DRecord, list[int], list[int], np.ndarray]]) -> dict[str, Any]:
        prepared: list[tuple[torch.Tensor, int, np.ndarray, int]] = []
        for rec, aa_ids, s_vocab_ids, code_idx in sub_items:
            base_paired, half = adapter._build_paired_ids([aa_ids], [s_vocab_ids])
            prepared.append((base_paired, half, code_idx, len(rec.sequence)))

        def _run_mode(mode: str, n_steps: int) -> dict[str, Any]:
            t_m = time.perf_counter()
            total_weighted_bits = 0.0
            total_residues = 0
            total_correct = 0.0
            total_eval_tokens = 0.0
            stratum_w_sum = np.zeros(n_steps, dtype=np.float64)
            stratum_res_sum = np.zeros(n_steps, dtype=np.float64)
            stratum_mf_sum = np.zeros(n_steps, dtype=np.float64)

            cal_buf = (
                _ReservoirCalibrationBuffer(
                    max_positions=max_calibration_positions,
                    seed=eval_seed + (11 if mode == "mdm_16" else (23 if mode == "mlm_15" else 37)),
                    logits_dtype=torch.float32 if is_bit else torch.float16,
                )
                if eval_temperature_calibration
                else None
            )

            with adapter._precision_ctx():
                for seq_i, (base_paired, half, code_idx_np, L) in enumerate(prepared):
                    seq_step_bits: list[float] = []
                    for step in range(n_steps):
                        if mode == "mdm_16":
                            m, _mc, _u = deterministic_mdm_stratum_mask(
                                seq_i, L, stratum=step, n_strata=n_steps, eval_seed=eval_seed
                            )
                            pos = np.flatnonzero(m)
                        elif mode == "mlm_15":
                            m = deterministic_fixed_rate_mask(
                                seq_i, L, draw_idx=step, mask_rate=0.15, eval_seed=eval_seed + 100
                            )
                            pos = np.flatnonzero(m)
                        elif mode == "all_mask":
                            pos = np.arange(L, dtype=np.int64)
                        else:
                            raise ValueError(f"Unsupported DPLM-2 structure eval mode {mode!r}")

                        pos_t = torch.as_tensor(pos, dtype=torch.long, device=adapter.device)
                        inp = base_paired.clone()
                        # Mask ONLY structure half (1 + pos_t); AA half remains 100% UNMASKED!
                        inp[0, 1 + pos_t] = STRUCT_MASK_ID
                        net_out = adapter._forward_paired(inp, single_modality=False)
                        y_code = torch.as_tensor(code_idx_np[pos], dtype=torch.long, device=adapter.device)

                        if is_bit:
                            st_logits = (
                                net_out["struct_logits"][0, 1 + pos_t, :]
                                .reshape(len(pos), n_bits, 2)
                                .float()
                            )
                            y_bits = _code_indices_to_bits_01(y_code, n_bits)
                            ce_bits = (
                                F.cross_entropy(
                                    st_logits.reshape(-1, 2),
                                    y_bits.reshape(-1),
                                    reduction="none",
                                )
                                .reshape(len(pos), n_bits)
                                .to(torch.float64)
                                .sum(dim=-1)
                                / LN2
                            )
                            pred_bits = st_logits.argmax(dim=-1)
                            exact_match = (pred_bits == y_bits).all(dim=-1)
                            total_correct += float(exact_match.sum().item())
                            if cal_buf is not None:
                                w_site = torch.full(
                                    (len(pos),),
                                    float(L) / float(n_steps * len(pos)),
                                    dtype=torch.float64,
                                    device=adapter.device,
                                )
                                cal_buf.add(st_logits, y_bits, w_site)
                        else:
                            st_logits = net_out["logits"][
                                0,
                                1 + pos_t,
                                STRUCT_VOCAB_OFFSET : STRUCT_VOCAB_OFFSET + STRUCT_CODEBOOK_SIZE,
                            ].float()
                            ce_bits = F.cross_entropy(st_logits, y_code, reduction="none").to(torch.float64) / LN2
                            preds = st_logits.argmax(dim=-1)
                            total_correct += float((preds == y_code).sum().item())
                            if cal_buf is not None:
                                w_site = torch.full(
                                    (len(pos),),
                                    float(L) / float(n_steps * len(pos)),
                                    dtype=torch.float64,
                                    device=adapter.device,
                                )
                                cal_buf.add(st_logits, y_code, w_site)

                        h_step = float(ce_bits.mean().item())
                        seq_step_bits.append(h_step)
                        total_eval_tokens += float(len(pos))
                        if mode == "mdm_16":
                            stratum_w_sum[step] += h_step * float(L)
                            stratum_res_sum[step] += float(L)
                            stratum_mf_sum[step] += (float(len(pos)) / float(L)) * float(L)

                    seq_mean = float(np.mean(seq_step_bits))
                    total_weighted_bits += seq_mean * float(L)
                    total_residues += L

            h_theta = float(total_weighted_bits / float(max(1, total_residues)))
            acc = float(total_correct / float(max(1.0, total_eval_tokens)))

            cal_res: dict[str, float] | None = None
            cal_cov: float | None = None
            if cal_buf is not None:
                z_cal, y_cal, w_cal, cal_cov = cal_buf.finalize()
                if z_cal is not None and y_cal is not None and w_cal is not None:
                    cal_res = compute_general_temperature_calibrated_bits(
                        z_cal,
                        y_cal,
                        weights=w_cal,
                        factorized_bits=is_bit,
                        eval_device=adapter.device,
                    )

            extra: dict[str, Any] = {
                "readout": mode,
                "n_steps": int(n_steps),
                "is_factorized_bit_head": is_bit,
                "eval_wall_sec": float(time.perf_counter() - t_m),
            }
            if mode == "mdm_16":
                extra["stratum_curve"] = [
                    {
                        "stratum": int(s),
                        "mean_mask_frac": float(stratum_mf_sum[s] / max(stratum_res_sum[s], 1.0)),
                        "bits_per_res": float(stratum_w_sum[s] / max(stratum_res_sum[s], 1.0)),
                    }
                    for s in range(n_steps)
                ]
            return build_conditional_track_metrics(
                h_theta_bits=h_theta,
                h0_stats=h0_resolved,
                cal_res=cal_res,
                cal_coverage_fraction=cal_cov,
                token_accuracy=acc,
                n_sequences=len(sub_items),
                total_residues=total_residues,
                extra=extra,
            )

        def _run_loo() -> dict[str, Any]:
            t_l = time.perf_counter()
            total_weighted_bits = 0.0
            total_residues = 0
            total_correct = 0.0
            total_eval_tokens = 0.0
            bs = max(1, int(loo_batch_size))
            cal_buf = (
                _ReservoirCalibrationBuffer(
                    max_positions=max_calibration_positions,
                    seed=eval_seed + 51,
                    logits_dtype=torch.float32 if is_bit else torch.float16,
                )
                if eval_temperature_calibration
                else None
            )

            with adapter._precision_ctx():
                for seq_i, (base_paired, _half, code_idx_np, L) in enumerate(prepared):
                    probe_pos = deterministic_loo_positions(
                        seq_i, L, n_probes=int(n_loo_probes), eval_seed=eval_seed + 200
                    )
                    n_p = int(probe_pos.size)
                    ce_list: list[float] = []
                    for st_i in range(0, n_p, bs):
                        chunk = probe_pos[st_i : st_i + bs]
                        cur = int(chunk.size)
                        row_ar = torch.arange(cur, device=adapter.device, dtype=torch.long)
                        tok_idx = torch.as_tensor(1 + chunk, dtype=torch.long, device=adapter.device)
                        inp = base_paired.repeat(cur, 1)
                        # Mask ONLY the single target structure position in each row; AA half & remaining L-1 struct tokens stay intact!
                        inp[row_ar, tok_idx] = STRUCT_MASK_ID
                        net_out = adapter._forward_paired(inp, single_modality=False)
                        y_code = torch.as_tensor(code_idx_np[chunk], dtype=torch.long, device=adapter.device)

                        if is_bit:
                            st_logits = (
                                net_out["struct_logits"][row_ar, tok_idx, :]
                                .reshape(cur, n_bits, 2)
                                .float()
                            )
                            y_bits = _code_indices_to_bits_01(y_code, n_bits)
                            ce_bits = (
                                F.cross_entropy(
                                    st_logits.reshape(-1, 2),
                                    y_bits.reshape(-1),
                                    reduction="none",
                                )
                                .reshape(cur, n_bits)
                                .to(torch.float64)
                                .sum(dim=-1)
                                / LN2
                            )
                            pred_bits = st_logits.argmax(dim=-1)
                            total_correct += float((pred_bits == y_bits).all(dim=-1).sum().item())
                            if cal_buf is not None:
                                w_site = torch.full(
                                    (cur,),
                                    float(L) / float(n_p),
                                    dtype=torch.float64,
                                    device=adapter.device,
                                )
                                cal_buf.add(st_logits, y_bits, w_site)
                        else:
                            st_logits = net_out["logits"][
                                row_ar,
                                tok_idx,
                                STRUCT_VOCAB_OFFSET : STRUCT_VOCAB_OFFSET + STRUCT_CODEBOOK_SIZE,
                            ].float()
                            ce_bits = F.cross_entropy(st_logits, y_code, reduction="none").to(torch.float64) / LN2
                            total_correct += float((st_logits.argmax(dim=-1) == y_code).sum().item())
                            if cal_buf is not None:
                                w_site = torch.full(
                                    (cur,),
                                    float(L) / float(n_p),
                                    dtype=torch.float64,
                                    device=adapter.device,
                                )
                                cal_buf.add(st_logits, y_code, w_site)

                        ce_list.extend(ce_bits.detach().cpu().tolist())
                        total_eval_tokens += float(cur)

                    seq_mean = float(np.mean(ce_list))
                    total_weighted_bits += seq_mean * float(L)
                    total_residues += L

            h_theta = float(total_weighted_bits / float(max(1, total_residues)))
            acc = float(total_correct / float(max(1.0, total_eval_tokens)))

            cal_res: dict[str, float] | None = None
            cal_cov: float | None = None
            if cal_buf is not None:
                z_cal, y_cal, w_cal, cal_cov = cal_buf.finalize()
                if z_cal is not None and y_cal is not None and w_cal is not None:
                    cal_res = compute_general_temperature_calibrated_bits(
                        z_cal,
                        y_cal,
                        weights=w_cal,
                        factorized_bits=is_bit,
                        eval_device=adapter.device,
                    )

            return build_conditional_track_metrics(
                h_theta_bits=h_theta,
                h0_stats=h0_resolved,
                cal_res=cal_res,
                cal_coverage_fraction=cal_cov,
                token_accuracy=acc,
                n_sequences=len(sub_items),
                total_residues=total_residues,
                extra={
                    "readout": "loo",
                    "n_loo_probes": int(n_loo_probes),
                    "is_factorized_bit_head": is_bit,
                    "eval_wall_sec": float(time.perf_counter() - t_l),
                },
            )

        out_modes: dict[str, Any] = {
            "mdm_16": _run_mode("mdm_16", int(n_mdm_strata)),
            "mlm_15": _run_mode("mlm_15", int(n_mlm15_draws)),
        }
        if int(n_loo_probes) > 0:
            out_modes["loo"] = _run_loo()
        if include_all_mask:
            out_modes["all_mask"] = _run_mode("all_mask", 1)
        return out_modes

    by_group: dict[str, list[tuple[Paired3DRecord, list[int], list[int], np.ndarray]]] = defaultdict(list)
    for item in encoded_items:
        by_group[item[0].domain_group].append(item)

    result = {
        "schema": MULTIMODAL_TRACK_BITS_SCHEMA,
        "model_family": "open_dplm2",
        "model_id": str(adapter.arm),
        "is_factorized_bit_head": is_bit,
        "codebook_name": "dplm2_struct_tokenizer_lfq",
        "codebook_size": STRUCT_CODEBOOK_SIZE,
        "h0_codebook": h0_resolved,
        "overall": _eval_subset(encoded_items),
        "by_domain_group": {g: _eval_subset(by_group[g]) for g in sorted(by_group.keys())},
        "eval_wall_sec": float(time.perf_counter() - t0),
    }
    if ref_counts is not None:
        result["_ref_counts"] = ref_counts
    return result


# --------------------------------------------------------------------------- #
# 7. Family 3: Open ESM-3 (4,096 VQ Structure Codebook: MDM-16, MLM-15, LOO)
# --------------------------------------------------------------------------- #


def _esm3_autocast_ctx(model: Any, device: str) -> Any:
    first_param = next(model.parameters(), None)
    if first_param is None:
        return contextlib.nullcontext()
    pdt = first_param.dtype
    dev_type = torch.device(device).type
    if pdt in (torch.bfloat16, torch.float16) and dev_type in ("cuda", "cpu"):
        if dev_type == "cpu" and pdt == torch.float16:
            return contextlib.nullcontext()
        return torch.autocast(device_type=dev_type, dtype=pdt)
    return contextlib.nullcontext()


def _encode_esm3_protein(model: Any, seq: str, coords_ncaco: np.ndarray, *, device: str) -> Any:
    """Encode ``(seq, coords_ncaco)`` into ESM-3 sequence & 4,096-token VQ structure tracks."""
    try:
        from esm.sdk.api import ESMProtein  # type: ignore
    except ImportError:
        ESMProtein = None  # type: ignore[assignment]

    if ESMProtein is None:
        return model.encode((seq, coords_ncaco))

    atom37 = np.full((len(seq), 37, 3), np.nan, dtype=np.float32)
    atom37[:, 0, :] = coords_ncaco[:, 0, :]
    atom37[:, 1, :] = coords_ncaco[:, 1, :]
    atom37[:, 2, :] = coords_ncaco[:, 2, :]
    atom37[:, 4, :] = coords_ncaco[:, 3, :]
    prot = ESMProtein(sequence=seq, coordinates=torch.from_numpy(atom37))
    with _esm3_autocast_ctx(model, device):
        return model.encode(prot)


@torch.no_grad()
def evaluate_esm3_structure_track(
    model: Any,
    records: Sequence[Paired3DRecord],
    coords_by_key: Mapping[str, np.ndarray],
    *,
    model_id: str = "esm3-sm-open-v1",
    device: str = "cuda:0",
    h0_stats: Mapping[str, Any] | None = None,
    ref_backbones: Sequence[tuple[str, str, np.ndarray]] | None = None,
    ref_source_label: str | None = None,
    n_mdm_strata: int = DEFAULT_MDM_STRATA,
    n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
    n_loo_probes: int = DEFAULT_LOO_PROBES,
    loo_batch_size: int = 8,
    include_all_mask: bool = True,
    eval_temperature_calibration: bool = True,
    max_calibration_positions: int | None = 16_384,
    eval_seed: int = 20261129,
) -> dict[str, Any]:
    """Evaluate ESM-3 4,096-token VQ structure output track conditioned on unmasked AA sequence S.

    Computes 16-pt MDM NELBO, MLM-15%, LOO, and optional 1-shot all-mask across paired 3D holdouts
    and de novo backbones, strictly restricting logits to the 4,096 VQ codebook ``[0, 4096)``.
    """
    if not records:
        raise ValueError("Cannot evaluate ESM-3 structure track on empty records")

    t0 = time.perf_counter()
    struct_tok_obj = getattr(getattr(model, "tokenizers", None), "structure", None)
    struct_mask_id = int(getattr(struct_tok_obj, "mask_token_id", ESM3_STRUCT_MASK_TOKEN_ID))
    codebook_size = ESM3_STRUCT_CODEBOOK_SIZE

    encoded_items: list[tuple[Paired3DRecord, torch.Tensor, torch.Tensor, np.ndarray]] = []
    skipped_invalid_total = 0
    for rec in records:
        coords = coords_by_key[rec.coords_key]
        pt = _encode_esm3_protein(model, rec.sequence, coords, device=device)
        seq_t = pt.sequence.to(device)
        struct_t = pt.structure.to(device)
        L = len(rec.sequence)
        res_struct = struct_t[1 : 1 + L].detach().cpu().numpy().astype(np.int64)
        valid_pos = np.flatnonzero((res_struct >= 0) & (res_struct < codebook_size))
        skipped_invalid_total += int(L - valid_pos.size)
        if valid_pos.size == 0:
            raise ValueError(f"ESM-3 produced zero valid codebook tokens for {rec.record_id}")
        encoded_items.append((rec, seq_t, struct_t, valid_pos))

    # Empirical marginal H_0(X) over 4,096 VQ codebook on natural reference structures
    ref_counts: np.ndarray | None = None
    if h0_stats is None:
        if ref_backbones is not None and len(ref_backbones) > 0:
            ref_toks: list[np.ndarray] = []
            for _dom_id, r_seq, r_coords in ref_backbones:
                pt_ref = _encode_esm3_protein(model, r_seq, r_coords, device=device)
                arr = pt_ref.structure[1 : 1 + len(r_seq)].detach().cpu().numpy().astype(np.int64)
                arr = arr[(arr >= 0) & (arr < codebook_size)]
                if arr.size > 0:
                    ref_toks.append(arr)
            h0_resolved, ref_counts = compute_empirical_codebook_entropy(
                np.concatenate(ref_toks, axis=0),
                codebook_size,
                reference_source=ref_source_label or "cath_s40_natural_reference",
                n_ref_domains=len(ref_toks),
            )
        else:
            nat_items = [it for it in encoded_items if it[0].domain_group == "natural_cath_s40"]
            src_items = nat_items if nat_items else encoded_items
            src_label = ref_source_label or (
                "paired_3d_panel_natural_cath_s40" if nat_items else "paired_3d_panel_all"
            )
            toks_list = []
            for rec, _st, struct_t, valid_pos in src_items:
                arr = struct_t[1 : 1 + len(rec.sequence)].detach().cpu().numpy().astype(np.int64)
                toks_list.append(arr[valid_pos])
            h0_resolved, ref_counts = compute_empirical_codebook_entropy(
                np.concatenate(toks_list, axis=0),
                codebook_size,
                reference_source=src_label,
                n_ref_domains=len(src_items),
            )
    else:
        h0_resolved = dict(h0_stats)

    def _eval_subset(
        sub_items: Sequence[tuple[Paired3DRecord, torch.Tensor, torch.Tensor, np.ndarray]],
    ) -> dict[str, Any]:
        def _run_mask_mode(mode: str, n_steps: int) -> dict[str, Any]:
            t_m = time.perf_counter()
            total_weighted_bits = 0.0
            total_residues = 0
            total_correct = 0.0
            total_eval_tokens = 0.0
            stratum_w_sum = np.zeros(n_steps, dtype=np.float64)
            stratum_res_sum = np.zeros(n_steps, dtype=np.float64)
            stratum_mf_sum = np.zeros(n_steps, dtype=np.float64)

            cal_buf = (
                _ReservoirCalibrationBuffer(
                    max_positions=max_calibration_positions,
                    seed=eval_seed + (13 if mode == "mdm_16" else (29 if mode == "mlm_15" else 43)),
                    logits_dtype=torch.float16,
                )
                if eval_temperature_calibration
                else None
            )

            with _esm3_autocast_ctx(model, device):
                for seq_i, (rec, seq_t, struct_t, valid_pos) in enumerate(sub_items):
                    n_valid = int(valid_pos.size)
                    seq_step_bits: list[float] = []
                    for step in range(n_steps):
                        if mode == "mdm_16":
                            m, _mc, _u = deterministic_mdm_stratum_mask(
                                seq_i, n_valid, stratum=step, n_strata=n_steps, eval_seed=eval_seed
                            )
                            pos = valid_pos[np.flatnonzero(m)]
                        elif mode == "mlm_15":
                            m = deterministic_fixed_rate_mask(
                                seq_i, n_valid, draw_idx=step, mask_rate=0.15, eval_seed=eval_seed + 100
                            )
                            pos = valid_pos[np.flatnonzero(m)]
                        elif mode == "all_mask":
                            pos = valid_pos
                        else:
                            raise ValueError(f"Unsupported ESM-3 mask mode {mode!r}")

                        tok_idx = torch.as_tensor(1 + pos, dtype=torch.long, device=device)
                        masked_struct = struct_t.clone()
                        masked_struct[tok_idx] = struct_mask_id
                        # Condition strictly on UNMASKED ground-truth AA sequence!
                        out = model.forward(
                            sequence_tokens=seq_t.unsqueeze(0),
                            structure_tokens=masked_struct.unsqueeze(0),
                        )
                        st_logits = out.structure_logits[0].index_select(0, tok_idx)[:, :codebook_size].float()
                        y_t = struct_t.index_select(0, tok_idx).long()
                        ce_bits = F.cross_entropy(st_logits, y_t, reduction="none").to(torch.float64) / LN2
                        h_step = float(ce_bits.mean().item())
                        seq_step_bits.append(h_step)
                        total_correct += float((st_logits.argmax(dim=-1) == y_t).sum().item())
                        total_eval_tokens += float(len(pos))
                        if mode == "mdm_16":
                            stratum_w_sum[step] += h_step * float(n_valid)
                            stratum_res_sum[step] += float(n_valid)
                            stratum_mf_sum[step] += (float(len(pos)) / float(n_valid)) * float(n_valid)
                        if cal_buf is not None:
                            w_site = torch.full(
                                (len(pos),),
                                float(n_valid) / float(n_steps * len(pos)),
                                dtype=torch.float64,
                                device=device,
                            )
                            cal_buf.add(st_logits, y_t, w_site)

                    seq_mean = float(np.mean(seq_step_bits))
                    total_weighted_bits += seq_mean * float(n_valid)
                    total_residues += n_valid

            h_theta = float(total_weighted_bits / float(max(1, total_residues)))
            acc = float(total_correct / float(max(1.0, total_eval_tokens)))

            cal_res: dict[str, float] | None = None
            cal_cov: float | None = None
            if cal_buf is not None:
                z_cal, y_cal, w_cal, cal_cov = cal_buf.finalize()
                if z_cal is not None and y_cal is not None and w_cal is not None:
                    cal_res = compute_general_temperature_calibrated_bits(
                        z_cal, y_cal, weights=w_cal, eval_device=device
                    )

            extra: dict[str, Any] = {
                "readout": mode,
                "n_steps": int(n_steps),
                "eval_wall_sec": float(time.perf_counter() - t_m),
            }
            if mode == "mdm_16":
                extra["stratum_curve"] = [
                    {
                        "stratum": int(s),
                        "mean_mask_frac": float(stratum_mf_sum[s] / max(stratum_res_sum[s], 1.0)),
                        "bits_per_res": float(stratum_w_sum[s] / max(stratum_res_sum[s], 1.0)),
                    }
                    for s in range(n_steps)
                ]
            return build_conditional_track_metrics(
                h_theta_bits=h_theta,
                h0_stats=h0_resolved,
                cal_res=cal_res,
                cal_coverage_fraction=cal_cov,
                token_accuracy=acc,
                n_sequences=len(sub_items),
                total_residues=total_residues,
                extra=extra,
            )

        def _run_loo() -> dict[str, Any]:
            t_l = time.perf_counter()
            total_weighted_bits = 0.0
            total_residues = 0
            total_correct = 0.0
            total_eval_tokens = 0.0
            bs = max(1, int(loo_batch_size))
            cal_buf = (
                _ReservoirCalibrationBuffer(
                    max_positions=max_calibration_positions,
                    seed=eval_seed + 53,
                    logits_dtype=torch.float16,
                )
                if eval_temperature_calibration
                else None
            )

            with _esm3_autocast_ctx(model, device):
                for seq_i, (_rec, seq_t, struct_t, valid_pos) in enumerate(sub_items):
                    n_valid = int(valid_pos.size)
                    probe_local = deterministic_loo_positions(
                        seq_i, n_valid, n_probes=int(n_loo_probes), eval_seed=eval_seed + 200
                    )
                    probe_pos = valid_pos[probe_local]
                    n_p = int(probe_pos.size)
                    ce_list: list[float] = []
                    for st_i in range(0, n_p, bs):
                        chunk = probe_pos[st_i : st_i + bs]
                        cur = int(chunk.size)
                        row_ar = torch.arange(cur, device=device, dtype=torch.long)
                        tok_idx = torch.as_tensor(1 + chunk, dtype=torch.long, device=device)
                        seq_b = seq_t.unsqueeze(0).expand(cur, -1)
                        struct_b = struct_t.unsqueeze(0).expand(cur, -1).clone()
                        struct_b[row_ar, tok_idx] = struct_mask_id
                        out = model.forward(
                            sequence_tokens=seq_b,
                            structure_tokens=struct_b,
                        )
                        st_logits = out.structure_logits[row_ar, tok_idx, :codebook_size].float()
                        y_t = struct_t.index_select(0, tok_idx).long()
                        ce_bits = F.cross_entropy(st_logits, y_t, reduction="none").to(torch.float64) / LN2
                        ce_list.extend(ce_bits.cpu().tolist())
                        total_correct += float((st_logits.argmax(dim=-1) == y_t).sum().item())
                        total_eval_tokens += float(cur)
                        if cal_buf is not None:
                            w_site = torch.full(
                                (cur,),
                                float(n_valid) / float(n_p),
                                dtype=torch.float64,
                                device=device,
                            )
                            cal_buf.add(st_logits, y_t, w_site)

                    seq_mean = float(np.mean(ce_list))
                    total_weighted_bits += seq_mean * float(n_valid)
                    total_residues += n_valid

            h_theta = float(total_weighted_bits / float(max(1, total_residues)))
            acc = float(total_correct / float(max(1.0, total_eval_tokens)))

            cal_res: dict[str, float] | None = None
            cal_cov: float | None = None
            if cal_buf is not None:
                z_cal, y_cal, w_cal, cal_cov = cal_buf.finalize()
                if z_cal is not None and y_cal is not None and w_cal is not None:
                    cal_res = compute_general_temperature_calibrated_bits(
                        z_cal, y_cal, weights=w_cal, eval_device=device
                    )

            return build_conditional_track_metrics(
                h_theta_bits=h_theta,
                h0_stats=h0_resolved,
                cal_res=cal_res,
                cal_coverage_fraction=cal_cov,
                token_accuracy=acc,
                n_sequences=len(sub_items),
                total_residues=total_residues,
                extra={
                    "readout": "loo",
                    "n_loo_probes": int(n_loo_probes),
                    "eval_wall_sec": float(time.perf_counter() - t_l),
                },
            )

        out_modes: dict[str, Any] = {
            "mdm_16": _run_mask_mode("mdm_16", int(n_mdm_strata)),
            "mlm_15": _run_mask_mode("mlm_15", int(n_mlm15_draws)),
            "loo": _run_loo(),
        }
        if include_all_mask:
            out_modes["all_mask"] = _run_mask_mode("all_mask", 1)
        return out_modes

    by_group: dict[str, list[tuple[Paired3DRecord, torch.Tensor, torch.Tensor, np.ndarray]]] = defaultdict(list)
    for item in encoded_items:
        by_group[item[0].domain_group].append(item)

    result: dict[str, Any] = {
        "schema": MULTIMODAL_TRACK_BITS_SCHEMA,
        "model_family": "open_esm3",
        "model_id": str(model_id),
        "codebook_name": "esm3_vqvae_4096",
        "codebook_size": codebook_size,
        "n_skipped_invalid_struct_tokens": int(skipped_invalid_total),
        "h0_codebook": h0_resolved,
        "overall": _eval_subset(encoded_items),
        "by_domain_group": {g: _eval_subset(by_group[g]) for g in sorted(by_group.keys())},
        "eval_wall_sec": float(time.perf_counter() - t0),
    }
    if ref_counts is not None:
        result["_ref_counts"] = ref_counts
    return result


__all__ = [
    "CODEBOOK_HISTOGRAM_SCHEMA",
    "DPLM2_STRUCT_CODEBOOK_SIZE",
    "ESM3_STRUCT_CODEBOOK_SIZE",
    "ESM3_STRUCT_MASK_TOKEN_ID",
    "MULTIMODAL_TRACK_BITS_SCHEMA",
    "build_conditional_track_metrics",
    "compute_empirical_codebook_entropy",
    "compute_empirical_codebook_entropy_from_counts",
    "compute_general_temperature_calibrated_bits",
    "compute_joint_track_bits",
    "evaluate_dplm2_structure_track",
    "evaluate_esm3_structure_track",
    "evaluate_joint_to_seq_structure_track",
    "load_codebook_histogram",
    "sample_cath_s40_reference_backbones",
    "save_codebook_histogram",
]
