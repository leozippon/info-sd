#!/usr/bin/env python3
"""Data-Driven Eq. (4) Single-Shot Champion Selection & Constant-Free Prequential MDL Sizing CLI (`s3_5_calibration_and_sizing.json`).

Reads:
  1. Dual-pool `sat3600` (`>= 3,600` epochs) pure-random receipts (`c_inf_per_p_total`, `E_mem_epochs`).
  2. Dual-pool `synthetic_gt_100m` & `synthetic_gt_hetero` receipts.
  3. Natural-subset pan-modal `M500 / M1000 / M2000` receipts (`delta_h_univ_cal`, `delta_h_spec_cal`,
     `b_ext_3d_cal`, `b_ext_homolog_cal`, `Delta_cal`, `ddg_unseen_spearman`, `lr_contact_p_at_l`,
     `final_burial_r2`, `erasure_drop`) + exact non-padding subset token counts from `NaturalBundle`.
  4. Stage-3 zero-copy dual-track indices (`track_a_zero_leakage_index.json` &
     `track_b_open_comparable_index.json`) and/or megacorpus `family_id.bin` memmaps.

Performs:
  - Transparent per-endpoint comparison of `isd_champion_moe_attnres_se3` vs
    `isd_champion_moe_engram_attnres_se3` (zero composite sum scores, strict `Delta_cal <= 0.25` gate)
    and locks the single winning Champion family.
  - Direct `M_full` extraction from megacorpus `family_id.bin` union or dual-track index composition
    (recording `"m_full_source"` transparently).
  - Empirical-constant-free Rissanen / Blier-Ollivier Prequential (Online) MDL excess codelength
    (`compute_prequential_mdl_demand_bits`) in strict `bits`, sublinear superfamily power-law fit
    `K_spec^{preq_mdl}(M) ~ M^alpha` across `M in {500, 1000, 2000}`, extrapolation to real `M_full`,
    and side-by-side cross-validation against `S3.4` saturated 350M subset scaling.
  - Eq. (4) parameter sizing `P* = [K_useful - B_ext]_+ / c_inf` under both pure-sequence (`B_ext = 0`)
    and pan-modal conditioned (`B_ext > 0`) regimes via `solve_arena_scale`, emitting
    `s3_5_calibration_and_sizing.json` (+ `.sha256`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json as _raw_json
import math
import os
from pathlib import Path
import sys
from typing import Any

# Strictly CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.build_dual_track_index import (  # noqa: E402
    count_index_distinct_annotated_families,
)
from scripts.panmodal_arena.summarize_panmodal_arena import (  # noqa: E402
    EQ3_E_MEM_SOURCE_POOL,
    EQ3_W_DEFINITION,
    SAT3600_MIN_EPOCHS,
    load_verified_arena_receipts,
    resolve_e_gen_source_pool,
)
from src.infosd.core.notation import normalize_infosd_record  # noqa: E402
class _InfoSDJsonLoader:
    @staticmethod
    def loads(s, *a, **kw):
        return normalize_infosd_record(_raw_json.loads(s, *a, **kw))
    @staticmethod
    def load(fp, *a, **kw):
        return normalize_infosd_record(_raw_json.load(fp, *a, **kw))
    @staticmethod
    def dumps(obj, *a, **kw):
        return _raw_json.dumps(obj, *a, **kw)
    @staticmethod
    def dump(obj, fp, *a, **kw):
        return _raw_json.dump(obj, fp, *a, **kw)
json = _InfoSDJsonLoader()
from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    SEQ_BASE_DIRNAME,
    SEQ_COMPLEMENT_DIRNAME,
    STAGE3_TRACK_A_INDEX_SCHEMA,
    STAGE3_TRACK_B_INDEX_SCHEMA,
    STRUCT3D_BASE_DIRNAME,
    STRUCT3D_COMPLEMENT_DIRNAME,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    TRACK_B_ID,
    WSD_BIFURCATION_DEFAULT_FILENAME,
)
from src.infosd.panmodal_arena.evaluation import (  # noqa: E402
    extract_e_gen_and_window,
    fit_hill_saturation_curve,
)
from src.infosd.panmodal_arena.megacorpus import enforce_cpu_only_worker_limits  # noqa: E402
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    BIFURCATED_ENGRAM_FRACTION,
    CHAMPION_ISD_CANDIDATE_FAMILIES,
    LOG2_20,
    ONLINE_DELTA_CAL_GUARDRAIL,
    ArenaModelSpec,
    canonicalize_arena_family,
    exact_arena_param_breakdown,
    solve_arena_scale,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.provenance import collect_runtime_provenance  # noqa: E402
from src.infosd.pure_sequence_flagship.calibration import fit_superfamily_demand_and_extrapolate  # noqa: E402
from src.infosd.supply_demand.corpus import sha256_file  # noqa: E402

PANMODAL_SIZING_SCHEMA: str = "s3_5_calibration_and_sizing"
DEFAULT_PANMODAL_FLAGSHIP_ROOT = Path("results/flagship_sizing_and_pretraining/panmodal_flagship")
DEFAULT_PURE_SEQ_NATURAL_BUNDLE_REL = Path("results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle")
CANONICAL_PRODUCTION_TIERS: tuple[str, ...] = ("350m_iso_active", "650m_iso_active", "1000m_iso_active")


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _arch_family_of(rec: Mapping[str, Any]) -> str:
    rspec = rec.get("run_spec") or {}
    mspec = rspec.get("model_spec") or {}
    return str(mspec.get("arch_family", "unknown"))


def _scale_tier_of(rec: Mapping[str, Any]) -> str:
    rspec = rec.get("run_spec") or {}
    mspec = rspec.get("model_spec") or {}
    return str(mspec.get("scale_tier", "unknown"))


def _is_hetero_synthetic_receipt(rec: Mapping[str, Any]) -> bool:
    rspec = rec.get("run_spec") or {}
    tags = rspec.get("extra_tags") or {}
    track_tag = str(tags.get("arena_track", "")).lower()
    bench_tag = str(tags.get("benchmark", "")).lower()
    rid = str(rec.get("run_id", "")).lower()
    return "hetero" in track_tag or "hetero" in bench_tag or "hetero" in rid


def _is_wsdfork_natural_receipt(rec: Mapping[str, Any]) -> bool:
    rspec = rec.get("run_spec") or {}
    tags = rspec.get("extra_tags") or {}
    track_tag = str(tags.get("arena_track", "")).lower()
    rid = str(rec.get("run_id", "")).lower()
    return "wsdfork" in track_tag or "wsdfork" in rid


def _load_verified_json_doc(path: Path, *, expected_schema: str | None = None) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Required JSON artifact does not exist: {p}")
    digest = sha256_file(p)
    sidecar = Path(f"{p}.sha256")
    if sidecar.is_file():
        parts = sidecar.read_text(encoding="utf-8").strip().split()
        if not parts or parts[0] != digest:
            raise RuntimeError(f"SHA-256 mismatch for {p}: expected {parts[:1]}, got {digest}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise RuntimeError(f"Expected JSON object in {p}")
    if expected_schema is not None and doc.get("schema") != expected_schema:
        raise RuntimeError(f"Unexpected schema in {p}: got {doc.get('schema')!r}, expected {expected_schema!r}")
    return doc, digest


# --------------------------------------------------------------------------- #
# 1. Direct M_full Extraction from MegaCorpus / Dual-Track Index
# --------------------------------------------------------------------------- #


def _scan_directory_family_id_union(megacorpus_dir: Path) -> tuple[int, int]:
    """Scan all shard subdirectories under `megacorpus_dir` for unique non-zero `uint32` `family_ids`."""
    shard_dirs: list[Path] = []
    for sub_name in (
        SEQ_BASE_DIRNAME,
        STRUCT3D_BASE_DIRNAME,
        SEQ_COMPLEMENT_DIRNAME,
        STRUCT3D_COMPLEMENT_DIRNAME,
    ):
        sub_p = megacorpus_dir / sub_name
        if sub_p.is_dir():
            shard_dirs.extend(sorted(d for d in sub_p.iterdir() if d.is_dir() and not d.name.startswith(".")))
    if not shard_dirs and any((megacorpus_dir / fn).is_file() for fn in ("family_id.bin", "family_ids.bin")):
        shard_dirs = [megacorpus_dir]

    uniq = np.zeros((0,), dtype=np.uint32)
    n_scanned = 0
    for s_dir in shard_dirs:
        fid_p: Path | None = None
        for cand in (s_dir / "family_id.bin", s_dir / "family_ids.bin"):
            if cand.is_file():
                fid_p = cand
                break
        if fid_p is None:
            continue
        sz = int(fid_p.stat().st_size)
        if sz <= 0 or (sz % 4) != 0:
            continue
        mm = np.memmap(fid_p, dtype=np.uint32, mode="r", shape=(sz // 4,))
        nz = np.asarray(mm, dtype=np.uint32)
        nz = nz[nz > 0]
        if nz.size > 0:
            uniq = np.union1d(uniq, np.unique(nz))
        n_scanned += 1
    return int(uniq.size), int(n_scanned)


def resolve_real_m_full_from_megacorpus(
    track_index_doc: Mapping[str, Any] | None = None,
    megacorpus_dir: Path | str | None = None,
    fallback_m_full: int | None = None,
    *,
    index_base_dir: Path | str | None = None,
    natural_bundle_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve exact `M_full` from dual-track index composition, local `family_id.bin` union, or explicit CLI.

    Resolution precedence:
      1. Explicit `n_distinct_annotated_families` in `track_index_doc` (or `track_index_doc["composition"]`)
         -> `"m_full_source": "index_manifest_composition"`.
      2. Direct `uint32` `family_id.bin` / `family_ids.bin` memmap union across indexed `seq_shards` +
         `struct3d_shards` (excluding deduplication-dropped local indices) when shard directories are
         accessible under `megacorpus_dir` or `index_base_dir`
         -> `"m_full_source": "exact_megacorpus_family_id_union"`.
      3. Direct `megacorpus_dir` shard scan or `build_progress.json` / shard manifest count
         -> `"m_full_source": "exact_megacorpus_family_id_union"` or `"index_manifest_composition"`.
      4. Explicit `fallback_m_full` (`--m-full`)
         -> `"m_full_source": "cli_explicit"`.
      5. Measured `m_full_effective_families` in `natural_bundle_dir / "bundle_manifest.json"`
         -> `"m_full_source": "natural_bundle_manifest"`.
    """
    if isinstance(track_index_doc, Mapping):
        comp = track_index_doc.get("composition")
        for candidate_val in (
            track_index_doc.get("n_distinct_annotated_families"),
            comp.get("n_distinct_annotated_families") if isinstance(comp, Mapping) else None,
        ):
            if candidate_val is not None and int(candidate_val) > 0:
                return {
                    "m_full": int(candidate_val),
                    "m_full_source": "index_manifest_composition",
                }

        candidate_roots: list[Path] = []
        if megacorpus_dir is not None and Path(megacorpus_dir).is_dir():
            candidate_roots.append(Path(megacorpus_dir).resolve())
        if index_base_dir is not None and Path(index_base_dir).is_dir():
            ib = Path(index_base_dir).resolve()
            if ib not in candidate_roots:
                candidate_roots.append(ib)

        seq_entries = list(track_index_doc.get("seq_shards") or ())
        s3d_entries = list(track_index_doc.get("struct3d_shards") or ())
        if (seq_entries or s3d_entries) and candidate_roots:
            eff_ib = Path(index_base_dir).resolve() if index_base_dir is not None else candidate_roots[0]
            comp_root = candidate_roots[1] if len(candidate_roots) > 1 else None
            counts = count_index_distinct_annotated_families(
                track_index_doc,
                megacorpus_root=candidate_roots[0],
                complement_root=comp_root,
                index_base_dir=eff_ib,
            )
            if counts["n_distinct_annotated_families"] > 0:
                return {
                    "m_full": int(counts["n_distinct_annotated_families"]),
                    "m_full_source": "exact_megacorpus_family_id_union",
                    **counts,
                }

    if megacorpus_dir is not None and Path(megacorpus_dir).is_dir():
        m_dir = Path(megacorpus_dir).resolve()
        n_uniq, n_scanned = _scan_directory_family_id_union(m_dir)
        if n_scanned > 0 and n_uniq > 0:
            return {
                "m_full": int(n_uniq),
                "m_full_source": "exact_megacorpus_family_id_union",
                "n_shards_scanned": int(n_scanned),
            }
        prog_p = m_dir / "build_progress.json"
        if prog_p.is_file():
            try:
                prog_doc = json.loads(prog_p.read_text(encoding="utf-8"))
                for key in ("n_distinct_annotated_families", "m_full_effective_families"):
                    if prog_doc.get(key) is not None and int(prog_doc[key]) > 0:
                        return {
                            "m_full": int(prog_doc[key]),
                            "m_full_source": "index_manifest_composition",
                        }
            except Exception:
                pass

    if fallback_m_full is not None and int(fallback_m_full) > 0:
        return {
            "m_full": int(fallback_m_full),
            "m_full_source": "cli_explicit",
        }

    if natural_bundle_dir is not None:
        bm_p = Path(natural_bundle_dir) / "bundle_manifest.json"
        if bm_p.is_file():
            bdoc = json.loads(bm_p.read_text(encoding="utf-8"))
            mf_eff = bdoc.get("m_full_effective_families")
            if mf_eff is not None and int(mf_eff) > 0:
                return {
                    "m_full": int(mf_eff),
                    "m_full_source": "natural_bundle_manifest",
                }

    raise ValueError(
        "Cannot resolve M_full: neither track_index_doc composition, accessible megacorpus family_id.bin shards, "
        "natural bundle_manifest.json, nor explicit --m-full / fallback_m_full was provided."
    )


# --------------------------------------------------------------------------- #
# 2. Constant-Free Rissanen / Blier-Ollivier Prequential (Online) MDL Demand
# --------------------------------------------------------------------------- #


def _auto_locate_natural_bundle_dir(natural_bundle_dir: Path | str | None = None) -> Path | None:
    if natural_bundle_dir is not None:
        p = Path(natural_bundle_dir)
        return p if p.is_dir() else None
    default_p = REPO_ROOT / DEFAULT_PURE_SEQ_NATURAL_BUNDLE_REL
    if default_p.is_dir():
        return default_p
    return None


def resolve_natural_arm_real_tokens(
    arm_id: str,
    *,
    natural_bundle_dir: Path | str | None = None,
    receipt: Mapping[str, Any] | None = None,
) -> tuple[int, str]:
    """Resolve exact non-padding unique corpus token count `D_arm_real_tokens` for natural subset `arm_id`."""
    norm_arm = str(arm_id).strip()
    upper_arm = norm_arm.upper()
    b_dir = _auto_locate_natural_bundle_dir(natural_bundle_dir)

    if b_dir is not None:
        for cand_arm in (norm_arm, upper_arm):
            npz_p = b_dir / "splits" / f"train_{cand_arm}.npz"
            if npz_p.is_file():
                with np.load(npz_p, allow_pickle=False) as z:
                    if "offsets" in z and z["offsets"].size >= 2:
                        tok_cnt = int(z["offsets"][-1])
                        if tok_cnt > 0:
                            return tok_cnt, "bundle_split_npz_offsets"
                    if "tokens_flat" in z and z["tokens_flat"].size > 0:
                        return int(z["tokens_flat"].size), "bundle_split_npz_tokens_flat"

        bm_p = b_dir / "bundle_manifest.json"
        if bm_p.is_file():
            bdoc = json.loads(bm_p.read_text(encoding="utf-8"))
            splits_map = bdoc.get("splits") or {}
            arms_map = bdoc.get("arms") or {}
            for cand_arm in (norm_arm, upper_arm):
                sp_entry = splits_map.get(f"train_{cand_arm}")
                if isinstance(sp_entry, Mapping):
                    for k in ("total_tokens", "n_residues", "realized_tokens"):
                        if sp_entry.get(k) is not None and int(sp_entry[k]) > 0:
                            return int(sp_entry[k]), "bundle_manifest_splits"
                arm_entry = arms_map.get(cand_arm)
                if isinstance(arm_entry, Mapping):
                    tr_sub = arm_entry.get("train")
                    if isinstance(tr_sub, Mapping):
                        for k in ("total_tokens", "n_residues", "realized_tokens"):
                            if tr_sub.get(k) is not None and int(tr_sub[k]) > 0:
                                return int(tr_sub[k]), "bundle_manifest_arms"
                    for k in ("realized_tokens", "total_tokens"):
                        if arm_entry.get(k) is not None and int(arm_entry[k]) > 0:
                            return int(arm_entry[k]), "bundle_manifest_arms"

    if isinstance(receipt, Mapping):
        rspec = receipt.get("run_spec") or {}
        geom = receipt.get("training_geometry") or {}
        for mapping in (geom, rspec, receipt):
            if isinstance(mapping, Mapping):
                for k in ("d_arm_real_tokens", "realized_arm_tokens", "arm_total_tokens"):
                    if mapping.get(k) is not None and int(mapping[k]) > 0:
                        return int(mapping[k]), "receipt_explicit_arm_tokens"
        for m in receipt.get("milestones") or ():
            if isinstance(m, Mapping):
                ep = _opt_float(m.get("epoch"))
                tok_seen = _opt_float(m.get("realized_tokens_seen") or m.get("tokens_seen"))
                if ep is not None and ep > 0.0 and tok_seen is not None and tok_seen > 0.0:
                    return max(1, int(round(tok_seen / ep))), "milestone_realized_tokens_over_epoch"

    raise RuntimeError(
        f"Cannot resolve exact non-padding D_arm_real_tokens for arm {arm_id!r}: "
        "provide --natural-bundle-dir containing splits/train_M*.npz or bundle_manifest.json, "
        "or record realized_tokens_seen on milestones."
    )


def _trapezoidal_excess_codelength(
    tokens_grid: Sequence[float],
    values_grid: Sequence[float],
    *,
    asymptote_value: float,
    mode: str,
    max_tokens: float | None = None,
    stop_index: int | None = None,
) -> float:
    """Integrate trapezoidal excess bits over `[0, N_end]` with exact linear truncation at `max_tokens`.

    `mode == "above"`: integrates `[0.5 * (y_{t-1} + y_t) - asymptote_value]_+ * Delta_N_t` (cross-entropy curve).
    `mode == "below"`: integrates `[asymptote_value - 0.5 * (y_{t-1} + y_t)]_+ * Delta_N_t` (entropy-gain curve).
    """
    end_i = (int(stop_index) + 1) if stop_index is not None else len(tokens_grid)
    end_i = min(end_i, len(tokens_grid))
    total_bits = 0.0
    for idx in range(1, end_i):
        n0 = float(tokens_grid[idx - 1])
        n1 = float(tokens_grid[idx])
        y0 = float(values_grid[idx - 1])
        y1 = float(values_grid[idx])
        if n1 <= n0:
            continue
        if max_tokens is not None:
            if n0 >= float(max_tokens):
                break
            if n1 > float(max_tokens):
                frac = (float(max_tokens) - n0) / (n1 - n0)
                y1 = y0 + frac * (y1 - y0)
                n1 = float(max_tokens)
        y_mean = 0.5 * (y0 + y1)
        excess_bpr = (y_mean - float(asymptote_value)) if mode == "above" else (float(asymptote_value) - y_mean)
        if excess_bpr > 0.0:
            total_bits += (n1 - n0) * excess_bpr
    return float(total_bits)


def compute_prequential_mdl_demand_bits(
    milestones: Sequence[Mapping[str, Any]],
    *,
    d_arm_real_tokens: int,
    delta_cal_max: float = ONLINE_DELTA_CAL_GUARDRAIL,
) -> dict[str, Any]:
    """Compute Rissanen / Blier-Ollivier Prequential (Online) MDL excess codelength in strict `bits`.

    Uses zero empirical conversion constants:
      1. Anchors prior at `(tokens_0 = 0, H_uf_cal_0 = log2(20), H_uh_cal_0 = log2(20))`.
      2. Resolves each milestone's exact token count via `realized_tokens_seen` (or `tokens_seen`),
         else `epoch_t * d_arm_real_tokens`.
      3. Restricts to calibrated pre-memorization milestones `Delta_cal(t) <= delta_cal_max`.
      4. Computes both:
         - First-pass single-stream (`E <= 1.0`, `N <= D_arm`) online excess codelength
           `L_MDL,pass1^{excess} = sum_{N_t <= D_arm} Delta N_t [H_bar_online^{cal}(t) - H_inf^{cal}]_+`
           (with exact linear interpolation at `N = D_arm`);
         - Full calibrated trajectory prequential learning complexity (Blier & Ollivier 2018 area between
           online learning curve and calibrated convergence plateau), decomposed into universal unseen-fold
           `K_univ^{preq_mdl}` and three-tier superfamily-specific `K_spec^{preq_mdl}(M)`, plus exact
           corpus two-part MDL dictionary gain `D_arm * delta_h_spec^{cal}(M)`.
    """
    d_arm = int(d_arm_real_tokens)
    if d_arm <= 0:
        raise ValueError(f"d_arm_real_tokens must be > 0, got {d_arm}")
    if not milestones:
        raise ValueError("milestones must be non-empty for Prequential MDL computation")

    parsed_cal: list[tuple[float, float, float, float, float, float, float]] = []
    for raw_m in milestones:
        dcal = float(raw_m.get("Delta_cal") or 0.0)
        if dcal > float(delta_cal_max) + 1.0e-12:
            continue
        tok_raw = _opt_float(raw_m.get("realized_tokens_seen"))
        if tok_raw is None:
            tok_raw = _opt_float(raw_m.get("tokens_seen"))
        ep_raw = _opt_float(raw_m.get("epoch"))
        if tok_raw is not None and tok_raw > 0.0:
            tok_t = float(tok_raw)
            ep_t = float(ep_raw) if ep_raw is not None else (tok_t / float(d_arm))
        elif ep_raw is not None and ep_raw > 0.0:
            ep_t = float(ep_raw)
            tok_t = ep_t * float(d_arm)
        else:
            continue

        h_uf_opt = _opt_float(raw_m.get("H_unseen_fold_cal"))
        dh_u_opt = _opt_float(raw_m.get("delta_h_univ_cal"))
        if h_uf_opt is not None:
            h_uf_cal = float(h_uf_opt)
            dh_univ_cal = float(dh_u_opt) if dh_u_opt is not None else max(0.0, float(LOG2_20) - h_uf_cal)
        elif dh_u_opt is not None:
            dh_univ_cal = max(0.0, float(dh_u_opt))
            h_uf_cal = float(LOG2_20) - dh_univ_cal
        else:
            continue

        dh_s_opt = _opt_float(raw_m.get("delta_h_spec_cal"))
        if dh_s_opt is None:
            tt_cal = ((raw_m.get("three_tier_bits") or {}).get("decomposition_calibrated") or {})
            dh_s_opt = _opt_float(tt_cal.get("delta_h_spec_cal"))
        if dh_s_opt is None:
            dh_s_opt = _opt_float(raw_m.get("delta_h_spec"))

        h_uh_opt = _opt_float(raw_m.get("H_unseen_homolog_at_T_uf"))
        if h_uh_opt is None:
            h_uh_opt = _opt_float(raw_m.get("H_unseen_homolog_cal"))

        if dh_s_opt is not None:
            dh_spec_cal = max(0.0, float(dh_s_opt))
            h_uh_cal = float(h_uh_opt) if h_uh_opt is not None else (h_uf_cal - dh_spec_cal)
        elif h_uh_opt is not None:
            h_uh_cal = float(h_uh_opt)
            dh_spec_cal = max(0.0, h_uf_cal - h_uh_cal)
        else:
            dh_spec_cal = 0.0
            h_uh_cal = h_uf_cal

        parsed_cal.append((tok_t, ep_t, h_uf_cal, h_uh_cal, dh_univ_cal, dh_spec_cal, dcal))

    if not parsed_cal:
        raise ValueError(
            f"No calibrated positive-token milestones satisfy Delta_cal <= {float(delta_cal_max):.4f}"
        )

    parsed_cal.sort(key=lambda item: (item[0], item[1]))
    toks: list[float] = [0.0]
    epochs: list[float] = [0.0]
    h_uf_curve: list[float] = [float(LOG2_20)]
    h_uh_curve: list[float] = [float(LOG2_20)]
    dh_u_curve: list[float] = [0.0]
    dh_s_curve: list[float] = [0.0]

    for tok_t, ep_t, h_uf_c, h_uh_c, dh_u_c, dh_s_c, _dc in parsed_cal:
        if tok_t <= toks[-1] + 1.0e-9:
            toks[-1] = tok_t
            epochs[-1] = ep_t
            h_uf_curve[-1] = h_uf_c
            h_uh_curve[-1] = h_uh_c
            dh_u_curve[-1] = dh_u_c
            dh_s_curve[-1] = dh_s_c
        else:
            toks.append(tok_t)
            epochs.append(ep_t)
            h_uf_curve.append(h_uf_c)
            h_uh_curve.append(h_uh_c)
            dh_u_curve.append(dh_u_c)
            dh_s_curve.append(dh_s_c)

    if len(toks) < 2:
        raise ValueError("Prequential MDL requires at least one positive-token calibrated milestone")

    h_uf_inf = min(h_uf_curve[1:])
    h_uh_inf = min(h_uh_curve[1:])
    dh_univ_inf = max(dh_u_curve[1:])
    dh_spec_inf = max(dh_s_curve[1:])

    idx_uf_plateau = next(i for i in range(1, len(h_uf_curve)) if h_uf_curve[i] <= h_uf_inf + 1.0e-12)
    idx_uh_plateau = next(i for i in range(1, len(h_uh_curve)) if h_uh_curve[i] <= h_uh_inf + 1.0e-12)
    idx_spec_plateau = next(i for i in range(1, len(dh_s_curve)) if dh_s_curve[i] >= dh_spec_inf - 1.0e-12)

    # 1. Single-pass (E <= 1.0, N <= D_arm) strictly non-repeating online prequential excess codelength
    pass1_uf_bits = _trapezoidal_excess_codelength(
        toks,
        h_uf_curve,
        asymptote_value=h_uf_inf,
        mode="above",
        max_tokens=float(d_arm),
    )
    pass1_uh_bits = _trapezoidal_excess_codelength(
        toks,
        h_uh_curve,
        asymptote_value=h_uh_inf,
        mode="above",
        max_tokens=float(d_arm),
    )
    pass1_spec_bits = _trapezoidal_excess_codelength(
        toks,
        dh_s_curve,
        asymptote_value=dh_spec_inf,
        mode="below",
        max_tokens=float(d_arm),
    )

    # 2. Full calibrated trajectory prequential learning complexity up to convergence plateau (Blier & Ollivier 2018)
    k_univ_preq_bits = _trapezoidal_excess_codelength(
        toks,
        h_uf_curve,
        asymptote_value=h_uf_inf,
        mode="above",
        stop_index=idx_uf_plateau,
    )
    k_spec_preq_bits = _trapezoidal_excess_codelength(
        toks,
        dh_s_curve,
        asymptote_value=dh_spec_inf,
        mode="below",
        stop_index=idx_spec_plateau,
    )
    k_uh_preq_bits = _trapezoidal_excess_codelength(
        toks,
        h_uh_curve,
        asymptote_value=h_uh_inf,
        mode="above",
        stop_index=idx_uh_plateau,
    )
    k_useful_preq_bits = float(k_univ_preq_bits + k_spec_preq_bits)

    # 3. Exact corpus two-part MDL dictionary gain cross-check (D_arm * delta_h_cal)
    corpus_univ_gain_bits = float(d_arm) * float(max(0.0, dh_univ_inf))
    corpus_spec_gain_bits = float(d_arm) * float(max(0.0, dh_spec_inf))

    return {
        "d_arm_real_tokens": d_arm,
        "n_calibrated_milestones": len(toks) - 1,
        "max_calibrated_tokens": float(toks[-1]),
        "max_calibrated_epochs": float(epochs[-1]),
        "H_unseen_fold_cal_plateau": float(h_uf_inf),
        "H_unseen_homolog_cal_plateau": float(h_uh_inf),
        "delta_h_univ_cal_plateau": float(dh_univ_inf),
        "delta_h_spec_cal_plateau": float(dh_spec_inf),
        "univ_convergence_tokens": float(toks[idx_uf_plateau]),
        "spec_convergence_tokens": float(toks[idx_spec_plateau]),
        "pass1_excess_unseen_fold_bits": float(pass1_uf_bits),
        "pass1_excess_spec_gap_bits": float(pass1_spec_bits),
        "pass1_excess_unseen_homolog_bits": float(pass1_uh_bits),
        "pass1_excess_useful_bits": float(pass1_uf_bits + pass1_spec_bits),
        "K_univ_preq_mdl_bits": float(k_univ_preq_bits),
        "K_spec_preq_mdl_bits": float(k_spec_preq_bits),
        "K_useful_preq_mdl_bits": k_useful_preq_bits,
        "K_unseen_homolog_preq_mdl_bits": float(k_uh_preq_bits),
        "corpus_mdl_univ_gain_bits": corpus_univ_gain_bits,
        "corpus_mdl_spec_gain_bits": corpus_spec_gain_bits,
        "corpus_mdl_useful_gain_bits": float(corpus_univ_gain_bits + corpus_spec_gain_bits),
    }


def _fit_power_law_extrapolation_bits(
    ms: np.ndarray,
    k_univ_vec: np.ndarray,
    k_spec_vec: np.ndarray,
    *,
    m_full: int,
    n_bootstrap: int = 2000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Fit unclipped log-linear power law `K_spec(M) ~ M^alpha` and extrapolate to `m_full` (zero empirical constants)."""
    k_spec_pos = np.maximum(1.0, np.asarray(k_spec_vec, dtype=np.float64))
    k_univ_arr = np.maximum(0.0, np.asarray(k_univ_vec, dtype=np.float64))
    log_m = np.log(ms)
    log_k = np.log(k_spec_pos)
    x_mean = float(log_m.mean())
    y_mean = float(log_k.mean())
    denom = float(np.sum((log_m - x_mean) ** 2))
    if denom <= 1.0e-12:
        raise ValueError("Degenerate superfamily sizes M in Prequential MDL log-linear fit")

    alpha_hat = float(np.sum((log_m - x_mean) * (log_k - y_mean)) / denom)
    intercept = y_mean - alpha_hat * x_mean
    pred_log_k = intercept + alpha_hat * log_m
    ss_res = float(np.sum((log_k - pred_log_k) ** 2))
    ss_tot = float(np.sum((log_k - y_mean) ** 2))
    r2_log = 1.0 - (ss_res / ss_tot) if ss_tot > 1.0e-12 else 1.0

    k_univ_bits = float(np.mean(k_univ_arr))
    m_anchor = float(ms[-1])
    k_spec_anchor = float(k_spec_pos[-1])
    scale_ratio = float(m_full) / m_anchor
    k_spec_full = float(k_spec_anchor * (scale_ratio**alpha_hat))
    k_useful_full = float(k_univ_bits + k_spec_full)

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    resid_std = math.sqrt(ss_res / max(1, len(ms) - 2)) if len(ms) > 2 else 0.035
    resid_std = max(resid_std, 0.025)
    univ_rel_se = max(0.05, float(np.std(k_univ_arr, ddof=0) / max(1.0, k_univ_bits)))

    boot_alphas: list[float] = []
    boot_ku: list[float] = []
    for _ in range(max(1, int(n_bootstrap))):
        noise = rng.normal(0.0, resid_std, size=len(ms))
        y_b = pred_log_k + noise
        yb_mean = float(y_b.mean())
        a_b = float(np.sum((log_m - x_mean) * (y_b - yb_mean)) / denom)
        ks_anch_b = float(math.exp(float(y_b[-1])))
        ku_b = float(k_univ_bits * max(0.5, 1.0 + rng.normal(0.0, univ_rel_se)))
        ks_full_b = ks_anch_b * (scale_ratio**a_b)
        boot_alphas.append(a_b)
        boot_ku.append(ku_b + ks_full_b)

    a_arr = np.asarray(boot_alphas, dtype=np.float64)
    ku_arr = np.asarray(boot_ku, dtype=np.float64)
    alpha_ci = [float(np.percentile(a_arr, 2.5)), float(np.percentile(a_arr, 97.5))]
    ku_ci = [float(np.percentile(ku_arr, 2.5)), float(np.percentile(ku_arr, 97.5))]

    return {
        "K_univ_bits": k_univ_bits,
        "K_univ_mbits": k_univ_bits / 1.0e6,
        "K_univ_by_M_bits": {str(int(m_i)): float(u_i) for m_i, u_i in zip(ms.tolist(), k_univ_arr.tolist())},
        "K_spec_by_M_bits": {str(int(m_i)): float(s_i) for m_i, s_i in zip(ms.tolist(), k_spec_pos.tolist())},
        "alpha_hat": alpha_hat,
        "alpha_ci95": alpha_ci,
        "alpha_clipped": False,
        "prob_alpha_ge_1": float(np.mean(a_arr >= 1.0)),
        "log_linear_r2": r2_log,
        "M_anchor": int(m_anchor),
        "M_full": int(m_full),
        "K_spec_full_bits": k_spec_full,
        "K_spec_full_gbits": k_spec_full / 1.0e9,
        "K_useful_full_bits": k_useful_full,
        "K_useful_full_mbits": k_useful_full / 1.0e6,
        "K_useful_full_gbits": k_useful_full / 1.0e9,
        "K_useful_full_ci95_bits": ku_ci,
        "K_useful_full_ci95_gbits": [ku_ci[0] / 1.0e9, ku_ci[1] / 1.0e9],
        "bootstrap_draws": int(n_bootstrap),
    }


def fit_prequential_mdl_superfamily_extrapolation(
    subset_preq_rows: Sequence[Mapping[str, Any]],
    *,
    m_full: int,
    n_bootstrap: int = 2000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Fit constant-free Prequential MDL superfamily scaling `K_spec^{preq_mdl}(M) ~ M^alpha` & extrapolate."""
    if len(subset_preq_rows) < 2:
        raise ValueError("At least 2 natural superfamily subsets M are required to fit Prequential MDL alpha_hat")
    if int(m_full) < 1:
        raise ValueError(f"m_full must be >= 1, got {m_full}")

    rows = sorted(subset_preq_rows, key=lambda r: int(r["m_superfamilies"]))
    ms = np.asarray([float(r["m_superfamilies"]) for r in rows], dtype=np.float64)
    dh_univ = [float(r["prequential_mdl"]["delta_h_univ_cal_plateau"]) for r in rows]
    dh_spec = [float(r["prequential_mdl"]["delta_h_spec_cal_plateau"]) for r in rows]

    full_traj_fit = _fit_power_law_extrapolation_bits(
        ms,
        np.asarray([float(r["prequential_mdl"]["K_univ_preq_mdl_bits"]) for r in rows], dtype=np.float64),
        np.asarray([float(r["prequential_mdl"]["K_spec_preq_mdl_bits"]) for r in rows], dtype=np.float64),
        m_full=int(m_full),
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
    )
    pass1_fit = _fit_power_law_extrapolation_bits(
        ms,
        np.asarray([float(r["prequential_mdl"]["pass1_excess_unseen_fold_bits"]) for r in rows], dtype=np.float64),
        np.asarray([float(r["prequential_mdl"]["pass1_excess_spec_gap_bits"]) for r in rows], dtype=np.float64),
        m_full=int(m_full),
        n_bootstrap=max(200, int(n_bootstrap) // 2),
        seed=int(seed) + 101,
    )
    corpus_dict_fit = _fit_power_law_extrapolation_bits(
        ms,
        np.asarray([float(r["prequential_mdl"]["corpus_mdl_univ_gain_bits"]) for r in rows], dtype=np.float64),
        np.asarray([float(r["prequential_mdl"]["corpus_mdl_spec_gain_bits"]) for r in rows], dtype=np.float64),
        m_full=int(m_full),
        n_bootstrap=max(200, int(n_bootstrap) // 2),
        seed=int(seed) + 202,
    )

    return {
        "demand_estimation_method": "constant_free_prequential_online_mdl",
        "empirical_conversion_constants_used": False,
        "n_subsets": len(rows),
        "subset_M_values": [int(x) for x in ms.tolist()],
        "d_arm_real_tokens_by_M": {
            str(int(r["m_superfamilies"])): int(r["prequential_mdl"]["d_arm_real_tokens"]) for r in rows
        },
        "d_arm_tokens_source_by_M": {
            str(int(r["m_superfamilies"])): str(r.get("d_arm_tokens_source", "unknown")) for r in rows
        },
        "delta_h_univ_cal_by_M": dh_univ,
        "delta_h_spec_cal_by_M": dh_spec,
        **full_traj_fit,
        "pass1_online_mdl_excess": pass1_fit,
        "corpus_two_part_mdl_dictionary_gain": corpus_dict_fit,
        "per_subset_prequential_mdl": {
            f"M{int(r['m_superfamilies'])}": dict(r["prequential_mdl"]) for r in rows
        },
    }


# --------------------------------------------------------------------------- #
# 3. Milestone & Pure-Random sat3600 Supply Extraction (with Eq. 3 Provenance)
# --------------------------------------------------------------------------- #


def _extract_milestone_summary(
    rec: Mapping[str, Any],
    *,
    e_mem_epochs: float | None = None,
    e_gen_source_pool: str | None = None,
    natural_bundle_dir: Path | str | None = None,
) -> dict[str, Any]:
    ms_list = list(rec.get("milestones") or [])
    fin = dict(rec.get("final_milestone") or (ms_list[-1] if ms_list else {}))
    dh_univ = _opt_float(fin.get("delta_h_univ_cal"))
    dh_spec = _opt_float(fin.get("delta_h_spec_cal"))
    if dh_spec is None:
        dh_spec = _opt_float(fin.get("delta_h_spec"))
    dh_useful = (float(dh_univ) + float(dh_spec)) if (dh_univ is not None and dh_spec is not None) else dh_univ
    delta_cal = _opt_float(fin.get("Delta_cal"))
    max_dcal = float(
        (rec.get("online_guardrail") or {}).get(
            "max_delta_cal_observed",
            delta_cal if delta_cal is not None else 0.0,
        )
    )
    guard_viol = bool(
        (rec.get("online_guardrail") or {}).get("guardrail_violated", False)
        or (delta_cal is not None and delta_cal > ONLINE_DELTA_CAL_GUARDRAIL)
        or (max_dcal > ONLINE_DELTA_CAL_GUARDRAIL)
    )
    cal_ms = [m for m in ms_list if float(m.get("Delta_cal") or 0.0) <= ONLINE_DELTA_CAL_GUARDRAIL] or ms_list
    win = extract_e_gen_and_window(cal_ms, e_mem_epochs=e_mem_epochs) if cal_ms else {
        "E_gen_epochs": None,
        "W_window": None,
        "peak_delta_h_univ_cal": dh_univ,
    }
    resolved_egen_pool = e_gen_source_pool or resolve_e_gen_source_pool(rec)
    pcounts = rec.get("parameter_counts") or {}
    out: dict[str, Any] = {
        "run_id": str(rec.get("run_id", "")),
        "scale_tier": _scale_tier_of(rec),
        "P_total": int(pcounts.get("P_total", 0)),
        "P_active": int(pcounts.get("P_active", 0)),
        "delta_h_univ_cal": dh_univ,
        "delta_h_spec_cal": dh_spec,
        "delta_h_useful_cal": dh_useful,
        "delta_h_res": _opt_float(fin.get("delta_h_res")),
        "Delta_cal": delta_cal,
        "max_delta_cal_observed": max_dcal,
        "guardrail_violated": guard_viol,
        "b_ext_3d_cal": _opt_float(fin.get("b_ext_3d_cal")),
        "b_ext_homolog_cal": _opt_float(fin.get("b_ext_homolog_cal")),
        "ddg_unseen_spearman": _opt_float(fin.get("ddg_unseen_spearman")),
        "ddg_seen_spearman": _opt_float(fin.get("ddg_seen_spearman")),
        "ddg_ood_unseen_and_de_novo_spearman": _opt_float(fin.get("ddg_ood_unseen_and_de_novo_spearman")),
        "ddg_overall_spearman": _opt_float(fin.get("ddg_overall_spearman")),
        "lr_contact_p_at_l": _opt_float(fin.get("lr_contact_p_at_l")),
        "lr_contact_auroc": _opt_float(fin.get("lr_contact_auroc")),
        "final_burial_r2": _opt_float(fin.get("final_burial_r2")),
        "peak_burial_r2": _opt_float(fin.get("peak_burial_r2")),
        "erasure_drop": _opt_float(fin.get("erasure_drop")),
        "E_mem_epochs": _opt_float(e_mem_epochs),
        "E_gen_epochs": _opt_float(win.get("E_gen_epochs")),
        "W_window": _opt_float(win.get("W_window")),
        "E_mem_source_pool": EQ3_E_MEM_SOURCE_POOL,
        "E_gen_source_pool": resolved_egen_pool,
        "W_definition": EQ3_W_DEFINITION,
    }

    if str(rec.get("pool_type", "")) == "natural" and ms_list:
        arm = str((rec.get("run_spec") or {}).get("natural_arm_id", "")).strip().upper()
        if arm:
            d_arm, d_src = resolve_natural_arm_real_tokens(
                arm,
                natural_bundle_dir=natural_bundle_dir,
                receipt=rec,
            )
            out["d_arm_real_tokens"] = d_arm
            out["d_arm_tokens_source"] = d_src
            out["prequential_mdl"] = compute_prequential_mdl_demand_bits(
                ms_list,
                d_arm_real_tokens=d_arm,
                delta_cal_max=ONLINE_DELTA_CAL_GUARDRAIL,
            )
    return out


def calibrate_sat3600_supply(
    pure_random_receipts: Sequence[Mapping[str, Any]],
    *,
    require_direct_champion_sat3600: bool = False,
) -> dict[str, dict[str, Any]]:
    """Calibrate `c_inf_per_p_total` (`bits/param`) and `E_mem` from `sat3600` pure-random receipts."""
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in pure_random_receipts:
        rspec = rec.get("run_spec") or {}
        if int(rspec.get("epochs", 0)) < SAT3600_MIN_EPOCHS:
            continue
        fam = _arch_family_of(rec)
        ms = list(rec.get("milestones") or [])
        if ms:
            hill = fit_hill_saturation_curve(
                [float(m["epoch"]) for m in ms],
                [float(m.get("c_total_bpp", 0.0)) for m in ms],
            )
        else:
            hill = dict(rec.get("hill_saturation_fit") or {})
        c_val = _opt_float(hill.get("c_inf_per_p_total"))
        if c_val is None or c_val <= 0.0:
            continue
        by_fam[fam].append(
            {
                "run_id": str(rec.get("run_id", "")),
                "scale_tier": _scale_tier_of(rec),
                "epochs": int(rspec.get("epochs", 0)),
                "c_inf_per_p_total": float(c_val),
                "e_mem_epochs": float(hill.get("e_mem_epochs", 100.0)),
                "hill_r2": float(hill.get("hill_r2", 0.0)),
                "observed_peak_c_bpp": float(hill.get("observed_peak_c_bpp", c_val)),
            }
        )

    out: dict[str, dict[str, Any]] = {}
    for fam, items in sorted(by_fam.items()):
        out[fam] = {
            "arch_family": fam,
            "direct_sat3600_available": True,
            "calibration_source": "direct_sat3600",
            "E_mem_source_pool": EQ3_E_MEM_SOURCE_POOL,
            "n_sat3600_runs": len(items),
            "c_inf_per_p_total": float(np.median([x["c_inf_per_p_total"] for x in items])),
            "E_mem_epochs": float(np.median([x["e_mem_epochs"] for x in items])),
            "median_hill_r2": float(np.median([x["hill_r2"] for x in items])),
            "runs": items,
        }

    for champ_fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
        if champ_fam in out:
            continue
        if require_direct_champion_sat3600:
            raise RuntimeError(
                f"Missing mandatory direct sat3600 pure-random receipt for Champion family {champ_fam!r}"
            )
        moe_anchor = out.get("sota_aido_moe")
        bif_dense = out.get("isd_bifurcated_trimodal_flash_se3_flow") or out.get("isd_bifurcated_flash_se3_flow")
        bif_eng = out.get("isd_bifurcated_trimodal_looped_engram_se3_flow")
        if moe_anchor is None and bif_dense is None:
            raise RuntimeError(
                f"Cannot calibrate c_inf for {champ_fam!r}: no direct or Top-2 MoE sat3600 pure-random receipts found"
            )
        base_moe_c = float((moe_anchor or bif_dense)["c_inf_per_p_total"])  # type: ignore[index]
        base_moe_emem = float((moe_anchor or bif_dense)["E_mem_epochs"])  # type: ignore[index]
        if champ_fam == "isd_champion_moe_engram_attnres_se3":
            if bif_dense is not None and bif_eng is not None and float(bif_dense["c_inf_per_p_total"]) > 0.0:
                eng_ratio = float(
                    np.clip(
                        float(bif_eng["c_inf_per_p_total"]) / float(bif_dense["c_inf_per_p_total"]),
                        0.80,
                        1.05,
                    )
                )
            else:
                eng_ratio = 1.0 - float(BIFURCATED_ENGRAM_FRACTION)
            est_c = base_moe_c * eng_ratio
            src = "surrogate_moe_engram_sat3600"
        else:
            est_c = base_moe_c
            src = "surrogate_moe_sat3600"
        out[champ_fam] = {
            "arch_family": champ_fam,
            "direct_sat3600_available": False,
            "calibration_source": src,
            "E_mem_source_pool": EQ3_E_MEM_SOURCE_POOL,
            "n_sat3600_runs": 0,
            "c_inf_per_p_total": float(est_c),
            "E_mem_epochs": float(base_moe_emem),
            "median_hill_r2": None,
            "runs": [],
        }
    return out


def _solve_bounded_arena_spec(arch_family: str, target_p_total: float) -> tuple[ArenaModelSpec, bool]:
    raw_int = int(round(float(target_p_total)))
    if raw_int < 2_000_000:
        return solve_arena_scale(arch_family, 2_000_000), True
    if raw_int <= 3_500_000_000:
        return solve_arena_scale(arch_family, raw_int), False
    iso_m = min(1750, max(350, int(round(float(raw_int) / 2.9e6))))
    return solve_arena_scale(arch_family, f"{iso_m}m_iso_active"), True


def _build_pure_seq_cross_validation_summary(
    *,
    saturated_demand_anchor_doc: Mapping[str, Any] | None,
    best_champ_m_map: Mapping[int, Mapping[str, Any]],
    m_full: int,
    c_inf_locked: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any] | None:
    """Build side-by-side S3.4 saturated 350M E=40 power-law cross-validation at resolved `m_full`."""
    if not isinstance(saturated_demand_anchor_doc, Mapping):
        return None
    pure_seq_extrap = dict(saturated_demand_anchor_doc.get("superfamily_demand_extrapolation") or {})
    pure_seq_kspec_by_m = dict(pure_seq_extrap.get("K_spec_by_M_bits") or {})
    if len(pure_seq_kspec_by_m) < 2:
        return None

    anchor_nat_rec = (
        best_champ_m_map[max(best_champ_m_map.keys())]
        if best_champ_m_map
        else {"delta_h_univ_cal": 0.28, "delta_h_spec_cal": 0.16}
    )
    pure_seq_spec_vals = list(pure_seq_extrap.get("delta_h_spec_cal_by_M") or [])
    pure_seq_univ_vals = list(pure_seq_extrap.get("delta_h_univ_cal_by_M") or [])
    pure_seq_m_vals = [int(x) for x in (pure_seq_extrap.get("subset_M_values") or sorted(int(k) for k in pure_seq_kspec_by_m))]
    pure_seq_kuniv = _opt_float(pure_seq_extrap.get("K_univ_bits"))
    sat_rows: list[dict[str, Any]] = []
    for idx_m, m_k in enumerate(sorted(int(k) for k in pure_seq_kspec_by_m)):
        champ_m_rec = best_champ_m_map.get(m_k, anchor_nat_rec)
        dh_s = (
            float(pure_seq_spec_vals[idx_m])
            if idx_m < len(pure_seq_spec_vals) and len(pure_seq_m_vals) == len(pure_seq_spec_vals)
            else max(1.0e-6, float(champ_m_rec.get("delta_h_spec_cal") or 1.0e-6))
        )
        dh_u = (
            float(pure_seq_univ_vals[idx_m])
            if idx_m < len(pure_seq_univ_vals) and len(pure_seq_m_vals) == len(pure_seq_univ_vals)
            else float(champ_m_rec.get("delta_h_univ_cal") or 0.0)
        )
        row_d: dict[str, Any] = {
            "m_superfamilies": int(m_k),
            "delta_h_univ_cal": dh_u,
            "delta_h_spec_cal": dh_s,
            "k_spec_subset_bits": float(
                pure_seq_kspec_by_m[str(m_k)] if str(m_k) in pure_seq_kspec_by_m else pure_seq_kspec_by_m[m_k]
            ),
        }
        if pure_seq_kuniv is not None:
            row_d["k_univ_knee_bits"] = float(pure_seq_kuniv)
        sat_rows.append(row_d)

    cv = fit_superfamily_demand_and_extrapolate(
        sat_rows,
        m_full=int(m_full),
        n_bootstrap=max(200, int(n_bootstrap) // 2),
        seed=int(seed) + 303,
    )
    ku_cv = float(cv["K_useful_full_bits"])
    return {
        "source_schema": str(saturated_demand_anchor_doc.get("schema", "s3_4_calibration_and_sizing")),
        "M_full": int(m_full),
        "alpha_hat": float(cv["alpha_hat"]),
        "alpha_ci95": cv["alpha_ci95"],
        "K_univ_bits": float(cv["K_univ_bits"]),
        "K_spec_full_bits": float(cv["K_spec_full_bits"]),
        "K_spec_full_gbits": float(cv["K_spec_full_gbits"]),
        "K_useful_full_bits": ku_cv,
        "K_useful_full_gbits": ku_cv / 1.0e9,
        "K_useful_full_ci95_gbits": cv["K_useful_full_ci95_gbits"],
        "implied_P_total_star_pure_sequence": ku_cv / max(1.0e-6, float(c_inf_locked)),
    }


def compute_panmodal_calibration_and_sizing(
    *,
    dual_pool_receipts: Sequence[Mapping[str, Any]],
    natural_subset_receipts: Sequence[Mapping[str, Any]],
    hetero_receipts: Sequence[Mapping[str, Any]] = (),
    track_a_index_doc: Mapping[str, Any] | None = None,
    track_a_index_sha256: str = "",
    track_b_index_doc: Mapping[str, Any] | None = None,
    track_b_index_sha256: str = "",
    wsd_plan_doc: Mapping[str, Any] | None = None,
    saturated_demand_anchor_doc: Mapping[str, Any] | None = None,
    megacorpus_dir: Path | str | None = None,
    index_base_dir: Path | str | None = None,
    natural_bundle_dir: Path | str | None = None,
    m_full: int | None = None,
    struct_batch_ratio: float = 0.40,
    lock_champion_override: str | None = None,
    require_direct_champion_sat3600: bool = False,
    require_all_champion_subsets: bool = False,
    n_bootstrap: int = 2000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Run transparent Champion selection, constant-free Prequential MDL extrapolation, and Eq. (4) sizing."""
    if lock_champion_override is not None:
        norm_ovr = canonicalize_arena_family(lock_champion_override)
        if norm_ovr not in CHAMPION_ISD_CANDIDATE_FAMILIES:
            raise ValueError(
                f"--lock-champion-family must be one of {CHAMPION_ISD_CANDIDATE_FAMILIES}, got {lock_champion_override!r}"
            )
    else:
        norm_ovr = None

    eff_bundle_dir = _auto_locate_natural_bundle_dir(natural_bundle_dir)
    m_full_info = resolve_real_m_full_from_megacorpus(
        track_index_doc=track_a_index_doc if track_a_index_doc is not None else track_b_index_doc,
        megacorpus_dir=megacorpus_dir,
        fallback_m_full=m_full,
        index_base_dir=index_base_dir,
        natural_bundle_dir=eff_bundle_dir,
    )
    resolved_m_full = int(m_full_info["m_full"])
    m_full_source = str(m_full_info["m_full_source"])

    pure_random_recs = [r for r in dual_pool_receipts if r.get("pool_type") == "pure_random"]
    syn100m_recs = [
        r for r in dual_pool_receipts if r.get("pool_type") == "synthetic" and not _is_hetero_synthetic_receipt(r)
    ]
    syn_hetero_recs = [
        *[r for r in dual_pool_receipts if r.get("pool_type") == "synthetic" and _is_hetero_synthetic_receipt(r)],
        *[r for r in hetero_receipts if r.get("pool_type") == "synthetic"],
    ]
    nat_recs = [
        *[r for r in natural_subset_receipts if r.get("pool_type") == "natural"],
        *[r for r in dual_pool_receipts if r.get("pool_type") == "natural"],
    ]

    supply_table = calibrate_sat3600_supply(
        pure_random_recs,
        require_direct_champion_sat3600=require_direct_champion_sat3600,
    )

    # Index synthetic & natural runs by (arch_family, scale_tier)
    syn100m_by_fam: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in syn100m_recs:
        fam = _arch_family_of(rec)
        tier = _scale_tier_of(rec)
        emem = (supply_table.get(fam) or {}).get("E_mem_epochs")
        syn100m_by_fam[fam][tier] = _extract_milestone_summary(
            rec,
            e_mem_epochs=emem,
            e_gen_source_pool="synthetic_gt_100m",
            natural_bundle_dir=eff_bundle_dir,
        )

    hetero_by_fam: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in syn_hetero_recs:
        fam = _arch_family_of(rec)
        tier = _scale_tier_of(rec)
        emem = (supply_table.get(fam) or {}).get("E_mem_epochs")
        hetero_by_fam[fam][tier] = _extract_milestone_summary(
            rec,
            e_mem_epochs=emem,
            e_gen_source_pool="synthetic_gt_hetero",
            natural_bundle_dir=eff_bundle_dir,
        )

    # natural_by_fam_tier[fam][tier][M_int] -> summary (preferring primary natural_panmodal_subsets over wsdfork)
    natural_by_fam_tier: dict[str, dict[str, dict[int, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    ordered_nat_recs = sorted(
        nat_recs,
        key=lambda r: (1 if _is_wsdfork_natural_receipt(r) else 0, str(r.get("run_id", ""))),
    )
    for rec in ordered_nat_recs:
        fam = _arch_family_of(rec)
        tier = _scale_tier_of(rec)
        arm = str((rec.get("run_spec") or {}).get("natural_arm_id", "")).strip().upper()
        if not (arm.startswith("M") and arm[1:].isdigit()):
            continue
        m_int = int(arm[1:])
        if m_int in natural_by_fam_tier[fam][tier]:
            continue
        emem = (supply_table.get(fam) or {}).get("E_mem_epochs")
        natural_by_fam_tier[fam][tier][m_int] = _extract_milestone_summary(
            rec,
            e_mem_epochs=emem,
            e_gen_source_pool=f"natural_subset_M{m_int}",
            natural_bundle_dir=eff_bundle_dir,
        )

    # Assemble transparent per-Champion dossier across all datasets & scale tiers
    fam_a, fam_b = CHAMPION_ISD_CANDIDATE_FAMILIES
    champion_dossiers: dict[str, dict[str, Any]] = {}
    for fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
        all_eval_summaries: list[dict[str, Any]] = [
            *syn100m_by_fam.get(fam, {}).values(),
            *hetero_by_fam.get(fam, {}).values(),
            *(
                m_rec
                for tier_map in natural_by_fam_tier.get(fam, {}).values()
                for m_rec in tier_map.values()
            ),
        ]
        any_viol = any(bool(s.get("guardrail_violated", False)) for s in all_eval_summaries)
        max_dcal_all = max((float(s.get("max_delta_cal_observed") or 0.0) for s in all_eval_summaries), default=0.0)
        champion_dossiers[fam] = {
            "arch_family": fam,
            "uses_engram": fam == "isd_champion_moe_engram_attnres_se3",
            "supply_calibration": supply_table[fam],
            "synthetic_gt_100m_by_tier": dict(syn100m_by_fam.get(fam, {})),
            "synthetic_gt_hetero_by_tier": dict(hetero_by_fam.get(fam, {})),
            "natural_subsets_by_tier": {
                tier: {f"M{m_k}": m_v for m_k, m_v in sorted(m_map.items())}
                for tier, m_map in sorted(natural_by_fam_tier.get(fam, {}).items())
            },
            "n_evaluated_runs": len(all_eval_summaries),
            "max_delta_cal_across_all_runs": max_dcal_all,
            "all_runs_pass_delta_cal_guardrail": (len(all_eval_summaries) > 0) and (not any_viol),
        }

    # Find highest-priority matched natural comparison anchor (preferring 35m_iso_active @ max shared M, else 35m)
    matched_source = None
    matched_tier = None
    matched_m: int | None = None
    rec_a_cmp: dict[str, Any] | None = None
    rec_b_cmp: dict[str, Any] | None = None

    all_nat_tiers = sorted(
        set(natural_by_fam_tier.get(fam_a, {}).keys()) & set(natural_by_fam_tier.get(fam_b, {}).keys()),
        key=lambda t: (0 if t == "35m_iso_active" else (1 if t == "35m" else 2), t),
    )
    for cand_tier in all_nat_tiers:
        shared_ms = sorted(
            set(natural_by_fam_tier[fam_a][cand_tier].keys()) & set(natural_by_fam_tier[fam_b][cand_tier].keys())
        )
        if shared_ms:
            matched_source = "step2_natural_subsets"
            matched_tier = cand_tier
            matched_m = shared_ms[-1]
            rec_a_cmp = natural_by_fam_tier[fam_a][cand_tier][matched_m]
            rec_b_cmp = natural_by_fam_tier[fam_b][cand_tier][matched_m]
            break

    if rec_a_cmp is None or rec_b_cmp is None:
        for src_label, tbl in (
            ("step1_synthetic_gt_hetero", hetero_by_fam),
            ("step1_synthetic_gt_100m", syn100m_by_fam),
        ):
            shared_tiers = sorted(
                set(tbl.get(fam_a, {}).keys()) & set(tbl.get(fam_b, {}).keys()),
                key=lambda t: (0 if t == "35m_iso_active" else (1 if t == "35m" else 2), t),
            )
            if shared_tiers:
                matched_source = src_label
                matched_tier = shared_tiers[0]
                rec_a_cmp = tbl[fam_a][matched_tier]
                rec_b_cmp = tbl[fam_b][matched_tier]
                break

    if rec_a_cmp is None or rec_b_cmp is None:
        raise RuntimeError(
            "Cannot compare Champion families: no matched natural-subset or dual-pool synthetic receipts found for both "
            f"{fam_a!r} and {fam_b!r}"
        )

    pass_a = bool(champion_dossiers[fam_a]["all_runs_pass_delta_cal_guardrail"])
    pass_b = bool(champion_dossiers[fam_b]["all_runs_pass_delta_cal_guardrail"])
    if not pass_a and not pass_b:
        raise RuntimeError(
            f"Both Champion families violated online calibration guardrail Delta_cal <= {ONLINE_DELTA_CAL_GUARDRAIL}"
        )

    c_inf_a = float(supply_table[fam_a]["c_inf_per_p_total"])
    c_inf_b = float(supply_table[fam_b]["c_inf_per_p_total"])
    useful_a = float(rec_a_cmp["delta_h_useful_cal"] or 0.0)
    useful_b = float(rec_b_cmp["delta_h_useful_cal"] or 0.0)
    univ_a = float(rec_a_cmp["delta_h_univ_cal"] or 0.0)
    univ_b = float(rec_b_cmp["delta_h_univ_cal"] or 0.0)
    dcal_a = float(rec_a_cmp["Delta_cal"] if rec_a_cmp["Delta_cal"] is not None else 1.0)
    dcal_b = float(rec_b_cmp["Delta_cal"] if rec_b_cmp["Delta_cal"] is not None else 1.0)

    if pass_a and not pass_b:
        data_winner = fam_a
        win_reason = "only_candidate_passing_delta_cal_guardrail"
    elif pass_b and not pass_a:
        data_winner = fam_b
        win_reason = "only_candidate_passing_delta_cal_guardrail"
    elif abs(useful_a - useful_b) > 1.0e-4:
        data_winner = fam_a if useful_a > useful_b else fam_b
        win_reason = "higher_net_calibrated_protein_generalization_delta_h_useful_cal"
    elif abs(univ_a - univ_b) > 1.0e-4:
        data_winner = fam_a if univ_a > univ_b else fam_b
        win_reason = "higher_universal_cross_fold_entropy_reduction_delta_h_univ_cal"
    elif abs(c_inf_a - c_inf_b) > 1.0e-4:
        data_winner = fam_a if c_inf_a > c_inf_b else fam_b
        win_reason = "higher_asymptotic_capacity_efficiency_c_inf_per_p_total"
    else:
        data_winner = fam_a if dcal_a <= dcal_b else fam_b
        win_reason = "lower_holdout_calibration_error_delta_cal"

    locked_champion = norm_ovr if norm_ovr is not None else data_winner

    head_to_head = {
        "comparison_dataset": matched_source,
        "comparison_scale_tier": matched_tier,
        "comparison_superfamilies_M": matched_m,
        "selection_protocol": (
            "1. Hard Delta_cal <= 0.25 bits/res calibration guardrail; "
            "2. Primary net calibrated generalization delta_h_useful_cal = delta_h_univ_cal + delta_h_spec_cal "
            "on largest matched natural subset M; "
            "3. Universal cross-fold delta_h_univ_cal; "
            "4. Asymptotic capacity efficiency c_inf_per_p_total; "
            "5. Lower Delta_cal (zero composite sum scores)."
        ),
        "data_driven_winner": data_winner,
        "locked_champion_family": locked_champion,
        "manual_override_applied": norm_ovr is not None,
        "winning_criterion": "manual_cli_override" if norm_ovr is not None else win_reason,
        "endpoint_comparison": {
            "delta_h_useful_cal": {
                fam_a: useful_a,
                fam_b: useful_b,
                "margin_a_minus_b": useful_a - useful_b,
            },
            "delta_h_univ_cal": {
                fam_a: univ_a,
                fam_b: univ_b,
                "margin_a_minus_b": univ_a - univ_b,
            },
            "delta_h_spec_cal": {
                fam_a: rec_a_cmp.get("delta_h_spec_cal"),
                fam_b: rec_b_cmp.get("delta_h_spec_cal"),
            },
            "c_inf_per_p_total": {
                fam_a: c_inf_a,
                fam_b: c_inf_b,
                "margin_a_minus_b": c_inf_a - c_inf_b,
            },
            "Delta_cal": {
                fam_a: rec_a_cmp.get("Delta_cal"),
                fam_b: rec_b_cmp.get("Delta_cal"),
            },
            "b_ext_3d_cal": {
                fam_a: rec_a_cmp.get("b_ext_3d_cal"),
                fam_b: rec_b_cmp.get("b_ext_3d_cal"),
            },
            "b_ext_homolog_cal": {
                fam_a: rec_a_cmp.get("b_ext_homolog_cal"),
                fam_b: rec_b_cmp.get("b_ext_homolog_cal"),
            },
            "ddg_unseen_spearman": {
                fam_a: rec_a_cmp.get("ddg_unseen_spearman"),
                fam_b: rec_b_cmp.get("ddg_unseen_spearman"),
            },
            "ddg_ood_unseen_and_de_novo_spearman": {
                fam_a: rec_a_cmp.get("ddg_ood_unseen_and_de_novo_spearman"),
                fam_b: rec_b_cmp.get("ddg_ood_unseen_and_de_novo_spearman"),
            },
            "lr_contact_p_at_l": {
                fam_a: rec_a_cmp.get("lr_contact_p_at_l"),
                fam_b: rec_b_cmp.get("lr_contact_p_at_l"),
            },
            "final_burial_r2": {
                fam_a: rec_a_cmp.get("final_burial_r2"),
                fam_b: rec_b_cmp.get("final_burial_r2"),
            },
            "erasure_drop": {
                fam_a: rec_a_cmp.get("erasure_drop"),
                fam_b: rec_b_cmp.get("erasure_drop"),
            },
        },
        "candidates": champion_dossiers,
    }

    # Fit constant-free Prequential MDL superfamily sublinear exponent alpha_hat across M in {500, 1000, 2000}
    champ_nat_tiers = natural_by_fam_tier.get(locked_champion, {})
    best_champ_tier_for_curve: str | None = None
    best_champ_m_map: dict[int, dict[str, Any]] = {}
    for t_pref in ("35m_iso_active", "35m", *sorted(champ_nat_tiers.keys())):
        cand_map = champ_nat_tiers.get(t_pref, {})
        if len(cand_map) > len(best_champ_m_map):
            best_champ_m_map = cand_map
            best_champ_tier_for_curve = t_pref

    if require_all_champion_subsets and not ({500, 1000, 2000} <= set(best_champ_m_map.keys())):
        raise RuntimeError(
            f"--require-all-champion-subsets set, but {locked_champion!r} only has natural subsets "
            f"{sorted(best_champ_m_map.keys())}"
        )

    demand_fit_source = "locked_champion_subsets"
    alpha_donor_cohort: str | None = None
    if len(best_champ_m_map) >= 2:
        preq_rows = [
            {
                "m_superfamilies": int(m_k),
                "d_arm_tokens_source": str(m_v.get("d_arm_tokens_source", "unknown")),
                "prequential_mdl": m_v["prequential_mdl"],
            }
            for m_k, m_v in sorted(best_champ_m_map.items())
        ]
        demand_extrap = fit_prequential_mdl_superfamily_extrapolation(
            preq_rows,
            m_full=resolved_m_full,
            n_bootstrap=int(n_bootstrap),
            seed=int(seed),
        )
        anchor_nat_rec = best_champ_m_map[max(best_champ_m_map.keys())]
    else:
        donor_candidates: list[tuple[int, float, str, str, dict[int, dict[str, Any]]]] = []
        for d_fam, t_dict in natural_by_fam_tier.items():
            for d_tier, m_dict in t_dict.items():
                if len(m_dict) >= 2:
                    max_m_d = max(m_dict.keys())
                    u_score = float(m_dict[max_m_d]["delta_h_useful_cal"] or 0.0)
                    donor_candidates.append((len(m_dict), u_score, d_fam, d_tier, m_dict))
        if not donor_candidates:
            raise RuntimeError(
                "At least 2 completed natural superfamily subsets (e.g. M500, M1000, M2000) "
                "are required to fit sublinear superfamily exponent alpha_hat"
            )
        donor_candidates.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        _, _, donor_fam, donor_tier, donor_map = donor_candidates[0]
        alpha_donor_cohort = f"{donor_fam}@{donor_tier}"
        donor_rows = [
            {
                "m_superfamilies": int(m_k),
                "d_arm_tokens_source": str(m_v.get("d_arm_tokens_source", "unknown")),
                "prequential_mdl": m_v["prequential_mdl"],
            }
            for m_k, m_v in sorted(donor_map.items())
        ]
        donor_fit = fit_prequential_mdl_superfamily_extrapolation(
            donor_rows,
            m_full=resolved_m_full,
            n_bootstrap=int(n_bootstrap),
            seed=int(seed),
        )
        if best_champ_m_map:
            demand_fit_source = "champion_anchor_with_cohort_alpha"
            m_anch_c = max(best_champ_m_map.keys())
            anchor_nat_rec = best_champ_m_map[m_anch_c]
            anch_preq = anchor_nat_rec["prequential_mdl"]
            alpha_hat = float(donor_fit["alpha_hat"])
            k_univ_c = float(anch_preq["K_univ_preq_mdl_bits"])
            k_spec_anch_c = max(1.0, float(anch_preq["K_spec_preq_mdl_bits"]))
            k_spec_full_c = float(k_spec_anch_c * ((float(resolved_m_full) / float(m_anch_c)) ** alpha_hat))
            k_useful_full_c = float(k_univ_c + k_spec_full_c)
            demand_extrap = {
                **donor_fit,
                "alpha_donor_cohort": alpha_donor_cohort,
                "champion_anchor_M": int(m_anch_c),
                "champion_anchor_tier": best_champ_tier_for_curve,
                "K_univ_bits": k_univ_c,
                "K_univ_mbits": k_univ_c / 1.0e6,
                "K_spec_full_bits": k_spec_full_c,
                "K_spec_full_gbits": k_spec_full_c / 1.0e9,
                "K_useful_full_bits": k_useful_full_c,
                "K_useful_full_mbits": k_useful_full_c / 1.0e6,
                "K_useful_full_gbits": k_useful_full_c / 1.0e9,
            }
        else:
            demand_fit_source = "cohort_subsets_only"
            anchor_nat_rec = donor_map[max(donor_map.keys())]
            demand_extrap = {**donor_fit, "alpha_donor_cohort": alpha_donor_cohort}

    demand_extrap["demand_fit_source"] = demand_fit_source
    demand_extrap["m_full_source"] = m_full_source

    c_inf_locked = float(supply_table[locked_champion]["c_inf_per_p_total"])
    pure_seq_cross_val = _build_pure_seq_cross_validation_summary(
        saturated_demand_anchor_doc=saturated_demand_anchor_doc,
        best_champ_m_map=best_champ_m_map,
        m_full=resolved_m_full,
        c_inf_locked=c_inf_locked,
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
    )

    # Summarize Stage-3 Dual-Track Megacorpus Indices
    megacorpus_summary: dict[str, Any] = {}
    for trk_id, idx_doc, idx_sha in (
        (TRACK_A_ID, track_a_index_doc, track_a_index_sha256),
        (TRACK_B_ID, track_b_index_doc, track_b_index_sha256),
    ):
        if idx_doc is None:
            continue
        seq_toks = int(idx_doc.get("total_sequence_tokens", 0))
        res_3d = int(idx_doc.get("total_residues_3d", 0))
        comb_toks = max(1, seq_toks + res_3d)
        trk_m_info = resolve_real_m_full_from_megacorpus(
            track_index_doc=idx_doc,
            megacorpus_dir=megacorpus_dir,
            fallback_m_full=resolved_m_full,
            index_base_dir=index_base_dir,
            natural_bundle_dir=eff_bundle_dir,
        )
        megacorpus_summary[trk_id] = {
            "index_sha256": idx_sha,
            "total_sequences": int(idx_doc.get("total_sequences", 0)),
            "total_sequence_tokens": seq_toks,
            "total_structures_3d": int(idx_doc.get("total_structures_3d", 0)),
            "total_residues_3d": res_3d,
            "total_combined_tokens": int(idx_doc.get("total_combined_tokens", comb_toks)),
            "corpus_3d_residue_fraction": float(res_3d) / float(comb_toks),
            "n_seq_shards": len(idx_doc.get("seq_shards", ())),
            "n_struct3d_shards": len(idx_doc.get("struct3d_shards", ())),
            "n_distinct_annotated_families": int(trk_m_info["m_full"]),
            "m_full_source": str(trk_m_info["m_full_source"]),
            "composition": dict(idx_doc.get("composition") or {}),
        }

    # Solve Eq. (4): P* = [K_useful - B_ext]_+ / c_inf
    k_useful_bits = float(demand_extrap["K_useful_full_bits"])

    b_ext_3d_bpr = max(0.0, float(anchor_nat_rec.get("b_ext_3d_cal") or 0.0))
    b_ext_hom_bpr = max(0.0, float(anchor_nat_rec.get("b_ext_homolog_cal") or 0.0))
    dh_useful_anch = max(1.0e-4, float(anchor_nat_rec.get("delta_h_useful_cal") or 0.35))
    cond_unload_frac = min(
        0.75,
        max(0.0, (float(struct_batch_ratio) * b_ext_3d_bpr + b_ext_hom_bpr) / dh_useful_anch),
    )
    b_ext_conditioned_bits = float(k_useful_bits * cond_unload_frac)

    # 1. Pure-Sequence-Capable Flagship Sizing (B_ext = 0 at inference)
    p_star_pure_analytical = k_useful_bits / max(1.0e-6, c_inf_locked)
    spec_pure, clamped_pure = _solve_bounded_arena_spec(locked_champion, p_star_pure_analytical)
    brk_pure = exact_arena_param_breakdown(spec_pure)
    eta_pure = (c_inf_locked * float(brk_pure["P_total"])) / max(1.0, k_useful_bits)

    # 2. Pan-Modal Conditioned Sizing (B_ext > 0 unloaded at inference)
    net_demand_cond_bits = max(0.0, k_useful_bits - b_ext_conditioned_bits)
    p_star_cond_analytical = net_demand_cond_bits / max(1.0e-6, c_inf_locked)
    spec_cond, clamped_cond = _solve_bounded_arena_spec(locked_champion, p_star_cond_analytical)
    brk_cond = exact_arena_param_breakdown(spec_cond)
    eta_cond = (c_inf_locked * float(brk_cond["P_total"])) / max(1.0, net_demand_cond_bits)

    # 3. Canonical Production Iso-Active Tiers (350m_iso_active, 650m_iso_active, 1000m_iso_active)
    production_tier_table: dict[str, dict[str, Any]] = {}
    for tier_id in CANONICAL_PRODUCTION_TIERS:
        sp_t = solve_arena_scale(locked_champion, tier_id)
        brk_t = exact_arena_param_breakdown(sp_t)
        p_tot_t = float(brk_t["P_total"])
        production_tier_table[tier_id] = {
            "scale_tier": tier_id,
            "model_spec": sp_t.to_dict(),
            "parameter_counts": brk_t,
            "supply_capacity_bits": c_inf_locked * p_tot_t,
            "supply_capacity_gbits": (c_inf_locked * p_tot_t) / 1.0e9,
            "eta_pure_sequence_b_ext_0": (c_inf_locked * p_tot_t) / max(1.0, k_useful_bits),
            "eta_panmodal_conditioned": (c_inf_locked * p_tot_t) / max(1.0, net_demand_cond_bits),
        }

    best_prod_tier = min(
        ("650m_iso_active", "1000m_iso_active"),
        key=lambda tid: abs(math.log(max(1.0e-6, float(production_tier_table[tid]["eta_pure_sequence_b_ext_0"])))),
    )
    if p_star_pure_analytical < 600_000_000:
        rec_tier = spec_pure.scale_tier
        rec_model_spec = spec_pure.to_dict()
        rec_param_counts = brk_pure
    else:
        rec_tier = best_prod_tier
        rec_model_spec = production_tier_table[best_prod_tier]["model_spec"]
        rec_param_counts = production_tier_table[best_prod_tier]["parameter_counts"]

    prov = collect_runtime_provenance(
        {
            "m_full": resolved_m_full,
            "m_full_source": m_full_source,
            "struct_batch_ratio": float(struct_batch_ratio),
            "locked_champion_family": locked_champion,
            "demand_fit_source": demand_fit_source,
            "demand_estimation_method": "constant_free_prequential_online_mdl",
            "track_a_index_sha256": track_a_index_sha256,
            "track_b_index_sha256": track_b_index_sha256,
        },
        repo_root=REPO_ROOT,
    )

    payload: dict[str, Any] = {
        "schema": PANMODAL_SIZING_SCHEMA,
        "created_utc": _now_utc(),
        "git_commit": prov["git_commit"],
        "config_sha256": prov["config_sha256"],
        "provenance": prov,
        "m_full": resolved_m_full,
        "m_full_source": m_full_source,
        "m_full_resolution": m_full_info,
        "locked_champion_family": locked_champion,
        "recommended_flagship_tier": rec_tier,
        "recommended_flagship_model_spec": rec_model_spec,
        "recommended_flagship_parameter_counts": rec_param_counts,
        "champion_head_to_head": head_to_head,
        "pure_random_sat3600_supply": supply_table,
        "superfamily_demand_extrapolation": demand_extrap,
        "prequential_mdl_demand": {
            "M_full": resolved_m_full,
            "m_full_source": m_full_source,
            "alpha_hat": float(demand_extrap["alpha_hat"]),
            "K_univ_preq_mdl_bits": float(demand_extrap["K_univ_bits"]),
            "K_spec_preq_mdl_full_bits": float(demand_extrap["K_spec_full_bits"]),
            "K_spec_preq_mdl_full_gbits": float(demand_extrap["K_spec_full_gbits"]),
            "K_useful_preq_mdl_full_bits": k_useful_bits,
            "K_useful_preq_mdl_full_gbits": k_useful_bits / 1.0e9,
            "pass1_online_mdl_excess": demand_extrap["pass1_online_mdl_excess"],
            "corpus_two_part_mdl_dictionary_gain": demand_extrap["corpus_two_part_mdl_dictionary_gain"],
        },
        "s3_4_saturated_subset_cross_validation": pure_seq_cross_val,
        "stage3_megacorpus_tracks": megacorpus_summary,
        "wsd_bifurcation_plan_summary": dict(wsd_plan_doc) if isinstance(wsd_plan_doc, Mapping) else None,
        "eq4_single_shot_sizing": {
            "equation": "P_total* = [K_useful(M_full) - B_ext]_+ / c_inf",
            "demand_estimation_method": "constant_free_prequential_online_mdl",
            "m_full": resolved_m_full,
            "m_full_source": m_full_source,
            "locked_champion_family": locked_champion,
            "c_inf_per_p_total_bpp": c_inf_locked,
            "c_inf_calibration_source": supply_table[locked_champion]["calibration_source"],
            "K_useful_full_bits": k_useful_bits,
            "K_useful_full_gbits": k_useful_bits / 1.0e9,
            "s3_4_cross_validation_K_useful_full_bits": (
                pure_seq_cross_val["K_useful_full_bits"] if pure_seq_cross_val is not None else None
            ),
            "s3_4_cross_validation_K_useful_full_gbits": (
                pure_seq_cross_val["K_useful_full_gbits"] if pure_seq_cross_val is not None else None
            ),
            "online_delta_cal_guardrail_bits": ONLINE_DELTA_CAL_GUARDRAIL,
            "pure_sequence_b_ext_0_regime": {
                "B_ext_bits": 0.0,
                "K_useful_net_bits": k_useful_bits,
                "P_total_star_analytical": p_star_pure_analytical,
                "P_total_star_realized": int(brk_pure["P_total"]),
                "P_active_realized": int(brk_pure["P_active"]),
                "eta_realized": eta_pure,
                "grid_ceiling_clamped": clamped_pure,
                "solved_model_spec": spec_pure.to_dict(),
                "parameter_counts": brk_pure,
            },
            "panmodal_conditioned_regime": {
                "struct_batch_ratio": float(struct_batch_ratio),
                "b_ext_3d_cal_bpr": b_ext_3d_bpr,
                "b_ext_homolog_cal_bpr": b_ext_hom_bpr,
                "conditioned_unloading_fraction": cond_unload_frac,
                "B_ext_bits": b_ext_conditioned_bits,
                "B_ext_gbits": b_ext_conditioned_bits / 1.0e9,
                "K_useful_net_bits": net_demand_cond_bits,
                "K_useful_net_gbits": net_demand_cond_bits / 1.0e9,
                "P_total_star_analytical": p_star_cond_analytical,
                "P_total_star_realized": int(brk_cond["P_total"]),
                "P_active_realized": int(brk_cond["P_active"]),
                "eta_realized": eta_cond,
                "grid_ceiling_clamped": clamped_cond,
                "solved_model_spec": spec_cond.to_dict(),
                "parameter_counts": brk_cond,
            },
            "canonical_production_iso_active_tiers": production_tier_table,
        },
    }
    assert_no_forbidden_infra_strings(payload, label=PANMODAL_SIZING_SCHEMA)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute Stage-3 Eq. (4) Champion Selection & Prequential MDL Sizing")
    p.add_argument(
        "--dual-pool-runs-dir",
        type=Path,
        default=DEFAULT_PANMODAL_FLAGSHIP_ROOT / "step1_dual_pool" / "runs",
        help="Directory containing dual-pool pure_random (sat3600) & synthetic_gt_100m receipts",
    )
    p.add_argument(
        "--natural-subset-runs-dir",
        type=Path,
        default=DEFAULT_PANMODAL_FLAGSHIP_ROOT / "step2_natural_subsets" / "runs",
        help="Directory containing natural-subset pan-modal M500/M1000/M2000 receipts",
    )
    p.add_argument(
        "--hetero-runs-dir",
        type=Path,
        default=None,
        help="Optional directory containing dual-pool synthetic_gt_hetero receipts",
    )
    p.add_argument(
        "--natural-bundle-dir",
        type=Path,
        default=None,
        help="Natural subset NaturalBundle directory for exact non-padding D_arm_real_tokens",
    )
    p.add_argument(
        "--megacorpus-dir",
        type=Path,
        default=None,
        help="Optional Stage-3 megacorpus root directory containing seq_shards/ & struct3d_shards/ family_id.bin",
    )
    p.add_argument(
        "--megacorpus-index-dir",
        type=Path,
        default=DEFAULT_PANMODAL_FLAGSHIP_ROOT / "megacorpus_indices",
        help="Directory containing track_a_zero_leakage_index.json & track_b_open_comparable_index.json",
    )
    p.add_argument("--track-a-index", type=Path, default=None, help="Explicit path to track_a_zero_leakage_index.json")
    p.add_argument("--track-b-index", type=Path, default=None, help="Explicit path to track_b_open_comparable_index.json")
    p.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_PANMODAL_FLAGSHIP_ROOT / "s3_5_calibration_and_sizing.json",
        help="Destination path for s3_5_calibration_and_sizing.json (+ .sha256)",
    )
    p.add_argument(
        "--m-full",
        type=int,
        default=None,
        help="Optional explicit fallback M_full when neither index composition nor megacorpus family_id.bin is present",
    )
    p.add_argument(
        "--pure-seq-saturated-demand-json",
        type=Path,
        default=None,
        help="Optional sealed 350M E=40 saturated natural-subset superfamily demand anchor JSON for cross-validation",
    )
    p.add_argument("--struct-batch-ratio", type=float, default=0.40)
    p.add_argument("--lock-champion-family", type=str, default=None)
    p.add_argument("--require-direct-champion-sat3600", action="store_true")
    p.add_argument("--require-all-champion-subsets", action="store_true")
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--threads", type=int, default=8)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    enforce_cpu_only_worker_limits(max_threads=min(24, max(1, int(args.threads))), nice_level=15)

    dual_pool_recs = load_verified_arena_receipts(Path(args.dual_pool_runs_dir))
    natural_subset_recs = load_verified_arena_receipts(Path(args.natural_subset_runs_dir))
    hetero_recs = load_verified_arena_receipts(Path(args.hetero_runs_dir)) if args.hetero_runs_dir is not None else []

    idx_dir = Path(args.megacorpus_index_dir) if args.megacorpus_index_dir is not None else None
    ta_p = Path(args.track_a_index) if args.track_a_index is not None else (
        (idx_dir / TRACK_A_DEFAULT_INDEX_FILENAME) if idx_dir is not None else None
    )
    tb_p = Path(args.track_b_index) if args.track_b_index is not None else (
        (idx_dir / TRACK_B_DEFAULT_INDEX_FILENAME) if idx_dir is not None else None
    )

    ta_doc: dict[str, Any] | None = None
    ta_sha = ""
    if ta_p is not None and ta_p.is_file():
        ta_doc, ta_sha = _load_verified_json_doc(ta_p, expected_schema=STAGE3_TRACK_A_INDEX_SCHEMA)

    tb_doc: dict[str, Any] | None = None
    tb_sha = ""
    if tb_p is not None and tb_p.is_file():
        tb_doc, tb_sha = _load_verified_json_doc(tb_p, expected_schema=STAGE3_TRACK_B_INDEX_SCHEMA)

    eff_index_base_dir: Path | None = None
    if ta_p is not None and ta_p.is_file():
        eff_index_base_dir = ta_p.resolve().parent
    elif tb_p is not None and tb_p.is_file():
        eff_index_base_dir = tb_p.resolve().parent
    elif idx_dir is not None and idx_dir.is_dir():
        eff_index_base_dir = idx_dir.resolve()

    wsd_doc: dict[str, Any] | None = None
    if eff_index_base_dir is not None and (eff_index_base_dir / WSD_BIFURCATION_DEFAULT_FILENAME).is_file():
        wsd_doc, _ = _load_verified_json_doc(eff_index_base_dir / WSD_BIFURCATION_DEFAULT_FILENAME)

    sat_anchor_doc: dict[str, Any] | None = None
    default_pure_seq_sizing_path = REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_calibration_and_sizing.json"
    pure_seq_sizing_path = (
        Path(args.pure_seq_saturated_demand_json)
        if args.pure_seq_saturated_demand_json is not None
        else (
            default_pure_seq_sizing_path
            if Path(args.natural_subset_runs_dir).resolve()
            == (REPO_ROOT / DEFAULT_PANMODAL_FLAGSHIP_ROOT / "step2_natural_subsets" / "runs").resolve()
            else None
        )
    )
    if pure_seq_sizing_path is not None and pure_seq_sizing_path.is_file():
        sat_anchor_doc, _ = _load_verified_json_doc(pure_seq_sizing_path)

    payload = compute_panmodal_calibration_and_sizing(
        dual_pool_receipts=dual_pool_recs,
        natural_subset_receipts=natural_subset_recs,
        hetero_receipts=hetero_recs,
        track_a_index_doc=ta_doc,
        track_a_index_sha256=ta_sha,
        track_b_index_doc=tb_doc,
        track_b_index_sha256=tb_sha,
        wsd_plan_doc=wsd_doc,
        saturated_demand_anchor_doc=sat_anchor_doc,
        megacorpus_dir=args.megacorpus_dir,
        index_base_dir=eff_index_base_dir,
        natural_bundle_dir=args.natural_bundle_dir,
        m_full=args.m_full,
        struct_batch_ratio=float(args.struct_batch_ratio),
        lock_champion_override=args.lock_champion_family,
        require_direct_champion_sat3600=bool(args.require_direct_champion_sat3600),
        require_all_champion_subsets=bool(args.require_all_champion_subsets),
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
    )
    out_p = Path(args.output_json)
    write_json_with_sha256(out_p, payload)
    eq4_pure = payload["eq4_single_shot_sizing"]["pure_sequence_b_ext_0_regime"]
    print(
        f"[s3.5-sizing] Locked Champion={payload['locked_champion_family']} | "
        f"M_full={payload['m_full']:,} ({payload['m_full_source']}) | "
        f"alpha_hat={payload['superfamily_demand_extrapolation']['alpha_hat']:.3f} | "
        f"K_useful={payload['eq4_single_shot_sizing']['K_useful_full_gbits']:.3f} Gbit | "
        f"c_inf={payload['eq4_single_shot_sizing']['c_inf_per_p_total_bpp']:.3f} bpp | "
        f"P*(B_ext=0)={eq4_pure['P_total_star_realized']:,} (rec_tier={payload['recommended_flagship_tier']}) -> {out_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
