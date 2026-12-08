#!/usr/bin/env python3
"""Resumable Xirang Open-SOTA Weight Stager & Multi-GPU 3-Track / 7-Pillar Arena Evaluator.

Supports two execution modes:
  1. ``--mode stage`` (zero third-party package requirement; runs natively on CPU staging
     containers as well as full PyTorch environments):
     - Enforces filesystem headroom & root-overlay guardrails so zero bytes touch ``/``.
     - Forces ``TMPDIR``, ``HF_HOME``, and ``HUGGINGFACE_HUB_CACHE`` under ``<weights_root>/.cache``.
     - Resumably pulls & SHA-256-verifies 2025-2026 official open-source SOTA PLMs and core
       official baselines from ``HF_ENDPOINT=https://hf-mirror.com`` and GitHub Releases/Blobs.
     - Verifies ``config.json`` and ``.safetensors`` binary tensor-table integrity.
     - Atomically writes ``open_sota_inventory.json`` (+ ``.sha256``) after every checkpoint.

  2. ``--mode eval`` (all-rank ``torchrun`` DDP parallel evaluation across 1-64 GPUs):
     - Evaluates staged Open-SOTA and baseline PLMs head-to-head across all 3 arena tracks:
         * ``pure_seq``     (Pure-Sequence Mode, $Z = \\varnothing$)
         * ``3d_cond``      (3D Structure-Conditioned Mode, $Z_{\\mathrm{3D}}$)
         * ``homolog_cond`` (Homolog-Context Mode, $K=4$ homologs $Z_{\\mathrm{hom}}$)
     - Measures all 7 quantitative capability pillars on ``Stage2Bundle`` and/or ``OpenAuditBundle``:
         (1) 3-tier calibrated entropies ($H_{\\mathrm{train}}, H_{\\mathrm{hom}}, H_{\\mathrm{uf,cal}}, \\Delta_{\\mathrm{cal}}, \\Delta h_{\\mathrm{univ,cal}}$),
         (2) 16-stratum MDM generative NELBO & high-mask OOD jump,
         (3) Realized 3D external supply ($b_{\\mathrm{ext,3D}}$, $b_{\\mathrm{ext}}$ vs shuffled 3D),
         (4) Realized Homolog ($K=4$) external supply ($b_{\\mathrm{ext,hom}}$, $b_{\\mathrm{ext}}$ vs shuffled homologs),
         (5) Zero-shot MegaScale $\\Delta\\Delta G$ Spearman ($\\rho_{\\mathrm{seen}}, \\rho_{\\mathrm{unseen}}$),
         (6) Unseen-fold long-range ($|i-j| \\ge 24$) contact ``AUROC`` & ``P@L`` (APC & linear probe),
         (7) 4-depth layerwise ``burial R^2`` (``stem / mid1 / mid2 / final`` & ``erasure_drop``).
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_HF_MIRROR = "https://hf-mirror.com"
DEFAULT_GITHUB_API = "https://api.github.com"
EVAL_REPORT_SCHEMA = "open_sota_panmodal_arena_eval_2026"

# Self-contained infra-hygiene regex matching src/capability/supply_demand/spec.py:FORBIDDEN_INFRA_RE
_FORBIDDEN_INFRA_RE = re.compile(
    r"("
    r"\bpo-[a-z0-9]{8,}\b"
    r"|\bjob-[a-z0-9]{8,}\b"
    r"|\bpod[-_][a-z0-9]{4,}\b"
    r"|\bnode[-_]?\d*\b"
    r"|\bh200[-_][a-z0-9]+\b"
    r"|\bl20[-_]vpn\b"
    r"|\bcompute-tju-l20\b"
    r"|\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"
    r"|\b10036\d{3}\b"
    r")",
    re.IGNORECASE,
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_clean_infra_payload(payload: Any) -> None:
    dumped = json.dumps(payload, sort_keys=True)
    hit = _FORBIDDEN_INFRA_RE.search(dumped)
    if hit is not None:
        raise ValueError(f"Forbidden transient infrastructure identifier in JSON payload: {hit.group(0)!r}")


def _atomic_write_json_with_sha256(path: Path, payload: Any) -> str:
    _assert_clean_infra_payload(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    digest = _sha256_file(path)
    path.with_name(f"{path.name}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def _load_open_sota_roster_specs() -> tuple[str, dict[str, Any], tuple[str, ...], Any, Any]:
    """Load authoritative Open-SOTA specs from ``cohort.py`` (works with or without numpy/torch installed)."""
    try:
        from src.capability.open_model_audit.cohort import (
            OPEN_SOTA_2026_PRIORITY_ORDER,
            OPEN_SOTA_2026_SPECS,
            OPEN_SOTA_INVENTORY_SCHEMA,
            expand_open_sota_model_list,
            resolve_open_sota_spec,
        )

        return (
            OPEN_SOTA_INVENTORY_SCHEMA,
            OPEN_SOTA_2026_SPECS,
            OPEN_SOTA_2026_PRIORITY_ORDER,
            resolve_open_sota_spec,
            expand_open_sota_model_list,
        )
    except ModuleNotFoundError:
        # Stdlib-only loader reading the single authoritative roster section from cohort.py
        cohort_path = REPO_ROOT / "src" / "capability" / "open_model_audit" / "cohort.py"
        src = cohort_path.read_text(encoding="utf-8")
        marker = "OPEN_SOTA_INVENTORY_SCHEMA ="
        idx = src.find(marker)
        if idx < 0:
            raise RuntimeError(f"Could not locate {marker!r} in {cohort_path}")
        ns: dict[str, Any] = {
            "Any": Any,
            "Sequence": Sequence,
            "asdict": asdict,
            "dataclass": dataclass,
        }
        exec(compile(src[idx:], str(cohort_path), "exec"), ns)  # noqa: S102
        return (
            ns["OPEN_SOTA_INVENTORY_SCHEMA"],
            ns["OPEN_SOTA_2026_SPECS"],
            ns["OPEN_SOTA_2026_PRIORITY_ORDER"],
            ns["resolve_open_sota_spec"],
            ns["expand_open_sota_model_list"],
        )


# --------------------------------------------------------------------------- #
# 1. Storage Guardrails & Resumable HTTP / HF-Mirror / GitHub Stager
# --------------------------------------------------------------------------- #


def enforce_weights_storage_guardrails(
    weights_root: Path,
    *,
    allow_small_fs: bool = False,
    min_total_gb: float = 100.0,
    min_free_gb: float = 50.0,
) -> dict[str, Any]:
    """Verify ``weights_root`` is NOT on a small container ``/`` overlay and bind temp/cache dirs inside it."""
    weights_root.mkdir(parents=True, exist_ok=True)
    resolved = weights_root.resolve()
    st_w = os.statvfs(str(resolved))
    total_bytes = int(st_w.f_frsize * st_w.f_blocks)
    free_bytes = int(st_w.f_frsize * st_w.f_bavail)

    st_root = os.statvfs("/")
    root_total_bytes = int(st_root.f_frsize * st_root.f_blocks)
    same_dev_as_root = os.stat(str(resolved)).st_dev == os.stat("/").st_dev

    if not allow_small_fs:
        if same_dev_as_root and root_total_bytes < int(min_total_gb * (1024**3)):
            raise RuntimeError(
                f"Refusing to stage weights onto small root overlay '/' ({root_total_bytes / (1024**3):.1f} GiB total): "
                f"weights_root={resolved} shares device with '/'. Mount shared storage first."
            )
        if total_bytes < int(min_total_gb * (1024**3)):
            raise RuntimeError(
                f"Refusing to stage weights onto small filesystem ({total_bytes / (1024**3):.1f} GiB < {min_total_gb} GiB): "
                f"{resolved}"
            )
        if free_bytes < int(min_free_gb * (1024**3)):
            raise RuntimeError(
                f"Insufficient free disk space on {resolved}: {free_bytes / (1024**3):.1f} GiB < {min_free_gb} GiB"
            )

    cache_root = resolved / ".cache"
    tmp_dir = cache_root / "tmp"
    hf_home = cache_root / "hf_home"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_home / "hub")
    tempfile.tempdir = str(tmp_dir)

    return {
        "filesystem_total_gib": round(total_bytes / float(1024**3), 2),
        "filesystem_free_gib": round(free_bytes / float(1024**3), 2),
        "shares_root_overlay": bool(same_dev_as_root),
    }


def _build_auth_headers(url: str, extra_headers: Mapping[str, str] | None = None) -> dict[str, str]:
    headers: dict[str, str] = {
        "User-Agent": "huggingface_hub/0.26.0 python-urllib/3.10",
    }
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
    if hf_tok and ("hf-mirror.com" in url or "huggingface.co" in url):
        headers["Authorization"] = f"Bearer {hf_tok}"
    elif gh_tok and "github.com" in url:
        headers["Authorization"] = f"Bearer {gh_tok}"
    if extra_headers:
        headers.update(extra_headers)
    return headers


def _http_get_json(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 45.0,
    max_retries: int = 6,
    polite_delay_sec: float = 0.45,
) -> Any:
    if polite_delay_sec > 0.0:
        time.sleep(polite_delay_sec)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers=_build_auth_headers(url, headers))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                wait_s = min(30.0, (2.0**attempt) + 0.5)
                time.sleep(wait_s)
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(20.0, 1.5 * (attempt + 1)))
                continue
            raise
    raise RuntimeError(f"Failed GET JSON {url}: {last_err}")


def _download_range_segment(
    url: str,
    seg_path: Path,
    seg_start: int,
    seg_end_inclusive: int,
    *,
    extra_headers: Mapping[str, str] | None = None,
    timeout: float = 90.0,
    max_retries: int = 8,
) -> bool:
    """Download inclusive byte range ``[seg_start, seg_end_inclusive]`` resumably into ``seg_path``.

    Returns ``True`` on 206 Partial Content completion, or ``False`` if the server ignored ``Range:`` (HTTP 200).
    """
    seg_len = seg_end_inclusive - seg_start + 1
    for attempt in range(max_retries):
        cur = seg_path.stat().st_size if seg_path.is_file() else 0
        if cur > seg_len:
            seg_path.unlink(missing_ok=True)
            cur = 0
        if cur == seg_len:
            return True
        req_headers = _build_auth_headers(url, extra_headers)
        req_headers["Range"] = f"bytes={seg_start + cur}-{seg_end_inclusive}"
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                code = int(getattr(resp, "status", 200) or 200)
                if code != 206:
                    return False
                with seg_path.open("ab" if cur > 0 else "wb") as out_fh:
                    while True:
                        chunk = resp.read(2 * 1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
            if seg_path.stat().st_size == seg_len:
                return True
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                seg_path.unlink(missing_ok=True)
            if attempt + 1 < max_retries and exc.code in (416, 429, 500, 502, 503, 504):
                time.sleep(min(20.0, (1.8**attempt) + 0.3))
                continue
            raise
        except Exception:
            if attempt + 1 < max_retries:
                time.sleep(min(15.0, 1.5 * (attempt + 1)))
                continue
            raise
    raise RuntimeError(f"Exhausted retries downloading range segment {seg_path.name}")


def _resumable_download_file(
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
    timeout: float = 90.0,
    max_retries: int = 8,
    num_connections: int = 8,
) -> dict[str, Any]:
    """Resumably stream ``url`` into ``dest`` with multi-stream HTTP ``Range:`` & SHA-256 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    sidecar = dest.with_name(f"{dest.name}.sha256")

    if dest.is_file():
        cur_sz = dest.stat().st_size
        if expected_size is None or cur_sz == int(expected_size):
            if expected_sha256:
                cached_sha = (
                    sidecar.read_text(encoding="utf-8").split()[0].strip().lower()
                    if sidecar.is_file()
                    else _sha256_file(dest)
                )
                if cached_sha == expected_sha256.lower():
                    if not sidecar.is_file():
                        sidecar.write_text(f"{cached_sha}  {dest.name}\n", encoding="utf-8")
                    return {"size_bytes": int(cur_sz), "sha256": cached_sha, "reused": True}
            elif cur_sz > 0:
                cached_sha = (
                    sidecar.read_text(encoding="utf-8").split()[0].strip().lower()
                    if sidecar.is_file()
                    else _sha256_file(dest)
                )
                if not sidecar.is_file():
                    sidecar.write_text(f"{cached_sha}  {dest.name}\n", encoding="utf-8")
                return {"size_bytes": int(cur_sz), "sha256": cached_sha, "reused": True}

    part_path = dest.with_name(f".{dest.name}.part")

    # Fast parallel multi-connection HTTP Range path for large blobs (>= 24 MiB)
    n_conn = max(1, int(num_connections))
    if (
        n_conn > 1
        and expected_size is not None
        and int(expected_size) >= 24 * 1024 * 1024
        and not part_path.is_file()
    ):
        tot = int(expected_size)
        chunk_sz = (tot + n_conn - 1) // n_conn
        segments: list[tuple[Path, int, int]] = []
        for idx in range(n_conn):
            s0 = idx * chunk_sz
            if s0 >= tot:
                break
            s1 = min(tot - 1, s0 + chunk_sz - 1)
            segments.append((dest.with_name(f".{dest.name}.seg{idx:02d}"), s0, s1))

        with ThreadPoolExecutor(max_workers=len(segments)) as pool:
            futs = [
                pool.submit(
                    _download_range_segment,
                    url,
                    sp,
                    s0,
                    s1,
                    extra_headers=extra_headers,
                    timeout=timeout,
                    max_retries=max_retries,
                )
                for sp, s0, s1 in segments
            ]
            ok_all = all(f.result() for f in futs)

        if ok_all:
            h = hashlib.sha256()
            merged_sz = 0
            with part_path.open("wb") as out_fh:
                for sp, _s0, _s1 in segments:
                    with sp.open("rb") as in_fh:
                        for buf in iter(lambda: in_fh.read(4 * 1024 * 1024), b""):
                            out_fh.write(buf)
                            h.update(buf)
                            merged_sz += len(buf)
            for sp, _s0, _s1 in segments:
                sp.unlink(missing_ok=True)
            if merged_sz != tot:
                part_path.unlink(missing_ok=True)
                raise RuntimeError(f"Segmented size mismatch for {dest.name}: {merged_sz} != {tot}")
            digest = h.hexdigest()
            if expected_sha256 and digest.lower() != expected_sha256.lower():
                part_path.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 verification failed for {dest.name}: got {digest}, expected {expected_sha256}"
                )
            os.replace(part_path, dest)
            sidecar.write_text(f"{digest}  {dest.name}\n", encoding="utf-8")
            return {"size_bytes": int(merged_sz), "sha256": digest, "reused": False}
        for sp, _s0, _s1 in segments:
            sp.unlink(missing_ok=True)

    last_err: Exception | None = None

    for attempt in range(max_retries):
        existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
        if expected_size is not None and existing_bytes > int(expected_size):
            part_path.unlink(missing_ok=True)
            existing_bytes = 0

        if expected_size is not None and existing_bytes == int(expected_size) and expected_size > 0:
            break

        req_headers = _build_auth_headers(url, extra_headers)
        if existing_bytes > 0:
            req_headers["Range"] = f"bytes={existing_bytes}-"
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                code = int(getattr(resp, "status", 200) or 200)
                mode = "ab" if (existing_bytes > 0 and code == 206) else "wb"
                with part_path.open(mode) as out_fh:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
            final_sz = part_path.stat().st_size
            if expected_size is not None and final_sz != int(expected_size):
                raise IOError(f"Incomplete download for {dest.name}: got {final_sz} bytes, expected {expected_size}")
            break
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 416:
                part_path.unlink(missing_ok=True)
            if attempt + 1 < max_retries and exc.code in (416, 429, 500, 502, 503, 504):
                time.sleep(min(30.0, (2.0**attempt) + 0.5))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(25.0, 2.0 * (attempt + 1)))
                continue
            raise
    else:
        raise RuntimeError(f"Exhausted retries downloading {url} -> {dest}: {last_err}")

    actual_sz = part_path.stat().st_size
    if expected_size is not None and actual_sz != int(expected_size):
        raise RuntimeError(f"Size mismatch for {dest.name}: {actual_sz} != {expected_size}")
    digest = _sha256_file(part_path)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 verification failed for {dest.name}: got {digest}, expected {expected_sha256}"
        )
    os.replace(part_path, dest)
    sidecar.write_text(f"{digest}  {dest.name}\n", encoding="utf-8")
    return {"size_bytes": int(actual_sz), "sha256": digest, "reused": False}


def _should_keep_hf_file(
    rfilename: str,
    all_filenames: set[str],
    ignore_patterns: Sequence[str],
    prefer_safetensors: bool,
) -> bool:
    if rfilename in (".gitattributes", ".gitignore"):
        return False
    for pat in ignore_patterns:
        if fnmatch.fnmatch(rfilename, pat) or fnmatch.fnmatch(Path(rfilename).name, pat):
            return False
    has_st = any(fn.endswith(".safetensors") for fn in all_filenames)
    if prefer_safetensors and has_st:
        low = Path(rfilename).name.lower()
        if low.endswith((".bin", ".bin.index.json", ".h5", ".ot", ".msgpack")):
            return False
    return True


def verify_staged_checkpoint_dir(ckpt_dir: Path, spec: Any) -> dict[str, Any]:
    """Validate ``config.json`` and binary ``.safetensors`` / ``.pt`` structure without requiring GPU."""
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Missing checkpoint directory: {ckpt_dir}")

    checks: dict[str, Any] = {
        "config_valid": None,
        "safetensors_headers_valid": None,
        "n_weight_files": 0,
        "n_tensors_header_checked": 0,
    }
    cfg_p = ckpt_dir / "config.json"
    if cfg_p.is_file():
        cfg_obj = json.loads(cfg_p.read_text(encoding="utf-8"))
        if not isinstance(cfg_obj, dict) or not cfg_obj:
            raise ValueError(f"{spec.model_id}: empty or non-dict config.json")
        checks["config_valid"] = True
        checks["model_type"] = cfg_obj.get("model_type")

    st_files = sorted(ckpt_dir.rglob("*.safetensors"))
    pt_files = sorted(
        p
        for p in ckpt_dir.rglob("*")
        if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt", ".bin") and not p.name.startswith(".")
    )
    checks["n_weight_files"] = len(st_files) + len(pt_files)
    if checks["n_weight_files"] == 0:
        raise RuntimeError(f"{spec.model_id}: zero weight files found under {ckpt_dir}")

    if st_files:
        total_tensors = 0
        for sf in st_files:
            fsize = sf.stat().st_size
            if fsize <= 8:
                raise ValueError(f"{spec.model_id}: truncated safetensors file {sf.name} ({fsize} bytes)")
            with sf.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                if hdr_len <= 0 or 8 + hdr_len > fsize:
                    raise ValueError(
                        f"{spec.model_id}: corrupt safetensors header length {hdr_len} in {sf.name} (size={fsize})"
                    )
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            max_end = 0
            for t_name, meta in hdr.items():
                if t_name == "__metadata__":
                    continue
                total_tensors += 1
                offs = meta.get("data_offsets")
                if isinstance(offs, list) and len(offs) == 2:
                    max_end = max(max_end, int(offs[1]))
            if 8 + hdr_len + max_end != fsize:
                raise ValueError(
                    f"{spec.model_id}: safetensors payload size mismatch in {sf.name}: "
                    f"8 + {hdr_len} + {max_end} != {fsize}"
                )
        checks["safetensors_headers_valid"] = True
        checks["n_tensors_header_checked"] = int(total_tensors)

    for pf in pt_files:
        if pf.stat().st_size < 128:
            raise ValueError(f"{spec.model_id}: suspiciously small weight file {pf.name} ({pf.stat().st_size} bytes)")
    return checks


def _stage_extra_asset(
    asset: Any,
    model_dir: Path,
    *,
    hf_endpoint: str,
    github_api: str,
    gh_dir_cache: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    dest = model_dir / asset.rel_dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    kind = asset.asset_kind

    if kind == "hf_file":
        q_path = "/".join(urllib.parse.quote(seg) for seg in asset.remote_ref.split("/"))
        url = f"{hf_endpoint.rstrip('/')}/{asset.repo_id}/resolve/main/{q_path}"
        dl = _resumable_download_file(url, dest, expected_sha256=asset.expected_sha256)
        return {"path": asset.rel_dest, **dl}

    if kind == "gh_contents":
        url = f"{github_api.rstrip('/')}/repos/{asset.repo_id}/contents/{asset.remote_ref}"
        obj = _http_get_json(url)
        if obj.get("encoding") == "base64" and obj.get("content"):
            raw_bytes = base64.b64decode(obj["content"])
            if asset.expected_sha256:
                got = hashlib.sha256(raw_bytes).hexdigest()
                if got.lower() != asset.expected_sha256.lower():
                    raise ValueError(f"SHA-256 mismatch on {asset.rel_dest}: {got} != {asset.expected_sha256}")
            dest.write_bytes(raw_bytes)
            sha = _sha256_file(dest)
            dest.with_name(f"{dest.name}.sha256").write_text(f"{sha}  {dest.name}\n", encoding="utf-8")
            return {"path": asset.rel_dest, "size_bytes": len(raw_bytes), "sha256": sha, "reused": False}
        dl = _resumable_download_file(
            obj["git_url"],
            dest,
            expected_size=int(obj["size"]) if obj.get("size") else None,
            expected_sha256=asset.expected_sha256,
            extra_headers={"Accept": "application/vnd.github.raw+json"},
        )
        return {"path": asset.rel_dest, **dl}

    if kind == "gh_blob":
        parent = str(Path(asset.remote_ref).parent)
        fname = Path(asset.remote_ref).name
        cache_key = (asset.repo_id, parent)
        if cache_key not in gh_dir_cache:
            listing = _http_get_json(f"{github_api.rstrip('/')}/repos/{asset.repo_id}/contents/{parent}")
            gh_dir_cache[cache_key] = {str(it["name"]): it for it in listing if isinstance(it, Mapping)}
        entry = gh_dir_cache[cache_key].get(fname)
        if entry is None:
            raise FileNotFoundError(f"GitHub tree {asset.repo_id}/{parent} missing {fname!r}")
        dl = _resumable_download_file(
            str(entry["git_url"]),
            dest,
            expected_size=int(entry["size"]) if entry.get("size") else None,
            expected_sha256=asset.expected_sha256,
            extra_headers={"Accept": "application/vnd.github.raw+json"},
        )
        return {"path": asset.rel_dest, **dl}

    if kind == "gh_release_concat":
        # Reuse already-merged & SHA-256-verified output if present!
        sidecar = dest.with_name(f"{dest.name}.sha256")
        if dest.is_file() and asset.expected_sha256:
            cur_sha = (
                sidecar.read_text(encoding="utf-8").split()[0].strip().lower()
                if sidecar.is_file()
                else _sha256_file(dest)
            )
            if cur_sha == asset.expected_sha256.lower():
                if not sidecar.is_file():
                    sidecar.write_text(f"{cur_sha}  {dest.name}\n", encoding="utf-8")
                return {
                    "path": asset.rel_dest,
                    "size_bytes": int(dest.stat().st_size),
                    "sha256": cur_sha,
                    "reused": True,
                }

        tag, parts_csv = asset.remote_ref.split(":", 1)
        part_names = [p.strip() for p in parts_csv.split(",") if p.strip()]
        rel = _http_get_json(f"{github_api.rstrip('/')}/repos/{asset.repo_id}/releases/tags/{tag}")
        assets_by_name = {str(a["name"]): a for a in rel.get("assets", [])}
        part_paths: list[Path] = []
        for pname in part_names:
            a_obj = assets_by_name.get(pname)
            if a_obj is None:
                raise FileNotFoundError(f"Release {asset.repo_id}@{tag} missing asset {pname!r}")
            p_dest = dest.parent / f".{pname}.shard"
            _resumable_download_file(
                str(a_obj["url"]),
                p_dest,
                expected_size=int(a_obj["size"]),
                extra_headers={"Accept": "application/octet-stream"},
            )
            part_paths.append(p_dest)

        merged_tmp = dest.with_name(f".{dest.name}.concat.tmp")
        h = hashlib.sha256()
        total_written = 0
        with merged_tmp.open("wb") as out_fh:
            for pp in part_paths:
                with pp.open("rb") as in_fh:
                    for chunk in iter(lambda: in_fh.read(4 * 1024 * 1024), b""):
                        out_fh.write(chunk)
                        h.update(chunk)
                        total_written += len(chunk)
        digest = h.hexdigest()
        if asset.expected_sha256 and digest.lower() != asset.expected_sha256.lower():
            merged_tmp.unlink(missing_ok=True)
            raise ValueError(f"Concatenated SHA-256 mismatch for {dest.name}: {digest} != {asset.expected_sha256}")
        os.replace(merged_tmp, dest)
        sidecar.write_text(f"{digest}  {dest.name}\n", encoding="utf-8")
        for pp in part_paths:
            pp.unlink(missing_ok=True)
            pp.with_name(f"{pp.name}.sha256").unlink(missing_ok=True)
        return {"path": asset.rel_dest, "size_bytes": int(total_written), "sha256": digest, "reused": False}

    raise ValueError(f"Unsupported OpenSOTAAssetSpec asset_kind={kind!r}")


def stage_single_checkpoint(
    spec: Any,
    weights_root: Path,
    *,
    hf_endpoint: str = DEFAULT_HF_MIRROR,
    github_api: str = DEFAULT_GITHUB_API,
    num_connections: int = 12,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stage & verify one ``OpenSOTACheckpointSpec`` under ``<weights_root>/<spec.local_subdir>``."""
    t0 = time.perf_counter()
    model_dir = weights_root / spec.local_subdir
    gh_dir_cache: dict[tuple[str, str], dict[str, Any]] = {}
    files_manifest: list[dict[str, Any]] = []

    if spec.source_kind == "hf_mirror":
        meta_url = f"{hf_endpoint.rstrip('/')}/api/models/{spec.upstream_repo}?blobs=true"
        repo_info = _http_get_json(meta_url)
        siblings = repo_info.get("siblings") or []
        all_fnames = {str(s.get("rfilename", "")) for s in siblings}
        kept_siblings = [
            s
            for s in siblings
            if _should_keep_hf_file(
                str(s.get("rfilename", "")),
                all_fnames,
                spec.ignore_patterns,
                spec.prefer_safetensors,
            )
        ]
        if dry_run:
            est_bytes = sum(int((s.get("lfs") or {}).get("size") or s.get("size") or 0) for s in kept_siblings)
            return {
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "tier": spec.tier,
                "family_kind": spec.family_kind,
                "source_kind": spec.source_kind,
                "upstream_repo": spec.upstream_repo,
                "local_subdir": spec.local_subdir,
                "supported_eval_modes": list(spec.supported_eval_modes),
                "status": "dry_run_resolved",
                "planned_file_count": len(kept_siblings) + len(spec.extra_assets),
                "planned_total_bytes": int(est_bytes),
            }

        model_dir.mkdir(parents=True, exist_ok=True)
        for sib in kept_siblings:
            rf = str(sib["rfilename"])
            lfs = sib.get("lfs") or {}
            exp_size = lfs.get("size") if lfs.get("size") is not None else sib.get("size")
            exp_sha = lfs.get("sha256")
            if rf == "model.safetensors" and not exp_sha and spec.expected_sha256:
                exp_sha = spec.expected_sha256
            q_rf = "/".join(urllib.parse.quote(seg) for seg in rf.split("/"))
            dl_url = f"{hf_endpoint.rstrip('/')}/{spec.upstream_repo}/resolve/main/{q_rf}"
            dl_res = _resumable_download_file(
                dl_url,
                model_dir / rf,
                expected_size=int(exp_size) if exp_size is not None else None,
                expected_sha256=str(exp_sha) if exp_sha else None,
                num_connections=num_connections,
            )
            files_manifest.append({"path": rf, **dl_res})

    elif spec.source_kind in ("github_release_concat", "github_tree"):
        if dry_run:
            return {
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "tier": spec.tier,
                "family_kind": spec.family_kind,
                "source_kind": spec.source_kind,
                "upstream_repo": spec.upstream_repo,
                "local_subdir": spec.local_subdir,
                "supported_eval_modes": list(spec.supported_eval_modes),
                "status": "dry_run_resolved",
                "planned_file_count": len(spec.extra_assets),
            }
        model_dir.mkdir(parents=True, exist_ok=True)

    elif spec.source_kind == "composite_alias":
        if dry_run:
            return {
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "tier": spec.tier,
                "family_kind": spec.family_kind,
                "source_kind": spec.source_kind,
                "upstream_repo": spec.upstream_repo,
                "local_subdir": spec.local_subdir,
                "supported_eval_modes": list(spec.supported_eval_modes),
                "status": "dry_run_resolved",
                "planned_file_count": 0,
            }
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"{spec.model_id}: composite model requires base directory {spec.local_subdir!r} to be staged first"
            )
    else:
        raise ValueError(f"{spec.model_id}: unsupported source_kind={spec.source_kind!r}")

    for asset in spec.extra_assets:
        a_res = _stage_extra_asset(
            asset,
            model_dir,
            hf_endpoint=hf_endpoint,
            github_api=github_api,
            gh_dir_cache=gh_dir_cache,
        )
        files_manifest.append(a_res)

    if spec.source_kind == "composite_alias" and not files_manifest:
        for existing_f in sorted(p for p in model_dir.rglob("*") if p.is_file() and not p.name.endswith(".sha256") and not p.name.startswith(".")):
            rel = str(existing_f.relative_to(model_dir))
            sc = existing_f.with_name(f"{existing_f.name}.sha256")
            sha = sc.read_text(encoding="utf-8").split()[0].strip() if sc.is_file() else _sha256_file(existing_f)
            files_manifest.append({"path": rel, "size_bytes": int(existing_f.stat().st_size), "sha256": sha, "reused": True})

    checks = verify_staged_checkpoint_dir(model_dir, spec)
    total_bytes = sum(int(f["size_bytes"]) for f in files_manifest)
    primary_sha = next(
        (
            f["sha256"]
            for f in files_manifest
            if f["path"].endswith(("model.safetensors", "model-00001-of-00013.safetensors", "pytorch_model.bin", ".pth", ".ckpt", "v_48_020.pt"))
        ),
        files_manifest[0]["sha256"] if files_manifest else None,
    )
    return {
        "model_id": spec.model_id,
        "display_name": spec.display_name,
        "tier": spec.tier,
        "family_kind": spec.family_kind,
        "source_kind": spec.source_kind,
        "upstream_repo": spec.upstream_repo,
        "local_subdir": spec.local_subdir,
        "supported_eval_modes": list(spec.supported_eval_modes),
        "approx_params_m": float(spec.approx_params_m),
        "is_moe": bool(spec.is_moe),
        "active_params_m": float(spec.active_params_m) if spec.active_params_m is not None else None,
        "status": "staged_verified",
        "primary_weight_sha256": primary_sha,
        "total_size_bytes": int(total_bytes),
        "total_size_gib": round(total_bytes / float(1024**3), 4),
        "n_files": len(files_manifest),
        "verification": checks,
        "files": files_manifest,
        "notes": spec.notes,
        "stage_wall_sec": round(time.perf_counter() - t0, 2),
        "updated_utc": _now_utc(),
    }


def run_stage_mode(args: argparse.Namespace) -> dict[str, Any]:
    schema_ver, all_specs, _prio, resolve_fn, expand_fn = _load_open_sota_roster_specs()
    weights_root = Path(args.weights_root).expanduser()
    fs_info = enforce_weights_storage_guardrails(
        weights_root,
        allow_small_fs=bool(args.allow_small_fs or args.dry_run),
    )
    hf_endpoint = (args.hf_endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_MIRROR).strip()
    os.environ["HF_ENDPOINT"] = hf_endpoint

    target_ids = expand_fn(args.models)
    inv_path = (
        Path(args.inventory_out).expanduser()
        if args.inventory_out
        else (weights_root / "open_sota_inventory.json")
    )

    existing_records: dict[str, dict[str, Any]] = {}
    for seed_p in (weights_root / "open_sota_inventory.json", inv_path):
        if seed_p.is_file():
            try:
                prev = json.loads(seed_p.read_text(encoding="utf-8"))
                for m_id, rec in (prev.get("models") or {}).items():
                    if isinstance(rec, Mapping):
                        existing_records[str(m_id)] = dict(rec)
            except Exception:
                pass

    for m_id, sp in all_specs.items():
        if m_id not in existing_records:
            existing_records[m_id] = {
                "model_id": sp.model_id,
                "display_name": sp.display_name,
                "tier": sp.tier,
                "family_kind": sp.family_kind,
                "source_kind": sp.source_kind,
                "upstream_repo": sp.upstream_repo,
                "local_subdir": sp.local_subdir,
                "supported_eval_modes": list(sp.supported_eval_modes),
                "approx_params_m": float(sp.approx_params_m),
                "is_moe": bool(sp.is_moe),
                "active_params_m": float(sp.active_params_m) if sp.active_params_m is not None else None,
                "status": "pending",
                "notes": sp.notes,
            }

    def _build_inventory_doc() -> dict[str, Any]:
        counts: dict[str, int] = defaultdict(int)
        staged_bytes = 0
        seen_subdirs: set[str] = set()
        for rec in existing_records.values():
            st = str(rec.get("status", "pending"))
            counts[st] += 1
            if st == "staged_verified":
                sub = str(rec.get("local_subdir", ""))
                if sub not in seen_subdirs:
                    seen_subdirs.add(sub)
                    staged_bytes += int(rec.get("total_size_bytes") or 0)
        return {
            "schema_version": schema_ver,
            "updated_utc": _now_utc(),
            "hf_mirror_endpoint": hf_endpoint,
            "storage_summary": {
                **fs_info,
                "total_unique_staged_bytes": int(staged_bytes),
                "total_unique_staged_gib": round(staged_bytes / float(1024**3), 4),
            },
            "status_counts": dict(sorted(counts.items())),
            "requested_models": list(target_ids),
            "models": {k: existing_records[k] for k in sorted(existing_records)},
        }

    def _flush_inventory() -> dict[str, Any]:
        doc = _build_inventory_doc()
        _atomic_write_json_with_sha256(inv_path, doc)
        root_inv = weights_root / "open_sota_inventory.json"
        if root_inv.resolve() != inv_path.resolve() and not args.dry_run:
            _atomic_write_json_with_sha256(root_inv, doc)
        return doc

    n_failures = 0
    for idx, m_id in enumerate(target_ids, start=1):
        spec = resolve_fn(m_id)
        print(
            f"[{idx}/{len(target_ids)}] Staging {spec.model_id} ({spec.upstream_repo} -> {spec.local_subdir}) ...",
            flush=True,
        )
        existing_records[spec.model_id] = {
            **existing_records.get(spec.model_id, {}),
            "status": "downloading" if not args.dry_run else "probing",
            "updated_utc": _now_utc(),
        }
        if not args.dry_run:
            _flush_inventory()
        try:
            rec = stage_single_checkpoint(
                spec,
                weights_root,
                hf_endpoint=hf_endpoint,
                num_connections=int(args.connections),
                dry_run=bool(args.dry_run),
            )
            existing_records[spec.model_id] = rec
            print(
                f"  -> OK {spec.model_id}: status={rec['status']} "
                f"size={rec.get('total_size_gib', 0)} GiB files={rec.get('n_files', rec.get('planned_file_count'))}",
                flush=True,
            )
        except Exception as exc:
            n_failures += 1
            existing_records[spec.model_id] = {
                **existing_records.get(spec.model_id, {}),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "updated_utc": _now_utc(),
            }
            print(f"  -> FAILED {spec.model_id}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            if args.fail_fast:
                _flush_inventory()
                raise
        _flush_inventory()

    final_doc = _flush_inventory()
    if n_failures > 0 and args.strict_all:
        raise RuntimeError(f"{n_failures} checkpoint(s) failed during staging")
    return final_doc


# --------------------------------------------------------------------------- #
# 2. Multi-GPU 3-Track x 7-Pillar Open-SOTA Arena Evaluation (--mode eval)
# --------------------------------------------------------------------------- #


def _reconstruct_ncaco_from_trace(trace_xyz: Any) -> Any:
    """Reconstruct canonical peptide ``(L, 4, 3)`` ``[N, CA, C, O]`` frames from 1-atom trace ``(L, 3)``."""
    import numpy as np

    ca = np.asarray(trace_xyz, dtype=np.float32)
    L = int(ca.shape[0])
    out = np.zeros((L, 4, 3), dtype=np.float32)
    if L == 0:
        return out
    out[:, 1, :] = ca
    if L == 1:
        out[0, 0] = ca[0] + np.array([-1.458, 0.0, 0.0], dtype=np.float32)
        out[0, 2] = ca[0] + np.array([1.525, 0.0, 0.0], dtype=np.float32)
        out[0, 3] = out[0, 2] + np.array([0.0, 1.231, 0.0], dtype=np.float32)
        return out

    tang = np.zeros_like(ca)
    tang[:-1] = ca[1:] - ca[:-1]
    tang[-1] = tang[-2]
    t_norm = np.linalg.norm(tang, axis=-1, keepdims=True)
    tang = np.where(t_norm > 1e-6, tang / np.maximum(t_norm, 1e-6), np.array([1.0, 0.0, 0.0], dtype=np.float32))

    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    perp = np.cross(tang, ref)
    p_norm = np.linalg.norm(perp, axis=-1, keepdims=True)
    alt_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    perp = np.where(p_norm > 1e-4, perp / np.maximum(p_norm, 1e-6), np.cross(tang, alt_ref))
    perp = perp / np.maximum(np.linalg.norm(perp, axis=-1, keepdims=True), 1e-6)
    binorm = np.cross(tang, perp)

    out[:, 0, :] = ca - 1.458 * (0.85 * tang - 0.52 * perp)  # N
    out[:, 2, :] = ca + 1.525 * (0.85 * tang + 0.52 * perp)  # C
    out[:, 3, :] = out[:, 2, :] + 1.231 * binorm  # O
    return out


def _apc_cosine_scores(h_mat: Any) -> Any:
    import numpy as np

    norms = np.linalg.norm(h_mat, axis=-1, keepdims=True)
    hn = h_mat / np.maximum(norms, 1e-8)
    sim = hn @ hn.T
    row_m = sim.mean(axis=1, keepdims=True)
    col_m = sim.mean(axis=0, keepdims=True)
    tot_m = float(sim.mean())
    apc = sim - (row_m * col_m) / (tot_m if abs(tot_m) > 1e-8 else 1.0)
    return 0.5 * (apc + apc.T)


def _fit_ridge_regression(x_tr: Any, y_tr: Any, l2_reg: float = 25.0) -> tuple[Any, float]:
    import numpy as np

    x_mean = x_tr.mean(axis=0, keepdims=True)
    y_mean = float(y_tr.mean())
    xc = x_tr - x_mean
    yc = y_tr - y_mean
    d = xc.shape[1]
    lhs = xc.T @ xc + float(l2_reg) * np.eye(d, dtype=np.float64)
    rhs = xc.T @ yc
    w = np.linalg.solve(lhs, rhs)
    b = float(y_mean - float((x_mean @ w).squeeze()))
    return w, b


def _packed_store_to_audit_records(
    store: Any,
    split_name: str,
    *,
    cath_h_list: Sequence[str] | None = None,
    max_seqs: int = 0,
) -> list[Any]:
    from src.capability.open_model_audit.cohort import AuditSequenceRecord, cath_topology_of, seq_sha256
    from src.capability.open_model_audit.metrics import AA20

    n_take = int(store.n_sequences) if max_seqs <= 0 else min(int(store.n_sequences), int(max_seqs))
    records: list[AuditSequenceRecord] = []
    for idx in range(n_take):
        s0 = int(store.offsets[idx])
        s1 = int(store.offsets[idx + 1])
        toks = store.tokens_flat[s0:s1]
        seq = "".join(AA20[int(t)] for t in toks if 0 <= int(t) < 20)
        if len(seq) < 8:
            continue
        ch = str(cath_h_list[idx]) if (cath_h_list is not None and idx < len(cath_h_list)) else ""
        records.append(
            AuditSequenceRecord(
                record_id=f"{split_name}_{idx:05d}",
                split=split_name,
                sub_stratum=split_name,
                sequence=seq,
                seq_len=len(seq),
                seq_sha256=seq_sha256(seq),
                cath_h=ch,
                cath_t=cath_topology_of(ch) if ch else "",
            )
        )
    return records


def _detect_stage2_arm_id(stage2_bundle: Any, requested_arm: str) -> str:
    if requested_arm and requested_arm != "auto":
        return requested_arm
    if getattr(stage2_bundle, "arm_ids", None):
        return str(stage2_bundle.arm_ids[0])
    splits_dir = stage2_bundle.root / "splits"
    found = sorted(splits_dir.glob("train_*.npz"))
    if found:
        return found[0].stem.removeprefix("train_")
    raise FileNotFoundError(f"Could not auto-detect Stage2Bundle arm_id under {splits_dir}")


def _evaluate_model_3tracks_7pillars(
    spec: Any,
    evaluator: Any,
    *,
    stage2_bundle: Any | None,
    stage2_arm_id: str | None,
    open_audit_bundle: Any | None,
    eval_modes: Sequence[str],
    batch_size: int,
    n_mlm15_draws: int,
    n_loo_probes: int,
    n_mdm_strata: int,
    max_seqs_per_split: int,
    k_homologs: int,
    eval_seed: int,
    ctx: Any,
) -> dict[str, Any]:
    import numpy as np
    import torch

    from src.capability.distributed_eval import (
        broadcast_object_from_rank0,
        build_canonical_batches,
        gather_indexed_objects,
        stripe_canonical_batches,
    )
    from src.capability.multimodal.data import compute_backbone_geom_features, discretize_local_3di_fallback
    from src.capability.open_model_audit.cohort import Paired3DRecord, seq_sha256
    from src.capability.open_model_audit.evaluators import (
        AIDOProteinOpenEvaluator,
        ProfluentE1OpenEvaluator,
        VenusREMOpenEvaluator,
        _extract_calibration_context,
        _strip_private_arrays,
        extract_open_evaluator_hidden_taps,
        run_audit_for_model,
        score_open_evaluator_mutations_log_odds,
    )
    from src.capability.open_model_audit.metrics import AA20, H0_BITS
    from src.capability.panmodal_arena.evaluation import (
        FamilyHomologBank,
        aggregate_megascale_spearman_rows,
        is_near_identical_homolog_sequence,
        parse_megascale_wt_entries,
    )
    from src.capability.supply_demand.objectives import encode_aa_sequence
    from src.capability.synthetic_pool.evaluation import binary_auroc, spearman_corr

    t0 = time.perf_counter()
    active_modes = [m for m in eval_modes if m in spec.supported_eval_modes]
    out: dict[str, Any] = {
        "model_id": spec.model_id,
        "display_name": spec.display_name,
        "tier": spec.tier,
        "upstream_repo": spec.upstream_repo,
        "supported_eval_modes": list(spec.supported_eval_modes),
        "evaluated_modes": active_modes,
        "model_metadata": {
            k: v for k, v in evaluator.metadata().items() if k not in ("checkpoint_dir", "checkpoint_file")
        },
        "tracks": {},
    }

    # Optional full OpenAuditBundle physical exam when --open-audit-bundle is supplied
    if open_audit_bundle is not None:
        audit_rep = run_audit_for_model(
            evaluator,
            open_audit_bundle,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            max_seqs_per_bucket=max_seqs_per_split,
            max_seqs_per_split=max_seqs_per_split,
            max_panel_per_group=max_seqs_per_split,
            eval_seed=eval_seed,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        audit_rep.pop("bundle_dir", None)
        if isinstance(audit_rep.get("model"), dict):
            audit_rep["model"].pop("checkpoint_dir", None)
        out["open_audit_bundle_report"] = audit_rep

    if stage2_bundle is None:
        out["wall_sec"] = round(time.perf_counter() - t0, 3)
        return _strip_private_arrays(out)

    assert stage2_arm_id is not None
    splits = stage2_bundle.load_arm_splits(stage2_arm_id)
    _, tr_meta = stage2_bundle.load_split(f"train_{stage2_arm_id}")
    _, hom_meta = stage2_bundle.load_split(f"eval_unseen_homolog_{stage2_arm_id}")
    uf_split_name = (
        f"eval_unseen_fold_{stage2_arm_id}"
        if (stage2_bundle.root / "splits" / f"eval_unseen_fold_{stage2_arm_id}.npz").is_file()
        else "eval_unseen_fold"
    )
    _, uf_meta = stage2_bundle.load_split(uf_split_name)

    tr_recs = _packed_store_to_audit_records(splits["eval_train_sub"], "eval_train_sub", max_seqs=max_seqs_per_split)
    hom_recs = _packed_store_to_audit_records(
        splits["eval_unseen_homolog"],
        "eval_unseen_homolog",
        cath_h_list=hom_meta["cath_h"].tolist() if "cath_h" in hom_meta else None,
        max_seqs=max_seqs_per_split,
    )
    uf_recs = _packed_store_to_audit_records(
        splits["eval_unseen_fold"],
        "eval_unseen_fold",
        cath_h_list=uf_meta["cath_h"].tolist() if "cath_h" in uf_meta else None,
        max_seqs=max_seqs_per_split,
    )

    homolog_bank: FamilyHomologBank | None = None
    if "cath_h" in tr_meta:
        homolog_bank = FamilyHomologBank(splits["train"], tr_meta["cath_h"].tolist(), max_homologs=k_homologs)

    def _retrieve_homolog_strings(
        cath_keys: Sequence[str],
        *,
        exclude_sequences: Sequence[str],
        max_len: int = 512,
    ) -> list[list[str]]:
        if len(exclude_sequences) != len(cath_keys):
            raise ValueError(
                f"exclude_sequences length ({len(exclude_sequences)}) must match cath_keys ({len(cath_keys)})"
            )
        if homolog_bank is None or not cath_keys:
            return [[] for _ in cath_keys]
        excl_encoded = [encode_aa_sequence(seq_s).astype(np.int64) for seq_s in exclude_sequences]
        h_ids, h_val = homolog_bank.retrieve_batch(
            cath_keys,
            padded_len=max_len,
            device=torch.device("cpu"),
            exclude_sequences=excl_encoded,
            canonical_item_ids=list(range(len(cath_keys))),
            k_homologs=k_homologs,
            seed=eval_seed,
        )
        h_np = h_ids.numpy()
        v_np = h_val.numpy()
        res_strs: list[list[str]] = []
        for b_i in range(len(cath_keys)):
            q_str = exclude_sequences[b_i]
            row_h: list[str] = []
            for slot_j in range(h_np.shape[1]):
                if not v_np[b_i, slot_j]:
                    continue
                s = "".join(AA20[int(t)] for t in h_np[b_i, slot_j] if 0 <= int(t) < 20)
                if s and not is_near_identical_homolog_sequence(q_str, s):
                    row_h.append(s)
            res_strs.append(row_h)
        return res_strs

    domains = stage2_bundle.load_contacts()
    if max_seqs_per_split > 0 and len(domains) > max_seqs_per_split:
        domains = domains[:max_seqs_per_split]

    def _probe_contacts_and_burial(track_mode: str = "pure_seq") -> dict[str, Any]:
        if track_mode != "pure_seq":
            raise ValueError(
                f"Geometric probes (burial R^2 & contact AUROC/P@L) must run strictly in Pure-Sequence Mode "
                f"(B_ext = 0, track_mode='pure_seq'); got {track_mode!r}."
            )
        if not domains:
            return {}

        dom_batches = build_canonical_batches(len(domains), 1)
        my_dom = stripe_canonical_batches(dom_batches, ctx.rank, ctx.world_size)
        loc_payloads: list[tuple[int, dict[str, Any]]] = []

        for cb in my_dom:
            d_i = int(cb.indices[0])
            dom = domains[d_i]
            seq_s = str(dom["sequence"])
            cb_xyz = np.asarray(dom["cb_coords"], dtype=np.float32)
            cb_mask = np.asarray(dom["cb_mask"], dtype=bool)

            # Strictly B_ext = 0: never pass ground-truth 3D coordinates, 3Di, or homologs into geometric probes
            try:
                tap_out = extract_open_evaluator_hidden_taps(
                    evaluator,
                    seq_s,
                    coords=None,
                    three_di_seq=None,
                    homologs=None,
                    k_homologs=0,
                )
            except NotImplementedError:
                continue

            L_eff = int(tap_out["seq_len"])
            cb_xyz_e = cb_xyz[:L_eff]
            cb_mask_e = cb_mask[:L_eff]
            taps_dict = tap_out["taps"]
            taps_np = np.stack(
                [taps_dict[nm].detach().cpu().numpy() for nm in ("stem", "mid1", "mid2", "final")],
                axis=0,
            ).astype(np.float16)
            h_fin = taps_np[-1].astype(np.float32)

            apc_mat = _apc_cosine_scores(h_fin)
            dmat = np.linalg.norm(cb_xyz_e[:, None, :] - cb_xyz_e[None, :, :], axis=-1)
            ii, jj = np.triu_indices(L_eff, k=24)
            valid_pairs = cb_mask_e[ii] & cb_mask_e[jj]
            auc_val = 0.5
            p_at_l_val = 0.0
            if int(valid_pairs.sum()) >= 4:
                y_true = (dmat[ii[valid_pairs], jj[valid_pairs]] < 8.0).astype(np.int64)
                y_score = apc_mat[ii[valid_pairs], jj[valid_pairs]].astype(np.float64)
                if int(y_true.sum()) > 0 and int(y_true.sum()) < len(y_true):
                    auc_val = float(binary_auroc(y_score, y_true))
                    top_k = max(1, min(L_eff, len(y_score)))
                    top_idx = np.argsort(-y_score)[:top_k]
                    p_at_l_val = float(y_true[top_idx].mean())

            bur_true = compute_backbone_geom_features(cb_xyz_e, cb_mask_e)[:, 14].astype(np.float32)
            loc_payloads.append(
                (
                    d_i,
                    {
                        "taps_4": taps_np,
                        "bur_true": bur_true,
                        "cb_mask": cb_mask_e,
                        "auroc": auc_val,
                        "p_at_l": p_at_l_val,
                    },
                )
            )

        gathered = [rec for _idx, rec in gather_indexed_objects(loc_payloads, is_distributed=ctx.is_distributed)]
        summary_p: dict[str, Any] | None = None
        if ctx.is_rank0 and gathered:
            n_tr = max(1, int(0.75 * len(gathered)))
            tr_d = gathered[:n_tr]
            te_d = gathered[n_tr:] if n_tr < len(gathered) else gathered
            burial_by_tap: dict[str, float] = {}
            for t_i, t_nm in enumerate(("stem", "mid1", "mid2", "final")):
                x_tr = np.concatenate([r["taps_4"][t_i][r["cb_mask"]].astype(np.float64) for r in tr_d], axis=0)
                y_tr = np.concatenate([r["bur_true"][r["cb_mask"]].astype(np.float64) for r in tr_d], axis=0)
                x_te = np.concatenate([r["taps_4"][t_i][r["cb_mask"]].astype(np.float64) for r in te_d], axis=0)
                y_te = np.concatenate([r["bur_true"][r["cb_mask"]].astype(np.float64) for r in te_d], axis=0)
                w_b, b_b = _fit_ridge_regression(x_tr, y_tr, l2_reg=25.0)
                pred = x_te @ w_b + b_b
                ss_r = float(np.sum((y_te - pred) ** 2))
                ss_t = float(np.sum((y_te - y_te.mean()) ** 2)) + 1.0e-12
                burial_by_tap[t_nm] = float(1.0 - ss_r / ss_t)
            peak_b = max(burial_by_tap.values())
            fin_b = burial_by_tap["final"]
            summary_p = {
                "n_domains": len(gathered),
                "lr_contact_auroc": float(np.mean([r["auroc"] for r in gathered])),
                "lr_contact_p_at_l": float(np.mean([r["p_at_l"] for r in gathered])),
                "burial_r2_by_tap": burial_by_tap,
                "peak_burial_r2": float(peak_b),
                "final_burial_r2": float(fin_b),
                "erasure_drop": float(max(0.0, peak_b - fin_b)),
            }
        elif ctx.is_rank0:
            summary_p = {}
        return broadcast_object_from_rank0(summary_p, is_distributed=ctx.is_distributed)

    def _eval_megascale_ddg(track_mode: str) -> dict[str, Any]:
        ms_doc = stage2_bundle.load_megascale()
        if ms_doc is None:
            return {}
        if isinstance(evaluator, AIDOProteinOpenEvaluator) and not evaluator.has_mlm_head:
            return {"skipped_reason": "encoder_only_checkpoint_no_mlm_head"}

        entries = parse_megascale_wt_entries(ms_doc, min_variants=3)
        if max_seqs_per_split > 0 and len(entries) > max_seqs_per_split:
            entries = entries[:max_seqs_per_split]
        t_caths = [str(e.get("cath_h", "")) for e in entries]
        t_seqs = [str(e["wt_sequence"]) for e in entries]
        t_homs = (
            _retrieve_homolog_strings(t_caths, exclude_sequences=t_seqs, max_len=512)
            if track_mode == "homolog_cond"
            else [[] for _ in entries]
        )

        t_batches = build_canonical_batches(len(entries), 1)
        my_tb = stripe_canonical_batches(t_batches, ctx.rank, ctx.world_size)
        loc_rhos: list[tuple[int, tuple[str, float]]] = []
        unsupported_count = 0

        for cb in my_tb:
            t_i = int(cb.indices[0])
            entry = entries[t_i]
            wt_str = str(entry["wt_sequence"])
            parsed_muts: list[tuple[int, str, str]] = [
                (int(p0), str(w_ch), str(m_ch)) for p0, w_ch, m_ch, _ in entry["variants"]
            ]
            gt_vals: list[float] = [float(y_val) for _, _, _, y_val in entry["variants"]]
            try:
                log_odds = score_open_evaluator_mutations_log_odds(
                    evaluator,
                    wt_str,
                    parsed_muts,
                    homologs=t_homs[t_i] if track_mode == "homolog_cond" else None,
                    k_homologs=k_homologs,
                    batch_size=batch_size,
                )
            except NotImplementedError:
                unsupported_count += 1
                continue
            arr_p = np.asarray(log_odds, dtype=np.float64)
            arr_y = np.asarray(gt_vals, dtype=np.float64)
            ok = np.isfinite(arr_p) & np.isfinite(arr_y)
            if int(ok.sum()) >= 3:
                # S3.4 signed physical stability convention: log P(mut) - log P(wt) vs MegaScale stability target
                rho = float(spearman_corr(arr_p[ok], arr_y[ok]))
                loc_rhos.append((t_i, (str(entry["stratum"]), rho)))

        gathered_ms = [v for _idx, v in gather_indexed_objects(loc_rhos, is_distributed=ctx.is_distributed)]
        unsupported_all = [
            u for _idx, u in gather_indexed_objects([(ctx.rank, unsupported_count)], is_distributed=ctx.is_distributed)
        ]
        ms_out: dict[str, Any] | None = None
        if ctx.is_rank0:
            if gathered_ms:
                ms_out = aggregate_megascale_spearman_rows(gathered_ms)
            elif sum(unsupported_all) >= len(entries):
                ms_out = {"skipped_reason": "mutation_log_odds_not_supported"}
            else:
                raise RuntimeError(
                    f"{evaluator.model_id}: MegaScale evaluation scored 0 valid WT domains out of {len(entries)}."
                )
        return broadcast_object_from_rank0(ms_out, is_distributed=ctx.is_distributed)

    # --- Track 1: Pure-Sequence Mode (B_ext = 0) ---
    if "pure_seq" in active_modes:
        track_pure: dict[str, Any] = {}
        if evaluator.supports_sequence_splits:
            uf_res = evaluator.evaluate_sequence_split(
                uf_recs,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            cal_ctx = _extract_calibration_context(uf_res)
            tr_res = evaluator.evaluate_sequence_split(
                tr_recs,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed + 1,
                calibration_context=cal_ctx,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            hom_res = evaluator.evaluate_sequence_split(
                hom_recs,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed + 2,
                calibration_context=cal_ctx,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            prim = evaluator.primary_readout if evaluator.primary_readout in uf_res else next(iter(uf_res))
            h_tr = float(tr_res[prim]["bits_per_res"])
            h_hom = float(hom_res[prim]["bits_per_res"])
            h_hom_cal = float(hom_res[prim]["calibrated_bits_per_res"])
            h_uf = float(uf_res[prim]["bits_per_res"])
            h_uf_cal = float(uf_res[prim]["calibrated_bits_per_res"])
            track_pure.update(
                {
                    "primary_readout": prim,
                    "H_train": h_tr,
                    "H_unseen_homolog": h_hom,
                    "H_unseen_homolog_at_T_uf": h_hom_cal,
                    "H_unseen_fold": h_uf,
                    "H_unseen_fold_cal": h_uf_cal,
                    "optimal_temperature": float(uf_res[prim]["optimal_temperature"]),
                    "Delta_cal": float(uf_res[prim]["delta_cal_bits"]),
                    "delta_h_univ": float(H0_BITS - h_uf),
                    "delta_h_univ_cal": float(H0_BITS - h_uf_cal),
                    "delta_h_spec": float(h_uf - h_hom),
                    "delta_h_spec_cal": float(h_uf_cal - h_hom_cal),
                    "delta_h_res": float(h_hom - h_tr),
                }
            )
            if "mdm_16" in uf_res:
                track_pure.update(
                    {
                        "H_unseen_fold_mdm": float(uf_res["mdm_16"]["bits_per_res"]),
                        "H_unseen_fold_mdm_cal": float(uf_res["mdm_16"]["calibrated_bits_per_res"]),
                        "Delta_cal_mdm": float(uf_res["mdm_16"]["delta_cal_bits"]),
                        "high_mask_ood_jump_bits": uf_res["mdm_16"].get("high_mask_ood_jump_bits"),
                    }
                )
        else:
            track_pure["likelihood_status"] = "representation_only_encoder_no_mlm_head"
        track_pure.update(_eval_megascale_ddg("pure_seq"))
        track_pure.update(_probe_contacts_and_burial("pure_seq"))
        out["tracks"]["pure_seq"] = track_pure

    # --- Track 2: 3D Structure-Conditioned Mode (Z_3D) ---
    if "3d_cond" in active_modes:
        track_3d: dict[str, Any] = {}
        if evaluator.supports_3d_panel and (open_audit_bundle is not None or domains):
            if open_audit_bundle is not None:
                p3d_recs = list(open_audit_bundle.paired_3d_panel)
                if max_seqs_per_split > 0 and len(p3d_recs) > max_seqs_per_split:
                    p3d_recs = p3d_recs[:max_seqs_per_split]
                coords_map = {r.coords_key: open_audit_bundle.load_coords(r.coords_key) for r in p3d_recs}
                coords_src_label = "open_audit_4atom_pdb_and_foldseek_3di"
            else:
                p3d_recs = []
                coords_map = {}
                for d_i, dom in enumerate(domains):
                    seq_s = str(dom["sequence"])
                    cb_xyz = np.asarray(dom["cb_coords"], dtype=np.float32)
                    cb_mask = np.asarray(dom["cb_mask"], dtype=bool)
                    ck = f"dom_{d_i:04d}"
                    coords_map[ck] = _reconstruct_ncaco_from_trace(cb_xyz)
                    p3d_recs.append(
                        Paired3DRecord(
                            record_id=str(dom.get("domain_id", ck)),
                            domain_group="natural_cath_s40",
                            sequence=seq_s,
                            seq_len=len(seq_s),
                            seq_sha256=seq_sha256(seq_s),
                            three_di_seq=discretize_local_3di_fallback(cb_xyz, cb_mask),
                            coords_key=ck,
                            source_kind="stage2_trace_frenet_frame",
                            cath_id=str(dom.get("cath_h", "")),
                        )
                    )
                coords_src_label = "trace_frenet_frame"
            p3d_eval = evaluator.evaluate_3d_panel(
                p3d_recs,
                coords_map,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed + 10,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            ov = p3d_eval.get("overall") or p3d_eval
            track_3d["coords_source"] = coords_src_label
            track_3d["panel_3d_summary"] = ov
            b_node = ov.get("b_ext") or (ov.get("b_ext_vs_empty") or {}).get("full_3di") or {}
            b_shuf = ov.get("b_ext_vs_shuffled") or (ov.get("b_ext_vs_shuffled") or {}).get("full_3di") or {}
            if isinstance(b_node, Mapping) and b_node:
                r_pick = evaluator.primary_readout if evaluator.primary_readout in b_node else next(iter(b_node), None)
                if r_pick and isinstance(b_node.get(r_pick), Mapping):
                    track_3d["b_ext_3d_cal"] = b_node[r_pick].get(
                        "b_ext_calibrated_bits_per_res",
                        b_node[r_pick].get("b_ext_cal_bits_per_res", b_node[r_pick].get("b_ext_bits_per_res")),
                    )
                if isinstance(b_shuf, Mapping) and r_pick and isinstance(b_shuf.get(r_pick), Mapping):
                    track_3d["b_ext_vs_shuffled_3d"] = b_shuf[r_pick].get(
                        "b_ext_calibrated_bits_per_res",
                        b_shuf[r_pick].get("b_ext_cal_bits_per_res", b_shuf[r_pick].get("b_ext_bits_per_res")),
                    )
            elif isinstance(ov.get("ar_3d_perm_avg"), Mapping):
                ar_3d = ov["ar_3d_perm_avg"]
                cal_b = ar_3d.get("calibrated_bits_per_res")
                if isinstance(cal_b, (int, float)):
                    track_3d["b_ext_3d_cal"] = float(H0_BITS - float(cal_b))
        out["tracks"]["3d_cond"] = track_3d

    # --- Track 3: Homolog-Context Mode (K=4 Homologs Z_hom) ---
    if "homolog_cond" in active_modes:
        track_hom: dict[str, Any] = {"k_homologs": int(k_homologs)}
        hom_caths = [r.cath_h for r in hom_recs]
        hom_seqs = [r.sequence for r in hom_recs]
        retrieved_homs = _retrieve_homolog_strings(hom_caths, exclude_sequences=hom_seqs, max_len=512)
        if isinstance(evaluator, (ProfluentE1OpenEvaluator, VenusREMOpenEvaluator)) and hom_recs:
            hom_eval = evaluator.evaluate_homolog_records(
                hom_recs,
                retrieved_homs,
                k_homologs=k_homologs,
                batch_size=max(1, min(batch_size, 8)),
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed + 20,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            track_hom["homolog_panel_summary"] = hom_eval
            r_pick = (
                evaluator.primary_readout
                if evaluator.primary_readout in (hom_eval.get("b_ext") or {})
                else "mlm_15"
            )
            b_emp = (hom_eval.get("b_ext_vs_empty") or {}).get(r_pick) or {}
            b_shf = (hom_eval.get("b_ext_vs_shuffled") or {}).get(r_pick) or {}
            c_arm = (hom_eval.get("conditioned_homolog") or {}).get(r_pick) or {}
            track_hom["H_homolog_cal"] = c_arm.get("calibrated_bits_per_res", c_arm.get("bits_per_res"))
            track_hom["b_ext_homolog_cal"] = b_emp.get("b_ext_calibrated_bits_per_res", b_emp.get("b_ext_bits_per_res"))
            track_hom["b_ext_vs_shuffled_homolog"] = b_shf.get(
                "b_ext_calibrated_bits_per_res", b_shf.get("b_ext_bits_per_res")
            )
        track_hom.update(_eval_megascale_ddg("homolog_cond"))
        out["tracks"]["homolog_cond"] = track_hom

    out["wall_sec"] = round(time.perf_counter() - t0, 3)
    return _strip_private_arrays(out)


def run_eval_mode(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from src.capability.distributed_eval import (
        cleanup_standalone_eval_dist,
        init_standalone_eval_dist,
    )
    from src.capability.open_model_audit.cohort import OpenAuditBundle
    from src.capability.open_model_audit.evaluators import load_open_audit_evaluator
    from src.capability.supply_demand.corpus import Stage2Bundle
    from src.capability.supply_demand.spec import assert_no_forbidden_infra_strings

    ctx, dev_obj, owns_pg = init_standalone_eval_dist(preferred_device=args.device)
    dev = str(dev_obj)
    try:
        _schema, _specs, _prio, resolve_fn, expand_fn = _load_open_sota_roster_specs()
        weights_root = Path(args.weights_root).expanduser()
        target_ids = [m for m in expand_fn(args.models) if resolve_fn(m).supported_eval_modes]
        eval_modes = [m.strip().lower() for m in args.eval_modes.split(",") if m.strip()]

        stage2_bundle = Stage2Bundle(Path(args.stage2_bundle).expanduser()) if args.stage2_bundle else None
        stage2_arm = (
            _detect_stage2_arm_id(stage2_bundle, args.arm_id)
            if stage2_bundle is not None
            else None
        )
        open_bundle = OpenAuditBundle(Path(args.open_audit_bundle).expanduser()) if args.open_audit_bundle else None
        if stage2_bundle is None and open_bundle is None:
            raise ValueError("--mode eval requires at least one of --stage2-bundle or --open-audit-bundle")

        results_by_model: dict[str, Any] = {}
        for idx, m_id in enumerate(target_ids, start=1):
            spec = resolve_fn(m_id)
            if ctx.is_rank0:
                print(
                    f"[Eval {idx}/{len(target_ids)}] {spec.model_id} modes={spec.supported_eval_modes} on {dev} (world={ctx.world_size})",
                    flush=True,
                )
            ckpt_cand = weights_root / spec.local_subdir
            load_target = str(ckpt_cand) if (ckpt_cand.is_dir() and spec.model_id != "venusrem") else spec.model_id
            ev = load_open_audit_evaluator(
                load_target,
                family=spec.family_kind if spec.model_id == "venusrem" else "auto",
                device=dev,
                dtype=args.dtype,
                model_root=weights_root,
            )
            rep = _evaluate_model_3tracks_7pillars(
                spec,
                ev,
                stage2_bundle=stage2_bundle,
                stage2_arm_id=stage2_arm,
                open_audit_bundle=open_bundle,
                eval_modes=eval_modes,
                batch_size=int(args.batch_size),
                n_mlm15_draws=int(args.n_mlm15_draws),
                n_loo_probes=int(args.n_loo_probes),
                n_mdm_strata=int(args.n_mdm_strata),
                max_seqs_per_split=int(args.max_seqs_per_split),
                k_homologs=int(args.k_homologs),
                eval_seed=int(args.eval_seed),
                ctx=ctx,
            )
            results_by_model[spec.model_id] = rep
            del ev
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        from src.capability.provenance import collect_runtime_provenance

        eval_cfg_dict: dict[str, Any] = {
            "eval_modes": eval_modes,
            "target_models": target_ids,
            "stage2_arm_id": stage2_arm,
            "has_stage2_bundle": stage2_bundle is not None,
            "has_open_audit_bundle": open_bundle is not None,
            "dtype": str(args.dtype),
            "batch_size": int(args.batch_size),
            "n_mlm15_draws": int(args.n_mlm15_draws),
            "n_loo_probes": int(args.n_loo_probes),
            "n_mdm_strata": int(args.n_mdm_strata),
            "max_seqs_per_split": int(args.max_seqs_per_split),
            "k_homologs": int(args.k_homologs),
            "eval_seed": int(args.eval_seed),
            "world_size": int(ctx.world_size),
        }
        prov = collect_runtime_provenance(eval_cfg_dict, repo_root=REPO_ROOT)
        payload: dict[str, Any] = {
            "schema_version": EVAL_REPORT_SCHEMA,
            "created_utc": _now_utc(),
            "git_commit": prov["git_commit"],
            "config_sha256": prov["config_sha256"],
            "provenance": prov,
            "eval_config": eval_cfg_dict,
            "models": results_by_model,
        }
        if ctx.is_rank0:
            assert_no_forbidden_infra_strings(payload)
            if args.output_json:
                out_p = Path(args.output_json).expanduser()
                _atomic_write_json_with_sha256(out_p, payload)
                print(f"Wrote 3-track x 7-pillar Open-SOTA arena report -> {out_p}", flush=True)
        return payload
    finally:
        cleanup_standalone_eval_dist(owns_pg)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("stage", "eval"), required=True)
    p.add_argument(
        "--weights-root",
        default="/home/dataset-assist-0/liuzipeng/open_sota_weights",
        help="Shared volume root for staged Open-SOTA checkpoints.",
    )
    p.add_argument(
        "--models",
        default="all_sota",
        help="Comma-separated model IDs or group token (all_sota, priority_2026, fast_wave, core_baselines).",
    )
    # Stage-mode options
    p.add_argument("--hf-endpoint", default=DEFAULT_HF_MIRROR)
    p.add_argument("--inventory-out", default="")
    p.add_argument("--connections", type=int, default=12, help="Parallel HTTP Range streams per large shard.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-small-fs", action="store_true", help="For isolated unit tests in /tmp only.")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--strict-all", action="store_true")
    # Eval-mode options
    p.add_argument("--stage2-bundle", default="")
    p.add_argument("--arm-id", default="auto")
    p.add_argument("--open-audit-bundle", default="")
    p.add_argument("--eval-modes", default="pure_seq,3d_cond,homolog_cond")
    p.add_argument("--output-json", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-mlm15-draws", type=int, default=4)
    p.add_argument("--n-loo-probes", type=int, default=16)
    p.add_argument("--n-mdm-strata", type=int, default=16)
    p.add_argument("--max-seqs-per-split", type=int, default=0)
    p.add_argument("--k-homologs", type=int, default=4)
    p.add_argument("--eval-seed", type=int, default=20261207)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "stage":
        run_stage_mode(args)
    else:
        run_eval_mode(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
