"""Runtime Git/worktree & canonical hyperparameter provenance stamping + `run_id` integrity checks.

Provides one authoritative source for:
  - `collect_runtime_provenance(config_obj)`: captures `git_commit` (`git rev-parse HEAD` when
    `.git` exists, staged `.git_provenance.json`, or `PLM_GIT_COMMIT` environment fallback),
    `git_worktree_dirty`, `git_worktree_status_sha256`, `config_sha256`, and `config_snapshot`.
  - `write_git_provenance_file(...)`: materializes `.git_provenance.json` before staging tarballs
    that omit `.git/`.
  - `verify_run_id_config_integrity(...)`: fails fast with `RuntimeError` whenever an existing
    receipt JSON or PyTorch checkpoint on disk for `run_id` carries a different recorded
    `config_sha256`, preventing silent hyperparameter collisions or overwrites.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import torch

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
GIT_PROVENANCE_FILENAME = ".git_provenance.json"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _normalize_config_value(obj: Any) -> Any:
    """Recursively convert a config object into a deterministic JSON-serializable structure."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj
    if isinstance(obj, np.generic):
        return _normalize_config_value(obj.item())
    if isinstance(obj, Enum):
        return _normalize_config_value(obj.value)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _normalize_config_value(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return _normalize_config_value(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _normalize_config_value(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_normalize_config_value(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        norm_items = [_normalize_config_value(v) for v in obj]
        return sorted(norm_items, key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":")))
    if isinstance(obj, np.ndarray):
        return _normalize_config_value(obj.tolist())
    raise TypeError(f"Unsupported type in canonical config serialization: {type(obj).__name__}")


def canonical_config_snapshot_and_sha256(config_obj: Any) -> tuple[dict[str, Any], str]:
    """Return `(config_snapshot_dict, canonical_sha256)` for a model/training/evaluation config."""
    norm = _normalize_config_value(config_obj)
    if not isinstance(norm, dict):
        norm = {"config": norm}
    canonical_bytes = json.dumps(
        norm,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    return norm, digest


def _parse_bool_env(val: str | None) -> bool | None:
    if val is None:
        return None
    s = val.strip().lower()
    if s in ("1", "true", "yes", "dirty"):
        return True
    if s in ("0", "false", "no", "clean"):
        return False
    return None


def collect_git_provenance(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    git_commit_override: str | None = None,
) -> dict[str, Any]:
    """Resolve `git_commit`, `git_worktree_dirty`, and `git_worktree_status_sha256`.

    Resolution order:
      1. Live Git repository at `repo_root` (`git rev-parse HEAD` + `git status --porcelain=v1 -uall`).
      2. Staged `.git_provenance.json` inside `repo_root` (written when staging cluster bundles without `.git`).
      3. `PLM_GIT_COMMIT` (and optional `PLM_GIT_WORKTREE_DIRTY`, `PLM_GIT_WORKTREE_STATUS_SHA256`) environment fallback.
    """
    root = Path(repo_root).resolve()
    override_clean = (
        git_commit_override.strip()
        if (git_commit_override and len(git_commit_override.strip()) >= 7 and git_commit_override.strip() != "unknown")
        else None
    )

    git_marker = root / ".git"
    if git_marker.exists():
        try:
            rev = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            st = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain=v1", "-uall"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if rev.returncode == 0 and rev.stdout.strip():
                commit = override_clean or rev.stdout.strip()
                if st.returncode == 0:
                    lines = sorted(line.rstrip("\r\n") for line in st.stdout.splitlines() if line.strip())
                    norm_status = "\n".join(lines)
                    dirty = bool(lines)
                    status_sha = hashlib.sha256(norm_status.encode("utf-8")).hexdigest()
                else:
                    dirty = False
                    status_sha = EMPTY_SHA256
                return {
                    "git_commit": commit,
                    "git_worktree_dirty": dirty,
                    "git_worktree_status_sha256": status_sha,
                }
        except Exception:
            pass

    prov_file = root / GIT_PROVENANCE_FILENAME
    if prov_file.is_file():
        try:
            doc = json.loads(prov_file.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping) and str(doc.get("git_commit") or "").strip():
                return {
                    "git_commit": override_clean or str(doc["git_commit"]).strip(),
                    "git_worktree_dirty": bool(doc.get("git_worktree_dirty", False)),
                    "git_worktree_status_sha256": str(
                        doc.get("git_worktree_status_sha256") or EMPTY_SHA256
                    ),
                }
        except Exception:
            pass

    env_commit = (os.environ.get("PLM_GIT_COMMIT") or "").strip()
    commit_out = override_clean or (env_commit if len(env_commit) >= 7 else "unknown")
    env_dirty = _parse_bool_env(os.environ.get("PLM_GIT_WORKTREE_DIRTY"))
    env_status_sha = (os.environ.get("PLM_GIT_WORKTREE_STATUS_SHA256") or "").strip()
    return {
        "git_commit": commit_out,
        "git_worktree_dirty": bool(env_dirty) if env_dirty is not None else False,
        "git_worktree_status_sha256": env_status_sha if len(env_status_sha) == 64 else EMPTY_SHA256,
    }


def write_git_provenance_file(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    dest_path: Path | None = None,
) -> dict[str, Any]:
    """Write `.git_provenance.json` for staged cluster code bundles that omit `.git/`."""
    git_prov = collect_git_provenance(repo_root=repo_root)
    out_path = Path(dest_path) if dest_path is not None else (Path(repo_root).resolve() / GIT_PROVENANCE_FILENAME)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(git_prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return git_prov


def collect_runtime_provenance(
    config_obj: Any,
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    git_commit_override: str | None = None,
) -> dict[str, Any]:
    """Capture Git commit/dirty state + canonical `config_sha256` and `config_snapshot`."""
    git_info = collect_git_provenance(repo_root=repo_root, git_commit_override=git_commit_override)
    snapshot, cfg_sha = canonical_config_snapshot_and_sha256(config_obj)
    return {
        "git_commit": git_info["git_commit"],
        "git_worktree_dirty": bool(git_info["git_worktree_dirty"]),
        "git_worktree_status_sha256": str(git_info["git_worktree_status_sha256"]),
        "config_sha256": cfg_sha,
        "config_snapshot": snapshot,
    }


def extract_recorded_config_sha256(payload: Mapping[str, Any] | None) -> str | None:
    """Extract recorded `config_sha256` from a receipt dict or loaded checkpoint dict if present."""
    if not isinstance(payload, Mapping):
        return None
    direct = payload.get("config_sha256")
    if isinstance(direct, str) and len(direct.strip()) == 64:
        return direct.strip()
    for block_key in ("provenance", "runtime_provenance"):
        blk = payload.get(block_key)
        if isinstance(blk, Mapping):
            val = blk.get("config_sha256")
            if isinstance(val, str) and len(val.strip()) == 64:
                return val.strip()
    return None


def verify_run_id_config_integrity(
    *,
    run_id: str,
    expected_config_sha256: str,
    receipt_paths: Sequence[Path] = (),
    checkpoint_paths: Sequence[Path] = (),
) -> None:
    """Fail fast with `RuntimeError` if any existing artifact for `run_id` records a different `config_sha256`."""
    for r_path in receipt_paths:
        p = Path(r_path)
        if not p.is_file():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Existing receipt for run_id={run_id!r} at {p} is unreadable/corrupt: {exc}"
            ) from exc
        rec_sha = extract_recorded_config_sha256(doc if isinstance(doc, Mapping) else None)
        if rec_sha is not None and rec_sha != expected_config_sha256:
            raise RuntimeError(
                f"run_id collision detected for {run_id!r}: existing receipt {p} records "
                f"config_sha256={rec_sha}, which differs from current config_sha256={expected_config_sha256}. "
                f"Refusing to mix or overwrite distinct hyperparameter configs under the same run_id."
            )

    for c_path in checkpoint_paths:
        cp = Path(c_path)
        if not cp.is_file():
            continue
        try:
            ckpt = torch.load(cp, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise RuntimeError(
                f"Existing checkpoint for run_id={run_id!r} at {cp} is unreadable/corrupt: {exc}"
            ) from exc
        rec_sha = extract_recorded_config_sha256(ckpt if isinstance(ckpt, Mapping) else None)
        if rec_sha is not None and rec_sha != expected_config_sha256:
            raise RuntimeError(
                f"run_id collision detected for {run_id!r}: existing checkpoint {cp} records "
                f"config_sha256={rec_sha}, which differs from current config_sha256={expected_config_sha256}. "
                f"Refusing to mix or overwrite distinct hyperparameter configs under the same run_id."
            )
