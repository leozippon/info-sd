"""Live training/evaluation JSON heartbeat staleness detector and watchdog CLI."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import datetime
import json
from pathlib import Path
import time
from typing import Any

DEFAULT_HEARTBEAT_MAX_STALE_SEC: float = 900.0


def _parse_iso_utc_epoch_sec(raw_ts: Any) -> float | None:
    if raw_ts is None:
        return None
    if isinstance(raw_ts, (int, float)):
        f = float(raw_ts)
        return (f / 1000.0) if f > 1.0e11 else f
    if not isinstance(raw_ts, str):
        return None
    s = raw_ts.strip()
    if not s:
        return None
    try:
        dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return float(dt.timestamp())


def check_live_heartbeat_staleness(
    live_json_path: Path | str,
    *,
    max_stale_sec: float = DEFAULT_HEARTBEAT_MAX_STALE_SEC,
    now_epoch_sec: float | None = None,
) -> dict[str, Any]:
    """Inspect a `live.json` heartbeat file and return staleness diagnostics.

    Parses ISO-8601 `updated_utc` when present (else `heartbeat_epoch_sec`, falling back to file
    `st_mtime`) and returns:
      `{"exists": bool, "is_stale": bool, "age_sec": float | None,
        "global_step": int | None, "active_phase": str | None, "reason": str}`.
    """
    if float(max_stale_sec) <= 0.0:
        raise ValueError(f"max_stale_sec must be > 0, got {max_stale_sec}")
    now = float(now_epoch_sec) if now_epoch_sec is not None else float(time.time())
    p = Path(live_json_path)

    if not p.is_file():
        return {
            "exists": False,
            "is_stale": True,
            "age_sec": None,
            "global_step": None,
            "active_phase": None,
            "reason": "missing_live_json",
        }

    try:
        mtime_sec = float(p.stat().st_mtime)
    except FileNotFoundError:
        return {
            "exists": False,
            "is_stale": True,
            "age_sec": None,
            "global_step": None,
            "active_phase": None,
            "reason": "missing_live_json",
        }

    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        age_fb = max(0.0, now - mtime_sec)
        stale_fb = bool(age_fb > float(max_stale_sec))
        return {
            "exists": True,
            "is_stale": stale_fb,
            "age_sec": float(age_fb),
            "global_step": None,
            "active_phase": None,
            "reason": "corrupt_json_mtime_stale" if stale_fb else "corrupt_json_mtime_fresh",
        }

    if not isinstance(doc, dict):
        age_fb = max(0.0, now - mtime_sec)
        stale_fb = bool(age_fb > float(max_stale_sec))
        return {
            "exists": True,
            "is_stale": stale_fb,
            "age_sec": float(age_fb),
            "global_step": None,
            "active_phase": None,
            "reason": "non_object_json_mtime_stale" if stale_fb else "non_object_json_mtime_fresh",
        }

    raw_step = doc.get("global_step")
    global_step: int | None = None
    if raw_step is not None and not isinstance(raw_step, bool):
        try:
            global_step = int(raw_step)
        except (TypeError, ValueError):
            global_step = None

    raw_phase = (
        doc.get("active_phase")
        if doc.get("active_phase") is not None
        else (
            doc.get("train_mode")
            if doc.get("train_mode") is not None
            else doc.get("checkpoint_reason")
        )
    )
    active_phase = str(raw_phase) if raw_phase is not None else None

    parsed_ts = _parse_iso_utc_epoch_sec(doc.get("updated_utc"))
    if parsed_ts is not None:
        ts_sec = parsed_ts
        ts_source = "updated_utc"
    elif doc.get("heartbeat_epoch_sec") is not None:
        try:
            ts_sec = float(doc["heartbeat_epoch_sec"])
            ts_source = "heartbeat_epoch_sec"
        except (TypeError, ValueError):
            ts_sec = mtime_sec
            ts_source = "file_mtime"
    else:
        ts_sec = mtime_sec
        ts_source = "file_mtime"

    age_sec = max(0.0, now - ts_sec)
    is_stale = bool(age_sec > float(max_stale_sec))
    reason = (
        f"stale_{ts_source}_age_{age_sec:.1f}s_gt_{float(max_stale_sec):.1f}s"
        if is_stale
        else f"fresh_{ts_source}"
    )
    return {
        "exists": True,
        "is_stale": is_stale,
        "age_sec": float(age_sec),
        "global_step": global_step,
        "active_phase": active_phase,
        "reason": reason,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inspect live.json training heartbeat staleness")
    p.add_argument("--live-json", type=Path, required=True, help="Path to <run_id>.live.json")
    p.add_argument(
        "--max-stale-sec",
        type=float,
        default=DEFAULT_HEARTBEAT_MAX_STALE_SEC,
        help="Staleness threshold in seconds (default: 900.0 = 15 min; cluster keepers typically use 1500.0 = 25 min)",
    )
    p.add_argument("--now-epoch-sec", type=float, default=None, help="Optional epoch timestamp override for deterministic tests")
    p.add_argument(
        "--fail-on-stale",
        action="store_true",
        help="Exit with code 2 when live.json is missing or stale",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = check_live_heartbeat_staleness(
        args.live_json,
        max_stale_sec=float(args.max_stale_sec),
        now_epoch_sec=args.now_epoch_sec,
    )
    print(json.dumps(report, sort_keys=True), flush=True)
    if args.fail_on_stale and bool(report["is_stale"]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
