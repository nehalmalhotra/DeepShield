"""Calibration log: one CSV row per scored frame, for threshold evaluation.

Enabled only by CALIBRATION_LOG=1, independent of DEBUG_METRICS. No images
and no phone numbers are written: rows are identified by member_id.

Columns are a published contract (docs/calibration-log.md): append new ones
at the END only, never rename or reorder.
"""
import csv
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = (
    "timestamp",      # ISO 8601 UTC, millisecond precision, e.g. 2026-11-16T09:30:12.345Z
    "user_id",        # member_id (12 hex chars); empty if unknown
    "source",         # join | monitor | challenge
    "face_distance",  # dlib distance to the baseline, 4 dp; empty if no face compared
    "face_count",     # faces detected; empty if detection did not run
    "reason",         # score_frame reason: match, no_face, multiple_faces, bad_frame, no_baseline
    "scoring_ms",     # wall time inside score_frame(), 1 dp
)

SOURCES = ("join", "monitor", "challenge")

DEFAULT_PATH = Path(__file__).resolve().parent / "calibration" / "calibration_log.csv"

_LOCK = threading.Lock()


def enabled():
    return os.getenv("CALIBRATION_LOG") == "1"


def log_path():
    return Path(os.getenv("CALIBRATION_LOG_PATH") or DEFAULT_PATH)


def _cell(value, fmt):
    return "" if value is None else fmt.format(value)


def row_for(source, user_id, result, now=None):
    """The CSV row (list of strings, in COLUMNS order) for one score_frame()
    result."""
    if source not in SOURCES:
        raise ValueError(f"unknown calibration source: {source!r}")
    now = now or datetime.now(timezone.utc)
    signals = result.get("signals") or {}
    return [
        now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z",
        user_id or "",
        source,
        _cell(signals.get("face_distance"), "{:.4f}"),
        _cell(signals.get("face_count"), "{:d}"),
        signals.get("reason") or "",
        _cell(result.get("elapsed_ms"), "{:.1f}"),
    ]


def log_score(source, user_id, result):
    """Append one row if CALIBRATION_LOG=1. Never raises: a logging failure
    must not affect a verdict."""
    if not enabled():
        return
    try:
        row = row_for(source, user_id, result)
        path = log_path()
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            new_file = not path.exists() or path.stat().st_size == 0
            with open(path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                if new_file:
                    writer.writerow(COLUMNS)
                writer.writerow(row)
    except Exception as exc:  # pragma: no cover - disk errors
        print(f"calibration log write failed: {exc}")
