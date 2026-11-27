"""Calibration log: one CSV row per scored frame, plus one per resolved
challenge, for threshold and challenge evaluation (scripts/evaluate.py).

Enabled only by CALIBRATION_LOG=1, independent of DEBUG_METRICS. No images
and no phone numbers are written: rows are identified by member_id.
CALIBRATION_TRIAL (optional, free text such as "genuine", "impostor:ananya"
or "occlusion") labels every row written while it is set.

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
    "source",         # join | monitor | challenge | challenge_result
    "face_distance",  # dlib distance to the baseline, 4 dp; empty if no face compared
    "face_count",     # faces detected; empty if detection did not run
    "reason",         # score_frame reason: match, no_face, multiple_faces, bad_frame, no_baseline
    "scoring_ms",     # wall time inside score_frame(), 1 dp
    "prompt",         # challenge prompt id, for challenge frames and challenge results
    "result",         # challenge result detail (passed, action_failed, ...); result rows only
    "trial",          # CALIBRATION_TRIAL at write time, e.g. genuine / impostor:ananya
)

# Frame rows: join, monitor, challenge. Result rows: challenge_result (an
# in-call challenge resolved) and join (a join-check challenge resolved).
FRAME_SOURCES = ("join", "monitor", "challenge")
RESULT_SOURCES = ("challenge_result", "join")
SOURCES = ("join", "monitor", "challenge", "challenge_result")

DEFAULT_PATH = Path(__file__).resolve().parent / "calibration" / "calibration_log.csv"

_LOCK = threading.Lock()
# Paths whose header has been checked by this process (see _append).
_HEADER_CHECKED = set()


def enabled():
    return os.getenv("CALIBRATION_LOG") == "1"


def log_path():
    return Path(os.getenv("CALIBRATION_LOG_PATH") or DEFAULT_PATH)


def trial_label():
    """CALIBRATION_TRIAL, stripped; empty when unset."""
    return (os.getenv("CALIBRATION_TRIAL") or "").strip()


def _cell(value, fmt):
    return "" if value is None else fmt.format(value)


def _timestamp(now):
    now = now or datetime.now(timezone.utc)
    return now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def row_for(source, user_id, result, now=None, prompt=None):
    """The CSV row (list of strings, in COLUMNS order) for one score_frame()
    result. `prompt` labels frames scored as part of a challenge."""
    if source not in FRAME_SOURCES:
        raise ValueError(f"unknown calibration source: {source!r}")
    signals = result.get("signals") or {}
    return [
        _timestamp(now),
        user_id or "",
        source,
        _cell(signals.get("face_distance"), "{:.4f}"),
        _cell(signals.get("face_count"), "{:d}"),
        signals.get("reason") or "",
        _cell(result.get("elapsed_ms"), "{:.1f}"),
        prompt or "",
        "",
        trial_label(),
    ]


def result_row_for(source, user_id, prompt, detail, now=None):
    """The CSV row for one resolved challenge: source challenge_result
    (in-call) or join (the join check), the prompt id and the result detail
    (passed, action_failed, face_mismatch, no_face, timeout, ...)."""
    if source not in RESULT_SOURCES:
        raise ValueError(f"unknown calibration result source: {source!r}")
    return [
        _timestamp(now),
        user_id or "",
        source,
        "", "", "", "",
        prompt or "",
        detail or "",
        trial_label(),
    ]


def _rotate_if_old_header(path):
    """A file whose header is not exactly COLUMNS (written before columns
    were appended) is renamed aside, so new rows never land under the wrong
    header. Returns the new name, or None."""
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), None)
    except FileNotFoundError:
        return None
    if header is None or tuple(header) == COLUMNS:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = path.with_name(f"{path.stem}.{stamp}.old{path.suffix}")
    path.rename(target)
    return target


def _append(row):
    path = log_path()
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path not in _HEADER_CHECKED:
            _rotate_if_old_header(path)
            _HEADER_CHECKED.add(path)
        new_file = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if new_file:
                writer.writerow(COLUMNS)
            writer.writerow(row)


def log_score(source, user_id, result, prompt=None):
    """Append one frame row if CALIBRATION_LOG=1. Never raises: a logging
    failure must not affect a verdict."""
    if not enabled():
        return
    try:
        _append(row_for(source, user_id, result, prompt=prompt))
    except Exception as exc:  # pragma: no cover - disk errors
        print(f"calibration log write failed: {exc}")


def log_challenge_result(source, user_id, prompt, detail):
    """Append one result row if CALIBRATION_LOG=1. Never raises."""
    if not enabled():
        return
    try:
        _append(result_row_for(source, user_id, prompt, detail))
    except Exception as exc:  # pragma: no cover - disk errors
        print(f"calibration log write failed: {exc}")
