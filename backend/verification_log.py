"""CSV log of every verification_result computation, for FAR/FRR analysis.

One row per fused verification computed by the LiveKit monitor (roughly one
per participant per second while monitored). Written locally only, under
backend/logs/ (gitignored); never sent to clients.

Settings (environment):
- DEEPSHIELD_VERIFICATION_CSV: "true" (default) or "false".
- DEEPSHIELD_VERIFICATION_CSV_PATH: file path; default
  backend/logs/verification_results.csv.
- Columns: status, badge, raw fused score, smoothed score (the one the
  status and badge follow, ScoreStabilizer), and value/weight/contribution for
  each of the four signals (face_match, behavioral, genconvit, liveness).
  A file with an older column layout is renamed aside on the first write.
- DEEPSHIELD_VERIFICATION_TRIAL_LABEL: free-text label copied into every
  row (e.g. "genuine" or "impostor-dim-as-sim") so test calls can be split
  for FAR/FRR. Set it per test session.
"""

import csv
import logging
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import verification_fusion


logger = logging.getLogger("deepshield.verification_log")

DEFAULT_PATH = Path(__file__).resolve().parent / "logs" / "verification_results.csv"
SIGNALS = tuple(sorted(verification_fusion.FUSION_WEIGHTS))
FIELDS = (
    "timestamp_utc",
    "trial_label",
    "room_id",
    "member_id",
    "status",
    "badge",
    "reason",
    "fused_score",
    "smoothed_score",
    "verified_min_score",
    "available_weight",
    "window_elapsed_s",
    "identity_status",
    "baseline_status",
    *(
        f"{signal}_{column}"
        for signal in SIGNALS
        for column in ("value", "weight", "contribution")
    ),
)


def _cell(value, digits=6):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}" if math.isfinite(value) else ""
    return str(value)


class VerificationCsvLog:
    def __init__(self, path=None, enabled=None, trial_label=None, environ=None):
        environ = os.environ if environ is None else environ
        if enabled is None:
            enabled = (
                str(environ.get("DEEPSHIELD_VERIFICATION_CSV", "true")).strip().lower()
                != "false"
            )
        self.enabled = enabled
        self.path = Path(
            path or environ.get("DEEPSHIELD_VERIFICATION_CSV_PATH") or DEFAULT_PATH
        )
        self.trial_label = (
            trial_label
            if trial_label is not None
            else environ.get("DEEPSHIELD_VERIFICATION_TRIAL_LABEL", "")
        )
        self._lock = threading.Lock()
        self._failing = False
        self._header_checked = False

    def row(self, *, room_id, member_id, fused, window_elapsed_seconds,
            identity_status, baseline_status, now=None):
        now = now or datetime.now(timezone.utc)
        row = {
            "timestamp_utc": now.isoformat(),
            "trial_label": self.trial_label,
            "room_id": room_id,
            "member_id": member_id,
            "status": fused["status"],
            "badge": verification_fusion.badge_for(fused),
            "reason": fused["reason"],
            # fused_score is this computation's raw score (the contributions
            # sum to it); smoothed_score is what status and badge followed.
            "fused_score": _cell(fused.get("raw_score", fused.get("score"))),
            "smoothed_score": _cell(fused.get("score") if "raw_score" in fused else None),
            "verified_min_score": _cell(verification_fusion.FUSION_VERIFIED_MIN_SCORE),
            "available_weight": _cell(fused.get("available_weight"), 3),
            "window_elapsed_s": _cell(window_elapsed_seconds, 3),
            "identity_status": identity_status or "",
            "baseline_status": baseline_status or "",
        }
        signals = fused.get("signals") or {}
        for signal in SIGNALS:
            detail = signals.get(signal) or {}
            row[f"{signal}_value"] = _cell(detail.get("value"))
            row[f"{signal}_weight"] = _cell(detail.get("weight"), 3)
            row[f"{signal}_contribution"] = _cell(detail.get("contribution"))
        return row

    def record(self, **kwargs):
        """Append one row. Never raises: logging must not break monitoring."""
        if not self.enabled:
            return
        row = self.row(**kwargs)
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_if_header_changed()
                new_file = not self.path.exists() or self.path.stat().st_size == 0
                with self.path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=FIELDS)
                    if new_file:
                        writer.writeheader()
                    writer.writerow(row)
            except OSError as exc:
                # e.g. the CSV is open (locked) in Excel. Warn once per streak.
                if not self._failing:
                    logger.warning(
                        "Could not write verification CSV %s (%s); rows are being dropped.",
                        self.path,
                        exc,
                    )
                self._failing = True
                return
            if self._failing:
                logger.warning("Verification CSV %s is writable again.", self.path)
            self._failing = False


    def _rotate_if_header_changed(self):
        """Move aside a CSV written with other columns (e.g. before a signal
        was added), so one file never mixes two layouts. Checked once per
        process; after that this process writes the only layout."""
        if self._header_checked:
            return
        self._header_checked = True
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with self.path.open(newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle), None)
        if header == list(FIELDS):
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path.rename(self.path.with_name(f"{self.path.stem}.{stamp}{self.path.suffix}"))
        logger.warning(
            "Verification CSV %s had different columns; moved it aside.", self.path
        )


verification_csv = VerificationCsvLog()
