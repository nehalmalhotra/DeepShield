"""Gaze-check settings shared by cv_engine (judging) and sessions (targets).

GAZE_VERTICAL_MODE: how the "follow the dot" check treats vertical eye
movement.

- off (default): every target is judged on horizontal movement only and
  targets that need vertical movement only (straight up / down) are never
  shown. Measured live with the old lid-based measure, vertical gaze was
  noise (the same downward target read dy=+0.11 on one attempt and -0.06 on
  the next).
- shadow (APP_ENV=development only): targets in all 8 directions, straight
  up and straight down included. Judging is unchanged: the horizontal part
  of a target is judged as in off, and a straight up/down target always
  passes. Every attempt logs the corner-based vertical measure so
  scripts/analyze_gaze_vertical.py can show whether it is reliable enough
  for on.
- on: targets in all 8 directions, judged on both axes.

The vertical measure itself (iris against the eye-corner line,
cv_engine.estimate_gaze) is computed and logged in every mode.

GAZE_VERTICAL_MODE replaces GAZE_VERTICAL_ENABLED; setting the old name is
an error so a deployment that relied on it does not silently change.
"""

import os

GAZE_VERTICAL_MODES = ("off", "shadow", "on")


def _vertical_mode():
    if (os.getenv("GAZE_VERTICAL_ENABLED") or "").strip():
        raise RuntimeError(
            "GAZE_VERTICAL_ENABLED was replaced by GAZE_VERTICAL_MODE=off|shadow|on"
        )
    mode = (os.getenv("GAZE_VERTICAL_MODE") or "").strip().lower() or "off"
    if mode not in GAZE_VERTICAL_MODES:
        raise RuntimeError("GAZE_VERTICAL_MODE must be off, shadow or on")
    app_env = (os.getenv("APP_ENV") or "production").strip().lower()
    if mode == "shadow" and app_env != "development":
        raise RuntimeError(
            "GAZE_VERTICAL_MODE=shadow passes every straight up/down target "
            "and is for APP_ENV=development only"
        )
    return mode


GAZE_VERTICAL_MODE = _vertical_mode()
