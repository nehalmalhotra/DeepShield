"""Gaze-check settings shared by cv_engine (judging) and sessions (targets).

GAZE_VERTICAL_ENABLED: whether the "follow the dot" check judges vertical
eye movement. Off by default: measured live, vertical gaze is noise at the
current resolution (the same downward target read dy=+0.11 on one attempt
and -0.06 on the next, frame-to-frame jitter 0.04-0.08 against a 0.03
threshold). With it off, every target is judged on horizontal movement
only and targets that need vertical movement only are never shown. The
vertical measure itself (iris against the eye-corner line, cv_engine
.estimate_gaze) is still computed and logged, so recorded attempts can show
whether it is consistent enough to turn on.
"""

import os


def _flag(name, default):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"{name} must be true or false")


GAZE_VERTICAL_ENABLED = _flag("GAZE_VERTICAL_ENABLED", False)
