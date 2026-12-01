"""The face-match threshold is configuration, not a literal (default 0.6)."""
import os
import subprocess
import sys
from pathlib import Path

import api.main as main
import sessions

BACKEND = Path(__file__).resolve().parents[1]


def test_defaults_are_0_6_and_join_follows_the_shared_value():
    assert sessions.IDENTITY_MAX_DISTANCE == 0.6
    assert main.JOIN_FACE_MATCH_THRESHOLD == 0.6


def _thresholds(env):
    code = (
        "import sessions, api.main as m;"
        "print(sessions.IDENTITY_MAX_DISTANCE, m.JOIN_FACE_MATCH_THRESHOLD)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True,
        env={**os.environ, "APP_ENV": "development", **env}, timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return tuple(float(v) for v in out.stdout.split()[-2:])


def test_both_thresholds_come_from_the_environment():
    assert _thresholds({"FACE_MATCH_THRESHOLD": "0.55"}) == (0.55, 0.55)
    assert _thresholds({"FACE_MATCH_THRESHOLD": "0.55", "JOIN_FACE_MATCH_THRESHOLD": "0.5"}) == (0.55, 0.5)
