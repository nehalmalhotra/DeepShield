"""The face-match threshold is configuration, not a literal (default 0.6).

Both thresholds are read once, at import (sessions.py, api/main.py), so each
case runs in a fresh interpreter. That interpreter must see ONLY the values
the case sets: the two variables are removed from the inherited environment,
and api/main.py's load_dotenv() is wrapped so a developer's backend/.env
(which may set JOIN_FACE_MATCH_THRESHOLD) cannot fill them in either. Every
other .env setting still loads as usual.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
THRESHOLD_KEYS = ("FACE_MATCH_THRESHOLD", "JOIN_FACE_MATCH_THRESHOLD")

_CHILD = """
import json, os, sys
import dotenv

KEYS = {keys!r}
pinned = {{key: os.environ[key] for key in KEYS if key in os.environ}}
_load = dotenv.load_dotenv

def load_dotenv_without_thresholds(*args, **kwargs):
    result = _load(*args, **kwargs)
    for key in KEYS:
        os.environ.pop(key, None)
    os.environ.update(pinned)
    return result

dotenv.load_dotenv = load_dotenv_without_thresholds
import api.main as m  # loads .env (wrapped), then imports sessions
import sessions
print(json.dumps([sessions.IDENTITY_MAX_DISTANCE, m.JOIN_FACE_MATCH_THRESHOLD]))
"""


def _thresholds(env):
    inherited = {
        key: value for key, value in os.environ.items() if key not in THRESHOLD_KEYS
    }
    out = subprocess.run(
        [sys.executable, "-c", _CHILD.format(keys=THRESHOLD_KEYS)],
        cwd=BACKEND, capture_output=True, text=True,
        env={
            **inherited,
            "APP_ENV": "development",
            "LIVENESS_TEST_MODE": "false",
            "FACE_MATCH_TEST_MODE": "false",
            **env,
        },
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return tuple(json.loads(out.stdout.strip().splitlines()[-1]))


def test_defaults_are_0_6_and_join_follows_the_shared_value():
    assert _thresholds({}) == (0.6, 0.6)


def test_both_thresholds_come_from_the_environment():
    assert _thresholds({"FACE_MATCH_THRESHOLD": "0.55"}) == (0.55, 0.55)
    assert _thresholds(
        {"FACE_MATCH_THRESHOLD": "0.55", "JOIN_FACE_MATCH_THRESHOLD": "0.5"}
    ) == (0.55, 0.5)


def test_face_match_demo_mode_relaxes_both_cutoffs():
    assert _thresholds({"FACE_MATCH_TEST_MODE": "true"}) == (0.8, 0.8)
    assert _thresholds({
        "FACE_MATCH_TEST_MODE": "true",
        "FACE_MATCH_THRESHOLD": "0.9",
        "JOIN_FACE_MATCH_THRESHOLD": "0.85",
    }) == (0.9, 0.85)


def test_face_match_demo_mode_is_rejected_outside_development():
    result = subprocess.run(
        [sys.executable, "-c", "import sessions"],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "APP_ENV": "production",
            "LIVENESS_TEST_MODE": "false",
            "FACE_MATCH_TEST_MODE": "true",
        },
        timeout=120,
    )
    assert result.returncode != 0
    assert "FACE_MATCH_TEST_MODE is only allowed when APP_ENV=development" in result.stderr
