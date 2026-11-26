import json
import os
from pathlib import Path
import subprocess
import sys


def _load_threshold_profile(app_env, test_mode):
    env = os.environ.copy()
    env["APP_ENV"] = app_env
    env["LIVENESS_TEST_MODE"] = test_mode
    script = (
        "import json; from validators.thresholds import "
        "BLINK_EAR_THRESHOLD, FRONTAL_YAW_MAX, SMILE_RATIO_DELTA, THRESHOLDS; "
        "print(json.dumps({'blink': BLINK_EAR_THRESHOLD, "
        "'frontal': FRONTAL_YAW_MAX, 'smile': SMILE_RATIO_DELTA, "
        "'opening': THRESHOLDS['open_mouth_blink']['opening'], "
        "'frames': THRESHOLDS['open_mouth_blink']['frames']}))"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_default_liveness_profile_keeps_existing_thresholds():
    result = _load_threshold_profile("development", "false")

    assert result.returncode == 0, result.stderr
    profile = json.loads(result.stdout)
    assert profile == {
        "blink": 0.018,
        "frontal": 0.15,
        "smile": 0.04,
        "opening": 0.025,
        "frames": 2,
    }


def test_development_test_mode_relaxes_action_prompt_thresholds():
    result = _load_threshold_profile("development", "true")

    assert result.returncode == 0, result.stderr
    profile = json.loads(result.stdout.splitlines()[-1])
    assert profile == {
        "blink": 0.025,
        "frontal": 0.22,
        "smile": 0.025,
        "opening": 0.018,
        "frames": 1,
    }
    assert "LIVENESS_TEST_MODE is enabled" in result.stderr


def test_test_mode_is_rejected_outside_development():
    result = _load_threshold_profile("production", "true")

    assert result.returncode != 0
    assert "only allowed when APP_ENV=development" in result.stderr


def test_liveness_test_mode_is_off_when_unset():
    """Off by default: an environment without LIVENESS_TEST_MODE keeps the
    normal thresholds, exactly like an explicit "false"."""
    env = os.environ.copy()
    env.pop("LIVENESS_TEST_MODE", None)
    env["APP_ENV"] = "development"
    result = subprocess.run(
        [sys.executable, "-c",
         "import json; from validators.thresholds import LIVENESS_TEST_MODE, "
         "BLINK_EAR_THRESHOLD; print(json.dumps([LIVENESS_TEST_MODE, BLINK_EAR_THRESHOLD]))"],
        cwd=Path(__file__).resolve().parents[1], env=env,
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [False, 0.018]


def test_env_example_ships_with_debug_and_test_mode_off():
    """backend/.env.example is what people copy: both overrides off."""
    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    values = dict(
        line.split("=", 1) for line in example.splitlines()
        if line and not line.startswith("#") and "=" in line
    )
    assert values["DEBUG_METRICS"] == "0"
    assert values["LIVENESS_TEST_MODE"].lower() == "false"
