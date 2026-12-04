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


def test_config_endpoint_reports_liveness_test_mode_without_auth(monkeypatch):
    from fastapi.testclient import TestClient

    import api.main as main

    client = TestClient(main.app)
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", True)
    assert client.get("/config").json()["liveness_test_mode"] is True
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", False)
    assert client.get("/config").json()["liveness_test_mode"] is False


def test_config_endpoint_reports_face_match_test_mode(monkeypatch):
    from fastapi.testclient import TestClient

    import api.main as main

    client = TestClient(main.app)
    monkeypatch.setattr(main.sessions, "FACE_MATCH_TEST_MODE", True)
    assert client.get("/config").json()["face_match_test_mode"] is True
    monkeypatch.setattr(main.sessions, "FACE_MATCH_TEST_MODE", False)
    assert client.get("/config").json()["face_match_test_mode"] is False
