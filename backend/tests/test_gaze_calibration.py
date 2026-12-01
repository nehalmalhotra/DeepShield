"""Development gaze calibration run: /enroll/gaze-calibration, only with
APP_ENV=development and GAZE_VERTICAL_MODE=shadow. 32 dots (8 each straight
up, down, left, right, shuffled), each shown once whether it passes or not,
judged and logged like normal attempts with calibration=true, never usable
for a join."""
import random
from collections import Counter

import pytest

import api.main as main
import sessions
from tests.test_gaze_join_identity import gaze_env  # noqa: F401 (fixture)

UP, DOWN, LEFT, RIGHT = (0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)


@pytest.fixture
def shadow(monkeypatch):
    monkeypatch.setattr(main.cv_engine, "GAZE_VERTICAL_MODE", "shadow")


def _start(driver, phone):
    return driver.client.get("/enroll/gaze-calibration", headers=driver.headers(phone))


def test_the_targets_are_balanced_and_shuffled():
    targets = sessions.gaze_calibration_targets(random.Random(1))
    assert Counter(targets) == {UP: 8, DOWN: 8, LEFT: 8, RIGHT: 8}
    assert targets != sessions.gaze_calibration_targets(random.Random(2))


@pytest.mark.parametrize("mode, app_env", [("off", "development"), ("on", "development"),
                                           ("shadow", "production")])
def test_it_is_refused_outside_development_shadow(gaze_env, monkeypatch, mode, app_env):  # noqa: F811
    driver, _ = gaze_env
    monkeypatch.setattr(main.cv_engine, "GAZE_VERTICAL_MODE", mode)
    monkeypatch.setattr(main, "APP_ENV", app_env)
    response = _start(driver, driver.enrolled_user())
    assert (response.status_code, response.json()["detail"]) == (404, "calibration_unavailable")


def test_a_full_run_shows_every_dot_once_and_logs_it_as_calibration(
    gaze_env, shadow, caplog,  # noqa: F811
):
    driver, state = gaze_env
    phone = driver.enrolled_user()
    body = _start(driver, phone).json()
    assert (body["dot_count"], body["calibration"]) == (32, True)
    session_id = body["session_id"]
    planned = sessions.SESSIONS[session_id]["calibration_targets"]

    with caplog.at_level("INFO", logger="deepshield.gaze"):
        for index in range(32):
            state["passed"] = index % 3 != 0              # some dots fail
            revealed = driver.reveal(phone, session_id, index)
            assert (revealed["x"], revealed["y"]) == planned[index]
            result = driver.verify(phone, session_id, index, "A", frames=6, settle=False)
            assert result["ok"] is state["passed"]
            assert result["session_dead"] is False
            assert "max_attempts" not in result           # unlimited, no retries needed

    session = sessions.SESSIONS[session_id]
    assert all(result is not None for result in session["gaze_results"])
    assert state["dlib_calls"] == []                       # no identity check
    assert sessions.gaze_session_passed_for_join(session) is False
    # A dot that was shown is never shown again.
    again = driver.reveal(phone, session_id, 0)
    assert again["error"] == "calibration_dot_done"

    messages = [r.getMessage() for r in caplog.records]
    for prefix in ("GAZE_REVEAL", "GAZE_ATTEMPT", "GAZE_TIMING"):
        lines = [m for m in messages if m.startswith(prefix)]
        assert len(lines) == 32, prefix
        assert all("calibration=true" in m for m in lines), prefix
    attempts = [m for m in messages if m.startswith("GAZE_ATTEMPT")]
    targets = Counter(m.split("target=")[1].split()[0] for m in attempts)
    assert targets == {"(0.0,-1.0)": 8, "(0.0,1.0)": 8, "(-1.0,0.0)": 8, "(1.0,0.0)": 8}


def test_a_calibration_session_never_passes_a_join(gaze_env, shadow):  # noqa: F811
    driver, state = gaze_env
    phone = driver.enrolled_user()
    session_id = _start(driver, phone).json()["session_id"]
    session = sessions.SESSIONS[session_id]
    session["gaze_results"] = [True] * 32
    assert sessions.gaze_session_passed_for_join(session) is False


def test_normal_gaze_lines_say_calibration_false(gaze_env, caplog):  # noqa: F811
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    with caplog.at_level("INFO", logger="deepshield.gaze"):
        driver.step(phone, session_id, 0, "A")
    lines = [r.getMessage() for r in caplog.records
             if r.getMessage().startswith(("GAZE_REVEAL", "GAZE_ATTEMPT", "GAZE_TIMING"))]
    assert len(lines) == 3 and all("calibration=false" in m for m in lines)
