"""New gaze sessions are limited per user, so reloading the page cannot hand
out fresh try limits for ever (sessions.GAZE_JOIN_MAX_SEQUENCES is per
session). Default: 3 per 10 minutes at join, 6 at enrollment."""
import logging
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import api.main as main
import sessions
from auth_jwt import issue_token


@pytest.fixture(autouse=True)
def _fresh_limiter():
    main._gaze_session_limiter.reset()
    yield
    main._gaze_session_limiter.reset()


@pytest.fixture()
def client():
    return TestClient(main.app)


def _headers(phone):
    return {"Authorization": f"Bearer {issue_token(phone)}"}


def _challenge(client, phone, **params):
    return client.get(
        "/enroll/gaze-challenge", params={"dot_count": 3, **params}, headers=_headers(phone),
    )


def test_the_defaults_are_three_at_join_per_ten_minutes():
    assert main.GAZE_JOIN_MAX_NEW_SESSIONS == 3
    assert main.GAZE_NEW_SESSION_WINDOW_SECONDS == 600
    assert main.GAZE_ENROLL_MAX_NEW_SESSIONS == 6


def test_a_fourth_join_session_in_the_window_is_refused_with_a_clear_message(client, caplog):
    phone = "+919100000001"
    ids = []
    for _ in range(main.GAZE_JOIN_MAX_NEW_SESSIONS):
        accepted = _challenge(client, phone)
        assert accepted.status_code == 200
        ids.append(accepted.json()["session_id"])
    caplog.set_level(logging.INFO, logger="deepshield.gaze")

    refused = _challenge(client, phone)

    assert refused.status_code == 429
    assert refused.json() == {"detail": "too_many_gaze_attempts"}
    assert 1 <= int(refused.headers["Retry-After"]) <= main.GAZE_NEW_SESSION_WINDOW_SECONDS
    assert any("GAZE_SESSION_LIMIT kind=join limit=3" in r.getMessage() for r in caplog.records)
    assert not any(phone in r.getMessage() for r in caplog.records)
    # No fourth session was created.
    assert len([s for s in ids if s in sessions.SESSIONS]) == 3


def test_the_limit_is_per_user(client):
    for _ in range(main.GAZE_JOIN_MAX_NEW_SESSIONS):
        assert _challenge(client, "+919100000002").status_code == 200
    assert _challenge(client, "+919100000002").status_code == 429
    assert _challenge(client, "+919100000003").status_code == 200


def test_the_limit_ends_when_the_window_has_passed(client, monkeypatch):
    phone = "+919100000004"
    clock = [1000.0]
    monkeypatch.setattr("security_limits.time.monotonic", lambda: clock[0])
    for _ in range(main.GAZE_JOIN_MAX_NEW_SESSIONS):
        assert _challenge(client, phone).status_code == 200
    assert _challenge(client, phone).status_code == 429

    clock[0] += main.GAZE_NEW_SESSION_WINDOW_SECONDS + 1
    assert _challenge(client, phone).status_code == 200


def test_a_refused_request_does_not_extend_the_wait(client, monkeypatch):
    phone = "+919100000005"
    clock = [1000.0]
    monkeypatch.setattr("security_limits.time.monotonic", lambda: clock[0])
    for _ in range(main.GAZE_JOIN_MAX_NEW_SESSIONS):
        assert _challenge(client, phone).status_code == 200
    clock[0] += main.GAZE_NEW_SESSION_WINDOW_SECONDS - 5
    for _ in range(10):
        assert _challenge(client, phone).status_code == 429
    clock[0] += 6                                   # the first three have expired
    assert _challenge(client, phone).status_code == 200


def test_the_limit_is_configurable(client, monkeypatch):
    monkeypatch.setattr(main, "GAZE_JOIN_MAX_NEW_SESSIONS", 1)
    assert _challenge(client, "+919100000006").status_code == 200
    assert _challenge(client, "+919100000006").status_code == 429


def test_enrollment_sessions_have_their_own_larger_limit(client):
    phone = "+919100000007"
    # Join uses up its three; enrollment is counted separately.
    for _ in range(main.GAZE_JOIN_MAX_NEW_SESSIONS):
        assert _challenge(client, phone).status_code == 200
    assert _challenge(client, phone).status_code == 429

    session_id, session = sessions.create_session(phone=phone, prompt_count=1)
    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }
    try:
        for _ in range(main.GAZE_ENROLL_MAX_NEW_SESSIONS):
            ok = _challenge(client, phone, enrollment_session_id=session_id)
            assert ok.status_code == 200
        refused = _challenge(client, phone, enrollment_session_id=session_id)
        assert refused.status_code == 429
        assert refused.json() == {"detail": "too_many_gaze_attempts"}
    finally:
        sessions.SESSIONS.pop(session_id, None)


def test_a_request_refused_for_consent_does_not_use_up_a_session(client):
    phone = "+919100000008"
    session_id, _session = sessions.create_session(phone=phone, prompt_count=1)
    try:
        for _ in range(main.GAZE_ENROLL_MAX_NEW_SESSIONS + 2):
            assert _challenge(
                client, phone, enrollment_session_id=session_id,
            ).status_code == 403
    finally:
        sessions.SESSIONS.pop(session_id, None)
    assert _challenge(client, phone).status_code == 200


def test_calibration_runs_are_not_limited(client, monkeypatch):
    monkeypatch.setattr(main, "gaze_calibration_available", lambda: True)
    for _ in range(main.GAZE_JOIN_MAX_NEW_SESSIONS + 2):
        response = client.get("/enroll/gaze-calibration", headers=_headers("+919100000009"))
        assert response.status_code == 200
