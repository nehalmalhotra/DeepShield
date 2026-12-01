from datetime import datetime, timezone
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api.main as main
import database.mongo as mongo
import sessions
from test_support import stub_mediapipe
from auth_jwt import issue_token


PHONE_A = "+919000000001"
PHONE_B = "+919000000002"


def _session(phone=PHONE_A):
    session_id, session = sessions.create_session(phone=phone, prompt_count=1)
    session["participant_id"] = "member-a"
    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }
    return session_id, session


def test_monitor_frame_requires_owner_and_consent(monkeypatch):
    session_id, session = sessions.create_session(phone=PHONE_A, prompt_count=1)
    session["participant_id"] = "member-a"
    monkeypatch.setattr(main, "_decode_frame", lambda _data: np.zeros((8, 8, 3)))
    client = TestClient(main.app)

    try:
        unauthorized = client.post(
            "/enroll/monitor",
            headers={"Authorization": f"Bearer {issue_token(PHONE_B)}"},
            json={"session_id": session_id, "frame": "frame"},
        )
        no_consent = client.post(
            "/enroll/monitor",
            headers={"Authorization": f"Bearer {issue_token(PHONE_A)}"},
            json={"session_id": session_id, "frame": "frame"},
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert unauthorized.status_code == 403
    assert no_consent.status_code == 403
    assert no_consent.json()["detail"] == "enrollment_consent_required"


def test_monitor_heartbeat_uses_server_time_and_tracks_face_presence(monkeypatch):
    session_id, session = _session()
    users = mongo._InMemoryCollection()
    users.insert_one({"phone": PHONE_A, "member_id": "member-a"})
    monkeypatch.setattr(main, "users_collection", users)
    monkeypatch.setattr(main, "_decode_frame", lambda _data: np.zeros((8, 8, 3)))
    stub_mediapipe(monkeypatch, lambda _frame: None)
    client = TestClient(main.app)
    token = issue_token(PHONE_A)
    headers = {"Authorization": f"Bearer {token}"}

    try:
        response = client.post(
            "/enroll/monitor",
            headers=headers,
            json={"session_id": session_id, "frame": "frame"},
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert response.status_code == 200
    assert response.json()["face_present"] is False
    assert isinstance(session["last_monitor_ts"], float)
    assert session["monitor_consecutive_no_face"] == 1


def test_monitor_request_does_not_accept_client_timestamp():
    with pytest.raises(ValidationError):
        main.EnrollmentMonitorFrameRequest.model_validate({
            "session_id": "session-a",
            "frame": "frame",
            "timestamp": 1,
        })


def test_enrollment_challenge_rejects_missing_user_record(monkeypatch):
    monkeypatch.setattr(main, "users_collection", mongo._InMemoryCollection())
    client = TestClient(main.app)

    response = client.get(
        "/enroll/challenge",
        headers={"Authorization": f"Bearer {issue_token(PHONE_A)}"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "user_not_found"


def test_monitor_request_id_is_echoed_and_logged(caplog):
    client = TestClient(main.app)
    request_id = "monitor-check-123"

    with caplog.at_level("INFO", logger="deepshield"):
        response = client.post(
            "/enroll/monitor",
            headers={
                "Authorization": f"Bearer {issue_token(PHONE_A)}",
                "X-Request-ID": request_id,
            },
            json={"session_id": "missing-session", "frame": "frame"},
        )

    assert response.status_code == 404
    assert response.headers["X-Request-ID"] == request_id
    assert any(
        f"id={request_id}" in record.getMessage()
        and "status=404" in record.getMessage()
        for record in caplog.records
    )
    assert any(
        f"id={request_id}" in record.getMessage()
        and "stage=monitor.request" in record.getMessage()
        for record in caplog.records
    )


_FACE = [main.cv_engine.Point(0.2, 0.2, 0.0), main.cv_engine.Point(0.8, 0.8, 0.0)]


def _post_heartbeats(monkeypatch, primary_face_results):
    """POST one heartbeat per (landmarks, face_count, ratio) MediaPipe result."""
    import cv_engine

    session_id, session = _session()
    sessions.reveal(session_id, 0, now_ms=time.time() * 1000)
    # No background dlib identity sample: only continuity is under test.
    session["monitor_identity_pending"] = True
    users = mongo._InMemoryCollection()
    users.insert_one({"phone": PHONE_A, "member_id": "member-a"})
    monkeypatch.setattr(main, "users_collection", users)
    monkeypatch.setattr(main, "_decode_frame", lambda _data: np.zeros((8, 8, 3), np.uint8))
    results = iter(primary_face_results)
    monkeypatch.setattr(cv_engine, "extract_primary_face", lambda _frame: next(results))
    client = TestClient(main.app)
    headers = {"Authorization": f"Bearer {issue_token(PHONE_A)}"}
    try:
        responses = [
            client.post(
                "/enroll/monitor", headers=headers,
                json={"session_id": session_id, "frame": "frame"},
            ).json()
            for _ in primary_face_results
        ]
    finally:
        sessions.SESSIONS.pop(session_id, None)
    return session, responses


def test_monitor_reports_a_large_second_face_and_fails_the_step_after_two(monkeypatch):
    face = _FACE
    session, responses = _post_heartbeats(
        monkeypatch, [(face, 2, 0.866), (face, 2, 0.9)],
    )

    assert [r["multiple_faces"] for r in responses] == [True, True]
    assert [r["continuity_ok"] for r in responses] == [True, True]
    assert responses[-1]["continuity_lost_steps"] == [0]
    assert (sessions.step_continuity_failure(session, 0) or "").startswith("multiple_faces")
    assert responses[-1]["session_dead"] is False


def test_monitor_ignores_a_small_background_face(monkeypatch):
    face = _FACE
    small = main.ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO / 2
    session, responses = _post_heartbeats(
        monkeypatch, [(face, 2, small), (face, 2, small), (face, 2, small)],
    )

    assert [r["multiple_faces"] for r in responses] == [False, False, False]
    assert sessions.step_continuity_failure(session, 0) is None
