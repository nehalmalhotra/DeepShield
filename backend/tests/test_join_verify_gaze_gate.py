"""Integration test: /call/join-verify gated on a passed 2-dot gaze session.

Guards the behavior change introduced with the gaze-following feature:
join-verify must succeed once a referenced gaze session has passed every
dot, and must fail with "gaze_check_failed" for any session that hasn't
(missing, unknown, incomplete, or containing a failed dot).

The gaze sessions here are seeded directly via sessions.create_gaze_session()
+ sessions.record_gaze_result() rather than driven through real CV frames,
because the current cv_engine stub can't yet produce a genuine pass (see
cv_engine.py's docstring note — extract_landmarks() doesn't emit iris
landmarks 468-477 yet). That's the right boundary for this test anyway: the
CV pass/fail math itself is already covered in test_gaze.py; this test is
about the join-verify GATING logic end to end through the real endpoint.
"""
from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as m
import sessions
from auth_jwt import issue_token
from test_support import VALID_JPEG_DATA_URL, stub_face_pipeline


@pytest.fixture()
def client():
    return TestClient(m.app)


def _passed_gaze_session(phone, dot_count=sessions.GAZE_JOIN_DOT_COUNT):
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=dot_count)
    for i in range(dot_count):
        sessions.reveal_gaze(session_id, i)
        sessions.record_gaze_result(session, i, True, step_encoding=[0.1] * 128)
    return session_id


def _verified_user(phone, name):
    now = datetime.now(timezone.utc)
    return {
        "phone": phone,
        "name": name,
        "face_encoding": [0.1] * 128,
        "identity_verification": {
            "status": "verified",
            "checks_passed": 3,
            "checks_required": 3,
            "verified_at": now,
        },
        "enrollment_consent": {
            "version": m.ENROLLMENT_CONSENT_VERSION,
            "consented_at": now,
        },
    }


def test_join_verify_succeeds_end_to_end_with_passed_gaze_session(client, monkeypatch):
    token = issue_token("+911111222233")
    headers = {"Authorization": f"Bearer {token}"}
    m.users_collection.insert_one(_verified_user("+911111222233", "Alice"))
    monkeypatch.setattr(m, "_decode_frame", lambda _data: np.zeros((8, 8, 3), dtype=np.uint8))
    stub_face_pipeline(monkeypatch, m, lambda _frame: [0.1] * 128)

    gaze_session_id = _passed_gaze_session("+911111222233")

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": ["fresh-frame-1", "fresh-frame-2", "fresh-frame-3"],
        "gaze_session_id": gaze_session_id,
    })

    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert "call_token" in body and body["call_token"]
    assert m.CALL_TOKENS[body["call_token"]]["name"] == "Alice"
    assert m.CALL_TOKENS[body["call_token"]]["room_id"] is None


def test_join_verify_rejects_missing_enrollment(client):
    token = issue_token("+912222333344")
    headers = {"Authorization": f"Bearer {token}"}
    gaze_session_id = _passed_gaze_session("+912222333344")

    response = client.post("/call/join-verify", headers=headers, json={
        "frames": [VALID_JPEG_DATA_URL],
        "gaze_session_id": gaze_session_id,
    })

    assert response.status_code == 404
    assert response.json() == {"detail": "not_enrolled"}


def test_join_verify_fails_with_no_gaze_session_id(client):
    token = issue_token("+914444555566")
    headers = {"Authorization": f"Bearer {token}"}

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [VALID_JPEG_DATA_URL],
    })

    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["detail"] == "gaze_check_failed"
    assert "call_token" not in body


def test_join_verify_fails_with_unknown_gaze_session_id(client):
    token = issue_token("+911212121212")
    headers = {"Authorization": f"Bearer {token}"}

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [VALID_JPEG_DATA_URL],
        "gaze_session_id": "does-not-exist",
    })

    body = r.json()
    assert body["ok"] is False
    assert body["detail"] == "gaze_check_failed"


def test_join_verify_fails_with_incomplete_gaze_session(client):
    """Only one of two dots verified — gaze_step_passed() must still be False."""
    token = issue_token("+917777888899")
    headers = {"Authorization": f"Bearer {token}"}

    session_id, session = sessions.create_gaze_session(phone="+917777888899", dot_count=2)
    sessions.reveal_gaze(session_id, 0)
    sessions.record_gaze_result(session, 0, True)

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [VALID_JPEG_DATA_URL],
        "gaze_session_id": session_id,
    })

    body = r.json()
    assert body["ok"] is False
    assert body["detail"] == "gaze_check_failed"


def test_join_verify_fails_when_a_dot_failed(client):
    token = issue_token("+911010101010")
    headers = {"Authorization": f"Bearer {token}"}

    session_id, session = sessions.create_gaze_session(phone="+911010101010", dot_count=2)
    sessions.reveal_gaze(session_id, 0)
    sessions.record_gaze_result(session, 0, True)
    sessions.reveal_gaze(session_id, 1)
    sessions.record_gaze_result(session, 1, False)

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [VALID_JPEG_DATA_URL],
        "gaze_session_id": session_id,
    })

    body = r.json()
    assert body["ok"] is False
    assert body["detail"] == "gaze_check_failed"


def test_join_verify_rejects_a_passed_session_below_minimum_dot_count(client):
    token = issue_token("+911515151515")
    headers = {"Authorization": f"Bearer {token}"}
    gaze_session_id = _passed_gaze_session(
        "+911515151515", dot_count=sessions.GAZE_JOIN_DOT_COUNT - 1,
    )

    response = client.post("/call/join-verify", headers=headers, json={
        "frames": [VALID_JPEG_DATA_URL],
        "gaze_session_id": gaze_session_id,
    })

    assert response.json()["detail"] == "gaze_check_failed"


def test_join_verify_rejects_incomplete_or_invalid_challenge_state(client):
    token = issue_token("+911616161616")
    headers = {"Authorization": f"Bearer {token}"}
    gaze_session_id = _passed_gaze_session("+911616161616")
    sessions.SESSIONS[gaze_session_id]["last_revealed_target"][1] = None

    response = client.post("/call/join-verify", headers=headers, json={
        "frames": [VALID_JPEG_DATA_URL],
        "gaze_session_id": gaze_session_id,
    })

    assert response.json()["detail"] == "gaze_check_failed"


def test_join_verify_consumes_a_valid_gaze_session_once(client, monkeypatch):
    token = issue_token("+911717171717")
    headers = {"Authorization": f"Bearer {token}"}
    m.users_collection.insert_one(_verified_user("+911717171717", "Alice"))
    monkeypatch.setattr(m, "_decode_frame", lambda _data: np.zeros((8, 8, 3), dtype=np.uint8))
    stub_face_pipeline(monkeypatch, m, lambda _frame: [0.1] * 128)
    gaze_session_id = _passed_gaze_session("+911717171717")
    request = {
        "frames": ["fresh-frame"],
        "gaze_session_id": gaze_session_id,
    }

    first = client.post("/call/join-verify", headers=headers, json=request)
    second = client.post("/call/join-verify", headers=headers, json=request)

    assert first.json()["ok"] is True
    assert second.json() == {"ok": False, "detail": "gaze_check_failed"}


def test_gaze_verification_rejects_client_pass_assertion(client):
    token = issue_token("+911818181818")
    session_id, _ = sessions.create_gaze_session(
        phone="+911818181818",
        dot_count=2,
    )

    response = client.post(
        "/enroll/gaze-verify",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "session_id": session_id,
            "index": 0,
            "frames": [],
            "passed": True,
        },
    )

    assert response.status_code == 422
    assert sessions.SESSIONS[session_id]["gaze_results"] == [None, None]


def test_gaze_reveal_rejects_skipping_to_a_later_dot(client):
    token = issue_token("+911919191919")
    session_id, _ = sessions.create_gaze_session(
        phone="+911919191919",
        dot_count=2,
    )

    response = client.get(
        "/enroll/gaze-reveal",
        params={"session_id": session_id, "index": 1},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.json()["error"] == "challenge_order_required"


def test_gaze_verify_rejects_mismatched_or_non_monotonic_timestamps(client):
    token = issue_token("+911919191912")
    session_id, _ = sessions.create_gaze_session(
        phone="+911919191912",
        dot_count=2,
    )
    headers = {"Authorization": f"Bearer {token}"}

    mismatched = client.post(
        "/enroll/gaze-verify",
        headers=headers,
        json={
            "session_id": session_id,
            "index": 0,
            "frames": ["frame-a", "frame-b"],
            "timestamps": [1.0],
        },
    )
    non_monotonic = client.post(
        "/enroll/gaze-verify",
        headers=headers,
        json={
            "session_id": session_id,
            "index": 0,
            "frames": ["frame-a", "frame-b"],
            "timestamps": [2.0, 1.0],
        },
    )

    assert mismatched.status_code == 422
    # Ordering is judged (and logged) server-side as a timing rejection;
    # without a reveal this verify is refused before that.
    assert non_monotonic.status_code == 200
    assert non_monotonic.json()["ok"] is False
    assert sessions.SESSIONS[session_id]["gaze_results"] == [None, None]


def test_join_verify_fails_with_action_prompt_session_id(client):
    """A regular (non-gaze) session id must not satisfy the gate."""
    token = issue_token("+911313131313")
    headers = {"Authorization": f"Bearer {token}"}

    action_session_id, _ = sessions.create_session(phone="+911313131313", prompt_count=3)

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [VALID_JPEG_DATA_URL],
        "gaze_session_id": action_session_id,
    })

    body = r.json()
    assert body["ok"] is False
    assert body["detail"] == "gaze_check_failed"


def test_join_verify_fails_with_expired_gaze_session(client):
    token = issue_token("+911414141414")
    headers = {"Authorization": f"Bearer {token}"}

    gaze_session_id = _passed_gaze_session("+911414141414")
    sessions.SESSIONS[gaze_session_id]["created"] -= sessions.SESSION_TIMEOUT_SECONDS + 1

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [VALID_JPEG_DATA_URL],
        "gaze_session_id": gaze_session_id,
    })

    body = r.json()
    assert body["ok"] is False
    assert body["detail"] == "gaze_check_failed"
